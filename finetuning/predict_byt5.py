from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import time
import unicodedata

import torch
from transformers import T5ForConditionalGeneration
from transformers.cache_utils import DynamicCache, EncoderDecoderCache

from common import DATASET, autocast, corpus, load_rows, pick_device, write_outputs
from byt5_data import MAX_GAP_CODEPOINTS, SENTINEL, START, byte_ids, collate, encode_units
from punarlipi.data import Vocab

CLOSE = SENTINEL - 1


class Alphabet:
    """Byte-level trie of the allowed output code points."""

    def __init__(self, chars):
        self.first, self.next, self.complete = set(), defaultdict(set), set()
        for ch in chars:
            ids = tuple(byte_ids(ch))
            self.first.add(ids[0])
            for i in range(1, len(ids)):
                self.next[ids[:i]].add(ids[i])
            self.complete.add(ids)
        self.first_t = torch.tensor(sorted(self.first))
        self.next_t = {k: torch.tensor(sorted(v)) for k, v in self.next.items()}

    def allowed(self, pending, codepoints, length, max_cp):
        """Token ids that may follow: continue a code point, start one, or close the gap."""
        if pending:
            return self.next_t[pending]
        if length is not None:  # known length
            return self.first_t if codepoints < length else torch.tensor([CLOSE])
        if codepoints == 0:
            return self.first_t
        if codepoints >= max_cp:
            return torch.tensor([CLOSE])
        return torch.cat([self.first_t, torch.tensor([CLOSE])])

    def advance(self, pending, token):
        pending = pending + (token,)
        if pending in self.complete:
            return (), 1
        return pending, 0


def normalised(score, codepoints, alpha):
    return score / (codepoints ** alpha)


@torch.no_grad()
def beam_search(model, alphabet, inputs, lengths, device, beam=20, pool=20, max_cp=MAX_GAP_CODEPOINTS,
                alphas=(0.0,)):
    """Constrained byte-level beam search. Returns the finished candidates of each input."""
    tensors = collate([{"input_ids": x} for x in inputs])
    enc_mask = tensors["attention_mask"].to(device)
    with autocast(device):
        enc = model.encoder(input_ids=tensors["input_ids"].to(device), attention_mask=enc_mask).last_hidden_state
    if device.type in ("mps", "cuda"):
        enc = enc.to(torch.bfloat16)
    cache = EncoderDecoderCache(DynamicCache(), DynamicCache())
    hyps = [{"ex": e, "ids": (), "pending": (), "cp": 0, "score": 0.0} for e in range(len(inputs))]
    step_input = torch.tensor([[START, SENTINEL]] * len(inputs), device=device)
    finished = [[] for _ in inputs]

    def thresholds(e):
        out = []
        for a in alphas:
            scores = sorted((normalised(s, c, a) for _, s, c in finished[e]), reverse=True)
            out.append(scores[pool - 1] if len(scores) >= pool else float("-inf"))
        return out

    def live(h, limits):
        cap = lengths[h["ex"]] or max_cp
        return any(h["score"] / (cap ** a) > t for a, t in zip(alphas, limits))

    while hyps:
        with autocast(device):
            out = model(encoder_outputs=(enc,), attention_mask=enc_mask, decoder_input_ids=step_input,
                        past_key_values=cache, use_cache=True)
        cache = out.past_key_values
        logp = torch.log_softmax(out.logits[:, -1].float(), -1).cpu()
        proposals = defaultdict(list)
        for r, h in enumerate(hyps):
            allowed = alphabet.allowed(h["pending"], h["cp"], lengths[h["ex"]], max_cp)
            values = logp[r, allowed]
            k = min(beam, len(allowed))
            top_v, top_i = values.topk(k)
            for v, i in zip(top_v.tolist(), top_i.tolist()):
                proposals[h["ex"]].append((h["score"] + v, r, int(allowed[i])))
        new_hyps, parents, tokens = [], [], []
        for e, cands in proposals.items():
            cands.sort(key=lambda c: -c[0])
            kept = 0
            for score, r, token in cands[:2 * beam]:
                h = hyps[r]
                if token == CLOSE:
                    finished[e].append((h["ids"], score, h["cp"]))
                    continue
                if kept < beam:
                    pending, add = alphabet.advance(h["pending"], token)
                    new_hyps.append({"ex": e, "ids": h["ids"] + (token,), "pending": pending,
                                     "cp": h["cp"] + add, "score": score})
                    parents.append(r)
                    tokens.append(token)
                    kept += 1
        limits = {e: thresholds(e) for e in proposals}
        keep = [j for j, h in enumerate(new_hyps) if live(h, limits[h["ex"]])]
        hyps = [new_hyps[j] for j in keep]
        if not hyps:
            break
        index = torch.tensor([parents[j] for j in keep], device=device)
        cache.reorder_cache(index)
        enc, enc_mask = enc.index_select(0, index), enc_mask.index_select(0, index)
        step_input = torch.tensor([[tokens[j]] for j in keep], device=device)
    return finished


def rank(finished, alpha, top=20):
    """Finished (ids, score, code points) -> NFC texts, best first, without duplicates."""
    scored = sorted(finished, key=lambda x: -normalised(x[1], x[2], alpha))
    seen, texts = set(), []
    for ids, _, _ in scored:
        text = unicodedata.normalize("NFC", bytes(i - 3 for i in ids).decode("utf-8"))
        if text and text not in seen:
            seen.add(text)
            texts.append(text)
        if len(texts) == top:
            break
    return texts or [""]


def macro_top1(gold_rows, predictions):
    """Mean over tasks of the macro top-1 accuracy."""
    bins = {}
    for g in gold_rows:
        hit = predictions[g["id"]][0] == unicodedata.normalize("NFC", g["target_text"])
        bins.setdefault(g["task"], {}).setdefault(g["target_graphemes"], []).append(hit)
    per_task = {t: sum(sum(v) / len(v) for v in by_len.values()) / len(by_len) for t, by_len in bins.items()}
    return sum(per_task.values()) / len(per_task), per_task


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", choices=("validation", "test"), required=True)
    parser.add_argument("--regime", choices=("known_length", "unknown_length"), required=True)
    parser.add_argument("--beam", type=int, default=20)
    parser.add_argument("--pool", type=int, default=40, help="unknown length: finished candidates kept for re-ranking")
    parser.add_argument("--context", type=int, default=256)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--alpha", type=float, default=0.0, help="unknown length: fixed length-normalisation exponent")
    parser.add_argument("--alpha-grid", type=float, nargs="*", help="validation only: choose alpha among these")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--final", action="store_true", help="score the test split")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    if args.alpha_grid and args.split != "validation":
        raise SystemExit("alpha is chosen on validation only")

    device = pick_device() if args.device == "auto" else torch.device(args.device)
    model = T5ForConditionalGeneration.from_pretrained(args.checkpoint).to(device).eval()
    vocab = Vocab()
    alphabet = Alphabet([vocab.i2c[i] for i in vocab.output_ids])
    rows = load_rows(args.split, args.regime)
    if args.limit:
        rows = rows[:args.limit]
    known = args.regime == "known_length"
    alphas = [0.0] if known else sorted(set(args.alpha_grid or [args.alpha]))
    pool = args.beam if known else args.pool
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["units"]))
    finished = {}
    start = time.time()
    for s in range(0, len(order), args.batch):
        chunk = [rows[i] for i in order[s:s + args.batch]]
        inputs = [encode_units(r["units"], args.context) for r in chunk]
        lengths = [r["units"].count("<MASK>") if known else None for r in chunk]
        results = beam_search(model, alphabet, inputs, lengths, device, beam=args.beam, pool=pool,
                              alphas=alphas)
        for row, res in zip(chunk, results):
            finished[row["id"]] = res
        if (s // args.batch) % 10 == 0:
            print(f"{min(s + args.batch, len(rows))}/{len(rows)} {time.time() - start:.0f}s", flush=True)
    seconds = time.time() - start

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = f"{args.split}_{args.regime}" + (f"_n{args.limit}" if args.limit else "")
    with (out / f"{tag}.beam.jsonl").open("w", encoding="utf-8") as stream:
        for row in rows:
            best = sorted(finished[row["id"]], key=lambda x: -x[1])[:100]
            beam = [[bytes(i - 3 for i in ids).decode("utf-8"), round(score, 5), cp] for ids, score, cp in best]
            stream.write(json.dumps({"id": row["id"], "beam": beam}, ensure_ascii=False) + "\n")
    alpha = args.alpha
    selection = None
    if args.alpha_grid:
        gold = [g for g in corpus.jsonl(DATASET / "evaluation/validation.gold.jsonl") if g["id"] in finished]
        selection = {}
        for a in args.alpha_grid:
            mean, per_task = macro_top1(gold, {k: rank(v, a) for k, v in finished.items()})
            selection[str(a)] = {"mean_top1_over_tasks": mean, **per_task}
            print(f"alpha {a}: mean top-1 {mean:.4f}", {t: round(v, 4) for t, v in per_task.items()}, flush=True)
        alpha = max(args.alpha_grid, key=lambda a: selection[str(a)]["mean_top1_over_tasks"])
        print("selected alpha", alpha)
    predictions = {row["id"]: rank(finished[row["id"]], alpha if not known else 0.0) for row in rows}
    decoding = {"checkpoint": str(args.checkpoint), "regime": args.regime, "beam": args.beam,
                "pool": pool, "context": args.context, "alpha": None if known else alpha,
                "alpha_selection": selection, "max_codepoints": MAX_GAP_CODEPOINTS,
                "alphabet_size": len(vocab.output_ids), "seconds": seconds, "examples": len(rows)}
    write_outputs(out, tag, predictions, args.split, args.final, decoding)
    if selection is not None:
        (out / f"{tag}.alpha_selection.json").write_text(json.dumps({"selected": alpha, "grid": selection},
                                                                    indent=2) + "\n")


if __name__ == "__main__":
    main()
