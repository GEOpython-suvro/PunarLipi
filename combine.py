"""PunarLipi-C: the network combined with forward and backward n-grams and a training lexicon.
"""
from __future__ import annotations

import argparse
import itertools
import json
import pickle
from pathlib import Path
import unicodedata

import regex
import torch

from punarlipi import corpus
from punarlipi.data import DATASET, MASK, TARGET, collate, read_inputs
from punarlipi.decoding import crop, length_distribution, log_probs, unseen_completed_words
from punarlipi.evaluation import headline, score
from punarlipi.ngram import train_lexicon, train_ngram
from predict import INPUTS, load_model, pick_device, split_context

WORD_CHAR = regex.compile(r"[\p{L}\p{M}\p{N}\u200c\u200d]")


def instances(rows, regime, model, vocab, device, lengths=3, context=256):
    """(row id, units with the gap as <MASK>s, log p(length)) for every length tried."""
    if regime == "known_length":
        return [(r["id"], r["units"], 0.0) for r in rows]
    dists = length_distribution(model, vocab, [r["units"] for r in rows], device=device,
                                context=context)
    out = []
    for row, logp in zip(rows, dists):
        at = row["units"].index(TARGET)
        for n in logp.topk(lengths).indices.tolist():
            out.append((row["id"], row["units"][:at] + [MASK] * n + row["units"][at + 2:],
                        float(logp[n])))
    return out


@torch.no_grad()
def gaplog_probs(model, vocab, units_list, device, context=256, batch=48):
    """[hidden positions, characters] log-probabilities with the whole gap hidden."""
    allowed = torch.full((vocab.size_char,), float("-inf"), device=device)
    allowed[vocab.output_ids] = 0.0
    out = []
    for start in range(0, len(units_list), batch):
        chunk = [crop(u, context) for u in units_list[start:start + batch]]
        encoded = [vocab.encode(u, [x in corpus.SPECIALS for x in u]) for u in chunk]
        tensors = collate([{"chars": c, "words": w} for c, w in encoded], rows_to=batch)
        logp = log_probs(model, tensors["chars"].to(device), tensors["words"].to(device),
                          allowed, "bf16").cpu()
        for k, units in enumerate(chunk):
            out.append(logp[k, [i + 1 for i, u in enumerate(units) if u == MASK]])
    return out


@torch.no_grad()
def pll_scores(model, vocab, units_list, candidates, device, context=256, batch=48):
    """Pseudo-log-likelihood of each candidate (Salazar et al.)."""
    allowed = torch.full((vocab.size_char,), float("-inf"), device=device)
    allowed[vocab.output_ids] = 0.0
    jobs = []
    for r, (units, texts) in enumerate(zip(units_list, candidates)):
        units = crop(units, context)
        slots = [i for i, u in enumerate(units) if u == MASK]
        for text in texts:
            filled = list(units)
            for slot, ch in zip(slots, text):
                filled[slot] = ch
            for slot, ch in zip(slots, text):
                probe = list(filled)
                probe[slot] = MASK
                jobs.append((r, text, probe, slot, vocab.c2i[ch]))
    totals = {}
    for start in range(0, len(jobs), batch):
        chunk = jobs[start:start + batch]
        encoded = [vocab.encode(p, [x in corpus.SPECIALS for x in p]) for _, _, p, _, _ in chunk]
        tensors = collate([{"chars": c, "words": w} for c, w in encoded], rows_to=batch)
        logp = log_probs(model, tensors["chars"].to(device), tensors["words"].to(device),
                          allowed, "bf16").cpu()
        for k, (r, text, _, slot, c) in enumerate(chunk):
            totals[(r, text)] = totals.get((r, text), 0.0) + float(logp[k, slot + 1, c])
    return [{text: totals[(r, text)] for text in texts} for r, texts in enumerate(candidates)]


def lexicon_candidates(units, slots, by_length):
    """Fillings that turn the word around a gap into a training word of the same length."""
    i, j = slots[0], slots[-1]
    while i > 0 and len(units[i - 1]) == 1 and WORD_CHAR.match(units[i - 1]):
        i -= 1
    while j + 1 < len(units) and len(units[j + 1]) == 1 and WORD_CHAR.match(units[j + 1]):
        j += 1
    prefix, suffix = "".join(units[i:slots[0]]), "".join(units[slots[-1] + 1:j + 1])
    size = len(prefix) + len(slots) + len(suffix)
    return {w[len(prefix):size - len(suffix)] for w in by_length.get(size, ())
            if w.startswith(prefix) and w.endswith(suffix)}


def expert_scores(units, text, forward, backward, lexicon, context=20):
    left, right = split_context(units)
    slots = [i for i, u in enumerate(units) if u == MASK]
    return (forward.logprob(left, text + right[:context]),
            backward.logprob(right[::-1], text[::-1] + left[::-1][:context]),
            unseen_completed_words(units, list(text), slots, lexicon))


def ngram_candidates(gaps, forward, backward, lexicon, ngram_beam, context=20):
    """Lexicon and n-gram candidates with their n-gram and lexicon scores, keyed by (row id, length)."""
    by_length = {}
    for word in lexicon:
        by_length.setdefault(len(word), []).append(word)
    out = {}
    for key, units, _ in gaps:
        left, right = split_context(units)
        slots = [i for i, u in enumerate(units) if u == MASK]
        n = len(slots)
        pool = lexicon_candidates(units, slots, by_length)
        pool |= {f for f, _ in forward.infill(left, right, n, ngram_beam, context)}
        pool |= {f[::-1] for f, _ in backward.infill(right[::-1], left[::-1], n, ngram_beam, context)}
        out[(key, n)] = {text: expert_scores(units, text, forward, backward, lexicon, context)
                         for text in pool}
    return out


def build_features(gaps, beams, gap_logp, vocab, cached, forward, backward, lexicon):
    """features[row id] = [(text, neural, fw, bw, unseen, log p(length), gap index)]."""
    features = {}
    for g, ((key, units, length_logp), logp) in enumerate(zip(gaps, gap_logp)):
        n = logp.shape[0]
        pool = dict(cached[(key, n)])
        for text, _ in beams.get(key, []):
            if len(text) == n and text not in pool:
                pool[text] = expert_scores(units, text, forward, backward, lexicon)
        rows = features.setdefault(key, [])
        for text, (fw, bw, unseen) in pool.items():
            if len(text) == n and all(ch in vocab.c2i for ch in text):
                neural = float(sum(logp[i, vocab.c2i[ch]] for i, ch in enumerate(text)))
                rows.append((text, neural, fw, bw, unseen, length_logp, g))
    return features


def combined(x, w):
    return w[0] * x[1] + w[1] * x[2] + w[2] * x[3] - w[3] * x[4] + w[5] * x[5]


def rank(features, weights, pll=None, top=20):
    out = {}
    for key, cands in features.items():
        best = {}
        for x in cands:  # keep the best-scoring length of each text
            s = combined(x, weights)
            if pll and weights[4] and (x[6], x[0]) in pll:
                s += weights[4] * pll[(x[6], x[0])]
            if s > best.get(x[0], (float("-inf"),))[0]:
                best[x[0]] = (s, x)
        out[key] = [t for t, _ in sorted(best.items(), key=lambda kv: -kv[1][0])[:top]] or [""]
    return out


def quick_top1(gold, predictions):
    """Macro top-1 per task, used to compare weight settings during the validation search."""
    bins = {}
    for g in gold:
        hit = predictions.get(g["id"], [""])[0] == unicodedata.normalize("NFC", g["target_text"])
        bins.setdefault(g["task"], {}).setdefault(g["target_graphemes"], []).append(hit)
    return {task: sum(sum(v) / len(v) for v in by_len.values()) / len(by_len)
            for task, by_len in bins.items()}


def load_cache(path):
    return pickle.loads(path.read_bytes()) if path.exists() else {}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--beam", help="beam file (*.beam.jsonl) written by predict.py")
    parser.add_argument("--split", choices=("validation", "test"), required=True)
    parser.add_argument("--regime", choices=tuple(INPUTS), default="known_length")
    parser.add_argument("--tasks", nargs="*")
    parser.add_argument("--lengths", type=int, default=3, help="unknown length: lengths tried")
    parser.add_argument("--order", type=int, default=9)
    parser.add_argument("--ngram-beam", type=int, default=100)
    parser.add_argument("--context", type=int, default=256)
    parser.add_argument("--search", action="store_true", help="grid-search weights (validation only)")
    parser.add_argument("--weights", type=float, nargs=6, metavar=("A", "B", "C", "D", "E", "G"),
                        help="neural, forward n-gram, backward n-gram, unseen-word penalty, PLL, length")
    parser.add_argument("--pll-top", type=int, default=20, help="candidates re-ranked with the pseudo-log-likelihood")
    parser.add_argument("--final", action="store_true")
    parser.add_argument("--out", default="results/combined")
    args = parser.parse_args()
    if args.split == "test" and (args.search or not args.final or not args.weights):
        raise SystemExit("For test, pass --final and the weights chosen on validation")

    device = pick_device()
    model, vocab, _, _ = load_model(args.checkpoint, device)
    beams = {r["id"]: [tuple(c) for c in r["beam"]] for r in corpus.jsonl(args.beam)} if args.beam else {}
    rows = [r for r in read_inputs(DATASET / "evaluation" / INPUTS[args.regime].format(split=args.split))
            if not args.tasks or r["task"] in args.tasks]
    gaps = instances(rows, args.regime, model, vocab, device, args.lengths, args.context)
    forward = train_ngram(args.order, smoothing="kn")
    backward = train_ngram(args.order, smoothing="kn", backward=True)
    lexicon = train_lexicon()
    suffix = "" if args.regime == "known_length" else "_unknown"
    cache = (Path(args.out)
             / f"ngram_candidates_{args.split}{suffix}_o{args.order}_b{args.ngram_beam}.pkl")
    cached = load_cache(cache)
    missing = [g for g in gaps if (g[0], g[1].count(MASK)) not in cached]
    if missing:
        cached.update(ngram_candidates(missing, forward, backward, lexicon, args.ngram_beam))
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_bytes(pickle.dumps(cached))
    features = build_features(gaps, beams, gaplog_probs(model, vocab, [g[1] for g in gaps], device,
                                                         args.context),
                              vocab, cached, forward, backward, lexicon)
    gold = [g for g in corpus.jsonl(DATASET / f"evaluation/{args.split}.gold.jsonl") if g["id"] in features]

    def evaluate(weights, pll=None):
        if args.search:
            top1 = quick_top1(gold, rank(features, weights, pll))
            print([round(w, 2) for w in weights], {t: round(v, 4) for t, v in top1.items()}, flush=True)
            return sum(top1.values()) / len(top1), None
        metrics = score(gold, rank(features, weights, pll))
        return None, metrics

    length_grid = (0.0,) if args.regime == "known_length" else (0.5, 1.0, 2.0)
    if args.search:
        grid = itertools.product((0.5, 1.0, 1.5), (0.0, 0.5, 1.0), (0.0, 0.5, 1.0), (0.0, 2.0), (0.0,),
                                 length_grid)
        stage1 = max(((evaluate(w), w) for w in grid), key=lambda x: x[0][0])[1]
    else:
        stage1 = tuple(args.weights)
    pll = None
    if args.pll_top and (args.search or stage1[4]):
        top = rank(features, stage1[:4] + (0.0,) + stage1[5:], top=args.pll_top)
        units_list = [units for _, units, _ in gaps]
        texts_list = [[t for t in top[key] if t and len(t) == units.count(MASK)]
                      for key, units, _ in gaps]
        scores = pll_scores(model, vocab, units_list, texts_list, device, args.context)
        pll = {(g, t): s for g, sc in enumerate(scores) for t, s in sc.items()}
    choices = ([stage1[:4] + (e,) + stage1[5:] for e in (0.0, 0.25, 0.5, 1.0, 1.5)]
               if args.search else [stage1])
    weights = max(choices, key=lambda w: evaluate(w, pll)[0]) if args.search else stage1
    predictions = rank(features, weights, pll)
    metrics = score(gold, predictions)
    metrics["decoding"] = {"weights": list(weights), "regime": args.regime, "order": args.order,
                           "ngram_beam": args.ngram_beam, "pll_top": args.pll_top,
                           "lengths": args.lengths if args.regime == "unknown_length" else None,
                           "beam_file": args.beam, "checkpoint": args.checkpoint,
                           "selection": "mean top-1 over tasks on validation" if args.search else "fixed"}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = f"{args.split}_{args.regime}_combined" + ("_search" if args.search else "")
    (out / f"{tag}.metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n")
    with (out / f"{tag}.predictions.jsonl").open("w", encoding="utf-8") as stream:
        for key, candidates in predictions.items():
            stream.write(json.dumps({"id": key, "candidates": candidates}, ensure_ascii=False) + "\n")
    print("selected", weights, json.dumps(headline(metrics), indent=1))


if __name__ == "__main__":
    main()
