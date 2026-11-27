"""Restore validation or test gaps with a trained checkpoint and score the result."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import torch

from punarlipi import corpus
from punarlipi.config import Config
from punarlipi.data import DATASET, MASK, TARGET, Vocab, read_inputs
from punarlipi.decoding import restore_known_length, restore_unknown_length
from punarlipi.evaluation import headline, score
from punarlipi.model import build_model

INPUTS = {"known_length": "{split}.known_length.inputs.jsonl", "unknown_length": "{split}.inputs.jsonl"}


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def split_context(units):
    """Observed text to the left and to the right of the gap."""
    hidden = [i for i, u in enumerate(units) if u in (MASK, TARGET)]
    end = hidden[-1] + (2 if units[hidden[-1]] == TARGET else 1)
    left = "".join(u for u in units[:hidden[0]] if u not in corpus.SPECIALS)
    right = "".join(u for u in units[end:] if u not in corpus.SPECIALS)
    return left, right


def load_model(path, device):
    blob = torch.load(path, map_location="cpu")
    cfg = Config.from_dict(blob["config"])
    vocab = Vocab()
    model = build_model(cfg, vocab)
    model.load_state_dict(blob["model"])
    return model.to(device).eval(), vocab, cfg, blob.get("state", {})


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", choices=("validation", "test"), required=True)
    parser.add_argument("--regime", choices=tuple(INPUTS), default="known_length")
    parser.add_argument("--tasks", nargs="*", help="restrict to these tasks (default: all four)")
    parser.add_argument("--beam", type=int, default=20)
    parser.add_argument("--lengths", type=int, default=3, help="unknown length: number of gap lengths tried")
    parser.add_argument("--context", type=int, default=256, help="units of context around the gap")
    parser.add_argument("--limit", type=int, default=0, help="decode only the first N inputs")
    parser.add_argument("--precision", default="bf16")
    parser.add_argument("--batch", type=int, default=48)
    parser.add_argument("--final", action="store_true", help="score the test split")
    parser.add_argument("--out", default="results")
    args = parser.parse_args()

    device = pick_device()
    model, vocab, cfg, state = load_model(args.checkpoint, device)
    rows = list(read_inputs(DATASET / "evaluation" / INPUTS[args.regime].format(split=args.split)))
    if args.tasks:
        rows = [r for r in rows if r["task"] in args.tasks]
    if args.limit:
        rows = rows[:args.limit]
    decode = restore_known_length if args.regime == "known_length" else restore_unknown_length
    extra = {"lengths": args.lengths} if args.regime == "unknown_length" else {}
    start = time.time()
    beams = {}
    for i in range(0, len(rows), 64):
        chunk = rows[i:i + 64]
        ranked = decode(model, vocab, [r["units"] for r in chunk], beam=args.beam, top=20,
                        device=device, max_batch=args.batch, precision=args.precision,
                        context=args.context or None, **extra)
        for row, candidates in zip(chunk, ranked):
            beams[row["id"]] = candidates
        print(f"{min(i + 64, len(rows))}/{len(rows)} {time.time() - start:.0f}s", flush=True)
    seconds = time.time() - start
    predictions = {key: [text for text, _ in candidates] or [""] for key, candidates in beams.items()}

    tag = "_".join([args.split, args.regime] + (args.tasks or []) + ([f"n{args.limit}"] if args.limit else [])
                   + ([f"b{args.beam}"] if args.beam != 20 else []))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / f"{tag}.predictions.jsonl", ({"id": k, "candidates": v} for k, v in predictions.items()))
    write_jsonl(out / f"{tag}.beam.jsonl", ({"id": k, "beam": v} for k, v in beams.items()))
    if args.split == "test" and not args.final:
        print("Predictions written; pass --final to score the test split.")
        return
    gold = [g for g in corpus.jsonl(DATASET / f"evaluation/{args.split}.gold.jsonl") if g["id"] in predictions]
    metrics = score(gold, predictions)
    metrics["decoding"] = {"checkpoint": str(args.checkpoint), "checkpoint_step": state.get("step"),
                           "regime": args.regime, "beam": args.beam, "context": args.context,
                           "lengths": args.lengths if extra else None, "precision": args.precision,
                           "seconds": seconds, "examples": len(rows)}
    (out / f"{tag}.metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(headline(metrics), indent=1))


if __name__ == "__main__":
    main()
