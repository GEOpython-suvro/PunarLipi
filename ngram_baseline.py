"""Character n-gram baselines (KN-9 and WB-7) fitted on the training windows."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time

from punarlipi import corpus
from punarlipi.data import DATASET, MASK, TARGET, Vocab, read_inputs
from punarlipi.evaluation import headline, score
from punarlipi.ngram import CharNgram, bidirectional_infill, train_ngram


def split_units(units):
    """(left text, right text, gap length or None) for the gap of one input."""
    if TARGET in units:
        i = units.index(TARGET)
        return "".join(units[:i]), "".join(units[i + 2:]), None
    slots = [i for i, u in enumerate(units) if u == MASK]
    return "".join(units[:slots[0]]), "".join(units[slots[-1] + 1:]), len(slots)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=("validation", "test"), required=True)
    parser.add_argument("--regime", choices=("known_length", "unknown_length"), default="known_length")
    parser.add_argument("--order", type=int, default=9)
    parser.add_argument("--smoothing", choices=("wb", "kn"), default="kn")
    parser.add_argument("--bidirectional", action="store_true", help="add a right-to-left model")
    parser.add_argument("--beam", type=int, default=100)
    parser.add_argument("--right", type=int, default=20, help="observed characters scored after the gap")
    parser.add_argument("--max-length", type=int, default=24)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--final", action="store_true", help="score the test split")
    parser.add_argument("--out", default="results/test/ngram")
    args = parser.parse_args()

    vocab = Vocab()
    alphabet = [vocab.i2c[i] for i in vocab.output_ids]
    texts = [w["text"] for w in corpus.jsonl(DATASET / "windows/train.jsonl")]
    start = time.time()
    model = CharNgram(texts, args.order, alphabet, args.smoothing)
    backward = train_ngram(args.order, smoothing=args.smoothing, backward=True) if args.bidirectional else None
    name = {"known_length": "known_length.inputs", "unknown_length": "inputs"}[args.regime]
    rows = list(read_inputs(DATASET / f"evaluation/{args.split}.{name}.jsonl"))[:args.limit or None]
    predictions = {}
    for n, row in enumerate(rows):
        left, right, length = split_units(row["units"])
        lengths = [length] if length else range(1, args.max_length + 1)
        merged = {}
        for size in lengths:
            ranked = (bidirectional_infill(model, backward, left, right, size, args.beam, args.right)
                      if backward else model.infill(left, right, size, args.beam, args.right))
            for fill, s in ranked:
                merged[fill] = max(s, merged.get(fill, -math.inf))
        ranked = sorted(merged, key=lambda f: -merged[f])
        predictions[row["id"]] = list(dict.fromkeys(ranked))[:20]
        if (n + 1) % 200 == 0:
            print(f"{n + 1}/{len(rows)} {time.time() - start:.0f}s", flush=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = (f"ngram{args.order}{args.smoothing}{'_bi' if args.bidirectional else ''}_b{args.beam}_{args.split}_{args.regime}"
           + (f"_n{args.limit}" if args.limit else ""))
    with (out / f"{tag}.predictions.jsonl").open("w", encoding="utf-8") as stream:
        for key, candidates in predictions.items():
            stream.write(json.dumps({"id": key, "candidates": candidates}, ensure_ascii=False) + "\n")
    if args.split == "test" and not args.final:
        return
    gold = [g for g in corpus.jsonl(DATASET / f"evaluation/{args.split}.gold.jsonl") if g["id"] in predictions]
    metrics = score(gold, predictions)
    metrics["decoding"] = {"order": args.order, "smoothing": args.smoothing, "beam": args.beam,
                           "bidirectional": args.bidirectional, "right": args.right,
                           "max_length": args.max_length, "seconds": time.time() - start}
    (out / f"{tag}.metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(headline(metrics), indent=1))


if __name__ == "__main__":
    main()
