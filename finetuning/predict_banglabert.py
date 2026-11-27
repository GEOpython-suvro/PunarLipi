from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import torch

from common import INPUTS, load_rows, pick_device, write_outputs
from banglabert_model import BanglaBertRestorer
from punarlipi.config import Config
from punarlipi.data import Vocab
from punarlipi.decoding import restore_known_length, restore_unknown_length


def load_banglabert(path, device):
    blob = torch.load(path, map_location="cpu")
    cfg = Config.from_dict(blob["config"])
    vocab = Vocab()
    model = BanglaBertRestorer(vocab, blob["pretrained"], d_head=cfg.d_head, max_gap=cfg.max_gap,
                               dropout=cfg.dropout)
    model.load_state_dict(blob["model"])
    return model.to(device).eval(), vocab, cfg, blob.get("state", {})


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", choices=("validation", "test"), required=True)
    parser.add_argument("--regime", choices=tuple(INPUTS), default="known_length")
    parser.add_argument("--tasks", nargs="*")
    parser.add_argument("--beam", type=int, default=20)
    parser.add_argument("--lengths", type=int, default=3, help="unknown length: gap lengths tried")
    parser.add_argument("--context", type=int, default=256)
    parser.add_argument("--batch", type=int, default=48, help="beam states per encoder pass")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--final", action="store_true", help="score the test split")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    device = pick_device() if args.device == "auto" else torch.device(args.device)
    model, vocab, cfg, state = load_banglabert(args.checkpoint, device)
    rows = load_rows(args.split, args.regime)
    if args.tasks:
        rows = [r for r in rows if r["task"] in args.tasks]
    if args.limit:
        rows = rows[:args.limit]
    decode = restore_known_length if args.regime == "known_length" else restore_unknown_length
    extra = {"lengths": args.lengths} if args.regime == "unknown_length" else {}
    start = time.time()
    predictions, beams = {}, {}
    for i in range(0, len(rows), 64):
        chunk = rows[i:i + 64]
        ranked = decode(model, vocab, [r["units"] for r in chunk], beam=args.beam, top=20, device=device,
                        max_batch=args.batch, precision=cfg.precision, context=args.context, **extra)
        for row, candidates in zip(chunk, ranked):
            beams[row["id"]] = candidates
            predictions[row["id"]] = [text for text, _ in candidates[:20]] or [""]
        print(f"{min(i + 64, len(rows))}/{len(rows)} {time.time() - start:.0f}s", flush=True)
    seconds = time.time() - start
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = "_".join([args.split, args.regime] + (args.tasks or []) + ([f"n{args.limit}"] if args.limit else []))
    with (out / f"{tag}.beam.jsonl").open("w", encoding="utf-8") as stream:
        for key, candidates in beams.items():
            stream.write(json.dumps({"id": key, "beam": candidates}, ensure_ascii=False) + "\n")
    decoding = {"checkpoint": str(args.checkpoint), "checkpoint_step": state.get("step"), "regime": args.regime,
                "beam": args.beam, "context": args.context,
                "lengths": args.lengths if args.regime == "unknown_length" else None,
                "precision": cfg.precision, "order": "confidence", "seconds": seconds, "examples": len(rows)}
    write_outputs(out, tag, predictions, args.split, args.final, decoding)


if __name__ == "__main__":
    main()
