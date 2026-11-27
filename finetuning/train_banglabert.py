from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import time

import numpy as np
import torch

from common import machine, pick_device
from banglabert_model import BanglaBertRestorer
from punarlipi.config import Config
from punarlipi.data import TrainStream, Vocab, known_length_split
from punarlipi.decoding import crop
from punarlipi.evaluation import single_pass_metrics
from punarlipi.optim import learning_rate, make_optimizer
from train import batches, compute_losses


def save(path, model, cfg, state, args, optimizer=None):
    blob = {"model": model.state_dict(), "config": cfg.to_dict(), "pretrained": args.pretrained,
            "added_tokens": model.added_tokens, "state": dict(state)}
    if optimizer is not None:
        blob["optimizer"] = optimizer.state_dict()
    tmp = path.with_suffix(".tmp")
    torch.save(blob, tmp)
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--set", nargs="*", default=[], help="overrides, e.g. lr=1e-4 max_hours=0.3")
    parser.add_argument("--pretrained", default="csebuetnlp/banglabert")
    parser.add_argument("--out", required=True, help="run directory for the log and checkpoints")
    parser.add_argument("--no-checkpointing", action="store_true", help="disable gradient checkpointing")
    parser.add_argument("--val-limit", type=int, default=0, help="score only the first N validation inputs")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    cfg = Config.load(args.config, args.set)
    work = Path(args.out)
    work.mkdir(parents=True, exist_ok=True)
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    device = pick_device()
    vocab = Vocab()
    model = BanglaBertRestorer(vocab, args.pretrained, d_head=cfg.d_head, max_gap=cfg.max_gap,
                               dropout=cfg.dropout, gradient_checkpointing=not args.no_checkpointing).to(device)
    optimizer = make_optimizer(cfg, model.parameters())
    state = {"step": 0, "samples": 0, "train_seconds": 0.0, "eval_seconds": 0.0,
             "best_score": -1.0, "best_step": 0, "bad_evals": 0}
    if args.resume and (work / "last.pt").exists():
        blob = torch.load(work / "last.pt", map_location="cpu")
        model.load_state_dict(blob["model"])
        optimizer.load_state_dict(blob["optimizer"])
        state.update(blob["state"])
    stream = TrainStream(cfg, seed=(cfg.seed, state["step"]))
    windows = len(stream.texts)
    parameters = sum(p.numel() for p in model.parameters())
    meta = {"config": cfg.to_dict(), "pretrained": args.pretrained, "added_tokens": model.added_tokens,
            "parameters": parameters, "device": str(device), "training_windows": windows, **machine()}
    (work / "config.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({k: meta[k] for k in ("parameters", "device", "training_windows")}), flush=True)

    val_rows = [dict(r, units=crop(r["units"], cfg.eval_context or None))
                for r in known_length_split("validation")]
    if args.val_limit:
        val_rows = val_rows[:args.val_limit]
    loader = torch.utils.data.DataLoader(
        stream, batch_size=cfg.batch_size * 8, collate_fn=list, num_workers=cfg.workers,
        persistent_workers=cfg.workers > 0, prefetch_factor=4 if cfg.workers else None)
    batch_iter = batches(cfg, loader, random.Random(cfg.seed + state["step"]))
    log = (work / "log.jsonl").open("a", encoding="utf-8")
    running, count = defaultdict(float), 0
    tick = time.time()
    model.train()
    consecutive_oom = 0
    while True:
        lr = learning_rate(cfg, state["step"] + 1)
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        try:
            for _ in range(cfg.grad_accum):
                batch = next(batch_iter)
                total, parts = compute_losses(model, batch, cfg, device)
                (total / cfg.grad_accum).backward()
                state["samples"] += batch["chars"].shape[0]
                for key, value in parts.items():
                    running[key] += value.detach()
                count += 1
        except RuntimeError as error:  # a very long batch can exceed the GPU memory
            if "out of memory" not in str(error):
                raise
            optimizer.zero_grad(set_to_none=True)
            if device.type == "mps":
                torch.mps.empty_cache()
            state["skipped_steps"] = state.get("skipped_steps", 0) + 1
            consecutive_oom += 1
            print(f"  out of memory at step {state['step']}; step skipped", flush=True)
            if consecutive_oom >= 5:
                raise RuntimeError("five consecutive out-of-memory steps") from error
            continue
        consecutive_oom = 0
        if cfg.clip_norm:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip_norm)
        optimizer.step()
        state["step"] += 1
        if state["step"] % 250 == 0:
            elapsed = state["train_seconds"] + time.time() - tick
            print(f"  step {state['step']} {elapsed / 3600:.2f}h loss {float(running['restore']) / count:.3f}",
                  flush=True)
            if device.type == "mps":
                torch.mps.empty_cache()
        over_time = state["train_seconds"] + time.time() - tick > cfg.max_hours * 3600
        finished = state["step"] >= cfg.max_steps or over_time
        if state["step"] % cfg.eval_every and not finished:
            continue
        state["train_seconds"] += time.time() - tick
        tick = time.time()
        metrics = single_pass_metrics(model, vocab, val_rows, device, batch=32, precision=cfg.precision)
        model.train()
        state["eval_seconds"] += time.time() - tick
        score = metrics["all"]["char_acc"]
        improved = score > state["best_score"]
        if improved:
            state.update(best_score=score, best_step=state["step"], bad_evals=0)
        else:
            state["bad_evals"] += 1
        record = {"step": state["step"], "samples": state["samples"], "epochs": state["samples"] / windows,
                  "lr": lr, "train_hours": state["train_seconds"] / 3600, "eval_hours": state["eval_seconds"] / 3600,
                  "train": {k: float(v) / count for k, v in running.items()}, "validation": metrics,
                  "score": score, "improved": improved}
        log.write(json.dumps(record) + "\n")
        log.flush()
        print(f"step {state['step']} ep {record['epochs']:.1f} h {record['train_hours']:.2f} "
              f"loss {record['train']['restore']:.3f} acc {record['train']['restore_acc']:.3f} | "
              f"val char {score:.4f} gap {metrics['all']['gap_acc_parallel']:.4f} "
              f"span {metrics['contiguous_span']['gap_acc_parallel']:.4f}{' *' if improved else ''}", flush=True)
        running, count = defaultdict(float), 0
        if improved:
            save(work / "best.pt", model, cfg, state, args)
        save(work / "last.pt", model, cfg, state, args, optimizer)
        stop = finished or (cfg.patience and state["bad_evals"] >= cfg.patience)
        tick = time.time()
        if stop:
            break
    summary = {**meta, **state, "train_hours": state["train_seconds"] / 3600,
               "eval_hours": state["eval_seconds"] / 3600, "epochs": state["samples"] / windows,
               "stopped_by": "max_steps" if state["step"] >= cfg.max_steps else
               "max_hours" if over_time else "patience", "checkpoint": str(work / "best.pt")}
    (work / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({k: summary[k] for k in ("step", "epochs", "train_hours", "best_score", "best_step",
                                             "stopped_by")}), flush=True)


if __name__ == "__main__":
    main()
