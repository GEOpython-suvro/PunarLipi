"""Train PunarLipi or the BiLSTM baseline."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import platform
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from punarlipi.config import Config
from punarlipi.data import TrainStream, Vocab, collate, known_length_split
from punarlipi.decoding import autocast, crop
from punarlipi.evaluation import single_pass_metrics
from punarlipi.model import build_model
from punarlipi.optim import learning_rate, make_optimizer


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def batches(cfg, loader, rng):
    """Sort groups of eight batches by length so that each batch has similar lengths."""
    for group in loader:
        group.sort(key=lambda r: len(r["chars"]))
        chunks = [group[i:i + cfg.batch_size] for i in range(0, len(group), cfg.batch_size)]
        rng.shuffle(chunks)
        for chunk in chunks:
            yield collate(chunk)


def compute_losses(model, batch, cfg, device):
    """Weighted restoration, line-order and gap-length losses; unlabelled positions are ignored."""
    chars, words = batch["chars"].to(device), batch["words"].to(device)
    with autocast(device, cfg.precision):
        hidden = model.encode(chars, words)
    labels = batch["labels"].to(device).flatten()
    logits = model.restore_logits(hidden).flatten(0, 1)
    parts = {"restore": F.cross_entropy(logits, labels, ignore_index=-100,
                                        label_smoothing=cfg.label_smoothing)}
    sel = labels != -100
    parts["restore_acc"] = ((logits.argmax(-1) == labels) & sel).sum() / sel.sum()
    total = cfg.w_restore * parts["restore"]
    for key, head, weight in (("nsp", model.nsp_logits, cfg.w_nsp),
                              ("length", model.length_logits, cfg.w_length)):
        target = batch[key].to(device).flatten()
        if weight and bool((target != -100).any()):
            parts[key] = F.cross_entropy(head(hidden).flatten(0, 1), target, ignore_index=-100)
            total = total + weight * parts[key]
    return total, parts


def save(path, model, cfg, state, optimizer=None):
    blob = {"model": model.state_dict(), "config": cfg.to_dict(), "state": dict(state)}
    if optimizer is not None:
        blob["optimizer"] = optimizer.state_dict()
    tmp = Path(str(path) + ".tmp")
    torch.save(blob, tmp)
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config")
    parser.add_argument("--set", nargs="*", default=[], help="overrides, e.g. layers=6 lr=5e-4")
    parser.add_argument("--out", required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--init", help="start from the weights of this checkpoint with a new optimiser")
    args = parser.parse_args()

    cfg = Config.load(args.config, args.set)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    device = pick_device()
    vocab = Vocab()
    model = build_model(cfg, vocab).to(device)
    optimizer = make_optimizer(cfg, model.parameters())
    state = {"step": 0, "samples": 0, "train_seconds": 0.0, "eval_seconds": 0.0,
             "best_score": -1.0, "best_step": 0, "bad_evals": 0}
    if args.init:
        model.load_state_dict(torch.load(args.init, map_location=device)["model"])
    if args.resume and (out / "last.pt").exists():
        blob = torch.load(out / "last.pt", map_location=device)
        model.load_state_dict(blob["model"])
        optimizer.load_state_dict(blob["optimizer"])
        state.update(blob["state"])
    stream = TrainStream(cfg, seed=(cfg.seed, state["step"]))
    windows = len(stream.texts)
    parameters = sum(p.numel() for p in model.parameters())
    meta = {"config": cfg.to_dict(), "parameters": parameters, "device": str(device),
            "init": args.init,
            "machine": platform.platform(), "processor": platform.processor(),
            "torch": torch.__version__, "training_windows": windows}
    (out / "config.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({k: meta[k] for k in ("parameters", "device", "training_windows")}), flush=True)

    val_rows = [dict(r, units=crop(r["units"], cfg.eval_context or None))
                for r in known_length_split("validation")]
    loader = torch.utils.data.DataLoader(
        stream, batch_size=cfg.batch_size * 8, collate_fn=list, num_workers=cfg.workers,
        persistent_workers=cfg.workers > 0, prefetch_factor=4 if cfg.workers else None)
    batch_iter = batches(cfg, loader, random.Random(cfg.seed + state["step"]))
    log = (out / "log.jsonl").open("a", encoding="utf-8")
    running, count = defaultdict(float), 0
    tick = time.time()
    model.train()
    while True:
        lr = learning_rate(cfg, state["step"] + 1)
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        for _ in range(cfg.grad_accum):
            batch = next(batch_iter)
            total, parts = compute_losses(model, batch, cfg, device)
            (total / cfg.grad_accum).backward()
            state["samples"] += batch["chars"].shape[0]
            for key, value in parts.items():
                running[key] += value.detach()
            count += 1
        if cfg.clip_norm:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip_norm)
        optimizer.step()
        state["step"] += 1

        if state["step"] % 250 == 0:
            elapsed = state["train_seconds"] + time.time() - tick
            print(f"  step {state['step']} {elapsed / 3600:.2f}h "
                  f"loss {float(running['restore']) / count:.3f}", flush=True)
        over_time = state["train_seconds"] + time.time() - tick > cfg.max_hours * 3600
        finished = state["step"] >= cfg.max_steps or over_time
        if state["step"] % cfg.eval_every and not finished:
            continue
        state["train_seconds"] += time.time() - tick
        tick = time.time()
        metrics = single_pass_metrics(model, vocab, val_rows, device, precision=cfg.precision)
        model.train()
        state["eval_seconds"] += time.time() - tick
        score = metrics["all"]["char_acc"]
        improved = score > state["best_score"]
        if improved:
            state.update(best_score=score, best_step=state["step"], bad_evals=0)
        else:
            state["bad_evals"] += 1
        record = {"step": state["step"], "samples": state["samples"],
                  "epochs": state["samples"] / windows, "lr": lr,
                  "train_hours": state["train_seconds"] / 3600,
                  "eval_hours": state["eval_seconds"] / 3600,
                  "train": {k: float(v) / count for k, v in running.items()},
                  "validation": metrics, "score": score, "improved": improved}
        log.write(json.dumps(record) + "\n")
        log.flush()
        print(f"step {state['step']} ep {record['epochs']:.1f} h {record['train_hours']:.2f} "
              f"loss {record['train']['restore']:.3f} acc {record['train']['restore_acc']:.3f} | "
              f"val char {score:.4f} gap {metrics['all']['gap_acc_parallel']:.4f} "
              f"span {metrics['contiguous_span']['gap_acc_parallel']:.4f}"
              f"{' *' if improved else ''}", flush=True)
        running, count = defaultdict(float), 0
        if improved:
            save(out / "best.pt", model, cfg, state)
        save(out / "last.pt", model, cfg, state, optimizer)
        stop = finished or (cfg.patience and state["bad_evals"] >= cfg.patience)
        tick = time.time()
        if stop:
            break
    summary = {**meta, **state, "train_hours": state["train_seconds"] / 3600,
               "eval_hours": state["eval_seconds"] / 3600, "epochs": state["samples"] / windows,
               "stopped_by": "max_steps" if state["step"] >= cfg.max_steps else
               "max_hours" if over_time else "patience"}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({k: summary[k] for k in ("step", "epochs", "train_hours", "best_score",
                                             "best_step", "stopped_by")}), flush=True)


if __name__ == "__main__":
    main()
