from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import random
import time

import torch
from transformers import T5ForConditionalGeneration
from transformers.optimization import Adafactor

from common import PROJECT, autocast, load_rows, machine, pick_device, seed_everything, \
    validation_gold, validation_subset
from byt5_data import Seq2SeqStream, collate, teacher_forced_rows
from punarlipi.config import Config


def release(device):
    """Release cached GPU memory on Apple silicon."""
    if device.type == "mps":
        torch.mps.empty_cache()


@torch.no_grad()
def evaluate(model, sets, device, batch=8):
    model.eval()
    release(device)
    report = {}
    for regime, rows in sets.items():
        stats = defaultdict(lambda: [0.0, 0, 0, 0])  # NLL, code points, gaps, gaps with every byte correct
        order = sorted(range(len(rows)), key=lambda i: len(rows[i]["input_ids"]))
        for start in range(0, len(order), batch):
            chunk = [rows[i] for i in order[start:start + batch]]
            tensors = collate(chunk)
            with autocast(device):
                logits = model(input_ids=tensors["input_ids"].to(device),
                               attention_mask=tensors["attention_mask"].to(device),
                               labels=tensors["labels"].to(device)).logits
            logp = torch.log_softmax(logits.float(), -1).cpu()
            for k, row in enumerate(chunk):
                n = len(row["labels"])
                gold = tensors["labels"][k, 1:n - 1]  # gap bytes and the closing sentinel
                scores = logp[k, 1:n - 1]
                nll = -float(scores.gather(1, gold[:, None]).sum())
                exact = bool((scores.argmax(-1) == gold).all())
                for key in (row["task"], "all"):
                    s = stats[key]
                    s[0] += nll
                    s[1] += row["codepoints"]
                    s[2] += 1
                    s[3] += exact
        report[regime] = {key: {"nll_per_codepoint": s[0] / s[1], "greedy_exact": s[3] / s[2], "gaps": s[2]}
                          for key, s in stats.items()}
    release(device)
    model.train()
    return report


def learning_rate(args, step):
    """Linear warm-up, then a constant rate or cosine decay to 5% of the peak."""
    if step < args.warmup:
        return args.lr * step / args.warmup
    if args.schedule == "constant":
        return args.lr
    progress = min(1.0, (step - args.warmup) / max(1, args.horizon - args.warmup))
    return args.lr * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * progress)))


def batches(loader, micro_batch, rng):
    """Sort groups of 32 micro-batches by length so that each micro-batch has similar lengths."""
    for group in loader:
        group.sort(key=lambda r: len(r["input_ids"]))
        chunks = [group[i:i + micro_batch] for i in range(0, len(group), micro_batch)]
        rng.shuffle(chunks)
        for chunk in chunks:
            yield collate(chunk)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--init", required=True, help="google/byt5-small or Vacaspati/BanglaByT5")
    parser.add_argument("--out", required=True, help="run directory for the log and checkpoints")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--schedule", choices=("constant", "cosine"), default="cosine")
    parser.add_argument("--horizon", type=int, default=1304, help="cosine: steps over which the rate decays")
    parser.add_argument("--micro-batch", type=int, default=2)
    parser.add_argument("--accum", type=int, default=32, help="micro-batches per optimiser step")
    parser.add_argument("--max-hours", type=float, default=14.0)
    parser.add_argument("--max-steps", type=int, default=1304)
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--max-gaps", type=int, default=12)
    parser.add_argument("--known-prob", type=float, default=0.5)
    parser.add_argument("--dropout", type=float, default=0.0, help="dropout rate during fine-tuning")
    parser.add_argument("--val-per-task", type=int, default=150)
    parser.add_argument("--augmentation", default="configs/punarlipi_phase2.json",
                        help="PunarLipi config whose text corruption settings are reused")
    parser.add_argument("--seed", type=int, default=4)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    seed_everything(args.seed)
    device = pick_device()
    cfg = Config.load(PROJECT / args.augmentation)
    work = Path(args.out)
    work.mkdir(parents=True, exist_ok=True)

    model = T5ForConditionalGeneration.from_pretrained(args.init, dropout_rate=args.dropout)
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.to(device).train()
    optimizer = Adafactor(model.parameters(), lr=args.lr, scale_parameter=False,
                          relative_step=False, warmup_init=False, clip_threshold=1.0)
    state = {"step": 0, "samples": 0, "train_seconds": 0.0, "eval_seconds": 0.0,
             "best_score": float("inf"), "best_step": 0, "bad_evals": 0}
    if args.resume and (work / "last.pt").exists():
        blob = torch.load(work / "last.pt", map_location="cpu")
        model.load_state_dict(blob["model"])
        optimizer.load_state_dict(blob["optimizer"])
        state.update(blob["state"])
    parameters = sum(p.numel() for p in model.parameters())
    stream = Seq2SeqStream(cfg, seed=(args.seed, state["step"]), max_gaps=args.max_gaps,
                           known_prob=args.known_prob)
    windows = len(stream.texts)
    meta = {"args": vars(args), "augmentation": {k: getattr(cfg, k) for k in (
                "line_swap_prob", "line_swap_rate", "word_delete_prob", "word_delete_rate", "clip_prob",
                "ctx_min", "ctx_max", "span_max_graphemes")},
            "parameters": parameters, "device": str(device), "training_windows": windows, **machine()}
    (work / "config.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps({k: meta[k] for k in ("parameters", "device", "training_windows")}), flush=True)

    gold, subset = validation_gold(), validation_subset(args.val_per_task)
    sets = {regime: teacher_forced_rows([r for r in load_rows("validation", regime) if r["id"] in subset], gold)
            for regime in ("known_length", "unknown_length")}
    loader = torch.utils.data.DataLoader(stream, batch_size=args.micro_batch * 32, collate_fn=list,
                                         num_workers=args.workers, persistent_workers=args.workers > 0,
                                         prefetch_factor=2 if args.workers else None)
    batch_iter = batches(loader, args.micro_batch, random.Random(args.seed + state["step"]))
    log = (work / "log.jsonl").open("a", encoding="utf-8")
    if state["step"] == 0:  # the pretrained weights are scored and can be selected
        start = time.time()
        report = evaluate(model, sets, device)
        state["eval_seconds"] += time.time() - start
        score = sum(report[r]["all"]["nll_per_codepoint"] for r in report) / len(report)
        state.update(best_score=score, best_step=0)
        log.write(json.dumps({"step": 0, "samples": 0, "epochs": 0.0, "lr": 0.0, "train_hours": 0.0,
                              "eval_hours": state["eval_seconds"] / 3600, "train": {}, "validation": report,
                              "score": score, "improved": True}) + "\n")
        log.flush()
        print(f"step 0 (pretrained weights) | val nll/cp known {report['known_length']['all']['nll_per_codepoint']:.4f} "
              f"unknown {report['unknown_length']['all']['nll_per_codepoint']:.4f}", flush=True)
        model.save_pretrained(work / "best", safe_serialization=True)
        (work / "best" / "state.json").write_text(json.dumps(state) + "\n")
    running, count = defaultdict(float), 0
    tick = time.time()
    consecutive_oom = 0
    while True:
        lr = learning_rate(args, state["step"] + 1)
        for group in optimizer.param_groups:
            group["lr"] = lr
        try:
            for _ in range(args.accum):
                batch = {k: v.to(device) for k, v in next(batch_iter).items()}
                with autocast(device):  # one encoder pass per window, one decoder row per gap
                    enc = model.encoder(input_ids=batch["input_ids"],
                                        attention_mask=batch["attention_mask"]).last_hidden_state
                    loss = model(encoder_outputs=(enc.index_select(0, batch["owner"]),),
                                 attention_mask=batch["attention_mask"].index_select(0, batch["owner"]),
                                 decoder_input_ids=batch["decoder_input_ids"], labels=batch["labels"]).loss
                (loss / args.accum).backward()
                state["samples"] += batch["input_ids"].shape[0]
                running["loss"] += float(loss.detach())
                count += 1
        except RuntimeError as error:  # a very long batch can exceed the GPU memory
            if "out of memory" not in str(error):
                raise
            optimizer.zero_grad(set_to_none=True)
            release(device)
            state["skipped_steps"] = state.get("skipped_steps", 0) + 1
            consecutive_oom += 1
            print(f"  out of memory at step {state['step']}; step skipped", flush=True)
            if consecutive_oom >= 5:
                raise RuntimeError("five consecutive out-of-memory steps") from error
            continue
        consecutive_oom = 0
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        state["step"] += 1
        if state["step"] % 10 == 0:
            release(device)
        if state["step"] % 50 == 0:
            elapsed = state["train_seconds"] + time.time() - tick
            print(f"  step {state['step']} {elapsed / 3600:.2f}h loss {running['loss'] / count:.4f}", flush=True)
        over_time = state["train_seconds"] + time.time() - tick > args.max_hours * 3600
        finished = state["step"] >= args.max_steps or over_time
        if state["step"] % args.eval_every and not finished:
            continue
        state["train_seconds"] += time.time() - tick
        tick = time.time()
        report = evaluate(model, sets, device)
        state["eval_seconds"] += time.time() - tick
        score = sum(report[r]["all"]["nll_per_codepoint"] for r in report) / len(report)
        improved = score < state["best_score"]
        if improved:
            state.update(best_score=score, best_step=state["step"])
        if score < state.get("best_trained", float("inf")):  # patience counts fine-tuned steps only
            state.update(best_trained=score, bad_evals=0)
        else:
            state["bad_evals"] += 1
        record = {"step": state["step"], "samples": state["samples"], "epochs": state["samples"] / windows,
                  "lr": lr, "train_hours": state["train_seconds"] / 3600, "eval_hours": state["eval_seconds"] / 3600,
                  "train": {k: v / count for k, v in running.items()}, "validation": report,
                  "score": score, "improved": improved}
        log.write(json.dumps(record) + "\n")
        log.flush()
        print(f"step {state['step']} ep {record['epochs']:.1f} h {record['train_hours']:.2f} "
              f"loss {record['train']['loss']:.4f} | val nll/cp known {report['known_length']['all']['nll_per_codepoint']:.4f} "
              f"unknown {report['unknown_length']['all']['nll_per_codepoint']:.4f} greedy exact known "
              f"{report['known_length']['all']['greedy_exact']:.4f} unknown "
              f"{report['unknown_length']['all']['greedy_exact']:.4f}{' *' if improved else ''}", flush=True)
        running, count = defaultdict(float), 0
        if improved:
            model.save_pretrained(work / "best", safe_serialization=True)
            (work / "best" / "state.json").write_text(json.dumps(state) + "\n")
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "state": state},
                   work / "last.pt.tmp")
        (work / "last.pt.tmp").replace(work / "last.pt")
        stop = finished or (args.patience and state["bad_evals"] >= args.patience)
        tick = time.time()
        if stop:
            break
    summary = {**meta, **state, "train_hours": state["train_seconds"] / 3600,
               "eval_hours": state["eval_seconds"] / 3600, "epochs": state["samples"] / windows,
               "stopped_by": "max_steps" if state["step"] >= args.max_steps else
               "max_hours" if over_time else "patience", "checkpoint": str(work / "best")}
    (work / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: summary[k] for k in ("step", "epochs", "train_hours", "best_score", "best_step",
                                             "stopped_by")}), flush=True)


if __name__ == "__main__":
    main()
