"""Paths and helpers shared by the fine-tuned baselines (BanglaBERT, ByT5-small, BanglaByT5)."""
from __future__ import annotations

import contextlib
import json
import platform
import random
import sys
from pathlib import Path

import torch

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from punarlipi import corpus  # noqa: E402
from punarlipi.data import DATASET, read_inputs  # noqa: E402
from punarlipi.evaluation import headline, score  # noqa: E402

INPUTS = {"known_length": "{split}.known_length.inputs.jsonl", "unknown_length": "{split}.inputs.jsonl"}
TASKS = ("partial_letter", "partial_word", "whole_word_gap", "contiguous_span")


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def autocast(device, enabled=True):
    if enabled and device.type in ("mps", "cuda"):
        return torch.autocast(device.type, dtype=torch.bfloat16)
    return contextlib.nullcontext()


def seed_everything(seed):
    random.seed(seed)
    torch.manual_seed(seed)


def load_rows(split, regime):
    return list(read_inputs(DATASET / "evaluation" / INPUTS[regime].format(split=split)))


def validation_gold():
    return {g["id"]: g for g in corpus.jsonl(DATASET / "evaluation/validation.gold.jsonl")}


def validation_subset(per_task=150, seed=1729):
    """A fixed sample of validation ids, `per_task` from each task, for checkpoint selection."""
    by_task = {}
    for g in corpus.jsonl(DATASET / "evaluation/validation.gold.jsonl"):
        by_task.setdefault(g["task"], []).append(g["id"])
    rng = random.Random(seed)
    chosen = []
    for task in TASKS:
        ids = sorted(by_task[task])
        rng.shuffle(ids)
        chosen += ids[:per_task]
    return set(chosen)


def write_outputs(out, tag, predictions, split, final, decoding):
    """Write the predictions and score them (the test split only with --final)."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with (out / f"{tag}.predictions.jsonl").open("w", encoding="utf-8") as stream:
        for key, candidates in predictions.items():
            stream.write(json.dumps({"id": key, "candidates": candidates}, ensure_ascii=False) + "\n")
    if split == "test" and not final:
        print("Predictions written; pass --final to score the test split.")
        return None
    gold = [g for g in corpus.jsonl(DATASET / f"evaluation/{split}.gold.jsonl") if g["id"] in predictions]
    metrics = score(gold, predictions)
    metrics["decoding"] = decoding
    (out / f"{tag}.metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(headline(metrics), indent=1))
    return metrics


def machine():
    return {"machine": platform.platform(), "processor": platform.processor(), "torch": torch.__version__,
            "python": platform.python_version()}
