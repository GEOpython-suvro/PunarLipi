"""Scoring of ranked restorations and the validation measure used during training.
"""
from __future__ import annotations

from collections import defaultdict
import unicodedata

import regex
import torch

from . import corpus
from .data import collate, encode_known_length
from .decoding import autocast


def distance(a, b):
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        current = [i]
        for j, y in enumerate(b, 1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (x != y)))
        previous = current
    return previous[-1]


def aggregate(rows):
    n = len(rows)
    if not n:
        return {"n": 0}
    result = {"n": n}
    for k in (1, 5, 10, 20):
        result[f"top_{k}_exact_match"] = sum(r[f"hit{k}"] for r in rows) / n
    for unit in ("codepoint", "grapheme", "word"):
        reference_length = sum(r[f"{unit}_length"] for r in rows)
        result[f"{unit}_error_rate_micro"] = (sum(r[f"{unit}_edits"] for r in rows) / reference_length
                                               if reference_length else None)
        rates = [r[f"{unit}_edits"] / r[f"{unit}_length"] for r in rows if r[f"{unit}_length"]]
        result[f"{unit}_error_rate_macro_examples"] = sum(rates) / len(rates) if rates else None
    return result


def score(gold_rows, predictions):
    """gold_rows: answers from evaluation/*.gold.jsonl; predictions: {id: [candidate, ...]}."""
    if not gold_rows:
        raise ValueError("No gold rows")
    gold = {r["id"]: r for r in gold_rows}
    if gold.keys() != predictions.keys():
        raise ValueError(f"Prediction ids do not match: missing={len(gold.keys() - predictions.keys())}, "
                         f"extra={len(predictions.keys() - gold.keys())}")
    records = []
    for example_id, truth in gold.items():
        target = unicodedata.normalize("NFC", truth["target_text"])
        candidates = [unicodedata.normalize("NFC", c) for c in predictions[example_id]]
        if not candidates:
            raise ValueError(f"No candidates for {example_id}")
        if len(set(candidates)) != len(candidates):
            raise ValueError(f"Duplicate candidates for {example_id}")
        row = {"task": truth["task"], "target_graphemes": truth["target_graphemes"],
               "target_codepoints": len(target)}
        for k in (1, 5, 10, 20):
            row[f"hit{k}"] = int(target in candidates[:k])
        for unit, gold_units, predicted_units in (
            ("codepoint", list(target), list(candidates[0])),
            ("grapheme", regex.findall(r"\X", target), regex.findall(r"\X", candidates[0])),
            ("word", [m.group() for m in corpus.word_matches(target)],
             [m.group() for m in corpus.word_matches(candidates[0])]),
        ):
            row[f"{unit}_edits"] = distance(gold_units, predicted_units)
            row[f"{unit}_length"] = len(gold_units)
        records.append(row)
    by_task = {}
    for task in sorted({r["task"] for r in records}):
        rows = [r for r in records if r["task"] == task]
        lengths = {str(size): aggregate([r for r in rows if r["target_graphemes"] == size])
                   for size in sorted({r["target_graphemes"] for r in rows})}
        by_task[task] = {
            "aggregate": aggregate(rows), "by_target_graphemes": lengths,
            "top_1_macro_over_observed_length_bins": sum(v["top_1_exact_match"] for v in lengths.values()) / len(lengths),
            "top_20_macro_over_observed_length_bins": sum(v["top_20_exact_match"] for v in lengths.values()) / len(lengths),
            "codepoint_cer_macro_over_grapheme_length_bins":
                sum(v["codepoint_error_rate_macro_examples"] for v in lengths.values()) / len(lengths)}
    return {"overall": aggregate(records), "by_task": by_task}


def headline(metrics):
    """Macro top-1, top-20 and CER per task, with the pooled (micro) top-1 and top-20."""
    out = {}
    for task, m in metrics["by_task"].items():
        out[task] = {"top1_macro": m["top_1_macro_over_observed_length_bins"],
                     "top20_macro": m["top_20_macro_over_observed_length_bins"],
                     "cer_macro": m["codepoint_cer_macro_over_grapheme_length_bins"],
                     "top1_micro": m["aggregate"]["top_1_exact_match"],
                     "top20_micro": m["aggregate"]["top_20_exact_match"],
                     "n": m["aggregate"]["n"]}
    return out


@torch.no_grad()
def single_pass_metrics(model, vocab, rows, device, batch=64, precision="bf16"):
    """Character accuracy and loss on the validation gaps, predicted in one pass."""
    model.eval()
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["units"]))
    stats = defaultdict(lambda: [0.0, 0, 0, 0, 0])  # loss, characters, correct, gaps, gaps correct
    allowed = torch.full((vocab.size_char,), float("-inf"), device=device)
    allowed[vocab.output_ids] = 0.0
    for start in range(0, len(order), batch):
        chunk = [rows[i] for i in order[start:start + batch]]
        tensors = collate([encode_known_length(r, vocab) for r in chunk], rows_to=batch)
        with autocast(device, precision):
            hidden = model.encode(tensors["chars"].to(device), tensors["words"].to(device))
        logp = torch.log_softmax(model.restore_logits(hidden) + allowed, -1).cpu()
        labels = tensors["labels"]
        for k, row in enumerate(chunk):
            sel = labels[k] != -100
            gold = labels[k][sel]
            scores = logp[k][sel]
            loss = -scores.gather(1, gold[:, None]).sum()
            hit = scores.argmax(-1) == gold
            for key in (row["task"], "all"):
                s = stats[key]
                s[0] += float(loss)
                s[1] += int(sel.sum())
                s[2] += int(hit.sum())
                s[3] += 1
                s[4] += int(bool(hit.all()))
    return {key: {"loss": s[0] / s[1], "char_acc": s[2] / s[1], "gap_acc_parallel": s[4] / s[3],
                  "gaps": s[3]} for key, s in stats.items()}
