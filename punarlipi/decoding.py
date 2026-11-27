"""Beam search for gaps of known and unknown length."""
from __future__ import annotations

import contextlib
import unicodedata

import torch

from . import corpus
from .data import MASK, TARGET, collate


def autocast(device, precision):
    if precision in ("bf16", "fp16") and device.type in ("mps", "cuda"):
        dtype = torch.bfloat16 if precision == "bf16" else torch.float16
        return torch.autocast(device.type, dtype=dtype)
    return contextlib.nullcontext()


def log_probs(model, chars, words, allowed, precision, head="restore"):
    with autocast(chars.device, precision):
        hidden = model.encode(chars, words)
    logits = model.restore_logits(hidden) if head == "restore" else model.length_logits(hidden)
    return torch.log_softmax(logits + allowed, -1)


def crop(units, context):
    """Keep at most `context` units centred on the gap."""
    if not context or len(units) <= context:
        return units
    slots = [i for i, u in enumerate(units) if u in (MASK, TARGET)]
    centre = (slots[0] + slots[-1]) // 2
    start = min(max(0, centre - context // 2), len(units) - context)
    return units[start:start + context]


def unseen_completed_words(units, fill, slots, lexicon, reach=30):
    """Number of completed words touching the gap that never occur in the training text."""
    a, b = max(0, slots[0] - reach), min(len(units), slots[-1] + reach + 1)
    region = list(units[a:b])
    hidden = [False] * len(region)
    for slot, c in zip(slots, fill):
        region[slot - a] = c if c is not None else " "
        hidden[slot - a] = c is None
    plain = "".join(" " if u in corpus.SPECIALS else u for u in region)
    lo, hi = slots[0] - a, slots[-1] - a + 1
    count = 0
    for m in corpus.word_matches(plain):
        s, e = m.span()
        if e < lo or s > hi or any(hidden[max(0, s - 1):e + 1]):
            continue
        count += m.group() not in lexicon
    return count


@torch.no_grad()
def restore_known_length(model, vocab, examples, beam=20, top=20, device=None, max_batch=48,
                         precision="bf16", context=None):
    """Fill the <MASK> positions. Returns up to `top` (text, log-probability) pairs per input."""
    device = device or next(model.parameters()).device
    model.eval()
    allowed = torch.full((vocab.size_char,), float("-inf"), device=device)
    allowed[vocab.output_ids] = 0.0
    jobs = []
    for units in examples:
        units = crop(list(units), context)
        slots = [i for i, u in enumerate(units) if u == MASK]
        jobs.append({"units": units, "slots": slots, "beam": [((-1,) * len(slots), 0.0)],
                     "done": not slots})

    while True:
        active = [(j, s) for j, job in enumerate(jobs) if not job["done"]
                  for s in range(len(job["beam"]))]
        if not active:
            break
        proposals = {}
        for start in range(0, len(active), max_batch):
            chunk = active[start:start + max_batch]
            rows = []
            for j, s in chunk:
                job = jobs[j]
                units = list(job["units"])
                for slot, c in zip(job["slots"], job["beam"][s][0]):
                    if c >= 0:
                        units[slot] = vocab.i2c[c]
                chars, words = vocab.encode(units, [u in corpus.SPECIALS for u in units])
                rows.append({"chars": chars, "words": words})
            tensors = collate(rows, rows_to=max_batch)
            logp = log_probs(model, tensors["chars"].to(device), tensors["words"].to(device),
                             allowed, precision).cpu()
            for k, (j, s) in enumerate(chunk):
                job = jobs[j]
                fill, score = job["beam"][s]
                block = logp[k, [slot + 1 for slot in job["slots"]]]
                for i, c in enumerate(fill):
                    if c >= 0:
                        block[i] = float("-inf")
                values, flat = block.flatten().topk(min(beam, block.numel()))
                for value, index in zip(values.tolist(), flat.tolist()):
                    if value == float("-inf"):
                        break
                    i, c = divmod(index, block.shape[1])
                    new = fill[:i] + (c,) + fill[i + 1:]
                    total = score + value
                    bucket = proposals.setdefault(j, {})
                    if total > bucket.get(new, float("-inf")):
                        bucket[new] = total
        for j, bucket in proposals.items():
            job = jobs[j]
            job["beam"] = sorted(bucket.items(), key=lambda kv: -kv[1])[:beam]
            job["done"] = all(c >= 0 for c in job["beam"][0][0])
    results = []
    for job in jobs:
        seen, ranked = set(), []
        for fill, score in job["beam"]:
            text = unicodedata.normalize("NFC", "".join(vocab.i2c[c] for c in fill))
            if text not in seen:
                seen.add(text)
                ranked.append((text, score))
        results.append(ranked[:top])
    return results


@torch.no_grad()
def length_distribution(model, vocab, examples, device=None, precision="bf16", context=None):
    """examples: unit lists with one <TARGET> marker. Returns log p(n) for n = 0..max_gap."""
    device = device or next(model.parameters()).device
    model.eval()
    out = []
    for start in range(0, len(examples), 32):
        rows, positions = [], []
        for units in examples[start:start + 32]:
            units = crop(list(units), context)
            chars, words = vocab.encode(units, [u in corpus.SPECIALS for u in units])
            rows.append({"chars": chars, "words": words})
            positions.append(units.index(TARGET) + 1)
        tensors = collate(rows, rows_to=32)
        no_empty = torch.zeros(model.length_head.net[-1].out_features, device=device)
        no_empty[0] = float("-inf")  # a gap hides at least one code point
        logp = log_probs(model, tensors["chars"].to(device), tensors["words"].to(device),
                         no_empty, precision, head="length").cpu()
        out.extend(logp[k, position] for k, position in enumerate(positions))
    return out


def restore_unknown_length(model, vocab, examples, beam=20, top=20, lengths=3, **kwargs):
    """examples: unit lists with <TARGET> followed by a damage-type marker."""
    dists = length_distribution(model, vocab, examples, device=kwargs.get("device"),
                                precision=kwargs.get("precision", "bf16"),
                                context=kwargs.get("context"))
    jobs, owners = [], []
    for e, (units, logp) in enumerate(zip(examples, dists)):
        position = units.index(TARGET)
        for n in logp.topk(lengths).indices.tolist():
            jobs.append(units[:position] + [MASK] * n + units[position + 2:])
            owners.append((e, float(logp[n])))
    decoded = restore_known_length(model, vocab, jobs, beam=beam, top=top, **kwargs)
    merged = [dict() for _ in examples]
    for (e, length_score), ranked in zip(owners, decoded):
        for text, score in ranked:
            total = length_score + score
            if total > merged[e].get(text, float("-inf")):
                merged[e][text] = total
    return [sorted(m.items(), key=lambda kv: -kv[1])[:top] for m in merged]
