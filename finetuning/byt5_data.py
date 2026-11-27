from __future__ import annotations

from pathlib import Path
import random

import torch

from common import DATASET, corpus
from punarlipi.data import KINDS, MASK, TARGET, augment, graphemes, sample_span
from punarlipi.decoding import crop

PAD, EOS, START = 0, 1, 0
SENTINEL = 258
# Damage-type markers use ids 259 to 262, which no byte or sentinel uses.
MARKER_ID = {"<LU>": 259, "<WU>": 260, "<GAP>": 261, "<SPAN>": 262}
KIND_MARKER = [corpus.TASK_MARKER[k] for k in KINDS]
MAX_GAP_CODEPOINTS = 64


def byte_ids(text):
    return [b + 3 for b in text.encode("utf-8")]


def encode_units(units, context=256):
    """Encoder ids of one input (a unit list with one gap)."""
    out = []
    for unit in crop(list(units), context):
        if unit in (MASK, TARGET):
            out.append(SENTINEL)
        elif unit in MARKER_ID:
            out.append(MARKER_ID[unit])
        elif unit in corpus.SPECIALS:
            raise ValueError(f"Unexpected marker {unit}")
        else:
            out.extend(byte_ids(unit))
    return out + [EOS]


def make_example(text, rng, cfg, max_gaps=12, known_prob=0.5):
    """One corrupted training window with one target per gap, or None."""
    text, _ = augment(text, rng, cfg)
    gs = graphemes(text)
    starts, ends = [a for a, _ in gs], [b for _, b in gs]
    words = [m.span() for m in corpus.word_matches(text)]
    wanted = rng.randint(1, max_gaps)
    known = rng.random() < known_prob
    gaps, blocked = [], set()
    for _ in range(40):
        if len(gaps) == wanted:
            break
        span = sample_span(text, starts, ends, words, rng, cfg.span_max_graphemes)
        if not span:
            continue
        a, b, kind = span
        if b - a > MAX_GAP_CODEPOINTS or blocked.intersection(range(a - 1, b + 1)):
            continue
        gaps.append(span)
        blocked.update(range(a - 1, b + 1))
    if not gaps:
        return None
    gaps.sort()
    source, pos = [], 0
    for i, (a, b, kind) in enumerate(gaps):
        source += byte_ids(text[pos:a])
        source += [SENTINEL - i] * (b - a) if known else [SENTINEL - i, MARKER_ID[KIND_MARKER[kind]]]
        pos = b
    source += byte_ids(text[pos:]) + [EOS]
    return {"input_ids": source, "targets": [[SENTINEL - i] + byte_ids(text[a:b]) + [SENTINEL - i - 1, EOS]
                                             for i, (a, b, _) in enumerate(gaps)]}


class Seq2SeqStream(torch.utils.data.IterableDataset):
    """Endless stream of freshly corrupted training examples."""

    def __init__(self, cfg, seed, max_gaps=12, known_prob=0.5, dataset=DATASET):
        self.cfg, self.seed, self.max_gaps, self.known_prob = cfg, seed, max_gaps, known_prob
        self.texts = [w["text"] for w in corpus.jsonl(Path(dataset) / "windows/train.jsonl")]

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        rng = random.Random(corpus.stable_seed(self.seed, info.id if info else 0))
        while True:
            order = list(range(len(self.texts)))
            rng.shuffle(order)
            for i in order:
                example = make_example(self.texts[i], rng, self.cfg, self.max_gaps, self.known_prob)
                if example:
                    yield example


def round_up(n, multiple):
    return (n + multiple - 1) // multiple * multiple


def collate(rows, input_multiple=128, label_multiple=64):
    """Pad to multiples of a few fixed widths."""
    width = round_up(max(len(r["input_ids"]) for r in rows), input_multiple)
    batch = {"input_ids": torch.tensor([r["input_ids"] + [PAD] * (width - len(r["input_ids"])) for r in rows]),
             "attention_mask": torch.tensor([[1] * len(r["input_ids"]) + [0] * (width - len(r["input_ids"]))
                                             for r in rows])}
    if "labels" in rows[0]:
        lw = round_up(max(len(r["labels"]) for r in rows), label_multiple)
        batch["labels"] = torch.tensor([r["labels"] + [-100] * (lw - len(r["labels"])) for r in rows])
    if "targets" in rows[0]:  # one decoder row per gap; `owner` is the encoder row it reads
        targets = [(k, t) for k, r in enumerate(rows) for t in r["targets"]]
        lw = round_up(max(len(t) for _, t in targets), 32)
        # Pad the number of rows to a multiple of 8 with ignored rows.
        targets += [(0, [])] * (round_up(len(targets), 8) - len(targets))
        # The opening sentinel is an input, not a training target.
        batch["decoder_input_ids"] = torch.tensor([([START] + t[:-1] if t else []) + [PAD] * (lw - len(t))
                                                   for _, t in targets])
        batch["labels"] = torch.tensor([([-100] + t[1:] if t else []) + [-100] * (lw - len(t)) for _, t in targets])
        batch["owner"] = torch.tensor([k for k, _ in targets])
    return batch


def teacher_forced_rows(rows, gold, context=256):
    """Validation gaps with their answers, for teacher-forced scoring."""
    out = []
    for row in rows:
        target = gold[row["id"]]["target_text"]
        out.append({"id": row["id"], "task": row["task"], "codepoints": len(target),
                     "input_ids": encode_units(row["units"], context),
                     "labels": [SENTINEL] + byte_ids(target) + [SENTINEL - 1, EOS]})
    return out
