from __future__ import annotations

from bisect import bisect_left, bisect_right
from pathlib import Path
import random
import unicodedata

import regex
import torch

from . import corpus

PROJECT = Path(__file__).resolve().parents[1]
DATASET = PROJECT / "dataset"

MASK, TARGET = "<MASK>", "<TARGET>"
KINDS = ("partial_letter", "partial_word", "whole_word_gap", "contiguous_span")
RESTORABLE = regex.compile(r"[\p{L}\p{M}\u200c\u200d '’]")
SPAN_TEXT = regex.compile(r"[\p{L}\p{M}\u200c\u200d '’]+")
BENGALI = regex.compile(r"[\u0980-\u09ff]")


class Vocab:
    """Character and word ids of the dataset vocabularies."""

    def __init__(self, dataset=DATASET):
        self.tok = corpus.Tokenizer.load(dataset)
        self.c2i, self.i2c, self.w2i = self.tok.c2i, self.tok.i2c, self.tok.w2i
        self.pad, self.unk, self.bos, self.eos, self.mask, self.target = (
            self.c2i[t] for t in ("<PAD>", "<UNK>", "<BOS>", "<EOS>", MASK, TARGET))
        self.w_unk, self.w_bos, self.w_eos = (self.w2i[t] for t in ("<UNK>", "<BOS>", "<EOS>"))
        self.size_char, self.size_word = len(self.i2c), len(self.w2i)
        # Characters a restoration may contain.
        self.output_ids = [i for i, t in enumerate(self.i2c)
                           if t not in corpus.SPECIALS and unicodedata.normalize("NFC", t) == t]

    def word_ids(self, units, hidden):
        """Word id of every unit. A word that contains or touches a hidden unit is <UNK>."""
        plain = "".join(" " if h else u for u, h in zip(units, hidden))
        out = [self.w_unk] * len(units)
        for m in corpus.word_matches(plain):
            a, b = m.span()
            if (a and hidden[a - 1]) or (b < len(units) and hidden[b]):
                continue
            out[a:b] = [self.w2i.get(m.group(), self.w_unk)] * (b - a)
        return out

    def encode(self, units, hidden):
        """units: code points or markers; hidden: True for markers and masked code points."""
        chars = [self.bos] + [self.c2i[u] if u in corpus.SPECIALS else self.mask if h
                              else self.c2i.get(u, self.unk) for u, h in zip(units, hidden)]
        words = [self.w_bos] + self.word_ids(units, hidden) + [self.w_eos]
        return chars + [self.eos], words


def graphemes(text):
    return [m.span() for m in regex.finditer(r"\X", text)]


def delete_words(line, rate, rng):
    words = line.split(" ")
    if len(words) < 2:
        return line
    kept = [w for w in words if rng.random() >= rate]
    return " ".join(kept) if kept else rng.choice(words)


def augment(text, rng, cfg):
    """Corrupted text and {line-break offset: 1 if the next line is the true successor, else 0}."""
    lines = text.split("\n")
    order = list(range(len(lines)))
    if len(lines) > 1 and rng.random() < cfg.line_swap_prob:
        for _ in range(int(cfg.line_swap_rate * len(lines))):
            i, j = rng.sample(range(len(lines)), 2)
            order[i], order[j] = order[j], order[i]
    lines = [lines[i] for i in order]
    if rng.random() < cfg.word_delete_prob:
        lines = [delete_words(line, cfg.word_delete_rate, rng) for line in lines]
    text = "\n".join(lines)
    breaks = [i for i, ch in enumerate(text) if ch == "\n"]
    nsp = {pos: int(order[k + 1] == order[k] + 1) for k, pos in enumerate(breaks)}
    if len(text) > cfg.ctx_max or (len(text) > cfg.ctx_min and rng.random() < cfg.clip_prob):
        starts = [a for a, _ in graphemes(text)] + [len(text)]
        size = rng.randint(cfg.ctx_min, min(len(text), cfg.ctx_max))
        first = rng.randint(0, len(text) - size)
        a = starts[bisect_left(starts, first)]
        b = starts[bisect_right(starts, first + size) - 1]
        if b > a:
            text = text[a:b]
            nsp = {p - a: v for p, v in nsp.items() if a <= p < b}
    return text, nsp


def sample_span(text, starts, ends, words, rng, max_graphemes, kind=None):
    """One code-point span shaped like one of the four damage types, or None."""
    kind = rng.randrange(4) if kind is None else kind
    if kind < 3:
        if not words:
            return None
        a, b = words[rng.randrange(len(words))]
        i, j = bisect_left(starts, a), bisect_left(starts, b)
        n = j - i
        if kind == 2:
            return a, b, kind
        if n < kind + 2:
            return None
        count = 1 if kind == 0 else rng.randint(2, min(max_graphemes, n - 1))
        k = i + rng.randrange(n - count + 1)
        return starts[k], min(ends[k + count - 1], b), kind
    count = rng.randint(1, max_graphemes)
    if count > len(starts):
        return None
    k = rng.randrange(len(starts) - count + 1)
    a, b = starts[k], ends[k + count - 1]
    span = text[a:b]
    if (span[0] == " " or span[-1] == " " or not SPAN_TEXT.fullmatch(span)
            or not BENGALI.search(span)):
        return None
    return a, b, kind


def choose_hidden(text, rng, cfg, reserved=()):
    """Choose the code-point offsets to hide in one training sample."""
    pool = [i for i, ch in enumerate(text) if RESTORABLE.match(ch) and i not in reserved]
    if not pool:
        return set()
    gs = graphemes(text)
    starts, ends = [a for a, _ in gs], [b for _, b in gs]
    words = [m.span() for m in corpus.word_matches(text)]
    total = max(1, int(rng.uniform(cfg.mask_rate_min, cfg.mask_rate_max) * len(pool)))
    budget = round(total * cfg.span_ratio)
    singles = total - budget
    hidden, blocked = set(), set(reserved)
    for _ in range(200):
        if budget <= 0 and hidden:
            break
        span = sample_span(text, starts, ends, words, rng, cfg.span_max_graphemes)
        if not span:
            continue
        a, b, _ = span
        if any(i in blocked for i in range(a - 1, b + 1)):
            continue
        hidden.update(range(a, b))
        blocked.update(range(a - 1, b + 1))
        budget -= b - a
    if singles > 0:
        if cfg.char_unit == "codepoint":
            units = [(i, i + 1) for i in pool if i not in blocked]
        else:
            units = [(a, b) for a, b in gs if all(RESTORABLE.match(text[i]) and i not in blocked
                                                  for i in range(a, b))]
        rng.shuffle(units)
        for a, b in units:
            if singles <= 0:
                break
            if cfg.char_unit == "mixed" and b - a > 1 and rng.random() < 0.5:
                i = rng.randrange(a, b)
                a, b = i, rng.randint(i + 1, b)
            hidden.update(range(a, b))
            singles -= b - a
    return hidden


def training_example(text, rng, cfg, vocab):
    text, nsp = augment(text, rng, cfg)
    gs = graphemes(text)
    starts = [a for a, _ in gs]
    ends = [b for _, b in gs]
    words = [m.span() for m in corpus.word_matches(text)]
    blocked = set()
    gap = None
    if cfg.unknown_length_prob and rng.random() < cfg.unknown_length_prob:
        for _ in range(20):
            gap = sample_span(text, starts, ends, words, rng, cfg.span_max_graphemes)
            if gap and gap[1] - gap[0] <= cfg.max_gap:
                break
            gap = None
    if gap:
        blocked.update(range(gap[0] - 1, gap[1] + 1))
    hidden = choose_hidden(text, rng, cfg, blocked)
    # Rows of (unit, hidden, restoration label, line-order label, length label).
    rows = [(ch, i in hidden, vocab.c2i[ch] if i in hidden else -100, nsp.get(i, -100), -100)
            for i, ch in enumerate(text)]
    if gap:
        a, b, kind = gap
        rows[a:b] = [(TARGET, True, -100, -100, b - a),
                     (corpus.TASK_MARKER[KINDS[kind]], True, -100, -100, -100)]
    units, flags, labels, nsp_labels, lengths = map(list, zip(*rows))
    chars, words = vocab.encode(units, flags)
    return {"chars": chars, "words": words, "labels": [-100] + labels + [-100],
            "nsp": [-100] + nsp_labels + [-100], "length": [-100] + lengths + [-100]}


class TrainStream(torch.utils.data.IterableDataset):
    """Endless stream of freshly corrupted training samples."""

    def __init__(self, cfg, seed, dataset=DATASET):
        self.cfg, self.seed, self.dataset = cfg, seed, dataset
        self.texts = [w["text"] for w in corpus.jsonl(Path(dataset) / "windows/train.jsonl")]

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        rng = random.Random(corpus.stable_seed(self.seed, info.id if info else 0))
        vocab = Vocab(self.dataset)
        while True:
            order = list(range(len(self.texts)))
            rng.shuffle(order)
            for i in order:
                yield training_example(self.texts[i], rng, self.cfg, vocab)


# A few fixed widths keep the number of distinct tensor shapes small.
WIDTHS = (256, 512, 768, 832)


def bucket(n):
    return next((w for w in WIDTHS if w >= n), n)


def collate(rows, rows_to=None, width=None):
    """Pad rows to a width bucket and, optionally, the batch to `rows_to` rows."""
    width = width or bucket(max(len(r["chars"]) for r in rows))
    batch = {}
    for key in rows[0]:
        fill = 0 if key in ("chars", "words") else -100
        data = [r[key] + [fill] * (width - len(r[key])) for r in rows]
        data += [[fill] * width] * ((rows_to or len(rows)) - len(rows))
        batch[key] = torch.tensor(data)
    return batch


def read_inputs(path):
    """Validation or test inputs, each with its list of units."""
    for row in corpus.jsonl(path):
        yield {**row, "units": [u for u, _, _ in corpus.units(row["input_text"])]}


def known_length_split(split, dataset=DATASET):
    """Validation inputs with their answers, for checkpoint selection."""
    if split == "test":
        raise ValueError("The test split is not used for checkpoint selection")
    gold = {r["id"]: r for r in corpus.jsonl(Path(dataset) / f"evaluation/{split}.gold.jsonl")}
    rows = []
    for row in read_inputs(Path(dataset) / f"evaluation/{split}.known_length.inputs.jsonl"):
        rows.append({**row, "target": gold[row["id"]]["target_text"],
                     "target_graphemes": gold[row["id"]]["target_graphemes"]})
    return rows


def encode_known_length(row, vocab):
    hidden = [u in corpus.SPECIALS for u in row["units"]]
    chars, words = vocab.encode(row["units"], hidden)
    labels = [-100] * len(chars)
    if row.get("target") is not None:
        slots = [i for i, c in enumerate(chars) if c == vocab.mask]
        target = list(row["target"])
        assert len(slots) == len(target), row["id"]
        for i, ch in zip(slots, target):
            labels[i] = vocab.c2i.get(ch, vocab.unk)
    return {"chars": chars, "words": words, "labels": labels}
