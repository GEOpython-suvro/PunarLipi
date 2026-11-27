"""Text units, vocabularies and synthetic damage for the Bengali verse corpus."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import random
import unicodedata

import regex

SPECIALS = ["<PAD>", "<UNK>", "<BOS>", "<EOS>", "<LU>", "<WU>", "<GAP>",
            "<SPAN>", "<TARGET>", "<MASK>"]
MARKERS = regex.compile(r"<LU>|<WU>|<GAP>|<SPAN>|<TARGET>|<MASK>")
WORDS = regex.compile(r"[\p{L}\p{M}\p{N}\u200c\u200d]+(?:['’][\p{L}\p{M}\p{N}\u200c\u200d]+)*")
TASK_MARKER = {"partial_letter": "<LU>", "partial_word": "<WU>",
               "whole_word_gap": "<GAP>", "contiguous_span": "<SPAN>"}


def jsonl(path):
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def normalize(text):
    return regex.sub(r"[^\S\n]+", " ", unicodedata.normalize("NFC", text)).strip()


def stable_seed(*parts):
    return int.from_bytes(hashlib.sha256("|".join(map(str, parts)).encode()).digest()[:8], "big")


def units(text):
    """Split text into code points and marker tokens, with their offsets."""
    result = []
    pos = 0
    for match in MARKERS.finditer(text):
        result.extend((text[i], i, i + 1) for i in range(pos, match.start()))
        result.append((match.group(), match.start(), match.end()))
        pos = match.end()
    result.extend((text[i], i, i + 1) for i in range(pos, len(text)))
    return result


def is_bengali_word(text):
    return (any("\u0980" <= c <= "\u09ff" and unicodedata.category(c).startswith("L") for c in text)
            and all("\u0980" <= c <= "\u09ff" or c in "'’\u200c\u200d" for c in text))


def word_matches(text):
    return [m for m in WORDS.finditer(text) if is_bengali_word(m.group())]


class Tokenizer:
    def __init__(self, char_vocab, word_vocab):
        self.c2i = char_vocab["token_to_id"]
        self.i2c = char_vocab["id_to_token"]
        self.w2i = word_vocab["token_to_id"]

    @classmethod
    def load(cls, dataset_dir):
        root = Path(dataset_dir)
        return cls(json.loads((root / "vocab/characters.json").read_text(encoding="utf-8")),
                   json.loads((root / "vocab/words.json").read_text(encoding="utf-8")))

    def encode(self, text, bos=False, eos=False):
        ids = [self.c2i.get(unit, self.c2i["<UNK>"]) for unit, _, _ in units(text)]
        return ([self.c2i["<BOS>"]] if bos else []) + ids + ([self.c2i["<EOS>"]] if eos else [])


def corruption(window, task, seed, replicate=0, epoch=0, max_span=10):
    """Hide one region of a window to make a validation or test gap, or return None."""
    text = window["text"]
    rng = random.Random(stable_seed(seed, window["id"], task, replicate, epoch))
    words = word_matches(text)
    choices = []
    if task in ("partial_letter", "partial_word"):
        for word in words:
            gs = list(regex.finditer(r"\X", word.group()))
            if len(gs) >= (2 if task == "partial_letter" else 3):
                choices.append((word, gs))
        if not choices:
            return None
        word, gs = rng.choice(choices)
        count = 1 if task == "partial_letter" else rng.randint(2, min(max_span, len(gs) - 1))
        start = rng.randrange(len(gs) - count + 1)
        a = word.start() + gs[start].start()
        b = word.start() + gs[start + count - 1].end()
    elif task == "whole_word_gap":
        if not words:
            return None
        word = rng.choice(words)
        a, b = word.span()
    elif task == "contiguous_span":
        gs = list(regex.finditer(r"\X", text))
        requested = 1 + stable_seed(seed, window["id"], replicate, epoch, "length") % max_span
        for i in range(len(gs) - requested + 1):
            a0, b0 = gs[i].start(), gs[i + requested - 1].end()
            span = text[a0:b0]
            if (not span[0].isspace() and not span[-1].isspace() and "\n" not in span
                    and regex.fullmatch(r"[\p{L}\p{M}\u200c\u200d '’]+", span)
                    and any("\u0980" <= c <= "\u09ff" for c in span)):
                choices.append((a0, b0))
        if not choices:
            return None
        a, b = rng.choice(choices)
    else:
        raise ValueError(task)
    target = text[a:b]
    return {
        "id": f"{window['id']}:{task}:r{replicate}:e{epoch}",
        "window_id": window["id"], "group_id": window["group_id"], "split": window["split"],
        "task": task, "input_text": text[:a] + "<TARGET>" + TASK_MARKER[task] + text[b:],
        "target_text": target, "target_span_codepoints": [a, b],
        "target_codepoints": len(target), "target_graphemes": len(regex.findall(r"\X", target)),
        "target_words": len(word_matches(target)),
    }


def known_length_input(example):
    """Input for the known-length regime: one <MASK> per hidden code point."""
    target = example.get("target_text")
    if not isinstance(target, str) or not target:
        raise ValueError("A known-length input needs a target")
    sentinel = "<TARGET>" + TASK_MARKER[example["task"]]
    if example["input_text"].count(sentinel) != 1:
        raise ValueError("Expected exactly one gap")
    return example["input_text"].replace(sentinel, "<MASK>" * len(target), 1)
