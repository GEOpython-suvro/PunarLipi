"""Character n-gram models fitted on the training windows."""
from __future__ import annotations

from collections import Counter, defaultdict
import math

import numpy as np

from . import corpus
from .data import DATASET, Vocab


class CharNgram:
    """Interpolated character n-gram model with Witten-Bell or modified Kneser-Ney smoothing."""

    def __init__(self, texts, order, alphabet, smoothing="wb"):
        self.order, self.alphabet, self.smoothing = order, alphabet, smoothing
        self.index = {c: i for i, c in enumerate(alphabet)}
        self.table = [defaultdict(Counter) for _ in range(order)]
        for text in texts:
            padded = "\x02" * (order - 1) + text
            for i in range(order - 1, len(padded)):
                for n in range(order):
                    self.table[n][padded[i - n:i]][padded[i]] += 1
        if smoothing == "kn":
            # Lower orders use continuation counts: the number of distinct one-longer contexts.
            self.cont = [defaultdict(Counter) for _ in range(order)]
            for n in range(1, order):
                for context, nexts in self.table[n].items():
                    for ch in nexts:
                        self.cont[n - 1][context[1:]][ch] += 1
            self.discounts = [self._discounts(self.cont[n] if n < order - 1 else self.table[n])
                              for n in range(order)]
            self.cont = [self._compact(t) for t in self.cont]
        unigram = np.ones(len(alphabet))
        for c, k in self.table[0][""].items():
            if c in self.index:
                unigram[self.index[c]] += k
        self.base = unigram / unigram.sum()
        self.table = [self._compact(t) for t in self.table]
        self.cache = {}

    def _compact(self, table):
        return {context: tuple((self.index.get(c, -1), k) for c, k in nexts.items())
                for context, nexts in table.items()}

    @staticmethod
    def _discounts(table):
        n = Counter(k for nexts in table.values() for k in nexts.values())
        n1, n2, n3, n4 = (max(n[i], 1) for i in (1, 2, 3, 4))
        y = n1 / (n1 + 2 * n2)
        return (0.0, max(0.0, 1 - 2 * y * n2 / n1), max(0.0, 2 - 3 * y * n3 / n2),
                max(0.0, 3 - 4 * y * n4 / n3))

    def dist(self, history):
        """P(next character | history) over the alphabet."""
        history = history[-(self.order - 1):] if self.order > 1 else ""
        if history in self.cache:
            return self.cache[history]
        if self.smoothing == "kn":
            p = np.full(len(self.alphabet), 1.0 / len(self.alphabet))
            for n in range(0, len(history) + 1):
                source = self.table[n] if n == self.order - 1 else self.cont[n]
                counts = source.get(history[len(history) - n:] if n else "")
                if not counts:
                    break
                d = self.discounts[n]
                vector = np.zeros(len(self.alphabet))
                total, mass = 0.0, 0.0
                for i, k in counts:
                    total += k
                    mass += d[min(k, 3)]
                    if i >= 0:
                        vector[i] = k - d[min(k, 3)]
                p = (vector + mass * p) / total
        else:
            p = self.base
            for n in range(1, len(history) + 1):
                counts = self.table[n].get(history[-n:])
                if not counts:
                    break
                vector = np.zeros(len(self.alphabet))
                for i, k in counts:
                    if i >= 0:
                        vector[i] = k
                total, types = sum(k for _, k in counts), len(counts)
                p = (vector + types * p) / (total + types)
        p = p / p.sum()
        if len(self.cache) > 2_000_000:
            self.cache.clear()
        self.cache[history] = p
        return p

    def logprob(self, history, text):
        total = 0.0
        for ch in text:
            p = self.dist(history)
            prob = p[self.index[ch]] if ch in self.index else 0.0
            total += math.log(prob) if prob > 0 else math.log(1e-9)
            history += ch
        return total

    def infill(self, left, right, length, beam, right_chars):
        """Left-to-right beam search over the gap, rescored with the following characters."""
        states = [("", 0.0)]
        for _ in range(length):
            expanded = []
            for fill, s in states:
                logs = np.log(self.dist(left + fill))
                for i in np.argpartition(-logs, min(beam, len(logs) - 1))[:beam]:
                    expanded.append((fill + self.alphabet[i], s + logs[i]))
            states = sorted(expanded, key=lambda x: -x[1])[:beam]
        context = right[:right_chars]
        return sorted(((f, s + self.logprob(left + f, context)) for f, s in states),
                      key=lambda x: -x[1])


def train_ngram(order=7, dataset=DATASET, smoothing="wb", backward=False):
    """Character n-gram on the training windows, read right to left if `backward`."""
    vocab = Vocab(dataset)
    texts = [w["text"] for w in corpus.jsonl(dataset / "windows/train.jsonl")]
    if backward:
        texts = [t[::-1] for t in texts]
    return CharNgram(texts, order, [vocab.i2c[i] for i in vocab.output_ids], smoothing)


def bidirectional_infill(forward, backward, left, right, length, beam, context=20):
    """Pool the candidates of a forward and a backward model and score each with both."""
    pool = {f for f, _ in forward.infill(left, right, length, beam, context)}
    pool |= {f[::-1] for f, _ in backward.infill(right[::-1], left[::-1], length, beam, context)}
    scored = [(f, forward.logprob(left, f + right[:context])
               + backward.logprob(right[::-1], f[::-1] + left[::-1][:context])) for f in pool]
    return sorted(scored, key=lambda x: -x[1])


def train_lexicon(dataset=DATASET):
    """Every word type of the training windows."""
    return {m.group() for w in corpus.jsonl(dataset / "windows/train.jsonl")
            for m in corpus.word_matches(w["text"])}
