from __future__ import annotations

import unicodedata

import regex
import torch
from torch import nn
import torch.nn.functional as F
from transformers import AutoTokenizer, ElectraModel

from common import corpus
from punarlipi.data import MASK, TARGET
from punarlipi.model import Mlp

WORD_UNIT = regex.compile(r"[\p{L}\p{M}\p{N}\u200c\u200d'’]")
QUOTES = str.maketrans({"’": "'", "‘": "'", "‚": "'", "´": "'", "“": '"', "”": '"',
                        "„": '"'})
NEW_SPECIALS = ["[SPACE]", "[NL]", "[TARGET]", "[LU]", "[WU]", "[GAP]", "[SPAN]"]
MARKER_TOKEN = {TARGET: "[TARGET]", "<LU>": "[LU]", "<WU>": "[WU]", "<GAP>": "[GAP]", "<SPAN>": "[SPAN]"}
WIDTHS = (64, 128, 192, 256, 320, 384, 512)


def bert_normalise(word):
    """The parts of BanglaBERT's text normalisation that apply to this corpus."""
    return unicodedata.normalize("NFKC", word.translate(QUOTES))


class HybridCodec:
    """Maps PunarLipi character ids to BanglaBERT token ids and records the token of every position."""

    def __init__(self, tokenizer, vocab):
        self.tok, self.vocab = tokenizer, vocab
        self.t2i = tokenizer.get_vocab()
        self.cls, self.sep, self.pad = (self.t2i[t] for t in ("[CLS]", "[SEP]", "[PAD]"))
        self.mask_id, self.unk = self.t2i["[MASK]"], self.t2i["[UNK]"]
        self.hidden_ids = {vocab.c2i[t] for t in corpus.SPECIALS if t not in ("<PAD>", "<UNK>", "<BOS>", "<EOS>")}
        self.cache = {}

    def char_token(self, ch, initial):
        forms = (ch, "##" + ch) if initial else ("##" + ch, ch)
        for form in forms + (f"[CHAR-{ord(ch):04X}]",):
            if form in self.t2i:
                return self.t2i[form]
        return self.unk

    def word_tokens(self, word):
        if word not in self.cache:
            self.cache[word] = [self.t2i.get(t, self.unk) for t in self.tok.tokenize(bert_normalise(word))] \
                or [self.unk]
        return self.cache[word]

    def encode_row(self, ids):
        """ids: PunarLipi character ids of one row (<BOS>, units, <EOS>, padding)."""
        units, hidden = [], []
        for i in ids[1:]:
            if i == self.vocab.eos or i == self.vocab.pad:
                break
            units.append(self.vocab.i2c[i])
            hidden.append(i in self.hidden_ids)
        tokens, index = [self.cls], [0] * (len(units) + 2)
        n, k = len(units), 0
        regions = []  # (start, end, kind): None for a separator, False for an intact word, True for a damaged word
        while k < n:
            if hidden[k] or WORD_UNIT.match(units[k]):
                j = k
                while j < n and (hidden[j] or WORD_UNIT.match(units[j])):
                    j += 1
                regions.append((k, j, any(hidden[k:j])))
                k = j
            else:
                regions.append((k, k + 1, None))
                k += 1
        damaged = {a: d for a, _, d in regions if d}
        ends = {b: d for _, b, d in regions if d}
        for a, b, kind in regions:
            if kind is None:
                u = units[a]
                if u == " ":
                    if a in ends or (a + 1) in damaged:
                        index[a + 1] = len(tokens)
                        tokens.append(self.t2i["[SPACE]"])
                    else:
                        index[a + 1] = len(tokens)
                elif u == "\n":
                    index[a + 1] = len(tokens)
                    tokens.append(self.t2i["[NL]"])
                elif u == "<UNK>":
                    index[a + 1] = len(tokens)
                    tokens.append(self.unk)
                else:
                    index[a + 1] = len(tokens)
                    tokens.extend(self.word_tokens(u))
            elif not kind:
                first = len(tokens)
                tokens.extend(self.word_tokens("".join(units[a:b])))
                for p in range(a, b):
                    index[p + 1] = first
            else:
                for p in range(a, b):
                    index[p + 1] = len(tokens)
                    u = units[p]
                    if u == MASK:
                        tokens.append(self.mask_id)
                    elif u in MARKER_TOKEN:
                        tokens.append(self.t2i[MARKER_TOKEN[u]])
                    elif hidden[p]:
                        tokens.append(self.mask_id)
                    else:
                        tokens.append(self.char_token(u, initial=(p == a)))
        index[n + 1] = len(tokens)
        tokens.append(self.sep)
        return tokens, index

    def batch(self, chars):
        """chars: [B, W] PunarLipi ids. Returns token ids [B, T], attention mask [B, T] and token index [B, W]."""
        rows = [self.encode_row(r) for r in chars.tolist()]
        longest = max(len(t) for t, _ in rows)
        width = next((w for w in WIDTHS if w >= longest), longest)
        if width > 512:
            raise ValueError(f"{longest} BanglaBERT tokens exceed the 512 positions")
        ids = torch.full((len(rows), width), self.pad, dtype=torch.long)
        mask = torch.zeros((len(rows), width), dtype=torch.long)
        index = torch.zeros(chars.shape, dtype=torch.long)
        for b, (tokens, idx) in enumerate(rows):
            ids[b, :len(tokens)] = torch.tensor(tokens)
            mask[b, :len(tokens)] = 1
            index[b, :len(idx)] = torch.tensor(idx[:chars.shape[1]])
        return ids, mask, index


class BanglaBertRestorer(nn.Module):
    """BanglaBERT encoder with PunarLipi's heads."""

    def __init__(self, vocab, name="csebuetnlp/banglabert", d_head=384, max_gap=64, dropout=0.1,
                 gradient_checkpointing=False):
        super().__init__()
        self.vocab = vocab
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.bert = ElectraModel.from_pretrained(name)
        t2i = self.tokenizer.get_vocab()
        output_chars = [vocab.i2c[i] for i in vocab.output_ids]
        missing = [f"[CHAR-{ord(c):04X}]" for c in output_chars
                   if c not in (" ", "\n") and c not in t2i and "##" + c not in t2i]
        self.tokenizer.add_tokens(NEW_SPECIALS + missing, special_tokens=True)
        self.bert.resize_token_embeddings(len(self.tokenizer))
        self.added_tokens = NEW_SPECIALS + missing
        self.codec = HybridCodec(self.tokenizer, vocab)
        t2i = self.tokenizer.get_vocab()
        # Output embedding of each character (word-internal token first).
        out = []
        for i, ch in enumerate(vocab.i2c):
            if ch == " ":
                out.append(t2i["[SPACE]"])
            elif ch == "\n":
                out.append(t2i["[NL]"])
            elif i in vocab.output_ids:
                out.append(self.codec.char_token(ch, initial=False))
            else:
                out.append(t2i["[UNK]"])
        self.register_buffer("out_ids", torch.tensor(out), persistent=False)
        d = self.bert.config.hidden_size
        self.drop_p = dropout
        self.restore_head = Mlp(d, d_head, self.bert.config.embedding_size, dropout)
        self.nsp_head = Mlp(d, d_head, 2, dropout)
        self.length_head = Mlp(d, d_head, max_gap + 1, dropout)
        if gradient_checkpointing:
            self.bert.gradient_checkpointing_enable()

    def encode(self, chars, words=None, pad=None):
        """chars: [B, W] PunarLipi character ids. Returns [B, W, D] hidden states."""
        ids, mask, index = self.codec.batch(chars.cpu())
        device = next(self.parameters()).device
        states = self.bert(input_ids=ids.to(device), attention_mask=mask.to(device)).last_hidden_state
        index = index.to(device)[..., None].expand(-1, -1, states.shape[-1])
        return states.gather(1, index).float()

    def restore_logits(self, hidden):
        table = self.bert.embeddings.word_embeddings.weight[self.out_ids].float()
        table = F.dropout(table, self.drop_p, self.training)
        return self.restore_head(hidden) @ table.t()

    def nsp_logits(self, hidden):
        return self.nsp_head(hidden)

    def length_logits(self, hidden):
        return self.length_head(hidden)
