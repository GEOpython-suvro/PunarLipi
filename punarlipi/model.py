"""PunarLipi network.
"""
from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F


def sinusoid(max_len, dim):
    pos = torch.arange(max_len, dtype=torch.float32)[:, None]
    freq = torch.exp(torch.arange(0, dim, 2, dtype=torch.float32) * (-math.log(10000.0) / dim))
    table = torch.zeros(max_len, dim)
    table[:, 0::2] = torch.sin(pos * freq)
    table[:, 1::2] = torch.cos(pos * freq[: dim // 2])
    return table


def rotate(x, cos, sin):
    """Rotary position embedding (Su et al.) on [B, H, L, D] queries or keys."""
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), -1).flatten(-2)


class Mlp(nn.Module):
    def __init__(self, d_in, d_hidden, d_out, dropout):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, d_hidden), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(d_hidden, d_out))

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    def __init__(self, d_model, d_qkv, heads, d_mlp, dropout, attn_dropout):
        super().__init__()
        self.heads, self.attn_dropout = heads, attn_dropout
        self.norm1, self.norm2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_qkv, bias=False)
        self.proj = nn.Linear(d_qkv, d_model)
        self.mlp = Mlp(d_model, d_mlp, d_model, dropout)
        self.drop = nn.Dropout(dropout)
        nn.init.xavier_uniform_(self.qkv.weight)

    def forward(self, x, mask, rope=None):
        b, n, _ = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(b, n, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        if rope is not None:
            q, k = rotate(q, *rope), rotate(k, *rope)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask,
                                           dropout_p=self.attn_dropout if self.training else 0.0)
        x = x + self.drop(self.proj(y.transpose(1, 2).reshape(b, n, -1)))
        return x + self.drop(self.mlp(self.norm2(x)))


class BiLstm(nn.Module):
    """Bidirectional LSTM that reverses only the unpadded part of each sequence."""

    def __init__(self, d_model, layers, dropout):
        super().__init__()
        self.fw = nn.ModuleList(nn.LSTM(d_model, d_model // 2, batch_first=True) for _ in range(layers))
        self.bw = nn.ModuleList(nn.LSTM(d_model, d_model // 2, batch_first=True) for _ in range(layers))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, pad):
        steps = torch.arange(x.shape[1], device=x.device)[None]
        length = pad.sum(1, keepdim=True)
        rev = torch.where(steps < length, length - 1 - steps, steps)[..., None]
        for i, (fw, bw) in enumerate(zip(self.fw, self.bw)):
            backward = bw(x.gather(1, rev.expand_as(x)))[0]
            x = torch.cat([fw(x)[0], backward.gather(1, rev.expand_as(backward))], -1)
            if i < len(self.fw) - 1:
                x = self.drop(x)
        return x


class PunarLipi(nn.Module):
    def __init__(self, vocab_char, vocab_word, d_char=256, d_word=256, d_pos=256, layers=8,
                 heads=4, d_qkv=512, d_mlp=2048, d_head=512, max_len=832, dropout=0.1,
                 attn_dropout=0.1, use_words=True, max_gap=64, torso="transformer", rotary=False,
                 local_conv=0, rnn_layers=0):
        super().__init__()
        self.torso_type, self.rotary = torso, rotary
        self.head_dim = d_qkv // heads
        self.use_words = use_words
        self.char_emb = nn.Embedding(vocab_char, d_char)
        self.word_emb = nn.Embedding(vocab_word, d_word) if use_words else None
        self.pos_emb = nn.Parameter(sinusoid(max_len, d_pos))
        nn.init.normal_(self.char_emb.weight, std=1.0)
        if use_words:
            nn.init.normal_(self.word_emb.weight, std=1.0)
        d_model = d_char + (d_word if use_words else 0) + d_pos
        self.drop = nn.Dropout(dropout)
        self.conv = (nn.Conv1d(d_model, d_model, local_conv, padding=local_conv // 2, groups=d_model)
                     if local_conv else None)
        self.input_rnn = BiLstm(d_model, rnn_layers, dropout) if rnn_layers else None
        if torso == "transformer":
            self.blocks = nn.ModuleList(Block(d_model, d_qkv, heads, d_mlp, dropout, attn_dropout)
                                        for _ in range(layers))
        else:
            self.rnn = BiLstm(d_model, layers, dropout)
        self.norm = nn.LayerNorm(d_model)
        self.restore_head = Mlp(d_model, d_head, d_char, dropout)
        self.nsp_head = Mlp(d_model, d_head, 2, dropout)
        self.length_head = Mlp(d_model, d_head, max_gap + 1, dropout)

    def _rope(self, length, device):
        inv = 1.0 / (10000 ** (torch.arange(0, self.head_dim, 2, device=device).float() / self.head_dim))
        angles = torch.arange(length, device=device).float()[:, None] * inv
        return angles.cos(), angles.sin()

    def embed(self, chars, words):
        parts = [self.char_emb(chars)]
        if self.use_words:
            parts.append(self.word_emb(words))
        parts.append(self.pos_emb[: chars.shape[1]].expand(chars.shape[0], -1, -1))
        return parts

    def torso(self, parts, pad):
        x = self.drop(torch.cat(parts, -1))
        if self.conv is not None:
            x = x * pad[..., None]
            x = x + self.conv(x.transpose(1, 2)).transpose(1, 2)
        if self.input_rnn is not None:
            x = x + self.input_rnn(x, pad)
        if self.torso_type == "transformer":
            rope = self._rope(x.shape[1], x.device) if self.rotary else None
            mask = pad[:, None, None, :]
            for block in self.blocks:
                x = block(x, mask, rope)
        else:
            x = self.rnn(x, pad)
        return self.norm(x).float()

    def encode(self, chars, words, pad=None):
        """chars, words: [B, L] ids; pad: [B, L], True for real tokens. Returns [B, L, D]."""
        return self.torso(self.embed(chars, words), chars != 0 if pad is None else pad)

    def restore_logits(self, hidden):
        table = F.dropout(self.char_emb.weight, self.drop.p, self.training)
        return self.restore_head(hidden) @ table.t()

    def nsp_logits(self, hidden):
        return self.nsp_head(hidden)

    def length_logits(self, hidden):
        return self.length_head(hidden)


def build_model(cfg, vocab):
    return PunarLipi(
        vocab.size_char, vocab.size_word, d_char=cfg.d_char, d_word=cfg.d_word, d_pos=cfg.d_pos,
        layers=cfg.layers, heads=cfg.heads, d_qkv=cfg.d_qkv, d_mlp=cfg.d_mlp, d_head=cfg.d_head,
        max_len=cfg.max_len, dropout=cfg.dropout, attn_dropout=cfg.attn_dropout,
        use_words=cfg.use_words, max_gap=cfg.max_gap, torso=cfg.torso, rotary=cfg.rotary,
        local_conv=cfg.local_conv, rnn_layers=cfg.rnn_layers)
