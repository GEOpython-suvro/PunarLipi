"""Experiment settings for PunarLipi and the BiLSTM baseline."""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields
import json


@dataclass
class Config:
    # Architecture.
    torso: str = "transformer"        # "transformer" or "lstm" (BiLSTM baseline)
    rotary: bool = True               # rotary positions in attention
    local_conv: int = 0               # kernel of the depthwise convolution on the inputs (0 = none)
    rnn_layers: int = 0               # BiLSTM layers below the transformer (ablation only)
    d_char: int = 256
    d_word: int = 256
    d_pos: int = 256
    layers: int = 8
    heads: int = 4
    d_qkv: int = 512
    d_mlp: int = 2048
    d_head: int = 512
    max_len: int = 832
    dropout: float = 0.1
    attn_dropout: float = 0.1
    use_words: bool = True
    max_gap: int = 64                 # gap-length classes: 0..max_gap code points

    # Training text corruption.
    clip_prob: float = 1.0
    ctx_min: int = 50
    ctx_max: int = 766
    line_swap_prob: float = 1.0
    line_swap_rate: float = 0.25
    word_delete_prob: float = 1.0
    word_delete_rate: float = 0.2
    mask_rate_min: float = 0.0
    mask_rate_max: float = 0.5
    span_ratio: float = 0.15          # share of hidden code points placed in damage-shaped spans
    span_max_graphemes: int = 10
    char_unit: str = "mixed"          # isolated masks: "grapheme", "codepoint" or "mixed"
    unknown_length_prob: float = 0.0  # share of samples with one unknown-length gap

    # Loss weights.
    w_restore: float = 3.0
    w_nsp: float = 0.01
    w_length: float = 1.0
    label_smoothing: float = 0.05

    # Optimisation.
    optimizer: str = "lamb"
    lr: float = 2e-3
    beta1: float = 0.9
    beta2: float = 0.999
    weight_decay: float = 0.0
    warmup: int = 1000
    schedule: str = "rsqrt"           # "rsqrt" or "cosine"
    clip_norm: float = 0.0
    batch_size: int = 32
    grad_accum: int = 1
    precision: str = "bf16"

    # Stopping and checkpoint selection.
    max_steps: int = 1_000_000
    max_hours: float = 24.0
    eval_every: int = 1000
    eval_context: int = 0             # crop validation inputs to this many units around the gap
    patience: int = 0                 # evaluations without improvement before stopping (0 = off)
    seed: int = 4
    workers: int = 4

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, values):
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in values.items() if k in known})

    @classmethod
    def load(cls, path=None, overrides=()):
        values = json.loads(open(path, encoding="utf-8").read()) if path else {}
        types = {f.name: f.type for f in fields(cls)}
        for item in overrides:
            key, value = item.split("=", 1)
            if key not in types:
                raise KeyError(f"Unknown config key {key}")
            values[key] = json.loads(value) if types[key] != "str" else value
        unknown = set(values) - set(types)
        if unknown:
            raise KeyError(f"Unknown config keys {sorted(unknown)}")
        return cls(**values)
