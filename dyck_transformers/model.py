from __future__ import annotations

import math

import torch
from torch import nn

from .config import ModelConfig, PAD_ID


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int):
        super().__init__()
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1)]


class EncoderLayerWithAttention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.attn = nn.MultiheadAttention(cfg.d_model, cfg.n_heads, cfg.dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(cfg.d_model)
        self.norm2 = nn.LayerNorm(cfg.d_model)
        self.ff = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.ff_dim),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.ff_dim, cfg.d_model),
        )
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor, padding_mask: torch.Tensor | None, need_weights: bool = False):
        attn_out, weights = self.attn(
            x,
            x,
            x,
            key_padding_mask=padding_mask,
            need_weights=need_weights,
            average_attn_weights=False,
        )
        x = self.norm1(x + self.dropout(attn_out))
        x = self.norm2(x + self.dropout(self.ff(x)))
        return x, weights


class DyckTransformer(nn.Module):
    def __init__(self, cfg: ModelConfig = ModelConfig()):
        super().__init__()
        self.cfg = cfg
        self.emb = nn.Embedding(cfg.vocab_size, cfg.d_model, padding_idx=PAD_ID)
        self.pos = SinusoidalPositionalEncoding(cfg.d_model, cfg.max_len)
        self.layers = nn.ModuleList([EncoderLayerWithAttention(cfg) for _ in range(cfg.n_layers)])
        self.dropout = nn.Dropout(cfg.dropout)
        self.detector = nn.Linear(cfg.d_model, 2)
        self.corrector = nn.Linear(cfg.d_model, 10)

    def encode(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, need_weights: bool = False):
        padding_mask = ~attention_mask.bool()
        x = self.dropout(self.pos(self.emb(input_ids)))
        hidden_states = []
        attentions = []
        for layer in self.layers:
            x, attn = layer(x, padding_mask, need_weights)
            hidden_states.append(x)
            if need_weights:
                attentions.append(attn)
        return x, hidden_states, attentions

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, need_weights: bool = False):
        x, hidden_states, attentions = self.encode(input_ids, attention_mask, need_weights)
        return {
            "detect_logits": self.detector(x[:, 0]),
            "correct_logits": self.corrector(x),
            "hidden_states": hidden_states,
            "attentions": attentions,
        }
