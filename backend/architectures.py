"""Exact PyTorch architectures for CO-LSTM V1 and CO-LSTM V2 (100% Sans Transformer)."""
from __future__ import annotations

from typing import Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from .preprocessing import CHAR_VOCAB


class CoLSTMNoTransformerAug(nn.Module):
    """Exact V1 architecture matching `colstm_notransformer_*_best` checkpoints."""

    def __init__(self, vocab_size: int, static_dim: int = 100, dynamic_dim: int = 100):
        super().__init__()
        self.emb_static = nn.Embedding(vocab_size, static_dim, padding_idx=0)
        self.emb_static.weight.requires_grad = False
        self.emb_dynamic = nn.Embedding(vocab_size, dynamic_dim, padding_idx=0)
        emb_dim = static_dim + dynamic_dim

        self.spatial_drop = nn.Dropout2d(0.25)

        self.kernels = [2, 3, 4, 5]
        self.convs = nn.ModuleList([nn.Conv1d(emb_dim, 64, kernel_size=k) for k in self.kernels])
        self.bns = nn.ModuleList([nn.BatchNorm1d(64) for _ in self.kernels])

        self.bilstm = nn.LSTM(
            input_size=256,
            hidden_size=128,
            num_layers=2,
            bidirectional=True,
            batch_first=True,
            dropout=0.3,
        )
        self.attn = nn.Linear(256, 1)

        self.classifier = nn.Sequential(
            nn.LayerNorm(768),
            nn.Dropout(0.4),
            nn.Linear(768, 128),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(128, 1),
        )

    def forward(
        self, x: torch.Tensor, return_attention: bool = False
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        mask = x != 0
        emb = torch.cat([self.emb_static(x), self.emb_dynamic(x)], dim=-1)
        emb_t = emb.permute(0, 2, 1).unsqueeze(-1)
        emb_t = self.spatial_drop(emb_t).squeeze(-1)

        conv_feats = []
        for k, conv, bn in zip(self.kernels, self.convs, self.bns):
            pad_l = k // 2
            pad_r = k - 1 - pad_l
            padded = F.pad(emb_t, (pad_l, pad_r))
            conv_feats.append(F.gelu(bn(conv(padded))))
        conv_seq = torch.cat(conv_feats, dim=1).permute(0, 2, 1)

        lstm_out, _ = self.bilstm(conv_seq)
        feat = lstm_out + conv_seq

        scores = self.attn(feat).squeeze(-1).masked_fill(~mask, -1e4)
        weights = torch.softmax(scores, dim=1)
        attn_pool = torch.sum(feat * weights.unsqueeze(-1), dim=1)

        max_pool = feat.masked_fill(~mask.unsqueeze(-1), -1e4).max(dim=1).values
        lengths = mask.sum(dim=1, keepdim=True).clamp(min=1).float()
        avg_pool = (feat * mask.unsqueeze(-1)).sum(dim=1) / lengths

        combined = torch.cat([attn_pool, max_pool, avg_pool], dim=1)
        logits = self.classifier(combined).squeeze(-1)
        if return_attention:
            return logits, weights
        return logits


class CoLSTMNoTransformerV2(nn.Module):
    """Exact V2 architecture matching `colstm_v2_*_best.pt` checkpoints."""

    def __init__(
        self,
        vocab_size: int,
        static_dim: int = 200,
        dynamic_dim: int = 100,
        char_vocab_size: int = len(CHAR_VOCAB) + 1,
    ):
        super().__init__()
        self.emb_static = nn.Embedding(vocab_size, static_dim, padding_idx=0)
        self.emb_static.weight.requires_grad = False
        self.emb_dynamic = nn.Embedding(vocab_size, dynamic_dim, padding_idx=0)
        emb_dim = static_dim + dynamic_dim

        self.emb_drop = nn.Dropout2d(0.25)

        self.kernels = [2, 3, 4, 5]
        self.convs = nn.ModuleList([nn.Conv1d(emb_dim, 64, kernel_size=k) for k in self.kernels])
        self.seq_norm = nn.LayerNorm(256)

        self.bilstm = nn.LSTM(
            input_size=256,
            hidden_size=128,
            num_layers=2,
            bidirectional=True,
            batch_first=True,
            dropout=0.3,
        )
        self.attn = nn.Linear(256, 1)

        self.char_emb = nn.Embedding(char_vocab_size, 24, padding_idx=0)
        self.char_conv3 = nn.Conv1d(24, 48, kernel_size=3, padding=1)
        self.char_conv5 = nn.Conv1d(24, 48, kernel_size=5, padding=2)

        self.classifier = nn.Sequential(
            nn.LayerNorm(864),
            nn.Dropout(0.4),
            nn.Linear(864, 160),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(160, 1),
        )

    def forward(
        self,
        x_w: torch.Tensor,
        x_c: torch.Tensor,
        return_attention: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        mask = x_w != 0
        mask_f = mask.unsqueeze(-1).float()

        emb = torch.cat([self.emb_static(x_w), self.emb_dynamic(x_w)], dim=-1)
        emb_t = self.emb_drop(emb.permute(0, 2, 1).unsqueeze(-1)).squeeze(-1)

        conv_feats = []
        for k, conv in zip(self.kernels, self.convs):
            pad_l = k // 2
            pad_r = k - 1 - pad_l
            padded = F.pad(emb_t, (pad_l, pad_r))
            conv_feats.append(F.gelu(conv(padded)))
        conv_seq = torch.cat(conv_feats, dim=1).permute(0, 2, 1)
        conv_seq = self.seq_norm(conv_seq) * mask_f

        lstm_out, _ = self.bilstm(conv_seq)
        feat = (lstm_out + conv_seq) * mask_f

        scores = self.attn(feat).squeeze(-1).masked_fill(~mask, -1e4)
        weights = torch.softmax(scores, dim=1)
        attn_pool = torch.sum(feat * weights.unsqueeze(-1), dim=1)

        max_pool = feat.masked_fill(~mask.unsqueeze(-1), -1e4).max(dim=1).values
        lengths = mask.sum(dim=1, keepdim=True).clamp(min=1).float()
        avg_pool = feat.sum(dim=1) / lengths

        c_mask = (x_c != 0).unsqueeze(1)
        ce = self.char_emb(x_c).permute(0, 2, 1)
        c3 = F.relu(self.char_conv3(ce)).masked_fill(~c_mask, -1e4).max(dim=2).values
        c5 = F.relu(self.char_conv5(ce)).masked_fill(~c_mask, -1e4).max(dim=2).values

        combined = torch.cat([attn_pool, max_pool, avg_pool, c3, c5], dim=1)
        logits = self.classifier(combined).squeeze(-1)
        if return_attention:
            return logits, weights
        return logits
