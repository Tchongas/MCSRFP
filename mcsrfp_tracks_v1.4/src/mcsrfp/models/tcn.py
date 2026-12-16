"""M1 TCN (SPEC 9.1b). M1-small: 38 -> Conv1d(64,k5) stem, 5 residual blocks with
dilations 1,2,4,8,16, mean+std pooling, Linear(128->64)+BN+L2norm -> 64-dim embedding.
M1-tiny (debug only): 32 channels, 3 blocks (dilations 1,2,4).
~0.23M params for small, plus 64 x N_known in the AAM head. Receptive field:
1 + 4 + 2*4*sum(dilations) ticks (253 for small, 57 for tiny).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

CAT_VOCAB = [9, 10, 4, 4, 9]  # pose, held_slot, perspective, world, phase (incl. unknown)
CAT_EMB_DIM = 4
N_CONT = 18


class ResidualBlock(nn.Module):
    def __init__(self, channels: int, dilation: int, p_drop: float = 0.1):
        super().__init__()
        pad = 2 * dilation  # 'same' for k=5
        self.c1 = nn.Conv1d(channels, channels, 5, padding=pad, dilation=dilation)
        self.b1 = nn.BatchNorm1d(channels)
        self.drop = nn.Dropout(p_drop)
        self.c2 = nn.Conv1d(channels, channels, 5, padding=pad, dilation=dilation)
        self.b2 = nn.BatchNorm1d(channels)

    def forward(self, x):
        y = self.drop(F.gelu(self.b1(self.c1(x))))
        y = self.b2(self.c2(y))
        return F.gelu(x + y)


class M1(nn.Module):
    def __init__(self, channels: int = 64, dilations=(1, 2, 4, 8, 16),
                 emb_dim: int = 64):
        super().__init__()
        self.cat_emb = nn.ModuleList(
            nn.Embedding(v, CAT_EMB_DIM) for v in CAT_VOCAB)
        in_ch = N_CONT + len(CAT_VOCAB) * CAT_EMB_DIM
        self.stem = nn.Sequential(
            nn.Conv1d(in_ch, channels, 5, padding=2), nn.BatchNorm1d(channels), nn.GELU())
        self.blocks = nn.ModuleList(ResidualBlock(channels, d) for d in dilations)
        self.proj = nn.Linear(2 * channels, emb_dim)
        self.proj_bn = nn.BatchNorm1d(emb_dim)

    def forward(self, cont: torch.Tensor, cat: torch.Tensor) -> torch.Tensor:
        """cont (B, T, 18), cat (B, T, 5) int -> (B, 64) L2-normalized embedding."""
        embs = [emb(cat[:, :, i]) for i, emb in enumerate(self.cat_emb)]  # (B,T,4) each
        x = torch.cat([cont] + embs, dim=2).transpose(1, 2)  # (B, 38, T)
        x = self.stem(x)
        for b in self.blocks:
            x = b(x)
        pooled = torch.cat([x.mean(dim=2), x.std(dim=2)], dim=1)  # (B, 2C)
        return F.normalize(self.proj_bn(self.proj(pooled)), dim=1)

    def receptive_field(self, kernel: int = 5) -> int:
        rf = 1
        convs = [self.stem[0]] + [c for b in self.blocks for c in (b.c1, b.c2)]
        for c in convs:
            rf += (kernel - 1) * c.dilation[0]
        return rf


def m1_small() -> M1:
    return M1(channels=64, dilations=(1, 2, 4, 8, 16))


def m1_tiny() -> M1:
    return M1(channels=32, dilations=(1, 2, 4))
