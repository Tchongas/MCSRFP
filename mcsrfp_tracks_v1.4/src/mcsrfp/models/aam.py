"""Additive angular margin softmax (ArcFace form), SPEC 9.1b.

logit_j = s * cos(theta_j); for the true class y the angle gets the margin m:
logit_y = s * cos(theta_y + m). Margin warms up linearly to `m` over `margin_warmup`
optimizer steps (spec: m reached by warm-up over the first 10 epochs; the caller maps
epochs -> steps).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class AAMHead(nn.Module):
    def __init__(self, emb_dim: int, n_classes: int, s: float = 30.0, m: float = 0.2):
        super().__init__()
        self.s, self.m = s, m
        self.weight = nn.Parameter(torch.empty(n_classes, emb_dim))
        nn.init.xavier_uniform_(self.weight)
        self._step = 0

    def set_step(self, step: int) -> None:
        self._step = step

    def current_margin(self, warmup_steps: int) -> float:
        if warmup_steps <= 0:
            return self.m
        return self.m * min(1.0, self._step / warmup_steps)

    def forward(self, emb: torch.Tensor, labels: torch.Tensor,
                warmup_steps: int = 0) -> torch.Tensor:
        """emb (B, D) -> scaled logits (B, n_classes) with margin on the true class."""
        e = F.normalize(emb, dim=1)
        w = F.normalize(self.weight, dim=1)
        cos = e @ w.T
        m = self.current_margin(warmup_steps)
        if m > 0:
            cos_y = cos.gather(1, labels[:, None]).clamp(-1 + 1e-7, 1 - 1e-7)
            theta_y = torch.acos(cos_y)
            margin_logit = torch.cos(theta_y + m)
            cos = cos.scatter(1, labels[:, None], margin_logit)
        return cos * self.s
