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
                 emb_dim: int = 64, n_cont: int = N_CONT,
                 cat_vocab: list[int] | tuple[int, ...] = tuple(CAT_VOCAB)):
        super().__init__()
        self.cat_emb = nn.ModuleList(
            nn.Embedding(v, CAT_EMB_DIM) for v in cat_vocab)
        in_ch = n_cont + len(cat_vocab) * CAT_EMB_DIM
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


def m1_small(n_cont: int = N_CONT,
             cat_vocab: list[int] | tuple[int, ...] = tuple(CAT_VOCAB)) -> M1:
    return M1(channels=64, dilations=(1, 2, 4, 8, 16), n_cont=n_cont, cat_vocab=cat_vocab)


def m1_lean() -> M1:
    """Lean M1-small (13 cont + 3 cat = 25 input channels; drops setup/context/zero-impact)."""
    return M1(channels=64, dilations=(1, 2, 4, 8, 16), n_cont=13, cat_vocab=(9, 10, 4))


def m1_tiny() -> M1:
    return M1(channels=32, dilations=(1, 2, 4))


MODEL_TIERS: dict[str, dict] = {
    "bedrock":   {"channels": 64,  "dilations": (1, 2, 4, 8, 16), "emb_dim": 64,  "lean": False},
    "iron":      {"channels": 48,  "dilations": (1, 2, 4, 8, 16), "emb_dim": 64,  "lean": True},
    "diamond":   {"channels": 64,  "dilations": (1, 2, 4, 8, 16), "emb_dim": 64,  "lean": True},
    "netherite": {"channels": 128, "dilations": (1, 2, 4, 8, 16), "emb_dim": 128, "lean": True},
}


def build_model(tier: str = "diamond") -> M1:
    """Build a named M1 model tier (bedrock=legacy 23-ch; iron/diamond/netherite=lean 16-ch)."""
    if tier not in MODEL_TIERS:
        raise ValueError(f"Unknown model tier {tier!r}; choose from {sorted(MODEL_TIERS)}")
    cfg = MODEL_TIERS[tier]
    n_cont = 13 if cfg["lean"] else N_CONT
    cat_vocab = (9, 10, 4) if cfg["lean"] else tuple(CAT_VOCAB)
    return M1(
        channels=cfg["channels"],
        dilations=cfg["dilations"],
        emb_dim=cfg["emb_dim"],
        n_cont=n_cont,
        cat_vocab=cat_vocab,
    )


def model_from_ckpt(ckpt: dict) -> tuple[M1, bool]:
    """Reconstruct the exact M1 architecture from a saved checkpoint dict. Returns (model, lean)."""
    tier = ckpt.get("tier")
    if tier in MODEL_TIERS:
        return build_model(tier), bool(MODEL_TIERS[tier]["lean"])
    lean = bool(ckpt.get("lean", False))
    return build_model("diamond" if lean else "bedrock"), lean
