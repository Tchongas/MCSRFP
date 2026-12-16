"""S5a model tests (SPEC 9.1b, 9.5, Appendix A)."""
import numpy as np
import pytest
import torch
import torch.nn.functional as F

from mcsrfp.models.aam import AAMHead
from mcsrfp.models.tcn import m1_small, m1_tiny, N_CONT


def _batch(b=4, t=1200, seed=0):
    g = torch.Generator().manual_seed(seed)
    cont = torch.randn(b, t, N_CONT, generator=g)
    cat = torch.randint(0, 3, (b, t, 5), generator=g)
    return cont, cat


def test_output_shape_and_eval_determinism():
    torch.manual_seed(0)
    m = m1_small().eval()
    cont, cat = _batch()
    with torch.no_grad():
        e1, e2 = m(cont, cat), m(cont, cat)
    assert e1.shape == (4, 64)
    assert torch.equal(e1, e2)  # deterministic in eval mode
    assert torch.allclose(e1.norm(dim=1), torch.ones(4), atol=1e-5)


def test_param_count_small():
    n = sum(p.numel() for p in m1_small().parameters())
    assert abs(n - 230_000) < 30_000  # ~0.23M per spec


def test_receptive_field():
    assert m1_small().receptive_field() == 253
    assert m1_tiny().receptive_field() == 61  # 1+4+2*4*(1+2+4), debug model only


def test_no_nan():
    m = m1_tiny().eval()
    cont, cat = _batch(t=64)
    with torch.no_grad():
        assert torch.isfinite(m(cont, cat)).all()


def test_aam_hand_computed():
    # 2 classes, 2-dim embedding. e = [1,0]; w0 = [1,0] (true), w1 = [0,1].
    head = AAMHead(emb_dim=2, n_classes=2, s=30.0, m=0.2)
    with torch.no_grad():
        head.weight.copy_(torch.tensor([[1.0, 0.0], [0.0, 1.0]]))
    emb = torch.tensor([[1.0, 0.0]])
    labels = torch.tensor([0])
    logits = head(emb, labels, warmup_steps=0)
    # true class: s*cos(acos(1)+m) = 30*cos(0.2); other: 30*cos(90deg)=0
    expected = torch.tensor([[30.0 * np.cos(0.2), 0.0]], dtype=torch.float32)
    assert torch.allclose(logits, expected, atol=5e-3)  # acos->cos round-trip error


def test_aam_margin_warmup():
    head = AAMHead(emb_dim=2, n_classes=2, s=30.0, m=0.2)
    with torch.no_grad():
        head.weight.copy_(torch.tensor([[1.0, 0.0], [0.0, 1.0]]))
    emb, labels = torch.tensor([[1.0, 0.0]]), torch.tensor([0])
    head.set_step(0)
    l0 = head(emb, labels, warmup_steps=10)[0, 0].item()
    head.set_step(10)
    l10 = head(emb, labels, warmup_steps=10)[0, 0].item()
    assert l0 == pytest.approx(30.0)          # margin 0 at step 0
    assert l10 == pytest.approx(30 * np.cos(0.2), abs=5e-3)
    head.set_step(99)                          # warmup saturated
    assert head.current_margin(10) == pytest.approx(0.2)
