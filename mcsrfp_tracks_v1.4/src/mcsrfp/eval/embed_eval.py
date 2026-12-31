"""Open-set embedding evaluation and Gate M verdict logic (SPEC 7.3, 9.5, S5c)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as Fn

from mcsrfp.data.dataset import RobustScaler, WindowDataset
from mcsrfp.eval.openset import (
    as_norm_scores,
    bootstrap_players,
    cosine_scores,
    dir_at_far,
    eer,
    gallery_centroids,
    rank_at_k,
)


def evaluate_o1_embeddings(
    gal_emb: np.ndarray,
    gal_pids: np.ndarray,
    probe_emb: np.ndarray,
    probe_pids: np.ndarray,
    val_unk_emb: np.ndarray,
    test_unk_emb: np.ndarray,
    casual_emb: np.ndarray | None = None,
    *,
    n_boot: int = 1000,
    seed: int = 42,
    as_norm: bool = False,
) -> dict:
    """Evaluate protocol O1 on pre-computed run-level embeddings.

    Gallery centroids are computed from (gal_emb, gal_pids).
    Thresholds for FAR 1% and 0.1% are calibrated on val_unk_emb only, then applied
    to probe_emb (targets) and test_unk_emb / casual_emb (strangers).
    """
    gal_pids = np.asarray(gal_pids)
    probe_pids = np.asarray(probe_pids)

    cents = gallery_centroids(gal_emb, gal_pids)
    pids = np.array(sorted(cents))
    C = np.stack([cents[p] for p in pids])

    def _score(q: np.ndarray) -> np.ndarray:
        if as_norm:
            return as_norm_scores(q, C, C, top_k=50)
        return cosine_scores(q, C)

    S = _score(probe_emb)
    pid_to_col = {p: i for i, p in enumerate(pids)}
    own = np.array([pid_to_col[p] for p in probe_pids])
    genuine = S[np.arange(len(S)), own]

    # Pooled wrong-pair EER (matches M0 convention in 05_baseline.py)
    imp_mat = S.copy()
    imp_mat[np.arange(len(S)), own] = np.nan
    eer_pooled = eer(genuine, imp_mat[~np.isnan(imp_mat)])

    # Open-set stranger EER: genuine probe scores vs test_unknown best centroid scores
    val_best = _score(val_unk_emb).max(axis=1) if len(val_unk_emb) else np.empty(0)
    test_best = _score(test_unk_emb).max(axis=1) if len(test_unk_emb) else np.empty(0)
    eer_strangers = eer(genuine, test_best)

    # Rank-1 / Rank-5
    r1 = rank_at_k(S, pids, probe_pids, 1)
    r5 = rank_at_k(S, pids, probe_pids, 5)

    # DIR @ 1% and 0.1% FAR (threshold calibrated on val_unknown)
    dir1, far1_val, thr1 = dir_at_far(S, probe_pids, pids, val_best, 0.01)
    dir01, far01_val, thr01 = dir_at_far(S, probe_pids, pids, val_best, 0.001)
    stranger_far1 = float(np.mean(test_best >= thr1)) if len(test_best) else float("nan")
    stranger_far01 = float(np.mean(test_best >= thr01)) if len(test_best) else float("nan")

    casual_far1 = casual_far01 = float("nan")
    n_casual = 0
    if casual_emb is not None and len(casual_emb) > 0:
        cas_best = _score(casual_emb).max(axis=1)
        casual_far1 = float(np.mean(cas_best >= thr1))
        casual_far01 = float(np.mean(cas_best >= thr01))
        n_casual = len(casual_emb)

    # Player-bootstrap 95% CIs (SPEC 7.5: resample players, never queries)
    r1_by_p = {
        p: (pids[S[probe_pids == p].argmax(axis=1)] == p).astype(float)
        for p in np.unique(probe_pids)
    }
    rank1_ci = bootstrap_players(
        r1_by_p,
        lambda d: float(np.mean(np.concatenate(list(d.values())))),
        n_boot=n_boot,
        seed=seed,
    )

    gen_by_p = {p: genuine[probe_pids == p] for p in np.unique(probe_pids)}
    eer_strangers_ci = bootstrap_players(
        gen_by_p,
        lambda d: eer(np.concatenate(list(d.values())), test_best),
        n_boot=n_boot,
        seed=seed,
    )

    return {
        "n_known": len(pids),
        "n_probes": len(probe_pids),
        "n_val_unknown": len(val_unk_emb),
        "n_test_unknown": len(test_unk_emb),
        "n_casual": n_casual,
        "rank1": r1,
        "rank5": r5,
        "rank1_ci": rank1_ci,
        "eer_strangers": eer_strangers,
        "eer_strangers_ci": eer_strangers_ci,
        "eer_pooled": eer_pooled,
        "dir1": dir1,
        "far1_val": far1_val,
        "thr1": thr1,
        "stranger_far1": stranger_far1,
        "dir01": dir01,
        "far01_val": far01_val,
        "thr01": thr01,
        "stranger_far01": stranger_far01,
        "casual_far1": casual_far1,
        "casual_far01": casual_far01,
    }


def check_gate_m(
    seed_results: list[dict],
    gate_cfg: dict,
    *,
    m0_eer: float | None = None,
    sanity_overfit_pass: bool = True,
    sanity_random_labels_pass: bool = True,
) -> tuple[bool, list[tuple[str, bool, str]]]:
    """Evaluate Gate M pass/fail criteria (SPEC 9.5) from fixed config thresholds."""
    checks: list[tuple[str, bool, str]] = []

    san = gate_cfg["sanity"]
    ok_san = (sanity_overfit_pass == san["overfit_pass"]) and (
        sanity_random_labels_pass == san["random_labels_pass"]
    )
    checks.append((
        "sanity: overfit and random-labels tests pass",
        ok_san,
        f"overfit={sanity_overfit_pass}, random_labels={sanity_random_labels_pass}",
    ))

    gen = gate_cfg["generalization"]
    eers = [r["eer_strangers"] for r in seed_results]
    eer_ubs = [r["eer_strangers_ci"][2] for r in seed_results]
    dirs = [r["dir1"] for r in seed_results]
    ok_gen_eer = bool(seed_results) and all(
        e <= gen["eer_max"] and ub <= gen["eer_ub95_max"] for e, ub in zip(eers, eer_ubs)
    )
    checks.append((
        f"generalization: test_unknown EER <= {gen['eer_max']:.0%} & UB95 <= {gen['eer_ub95_max']:.0%}",
        ok_gen_eer,
        f"max EER={max(eers):.4f}, max UB95={max(eer_ubs):.4f}" if seed_results else "no runs",
    ))

    ok_dir = bool(seed_results) and all(d > gen["dir_at_far_1pct_min"] for d in dirs)
    checks.append((
        f"generalization: DIR@1%FAR > {gen['dir_at_far_1pct_min']:.0%}",
        ok_dir,
        f"min DIR@1%={min(dirs):.4f}" if seed_results else "no runs",
    ))

    ident = gate_cfg["identification"]
    r1s = [r["rank1"] for r in seed_results]
    r1_lbs = [r["rank1_ci"][1] for r in seed_results]
    ok_id = bool(seed_results) and all(
        r1 >= ident["rank1_min"] and lb >= ident["rank1_lb95_min"]
        for r1, lb in zip(r1s, r1_lbs)
    )
    checks.append((
        f"identification: rank-1 >= {ident['rank1_min']:.0%} & LB95 >= {ident['rank1_lb95_min']:.0%}",
        ok_id,
        f"min rank-1={min(r1s):.4f}, min LB95={min(r1_lbs):.4f}" if seed_results else "no runs",
    ))

    if m0_eer is not None:
        tol = gate_cfg["vs_baseline"]["max_eer_worse_than_m0"]
        pooled = [r["eer_pooled"] for r in seed_results]
        ok_m0 = bool(seed_results) and all(e <= m0_eer + tol for e in pooled)
        checks.append((
            f"vs_baseline: M1-small pooled EER <= M0 ({m0_eer:.4f}) + {tol:.2f}",
            ok_m0,
            f"max M1 pooled EER={max(pooled):.4f}" if seed_results else "no runs",
        ))

    stab = gate_cfg["stability"]
    min_seeds = int(gate_cfg.get("min_seeds", 3))
    spread = (max(eers) - min(eers)) if seed_results else float("inf")
    ok_stab = len(seed_results) >= min_seeds and spread <= stab["eer_spread_max"]
    checks.append((
        f"stability: >= {min_seeds} seeds & EER spread <= {stab['eer_spread_max']:.0%}",
        ok_stab,
        f"n_seeds={len(seed_results)}, spread={spread:.4f}",
    ))

    return all(ok for _, ok, _ in checks), checks


def fast_embed_runs(
    model,
    tensors_dir: Path,
    rids: list[str],
    scaler: RobustScaler,
    device: torch.device,
    *,
    batch: int = 512,
    transform_fn=None,
    cache: dict | None = None,
    keep_windows_for: set[str] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Cross-run batched inference with automatic fp16 AMP on CUDA sm_70+ (T4/L4/A100).

    Accumulates up to `batch` windows across multiple runs before each GPU forward pass,
    dramatically improving GPU utilization while staying under ~1.2 GB VRAM.
    """
    model.eval()
    use_amp = (device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 7)
    run_embs: dict[str, np.ndarray] = {}
    win_embs: dict[str, np.ndarray] = {}

    buf_x: list[np.ndarray] = []
    buf_c: list[np.ndarray] = []
    buf_meta: list[tuple[str, int]] = []  # (rid, n_windows_in_buf)
    pending: dict[str, list[np.ndarray]] = {}

    def _flush():
        if not buf_x:
            return
        X = torch.from_numpy(np.stack(buf_x)).float().to(device, non_blocking=True)
        C = torch.from_numpy(np.stack(buf_c)).long().to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            out = model(X, C).float().cpu().numpy()
        off = 0
        for rid, cnt in buf_meta:
            pending.setdefault(rid, []).append(out[off:off + cnt])
            off += cnt
        buf_x.clear()
        buf_c.clear()
        buf_meta.clear()

    def _finalize(rid: str):
        parts = pending.pop(rid, None)
        if not parts:
            return
        all_w = np.concatenate(parts, axis=0)
        mean_v = all_w.mean(axis=0)
        norm = float(np.linalg.norm(mean_v))
        run_embs[rid] = (mean_v / max(norm, 1e-12)).astype(np.float32)
        if keep_windows_for and rid in keep_windows_for:
            win_embs[rid] = all_w.astype(np.float32)

    with torch.no_grad():
        for rid in rids:
            if cache is not None and rid in cache:
                cont, cat, mask = cache[rid]
            else:
                p = tensors_dir / f"{rid}.npz"
                if not p.exists():
                    continue
                d = np.load(p)
                cont, cat, mask = d["cont"], d["cat"], d["mask"]

            n_added = 0
            for s in range(0, len(cont) - 1200 + 1, 600):
                if mask[s:s + 1200].mean() > 0.30:
                    continue
                c_win = scaler.transform(cont[s:s + 1200])
                k_win = WindowDataset.remap_cat(cat[s:s + 1200])
                if transform_fn is not None:
                    c_win, k_win = transform_fn(c_win, k_win)
                buf_x.append(c_win)
                buf_c.append(k_win)
                n_added += 1
                if len(buf_x) >= batch:
                    buf_meta.append((rid, n_added))
                    n_added = 0
                    _flush()
            if n_added > 0:
                buf_meta.append((rid, n_added))
            if rid in pending and not any(m[0] == rid for m in buf_meta):
                _finalize(rid)
        _flush()
        for rid in list(pending):
            _finalize(rid)
    return run_embs, win_embs
