"""S5b: train M1-small on one fold, one seed (SPEC 9.1b optimization settings).

AdamW lr 2e-3 (1-epoch warm-up then cosine to 60), weight decay 1e-4 except BatchNorm
and biases, batch 128, grad clip 5.0, AAM margin warm-up over the first 10 epochs,
early stopping patience 8 on validation EER. Augmentation on: gaussian noise (sigma
.02 scaled units) + camera-velocity scaling U[0.8,1.25].

Validation each epoch: embed val runs of known players + val_unknown runs (fixed
hop-600 windows, mean per run); gallery = train-run centroids; metrics = rank-1 on
val and EER (val targets vs val_unknown strangers). Checkpoint on lowest EER.
Never touches probe runs or test_unknown players.

Logs JSONL + CSV (+ TensorBoard if installed) under runs/<date>-m1small-f<k>-s<seed>/.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
import sys
import time
from datetime import date
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("ABSL_MIN_LOG_LEVEL", "3")

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as Fn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mcsrfp.data.dataset import RobustScaler, WindowDataset  # noqa: E402
from mcsrfp.data.manifest import manifest_hash  # noqa: E402
from mcsrfp.eval.ablate import SIGNAL_GROUPS, apply_channel_mask  # noqa: E402
from mcsrfp.eval.embed_eval import fast_embed_runs  # noqa: E402
from mcsrfp.eval.openset import cosine_scores, eer, gallery_centroids  # noqa: E402
from mcsrfp.features.tensorize import (  # noqa: E402
    CAMERA_VELOCITY_IDX,
    CAT_CHANNELS,
    CAT_UNKNOWN,
    LEAN_CAT_IDX,
    LEAN_CAT_VOCAB,
    LEAN_CONT_IDX,
    load_tensor,
)
from mcsrfp.models import AAMHead, m1_small  # noqa: E402
from mcsrfp.models.tcn import MODEL_TIERS, build_model  # noqa: E402

BATCH, EPOCHS, PATIENCE = 128, 60, 8


def embed_runs(model, tensors_dir, rids, scaler, batch=512, device="cpu",
               keep_groups=None, drop_groups=None, cache=None, lean=False):
    def _tf(c, k):
        if keep_groups or drop_groups:
            c, k = apply_channel_mask(
                c, k, keep_groups=keep_groups, drop_groups=drop_groups, mode="zero"
            )
        if lean:
            c = c[:, LEAN_CONT_IDX]
            k = k[:, LEAN_CAT_IDX]
        return c, k

    tf = _tf if (keep_groups or drop_groups or lean) else None
    embs, _ = fast_embed_runs(
        model, tensors_dir, rids, scaler, torch.device(device),
        batch=batch, transform_fn=tf, cache=cache,
    )
    return embs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--protocol", default="data/protocol/grouped",
                    help="protocol directory (data/protocol/grouped or data/protocol/temporal)")
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--batch", type=int, default=BATCH, help="training batch size (default 128)")
    ap.add_argument("--eval-every", type=int, default=1,
                    help="run validation every N epochs (early-stop patience counts evals)")
    ap.add_argument("--steps-per-epoch", type=int, default=None,
                    help="cap optimizer steps per epoch (default: len(ds)//BATCH)")
    ap.add_argument("--max-cache", type=int, default=10000,
                    help="max runs held in RAM LRU cache (0 = unlimited)")
    ap.add_argument("--val-gallery-per-player", type=int, default=10,
                    help="max train runs per player for training-time val gallery (0 = all)")
    ap.add_argument("--keep-groups", nargs="+", default=None,
                    help="S6 ablation: train using only these signal groups")
    ap.add_argument("--drop-groups", nargs="+", default=None,
                    help="S6 ablation: train without these signal groups")
    ap.add_argument("--no-aug", action="store_true", help="disable training augmentation")
    ap.add_argument("--tier", choices=list(MODEL_TIERS), default="diamond",
                    help="model tier: bedrock (legacy 23-ch), iron, diamond (default), netherite")
    ap.add_argument("--tag", default=None, help="optional suffix for run directory name")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    tier_cfg = MODEL_TIERS[args.tier]
    args.lean = bool(tier_cfg["lean"])
    k, seed = args.fold, args.seed
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"\n=== [08_train] {args.tier.upper()} (lean={args.lean}) | fold={k} seed={seed} epochs={args.epochs} | {device} ({gpu_name}) ===",
          flush=True)

    tensors = ROOT / "data" / "tensors" / manifest_hash(ROOT / "data" / "manifest.parquet")[:12]
    manifest = pd.read_parquet(ROOT / "data" / "manifest.parquet")
    m = manifest.set_index("run_id")
    players = pd.read_parquet(ROOT / args.protocol / "players.parquet")
    runs = pd.read_parquet(ROOT / args.protocol / "runs.parquet")
    known = set(players[(players.fold == k) & (players.role == "known")].player_pseudo_id)
    val_unk = set(players[(players.fold == k) & (players.role == "val_unknown")].player_pseudo_id)
    rf = runs[runs.fold == k]
    by_role = {role: [r for r in rf[rf.role == role].run_id
                      if m.loc[r, "player_pseudo_id"] in known]
               for role in ("train", "val")}
    unk_ids = [r for r in rf[rf.role == "query"].run_id
               if m.loc[r, "player_pseudo_id"] in val_unk]

    rows = [{"run_id": r, "player_pseudo_id": m.loc[r, "player_pseudo_id"],
             "n_ticks_kept": int(m.loc[r, "n_ticks_kept"])}
            for r in by_role["train"]]
    max_cache = None if args.max_cache == 0 else args.max_cache
    ds = WindowDataset(rows, tensors, mode="train", seed=seed,
                       augment_noise=not args.no_aug, augment_sens=not args.no_aug,
                       max_cache=max_cache)
    # Fit RobustScaler on a deterministic sample of up to 500 training runs (<400 MB RAM)
    all_tr_rids = [r for p in ds.players for r in ds.runs[p]]
    fit_rng = np.random.default_rng(seed)
    sample_rids = (all_tr_rids if len(all_tr_rids) <= 500
                   else [all_tr_rids[i] for i in fit_rng.choice(len(all_tr_rids), 500, replace=False)])
    fit_conts, fit_masks = [], []
    for r in sample_rids:
        c, _, mk = load_tensor(tensors / f"{r}.npz")
        fit_conts.append(c)
        fit_masks.append(mk)
    scaler = RobustScaler().fit(fit_conts, fit_masks)
    del fit_conts, fit_masks
    ds.scaler = scaler
    print(f"ready: {len(ds.players)} players, {len(all_tr_rids)} train runs, "
          f"{len(ds)} windows/epoch (LRU cache={max_cache})", flush=True)

    # Subsample train runs per player for fast training-time val gallery (0 = all)
    if args.val_gallery_per_player > 0:
        val_gal_ids = [r for p in ds.players for r in ds.runs[p][:args.val_gallery_per_player]]
    else:
        val_gal_ids = by_role["train"]

    suffix = f"-{args.tag}" if args.tag else ""
    out_dir = ROOT / "runs" / f"{date.today()}-{args.tier}-f{k}-s{seed}{suffix}"
    out_dir.mkdir(parents=True, exist_ok=True)
    log_f = open(out_dir / "train_log.jsonl", "a")
    try:
        from torch.utils.tensorboard import SummaryWriter
        tb = SummaryWriter(out_dir / "tb")
    except Exception:
        tb = None

    model = build_model(args.tier).to(device)
    head = AAMHead(tier_cfg["emb_dim"], len(ds.players)).to(device)
    # weight decay only on non-BN, non-bias params (SPEC 9.1b)
    decay, nodecay = [], []
    for mod in (model, head):
        for name, p in mod.named_parameters():
            (nodecay if name.endswith("bias") or "bn" in name or ".b" in name
             else decay).append(p)
    opt = torch.optim.AdamW([
        {"params": decay, "weight_decay": 1e-4},
        {"params": nodecay, "weight_decay": 0.0}], lr=0.0)
    steps_per_epoch = args.steps_per_epoch or (len(ds) // args.batch)
    total_steps = args.epochs * steps_per_epoch
    margin_warmup = 10 * steps_per_epoch
    player_idx = {p: i for i, p in enumerate(ds.players)}

    def set_lr(step):
        base = 2e-3
        if step < steps_per_epoch:
            lr = base * step / steps_per_epoch
        else:
            t = (step - steps_per_epoch) / max(1, total_steps - steps_per_epoch)
            lr = base * 0.5 * (1 + np.cos(np.pi * t))
        for g in opt.param_groups:
            g["lr"] = lr
        return lr

    rng = np.random.default_rng(seed)
    use_amp = (device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 7)
    amp_scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    print(f"config: steps/ep={steps_per_epoch} eval_every={args.eval_every} "
          f"amp_fp16={use_amp} out={out_dir.name}", flush=True)
    print("Epoch   |  loss  |    lr    | val_r1 | val_eer |  time  | status", flush=True)
    print("--------+--------+----------+--------+---------+--------+-------", flush=True)

    # GPU-side scaler, categorical unknown indices, and optional ablation masks
    med_t = torch.from_numpy(scaler.median_.astype(np.float32)).to(device).view(1, 1, -1)
    iqr_t = torch.from_numpy(scaler.iqr_.astype(np.float32)).to(device).view(1, 1, -1)
    cat_unk_t = torch.tensor([CAT_UNKNOWN[c] for c in CAT_CHANNELS], dtype=torch.long, device=device).view(1, 1, -1)
    drop_cont_idx, drop_cat_idx = [], []
    if args.keep_groups is not None:
        dropped = [g for g in SIGNAL_GROUPS if g not in args.keep_groups]
    elif args.drop_groups is not None:
        dropped = list(args.drop_groups)
    else:
        dropped = []
    for g in dropped:
        drop_cont_idx.extend(SIGNAL_GROUPS[g]["cont"])
        drop_cat_idx.extend(SIGNAL_GROUPS[g]["cat"])

    def _build_batch(idxs):
        items = [ds.raw_item(i) for i in idxs]
        X = torch.from_numpy(np.stack([it[0] for it in items]))
        C = torch.from_numpy(np.stack([it[1] for it in items]))
        y = torch.tensor([it[2] for it in items], dtype=torch.long)
        if device.type == "cuda":
            X, C, y = X.pin_memory(), C.pin_memory(), y.pin_memory()
        return X, C, y

    step, best_eer, bad_epochs = 0, np.inf, 0
    t_train = time.time()
    pool = ThreadPoolExecutor(max_workers=2)
    n_ds = len(ds)
    for epoch in range(args.epochs):
        ds.set_epoch(epoch)
        model.train()
        ep_loss, ep_n, t0 = 0.0, 0, time.time()
        all_idxs = rng.integers(n_ds, size=(steps_per_epoch, args.batch)).tolist()
        prefetch = [pool.submit(_build_batch, all_idxs[i]) for i in range(min(2, steps_per_epoch))]
        for b_i in range(steps_per_epoch):
            X, C, y = prefetch.pop(0).result()
            if b_i + 2 < steps_per_epoch:
                prefetch.append(pool.submit(_build_batch, all_idxs[b_i + 2]))
            X = (X.to(device, non_blocking=True).float() - med_t) / iqr_t
            C = C.to(device, non_blocking=True).long()
            C = torch.where((C < 0) | (C >= cat_unk_t), cat_unk_t, C)
            y = y.to(device, non_blocking=True)
            if not args.no_aug:
                X = X + torch.randn_like(X) * 0.02
                scale = torch.empty((X.shape[0], 1, 1), device=device).uniform_(0.8, 1.25)
                X[:, :, CAMERA_VELOCITY_IDX] = X[:, :, CAMERA_VELOCITY_IDX] * scale
            if drop_cont_idx:
                X[:, :, drop_cont_idx] = 0.0
            for j in drop_cat_idx:
                C[:, :, j] = CAT_UNKNOWN[CAT_CHANNELS[j]]
            if args.lean:
                X = X[:, :, LEAN_CONT_IDX]
                C = C[:, :, LEAN_CAT_IDX]
            lr = set_lr(step)
            opt.zero_grad(set_to_none=True)
            head.set_step(step)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                emb = model(X, C)
            loss = Fn.cross_entropy(head(emb.float(), y, margin_warmup), y)
            amp_scaler.scale(loss).backward()
            amp_scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(
                list(model.parameters()) + list(head.parameters()), 5.0)
            amp_scaler.step(opt)
            amp_scaler.update()
            ep_loss += loss.item()
            ep_n += 1
            step += 1
        # ---- validation (every --eval-every epochs, and always epoch 0) ----
        eval_epoch = epoch == 0 or (epoch + 1) % args.eval_every == 0 or epoch == args.epochs - 1
        rank1 = val_eer = None
        if eval_epoch:
            ge = embed_runs(model, tensors, val_gal_ids, scaler, device=device,
                            keep_groups=args.keep_groups, drop_groups=args.drop_groups,
                            cache=ds.cache, lean=args.lean)
            cents = gallery_centroids(np.stack(list(ge.values())),
                                      np.array([m.loc[r, "player_pseudo_id"] for r in ge]))
            pids = np.array(sorted(cents))
            Cm = np.stack([cents[p] for p in pids])
            ve = embed_runs(model, tensors, by_role["val"], scaler, device=device,
                            keep_groups=args.keep_groups, drop_groups=args.drop_groups,
                            cache=ds.cache, lean=args.lean)
            S = cosine_scores(np.stack(list(ve.values())), Cm)
            tp = np.array([m.loc[r, "player_pseudo_id"] for r in ve])
            rank1 = float(np.mean(pids[S.argmax(1)] == tp))
            ue = embed_runs(model, tensors, unk_ids, scaler, device=device,
                            keep_groups=args.keep_groups, drop_groups=args.drop_groups,
                            cache=ds.cache, lean=args.lean)
            genuine = np.array([S[i, np.where(pids == tp[i])[0][0]] for i in range(len(S))])
            stranger = cosine_scores(np.stack(list(ue.values())), Cm).max(1) if ue else np.array([0.5])
            val_eer = eer(genuine, stranger)
        rec = {"epoch": epoch, "loss": ep_loss / max(ep_n, 1), "lr": lr,
               "val_rank1": rank1, "val_eer": val_eer,
               "epoch_s": round(time.time() - t0, 1), "margin": head.current_margin(margin_warmup)}
        if device.type == "cuda":
            rec["gpu_mb"] = round(torch.cuda.max_memory_allocated() / 2**20)
        log_f.write(json.dumps(rec) + "\n")
        log_f.flush()
        if tb:
            for key in ("loss", "val_rank1", "val_eer", "lr", "margin"):
                if rec[key] is not None:
                    tb.add_scalar(key, rec[key], epoch)
            tb.flush()
        status = ""
        if eval_epoch:
            if val_eer < best_eer:
                best_eer, bad_epochs = val_eer, 0
                status = "*BEST"
                torch.save({"model": model.state_dict(), "head": head.state_dict(),
                            "epoch": epoch, "val_eer": val_eer, "scaler_med": scaler.median_,
                            "scaler_iqr": scaler.iqr_, "players": ds.players,
                            "tier": args.tier, "lean": bool(args.lean),
                            "emb_dim": tier_cfg["emb_dim"]},
                           out_dir / "best.pt")
            else:
                bad_epochs += 1
                status = f"wait({bad_epochs}/{PATIENCE})"
        r1_s = f"{rank1 * 100:5.1f}%" if rank1 is not None else "   -- "
        eer_s = f"{val_eer * 100:6.2f}%" if val_eer is not None else "    -- "
        print(f"{epoch + 1:2d}/{args.epochs:<4d} | {rec['loss']:6.3f} | {lr:8.2e} | {r1_s} | {eer_s} | "
              f"{rec['epoch_s']:5.1f}s | {status}", flush=True)
        if eval_epoch and bad_epochs >= PATIENCE:
            print(f"Early stop at epoch {epoch + 1} (best val_eer={best_eer * 100:.2f}%)", flush=True)
            break
    pool.shutdown(wait=False)
    tot_m = (time.time() - t_train) / 60.0
    print(f"=== [08_train] DONE | best val_eer={best_eer * 100:.2f}% | {tot_m:.1f} min | saved -> {out_dir} ===\n",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
