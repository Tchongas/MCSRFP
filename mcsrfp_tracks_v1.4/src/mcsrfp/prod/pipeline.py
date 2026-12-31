"""Single-pass in-memory .rrf -> tensor -> GPU embedding pipeline for 24/7 production.

Zero intermediate .npz tracks or tensors are written to disk.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import torch

from mcsrfp.data.anonymize import normalize_uuid, pseudo_id
from mcsrfp.data.dataset import RobustScaler, WindowDataset
from mcsrfp.features.tensorize import (
    LEAN_CAT_IDX,
    LEAN_CONT_IDX,
    tensorize_run,
)
from mcsrfp.models.tcn import model_from_ckpt
from mcsrfp.prod.store import EmbeddingStore
from mcsrfp.tracks import EmptyTrackError, build_track, phase_ids, player_events


def _ensure_tcc_importable(tcc_dir: Path | None = None) -> None:
    try:
        import rrf  # noqa: F401
        return
    except ImportError:
        pass
    candidates = [tcc_dir] if tcc_dir else []
    root = Path(__file__).resolve().parents[4]
    candidates.extend([root / "TCC", root.parent / "TCC"])
    for c in candidates:
        if c and (c / "rrf").exists():
            sys.path.insert(0, str(c))
            return
    raise ImportError("Could not locate TCC/rrf decoder package; pass tcc_dir.")


class LiveEmbedder:
    """In-memory .rrf -> 64-d unit embedding engine backed by a frozen M1-small checkpoint."""

    def __init__(
        self,
        ckpt_path: str | Path,
        *,
        device: str | None = None,
        tcc_dir: Path | None = None,
        batch_windows: int = 512,
    ):
        self.ckpt_path = Path(ckpt_path)
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.batch_windows = int(batch_windows)
        self.use_amp = (
            self.device.type == "cuda"
            and torch.cuda.get_device_capability(self.device)[0] >= 7
        )
        _ensure_tcc_importable(tcc_dir)

        ckpt = torch.load(self.ckpt_path, map_location="cpu", weights_only=False)
        self.scaler = RobustScaler()
        self.scaler.median_ = ckpt["scaler_med"]
        self.scaler.iqr_ = ckpt["scaler_iqr"]
        self.model, self.lean = model_from_ckpt(ckpt)
        self.model = self.model.to(self.device)
        self.model.load_state_dict(ckpt["model"])
        self.model.eval()
        self.model_id = self.ckpt_path.parent.name

    def embed_windows(self, cont: np.ndarray, cat: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray | None, int]:
        """Slice 1200-tick hop-600 windows (<=30% masked) and return (64-d unit emb, n_windows)."""
        vecs_x, vecs_c = [], []
        for s in range(0, len(cont) - 1200 + 1, 600):
            if mask[s:s + 1200].mean() > 0.30:
                continue
            c_win = self.scaler.transform(cont[s:s + 1200])
            k_win = WindowDataset.remap_cat(cat[s:s + 1200])
            if self.lean:
                c_win = c_win[:, LEAN_CONT_IDX]
                k_win = k_win[:, LEAN_CAT_IDX]
            vecs_x.append(c_win)
            vecs_c.append(k_win)
        if not vecs_x:
            return None, 0

        outs = []
        with torch.no_grad():
            for i in range(0, len(vecs_x), self.batch_windows):
                X = torch.from_numpy(np.stack(vecs_x[i:i + self.batch_windows])).float().to(self.device)
                C = torch.from_numpy(np.stack(vecs_c[i:i + self.batch_windows])).long().to(self.device)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=self.use_amp):
                    outs.append(self.model(X, C).float().cpu().numpy())
        all_w = np.concatenate(outs, axis=0)
        mean_v = all_w.mean(axis=0)
        norm = float(np.linalg.norm(mean_v))
        return (mean_v / max(norm, 1e-12)).astype(np.float32), len(vecs_x)

    def embed_rrf(
        self,
        rrf_path: str | Path,
        *,
        min_match_elo: int = 0,
        min_meta_version: int = 0,
    ) -> list[dict]:
        """Decode one .rrf in memory, tensorize, and return one embedding dict per player.

        If min_match_elo > 0, checks meta.json first (<1 ms) and returns [] if no player
        in the match has eloRate >= min_match_elo (avoids decompressing replay.rpd).
        """
        from rrf.chunks import iter_chunks
        from rrf.container import open_replay
        from rrf.records import decode_chunk

        path = Path(rrf_path)
        with zipfile.ZipFile(path) as zf:
            meta = json.loads(zf.read("meta.json"))
            if min_meta_version > 0 and int(meta.get("version") or 0) < min_meta_version:
                return []
            if min_match_elo > 0:
                elos = [int(p["eloRate"]) for p in meta.get("players", []) if p.get("eloRate") is not None]
                if not elos or max(elos) < min_match_elo:
                    return []
            timelines = []
            if not self.lean:
                try:
                    timelines = json.loads(zf.read("timelines.json"))
                except KeyError:
                    timelines = []

        nick_by_uuid = {
            normalize_uuid(p["uuid"]): p.get("nickname", "")
            for p in meta.get("players", [])
            if p.get("uuid")
        }
        date_ms = int(meta.get("date") or 0)

        # Group decoded chunks by player UUID in recording order
        by_player: dict[str, list] = {}
        raw_hashers: dict[str, hashlib._Hash] = {}
        with open_replay(path) as rep:
            for ch in iter_chunks(rep):
                uid = normalize_uuid(ch.uuid_hex)
                raw_hashers.setdefault(uid, hashlib.sha256()).update(ch.payload)
                by_player.setdefault(uid, []).extend(decode_chunk(ch))

        results = []
        for uid, recs in by_player.items():
            try:
                tr = build_track(recs)
            except EmptyTrackError:
                continue
            arrays = dict(tr.arrays)
            if not self.lean:
                pevs = player_events(timelines, uid)
                if pevs:
                    arrays["phase_id"] = phase_ids(arrays["tick"], pevs)
            cont, cat, mask = tensorize_run(arrays, tr.events)
            emb, n_win = self.embed_windows(cont, cat, mask)
            if emb is None:
                continue
            run_id = raw_hashers[uid].hexdigest()[:16]
            results.append({
                "run_id": run_id,
                "player_uuid": uid,
                "nickname": nick_by_uuid.get(uid, ""),
                "date_ms": date_ms,
                "emb": emb,
                "n_windows": n_win,
                "source_file": path.name,
            })
        return results

    def ingest_folder(
        self,
        folder: str | Path,
        store: EmbeddingStore,
        *,
        salt: str | None = None,
        batch_size: int = 25,
        backup_to: str | Path | None = None,
        min_match_elo: int = 0,
        min_meta_version: int = 0,
        max_files: int = 0,
        verbose: bool = True,
    ) -> dict:
        """Micro-batched single-pass ingest of new .rrf files in `folder` into `store`.

        When `max_files > 0`, takes the `max_files` newest unseen .rrf files (by mtime).
        """
        already = store.known_files()
        files = [f for f in Path(folder).glob("*.rrf") if f.name not in already]
        # Newest files first so max_files prioritizes recent replays
        files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        if max_files > 0 and len(files) > max_files:
            files = files[:max_files]
        total = len(files)
        if verbose and total > 0:
            print(f"[prod-ingest] {total} new .rrf files to process "
                  f"(min_elo={min_match_elo}, batch={batch_size}, device={self.device})",
                  flush=True)

        n_ok, n_skip, n_runs = 0, 0, 0
        pending: list[dict] = []
        pending_files: list[str] = []
        t0 = time.time()

        def _flush():
            nonlocal n_runs
            if pending:
                store.add_runs(pending)
                n_runs += len(pending)
                pending.clear()
            if pending_files:
                with store.conn:
                    for fn in pending_files:
                        store.mark_file_seen(fn)
                pending_files.clear()
            if backup_to is not None:
                store.backup_to(backup_to)

        for idx, f in enumerate(files, 1):
            try:
                rows = self.embed_rrf(
                    f, min_match_elo=min_match_elo, min_meta_version=min_meta_version
                )
            except Exception as exc:  # noqa: BLE001
                store.mark_skipped(f.name, str(exc)[:200])
                n_skip += 1
            else:
                if not rows:
                    store.mark_skipped(f.name, "filtered_or_no_valid_windows")
                    n_skip += 1
                else:
                    for r in rows:
                        pid = pseudo_id(salt, r["player_uuid"]) if salt else r["player_uuid"]
                        pending.append({
                            "run_id": r["run_id"],
                            "player_id": pid,
                            "date_ms": r["date_ms"],
                            "emb": r["emb"],
                            "source_file": r["source_file"],
                        })
                    pending_files.append(f.name)
                    n_ok += 1
            if idx % batch_size == 0 or idx == total:
                _flush()
                if verbose:
                    dt = max(time.time() - t0, 1e-3)
                    rate = idx / dt
                    eta = (total - idx) / max(rate, 1e-3)
                    print(f"  [{idx:4d}/{total}] ok={n_ok} runs={n_runs} skipped={n_skip} "
                          f"| {rate:4.1f} files/s | elapsed={dt:5.0f}s | eta={eta:4.0f}s",
                          flush=True)
        return {"files_ok": n_ok, "files_skipped": n_skip, "runs_embedded": n_runs}

    def check_rrf(self, rrf_path: str | Path, store: EmbeddingStore, *, top_k: int = 5) -> list[dict]:
        """Embed all players in a suspect .rrf and score each against `store`."""
        rows = self.embed_rrf(rrf_path)
        out = []
        for r in rows:
            matches = store.query(r["emb"], top_k=top_k)
            out.append({
                "run_id": r["run_id"],
                "nickname": r["nickname"],
                "n_windows": r["n_windows"],
                "matches": matches,
            })
        return out
