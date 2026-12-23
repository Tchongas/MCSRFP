"""Build the run manifest and the private truth table (SPEC 4.3).

Inputs:
  - `data/tracks/*.npz` metas (top level only; scratch subdirectories are ignored). The
    npz meta is the only place the build reads real UUIDs from.
  - `data/tracks/build_log.jsonl` for `active_ticks` and `look_updated_frac` (not in meta).
  - the TCC SQLite index for `record_sha256` (cross-reference), nickname and Elo
    (`meta_json.players[].eloRate/eloRank`), joined by (normalized uuid, source basename).

Rules enforced here:
  - every track must carry the same `builder_version` (mixed versions are refused);
  - the manifest and the report contain NO uuid or nickname; identities live only in the
    truth table, which is written under `data/private/`.

`quality_flag` precedence: `duplicate` > `afk` > `short` > `quit` > `no_timeline` > `ok`.
`short`/`afk` thresholds come from `configs/data.yaml` (chosen by the author, SPEC 11) and
are passed via `thresholds`; without them those flags are not assigned. A run is usable
when its flag is not `duplicate`/`short`/`afk` (plus `quit` unless `keep_quit_runs` is
false). `n_usable_runs` in the truth table counts usable runs.
"""
from __future__ import annotations

import json
import sqlite3
from collections import Counter
from pathlib import Path, PurePath
from typing import Any

import numpy as np
import pandas as pd

from .anonymize import normalize_uuid, pseudo_id

MANIFEST_COLUMNS = [
    "run_id", "index_record_sha256", "player_pseudo_id", "match_id", "seed_key",
    "date_ms", "match_type", "meta_version", "builder_version", "n_ticks_kept",
    "active_ticks", "look_updated_frac", "quit", "quality_flag", "has_phase",
    "phase_conflict", "world_vote_tie", "max_regression_ticks",
    "max_event_regression_ticks", "path", "elo_rate",
]

TRUTH_COLUMNS = ["player_pseudo_id", "uuid", "nickname", "n_usable_runs"]

# Candidate thresholds for the histogram report only; nothing is applied (SPEC 11).
CANDIDATE_MIN_ACTIVE_TICKS = [3000, 6000, 12000]          # 2.5 / 5 / 10 minutes
CANDIDATE_MAX_AFK_SHARE = [0.5, 0.6, 0.7, 0.8]
CANDIDATE_MAX_QUIT_TAIL_TICKS = [600, 1200, 6000]         # 30 s / 1 min / 5 min
RUN_COUNT_LEVELS = [3, 5, 10, 20, 30]


def read_track_meta(npz_path: Path) -> dict[str, Any]:
    """Read only the `meta` JSON string of a track npz (arrays are not loaded)."""
    with np.load(npz_path, allow_pickle=False) as z:
        return json.loads(str(z["meta"]))


def _load_log(log_path: Path) -> dict[str, dict[str, Any]]:
    """run_id -> first 'ok' log row."""
    rows = {}
    for line in Path(log_path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("status") == "ok" and row.get("run_id") not in rows:
            rows[row["run_id"]] = row
    return rows


def _load_index(index_path: str | Path) -> tuple[dict, dict]:
    """(uuid, basename) -> record info; uuid -> nickname."""
    uri = Path(index_path).resolve().as_uri() + "?mode=ro"
    by_run: dict[tuple[str, str], dict[str, Any]] = {}
    nicknames: dict[str, str] = {}
    with sqlite3.connect(uri, uri=True) as con:
        con.row_factory = sqlite3.Row
        con.execute("PRAGMA query_only=ON")
        for r in con.execute("""
            SELECT s.path AS spath, r.uuid, r.record_sha256, r.nickname, p.meta_json
            FROM sources s JOIN replays p ON p.sha256 = s.sha256
            JOIN runs r ON r.sha256 = p.sha256
        """):
            uid = normalize_uuid(r["uuid"])
            nicknames.setdefault(uid, r["nickname"])
            key = (uid, PurePath(r["spath"]).name)
            if key in by_run:
                continue
            elo_rate = elo_rank = None
            for p in json.loads(r["meta_json"]).get("players", []):
                if normalize_uuid(p.get("uuid", "")) == uid:
                    elo_rate, elo_rank = p.get("eloRate"), p.get("eloRank")
                    break
            by_run[key] = dict(record_sha256=r["record_sha256"],
                               elo_rate=elo_rate, elo_rank=elo_rank)
    return by_run, nicknames


def _quit_tail_ticks(meta: dict[str, Any]) -> int | None:
    if not meta.get("quit") or meta.get("quit_tick") is None:
        return None
    last = meta["tick_start"] + meta["n_ticks_raw"] - 1
    return int(last - meta["quit_tick"])


def _text_histogram(values: np.ndarray, bins: int = 10, width: int = 40) -> list[str]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return ["  (no data)"]
    counts, edges = np.histogram(values, bins=bins)
    top = counts.max() or 1
    lines = []
    for c, lo, hi in zip(counts, edges[:-1], edges[1:]):
        lines.append(f"  [{lo:>10.1f},{hi:>10.1f}) {'#' * max(1, round(c / top * width)) if c else ''} {c}")
    return lines


def build_manifest(tracks_dir: str | Path, log_path: str | Path, index_path: str | Path,
                   salt: str, thresholds: dict[str, Any] | None = None,
                   ) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    thresholds = thresholds or {}
    min_active = thresholds.get("min_active_ticks")
    max_afk = thresholds.get("max_afk_share")
    keep_quit = bool(thresholds.get("keep_quit_runs", True))
    tracks_dir = Path(tracks_dir)
    log_by_run = _load_log(log_path)
    index_by_run, nicknames = _load_index(index_path)

    metas = []
    npz_paths = {}
    for npz in sorted(tracks_dir.glob("*.npz")):
        metas.append(read_track_meta(npz))
        npz_paths[metas[-1]["run_id"]] = npz
    versions = sorted({m.get("builder_version") for m in metas})
    if len(versions) > 1:
        raise ValueError(f"Mixed builder_version values {versions}; refusing to build one manifest")

    index_sha = Counter()
    missing_log_row = 0
    rows = []
    for m in metas:
        run_id = m["run_id"]
        uid = normalize_uuid(m["player_uuid"])
        log = log_by_run.get(run_id, {})
        missing_log_row += int("active_ticks" not in log)
        if "active_ticks" not in log:
            # the run predates the current log (only 'exists' rows or an early test build):
            # compute the same two quantities from the track arrays instead
            with np.load(npz_paths[run_id], allow_pickle=False) as z:
                pos, look = z["pos_updated"], z["look_updated"]
                log = {**log, "active_ticks": int((pos | look).sum()),
                       "validation": {**(log.get("validation") or {}),
                                      "look_updated_frac": float(look.mean())}}
        idx = index_by_run.get((uid, m["source_file"]), {})
        if idx.get("record_sha256"):
            index_sha[idx["record_sha256"]] += 1
        tl = m.get("timeline") or {}
        world_ids = tl.get("world_ids") or {}
        quit_ = bool(m.get("quit", log.get("quit", False)))
        rows.append(dict(
            run_id=run_id,
            index_record_sha256=idx.get("record_sha256"),
            player_pseudo_id=pseudo_id(salt, uid),
            match_id=m.get("match_id"), seed_key=m.get("seed_key"),
            date_ms=m.get("date_ms"), match_type=m.get("match_type"),
            meta_version=m.get("meta_version"), builder_version=m.get("builder_version"),
            n_ticks_kept=m.get("n_ticks_kept"),
            active_ticks=log.get("active_ticks"),
            look_updated_frac=(log.get("validation") or {}).get("look_updated_frac"),
            quit=quit_,
            has_phase=bool(tl.get("n_timeline_events")),
            phase_conflict=any(bool(i.get("minority")) for i in world_ids.values()),
            world_vote_tie=any(bool(i.get("tie")) for i in world_ids.values()),
            max_regression_ticks=m.get("max_regression_ticks"),
            max_event_regression_ticks=m.get("max_event_regression_ticks"),
            path=f"{tracks_dir.name}/{npz_name(m)}",
            elo_rate=idx.get("elo_rate"),
            # working columns, dropped before return
            _uuid=uid, _afk_share=None, _quit_tail=_quit_tail_ticks(m),
            _n_timeline=tl.get("n_timeline_events", 0),
        ))
    manifest = pd.DataFrame(rows)
    manifest["_afk_share"] = 1.0 - manifest["active_ticks"] / manifest["n_ticks_kept"]

    dupes = {sha for sha, n in index_sha.items() if n > 1}
    unusable = {"duplicate", "short", "afk"}

    def _flag(r):
        if r.index_record_sha256 in dupes:
            return "duplicate"
        if max_afk is not None and r._afk_share > max_afk:
            return "afk"
        if min_active is not None and r.active_ticks < min_active:
            return "short"
        if r.quit:
            return "quit"
        if not r._n_timeline:
            return "no_timeline"
        return "ok"
    manifest["quality_flag"] = manifest.apply(_flag, axis=1)
    manifest["_usable"] = ~manifest["quality_flag"].isin(unusable) & (
        keep_quit | (manifest["quality_flag"] != "quit"))

    truth = (manifest.groupby("player_pseudo_id", as_index=False)
             .agg(uuid=("_uuid", "first"),
                  n_usable_runs=("_usable", "sum")))
    truth["nickname"] = truth["uuid"].map(nicknames)
    truth = truth[TRUTH_COLUMNS].sort_values("player_pseudo_id").reset_index(drop=True)

    manifest = (manifest.drop(columns=["_uuid", "_afk_share", "_quit_tail", "_n_timeline", "_usable"])
                .sort_values("run_id").reset_index(drop=True))[MANIFEST_COLUMNS]

    active = manifest["active_ticks"].astype(float)
    afk = 1.0 - manifest["active_ticks"] / manifest["n_ticks_kept"]
    usable_counts = manifest[~manifest["quality_flag"].isin(unusable) & (
        keep_quit | (manifest["quality_flag"] != "quit"))].groupby("player_pseudo_id").size()
    report = dict(
        n_runs=int(len(manifest)),
        n_players=int(manifest["player_pseudo_id"].nunique()),
        builder_versions=versions,
        thresholds=dict(thresholds),
        quality_flags=dict(Counter(manifest["quality_flag"])),
        missing_log_row=missing_log_row,
        missing_index_ref=int(manifest["index_record_sha256"].isna().sum()),
        histograms={
            "active_ticks": _text_histogram(active),
            "afk_share": _text_histogram(afk),
            "quit_tail_ticks": _text_histogram(
                np.array([_quit_tail_ticks(m) for m in metas if _quit_tail_ticks(m) is not None])),
        },
        candidate_thresholds={
            "min_active_ticks": {n: int((active < n).sum()) for n in CANDIDATE_MIN_ACTIVE_TICKS},
            "max_afk_share": {n: int((afk > n).sum()) for n in CANDIDATE_MAX_AFK_SHARE},
            "max_quit_tail_ticks": {
                n: int(sum(1 for m in metas
                           if (t := _quit_tail_ticks(m)) is not None and t > n))
                for n in CANDIDATE_MAX_QUIT_TAIL_TICKS},
        },
        players_with_runs={n: int((usable_counts >= n).sum()) for n in RUN_COUNT_LEVELS},
    )
    return manifest, truth, report


def npz_name(meta: dict[str, Any]) -> str:
    return f"{meta['run_id']}.npz"


def manifest_hash(path: str | Path) -> str:
    import hashlib
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def select_stratified_runs(df: pd.DataFrame, max_per_player: int) -> pd.DataFrame:
    """Cap runs per player by keeping 3 contiguous chronological blocks:
    oldest Z + middle Y + newest X (shifting automatically as new runs arrive).
    Players with <= max_per_player runs are kept untouched.
    """
    if max_per_player <= 0 or df.empty:
        return df
    n_old = max_per_player // 3
    n_mid = max_per_player // 3
    n_new = max_per_player - n_old - n_mid  # newest gets any remainder
    keep_idx = []
    for _, sub in df.groupby("player_pseudo_id", sort=False):
        n = len(sub)
        if n <= max_per_player:
            keep_idx.append(sub.index)
        else:
            s = sub.sort_values(["date_ms", "run_id"])
            old_part = s.index[:n_old]
            new_part = s.index[n - n_new:]
            mid_start = (n - n_mid) // 2
            mid_part = s.index[mid_start:mid_start + n_mid]
            keep_idx.append(np.concatenate([old_part, mid_part, new_part]))
    return df.loc[np.concatenate(keep_idx)].copy()
