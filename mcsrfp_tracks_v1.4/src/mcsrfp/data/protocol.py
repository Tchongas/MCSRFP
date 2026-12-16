"""Folds, roles and run splits for the open-set protocol (SPEC 7.1, 7.2, 7.4).

Outputs per protocol directory `data/protocol/{name}/`:
  - players.parquet: fold, player_pseudo_id, role (known / val_unknown / test_unknown / casual)
  - runs.parquet:    fold, run_id, role (train / val / probe / query)
  - protocol.json:   seed, manifest hash, counts, and the O2 sequential-enrollment plan
                     (arrival order of test_unknown players + per-player arrival query,
                     enrollment run set, and later-query run set)

Roles and splits are deterministic given `seed`. Runs of `known` players are split by
SEED GROUP globally (both players of a match share a seed_key and stay together) into
train ~65% / val ~10% / probe ~25%. In the "temporal" protocol the newest 25% of each
known player's runs are probes instead and the rest splits 65:10 by seed group.
Known players with fewer than 3 probe runs are demoted to `casual`.

`check_leakage` enforces the rules of SPEC 7.5 on any (players, runs, manifest) triple;
it raises ValueError and is used both by the builder and by tests on purposefully leaky
splits.
"""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

UNUSABLE_FLAGS = {"duplicate", "short", "afk"}  # `quit` stays usable when kept
ROLES = ("known", "val_unknown", "test_unknown", "casual")
RUN_ROLES = ("train", "val", "probe", "query")
GALLERY_RUN_ROLES = {"train", "val"}

K_FOLDS = 5
VAL_UNKNOWN_FRAC = 0.10
TRAIN_FRAC = 0.65
VAL_RUN_FRAC = 0.10
MIN_PROBE_RUNS = 3
CASUAL_MIN_RUNS = 3
O2_ENROLL_RUNS = 10


def _usable(manifest: pd.DataFrame) -> pd.DataFrame:
    return manifest[~manifest["quality_flag"].isin(UNUSABLE_FLAGS)]


def _run_map(manifest: pd.DataFrame) -> pd.DataFrame:
    return manifest[["run_id", "player_pseudo_id", "seed_key", "match_id",
                     "index_record_sha256", "date_ms"]].drop_duplicates("run_id")


def assign_players(manifest: pd.DataFrame, *, min_runs: int, k: int, seed: int,
                   val_unknown_frac: float = VAL_UNKNOWN_FRAC,
                   casual_min: int = CASUAL_MIN_RUNS) -> pd.DataFrame:
    """fold, player_pseudo_id, role for all players with >= casual_min usable runs."""
    counts = _usable(manifest).groupby("player_pseudo_id").size()
    rng = random.Random(seed)
    eligible = sorted(counts[counts >= min_runs].index)
    casual = sorted(counts[(counts >= casual_min) & (counts < min_runs)].index)
    rng.shuffle(eligible)
    n_val = max(1, round(len(eligible) * val_unknown_frac)) if k > 1 else 0
    val_unknown, rest = eligible[:n_val], eligible[n_val:]
    chunks = np.array_split(np.asarray(rest, dtype=object), k)
    rows = []
    for fold in range(k):
        test_unknown = set(chunks[fold])
        for pid in rest:
            rows.append((fold, pid, "test_unknown" if pid in test_unknown else "known"))
        for pid in val_unknown:
            rows.append((fold, pid, "val_unknown"))
        for pid in casual:
            rows.append((fold, pid, "casual"))
    return pd.DataFrame(rows, columns=["fold", "player_pseudo_id", "role"])


def _split_seed_groups(seeds: list[str], train_frac: float, val_frac: float,
                       seed: int, fold: int, rest_label: str = "probe") -> dict[str, str]:
    """seed_key -> run role. Global so both players of a match stay together."""
    rng = random.Random(f"{seed}:{fold}")
    order = sorted(seeds)
    rng.shuffle(order)
    n = len(order)
    n_train = int(n * train_frac)
    n_val = int(n * val_frac)
    out = {}
    for i, s in enumerate(order):
        out[s] = "train" if i < n_train else ("val" if i < n_train + n_val else rest_label)
    return out


def assign_runs(manifest: pd.DataFrame, players: pd.DataFrame, *, protocol: str,
                min_runs: int, k: int, seed: int) -> pd.DataFrame:
    """fold, run_id, role (train/val/probe/query). Known players with < MIN_PROBE_RUNS
    probe runs are demoted to casual inside `players` (returned via `players` copy? no --
    use make_protocol which calls this then re-checks; this function only labels runs)."""
    usable = _run_map(_usable(manifest))
    role_of = players.set_index(["fold", "player_pseudo_id"])["role"].to_dict()
    run_rows = []
    demoted: set[tuple[int, str]] = set()
    for fold in range(k):
        known = {p for (f, p), r in role_of.items() if f == fold and r == "known"}
        fruns = usable[usable.player_pseudo_id.isin(known)]
        if protocol == "grouped":
            seed_role = _split_seed_groups(sorted(fruns.seed_key.unique()),
                                           TRAIN_FRAC, VAL_RUN_FRAC, seed, fold)
            run_role = fruns.seed_key.map(seed_role)
        elif protocol == "temporal":
            # newest 25% (>= MIN_PROBE_RUNS) of each known player's runs are probes;
            # whole SEED GROUPS follow them (replayed seeds exist), then the rest
            # splits 65:10 by seed group so gallery seeds stay disjoint from probes
            probe_seeds = set()
            for pid, sub in fruns.groupby("player_pseudo_id"):
                sub = sub.sort_values(["date_ms", "run_id"])
                probe_seeds.update(sub.tail(max(MIN_PROBE_RUNS, round(len(sub) * 0.25))).seed_key)
            probe_ids = set(fruns[fruns.seed_key.isin(probe_seeds)].run_id)
            rest = fruns[~fruns.run_id.isin(probe_ids)]
            seed_role = _split_seed_groups(sorted(rest.seed_key.unique()),
                                           TRAIN_FRAC / (TRAIN_FRAC + VAL_RUN_FRAC),
                                           VAL_RUN_FRAC / (TRAIN_FRAC + VAL_RUN_FRAC),
                                           seed, fold, rest_label="val")
            run_role = pd.Series(
                [("probe" if r in probe_ids else seed_role[s]) for r, s in
                 zip(fruns.run_id, fruns.seed_key)], index=fruns.index)
        else:
            raise ValueError(f"unknown protocol {protocol!r}")
        tmp = fruns.assign(role=run_role.values)
        # demote known players with too few probes
        probe_counts = tmp[tmp.role == "probe"].groupby("player_pseudo_id").size()
        for pid in known:
            if probe_counts.get(pid, 0) < MIN_PROBE_RUNS:
                demoted.add((fold, pid))
        demoted_here = {p for f, p in demoted if f == fold}
        tmp.loc[tmp.player_pseudo_id.isin(demoted_here), "role"] = "query"
        run_rows.append(tmp.assign(fold=fold)[["fold", "run_id", "role"]])
        # every non-known player's usable runs are queries (demoted players already
        # appear above through the shared match seed groups)
        others = usable[~usable.player_pseudo_id.isin(known)]
        run_rows.append(others.assign(fold=fold, role="query")[["fold", "run_id", "role"]])
    runs = pd.concat(run_rows, ignore_index=True)
    return runs, demoted


def o2_plan(manifest: pd.DataFrame, players: pd.DataFrame, *, seed: int) -> dict[str, Any]:
    """Sequential-enrollment plan per fold (SPEC 7.4): fixed arrival order of the
    test_unknown players; per player an arrival query (a run played on a seed not used
    for enrollment), an ordered enrollment set of up to O2_ENROLL_RUNS runs, and the
    remaining later-query runs."""
    usable = _run_map(_usable(manifest))
    plan = {}
    for fold in sorted(players.fold.unique()):
        tids = players[(players.fold == fold) & (players.role == "test_unknown")].player_pseudo_id
        rng = random.Random(f"{seed}:{fold}:o2")
        order = sorted(tids)
        rng.shuffle(order)
        entries = {}
        for pid in order:
            runs = usable[usable.player_pseudo_id == pid].sort_values(["date_ms", "run_id"])
            ids = runs.run_id.tolist()
            seeds = runs.seed_key.tolist()
            rng2 = random.Random(f"{seed}:{fold}:{pid}")
            idx = list(range(len(ids)))
            rng2.shuffle(idx)
            arrival = idx[0] if idx else None
            enroll_idx = [i for i in idx if i != arrival and seeds[i] != (seeds[arrival] if arrival is not None else None)]
            entries[pid] = dict(arrival_query=ids[arrival] if arrival is not None else None,
                                enroll=[ids[i] for i in enroll_idx[:O2_ENROLL_RUNS]],
                                later=[ids[i] for i in idx if i != arrival and i not in enroll_idx[:O2_ENROLL_RUNS]])
        plan[int(fold)] = dict(arrival_order=order, players=entries)
    return plan


def make_protocol(manifest: pd.DataFrame, *, protocol: str, min_runs: int = 20,
                  k: int = K_FOLDS, seed: int = 42,
                  manifest_hash: str | None = None) -> dict[str, Any]:
    players = assign_players(manifest, min_runs=min_runs, k=k, seed=seed)
    runs, demoted = assign_runs(manifest, players, protocol=protocol,
                                min_runs=min_runs, k=k, seed=seed)
    for fold, pid in demoted:
        players.loc[(players.fold == fold) & (players.player_pseudo_id == pid), "role"] = "casual"
    check_leakage(manifest, players, runs)
    sidecar = dict(protocol=protocol, seed=seed, k=k, min_runs=min_runs,
                   manifest_sha256=manifest_hash,
                   demoted_known_to_casual=sorted(list(demoted)),
                   counts=dict(
                       players={r: int((players.role == r).sum()) for r in ROLES},
                       runs={r: int((runs.role == r).sum()) for r in RUN_ROLES}),
                   o2=o2_plan(manifest, players, seed=seed))
    return dict(players=players, runs=runs, sidecar=sidecar)


def check_leakage(manifest: pd.DataFrame, players: pd.DataFrame, runs: pd.DataFrame) -> None:
    """Raise ValueError if any SPEC 7.5 leakage rule is violated.

    Scope note: within a fold the seed-group split guarantees that KNOWN players' gallery
    (train/val) seeds are disjoint from KNOWN players' probe seeds; this is verified here.
    Queries from val_unknown/test_unknown/casual players may legitimately share a seed
    with some gallery run (they were the opponent in that match): that is the sanctioned
    'same-seed strangers' situation (SPEC 7.5), measured by a control arm, not leakage.
    The eval-time rule 'a query never shares a seed with the gallery of the player it is
    scored against' is enforced where scores are computed, not here.
    """
    run_info = _run_map(manifest).set_index("run_id")
    dup = players.duplicated(["fold", "player_pseudo_id"])
    if dup.any():
        raise ValueError(f"player has two roles in a fold: {players[dup].player_pseudo_id.tolist()[:5]}")
    if runs.duplicated(["fold", "run_id"]).any():
        raise ValueError("a run has two roles in a fold")
    role_of = players.set_index(["fold", "player_pseudo_id"])["role"]
    j = runs.join(run_info, on="run_id")
    j = j.join(role_of.rename("player_role"), on=["fold", "player_pseudo_id"])
    bad = j[j.role.isin(GALLERY_RUN_ROLES) & (j.player_role != "known")]
    if len(bad):
        raise ValueError(f"unknown-role player appears in gallery/training: {len(bad)} runs")
    for fold, sub in j.groupby("fold"):
        gal = sub[sub.role.isin(GALLERY_RUN_ROLES)]
        probe = sub[(sub.role == "probe") & (sub.player_role == "known")]
        for col in ("seed_key", "match_id", "index_record_sha256"):
            shared = set(gal[col].dropna()) & set(probe[col].dropna())
            if shared:
                raise ValueError(f"fold {fold}: {col} shared between gallery and probe: "
                                 f"{len(shared)} values, e.g. {sorted(shared)[:3]}")
        # run_id uniqueness per fold already guarantees no run is in two roles


def write_protocol(result: dict[str, Any], out_dir: str | Path, *, overwrite: bool = False) -> None:
    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()) and not overwrite:
        raise FileExistsError(f"{out_dir} already exists; pass --overwrite")
    out_dir.mkdir(parents=True, exist_ok=True)
    result["players"].to_parquet(out_dir / "players.parquet", index=False)
    result["runs"].to_parquet(out_dir / "runs.parquet", index=False)
    (out_dir / "protocol.json").write_text(json.dumps(result["sidecar"], indent=2),
                                           encoding="utf-8")
