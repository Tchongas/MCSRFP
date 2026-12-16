import pandas as pd
import pytest

from mcsrfp.data.protocol import (
    MIN_PROBE_RUNS,
    assign_players,
    check_leakage,
    make_protocol,
    o2_plan,
)


def _manifest(n_eligible=30, runs_per=25, n_casual=8, casual_runs=5, k_runs=None):
    """Synthetic manifest: eligible players with `runs_per` usable runs on pairwise
    shared seeds, casual players with `casual_runs`."""
    rows = []
    for i in range(n_eligible):
        for j in range(runs_per):
            rows.append(dict(
                run_id=f"e{i:03d}r{j:03d}", player_pseudo_id=f"elig{i:03d}",
                seed_key=f"s{j:03d}", match_id=f"m{j:04d}", index_record_sha256=f"h{i:03d}{j:03d}",
                date_ms=1700000000000 + j * 1000 + i, quality_flag="ok"))
    for i in range(n_casual):
        for j in range(casual_runs):
            rows.append(dict(
                run_id=f"c{i:03d}r{j:03d}", player_pseudo_id=f"cas{i:03d}",
                seed_key=f"cs{i}{j}", match_id=f"cm{i}{j}", index_record_sha256=f"ch{i}{j}",
                date_ms=1700000000000 + j * 1000, quality_flag="ok"))
    # one unusable run must never appear in splits
    rows.append(dict(run_id="badrun", player_pseudo_id="elig000", seed_key="sbad",
                     match_id="mbad", index_record_sha256="hbad", date_ms=1,
                     quality_flag="short"))
    return pd.DataFrame(rows)


def test_assign_players_roles_and_folds():
    players = assign_players(_manifest(), min_runs=20, k=5, seed=42)
    assert set(players.role) == {"known", "val_unknown", "test_unknown", "casual"}
    for fold in range(5):
        sub = players[players.fold == fold]
        assert not sub.duplicated("player_pseudo_id").any()
    # every non-val eligible is test_unknown exactly once
    tu = players[players.role == "test_unknown"].groupby("player_pseudo_id").size()
    n_val = players[players.role == "val_unknown"].player_pseudo_id.nunique()
    assert n_val == max(1, round(30 * 0.10))
    assert len(tu) == 30 - n_val and (tu == 1).all()
    # casual players appear in every fold, test-only
    cas = players[players.role == "casual"].groupby("player_pseudo_id").size()
    assert (cas == 5).all() and len(cas) == 8


def test_assign_players_deterministic():
    a = assign_players(_manifest(), min_runs=20, k=5, seed=42)
    b = assign_players(_manifest(), min_runs=20, k=5, seed=42)
    pd.testing.assert_frame_equal(a, b)
    c = assign_players(_manifest(), min_runs=20, k=5, seed=7)
    assert not a.equals(c)


@pytest.mark.parametrize("protocol", ["grouped", "temporal"])
def test_make_protocol_counts_and_probes(protocol):
    res = make_protocol(_manifest(), protocol=protocol, min_runs=20, k=5, seed=42,
                        manifest_hash="x")
    players, runs = res["players"], res["runs"]
    check_leakage(_manifest(), players, runs)  # must not raise
    for fold in range(5):
        sub = runs[runs.fold == fold]
        known = players[(players.fold == fold) & (players.role == "known")].player_pseudo_id
        known_runs = sub[sub.run_id.str.startswith("e")]
        # probes exist and every remaining known player has >= MIN_PROBE_RUNS
        probes = known_runs[known_runs.role == "probe"]
        per = probes.assign(pid=probes.run_id.str[:6]).groupby("pid").size()
        # run_id "e{i:03d}r{j:03d}" -> prefix "e{i:03d}r0"; pseudo "elig{i:03d}"
        still_known = {"e" + p[4:] + "r0" for p in known}
        assert (per.reindex(sorted(still_known)).fillna(0) >= MIN_PROBE_RUNS).all()
        # train ~65%, val ~10%, probe ~25% of known players' split runs
        frac = known_runs[known_runs.role.isin({"train", "val", "probe"})].role.value_counts(normalize=True)
        assert frac["train"] == pytest.approx(0.65, abs=0.15)
        assert frac["probe"] == pytest.approx(0.25, abs=0.15)
        # unknown/casual runs are all queries, never trained
        q = sub[~sub.run_id.str.startswith("e")]
        assert set(q.role) == {"query"}
        # unusable run nowhere
        assert "badrun" not in set(sub.run_id)
    # sidecar counts
    assert res["sidecar"]["protocol"] == protocol and res["sidecar"]["k"] == 5


def test_temporal_probes_are_newest():
    res = make_protocol(_manifest(), protocol="temporal", min_runs=20, k=5, seed=42)
    runs = res["runs"]
    man = _manifest().set_index("run_id")
    for fold in range(5):
        sub = runs[(runs.fold == fold) & (runs.role == "probe")]
        for pid, grp in sub.assign(pid=sub.run_id.str[:6]).groupby("pid"):
            all_runs = man[man.player_pseudo_id == "elig" + pid[1:4]].sort_values("date_ms")
            newest = set(all_runs.tail(len(grp)).index)
            assert set(grp.run_id) <= newest


def test_o2_plan_structure():
    man = _manifest()
    players = assign_players(man, min_runs=20, k=5, seed=42)
    plan = o2_plan(man, players, seed=42)
    for fold in plan.values():
        order = fold["arrival_order"]
        assert len(order) == len(fold["players"])
        for pid, e in fold["players"].items():
            assert e["arrival_query"] in set(pd.Series(
                _manifest().run_id)) or e["arrival_query"] is not None
            assert e["arrival_query"] not in e["enroll"]
            assert e["arrival_query"] not in e["later"]
            assert not set(e["enroll"]) & set(e["later"])
            assert len(e["enroll"]) <= 10


def test_o2_enroll_seed_differs_from_arrival():
    man = _manifest(runs_per=6, n_eligible=8)
    players = assign_players(man, min_runs=20, k=2, seed=3)
    plan = o2_plan(man, players, seed=3)
    seeds = _manifest().set_index("run_id").seed_key
    for fold in plan.values():
        for e in fold["players"].values():
            if e["arrival_query"] and e["enroll"]:
                assert seeds[e["arrival_query"]] not in set(seeds[list(e["enroll"])])
