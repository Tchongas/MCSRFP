import hashlib
import json
import sqlite3
from pathlib import Path

import numpy as np
import pytest

from mcsrfp.data.anonymize import load_or_create_salt, pseudo_id
from mcsrfp.data.manifest import MANIFEST_COLUMNS, build_manifest

UUID_A = "7d320034571e405a9b6889104489a3c4"
UUID_B = "0d0f007a376a462299bf23f2f713b0e5"


def _meta(run_id, uuid, source="1.rrf", **over):
    m = dict(
        builder_version="0.3.0", angle_mode="absolute", tick_start=0, tick_end=100,
        n_ticks_raw=120, n_ticks_kept=100, quit=False, quit_tick=None, n_records_used=500,
        tick_regressions=0, max_regression_ticks=0, event_regressions=0,
        max_event_regression_ticks=0, n_world_change=1, n_fast_step=0, n_discont=2,
        orphan_delta_pos=0, orphan_delta_angle=0, n_player_remove=0,
        run_id=run_id, player_uuid=uuid, match_id="1234", match_type=2, meta_version=40,
        date_ms=1700000000000, seed_key="1:2:3", source_file=source, decoder_version="0.3.1",
        timeline={"n_timeline_events": 10, "phase_offset": 0, "monotone_violations": 0,
                  "monotone_details": [], "alignment": {"n_events": 5, "median_err_at_0": 0.0},
                  "world_ids": {"nether": {"world": 1, "tie": False, "minority": []}}},
    )
    m.update(over)
    return m


def _write_npz(tracks: Path, meta: dict):
    path = tracks / f"{meta['run_id']}.npz"
    np.savez_compressed(path, meta=np.array(json.dumps(meta)),
                        pos_updated=np.array([True, False, True]),
                        look_updated=np.array([True, True, False]))
    return path


def _write_log(log: Path, rows):
    log.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def _log_row(run_id, file="1.rrf", **over):
    r = dict(file=file, run_id=run_id, status="ok", n_ticks_kept=100, quit=False,
             active_ticks=80, validation={"look_updated_frac": 0.7})
    r.update(over)
    return r


def _index(path: Path):
    con = sqlite3.connect(path)
    con.executescript("""
        CREATE TABLE sources (path TEXT PRIMARY KEY, sha256 TEXT, status TEXT NOT NULL,
                              error_json TEXT, checked_at TEXT NOT NULL);
        CREATE TABLE replays (sha256 TEXT PRIMARY KEY, decoder_version TEXT NOT NULL,
                              match_id TEXT, match_type INTEGER, seed_key TEXT NOT NULL,
                              meta_json TEXT NOT NULL, chunk_count INTEGER NOT NULL,
                              record_count INTEGER NOT NULL, warnings_json TEXT NOT NULL);
        CREATE TABLE runs (sha256 TEXT NOT NULL, uuid TEXT NOT NULL, nickname TEXT NOT NULL,
                           record_sha256 TEXT, record_count INTEGER NOT NULL,
                           first_tick INTEGER, last_tick INTEGER, max_tick INTEGER,
                           PRIMARY KEY (sha256, uuid));
    """)
    meta_json = json.dumps({
        "version": 40, "matchId": "1234", "players": [
            {"uuid": UUID_A, "nickname": "alice", "eloRate": 1500, "eloRank": 7},
            {"uuid": UUID_B, "nickname": "bob", "eloRate": None, "eloRank": None},
        ],
    })
    con.execute("INSERT INTO sources VALUES (?,?,?,?,?)",
                ("E:/TCC data/TCC/replays/1.rrf", "srcsha", "verified", None, "t"))
    con.execute("INSERT INTO replays VALUES (?,?,?,?,?,?,?,?,?)",
                ("srcsha", "0.3.1", "1234", 2, "1:2:3", meta_json, 3, 999, "[]"))
    con.execute("INSERT INTO runs VALUES (?,?,?,?,?,?,?,?)",
                ("srcsha", UUID_A, "alice", "rec_aaa", 500, 0, 119, 119))
    con.execute("INSERT INTO runs VALUES (?,?,?,?,?,?,?,?)",
                ("srcsha", UUID_B, "bob", "rec_bbb", 400, 0, 119, 119))
    con.commit()
    con.close()


@pytest.fixture()
def project(tmp_path):
    tracks = tmp_path / "tracks"
    tracks.mkdir()
    index = tmp_path / "tcc.sqlite3"
    _index(index)
    log = tmp_path / "build_log.jsonl"
    return tracks, index, log


def test_salt_created_once_and_stable(tmp_path):
    private = tmp_path / "private"
    s1 = load_or_create_salt(private)
    assert len(s1) == 64 and all(c in "0123456789abcdef" for c in s1)
    assert load_or_create_salt(private) == s1
    assert (private / "salt.txt").read_text().strip() == s1


def test_pseudo_id_shape_and_determinism():
    a = pseudo_id("salt", UUID_A)
    assert len(a) == 10 and all(c in "0123456789abcdef" for c in a)
    assert a == pseudo_id("salt", UUID_A.upper()) == pseudo_id("salt", "7d320034-571e-405a-9b68-89104489a3c4")
    assert a != pseudo_id("salt", UUID_B) and a != pseudo_id("other", UUID_A)
    # HMAC, not a plain hash of the uuid
    assert a != hashlib.sha256(UUID_A.encode()).hexdigest()[:10]


def test_build_manifest_columns_and_pseudonymization(project):
    tracks, index, log = project
    metas = [_meta("a" * 16, UUID_A), _meta("b" * 16, UUID_B)]
    for m in metas:
        _write_npz(tracks, m)
    _write_log(log, [_log_row("a" * 16), _log_row("b" * 16)])
    manifest, truth, report = build_manifest(tracks, log, index, salt="s")
    assert list(manifest.columns) == MANIFEST_COLUMNS
    assert len(manifest) == 2
    row = manifest[manifest.run_id == "a" * 16].iloc[0]
    assert row.player_pseudo_id == pseudo_id("s", UUID_A)
    assert row.index_record_sha256 == "rec_aaa"
    assert row.elo_rate == 1500 and "elo_rank" not in manifest.columns
    assert row.quality_flag == "ok" and row.has_phase and not row.quit
    assert row.active_ticks == 80 and abs(row.look_updated_frac - 0.7) < 1e-9
    # no identity may appear anywhere in the manifest
    assert not manifest.astype(str).apply(lambda c: c.str.contains(UUID_A[:8])).any().any()
    assert set(truth.columns) >= {"player_pseudo_id", "uuid", "nickname", "n_usable_runs"}
    t = truth[truth.player_pseudo_id == pseudo_id("s", UUID_B)].iloc[0]
    assert t.uuid == UUID_B and t.nickname == "bob" and t.n_usable_runs == 1
    assert report["n_runs"] == 2 and report["builder_versions"] == ["0.3.0"]


def test_manifest_refuses_mixed_builder_versions(project):
    tracks, index, log = project
    _write_npz(tracks, _meta("a" * 16, UUID_A))
    _write_npz(tracks, _meta("b" * 16, UUID_B, builder_version="0.2.0"))
    _write_log(log, [_log_row("a" * 16), _log_row("b" * 16)])
    with pytest.raises(ValueError, match="builder"):
        build_manifest(tracks, log, index, salt="s")


def test_manifest_quality_flags(project):
    tracks, index, log = project
    _write_npz(tracks, _meta("a" * 16, UUID_A, quit=True, quit_tick=90))
    _write_npz(tracks, _meta("b" * 16, UUID_B, timeline={"n_timeline_events": 0, "world_ids": {}}))
    _write_npz(tracks, _meta("c" * 16, UUID_B, source="9.rrf",
                            timeline={"n_timeline_events": 5, "world_ids": {
                                "overworld": {"world": None, "tie": True, "minority": ["x"]}}}))
    _write_log(log, [_log_row("a" * 16, quit=True), _log_row("b" * 16), _log_row("c" * 16)])
    manifest, truth, _ = build_manifest(tracks, log, index, salt="s")
    flags = dict(zip(manifest.run_id, manifest.quality_flag))
    assert flags["a" * 16] == "quit"
    assert flags["b" * 16] == "no_timeline"
    row = manifest[manifest.run_id == "c" * 16].iloc[0]
    assert row.world_vote_tie and row.phase_conflict
    assert truth[truth.uuid == UUID_B].iloc[0].n_usable_runs == 2  # no_timeline still usable


def test_manifest_missing_log_row_and_duplicate_flag(project):
    tracks, index, log = project
    _write_npz(tracks, _meta("a" * 16, UUID_A))
    _write_npz(tracks, _meta("d" * 16, UUID_B, source="9.rrf"))  # not in the index
    _write_log(log, [_log_row("a" * 16)])  # d has no log row
    manifest, truth, report = build_manifest(tracks, log, index, salt="s")
    row_d = manifest[manifest.run_id == "d" * 16].iloc[0]
    assert row_d.index_record_sha256 is None
    # no log row: active ticks and look fraction are computed from the track arrays
    assert row_d.active_ticks == 3 and abs(row_d.look_updated_frac - 2 / 3) < 1e-9
    assert report["missing_log_row"] == 1
    assert row_d.quality_flag == "ok"  # missing index cross-reference alone is not a flag


def test_manifest_thresholds_assign_short_afk_and_usable(project):
    tracks, index, log = project
    _write_npz(tracks, _meta("a" * 16, UUID_A, n_ticks_kept=100))   # 80 active -> short at 3000
    _write_npz(tracks, _meta("b" * 16, UUID_B, n_ticks_kept=100))   # 20 active -> afk at 0.5
    _write_log(log, [_log_row("a" * 16), _log_row("b" * 16, active_ticks=20)])
    th = {"min_active_ticks": 3000, "max_afk_share": 0.5, "keep_quit_runs": True}
    manifest, truth, _ = build_manifest(tracks, log, index, salt="s", thresholds=th)
    flags = dict(zip(manifest.run_id, manifest.quality_flag))
    assert flags["a" * 16] == "short" and flags["b" * 16] == "afk"
    assert truth.set_index("uuid").n_usable_runs.to_dict() == {UUID_A: 0, UUID_B: 0}


def test_report_prints_histograms_without_uuids(project, capsys):
    tracks, index, log = project
    _write_npz(tracks, _meta("a" * 16, UUID_A))
    _write_log(log, [_log_row("a" * 16)])
    _, _, report = build_manifest(tracks, log, index, salt="s")
    text = json.dumps(report)
    assert UUID_A not in text and "histograms" in report
    assert "players_with_runs" in report


def test_select_stratified_runs_keeps_old_mid_recent():
    import pandas as pd
    from mcsrfp.data.manifest import select_stratified_runs

    rows = [{"run_id": f"a{i:03d}", "player_pseudo_id": "pA", "date_ms": 1000 + i} for i in range(100)]
    rows += [{"run_id": f"b{i:03d}", "player_pseudo_id": "pB", "date_ms": 2000 + i} for i in range(5)]
    df = pd.DataFrame(rows)
    out = select_stratified_runs(df, max_per_player=10)
    a = out[out.player_pseudo_id == "pA"].sort_values("date_ms")
    b = out[out.player_pseudo_id == "pB"]
    assert len(a) == 10
    assert a.iloc[0]["date_ms"] == 1000      # oldest kept
    assert a.iloc[-1]["date_ms"] == 1099     # newest kept
    assert len(b) == 5                        # smaller player untouched
