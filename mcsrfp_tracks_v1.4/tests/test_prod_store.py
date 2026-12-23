"""Tests for production SQLite WAL vector store & 3-prototype gallery."""
import numpy as np

from mcsrfp.prod.store import EmbeddingStore


def _unit(v):
    v = np.asarray(v, dtype=np.float32)
    return v / np.linalg.norm(v)


def test_store_append_dedupe_prototypes_and_query(tmp_path):
    db = tmp_path / "prod.sqlite3"
    store = EmbeddingStore(db, max_runs_per_player=6, model_id="m1-test",
                           thr_1pct=0.83, thr_01pct=0.92)

    # Player A drifts from dim 0 (old) -> dim 1 (middle) -> dim 2 (recent)
    e_old = _unit([1.0] + [0.0] * 63)
    e_mid = _unit([0.0, 1.0] + [0.0] * 62)
    e_new = _unit([0.0, 0.0, 1.0] + [0.0] * 61)
    e_b = _unit([0.0, 0.0, 0.0, 1.0] + [0.0] * 60)

    recs = []
    for i in range(4):
        recs.append({"run_id": f"a_old_{i}", "player_id": "pA", "date_ms": 100 + i, "emb": e_old})
    for i in range(4):
        recs.append({"run_id": f"a_mid_{i}", "player_id": "pA", "date_ms": 200 + i, "emb": e_mid})
    for i in range(4):
        recs.append({"run_id": f"a_new_{i}", "player_id": "pA", "date_ms": 300 + i, "emb": e_new})
    for i in range(3):
        recs.append({"run_id": f"b_{i}", "player_id": "pB", "date_ms": 100 + i, "emb": e_b})

    touched = store.add_runs(recs)
    assert touched == {"pA", "pB"}

    # Deduplication: re-adding same runs touches nobody
    assert store.add_runs(recs) == set()

    # Cap enforced on pA (12 -> 6 runs: 2 old + 2 mid + 2 recent), pB untouched (3)
    st = store.stats()
    assert st["n_players"] == 2
    assert st["n_runs"] == 9  # 6 for pA + 3 for pB

    # Query with an OLD pA run -> matches pA via bin 'old' with HIGH_CONFIDENCE_MATCH
    hits_old = store.query(e_old, top_k=2)
    assert hits_old[0]["player_id"] == "pA"
    assert hits_old[0]["matched_bin"] == "old"
    assert hits_old[0]["cosine"] > 0.99
    assert hits_old[0]["verdict"] == "HIGH_CONFIDENCE_MATCH"

    # Query with a RECENT pA run -> matches pA via bin 'recent'
    hits_new = store.query(e_new, top_k=2)
    assert hits_new[0]["player_id"] == "pA"
    assert hits_new[0]["matched_bin"] == "recent"
    assert hits_new[0]["cosine"] > 0.99

    # Query with a stranger -> UNKNOWN
    e_str = _unit([0.0] * 10 + [1.0] + [0.0] * 53)
    hits_str = store.query(e_str, top_k=2)
    assert hits_str[0]["verdict"] == "UNKNOWN"

    # Dead-letter skipped + online backup
    store.mark_skipped("bad.rrf", "zstd_error")
    assert store.is_skipped("bad.rrf")
    bak = tmp_path / "backup.sqlite3"
    store.backup_to(bak)
    assert bak.exists() and bak.stat().st_size > 0
    store.close()
