"""Production SQLite WAL vector store with 3 shifting chronological prototypes
(old / middle / recent), dirty-player-only updates, dead-letter skipping, and
safe online backup.
"""
from __future__ import annotations

import sqlite3
import time
from pathlib import Path

import numpy as np

BIN_NAMES = {0: "old", 1: "middle", 2: "recent"}


def _l2(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32)
    n = float(np.linalg.norm(v))
    return v / max(n, 1e-12)


class EmbeddingStore:
    """Append-only SQLite WAL store for 64-d run embeddings and 3-bin player prototypes."""

    def __init__(
        self,
        db_path: str | Path,
        *,
        max_runs_per_player: int = 60,
        model_id: str | None = None,
        thr_1pct: float = 0.834,
        thr_01pct: float = 0.900,
    ):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.max_runs_per_player = int(max_runs_per_player)
        self.thr_1pct = float(thr_1pct)
        self.thr_01pct = float(thr_01pct)

        self.conn = sqlite3.connect(str(self.db_path))
        self.conn.execute("PRAGMA journal_mode=WAL;")
        self.conn.execute("PRAGMA synchronous=NORMAL;")
        self._init_schema()
        if model_id is not None:
            self.set_meta("model_id", model_id)
        self.set_meta("thr_1pct", str(self.thr_1pct))
        self.set_meta("thr_01pct", str(self.thr_01pct))
        self.set_meta("max_runs_per_player", str(self.max_runs_per_player))

        # Hot in-memory prototype matrix for <1 ms queries
        self._proto_dirty = True
        self._proto_pids: np.ndarray = np.empty(0, dtype=object)
        self._proto_bins: np.ndarray = np.empty(0, dtype=np.int32)
        self._proto_mat: np.ndarray = np.empty((0, 64), dtype=np.float32)

    def _init_schema(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS meta (
                key TEXT PRIMARY KEY,
                value TEXT
            );
            CREATE TABLE IF NOT EXISTS runs (
                run_id TEXT PRIMARY KEY,
                player_id TEXT NOT NULL,
                date_ms INTEGER NOT NULL,
                emb BLOB NOT NULL,
                source_file TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_runs_player_date
                ON runs(player_id, date_ms, run_id);
            CREATE TABLE IF NOT EXISTS prototypes (
                player_id TEXT NOT NULL,
                bin_idx INTEGER NOT NULL,
                emb BLOB NOT NULL,
                n_runs INTEGER NOT NULL,
                PRIMARY KEY (player_id, bin_idx)
            );
            CREATE TABLE IF NOT EXISTS skipped (
                source_file TEXT PRIMARY KEY,
                reason TEXT,
                ts INTEGER
            );
            CREATE TABLE IF NOT EXISTS seen_runs (
                run_id TEXT PRIMARY KEY
            );
            CREATE TABLE IF NOT EXISTS seen_files (
                source_file TEXT PRIMARY KEY,
                ts INTEGER
            );
            """
        )
        self.conn.commit()

    def set_meta(self, key: str, value: str) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)", (key, value)
        )
        self.conn.commit()

    def get_meta(self, key: str, default: str | None = None) -> str | None:
        row = self.conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return row[0] if row else default

    def mark_skipped(self, source_file: str, reason: str) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO skipped(source_file, reason, ts) VALUES (?, ?, ?)",
            (source_file, reason, int(time.time())),
        )
        self.conn.commit()

    def is_skipped(self, source_file: str) -> bool:
        row = self.conn.execute(
            "SELECT 1 FROM skipped WHERE source_file = ?", (source_file,)
        ).fetchone()
        return row is not None

    def mark_file_seen(self, source_file: str) -> None:
        self.conn.execute(
            "INSERT OR IGNORE INTO seen_files(source_file, ts) VALUES (?, ?)",
            (source_file, int(time.time())),
        )

    def known_files(self) -> set[str]:
        """All source_file names already ingested or skipped (for O(1) watcher filtering)."""
        r1 = {r[0] for r in self.conn.execute("SELECT source_file FROM seen_files")}
        r2 = {r[0] for r in self.conn.execute("SELECT source_file FROM skipped")}
        return r1 | r2

    def top_similar_pairs(self, top_k: int = 20) -> list[dict]:
        """Return top-K most similar distinct player pairs across all old/mid/recent prototypes."""
        self._refresh_matrix()
        if len(self._proto_mat) < 2:
            return []
        S = self._proto_mat @ self._proto_mat.T
        pids = self._proto_pids
        best: dict[tuple[str, str], float] = {}
        for i in range(len(pids)):
            for j in range(i + 1, len(pids)):
                if pids[i] == pids[j]:
                    continue
                pair = (str(pids[i]), str(pids[j])) if pids[i] < pids[j] else (str(pids[j]), str(pids[i]))
                s = float(S[i, j])
                if s > best.get(pair, -1.0):
                    best[pair] = s
        ranked = sorted(best.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
        return [
            {"player_a": a, "player_b": b, "cosine": sc, "verdict": self._verdict(sc)}
            for (a, b), sc in ranked
        ]

    def add_runs(self, records: list[dict]) -> set[str]:
        """Batch-insert new run embeddings in 1 transaction, enforce 3-block per-player cap,
        and recompute prototypes ONLY for touched players. Returns set of touched player_ids."""
        if not records:
            return set()
        touched: set[str] = set()
        with self.conn:
            for r in records:
                cur_seen = self.conn.execute(
                    "INSERT OR IGNORE INTO seen_runs(run_id) VALUES (?)", (r["run_id"],)
                )
                if cur_seen.rowcount == 0:
                    continue
                emb_bytes = _l2(r["emb"]).astype(np.float32).tobytes()
                cur = self.conn.execute(
                    "INSERT OR IGNORE INTO runs(run_id, player_id, date_ms, emb, source_file) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (r["run_id"], r["player_id"], int(r["date_ms"]), emb_bytes, r.get("source_file")),
                )
                if cur.rowcount > 0:
                    touched.add(r["player_id"])
            for pid in touched:
                self._cap_and_recompute_player(pid)
        if touched:
            self._proto_dirty = True
        return touched

    def _cap_and_recompute_player(self, player_id: str) -> None:
        rows = self.conn.execute(
            "SELECT run_id, date_ms, emb FROM runs WHERE player_id = ? ORDER BY date_ms ASC, run_id ASC",
            (player_id,),
        ).fetchall()
        n = len(rows)
        if n == 0:
            return

        # Enforce shifting 3-block cap (oldest Z + middle Y + newest X)
        cap = self.max_runs_per_player
        if cap > 0 and n > cap:
            n_old = cap // 3
            n_mid = cap // 3
            n_new = cap - n_old - n_mid
            mid_start = (n - n_mid) // 2
            keep_idx = set(range(0, n_old)) | set(range(mid_start, mid_start + n_mid)) | set(range(n - n_new, n))
            drop_ids = [rows[i][0] for i in range(n) if i not in keep_idx]
            if drop_ids:
                self.conn.executemany("DELETE FROM runs WHERE run_id = ?", [(rid,) for rid in drop_ids])
            rows = [rows[i] for i in sorted(keep_idx)]
            n = len(rows)

        embs = np.stack([np.frombuffer(r[2], dtype=np.float32) for r in rows], axis=0)
        self.conn.execute("DELETE FROM prototypes WHERE player_id = ?", (player_id,))
        if n < 3:
            c = _l2(embs.mean(axis=0)).astype(np.float32)
            self.conn.execute(
                "INSERT INTO prototypes(player_id, bin_idx, emb, n_runs) VALUES (?, ?, ?, ?)",
                (player_id, 2, c.tobytes(), n),  # bin 2 = recent
            )
        else:
            chunks = np.array_split(np.arange(n), 3)
            for bin_idx, idx in enumerate(chunks):
                if len(idx) == 0:
                    continue
                c = _l2(embs[idx].mean(axis=0)).astype(np.float32)
                self.conn.execute(
                    "INSERT INTO prototypes(player_id, bin_idx, emb, n_runs) VALUES (?, ?, ?, ?)",
                    (player_id, bin_idx, c.tobytes(), len(idx)),
                )

    def _refresh_matrix(self) -> None:
        if not self._proto_dirty:
            return
        rows = self.conn.execute(
            "SELECT player_id, bin_idx, emb FROM prototypes ORDER BY player_id, bin_idx"
        ).fetchall()
        if not rows:
            self._proto_pids = np.empty(0, dtype=object)
            self._proto_bins = np.empty(0, dtype=np.int32)
            self._proto_mat = np.empty((0, 64), dtype=np.float32)
        else:
            self._proto_pids = np.array([r[0] for r in rows], dtype=object)
            self._proto_bins = np.array([r[1] for r in rows], dtype=np.int32)
            self._proto_mat = np.stack([np.frombuffer(r[2], dtype=np.float32) for r in rows], axis=0)
        self._proto_dirty = False

    def _verdict(self, score: float) -> str:
        if score >= self.thr_01pct:
            return "HIGH_CONFIDENCE_MATCH"
        if score >= self.thr_1pct:
            return "LIKELY_MATCH"
        return "UNKNOWN"

    def query(self, emb: np.ndarray, top_k: int = 5) -> list[dict]:
        """Score one 64-d embedding against all 3-bin prototypes; returns top_k players."""
        self._refresh_matrix()
        if len(self._proto_mat) == 0:
            return []
        q = _l2(emb)
        sims = self._proto_mat @ q  # (N_prototypes,)
        # Max similarity per player
        best_by_player: dict[str, tuple[float, int]] = {}
        for pid, b, s in zip(self._proto_pids, self._proto_bins, sims):
            s_f = float(s)
            prev = best_by_player.get(pid)
            if prev is None or s_f > prev[0]:
                best_by_player[pid] = (s_f, int(b))
        ranked = sorted(best_by_player.items(), key=lambda kv: kv[1][0], reverse=True)[:top_k]
        return [
            {
                "player_id": pid,
                "cosine": score,
                "matched_bin": BIN_NAMES.get(b, str(b)),
                "verdict": self._verdict(score),
            }
            for pid, (score, b) in ranked
        ]

    def backup_to(self, dest_path: str | Path) -> None:
        """Safe online SQLite backup (e.g., to sync local DB -> Google Drive)."""
        dest = Path(dest_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dst_conn = sqlite3.connect(str(dest))
        try:
            self.conn.backup(dst_conn)
        finally:
            dst_conn.close()

    def stats(self) -> dict:
        n_runs = self.conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0]
        n_players = self.conn.execute("SELECT COUNT(DISTINCT player_id) FROM prototypes").fetchone()[0]
        n_protos = self.conn.execute("SELECT COUNT(*) FROM prototypes").fetchone()[0]
        n_skipped = self.conn.execute("SELECT COUNT(*) FROM skipped").fetchone()[0]
        size_mb = self.db_path.stat().st_size / (1024 * 1024) if self.db_path.exists() else 0.0
        return {
            "n_runs": n_runs,
            "n_players": n_players,
            "n_prototypes": n_protos,
            "n_skipped": n_skipped,
            "size_mb": round(size_mb, 2),
            "model_id": self.get_meta("model_id"),
        }

    def close(self) -> None:
        self.conn.close()
