import hashlib
import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable
from uuid import UUID

from . import __version__
from .errors import ReplayError
from .verify import inspect_replay


SCHEMA = """
BEGIN IMMEDIATE;
CREATE TABLE IF NOT EXISTS replays (
    sha256 TEXT PRIMARY KEY, decoder_version TEXT NOT NULL, match_id TEXT,
    match_type INTEGER, seed_key TEXT NOT NULL, meta_json TEXT NOT NULL,
    chunk_count INTEGER NOT NULL, record_count INTEGER NOT NULL, warnings_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS sources (
    path TEXT PRIMARY KEY, sha256 TEXT, status TEXT NOT NULL,
    error_json TEXT, checked_at TEXT NOT NULL,
    size INTEGER, mtime_ns INTEGER
);
CREATE INDEX IF NOT EXISTS sources_sha ON sources(sha256, status);
CREATE TABLE IF NOT EXISTS runs (
    sha256 TEXT NOT NULL REFERENCES replays(sha256), uuid TEXT NOT NULL,
    nickname TEXT NOT NULL, record_sha256 TEXT, record_count INTEGER NOT NULL,
    first_tick INTEGER, last_tick INTEGER, max_tick INTEGER,
    PRIMARY KEY (sha256, uuid)
);
CREATE INDEX IF NOT EXISTS runs_player ON runs(uuid);
PRAGMA user_version = 1;
COMMIT;
"""
ACTIVE = """WITH active AS (
    SELECT r.* FROM replays r WHERE r.decoder_version = ? AND EXISTS
    (SELECT 1 FROM sources s WHERE s.sha256 = r.sha256 AND s.status = 'verified')
) """


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(part)
    return digest.hexdigest()


class Dataset:
    def __init__(self, path: Path) -> None:
        self.path = path.expanduser().resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(self.path, timeout=30)
        self.connection.row_factory = sqlite3.Row
        self.connection.execute("PRAGMA foreign_keys = ON")
        version = self.connection.execute("PRAGMA user_version").fetchone()[0]
        tables = {row[0] for row in self.connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        if version not in (0, 1) or (version == 0 and tables) or (version == 1 and not {"replays", "runs", "sources"} <= tables):
            self.connection.close()
            raise ReplayError("index_version", "Not a supported TCC collection database", file=str(self.path))
        if version == 0:
            self.connection.executescript(SCHEMA)
        columns = {row[1] for row in self.connection.execute("PRAGMA table_info(sources)")}
        if "size" not in columns:
            self.connection.execute("ALTER TABLE sources ADD COLUMN size INTEGER")
        if "mtime_ns" not in columns:
            self.connection.execute("ALTER TABLE sources ADD COLUMN mtime_ns INTEGER")
        rows = self.connection.execute(
            "SELECT path FROM sources WHERE status = 'verified' AND (size IS NULL OR mtime_ns IS NULL)").fetchall()
        for row in rows:
            try:
                st = Path(row["path"]).stat()
            except OSError:
                continue
            self.connection.execute(
                "UPDATE sources SET size = ?, mtime_ns = ? WHERE path = ?",
                (st.st_size, st.st_mtime_ns, row["path"]))
        self.connection.commit()

    def __enter__(self) -> "Dataset":
        return self

    def __exit__(self, *args: Any) -> None:
        self.connection.close()

    def _source(self, path: Path, sha256: str | None, status: str, error: dict[str, Any] | None = None,
                stat: os.stat_result | None = None) -> None:
        size = stat.st_size if stat else None
        mtime_ns = stat.st_mtime_ns if stat else None
        self.connection.execute(
            """INSERT INTO sources (path, sha256, status, error_json, checked_at, size, mtime_ns)
            VALUES (?, ?, ?, ?, ?, ?, ?) ON CONFLICT(path) DO UPDATE SET
            sha256=excluded.sha256, status=excluded.status, error_json=excluded.error_json,
            checked_at=excluded.checked_at, size=excluded.size, mtime_ns=excluded.mtime_ns""",
            (str(path), sha256, status, json.dumps(error) if error else None,
             datetime.now(timezone.utc).isoformat(), size, mtime_ns))

    def ingest(self, paths: list[Path], force: bool = False,
               progress: Callable[[Path, str], None] | None = None) -> dict[str, Any]:
        result: dict[str, Any] = {"discovered": 0, "indexed": 0, "cached": 0, "failed": 0,
                                  "missing": 0, "errors": []}
        files: set[Path] = set()
        directories = []
        for supplied in paths:
            path = supplied.expanduser().resolve()
            if path.is_dir():
                directories.append(path)
                def on_error(error: OSError) -> None:
                    result["errors"].append({"code": "discovery", "file": str(error.filename), "message": str(error)})
                    result["failed"] += 1
                for root, dirs, names in os.walk(path, followlinks=False, onerror=on_error):
                    dirs[:] = [name for name in dirs if name not in {".git", ".venv", "__pycache__"}]
                    files.update((Path(root) / name).resolve() for name in names if name.lower().endswith(".rrf"))
            elif path.is_file() and path.suffix.lower() == ".rrf":
                files.add(path)
            else:
                error = {"code": "input_path", "file": str(path), "message": "Expected an existing .rrf file or directory"}
                result["failed"] += 1
                result["errors"].append(error)
                if path.suffix.lower() == ".rrf":
                    with self.connection:
                        self._source(path, None, "missing" if not path.exists() else "failed", error)
        result["discovered"] = len(files)
        for path in sorted(files):
            digest = None
            st = None
            try:
                st = path.stat()
                prior = self.connection.execute(
                    "SELECT sha256, status, size, mtime_ns FROM sources WHERE path = ?",
                    (str(path),)).fetchone()
                if (prior and prior["status"] == "verified" and not force
                        and prior["size"] == st.st_size and prior["mtime_ns"] == st.st_mtime_ns):
                    cached = self.connection.execute(
                        "SELECT decoder_version FROM replays WHERE sha256 = ?",
                        (prior["sha256"],)).fetchone()
                    if cached and cached[0] == __version__:
                        status = "cached"
                        result[status] += 1
                        if progress:
                            progress(path, status)
                        continue
                digest = sha256_file(path)
                cached = self.connection.execute("SELECT decoder_version FROM replays WHERE sha256 = ?", (digest,)).fetchone()
                if cached and cached[0] == __version__ and not force:
                    status = "cached"
                    with self.connection:
                        self._source(path, digest, "verified", stat=st)
                else:
                    replay = inspect_replay(path)
                    if sha256_file(path) != digest:
                        raise ReplayError("source_changed", "Source changed during ingestion; retry after download completes", file=str(path))
                    meta = replay["meta"]
                    if meta.get("matchType") is not None and type(meta["matchType"]) is not int:
                        raise ReplayError("metadata", "matchType must be an integer", file=str(path))
                    seeds = json.dumps([str(meta[key]) if meta.get(key) is not None else None
                                        for key in ("overworldSeed", "netherSeed", "theEndSeed")], separators=(",", ":"))
                    with self.connection:
                        self.connection.execute(
                            """INSERT INTO replays VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                            ON CONFLICT(sha256) DO UPDATE SET decoder_version=excluded.decoder_version,
                            match_id=excluded.match_id, match_type=excluded.match_type, seed_key=excluded.seed_key,
                            meta_json=excluded.meta_json, chunk_count=excluded.chunk_count,
                            record_count=excluded.record_count, warnings_json=excluded.warnings_json""",
                            (digest, __version__, str(meta.get("matchId", "")), meta.get("matchType"), seeds,
                             json.dumps(meta), replay["chunk_count"], replay["record_count"], json.dumps(replay["warnings"])))
                        for player in meta["players"]:
                            uuid = str(UUID(player["uuid"]))
                            stats = replay["per_player"][uuid]
                            self.connection.execute(
                                """INSERT INTO runs VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                                ON CONFLICT(sha256, uuid) DO UPDATE SET nickname=excluded.nickname,
                                record_sha256=excluded.record_sha256, record_count=excluded.record_count,
                                first_tick=excluded.first_tick, last_tick=excluded.last_tick, max_tick=excluded.max_tick""",
                                (digest, uuid, str(player.get("nickname", uuid)), stats["record_sha256"],
                                 stats["record_count"], stats["first_tick"], stats["last_tick"], stats["max_tick"]))
                        self._source(path, digest, "verified", stat=st)
                    status = "indexed"
                result[status] += 1
            except (ReplayError, OSError) as exc:
                error = exc.details if isinstance(exc, ReplayError) else {"code": "io", "file": str(path), "message": str(exc)}
                with self.connection:
                    self._source(path, digest, "failed", error, stat=st)
                result["failed"] += 1
                result["errors"].append(error)
                status = "failed"
            if progress:
                progress(path, status)
        for row in self.connection.execute("SELECT path FROM sources WHERE status != 'missing'").fetchall():
            path = Path(row[0])
            if any(path.is_relative_to(root) for root in directories) and not path.exists():
                with self.connection:
                    self._source(path, None, "missing", {"code": "missing", "message": "Source no longer exists", "file": str(path)})
                result["missing"] += 1
        return result

    def players(self, search: str = "", target: int = 20, sort: str = "needed") -> list[dict[str, Any]]:
        if target < 0:
            raise ValueError("Target must be non-negative")
        rows = self.connection.execute(ACTIVE + """
            SELECT u.*,
            (SELECT COUNT(*) FROM sources s WHERE s.sha256=u.sha256 AND s.status='verified') AS files
            FROM runs u JOIN active a ON a.sha256=u.sha256
            ORDER BY u.uuid, a.match_id, u.sha256""", (__version__,)).fetchall()
        players: dict[str, dict[str, Any]] = {}
        for row in rows:
            uuid = row["uuid"]
            player = players.setdefault(uuid, {"uuid": uuid, "nickname": row["nickname"], "nicknames": [],
                                                "replays": 0, "records": 0, "target": target, "needed": 0})
            if row["nickname"] not in player["nicknames"]:
                player["nicknames"].append(row["nickname"])
            player["replays"] += row["files"]
            player["records"] += row["record_count"] * row["files"]
        for player in players.values():
            player["needed"] = max(0, target - player["replays"])
        query = search.casefold().strip()
        result = [player for player in players.values() if not query or query in player["uuid"].casefold()
                  or any(query in name.casefold() for name in player["nicknames"])]
        keys = {"needed": lambda p: (-p["needed"], p["replays"], p["nickname"].casefold(), p["uuid"]),
                "replays": lambda p: (-p["replays"], p["nickname"].casefold(), p["uuid"]),
                "name": lambda p: (p["nickname"].casefold(), p["uuid"])}
        if sort not in keys:
            raise ValueError(f"Unknown sort: {sort}")
        return sorted(result, key=keys[sort])

    def player(self, query: str, target: int = 20) -> dict[str, Any]:
        players = self.players(target=target)
        try:
            uuid = str(UUID(query))
        except ValueError:
            uuid = None
        exact = [player for player in players if player["uuid"] == uuid or any(query.casefold() == name.casefold() for name in player["nicknames"])]
        matches = exact or self.players(search=query, target=target)
        if not matches:
            raise ReplayError("player_not_found", f"No player matches {query!r}; use TCC list players")
        if len(matches) > 1:
            raise ReplayError("ambiguous_player", "Multiple players match; use a full UUID",
                              candidates=[{"uuid": player["uuid"], "nicknames": player["nicknames"]} for player in matches])
        return matches[0]

    def replays(self, player: str | None = None) -> list[dict[str, Any]]:
        uuid = self.player(player)["uuid"] if player else None
        rows = self.connection.execute(ACTIVE + """SELECT a.* FROM active a
            WHERE (? IS NULL OR EXISTS (SELECT 1 FROM runs u WHERE u.sha256=a.sha256 AND u.uuid=?))
            ORDER BY a.match_id, a.sha256""", (__version__, uuid, uuid)).fetchall()
        results = []
        for row in rows:
            sources = self.connection.execute("SELECT path FROM sources WHERE sha256=? AND status='verified' ORDER BY path", (row["sha256"],)).fetchall()
            runs = self.connection.execute("SELECT * FROM runs WHERE sha256=? ORDER BY uuid", (row["sha256"],)).fetchall()
            results.append({"sha256": row["sha256"], "match_id": row["match_id"], "match_type": row["match_type"],
                            "seeds": json.loads(row["seed_key"]), "players": [dict(run) for run in runs],
                            "paths": [source[0] for source in sources], "chunk_count": row["chunk_count"],
                            "record_count": row["record_count"], "decoder_version": row["decoder_version"],
                            "meta": json.loads(row["meta_json"]), "warnings": json.loads(row["warnings_json"])})
        return results

    def failures(self) -> list[dict[str, Any]]:
        return [{**dict(row), "error": json.loads(row["error_json"]) if row["error_json"] else None}
                for row in self.connection.execute("SELECT * FROM sources WHERE status != 'verified' ORDER BY path")]

    def stats(self, target: int = 20) -> dict[str, Any]:
        players = self.players(target=target)
        totals = self.connection.execute("""SELECT COUNT(*) AS files, COALESCE(SUM(r.record_count),0) AS records
            FROM sources s JOIN replays r ON r.sha256=s.sha256
            WHERE s.status='verified' AND r.decoder_version=?""", (__version__,)).fetchone()
        stale = self.connection.execute("""SELECT COUNT(*) FROM sources s JOIN replays r ON r.sha256=s.sha256
            WHERE s.status='verified' AND r.decoder_version!=?""", (__version__,)).fetchone()[0]
        player_runs = sum(player["replays"] for player in players)
        return {"database": str(self.path), "files": totals["files"], "replays": totals["files"],
                "player_runs": player_runs,
                "players": len(players), "records": totals["records"],
                "players_below_target": sum(player["needed"] > 0 for player in players), "target": target,
                "failed_or_missing": len(self.failures()), "stale_files": stale}

    def check(self) -> dict[str, Any]:
        replays = self.replays()
        copies = [{"sha256": replay["sha256"], "paths": replay["paths"]}
                  for replay in replays if len(replay["paths"]) > 1]
        recordings: dict[tuple[str, str], list[dict[str, Any]]] = {}
        aliases: dict[str, set[str]] = {}
        for replay in replays:
            for player in replay["players"]:
                if player["record_sha256"]:
                    key = (player["uuid"], player["record_sha256"])
                    recordings.setdefault(key, []).append({"sha256": replay["sha256"],
                        "match_id": replay["match_id"], "paths": replay["paths"]})
                    aliases.setdefault(player["uuid"], set()).add(player["nickname"])
        repeated = [{"player_uuid": uuid, "nicknames": sorted(aliases[uuid]), "record_sha256": fingerprint,
                     "replays": matches} for (uuid, fingerprint), matches in sorted(recordings.items()) if len(matches) > 1]
        issues = self.failures()
        stale = self.stats()["stale_files"]
        files = sum(len(replay["paths"]) for replay in replays)
        status = "issues" if copies or repeated or issues or stale else "clean" if files else "empty"
        return {"status": status, "checked_files": files, "duplicate_files": copies,
                "repeated_recordings": repeated, "source_issues": issues, "stale_files": stale}

    def fix(self, dry_run: bool = False) -> dict[str, Any]:
        """Delete exact duplicate files: for each SHA-256 keep the first indexed path,
        remove the other copies from disk and drop their source rows."""
        groups = [(replay["sha256"], replay["paths"]) for replay in self.replays() if len(replay["paths"]) > 1]
        removed: list[str] = []
        errors: list[dict[str, Any]] = []
        kept: list[dict[str, Any]] = []
        for sha256, paths in sorted(groups):
            keep, extras = paths[0], paths[1:]
            kept.append({"sha256": sha256, "kept": keep, "duplicates": extras})
            for extra in extras:
                if dry_run:
                    removed.append(extra)
                    continue
                try:
                    Path(extra).unlink()
                    with self.connection:
                        self.connection.execute("DELETE FROM sources WHERE path = ?", (extra,))
                    removed.append(extra)
                except FileNotFoundError:
                    with self.connection:
                        self.connection.execute("DELETE FROM sources WHERE path = ?", (extra,))
                    removed.append(extra)
                except OSError as exc:
                    errors.append({"code": "io", "file": extra, "message": str(exc)})
        return {"status": "issues" if errors else "clean", "dry_run": dry_run,
                "duplicate_groups": len(kept), "removed_files": len(removed),
                "kept": kept, "removed": removed, "errors": errors}
