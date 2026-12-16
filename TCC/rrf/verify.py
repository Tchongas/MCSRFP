import hashlib
from collections import Counter
from pathlib import Path
from typing import Any
from uuid import UUID

from . import __version__
from .chunks import iter_chunks
from .container import open_replay
from .errors import ReplayError
from .records import decode_chunk


def inspect_replay(path: Path, include_chunks: bool = False, lenient: bool = False) -> dict[str, Any]:
    with open_replay(path) as container:
        chunks = []
        counts: Counter[str] = Counter()
        chunk_counts: Counter[str] = Counter()
        players: dict[str, dict[str, Any]] = {
            str(UUID(player["uuid"])): {"record_count": 0, "record_counts": Counter(),
                                      "first_tick": None, "last_tick": None,
                                      "min_tick": None, "max_tick": None,
                                      "tick_regressions": 0, "max_tick_regression": 0}
            for player in container.meta["players"]
        }
        fingerprints = {player: hashlib.sha256() for player in players}
        truncated = []
        chunk_count = 0
        for chunk in iter_chunks(container):
            chunk_count += 1
            player = str(chunk.player_uuid)
            chunk_counts[player] += 1
            fingerprints[player].update(chunk.data[17:])
            summary = {"index": chunk.index, "player_uuid": player,
                       "marker": f"0x{chunk.marker:02x}",
                       "compressed_bytes": chunk.compressed_bytes,
                       "decompressed_bytes": len(chunk.data),
                       "record_bytes": len(chunk.data) - 17, "record_count": 0}
            stats = players[player]
            try:
                for record in decode_chunk(chunk, path):
                    tick = record["tick"]
                    name = record["type_name"]
                    summary["record_count"] += 1
                    counts[name] += 1
                    stats["record_count"] += 1
                    stats["record_counts"][name] += 1
                    if stats["first_tick"] is None:
                        stats["first_tick"] = stats["min_tick"] = stats["max_tick"] = tick
                    elif tick < stats["last_tick"]:
                        stats["tick_regressions"] += 1
                        stats["max_tick_regression"] = max(stats["max_tick_regression"], stats["last_tick"] - tick)
                    stats["last_tick"] = tick
                    stats["min_tick"] = min(stats["min_tick"], tick)
                    stats["max_tick"] = max(stats["max_tick"], tick)
            except ReplayError as exc:
                if not lenient:
                    raise
                truncated.append(exc.details)
            if include_chunks:
                chunks.append(summary)
        incomplete_players = {error["player_uuid"] for error in truncated}
        for player, stats in players.items():
            stats["record_sha256"] = (fingerprints[player].hexdigest()
                                       if stats["record_count"] and player not in incomplete_players else None)
        warnings = [{"code": "tick_regression", "player_uuid": player,
                     "count": stats["tick_regressions"], "max_ticks": stats["max_tick_regression"],
                     "message": "Absolute ticks move backwards; preserve recording order for delta decoding"}
                    for player, stats in players.items() if stats["tick_regressions"]]
        result = {"file": str(path), "decoder_version": __version__, "meta": container.meta,
                  "players": container.meta["players"], "chunk_count": chunk_count,
                  "chunks_per_player": dict(chunk_counts), "record_count": sum(counts.values()),
                  "record_counts": dict(sorted(counts.items())), "per_player": players,
                  "truncated_chunks": truncated, "warnings": warnings,
                  "status": "partial" if truncated else "verified"}
        if include_chunks:
            result["chunks"] = chunks
        return result
