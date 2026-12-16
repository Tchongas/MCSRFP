import json
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, Iterator
from uuid import UUID
from zipfile import BadZipFile, ZipFile

from .errors import ReplayError


@dataclass(frozen=True)
class Limits:
    json_bytes: int = 16 * 1024 * 1024
    replay_bytes: int = 2 * 1024 * 1024 * 1024
    compressed_chunk_bytes: int = 64 * 1024 * 1024
    chunk_bytes: int = 64 * 1024 * 1024
    total_chunk_bytes: int = 8 * 1024 * 1024 * 1024
    chunks: int = 100_000


@dataclass
class ReplayContainer:
    path: Path
    meta_bytes: bytes
    timelines_bytes: bytes
    meta: dict[str, Any]
    timelines: list[Any]
    players: set[UUID]
    replay: BinaryIO
    limits: Limits


def read_json(archive: ZipFile, name: str, limit: int) -> tuple[bytes, Any]:
    if archive.getinfo(name).file_size > limit:
        raise ReplayError("size_limit", f"{name} exceeds size limit")
    with archive.open(name) as member:
        raw = member.read(limit + 1)
    if len(raw) > limit:
        raise ReplayError("size_limit", f"{name} exceeds size limit")
    return raw, json.loads(raw)


@contextmanager
def open_replay(path: Path, limits: Limits = Limits()) -> Iterator[ReplayContainer]:
    try:
        with ZipFile(path) as archive:
            names = archive.namelist()
            for name in ("meta.json", "timelines.json", "replay.rpd"):
                if names.count(name) != 1:
                    raise ReplayError("container_members", f"Expected exactly one {name}")
                if archive.getinfo(name).flag_bits & 1:
                    raise ReplayError("encrypted", "Encrypted ZIP members are unsupported")
            meta_bytes, meta = read_json(archive, "meta.json", limits.json_bytes)
            if not isinstance(meta, dict):
                raise ReplayError("metadata", "meta.json must be an object")
            version = meta.get("version")
            if not isinstance(version, int) or isinstance(version, bool):
                raise ReplayError("metadata", "version must be an integer")
            if version < 40 or meta.get("symmetricKey") is not None:
                raise ReplayError("encrypted", "Version < 40 or symmetricKey set: encrypted replays are unsupported")
            timelines_bytes, timelines = read_json(archive, "timelines.json", limits.json_bytes)
            if not isinstance(timelines, list):
                raise ReplayError("metadata", "timelines.json must be an array")
            players = {UUID(player["uuid"]) for player in meta["players"]}
            if archive.getinfo("replay.rpd").file_size > limits.replay_bytes:
                raise ReplayError("size_limit", "replay.rpd exceeds size limit")
            with archive.open("replay.rpd") as replay:
                yield ReplayContainer(path, meta_bytes, timelines_bytes, meta, timelines, players, replay, limits)
    except ReplayError as exc:
        exc.details.setdefault("file", str(path))
        raise
    except (BadZipFile, OSError, ValueError, KeyError, TypeError, RuntimeError, EOFError) as exc:
        raise ReplayError("container", str(exc), file=str(path)) from exc
