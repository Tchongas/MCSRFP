import json
from pathlib import Path
from uuid import UUID
from zipfile import ZIP_DEFLATED, ZipFile

import zstandard as zstd

from .errors import ReplayError

DEFAULT_UUIDS = (
    UUID("02567fe5-ead4-42d3-b668-b2ce2fc8a39d"),
    UUID("34e311e9-c865-4630-b4ca-443191f15888"),
)


def _uuid_key(raw: str) -> str:
    return str(UUID(raw)).replace("-", "")


def _rewrite_rpd(src: bytes, mapping: dict[UUID, UUID]) -> bytes:
    compressor = zstd.ZstdCompressor()
    decompressor = zstd.ZstdDecompressor()
    out = bytearray()
    offset = 0
    while offset < len(src):
        if offset + 4 > len(src):
            raise ReplayError("truncated_prefix", "Incomplete chunk length")
        size = int.from_bytes(src[offset:offset + 4], "big")
        offset += 4
        frame = src[offset:offset + size]
        if len(frame) != size:
            raise ReplayError("truncated_frame", "Incomplete compressed chunk")
        offset += size
        data = bytearray(decompressor.decompress(frame))
        if len(data) < 17:
            raise ReplayError("chunk_header", "Chunk needs a 16-byte UUID and marker")
        player = UUID(bytes=bytes(data[:16]))
        if player in mapping:
            data[:16] = mapping[player].bytes
        compressed = compressor.compress(bytes(data))
        out += len(compressed).to_bytes(4, "big") + compressed
    return bytes(out)


def anonymize_replay(src: Path, dst: Path, uuids: tuple[UUID, ...] = DEFAULT_UUIDS) -> dict[str, str]:
    """Rewrite src .rrf into dst with players renamed playerN and fresh uuids.

    Players are assigned uuids/names in meta.json players[] order.
    """
    with ZipFile(src) as archive:
        meta = json.loads(archive.read("meta.json"))
        timelines = json.loads(archive.read("timelines.json"))
        rpd = archive.read("replay.rpd")

    players = meta.get("players", [])
    if len(players) > len(uuids):
        raise ReplayError("metadata", f"{len(players)} players but only {len(uuids)} replacement uuids")

    mapping: dict[UUID, UUID] = {}
    names: dict[str, str] = {}
    for index, player in enumerate(players):
        old = UUID(player["uuid"])
        new = uuids[index]
        mapping[old] = new
        names[str(old)] = player.get("nickname", "")
        player["uuid"] = new.hex
        player["nickname"] = f"player{index + 1}"

    result_uuid = meta.get("result", {}).get("uuid")
    if result_uuid is not None:
        mapped = mapping.get(UUID(result_uuid))
        if mapped is not None:
            meta["result"]["uuid"] = mapped.hex

    uuid_map = {old.hex: new.hex for old, new in mapping.items()}
    for event in timelines:
        if isinstance(event, dict) and event.get("uuid") in uuid_map:
            event["uuid"] = uuid_map[event["uuid"]]

    new_rpd = _rewrite_rpd(rpd, mapping)

    dst.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(dst, "w", ZIP_DEFLATED) as archive:
        archive.writestr("replay.rpd", new_rpd)
        archive.writestr("meta.json", json.dumps(meta, separators=(",", ":")))
        archive.writestr("timelines.json", json.dumps(timelines, separators=(",", ":")))

    return {f"{old} ({names[str(old)]})": f"{new} (player{i + 1})"
            for i, (old, new) in enumerate(mapping.items())}
