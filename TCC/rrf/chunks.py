from dataclasses import dataclass
from typing import Iterator
from uuid import UUID

import zstandard as zstd

from .container import ReplayContainer
from .errors import ReplayError


@dataclass(frozen=True)
class Chunk:
    index: int
    player_uuid: UUID
    marker: int
    compressed_bytes: int
    data: bytes


def iter_chunks(container: ReplayContainer) -> Iterator[Chunk]:
    stream = container.replay
    limits = container.limits
    offset = total = index = 0
    while True:
        prefix = stream.read(4)
        if not prefix:
            return
        context = {"file": str(container.path), "chunk_index": index, "rpd_offset": offset}
        if len(prefix) != 4:
            raise ReplayError("truncated_prefix", "Incomplete chunk length", **context)
        size = int.from_bytes(prefix, "big")
        offset += 4
        if index >= limits.chunks or size > limits.compressed_chunk_bytes or offset + size > limits.replay_bytes:
            raise ReplayError("size_limit", "Chunk count or compressed size limit exceeded", **context)
        decoder = zstd.ZstdDecompressor(max_window_size=max(1024, limits.chunk_bytes // 1024)).decompressobj()
        data = bytearray()
        remaining = size
        try:
            while remaining:
                compressed = stream.read(min(remaining, 64))
                if not compressed:
                    raise ReplayError("truncated_frame", "Incomplete compressed chunk", **context)
                remaining -= len(compressed)
                data.extend(decoder.decompress(compressed))
                if len(data) > limits.chunk_bytes or total + len(data) > limits.total_chunk_bytes:
                    raise ReplayError("size_limit", "Decompressed chunk size limit exceeded", **context)
                if decoder.eof and (decoder.unused_data or remaining):
                    raise ReplayError("frame_trailing_bytes", "Chunk must contain exactly one zstd frame", **context)
        except zstd.ZstdError as exc:
            raise ReplayError("zstd", str(exc), **context) from exc
        if not decoder.eof:
            raise ReplayError("truncated_frame", "Zstd frame did not reach end of frame", **context)
        if len(data) < 17:
            raise ReplayError("chunk_header", "Chunk needs a 16-byte UUID and marker", **context)
        player = UUID(bytes=bytes(data[:16]))
        context.update(player_uuid=str(player), byte_offset=16)
        if player not in container.players:
            raise ReplayError("player_uuid", "Chunk UUID is absent from meta.players", **context)
        if data[16] != 0x83:
            raise ReplayError("marker", f"Expected 0x83, got 0x{data[16]:02x}", **context)
        total += len(data)
        yield Chunk(index, player, data[16], size, bytes(data))
        index += 1
        offset += size
