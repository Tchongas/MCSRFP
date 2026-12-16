import json
from dataclasses import replace
from pathlib import Path
from uuid import UUID
from zipfile import ZIP_DEFLATED, ZipFile

import pytest
import zstandard as zstd

from rrf.chunks import iter_chunks
from rrf.cli import info, main
from rrf.container import Limits, open_replay
from rrf.errors import ReplayError


PLAYER = UUID("fba98cac-dc6a-495e-ba27-1ee046dcbba9")


def frame(data: bytes, content_size: bool = True) -> bytes:
    compressed = zstd.ZstdCompressor(write_content_size=content_size).compress(data)
    return len(compressed).to_bytes(4, "big") + compressed


def replay(tmp_path: Path, data: bytes, **metadata: object) -> Path:
    path = tmp_path / "sample.rrf"
    meta = {"version": 40, "symmetricKey": None, "players": [{"uuid": PLAYER.hex}], **metadata}
    with ZipFile(path, "w", ZIP_DEFLATED) as archive:
        archive.writestr("meta.json", json.dumps(meta))
        archive.writestr("timelines.json", "[]")
        archive.writestr("replay.rpd", data)
    return path


@pytest.mark.parametrize("content_size", [True, False])
def test_round_trip(tmp_path: Path, content_size: bool) -> None:
    data = PLAYER.bytes + b"\x83" + b"\x00\xff\x00\x00\x00\x01\x07"
    path = replay(tmp_path, frame(data, content_size) + frame(PLAYER.bytes + b"\x83"))
    with open_replay(path) as container:
        chunks = list(iter_chunks(container))
    assert [chunk.data for chunk in chunks] == [data, PLAYER.bytes + b"\x83"]
    assert info(path)["chunk_count"] == 2
    assert info(path)["record_count"] == 1


@pytest.mark.parametrize(("data", "code"), [
    (b"\x00", "truncated_prefix"),
    ((10).to_bytes(4, "big") + b"ab", "zstd"),
    (frame(b""), "chunk_header"),
    (frame(PLAYER.bytes + b"\x82"), "marker"),
    (frame(UUID(int=0).bytes + b"\x83"), "player_uuid"),
    (b"\x00\x00\x00\x00", "truncated_frame"),
])
def test_bad_chunks(tmp_path: Path, data: bytes, code: str) -> None:
    with pytest.raises(ReplayError) as error:
        info(replay(tmp_path, data))
    assert error.value.details["code"] == code
    assert error.value.details["chunk_index"] == 0
    assert "file" in error.value.details


def test_incomplete_zstd(tmp_path: Path) -> None:
    compressed = zstd.ZstdCompressor().compress(PLAYER.bytes + b"\x83")[:-1]
    data = len(compressed).to_bytes(4, "big") + compressed
    with pytest.raises(ReplayError, match="end of frame"):
        info(replay(tmp_path, data))


def test_trailing_frame(tmp_path: Path) -> None:
    compressed = zstd.ZstdCompressor().compress(PLAYER.bytes + b"\x83") + b"extra"
    with pytest.raises(ReplayError) as error:
        info(replay(tmp_path, len(compressed).to_bytes(4, "big") + compressed))
    assert error.value.details["code"] == "frame_trailing_bytes"


@pytest.mark.parametrize("metadata", [{"version": 39}, {"symmetricKey": "set"}])
def test_encrypted(tmp_path: Path, metadata: dict[str, object]) -> None:
    with pytest.raises(ReplayError) as error:
        info(replay(tmp_path, b"", **metadata))
    assert error.value.details["code"] == "encrypted"


@pytest.mark.parametrize("field", ["json_bytes", "replay_bytes", "compressed_chunk_bytes", "chunk_bytes", "total_chunk_bytes", "chunks"])
def test_limits(tmp_path: Path, field: str) -> None:
    path = replay(tmp_path, frame(PLAYER.bytes + b"\x83" + b"a" * 10000))
    limits = replace(Limits(), **{field: 1024 if field == "chunk_bytes" else 0})
    with pytest.raises(ReplayError) as error:
        with open_replay(path, limits) as container:
            list(iter_chunks(container))
    assert error.value.details["code"] == "size_limit"


def test_empty_replay(tmp_path: Path) -> None:
    assert info(replay(tmp_path, b""))["chunk_count"] == 0


def test_cli_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr("sys.argv", ["rrf", "info", str(tmp_path / "missing.rrf")])
    assert main() == 1
    assert json.loads(capsys.readouterr().err)["code"] == "container"
