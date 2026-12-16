import json
import struct
from pathlib import Path
from typing import Any
from uuid import UUID
from zipfile import ZipFile

import pytest
import zstandard as zstd

from rrf.chunks import Chunk
from rrf.cli import main
from rrf.errors import ReplayError
from rrf.reader import ByteReader, ReadError
from rrf.records import PLAYER_KEY, RECORD_TYPES, decode_chunk
from rrf.verify import inspect_replay


PLAYER = UUID("fba98cac-dc6a-495e-ba27-1ee046dcbba9")
FIXTURES = {
    0: "B", 1: "Bfffhh", 2: "Bfffhh", 3: "Bhh", 4: "Bfff", 5: "B", 6: "i",
    7: "B", 8: "BB", 9: "B", 10: "bbbb", 11: "B", 12: "BBH", 13: "B",
    14: "hhhhh", 15: "hhh", 17: "B", 18: "B", 19: "B", 20: "",
    25: "BqiB", 26: "Bq", 27: "Bq", 28: "Bqb", 29: "BqB", 30: "bbbHB",
    31: "bbb", 32: "bbb", 33: "bbbb", 40: "Bfffhhiii", 41: "Bfffhhi",
    42: "Bhhi", 43: "Bfffi", 44: "Bhhhhhi", 45: "Bhhhi", 46: "Bii", 47: "BiB",
    48: "bbbbbi", 49: "bbbi", 50: "BiBBhh", 51: "Bii", 61: "BfffiHBB",
    62: "BiiB", 63: "BfffhhidddiB", 80: "fffhh", 81: "hhhhh", 82: "B",
    83: "B", 84: "B", 85: "B", 86: "hB", 89: "Bh", 100: "Bffff", 102: "q",
}


def encoded_record(type_id: int, payload: bytes = b"", tick: int = 100, delta: int = 255) -> bytes:
    return bytes([type_id, delta]) + (struct.pack(">i", tick) if delta == 255 else b"") + payload


def chunk(body: bytes) -> Chunk:
    return Chunk(3, PLAYER, 0x83, 0, PLAYER.bytes + b"\x83" + body)


def decode(body: bytes) -> list[dict[str, Any]]:
    return list(decode_chunk(chunk(body), Path("synthetic.rrf")))


def fixture_payload(fmt: str) -> bytes:
    values = {"B": 1, "b": -2, "H": 65530, "h": -1234, "i": -123456,
              "q": -123456789012345678, "f": -1.25, "d": 3.125}
    return struct.pack(">" + fmt, *(values[code] for code in fmt))


VARIABLE_PAYLOADS = {
    16: b"\x01\x09\x07" + struct.pack(">qqq", -1, -2, -3),
    21: b"\x02\x03\x01\x80\x80\x00\x03abc\x40\x20\x81\xff\x30\x10",
    64: struct.pack(">BHBBBBHH", 7, 65530, 5, 6, 9, 0xC2, 65500, 4),
    87: b"\x02" + struct.pack(">qq", -1, 1234),
    88: struct.pack(">BfBfffB", 0, -1.5, 2, -3.0, 4.0, 5.5, 6),
    90: struct.pack(">Bfff", 1, -2.0, 3.0, 4.0),
    91: b"\x07\x02\x01\xff" + struct.pack(">q", -55),
    101: bytes(range(27)),
    103: struct.pack(">BiBHBHB", 2, -123, 2, 65530, 7, 9, 10),
}
PAYLOADS = {**{key: fixture_payload(fmt) for key, fmt in FIXTURES.items()}, **VARIABLE_PAYLOADS}


@pytest.mark.parametrize("type_id", sorted(PAYLOADS))
def test_all_layouts_round_trip(type_id: int) -> None:
    encoded = encoded_record(type_id, PAYLOADS[type_id])
    records = decode(encoded + encoded_record(20, delta=0))
    assert len(records) == 2
    assert records[0]["type_id"] == type_id
    assert records[0]["tick"] == 100
    assert records[0]["ms"] == 5000
    if type_id in FIXTURES:
        assert tuple(records[0]["payload"].values()) == struct.unpack(">" + FIXTURES[type_id], PAYLOADS[type_id])
    assert records[1]["byte_offset"] == 17 + len(encoded)
    assert bytes.fromhex(records[0]["raw_hex"]) == encoded
    assert b"".join(bytes.fromhex(record["raw_hex"]) for record in records) == encoded + b"\x14\x00"


def test_documented_type_coverage() -> None:
    assert set(PAYLOADS) == set(RECORD_TYPES)


@pytest.mark.parametrize("type_id", sorted(set(range(256)) - set(PAYLOADS)))
def test_all_undocumented_types_fail(type_id: int) -> None:
    with pytest.raises(ReplayError) as error:
        decode(encoded_record(type_id))
    assert error.value.details["code"] == "unknown_record_type"


def test_float_bit_patterns_preserved() -> None:
    payload = b"\x00" + bytes.fromhex("800000007fc000017f800000")
    record = decode(encoded_record(4, payload))[0]
    assert bytes.fromhex(record["raw_hex"])[6:] == payload


def test_exact_chunk_consumption_rejects_trailing_byte() -> None:
    with pytest.raises(ReplayError) as error:
        decode(encoded_record(20) + b"\x14")
    assert error.value.details["byte_offset"] == 24


@pytest.mark.parametrize("type_id", sorted(PAYLOADS))
def test_every_payload_truncation(type_id: int) -> None:
    payload = PAYLOADS[type_id]
    for size in range(len(payload)):
        with pytest.raises(ReplayError) as error:
            decode(encoded_record(type_id, payload[:size]))
        details = error.value.details
        assert details["chunk_index"] == 3
        assert details["player_uuid"] == str(PLAYER)
        assert details["record_type"] == type_id
        assert details["tick"] == 100
        assert details["file"] == "synthetic.rrf"
        assert 0 <= len(bytes.fromhex(details["hex_context"])) <= 32
        assert details["byte_offset"] >= 23


def test_signed_payloads_and_entity_keys() -> None:
    stats = decode(encoded_record(10, struct.pack(">bbbb", -1, -128, 127, -10)))[0]
    assert stats["payload"] == {"health": -1, "absorption": -128, "food": 127, "air": -10}
    delta = decode(encoded_record(14, struct.pack(">hhhhh", -1, 2, -32768, 30000, -2000)))[0]
    assert delta["payload"] == {"dx": -1, "dy": 2, "dz": -32768, "yaw": 30000, "pitch": -2000}
    assert delta["entity_key"] == PLAYER_KEY
    small = decode(encoded_record(49, struct.pack(">bbbi", -128, 127, -3, -999)))[0]
    assert small["payload"] == {"dx": -128, "dy": 127, "dz": -3, "entity_id": -999}
    assert small["entity_key"] == -999


def test_variable_payload_fields() -> None:
    pie = decode(encoded_record(21, VARIABLE_PAYLOADS[21]))[0]["payload"]
    assert pie["rows"][0]["names"] == [{"id": 1}, {"id": 128}, {"id": 0, "length": 3, "text": "abc"}]
    assert pie["rows"][1] == {"name": {"id": 511}, "value_1": 48, "value_2": 16}
    inventory = decode(encoded_record(64, VARIABLE_PAYLOADS[64]))[0]["payload"]
    assert inventory == {"slot": 7, "item": 65530, "count": 5, "durability": 6,
                         "variant": 9, "b": 194, "enchantments": [65500, 4]}
    container = decode(encoded_record(16, VARIABLE_PAYLOADS[16]))[0]["payload"]
    assert container["positions"] == [-1, -2, -3]
    assert container["flags"] == 7
    assert decode(encoded_record(101, VARIABLE_PAYLOADS[101]))[0]["payload"] == {"opaque_hex": bytes(range(27)).hex()}


@pytest.mark.parametrize(("type_id", "payload"), [(16, b"\xff\x00\x00"), (21, b"\x00"),
    (21, b"\x01\x00\x00\x00"), (64, b"\x00" * 7), (87, b"\x00"), (88, b"\x01"),
    (90, b"\x00"), (91, b"\x00\x00"), (103, b"\x00" * 6)])
def test_empty_variable_branches(type_id: int, payload: bytes) -> None:
    assert len(decode(encoded_record(type_id, payload))) == 1


def test_dragon_zero_flag_two_has_single_float() -> None:
    records = decode(encoded_record(88, struct.pack(">Bf", 2, 93.5)) + encoded_record(18, b"\x00"))
    assert records[0]["payload"] == {"flag": 2, "value_1": 93.5}
    assert records[1]["type_name"] == "SWING"
    with pytest.raises(ReplayError):
        decode(encoded_record(88, b"\x02\x42\xbb\x00"))


def test_ticks_and_signed_escape() -> None:
    records = decode(encoded_record(20, tick=-4) + encoded_record(20, delta=254)
                     + encoded_record(20, tick=0) + encoded_record(20, delta=1))
    assert [record["tick"] for record in records] == [-4, 250, 0, 1]
    assert [record["tick_delta"] for record in records] == [255, 254, 255, 1]


@pytest.mark.parametrize("body", [b"\x14\x00", b"\x14", b"\x14\xff\x00\x00"])
def test_first_tick_and_incomplete_header(body: bytes) -> None:
    with pytest.raises(ReplayError):
        decode(body)


def test_unknown_type_never_skipped() -> None:
    with pytest.raises(ReplayError) as error:
        decode(encoded_record(250) + encoded_record(20))
    assert error.value.details["code"] == "unknown_record_type"
    assert error.value.details["record_type"] == 250
    assert error.value.details["tick"] == 100
    assert error.value.details["byte_offset"] == 17


def test_empty_chunk() -> None:
    assert decode(b"") == []


def test_invalid_utf8() -> None:
    with pytest.raises(ReplayError, match="UTF-8"):
        decode(encoded_record(21, b"\x01\x01\x00\x01\xff\x00\x00"))


def test_reader_endianness_and_bounds() -> None:
    reader = ByteReader(struct.pack(">BHhiqfd", 255, 65000, -32000, -200000, -5, 1.25, -3.5))
    assert [reader.read(kind) for kind in ("u8", "u16", "i16", "i32", "i64", "f32", "f64")] == [255, 65000, -32000, -200000, -5, 1.25, -3.5]
    with pytest.raises(ReadError):
        reader.take(1)
    assert reader.remaining == 0


def write_replay(path: Path, bodies: list[bytes]) -> None:
    frames = []
    for body in bodies:
        compressed = zstd.ZstdCompressor(write_content_size=False).compress(chunk(body).data)
        frames.append(struct.pack(">I", len(compressed)) + compressed)
    with ZipFile(path, "w") as archive:
        archive.writestr("meta.json", json.dumps({"version": 40, "players": [{"uuid": PLAYER.hex}]}))
        archive.writestr("timelines.json", "[]")
        archive.writestr("replay.rpd", b"".join(frames))


@pytest.mark.parametrize("bad", [encoded_record(250, delta=0), encoded_record(2, b"\x00", delta=0)])
def test_lenient_keeps_prefix_and_continues_next_chunk(tmp_path: Path, bad: bytes) -> None:
    path = tmp_path / "test.rrf"
    write_replay(path, [encoded_record(20) + bad, encoded_record(20, tick=200)])
    with pytest.raises(ReplayError):
        inspect_replay(path)
    result = inspect_replay(path, lenient=True)
    assert result["status"] == "partial"
    assert result["record_count"] == 2
    assert len(result["truncated_chunks"]) == 1
    assert result["truncated_chunks"][0]["chunk_index"] == 0
    assert result["per_player"][str(PLAYER)]["last_tick"] == 200


def test_verify_cli_writes_no_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "test.rrf"
    write_replay(path, [encoded_record(20)])
    before = {item.name for item in tmp_path.iterdir()}
    monkeypatch.setattr("sys.argv", ["rrf", "verify", str(path)])
    assert main() == 0
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "verified"
    assert result["record_count"] == 1
    assert {item.name for item in tmp_path.iterdir()} == before


@pytest.mark.parametrize(("filename", "chunks", "records"), [
    ("14182329.rrf", 313, 151988), ("14232012.rrf", 352, 178212),
    ("14234287.rrf", 378, 162251), ("99999999.rrf", 156, 80572)])
def test_real_samples(filename: str, chunks: int, records: int) -> None:
    path = Path(__file__).resolve().parents[1] / "replays" / filename
    if not path.exists():
        pytest.skip("Local sample not supplied")
    result = inspect_replay(path)
    assert result["status"] == "verified"
    assert result["chunk_count"] == chunks
    assert result["record_count"] == records
    assert sum(player["record_count"] for player in result["per_player"].values()) == records
    assert not result["truncated_chunks"]
