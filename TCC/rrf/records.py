from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator

from .chunks import Chunk
from .errors import ReplayError
from .reader import ByteReader, ReadError


PLAYER_KEY = -2147483647
Decoder = Callable[[ByteReader], dict[str, Any]]


@dataclass(frozen=True)
class RecordType:
    name: str
    decode: Decoder


def fixed(spec: str) -> Decoder:
    return lambda reader: reader.fields(spec)


def container(reader: ByteReader) -> dict[str, Any]:
    payload = reader.fields("container_type:u8 slots:u8 flags:u8")
    payload["positions"] = [reader.read("i64") for _ in range(payload["flags"] & 3)]
    return payload


def pie_name(reader: ByteReader) -> dict[str, Any]:
    first = reader.read("u8")
    name_id = ((first & 127) << 8) | reader.read("u8") if first & 128 else first
    result: dict[str, Any] = {"id": name_id}
    if name_id == 0:
        size = reader.read("u8")
        raw = reader.take(size)
        try:
            result.update(length=size, text=raw.decode("utf-8"))
        except UnicodeDecodeError as exc:
            raise ReadError(reader.offset - size, "Invalid UTF-8 PIE name") from exc
    return result


def pie_chart(reader: ByteReader) -> dict[str, Any]:
    count = reader.read("u8")
    rows = []
    for index in range(count):
        row: dict[str, Any] = {}
        if index == 0:
            row["name_count"] = reader.read("u8")
            row["names"] = [pie_name(reader) for _ in range(row["name_count"])]
        else:
            row["name"] = pie_name(reader)
        row.update(reader.fields("value_1:u8 value_2:u8"))
        rows.append(row)
    return {"count": count, "rows": rows}


def inventory(reader: ByteReader) -> dict[str, Any]:
    payload = reader.fields("slot:u8 item:u16 count:u8 durability:u8 variant:u8 b:u8")
    payload["enchantments"] = [reader.read("u16") for _ in range(payload["b"] & 63)]
    return payload


def nodes(reader: ByteReader) -> dict[str, Any]:
    count = reader.read("u8")
    return {"count": count, "positions": [reader.read("i64") for _ in range(count)]}


def dragon_zero(reader: ByteReader) -> dict[str, Any]:
    payload = reader.fields("flag:u8")
    if payload["flag"] == 2:
        payload.update(reader.fields("value_1:f32"))
    elif payload["flag"] != 1:
        payload.update(reader.fields("value_1:f32 value_2:u8 x:f32 y:f32 z:f32 value_3:u8"))
    return payload


def dragon_target(reader: ByteReader) -> dict[str, Any]:
    payload = reader.fields("flag:u8")
    if payload["flag"] != 0:
        payload.update(reader.fields("x:f32 y:f32 z:f32"))
    return payload


def dragon_path(reader: ByteReader) -> dict[str, Any]:
    payload = reader.fields("value:u8 count:u8")
    entries = []
    for _ in range(payload["count"]):
        entry = reader.fields("node:u8")
        if entry["node"] == 255:
            entry["position"] = reader.read("i64")
        entries.append(entry)
    payload["entries"] = entries
    return payload


def barter(reader: ByteReader) -> dict[str, Any]:
    payload = reader.fields("world:u8 piglin_id:i32 count:u8")
    payload["items"] = [reader.fields("item:u16 count:u8") for _ in range(payload["count"])]
    return payload


WORLD_POS = "world:u8 x:f32 y:f32 z:f32"
ANGLES = "yaw:i16 pitch:i16"
DELTA = "dx:i16 dy:i16 dz:i16"
SMALL_DELTA = "dx:i8 dy:i8 dz:i8"
BLOCK = "world:u8 position:i64"
BLOCK_DELTA = "dx:i8 dy:i8 dz:i8"

FIXED_LAYOUTS: dict[int, tuple[str, str]] = {
    0: ("EMPTY", "value:u8"),
    1: ("PLAYER_SPAWN", f"{WORLD_POS} {ANGLES}"),
    2: ("PLAYER_POSITION", f"{WORLD_POS} {ANGLES}"),
    3: ("PLAYER_LOOK", f"world:u8 {ANGLES}"),
    4: ("PLAYER_POS", WORLD_POS),
    5: ("POSE", "pose:u8"),
    6: ("RIDE", "entity_id:i32"),
    7: ("PAUSE", "paused:u8"),
    8: ("PLAYER_REMOVE", "world:u8 value:u8"),
    9: ("PERSPECTIVE", "perspective:u8"),
    10: ("STATS", "health:i8 absorption:i8 food:i8 air:i8"),
    11: ("USE", "flags:u8"),
    12: ("EFFECT", "effect:u8 amplifier:u8 duration:u16"),
    13: ("HELD_SLOT", "slot:u8"),
    14: ("PLAYER_POSITION_DELTA", f"{DELTA} {ANGLES}"),
    15: ("PLAYER_POS_DELTA", DELTA),
    17: ("PORTAL", "active:u8"),
    18: ("SWING", "hand:u8"),
    19: ("RENDER_DISTANCE", "distance:u8"),
    20: ("ATTACK_RESET", ""),
    25: ("BLOCK_UPDATE", f"{BLOCK} state:i32 event:u8"),
    26: ("BLOCK_BREAK", BLOCK),
    27: ("BLOCK_REMOVE", BLOCK),
    28: ("BLOCK_PROGRESS", f"{BLOCK} progress:i8"),
    29: ("CHEST_ANIMATION", f"{BLOCK} open:u8"),
    30: ("BLOCK_UPDATE_DELTA", f"{BLOCK_DELTA} state:u16 event:u8"),
    31: ("BLOCK_BREAK_DELTA", BLOCK_DELTA),
    32: ("BLOCK_REMOVE_DELTA", BLOCK_DELTA),
    33: ("BLOCK_PROGRESS_DELTA", f"{BLOCK_DELTA} progress:i8"),
    40: ("ENTITY_ADD", f"{WORLD_POS} {ANGLES} entity_id:i32 entity_type:i32 data:i32"),
    41: ("ENTITY_MOVE", f"{WORLD_POS} {ANGLES} entity_id:i32"),
    42: ("ENTITY_LOOK", f"world:u8 {ANGLES} entity_id:i32"),
    43: ("ENTITY_POS", f"{WORLD_POS} entity_id:i32"),
    44: ("ENTITY_MOVE_DELTA", f"world:u8 {DELTA} {ANGLES} entity_id:i32"),
    45: ("ENTITY_POS_DELTA", f"world:u8 {DELTA} entity_id:i32"),
    46: ("ENTITY_DAMAGE", "world:u8 hurt_entity_id:i32 attacker_id:i32"),
    47: ("ENTITY_REMOVE", "world:u8 entity_id:i32 value:u8"),
    48: ("ENTITY_MOVE_SMALL_DELTA", f"{SMALL_DELTA} yaw:i8 pitch:i8 entity_id:i32"),
    49: ("ENTITY_POS_SMALL_DELTA", f"{SMALL_DELTA} entity_id:i32"),
    50: ("PIGLIN_STATE", "world:u8 entity_id:i32 state:u8 value_1:u8 value_2:i16 value_3:i16"),
    51: ("MOB_STATE", "world:u8 entity_id:i32 value:i32"),
    61: ("ITEM_ENTITY", f"{WORLD_POS} entity_id:i32 item:u16 count:u8 flags:u8"),
    62: ("ITEM_PICKUP", "world:u8 item_entity_id:i32 collector:i32 count:u8"),
    63: ("PROJECTILE", f"{WORLD_POS} {ANGLES} entity_id:i32 velocity_x:f64 velocity_y:f64 velocity_z:f64 entity_type:i32 flags:u8"),
    80: ("DRAGON_MOVE", "x:f32 y:f32 z:f32 value_1:i16 value_2:i16"),
    81: ("DRAGON_MOVE_DELTA", "dx:i16 dy:i16 dz:i16 value_1:i16 value_2:i16"),
    82: ("DRAGON_PHASE", "value:u8"),
    83: ("DRAGON_HEALTH", "value:u8"),
    84: ("DRAGON_CRYSTAL", "value:u8"),
    85: ("DRAGON_DEATH", "value:u8"),
    86: ("DRAGON_DEATH_PROGRESS", "value_1:i16 value_2:u8"),
    89: ("DRAGON_DAMAGE", "value_1:u8 value_2:i16"),
    100: ("EXPLOSION", f"{WORLD_POS} power:f32"),
    102: ("WORLD_TIME", "time:i64"),
}

RECORD_TYPES = {type_id: RecordType(name, fixed(spec)) for type_id, (name, spec) in FIXED_LAYOUTS.items()}
RECORD_TYPES.update({
    16: RecordType("CONTAINER", container),
    21: RecordType("PIE_CHART", pie_chart),
    64: RecordType("INVENTORY_SLOT", inventory),
    87: RecordType("DRAGON_NODES", nodes),
    88: RecordType("DRAGON_ZERO", dragon_zero),
    90: RecordType("DRAGON_TARGET", dragon_target),
    91: RecordType("DRAGON_PATH", dragon_path),
    101: RecordType("AREA_EFFECT_CLOUD", lambda reader: {"opaque_hex": reader.take(27).hex()}),
    103: RecordType("PIGLIN_BARTER", barter),
})


def decode_chunk(chunk: Chunk, path: Path) -> Iterator[dict[str, Any]]:
    reader = ByteReader(chunk.data, 17)
    tick: int | None = None
    while reader.remaining:
        start = reader.offset
        type_id: int | None = None
        try:
            type_id = reader.read("u8")
            delta = reader.read("u8")
            if delta == 255:
                tick = reader.read("i32")
            elif tick is None:
                raise ReadError(start + 1, "First record of a chunk must use absolute tick escape 0xFF")
            else:
                tick += delta
            record_type = RECORD_TYPES.get(type_id)
            if record_type is None:
                raise ReadError(start, f"Unknown record type {type_id}")
            payload = record_type.decode(reader)
        except ReadError as exc:
            left = max(0, min(exc.offset - 16, len(chunk.data) - 32))
            code = "unknown_record_type" if type_id not in RECORD_TYPES and type_id is not None else "record_decode"
            raise ReplayError(code, str(exc), file=str(path), player_uuid=str(chunk.player_uuid),
                              chunk_index=chunk.index, byte_offset=exc.offset, record_offset=start,
                              record_type=type_id, tick=tick, hex_start=left,
                              hex_context=chunk.data[left:left + 32].hex()) from exc
        record: dict[str, Any] = {"tick": tick, "ms": tick * 50, "type_id": type_id,
                                  "type_name": record_type.name, "payload": payload,
                                  "tick_delta": delta, "chunk_index": chunk.index,
                                  "byte_offset": start, "raw_hex": chunk.data[start:reader.offset].hex()}
        if type_id in {1, 2, 3, 4, 8, 14, 15}:
            record["entity_key"] = PLAYER_KEY
        elif "entity_id" in payload:
            record["entity_key"] = payload["entity_id"]
        yield record
    if reader.offset != len(chunk.data):
        raise ReplayError("chunk_consumption", "Chunk was not consumed exactly", file=str(path),
                          player_uuid=str(chunk.player_uuid), chunk_index=chunk.index,
                          byte_offset=reader.offset, record_type=None, tick=tick)
