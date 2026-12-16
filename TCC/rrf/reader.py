import struct
from typing import Any


class ReadError(Exception):
    def __init__(self, offset: int, message: str) -> None:
        super().__init__(message)
        self.offset = offset


class ByteReader:
    FORMATS = {"u8": ">B", "i8": ">b", "u16": ">H", "i16": ">h",
               "i32": ">i", "i64": ">q", "f32": ">f", "f64": ">d"}

    def __init__(self, data: bytes, offset: int = 0) -> None:
        self.data = data
        self.offset = offset

    @property
    def remaining(self) -> int:
        return len(self.data) - self.offset

    def take(self, size: int) -> bytes:
        if size < 0 or size > self.remaining:
            raise ReadError(self.offset, f"Need {size} bytes, only {self.remaining} remain")
        start = self.offset
        self.offset += size
        return self.data[start:self.offset]

    def read(self, kind: str) -> Any:
        fmt = self.FORMATS[kind]
        return struct.unpack(fmt, self.take(struct.calcsize(fmt)))[0]

    def fields(self, spec: str) -> dict[str, Any]:
        return {name: self.read(kind) for name, kind in (field.split(":") for field in spec.split())}
