from __future__ import annotations

from pathlib import Path
from typing import Iterator


PathLike = str | Path


def clean_mem_line(line: str) -> str:
    return line.strip().split("//", 1)[0].strip()


def iter_mem_values(path: PathLike) -> Iterator[int]:
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        text = clean_mem_line(line)
        if text:
            yield int(text, 16)


def read_mem_bytes(path: PathLike) -> bytes:
    return bytes(value & 0xFF for value in iter_mem_values(path))


def read_mem_u32(path: PathLike) -> list[int]:
    return [value & 0xFFFFFFFF for value in iter_mem_values(path)]


def read_mem_word_rows(path: PathLike, byte_width: int) -> list[bytes]:
    rows: list[bytes] = []
    for value in iter_mem_values(path):
        row = bytearray(byte_width)
        for i in range(byte_width):
            row[i] = (value >> (8 * i)) & 0xFF
        rows.append(bytes(row))
    return rows


def read_activation_file(path: PathLike) -> bytes:
    source = Path(path)
    if source.suffix.lower() == ".mem":
        return read_mem_bytes(source)
    return source.read_bytes()


def write_mem_bytes(path: PathLike, data: bytes) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("".join(f"{byte:02x}\n" for byte in data), encoding="utf-8")
