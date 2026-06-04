
from collections.abc import Iterator
from pathlib import Path

PathLike = str | Path


def clean_mem_line(line: str):
    return line.strip().split("//", 1)[0].strip()


def iter_mem_values(path: PathLike):
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        text = clean_mem_line(line)
        if text:
            yield int(text, 16)


def read_mem_bytes(path: PathLike):
    return bytes(value & 0xFF for value in iter_mem_values(path))


def read_mem_u32(path: PathLike):
    return [value & 0xFFFFFFFF for value in iter_mem_values(path)]


def read_mem_word_rows(path: PathLike, byte_width: int):
    rows: list[bytes] = []
    for value in iter_mem_values(path):
        row = bytearray(byte_width)
        for i in range(byte_width):
            row[i] = (value >> (8 * i)) & 0xFF
        rows.append(bytes(row))
    return rows


def read_activation_file(path: PathLike):
    source = Path(path)
    if source.suffix.lower() == ".mem":
        return read_mem_bytes(source)
    return source.read_bytes()


def write_mem_bytes(path: PathLike, data: bytes):
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("".join(f"{byte:02x}\n" for byte in data), encoding="utf-8")
