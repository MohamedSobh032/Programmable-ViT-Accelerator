#!/usr/bin/env python3
"""PC-side UART runner for the ViA2 command backend.

The orchestrator calls this script once per command-backend request:

    python -B software/host/zedboard_runner.py --port COM7 \
        --request request.json --response response.json

The script translates request JSON and payload files into the binary protocol
served by ``software/baremetal/via2_uart_service.c``.
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
import time
from pathlib import Path
from typing import Any, BinaryIO


REQ_MAGIC = b"V2PC"
RSP_MAGIC = b"V2BD"
VERSION = 1

OP_HELLO = 1
OP_LOAD_BLOCK = 2
OP_RUN_WINDOW = 3

REQ_HEADER = struct.Struct("<4sHHII")
RSP_HEADER_TAIL = struct.Struct("<HHIII")

SLOT_IDS = {
    "wt_q": 1,
    "wt_k": 2,
    "wt_v": 3,
    "wt_proj": 4,
    "wt_m1": 5,
    "wt_m2": 6,
    "bias_q": 7,
    "bias_k": 8,
    "bias_v": 9,
    "bias_proj": 10,
    "bias_m1": 11,
    "bias_m2": 12,
    "bias_rpb": 13,
    "ln_norm1": 14,
    "ln_norm2": 15,
    "requant": 16,
    "gelu_lut": 17,
}

RESIDUAL_FIELDS = (
    "enable",
    "a_multiplier",
    "a_shift",
    "a_zero_point",
    "b_multiplier",
    "b_shift",
    "b_zero_point",
    "out_zero_point",
)

STATUS_TEXT = {
    0: "ok",
    1: "bad magic",
    2: "bad version",
    3: "bad opcode",
    4: "bad length",
    5: "bad slot",
    6: "timeout",
    7: "axi error",
}

DEFAULT_CHUNK_SIZE = 1024


def import_serial():
    try:
        import serial  # type: ignore[import-not-found]
    except ImportError as exc:
        raise SystemExit(
            "pyserial is required for zedboard_runner.py. Install it with "
            "`python -m pip install pyserial`."
        ) from exc
    return serial


def u32(value: int) -> bytes:
    return struct.pack("<I", value & 0xFFFFFFFF)


def read_exact(port, size: int, label: str) -> bytes:
    data = bytearray()
    deadline = time.monotonic() + float(port.timeout or 1.0)
    while len(data) < size:
        chunk = port.read(size - len(data))
        if chunk:
            data.extend(chunk)
            deadline = time.monotonic() + float(port.timeout or 1.0)
            continue
        if time.monotonic() >= deadline:
            raise TimeoutError(f"timed out reading {label}: {len(data)}/{size} bytes")
    return bytes(data)


def find_response_magic(port, timeout_s: float) -> None:
    deadline = time.monotonic() + timeout_s
    window = bytearray()
    while time.monotonic() < deadline:
        byte = port.read(1)
        if not byte:
            continue
        window.append(byte[0])
        if len(window) > len(RSP_MAGIC):
            del window[0]
        if bytes(window) == RSP_MAGIC:
            return
    raise TimeoutError("timed out waiting for board response magic")


def read_response(port, expected_opcode: int, timeout_s: float) -> tuple[int, bytes]:
    find_response_magic(port, timeout_s)
    tail = read_exact(port, RSP_HEADER_TAIL.size, "response header")
    version, opcode, status, payload_len, _reserved = RSP_HEADER_TAIL.unpack(tail)
    if version != VERSION:
        raise RuntimeError(f"board protocol version {version}, expected {VERSION}")
    if opcode != expected_opcode:
        raise RuntimeError(f"board response opcode {opcode}, expected {expected_opcode}")
    payload = read_exact(port, payload_len, "response payload") if payload_len else b""
    return status, payload


def write_chunks(port, data: bytes, chunk_size: int = DEFAULT_CHUNK_SIZE) -> None:
    for offset in range(0, len(data), chunk_size):
        port.write(data[offset : offset + chunk_size])


def stream_file(port, path: Path, chunk_size: int = DEFAULT_CHUNK_SIZE) -> None:
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            port.write(chunk)


def send_header(port, opcode: int, payload_len: int) -> None:
    port.write(REQ_HEADER.pack(REQ_MAGIC, VERSION, opcode, payload_len, 0))


def residual_words(shared_manifest: dict[str, Any]) -> list[int]:
    arrays = shared_manifest.get("residual_arrays", {})
    if isinstance(arrays, list):
        slot_words: list[int] = []
        for slot in range(2):
            entry = arrays[slot] if slot < len(arrays) and isinstance(arrays[slot], dict) else {}
            for field in RESIDUAL_FIELDS:
                slot_words.append(int(entry.get(field, 0)))
        return slot_words

    words: list[int] = []
    for slot in range(2):
        for field in RESIDUAL_FIELDS:
            values = arrays.get(field, [])
            value = int(values[slot]) if slot < len(values) else 0
            words.append(value)
    return words


def shared_buffers(shared_manifest: dict[str, Any]) -> list[tuple[int, Path, int]]:
    buffers = []
    for name, info in shared_manifest.get("buffers", {}).items():
        ddr_slot = info.get("ddr_slot")
        if ddr_slot not in SLOT_IDS:
            raise ValueError(f"unknown DDR slot for {name}: {ddr_slot}")
        path = Path(str(info["file"]))
        expected = int(info["bytes"])
        actual = path.stat().st_size
        if actual != expected:
            raise ValueError(f"{path} got {actual} bytes, expected {expected}")
        buffers.append((SLOT_IDS[str(ddr_slot)], path, expected))
    return sorted(buffers, key=lambda item: item[0])


def handle_load_block(
    port, request: dict[str, Any], timeout_s: float, chunk_size: int
) -> dict[str, Any]:
    shared_manifest_path = Path(str(request["paths"]["shared_manifest"]))
    shared_manifest = json.loads(shared_manifest_path.read_text())
    residual = residual_words(shared_manifest)
    buffers = shared_buffers(shared_manifest)

    payload_len = 4 + len(residual) * 4 + 4
    payload_len += sum(8 + byte_count for _slot, _path, byte_count in buffers)

    send_header(port, OP_LOAD_BLOCK, payload_len)
    port.write(u32(2))
    for word in residual:
        port.write(u32(word))
    port.write(u32(len(buffers)))
    for slot_id, path, byte_count in buffers:
        port.write(u32(slot_id))
        port.write(u32(byte_count))
        stream_file(port, path, chunk_size)
    port.flush()

    status, payload = read_response(port, OP_LOAD_BLOCK, timeout_s)
    if payload:
        raise RuntimeError(f"unexpected load_block payload: {len(payload)} bytes")
    if status != 0:
        raise RuntimeError(f"board load_block failed: {STATUS_TEXT.get(status, status)}")
    return {"status": "ok", "op": "load_block", "bytes_sent": payload_len}


def read_config_words(path: Path) -> list[int]:
    raw = path.read_bytes()
    if len(raw) != 64 * 4:
        raise ValueError(f"{path} got {len(raw)} bytes, expected 256")
    return list(struct.unpack("<64I", raw))


def handle_run_window(
    port, request: dict[str, Any], timeout_s: float, chunk_size: int
) -> dict[str, Any]:
    paths = request["paths"]
    config_path = Path(str(paths["config_words"]))
    fmib_path = Path(str(paths["fmib_x_col"]))
    output_path = Path(str(paths["output"]))
    config_words = read_config_words(config_path)
    fmib_len = fmib_path.stat().st_size
    output_bytes = int(request["window"]["output_bytes"])

    payload_len = 4 + 64 * 4 + 4 + fmib_len
    send_header(port, OP_RUN_WINDOW, payload_len)
    port.write(u32(output_bytes))
    for word in config_words:
        port.write(u32(word))
    port.write(u32(fmib_len))
    stream_file(port, fmib_path, chunk_size)
    port.flush()

    status, payload = read_response(port, OP_RUN_WINDOW, timeout_s)
    if len(payload) < 4:
        raise RuntimeError("run_window response missing FPGA status")
    fpga_status = struct.unpack("<I", payload[:4])[0]
    output = payload[4:]
    if status != 0:
        raise RuntimeError(
            "board run_window failed: "
            f"{STATUS_TEXT.get(status, status)} fpga_status=0x{fpga_status:08x}"
        )
    if len(output) != output_bytes:
        raise ValueError(
            f"board returned {len(output)} output bytes, expected {output_bytes}"
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(output)
    return {
        "status": "ok",
        "op": "run_window",
        "output": str(output_path),
        "bytes": len(output),
        "fpga_status": f"0x{fpga_status:08x}",
    }


def write_response(path: Path, response: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(response, indent=2) + "\n", encoding="utf-8")


def service_request(args: argparse.Namespace) -> dict[str, Any]:
    serial = import_serial()
    request = json.loads(args.request.read_text())
    op = request.get("op")

    with serial.Serial(
        port=args.port,
        baudrate=args.baud,
        timeout=args.timeout,
        write_timeout=args.write_timeout,
        dsrdtr=False,
        rtscts=False,
    ) as port:
        if not args.toggle_dtr:
            port.dtr = False
            port.rts = False
        time.sleep(args.open_delay)
        port.reset_input_buffer()

        if op == "load_block":
            return handle_load_block(
                port, request, args.response_timeout, args.chunk_size
            )
        if op == "run_window":
            return handle_run_window(
                port, request, args.response_timeout, args.chunk_size
            )
        raise ValueError(f"unsupported op: {op}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--request", required=True, type=Path)
    parser.add_argument("--response", required=True, type=Path)
    parser.add_argument("--port", required=True, help="Serial port, e.g. COM7")
    parser.add_argument("--baud", type=int, default=115200)
    parser.add_argument("--timeout", type=float, default=2.0)
    parser.add_argument("--write-timeout", type=float, default=300.0)
    parser.add_argument("--response-timeout", type=float, default=30.0)
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    parser.add_argument("--open-delay", type=float, default=0.2)
    parser.add_argument(
        "--toggle-dtr",
        action="store_true",
        help="Allow DTR/RTS behavior from the serial driver.",
    )
    args = parser.parse_args()
    if args.chunk_size <= 0:
        parser.error("--chunk-size must be positive")

    try:
        response = service_request(args)
    except Exception as exc:  # noqa: BLE001 - command backend needs a response file.
        response = {"status": "error", "error": str(exc)}
        write_response(args.response, response)
        print(str(exc), file=sys.stderr)
        return 1

    write_response(args.response, response)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
