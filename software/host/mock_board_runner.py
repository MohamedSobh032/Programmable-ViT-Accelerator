#!/usr/bin/env python3
"""Mock ViA2 board runner for the command backend protocol.

This script behaves like the future Zedboard-side command service from the
Python orchestrator's point of view. It validates that request files and payload
files exist, then returns generated golden window output bytes.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def clean_line(line: str) -> str:
    return line.strip().split("//")[0].strip()


def read_mem_bytes(path: Path) -> bytes:
    out = bytearray()
    for line in path.read_text().splitlines():
        line = clean_line(line)
        if line:
            out.append(int(line, 16) & 0xFF)
    return bytes(out)


def require_file(path: str | None, label: str) -> Path:
    if not path:
        raise FileNotFoundError(f"missing {label} path")
    resolved = Path(path)
    if not resolved.exists():
        raise FileNotFoundError(f"{label} does not exist: {resolved}")
    return resolved


def load_block(request: dict[str, Any]) -> dict[str, Any]:
    paths = request.get("paths", {})
    manifest_path = require_file(paths.get("shared_manifest"), "shared_manifest")
    shared_manifest = json.loads(manifest_path.read_text())
    for name, info in shared_manifest.get("buffers", {}).items():
        path = require_file(info.get("file"), f"shared buffer {name}")
        expected_bytes = int(info.get("bytes", -1))
        actual_bytes = path.stat().st_size
        if actual_bytes != expected_bytes:
            raise ValueError(
                f"shared buffer {name} got {actual_bytes} bytes, "
                f"expected {expected_bytes}"
            )
    return {
        "status": "ok",
        "op": "load_block",
        "loaded_buffers": len(shared_manifest.get("buffers", {})),
    }


def run_window(request: dict[str, Any]) -> dict[str, Any]:
    paths = request.get("paths", {})
    require_file(paths.get("config_words"), "config_words")
    require_file(paths.get("fmib_x_col"), "fmib_x_col")
    output_path = Path(str(paths.get("output")))

    debug = request.get("debug", {})
    expected_path = require_file(debug.get("expected_final_mem"), "expected_final_mem")
    output = read_mem_bytes(expected_path)
    expected_bytes = int(request.get("window", {}).get("output_bytes", len(output)))
    if len(output) != expected_bytes:
        raise ValueError(
            f"mock output got {len(output)} bytes from {expected_path}, "
            f"expected {expected_bytes}"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(output)
    return {
        "status": "ok",
        "op": "run_window",
        "output": str(output_path),
        "bytes": len(output),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--request", required=True, type=Path)
    parser.add_argument("--response", required=True, type=Path)
    args = parser.parse_args()

    try:
        request = json.loads(args.request.read_text())
        op = request.get("op")
        if op == "load_block":
            response = load_block(request)
        elif op == "run_window":
            response = run_window(request)
        else:
            raise ValueError(f"unknown op: {op}")
    except Exception as exc:  # noqa: BLE001 - response should capture any failure.
        response = {"status": "error", "error": str(exc)}

    args.response.parent.mkdir(parents=True, exist_ok=True)
    args.response.write_text(json.dumps(response, indent=2) + "\n", encoding="utf-8")
    return 0 if response.get("status") == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
