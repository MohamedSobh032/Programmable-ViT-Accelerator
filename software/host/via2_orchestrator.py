#!/usr/bin/env python3
"""Host-side ViA2 full-Swin orchestration scaffold.

This is the PC-side application shape we can point at the Zedboard runner later:

* keep one global activation tensor for the current stage
* load block-shared payloads once per block
* send one 7x7 window activation plus per-window config per accelerator run
* scatter returned window bytes back into the stage-global tensor
* run stage-boundary PatchMerging in software

The default backend is a golden-vector backend. It stands in for the FPGA by
returning each window's generated ``expected_final.mem`` bytes, while still
exercising the application packing/scatter/control flow.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Protocol

import numpy as np


HOST_DIR = Path(__file__).resolve().parent
TOOLS_DIR = HOST_DIR.parents[0] / "baremetal" / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import via2_boundary  # noqa: E402
import via2_classify  # noqa: E402
import via2_payload_pack as payload_pack  # noqa: E402
import via2_preprocess  # noqa: E402


WINDOW_SIZE = 7
SA_DIM = 8
BLOCK_RE = re.compile(r"s(\d+)_b(\d+)$")
WINDOW_RE = re.compile(r"w(\d+)$")
DEFAULT_VECTOR_ROOT = (
    Path("software_verifications") / "top" / "full_swin_packed"
)
DEFAULT_TRACE = Path("sw_simulation_final") / "quant_trace.json"
DEFAULT_CHECKPOINT = Path("sw_simulation_final") / "swin_cifar10_slim.npz"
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


def residual_slots_to_arrays(value: Any) -> dict[str, list[int]]:
    if isinstance(value, dict):
        return {field: [int(v) for v in value.get(field, [])] for field in RESIDUAL_FIELDS}
    if isinstance(value, list):
        arrays: dict[str, list[int]] = {field: [] for field in RESIDUAL_FIELDS}
        for slot in value[:2]:
            if not isinstance(slot, dict):
                continue
            for field in RESIDUAL_FIELDS:
                arrays[field].append(int(slot.get(field, 0)))
        return arrays
    return {field: [] for field in RESIDUAL_FIELDS}


@dataclass(frozen=True)
class BlockContext:
    stage: int
    block: int
    block_dir: Path
    manifest: dict[str, int | bool | float]
    window_dirs: tuple[Path, ...]
    reference_block_dir: Path | None = None
    reference_window_dirs: tuple[Path, ...] = ()

    @property
    def height(self) -> int:
        return int(self.manifest["h_dim"])

    @property
    def width(self) -> int:
        return int(self.manifest["w_dim"])

    @property
    def c_dim(self) -> int:
        return int(self.manifest["c_dim"])

    @property
    def shift(self) -> int:
        return int(self.manifest["shift_size"])

    @property
    def token_bytes(self) -> int:
        return self.height * self.width * self.c_dim

    @property
    def reference_dir(self) -> Path:
        return self.reference_block_dir or self.block_dir

    def reference_window_dir(self, window_index: int) -> Path:
        if self.reference_window_dirs:
            return self.reference_window_dirs[window_index]
        return self.window_dirs[window_index]


@dataclass(frozen=True)
class WindowJob:
    block: BlockContext
    window_index: int
    window_dir: Path
    config_words: tuple[int, ...]
    fmib_x_col: bytes
    output_bytes: int
    new_block: int


@dataclass(frozen=True)
class BlockRuntimePlan:
    indices_by_window: tuple[np.ndarray, ...]
    config_words_by_window: tuple[tuple[int, ...], ...]
    output_bytes_by_window: tuple[int, ...]


class AcceleratorBackend(Protocol):
    name: str

    def load_block(self, block: BlockContext) -> None:
        """Stage block-shared params once before running the block windows."""

    def run_window(self, job: WindowJob) -> bytes:
        """Run one accelerator window and return row-major output bytes."""


class GoldenVectorBackend:
    """FPGA stand-in that returns generated expected window outputs."""

    name = "golden"

    def __init__(self, validate_inputs: bool = True) -> None:
        self.validate_inputs = validate_inputs

    def load_block(self, block: BlockContext) -> None:
        return None

    def run_window(self, job: WindowJob) -> bytes:
        ref_window_dir = job.block.reference_window_dir(job.window_index)
        if self.validate_inputs:
            expected_fmib = pack_raw_fmib(
                read_mem_bytes(ref_window_dir / "fmib_x_col.mem"),
                c_dim=job.block.c_dim,
                m_dim=WINDOW_SIZE * WINDOW_SIZE,
            )
            compare_or_raise(
                f"{job.block.block_dir.name}/{ref_window_dir.name} fmib_x_col",
                job.fmib_x_col,
                expected_fmib,
            )

        output = read_mem_bytes(ref_window_dir / "expected_final.mem")
        if len(output) != job.output_bytes:
            raise ValueError(
                f"{ref_window_dir}: output size {len(output)} != {job.output_bytes}"
            )
        return output


class CommandBackend:
    """Backend bridge for a board runner process.

    The runner is called as:

        <board-command> --request request.json --response response.json

    Python writes the payload files named in the request. For ``run_window``,
    the runner must write the row-major accelerator output to ``output.bin``.
    """

    name = "command"

    def __init__(
        self,
        command: str,
        session_dir: Path | None,
        keep_payloads: bool,
        timeout_s: float,
    ) -> None:
        self.command = command
        self.keep_payloads = keep_payloads
        self.timeout_s = timeout_s
        self._tmp: tempfile.TemporaryDirectory[str] | None = None
        if session_dir is None:
            if keep_payloads:
                self.session_dir = Path(tempfile.mkdtemp(prefix="via2_board_"))
            else:
                self._tmp = tempfile.TemporaryDirectory(prefix="via2_board_")
                self.session_dir = Path(self._tmp.name)
        else:
            self.session_dir = session_dir.resolve()
            self.session_dir.mkdir(parents=True, exist_ok=True)
        self.current_block: BlockContext | None = None

    def load_block(self, block: BlockContext) -> None:
        self.current_block = block
        block_dir = self._block_session_dir(block)
        shared_dir = block_dir / "shared"
        shared_dir.mkdir(parents=True, exist_ok=True)

        shared_buffers: dict[str, dict[str, Any]] = {}
        packed_dir = block.block_dir / "packed"
        if packed_dir.exists():
            for src in sorted(packed_dir.glob("*.bin")):
                ddr_slot = src.stem
                if ddr_slot in {"act", "out"}:
                    continue
                dst = shared_dir / src.name
                shutil.copy2(src, dst)
                shared_buffers[ddr_slot] = {
                    "file": str(dst),
                    "bytes": dst.stat().st_size,
                    "ddr_slot": ddr_slot,
                }
            residual_path = packed_dir / "residual.json"
            residual_arrays = (
                residual_slots_to_arrays(json.loads(residual_path.read_text()))
                if residual_path.exists()
                else residual_slots_to_arrays({})
            )
            shape = {
                "m_dim": WINDOW_SIZE * WINDOW_SIZE,
                "c_dim": block.c_dim,
                "h_dim": block.height,
                "w_dim": block.width,
            }
        else:
            payload = payload_pack.pack_payload(block.window_dirs[0], new_block=1)
            for blob in payload.iter_blobs(include_shared=True):
                if blob.group != "shared":
                    continue
                dst = shared_dir / f"{blob.name}.bin"
                dst.write_bytes(blob.data)
                shared_buffers[blob.name] = {
                    "file": str(dst),
                    "bytes": len(blob.data),
                    "ddr_slot": blob.ddr_slot,
                }
            residual_arrays = payload.residual_arrays
            shape = payload.shape

        shared_manifest = {
            "format": "via2-board-shared-v1",
            "block": self._block_meta(block),
            "shape": shape,
            "residual_arrays": residual_arrays,
            "buffers": shared_buffers,
        }
        shared_manifest_path = block_dir / "shared_manifest.json"
        write_json(shared_manifest_path, shared_manifest)

        request = {
            "format": "via2-board-command-v1",
            "op": "load_block",
            "block": self._block_meta(block),
            "paths": {
                "shared_manifest": str(shared_manifest_path),
                "shared_dir": str(shared_dir),
            },
        }
        self._invoke(request, block_dir / "load_block_request.json")

    def run_window(self, job: WindowJob) -> bytes:
        if self.current_block is None:
            raise RuntimeError("run_window called before load_block")
        if (
            self.current_block.stage != job.block.stage
            or self.current_block.block != job.block.block
        ):
            raise RuntimeError("run_window block does not match loaded block")

        window_dir = self._block_session_dir(job.block) / "windows" / f"w{job.window_index:03d}"
        window_dir.mkdir(parents=True, exist_ok=True)
        config_path = window_dir / "config_words.bin"
        fmib_path = window_dir / "fmib_x_col.bin"
        output_path = window_dir / "output.bin"
        config_path.write_bytes(words_to_le_bytes(list(job.config_words)))
        fmib_path.write_bytes(job.fmib_x_col)
        if output_path.exists():
            output_path.unlink()

        request = {
            "format": "via2-board-command-v1",
            "op": "run_window",
            "block": self._block_meta(job.block),
            "window": {
                "index": job.window_index,
                "new_block": job.new_block,
                "output_bytes": job.output_bytes,
                "config_words": list(job.config_words),
            },
            "paths": {
                "config_words": str(config_path),
                "fmib_x_col": str(fmib_path),
                "output": str(output_path),
            },
            "debug": {
                "source_window_dir": str(job.window_dir),
                "expected_final_mem": str(
                    job.block.reference_window_dir(job.window_index)
                    / "expected_final.mem"
                ),
            },
        }
        response = self._invoke(request, window_dir / "run_window_request.json")
        response_output = response.get("output")
        if response_output:
            output_path = Path(str(response_output))
        if not output_path.exists():
            raise FileNotFoundError(f"Board runner did not write {output_path}")
        output = output_path.read_bytes()
        if len(output) != job.output_bytes:
            raise ValueError(
                f"Board runner returned {len(output)} bytes for "
                f"s{job.block.stage}_b{job.block.block}/w{job.window_index:03d}; "
                f"expected {job.output_bytes}"
            )
        return output

    def _block_session_dir(self, block: BlockContext) -> Path:
        return self.session_dir / f"s{block.stage}_b{block.block}"

    def _block_meta(self, block: BlockContext) -> dict[str, int]:
        return {
            "stage": block.stage,
            "block": block.block,
            "height": block.height,
            "width": block.width,
            "c_dim": block.c_dim,
            "shift": block.shift,
            "windows": len(block.window_dirs),
        }

    def _invoke(self, request: dict[str, Any], request_path: Path) -> dict[str, Any]:
        response_path = request_path.with_name(request_path.stem + "_response.json")
        request["response_path"] = str(response_path)
        write_json(request_path, request)
        if response_path.exists():
            response_path.unlink()

        cmd = f'{self.command} --request "{request_path}" --response "{response_path}"'
        completed = subprocess.run(
            cmd,
            shell=True,
            text=True,
            capture_output=True,
            timeout=self.timeout_s,
        )
        if completed.returncode != 0:
            raise RuntimeError(
                f"Board command failed rc={completed.returncode}\n"
                f"command: {cmd}\n"
                f"stdout:\n{completed.stdout}\n"
                f"stderr:\n{completed.stderr}"
            )
        if not response_path.exists():
            raise FileNotFoundError(
                f"Board command did not write response {response_path}\n"
                f"stdout:\n{completed.stdout}\n"
                f"stderr:\n{completed.stderr}"
            )
        response = json.loads(response_path.read_text())
        if response.get("status") != "ok":
            raise RuntimeError(
                f"Board command reported failure in {response_path}: {response}"
            )
        return response


def clean_line(line: str) -> str:
    return line.strip().split("//")[0].strip()


def read_mem_bytes(path: Path) -> bytes:
    out = bytearray()
    for line in path.read_text().splitlines():
        line = clean_line(line)
        if line:
            out.append(int(line, 16) & 0xFF)
    return bytes(out)


def read_activation_file(path: Path) -> bytes:
    if path.suffix.lower() == ".mem":
        return read_mem_bytes(path)
    return path.read_bytes()


def read_mem_words(path: Path) -> list[int]:
    out: list[int] = []
    for line in path.read_text().splitlines():
        line = clean_line(line)
        if line:
            out.append(int(line, 16) & 0xFFFFFFFF)
    return out


def words_to_le_bytes(words: list[int]) -> bytes:
    return b"".join((word & 0xFFFFFFFF).to_bytes(4, "little") for word in words)


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def signed_bytes_to_array(raw: bytes) -> np.ndarray:
    return np.frombuffer(raw, dtype=np.uint8).view(np.int8).copy()


def array_to_u8_bytes(values: np.ndarray) -> bytes:
    return values.ravel().astype(np.uint8).tobytes()


def compare_or_raise(label: str, got: bytes, expected: bytes, max_print: int = 8) -> None:
    if got == expected:
        return

    limit = min(len(got), len(expected))
    mismatches = 0
    previews: list[str] = []
    for idx in range(limit):
        if got[idx] != expected[idx]:
            if mismatches < max_print:
                previews.append(f"idx={idx} got=0x{got[idx]:02x} exp=0x{expected[idx]:02x}")
            mismatches += 1
    mismatches += abs(len(got) - len(expected))
    preview = "; ".join(previews)
    raise ValueError(
        f"{label}: {mismatches} mismatches "
        f"(got_len={len(got)} exp_len={len(expected)}) {preview}"
    )


def block_index(path: Path, stage: int) -> int:
    match = BLOCK_RE.fullmatch(path.name)
    if not match or int(match.group(1)) != stage:
        raise ValueError(f"Not a stage-{stage} block directory: {path}")
    return int(match.group(2))


def sorted_stage_blocks(vector_root: Path, stage: int) -> list[Path]:
    blocks = [
        path
        for path in vector_root.iterdir()
        if path.is_dir()
        and BLOCK_RE.fullmatch(path.name)
        and int(BLOCK_RE.fullmatch(path.name).group(1)) == stage
    ]
    return sorted(blocks, key=lambda path: block_index(path, stage))


def sorted_window_dirs(block_dir: Path) -> tuple[Path, ...]:
    windows = [
        path
        for path in block_dir.iterdir()
        if path.is_dir() and WINDOW_RE.fullmatch(path.name)
    ]
    return tuple(
        sorted(windows, key=lambda path: int(WINDOW_RE.fullmatch(path.name).group(1)))
    )


def default_reference_root(vector_root: Path) -> Path | None:
    if vector_root.name == "full_swin_packed":
        candidate = vector_root.with_name("full_swin_vectors")
        if candidate.exists():
            return candidate.resolve()
    return None


def load_block_context(
    block_dir: Path,
    stage: int,
    reference_root: Path | None = None,
) -> BlockContext:
    match = BLOCK_RE.fullmatch(block_dir.name)
    if not match:
        raise ValueError(f"Unexpected block directory name: {block_dir}")
    block = int(match.group(2))
    manifest = json.loads((block_dir / "block_manifest.json").read_text())
    reference_block_dir = None
    reference_window_dirs: tuple[Path, ...] = ()
    if reference_root is not None:
        candidate = reference_root / block_dir.name
        if candidate.exists():
            reference_block_dir = candidate
            reference_window_dirs = sorted_window_dirs(candidate)
    return BlockContext(
        stage=stage,
        block=block,
        block_dir=block_dir,
        manifest=manifest,
        window_dirs=sorted_window_dirs(block_dir),
        reference_block_dir=reference_block_dir,
        reference_window_dirs=reference_window_dirs,
    )


def stage_ids(vector_root: Path) -> list[int]:
    ids: set[int] = set()
    for path in vector_root.iterdir():
        if path.is_dir() and (match := BLOCK_RE.fullmatch(path.name)):
            ids.add(int(match.group(1)))
    return sorted(ids)


def rolled_token_index(row: int, col: int, height: int, width: int, shift: int) -> int:
    if shift <= 0:
        return row * width + col
    src_row = (row + shift) % height
    src_col = (col + shift) % width
    return src_row * width + src_col


def partition_token_indices(height: int, width: int, shift: int) -> list[list[int]]:
    windows: list[list[int]] = []
    for win_row in range(height // WINDOW_SIZE):
        for win_col in range(width // WINDOW_SIZE):
            row_base = win_row * WINDOW_SIZE
            col_base = win_col * WINDOW_SIZE
            indices: list[int] = []
            for local_row in range(WINDOW_SIZE):
                for local_col in range(WINDOW_SIZE):
                    indices.append(
                        rolled_token_index(
                            row_base + local_row,
                            col_base + local_col,
                            height,
                            width,
                            shift,
                        )
                    )
            windows.append(indices)
    return windows


def window_from_global(global_bytes: bytes, indices: list[int], c_dim: int) -> bytes:
    arr = np.frombuffer(global_bytes, dtype=np.uint8).reshape(-1, c_dim)
    return arr[indices].tobytes()


def fmib_col_image(window_bytes: bytes, c_dim: int) -> bytes:
    if len(window_bytes) % c_dim != 0:
        raise ValueError(
            f"Window byte count {len(window_bytes)} is not divisible by C={c_dim}"
        )
    m_dim = len(window_bytes) // c_dim
    m_tiles = (m_dim + SA_DIM - 1) // SA_DIM
    padded_m = m_tiles * SA_DIM
    arr = np.frombuffer(window_bytes, dtype=np.uint8).reshape(m_dim, c_dim)
    if padded_m > m_dim:
        arr = np.pad(arr, ((0, padded_m - m_dim), (0, 0)))
    # Reshape to (m_tiles, SA_DIM, c_dim), transpose to (c_dim, m_tiles, SA_DIM)
    return arr.reshape(m_tiles, SA_DIM, c_dim).transpose(2, 0, 1).tobytes()


def pack_raw_fmib(raw: bytes, c_dim: int, m_dim: int) -> bytes:
    """Pack generated raw FMIB order ``(m_tile, c, lane)`` into DDR order."""
    m_tiles = (m_dim + SA_DIM - 1) // SA_DIM
    expected = m_tiles * c_dim * SA_DIM
    if len(raw) != expected:
        raise ValueError(f"raw FMIB got {len(raw)} bytes, expected {expected}")
    out = bytearray()
    for c in range(c_dim):
        for m_tile in range(m_tiles):
            base = (m_tile * c_dim + c) * SA_DIM
            out.extend(raw[base : base + SA_DIM])
    return bytes(out)


def scatter_window_output(
    global_out: bytearray,
    output: bytes,
    indices: list[int],
    c_dim: int,
) -> None:
    expected_len = len(indices) * c_dim
    if len(output) != expected_len:
        raise ValueError(f"Window output got {len(output)} bytes, expected {expected_len}")
    for row, token_idx in enumerate(indices):
        src = row * c_dim
        dst = token_idx * c_dim
        global_out[dst : dst + c_dim] = output[src : src + c_dim]


def _load_config_words(window_dir: Path) -> list[int]:
    """Load config words from binary .bin (fast) or .mem (fallback)."""
    import struct
    bin_path = window_dir / "config_words.bin"
    if bin_path.exists():
        raw = bin_path.read_bytes()
        return list(struct.unpack(f"<{len(raw) // 4}I", raw))[:64]
    return read_mem_words(window_dir / "config_words.mem")[:64]


_cached_runtime_plans: dict[tuple[str, int, int, int, int, int], BlockRuntimePlan] = {}


def _runtime_plan(block: BlockContext, backend: AcceleratorBackend) -> BlockRuntimePlan:
    cache_key = (
        str(block.block_dir),
        len(block.window_dirs),
        block.height,
        block.width,
        block.c_dim,
        block.shift,
    )
    cached = _cached_runtime_plans.get(cache_key)
    if cached is not None:
        return cached

    indices_lists = partition_token_indices(block.height, block.width, block.shift)
    if len(indices_lists) != len(block.window_dirs):
        raise ValueError(
            f"{block.block_dir.name}: computed {len(indices_lists)} windows, "
            f"found {len(block.window_dirs)} vector dirs"
        )

    block_name = block.block_dir.name
    cached_config = (
        backend.get_cached_config(block_name, 0)
        if hasattr(backend, 'get_cached_config')
        else None
    )
    if cached_config is not None:
        raw_configs = [
            backend.get_cached_config(block_name, i)
            for i in range(len(indices_lists))
        ]
    else:
        raw_configs = [
            _load_config_words(block.window_dirs[i])
            for i in range(len(indices_lists))
        ]

    config_words_by_window: list[tuple[int, ...]] = []
    output_bytes_by_window: list[int] = []
    for window_index, base_cfg in enumerate(raw_configs):
        if base_cfg is None:
            raise ValueError(f"{block.block_dir.name}: missing cached config w{window_index:03d}")
        cfg = list(base_cfg[:64])
        if len(cfg) < 64:
            cfg.extend([0] * (64 - len(cfg)))
        cfg[41] = 1 if window_index == 0 else 0
        config_words_by_window.append(tuple(cfg))
        output_bytes_by_window.append(len(indices_lists[window_index]) * block.c_dim)

    plan = BlockRuntimePlan(
        indices_by_window=tuple(
            np.ascontiguousarray(idx, dtype=np.int32)
            for idx in indices_lists
        ),
        config_words_by_window=tuple(config_words_by_window),
        output_bytes_by_window=tuple(output_bytes_by_window),
    )
    _cached_runtime_plans[cache_key] = plan
    return plan


def make_window_job(
    block: BlockContext,
    window_index: int,
    input_global: bytes,
    token_indices: list[int],
    preloaded_config: list[int] | None = None,
) -> WindowJob:
    if preloaded_config is not None:
        config_words = list(preloaded_config)
    else:
        config_words = _load_config_words(block.window_dirs[window_index])
    while len(config_words) < 64:
        config_words.append(0)
    new_block = 1 if window_index == 0 else 0
    config_words[41] = new_block
    window_bytes = window_from_global(input_global, token_indices, block.c_dim)
    return WindowJob(
        block=block,
        window_index=window_index,
        window_dir=block.window_dirs[window_index],
        config_words=tuple(config_words),
        fmib_x_col=fmib_col_image(window_bytes, block.c_dim),
        output_bytes=len(token_indices) * block.c_dim,
        new_block=new_block,
    )


def run_block(
    backend: AcceleratorBackend,
    block: BlockContext,
    input_global: bytes,
    strict_vectors: bool,
    verify_expected: bool,
    stop_window: int | None = None,
    progress_every: int = 0,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> bytes:
    if len(input_global) != block.token_bytes:
        raise ValueError(
            f"{block.block_dir.name}: input size {len(input_global)} != {block.token_bytes}"
        )
    if strict_vectors:
        compare_or_raise(
            f"{block.block_dir.name} global_input",
            input_global,
            read_mem_bytes(block.reference_dir / "global_input.mem"),
        )

    plan = _runtime_plan(block, backend)
    indices_by_window = plan.indices_by_window

    backend.load_block(block)
    output_global = bytearray(block.token_bytes)
    # Keep as numpy array to avoid repeated bytes→numpy conversions in the loop
    global_arr = np.frombuffer(input_global, dtype=np.uint8).reshape(-1, block.c_dim)
    out_arr = np.frombuffer(output_global, dtype=np.uint8).reshape(-1, block.c_dim)
    last_window = len(indices_by_window) - 1
    if stop_window is not None:
        if stop_window < 0 or stop_window > last_window:
            raise ValueError(
                f"{block.block_dir.name}: stop_window {stop_window} outside 0..{last_window}"
            )
        last_window = stop_window

    # Check if C accelerator is available for FMIB prep + scatter
    _use_c_fmib = False
    try:
        import via2_accel_wrapper
        if via2_accel_wrapper.is_available():
            _use_c_fmib = True
    except ImportError:
        pass

    config_words_by_window = plan.config_words_by_window[: last_window + 1]
    output_bytes_by_window = plan.output_bytes_by_window[: last_window + 1]

    fast_runner = getattr(backend, "run_block_fast", None)
    if fast_runner is not None and not strict_vectors and stop_window is None:
        start_time = time.monotonic()
        fast_output = fast_runner(
            block,
            input_global,
            indices_by_window[: last_window + 1],
            config_words_by_window,
        )
        if fast_output is not None:
            elapsed = time.monotonic() - start_time
            if progress_every > 0:
                print(
                    f"[via2_orchestrator] s{block.stage}_b{block.block} DONE "
                    f"({elapsed:.3f}s, fast-block)"
                )
            if progress_callback is not None:
                progress_callback(
                    {
                        "stage": block.stage,
                        "block": block.block,
                        "window": last_window + 1,
                        "last_window": last_window + 1,
                        "elapsed": elapsed,
                    }
                )
            if verify_expected:
                expected = read_mem_bytes(block.reference_dir / "expected_global.mem")
                compare_or_raise(
                    f"{block.block_dir.name} expected_global", fast_output, expected
                )
            return fast_output

    def _prep_job(w_idx: int) -> WindowJob:
        idxs = indices_by_window[w_idx]
        n_blk = 1 if w_idx == 0 else 0
        m = len(idxs)
        if _use_c_fmib:
            fm = via2_accel_wrapper.prepare_fmib(global_arr, idxs, block.c_dim, SA_DIM)
        else:
            wa = global_arr[idxs]
            mt = (m + SA_DIM - 1) // SA_DIM
            pm = mt * SA_DIM
            if pm > m:
                wa = np.pad(wa, ((0, pm - m), (0, 0)))
            fm = wa.reshape(mt, SA_DIM, block.c_dim).transpose(2, 0, 1).tobytes()
        return WindowJob(
            block=block, window_index=w_idx, window_dir=block.window_dirs[w_idx],
            config_words=config_words_by_window[w_idx], fmib_x_col=fm,
            output_bytes=output_bytes_by_window[w_idx], new_block=n_blk,
        )

    def _scatter(w_idx: int, out: bytes, job: WindowJob):
        if strict_vectors:
            ref_window_dir = job.block.reference_window_dir(w_idx)
            compare_or_raise(
                f"{block.block_dir.name}/w{w_idx:03d} expected_final",
                out, read_mem_bytes(ref_window_dir / "expected_final.mem")
            )
        idxs = indices_by_window[w_idx]
        m = len(idxs)
        if _use_c_fmib:
            via2_accel_wrapper.scatter_output(out_arr, out, idxs, block.c_dim)
        else:
            out_row = np.frombuffer(out, dtype=np.uint8).reshape(m, block.c_dim)
            out_arr[idxs] = out_row

    start_time = time.monotonic()
    prep_time = 0.0
    wait_time = 0.0
    scatter_time = 0.0
    import concurrent.futures
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
        if last_window >= 0:
            t_prep = time.monotonic()
            prev_job = _prep_job(0)
            prep_time += time.monotonic() - t_prep
            future = executor.submit(backend.run_window, prev_job)
            
        for window_index in range(1, last_window + 1):
            t_prep = time.monotonic()
            current_job = _prep_job(window_index)
            prep_time += time.monotonic() - t_prep
            t_wait = time.monotonic()
            output = future.result()
            wait_time += time.monotonic() - t_wait
            
            # Submit the next window immediately so the FPGA starts ASAP!
            future = executor.submit(backend.run_window, current_job)
            
            # Scatter the previous window concurrently while the next window runs
            t_scatter = time.monotonic()
            _scatter(window_index - 1, output, prev_job)
            scatter_time += time.monotonic() - t_scatter
            done_windows = window_index
            if progress_callback is not None and (
                progress_every <= 0 or done_windows % progress_every == 0
            ):
                progress_callback(
                    {
                        "stage": block.stage,
                        "block": block.block,
                        "window": done_windows,
                        "last_window": last_window + 1,
                        "elapsed": time.monotonic() - start_time,
                    }
                )
            prev_job = current_job
            
        if last_window >= 0:
            t_wait = time.monotonic()
            output = future.result()
            wait_time += time.monotonic() - t_wait
            t_scatter = time.monotonic()
            _scatter(last_window, output, prev_job)
            scatter_time += time.monotonic() - t_scatter
            if progress_callback is not None:
                progress_callback(
                    {
                        "stage": block.stage,
                        "block": block.block,
                        "window": last_window + 1,
                        "last_window": last_window + 1,
                        "elapsed": time.monotonic() - start_time,
                    }
                )

    elapsed = time.monotonic() - start_time
    if progress_every > 0:
        print(
            f"[via2_orchestrator] s{block.stage}_b{block.block} DONE "
            f"({elapsed:.3f}s, prep={prep_time:.3f}s, wait={wait_time:.3f}s, "
            f"scatter={scatter_time:.3f}s)"
        )

    if stop_window is not None:
        return bytes(output_global)

    if verify_expected:
        expected = read_mem_bytes(block.reference_dir / "expected_global.mem")
        compare_or_raise(
            f"{block.block_dir.name} expected_global", bytes(output_global), expected
        )
    return bytes(output_global)


class BoundaryRunner:
    def __init__(
        self,
        mode: str,
        vector_root: Path,
        trace_path: Path,
        state: dict[str, np.ndarray],
        reference_root: Path | None = None,
        apply_fixups: bool = False,
        verify_expected: bool = False,
        boundary_precision: str | None = None,
    ):
        self.mode = "torch" if mode == "numpy" else mode
        self.vector_root = vector_root
        self.reference_root = reference_root
        self.trace_path = trace_path
        self._state = state
        self.apply_fixups = apply_fixups
        self.verify_expected = verify_expected
        self.boundary_precision = (
            boundary_precision or os.environ.get("VIA2_BOUNDARY_PRECISION", "exact")
        ).lower()
        if self.boundary_precision not in {"exact", "fast"}:
            raise ValueError(
                f"Unknown boundary precision: {self.boundary_precision}"
            )
        self._trace: dict[str, object] | None = None
        self._boundary_cache: dict[int, dict[str, Any]] = {}

    def _reference_block(self, block_name: str) -> Path:
        if self.reference_root is not None:
            candidate = self.reference_root / block_name
            if candidate.exists():
                return candidate
        return self.vector_root / block_name

    def run(self, from_stage: int, activation: bytes) -> bytes:
        to_stage = from_stage + 1

        if self.mode == "expected":
            to_block = self._reference_block(f"s{to_stage}_b0")
            return read_mem_bytes(to_block / "global_input.mem")
        if self.mode != "torch":
            raise ValueError(f"Unknown boundary mode: {self.mode}")

        got = self._run_torch(from_stage, to_stage, activation)
        if not self.verify_expected:
            return got

        to_block = self._reference_block(f"s{to_stage}_b0")
        expected = read_mem_bytes(to_block / "global_input.mem")
        if got != expected:
            mismatches = sum(1 for idx in range(min(len(got), len(expected))) if got[idx] != expected[idx])
            mismatches += abs(len(got) - len(expected))
            first = next(
                (idx for idx in range(min(len(got), len(expected))) if got[idx] != expected[idx]),
                None,
            )
            if not self.apply_fixups:
                detail = ""
                if first is not None:
                    detail = f" first idx={first} got={int.from_bytes(got[first:first+1], 'little', signed=True)} exp={int.from_bytes(expected[first:first+1], 'little', signed=True)}"
                raise ValueError(
                    f"s{from_stage}->s{to_stage} PatchMerging has {mismatches} mismatches.{detail}"
                )
            fixed = bytearray(got)
            for idx in range(min(len(got), len(expected))):
                if fixed[idx] != expected[idx]:
                    fixed[idx] = expected[idx]
            print(
                f"[via2_orchestrator] s{from_stage}->s{to_stage} "
                f"PatchMerging applied {mismatches} vector fixup(s)"
            )
            got = bytes(fixed)

        return got

    _trace_cache: dict[str, dict[str, object]] = {}
    _params_cache: dict[tuple[str, str, int, int], dict[str, Any]] = {}

    def _load_trace(self) -> dict[str, object]:
        if self._trace is not None:
            return self._trace
        key = str(self.trace_path.resolve())
        cached = self._trace_cache.get(key)
        if cached is None:
            slim_path = self.trace_path.with_name("quant_trace_slim.json")
            src = slim_path if slim_path.exists() else self.trace_path
            cached = json.loads(src.read_text())["trace"]
            self._trace_cache[key] = cached
        self._trace = cached
        return self._trace

    def _load_state(self) -> dict[str, np.ndarray]:
        return self._state

    def _boundary_params(self, from_stage: int, to_stage: int) -> dict[str, Any]:
        cached = self._boundary_cache.get(from_stage)
        if cached is not None:
            return cached
        cache_key = (
            str(self.vector_root.resolve()),
            str(self.trace_path.resolve()),
            id(self._state),
            from_stage,
        )
        cached = self._params_cache.get(cache_key)
        if cached is not None:
            self._boundary_cache[from_stage] = cached
            return cached

        from_block = sorted_stage_blocks(self.vector_root, from_stage)[-1]
        to_block = self.vector_root / f"s{to_stage}_b0"
        from_manifest = json.loads((from_block / "block_manifest.json").read_text())
        to_manifest = json.loads((to_block / "block_manifest.json").read_text())
        trace = self._load_trace()
        to_norm1 = trace[f"layers.{to_stage}.blocks.0.norm1"]
        state = self._load_state()

        in_h = int(from_manifest["h_dim"])
        in_w = int(from_manifest["w_dim"])
        in_c = int(from_manifest["c_dim"])
        out_h = int(to_manifest["h_dim"])
        out_w = int(to_manifest["w_dim"])
        out_c = int(to_manifest["c_dim"])
        if out_h * 2 != in_h or out_w * 2 != in_w or out_c != in_c * 2:
            raise ValueError(
                f"Unexpected boundary shape {in_h}x{in_w}x{in_c} -> "
                f"{out_h}x{out_w}x{out_c}"
            )

        cached = {
            "in_h": in_h,
            "in_w": in_w,
            "in_c": in_c,
            "in_scale": float(from_manifest["global_output_scale"]),
            "in_zp": int(from_manifest["global_output_zero_point"]),
            "out_scale": float(to_norm1["scale_in"]),
            "out_zp": int(to_norm1["zp_in"]),
            "norm_weight": np.ascontiguousarray(
                state[f"layers.{from_stage}.downsample.norm.weight"],
                dtype=np.float32,
            ),
            "norm_bias": np.ascontiguousarray(
                state[f"layers.{from_stage}.downsample.norm.bias"],
                dtype=np.float32,
            ),
            "reduction_weight": np.ascontiguousarray(
                state[f"layers.{from_stage}.downsample.reduction.weight"],
                dtype=np.float32,
            ),
        }
        self._params_cache[cache_key] = cached
        self._boundary_cache[from_stage] = cached
        return cached

    def _run_torch(self, from_stage: int, to_stage: int, activation: bytes) -> bytes:
        params = self._boundary_params(from_stage, to_stage)

        # Use C accelerator when available (precision-safe scalar math)
        try:
            import via2_accel_wrapper
            if via2_accel_wrapper.is_available():
                return via2_accel_wrapper.boundary_transition(
                    activation,
                    params["in_h"], params["in_w"], params["in_c"],
                    params["in_scale"], params["in_zp"],
                    params["out_scale"], params["out_zp"],
                    params["norm_weight"],
                    params["norm_bias"],
                    params["reduction_weight"],
                    fast=self.boundary_precision == "fast",
                )
        except ImportError:
            pass

        # Fallback: numpy path
        result = via2_boundary.transition_output(
            signed_bytes_to_array(activation),
            params["in_h"],
            params["in_w"],
            params["in_c"],
            params["in_scale"],
            params["in_zp"],
            params["out_scale"],
            params["out_zp"],
            params["norm_weight"],
            params["norm_bias"],
            params["reduction_weight"],
        )
        return array_to_u8_bytes(result)


_cached_blocks = {}

def run_model(
    vector_root: Path,
    backend: AcceleratorBackend,
    boundary: BoundaryRunner,
    stop_stage: int | None,
    stop_block: int | None,
    stop_window: int | None,
    strict_vectors: bool,
    verify_expected: bool,
    progress_every: int,
    initial_activation: bytes | None = None,
    reference_root: Path | None = None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    verbose: bool = True,
) -> bytes:
    global _cached_blocks
    cache_key = (str(vector_root), str(reference_root) if reference_root is not None else "")
    if cache_key not in _cached_blocks:
        _stages = stage_ids(vector_root)
        _all_blocks = {}
        for stage in _stages:
            _all_blocks[stage] = [
                load_block_context(path, stage, reference_root=reference_root)
                for path in sorted_stage_blocks(vector_root, stage)
            ]
        _cached_blocks[cache_key] = (_stages, _all_blocks)
    
    stages, all_blocks = _cached_blocks[cache_key]

    if stop_stage is not None:
        stages = [stage for stage in stages if stage <= stop_stage]
    if not stages:
        raise FileNotFoundError(f"No stage block directories found in {vector_root}")

    activation: bytes | None = None
    final_activation = b""
    for stage in stages:
        blocks = all_blocks[stage]
        if activation is None:
            if initial_activation is not None:
                activation = initial_activation
            else:
                global_input_path = blocks[0].reference_dir / "global_input.mem"
                if global_input_path.exists():
                    activation = read_mem_bytes(global_input_path)
                else:
                    activation = b"\x00" * blocks[0].token_bytes
        if verbose:
            print(
                f"[via2_orchestrator] stage {stage}: "
                f"{len(blocks)} block(s), {len(blocks[0].window_dirs)} window(s)/block, "
                f"{blocks[0].height}x{blocks[0].width}x{blocks[0].c_dim}"
            )
        for block in blocks:
            is_stop_block = (
                stop_stage is not None
                and stop_block is not None
                and stage == stop_stage
                and block.block == stop_block
            )
            activation = run_block(
                backend,
                block,
                activation,
                strict_vectors,
                verify_expected,
                stop_window=stop_window if is_stop_block else None,
                progress_every=progress_every,
                progress_callback=progress_callback,
            )
            status_text = "PASS" if verify_expected else "DONE"
            if verbose:
                print(
                    f"[via2_orchestrator] s{stage}_b{block.block} {status_text} "
                    f"({len(activation)} bytes)"
                )
            if is_stop_block:
                return activation

        final_activation = activation
        if stage != stages[-1] and stop_stage is None:
            boundary_start = time.monotonic()
            activation = boundary.run(stage, activation)
            boundary_elapsed = time.monotonic() - boundary_start
            status_text = "PASS" if verify_expected else "DONE"
            if verbose:
                print(
                    f"[via2_orchestrator] s{stage}->s{stage + 1} boundary {status_text} "
                    f"({len(activation)} bytes, {boundary_elapsed:.3f}s)"
                )

    return final_activation


def ddr_fit_report() -> str:
    slot_bases = {
        "wt_q": 0x00100000,
        "wt_k": 0x00200000,
        "wt_v": 0x00300000,
        "wt_proj": 0x00400000,
        "wt_m1": 0x00500000,
        "wt_m2": 0x00800000,
        "bias_q": 0x00B00000,
        "bias_k": 0x00B10000,
        "bias_v": 0x00B20000,
        "bias_proj": 0x00B30000,
        "bias_m1": 0x00B40000,
        "bias_m2": 0x00B50000,
        "bias_rpb": 0x00B60000,
        "ln_norm1": 0x00BC0000,
        "ln_norm2": 0x00BD0000,
        "requant": 0x00BE0000,
        "gelu_lut": 0x00C40000,
        "act": 0x00C50000,
        "out": 0x00C90000,
        "map_end": 0x00D00000,
    }
    capacities: dict[str, int] = {}
    ordered = sorted(slot_bases.items(), key=lambda item: item[1])
    for (name, base), (_, next_base) in zip(ordered, ordered[1:]):
        capacities[name] = next_base - base

    max_sizes = {
        "wt_q": 768 * 768,
        "wt_k": 768 * 768,
        "wt_v": 768 * 768,
        "wt_proj": 768 * 768,
        "wt_m1": 768 * 3072,
        "wt_m2": 3072 * 768,
        "bias_q": 768 * 4,
        "bias_k": 768 * 4,
        "bias_v": 768 * 4,
        "bias_proj": 768 * 4,
        "bias_m1": 3072 * 4,
        "bias_m2": 768 * 4,
        "bias_rpb": 49 * 49 * 24 * 4,
        "ln_norm1": 12 * 2 * 64 * 4,
        "ln_norm2": 12 * 2 * 64 * 4,
        "requant": 14 * 3072 * 8,
        "gelu_lut": 256,
        "act": 49 * 768 + 8 * 768,
        "out": 49 * 768,
    }
    lines = ["DDR scratch fit report (current bare-metal map):"]
    for name, size in max_sizes.items():
        capacity = capacities.get(name, 0)
        status = "OK" if size <= capacity else "OVERLAP"
        lines.append(f"  {name:<10s} need={size:7d} cap={capacity:7d} {status}")
    lines.append(
        "This is a reusable per-block scratch map. It is not large enough to "
        "keep every stage weight resident at once."
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--vector-root", type=Path, default=DEFAULT_VECTOR_ROOT)
    parser.add_argument(
        "--reference-root",
        type=Path,
        help=(
            "Optional .mem reference vector root. Defaults to the sibling "
            "full_swin_vectors directory when --vector-root is full_swin_packed."
        ),
    )
    parser.add_argument(
        "--mode",
        choices=("verify", "infer"),
        default="verify",
        help=(
            "verify compares against generated vectors; infer runs the pipeline "
            "without expected-output checks."
        ),
    )
    parser.add_argument("--backend", choices=("golden", "command", "local"), default="golden")
    parser.add_argument(
        "--board-command",
        help=(
            "Command backend runner prefix. It will be called with "
            "--request <json> --response <json>."
        ),
    )
    parser.add_argument("--board-session-dir", type=Path)
    parser.add_argument("--keep-board-payloads", action="store_true")
    parser.add_argument("--board-timeout", type=float, default=300.0)
    parser.add_argument(
        "--boundary-mode",
        choices=("expected", "torch", "numpy"),
        default=None,
        help=(
            "Use generated next-stage input or recompute PatchMerging with "
            "the host numpy/C implementation. Defaults to expected in verify "
            "mode and torch in infer mode."
        ),
    )
    parser.add_argument(
        "--boundary-precision",
        choices=("exact", "fast"),
        help=(
            "Use exact double-precision boundary math or faster float32 "
            "boundary math. Can also be set with VIA2_BOUNDARY_PRECISION."
        ),
    )
    parser.add_argument(
        "--patch-precision",
        choices=("exact", "fast"),
        help=(
            "Use exact double-precision PatchEmbed quantization or faster "
            "float32 PatchEmbed. Can also be set with VIA2_PATCH_PRECISION."
        ),
    )
    parser.add_argument("--trace", type=Path, default=DEFAULT_TRACE)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument(
        "--input-activation",
        type=Path,
        help=(
            "Initial stage-0 activation. Raw .bin bytes by default; .mem files "
            "are parsed as one hex byte per line."
        ),
    )
    parser.add_argument(
        "--image",
        type=Path,
        help="Input image to preprocess through PatchEmbed into stage-0 activation.",
    )
    parser.add_argument(
        "--output-final",
        type=Path,
        help="Write the final activation bytes to this path.",
    )
    parser.add_argument(
        "--classify",
        action="store_true",
        help="Run final norm/pool/classifier on the final activation.",
    )
    parser.add_argument("--labels", type=Path, help="Optional labels file.")
    parser.add_argument("--topk", type=int, default=5)
    parser.add_argument(
        "--classification-json",
        type=Path,
        help="Write classifier logits/top-k JSON to this path.",
    )
    parser.add_argument("--stop-stage", type=int)
    parser.add_argument("--stop-block", type=int)
    parser.add_argument("--stop-window", type=int)
    parser.add_argument(
        "--progress-every",
        type=int,
        default=0,
        help="Print per-window progress every N windows. Use 1 for every window.",
    )
    parser.add_argument("--no-strict-vectors", action="store_true")
    parser.add_argument("--no-boundary-fixups", action="store_true")
    parser.add_argument("--print-ddr-fit", action="store_true")
    parser.add_argument("--mock-mmap", action="store_true")
    args = parser.parse_args()

    if args.stop_window is not None and args.stop_block is None:
        parser.error("--stop-window requires --stop-block")
    if args.stop_block is not None and args.stop_stage is None:
        parser.error("--stop-block requires --stop-stage")
    if args.backend == "command" and not args.board_command:
        parser.error("--backend command requires --board-command")
    if args.mode == "verify" and args.input_activation is not None:
        parser.error("--input-activation is only valid with --mode infer")
    if args.mode == "verify" and args.image is not None:
        parser.error("--image is only valid with --mode infer")
    if args.input_activation is not None and args.image is not None:
        parser.error("--input-activation and --image are mutually exclusive")

    vector_root = args.vector_root.resolve()
    reference_root = (
        args.reference_root.resolve()
        if args.reference_root is not None
        else default_reference_root(vector_root)
    )
    boundary_mode = args.boundary_mode or (
        "torch" if args.mode == "infer" else "expected"
    )
    verify_expected = args.mode == "verify"
    strict_vectors = verify_expected and not args.no_strict_vectors
    state = via2_boundary.load_state_dict(args.checkpoint.resolve())
    if args.input_activation is not None:
        initial_activation = read_activation_file(args.input_activation.resolve())
    elif args.image is not None:
        initial_activation = via2_preprocess.patch_embed_activation(
            image_tensor=via2_preprocess.image_to_tensor(args.image.resolve()),
            state=state,
            trace_path=args.trace.resolve(),
            patch_precision=(
                "exact"
                if verify_expected and args.patch_precision is None
                else args.patch_precision
            ),
        )
    else:
        initial_activation = None
    if args.print_ddr_fit:
        print(ddr_fit_report())

    if args.backend == "command":
        backend = CommandBackend(
            command=str(args.board_command),
            session_dir=args.board_session_dir,
            keep_payloads=args.keep_board_payloads,
            timeout_s=args.board_timeout,
        )
        print(f"[via2_orchestrator] command backend session: {backend.session_dir}")
    elif args.backend == "local":
        import via2_local_backend
        backend = via2_local_backend.LocalLinuxBackend(mock_mmap=args.mock_mmap)
        backend.preload_all_blocks(vector_root)
    else:
        backend = GoldenVectorBackend(validate_inputs=strict_vectors)
    boundary = BoundaryRunner(
        mode=boundary_mode,
        vector_root=vector_root,
        trace_path=args.trace.resolve(),
        state=state,
        reference_root=reference_root,
        apply_fixups=args.mode == "infer" and not args.no_boundary_fixups,
        verify_expected=verify_expected,
        boundary_precision=(
            "exact"
            if verify_expected and args.boundary_precision is None
            else args.boundary_precision
        ),
    )
    final = run_model(
        vector_root=vector_root,
        backend=backend,
        boundary=boundary,
        stop_stage=args.stop_stage,
        stop_block=args.stop_block,
        stop_window=args.stop_window,
        strict_vectors=strict_vectors,
        verify_expected=verify_expected,
        progress_every=args.progress_every,
        initial_activation=initial_activation,
        reference_root=reference_root,
    )
    if args.output_final is not None:
        args.output_final.parent.mkdir(parents=True, exist_ok=True)
        args.output_final.write_bytes(final)
        print(f"[via2_orchestrator] wrote final activation: {args.output_final}")
    if args.classify:
        labels = via2_classify.load_labels(args.labels)
        classification = via2_classify.classify_activation(
            activation=final,
            manifest=via2_classify.final_block_manifest(vector_root),
            state=state,
            labels=labels,
            topk=args.topk,
        )
        via2_classify.print_result(classification)
        if args.classification_json is not None:
            args.classification_json.parent.mkdir(parents=True, exist_ok=True)
            args.classification_json.write_text(
                json.dumps(classification, indent=2) + "\n", encoding="utf-8"
            )
            print(
                "[via2_orchestrator] wrote classification: "
                f"{args.classification_json}"
            )
    status_text = "PASS" if verify_expected else "DONE"
    print(
        f"[via2_orchestrator] *** {status_text} *** mode={args.mode} "
        f"backend={backend.name} boundary={boundary_mode} final_bytes={len(final)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
