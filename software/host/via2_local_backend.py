import struct
import json
import mmap
import os
import time
from pathlib import Path
from dataclasses import dataclass
from typing import Any, Tuple

import numpy as np

from via2_orchestrator import SA_DIM, BlockContext, WindowJob, AcceleratorBackend
import via2_payload_pack as payload_pack

# Memory Map Constants
VIA2_DDR_BASE = 0x1E000000
VIA2_DDR_MAP_END = VIA2_DDR_BASE + 0x00D00000
VIA2_DDR_MAP_SIZE = VIA2_DDR_MAP_END - VIA2_DDR_BASE

VIA2_CTRL_BASE = 0x43C00000

VIA2_DDR_OFFSETS = {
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
}

# AXI-Lite Register Offsets
VIA2_REG_CTRL = 0x00
VIA2_REG_STATUS = 0x04
VIA2_REG_M_DIM = 0x08
VIA2_REG_C_DIM = 0x0C
VIA2_REG_C_MLP_DIM = 0x10
VIA2_REG_NUM_HEADS = 0x14
VIA2_REG_HEAD_DIM = 0x18
VIA2_REG_USE_RELU = 0x1C
VIA2_REG_DRAM_REQUANT = 0x20
VIA2_REG_GELU_Q_SCALE = 0x24
VIA2_REG_DRAM_ACT = 0x34
VIA2_REG_DRAM_OUT = 0x40
VIA2_REG_LN_NUM_CHUNKS = 0x44
VIA2_REG_LN_CFG = 0x48
VIA2_REG_AM_LAST_ROW_WIN = 0x5C
VIA2_REG_AM_LAST_COL_WIN = 0x60
VIA2_REG_DRAM_WT_Q = 0x64
VIA2_REG_DRAM_WT_K = 0x68
VIA2_REG_DRAM_WT_V = 0x6C
VIA2_REG_DRAM_WT_PROJ = 0x70
VIA2_REG_DRAM_WT_M1 = 0x74
VIA2_REG_DRAM_WT_M2 = 0x78
VIA2_REG_DRAM_BIAS_Q = 0x7C
VIA2_REG_DRAM_BIAS_K = 0x80
VIA2_REG_DRAM_BIAS_V = 0x84
VIA2_REG_DRAM_BIAS_M1 = 0x88
VIA2_REG_DRAM_BIAS_M2 = 0x8C
VIA2_REG_DRAM_LN_NORM1 = 0x90
VIA2_REG_DRAM_LN_NORM2 = 0x94
VIA2_REG_USE_SHIFT_WIN = 0x98
VIA2_REG_SOFTMAX_SCALE_M = 0x9C
VIA2_REG_SOFTMAX_SCALE_SHIFT = 0xA0
VIA2_REG_NEW_BLOCK = 0xA4
VIA2_REG_RESIDUAL_SEL = 0xA8
VIA2_REG_RESIDUAL_A_MULT = 0xAC
VIA2_REG_RESIDUAL_A_CFG = 0xB0
VIA2_REG_RESIDUAL_B_MULT = 0xB4
VIA2_REG_RESIDUAL_B_CFG = 0xB8
VIA2_REG_RESIDUAL_OUT_CFG = 0xBC
VIA2_REG_LN2_CFG = 0xC0
VIA2_REG_DRAM_BIAS_PROJ = 0xC4
VIA2_REG_DRAM_BIAS_RPB = 0xC8
VIA2_REG_DRAM_GELU_LUT = 0xCC

VIA2_CTRL_START = 1 << 0
VIA2_CTRL_ERR_CLR = 1 << 2
VIA2_STATUS_DONE = 1 << 1

class LocalLinuxBackend(AcceleratorBackend):
    name = "local"

    def __init__(self, mock_mmap: bool = False, quiet: bool = False) -> None:
        self.mock_mmap = mock_mmap
        self.quiet = quiet
        self.current_block: BlockContext | None = None
        self.residual_arrays: list[dict[str, Any]] = []
        self._last_config_block: str | None = None
        self._dram_ptrs_configured = False
        self._fast_plan_cache: dict[
            tuple[str, int, int],
            tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
        ] = {}
        self.full_axi_config = os.environ.get("VIA2_FULL_AXI_CONFIG", "").lower() in {
            "1",
            "true",
            "yes",
            "on",
        }
        self.python_fpga_poll = os.environ.get("VIA2_PYTHON_FPGA_POLL", "").lower() in {
            "1",
            "true",
            "yes",
            "on",
        }

        if self.mock_mmap:
            if not self.quiet:
                print("[via2_local_backend] Using mock mmaps (RAM arrays)")
            self.uio_mem = bytearray(4096)
            self.ddr_mem = bytearray(VIA2_DDR_MAP_SIZE)
        else:
            if not self.quiet:
                print(f"[via2_local_backend] Mapping AXI-Lite at 0x{VIA2_CTRL_BASE:08X} and DDR at 0x{VIA2_DDR_BASE:08X} via /dev/mem")
            mem_fd = os.open("/dev/mem", os.O_RDWR | os.O_SYNC)
            
            self.uio_mem = mmap.mmap(mem_fd, 4096, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE, offset=VIA2_CTRL_BASE)
            self.ddr_mem = mmap.mmap(mem_fd, VIA2_DDR_MAP_SIZE, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE, offset=VIA2_DDR_BASE)
            
            os.close(mem_fd)

    def _write_uio(self, offset: int, value: int) -> None:
        struct.pack_into("<I", self.uio_mem, offset, value)

    def _read_uio(self, offset: int) -> int:
        return struct.unpack_from("<I", self.uio_mem, offset)[0]

    def _ensure_timing(self) -> None:
        if not hasattr(self, '_t_ddr_write'):
            self.reset_timing()

    def reset_timing(self) -> None:
        """Reset accumulated hardware phase timings for one inference pass."""
        self._t_ddr_write = 0.0
        self._t_axi_config = 0.0
        self._t_fpga_compute = 0.0
        self._t_ddr_read = 0.0
        self._n_windows = 0

    def _program_block_config(self, block_name: str, w: tuple[int, ...] | list[int]) -> None:
        self._write_uio(VIA2_REG_M_DIM, w[2])
        self._write_uio(VIA2_REG_C_DIM, w[3])
        self._write_uio(VIA2_REG_C_MLP_DIM, w[4])
        self._write_uio(VIA2_REG_NUM_HEADS, w[5])
        self._write_uio(VIA2_REG_HEAD_DIM, w[6])
        self._write_uio(VIA2_REG_USE_RELU, w[7])
        self._write_uio(VIA2_REG_GELU_Q_SCALE, w[9])
        self._write_uio(VIA2_REG_LN_NUM_CHUNKS, w[17])
        self._write_uio(VIA2_REG_LN_CFG, w[18])
        self._write_uio(VIA2_REG_LN2_CFG, w[48])
        self._write_uio(VIA2_REG_USE_SHIFT_WIN, w[38])
        self._write_uio(VIA2_REG_SOFTMAX_SCALE_M, w[39])
        self._write_uio(VIA2_REG_SOFTMAX_SCALE_SHIFT, w[40])

        for slot_idx in range(2):
            r = self.residual_arrays[slot_idx] if slot_idx < len(self.residual_arrays) else {}
            self._write_uio(VIA2_REG_RESIDUAL_SEL, slot_idx & 1)
            self._write_uio(VIA2_REG_RESIDUAL_A_MULT, int(r.get("a_multiplier", 0)))
            self._write_uio(
                VIA2_REG_RESIDUAL_A_CFG,
                (int(r.get("a_zero_point", 0)) << 8) | int(r.get("a_shift", 0)),
            )
            self._write_uio(VIA2_REG_RESIDUAL_B_MULT, int(r.get("b_multiplier", 0)))
            self._write_uio(
                VIA2_REG_RESIDUAL_B_CFG,
                (int(r.get("b_zero_point", 0)) << 8) | int(r.get("b_shift", 0)),
            )
            self._write_uio(
                VIA2_REG_RESIDUAL_OUT_CFG,
                ((int(r.get("enable", 0)) & 1) << 31)
                | int(r.get("out_zero_point", 0)),
            )

        if self.full_axi_config or not self._dram_ptrs_configured:
            for name, off in VIA2_DDR_OFFSETS.items():
                reg_name = f"VIA2_REG_DRAM_{name.upper()}"
                if reg_name in globals():
                    self._write_uio(globals()[reg_name], VIA2_DDR_BASE + off)
            self._dram_ptrs_configured = True

        self._last_config_block = block_name

    def preload_all_blocks(self, vector_root: Path) -> None:
        """Read all blocks' packed binaries + config words from disk into RAM.
        
        This avoids repeated SD card reads during inference. Total ~30 MB for
        12 blocks + 170 config files, easily fits in the 512 MB RAM.
        """
        import re
        t0 = time.time()
        self._block_cache: dict[str, dict[str, bytes]] = {}
        self._residual_cache: dict[str, list[dict[str, Any]]] = {}
        self._config_cache: dict[str, list[list[int]]] = {}
        total_bytes = 0
        
        block_dirs = sorted(
            [d for d in vector_root.iterdir() if d.is_dir() and re.match(r"s\d+_b\d+", d.name)],
            key=lambda p: p.name,
        )
        for block_dir in block_dirs:
            packed_dir = block_dir / "packed"
            if not packed_dir.exists():
                continue
            blobs: dict[str, bytes] = {}
            for ddr_slot in VIA2_DDR_OFFSETS:
                bin_path = packed_dir / f"{ddr_slot}.bin"
                if bin_path.exists():
                    blobs[ddr_slot] = bin_path.read_bytes()
                    total_bytes += len(blobs[ddr_slot])
            self._block_cache[block_dir.name] = blobs
            
            residual_path = packed_dir / "residual.json"
            if residual_path.exists():
                self._residual_cache[block_dir.name] = json.loads(residual_path.read_text())

            # Preload per-window config words
            configs: list[list[int]] = []
            for window_dir in sorted(block_dir.iterdir()):
                if not window_dir.is_dir() or not window_dir.name.startswith("w"):
                    continue
                bin_path = window_dir / "config_words.bin"
                if bin_path.exists():
                    raw = bin_path.read_bytes()
                    configs.append(list(struct.unpack(f"<{len(raw)//4}I", raw))[:64])
            if configs:
                self._config_cache[block_dir.name] = configs

        elapsed = time.time() - t0
        if not self.quiet:
            print(
                f"[via2_local_backend] Preloaded {len(self._block_cache)} blocks "
                f"({total_bytes / 1024 / 1024:.1f} MB) in {elapsed:.2f}s"
            )

    def get_cached_config(self, block_name: str, window_index: int) -> list[int] | None:
        """Return cached config words for a window, or None if not cached."""
        if hasattr(self, '_config_cache') and block_name in self._config_cache:
            configs = self._config_cache[block_name]
            if window_index < len(configs):
                return configs[window_index]
        return None

    def load_block(self, block: BlockContext) -> None:
        self.current_block = block
        block_name = block.block_dir.name

        # Fast path: use preloaded RAM cache (no SD card I/O)
        if hasattr(self, '_block_cache') and block_name in self._block_cache:
            t0 = time.time()
            for ddr_slot, data in self._block_cache[block_name].items():
                offset = VIA2_DDR_OFFSETS[ddr_slot]
                self.ddr_mem[offset:offset + len(data)] = data
            self.residual_arrays = self._residual_cache.get(block_name, [])
            elapsed = time.time() - t0
            if not self.quiet:
                print(f"[via2_local_backend] Loaded {block_name} from cache ({elapsed:.3f}s)")
            return

        # Fallback: read from disk
        packed_dir = block.block_dir / "packed"
        if packed_dir.exists():
            t0 = time.time()
            for ddr_slot, offset in VIA2_DDR_OFFSETS.items():
                bin_path = packed_dir / f"{ddr_slot}.bin"
                if bin_path.exists():
                    data = bin_path.read_bytes()
                    self.ddr_mem[offset:offset + len(data)] = data
            residual_path = packed_dir / "residual.json"
            self.residual_arrays = (
                json.loads(residual_path.read_text()) if residual_path.exists() else []
            )
            elapsed = time.time() - t0
            if not self.quiet:
                print(f"[via2_local_backend] Loaded packed binaries for {block_name} ({elapsed:.3f}s)")
        else:
            payload = payload_pack.pack_payload(block.window_dirs[0], new_block=1)
            self.residual_arrays = payload_pack.residual_slots(payload.residual_arrays)
            for blob in payload.iter_blobs(include_shared=True):
                if blob.group != "shared":
                    continue
                if blob.ddr_slot not in VIA2_DDR_OFFSETS:
                    continue
                offset = VIA2_DDR_OFFSETS[blob.ddr_slot]
                self.ddr_mem[offset:offset + len(blob.data)] = blob.data

    def run_block_fast(
        self,
        block: BlockContext,
        input_global: bytes,
        indices_by_window: list[np.ndarray],
        config_words_by_window: list[tuple[int, ...]],
    ) -> bytes | None:
        """Run all windows of a loaded block in C, bypassing per-window Python."""
        if (
            self.mock_mmap
            or self.python_fpga_poll
            or self.full_axi_config
            or os.environ.get("VIA2_FAST_LOCAL_BLOCK", "1").lower() in {"0", "false", "no", "off"}
        ):
            return None

        try:
            import via2_accel_wrapper
        except ImportError:
            return None
        if not (
            via2_accel_wrapper.is_available()
            and via2_accel_wrapper.has_local_block_runner()
        ):
            return None

        if not indices_by_window:
            return bytes(block.token_bytes)

        self._ensure_timing()
        block_name = block.block_dir.name
        t_cfg0 = time.time()
        if self._last_config_block != block_name:
            self._program_block_config(block_name, config_words_by_window[0])
        t_cfg1 = time.time()

        plan_key = (block_name, len(indices_by_window), block.c_dim)
        cached_plan = self._fast_plan_cache.get(plan_key)
        if cached_plan is None:
            lengths = np.asarray([len(idx) for idx in indices_by_window], dtype=np.int32)
            offsets = np.empty(len(indices_by_window), dtype=np.int32)
            cursor = 0
            flat_parts = []
            for i, idx in enumerate(indices_by_window):
                idx_arr = np.ascontiguousarray(idx, dtype=np.int32)
                offsets[i] = cursor
                cursor += int(idx_arr.size)
                flat_parts.append(idx_arr)
            indices_flat = (
                np.concatenate(flat_parts).astype(np.int32, copy=False)
                if flat_parts
                else np.empty(0, dtype=np.int32)
            )
            configs = np.asarray(config_words_by_window, dtype=np.uint32).reshape(-1, 64)
            cached_plan = (indices_flat, offsets, lengths, configs)
            self._fast_plan_cache[plan_key] = cached_plan
        indices_flat, offsets, lengths, configs = cached_plan
        input_arr = np.frombuffer(input_global, dtype=np.uint8)
        output_arr = np.empty(block.token_bytes, dtype=np.uint8)

        status, failed_window, timing_us = via2_accel_wrapper.run_local_block(
            self.uio_mem,
            self.ddr_mem,
            input_arr,
            output_arr,
            indices_flat,
            offsets,
            lengths,
            configs,
            block.c_dim,
            SA_DIM,
            timeout_s=10.0,
        )
        if not (status & VIA2_STATUS_DONE):
            ctrl = self._read_uio(VIA2_REG_CTRL)
            raise TimeoutError(
                f"FPGA timeout in block fast path window {failed_window} "
                f"(STATUS=0x{status:08X}, CTRL=0x{ctrl:08X})"
            )

        self._t_ddr_write += float(timing_us[0]) / 1_000_000.0
        self._t_axi_config += (t_cfg1 - t_cfg0) + float(timing_us[1]) / 1_000_000.0
        self._t_fpga_compute += float(timing_us[2]) / 1_000_000.0
        self._t_ddr_read += float(timing_us[3]) / 1_000_000.0
        self._n_windows += len(indices_by_window)
        return output_arr.tobytes()

    def run_window(self, job: WindowJob) -> bytes:
        if self.current_block is None:
            raise RuntimeError("run_window called before load_block")

        self._ensure_timing()

        # Phase 1: DDR write (FMIB input data)
        t0 = time.time()
        act_off = VIA2_DDR_OFFSETS["act"]
        self.ddr_mem[act_off:act_off+len(job.fmib_x_col)] = job.fmib_x_col
        t1 = time.time()
        self._t_ddr_write += t1 - t0
        
        # Phase 2: AXI-Lite config writes. The default fast path writes block-
        # scoped registers once and only per-window edge/new-block flags each
        # run. Set VIA2_FULL_AXI_CONFIG=1 to debug with the bare-metal sequence.
        w = job.config_words
        block_name = job.block.block_dir.name
        write_block_config = self.full_axi_config or self._last_config_block != block_name
        if write_block_config:
            self._program_block_config(block_name, w)

        self._write_uio(VIA2_REG_AM_LAST_ROW_WIN, w[23])
        self._write_uio(VIA2_REG_AM_LAST_COL_WIN, w[24])
        self._write_uio(VIA2_REG_NEW_BLOCK, job.new_block)

        t2 = time.time()
        self._t_axi_config += t2 - t1

        # Phase 3: FPGA start → done
        if not self.mock_mmap:
            import via2_accel_wrapper
            if via2_accel_wrapper._available and not self.python_fpga_poll:
                status = via2_accel_wrapper.run_fpga(self.uio_mem)
                if not (status & VIA2_STATUS_DONE):
                    ctrl = self._read_uio(VIA2_REG_CTRL)
                    raise TimeoutError(
                        f"FPGA timeout (STATUS=0x{status:08X}, CTRL=0x{ctrl:08X})"
                    )
            else:
                self._write_uio(VIA2_REG_CTRL, VIA2_CTRL_ERR_CLR)
                self._write_uio(VIA2_REG_CTRL, VIA2_CTRL_START)
                start_time = time.time()
                while True:
                    status = self._read_uio(VIA2_REG_STATUS)
                    if status & VIA2_STATUS_DONE:
                        break
                    if time.time() - start_time > 10.0:
                        ctrl = self._read_uio(VIA2_REG_CTRL)
                        raise TimeoutError(
                            f"FPGA timeout (STATUS=0x{status:08X}, CTRL=0x{ctrl:08X})"
                        )
                    time.sleep(0.001)
        else:
            self._write_uio(VIA2_REG_CTRL, VIA2_CTRL_ERR_CLR)
            self._write_uio(VIA2_REG_CTRL, VIA2_CTRL_START)
        t3 = time.time()
        self._t_fpga_compute += t3 - t2
        
        # Phase 4: DDR read output
        out_off = VIA2_DDR_OFFSETS["out"]
        output = bytes(self.ddr_mem[out_off:out_off+job.output_bytes])
        t4 = time.time()
        self._t_ddr_read += t4 - t3
        
        # Clear done/error for next window
        self._write_uio(VIA2_REG_CTRL, VIA2_CTRL_ERR_CLR)

        self._n_windows += 1
        return output

    def print_timing_summary(self) -> None:
        """Print accumulated per-phase timing breakdown."""
        if self.quiet:
            return
        if not hasattr(self, '_n_windows') or self._n_windows == 0:
            return
        n = self._n_windows
        total = self._t_ddr_write + self._t_axi_config + self._t_fpga_compute + self._t_ddr_read
        print(
            f"[via2_local_backend] {n} windows timing breakdown:\n"
            f"  DDR write:    {self._t_ddr_write:.3f}s ({self._t_ddr_write/n*1000:.1f}ms/win)\n"
            f"  AXI config:   {self._t_axi_config:.3f}s ({self._t_axi_config/n*1000:.1f}ms/win)\n"
            f"  FPGA compute: {self._t_fpga_compute:.3f}s ({self._t_fpga_compute/n*1000:.1f}ms/win)\n"
            f"  DDR read:     {self._t_ddr_read:.3f}s ({self._t_ddr_read/n*1000:.1f}ms/win)\n"
            f"  HW total:     {total:.3f}s ({total/n*1000:.1f}ms/win)"
        )
