#!/usr/bin/env python3
"""via2_accel_wrapper.py — Python ctypes wrapper for the NEON C accelerator.

Falls back to numpy if the .so isn't available, so everything works
on any platform, just slower without the C library.
"""

from __future__ import annotations

import ctypes
import os
import numpy as np
from pathlib import Path
from typing import Optional

_lib: Optional[ctypes.CDLL] = None
_available = False
_load_error: OSError | None = None
_has_fast_boundary = False
_has_fast_patch_embed = False

# Try to load the shared library from the same directory as this script
_so_path = Path(__file__).resolve().parent / "via2_accel.so"
if "OMP_NUM_THREADS" not in os.environ:
    os.environ["OMP_NUM_THREADS"] = os.environ.get("VIA2_ACCEL_THREADS", "2")
try:
    _lib = ctypes.CDLL(str(_so_path))

    # --- preprocess_image ---
    _lib.via2_preprocess_image.restype = ctypes.c_int
    _lib.via2_preprocess_image.argtypes = [
        ctypes.c_char_p,    # filepath
        ctypes.c_int,       # target_size
        ctypes.c_float,     # mean_r
        ctypes.c_float,     # mean_g
        ctypes.c_float,     # mean_b
        ctypes.c_float,     # std_r
        ctypes.c_float,     # std_g
        ctypes.c_float,     # std_b
        ctypes.c_void_p,    # out_tensor (float*)
    ]

    # --- boundary_transition ---
    _lib.via2_boundary_transition.restype = None
    _lib.via2_boundary_transition.argtypes = [
        ctypes.c_void_p,    # input (uint8*)
        ctypes.c_int,       # in_h
        ctypes.c_int,       # in_w
        ctypes.c_int,       # in_c
        ctypes.c_float,     # in_scale
        ctypes.c_int,       # in_zp
        ctypes.c_float,     # out_scale
        ctypes.c_int,       # out_zp
        ctypes.c_void_p,    # norm_weight (float*)
        ctypes.c_void_p,    # norm_bias (float*)
        ctypes.c_void_p,    # reduction_weight (float*)
        ctypes.c_void_p,    # output (uint8*)
    ]
    try:
        _lib.via2_boundary_transition_fast.restype = None
        _lib.via2_boundary_transition_fast.argtypes = _lib.via2_boundary_transition.argtypes
        _has_fast_boundary = True
    except AttributeError:
        _has_fast_boundary = False

    # --- patch_embed ---
    _lib.via2_patch_embed.restype = None
    _lib.via2_patch_embed.argtypes = [
        ctypes.c_void_p,    # image (float*)
        ctypes.c_int,       # img_h
        ctypes.c_int,       # img_w
        ctypes.c_int,       # c_in
        ctypes.c_int,       # patch_size
        ctypes.c_int,       # embed_dim
        ctypes.c_void_p,    # weight (float*)
        ctypes.c_void_p,    # bias (float*)
        ctypes.c_void_p,    # norm_weight (float*)
        ctypes.c_void_p,    # norm_bias (float*)
        ctypes.c_float,     # scale
        ctypes.c_int,       # zp
        ctypes.c_void_p,    # output (uint8*)
    ]
    try:
        _lib.via2_patch_embed_fast.restype = None
        _lib.via2_patch_embed_fast.argtypes = _lib.via2_patch_embed.argtypes
        _has_fast_patch_embed = True
    except AttributeError:
        _has_fast_patch_embed = False

    # --- prepare_fmib ---
    _lib.via2_prepare_fmib.restype = None
    _lib.via2_prepare_fmib.argtypes = [
        ctypes.c_void_p,    # global_act (uint8*)
        ctypes.c_void_p,    # indices (int*)
        ctypes.c_int,       # m_dim
        ctypes.c_int,       # c_dim
        ctypes.c_int,       # sa_dim
        ctypes.c_void_p,    # fmib_out (uint8*)
    ]

    # --- scatter_output ---
    _lib.via2_scatter_output.restype = None
    _lib.via2_scatter_output.argtypes = [
        ctypes.c_void_p,    # global_out (uint8*)
        ctypes.c_void_p,    # window_out (uint8*)
        ctypes.c_void_p,    # indices (int*)
        ctypes.c_int,       # m_dim
        ctypes.c_int,       # c_dim
    ]

    # --- run_fpga ---
    _lib.via2_run_fpga.restype = ctypes.c_uint32
    _lib.via2_run_fpga.argtypes = [ctypes.c_void_p, ctypes.c_uint32]

    # --- run_local_block ---
    try:
        _lib.via2_run_local_block.restype = ctypes.c_uint32
        _lib.via2_run_local_block.argtypes = [
            ctypes.c_void_p,    # uio mmap
            ctypes.c_void_p,    # ddr mmap
            ctypes.c_void_p,    # global input
            ctypes.c_void_p,    # global output
            ctypes.c_void_p,    # indices flat
            ctypes.c_void_p,    # window offsets
            ctypes.c_void_p,    # window lengths
            ctypes.c_void_p,    # config words flat
            ctypes.c_int,       # num_windows
            ctypes.c_int,       # c_dim
            ctypes.c_int,       # sa_dim
            ctypes.c_uint32,    # timeout_us per window
            ctypes.c_void_p,    # timing_us[4]
            ctypes.c_void_p,    # failed_window[1]
        ]
    except AttributeError:
        pass

    _available = True
    print("[via2_accel] NEON C accelerator loaded")
except OSError as exc:
    _available = False
    _load_error = exc
    print(f"[via2_accel] C accelerator unavailable: {exc}")


def is_available() -> bool:
    return _available


def _ptr(arr: np.ndarray):
    """Get a ctypes pointer from a numpy array."""
    return arr.ctypes.data_as(ctypes.c_void_p)


def preprocess_image(
    filepath: Path | str,
    target_size: int = 224,
    mean: tuple[float, float, float] = (0.4914, 0.4822, 0.4465),
    std: tuple[float, float, float] = (0.2470, 0.2435, 0.2616),
) -> np.ndarray:
    """Preprocess image entirely in C (decode, crop, resize, normalize)."""
    out = np.empty((3, target_size, target_size), dtype=np.float32)
    path_bytes = str(filepath).encode('utf-8')
    ret = _lib.via2_preprocess_image(
        path_bytes, target_size,
        mean[0], mean[1], mean[2],
        std[0], std[1], std[2],
        _ptr(out)
    )
    if ret != 0:
        raise ValueError(f"C accelerator failed to load image: {filepath}")
    # We add the batch dimension here to match (1, 3, 224, 224)
    return out[np.newaxis, ...]


def boundary_transition(
    input_bytes: bytes,
    in_h: int, in_w: int, in_c: int,
    in_scale: float, in_zp: int,
    out_scale: float, out_zp: int,
    norm_weight: np.ndarray,
    norm_bias: np.ndarray,
    reduction_weight: np.ndarray,
    fast: bool = False,
) -> bytes:
    """Run boundary transition via C+NEON. Returns unsigned bytes."""
    out_h, out_w, out_c = in_h // 2, in_w // 2, in_c * 2

    inp = np.frombuffer(input_bytes, dtype=np.uint8)
    nw = np.ascontiguousarray(norm_weight, dtype=np.float32)
    nb = np.ascontiguousarray(norm_bias, dtype=np.float32)
    rw = np.ascontiguousarray(reduction_weight, dtype=np.float32)
    out = np.empty(out_h * out_w * out_c, dtype=np.uint8)

    fn = (
        _lib.via2_boundary_transition_fast
        if fast and _has_fast_boundary
        else _lib.via2_boundary_transition
    )
    fn(
        _ptr(inp), in_h, in_w, in_c,
        in_scale, in_zp, out_scale, out_zp,
        _ptr(nw), _ptr(nb), _ptr(rw),
        _ptr(out),
    )
    return out.tobytes()


def patch_embed(
    image: np.ndarray,
    weight: np.ndarray,
    bias: np.ndarray,
    norm_weight: np.ndarray,
    norm_bias: np.ndarray,
    scale: float, zp: int,
    patch_size: int = 4,
    embed_dim: int = 96,
    fast: bool = False,
) -> bytes:
    """Run PatchEmbed via C+NEON. Returns unsigned bytes."""
    # image is (1, C, H, W) or (C, H, W)
    if image.ndim == 4:
        image = image[0]
    c_in, img_h, img_w = image.shape

    img = np.ascontiguousarray(image, dtype=np.float32)
    w = np.ascontiguousarray(weight.reshape(embed_dim, -1), dtype=np.float32)
    b = np.ascontiguousarray(bias, dtype=np.float32)
    nw = np.ascontiguousarray(norm_weight, dtype=np.float32)
    nb = np.ascontiguousarray(norm_bias, dtype=np.float32)

    h_out = img_h // patch_size
    w_out = img_w // patch_size
    out = np.empty(h_out * w_out * embed_dim, dtype=np.uint8)

    fn = (
        _lib.via2_patch_embed_fast
        if fast and _has_fast_patch_embed
        else _lib.via2_patch_embed
    )
    fn(
        _ptr(img), img_h, img_w, c_in,
        patch_size, embed_dim,
        _ptr(w), _ptr(b), _ptr(nw), _ptr(nb),
        scale, zp,
        _ptr(out),
    )
    return out.tobytes()


def prepare_fmib(
    global_act: np.ndarray,
    indices: np.ndarray,
    c_dim: int,
    sa_dim: int = 16,
) -> bytes:
    """Prepare FMIB for a single window via C. Returns bytes."""
    m_dim = len(indices)
    m_tiles = (m_dim + sa_dim - 1) // sa_dim
    idx = np.ascontiguousarray(indices, dtype=np.int32)
    out = np.empty(c_dim * m_tiles * sa_dim, dtype=np.uint8)

    _lib.via2_prepare_fmib(
        _ptr(global_act), _ptr(idx),
        m_dim, c_dim, sa_dim,
        _ptr(out),
    )
    return out.tobytes()


def scatter_output(
    global_out: np.ndarray,
    window_out: bytes,
    indices: np.ndarray,
    c_dim: int,
) -> None:
    """Scatter window output into global activation array via C."""
    m_dim = len(indices)
    wout = np.frombuffer(window_out, dtype=np.uint8)
    idx = np.ascontiguousarray(indices, dtype=np.int32)

    _lib.via2_scatter_output(
        _ptr(global_out), _ptr(wout), _ptr(idx),
        m_dim, c_dim,
    )

def _buffer_ptr(buf) -> ctypes.c_void_p:
    return ctypes.c_void_p(ctypes.addressof(ctypes.c_uint8.from_buffer(buf)))


def run_fpga(uio_mmap, timeout_s: float = 10.0) -> int:
    """Run FPGA by polling C function to release the GIL. 
    `uio_mmap` must be an mmap.mmap object."""
    # Obtain raw memory pointer from the mmap object
    timeout_us = max(1, int(timeout_s * 1_000_000))
    return int(_lib.via2_run_fpga(_buffer_ptr(uio_mmap), timeout_us))


def has_local_block_runner() -> bool:
    return bool(_available and hasattr(_lib, "via2_run_local_block"))


def run_local_block(
    uio_mmap,
    ddr_mmap,
    global_input: np.ndarray,
    global_output: np.ndarray,
    indices_flat: np.ndarray,
    window_offsets: np.ndarray,
    window_lengths: np.ndarray,
    config_words: np.ndarray,
    c_dim: int,
    sa_dim: int,
    timeout_s: float = 10.0,
) -> tuple[int, int, np.ndarray]:
    if not has_local_block_runner():
        raise RuntimeError("via2_run_local_block is not available in via2_accel.so")

    inp = np.ascontiguousarray(global_input, dtype=np.uint8)
    out = np.ascontiguousarray(global_output, dtype=np.uint8)
    idx = np.ascontiguousarray(indices_flat, dtype=np.int32)
    offsets = np.ascontiguousarray(window_offsets, dtype=np.int32)
    lengths = np.ascontiguousarray(window_lengths, dtype=np.int32)
    cfg = np.ascontiguousarray(config_words, dtype=np.uint32).reshape(-1, 64)
    timing_us = np.zeros(4, dtype=np.uint64)
    failed_window = np.array([-1], dtype=np.int32)
    timeout_us = max(1, int(timeout_s * 1_000_000))

    status = int(
        _lib.via2_run_local_block(
            _buffer_ptr(uio_mmap),
            _buffer_ptr(ddr_mmap),
            _ptr(inp),
            _ptr(out),
            _ptr(idx),
            _ptr(offsets),
            _ptr(lengths),
            _ptr(cfg),
            int(cfg.shape[0]),
            int(c_dim),
            int(sa_dim),
            timeout_us,
            _ptr(timing_us),
            _ptr(failed_window),
        )
    )
    if out.ctypes.data != global_output.ctypes.data:
        global_output[:] = out
    return status, int(failed_window[0]), timing_us
