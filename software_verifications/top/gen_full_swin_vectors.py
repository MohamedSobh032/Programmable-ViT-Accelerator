#!/usr/bin/env python3
"""Generate full Swin-Tiny vectors for the top-level RTL scheduler."""

from __future__ import annotations

import argparse
import json
import math
import pickle
import random
import re
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

package_root = Path(__file__).resolve().parents[2] / "software" / "modeling"
sys.path.insert(0, str(package_root.resolve()))

# ---------------------------------------------------------------------------
# quantized_swin package imports  (replaces the old notebook-runtime exec hack)
# ---------------------------------------------------------------------------
from quantized_swin.config import (
    CALIB_BATCHES,
    CHECKPOINT_PATH,
    DEVICE,
    NUM_CLASSES,
    SEED,
)
from quantized_swin.models.swin_model import build_swin_tiny, replace_swin_blocks
from quantized_swin.pipeline.data import get_cifar10_loaders

# ---------------------------------------------------------------------------
# Path constants
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[2]
TOP_DIR   = Path(__file__).resolve().parent

# The SW_SIM_DIR is still referenced for the default trace path and the
# CIFAR-10 data directory so that relative layout assumptions are preserved.
SW_SIM_DIR    = REPO_ROOT / "software" / "modeling"
DEFAULT_TRACE = SW_SIM_DIR / "quant_trace.pkl"
DEFAULT_OUT_DIR = TOP_DIR / "full_swin_vectors"

# ---------------------------------------------------------------------------
# Quantization / architecture constants
# ---------------------------------------------------------------------------
WINDOW_SIZE          = 7
SHIFT_SIZE           = 3
PHASE_COUNT          = 16
MAX_REQUANT_CHANNELS = 3072
SOFTMAX_INPUT_RANGE  = 12.0

P_QKV_Q      = 1
P_QKV_K      = 2
P_QKV_V      = 3
P_S          = 4
P_V          = 6
P_PROJ       = 7
P_MLP_GEMM1  = 9
P_MLP_GEMM2  = 11

BLOCK_NAME_RE = re.compile(r"layers\.(\d+)\.blocks\.(\d+)\.")

# ---------------------------------------------------------------------------
# LayerNorm golden helper  (kept as a local import to avoid notebook exec)
# ---------------------------------------------------------------------------
_LN_GOLDEN_PATH = (
    REPO_ROOT / "software_verifications" / "layernorm" / "ln_golden_gen.py"
)

def _load_pack_cfg_word() -> Any:
    """Import pack_cfg_word from the standalone layernorm golden script."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("ln_golden_gen_full", _LN_GOLDEN_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load ln_golden_gen from {_LN_GOLDEN_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.pack_cfg_word

pack_cfg_word = _load_pack_cfg_word()


# ===========================================================================
# Data-classes
# ===========================================================================

@dataclass(frozen=True)
class BlockCapture:
    output:                torch.Tensor
    s_res2:                float
    z_res2:                int
    shift_size:            int
    rpb_int:               torch.Tensor
    attn_logit_zero_point: int


@dataclass(frozen=True)
class BlockInfo:
    stage:                  int
    block:                  int
    h_dim:                  int
    w_dim:                  int
    c_dim:                  int
    c_mlp_dim:              int
    num_heads:              int
    head_dim:               int
    num_windows:            int
    shift_size:             int
    is_stage_final:         bool
    global_input:           torch.Tensor
    global_output:          torch.Tensor
    global_output_scale:    float
    global_output_zero_point: int
    rpb_int:                torch.Tensor
    attn_logit_zero_point:  int
    norm1:                  dict[str, Any]
    qkv:                    dict[str, Any]
    softmax:                dict[str, Any]
    proj:                   dict[str, Any]
    norm2:                  dict[str, Any]
    fc1:                    dict[str, Any]
    act:                    dict[str, Any]
    fc2:                    dict[str, Any]


@dataclass(frozen=True)
class Config:
    data_width:               int   = 8
    acc_width:                int   = 32
    bias_width:               int   = 32
    sa_dim:                   int   = 8
    window_size:              int   = WINDOW_SIZE
    m_dim:                    int   = WINDOW_SIZE * WINDOW_SIZE
    c_dim:                    int   = 96
    c_mlp_dim:                int   = 384
    num_heads:                int   = 3
    head_dim:                 int   = 32
    use_relu:                 int   = 0
    gelu_q_scale:             int   = 0
    ln1_z_x:                  int   = 0
    ln1_z_y:                  int   = 0
    ln1_n_gamma:              int   = 0
    ln2_z_x:                  int   = 0
    ln2_z_y:                  int   = 0
    ln2_n_gamma:              int   = 0
    am_use_shift_win:         int   = 0
    am_is_last_row_win:       int   = 0
    am_is_last_col_win:       int   = 0
    softmax_input_scale_m:    int   = 1 << 30
    softmax_input_scale_shift: int  = 30
    new_block:                int   = 1

    @property
    def ln_num_chunks(self) -> int:
        return self.c_dim // self.sa_dim

    @property
    def c_chunks(self) -> int:
        return (self.c_dim + self.sa_dim - 1) // self.sa_dim

    @property
    def c_mlp_chunks(self) -> int:
        return (self.c_mlp_dim + self.sa_dim - 1) // self.sa_dim

    @property
    def m_tiles(self) -> int:
        return (self.m_dim + self.sa_dim - 1) // self.sa_dim


# ===========================================================================
# Tensor / file helpers
# ===========================================================================

def tensor_data(entry: dict[str, Any], key: str) -> torch.Tensor:
    value = entry[key]
    if isinstance(value, dict):
        value = value["data"]
    return value.detach().cpu()


def as_int_list(tensor: torch.Tensor) -> list[int]:
    return [int(v) for v in tensor.reshape(-1).tolist()]


def nested_int(tensor: torch.Tensor) -> list[list[int]]:
    return [[int(v) for v in row] for row in tensor.tolist()]


def write_i8_mem(path: Path, values: list[int]) -> None:
    path.write_text("".join(f"{v & 0xFF:02x}\n" for v in values))


def write_i32_mem(path: Path, values: list[int]) -> None:
    path.write_text("".join(f"{v & 0xFFFFFFFF:08x}\n" for v in values))


def write_param_rows(path: Path, m_gamma: list[int], b_int: list[int], cfg: Config) -> None:
    lines: list[str] = []
    for chunk in range(cfg.ln_num_chunks):
        start = chunk * cfg.sa_dim
        gamma = m_gamma[start : start + cfg.sa_dim]
        beta  = b_int[start : start + cfg.sa_dim]
        word  = 0
        for idx, v in enumerate(gamma):
            word |= (v & 0xFF) << (idx * 8)
        beta_base = cfg.sa_dim * 8
        for idx, v in enumerate(beta):
            word |= (v & 0xFFFF) << (beta_base + idx * 16)
        lines.append(f"{word:0{(cfg.sa_dim * 24 + 3) // 4}x}")
    path.write_text("\n".join(lines) + "\n")


def fmib_col_image(x_matrix: list[list[int]], cfg: Config) -> list[int]:
    image: list[int] = []
    for m_tile in range(cfg.m_tiles):
        for col in range(cfg.c_dim):
            for lane in range(cfg.sa_dim):
                row = m_tile * cfg.sa_dim + lane
                image.append(x_matrix[row][col] if row < cfg.m_dim else 0)
    return image


def padded_rows(values: list[int], row_width: int, pad: int = 0) -> list[int]:
    rows: list[int] = []
    for start in range(0, len(values), row_width):
        row = values[start : start + row_width]
        rows.extend(row + [pad] * (row_width - len(row)))
    return rows


def write_i8_matrix_mem(path: Path, matrix: torch.Tensor) -> None:
    write_i8_mem(path, as_int_list(matrix.to(torch.int64)))


def write_i32_vector_padded(path: Path, values: torch.Tensor, cfg: Config) -> None:
    write_i32_mem(path, padded_rows(as_int_list(values.to(torch.int64)), cfg.sa_dim, 0))


# ===========================================================================
# Fixed-point helpers (self-contained; mirrors quantized_swin.utils.arithmetic)
# ===========================================================================

def compute_requant_fixed_point(ratio: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    ratio    = ratio.float()
    mantissa, exp = torch.frexp(ratio)
    mult     = torch.round(mantissa * (1 << 31)).long()
    overflow = mult == (1 << 31)
    if overflow.any():
        mult[overflow] = mult[overflow] >> 1
        exp[overflow]  = exp[overflow] + 1
    shift = (31 - exp).long()
    return mult, shift


# ===========================================================================
# QLinear weight / bias helpers
# ===========================================================================

def qlinear_effective_bias(entry: dict[str, Any], out_slice: slice | None = None) -> torch.Tensor:
    weights  = tensor_data(entry, "q_weights").long()
    bias     = tensor_data(entry, "q_bias").long()
    if out_slice is not None:
        weights = weights[out_slice]
        bias    = bias[out_slice]
    input_zp = int(entry["zp_in"])
    return bias - input_zp * weights.sum(dim=1)


def qlinear_weights_hw(entry: dict[str, Any], out_slice: slice | None = None) -> torch.Tensor:
    weights = tensor_data(entry, "q_weights").long()
    if out_slice is not None:
        weights = weights[out_slice]
    return weights.t().contiguous().to(torch.int8)


# ===========================================================================
# Config-word serialisation
# ===========================================================================

def make_config_words(cfg: Config) -> list[int]:
    words = [0] * 64
    words[2]  = cfg.m_dim
    words[3]  = cfg.c_dim
    words[4]  = cfg.c_mlp_dim
    words[5]  = cfg.num_heads
    words[6]  = cfg.head_dim
    words[7]  = cfg.use_relu
    words[9]  = cfg.gelu_q_scale & 0xFFFF
    words[17] = cfg.ln_num_chunks
    words[18] = pack_cfg_word(cfg.ln1_z_x, cfg.ln1_z_y, cfg.ln1_n_gamma)
    words[23] = cfg.am_is_last_row_win
    words[24] = cfg.am_is_last_col_win
    words[38] = cfg.am_use_shift_win
    words[39] = cfg.softmax_input_scale_m & 0xFFFFFFFF
    words[40] = cfg.softmax_input_scale_shift & 0xFF
    words[41] = cfg.new_block & 0x1
    words[48] = pack_cfg_word(cfg.ln2_z_x, cfg.ln2_z_y, cfg.ln2_n_gamma)
    return words


def write_config_words(path: Path, words: list[int]) -> None:
    path.write_text("".join(f"{w & 0xFFFFFFFF:08x}\n" for w in words))


# ===========================================================================
# Phase-requant and residual-config serialisation
# ===========================================================================

def write_phase_requant(out_dir: Path, phase_requant: dict[str, list[list[int]]]) -> None:
    for field in ("multiplier", "shift", "zero_point", "use_dyadic"):
        values = [v for phase in phase_requant[field] for v in phase]
        if field == "multiplier":
            write_i32_mem(out_dir / f"requant_{field}.mem", values)
        elif field == "use_dyadic":
            (out_dir / f"requant_{field}.mem").write_text(
                "".join(f"{v & 1:x}\n" for v in values)
            )
        else:
            write_i8_mem(out_dir / f"requant_{field}.mem", values)


def write_residual_config(out_dir: Path, params: list[dict[str, int]]) -> None:
    lines: list[str] = []
    for slot in params:
        lines.extend([
            f"enable {slot['enable']}",
            f"a_m {slot['a_m']}",
            f"a_s {slot['a_s']}",
            f"a_zp {slot['a_zp']}",
            f"b_m {slot['b_m']}",
            f"b_s {slot['b_s']}",
            f"b_zp {slot['b_zp']}",
            f"out_zp {slot['out_zp']}",
        ])
    (out_dir / "residual_config.txt").write_text("\n".join(lines) + "\n")
    (out_dir / "residual_enable.mem").write_text(
        "".join(f"{slot['enable'] & 1:x}\n" for slot in params)
    )
    write_i32_mem(out_dir / "residual_a_multiplier.mem",   [slot["a_m"]  for slot in params])
    write_i8_mem( out_dir / "residual_a_shift.mem",        [slot["a_s"]  for slot in params])
    write_i8_mem( out_dir / "residual_a_zero_point.mem",   [slot["a_zp"] for slot in params])
    write_i32_mem(out_dir / "residual_b_multiplier.mem",   [slot["b_m"]  for slot in params])
    write_i8_mem( out_dir / "residual_b_shift.mem",        [slot["b_s"]  for slot in params])
    write_i8_mem( out_dir / "residual_b_zero_point.mem",   [slot["b_zp"] for slot in params])
    write_i8_mem( out_dir / "residual_out_zero_point.mem", [slot["out_zp"] for slot in params])


# ===========================================================================
# Trace payload loader
# ===========================================================================

def load_payload(trace_path: Path) -> dict[str, Any]:
    with trace_path.open("rb") as handle:
        payload = pickle.load(handle)
    if not isinstance(payload, dict) or "trace" not in payload:
        raise ValueError(f"Unexpected trace payload at {trace_path}")
    return payload


# ===========================================================================
# Stage-final block reconstruction
# ===========================================================================

def set_deterministic(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False


def reconstruct_stage_final_blocks(
    payload:    dict[str, Any],
    data_root:  str = str(SW_SIM_DIR / "data"),
    checkpoint: Path = CHECKPOINT_PATH,
) -> dict[tuple[int, int], BlockCapture]:
    """
    Re-run calibration through the quantized_swin package to obtain the
    quantised RPB and z_attn values for every stage-final block.

    Previously this function executed raw notebook cell sources at runtime
    via ``importlib`` + ``exec``.  It now imports directly from the
    ``quantized_swin`` package, which is the canonical, testable source of
    truth for all quantization logic.

    Parameters
    ----------
    payload : dict
        Deserialized trace payload from ``quant_trace.pkl``.
    data_root : str
        Path to the CIFAR-10 data directory, passed to
        :func:`~quantized_swin.pipeline.data.get_cifar10_loaders`.
    checkpoint : Path
        Path to the fine-tuned CIFAR-10 checkpoint, passed to
        :meth:`~quantized_swin.models.swin_model.SwinTransformer.load_checkpoint`.
    """
    seed = int(payload.get("metadata", {}).get("seed", SEED))
    set_deterministic(seed)

    model = build_swin_tiny(num_classes=NUM_CLASSES, pretrained=True).to(DEVICE)
    model.load_checkpoint(checkpoint)
    replace_swin_blocks(model)

    _, val_loader = get_cifar10_loaders(num_workers=0, data_root=data_root)

    # ── Pass 1: multi-batch calibration ──────────────────────────────────
    model.model_open_calibrate()
    model.eval()
    with torch.no_grad():
        for idx, (images, _) in enumerate(val_loader):
            if idx >= CALIB_BATCHES:
                break
            model(images.to(DEVICE))

    # ── Pass 2: last-calibrate batch ─────────────────────────────────────
    model.model_open_last_calibrate()
    with torch.no_grad():
        for idx, (images, _) in enumerate(val_loader):
            if idx >= 1:
                break
            model(images.to(DEVICE))

    model.model_close_calibrate()
    model.freeze_blocks()
    model.model_set_quant(True)
    model.eval()

    # ── Verify QKV trace consistency ─────────────────────────────────────
    trace = payload["trace"]
    qkv_trace = tensor_data(trace["layers.0.blocks.0.attn.qkv"], "q_output").cpu()

    qkv_capture:   dict[str, torch.Tensor]           = {}
    block_capture: dict[tuple[int, int], BlockCapture] = {}
    hook_handles   = []

    for stage_index, layer in enumerate(model.layers):
        for block_index, block in enumerate(layer.blocks):
            def _make_block_hook(stage: int, block_id: int):
                def _hook(mod, _inp, out):
                    if mod.attn.rpb_int is None or mod.attn.z_attn is None:
                        raise RuntimeError(
                            f"Missing quantized RPB for stage {stage} block {block_id}"
                        )
                    block_capture[(stage, block_id)] = BlockCapture(
                        output=out.detach().cpu(),
                        s_res2=float(mod.s_res2.item()),
                        z_res2=int(mod.z_res2.item()),
                        shift_size=int(mod.shift_size),
                        rpb_int=mod.attn.rpb_int.detach().cpu().long(),
                        attn_logit_zero_point=int(mod.attn.z_attn.item()),
                    )
                return _hook

            hook_handles.append(
                block.register_forward_hook(_make_block_hook(stage_index, block_index))
            )

            if stage_index == 0 and block_index == 0:
                def _qkv_hook(_mod, _inp, out):
                    qkv_capture["layers.0.blocks.0"] = out.detach().cpu()
                hook_handles.append(block.attn.qkv.register_forward_hook(_qkv_hook))

    input_image = payload["input_image"].to(DEVICE)
    with torch.no_grad():
        model(input_image)

    for handle in hook_handles:
        handle.remove()

    captured_qkv = qkv_capture.get("layers.0.blocks.0")
    if captured_qkv is None:
        raise RuntimeError("Failed to capture layers.0.blocks.0.attn.qkv output")
    if not torch.equal(captured_qkv, qkv_trace):
        mismatch_count = int((captured_qkv != qkv_trace).sum().item())
        raise RuntimeError(
            "Reconstruction diverged from quant_trace.pkl for "
            f"layers.0.blocks.0.attn.qkv ({mismatch_count} mismatches)"
        )

    return block_capture


# ===========================================================================
# Block-info collection
# ===========================================================================

def collect_stage_depths(trace: dict[str, Any]) -> dict[int, int]:
    depths: dict[int, int] = {}
    for name in trace:
        match = BLOCK_NAME_RE.match(name)
        if match is None:
            continue
        stage = int(match.group(1))
        block = int(match.group(2))
        depths[stage] = max(depths.get(stage, -1), block + 1)
    return depths


def window_partition_tensor(
    tokens: torch.Tensor, height: int, width: int, shift_size: int
) -> torch.Tensor:
    reshaped = tokens.reshape(1, height, width, -1)
    if shift_size > 0:
        reshaped = torch.roll(reshaped, shifts=(-shift_size, -shift_size), dims=(1, 2))
    reshaped = reshaped.view(
        1,
        height // WINDOW_SIZE, WINDOW_SIZE,
        width  // WINDOW_SIZE, WINDOW_SIZE,
        -1,
    )
    return (
        reshaped.permute(0, 1, 3, 2, 4, 5)
        .contiguous()
        .view(-1, WINDOW_SIZE * WINDOW_SIZE, tokens.shape[-1])
    )


def scatter_index_windows(height: int, width: int, shift_size: int) -> list[list[int]]:
    grid = torch.arange(height * width, dtype=torch.long).view(1, height, width, 1)
    if shift_size > 0:
        grid = torch.roll(grid, shifts=(-shift_size, -shift_size), dims=(1, 2))
    grid = grid.view(
        1,
        height // WINDOW_SIZE, WINDOW_SIZE,
        width  // WINDOW_SIZE, WINDOW_SIZE,
        1,
    )
    windows = grid.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, WINDOW_SIZE * WINDOW_SIZE)
    return [[int(v) for v in row.tolist()] for row in windows]


def block_entries(trace: dict[str, Any], stage: int, block: int) -> dict[str, Any]:
    prefix = f"layers.{stage}.blocks.{block}"
    return {
        "norm1":   trace[f"{prefix}.norm1"],
        "qkv":     trace[f"{prefix}.attn.qkv"],
        "softmax": trace[f"{prefix}.attn.softmax"],
        "proj":    trace[f"{prefix}.attn.proj"],
        "norm2":   trace[f"{prefix}.norm2"],
        "fc1":     trace[f"{prefix}.mlp.fc1"],
        "act":     trace[f"{prefix}.mlp.act"],
        "fc2":     trace[f"{prefix}.mlp.fc2"],
    }


def collect_block_infos(
    trace: dict[str, Any],
    captures: dict[tuple[int, int], BlockCapture],
) -> list[BlockInfo]:
    stage_depths = collect_stage_depths(trace)
    infos: list[BlockInfo] = []

    for stage in sorted(stage_depths):
        depth = stage_depths[stage]
        for block in range(depth):
            entries      = block_entries(trace, stage, block)
            global_input = tensor_data(entries["norm1"], "q_input")[0].to(torch.int8).cpu()
            token_count, c_dim = global_input.shape
            side = int(math.isqrt(token_count))
            if side * side != token_count:
                raise ValueError(
                    f"Stage {stage} block {block} is not square: {token_count} tokens"
                )

            qkv_input  = tensor_data(entries["qkv"], "q_input")
            num_windows = int(qkv_input.shape[0])
            num_heads   = int(tensor_data(entries["softmax"], "q_input").shape[1])
            head_dim    = c_dim // num_heads
            c_mlp_dim   = int(tensor_data(entries["fc1"], "q_output").shape[-1])
            shift_size  = SHIFT_SIZE if (block % 2 == 1 and side > WINDOW_SIZE) else 0
            is_stage_final = block == depth - 1

            capture = captures[(stage, block)]
            if not is_stage_final:
                next_norm1_key = f"layers.{stage}.blocks.{block + 1}.norm1"
                next_input     = tensor_data(trace[next_norm1_key], "q_input")[0].to(torch.int8).cpu()
                global_output       = next_input
                output_scale        = float(trace[next_norm1_key]["scale_in"])
                output_zero_point   = int(trace[next_norm1_key]["zp_in"])
            else:
                global_output       = capture.output[0].to(torch.int8).cpu()
                output_scale        = capture.s_res2
                output_zero_point   = capture.z_res2

            infos.append(BlockInfo(
                stage=stage,
                block=block,
                h_dim=side,
                w_dim=side,
                c_dim=c_dim,
                c_mlp_dim=c_mlp_dim,
                num_heads=num_heads,
                head_dim=head_dim,
                num_windows=num_windows,
                shift_size=shift_size,
                is_stage_final=is_stage_final,
                global_input=global_input,
                global_output=global_output,
                global_output_scale=output_scale,
                global_output_zero_point=output_zero_point,
                rpb_int=capture.rpb_int,
                attn_logit_zero_point=capture.attn_logit_zero_point,
                norm1=entries["norm1"],
                qkv=entries["qkv"],
                softmax=entries["softmax"],
                proj=entries["proj"],
                norm2=entries["norm2"],
                fc1=entries["fc1"],
                act=entries["act"],
                fc2=entries["fc2"],
            ))

    return infos


# ===========================================================================
# Phase-requant builder
# ===========================================================================

def build_phase_requant(info: BlockInfo) -> dict[str, list[list[int]]]:
    multipliers = [[1] * MAX_REQUANT_CHANNELS for _ in range(PHASE_COUNT)]
    shifts      = [[0] * MAX_REQUANT_CHANNELS for _ in range(PHASE_COUNT)]
    zps         = [[0] * MAX_REQUANT_CHANNELS for _ in range(PHASE_COUNT)]
    use_dyadic  = [[0] * MAX_REQUANT_CHANNELS for _ in range(PHASE_COUNT)]

    def set_channels(
        phase: int,
        multiplier: torch.Tensor,
        shift: torch.Tensor,
        zp: int,
        count: int,
    ) -> None:
        mult_list  = [int(v) for v in multiplier.reshape(-1).tolist()]
        shift_list = [int(v) for v in shift.reshape(-1).tolist()]
        if len(mult_list) == 1:
            mult_list  *= count
            shift_list *= count
        for ch in range(count):
            multipliers[phase][ch] = mult_list[ch]
            shifts[phase][ch]      = shift_list[ch]
            zps[phase][ch]         = int(zp)
            use_dyadic[phase][ch]  = 1

    qkv_m = tensor_data(info.qkv, "m_int")
    qkv_s = tensor_data(info.qkv, "shift")
    set_channels(P_QKV_Q, qkv_m[0          : info.c_dim],     qkv_s[0          : info.c_dim],     0, info.c_dim)
    set_channels(P_QKV_K, qkv_m[info.c_dim : 2*info.c_dim],   qkv_s[info.c_dim : 2*info.c_dim],   0, info.c_dim)
    set_channels(P_QKV_V, qkv_m[2*info.c_dim : 3*info.c_dim], qkv_s[2*info.c_dim : 3*info.c_dim], 0, info.c_dim)

    ratio_qk  = (float(info.qkv["scale_out"]) ** 2) / math.sqrt(info.head_dim)
    ratio_qk /= float(info.softmax["scale_in"])
    qk_mult, qk_shift = compute_requant_fixed_point(torch.tensor([ratio_qk]))
    set_channels(P_S, qk_mult, qk_shift, info.attn_logit_zero_point, WINDOW_SIZE * WINDOW_SIZE)

    ratio_av = float(info.qkv["scale_out"]) / (float(info.proj["scale_in"]) * 255.0)
    av_mult, av_shift = compute_requant_fixed_point(torch.tensor([ratio_av]))
    set_channels(P_V, av_mult, av_shift, int(info.proj["zp_in"]), info.head_dim)

    set_channels(P_PROJ,     tensor_data(info.proj, "m_int"), tensor_data(info.proj, "shift"), int(info.proj["zp_out"]), info.c_dim)
    set_channels(P_MLP_GEMM1, tensor_data(info.fc1,  "m_int"), tensor_data(info.fc1,  "shift"), int(info.fc1["zp_out"]),  info.c_mlp_dim)
    set_channels(P_MLP_GEMM2, tensor_data(info.fc2,  "m_int"), tensor_data(info.fc2,  "shift"), int(info.fc2["zp_out"]),  info.c_dim)

    return {
        "multiplier": multipliers,
        "shift":      shifts,
        "zero_point": zps,
        "use_dyadic": use_dyadic,
        "m_qk":       [int(qk_mult.item())],
        "s_qk":       [int(qk_shift.item())],
    }


# ===========================================================================
# Residual-config builder
# ===========================================================================

def residual_params(info: BlockInfo) -> list[dict[str, int]]:
    def fixed_point(ratio: float) -> tuple[int, int]:
        mult, shift = compute_requant_fixed_point(torch.tensor([ratio]))
        return int(mult.item()), int(shift.item())

    res1_scale = float(info.norm2["scale_in"])
    out_scale  = float(info.global_output_scale)

    r1a_m, r1a_s = fixed_point(float(info.norm1["scale_in"]) / res1_scale)
    r1b_m, r1b_s = fixed_point(float(info.proj["scale_out"]) / res1_scale)
    r2a_m, r2a_s = fixed_point(res1_scale / out_scale)
    r2b_m, r2b_s = fixed_point(float(info.fc2["scale_out"]) / out_scale)

    return [
        {
            "enable": 1,
            "a_m":  r1a_m, "a_s": r1a_s, "a_zp": int(info.norm1["zp_in"]),
            "b_m":  r1b_m, "b_s": r1b_s, "b_zp": int(info.proj["zp_out"]),
            "out_zp": int(info.norm2["zp_in"]),
        },
        {
            "enable": 1,
            "a_m":  r2a_m, "a_s": r2a_s, "a_zp": int(info.norm2["zp_in"]),
            "b_m":  r2b_m, "b_s": r2b_s, "b_zp": int(info.fc2["zp_out"]),
            "out_zp": int(info.global_output_zero_point),
        },
    ]


# ===========================================================================
# RPB helper
# ===========================================================================

def flatten_rpb_values(rpb_matrix: torch.Tensor, cfg: Config) -> list[int]:
    values: list[int] = []
    for head in rpb_matrix.long():
        for row in head:
            values.extend(padded_rows(as_int_list(row), cfg.sa_dim, 0))
    return values


# ===========================================================================
# Per-window Config builder
# ===========================================================================

def make_cfg(info: BlockInfo, window_index: int) -> Config:
    softmax_ratio = float(info.softmax["scale_in"]) / (SOFTMAX_INPUT_RANGE / 255.0)
    softmax_m, softmax_shift = compute_requant_fixed_point(torch.tensor([softmax_ratio]))
    windows_per_row = info.w_dim // WINDOW_SIZE
    win_row = window_index // windows_per_row
    win_col = window_index % windows_per_row

    return Config(
        m_dim=WINDOW_SIZE * WINDOW_SIZE,
        c_dim=info.c_dim,
        c_mlp_dim=info.c_mlp_dim,
        num_heads=info.num_heads,
        head_dim=info.head_dim,
        use_relu=0,
        gelu_q_scale=0,
        ln1_z_x=int(info.norm1["zp_in"]),
        ln1_z_y=int(info.norm1["zp_out"]),
        ln1_n_gamma=int(tensor_data(info.norm1, "ln_n_gamma").reshape(-1)[0].item()),
        ln2_z_x=int(info.norm2["zp_in"]),
        ln2_z_y=int(info.norm2["zp_out"]),
        ln2_n_gamma=int(tensor_data(info.norm2, "ln_n_gamma").reshape(-1)[0].item()),
        am_use_shift_win=int(info.shift_size > 0),
        am_is_last_row_win=int(win_row == (info.h_dim // WINDOW_SIZE) - 1),
        am_is_last_col_win=int(win_col == (info.w_dim // WINDOW_SIZE) - 1),
        softmax_input_scale_m=int(softmax_m.item()),
        softmax_input_scale_shift=int(softmax_shift.item()),
        new_block=int(window_index == 0),
    )


# ===========================================================================
# Vector emission
# ===========================================================================

def write_scatter_indices(path: Path, indices: list[int]) -> None:
    path.write_text("".join(f"{idx:04x}\n" for idx in indices))


def write_gelu_lut(block_dir: Path, act_entry: dict[str, Any]) -> None:
    lut_value = act_entry.get("gelu_lut")
    if lut_value is None:
        src = REPO_ROOT / "rtl" / "gelu" / "lut_based" / "gelu_lut.mem"
        if src.exists():
            shutil.copyfile(src, block_dir / "gelu_lut.mem")
        return
    if isinstance(lut_value, dict):
        lut_value = lut_value["data"]
    if not hasattr(lut_value, "to"):
        lut_value = torch.tensor(lut_value)
    write_i8_mem(block_dir / "gelu_lut.mem", as_int_list(lut_value.to(torch.int64)))


def write_block_shared(
    info: BlockInfo,
    block_dir: Path,
    phase_requant_cfg: dict[str, list[list[int]]],
) -> None:
    cfg = make_cfg(info, 0)

    write_i8_mem(block_dir / "global_input.mem",
                 [int(v) for v in info.global_input.reshape(-1).tolist()])
    write_i8_mem(block_dir / "expected_global.mem",
                 [int(v) for v in info.global_output.reshape(-1).tolist()])

    write_i32_mem(block_dir / "b_rpb.mem", flatten_rpb_values(info.rpb_int, cfg))

    write_i8_matrix_mem(block_dir / "w_q.mem",  qlinear_weights_hw(info.qkv, slice(0, info.c_dim)))
    write_i8_matrix_mem(block_dir / "w_k.mem",  qlinear_weights_hw(info.qkv, slice(info.c_dim, 2 * info.c_dim)))
    write_i8_matrix_mem(block_dir / "w_v.mem",  qlinear_weights_hw(info.qkv, slice(2 * info.c_dim, 3 * info.c_dim)))
    write_i8_matrix_mem(block_dir / "w_o.mem",  qlinear_weights_hw(info.proj))
    write_i8_matrix_mem(block_dir / "w_m1.mem", qlinear_weights_hw(info.fc1))
    write_i8_matrix_mem(block_dir / "w_m2.mem", qlinear_weights_hw(info.fc2))

    write_i32_vector_padded(block_dir / "b_q.mem",  qlinear_effective_bias(info.qkv, slice(0, info.c_dim)),              cfg)
    write_i32_vector_padded(block_dir / "b_k.mem",  qlinear_effective_bias(info.qkv, slice(info.c_dim, 2 * info.c_dim)), cfg)
    write_i32_vector_padded(block_dir / "b_v.mem",  qlinear_effective_bias(info.qkv, slice(2 * info.c_dim, 3 * info.c_dim)), cfg)
    write_i32_vector_padded(block_dir / "b_o.mem",  qlinear_effective_bias(info.proj), cfg)
    write_i32_vector_padded(block_dir / "b_m1.mem", qlinear_effective_bias(info.fc1),  cfg)
    write_i32_vector_padded(block_dir / "b_m2.mem", qlinear_effective_bias(info.fc2),  cfg)

    write_phase_requant(block_dir, phase_requant_cfg)
    write_residual_config(block_dir, residual_params(info))

    write_param_rows(
        block_dir / "ln1_params.mem",
        as_int_list(tensor_data(info.norm1, "ln_M_gamma")),
        as_int_list(tensor_data(info.norm1, "ln_b_int")),
        cfg,
    )
    write_param_rows(
        block_dir / "ln2_params.mem",
        as_int_list(tensor_data(info.norm2, "ln_M_gamma")),
        as_int_list(tensor_data(info.norm2, "ln_b_int")),
        cfg,
    )
    write_gelu_lut(block_dir, info.act)

    manifest = {
        "stage":                    info.stage,
        "block":                    info.block,
        "h_dim":                    info.h_dim,
        "w_dim":                    info.w_dim,
        "c_dim":                    info.c_dim,
        "c_mlp_dim":                info.c_mlp_dim,
        "num_heads":                info.num_heads,
        "head_dim":                 info.head_dim,
        "num_windows":              info.num_windows,
        "shift_size":               info.shift_size,
        "is_stage_final":           info.is_stage_final,
        "global_output_scale":      info.global_output_scale,
        "global_output_zero_point": info.global_output_zero_point,
    }
    (block_dir / "block_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def emit_window_vectors(info: BlockInfo, block_dir: Path) -> None:
    input_windows   = window_partition_tensor(
        info.global_input.long(),  info.h_dim, info.w_dim, info.shift_size
    ).to(torch.int8)
    output_windows  = window_partition_tensor(
        info.global_output.long(), info.h_dim, info.w_dim, info.shift_size
    ).to(torch.int8)
    scatter_windows = scatter_index_windows(info.h_dim, info.w_dim, info.shift_size)

    for window_index in range(info.num_windows):
        window_dir = block_dir / f"w{window_index:03d}"
        window_dir.mkdir(parents=True, exist_ok=True)

        cfg = make_cfg(info, window_index)
        write_config_words(window_dir / "config_words.mem", make_config_words(cfg))
        write_i8_mem(
            window_dir / "fmib_x_col.mem",
            fmib_col_image(nested_int(input_windows[window_index].long()), cfg),
        )
        write_i8_matrix_mem(window_dir / "expected_final.mem", output_windows[window_index])
        write_i8_mem(
            window_dir / "expected_softmax.mem",
            flatten_rpb_values(tensor_data(info.softmax, "q_output")[window_index].long(), cfg),
        )
        write_i8_mem(
            window_dir / "expected_softmax_input.mem",
            flatten_rpb_values(tensor_data(info.softmax, "q_input")[window_index].long(), cfg),
        )
        write_scatter_indices(window_dir / "scatter_indices.mem", scatter_windows[window_index])


# ===========================================================================
# Top-level orchestration
# ===========================================================================

def emit_vectors(
    payload:    dict[str, Any],
    out_dir:    Path,
    data_root:  str,
    checkpoint: Path,
) -> None:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    captures = reconstruct_stage_final_blocks(
        payload, data_root=data_root, checkpoint=checkpoint
    )
    trace  = payload["trace"]
    blocks = collect_block_infos(trace, captures)

    top_manifest: dict[str, Any] = {
        "trace_file":        str(DEFAULT_TRACE.relative_to(REPO_ROOT)),
        "requant_channels":  MAX_REQUANT_CHANNELS,
        "blocks":            [],
    }

    for info in blocks:
        block_dir = out_dir / f"s{info.stage}_b{info.block}"
        block_dir.mkdir(parents=True, exist_ok=True)
        phase_requant_cfg = build_phase_requant(info)
        write_block_shared(info, block_dir, phase_requant_cfg)
        emit_window_vectors(info, block_dir)
        top_manifest["blocks"].append({
            "stage":          info.stage,
            "block":          info.block,
            "num_windows":    info.num_windows,
            "c_dim":          info.c_dim,
            "c_mlp_dim":      info.c_mlp_dim,
            "shift_size":     info.shift_size,
            "is_stage_final": info.is_stage_final,
        })

    (out_dir / "manifest.json").write_text(json.dumps(top_manifest, indent=2) + "\n")


# ===========================================================================
# CLI
# ===========================================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--trace",
        type=Path,
        default=DEFAULT_TRACE,
        help="Path to quant_trace.pkl (default: %(default)s)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Output directory for generated vectors (default: %(default)s)",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=CHECKPOINT_PATH,
        help="Path to the fine-tuned CIFAR-10 checkpoint (default: %(default)s)",
    )
    parser.add_argument(
        "--data-root",
        type=str,
        default=str(SW_SIM_DIR / "data"),
        help="CIFAR-10 data directory used for calibration (default: %(default)s)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    payload = load_payload(args.trace)
    emit_vectors(
        payload,
        out_dir=args.out_dir,
        data_root=args.data_root,
        checkpoint=args.checkpoint,
    )
    print(f"[gen_full_swin_vectors] wrote deployable full-system vectors to {args.out_dir}")


if __name__ == "__main__":
    main()
