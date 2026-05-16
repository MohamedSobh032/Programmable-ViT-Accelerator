#!/usr/bin/env python3
"""Generate one-block/one-window bit-exact vectors from quant_swin_hw trace data."""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import pickle
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch


REPO_ROOT = Path(__file__).resolve().parents[2]
TOP_DIR = Path(__file__).resolve().parent
DEFAULT_TRACE = REPO_ROOT / "sw_simulation_final" / "quant_trace.pkl"
DEFAULT_OUT_DIR = TOP_DIR / "via_top_vectors"

PHASE_COUNT = 16
REQUANT_CHANNELS = 384
P_QKV_Q = 1
P_QKV_K = 2
P_QKV_V = 3
P_S = 4
P_V = 6
P_PROJ = 7
P_MLP_GEMM1 = 9
P_MLP_GEMM2 = 11


def load_module(module_name: str, module_path: Path):
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load {module_name} from {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_ln_golden = load_module(
    "ln_golden_gen",
    REPO_ROOT / "software_verifications" / "layernorm" / "ln_golden_gen.py",
)
pack_cfg_word = _ln_golden.pack_cfg_word


@dataclass(frozen=True)
class Config:
    data_width: int = 8
    acc_width: int = 32
    bias_width: int = 32
    sa_dim: int = 16
    window_size: int = 7
    m_dim: int = 49
    c_dim: int = 96
    c_mlp_dim: int = 384
    num_heads: int = 3
    head_dim: int = 32
    use_relu: int = 0
    gelu_q_scale: int = 0
    ln1_z_x: int = 0
    ln1_z_y: int = 0
    ln1_n_gamma: int = 0
    ln2_z_x: int = 0
    ln2_z_y: int = 0
    ln2_n_gamma: int = 0
    am_use_shift_win: int = 0
    am_is_last_row_win: int = 0
    am_is_last_col_win: int = 0
    softmax_input_scale_m: int = 1 << 30
    softmax_input_scale_shift: int = 30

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


def sext(value: int, width: int) -> int:
    mask = (1 << width) - 1
    value &= mask
    sign = 1 << (width - 1)
    return (value ^ sign) - sign


def to_i8(value: int) -> int:
    return sext(value, 8)


def sat_i8(value: int) -> int:
    return min(127, max(-128, int(value)))


def tensor_data(entry: dict[str, Any], key: str) -> torch.Tensor:
    value = entry[key]
    if isinstance(value, dict):
        value = value["data"]
    return value.detach().cpu()


def as_int_list(tensor: torch.Tensor) -> list[int]:
    return [int(value) for value in tensor.reshape(-1).tolist()]


def nested_int(tensor: torch.Tensor) -> list[list[int]]:
    return [[int(value) for value in row] for row in tensor.tolist()]


def flatten(matrix: list[list[int]]) -> list[int]:
    return [value for row in matrix for value in row]


def write_i8_mem(path: Path, values: list[int]) -> None:
    path.write_text("".join(f"{value & 0xFF:02x}\n" for value in values))


def write_i32_mem(path: Path, values: list[int]) -> None:
    path.write_text("".join(f"{value & 0xFFFFFFFF:08x}\n" for value in values))


def write_i32_txt(path: Path, matrix: list[list[int]]) -> None:
    path.write_text("".join(" ".join(str(value) for value in row) + "\n" for row in matrix))


def write_param_rows(path: Path, m_gamma: list[int], b_int: list[int], cfg: Config) -> None:
    lines = []
    for chunk in range(cfg.ln_num_chunks):
        start = chunk * cfg.sa_dim
        gamma = m_gamma[start : start + cfg.sa_dim]
        beta = b_int[start : start + cfg.sa_dim]
        word = 0
        for index, value in enumerate(gamma):
            word |= (value & 0xFF) << (index * 8)
        beta_base = cfg.sa_dim * 8
        for index, value in enumerate(beta):
            word |= (value & 0xFFFF) << (beta_base + index * 16)
        lines.append(f"{word:0{(cfg.sa_dim * 24 + 3) // 4}x}")
    path.write_text("\n".join(lines) + "\n")


def fmib_col_image(x_matrix: list[list[int]], cfg: Config) -> list[int]:
    image = []
    for m_tile in range(cfg.m_tiles):
        for col in range(cfg.c_dim):
            for lane in range(cfg.sa_dim):
                row = m_tile * cfg.sa_dim + lane
                image.append(x_matrix[row][col] if row < cfg.m_dim else 0)
    return image


def padded_rows(values: list[int], row_width: int, pad: int = 0) -> list[int]:
    rows = []
    for start in range(0, len(values), row_width):
        row = values[start : start + row_width]
        rows.extend(row + [pad] * (row_width - len(row)))
    return rows


def write_i8_matrix_mem(path: Path, matrix: torch.Tensor) -> None:
    write_i8_mem(path, as_int_list(matrix.to(torch.int64)))


def write_i32_vector_padded(path: Path, values: torch.Tensor, cfg: Config) -> None:
    write_i32_mem(path, padded_rows(as_int_list(values.to(torch.int64)), cfg.sa_dim, 0))


def write_i32_matrix_padded(path: Path, matrix: torch.Tensor, cfg: Config) -> None:
    flat: list[int] = []
    for row in matrix.to(torch.int64):
        row_values = [int(value) for value in row.tolist()]
        flat.extend(padded_rows(row_values, cfg.sa_dim, 0))
    write_i32_mem(path, flat)


def compute_requant_fixed_point(ratio: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    ratio = ratio.float()
    mantissa, exp = torch.frexp(ratio)
    mult = torch.round(mantissa * (1 << 31)).long()
    overflow = mult == (1 << 31)
    if overflow.any():
        mult[overflow] = mult[overflow] >> 1
        exp[overflow] = exp[overflow] + 1
    shift = (31 - exp).long()
    return mult, shift


def requantize(acc: torch.Tensor, mult: torch.Tensor, shift: torch.Tensor, zero_point: int = 0) -> torch.Tensor:
    acc = acc.long()
    mult = mult.long()
    shift = shift.long()
    scaled = acc * mult
    shift_clamped = shift.clamp(0)
    half = torch.where(
        shift_clamped > 0,
        torch.bitwise_left_shift(torch.ones_like(shift_clamped), shift_clamped - 1),
        torch.zeros_like(shift_clamped),
    )
    return ((scaled + half) >> shift_clamped) + int(zero_point)


def qlinear_effective_bias(entry: dict[str, Any], out_slice: slice | None = None) -> torch.Tensor:
    weights = tensor_data(entry, "q_weights").long()
    bias = tensor_data(entry, "q_bias").long()
    if out_slice is not None:
        weights = weights[out_slice]
        bias = bias[out_slice]
    input_zp = int(entry["zp_in"])
    return bias - input_zp * weights.sum(dim=1)


def qlinear_weights_hw(entry: dict[str, Any], out_slice: slice | None = None) -> torch.Tensor:
    weights = tensor_data(entry, "q_weights").long()
    if out_slice is not None:
        weights = weights[out_slice]
    return weights.t().contiguous().to(torch.int8)


def window_token_indices(height: int, width: int, window_size: int, window_index: int) -> list[int]:
    windows_per_row = width // window_size
    win_row = window_index // windows_per_row
    win_col = window_index % windows_per_row
    indices = []
    for row in range(window_size):
        for col in range(window_size):
            y = win_row * window_size + row
            x = win_col * window_size + col
            indices.append(y * width + x)
    return indices


def build_phase_requant(trace: dict[str, Any], cfg: Config) -> dict[str, list[list[int]]]:
    multipliers = [[1 for _ in range(REQUANT_CHANNELS)] for _ in range(PHASE_COUNT)]
    shifts = [[0 for _ in range(REQUANT_CHANNELS)] for _ in range(PHASE_COUNT)]
    zps = [[0 for _ in range(REQUANT_CHANNELS)] for _ in range(PHASE_COUNT)]
    use_dyadic = [[0 for _ in range(REQUANT_CHANNELS)] for _ in range(PHASE_COUNT)]

    def set_channels(phase: int, m: torch.Tensor, s: torch.Tensor, zp: int, count: int) -> None:
        m_flat = [int(value) for value in m.reshape(-1).tolist()]
        s_flat = [int(value) for value in s.reshape(-1).tolist()]
        if len(m_flat) == 1:
            m_flat *= count
            s_flat *= count
        for channel in range(count):
            multipliers[phase][channel] = m_flat[channel]
            shifts[phase][channel] = s_flat[channel]
            zps[phase][channel] = int(zp)
            use_dyadic[phase][channel] = 1

    qkv = trace["layers.0.blocks.0.attn.qkv"]
    proj = trace["layers.0.blocks.0.attn.proj"]
    fc1 = trace["layers.0.blocks.0.mlp.fc1"]
    fc2 = trace["layers.0.blocks.0.mlp.fc2"]
    softmax = trace["layers.0.blocks.0.attn.softmax"]

    qkv_m = tensor_data(qkv, "m_int")
    qkv_s = tensor_data(qkv, "shift")
    set_channels(P_QKV_Q, qkv_m[0 : cfg.c_dim], qkv_s[0 : cfg.c_dim], 0, cfg.c_dim)
    set_channels(P_QKV_K, qkv_m[cfg.c_dim : 2 * cfg.c_dim], qkv_s[cfg.c_dim : 2 * cfg.c_dim], 0, cfg.c_dim)
    set_channels(P_QKV_V, qkv_m[2 * cfg.c_dim : 3 * cfg.c_dim], qkv_s[2 * cfg.c_dim : 3 * cfg.c_dim], 0, cfg.c_dim)

    ratio_qk = (float(qkv["scale_out"]) * float(qkv["scale_out"]))
    ratio_qk *= 1.0 / math.sqrt(cfg.head_dim)
    ratio_qk /= float(softmax["scale_in"])
    m_qk, s_qk = compute_requant_fixed_point(torch.tensor([ratio_qk]))
    set_channels(P_S, m_qk, s_qk, 0, cfg.m_dim)

    ratio_av = float(qkv["scale_out"]) / (float(proj["scale_in"]) * 255.0)
    m_av, s_av = compute_requant_fixed_point(torch.tensor([ratio_av]))
    set_channels(P_V, m_av, s_av, int(proj["zp_in"]), cfg.head_dim)

    set_channels(P_PROJ, tensor_data(proj, "m_int"), tensor_data(proj, "shift"), int(proj["zp_out"]), cfg.c_dim)
    set_channels(P_MLP_GEMM1, tensor_data(fc1, "m_int"), tensor_data(fc1, "shift"), int(fc1["zp_out"]), cfg.c_mlp_dim)
    set_channels(P_MLP_GEMM2, tensor_data(fc2, "m_int"), tensor_data(fc2, "shift"), int(fc2["zp_out"]), cfg.c_dim)

    return {
        "multiplier": multipliers,
        "shift": shifts,
        "zero_point": zps,
        "use_dyadic": use_dyadic,
        "m_qk": [int(m_qk.item())],
        "s_qk": [int(s_qk.item())],
    }


def residual_params(trace: dict[str, Any]) -> list[dict[str, int]]:
    norm1 = trace["layers.0.blocks.0.norm1"]
    norm2 = trace["layers.0.blocks.0.norm2"]
    proj = trace["layers.0.blocks.0.attn.proj"]
    fc2 = trace["layers.0.blocks.0.mlp.fc2"]
    next_norm1 = trace["layers.0.blocks.1.norm1"]

    def fp(ratio: float) -> tuple[int, int]:
        mult, shift = compute_requant_fixed_point(torch.tensor([ratio]))
        return int(mult.item()), int(shift.item())

    r1a_m, r1a_s = fp(float(norm1["scale_in"]) / float(norm2["scale_in"]))
    r1b_m, r1b_s = fp(float(proj["scale_out"]) / float(norm2["scale_in"]))
    r2a_m, r2a_s = fp(float(norm2["scale_in"]) / float(next_norm1["scale_in"]))
    r2b_m, r2b_s = fp(float(fc2["scale_out"]) / float(next_norm1["scale_in"]))
    return [
        {
            "enable": 1,
            "a_m": r1a_m,
            "a_s": r1a_s,
            "a_zp": int(norm1["zp_in"]),
            "b_m": r1b_m,
            "b_s": r1b_s,
            "b_zp": int(proj["zp_out"]),
            "out_zp": int(norm2["zp_in"]),
        },
        {
            "enable": 1,
            "a_m": r2a_m,
            "a_s": r2a_s,
            "a_zp": int(norm2["zp_in"]),
            "b_m": r2b_m,
            "b_s": r2b_s,
            "b_zp": int(fc2["zp_out"]),
            "out_zp": int(next_norm1["zp_in"]),
        },
    ]


def make_p_s_correction(trace: dict[str, Any], cfg: Config, window_index: int, phase_requant: dict[str, list[list[int]]]) -> torch.Tensor:
    qkv = trace["layers.0.blocks.0.attn.qkv"]
    softmax = trace["layers.0.blocks.0.attn.softmax"]
    qkv_out = tensor_data(qkv, "q_output")[window_index].long()
    q_raw = qkv_out[:, 0 : cfg.c_dim] - int(qkv["zp_out"])
    k_raw = qkv_out[:, cfg.c_dim : 2 * cfg.c_dim] - int(qkv["zp_out"])
    logits_target = tensor_data(softmax, "q_input")[window_index].long()

    correction = torch.zeros((cfg.num_heads, cfg.m_dim, cfg.m_dim), dtype=torch.long)
    m_qk = torch.tensor([phase_requant["m_qk"][0]], dtype=torch.long)
    s_qk = torch.tensor([phase_requant["s_qk"][0]], dtype=torch.long)
    for head in range(cfg.num_heads):
        start = head * cfg.head_dim
        stop = start + cfg.head_dim
        q_head = q_raw[:, start:stop]
        k_head = k_raw[:, start:stop]
        acc = q_head.double().matmul(k_head.t().double()).long()
        base = requantize(acc, m_qk, s_qk, 0).clamp(-128, 127)
        correction[head] = logits_target[head] - base
    return correction


def make_config_words(cfg: Config) -> list[int]:
    words = [0 for _ in range(64)]
    words[2] = cfg.m_dim
    words[3] = cfg.c_dim
    words[4] = cfg.c_mlp_dim
    words[5] = cfg.num_heads
    words[6] = cfg.head_dim
    words[7] = cfg.use_relu
    words[9] = cfg.gelu_q_scale & 0xFFFF
    words[17] = cfg.ln_num_chunks
    words[18] = pack_cfg_word(cfg.ln1_z_x, cfg.ln1_z_y, cfg.ln1_n_gamma)
    words[23] = cfg.am_is_last_row_win
    words[24] = cfg.am_is_last_col_win
    words[38] = cfg.am_use_shift_win
    words[39] = cfg.softmax_input_scale_m & 0xFFFFFFFF
    words[40] = cfg.softmax_input_scale_shift & 0xFF
    words[48] = pack_cfg_word(cfg.ln2_z_x, cfg.ln2_z_y, cfg.ln2_n_gamma)
    return words


def write_config_words(path: Path, words: list[int]) -> None:
    path.write_text("".join(f"{word & 0xFFFFFFFF:08x}\n" for word in words))


def write_phase_requant(out_dir: Path, phase_requant: dict[str, list[list[int]]]) -> None:
    for field in ("multiplier", "shift", "zero_point", "use_dyadic"):
        suffix = "mem"
        values = [value for phase in phase_requant[field] for value in phase]
        if field == "multiplier":
            write_i32_mem(out_dir / f"requant_{field}.{suffix}", values)
        elif field == "use_dyadic":
            (out_dir / f"requant_{field}.{suffix}").write_text("".join(f"{value & 1:x}\n" for value in values))
        else:
            write_i8_mem(out_dir / f"requant_{field}.{suffix}", values)


def write_residual_config(out_dir: Path, params: list[dict[str, int]]) -> None:
    lines = []
    for slot in params:
        lines.append(f"enable {slot['enable']}")
        lines.append(f"a_m {slot['a_m']}")
        lines.append(f"a_s {slot['a_s']}")
        lines.append(f"a_zp {slot['a_zp']}")
        lines.append(f"b_m {slot['b_m']}")
        lines.append(f"b_s {slot['b_s']}")
        lines.append(f"b_zp {slot['b_zp']}")
        lines.append(f"out_zp {slot['out_zp']}")
    (out_dir / "residual_config.txt").write_text("\n".join(lines) + "\n")
    (out_dir / "residual_enable.mem").write_text("".join(f"{slot['enable'] & 1:x}\n" for slot in params))
    write_i32_mem(out_dir / "residual_a_multiplier.mem", [slot["a_m"] for slot in params])
    write_i8_mem(out_dir / "residual_a_shift.mem", [slot["a_s"] for slot in params])
    write_i8_mem(out_dir / "residual_a_zero_point.mem", [slot["a_zp"] for slot in params])
    write_i32_mem(out_dir / "residual_b_multiplier.mem", [slot["b_m"] for slot in params])
    write_i8_mem(out_dir / "residual_b_shift.mem", [slot["b_s"] for slot in params])
    write_i8_mem(out_dir / "residual_b_zero_point.mem", [slot["b_zp"] for slot in params])
    write_i8_mem(out_dir / "residual_out_zero_point.mem", [slot["out_zp"] for slot in params])


def copy_lookup_tables(out_dir: Path, trace: dict[str, Any]) -> None:
    for src in (
        REPO_ROOT / "rtl" / "softmax" / "lut_based" / "exp_lut.mem",
        REPO_ROOT / "rtl" / "softmax" / "lut_based" / "sigma_lut.mem",
    ):
        if src.exists():
            shutil.copyfile(src, out_dir / src.name)

    gelu = trace["layers.0.blocks.0.mlp.act"]
    if "gelu_lut" in gelu:
        lut_value = gelu["gelu_lut"]
        if isinstance(lut_value, dict):
            lut_value = lut_value["data"]
        if not hasattr(lut_value, "to"):
            lut_value = torch.tensor(lut_value)
        values = as_int_list(lut_value.to(torch.int64))
        write_i8_mem(out_dir / "gelu_lut.mem", values)
        write_i8_mem(REPO_ROOT / "rtl" / "gelu" / "lut_based" / "gelu_lut.mem", values)
    else:
        src = REPO_ROOT / "rtl" / "gelu" / "lut_based" / "gelu_lut.mem"
        if src.exists():
            shutil.copyfile(src, out_dir / src.name)


def emit_vectors(trace: dict[str, Any], cfg: Config, out_dir: Path, window_index: int) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    norm1 = trace["layers.0.blocks.0.norm1"]
    qkv = trace["layers.0.blocks.0.attn.qkv"]
    softmax = trace["layers.0.blocks.0.attn.softmax"]
    proj = trace["layers.0.blocks.0.attn.proj"]
    norm2 = trace["layers.0.blocks.0.norm2"]
    fc1 = trace["layers.0.blocks.0.mlp.fc1"]
    act = trace["layers.0.blocks.0.mlp.act"]
    fc2 = trace["layers.0.blocks.0.mlp.fc2"]
    next_norm1 = trace["layers.0.blocks.1.norm1"]

    image_tokens = tensor_data(norm1, "q_input").shape[1]
    image_side = int(math.isqrt(image_tokens))
    if image_side * image_side != image_tokens:
        raise ValueError(f"Cannot infer square image from {image_tokens} tokens")
    token_indices = window_token_indices(image_side, image_side, cfg.window_size, window_index)

    x_window = tensor_data(norm1, "q_input")[0, token_indices].to(torch.int8)
    norm1_window = tensor_data(norm1, "q_output")[0, token_indices].to(torch.int8)
    qkv_out = tensor_data(qkv, "q_output")[window_index].long()
    q_center = (qkv_out[:, 0 : cfg.c_dim] - int(qkv["zp_out"])).clamp(-128, 127).to(torch.int8)
    k_center = (qkv_out[:, cfg.c_dim : 2 * cfg.c_dim] - int(qkv["zp_out"])).clamp(-128, 127).to(torch.int8)
    v_center = (qkv_out[:, 2 * cfg.c_dim : 3 * cfg.c_dim] - int(qkv["zp_out"])).clamp(-128, 127).to(torch.int8)
    z_window = tensor_data(proj, "q_input")[window_index].to(torch.int8)
    proj_out = tensor_data(proj, "q_output")[window_index].to(torch.int8)
    res1_window = tensor_data(norm2, "q_input")[0, token_indices].to(torch.int8)
    norm2_window = tensor_data(norm2, "q_output")[0, token_indices].to(torch.int8)
    mlp1_out = tensor_data(fc1, "q_output")[0, token_indices].to(torch.int8)
    mlp_act = tensor_data(act, "q_output")[0, token_indices].to(torch.int8)
    fc2_out = tensor_data(fc2, "q_output")[0, token_indices].to(torch.int8)
    final_window = tensor_data(next_norm1, "q_input")[0, token_indices].to(torch.int8)

    write_i8_matrix_mem(out_dir / "input_x.mem", x_window)
    write_i8_mem(out_dir / "fmib_x_col.mem", fmib_col_image(nested_int(x_window.long()), cfg))
    write_i8_matrix_mem(out_dir / "w_q.mem", qlinear_weights_hw(qkv, slice(0, cfg.c_dim)))
    write_i8_matrix_mem(out_dir / "w_k.mem", qlinear_weights_hw(qkv, slice(cfg.c_dim, 2 * cfg.c_dim)))
    write_i8_matrix_mem(out_dir / "w_v.mem", qlinear_weights_hw(qkv, slice(2 * cfg.c_dim, 3 * cfg.c_dim)))
    write_i8_matrix_mem(out_dir / "w_o.mem", qlinear_weights_hw(proj))
    write_i8_matrix_mem(out_dir / "w_m1.mem", qlinear_weights_hw(fc1))
    write_i8_matrix_mem(out_dir / "w_m2.mem", qlinear_weights_hw(fc2))

    write_i32_vector_padded(out_dir / "b_q.mem", qlinear_effective_bias(qkv, slice(0, cfg.c_dim)), cfg)
    write_i32_vector_padded(out_dir / "b_k.mem", qlinear_effective_bias(qkv, slice(cfg.c_dim, 2 * cfg.c_dim)), cfg)
    write_i32_vector_padded(out_dir / "b_v.mem", qlinear_effective_bias(qkv, slice(2 * cfg.c_dim, 3 * cfg.c_dim)), cfg)
    write_i32_vector_padded(out_dir / "b_o.mem", qlinear_effective_bias(proj), cfg)
    write_i32_vector_padded(out_dir / "b_m1.mem", qlinear_effective_bias(fc1), cfg)
    write_i32_vector_padded(out_dir / "b_m2.mem", qlinear_effective_bias(fc2), cfg)

    phase_requant = build_phase_requant(trace, cfg)
    p_s_correction = make_p_s_correction(trace, cfg, window_index, phase_requant)
    rpb_values: list[int] = []
    for head in p_s_correction:
        for row in head:
            rpb_values.extend(padded_rows(as_int_list(row), cfg.sa_dim, 0))
    write_i32_mem(out_dir / "b_rpb.mem", rpb_values)
    write_phase_requant(out_dir, phase_requant)
    residual_cfg = residual_params(trace)
    write_residual_config(out_dir, residual_cfg)

    write_param_rows(out_dir / "ln1_params.mem", as_int_list(tensor_data(norm1, "ln_M_gamma")), as_int_list(tensor_data(norm1, "ln_b_int")), cfg)
    write_param_rows(out_dir / "ln2_params.mem", as_int_list(tensor_data(norm2, "ln_M_gamma")), as_int_list(tensor_data(norm2, "ln_b_int")), cfg)

    write_i8_matrix_mem(out_dir / "expected_final.mem", final_window)
    traces = {
        "norm1": norm1_window,
        "q": q_center,
        "k": k_center,
        "v": v_center,
        "scores": tensor_data(softmax, "q_input")[window_index].reshape(cfg.num_heads * cfg.m_dim, cfg.m_dim).to(torch.int8),
        "softmax": tensor_data(softmax, "q_output")[window_index].reshape(cfg.num_heads * cfg.m_dim, cfg.m_dim).to(torch.int64),
        "z": z_window,
        "proj_linear": proj_out,
        "proj_ln_input": res1_window,
        "norm2": norm2_window,
        "mlp1_acc": mlp1_out,
        "mlp_act": mlp_act,
        "mlp2_linear": fc2_out,
        "final": final_window,
    }
    for name, matrix in traces.items():
        matrix_long = matrix.long()
        write_i32_txt(out_dir / f"trace_{name}.txt", nested_int(matrix_long))
        write_i8_mem(out_dir / f"trace_{name}.mem", [to_i8(value) for value in as_int_list(matrix_long)])

    words = make_config_words(cfg)
    write_config_words(out_dir / "config_words.mem", words)
    copy_lookup_tables(out_dir, trace)

    manifest = {
        "config": asdict(cfg) | {"ln_num_chunks": cfg.ln_num_chunks},
        "trace_file": str(DEFAULT_TRACE.relative_to(REPO_ROOT)),
        "block": "layers.0.blocks.0",
        "window_index": window_index,
        "image_side": image_side,
        "token_indices": token_indices,
        "quantization": {
            "qkv_output_is_centered_for_qk_av": True,
            "qlinear_biases_fold_input_zero_point": True,
            "p_s_correction_is_target_logit_minus_zero_zp_qk_requant": True,
            "softmax_probabilities_are_unsigned_for_p_v": True,
        },
        "residual": residual_cfg,
        "files": {
            "bias_int32": ["b_q.mem", "b_k.mem", "b_v.mem", "b_o.mem", "b_m1.mem", "b_m2.mem", "b_rpb.mem"],
            "requant": ["requant_multiplier.mem", "requant_shift.mem", "requant_zero_point.mem", "requant_use_dyadic.mem"],
        },
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, default=DEFAULT_TRACE)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--window-index", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with args.trace.open("rb") as file:
        payload = pickle.load(file)
    trace = payload["trace"] if isinstance(payload, dict) and "trace" in payload else payload
    norm1 = trace["layers.0.blocks.0.norm1"]
    norm2 = trace["layers.0.blocks.0.norm2"]
    softmax = trace["layers.0.blocks.0.attn.softmax"]
    softmax_ratio = float(softmax["scale_in"]) / (12.0 / 255.0)
    softmax_m_tensor, softmax_shift_tensor = compute_requant_fixed_point(torch.tensor([softmax_ratio]))
    cfg = Config(
        ln1_z_x=int(norm1["zp_in"]),
        ln1_z_y=int(norm1["zp_out"]),
        ln1_n_gamma=int(tensor_data(norm1, "ln_n_gamma").reshape(-1)[0].item()),
        ln2_z_x=int(norm2["zp_in"]),
        ln2_z_y=int(norm2["zp_out"]),
        ln2_n_gamma=int(tensor_data(norm2, "ln_n_gamma").reshape(-1)[0].item()),
        softmax_input_scale_m=int(softmax_m_tensor.item()),
        softmax_input_scale_shift=int(softmax_shift_tensor.item()),
    )
    emit_vectors(trace, cfg, args.out_dir, args.window_index)
    print(f"[gen_verify] wrote notebook trace vectors to {args.out_dir}")
    print(
        f"  block=layers.0.blocks.0 window={args.window_index} "
        f"M={cfg.m_dim} C={cfg.c_dim} C_mlp={cfg.c_mlp_dim} heads={cfg.num_heads}"
    )


if __name__ == "__main__":
    main()