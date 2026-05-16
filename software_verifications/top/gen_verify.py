#!/usr/bin/env python3
"""
via_top verification vector generator and golden model.

The emitted files are consumed by tests/top/tb_via_top.sv.  Defaults model one
Swin-T 7x7 window with C=96, 3 heads, head_dim=32, and MLP expansion C_mlp=384.
Arithmetic mirrors the current RTL datapath: INT8 inputs/weights, INT32 matrix
accumulators, phase-scoped dynamic requantization, LUT softmax, LUT GELU,
bit-exact LayerNorm, and an INT8 OB image after each two_way_adder + requant
stage.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import random
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
TOP_DIR = Path(__file__).resolve().parent
DEFAULT_OUT_DIR = TOP_DIR / "via_top_vectors"

PHASE_COUNT = 16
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


try:
    _ln_golden = load_module(
        "ln_golden_gen",
        REPO_ROOT / "software_verifications" / "layernorm" / "ln_golden_gen.py",
    )
    layer_norm_op_c2 = _ln_golden.layer_norm_op_c2
    pack_param_row_hex = _ln_golden.pack_param_row_hex
    pack_cfg_word = _ln_golden.pack_cfg_word
except ImportError as exc:  # pragma: no cover - this is a setup error
    raise SystemExit(f"Could not import LayerNorm golden model: {exc}") from exc

try:
    _softmax_luts = load_module(
        "gen_softmax_luts",
        REPO_ROOT / "software_verifications" / "softmax" / "gen_softmax_luts.py",
    )
    build_exp_lut = getattr(_softmax_luts, "build_exp_lut", None)
    build_sigma_lut = getattr(_softmax_luts, "build_sigma_lut", None)
except ImportError:
    build_exp_lut = None
    build_sigma_lut = None

try:
    _gelu_lut = load_module(
        "gen_gelu_lut",
        REPO_ROOT / "software_verifications" / "gelu" / "gen_gelu_lut.py",
    )
    build_gelu_lut = _gelu_lut.build_gelu_lut
except ImportError:
    build_gelu_lut = None


@dataclass(frozen=True)
class Config:
    seed: int = 0x51A7_2026
    data_width: int = 8
    acc_width: int = 32
    sa_dim: int = 16
    window_size: int = 7
    shift_size: int = 3
    m_dim: int = 49
    c_dim: int = 96
    c_mlp_dim: int = 384
    num_heads: int = 3
    head_dim: int = 32
    requant_shift: int = 8
    use_relu: int = 0
    gelu_q_scale: int = 0
    requant_multiplier: int = 1
    requant_zero_point: int = 0
    requant_use_dyadic: int = 0
    phase_requant_multiplier: tuple[int, ...] = ()
    phase_requant_shift: tuple[int, ...] = ()
    phase_requant_zero_point: tuple[int, ...] = ()
    phase_requant_use_dyadic: tuple[int, ...] = ()
    # C2 LayerNorm packed cfg fields (shared by both LN ops in this synthetic test).
    ln_z_x: int = 0
    ln_z_y: int = 0
    ln_n_gamma: int = 0
    am_is_last_row_win: int = 0
    am_is_last_col_win: int = 0
    softmax_input_range: float = 12.0
    softmax_exp_addr_width: int = 6
    softmax_sigma_addr1_width: int = 6
    softmax_sigma_addr2_width: int = 8
    softmax_input_scale_m: int = 1 << 30
    softmax_input_scale_shift: int = 30

    @property
    def ln_num_chunks(self) -> int:
        return self.c_dim // self.sa_dim

    @property
    def c_chunks(self) -> int:
        return self.c_dim // self.sa_dim

    @property
    def c_mlp_chunks(self) -> int:
        return self.c_mlp_dim // self.sa_dim

    @property
    def m_tiles(self) -> int:
        return (self.m_dim + self.sa_dim - 1) // self.sa_dim


def sext(value: int, width: int) -> int:
    mask = (1 << width) - 1
    value &= mask
    sign = 1 << (width - 1)
    return (value ^ sign) - sign


def sat(value: int, bits: int) -> int:
    high = (1 << (bits - 1)) - 1
    low = -(1 << (bits - 1))
    return min(high, max(low, value))


def to_i8(value: int) -> int:
    return sext(value, 8)


def tuple_value(values: tuple[int, ...], index: int, default: int) -> int:
    if 0 <= index < len(values):
        return values[index]
    return default


def requant_params(cfg: Config, phase: int) -> tuple[int, int, int, int]:
    multiplier = tuple_value(cfg.phase_requant_multiplier, phase, cfg.requant_multiplier)
    shift = tuple_value(cfg.phase_requant_shift, phase, cfg.requant_shift)
    zero_point = tuple_value(cfg.phase_requant_zero_point, phase, cfg.requant_zero_point)
    use_dyadic = tuple_value(cfg.phase_requant_use_dyadic, phase, cfg.requant_use_dyadic)
    return multiplier, shift, zero_point, use_dyadic


def requant(
    value: int,
    shift: int,
    out_bits: int = 8,
    multiplier: int = 1,
    zero_point: int = 0,
    use_dyadic: int = 0,
) -> int:
    if use_dyadic:
        scaled = int(value) * int(multiplier)
        if shift >= 0:
            half = (1 << (shift - 1)) if shift > 0 else 0
            result = (scaled + half) >> shift
        else:
            result = scaled << (-shift)
        result += int(zero_point)
    else:
        result = int(value) >> shift
    return sat(result, out_bits)


def requant_matrix(
    matrix: list[list[int]],
    shift: int,
    multiplier: int = 1,
    zero_point: int = 0,
    use_dyadic: int = 0,
) -> list[list[int]]:
    return [
        [
            requant(
                value,
                shift,
                multiplier=multiplier,
                zero_point=zero_point,
                use_dyadic=use_dyadic,
            )
            for value in row
        ]
        for row in matrix
    ]


def requant_matrix_phase(matrix: list[list[int]], cfg: Config, phase: int) -> list[list[int]]:
    multiplier, shift, zero_point, use_dyadic = requant_params(cfg, phase)
    return requant_matrix(
        matrix,
        shift,
        multiplier=multiplier,
        zero_point=zero_point,
        use_dyadic=use_dyadic,
    )


def matmul_int(a: list[list[int]], b: list[list[int]]) -> list[list[int]]:
    rows = len(a)
    inner = len(a[0])
    assert inner == len(b), f"matmul shape mismatch: {rows}x{inner} * {len(b)}x{len(b[0])}"
    cols = len(b[0])
    out = [[0 for _ in range(cols)] for _ in range(rows)]
    for row in range(rows):
        out_row = out[row]
        for k_idx in range(inner):
            aval = a[row][k_idx]
            if aval == 0:
                continue
            b_row = b[k_idx]
            for col in range(cols):
                out_row[col] += aval * b_row[col]
    return out


def add_bias(matrix: list[list[int]], bias: list[int]) -> list[list[int]]:
    return [[value + bias[col] for col, value in enumerate(row)] for row in matrix]


def add_residual(matrix: list[list[int]], residual: list[list[int]]) -> list[list[int]]:
    return [
        [value + residual[row_idx][col_idx] for col_idx, value in enumerate(row)]
        for row_idx, row in enumerate(matrix)
    ]


def load_gelu_lut(cfg: Config) -> list[int]:
    lut_path = REPO_ROOT / "rtl" / "gelu" / "lut_based" / "gelu_lut.mem"
    expected_depth = 1 << cfg.data_width

    if lut_path.exists():
        lut = []
        for line in lut_path.read_text().splitlines():
            text = line.strip()
            if text:
                lut.append(to_i8(int(text, 16)))
        if len(lut) != expected_depth:
            raise ValueError(
                f"{lut_path} has {len(lut)} entries, expected {expected_depth} for data_width={cfg.data_width}"
            )
        return lut

    if build_gelu_lut is not None:
        return [to_i8(value) for value in build_gelu_lut(bits=cfg.data_width)]

    raise FileNotFoundError(f"Could not find GELU LUT at {lut_path}")


def gelu_lut_apply(q_in: int, gelu_lut: list[int], bits: int = 8) -> int:
    addr_bias = 1 << (bits - 1)
    addr_mask = (1 << bits) - 1
    return gelu_lut[(q_in + addr_bias) & addr_mask]


def activation(matrix: list[list[int]], cfg: Config) -> list[list[int]]:
    multiplier, shift, zero_point, use_dyadic = requant_params(cfg, P_MLP_GEMM1)
    if cfg.use_relu:
        return [
            [
                max(
                    0,
                    requant(
                        value,
                        shift,
                        multiplier=multiplier,
                        zero_point=zero_point,
                        use_dyadic=use_dyadic,
                    ),
                )
                for value in row
            ]
            for row in matrix
        ]
    gelu_lut = load_gelu_lut(cfg)
    return [
        [
            gelu_lut_apply(
                requant(
                    value,
                    shift,
                    multiplier=multiplier,
                    zero_point=zero_point,
                    use_dyadic=use_dyadic,
                ),
                gelu_lut,
                cfg.data_width,
            )
            for value in row
        ]
        for row in matrix
    ]


def layer_norm_matrix(
    matrix: list[list[int]], m_gamma: list[int], b_int: list[int], cfg: Config
) -> list[list[int]]:
    return [
        layer_norm_op_c2(row, m_gamma, b_int, cfg.ln_n_gamma, cfg.ln_z_x, cfg.ln_z_y)
        for row in matrix
    ]


def build_exp_lut_py(w: int = 8, input_range: float = 12.0, exp_addr_width: int = 6) -> list[int]:
    precision = (1 << w) - 1
    lut = []
    for index in range(1 << exp_addr_width):
        actual_x_abs = index << (w - exp_addr_width)
        value_float = actual_x_abs * (input_range / precision)
        lut.append(max(0, min(precision, int(round(math.exp(-value_float) * precision)))))
    return lut


def build_sigma_lut_py(
    w: int = 8,
    input_range: float = 12.0,
    vector_dim: int = 49,
    sigma_addr1_width: int = 6,
    sigma_addr2_width: int = 8,
) -> list[list[int]]:
    precision = (1 << w) - 1
    sum_width = w + math.ceil(math.log2(vector_dim)) + 1
    lut = []
    for sum_index in range(1 << sigma_addr2_width):
        actual_sum = sum_index << (sum_width - sigma_addr2_width)
        actual_sum = actual_sum or 1
        row = []
        for elem_index in range(1 << sigma_addr1_width):
            actual_x_abs = elem_index << (w - sigma_addr1_width)
            value_float = actual_x_abs * (input_range / precision)
            exp_value = math.exp(-value_float)
            sum_float = actual_sum / precision
            row.append(max(0, min(precision, int(round((exp_value / sum_float) * precision)))))
        lut.append(row)
    return lut


def load_softmax_luts(cfg: Config) -> tuple[list[int], list[list[int]]]:
    if build_exp_lut is not None and build_sigma_lut is not None:
        exp_lut = [
            int(value)
            for value in build_exp_lut(
                w=cfg.data_width,
                input_range=cfg.softmax_input_range,
                exp_addr_width=cfg.softmax_exp_addr_width,
            )
        ]
        sigma_lut_raw = build_sigma_lut(
            w=cfg.data_width,
            input_range=cfg.softmax_input_range,
            vector_dim=cfg.m_dim,
            sigma_addr1_width=cfg.softmax_sigma_addr1_width,
            sigma_addr2_width=cfg.softmax_sigma_addr2_width,
        )
        sigma_lut = [[int(value) for value in row] for row in sigma_lut_raw.tolist()]
        return exp_lut, sigma_lut
    return (
        build_exp_lut_py(
            w=cfg.data_width,
            input_range=cfg.softmax_input_range,
            exp_addr_width=cfg.softmax_exp_addr_width,
        ),
        build_sigma_lut_py(
            w=cfg.data_width,
            input_range=cfg.softmax_input_range,
            vector_dim=cfg.m_dim,
            sigma_addr1_width=cfg.softmax_sigma_addr1_width,
            sigma_addr2_width=cfg.softmax_sigma_addr2_width,
        ),
    )


def scale_softmax_code(x_abs_raw: int, cfg: Config) -> int:
    precision = (1 << cfg.data_width) - 1
    scaled = int(x_abs_raw) * int(cfg.softmax_input_scale_m)

    if cfg.softmax_input_scale_shift > 0:
        half = 1 << (cfg.softmax_input_scale_shift - 1)
        scaled = (scaled + half) >> cfg.softmax_input_scale_shift
    elif cfg.softmax_input_scale_shift < 0:
        scaled <<= -cfg.softmax_input_scale_shift

    return max(0, min(precision, scaled))


def gating_mask_for_query(query_idx: int, cfg: Config) -> list[bool]:
    q_row = query_idx // cfg.window_size
    q_col = query_idx % cfg.window_size
    boundary = cfg.window_size - cfg.shift_size
    q_zone = (
        bool(cfg.am_is_last_row_win and q_row >= boundary),
        bool(cfg.am_is_last_col_win and q_col >= boundary),
    )
    mask = []
    for key_idx in range(cfg.m_dim):
        key_row = key_idx // cfg.window_size
        key_col = key_idx % cfg.window_size
        key_zone = (
            bool(cfg.am_is_last_row_win and key_row >= boundary),
            bool(cfg.am_is_last_col_win and key_col >= boundary),
        )
        mask.append(q_zone == key_zone)
    return mask


def softmax_lut_row(row: list[int], valid_mask: list[bool], exp_lut: list[int], sigma_lut: list[list[int]], cfg: Config) -> list[int]:
    assert len(row) == cfg.m_dim
    assert len(valid_mask) == cfg.m_dim
    masked_indices = [idx for idx, valid in enumerate(valid_mask) if valid]
    max_value = max(row[idx] for idx in masked_indices) if masked_indices else -128
    precision = (1 << cfg.data_width) - 1
    normalized = [to_i8(value - max_value) for value in row]
    raw_x_abs = [(-value) & precision for value in normalized]
    scaled_x_abs = [scale_softmax_code(value, cfg) for value in raw_x_abs]

    exp_shift = max(cfg.data_width - cfg.softmax_exp_addr_width, 0)
    exp_values = [
        exp_lut[min((1 << cfg.softmax_exp_addr_width) - 1, value >> exp_shift)]
        for value in scaled_x_abs
    ]
    row_sum = sum(exp_values[idx] for idx in masked_indices)
    sum_width = cfg.data_width + math.ceil(math.log2(cfg.m_dim)) + 1
    sum_shift = max(sum_width - cfg.softmax_sigma_addr2_width, 0)
    sum_index = min((1 << cfg.softmax_sigma_addr2_width) - 1, row_sum >> sum_shift)

    out = []
    elem_shift = max(cfg.data_width - cfg.softmax_sigma_addr1_width, 0)
    for idx, value in enumerate(scaled_x_abs):
        if not valid_mask[idx]:
            out.append(0)
        else:
            elem_index = min((1 << cfg.softmax_sigma_addr1_width) - 1, value >> elem_shift)
            out.append(int(sigma_lut[sum_index][elem_index]))
    return out


def softmax_matrix(scores_i8: list[list[int]], cfg: Config) -> list[list[int]]:
    exp_lut, sigma_lut = load_softmax_luts(cfg)
    return [
        softmax_lut_row(row, gating_mask_for_query(row_idx, cfg), exp_lut, sigma_lut, cfg)
        for row_idx, row in enumerate(scores_i8)
    ]


def random_matrix(rng: random.Random, rows: int, cols: int, low: int, high: int) -> list[list[int]]:
    return [[rng.randint(low, high) for _ in range(cols)] for _ in range(rows)]


def random_vector(rng: random.Random, length: int, low: int, high: int) -> list[int]:
    return [rng.randint(low, high) for _ in range(length)]


def flatten(matrix: list[list[int]]) -> list[int]:
    return [value for row in matrix for value in row]


def fmib_col_image(x_matrix: list[list[int]], cfg: Config) -> list[int]:
    image = []
    for m_tile in range(cfg.m_tiles):
        for col in range(cfg.c_dim):
            for lane in range(cfg.sa_dim):
                row = m_tile * cfg.sa_dim + lane
                image.append(x_matrix[row][col] if row < cfg.m_dim else 0)
    return image


def write_i8_mem(path: Path, values: list[int]) -> None:
    path.write_text("".join(f"{value & 0xFF:02x}\n" for value in values))


def write_i32_txt(path: Path, matrix: list[list[int]]) -> None:
    path.write_text("".join(" ".join(str(value) for value in row) + "\n" for row in matrix))


def pack_param_row_hex_dynamic(gamma_chunk: list[int], beta_chunk: list[int]) -> str:
    if len(gamma_chunk) != len(beta_chunk):
        raise ValueError("LayerNorm gamma/beta chunks must have equal length")

    word = 0
    for index, value in enumerate(gamma_chunk):
        word |= (value & 0xFF) << (index * 8)

    beta_base = len(gamma_chunk) * 8
    for index, value in enumerate(beta_chunk):
        word |= (value & 0xFFFF) << (beta_base + index * 16)

    row_width = beta_base + len(beta_chunk) * 16
    return f"{word:0{(row_width + 3) // 4}x}"


def write_param_rows(path: Path, m_gamma: list[int], b_int: list[int], cfg: Config) -> None:
    lines = []
    for chunk in range(cfg.ln_num_chunks):
        start = chunk * cfg.sa_dim
        stop = start + cfg.sa_dim
        lines.append(pack_param_row_hex_dynamic(m_gamma[start:stop], b_int[start:stop]))
    path.write_text("\n".join(lines) + "\n")


def make_config_words(cfg: Config) -> list[int]:
    words = [0 for _ in range(64)]
    words[2] = cfg.m_dim
    words[3] = cfg.c_dim
    words[4] = cfg.c_mlp_dim
    words[5] = cfg.num_heads
    words[6] = cfg.head_dim
    words[7] = cfg.use_relu
    words[8] = cfg.requant_shift
    words[9] = cfg.gelu_q_scale & 0xFFFF
    words[17] = cfg.ln_num_chunks
    words[18] = pack_cfg_word(cfg.ln_z_x, cfg.ln_z_y, cfg.ln_n_gamma)
    words[23] = cfg.am_is_last_row_win
    words[24] = cfg.am_is_last_col_win
    words[39] = cfg.softmax_input_scale_m & 0xFFFFFFFF
    words[40] = cfg.softmax_input_scale_shift & 0xFF
    return words


def write_config_words(path: Path, words: list[int]) -> None:
    path.write_text("".join(f"{word & 0xFFFFFFFF:08x}\n" for word in words))


def write_trace_set(out_dir: Path, name: str, matrix: list[list[int]]) -> None:
    write_i32_txt(out_dir / f"trace_{name}.txt", matrix)
    write_i8_mem(out_dir / f"trace_{name}.mem", [to_i8(value) for value in flatten(matrix)])


def copy_lookup_tables(out_dir: Path) -> None:
    lut_files = (
        REPO_ROOT / "rtl" / "softmax" / "lut_based" / "exp_lut.mem",
        REPO_ROOT / "rtl" / "softmax" / "lut_based" / "sigma_lut.mem",
        REPO_ROOT / "rtl" / "gelu" / "lut_based" / "gelu_lut.mem",
    )
    for src in lut_files:
        if src.exists():
            shutil.copyfile(src, out_dir / src.name)


def run_model(cfg: Config) -> dict[str, object]:
    if cfg.m_dim != cfg.window_size * cfg.window_size:
        raise ValueError("m_dim must equal window_size^2 for the attention mask model")
    if cfg.c_dim % cfg.sa_dim != 0 or cfg.c_mlp_dim % cfg.sa_dim != 0:
        raise ValueError("c_dim and c_mlp_dim must be multiples of sa_dim")
    if cfg.num_heads * cfg.head_dim != cfg.c_dim:
        raise ValueError("num_heads * head_dim must equal c_dim")

    rng = random.Random(cfg.seed)

    x = random_matrix(rng, cfg.m_dim, cfg.c_dim, -4, 4)

    w_q = random_matrix(rng, cfg.c_dim, cfg.c_dim, -2, 2)
    w_k = random_matrix(rng, cfg.c_dim, cfg.c_dim, -2, 2)
    w_v = random_matrix(rng, cfg.c_dim, cfg.c_dim, -2, 2)
    w_o = random_matrix(rng, cfg.c_dim, cfg.c_dim, -2, 2)
    w_m1 = random_matrix(rng, cfg.c_dim, cfg.c_mlp_dim, -1, 1)
    w_m2 = random_matrix(rng, cfg.c_mlp_dim, cfg.c_dim, -1, 1)

    b_q = random_vector(rng, cfg.c_dim, -4, 4)
    b_k = random_vector(rng, cfg.c_dim, -4, 4)
    b_v = random_vector(rng, cfg.c_dim, -4, 4)
    b_m1 = random_vector(rng, cfg.c_mlp_dim, -3, 3)
    b_m2 = random_vector(rng, cfg.c_dim, -3, 3)

    gamma1 = [16 + rng.randint(-2, 2) for _ in range(cfg.c_dim)]
    beta1 = [rng.randint(-2, 2) for _ in range(cfg.c_dim)]
    gamma2 = [16 + rng.randint(-2, 2) for _ in range(cfg.c_dim)]
    beta2 = [rng.randint(-2, 2) for _ in range(cfg.c_dim)]

    norm1 = layer_norm_matrix(x, gamma1, beta1, cfg)

    q_acc = add_bias(matmul_int(norm1, w_q), b_q)
    k_acc = add_bias(matmul_int(norm1, w_k), b_k)
    v_acc = add_bias(matmul_int(norm1, w_v), b_v)
    q = requant_matrix_phase(q_acc, cfg, P_QKV_Q)
    k = requant_matrix_phase(k_acc, cfg, P_QKV_K)
    v = requant_matrix_phase(v_acc, cfg, P_QKV_V)

    softmax_rows_by_head: list[list[list[int]]] = []
    score_rows_by_head: list[list[list[int]]] = []
    z = [[0 for _ in range(cfg.c_dim)] for _ in range(cfg.m_dim)]

    for head in range(cfg.num_heads):
        col0 = head * cfg.head_dim
        col1 = col0 + cfg.head_dim
        q_head = [row[col0:col1] for row in q]
        k_head = [row[col0:col1] for row in k]
        v_head = [row[col0:col1] for row in v]
        scores = matmul_int(q_head, [list(col) for col in zip(*k_head)])
        scores_i8 = requant_matrix_phase(scores, cfg, P_S)
        probs = softmax_matrix(scores_i8, cfg)
        z_head_acc = matmul_int(probs, v_head)
        z_head = requant_matrix_phase(z_head_acc, cfg, P_V)
        for row in range(cfg.m_dim):
            z[row][col0:col1] = z_head[row]
        score_rows_by_head.append(scores_i8)
        softmax_rows_by_head.append(probs)

    proj_acc = add_residual(matmul_int(z, w_o), x)
    proj_norm_in = requant_matrix_phase(proj_acc, cfg, P_PROJ)
    norm2 = layer_norm_matrix(proj_norm_in, gamma2, beta2, cfg)

    mlp1_acc = add_bias(matmul_int(norm2, w_m1), b_m1)
    mlp_act = activation(mlp1_acc, cfg)
    # OB now retains the post-requant PROJ image, so MLP2's residual add reuses
    # the INT8 value that also feeds the second LayerNorm.
    mlp2_acc = add_residual(add_bias(matmul_int(mlp_act, w_m2), b_m2), proj_norm_in)
    final = requant_matrix_phase(mlp2_acc, cfg, P_MLP_GEMM2)

    return {
        "inputs": {
            "x": x,
            "w_q": w_q,
            "w_k": w_k,
            "w_v": w_v,
            "w_o": w_o,
            "w_m1": w_m1,
            "w_m2": w_m2,
            "b_q": b_q,
            "b_k": b_k,
            "b_v": b_v,
            "b_m1": b_m1,
            "b_m2": b_m2,
            "gamma1": gamma1,
            "beta1": beta1,
            "gamma2": gamma2,
            "beta2": beta2,
        },
        "traces": {
            "norm1": norm1,
            "q": q,
            "k": k,
            "v": v,
            "scores": [row for head_rows in score_rows_by_head for row in head_rows],
            "softmax": [row for head_rows in softmax_rows_by_head for row in head_rows],
            "z": z,
            "proj_ln_input": proj_norm_in,
            "norm2": norm2,
            "mlp1_acc": mlp1_acc,
            "mlp_act": mlp_act,
            "mlp2_ln_input": mlp2_acc,
            "final": final,
        },
        "final": final,
    }


def emit_vectors(model: dict[str, object], cfg: Config, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    inputs = model["inputs"]
    traces = model["traces"]
    assert isinstance(inputs, dict) and isinstance(traces, dict)

    write_i8_mem(out_dir / "input_x.mem", flatten(inputs["x"]))
    write_i8_mem(out_dir / "fmib_x_col.mem", fmib_col_image(inputs["x"], cfg))

    for name in ("w_q", "w_k", "w_v", "w_o", "w_m1", "w_m2"):
        write_i8_mem(out_dir / f"{name}.mem", flatten(inputs[name]))
    for name in ("b_q", "b_k", "b_v", "b_m1", "b_m2"):
        write_i8_mem(out_dir / f"{name}.mem", inputs[name])

    write_param_rows(out_dir / "ln1_params.mem", inputs["gamma1"], inputs["beta1"], cfg)
    write_param_rows(out_dir / "ln2_params.mem", inputs["gamma2"], inputs["beta2"], cfg)
    write_i8_mem(out_dir / "expected_final.mem", flatten(model["final"]))

    for trace_name, matrix in traces.items():
        write_trace_set(out_dir, trace_name, matrix)

    words = make_config_words(cfg)
    write_config_words(out_dir / "config_words.mem", words)
    copy_lookup_tables(out_dir)

    slot_words = cfg.m_dim * cfg.c_mlp_chunks
    manifest = {
        "config": asdict(cfg) | {"ln_num_chunks": cfg.ln_num_chunks},
        "cfg_word_indices": {
            "M": 2,
            "C": 3,
            "C_MLP": 4,
            "NUM_HEADS": 5,
            "HEAD_DIM": 6,
            "USE_RELU": 7,
            "REQUANT_SHIFT": 8,
            "GELU_Q_SCALE": 9,
            "LN_NUM_CHUNKS": 17,
            "LN_CFG": 18,
            "AM_IS_LAST_ROW_WIN": 23,
            "AM_IS_LAST_COL_WIN": 24,
        },
        "xfer_order": {
            "weights": ["w_q", "w_k", "w_v", "w_o", "w_m1", "w_m2"],
            "bias": ["b_q", "b_k", "b_v", "b_m1", "b_m2"],
            "ln_params": ["ln1_params", "ln2_params"],
        },
        "testbench_memory_map_words": {
            "fmib_row_stride": cfg.c_dim,
            "wt_row_stride": cfg.c_mlp_dim,
            "bias_row_stride": cfg.c_mlp_dim,
            "ob_row_stride": cfg.c_mlp_dim,
            "ab_row_stride": cfg.c_mlp_dim,
            "bias_bases": {
                "q": 0,
                "k": cfg.c_chunks,
                "v": 2 * cfg.c_chunks,
                "m1": 3 * cfg.c_chunks,
                "m2": 3 * cfg.c_chunks + cfg.c_mlp_chunks,
            },
            "ab_bases": {
                "q": 0,
                "k": slot_words,
                "v": 2 * slot_words,
                "s": 3 * slot_words,
                "z": 4 * slot_words,
                "n1": 5 * slot_words,
                "h": 6 * slot_words,
                "out": 7 * slot_words,
            },
        },
        "notes": [
            "FMIB preload image is column-vector-by-M-tile because processing_core writes FMIB in COL mode.",
            "Weights and biases are row-major byte streams; the TB maps them to SA_DIM-wide preload beats.",
            "Softmax and GELU LUT files are copied beside vectors for simulator runs that need explicit ROM reloads.",
            "Config word 9 (GELU_Q_SCALE) is retained for register-map compatibility but ignored by the LUT GELU datapath.",
        ],
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--seed", type=lambda value: int(value, 0), default=Config.seed)
    parser.add_argument("--use-relu", action="store_true", help="Use ReLU instead of Swin/GELU MLP activation")
    parser.add_argument("--last-row-window", action="store_true", help="Enable shifted-window bottom-edge attention mask")
    parser.add_argument("--last-col-window", action="store_true", help="Enable shifted-window right-edge attention mask")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = Config(
        seed=args.seed,
        use_relu=1 if args.use_relu else 0,
        am_is_last_row_win=1 if args.last_row_window else 0,
        am_is_last_col_win=1 if args.last_col_window else 0,
    )
    model = run_model(cfg)
    emit_vectors(model, cfg, args.out_dir)

    flat_final = flatten(model["final"])
    nonzero = sum(1 for value in flat_final if value != 0)
    print(f"[gen_verify] wrote vectors to {args.out_dir}")
    print(
        f"  Swin-T window: M={cfg.m_dim}, C={cfg.c_dim}, C_mlp={cfg.c_mlp_dim}, "
        f"heads={cfg.num_heads}, head_dim={cfg.head_dim}"
    )
    print(f"  activation={'ReLU' if cfg.use_relu else 'GELU'}, requant_shift={cfg.requant_shift}")
    print(f"  expected_final nonzero={nonzero}/{len(flat_final)}")


if __name__ == "__main__":
    main()
