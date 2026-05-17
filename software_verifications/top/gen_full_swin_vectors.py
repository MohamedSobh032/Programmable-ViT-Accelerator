#!/usr/bin/env python3
"""Generate full trace-driven Swin-Tiny vectors for the top-level RTL scheduler."""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import pickle
import random
import re
import shutil
import sys
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch


REPO_ROOT = Path(__file__).resolve().parents[2]
TOP_DIR = Path(__file__).resolve().parent
SW_SIM_DIR = REPO_ROOT / "sw_simulation_final"
DEFAULT_TRACE = SW_SIM_DIR / "quant_trace.pkl"
DEFAULT_OUT_DIR = TOP_DIR / "full_swin_vectors"

WINDOW_SIZE = 7
SHIFT_SIZE = 3
PHASE_COUNT = 16
MAX_REQUANT_CHANNELS = 3072
MAX_STAGE_CHANNELS = 768
SOFTMAX_INPUT_RANGE = 12.0

sys.path.insert(0, str(TOP_DIR))

from gen_verify import (  # noqa: E402
    Config,
    P_MLP_GEMM1,
    P_MLP_GEMM2,
    P_PROJ,
    P_QKV_K,
    P_QKV_Q,
    P_QKV_V,
    P_S,
    P_V,
    as_int_list,
    compute_requant_fixed_point,
    fmib_col_image,
    make_config_words,
    nested_int,
    padded_rows,
    qlinear_effective_bias,
    qlinear_weights_hw,
    requantize,
    tensor_data,
    write_config_words,
    write_i32_mem,
    write_i32_vector_padded,
    write_i8_matrix_mem,
    write_i8_mem,
    write_param_rows,
    write_phase_requant,
    write_residual_config,
)


BLOCK_NAME_RE = re.compile(r"layers\.(\d+)\.blocks\.(\d+)\.")


@dataclass(frozen=True)
class BlockCapture:
    output: torch.Tensor
    s_res2: float
    z_res2: int
    shift_size: int


@dataclass(frozen=True)
class BlockInfo:
    stage: int
    block: int
    h_dim: int
    w_dim: int
    c_dim: int
    c_mlp_dim: int
    num_heads: int
    head_dim: int
    num_windows: int
    shift_size: int
    is_stage_final: bool
    global_input: torch.Tensor
    global_output: torch.Tensor
    global_output_scale: float
    global_output_zero_point: int
    norm1: dict[str, Any]
    qkv: dict[str, Any]
    softmax: dict[str, Any]
    proj: dict[str, Any]
    norm2: dict[str, Any]
    fc1: dict[str, Any]
    act: dict[str, Any]
    fc2: dict[str, Any]


@contextmanager
def pushd(path: Path):
    old_cwd = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old_cwd)


def load_module(module_name: str, module_path: Path):
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load {module_name} from {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_ln_golden = load_module(
    "ln_golden_gen_full",
    REPO_ROOT / "software_verifications" / "layernorm" / "ln_golden_gen.py",
)
pack_cfg_word = _ln_golden.pack_cfg_word


def load_payload(trace_path: Path) -> dict[str, Any]:
    with trace_path.open("rb") as handle:
        payload = pickle.load(handle)
    if not isinstance(payload, dict) or "trace" not in payload:
        raise ValueError(f"Unexpected trace payload at {trace_path}")
    return payload


def read_notebook_cell_source(notebook_path: Path, index: int) -> str:
    notebook = json.loads(notebook_path.read_text())
    return "".join(notebook["cells"][index]["source"])


def load_quantized_runtime() -> dict[str, Any]:
    notebook_path = SW_SIM_DIR / "quant_swin_hw.ipynb"
    namespace: dict[str, Any] = {"__name__": "quant_swin_hw_runtime"}

    cell_sources = [
        read_notebook_cell_source(notebook_path, 2),
        read_notebook_cell_source(notebook_path, 4),
        read_notebook_cell_source(notebook_path, 6),
        read_notebook_cell_source(notebook_path, 8),
        read_notebook_cell_source(notebook_path, 10),
        read_notebook_cell_source(notebook_path, 12),
        read_notebook_cell_source(notebook_path, 14),
        read_notebook_cell_source(notebook_path, 16).split(
            "train_loader, val_loader = get_cifar10_loaders()",
            1,
        )[0],
    ]

    with pushd(SW_SIM_DIR):
        for source in cell_sources:
            exec(source, namespace)

    return namespace


def set_deterministic(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def reconstruct_stage_final_blocks(payload: dict[str, Any]) -> dict[tuple[int, int], BlockCapture]:
    runtime = load_quantized_runtime()
    seed = int(payload.get("metadata", {}).get("seed", 42))
    set_deterministic(seed)

    build_swin_tiny = runtime["build_swin_tiny"]
    get_cifar10_loaders = runtime["get_cifar10_loaders"]
    replace_swin_blocks = runtime["replace_swin_blocks"]
    device = runtime["DEVICE"]
    calib_batches = int(runtime["CALIB_BATCHES"])

    with pushd(SW_SIM_DIR):
        model = build_swin_tiny(num_classes=runtime["NUM_CLASSES"], pretrained=True).to(device)
        model.load_checkpoint(runtime["CHECKPOINT_PATH"])
        replace_swin_blocks(model)
        _, val_loader = get_cifar10_loaders(num_workers=0, data_root="./data")

        model.model_open_calibrate()
        model.eval()
        with torch.no_grad():
            for index, (images, _) in enumerate(val_loader):
                if index >= calib_batches:
                    break
                model(images.to(device))

        model.model_open_last_calibrate()
        with torch.no_grad():
            for index, (images, _) in enumerate(val_loader):
                if index >= 1:
                    break
                model(images.to(device))

    model.model_close_calibrate()
    model.freeze_blocks()
    model.model_set_quant(True)
    model.eval()

    trace = payload["trace"]
    qkv_trace = tensor_data(trace["layers.0.blocks.0.attn.qkv"], "q_output").cpu()
    qkv_capture: dict[str, torch.Tensor] = {}
    block_capture: dict[tuple[int, int], BlockCapture] = {}
    hook_handles = []

    for stage_index, layer in enumerate(model.layers):
        for block_index, block in enumerate(layer.blocks):
            name = f"layers.{stage_index}.blocks.{block_index}"

            def _make_block_hook(stage: int, block_id: int):
                def _hook(mod, _inp, out):
                    block_capture[(stage, block_id)] = BlockCapture(
                        output=out.detach().cpu(),
                        s_res2=float(mod.s_res2.item()),
                        z_res2=int(mod.z_res2.item()),
                        shift_size=int(mod.shift_size),
                    )

                return _hook

            hook_handles.append(block.register_forward_hook(_make_block_hook(stage_index, block_index)))

            if stage_index == 0 and block_index == 0:
                def _qkv_hook(_mod, _inp, out):
                    qkv_capture["layers.0.blocks.0"] = out.detach().cpu()

                hook_handles.append(block.attn.qkv.register_forward_hook(_qkv_hook))

    input_image = payload["input_image"].to(device)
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
            "Notebook reconstruction diverged from quant_trace.pkl for "
            f"layers.0.blocks.0.attn.qkv ({mismatch_count} mismatches)"
        )

    return block_capture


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


def window_partition_tensor(tokens: torch.Tensor, height: int, width: int, shift_size: int) -> torch.Tensor:
    reshaped = tokens.reshape(1, height, width, -1)
    if shift_size > 0:
        reshaped = torch.roll(reshaped, shifts=(-shift_size, -shift_size), dims=(1, 2))
    reshaped = reshaped.view(
        1,
        height // WINDOW_SIZE,
        WINDOW_SIZE,
        width // WINDOW_SIZE,
        WINDOW_SIZE,
        -1,
    )
    return reshaped.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, WINDOW_SIZE * WINDOW_SIZE, tokens.shape[-1])


def scatter_index_windows(height: int, width: int, shift_size: int) -> list[list[int]]:
    grid = torch.arange(height * width, dtype=torch.long).view(1, height, width, 1)
    if shift_size > 0:
        grid = torch.roll(grid, shifts=(-shift_size, -shift_size), dims=(1, 2))
    grid = grid.view(
        1,
        height // WINDOW_SIZE,
        WINDOW_SIZE,
        width // WINDOW_SIZE,
        WINDOW_SIZE,
        1,
    )
    windows = grid.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, WINDOW_SIZE * WINDOW_SIZE)
    return [[int(value) for value in row.tolist()] for row in windows]


def block_entries(trace: dict[str, Any], stage: int, block: int) -> dict[str, Any]:
    prefix = f"layers.{stage}.blocks.{block}"
    return {
        "norm1": trace[f"{prefix}.norm1"],
        "qkv": trace[f"{prefix}.attn.qkv"],
        "softmax": trace[f"{prefix}.attn.softmax"],
        "proj": trace[f"{prefix}.attn.proj"],
        "norm2": trace[f"{prefix}.norm2"],
        "fc1": trace[f"{prefix}.mlp.fc1"],
        "act": trace[f"{prefix}.mlp.act"],
        "fc2": trace[f"{prefix}.mlp.fc2"],
    }


def collect_block_infos(trace: dict[str, Any], captures: dict[tuple[int, int], BlockCapture]) -> list[BlockInfo]:
    stage_depths = collect_stage_depths(trace)
    infos: list[BlockInfo] = []

    for stage in sorted(stage_depths):
        depth = stage_depths[stage]
        for block in range(depth):
            entries = block_entries(trace, stage, block)
            global_input = tensor_data(entries["norm1"], "q_input")[0].to(torch.int8).cpu()
            token_count, c_dim = global_input.shape
            side = int(math.isqrt(token_count))
            if side * side != token_count:
                raise ValueError(f"Stage {stage} block {block} is not square: {token_count} tokens")

            qkv_input = tensor_data(entries["qkv"], "q_input")
            num_windows = int(qkv_input.shape[0])
            num_heads = int(tensor_data(entries["softmax"], "q_input").shape[1])
            head_dim = c_dim // num_heads
            c_mlp_dim = int(tensor_data(entries["fc1"], "q_output").shape[-1])
            shift_size = SHIFT_SIZE if (block % 2 == 1 and side > WINDOW_SIZE) else 0
            is_stage_final = block == depth - 1

            if not is_stage_final:
                next_input = tensor_data(trace[f"layers.{stage}.blocks.{block + 1}.norm1"], "q_input")[0].to(torch.int8).cpu()
                global_output = next_input
                output_scale = float(trace[f"layers.{stage}.blocks.{block + 1}.norm1"]["scale_in"])
                output_zero_point = int(trace[f"layers.{stage}.blocks.{block + 1}.norm1"]["zp_in"])
            else:
                capture = captures[(stage, block)]
                global_output = capture.output[0].to(torch.int8).cpu()
                output_scale = capture.s_res2
                output_zero_point = capture.z_res2

            infos.append(
                BlockInfo(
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
                    norm1=entries["norm1"],
                    qkv=entries["qkv"],
                    softmax=entries["softmax"],
                    proj=entries["proj"],
                    norm2=entries["norm2"],
                    fc1=entries["fc1"],
                    act=entries["act"],
                    fc2=entries["fc2"],
                )
            )

    return infos


def build_phase_requant(info: BlockInfo) -> dict[str, list[list[int]]]:
    multipliers = [[1 for _ in range(MAX_REQUANT_CHANNELS)] for _ in range(PHASE_COUNT)]
    shifts = [[0 for _ in range(MAX_REQUANT_CHANNELS)] for _ in range(PHASE_COUNT)]
    zps = [[0 for _ in range(MAX_REQUANT_CHANNELS)] for _ in range(PHASE_COUNT)]
    use_dyadic = [[0 for _ in range(MAX_REQUANT_CHANNELS)] for _ in range(PHASE_COUNT)]

    def set_channels(phase: int, multiplier: torch.Tensor, shift: torch.Tensor, zp: int, count: int) -> None:
        mult_list = [int(value) for value in multiplier.reshape(-1).tolist()]
        shift_list = [int(value) for value in shift.reshape(-1).tolist()]
        if len(mult_list) == 1:
            mult_list *= count
            shift_list *= count
        for channel in range(count):
            multipliers[phase][channel] = mult_list[channel]
            shifts[phase][channel] = shift_list[channel]
            zps[phase][channel] = int(zp)
            use_dyadic[phase][channel] = 1

    qkv_m = tensor_data(info.qkv, "m_int")
    qkv_s = tensor_data(info.qkv, "shift")
    set_channels(P_QKV_Q, qkv_m[0:info.c_dim], qkv_s[0:info.c_dim], 0, info.c_dim)
    set_channels(P_QKV_K, qkv_m[info.c_dim:2 * info.c_dim], qkv_s[info.c_dim:2 * info.c_dim], 0, info.c_dim)
    set_channels(P_QKV_V, qkv_m[2 * info.c_dim:3 * info.c_dim], qkv_s[2 * info.c_dim:3 * info.c_dim], 0, info.c_dim)

    ratio_qk = (float(info.qkv["scale_out"]) * float(info.qkv["scale_out"]))
    ratio_qk *= 1.0 / math.sqrt(info.head_dim)
    ratio_qk /= float(info.softmax["scale_in"])
    qk_multiplier, qk_shift = compute_requant_fixed_point(torch.tensor([ratio_qk]))
    set_channels(P_S, qk_multiplier, qk_shift, 0, WINDOW_SIZE * WINDOW_SIZE)

    ratio_av = float(info.qkv["scale_out"]) / (float(info.proj["scale_in"]) * 255.0)
    av_multiplier, av_shift = compute_requant_fixed_point(torch.tensor([ratio_av]))
    set_channels(P_V, av_multiplier, av_shift, int(info.proj["zp_in"]), info.head_dim)

    set_channels(P_PROJ, tensor_data(info.proj, "m_int"), tensor_data(info.proj, "shift"), int(info.proj["zp_out"]), info.c_dim)
    set_channels(P_MLP_GEMM1, tensor_data(info.fc1, "m_int"), tensor_data(info.fc1, "shift"), int(info.fc1["zp_out"]), info.c_mlp_dim)
    set_channels(P_MLP_GEMM2, tensor_data(info.fc2, "m_int"), tensor_data(info.fc2, "shift"), int(info.fc2["zp_out"]), info.c_dim)

    return {
        "multiplier": multipliers,
        "shift": shifts,
        "zero_point": zps,
        "use_dyadic": use_dyadic,
        "m_qk": [int(qk_multiplier.item())],
        "s_qk": [int(qk_shift.item())],
    }


def residual_params(info: BlockInfo) -> list[dict[str, int]]:
    def fixed_point(ratio: float) -> tuple[int, int]:
        multiplier, shift = compute_requant_fixed_point(torch.tensor([ratio]))
        return int(multiplier.item()), int(shift.item())

    res1_scale = float(info.norm2["scale_in"])
    out_scale = float(info.global_output_scale)

    r1a_m, r1a_s = fixed_point(float(info.norm1["scale_in"]) / res1_scale)
    r1b_m, r1b_s = fixed_point(float(info.proj["scale_out"]) / res1_scale)
    r2a_m, r2a_s = fixed_point(res1_scale / out_scale)
    r2b_m, r2b_s = fixed_point(float(info.fc2["scale_out"]) / out_scale)

    return [
        {
            "enable": 1,
            "a_m": r1a_m,
            "a_s": r1a_s,
            "a_zp": int(info.norm1["zp_in"]),
            "b_m": r1b_m,
            "b_s": r1b_s,
            "b_zp": int(info.proj["zp_out"]),
            "out_zp": int(info.norm2["zp_in"]),
        },
        {
            "enable": 1,
            "a_m": r2a_m,
            "a_s": r2a_s,
            "a_zp": int(info.norm2["zp_in"]),
            "b_m": r2b_m,
            "b_s": r2b_s,
            "b_zp": int(info.fc2["zp_out"]),
            "out_zp": int(info.global_output_zero_point),
        },
    ]


def make_p_s_correction(info: BlockInfo, window_index: int, phase_requant_cfg: dict[str, list[list[int]]]) -> torch.Tensor:
    qkv_out = tensor_data(info.qkv, "q_output")[window_index].long()
    q_raw = qkv_out[:, 0:info.c_dim] - int(info.qkv["zp_out"])
    k_raw = qkv_out[:, info.c_dim:2 * info.c_dim] - int(info.qkv["zp_out"])
    logits_target = tensor_data(info.softmax, "q_input")[window_index].long()

    correction = torch.zeros((info.num_heads, WINDOW_SIZE * WINDOW_SIZE, WINDOW_SIZE * WINDOW_SIZE), dtype=torch.long)
    m_qk = torch.tensor([phase_requant_cfg["m_qk"][0]], dtype=torch.long)
    s_qk = torch.tensor([phase_requant_cfg["s_qk"][0]], dtype=torch.long)

    for head in range(info.num_heads):
        start = head * info.head_dim
        stop = start + info.head_dim
        q_head = q_raw[:, start:stop]
        k_head = k_raw[:, start:stop]
        acc = q_head.double().matmul(k_head.t().double()).long()
        base = requantize(acc, m_qk, s_qk, 0).clamp(-128, 127)
        correction[head] = logits_target[head] - base

    return correction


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


def write_scatter_indices(path: Path, indices: list[int]) -> None:
    path.write_text("".join(f"{index:04x}\n" for index in indices))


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


def write_block_shared(info: BlockInfo, block_dir: Path, phase_requant_cfg: dict[str, list[list[int]]]) -> None:
    cfg = make_cfg(info, 0)
    write_i8_mem(block_dir / "global_input.mem", [int(value) for value in info.global_input.reshape(-1).tolist()])
    write_i8_mem(block_dir / "expected_global.mem", [int(value) for value in info.global_output.reshape(-1).tolist()])

    write_i8_matrix_mem(block_dir / "w_q.mem", qlinear_weights_hw(info.qkv, slice(0, info.c_dim)))
    write_i8_matrix_mem(block_dir / "w_k.mem", qlinear_weights_hw(info.qkv, slice(info.c_dim, 2 * info.c_dim)))
    write_i8_matrix_mem(block_dir / "w_v.mem", qlinear_weights_hw(info.qkv, slice(2 * info.c_dim, 3 * info.c_dim)))
    write_i8_matrix_mem(block_dir / "w_o.mem", qlinear_weights_hw(info.proj))
    write_i8_matrix_mem(block_dir / "w_m1.mem", qlinear_weights_hw(info.fc1))
    write_i8_matrix_mem(block_dir / "w_m2.mem", qlinear_weights_hw(info.fc2))

    write_i32_vector_padded(block_dir / "b_q.mem", qlinear_effective_bias(info.qkv, slice(0, info.c_dim)), cfg)
    write_i32_vector_padded(block_dir / "b_k.mem", qlinear_effective_bias(info.qkv, slice(info.c_dim, 2 * info.c_dim)), cfg)
    write_i32_vector_padded(block_dir / "b_v.mem", qlinear_effective_bias(info.qkv, slice(2 * info.c_dim, 3 * info.c_dim)), cfg)
    write_i32_vector_padded(block_dir / "b_o.mem", qlinear_effective_bias(info.proj), cfg)
    write_i32_vector_padded(block_dir / "b_m1.mem", qlinear_effective_bias(info.fc1), cfg)
    write_i32_vector_padded(block_dir / "b_m2.mem", qlinear_effective_bias(info.fc2), cfg)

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
        "stage": info.stage,
        "block": info.block,
        "h_dim": info.h_dim,
        "w_dim": info.w_dim,
        "c_dim": info.c_dim,
        "c_mlp_dim": info.c_mlp_dim,
        "num_heads": info.num_heads,
        "head_dim": info.head_dim,
        "num_windows": info.num_windows,
        "shift_size": info.shift_size,
        "is_stage_final": info.is_stage_final,
        "global_output_scale": info.global_output_scale,
        "global_output_zero_point": info.global_output_zero_point,
    }
    (block_dir / "block_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def emit_window_vectors(info: BlockInfo, block_dir: Path, phase_requant_cfg: dict[str, list[list[int]]]) -> None:
    input_windows = window_partition_tensor(info.global_input.long(), info.h_dim, info.w_dim, info.shift_size).to(torch.int8)
    output_windows = window_partition_tensor(info.global_output.long(), info.h_dim, info.w_dim, info.shift_size).to(torch.int8)
    scatter_windows = scatter_index_windows(info.h_dim, info.w_dim, info.shift_size)

    for window_index in range(info.num_windows):
        window_dir = block_dir / f"w{window_index:03d}"
        window_dir.mkdir(parents=True, exist_ok=True)

        cfg = make_cfg(info, window_index)
        write_config_words(window_dir / "config_words.mem", make_config_words(cfg))
        write_i8_mem(window_dir / "fmib_x_col.mem", fmib_col_image(nested_int(input_windows[window_index].long()), cfg))
        write_i8_matrix_mem(window_dir / "expected_final.mem", output_windows[window_index])

        correction = make_p_s_correction(info, window_index, phase_requant_cfg)
        rpb_values: list[int] = []
        for head in correction:
            for row in head:
                rpb_values.extend(padded_rows(as_int_list(row), cfg.sa_dim, 0))
        write_i32_mem(window_dir / "b_rpb.mem", rpb_values)
        write_scatter_indices(window_dir / "scatter_indices.mem", scatter_windows[window_index])


def emit_vectors(payload: dict[str, Any], out_dir: Path) -> None:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    captures = reconstruct_stage_final_blocks(payload)
    trace = payload["trace"]
    blocks = collect_block_infos(trace, captures)

    top_manifest = {
        "trace_file": str(DEFAULT_TRACE.relative_to(REPO_ROOT)),
        "requant_channels": MAX_REQUANT_CHANNELS,
        "blocks": [],
    }

    for info in blocks:
        block_dir = out_dir / f"s{info.stage}_b{info.block}"
        block_dir.mkdir(parents=True, exist_ok=True)
        phase_requant_cfg = build_phase_requant(info)
        write_block_shared(info, block_dir, phase_requant_cfg)
        emit_window_vectors(info, block_dir, phase_requant_cfg)
        top_manifest["blocks"].append(
            {
                "stage": info.stage,
                "block": info.block,
                "num_windows": info.num_windows,
                "c_dim": info.c_dim,
                "c_mlp_dim": info.c_mlp_dim,
                "shift_size": info.shift_size,
                "is_stage_final": info.is_stage_final,
            }
        )

    (out_dir / "manifest.json").write_text(json.dumps(top_manifest, indent=2) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, default=DEFAULT_TRACE)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    payload = load_payload(args.trace)
    emit_vectors(payload, args.out_dir)
    print(f"[gen_full_swin_vectors] wrote full-system vectors to {args.out_dir}")


if __name__ == "__main__":
    main()