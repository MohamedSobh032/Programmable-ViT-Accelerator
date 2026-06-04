#!/usr/bin/env python3
import json
import sys
import time
from pathlib import Path

import numpy as np

HOST_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HOST_DIR))

import via2_boundary
import via2_orchestrator as orch
import via2_preprocess

VECTOR_ROOT = Path("storage") / "full_swin_vectors"
TRACE = Path("storage") / "quant_trace.json"
SLIM_TRACE = Path("storage") / "quant_trace_slim.json"
CHECKPOINT = Path("storage") / "swin_cifar10_slim.npz"


def trace_quant_source() -> Path:
    return SLIM_TRACE if SLIM_TRACE.exists() else TRACE


def compare(label, got_bytes, expected_bytes):
    if len(got_bytes) != len(expected_bytes):
        print(f"  FAIL {label}: length {len(got_bytes)} vs {len(expected_bytes)}")
        return False
    mismatches = 0
    off1 = 0
    for a, b in zip(got_bytes, expected_bytes, strict=True):
        if a != b:
            mismatches += 1
            sa = a if a < 128 else a - 256
            sb = b if b < 128 else b - 256
            if abs(sa - sb) == 1:
                off1 += 1
    if mismatches == 0:
        print(f"  PASS {label}: PERFECT MATCH ({len(got_bytes)} bytes)")
        return True
    else:
        mismatch_pct = mismatches / len(got_bytes) * 100
        print(
            f"  FAIL {label}: {mismatches} mismatches / {len(got_bytes)} "
            f"({mismatch_pct:.2f}%), off-by-1: {off1}"
        )
        return False


def check_patch_embed():
    print("\n[check_accel] === PatchEmbed ===")
    state = via2_boundary.load_state_dict(CHECKPOINT)
    image_tensor = via2_preprocess.trace_input_tensor(TRACE)

    weight = state["patch_embed.proj.weight"].astype(np.float32)
    bias = state["patch_embed.proj.bias"].astype(np.float32)
    norm_weight = state["patch_embed.norm.weight"].astype(np.float32)
    norm_bias = state["patch_embed.norm.bias"].astype(np.float32)
    scale, zp = via2_preprocess.stage0_quant_params(TRACE, SLIM_TRACE)

    t0 = time.time()
    np_result = via2_preprocess.patch_embed_activation(
        image_tensor=image_tensor,
        state=state,
        trace_path=TRACE,
        slim_trace_path=SLIM_TRACE,
    )
    t_np = time.time() - t0

    try:
        import via2_accel_wrapper

        if not via2_accel_wrapper.is_available():
            print("  SKIP: C accelerator not loaded")
            return True
        t0 = time.time()
        c_result = via2_accel_wrapper.patch_embed(
            image_tensor,
            weight,
            bias,
            norm_weight,
            norm_bias,
            scale,
            zp,
        )
        t_c = time.time() - t0
        print(f"  numpy: {t_np:.4f}s  C: {t_c:.4f}s  speedup: {t_np/t_c:.1f}x")
        return compare("PatchEmbed", c_result, np_result)
    except ImportError:
        print("  SKIP: via2_accel_wrapper not available")
        return True


def check_boundary(from_stage, to_stage):
    print(f"\n[check_accel] === Boundary s{from_stage}->s{to_stage} ===")
    state = via2_boundary.load_state_dict(CHECKPOINT)

    trace = json.loads(trace_quant_source().read_text())["trace"]
    to_norm1 = trace[f"layers.{to_stage}.blocks.0.norm1"]

    from_block = orch.sorted_stage_blocks(VECTOR_ROOT, from_stage)[-1]
    from_manifest = json.loads((from_block / "block_manifest.json").read_text())

    in_h = int(from_manifest["h_dim"])
    in_w = int(from_manifest["w_dim"])
    in_c = int(from_manifest["c_dim"])
    in_scale = float(from_manifest["global_output_scale"])
    in_zp = int(from_manifest["global_output_zero_point"])
    out_scale = float(to_norm1["scale_in"])
    out_zp = int(to_norm1["zp_in"])

    norm_weight = state[f"layers.{from_stage}.downsample.norm.weight"].astype(np.float32)
    norm_bias = state[f"layers.{from_stage}.downsample.norm.bias"].astype(np.float32)
    reduction_weight = state[f"layers.{from_stage}.downsample.reduction.weight"].astype(np.float32)

    input_bytes = orch.read_mem_bytes(from_block / "expected_global.mem")

    x_q = orch.signed_bytes_to_array(input_bytes)
    t0 = time.time()
    np_result = via2_boundary.transition_output(
        x_q,
        in_h,
        in_w,
        in_c,
        in_scale,
        in_zp,
        out_scale,
        out_zp,
        norm_weight,
        norm_bias,
        reduction_weight,
    )
    np_bytes = orch.array_to_u8_bytes(np_result)
    t_np = time.time() - t0

    try:
        import via2_accel_wrapper

        if not via2_accel_wrapper.is_available():
            print("  SKIP: C accelerator not loaded")
            return True
        t0 = time.time()
        c_bytes = via2_accel_wrapper.boundary_transition(
            input_bytes,
            in_h,
            in_w,
            in_c,
            in_scale,
            in_zp,
            out_scale,
            out_zp,
            norm_weight,
            norm_bias,
            reduction_weight,
        )
        t_c = time.time() - t0
        print(f"  numpy: {t_np:.4f}s  C: {t_c:.4f}s  speedup: {t_np/t_c:.1f}x")
        return compare(f"Boundary s{from_stage}->s{to_stage}", c_bytes, np_bytes)
    except ImportError:
        print("  SKIP: via2_accel_wrapper not available")
        return True


if __name__ == "__main__":
    all_pass = True
    all_pass &= check_patch_embed()
    all_pass &= check_boundary(0, 1)
    all_pass &= check_boundary(1, 2)
    all_pass &= check_boundary(2, 3)

    print("\n" + "=" * 50)
    if all_pass:
        print("[check_accel] ALL CHECKS PASSED")
    else:
        print("[check_accel] SOME CHECKS FAILED")
    sys.exit(0 if all_pass else 1)
