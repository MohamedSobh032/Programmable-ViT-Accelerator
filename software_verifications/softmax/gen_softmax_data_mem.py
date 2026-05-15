#!/usr/bin/env python3
from __future__ import annotations

import argparse
import random
from pathlib import Path
import torch

from lut_2d_softmax import ApproximateSoftmax

VECTOR_DIM = 49
DATA_WIDTH = 8


def to_u8(value: int) -> int:
    return value & 0xFF


def to_s8(value: int) -> int:
    value &= 0xFF
    return value - 256 if value >= 128 else value


def pack_values(values: list[int], width: int) -> int:
    packed = 0
    mask = (1 << width) - 1
    for i, value in enumerate(values):
        packed |= (value & mask) << (i * width)
    return packed


def run_approx_case(
    approx_sm: ApproximateSoftmax,
    in_vec_u8: list[int],
    mask_vec: list[int],
) -> list[int]:
    logits_q = torch.tensor([[to_s8(value) for value in in_vec_u8]], dtype=torch.int8)
    mask_t = torch.tensor([mask_vec], dtype=torch.bool)

    with torch.no_grad():
        q_out = approx_sm.forward_quantized(logits_q, mask=mask_t, return_quantized=True)

    return [int(value) for value in q_out[0].tolist()]


def build_cases(num_random: int, seed: int) -> list[tuple[list[int], list[int]]]:
    rng = random.Random(seed)

    cases: list[tuple[list[int], list[int]]] = []

    ramp = [to_u8(i - 24) for i in range(VECTOR_DIM)]
    cases.append((ramp, [0] * VECTOR_DIM))

    alternating = [to_u8(64 if i % 2 == 0 else -32) for i in range(VECTOR_DIM)]
    alt_mask = [1 if i % 3 == 0 else 0 for i in range(VECTOR_DIM)]
    if all(alt_mask):
        alt_mask[0] = 0
    cases.append((alternating, alt_mask))

    clustered = [to_u8(-80 + (i % 7) * 10) for i in range(VECTOR_DIM)]
    cluster_mask = [1 if (i >= 40) else 0 for i in range(VECTOR_DIM)]
    cases.append((clustered, cluster_mask))

    one_active = [to_u8(rng.randint(-128, 127)) for _ in range(VECTOR_DIM)]
    one_active_mask = [1] * VECTOR_DIM
    one_active_mask[VECTOR_DIM // 2] = 0
    cases.append((one_active, one_active_mask))

    for _ in range(num_random):
        vec = [to_u8(rng.randint(-128, 127)) for _ in range(VECTOR_DIM)]
        msk = [1 if rng.random() < 0.30 else 0 for _ in range(VECTOR_DIM)]
        if all(msk):
            msk[rng.randrange(VECTOR_DIM)] = 0
        cases.append((vec, msk))

    return cases


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate packed data.mem vectors for combinational softmax_top TB.")
    parser.add_argument("--output", type=Path, default=Path("tests/softmax/lut_based/data.mem"), help="Output data.mem path")
    parser.add_argument("--num-random", type=int, default=32, help="Number of additional random vectors")
    parser.add_argument("--seed", type=int, default=20260412, help="Random seed")
    parser.add_argument("--w", type=int, default=8, help="ApproximateSoftmax bit-width")
    parser.add_argument("--input-range", type=float, default=12.0, help="ApproximateSoftmax input_range")
    parser.add_argument("--exp-addr-width", type=int, default=6, help="Exp LUT address width")
    parser.add_argument("--sigma-addr1-width", type=int, default=6, help="Sigma LUT element address width")
    parser.add_argument("--sigma-addr2-width", type=int, default=8, help="Sigma LUT sum address width")
    parser.add_argument("--input-scale-ratio", type=float, default=1.0, help="Post-max scale ratio into LUT domain")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    approx_sm = ApproximateSoftmax(
        w=args.w,
        input_range=args.input_range,
        vector_dim=VECTOR_DIM,
        exp_addr_width=args.exp_addr_width,
        sigma_addr1_width=args.sigma_addr1_width,
        sigma_addr2_width=args.sigma_addr2_width,
        input_scale_ratio=args.input_scale_ratio,
    ).eval()

    cases = build_cases(num_random=args.num_random, seed=args.seed)

    args.output.parent.mkdir(parents=True, exist_ok=True)

    in_hex_digits = (VECTOR_DIM * DATA_WIDTH + 3) // 4
    mask_hex_digits = (VECTOR_DIM + 3) // 4

    with args.output.open("w", encoding="utf-8") as f:
        for in_vec, msk in cases:
            out_vec = run_approx_case(approx_sm, in_vec, msk)

            in_pack = pack_values(in_vec, DATA_WIDTH)
            mask_pack = pack_values(msk, 1)
            out_pack = pack_values(out_vec, DATA_WIDTH)

            f.write(
                f"{in_pack:0{in_hex_digits}X} "
                f"{mask_pack:0{mask_hex_digits}X} "
                f"{out_pack:0{in_hex_digits}X}\n"
            )

if __name__ == "__main__":
    main()
