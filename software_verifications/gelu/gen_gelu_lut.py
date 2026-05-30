#!/usr/bin/env python3

import argparse
import math
from pathlib import Path


def build_gelu_lut(
    bits: int = 8,
    scale_in: float = 0.02,
    zp_in: int = 0,
    scale_out: float = 0.02,
    zp_out: int = 0,
    entries: int = 64,
):
    qmin = -(1 << (bits - 1))
    qmax = (1 << (bits - 1)) - 1
    code_count = 1 << bits
    lut = []

    if entries == code_count:
        q_inputs = range(qmin, qmax + 1)
    else:
        q_inputs = [
            int(round(((idx + 0.5) * code_count) / entries)) - (1 << (bits - 1))
            for idx in range(entries)
        ]

    for qi in q_inputs:
        x_fp = (qi - zp_in) * scale_in
        y_fp = x_fp * 0.5 * (1.0 + math.erf(x_fp / math.sqrt(2.0)))
        y_q = int(round(y_fp / scale_out)) + zp_out
        lut.append(max(qmin, min(qmax, y_q)))

    return lut


def write_mem_file(path: Path, data, width: int = 8):
    mask = (1 << width) - 1
    fmt = f"{{:0{(width + 3) // 4}X}}"

    with path.open("w", encoding="ascii") as handle:
        for value in data:
            handle.write(f"{fmt.format(value & mask)}\n")


def parse_args():
    repo_root = Path(__file__).resolve().parents[2]

    parser = argparse.ArgumentParser(
        description="Generate a signed INT8 GELU ROM image from QIntGELU-style quantization parameters."
    )
    parser.add_argument("--bits", type=int, default=8, help="Signed datapath width.")
    parser.add_argument("--scale-in", type=float, default=0.02, help="Input quantization scale.")
    parser.add_argument("--zp-in", type=int, default=0, help="Input zero-point.")
    parser.add_argument("--scale-out", type=float, default=0.02, help="Output quantization scale.")
    parser.add_argument("--zp-out", type=int, default=0, help="Output zero-point.")
    parser.add_argument("--entries", type=int, default=64, help="Number of GELU LUT entries.")
    parser.add_argument(
        "--out-file",
        type=Path,
        default=repo_root / "rtl" / "gelu" / "lut_based" / "gelu_lut.mem",
        help="Destination .mem file.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    if args.bits < 2:
        raise ValueError("bits must be >= 2")
    if args.scale_in <= 0.0:
        raise ValueError("scale-in must be > 0")
    if args.scale_out <= 0.0:
        raise ValueError("scale-out must be > 0")
    if not (1 <= args.entries <= (1 << args.bits)):
        raise ValueError("entries must be in [1, 2^bits]")

    lut = build_gelu_lut(
        bits=args.bits,
        scale_in=args.scale_in,
        zp_in=args.zp_in,
        scale_out=args.scale_out,
        zp_out=args.zp_out,
        entries=args.entries,
    )

    args.out_file.parent.mkdir(parents=True, exist_ok=True)
    write_mem_file(args.out_file, lut, width=args.bits)

    print(f"Generated {args.out_file} with {len(lut)} entries")
    print(
        "Parameters: "
        f"bits={args.bits}, entries={args.entries}, scale_in={args.scale_in}, zp_in={args.zp_in}, "
        f"scale_out={args.scale_out}, zp_out={args.zp_out}"
    )


if __name__ == "__main__":
    main()