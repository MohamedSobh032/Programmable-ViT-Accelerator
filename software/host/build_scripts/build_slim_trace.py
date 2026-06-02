#!/usr/bin/env python3
"""Extract only the needed scalar values from quant_trace.json into a tiny file.

The full quant_trace.json is ~5MB and takes ~1.5s to parse on ARM.
This script creates quant_trace_slim.json (~200 bytes) with just the
10 scalars needed for inference.

Run once on PC, copy the slim file to SD card alongside the full trace.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "sw_simulation_final" / "quant_trace.json"
DST = ROOT / "sw_simulation_final" / "quant_trace_slim.json"

# Block counts per stage (Swin-Tiny CIFAR-10)
STAGE_BLOCKS = {0: 2, 1: 2, 2: 6, 3: 2}

def main():
    if not SRC.exists():
        print(f"ERROR: {SRC} not found", file=sys.stderr)
        return 1

    full = json.loads(SRC.read_text())
    trace = full["trace"]

    slim = {}

    # PatchEmbed quantization (used by via2_preprocess.stage0_quant_params)
    key = "layers.0.blocks.0.norm1"
    slim[key] = {
        "scale_in": trace[key]["scale_in"],
        "zp_in": trace[key]["zp_in"],
    }

    # Boundary transitions: need last-block norm2 and next-stage block0 norm1
    for from_stage in range(3):
        to_stage = from_stage + 1
        last_block = STAGE_BLOCKS[from_stage] - 1

        # Output quant params from last block of from_stage (unused by _run_torch 
        # since it reads from manifest, but included for completeness)
        
        # Input quant params for next stage
        to_key = f"layers.{to_stage}.blocks.0.norm1"
        slim[to_key] = {
            "scale_in": trace[to_key]["scale_in"],
            "zp_in": trace[to_key]["zp_in"],
        }

    DST.write_text(json.dumps({"trace": slim}, indent=2))
    print(f"[build_slim_trace] Created {DST} ({DST.stat().st_size} bytes)")
    print(f"  Keys: {list(slim.keys())}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
