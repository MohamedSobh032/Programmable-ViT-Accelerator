#!/usr/bin/env python3
"""Pack ViA2 full-Swin vector directories into runtime binary payloads.

This is the host/application counterpart to
``software/baremetal/tools/mem_to_payload_h.py``. The bare-metal tool emits a C
header for one fixed smoke-test window; this module emits structured binary
buffers plus a manifest that a Python orchestrator or C++ Linux runner can use.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any


TOOLS_DIR = Path(__file__).resolve().parents[1] / "baremetal" / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import mem_to_payload_h as payload_h  # noqa: E402


FORMAT_NAME = "via2-runtime-payload"
FORMAT_VERSION = 1

SHARED_DDR_SLOTS = {
    "w_q": "wt_q",
    "w_k": "wt_k",
    "w_v": "wt_v",
    "w_o": "wt_proj",
    "w_m1": "wt_m1",
    "w_m2": "wt_m2",
    "b_q": "bias_q",
    "b_k": "bias_k",
    "b_v": "bias_v",
    "b_o": "bias_proj",
    "b_m1": "bias_m1",
    "b_m2": "bias_m2",
    "b_rpb": "bias_rpb",
    "ln1_chunks": "ln_norm1",
    "ln2_chunks": "ln_norm2",
    "requant_blob": "requant",
    "gelu_lut": "gelu_lut",
}

RESIDUAL_MEMS = (
    ("enable", "residual_enable.mem", 0xFFFFFFFF),
    ("a_multiplier", "residual_a_multiplier.mem", 0xFFFFFFFF),
    ("a_shift", "residual_a_shift.mem", 0xFF),
    ("a_zero_point", "residual_a_zero_point.mem", 0xFF),
    ("b_multiplier", "residual_b_multiplier.mem", 0xFFFFFFFF),
    ("b_shift", "residual_b_shift.mem", 0xFF),
    ("b_zero_point", "residual_b_zero_point.mem", 0xFF),
    ("out_zero_point", "residual_out_zero_point.mem", 0xFF),
)


@dataclass(frozen=True)
class BufferBlob:
    name: str
    group: str
    data: bytes
    ddr_slot: str | None = None

    @property
    def relpath(self) -> str:
        return f"{self.group}/{self.name}.bin"


@dataclass(frozen=True)
class PackedPayload:
    window_dir: Path
    shared_dir: Path
    full_swin: bool
    shape: dict[str, int]
    config_words: list[int]
    residual_arrays: dict[str, list[int]]
    blobs: tuple[BufferBlob, ...]

    def manifest(self, include_shared: bool = True) -> dict[str, Any]:
        return {
            "format": FORMAT_NAME,
            "version": FORMAT_VERSION,
            "ids": infer_ids(self.window_dir, self.shared_dir),
            "window_dir": str(self.window_dir),
            "shared_dir": str(self.shared_dir),
            "full_swin": self.full_swin,
            "shape": self.shape,
            "window_config": window_config_from_words(
                self.config_words, residual_slots(self.residual_arrays)
            ),
            "config_words": self.config_words[:64],
            "residual_arrays": self.residual_arrays,
            "buffers": {
                blob.name: {
                    "group": blob.group,
                    "file": blob.relpath,
                    "bytes": len(blob.data),
                    "ddr_slot": blob.ddr_slot,
                }
                for blob in self.iter_blobs(include_shared=include_shared)
            },
        }

    def iter_blobs(self, include_shared: bool = True) -> tuple[BufferBlob, ...]:
        if include_shared:
            return self.blobs
        return tuple(blob for blob in self.blobs if blob.group != "shared")


def _read_u8(path: Path) -> bytes:
    return payload_h.read_mem_u8(str(path))


def _read_u32(path: Path) -> list[int]:
    return payload_h.read_mem_u32(str(path))


def _read_words_le(path: Path, byte_width: int) -> list[bytes]:
    return payload_h.read_mem_words_le(str(path), byte_width)


def words_to_le_bytes(words: list[int]) -> bytes:
    return b"".join((word & 0xFFFFFFFF).to_bytes(4, "little") for word in words)


def current_shape() -> dict[str, int]:
    return {
        "data_width": payload_h.DATA_WIDTH,
        "m_dim": payload_h.M_DIM,
        "c_dim": payload_h.C_DIM,
        "c_mlp_dim": payload_h.C_MLP_DIM,
        "num_heads": payload_h.NUM_HEADS,
        "head_dim": payload_h.HEAD_DIM,
        "sa_dim": payload_h.SA_DIM,
    }


def infer_ids(window_dir: Path, shared_dir: Path) -> dict[str, int | None]:
    block_match = re.fullmatch(r"s(\d+)_b(\d+)", shared_dir.name)
    window_match = re.fullmatch(r"w(\d+)", window_dir.name)
    return {
        "stage": int(block_match.group(1)) if block_match else None,
        "block": int(block_match.group(2)) if block_match else None,
        "window": int(window_match.group(1)) if window_match else None,
    }


def read_residual_arrays(shared_dir: Path, full_swin: bool) -> dict[str, list[int]]:
    if not full_swin:
        return {}

    arrays: dict[str, list[int]] = {}
    for name, filename, mask in RESIDUAL_MEMS:
        values = _read_u32(shared_dir / filename)
        arrays[name] = [(value & mask) for value in values[:2]]
    return arrays


def residual_slots(arrays: dict[str, list[int]]) -> list[dict[str, int]]:
    slots = []
    for slot in range(2):
        slots.append(
            {
                name: values[slot] if slot < len(values) else 0
                for name, values in arrays.items()
            }
        )
    return slots


def cfg_word(words: list[int], idx: int) -> int:
    return words[idx] if idx < len(words) else 0


def window_config_from_words(
    words: list[int], residual: list[dict[str, int]]
) -> dict[str, Any]:
    return {
        "m_dim": cfg_word(words, 2),
        "c_dim": cfg_word(words, 3),
        "c_mlp_dim": cfg_word(words, 4),
        "num_heads": cfg_word(words, 5),
        "head_dim": cfg_word(words, 6),
        "use_relu": cfg_word(words, 7),
        "gelu_q_scale": cfg_word(words, 9),
        "ln_num_chunks": cfg_word(words, 17),
        "ln_cfg": cfg_word(words, 18),
        "am_last_row_win": cfg_word(words, 23),
        "am_last_col_win": cfg_word(words, 24),
        "use_shift_win": cfg_word(words, 38),
        "softmax_scale_m": cfg_word(words, 39),
        "softmax_scale_shift": cfg_word(words, 40),
        "new_block": cfg_word(words, 41),
        "ln2_cfg": cfg_word(words, 48),
        "residual": residual,
    }


def _with_optional_new_block(words: list[int], new_block: int | None) -> list[int]:
    out = list(words)
    if new_block is not None:
        while len(out) <= 41:
            out.append(0)
        out[41] = new_block & 1
    return out


def pack_payload(vec_dir: str | Path, new_block: int | None = None) -> PackedPayload:
    window_dir_s, shared_dir_s, full_swin = payload_h.find_layout(str(vec_dir))
    config_words = _with_optional_new_block(
        payload_h.configure(window_dir_s, shared_dir_s), new_block
    )
    shape = current_shape()

    window_dir = Path(window_dir_s)
    shared_dir = Path(shared_dir_s)
    residual_arrays = read_residual_arrays(shared_dir, full_swin)

    blobs: list[BufferBlob] = [
        BufferBlob("config_words", "window", words_to_le_bytes(config_words[:64])),
        BufferBlob(
            "fmib_x_col",
            "window",
            payload_h.pack_fmib(_read_u8(window_dir / "fmib_x_col.mem")),
            "act",
        ),
        BufferBlob(
            "expected_final",
            "reference",
            _read_u8(window_dir / "expected_final.mem")[
                : payload_h.M_DIM * payload_h.C_DIM
            ],
        ),
        BufferBlob(
            "w_q",
            "shared",
            payload_h.pack_weight(
                _read_u8(shared_dir / "w_q.mem"), payload_h.C_DIM, payload_h.C_DIM
            ),
            SHARED_DDR_SLOTS["w_q"],
        ),
        BufferBlob(
            "w_k",
            "shared",
            payload_h.pack_weight(
                _read_u8(shared_dir / "w_k.mem"), payload_h.C_DIM, payload_h.C_DIM
            ),
            SHARED_DDR_SLOTS["w_k"],
        ),
        BufferBlob(
            "w_v",
            "shared",
            payload_h.pack_weight(
                _read_u8(shared_dir / "w_v.mem"), payload_h.C_DIM, payload_h.C_DIM
            ),
            SHARED_DDR_SLOTS["w_v"],
        ),
        BufferBlob(
            "w_o",
            "shared",
            payload_h.pack_weight(
                _read_u8(shared_dir / "w_o.mem"), payload_h.C_DIM, payload_h.C_DIM
            ),
            SHARED_DDR_SLOTS["w_o"],
        ),
        BufferBlob(
            "w_m1",
            "shared",
            payload_h.pack_weight(
                _read_u8(shared_dir / "w_m1.mem"),
                payload_h.C_DIM,
                payload_h.C_MLP_DIM,
            ),
            SHARED_DDR_SLOTS["w_m1"],
        ),
        BufferBlob(
            "w_m2",
            "shared",
            payload_h.pack_weight(
                _read_u8(shared_dir / "w_m2.mem"),
                payload_h.C_MLP_DIM,
                payload_h.C_DIM,
            ),
            SHARED_DDR_SLOTS["w_m2"],
        ),
        BufferBlob(
            "ln1_chunks",
            "shared",
            payload_h.pack_ln(
                _read_words_le(
                    shared_dir / "ln1_params.mem", payload_h.ln_param_bytes()
                )
            ),
            SHARED_DDR_SLOTS["ln1_chunks"],
        ),
        BufferBlob(
            "ln2_chunks",
            "shared",
            payload_h.pack_ln(
                _read_words_le(
                    shared_dir / "ln2_params.mem", payload_h.ln_param_bytes()
                )
            ),
            SHARED_DDR_SLOTS["ln2_chunks"],
        ),
    ]

    if full_swin:
        blobs.extend(
            [
                BufferBlob(
                    "b_q",
                    "shared",
                    payload_h.pack_bias32(
                        _read_u32(shared_dir / "b_q.mem"), payload_h.C_DIM
                    ),
                    SHARED_DDR_SLOTS["b_q"],
                ),
                BufferBlob(
                    "b_k",
                    "shared",
                    payload_h.pack_bias32(
                        _read_u32(shared_dir / "b_k.mem"), payload_h.C_DIM
                    ),
                    SHARED_DDR_SLOTS["b_k"],
                ),
                BufferBlob(
                    "b_v",
                    "shared",
                    payload_h.pack_bias32(
                        _read_u32(shared_dir / "b_v.mem"), payload_h.C_DIM
                    ),
                    SHARED_DDR_SLOTS["b_v"],
                ),
                BufferBlob(
                    "b_o",
                    "shared",
                    payload_h.pack_bias32(
                        _read_u32(shared_dir / "b_o.mem"), payload_h.C_DIM
                    ),
                    SHARED_DDR_SLOTS["b_o"],
                ),
                BufferBlob(
                    "b_m1",
                    "shared",
                    payload_h.pack_bias32(
                        _read_u32(shared_dir / "b_m1.mem"), payload_h.C_MLP_DIM
                    ),
                    SHARED_DDR_SLOTS["b_m1"],
                ),
                BufferBlob(
                    "b_m2",
                    "shared",
                    payload_h.pack_bias32(
                        _read_u32(shared_dir / "b_m2.mem"), payload_h.C_DIM
                    ),
                    SHARED_DDR_SLOTS["b_m2"],
                ),
                BufferBlob(
                    "b_rpb",
                    "shared",
                    payload_h.pack_rpb32(_read_u32(shared_dir / "b_rpb.mem")),
                    SHARED_DDR_SLOTS["b_rpb"],
                ),
                BufferBlob(
                    "requant_blob",
                    "shared",
                    payload_h.pack_requant(
                        _read_u32(shared_dir / "requant_multiplier.mem"),
                        _read_u32(shared_dir / "requant_shift.mem"),
                        _read_u32(shared_dir / "requant_zero_point.mem"),
                        _read_u32(shared_dir / "requant_use_dyadic.mem"),
                    ),
                    SHARED_DDR_SLOTS["requant_blob"],
                ),
                BufferBlob(
                    "gelu_lut",
                    "shared",
                    _read_u8(shared_dir / "gelu_lut.mem"),
                    SHARED_DDR_SLOTS["gelu_lut"],
                ),
            ]
        )
    else:
        blobs.extend(
            [
                BufferBlob(
                    "b_q",
                    "shared",
                    payload_h.pack_bias8(
                        _read_u8(shared_dir / "b_q.mem"), payload_h.C_DIM
                    ),
                    SHARED_DDR_SLOTS["b_q"],
                ),
                BufferBlob(
                    "b_k",
                    "shared",
                    payload_h.pack_bias8(
                        _read_u8(shared_dir / "b_k.mem"), payload_h.C_DIM
                    ),
                    SHARED_DDR_SLOTS["b_k"],
                ),
                BufferBlob(
                    "b_v",
                    "shared",
                    payload_h.pack_bias8(
                        _read_u8(shared_dir / "b_v.mem"), payload_h.C_DIM
                    ),
                    SHARED_DDR_SLOTS["b_v"],
                ),
                BufferBlob(
                    "b_m1",
                    "shared",
                    payload_h.pack_bias8(
                        _read_u8(shared_dir / "b_m1.mem"), payload_h.C_MLP_DIM
                    ),
                    SHARED_DDR_SLOTS["b_m1"],
                ),
                BufferBlob(
                    "b_m2",
                    "shared",
                    payload_h.pack_bias8(
                        _read_u8(shared_dir / "b_m2.mem"), payload_h.C_DIM
                    ),
                    SHARED_DDR_SLOTS["b_m2"],
                ),
            ]
        )

    return PackedPayload(
        window_dir=window_dir,
        shared_dir=shared_dir,
        full_swin=full_swin,
        shape=shape,
        config_words=config_words,
        residual_arrays=residual_arrays,
        blobs=tuple(blobs),
    )


def write_payload(
    payload: PackedPayload, out_dir: str | Path, include_shared: bool = True
) -> dict[str, Any]:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    manifest = payload.manifest(include_shared=include_shared)

    for blob in payload.iter_blobs(include_shared=include_shared):
        dst = out_path / blob.relpath
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(blob.data)

    manifest_path = out_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def _parse_new_block(value: str) -> int | None:
    if value == "auto":
        return None
    return int(value)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Pack one full-Swin vector window into runtime binary buffers."
    )
    parser.add_argument("--vec-dir", required=True, type=Path)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--new-block",
        choices=("auto", "0", "1"),
        default="auto",
        help="Override config_words[41]. Use 1 for the first window of a block.",
    )
    parser.add_argument(
        "--no-shared",
        action="store_true",
        help="Emit only window/config/reference buffers in manifest/output.",
    )
    args = parser.parse_args()

    if not args.dry_run and args.out_dir is None:
        parser.error("--out-dir is required unless --dry-run is used")

    payload = pack_payload(args.vec_dir, new_block=_parse_new_block(args.new_block))
    include_shared = not args.no_shared
    manifest = payload.manifest(include_shared=include_shared)

    if args.dry_run:
        print(json.dumps(manifest, indent=2))
        return 0

    write_payload(payload, args.out_dir, include_shared=include_shared)
    total_bytes = sum(
        len(blob.data) for blob in payload.iter_blobs(include_shared=include_shared)
    )
    print(f"[via2_payload_pack] wrote {args.out_dir} ({total_bytes} bytes)")
    for blob in payload.iter_blobs(include_shared=include_shared):
        print(f"  {blob.name:<16s} {blob.group:<9s} {len(blob.data):8d} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
