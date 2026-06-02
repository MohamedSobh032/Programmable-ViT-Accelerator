#!/usr/bin/env python3
# =============================================================================
# mem_to_payload_h.py
# =============================================================================
# Reads golden .mem files and emits an archival C payload header containing the
# byte arrays in the exact memory layout the accelerator expects in DDR.
#
# Layout matches tests/top/tb_system_via_top_vip.sv:
#   * FMIB:    column-major over C_DIM, then M_TILES x SA_DIM-byte rows
#   * Weights: chunk-major (output-col tile of SA_DIM, then K rows x SA_DIM)
#   * Bias:    flat, padded to SA_DIM-byte rows
#   * LN:      per chunk: gamma (SA_DIM bytes) | beta (SA_DIM int16s)
#   * Output is verified row-major (M_DIM * C_DIM bytes).
#
# Usage:
#   python software/host/payload_header_tools/mem_to_payload_h.py \
#       --vec-dir software_verifications/top/via_top_vectors \
#       --out     software/previous_iterations/baremetal_milestones/payload_headers/via2_payload.h
# =============================================================================

import argparse, json, os, sys

# Swin-T defaults; overridden from vec-dir/manifest.json when present.
DATA_WIDTH  = 8
M_DIM       = 49
C_DIM       = 96
C_MLP_DIM   = 384
NUM_HEADS   = 3
HEAD_DIM    = 32
SA_DIM      = 8
M_TILES     = (M_DIM + SA_DIM - 1) // SA_DIM
LN_CHUNKS   = C_DIM // SA_DIM
LN_PARAM_BYTES = (SA_DIM * (DATA_WIDTH + 16) + 7) // 8
AXI_DATA_W = 64
PHASE_COUNT = 16
REQUANT_CHANNELS = 3072


def configure_from_manifest(vec_dir):
    global DATA_WIDTH, M_DIM, C_DIM, C_MLP_DIM, SA_DIM
    global M_TILES, LN_CHUNKS, LN_PARAM_BYTES

    manifest_path = os.path.join(vec_dir, 'manifest.json')
    if not os.path.exists(manifest_path):
        return

    with open(manifest_path) as f:
        manifest = json.load(f)

    cfg = manifest.get('config', {})
    DATA_WIDTH = int(cfg.get('data_width', DATA_WIDTH))
    M_DIM = int(cfg.get('m_dim', M_DIM))
    C_DIM = int(cfg.get('c_dim', C_DIM))
    C_MLP_DIM = int(cfg.get('c_mlp_dim', C_MLP_DIM))
    SA_DIM = int(cfg.get('sa_dim', SA_DIM))
    M_TILES = (M_DIM + SA_DIM - 1) // SA_DIM
    LN_CHUNKS = int(cfg.get('ln_num_chunks', C_DIM // SA_DIM))
    LN_PARAM_BYTES = (SA_DIM * (DATA_WIDTH + 16) + 7) // 8


def read_mem_bytes(path):
    """Read a flat hex .mem file (one byte per line) into a bytes object."""
    out = bytearray()
    with open(path) as f:
        for ln in f:
            ln = ln.strip().split('//')[0]
            if not ln: continue
            out.append(int(ln, 16) & 0xFF)
    return bytes(out)


def read_mem_words(path, byte_width):
    """Read a .mem file where each line is a wide hex word (e.g. 48 bytes for LN)."""
    out = []
    with open(path) as f:
        for ln in f:
            ln = ln.strip().split('//')[0]
            if not ln: continue
            v = int(ln, 16)
            row = bytearray(byte_width)
            for i in range(byte_width):
                row[i] = (v >> (8*i)) & 0xFF
            out.append(bytes(row))
    return out


def read_mem_u8(path):
    return read_mem_bytes(path)


def read_mem_u32(path):
    out = []
    with open(path) as f:
        for ln in f:
            ln = ln.strip().split('//')[0]
            if not ln:
                continue
            out.append(int(ln, 16) & 0xFFFFFFFF)
    return out


def read_mem_words_le(path, byte_width):
    return read_mem_words(path, byte_width)


def find_layout(vec_dir):
    vec_dir = os.path.normpath(vec_dir)
    window_dir = vec_dir
    shared_dir = vec_dir

    if not os.path.exists(os.path.join(window_dir, "config_words.mem")):
        raise FileNotFoundError(f"{window_dir}/config_words.mem not found")

    if not os.path.exists(os.path.join(shared_dir, "w_q.mem")):
        parent = os.path.dirname(window_dir)
        if os.path.exists(os.path.join(parent, "w_q.mem")):
            shared_dir = parent

    full_swin = all(
        os.path.exists(os.path.join(shared_dir, name))
        for name in (
            "b_o.mem",
            "b_rpb.mem",
            "requant_multiplier.mem",
            "requant_shift.mem",
            "requant_zero_point.mem",
            "requant_use_dyadic.mem",
            "residual_enable.mem",
            "gelu_lut.mem",
        )
    )
    return window_dir, shared_dir, full_swin


def configure(window_dir, shared_dir):
    global DATA_WIDTH, M_DIM, C_DIM, C_MLP_DIM, NUM_HEADS, HEAD_DIM, SA_DIM
    global M_TILES, LN_CHUNKS, LN_PARAM_BYTES

    for path in (
        os.path.join(shared_dir, "manifest.json"),
        os.path.join(shared_dir, "block_manifest.json"),
    ):
        if not os.path.exists(path):
            continue
        with open(path) as f:
            manifest = json.load(f)
        cfg = manifest.get("config", manifest)
        DATA_WIDTH = int(cfg.get("data_width", DATA_WIDTH))
        M_DIM = int(cfg.get("m_dim", M_DIM))
        C_DIM = int(cfg.get("c_dim", C_DIM))
        C_MLP_DIM = int(cfg.get("c_mlp_dim", C_MLP_DIM))
        NUM_HEADS = int(cfg.get("num_heads", NUM_HEADS))
        HEAD_DIM = int(cfg.get("head_dim", HEAD_DIM))
        SA_DIM = int(cfg.get("sa_dim", SA_DIM))

    cfg_words = read_mem_u32(os.path.join(window_dir, "config_words.mem"))
    if len(cfg_words) >= 49:
        M_DIM = int(cfg_words[2])
        C_DIM = int(cfg_words[3])
        C_MLP_DIM = int(cfg_words[4])
        NUM_HEADS = int(cfg_words[5])
        HEAD_DIM = int(cfg_words[6])

    M_TILES = (M_DIM + SA_DIM - 1) // SA_DIM
    LN_CHUNKS = C_DIM // SA_DIM
    LN_PARAM_BYTES = (SA_DIM * (DATA_WIDTH + 16) + 7) // 8
    return cfg_words


def ln_param_bytes():
    return LN_PARAM_BYTES


def m_tiles():
    return M_TILES


# -----------------------------------------------------------------------------
def pack_fmib(raw):
    """Re-pack raw FMIB bytes into the column-major DDR layout.
    Source:  M_TILES * C_DIM * SA_DIM bytes already in (mt, c, b) order.
    Layout in DDR: for c in 0..C_DIM, for mt in 0..M_TILES, write SA_DIM bytes."""
    expected = M_TILES * C_DIM * SA_DIM
    assert len(raw) == expected, f"fmib_x_col: got {len(raw)} bytes, expected {expected}"
    out = bytearray()
    for c in range(C_DIM):
        for mt in range(M_TILES):
            base = (mt * C_DIM + c) * SA_DIM
            out += raw[base : base + SA_DIM]
    return bytes(out)


def pack_weight(raw, rows, cols):
    """Re-pack a row-major weight (rows × cols bytes) into chunk-major DDR layout:
    for ch in 0..ceil(cols/SA_DIM), for row in 0..rows, write SA_DIM bytes."""
    assert len(raw) == rows * cols, f"weight: got {len(raw)} bytes, expected {rows*cols}"
    chunks = (cols + SA_DIM - 1) // SA_DIM
    out = bytearray()
    for ch in range(chunks):
        for r in range(rows):
            for b in range(SA_DIM):
                c = ch * SA_DIM + b
                out.append(raw[r * cols + c] if c < cols else 0)
    return bytes(out)


def pack_bias(raw, length):
    """Pad to an SA_DIM-byte multiple."""
    assert len(raw) == length, f"bias: got {len(raw)} bytes, expected {length}"
    pad = (-length) % SA_DIM
    return raw + b'\x00' * pad


def pack_bias8(raw, length):
    return pack_bias(raw, length)


def pack_bias32(words, length):
    if len(words) < length:
        raise ValueError(f"bias32: got {len(words)} words, expected {length}")
    rows = (length + SA_DIM - 1) // SA_DIM
    out = bytearray()
    for row in range(rows):
        for lane in range(SA_DIM):
            idx = row * SA_DIM + lane
            value = words[idx] if idx < length else 0
            out += (value & 0xFFFFFFFF).to_bytes(4, "little")
    return bytes(out)


def pack_rpb32(words):
    row_stride = ((M_DIM + SA_DIM - 1) // SA_DIM) * SA_DIM
    needed = NUM_HEADS * M_DIM * row_stride
    if len(words) < needed:
        raise ValueError(f"rpb: got {len(words)} words, expected at least {needed}")
    out = bytearray()
    for head in range(NUM_HEADS):
        for row in range(M_DIM):
            for chunk in range(row_stride // SA_DIM):
                for lane in range(SA_DIM):
                    col = chunk * SA_DIM + lane
                    idx = head * M_DIM * row_stride + row * row_stride + col
                    value = words[idx] if col < M_DIM else 0
                    out += (value & 0xFFFFFFFF).to_bytes(4, "little")
    return bytes(out)


def pack_ln(rows):
    """rows: [gamma(SA_DIM bytes) | beta(SA_DIM int16 values)] per chunk."""
    assert len(rows) == LN_CHUNKS, f"ln: got {len(rows)} chunks, expected {LN_CHUNKS}"
    for c in rows:
        assert len(c) == LN_PARAM_BYTES, f"ln chunk wrong width: {len(c)}"
    out = bytearray()
    for c in rows:
        out += c
    return bytes(out)


def requant_phase_channels(phase):
    if phase == 4:
        return M_DIM
    if phase == 6:
        return HEAD_DIM
    if phase == 9:
        return C_MLP_DIM
    return C_DIM


def pack_requant(mult, shift, zero_point, use_dyadic):
    row_bits = SA_DIM * (32 + 8 + DATA_WIDTH + 1)
    pad_bits = ((row_bits + AXI_DATA_W - 1) // AXI_DATA_W) * AXI_DATA_W
    row_bytes = pad_bits // 8
    phase_stride_rows = (REQUANT_CHANNELS + SA_DIM - 1) // SA_DIM
    phase_stride_bytes = phase_stride_rows * row_bytes
    out = bytearray(PHASE_COUNT * phase_stride_bytes)

    for phase in range(PHASE_COUNT):
        channels = requant_phase_channels(phase)
        rows = (channels + SA_DIM - 1) // SA_DIM
        phase_base = phase * REQUANT_CHANNELS
        for row in range(rows):
            packed = 0
            for lane in range(SA_DIM):
                channel = row * SA_DIM + lane
                if channel >= channels:
                    channel = max(channels - 1, 0)
                idx = phase_base + channel
                packed |= (mult[idx] & 0xFFFFFFFF) << (lane * 32)
                packed |= (shift[idx] & 0xFF) << (SA_DIM * 32 + lane * 8)
                packed |= (zero_point[idx] & 0xFF) << (
                    SA_DIM * (32 + 8) + lane * DATA_WIDTH
                )
                packed |= (use_dyadic[idx] & 1) << (
                    SA_DIM * (32 + 8 + DATA_WIDTH) + lane
                )
            offset = phase * phase_stride_bytes + row * row_bytes
            out[offset : offset + row_bytes] = packed.to_bytes(row_bytes, "little")
    return bytes(out)


# -----------------------------------------------------------------------------
def emit_array(fh, name, data, per_line=16):
    fh.write(f"static const uint8_t {name}[{len(data)}] __attribute__((aligned(16))) = {{\n")
    for i in range(0, len(data), per_line):
        chunk = data[i:i+per_line]
        fh.write("    " + ",".join(f"0x{b:02x}" for b in chunk) + ",\n")
    fh.write("};\n\n")


def emit_u8_array(fh, name, data, per_line=16):
    emit_array(fh, name, data, per_line)


def emit_u32_array(fh, name, values, per_line=4):
    fh.write(
        f"static const uint32_t {name}[{len(values)}] "
        "__attribute__((aligned(16))) = {\n"
    )
    for i in range(0, len(values), per_line):
        chunk = values[i : i + per_line]
        fh.write("    " + ",".join(f"0x{v & 0xFFFFFFFF:08x}U" for v in chunk) + ",\n")
    fh.write("};\n\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--vec-dir', required=True)
    ap.add_argument('--out',     required=True)
    args = ap.parse_args()

    v = args.vec_dir
    configure_from_manifest(v)

    def p(name): return os.path.join(v, name)

    # Source vectors
    fmib   = read_mem_bytes(p('fmib_x_col.mem'))
    w_q    = read_mem_bytes(p('w_q.mem'))
    w_k    = read_mem_bytes(p('w_k.mem'))
    w_v    = read_mem_bytes(p('w_v.mem'))
    w_o    = read_mem_bytes(p('w_o.mem'))
    w_m1   = read_mem_bytes(p('w_m1.mem'))
    w_m2   = read_mem_bytes(p('w_m2.mem'))
    b_q    = read_mem_bytes(p('b_q.mem'))
    b_k    = read_mem_bytes(p('b_k.mem'))
    b_v    = read_mem_bytes(p('b_v.mem'))
    b_m1   = read_mem_bytes(p('b_m1.mem'))
    b_m2   = read_mem_bytes(p('b_m2.mem'))
    ln1    = read_mem_words(p('ln1_params.mem'), LN_PARAM_BYTES)
    ln2    = read_mem_words(p('ln2_params.mem'), LN_PARAM_BYTES)
    expect = read_mem_bytes(p('expected_final.mem'))

    # Repack
    payloads = [
        ('fmib_x_col',   pack_fmib(fmib)),
        ('w_q',          pack_weight(w_q,  C_DIM,     C_DIM)),
        ('w_k',          pack_weight(w_k,  C_DIM,     C_DIM)),
        ('w_v',          pack_weight(w_v,  C_DIM,     C_DIM)),
        ('w_o',          pack_weight(w_o,  C_DIM,     C_DIM)),
        ('w_m1',         pack_weight(w_m1, C_DIM,     C_MLP_DIM)),
        ('w_m2',         pack_weight(w_m2, C_MLP_DIM, C_DIM)),
        ('b_q',          pack_bias(b_q,  C_DIM)),
        ('b_k',          pack_bias(b_k,  C_DIM)),
        ('b_v',          pack_bias(b_v,  C_DIM)),
        ('b_m1',         pack_bias(b_m1, C_MLP_DIM)),
        ('b_m2',         pack_bias(b_m2, C_DIM)),
        ('ln1_chunks',   pack_ln(ln1)),
        ('ln2_chunks',   pack_ln(ln2)),
        ('expected_final', expect[:M_DIM*C_DIM]),
    ]

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w') as fh:
        fh.write('// Auto-generated by tools/mem_to_payload_h.py — do not edit.\n')
        fh.write('#ifndef VIA2_PAYLOAD_H_\n#define VIA2_PAYLOAD_H_\n\n')
        fh.write('#include <stdint.h>\n\n')
        for name, data in payloads:
            emit_array(fh, name, data)
        fh.write('#endif // VIA2_PAYLOAD_H_\n')

    total = sum(len(d) for _, d in payloads)
    print(f"[mem_to_payload_h] wrote {args.out}  ({total} bytes total)")
    for name, data in payloads:
        print(f"  {name:<16s} {len(data):8d} bytes")


if __name__ == '__main__':
    sys.exit(main())
