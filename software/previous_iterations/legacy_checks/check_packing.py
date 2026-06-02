import re
import os

BASE_DIR = r"d:\Projects\via-squared"
MEM_DIR = os.path.join(BASE_DIR, "software_verifications", "top", "via_top_vectors")
HEADER_PATH = os.path.join(BASE_DIR, "software", "baremetal", "via2_payload.h")
SA_DIM = 8

def read_mem_ints(filename):
    with open(os.path.join(MEM_DIR, filename), "r") as f:
        return [int(line.strip(), 16) for line in f if line.strip()]

def read_mem_hex_string_ints(filename):
    with open(os.path.join(MEM_DIR, filename), "r") as f:
        data = []
        for line in f:
            line = line.strip()
            if not line: continue
            # Adjust for variable length hex strings if necessary, but here we expect bytes
            # LN1 seems to have long hex strings
            for i in range(0, len(line), 2):
                data.append(int(line[i:i+2], 16))
        return data

def parse_header_array(name):
    with open(HEADER_PATH, "r") as f:
        content = f.read()
    match = re.search(fr"static const uint8_t {name}\[\d+\] .*? = \{{(.*?)\}};", content, re.DOTALL)
    if not match: return None
    bytes_str = match.group(1).replace("\n", "").replace(" ", "").replace("\r", "")
    return [int(b, 16) for b in bytes_str.split(",") if b]

def pack_matrix(data, rows, cols, sa_dim=8):
    # Standard tiling for SA_DIM
    # data is flat list of rows*cols
    # Output is tiled (rows/sa_dim, cols/sa_dim, sa_dim, sa_dim)
    packed = []
    for r_tile in range(0, rows, sa_dim):
        for c_tile in range(0, cols, sa_dim):
            for r in range(sa_dim):
                for c in range(sa_dim):
                    idx = (r_tile + r) * cols + (c_tile + c)
                    packed.append(data[idx])
    return packed

def pack_ln(filename):
    # LN1 params: gamma (fp16), beta (fp16), mean (fp16), inv_std (fp16)? 
    # Or just gamma/beta.
    # From Step 6: LN1 mem has 12 lines of 44+ hex chars.
    # Header ln1_chunks is 288 bytes. 288 / 12 = 24.
    # Each line in .mem corresponds to 24 bytes in .h.
    # Let's look at the first line again: '10002fffe0002fffe00010000fffe0e0f11100e100e12'
    # That is 46 hex chars = 23 bytes. 
    # Wait, the hex string might be little-endian or something.
    with open(os.path.join(MEM_DIR, filename), "r") as f:
        lines = [line.strip() for line in f if line.strip()]
    
    packed = []
    for line in lines:
        # Each line is a "chunk"
        # Let's try reversing the bytes in the line or reordering
        line_bytes = [int(line[i:i+2], 16) for i in range(0, len(line), 2)]
        # Based on the header: '12', '0e', '10', '0e', '10', '11', '0f', '0e', 'fe', 'ff', '00', '00', ...
        # The line ends with ...0e 0f 11 10 0e 10 0e 12
        # Header starts with 12 0e 10 0e 10 11 0f 0e. 
        # It's the reversal of the last 8 bytes!
        packed.extend(line_bytes[::-1])
    return packed

def compare(name, generated, target):
    if generated == target:
        print(f"{name}: PASS")
    else:
        first_mismatch = -1
        length = min(len(generated), len(target))
        for i in range(length):
            if generated[i] != target[i]:
                first_mismatch = i
                break
        if first_mismatch == -1: 
             first_mismatch = length
        print(f"{name}: FAIL (First mismatch at index {first_mismatch})")
        # print(f"  Expected {target[first_mismatch]:02x}, got {generated[first_mismatch]:02x}")

# FMIB: size 5376. 5376/8 = 672. 672/8 = 84. 
# fmib_x_col: 168 rows of 32 columns. 168*32 = 5376.
raw_fmib = read_mem_ints("fmib_x_col.mem")
target_fmib = parse_header_array("fmib_x_col")
packed_fmib = pack_matrix(raw_fmib, 168, 32, 8)
compare("fmib_x_col", packed_fmib, target_fmib)

# W_Q: 9216. 96x96? 9216. 
raw_wq = []
with open(os.path.join(MEM_DIR, "w_q.mem"), "r") as f:
    for line in f:
        line = line.strip()
        for i in range(0, len(line), 2):
            raw_wq.append(int(line[i:i+2], 16))
target_wq = parse_header_array("w_q")
packed_wq = pack_matrix(raw_wq, 96, 96, 8)
compare("w_q", packed_wq, target_wq)

# B_Q: 96. match direct.
raw_bq = read_mem_ints("b_q.mem")
target_bq = parse_header_array("b_q")
compare("b_q", raw_bq, target_bq)

# LN1
packed_ln1 = pack_ln("ln1_params.mem")
target_ln1 = parse_header_array("ln1_chunks")
compare("ln1_chunks", packed_ln1, target_ln1)

# EF
raw_ef = read_mem_ints("expected_final.mem")
target_ef = parse_header_array("expected_final")
compare("expected_final", raw_ef, target_ef)
