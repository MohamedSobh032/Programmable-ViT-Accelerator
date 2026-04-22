import math

def simulate_linearizer(depth, width_elements, row_max, col_max, access_pattern="ROW_MAJOR"):
    """
    Simulate the RTL linearizer.

    The stride is auto-derived from the logical matrix dimensions:
      ROW_MAJOR    -> row_stride = col_max  (elements per row)
      COLUMN_MAJOR -> row_stride = row_max  (elements per column)

    This matches the RTL convention: ROW_STRIDE must equal the length of
    the dimension being traversed in the inner loop — NOT WIDTH_ELEMENTS.
    Setting row_stride = width_elements causes collisions whenever the
    corresponding matrix dimension exceeds width_elements.
    """
    base_addr  = 0
    word_shift = math.ceil(math.log2(width_elements)) if width_elements > 1 else 0

    # Derive stride from the logical matrix size, not from width_elements.
    if access_pattern == "COLUMN_MAJOR":
        row_stride = row_max   # elements per column = number of rows
    else:                      # ROW_MAJOR
        row_stride = col_max   # elements per row = number of columns

    results    = []
    seen       = {}   # (word_addr, elem_offset) -> (row, col) — collision tracker
    collisions = []

    for r in range(row_max):
        for c in range(col_max):
            if access_pattern == "COLUMN_MAJOR":
                elem_linear_addr = c * row_stride + r
            else:
                elem_linear_addr = r * row_stride + c

            word_linear_addr = elem_linear_addr >> word_shift
            linear_addr      = base_addr + word_linear_addr
            element_offset   = elem_linear_addr % (1 << word_shift)

            key = (linear_addr, element_offset)
            if key in seen:
                collisions.append((r, c, seen[key][0], seen[key][1], linear_addr, element_offset))
            else:
                seen[key] = (r, c)

            results.append({'row': r, 'col': c, 'addr': linear_addr, 'offset': element_offset})

    # Sort by word address then element offset
    results.sort(key=lambda x: (x['addr'], x['offset']))

    print(f"{'Linear Addr':<12} | {'Offset':<8} | {'(Row, Col)':<12}")
    print("-" * 40)
    for res in results:
        print(f"{res['addr']:<12} | {res['offset']:<8} | ({res['row']:>2}, {res['col']:>2})")

    total_words = math.ceil(row_max * col_max / width_elements)
    print(f"\nMatrix {row_max}x{col_max}, width_elements={width_elements}, "
          f"access={access_pattern}, stride={row_stride}")
    print(f"Minimum words needed : {total_words}  (= {row_max}*{col_max}/{width_elements})")
    print(f"Max word addr seen   : {max(r['addr'] for r in results)}")

    if collisions:
        print(f"\n*** {len(collisions)} COLLISION(S) DETECTED ***")
        for r, c, r2, c2, addr, off in collisions[:20]:
            print(f"  ({r:>3},{c:>3}) and ({r2:>3},{c2:>3}) -> word {addr} offset {off}")
        return False
    else:
        print(f"\nNo collisions — {len(seen)} unique (addr, offset) pairs for "
              f"{row_max * col_max} elements.")
        return True

# Configuration matching your request
WIDTH_ELEMENTS = 16  # Example: 8 elements per BRAM word
ROW_MAX = 50
COL_MAX = 97

simulate_linearizer(
    depth=1024, 
    width_elements=WIDTH_ELEMENTS, 
    row_max=ROW_MAX, 
    col_max=COL_MAX, 
    access_pattern="COLUMN_MAJOR"
)

# ── FMIB hardware parameters: COLUMN_MAJOR, M_TILES=4, SA_DIM=16, K_DIM=96 ──
# row = mt*SA_DIM (0,16,32,48), col = k (0..95)
# word = (k * M_TILES*SA_DIM + mt*SA_DIM) >> 4 = k*M_TILES + mt  (0..383)
print("\n" + "=" * 60)
print("FMIB hardware test: COLUMN_MAJOR, row_max=64, col_max=96")
print("=" * 60)
ok = simulate_linearizer(
    depth=384,
    width_elements=16,
    row_max=64,    # M_TILES * SA_DIM
    col_max=96,    # K_DIM
    access_pattern="COLUMN_MAJOR"
)
assert ok, "FMIB collision detected!"