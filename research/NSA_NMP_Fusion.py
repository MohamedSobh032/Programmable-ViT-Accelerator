import matplotlib.pyplot as plt
import numpy as np

# Swin Transformer configurations (4 stages, 224×224 input)
#   Stage 1: res 56×56, dim = C
#   Stage 2: res 28×28, dim = 2C
#   Stage 3: res 14×14, dim = 4C
#   Stage 4: res  7×7,  dim = 8C
swin_configs = {
    'Swin-T': [
        {'res': 56, 'dim': 96,   'num_heads': 3},
        {'res': 28, 'dim': 192,  'num_heads': 6},
        {'res': 14, 'dim': 384,  'num_heads': 12},
        {'res': 7,  'dim': 768,  'num_heads': 24},
    ],
    'Swin-B': [
        {'res': 56, 'dim': 128,  'num_heads': 4},
        {'res': 28, 'dim': 256,  'num_heads': 8},
        {'res': 14, 'dim': 512,  'num_heads': 16},
        {'res': 7,  'dim': 1024, 'num_heads': 32},
    ],
    'Swin-L': [
        {'res': 56, 'dim': 192,  'num_heads': 6},
        {'res': 28, 'dim': 384,  'num_heads': 12},
        {'res': 14, 'dim': 768,  'num_heads': 24},
        {'res': 7,  'dim': 1536, 'num_heads': 48},
    ],
}

# General parameters
W = 49  # tokens per window (7×7)

# Systolic dimensions to evaluate
total_PEs = np.arange(40, 801, 20)
s_values_two = np.round((total_PEs / 2) ** 0.5)   # S for each of 2 SAs  (total = 2·S²)
s_values_one = np.round(total_PEs ** 0.5)          # S for 1 large SA     (total = S²)


# ---------------------------------------------------------------------------
# Cycle model
# ---------------------------------------------------------------------------
def calculate_cycles(M, N, K, S):
    tiles_m = np.ceil(M / S)
    tiles_n = np.ceil(N / S)
    compute_time = (tiles_m * tiles_n * K)
    overhead = (2 * S - 2)
    return compute_time + overhead


# ---------------------------------------------------------------------------
# Attention (1 SA) — same as att_SA_vs_2SA.py, 1-SA path
# ---------------------------------------------------------------------------
def compute_attention(W, dim, num_heads, num_windows, S):
    head_dim = dim // num_heads

    # QKV projection: (W, dim) × (dim, 3·dim)
    qkv = calculate_cycles(W, 3 * dim, dim, S)

    # Q·Kᵀ per head: (W, head_dim) × (head_dim, W) × num_heads
    qkt = num_heads * calculate_cycles(W, W, head_dim, S)

    # Att·V per head: (W, W) × (W, head_dim) × num_heads
    attv = num_heads * calculate_cycles(W, head_dim, W, S)

    # Output projection: (W, dim) × (dim, dim)
    out_proj = calculate_cycles(W, dim, dim, S)

    return num_windows * (qkv + qkt + attv + out_proj)


# ---------------------------------------------------------------------------
# MLP (1 SA)
#   Layer 1: (L, dim) × (dim, 4·dim)
#   Layer 2: (L, 4·dim) × (4·dim, dim)
# ---------------------------------------------------------------------------
def compute_mlp(L, dim, S):
    layer1 = calculate_cycles(L, 4 * dim, dim, S)
    layer2 = calculate_cycles(L, dim, 4 * dim, S)
    return layer1 + layer2


# ---------------------------------------------------------------------------
# Plotting  —  3 rows (models) × 4 cols (stages)
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(3, 4, figsize=(24, 16))

for row, (model_name, stages) in enumerate(swin_configs.items()):
    for col, stage in enumerate(stages):
        ax = axes[row, col]

        res       = stage['res']
        dim       = stage['dim']
        num_heads = stage['num_heads']

        L           = res * res
        num_windows = L // W

        # --- 1 large SA (all PEs in one array) ---
        att_1  = compute_attention(W, dim, num_heads, num_windows, s_values_one)
        mlp_1  = compute_mlp(L, dim, s_values_one)
        fused_sequential = att_1 + mlp_1       # both run on the same SA

        # --- 2 SAs (NSA + NMP, each S² PEs) ---
        att_2  = compute_attention(W, dim, num_heads, num_windows, s_values_two)
        mlp_2  = compute_mlp(L, dim, s_values_two)
        fused_parallel = np.maximum(att_2, mlp_2)  # run in parallel

        ax.plot(total_PEs, fused_sequential,
                label='1 SA: Att + MLP', marker='o', markersize=4)
        ax.plot(total_PEs, fused_parallel,
                label='2 SA: max(Att, MLP)', marker='s', markersize=4)

        ax.set_title(f'{model_name} — Stage {col + 1}\n'
                     f'res={res}×{res}, dim={dim}, heads={num_heads}')
        ax.set_xlabel('Total Processing Elements')
        ax.set_ylabel('Total Cycles')
        ax.grid(True, linestyle='--', alpha=0.7)
        ax.legend(fontsize=8)
        ax.set_yscale('log')

plt.tight_layout()
plt.savefig('nsa_nmp_fusion.png', dpi=150)
plt.show()
