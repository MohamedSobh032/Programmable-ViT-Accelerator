import matplotlib.pyplot as plt
import numpy as np

# Swin Transformer configurations (4 stages, 224×224 input)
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
W = 49              # tokens per window (7×7)
BYTES_PER_ELEM = 1  # int8 quantised elements

# Systolic dimensions to evaluate
total_PEs = np.arange(40, 801, 20)
s_values = np.round(total_PEs ** 0.5)   # S for 1 SA  (total_PEs = S²)


def human_bytes(b):
    if b >= 1e9:
        return f'{b / 1e9:.2f} GB'
    elif b >= 1e6:
        return f'{b / 1e6:.2f} MB'
    elif b >= 1e3:
        return f'{b / 1e3:.2f} KB'
    return f'{b} B'


# Cycle model
def calculate_cycles(M, N, K, S):
    tiles_m = np.ceil(M / S)
    tiles_n = np.ceil(N / S)
    compute_time = (tiles_m * tiles_n * K)
    overhead = (2 * S - 2)
    return compute_time + overhead


# ---------------------------------------------------------------------------
# Data (bytes) for a single GEMM  C = A × B
#   read A (M×K) + read B (K×N) + write C (M×N)
# ---------------------------------------------------------------------------
def gemm_bytes(M, N, K):
    return (M * K + K * N + M * N) * BYTES_PER_ELEM


# ---------------------------------------------------------------------------
# Attention — cycles & bytes
# ---------------------------------------------------------------------------
def compute_attention_cycles(W, dim, num_heads, num_windows, S):
    head_dim = dim // num_heads
    qkv      = calculate_cycles(W, 3 * dim, dim, S)
    qkt      = num_heads * calculate_cycles(W, W, head_dim, S)
    attv     = num_heads * calculate_cycles(W, head_dim, W, S)
    out_proj = calculate_cycles(W, dim, dim, S)
    return num_windows * (qkv + qkt + attv + out_proj)


def compute_attention_bytes(W, dim, num_heads, num_windows):
    head_dim = dim // num_heads
    qkv_b  = gemm_bytes(W, 3 * dim, dim)
    qkt_b  = num_heads * gemm_bytes(W, W, head_dim)
    attv_b = num_heads * gemm_bytes(W, head_dim, W)
    out_b  = gemm_bytes(W, dim, dim)
    return num_windows * (qkv_b + qkt_b + attv_b + out_b)


# ---------------------------------------------------------------------------
# MLP — cycles & bytes
# ---------------------------------------------------------------------------
def compute_mlp_cycles(L, dim, S):
    layer1 = calculate_cycles(L, 4 * dim, dim, S)
    layer2 = calculate_cycles(L, dim, 4 * dim, S)
    return layer1 + layer2


def compute_mlp_bytes(L, dim):
    l1_b = gemm_bytes(L, 4 * dim, dim)
    l2_b = gemm_bytes(L, dim, 4 * dim)
    return l1_b + l2_b


# ===========================================================================
# Plotting — 3 rows (models) × 4 cols (stages)
#   Top y-axis: total bytes & bytes/cycle
# ===========================================================================
fig, axes = plt.subplots(3, 4, figsize=(24, 16))

for row, (model_name, stages) in enumerate(swin_configs.items()):
    for col, stage in enumerate(stages):
        ax = axes[row, col]

        res       = stage['res']
        dim       = stage['dim']
        num_heads = stage['num_heads']

        L           = res * res
        num_windows = L // W

        # Total bytes (fixed, independent of SA size)
        att_bytes   = compute_attention_bytes(W, dim, num_heads, num_windows)
        mlp_bytes_v = compute_mlp_bytes(L, dim)
        total_bytes = att_bytes + mlp_bytes_v

        # Total cycles (varies with SA size)
        att_cycles   = compute_attention_cycles(W, dim, num_heads, num_windows, s_values)
        mlp_cycles   = compute_mlp_cycles(L, dim, s_values)
        total_cycles = att_cycles + mlp_cycles

        # Bytes / cycle
        bw_att   = att_bytes   / att_cycles
        bw_mlp   = mlp_bytes_v / mlp_cycles
        bw_total = total_bytes / total_cycles

        ax.plot(total_PEs, bw_att,   label=f'Attention ({human_bytes(att_bytes)})',
                marker='o', markersize=4)
        ax.plot(total_PEs, bw_mlp,   label=f'MLP ({human_bytes(mlp_bytes_v)})',
                marker='s', markersize=4)
        ax.plot(total_PEs, bw_total, label=f'Att + MLP ({human_bytes(total_bytes)})',
                marker='^', markersize=4, linewidth=2, color='black')

        ax.set_title(f'{model_name} — Stage {col + 1}\n'
                     f'res={res}×{res}, dim={dim}, heads={num_heads}')
        ax.set_xlabel('Total Processing Elements')
        ax.set_ylabel('Required Bandwidth (Bytes / Cycle)')
        ax.grid(True, linestyle='--', alpha=0.7)
        ax.legend(fontsize=7)

plt.tight_layout()
plt.savefig('bandwidth.png', dpi=150)
plt.show()
