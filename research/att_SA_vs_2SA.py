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
W = 49  # tokens per window (el window fl paper kanet 7x7)

# Systolic dimensions to evaluate (1D vs 2D arrays with same total PEs)
total_PEs = np.arange(40, 801, 20)                      # PEs
s_values_two_dim = np.round((total_PEs / 2) ** 0.5)     # S for 2 SAs with total_PEs = 2S²
s_values_one_dim = np.round(total_PEs ** 0.5)           # S for SAs with total_PEs = S²

# General computation for cycles taken in the systolic array
# Equation: cycles = (ceil(M/S) * ceil(N/S) * K) + (2*S - 2)
def calculate_cycles(M, N, K, S):
    tiles_m = np.ceil(M / S)
    tiles_n = np.ceil(N / S)
    compute_time = (tiles_m * tiles_n * K)
    overhead = (2 * S - 2)
    return compute_time + overhead

# Attention cycle computation for 1 SA vs 2 SA configurations
def compute_attention_1sa(W, dim, num_heads, num_windows, S):
    """
    QKV uses a single fused weight matrix (dim, 3·dim).
    All operations are sequential.
    """
    head_dim = dim // num_heads

    # QKV projection: (W, dim) * (dim, 3·dim)
    qkv = calculate_cycles(W, 3 * dim, dim, S)

    # Q·Kᵀ per head: (W, head_dim) * (head_dim, W) * num_heads
    qkt = num_heads * calculate_cycles(W, W, head_dim, S)

    # Att·V per head: (W, W) * (W, head_dim) * num_heads
    attv = num_heads * calculate_cycles(W, head_dim, W, S)

    # Output projection: (W, dim) * (dim, dim)
    out_proj = calculate_cycles(W, dim, dim, S)

    return num_windows * (qkv + qkt + attv + out_proj)

def compute_attention_2sa(W, dim, num_heads, num_windows, S):
    """
    2 systolic arrays, each with S processing elements.
    Q, K, V projections each use a separate (dim, dim) weight matrix.

    Pipeline per window:
        step 1: SA1: Q proj   | SA2: K proj ---> max(Q, K)
        step 2: SA1: Q * K    | SA2: V proj ---> max(Q * K, V)
        step 3: SA1: Att*V    | SA2: Idle   ---> attv
        step 4: SA1: Out proj | SA2: Idle   ---> out_proj
    """
    head_dim = dim // num_heads

    # Individual projections: (W, dim) × (dim, dim)
    q_proj = calculate_cycles(W, dim, dim, S) # write it once, since Q, K, V have same dimensions and cycles

    # Q·Kᵀ all heads
    qkt = num_heads * calculate_cycles(W, W, head_dim, S)

    # Att·V all heads
    attv = num_heads * calculate_cycles(W, head_dim, W, S)

    # Output projection
    out_proj = calculate_cycles(W, dim, dim, S)

    per_window = (q_proj + np.maximum(qkt, q_proj) + attv + out_proj)

    return num_windows * per_window

fig, axes = plt.subplots(3, 4, figsize=(24, 16))
for row, (model_name, stages) in enumerate(swin_configs.items()):
    for col, stage in enumerate(stages):
        ax = axes[row, col]

        res = stage['res']
        dim = stage['dim']
        num_heads = stage['num_heads']

        L = res * res           # total tokens in the stage
        num_windows = L // W    # total number of windows = all tokens / tokens per window

        cycles_1sa = compute_attention_1sa(W, dim, num_heads, num_windows, s_values_one_dim)
        cycles_2sa = compute_attention_2sa(W, dim, num_heads, num_windows, s_values_two_dim)

        ax.plot(total_PEs, cycles_1sa, label='1 Systolic Array', marker='o', markersize=4)
        ax.plot(total_PEs, cycles_2sa, label='2 Systolic Arrays', marker='s', markersize=4)

        ax.set_title(f'{model_name} -- Stage {col + 1}\nres={res}×{res}, dim={dim}, heads={num_heads}')
        ax.set_xlabel('Systolic Array Size (Total PEs)')
        ax.set_ylabel('Total Cycles')
        ax.grid(True, linestyle='--', alpha=0.7)
        ax.legend(fontsize=8)
        ax.set_yscale('log')

plt.tight_layout()
plt.savefig('swin_attention_cycles.png', dpi=150)
plt.show()
