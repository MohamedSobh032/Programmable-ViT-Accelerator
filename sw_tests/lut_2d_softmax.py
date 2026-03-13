import numpy as np
import torch
import torch.nn as nn


class ApproximateSoftmax(nn.Module):
    def __init__(self, w=8, input_range=12.0, n_exp=512, n_sum=512, max_sum=64):
        super().__init__()

        self.w           = w
        self.prec        = 2 ** w - 1
        self.input_range = float(input_range)
        self.n_exp       = n_exp
        self.n_sum       = n_sum
        self.max_sum     = float(max_sum)

        self.scale_x   = self.input_range / (n_exp - 1)   # input quant step
        self.scale_sum = self.max_sum / n_sum             # sum quant step

        self.register_buffer("LUT_exp", torch.from_numpy(self._build_exp_lut()))
        self.register_buffer("LUT_sigma", torch.from_numpy(self._build_sigma_lut()))

    def _build_exp_lut(self):
        """LUT_exp[i] = round(exp(-i · scale_x) · prec)"""
        i = np.arange(self.n_exp, dtype=np.float64)
        return np.round(np.exp(-i * self.scale_x) * self.prec).astype(np.int64)

    def _build_sigma_lut(self):
        """LUT_σ[i, j] = clamp(round(exp(-i·sx) / ((j+1)·ss) · prec), 0, prec)"""
        exp_vals = np.exp(-np.arange(self.n_exp, dtype=np.float64) * self.scale_x)      # (n_exp,)
        sum_vals = (np.arange(1, self.n_sum + 1, dtype=np.float64) * self.scale_sum)    # (n_sum,)
        lut = exp_vals[:, None] / sum_vals[None, :]                                     # (n_exp, n_sum)
        return np.clip(np.round(lut * self.prec), 0, self.prec).astype(np.int64)

    def forward(self, x):
        shape = x.shape
        x2 = x.reshape(-1, shape[-1])                           # (N, L)

        # 1. numerical stability: shift so row-max = 0
        x_norm = x2 - x2.max(dim=-1, keepdim=True).values       # (N, L) <= 0

        # 2. quantise |x_norm| → row index of 1-D / 2-D LUT
        exp_idx = torch.clamp(
            torch.round(-x_norm / self.scale_x).long(),
            0, self.n_exp - 1,
        )                                                        # (N, L)

        # 3. look up quantised exponentials
        exp_q = self.LUT_exp[exp_idx]                            # (N, L)

        # 4. row-wise sum --> de-quantise --> column index of 2-D LUT
        row_sum   = exp_q.sum(dim=-1).float() / self.prec        # (N,)
        sum_idx   = torch.clamp(
            torch.round(row_sum / self.scale_sum).long() - 1,
            0, self.n_sum - 1,
        )                                                        # (N,)

        # 5. 2-D LUT look-up (advanced indexing broadcasts sum_idx per row)
        sum_idx_e = sum_idx.unsqueeze(-1).expand_as(exp_idx)     # (N, L)
        out_q     = self.LUT_sigma[exp_idx, sum_idx_e]           # (N, L)

        # 6. de-quantise
        return (out_q.float() / self.prec).reshape(shape)


if __name__ == "__main__":
    torch.manual_seed(0)

    SEP = "=" * 70

    print(SEP)
    print("Basic test  (batch=2, seq_len=10)")
    print(SEP)

    x          = torch.randn(2, 10)
    ref        = torch.softmax(x, dim=-1)
    approx_mod = ApproximateSoftmax(w=8, max_sum=10)
    out        = approx_mod(x)

    print("Input:\n",              x)
    print("\nReference softmax:\n", ref)
    print("\nLUT softmax:\n",       out)
    print(f"\nMax  absolute error: {(ref - out).abs().max().item():.6f}")
    print(f"Mean absolute error: {(ref - out).abs().mean().item():.6f}")
    print(f"Ref  row sums: {ref.sum(-1).tolist()}")
    print(f"LUT  row sums: {out.sum(-1).tolist()}")

    print(f"\n{SEP}")
    print("Sequence-length sweep  (batch=16)")
    print(SEP)
    for seq_len in [8, 16, 32, 64, 128]:
        x   = torch.randn(16, seq_len)
        ref = torch.softmax(x, dim=-1)
        out = ApproximateSoftmax(w=8, max_sum=seq_len)(x)

        max_e  = (ref - out).abs().max().item()
        mean_e = (ref - out).abs().mean().item()
        sum_e  = (ref.sum(-1) - out.sum(-1)).abs().max().item()
        print(f"  L={seq_len:4d}  |  max_err={max_e:.6f}"
              f"  mean_err={mean_e:.6f}  max_Σ_err={sum_e:.6f}")

    print(f"\n{SEP}")
    print("Bit-width sweep  (seq_len=32, batch=16)")
    print(SEP)
    x   = torch.randn(16, 32)
    ref = torch.softmax(x, dim=-1)
    for w in [4, 6, 8, 10, 12]:
        out = ApproximateSoftmax(w=w, max_sum=32)(x)
        max_e  = (ref - out).abs().max().item()
        mean_e = (ref - out).abs().mean().item()
        print(f"  w={w:2d}  prec={2**w-1:5d}  |"
              f"  max_err={max_e:.6f}  mean_err={mean_e:.6f}")

    print(f"\n{SEP}")
    print("Attention-score shape  (batch=2, heads=4, seq=16, seq=16)")
    print(SEP)
    x   = torch.randn(2, 4, 16, 16)
    ref = torch.softmax(x, dim=-1)
    out = ApproximateSoftmax(w=8, max_sum=16)(x)
    print(f"  Max  absolute error: {(ref - out).abs().max().item():.6f}")
    print(f"  Mean absolute error: {(ref - out).abs().mean().item():.6f}")
    print(f"  Output shape:        {out.shape}")
