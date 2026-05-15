import numpy as np
import torch
import torch.nn as nn
import math


def compute_requant_fixed_point(ratio: float) -> tuple[int, int]:
    ratio = float(ratio)
    mantissa, exp = math.frexp(ratio)
    multiplier = int(round(mantissa * (1 << 31)))
    if multiplier == (1 << 31):
        multiplier >>= 1
        exp += 1
    shift = 31 - exp
    return multiplier, shift


def requantize_precomputed(acc: torch.Tensor, multiplier: int, shift: int) -> torch.Tensor:
    acc = acc.long()
    scaled = acc * int(multiplier)
    if shift >= 0:
        half = (1 << (shift - 1)) if shift > 0 else 0
        return (scaled + half) >> shift
    return scaled << (-shift)

class ApproximateSoftmax(nn.Module):
    def __init__(
        self,
        w=8,
        input_range=12.0,
        vector_dim=49,
        exp_addr_width=6,
        sigma_addr1_width=6,
        sigma_addr2_width=8,
        input_scale_ratio=1.0,
    ):
        super().__init__()

        self.w = w
        self.prec = 2 ** w - 1
        self.input_range = float(input_range)
        self.vector_dim = vector_dim
        
        self.exp_addr_width = exp_addr_width
        self.sigma_addr1_width = sigma_addr1_width
        self.sigma_addr2_width = sigma_addr2_width
        
        self.sum_width = self.w + math.ceil(math.log2(self.vector_dim)) + 1
        
        self.n_exp = 1 << self.exp_addr_width
        self.n_sigma1 = 1 << self.sigma_addr1_width
        self.n_sigma2 = 1 << self.sigma_addr2_width
        self.input_scale_ratio = float(input_scale_ratio)
        self.input_scale_m, self.input_scale_shift = compute_requant_fixed_point(self.input_scale_ratio)

        self.register_buffer("LUT_exp", torch.from_numpy(self._build_exp_lut()))
        self.register_buffer("LUT_sigma", torch.from_numpy(self._build_sigma_lut()))

    def _build_exp_lut(self):
        """Build exactly matching the hardware bit slicing logic for inputs."""
        lut = np.zeros(self.n_exp, dtype=np.int64)
        for idx in range(self.n_exp):
            # hardware logic: the slice corresponds to starting value
            actual_x_abs = idx << (self.w - self.exp_addr_width)
            val_float = actual_x_abs * (self.input_range / self.prec)
            exp_val = np.round(np.exp(-val_float) * self.prec)
            lut[idx] = np.clip(exp_val, 0, self.prec)
        return lut

    def _build_sigma_lut(self):
        """Build matching hardware 2D lookup.
           Keys are (sum_idx, sigma_idx1).
           Hardware address = {idx_sum, idx_element}. So sum_idx is MSB (rows)."""
        lut = np.zeros((self.n_sigma2, self.n_sigma1), dtype=np.int64)
        for s_idx in range(self.n_sigma2):
            actual_sum = s_idx << (self.sum_width - self.sigma_addr2_width)
            if actual_sum == 0:
                actual_sum = 1 # Avoid division by zero
                
            for e_idx in range(self.n_sigma1):
                actual_x_abs = e_idx << (self.w - self.sigma_addr1_width)
                
                # Floating point exponent
                val_float = actual_x_abs * (self.input_range / self.prec)
                exp_val = np.exp(-val_float)
                
                sum_float = actual_sum / self.prec
                
                out_val = np.round((exp_val / sum_float) * self.prec)
                lut[s_idx, e_idx] = np.clip(out_val, 0, self.prec)
        return lut

    def _scale_to_lut_domain(self, raw_x_abs: torch.Tensor) -> torch.Tensor:
        x_abs = requantize_precomputed(raw_x_abs.long(), self.input_scale_m, self.input_scale_shift)
        return x_abs.clamp(0, self.prec).long()

    def _lookup_prob_codes(self, x_abs: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        shape = x_abs.shape
        x_abs_2d = x_abs.reshape(-1, shape[-1]).long()

        if mask is None:
            mask_2d = torch.zeros_like(x_abs_2d, dtype=torch.bool)
        else:
            mask_2d = mask.to(torch.bool).reshape(-1, shape[-1])

        exp_idx = x_abs_2d >> (self.w - self.exp_addr_width)
        exp_idx = torch.clamp(exp_idx, 0, self.n_exp - 1)

        exp_q = self.LUT_exp[exp_idx].long()
        exp_q = exp_q.masked_fill(mask_2d, 0)

        row_sum = exp_q.sum(dim=-1).long()
        sum_idx = row_sum >> (self.sum_width - self.sigma_addr2_width)
        sum_idx = torch.clamp(sum_idx, 0, self.n_sigma2 - 1)

        sigma_idx1 = x_abs_2d >> (self.w - self.sigma_addr1_width)
        sigma_idx1 = torch.clamp(sigma_idx1, 0, self.n_sigma1 - 1)

        sum_idx_e = sum_idx.unsqueeze(-1).expand_as(sigma_idx1)
        out_q = self.LUT_sigma[sum_idx_e, sigma_idx1].long()
        out_q = out_q.masked_fill(mask_2d, 0)
        return out_q.reshape(shape)

    def forward_quantized(self, logits_q: torch.Tensor, mask: torch.Tensor | None = None, return_quantized: bool = False):
        shape = logits_q.shape
        logits_2d = logits_q.long().reshape(-1, shape[-1])

        if mask is None:
            mask_2d = torch.zeros_like(logits_2d, dtype=torch.bool)
        else:
            mask_2d = mask.to(torch.bool).reshape(-1, shape[-1])

        active_2d = ~mask_2d
        row_max = torch.where(
            active_2d,
            logits_2d,
            torch.full_like(logits_2d, -(1 << (self.w - 1))),
        ).amax(dim=-1, keepdim=True)
        raw_x_abs = (row_max - logits_2d) & self.prec
        x_abs = self._scale_to_lut_domain(raw_x_abs)
        q_out = self._lookup_prob_codes(x_abs, mask=mask_2d).long()

        if return_quantized:
            return q_out.reshape(shape)
        return (q_out.float() / self.prec).reshape(shape)

    def forward(self, x):
        shape = x.shape
        x2 = x.reshape(-1, shape[-1])                           # (N, L)

        # 1. numerical stability: shift so row-max = 0
        x_norm = x2 - x2.max(dim=-1, keepdim=True).values       # (N, L) <= 0

        # Quantize to 8-bit integers representing hardware signal
        x_abs = torch.clamp(torch.round(-x_norm * (self.prec / self.input_range)), 0, self.prec).long()

        # 2. Look up quantised probabilities in LUT-domain.
        out_q = self._lookup_prob_codes(x_abs)

        # 3. de-quantise
        return (out_q.float() / self.prec).reshape(shape)


if __name__ == "__main__":
    torch.manual_seed(0)

    SEP = "=" * 70

    print(SEP)
    print("Basic test  (batch=2, seq_len=10)")
    print(SEP)

    x          = torch.randn(2, 10)
    ref        = torch.softmax(x, dim=-1)
    # Provide a max_sum argument just like before to avoid errors in legacy test loop
    # We ignore max_sum but this prevents crashes from existing tests
    approx_mod = ApproximateSoftmax(w=8, vector_dim=10)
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
    for seq_len in [8, 16, 32, 64, 49]:
        x   = torch.randn(16, seq_len)
        ref = torch.softmax(x, dim=-1)
        out = ApproximateSoftmax(w=8, vector_dim=seq_len)(x)

        max_e  = (ref - out).abs().max().item()
        mean_e = (ref - out).abs().mean().item()
        sum_e  = (ref.sum(-1) - out.sum(-1)).abs().max().item()
        print(f"  L={seq_len:4d}  |  max_err={max_e:.6f}"
              f"  mean_err={mean_e:.6f}  max_Σ_err={sum_e:.6f}")

    print(f"\n{SEP}")
    print("Bit-width sweep  (seq_len=49, batch=16)")
    print(SEP)
    x   = torch.randn(16, 49)
    ref = torch.softmax(x, dim=-1)
    for w in [8]:
        out = ApproximateSoftmax(w=w, vector_dim=49)(x)
        max_e  = (ref - out).abs().max().item()
        mean_e = (ref - out).abs().mean().item()
        print(f"  w={w:2d}  prec={2**w-1:5d}  |"
              f"  max_err={max_e:.6f}  mean_err={mean_e:.6f}")

    print(f"\n{SEP}")
    print("Attention-score shape  (batch=2, heads=4, seq=49, seq=49)")
    print(SEP)
    x   = torch.randn(2, 4, 49, 49)
    ref = torch.softmax(x, dim=-1)
    out = ApproximateSoftmax(w=8, vector_dim=49)(x)
    print(f"  Max  absolute error: {(ref - out).abs().max().item():.6f}")
    print(f"  Mean absolute error: {(ref - out).abs().mean().item():.6f}")
    print(f"  Output shape:        {out.shape}")
