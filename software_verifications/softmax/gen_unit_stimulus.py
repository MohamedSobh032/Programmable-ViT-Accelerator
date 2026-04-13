#!/usr/bin/env python3
import os
import random
from pathlib import Path
from lut_2d_softmax import ApproximateSoftmax

def generate_exp_stimulus(num_cases=1000, out_dir="."):
    approx_sm = ApproximateSoftmax()
    
    with open(os.path.join(out_dir, "exp_input_stimulus.txt"), 'w') as f_in, \
         open(os.path.join(out_dir, "exp_golden_output.txt"), 'w') as f_out:
         
        for _ in range(num_cases):
            x_abs = random.randint(0, 255)
            
            exp_idx = x_abs >> (approx_sm.w - approx_sm.exp_addr_width)
            # Ensure clamping just as in python model
            exp_idx = min(exp_idx, approx_sm.n_exp - 1)
            exp_q = approx_sm.LUT_exp[exp_idx]
            
            f_in.write(f"{x_abs:02X}\n")
            f_out.write(f"{exp_q:02X}\n")

def generate_sigma_stimulus(num_cases=1000, out_dir="."):
    approx_sm = ApproximateSoftmax()
    
    with open(os.path.join(out_dir, "sigma_input_stimulus.txt"), 'w') as f_in, \
         open(os.path.join(out_dir, "sigma_golden_output.txt"), 'w') as f_out:
         
        for _ in range(num_cases):
            x_abs = random.randint(0, 255)
            # sum_in is up to 15 bits. So max value is 49 * 255 = 12495.
            sum_in = random.randint(0, 12495)
            
            sum_idx = sum_in >> (approx_sm.sum_width - approx_sm.sigma_addr2_width)
            sum_idx = min(sum_idx, approx_sm.n_sigma2 - 1)
            
            sigma_idx1 = x_abs >> (approx_sm.w - approx_sm.sigma_addr1_width)
            sigma_idx1 = min(sigma_idx1, approx_sm.n_sigma1 - 1)
            
            out_q = approx_sm.LUT_sigma[sum_idx, sigma_idx1]
            
            f_in.write(f"{sum_in:04X} {x_abs:02X}\n")
            f_out.write(f"{out_q:02X}\n")

if __name__ == "__main__":
    out_dir = Path(__file__).parent.parent.parent / "tests" / "softmax" / "lut_based"
    out_dir.mkdir(parents=True, exist_ok=True)
    generate_exp_stimulus(num_cases=1000, out_dir=out_dir)
    generate_sigma_stimulus(num_cases=1000, out_dir=out_dir)
    print(f"Generated unit test stimuli in {out_dir}")
