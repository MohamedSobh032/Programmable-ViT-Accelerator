import numpy as np
import os
import math

def build_exp_lut(w=8, input_range=12.0, exp_addr_width=6):
    prec = 2 ** w - 1
    n_exp = 1 << exp_addr_width
    lut = np.zeros(n_exp, dtype=np.int64)
    for idx in range(n_exp):
        actual_x_abs = idx << (w - exp_addr_width)
        val_float = actual_x_abs * (input_range / prec)
        exp_val = np.round(np.exp(-val_float) * prec)
        lut[idx] = np.clip(exp_val, 0, prec)
    return lut

def build_sigma_lut(w=8, input_range=12.0, vector_dim=49, sigma_addr1_width=6, sigma_addr2_width=8):
    prec = 2 ** w - 1
    n_sigma1 = 1 << sigma_addr1_width
    n_sigma2 = 1 << sigma_addr2_width
    sum_width = w + math.ceil(math.log2(vector_dim)) + 1
    
    lut = np.zeros((n_sigma2, n_sigma1), dtype=np.int64)
    for s_idx in range(n_sigma2):
        actual_sum = s_idx << (sum_width - sigma_addr2_width)
        if actual_sum == 0:
            actual_sum = 1 # Avoid division by zero
            
        for e_idx in range(n_sigma1):
            actual_x_abs = e_idx << (w - sigma_addr1_width)
            val_float = actual_x_abs * (input_range / prec)
            exp_val = np.exp(-val_float)
            
            sum_float = actual_sum / prec
            out_val = np.round((exp_val / sum_float) * prec)
            lut[s_idx, e_idx] = np.clip(out_val, 0, prec)
    return lut

def write_mem_file(filename, data, width=8):
    format_str = f"{{:0{width//4}X}}"
    with open(filename, 'w') as f:
        for val in data:
            f.write(f"{format_str.format(val)}\n")

if __name__ == "__main__":
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../rtl/softmax/lut_based')
    os.makedirs(out_dir, exist_ok=True)
    
    w = 8
    
    print("Generating exp_lut.mem...")
    exp_lut = build_exp_lut(w=w)
    write_mem_file(os.path.join(out_dir, 'exp_lut.mem'), exp_lut, width=w)
    print(f"Generated exp_lut.mem with {len(exp_lut)} entries.")
    
    print("Generating sigma_lut.mem...")
    sigma_lut = build_sigma_lut(w=w)
    # sigma_lut is created with shape (n_sigma2, n_sigma1) so flattening it directly 
    # yields row-major order: sum_idx is the high-order address, matches exactly RTL
    sigma_lut_flat = sigma_lut.flatten()
    write_mem_file(os.path.join(out_dir, 'sigma_lut.mem'), sigma_lut_flat, width=w)
    print(f"Generated sigma_lut.mem with {len(sigma_lut_flat)} entries.")
    
    print(f"Generated successfully in {out_dir}")
