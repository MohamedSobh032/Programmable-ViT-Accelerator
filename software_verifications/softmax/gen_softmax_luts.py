import numpy as np
import os

def build_exp_lut(w=8, input_range=12.0, n_exp=512):
    prec = 2 ** w - 1
    scale_x = input_range / (n_exp - 1)
    i = np.arange(n_exp, dtype=np.float64)
    lut = np.round(np.exp(-i * scale_x) * prec).astype(np.int64)
    return lut

def build_sigma_lut(w=8, input_range=12.0, n_exp=512, n_sum=512, max_sum=64):
    prec = 2 ** w - 1
    scale_x = input_range / (n_exp - 1)
    scale_sum = float(max_sum) / n_sum
    
    exp_vals = np.exp(-np.arange(n_exp, dtype=np.float64) * scale_x)
    sum_vals = (np.arange(1, n_sum + 1, dtype=np.float64) * scale_sum)
    lut = exp_vals[:, None] / sum_vals[None, :]
    return np.clip(np.round(lut * prec), 0, prec).astype(np.int64)

def write_mem_file(filename, data, width=8):
    format_str = f"{{:0{width//4}X}}"
    with open(filename, 'w') as f:
        for val in data:
            f.write(f"{format_str.format(val)}\n")

if __name__ == "__main__":
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../rtl/softmax')
    os.makedirs(out_dir, exist_ok=True)
    
    # Configuration matches default in python test
    w = 8
    
    print("Generating exp_lut...")
    exp_lut = build_exp_lut(w=w)
    write_mem_file(os.path.join(out_dir, 'exp_lut.mem'), exp_lut, width=w)
    
    print("Generating sigma_lut...")
    sigma_lut = build_sigma_lut(w=w)
    # Flatten 2D array: row-major order (exp_idx is MSB of address, sum_idx is LSB)
    sigma_lut_flat = sigma_lut.flatten()
    write_mem_file(os.path.join(out_dir, 'sigma_lut.mem'), sigma_lut_flat, width=w)
    
    print(f"Generated successfully in {out_dir}")
