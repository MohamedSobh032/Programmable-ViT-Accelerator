import argparse
import os

from lut_2d_softmax import ApproximateSoftmax


def write_mem_file(filename, data, width=8):
    format_str = f"{{:0{width//4}X}}"
    with open(filename, 'w') as f:
        for val in data:
            f.write(f"{format_str.format(val)}\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate softmax exp/sigma ROM contents.")
    parser.add_argument("--output-dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../rtl/softmax/lut_based'))
    parser.add_argument("--w", type=int, default=8)
    parser.add_argument("--input-range", type=float, default=12.0)
    parser.add_argument("--vector-dim", type=int, default=49)
    parser.add_argument("--exp-addr-width", type=int, default=6)
    parser.add_argument("--sigma-addr1-width", type=int, default=6)
    parser.add_argument("--sigma-addr2-width", type=int, default=8)
    args = parser.parse_args()

    out_dir = os.path.abspath(args.output_dir)
    os.makedirs(out_dir, exist_ok=True)

    approx_sm = ApproximateSoftmax(
        w=args.w,
        input_range=args.input_range,
        vector_dim=args.vector_dim,
        exp_addr_width=args.exp_addr_width,
        sigma_addr1_width=args.sigma_addr1_width,
        sigma_addr2_width=args.sigma_addr2_width,
    )
    
    print("Generating exp_lut.mem...")
    exp_lut = approx_sm.LUT_exp.cpu().numpy()
    write_mem_file(os.path.join(out_dir, 'exp_lut.mem'), exp_lut, width=args.w)
    print(f"Generated exp_lut.mem with {len(exp_lut)} entries.")
    
    print("Generating sigma_lut.mem...")
    sigma_lut = approx_sm.LUT_sigma.cpu().numpy()
    # sigma_lut is created with shape (n_sigma2, n_sigma1) so flattening it directly 
    # yields row-major order: sum_idx is the high-order address, matches exactly RTL
    sigma_lut_flat = sigma_lut.flatten()
    write_mem_file(os.path.join(out_dir, 'sigma_lut.mem'), sigma_lut_flat, width=args.w)
    print(f"Generated sigma_lut.mem with {len(sigma_lut_flat)} entries.")
    
    print(f"Generated successfully in {out_dir}")
