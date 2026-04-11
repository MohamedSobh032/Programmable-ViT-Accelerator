#!/usr/bin/env python3
"""
trace_reader.py — Inspect exported FQ-ViT CIFAR-10 per-layer trace data.

This script reads tensors saved by the fqvit_swin_cifar10 notebook
and provides easy inspection of layer activations, weights, and
quantization parameters.

Directory structure expected:
  trace_data/
    activations/     ← input_0.pt, output.pt, etc.
    weights/         ← weight.pt, bias.pt, etc.
    quant_params/    ← quant_scale.pt, quant_zero_point.pt, etc.
    npy/             ← same files in .npy format
    metadata.json    ← layer names, shapes, types

Usage examples:
  python trace_reader.py --list
  python trace_reader.py --layer patch_embed
  python trace_reader.py --layer "layers.0.blocks.0.attn.qkv" --key weight
  python trace_reader.py --search attn --key output
  python trace_reader.py --stats
  python trace_reader.py --layer patch_embed --verbose
  python trace_reader.py --compare-layers patch_embed layers.0.downsample
"""

import argparse
import json
import os
import sys
import glob
from pathlib import Path

import numpy as np

# ── Optional torch import ─────────────────────────────────────────────────────
try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

TRACE_DIR = "./trace_data"  # Default; override with --trace-dir


# ── File utilities ─────────────────────────────────────────────────────────────

def safe_name(layer_name: str) -> str:
    """Convert a dotted module name to a filesystem-safe filename prefix."""
    return layer_name.replace(".", "__").replace("/", "_")


def original_name(safe: str) -> str:
    """Reverse of safe_name (best effort)."""
    return safe.replace("__", ".")


def load_metadata(trace_dir: str) -> dict:
    meta_path = os.path.join(trace_dir, "metadata.json")
    if not os.path.isfile(meta_path):
        raise FileNotFoundError(
            f"metadata.json not found in '{trace_dir}'.\n"
            "Make sure you point --trace-dir to the correct directory."
        )
    with open(meta_path) as f:
        return json.load(f)


def find_tensor_files(trace_dir: str, layer_name: str, key: str = None) -> list:
    """
    Locate all .pt (or .npy) files for the given layer name.
    Optionally filter by key (e.g. 'weight', 'output', 'quant_scale').
    """
    prefix = safe_name(layer_name)
    suffix = f"__{key}" if key else ""

    # Search .pt first (exact values, preferred)
    patterns = [
        os.path.join(trace_dir, "activations",   f"{prefix}{suffix}*.pt"),
        os.path.join(trace_dir, "weights",        f"{prefix}{suffix}*.pt"),
        os.path.join(trace_dir, "quant_params",   f"{prefix}{suffix}*.pt"),
        os.path.join(trace_dir, "**",             f"{prefix}{suffix}*.pt"),
    ]
    files = []
    for p in patterns:
        files.extend(glob.glob(p, recursive=True))

    if not files:
        # Fallback to .npy
        npy_patterns = [
            os.path.join(trace_dir, "npy", "activations",  f"{prefix}{suffix}*.npy"),
            os.path.join(trace_dir, "npy", "weights",       f"{prefix}{suffix}*.npy"),
            os.path.join(trace_dir, "npy", "quant_params",  f"{prefix}{suffix}*.npy"),
            os.path.join(trace_dir, "npy", "**",            f"{prefix}{suffix}*.npy"),
        ]
        for p in npy_patterns:
            files.extend(glob.glob(p, recursive=True))

    # Deduplicate and sort
    return sorted(set(files))


def load_tensor(fpath: str) -> np.ndarray:
    """Load a tensor from .pt or .npy, always returning a numpy array."""
    if fpath.endswith(".pt"):
        if not HAS_TORCH:
            raise RuntimeError(
                "PyTorch is required to load .pt files.\n"
                "Install it with: pip install torch\n"
                "Or use the .npy files in trace_data/npy/"
            )
        t = torch.load(fpath, map_location="cpu")
        if isinstance(t, torch.Tensor):
            return t.float().numpy() if t.dtype == torch.bfloat16 else t.numpy()
        return np.array(t)
    elif fpath.endswith(".npy"):
        return np.load(fpath)
    else:
        raise ValueError(f"Unsupported file format: {fpath}")


def _broadcast_param_for_tensor(param: np.ndarray, tensor_shape: tuple) -> np.ndarray:
    """Best-effort broadcasting of scale/zero-point arrays onto tensor shape."""
    if param.ndim == 0:
        return param

    if param.ndim > 1:
        return np.broadcast_to(param, tensor_shape)

    # 1D case: try common quantization layouts.
    candidates = [
        (param.shape[0],),
        (param.shape[0],) + (1,) * (len(tensor_shape) - 1),
        (1,) * (len(tensor_shape) - 1) + (param.shape[0],),
    ]
    if len(tensor_shape) == 2:
        candidates.append((1, param.shape[0]))

    for shp in candidates:
        try:
            return np.broadcast_to(param.reshape(shp), tensor_shape)
        except ValueError:
            continue

    raise ValueError(
        f"Could not broadcast param shape {param.shape} to tensor shape {tensor_shape}"
    )


def reconstruct_int_codes(x: np.ndarray, scale: np.ndarray, zero_point: np.ndarray) -> np.ndarray:
    """Reconstruct integer-domain codes with q = round(x / scale + zero_point)."""
    x_f = x.astype(np.float64, copy=False)
    s_f = scale.astype(np.float64, copy=False)
    zp_f = zero_point.astype(np.float64, copy=False)

    s_b = _broadcast_param_for_tensor(s_f, x_f.shape)
    zp_b = _broadcast_param_for_tensor(zp_f, x_f.shape)
    q = np.rint(x_f / s_b + zp_b)
    return q.astype(np.int64)


def infer_integer_dtype(arr: np.ndarray) -> np.dtype:
    """Infer a compact integer dtype that can safely store arr values."""
    qmin = int(arr.min())
    qmax = int(arr.max())

    if qmin >= 0:
        if qmax <= np.iinfo(np.uint8).max:
            return np.uint8
        if qmax <= np.iinfo(np.uint16).max:
            return np.uint16
        if qmax <= np.iinfo(np.uint32).max:
            return np.uint32
        return np.uint64

    if qmin >= np.iinfo(np.int8).min and qmax <= np.iinfo(np.int8).max:
        return np.int8
    if qmin >= np.iinfo(np.int16).min and qmax <= np.iinfo(np.int16).max:
        return np.int16
    if qmin >= np.iinfo(np.int32).min and qmax <= np.iinfo(np.int32).max:
        return np.int32
    return np.int64


def dump_full_array(log_file, label: str, arr: np.ndarray):
    """Write full tensor values (no truncation) to an open log file handle."""
    log_file.write(f"\n=== {label} ===\n")
    log_file.write(f"shape={arr.shape} dtype={arr.dtype}\n")
    full_str = np.array2string(arr, threshold=arr.size, max_line_width=240)
    log_file.write(full_str)
    log_file.write("\n")


def maybe_export_reconstructed_pt(
    out_dir: str,
    layer_name: str,
    tensor_key: str,
    q_arr: np.ndarray,
):
    """Save reconstructed integer tensor as .pt with inferred integer dtype."""
    if out_dir is None:
        return None
    if not HAS_TORCH:
        raise RuntimeError("PyTorch is required to export reconstructed .pt files")

    os.makedirs(out_dir, exist_ok=True)
    np_dtype = infer_integer_dtype(q_arr)
    cast_arr = q_arr.astype(np_dtype, copy=False)
    t = torch.from_numpy(cast_arr)
    out_name = f"{safe_name(layer_name)}__{tensor_key}__reconstructed.pt"
    out_path = os.path.join(out_dir, out_name)
    torch.save(t, out_path)
    return out_path, str(np_dtype)


# ── Display utilities ──────────────────────────────────────────────────────────

def print_stats(arr: np.ndarray, name: str = "tensor", verbose: bool = False):
    """Print statistical summary of a tensor array."""
    flat = arr.flatten()
    print(f"  ┌─ {name}")
    print(f"  │  shape    : {arr.shape}")
    print(f"  │  dtype    : {arr.dtype}")
    print(f"  │  min      : {flat.min():.8f}")
    print(f"  │  max      : {flat.max():.8f}")
    print(f"  │  mean     : {flat.mean():.8f}")
    print(f"  │  std      : {flat.std():.8f}")
    print(f"  │  abs_mean : {np.abs(flat).mean():.8f}")
    print(f"  │  nonzero  : {np.count_nonzero(flat):,} / {flat.size:,}  "
          f"({100*np.count_nonzero(flat)/flat.size:.1f}%)")
    if verbose and flat.size > 0:
        n = min(20, flat.size)
        print(f"  │  first {n} values: {flat[:n]}")
        if flat.size > n:
            print(f"  │  last  {n} values: {flat[-n:]}")
    # Distribution histogram (ASCII)
    if flat.size > 1:
        hist, edges = np.histogram(flat, bins=10)
        hist_norm   = (hist / hist.max() * 20).astype(int)
        print(f"  │  distribution (10 bins):")
        for i, (h, e0, e1) in enumerate(zip(hist_norm, edges[:-1], edges[1:])):
            bar = "█" * h + "░" * (20 - h)
            print(f"  │    [{e0:+.4f} … {e1:+.4f}]  {bar}  ({hist[i]:,})")
    print(f"  └{'─'*50}")


def separator(title: str = "", width: int = 65):
    if title:
        pad = (width - len(title) - 4) // 2
        print(f"\n{'─'*pad}  {title}  {'─'*(width - pad - len(title) - 4)}")
    else:
        print(f"\n{'─'*width}")


# ── Commands ───────────────────────────────────────────────────────────────────

def cmd_list(metadata: dict, filter_type: str = None):
    """List all traced layers with their types."""
    rows = [(name, meta.get("type", "")) for name, meta in metadata.items()]
    if filter_type:
        rows = [(n, t) for n, t in rows if filter_type.lower() in t.lower()]

    separator(f"Traced Layers  ({len(rows)} shown of {len(metadata)})")
    print(f"  {'#':<5}  {'Layer Name':<58}  Type")
    print(f"  {'─'*5}  {'─'*58}  {'─'*25}")
    for i, (name, ltype) in enumerate(rows):
        print(f"  {i:<5}  {name:<58}  {ltype}")


def cmd_layer(trace_dir: str, layer_name: str, key: str, metadata: dict,
              verbose: bool = False, reconstruct_int: bool = False,
              dump_full_log_path: str = None, export_reconstructed_pt_dir: str = None):
    """Inspect a specific layer — prints stats for all its tensors."""
    # Exact match first
    if layer_name not in metadata:
        matches = [n for n in metadata if layer_name.lower() in n.lower()]
        if not matches:
            print(f'\nLayer "{layer_name}" not found.')
            print("Use --list to see all available layers.")
            return
        print(f'\nExact match not found for "{layer_name}".')
        print("Did you mean one of these?")
        for m in matches[:15]:
            print(f"  {m}")
        return

    meta = metadata[layer_name]
    separator(f"Layer: {layer_name}")
    print(f"  Module type : {meta.get('type', 'unknown')}")

    files = find_tensor_files(trace_dir, layer_name, key)
    if not files:
        print(f"  No tensor files found (key={key})")
        print(f"  Hint: try without --key to see all tensors for this layer")
        return

    scale = None
    zero_point = None
    log_file = None

    if dump_full_log_path:
        os.makedirs(os.path.dirname(os.path.abspath(dump_full_log_path)), exist_ok=True)
        log_file = open(dump_full_log_path, "w", encoding="utf-8")
        log_file.write(f"Layer: {layer_name}\n")
        log_file.write(f"Module type: {meta.get('type', 'unknown')}\n")

    if reconstruct_int:
        scale_files = find_tensor_files(trace_dir, layer_name, "quant_scale")
        zp_files = find_tensor_files(trace_dir, layer_name, "quant_zero_point")
        if scale_files and zp_files:
            scale = load_tensor(scale_files[0])
            zero_point = load_tensor(zp_files[0])
            print("  Reconstruct-int mode: ON (using quant_scale + quant_zero_point)")
        else:
            print("  Reconstruct-int mode: ON but quant params are missing for this layer")

    for fpath in files:
        fname = os.path.basename(fpath).replace(safe_name(layer_name) + "__", "").replace(".pt", "").replace(".npy", "")
        arr = load_tensor(fpath)
        print_stats(arr, name=fname, verbose=verbose)
        if log_file is not None:
            dump_full_array(log_file, f"{layer_name}:{fname}", arr)

        if reconstruct_int and scale is not None and zero_point is not None:
            if fname in {"quant_scale", "quant_zero_point"}:
                continue
            try:
                q_arr = reconstruct_int_codes(arr, scale, zero_point)
                print_stats(q_arr, name=f"{fname} (reconstructed_int)", verbose=verbose)
                if log_file is not None:
                    dump_full_array(log_file, f"{layer_name}:{fname}:reconstructed_int", q_arr)
                export_info = maybe_export_reconstructed_pt(
                    export_reconstructed_pt_dir,
                    layer_name,
                    fname,
                    q_arr,
                )
                if export_info is not None:
                    out_path, dtype_name = export_info
                    print(f"  Saved reconstructed .pt: {out_path}  [{dtype_name}]")
            except Exception as e:
                print(f"  ! Could not reconstruct int for '{fname}': {e}")

    if log_file is not None:
        log_file.close()
        print(f"  Full tensor dump written to: {os.path.abspath(dump_full_log_path)}")


def cmd_search(trace_dir: str, query: str, key: str, metadata: dict,
               verbose: bool = False, reconstruct_int: bool = False,
               dump_full_log_path: str = None, export_reconstructed_pt_dir: str = None):
    """Search for layers containing a substring and print their tensor stats."""
    matches = [n for n in metadata if query.lower() in n.lower()]
    separator(f'Search: "{query}"  ({len(matches)} matches)')

    if not matches:
        print(f"  No layers found matching '{query}'.")
        return

    log_file = None
    if dump_full_log_path:
        os.makedirs(os.path.dirname(os.path.abspath(dump_full_log_path)), exist_ok=True)
        log_file = open(dump_full_log_path, "w", encoding="utf-8")
        log_file.write(f"Search query: {query}\n")

    for layer_name in matches:
        files = find_tensor_files(trace_dir, layer_name, key)
        layer_type = metadata[layer_name].get("type", "")
        print(f"\n  Layer: {layer_name}  [{layer_type}]")

        scale = None
        zero_point = None
        if reconstruct_int:
            scale_files = find_tensor_files(trace_dir, layer_name, "quant_scale")
            zp_files = find_tensor_files(trace_dir, layer_name, "quant_zero_point")
            if scale_files and zp_files:
                scale = load_tensor(scale_files[0])
                zero_point = load_tensor(zp_files[0])

        if not files:
            print(f"    (no tensor files found)")
            continue
        for fpath in files:
            fname = os.path.basename(fpath).replace(safe_name(layer_name) + "__", "").replace(".pt", "").replace(".npy", "")
            arr = load_tensor(fpath)
            shape_str = str(arr.shape)
            print(f"    {fname:<30}  shape={shape_str:<30}  "
                  f"min={arr.min():+.4f}  max={arr.max():+.4f}  "
                  f"mean={arr.mean():+.4f}  std={arr.std():.4f}")
            if verbose:
                flat = arr.flatten()
                print(f"      first 10: {flat[:10]}")
            if log_file is not None:
                dump_full_array(log_file, f"{layer_name}:{fname}", arr)

            if reconstruct_int and scale is not None and zero_point is not None and fname not in {"quant_scale", "quant_zero_point"}:
                try:
                    q_arr = reconstruct_int_codes(arr, scale, zero_point)
                    q_dtype = infer_integer_dtype(q_arr)
                    print(f"      reconstructed_int: shape={q_arr.shape} dtype={q_dtype}")
                    if log_file is not None:
                        dump_full_array(log_file, f"{layer_name}:{fname}:reconstructed_int", q_arr)
                    export_info = maybe_export_reconstructed_pt(
                        export_reconstructed_pt_dir,
                        layer_name,
                        fname,
                        q_arr,
                    )
                    if export_info is not None:
                        out_path, dtype_name = export_info
                        print(f"      saved reconstructed .pt: {out_path}  [{dtype_name}]")
                except Exception as e:
                    print(f"      ! reconstruct-int failed: {e}")

    if log_file is not None:
        log_file.close()
        print(f"\n  Full tensor dump written to: {os.path.abspath(dump_full_log_path)}")


def cmd_stats(trace_dir: str, metadata: dict):
    """Print global statistics: file counts, sizes, and layer types."""
    separator("Global Trace Statistics")

    # File counts by category
    counts = {"activations": 0, "weights": 0, "quant_params": 0, "npy": 0}
    total_size_mb = 0.0
    for root, dirs, files in os.walk(trace_dir):
        for f in files:
            fpath = os.path.join(root, f)
            fsize = os.path.getsize(fpath) / (1024 ** 2)
            total_size_mb += fsize
            if "npy" in root:
                counts["npy"] += 1
            elif "weight" in f or "bias" in f:
                counts["weights"] += 1
            elif "quant" in f:
                counts["quant_params"] += 1
            elif f.endswith(".pt") or f.endswith(".npy"):
                counts["activations"] += 1

    # Layer type distribution
    type_dist = {}
    for name, meta in metadata.items():
        t = meta.get("type", "unknown")
        type_dist[t] = type_dist.get(t, 0) + 1

    print(f"  Trace directory   : {os.path.abspath(trace_dir)}")
    print(f"  Total layers      : {len(metadata)}")
    print(f"  Total disk usage  : {total_size_mb:.1f} MB")
    print()
    print(f"  Tensor files (.pt):")
    print(f"    Activations     : {counts['activations']}")
    print(f"    Weights/biases  : {counts['weights']}")
    print(f"    Quant params    : {counts['quant_params']}")
    print(f"  NumPy files (.npy): {counts['npy']}")
    print()
    print(f"  Layer type distribution:")
    for ltype, count in sorted(type_dist.items(), key=lambda x: -x[1]):
        bar = "█" * min(count, 40)
        print(f"    {ltype:<30} {count:>5}  {bar}")


def cmd_compare_layers(trace_dir: str, layer_names: list, key: str, metadata: dict):
    """Compare a specific tensor key across multiple layers side by side."""
    separator(f"Layer Comparison: key={key or 'output'}")
    compare_key = key or "output"
    print(f"  {'Layer':<55}  {'Shape':<25}  min        max        mean       std")
    print(f"  {'─'*55}  {'─'*25}  {'─'*10} {'─'*10} {'─'*10} {'─'*10}")

    for layer_name in layer_names:
        if layer_name not in metadata:
            print(f"  {layer_name:<55}  NOT FOUND")
            continue
        files = find_tensor_files(trace_dir, layer_name, compare_key)
        if not files:
            print(f"  {layer_name:<55}  no '{compare_key}' tensor")
            continue
        arr = load_tensor(files[0])
        flat = arr.flatten()
        print(f"  {layer_name:<55}  {str(arr.shape):<25}  "
              f"{flat.min():+.6f}  {flat.max():+.6f}  "
              f"{flat.mean():+.6f}  {flat.std():.6f}")


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        prog="trace_reader.py",
        description="FQ-ViT CIFAR-10 Per-Layer Trace Inspector",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--trace-dir", default=TRACE_DIR,
        help=f"Path to the trace_data directory (default: {TRACE_DIR})"
    )
    parser.add_argument(
        "--list", action="store_true",
        help="List all traced layers"
    )
    parser.add_argument(
        "--filter-type", type=str, default=None,
        help="Filter --list by module type (e.g. QLinear, QAct)"
    )
    parser.add_argument(
        "--layer", type=str,
        help="Inspect a specific layer (use dotted name as in Python, e.g. layers.0.blocks.0.attn.qkv)"
    )
    parser.add_argument(
        "--key", type=str, default=None,
        help="Filter to a specific tensor key: weight | bias | output | input_0 | quant_scale | quant_zero_point"
    )
    parser.add_argument(
        "--search", type=str,
        help="Search for layers whose name contains this substring"
    )
    parser.add_argument(
        "--stats", action="store_true",
        help="Print global statistics (file counts, sizes, type distribution)"
    )
    parser.add_argument(
        "--compare-layers", nargs="+", metavar="LAYER",
        help="Compare a key across multiple layers side-by-side"
    )
    parser.add_argument(
        "--verbose", action="store_true",
        help="Print first/last 20 tensor values and full distribution"
    )
    parser.add_argument(
        "--reconstruct-int", action="store_true",
        help=(
            "Reconstruct integer codes from saved float tensors using "
            "q=round(x/scale+zero_point) when quant params are available"
        )
    )
    parser.add_argument(
        "--dump-full-log", type=str, default=None,
        help=(
            "Path to a log file that will contain FULL tensor values "
            "(no truncation) for inspected tensors"
        )
    )
    parser.add_argument(
        "--export-reconstructed-pt", type=str, default=None,
        help=(
            "Output directory to save reconstructed integer tensors as .pt files "
            "using inferred integer dtype"
        )
    )

    args = parser.parse_args()

    trace_dir = args.trace_dir

    # Load metadata
    try:
        metadata = load_metadata(trace_dir)
    except FileNotFoundError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)

    # Dispatch command
    reconstruct_int = args.reconstruct_int or (args.export_reconstructed_pt is not None)

    if args.list:
        cmd_list(metadata, filter_type=args.filter_type)
    elif args.layer:
        cmd_layer(
            trace_dir,
            args.layer,
            args.key,
            metadata,
            verbose=args.verbose,
            reconstruct_int=reconstruct_int,
            dump_full_log_path=args.dump_full_log,
            export_reconstructed_pt_dir=args.export_reconstructed_pt,
        )
    elif args.search:
        cmd_search(
            trace_dir,
            args.search,
            args.key,
            metadata,
            verbose=args.verbose,
            reconstruct_int=reconstruct_int,
            dump_full_log_path=args.dump_full_log,
            export_reconstructed_pt_dir=args.export_reconstructed_pt,
        )
    elif args.stats:
        cmd_stats(trace_dir, metadata)
    elif args.compare_layers:
        cmd_compare_layers(trace_dir, args.compare_layers, args.key, metadata)
    else:
        parser.print_help()
        print("\nQuick start:")
        print("  python trace_reader.py --list")
        print("  python trace_reader.py --stats")
        print("  python trace_reader.py --layer patch_embed --verbose")
        print("  python trace_reader.py --search attn --key output")


if __name__ == "__main__":
    main()
