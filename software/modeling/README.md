# Execution Instructions

Note: This file contains only minimal execution instructions. For full documentation
— including configuration options, calibration details, and model internals — see
`./quantized_swin/README.md`.

## 1. Install dependencies

```bash
pip install torch torchvision tqdm numpy
```

## 2. Run the full pipeline

```bash
cd modeling
python -m quantized_swin.run_pipeline
# Golden Vectors Generation
python ../../software_verifications/top/gen_full_swin_vectors.py
```

This will:

- Download CIFAR-10 (~170 MB) to `./data/` on first run.
- Download Swin-Tiny pretrained weights (~112 MB) to `./swin_tiny_pretrained.pth` on first run.
- Fine-tune for `FINETUNE_EPOCHS` epochs **only** if `swin_cifar10_best.pth` does not exist.
- Run two-pass calibration, freeze all blocks, evaluate FP32 and INT8 accuracy.
- Export the hardware-validation trace to `quant_trace.pkl`.

## 3. Inspecting traces with `hw_trace_tool.py`

The `hw_trace_tool.py` utility generates
hardware-oriented reports and hex dumps from a trace file produced by the
pipeline. It requires a `quant_trace.pkl` file (created by running the pipeline)
— the tool will not work without that file.

Quick examples:

- Full trace summary (writes `quant_trace.log` by default):
```bash
python hw_trace_tool.py --mode summary
```

- Dump a single module to hex and summary files (interactive if `--module` omitted):
```bash
python hw_trace_tool.py --mode module --module layers.0.blocks.0.attn.qkv
```

- Use a custom trace file and output directory:
```bash
python hw_trace_tool.py --mode module --trace path/to/quant_trace.pkl --outdir hw_dump/
```

Notes:

- The default `--trace` is `quant_trace.pkl` and `--outdir` is the current directory.
- Outputs include a human-readable summary log and per-module hex dumps for
	weights, inputs, and outputs.
- The tool requires Python and `torch` but is CPU-only; GPU is optional.