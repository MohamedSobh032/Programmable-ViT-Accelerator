# Host Build Scripts

One-time PC-side scripts for producing runtime artifacts used by the Zedboard
host app.

These are not part of the hot inference path. Run them when weights, traces, or
vector payloads change.

## Files

- `convert_weights.py`: converts a PyTorch checkpoint, and optionally a pickle
  quant trace, into a NumPy `.npz`.
- `build_slim_checkpoint.py`: keeps only the arrays needed by the runtime app.
- `filter_trace_to_json.py`: converts `quant_trace.pkl` to JSON while dropping
  large tensor payloads.
- `build_slim_trace.py`: creates the tiny runtime trace used for PatchEmbed and
  boundary quantization scalars.
- `prepack_vectors.py`: converts generated `.mem` vectors into binary blobs and
  per-window `config_words.bin`.
- `build_packed.py`: copies only deployment-needed packed files into
  `full_swin_packed`.
- `generate_vectors.sh`: Generates everything required for the `generate_sd_card.sh` file weights-wise.

