# Host Verification Scripts

Checks for validating the host runtime, generated vectors, packed payloads, and
C accelerator behavior.

These scripts are kept separate from the production entrypoints so the host root
stays focused on files used by inference and serving.

## Files

- `check_accel.py`: compares C accelerator operations against Python/NumPy
  references.
- `check_stage_dataflow.py`: verifies window partitioning, FMIB packing,
  scatter, and next-block dataflow against generated vectors.
- `check_trace.py`: compares trace scalar values between pickle, JSON, slim
  trace, and block manifests.
- `check_weights.py`: legacy weight comparison helper; keep only if the
  matching checkpoint/npz pair is still maintained.

