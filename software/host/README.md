# ViA2 Zedboard Host Application

This directory contains the production Linux host application used to run ViA2
Swin-Tiny CIFAR-10 inference on the Zedboard.

The final app path is:

```text
image -> PatchEmbed on CPU/C accelerator -> FPGA Swin windows -> CPU/C
PatchMerging boundaries -> classifier head -> HTTP/CLI result
```

The verified production runtime configuration is:

```text
--backend local --patch-precision exact --boundary-precision fast
VIA2_ACCEL_THREADS=2
```

The CIFAR-10 profile explicitly points at both the full trace and the optional
slim trace:

```text
trace      = sw_simulation_final/quant_trace.json
slim_trace = sw_simulation_final/quant_trace_slim.json
```

When `slim_trace` exists, runtime quantization lookups use it. If it is missing
or not configured, the app falls back to `trace`.

`software/host` intentionally contains two categories of files:

1. Production runtime files used by inference or by the web backend.
2. Production support files used to rebuild, slim, pack, or verify runtime
   artifacts.

Old bare-metal/Vitis experiments, payload `.h` generators, and header-based
payload checks are not part of this folder anymore. They live under:

```text
software/previous_iterations/
```

## Quick Start On Zedboard

Run the warmed backend manually:

```bash
cd /run/media/mmcblk0p1/via2_app
sh software/host/run_zedboard_backend.sh
```

Run it in the background:

```bash
cd /run/media/mmcblk0p1/via2_app
nohup sh software/host/run_zedboard_backend.sh > via2_backend.log 2>&1 &
```

Install boot autostart:

```bash
cd /run/media/mmcblk0p1/via2_app
sh software/host/install_zedboard_autostart.sh
```

Open the frontend from another machine on the same network:

```text
http://<zedboard-ip>:8080/
```

## Build The C Accelerator

Cross-compile from a machine with the ARM hard-float toolchain:

```bash
cd software/host
bash build_accel.sh
```

The build command is:

```bash
arm-linux-gnueabihf-gcc -O3 -mcpu=cortex-a9 -mfpu=neon -mfloat-abi=hard -fopenmp -shared -fPIC -Wl,-rpath,'$ORIGIN' -o via2_accel.so via2_accel.c -lm
```

If the board does not provide OpenMP runtime support, bundle `libgomp.so.1`
next to `via2_accel.so`:

```bash
VIA2_BUNDLE_OPENMP=1 bash build_accel.sh
```

## Runtime Flow

1. `via2_backend.py` starts a small HTTP server and serves `web/`.
2. The frontend posts an image to `/api/classify/jobs`.
3. The backend queues the job and a worker thread calls
   `via2_app.classify_image`.
4. `via2_preprocess.py` loads/resizes/normalizes the image and runs PatchEmbed.
5. `via2_orchestrator.py` walks through the Swin stages and blocks.
6. `via2_local_backend.py` maps AXI-Lite and DDR through `/dev/mem`, preloads
   block payloads, starts the FPGA, and reads outputs.
7. `via2_accel.so` handles hot CPU-side work such as PatchEmbed, PatchMerging,
   FMIB preparation, output scatter, and the all-windows local block fast path.
8. `via2_boundary.py` provides the NumPy boundary fallback when the C accelerator
   is unavailable.
9. `via2_classify.py` runs the final classifier head and returns top-k results.

## Runtime Files

These files are directly used by the final application path.

### `via2_backend.py`

HTTP backend and static frontend server. This is the main service people connect
to in a browser.

Important classes:

- `JobState`: stores one submitted job, including id, request, status, queue
  progress, result, and error.
- `BackendDefaults`: stores backend defaults such as profile, checkpoint,
  vector root, precision modes, upload directory, and static frontend directory.
- `Via2BackendServer`: `ThreadingHTTPServer` subclass that owns the job queue,
  worker thread, warmup state, and defaults.
- `Via2Handler`: request handler for health, profiles, job submission, job
  polling, and static files.

Important functions:

- `parse_bool`: converts form/JSON values like `1`, `true`, `yes`, `0`, `false`
  into booleans while preserving a default.
- `parse_int`: converts optional request fields to integers.
- `parse_optional_path`: converts optional request path fields into `Path`
  values.
- `safe_filename`: removes unsafe upload filename characters.
- `parse_content_type`: splits a `Content-Type` header into media type and
  parameters.
- `parse_content_disposition`: parses multipart part metadata.
- `parse_multipart`: accepts uploaded image data and writes it to the upload
  directory.
- `profile_to_json`: exposes a model profile to the browser.
- `request_from_defaults`: combines server defaults and request fields into a
  `ClassifyRequest`.
- `warmup_backend`: runs one startup inference so later requests use warm
  weights, mapped memory, and preloaded payloads.
- `Via2BackendServer._worker_loop`: continuously processes queued jobs.
- `Via2Handler.do_GET`: handles `/api/health`, `/api/profiles`,
  `/api/jobs/<id>`, and frontend static files.
- `Via2Handler.do_POST`: accepts classification jobs.
- `Via2Handler.read_body`: enforces upload size limit and reads request bytes.
- `Via2Handler.read_classify_request`: parses JSON, form, or multipart classify
  requests.
- `Via2Handler.send_json`: sends JSON responses.
- `Via2Handler.try_send_static`: serves `index.html`, `app.js`, and `styles.css`.
- `Via2Handler.log_message`: suppresses access logs when quiet mode is enabled.
- `main`: parses backend CLI arguments and starts the server.

### `via2_app.py`

Shared application entry point used by both CLI and HTTP backend.

Important class:

- `ClassifyRequest`: all inputs needed for one classification, including image,
  profile, backend, vector paths, checkpoint paths, precision modes, top-k, and
  quiet/progress settings.

Important functions:

- `_make_backend`: constructs the requested backend. Production uses `local`;
  `golden` is a PC smoke-test backend.
- `_profile_paths`: resolves profile-dependent vector/checkpoint/trace/label
  paths.
- `_get_state`: lazily loads and caches checkpoint state.
- `_make_backend_key`: creates a cache key for warmed local backend reuse.
- `_mark_backend_preloaded`: records whether a cached backend has already
  preloaded block payloads.
- `_get_backend`: returns a cached backend instance when possible.
- `classify_image`: full inference pass. It preprocesses the image, runs the
  model, classifies the final activation, and records timings.
- `print_app_result`: prints top-k and timing output for CLI use.
- `_repeat_summary`: summarizes repeated warm runs.
- `_add_classify_args`: defines CLI options for `classify`.
- `main`: implements `profiles` and `classify` commands.

### `via2_orchestrator.py`

Model-stage orchestrator. It knows how to traverse Swin stages, split a global
activation into windows, run blocks, run boundaries, and verify outputs.

Important classes:

- `BlockContext`: metadata for one Swin block, including block directory,
  stage, shape, shift size, reference location, and token byte count.
- `WindowJob`: one FPGA window request containing block metadata, window index,
  config words, and FMIB bytes.
- `BlockRuntimePlan`: cached block plan containing window indices and config
  words.
- `AcceleratorBackend`: interface implemented by real and golden backends.
- `GoldenVectorBackend`: PC-only backend that returns expected golden window
  outputs and can validate FMIB input.
- `BoundaryRunner`: runs PatchMerging transitions between stages.

Important functions:

- `clean_line`, `read_mem_bytes`, `read_activation_file`, `read_mem_words`: parse
  generated vector files.
- `signed_bytes_to_array`, `array_to_u8_bytes`: convert between byte buffers and
  signed/unsigned NumPy views.
- `compare_or_raise`: reports byte mismatches and raises on verification failure.
- `block_index`, `sorted_stage_blocks`, `sorted_window_dirs`: locate and sort
  generated vector directories.
- `default_reference_root`: maps packed vectors back to full reference vectors.
- `load_block_context`: creates `BlockContext` from manifests.
- `stage_ids`: discovers available stages.
- `rolled_token_index`: maps shifted-window coordinates back to global token
  indices.
- `partition_token_indices`: builds per-window global token index lists.
- `pack_raw_fmib`: packs a raw golden FMIB into accelerator DDR order.
- `_load_config_words`: reads `config_words.bin` or falls back to `.mem`.
- `_runtime_plan`: caches all window indices/config words for a block.
- `run_block`: runs all windows in one block. It uses `run_block_fast` when the C
  accelerator and local backend support the full-block fast path.
- `BoundaryRunner._load_trace`: loads slim/full trace quantization data.
- `BoundaryRunner._load_state`: loads checkpoint state.
- `BoundaryRunner._boundary_params`: extracts scale/zero-point and PatchMerging
  parameters.
- `BoundaryRunner._run_torch`: despite the old name, runs the NumPy/C boundary
  path and optional golden verification.
- `BoundaryRunner.run`: dispatches boundary behavior.
- `run_model`: runs the whole staged model.
- `ddr_fit_report`: prints DDR allocation information.
- `main`: debug/development CLI for orchestration.

### `via2_local_backend.py`

Real Zedboard backend. It maps AXI-Lite and DDR via `/dev/mem`, preloads block
weights/payloads, runs FPGA windows, and tracks hardware timings.

Important class:

- `LocalLinuxBackend`: production backend for local Linux on the Zedboard.

Important methods:

- `__init__`: opens `/dev/mem`, maps the accelerator register window and DDR
  payload region.
- `_write_uio`: writes one AXI-Lite register.
- `_read_uio`: reads one AXI-Lite register.
- `_ensure_timing`: initializes timing counters.
- `reset_timing`: clears timing counters before a model run.
- `_program_block_config`: writes block-level register/configuration state.
- `preload_all_blocks`: loads packed block payloads into DDR once per process.
- `get_cached_config`: returns cached config words for a block/window.
- `load_block`: selects the current block and loads residual/config metadata.
- `run_block_fast`: calls the C full-block fast path when available.
- `run_window`: fallback per-window path. Writes FMIB, programs window config,
  starts FPGA, waits for completion, and reads output.
- `print_timing_summary`: prints DDR write, AXI config, FPGA compute, DDR read,
  and total hardware time.

### `via2_accel_wrapper.py`

Python `ctypes` wrapper for the compiled C accelerator.

Important functions:

- `is_available`: true when `via2_accel.so` loaded successfully.
- `disable`: disables use of the C accelerator for fallback testing.
- `load_error`: returns the load failure reason.
- `_ptr`: obtains a raw pointer to a contiguous NumPy buffer.
- `preprocess_image`: calls C image decode/resize/normalize.
- `boundary_transition`: calls exact or fast C PatchMerging boundary.
- `patch_embed`: calls C PatchEmbed.
- `prepare_fmib`: calls C FMIB packer for one window.
- `scatter_output`: calls C output scatter helper.
- `_buffer_ptr`: gets a pointer from an mmap buffer.
- `run_fpga`: calls C polling function to wait for FPGA completion.
- `has_local_block_runner`: true when the C full-block fast path is exported.
- `run_local_block`: calls the C full-block path that prepares FMIB, starts the
  FPGA, reads output, and scatters results for all windows in a block.

### `via2_accel.c`

C source for CPU-side acceleration. This is built into `via2_accel.so`.

Important internal helpers:

- `bankers_roundf`: implements round-to-even behavior.
- `monotonic_us`: timestamp helper for profiling.
- `hsum_f32x4`: NEON horizontal sum.
- `matmul_at_wt`: optimized matrix multiply for boundary reductions.
- `profile_boundary`: checks whether boundary profiling is enabled.
- `layer_norm`: LayerNorm over one matrix.

Exported functions:

- `via2_boundary_transition`: exact boundary path.
- `via2_boundary_transition_fast`: faster float32 boundary path used in
  production.
- `via2_patch_embed`: PatchEmbed projection, norm, and quantization.
- `via2_prepare_fmib`: packs one window into FMIB DDR order.
- `via2_scatter_output`: scatters one window output back into global activation.
- `via2_run_local_block`: production hot path for running all windows of one
  block with minimal Python overhead.
- `via2_run_fpga`: polls AXI status until FPGA is done or timeout occurs.

### `via2_accel.so`

Compiled ARM shared library built from `via2_accel.c`. This is what Python loads
through `ctypes` on the Zedboard.

### `libgomp.so.1`

OpenMP runtime library. Keep this next to `via2_accel.so` when the board image
does not provide `libgomp.so.1` system-wide.

### `via2_preprocess.py`

Image preprocessing and PatchEmbed.

Important functions:

- `clean_line`, `read_mem_bytes`, `write_mem_bytes`: helpers for vector files.
- `load_checkpoint_state`: loads `.npz` checkpoint arrays.
- `resize_shorter_edge`: resizes input image while preserving aspect ratio.
- `center_crop`: crops to model input size.
- `image_to_tensor`: decodes image, resizes, crops, normalizes, and creates
  tensor layout.
- `trace_input_tensor`: loads saved trace input image for reproducibility.
- `stage0_quant_params`: extracts PatchEmbed output quantization parameters.
- `_patch_params`: extracts PatchEmbed weights/norm parameters.
- `patch_embed_activation`: runs PatchEmbed through C accelerator or NumPy
  fallback.
- `compare_bytes`: reports byte mismatches.
- `main`: standalone PatchEmbed debug/verification CLI.

### `via2_boundary.py`

Boundary transition implementation used between Swin stages.

Important functions:

- `load_state_dict`: opens the pre-converted `.npz` checkpoint.
- `transition_output`: performs dequantization, spatial reshape, 2x2
  PatchMerging gather, LayerNorm, linear reduction, and requantization.

### `via2_classify.py`

Final classifier head.

Important functions:

- `clean_line`, `read_mem_bytes`: parse vector files.
- `read_activation`: loads a final activation from `.mem`.
- `load_labels`: loads class labels.
- `load_checkpoint_state`: loads `.npz` checkpoint arrays.
- `final_block_manifest`: finds final activation shape/quantization metadata.
- `_classifier_params`: extracts final norm and head weights/bias.
- `classify_activation`: dequantizes final activation, applies final norm,
  global average pooling, linear classifier, softmax, and top-k selection.
- `print_result`: prints classification result.
- `main`: standalone classifier CLI.

### `via2_profiles.py`

Model profile registry.

Important class:

- `ModelProfile`: stores name, display name, vector root, checkpoint, trace,
  optional slim trace, labels, image size, and tensor shapes.

Important functions:

- `ModelProfile.num_classes`: returns number of labels.
- `get_profile`: returns a profile by name.
- `profile_names`: returns supported profile names.

## Binary Payload Files

These tools pack generated `.mem` vectors into compact runtime `.bin` payloads.
They do not generate C headers.

### `via2_payload_pack.py`

Packs one vector window/block payload into structured binary blobs.

Important classes:

- `BufferBlob`: one named binary blob with group, data, and optional DDR slot.
- `PackedPayload`: complete payload object with metadata, config words,
  residual arrays, and blobs.

Important functions:

- `_read_u8`, `_read_u32`, `_read_words_le`: file readers.
- `words_to_le_bytes`: converts config words to little-endian bytes.
- `current_shape`: returns current configured model shape.
- `infer_ids`: extracts stage/block/window ids from paths.
- `read_residual_arrays`: loads residual configuration arrays.
- `residual_slots`: formats residual values for config metadata.
- `cfg_word`: safe indexed config access.
- `window_config_from_words`: decodes important config words.
- `_with_optional_new_block`: optionally overrides `new_block`.
- `pack_payload`: builds all blobs for one vector window.
- `write_payload`: writes blobs and manifest to disk.
- `_parse_new_block`: CLI parser helper.
- `main`: CLI entry point.

### `via2_payload_helper.py`

Shared binary layout helper used by `via2_payload_pack.py` and
`prepack_vectors.py`.

Important functions:

- `configure_from_manifest`: initializes dimensions from a manifest.
- `read_mem_bytes`, `read_mem_u8`, `read_mem_u32`, `read_mem_words`,
  `read_mem_words_le`: parse `.mem` formats.
- `find_layout`: determines window directory, shared block directory, and full
  Swin payload mode.
- `configure`: reads manifests/config words and updates dimensions.
- `ln_param_bytes`: returns packed LayerNorm chunk width.
- `m_tiles`: returns padded FMIB tile count.
- `pack_fmib`: packs raw FMIB into accelerator DDR order.
- `pack_weight`: packs weights into SA tile order.
- `pack_bias`, `pack_bias8`, `pack_bias32`: pad/pack biases.
- `pack_rpb32`: packs relative-position bias.
- `pack_ln`: packs LayerNorm chunks.
- `requant_phase_channels`: returns channel count for each requant phase.
- `pack_requant`: packs multiplier, shift, zero-point, and dyadic flags.

### `prepack_vectors.py`

Batch packs all generated full-Swin vectors.

Important functions:

- `pack_block`: writes shared block blobs and residual metadata.
- `pack_window_configs`: writes per-window `config_words.bin`.
- `main`: processes every block under the vector root.

### `build_packed.py`

Creates the minimal packed deployment tree. It copies manifests, shared packed
blobs, residual metadata, and `config_words.bin` files into
`software_verifications/top/full_swin_packed`.

Important function:

- `main`: rebuilds the packed output directory.

## Build And Slimming Tools

### `build_accel.sh`

Builds `via2_accel.so` for ARM Cortex-A9 with NEON and OpenMP. It supports:

- `CC=...` to override compiler.
- `VIA2_BUNDLE_OPENMP=1` to copy `libgomp.so.1`.
- optional `cross` argument for explicit cross-build mode.

### `convert_weights.py`

Converts PyTorch checkpoint/trace artifacts into NumPy-friendly files.

Important functions:

- `_extract_state_dict`: unwraps checkpoint containers.
- `_tensor_to_numpy`: converts tensors to NumPy arrays.
- `_walk_trace`: recursively extracts scalar trace values.
- `main`: CLI conversion flow.

### `convert_trace_to_json.py`

Converts `quant_trace.pkl` to JSON.

Important function:

- `to_primitive`: recursively converts tensors, arrays, scalars, dicts, and
  lists into JSON-safe values.

### `filter_trace_to_json.py`

Creates a smaller JSON trace by dropping large tensors except the input image.

Important function:

- `filter_tensors`: recursively keeps scalars and selected values.

### `build_slim_checkpoint.py`

Creates `swin_cifar10_slim.npz` containing only arrays needed by final host
inference: PatchEmbed, PatchMerging boundary weights, final norm, and classifier
head.

This script is top-level code rather than function-oriented.

### `build_slim_trace.py`

Creates `quant_trace_slim.json`.

Important function:

- `main`: loads full trace, extracts needed scale/zero-point fields, and writes
  slim trace.

## Verification Tools

### `verify_pipeline.py`

Main correctness verifier.

Important functions:

- `compare_bytes`: reports byte mismatches.
- `verify_patch_embed`: checks PatchEmbed against golden stage-0 input.
- `verify_boundaries`: checks all boundary transitions against golden global
  inputs.
- `verify_fpga_windows`: runs FPGA blocks using golden inputs and compares each
  block output.
- `verify_end_to_end`: runs PatchEmbed, FPGA blocks, boundaries, and classifier
  while checking intermediate outputs.

On a PC, FPGA and end-to-end hardware steps are skipped because `/dev/mem` is
not available. On the board, all steps should pass.

### `check_accel.py`

Focused C accelerator checker.

Important functions:

- `compare`: compares byte buffers.
- `check_patch_embed`: compares C PatchEmbed against golden output.
- `check_boundary`: compares C boundary transition against golden boundary
  output.

### `check_stage_dataflow.py`

Verifies window indexing and stage scatter/gather dataflow.

Important functions:

- `clean_line`, `read_mem_bytes`, `read_mem_indices`: parse files.
- `load_manifest`: reads block manifest.
- `block_index`, `sorted_stage_blocks`, `sorted_window_dirs`: locate generated
  blocks/windows.
- `rolled_token_index`, `partition_token_indices`: reproduce shifted-window
  token mapping.
- `window_from_global`: gathers one window from global activation.
- `fmib_col_image`: converts a window into FMIB column layout.
- `compare_bytes`, `compare_indices`: report mismatches.
- `check_window_inputs`: verifies FMIB/window input generation.
- `scatter_window_outputs`: reconstructs global output from expected windows.
- `check_block`: validates one block.
- `check_stage`: validates one full stage.
- `main`: CLI entry point.

### `check_trace.py`

Compares `quant_trace.pkl`, `quant_trace.json`, `quant_trace_slim.json`, and
block manifest quantization parameters. This script is top-level code.

### `check_weights.py`

Compares selected `.pth` weights against the slim `.npz` checkpoint. This script
is top-level code.

## Frontend

### `web/index.html`

HTML shell for the browser classifier. It contains:

- backend status header
- profile and top-k controls
- upload/path image source selector
- image preview
- run-state/progress area
- prediction summary
- top-k ranking area
- timing area
- message log

### `web/app.js`

Frontend behavior.

Important functions:

- `logMessage`: writes status text to the message log.
- `setRunState`: updates idle/running/ok/error UI state.
- `setPreviewFromFile`: shows selected upload preview.
- `selectedSourceMode`: returns upload or path mode.
- `updateSourceMode`: toggles upload/path controls.
- `percent`: formats probabilities.
- `seconds`: formats timings.
- `renderTopk`: renders the top-k ranking bars.
- `renderTimings`: renders preprocess/orchestrate/classify/total timings.
- `renderResult`: renders prediction, top-k, timings, and warnings.
- `loadStatus`: calls `/api/health`.
- `loadProfiles`: calls `/api/profiles`.
- `buildRequestBody`: builds JSON or multipart request payload.
- `submitRun`: posts a new classify job.
- `pollJob`: polls queued/running/completed job status.

### `web/styles.css`

Responsive CSS for the browser UI. It defines layout, panels, form controls,
segmented source selector, image preview, run-state dot, top-k bars, timing
grid, and mobile layout.

## Third-Party And Binary Files

### `stb_image.h`

Third-party single-header image decoder used by `via2_accel.c`. It is not ViA2
application logic.

### `libgomp.so.1`

Bundled OpenMP runtime for the board.

### `via2_accel.so`

Compiled accelerator library.

## What Is Not In Host Anymore

The final application does not use payload `.h` files. Therefore payload-header
generators and header-based checks are archived under:

```text
software/previous_iterations/
```

This keeps `software/host` focused on the Linux inference application and the
tools that directly build, pack, slim, or verify that application.
