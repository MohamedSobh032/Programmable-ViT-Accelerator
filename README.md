# ViA-Squared

ViA-Squared is a hardware accelerator project for a quantized Swin style vision pipeline. The RTL is split into a reusable top-level system, a memory and DMA interface layer, the control plane, and the compute blocks that implement matrix multiply, layer norm, softmax, GELU, and related datapath pieces.

The repository also includes software tooling for generating golden vectors, testbenches for simulation, and board-oriented build scripts for Vivado and Zynq targets.

## What's In The Tree

- `rtl/top` - top-level integration modules such as `system_top`, `via_top`, `processing_core`, `interface_top`, and `config_register_file`.
- `rtl/interface` - AXI-Lite control, DMA sequencing, DRAM addressing, and the buffer subsystem that stages data into the compute blocks.
- `rtl/control` - controller FSMs, phase decode logic, DMA sequencing, and the state tracking used to drive each Swin block phase.
- `rtl/matmul` - the matrix multiply unit and its epilogue pipeline.
- `rtl/sys_array` - systolic array core, controller, driver, and supporting stream/selector logic.
- `rtl/membanks` - BRAM-based memories and caches for activations, weights, biases, layer-norm parameters, requant parameters, and similar state.
- `rtl/softmax`, `rtl/gelu`, `rtl/layer_norm`, `rtl/relu` - the non-linear and normalization blocks used by the full datapath.
- `tests` - SystemVerilog testbenches for unit-level blocks and top-level integration flows.
- `sim` - ModelSim/Questa do files for the supported benches.
- `software/modeling` - software-side model and vector generation flow.
- `software/host` - host-side "CPU".
- `vivado` and `petalinux` - board build scripts and platform integration files.

## How To Run

### 1. Generate vector data

Before running the top-level testbenches, check `software/modeling/README.md` to know how to generate the vector data.

The top-level simulations expect the exported `.mem` files and related vector artifacts to be present in the vector directories referenced by the testbenches.

### 2. Run simulation with `vsim`

From the project root, use the provided do files:

```bash
vsim -c -do "do sim/top/run_tb_system_via_top.do; quit -f"
```

Or you can run with specific vector window:

```bash
vsim -c -do "do sim/top/run_tb_system_via_top.do +VEC_DIR=software_verifications/top/full_swin_vectors/s0_b0/w000; quit -f"
```
This testbench is only limited to Stage 0 & 1.

For the full simulation of the swin-T:

```bash
vsim -c -do "do sim/top/run_tb_full_swin_transformer.do; quit -f"
```

You can also start at a specific window:

```bash
vsim -c -do "do sim/top/run_tb_full_swin_transformer.do +START_STAGE=0 +START_BLOCK=1 +START_WINDOW=7; quit -f"
```

### 3. Board-oriented build scripts

- Generate the zedboard project by running `vivado/build_zedboard_system.tcl`
- Then run the synthesis & implementation normally.
