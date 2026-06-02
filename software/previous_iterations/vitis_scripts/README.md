# Vitis Platform/App Scripts

Use the root batch file to regenerate the standalone Zedboard Vitis platform and
bare-metal app from the latest exported Vivado XSA:

```powershell
.\rebuild_vitis_platform_app.bat
```

Default XSA:

```text
vivado/via_zedboard_system/zedboard_via_bd_wrapper.xsa
```

You can pass a different XSA:

```powershell
.\rebuild_vitis_platform_app.bat D:\path\to\zedboard_via_bd_wrapper.xsa
```

The script recreates:

- `accel_platform`
- `accel_app`

and builds:

```text
accel_app/build/accel_app.elf
```

The generated app compiles:

```text
software/baremetal/via2_main.c
```

with:

```text
software/baremetal
```

as the include directory, so the current `via2_payload.h` is what gets baked
into the ELF.

## Stage-0 Block-0 Runner

To build the 64-window stage-0/block-0 hardware sanity app:

```powershell
.\rebuild_vitis_block0_app.bat
```

That first generates:

```text
software/baremetal/via2_block_payload.h
```

from:

```text
software_verifications/top/full_swin_vectors/s0_b0
```

then rebuilds `accel_app` with:

```text
software/baremetal/via2_block_main.c
```

## Stage-0 Runner

To build the whole stage-0 hardware sanity app (`s0_b0` and `s0_b1`, 64
windows each):

```powershell
.\rebuild_vitis_stage0_app.bat
```

That first generates:

```text
software/baremetal/via2_stage_payload.h
```

then rebuilds `accel_app` with:

```text
software/baremetal/via2_stage_main.c
```

## Stage-0 Live Runner

To build the stage-0 live dataflow app:

```powershell
.\rebuild_vitis_stage0_live_app.bat
```

This uses the same generated stage payload, but rebuilds `accel_app` with:

```text
software/baremetal/via2_stage_live_main.c
```

Unlike the replay runner, block 1 is fed from block 0's real FPGA output. The
app scatters each block-0 window result into a global activation tensor, packs
that live tensor into block-1 shifted windows, then compares the final stage-0
global output against `expected_global.mem`.

## Stage-0 to Stage-1 Live Runner

To build the next boundary proof:

```powershell
.\rebuild_vitis_stage01_live_app.bat
```

This generates separate prefixed payload headers for stage 0 and stage 1, plus a
small PatchMerging payload from the checkpoint. The app runs stage 0 live on the
FPGA, applies CPU PatchMerging/dequantize/quantize into stage 1's input tensor,
then runs stage 1 live on the FPGA and checks both stage global outputs.
