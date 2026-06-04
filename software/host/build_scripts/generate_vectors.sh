#!/bin/bash

# Generate all required vectors for the Zedboard.
# Run from the root:
#   sh ./software/host/build_scripts/generate_vectors.sh

set -e

echo "=========================================="
echo "Make sure you have generated the following files:"
echo "1. software/modeling/quant_trace.pkl"
echo "2. software/modeling/swin_tiny_pretrained.pth"
echo "3. software/modeling/swin_cifar10_best.pth"
echo "If not, generate them first."
echo ""
echo "Make sure you have the following Python packages installed:"
echo "1. torch"
echo "2. numpy"
echo "=========================================="

echo "=========================================="
echo "1. Building C accelerator with NEON optimizations"
echo "=========================================="
cd software/host
bash ./build_accel.sh
cd ../..

echo "=========================================="
echo "2. Generating Swin-T vectors"
echo "=========================================="
cd software/modeling
python3 ../../software_verifications/top/gen_full_swin_vectors.py
cd ../..

echo "=========================================="
echo "3. Generating Swin-T packed vectors"
echo "=========================================="
python3 software/host/build_scripts/prepack_vectors.py
python3 software/host/build_scripts/build_packed.py

echo "=========================================="
echo "4. Generating slim checkpoint and trace for faster loading on Zedboard"
echo "=========================================="
python3 software/host/build_scripts/convert_weights.py
python3 software/host/build_scripts/build_slim_checkpoint.py

python3 software/host/build_scripts/filter_trace_to_json.py
python3 software/host/build_scripts/build_slim_trace.py


echo "=========================================="
echo "All vectors generated successfully!"
echo "Next steps:"
echo "1. Build the PetaLinux image with build_petalinux.sh"
echo "2. Generate the SD card contents with generate_sd_card.sh"
echo "3. Flash the SD card to the Zedboard and boot"
echo "=========================================="