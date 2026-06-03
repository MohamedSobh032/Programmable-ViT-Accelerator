#!/bin/bash
set -e

# Generate the SD card file structure for the Zedboard.
# Run from the via-squared root:
#   sh petalinux/generate_sd_card.sh

echo "=========================================="
echo "1. Making sd_card directory"
echo "=========================================="
rm -rf -- sd_card
mkdir sd_card

echo "=========================================="
echo "2. Copying BOOT.BIN, boot.scr and image.ub from PetaLinux build"
echo "=========================================="
for file in BOOT.BIN boot.scr image.ub; do
    src=~/via2_zedboard/images/linux/$file
    if [ ! -f "$src" ]; then
        echo "Error: $src not found. Please build the PetaLinux project first."
        exit 1
    fi
    cp "$src" "sd_card/$file"
done

echo "=========================================="
echo "3. Copying via2_app files into sd_card"
echo "=========================================="

mkdir -p sd_card/application

for file in accel.c accel_wrapper.py app.py backend.py boundary.py classify.py constants.py labels.py local_backend.py mem.py orchestrator.py payload_helper.py payload_pack.py preprocess.py profiles.py; do
    if [ ! -f "software/host/via2_$file" ]; then
        echo "Error: $file not found. Please build the via2_app project first."
        exit 1
    fi
    cp "software/host/via2_$file" "sd_card/application/via2_$file"
done

cp software/host/web sd_card/application/web -r
cp software/host/stb_image.h sd_card/application/stb_image.h
cp software/host/build_accel.sh sd_card/application/build_accel.sh
cp software/host/run_zedboard_backend.sh sd_card/application/run_zedboard_backend.sh

echo "=========================================="
echo "4. Copying test images into sd_card"
echo "=========================================="
mkdir -p sd_card/application/test_images
for img in software/host/test_images/*.png software/host/test_images/*.jpg; do
    if [ ! -f "$img" ]; then
        echo "Warning: No test images found in software/host/test_images. Skipping."
        break
    fi
    cp "$img" "sd_card/application/test_images/$(basename $img)"
done

echo "=========================================="
echo "5. Copying packed .bin files into sd_card"
echo "=========================================="
shopt -s nullglob
packed_dirs=(software_verifications/top/*_packed)

if [ ${#packed_dirs[@]} -eq 0 ]; then
    echo "Warning: No packed .bin files found in software_verifications/top."
    echo "Please run the required scripts to generate the files."
    exit 1
fi

cp -r "${packed_dirs[@]}" sd_card/storage/

echo "==========================================="
echo "6. Copying .npz files and .json trace files into sd_card"
echo "==========================================="
mkdir -p sd_card/storage/
cp software/modeling/*.npz sd_card/storage/
cp software/modeling/*.json sd_card/storage/

echo "SD card generation complete. The 'sd_card' directory is ready to be copied to your SD card for the Zedboard."