#!/bin/bash
set -e

# Generate the SD card file structure for the Zedboard.
# Run from the root:
#   sh petalinux/generate_sd_card.sh

echo "=========================================="
echo "1. Making sd_card directory"
echo "=========================================="
rm -rf -- sd_card
mkdir sd_card
echo "Created sd_card directory"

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
    echo "Copied file: $file"
done

echo "=========================================="
echo "3. Copying via2_app files into sd_card"
echo "=========================================="

mkdir -p sd_card/via2_app/application

for file in accel.c accel_wrapper.py app.py backend.py boundary.py classify.py constants.py labels.py local_backend.py mem.py orchestrator.py payload_helper.py payload_pack.py preprocess.py profiles.py; do
    if [ ! -f "software/host/via2_$file" ]; then
        echo "Error: $file not found. Please build the via2_app project first."
        exit 1
    fi
    cp "software/host/via2_$file" "sd_card/via2_app/application/via2_$file"
    echo "Copied file:  via2_$file"
done

cp software/host/web sd_card/via2_app/application/web -r
echo "Copied web directory"

cp software/host/stb_image.h sd_card/via2_app/application/stb_image.h
echo "Copied stb_image.h"

cp software/host/build_accel.sh sd_card/via2_app/application/build_accel.sh
cp software/host/run_zedboard_backend.sh sd_card/via2_app/application/run_zedboard_backend.sh
echo "Copied build and run scripts"

echo "=========================================="
echo "4. Copying test images into sd_card"
echo "=========================================="
mkdir -p sd_card/via2_app/test_images

shopt -s nullglob
test_images=(software/host/test_images/*.png software/host/test_images/*.jpg)

if [ ${#test_images[@]} -eq 0 ]; then
    echo "Warning: No test images found in software/host/test_images. Skipping."
else
    for img in "${test_images[@]}"; do
        echo "Copied test image: $(basename "$img")"
        cp "$img" "sd_card/via2_app/test_images/$(basename "$img")"
    done
fi

echo "=========================================="
echo "5. Copying packed .bin files into sd_card"
echo "=========================================="
packed_dirs=(software_verifications/top/*_packed)

if [ ${#packed_dirs[@]} -eq 0 ]; then
    echo "Warning: No packed .bin files found in software_verifications/top."
    echo "Please run the required scripts to generate the files."
    exit 1
fi

mkdir -p sd_card/via2_app/storage/
cp -r "${packed_dirs[@]}" sd_card/via2_app/storage/
echo "Copied packed .bin directories: ${packed_dirs[*]}"

echo "==========================================="
echo "6. Copying .npz files and .json trace files into sd_card"
echo "==========================================="

slim_npz=(software/modeling/*slim*.npz)
if [ ${#slim_npz[@]} -gt 0 ]; then
    cp "${slim_npz[@]}" sd_card/via2_app/storage/
else
    npz_files=(software/modeling/*.npz)
    if [ ${#npz_files[@]} -gt 0 ]; then
        cp "${npz_files[@]}" sd_card/via2_app/storage/
    fi
fi

slim_json=(software/modeling/*slim*.json)
if [ ${#slim_json[@]} -gt 0 ]; then
    cp "${slim_json[@]}" sd_card/via2_app/storage/
else
    json_files=(software/modeling/*.json)
    if [ ${#json_files[@]} -gt 0 ]; then
        cp "${json_files[@]}" sd_card/via2_app/storage/
    fi
fi

echo "Copied .npz and .json files from software/modeling"

echo "=========================================="
echo "SD card generation complete."
echo "The 'sd_card' directory is ready to be copied to your SD card for the Zedboard."
echo "==========================================="