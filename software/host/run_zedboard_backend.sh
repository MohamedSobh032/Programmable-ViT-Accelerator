#!/bin/sh
# Start the warmed ViA2 local backend on the Zedboard.
#
# Run from anywhere inside the deployed via2_app tree:
#   sh software/host/run_zedboard_backend.sh
#
# Useful overrides:
#   VIA2_HOST=127.0.0.1 VIA2_PORT=8080 VIA2_WARMUP_IMAGE=./test_images/00000_cat.png sh ...

set -eu

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
APP_ROOT=$(CDPATH= cd -- "$SCRIPT_DIR/.." && pwd)

VIA2_HOST=${VIA2_HOST:-0.0.0.0}
VIA2_PORT=${VIA2_PORT:-8080}
VIA2_ACCEL_THREADS=${VIA2_ACCEL_THREADS:-2}
VIA2_BOUNDARY_PRECISION=${VIA2_BOUNDARY_PRECISION:-fast}
VIA2_WARMUP_IMAGE=${VIA2_WARMUP_IMAGE:-./test_images/00000_cat.png}

export VIA2_ACCEL_THREADS
export VIA2_BOUNDARY_PRECISION

cd "$APP_ROOT"

# Check if C accelerator is compiled
# If compiled: skip
# If not compiled: compile
if [ ! -f "application/via2_accel.so" ]; then
    echo "C accelerator not found. Compiling via2_accel.so..."
    if [ -f "application/build_accel.sh" ]; then
        bash application/build_accel.sh
    else
        echo "Error: application/build_accel.sh not found. Please compile the C accelerator manually."
        exit 1
    fi
else
    echo "C accelerator found: application/via2_accel.so"
fi

exec python3 -B application/via2_backend.py \
  --host "$VIA2_HOST" \
  --port "$VIA2_PORT" \
  --backend local \
  --boundary-precision "$VIA2_BOUNDARY_PRECISION" \
  --patch-precision exact \
  --progress-every 0 \
  --quiet \
  --warmup-image "$VIA2_WARMUP_IMAGE" \
  "$@"
