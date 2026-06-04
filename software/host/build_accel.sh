#!/bin/bash
# Build the NEON-optimized C accelerator for ViA2.
#
# Cross-compile from PC (needs arm-linux-gnueabihf-gcc):
#   cd software/host && bash build_accel.sh

set -e

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cd "$SCRIPT_DIR"

SRC="via2_accel.c"
OUT="via2_accel.so"
if [ "$(uname -m)" = "armv7l" ] || [ "$(uname -m)" = "aarch64" ]; then
    CC="${CC:-gcc}"
    echo "[build] Compiling natively with $CC..."
else
    CC="${CC:-arm-linux-gnueabihf-gcc}"
    echo "[build] Cross-compiling with $CC..."
fi
CFLAGS=(-O3 -mcpu=cortex-a9 -mfpu=neon -mfloat-abi=hard -fopenmp -shared -fPIC "-Wl,-rpath,\$ORIGIN")

echo "[build] Command: $CC ${CFLAGS[*]} -o $OUT $SRC -lm"
$CC "${CFLAGS[@]}" -o "$OUT" "$SRC" -lm

if [ "${VIA2_BUNDLE_OPENMP:-0}" = "1" ]; then
    LIBGOMP="$($CC -print-file-name=libgomp.so.1)"
    if [ "$LIBGOMP" = "libgomp.so.1" ]; then
        LIBGOMP="$($CC -print-file-name=libgomp.so)"
    fi
    if [ -f "$LIBGOMP" ]; then
        cp -L "$LIBGOMP" libgomp.so.1
        echo "[build] Bundled OpenMP runtime: libgomp.so.1"
    else
        echo "[build] ERROR: could not locate libgomp.so.1 for $CC" >&2
        exit 1
    fi
fi

ls -la "$OUT"
[ -f libgomp.so.1 ] && ls -la libgomp.so.1
echo "[build] Done: $OUT"
