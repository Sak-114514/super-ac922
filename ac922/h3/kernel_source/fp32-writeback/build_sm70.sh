#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ "${H3_CUDA_ARCH:-}" != "sm_70" ]]; then
    echo "Set H3_CUDA_ARCH=sm_70 to build this isolated candidate." >&2
    exit 2
fi

NVCC="${NVCC:-nvcc}"
if ! command -v "$NVCC" >/dev/null 2>&1; then
    echo "nvcc is required to build the isolated candidate." >&2
    exit 2
fi

BUILD_DIR="$SCRIPT_DIR/build/sm_70"
mkdir -p "$BUILD_DIR"
"$NVCC" -std=c++17 -O3 -shared -Xcompiler -fPIC \
    --gpu-architecture=compute_70 --gpu-code=sm_70 \
    --ftz=false --fmad=false \
    "$SCRIPT_DIR/h3_fp32_writeback.cu" \
    -o "$BUILD_DIR/libh3_fp32_writeback_sm70.so"

echo "Built an isolated sm_70 shared library at $BUILD_DIR/libh3_fp32_writeback_sm70.so"
echo "This script does not load the library or run GPU code."
