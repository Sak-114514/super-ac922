#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="$SCRIPT_DIR/build/cpu"
CXX="${CXX:-c++}"

mkdir -p "$BUILD_DIR"
"$CXX" -std=c++17 -O2 -ffp-contract=off -fno-fast-math -frounding-math \
    -Wall -Wextra -Werror \
    "$SCRIPT_DIR/test_fp32_writeback_cpu.cpp" \
    -o "$BUILD_DIR/test_fp32_writeback_cpu"
"$BUILD_DIR/test_fp32_writeback_cpu"
