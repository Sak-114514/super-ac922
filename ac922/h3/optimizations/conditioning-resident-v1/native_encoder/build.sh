#!/usr/bin/env bash
# Isolated resident encoder build. Mirrors encoder-service-20261102/build.sh;
# all outputs stay under this new native_encoder tree.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC=/home/user1/ac922-h3-clipproj-d-20261025/sources/encoder-v3
FROZEN=/home/user1/ac922-h3-performance-round1-20261024/frozen
T="$ROOT"
mkdir -p "$T/bin"

/usr/bin/c++ -DH3_CLIPPROJ_PROBE_CUDA \
  -I/home/user1/ac922-h3-sdcpp-20261024/sources/stable-diffusion-case/thirdparty \
  -I/home/user1/ac922-h3-sdcpp-20261024/sources/stable-diffusion-case/ggml/include \
  -DGGML_MAX_NAME=160 -DGGML_USE_CPU -DGGML_USE_CUDA \
  -I"$SRC"/. -I"$SRC"/src -I"$SRC"/include -I"$SRC"/src/core -I"$SRC"/thirdparty \
  -I"$SRC"/ggml/src/../include -I"$T"/include \
  -O3 -DNDEBUG -std=gnu++17 \
  -o "$T/bin/h3_vision_dual_probe_server_dynamic.o" -c "$T/h3_vision_dual_probe_server_dynamic.cpp"

/usr/bin/c++ "$T/bin/h3_vision_dual_probe_server_dynamic.o" -O3 -DNDEBUG \
  "$FROZEN"/thirdparty/CMakeFiles/zip.dir/zip.c.o \
  -o "$T/bin/h3_vision_dual_probe_server_dynamic" \
  -Wl,-rpath,/usr/local/cuda-12.4/targets/ppc64le-linux/lib:/usr/local/cuda/lib: \
  /home/user1/ac922-h3-clipproj-d-20261025/build/encoder-v3/libstable-diffusion.a \
  "$FROZEN"/thirdparty/libwebp/libwebp.a \
  "$FROZEN"/thirdparty/libwebp/libwebpmux.a \
  "$FROZEN"/thirdparty/libwebm/libwebm.a \
  "$FROZEN"/ggml/src/libggml.a \
  "$FROZEN"/ggml/src/libggml-cpu.a \
  "$FROZEN"/ggml/src/ggml-cuda/libggml-cuda.a \
  "$FROZEN"/ggml/src/libggml-base.a \
  /usr/lib/gcc/powerpc64le-linux-gnu/12/libgomp.so \
  /usr/lib/powerpc64le-linux-gnu/libpthread.a /usr/lib/powerpc64le-linux-gnu/libm.so \
  /usr/local/cuda-12.4/targets/ppc64le-linux/lib/libcudart.so \
  /usr/local/cuda-12.4/targets/ppc64le-linux/lib/libcublas.so \
  /usr/local/cuda-12.4/targets/ppc64le-linux/lib/libcublasLt.so \
  /usr/local/cuda-12.4/targets/ppc64le-linux/lib/libculibos.a \
  /usr/local/cuda-12.4/targets/ppc64le-linux/lib/stubs/libcuda.so -ldl \
  /usr/lib/powerpc64le-linux-gnu/librt.a /usr/local/cuda/lib/libnccl.so \
  "$FROZEN"/thirdparty/libwebp/libwebp.a \
  "$FROZEN"/thirdparty/libwebp/libsharpyuv.a -lm

sha256sum "$T/bin/h3_vision_dual_probe_server_dynamic" \
  | tee "$T/bin/h3_vision_dual_probe_server_dynamic.sha256"
echo BUILD_OK
