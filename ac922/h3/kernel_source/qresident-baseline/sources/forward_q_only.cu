// Compile-only instantiation of the complete H3FMHA M128/K128 operator with
// a persistent shared-Q MM0. Never launched by the build script.
#include <cutlass/arch/arch.h>
#include <cutlass/gemm/device/default_gemm_configuration.h>
#include <cutlass/gemm/kernel/default_gemm.h>
#include <cutlass/numeric_types.h>

#include "default_fmha.h"

namespace {
using Half = cutlass::half_t;
using Kernel = typename cutlass::gemm::kernel::H3FMHA<
    Half, cutlass::arch::Sm70, true, 128, 128, 128>::FMHAKernel;
static_assert(sizeof(typename Kernel::SharedStorage) == 84992,
              "persistent Q must be outside the FA1 MM0/PV union");
static_assert(sizeof(typename Kernel::MM0::Mma::SharedStorage) == 16384,
              "shared-A MM0 keeps only the two-stage global-K B buffer");
}  // namespace

extern "C" __global__ void h3_fa1_q_resident_full_operator_sm70_probe(
    typename Kernel::DirectParams params) {
  extern __shared__ __align__(16) unsigned char storage[];
  Kernel kernel;
  kernel(params,
         *reinterpret_cast<typename Kernel::SharedStorage*>(storage));
}
