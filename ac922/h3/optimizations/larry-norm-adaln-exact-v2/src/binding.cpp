#include <cstdint>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

void launch_rmsnorm_adaln_one_span(const float* input, const float* weight,
                                   const float* scale, const float* shift,
                                   float* output, int span_rows,
                                   int dispatch_rows, float epsilon,
                                   cudaStream_t stream);

torch::Tensor rmsnorm_adaln_one_span(torch::Tensor x,
                                     torch::Tensor weight,
                                     torch::Tensor scale,
                                     torch::Tensor shift,
                                     int64_t dispatch_rows,
                                     double epsilon) {
  TORCH_CHECK(x.is_cuda(), "x must be CUDA");
  TORCH_CHECK(x.scalar_type() == at::kFloat && x.dim() == 2,
              "x must be F32 [span_rows,5376]");
  TORCH_CHECK(x.is_contiguous(), "x must be contiguous");
  TORCH_CHECK(x.size(1) == 5376 && x.size(0) > 0,
              "x must have shape [span_rows,5376]");
  TORCH_CHECK(dispatch_rows > 0 && dispatch_rows <= INT32_MAX,
              "dispatch_rows must be a positive int32 row count");
  TORCH_CHECK(x.size(0) <= dispatch_rows,
              "span rows cannot exceed original dispatch row count");
  TORCH_CHECK(weight.is_cuda() && scale.is_cuda() && shift.is_cuda(),
              "weight, scale and shift must be CUDA tensors");
  TORCH_CHECK(weight.scalar_type() == at::kFloat && weight.dim() == 1 &&
                  weight.numel() == 5376 && weight.is_contiguous(),
              "weight must be contiguous F32 [5376]");
  TORCH_CHECK(scale.scalar_type() == at::kFloat && scale.dim() == 1 &&
                  scale.numel() == 5376 && scale.is_contiguous(),
              "scale must be contiguous F32 [5376]");
  TORCH_CHECK(shift.scalar_type() == at::kFloat && shift.dim() == 1 &&
                  shift.numel() == 5376 && shift.is_contiguous(),
              "shift must be contiguous F32 [5376]");
  TORCH_CHECK(x.device() == weight.device() && x.device() == scale.device() &&
                  x.device() == shift.device(),
              "all tensors must be on the same CUDA device");
  TORCH_CHECK(x.data_ptr() != nullptr &&
                  reinterpret_cast<std::uintptr_t>(x.data_ptr()) % 16 == 0,
              "x must be 16-byte aligned for the exact float4 path");
  TORCH_CHECK(reinterpret_cast<std::uintptr_t>(weight.data_ptr()) % 16 == 0 &&
                  reinterpret_cast<std::uintptr_t>(scale.data_ptr()) % 16 == 0 &&
                  reinterpret_cast<std::uintptr_t>(shift.data_ptr()) % 16 == 0,
              "weight, scale and shift must be 16-byte aligned");

  c10::cuda::CUDAGuard device_guard(x.device());
  auto output = torch::empty_like(x);
  const auto stream = at::cuda::getCurrentCUDAStream(x.get_device());
  launch_rmsnorm_adaln_one_span(
      x.data_ptr<float>(), weight.data_ptr<float>(), scale.data_ptr<float>(),
      shift.data_ptr<float>(), output.data_ptr<float>(),
      static_cast<int>(x.size(0)), static_cast<int>(dispatch_rows),
      static_cast<float>(epsilon), stream);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("rmsnorm_adaln_one_span", &rmsnorm_adaln_one_span,
        "F32 RMSNorm + one fixed AdaLN span (SM70 candidate)");
}
