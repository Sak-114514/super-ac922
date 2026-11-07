#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <cstdint>
#include <tuple>

extern "C" __global__ void h3_pack_yuv420p_raw_f16(
    const unsigned short*, int, int, int, unsigned char*, unsigned int*);
extern "C" __global__ void h3_pack_yuv420p_raw_f32(
    const float*, int, int, int, unsigned char*, unsigned int*);

std::tuple<at::Tensor, at::Tensor> pack_yuv420p(at::Tensor const& raw) {
    TORCH_CHECK(raw.is_cuda() && raw.is_contiguous() && !raw.requires_grad() &&
                (raw.scalar_type() == at::kHalf || raw.scalar_type() == at::kFloat),
                "expected contiguous CUDA FP16/FP32 decoder output");
    TORCH_CHECK(raw.dim() == 5 && raw.size(0) == 1 && raw.size(1) == 3,
                "expected [1,3,T,H,W] decoder output");
    const int64_t frames = raw.size(2), height = raw.size(3), width = raw.size(4);
    TORCH_CHECK(frames > 0 && frames <= 243 && height > 0 && height <= 4096 &&
                width > 0 && width <= 4096 && height % 2 == 0 && width % 2 == 0 &&
                height * width <= (1 << 20), "unsupported H3 export shape");
    const c10::cuda::CUDAGuard guard(raw.device());
    const auto* device = at::cuda::getCurrentDeviceProperties();
    TORCH_CHECK(device->major == 7 && device->minor == 0, "this probe requires SM70");
    auto packed = at::empty({frames, height * width * 3 / 2}, raw.options().dtype(at::kByte));
    auto invalid = at::zeros({}, raw.options().dtype(at::kInt));
    auto* bad = reinterpret_cast<unsigned int*>(invalid.data_ptr<int32_t>());
    auto* output = packed.data_ptr<uint8_t>();
    const dim3 grid((width + 63) / 64, (height + 15) / 16, frames);
    const dim3 block(32, 8, 1);
    auto stream = at::cuda::getCurrentCUDAStream();
    if (raw.scalar_type() == at::kHalf) {
        const auto* input = reinterpret_cast<const unsigned short*>(raw.data_ptr<at::Half>());
        h3_pack_yuv420p_raw_f16<<<grid, block, 0, stream>>>(input, width, height, frames, output, bad);
    } else {
        h3_pack_yuv420p_raw_f32<<<grid, block, 0, stream>>>(raw.data_ptr<float>(), width, height, frames,
                                                           output, bad);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {packed, invalid};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("pack_yuv420p", &pack_yuv420p, "H3 device YUV packing with a finite-value flag");
}
