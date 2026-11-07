// Research-only SM70 leaf kernel. It transforms the scratch FP16 FA output
// from K/V-scaled attention into the exact FP16 activation currently handed
// to Q4 out_proj: round_fp16(float(raw) * 128.0f).
//
// No CUDA headers/runtime are needed for PTX-only Clang compilation.
#if defined(__clang__)
#define DEV __attribute__((device, always_inline)) inline
#define GLOBAL __attribute__((global))
#else
#define DEV __device__ __forceinline__
#define GLOBAL __global__
#endif

DEV unsigned h3_tid_x() {
    unsigned x;
    asm("mov.u32 %0, %%tid.x;" : "=r"(x));
    return x;
}

DEV unsigned h3_ctaid_x() {
    unsigned x;
    asm("mov.u32 %0, %%ctaid.x;" : "=r"(x));
    return x;
}

DEV unsigned h3_ntid_x() {
    unsigned x;
    asm("mov.u32 %0, %%ntid.x;" : "=r"(x));
    return x;
}

GLOBAL void h3_scale_fp16_inplace_128(unsigned short* values,
                                      unsigned long long count) {
    const unsigned long long index =
        static_cast<unsigned long long>(h3_ctaid_x()) * h3_ntid_x() + h3_tid_x();
    if (index < count) {
        const unsigned short raw = values[index];
        float widened;
        asm volatile("cvt.f32.f16 %0, %1;"
                     : "=f"(widened) : "h"(raw));
        float scaled;
        // 0f43000000 is exactly 128.0f. Explicit RN FP32 multiply keeps the
        // same operation order as raw_fp16.float().mul_(128.0) in the caller.
        asm volatile("mul.rn.f32 %0, %1, 0f43000000;"
                     : "=f"(scaled) : "f"(widened));
        unsigned short rounded;
        asm volatile("cvt.rn.f16.f32 %0, %1;"
                     : "=h"(rounded) : "f"(scaled));
        values[index] = rounded;
    }
}
