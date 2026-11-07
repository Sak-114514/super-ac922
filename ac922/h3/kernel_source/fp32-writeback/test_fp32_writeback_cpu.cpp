#include "h3_fp32_writeback_math.h"

#include <array>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <vector>

#pragma STDC FENV_ACCESS ON

namespace {

uint32_t bits(float value) {
    uint32_t result = 0;
    std::memcpy(&result, &value, sizeof(result));
    return result;
}

float independent_reference(float base, float update, float gate, float scale) {
    volatile float restored = update * scale;
    volatile float gated = restored * gate;
    volatile float result = base + gated;
    return result;
}

void require(bool condition, const char* message, uint64_t& checks) {
    if (!condition) {
        std::cerr << "FAIL " << message << '\n';
        std::exit(1);
    }
    ++checks;
}

void run_span(
    const std::vector<float>& base,
    const std::vector<float>& update,
    const std::vector<float>& gate,
    int64_t width,
    float scale,
    std::vector<float>& output,
    uint64_t& checks) {
    const int64_t rows = static_cast<int64_t>(base.size()) / width;
    require(base.size() == update.size(), "base/update size", checks);
    require(base.size() == output.size(), "base/output size", checks);
    require(gate.size() == static_cast<size_t>(width), "gate width", checks);
    for (int64_t index = 0; index < rows * width; ++index) {
        const float base_value = base[static_cast<size_t>(index)];
        const float update_value = update[static_cast<size_t>(index)];
        const float gate_value = gate[static_cast<size_t>(index % width)];
        output[static_cast<size_t>(index)] = h3_fp32_gated_residual(
            base_value, update_value, gate_value, scale);
        const float expected = independent_reference(
            base_value, update_value, gate_value, scale);
        require(bits(output[static_cast<size_t>(index)]) == bits(expected),
                "separate FP32 rounding", checks);
    }
}

}  // namespace

int main() {
    uint64_t checks = 0;
    require(std::fesetround(FE_TONEAREST) == 0,
            "round to nearest-even environment", checks);

    const float smallest = std::numeric_limits<float>::denorm_min();
    const float largest_subnormal = std::nextafter(
        std::numeric_limits<float>::min(), 0.0f);
    const float largest = std::numeric_limits<float>::max();
    const std::array<float, 9> values = {
        0.0f, -0.0f, smallest, -smallest, largest_subnormal,
        -largest_subnormal, 1.0f, -1.0f, largest};

    for (float scale : {1.0f, 128.0f}) {
        for (float base : values) {
            for (float update : values) {
                for (float gate : values) {
                    const float got = h3_fp32_gated_residual(
                        base, update, gate, scale);
                    const float expected = independent_reference(
                        base, update, gate, scale);
                    require(bits(got) == bits(expected),
                            "signed-zero/subnormal/extrema", checks);
                }
            }
        }
    }

    // A minimal FMA witness. The original graph rounds the product first.
    const float base = -1.0f;
    const float update = 1.0f + std::ldexp(1.0f, -23);
    const float gate = 1.0f - std::ldexp(1.0f, -23);
    const float separate = h3_fp32_gated_residual(base, update, gate, 1.0f);
    const float fused = std::fma(update, gate, base);
    require(bits(separate) == bits(0.0f), "non-fused witness reference", checks);
    require(bits(fused) == bits(-std::ldexp(1.0f, -46)),
            "FMA differs from the original operation order", checks);

    // Three contiguous modality spans, including one that ends at a chunk edge.
    const std::array<int64_t, 3> span_rows = {3, 5, 2};
    const std::array<float, 3> gates = {0.25f, -0.5f, 1.0f};
    constexpr int64_t width = 7;
    int64_t global_row = 0;
    for (size_t span = 0; span < span_rows.size(); ++span) {
        const size_t count = static_cast<size_t>(span_rows[span] * width);
        std::vector<float> span_base(count);
        std::vector<float> span_update(count);
        std::vector<float> span_gate(static_cast<size_t>(width), gates[span]);
        std::vector<float> span_output(count);
        for (size_t index = 0; index < count; ++index) {
            const int64_t global_index = global_row * width +
                                         static_cast<int64_t>(index);
            span_base[index] = static_cast<float>(global_index % 13 - 6) / 8.0f;
            span_update[index] = static_cast<float>(global_index % 17 - 8) / 16.0f;
        }
        run_span(span_base, span_update, span_gate, width,
                 span == 1 ? 128.0f : 1.0f, span_output, checks);
        global_row += span_rows[span];

        // Exact in-place base alias. Each element is read before its write.
        std::vector<float> in_place = span_base;
        std::vector<float> expected(count);
        for (size_t index = 0; index < count; ++index) {
            expected[index] = independent_reference(
                span_base[index], span_update[index], span_gate[index % width],
                span == 1 ? 128.0f : 1.0f);
            in_place[index] = h3_fp32_gated_residual(
                in_place[index], span_update[index], span_gate[index % width],
                span == 1 ? 128.0f : 1.0f);
        }
        for (size_t index = 0; index < count; ++index) {
            require(bits(in_place[index]) == bits(expected[index]),
                    "in-place destination aliases base", checks);
        }
    }

    std::mt19937 generator(0x48334650u);
    std::uniform_real_distribution<float> distribution(-1.0f, 1.0f);
    for (int index = 0; index < 100000; ++index) {
        const float a = distribution(generator);
        const float b = distribution(generator);
        const float c = distribution(generator);
        const float scale = (index & 1) ? 1.0f : 128.0f;
        const float got = h3_fp32_gated_residual(a, b, c, scale);
        const float expected = independent_reference(a, b, c, scale);
        require(bits(got) == bits(expected), "random finite operands", checks);
    }

    std::cout << "CPU_FP32_WRITEBACK_PASS checks=" << checks << '\n';
    return 0;
}
