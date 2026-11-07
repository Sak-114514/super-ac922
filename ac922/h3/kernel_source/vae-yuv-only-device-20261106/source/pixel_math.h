#pragma once

// The caller supplies add, mul, finite, widen and rounded_u8 for its target.
// Keep every FP32 boundary and horizontal-first chroma reduction identical
// to LightVAE's pixel map and rgb_float_to_bt709_yuv420p.
namespace h3_yuv {

struct Pixel {
    float y, cb, cr;
};

H3_PIXEL_INLINE float map_rgb(float raw) {
    const float rgb = mul(add(raw, 1.0f), 0.5f);
    return rgb < 0.0f ? 0.0f : (rgb > 1.0f ? 1.0f : rgb);
}

template <typename T>
H3_PIXEL_INLINE bool convert(const T* input, unsigned long long plane_stride,
                             Pixel& p) {
    float r = widen(input[0]);
    float g = widen(input[plane_stride]);
    float b = widen(input[2 * plane_stride]);
    if (!(finite(r) && finite(g) && finite(b))) return false;
    r = map_rgb(r);
    g = map_rgb(g);
    b = map_rgb(b);
    p.y = add(16.0f, mul(219.0f, add(add(mul(0.2126f, r), mul(0.7152f, g)), mul(0.0722f, b))));
    p.cb = add(128.0f, mul(224.0f, add(add(mul(-0.114572f, r), mul(-0.385428f, g)), mul(0.5f, b))));
    p.cr = add(128.0f, mul(224.0f, add(add(mul(0.5f, r), mul(-0.454153f, g)), mul(-0.045847f, b))));
    return true;
}

template <typename T>
H3_PIXEL_INLINE bool pack_block(const T* frame, unsigned long long plane_stride,
                                unsigned char* output, int width, int height,
                                int x, int y) {
    const auto pixels = static_cast<unsigned long long>(width) * height;
    const auto top = 2ULL * y * width + 2ULL * x;
    const auto bottom = top + width;
    const auto uv = static_cast<unsigned long long>(y) * (width / 2) + x;
    Pixel a, b, c, d;
    if (!(convert(frame + top, plane_stride, a) &&
          convert(frame + top + 1, plane_stride, b) &&
          convert(frame + bottom, plane_stride, c) &&
          convert(frame + bottom + 1, plane_stride, d))) return false;
    output[top] = rounded_u8(a.y);
    output[top + 1] = rounded_u8(b.y);
    output[bottom] = rounded_u8(c.y);
    output[bottom + 1] = rounded_u8(d.y);
    output[pixels + uv] = rounded_u8(mul(add(add(a.cb, b.cb), add(c.cb, d.cb)), 0.25f));
    output[pixels + pixels / 4 + uv] = rounded_u8(mul(add(add(a.cr, b.cr), add(c.cr, d.cr)), 0.25f));
    return true;
}

}  // namespace h3_yuv
