/*=============================================================================
  torch-resample.h - host image resampling with torch.nn.functional.interpolate's
  conventions (align_corners = False), for preprocessing that has to land on the
  same pixels as a PyTorch pipeline.

  Every function takes and returns planar float images [C, H, W] (row-major,
  channel after channel).

  resizeNearest   mode="nearest": src = min(floor(dst * (in / out)), in - 1) with
                  the scale and the product in float, as PyTorch's CPU kernel
                  (dst >> 1 when out == 2 in, the identity when out == in); also
                  torchvision's Resize(interpolation=NEAREST) on a tensor.
  resizeBilinear  mode="bilinear", antialias=False: src = max(s (dst + 0.5) - 0.5, 0),
                  s = in / out in float, the upper neighbour clamped.
  resizeAntialias mode="bilinear" / "bicubic", antialias=True (torchvision's
                  Resize on a float tensor is the bilinear one): separable, the
                  rows (W) first, then the columns (H); a pass is skipped when its
                  size is unchanged. Per output index i: center = s (i + 0.5),
                  support = (taps / 2) max(s, 1), weights filter((j - center + 0.5)
                  / max(s, 1)) over j in [int(center - support + 0.5),
                  int(center + support + 0.5)), normalized to sum 1. Filters: the
                  triangle, and the cubic with a = -0.5 (not -0.75).
  resizeBicubic   mode="bicubic", antialias=False, with explicit scale factors
                  (scale_factor=, not size=): src = (dst + 0.5) / factor - 0.5,
                  the 4 taps clamped to the image, a = -0.75. DINOv2's
                  interpolate_pos_encoding calls it this way.

  resizeAntialias follows the float kernel's arithmetic operation by operation
  (bit-equal on the pipelines checked); the others form weights and sums in double
  and store float: within a float rounding or two, never a different pixel.
=============================================================================*/

#ifndef VAI_UTILS_TORCH_RESAMPLE_H
#define VAI_UTILS_TORCH_RESAMPLE_H

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace vai::resample {

// PyTorch's nearest source index (float scale, float product).
inline int64_t nearestIndex(int64_t dst, int64_t in, int64_t out)
{
    if (out == in)
        return dst;
    if (out == 2 * in)
        return dst >> 1;
    const float scale = float(in) / float(out);
    return std::min(int64_t(std::floor(float(dst) * scale)), in - 1);
}

inline std::vector<float> resizeNearest(const std::vector<float>& img, uint32_t C, uint32_t Hi, uint32_t Wi, uint32_t Ho, uint32_t Wo)
{
    if (img.size() != size_t(C) * Hi * Wi)
        throw std::invalid_argument("resizeNearest: size mismatch");
    std::vector<int64_t> ys(Ho), xs(Wo);
    for (uint32_t y = 0; y < Ho; ++y)
        ys[y] = nearestIndex(y, Hi, Ho);
    for (uint32_t x = 0; x < Wo; ++x)
        xs[x] = nearestIndex(x, Wi, Wo);
    std::vector<float> out(size_t(C) * Ho * Wo);
    for (uint32_t c = 0; c < C; ++c)
        for (uint32_t y = 0; y < Ho; ++y)
        {
            const float* src = img.data() + (size_t(c) * Hi + ys[y]) * Wi;
            float* dst = out.data() + (size_t(c) * Ho + y) * Wo;
            for (uint32_t x = 0; x < Wo; ++x)
                dst[x] = src[xs[x]];
        }
    return out;
}

// One axis of a non-antialiased bilinear resize: the two taps and their weights.
struct LinearTaps
{
    std::vector<int64_t> i0, i1;
    std::vector<float> w0, w1;
};

inline LinearTaps linearTaps(int64_t in, int64_t out)
{
    LinearTaps t;
    const float scale = float(in) / float(out);
    for (int64_t d = 0; d < out; ++d)
    {
        float src = scale * (float(d) + 0.5f) - 0.5f;
        src = std::max(src, 0.0f);
        const int64_t i = int64_t(src);
        const int64_t step = i < in - 1 ? 1 : 0;
        const float l1 = src - float(i);
        t.i0.push_back(i);
        t.i1.push_back(i + step);
        t.w0.push_back(1.0f - l1);
        t.w1.push_back(l1);
    }
    return t;
}

inline std::vector<float> resizeBilinear(const std::vector<float>& img, uint32_t C, uint32_t Hi, uint32_t Wi, uint32_t Ho, uint32_t Wo)
{
    if (img.size() != size_t(C) * Hi * Wi)
        throw std::invalid_argument("resizeBilinear: size mismatch");
    const LinearTaps ty = linearTaps(Hi, Ho), tx = linearTaps(Wi, Wo);
    std::vector<float> out(size_t(C) * Ho * Wo);
    for (uint32_t c = 0; c < C; ++c)
        for (uint32_t y = 0; y < Ho; ++y)
        {
            const float* r0 = img.data() + (size_t(c) * Hi + ty.i0[y]) * Wi;
            const float* r1 = img.data() + (size_t(c) * Hi + ty.i1[y]) * Wi;
            float* dst = out.data() + (size_t(c) * Ho + y) * Wo;
            for (uint32_t x = 0; x < Wo; ++x)
                dst[x] = ty.w0[y] * (tx.w0[x] * r0[tx.i0[x]] + tx.w1[x] * r0[tx.i1[x]]) +
                         ty.w1[y] * (tx.w0[x] * r1[tx.i0[x]] + tx.w1[x] * r1[tx.i1[x]]);
        }
    return out;
}

enum class Filter
{
    Bilinear,
    Bicubic,
};

// One axis of an antialiased resize: per output index, a first source index and its weights.
// PyTorch's CPU kernel (UpSampleKernel.cpp, _compute_weights_aa and the separable loops) for a
// float tensor works in float: the scale, center and support are floats, the filter argument
// is formed in double and narrowed, the weights are normalized in float, and each output is a
// float sum over its taps in order, the width pass first. The same operations, in the same
// types, here (a double version differs from it by up to 4e-5 on a 640 -> 518 image).
struct AaTaps
{
    std::vector<int64_t> start;
    std::vector<std::vector<float>> w;
};

inline AaTaps aaTaps(int64_t in, int64_t out, Filter f)
{
    const int interpSize = f == Filter::Bilinear ? 2 : 4;
    auto filter = [f](float x) -> float {   // aa_filter / bicubic aa_filter, a = -0.5
        if (x < 0.0f)
            x = -x;
        if (f == Filter::Bilinear)
            return x < 1.0f ? float(1.0 - x) : 0.0f;
        const double a = -0.5;
        if (x < 1.0f)
            return float(((a + 2.0) * x - (a + 3.0)) * x * x + 1);
        if (x < 2.0f)
            return float((((x - 5) * x + 8) * x - 4) * a);
        return 0.0f;
    };
    const float scale = float(in) / float(out);   // area_pixel_compute_scale<float>
    const float support = scale >= 1.0f ? float((interpSize * 0.5) * scale) : float(interpSize * 0.5);
    const float invscale = scale >= 1.0f ? float(1.0 / scale) : 1.0f;
    AaTaps t;
    for (int64_t i = 0; i < out; ++i)
    {
        const float center = float(scale * (double(i) + 0.5));
        const int64_t lo = std::max(int64_t(double(center - support) + 0.5), int64_t(0));
        const int64_t n = std::min(int64_t(double(center + support) + 0.5), in) - lo;
        std::vector<float> w(size_t(std::max<int64_t>(n, 0)));
        float total = 0.0f;
        for (int64_t j = 0; j < n; ++j)
        {
            w[j] = filter(float((double(float(j + lo) - center) + 0.5) * invscale));
            total += w[j];
        }
        if (total != 0.0f)
            for (float& v : w)
                v /= total;
        t.start.push_back(lo);
        t.w.push_back(std::move(w));
    }
    return t;
}

// sum_j src[j] * w[j] in float, left to right, the first product rounded and each later one
// fused into the running sum (fma): the arm64 build of PyTorch that made the goldens compiles
// its loop that way (bit-equal on all four SAM 3D cases; separately rounded products differ by
// 1 - 2 ulp). Explicit std::fma, so the result does not depend on this compiler's contraction.
inline float aaDot(const float* src, ptrdiff_t stride, const std::vector<float>& w)
{
    float t = src[0] * w[0];
    for (size_t j = 1; j < w.size(); ++j)
        t = std::fma(src[ptrdiff_t(j) * stride], w[j], t);
    return t;
}

inline std::vector<float> resizeAntialias(const std::vector<float>& img, uint32_t C, uint32_t Hi, uint32_t Wi, uint32_t Ho, uint32_t Wo,
                                          Filter f)
{
    if (img.size() != size_t(C) * Hi * Wi)
        throw std::invalid_argument("resizeAntialias: size mismatch");
    std::vector<float> rows = img;   // [C, Hi, Wo] after the horizontal pass
    if (Wo != Wi)
    {
        const AaTaps t = aaTaps(Wi, Wo, f);
        rows.assign(size_t(C) * Hi * Wo, 0.0f);
        for (size_t r = 0; r < size_t(C) * Hi; ++r)
            for (uint32_t x = 0; x < Wo; ++x)
                rows[r * Wo + x] = t.w[x].empty() ? 0.0f : aaDot(img.data() + r * Wi + t.start[x], 1, t.w[x]);
    }
    if (Ho == Hi)
        return rows;
    const AaTaps t = aaTaps(Hi, Ho, f);
    std::vector<float> out(size_t(C) * Ho * Wo, 0.0f);
    for (uint32_t c = 0; c < C; ++c)
        for (uint32_t y = 0; y < Ho; ++y)
            for (uint32_t x = 0; x < Wo; ++x)
                out[(size_t(c) * Ho + y) * Wo + x] =
                    t.w[y].empty() ? 0.0f : aaDot(rows.data() + (size_t(c) * Hi + size_t(t.start[y])) * Wo + x, ptrdiff_t(Wo), t.w[y]);
    return out;
}

// One axis of a non-antialiased bicubic resize with a given scale factor.
struct CubicTaps
{
    std::vector<int64_t> idx;   // 4 per output, clamped
    std::vector<double> w;      // 4 per output
};

inline CubicTaps cubicTaps(int64_t in, int64_t out, double scaleFactor)
{
    const double A = -0.75;
    auto c1 = [A](double x) { return ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0; };
    auto c2 = [A](double x) { return ((A * x - 5.0 * A) * x + 8.0 * A) * x - 4.0 * A; };
    const double scale = 1.0 / scaleFactor;
    CubicTaps t;
    for (int64_t d = 0; d < out; ++d)
    {
        const double real = scale * (double(d) + 0.5) - 0.5;
        const int64_t i = std::min(int64_t(std::floor(real)), in - 1);
        const double l = std::min(std::max(real - double(i), 0.0), 1.0);
        const double w[4] = { c2(l + 1.0), c1(l), c1(1.0 - l), c2(2.0 - l) };
        for (int k = 0; k < 4; ++k)
        {
            t.idx.push_back(std::clamp<int64_t>(i - 1 + k, 0, in - 1));
            t.w.push_back(w[k]);
        }
    }
    return t;
}

inline std::vector<float> resizeBicubic(const std::vector<float>& img, uint32_t C, uint32_t Hi, uint32_t Wi, uint32_t Ho, uint32_t Wo,
                                        double scaleH, double scaleW)
{
    if (img.size() != size_t(C) * Hi * Wi)
        throw std::invalid_argument("resizeBicubic: size mismatch");
    const CubicTaps ty = cubicTaps(Hi, Ho, scaleH), tx = cubicTaps(Wi, Wo, scaleW);
    std::vector<float> out(size_t(C) * Ho * Wo);
    for (uint32_t c = 0; c < C; ++c)
        for (uint32_t y = 0; y < Ho; ++y)
            for (uint32_t x = 0; x < Wo; ++x)
            {
                double s = 0;
                for (int a = 0; a < 4; ++a)
                {
                    const float* row = img.data() + (size_t(c) * Hi + ty.idx[4 * y + a]) * Wi;
                    double r = 0;
                    for (int b = 0; b < 4; ++b)
                        r += double(row[tx.idx[4 * x + b]]) * tx.w[4 * x + b];
                    s += r * ty.w[4 * y + a];
                }
                out[(size_t(c) * Ho + y) * Wo + x] = float(s);
            }
    return out;
}

}   // namespace vai::resample

#endif   // VAI_UTILS_TORCH_RESAMPLE_H
