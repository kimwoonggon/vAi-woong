/*=============================================================================
  Written by   (contributor)
  Verification MoGe v1 ViT-L against the original model (moge 1.0.0 at a8c37341, FP32
               on the CPU, use_fp16=False, as SAM 3D Objects' reference harness ran
               it): moge-reference.py's dumps of a case (ref/ref_moge), in forward
               order, so the first stage that goes red names the part that is wrong.

               Tier   what it guards                               FP32      FP16
               HOST   host resizes, position table, uv (double     1e-6      1e-6
                      weights against PyTorch's float kernels: a
                      few float roundings)
               NET    rel L2 of a GPU stage, teacher forced on     limits below
                      the host's (checked) input
               SOLVE  focal and shift (relative): MINPACK's LM     1e-4      limits below
                      path replayed, so FP32 sits at the points'
                      own error; ftol 1e-3 is loose, the same
                      path is what makes it land on the float
               MASK   pixels whose mask > 0.5 flips                1e-4      1e-3
                      (fraction of the image)

               Bit-identical to PyTorch is not reachable: the GPU sums in another
               order (tiled GEMMs, Winograd 3x3 convs, flash attention). FP32 limits
               are rel L2 1e-4 per stage, as stage 1's (whose CPU rerun of the
               official pipeline already differs by max |d| 4e-5). FP16 (weights cast
               at load, FP16 activations) limits are set a priori from FP16's
               resolution (2^-11 per rounding, compounding over 24 blocks): rel L2
               2e-2 per network stage, as stage 1. Exceptions, measured on the shoe
               case (development; dog is the held-out image) are noted at their limit.
=============================================================================*/

#ifndef EXPERIMENTAL_MOGE_VERIFY_H
#define EXPERIMENTAL_MOGE_VERIFY_H

#include "vai/engine/tensor.h"
#include "vai/engine/weights.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>


namespace model::experimental::moge {

struct Limit
{
    double fp32, fp16;
};
struct Limits
{
    Limit host = { 1e-6, 1e-6 };        // image resizes, pos_embed, uv (host, identical in both modes)
    Limit dino = { 1e-4, 2e-2 };        // DINOv2 blocks and the normed taps
    Limit head = { 1e-4, 2e-2 };        // projections, upsample blocks, the resize, the raw head
    Limit out = { 1e-4, 2e-2 };         // forward(): points and mask logits at the input size
    Limit solve = { 1e-4, 2e-2 };       // focal and shift, relative
    Limit points = { 1e-4, 2e-2 };      // infer()'s points where both are finite
    Limit maskFlip = { 1e-4, 1e-3 };    // fraction of pixels whose mask differs (FP16 measured <= 1.2e-4;
                                        // a sigmoid before the threshold flips 5.3e-3 on human_object)
};
inline constexpr Limits kLimits{};

struct Stats
{
    double relL2 = 0, maxDiff = 0, cosine = 1;
    bool finite = true;
    size_t compared = 0, patternDiff = 0;   // non-finite entries: compared only where both are finite
};

// Non-finite entries are compared by pattern: where exactly one side is finite counts
// in patternDiff and is left out of the norms.
inline Stats compare(const std::vector<float>& a, const std::vector<float>& b, bool allowNonFinite = false)
{
    if (a.size() != b.size())
        throw std::runtime_error("compare: sizes differ (" + std::to_string(a.size()) + " vs " + std::to_string(b.size()) + ")");
    Stats s;
    double num = 0, den = 0, ab = 0, aa = 0;
    for (size_t i = 0; i < a.size(); ++i)
    {
        const bool fa = std::isfinite(a[i]), fb = std::isfinite(b[i]);
        if (!fa || !fb)
        {
            if (!allowNonFinite)
                s.finite = false;
            else if (fa != fb)
                ++s.patternDiff;
            else if (std::isnan(a[i]) != std::isnan(b[i]) || (std::isinf(a[i]) && a[i] != b[i]))
                ++s.patternDiff;
            continue;
        }
        ++s.compared;
        const double d = double(a[i]) - double(b[i]);
        num += d * d;
        den += double(b[i]) * b[i];
        ab += double(a[i]) * b[i];
        aa += double(a[i]) * a[i];
        s.maxDiff = std::max(s.maxDiff, std::abs(d));
    }
    s.relL2 = std::sqrt(num / std::max(den, 1e-30));
    s.cosine = ab / std::max(std::sqrt(aa * den), 1e-30);
    return s;
}

class Verifier
{
    std::string dir_;
    bool fp16_;
    bool passed_ = true;

public:
    Verifier(const std::string& dir, bool fp16)
    : dir_(dir)
    , fp16_(fp16)
    {
    }

    bool fp16() const { return fp16_; }
    bool passed() const { return passed_; }
    const std::string& dir() const { return dir_; }
    double lim(const Limit& l) const { return fp16_ ? l.fp16 : l.fp32; }

    std::vector<float> load(const std::string& file, const std::string& key) const
    {
        vai::SafetensorsParser p((dir_ + "/" + file).c_str());
        const vai::Tensor tensor(p[key], vai::Dtype::Fp32);
        const float* values = static_cast<const float*>(tensor.hostData());
        return { values, values + tensor.numElements() };
    }
    bool has(const std::string& file, const std::string& key) const
    {
        if (!std::filesystem::exists(dir_ + "/" + file))
            return false;
        vai::SafetensorsParser p((dir_ + "/" + file).c_str());
        const auto names = p.getTensorNames();
        return std::find(names.begin(), names.end(), key) != names.end();
    }

    void verdict(bool ok, const char* name)
    {
        passed_ &= ok;
        printf("  [%-4s] %-46s ", ok ? "ok" : "FAIL", name);
    }

    // rel L2 within the limit; with allowNonFinite the non-finite pattern must match exactly.
    bool check(const char* name, const std::vector<float>& actual, const std::vector<float>& expected, double limit,
               bool allowNonFinite = false)
    {
        const Stats s = compare(actual, expected, allowNonFinite);
        const bool ok = s.finite && s.patternDiff == 0 && s.relL2 <= limit;
        verdict(ok, name);
        printf("rel L2 %.3e (limit %.0e)  max |d| %.3e  cos %.7f", s.relL2, limit, s.maxDiff, s.cosine);
        if (allowNonFinite)
            printf("  non-finite pattern %s", s.patternDiff ? (std::to_string(s.patternDiff) + " differ").c_str() : "equal");
        printf("%s\n", s.finite ? "" : "  NON-FINITE");
        return ok;
    }
    bool check(const char* name, const std::vector<float>& actual, const std::vector<float>& expected, const Limit& limit)
    {
        return check(name, actual, expected, lim(limit));
    }

    bool checkScalar(const char* name, double actual, double expected, double relLimit)
    {
        const double rel = std::abs(actual - expected) / std::max(std::abs(expected), 1e-30);
        const bool ok = std::isfinite(actual) && rel <= relLimit;
        verdict(ok, name);
        printf("%.9g vs %.9g  rel %.3e (limit %.0e)\n", actual, expected, rel, relLimit);
        return ok;
    }

    bool checkMax(const char* name, const std::vector<float>& actual, const std::vector<float>& expected, double limit)
    {
        const Stats s = compare(actual, expected, true);
        const bool ok = s.patternDiff == 0 && s.maxDiff <= limit;
        verdict(ok, name);
        printf("max |d| %.3e (limit %.0e)  rel L2 %.3e%s\n", s.maxDiff, limit, s.relL2,
               s.patternDiff ? ("  non-finite pattern: " + std::to_string(s.patternDiff) + " differ").c_str() : "");
        return ok;
    }

    // Binary masks: the fraction of entries that differ.
    bool checkMask(const char* name, const std::vector<uint8_t>& actual, const std::vector<float>& expected, double fracLimit)
    {
        if (actual.size() != expected.size())
            throw std::runtime_error("checkMask: sizes differ");
        size_t diff = 0, on = 0;
        for (size_t i = 0; i < actual.size(); ++i)
        {
            diff += (actual[i] != 0) != (expected[i] > 0.5f);
            on += expected[i] > 0.5f;
        }
        const double frac = double(diff) / double(actual.size());
        const bool ok = frac <= fracLimit;
        verdict(ok, name);
        printf("%zu of %zu pixels differ (%.2e, limit %.0e); reference %zu on\n", diff, actual.size(), frac, fracLimit, on);
        return ok;
    }
};

}   // namespace model::experimental::moge

#endif   // EXPERIMENTAL_MOGE_VERIFY_H
