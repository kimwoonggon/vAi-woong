/*=============================================================================
  Written by   (contributor)
  Verification The geometry stage against the official SAM 3D Objects pipeline
               (FP32 on the CPU, injected noise): its stage dumps of a case
               (02_ss_input .. 08_pose) and sam3d-reference.py's finer ones from the
               same official modules (ref/ref_cond, ref_flow, ref_decoder). In
               forward order, so the first stage that goes red names the part that
               is wrong.

               Tier   what it guards                               FP32      FP16
               EXACT  voxel coordinates from the golden latent     equal     IoU
               HOST   pose decoder on the golden latent            1e-5      1e-5
               NET    rel L2 of a GPU stage's output, teacher      limits below
                      forced on the golden input
               TRAJ   the free-running 25-step flow from the       limits below
                      noise (vAi's own condition), per step

               Bit-identical to PyTorch is not reachable: the GPU sums in another
               order (tiled GEMMs, flash attention's online softmax). The official
               pipeline's own CPU FP32 rerun differs from its 03_ss_cond golden by
               max |d| 4e-5 (thread scheduling), so FP32 limits sit at rel L2 1e-5 ..
               1e-4. FP16 (weights cast at load, FP16 activations) limits are set a
               priori from FP16's resolution (2^-11 = 4.9e-4 per rounding, compounding
               over 24 blocks): rel L2 2e-2 per network, the trajectory judged by its
               decoded voxels (IoU) and pose. Exception, from the first FP16 run (shoe):
               DINOv2-L's error grows about linearly over its 24 blocks (rel L2 3e-3
               after block 0, 1.0e-2 after 11, 1.8e-2 after 23, 1.4 .. 2.2e-2 after the
               final norm and the projections, cos >= 0.99976), over the a-priori 2e-2;
               its FP16 limit is 4e-2, set on that case (no held-out case yet), with the
               downstream flow and voxel checks as the guard that this is harmless.

  Texture tiers (the texture stage: 09 .. 13 and ref/ref_slat_*), the same scheme:
               EXACT  the coarse voxels (2x pooling) against the reference's
               HOST   de-normalizing the golden latent (step 24 to 12), 1e-5
               NET    SLAT condition, the flow's res / transformer block states,
                      one evaluation (cond, zero condition), one Euler step
                      (teacher forced on 11), the decoder's blocks and raw output,
                      the activated Gaussians (on the golden 12 latent)
               TRAJ   the free-running 25-step SLAT flow from 10's noise (per
                      step), and the Gaussians decoded from its result
               The limits below were set a priori (FP32 1e-4, FP16 2e-2; 2e-3 / 1e-1
               for a trajectory) and tightened from the first measurement, shoe
               (with ref/) then dog (held out: no ref/, so its NET checks are the
               Euler steps 0, 12, 13, 24 and the Gaussians). Worst over both cases:
                                   FP32 shoe   FP16 shoe / dog      limits FP32 FP16
               condition          8.1e-6      1.9e-2 / 1.3e-2      1e-4  4e-2  (DINOv2's, above)
               block states       1.2e-6      9.7e-4 / -           2e-5  5e-3
               velocity           3.6e-6      2.8e-3 / -           2e-5  1e-2
               Euler step         3.7e-6      2.8e-3 / 2.7e-3      2e-5  1e-2
               trajectory         4.1e-6      5.2e-3 / 3.3e-3      5e-5  2e-2
               decoder states     5.8e-6      5.0e-3 / -           5e-5  2e-2
               Gaussians          1.9e-5      1.7e-2 / 6.2e-3      1e-4  2e-2
               Gaussians, flow    -           1.8e-2 / 6.7e-3      2e-4  5e-2
               FP32's limits are about 5 to 10x the worst; their floor is the official
               pipeline's own CPU rerun, which differs from its 13_gs by rel L2 1.8e-5
               (features_dc; thread scheduling), so the Gaussians keep 1e-4. FP16's
               Gaussians are the narrowest (shoe's features_dc 1.7e-2 under 2e-2): the
               decoder's last blocks reach |x| ~ 1e3 in FP16 and features_dc is the raw
               output itself; the end-to-end render (PSNR, demo) is the guard there.
               xyz has its own limits (FP32 6.9e-7, FP16 shoe 5.8e-4 / 7.0e-4 from the
               flow, dog 2.2e-4 / 2.4e-4; limits 1e-5 / 3e-3, from the flow 2e-5 / 5e-3):
               under the shared 2e-2 the gs-perturb mutation (no offset perturbation,
               rel L2 1.8e-2) passed.
               FP32's "Gaussians, flow" was not measured (the FP32 run's end to end was
               cut for time): a priori, twice the Gaussians' limit.
=============================================================================*/

#ifndef EXPERIMENTAL_SAM3D_OBJECTS_VERIFY_H
#define EXPERIMENTAL_SAM3D_OBJECTS_VERIFY_H

#include "processing.h"
#include "vai/engine/tensor.h"
#include "vai/engine/weights.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>


namespace model::experimental::sam3d_objects {

struct Limit
{
    double fp32, fp16;
};
struct Limits
{
    Limit dino = { 1e-4, 4e-2 };        // DINOv2 tokens, block outputs (FP16: measured, see above)
    Limit points = { 1e-4, 2e-2 };      // PointPatchEmbed tokens
    Limit cond = { 1e-4, 4e-2 };        // projected groups, the 7528 tokens (FP16: measured)
    Limit block = { 1e-4, 2e-2 };       // MoT block hidden states (step 0)
    Limit velocity = { 1e-4, 1e-2 };    // one evaluation, cond and zero condition (FP16: measured <= 4.0e-3;
                                        // the shape stream seeing the pose tokens gives 4.3e-2)
    Limit update = { 1e-4, 3e-2 };      // dt v_guided against the golden x_{i+1} - x_i. CFG's 8 vc - 7 vu
                                        // amplifies the velocities' error: FP16 measured <= 1.6e-2 under
                                        // CFG; CFG as w vc - (w - 1) vu gives 7e-2 .. 1.4e-1
    Limit traj = { 2e-3, 1e-1 };        // free-running x_i against the golden, every step
    Limit logits = { 1e-4, 2e-2 };      // ss_decoder logits from the golden latent
    double pose32 = 1e-5, pose16 = 1e-5;          // host pose decoder on the golden latent (max |d|)
    double poseTraj32 = 2e-3, poseTraj16 = 5e-2;  // pose from vAi's own latent (max |d|)
    double iou32 = 1.0, iou16 = 0.99;             // voxels from the golden latent
    double iouTraj32 = 0.995, iouTraj16 = 0.95;   // voxels from vAi's own latent
};
inline constexpr Limits kLimits{};

// The texture stage (see the header: texture tiers).
struct TextureLimits
{
    Limit cond = { 1e-4, 4e-2 };        // SLAT condition tokens vs 09 (vAi's own DINOv2)
    Limit hidden = { 2e-5, 5e-3 };      // flow res / transformer block states (teacher forced)
    Limit velocity = { 2e-5, 1e-2 };    // one evaluation, cond and zero condition
    Limit update = { 2e-5, 1e-2 };      // dt v_guided against the golden x_{i+1} - x_i
    Limit traj = { 5e-5, 2e-2 };        // free-running x_i against 11, every step
    Limit decHidden = { 5e-5, 2e-2 };   // decoder input and block states (golden latent)
    Limit decRaw = { 5e-5, 2e-2 };      // decoder raw output
    Limit gs = { 1e-4, 2e-2 };          // activated Gaussians from the golden latent (each field)
    Limit gsTraj = { 2e-4, 5e-2 };      // activated Gaussians from vAi's own latent
    // xyz alone: positions are dominated by the voxel centres, so an offset error is small
    // against them (dropping the offset perturbation: FP16 rel L2 1.8e-2, under gs's 2e-2).
    Limit gsXyz = { 1e-5, 3e-3 };
    Limit gsXyzTraj = { 2e-5, 5e-3 };
};
inline constexpr TextureLimits kTextureLimits{};

struct Stats
{
    double relL2 = 0, maxDiff = 0, cosine = 1;
    bool finite = true;
};

inline Stats compare(const std::vector<float>& a, const std::vector<float>& b)
{
    if (a.size() != b.size())
        throw std::runtime_error("compare: sizes differ (" + std::to_string(a.size()) + " vs " + std::to_string(b.size()) + ")");
    Stats s;
    double num = 0, den = 0, ab = 0, aa = 0;
    for (size_t i = 0; i < a.size(); ++i)
    {
        if (!std::isfinite(a[i]))
            s.finite = false;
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
    std::vector<std::unique_ptr<vai::Checkpoint>> files_;

public:
    Verifier(const std::string& dir, bool fp16)
    : dir_(dir)
    , fp16_(fp16)
    {
        // Each dump its own folder view: vai::Checkpoint opens every *.safetensors of a
        // folder, and the case's files share key names (shape, tokens, ...).
    }

    bool fp16() const { return fp16_; }
    bool passed() const { return passed_; }
    const std::string& dir() const { return dir_; }

    std::vector<float> load(const std::string& file, const std::string& key) const
    {
        vai::SafetensorsParser p((dir_ + "/" + file).c_str());
        const vai::Tensor tensor(p[key], vai::Dtype::Fp32);
        const float* values = static_cast<const float*>(tensor.hostData());
        return { values, values + tensor.numElements() };
    }
    std::vector<int32_t> loadInts(const std::string& file, const std::string& key) const
    {
        vai::SafetensorsParser p((dir_ + "/" + file).c_str());
        const vai::SafetensorRef ref = p[key];
        if (ref.getDataType() != "I32")
            throw std::runtime_error(file + ": " + key + " is not int32");
        size_t n = 1;
        for (uint32_t d : ref.getShape())
            n *= d;
        std::vector<int32_t> v(n);
        ref.readInto(v.data(), 0, n * sizeof(int32_t));   // byteSize() knows float dtypes only
        return v;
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
        printf("  [%-4s] %-44s ", ok ? "ok" : "FAIL", name);
    }

    bool check(const char* name, const std::vector<float>& actual, const std::vector<float>& expected, const Limit& limit)
    {
        const Stats s = compare(actual, expected);
        const double lim = fp16_ ? limit.fp16 : limit.fp32;
        const bool ok = s.finite && s.relL2 <= lim;
        verdict(ok, name);
        printf("rel L2 %.3e (limit %.0e)  max |d| %.3e  cos %.7f%s\n", s.relL2, lim, s.maxDiff, s.cosine,
               s.finite ? "" : "  NON-FINITE");
        return ok;
    }

    bool checkMax(const char* name, const std::vector<float>& actual, const std::vector<float>& expected, double limit)
    {
        const Stats s = compare(actual, expected);
        const bool ok = s.finite && s.maxDiff <= limit;
        verdict(ok, name);
        printf("max |d| %.3e (limit %.0e)  rel L2 %.3e\n", s.maxDiff, limit, s.relL2);
        return ok;
    }

    // Voxel sets: exact (same coordinates, same order) or IoU.
    bool checkCoords(const char* name, const std::vector<Coord>& actual, const std::vector<int32_t>& golden4, double iouLimit)
    {
        std::vector<Coord> g;
        for (size_t i = 0; i + 3 < golden4.size(); i += 4)
            g.push_back({ golden4[i + 1], golden4[i + 2], golden4[i + 3] });
        const bool exact = actual == g;
        const std::set<Coord> a(actual.begin(), actual.end()), b(g.begin(), g.end());
        size_t inter = 0;
        for (const Coord& c : a)
            inter += b.count(c);
        const double iou = (a.size() + b.size() - inter) ? double(inter) / double(a.size() + b.size() - inter) : 1.0;
        const bool ok = iouLimit >= 1.0 ? exact : iou >= iouLimit;
        verdict(ok, name);
        printf("%zu voxels (reference %zu)%s  IoU %.5f (limit %s)\n", actual.size(), g.size(), exact ? ", identical" : "",
               iou, iouLimit >= 1.0 ? "exact" : std::to_string(iouLimit).c_str());
        return ok;
    }
};

}   // namespace model::experimental::sam3d_objects

#endif   // EXPERIMENTAL_SAM3D_OBJECTS_VERIFY_H
