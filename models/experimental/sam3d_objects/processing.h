/*=============================================================================
  Written by   (contributor)
  Host side    Everything of the geometry stage that is not a network: the
               condition inputs laid out for CondNet, the sampler (time schedule,
               timestep embedding, CFG, Euler), the occupancy to voxel coordinates
               (argwhere, surface pruning, the 42000-voxel downsample) and the pose
               decoder (ScaleShiftInvariant: 6D rotation to a quaternion, scale and
               translation back to the pointmap's metric frame).
=============================================================================*/

#ifndef EXPERIMENTAL_SAM3D_OBJECTS_PROCESSING_H
#define EXPERIMENTAL_SAM3D_OBJECTS_PROCESSING_H

#include "net.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <map>
#include <stdexcept>
#include <tuple>
#include <vector>


namespace model::experimental::sam3d_objects {

// The SS preprocessor's outputs (02_ss_input), what CondNet and the pose decoder read.
struct SsInput
{
    std::vector<float> image, rgbImage;          // [3, 518, 518] in [0, 1]
    std::vector<float> mask, rgbImageMask;       // [1, 518, 518]
    std::vector<float> pointmap, rgbPointmap;    // [3, 518, 518] normalized (ObjectCentricSSI), NaN invalid
    std::array<float, 3> pointmapScale{}, pointmapShift{};
};

// The five latents of the flow, as the pipeline names them.
struct Latents
{
    std::vector<float> shape;                    // [4096, 8]
    std::vector<float> rotation;                 // 6drotation_normalized [6]
    std::vector<float> translation;              // [3]
    std::vector<float> scale;                    // [3]
    std::vector<float> translationScale;         // [1]

    std::vector<float>* pose(uint32_t i)
    {
        std::vector<float>* p[4] = { &rotation, &translation, &scale, &translationScale };
        return p[i];
    }
    const std::vector<float>* pose(uint32_t i) const { return const_cast<Latents*>(this)->pose(i); }
};

inline constexpr std::array<uint32_t, 4> kPoseCol = { 0, 6, 9, 12 };
inline constexpr std::array<uint32_t, 4> kPoseLen = { 6, 3, 3, 1 };

// FlowNet's inPose: token i's values in its own columns, zeros elsewhere.
inline std::vector<float> packPose(const Latents& x, uint32_t width = 16)
{
    std::vector<float> out(4 * width, 0.0f);
    for (uint32_t i = 0; i < 4; ++i)
        std::copy(x.pose(i)->begin(), x.pose(i)->end(), out.begin() + i * width + kPoseCol[i]);
    return out;
}

// FlowNet's outPose back to the four latents (token i's own columns).
inline void unpackPose(const std::vector<float>& packed, Latents& v, uint32_t width = 16)
{
    for (uint32_t i = 0; i < 4; ++i)
        v.pose(i)->assign(packed.begin() + i * width + kPoseCol[i], packed.begin() + i * width + kPoseCol[i] + kPoseLen[i]);
}


// ------------------------------------------------------------------------ condition

// DINO's input: torchvision Normalize(ImageNet) of a [C, S, S] image in [0, 1] (a mask's
// one channel repeated three times), cut into its 14 x 14 patches, each (c, kh, kw) as the
// patch conv's weight reads it. Appends [G * G, 3 * 14 * 14].
inline void appendDinoPatches(std::vector<float>& out, const std::vector<float>& img, uint32_t channels,
                              const ModelConfig& m)
{
    static constexpr float mean[3] = { 0.485f, 0.456f, 0.406f }, stdev[3] = { 0.229f, 0.224f, 0.225f };
    const uint32_t S = m.imageSize, P = m.patch, G = m.grid();
    if (img.size() != size_t(channels) * S * S)
        throw std::invalid_argument("sam3d: a DINO input must be [C, 518, 518]");
    const size_t base = out.size();
    out.resize(base + size_t(G) * G * 3 * P * P);
    float* o = out.data() + base;
    for (uint32_t gy = 0; gy < G; ++gy)
        for (uint32_t gx = 0; gx < G; ++gx)
            for (uint32_t c = 0; c < 3; ++c)
                for (uint32_t ky = 0; ky < P; ++ky)
                    for (uint32_t kx = 0; kx < P; ++kx)
                    {
                        const float v = img[(size_t(channels == 1 ? 0 : c) * S + gy * P + ky) * S + gx * P + kx];
                        *o++ = (v - mean[c]) / stdev[c];
                    }
}

// CondNet's inPatches [4, 1369, 588]: image crop, image full, mask crop, mask full.
inline std::vector<float> dinoPatches(const SsInput& in, const ModelConfig& m)
{
    std::vector<float> out;
    out.reserve(size_t(4) * m.patches() * m.patchIn());
    appendDinoPatches(out, in.image, 3, m);
    appendDinoPatches(out, in.rgbImage, 3, m);
    appendDinoPatches(out, in.mask, 1, m);
    appendDinoPatches(out, in.rgbImageMask, 1, m);
    return out;
}

// PointPatchEmbed's input for one pointmap [3, S, S]: F.interpolate(nearest) to 256 x 256
// (source index floor(i * S / 256)), invalid (non-finite) points zeroed and flagged; per
// 8 x 8 window a cls row (flag column 4) then its 64 pixels row by row: [1024, 65, 8].
inline void appendPointWindows(std::vector<float>& out, const std::vector<float>& pm, const ModelConfig& m)
{
    const uint32_t S = m.imageSize, R = m.pointSize, w = m.pointWindow, nw = R / w, C = m.pointIn;
    if (pm.size() != size_t(3) * S * S)
        throw std::invalid_argument("sam3d: a pointmap must be [3, 518, 518]");
    const float scale = float(S) / float(R);
    const size_t base = out.size();
    out.resize(base + size_t(nw) * nw * (w * w + 1) * C, 0.0f);
    float* o = out.data() + base;
    for (uint32_t wy = 0; wy < nw; ++wy)
        for (uint32_t wx = 0; wx < nw; ++wx)
        {
            o[4] = 1.0f;   // the window's cls row
            o += C;
            for (uint32_t py = 0; py < w; ++py)
                for (uint32_t px = 0; px < w; ++px, o += C)
                {
                    const uint32_t y = std::min(uint32_t(std::floor(float(wy * w + py) * scale)), S - 1);
                    const uint32_t x = std::min(uint32_t(std::floor(float(wx * w + px) * scale)), S - 1);
                    const float v[3] = { pm[(size_t(0) * S + y) * S + x], pm[(size_t(1) * S + y) * S + x],
                                         pm[(size_t(2) * S + y) * S + x] };
                    if (std::isfinite(v[0]) && std::isfinite(v[1]) && std::isfinite(v[2]))
                        o[0] = v[0], o[1] = v[1], o[2] = v[2];
                    else
                        o[3] = 1.0f;
                }
        }
}

inline std::vector<float> pointWindows(const SsInput& in, const ModelConfig& m)
{
    std::vector<float> out;
    appendPointWindows(out, in.pointmap, m);
    appendPointWindows(out, in.rgbPointmap, m);
    return out;
}


// ------------------------------------------------------------------------ sampler

// t_0 .. t_steps: linspace(0, 1) in double, then t / (1 + (r - 1)(1 - t)).
inline std::vector<double> timeSchedule(uint32_t steps, double rescale)
{
    std::vector<double> t(steps + 1);
    for (uint32_t i = 0; i <= steps; ++i)
    {
        const double u = steps ? double(i) / double(steps) : 0.0;
        t[i] = rescale != 0.0 ? u / (1.0 + (rescale - 1.0) * (1.0 - u)) : u;
    }
    t[steps] = 1.0;
    return t;
}

// TimestepEmbedder.timestep_embedding in float32: [cos(t f), sin(t f)], f_i = exp(-ln(1e4) i / 128).
inline std::vector<float> timestepFreq(float t, uint32_t dim = 256, bool sinFirst = false)
{
    const uint32_t half = dim / 2;
    std::vector<float> out(dim);
    const float logMax = float(std::log(10000.0));
    for (uint32_t i = 0; i < half; ++i)
    {
        const float f = std::exp(-logMax * float(i) / float(half));
        const float a = t * f;
        out[sinFirst ? half + i : i] = std::cos(a);
        out[sinFirst ? i : half + i] = std::sin(a);
    }
    return out;
}

// v = (1 + w) v_cond - w v_uncond, element-wise (ClassifierFreeGuidance._cfg_step).
inline void guide(std::vector<float>& vc, const std::vector<float>& vu, float w)
{
    for (size_t i = 0; i < vc.size(); ++i)
        vc[i] = (1.0f + w) * vc[i] - w * vu[i];
}

// x += dt * v
inline void eulerStep(std::vector<float>& x, const std::vector<float>& v, double dt)
{
    const float d = float(dt);
    for (size_t i = 0; i < x.size(); ++i)
        x[i] = x[i] + d * v[i];
}


// ------------------------------------------------------------------------ coordinates

using Coord = std::array<int32_t, 3>;

// torch.argwhere(logits > 0) over the 64^3 grid (raster order).
inline std::vector<Coord> occupied(const std::vector<float>& logits, uint32_t R)
{
    std::vector<Coord> out;
    for (uint32_t i = 0; i < R * R * R; ++i)
        if (logits[i] > 0.0f)
            out.push_back({ int32_t(i / (R * R)), int32_t((i / R) % R), int32_t(i % R) });
    return out;
}

// prune_sparse_structure: keep the voxels whose 3^3 neighbourhood (inside the bounding
// box, zero padded) is not full, in their order.
inline std::vector<Coord> pruneInterior(const std::vector<Coord>& c, int32_t dist = 1)
{
    if (c.empty())
        return c;
    Coord lo = c[0], hi = c[0];
    for (const Coord& p : c)
        for (int a = 0; a < 3; ++a)
            lo[a] = std::min(lo[a], p[a]), hi[a] = std::max(hi[a], p[a]);
    const int32_t D = hi[0] - lo[0] + 1, H = hi[1] - lo[1] + 1, W = hi[2] - lo[2] + 1;
    std::vector<uint8_t> occ(size_t(D) * H * W, 0);
    auto at = [&](int32_t x, int32_t y, int32_t z) { return (size_t(x) * H + y) * W + z; };
    for (const Coord& p : c)
        occ[at(p[0] - lo[0], p[1] - lo[1], p[2] - lo[2])] = 1;
    const int32_t full = (2 * dist + 1) * (2 * dist + 1) * (2 * dist + 1);
    std::vector<Coord> out;
    for (const Coord& p : c)
    {
        const int32_t x = p[0] - lo[0], y = p[1] - lo[1], z = p[2] - lo[2];
        int32_t n = 0;
        for (int32_t dx = -dist; dx <= dist; ++dx)
            for (int32_t dy = -dist; dy <= dist; ++dy)
                for (int32_t dz = -dist; dz <= dist; ++dz)
                {
                    const int32_t u = x + dx, v = y + dy, w = z + dz;
                    if (u >= 0 && v >= 0 && w >= 0 && u < D && v < H && w < W)
                        n += occ[at(u, v, w)];
                }
        if (n < full)
            out.push_back(p);
    }
    return out;
}

// downsample_sparse_structure: past maxCoords, rescale the voxels into half the box
// (centered), round, clamp and deduplicate (sorted, as torch.unique). Returns the factor.
inline uint32_t downsampleCoords(std::vector<Coord>& c, size_t maxCoords = 42000)
{
    if (c.size() <= maxCoords)
        return 1;
    const float f = 2.0f;
    std::array<float, 3> lo, hi;
    for (int a = 0; a < 3; ++a)
    {
        lo[a] = hi[a] = float(c[0][a]);
        for (const Coord& p : c)
            lo[a] = std::min(lo[a], float(p[a])), hi[a] = std::max(hi[a], float(p[a]));
    }
    std::vector<Coord> out;
    out.reserve(c.size());
    for (const Coord& p : c)
    {
        Coord q;
        for (int a = 0; a < 3; ++a)
        {
            const float size = hi[a] - lo[a] + 1.0f, target = size / f, offset = (size - target) / 2.0f;
            const float tmin = lo[a] + offset, tmax = lo[a] + offset + target - 1.0f;
            const float norm = (float(p[a]) - lo[a]) / (hi[a] - lo[a]);
            const float v = std::nearbyint(norm * (target - 1.0f) + tmin);
            q[a] = std::clamp(int32_t(v), int32_t(tmin), int32_t(tmax));
        }
        out.push_back(q);
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    if (out.size() > maxCoords)
        throw std::runtime_error("sam3d: still more than 42000 voxels after the downsample (the pipeline subsamples at random)");
    c = std::move(out);
    return 2;
}


// ------------------------------------------------------------------------ pose

struct Pose
{
    std::array<float, 4> rotation{};      // quaternion (w, x, y, z)
    std::array<float, 3> translation{};
    std::array<float, 3> scale{};
};

// pytorch3d matrix_to_quaternion (row-major m), standardized to w >= 0.
inline std::array<double, 4> matrixToQuaternion(const double m[3][3])
{
    const double m00 = m[0][0], m01 = m[0][1], m02 = m[0][2], m10 = m[1][0], m11 = m[1][1], m12 = m[1][2];
    const double m20 = m[2][0], m21 = m[2][1], m22 = m[2][2];
    auto sqrtPos = [](double x) { return x > 0 ? std::sqrt(x) : 0.0; };
    const double qa[4] = { sqrtPos(1 + m00 + m11 + m22), sqrtPos(1 + m00 - m11 - m22), sqrtPos(1 - m00 + m11 - m22),
                           sqrtPos(1 - m00 - m11 + m22) };
    const double cand[4][4] = { { qa[0] * qa[0], m21 - m12, m02 - m20, m10 - m01 },
                                { m21 - m12, qa[1] * qa[1], m10 + m01, m02 + m20 },
                                { m02 - m20, m10 + m01, qa[2] * qa[2], m12 + m21 },
                                { m10 - m01, m20 + m02, m21 + m12, qa[3] * qa[3] } };
    int best = 0;
    for (int i = 1; i < 4; ++i)
        if (qa[i] > qa[best])
            best = i;
    std::array<double, 4> q;
    for (int j = 0; j < 4; ++j)
        q[j] = cand[best][j] / (2.0 * std::max(qa[best], 0.1));
    if (q[0] < 0)
        for (double& v : q)
            v = -v;
    return q;
}

// ScaleShiftInvariant.to_instance_pose (normalize off) after the pipeline's pose_decoder:
// the 6D rotation de-normalized, Gram-Schmidt to the columns of R; scale exp(.);
// then the pointmap's scale / shift post-composed: s' = s * scene_scale (its mean on
// all three axes, as the pipeline reports it), t' = t * scene_scale + scene_shift.
inline Pose decodePose(const Latents& x, const std::array<float, 3>& sceneScale, const std::array<float, 3>& sceneShift,
                       uint32_t downsampleFactor = 1)
{
    static constexpr double mean6[6] = { -0.06366084883674913,    0.008438224692279752,  0.00017084786438302483,
                                         0.0007126610473540038,   -0.0030916726538816417, 0.5166093753457688 };
    static constexpr double std6[6] = { 0.6656971967514863, 0.6787012271867754,  0.30345010594844524,
                                        0.4394504420678794, 0.39817973931717104, 0.6176286868761914 };
    double r6[6];
    for (int i = 0; i < 6; ++i)
        r6[i] = double(x.rotation[i]) * std6[i] + mean6[i];
    auto normalize = [](double* v) {
        const double n = std::max(std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]), 1e-12);
        for (int i = 0; i < 3; ++i)
            v[i] /= n;
    };
    double b1[3] = { r6[0], r6[1], r6[2] }, a2[3] = { r6[3], r6[4], r6[5] };
    normalize(b1);
    const double dot = b1[0] * a2[0] + b1[1] * a2[1] + b1[2] * a2[2];
    double b2[3] = { a2[0] - dot * b1[0], a2[1] - dot * b1[1], a2[2] - dot * b1[2] };
    normalize(b2);
    const double b3[3] = { b1[1] * b2[2] - b1[2] * b2[1], b1[2] * b2[0] - b1[0] * b2[2], b1[0] * b2[1] - b1[1] * b2[0] };
    const double R[3][3] = { { b1[0], b2[0], b3[0] }, { b1[1], b2[1], b3[1] }, { b1[2], b2[2], b3[2] } };
    const std::array<double, 4> q = matrixToQuaternion(R);

    Pose p;
    for (int i = 0; i < 4; ++i)
        p.rotation[i] = float(q[i]);
    double s = 0;
    for (int a = 0; a < 3; ++a)
    {
        s += std::exp(double(x.scale[a])) * sceneScale[a];
        p.translation[a] = float(double(x.translation[a]) * sceneScale[a] + sceneShift[a]);
    }
    for (int a = 0; a < 3; ++a)
        p.scale[a] = float(s / 3.0 * downsampleFactor);
    return p;
}

}   // namespace model::experimental::sam3d_objects

#endif   // EXPERIMENTAL_SAM3D_OBJECTS_PROCESSING_H
