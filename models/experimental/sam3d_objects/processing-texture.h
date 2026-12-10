/*=============================================================================
  Written by   (contributor)
  Host side    Everything of the texture stage that is not a network: the voxel
               set's index tables (conv neighbours, the 2x pooling and its
               inverse, swin windows), the absolute position embeddings, the
               SLAT normalization, the Gaussian representation's activations
               (SLatGaussianDecoder.to_representation + Gaussian.get_*) and a
               standard 3D Gaussian Splatting PLY.
=============================================================================*/

#ifndef EXPERIMENTAL_SAM3D_OBJECTS_PROCESSING_TEXTURE_H
#define EXPERIMENTAL_SAM3D_OBJECTS_PROCESSING_TEXTURE_H

#include "net-texture.h"
#include "processing.h"
#include "vai/utils/sparse-grid.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>


namespace model::experimental::sam3d_objects {

// pipeline.yaml's slat_mean / slat_std: the flow samples a normalized latent.
inline constexpr std::array<float, 8> kSlatMean = { 0.12211431f, 0.37204156f, -1.26521907f, -2.05276058f,
                                                    -3.10432536f, -0.11294304f, -0.85146744f, 0.45506954f };
inline constexpr std::array<float, 8> kSlatStd = { 2.37326008f, 2.13174402f, 2.2413953f, 2.30589401f,
                                                   2.1191894f,  1.8969511f,  2.41684989f, 2.08374642f };

// x * std + mean per channel ([N, 8]).
inline std::vector<float> denormalizeSlat(std::vector<float> x)
{
    for (size_t i = 0; i < x.size(); ++i)
        x[i] = x[i] * kSlatStd[i % 8] + kSlatMean[i % 8];
    return x;
}


// TRELLIS AbsolutePositionEmbedder: per axis [sin(c f), cos(c f)], f_i = 10000^(-i / F),
// F = channels / 6, the three axes side by side, zero padded to channels. float32 as torch.
inline std::vector<float> absolutePosition(const std::vector<Coord>& coords, uint32_t channels)
{
    const uint32_t F = channels / 3 / 2;
    std::vector<float> freqs(F);
    for (uint32_t i = 0; i < F; ++i)
        freqs[i] = 1.0f / std::pow(10000.0f, float(i) / float(F));
    std::vector<float> out(coords.size() * channels, 0.0f);
    for (size_t n = 0; n < coords.size(); ++n)
        for (uint32_t a = 0; a < 3; ++a)
        {
            float* o = out.data() + n * channels + a * 2 * F;
            for (uint32_t i = 0; i < F; ++i)
            {
                const float v = float(coords[n][a]) * freqs[i];
                o[i] = std::sin(v);
                o[F + i] = std::cos(v);
            }
        }
    return out;
}


// The index tables of one voxel set, everything the SLAT flow and the decoder read
// besides features. The voxels are the geometry stage's (x, y, z) at 64^3, in order.
struct VoxelTables
{
    std::vector<Coord> fine, coarse;           // N voxels, M = the 2x-pooled set
    std::vector<uint32_t> nbFine, nbCoarse;    // [N, 27], [M, 27]
    std::vector<uint32_t> pool;                // [M + 1 + N] ScatterReduce segments
    std::vector<uint32_t> parent;              // [N]
    std::vector<uint32_t> win0, win1;          // swin tables, shift 0 and window / 2
};

inline VoxelTables voxelTables(const std::vector<Coord>& coords, const TextureConfig& m, bool unshifted = false)
{
    VoxelTables t;
    t.fine = coords;
    const vai::sparse::Downsample ds = vai::sparse::downsample(coords, int32_t(m.patch));
    t.coarse = ds.coords;
    t.parent = ds.parent;
    t.pool = vai::sparse::segmentsFromIndex(ds.parent, uint32_t(ds.coords.size()));
    t.nbFine = vai::sparse::neighbours(coords, 3);
    t.nbCoarse = vai::sparse::neighbours(t.coarse, 3);
    const int32_t w = int32_t(m.window), s = unshifted ? 0 : w / 2;
    t.win0 = vai::sparse::windows(coords, w, { 0, 0, 0 });
    t.win1 = vai::sparse::windows(coords, w, { s, s, s });
    return t;
}

// N(0, 1) draws that are the same on every platform for a seed: std::mt19937 is fully
// specified, std::normal_distribution is not (macOS and Android libc++ give different
// noise for one seed, so one seed gave two different objects). Box-Muller on two
// 32-bit draws, both values of a pair used.
struct PortableNormal
{
    std::mt19937& rng;
    float spare = 0.0f;
    bool hasSpare = false;

    explicit PortableNormal(std::mt19937& r) : rng(r) {}

    float operator()()
    {
        if (hasSpare)
        {
            hasSpare = false;
            return spare;
        }
        const double u1 = (double(rng()) + 1.0) / 4294967296.0;   // (0, 1]
        const double u2 = double(rng()) / 4294967296.0;           // [0, 1)
        const double r = std::sqrt(-2.0 * std::log(u1)), a = 6.283185307179586 * u2;
        spare = float(r * std::sin(a));
        hasSpare = true;
        return float(r * std::cos(a));
    }
};

// The golden noise rows of the voxels both sets share; the others (a voxel set that is
// not the golden's) drawn from N(0, 1) with a fixed seed. Returns how many matched.
inline size_t noiseForVoxels(const std::vector<Coord>& coords, const std::vector<Coord>& goldenCoords,
                             const std::vector<float>& goldenNoise, std::vector<float>& out, uint32_t channels = 8)
{
    std::map<Coord, size_t> at;
    for (size_t i = 0; i < goldenCoords.size(); ++i)
        at.emplace(goldenCoords[i], i);
    std::mt19937 rng(20251209u);
    PortableNormal normal(rng);
    out.assign(coords.size() * channels, 0.0f);
    size_t matched = 0;
    for (size_t n = 0; n < coords.size(); ++n)
    {
        const auto it = at.find(coords[n]);
        for (uint32_t c = 0; c < channels; ++c)
            out[n * channels + c] = it != at.end() ? goldenNoise[it->second * channels + c] : normal();
        matched += it != at.end();
    }
    return matched;
}


// ------------------------------------------------------------------------ Gaussians

// Host-side deliberate faults (demo --perturb).
struct GaussianFaults
{
    bool noPerturbation = false;   // the hammersley offset_perturbation left out
    bool rotationLrOne = false;    // the rotation's lr 0.1 left out
};

// One object's Gaussians, activated (Gaussian.get_xyz / _features_dc / get_scaling /
// get_rotation / get_opacity), voxel-major: voxel n's Gaussian g at row n * G + g.
struct Gaussians
{
    std::vector<float> xyz;        // [K, 3]
    std::vector<float> dc;         // [K, 3] features_dc (SH degree 0)
    std::vector<float> scaling;    // [K, 3]
    std::vector<float> rotation;   // [K, 4] wxyz, unit
    std::vector<float> opacity;    // [K]
    size_t size() const { return opacity.size(); }
};

// to_representation and the Gaussian's activations on the decoder's raw output
// [N, G * 14] (xyz offsets G x 3, features_dc G x 3, scaling G x 3, rotation G x 4,
// opacity G), the voxels' coordinates and the offset perturbation [G, 3]. float32 as
// torch computes it.
inline Gaussians activateGaussians(const std::vector<float>& raw, const std::vector<Coord>& coords,
                                   const std::vector<float>& perturbation, const TextureConfig& m,
                                   const GaussianFaults& faults = {})
{
    const uint32_t G = m.gaussians, W = m.decOut();
    const size_t N = coords.size();
    if (raw.size() != N * W || perturbation.size() != size_t(G) * 3)
        throw std::invalid_argument("activateGaussians: sizes");
    const float res = float(m.resolution);
    // Gaussian.setup_functions, in float32: softplus^-1(scaling_bias), logit(opacity_bias)
    const float sb = m.scalingBias;
    const float scaleBias = sb + std::log(-std::expm1(-sb));
    const float opacityBias = std::log(m.opacityBias / (1.0f - m.opacityBias));
    const float rotLr = faults.rotationLrOne ? 1.0f : m.rotationLr;
    const float minK2 = m.minKernel * m.minKernel;

    Gaussians g;
    g.xyz.resize(N * G * 3), g.dc.resize(N * G * 3), g.scaling.resize(N * G * 3);
    g.rotation.resize(N * G * 4), g.opacity.resize(N * G);
    for (size_t n = 0; n < N; ++n)
    {
        const float* r = raw.data() + n * W;
        for (uint32_t k = 0; k < G; ++k)
        {
            const size_t i = n * G + k;
            for (uint32_t a = 0; a < 3; ++a)
            {
                float off = r[k * 3 + a] + (faults.noPerturbation ? 0.0f : perturbation[k * 3 + a]);
                off = std::tanh(off) / res * 0.5f * m.voxelSize;
                const float base = (float(coords[n][a]) + 0.5f) / res;
                g.xyz[i * 3 + a] = (base + off) * 1.0f + -0.5f;   // aabb [-0.5, -0.5, -0.5, 1, 1, 1]
                g.dc[i * 3 + a] = r[3 * G + k * 3 + a];
                const float x = r[6 * G + k * 3 + a] + scaleBias;
                const float sp = x > 20.0f ? x : std::log1p(std::exp(x));   // torch softplus (threshold 20)
                g.scaling[i * 3 + a] = std::sqrt(sp * sp + minK2);
            }
            float q[4];
            for (uint32_t c = 0; c < 4; ++c)
                q[c] = r[9 * G + k * 4 + c] * rotLr + (c == 0 ? 1.0f : 0.0f);
            const float norm = std::max(std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]), 1e-12f);
            for (uint32_t c = 0; c < 4; ++c)
                g.rotation[i * 4 + c] = q[c] / norm;
            g.opacity[i] = 1.0f / (1.0f + std::exp(-(r[13 * G + k] + opacityBias)));
        }
    }
    return g;
}

// The standard 3DGS PLY (binary little endian): x y z, nx ny nz (0), f_dc_0..2, opacity
// as a logit, scale_0..2 as logs, rot_0..3 (w x y z, unit).
inline void writePly(const std::string& path, const Gaussians& g)
{
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f)
        throw std::runtime_error("writePly: cannot open " + path);
    const char* names[] = { "x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2", "opacity",
                            "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3" };
    std::fprintf(f, "ply\nformat binary_little_endian 1.0\nelement vertex %zu\n", g.size());
    for (const char* n : names)
        std::fprintf(f, "property float %s\n", n);
    std::fprintf(f, "end_header\n");
    std::vector<float> row(17);
    for (size_t i = 0; i < g.size(); ++i)
    {
        for (int a = 0; a < 3; ++a)
        {
            row[a] = g.xyz[i * 3 + a];
            row[3 + a] = 0.0f;
            row[6 + a] = g.dc[i * 3 + a];
            row[10 + a] = std::log(std::max(g.scaling[i * 3 + a], 1e-12f));
        }
        const float op = std::clamp(g.opacity[i], 1e-6f, 1.0f - 1e-6f);
        row[9] = std::log(op / (1.0f - op));
        const float* q = &g.rotation[i * 4];
        const float n = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
        for (int c = 0; c < 4; ++c)
            row[13 + c] = q[c] / n;
        std::fwrite(row.data(), sizeof(float), row.size(), f);
    }
    std::fclose(f);
}

}   // namespace model::experimental::sam3d_objects

#endif   // EXPERIMENTAL_SAM3D_OBJECTS_PROCESSING_TEXTURE_H
