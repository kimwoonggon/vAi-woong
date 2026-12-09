/*=============================================================================
  Written by   (contributor)
  Host side    MoGe v1's host work around MogeNet, as MoGeModel.forward / infer
               and moge.utils.geometry_* do it:
               - the input: bicubic antialiased resize to the token budget, the
                 ImageNet normalization, a bilinear antialiased resize to a multiple
                 of 14, cut into 14 x 14 patches (c, kh, kw);
               - DINOv2's pos_embed interpolated to the patch grid (bicubic,
                 a = -0.75, scale factors (n + 0.1) / 37: interpolate_offset);
               - normalized_view_plane_uv, as torch.linspace forms it in float;
               - after the net: the exp remap, mask > 0.5, recover_focal_shift (a
                 64 x 64 nearest downsample and a one-parameter Levenberg-Marquardt
                 fit of the z shift, see LevenbergMarquardt1), the intrinsics, the
                 shifted points, inf outside the mask.
=============================================================================*/

#ifndef EXPERIMENTAL_MOGE_PROCESSING_H
#define EXPERIMENTAL_MOGE_PROCESSING_H

#include "net.h"
#include "vai/utils/torch-resample.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <stdexcept>
#include <vector>


namespace model::experimental::moge {

// Host-side deliberate faults (demo --perturb), next to the loader's (meta::Faults).
struct HostFaults
{
    bool noPosOffset = false;     // pos_embed resized to the grid size (no + 0.1 scale factors)
    bool noAntialias = false;     // the input resizes without antialiasing
    bool uvSquare = false;        // the head's uv with aspect 1 instead of the image's
    bool sigmoidMask = false;     // the mask thresholded after a sigmoid
    bool tightSolve = false;      // the shift solved to convergence (ftol 1e-12) instead of ftol 1e-3
};


// What the encoder sees: the resized image (before normalization), the normalized
// 14-multiple image and its patches.
struct EncoderInput
{
    std::vector<float> resized;   // [3, rh, rw]
    std::vector<float> image14;   // [3, 14 ph, 14 pw]
    std::vector<float> patches;   // [ph pw, 588]
};

inline EncoderInput encoderInput(const std::vector<float>& rgb, const ModelConfig& m, const Geometry& g, const HostFaults& f = {})
{
    using namespace vai::resample;
    EncoderInput e;
    if (f.noAntialias)
        e.resized = resizeBilinear(rgb, 3, g.H, g.W, g.rh, g.rw);
    else
        e.resized = resizeAntialias(rgb, 3, g.H, g.W, g.rh, g.rw, Filter::Bicubic);
    std::vector<float> norm = e.resized;
    const size_t plane = size_t(g.rh) * g.rw;
    for (uint32_t c = 0; c < 3; ++c)
        for (size_t i = 0; i < plane; ++i)
            norm[c * plane + i] = (norm[c * plane + i] - m.mean[c]) / m.std[c];
    const uint32_t h14 = g.h14(), w14 = g.w14();
    e.image14 = f.noAntialias ? resizeBilinear(norm, 3, g.rh, g.rw, h14, w14)
                              : resizeAntialias(norm, 3, g.rh, g.rw, h14, w14, Filter::Bilinear);
    const uint32_t P = m.patch;
    e.patches.resize(size_t(g.tokens()) * m.patchIn());
    for (uint32_t py = 0; py < g.ph; ++py)
        for (uint32_t px = 0; px < g.pw; ++px)
        {
            float* dst = e.patches.data() + (size_t(py) * g.pw + px) * m.patchIn();
            for (uint32_t c = 0; c < 3; ++c)
                for (uint32_t ky = 0; ky < P; ++ky)
                    for (uint32_t kx = 0; kx < P; ++kx)
                        *dst++ = e.image14[(size_t(c) * h14 + py * P + ky) * w14 + px * P + kx];
        }
    return e;
}

// pos_embed[1:] at the patch grid: [ph pw, D] rows. posGrid is [D, 37, 37].
inline std::vector<float> interpolatePos(const std::vector<float>& posGrid, const ModelConfig& m, const Geometry& g,
                                         const HostFaults& f = {})
{
    const uint32_t D = m.dim, M = m.posGrid;
    std::vector<float> chw;
    if (g.ph == M && g.pw == M)
        chw = posGrid;
    else
    {
        const double off = f.noPosOffset ? 0.0 : m.posOffset;
        chw = vai::resample::resizeBicubic(posGrid, D, M, M, g.ph, g.pw, (double(g.ph) + off) / M, (double(g.pw) + off) / M);
    }
    const size_t N = g.tokens();
    std::vector<float> rows(N * D);
    for (uint32_t c = 0; c < D; ++c)
        for (size_t r = 0; r < N; ++r)
            rows[r * D + c] = chw[c * N + r];
    return rows;
}

// torch.linspace(start, end, steps) in float: the first half from start, the rest from end.
inline std::vector<float> linspace(double start, double end, uint32_t steps)
{
    std::vector<float> v(steps);
    if (steps == 1)
    {
        v[0] = float(start);
        return v;
    }
    const float s = float(start), e = float(end);
    const float step = (e - s) / float(steps - 1);
    const uint32_t half = steps / 2;
    for (uint32_t i = 0; i < steps; ++i)
        v[i] = i < half ? s + step * float(i) : e - step * float(steps - i - 1);
    return v;
}

// normalized_view_plane_uv as [2, height, width] (u, then v). aspect <= 0: width / height.
inline std::vector<float> viewPlaneUv(uint32_t width, uint32_t height, double aspect = 0)
{
    if (aspect <= 0)
        aspect = double(width) / double(height);
    const double sx = aspect / std::sqrt(1 + aspect * aspect), sy = 1 / std::sqrt(1 + aspect * aspect);
    const std::vector<float> u = linspace(-sx * (width - 1) / width, sx * (width - 1) / width, width);
    const std::vector<float> v = linspace(-sy * (height - 1) / height, sy * (height - 1) / height, height);
    std::vector<float> uv(size_t(2) * height * width);
    for (uint32_t y = 0; y < height; ++y)
        for (uint32_t x = 0; x < width; ++x)
        {
            uv[size_t(y) * width + x] = u[x];
            uv[size_t(height) * width + size_t(y) * width + x] = v[y];
        }
    return uv;
}


/////////////////////////////////////////////////////////////////////////////////////////
// LevenbergMarquardt1 - scipy.optimize.least_squares(method="lm") for one parameter
//
// MINPACK's lmder (Moré 1978) as scipy runs it: the Jacobian by forward differences
// (scipy's 2-point step sqrt(eps) * max(1, |x|), sign +1 at 0), diag scaling from the
// Jacobian's column norm (x_scale "jac"), factor 100, the trust-region parameter
// from lmpar and qrsolv reduced to n = 1 (one Householder column, one Givens
// rotation). Same tests, same order, so it stops at the same iterate: with ftol 1e-3
// that iterate is not the optimum, and only the same path lands on the same float.
/////////////////////////////////////////////////////////////////////////////////////////
class LevenbergMarquardt1
{
public:
    using Fn = std::function<void(double, std::vector<double>&)>;
    double ftol = 1e-3, xtol = 1e-8, gtol = 1e-8;
    uint32_t maxfev = 100;
    int info = 0;
    uint32_t nfev = 0;

    double solve(const Fn& fn, double x0)
    {
        constexpr double eps = std::numeric_limits<double>::epsilon();
        std::vector<double> fvec, ftmp, f1;
        double x = x0;
        fn(x, fvec);
        nfev = 1;
        double fnorm = norm(fvec);
        double par = 0, delta = 0, diag = 0, xnorm = 0;
        uint32_t iter = 1;
        for (;;)
        {
            const double h = std::sqrt(eps) * (x >= 0 ? 1.0 : -1.0) * std::max(1.0, std::abs(x));
            const double dx = (x + h) - x;
            fn(x + h, ftmp);
            std::vector<double> fj(fvec.size());
            for (size_t i = 0; i < fvec.size(); ++i)
                fj[i] = (ftmp[i] - fvec[i]) / dx;
            const double acnorm = norm(fj);
            // QR of the one column: R = -|J| (sign of J0), qtf = (Q^T f)[0]
            double ajnorm = acnorm, qtf = fvec[0];
            if (ajnorm != 0)
            {
                if (fj[0] < 0)
                    ajnorm = -ajnorm;
                double s = 0;
                for (size_t i = 0; i < fj.size(); ++i)
                    s += (fj[i] / ajnorm + (i == 0 ? 1.0 : 0.0)) * fvec[i];
                const double v0 = fj[0] / ajnorm + 1.0;
                qtf = fvec[0] - s / v0 * v0;
            }
            const double r = -ajnorm;
            if (iter == 1)
            {
                diag = acnorm != 0 ? acnorm : 1.0;
                xnorm = std::abs(diag * x);
                delta = 100.0 * xnorm;
                if (delta == 0)
                    delta = 100.0;
            }
            double gnorm = 0;
            if (fnorm != 0 && acnorm != 0)
                gnorm = std::abs(r * (qtf / fnorm) / acnorm);
            if (gnorm <= gtol)
                return finish(x, 4);
            diag = std::max(diag, acnorm);
            for (;;)
            {
                double p = lmpar(r, diag, qtf, delta, par);
                p = -p;
                const double x1 = x + p, pnorm = std::abs(diag * p);
                if (iter == 1)
                    delta = std::min(delta, pnorm);
                fn(x1, f1);
                ++nfev;
                const double fnorm1 = norm(f1);
                double actred = -1;
                if (0.1 * fnorm1 < fnorm)
                    actred = 1 - (fnorm1 / fnorm) * (fnorm1 / fnorm);
                const double t1 = std::abs(r * p) / fnorm, t2 = std::sqrt(par) * pnorm / fnorm;
                const double prered = t1 * t1 + t2 * t2 / 0.5, dirder = -(t1 * t1 + t2 * t2);
                const double ratio = prered != 0 ? actred / prered : 0.0;
                if (ratio <= 0.25)
                {
                    double t = actred >= 0 ? 0.5 : 0.5 * dirder / (dirder + 0.5 * actred);
                    if (0.1 * fnorm1 >= fnorm || t < 0.1)
                        t = 0.1;
                    delta = t * std::min(delta, pnorm / 0.1);
                    par /= t;
                }
                else if (par == 0 || ratio >= 0.75)
                {
                    delta = pnorm / 0.5;
                    par *= 0.5;
                }
                if (ratio >= 1e-4)
                {
                    x = x1;
                    xnorm = std::abs(diag * x);
                    fvec.swap(f1);
                    fnorm = fnorm1;
                    ++iter;
                }
                int inf = 0;
                if (std::abs(actred) <= ftol && prered <= ftol && 0.5 * ratio <= 1)
                    inf = 1;
                if (delta <= xtol * xnorm)
                    inf = inf == 1 ? 3 : 2;
                if (inf)
                    return finish(x, inf);
                if (nfev >= maxfev)
                    return finish(x, 5);
                if (std::abs(actred) <= eps && prered <= eps && 0.5 * ratio <= 1)
                    return finish(x, 6);
                if (delta <= eps * xnorm)
                    return finish(x, 7);
                if (gnorm <= eps)
                    return finish(x, 8);
                if (ratio >= 1e-4)
                    break;
            }
        }
    }

private:
    double finish(double x, int i)
    {
        info = i;
        return x;
    }

    static double norm(const std::vector<double>& v)
    {
        double s = 0;
        for (double e : v)
            s += e * e;
        return std::sqrt(s);
    }

    // lmpar for n = 1: the step p with |diag p| close to delta; par updated in place.
    static double lmpar(double r, double diag, double qtf, double delta, double& par)
    {
        constexpr double dwarf = std::numeric_limits<double>::min();
        double x = r != 0 ? qtf / r : 0.0;
        double dxnorm = std::abs(diag * x), fp = dxnorm - delta;
        if (fp <= 0.1 * delta)
        {
            par = 0;
            return x;
        }
        double parl = 0;
        if (r != 0)
        {
            const double w = std::abs(diag * (diag * x / dxnorm) / r);
            parl = ((fp / delta) / w) / w;
        }
        const double gn = std::abs(r * qtf / diag);
        double paru = gn / delta;
        if (paru == 0)
            paru = dwarf / std::min(delta, 0.1);
        par = std::min(std::max(par, parl), paru);
        if (par == 0)
            par = gn / dxnorm;
        for (int iter = 1;; ++iter)
        {
            if (par == 0)
                par = std::max(dwarf, 0.001 * paru);
            const double d = std::sqrt(par) * diag;
            // qrsolv: one Givens rotation of [r; d] against [qtf; 0]
            double rr = r, wa = qtf;
            if (d != 0)
            {
                double c, s;
                if (std::abs(rr) < std::abs(d))
                {
                    const double cot = rr / d;
                    s = 0.5 / std::sqrt(0.25 + 0.25 * cot * cot);
                    c = s * cot;
                }
                else
                {
                    const double tn = d / rr;
                    c = 0.5 / std::sqrt(0.25 + 0.25 * tn * tn);
                    s = c * tn;
                }
                rr = c * rr + s * d;
                wa = c * wa;
            }
            const double sdiag = rr;
            x = sdiag != 0 ? wa / sdiag : 0.0;
            dxnorm = std::abs(diag * x);
            const double prev = fp;
            fp = dxnorm - delta;
            if (std::abs(fp) <= 0.1 * delta || (parl == 0 && fp <= prev && prev < 0) || iter == 10)
                return x;
            const double w = std::abs(diag * (diag * x / dxnorm) / sdiag);
            const double parc = ((fp / delta) / w) / w;
            if (fp > 0)
                parl = std::max(parl, par);
            if (fp < 0)
                paru = std::min(paru, par);
            par = std::max(parl, par + parc);
        }
    }
};


// recover_focal_shift without a known focal: the 64 x 64 nearest downsample of points,
// uv and mask, then solve_optimal_focal_shift. points [H, W, 3], mask [H, W].
struct FocalShift
{
    float focal = 1.0f, shift = 0.0f;
    uint32_t valid = 0;   // low-resolution points in the mask
    int info = 0;
};

inline FocalShift recoverFocalShift(const std::vector<float>& points, const std::vector<uint8_t>& mask, uint32_t H, uint32_t W,
                                    double ftol = 1e-3)
{
    const uint32_t L = 64;
    const std::vector<float> uv = viewPlaneUv(W, H);   // [2, H, W]
    std::vector<double> xy, z, uvs;
    for (uint32_t y = 0; y < L; ++y)
        for (uint32_t x = 0; x < L; ++x)
        {
            const size_t sy = size_t(vai::resample::nearestIndex(y, H, L)), sx = size_t(vai::resample::nearestIndex(x, W, L));
            if (!mask[sy * W + sx])
                continue;
            const float* p = points.data() + (sy * W + sx) * 3;
            xy.push_back(p[0]), xy.push_back(p[1]), z.push_back(p[2]);
            uvs.push_back(uv[sy * W + sx]), uvs.push_back(uv[size_t(H) * W + sy * W + sx]);
        }
    FocalShift r;
    r.valid = uint32_t(z.size());
    if (z.size() < 2)
        return r;   // focal 1, shift 0
    const size_t n = z.size();
    std::vector<double> xp(2 * n);
    auto fn = [&](double shift, std::vector<double>& out) {
        double num = 0, den = 0;
        for (size_t i = 0; i < n; ++i)
        {
            const double zz = z[i] + shift;
            xp[2 * i] = xy[2 * i] / zz, xp[2 * i + 1] = xy[2 * i + 1] / zz;
            num += xp[2 * i] * uvs[2 * i] + xp[2 * i + 1] * uvs[2 * i + 1];
            den += xp[2 * i] * xp[2 * i] + xp[2 * i + 1] * xp[2 * i + 1];
        }
        const double f = num / den;
        out.resize(2 * n);
        for (size_t i = 0; i < 2 * n; ++i)
            out[i] = f * xp[i] - uvs[i];
    };
    LevenbergMarquardt1 lm;
    lm.ftol = ftol;
    const double s = lm.solve(fn, 0.0);
    r.info = lm.info;
    r.shift = float(s);
    // the focal from the float32 shift, elementwise in float32 as numpy forms it
    double num = 0, den = 0;
    for (size_t i = 0; i < n; ++i)
    {
        const float zz = float(z[i]) + r.shift;
        const float px = float(xy[2 * i]) / zz, py = float(xy[2 * i + 1]) / zz;
        num += double(px * float(uvs[2 * i])) + double(py * float(uvs[2 * i + 1]));
        den += double(px * px) + double(py * py);
    }
    r.focal = float(num / den);
    return r;
}


// infer()'s outputs (force_projection False, apply_mask True).
struct Pointmap
{
    uint32_t H = 0, W = 0;
    std::vector<float> rawPoints;    // [H, W, 3] forward(): resized, exp remap
    std::vector<float> maskLogits;   // [H, W]
    std::vector<uint8_t> mask;       // [H, W] mask > 0.5
    std::vector<float> points;       // [H, W, 3] raw + (0, 0, shift), inf outside the mask
    FocalShift fs;
    float intrinsics[9] = {};
};

// From the head's [4, H, W] at the input size.
inline Pointmap finishPointmap(const std::vector<float>& head, uint32_t H, uint32_t W, const ModelConfig& m, const HostFaults& f = {})
{
    Pointmap p;
    p.H = H, p.W = W;
    const size_t HW = size_t(H) * W;
    p.rawPoints.resize(HW * 3);
    p.maskLogits.assign(head.begin() + 3 * HW, head.begin() + 4 * HW);
    p.mask.resize(HW);
    for (size_t i = 0; i < HW; ++i)
    {
        const float z = std::exp(head[2 * HW + i]);
        p.rawPoints[3 * i] = head[i] * z;
        p.rawPoints[3 * i + 1] = head[HW + i] * z;
        p.rawPoints[3 * i + 2] = z;
        const float l = p.maskLogits[i];
        p.mask[i] = (f.sigmoidMask ? 1.0f / (1.0f + std::exp(-l)) : l) > m.maskThreshold;
    }
    p.fs = recoverFocalShift(p.rawPoints, p.mask, H, W, f.tightSolve ? 1e-12 : 1e-3);
    const double ar = double(W) / double(H);
    const float k = float(std::sqrt(1 + ar * ar));
    const float fx = p.fs.focal / 2.0f * k / float(ar), fy = p.fs.focal / 2.0f * k;
    const float K[9] = { fx, 0, 0.5f, 0, fy, 0.5f, 0, 0, 1 };
    std::copy(K, K + 9, p.intrinsics);
    p.points = p.rawPoints;
    const float inf = std::numeric_limits<float>::infinity();
    for (size_t i = 0; i < HW; ++i)
    {
        p.points[3 * i + 2] += p.fs.shift;
        if (!p.mask[i])
            p.points[3 * i] = p.points[3 * i + 1] = p.points[3 * i + 2] = inf;
    }
    return p;
}

}   // namespace model::experimental::moge

#endif   // EXPERIMENTAL_MOGE_PROCESSING_H
