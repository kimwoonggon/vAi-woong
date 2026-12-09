/*=============================================================================
  Written by   (contributor)
  Demo         demo-moge - MoGe v1 ViT-L on one image: the RGB of a case folder's
               00_input (an RGBA uint8 [H, W, 4]; the alpha is not used), to the
               pointmap, the mask and the intrinsics; per-stage timings.

               demo-moge [--case DIR] [--ckpt DIR] [--fp32] [--verify]
                         [--fail-fast] [--perturb NAME] [--repeats N]

               --verify compares every stage with the case's ref/ref_moge (verify.h);
               --perturb plants a fault the verification must catch: no-layerscale,
               shuffle-axes, taps, pos-offset, no-antialias, uv-square,
               sigmoid-mask, tight-solve.
=============================================================================*/

#include "moge.h"
#include "verify.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

using namespace model::experimental::moge;

namespace {

struct Args
{
    std::string ckpt = "data/ckpts/moge-vitl";
    std::string caseDir = "data/verify/conformance/moge/shoe";
    bool fp32 = false, verify = false, failFast = false;
    std::string perturb;
    int repeats = 1;
};

Args parse(int argc, char** argv)
{
    Args a;
    for (int i = 1; i < argc; ++i)
    {
        const std::string s = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc)
                throw std::invalid_argument(s + " needs a value");
            return argv[++i];
        };
        if (s == "--ckpt")
            a.ckpt = next();
        else if (s == "--case")
            a.caseDir = next();
        else if (s == "--fp32")
            a.fp32 = true;
        else if (s == "--verify")
        {
            a.verify = true;
            if (i + 1 < argc && argv[i + 1][0] != '-')
                a.caseDir = next();
        }
        else if (s == "--fail-fast")
            a.failFast = true;
        else if (s == "--perturb")
            a.perturb = next();
        else if (s == "--repeats")
            a.repeats = std::stoi(next());
        else
            throw std::invalid_argument("unknown argument " + s);
    }
    return a;
}

// 00_input's rgba [H, W, 4] uint8 as SAM 3D's image_to_float does it (x / 255 in double,
// then float32), the RGB planes [3, H, W].
std::vector<float> loadRgb(const std::string& file, uint32_t& H, uint32_t& W)
{
    vai::SafetensorsParser p(file.c_str());
    const vai::SafetensorRef ref = p["rgba"];
    if (ref.getDataType() != "U8")
        throw std::runtime_error(file + ": rgba is not uint8");
    const auto shape = ref.getShape();
    H = shape[0], W = shape[1];
    std::vector<uint8_t> rgba(size_t(H) * W * 4);
    ref.readInto(rgba.data(), 0, rgba.size());
    std::vector<float> rgb(size_t(3) * H * W);
    for (size_t i = 0; i < size_t(H) * W; ++i)
        for (int c = 0; c < 3; ++c)
            rgb[size_t(c) * H * W + i] = float(double(rgba[i * 4 + c]) / 255.0);
    return rgb;
}

std::vector<float> slice(const std::vector<float>& v, size_t from, size_t count)
{
    return { v.begin() + from, v.begin() + from + count };
}

}   // namespace


int main(int argc, char** argv)
{
    setvbuf(stdout, nullptr, _IOLBF, 0);
    try
    {
        const Args a = parse(argc, argv);
        const vai::Dtype dt = a.fp32 ? vai::Dtype::Fp32 : vai::Dtype::Fp16;
        ModelConfig cfg = ModelConfig::vitl();

        meta::Faults faults;
        HostFaults hfaults;
        if (!a.perturb.empty())
        {
            const std::string& p = a.perturb;
            if (p == "no-layerscale") faults.noLayerScale = true;
            else if (p == "shuffle-axes") faults.shuffleAxes = true;
            else if (p == "taps") cfg.taps = { 19, 20, 21, 22 };
            else if (p == "pos-offset") hfaults.noPosOffset = true;
            else if (p == "no-antialias") hfaults.noAntialias = true;
            else if (p == "uv-square") hfaults.uvSquare = true;
            else if (p == "sigmoid-mask") hfaults.sigmoidMask = true;
            else if (p == "tight-solve") hfaults.tightSolve = true;
            else throw std::invalid_argument("unknown --perturb " + p);
            printf("Perturbation: %s (the verification must fail)\n", p.c_str());
        }

        uint32_t H = 0, W = 0;
        const std::vector<float> rgb = loadRgb(a.caseDir + "/00_input.safetensors", H, W);
        printf("MoGe v1 ViT-L, %s, case %s (%u x %u)\n", a.fp32 ? "FP32" : "FP16 (weights cast at load)", a.caseDir.c_str(), H, W);

        const std::vector<uint32_t> debugBlocks = a.verify ? std::vector<uint32_t>{ 0, 11, 20, 23 } : std::vector<uint32_t>{};
        Moge mg(cfg, dt, dt, debugBlocks);
        mg.hostFaults = hfaults;
        mg.keepStages = a.verify;

        const vai::Checkpoint ckpt(a.ckpt);
        mg.load(ckpt, faults);
        const Geometry g = mg.geometry(H, W);
        printf("tokens %u: %ux%u -> %ux%u -> %ux%u (%u x %u patches)\n", cfg.numTokens(), H, W, g.rh, g.rw, g.h14(), g.w14(), g.ph,
               g.pw);

        auto t0 = std::chrono::steady_clock::now();
        Pointmap p = mg.infer(rgb, H, W);
        const double tFirst = msSince(t0), tBuild = mg.timings.build;
        Timings best = mg.timings;
        double bestTotal = 1e30;
        for (int r = 0; r < a.repeats; ++r)
        {
            t0 = std::chrono::steady_clock::now();
            p = mg.infer(rgb, H, W);
            const double total = msSince(t0);
            if (total < bestTotal)
                bestTotal = total, best = mg.timings;
        }


        Verifier v(a.caseDir, !a.fp32);
        const Limits& L = kLimits;
        auto failFast = [&] {
            if (!(a.verify && a.failFast && !v.passed()))
                return false;
            printf("\nVerification FAILED (stopped at the first failing stage)\n");
            return true;
        };
        const std::string rf = "ref/ref_moge.safetensors";
        const size_t N = g.tokens(), D = cfg.dim, HW = size_t(H) * W;

        if (a.verify)
        {
            const Stages& s = mg.stages;
            printf("\n=== Host: the encoder's input\n");
            v.check("bicubic antialiased resize", s.input.resized, v.load(rf, "image_resized"), L.host);
            v.check("normalized, bilinear antialiased to 14 k", s.input.image14, v.load(rf, "image_14"), L.host);
            v.check("pos_embed interpolated to the grid", s.pos, slice(v.load(rf, "pos_embed"), D, N * D), L.host);
            if (failFast())
                return 1;

            printf("\n=== DINOv2 ViT-L/14 (GPU)\n");
            for (auto& [j, t] : s.blocks)
                v.check(("block " + std::to_string(j) + " output").c_str(), toFloats(t), v.load(rf, "block" + std::to_string(j)),
                        L.dino);
            for (size_t i = 0; i < s.feats.size(); ++i)
                v.check(("tap " + std::to_string(i) + " (normed, cls dropped)").c_str(), toFloats(s.feats[i]),
                        v.load(rf, "feat" + std::to_string(i)), L.dino);
            if (failFast())
                return 1;

            printf("\n=== Head (GPU)\n");
            v.check("projections, summed [512, ph, pw]", toFloats(s.proj), v.load(rf, "head.proj"), L.head);
            for (size_t i = 0; i < s.ups.size(); ++i)
                v.check(("upsample block " + std::to_string(i)).c_str(), toFloats(s.ups[i]), v.load(rf, "head.up" + std::to_string(i)),
                        L.head);
            v.check("bilinear resize to the image size", toFloats(s.interp), v.load(rf, "head.interp"), L.head);
            const std::vector<float> raw = toFloats(s.headRaw);
            const size_t rhw = size_t(g.rh) * g.rw;
            v.check("points head (raw)", slice(raw, 0, 3 * rhw), v.load(rf, "head.points"), L.head);
            v.check("mask head (raw)", slice(raw, 3 * rhw, rhw), v.load(rf, "head.mask"), L.head);
            if (failFast())
                return 1;

            printf("\n=== forward(): at the input size\n");
            v.check("points (resized, exp remap)", p.rawPoints, v.load(rf, "out.points"), L.out);
            v.check("mask logits (resized)", p.maskLogits, v.load(rf, "out.mask"), L.out);
            if (failFast())
                return 1;

            printf("\n=== infer(): mask, focal and shift, points\n");
            {   // the solver alone, on the reference's own points and mask (host: exact path)
                const std::vector<float> rm = v.load(rf, "mask");
                std::vector<uint8_t> m8(rm.size());
                for (size_t i = 0; i < rm.size(); ++i)
                    m8[i] = rm[i] > 0.5f;
                const FocalShift fs = recoverFocalShift(v.load(rf, "out.points"), m8, H, W, hfaults.tightSolve ? 1e-12 : 1e-3);
                v.checkScalar("shift on the reference points (host)", fs.shift, v.load(rf, "shift")[0], 1e-6);
                v.checkScalar("focal on the reference points (host)", fs.focal, v.load(rf, "focal")[0], 1e-6);
            }
            v.checkMask("mask > 0.5", p.mask, v.load(rf, "mask"), v.lim(L.maskFlip));
            v.checkScalar("shift", p.fs.shift, v.load(rf, "shift")[0], v.lim(L.solve));
            v.checkScalar("focal", p.fs.focal, v.load(rf, "focal")[0], v.lim(L.solve));
            v.check("intrinsics", { p.intrinsics, p.intrinsics + 9 }, v.load(rf, "intrinsics"), v.lim(L.solve));
            {   // the points where both are finite (the mask check above covers the pattern)
                const std::vector<float> rp = v.load(rf, "points");
                std::vector<float> a1, b1;
                for (size_t i = 0; i < rp.size(); ++i)
                    if (std::isfinite(rp[i]) && std::isfinite(p.points[i]))
                        a1.push_back(p.points[i]), b1.push_back(rp[i]);
                v.check("points (+ shift; where both are in the mask)", a1, b1, v.lim(L.points));
            }
        }

        size_t on = 0;
        for (uint8_t m : p.mask)
            on += m;
        printf("\n=== Pointmap\n");
        printf("  mask        %zu of %zu pixels\n", on, HW);
        printf("  focal       %.7f   shift %.7f (LM info %d, %u low-res points)\n", p.fs.focal, p.fs.shift, p.fs.info, p.fs.valid);
        printf("  intrinsics  fx %.7f fy %.7f cx %.2f cy %.2f\n", p.intrinsics[0], p.intrinsics[4], p.intrinsics[2], p.intrinsics[5]);
        printf("\nTimings (%s, best of %d): build + load %.0f ms | first run %.1f ms | host in %.1f ms | GPU net %.1f ms | host out %.1f ms | total %.1f ms\n",
               a.fp32 ? "FP32" : "FP16", a.repeats, tBuild, tFirst, best.host, best.net, best.post, bestTotal);

        if (a.verify)
        {
            printf("\nVerification %s\n", v.passed() ? "PASSED" : "FAILED");
            return v.passed() ? 0 : 1;
        }
        return 0;
    }
    catch (const std::exception& e)
    {
        fprintf(stderr, "error: %s\n", e.what());
        return 2;
    }
}
