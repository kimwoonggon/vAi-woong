/*=============================================================================
  Written by   (contributor)
  Demo         demo-sam3d-objects - SAM 3D Objects' geometry stage on one object:
               the SS input (image, mask, pointmap: crop and full, 02_ss_input) and
               the flow's noise (04_ss_noise) of a case folder, then the condition
               embedder, 25 Euler steps of the MoT flow with CFG (44 evaluations),
               ss_decoder, the voxels and the pose; per-stage timings.

               demo-sam3d-objects [--case DIR] [--ckpt DIR] [--fp32] [--verify]
                                  [--teacher-forced] [--fail-fast] [--perturb NAME]
                                  [--repeats N]

               --verify compares every stage with the case's goldens (verify.h);
               --perturb plants a fault the verification must catch: no-layerscale,
               idx-swap, swap-streams, unprotect, cfg, rescale, time-scale,
               temb-order, shuffle-axes.
=============================================================================*/

#include "sam3d.h"
#include "verify.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>
#if defined(_WIN32)
#include <windows.h>
#include <psapi.h>
#else
#include <sys/resource.h>
#endif

using namespace model::experimental::sam3d_objects;

namespace {

double peakResidentMiB()
{
#if defined(_WIN32)
    PROCESS_MEMORY_COUNTERS pmc{};
    GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc));
    return double(pmc.PeakWorkingSetSize) / (1024.0 * 1024.0);
#else
    rusage usage{};
    getrusage(RUSAGE_SELF, &usage);
#if defined(__APPLE__)
    return double(usage.ru_maxrss) / (1024.0 * 1024.0);
#else
    return double(usage.ru_maxrss) / 1024.0;
#endif
#endif
}

struct Args
{
    std::string ckpt = "data/ckpts/sam3d-objects";
    std::string caseDir = "data/verify/conformance/sam3d_objects/shoe";
    bool fp32 = false, verify = false, teacherForced = false, failFast = false;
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
        else if (s == "--teacher-forced")
            a.teacherForced = true;
        else if (s == "--perturb")
            a.perturb = next();
        else if (s == "--repeats")
            a.repeats = std::stoi(next());
        else
            throw std::invalid_argument("unknown argument " + s);
    }
    return a;
}

std::vector<float> loadKey(const std::string& file, const std::string& key)
{
    vai::SafetensorsParser p(file.c_str());
    const vai::Tensor t(p[key], vai::Dtype::Fp32);
    const float* v = static_cast<const float*>(t.hostData());
    return { v, v + t.numElements() };
}

SsInput loadInput(const std::string& dir)
{
    const std::string f = dir + "/02_ss_input.safetensors";
    SsInput in;
    in.image = loadKey(f, "image");
    in.rgbImage = loadKey(f, "rgb_image");
    in.mask = loadKey(f, "mask");
    in.rgbImageMask = loadKey(f, "rgb_image_mask");
    in.pointmap = loadKey(f, "pointmap");
    in.rgbPointmap = loadKey(f, "rgb_pointmap");
    const std::vector<float> sc = loadKey(f, "pointmap_scale"), sh = loadKey(f, "pointmap_shift");
    for (int i = 0; i < 3; ++i)
        in.pointmapScale[i] = sc[i], in.pointmapShift[i] = sh[i];
    return in;
}

Latents loadLatents(const std::string& file, const std::string& prefix)
{
    Latents x;
    x.shape = loadKey(file, prefix + "shape");
    x.rotation = loadKey(file, prefix + "6drotation_normalized");
    x.translation = loadKey(file, prefix + "translation");
    x.scale = loadKey(file, prefix + "scale");
    x.translationScale = loadKey(file, prefix + "translation_scale");
    return x;
}

std::vector<float> flatPose(const Latents& x)
{
    std::vector<float> v;
    for (uint32_t i = 0; i < 4; ++i)
        v.insert(v.end(), x.pose(i)->begin(), x.pose(i)->end());
    return v;
}

std::vector<float> slice(const std::vector<float>& v, size_t from, size_t count)
{
    return { v.begin() + from, v.begin() + from + count };
}

// vAi's DINO block rows (cls, patches, registers) in DINOv2's order (cls, registers, patches).
std::vector<float> dinoOrder(const std::vector<float>& t, uint32_t P, uint32_t R, uint32_t D)
{
    std::vector<float> out;
    out.reserve(t.size());
    out.insert(out.end(), t.begin(), t.begin() + D);
    out.insert(out.end(), t.begin() + size_t(1 + P) * D, t.begin() + size_t(1 + P + R) * D);
    out.insert(out.end(), t.begin() + D, t.begin() + size_t(1 + P) * D);
    return out;
}

const char* kGroupKeys[6] = { "image", "rgb_image", "mask", "rgb_image_mask", "pointmap", "rgb_pointmap" };

}   // namespace


int main(int argc, char** argv)
{
    setvbuf(stdout, nullptr, _IOLBF, 0);
    try
    {
        const Args a = parse(argc, argv);
        const vai::Dtype dt = a.fp32 ? vai::Dtype::Fp32 : vai::Dtype::Fp16;
        const ModelConfig cfg = ModelConfig::geometry();

        meta::Faults faults;
        bool unprotect = false;
        SamplerFaults sfaults;
        if (!a.perturb.empty())
        {
            const std::string& p = a.perturb;
            if (p == "no-layerscale") faults.noLayerScale = true;
            else if (p == "idx-swap") faults.swapGroups = true;
            else if (p == "swap-streams") faults.swapStreams = true;
            else if (p == "shuffle-axes") faults.shuffleAxes = true;
            else if (p == "unprotect") unprotect = true;
            else if (p == "cfg") sfaults.cfgStrength = 6.0f;   // w vc - (w - 1) vu
            else if (p == "rescale") sfaults.rescaleT = 1.0f;
            else if (p == "time-scale") sfaults.noTimeScale = true;
            else if (p == "temb-order") sfaults.sinFirst = true;
            else throw std::invalid_argument("unknown --perturb " + p);
            printf("Perturbation: %s (the verification must fail)\n", p.c_str());
        }

        printf("SAM 3D Objects geometry, %s, case %s\n", a.fp32 ? "FP32" : "FP16 (weights cast at load)", a.caseDir.c_str());
        const std::vector<uint32_t> dinoDebug = a.verify ? std::vector<uint32_t>{ 0, 11, 23 } : std::vector<uint32_t>{};
        const std::vector<uint32_t> flowDebug = a.verify ? std::vector<uint32_t>{ 0, 1, 11, 23 } : std::vector<uint32_t>{};
        Geometry g(cfg, dt, dt, unprotect, dinoDebug, flowDebug);
        g.samplerFaults = sfaults;
        g.keepStages = a.verify;

        auto t0 = std::chrono::steady_clock::now();
        g.load(vai::Checkpoint(a.ckpt), faults);
        const double tLoad = msSince(t0);

        const SsInput in = loadInput(a.caseDir);
        const Latents noise = loadLatents(a.caseDir + "/04_ss_noise.safetensors", "");
        Verifier v(a.caseDir, !a.fp32);
        const Limits& L = kLimits;
        const uint32_t D = cfg.dim, T = cfg.dinoTokens(), W = cfg.pointWindows();

        // --fail-fast: stop at the first stage that fails (the must-fail mutations)
        auto failFast = [&] {
            if (!(a.verify && a.failFast && !v.passed()))
                return false;
            printf("\nVerification FAILED (stopped at the first failing stage)\n");
            return true;
        };

        // ------------------------------------------------------------ condition
        g.setCondition(in);   // first call: uploads the weights too
        if (a.verify)
        {
            printf("\n=== Condition embedder (teacher forced on 02_ss_input)\n");
            const std::string rc = "ref/ref_cond.safetensors";
            const std::vector<float> dino = toFloats(g.stages.dino);
            for (int k = 0; k < 4; ++k)
                v.check(("DINOv2 x_norm " + std::string(kGroupKeys[k])).c_str(), slice(dino, size_t(k) * T * 1024, size_t(T) * 1024),
                        v.load(rc, std::string("raw.") + kGroupKeys[k]), L.dino);
            for (auto& [j, t] : g.stages.dinoBlocks)
            {
                const std::vector<float> all = toFloats(t);
                v.check(("DINOv2 block " + std::to_string(j) + " (image crop)").c_str(),
                        dinoOrder(slice(all, 0, size_t(T + cfg.registers) * 1024), cfg.patches(), cfg.registers, 1024),
                        v.load(rc, "dino_block" + std::to_string(j) + ".image"), L.dino);
            }
            const std::vector<float> pts = toFloats(g.stages.points);
            for (int k = 0; k < 2; ++k)
                v.check(("point patches " + std::string(kGroupKeys[4 + k])).c_str(), slice(pts, size_t(k) * W * 512, size_t(W) * 512),
                        v.load(rc, std::string("raw.") + kGroupKeys[4 + k]), L.points);
            const std::vector<float> condAll = toFloats(g.conditionTokens());
            size_t at = 0;
            for (int k = 0; k < 6; ++k)
            {
                const size_t n = size_t(k < 4 ? T : W) * D;
                v.check(("group " + std::string(kGroupKeys[k]) + " (+ idx_emb)").c_str(), slice(condAll, at, n),
                        v.load(rc, std::string("group.") + kGroupKeys[k]), L.cond);
                at += n;
            }
            v.check("condition tokens vs 03_ss_cond", condAll, v.load("03_ss_cond.safetensors", "tokens"), L.cond);
        }
        if (failFast())
            return 1;
        const double tCondFirst = g.timings.cond, tKvFirst = g.timings.kv;
        g.setCondition(in);   // timed with the weights resident
        printf("\nCondition embedder: %.1f ms (first, with upload %.1f), KV projection: %.1f ms (first %.1f)\n",
               g.timings.cond, tCondFirst, g.timings.kv, tKvFirst);

        // ------------------------------------------------------------ flow, teacher forced
        if (a.verify)
        {
            printf("\n=== MoT flow, one evaluation (teacher forced: golden condition 03, golden x_i)\n");
            vai::Tensor ownCond = g.conditionTokens();
            g.setConditionTokens(vai::Tensor({ cfg.condTokens(), D }, vai::Dtype::Fp32)
                                     .setFloats(v.load("03_ss_cond.safetensors", "tokens")));
            const std::string rf = "ref/ref_flow.safetensors";
            const std::string steps = a.caseDir + "/05_ss_steps.safetensors";
            const std::vector<double> ts = timeSchedule(cfg.steps, g.rescale());
            std::vector<uint32_t> idx;
            for (uint32_t i = 0; i < cfg.steps; ++i)
                if (a.teacherForced || v.has(rf, "step" + std::string(i < 10 ? "0" : "") + std::to_string(i) + ".vcond.shape"))
                    idx.push_back(i);
            for (uint32_t i : idx)
            {
                char tag[16];
                snprintf(tag, sizeof tag, "step%02u", i);
                const Latents x = i == 0 ? noise : loadLatents(steps, std::string(tag).replace(4, 2, (i - 1 < 10 ? "0" : "") + std::to_string(i - 1)) + ".");
                const bool haveRef = v.has(rf, std::string(tag) + ".vcond.shape");
                const Latents vc = g.velocity(x, ts[i], true);
                if (haveRef)
                {
                    const Latents rc = loadLatents(a.caseDir + "/" + rf, std::string(tag) + ".vcond.");
                    v.check((std::string(tag) + " v_cond shape").c_str(), vc.shape, rc.shape, L.velocity);
                    v.check((std::string(tag) + " v_cond pose").c_str(), flatPose(vc), flatPose(rc), L.velocity);
                    if (i == 0)
                    {
                        const std::vector<float> mod = toFloats(g.stages.mod);
                        std::vector<float> m0(mod.begin(), mod.begin() + 6 * D);
                        for (uint32_t j = 0; j < D; ++j)
                            m0[D + j] -= 1.0f, m0[4 * D + j] -= 1.0f;
                        v.check("step00 adaLN block 0", m0, v.load(rf, "step00.mod0"), L.velocity);
                        for (auto& [b, tp] : g.stages.flowBlocks)
                        {
                            v.check(("step00 block " + std::to_string(b) + " shape stream").c_str(), toFloats(tp.first),
                                    v.load(rf, "step00.block" + std::to_string(b) + ".shape"), L.block);
                            v.check(("step00 block " + std::to_string(b) + " pose stream").c_str(), toFloats(tp.second),
                                    v.load(rf, "step00.block" + std::to_string(b) + ".6drotation_normalized"), L.block);
                        }
                    }
                }
                Latents vg = vc;
                const bool useCfg = ts[i] * cfg.timeScale <= cfg.cfgIntervalHi;
                if (useCfg && g.cfgStrength() > 0)
                {
                    const Latents vu = g.velocity(x, ts[i], false);
                    if (haveRef && v.has(rf, std::string(tag) + ".vuncond.shape"))
                    {
                        const Latents ru = loadLatents(a.caseDir + "/" + rf, std::string(tag) + ".vuncond.");
                        v.check((std::string(tag) + " v_uncond shape").c_str(), vu.shape, ru.shape, L.velocity);
                        v.check((std::string(tag) + " v_uncond pose").c_str(), flatPose(vu), flatPose(ru), L.velocity);
                    }
                    guide(vg.shape, vu.shape, g.cfgStrength());
                    for (uint32_t k = 0; k < 4; ++k)
                        guide(*vg.pose(k), *vu.pose(k), g.cfgStrength());
                }
                Latents x1 = x;
                eulerStep(x1.shape, vg.shape, ts[i + 1] - ts[i]);
                for (uint32_t k = 0; k < 4; ++k)
                    eulerStep(*x1.pose(k), *vg.pose(k), ts[i + 1] - ts[i]);
                const Latents gx = loadLatents(steps, std::string(tag) + ".");
                // the step's increment x_{i+1} - x_i (dt v_guided), not x_{i+1}: x dominates the latter
                auto diff = [](std::vector<float> a, const std::vector<float>& b) {
                    for (size_t j = 0; j < a.size(); ++j)
                        a[j] -= b[j];
                    return a;
                };
                v.check((std::string(tag) + " Euler increment (shape)").c_str(), diff(x1.shape, x.shape),
                        diff(gx.shape, x.shape), L.update);
                v.check((std::string(tag) + " Euler increment (pose)").c_str(), diff(flatPose(x1), flatPose(x)),
                        diff(flatPose(gx), flatPose(x)), L.update);
            }
            g.setConditionTokens(ownCond);
        }
        if (failFast())
            return 1;

        // ------------------------------------------------------------ decoder, teacher forced
        if (a.verify)
        {
            printf("\n=== ss_decoder and pose (teacher forced: golden latent 06)\n");
            const Latents gl = loadLatents(a.caseDir + "/06_ss_latent.safetensors", "");
            const std::vector<float> logits = g.decodeLogits(gl.shape);
            const std::string rd = "ref/ref_decoder.safetensors";
            {   // the reference's [C, 16, 16, 16] against vAi's [16^3, C]
                const std::vector<float> in0 = toFloats(g.stages.decInput), mid = toFloats(g.stages.decMiddle);
                auto chw = [](const std::vector<float>& t, size_t N, size_t C) {
                    std::vector<float> o(t.size());
                    for (size_t n = 0; n < N; ++n)
                        for (size_t c = 0; c < C; ++c)
                            o[c * N + n] = t[n * C + c];
                    return o;
                };
                v.check("decoder input conv", chw(in0, 4096, 512), v.load(rd, "input_layer"), L.logits);
                v.check("decoder middle block", chw(mid, 4096, 512), v.load(rd, "middle_block"), L.logits);
            }
            v.check("occupancy logits vs 07", logits, v.load("07_ss_decoder.safetensors", "occupancy_logits"), L.logits);
            const std::vector<Coord> co = occupied(logits, cfg.decoderOut);
            std::vector<Coord> cp = pruneInterior(co, 1);
            downsampleCoords(cp);
            v.checkCoords("coords_original (argwhere)", co, v.loadInts("07_ss_decoder.safetensors", "coords_original"),
                          v.fp16() ? L.iou16 : L.iou32);
            v.checkCoords("coords (pruned)", cp, v.loadInts("07_ss_decoder.safetensors", "coords"), v.fp16() ? L.iou16 : L.iou32);
            const Pose gp = decodePose(gl, in.pointmapScale, in.pointmapShift, 1);
            const double pl = v.fp16() ? L.pose16 : L.pose32;
            v.checkMax("pose rotation (golden latent)", { gp.rotation.begin(), gp.rotation.end() }, v.load("08_pose.safetensors", "rotation"), pl);
            v.checkMax("pose translation (golden latent)", { gp.translation.begin(), gp.translation.end() }, v.load("08_pose.safetensors", "translation"), pl);
            v.checkMax("pose scale (golden latent)", { gp.scale.begin(), gp.scale.end() }, v.load("08_pose.safetensors", "scale"), pl);
        }
        if (failFast())
            return 1;

        // ------------------------------------------------------------ the whole flow
        Latents x;
        std::vector<std::pair<double, double>> trajErr;   // per step rel L2 (shape, pose)
        const std::string steps = a.caseDir + "/05_ss_steps.safetensors";
        for (int r = 0; r < a.repeats; ++r)
        {
            g.timings.evalCond = g.timings.evalUncond = 0;
            g.timings.condEvals = g.timings.uncondEvals = 0;
            trajErr.clear();
            if (a.verify)
                g.onStep = [&](uint32_t i, double, const Latents& xs) {
                    char tag[16];
                    snprintf(tag, sizeof tag, "step%02u.", i);
                    const Latents gx = loadLatents(steps, tag);
                    trajErr.emplace_back(compare(xs.shape, gx.shape).relL2, compare(flatPose(xs), flatPose(gx)).relL2);
                };
            x = g.sample(noise);
        }
        printf("\nSS flow: %u steps, %u + %u evaluations in %.1f ms; one evaluation: cond %.1f ms, zero condition %.1f ms\n",
               cfg.steps, g.timings.condEvals, g.timings.uncondEvals, g.timings.sample,
               g.timings.evalCond / std::max(1u, g.timings.condEvals), g.timings.evalUncond / std::max(1u, g.timings.uncondEvals));

        if (a.verify)
        {
            printf("\n=== MoT flow, free running from 04_ss_noise on vAi's own condition, against 05_ss_steps\n");
            const double lim = v.fp16() ? L.traj.fp16 : L.traj.fp32;
            double worst = 0;
            for (size_t i = 0; i < trajErr.size(); ++i)
            {
                printf("    step %02zu  rel L2 shape %.3e  pose %.3e\n", i, trajErr[i].first, trajErr[i].second);
                worst = std::max({ worst, trajErr[i].first, trajErr[i].second });
            }
            v.verdict(worst <= lim, "trajectory, worst step");
            printf("rel L2 %.3e (limit %.0e)\n", worst, lim);
            const Latents gl = loadLatents(a.caseDir + "/06_ss_latent.safetensors", "");
            v.check("final shape latent vs 06", x.shape, gl.shape, L.traj);
            v.check("final pose latents vs 06", flatPose(x), flatPose(gl), L.traj);
        }

        // ------------------------------------------------------------ decoder, voxels, pose
        const Structure s = g.decode(x, in);
        printf("\nss_decoder: %.1f ms, voxels + pose (host): %.1f ms\n", g.timings.decoder, g.timings.host);

        if (a.verify)
        {

            printf("\n=== End to end: voxels and pose from vAi's own latent\n");
            const double il = v.fp16() ? L.iouTraj16 : L.iouTraj32, ptl = v.fp16() ? L.poseTraj16 : L.poseTraj32;
            v.checkCoords("coords (pruned), end to end", s.coords, v.loadInts("07_ss_decoder.safetensors", "coords"), il);
            v.checkMax("pose rotation, end to end", { s.pose.rotation.begin(), s.pose.rotation.end() }, v.load("08_pose.safetensors", "rotation"), ptl);
            v.checkMax("pose translation, end to end", { s.pose.translation.begin(), s.pose.translation.end() }, v.load("08_pose.safetensors", "translation"), ptl);
            v.checkMax("pose scale, end to end", { s.pose.scale.begin(), s.pose.scale.end() }, v.load("08_pose.safetensors", "scale"), ptl);
        }

        // ------------------------------------------------------------ result
        uint64_t sum = 1469598103934665603ull;   // FNV-1a over the final latents' bits
        auto mix = [&](const std::vector<float>& t) {
            for (float f : t)
            {
                uint32_t u;
                std::memcpy(&u, &f, 4);
                sum = (sum ^ u) * 1099511628211ull;
            }
        };
        mix(x.shape);
        mix(flatPose(x));
        printf("\n=== Geometry\n");
        printf("  voxels      %zu occupied, %zu after pruning (downsample x%u)\n", s.coordsOriginal.size(), s.coords.size(),
               s.downsampleFactor);
        printf("  rotation    (%.6f, %.6f, %.6f, %.6f) wxyz\n", s.pose.rotation[0], s.pose.rotation[1], s.pose.rotation[2], s.pose.rotation[3]);
        printf("  translation (%.6f, %.6f, %.6f)\n", s.pose.translation[0], s.pose.translation[1], s.pose.translation[2]);
        printf("  scale       %.6f\n", s.pose.scale[0]);
        printf("  latents checksum %016llx\n", (unsigned long long)sum);

        printf("\nTimings (%s): load %.0f ms | condition %.1f ms | KV %.1f ms | eval cond %.1f ms, zero cond %.1f ms | 25 steps %.1f ms | ss_decoder %.1f ms\n",
               a.fp32 ? "FP32" : "FP16", tLoad, g.timings.cond, g.timings.kv,
               g.timings.evalCond / std::max(1u, g.timings.condEvals), g.timings.evalUncond / std::max(1u, g.timings.uncondEvals),
               g.timings.sample, g.timings.decoder);
        printf("Peak resident memory: %.0f MiB\n", peakResidentMiB());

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
