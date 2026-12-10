/*=============================================================================
  Written by   (contributor)
  Tool         sam3d-objects-run - SAM 3D Objects on one object for the desktop
               app: geometry, texture, Gaussians, a standard 3DGS PLY. No
               verification; progress lines in the app's protocol on stdout:

                 [vai3d] stage load
                 [vai3d] stage condition
                 [vai3d] shape i/N
                 [vai3d] texture i/N
                 [vai3d] stage gaussians
                 [vai3d] ply <path>
                 [vai3d] done {json: gaussians, voxels, seconds{...}, total_seconds,
                               pose{translation, rotation (wxyz), scale}, ...}
                 [vai3d] error <message>

               sam3d-objects-run --input DIR --out DIR [--ckpt DIR] [--fp32]
                                 [--ss-steps N] [--ss-shortcut] [--slat-steps N]
                                 [--seed S] [--case-noise] [--slat-noise FILE]
                                 [--compare FILE [--compare-voxels]]
                                 [--fast shape|texture|all [--fast-threshold X]
                                  [--fast-max-skips N]]

               --input holds 02_ss_input.safetensors (the SS input: image, mask,
               pointmaps, crop and full; the SLAT input's images are the same).
               --ss-steps (25) / --ss-shortcut: the geometry flow; the shortcut
               is the checkpoint's distilled mode (d = 1 / steps, no CFG, one
               evaluation a step), the app's default with 4 steps. --slat-steps
               (25; the app's default 12). Noise: a normal draw from --seed; with
               --case-noise the input folder's 04_ss_noise / 10_slat_noise (the
               latter mapped by voxel to the golden 07 voxels), or --slat-noise
               FILE ("noise" [1, N, 8], for N voxels exactly). --compare FILE: an
               official run's dump (the harness's step sweep: occ_logits, coords,
               pose.*, slat_feats, gs.*) of the same input and noise, compared
               stage by stage (rel L2 / IoU), for checking the step options;
               --compare-voxels runs the texture on the dump's voxels.
               --fast: some flow steps reuse the network's output (fast.h, after
               Fast-SAM3D); the summed relative change X (0.5) forces a computed
               step, at most N (1) skipped in a row. Off: the plain flows.
               Writes OUT/object.ply and OUT/result.json.
=============================================================================*/

#include "sam3d.h"
#include "texture.h"
#include "verify.h"
#include <algorithm>
#include <chrono>
#include <iterator>
#include <cstdio>
#include <filesystem>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace model::experimental::sam3d_objects;

namespace {

struct Args
{
    std::string input, out, ckpt = "data/ckpts/sam3d-objects";
    bool fp32 = false, shortcut = false, caseNoise = false, compareVoxels = false;
    uint32_t ssSteps = 25, slatSteps = 25, seed = 42;
    std::string slatNoise, compare;
    std::string fast;                 // "", "shape", "texture" or "all"
    double fastThreshold = 0.5;
    uint32_t fastMaxSkips = 1;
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
        if (s == "--input") a.input = next();
        else if (s == "--out") a.out = next();
        else if (s == "--ckpt") a.ckpt = next();
        else if (s == "--fp32") a.fp32 = true;
        else if (s == "--ss-steps") a.ssSteps = uint32_t(std::stoul(next()));
        else if (s == "--ss-shortcut") a.shortcut = true;
        else if (s == "--slat-steps") a.slatSteps = uint32_t(std::stoul(next()));
        else if (s == "--seed") a.seed = uint32_t(std::stoul(next()));
        else if (s == "--case-noise") a.caseNoise = true;
        else if (s == "--slat-noise") a.slatNoise = next();
        else if (s == "--compare") a.compare = next();
        else if (s == "--compare-voxels") a.compareVoxels = true;
        else if (s == "--fast") a.fast = next();
        else if (s == "--fast-threshold") a.fastThreshold = std::stod(next());
        else if (s == "--fast-max-skips") a.fastMaxSkips = uint32_t(std::stoul(next()));
        else throw std::invalid_argument("unknown argument " + s);
    }
    if (a.input.empty() || a.out.empty())
        throw std::invalid_argument("--input DIR and --out DIR are required");
    if (!a.fast.empty() && a.fast != "shape" && a.fast != "texture" && a.fast != "all")
        throw std::invalid_argument("--fast takes shape, texture or all");
    if (a.ssSteps == 0 || a.slatSteps == 0)
        throw std::invalid_argument("--ss-steps and --slat-steps must be >= 1");
    return a;
}

void say(const std::string& s)
{
    printf("[vai3d] %s\n", s.c_str());
    fflush(stdout);
}

std::vector<float> loadKey(const std::string& file, const std::string& key)
{
    vai::SafetensorsParser p(file.c_str());
    const vai::Tensor t(p[key], vai::Dtype::Fp32);
    const float* v = static_cast<const float*>(t.hostData());
    return { v, v + t.numElements() };
}

std::vector<int32_t> loadInts(const std::string& file, const std::string& key)
{
    vai::SafetensorsParser p(file.c_str());
    const vai::SafetensorRef ref = p[key];
    size_t n = 1;
    for (uint32_t d : ref.getShape())
        n *= d;
    std::vector<int32_t> v(n);
    if (ref.getDataType() == "I32")
        ref.readInto(v.data(), 0, n * sizeof(int32_t));
    else if (ref.getDataType() == "I64")
    {
        std::vector<int64_t> w(n);
        ref.readInto(w.data(), 0, n * sizeof(int64_t));
        std::copy(w.begin(), w.end(), v.begin());
    }
    else
        throw std::runtime_error(file + ": " + key + " is not an integer tensor");
    return v;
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

std::vector<float> normal(size_t n, std::mt19937& rng)
{
    PortableNormal nd(rng);   // the same noise for a seed on every platform
    std::vector<float> v(n);
    for (float& x : v)
        x = nd();
    return v;
}

std::vector<Coord> coordsOf(const std::vector<int32_t>& c4)
{
    std::vector<Coord> out;
    for (size_t i = 0; i + 3 < c4.size(); i += 4)
        out.push_back({ c4[i + 1], c4[i + 2], c4[i + 3] });
    return out;
}

double iou(std::vector<Coord> a, std::vector<Coord> b)
{
    std::sort(a.begin(), a.end());
    std::sort(b.begin(), b.end());
    std::vector<Coord> both;
    std::set_intersection(a.begin(), a.end(), b.begin(), b.end(), std::back_inserter(both));
    const size_t uni = a.size() + b.size() - both.size();
    return uni ? double(both.size()) / double(uni) : 1.0;
}

void report(const char* what, const std::vector<float>& a, const std::vector<float>& b)
{
    const Stats s = compare(a, b);
    printf("compare %-28s rel L2 %.3e  max |d| %.3e  cos %.7f\n", what, s.relL2, s.maxDiff, s.cosine);
}

std::string jnum(double v)
{
    char b[32];
    snprintf(b, sizeof b, "%.6g", v);
    return b;
}

}   // namespace


int main(int argc, char** argv)
{
    setvbuf(stdout, nullptr, _IOLBF, 0);
    try
    {
        const Args a = parse(argc, argv);
        const vai::Dtype dt = a.fp32 ? vai::Dtype::Fp32 : vai::Dtype::Fp16;
        std::filesystem::create_directories(a.out);
        const auto t0 = std::chrono::steady_clock::now();
        std::vector<std::pair<std::string, double>> secs;
        auto lap = [&](const char* k, std::chrono::steady_clock::time_point from) { secs.emplace_back(k, msSince(from) / 1000.0); };
        std::mt19937 rng(a.seed);
        const bool cmp = !a.compare.empty();

        say("stage load");
        const SsInput in = loadInput(a.input);
        const ModelConfig cfg = ModelConfig::geometry();
        std::vector<float> dinoHost;
        std::vector<uint32_t> dinoShape;
        Structure s;
        uint32_t shapeSkipped = 0, textureSkipped = 0;   // --fast: steps not evaluated
        double tLoad = 0;
        {   // geometry: its nets are released before the texture stage builds its own
            auto t1 = std::chrono::steady_clock::now();
            Geometry g(cfg, dt, dt);
            g.loadCondition(vai::Checkpoint(a.ckpt));
            tLoad += msSince(t1) / 1000.0;

            say("stage condition");
            t1 = std::chrono::steady_clock::now();
            g.setCondition(in);
            dinoHost = toFloats(g.dinoPrenorm());
            dinoShape = g.dinoPrenorm().shape();
            g.releaseCondition();
            lap("condition", t1);
            t1 = std::chrono::steady_clock::now();
            g.loadFlowAndDecoder(vai::Checkpoint(a.ckpt));   // after the condition's nets are gone
            tLoad += msSince(t1) / 1000.0;

            Latents noise;
            if (a.caseNoise)
            {
                const std::string f = a.input + "/04_ss_noise.safetensors";
                noise.shape = loadKey(f, "shape");
                noise.rotation = loadKey(f, "6drotation_normalized");
                noise.translation = loadKey(f, "translation");
                noise.scale = loadKey(f, "scale");
                noise.translationScale = loadKey(f, "translation_scale");
            }
            else
            {
                noise.shape = normal(size_t(cfg.shapeTokens) * cfg.shapeChannels, rng);
                for (uint32_t k = 0; k < 4; ++k)
                    *noise.pose(k) = normal(kPoseLen[k], rng);
            }
            g.onStep = [&](uint32_t i, double, const Latents&) {
                say("shape " + std::to_string(i + 1) + "/" + std::to_string(a.ssSteps));
            };
            t1 = std::chrono::steady_clock::now();
            g.fast = { .on = a.fast == "shape" || a.fast == "all", .threshold = a.fastThreshold, .maxSkips = a.fastMaxSkips };
            const Latents x = g.sample(noise, a.ssSteps, a.shortcut);
            shapeSkipped = g.fastSkipped;
            g.releaseFlow();
            s = g.decode(x, in);
            lap("shape", t1);
            if (cmp)
            {
                report("occupancy logits", s.logits, loadKey(a.compare, "occ_logits"));
                const std::vector<Coord> rc = coordsOf(loadInts(a.compare, "coords"));
                printf("compare %-28s IoU %.5f (%zu vs %zu)%s\n", "voxels", iou(s.coords, rc), s.coords.size(), rc.size(),
                       s.coords == rc ? ", identical" : "");
                report("pose translation", { s.pose.translation.begin(), s.pose.translation.end() }, loadKey(a.compare, "pose.translation"));
                report("pose rotation", { s.pose.rotation.begin(), s.pose.rotation.end() }, loadKey(a.compare, "pose.rotation"));
                report("pose scale", { s.pose.scale.begin(), s.pose.scale.end() }, loadKey(a.compare, "pose.scale"));
                if (a.compareVoxels)   // the texture on the dump's voxels: its stages compare even when ours differ
                    s.coords = rc;
            }
        }

        TextureConfig tcfg = TextureConfig::texture();
        Texture tx(tcfg, dt, dt);
        auto t1 = std::chrono::steady_clock::now();
        tx.load(vai::Checkpoint(a.ckpt));
        tLoad += msSince(t1) / 1000.0;
        t1 = std::chrono::steady_clock::now();
        tx.setCondition(vai::Tensor(std::vector<uint32_t>(dinoShape), dt).setFloats(std::move(dinoHost)));
        tx.setVoxels(s.coords);
        const uint32_t N = tx.voxels();
        std::vector<float> noise;
        if (!a.slatNoise.empty())
        {
            noise = loadKey(a.slatNoise, "noise");
            if (noise.size() != size_t(N) * tcfg.channels)
            {
                printf("--slat-noise holds %zu rows, the voxels are %u: drawn from --seed instead\n", noise.size() / tcfg.channels, N);
                noise = normal(size_t(N) * tcfg.channels, rng);
            }
        }
        else if (a.caseNoise)
            noiseForVoxels(s.coords, coordsOf(loadInts(a.input + "/07_ss_decoder.safetensors", "coords")),
                           loadKey(a.input + "/10_slat_noise.safetensors", "noise"), noise);
        else
            noise = normal(size_t(N) * tcfg.channels, rng);
        tx.onStep = [&](uint32_t i, double, const std::vector<float>&) {
            say("texture " + std::to_string(i + 1) + "/" + std::to_string(a.slatSteps));
        };
        tx.fast = { .on = a.fast == "texture" || a.fast == "all", .threshold = a.fastThreshold, .maxSkips = a.fastMaxSkips };
        const std::vector<float> latent = denormalizeSlat(tx.sample(noise, a.slatSteps));
        textureSkipped = tx.fastSkipped;
        lap("texture", t1);

        say("stage gaussians");
        t1 = std::chrono::steady_clock::now();
        const Gaussians gs = tx.decode(latent);
        const std::string ply = (std::filesystem::path(a.out) / "object.ply").string();
        writePly(ply, gs);
        lap("gaussians", t1);
        if (cmp)
        {
            const std::vector<Coord> rc = coordsOf(loadInts(a.compare, "coords"));
            if (s.coords == rc)
            {
                report("SLAT latent (de-normalized)", latent, loadKey(a.compare, "slat_feats"));
                report("Gaussians xyz", gs.xyz, loadKey(a.compare, "gs.xyz"));
                report("Gaussians features_dc", gs.dc, loadKey(a.compare, "gs.features_dc"));
                report("Gaussians scaling", gs.scaling, loadKey(a.compare, "gs.scaling"));
                report("Gaussians rotation", gs.rotation, loadKey(a.compare, "gs.rotation"));
                report("Gaussians opacity", gs.opacity, loadKey(a.compare, "gs.opacity"));
            }
            else
                printf("compare: voxels differ from the dump's; the texture is not compared\n");
        }
        say("ply " + ply);

        secs.insert(secs.begin(), { "load", tLoad });
        std::ostringstream j;
        j << "{\"ply\": \"" << ply << "\", \"gaussians\": " << gs.size() << ", \"voxels\": " << s.coords.size()
          << ", \"ss_steps\": " << a.ssSteps << ", \"ss_shortcut\": " << (a.shortcut ? "true" : "false")
          << ", \"slat_steps\": " << a.slatSteps << ", \"seed\": " << a.seed;
        if (!a.fast.empty())
            j << ", \"fast\": {\"mode\": \"" << a.fast << "\", \"threshold\": " << a.fastThreshold << ", \"max_skips\": "
              << a.fastMaxSkips << ", \"shape_skipped\": " << shapeSkipped << ", \"texture_skipped\": " << textureSkipped << "}";
        j << ", \"seconds\": {";
        for (size_t i = 0; i < secs.size(); ++i)
            j << (i ? ", " : "") << "\"" << secs[i].first << "\": " << jnum(secs[i].second);
        j << "}, \"total_seconds\": " << jnum(msSince(t0) / 1000.0) << ", \"pose\": {\"translation\": [";
        for (int k = 0; k < 3; ++k)
            j << (k ? ", " : "") << jnum(s.pose.translation[k]);
        j << "], \"rotation\": [";
        for (int k = 0; k < 4; ++k)
            j << (k ? ", " : "") << jnum(s.pose.rotation[k]);
        j << "], \"scale\": [";
        for (int k = 0; k < 3; ++k)
            j << (k ? ", " : "") << jnum(s.pose.scale[k]);
        j << "]}, \"backend\": \"vAi (Vulkan, " << (a.fp32 ? "FP32" : "FP16") << ")\"}";
        if (FILE* f = std::fopen((std::filesystem::path(a.out) / "result.json").string().c_str(), "w"))
        {
            std::fputs(j.str().c_str(), f);
            std::fclose(f);
        }
        say("done " + j.str());
        return 0;
    }
    catch (const std::exception& e)
    {
        std::string m = e.what();
        for (char& c : m)
            if (c == '\n')
                c = ' ';
        say("error " + m);
        return 1;
    }
}
