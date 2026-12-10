/*=============================================================================
  Written by   (contributor)
  Task         Renders 3D Gaussians (a standard 3DGS PLY, e.g. SAM 3D Objects'
               output) from N orbit cameras to PNGs, or times the renderer.
  Usage        demo-splat --ply <file.ply> [--views 8] [--size 512] [--out dir]
               demo-splat --synthetic 300000 [--views 8] ...
               demo-splat --bench          (300k and 800k synthetic, 512^2 and 1024^2)
  Options      --fov <deg, 40>  --elevation <deg, 20>  --distance <world units>
               --up y|z (z)  --bg r,g,b (1,1,1)  --capacity <pairs>  --rgb  --profile
=============================================================================*/

#include "net.h"
#include "processing.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "vai/utils/stb_image_write.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace splat = model::experimental::splat;

namespace {

struct Options
{
    std::string ply;
    uint32_t synthetic = 0;
    bool bench = false;
    uint32_t views = 8;
    uint32_t size = 512;
    std::string out = "splat-out";
    float fov = 40.0f;
    float elevation = 20.0f;
    float distance = 0.0f;   // 0: fit the bounding sphere
    uint32_t upAxis = 2;
    float bg[3] = { 1.0f, 1.0f, 1.0f };
    uint32_t capacity = 0;
    bool rgb = false;
    bool profile = false;   // per-node GPU timestamps (unreliable under MoltenVK)
};

void usage()
{
    std::fprintf(
        stderr,
        "usage: demo-splat (--ply FILE | --synthetic N | --bench) [--views K] [--size S] [--out DIR]\n"
        "                  [--fov DEG] [--elevation DEG] [--distance D] [--up y|z] [--bg r,g,b]\n"
        "                  [--capacity PAIRS] [--rgb] [--profile]\n");
}

bool parse(int argc, char** argv, Options& o)
{
    for (int i = 1; i < argc; ++i)
    {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc)
                throw std::runtime_error(a + " needs a value");
            return argv[++i];
        };
        if (a == "--ply")
            o.ply = next();
        else if (a == "--synthetic")
            o.synthetic = uint32_t(std::stoul(next()));
        else if (a == "--bench")
            o.bench = true;
        else if (a == "--views")
            o.views = uint32_t(std::stoul(next()));
        else if (a == "--size")
            o.size = uint32_t(std::stoul(next()));
        else if (a == "--out")
            o.out = next();
        else if (a == "--fov")
            o.fov = std::stof(next());
        else if (a == "--elevation")
            o.elevation = std::stof(next());
        else if (a == "--distance")
            o.distance = std::stof(next());
        else if (a == "--up")
            o.upAxis = next() == "y" ? 1u : 2u;
        else if (a == "--capacity")
            o.capacity = uint32_t(std::stoul(next()));
        else if (a == "--rgb")
            o.rgb = true;
        else if (a == "--profile")
            o.profile = true;
        else if (a == "--bg")
        {
            std::string v = next();
            if (std::sscanf(v.c_str(), "%f,%f,%f", &o.bg[0], &o.bg[1], &o.bg[2]) != 3)
                throw std::runtime_error("--bg takes r,g,b");
        }
        else
            return false;
    }
    return o.bench || !o.ply.empty() || o.synthetic > 0;
}

// The bounding box's centre and the distance that fits its half-diagonal in the view.
void frame(const splat::Gaussians& g, const Options& o, std::array<float, 3>& center, float& distance)
{
    std::array<float, 3> lo = { 1e30f, 1e30f, 1e30f }, hi = { -1e30f, -1e30f, -1e30f };
    for (uint32_t i = 0; i < g.count; ++i)
        for (int k = 0; k < 3; ++k)
        {
            lo[k] = std::min(lo[k], g.means[3 * size_t(i) + k]);
            hi[k] = std::max(hi[k], g.means[3 * size_t(i) + k]);
        }
    float r2 = 0.0f;
    for (int k = 0; k < 3; ++k)
    {
        center[k] = 0.5f * (lo[k] + hi[k]);
        r2 += 0.25f * (hi[k] - lo[k]) * (hi[k] - lo[k]);
    }
    const float half = 0.5f * o.fov * 3.14159265358979f / 180.0f;
    distance = o.distance > 0.0f ? o.distance : 1.05f * std::sqrt(r2) / std::sin(half);
}

splat::group::Renderer::Config rendererConfig(bool shColors, const Options& o, uint32_t size, uint32_t capacity)
{
    return {
        .width = size,
        .height = size,
        .shColors = shColors,
        .capacity = capacity,
        .bgR = o.bg[0],
        .bgG = o.bg[1],
        .bgB = o.bg[2]
    };
}

// The renderer's first `stages` nodes (1-3), wired as group::Renderer wires them;
// out0 is the last one's main output. --bench times them to split the frame.
struct StageNet : public vai::NeuralNet
{
    splat::node::Preprocess pre;
    std::optional<splat::node::Binning> bin;
    std::optional<splat::node::RadixSort> sort;

    StageNet(const vai::NeuralNetConfig& netCfg, const splat::group::Renderer::Config& c, uint32_t stages)
    : NeuralNet(netCfg)
    , pre({ .width = c.width, .height = c.height, .shColors = c.shColors })
    {
        for (auto name : { "means", "scales", "quats", "opacities", "colors", "camera" })
            input(name) - (name / pre);
        if (stages == 1)
        {
            pre / "tiles" - output("out0");
            return;
        }
        bin.emplace(splat::node::Binning::Config{ .width = c.width, .height = c.height, .capacity = c.capacity });
        pre / "geom" - "geom" / *bin;
        pre / "depth" - "depth" / *bin;
        pre / "tiles" - "tiles" / *bin;
        if (stages == 2)
        {
            *bin / "stats" - output("out0");
            return;
        }
        sort.emplace(splat::node::RadixSort::Config{ .keyBits = splat::group::Renderer::keyBits(c.width, c.height) });
        *bin / "keys" - "keys" / *sort;
        *bin / "values" - "values" / *sort;
        *bin / "stats" - "count" / *sort;
        *sort / "sorted_values" - output("out0");
    }
};

// One net per image size and capacity; inputs and outputs live with it. stages
// 4 is the whole renderer (splat::Net); 1-3 a StageNet.
struct Session
{
    std::unique_ptr<vai::NeuralNet> net;
    vai::Tensor means, scales, quats, opacities, colors, camera, image, stats;
    uint32_t size = 0;
    uint32_t stages = 4;

    Session(const splat::Gaussians& g, const Options& o, uint32_t size, uint32_t capacity, uint32_t stages = 4)
    : size(size)
    , stages(stages)
    {
        const vai::NeuralNetConfig netCfg{ .wDefaultDtype = vai::Dtype::Fp32, .oDefaultDtype = vai::Dtype::Fp32 };
        const auto cfg = rendererConfig(g.shColors, o, size, capacity);
        if (stages == 4)
        {
            auto full = std::make_unique<splat::Net>(netCfg, cfg);
            if (o.profile)
            {
                auto& r = full->renderer;
                r.preprocess.setProfileTag("Splat.Preprocess");
                r.binning.setProfileTag("Splat.Binning");
                r.sort.setProfileTag("Splat.RadixSort");
                r.rasterize.setProfileTag("Splat.Rasterize");
            }
            net = std::move(full);
        }
        else
            net = std::make_unique<StageNet>(netCfg, cfg, stages);

        means = vai::Tensor({ g.count, 3 });
        means.setFloats(g.means);
        scales = vai::Tensor({ g.count, 3 });
        scales.setFloats(g.scales);
        quats = vai::Tensor({ g.count, 4 });
        quats.setFloats(g.quats);
        opacities = vai::Tensor({ g.count });
        opacities.setFloats(g.opacities);
        colors = vai::Tensor({ g.count, 3 });
        colors.setFloats(g.colors);
        camera = vai::Tensor({ 20 });
    }

    void render(const splat::Camera& cam)
    {
        camera.setFloats(cam.data());
        vai::TensorDict inputs = {
            { "means", means },         { "scales", scales }, { "quats", quats },
            { "opacities", opacities }, { "colors", colors }, { "camera", camera }
        };
        if (stages == 4)
            (*net)(inputs, { { "out0", &image }, { "stats", &stats } });
        else
            (*net)(inputs, { { "out0", &image } });
    }

    // (pairs drawn, pairs needed)
    std::pair<uint32_t, uint32_t> pairs()
    {
        auto s = stats.getData<uint32_t>();
        return { s[0], s[1] };
    }
};

// Renders cam; when the pairs overflow the capacity, rebuilds the session larger and renders again.
void renderFitting(std::unique_ptr<Session>& s, const splat::Gaussians& g, const Options& o, const splat::Camera& cam)
{
    s->render(cam);
    auto [drawn, needed] = s->pairs();
    if (drawn < needed)
    {
        const uint32_t capacity = uint32_t(std::min<uint64_t>(uint64_t(needed) * 5 / 4, 0x3fffffffu));
        std::printf("  capacity %u < %u pairs: rebuilding with %u\n", drawn, needed, capacity);
        s = std::make_unique<Session>(g, o, s->size, capacity);
        s->render(cam);
    }
}

void writePng(const std::string& path, const float* rgba, uint32_t w, uint32_t h)
{
    std::vector<uint8_t> rgb(size_t(w) * h * 3);
    for (size_t i = 0; i < size_t(w) * h; ++i)
        for (int k = 0; k < 3; ++k)
            rgb[3 * i + k] = uint8_t(std::clamp(rgba[4 * i + k], 0.0f, 1.0f) * 255.0f + 0.5f);
    if (!stbi_write_png(path.c_str(), int(w), int(h), 3, rgb.data(), int(w * 3)))
        throw std::runtime_error("cannot write " + path);
}

void renderViews(const splat::Gaussians& g, const Options& o)
{
    std::array<float, 3> center;
    float distance;
    frame(g, o, center, distance);
    std::filesystem::create_directories(o.out);
    auto session = std::make_unique<Session>(g, o, o.size, o.capacity);
    for (uint32_t k = 0; k < o.views; ++k)
    {
        auto cam = splat::orbit(k, o.views, center, distance, o.elevation, o.upAxis, o.fov, o.size, o.size);
        renderFitting(session, g, o, cam);
        char name[64];
        std::snprintf(name, sizeof(name), "view_%03u.png", k);
        const std::string path = (std::filesystem::path(o.out) / name).string();
        writePng(path, session->image.getData<float>(), o.size, o.size);
        auto [drawn, needed] = session->pairs();
        std::printf("%s  (%u tile pairs)\n", path.c_str(), drawn);
    }
}

// Median wall time of one frame (render, then wait for it), over `frames` orbit views.
template <typename CameraAt>
double timeFrames(Session& s, uint32_t frames, CameraAt cameraAt)
{
    for (uint32_t k = 0; k < 3; ++k)   // warm-up
        s.render(cameraAt(k));
    s.net->sync();
    std::vector<double> ms;
    for (uint32_t k = 0; k < frames; ++k)
    {
        const auto start = std::chrono::steady_clock::now();
        s.render(cameraAt(k));
        s.net->sync();
        ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
    }
    std::nth_element(ms.begin(), ms.begin() + ms.size() / 2, ms.end());
    return ms[ms.size() / 2];
}

// 300k and 800k synthetic Gaussians at 512^2 and 1024^2: the whole frame, and
// the cumulative time through each stage (preprocess; + binning; + sort).
void bench(const Options& o)
{
    constexpr uint32_t frames = 24;
    std::printf(
        "median ms per frame over %u orbit views (upload of the 80-byte camera and the wait included)\n", frames);
    std::printf(
        "%-8s %-6s %10s %9s %9s %9s %9s %9s\n", "N", "size", "pairs", "frame", "preproc", "binning", "sort", "raster");
    for (uint32_t n : { 300000u, 800000u })
    {
        const auto g = splat::syntheticObject(n);
        std::array<float, 3> center;
        float distance;
        frame(g, o, center, distance);
        for (uint32_t size : { 512u, 1024u })
        {
            auto cameraAt = [&](uint32_t k) {
                return splat::orbit(k, frames, center, distance, o.elevation, o.upAxis, o.fov, size, size);
            };
            // Size the capacity over every view first, so no timed frame overflows.
            auto full = std::make_unique<Session>(g, o, size, o.capacity);
            uint32_t most = 0;
            for (uint32_t k = 0; k < frames; ++k)
            {
                renderFitting(full, g, o, cameraAt(k));
                most = std::max(most, full->pairs().second);
            }
            const uint32_t capacity = std::max(o.capacity, most);
            full = std::make_unique<Session>(g, o, size, capacity);
            const double total = timeFrames(*full, frames, cameraAt);
            if (o.profile)
                full->net->printProfile();

            double through[3];
            for (uint32_t stages = 1; stages <= 3; ++stages)
            {
                Session partial(g, o, size, capacity, stages);
                through[stages - 1] = timeFrames(partial, frames, cameraAt);
            }
            std::printf(
                "%-8u %-6u %10u %9.2f %9.2f %9.2f %9.2f %9.2f\n",
                n,
                size,
                most,
                total,
                through[0],
                through[1] - through[0],
                through[2] - through[1],
                total - through[2]);
        }
    }
}

}   // namespace

int main(int argc, char** argv)
{
    Options o;
    try
    {
        if (!parse(argc, argv, o))
        {
            usage();
            return 2;
        }
        if (o.bench)
        {
            bench(o);
            return 0;
        }
        splat::Gaussians g = o.ply.empty() ? splat::syntheticObject(o.synthetic) : splat::readPly(o.ply);
        if (o.rgb)
            g.shColors = false;
        std::printf("%u Gaussians (%s colors)\n", g.count, g.shColors ? "SH degree 0" : "RGB");
        renderViews(g, o);
    }
    catch (const std::exception& e)
    {
        std::fprintf(stderr, "demo-splat: %s\n", e.what());
        return 1;
    }
    return 0;
}
