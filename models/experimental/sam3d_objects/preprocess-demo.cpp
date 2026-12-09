/*=============================================================================
  Written by   (contributor)
  Demo         demo-sam3d-preprocess - SAM 3D Objects' front end on one object:
               the masked photo (00_input, RGBA uint8, the mask in alpha) through
               MoGe v1 ViT-L (GPU) and compute_pointmap to 01_pointmap, then the
               ss / slat preprocessors to 02_ss_input / 02_slat_input; per-stage
               timings. --out writes the three as safetensors (the goldens' keys
               and shapes), so demo-sam3d-objects can start from vAi's own input.

               demo-sam3d-preprocess [--case DIR] [--moge-ckpt DIR] [--fp32]
                                     [--verify] [--host-only] [--fail-fast] [--perturb NAME]
                                     [--out DIR] [--repeats N]

               --verify, in forward order: the preprocessing teacher forced on the
               golden 01_pointmap (exact tier), the intrinsics of compute_pointmap's
               external-pointmap branch (--host-only stops here), then MoGe's pointmap against 01 and the
               preprocessing from it against 02 (end to end). --perturb plants a
               fault the verification must catch: bbox-off-by-one, crop-pad-nan,
               bilinear-mask, object-scale, no-axis-flip.

               Tier   what it guards                               FP32      FP16
               EXACT  teacher forced on 01: images, masks, the     max |d| 0 (images, masks), scale /
                      crop box and the NaN pattern are data        shift rel 1e-7; pointmaps rel L2
                      movement, median picks and PyTorch's own     1e-6 (the 4x4 inverse and product:
                      float resize arithmetic                      a float rounding, 2.4e-7 measured)
               E2E    from vAi's MoGe: the pointmap, scale /       1e-4      2e-2 (rel L2 / rel)
                      shift and the normalized pointmaps follow
                      MoGe's own error (moge/verify.h); the images
                      and masks do not depend on it (exact tier)
                      NaN pattern (MoGe's mask flips), fraction    1e-4      5e-3
=============================================================================*/

#include "front-end.h"
#include "models/experimental/moge/moge.h"
#include "models/experimental/moge/verify.h"
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace pp = model::experimental::sam3d_objects::preprocess;
namespace mg = model::experimental::moge;
namespace fe = model::experimental::sam3d_objects::front_end;

namespace {

struct Args
{
    std::string mogeCkpt = "data/ckpts/moge-vitl";
    std::string caseDir = "data/verify/conformance/moge/shoe";
    std::string out;
    bool fp32 = false, verify = false, failFast = false, hostOnly = false;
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
        if (s == "--moge-ckpt")
            a.mogeCkpt = next();
        else if (s == "--case")
            a.caseDir = next();
        else if (s == "--out")
            a.out = next();
        else if (s == "--fp32")
            a.fp32 = true;
        else if (s == "--verify")
        {
            a.verify = true;
            if (i + 1 < argc && argv[i + 1][0] != '-')
                a.caseDir = next();
        }
        else if (s == "--host-only")
            a.hostOnly = true;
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

}   // namespace


int main(int argc, char** argv)
{
    setvbuf(stdout, nullptr, _IOLBF, 0);
    try
    {
        const Args a = parse(argc, argv);
        const vai::Dtype dt = a.fp32 ? vai::Dtype::Fp32 : vai::Dtype::Fp16;
        pp::Faults faults;
        if (!a.perturb.empty())
        {
            const std::string& p = a.perturb;
            if (p == "bbox-off-by-one") faults.bboxOffByOne = true;
            else if (p == "crop-pad-nan") faults.cropPadNaN = true;
            else if (p == "bilinear-mask") faults.bilinearMask = true;
            else if (p == "object-scale") faults.objectScale = true;
            else if (p == "no-axis-flip") faults.noAxisFlip = true;
            else throw std::invalid_argument("unknown --perturb " + p);
            printf("Perturbation: %s (the verification must fail)\n", p.c_str());
        }

        const pp::Rgba image = fe::loadRgbaSafetensors(a.caseDir + "/00_input.safetensors");
        const uint32_t H = image.H, W = image.W;
        const size_t HW = size_t(H) * W;
        const std::vector<float> planes = pp::toFloatPlanes(image);
        printf("SAM 3D Objects preprocessing, MoGe %s, case %s (%u x %u)\n", a.fp32 ? "FP32" : "FP16 (weights cast at load)",
               a.caseDir.c_str(), H, W);

        mg::Verifier v(a.caseDir, !a.fp32);
        const double fp = a.fp32 ? 1e-4 : 2e-2, patternLim = a.fp32 ? 1e-4 : 5e-3;
        auto failFast = [&] {
            if (!(a.verify && a.failFast && !v.passed()))
                return false;
            printf("\nVerification FAILED (stopped at the first failing stage)\n");
            return true;
        };
        const std::string g01 = "01_pointmap.safetensors", gss = "02_ss_input.safetensors", gsl = "02_slat_input.safetensors";

        // Inputs against 02 (ss and slat); tol: the pointmaps' rel L2 and NaN pattern fraction,
        // the scale / shift relative; images and masks always at the exact tier.
        auto check02 = [&](const pp::Inputs& in, double pmTol, double ssTol, double patTol, const char* tag) {
            const std::string t = std::string(" (") + tag + ")";
            v.checkMax(("image" + t).c_str(), in.image, v.load(gss, "image"), 0.0);
            v.checkMax(("mask" + t).c_str(), in.mask, v.load(gss, "mask"), 0.0);
            v.checkMax(("rgb_image" + t).c_str(), in.rgbImage, v.load(gss, "rgb_image"), 0.0);
            v.checkMax(("rgb_image_mask" + t).c_str(), in.rgbImageMask, v.load(gss, "rgb_image_mask"), 0.0);
            for (int k = 0; k < 3; ++k)
            {
                v.checkScalar(("pointmap_scale[" + std::to_string(k) + "]" + t).c_str(), in.norm.scale[k],
                              v.load(gss, "pointmap_scale")[k], ssTol);
                v.checkScalar(("pointmap_shift[" + std::to_string(k) + "]" + t).c_str(), in.norm.shift[k],
                              v.load(gss, "pointmap_shift")[k], ssTol);
            }
            const std::pair<const char*, const std::vector<float>*> pms[] = {
                { "pointmap", &in.pointmap }, { "rgb_pointmap", &in.rgbPointmap }, { "rgb_pointmap_unnorm", &in.rgbPointmapUnnorm } };
            for (auto [key, data] : pms)
            {
                const std::vector<float> g = v.load(gss, key);
                const mg::Stats s = mg::compare(*data, g, true);
                const double frac = double(s.patternDiff) / double(g.size());
                const bool ok = s.relL2 <= pmTol && frac <= patTol;
                v.verdict(ok, (std::string(key) + t).c_str());
                printf("rel L2 %.3e (limit %.0e)  max |d| %.3e  NaN pattern %zu differ (%.1e, limit %.0e)\n", s.relL2, pmTol,
                       s.maxDiff, s.patternDiff, frac, patTol);
            }
            for (const char* key : { "image", "mask", "rgb_image", "rgb_image_mask" })
            {
                const std::vector<float> ss = v.load(gss, key), sl = v.load(gsl, key);
                if (ss != sl)
                    throw std::runtime_error(std::string("the goldens' ss and slat ") + key + " differ: the port assumes them equal");
            }
        };

        // ------------------------------------------------------------ teacher forced on 01
        if (a.verify)
        {
            printf("\n=== Preprocessing, teacher forced on the golden 01_pointmap\n");
            const std::vector<float> gpm = v.load(g01, "pointmap");
            auto t0 = std::chrono::steady_clock::now();
            const pp::Inputs in = pp::preprocessImage(planes, H, W, gpm, faults);
            const double tPre = mg::msSince(t0);
            printf("  crop box (%lld, %lld) - (%lld, %lld), %.1f ms\n", (long long)in.box.x1, (long long)in.box.y1,
                   (long long)in.box.x2, (long long)in.box.y2, tPre);
            check02(in, 1e-6, 1e-7, 0.0, "from 01");
            v.checkMax("pts_color (image_to_float)", std::vector<float>(planes.begin(), planes.begin() + 3 * HW),
                       v.load(g01, "pts_color"), 0.0);
            if (v.has("ref/ref_preprocess.safetensors", "external.intrinsics"))
            {
                std::vector<float> hw3(3 * HW);
                for (size_t i = 0; i < HW; ++i)
                    for (int c = 0; c < 3; ++c)
                        hw3[i * 3 + c] = gpm[c * HW + i];
                const pp::PointmapDict d = pp::fromExternal(hw3, H, W, planes, H, W);
                v.checkMax("external pointmap: inferred intrinsics (abs)", { d.intrinsics.begin(), d.intrinsics.end() },
                           v.load("ref/ref_preprocess.safetensors", "external.intrinsics"), 1e-6);
                v.checkMax("external pointmap: passed through", d.pointmap, gpm, 0.0);
            }
        }
        if (failFast())
            return 1;
        if (a.hostOnly)
        {
            printf("\nVerification %s (host stages only)\n", v.passed() ? "PASSED" : "FAILED");
            return v.passed() ? 0 : 1;
        }

        // ------------------------------------------------------------ MoGe -> compute_pointmap
        mg::Moge moge(mg::ModelConfig::vitl(), dt, dt);
        const vai::Checkpoint ckpt(a.mogeCkpt);
        moge.load(ckpt);
        auto t0 = std::chrono::steady_clock::now();
        mg::Pointmap p = moge.infer(std::vector<float>(planes.begin(), planes.begin() + 3 * HW), H, W);
        const double tFirst = mg::msSince(t0);
        double tMoge = 1e30, tPoint = 0, tPre = 0;
        mg::Timings best = moge.timings;
        pp::PointmapDict d;
        pp::Inputs in;
        for (int r = 0; r < std::max(1, a.repeats); ++r)
        {
            t0 = std::chrono::steady_clock::now();
            p = moge.infer(std::vector<float>(planes.begin(), planes.begin() + 3 * HW), H, W);
            const double t = mg::msSince(t0);
            if (t < tMoge)
                tMoge = t, best = moge.timings;
            t0 = std::chrono::steady_clock::now();
            d = pp::fromMoge(p.points, p.intrinsics, planes, H, W, faults);
            tPoint = mg::msSince(t0);
            t0 = std::chrono::steady_clock::now();
            in = pp::preprocessImage(planes, H, W, d.pointmap, faults);
            tPre = mg::msSince(t0);
        }

        if (a.verify)
        {
            printf("\n=== compute_pointmap from vAi's MoGe, against 01_pointmap\n");
            const std::vector<float> gpm = v.load(g01, "pointmap");
            const mg::Stats s = mg::compare(d.pointmap, gpm, true);
            const double frac = double(s.patternDiff) / double(gpm.size());
            v.verdict(s.relL2 <= fp && frac <= patternLim, "pointmap");
            printf("rel L2 %.3e (limit %.0e)  max |d| %.3e  NaN pattern %zu differ (%.1e, limit %.0e)\n", s.relL2, fp, s.maxDiff,
                   s.patternDiff, frac, patternLim);
            v.check("intrinsics", { d.intrinsics.begin(), d.intrinsics.end() }, v.load(g01, "intrinsics"), fp);
            if (failFast())
                return 1;

            printf("\n=== Preprocessing from vAi's pointmap, against 02 (end to end)\n");
            check02(in, fp, fp, patternLim, "e2e");
        }

        printf("\n=== Front end\n");
        printf("  crop box    (%lld, %lld) - (%lld, %lld)\n", (long long)in.box.x1, (long long)in.box.y1, (long long)in.box.x2,
               (long long)in.box.y2);
        printf("  scale       %.7f   shift (%.7f, %.7f, %.7f)\n", in.norm.scale[0], in.norm.shift[0], in.norm.shift[1],
               in.norm.shift[2]);
        printf("\nTimings (MoGe %s, best of %d): MoGe first %.1f ms | MoGe %.1f ms (host in %.1f, GPU %.1f, host out %.1f) | "
               "compute_pointmap %.1f ms | preprocess %.1f ms\n",
               a.fp32 ? "FP32" : "FP16", std::max(1, a.repeats), tFirst, tMoge, best.host, best.net, best.post, tPoint, tPre);

        if (!a.out.empty())
        {
            fe::writeFrontEnd(a.out, d, in);
            printf("Wrote 01_pointmap, 02_ss_input, 02_slat_input to %s\n", a.out.c_str());
        }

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
