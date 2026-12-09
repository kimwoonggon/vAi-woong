/*=============================================================================
  Written by   (contributor)
  Tool         sam3d-preprocess-run - SAM 3D Objects' front end for the desktop
               app, no PyTorch: a photo and its object mask to the geometry
               stage's input, MoGe v1 ViT-L on the GPU and the official
               preprocessing on the host. It replaces the app's PyTorch job
               (tools/sam3d_preprocess_job.py) line for line:

                 [vai3d] stage depth
                 [vai3d] preprocessed <OUT/02_ss_input.safetensors> <seconds>
                 [vai3d] error <message>

               sam3d-preprocess-run --image FILE [--mask FILE] --out DIR
                                    [--moge-ckpt DIR] [--fp16]

               --image: PNG / JPEG, RGB or RGBA (--input is the same flag, the
               job's name for it). The object's mask is the alpha channel, or
               --mask FILE (one channel, or its alpha; values as they are, as
               merge_image_and_mask does). MoGe runs in FP32 by default (the job
               ran it in FP32; FP16 is ~1.7x faster and within the verified
               FP16 tier, with a few mask-edge flips). Writes OUT/01_pointmap,
               OUT/02_ss_input and OUT/02_slat_input; then
               sam3d-objects-run --input OUT --out ... runs the object.
=============================================================================*/

#include "front-end.h"
#include <chrono>
#include <cstdio>
#include <stdexcept>
#include <string>

namespace fe = model::experimental::sam3d_objects::front_end;

namespace {

struct Args
{
    std::string image, mask, out, mogeCkpt = "data/ckpts/moge-vitl";
    bool fp16 = false;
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
        if (s == "--image" || s == "--input") a.image = next();
        else if (s == "--mask") a.mask = next();
        else if (s == "--out") a.out = next();
        else if (s == "--moge-ckpt") a.mogeCkpt = next();
        else if (s == "--fp16") a.fp16 = true;
        else throw std::invalid_argument("unknown argument " + s);
    }
    if (a.image.empty() || a.out.empty())
        throw std::invalid_argument("--image FILE and --out DIR are required");
    return a;
}

void say(const std::string& s)
{
    printf("[vai3d] %s\n", s.c_str());
    fflush(stdout);
}

}   // namespace


int main(int argc, char** argv)
{
    setvbuf(stdout, nullptr, _IOLBF, 0);
    try
    {
        const auto t0 = std::chrono::steady_clock::now();
        const Args a = parse(argc, argv);
        const auto image = fe::loadRgbaImage(a.image, a.mask);
        say("stage depth");
        fe::FrontEnd front(a.fp16 ? vai::Dtype::Fp16 : vai::Dtype::Fp32);
        front.load(a.mogeCkpt);
        const fe::Result r = front.run(image);
        fe::writeFrontEnd(a.out, r.pointmap, r.inputs);
        const double total = model::experimental::moge::msSince(t0) / 1000.0;
        printf("MoGe %s %.2f s (GPU %.2f s) | compute_pointmap %.3f s | preprocess %.3f s | total %.2f s\n",
               a.fp16 ? "FP16" : "FP32", r.msMoge / 1000.0, front.moge.timings.net / 1000.0, r.msPointmap / 1000.0,
               r.msPreprocess / 1000.0, total);
        char secs[32];
        snprintf(secs, sizeof secs, "%.1f", total);
        say("preprocessed " + a.out + "/02_ss_input.safetensors " + secs);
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
