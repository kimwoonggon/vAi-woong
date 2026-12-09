/*=============================================================================
  Written by   (contributor)
  API          moge::Moge - MoGe v1 ViT-L, one RGB image to a pointmap, for the
               demo and an app alike:
                 Moge mg(ModelConfig::vitl(), vai::Dtype::Fp16);
                 mg.load(vai::Checkpoint("data/ckpts/moge-vitl"));
                 Pointmap p = mg.infer(rgb, H, W);   // rgb [3, H, W] in [0, 1]
               p.points [H, W, 3] is MoGeModel.infer(image, force_projection=False)'s
               "points" (inf outside the mask), p.intrinsics its normalized K.

               What runs where: the input resizes, the patch cut and the position
               table on the host; MogeNet (DINOv2-L and the conv head, to the head's
               output at the input size) on the GPU; the exp remap, the mask and the
               focal / shift fit back on the host (processing.h). A MogeNet is built
               for one input size (its shapes and resizes are fixed at construction);
               another size builds another and loads the weights into it again.
=============================================================================*/

#ifndef EXPERIMENTAL_MOGE_MOGE_H
#define EXPERIMENTAL_MOGE_MOGE_H

#include "meta-weights.h"
#include "net.h"
#include "processing.h"
#include "vai/engine/tensor.h"
#include "vai/engine/weights.h"
#include <chrono>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>


namespace model::experimental::moge {

// A tensor's values as floats, downloaded if they are on the GPU.
inline std::vector<float> toFloats(vai::Tensor tensor)
{
    const size_t n = tensor.numElements();
    if (tensor.dtype() == vai::Dtype::Fp32)
    {
        const float* values = tensor.getData<float>();
        return { values, values + n };
    }
    if (tensor.dtype() != vai::Dtype::Fp16)
        throw std::invalid_argument("toFloats: FP32 or FP16 only");
    const uint16_t* halves = tensor.getData<uint16_t>();
    std::vector<float> out(n);
    for (size_t i = 0; i < n; ++i)
    {
        const uint32_t exponent = (halves[i] >> 10) & 31, mantissa = halves[i] & 1023;
        float value;
        if (exponent == 31)
            value = mantissa ? NAN : INFINITY;
        else if (exponent == 0)
            value = std::ldexp(float(mantissa), -24);
        else
            value = std::ldexp(float(mantissa + 1024), int(exponent) - 25);
        out[i] = halves[i] >> 15 ? -value : value;
    }
    return out;
}

inline double msSince(std::chrono::steady_clock::time_point t0)
{
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

struct Timings
{
    double host = 0, net = 0, post = 0, build = 0;
};

// What the verification reads besides the result.
struct Stages
{
    EncoderInput input;
    std::vector<float> pos;   // [N, 1024]
    std::vector<std::pair<uint32_t, vai::Tensor>> blocks;
    std::vector<vai::Tensor> feats, ups;
    vai::Tensor proj, interp, headRaw, head;
};


class Moge
{
public:
    ModelConfig cfg;
    vai::Dtype dtype;         // activations
    vai::Dtype weightDtype;   // weights (load-time cast of the FP32 checkpoint)
    HostFaults hostFaults;
    bool keepStages = false;
    Stages stages;
    Timings timings;

private:
    vai::NeuralNetConfig netCfg_;
    std::vector<uint32_t> debugBlocks_;
    std::unique_ptr<MogeNet> net_;
    const vai::Checkpoint* ckpt_ = nullptr;
    meta::Faults faults_;
    meta::HostConstants hc_;

public:
    Moge(const ModelConfig& cfg, vai::Dtype weights, vai::Dtype activations, const std::vector<uint32_t>& debugBlocks = {})
    : cfg(cfg)
    , dtype(activations)
    , weightDtype(weights)
    , netCfg_{ .wDefaultDtype = weights, .oDefaultDtype = activations }
    , debugBlocks_(debugBlocks)
    {
    }

    // The checkpoint stays referenced: a new input size loads the weights again.
    void load(const vai::Checkpoint& ckpt, const meta::Faults& faults = {})
    {
        ckpt_ = &ckpt;
        faults_ = faults;
        net_.reset();
    }

    Geometry geometry(uint32_t H, uint32_t W) const { return Geometry::of(H, W, cfg.numTokens()); }

    MogeNet& net(const Geometry& g)
    {
        if (!ckpt_)
            throw std::logic_error("Moge: load() first");
        if (!net_ || !(net_->geo == g))
        {
            auto t0 = std::chrono::steady_clock::now();
            net_.reset();
            net_ = std::make_unique<MogeNet>(netCfg_, cfg, g, debugBlocks_);
            const meta::Loader ld(*ckpt_, weightDtype, faults_);
            hc_ = meta::loadNet(*net_, cfg, ld);
            timings.build = msSince(t0);
        }
        return *net_;
    }

    // rgb [3, H, W], values in [0, 1].
    Pointmap infer(const std::vector<float>& rgb, uint32_t H, uint32_t W)
    {
        if (rgb.size() != size_t(3) * H * W)
            throw std::invalid_argument("Moge::infer: rgb is not [3, H, W]");
        const Geometry g = geometry(H, W);
        MogeNet& n = net(g);

        auto t0 = std::chrono::steady_clock::now();
        EncoderInput in = encoderInput(rgb, cfg, g, hostFaults);
        std::vector<float> pos = interpolatePos(hc_.posGrid, cfg, g, hostFaults);
        const double aspect = hostFaults.uvSquare ? 1.0 : double(g.rw) / double(g.rh);
        auto uvTensor = [&](uint32_t h, uint32_t w) {
            return vai::Tensor({ 2, h, w }, dtype).setFloats(viewPlaneUv(w, h, aspect));
        };
        vai::TensorDict inputs = {
            { "inPatches", vai::Tensor({ g.tokens(), cfg.patchIn() }, vai::Dtype::Fp32).setFloats(in.patches) },
            { "inCls", vai::Tensor({ 1, cfg.dim }, dtype).setFloats(hc_.cls) },
            { "inPos", vai::Tensor({ g.tokens(), cfg.dim }, dtype).setFloats(pos) },
            { "inUvImg", uvTensor(g.rh, g.rw) },
        };
        for (size_t i = 0; i < cfg.upsample.size(); ++i)
            inputs.emplace("inUv" + std::to_string(i), uvTensor(g.ph << i, g.pw << i));
        timings.host = msSince(t0);

        t0 = std::chrono::steady_clock::now();
        vai::Tensor head;
        vai::TensorRefDict outs = { { "outHead", &head } };
        if (keepStages)
        {
            stages.blocks.clear();
            for (uint32_t j : debugBlocks_)
                stages.blocks.emplace_back(j, vai::Tensor{});
            for (auto& [j, t] : stages.blocks)
                outs.emplace("outBlock" + std::to_string(j), &t);
            stages.feats.assign(cfg.taps.size(), vai::Tensor{});
            for (size_t i = 0; i < stages.feats.size(); ++i)
                outs.emplace("outFeat" + std::to_string(i), &stages.feats[i]);
            stages.ups.assign(cfg.upsample.size(), vai::Tensor{});
            for (size_t i = 0; i < stages.ups.size(); ++i)
                outs.emplace("outUp" + std::to_string(i), &stages.ups[i]);
            outs.emplace("outProj", &stages.proj);
            outs.emplace("outInterp", &stages.interp);
            outs.emplace("outHeadRaw", &stages.headRaw);
        }
        n(std::move(inputs), std::move(outs));
        n.sync();
        const std::vector<float> h = toFloats(head);
        timings.net = msSince(t0);

        t0 = std::chrono::steady_clock::now();
        Pointmap p = finishPointmap(h, H, W, cfg, hostFaults);
        timings.post = msSince(t0);
        if (keepStages)
        {
            stages.input = std::move(in);
            stages.pos = std::move(pos);
            stages.head = head;
        }
        return p;
    }
};

}   // namespace model::experimental::moge

#endif   // EXPERIMENTAL_MOGE_MOGE_H
