/*=============================================================================
  Written by   (contributor)
  API          sam3d_objects::Geometry - SAM 3D Objects' geometry stage, for the
               demo and an app alike:
                 Geometry g(ModelConfig::geometry(), vai::Dtype::Fp16);
                 g.load(vai::Checkpoint("data/ckpts/sam3d-objects"));
                 g.setCondition(ssInput);        // CondNet + KvNet, once per object
                 Latents x = g.sample(noise);    // 25 Euler steps, CFG 7 (44 evaluations)
                 Structure s = g.decode(x, ssInput);   // occupancy, voxels, pose
               or one evaluation of the flow (the verification's teacher forcing):
                 Latents v = g.velocity(x, t, true);   // conditional; false: zero condition

               The nets and what runs where:
                 CondNet   DINOv2 x 4 (one batch), PointPatchEmbed x 2, projections (GPU)
                 KvNet     the 48 cross-attentions' K / V of the condition (GPU, once)
                 FlowNet   one velocity of all latents; a second instance builds the
                           zero-condition pass and shares the first's weights (GPU)
                 DecoderNet  ss_decoder, 16^3 latent to 64^3 logits (GPU)
               The host keeps the sampler (schedule, timestep sinusoids, CFG, Euler),
               argwhere / pruning and the pose decoder (processing.h).
=============================================================================*/

#ifndef EXPERIMENTAL_SAM3D_OBJECTS_SAM3D_H
#define EXPERIMENTAL_SAM3D_OBJECTS_SAM3D_H

#include "fast.h"
#include "meta-weights.h"
#include "net.h"
#include "processing.h"
#include "vai/engine/tensor.h"
#include "vai/engine/weights.h"
#include "vai/utils/sparse-grid.h"
#include <chrono>
#include <cmath>
#include <cstdint>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>


namespace model::experimental::sam3d_objects {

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

inline vai::Tensor indexTensor(const std::vector<uint32_t>& idx, std::vector<uint32_t> shape)
{
    return vai::Tensor(std::move(shape), vai::Dtype::Fp32).setData(idx.data());
}

inline double msSince(std::chrono::steady_clock::time_point t0)
{
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

// Host-side deliberate faults (demo --perturb), next to the loader's (meta::Faults).
struct SamplerFaults
{
    float cfgStrength = -1.0f;   // >= 0: this strength instead of the model's
    float rescaleT = -1.0f;      // >= 0: this rescale instead of 3
    bool sinFirst = false;       // timestep embedding (sin, cos) instead of (cos, sin)
    bool noTimeScale = false;    // t into the embedder as in [0, 1], not x 1000
};

struct Structure
{
    std::vector<float> logits;          // [64^3] occupancy logits, raster
    std::vector<Coord> coordsOriginal;  // argwhere(logits > 0)
    std::vector<Coord> coords;          // pruned (and downsampled past 42000)
    uint32_t downsampleFactor = 1;
    Pose pose;
};

struct Timings
{
    double cond = 0, kv = 0, evalCond = 0, evalUncond = 0, sample = 0, decoder = 0, host = 0;
    uint32_t condEvals = 0, uncondEvals = 0;
};

// What the verification reads besides the stage outputs.
struct Stages
{
    vai::Tensor dino, points;   // [4, 1370, 1024], [2, 1024, 512]
    std::vector<std::pair<uint32_t, vai::Tensor>> dinoBlocks;
    std::vector<std::pair<uint32_t, std::pair<vai::Tensor, vai::Tensor>>> flowBlocks;   // shape, pose
    vai::Tensor mod;
    vai::Tensor decInput, decMiddle;
};


class Geometry
{
public:
    ModelConfig cfg;
    vai::Dtype dtype;          // activations
    vai::Dtype weightDtype;    // weights (load-time cast of the FP32 checkpoint)
    SamplerFaults samplerFaults;
    bool keepStages = false;
    Stages stages;
    Timings timings;
    // Called after every Euler step with (step, t, x after the step).
    std::function<void(uint32_t, double, const Latents&)> onStep;
    // Opt-in step reuse (fast.h); fastSkipped: the steps the last sample() did not evaluate.
    FastConfig fast;
    uint32_t fastSkipped = 0;

private:
    vai::NeuralNetConfig netCfg_;
    std::vector<uint32_t> dinoDebug_, flowDebug_;
    std::unique_ptr<CondNet> cond_;
    std::unique_ptr<KvNet> kv_;
    std::unique_ptr<FlowNet> flow_, flowUncond_;
    std::unique_ptr<DecoderNet> decoder_;
    meta::CondConstants condConst_;
    vai::Tensor condTokens_, dinoPrenorm_;
    std::vector<vai::Tensor> kvTensors_;   // K / V per block and stream, kvNames_ order
    std::vector<std::string> kvNames_;
    vai::Tensor nb16_, nb32_, nb64_, up32_, up64_;

public:
    Geometry(const ModelConfig& cfg, vai::Dtype weights, vai::Dtype activations, bool unprotect = false,
             const std::vector<uint32_t>& dinoDebug = {}, const std::vector<uint32_t>& flowDebug = {})
    : cfg(cfg)
    , dtype(activations)
    , weightDtype(weights)
    , netCfg_{ .wDefaultDtype = weights, .oDefaultDtype = activations }
    , dinoDebug_(dinoDebug)
    , flowDebug_(flowDebug)
    {
        cond_ = std::make_unique<CondNet>(netCfg_, cfg, dinoDebug);
        kv_ = std::make_unique<KvNet>(netCfg_, cfg);
        flow_ = std::make_unique<FlowNet>(netCfg_, cfg, false, flowDebug, unprotect);
        flowUncond_ = std::make_unique<FlowNet>(netCfg_, cfg, true, std::vector<uint32_t>{}, unprotect);
        decoder_ = std::make_unique<DecoderNet>(netCfg_, cfg);
        for (uint32_t b = 0; b < cfg.blocks; ++b)
            for (const char* s : { "s", "p" })
            {
                kvNames_.push_back("KV" + std::to_string(b) + s);
            }
        kvTensors_.resize(kvNames_.size());

        const uint32_t R = cfg.latentRes;
        nb16_ = indexTensor(vai::sparse::denseNeighbours(R, R, R, 3), { R * R * R, 27 });
        nb32_ = indexTensor(vai::sparse::denseNeighbours(2 * R, 2 * R, 2 * R, 3), { 8 * R * R * R, 27 });
        nb64_ = indexTensor(vai::sparse::denseNeighbours(4 * R, 4 * R, 4 * R, 3), { 64 * R * R * R, 27 });
        up32_ = indexTensor(vai::sparse::pixelShuffle3dIndex(R, R, R, 2), { 8 * R * R * R });
        up64_ = indexTensor(vai::sparse::pixelShuffle3dIndex(2 * R, 2 * R, 2 * R, 2), { 64 * R * R * R });
    }

    CondNet& condNet() { return *cond_; }
    FlowNet& flowNet() { return *flow_; }
    FlowNet& flowNetUncond() { return *flowUncond_; }
    DecoderNet& decoderNet() { return *decoder_; }

    void load(const vai::Checkpoint& ckpt, const meta::Faults& faults = {})
    {
        loadCondition(ckpt, faults);
        loadFlowAndDecoder(ckpt, faults);
    }

    // The two halves of load(): with releaseCondition() between them, the condition's
    // weights and activations are gone before the flow's weights arrive (a phone's peak).
    void loadCondition(const vai::Checkpoint& ckpt, const meta::Faults& faults = {})
    {
        const meta::Loader ld(ckpt, weightDtype, dtype, faults);
        condConst_ = meta::loadCond(*cond_, cfg, ld);
        meta::loadKv(*kv_, cfg, ld);
    }

    void loadFlowAndDecoder(const vai::Checkpoint& ckpt, const meta::Faults& faults = {})
    {
        const meta::Loader ld(ckpt, weightDtype, dtype, faults);
        meta::loadFlow(*flow_, cfg, ld);
        meta::shareFlow(*flowUncond_, *flow_, cfg, ld);
        meta::loadDecoder(*decoder_, cfg, ld);
    }

    // CondNet and (withKv) KvNet on one object's SS input. The texture stage's condition
    // input (dinoPrenorm()) comes along.
    void setCondition(const SsInput& in, bool withKv = true)
    {
        auto t0 = std::chrono::steady_clock::now();
        const vai::Tensor patches =
            vai::Tensor({ 4, cfg.patches(), cfg.patchIn() }, vai::Dtype::Fp32).setFloats(dinoPatches(in, cfg));
        const uint32_t rows = cfg.pointWindow * cfg.pointWindow + 1;
        const vai::Tensor points =
            vai::Tensor({ 2 * cfg.pointWindows(), rows, cfg.pointIn }, vai::Dtype::Fp32).setFloats(pointWindows(in, cfg));
        vai::TensorRefDict outs = { { "outCond", &condTokens_ }, { "outDinoPrenorm", &dinoPrenorm_ } };
        if (keepStages)
        {
            outs.emplace("outDino", &stages.dino);
            outs.emplace("outPoints", &stages.points);
            stages.dinoBlocks.clear();
            for (uint32_t j : dinoDebug_)
                stages.dinoBlocks.emplace_back(j, vai::Tensor{});
            for (auto& [j, t] : stages.dinoBlocks)
                outs.emplace("outDinoBlock" + std::to_string(j), &t);
        }
        (*cond_)({ { "inPatches", patches }, { "inCls", condConst_.cls }, { "inRegs", condConst_.regs },
                   { "inPoints", points } },
                 std::move(outs));
        cond_->sync();
        timings.cond = msSince(t0);
        if (withKv)
            setConditionTokens(condTokens_);
    }

    // DINOv2's last block on image / mask, crop / full [4, 1374, 1024] (cls, patches,
    // registers): the SLAT condition's input (the two stages' DINOv2 and images are equal).
    const vai::Tensor& dinoPrenorm() const { return dinoPrenorm_; }

    // KvNet on given condition tokens [7528, 1024] (e.g. the golden's).
    void setConditionTokens(vai::Tensor tokens)
    {
        auto t0 = std::chrono::steady_clock::now();
        condTokens_ = tokens;
        vai::TensorRefDict outs;
        for (size_t i = 0; i < kvNames_.size(); ++i)
            outs.emplace("out" + kvNames_[i], &kvTensors_[i]);
        (*kv_)({ { "inCond", tokens } }, std::move(outs));
        kv_->sync();
        timings.kv = msSince(t0);
    }

    const vai::Tensor& conditionTokens() const { return condTokens_; }

    // Frees the condition embedder and the KV projection (weights and activations) once
    // the condition's K / V are cached; the flow needs only those. setCondition and
    // setConditionTokens are unavailable after. Keeps a phone's peak memory down.
    void releaseCondition()
    {
        dinoPrenorm_ = {};
        releaseNet(cond_);
        releaseNet(kv_);
    }

    // Frees the flow (both nets and the cached K / V) after sampling; decode needs only
    // the decoder.
    void releaseFlow()
    {
        kvTensors_.clear();
        condTokens_ = {};
        releaseNet(flowUncond_);
        releaseNet(flow_);
    }

    // Destroys a net and frees its pool's idle buffers: tensors the net output keep its
    // pool alive (and with it every buffer the net returned to it, weights included).
    template <typename Net>
    static void releaseNet(std::unique_ptr<Net>& net)
    {
        if (!net)
            return;
        std::shared_ptr<vai::BufferPool> pool = net->bufferPool().shared_from_this();
        net.reset();
        pool->trim();
    }

    // One velocity of every latent at time t (in [0, 1]); cond false: the zero condition.
    Latents velocity(const Latents& x, double t, bool cond, double d = 0.0)
    {
        auto t0 = std::chrono::steady_clock::now();
        const float scale = samplerFaults.noTimeScale ? 1.0f : cfg.timeScale;
        vai::TensorDict in = {
            { "inShape", vai::Tensor({ cfg.shapeTokens, cfg.shapeChannels }, vai::Dtype::Fp32).setFloats(x.shape) },
            { "inPose", vai::Tensor({ cfg.poseTokens, cfg.poseIn }, vai::Dtype::Fp32).setFloats(packPose(x, cfg.poseIn)) },
            { "inTFreq", vai::Tensor({ 1, cfg.freqDim }, vai::Dtype::Fp32)
                             .setFloats(timestepFreq(float(t * scale), cfg.freqDim, samplerFaults.sinFirst)) },
            { "inDFreq", vai::Tensor({ 1, cfg.freqDim }, vai::Dtype::Fp32)
                             .setFloats(timestepFreq(float(d * scale), cfg.freqDim, samplerFaults.sinFirst)) },
        };
        vai::Tensor shape, pose;
        vai::TensorRefDict outs = { { "outShape", &shape }, { "outPose", &pose } };
        FlowNet& net = cond ? *flow_ : *flowUncond_;
        if (cond)
        {
            for (size_t i = 0; i < kvNames_.size(); ++i)
                in.emplace("in" + kvNames_[i], kvTensors_[i]);
            if (keepStages)
            {
                outs.emplace("outMod", &stages.mod);
                stages.flowBlocks.clear();
                for (uint32_t b : flowDebug_)
                    stages.flowBlocks.emplace_back(b, std::pair<vai::Tensor, vai::Tensor>{});
                for (auto& [b, tp] : stages.flowBlocks)
                {
                    outs.emplace("outShape" + std::to_string(b), &tp.first);
                    outs.emplace("outPose" + std::to_string(b), &tp.second);
                }
            }
        }
        net(std::move(in), std::move(outs));
        net.sync();
        Latents v;
        v.shape = toFloats(shape);
        unpackPose(toFloats(pose), v, cfg.poseIn);
        (cond ? timings.evalCond : timings.evalUncond) += msSince(t0);
        ++(cond ? timings.condEvals : timings.uncondEvals);
        return v;
    }

    float cfgStrength() const { return samplerFaults.cfgStrength >= 0 ? samplerFaults.cfgStrength : cfg.cfgStrength; }
    double rescale() const { return samplerFaults.rescaleT >= 0 ? samplerFaults.rescaleT : cfg.rescaleT; }

    // The guided velocity at x, time t (CFG where t * 1000 is in [0, 500]). d: the shortcut
    // step size (0: the plain flow); the shortcut (distilled) mode runs without CFG.
    Latents guidedVelocity(const Latents& x, double t, double d = 0.0)
    {
        Latents v = velocity(x, t, true, d);
        const float w = d > 0.0 ? 0.0f : cfgStrength();
        if (w > 0 && t * cfg.timeScale >= 0.0 && t * cfg.timeScale <= cfg.cfgIntervalHi)
        {
            const Latents u = velocity(x, t, false, d);
            guide(v.shape, u.shape, w);
            for (uint32_t i = 0; i < 4; ++i)
                guide(*v.pose(i), *u.pose(i), w);
        }
        return v;
    }

    // One Euler step from x at step i of the schedule ts (d: see guidedVelocity).
    void step(Latents& x, uint32_t i, const std::vector<double>& ts, double d = 0.0)
    {
        const Latents v = guidedVelocity(x, ts[i], d);
        const double dt = ts[i + 1] - ts[i];
        eulerStep(x.shape, v.shape, dt);
        for (uint32_t k = 0; k < 4; ++k)
            eulerStep(*x.pose(k), *v.pose(k), dt);
    }

    // The whole flow from the noise: steps Euler steps (0: the model's 25) on the rescaled
    // schedule. shortcut: the checkpoint's distilled mode, as the official
    // sample_sparse_structure(use_distillation=True): d = 1 / steps into the d embedder,
    // no CFG (one evaluation a step).
    Latents sample(Latents x, uint32_t steps = 0, bool shortcut = false)
    {
        auto t0 = std::chrono::steady_clock::now();
        const uint32_t n = steps ? steps : cfg.steps;
        const std::vector<double> ts = timeSchedule(n, rescale());
        const double d = shortcut ? 1.0 / n : 0.0;
        StepCache cache(fast);
        const size_t nShape = x.shape.size();
        auto pack = [&](const Latents& v) {
            std::vector<float> f(v.shape);
            for (uint32_t k = 0; k < 4; ++k)
                f.insert(f.end(), v.pose(k)->begin(), v.pose(k)->end());
            return f;
        };
        for (uint32_t i = 0; i < n; ++i)
        {
            if (!fast.on)
                step(x, i, ts, d);
            else
            {
                const double t = ts[i], dt = ts[i + 1] - ts[i];
                const bool cfgNow = d <= 0.0 && cfgStrength() > 0 && t * cfg.timeScale <= cfg.cfgIntervalHi;
                Latents v;
                if (cache.maySkip(i, n, t, dt, cfgNow))
                {
                    // The shape tokens on the line, the layout (pose) tokens blended (Eq. 2, 4).
                    const std::vector<float> f = cache.extrapolate(t, nShape, SIZE_MAX);
                    v.shape.assign(f.begin(), f.begin() + long(nShape));
                    size_t o = nShape;
                    for (uint32_t k = 0; k < 4; ++k)
                    {
                        v.pose(k)->assign(f.begin() + long(o), f.begin() + long(o + x.pose(k)->size()));
                        o += x.pose(k)->size();
                    }
                }
                else
                {
                    v = guidedVelocity(x, t, d);
                    cache.computed(t, pack(v), cfgNow);
                }
                eulerStep(x.shape, v.shape, dt);
                for (uint32_t k = 0; k < 4; ++k)
                    eulerStep(*x.pose(k), *v.pose(k), dt);
            }
            if (onStep)
                onStep(i, ts[i], x);
        }
        fastSkipped = cache.skipped();
        timings.sample = msSince(t0);
        return x;
    }

    // ss_decoder, voxels and pose.
    Structure decode(const Latents& x, const SsInput& in)
    {
        Structure s;
        s.logits = decodeLogits(x.shape);
        auto t0 = std::chrono::steady_clock::now();
        s.coordsOriginal = occupied(s.logits, cfg.decoderOut);
        s.coords = pruneInterior(s.coordsOriginal, 1);
        s.downsampleFactor = downsampleCoords(s.coords);
        s.pose = decodePose(x, in.pointmapScale, in.pointmapShift, s.downsampleFactor);
        timings.host = msSince(t0);
        return s;
    }

    std::vector<float> decodeLogits(const std::vector<float>& shapeLatent)
    {
        auto t0 = std::chrono::steady_clock::now();
        vai::Tensor logits;
        vai::TensorRefDict outs = { { "outLogits", &logits } };
        if (keepStages)
        {
            outs.emplace("outInput", &stages.decInput);
            outs.emplace("outMiddle", &stages.decMiddle);
        }
        (*decoder_)({ { "inLatent", vai::Tensor({ cfg.shapeTokens, cfg.shapeChannels }, vai::Dtype::Fp32).setFloats(shapeLatent) },
                      { "inNb16", nb16_ }, { "inNb32", nb32_ }, { "inNb64", nb64_ }, { "inUp32", up32_ }, { "inUp64", up64_ } },
                    std::move(outs));
        decoder_->sync();
        std::vector<float> out = toFloats(logits);
        timings.decoder = msSince(t0);
        return out;
    }
};

}   // namespace model::experimental::sam3d_objects

#endif   // EXPERIMENTAL_SAM3D_OBJECTS_SAM3D_H
