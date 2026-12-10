/*=============================================================================
  Written by   (contributor)
  API          sam3d_objects::Texture - SAM 3D Objects' texture stage, the geometry
               stage's voxels to Gaussians:
                 Texture t(TextureConfig::texture(), vai::Dtype::Fp16, vai::Dtype::Fp16);
                 t.load(vai::Checkpoint("data/ckpts/sam3d-objects"));
                 t.setCondition(dinoPrenorm);    // Geometry::dinoPrenorm(): SlatCondNet + SlatKvNet
                 t.setVoxels(structure.coords);  // the index tables, once per voxel set
                 std::vector<float> x = t.sample(noise);         // 25 Euler steps, CFG 1
                 Gaussians g = t.decode(denormalizeSlat(x));     // slat_decoder_gs
               or one evaluation (the verification's teacher forcing):
                 std::vector<float> v = t.velocity(x, tStep, true);

               The nets and what runs where:
                 SlatCondNet  LN + projections + group embeddings (GPU)
                 SlatKvNet    the 24 cross-attentions' K / V (GPU, once per object)
                 SlatFlowNet  one velocity of every voxel's latent; a second instance
                              builds the zero-condition pass, sharing the weights (GPU)
                 GsDecoderNet slat_decoder_gs (GPU)
               The host keeps the sampler (schedule, CFG, Euler), the voxel set's index
               tables, the position embeddings and the Gaussian activations
               (processing-texture.h).
=============================================================================*/

#ifndef EXPERIMENTAL_SAM3D_OBJECTS_TEXTURE_H
#define EXPERIMENTAL_SAM3D_OBJECTS_TEXTURE_H

#include "meta-weights-texture.h"
#include "net-texture.h"
#include "processing-texture.h"
#include "sam3d.h"
#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>


namespace model::experimental::sam3d_objects {

// Host-side deliberate faults of the texture stage (demo --perturb).
struct TextureSamplerFaults
{
    float cfgStrength = -1.0f;   // >= 0: this strength instead of the model's
    bool noPosition = false;     // the flow's absolute position embedding left out
    bool unshifted = false;      // the decoder's odd blocks without the window shift
    bool plainMean = false;      // the 2x pooling as a plain mean (not torch's sum / (n + 1))
};

struct TextureTimings
{
    double cond = 0, kv = 0, tables = 0, evalCond = 0, evalUncond = 0, sample = 0, decoder = 0, activate = 0;
    uint32_t condEvals = 0, uncondEvals = 0;
};

struct TextureStages
{
    vai::Tensor in0, in1, out0, out1;
    std::vector<std::pair<uint32_t, vai::Tensor>> blocks;
    vai::Tensor decInput;
    std::vector<std::pair<uint32_t, vai::Tensor>> decBlocks;
    std::vector<float> raw;   // the decoder's raw output [N, G * 14]
};


class Texture
{
public:
    TextureConfig cfg;
    vai::Dtype dtype, weightDtype;
    TextureSamplerFaults samplerFaults;
    GaussianFaults gaussianFaults;
    bool keepStages = false;
    TextureStages stages;
    TextureTimings timings;
    std::function<void(uint32_t, double, const std::vector<float>&)> onStep;
    // Opt-in step reuse (fast.h); fastSkipped: the steps the last sample() did not evaluate.
    FastConfig fast;
    uint32_t fastSkipped = 0;

private:
    vai::NeuralNetConfig netCfg_;
    std::vector<uint32_t> flowDebug_, decDebug_;
    std::unique_ptr<SlatCondNet> cond_;
    std::unique_ptr<SlatKvNet> kv_;
    std::unique_ptr<SlatFlowNet> flow_, flowUncond_;
    std::unique_ptr<GsDecoderNet> decoder_;
    std::vector<float> perturbation_;
    vai::Tensor condTokens_;
    std::vector<vai::Tensor> kvTensors_;
    VoxelTables tables_;
    vai::Tensor nbFine_, nbCoarse_, pool_, parent_, posCoarse_, posFine_, win0_, win1_;

public:
    Texture(const TextureConfig& cfg, vai::Dtype weights, vai::Dtype activations,
            const std::vector<uint32_t>& flowDebug = {}, const std::vector<uint32_t>& decDebug = {})
    : cfg(cfg)
    , dtype(activations)
    , weightDtype(weights)
    , netCfg_{ .wDefaultDtype = weights, .oDefaultDtype = activations }
    , flowDebug_(flowDebug)
    , decDebug_(decDebug)
    {
        cond_ = std::make_unique<SlatCondNet>(netCfg_, cfg);
        kv_ = std::make_unique<SlatKvNet>(netCfg_, cfg);
        flow_ = std::make_unique<SlatFlowNet>(netCfg_, cfg, false, flowDebug);
        flowUncond_ = std::make_unique<SlatFlowNet>(netCfg_, cfg, true);
        decoder_ = std::make_unique<GsDecoderNet>(netCfg_, cfg, decDebug);
        kvTensors_.resize(cfg.blocks);
    }

    // decoder: "slat_decoder_gs" (32 Gaussians per voxel, the pipeline's output) or
    // "slat_decoder_gs_4" (cfg.gaussians must be 4).
    void load(const vai::Checkpoint& ckpt, const meta::TextureFaults& faults = {},
              const std::string& decoder = "slat_decoder_gs")
    {
        const meta::Loader ld(ckpt, weightDtype, dtype);
        meta::loadSlatCond(*cond_, cfg, ld, faults);
        meta::loadSlatKv(*kv_, cfg, ld);
        meta::loadSlatFlow(*flow_, cfg, ld, faults);
        meta::shareSlatFlow(*flowUncond_, *flow_, cfg, ld);
        perturbation_ = meta::loadGsDecoder(*decoder_, cfg, ld, decoder);
        if (samplerFaults.plainMean)
            for (SlatFlowNet* f : { flow_.get(), flowUncond_.get() })
                f->in1.pool->config_.includeSelf = false;
    }

    // SlatCondNet on the geometry stage's DINOv2 features [4, 1374, 1024], then SlatKvNet.
    void setCondition(vai::Tensor dinoPrenorm)
    {
        auto t0 = std::chrono::steady_clock::now();
        (*cond_)({ { "inDino", dinoPrenorm } }, { { "outCond", &condTokens_ } });
        cond_->sync();
        timings.cond = msSince(t0);
        setConditionTokens(condTokens_);
    }

    // SlatKvNet on given condition tokens [5496, 1024] (e.g. the golden's).
    void setConditionTokens(vai::Tensor tokens)
    {
        auto t0 = std::chrono::steady_clock::now();
        condTokens_ = tokens;
        vai::TensorRefDict outs;
        for (uint32_t b = 0; b < cfg.blocks; ++b)
            outs.emplace("outKV" + std::to_string(b), &kvTensors_[b]);
        (*kv_)({ { "inCond", tokens } }, std::move(outs));
        kv_->sync();
        timings.kv = msSince(t0);
    }

    const vai::Tensor& conditionTokens() const { return condTokens_; }

    // The voxel set (the geometry stage's coords, 64^3): index tables and positions.
    void setVoxels(const std::vector<Coord>& coords)
    {
        auto t0 = std::chrono::steady_clock::now();
        tables_ = voxelTables(coords, cfg, samplerFaults.unshifted);
        const uint32_t N = uint32_t(coords.size()), M = uint32_t(tables_.coarse.size());
        nbFine_ = indexTensor(tables_.nbFine, { N, 27 });
        nbCoarse_ = indexTensor(tables_.nbCoarse, { M, 27 });
        pool_ = indexTensor(tables_.pool, { uint32_t(tables_.pool.size()) });
        parent_ = indexTensor(tables_.parent, { N });
        win0_ = indexTensor(tables_.win0, { uint32_t(tables_.win0.size()) });
        win1_ = indexTensor(tables_.win1, { uint32_t(tables_.win1.size()) });
        std::vector<float> pc = absolutePosition(tables_.coarse, cfg.dim);
        if (samplerFaults.noPosition)
            std::fill(pc.begin(), pc.end(), 0.0f);
        posCoarse_ = vai::Tensor({ M, cfg.dim }, dtype).setFloats(std::move(pc));
        posFine_ = vai::Tensor({ N, cfg.decDim }, dtype).setFloats(absolutePosition(coords, cfg.decDim));
        timings.tables = msSince(t0);
    }

    const VoxelTables& tables() const { return tables_; }
    uint32_t voxels() const { return uint32_t(tables_.fine.size()); }

    // One velocity of every voxel's latent [N, 8] at time t (in [0, 1]); cond false: the
    // zero condition.
    std::vector<float> velocity(const std::vector<float>& x, double t, bool cond)
    {
        auto t0 = std::chrono::steady_clock::now();
        const uint32_t N = voxels();
        vai::TensorDict in = {
            { "inX", vai::Tensor({ N, cfg.channels }, vai::Dtype::Fp32).setFloats(x) },
            { "inTFreq", vai::Tensor({ 1, cfg.freqDim }, vai::Dtype::Fp32).setFloats(timestepFreq(float(t * cfg.timeScale), cfg.freqDim)) },
            { "inNbFine", nbFine_ }, { "inNbCoarse", nbCoarse_ }, { "inPool", pool_ }, { "inParent", parent_ },
            { "inPos", posCoarse_ },
        };
        vai::Tensor v;
        vai::TensorRefDict outs = { { "outV", &v } };
        SlatFlowNet& net = cond ? *flow_ : *flowUncond_;
        if (cond)
        {
            for (uint32_t b = 0; b < cfg.blocks; ++b)
                in.emplace("inKV" + std::to_string(b), kvTensors_[b]);
            if (keepStages)
            {
                outs.emplace("outIn0", &stages.in0);
                outs.emplace("outIn1", &stages.in1);
                outs.emplace("outOut0", &stages.out0);
                outs.emplace("outOut1", &stages.out1);
                stages.blocks.clear();
                for (uint32_t b : flowDebug_)
                    stages.blocks.emplace_back(b, vai::Tensor{});
                for (auto& [b, tb] : stages.blocks)
                    outs.emplace("outBlock" + std::to_string(b), &tb);
            }
        }
        net(std::move(in), std::move(outs));
        net.sync();
        std::vector<float> out = toFloats(v);
        (cond ? timings.evalCond : timings.evalUncond) += msSince(t0);
        ++(cond ? timings.condEvals : timings.uncondEvals);
        return out;
    }

    float cfgStrength() const { return samplerFaults.cfgStrength >= 0 ? samplerFaults.cfgStrength : cfg.cfgStrength; }
    bool usesCfg(double t) const { return cfgStrength() > 0 && t * cfg.timeScale >= 0.0 && t * cfg.timeScale <= cfg.cfgIntervalHi; }

    // The guided velocity at x, t: (1 + w) v_cond - w v_uncond where t * 1000 is in [0, 500].
    std::vector<float> guidedVelocity(const std::vector<float>& x, double t)
    {
        std::vector<float> v = velocity(x, t, true);
        if (usesCfg(t))
            guide(v, velocity(x, t, false), cfgStrength());
        return v;
    }

    // The whole flow from the noise [N, 8]: steps Euler steps (0: the model's 25), the
    // normalized latent.
    std::vector<float> sample(std::vector<float> x, uint32_t steps = 0)
    {
        auto t0 = std::chrono::steady_clock::now();
        const uint32_t n = steps ? steps : cfg.steps;
        const std::vector<double> ts = timeSchedule(n, cfg.rescaleT);
        StepCache cache(fast);
        for (uint32_t i = 0; i < n; ++i)
        {
            const double dt = ts[i + 1] - ts[i];
            std::vector<float> v;
            if (cache.maySkip(i, n, ts[i], dt, usesCfg(ts[i])))
                v = cache.extrapolate(ts[i]);
            else
            {
                v = guidedVelocity(x, ts[i]);
                if (fast.on)
                    cache.computed(ts[i], v, usesCfg(ts[i]));
            }
            eulerStep(x, v, dt);
            if (onStep)
                onStep(i, ts[i], x);
        }
        fastSkipped = cache.skipped();
        timings.sample = msSince(t0);
        return x;
    }

    // slat_decoder_gs on the de-normalized latent [N, 8]: the raw features, then the
    // activated Gaussians.
    Gaussians decode(const std::vector<float>& latent)
    {
        auto t0 = std::chrono::steady_clock::now();
        const uint32_t N = voxels();
        vai::Tensor raw;
        vai::TensorRefDict outs = { { "outRaw", &raw } };
        if (keepStages)
        {
            outs.emplace("outInput", &stages.decInput);
            stages.decBlocks.clear();
            for (uint32_t b : decDebug_)
                stages.decBlocks.emplace_back(b, vai::Tensor{});
            for (auto& [b, tb] : stages.decBlocks)
                outs.emplace("outBlock" + std::to_string(b), &tb);
        }
        (*decoder_)({ { "inLatent", vai::Tensor({ N, cfg.channels }, vai::Dtype::Fp32).setFloats(latent) },
                      { "inPos", posFine_ }, { "inWin0", win0_ }, { "inWin1", win1_ } },
                    std::move(outs));
        decoder_->sync();
        std::vector<float> r = toFloats(raw);
        timings.decoder = msSince(t0);
        t0 = std::chrono::steady_clock::now();
        Gaussians g = activateGaussians(r, tables_.fine, perturbation_, cfg, gaussianFaults);
        timings.activate = msSince(t0);
        if (keepStages)
            stages.raw = std::move(r);
        return g;
    }
};

}   // namespace model::experimental::sam3d_objects

#endif   // EXPERIMENTAL_SAM3D_OBJECTS_TEXTURE_H
