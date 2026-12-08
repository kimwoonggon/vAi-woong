#ifndef VAI_NODES_GROUP_NORM_CHANNELS_LAST_H
#define VAI_NODES_GROUP_NORM_CHANNELS_LAST_H

#include "common.h"

namespace vai::node {

/*=============================================================================
  GroupNormChannelsLast - group normalization over the rows of a channel-last
                          [..., N, C] tensor
  Input:  in0 [..., N, C]   fp32 or fp16
  Params: scale [C], shift [C] (optional: applies when the loader set it)
  Output: activation(scale[c] * (in0 - mu[g(c)]) * rsqrt(var[g(c)] + eps) + shift[c])

  The channels split into `groups` consecutive groups; a group's statistics
  are over its C / groups channels of all N rows (biased variance, as
  torch.nn.GroupNorm), separately for each sample (the axes before N). This is
  TRELLIS SparseGroupNorm32 over a sparse tensor's [N, C] features: torch's
  GroupNorm on feats.T[None], computed in fp32. GroupNorm itself takes the
  channel axis third from the end ([..., C, H, W]) and one workgroup per
  group, which a 26k-voxel group would serialize.

  Three passes, all accumulating in fp32 whatever the I/O dtypes:
  1. stats: a workgroup per (row chunk, group) Welford-accumulates up to
     ~4096 elements and merges its threads (Chan) into a partial (n, mean, M2);
  2. finalize: a workgroup per (sample, group) merges the chunks' partials
     into mean and rsqrt(var + eps);
  3. apply: element-wise normalize, affine and activation (SiLU in TRELLIS's
     mesh decoder), vec4 when C / groups is a multiple of 4.
=============================================================================*/
class GroupNormChannelsLast : public vai::Node
{
    eva::ComputePipeline pipeStats, pipeFinal, pipeApply;
    eva::DescriptorSet descStats, descFinal, descApply;
    uint32_t samples_ = 1, rows_ = 0, channels_ = 0;
    uint32_t chunkRows_ = 0, chunks_ = 0, vecElems_ = 1;

public:
    struct Config
    {
        uint32_t groups;
        float eps = 1e-5f;
        vai::ActType actType = vai::ActType::None;
    } config_;

    GroupNormChannelsLast(Config config);
    void prepare() override;
    void run(eva::CommandBuffer cmdBuff) override;

    // The loader filled it.
    bool hasShift() const { return (*this)["shift"].validShape(); }
};


inline GroupNormChannelsLast::GroupNormChannelsLast(Config config)
: config_(config)
{
    VAI_ASSERT(config_.groups != 0u);
    VAI_ASSERT(config_.actType < vai::ActType::Max);
    addSlot("out0", NodeSlot::output);
    addSlot("in0", NodeSlot::input);
    addSlot("scale", NodeSlot::persistent);
    addSlot("shift", NodeSlot::persistent);
    addSlot("partials", NodeSlot::temporary);   // [samples, groups, chunks, 3]: n, mean, M2
    addSlot("stats", NodeSlot::temporary);      // [samples, groups, 2]: mean, rstd
}

inline void GroupNormChannelsLast::prepare()
{
    const Dtype oDtype = (oDtype_ == Dtype::None) ? oDefaultDtype() : oDtype_;
    const Tensor& inTen = (*this)["in0"];
    const Tensor& scaleTen = (*this)["scale"];
    VAI_ASSERT(inTen.validShape());
    const auto& shape = inTen.shape();
    VAI_ASSERT(shape.size() >= 2u);
    channels_ = shape.back();
    rows_ = shape[shape.size() - 2];
    samples_ = outerSize(shape, 2);
    VAI_ASSERT(channels_ % config_.groups == 0u);
    VAI_ASSERT(scaleTen.isShapeOf(channels_));
    const bool shift = hasShift();
    if (shift)
        VAI_ASSERT((*this)["shift"].isShapeOf(channels_) && (*this)["shift"].dtype() == scaleTen.dtype());

    const uint32_t cpg = channels_ / config_.groups;
    chunkRows_ = std::max(1u, 4096u / cpg);
    chunks_ = CEIL_DIV(rows_, chunkRows_);
    vecElems_ = cpg % 4u == 0u ? 4u : 1u;

    (*this)["partials"] = Tensor({ samples_, config_.groups, chunks_, 3 }, Dtype::Fp32);
    (*this)["stats"] = Tensor({ samples_, config_.groups, 2 }, Dtype::Fp32);
    (*this)["out0"] = Tensor(shape, oDtype);

    auto request = [&](uint32_t stage) {
        // clang-format off
        return pipelinePool().request("group-norm-channels-last", {
            eva::constant_id<0>(stage),                                 // stage: 0 stats, 1 finalize, 2 apply
            eva::constant_id<1>(vecElems_),                             // vecElems (apply)
            eva::constant_id<2>(shift ? 1u : 0u),                       // hasShift
            eva::constant_id<SPEC_ID_ACT_TYPE>((uint32_t)config_.actType),
            eva::constant_id<SPEC_ID_TYPE_O>(oDtype),                   // typeO
            eva::constant_id<SPEC_ID_TYPE_I>(inTen.dtype()),            // typeI
            eva::constant_id<SPEC_ID_TYPE_W>(scaleTen.dtype())          // typeW (scale & shift)
        });
        // clang-format on
    };
    pipeStats = request(0);
    pipeFinal = request(1);
    pipeApply = request(2);
    if (!descStats)
    {
        descStats = gVaiDestSetPool(pipeStats.descSetLayout(0));
        descFinal = gVaiDestSetPool(pipeFinal.descSetLayout(0));
        descApply = gVaiDestSetPool(pipeApply.descSetLayout(0));
    }
}

inline void GroupNormChannelsLast::run(eva::CommandBuffer cmdBuff)
{
    auto outBuf = (*this)["out0"].buffer();
    auto inBuf = (*this)["in0"].buffer();
    auto scaleBuf = (*this)["scale"].buffer();
    auto shiftBuf = hasShift() ? (*this)["shift"].buffer() : scaleBuf;
    auto partBuf = (*this)["partials"].buffer();
    auto statBuf = (*this)["stats"].buffer();

    descStats.write({ outBuf, inBuf, scaleBuf, shiftBuf, partBuf, statBuf });
    descFinal.write({ outBuf, inBuf, scaleBuf, shiftBuf, partBuf, statBuf });
    descApply.write({ outBuf, inBuf, scaleBuf, shiftBuf, partBuf, statBuf });

    struct
    {
        uint32_t samples, rows, channels, groups, chunkRows, chunks;
        float eps;
    } constants = { samples_, rows_, channels_, config_.groups, chunkRows_, chunks_, config_.eps };

    const uint32_t units = channels_ / vecElems_;
    const uint32_t maxY = device().maxComputeWorkGroupCount()[1];
    cmdBuff.bindPipeline(pipeStats)
        .bindDescSets({ descStats })
        .setPushConstants(0, sizeof(constants), &constants)
        .dispatch(chunks_, samples_ * config_.groups)
        .barrier(eva::SYNC_SCOPE::COMPUTE_WRITE / partBuf / eva::SYNC_SCOPE::COMPUTE_READ)
        .bindPipeline(pipeFinal)
        .bindDescSets({ descFinal })
        .setPushConstants(0, sizeof(constants), &constants)
        .dispatch(samples_ * config_.groups)
        .barrier(eva::SYNC_SCOPE::COMPUTE_WRITE / statBuf / eva::SYNC_SCOPE::COMPUTE_READ)
        .bindPipeline(pipeApply)
        .bindDescSets({ descApply })
        .setPushConstants(0, sizeof(constants), &constants)
        .dispatch(CEIL_DIV(units, 64u), std::min(samples_ * rows_, maxY))
        .barrier(eva::SYNC_SCOPE::COMPUTE_WRITE / outBuf / eva::SYNC_SCOPE::COMPUTE_READ);
}

}   // namespace vai::node

#endif   // VAI_NODES_GROUP_NORM_CHANNELS_LAST_H
