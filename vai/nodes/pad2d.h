#ifndef VAI_NODES_PAD2D_H
#define VAI_NODES_PAD2D_H

#include "common.h"

namespace vai::node {


/*=============================================================================
  Pad2d - pads (or crops) the last two axes of a CHW tensor
  Input:  in0  [..., C, H, W]
  Output: out0 [..., C, H + top + bottom, W + left + right]

  Mode Replicate repeats the edge pixels (torch.nn.functional.pad mode="replicate",
  Conv2d padding_mode="replicate"); Constant writes `value`. A negative amount
  crops that side instead, so Pad2d({ -1, -1, -1, -1 }) undoes a pad of 1: a
  replicate-padded 3x3 convolution is Pad2d(1, Replicate) -> Convolution (its own
  zero same-padding then only touches the outer ring) -> Pad2d(-1).
=============================================================================*/
class Pad2d : public vai::Node
{
    eva::ComputePipeline pipe;
    eva::DescriptorSet descSet;

public:
    enum class Mode : uint32_t
    {
        Constant,
        Replicate,
    };

    struct Config
    {
        int32_t top = 0, bottom = 0, left = 0, right = 0;
        Mode mode = Mode::Replicate;
        float value = 0.0f;
    } config_;

    struct PipeParams
    {
        vai::Dtype iDtype = vai::Dtype::None;
        vai::Dtype oDtype = vai::Dtype::None;
        Mode mode = Mode::Replicate;

        bool operator==(const PipeParams&) const = default;
    };

    Pad2d(Config config);
    void prepare() override;
    void run(eva::CommandBuffer cmdBuff) override;

private:
    PipeParams pipeParams;
};


inline Pad2d::Pad2d(Config config)
: config_(config)
{
    addSlot("out0", NodeSlot::output);
    addSlot("in0", NodeSlot::input);
}

inline void Pad2d::prepare()
{
    const Tensor& inTen = (*this)["in0"];
    const Dtype iDtype = inTen.dtype();
    const Dtype oDtype = (oDtype_ == Dtype::None) ? oDefaultDtype() : oDtype_;

    const PipeParams p = { .iDtype = iDtype, .oDtype = oDtype, .mode = config_.mode };
    if (!pipe || p != pipeParams)
    {
        pipeParams = p;
        // clang-format off
        pipe = pipelinePool().request("pad2d", {
            eva::constant_id<0>(config_.mode == Mode::Replicate ? 1u : 0u),
            eva::constant_id<SPEC_ID_TYPE_O>(oDtype),
            eva::constant_id<SPEC_ID_TYPE_I>(iDtype)
        });
        // clang-format on
        if (!descSet)
            descSet = gVaiDestSetPool(pipe.descSetLayout(0));
    }

    VAI_ASSERT(inTen.shape().size() >= 3);
    auto shape = inTen.shape();
    const int64_t Ho = int64_t(shape[shape.size() - 2]) + config_.top + config_.bottom;
    const int64_t Wo = int64_t(shape.back()) + config_.left + config_.right;
    VAI_ASSERT(Ho > 0 && Wo > 0);
    shape[shape.size() - 2] = uint32_t(Ho);
    shape.back() = uint32_t(Wo);
    (*this)["out0"] = Tensor(shape, oDtype);
}

inline void Pad2d::run(eva::CommandBuffer cmdBuff)
{
    auto outBuf = (*this)["out0"].buffer();
    auto inBuf = (*this)["in0"].buffer();
    descSet.write({ outBuf, inBuf });

    const auto& s = (*this)["in0"].shape();
    const auto& so = (*this)["out0"].shape();
    struct
    {
        uint32_t C, Hi, Wi, Ho, Wo;
        int32_t top, left;
        float value;
    } constants = { outerSize(s, 2), s[s.size() - 2], s.back(), so[so.size() - 2], so.back(),
                    config_.top, config_.left, config_.value };
    VAI_ASSERT(constants.C <= device().maxComputeWorkGroupCount()[2]);

    cmdBuff.bindPipeline(pipe)
        .bindDescSets({ descSet })
        .setPushConstants(0, sizeof(constants), &constants)
        .dispatch2(constants.Wo, constants.Ho, constants.C)
        .barrier(eva::SYNC_SCOPE::COMPUTE_WRITE / outBuf / eva::SYNC_SCOPE::COMPUTE_READ);
}

}   // namespace vai::node

#endif   // VAI_NODES_PAD2D_H
