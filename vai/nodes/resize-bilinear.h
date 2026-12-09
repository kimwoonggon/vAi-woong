#ifndef VAI_NODES_RESIZE_BILINEAR_H
#define VAI_NODES_RESIZE_BILINEAR_H

#include "common.h"

namespace vai::node {


/*=============================================================================
  ResizeBilinear - bilinear resize of the last two axes of a CHW tensor
  Input:  in0  [..., C, Hi, Wi]
  Output: out0 [..., C, outH, outW]

  torch.nn.functional.interpolate(mode="bilinear", align_corners=False,
  antialias=False): source s = max((in / out) (d + 0.5) - 0.5, 0), the scale
  formed in float as PyTorch's kernel forms it, the upper neighbour clamped to
  the edge. Arithmetic in fp32 whatever the I/O dtypes. (No antialiasing: a
  downscale by more than 2 skips input pixels, as PyTorch's does.)

  The output size is configuration; when an application changes it between runs
  with the same input shape it calls setOutputSize, which asks the owning net to
  record its commands again.
=============================================================================*/
class ResizeBilinear : public vai::Node
{
    eva::ComputePipeline pipe;
    eva::DescriptorSet descSet;

public:
    struct Config
    {
        uint32_t outH = 0, outW = 0;
    } config_;

    struct PipeParams
    {
        vai::Dtype iDtype = vai::Dtype::None;
        vai::Dtype oDtype = vai::Dtype::None;

        bool operator==(const PipeParams&) const = default;
    };

    ResizeBilinear(Config config);
    void setOutputSize(uint32_t h, uint32_t w);
    void prepare() override;
    void run(eva::CommandBuffer cmdBuff) override;

private:
    PipeParams pipeParams;
};


inline ResizeBilinear::ResizeBilinear(Config config)
: config_(config)
{
    addSlot("out0", NodeSlot::output);
    addSlot("in0", NodeSlot::input);
}

inline void ResizeBilinear::setOutputSize(uint32_t h, uint32_t w)
{
    if (h == config_.outH && w == config_.outW)
        return;
    config_.outH = h;
    config_.outW = w;
    if (ownedNet_)
        ownedNet_->invalidateCommandBuffer();
}

inline void ResizeBilinear::prepare()
{
    const Tensor& inTen = (*this)["in0"];
    const Dtype iDtype = inTen.dtype();
    const Dtype oDtype = (oDtype_ == Dtype::None) ? oDefaultDtype() : oDtype_;

    const PipeParams p = { .iDtype = iDtype, .oDtype = oDtype };
    if (!pipe || p != pipeParams)
    {
        pipeParams = p;
        // clang-format off
        pipe = pipelinePool().request("resize-bilinear", {
            eva::constant_id<SPEC_ID_TYPE_O>(oDtype),
            eva::constant_id<SPEC_ID_TYPE_I>(iDtype)
        });
        // clang-format on
        if (!descSet)
            descSet = gVaiDestSetPool(pipe.descSetLayout(0));
    }

    VAI_ASSERT(inTen.shape().size() >= 3);
    VAI_ASSERT(config_.outH > 0 && config_.outW > 0);
    auto shape = inTen.shape();
    shape[shape.size() - 2] = config_.outH;
    shape.back() = config_.outW;
    (*this)["out0"] = Tensor(shape, oDtype);
}

inline void ResizeBilinear::run(eva::CommandBuffer cmdBuff)
{
    auto outBuf = (*this)["out0"].buffer();
    auto inBuf = (*this)["in0"].buffer();
    descSet.write({ outBuf, inBuf });

    const auto& s = (*this)["in0"].shape();
    const uint32_t Hi = s[s.size() - 2], Wi = s.back();
    struct
    {
        uint32_t C, Hi, Wi, Ho, Wo;
        float scaleH, scaleW;
    } constants = { outerSize(s, 2), Hi, Wi, config_.outH, config_.outW,
                    float(Hi) / float(config_.outH), float(Wi) / float(config_.outW) };
    VAI_ASSERT(constants.C <= device().maxComputeWorkGroupCount()[2]);

    cmdBuff.bindPipeline(pipe)
        .bindDescSets({ descSet })
        .setPushConstants(0, sizeof(constants), &constants)
        .dispatch2(constants.Wo, constants.Ho, constants.C)
        .barrier(eva::SYNC_SCOPE::COMPUTE_WRITE / outBuf / eva::SYNC_SCOPE::COMPUTE_READ);
}

}   // namespace vai::node

#endif   // VAI_NODES_RESIZE_BILINEAR_H
