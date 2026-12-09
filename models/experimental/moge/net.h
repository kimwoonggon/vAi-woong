/*=============================================================================
  Written by   (contributor)
  Model        MoGe v1 (Wang et al., 2024): monocular geometry, one image to an
               affine-invariant pointmap and a validity mask. ViT-L checkpoint
               Ruicheng/moge-vitl (MIT): a DINOv2 ViT-L/14 encoder (no registers)
               whose last four blocks feed a convolutional head (four 1x1
               projections summed, three upsample blocks of ConvTranspose 2x2 +
               replicate-padded 3x3 conv + two residual conv blocks, each fed the
               view-plane uv; a bilinear resize to the image; a points head and a
               mask head). SAM 3D Objects runs it as its depth model.
=============================================================================*/

#ifndef EXPERIMENTAL_MOGE_NET_H
#define EXPERIMENTAL_MOGE_NET_H

#include "vai/groups/transformer.h"
#include "vai/nodes/add.h"
#include "vai/nodes/concat.h"
#include "vai/nodes/convolution.h"
#include "vai/nodes/ele-affine.h"
#include "vai/nodes/group-norm.h"
#include "vai/nodes/identity.h"
#include "vai/nodes/layer-norm.h"
#include "vai/nodes/linear.h"
#include "vai/nodes/pad2d.h"
#include "vai/nodes/permute.h"
#include "vai/nodes/reshape.h"
#include "vai/nodes/resize-bilinear.h"
#include "vai/nodes/slice.h"
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>


namespace model::experimental::moge {

using VitBlock = vai::group::TransformerBlock<vai::TransformerType::Classic, vai::QkvLayout::Fused>;


/////////////////////////////////////////////////////////////////////////////////////////
// ModelConfig - Ruicheng/moge-vitl's model_config and MoGeModel.infer's defaults
/////////////////////////////////////////////////////////////////////////////////////////
struct ModelConfig
{
    uint32_t dim = 1024, blocks = 24, heads = 16, hidden = 4096, patch = 14;
    uint32_t posGrid = 37;                      // pos_embed: 37 x 37 patches (518)
    double posOffset = 0.1;                     // DINOv2's interpolate_offset
    std::vector<uint32_t> taps = { 20, 21, 22, 23 };   // intermediate_layers 4: the last four
    uint32_t projDim = 512;
    std::vector<uint32_t> upsample = { 256, 128, 64 };
    uint32_t resBlocks = 2, resHiddenMult = 2, gnGroupSize = 32;
    uint32_t lastConv = 32;
    uint32_t minTokens = 250000 / (14 * 14), maxTokens = 500000 / (14 * 14);   // trained_area_range
    uint32_t resolutionLevel = 9;
    float maskThreshold = 0.5f;
    float mean[3] = { 0.485f, 0.456f, 0.406f }, std[3] = { 0.229f, 0.224f, 0.225f };

    uint32_t patchIn() const { return 3 * patch * patch; }
    // infer(): num_tokens = int(min + (level / 9) (max - min))
    uint32_t numTokens() const
    {
        return uint32_t(double(minTokens) + (double(resolutionLevel) / 9.0) * double(maxTokens - minTokens));
    }

    static ModelConfig vitl() { return {}; }
};


/////////////////////////////////////////////////////////////////////////////////////////
// Geometry - the sizes one input image size leads to (MoGeModel.forward)
/////////////////////////////////////////////////////////////////////////////////////////
struct Geometry
{
    uint32_t H = 0, W = 0;     // the input image (and the output pointmap)
    uint32_t rh = 0, rw = 0;   // resized to the token budget (bicubic, antialiased)
    uint32_t ph = 0, pw = 0;   // patch grid: the encoder sees (14 ph, 14 pw)

    uint32_t tokens() const { return ph * pw; }
    uint32_t h14() const { return ph * 14; }
    uint32_t w14() const { return pw * 14; }

    static Geometry of(uint32_t H, uint32_t W, uint32_t numTokens)
    {
        Geometry g;
        g.H = H, g.W = W;
        const double f = std::sqrt((double(numTokens) * 14.0 * 14.0) / (double(H) * double(W)));
        g.rw = uint32_t(double(W) * f), g.rh = uint32_t(double(H) * f);
        g.ph = g.rh / 14, g.pw = g.rw / 14;
        return g;
    }

    bool operator==(const Geometry&) const = default;
};


namespace group {

/////////////////////////////////////////////////////////////////////////////////////////
// ReplicateConv3 - Conv2d(k 3, padding 1, padding_mode "replicate") on [C, H, W]
// Input : in0 [Ci, H, W]   Output: out0 [Co, H, W]
//
// Replicate-pad by 1, the convolution (its zero same-padding then only reaches the
// pad ring, whose outputs are dropped), crop by 1.
/////////////////////////////////////////////////////////////////////////////////////////
struct ReplicateConv3 : public vai::NodeGroup
{
    vai::node::Pad2d pad, crop;
    vai::node::Convolution conv;

    ReplicateConv3(uint32_t Ci, uint32_t Co, vai::ActType act = vai::ActType::None)
    : pad({ .top = 1, .bottom = 1, .left = 1, .right = 1, .mode = vai::node::Pad2d::Mode::Replicate })
    , crop({ .top = -1, .bottom = -1, .left = -1, .right = -1 })
    , conv({ .inChannels = Ci, .outChannels = Co, .kernelSize = 3, .stride = 1, .actType = act })
    {
        pad - conv - crop;
        defineSlot("in0", pad.slot("in0"));
        defineSlot("out0", crop.slot("out0"));
    }
};


/////////////////////////////////////////////////////////////////////////////////////////
// ResidualConvBlock - GN(1) ReLU conv3 GN(hidden / 32) ReLU conv3, + in0 (C in = out)
/////////////////////////////////////////////////////////////////////////////////////////
struct ResidualConvBlock : public vai::NodeGroup
{
    vai::node::Identity input;
    vai::node::GroupNorm norm1, norm2;
    ReplicateConv3 conv1, conv2;
    vai::node::Add add;

    ResidualConvBlock(uint32_t C, uint32_t hidden, uint32_t groupSize)
    : norm1({ .groups = 1, .eps = 1e-5f, .actType = vai::ActType::Relu })
    , norm2({ .groups = hidden / groupSize, .eps = 1e-5f, .actType = vai::ActType::Relu })
    , conv1(C, hidden)
    , conv2(hidden, C)
    {
        // clang-format off
        input - norm1 - conv1 - norm2 - conv2 - "in0"/add;
        input - "in1"/add;
        // clang-format on
        defineSlot("in0", input.slot("in0"));
        defineSlot("out0", add.slot("out0"));
    }
};


/////////////////////////////////////////////////////////////////////////////////////////
// UpsampleBlock - [x ; uv] -> ConvTranspose2d(k 2, s 2) -> ReplicateConv3 -> residual blocks
// Input : in0 [Ci, h, w], uv [2, h, w]   Output: out0 [Co, 2 h, 2 w]
//
// The transposed conv is a 1x1 conv to 4 Co channels ordered (co, a, b) (the loader
// rearranges its weight), then a depth-to-space: [Co, 2, 2, h, w] permuted to
// [Co, h, 2, w, 2], i.e. out[co, 2 y + a, 2 x + b].
/////////////////////////////////////////////////////////////////////////////////////////
struct UpsampleBlock : public vai::NodeGroup
{
    vai::node::Concat cat;
    vai::node::Convolution deconv;
    vai::node::Reshape split;
    vai::node::Permute shuffle;
    vai::node::Reshape merge;
    ReplicateConv3 conv;
    std::vector<ResidualConvBlock> res;

    UpsampleBlock(uint32_t Ci, uint32_t Co, uint32_t h, uint32_t w, const ModelConfig& m)
    : cat({ .axis = -3, .inputCount = 2 })
    , deconv({ .inChannels = Ci + 2, .outChannels = 4 * Co, .kernelSize = 1, .stride = 1 })
    , split({ int64_t(Co), 2, 2, int64_t(h), int64_t(w) }, 0)
    , shuffle({ 0, 3, 1, 4, 2 }, {})
    , merge({ int64_t(Co), int64_t(2 * h), int64_t(2 * w) }, 0)
    , conv(Co, Co)
    {
        res.reserve(m.resBlocks);
        for (uint32_t i = 0; i < m.resBlocks; ++i)
            res.emplace_back(Co, m.resHiddenMult * Co, m.gnGroupSize);
        // clang-format off
        cat - deconv - split - shuffle - merge - conv - res[0];
        for (uint32_t i = 1; i < m.resBlocks; ++i)
            res[i - 1] - res[i];
        // clang-format on
        defineSlot("in0", cat.slot("in0"));
        defineSlot("uv", cat.slot("in1"));
        defineSlot("out0", res.back().slot("out0"));
    }
};

}   // namespace group


/////////////////////////////////////////////////////////////////////////////////////////
// MogeNet - MoGeModel.forward from the encoder's input to the head's outputs at the
// input size, for one Geometry
// Input : inPatches [N, 588]   the normalized 14 x 14 patches (c, kh, kw), N = ph pw
//         inCls [1, 1024]      cls_token + pos_embed[0]
//         inPos [N, 1024]      pos_embed[1:] interpolated to (ph, pw)
//         inUv0..2 [2, ph 2^i, pw 2^i], inUvImg [2, rh, rw]   normalized_view_plane_uv
// Output: outHead [4, H, W]    the points head's 3 channels (before the exp remap),
//                              then the mask head's logit
// debug : outBlock<j> [1 + N, 1024], outFeat<i> [N, 1024] (normed taps), outProj
//         [512, ph, pw], outUp<i>, outInterp [64, rh, rw], outHeadRaw [4, rh, rw]
//
// DINOv2: the patch embedding is a Linear over (c, kh, kw); LayerScale is folded into
// attn.proj / mlp.fc2 by the loader. get_intermediate_layers' final norm is one
// LayerNorm per tap (same weights). The four 1x1 projections are four Linears on the
// token rows, chained through their residual input (their sum), then [N, 512] becomes
// [512, ph, pw]. The two output heads share one 3x3 conv (66 -> 2 x 32, ReLU) and one
// block-diagonal 1x1 conv (64 -> 4).
/////////////////////////////////////////////////////////////////////////////////////////
struct MogeNet : public vai::NeuralNet
{
    Geometry geo;
    vai::node::Linear patchProj;
    vai::node::EleAffine patchPos;
    vai::node::Concat tokens;
    std::vector<VitBlock> blocks;
    std::vector<vai::node::LayerNorm> norms;
    std::vector<vai::node::Slice> keep;
    std::vector<vai::node::Linear> proj;
    vai::node::Permute toChannels;
    vai::node::Reshape toGrid;
    std::vector<group::UpsampleBlock> ups;
    vai::node::ResizeBilinear interp;
    vai::node::Concat catUv;
    group::ReplicateConv3 outConv;
    vai::node::Convolution outProj;
    vai::node::ResizeBilinear toInput;

    static vai::TransformerConfig vitCfg(const ModelConfig& m)
    {
        return { .nBlocks = 1, .embedDim = m.dim, .headDim = m.dim / m.heads, .ffnHiddenDim = m.hidden,
                 .ffnActType = vai::ActType::Gelu, .normEps = 1e-6f };
    }

    MogeNet(const vai::NeuralNetConfig& netCfg, const ModelConfig& m, const Geometry& g,
            const std::vector<uint32_t>& debugBlocks = {})
    : NeuralNet(netCfg)
    , geo(g)
    , patchProj({ .inDim = m.patchIn(), .outDim = m.dim })
    , patchPos({ .shiftAsInput = true })
    , tokens({ .axis = -2, .inputCount = 2 })
    , toChannels({ 1, 0 }, {})
    , toGrid({ int64_t(m.projDim), int64_t(g.ph), int64_t(g.pw) }, 0)
    , interp({ .outH = g.rh, .outW = g.rw })
    , catUv({ .axis = -3, .inputCount = 2 })
    , outConv(m.upsample.back() + 2, 2 * m.lastConv, vai::ActType::Relu)
    , outProj({ .inChannels = 2 * m.lastConv, .outChannels = 4, .kernelSize = 1, .stride = 1 })
    , toInput({ .outH = g.H, .outW = g.W })
    {
        const uint32_t N = g.tokens(), T = uint32_t(m.taps.size());
        blocks.reserve(m.blocks);
        for (uint32_t i = 0; i < m.blocks; ++i)
            blocks.emplace_back(VitBlock::Config{ .base = vitCfg(m) });
        norms.reserve(T), keep.reserve(T), proj.reserve(T);
        for (uint32_t i = 0; i < T; ++i)
        {
            norms.emplace_back(vai::node::LayerNorm::Config{ .eps = 1e-6f });
            keep.emplace_back(vai::node::Slice::Config{ .axis = -2, .start = 1, .count = N });
            proj.emplace_back(vai::node::Linear::Config{ .inDim = m.dim, .outDim = m.projDim, .acceptResidual = i > 0 });
        }
        ups.reserve(m.upsample.size());
        for (size_t i = 0; i < m.upsample.size(); ++i)
            ups.emplace_back(i ? m.upsample[i - 1] : m.projDim, m.upsample[i], g.ph << i, g.pw << i, m);

        // clang-format off
        input("inPatches") - patchProj - patchPos - "in1"/tokens;
        input("inPos") - "shift"/patchPos;
        input("inCls") - "in0"/tokens;
        tokens - blocks[0];
        for (uint32_t i = 1; i < m.blocks; ++i)
            blocks[i - 1] - blocks[i];
        for (uint32_t i = 0; i < T; ++i)
        {
            blocks[m.taps[i]] - norms[i] - keep[i] - proj[i];
            if (i > 0)
                proj[i - 1] - "residual"/proj[i];
            keep[i] - output("outFeat" + std::to_string(i));
        }
        proj.back() - toChannels - toGrid - ups[0];
        for (size_t i = 0; i < ups.size(); ++i)
        {
            if (i > 0)
                ups[i - 1] - ups[i];
            input("inUv" + std::to_string(i)) - "uv"/ups[i];
            ups[i] - output("outUp" + std::to_string(i));
        }
        ups.back() - interp - "in0"/catUv;
        input("inUvImg") - "in1"/catUv;
        catUv - outConv - outProj - toInput - output("outHead");
        toGrid - output("outProj");
        interp - output("outInterp");
        outProj - output("outHeadRaw");
        for (uint32_t j : debugBlocks)
            blocks[j] - output("outBlock" + std::to_string(j));
        // clang-format on
    }
};

}   // namespace model::experimental::moge

#endif   // EXPERIMENTAL_MOGE_NET_H
