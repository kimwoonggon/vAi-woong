#ifndef EXPERIMENTAL_SAM3D_OBJECTS_GROUPS_MOT_H
#define EXPERIMENTAL_SAM3D_OBJECTS_GROUPS_MOT_H

#include "vai/groups/feed-forward.h"
#include "vai/nodes/attention.h"
#include "vai/nodes/concat.h"
#include "vai/nodes/ele-affine.h"
#include "vai/nodes/identity.h"
#include "vai/nodes/layer-norm.h"
#include "vai/nodes/linear.h"
#include "vai/nodes/permute.h"
#include "vai/nodes/reshape.h"
#include "vai/nodes/rms-norm.h"
#include "vai/nodes/slice.h"
#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>


namespace model::experimental::sam3d_objects::group {


/////////////////////////////////////////////////////////////////////////////////////////
// SelfQkv - one stream's self-attention operands, heads first
// Input : in0 [T, D]
// Output: Q, K [H, T, Dh] (per-head RMS norm, gamma), V [H, T, Dh]
//
// to_qkv is one [3D, D] Linear whose rows are (q | k | v), head-major within each, so the
// [T, 3H, Dh] view slices into the three. The norm is TRELLIS's MultiHeadRMSNorm,
// normalize(x) * gamma * sqrt(Dh): RmsNorm without a scale gives normalize(x) * sqrt(Dh),
// and gamma [H, Dh] differs per head, so it follows as an EleAffine.
/////////////////////////////////////////////////////////////////////////////////////////
struct SelfQkv : public vai::NodeGroup
{
    vai::node::Linear proj;
    vai::node::Reshape split;   // [T, 3H, Dh]
    vai::node::Slice sliceQ, sliceK, sliceV;
    vai::node::RmsNorm normQ, normK;
    vai::node::EleAffine gammaQ, gammaK;
    vai::node::Permute perQ, perK, perV;

    SelfQkv(uint32_t D, uint32_t H)
    : proj({ .inDim = D, .outDim = 3 * D })
    , split({ 3 * H, D / H }, 1)
    , sliceQ({ .axis = -2, .start = 0, .count = H })
    , sliceK({ .axis = -2, .start = H, .count = H })
    , sliceV({ .axis = -2, .start = 2 * H, .count = H })
    , normQ({ .eps = 1e-12f })
    , normK({ .eps = 1e-12f })
    , gammaQ({})
    , gammaK({})
    , perQ({ 1, 0, 2 }, {})
    , perK({ 1, 0, 2 }, {})
    , perV({ 1, 0, 2 }, {})
    {
        // clang-format off
        proj - split - sliceQ - normQ - gammaQ - perQ;
               split - sliceK - normK - gammaK - perK;
               split - sliceV                  - perV;
        // clang-format on
        defineSlot("in0", proj.slot("in0"));
        defineSlot("Q", perQ.slot("out0"));
        defineSlot("K", perK.slot("out0"));
        defineSlot("V", perV.slot("out0"));
    }
};


/////////////////////////////////////////////////////////////////////////////////////////
// MotStream - one stream (shape or pose) of a MOTModulatedTransformerCrossBlock
// Input : in0 [T, D]
//         mod0 .. mod5 [1, D]  the block's shared adaLN rows: shift / scale+1 / gate of the
//                              self-attention, then of the MLP (the loader folds the +1)
//         crossK, crossV [H, Tc, Dh]  the condition's keys / values (absent under zeroCond)
//         otherK, otherV [H, To, Dh]  with joint: the shape stream's own K / V
// Output: out0 [T, D]; K, V [H, T, Dh] this stream's self-attention keys / values
//
//   x1 = x + gate_msa * attn(LN(x) * scale_msa + shift_msa)
//   x2 = x1 + cross(LN_affine(x1), cond)
//   x3 = x2 + gate_mlp * mlp(LN(x2) * scale_mlp + shift_mlp)
//
// Every weight is the stream's own; the modulation is shared. Mixture-of-Transformers
// routing: the shape stream attends to itself only, the pose stream (joint) attends to
// [pose ; shape] keys. With zeroCond the condition is all zeros (the unconditional pass
// of CFG): K is to_kv's bias in every row, so every key ties and the attention returns
// V's bias; the cross branch is then the constant to_out(b_v), an EleAffine shift the
// loader computes.
/////////////////////////////////////////////////////////////////////////////////////////
struct MotStream : public vai::NodeGroup
{
    struct Config
    {
        uint32_t dim;
        uint32_t heads;
        uint32_t mlpHidden;
        bool joint;      // attends to [own ; other] keys (pose)
        bool zeroCond;   // the cross branch is a constant (unconditional pass)
    };

    vai::node::Identity input;
    vai::node::LayerNorm norm1;
    SelfQkv qkv;
    std::optional<vai::node::Concat> catK, catV;
    vai::node::Attention attn;
    vai::node::Reshape mergeAttn;
    vai::node::Linear outAttn;
    vai::node::EleAffine gateAttn;   // x + gate * attn

    vai::node::LayerNorm norm2;
    std::optional<vai::node::Linear> crossQ;
    std::optional<vai::node::Reshape> crossSplit;
    std::optional<vai::node::Permute> crossPer;
    std::optional<vai::node::Attention> crossAttn;
    std::optional<vai::node::Reshape> crossMerge;
    std::optional<vai::node::Linear> crossOut;   // + x1 (residual)
    std::optional<vai::node::EleAffine> crossConst;   // zeroCond: x1 + to_out(b_v)

    vai::node::LayerNorm norm3;
    vai::group::FeedForward mlp;
    vai::node::EleAffine gateMlp;   // x + gate * mlp

    MotStream(const Config& c)
    : norm1({ .eps = 1e-6f, .coeffsAsInputs = true })
    , qkv(c.dim, c.heads)
    , attn({ .headDim = c.dim / c.heads, .numQHeads = c.heads })
    , mergeAttn({ c.dim }, 2)
    , outAttn({ .inDim = c.dim, .outDim = c.dim })
    , gateAttn({ .scaleAsInput = true, .shiftAsInput = true })
    , norm2({ .eps = 1e-6f })
    , norm3({ .eps = 1e-6f, .coeffsAsInputs = true })
    , mlp({ .inDim = c.dim, .hiddenDim = c.mlpHidden, .outDim = c.dim, .actType = vai::ActType::GeluTanh })
    , gateMlp({ .scaleAsInput = true, .shiftAsInput = true })
    {
        const uint32_t H = c.heads, Dh = c.dim / c.heads;
        // clang-format off
        input - norm1 - qkv;
        if (c.joint)
        {
            catK.emplace(vai::node::Concat::Config{ .axis = -2 });
            catV.emplace(vai::node::Concat::Config{ .axis = -2 });
            qkv/"Q" - "Q"/attn;
            qkv/"K" - *catK - "K"/attn;
            qkv/"V" - *catV - "V"/attn;
        }
        else
        {
            qkv/"Q" - "Q"/attn;
            qkv/"K" - "K"/attn;
            qkv/"V" - "V"/attn;
        }
        attn - mergeAttn - outAttn - gateAttn;
        input - "shift"/gateAttn;
        gateAttn - norm2;
        if (c.zeroCond)
        {
            crossConst.emplace(vai::node::EleAffine::Config{});
            gateAttn - *crossConst - norm3;
        }
        else
        {
            crossQ.emplace(vai::node::Linear::Config{ .inDim = c.dim, .outDim = c.dim });
            crossSplit.emplace(std::vector<int64_t>{ int64_t(H), int64_t(Dh) }, 1);
            crossPer.emplace(std::vector<uint32_t>{ 1, 0, 2 }, vai::node::Permute::Config{});
            crossAttn.emplace(vai::node::Attention::Config{ .headDim = Dh, .numQHeads = H });
            crossMerge.emplace(std::vector<int64_t>{ int64_t(c.dim) }, 2);
            crossOut.emplace(vai::node::Linear::Config{ .inDim = c.dim, .outDim = c.dim, .acceptResidual = true });
            norm2 - *crossQ - *crossSplit - *crossPer - "Q"/ *crossAttn - *crossMerge - *crossOut - norm3;
            gateAttn - "residual"/ *crossOut;
        }
        norm3 - mlp - gateMlp;
        (c.zeroCond ? static_cast<vai::Node&>(*crossConst) : static_cast<vai::Node&>(*crossOut)) - "shift"/gateMlp;
        // clang-format on

        defineSlot("in0", input.slot("in0"));
        defineSlot("mod0", norm1.slot("shift"));
        defineSlot("mod1", norm1.slot("scale"));
        defineSlot("mod2", gateAttn.slot("scale"));
        defineSlot("mod3", norm3.slot("shift"));
        defineSlot("mod4", norm3.slot("scale"));
        defineSlot("mod5", gateMlp.slot("scale"));
        if (!c.zeroCond)
        {
            defineSlot("crossK", crossAttn->slot("K"));
            defineSlot("crossV", crossAttn->slot("V"));
        }
        if (c.joint)
        {
            defineSlot("otherK", catK->slot("in1"));
            defineSlot("otherV", catV->slot("in1"));
        }
        defineSlot("K", qkv.perK.slot("out0"));
        defineSlot("V", qkv.perV.slot("out0"));
        defineSlot("out0", gateMlp.slot("out0"));
    }
};


/////////////////////////////////////////////////////////////////////////////////////////
// MotBlock - both streams of one block and the slice of the shared modulation they read
// Input : shape [4096, D], pose [4, D], mod [6 * nBlocks, D] (every block's rows),
//         shapeK / shapeV / poseK / poseV [H, Tc, Dh] the condition's (not under zeroCond)
// Output: shape, pose
//
// unprotect (a must-fail mutation): the shape stream also attends to the pose keys.
/////////////////////////////////////////////////////////////////////////////////////////
struct MotBlock : public vai::NodeGroup
{
    vai::node::Identity mod;
    std::vector<vai::node::Slice> rows;   // 6 rows of [1, D]
    MotStream shape, pose;
    std::optional<vai::node::Concat> leakK, leakV;   // unprotect

    MotBlock(uint32_t index, uint32_t D, uint32_t H, uint32_t hidden, bool zeroCond, bool unprotect = false)
    : shape({ .dim = D, .heads = H, .mlpHidden = hidden, .joint = unprotect, .zeroCond = zeroCond })
    , pose({ .dim = D, .heads = H, .mlpHidden = hidden, .joint = true, .zeroCond = zeroCond })
    {
        rows.reserve(6);
        for (uint32_t j = 0; j < 6; ++j)
        {
            rows.emplace_back(vai::node::Slice::Config{ .axis = 0, .start = int64_t(6 * index + j), .count = 1 });
            // clang-format off
            mod - rows[j] - ("mod" + std::to_string(j))/shape;
                  rows[j] - ("mod" + std::to_string(j))/pose;
            // clang-format on
        }
        // clang-format off
        shape/"K" - "otherK"/pose;
        shape/"V" - "otherV"/pose;
        if (unprotect)
        {
            pose/"K" - "otherK"/shape;
            pose/"V" - "otherV"/shape;
        }
        // clang-format on

        defineSlot("shape", shape.slot("in0"));
        defineSlot("pose", pose.slot("in0"));
        defineSlot("mod", mod.slot("in0"));
        if (!zeroCond)
        {
            defineSlot("shapeK", shape.slot("crossK"));
            defineSlot("shapeV", shape.slot("crossV"));
            defineSlot("poseK", pose.slot("crossK"));
            defineSlot("poseV", pose.slot("crossV"));
        }
        defineSlot("shapeOut", shape.slot("out0"));
        defineSlot("poseOut", pose.slot("out0"));
    }
};

}   // namespace model::experimental::sam3d_objects::group

#endif   // EXPERIMENTAL_SAM3D_OBJECTS_GROUPS_MOT_H
