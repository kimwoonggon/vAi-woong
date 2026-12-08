#ifndef EXPERIMENTAL_SAM3D_OBJECTS_GROUPS_SWIN_H
#define EXPERIMENTAL_SAM3D_OBJECTS_GROUPS_SWIN_H

#include "vai/groups/feed-forward.h"
#include "vai/nodes/identity.h"
#include "vai/nodes/layer-norm.h"
#include "vai/nodes/linear.h"
#include "vai/nodes/reshape.h"
#include "vai/nodes/varlen-attention.h"
#include <cstdint>


namespace model::experimental::sam3d_objects::group {


/////////////////////////////////////////////////////////////////////////////////////////
// SwinBlock - TRELLIS SparseTransformerBlock with swin attention (the SLAT decoders):
// self-attention inside 3D windows of the voxel set, then an MLP, pre-norm residuals
// Input : in0 [N, D], windows [S + 1 + N] the block's window table (vai::sparse::windows,
//         shift 0 or window / 2)
// Output: out0 [N, D]
//
//   x1 = x + to_out(attn_window(to_qkv(LN(x))))      LN affine-free, eps 1e-6
//   x2 = x1 + mlp(LN(x1))                            GELU (tanh)
//
// to_qkv's rows are (q | k | v), head-major in each: its [N, 3D] output read as
// [N, 3, H, Dh] is VarlenAttention's packed QKV as it is. No q / k norm, no position
// term inside the blocks (the decoder adds the absolute one before them).
/////////////////////////////////////////////////////////////////////////////////////////
struct SwinBlock : public vai::NodeGroup
{
    vai::node::Identity input;
    vai::node::LayerNorm norm1, norm2;
    vai::node::Linear qkv;
    vai::node::Reshape split;   // [N, 3, H, Dh]
    vai::node::VarlenAttention attn;
    vai::node::Reshape merge;   // [N, D]
    vai::node::Linear out;      // + x
    vai::group::FeedForward mlp;   // + x1

    SwinBlock(uint32_t D, uint32_t H, uint32_t hidden)
    : norm1({ .eps = 1e-6f })
    , norm2({ .eps = 1e-6f })
    , qkv({ .inDim = D, .outDim = 3 * D })
    , split({ 3, int64_t(H), int64_t(D / H) }, 1)
    , attn({ .numHeads = H, .headDim = D / H, .packedQKV = true })
    , merge({ int64_t(D) }, 2)
    , out({ .inDim = D, .outDim = D, .acceptResidual = true })
    , mlp({ .inDim = D, .hiddenDim = hidden, .outDim = D, .actType = vai::ActType::GeluTanh, .acceptResidual = true })
    {
        // clang-format off
        input - norm1 - qkv - split - "Q"/attn - merge - out - norm2 - mlp;
        input - "residual"/out;
        out - "residual"/mlp;
        // clang-format on
        defineSlot("in0", input.slot("in0"));
        defineSlot("windows", attn.slot("sequences"));
        defineSlot("out0", mlp.slot("out0"));
    }
};

}   // namespace model::experimental::sam3d_objects::group

#endif   // EXPERIMENTAL_SAM3D_OBJECTS_GROUPS_SWIN_H
