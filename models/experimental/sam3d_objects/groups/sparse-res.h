#ifndef EXPERIMENTAL_SAM3D_OBJECTS_GROUPS_SPARSE_RES_H
#define EXPERIMENTAL_SAM3D_OBJECTS_GROUPS_SPARSE_RES_H

#include "vai/nodes/activation.h"
#include "vai/nodes/identity.h"
#include "vai/nodes/layer-norm.h"
#include "vai/nodes/linear.h"
#include "vai/nodes/reshape.h"
#include "vai/nodes/row-gather.h"
#include "vai/nodes/scatter-reduce.h"
#include "vai/nodes/slice.h"
#include "vai/nodes/sparse-conv3d.h"
#include <cstdint>
#include <optional>


namespace model::experimental::sam3d_objects::group {


/////////////////////////////////////////////////////////////////////////////////////////
// SparseResBlock - TRELLIS SLatFlowModel's SparseResBlock3d: a time-modulated residual
// block of two submanifold 3x3x3 convs on a voxel set
// Input : in0 [N, Cin]       the voxels' features
//         emb [1, E]         SiLU(t_emb), the block's own Linear makes (scale + 1, shift)
//         neighbours [N', 27]  the output voxel set's conv table
//         segments            Down: ScatterReduce's table, fine rows onto the coarse set
//         parent [N']         Up: each fine voxel's coarse row (RowGather)
// Output: out0 [N', Cout]
//
//   x  = updown(in0)
//   h  = conv1(silu(LN(x)))                LN affine, eps 1e-6
//   h  = conv2(silu(LN0(h) * (1 + s) + b)) + skip(x)   LN0 affine-free, skip a Linear
//                                          when Cin != Cout, else x
//
// Down pools first (SparseDownsample: torch's scatter_reduce mean into zeros, sum /
// (count + 1)). Up is nearest (SparseUpsample: each fine voxel takes its coarse parent's
// row); LN, SiLU and the skip Linear act per row, so they run on the coarse rows and
// the gather follows them (the same values, 8x fewer rows).
/////////////////////////////////////////////////////////////////////////////////////////
struct SparseResBlock : public vai::NodeGroup
{
    enum class Mode
    {
        Plain,
        Down,
        Up
    };
    struct Config
    {
        uint32_t inDim;
        uint32_t outDim;
        uint32_t embDim;
        Mode mode = Mode::Plain;
    };

    vai::node::Identity input, table;
    std::optional<vai::node::ScatterReduce> pool;   // Down
    vai::node::LayerNorm norm1;
    vai::node::Activation act1;
    std::optional<vai::node::Identity> parent;     // Up
    std::optional<vai::node::RowGather> up, upSkip;
    vai::node::SparseConv3d conv1;
    vai::node::Linear embProj;                     // [1, 2 Cout]: scale + 1, shift
    vai::node::Reshape embRows;                    // [2, Cout]
    vai::node::Slice embScale, embShift;
    vai::node::LayerNorm norm2;
    vai::node::Activation act2;
    std::optional<vai::node::Linear> skip;
    vai::node::SparseConv3d conv2;

    explicit SparseResBlock(const Config& c)
    : norm1({ .eps = 1e-6f })
    , act1({ .actType = vai::ActType::Silu })
    , conv1({ .inDim = c.inDim, .outDim = c.outDim })
    , embProj({ .inDim = c.embDim, .outDim = 2 * c.outDim })
    , embRows({ 2, int64_t(c.outDim) }, 0)
    , embScale({ .axis = 0, .start = 0, .count = 1 })
    , embShift({ .axis = 0, .start = 1, .count = 1 })
    , norm2({ .eps = 1e-6f, .coeffsAsInputs = true })
    , act2({ .actType = vai::ActType::Silu })
    , conv2({ .inDim = c.outDim, .outDim = c.outDim, .acceptResidual = true })
    {
        VAI_ASSERT((c.mode != Mode::Up || c.inDim != c.outDim) && "SparseResBlock: Up takes a skip Linear");
        if (c.inDim != c.outDim)
            skip.emplace(vai::node::Linear::Config{ .inDim = c.inDim, .outDim = c.outDim });

        // clang-format off
        vai::Node* x = &input;                     // the block's input after updown
        if (c.mode == Mode::Down)
        {
            pool.emplace(vai::node::ScatterReduce::Config{ .mean = true, .includeSelf = true });
            input - *pool;
            x = &*pool;
        }
        *x - norm1 - act1;
        if (c.mode == Mode::Up)
        {
            parent.emplace();
            up.emplace();
            act1 - *up - conv1;
            *parent - "index"/ *up;
        }
        else
            act1 - conv1;
        conv1 - norm2 - act2 - conv2;
        embProj - embRows - embScale - "scale"/norm2;
                  embRows - embShift - "shift"/norm2;
        if (skip)
        {
            *x - *skip;
            if (c.mode == Mode::Up)
            {
                upSkip.emplace();
                *skip - *upSkip - "residual"/conv2;
                *parent - "index"/ *upSkip;
            }
            else
                *skip - "residual"/conv2;
        }
        else
            *x - "residual"/conv2;
        table - "neighbours"/conv1;
        table - "neighbours"/conv2;
        // clang-format on

        defineSlot("in0", input.slot("in0"));
        defineSlot("emb", embProj.slot("in0"));
        defineSlot("neighbours", table.slot("in0"));
        if (pool)
            defineSlot("segments", pool->slot("segments"));
        if (parent)
            defineSlot("parent", parent->slot("in0"));
        defineSlot("out0", conv2.slot("out0"));
    }
};

}   // namespace model::experimental::sam3d_objects::group

#endif   // EXPERIMENTAL_SAM3D_OBJECTS_GROUPS_SPARSE_RES_H
