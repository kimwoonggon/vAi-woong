#ifndef EXPERIMENTAL_SAM3D_OBJECTS_GROUPS_CONV3D_H
#define EXPERIMENTAL_SAM3D_OBJECTS_GROUPS_CONV3D_H

#include "vai/nodes/activation.h"
#include "vai/nodes/identity.h"
#include "vai/nodes/layer-norm.h"
#include "vai/nodes/reshape.h"
#include "vai/nodes/row-gather.h"
#include "vai/nodes/sparse-conv3d.h"
#include <cstdint>


namespace model::experimental::sam3d_objects::group {

// Dense Conv3d (k 3, padding 1) on a channel-last [D*H*W, C] grid in raster order is
// SparseConv3d over vai::sparse::denseNeighbours; every conv of a grid reads the same table.


/////////////////////////////////////////////////////////////////////////////////////////
// ResBlock3d - TRELLIS's dense ResBlock3d with ChannelLayerNorm32, channels in = out
// Input : in0 [N, C], neighbours [N, 27]
// Output: out0 [N, C] = conv2(silu(LN(conv1(silu(LN(in0)))))) + in0
/////////////////////////////////////////////////////////////////////////////////////////
struct ResBlock3d : public vai::NodeGroup
{
    vai::node::Identity input, table;
    vai::node::LayerNorm norm1, norm2;
    vai::node::Activation act1, act2;
    vai::node::SparseConv3d conv1, conv2;

    explicit ResBlock3d(uint32_t C)
    : norm1({ .eps = 1e-5f })
    , norm2({ .eps = 1e-5f })
    , act1({ .actType = vai::ActType::Silu })
    , act2({ .actType = vai::ActType::Silu })
    , conv1({ .inDim = C, .outDim = C })
    , conv2({ .inDim = C, .outDim = C, .acceptResidual = true })
    {
        // clang-format off
        input - norm1 - act1 - conv1 - norm2 - act2 - conv2;
        input - "residual"/conv2;
        table - "neighbours"/conv1;
        table - "neighbours"/conv2;
        // clang-format on
        defineSlot("in0", input.slot("in0"));
        defineSlot("neighbours", table.slot("in0"));
        defineSlot("out0", conv2.slot("out0"));
    }
};


/////////////////////////////////////////////////////////////////////////////////////////
// Upsample3d - UpsampleBlock3d(mode conv): Conv3d C -> 8 C', then pixel_shuffle_3d(2)
// Input : in0 [N, C], neighbours [N, 27] (the coarse grid's), shuffle [8 N] the fine
//         grid's rows (vai::sparse::pixelShuffle3dIndex)
// Output: out0 [8 N, C'] the 2x grid, raster order
//
// The loader reorders the conv's output channels sub-position major, so its [N, 8 C']
// output read as [8 N, C'] has voxel n's sub-position s at row 8 n + s; the gather puts
// the rows in the fine grid's raster order.
/////////////////////////////////////////////////////////////////////////////////////////
struct Upsample3d : public vai::NodeGroup
{
    vai::node::SparseConv3d conv;
    vai::node::Reshape rows;
    vai::node::RowGather shuffle;

    Upsample3d(uint32_t N, uint32_t C, uint32_t Cout)
    : conv({ .inDim = C, .outDim = 8 * Cout })
    , rows({ int64_t(8) * N, int64_t(Cout) }, 0)
    , shuffle()
    {
        // clang-format off
        conv - rows - shuffle;
        // clang-format on
        defineSlot("in0", conv.slot("in0"));
        defineSlot("neighbours", conv.slot("neighbours"));
        defineSlot("shuffle", shuffle.slot("index"));
        defineSlot("out0", shuffle.slot("out0"));
    }
};

}   // namespace model::experimental::sam3d_objects::group

#endif   // EXPERIMENTAL_SAM3D_OBJECTS_GROUPS_CONV3D_H
