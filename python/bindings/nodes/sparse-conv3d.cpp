#include "python/bindings/nodes/bind-node.h"
#include "vai/nodes/sparse-conv3d.h"

namespace pyvai {

static void bindSparseConv3d(nb::module_& m)
{
    using C = vai::node::SparseConv3d::Config;
    bindNode<vai::node::SparseConv3d>(
        m,
        "SparseConv3dNode",
        "Submanifold sparse 3D convolution over voxel rows: out0[n, o] = bias[o] + "
        "sum over taps t and channels c of in0[nb[n, t], c] * weight[o, t, c] (+ residual). "
        "in0 is [N, in_dim]; `neighbours` the uint32 [N, taps] table "
        "pyvai.sparse_neighbours(coords, kernel) builds (Tensor.from_u32), a row past N "
        "where the voxel is absent; `weight` is spconv's [out_dim, kD, kH, kW, in_dim] "
        "(or [out_dim, taps, in_dim]); a torch Conv3d weight is permuted (0, 2, 3, 4, 1). "
        "`bias` [out_dim] applies when set. With pyvai.sparse_dense_neighbours the node "
        "is a dense Conv3d (padding k // 2) on a channel-last grid. in_dim must be a "
        "multiple of 4.",
        required("in_dim", &C::inDim).check([](uint32_t d) { return d >= 4 && d % 4 == 0; }, "must be a multiple of 4"),
        required("out_dim", &C::outDim).check(atLeast(1u), "must be >= 1"),
        field("accept_residual", &C::acceptResidual));
}
PYVAI_NODE_BINDING(bindSparseConv3d);

}   // namespace pyvai
