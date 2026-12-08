#include "python/bindings/nodes/bind-node.h"
#include "vai/nodes/group-norm-channels-last.h"

namespace pyvai {

static void bindGroupNormChannelsLast(nb::module_& m)
{
    using C = vai::node::GroupNormChannelsLast::Config;
    bindNode<vai::node::GroupNormChannelsLast>(
        m,
        "GroupNormChannelsLastNode",
        "Group normalization of a channel-last [..., N, C] tensor: out0 = activation(scale[c] "
        "* (in0 - mean) * rsqrt(var + eps) + shift[c]), each of `groups` consecutive "
        "channel groups normalized over all N rows of a sample (the axes before N), "
        "biased variance, fp32 statistics: TRELLIS SparseGroupNorm32 on [N, C] voxel "
        "features. `scale` and `shift` are [C] parameters; shift applies when set.",
        required("groups", &C::groups).check(atLeast(1u), "must be >= 1"),
        field("eps", &C::eps),
        field("act_type", &C::actType));
}
PYVAI_NODE_BINDING(bindGroupNormChannelsLast);

}   // namespace pyvai
