#include "python/bindings/nodes/bind-node.h"
#include "vai/nodes/scatter-reduce.h"

namespace pyvai {

static void bindScatterReduce(nb::module_& m)
{
    using C = vai::node::ScatterReduce::Config;
    bindNode<vai::node::ScatterReduce>(
        m,
        "ScatterReduceNode",
        "torch.scatter_reduce of in0's rows into a zero [S, ...] tensor on dim 0, "
        "reduce 'mean' (mean=True) or 'sum'. `segments` is the uint32 table "
        "pyvai.sparse_segments(index, S) builds (Tensor.from_u32): S + 1 offsets, then "
        "the rows sorted by segment. include_self is torch's flag: a mean with it "
        "divides by count + 1, counting the zero scattered into (TRELLIS "
        "SparseDownsample); an empty segment is 0.",
        field("mean", &C::mean),
        required("include_self", &C::includeSelf));
}
PYVAI_NODE_BINDING(bindScatterReduce);

}   // namespace pyvai
