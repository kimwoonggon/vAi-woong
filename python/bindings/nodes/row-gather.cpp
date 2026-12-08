#include "python/bindings/nodes/bind-node.h"
#include "vai/nodes/row-gather.h"

namespace pyvai {

static void bindRowGather(nb::module_& m)
{
    bindNode<vai::node::RowGather>(
        m,
        "RowGatherNode",
        "Rows of in0 by index, as in0[index] on the first axis: out0 is index's shape "
        "followed by in0's trailing axes. `index` is a uint32 tensor (Tensor.from_u32); "
        "an index past in0's rows gives a zero row. in0 may be fp32 or fp16; out0 is "
        "the net's dtype.");
}
PYVAI_NODE_BINDING(bindRowGather);

}   // namespace pyvai
