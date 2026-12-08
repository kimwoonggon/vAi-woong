#include "python/bindings/nodes/bind-node.h"
#include "vai/nodes/varlen-attention.h"

namespace pyvai {

static void bindVarlenAttention(nb::module_& m)
{
    using C = vai::node::VarlenAttention::Config;
    bindNode<vai::node::VarlenAttention>(
        m,
        "VarlenAttentionNode",
        "Non-causal self-attention within variable-length token sets (block diagonal, "
        "as flash_attn_varlen): Q, K, V are [T, num_heads, head_dim] token-major (or Q "
        "alone [T, 3, num_heads, head_dim] with packed_qkv); `sequences` is the uint32 "
        "set table pyvai.sparse_windows / pyvai.sparse_segments build (Tensor.from_u32). "
        "out0 is [T, num_heads, head_dim] in the tokens' own order. scale 0 is "
        "1 / sqrt(head_dim); head_dim <= 128, a multiple of 4.",
        required("num_heads", &C::numHeads).check(atLeast(1u), "must be >= 1"),
        required("head_dim", &C::headDim)
            .check([](uint32_t d) { return d >= 4 && d <= 128 && d % 4 == 0; }, "must be a multiple of 4 in [4, 128]"),
        field("scale", &C::scale),
        field("packed_qkv", &C::packedQKV));
}
PYVAI_NODE_BINDING(bindVarlenAttention);

}   // namespace pyvai
