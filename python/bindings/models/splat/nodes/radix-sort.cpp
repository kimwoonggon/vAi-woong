#include "python/bindings/nodes/bind-node.h"
#include "models/experimental/splat/nodes/radix-sort.h"
#include <cstdint>

namespace pyvai {

static void bindRadixSort(nb::module_& m)
{
    using C = model::experimental::splat::node::RadixSort::Config;
    bindNode<model::experimental::splat::node::RadixSort>(
        m,
        "RadixSortNode",
        "Stable ascending LSD radix sort of 64-bit keys with a uint32 payload. Inputs keys "
        "[C, 2] raw uint32 (low word, high word), values [C] raw uint32, count [>= 1] raw "
        "uint32 (count[0] pairs are sorted). Outputs sorted_keys [C, 2], sorted_values [C]; "
        "past count[0] undefined. Sorts bits [0, key_bits); higher bits must be zero.",
        field("key_bits", &C::keyBits).check([](uint32_t v) { return v >= 1u && v <= 64u; }, "must be in [1, 64]"));
}
PYVAI_MODEL_NODE_BINDING(splat, bindRadixSort);

}   // namespace pyvai
