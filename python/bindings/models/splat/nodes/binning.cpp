#include "python/bindings/nodes/bind-node.h"
#include "models/experimental/splat/nodes/binning.h"
#include <cstdint>

namespace pyvai {

static void bindBinning(nb::module_& m)
{
    using C = model::experimental::splat::node::Binning::Config;
    bindNode<model::experimental::splat::node::Binning>(
        m,
        "BinningNode",
        "Gaussian splat tile binning. Inputs geom, depth, tiles (PreprocessNode's). Outputs "
        "keys [capacity, 2] raw uint32 (depth bits, tile id), values [capacity] raw uint32 "
        "Gaussian index, stats [4] raw uint32 (pairs written, pairs needed, capacity, 0). "
        "capacity 0 means 8 pairs per Gaussian; pairs past it are dropped.",
        required("width", &C::width).check([](uint32_t v) { return v > 0u; }, "must be > 0"),
        required("height", &C::height).check([](uint32_t v) { return v > 0u; }, "must be > 0"),
        field("capacity", &C::capacity));
}
PYVAI_MODEL_NODE_BINDING(splat, bindBinning);

}   // namespace pyvai
