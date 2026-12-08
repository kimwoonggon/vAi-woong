#include "python/bindings/nodes/bind-node.h"
#include "models/experimental/splat/nodes/rasterize.h"
#include <cstdint>

namespace pyvai {

static void bindRasterize(nb::module_& m)
{
    using C = model::experimental::splat::node::Rasterize::Config;
    bindNode<model::experimental::splat::node::Rasterize>(
        m,
        "RasterizeNode",
        "Gaussian splat per-tile front-to-back blending. Inputs keys [C, 2] and values [C] "
        "sorted by (tile, depth) (RadixSortNode's), count [>= 1] (BinningNode's stats), geom "
        "[N, 8] and rgb [N, 4] (PreprocessNode's). Output out0 [height, width, 4] fp32 RGBA: "
        "(color + T * background, 1 - T), 16x16 tiles, alpha clamped to 0.99, skipped below "
        "1/255, stopping before T reaches 1e-4.",
        required("width", &C::width).check([](uint32_t v) { return v > 0u; }, "must be > 0"),
        required("height", &C::height).check([](uint32_t v) { return v > 0u; }, "must be > 0"),
        field("bg_r", &C::bgR),
        field("bg_g", &C::bgG),
        field("bg_b", &C::bgB));
}
PYVAI_MODEL_NODE_BINDING(splat, bindRasterize);

}   // namespace pyvai
