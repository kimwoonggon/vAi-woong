#include "python/bindings/nodes/bind-node.h"
#include "models/experimental/splat/nodes/preprocess.h"
#include <cstdint>

namespace pyvai {

static void bindPreprocess(nb::module_& m)
{
    using C = model::experimental::splat::node::Preprocess::Config;
    bindNode<model::experimental::splat::node::Preprocess>(
        m,
        "PreprocessNode",
        "Gaussian splat preprocess. Inputs (fp32) means [N, 3], scales [N, 3] (log), quats "
        "[N, 4] (w, x, y, z), opacities [N] (logit), colors [N, 3] (SH degree 0, or RGB with "
        "sh_colors=False), camera [20] (world-to-camera 4x4 row-major in OpenCV axes, then "
        "fx, fy, cx, cy). Outputs geom [N, 8] (x, y, conic a, b, c, opacity, tile rect x, y "
        "as raw uint min | max << 16), depth [N], rgb [N, 4], tiles [N] (raw uint32 tile "
        "count, 0 when culled; the other outputs are written only where tiles > 0).",
        required("width", &C::width).check([](uint32_t v) { return v > 0u; }, "must be > 0"),
        required("height", &C::height).check([](uint32_t v) { return v > 0u; }, "must be > 0"),
        field("sh_colors", &C::shColors),
        field("near_plane", &C::nearPlane),
        field("eps2d", &C::eps2d));
}
PYVAI_MODEL_NODE_BINDING(splat, bindPreprocess);

}   // namespace pyvai
