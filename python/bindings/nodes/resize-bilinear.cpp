#include "python/bindings/nodes/bind-node.h"
#include "vai/nodes/resize-bilinear.h"
#include <cstdint>

namespace pyvai {

static void bindResizeBilinear(nb::module_& m)
{
    nb::class_<vai::node::ResizeBilinear, vai::Node>(m, "ResizeBilinearNode")
        .def(
            "__init__",
            [](vai::node::ResizeBilinear* self, uint32_t outH, uint32_t outW) {
                requireCurrentNet("ResizeBilinearNode");
                if (outH == 0u || outW == 0u)
                    throw nb::value_error("ResizeBilinearNode: out_h and out_w must be >= 1");
                new (self) vai::node::ResizeBilinear({ outH, outW });
            },
            nb::arg("out_h"), nb::arg("out_w"),
            "Bilinear resize of [..., C, H, W] to [..., C, out_h, out_w] (align_corners=False, no antialiasing).");
}
PYVAI_NODE_BINDING(bindResizeBilinear);

}   // namespace pyvai
