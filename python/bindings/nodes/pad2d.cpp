#include "python/bindings/nodes/bind-node.h"
#include "vai/nodes/pad2d.h"
#include <cstdint>
#include <string>

namespace pyvai {

static void bindPad2d(nb::module_& m)
{
    nb::class_<vai::node::Pad2d, vai::Node>(m, "Pad2dNode")
        .def(
            "__init__",
            [](vai::node::Pad2d* self, int32_t top, int32_t bottom, int32_t left, int32_t right, const std::string& mode,
               float value) {
                requireCurrentNet("Pad2dNode");
                vai::node::Pad2d::Config c;
                c.top = top, c.bottom = bottom, c.left = left, c.right = right, c.value = value;
                if (mode == "replicate")
                    c.mode = vai::node::Pad2d::Mode::Replicate;
                else if (mode == "constant")
                    c.mode = vai::node::Pad2d::Mode::Constant;
                else
                    throw nb::value_error("Pad2dNode: mode must be 'replicate' or 'constant'");
                new (self) vai::node::Pad2d(c);
            },
            nb::arg("top") = 0, nb::arg("bottom") = 0, nb::arg("left") = 0, nb::arg("right") = 0,
            nb::arg("mode") = "replicate", nb::arg("value") = 0.0f,
            "Pad (negative: crop) the last two axes of [..., C, H, W]: 'replicate' edges or a 'constant' value.");
}
PYVAI_NODE_BINDING(bindPad2d);

}   // namespace pyvai
