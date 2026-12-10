#ifndef EXPERIMENTAL_SPLAT_GROUPS_RENDERER_H
#define EXPERIMENTAL_SPLAT_GROUPS_RENDERER_H

#include "vai/nodes/splat-preprocess.h"
#include "vai/nodes/splat-binning.h"
#include "vai/nodes/splat-radix-sort.h"
#include "vai/nodes/splat-rasterize.h"
#include <bit>

namespace model::experimental::splat {
namespace node = vai::node::splat;   // the renderer's kernels: vAi common nodes
using vai::node::splat::tilesAlong;
}

namespace model::experimental::splat::group {

/////////////////////////////////////////////////////////////////////////////////////////
// Renderer - 3D Gaussians to an RGBA image for one pinhole camera
// Inputs: means, scales, quats, opacities, colors, camera (node::Preprocess)
// Outputs: out0 [height, width, 4] fp32 RGBA, stats [4] (node::Binning)
//
// preprocess -> binning -> sort on (tile << 32 | depth) -> rasterize. The sort
// covers the 32 depth bits and as many tile-id bits as the image has tiles.
/////////////////////////////////////////////////////////////////////////////////////////
struct Renderer : public vai::NodeGroup
{
    struct Config
    {
        uint32_t width = 0;
        uint32_t height = 0;
        bool shColors = true;
        uint32_t capacity = 0;   // key/value pairs; 0: Binning's default
        float bgR = 0.0f, bgG = 0.0f, bgB = 0.0f;
        float nearPlane = 0.01f;
        float eps2d = 0.3f;
    };

    node::Preprocess preprocess;
    node::Binning binning;
    node::RadixSort sort;
    node::Rasterize rasterize;

    static uint32_t keyBits(uint32_t width, uint32_t height)
    {
        const uint32_t lastTile = tilesAlong(width) * tilesAlong(height) - 1;
        return 32 + std::max(1u, uint32_t(std::bit_width(lastTile)));
    }

    explicit Renderer(const Config& c)
    : preprocess(
          { .width = c.width, .height = c.height, .shColors = c.shColors, .nearPlane = c.nearPlane, .eps2d = c.eps2d })
    , binning({ .width = c.width, .height = c.height, .capacity = c.capacity })
    , sort({ .keyBits = keyBits(c.width, c.height) })
    , rasterize({ .width = c.width, .height = c.height, .bgR = c.bgR, .bgG = c.bgG, .bgB = c.bgB })
    {
        // clang-format off
        preprocess/"geom"  - "geom"/binning;
        preprocess/"depth" - "depth"/binning;
        preprocess/"tiles" - "tiles"/binning;
        binning/"keys"     - "keys"/sort;
        binning/"values"   - "values"/sort;
        binning/"stats"    - "count"/sort;
        sort/"sorted_keys"   - "keys"/rasterize;
        sort/"sorted_values" - "values"/rasterize;
        binning/"stats"    - "count"/rasterize;
        preprocess/"geom"  - "geom"/rasterize;
        preprocess/"rgb"   - "rgb"/rasterize;
        // clang-format on

        for (auto name : { "means", "scales", "quats", "opacities", "colors", "camera" })
            defineSlot(name, preprocess.slot(name));
        defineSlot("out0", rasterize.slot("out0"));
        defineSlot("stats", binning.slot("stats"));
    }
};

}   // namespace model::experimental::splat::group

#endif   // EXPERIMENTAL_SPLAT_GROUPS_RENDERER_H
