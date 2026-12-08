#ifndef EXPERIMENTAL_SPLAT_NODES_RASTERIZE_H
#define EXPERIMENTAL_SPLAT_NODES_RASTERIZE_H

#include "models/experimental/splat/kernels.h"

namespace model::experimental::splat::node {

/*=============================================================================
  Rasterize - per-tile front-to-back alpha blending of tile-sorted Gaussians
  Inputs:
    keys   [C, 2]  raw uint32, sorted by (tile id, depth) (RadixSort's output)
    values [C]     raw uint32 Gaussian index, in the same order
    count  [>= 1]  raw uint32; count[0] valid pairs (Binning's stats)
    geom   [N, 8], rgb [N, 4]   Preprocess's
  Output:
    out0 [height, width, 4]  fp32 RGBA: (color + T * background, 1 - T)

  First each tile's [start, end) in the sorted pairs, then one workgroup per
  16x16 tile blends its Gaussians at the pixel centres (x + 0.5, y + 0.5):
  alpha = min(0.99, opacity exp(-sigma)), skipped below 1/255; a pixel stops
  before the Gaussian that would take its transmittance T to 1e-4 or below.
=============================================================================*/
class Rasterize : public vai::Node
{
    eva::ComputePipeline fillPipe_, rangesPipe_, blendPipe_;
    eva::DescriptorSet fillDs_, rangesDs_, blendDs_;
    uint32_t capacity_ = 0;

public:
    struct Config
    {
        uint32_t width = 0;
        uint32_t height = 0;
        float bgR = 0.0f;   // background
        float bgG = 0.0f;
        float bgB = 0.0f;
    };
    const Config config_;

    explicit Rasterize(Config config);
    void prepare() override;
    void run(eva::CommandBuffer cmd) override;

    uint32_t numTiles() const { return tilesAlong(config_.width) * tilesAlong(config_.height); }
};


inline Rasterize::Rasterize(Config config)
: config_(config)
{
    VAI_ASSERT(config_.width > 0 && config_.height > 0);
    for (auto name : { "keys", "values", "count", "geom", "rgb" })
        addSlot(name, vai::NodeSlot::input);
    addSlot("out0", vai::NodeSlot::output);
    addSlot("ranges", vai::NodeSlot::temporary);
}

inline void Rasterize::prepare()
{
    const auto& keys = (*this)["keys"];
    VAI_ASSERT(keys.shape().size() == 2 && keys.shape()[1] == 2);
    capacity_ = keys.shape()[0];
    VAI_ASSERT((*this)["values"].numElements() == capacity_);
    VAI_ASSERT((*this)["count"].numElements() >= 1);
    VAI_ASSERT((*this)["geom"].numElements() == (*this)["rgb"].numElements() * 2);
    VAI_ASSERT(tilesAlong(config_.width) <= device().maxComputeWorkGroupCount()[0]);
    VAI_ASSERT(tilesAlong(config_.height) <= device().maxComputeWorkGroupCount()[1]);

    if (!fillPipe_)
    {
        fillPipe_ = pipelinePool().request(EXPERIMENTAL_SPLAT_SHADER_OUTPUT_DIR, "fill", {}, {});
        rangesPipe_ = pipelinePool().request(EXPERIMENTAL_SPLAT_SHADER_OUTPUT_DIR, "tile-ranges", {}, {});
        blendPipe_ = pipelinePool().request(EXPERIMENTAL_SPLAT_SHADER_OUTPUT_DIR, "rasterize", {}, {});
        fillDs_ = vai::gVaiDestSetPool(fillPipe_.descSetLayout(0));
        rangesDs_ = vai::gVaiDestSetPool(rangesPipe_.descSetLayout(0));
        blendDs_ = vai::gVaiDestSetPool(blendPipe_.descSetLayout(0));
    }

    (*this)["out0"] = vai::Tensor({ config_.height, config_.width, 4 }, vai::Dtype::Fp32);
    (*this)["ranges"] = vai::Tensor({ numTiles(), 2 }, vai::Dtype::Fp32);
}

inline void Rasterize::run(eva::CommandBuffer cmd)
{
    auto ranges = (*this)["ranges"].buffer();
    auto count = (*this)["count"].buffer();

    fillDs_.write({ ranges });
    struct
    {
        uint32_t n, offset, value;
    } fill = { numTiles() * 2, 0, 0 };
    cmd.bindPipeline(fillPipe_).bindDescSets({ fillDs_ }).setPushConstants(0, sizeof(fill), &fill);
    dispatchLinear(cmd, device(), CEIL_DIV(fill.n, 256u));
    passBarrier(cmd);

    rangesDs_.write({ (*this)["keys"].buffer(), ranges, count });
    cmd.bindPipeline(rangesPipe_).bindDescSets({ rangesDs_ });
    dispatchLinear(cmd, device(), CEIL_DIV(capacity_, 256u));
    passBarrier(cmd);

    blendDs_.write({
        (*this)["values"].buffer(),
        ranges,
        (*this)["geom"].buffer(),
        (*this)["rgb"].buffer(),
        (*this)["out0"].buffer(),
    });
    struct
    {
        uint32_t width, height, tilesX;
        float bgR, bgG, bgB;
    } pc = { config_.width, config_.height, tilesAlong(config_.width), config_.bgR, config_.bgG, config_.bgB };
    cmd.bindPipeline(blendPipe_).bindDescSets({ blendDs_ }).setPushConstants(0, sizeof(pc), &pc);
    cmd.dispatch(tilesAlong(config_.width), tilesAlong(config_.height));
    nodeEndBarrier(cmd);
}

}   // namespace model::experimental::splat::node

#endif   // EXPERIMENTAL_SPLAT_NODES_RASTERIZE_H
