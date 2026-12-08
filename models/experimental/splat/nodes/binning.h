#ifndef EXPERIMENTAL_SPLAT_NODES_BINNING_H
#define EXPERIMENTAL_SPLAT_NODES_BINNING_H

#include "models/experimental/splat/kernels.h"

namespace model::experimental::splat::node {

/*=============================================================================
  Binning - one (tile << 32 | depth, Gaussian) pair per tile a Gaussian covers
  Inputs: geom [N, 8], depth [N], tiles [N] (Preprocess's)
  Outputs:
    keys   [capacity, 2]  raw uint32 (depth bits, tile id): the 64-bit key's
                          low and high words, tile id = ty * tilesX + tx
    values [capacity]     raw uint32 Gaussian index
    stats  [4]            raw uint32 (pairs written, pairs asked for, capacity, 0)

  An exclusive scan of tiles places each Gaussian's pairs; it writes them row-
  major over its tile rectangle. The pair count is known only on the GPU, so
  the outputs hold `capacity` pairs and stats[0] says how many are valid: the
  sort and the rasterizer read it there. Pairs past the capacity are dropped
  (the image then misses them); stats[0] < stats[1] reports it, and a caller
  re-renders with a larger capacity. capacity 0 sizes it as 8 pairs per Gaussian.
=============================================================================*/
class Binning : public vai::Node
{
    eva::ComputePipeline emitPipe_;
    eva::DescriptorSet emitDs_;
    ExclusiveScan scan_;
    uint32_t n_ = 0, capacity_ = 0;

public:
    struct Config
    {
        uint32_t width = 0;
        uint32_t height = 0;
        uint32_t capacity = 0;   // pairs; 0: 8 per Gaussian
    };
    const Config config_;

    static constexpr uint32_t kAutoPairsPerGaussian = 8;

    explicit Binning(Config config);
    void prepare() override;
    void run(eva::CommandBuffer cmd) override;

    uint32_t capacity() const { return capacity_; }
};


inline Binning::Binning(Config config)
: config_(config)
{
    VAI_ASSERT(config_.width > 0 && config_.height > 0);
    for (auto name : { "geom", "depth", "tiles" })
        addSlot(name, vai::NodeSlot::input);
    for (auto name : { "keys", "values", "stats" })
        addSlot(name, vai::NodeSlot::output);
    addSlot("offsets", vai::NodeSlot::temporary);
    addSlot("scratch", vai::NodeSlot::temporary);
}

inline void Binning::prepare()
{
    const auto& tiles = (*this)["tiles"];
    n_ = uint32_t(tiles.numElements());
    VAI_ASSERT(n_ > 0);
    VAI_ASSERT((*this)["geom"].numElements() == size_t(n_) * 8);
    VAI_ASSERT((*this)["depth"].numElements() == n_);

    const uint64_t wanted =
        config_.capacity ? config_.capacity : std::max<uint64_t>(uint64_t(n_) * kAutoPairsPerGaussian, 4096);
    // Offsets and slots are uint32 in the shaders; keys take 8 bytes a pair.
    capacity_ = uint32_t(std::min<uint64_t>(wanted, 0x7fffffffu / 2));

    if (!emitPipe_)
    {
        emitPipe_ = pipelinePool().request(EXPERIMENTAL_SPLAT_SHADER_OUTPUT_DIR, "emit-keys", {}, {});
        emitDs_ = vai::gVaiDestSetPool(emitPipe_.descSetLayout(0));
    }
    scan_.plan(pipelinePool(), n_);

    (*this)["keys"] = vai::Tensor({ capacity_, 2 }, vai::Dtype::Fp32);
    (*this)["values"] = vai::Tensor({ capacity_ }, vai::Dtype::Fp32);
    (*this)["stats"] = vai::Tensor({ 4 }, vai::Dtype::Fp32);
    (*this)["offsets"] = vai::Tensor({ n_ }, vai::Dtype::Fp32);
    (*this)["scratch"] = vai::Tensor({ scan_.scratchWords() }, vai::Dtype::Fp32);
}

inline void Binning::run(eva::CommandBuffer cmd)
{
    auto offsets = (*this)["offsets"].buffer();
    scan_.bind((*this)["tiles"].buffer(), offsets, (*this)["scratch"].buffer());
    scan_.record(cmd, device());

    emitDs_.write({
        (*this)["geom"].buffer(),
        (*this)["depth"].buffer(),
        (*this)["tiles"].buffer(),
        offsets,
        (*this)["keys"].buffer(),
        (*this)["values"].buffer(),
        (*this)["stats"].buffer(),
    });
    struct
    {
        uint32_t n, tilesX, capacity;
    } pc = { n_, tilesAlong(config_.width), capacity_ };
    cmd.bindPipeline(emitPipe_).bindDescSets({ emitDs_ }).setPushConstants(0, sizeof(pc), &pc);
    dispatchLinear(cmd, device(), CEIL_DIV(n_, 256u));
    nodeEndBarrier(cmd);
}

}   // namespace model::experimental::splat::node

#endif   // EXPERIMENTAL_SPLAT_NODES_BINNING_H
