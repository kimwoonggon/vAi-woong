#ifndef EXPERIMENTAL_SPLAT_NODES_RADIX_SORT_H
#define EXPERIMENTAL_SPLAT_NODES_RADIX_SORT_H

#include "models/experimental/splat/kernels.h"

namespace model::experimental::splat::node {

/*=============================================================================
  RadixSort - stable ascending sort of 64-bit keys with a 32-bit payload
  Inputs:
    keys   [C, 2]  raw uint32 (low word, high word) per key
    values [C]     raw uint32 payload
    count  [>= 1]  raw uint32; count[0] <= C pairs are sorted (Binning's stats)
  Outputs:
    sorted_keys [C, 2], sorted_values [C]: the first count[0] pairs sorted by
    key, equal keys in input order; the rest undefined.

  LSD radix, 8 bits a pass over the low keyBits bits (higher bits must be zero):
  per pass a 256-bin histogram per block of 4096 pairs, one exclusive scan of
  all histograms (bin-major), then a stable scatter. The count lives on the
  GPU, so every pass dispatches for C and the blocks past count[0] leave early.
=============================================================================*/
class RadixSort : public vai::Node
{
    eva::ComputePipeline countPipe_, scatterPipe_;
    std::vector<eva::DescriptorSet> countDs_, scatterDs_;
    ExclusiveScan scan_;
    uint32_t capacity_ = 0, blocks_ = 0;

public:
    struct Config
    {
        uint32_t keyBits = 64;   // sort on bits [0, keyBits); 1..64
    };
    const Config config_;

    static constexpr uint32_t kBlock = 4096;   // radix-count.comp / radix-scatter.comp

    explicit RadixSort(Config config);
    void prepare() override;
    void run(eva::CommandBuffer cmd) override;

    uint32_t passes() const { return CEIL_DIV(config_.keyBits, 8u); }
};


inline RadixSort::RadixSort(Config config)
: config_(config)
{
    VAI_ASSERT(config_.keyBits >= 1 && config_.keyBits <= 64);
    for (auto name : { "keys", "values", "count" })
        addSlot(name, vai::NodeSlot::input);
    for (auto name : { "sorted_keys", "sorted_values" })
        addSlot(name, vai::NodeSlot::output);
    for (auto name : { "alt_keys", "alt_values", "hist", "scratch" })
        addSlot(name, vai::NodeSlot::temporary);
}

inline void RadixSort::prepare()
{
    const auto& keys = (*this)["keys"];
    VAI_ASSERT(keys.shape().size() == 2 && keys.shape()[1] == 2);
    capacity_ = keys.shape()[0];
    VAI_ASSERT(capacity_ > 0);
    VAI_ASSERT((*this)["values"].numElements() == capacity_);
    VAI_ASSERT((*this)["count"].numElements() >= 1);
    blocks_ = CEIL_DIV(capacity_, kBlock);
    VAI_ASSERT(uint64_t(blocks_) * 256 <= 0xffffffffu);

    if (!countPipe_)
    {
        countPipe_ = pipelinePool().request(EXPERIMENTAL_SPLAT_SHADER_OUTPUT_DIR, "radix-count", {}, {});
        scatterPipe_ = pipelinePool().request(EXPERIMENTAL_SPLAT_SHADER_OUTPUT_DIR, "radix-scatter", {}, {});
    }
    while (countDs_.size() < passes())
    {
        countDs_.push_back(vai::gVaiDestSetPool(countPipe_.descSetLayout(0)));
        scatterDs_.push_back(vai::gVaiDestSetPool(scatterPipe_.descSetLayout(0)));
    }
    scan_.plan(pipelinePool(), blocks_ * 256);

    (*this)["sorted_keys"] = vai::Tensor({ capacity_, 2 }, vai::Dtype::Fp32);
    (*this)["sorted_values"] = vai::Tensor({ capacity_ }, vai::Dtype::Fp32);
    const bool ping = passes() > 1;
    (*this)["alt_keys"] = ping ? vai::Tensor({ capacity_, 2 }, vai::Dtype::Fp32) : vai::Tensor{};
    (*this)["alt_values"] = ping ? vai::Tensor({ capacity_ }, vai::Dtype::Fp32) : vai::Tensor{};
    (*this)["hist"] = vai::Tensor({ blocks_ * 256 }, vai::Dtype::Fp32);
    (*this)["scratch"] = vai::Tensor({ scan_.scratchWords() }, vai::Dtype::Fp32);
}

inline void RadixSort::run(eva::CommandBuffer cmd)
{
    const uint32_t p = passes();
    auto hist = (*this)["hist"].buffer();
    auto count = (*this)["count"].buffer();
    scan_.bind(hist, hist, (*this)["scratch"].buffer());

    // Pass i reads what pass i - 1 wrote (the inputs first) and writes the outputs
    // when p - i is even, so the last pass lands in them.
    auto keysAt = [&](uint32_t i) {
        if (i == 0)
            return (*this)["keys"].buffer();
        return (p - i) % 2 == 0 ? (*this)["sorted_keys"].buffer() : (*this)["alt_keys"].buffer();
    };
    auto valuesAt = [&](uint32_t i) {
        if (i == 0)
            return (*this)["values"].buffer();
        return (p - i) % 2 == 0 ? (*this)["sorted_values"].buffer() : (*this)["alt_values"].buffer();
    };

    for (uint32_t i = 1; i <= p; ++i)
    {
        const uint32_t bit = 8 * (i - 1);
        struct
        {
            uint32_t word, shift, blocks;
        } pc = { bit / 32, bit % 32, blocks_ };

        countDs_[i - 1].write({ keysAt(i - 1), hist, count });
        cmd.bindPipeline(countPipe_).bindDescSets({ countDs_[i - 1] }).setPushConstants(0, sizeof(pc), &pc);
        dispatchLinear(cmd, device(), blocks_);
        passBarrier(cmd);

        scan_.record(cmd, device());

        scatterDs_[i - 1].write({ keysAt(i - 1), valuesAt(i - 1), keysAt(i), valuesAt(i), hist, count });
        cmd.bindPipeline(scatterPipe_).bindDescSets({ scatterDs_[i - 1] }).setPushConstants(0, sizeof(pc), &pc);
        dispatchLinear(cmd, device(), blocks_);
        passBarrier(cmd);
    }
    nodeEndBarrier(cmd);
}

}   // namespace model::experimental::splat::node

#endif   // EXPERIMENTAL_SPLAT_NODES_RADIX_SORT_H
