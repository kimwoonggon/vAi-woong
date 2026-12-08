#ifndef EXPERIMENTAL_SPLAT_KERNELS_H
#define EXPERIMENTAL_SPLAT_KERNELS_H

// What the splat nodes share: the tile size, the 1D dispatch over a grid split
// across x and y, the barrier between internal passes, and the multi-level
// exclusive scan (scan-block.comp, scan-add.comp) both binning and the radix
// sort run.

#include "vai/nodes/common.h"
#include <vector>

namespace model::experimental::splat {

constexpr uint32_t kTile = 16;   // splat-common.h's SPLAT_TILE

inline uint32_t tilesAlong(uint32_t pixels)
{
    return CEIL_DIV(pixels, kTile);
}

// groups workgroups along one logical axis. Shaders rebuild the index with
// linearGroup() (splat-common.h); the tail of the last row checks its bound.
inline void dispatchLinear(eva::CommandBuffer cmd, eva::Device device, uint32_t groups)
{
    if (groups == 0)
        return;
    const uint32_t maxX = std::min<uint32_t>(device.maxComputeWorkGroupCount()[0], 65535u);
    const uint32_t x = std::min(groups, maxX);
    const uint32_t y = CEIL_DIV(groups, x);
    VAI_ASSERT(y <= device.maxComputeWorkGroupCount()[1]);
    cmd.dispatch(x, y);
}

// Between two dispatches of one node: every compute write is visible to the
// next reads, and every earlier read and write finishes before the next writes.
inline void passBarrier(eva::CommandBuffer cmd)
{
    cmd.barrier(eva::SYNC_SCOPE::COMPUTE_WRITE / eva::SYNC_SCOPE::COMPUTE_READ)
        .barrier(eva::SYNC_SCOPE::COMPUTE_WRITE / eva::SYNC_SCOPE::COMPUTE_WRITE)
        .barrier(eva::SYNC_SCOPE::COMPUTE_READ / eva::SYNC_SCOPE::COMPUTE_WRITE);
}

// At the end of a node: the outputs are ready for the next node or a readback,
// and the inputs and scratch are free for the graph to hand to a later writer.
inline void nodeEndBarrier(eva::CommandBuffer cmd)
{
    passBarrier(cmd);
    cmd.barrier(eva::SYNC_SCOPE::COMPUTE_WRITE / eva::SYNC_SCOPE::TRANSFER_SRC);
}


/////////////////////////////////////////////////////////////////////////////////////////
// ExclusiveScan - dst[i] = sum(src[j], j < i) over n uint32 words
//
// Level 0 scans src into dst in blocks of 1024 and writes each block's total to
// scratch; every further level scans the previous totals in place, until one
// block holds them all. scan-add then adds each level's scanned totals back down.
// plan() sizes the scratch (scratchWords()), which the owning node keeps in a
// temporary slot of its own; bind() then record(), any number of times.
/////////////////////////////////////////////////////////////////////////////////////////
class ExclusiveScan
{
    eva::ComputePipeline blockPipe_, addPipe_;
    std::vector<eva::DescriptorSet> blockDs_, addDs_;
    std::vector<uint32_t> sizes_;     // element count per level; sizes_[0] = n
    std::vector<uint32_t> offsets_;   // where level k's block totals (sizes_[k + 1]) sit in scratch
    uint32_t scratchWords_ = 0;

public:
    static constexpr uint32_t kBlock = 1024;

    void plan(vai::PipelinePool& pool, uint32_t n)
    {
        VAI_ASSERT(n > 0);
        if (!blockPipe_)
        {
            blockPipe_ = pool.request(EXPERIMENTAL_SPLAT_SHADER_OUTPUT_DIR, "scan-block", {}, {});
            addPipe_ = pool.request(EXPERIMENTAL_SPLAT_SHADER_OUTPUT_DIR, "scan-add", {}, {});
        }
        sizes_ = { n };
        offsets_.clear();
        scratchWords_ = 0;
        while (true)
        {
            const uint32_t blocks = CEIL_DIV(sizes_.back(), kBlock);
            offsets_.push_back(scratchWords_);
            scratchWords_ += blocks;
            if (blocks == 1)
                break;
            sizes_.push_back(blocks);
        }
        // Levels 1.. scan in place; the last level's single total is left unscanned.
        while (blockDs_.size() < sizes_.size())
            blockDs_.push_back(vai::gVaiDestSetPool(blockPipe_.descSetLayout(0)));
        while (addDs_.size() < sizes_.size())
            addDs_.push_back(vai::gVaiDestSetPool(addPipe_.descSetLayout(0)));
    }

    uint32_t scratchWords() const { return scratchWords_; }

    // After record(), scratch[totalOffset()] holds the sum of all n words.
    uint32_t totalOffset() const { return offsets_.back(); }

    // Write the bindings once per recording. dst may be src (an in-place scan).
    void bind(eva::BufferRange src, eva::BufferRange dst, eva::BufferRange scratch)
    {
        for (size_t k = 0; k < sizes_.size(); ++k)
        {
            blockDs_[k].write({ k == 0 ? src : scratch, k == 0 ? dst : scratch, scratch });
            addDs_[k].write({ k == 0 ? dst : scratch, scratch });
        }
    }

    // Record the scan over the bound buffers; may repeat within one recording.
    void record(eva::CommandBuffer cmd, eva::Device device)
    {
        const size_t levels = sizes_.size();
        for (size_t k = 0; k < levels; ++k)
        {
            struct
            {
                uint32_t n, srcOff, dstOff, sumsOff;
            } pc = { sizes_[k], k == 0 ? 0u : offsets_[k - 1], k == 0 ? 0u : offsets_[k - 1], offsets_[k] };
            cmd.bindPipeline(blockPipe_).bindDescSets({ blockDs_[k] }).setPushConstants(0, sizeof(pc), &pc);
            dispatchLinear(cmd, device, CEIL_DIV(sizes_[k], kBlock));
            passBarrier(cmd);
        }
        // Level k's elements get level k's scanned totals, from the top down: level
        // k + 1 has to be complete first, its elements being level k's totals. The
        // top level is one block, with nothing to add.
        for (size_t k = levels - 1; k-- > 0;)
        {
            struct
            {
                uint32_t n, dataOff, sumsOff;
            } pc = { sizes_[k], k == 0 ? 0u : offsets_[k - 1], offsets_[k] };
            cmd.bindPipeline(addPipe_).bindDescSets({ addDs_[k] }).setPushConstants(0, sizeof(pc), &pc);
            dispatchLinear(cmd, device, CEIL_DIV(sizes_[k], 256u));
            passBarrier(cmd);
        }
    }
};

}   // namespace model::experimental::splat

#endif   // EXPERIMENTAL_SPLAT_KERNELS_H
