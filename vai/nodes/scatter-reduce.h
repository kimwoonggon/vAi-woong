#ifndef VAI_NODES_SCATTER_REDUCE_H
#define VAI_NODES_SCATTER_REDUCE_H

#include "common.h"

namespace vai::node {

/*=============================================================================
  ScatterReduce - sum or mean of rows into segments, as torch.scatter_reduce
                  on dim 0 into a zero tensor
  Input:  in0      [N, d1, .., d(r-1)]   fp32 or fp16
          segments [S + 1 + N]           uint32 bits in an F32 tensor: S + 1
                                         offsets, then rows sorted by segment
                                         (vai::sparse::segmentsFromIndex)
  Output: out0     [S, d1, .., d(r-1)]
          sum:  out0[s] = sum of in0[r] over the rows r of segment s
          mean: out0[s] = that sum / (count(s) + includeSelf), 0 when empty

  Segment s owns rows[off[s] .. off[s + 1]). S comes from the table's length
  and in0's rows, so a new voxel set only re-prepares. Rows add in table
  order in fp32, whatever the I/O dtypes, one thread per (segment, 4 columns):
  no atomics, and the same result on every run.

  includeSelf is torch's flag for the zero tensor scattered into: with it a
  mean also counts that zero, dividing by count + 1. TRELLIS SparseDownsample
  calls torch.scatter_reduce(zeros, reduce="mean") with the default
  include_self=True, so its pooled features are sum / (count + 1), not the
  plain mean. A sum is the same either way.
=============================================================================*/
class ScatterReduce : public Node
{
    eva::ComputePipeline pipe;
    eva::DescriptorSet descSet;
    uint32_t vecElems = 0;   // elements one thread reduces: 4, 2 or 1
    uint32_t rowUnits = 0;   // a row in vecElems units
    uint32_t segments = 0;   // S
    uint32_t srcRows = 0;    // N

public:
    struct Config
    {
        bool mean = true;          // false: sum
        bool includeSelf = true;   // mean divides by count + 1 (torch's default; TRELLIS SparseDownsample)
    } config_;

    ScatterReduce();
    ScatterReduce(Config config);
    void prepare() override;
    void run(eva::CommandBuffer cmdBuff) override;
};


inline ScatterReduce::ScatterReduce()
: ScatterReduce(Config())
{
}

inline ScatterReduce::ScatterReduce(Config config)
: config_(config)
{
    addSlot("out0", NodeSlot::output);
    addSlot("in0", NodeSlot::input);
    addSlot("segments", NodeSlot::input);
}

inline void ScatterReduce::prepare()
{
    const Dtype oDtype = (oDtype_ == Dtype::None) ? oDefaultDtype() : oDtype_;
    const Tensor& src = (*this)["in0"];
    const Tensor& table = (*this)["segments"];
    VAI_ASSERT(src.validShape() && table.validShape());
    VAI_ASSERT(table.dtype() == Dtype::Fp32 && "ScatterReduce: the table is uint32 bits in an F32 tensor");

    const auto& srcShape = src.shape();
    VAI_ASSERT(!srcShape.empty());
    srcRows = srcShape[0];
    const uint64_t tableLen = table.numElements();
    VAI_ASSERT(tableLen >= uint64_t(srcRows) + 1 && "ScatterReduce: segments is [S + 1 + N]");
    segments = uint32_t(tableLen - srcRows - 1);
    VAI_ASSERT(segments > 0);

    const uint64_t rowElems = src.numElements() / srcRows;
    vecElems = rowElems % 4 == 0 ? 4 : rowElems % 2 == 0 ? 2 : 1;
    rowUnits = uint32_t(rowElems / vecElems);

    std::vector<uint32_t> outShape = srcShape;
    outShape[0] = segments;
    (*this)["out0"] = Tensor(std::move(outShape), oDtype);

    // clang-format off
    pipe = pipelinePool().request("scatter-reduce", {
        eva::constant_id<0>(vecElems),                  // vecElems
        eva::constant_id<1>(config_.mean),              // mean
        eva::constant_id<2>(config_.includeSelf),       // includeSelf
        eva::constant_id<SPEC_ID_TYPE_O>(oDtype),       // typeO
        eva::constant_id<SPEC_ID_TYPE_I>(src.dtype())   // typeI
    });
    // clang-format on
    if (!descSet)
        descSet = gVaiDestSetPool(pipe.descSetLayout(0));
}

inline void ScatterReduce::run(eva::CommandBuffer cmdBuff)
{
    auto outBuf = (*this)["out0"].buffer();
    auto srcBuf = (*this)["in0"].buffer();
    auto tableBuf = (*this)["segments"].buffer();

    struct
    {
        uint32_t rowUnits, segments;
    } constants = { rowUnits, segments };

    descSet.write({ outBuf, srcBuf, tableBuf });
    cmdBuff.bindPipeline(pipe)
        .bindDescSets({ descSet })
        .setPushConstants(0, sizeof(constants), &constants)
        .dispatch(CEIL_DIV(rowUnits, 64u), std::min(segments, device().maxComputeWorkGroupCount()[1]))
        .barrier(eva::SYNC_SCOPE::COMPUTE_WRITE / outBuf / eva::SYNC_SCOPE::COMPUTE_READ);
}

}   // namespace vai::node

#endif   // VAI_NODES_SCATTER_REDUCE_H
