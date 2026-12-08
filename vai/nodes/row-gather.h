#ifndef VAI_NODES_ROW_GATHER_H
#define VAI_NODES_ROW_GATHER_H

#include "common.h"

namespace vai::node {

/*=============================================================================
  RowGather - take rows by index, as torch's in0[index] on the first axis
  Input:  in0   [R, d1, .., d(r-1)]   fp32 or fp16
          index [i0, .., i(q-1)]      uint32 indices as raw bits in an F32
                                      tensor (Tensor.from_u32)
  Output: out0  [i0, .., i(q-1), d1, .., d(r-1)]
          out0[n, ...] = in0[index[n], ...], or 0 where index[n] >= R

  A row is everything behind the first axis. An index past R writes a zero row,
  so 0xFFFFFFFF pads (e.g. a window's empty slots). The output dtype is the
  net's default (or setODtype()); in0 converts to it on the way.

  Sparse-tensor uses (TRELLIS): SparseUpsample (feats[idx], idx the downsample's
  parent of each fine voxel), SparseSubdivide (each voxel repeated 8 times), a
  window or serialization permutation and its inverse, and the 3D pixel
  shuffle of a channel-last voxel grid (see SparseConv3d).
=============================================================================*/
class RowGather : public Node
{
    eva::ComputePipeline pipe;
    eva::DescriptorSet descSet;
    uint32_t vecElems = 0;   // elements one thread moves: 4, 2 or 1
    uint32_t rowUnits = 0;   // a row in vecElems units
    uint32_t count = 0;      // gathered rows (index elements)
    uint32_t srcRows = 0;    // R

public:
    RowGather();
    void prepare() override;
    void run(eva::CommandBuffer cmdBuff) override;
};


inline RowGather::RowGather()
{
    addSlot("out0", NodeSlot::output);
    addSlot("in0", NodeSlot::input);
    addSlot("index", NodeSlot::input);
}

inline void RowGather::prepare()
{
    const Dtype oDtype = (oDtype_ == Dtype::None) ? oDefaultDtype() : oDtype_;
    const Tensor& src = (*this)["in0"];
    const Tensor& idx = (*this)["index"];
    VAI_ASSERT(src.validShape() && idx.validShape());
    VAI_ASSERT(idx.dtype() == Dtype::Fp32 && "RowGather: the index is uint32 bits in an F32 tensor");

    const auto& srcShape = src.shape();
    VAI_ASSERT(!srcShape.empty());
    srcRows = srcShape[0];
    count = uint32_t(idx.numElements());
    const uint64_t rowElems = src.numElements() / srcRows;
    vecElems = rowElems % 4 == 0 ? 4 : rowElems % 2 == 0 ? 2 : 1;
    rowUnits = uint32_t(rowElems / vecElems);

    std::vector<uint32_t> outShape = idx.shape();
    outShape.insert(outShape.end(), srcShape.begin() + 1, srcShape.end());
    (*this)["out0"] = Tensor(std::move(outShape), oDtype);

    // clang-format off
    pipe = pipelinePool().request("row-gather", {
        eva::constant_id<0>(vecElems),                  // vecElems
        eva::constant_id<SPEC_ID_TYPE_O>(oDtype),       // typeO
        eva::constant_id<SPEC_ID_TYPE_I>(src.dtype())   // typeI
    });
    // clang-format on
    if (!descSet)
        descSet = gVaiDestSetPool(pipe.descSetLayout(0));
}

inline void RowGather::run(eva::CommandBuffer cmdBuff)
{
    auto outBuf = (*this)["out0"].buffer();
    auto srcBuf = (*this)["in0"].buffer();
    auto idxBuf = (*this)["index"].buffer();

    struct
    {
        uint32_t rowUnits, count, srcRows;
    } constants = { rowUnits, count, srcRows };

    descSet.write({ outBuf, srcBuf, idxBuf });
    cmdBuff.bindPipeline(pipe)
        .bindDescSets({ descSet })
        .setPushConstants(0, sizeof(constants), &constants)
        .dispatch(CEIL_DIV(rowUnits, 64u), std::min(count, device().maxComputeWorkGroupCount()[1]))
        .barrier(eva::SYNC_SCOPE::COMPUTE_WRITE / outBuf / eva::SYNC_SCOPE::COMPUTE_READ);
}

}   // namespace vai::node

#endif   // VAI_NODES_ROW_GATHER_H
