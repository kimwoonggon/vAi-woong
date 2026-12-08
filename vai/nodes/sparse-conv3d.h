#ifndef VAI_NODES_SPARSE_CONV3D_H
#define VAI_NODES_SPARSE_CONV3D_H

#include "common.h"

namespace vai::node {

/*=============================================================================
  SparseConv3d - submanifold sparse 3D convolution over a voxel set, as an
                 implicit GEMM through a neighbour table
  Input:  in0        [N, inDim]        fp32 or fp16, one row per voxel
          neighbours [N, taps]         uint32 bits in an F32 tensor: the row of
                                       each tap's voxel, >= N (0xFFFFFFFF) when
                                       absent (vai::sparse::neighbours)
          residual   [N, outDim]       with acceptResidual, added last
  Params: weight     [outDim, taps, inDim] (or [outDim, kD, kH, kW, inDim])
          bias       [outDim]          optional: applied when the loader set it
  Output: out0       [N, outDim]
          out0[n, o] = bias[o] + sum_t sum_c in0[nb[n, t], c] * weight[o, t, c]
                       (+ residual[n, o])

  Weight layout: spconv 2.x stores a SubMConv3d / SparseConv3d weight as
  [Cout, kD, kH, kW, Cin], which is this node's layout as-is (TRELLIS
  checkpoints: e.g. slat_decoder_mesh upsample.*.conv.weight [192, 3, 3, 3,
  768]). A torch Conv3d weight [Cout, Cin, kD, kH, kW] is permuted
  (0, 2, 3, 4, 1) into it. Tap t = (i * k + j) * k + l pairs with the voxel
  at coords + (i, j, l) - k / 2, the order vai::sparse::neighbours builds; a
  1x1x1 conv is taps = 1 with the identity table (or a Linear, same weight).

  Dense Conv3d (TRELLIS SparseStructureDecoder, 16^3 -> 64^3) runs on this
  node too: a channel-last [D * H * W, C] grid with
  vai::sparse::denseNeighbours as the table is Conv3d(padding = k / 2), and
  its pixel_shuffle_3d is a RowGather (vai::sparse::pixelShuffle3dIndex)
  after reordering the upsampling conv's output channels. No second kernel to
  keep; the table costs N * 27 * 4 bytes (28 MB at 64^3).

  The kernel (sparse-conv3d.comp) is a scalar shared-memory tiled GEMM for
  devices without cooperative matrices: a workgroup owns 64 voxels x 64 (or
  32, outDim <= 32) output channels and marches over taps x inDim in 32-channel
  blocks, gathering each block's input rows through the table. A tap none of
  its 64 voxels has is skipped. inDim must be a multiple of 4. Accumulation is
  fp32; fp16 operands are widened as they are staged.
=============================================================================*/
class SparseConv3d : public vai::Node
{
    eva::ComputePipeline pipe;
    eva::DescriptorSet descSet;
    uint32_t rows_ = 0;
    uint32_t taps_ = 0;
    uint32_t wgN_ = 0;

public:
    struct Config
    {
        uint32_t inDim;
        uint32_t outDim;
        bool acceptResidual = false;   // input "residual" [N, outDim], added after the bias
    } config_;

    SparseConv3d(Config config);
    void prepare() override;
    void run(eva::CommandBuffer cmdBuff) override;

    // The loader filled it.
    bool hasBias() const { return (*this)["bias"].validShape(); }
};


inline SparseConv3d::SparseConv3d(Config config)
: config_(config)
{
    VAI_ASSERT(config_.inDim > 0 && config_.outDim > 0);
    VAI_ASSERT(config_.inDim % 4 == 0 && "SparseConv3d: inDim must be a multiple of 4");
    addSlot("out0", NodeSlot::output);
    addSlot("in0", NodeSlot::input);
    addSlot("neighbours", NodeSlot::input);
    addSlot("weight", NodeSlot::persistent);
    addSlot("bias", NodeSlot::persistent);
    if (config_.acceptResidual)
        addSlot("residual", NodeSlot::input);
}

inline void SparseConv3d::prepare()
{
    const Dtype oDtype = (oDtype_ == Dtype::None) ? oDefaultDtype() : oDtype_;
    const Tensor& inTen = (*this)["in0"];
    const Tensor& nbTen = (*this)["neighbours"];
    const Tensor& wTen = (*this)["weight"];
    VAI_ASSERT(inTen.validShape() && nbTen.validShape() && wTen.validShape());
    VAI_ASSERT(nbTen.dtype() == Dtype::Fp32 && "SparseConv3d: the table is uint32 bits in an F32 tensor");

    const auto& inShape = inTen.shape();
    VAI_ASSERT(inShape.size() == 2 && inShape[1] == config_.inDim);
    rows_ = inShape[0];
    const auto& nbShape = nbTen.shape();
    VAI_ASSERT(nbShape.size() == 2 && nbShape[0] == rows_);
    taps_ = nbShape[1];
    VAI_ASSERT(wTen.shape()[0] == config_.outDim);
    VAI_ASSERT(wTen.numElements() == uint64_t(config_.outDim) * taps_ * config_.inDim);
    const bool bias = hasBias();
    if (bias)
        VAI_ASSERT((*this)["bias"].isShapeOf(config_.outDim) && (*this)["bias"].dtype() == wTen.dtype());
    if (config_.acceptResidual)
    {
        const Tensor& rTen = (*this)["residual"];
        VAI_ASSERT(rTen.isShapeOf(rows_, config_.outDim));
        VAI_ASSERT(rTen.dtype() == oDtype);
    }

    wgN_ = config_.outDim <= 32 ? 32 : 64;

    // clang-format off
    pipe = pipelinePool().request("sparse-conv3d", {
        eva::constant_id<0>(wgN_ / 16),                     // tN: output channels per thread
        eva::constant_id<1>(bias ? 1u : 0u),                // hasBias
        eva::constant_id<2>(config_.acceptResidual),        // hasResidual
        eva::constant_id<SPEC_ID_TYPE_O>(oDtype),           // typeO (and residual)
        eva::constant_id<SPEC_ID_TYPE_I>(inTen.dtype()),    // typeI
        eva::constant_id<SPEC_ID_TYPE_W>(wTen.dtype())      // typeW (and bias)
    });
    // clang-format on
    if (!descSet)
        descSet = gVaiDestSetPool(pipe.descSetLayout(0));

    (*this)["out0"] = Tensor({ rows_, config_.outDim }, oDtype);
}

inline void SparseConv3d::run(eva::CommandBuffer cmdBuff)
{
    auto outBuf = (*this)["out0"].buffer();
    auto inBuf = (*this)["in0"].buffer();
    auto nbBuf = (*this)["neighbours"].buffer();
    auto wBuf = (*this)["weight"].buffer();
    auto bBuf = hasBias() ? (*this)["bias"].buffer() : wBuf;
    auto rBuf = config_.acceptResidual ? (*this)["residual"].buffer() : outBuf;

    descSet.write({ outBuf, inBuf, nbBuf, wBuf, bBuf, rBuf });

    struct
    {
        uint32_t N, taps, Cin, Cout;
    } constants = { rows_, taps_, config_.inDim, config_.outDim };

    cmdBuff.bindPipeline(pipe)
        .bindDescSets({ descSet })
        .setPushConstants(0, sizeof(constants), &constants)
        .dispatch(CEIL_DIV(rows_, 64u), CEIL_DIV(config_.outDim, wgN_))
        .barrier(eva::SYNC_SCOPE::COMPUTE_WRITE / outBuf / eva::SYNC_SCOPE::COMPUTE_READ);
}

}   // namespace vai::node

#endif   // VAI_NODES_SPARSE_CONV3D_H
