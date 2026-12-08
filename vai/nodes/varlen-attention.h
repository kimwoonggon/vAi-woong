#ifndef VAI_NODES_VARLEN_ATTENTION_H
#define VAI_NODES_VARLEN_ATTENTION_H

#include "common.h"

namespace vai::node {

/*=============================================================================
  VarlenAttention - non-causal self-attention within variable-length token
                    sets (block-diagonal; flash_attn_varlen / xformers
                    BlockDiagonalMask)
  Input:  Q, K, V    [T, H, D] each, token-major; or with packedQKV, Q alone
                     as [T, 3, H, D] (TRELLIS's qkv feats)
          sequences  [S + 1 + T] uint32 bits in an F32 tensor: S + 1 offsets,
                     then the token rows sorted by set (the ScatterReduce
                     table: pyvai.sparse_segments(set of each token, S))
  Output: out0       [T, H, D], token-major, in the tokens' own order
          out0[t, h] = softmax(scale * Q[t, h] . K[u, h]) V[u, h] over the
                       tokens u of t's set

  Each set attends only to itself: TRELLIS's swin windows (SparseWindowed-
  ScaledDotProductSelfAttention: a voxel's window is its shifted coordinates
  floor-divided by the window size; vai::sparse::windows builds the table) or
  any packed varlen batch. The table carries the permutation, so the node
  reads and writes the tokens where they are: no gather into window order and
  back. An empty set is skipped; a token in no set keeps out0 unwritten.

  Attention cannot do this: its leading axes are equal-length sequences and
  its key count and causal mask are one for the whole dispatch, so padded
  windows would let the padding into each softmax.

  The kernel is scalar flash attention (online softmax, fp32 accumulation,
  fp16 operands widened): a workgroup of 64 threads per (set, head, query
  block) holds 32 of the set's queries, two threads splitting each query's D
  (64 queries, one per thread, when D % 8 != 0 or D < 32), and streams the
  set's keys 8 at a time through shared memory; four query blocks of a set
  run side by side. D <= 128, a multiple of 4.
  scale 0 means 1 / sqrt(D).
=============================================================================*/
class VarlenAttention : public vai::Node
{
    eva::ComputePipeline pipe;
    eva::DescriptorSet descSet;
    uint32_t tokens_ = 0, sets_ = 0;
    uint32_t lanes_ = 1, kt_ = 8;

public:
    struct Config
    {
        uint32_t numHeads;
        uint32_t headDim;
        float scale = 0.0f;       // 0: 1 / sqrt(headDim)
        bool packedQKV = false;   // Q is [T, 3, H, D]; no K / V inputs
    } config_;

    VarlenAttention(Config config);
    void prepare() override;
    void run(eva::CommandBuffer cmdBuff) override;
};


inline VarlenAttention::VarlenAttention(Config config)
: config_(config)
{
    VAI_ASSERT(config_.numHeads > 0);
    VAI_ASSERT(config_.headDim > 0 && config_.headDim <= 128 && config_.headDim % 4 == 0);
    addSlot("out0", NodeSlot::output);
    addSlot("Q", NodeSlot::input);
    if (!config_.packedQKV)
    {
        addSlot("K", NodeSlot::input);
        addSlot("V", NodeSlot::input);
    }
    addSlot("sequences", NodeSlot::input);
}

inline void VarlenAttention::prepare()
{
    const Dtype oDtype = (oDtype_ == Dtype::None) ? oDefaultDtype() : oDtype_;
    const Tensor& Q = (*this)["Q"];
    const Tensor& table = (*this)["sequences"];
    VAI_ASSERT(Q.validShape() && table.validShape());
    VAI_ASSERT(table.dtype() == Dtype::Fp32 && "VarlenAttention: the table is uint32 bits in an F32 tensor");

    const uint32_t H = config_.numHeads, D = config_.headDim;
    tokens_ = Q.shape()[0];
    if (config_.packedQKV)
        VAI_ASSERT(Q.isShapeOf(tokens_, 3, H, D));
    else
    {
        VAI_ASSERT(Q.isShapeOf(tokens_, H, D));
        VAI_ASSERT((*this)["K"].isShapeOf(tokens_, H, D) && (*this)["K"].dtype() == Q.dtype());
        VAI_ASSERT((*this)["V"].isShapeOf(tokens_, H, D) && (*this)["V"].dtype() == Q.dtype());
    }
    const uint64_t tableLen = table.numElements();
    VAI_ASSERT(tableLen >= uint64_t(tokens_) + 2 && "VarlenAttention: sequences is [S + 1 + T]");
    sets_ = uint32_t(tableLen - tokens_ - 1);

    // Registers, not arithmetic, bound this kernel on a scalar GPU: q and the
    // O accumulator are D floats each per thread, plus KT scores. Two lanes
    // split D when it divides into 8-float halves; a sweep of KT 4 / 8 / 16 and
    // 1 / 2 lanes on an Apple M3 Pro stayed within noise of each other.
    lanes_ = D % 8u == 0u && D >= 32u ? 2u : 1u;
    kt_ = 8u;

    // clang-format off
    pipe = pipelinePool().request("varlen-attention", {
        eva::constant_id<0>(D),                                  // D
        eva::constant_id<1>(kt_),                                // KT: keys per shared tile
        eva::constant_id<3>(lanes_),                             // LANES: threads per query
        eva::constant_id<2>(config_.packedQKV),                  // packedQKV
        eva::constant_id<SPEC_ID_TYPE_O>(oDtype),                // typeO
        eva::constant_id<SPEC_ID_TYPE_I>(Q.dtype())              // typeI (Q, K, V)
    });
    // clang-format on
    if (!descSet)
        descSet = gVaiDestSetPool(pipe.descSetLayout(0));

    (*this)["out0"] = Tensor({ tokens_, H, D }, oDtype);
}

inline void VarlenAttention::run(eva::CommandBuffer cmdBuff)
{
    auto outBuf = (*this)["out0"].buffer();
    auto qBuf = (*this)["Q"].buffer();
    auto kBuf = config_.packedQKV ? qBuf : (*this)["K"].buffer();
    auto vBuf = config_.packedQKV ? qBuf : (*this)["V"].buffer();
    auto tableBuf = (*this)["sequences"].buffer();

    descSet.write({ outBuf, qBuf, kBuf, vBuf, tableBuf });

    const float scale = config_.scale != 0.0f ? config_.scale : 1.0f / std::sqrt(float(config_.headDim));
    struct
    {
        uint32_t T, S, H;
        float scaleLog2e;
    } constants = { tokens_, sets_, config_.numHeads, scale * 1.44269504088896340736f };

    cmdBuff.bindPipeline(pipe)
        .bindDescSets({ descSet })
        .setPushConstants(0, sizeof(constants), &constants)
        .dispatch(std::min(sets_, device().maxComputeWorkGroupCount()[0]), config_.numHeads, 4u)
        .barrier(eva::SYNC_SCOPE::COMPUTE_WRITE / outBuf / eva::SYNC_SCOPE::COMPUTE_READ);
}

}   // namespace vai::node

#endif   // VAI_NODES_VARLEN_ATTENTION_H
