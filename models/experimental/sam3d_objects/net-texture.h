/*=============================================================================
  Written by   (contributor)
  Model        SAM 3D Objects, the texture stage: the structured-latent (SLAT)
               condition (the geometry stage's DINOv2 features, pre-norm, through
               the SLAT projections: 5496 tokens), the SLAT flow model (a sparse
               U-shaped DiT: IO res blocks at the voxels' 64^3 grid, 24 cross-
               attention blocks on the 2x-pooled 32^3 tokens) and the Gaussian
               decoder slat_decoder_gs (12 swin blocks on the voxels, 32 Gaussians
               per voxel). Structure as TRELLIS (MIT); weights facebook/sam-3d-objects.
=============================================================================*/

#ifndef EXPERIMENTAL_SAM3D_OBJECTS_NET_TEXTURE_H
#define EXPERIMENTAL_SAM3D_OBJECTS_NET_TEXTURE_H

#include "groups/mot.h"
#include "groups/sparse-res.h"
#include "groups/swin.h"
#include "net.h"
#include "vai/nodes/add.h"
#include "vai/nodes/concat.h"
#include <cstdint>
#include <string>
#include <vector>


namespace model::experimental::sam3d_objects {


/////////////////////////////////////////////////////////////////////////////////////////
// TextureConfig - slat_generator.yaml, slat_decoder_gs(_4).yaml and pipeline.yaml
/////////////////////////////////////////////////////////////////////////////////////////
struct TextureConfig
{
    // condition: DINOv2 (the geometry stage's) on image / mask, crop / full, all 1374 rows
    uint32_t dinoTokens = 1374, dinoDim = 1024, projHidden = 2816;
    // flow (SLatFlowModel)
    uint32_t dim = 1024, heads = 16, blocks = 24, mlpHidden = 4096;
    uint32_t channels = 8, ioChannels = 128, freqDim = 256;
    uint32_t resolution = 64, patch = 2;
    // sampler (InferencePipeline: slat_cfg_strength 1 over t * 1000 in [0, 500], rescale_t 1)
    uint32_t steps = 25;
    float cfgStrength = 1.0f, cfgIntervalHi = 500.0f, rescaleT = 1.0f, timeScale = 1000.0f;
    // decoder (SLatGaussianDecoder)
    uint32_t decDim = 768, decHeads = 12, decBlocks = 12, decHidden = 3072, window = 8;
    uint32_t gaussians = 32;   // per voxel (slat_decoder_gs; _gs_4: 4)
    float voxelSize = 1.5f, scalingBias = 0.004f, opacityBias = 0.1f, minKernel = 0.0009f, rotationLr = 0.1f;

    uint32_t condTokens() const { return 4 * dinoTokens; }          // 5496
    uint32_t modRows() const { return 6 * blocks; }
    uint32_t decOut() const { return gaussians * 14; }              // xyz 3, dc 3, scale 3, rot 4, opacity 1

    static TextureConfig texture() { return {}; }
};


/////////////////////////////////////////////////////////////////////////////////////////
// SlatCondNet - the SLAT condition embedder past DINOv2: 5496 tokens
// Input : inDino [4, 1374, 1024] CondNet's last DINOv2 block (x_prenorm), image crop, image
//         full, mask crop, mask full; rows in vAi's order: cls, patches, registers
// Output: outCond [5496, 1024] image crop | image full | mask crop | mask full, each group
//         its 1374 rows in the input's order, group embeddings added
//
// Dino(prenorm_features): every row of x_prenorm through an affine-free LayerNorm (eps
// 1e-5, not DINOv2's own norm), then each embedder's projection (LayerNorm + SwiGLU) and
// the crop / full idx_emb. The flow reads the condition only through cross-attention
// keys / values, which carry no position, so the row order within the 5496 is free; the
// verification reorders to DINOv2's (cls, registers, patches) to compare.
/////////////////////////////////////////////////////////////////////////////////////////
struct SlatCondNet : public vai::NeuralNet
{
    vai::node::LayerNorm prenorm;
    vai::node::Slice imageRows, maskRows;
    vai::node::LayerNorm imageNorm, maskNorm;
    vai::group::GatedFeedForward imageProj, maskProj;
    vai::node::Reshape imageFlat, maskFlat;
    vai::node::Concat cond;
    vai::node::EleAffine groupEmbed;

    SlatCondNet(const vai::NeuralNetConfig& netCfg, const TextureConfig& m)
    : NeuralNet(netCfg)
    , prenorm({ .eps = 1e-5f })
    , imageRows({ .axis = 0, .start = 0, .count = 2 })
    , maskRows({ .axis = 0, .start = 2, .count = 2 })
    , imageNorm({ .eps = 1e-5f })
    , maskNorm({ .eps = 1e-5f })
    , imageProj({ .inDim = m.dinoDim, .hiddenDim = m.projHidden, .outDim = m.dim })
    , maskProj({ .inDim = m.dinoDim, .hiddenDim = m.projHidden, .outDim = m.dim })
    , imageFlat({ int64_t(2 * m.dinoTokens), int64_t(m.dim) }, 0)
    , maskFlat({ int64_t(2 * m.dinoTokens), int64_t(m.dim) }, 0)
    , cond({ .axis = 0, .inputCount = 2 })
    , groupEmbed({})
    {
        // clang-format off
        input("inDino") - prenorm;
        prenorm - imageRows - imageNorm - imageProj - imageFlat - "in0"/cond;
        prenorm - maskRows - maskNorm - maskProj - maskFlat - "in1"/cond;
        cond - groupEmbed - output("outCond");
        // clang-format on
    }
};


/////////////////////////////////////////////////////////////////////////////////////////
// SlatKvNet - the 24 cross-attentions' keys and values of the SLAT condition, once per
// object (as KvNet)
// Input : inCond [5496, 1024]
// Output: outKV<b> [2, 16, 5496, 64]
/////////////////////////////////////////////////////////////////////////////////////////
struct SlatKvNet : public vai::NeuralNet
{
    std::vector<KvNet::Kv> kv;

    SlatKvNet(const vai::NeuralNetConfig& netCfg, const TextureConfig& m)
    : NeuralNet(netCfg)
    {
        ModelConfig mc;
        mc.dim = m.dim, mc.heads = m.heads;
        kv.reserve(m.blocks);
        for (uint32_t b = 0; b < m.blocks; ++b)
        {
            KvNet::Kv& e = kv.emplace_back(mc);
            input("inCond") - e.proj - e.split - e.per - output("outKV" + std::to_string(b));
        }
    }
};


/////////////////////////////////////////////////////////////////////////////////////////
// SlatFlowNet - one evaluation of the SLAT flow model (velocity of every voxel's latent)
// Input : inX [N, 8]            the voxels' latents, in the voxel set's order
//         inTFreq [1, 256]      sinusoidal embedding of t * 1000
//         inNbFine [N, 27], inNbCoarse [M, 27]  conv tables of the voxels and of the
//                               2x-pooled voxel set (M of them)
//         inPool [M + 1 + N]    ScatterReduce's table, voxels onto their coarse voxel
//         inParent [N]          each voxel's coarse row (SparseUpsample)
//         inPos [M, 1024]       the coarse voxels' absolute position embedding
//         inKV<b>               SlatKvNet's outputs (not under zeroCond)
// Output: outV [N, 8]
// debug : outIn0 [N, 128], outIn1 [M, 1024], outBlock<b> [M, 1024], outOut0 [N, 128],
//         outOut1 [N, 128] (the IO res blocks' and the transformer blocks' outputs)
//
//   h0 = Res(128)(Linear(x))                        64^3, the voxels
//   h1 = Res(128 -> 1024, pool 2)(h0)              32^3, M tokens
//   h  = blocks(h1 + pos)                           24 x (self, cross, MLP), adaLN per block
//   h  = Res(2048 -> 128, upsample 2)([h, h1])
//   h  = Res(256 -> 128)([h, h0])
//   v  = Linear(LN(h))                              LN affine-free, eps 1e-5
//
// t_embedder's output is read only through SiLU (every adaLN and every res block's
// emb_layers start with it), so t2 applies it. The transformer block is the geometry
// stage's MotStream on one stream: adaLN shift / scale / gate, q / k RMS norm, affine
// LayerNorm before the cross-attention. zeroCond builds the unconditional pass (CFG's
// zero condition, force_zeros_cond): the cross branch is the constant to_out(b_v).
/////////////////////////////////////////////////////////////////////////////////////////
struct SlatFlowNet : public vai::NeuralNet
{
    vai::node::Linear t1, t2;
    vai::node::Linear adaLN;
    vai::node::Reshape modRows;
    vai::node::Linear inLayer;
    group::SparseResBlock in0, in1;
    vai::node::Add addPos;
    std::vector<group::MotStream> blocks;
    std::vector<std::vector<vai::node::Slice>> mods;   // 6 rows per block
    std::vector<KvViews> kvViews;
    vai::node::Concat cat0, cat1;
    group::SparseResBlock out0, out1;
    vai::node::LayerNorm outNorm;
    vai::node::Linear outLayer;

    SlatFlowNet(const vai::NeuralNetConfig& netCfg, const TextureConfig& m, bool zeroCond,
                const std::vector<uint32_t>& debugBlocks = {})
    : NeuralNet(netCfg)
    , t1({ .inDim = m.freqDim, .outDim = m.dim, .actType = vai::ActType::Silu })
    , t2({ .inDim = m.dim, .outDim = m.dim, .actType = vai::ActType::Silu })
    , adaLN({ .inDim = m.dim, .outDim = m.modRows() * m.dim })
    , modRows({ int64_t(m.modRows()), int64_t(m.dim) }, 0)
    , inLayer({ .inDim = m.channels, .outDim = m.ioChannels })
    , in0({ .inDim = m.ioChannels, .outDim = m.ioChannels, .embDim = m.dim })
    , in1({ .inDim = m.ioChannels, .outDim = m.dim, .embDim = m.dim, .mode = group::SparseResBlock::Mode::Down })
    , addPos()
    , cat0({ .axis = -1, .inputCount = 2 })
    , cat1({ .axis = -1, .inputCount = 2 })
    , out0({ .inDim = 2 * m.dim, .outDim = m.ioChannels, .embDim = m.dim, .mode = group::SparseResBlock::Mode::Up })
    , out1({ .inDim = 2 * m.ioChannels, .outDim = m.ioChannels, .embDim = m.dim })
    , outNorm({ .eps = 1e-5f })
    , outLayer({ .inDim = m.ioChannels, .outDim = m.channels })
    {
        blocks.reserve(m.blocks);
        mods.resize(m.blocks);
        for (uint32_t b = 0; b < m.blocks; ++b)
        {
            blocks.emplace_back(group::MotStream::Config{
                .dim = m.dim, .heads = m.heads, .mlpHidden = m.mlpHidden, .joint = false, .zeroCond = zeroCond });
            mods[b].reserve(6);   // nodes must not move once built (their slots point back)
            for (uint32_t j = 0; j < 6; ++j)
                mods[b].emplace_back(vai::node::Slice::Config{ .axis = 0, .start = int64_t(6 * b + j), .count = 1 });
        }
        if (!zeroCond)
        {
            kvViews.reserve(m.blocks);
            for (uint32_t b = 0; b < m.blocks; ++b)
                kvViews.emplace_back(m.heads, m.condTokens(), m.dim / m.heads);
        }

        // clang-format off
        input("inTFreq") - t1 - t2 - adaLN - modRows;
        for (auto* r : { &in0, &in1, &out0, &out1 })
            t2 - "emb"/ *r;
        input("inX") - inLayer - in0 - in1 - "in0"/addPos;
        input("inPos") - "in1"/addPos;
        input("inNbFine") - "neighbours"/in0;
        input("inNbCoarse") - "neighbours"/in1;
        input("inPool") - "segments"/in1;
        addPos - "in0"/blocks[0];
        for (uint32_t b = 0; b < m.blocks; ++b)
        {
            if (b > 0)
                blocks[b - 1] - "in0"/blocks[b];
            for (uint32_t j = 0; j < 6; ++j)
                modRows - mods[b][j] - ("mod" + std::to_string(j))/blocks[b];
            if (!zeroCond)
            {
                KvViews& e = kvViews[b];
                input("inKV" + std::to_string(b)) - e.k - e.kFlat - "crossK"/blocks[b];
                input("inKV" + std::to_string(b)) - e.v - e.vFlat - "crossV"/blocks[b];
            }
        }
        blocks.back() - "in0"/cat0;
        in1 - "in1"/cat0;
        cat0 - out0;
        input("inNbFine") - "neighbours"/out0;
        input("inParent") - "parent"/out0;
        out0 - "in0"/cat1;
        in0 - "in1"/cat1;
        cat1 - out1 - outNorm - outLayer - output("outV");
        input("inNbFine") - "neighbours"/out1;

        in0 - output("outIn0");
        in1 - output("outIn1");
        out0 - output("outOut0");
        out1 - output("outOut1");
        for (uint32_t b : debugBlocks)
            blocks[b] - output("outBlock" + std::to_string(b));
        // clang-format on
    }
};


/////////////////////////////////////////////////////////////////////////////////////////
// GsDecoderNet - slat_decoder_gs (SLatGaussianDecoder): the voxels' latents to every
// voxel's Gaussians, raw (before the representation's activations, processing.h)
// Input : inLatent [N, 8]       the de-normalized SLAT (x std + mean)
//         inPos [N, 768]        the voxels' absolute position embedding (64^3 grid)
//         inWin0, inWin1        the swin window tables, shift 0 (even blocks) and 4 (odd)
// Output: outRaw [N, 32 * 14]   per voxel: xyz offsets 32 x 3, features_dc 32 x 3,
//                               scaling 32 x 3, rotation 32 x 4, opacity 32
// debug : outInput [N, 768] (input layer + position), outBlock<b> [N, 768]
/////////////////////////////////////////////////////////////////////////////////////////
struct GsDecoderNet : public vai::NeuralNet
{
    vai::node::Linear inLayer;
    vai::node::Add addPos;
    std::vector<group::SwinBlock> blocks;
    vai::node::LayerNorm outNorm;
    vai::node::Linear outLayer;

    GsDecoderNet(const vai::NeuralNetConfig& netCfg, const TextureConfig& m, const std::vector<uint32_t>& debugBlocks = {})
    : NeuralNet(netCfg)
    , inLayer({ .inDim = m.channels, .outDim = m.decDim })
    , addPos()
    , outNorm({ .eps = 1e-5f })
    , outLayer({ .inDim = m.decDim, .outDim = m.decOut() })
    {
        blocks.reserve(m.decBlocks);
        for (uint32_t b = 0; b < m.decBlocks; ++b)
            blocks.emplace_back(m.decDim, m.decHeads, m.decHidden);

        // clang-format off
        input("inLatent") - inLayer - "in0"/addPos;
        input("inPos") - "in1"/addPos;
        addPos - blocks[0];
        for (uint32_t b = 1; b < m.decBlocks; ++b)
            blocks[b - 1] - blocks[b];
        for (uint32_t b = 0; b < m.decBlocks; ++b)
            input(b % 2 ? "inWin1" : "inWin0") - "windows"/blocks[b];
        blocks.back() - outNorm - outLayer - output("outRaw");
        addPos - output("outInput");
        for (uint32_t b : debugBlocks)
            blocks[b] - output("outBlock" + std::to_string(b));
        // clang-format on
    }
};

}   // namespace model::experimental::sam3d_objects

#endif   // EXPERIMENTAL_SAM3D_OBJECTS_NET_TEXTURE_H
