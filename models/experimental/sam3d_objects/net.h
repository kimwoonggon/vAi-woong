/*=============================================================================
  Written by   (contributor)
  Model        SAM 3D Objects (Meta, 2025): one object of an image (RGB + mask +
               pointmap) to a 3D shape and its layout. This file is the geometry
               stage: the condition embedder (DINOv2 ViT-L/14 with registers on
               the image and the mask, crop and full; a point-patch embedder on
               the pointmap; per-embedder SwiGLU projections and learned group
               embeddings: 7528 tokens), the sparse-structure flow model (a
               two-stream Mixture-of-Transformers DiT: 4096 shape tokens and 4
               pose tokens, adaLN shared by the streams, per-stream weights, q / k
               RMS norm, cross-attention to the condition) and the sparse-structure
               decoder (dense Conv3d stack, 16^3 latent to 64^3 occupancy).
               Structure as TRELLIS (MIT); weights facebook/sam-3d-objects.
=============================================================================*/

#ifndef EXPERIMENTAL_SAM3D_OBJECTS_NET_H
#define EXPERIMENTAL_SAM3D_OBJECTS_NET_H

#include "groups/conv3d.h"
#include "groups/mot.h"
#include "vai/groups/gated-feed-forward.h"
#include "vai/groups/transformer.h"
#include "vai/nodes/concat.h"
#include "vai/nodes/ele-affine.h"
#include "vai/nodes/layer-norm.h"
#include "vai/nodes/linear.h"
#include "vai/nodes/permute.h"
#include "vai/nodes/reshape.h"
#include "vai/nodes/slice.h"
#include <cstdint>
#include <optional>
#include <string>
#include <vector>


namespace model::experimental::sam3d_objects {

using VitBlock = vai::group::TransformerBlock<vai::TransformerType::Classic, vai::QkvLayout::Fused>;


/////////////////////////////////////////////////////////////////////////////////////////
// ModelConfig - the geometry stage of facebook/sam-3d-objects (ss_generator.yaml,
// ss_decoder.yaml, pipeline.yaml and InferencePipeline's defaults)
/////////////////////////////////////////////////////////////////////////////////////////
struct ModelConfig
{
    // DINOv2 ViT-L/14 with 4 registers, at 518 (37 x 37 patches)
    uint32_t imageSize = 518, patch = 14, dinoDim = 1024, dinoBlocks = 24, dinoHeads = 16, dinoHidden = 4096;
    uint32_t registers = 4;
    // PointPatchEmbed: the pointmap at 256, 8 x 8 windows (32 x 32 of them), one timm block
    uint32_t pointSize = 256, pointWindow = 8, pointDim = 512, pointHeads = 16, pointHidden = 1024;
    uint32_t pointIn = 8;          // per-pixel input: x, y, z, invalid, cls, 3 zeros
    uint32_t projHidden = 2816;    // the projection nets' SwiGLU (llama3 FeedForward of 4 x 1024)
    // The MoT flow
    uint32_t dim = 1024, heads = 16, blocks = 24, mlpHidden = 4096;
    uint32_t shapeTokens = 4096, shapeChannels = 8, poseTokens = 4, poseIn = 16;   // 6 + 3 + 3 + 1, padded
    uint32_t freqDim = 256;        // timestep embedding
    // The sampler (InferencePipeline defaults; the module yaml's are overridden)
    uint32_t steps = 25;
    float cfgStrength = 7.0f;      // (1 + w) cond - w uncond, on every latent
    float cfgIntervalHi = 500.0f;  // CFG where t * 1000 is in [0, 500]
    float rescaleT = 3.0f;         // t / (1 + (r - 1)(1 - t))
    float timeScale = 1000.0f;
    // ss_decoder
    uint32_t latentRes = 16, decoderOut = 64;
    std::vector<uint32_t> decoderChannels = { 512, 128, 32 };

    uint32_t grid() const { return imageSize / patch; }                 // 37
    uint32_t patches() const { return grid() * grid(); }                // 1369
    uint32_t dinoTokens() const { return patches() + 1; }               // cls + patches: 1370
    uint32_t pointWindows() const { return (pointSize / pointWindow) * (pointSize / pointWindow); }   // 1024
    uint32_t condTokens() const { return 4 * dinoTokens() + 2 * pointWindows(); }   // 7528
    uint32_t patchIn() const { return 3 * patch * patch; }              // 588
    uint32_t modRows() const { return 6 * blocks; }

    static ModelConfig geometry() { return {}; }
};


/////////////////////////////////////////////////////////////////////////////////////////
// CondNet - the condition embedder (EmbedderFuser): 7528 condition tokens
// Input : inPatches [4, 1369, 588]  image crop, image full, mask crop, mask full, each
//                                   normalized and cut into 14 x 14 patches (c, kh, kw)
//         inCls [4, 1, 1024], inRegs [4, 4, 1024]  cls + pos[0], and the registers
//         inPoints [2048, 65, 8]   pointmap crop then full: per 8 x 8 window a cls row,
//                                  then its 64 pixels (x, y, z, invalid, cls flags)
// Output: outCond [7528, 1024]     image crop | image full | mask crop | mask full |
//                                  pointmap crop | pointmap full, group embeddings added
//         outDinoPrenorm [4, 1374, 1024] the last block's output (cls, patches, registers),
//                                  the texture stage's condition input
// debug : outDino [4, 1370, 1024] (x_norm: cls, patches), outDinoBlock<j> [4, 1374, 1024]
//         (cls, patches, registers), outPoints [2, 1024, 512]
//
// DINOv2: the registers sit after the patches here (DINOv2 puts them after cls): the
// blocks have no positional term, so the order does not change what they compute, and
// the kept cls + patches are then the first 1370 rows. LayerScale is folded into the
// attention and MLP output projections by the loader. The image and the mask share one
// DINOv2 (the checkpoint's two copies are equal) and run as one batch of 4.
//
// PointPatchEmbed: the per-pixel Linear(3, 512) takes two flag columns, invalid
// (weight invalid_xyz_token - bias: the token replaces the projection) and cls (weight
// cls_token - bias), so each window's 65 rows come out of one GEMM; pos_embed_window
// follows, then the timm block, the cls rows and the 32 x 32 pos_embed.
/////////////////////////////////////////////////////////////////////////////////////////
struct CondNet : public vai::NeuralNet
{
    vai::node::Linear patchProj;
    vai::node::EleAffine patchPos;
    vai::node::Concat tokens;   // cls, patches, registers
    std::vector<VitBlock> blocks;
    vai::node::LayerNorm dinoNorm;
    vai::node::Slice keep;      // cls + patches
    vai::node::Slice imageRows, maskRows;
    vai::node::LayerNorm imageNorm, maskNorm;
    vai::group::GatedFeedForward imageProj, maskProj;
    vai::node::Reshape imageFlat, maskFlat;

    vai::node::Linear pointProj;
    vai::node::EleAffine pointWindowPos;
    VitBlock pointBlock;
    vai::node::Slice pointCls;
    vai::node::Reshape pointGrid;   // [2, 1024, 512]
    vai::node::EleAffine pointPos;
    vai::node::LayerNorm pointNorm;
    vai::group::GatedFeedForward pointProjNet;
    vai::node::Reshape pointFlat;

    vai::node::Concat cond;
    vai::node::EleAffine groupEmbed;

    static vai::TransformerConfig dinoCfg(const ModelConfig& m)
    {
        return { .nBlocks = 1, .embedDim = m.dinoDim, .headDim = m.dinoDim / m.dinoHeads, .ffnHiddenDim = m.dinoHidden,
                 .ffnActType = vai::ActType::Gelu, .normEps = 1e-6f };
    }
    static vai::TransformerConfig pointCfg(const ModelConfig& m)
    {
        return { .nBlocks = 1, .embedDim = m.pointDim, .headDim = m.pointDim / m.pointHeads,
                 .ffnHiddenDim = m.pointHidden, .ffnActType = vai::ActType::Gelu, .normEps = 1e-6f };
    }

    CondNet(const vai::NeuralNetConfig& netCfg, const ModelConfig& m, const std::vector<uint32_t>& debugBlocks = {})
    : NeuralNet(netCfg)
    , patchProj({ .inDim = m.patchIn(), .outDim = m.dinoDim })
    , patchPos({})
    , tokens({ .axis = -2, .inputCount = 3 })
    , dinoNorm({ .eps = 1e-6f })
    , keep({ .axis = -2, .start = 0, .count = m.dinoTokens() })
    , imageRows({ .axis = 0, .start = 0, .count = 2 })
    , maskRows({ .axis = 0, .start = 2, .count = 2 })
    , imageNorm({ .eps = 1e-5f })
    , maskNorm({ .eps = 1e-5f })
    , imageProj({ .inDim = m.dinoDim, .hiddenDim = m.projHidden, .outDim = m.dim })
    , maskProj({ .inDim = m.dinoDim, .hiddenDim = m.projHidden, .outDim = m.dim })
    , imageFlat({ int64_t(2 * m.dinoTokens()), int64_t(m.dim) }, 0)
    , maskFlat({ int64_t(2 * m.dinoTokens()), int64_t(m.dim) }, 0)
    , pointProj({ .inDim = m.pointIn, .outDim = m.pointDim })
    , pointWindowPos({})
    , pointBlock({ .base = pointCfg(m) })
    , pointCls({ .axis = -2, .start = 0, .count = 1 })
    , pointGrid({ 2, int64_t(m.pointWindows()), int64_t(m.pointDim) }, 0)
    , pointPos({})
    , pointNorm({ .eps = 1e-5f })
    , pointProjNet({ .inDim = m.pointDim, .hiddenDim = m.projHidden, .outDim = m.dim })
    , pointFlat({ int64_t(2 * m.pointWindows()), int64_t(m.dim) }, 0)
    , cond({ .axis = 0, .inputCount = 3 })
    , groupEmbed({})
    {
        blocks.reserve(m.dinoBlocks);
        for (uint32_t i = 0; i < m.dinoBlocks; ++i)
            blocks.emplace_back(VitBlock::Config{ .base = dinoCfg(m) });

        // clang-format off
        input("inPatches") - patchProj - patchPos - "in1"/tokens;
        input("inCls") - "in0"/tokens;
        input("inRegs") - "in2"/tokens;
        tokens - blocks[0];
        for (uint32_t i = 1; i < m.dinoBlocks; ++i)
            blocks[i - 1] - blocks[i];
        blocks.back() - dinoNorm - keep;
        keep - imageRows - imageNorm - imageProj - imageFlat - "in0"/cond;
        keep - maskRows - maskNorm - maskProj - maskFlat - "in1"/cond;

        input("inPoints") - pointProj - pointWindowPos - pointBlock - pointCls - pointGrid - pointPos
                          - pointNorm - pointProjNet - pointFlat - "in2"/cond;
        cond - groupEmbed - output("outCond");

        keep - output("outDino");
        blocks.back() - output("outDinoPrenorm");   // the texture stage's (SlatCondNet)
        pointPos - output("outPoints");
        for (uint32_t j : debugBlocks)
            blocks[j] - output("outDinoBlock" + std::to_string(j));
        // clang-format on
    }
};


/////////////////////////////////////////////////////////////////////////////////////////
// KvNet - every cross-attention's keys and values of the condition, once per object
// Input : inCond [7528, 1024]
// Output: outKV<b>s, outKV<b>p [2, 16, 7528, 64] block b's shape / pose K and V
//
// The condition is the same at every step, so to_kv runs once and the 44 flow
// evaluations read the result.
/////////////////////////////////////////////////////////////////////////////////////////
struct KvNet : public vai::NeuralNet
{
    struct Kv
    {
        vai::node::Linear proj;
        vai::node::Reshape split;   // [Tc, 2, H, Dh]
        vai::node::Permute per;     // [2, H, Tc, Dh]

        Kv(const ModelConfig& m)
        : proj({ .inDim = m.dim, .outDim = 2 * m.dim })
        , split({ 2, int64_t(m.heads), int64_t(m.dim / m.heads) }, 1)
        , per({ 1, 2, 0, 3 }, {})
        {
        }
    };
    std::vector<Kv> kv;   // block b: 2 b shape, 2 b + 1 pose

    KvNet(const vai::NeuralNetConfig& netCfg, const ModelConfig& m)
    : NeuralNet(netCfg)
    {
        kv.reserve(2 * m.blocks);
        for (uint32_t b = 0; b < m.blocks; ++b)
            for (const char* s : { "s", "p" })
            {
                Kv& e = kv.emplace_back(m);
                input("inCond") - e.proj - e.split - e.per - output("outKV" + std::to_string(b) + s);
            }
    }
};


// FlowNet's view of one KvNet output: K and V as [H, Tc, Dh] (axis-0 slices alias).
struct KvViews
{
    vai::node::Slice k, v;
    vai::node::Reshape kFlat, vFlat;

    KvViews(const ModelConfig& m)
    : KvViews(m.heads, m.condTokens(), m.dim / m.heads)
    {
    }
    KvViews(uint32_t heads, uint32_t tokens, uint32_t headDim)
    : k({ .axis = 0, .start = 0, .count = 1 })
    , v({ .axis = 0, .start = 1, .count = 1 })
    , kFlat({ int64_t(heads), int64_t(tokens), int64_t(headDim) }, 0)
    , vFlat({ int64_t(heads), int64_t(tokens), int64_t(headDim) }, 0)
    {
    }
};


/////////////////////////////////////////////////////////////////////////////////////////
// FlowNet - one evaluation of the sparse-structure flow model (velocity of all latents)
// Input : inShape [4096, 8]      the shape latent, tokens in (x, y, z) raster order
//         inPose [4, 16]         the pose latents, one token each, in its own columns:
//                                6d rotation 0..5, translation 6..8, scale 9..11,
//                                translation scale 12
//         inTFreq, inDFreq [1, 256]  sinusoidal embeddings of t * 1000 and d * 1000
//         inKV<b>s, inKV<b>p     KvNet's outputs (not under zeroCond)
// Output: outShape [4096, 8], outPose [4, 16] (token i's velocity in its own columns)
// debug : outShape<b>, outPose<b> [T, 1024] block b's streams, outMod [144, 1024]
//
// t_embedder(t) + d_embedder(d) -> SiLU -> every block's adaLN Linear at once (24 x
// 6144 rows): [144, 1024], block b reading rows 6 b .. 6 b + 5. The latents go in
// through their own Linear (+ bias and position: one shift table) and out through an
// affine-free LayerNorm and their own Linear.
//
// zeroCond builds the unconditional pass (CFG's zero condition): see MotStream.
/////////////////////////////////////////////////////////////////////////////////////////
struct FlowNet : public vai::NeuralNet
{
    vai::node::Linear t1, t2, d1, d2;   // d2: + t2, then SiLU
    vai::node::Linear adaLN;
    vai::node::Reshape modRows;
    vai::node::Linear shapeIn, poseIn;
    vai::node::EleAffine shapePos, posePos;
    std::vector<group::MotBlock> blocks;
    std::vector<KvViews> kvViews;   // block b: 2 b shape, 2 b + 1 pose
    vai::node::LayerNorm shapeNorm, poseNorm;
    vai::node::Linear shapeOut, poseOut;

    FlowNet(const vai::NeuralNetConfig& netCfg, const ModelConfig& m, bool zeroCond,
            const std::vector<uint32_t>& debugBlocks = {}, bool unprotect = false)
    : NeuralNet(netCfg)
    , t1({ .inDim = m.freqDim, .outDim = m.dim, .actType = vai::ActType::Silu })
    , t2({ .inDim = m.dim, .outDim = m.dim })
    , d1({ .inDim = m.freqDim, .outDim = m.dim, .actType = vai::ActType::Silu })
    , d2({ .inDim = m.dim, .outDim = m.dim, .acceptResidual = true,
           .residualOrder = vai::ResidualOrder::BeforeActivation, .actType = vai::ActType::Silu })
    , adaLN({ .inDim = m.dim, .outDim = m.modRows() * m.dim })
    , modRows({ int64_t(m.modRows()), int64_t(m.dim) }, 0)
    , shapeIn({ .inDim = m.shapeChannels, .outDim = m.dim })
    , poseIn({ .inDim = m.poseIn, .outDim = m.dim })
    , shapePos({})
    , posePos({})
    , shapeNorm({ .eps = 1e-5f })
    , poseNorm({ .eps = 1e-5f })
    , shapeOut({ .inDim = m.dim, .outDim = m.shapeChannels })
    , poseOut({ .inDim = m.dim, .outDim = m.poseIn })
    {
        blocks.reserve(m.blocks);
        for (uint32_t b = 0; b < m.blocks; ++b)
            blocks.emplace_back(b, m.dim, m.heads, m.mlpHidden, zeroCond, unprotect);
        if (!zeroCond)
        {
            kvViews.reserve(2 * m.blocks);
            for (uint32_t i = 0; i < 2 * m.blocks; ++i)
                kvViews.emplace_back(m);
        }

        // clang-format off
        input("inTFreq") - t1 - t2 - "residual"/d2;
        input("inDFreq") - d1 - d2 - adaLN - modRows;
        input("inShape") - shapeIn - shapePos - "shape"/blocks[0];
        input("inPose") - poseIn - posePos - "pose"/blocks[0];
        for (uint32_t b = 0; b < m.blocks; ++b)
        {
            modRows - "mod"/blocks[b];
            if (b > 0)
            {
                blocks[b - 1]/"shapeOut" - "shape"/blocks[b];
                blocks[b - 1]/"poseOut" - "pose"/blocks[b];
            }
            if (!zeroCond)
                for (uint32_t s = 0; s < 2; ++s)
                {
                    KvViews& e = kvViews[2 * b + s];
                    const std::string tag = std::to_string(b) + (s ? "p" : "s"), stream = s ? "pose" : "shape";
                    input("inKV" + tag) - e.k - e.kFlat - (stream + "K")/blocks[b];
                    input("inKV" + tag) - e.v - e.vFlat - (stream + "V")/blocks[b];
                }
        }
        blocks.back()/"shapeOut" - shapeNorm - shapeOut - output("outShape");
        blocks.back()/"poseOut" - poseNorm - poseOut - output("outPose");
        modRows - output("outMod");
        for (uint32_t b : debugBlocks)
        {
            blocks[b]/"shapeOut" - output("outShape" + std::to_string(b));
            blocks[b]/"poseOut" - output("outPose" + std::to_string(b));
        }
        // clang-format on
    }
};


/////////////////////////////////////////////////////////////////////////////////////////
// DecoderNet - ss_decoder (TRELLIS SparseStructureDecoder): latent 8 x 16^3 to occupancy
// logits 64^3, every tensor a channel-last grid in raster order
// Input : inLatent [4096, 8] (the shape latent's tokens: already the 16^3 raster)
//         inNb16 [4096, 27], inNb32 [32768, 27], inNb64 [262144, 27] the grids' tables
//         inUp32 [32768], inUp64 [262144] the pixel shuffles' row indexes
// Output: outLogits [262144, 1]
// debug : outInput [4096, 512], outMiddle [4096, 512]
/////////////////////////////////////////////////////////////////////////////////////////
struct DecoderNet : public vai::NeuralNet
{
    vai::node::SparseConv3d inputConv;
    std::vector<group::ResBlock3d> middle;
    std::vector<group::ResBlock3d> res;        // 2 per resolution
    std::vector<group::Upsample3d> ups;        // 2
    vai::node::LayerNorm outNorm;
    vai::node::Activation outAct;
    vai::node::SparseConv3d outConv;

    DecoderNet(const vai::NeuralNetConfig& netCfg, const ModelConfig& m)
    : NeuralNet(netCfg)
    , inputConv({ .inDim = m.shapeChannels, .outDim = m.decoderChannels[0] })
    , outNorm({ .eps = 1e-5f })
    , outAct({ .actType = vai::ActType::Silu })
    , outConv({ .inDim = m.decoderChannels.back(), .outDim = 1 })
    {
        const auto& ch = m.decoderChannels;
        const uint32_t R = m.latentRes;
        middle.reserve(2);
        res.reserve(6);
        ups.reserve(2);
        for (int i = 0; i < 2; ++i)
            middle.emplace_back(ch[0]);
        for (size_t l = 0; l < ch.size(); ++l)
        {
            res.emplace_back(ch[l]);
            res.emplace_back(ch[l]);
            if (l + 1 < ch.size())
            {
                const uint32_t r = R << l;
                ups.emplace_back(r * r * r, ch[l], ch[l + 1]);
            }
        }
        const char* tables[] = { "inNb16", "inNb32", "inNb64" };

        // clang-format off
        input("inLatent") - inputConv - middle[0] - middle[1] - res[0] - res[1] - ups[0] - res[2] - res[3]
                          - ups[1] - res[4] - res[5] - outNorm - outAct - outConv - output("outLogits");
        input("inNb16") - "neighbours"/inputConv;
        for (auto& b : middle)
            input("inNb16") - "neighbours"/b;
        for (size_t i = 0; i < res.size(); ++i)
            input(tables[i / 2]) - "neighbours"/res[i];
        input("inNb16") - "neighbours"/ups[0];
        input("inNb32") - "neighbours"/ups[1];
        input("inUp32") - "shuffle"/ups[0];
        input("inUp64") - "shuffle"/ups[1];
        input("inNb64") - "neighbours"/outConv;
        inputConv - output("outInput");
        middle[1] - output("outMiddle");
        // clang-format on
    }
};

}   // namespace model::experimental::sam3d_objects

#endif   // EXPERIMENTAL_SAM3D_OBJECTS_NET_H
