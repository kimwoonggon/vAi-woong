/*=============================================================================
  Written by   (contributor)
  Checkpoint   data/ckpts/sam3d-objects/: slat_generator.safetensors ("slat." keys,
               FP32, without its DINOv2: equal to ss_generator's, checked by
               convert-checkpoint.py), slat_decoder_gs.safetensors and
               slat_decoder_gs_4.safetensors (FP32, transformer blocks FP16 as
               published). FP16 runs cast at load time.

               What the loader changes, all exact rearrangements (up to one
               rounding where a product is formed):
               - SLAT condition: idx_emb as a [5496, 1024] table; w1 and w3 stacked as
                 the SwiGLU's one projection (as the geometry stage's).
               - SLAT flow: the 24 adaLN Linears stacked into one, 1 added to the scale
                 rows' bias; each res block's emb_layers likewise (+ 1 on its scale
                 half); spconv weights [Co, 3, 3, 3, Ci] read as SparseConv3d's
                 [Co, 27, Ci] as they are.
               - the unconditional pass: to_out(b_v) per block (group::MotStream), in
                 double.
               - affine-free LayerNorms get a ones scale.
=============================================================================*/

#ifndef EXPERIMENTAL_SAM3D_OBJECTS_META_WEIGHTS_TEXTURE_H
#define EXPERIMENTAL_SAM3D_OBJECTS_META_WEIGHTS_TEXTURE_H

#include "meta-weights.h"
#include "net-texture.h"
#include <cstdint>
#include <string>
#include <vector>


namespace model::experimental::sam3d_objects::meta {

inline constexpr const char* kSlatCond = "slat.condition_embedder.";
inline constexpr const char* kSlatFlow = "slat.generator.reverse_fn.backbone.";

// Deliberate faults of the texture stage's weights (demo --perturb).
struct TextureFaults
{
    bool noEmbScaleOne = false;   // a res block's modulation h * s + b instead of h * (1 + s) + b
    bool swapGroups = false;      // the SLAT idx_emb crop / full swapped
};

inline vai::Tensor ones(uint32_t n)
{
    return Loader::make({ n }, Loader::fp32, std::vector<float>(n, 1.0f));
}

// LayerNorm, then llama3's FeedForward: w2(silu(w1 x) * w3 x), no biases.
inline void projection(const Loader& ld, vai::node::LayerNorm& ln, vai::group::GatedFeedForward& ffn, const std::string& p)
{
    ld.norm(ln, p + ".0");
    std::vector<float> w1 = ld.floats(p + ".1.w1.weight"), w3 = ld.floats(p + ".1.w3.weight");
    const std::vector<float> w2 = ld.floats(p + ".1.w2.weight");
    const uint32_t in = uint32_t(ld.ref(p + ".1.w1.weight").getShape()[1]);
    const uint32_t hidden = uint32_t(w1.size() / in), out = uint32_t(w2.size() / hidden);
    w1.insert(w1.end(), w3.begin(), w3.end());
    ffn.gateValue["weight"] = Loader::make({ 2 * hidden, in }, ld.wDt, std::move(w1));
    ffn.out["weight"] = Loader::make({ out, hidden }, ld.wDt, std::vector<float>(w2));
}

inline void loadSlatCond(SlatCondNet& net, const TextureConfig& m, const Loader& ld, const TextureFaults& faults = {})
{
    const std::string c = kSlatCond;
    net.prenorm["scale"] = ones(m.dinoDim);
    projection(ld, net.imageNorm, net.imageProj, c + "projection_nets.0");
    projection(ld, net.maskNorm, net.maskProj, c + "projection_nets.1");
    // idx_emb rows: crop 0, full 1 (the order the embedder list first names them)
    const std::vector<float> idx = ld.floats(c + "idx_emb");
    const uint32_t crop = faults.swapGroups ? 1 : 0, full = 1 - crop;
    std::vector<float> table;
    table.reserve(size_t(m.condTokens()) * m.dim);
    for (uint32_t g : { crop, full, crop, full })
        for (uint32_t r = 0; r < m.dinoTokens; ++r)
            table.insert(table.end(), idx.begin() + size_t(g) * m.dim, idx.begin() + size_t(g + 1) * m.dim);
    net.groupEmbed["shift"] = Loader::make({ m.condTokens(), m.dim }, ld.wDt, std::move(table));
}

inline void loadSlatKv(SlatKvNet& net, const TextureConfig& m, const Loader& ld)
{
    for (uint32_t b = 0; b < m.blocks; ++b)
        ld.linear(net.kv[b].proj, std::string(kSlatFlow) + "blocks." + std::to_string(b) + ".cross_attn.to_kv");
}

// A spconv SubMConv3d [Co, 3, 3, 3, Ci]: SparseConv3d's [Co, 27, Ci] as it is.
inline void spconv(vai::node::SparseConv3d& conv, const Loader& ld, const std::string& p)
{
    const vai::SafetensorRef ref = ld.ref(p + ".weight");
    const auto& s = ref.getShape();
    conv["weight"] = Loader::make({ uint32_t(s[0]), uint32_t(s[1] * s[2] * s[3]), uint32_t(s[4]) }, ld.wDt, ld.floats(p + ".weight"));
    conv["bias"] = ld.tensor(p + ".bias", ld.wDt);
}

inline void sparseRes(group::SparseResBlock& r, const Loader& ld, const std::string& p, const TextureFaults& faults)
{
    ld.norm(r.norm1, p + ".norm1");
    spconv(r.conv1, ld, p + ".conv1.conv");
    spconv(r.conv2, ld, p + ".conv2.conv");
    std::vector<float> w = ld.floats(p + ".emb_layers.1.weight"), b = ld.floats(p + ".emb_layers.1.bias");
    const uint32_t out = uint32_t(b.size()), in = uint32_t(w.size() / b.size());
    if (!faults.noEmbScaleOne)
        for (uint32_t j = 0; j < out / 2; ++j)
            b[j] += 1.0f;
    r.embProj["weight"] = Loader::make({ out, in }, ld.wDt, std::move(w));
    r.embProj["bias"] = Loader::make({ out }, ld.wDt, std::move(b));
    if (r.skip)
        ld.linear(*r.skip, p + ".skip_connection");
}

// to_out(b_v) = W_o b_v + b_o, in double: the zero condition's cross-attention output.
inline vai::Tensor crossConstant(const Loader& ld, const std::string& p, uint32_t D)
{
    const std::vector<float> kvb = ld.floats(p + ".to_kv.bias");
    const std::vector<float> wo = ld.floats(p + ".to_out.weight");
    const std::vector<float> bo = ld.floats(p + ".to_out.bias");
    std::vector<float> c(D);
    for (uint32_t o = 0; o < D; ++o)
    {
        double acc = bo[o];
        for (uint32_t i = 0; i < D; ++i)
            acc += double(wo[size_t(o) * D + i]) * kvb[D + i];
        c[o] = float(acc);
    }
    return Loader::make({ D }, ld.wDt, std::move(c));
}

inline void loadSlatFlow(SlatFlowNet& net, const TextureConfig& m, const Loader& ld, const TextureFaults& faults = {})
{
    const std::string f = kSlatFlow;
    const uint32_t D = m.dim;
    ld.linear(net.t1, f + "t_embedder.mlp.0");
    ld.linear(net.t2, f + "t_embedder.mlp.2");
    {   // every block's adaLN in one Linear; + 1 on the two scale chunks
        std::vector<float> w, bias;
        w.reserve(size_t(m.modRows()) * D * D);
        for (uint32_t b = 0; b < m.blocks; ++b)
        {
            const std::string p = f + "blocks." + std::to_string(b) + ".adaLN_modulation.1";
            const std::vector<float> wb = ld.floats(p + ".weight");
            std::vector<float> bb = ld.floats(p + ".bias");
            for (uint32_t j = 0; j < D; ++j)
            {
                bb[1 * D + j] += 1.0f;
                bb[4 * D + j] += 1.0f;
            }
            w.insert(w.end(), wb.begin(), wb.end());
            bias.insert(bias.end(), bb.begin(), bb.end());
        }
        net.adaLN["weight"] = Loader::make({ m.modRows() * D, D }, ld.wDt, std::move(w));
        net.adaLN["bias"] = Loader::make({ m.modRows() * D }, ld.wDt, std::move(bias));
    }
    ld.linear(net.inLayer, f + "input_layer");
    sparseRes(net.in0, ld, f + "input_blocks.0", faults);
    sparseRes(net.in1, ld, f + "input_blocks.1", faults);
    sparseRes(net.out0, ld, f + "out_blocks.0", faults);
    sparseRes(net.out1, ld, f + "out_blocks.1", faults);
    net.outNorm["scale"] = ones(m.ioChannels);
    ld.linear(net.outLayer, f + "out_layer");

    for (uint32_t b = 0; b < m.blocks; ++b)
    {
        const std::string p = f + "blocks." + std::to_string(b) + ".";
        group::MotStream& st = net.blocks[b];
        ld.linear(st.qkv.proj, p + "self_attn.to_qkv");
        st.qkv.gammaQ["scale"] = Loader::make({ m.heads, D / m.heads }, ld.wDt, ld.floats(p + "self_attn.q_rms_norm.gamma"));
        st.qkv.gammaK["scale"] = Loader::make({ m.heads, D / m.heads }, ld.wDt, ld.floats(p + "self_attn.k_rms_norm.gamma"));
        ld.linear(st.outAttn, p + "self_attn.to_out");
        ld.norm(st.norm2, p + "norm2");
        if (st.crossQ)
        {
            ld.linear(*st.crossQ, p + "cross_attn.to_q");
            ld.linear(*st.crossOut, p + "cross_attn.to_out");
        }
        else
            (*st.crossConst)["shift"] = crossConstant(ld, p + "cross_attn", D);
        ld.linear(st.mlp.fc1, p + "mlp.mlp.0");
        ld.linear(st.mlp.fc2, p + "mlp.mlp.2");
    }
}

// The zero-condition net takes the conditional net's tensors (uploaded once), then its
// own constants (MotStream::crossConst).
inline void shareSlatFlow(SlatFlowNet& dst, const SlatFlowNet& src, const TextureConfig& m, const Loader& ld)
{
    auto copyNode = [](vai::Node& d, const vai::Node& s) {
        for (const auto& [name, slot] : s.slots())
            if (slot.type() == vai::NodeSlot::persistent && s[name].validShape())
                d[name] = s[name];
    };
    auto copyRes = [&](group::SparseResBlock& d, const group::SparseResBlock& s) {
        copyNode(d.norm1, s.norm1), copyNode(d.conv1, s.conv1), copyNode(d.conv2, s.conv2), copyNode(d.embProj, s.embProj);
        if (d.skip)
            copyNode(*d.skip, *s.skip);
    };
    copyNode(dst.t1, src.t1), copyNode(dst.t2, src.t2), copyNode(dst.adaLN, src.adaLN), copyNode(dst.inLayer, src.inLayer);
    copyRes(dst.in0, src.in0), copyRes(dst.in1, src.in1), copyRes(dst.out0, src.out0), copyRes(dst.out1, src.out1);
    copyNode(dst.outNorm, src.outNorm), copyNode(dst.outLayer, src.outLayer);
    for (uint32_t b = 0; b < m.blocks; ++b)
    {
        const group::MotStream& s = src.blocks[b];
        group::MotStream& d = dst.blocks[b];
        copyNode(d.qkv.proj, s.qkv.proj), copyNode(d.qkv.gammaQ, s.qkv.gammaQ), copyNode(d.qkv.gammaK, s.qkv.gammaK);
        copyNode(d.outAttn, s.outAttn), copyNode(d.norm2, s.norm2), copyNode(d.mlp.fc1, s.mlp.fc1), copyNode(d.mlp.fc2, s.mlp.fc2);
        if (d.crossConst)
            (*d.crossConst)["shift"] = crossConstant(ld, std::string(kSlatFlow) + "blocks." + std::to_string(b) + ".cross_attn", m.dim);
    }
}

// slat_decoder_gs (prefix "slat_decoder_gs.") or slat_decoder_gs_4. Returns the
// representation's offset_perturbation [gaussians, 3].
inline std::vector<float> loadGsDecoder(GsDecoderNet& net, const TextureConfig& m, const Loader& ld, const std::string& prefix)
{
    const std::string d = prefix + ".";
    ld.linear(net.inLayer, d + "input_layer");
    for (uint32_t b = 0; b < m.decBlocks; ++b)
    {
        const std::string p = d + "blocks." + std::to_string(b) + ".";
        group::SwinBlock& blk = net.blocks[b];
        blk.norm1["scale"] = ones(m.decDim);
        blk.norm2["scale"] = ones(m.decDim);
        ld.linear(blk.qkv, p + "attn.to_qkv");
        ld.linear(blk.out, p + "attn.to_out");
        ld.linear(blk.mlp.fc1, p + "mlp.mlp.0");
        ld.linear(blk.mlp.fc2, p + "mlp.mlp.2");
    }
    net.outNorm["scale"] = ones(m.decDim);
    ld.linear(net.outLayer, d + "out_layer");
    return ld.floats(d + "offset_perturbation");
}

}   // namespace model::experimental::sam3d_objects::meta

#endif   // EXPERIMENTAL_SAM3D_OBJECTS_META_WEIGHTS_TEXTURE_H
