/*=============================================================================
  Written by   (contributor)
  Checkpoint   data/ckpts/sam3d-objects/: facebook/sam-3d-objects' ss_generator.ckpt
               and ss_decoder.ckpt rewritten as safetensors by convert-checkpoint.py
               (values and dtypes as published: ss_generator FP32, ss_decoder FP32
               with FP16 conv weights; the mask DINOv2, equal to the image one, and
               an unused decoder copy left out). FP16 runs cast at load time.

               What the loader changes, all exact rearrangements (up to one
               rounding where a product is formed):
               - DINOv2: LayerScale ls1 / ls2 folded into attn.proj / mlp.fc2
                 (gamma * (W x + b)); the patch conv [1024, 3, 14, 14] as a Linear
                 over (c, kh, kw); cls + pos_embed[0] and the registers as the
                 constant rows CondNet concatenates; pos_embed[1:] a shift table.
               - PointPatchEmbed: point_proj [512, 3] widened to [512, 8] with the
                 invalid and cls flag columns (invalid_xyz_token - b, cls_token - b);
                 pos_embed [512, 32, 32] as [1024, 512] rows (bilinear resize to its
                 own size is the identity).
               - projection nets: w1 and w3 stacked as the SwiGLU's one projection.
               - idx_emb as a [7528, 1024] table, each group's row repeated.
               - flow: the 24 adaLN Linears stacked into one [147456, 1024], 1 added to
                 the scale rows' bias (h * (1 + s) + b reads scale + 1 directly);
                 the input layers' bias plus position as shift tables; the four pose
                 latents' Linears side by side in one [1024, 16] (and [16, 1024] out).
               - the unconditional pass: to_out(b_v) per block and stream (see
                 group::MotStream), in double.
               - ss_decoder: Conv3d [Co, Ci, 3, 3, 3] as [Co, 27, Ci]; the upsampling
                 convs' output channels reordered sub-position major (Upsample3d).
=============================================================================*/

#ifndef EXPERIMENTAL_SAM3D_OBJECTS_META_WEIGHTS_H
#define EXPERIMENTAL_SAM3D_OBJECTS_META_WEIGHTS_H

#include "net.h"
#include "vai/engine/weights.h"
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>


namespace model::experimental::sam3d_objects::meta {

// Deliberate faults, for showing the verification catches them (demo --perturb).
struct Faults
{
    bool noLayerScale = false;   // DINOv2's LayerScale left out
    bool swapGroups = false;     // idx_emb crop / full swapped
    bool swapStreams = false;    // the shape and pose streams' self-attention weights swapped
    bool shuffleAxes = false;    // pixel_shuffle_3d's sub-position read (e, b, a) for (a, b, e)
};

inline constexpr const char* kCond = "condition_embedder.";
inline constexpr const char* kDino = "condition_embedder.module_list.0.backbone.";
inline constexpr const char* kPoint = "condition_embedder.module_list.2.";
inline constexpr const char* kFlow = "generator.reverse_fn.backbone.";
inline constexpr const char* kDec = "ss_decoder.";
inline const char* const kStreams[2] = { "shape", "6drotation_normalized" };
inline const char* const kPose[4] = { "6drotation_normalized", "translation", "scale", "translation_scale" };
inline constexpr uint32_t kPoseCols[4] = { 0, 6, 9, 12 };   // column offset of each pose latent
inline constexpr uint32_t kPoseWidth[4] = { 6, 3, 3, 1 };


class Loader
{
    const vai::Checkpoint& ckpt_;

public:
    vai::Dtype wDt;
    vai::Dtype aDt;   // activations: the dtype of the constant rows a net concatenates
    Faults faults;
    static constexpr vai::Dtype fp32 = vai::Dtype::Fp32;

    Loader(const vai::Checkpoint& ckpt, vai::Dtype wDt, vai::Dtype aDt, const Faults& faults = {})
    : ckpt_(ckpt)
    , wDt(wDt)
    , aDt(aDt)
    , faults(faults)
    {
    }

    std::vector<float> floats(const std::string& k) const
    {
        const vai::Tensor t(ckpt_[k], fp32);
        const float* v = static_cast<const float*>(t.hostData());
        return { v, v + t.numElements() };
    }

    vai::Tensor tensor(const std::string& k, vai::Dtype dt) const { return vai::Tensor(ckpt_[k], dt); }

    vai::SafetensorRef ref(const std::string& k) const { return ckpt_[k]; }

    static vai::Tensor make(std::vector<uint32_t> shape, vai::Dtype dt, std::vector<float>&& v)
    {
        return vai::Tensor(std::move(shape), dt).setFloats(std::move(v));
    }

    void linear(vai::node::Linear& lin, const std::string& p, bool bias = true) const
    {
        lin["weight"] = tensor(p + ".weight", wDt);
        if (bias)
            lin["bias"] = tensor(p + ".bias", wDt);
    }

    // Rows scaled by gamma (LayerScale folded in).
    void scaledLinear(vai::node::Linear& lin, const std::string& p, const std::vector<float>& gamma) const
    {
        std::vector<float> w = floats(p + ".weight"), b = floats(p + ".bias");
        const uint32_t out = uint32_t(b.size()), in = uint32_t(w.size() / b.size());
        for (uint32_t o = 0; o < out; ++o)
        {
            for (uint32_t i = 0; i < in; ++i)
                w[size_t(o) * in + i] *= gamma[o];
            b[o] *= gamma[o];
        }
        lin["weight"] = make({ out, in }, wDt, std::move(w));
        lin["bias"] = make({ out }, wDt, std::move(b));
    }

    template <typename Norm> void norm(Norm& n, const std::string& p) const
    {
        n["scale"] = tensor(p + ".weight", fp32);
        n["shift"] = tensor(p + ".bias", fp32);
    }

    void vitBlock(VitBlock& blk, const std::string& p, bool layerScale) const
    {
        norm(blk.norm1, p + "norm1");
        norm(blk.norm2, p + "norm2");
        linear(blk.mhAttn.projQKV, p + "attn.qkv");
        linear(blk.ffn.fc1, p + "mlp.fc1");
        if (layerScale)
        {
            scaledLinear(blk.mhAttn.projOut, p + "attn.proj", floats(p + "ls1.gamma"));
            scaledLinear(blk.ffn.fc2, p + "mlp.fc2", floats(p + "ls2.gamma"));
        }
        else
        {
            linear(blk.mhAttn.projOut, p + "attn.proj");
            linear(blk.ffn.fc2, p + "mlp.fc2");
        }
    }

    // LayerNorm, then llama3's FeedForward: w2(silu(w1 x) * w3 x), no biases.
    void projection(vai::node::LayerNorm& ln, vai::group::GatedFeedForward& ffn, uint32_t i) const
    {
        const std::string p = std::string(kCond) + "projection_nets." + std::to_string(i);
        norm(ln, p + ".0");
        std::vector<float> w1 = floats(p + ".1.w1.weight"), w3 = floats(p + ".1.w3.weight");
        const uint32_t in = uint32_t(ckpt_[p + ".1.w1.weight"].getShape()[1]);
        const uint32_t hidden = uint32_t(w1.size() / in);
        w1.insert(w1.end(), w3.begin(), w3.end());
        ffn.gateValue["weight"] = make({ 2 * hidden, in }, wDt, std::move(w1));
        ffn.out["weight"] = tensor(p + ".1.w2.weight", wDt);
    }
};


// The rows CondNet concatenates around the patch tokens.
struct CondConstants
{
    vai::Tensor cls;    // [4, 1, 1024] cls_token + pos_embed[0]
    vai::Tensor regs;   // [4, 4, 1024]
};

inline CondConstants loadCond(CondNet& net, const ModelConfig& m, const Loader& ld)
{
    const std::string d = kDino, pt = kPoint;
    const uint32_t D = m.dinoDim, P = m.patches();

    // DINOv2
    net.patchProj["weight"] = ld.make({ D, m.patchIn() }, ld.wDt, ld.floats(d + "patch_embed.proj.weight"));
    net.patchProj["bias"] = ld.tensor(d + "patch_embed.proj.bias", ld.wDt);
    const std::vector<float> pos = ld.floats(d + "pos_embed");   // [1370, D]
    net.patchPos["shift"] = ld.make({ P, D }, ld.wDt, std::vector<float>(pos.begin() + D, pos.end()));
    std::vector<float> cls = ld.floats(d + "cls_token"), regs = ld.floats(d + "register_tokens");
    for (uint32_t j = 0; j < D; ++j)
        cls[j] += pos[j];
    std::vector<float> cls4, regs4;
    for (int b = 0; b < 4; ++b)
    {
        cls4.insert(cls4.end(), cls.begin(), cls.end());
        regs4.insert(regs4.end(), regs.begin(), regs.end());
    }
    for (uint32_t i = 0; i < m.dinoBlocks; ++i)
        ld.vitBlock(net.blocks[i], d + "blocks." + std::to_string(i) + ".", !ld.faults.noLayerScale);
    ld.norm(net.dinoNorm, d + "norm");
    ld.projection(net.imageNorm, net.imageProj, 0);
    ld.projection(net.maskNorm, net.maskProj, 1);

    // PointPatchEmbed
    const uint32_t E = m.pointDim;
    const std::vector<float> pw = ld.floats(pt + "point_proj.weight"), pb = ld.floats(pt + "point_proj.bias");
    const std::vector<float> invalid = ld.floats(pt + "invalid_xyz_token"), pcls = ld.floats(pt + "cls_token");
    std::vector<float> w(size_t(E) * m.pointIn, 0.0f);
    for (uint32_t o = 0; o < E; ++o)
    {
        for (uint32_t c = 0; c < 3; ++c)
            w[size_t(o) * m.pointIn + c] = pw[size_t(o) * 3 + c];
        w[size_t(o) * m.pointIn + 3] = invalid[o] - pb[o];
        w[size_t(o) * m.pointIn + 4] = pcls[o] - pb[o];
    }
    net.pointProj["weight"] = ld.make({ E, m.pointIn }, ld.wDt, std::move(w));
    net.pointProj["bias"] = ld.make({ E }, ld.wDt, std::vector<float>(pb));
    net.pointWindowPos["shift"] = ld.make({ m.pointWindow * m.pointWindow + 1, E }, ld.wDt, ld.floats(pt + "pos_embed_window"));
    const std::vector<float> grid = ld.floats(pt + "pos_embed");   // [E, 32, 32]
    const uint32_t W = m.pointWindows();
    std::vector<float> rows(size_t(W) * E);
    for (uint32_t c = 0; c < E; ++c)
        for (uint32_t r = 0; r < W; ++r)
            rows[size_t(r) * E + c] = grid[size_t(c) * W + r];
    net.pointPos["shift"] = ld.make({ W, E }, ld.wDt, std::move(rows));
    ld.vitBlock(net.pointBlock, pt + "blocks.0.", false);
    ld.projection(net.pointNorm, net.pointProjNet, 2);

    // idx_emb per group: crop 0, full 1 (image, mask, pointmap)
    const std::vector<float> idx = ld.floats(std::string(kCond) + "idx_emb");
    const uint32_t crop = ld.faults.swapGroups ? 1 : 0, full = 1 - crop;
    const uint32_t T = m.dinoTokens();
    const std::pair<uint32_t, uint32_t> groups[] = { { T, crop }, { T, full }, { T, crop }, { T, full },
                                                     { W, crop }, { W, full } };
    std::vector<float> table;
    table.reserve(size_t(m.condTokens()) * m.dim);
    for (auto [n, g] : groups)
        for (uint32_t r = 0; r < n; ++r)
            table.insert(table.end(), idx.begin() + size_t(g) * m.dim, idx.begin() + size_t(g + 1) * m.dim);
    net.groupEmbed["shift"] = ld.make({ m.condTokens(), m.dim }, ld.wDt, std::move(table));

    return { ld.make({ 4, 1, D }, ld.aDt, std::move(cls4)), ld.make({ 4, m.registers, D }, ld.aDt, std::move(regs4)) };
}


inline void loadKv(KvNet& net, const ModelConfig& m, const Loader& ld)
{
    for (uint32_t b = 0; b < m.blocks; ++b)
        for (uint32_t s = 0; s < 2; ++s)
            ld.linear(net.kv[2 * b + s].proj,
                      std::string(kFlow) + "blocks." + std::to_string(b) + ".cross_attn." + kStreams[s] + ".to_kv");
}


// The weights two FlowNets (conditional and zero-condition) share: the second net's
// nodes take the first's tensors, so they are uploaded once.
inline void loadFlow(FlowNet& net, const ModelConfig& m, const Loader& ld)
{
    const std::string f = kFlow;
    const uint32_t D = m.dim;
    ld.linear(net.t1, f + "t_embedder.mlp.0");
    ld.linear(net.t2, f + "t_embedder.mlp.2");
    ld.linear(net.d1, f + "d_embedder.mlp.0");
    ld.linear(net.d2, f + "d_embedder.mlp.2");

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
        net.adaLN["weight"] = ld.make({ m.modRows() * D, D }, ld.wDt, std::move(w));
        net.adaLN["bias"] = ld.make({ m.modRows() * D }, ld.wDt, std::move(bias));
    }

    {   // latents in and out
        const std::string s = f + "latent_mapping.shape.";
        net.shapeIn["weight"] = ld.tensor(s + "input_layer.weight", ld.wDt);
        std::vector<float> table = ld.floats(s + "pos_emb");
        const std::vector<float> b = ld.floats(s + "input_layer.bias");
        for (size_t i = 0; i < table.size(); ++i)
            table[i] += b[i % D];
        net.shapePos["shift"] = ld.make({ m.shapeTokens, D }, ld.wDt, std::move(table));
        ld.linear(net.shapeOut, s + "out_layer");

        std::vector<float> win(size_t(D) * m.poseIn, 0.0f), wout(size_t(m.poseIn) * D, 0.0f), bout(m.poseIn, 0.0f);
        std::vector<float> ptable(size_t(m.poseTokens) * D);
        for (uint32_t i = 0; i < 4; ++i)
        {
            const std::string p = f + "latent_mapping." + kPose[i] + ".";
            const std::vector<float> wi = ld.floats(p + "input_layer.weight"), bi = ld.floats(p + "input_layer.bias");
            const std::vector<float> pe = ld.floats(p + "pos_emb");
            const std::vector<float> wo = ld.floats(p + "out_layer.weight"), bo = ld.floats(p + "out_layer.bias");
            const uint32_t c0 = kPoseCols[i], n = kPoseWidth[i];
            for (uint32_t o = 0; o < D; ++o)
                for (uint32_t c = 0; c < n; ++c)
                    win[size_t(o) * m.poseIn + c0 + c] = wi[size_t(o) * n + c];
            for (uint32_t c = 0; c < n; ++c)
            {
                std::copy_n(wo.begin() + size_t(c) * D, D, wout.begin() + size_t(c0 + c) * D);
                bout[c0 + c] = bo[c];
            }
            for (uint32_t j = 0; j < D; ++j)
                ptable[size_t(i) * D + j] = bi[j] + pe[j];
        }
        net.poseIn["weight"] = ld.make({ D, m.poseIn }, ld.wDt, std::move(win));
        net.posePos["shift"] = ld.make({ m.poseTokens, D }, ld.wDt, std::move(ptable));
        net.poseOut["weight"] = ld.make({ m.poseIn, D }, ld.wDt, std::move(wout));
        net.poseOut["bias"] = ld.make({ m.poseIn }, ld.wDt, std::move(bout));
        const std::vector<float> ones(D, 1.0f);
        net.shapeNorm["scale"] = ld.make({ D }, Loader::fp32, std::vector<float>(ones));
        net.poseNorm["scale"] = ld.make({ D }, Loader::fp32, std::vector<float>(ones));
    }

    for (uint32_t b = 0; b < m.blocks; ++b)
    {
        const std::string p = f + "blocks." + std::to_string(b) + ".";
        group::MotStream* streams[2] = { &net.blocks[b].shape, &net.blocks[b].pose };
        for (uint32_t s = 0; s < 2; ++s)
        {
            group::MotStream& st = *streams[s];
            const std::string n = kStreams[s];
            const std::string sa = kStreams[ld.faults.swapStreams ? 1 - s : s];
            ld.linear(st.qkv.proj, p + "self_attn.to_qkv." + sa);
            st.qkv.gammaQ["scale"] = ld.make({ m.heads, D / m.heads }, ld.wDt, ld.floats(p + "self_attn.q_rms_norm." + sa + ".gamma"));
            st.qkv.gammaK["scale"] = ld.make({ m.heads, D / m.heads }, ld.wDt, ld.floats(p + "self_attn.k_rms_norm." + sa + ".gamma"));
            ld.linear(st.outAttn, p + "self_attn.to_out." + sa);
            ld.norm(st.norm2, p + "norm2." + n);
            if (st.crossQ)
            {
                ld.linear(*st.crossQ, p + "cross_attn." + n + ".to_q");
                ld.linear(*st.crossOut, p + "cross_attn." + n + ".to_out");
            }
            else
            {   // to_out(b_v) = W_o b_v + b_o, in double
                const std::vector<float> kvb = ld.floats(p + "cross_attn." + n + ".to_kv.bias");
                const std::vector<float> wo = ld.floats(p + "cross_attn." + n + ".to_out.weight");
                const std::vector<float> bo = ld.floats(p + "cross_attn." + n + ".to_out.bias");
                std::vector<float> c(D);
                for (uint32_t o = 0; o < D; ++o)
                {
                    double acc = bo[o];
                    for (uint32_t i = 0; i < D; ++i)
                        acc += double(wo[size_t(o) * D + i]) * kvb[D + i];
                    c[o] = float(acc);
                }
                (*st.crossConst)["shift"] = ld.make({ D }, ld.wDt, std::move(c));
            }
            ld.linear(st.mlp.fc1, p + "mlp." + n + ".mlp.0");
            ld.linear(st.mlp.fc2, p + "mlp." + n + ".mlp.2");
        }
    }
}

// The zero-condition net takes the conditional net's tensors (uploaded once), then its own
// constants (MotStream::crossConst).
inline void shareFlow(FlowNet& dst, const FlowNet& src, const ModelConfig& m, const Loader& ld)
{
    auto copy = [](vai::Node& d, const vai::Node& s) {
        for (const auto& [name, slot] : s.slots())
            if (slot.type() == vai::NodeSlot::persistent && s[name].validShape())
                d[name] = s[name];
    };
    copy(dst.t1, src.t1), copy(dst.t2, src.t2), copy(dst.d1, src.d1), copy(dst.d2, src.d2);
    copy(dst.adaLN, src.adaLN), copy(dst.shapeIn, src.shapeIn), copy(dst.poseIn, src.poseIn);
    copy(dst.shapePos, src.shapePos), copy(dst.posePos, src.posePos);
    copy(dst.shapeNorm, src.shapeNorm), copy(dst.poseNorm, src.poseNorm);
    copy(dst.shapeOut, src.shapeOut), copy(dst.poseOut, src.poseOut);
    for (uint32_t b = 0; b < m.blocks; ++b)
    {
        const group::MotStream* from[2] = { &src.blocks[b].shape, &src.blocks[b].pose };
        group::MotStream* to[2] = { &dst.blocks[b].shape, &dst.blocks[b].pose };
        for (uint32_t s = 0; s < 2; ++s)
        {
            copy(to[s]->qkv.proj, from[s]->qkv.proj);
            copy(to[s]->qkv.gammaQ, from[s]->qkv.gammaQ);
            copy(to[s]->qkv.gammaK, from[s]->qkv.gammaK);
            copy(to[s]->outAttn, from[s]->outAttn);
            copy(to[s]->norm2, from[s]->norm2);
            copy(to[s]->mlp.fc1, from[s]->mlp.fc1);
            copy(to[s]->mlp.fc2, from[s]->mlp.fc2);
            if (to[s]->crossConst)
            {
                const std::string p = std::string(kFlow) + "blocks." + std::to_string(b) + ".cross_attn." + kStreams[s];
                const uint32_t D = m.dim;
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
                (*to[s]->crossConst)["shift"] = ld.make({ D }, ld.wDt, std::move(c));
            }
        }
    }
}


// Conv3d [Co, Ci, 3, 3, 3] -> [Co, 27, Ci]; with shuffle, the output channels c * 8 + s
// move to s * (Co / 8) + c (Upsample3d).
inline void conv3d(vai::node::SparseConv3d& conv, const Loader& ld, const std::string& p, bool shuffle = false,
                   bool wrongAxes = false)
{
    const std::vector<float> w = ld.floats(p + ".weight"), b = ld.floats(p + ".bias");
    const uint32_t co = uint32_t(b.size()), ci = uint32_t(w.size() / (size_t(co) * 27));
    std::vector<float> lw(w.size()), lb(co);
    for (uint32_t o = 0; o < co; ++o)
    {
        uint32_t dst = o;
        if (shuffle)
        {
            const uint32_t c = o / 8;
            uint32_t s = o % 8;
            if (wrongAxes)   // (a, b, e) read as (e, b, a)
                s = ((s & 1) << 2) | (s & 2) | (s >> 2);
            dst = s * (co / 8) + c;
        }
        lb[dst] = b[o];
        for (uint32_t i = 0; i < ci; ++i)
            for (uint32_t t = 0; t < 27; ++t)
                lw[(size_t(dst) * 27 + t) * ci + i] = w[(size_t(o) * ci + i) * 27 + t];
    }
    conv["weight"] = ld.make({ co, 27, ci }, ld.wDt, std::move(lw));
    conv["bias"] = ld.make({ co }, ld.wDt, std::move(lb));
}

inline void loadDecoder(DecoderNet& net, const ModelConfig& m, const Loader& ld)
{
    const std::string d = kDec;
    conv3d(net.inputConv, ld, d + "input_layer");
    auto res = [&](group::ResBlock3d& r, const std::string& p) {
        ld.norm(r.norm1, p + ".norm1");
        ld.norm(r.norm2, p + ".norm2");
        conv3d(r.conv1, ld, p + ".conv1");
        conv3d(r.conv2, ld, p + ".conv2");
    };
    res(net.middle[0], d + "middle_block.0");
    res(net.middle[1], d + "middle_block.1");
    // blocks: res res up res res up res res
    const int resIdx[6] = { 0, 1, 3, 4, 6, 7 };
    for (int i = 0; i < 6; ++i)
        res(net.res[i], d + "blocks." + std::to_string(resIdx[i]));
    conv3d(net.ups[0].conv, ld, d + "blocks.2.conv", true, ld.faults.shuffleAxes);
    conv3d(net.ups[1].conv, ld, d + "blocks.5.conv", true, ld.faults.shuffleAxes);
    ld.norm(net.outNorm, d + "out_layer.0");
    conv3d(net.outConv, ld, d + "out_layer.2");
    (void)m;
}

}   // namespace model::experimental::sam3d_objects::meta

#endif   // EXPERIMENTAL_SAM3D_OBJECTS_META_WEIGHTS_H
