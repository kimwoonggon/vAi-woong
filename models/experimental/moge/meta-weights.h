/*=============================================================================
  Written by   (contributor)
  Checkpoint   data/ckpts/moge-vitl/: Ruicheng/moge-vitl's model.pt rewritten as
               safetensors by convert-checkpoint.py (values and dtype as published,
               FP32). FP16 runs cast at load time.

               What the loader changes, all exact rearrangements (up to one
               rounding where a product or a sum is formed):
               - DINOv2: LayerScale ls1 / ls2 folded into attn.proj / mlp.fc2
                 (gamma * (W x + b)); the patch conv [1024, 3, 14, 14] as a Linear
                 over (c, kh, kw); cls_token + pos_embed[0] as the constant row the
                 net concatenates (MogeHost keeps it); pos_embed itself is
                 interpolated per image by the host.
               - head.projects: four 1x1 convs [512, 1024, 1, 1] as Linears on the
                 token rows; their four biases summed into the first.
               - ConvTranspose2d [Ci, Co, 2, 2] as a 1x1 conv [4 Co, Ci] with output
                 channel co * 4 + a * 2 + b (= weight[:, co, a, b]), bias repeated.
               - the output heads: the two 3x3 convs [32, 66, 3, 3] stacked into
                 [64, 66, 3, 3]; the two 1x1 convs into a block-diagonal [4, 64, 1, 1]
                 (points rows 0..2 read channels 0..31, the mask row 32..63).
=============================================================================*/

#ifndef EXPERIMENTAL_MOGE_META_WEIGHTS_H
#define EXPERIMENTAL_MOGE_META_WEIGHTS_H

#include "net.h"
#include "vai/engine/weights.h"
#include <cstdint>
#include <string>
#include <utility>
#include <vector>


namespace model::experimental::moge::meta {

// Deliberate faults, for showing the verification catches them (demo --perturb).
struct Faults
{
    bool noLayerScale = false;   // DINOv2's LayerScale left out
    bool shuffleAxes = false;    // the transposed conv's sub-positions read (b, a) for (a, b)
};


class Loader
{
    const vai::Checkpoint& ckpt_;

public:
    vai::Dtype wDt;
    Faults faults;
    static constexpr vai::Dtype fp32 = vai::Dtype::Fp32;

    Loader(const vai::Checkpoint& ckpt, vai::Dtype wDt, const Faults& faults = {})
    : ckpt_(ckpt)
    , wDt(wDt)
    , faults(faults)
    {
    }

    std::vector<float> floats(const std::string& k) const
    {
        const vai::Tensor t(ckpt_[k], fp32);
        const float* v = static_cast<const float*>(t.hostData());
        return { v, v + t.numElements() };
    }
    std::vector<uint32_t> shape(const std::string& k) const { return ckpt_[k].getShape(); }
    vai::Tensor tensor(const std::string& k, vai::Dtype dt) const { return vai::Tensor(ckpt_[k], dt); }
    static vai::Tensor make(std::vector<uint32_t> shape, vai::Dtype dt, std::vector<float>&& v)
    {
        return vai::Tensor(std::move(shape), dt).setFloats(std::move(v));
    }

    void linear(vai::node::Linear& lin, const std::string& p) const
    {
        lin["weight"] = tensor(p + ".weight", wDt);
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

    void conv(vai::node::Convolution& c, const std::string& p) const
    {
        c["weight"] = tensor(p + ".weight", wDt);
        c["bias"] = tensor(p + ".bias", wDt);
    }

    void vitBlock(VitBlock& blk, const std::string& p) const
    {
        norm(blk.norm1, p + "norm1");
        norm(blk.norm2, p + "norm2");
        linear(blk.mhAttn.projQKV, p + "attn.qkv");
        linear(blk.ffn.fc1, p + "mlp.fc1");
        if (faults.noLayerScale)
        {
            linear(blk.mhAttn.projOut, p + "attn.proj");
            linear(blk.ffn.fc2, p + "mlp.fc2");
            return;
        }
        scaledLinear(blk.mhAttn.projOut, p + "attn.proj", floats(p + "ls1.gamma"));
        scaledLinear(blk.ffn.fc2, p + "mlp.fc2", floats(p + "ls2.gamma"));
    }
};


// What the host keeps from the checkpoint (per image: the cls row and the interpolation
// of the patch position table).
struct HostConstants
{
    std::vector<float> cls;        // [1024] cls_token + pos_embed[0]
    std::vector<float> posGrid;    // [1024, 37, 37] pos_embed[1:] channel-first
};

inline HostConstants loadNet(MogeNet& net, const ModelConfig& m, const Loader& ld)
{
    const std::string b = "backbone.", h = "head.";
    const uint32_t D = m.dim;

    net.patchProj["weight"] = ld.make({ D, m.patchIn() }, ld.wDt, ld.floats(b + "patch_embed.proj.weight"));
    net.patchProj["bias"] = ld.tensor(b + "patch_embed.proj.bias", ld.wDt);
    for (uint32_t i = 0; i < m.blocks; ++i)
        ld.vitBlock(net.blocks[i], b + "blocks." + std::to_string(i) + ".");
    for (auto& n : net.norms)
        ld.norm(n, b + "norm");

    // the four projections: Linears, biases summed into the first
    std::vector<float> bias(m.projDim, 0.0f);
    for (uint32_t i = 0; i < net.proj.size(); ++i)
    {
        const std::string p = h + "projects." + std::to_string(i);
        net.proj[i]["weight"] = ld.make({ m.projDim, D }, ld.wDt, ld.floats(p + ".weight"));
        const std::vector<float> bi = ld.floats(p + ".bias");
        for (uint32_t o = 0; o < m.projDim; ++o)
            bias[o] += bi[o];
    }
    net.proj[0]["bias"] = ld.make({ m.projDim }, ld.wDt, std::move(bias));

    for (size_t u = 0; u < net.ups.size(); ++u)
    {
        group::UpsampleBlock& up = net.ups[u];
        const std::string p = h + "upsample_blocks." + std::to_string(u) + ".";
        {   // ConvTranspose2d [Ci, Co, 2, 2] -> 1x1 conv [4 Co, Ci], channel co * 4 + a * 2 + b
            const std::string k = p + "0.0";
            const std::vector<uint32_t> s = ld.shape(k + ".weight");
            const uint32_t Ci = s[0], Co = s[1];
            const std::vector<float> wt = ld.floats(k + ".weight"), bt = ld.floats(k + ".bias");
            std::vector<float> w(size_t(4) * Co * Ci), bb(size_t(4) * Co);
            for (uint32_t co = 0; co < Co; ++co)
                for (uint32_t a = 0; a < 2; ++a)
                    for (uint32_t c = 0; c < 2; ++c)
                    {
                        const uint32_t o = co * 4 + (ld.faults.shuffleAxes ? c * 2 + a : a * 2 + c);
                        for (uint32_t ci = 0; ci < Ci; ++ci)
                            w[size_t(o) * Ci + ci] = wt[((size_t(ci) * Co + co) * 2 + a) * 2 + c];
                        bb[o] = bt[co];
                    }
            up.deconv["weight"] = ld.make({ 4 * Co, Ci, 1, 1 }, ld.wDt, std::move(w));
            up.deconv["bias"] = ld.make({ 4 * Co }, ld.wDt, std::move(bb));
        }
        ld.conv(up.conv.conv, p + "0.1");
        for (size_t r = 0; r < up.res.size(); ++r)
        {
            const std::string q = p + std::to_string(r + 1) + ".layers.";
            ld.norm(up.res[r].norm1, q + "0");
            ld.conv(up.res[r].conv1.conv, q + "2");
            ld.norm(up.res[r].norm2, q + "3");
            ld.conv(up.res[r].conv2.conv, q + "5");
        }
    }

    {   // the two output heads as one conv pair
        const std::string p0 = h + "output_block.0.", p1 = h + "output_block.1.";
        std::vector<float> w = ld.floats(p0 + "0.weight"), w1 = ld.floats(p1 + "0.weight");
        std::vector<float> bb = ld.floats(p0 + "0.bias"), b1 = ld.floats(p1 + "0.bias");
        const std::vector<uint32_t> s = ld.shape(p0 + "0.weight");   // [32, 66, 3, 3]
        w.insert(w.end(), w1.begin(), w1.end());
        bb.insert(bb.end(), b1.begin(), b1.end());
        net.outConv.conv["weight"] = ld.make({ 2 * s[0], s[1], 3, 3 }, ld.wDt, std::move(w));
        net.outConv.conv["bias"] = ld.make({ 2 * s[0] }, ld.wDt, std::move(bb));

        const uint32_t C = s[0];
        const std::vector<float> pw = ld.floats(p0 + "2.weight"), pb = ld.floats(p0 + "2.bias");   // [3, 32]
        const std::vector<float> mw = ld.floats(p1 + "2.weight"), mb = ld.floats(p1 + "2.bias");   // [1, 32]
        std::vector<float> wo(size_t(4) * 2 * C, 0.0f);
        for (uint32_t o = 0; o < 3; ++o)
            for (uint32_t i = 0; i < C; ++i)
                wo[size_t(o) * 2 * C + i] = pw[size_t(o) * C + i];
        for (uint32_t i = 0; i < C; ++i)
            wo[size_t(3) * 2 * C + C + i] = mw[i];
        net.outProj["weight"] = ld.make({ 4, 2 * C, 1, 1 }, ld.wDt, std::move(wo));
        net.outProj["bias"] = ld.make({ 4 }, ld.wDt, { pb[0], pb[1], pb[2], mb[0] });
    }

    HostConstants hc;
    const std::vector<float> pos = ld.floats(b + "pos_embed");   // [1 + 37 * 37, D]
    hc.cls = ld.floats(b + "cls_token");
    for (uint32_t j = 0; j < D; ++j)
        hc.cls[j] += pos[j];
    const uint32_t G = m.posGrid * m.posGrid;
    hc.posGrid.resize(size_t(D) * G);
    for (uint32_t r = 0; r < G; ++r)
        for (uint32_t c = 0; c < D; ++c)
            hc.posGrid[size_t(c) * G + r] = pos[size_t(1 + r) * D + c];
    return hc;
}

}   // namespace model::experimental::moge::meta

#endif   // EXPERIMENTAL_MOGE_META_WEIGHTS_H
