/*=============================================================================
  bench-sam3d-texture-ops: the texture stage's heavy ops alone, at a case's
  shapes (its 07 voxels): the sparse convolutions, the flow's dense self and
  cross attention, its MLP-sized Linear, the decoder's window attention.
  FP32 and FP16, synthetic values; GPU time per op, wall clock with sync.
  Usage: bench-sam3d-texture-ops [case dir]
=============================================================================*/
#include "models/experimental/sam3d_objects/texture.h"
#include "models/experimental/sam3d_objects/verify.h"
#include "vai/nodes/attention.h"
#include <chrono>
#include <cstdio>

using namespace model::experimental::sam3d_objects;

struct ConvNet : vai::NeuralNet
{
    vai::node::SparseConv3d conv;
    ConvNet(const vai::NeuralNetConfig& c, uint32_t ci, uint32_t co) : NeuralNet(c), conv({ .inDim = ci, .outDim = co })
    {
        input("x") - conv - output("y");
        input("nb") - "neighbours"/conv;
    }
};
struct AttnNet : vai::NeuralNet
{
    vai::node::Attention attn;
    AttnNet(const vai::NeuralNetConfig& c) : NeuralNet(c), attn({ .headDim = 64, .numQHeads = 16 })
    {
        input("q") - "Q"/attn;
        input("k") - "K"/attn;
        input("v") - "V"/attn;
        attn - output("y");
    }
};
struct LinNet : vai::NeuralNet
{
    vai::node::Linear lin;
    LinNet(const vai::NeuralNetConfig& c, uint32_t i, uint32_t o) : NeuralNet(c), lin({ .inDim = i, .outDim = o })
    {
        input("x") - lin - output("y");
    }
};
struct VarNet : vai::NeuralNet
{
    vai::node::VarlenAttention attn;
    VarNet(const vai::NeuralNetConfig& c) : NeuralNet(c), attn({ .numHeads = 12, .headDim = 64, .packedQKV = true })
    {
        input("q") - "Q"/attn;
        input("s") - "sequences"/attn;
        attn - output("y");
    }
};

template <class F> double timeIt(F f, int n = 3)
{
    f();
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < n; ++i)
        f();
    return msSince(t0) / n;
}

vai::Tensor rnd(std::vector<uint32_t> s, vai::Dtype dt)
{
    size_t n = 1;
    for (auto d : s) n *= d;
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = float((i * 2654435761u) % 1000) / 1000.0f - 0.5f;
    return vai::Tensor(std::move(s), dt).setFloats(std::move(v));
}

int main(int argc, char** argv)
{
    const std::string caseDir = argc > 1 ? argv[1] : "data/verify/conformance/sam3d_objects/shoe";
    Verifier v(caseDir, false);
    std::vector<Coord> coords;
    auto c4 = v.loadInts("07_ss_decoder.safetensors", "coords");
    for (size_t i = 0; i + 3 < c4.size(); i += 4) coords.push_back({ c4[i + 1], c4[i + 2], c4[i + 3] });
    const TextureConfig m;
    const VoxelTables t = voxelTables(coords, m);
    const uint32_t N = coords.size(), M = t.coarse.size();
    printf("N %u M %u\n", N, M);
    for (vai::Dtype dt : { vai::Dtype::Fp32, vai::Dtype::Fp16 })
    {
        const char* name = dt == vai::Dtype::Fp32 ? "FP32" : "FP16";
        vai::NeuralNetConfig nc{ .wDefaultDtype = dt, .oDefaultDtype = dt };
        auto conv = [&](uint32_t rows, const std::vector<uint32_t>& nb, uint32_t ci, uint32_t co, const char* what) {
            ConvNet net(nc, ci, co);
            net.conv["weight"] = rnd({ co, 27, ci }, dt);
            net.conv["bias"] = rnd({ co }, dt);
            vai::Tensor x = rnd({ rows, ci }, dt), nbT = indexTensor(nb, { rows, 27 }), y;
            const double ms = timeIt([&] { net({ { "x", x }, { "nb", nbT } }, { { "y", &y } }); net.sync(); });
            printf("%s conv %-28s %8.1f ms  %.0f GFLOP/s\n", name, what, ms, 2.0 * rows * 27 * ci * co / ms / 1e6);
        };
        conv(N, t.nbFine, 2048, 128, "out0.conv1 N x 2048->128");
        conv(N, t.nbFine, 128, 128, "N x 128->128");
        conv(M, t.nbCoarse, 1024, 1024, "M x 1024->1024");
        auto attn = [&](uint32_t tk, const char* what) {
            AttnNet net(nc);
            vai::Tensor q = rnd({ 16, M, 64 }, dt), k = rnd({ 16, tk, 64 }, dt), vv = rnd({ 16, tk, 64 }, dt), y;
            const double ms = timeIt([&] { net({ { "q", q }, { "k", k }, { "v", vv } }, { { "y", &y } }); net.sync(); });
            printf("%s attention %-23s %8.1f ms  %.0f GFLOP/s\n", name, what, ms, 4.0 * M * tk * 1024 / ms / 1e6);
        };
        attn(M, "self M x M");
        attn(m.condTokens(), "cross M x 5496");
        auto lin = [&](uint32_t rows, uint32_t i, uint32_t o) {
            LinNet net(nc, i, o);
            net.lin["weight"] = rnd({ o, i }, dt);
            net.lin["bias"] = rnd({ o }, dt);
            vai::Tensor x = rnd({ rows, i }, dt), y;
            const double ms = timeIt([&] { net({ { "x", x } }, { { "y", &y } }); net.sync(); });
            printf("%s linear %u x %u -> %u        %8.1f ms  %.0f GFLOP/s\n", name, rows, i, o, ms, 2.0 * rows * i * o / ms / 1e6);
        };
        lin(M, 1024, 4096);
        lin(N, 768, 3072);
        {
            VarNet net(nc);
            vai::Tensor q = rnd({ N, 3, 12, 64 }, dt), s = indexTensor(t.win0, { uint32_t(t.win0.size()) }), y;
            const double ms = timeIt([&] { net({ { "q", q }, { "s", s } }, { { "y", &y } }); net.sync(); });
            printf("%s varlen attention (decoder windows) %8.1f ms\n", name, ms);
        }
    }
    return 0;
}
