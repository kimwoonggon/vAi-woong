/*=============================================================================
  Bench        bench-sam3d-objects - where one evaluation of the SS flow spends its
               GPU time, and the kernels it runs at their real shapes.

               bench-sam3d-objects flow  [--fp32] [--tags] [--repeats N] [--case DIR] [--ckpt DIR]
                   one conditional and one zero-condition FlowNet evaluation, N times
                   each: the wall time per evaluation (min / median); --tags adds the
                   per-node GPU timestamps of the Linear / Attention nodes (on MoltenVK
                   the timestamped forward was lost to ERROR_DEVICE_LOST, and single-node
                   timestamps read 0: time the kernels with micro instead)
               bench-sam3d-objects micro [--fp32] [--repeats N]
                   one Linear / one Attention per net at the flow's shapes, GPU time
                   (min / median) and the achieved TFLOP/s
               bench-sam3d-objects attnbench [--fp32] [--repeats N]
                   Attention alone at the texture flow's shapes (shoe, 3902 tokens:
                   self 3902 x 3902, cross 3902 x 5496) and the SS flow's, wall min /
                   median and TFLOP/s (VAI_ATTN_APPLE=0 for attention-fa's)
               bench-sam3d-objects attncheck [--fp32]
                   the cross attention's output (Tq 4096, Tk 7528) against an fp64 host
                   reference on 64 queries per head: max / mean abs error (a tile
                   change's accuracy)
               bench-sam3d-objects lincheck [--fp32]
                   Linear against an fp64 host reference: the tile kernel's shapes (K
                   tails, odd N, just past the slab), bias, activations, the residual
                   either side, the scale, the GLU and a split; max abs error relative
                   to max |ref| per case (VAI_LINEAR_APPLE=0 for the mul_mm port's)
               bench-sam3d-objects linsweep [--fp32] [--repeats N]
                   Linear wall time over M = 9 .. 4096 at the flow's K / N and others
               bench-sam3d-objects device
                   what the Vulkan device reports (vendor, subgroup, coopmat, shared memory)
=============================================================================*/

#include "../sam3d.h"
#include "vai/nodes/attention.h"
#include "vai/nodes/linear.h"
#include "vai/nodes/sparse-conv3d.h"
#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

using namespace model::experimental::sam3d_objects;

namespace {

struct Args
{
    std::string mode = "flow";
    std::string ckpt = "data/ckpts/sam3d-objects";
    std::string caseDir = "data/verify/conformance/sam3d_objects/shoe";
    bool fp32 = false, tags = false;
    int repeats = 5;
};

Args parse(int argc, char** argv)
{
    Args a;
    for (int i = 1; i < argc; ++i)
    {
        const std::string s = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc)
                throw std::invalid_argument(s + " needs a value");
            return argv[++i];
        };
        if (s == "flow" || s == "micro" || s == "device" || s == "attncheck" || s == "attnbench" || s == "lincheck" || s == "linsweep")
            a.mode = s;
        else if (s == "--fp32")
            a.fp32 = true;
        else if (s == "--tags")
            a.tags = true;
        else if (s == "--repeats")
            a.repeats = std::stoi(next());
        else if (s == "--case")
            a.caseDir = next();
        else if (s == "--ckpt")
            a.ckpt = next();
        else
            throw std::invalid_argument("unknown argument " + s);
    }
    return a;
}

double msSinceNow(std::chrono::steady_clock::time_point t0)
{
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

struct Stats
{
    double min, median;
};

Stats stats(std::vector<double> v)
{
    std::sort(v.begin(), v.end());
    return { v.front(), v[v.size() / 2] };
}

std::vector<float> randomFloats(size_t n, float scale, uint32_t seed)
{
    std::mt19937 rng(seed);
    std::normal_distribution<float> d(0.0f, scale);
    std::vector<float> v(n);
    for (float& x : v)
        x = d(rng);
    return v;
}


/////////////////////////////////////////////////////////////////////////////////////////
// flow: the FlowNet's heavy nodes tagged by category
/////////////////////////////////////////////////////////////////////////////////////////

// Only the Linear and Attention nodes carry tags: Metal's timestamp heap holds 4096
// queries, two per tag, and every untagged node lands in the profile's "other"
// (norms, elementwise, copies, permutes).
void tagStream(group::MotStream& s, const std::string& stream)
{
    const std::string p = stream + ".";
    s.qkv.proj.setProfileTag(p + "linear.qkv");
    s.attn.setProfileTag(p + "attn_self");
    s.outAttn.setProfileTag(p + "linear.out");
    if (s.crossQ)
    {
        s.crossQ->setProfileTag(p + "linear.crossQ");
        s.crossAttn->setProfileTag(p + "attn_cross");
        s.crossOut->setProfileTag(p + "linear.crossOut");
    }
    s.mlp.fc1.setProfileTag(p + "linear.fc1");
    s.mlp.fc2.setProfileTag(p + "linear.fc2");
}

void tagFlow(FlowNet& f)
{
    for (auto* l : { &f.t1, &f.t2, &f.d1, &f.d2 })
        l->setProfileTag("adaLN.temb");
    f.adaLN.setProfileTag("adaLN.linear");
    f.modRows.setProfileTag("adaLN.copy");
    for (auto* l : { &f.shapeIn, &f.poseIn, &f.shapeOut, &f.poseOut })
        l->setProfileTag("io.linear");
    f.shapePos.setProfileTag("io.elementwise");
    f.posePos.setProfileTag("io.elementwise");
    f.shapeNorm.setProfileTag("io.norm");
    f.poseNorm.setProfileTag("io.norm");
    for (auto& b : f.blocks)
    {
        tagStream(b.shape, "shape");
        tagStream(b.pose, "pose");
    }
}

int runFlow(const Args& a)
{
    const vai::Dtype dt = a.fp32 ? vai::Dtype::Fp32 : vai::Dtype::Fp16;
    Geometry g(ModelConfig::geometry(), dt, dt);
    {
        const auto t0 = std::chrono::steady_clock::now();
        g.load(vai::Checkpoint(a.ckpt));
        printf("load %.0f ms\n", msSinceNow(t0));
    }

    // The condition tokens of the case (golden), so CondNet is skipped.
    {
        vai::SafetensorsParser p((a.caseDir + "/03_ss_cond.safetensors").c_str());
        vai::Tensor tok(p["tokens"], vai::Dtype::Fp32);
        tok = vai::Tensor({ 7528, 1024 }, vai::Dtype::Fp32).setFloats(static_cast<const float*>(tok.hostData()));
        g.setConditionTokens(tok);
        printf("KvNet %.0f ms\n", g.timings.kv);
    }

    const ModelConfig& m = g.cfg;
    Latents x;
    x.shape = randomFloats(size_t(m.shapeTokens) * m.shapeChannels, 1.0f, 1);
    x.rotation = randomFloats(6, 1.0f, 2);
    x.translation = randomFloats(3, 1.0f, 3);
    x.scale = randomFloats(3, 1.0f, 4);
    x.translationScale = randomFloats(1, 1.0f, 5);

    for (bool cond : { true, false })
    {
        FlowNet& f = cond ? g.flowNet() : g.flowNetUncond();
        if (a.tags)
            tagFlow(f);
        g.velocity(x, 0.4, cond);   // warm-up: records, uploads the weights, creates pipelines
        f.resetProfileRecords();

        std::vector<double> wall, gpuTotal;
        for (int r = 0; r < a.repeats; ++r)
        {
            const auto t0 = std::chrono::steady_clock::now();
            g.velocity(x, 0.4, cond);
            wall.push_back(msSinceNow(t0));
        }
        const Stats w = stats(wall);
        printf("\n### %s eval (%s): wall min %.1f ms, median %.1f ms over %d\n", cond ? "conditional" : "zero-condition",
               a.fp32 ? "FP32" : "FP16", w.min, w.median, a.repeats);
        for (double v : wall)
            printf("  wall %.1f\n", v);
        if (a.tags)
            f.printProfile(true);
    }
    return 0;
}


/////////////////////////////////////////////////////////////////////////////////////////
// micro: one node per net
/////////////////////////////////////////////////////////////////////////////////////////

struct LinNet : public vai::NeuralNet
{
    vai::node::Linear lin;
    // tag: a timestamped node (Metal's counter heaps run out past ~32 tagged nets in one process)
    LinNet(const vai::NeuralNetConfig& c, uint32_t in, uint32_t out, bool tag = true)
    : NeuralNet(c)
    , lin({ .inDim = in, .outDim = out })
    {
        input("in") - lin - output("out");
        if (tag)
            lin.setProfileTag("op");
    }
};

// A Linear on SparseConv3d's kernel: one tap, the identity table (its header's 1x1x1 case).
struct ConvLinNet : public vai::NeuralNet
{
    vai::node::SparseConv3d conv;
    ConvLinNet(const vai::NeuralNetConfig& c, uint32_t in, uint32_t out)
    : NeuralNet(c)
    , conv({ .inDim = in, .outDim = out })
    {
        input("in") - conv - output("out");
        input("nb") - "neighbours"/conv;
    }
};

struct AttnNet : public vai::NeuralNet
{
    vai::node::Attention attn;
    AttnNet(const vai::NeuralNetConfig& c, uint32_t H, uint32_t Dh)
    : NeuralNet(c)
    , attn({ .headDim = Dh, .numQHeads = H })
    {
        input("Q") - "Q"/attn;
        input("K") - "K"/attn;
        input("V") - "V"/attn;
        attn - output("out");
        attn.setProfileTag("op");
    }
};

template <typename Net> Stats timeNet(Net& net, vai::TensorDict in, int repeats, Stats* wallOut)
{
    vai::Tensor out;
    net(in, { { "out", &out } });   // warm-up
    net.sync();
    std::vector<double> gpu, wall;
    for (int r = 0; r < repeats; ++r)
    {
        net.resetProfileRecords();
        const auto t0 = std::chrono::steady_clock::now();
        net(in, { { "out", &out } });
        net.sync();
        wall.push_back(msSinceNow(t0));
        gpu.push_back(net.getGpuTimeMs("op"));
    }
    if (wallOut)
        *wallOut = stats(wall);
    return stats(gpu);
}

void benchLinear(const vai::NeuralNetConfig& c, vai::Dtype dt, const char* name, uint32_t M, uint32_t K, uint32_t N,
                 int repeats, bool tag = true)
{
    LinNet net(c, K, N, tag);
    net.lin["weight"] = vai::Tensor({ N, K }, dt).setFloats(randomFloats(size_t(N) * K, 0.02f, 7));
    net.lin["bias"] = vai::Tensor({ N }, dt).setFloats(randomFloats(N, 0.02f, 8));
    vai::Tensor in = vai::Tensor({ M, K }, dt).setFloats(randomFloats(size_t(M) * K, 1.0f, 9));
    Stats wall{};
    const Stats s = timeNet(net, { { "in", in } }, repeats, &wall);
    const double flop = 2.0 * M * K * N;
    const double bytes = (dt == vai::Dtype::Fp32 ? 4.0 : 2.0) * (double(M) * K + double(N) * K + double(M) * N);
    (void)s;   // single-node timestamps read 0 on MoltenVK: rates from the wall clock (sync included)
    printf("linear %-14s M=%-5u K=%-5u N=%-6u  wall min %8.3f med %8.3f ms  %6.2f TFLOP/s  %6.1f GB/s\n", name, M, K, N,
           wall.min, wall.median, flop / (wall.min * 1e9), bytes / (wall.min * 1e6));
}

void benchConvLinear(const vai::NeuralNetConfig& c, vai::Dtype dt, const char* name, uint32_t M, uint32_t K, uint32_t N,
                     int repeats)
{
    ConvLinNet net(c, K, N);
    net.conv["weight"] = vai::Tensor({ N, 1, K }, dt).setFloats(randomFloats(size_t(N) * K, 0.02f, 7));
    net.conv["bias"] = vai::Tensor({ N }, dt).setFloats(randomFloats(N, 0.02f, 8));
    std::vector<uint32_t> idx(M);
    for (uint32_t i = 0; i < M; ++i)
        idx[i] = i;
    vai::Tensor nb = indexTensor(idx, { M, 1 });
    vai::Tensor in = vai::Tensor({ M, K }, dt).setFloats(randomFloats(size_t(M) * K, 1.0f, 9));
    Stats wall{};
    timeNet(net, { { "in", in }, { "nb", nb } }, repeats, &wall);
    printf("convlinear %-10s M=%-5u K=%-5u N=%-6u  wall min %8.3f med %8.3f ms  %6.2f TFLOP/s\n", name, M, K, N,
           wall.min, wall.median, 2.0 * M * K * N / (wall.min * 1e9));
}

void benchAttention(const vai::NeuralNetConfig& c, vai::Dtype dt, const char* name, uint32_t Tq, uint32_t Tk,
                    int repeats)
{
    const uint32_t H = 16, Dh = 64;
    AttnNet net(c, H, Dh);
    vai::Tensor q = vai::Tensor({ H, Tq, Dh }, dt).setFloats(randomFloats(size_t(H) * Tq * Dh, 1.0f, 10));
    vai::Tensor k = vai::Tensor({ H, Tk, Dh }, dt).setFloats(randomFloats(size_t(H) * Tk * Dh, 1.0f, 11));
    vai::Tensor v = vai::Tensor({ H, Tk, Dh }, dt).setFloats(randomFloats(size_t(H) * Tk * Dh, 1.0f, 12));
    Stats wall{};
    const Stats s = timeNet(net, { { "Q", q }, { "K", k }, { "V", v } }, repeats, &wall);
    const double flop = 4.0 * H * double(Tq) * Tk * Dh;
    (void)s;
    printf("attention %-11s Tq=%-5u Tk=%-5u H=16 Dh=64  wall min %8.3f med %8.3f ms  %6.2f TFLOP/s  (FA %d, cm %d)\n", name,
           Tq, Tk, wall.min, wall.median, flop / (wall.min * 1e9), net.attn.usingFa(), net.attn.usingCm());
}

int runMicro(const Args& a)
{
    const vai::Dtype dt = a.fp32 ? vai::Dtype::Fp32 : vai::Dtype::Fp16;
    const vai::NeuralNetConfig c{ .wDefaultDtype = dt, .oDefaultDtype = dt };
    printf("dtype %s, repeats %d\n", a.fp32 ? "FP32" : "FP16", a.repeats);
    benchLinear(c, dt, "qkv", 4096, 1024, 3072, a.repeats);
    benchLinear(c, dt, "out/crossQ", 4096, 1024, 1024, a.repeats);
    benchLinear(c, dt, "fc1", 4096, 1024, 4096, a.repeats);
    benchLinear(c, dt, "fc2", 4096, 4096, 1024, a.repeats);
    benchLinear(c, dt, "pose fc1", 4, 1024, 4096, a.repeats);
    benchLinear(c, dt, "adaLN", 1, 1024, 147456, a.repeats);
    benchLinear(c, dt, "square4k", 4096, 4096, 4096, a.repeats);
    benchConvLinear(c, dt, "qkv", 4096, 1024, 3072, a.repeats);
    benchConvLinear(c, dt, "fc1", 4096, 1024, 4096, a.repeats);
    benchConvLinear(c, dt, "fc2", 4096, 4096, 1024, a.repeats);
    benchConvLinear(c, dt, "square4k", 4096, 4096, 4096, a.repeats);
    benchAttention(c, dt, "self", 4096, 4096, a.repeats);
    benchAttention(c, dt, "cross", 4096, 7528, a.repeats);
    benchAttention(c, dt, "pose self", 4, 4100, a.repeats);
    benchAttention(c, dt, "pose cross", 4, 7528, a.repeats);
    return 0;
}

int runAttnBench(const Args& a)
{
    const vai::Dtype dt = a.fp32 ? vai::Dtype::Fp32 : vai::Dtype::Fp16;
    const vai::NeuralNetConfig c{ .wDefaultDtype = dt, .oDefaultDtype = dt };
    printf("dtype %s, repeats %d\n", a.fp32 ? "FP32" : "FP16", a.repeats);
    benchAttention(c, dt, "tex self", 3902, 3902, a.repeats);
    benchAttention(c, dt, "tex cross", 3902, 5496, a.repeats);
    benchAttention(c, dt, "self", 4096, 4096, a.repeats);
    benchAttention(c, dt, "cross", 4096, 7528, a.repeats);
    return 0;
}

int runAttnCheck(const Args& a)
{
    const vai::Dtype dt = a.fp32 ? vai::Dtype::Fp32 : vai::Dtype::Fp16;
    const vai::NeuralNetConfig c{ .wDefaultDtype = dt, .oDefaultDtype = dt };
    const uint32_t H = 16, Dh = 64, Tq = 4096, Tk = 7528, checked = 64;
    // The flow's Q / K are RMS-normed rows times sqrt(Dh) and a gamma: scale 2 makes peaky softmaxes.
    std::vector<float> qv = randomFloats(size_t(H) * Tq * Dh, 2.0f, 10), kv = randomFloats(size_t(H) * Tk * Dh, 2.0f, 11),
                       vv = randomFloats(size_t(H) * Tk * Dh, 1.0f, 12);
    auto rounded = [&](std::vector<float>& v, const std::vector<uint32_t>& shape) {
        vai::Tensor t = vai::Tensor(shape, dt).setFloats(v);
        v = toFloats(t);   // the reference sees the values the GPU reads
        return t;
    };
    vai::Tensor q = rounded(qv, { H, Tq, Dh }), k = rounded(kv, { H, Tk, Dh }), v = rounded(vv, { H, Tk, Dh });
    AttnNet net(c, H, Dh);
    vai::Tensor out;
    net({ { "Q", q }, { "K", k }, { "V", v } }, { { "out", &out } });
    net.sync();
    const std::vector<float> o = toFloats(out);   // [Tq, H, Dh]
    double maxErr = 0, sumErr = 0, maxRef = 0;
    size_t n = 0;
    std::vector<double> sc(Tk);
    for (uint32_t h = 0; h < H; ++h)
        for (uint32_t i = 0; i < checked; ++i)
        {
            const uint32_t t = i * (Tq / checked);
            const float* qr = &qv[(size_t(h) * Tq + t) * Dh];
            double mx = -1e300;
            for (uint32_t j = 0; j < Tk; ++j)
            {
                const float* kr = &kv[(size_t(h) * Tk + j) * Dh];
                double d = 0;
                for (uint32_t e = 0; e < Dh; ++e)
                    d += double(qr[e]) * kr[e];
                sc[j] = d / std::sqrt(double(Dh));
                mx = std::max(mx, sc[j]);
            }
            double den = 0;
            for (uint32_t j = 0; j < Tk; ++j)
                den += (sc[j] = std::exp(sc[j] - mx));
            for (uint32_t e = 0; e < Dh; ++e)
            {
                double r = 0;
                for (uint32_t j = 0; j < Tk; ++j)
                    r += sc[j] * vv[(size_t(h) * Tk + j) * Dh + e];
                r /= den;
                const double err = std::abs(r - o[(size_t(t) * H + h) * Dh + e]);
                maxErr = std::max(maxErr, err);
                maxRef = std::max(maxRef, std::abs(r));
                sumErr += err;
                ++n;
            }
        }
    printf("attncheck %s: max abs err %.3e, mean abs err %.3e (max |ref| %.3f) over %zu values\n", a.fp32 ? "FP32" : "FP16",
           maxErr, sumErr / n, maxRef, n);
    return 0;
}

/////////////////////////////////////////////////////////////////////////////////////////
// lincheck / linsweep: Linear's accuracy and its shapes
/////////////////////////////////////////////////////////////////////////////////////////

struct LinCase
{
    const char* name;
    uint32_t M, K, N;
    bool bias = true;
    vai::ActType act = vai::ActType::None;
    bool residual = false;
    vai::ResidualOrder order = vai::ResidualOrder::AfterActivation;
    float scale = 1.0f;
    bool glu = false;
    uint32_t splitSize = 0;
};

struct LinCheckNet : public vai::NeuralNet
{
    vai::node::Linear lin;
    LinCheckNet(const vai::NeuralNetConfig& c, const LinCase& k)
    : NeuralNet(c)
    , lin({ .inDim = k.K,
            .outDim = k.N,
            .acceptResidual = k.residual,
            .residualOrder = k.order,
            .actType = k.act,
            .scalarScale = k.scale,
            .splitSize = k.splitSize,
            .glu = k.glu })
    {
        input("in") - lin - output("out");
        if (k.residual)
            input("r") - "residual"/lin;
    }
};

double hostAct(vai::ActType a, double x)
{
    switch (a)
    {
    case vai::ActType::Relu: return std::max(0.0, x);
    case vai::ActType::Gelu: return 0.5 * x * (1.0 + std::erf(x / std::sqrt(2.0)));
    case vai::ActType::GeluTanh:
        return 0.5 * x * (1.0 + std::tanh(std::sqrt(2.0 / M_PI) * (x + 0.044715 * x * x * x)));
    case vai::ActType::Silu: return x / (1.0 + std::exp(-x));
    case vai::ActType::Sigmoid: return 1.0 / (1.0 + std::exp(-x));
    default: return x;
    }
}

int runLinCheck(const Args& a)
{
    const vai::Dtype dt = a.fp32 ? vai::Dtype::Fp32 : vai::Dtype::Fp16;
    const vai::NeuralNetConfig c{ .wDefaultDtype = dt, .oDefaultDtype = dt };
    using vai::ActType;
    using vai::ResidualOrder;
    const LinCase cases[] = {
        { "just past slab", 9, 256, 96 },
        { "k tail vec4", 33, 1000, 100 },
        { "k odd", 33, 101, 48, false },
        { "odd n gelu-tanh", 64, 128, 100, false, ActType::GeluTanh },
        { "relu", 33, 96, 48, true, ActType::Relu },
        { "gelu", 130, 256, 72, true, ActType::Gelu },
        { "residual after", 33, 64, 48, true, ActType::Relu, true, ResidualOrder::AfterActivation },
        { "residual before", 33, 64, 48, true, ActType::Relu, true, ResidualOrder::BeforeActivation },
        { "scale", 70, 192, 80, true, ActType::Silu, false, ResidualOrder::AfterActivation, 0.5f },
        { "glu silu", 40, 256, 192, true, ActType::Silu, false, ResidualOrder::AfterActivation, 1.0f, true },
        { "glu odd rows", 77, 96, 2 * 50, false, ActType::GeluTanh, false, ResidualOrder::AfterActivation, 1.0f, true },
        { "split", 16, 256, 64, true, ActType::None, false, ResidualOrder::AfterActivation, 1.0f, false, 64 },
        { "split k tail", 33, 1000, 48, false, ActType::None, false, ResidualOrder::AfterActivation, 1.0f, false, 100 },
        { "split glu", 40, 512, 128, true, ActType::Silu, false, ResidualOrder::AfterActivation, 1.0f, true, 128 },
        { "flow qkv", 4096, 1024, 3072 },
        { "flow fc2 gelu-tanh", 4096, 4096, 1024, true, ActType::GeluTanh },
    };
    printf("lincheck %s (VAI_LINEAR_APPLE %s)\n", a.fp32 ? "FP32" : "FP16",
           std::getenv("VAI_LINEAR_APPLE") ? std::getenv("VAI_LINEAR_APPLE") : "unset");
    uint32_t seed = 100;
    for (const LinCase& k : cases)
    {
        auto rounded = [&](std::vector<float>& v, const std::vector<uint32_t>& shape) {
            vai::Tensor t = vai::Tensor(shape, dt).setFloats(v);
            v = toFloats(t);
            return t;
        };
        std::vector<float> wv = randomFloats(size_t(k.N) * k.K, 1.0f / std::sqrt(float(k.K)), seed++),
                           xv = randomFloats(size_t(k.M) * k.K, 1.0f, seed++), bv = randomFloats(k.N, 0.5f, seed++),
                           rv = randomFloats(size_t(k.M) * k.N, 1.0f, seed++);
        LinCheckNet net(c, k);
        net.lin["weight"] = rounded(wv, { k.N, k.K });
        if (k.bias)
            net.lin["bias"] = rounded(bv, { k.N });
        vai::TensorDict in = { { "in", rounded(xv, { k.M, k.K }) } };
        if (k.residual)
            in["r"] = rounded(rv, { k.M, k.N });
        vai::Tensor out;
        net(in, { { "out", &out } });
        net.sync();
        const std::vector<float> o = toFloats(out);
        const uint32_t H = k.glu ? k.N / 2u : k.N;
        const uint32_t rowStep = k.M > 256u ? k.M / 64u : 1u;   // big shapes: 64 rows checked
        double maxErr = 0, maxRef = 0;
        bool finite = true;
        std::vector<double> y(k.N);
        for (uint32_t m = 0; m < k.M; m += rowStep)
        {
            for (uint32_t n = 0; n < k.N; ++n)
            {
                double d = k.bias ? bv[n] : 0.0;
                for (uint32_t e = 0; e < k.K; ++e)
                    d += double(xv[size_t(m) * k.K + e]) * wv[size_t(n) * k.K + e];
                y[n] = d;
            }
            for (uint32_t n = 0; n < H; ++n)
            {
                double r;
                if (k.glu)
                    r = hostAct(k.act, y[n]) * y[H + n];
                else
                {
                    const double res = k.residual ? rv[size_t(m) * k.N + n] : 0.0;
                    r = k.order == ResidualOrder::BeforeActivation ? k.scale * hostAct(k.act, y[n] + res)
                                                                   : k.scale * hostAct(k.act, y[n]) + res;
                }
                const float g = o[size_t(m) * H + n];
                finite &= std::isfinite(g);
                maxErr = std::max(maxErr, std::abs(r - g));
                maxRef = std::max(maxRef, std::abs(r));
            }
        }
        printf("  %-20s M=%-5u K=%-5u N=%-5u  max abs err %.3e  rel %.3e  (max |ref| %.3f)%s\n", k.name, k.M, k.K, k.N,
               maxErr, maxErr / std::max(maxRef, 1e-30), maxRef, finite ? "" : "  NON-FINITE");
    }
    return 0;
}

int runLinSweep(const Args& a)
{
    const vai::Dtype dt = a.fp32 ? vai::Dtype::Fp32 : vai::Dtype::Fp16;
    const vai::NeuralNetConfig c{ .wDefaultDtype = dt, .oDefaultDtype = dt };
    printf("linsweep %s, repeats %d (VAI_LINEAR_APPLE %s)\n", a.fp32 ? "FP32" : "FP16", a.repeats,
           std::getenv("VAI_LINEAR_APPLE") ? std::getenv("VAI_LINEAR_APPLE") : "unset");
    const uint32_t kn[][2] = { { 1024, 1024 }, { 1024, 4096 }, { 4096, 1024 }, { 768, 768 }, { 2048, 8192 } };
    const uint32_t ms[] = { 9, 16, 32, 64, 128, 256, 512, 1024, 4096 };
    for (const auto& p : kn)
        for (uint32_t M : ms)
            benchLinear(c, dt, "sweep", M, p[0], p[1], a.repeats, /*tag*/ false);
    return 0;
}

int runDevice()
{
    eva::Device d = vai::getVaiDevice();
    printf("vendor 0x%x device 0x%x driver %d\n", d.vendorID(), d.deviceID(), int(d.driverID()));
    printf("subgroup %u (min %u max %u), arithmetic %d, extended types %d\n", d.subgroupSize(), d.minSubgroupSize(),
           d.maxSubgroupSize(), d.supportsSubgroupArithmetic(), d.supportsSubgroupExtendedTypes());
    printf("cooperative matrix %d (%zu shapes)\n", d.supportsCooperativeMatrix(), d.cooperativeMatrixProperties().size());
    printf("compute blocks %u, shared memory %u B, timestamps %d\n", d.computeBlockCount(),
           d.maxComputeSharedMemorySize(), d.supportsTimestampQueries());
    const vai::node::Linear::PipeParamsTile t = vai::node::ggmlMulmmWarptile(4096, 1024, d);
    printf("linear tile for 4096x1024: wgSize %u sgSize %u wgM %u wgN %u wgK %u sgM %u sgN %u tM %u tN %u tK %u\n",
           t.wgSize, t.sgSize, t.wgM, t.wgN, t.wgK, t.sgM, t.sgN, t.tM, t.tN, t.tK);
    const vai::node::Attention::PipeParamsFA f = vai::node::selectFlashAttentionTile(64, 4096, 7528, 1, 4096, d);
    printf("FA tile Dh 64: wgSize %u sgSize %u wgRows %u wgKv %u dhSplit %u rowGroups %u coopmat %d stagingF16 %d "
           "accF16 %d shmemStaging %d\n",
           f.wgSize, f.sgSize, f.wgRows, f.wgKv, f.dhSplit, f.rowGroups, f.coopmat, f.stagingF16, f.accF16,
           f.shmemStaging);
    return 0;
}

}   // namespace

int main(int argc, char** argv)
{
    try
    {
        const Args a = parse(argc, argv);
        if (a.mode == "device")
            return runDevice();
        if (a.mode == "attncheck")
            return runAttnCheck(a);
        if (a.mode == "micro")
            return runMicro(a);
        if (a.mode == "attnbench")
            return runAttnBench(a);
        if (a.mode == "lincheck")
            return runLinCheck(a);
        if (a.mode == "linsweep")
            return runLinSweep(a);
        return runFlow(a);
    }
    catch (const std::exception& e)
    {
        fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
