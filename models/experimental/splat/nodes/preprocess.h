#ifndef EXPERIMENTAL_SPLAT_NODES_PREPROCESS_H
#define EXPERIMENTAL_SPLAT_NODES_PREPROCESS_H

#include "models/experimental/splat/kernels.h"

namespace model::experimental::splat::node {

/*=============================================================================
  Preprocess - activate, project and cull 3D Gaussians for one pinhole camera
  Inputs (fp32):
    means     [N, 3]   world position
    scales    [N, 3]   log scale
    quats     [N, 4]   rotation (w, x, y, z), any norm
    opacities [N] or [N, 1]   logit
    colors    [N, 3]   SH degree-0 coefficients (shColors) or linear RGB
    camera    [20]     world-to-camera 4x4, row-major, OpenCV axes (x right,
                       y down, z forward), then fx, fy, cx, cy in pixels
  Outputs:
    geom  [N, 8]  (x, y, conicA, conicB, conicC, opacity, rectX, rectY): pixel
                  centre, inverse 2D covariance, sigmoid opacity, the tile range
                  [min, max) per axis as raw uint min | max << 16
    depth [N]     camera z
    rgb   [N, 4]  (r, g, b, 0): max(0.5 + C0 * sh, 0) or the RGB as given
    tiles [N]     raw uint32: 16x16 tiles the 3-sigma box covers, 0 when culled

  Covariance R diag(s)^2 R^T, then J W Sigma W^T J^T with the Jacobian's x/y
  clamped to 1.3x the field of view, plus eps2d (0.3) on the diagonal. The box
  is ceil(3 sqrt(diag)) per axis. Culled: z < nearPlane, opacity < 1/255, a
  singular 2D covariance, or a box off the image. Only tiles is written for a
  culled Gaussian; read the others where tiles > 0.
=============================================================================*/
class Preprocess : public vai::Node
{
    eva::ComputePipeline pipe_;
    eva::DescriptorSet ds_;
    uint32_t n_ = 0;

public:
    struct Config
    {
        uint32_t width = 0;
        uint32_t height = 0;
        bool shColors = true;   // colors are SH degree-0 coefficients; false: linear RGB
        float nearPlane = 0.01f;
        float eps2d = 0.3f;   // low-pass dilation of the 2D covariance
    };
    const Config config_;

    explicit Preprocess(Config config);
    void prepare() override;
    void run(eva::CommandBuffer cmd) override;
};


inline Preprocess::Preprocess(Config config)
: config_(config)
{
    VAI_ASSERT(config_.width > 0 && config_.height > 0);
    // The tile range packs into 16 bits per bound.
    VAI_ASSERT(tilesAlong(config_.width) < 65536u && tilesAlong(config_.height) < 65536u);
    for (auto name : { "means", "scales", "quats", "opacities", "colors", "camera" })
        addSlot(name, vai::NodeSlot::input);
    for (auto name : { "geom", "depth", "rgb", "tiles" })
        addSlot(name, vai::NodeSlot::output);
}

inline void Preprocess::prepare()
{
    const auto& means = (*this)["means"];
    VAI_ASSERT(means.shape().size() == 2 && means.shape()[1] == 3);
    n_ = means.shape()[0];
    VAI_ASSERT(n_ > 0);
    auto expect = [&](const char* name, uint32_t width) {
        const auto& t = (*this)[name];
        VAI_ASSERT(t.dtype() == vai::Dtype::Fp32);
        VAI_ASSERT(t.numElements() == size_t(n_) * width);
    };
    expect("means", 3);
    expect("scales", 3);
    expect("quats", 4);
    expect("opacities", 1);
    expect("colors", 3);
    VAI_ASSERT((*this)["camera"].dtype() == vai::Dtype::Fp32 && (*this)["camera"].numElements() == 20);

    if (!pipe_)
    {
        pipe_ = pipelinePool().request(
            EXPERIMENTAL_SPLAT_SHADER_OUTPUT_DIR,
            "preprocess",
            { eva::constant_id<0>(uint32_t(config_.shColors)) },
            {});
        ds_ = vai::gVaiDestSetPool(pipe_.descSetLayout(0));
    }

    (*this)["geom"] = vai::Tensor({ n_, 8 }, vai::Dtype::Fp32);
    (*this)["depth"] = vai::Tensor({ n_ }, vai::Dtype::Fp32);
    (*this)["rgb"] = vai::Tensor({ n_, 4 }, vai::Dtype::Fp32);
    (*this)["tiles"] = vai::Tensor({ n_ }, vai::Dtype::Fp32);
}

inline void Preprocess::run(eva::CommandBuffer cmd)
{
    ds_.write({
        (*this)["means"].buffer(),
        (*this)["scales"].buffer(),
        (*this)["quats"].buffer(),
        (*this)["opacities"].buffer(),
        (*this)["colors"].buffer(),
        (*this)["camera"].buffer(),
        (*this)["geom"].buffer(),
        (*this)["depth"].buffer(),
        (*this)["rgb"].buffer(),
        (*this)["tiles"].buffer(),
    });
    struct
    {
        uint32_t n, width, height, tilesX, tilesY;
        float nearPlane, eps2d;
    } pc = {
        n_,
        config_.width,
        config_.height,
        tilesAlong(config_.width),
        tilesAlong(config_.height),
        config_.nearPlane,
        config_.eps2d
    };
    cmd.bindPipeline(pipe_).bindDescSets({ ds_ }).setPushConstants(0, sizeof(pc), &pc);
    dispatchLinear(cmd, device(), CEIL_DIV(n_, 256u));
    nodeEndBarrier(cmd);
}

}   // namespace model::experimental::splat::node

#endif   // EXPERIMENTAL_SPLAT_NODES_PREPROCESS_H
