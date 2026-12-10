/*=============================================================================
  Written by   (contributor)
  Model        3D Gaussian splat renderer (compute only)
  Renders      3DGS / TRELLIS-style Gaussians, e.g. SAM 3D Objects' output:
               xyz, log scale, quaternion (w, x, y, z), logit opacity, SH degree 0
  Math         EWA splatting with gsplat's conventions (Apache-2.0, reference only)
=============================================================================*/

#ifndef EXPERIMENTAL_SPLAT_NET_H
#define EXPERIMENTAL_SPLAT_NET_H

#include "groups/renderer.h"

namespace model::experimental::splat {

/////////////////////////////////////////////////////////////////////////////////////////
// Net - one render per call
// Inputs:  means [N,3], scales [N,3], quats [N,4], opacities [N], colors [N,3],
//          camera [20] (group::Renderer)
// Outputs: out0 [height, width, 4] fp32 RGBA, stats [4] raw uint32
//          (pairs drawn, pairs needed, capacity, 0)
// A new camera is a new input value only: the recorded commands replay.
/////////////////////////////////////////////////////////////////////////////////////////
struct Net : public vai::NeuralNet
{
    group::Renderer renderer;

    Net(const vai::NeuralNetConfig& netCfg, const group::Renderer::Config& cfg)
    : NeuralNet(netCfg)
    , renderer(cfg)
    {
        for (auto name : { "means", "scales", "quats", "opacities", "colors", "camera" })
            input(name) - (name / renderer);
        renderer - output("out0");
        renderer / "stats" - output("stats");
    }
};

}   // namespace model::experimental::splat

#endif   // EXPERIMENTAL_SPLAT_NET_H
