/*=============================================================================
  Written by   (contributor)
  Host side    SAM 3D Objects' preprocessing, from the masked photo (RGBA, the
               object's mask in alpha) and MoGe's pointmap to the geometry stage's
               input (02_ss_input) and the texture stage's (02_slat_input), as
               InferencePipelinePointMap.run does it before its first model:

               merge_image_and_mask   a separate mask, if given, replaces alpha
               compute_pointmap       MoGe's points (camera space, +x right, +y
                                      down) turned into PyTorch3D's convention:
                                      (x, y, z) @ diag(-1, -1, 1) as a 4x4 row-
                                      vector product, so a non-finite point (MoGe's
                                      inf outside its mask) becomes a NaN row; its
                                      intrinsics. A pointmap given from outside is
                                      nearest-resized to the image and its
                                      intrinsics inferred (see fromExternal).
               ss_preprocessor        ObjectCentricSSI on the full pointmap (shift:
                                      per-axis nanmedian of the object's points;
                                      scale: nanmedian over all pixels of the
                                      largest |p - shift| axis), then
                                      crop_around_mask_with_padding x 1.2 (crop
                                      outside the image reads 0, the pad to square
                                      0 / NaN), Resize(518): bilinear antialiased
                                      for images, nearest for masks and pointmaps;
                                      the full image the same way after a centered
                                      pad to square (0 for the pointmap too).
               slat_preprocessor      the same image and mask transforms; its four
                                      tensors equal the ss ones.

               Every step is exact data movement, a median pick or one float
               operation per element; the antialiased image resize repeats
               PyTorch's float kernel (vai/utils/torch-resample.h).
=============================================================================*/

#ifndef EXPERIMENTAL_SAM3D_OBJECTS_PREPROCESS_H
#define EXPERIMENTAL_SAM3D_OBJECTS_PREPROCESS_H

#include "processing.h"
#include "models/experimental/moge/processing.h"
#include "vai/utils/torch-resample.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <vector>


namespace model::experimental::sam3d_objects::preprocess {

inline constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();

// Deliberate faults (demo --perturb).
struct Faults
{
    bool bboxOffByOne = false;     // the crop box one pixel right / down
    bool cropPadNaN = false;       // the pointmap crop outside the image reads NaN (not 0)
    bool bilinearMask = false;     // the masks resized bilinear (antialiased) instead of nearest
    bool noAxisFlip = false;       // MoGe's points kept in its own convention
    bool objectScale = false;      // the scale from the object's points, not the scene's
};

// An RGBA image [H, W, 4] uint8.
struct Rgba
{
    uint32_t H = 0, W = 0;
    std::vector<uint8_t> data;
};

// merge_image_and_mask: mask [H, W] (uint8) replaces the alpha channel.
inline Rgba mergeImageAndMask(const Rgba& image, const std::vector<uint8_t>* mask = nullptr)
{
    Rgba out = image;
    if (mask)
    {
        if (mask->size() != size_t(image.H) * image.W)
            throw std::invalid_argument("mergeImageAndMask: the mask is not [H, W]");
        for (size_t i = 0; i < mask->size(); ++i)
            out.data[i * 4 + 3] = (*mask)[i];
    }
    return out;
}

// image_to_float: [4, H, W] planes, x / 255 in double, then float.
inline std::vector<float> toFloatPlanes(const Rgba& im)
{
    const size_t HW = size_t(im.H) * im.W;
    std::vector<float> out(4 * HW);
    for (size_t i = 0; i < HW; ++i)
        for (int c = 0; c < 4; ++c)
            out[c * HW + i] = float(double(im.data[i * 4 + c]) / 255.0);
    return out;
}

// PyTorch3D Transform3d.transform_points with a 4x4 row-vector matrix: [x y z 1] M, / w,
// every product formed (0 * inf is NaN, as there).
inline void transformPoints(std::vector<float>& xyzRows, const float M[4][4])
{
    for (size_t i = 0; i + 2 < xyzRows.size(); i += 3)
    {
        const float p[4] = { xyzRows[i], xyzRows[i + 1], xyzRows[i + 2], 1.0f };
        float o[4];
        for (int k = 0; k < 4; ++k)
            o[k] = p[0] * M[0][k] + p[1] * M[1][k] + p[2] * M[2][k] + p[3] * M[3][k];
        for (int k = 0; k < 3; ++k)
            xyzRows[i + k] = o[k] / o[3];
    }
}

// R3 camera -> PyTorch3D camera: look_at_view_transform(eye (0, 0, -1), at 0, up (0, -1, 0))'s
// rotation, diag(-1, -1, 1).
inline constexpr float kCameraToP3d[4][4] = { { -1, 0, 0, 0 }, { 0, -1, 0, 0 }, { 0, 0, 1, 0 }, { 0, 0, 0, 1 } };


// compute_pointmap's result.
struct PointmapDict
{
    uint32_t H = 0, W = 0;
    std::vector<float> pointmap;    // [3, H, W] PyTorch3D convention, NaN invalid
    std::vector<float> ptsColor;    // [3, H, W] the image in [0, 1]
    std::array<float, 9> intrinsics{};
};

// From MoGe's infer() points [H, W, 3] (its convention, inf outside its mask) and K.
inline PointmapDict fromMoge(const std::vector<float>& points, const float* intrinsics, const std::vector<float>& planes4,
                             uint32_t H, uint32_t W, const Faults& f = {})
{
    PointmapDict d;
    d.H = H, d.W = W;
    const size_t HW = size_t(H) * W;
    std::vector<float> rows = points;
    if (!f.noAxisFlip)
        transformPoints(rows, kCameraToP3d);
    d.pointmap.resize(3 * HW);
    for (size_t i = 0; i < HW; ++i)
        for (int c = 0; c < 3; ++c)
            d.pointmap[c * HW + i] = rows[i * 3 + c];
    d.ptsColor.assign(planes4.begin(), planes4.begin() + 3 * HW);
    std::copy(intrinsics, intrinsics + 9, d.intrinsics.begin());
    return d;
}


// compute_pointmap with a pointmap given from outside, [Hp, Wp, 3] in PyTorch3D's
// convention: nearest-resized to the image (the official check compares [3, H, W] with
// [H, W, 3], so it always resizes; at the image's size that is the identity), and the
// intrinsics inferred (infer_intrinsics_from_pointmap on the points brought back to
// MoGe's convention, every finite point in the mask, recover_focal_shift). The official
// code unpacks recover_focal_shift's (focal, shift) as (shift, focal), so its K is built
// from the fitted z shift; that is what run() returns, and what this returns.
inline PointmapDict fromExternal(const std::vector<float>& pointsHw3, uint32_t Hp, uint32_t Wp, const std::vector<float>& planes4,
                                 uint32_t H, uint32_t W)
{
    PointmapDict d;
    d.H = H, d.W = W;
    const size_t HW = size_t(H) * W;
    std::vector<float> chw(size_t(3) * Hp * Wp);
    for (size_t i = 0; i < size_t(Hp) * Wp; ++i)
        for (int c = 0; c < 3; ++c)
            chw[c * size_t(Hp) * Wp + i] = pointsHw3[i * 3 + c];
    d.pointmap = vai::resample::resizeNearest(chw, 3, Hp, Wp, H, W);
    d.ptsColor.assign(planes4.begin(), planes4.begin() + 3 * HW);

    std::vector<float> rows(3 * HW);   // back to MoGe's convention, [H, W, 3]
    for (size_t i = 0; i < HW; ++i)
        for (int c = 0; c < 3; ++c)
            rows[i * 3 + c] = d.pointmap[c * HW + i];
    transformPoints(rows, kCameraToP3d);   // diag(-1, -1, 1) is its own inverse
    std::vector<uint8_t> mask(HW);
    for (size_t i = 0; i < HW; ++i)
        mask[i] = std::isfinite(rows[3 * i]) && std::isfinite(rows[3 * i + 1]) && std::isfinite(rows[3 * i + 2]);
    const moge::FocalShift fs = moge::recoverFocalShift(rows, mask, H, W);
    const float focal = fs.shift;   // the official (shift, focal) unpacking, see above
    const double ar = double(W) / double(H);
    const float k = float(std::sqrt(1 + ar * ar));
    d.intrinsics = { focal / 2.0f * k / float(ar), 0, 0.5f, 0, focal / 2.0f * k, 0.5f, 0, 0, 1 };
    return d;
}

// torch.nanmedian of a set: the lower median of its non-NaN values; NaN when there are none.
inline float nanMedian(std::vector<float> v)
{
    v.erase(std::remove_if(v.begin(), v.end(), [](float x) { return std::isnan(x); }), v.end());
    if (v.empty())
        return kNaN;
    const size_t k = (v.size() - 1) / 2;
    std::nth_element(v.begin(), v.begin() + k, v.end());
    return v[k];
}

// ObjectCentricSSI(use_scene_scale=True, scale_factor 1) on a [3, H, W] pointmap with the
// object's mask at the same size (mask > 0.5). Returns scale (one value, three times) and
// shift per axis.
struct ScaleShift
{
    std::array<float, 3> scale{}, shift{};
};

inline ScaleShift objectCentricScaleShift(const std::vector<float>& pm, const std::vector<float>& mask, uint32_t H, uint32_t W,
                                          const Faults& f = {})
{
    const size_t HW = size_t(H) * W;
    std::vector<size_t> in;
    for (size_t i = 0; i < HW; ++i)
        if (mask[i] > 0.5f)
            in.push_back(i);
    bool anyFinite = false;
    for (size_t i : in)
        for (int c = 0; c < 3; ++c)
            anyFinite |= std::isfinite(pm[c * HW + i]);
    ScaleShift s;
    if (!anyFinite)
    {
        s.scale = { 1, 1, 1 };   // "no valid points": scale_factor, shift 0
        return s;
    }
    for (int c = 0; c < 3; ++c)
    {
        std::vector<float> v;
        v.reserve(in.size());
        for (size_t i : in)
            v.push_back(pm[c * HW + i]);
        s.shift[c] = nanMedian(std::move(v));
    }
    std::vector<float> maxDims;
    if (f.objectScale)
        for (size_t i : in)
        {
            float m = 0;
            bool nan = false;
            for (int c = 0; c < 3; ++c)
            {
                const float a = std::abs(pm[c * HW + i] - s.shift[c]);
                nan |= std::isnan(a);
                m = std::max(m, a);
            }
            maxDims.push_back(nan ? kNaN : m);
        }
    else
    {
        maxDims.resize(HW);
        for (size_t i = 0; i < HW; ++i)
        {
            float m = 0;
            bool nan = false;
            for (int c = 0; c < 3; ++c)
            {
                const float a = std::abs(pm[c * HW + i] - s.shift[c]);
                nan |= std::isnan(a);
                m = std::max(m, a);
            }
            maxDims[i] = nan ? kNaN : m;   // torch.max over the axes propagates NaN
        }
    }
    const float sc = nanMedian(std::move(maxDims));
    s.scale = { sc, sc, sc };
    return s;
}

// _apply_metric_to_ssi: Transform3d().scale(s).translate(t), inverted: [p 1] M^-1.
inline std::vector<float> applyMetricToSsi(const std::vector<float>& pm, const ScaleShift& s, uint32_t H, uint32_t W)
{
    float M[4][4] = {};
    for (int c = 0; c < 3; ++c)
    {
        M[c][c] = 1.0f / s.scale[c];
        M[3][c] = -s.shift[c] / s.scale[c];
    }
    M[3][3] = 1.0f;
    const size_t HW = size_t(H) * W;
    std::vector<float> rows(3 * HW);
    for (size_t i = 0; i < HW; ++i)
        for (int c = 0; c < 3; ++c)
            rows[i * 3 + c] = pm[c * HW + i];
    transformPoints(rows, M);
    std::vector<float> out(3 * HW);
    for (size_t i = 0; i < HW; ++i)
        for (int c = 0; c < 3; ++c)
            out[c * HW + i] = rows[i * 3 + c];
    return out;
}


// compute_mask_bbox(mask, box_size_factor): (x1, y1, x2, y2).
struct Box
{
    int64_t x1 = 0, y1 = 0, x2 = 0, y2 = 0;
};

inline Box maskBox(const std::vector<float>& mask, uint32_t H, uint32_t W, double factor, const Faults& f = {})
{
    int64_t minX = W, minY = H, maxX = -1, maxY = -1;
    for (uint32_t y = 0; y < H; ++y)
        for (uint32_t x = 0; x < W; ++x)
            if (mask[size_t(y) * W + x] != 0.0f)
                minX = std::min<int64_t>(minX, x), maxX = std::max<int64_t>(maxX, x), minY = std::min<int64_t>(minY, y),
                maxY = std::max<int64_t>(maxY, y);
    if (maxX < 0)
        return {};
    const double cx = double(minX + maxX) / 2, cy = double(minY + maxY) / 2;
    const int64_t bw = maxX - minX, bh = maxY - minY;
    if (bw < 2 || bh < 2)
        throw std::runtime_error("compute_mask_bbox: the bounding box must be at least 2 x 2");
    int64_t size = std::max<int64_t>({ bw, bh, 2 });
    size = int64_t(double(size) * factor);   // int(): toward zero
    const int64_t half = size / 2;
    Box b{ int64_t(cx - double(half)), int64_t(cy - double(half)), int64_t(cx + double(half)), int64_t(cy + double(half)) };
    if (f.bboxOffByOne)
        ++b.x1, ++b.x2, ++b.y1, ++b.y2;
    return b;
}

// torchvision crop(img, top, left, height, width): reads outside the image as `fill`.
inline std::vector<float> crop(const std::vector<float>& img, uint32_t C, uint32_t H, uint32_t W, const Box& b, float fill = 0.0f)
{
    const int64_t h = b.y2 - b.y1, w = b.x2 - b.x1;
    std::vector<float> out(size_t(C) * h * w, fill);
    for (uint32_t c = 0; c < C; ++c)
        for (int64_t y = 0; y < h; ++y)
        {
            const int64_t sy = b.y1 + y;
            if (sy < 0 || sy >= H)
                continue;
            for (int64_t x = 0; x < w; ++x)
            {
                const int64_t sx = b.x1 + x;
                if (sx >= 0 && sx < W)
                    out[(size_t(c) * h + y) * w + x] = img[(size_t(c) * H + sy) * W + sx];
            }
        }
    return out;
}

// Centered pad to a square (crop_around_mask's step 1 and pad_to_square_centered alike:
// the smaller half before, the rest after).
inline std::vector<float> padSquare(const std::vector<float>& img, uint32_t C, uint32_t H, uint32_t W, float value, uint32_t& S)
{
    S = std::max(H, W);
    if (H == W)
        return img;
    const uint32_t top = (S - H) / 2, left = (S - W) / 2;
    std::vector<float> out(size_t(C) * S * S, value);
    for (uint32_t c = 0; c < C; ++c)
        for (uint32_t y = 0; y < H; ++y)
            std::copy(img.begin() + (size_t(c) * H + y) * W, img.begin() + (size_t(c) * H + y + 1) * W,
                      out.begin() + (size_t(c) * S + top + y) * S + left);
    return out;
}


// Everything preprocess_image returns for the ss and the slat preprocessors.
struct Inputs
{
    std::vector<float> image, rgbImage;               // [3, 518, 518]
    std::vector<float> mask, rgbImageMask;            // [1, 518, 518]
    std::vector<float> pointmap, rgbPointmap;         // [3, 518, 518] normalized, NaN invalid
    std::vector<float> rgbPointmapUnnorm;             // [3, 518, 518]
    ScaleShift norm;                                  // pointmap_scale / _shift (= rgb_pointmap_*)
    Box box;                                          // the crop
};

inline Inputs preprocessImage(const std::vector<float>& planes4, uint32_t H, uint32_t W, const std::vector<float>& pointmap,
                              const Faults& f = {}, uint32_t size = 518, double boxFactor = 1.2)
{
    using namespace vai::resample;
    const size_t HW = size_t(H) * W;
    const std::vector<float> rgb(planes4.begin(), planes4.begin() + 3 * HW), alpha(planes4.begin() + 3 * HW, planes4.end());
    if (pointmap.size() != 3 * HW)
        throw std::invalid_argument("preprocessImage: the pointmap is not [3, H, W] at the image size");
    Inputs r;
    auto resizeImage = [&](const std::vector<float>& im, uint32_t C, uint32_t S) {
        return resizeAntialias(im, C, S, S, size, size, Filter::Bilinear);
    };
    auto resizeMask = [&](const std::vector<float>& m, uint32_t S) {
        return f.bilinearMask ? resizeAntialias(m, 1, S, S, size, size, Filter::Bilinear) : resizeNearest(m, 1, S, S, size, size);
    };

    // pointmap normalization on the full map
    r.norm = objectCentricScaleShift(pointmap, alpha, H, W, f);
    const std::vector<float> pmNorm = applyMetricToSsi(pointmap, r.norm, H, W);

    // the object crop: rgba and pointmap, then a centered pad to a square
    r.box = maskBox(alpha, H, W, boxFactor, f);
    const uint32_t ch = uint32_t(r.box.y2 - r.box.y1), cw = uint32_t(r.box.x2 - r.box.x1);
    uint32_t S = 0;
    const std::vector<float> rgbCrop = padSquare(crop(rgb, 3, H, W, r.box), 3, ch, cw, 0.0f, S);
    const std::vector<float> maskCrop = padSquare(crop(alpha, 1, H, W, r.box), 1, ch, cw, 0.0f, S);
    const std::vector<float> pmCrop = padSquare(crop(pmNorm, 3, H, W, r.box, f.cropPadNaN ? kNaN : 0.0f), 3, ch, cw, kNaN, S);
    r.image = resizeImage(rgbCrop, 3, S);
    r.mask = resizeMask(maskCrop, S);
    r.pointmap = resizeNearest(pmCrop, 3, S, S, size, size);

    // the full image: pad_to_square_centered (0 everywhere), then the same resizes
    uint32_t F = 0;
    r.rgbImage = resizeImage(padSquare(rgb, 3, H, W, 0.0f, F), 3, F);
    r.rgbImageMask = resizeMask(padSquare(alpha, 1, H, W, 0.0f, F), F);
    r.rgbPointmap = resizeNearest(padSquare(pmNorm, 3, H, W, 0.0f, F), 3, F, F, size, size);
    r.rgbPointmapUnnorm = resizeNearest(padSquare(pointmap, 3, H, W, 0.0f, F), 3, F, F, size, size);
    return r;
}

// The geometry stage's input.
inline SsInput toSsInput(const Inputs& in)
{
    SsInput s;
    s.image = in.image, s.rgbImage = in.rgbImage, s.mask = in.mask, s.rgbImageMask = in.rgbImageMask;
    s.pointmap = in.pointmap, s.rgbPointmap = in.rgbPointmap;
    s.pointmapScale = in.norm.scale, s.pointmapShift = in.norm.shift;
    return s;
}

}   // namespace model::experimental::sam3d_objects::preprocess

#endif   // EXPERIMENTAL_SAM3D_OBJECTS_PREPROCESS_H
