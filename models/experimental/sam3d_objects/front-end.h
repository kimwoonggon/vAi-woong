/*=============================================================================
  Written by   (contributor)
  Host side    SAM 3D Objects' front end as files: the masked photo in (a PNG /
               JPEG with the mask in alpha or in a separate file, or a case's
               00_input), compute_pointmap's and the preprocessors' results out
               as safetensors with the official pipeline's keys and shapes
               (01_pointmap, 02_ss_input, 02_slat_input), and the whole front
               end (MoGe on the GPU, then preprocess.h) in one call.
=============================================================================*/

#ifndef EXPERIMENTAL_SAM3D_OBJECTS_FRONT_END_H
#define EXPERIMENTAL_SAM3D_OBJECTS_FRONT_END_H

#include "preprocess.h"
#include "models/experimental/moge/moge.h"
#include "vai/utils/stb_image.h"   // the implementation is compiled into vAi (image-processor.cpp)
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>


namespace model::experimental::sam3d_objects::front_end {

namespace pp = preprocess;

// A case's 00_input.safetensors: "rgba" [H, W, 4] uint8.
inline pp::Rgba loadRgbaSafetensors(const std::string& file)
{
    vai::SafetensorsParser p(file.c_str());
    const vai::SafetensorRef ref = p["rgba"];
    if (ref.getDataType() != "U8" || ref.getShape().size() != 3 || ref.getShape()[2] != 4)
        throw std::runtime_error(file + ": rgba is not [H, W, 4] uint8");
    pp::Rgba im;
    im.H = ref.getShape()[0], im.W = ref.getShape()[1];
    im.data.resize(size_t(im.H) * im.W * 4);
    ref.readInto(im.data.data(), 0, im.data.size());
    return im;
}

// An 8-bit image file as the app's job reads it (PIL's convert("RGBA"): an RGB image gets
// alpha 255), then merge_image_and_mask with an optional mask file whose values replace the
// alpha as they are (one channel; with an alpha channel, that channel).
inline pp::Rgba loadRgbaImage(const std::string& imageFile, const std::string& maskFile = {})
{
    int w = 0, h = 0, n = 0;
    std::unique_ptr<uint8_t, void (*)(void*)> px(stbi_load(imageFile.c_str(), &w, &h, &n, 4), stbi_image_free);
    if (!px)
        throw std::runtime_error("cannot read " + imageFile + ": " + (stbi_failure_reason() ? stbi_failure_reason() : "?"));
    if (n == 1 || n == 2)
        throw std::runtime_error(imageFile + ": a grey image (the photo must be RGB or RGBA)");
    pp::Rgba im;
    im.H = uint32_t(h), im.W = uint32_t(w);
    im.data.assign(px.get(), px.get() + size_t(w) * h * 4);
    if (maskFile.empty())
        return im;

    int mw = 0, mh = 0, mn = 0;
    if (!stbi_info(maskFile.c_str(), &mw, &mh, &mn))
        throw std::runtime_error("cannot read " + maskFile);
    if (mw != w || mh != h)
        throw std::runtime_error(maskFile + ": the mask is not the image's size");
    if (mn == 3)
        throw std::runtime_error(maskFile + ": an RGB mask (give one channel, or alpha)");
    std::unique_ptr<uint8_t, void (*)(void*)> m(stbi_load(maskFile.c_str(), &mw, &mh, &mn, 0), stbi_image_free);
    if (!m)
        throw std::runtime_error("cannot read " + maskFile);
    std::vector<uint8_t> alpha(size_t(w) * h);
    for (size_t i = 0; i < alpha.size(); ++i)
        alpha[i] = m.get()[i * size_t(mn) + size_t(mn - 1)];
    return pp::mergeImageAndMask(im, &alpha);
}


// A minimal safetensors writer: F32 tensors, in the order given.
struct StEntry
{
    std::string key;
    std::vector<uint32_t> shape;
    const std::vector<float>* data;
};

inline void writeSafetensors(const std::string& file, const std::vector<StEntry>& entries)
{
    std::string header = "{\"__metadata__\":{\"source\":\"vAi SAM 3D Objects front end\"}";
    size_t offset = 0;
    for (const StEntry& e : entries)
    {
        size_t n = 1;
        for (uint32_t d : e.shape)
            n *= d;
        if (n != e.data->size())
            throw std::runtime_error("writeSafetensors: " + e.key + " has the wrong size");
        header += ",\"" + e.key + "\":{\"dtype\":\"F32\",\"shape\":[";
        for (size_t i = 0; i < e.shape.size(); ++i)
            header += (i ? "," : "") + std::to_string(e.shape[i]);
        header += "],\"data_offsets\":[" + std::to_string(offset) + "," + std::to_string(offset + n * 4) + "]}";
        offset += n * 4;
    }
    header += "}";
    while (header.size() % 8)
        header += ' ';
    const std::string tmp = file + ".part";   // a reader never sees half a file
    {
        std::ofstream f(tmp, std::ios::binary);
        const uint64_t len = header.size();
        f.write(reinterpret_cast<const char*>(&len), 8);
        f.write(header.data(), std::streamsize(header.size()));
        for (const StEntry& e : entries)
            f.write(reinterpret_cast<const char*>(e.data->data()), std::streamsize(e.data->size() * 4));
        if (!f)
            throw std::runtime_error("cannot write " + tmp);
    }
    std::filesystem::rename(tmp, file);
}

// 01_pointmap, 02_ss_input and 02_slat_input under dir (the keys and shapes of the official
// pipeline's dumps; 02_ss_input is what sam3d-objects-run --input reads).
inline void writeFrontEnd(const std::string& dir, const pp::PointmapDict& d, const pp::Inputs& in, uint32_t size = 518)
{
    std::filesystem::create_directories(dir);
    const uint32_t H = d.H, W = d.W, S = size;
    const std::vector<float> K(d.intrinsics.begin(), d.intrinsics.end());
    writeSafetensors(dir + "/01_pointmap.safetensors",
                     { { "pointmap", { 3, H, W }, &d.pointmap }, { "intrinsics", { 3, 3 }, &K }, { "pts_color", { 3, H, W }, &d.ptsColor } });
    const std::vector<float> sc(in.norm.scale.begin(), in.norm.scale.end()), sh(in.norm.shift.begin(), in.norm.shift.end());
    writeSafetensors(dir + "/02_ss_input.safetensors",
                     { { "mask", { 1, 1, S, S }, &in.mask }, { "image", { 1, 3, S, S }, &in.image },
                       { "rgb_image", { 1, 3, S, S }, &in.rgbImage }, { "rgb_image_mask", { 1, 1, S, S }, &in.rgbImageMask },
                       { "pointmap", { 1, 3, S, S }, &in.pointmap }, { "rgb_pointmap", { 1, 3, S, S }, &in.rgbPointmap },
                       { "pointmap_scale", { 1, 3 }, &sc }, { "pointmap_shift", { 1, 3 }, &sh },
                       { "rgb_pointmap_scale", { 1, 3 }, &sc }, { "rgb_pointmap_shift", { 1, 3 }, &sh },
                       { "rgb_pointmap_unnorm", { 1, 3, S, S }, &in.rgbPointmapUnnorm } });
    writeSafetensors(dir + "/02_slat_input.safetensors",
                     { { "mask", { 1, 1, S, S }, &in.mask }, { "image", { 1, 3, S, S }, &in.image },
                       { "rgb_image", { 1, 3, S, S }, &in.rgbImage }, { "rgb_image_mask", { 1, 1, S, S }, &in.rgbImageMask } });
}


// The front end: MoGe (loaded once), compute_pointmap, the ss / slat preprocessing.
struct Result
{
    pp::PointmapDict pointmap;
    pp::Inputs inputs;
    double msMoge = 0, msPointmap = 0, msPreprocess = 0;
};

class FrontEnd
{
    std::unique_ptr<vai::Checkpoint> ckpt_;   // Moge reads it when it (re)builds a net for a new size

public:
    moge::Moge moge;

    explicit FrontEnd(vai::Dtype dtype) : moge(moge::ModelConfig::vitl(), dtype, dtype) {}

    void load(const std::string& mogeCkpt)
    {
        ckpt_ = std::make_unique<vai::Checkpoint>(mogeCkpt);
        moge.load(*ckpt_);
    }

    Result run(const pp::Rgba& image, const pp::Faults& faults = {})
    {
        const uint32_t H = image.H, W = image.W;
        const size_t HW = size_t(H) * W;
        const std::vector<float> planes = pp::toFloatPlanes(image);
        Result r;
        auto t0 = std::chrono::steady_clock::now();
        const moge::Pointmap p = moge.infer(std::vector<float>(planes.begin(), planes.begin() + 3 * HW), H, W);
        r.msMoge = moge::msSince(t0);
        t0 = std::chrono::steady_clock::now();
        r.pointmap = pp::fromMoge(p.points, p.intrinsics, planes, H, W, faults);
        r.msPointmap = moge::msSince(t0);
        t0 = std::chrono::steady_clock::now();
        r.inputs = pp::preprocessImage(planes, H, W, r.pointmap.pointmap, faults);
        r.msPreprocess = moge::msSince(t0);
        return r;
    }
};

}   // namespace model::experimental::sam3d_objects::front_end

#endif   // EXPERIMENTAL_SAM3D_OBJECTS_FRONT_END_H
