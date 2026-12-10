/*=============================================================================
  Written by   (contributor)
  Model        3D Gaussian splat renderer: the demo's host side
=============================================================================*/

#ifndef EXPERIMENTAL_SPLAT_PROCESSING_H
#define EXPERIMENTAL_SPLAT_PROCESSING_H

// Host side of the splat demo: the Gaussians as the renderer takes them, the
// standard 3DGS PLY reader, a synthetic cloud for timing, and orbit cameras.

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace model::experimental::splat {

// Raw parameters, row-major, as group::Renderer's inputs.
struct Gaussians
{
    uint32_t count = 0;
    std::vector<float> means;       // [N, 3]
    std::vector<float> scales;      // [N, 3] log
    std::vector<float> quats;       // [N, 4] (w, x, y, z)
    std::vector<float> opacities;   // [N] logit
    std::vector<float> colors;      // [N, 3] SH degree 0 (f_dc) unless shColors is false
    bool shColors = true;
};


/////////////////////////////////////////////////////////////////////////////////////////
// readPly - a binary little-endian 3DGS PLY (INRIA / gsplat / TRELLIS save_ply layout)
// Vertex properties read: x y z, scale_0..2, rot_0..3 (w first), opacity, and
// f_dc_0..2 or, without them, red green blue (uchar, read as linear RGB / 255).
// Other properties (normals, f_rest_*) are skipped: SH degree 0 only.
/////////////////////////////////////////////////////////////////////////////////////////
inline Gaussians readPly(const std::string& path)
{
    std::ifstream file(path, std::ios::binary);
    if (!file)
        throw std::runtime_error("cannot open " + path);

    struct Property
    {
        std::string name;
        uint32_t offset;
        uint32_t size;
        char kind;   // 'f' float, 'd' double, 'u' unsigned int, 'i' int
    };
    auto typeInfo = [](const std::string& t) -> std::pair<uint32_t, char> {
        if (t == "float" || t == "float32")
            return { 4, 'f' };
        if (t == "double" || t == "float64")
            return { 8, 'd' };
        if (t == "uchar" || t == "uint8")
            return { 1, 'u' };
        if (t == "char" || t == "int8")
            return { 1, 'i' };
        if (t == "ushort" || t == "uint16")
            return { 2, 'u' };
        if (t == "short" || t == "int16")
            return { 2, 'i' };
        if (t == "uint" || t == "uint32")
            return { 4, 'u' };
        if (t == "int" || t == "int32")
            return { 4, 'i' };
        throw std::runtime_error("unsupported PLY property type " + t);
    };

    std::string line;
    std::getline(file, line);
    if (line.rfind("ply", 0) != 0)
        throw std::runtime_error(path + " is not a PLY file");

    std::vector<Property> props;
    uint32_t stride = 0, vertices = 0;
    bool inVertex = false, seenVertex = false;
    while (std::getline(file, line))
    {
        if (!line.empty() && line.back() == '\r')
            line.pop_back();
        std::istringstream words(line);
        std::string word;
        words >> word;
        if (word == "format")
        {
            std::string format;
            words >> format;
            if (format != "binary_little_endian")
                throw std::runtime_error("only binary_little_endian PLY is read, not " + format);
        }
        else if (word == "element")
        {
            std::string name;
            uint64_t n;
            words >> name >> n;
            if (seenVertex && !inVertex)
                continue;
            inVertex = name == "vertex";
            if (!inVertex && !seenVertex)
                throw std::runtime_error("the vertex element must come first");
            if (inVertex)
            {
                seenVertex = true;
                vertices = uint32_t(n);
            }
        }
        else if (word == "property" && inVertex)
        {
            std::string type, name;
            words >> type >> name;
            if (type == "list")
                throw std::runtime_error("list properties in the vertex element are not supported");
            auto [size, kind] = typeInfo(type);
            props.push_back({ name, stride, size, kind });
            stride += size;
        }
        else if (word == "end_header")
            break;
    }
    if (!seenVertex || vertices == 0)
        throw std::runtime_error(path + " has no vertices");

    auto find = [&](const std::string& name) -> const Property* {
        for (const auto& p : props)
            if (p.name == name)
                return &p;
        return nullptr;
    };
    auto need = [&](const std::string& name) {
        const Property* p = find(name);
        if (!p)
            throw std::runtime_error(path + " has no vertex property " + name);
        return p;
    };
    auto read = [](const uint8_t* row, const Property* p) -> float {
        const uint8_t* at = row + p->offset;
        switch (p->kind)
        {
        case 'f':
        {
            float v;
            std::memcpy(&v, at, 4);
            return v;
        }
        case 'd':
        {
            double v;
            std::memcpy(&v, at, 8);
            return float(v);
        }
        case 'u':
        {
            uint32_t v = 0;
            std::memcpy(&v, at, p->size);
            return float(v);
        }
        default:
        {
            int32_t v = 0;
            std::memcpy(&v, at, p->size);
            const uint32_t bits = 8 * p->size;
            if (bits < 32 && (v & (1 << (bits - 1))))
                v -= 1 << bits;
            return float(v);
        }
        }
    };

    const Property* xyz[3] = { need("x"), need("y"), need("z") };
    const Property* scale[3] = { need("scale_0"), need("scale_1"), need("scale_2") };
    const Property* rot[4] = { need("rot_0"), need("rot_1"), need("rot_2"), need("rot_3") };
    const Property* opacity = need("opacity");
    const Property* color[3] = { find("f_dc_0"), find("f_dc_1"), find("f_dc_2") };
    Gaussians g;
    g.shColors = color[0] && color[1] && color[2];
    float colorScale = 1.0f;
    if (!g.shColors)
    {
        color[0] = need("red"), color[1] = need("green"), color[2] = need("blue");
        colorScale = 1.0f / 255.0f;
    }

    std::vector<uint8_t> data(size_t(vertices) * stride);
    file.read(reinterpret_cast<char*>(data.data()), std::streamsize(data.size()));
    if (!file)
        throw std::runtime_error(path + " ends before its vertices do");

    g.count = vertices;
    g.means.resize(size_t(vertices) * 3);
    g.scales.resize(size_t(vertices) * 3);
    g.quats.resize(size_t(vertices) * 4);
    g.opacities.resize(vertices);
    g.colors.resize(size_t(vertices) * 3);
    for (uint32_t i = 0; i < vertices; ++i)
    {
        const uint8_t* row = data.data() + size_t(i) * stride;
        for (int k = 0; k < 3; ++k)
        {
            g.means[3 * size_t(i) + k] = read(row, xyz[k]);
            g.scales[3 * size_t(i) + k] = read(row, scale[k]);
            g.colors[3 * size_t(i) + k] = read(row, color[k]) * colorScale;
        }
        for (int k = 0; k < 4; ++k)
            g.quats[4 * size_t(i) + k] = read(row, rot[k]);
        g.opacities[i] = read(row, opacity);
    }
    return g;
}


/////////////////////////////////////////////////////////////////////////////////////////
// syntheticObject - n Gaussians on a lumpy shell of radius about 0.5 at the
// origin, sized like SAM 3D Objects' (32 per voxel of a 64^3 grid): what the
// timing runs draw when there is no PLY.
/////////////////////////////////////////////////////////////////////////////////////////
inline Gaussians syntheticObject(uint32_t n, uint32_t seed = 0)
{
    std::mt19937 rng(seed);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::uniform_real_distribution<float> uniform(0.0f, 1.0f);
    Gaussians g;
    g.count = n;
    g.means.resize(size_t(n) * 3);
    g.scales.resize(size_t(n) * 3);
    g.quats.resize(size_t(n) * 4);
    g.opacities.resize(n);
    g.colors.resize(size_t(n) * 3);
    for (uint32_t i = 0; i < n; ++i)
    {
        float d[3] = { normal(rng), normal(rng), normal(rng) };
        const float len = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]) + 1e-12f;
        const float r =
            0.5f * (1.0f + 0.15f * std::sin(5.0f * d[0] / len) * std::cos(3.0f * d[2] / len)) + 0.01f * normal(rng);
        for (int k = 0; k < 3; ++k)
        {
            g.means[3 * size_t(i) + k] = r * d[k] / len;
            g.scales[3 * size_t(i) + k] = std::log(0.004f) + 0.4f * normal(rng);
            g.colors[3 * size_t(i) + k] = 1.2f * (d[k] / len) + 0.3f * normal(rng);
        }
        for (int k = 0; k < 4; ++k)
            g.quats[4 * size_t(i) + k] = normal(rng);
        g.opacities[i] = 1.0f + 1.5f * normal(rng);
    }
    return g;
}


/////////////////////////////////////////////////////////////////////////////////////////
// Camera - the renderer's camera input [20]: world-to-camera row-major 4x4
// (OpenCV axes), then fx, fy, cx, cy.
/////////////////////////////////////////////////////////////////////////////////////////
using Camera = std::array<float, 20>;

// A camera at `eye` looking at `target`, `up` the world's up direction, with a
// vertical field of view of fovYDeg degrees over a width x height image.
inline Camera lookAt(
    const std::array<float, 3>& eye, const std::array<float, 3>& target, const std::array<float, 3>& up, float fovYDeg,
    uint32_t width, uint32_t height)
{
    auto sub = [](auto a, auto b) { return std::array<float, 3>{ a[0] - b[0], a[1] - b[1], a[2] - b[2] }; };
    auto cross = [](auto a, auto b) {
        return std::array<float, 3>{ a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0] };
    };
    auto normalize = [](std::array<float, 3> a) {
        const float l = std::sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
        return std::array<float, 3>{ a[0] / l, a[1] / l, a[2] / l };
    };
    auto dot = [](auto a, auto b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; };

    const auto forward = normalize(sub(target, eye));   // camera +z
    const auto right = normalize(cross(forward, up));   // camera +x
    const auto down = cross(forward, right);            // camera +y
    Camera c{};
    const std::array<float, 3> rows[3] = { right, down, forward };
    for (int r = 0; r < 3; ++r)
    {
        c[4 * r + 0] = rows[r][0];
        c[4 * r + 1] = rows[r][1];
        c[4 * r + 2] = rows[r][2];
        c[4 * r + 3] = -dot(rows[r], eye);
    }
    c[15] = 1.0f;
    const float f = 0.5f * float(height) / std::tan(0.5f * fovYDeg * 3.14159265358979f / 180.0f);
    c[16] = f;
    c[17] = f;
    c[18] = 0.5f * float(width);
    c[19] = 0.5f * float(height);
    return c;
}

// View k of `views` on a circle around `center` at `distance`, `elevationDeg`
// above the horizon; upAxis 1 (y) or 2 (z) is the world's up.
inline Camera orbit(
    uint32_t k, uint32_t views, const std::array<float, 3>& center, float distance, float elevationDeg, uint32_t upAxis,
    float fovYDeg, uint32_t width, uint32_t height)
{
    const float pi = 3.14159265358979f;
    const float azimuth = 2.0f * pi * float(k) / float(views);
    const float elevation = elevationDeg * pi / 180.0f;
    const float h = distance * std::cos(elevation), v = distance * std::sin(elevation);
    std::array<float, 3> eye = center, up = { 0.0f, 0.0f, 0.0f };
    up[upAxis] = 1.0f;
    const uint32_t a = upAxis == 2 ? 0 : 2, b = upAxis == 2 ? 1 : 0;   // the horizontal plane's axes
    eye[a] += h * std::cos(azimuth);
    eye[b] += h * std::sin(azimuth);
    eye[upAxis] += v;
    return lookAt(eye, center, up, fovYDeg, width, height);
}

}   // namespace model::experimental::splat

#endif   // EXPERIMENTAL_SPLAT_PROCESSING_H
