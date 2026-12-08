#ifndef VAI_UTILS_SPARSE_GRID_H
#define VAI_UTILS_SPARSE_GRID_H

// Host-side index maps for sparse voxel tensors (TRELLIS-style SparseTensor
// with one batch item): a voxel set is N integer coordinates (c0, c1, c2), and
// its features are the rows of an [N, C] tensor in the same order. The maps
// built here feed RowGather, ScatterReduce and SparseConv3d as uint32 tensors
// (Tensor.from_u32 / a model's own F32 tensor holding uint32 bits).

#include <algorithm>
#include <array>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace vai::sparse {

using Coord = std::array<int32_t, 3>;

inline constexpr uint32_t kNoRow = 0xFFFFFFFFu;   // a missing neighbour / padding slot


// ScatterReduce's segment table from a scatter index (row n goes to segment
// index[n] < numSegments): numSegments + 1 offsets, then the rows sorted by
// segment, ascending within one (a stable counting sort):
//   [off[0] .. off[S], rows[0] .. rows[N - 1]], segment s owns rows[off[s] .. off[s + 1]).
inline std::vector<uint32_t> segmentsFromIndex(const std::vector<uint32_t>& index, uint32_t numSegments)
{
    const size_t n = index.size();
    std::vector<uint32_t> table(numSegments + 1 + n, 0u);
    for (uint32_t s : index)
    {
        if (s >= numSegments)
            throw std::out_of_range("segmentsFromIndex: index past numSegments");
        ++table[s + 1];
    }
    for (uint32_t s = 0; s < numSegments; ++s)
        table[s + 1] += table[s];
    std::vector<uint32_t> cursor(table.begin(), table.begin() + numSegments);
    for (uint32_t row = 0; row < n; ++row)
        table[numSegments + 1 + cursor[index[row]]++] = row;
    return table;
}


// TRELLIS SparseDownsample's coarse voxel set: each voxel's coordinates floor-
// divided by `factor`, the distinct results sorted (c0, c1, c2) ascending, as
// torch.unique on TRELLIS's mixed-radix code gives them. parent[n] is voxel n's
// coarse voxel: ScatterReduce (mean, includeSelf) pools onto it and RowGather by
// it is SparseUpsample.
struct Downsample
{
    std::vector<Coord> coords;      // [S] coarse voxels
    std::vector<uint32_t> parent;   // [N] the coarse voxel of each fine one
};

inline int32_t floorDiv(int32_t a, int32_t b)
{
    return a / b - ((a % b != 0) && ((a < 0) != (b < 0)) ? 1 : 0);
}

inline Downsample downsample(const std::vector<Coord>& coords, int32_t factor)
{
    if (factor < 1)
        throw std::invalid_argument("downsample: factor must be >= 1");
    const size_t n = coords.size();
    std::vector<Coord> scaled(n);
    for (size_t i = 0; i < n; ++i)
        for (int a = 0; a < 3; ++a)
            scaled[i][a] = floorDiv(coords[i][a], factor);

    std::vector<uint32_t> order(n);
    std::iota(order.begin(), order.end(), 0u);
    std::stable_sort(order.begin(), order.end(), [&](uint32_t l, uint32_t r) { return scaled[l] < scaled[r]; });

    Downsample out;
    out.parent.resize(n);
    for (size_t i = 0; i < n; ++i)
    {
        const Coord& c = scaled[order[i]];
        if (out.coords.empty() || out.coords.back() != c)
            out.coords.push_back(c);
        out.parent[order[i]] = uint32_t(out.coords.size() - 1);
    }
    return out;
}


// SparseConv3d's neighbour table: [N, kernel^3] row indices, kNoRow where the
// voxel is absent. Tap t = (i * kernel + j) * kernel + l reads the voxel at
// coords[n] + (i, j, l) - kernel / 2 on (c0, c1, c2): the [kD, kH, kW] order of
// an spconv SubMConv3d weight [Cout, kD, kH, kW, Cin] (and of a torch Conv3d
// weight [Cout, Cin, kD, kH, kW] over a (D, H, W) grid), so tap t uses
// weight[:, t, :]. Submanifold: the output voxels are the input voxels.
inline std::vector<uint32_t> neighbours(const std::vector<Coord>& coords, int32_t kernel)
{
    if (kernel < 1 || kernel % 2 == 0)
        throw std::invalid_argument("neighbours: kernel must be odd and >= 1");
    const size_t n = coords.size();
    const int32_t half = kernel / 2;
    const uint32_t taps = uint32_t(kernel * kernel * kernel);
    std::vector<uint32_t> table(n * taps, kNoRow);
    if (n == 0)
        return table;

    // A sorted copy of the coordinates answers each lookup by binary search:
    // no hashing to get wrong, and N log N for TRELLIS's tens of thousands.
    std::vector<uint32_t> order(n);
    std::iota(order.begin(), order.end(), 0u);
    std::sort(order.begin(), order.end(), [&](uint32_t l, uint32_t r) { return coords[l] < coords[r]; });
    for (size_t i = 1; i < n; ++i)
        if (coords[order[i]] == coords[order[i - 1]])
            throw std::invalid_argument("neighbours: duplicate voxel coordinates");

    auto find = [&](const Coord& c) -> uint32_t {
        auto it = std::lower_bound(order.begin(), order.end(), c, [&](uint32_t row, const Coord& key) {
            return coords[row] < key;
        });
        return (it != order.end() && coords[*it] == c) ? *it : kNoRow;
    };

    for (size_t row = 0; row < n; ++row)
    {
        uint32_t t = 0;
        for (int32_t i = -half; i <= half; ++i)
            for (int32_t j = -half; j <= half; ++j)
                for (int32_t l = -half; l <= half; ++l, ++t)
                {
                    const Coord c = { coords[row][0] + i, coords[row][1] + j, coords[row][2] + l };
                    table[row * taps + t] = find(c);
                }
    }
    return table;
}

// The neighbour table of a full D x H x W grid in raster order (row
// (d * H + h) * W + w), zero padding at the border: SparseConv3d over it is a
// dense Conv3d (padding kernel / 2) on a channel-last [D, H, W, C] tensor.
inline std::vector<uint32_t> denseNeighbours(uint32_t D, uint32_t H, uint32_t W, int32_t kernel)
{
    if (kernel < 1 || kernel % 2 == 0)
        throw std::invalid_argument("denseNeighbours: kernel must be odd and >= 1");
    const int32_t half = kernel / 2;
    const uint32_t taps = uint32_t(kernel * kernel * kernel);
    std::vector<uint32_t> table(size_t(D) * H * W * taps, kNoRow);
    size_t at = 0;
    for (int32_t d = 0; d < int32_t(D); ++d)
        for (int32_t h = 0; h < int32_t(H); ++h)
            for (int32_t w = 0; w < int32_t(W); ++w)
                for (int32_t i = d - half; i <= d + half; ++i)
                    for (int32_t j = h - half; j <= h + half; ++j)
                        for (int32_t l = w - half; l <= w + half; ++l, ++at)
                        {
                            const bool inside =
                                i >= 0 && j >= 0 && l >= 0 && i < int32_t(D) && j < int32_t(H) && l < int32_t(W);
                            if (inside)
                                table[at] = uint32_t((i * int32_t(H) + j) * int32_t(W) + l);
                        }
    return table;
}


// RowGather's index for TRELLIS pixel_shuffle_3d on a channel-last grid. A conv
// over the D x H x W grid writes C * f^3 channels; with its output channels
// reordered sub-position major (new channel s * C + c holds old channel
// c * f^3 + s, s = (a * f + b) * f + e), its output read as [D*H*W * f^3, C]
// rows has voxel n's sub-position s at row n * f^3 + s, and gathering those rows
// by this index gives the [fD, fH, fW, C] grid in raster order.
inline std::vector<uint32_t> pixelShuffle3dIndex(uint32_t D, uint32_t H, uint32_t W, uint32_t f)
{
    const uint32_t f3 = f * f * f;
    std::vector<uint32_t> index(size_t(D) * H * W * f3);
    size_t at = 0;
    for (uint32_t z = 0; z < D * f; ++z)
        for (uint32_t y = 0; y < H * f; ++y)
            for (uint32_t x = 0; x < W * f; ++x, ++at)
            {
                const uint32_t n = ((z / f) * H + y / f) * W + x / f;
                const uint32_t s = ((z % f) * f + y % f) * f + x % f;
                index[at] = n * f3 + s;
            }
    return index;
}


// VarlenAttention's table for TRELLIS's swin windows
// (sparse_windowed_scaled_dot_product_self_attention): voxel n sits in window
// floor((coords[n] + shift) / windowSize), per axis; the non-empty windows, in
// ascending (c0, c1, c2) window order, are the sets of a segment table
// [S + 1 offsets, then the rows sorted by window, ascending within one].
inline std::vector<uint32_t> windows(const std::vector<Coord>& coords, int32_t windowSize, const Coord& shift)
{
    if (windowSize < 1)
        throw std::invalid_argument("windows: windowSize must be >= 1");
    const size_t n = coords.size();
    std::vector<Coord> window(n);
    for (size_t i = 0; i < n; ++i)
        for (int a = 0; a < 3; ++a)
            window[i][a] = floorDiv(coords[i][a] + shift[a], windowSize);

    std::vector<uint32_t> order(n);
    std::iota(order.begin(), order.end(), 0u);
    std::stable_sort(order.begin(), order.end(), [&](uint32_t l, uint32_t r) { return window[l] < window[r]; });
    std::vector<uint32_t> index(n);
    uint32_t sets = 0;
    for (size_t i = 0; i < n; ++i)
    {
        if (i == 0 || window[order[i]] != window[order[i - 1]])
            ++sets;
        index[order[i]] = sets - 1;
    }
    return segmentsFromIndex(index, sets);
}

}   // namespace vai::sparse

#endif   // VAI_UTILS_SPARSE_GRID_H
