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

}   // namespace vai::sparse

#endif   // VAI_UTILS_SPARSE_GRID_H
