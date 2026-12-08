#include "python/bindings/convert.h"
#include "python/bindings/module.h"
#include "vai/utils/sparse-grid.h"
#include <nanobind/stl/pair.h>
#include <cstdint>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace pyvai {

namespace {

// Any sequence or array, as a C-contiguous numpy array of T (a copy only when
// it is not one already).
template <typename T>
nb::ndarray<const T, nb::c_contig, nb::device::cpu> asArray(nb::handle values)
{
    static_assert(std::is_same_v<T, int32_t> || std::is_same_v<T, uint32_t>);
    nb::module_ np = nb::module_::import_("numpy");
    nb::object dtype = np.attr(std::is_same_v<T, int32_t> ? "int32" : "uint32");
    nb::object packed = np.attr("ascontiguousarray")(values, nb::arg("dtype") = dtype);
    return nb::cast<nb::ndarray<const T, nb::c_contig, nb::device::cpu>>(packed);
}

std::vector<vai::sparse::Coord> asCoords(nb::handle coords, const char* who)
{
    auto array = asArray<int32_t>(coords);
    if (array.ndim() != 2 || array.shape(1) != 3)
        throw nb::value_error((std::string(who) + ": coords must be [N, 3]").c_str());
    std::vector<vai::sparse::Coord> out(array.shape(0));
    const int32_t* p = array.data();
    for (size_t i = 0; i < out.size(); ++i)
        out[i] = { p[3 * i], p[3 * i + 1], p[3 * i + 2] };
    return out;
}

nb::ndarray<nb::numpy> coordsArray(std::vector<vai::sparse::Coord>&& coords)
{
    std::vector<int32_t> flat;
    flat.reserve(coords.size() * 3);
    for (const auto& c : coords)
        flat.insert(flat.end(), c.begin(), c.end());
    return ownedNdarray(std::move(flat), { coords.size(), 3 });
}

}   // namespace


void bindSparseGrid(nb::module_& m)
{
    m.def(
        "sparse_segments",
        [](nb::handle index, uint32_t num_segments) {
            auto array = asArray<uint32_t>(index);
            std::vector<uint32_t> idx(array.data(), array.data() + array.size());
            std::vector<uint32_t> table;
            try
            {
                table = vai::sparse::segmentsFromIndex(idx, num_segments);
            }
            catch (const std::out_of_range& e)
            {
                throw nb::value_error(e.what());
            }
            const size_t n = table.size();
            return ownedNdarray(std::move(table), { n });
        },
        nb::arg("index"),
        nb::arg("num_segments"),
        "ScatterReduceNode's `segments` table for a scatter index (row n goes to "
        "segment index[n] < num_segments): num_segments + 1 offsets, then the rows "
        "sorted by segment, ascending within one. uint32 [num_segments + 1 + N].");

    m.def(
        "sparse_downsample",
        [](nb::handle coords, int32_t factor) {
            auto ds = vai::sparse::downsample(asCoords(coords, "sparse_downsample"), factor);
            const size_t n = ds.parent.size();
            return std::make_pair(coordsArray(std::move(ds.coords)), ownedNdarray(std::move(ds.parent), { n }));
        },
        nb::arg("coords"),
        nb::arg("factor"),
        "TRELLIS SparseDownsample's index maps for voxel coords [N, 3]: (coarse "
        "coords [S, 3] int32, sorted ascending, parent [N] uint32, each voxel's coarse "
        "voxel). ScatterReduceNode(mean=True, include_self=True) over "
        "sparse_segments(parent, S) pools onto them; RowGatherNode by parent is "
        "SparseUpsample.");

    m.def(
        "sparse_neighbours",
        [](nb::handle coords, int32_t kernel) {
            const auto c = asCoords(coords, "sparse_neighbours");
            std::vector<uint32_t> table;
            try
            {
                table = vai::sparse::neighbours(c, kernel);
            }
            catch (const std::invalid_argument& e)
            {
                throw nb::value_error(e.what());
            }
            const size_t taps = size_t(kernel) * kernel * kernel;
            return ownedNdarray(std::move(table), { c.size(), taps });
        },
        nb::arg("coords"),
        nb::arg("kernel") = 3,
        "SparseConv3dNode's neighbour table for distinct voxel coords [N, 3]: uint32 "
        "[N, kernel^3], tap (i * kernel + j) * kernel + l holding the row of the voxel at "
        "coords + (i, j, l) - kernel // 2, 0xFFFFFFFF where there is none (spconv's "
        "[kD, kH, kW] weight order).");

    m.def(
        "sparse_dense_neighbours",
        [](uint32_t d, uint32_t h, uint32_t w, int32_t kernel) {
            std::vector<uint32_t> table;
            try
            {
                table = vai::sparse::denseNeighbours(d, h, w, kernel);
            }
            catch (const std::invalid_argument& e)
            {
                throw nb::value_error(e.what());
            }
            const size_t taps = size_t(kernel) * kernel * kernel;
            return ownedNdarray(std::move(table), { size_t(d) * h * w, taps });
        },
        nb::arg("d"),
        nb::arg("h"),
        nb::arg("w"),
        nb::arg("kernel") = 3,
        "The neighbour table of a full d x h x w grid in raster order, zero padded: "
        "SparseConv3dNode over it is Conv3d(padding=kernel // 2) on a channel-last "
        "[d * h * w, C] tensor.");

    m.def(
        "sparse_windows",
        [](nb::handle coords, int32_t window_size, std::array<int32_t, 3> shift) {
            std::vector<uint32_t> table;
            try
            {
                table = vai::sparse::windows(asCoords(coords, "sparse_windows"), window_size, shift);
            }
            catch (const std::invalid_argument& e)
            {
                throw nb::value_error(e.what());
            }
            const size_t n = table.size();
            return ownedNdarray(std::move(table), { n });
        },
        nb::arg("coords"),
        nb::arg("window_size"),
        nb::arg("shift") = std::array<int32_t, 3>{ 0, 0, 0 },
        "VarlenAttentionNode's `sequences` table for TRELLIS's swin windows over voxel "
        "coords [N, 3]: voxel n is in window (coords[n] + shift) // window_size; the "
        "non-empty windows in ascending order are the sets, as sparse_segments lays "
        "them out (uint32 [S + 1 + N]).");

    m.def(
        "sparse_pixel_shuffle_3d_index",
        [](uint32_t d, uint32_t h, uint32_t w, uint32_t factor) {
            auto index = vai::sparse::pixelShuffle3dIndex(d, h, w, factor);
            const size_t n = index.size();
            return ownedNdarray(std::move(index), { n });
        },
        nb::arg("d"),
        nb::arg("h"),
        nb::arg("w"),
        nb::arg("factor") = 2,
        "RowGatherNode's index for TRELLIS pixel_shuffle_3d on a channel-last grid: "
        "with the conv's output channels reordered sub-position major (new channel "
        "s * C + c = old c * factor^3 + s), its [d*h*w, C * factor^3] output read as "
        "[d*h*w * factor^3, C] rows and gathered by this index is the [factor*d, "
        "factor*h, factor*w, C] grid in raster order.");
}

}   // namespace pyvai
