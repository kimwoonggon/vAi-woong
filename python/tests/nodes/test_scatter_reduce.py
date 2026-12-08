import numpy as np
import pytest
import torch
from node_check import FP16_IO, FP32, check_node, u32

import pyvai
from pyvai import nodes


def trellis_downsample(coords, factor):
    """TRELLIS SparseDownsample's maps: unique of the mixed-radix code of coords // factor."""
    coarse = coords // factor
    radix = coarse.max(axis=0) + 1
    code = (coarse[:, 0] * radix[1] + coarse[:, 1]) * radix[2] + coarse[:, 2]
    code, parent = np.unique(code, return_inverse=True)
    new = np.stack(
        [code // (radix[1] * radix[2]), (code // radix[2]) % radix[1], code % radix[2]], -1
    )
    return new, parent


def voxels(rng, n, res):
    """n distinct voxel coords in a res^3 grid, in random order."""
    flat = rng.choice(res**3, n, replace=False)
    return np.stack(np.unravel_index(flat, (res, res, res)), -1).astype(np.int32)


def index_of(segments, rows):
    """The scatter index a segment table encodes."""
    S = segments.numel() - rows - 1
    off, order = segments[: S + 1], segments[S + 1 :]
    index = torch.empty(rows, dtype=torch.int64)
    for s in range(S):
        index[order[off[s] : off[s + 1]]] = s
    return index, S


def scatter(reduce, include_self):
    def ref(in0, segments):
        index, S = index_of(segments, in0.shape[0])
        out = torch.zeros(S, *in0.shape[1:], dtype=in0.dtype)
        index = index.view(-1, *[1] * (in0.dim() - 1)).expand_as(in0)
        return out.scatter_reduce(0, index, in0, reduce, include_self=include_self)

    return ref


def test_sparse_downsample_matches_trellis():
    rng = np.random.default_rng(0)
    coords = voxels(rng, 500, 16)
    new, parent = pyvai.sparse_downsample(coords, 2)
    want_new, want_parent = trellis_downsample(coords, 2)
    np.testing.assert_array_equal(new, want_new)
    np.testing.assert_array_equal(parent, want_parent)


def test_sparse_segments_table():
    index = np.array([2, 0, 2, 2, 0, 4])
    table = pyvai.sparse_segments(index, 5)
    np.testing.assert_array_equal(table, [0, 2, 2, 5, 5, 6, 1, 4, 0, 2, 3, 5])
    with pytest.raises(ValueError):
        pyvai.sparse_segments(index, 4)


def test_scatter_reduce_trellis_downsample_mean():
    """SparseDownsample: mean with include_self, so sum / (count + 1)."""
    rng = np.random.default_rng(1)
    coords = voxels(rng, 700, 32)
    new, parent = pyvai.sparse_downsample(coords, 2)
    coords2 = voxels(rng, 90, 8)
    new2, parent2 = pyvai.sparse_downsample(coords2, 2)
    check_node(
        lambda: nodes.ScatterReduceNode(mean=True, include_self=True),
        {"in0": (700, 64), "segments": u32(pyvai.sparse_segments(parent, len(new)))},
        scatter("mean", True),
        tol=FP32,
        alt_inputs={"in0": (90, 6), "segments": u32(pyvai.sparse_segments(parent2, len(new2)))},
    )


def test_scatter_reduce_mean_without_self():
    index = np.random.default_rng(2).integers(0, 40, 333)
    check_node(
        lambda: nodes.ScatterReduceNode(mean=True, include_self=False),
        {"in0": (333, 3, 5), "segments": u32(pyvai.sparse_segments(index, 41))},
        scatter("mean", False),  # segment 40 stays empty: 0
        tol=FP32,
    )


def test_scatter_reduce_sum():
    index = np.random.default_rng(3).integers(0, 17, 250)
    check_node(
        lambda: nodes.ScatterReduceNode(mean=False, include_self=False),
        {"in0": (250, 10), "segments": u32(pyvai.sparse_segments(index, 17))},
        scatter("sum", True),
        tol=FP32,
    )


def test_scatter_reduce_mean_fp16():
    index = np.random.default_rng(4).integers(0, 64, 512)
    check_node(
        lambda: nodes.ScatterReduceNode(mean=True, include_self=True),
        {"in0": (512, 32), "segments": u32(pyvai.sparse_segments(index, 64))},
        scatter("mean", True),
        tol=FP16_IO,
        io="f16",
    )


def test_scatter_reduce_without_self_misses_trellis():
    """Sensitivity: the plain mean is not TRELLIS's pooling; it must fail."""
    index = np.random.default_rng(5).integers(0, 30, 200)
    with pytest.raises(AssertionError):
        check_node(
            lambda: nodes.ScatterReduceNode(mean=True, include_self=False),
            {"in0": (200, 8), "segments": u32(pyvai.sparse_segments(index, 30))},
            scatter("mean", True),
            tol=FP32,
        )


def test_scatter_reduce_shuffled_rows_fail():
    """Sensitivity: rows shuffled across segments in the table must fail."""
    index = np.random.default_rng(6).integers(0, 30, 200)
    table = pyvai.sparse_segments(index, 30)
    shuffled = table.copy()
    shuffled[31:] = np.random.default_rng(7).permutation(table[31:])
    with pytest.raises(AssertionError):
        check_node(
            lambda: nodes.ScatterReduceNode(mean=True, include_self=True),
            {"in0": (200, 8), "segments": u32(shuffled)},
            lambda in0, segments: scatter("mean", True)(
                in0, torch.from_numpy(table.astype(np.int64))
            ),
            tol=FP32,
        )


def test_scatter_reduce_past_the_dispatch_y_limit():
    # 70000 segments: more than the 65535 workgroups a y dimension promises.
    index = np.random.default_rng(8).integers(0, 70000, 140000)
    check_node(
        lambda: nodes.ScatterReduceNode(mean=False, include_self=False),
        {"in0": (140000, 2), "segments": u32(pyvai.sparse_segments(index, 70000))},
        lambda in0, segments: torch.zeros(70000, 2, dtype=in0.dtype).index_add_(
            0, torch.from_numpy(index), in0
        ),
        tol=FP32,
    )
