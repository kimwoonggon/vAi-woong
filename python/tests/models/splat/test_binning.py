"""BinningNode: the exclusive scan of the tile counts places every Gaussian's
pairs, written row-major over its tile rectangle, in Gaussian order. That order
is deterministic, so the first stats[0] pairs are compared exactly.

Inputs are built on the host (no PreprocessNode), so the scan sizes are free:
up to 1.2M Gaussians, three scan levels.
"""

import numpy as np
import pytest

import pyvai
import splat_reference as ref
from pyvai._pyvai import model_nodes

splat = model_nodes.splat


class Net(pyvai.NeuralNet):
    def __init__(self, width, height, capacity=0):
        super().__init__(w_default_dtype=pyvai.Dtype.F32, o_default_dtype=pyvai.Dtype.F32)
        self.node = splat.BinningNode(width=width, height=height, capacity=capacity)
        for name in ("geom", "depth", "tiles"):
            self.input(name) - name / self.node
        for name in ("keys", "values", "stats"):
            self.node / name - self.output(name)


def _inputs(n, width, height, seed=0, culled=0.3):
    """Random tile rectangles (some empty), geom carrying them as PreprocessNode does."""
    rng = np.random.default_rng(seed)
    tx, ty = ref.tiles_along(width), ref.tiles_along(height)
    x0 = rng.integers(0, tx, n)
    y0 = rng.integers(0, ty, n)
    x1 = np.minimum(x0 + rng.integers(1, 4, n), tx)
    y1 = np.minimum(y0 + rng.integers(1, 4, n), ty)
    tiles = (x1 - x0) * (y1 - y0)
    tiles[rng.random(n) < culled] = 0
    geom = rng.standard_normal((n, 8)).astype(np.float32).view(np.uint32)
    geom[:, 6] = x0 | (x1 << 16)
    geom[:, 7] = y0 | (y1 << 16)
    depth = rng.uniform(0.1, 50.0, n).astype(np.float32)
    return geom, depth, tiles.astype(np.uint32), (x0, y0, x1, y1)


def _expected(depth, tiles, rect, width):
    """(depth bits, tile id) keys and Gaussian values, in emission order."""
    x0, y0, x1, y1 = rect
    tx = ref.tiles_along(width)
    keys, values = [], []
    for g in np.nonzero(tiles)[0]:
        ys, xs = np.meshgrid(np.arange(y0[g], y1[g]), np.arange(x0[g], x1[g]), indexing="ij")
        t = (ys * tx + xs).reshape(-1)
        keys.append(np.stack([np.full(t.size, depth[g : g + 1].view(np.uint32)[0]), t], -1))
        values.append(np.full(t.size, g))
    return np.concatenate(keys).astype(np.uint32), np.concatenate(values).astype(np.uint32)


def _expected_fast(depth, tiles, rect, width):
    """_expected() for big inputs, vectorised over Gaussians by rectangle shape."""
    x0, y0, x1, y1 = rect
    tx = ref.tiles_along(width)
    live = np.nonzero(tiles)[0]
    w = (x1 - x0)[live]
    counts = tiles[live].astype(np.int64)
    g = np.repeat(live, counts)
    local = np.arange(counts.sum()) - np.repeat(np.cumsum(counts) - counts, counts)
    wr = np.repeat(w, counts)
    t = (np.repeat(y0[live], counts) + local // wr) * tx + np.repeat(x0[live], counts) + local % wr
    keys = np.stack([depth.view(np.uint32)[g], t], -1).astype(np.uint32)
    return keys, g.astype(np.uint32)


def _run(net, geom, depth, tiles):
    out = net(
        geom=pyvai.Tensor.from_u32(geom),
        depth=pyvai.Tensor.from_numpy(depth),
        tiles=pyvai.Tensor.from_u32(tiles),
    )
    return out["keys"].to_u32().reshape(-1, 2), out["values"].to_u32(), out["stats"].to_u32()


@pytest.mark.parametrize(
    "n, width, height",
    [
        pytest.param(1, 16, 16, id="one"),
        pytest.param(1000, 200, 120, id="one_scan_block"),
        pytest.param(5000, 333, 257, id="two_scan_levels"),
    ],
)
def test_binning(n, width, height):
    geom, depth, tiles, rect = _inputs(n, width, height, culled=0.0 if n == 1 else 0.3)
    want_keys, want_values = _expected(depth, tiles, rect, width)
    net = Net(width, height)
    for _ in range(2):  # the second forward replays the recording
        keys, values, stats = _run(net, geom, depth, tiles)
        total = len(want_values)
        np.testing.assert_array_equal(stats, [total, total, max(8 * n, 4096), 0])
        np.testing.assert_array_equal(keys[:total], want_keys)
        np.testing.assert_array_equal(values[:total], want_values)


def test_binning_three_scan_levels():
    n, width, height = 1_200_000, 512, 512  # 1172 scan blocks: a third level
    geom, depth, tiles, rect = _inputs(n, width, height, seed=1)
    want_keys, want_values = _expected_fast(depth, tiles, rect, width)
    keys, values, stats = _run(Net(width, height), geom, depth, tiles)
    total = len(want_values)
    np.testing.assert_array_equal(stats[:2], [total, total])
    np.testing.assert_array_equal(keys[:total], want_keys)
    np.testing.assert_array_equal(values[:total], want_values)


def test_binning_overflow():
    """Past the capacity pairs are dropped, and stats says so."""
    geom, depth, tiles, rect = _inputs(3000, 200, 120, seed=2)
    want_keys, want_values = _expected(depth, tiles, rect, 200)
    capacity = len(want_values) // 2
    keys, values, stats = _run(Net(200, 120, capacity=capacity), geom, depth, tiles)
    np.testing.assert_array_equal(stats, [capacity, len(want_values), capacity, 0])
    np.testing.assert_array_equal(keys, want_keys[:capacity])
    np.testing.assert_array_equal(values, want_values[:capacity])


def test_binning_all_culled():
    geom, depth, tiles, _ = _inputs(100, 64, 64)
    tiles[:] = 0
    _, _, stats = _run(Net(64, 64), geom, depth, tiles)
    np.testing.assert_array_equal(stats[:2], [0, 0])


def test_binning_must_fail():
    """Emission is per Gaussian in index order: any other order has to miss."""
    geom, depth, tiles, rect = _inputs(1000, 200, 120)
    want_keys, want_values = _expected(depth, tiles, rect, 200)
    keys, values, _ = _run(Net(200, 120), geom, depth, tiles)
    total = len(want_values)
    with pytest.raises(AssertionError):
        np.testing.assert_array_equal(values[:total], want_values[::-1])
    swapped = want_keys[:, ::-1]  # (tile, depth) words in the wrong halves
    with pytest.raises(AssertionError):
        np.testing.assert_array_equal(keys[:total], swapped)
