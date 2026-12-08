"""RasterizeNode against splat_reference.blend(), given the same sorted pairs.

The inputs come from the reference (preprocess, then the pairs in sorted
order), so only the tile ranges and the blend are under test; pairs past
count[0] are garbage and must be ignored. Must-fail checks: the reversed depth
order, no alpha clamp and no early stop have to miss.
"""

import numpy as np
import pytest

import pyvai
import splat_reference as ref
from pyvai._pyvai import model_nodes

splat = model_nodes.splat
TOL = dict(
    rtol=1e-5, atol=2e-5
)  # same inputs, fp32 exp and products; early stop moves alpha by >= 1e-4


class Net(pyvai.NeuralNet):
    def __init__(self, width, height, bg=(0.0, 0.0, 0.0)):
        super().__init__(w_default_dtype=pyvai.Dtype.F32, o_default_dtype=pyvai.Dtype.F32)
        self.node = splat.RasterizeNode(
            width=width, height=height, bg_r=bg[0], bg_g=bg[1], bg_b=bg[2]
        )
        for name in ("keys", "values", "count", "geom", "rgb"):
            self.input(name) - name / self.node
        self.node - self.output("image")


def _inputs(pre, tile_ids, gauss, depth_bits, garbage=37, seed=0):
    rng = np.random.default_rng(seed)
    n = pre["xy"].shape[0]
    count = len(gauss)
    keys = np.stack([depth_bits, tile_ids], -1).astype(np.uint32)
    keys = np.concatenate([keys, rng.integers(0, 2**32, (garbage, 2), dtype=np.uint32)])
    values = np.concatenate([gauss, rng.integers(0, 2**32, garbage)]).astype(np.uint32)
    geom = np.zeros((n, 8), np.float32)
    geom[:, 0:2] = pre["xy"].numpy()
    geom[:, 2:5] = pre["conic"].numpy()
    geom[:, 5] = pre["opacity"].numpy()
    rgb = np.zeros((n, 4), np.float32)
    rgb[:, :3] = pre["rgb"].numpy()
    return {
        "keys": pyvai.Tensor.from_u32(keys),
        "values": pyvai.Tensor.from_u32(values),
        "count": pyvai.Tensor.from_u32(np.array([count, count, count + garbage, 0], np.uint32)),
        "geom": pyvai.Tensor.from_numpy(geom),
        "rgb": pyvai.Tensor.from_numpy(rgb),
    }


def _scene(name):
    """(scene, camera, width, height): widths and heights cut partial tiles."""
    cam = lambda w, h: ref.look_at([0, 0, -4], [0, 0, 0], [0, -1, 0], 50, w, h)  # noqa: E731
    if name == "one":
        scene = {
            "means": np.zeros((1, 3), np.float32),
            "scales": np.log(np.array([[0.3, 0.15, 0.2]], np.float32)),
            "quats": np.array([[1.0, 0.3, 0.0, 0.2]], np.float32),
            "opacities": np.array([1.0], np.float32),
            "colors": np.array([[1.0, 0.0, -1.0]], np.float32),
        }
        return scene, cam(72, 40), 72, 40
    if name == "overlap":
        rng = np.random.default_rng(5)
        scene = {
            "means": (0.3 * rng.standard_normal((6, 3))).astype(np.float32),
            "scales": np.log(rng.uniform(0.1, 0.4, (6, 3))).astype(np.float32),
            "quats": rng.standard_normal((6, 4)).astype(np.float32),
            "opacities": rng.uniform(-1, 3, 6).astype(np.float32),
            "colors": (2 * rng.standard_normal((6, 3))).astype(np.float32),
        }
        return scene, cam(100, 75), 100, 75
    if name == "opaque_stack":
        # 40 opaque Gaussians on one line of sight: the centre pixels stop early.
        n = 40
        scene = {
            "means": np.stack([np.zeros(n), np.zeros(n), np.linspace(-1, 1, n)], -1).astype(
                np.float32
            ),
            "scales": np.full((n, 3), np.log(0.4), np.float32),
            "quats": np.tile(np.array([[1, 0, 0, 0]], np.float32), (n, 1)),
            "opacities": np.full(n, 4.0, np.float32),
            "colors": np.random.default_rng(6).standard_normal((n, 3)).astype(np.float32),
        }
        return scene, cam(64, 64), 64, 64
    if name == "saturated":
        # One wide Gaussian of opacity ~1: its central pixels hit the 0.99 clamp.
        scene = {
            "means": np.zeros((1, 3), np.float32),
            "scales": np.full((1, 3), np.log(0.5), np.float32),
            "quats": np.array([[1.0, 0, 0, 0]], np.float32),
            "opacities": np.array([12.0], np.float32),
            "colors": np.array([[1.0, 1.0, 1.0]], np.float32),
        }
        return scene, cam(96, 96), 96, 96
    if name == "cloud":
        scene = ref.random_cloud(10000, seed=1)
        return scene, ref.look_at([0, 0, -6], [0, 0, 0], [0, -1, 0], 50, 200, 120), 200, 120
    raise ValueError(name)


def _setup(name):
    scene, camera, w, h = _scene(name)
    pre = ref.preprocess(scene, camera, w, h)
    tile_ids, gauss, depth_bits = ref.pairs(pre, w)
    assert len(gauss) > 0
    return pre, tile_ids, gauss, depth_bits, w, h


@pytest.mark.parametrize("name", ["one", "overlap", "opaque_stack", "saturated", "cloud"])
def test_rasterize(name):
    pre, tile_ids, gauss, depth_bits, w, h = _setup(name)
    bg = (0.2, 0.5, 1.0)
    want = ref.blend(pre, tile_ids, gauss, w, h, bg)
    net = Net(w, h, bg)
    for _ in range(2):  # the second forward replays the recording
        got = net(**_inputs(pre, tile_ids, gauss, depth_bits)).to_numpy()
        assert got.shape == (h, w, 4)
        ref.assert_image_close(got, want, **TOL)
    # Something was drawn, and something was left as background.
    assert want[..., 3].max() > 0.5 and want[..., 3].min() < 1e-3


@pytest.mark.parametrize(
    "name, wrong",
    [
        pytest.param("overlap", "reversed", id="reversed_order"),
        pytest.param("cloud", "reversed", id="reversed_order_cloud"),
        pytest.param("saturated", dict(alpha_max=1.0), id="no_alpha_clamp"),
        pytest.param("opaque_stack", dict(t_min=0.0), id="no_early_stop"),
        pytest.param("opaque_stack", dict(t_min=1e-2), id="early_stop_too_soon"),
    ],
)
def test_rasterize_must_fail(name, wrong):
    pre, tile_ids, gauss, depth_bits, w, h = _setup(name)
    got = Net(w, h)(**_inputs(pre, tile_ids, gauss, depth_bits)).to_numpy()
    ref.assert_image_close(got, ref.blend(pre, tile_ids, gauss, w, h), **TOL)
    if wrong == "reversed":
        tile_ids, gauss, _ = ref.pairs(pre, w, reverse_depth=True)
        bad = ref.blend(pre, tile_ids, gauss, w, h)
    else:
        bad = ref.blend(pre, tile_ids, gauss, w, h, **wrong)
    with pytest.raises(AssertionError):
        ref.assert_image_close(got, bad, **TOL)
