"""PreprocessNode against splat_reference.preprocess(), field by field.

geom/rgb/depth are compared only where the Gaussian survives the cull (the node
writes nothing else for a culled one). The tile counts and rectangles are exact.
Must-fail checks: a reference with the quaternion read as (x, y, z, w), with no
0.3 dilation, or with RGB read as SH, has to miss, or the comparison proves nothing.
"""

import numpy as np
import pytest
import torch

import pyvai
import splat_reference as ref
from pyvai._pyvai import model_nodes

splat = model_nodes.splat
INPUTS = ("means", "scales", "quats", "opacities", "colors", "camera")
TOL = dict(rtol=1e-4, atol=1e-4)  # fp32 with exp / rsqrt: the TRANS tier, atol for near-zero conics


class Net(pyvai.NeuralNet):
    def __init__(self, width, height, **cfg):
        super().__init__(w_default_dtype=pyvai.Dtype.F32, o_default_dtype=pyvai.Dtype.F32)
        self.node = splat.PreprocessNode(width=width, height=height, **cfg)
        for name in INPUTS:
            self.input(name) - name / self.node
        for name in ("geom", "depth", "rgb", "tiles"):
            self.node / name - self.output(name)


def _feed(scene, camera):
    feed = {k: pyvai.Tensor.from_numpy(np.ascontiguousarray(v)) for k, v in scene.items()}
    feed["camera"] = pyvai.Tensor.from_numpy(camera)
    return feed


def _gpu(net, scene, camera):
    out = net(**_feed(scene, camera))
    geom_bits = out["geom"].to_u32().reshape(-1, 8)
    geom = geom_bits.view(np.float32)
    rect = np.stack(
        [
            geom_bits[:, 6] & 0xFFFF,
            geom_bits[:, 7] & 0xFFFF,
            geom_bits[:, 6] >> 16,
            geom_bits[:, 7] >> 16,
        ],
        -1,
    ).astype(np.int64)
    return {
        "xy": geom[:, 0:2],
        "conic": geom[:, [2, 3, 4]],
        "opacity": geom[:, 5],
        "rect": rect,
        "depth": out["depth"].to_numpy(),
        "rgb": out["rgb"].to_numpy().reshape(-1, 4),
        "tiles": out["tiles"].to_u32().astype(np.int64),
    }


def _compare(got, want):
    """Raises AssertionError on the first field that differs."""
    np.testing.assert_array_equal(got["tiles"], want["tiles"].numpy())
    vis = got["tiles"] > 0
    assert vis.any(), "the scene culls every Gaussian"
    np.testing.assert_array_equal(got["rect"][vis], want["rect"].numpy()[vis])
    for key in ("xy", "conic", "opacity", "depth"):
        np.testing.assert_allclose(got[key][vis], want[key].numpy()[vis], **TOL, err_msg=key)
    np.testing.assert_allclose(got["rgb"][vis, :3], want["rgb"].numpy()[vis], **TOL, err_msg="rgb")
    np.testing.assert_array_equal(got["rgb"][vis, 3], 0.0)


def _scene(name):
    if name == "one":
        scene = {
            "means": np.array([[0.1, -0.2, 0.3]], np.float32),
            "scales": np.log(np.array([[0.2, 0.05, 0.1]], np.float32)),
            "quats": np.array([[0.9, 0.2, -0.3, 0.1]], np.float32),
            "opacities": np.array([2.0], np.float32),
            "colors": np.array([[0.5, -1.0, 2.0]], np.float32),
        }
        return scene, ref.look_at([0, 0, -3], [0, 0, 0], [0, -1, 0], 45, 64, 48), 64, 48
    if name == "cloud":
        # Some behind the camera, some off-screen, some faint: every cull fires.
        scene = ref.random_cloud(10000, seed=3, spread=2.0)
        return scene, ref.look_at([0.5, 1.0, -4], [0, 0, 0], [0, -1, 0], 60, 200, 120), 200, 120
    raise ValueError(name)


@pytest.mark.parametrize("name", ["one", "cloud"])
def test_preprocess(name):
    scene, camera, w, h = _scene(name)
    net = Net(w, h)
    want = ref.preprocess(scene, camera, w, h)
    for _ in range(2):  # the second forward replays the recording
        _compare(_gpu(net, scene, camera), want)


def test_preprocess_culls():
    scene, camera, w, h = _scene("cloud")
    want = ref.preprocess(scene, camera, w, h)["tiles"].numpy()
    # The scene really exercises culling, and the near-plane cut drops what is behind.
    assert 0.2 < (want == 0).mean() < 0.95
    view = camera[:16].reshape(4, 4)
    z = scene["means"] @ view[:3, :3].T[:, 2] + view[2, 3]
    assert (want[z < 0.01] == 0).all()


def test_preprocess_rgb_and_options():
    scene, camera, w, h = _scene("cloud")
    scene["colors"] = np.abs(scene["colors"])
    net = Net(w, h, sh_colors=False, eps2d=0.1, near_plane=2.0)
    want = ref.preprocess(scene, camera, w, h, sh_colors=False, eps2d=0.1, near_plane=2.0)
    _compare(_gpu(net, scene, camera), want)


def test_preprocess_new_camera_replays():
    """A new camera is a new input value: the same recording, a new result."""
    scene, camera, w, h = _scene("cloud")
    net = Net(w, h)
    other = ref.look_at([3, -1, -2], [0, 0, 0], [0, -1, 0], 60, w, h)
    _compare(_gpu(net, scene, camera), ref.preprocess(scene, camera, w, h))
    _compare(_gpu(net, scene, other), ref.preprocess(scene, other, w, h))


@pytest.mark.parametrize(
    "wrong",
    [
        pytest.param(dict(quat_order="xyzw"), id="quaternion_xyzw"),
        pytest.param(dict(eps2d=0.0), id="no_dilation"),
        pytest.param(dict(sh_colors=False), id="rgb_as_sh"),
        pytest.param(dict(sigma_extent=2.0), id="two_sigma_box"),
        pytest.param(dict(dtype=torch.float32, near_plane=-1e9), id="no_near_cull"),
    ],
)
def test_preprocess_must_fail(wrong):
    scene, camera, w, h = _scene("cloud")
    got = _gpu(Net(w, h), scene, camera)
    with pytest.raises(AssertionError):
        _compare(got, ref.preprocess(scene, camera, w, h, **wrong))
