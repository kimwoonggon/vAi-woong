"""The whole renderer, PreprocessNode -> BinningNode -> RadixSortNode ->
RasterizeNode wired as group::Renderer wires them, against splat_reference.render().

Scenes: one Gaussian, a few overlapping, a random 10k cloud; several orbit
cameras through one recording; a capacity overflow and its re-render. Must-fail
checks: the reference with back-to-front order, and with no dilation, has to miss.
"""

import math

import numpy as np
import pytest
import torch

import pyvai
import splat_reference as ref
from pyvai._pyvai import model_nodes

splat = model_nodes.splat
INPUTS = ("means", "scales", "quats", "opacities", "colors", "camera")
TOL = dict(rtol=1e-4, atol=1e-4)  # the preprocess tier carried through the blend


def key_bits(width, height):
    """group::Renderer::keyBits: 32 depth bits and the tile id's."""
    return 32 + max(1, (ref.tiles_along(width) * ref.tiles_along(height) - 1).bit_length())


class Net(pyvai.NeuralNet):
    def __init__(self, width, height, capacity=0, bg=(0.0, 0.0, 0.0), sh_colors=True):
        super().__init__(w_default_dtype=pyvai.Dtype.F32, o_default_dtype=pyvai.Dtype.F32)
        self.pre = splat.PreprocessNode(width=width, height=height, sh_colors=sh_colors)
        self.bin = splat.BinningNode(width=width, height=height, capacity=capacity)
        self.sort = splat.RadixSortNode(key_bits=key_bits(width, height))
        self.ras = splat.RasterizeNode(
            width=width, height=height, bg_r=bg[0], bg_g=bg[1], bg_b=bg[2]
        )
        for name in INPUTS:
            self.input(name) - name / self.pre
        for name in ("geom", "depth", "tiles"):
            self.pre / name - name / self.bin
        self.bin / "keys" - "keys" / self.sort
        self.bin / "values" - "values" / self.sort
        self.bin / "stats" - "count" / self.sort
        self.sort / "sorted_keys" - "keys" / self.ras
        self.sort / "sorted_values" - "values" / self.ras
        self.bin / "stats" - "count" / self.ras
        self.pre / "geom" - "geom" / self.ras
        self.pre / "rgb" - "rgb" / self.ras
        self.ras - self.output("image")
        self.bin / "stats" - self.output("stats")

    def render(self, scene, camera):
        feed = {k: pyvai.Tensor.from_numpy(np.ascontiguousarray(v)) for k, v in scene.items()}
        feed["camera"] = pyvai.Tensor.from_numpy(camera)
        out = self(**feed)
        return out["image"].to_numpy(), out["stats"].to_u32()


def _orbit(k, views, width, height, distance=5.0):
    a = 2 * math.pi * k / views
    eye = [distance * math.sin(a), -1.5, -distance * math.cos(a)]
    return ref.look_at(eye, [0, 0, 0], [0, -1, 0], 50, width, height)


def _scene(name):
    if name == "one":
        return {
            "means": np.array([[0.2, 0.1, 0.0]], np.float32),
            "scales": np.log(np.array([[0.5, 0.2, 0.3]], np.float32)),
            "quats": np.array([[0.8, 0.1, 0.5, -0.2]], np.float32),
            "opacities": np.array([1.5], np.float32),
            "colors": np.array([[1.0, -0.5, 0.3]], np.float32),
        }
    if name == "overlap":
        rng = np.random.default_rng(7)
        return {
            "means": (0.4 * rng.standard_normal((8, 3))).astype(np.float32),
            "scales": np.log(rng.uniform(0.1, 0.5, (8, 3))).astype(np.float32),
            "quats": rng.standard_normal((8, 4)).astype(np.float32),
            "opacities": rng.uniform(-1, 4, 8).astype(np.float32),
            "colors": (2 * rng.standard_normal((8, 3))).astype(np.float32),
        }
    if name == "cloud":
        return ref.random_cloud(10000, seed=11)
    raise ValueError(name)


@pytest.mark.parametrize(
    "name, width, height",
    [
        pytest.param("one", 64, 48, id="one"),
        pytest.param("overlap", 100, 75, id="overlap"),
        pytest.param("cloud", 200, 120, id="cloud_10k"),
    ],
)
def test_render(name, width, height):
    scene = _scene(name)
    bg = (1.0, 1.0, 1.0)
    net = Net(width, height, bg=bg)
    # Three orbit views through one recording, the first twice (a replay).
    for k in (0, 0, 1, 2):
        camera = _orbit(k, 3, width, height)
        got, stats = net.render(scene, camera)
        want = ref.render(scene, camera, width, height, background=bg)
        assert stats[0] == stats[1] == ref.preprocess(scene, camera, width, height)["tiles"].sum()
        ref.assert_image_close(got, want, **TOL)
        assert want[..., 3].max() > 0.3  # the scene is in view


def test_render_matches_float64():
    """The fp32 pipeline against the fp64 reference: the tolerance is not just
    shared rounding."""
    scene, camera = _scene("cloud"), _orbit(0, 1, 200, 120)
    got, _ = Net(200, 120).render(scene, camera)
    want = ref.render(scene, camera, 200, 120, dtype=torch.float64)
    ref.assert_image_close(got, want, rtol=1e-3, atol=1e-3)


def test_render_rgb_colors():
    scene = _scene("overlap")
    scene["colors"] = np.abs(scene["colors"]) / 2
    camera = _orbit(1, 4, 100, 75)
    got, _ = Net(100, 75, sh_colors=False).render(scene, camera)
    ref.assert_image_close(got, ref.render(scene, camera, 100, 75, sh_colors=False), **TOL)


def test_render_overflow():
    """Too small a capacity drops pairs and says so; the capacity stats asks for draws it all."""
    scene, camera = _scene("cloud"), _orbit(0, 1, 200, 120)
    want = ref.render(scene, camera, 200, 120)
    got, stats = Net(200, 120, capacity=1000).render(scene, camera)
    assert stats[0] == 1000 < stats[1] and stats[2] == 1000
    assert np.abs(got - want).max() > 0.1
    got, stats = Net(200, 120, capacity=int(stats[1])).render(scene, camera)
    assert stats[0] == stats[1]
    ref.assert_image_close(got, want, **TOL)


@pytest.mark.parametrize(
    "wrong",
    [
        pytest.param(dict(reverse_depth=True), id="reversed_order"),
        pytest.param(dict(eps2d=0.0), id="no_dilation"),
        pytest.param(dict(quat_order="xyzw"), id="quaternion_xyzw"),
    ],
)
def test_render_must_fail(wrong):
    scene, camera = _scene("cloud"), _orbit(0, 1, 200, 120)
    got, _ = Net(200, 120).render(scene, camera)
    ref.assert_image_close(got, ref.render(scene, camera, 200, 120), **TOL)
    with pytest.raises(AssertionError):
        ref.assert_image_close(got, ref.render(scene, camera, 200, 120, **wrong), **TOL)
