import numpy as np
import pytest
import torch
import torch.nn.functional as F
from node_check import FP16_IO, FP32, check_node, normal, u32

import pyvai
from pyvai import nodes


def voxels(seed, n, res):
    """n distinct voxel coords in a res^3 grid, in random order."""
    flat = np.random.default_rng(seed).choice(res**3, n, replace=False)
    return np.stack(np.unravel_index(flat, (res, res, res)), -1).astype(np.int32)


def neighbours_ref(coords, kernel):
    """The table by dictionary lookup, taps in [kD, kH, kW] order."""
    row = {tuple(c): i for i, c in enumerate(coords.tolist())}
    h = kernel // 2
    offsets = [
        (i, j, k) for i in range(-h, h + 1) for j in range(-h, h + 1) for k in range(-h, h + 1)
    ]
    table = np.full((len(coords), kernel**3), 0xFFFFFFFF, dtype=np.uint32)
    for n, (x, y, z) in enumerate(coords.tolist()):
        for t, (i, j, k) in enumerate(offsets):
            table[n, t] = row.get((x + i, y + j, z + k), 0xFFFFFFFF)
    return table


def submanifold_conv(coords, res):
    """Reference: scatter the voxels into a dense zero grid, run F.conv3d with the
    spconv weight [Cout, kD, kH, kW, Cin] permuted to torch's, read the voxels back.
    No neighbour table involved."""

    def ref(in0, neighbours, weight, bias=None, residual=None):
        cout, cin = weight.shape[0], in0.shape[1]
        k = round((weight.numel() // (cout * cin)) ** (1 / 3))
        w = weight.reshape(cout, k, k, k, cin).permute(0, 4, 1, 2, 3)
        grid = torch.zeros(1, cin, res, res, res, dtype=in0.dtype)
        x, y, z = torch.from_numpy(coords.astype(np.int64)).unbind(-1)
        grid[0, :, x, y, z] = in0.T
        out = F.conv3d(grid, w, bias, padding=k // 2)[0, :, x, y, z].T
        return out if residual is None else out + residual

    return ref


def test_sparse_neighbours_match_lookup():
    coords = voxels(0, 400, 10)
    np.testing.assert_array_equal(pyvai.sparse_neighbours(coords, 3), neighbours_ref(coords, 3))
    np.testing.assert_array_equal(pyvai.sparse_neighbours(coords, 1), np.arange(400)[:, None])
    with pytest.raises(ValueError):
        pyvai.sparse_neighbours(np.concatenate([coords, coords[:1]]), 3)


def test_sparse_dense_neighbours_match_lookup():
    grid = np.stack(
        np.meshgrid(np.arange(3), np.arange(4), np.arange(5), indexing="ij"), -1
    ).reshape(-1, 3)
    np.testing.assert_array_equal(
        pyvai.sparse_dense_neighbours(3, 4, 5, 3), neighbours_ref(grid, 3)
    )


def test_sparse_conv3d_tails():
    # Cin 36 leaves a partial 32-channel block, Cout 70 a partial 64-channel tile,
    # N 300 a partial 64-voxel tile.
    coords, coords2 = voxels(1, 300, 12), voxels(2, 70, 6)
    refs = {300: submanifold_conv(coords, 12), 70: submanifold_conv(coords2, 6)}
    check_node(
        lambda: nodes.SparseConv3dNode(in_dim=36, out_dim=70),
        {"in0": (300, 36), "neighbours": u32(pyvai.sparse_neighbours(coords, 3))},
        lambda in0, **kw: refs[in0.shape[0]](in0, **kw),
        params={"weight": normal((70, 3, 3, 3, 36), (27 * 36) ** -0.5), "bias": (70,)},
        tol=FP32,
        alt_inputs={"in0": (70, 36), "neighbours": u32(pyvai.sparse_neighbours(coords2, 3))},
    )


def test_sparse_conv3d_residual_no_bias():
    coords = voxels(3, 500, 16)
    check_node(
        lambda: nodes.SparseConv3dNode(in_dim=64, out_dim=64, accept_residual=True),
        {
            "in0": (500, 64),
            "neighbours": u32(pyvai.sparse_neighbours(coords, 3)),
            "residual": (500, 64),
        },
        submanifold_conv(coords, 16),
        params={"weight": normal((64, 27, 64), (27 * 64) ** -0.5)},
        tol=FP32,
    )


def test_sparse_conv3d_fp16_narrow_out():
    # out_dim <= 32 takes the 32-channel tile.
    coords = voxels(4, 400, 12)
    check_node(
        lambda: nodes.SparseConv3dNode(in_dim=128, out_dim=24),
        {"in0": (400, 128), "neighbours": u32(pyvai.sparse_neighbours(coords, 3))},
        submanifold_conv(coords, 12),
        params={"weight": normal((24, 3, 3, 3, 128), (27 * 128) ** -0.5), "bias": (24,)},
        tol=FP16_IO,
        io="f16",
    )


def test_sparse_conv3d_one_tap_is_linear():
    coords = voxels(5, 129, 8)
    check_node(
        lambda: nodes.SparseConv3dNode(in_dim=8, out_dim=40),
        {"in0": (129, 8), "neighbours": u32(pyvai.sparse_neighbours(coords, 1))},
        lambda in0, neighbours, weight, bias: F.linear(in0, weight.reshape(40, 8), bias),
        params={"weight": normal((40, 1, 1, 1, 8), 8**-0.5), "bias": (40,)},
        tol=FP32,
    )


def test_sparse_conv3d_dense_grid_is_conv3d():
    """ss_decoder's dense Conv3d: the full grid's table on a channel-last tensor."""
    D, H, W = 6, 5, 7

    def ref(in0, neighbours, weight, bias):
        x = in0.T.reshape(1, 16, D, H, W)
        w = weight.permute(0, 4, 1, 2, 3)
        return F.conv3d(x, w, bias, padding=1)[0].reshape(32, -1).T

    check_node(
        lambda: nodes.SparseConv3dNode(in_dim=16, out_dim=32),
        {"in0": (D * H * W, 16), "neighbours": u32(pyvai.sparse_dense_neighbours(D, H, W, 3))},
        ref,
        params={"weight": normal((32, 3, 3, 3, 16), (27 * 16) ** -0.5), "bias": (32,)},
        tol=FP32,
    )


def pixel_shuffle_3d(x, f):
    """TRELLIS modules/spatial.py pixel_shuffle_3d."""
    B, C, H, W, D = x.shape
    x = x.reshape(B, C // f**3, f, f, f, H, W, D).permute(0, 1, 5, 2, 6, 3, 7, 4)
    return x.reshape(B, C // f**3, H * f, W * f, D * f)


def test_dense_upsample_block_is_conv_then_gather():
    """TRELLIS UpsampleBlock3d (Conv3d to C * 8, pixel_shuffle_3d) as SparseConv3d with
    the output channels reordered, then RowGather by sparse_pixel_shuffle_3d_index."""
    D, Cin, C = 4, 8, 12
    rng = np.random.default_rng(6)
    weight = rng.standard_normal((C * 8, Cin, 3, 3, 3)) * (27 * Cin) ** -0.5  # torch layout
    bias = rng.standard_normal(C * 8)
    x = rng.standard_normal((1, Cin, D, D, D))
    # Output channel c * 8 + s -> s * C + c, then torch -> spconv layout.
    order = np.arange(C * 8).reshape(C, 8).T.reshape(-1)
    w = np.ascontiguousarray(weight[order].transpose(0, 2, 3, 4, 1), dtype=np.float32)

    class Net(pyvai.NeuralNet):
        def __init__(self):
            super().__init__(w_default_dtype=pyvai.Dtype.F32, o_default_dtype=pyvai.Dtype.F32)
            self.conv = nodes.SparseConv3dNode(in_dim=Cin, out_dim=C * 8)
            self.view = nodes.ReshapeNode(dims=[D**3 * 8, C])
            self.shuffle = nodes.RowGatherNode()
            self.input("x") - self.conv - self.view - self.shuffle - self.output("out0")
            self.input("nb") - "neighbours" / self.conv
            self.input("index") - "index" / self.shuffle

    net = Net()
    net.conv["weight"] = pyvai.Tensor.from_numpy(w)
    net.conv["bias"] = pyvai.Tensor.from_numpy(bias[order].astype(np.float32))
    got = net(
        x=pyvai.Tensor.from_numpy(np.ascontiguousarray(x[0].reshape(Cin, -1).T, dtype=np.float32)),
        nb=pyvai.Tensor.from_u32(pyvai.sparse_dense_neighbours(D, D, D, 3)),
        index=pyvai.Tensor.from_u32(pyvai.sparse_pixel_shuffle_3d_index(D, D, D, 2)),
    ).to_numpy()
    t = lambda a: torch.from_numpy(np.asarray(a, dtype=np.float32).astype(np.float64))  # noqa: E731
    want = pixel_shuffle_3d(F.conv3d(t(x), t(weight), t(bias), padding=1), 2)
    want = want[0].reshape(C, -1).T.numpy()
    np.testing.assert_allclose(got, want, rtol=FP32[0], atol=FP32[1])


def test_sparse_conv3d_shuffled_table_fails():
    """Sensitivity: a neighbour table with its taps shuffled must miss."""
    coords = voxels(7, 300, 12)
    table = pyvai.sparse_neighbours(coords, 3)
    shuffled = table[:, np.random.default_rng(8).permutation(27)]
    with pytest.raises(AssertionError):
        check_node(
            lambda: nodes.SparseConv3dNode(in_dim=16, out_dim=16),
            {"in0": (300, 16), "neighbours": u32(shuffled)},
            submanifold_conv(coords, 12),
            params={"weight": normal((16, 27, 16), (27 * 16) ** -0.5)},
            tol=FP32,
        )


def test_sparse_conv3d_torch_weight_layout_fails():
    """Sensitivity: a torch-layout [Cout, Cin, kD, kH, kW] weight fed unpermuted must miss."""
    coords = voxels(9, 300, 12)
    with pytest.raises(AssertionError):
        check_node(
            lambda: nodes.SparseConv3dNode(in_dim=16, out_dim=16),
            {"in0": (300, 16), "neighbours": u32(pyvai.sparse_neighbours(coords, 3))},
            lambda in0, neighbours, weight: submanifold_conv(coords, 12)(
                in0, neighbours, weight.reshape(16, 16, 27).transpose(1, 2)
            ),
            params={"weight": normal((16, 16, 3, 3, 3), (27 * 16) ** -0.5)},
            tol=FP32,
        )
