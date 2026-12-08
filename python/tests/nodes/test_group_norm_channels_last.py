import numpy as np
import pytest
import torch
import torch.nn.functional as F
from node_check import ACTIVATIONS, FP16_IO, FP32, TRANS, check_node, normal

import pyvai
from pyvai import nodes


def sparse_group_norm(groups, eps=1e-5, act="NONE"):
    """TRELLIS SparseGroupNorm32: torch GroupNorm over feats.T[None], per sample."""

    def ref(in0, scale, shift=None):
        x = in0.reshape(-1, *in0.shape[-2:]).transpose(1, 2)  # [S, C, N]
        y = F.group_norm(x, groups, scale, shift, eps).transpose(1, 2)
        return ACTIVATIONS[act](y.reshape(in0.shape))

    return ref


def test_group_norm_channels_last_voxels():
    # 3000 voxels x 96 channels, 32 groups of 3: chunks of 1365 rows, odd C / G.
    check_node(
        lambda: nodes.GroupNormChannelsLastNode(groups=32),
        {"in0": normal((3000, 96), 2.0)},
        sparse_group_norm(32),
        params={"scale": (96,), "shift": (96,)},
        tol=FP32,
        alt_inputs={"in0": (5, 96)},
    )


def test_group_norm_channels_last_silu_offset_mean():
    # A mean far from 0 (Welford, not sum of squares) and vec4 groups; SiLU after.
    check_node(
        lambda: nodes.GroupNormChannelsLastNode(groups=8, eps=1e-6, act_type=pyvai.ActType.SILU),
        {"in0": lambda rng: 50.0 + rng.standard_normal((2000, 64))},
        sparse_group_norm(8, 1e-6, "SILU"),
        params={"scale": (64,), "shift": (64,)},
        tol=TRANS,
    )


def test_group_norm_channels_last_samples_no_shift():
    check_node(
        lambda: nodes.GroupNormChannelsLastNode(groups=4),
        {"in0": (3, 700, 16)},
        sparse_group_norm(4),
        params={"scale": (16,)},
        tol=FP32,
    )


def test_group_norm_channels_last_fp16():
    check_node(
        lambda: nodes.GroupNormChannelsLastNode(groups=32, act_type=pyvai.ActType.SILU),
        {"in0": (4000, 192)},
        sparse_group_norm(32, act="SILU"),
        params={"scale": (192,), "shift": (192,)},
        tol=FP16_IO,
        io="f16",
    )


def test_group_norm_channels_last_is_not_layer_norm():
    """Sensitivity: per-voxel (LayerNorm-like) statistics must miss the group statistics."""
    with pytest.raises(AssertionError):
        check_node(
            lambda: nodes.GroupNormChannelsLastNode(groups=4),
            {"in0": (500, 16)},
            lambda in0, scale, shift: F.group_norm(in0, 4, scale, shift, 1e-5),
            params={"scale": (16,), "shift": (16,)},
            tol=FP32,
        )


def test_group_norm_channels_last_rows_shuffled_within_groups_fail():
    """Sensitivity: the reference on a channel-shuffled input (statistics mixed across
    groups) must miss."""
    perm = torch.from_numpy(np.random.default_rng(0).permutation(32))
    with pytest.raises(AssertionError):
        check_node(
            lambda: nodes.GroupNormChannelsLastNode(groups=8),
            {"in0": lambda rng: rng.standard_normal((400, 32)) * np.arange(1, 33)},
            lambda in0, scale, shift: sparse_group_norm(8)(in0[:, perm], scale, shift)[
                :, torch.argsort(perm)
            ],
            params={"scale": (32,), "shift": (32,)},
            tol=FP32,
        )
