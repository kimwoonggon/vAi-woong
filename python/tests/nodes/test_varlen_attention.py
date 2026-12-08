import numpy as np
import pytest
import torch
import torch.nn.functional as F
from node_check import FP16_IO, TRANS, check_node, u32

import pyvai
from pyvai import nodes


def voxels(seed, n, res):
    flat = np.random.default_rng(seed).choice(res**3, n, replace=False)
    return np.stack(np.unravel_index(flat, (res, res, res)), -1).astype(np.int32)


def trellis_partition(coords, window, shift):
    """TRELLIS calc_window_partition (batch 0): fwd indices and the non-empty seq_lens."""
    shifted = coords.astype(np.int64) + shift
    num = [-(-(m + 1) // window) for m in shifted.max(0)]
    offset = [num[1] * num[2], num[2], 1]
    key = ((shifted // window) * offset).sum(1)
    fwd = np.argsort(key, kind="stable")
    lens = np.bincount(key)
    return fwd, lens[lens != 0]


def windowed_attention(coords, window, shift):
    """Reference: TRELLIS's windowed self-attention, the windows from coords (no table)."""

    def ref(Q, K=None, V=None, sequences=None):
        if K is None:  # packed [T, 3, H, D]
            Q, K, V = Q.unbind(1)
        fwd, lens = trellis_partition(coords, window, shift)
        out = torch.empty_like(Q)
        start = 0
        for n in lens:
            rows = torch.from_numpy(fwd[start : start + n])
            q, k, v = (t[rows].transpose(0, 1) for t in (Q, K, V))  # [H, n, D]
            out[rows] = F.scaled_dot_product_attention(q, k, v).transpose(0, 1)
            start += n
        return out

    return ref


def test_sparse_windows_match_trellis():
    coords = voxels(0, 900, 20)
    for shift in ((0, 0, 0), (4, 4, 4)):
        table = pyvai.sparse_windows(coords, 8, shift)
        fwd, lens = trellis_partition(coords, 8, shift)
        S = len(lens)
        assert len(table) == S + 1 + len(coords)
        np.testing.assert_array_equal(np.diff(table[: S + 1]), lens)
        rows, start = table[S + 1 :], 0
        for n in lens:
            assert set(rows[start : start + n]) == set(fwd[start : start + n])
            start += n


def test_varlen_attention_shifted_windows():
    # 1500 voxels in 16^3, window 8 shifted by 4: sets of up to ~180 tokens, so
    # several 64-query blocks and 32-key tiles, and ragged tails of both.
    coords = voxels(1, 1500, 16)
    T, H, D = len(coords), 3, 64
    check_node(
        lambda: nodes.VarlenAttentionNode(num_heads=H, head_dim=D),
        {
            "Q": (T, H, D),
            "K": (T, H, D),
            "V": (T, H, D),
            "sequences": u32(pyvai.sparse_windows(coords, 8, (4, 4, 4))),
        },
        windowed_attention(coords, 8, (4, 4, 4)),
        tol=TRANS,
    )


def test_varlen_attention_packed_fp16():
    coords = voxels(2, 700, 12)
    T, H, D = len(coords), 4, 32
    check_node(
        lambda: nodes.VarlenAttentionNode(num_heads=H, head_dim=D, packed_qkv=True),
        {"Q": (T, 3, H, D), "sequences": u32(pyvai.sparse_windows(coords, 4))},
        windowed_attention(coords, 4, (0, 0, 0)),
        tol=FP16_IO,
        io="f16",
    )


def test_varlen_attention_head_dim_128():
    coords = voxels(3, 300, 10)
    T, H, D = len(coords), 2, 128
    check_node(
        lambda: nodes.VarlenAttentionNode(num_heads=H, head_dim=D),
        {
            "Q": (T, H, D),
            "K": (T, H, D),
            "V": (T, H, D),
            "sequences": u32(pyvai.sparse_windows(coords, 8, (4, 4, 4))),
        },
        windowed_attention(coords, 8, (4, 4, 4)),
        tol=TRANS,
    )


def test_varlen_attention_one_lane_per_query():
    # head_dim 12 does not split into 8-float halves: one thread per query.
    coords = voxels(7, 400, 12)
    T, H, D = len(coords), 3, 12
    check_node(
        lambda: nodes.VarlenAttentionNode(num_heads=H, head_dim=D, scale=0.5),
        {
            "Q": (T, H, D),
            "K": (T, H, D),
            "V": (T, H, D),
            "sequences": u32(pyvai.sparse_windows(coords, 4, (2, 2, 2))),
        },
        lambda Q, K, V, sequences: windowed_attention(coords, 4, (2, 2, 2))(Q * 0.5 * D**0.5, K, V),
        tol=TRANS,
    )


def test_varlen_attention_unshifted_reference_fails():
    """Sensitivity: the node on shifted windows must miss the unshifted reference."""
    coords = voxels(4, 600, 16)
    T, H, D = len(coords), 2, 16
    with pytest.raises(AssertionError):
        check_node(
            lambda: nodes.VarlenAttentionNode(num_heads=H, head_dim=D),
            {
                "Q": (T, H, D),
                "K": (T, H, D),
                "V": (T, H, D),
                "sequences": u32(pyvai.sparse_windows(coords, 8, (4, 4, 4))),
            },
            windowed_attention(coords, 8, (0, 0, 0)),
            tol=TRANS,
        )


def test_varlen_attention_shuffled_table_fails():
    """Sensitivity: token rows shuffled across the sets of the table must miss."""
    coords = voxels(5, 600, 16)
    T, H, D = len(coords), 2, 16
    table = pyvai.sparse_windows(coords, 8)
    S = len(table) - 1 - T
    table[S + 1 :] = np.random.default_rng(6).permutation(table[S + 1 :])
    with pytest.raises(AssertionError):
        check_node(
            lambda: nodes.VarlenAttentionNode(num_heads=H, head_dim=D),
            {"Q": (T, H, D), "K": (T, H, D), "V": (T, H, D), "sequences": u32(table)},
            windowed_attention(coords, 8, (0, 0, 0)),
            tol=TRANS,
        )
