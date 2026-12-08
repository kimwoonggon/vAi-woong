import numpy as np
import pytest
import torch
from node_check import EXACT, check_node, u32

from pyvai import nodes

PAD = 0xFFFFFFFF


def gather(in0, index):
    """in0[index] on the first axis; an index past the rows gives a zero row."""
    padded = torch.cat([in0, torch.zeros_like(in0[:1])])
    return padded[index.clamp(max=in0.shape[0])]


def test_row_gather_upsample_map():
    # SparseUpsample: every fine voxel reads its coarse parent, so rows repeat.
    parent = np.random.default_rng(1).integers(0, 37, 300)
    check_node(
        nodes.RowGatherNode,
        {"in0": (37, 20), "index": u32(parent)},
        gather,
        tol=EXACT,
        alt_inputs={"in0": (5, 6), "index": u32([4, 0, 0, 3])},
    )


def test_row_gather_padded_windows_trailing_axes():
    # Window partition: [windows, slots] rows of a [T, 3, H, C] qkv, padded.
    rng = np.random.default_rng(2)
    index = rng.permutation(24).astype(np.int64)
    index = np.concatenate([index, [PAD] * 8]).reshape(4, 8)
    check_node(
        nodes.RowGatherNode,
        {"in0": (24, 3, 2, 5), "index": u32(index)},
        gather,
        tol=EXACT,
    )


def test_row_gather_odd_rows_fp16():
    # A 3-element row takes the scalar path; fp16 in, fp16 out is a copy.
    index = np.random.default_rng(3).integers(0, 50, 77)
    check_node(
        nodes.RowGatherNode,
        {"in0": (50, 3), "index": u32(index)},
        gather,
        tol=EXACT,
        io="f16",
        alt_inputs={"in0": (9, 2), "index": u32([8, PAD, 1])},
    )


def test_row_gather_shuffled_index_fails():
    """Sensitivity: the node fed a shuffled index must miss the reference."""
    index = np.arange(64)
    shuffled = np.random.default_rng(4).permutation(index)
    with pytest.raises(AssertionError):
        check_node(
            nodes.RowGatherNode,
            {"in0": (64, 8), "index": u32(shuffled)},
            lambda in0, index: in0[torch.arange(64)],
            tol=EXACT,
        )


def test_row_gather_past_the_dispatch_y_limit():
    # 70000 output rows: more than the 65535 workgroups a y dimension promises.
    index = np.random.default_rng(5).integers(0, 1000, 70000)
    check_node(
        nodes.RowGatherNode,
        {"in0": (1000, 4), "index": u32(index)},
        gather,
        tol=EXACT,
    )
