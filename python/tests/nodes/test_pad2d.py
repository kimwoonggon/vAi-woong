import pytest
import torch.nn.functional as F
from node_check import EXACT, check_node

from pyvai import nodes


@pytest.mark.parametrize(
    "pads, mode, value",
    [
        ((1, 1, 1, 1), "replicate", 0.0),
        ((2, 0, 1, 3), "replicate", 0.0),
        ((1, 2, 3, 0), "constant", -0.5),
        ((-1, -1, -1, -1), "replicate", 0.0),  # a crop
        ((-1, 2, 1, -2), "constant", 0.0),  # crop one side, pad the other
    ],
)
def test_pad2d(pads, mode, value):
    top, bottom, left, right = pads

    def ref(in0):
        x = in0[None]
        crop = [max(-p, 0) for p in (top, bottom, left, right)]
        x = x[..., crop[0] : x.shape[-2] - crop[1], crop[2] : x.shape[-1] - crop[3]]
        pad = [max(p, 0) for p in (left, right, top, bottom)]
        x = F.pad(x, pad, mode=mode, value=value) if mode == "constant" else F.pad(x, pad, mode=mode)
        return x[0]

    check_node(
        lambda: nodes.Pad2dNode(top=top, bottom=bottom, left=left, right=right, mode=mode, value=value),
        {"in0": (3, 6, 7)},
        ref,
        tol=EXACT,
        alt_inputs={"in0": (3, 6, 7)},
    )
