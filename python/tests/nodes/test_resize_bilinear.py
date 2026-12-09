import pytest
import torch.nn.functional as F
from node_check import FP32, check_node

from pyvai import nodes


@pytest.mark.parametrize(
    "shape, out_hw",
    [
        ((4, 8, 10), (16, 20)),  # x2
        ((3, 43, 58), (75, 101)),  # MoGe's head: up to the token-budget size
        ((2, 37, 29), (13, 11)),  # down (no antialiasing)
        ((1, 5, 5), (5, 5)),  # identity
    ],
)
def test_resize_bilinear(shape, out_hw):
    check_node(
        lambda: nodes.ResizeBilinearNode(out_h=out_hw[0], out_w=out_hw[1]),
        {"in0": shape},
        lambda in0: F.interpolate(in0[None], size=out_hw, mode="bilinear", align_corners=False)[0],
        tol=FP32,
    )
