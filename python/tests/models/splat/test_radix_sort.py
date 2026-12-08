"""RadixSortNode against numpy's stable argsort of the 64-bit keys.

Duplicate keys are frequent on purpose, so the payloads check stability.
Must-fail checks: a descending order and an unstable (payload-descending) tie
order have to miss.
"""

import numpy as np
import pytest

import pyvai
from pyvai._pyvai import model_nodes

splat = model_nodes.splat


class Net(pyvai.NeuralNet):
    def __init__(self, key_bits):
        super().__init__(w_default_dtype=pyvai.Dtype.F32, o_default_dtype=pyvai.Dtype.F32)
        self.node = splat.RadixSortNode(key_bits=key_bits)
        for name in ("keys", "values", "count"):
            self.input(name) - name / self.node
        for name in ("sorted_keys", "sorted_values"):
            self.node / name - self.output(name)


def _keys(capacity, key_bits, rng, distinct=None):
    """uint64 keys below 2^key_bits; `distinct` draws them from a small set."""
    n = distinct or capacity
    full = (rng.integers(0, 2**32, n, dtype=np.uint64) << np.uint64(32)) | rng.integers(
        0, 2**32, n, dtype=np.uint64
    )
    pool = full >> np.uint64(64 - key_bits)
    return pool[rng.integers(0, distinct, capacity)] if distinct else pool


def _run(net, keys64, values, count):
    words = np.stack([keys64 & np.uint64(0xFFFFFFFF), keys64 >> np.uint64(32)], -1).astype(
        np.uint32
    )
    out = net(
        keys=pyvai.Tensor.from_u32(words),
        values=pyvai.Tensor.from_u32(values),
        count=pyvai.Tensor.from_u32(np.array([count, 0, 0, 0], np.uint32)),
    )
    got = out["sorted_keys"].to_u32().reshape(-1, 2).astype(np.uint64)
    return (got[:count, 0] | (got[:count, 1] << np.uint64(32))), out["sorted_values"].to_u32()[
        :count
    ]


def _want(keys64, values, count):
    order = np.argsort(keys64[:count], kind="stable")
    return keys64[:count][order], values[:count][order]


@pytest.mark.parametrize(
    "capacity, count, key_bits, distinct",
    [
        pytest.param(1, 1, 64, None, id="one"),
        pytest.param(1000, 1000, 8, 50, id="one_pass"),  # odd pass count: no ping-pong buffer
        pytest.param(5000, 4097, 9, 300, id="two_passes_two_blocks"),
        pytest.param(20000, 13000, 44, 2000, id="splat_keys"),  # 32 depth + 12 tile bits
        pytest.param(70000, 69999, 64, None, id="full_64"),
        pytest.param(
            3_000_000, 2_500_000, 44, 100000, id="many_blocks"
        ),  # 733 blocks, two scan levels
    ],
)
def test_radix_sort(capacity, count, key_bits, distinct):
    rng = np.random.default_rng(capacity)
    keys64 = _keys(capacity, key_bits, rng, distinct)
    values = rng.permutation(capacity).astype(np.uint32)
    want_keys, want_values = _want(keys64, values, count)
    net = Net(key_bits)
    for _ in range(2):  # the second forward replays the recording
        got_keys, got_values = _run(net, keys64, values, count)
        np.testing.assert_array_equal(got_keys, want_keys)
        np.testing.assert_array_equal(got_values, want_values)


def test_radix_sort_count_zero():
    rng = np.random.default_rng(0)
    keys64 = _keys(5000, 44, rng)
    got_keys, got_values = _run(Net(44), keys64, np.arange(5000, dtype=np.uint32), 0)
    assert got_keys.size == 0 and got_values.size == 0


def test_radix_sort_must_fail():
    rng = np.random.default_rng(1)
    capacity = 10000
    keys64 = _keys(capacity, 44, rng, distinct=500)
    values = np.arange(capacity, dtype=np.uint32)
    got_keys, got_values = _run(Net(44), keys64, values, capacity)
    want_keys, want_values = _want(keys64, values, capacity)
    np.testing.assert_array_equal(got_values, want_values)
    # Reversed order.
    with pytest.raises(AssertionError):
        np.testing.assert_array_equal(got_keys, want_keys[::-1])
    # Same keys, ties in the wrong order: unstable.
    unstable = np.lexsort((-values.astype(np.int64), keys64))
    with pytest.raises(AssertionError):
        np.testing.assert_array_equal(got_values, values[unstable])
