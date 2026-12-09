"""AttentionNode against SDPA in float64: self and cross, odd token counts, GQA, a batch axis,
causal and Q's RoPE, FP32 and FP16.

The shapes are prefill-sized (32 tiles of 64 queries or more), the ones Apple runs on its
register-tiled kernel (attention-fa-apple); elsewhere they take the vendor's flash-attention
kernel. Token counts are not multiples of the kernels' 64-query and 32-key tiles, so every
case has a ragged query tile and key block.
"""

import platform

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from node_check import FP16_IO, TRANS, check_node

import pyvai
from pyvai import nodes

# vAi on an arm64 Mac runs on the Apple GPU (KosmicKrisp or MoltenVK).
ON_APPLE = platform.system() == "Darwin" and platform.machine() == "arm64"
TIERS = {"f32": TRANS, "f16": FP16_IO}


def rope_q(q, start, base=10000.0):
    """Half-split RoPE of q [..., T, Dh] at positions start, start + 1, ..."""
    half = q.shape[-1] // 2
    freq = base ** (-torch.arange(half, dtype=torch.float64) / half)
    angle = (start + torch.arange(q.shape[-2], dtype=torch.float64))[:, None] * freq[None, :]
    cos, sin = torch.cos(angle), torch.sin(angle)
    x1, x2 = q[..., :half], q[..., half:]
    return torch.cat([cos * x1 - sin * x2, sin * x1 + cos * x2], dim=-1)


def sdpa(causal=False, rope=False):
    """Reference: Q [..., Hq, Tq, D], K / V [..., Hkv, Tk, D] -> [..., Tq, Hq, D]; queries and
    keys align at their ends (query t sits at key Tk - Tq + t)."""

    def ref(Q, K, V):
        Hq, Tq, Hkv, Tk = Q.shape[-3], Q.shape[-2], K.shape[-3], K.shape[-2]
        if rope:
            Q = rope_q(Q, Tk - Tq)
        K = K.repeat_interleave(Hq // Hkv, dim=-3)
        V = V.repeat_interleave(Hq // Hkv, dim=-3)
        mask = None
        if causal:
            t = torch.arange(Tq)[:, None] + (Tk - Tq)
            mask = torch.arange(Tk)[None, :] <= t
        return F.scaled_dot_product_attention(Q, K, V, attn_mask=mask).transpose(-3, -2)

    return ref


def run(io, q_shape, kv_shape, ref, kernel=None, **node_args):
    """check_node() on one AttentionNode; on Apple, kernel is the path it must have taken."""
    made = []

    def make():
        made.append(nodes.AttentionNode(**node_args))
        return made[-1]

    check_node(
        make,
        {"Q": q_shape, "K": kv_shape, "V": kv_shape},
        ref,
        tol=TIERS[io],
        io=io,
    )
    if ON_APPLE and kernel:
        assert made[-1].kernel == kernel


@pytest.mark.parametrize("io", ["f32", "f16"])
def test_attention_self_odd_tokens(io):
    # 300 queries: 4 whole 64-query tiles and one of 44; 300 keys: 9 whole 32-key blocks and 12.
    H, T, D = 8, 300, 64
    run(io, (H, T, D), (H, T, D), sdpa(), "apple", num_q_heads=H, head_dim=D, causal=False)


@pytest.mark.parametrize("io", ["f32", "f16"])
def test_attention_cross_odd_tokens(io):
    H, Tq, Tk, D = 8, 257, 333, 64
    run(io, (H, Tq, D), (H, Tk, D), sdpa(), "apple", num_q_heads=H, head_dim=D, causal=False)


@pytest.mark.parametrize("io", ["f32", "f16"])
def test_attention_cross_fewer_keys(io):
    # Fewer keys than queries, and fewer than one block (19 keys).
    H, Tq, Tk, D = 16, 150, 19, 64
    run(io, (H, Tq, D), (H, Tk, D), sdpa(), "apple", num_q_heads=H, head_dim=D, causal=False)


@pytest.mark.parametrize("io", ["f32", "f16"])
def test_attention_gqa_batch(io):
    # Two sequences on a leading axis, 4 query heads a KV head.
    B, Hq, Hkv, Tq, Tk, D = 2, 8, 2, 130, 201, 64
    run(
        io,
        (B, Hq, Tq, D),
        (B, Hkv, Tk, D),
        sdpa(),
        "apple",
        num_q_heads=Hq,
        num_kv_heads=Hkv,
        head_dim=D,
        causal=False,
    )


@pytest.mark.parametrize("io", ["f32", "f16"])
def test_attention_head_dim_32(io):
    H, Tq, Tk, D = 8, 270, 301, 32
    run(io, (H, Tq, D), (H, Tk, D), sdpa(), "apple", num_q_heads=H, head_dim=D, causal=False)


@pytest.mark.parametrize("io", ["f32", "f16"])
def test_attention_causal(io):
    # Self (diagonal blocks masked per row) and cross with a key prefix (Tk > Tq).
    H, T, D = 16, 200, 64
    run(io, (H, T, D), (H, T, D), sdpa(causal=True), "apple", num_q_heads=H, head_dim=D)
    run(io, (H, T, D), (H, T + 77, D), sdpa(causal=True), "apple", num_q_heads=H, head_dim=D)


@pytest.mark.parametrize("io", ["f32", "f16"])
def test_attention_rope(io):
    # Q turned at positions Tk - Tq + t (Sequential), staged turned in shared memory.
    H, Tq, Tk, D = 16, 190, 230, 64
    run(
        io,
        (H, Tq, D),
        (H, Tk, D),
        sdpa(rope=True),
        "apple",
        num_q_heads=H,
        head_dim=D,
        causal=False,
        rope=pyvai.RopeConfig(base=10000.0),
    )


@pytest.mark.parametrize("io", ["f32", "f16"])
def test_attention_small_grid_keeps_scalar_kernel(io):
    # 4 tiles: too few for the register-tiled kernel without split-K; the scalar kernel's split-K.
    H, Tq, Tk, D = 4, 60, 500, 64
    run(io, (H, Tq, D), (H, Tk, D), sdpa(), "fa", num_q_heads=H, head_dim=D, causal=False)


@pytest.mark.parametrize("io", ["f32", "f16"])
def test_attention_head_dim_48_keeps_scalar_kernel(io):
    H, T, D = 8, 300, 48
    run(io, (H, T, D), (H, T, D), sdpa(), "fa", num_q_heads=H, head_dim=D, causal=False)


def test_attention_causal_reference_fails():
    """Sensitivity: the bidirectional node must miss the causal reference."""
    H, T, D = 8, 300, 64
    with pytest.raises(AssertionError):
        run("f32", (H, T, D), (H, T, D), sdpa(causal=True), num_q_heads=H, head_dim=D, causal=False)


def test_attention_last_key_dropped_fails():
    """Sensitivity: a reference without the last key (the ragged block's) must miss."""
    H, Tq, Tk, D = 8, 257, 333, 64

    def short(Q, K, V):
        return sdpa()(Q, K[..., :-1, :], V[..., :-1, :])

    with pytest.raises(AssertionError):
        run("f32", (H, Tq, D), (H, Tk, D), short, num_q_heads=H, head_dim=D, causal=False)


def test_attention_last_query_tile_checked():
    """Sensitivity: the last, partial query tile is compared (a wrong row there must miss)."""
    H, T, D = 8, 300, 64

    def off(Q, K, V):
        out = sdpa()(Q, K, V).clone()
        out[..., -1, :, :] += 1e-2
        return out

    with pytest.raises(AssertionError):
        run("f32", (H, T, D), (H, T, D), off, num_q_heads=H, head_dim=D, causal=False)
