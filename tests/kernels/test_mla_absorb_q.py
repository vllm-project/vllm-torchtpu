# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""`absorb_q` vs the head-major batched matmul it replaces."""

from unittest import mock

import jax
import jax.export
import jax.numpy as jnp
import numpy as np
import pytest
from jax._src.pallas.mosaic import tpu_info
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.mla.absorb_q import (
    HEAD_TAIL_LANES,
    MIN_TOKENS,
    _absorb_q_impl,
    absorb_q,
    absorb_q_full,
    absorb_q_head,
    absorb_q_rope,
    head_block_tokens,
)


def _bits16(x: jax.Array) -> np.ndarray:
    return np.asarray(jax.lax.bitcast_convert_type(x, jnp.uint16))


def _bits32(x: jax.Array) -> np.ndarray:
    return np.asarray(x).view(np.uint32)


@pytest.mark.tpu_test
@pytest.mark.parametrize("tokens", [4, 200, 256, 300, 4096])
def test_matches_head_major_bmm(tokens):
    """Decode sizes take XLA's einsum and prefill sizes the kernel (with a
    partial last block at 300); both equal the bmm the call site ran."""
    heads, nope, rank = 64, 192, 512
    k1, k2 = jax.random.split(jax.random.key(tokens))
    q_nope = jax.random.normal(k1, (tokens, heads, nope)).astype(jnp.bfloat16)
    w = (jax.random.normal(k2, (heads, nope, rank)) * 0.05).astype(jnp.bfloat16)
    bmm = jnp.matmul(jnp.swapaxes(q_nope, 0, 1), w, preferred_element_type=jnp.float32)
    want = jnp.swapaxes(bmm, 0, 1).astype(q_nope.dtype)
    np.testing.assert_array_equal(
        np.asarray(absorb_q(q_nope, w), np.float32), np.asarray(want, np.float32)
    )


@pytest.mark.tpu_test
@pytest.mark.parametrize("tokens", [256, 300, 4096])
def test_head_input_matches_slice(tokens):
    """`absorb_q_head` of the q projection's 2-D output equals `absorb_q` of
    its q_nope slice bit for bit, and returns each head's last 128 lanes."""
    heads, nope, rope, rank = 32, 192, 64, 512
    k1, k2 = jax.random.split(jax.random.key(tokens))
    q = jax.random.normal(k1, (tokens, heads, nope + rope)).astype(jnp.bfloat16)
    w = (jax.random.normal(k2, (heads, nope, rank)) * 0.05).astype(jnp.bfloat16)
    out, tail = absorb_q_head(q.reshape(tokens, -1), w)
    np.testing.assert_array_equal(
        np.asarray(out, np.float32),
        np.asarray(absorb_q(q[..., :nope], w), np.float32),
    )
    np.testing.assert_array_equal(
        np.asarray(tail, np.float32), np.asarray(q[..., 128:], np.float32)
    )


@pytest.mark.parametrize(("heads", "block"), [(32, 256), (64, 128)])
def test_head_kernel_block_follows_the_head_count(monkeypatch, heads, block):
    """In interpret mode on the host: 256 tokens per grid step at 32 heads and
    128 at 64 (256 x 64 head rows overflow VMEM beside W_UK), with a partial
    last block at 300 tokens; the outputs equal the per-head matmul and the
    raw q tail lanes. f32, since the host's dot takes no bf16 x bf16 = f32."""
    grids = []
    pallas_call = pl.pallas_call

    def interpreted(*args, **kwargs):
        grids.append(kwargs["grid"])
        return pallas_call(*args, **kwargs, interpret=pltpu.InterpretParams())

    monkeypatch.setattr(pl, "pallas_call", interpreted)
    monkeypatch.setattr(
        pltpu,
        "get_tpu_info",
        lambda: pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1),
    )
    tokens, nope, rope, rank = 300, 192, 64, 128
    k1, k2 = jax.random.split(jax.random.key(heads))
    q = jax.random.normal(k1, (tokens, heads, nope + rope))
    w = jax.random.normal(k2, (heads, nope, rank)) * 0.05
    out, pe = absorb_q_head(q.reshape(tokens, -1), w)
    assert grids == [(-(-tokens // block),)]
    want = jnp.einsum(
        "thd,hdr->thr", q[:, :, :nope], w, precision=jax.lax.Precision.HIGHEST
    )
    np.testing.assert_allclose(np.asarray(out), np.asarray(want), rtol=1e-5, atol=1e-5)
    tail = q[:, :, -HEAD_TAIL_LANES:]
    np.testing.assert_array_equal(np.asarray(pe), np.asarray(tail))


@pytest.mark.parametrize(
    ("heads", "tokens", "want"),
    [(32, 4096, 256), (64, 4096, 128), (16, 4096, 512), (64, 100, 100)],
)
def test_head_block_is_the_largest_that_fits_vmem(heads, tokens, want):
    """bf16, nope 192 + rope 64, rank 512, in 56 MiB: 256 tokens at 64 heads
    need more (measured 75.8 MiB), 128 fit."""
    vmem = 56 * 1024 * 1024
    assert head_block_tokens(tokens, heads, 256, 192, 512, 2, vmem, 8) == want


def test_head_block_refuses_a_head_count_with_no_room():
    with pytest.raises(ValueError, match="under 8"):
        head_block_tokens(4096, 1024, 256, 192, 512, 2, 56 * 1024 * 1024, 8)


def _rope_case(tokens, heads, dtype, rank=512):
    """q [T, H * 256] (nope 192 | NeoX rope 64 per head), W_UK, and a real rope
    table: the bf16 cache rows (cos | sin) and `mla_q_rope_table` of them,
    flattened to [T, 256] (C lanes, then S lanes)."""
    head_dim, nope, rope = 256, 192, 64
    k1, k2, k3 = jax.random.split(jax.random.key(tokens + heads), 3)
    q = jax.random.normal(k1, (tokens, heads * head_dim)).astype(dtype)
    w = (jax.random.normal(k2, (heads, nope, rank)) * 0.05).astype(dtype)
    pos = jax.random.randint(k3, (tokens,), 0, 1 << 20)
    inv = 1.0 / (8e6 ** (jnp.arange(0, rope, 2) / rope))
    ang = pos[:, None].astype(jnp.float32) * inv[None, :]
    cos = jnp.cos(ang).astype(jnp.bfloat16)
    sin = jnp.sin(ang).astype(jnp.bfloat16)
    c = jnp.concatenate([cos] * 4, -1).astype(jnp.float32)
    s = jnp.concatenate([-sin, sin, -sin, sin], -1).astype(jnp.float32)
    return q, w, cos.astype(dtype), sin.astype(dtype), jnp.concatenate([c, s], -1)


def _xla_rope(q, heads, cos, sin):
    """The wrapper's q rope as XLA runs it (`rope_reference` in
    test_mla_decode_prologue.py): o1 = x1*cos - x2*sin, o2 = x2*cos + x1*sin in
    q's dtype on each head's last 64 lanes, concatenated."""
    x = q.reshape(q.shape[0], heads, -1)[..., -64:]
    x1, x2 = x[..., :32], x[..., 32:]
    cos, sin = cos[:, None], sin[:, None]
    return jnp.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], -1)


@pytest.mark.tpu_test
@pytest.mark.parametrize("heads", [32, 64])
@pytest.mark.parametrize("tokens", [256, 300, 4096])
def test_rope_matches_slice_and_xla_rope(tokens, heads):
    """`absorb_q_rope` on the q_b output gives absorb_q's bits on the nope
    slice and XLA's bf16 rope bits on the rope slice (what the DCP-1 wrapper
    ran before), with a partial last block at 300."""
    q, w, cos, sin, tab = _rope_case(tokens, heads, jnp.bfloat16)
    absorbed, q_pe = absorb_q_rope(q, w, tab)
    q_nope = q.reshape(tokens, heads, 256)[..., :192]
    np.testing.assert_array_equal(
        _bits16(absorbed), _bits16(jax.jit(absorb_q)(q_nope, w))
    )
    np.testing.assert_array_equal(
        _bits16(q_pe), _bits16(jax.jit(_xla_rope, static_argnums=1)(q, heads, cos, sin))
    )


@pytest.mark.tpu_test
def test_rope_positive_control_single_rounding_differs():
    """The bitwise check above can fail: rounding the f32 sum once (excess
    precision) instead of each product moves q_pe bits."""
    from vllm_torchtpu.kernels.mla import absorb_q as module

    def rope_pair_f32(a, b, c, s):
        lanes = a.shape[-1]
        rope, half = lanes // 2, lanes // 4
        lane = jax.lax.broadcasted_iota(jnp.int32, a.shape, 1)
        lo = lane < rope
        x = jnp.where(lo, pltpu.roll(a.astype(jnp.float32), rope, 1), b)
        x = x.astype(jnp.float32)
        rot = jnp.where(
            lane % rope < half,
            pltpu.roll(x, lanes - half, 1),
            pltpu.roll(x, half, 1),
        )
        r = x * c + rot * s
        return (
            jnp.where(lo, r, 0.0).astype(a.dtype),
            jnp.where(lo, pltpu.roll(r, rope, 1), 0.0).astype(a.dtype),
        )

    tokens, heads = 4096, 64
    q, w, cos, sin, tab = _rope_case(tokens, heads, jnp.bfloat16)
    with mock.patch.object(module, "_rope_pair", rope_pair_f32):
        _, q_pe = absorb_q_rope(q, w, tab)
    want = _bits16(jax.jit(_xla_rope, static_argnums=1)(q, heads, cos, sin))
    assert (_bits16(q_pe) != want).any()


@pytest.mark.parametrize(("heads", "block"), [(32, 256), (64, 128)])
def test_rope_kernel_on_host(monkeypatch, heads, block):
    """In interpret mode on the host (f32: the host's dot takes no bf16 x bf16
    = f32): absorb_q_head's token block, the per-head matmul, and the NeoX rope
    of each head's last 64 lanes, with a partial last block at 300 tokens."""
    grids = []
    pallas_call = pl.pallas_call

    def interpreted(*args, **kwargs):
        grids.append(kwargs["grid"])
        return pallas_call(*args, **kwargs, interpret=pltpu.InterpretParams())

    monkeypatch.setattr(pl, "pallas_call", interpreted)
    monkeypatch.setattr(
        pltpu,
        "get_tpu_info",
        lambda: pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1),
    )
    tokens = 300
    q, w, cos, sin, tab = _rope_case(tokens, heads, jnp.float32, rank=128)
    absorbed, q_pe = absorb_q_rope(q, w, tab)
    assert grids == [(-(-tokens // block),)]
    q_nope = q.reshape(tokens, heads, 256)[..., :192]
    want = jnp.einsum("thd,hdr->thr", q_nope, w, precision=jax.lax.Precision.HIGHEST)
    np.testing.assert_allclose(
        np.asarray(absorbed), np.asarray(want), rtol=1e-5, atol=1e-5
    )
    np.testing.assert_allclose(
        np.asarray(q_pe),
        np.asarray(_xla_rope(q, heads, cos, sin)),
        rtol=1e-6,
        atol=1e-6,
    )


@pytest.mark.parametrize(
    ("heads", "table_lanes"), [(4, 128), (3, 256)], ids=["table", "odd_heads"]
)
def test_rope_rejects_unsupported_shapes(heads, table_lanes):
    q = jnp.zeros((256, heads * 256), jnp.float32)
    w = jnp.zeros((heads, 192, 512), jnp.float32)
    with pytest.raises(ValueError):
        absorb_q_rope(q, w, jnp.zeros((256, table_lanes), jnp.float32))


def _full_q_case(tokens, heads, dtype, rank=512):
    head_dim, nope = 256, 192
    k1, k2 = jax.random.split(jax.random.key(tokens + heads))
    q = jax.random.normal(k1, (tokens, heads * head_dim)).astype(dtype)
    w = (jax.random.normal(k2, (heads, nope, rank)) * 0.05).astype(dtype)
    q_nope = q.reshape(tokens, heads, head_dim)[..., :nope]
    return q, q_nope, w


@pytest.mark.tpu_test
@pytest.mark.parametrize("heads", [32, 64])
@pytest.mark.parametrize("tokens", [4, 256, 300, 4096])
def test_full_q_matches_sliced(tokens, heads):
    """TPU_MLA_ABSORB_FULL_Q: the kernel on the q_b output [T, H * 256] gives
    the same bits as absorb_q on its [T, H, :192] slice (the control path),
    and its second output is exactly the raw head's last 128 lanes (what the
    prologue kernel read from the [T, H, 256] view), including a partial last
    block (300) and the einsum below MIN_TOKENS (4). 32 heads is the prefill
    twin's rank, 64 the served rank's."""
    q, q_nope, w = _full_q_case(tokens, heads, jnp.bfloat16)
    absorbed, tail = absorb_q_full(q, w)
    np.testing.assert_array_equal(
        np.asarray(absorbed, np.float32), np.asarray(absorb_q(q_nope, w), np.float32)
    )
    np.testing.assert_array_equal(
        np.asarray(tail, np.float32),
        np.asarray(q.reshape(tokens, heads, 256)[..., 128:], np.float32),
    )


@pytest.mark.parametrize(("heads", "block"), [(32, 256), (64, 128)])
def test_full_q_is_the_vmem_sized_head_kernel(monkeypatch, heads, block):
    """In interpret mode on the host: from MIN_TOKENS on, absorb_q_full runs
    absorb_q_head's kernel with its VMEM-sized token block (256 tokens at 32
    heads, 128 at 64, as `test_head_kernel_block_follows_the_head_count`),
    so its outputs are absorb_q_head's bit for bit; they equal the per-head
    matmul and the raw head's last 128 lanes. f32, rank 128 (the host's dot
    takes no bf16 x bf16 = f32)."""
    grids = []
    pallas_call = pl.pallas_call

    def interpreted(*args, **kwargs):
        grids.append(kwargs["grid"])
        return pallas_call(*args, **kwargs, interpret=pltpu.InterpretParams())

    monkeypatch.setattr(pl, "pallas_call", interpreted)
    monkeypatch.setattr(
        pltpu,
        "get_tpu_info",
        lambda: pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1),
    )
    tokens = 300
    q, q_nope, w = _full_q_case(tokens, heads, jnp.float32, rank=128)
    absorbed, tail = absorb_q_full(q, w)
    head_out, head_tail = absorb_q_head(q, w)
    assert grids == [(-(-tokens // block),)] * 2
    np.testing.assert_array_equal(np.asarray(absorbed), np.asarray(head_out))
    np.testing.assert_array_equal(np.asarray(tail), np.asarray(head_tail))
    want = jnp.einsum("thd,hdr->thr", q_nope, w, precision=jax.lax.Precision.HIGHEST)
    np.testing.assert_allclose(
        np.asarray(absorbed), np.asarray(want), rtol=1e-5, atol=1e-5
    )
    np.testing.assert_array_equal(
        np.asarray(tail),
        np.asarray(q.reshape(tokens, heads, 256)[..., -HEAD_TAIL_LANES:]),
    )


def test_full_q_below_min_tokens_is_the_einsum():
    """Below MIN_TOKENS (no Pallas call, so it runs on the host as is): the
    einsum on the per-head view, as absorb_q there, and the raw tail lanes."""
    tokens = MIN_TOKENS - 56
    q, q_nope, w = _full_q_case(tokens, 8, jnp.float32, rank=128)
    absorbed, tail = absorb_q_full(q, w)
    np.testing.assert_array_equal(np.asarray(absorbed), np.asarray(absorb_q(q_nope, w)))
    np.testing.assert_array_equal(
        np.asarray(tail), np.asarray(q.reshape(tokens, 8, 256)[..., 128:])
    )


def test_full_q_rejects_unaligned_head():
    q = jnp.zeros((256, 4 * 200), jnp.float32)
    w = jnp.zeros((4, 192, 512), jnp.float32)
    with pytest.raises(ValueError):
        absorb_q_full(q, w)


def test_can_use_fused_qb_absorb_gates(monkeypatch):
    from vllm_torchtpu.kernels.mla.absorb_q import can_use_fused_qb_absorb

    f8 = jnp.float8_e4m3fn
    q_q = jax.ShapeDtypeStruct((512, 1536), f8)
    q_s = jax.ShapeDtypeStruct((512, 1), jnp.float32)
    w_qb = jax.ShapeDtypeStruct((1536, 64 * 256), f8)
    s_qb = jax.ShapeDtypeStruct((64 * 256,), jnp.float32)
    w_uk = jax.ShapeDtypeStruct((64, 192, 512), jnp.bfloat16)

    # Without TPU info on a CPU host, returns False cleanly instead of raising.
    assert not can_use_fused_qb_absorb(q_q, q_s, w_qb, s_qb, w_uk)

    monkeypatch.setattr(
        pltpu,
        "get_tpu_info",
        lambda: pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1),
    )
    assert can_use_fused_qb_absorb(q_q, q_s, w_qb, s_qb, w_uk)
    # Non-128 token count rejected
    assert not can_use_fused_qb_absorb(
        jax.ShapeDtypeStruct((300, 1536), f8),
        jax.ShapeDtypeStruct((300, 1), jnp.float32),
        w_qb,
        s_qb,
        w_uk,
    )
    # Heads not a multiple of 8 rejected
    assert not can_use_fused_qb_absorb(
        q_q,
        q_s,
        jax.ShapeDtypeStruct((1536, 12 * 256), f8),
        jax.ShapeDtypeStruct((12 * 256,), jnp.float32),
        jax.ShapeDtypeStruct((12, 192, 512), jnp.bfloat16),
    )
    # Oversized VMEM block rejected
    assert not can_use_fused_qb_absorb(
        jax.ShapeDtypeStruct((512, 32768), f8),
        q_s,
        jax.ShapeDtypeStruct((32768, 64 * 512), f8),
        jax.ShapeDtypeStruct((64 * 512,), jnp.float32),
        jax.ShapeDtypeStruct((64, 384, 4096), jnp.bfloat16),
    )


@pytest.mark.parametrize(("tokens", "want_block_t"), [(384, 128), (512, 256)])
def test_fused_qb_absorb_matches_prequant_and_head_bit_for_bit(
    monkeypatch, tokens, want_block_t
):
    from vllm_torchtpu.kernels.mla.absorb_q import fused_qb_absorb
    from vllm_torchtpu.kernels.quantized_matmul.util import (
        quantize_tensor,
        xla_prequantized_matmul,
    )

    grids = []
    pallas_call = pl.pallas_call

    def interpreted(*args, **kwargs):
        grids.append(kwargs["grid"])
        return pallas_call(
            *args,
            **kwargs,
            interpret=pltpu.InterpretParams(detect_races=True),
        )

    monkeypatch.setattr(pl, "pallas_call", interpreted)
    monkeypatch.setattr(
        pltpu,
        "get_tpu_info",
        lambda: pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1),
    )

    heads, k_dim, head_dim, nope, rank = 16, 256, 256, 192, 256
    ks = jax.random.split(jax.random.key(tokens), 4)
    q_c = jax.random.normal(ks[0], (tokens, k_dim), dtype=jnp.bfloat16)
    q_q, q_s = quantize_tensor(q_c, jnp.float8_e4m3fn)
    w_qb_f32 = jax.random.normal(ks[1], (k_dim, heads * head_dim)) * 0.05
    w_qb, s_qb = quantize_tensor(w_qb_f32, jnp.float8_e4m3fn, dim=0)
    s_qb = s_qb.reshape(-1)
    w_uk = (jax.random.normal(ks[2], (heads, nope, rank)) * 0.05).astype(jnp.bfloat16)

    got_nope, got_pe = fused_qb_absorb(q_q, q_s, w_qb, s_qb, w_uk)
    assert grids == [(heads // 8, tokens // want_block_t)]

    q_proj = xla_prequantized_matmul(q_q, q_s, w_qb, s_qb, jnp.bfloat16)
    want_nope, want_pe = absorb_q_head(q_proj, w_uk)
    np.testing.assert_array_equal(
        np.asarray(got_nope).view(np.uint16), np.asarray(want_nope).view(np.uint16)
    )
    np.testing.assert_array_equal(
        np.asarray(got_pe).view(np.uint16), np.asarray(want_pe).view(np.uint16)
    )


def _fused_qb_case(tokens, heads=16, k_dim=256, rank=256):
    from vllm_torchtpu.kernels.quantized_matmul.util import quantize_tensor

    head_dim, nope = 256, 192
    ks = jax.random.split(jax.random.key(tokens), 3)
    q_c = jax.random.normal(ks[0], (tokens, k_dim), dtype=jnp.bfloat16)
    q_q, q_s = quantize_tensor(q_c, jnp.float8_e4m3fn)
    w_qb_f32 = jax.random.normal(ks[1], (k_dim, heads * head_dim)) * 0.05
    w_qb, s_qb = quantize_tensor(w_qb_f32, jnp.float8_e4m3fn, dim=0)
    w_uk = (jax.random.normal(ks[2], (heads, nope, rank)) * 0.05).astype(jnp.bfloat16)
    tab = _rope_case(tokens, heads, jnp.bfloat16)[4]
    return q_q, q_s, w_qb, s_qb.reshape(-1), w_uk, tab


@pytest.mark.parametrize("resident", [True, False])
@pytest.mark.parametrize("tokens", [384, 512, 1536])
def test_fused_qb_absorb_rope_matches_absorb_q_rope(monkeypatch, tokens, resident):
    """In interpret mode on the host: fused_qb_absorb with a rope table gives
    absorb_q_rope's bits on the XLA q_b output (both outputs), q never
    leaving the kernel. 384 tokens run 128-token blocks, 512 one block and
    1536 three, with the token operands VMEM-resident (each block slicing its
    rows) or blocked by token."""
    from vllm_torchtpu.kernels.mla import absorb_q as module
    from vllm_torchtpu.kernels.mla.absorb_q import fused_qb_absorb
    from vllm_torchtpu.kernels.quantized_matmul.util import xla_prequantized_matmul

    monkeypatch.setattr(
        pltpu,
        "get_tpu_info",
        lambda: pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1),
    )
    plan = module._fused_qb_rope_plan
    monkeypatch.setattr(
        module,
        "_fused_qb_rope_plan",
        lambda *a: (plan(*a)[0], resident),
    )
    q_q, q_s, w_qb, s_qb, w_uk, tab = _fused_qb_case(tokens)
    got = fused_qb_absorb(q_q, q_s, w_qb, s_qb, w_uk, rope_tab=tab, interpret=True)
    q_proj = xla_prequantized_matmul(q_q, q_s, w_qb, s_qb, jnp.bfloat16)
    pallas_call = pl.pallas_call
    monkeypatch.setattr(
        pl,
        "pallas_call",
        lambda *a, **k: pallas_call(*a, **k, interpret=pltpu.InterpretParams()),
    )
    want = absorb_q_rope(q_proj, w_uk, tab)
    for g, w in zip(got, want, strict=True):
        assert g.shape == w.shape
        np.testing.assert_array_equal(_bits16(g), _bits16(w))


@pytest.mark.tpu_test
@pytest.mark.parametrize("tokens", [256, 512, 4096])
def test_fused_qb_absorb_rope_matches_base_path_on_tpu(tokens):
    """On TPU: fused_qb_absorb with a rope table gives the base DCP-1 path's
    bits: XLA's q_b, absorb_q on the [..., :192] view and XLA's bf16 rope."""
    from vllm_torchtpu.kernels.mla.absorb_q import fused_qb_absorb
    from vllm_torchtpu.kernels.quantized_matmul.util import xla_prequantized_matmul

    heads = 64
    q_q, q_s, w_qb, s_qb, w_uk, _ = _fused_qb_case(tokens, heads, 2048, 512)
    _, _, cos, sin, tab = _rope_case(tokens, heads, jnp.bfloat16)
    absorbed, q_pe = fused_qb_absorb(q_q, q_s, w_qb, s_qb, w_uk, rope_tab=tab)
    q = jax.jit(xla_prequantized_matmul)(q_q, q_s, w_qb, s_qb)
    q_nope = q.reshape(tokens, heads, 256)[..., :192]
    np.testing.assert_array_equal(
        _bits16(absorbed), _bits16(jax.jit(absorb_q)(q_nope, w_uk))
    )
    np.testing.assert_array_equal(
        _bits16(q_pe), _bits16(jax.jit(_xla_rope, static_argnums=1)(q, heads, cos, sin))
    )


@pytest.mark.parametrize(
    ("tokens", "plan"),
    [
        (384, (128, True)),
        (2560, (512, True)),
        (4096, (512, True)),
        (8192, (256, True)),
        (16384, (512, False)),
    ],
)
def test_fused_qb_rope_plan(tokens, plan):
    """GLM-5.2's q path (q_lora 2048, 64 heads x 256, rank 512) in 7/8 of a
    64 MiB VMEM: 512-token blocks with the token operands resident through
    4096 tokens, smaller blocks before giving residency up, and blocked
    token operands when even 128-token blocks leave no room for them."""
    from vllm_torchtpu.kernels.mla.absorb_q import _fused_qb_rope_plan

    vmem_limit = 64 * 1024 * 1024 * 7 // 8
    assert _fused_qb_rope_plan(tokens, 2048, 256, 192, 512, vmem_limit) == plan


def test_fused_qb_absorb_rope_refuses_flat_out():
    q_q, q_s, w_qb, s_qb, w_uk, tab = _fused_qb_case(128)
    from vllm_torchtpu.kernels.mla.absorb_q import fused_qb_absorb

    with pytest.raises(ValueError):
        fused_qb_absorb(q_q, q_s, w_qb, s_qb, w_uk, flat_out=True, rope_tab=tab)


@pytest.mark.parametrize("tokens", [384, 512, 2048, 4096])
def test_fused_qb_absorb_lowers_on_tpu7x(monkeypatch, tokens):
    from jax._src.pallas.mosaic import tpu_info

    from vllm_torchtpu.kernels.mla.absorb_q import fused_qb_absorb

    kind = jax.devices()[0].device_kind
    if tpu_info.chip_version_from_device_kind(kind) is None:
        monkeypatch.setitem(
            tpu_info.registry,
            kind,
            lambda: tpu_info.get_tpu_info_for_chip(tpu_info.ChipVersion.TPU_7X, 1),
        )
    tpu_info.get_tpu_info.cache_clear()
    try:
        f8 = jnp.float8_e4m3fn
        args = (
            jax.ShapeDtypeStruct((tokens, 1536), f8),
            jax.ShapeDtypeStruct((tokens, 1), jnp.float32),
            jax.ShapeDtypeStruct((1536, 64 * 256), f8),
            jax.ShapeDtypeStruct((64 * 256,), jnp.float32),
            jax.ShapeDtypeStruct((64, 192, 512), jnp.bfloat16),
        )
        mlir = (
            jax.jit(fused_qb_absorb)
            .trace(*args)
            .lower(lowering_platforms=("tpu",))
            .as_text()
        )
        assert "tpu.custom_call" in mlir or "custom_call" in mlir
    finally:
        tpu_info.get_tpu_info.cache_clear()


@pytest.mark.tpu_test
@pytest.mark.parametrize("tokens", [4, 200, 256, 300, 4096])
def test_flat_2d_matches_3d_bit_for_bit(tokens):
    """Flat 2D `[T, H * 256]` q matches 3D `[T, H, 192]` bit-for-bit and ignores
    the trailing `q_pe` lanes (`192:256`)."""
    heads, nope, stride, rank = 64, 192, 256, 512
    k1, k2 = jax.random.split(jax.random.key(1000 + tokens))
    q_raw = jax.random.normal(k1, (tokens, heads, stride)).astype(jnp.bfloat16)
    w = (jax.random.normal(k2, (heads, nope, rank)) * 0.05).astype(jnp.bfloat16)
    want = absorb_q(q_raw[:, :, :nope], w)
    got = absorb_q(q_raw.reshape(tokens, heads * stride), w)
    np.testing.assert_array_equal(_bits16(got), _bits16(want))

    q_poison = q_raw.at[:, :, nope:].set(jnp.nan).reshape(tokens, heads * stride)
    np.testing.assert_array_equal(_bits16(absorb_q(q_poison, w)), _bits16(want))


@pytest.mark.parametrize("tokens", [256, 272, 300])
def test_flat_2d_cpu_interpret_and_poison(tokens):
    """CPU Pallas interpret check: `_kernel_flat` matches `_kernel` to 0 ULP,
    ignores poisoned `q_pe` lanes (`192:256`), and propagates `q_nope` NaNs."""
    heads, nope, stride, rank = 16, 192, 256, 512
    rng = np.random.default_rng(2000 + tokens)
    q_raw = jnp.asarray(
        rng.normal(size=(tokens, heads, stride)).astype(np.float32), jnp.bfloat16
    )
    w = jnp.asarray(
        (rng.normal(size=(heads, nope, rank)) * 0.05).astype(np.float32), jnp.bfloat16
    )
    ref = _absorb_q_impl(q_raw[:, :, :nope], w, interpret=True)
    got = _absorb_q_impl(q_raw.reshape(tokens, heads * stride), w, interpret=True)
    np.testing.assert_array_equal(_bits16(got), _bits16(ref))

    q_poison_pe = q_raw.at[:, :, nope:].set(jnp.nan).reshape(tokens, heads * stride)
    got_poison = _absorb_q_impl(q_poison_pe, w, interpret=True)
    np.testing.assert_array_equal(_bits16(got_poison), _bits16(ref))

    # Positive control: NaN in q_nope lanes [0:192] must reach every output head.
    q_poison_nope = q_raw.at[:, :, :nope].set(jnp.nan).reshape(tokens, heads * stride)
    got_bad = _absorb_q_impl(q_poison_nope, w, interpret=True)
    assert np.isnan(np.asarray(got_bad, np.float32)).all()


@pytest.mark.parametrize("tokens", [4, 200])
def test_flat_2d_decode_fallback_cpu(tokens):
    """Below `MIN_TOKENS`, 2D `q_nope` reshapes + slices onto the exact einsum."""
    heads, nope, stride, rank = 16, 192, 256, 512
    rng = np.random.default_rng(3000 + tokens)
    q_raw = jnp.asarray(rng.normal(size=(tokens, heads, stride)).astype(np.float32))
    w = jnp.asarray((rng.normal(size=(heads, nope, rank)) * 0.05).astype(np.float32))
    ref = _absorb_q_impl(q_raw[:, :, :nope], w, interpret=True)
    got = _absorb_q_impl(q_raw.reshape(tokens, heads * stride), w, interpret=True)
    np.testing.assert_array_equal(_bits32(got), _bits32(ref))


def test_flat_2d_validation():
    w = jnp.zeros((8, 192, 512), dtype=jnp.bfloat16)
    with pytest.raises(ValueError, match="divisible by heads"):
        absorb_q(jnp.zeros((256, 8 * 256 + 1), dtype=jnp.bfloat16), w)
    with pytest.raises(ValueError, match="head_stride"):
        absorb_q(jnp.zeros((256, 8 * 128), dtype=jnp.bfloat16), w)
    with pytest.raises(ValueError, match="incompatible"):
        absorb_q(jnp.zeros((256, 8, 128), dtype=jnp.bfloat16), w)
    with pytest.raises(ValueError, match="2D or 3D"):
        absorb_q(jnp.zeros((256,), dtype=jnp.bfloat16), w)


def test_flat_2d_tpu7x_mosaic_export_layout():
    """TPU7x Mosaic lowering constrains 2D `q_nope` to `dense<[1, 0]>` with no
    intermediate reshape on `%arg0`."""
    info_7x = tpu_info.get_tpu_info_for_chip(tpu_info.ChipVersion.TPU_7X, 1)
    with (
        mock.patch.object(tpu_info, "get_tpu_info", return_value=info_7x),
        mock.patch.object(pltpu, "get_tpu_info", return_value=info_7x),
    ):
        exp = jax.export.export(jax.jit(absorb_q), platforms=("tpu",))(
            jax.ShapeDtypeStruct((4096, 64 * 256), jnp.bfloat16),
            jax.ShapeDtypeStruct((64, 192, 512), jnp.bfloat16),
        )
    mlir_txt = exp.mlir_module()
    custom_calls = [
        ln for ln in mlir_txt.splitlines() if "custom_call @tpu_custom_call" in ln
    ]
    assert len(custom_calls) == 1
    assert "tpu_custom_call(%arg0, %arg1)" in custom_calls[0]
    expected_layouts = (
        "operand_layouts = [dense<[1, 0]> : tensor<2xindex>, "
        "dense<[2, 1, 0]> : tensor<3xindex>]"
    )
    assert expected_layouts in custom_calls[0]


@pytest.mark.parametrize("tokens", [64, 80, 96, 112, 128, 160, 192, 224])
def test_fused_qb_absorb_decode_buckets_export_and_gates(monkeypatch, tokens):
    """min_tokens=16 admits 16-aligned decode/mixed buckets and lowers to TPU_7X,
    while the default min_tokens=MIN_TOKENS keeps rejecting < 256."""
    from vllm_torchtpu.kernels.mla.absorb_q import (
        can_use_fused_qb_absorb,
        fused_qb_absorb,
    )

    info_7x = tpu_info.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)
    monkeypatch.setattr(pltpu, "get_tpu_info", lambda: info_7x)
    monkeypatch.setattr(tpu_info, "get_tpu_info", lambda: info_7x)

    f8 = jnp.float8_e4m3fn
    q_q = jax.ShapeDtypeStruct((tokens, 1536), f8)
    q_s = jax.ShapeDtypeStruct((tokens,), jnp.float32)
    w_qb = jax.ShapeDtypeStruct((1536, 64 * 256), f8)
    s_qb = jax.ShapeDtypeStruct((64 * 256,), jnp.float32)
    w_uk = jax.ShapeDtypeStruct((64, 192, 512), jnp.bfloat16)

    assert not can_use_fused_qb_absorb(q_q, q_s, w_qb, s_qb, w_uk)
    assert can_use_fused_qb_absorb(q_q, q_s, w_qb, s_qb, w_uk, min_tokens=16)

    exp = jax.export.export(jax.jit(fused_qb_absorb), platforms=("tpu",))(
        q_q, q_s, w_qb, s_qb, w_uk
    )
    assert f"fused_qb_absorb_t{tokens}_h64" in exp.mlir_module()


@pytest.mark.parametrize("tokens", [80, 96, 160])
def test_fused_qb_absorb_decode_bucket_bit_identical(monkeypatch, tokens):
    """Non-128 decode buckets match prequant matmul + absorb_q_head bit-for-bit."""
    from vllm_torchtpu.kernels.mla.absorb_q import fused_qb_absorb
    from vllm_torchtpu.kernels.quantized_matmul.util import (
        quantize_tensor,
        xla_prequantized_matmul,
    )

    grids = []
    pallas_call = pl.pallas_call
    monkeypatch.setattr(
        pl,
        "pallas_call",
        lambda *a, **kw: (
            grids.append(kw["grid"]),
            pallas_call(*a, **kw, interpret=pltpu.InterpretParams(detect_races=True)),
        )[1],
    )
    monkeypatch.setattr(
        pltpu,
        "get_tpu_info",
        lambda: pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1),
    )

    heads, k_dim, head_dim, nope, rank = 16, 256, 256, 192, 256
    ks = jax.random.split(jax.random.key(700 + tokens), 3)
    q_c = jax.random.normal(ks[0], (tokens, k_dim), dtype=jnp.bfloat16)
    q_q, q_s = quantize_tensor(q_c, jnp.float8_e4m3fn)
    w_qb, s_qb = quantize_tensor(
        jax.random.normal(ks[1], (k_dim, heads * head_dim)) * 0.05,
        jnp.float8_e4m3fn,
        dim=0,
    )
    s_qb = s_qb.reshape(-1)
    w_uk = (jax.random.normal(ks[2], (heads, nope, rank)) * 0.05).astype(jnp.bfloat16)

    got_nope, got_pe = fused_qb_absorb(q_q, q_s, w_qb, s_qb, w_uk)
    assert grids == [(heads // 8, 1)]
    q_proj = xla_prequantized_matmul(q_q, q_s, w_qb, s_qb, jnp.bfloat16)
    want_nope_pad, want_pe_pad = absorb_q_head(
        jnp.pad(q_proj, ((0, 256 - tokens), (0, 0))), w_uk
    )
    np.testing.assert_array_equal(_bits16(got_nope), _bits16(want_nope_pad[:tokens]))
    np.testing.assert_array_equal(_bits16(got_pe), _bits16(want_pe_pad[:tokens]))


@pytest.mark.parametrize(
    ("tokens", "want_block_t_3d", "want_block_t_flat"),
    [(80, 128, 128), (384, 128, 128), (512, 256, 512), (1024, 256, 512)],
)
def test_fused_qb_absorb_flat_out_block_t_and_bit_identical(
    monkeypatch, tokens, want_block_t_3d, want_block_t_flat
):
    """flat_out=True widens the VMEM token tile from 256 to 512 at T >= 512 and
    matches flat_out=False reshaped to 2D bit-for-bit with zero races."""
    from jax._src.pallas.mosaic.interpret import interpret_pallas_call

    from vllm_torchtpu.kernels.mla.absorb_q import (
        can_use_fused_qb_absorb,
        fused_qb_absorb,
    )
    from vllm_torchtpu.kernels.quantized_matmul.util import quantize_tensor

    grids = []
    pallas_call = pl.pallas_call
    monkeypatch.setattr(
        pl,
        "pallas_call",
        lambda *a, **kw: (grids.append(kw["grid"]), pallas_call(*a, **kw))[1],
    )
    monkeypatch.setattr(
        pltpu,
        "get_tpu_info",
        lambda: pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1),
    )

    heads, k_dim, head_dim, nope, rank = 16, 256, 256, 192, 256
    ks = jax.random.split(jax.random.key(900 + tokens), 3)
    q_c = jax.random.normal(ks[0], (tokens, k_dim), dtype=jnp.bfloat16)
    q_q, q_s = quantize_tensor(q_c, jnp.float8_e4m3fn)
    w_qb, s_qb = quantize_tensor(
        jax.random.normal(ks[1], (k_dim, heads * head_dim)) * 0.05,
        jnp.float8_e4m3fn,
        dim=0,
    )
    s_qb = s_qb.reshape(-1)
    w_uk = (jax.random.normal(ks[2], (heads, nope, rank)) * 0.05).astype(jnp.bfloat16)

    min_tok = 16 if tokens < MIN_TOKENS else MIN_TOKENS
    assert can_use_fused_qb_absorb(
        q_q, q_s, w_qb, s_qb, w_uk, min_tokens=min_tok, flat_out=True
    )

    pltpu.reset_tpu_interpret_mode_state()
    nope_3d, pe_3d = fused_qb_absorb(
        q_q, q_s, w_qb, s_qb, w_uk, flat_out=False, interpret=True
    )
    nope_2d, pe_2d = fused_qb_absorb(
        q_q, q_s, w_qb, s_qb, w_uk, flat_out=True, interpret=True
    )
    if jax.device_count() == 1:
        assert not interpret_pallas_call.races.races_found

    want_steps_3d = 1 if tokens < 128 else tokens // want_block_t_3d
    want_steps_flat = 1 if tokens < 128 else tokens // want_block_t_flat
    assert grids == [(heads // 8, want_steps_3d), (heads // 8, want_steps_flat)]
    assert nope_2d.shape == (tokens, heads * rank)
    assert pe_2d.shape == (tokens, heads * HEAD_TAIL_LANES)
    np.testing.assert_array_equal(
        _bits16(nope_2d), _bits16(nope_3d.reshape(tokens, heads * rank))
    )
    np.testing.assert_array_equal(
        _bits16(pe_2d), _bits16(pe_3d.reshape(tokens, heads * HEAD_TAIL_LANES))
    )


@pytest.mark.parametrize("tokens", [2048, 4096])
def test_fused_qb_absorb_flat_out_tpu7x_export_layouts(monkeypatch, tokens):
    """TPU_7X Mosaic export of fused_qb_absorb(..., flat_out=True) emits 2D
    result layouts with grid=(8, tokens // 512) and no 3D output reshape."""
    from vllm_torchtpu.kernels.mla.absorb_q import fused_qb_absorb

    info_7x = tpu_info.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)
    monkeypatch.setattr(pltpu, "get_tpu_info", lambda: info_7x)
    monkeypatch.setattr(tpu_info, "get_tpu_info", lambda: info_7x)

    f8 = jnp.float8_e4m3fn
    exp = jax.export.export(
        jax.jit(lambda q_q, q_s, w_qb, s_qb, w_uk: fused_qb_absorb(
            q_q, q_s, w_qb, s_qb, w_uk, flat_out=True
        )),
        platforms=("tpu",),
    )(
        jax.ShapeDtypeStruct((tokens, 1536), f8),
        jax.ShapeDtypeStruct((tokens, 1), jnp.float32),
        jax.ShapeDtypeStruct((1536, 64 * 256), f8),
        jax.ShapeDtypeStruct((64 * 256,), jnp.float32),
        jax.ShapeDtypeStruct((64, 192, 512), jnp.bfloat16),
    )
    mlir_txt = exp.mlir_module()
    assert f"fused_qb_absorb_t{tokens}_h64_flat" in mlir_txt
    calls = [
        ln for ln in mlir_txt.splitlines() if "custom_call @tpu_custom_call" in ln
    ]
    assert len(calls) == 1
    assert (
        "result_layouts = [dense<[1, 0]> : tensor<2xindex>, "
        "dense<[1, 0]> : tensor<2xindex>]"
    ) in calls[0]

