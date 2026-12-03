# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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
"""The DSpark draft's FP8 ring (KernelConfig.draft_ring_fp8): its format and
halves (kernels.dspark), the kernels' FP8 helpers (Pallas TPU interpret mode)
against the XLA format, and the switch."""

import types

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.megakernel import backend
from vllm_torchtpu.megakernel.kimi_k3.kernels import dspark

pytestmark = pytest.mark.cpu_test

C = dspark.DraftConfig()
W = C.window


def _ring(seed, n=1, v_scale=0.03):
    """BF16 rings ``[n, layers, window, 128]``: unit K, small V, a zero row."""
    rng = np.random.default_rng(seed)
    scale = np.array([1.0] * 64 + [v_scale] * 64, np.float32)
    ring = rng.standard_normal((n, C.layers, W, 128)).astype(np.float32) * scale
    ring[:, :, 7] = 0.0
    return jnp.asarray(ring, jnp.bfloat16)


def _within_fp8(got, want):
    """Each row half within E4M3's rounding of its amax-scaled values."""
    got, want = np.asarray(got, np.float32), np.asarray(want, np.float32)
    for half in (slice(0, 64), slice(64, 128)):
        amax = np.max(np.abs(want[..., half]), axis=-1, keepdims=True)
        # E4M3: 3 mantissa bits (relative 2^-4), subnormal step 2^-9 of 448.
        bound = np.abs(want[..., half]) * 2.0**-4 + amax * 2.0**-9 / 448 * 2 + 1e-30
        assert np.all(np.abs(got[..., half] - want[..., half]) <= bound * 1.01)


def test_fp8_ring_round_trip_and_size():
    ring = _ring(0, 2)
    cache = dspark.ring_to_fp8(ring)
    assert (
        cache.shape == (2, *dspark.ring_cache_shape(C, True))
        and cache.dtype == jnp.uint8
    )
    assert dspark.ring_cache_shape(C, True) == (5, W + 128, 128)
    back = dspark.ring_from_fp8(cache, W)
    _within_fp8(back, ring)
    assert np.all(np.asarray(back[:, :, 7], np.float32) == 0)
    # A requantized ring is the same bytes.
    np.testing.assert_array_equal(
        np.asarray(dspark.ring_to_fp8(back)), np.asarray(cache)
    )
    # Large values stay finite (clamped to the scale, never an E4M3 NaN).
    big = dspark.ring_from_fp8(dspark.ring_to_fp8(ring * 3000.0), W)
    assert np.all(np.isfinite(np.asarray(big, np.float32)))
    # Half the BF16 ring's pool rows, plus the scales.
    assert dspark.ring_rows(C) == 1024 and dspark.ring_rows_fp8(C) == 544
    assert (
        dspark.ring_half_rows(C, True)
        == 273
        <= dspark.RING_STATE_LAYERS * dspark.RING_BLOCK_ROWS
    )


@pytest.mark.parametrize("parity", [0, 1])
def test_fp8_halves_round_trip(parity):
    ring = _ring(1, 2)
    metas = jnp.asarray([[5000, 3000], [100, 0]], jnp.int32)
    halves = [dspark.pack_ring_fp8(ring, metas, p) for p in (0, 1)]
    assert halves[0].shape == (
        2,
        dspark.RING_STATE_LAYERS,
        dspark.RING_BLOCK_ROWS,
        dspark.RING_ROW_WORDS,
    )
    assert halves[0].dtype == jnp.int32
    for s in range(2):
        cache, meta = dspark.unpack_ring_fp8(
            C, halves[parity][s], halves[1 - parity][s], parity, metas[s, 0]
        )
        np.testing.assert_array_equal(
            np.asarray(cache), np.asarray(dspark.ring_to_fp8(ring[s]))
        )
        np.testing.assert_array_equal(np.asarray(meta), np.asarray(metas[s]))
        bf16, meta = dspark.unpack_ring_bf16(
            C, halves[parity][s], halves[1 - parity][s], parity, metas[s, 0], fp8=True
        )
        np.testing.assert_array_equal(
            np.asarray(bf16, np.float32),
            np.asarray(
                dspark.ring_from_fp8(dspark.ring_to_fp8(ring[s]), W), np.float32
            ),
        )
        # A cap raises the first position.
        _, meta = dspark.unpack_ring_fp8(
            C, halves[parity][s], halves[1 - parity][s], parity, metas[s, 0], cap=4500
        )
        assert int(meta[1]) == max(int(metas[s, 1]), 4500)


def test_fp8_and_bf16_halves_never_read_as_each_other():
    ring = _ring(2)
    meta = jnp.asarray([[3000, 10]], jnp.int32)
    fp8 = [dspark.pack_ring_fp8(ring, meta, p)[0] for p in (0, 1)]
    bf16 = [dspark.pack_ring(ring, meta, p)[0] for p in (0, 1)]
    # Wrong length: empty.
    _, got = dspark.unpack_ring_fp8(C, fp8[0], fp8[1], 0, 3001)
    assert got.tolist() == [3001, 3001]
    # BF16 halves (as words) under an FP8 reader, and FP8 halves (as BF16 lanes)
    # under a BF16 reader: empty rings.
    as_words = jax.lax.bitcast_convert_type(
        bf16[0].reshape(*bf16[0].shape[:-1], -1, 2), jnp.int32
    )
    partner = jax.lax.bitcast_convert_type(
        bf16[1].reshape(*bf16[1].shape[:-1], -1, 2), jnp.int32
    )
    _, got = dspark.unpack_ring_fp8(C, as_words, partner, 0, 3000)
    assert got.tolist() == [3000, 3000]
    as_lanes = jax.lax.bitcast_convert_type(fp8[0], jnp.bfloat16).reshape(
        *fp8[0].shape[:-1], -1
    )
    partner = jax.lax.bitcast_convert_type(fp8[1], jnp.bfloat16).reshape(
        *fp8[1].shape[:-1], -1
    )
    _, got = dspark.unpack_ring(C, as_lanes, partner, 0, 3000)
    assert got.tolist() == [3000, 3000]


# ------------------------------------------------------------ kernel helpers
BLOCK = 8


def _merge_kernel(slots_ref, cache_ref, rows_ref, out_ref):
    """One visit's FP8 writes (as the draft kernels do them): the block's new
    rows into the two slabs and two scale tiles holding them."""
    out_ref[...] = cache_ref[...]
    slots = [slots_ref[k] for k in range(BLOCK)]
    values, k_scale, v_scale = dspark.quantize_rows_fp8(rows_ref[...])
    values = values.astype(jnp.float32)
    for slot in (slots[0], slots[BLOCK - 1]):
        start = slot // 32 * 32
        ref = out_ref.at[pl.ds(pl.multiple_of(start, 32), 32)]
        ref[...] = dspark._merge_fp8_rows(ref[...], start, slots, values)
    for slot in (slots[0], slots[BLOCK - 1]):
        tile = slot // dspark.RING_FP8_TILE_SLOTS
        start = pl.multiple_of(
            W + tile * dspark.RING_FP8_TILE_ROWS, dspark.RING_FP8_TILE_ROWS
        )
        ref = out_ref.at[pl.ds(start, dspark.RING_FP8_TILE_ROWS)]
        ref[...] = dspark._merge_fp8_scales(ref[...], tile, slots, k_scale, v_scale)


def _merge(cache, slots, rows):
    return pl.pallas_call(
        _merge_kernel,
        out_shape=jax.ShapeDtypeStruct(cache.shape, cache.dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            in_specs=[
                pl.BlockSpec(memory_space=pltpu.VMEM),
                pl.BlockSpec(memory_space=pltpu.VMEM),
            ],
            out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
        ),
    )(jnp.asarray(slots, jnp.int32), cache, rows)


@pytest.mark.parametrize(
    "first", [100, 508, 2044, 1530]
)  # inside, across a tile, the wrap, a slab
def test_kernel_row_merge_matches_the_format(first):
    """The kernels' row and scale merges give the bytes the XLA format gives
    the ring with the new rows in."""
    ring = _ring(3)[0, 0]  # one layer [window, 128]
    rng = np.random.default_rng(first)
    rows = jnp.asarray(rng.standard_normal((BLOCK, 128)) * 2.0, jnp.bfloat16)
    slots = [(first + k) % W for k in range(BLOCK)]
    with pltpu.force_tpu_interpret_mode():
        got = _merge(dspark.ring_to_fp8(ring), slots, rows.astype(jnp.float32))
    want = dspark.ring_to_fp8(ring.at[jnp.asarray(slots)].set(rows))
    np.testing.assert_array_equal(np.asarray(got), np.asarray(want))


def _attend_kernel(q_ref, cache_ref, out_ref):
    """The FP8 visit's attention: scores on the exact BF16 values times the K
    scales, probabilities times the V scales."""
    tile = dspark._ring_tile_bf16(cache_ref[pl.ds(0, W)])
    k_scales, v_scales = dspark._ring_scale_vectors(
        cache_ref[pl.ds(W, dspark.RING_FP8_SCALE_ROWS)], W
    )
    q = q_ref[...]
    s = jax.lax.dot_general(
        q, tile, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
    )
    s = s * (C.head_dim**-0.5) * k_scales
    p = jnp.exp(s - jnp.max(s, axis=1, keepdims=True))
    p = p / jnp.sum(p, axis=1, keepdims=True)
    out_ref[...] = jax.lax.dot_general(
        (p * v_scales).astype(jnp.bfloat16),
        tile,
        (((1,), (0,)), ((), ())),
        preferred_element_type=jnp.float32,
    )


def test_kernel_attention_matches_the_dequantized_ring():
    ring = _ring(4)[0, 0]
    cache = dspark.ring_to_fp8(ring)
    rng = np.random.default_rng(5)
    q = jnp.asarray(
        np.pad(rng.standard_normal((16, 64)), ((0, 0), (0, 64))), jnp.bfloat16
    )  # K lanes only
    with pltpu.force_tpu_interpret_mode():
        got = pl.pallas_call(
            _attend_kernel, out_shape=jax.ShapeDtypeStruct((16, 128), jnp.float32)
        )(q, cache)
    kv = dspark.ring_from_fp8(cache, W, jnp.float32)
    s = (q.astype(jnp.float32) @ kv.T) * C.head_dim**-0.5
    want = jax.nn.softmax(s, axis=1) @ kv
    np.testing.assert_allclose(
        np.asarray(got)[:, 64:], np.asarray(want)[:, 64:], rtol=2e-2, atol=2e-4
    )
    # And close to the BF16 ring's attention (the FP8 rounding only).
    exact = ring.astype(jnp.float32)
    ref = (
        jax.nn.softmax((q.astype(jnp.float32) @ exact.T) * C.head_dim**-0.5, axis=1)
        @ exact
    )
    np.testing.assert_allclose(
        np.asarray(got)[:, 64:], np.asarray(ref)[:, 64:], atol=3e-3
    )


# ------------------------------------------------------------ the switch
def _config(role, spec_dtype=None, loader=None, method="dspark"):
    kv = (
        None
        if role == "aggregate"
        else types.SimpleNamespace(
            is_kv_producer=role == "prefill", is_kv_consumer=role == "decode"
        )
    )
    return types.SimpleNamespace(
        load_config=types.SimpleNamespace(
            load_format="megakernel",
            model_loader_extra_config={"presharded": "/p", **(loader or {})},
        ),
        kv_transfer_config=kv,
        model_config=None,
        speculative_config=None
        if role == "prefill"
        else types.SimpleNamespace(
            method=method, model="/d", kv_cache_dtype=spec_dtype
        ),
    )


def test_draft_ring_dtype_switch(monkeypatch):
    monkeypatch.setattr(backend, "mla_draft", lambda c: None)
    assert not backend.draft_ring_fp8(_config("decode"))
    assert not backend.draft_ring_fp8(_config("decode", "auto"))
    assert backend.draft_ring_fp8(_config("decode", "fp8"))
    assert backend.draft_ring_fp8(_config("aggregate", "fp8_e4m3"))
    assert not backend.draft_ring_fp8(_config("prefill", loader={"draft": "/d"}))
    assert backend.draft_ring_fp8(
        _config("prefill", loader={"draft": "/d", "draft_kv_cache_dtype": "fp8"})
    )
    with pytest.raises(ValueError, match="bfloat16 or fp8"):
        backend.draft_ring_fp8(_config("decode", "fp8_e5m2"))
    with pytest.raises(ValueError, match="ring draft"):
        backend.draft_ring_fp8(
            _config("prefill", loader={"draft_kv_cache_dtype": "fp8"})
        )
    with pytest.raises(ValueError, match="takes"):  # a decode-role loader key
        backend.draft_ring_fp8(
            _config("decode", loader={"draft_kv_cache_dtype": "fp8"})
        )


def test_fp8_ring_config_keeps_the_bf16_digest():
    from vllm_torchtpu.megakernel.kimi_k3.config import KernelConfig

    assert KernelConfig().key() == KernelConfig(draft_ring_fp8=False).key()
    assert KernelConfig().key() != KernelConfig(draft_ring_fp8=True).key()
