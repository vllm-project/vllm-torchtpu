# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0
"""Tests for combine_shared_down (FUSED_MOE_PREFILL_NVFP4_ONE_CORE_SHARED_DOWN).

On CPU the kernel runs in Pallas interpret mode at small shapes: every tile, gather
step and column chunk lands where the pair it replaces puts it (the routed part bit
for bit against the flat combine, the whole output against a CPU reference). On a
TPU, at GLM-5.2's shapes, the output is bit for bit what it replaces: the one-core
build's routed sum, then the shared expert's ``xla_quantized_matmul`` plus
``routed * 2.5``, which XLA fuses into one kernel and computes in f32.
"""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.experimental.fused_moe_prefill import (
    fused_moe_prefill_kernel_v2 as prefill_v2,
)
from vllm_torchtpu.kernels.experimental.fused_moe_prefill_nvfp4 import (
    combine_shared_down as csd,
)
from vllm_torchtpu.kernels.experimental.fused_moe_prefill_nvfp4 import (
    kernel as nvfp4_kernel,
)
from vllm_torchtpu.kernels.fused_moe.v2 import host as v2_host
from vllm_torchtpu.kernels.quantized_matmul.util import (
    quantize_tensor,
    xla_quantized_matmul,
)

BF16, F32 = jnp.bfloat16, jnp.float32
FP8, FP4 = jnp.float8_e4m3fn, jnp.float4_e2m1fn
SCALE = 2.5
ZERO_ROWS = 128
# fused_moe/v2's budget on a v7x TensorCore (98% of 64 MiB).
V7X_VMEM_BUDGET = int((64 << 20) * 0.98)


def _on_tpu() -> bool:
    return jax.devices()[0].platform == "tpu"


@pytest.fixture
def tpu():
    """A TPU to run on (asked at run time: a backend started at collection
    would claim the TPU for the whole session)."""
    if not _on_tpu():
        pytest.skip("needs a TPU")


def _bits(x) -> np.ndarray:
    return np.asarray(jax.lax.bitcast_convert_type(jnp.asarray(x), jnp.uint16))


def _operands(tokens, topk, hidden, inter, seed=0):
    """A slab whose routes are a permutation of its rows, with 5% of the routes
    invalid (weight 0, pointing at the zero rows past the routes, in turn), as
    the one-core build leaves them; the shared expert's intermediate and its
    down weight."""
    rng = np.random.default_rng(seed)
    routes = tokens * topk
    slab = (
        rng.standard_normal((routes + ZERO_ROWS, hidden // 128, 128), np.float32) * 0.05
    )
    slab[routes:] = 0
    pos = rng.permutation(routes).astype(np.int32).reshape(tokens, topk)
    invalid = rng.random((tokens, topk)) < 0.05
    zero_row = routes + np.arange(routes).reshape(tokens, topk) % ZERO_ROWS
    pos = np.where(invalid, zero_row, pos).astype(np.int32)
    coef = rng.uniform(0.0, 1.0, (tokens, topk)).astype(np.float32)
    coef = np.where(invalid, 0.0, coef / coef.sum(-1, keepdims=True))
    mid = rng.standard_normal((tokens, inter), np.float32) * 0.3
    w2 = np.clip(rng.standard_normal((inter, hidden), np.float32) * 30, -448, 448)
    w2_scale = rng.uniform(1e-4, 1e-3, (hidden,))
    return (
        jnp.asarray(slab, BF16),
        jnp.asarray(coef, F32),
        jnp.asarray(pos),
        jnp.asarray(mid, BF16),
        jnp.asarray(w2, FP8),
        jnp.asarray(w2_scale, F32),
    )


def _combine(slab, coef, pos):
    tokens, topk = pos.shape
    hidden = slab.shape[1] * 128
    return prefill_v2.build_combine(
        t_local=tokens,
        topk=topk,
        hidden=hidden,
        lane_blocks=hidden // 128,
        wire_dtype=BF16,
        out_dtype=BF16,
        flat=True,
    )(slab, coef, pos)


def _fused(slab, coef, pos, mid, w2, w2_scale, **tiling):
    tokens, topk = pos.shape
    mid_q, mid_scale = quantize_tensor(mid, w2.dtype)
    return csd.build(
        tokens=tokens,
        topk=topk,
        hidden=w2.shape[1],
        inter=w2.shape[0],
        routed_scale=SCALE,
        **tiling,
    )(slab, coef, pos, mid_q, mid_scale, w2, w2_scale)


def _incumbent(slab, coef, pos, mid, w2, w2_scale):
    """The runner's sum on the combine's output: shared + routed * 2.5."""
    routed = _combine(slab, coef, pos)
    return xla_quantized_matmul(mid, w2, w2_scale) + routed * jnp.asarray(SCALE, BF16)


@pytest.mark.parametrize(
    "tokens, hidden, inter, reason",
    [
        (4096, 6144, 2048, None),
        (2560, 6144, 2048, None),
        (3584, 6144, 2048, None),
        (2048, 6144, 2048, None),
        (128, 6144, 2048, "multiple (>= 2)"),
        (2368, 6144, 2048, "multiple (>= 2)"),
        (4096, 6144 - 128, 2048, "lane-aligned chunks"),
        (4096, 6144, 2000, "not lane multiples"),
        (4096, 7168, 2048, None),
        (4096, 10240, 2048, "of VMEM"),  # a 10240-wide model's buffers do not fit
    ],
)
def test_unsupported_reason(monkeypatch, tokens, hidden, inter, reason):
    monkeypatch.setattr(v2_host, "vmem_limit", lambda info=None: V7X_VMEM_BUDGET)
    got = csd.unsupported_reason(tokens, 8, hidden, inter)
    if reason is None:
        assert got is None
    else:
        assert got is not None and reason in got, got


def test_build_refuses_a_scale_bf16_cannot_hold(monkeypatch):
    monkeypatch.setattr(v2_host, "vmem_limit", lambda info=None: V7X_VMEM_BUDGET)
    with pytest.raises(ValueError, match="not exact in bf16"):
        csd.build(tokens=1024, topk=4, hidden=1024, inter=256, routed_scale=2.51)


@pytest.fixture
def interpret(monkeypatch):
    """Pallas interpret mode with v7x's VMEM budget, on any host."""
    if _on_tpu():
        pytest.skip("interpret-mode replay is the CPU check")
    monkeypatch.setattr(v2_host, "vmem_limit", lambda info=None: V7X_VMEM_BUDGET)
    monkeypatch.setattr(
        pl,
        "pallas_call",
        functools.partial(pl.pallas_call, interpret=pltpu.InterpretParams()),
    )
    csd.build.cache_clear()
    prefill_v2.build_combine.cache_clear()
    yield
    csd.build.cache_clear()
    prefill_v2.build_combine.cache_clear()


# Eight 128-row tiles of two 64-token gather steps, two 512-column chunks.
SMALL = dict(tokens=1024, topk=4, hidden=1024, inter=256)


def test_interpret_routed_part_is_the_flat_combine_bit_for_bit(interpret):
    """With the down weight's scales at 0 the output is bf16(m * 2.5) for
    every token and column: the sums, their relayout and every output chunk
    are where the flat combine puts them."""
    slab, coef, pos, mid, w2, w2_scale = _operands(**SMALL)
    got = _fused(slab, coef, pos, mid, w2, w2_scale * 0)
    want = _combine(slab, coef, pos) * jnp.asarray(SCALE, BF16)
    assert np.array_equal(_bits(got), _bits(want))


def test_interpret_output_matches_the_reference(interpret):
    """The whole output against the f32 formula on a CPU dot: equal up to the
    CPU dot's own summation order, which moves few elements by one rounding."""
    slab, coef, pos, mid, w2, w2_scale = _operands(**SMALL)
    got = np.asarray(_fused(slab, coef, pos, mid, w2, w2_scale), np.float32)
    m = np.asarray(_combine(slab, coef, pos), np.float32)
    mid_q, mid_scale = quantize_tensor(mid, w2.dtype)
    s = np.asarray(mid_q, np.float32) @ np.asarray(w2, np.float32)
    s = s * np.asarray(mid_scale) * np.asarray(w2_scale)[None]
    want = np.asarray(jnp.asarray(s + m * SCALE).astype(BF16), np.float32)
    assert np.all(np.isfinite(got))
    # One bf16 step at the terms' magnitude (the sum may cancel them).
    assert np.all(np.abs(got - want) <= 2.0**-7 * (np.abs(s) + SCALE * np.abs(m)))
    assert np.mean(got != want) < 1e-3


def test_interpret_tile_order_reads_the_same_routes(interpret):
    """coef and pos in the counting kernel's tile order give the route order's
    output bit for bit: only where each route's entry sits changes."""
    from vllm_torchtpu.kernels.experimental.fused_moe_prefill_nvfp4 import (
        slab_rows,
    )

    slab, coef, pos, mid, w2, w2_scale = _operands(**SMALL)
    want = _fused(slab, coef, pos, mid, w2, w2_scale)
    tokens, topk = pos.shape
    mid_q, mid_scale = quantize_tensor(mid, w2.dtype)
    got = csd.build(
        tokens=tokens,
        topk=topk,
        hidden=w2.shape[1],
        inter=w2.shape[0],
        routed_scale=SCALE,
        tile_order=True,
    )(
        slab,
        slab_rows.in_tile_order(coef),
        slab_rows.in_tile_order(pos),
        mid_q,
        mid_scale,
        w2,
        w2_scale,
    )
    assert np.array_equal(_bits(got), _bits(want))


@pytest.mark.tpu_test
@pytest.mark.parametrize("tokens", [2048, 2560, 3072, 3584, 4096])
def test_tpu_bit_identical_to_combine_then_shared_down(tpu, tokens):
    """GLM-5.2's shapes: bit for bit the combine followed by the runner's
    shared down projection + routed * 2.5 (one XLA fusion)."""
    ops = _operands(tokens, 8, 6144, 2048, seed=tokens)
    got = jax.jit(_fused)(*ops)
    want = jax.jit(_incumbent)(*ops)
    assert np.array_equal(_bits(got), _bits(want))


@pytest.mark.tpu_test
@pytest.mark.parametrize("tokens", [2048, 4096])
def test_tpu_tile_rows_do_not_change_the_bits(tpu, tokens):
    """The tile only regroups rows: 512-row tiles give the default's bits."""
    ops = _operands(tokens, 8, 6144, 2048, seed=tokens + 1)
    got = jax.jit(_fused)(*ops)
    want = jax.jit(functools.partial(_fused, tile_rows=512))(*ops)
    assert np.array_equal(_bits(got), _bits(want))


def _layer_operands(tokens, experts=16, hidden=6144, inter=2048, topk=8):
    rng = np.random.default_rng(tokens + 7)
    x = rng.standard_normal((tokens, hidden), np.float32) * 0.5
    w1 = np.clip(
        rng.standard_normal((experts, hidden, 2 * inter), np.float32) * 2, -6, 6
    )
    w2 = np.clip(rng.standard_normal((experts, inter, hidden), np.float32) * 2, -6, 6)
    s1 = rng.uniform(1e-3, 3e-3, (experts, hidden // 512, 1, 2 * inter))
    s2 = rng.uniform(1e-3, 3e-3, (experts, inter // 512, 1, hidden))
    ids = np.stack([rng.choice(experts, topk, replace=False) for _ in range(tokens)])
    weights = rng.uniform(0.0, 1.0, (tokens, topk))
    weights /= weights.sum(-1, keepdims=True)
    weights[tokens - tokens // 10 :] = 0  # padding rows (TPU_MOE_SKIP_PADDED_TOKENS)
    mid = rng.standard_normal((tokens, inter), np.float32) * 0.3
    w2s = np.clip(rng.standard_normal((inter, hidden), np.float32) * 30, -448, 448)
    w2s_scale = rng.uniform(1e-4, 1e-3, (hidden,))
    return (
        jnp.asarray(x, BF16),
        jnp.asarray(w1, FP4),
        jnp.asarray(w2, FP4),
        jnp.asarray(s1, F32),
        jnp.asarray(s2, F32),
        jnp.asarray(weights, BF16),
        jnp.asarray(ids, jnp.int32),
        jnp.asarray(mid, BF16),
        jnp.asarray(w2s, FP8),
        jnp.asarray(w2s_scale, F32),
    )


@pytest.mark.parametrize("topk", [4, 6, 8])
def test_one_core_tile_order_tables_for_any_topk(monkeypatch, topk):
    """return_slab's tile-order tables trace for every top-k: the counting
    kernel writes them where its tiles take the top-k (multiples of 8), the
    plan's tables are permuted after it elsewhere."""
    monkeypatch.setattr(v2_host, "vmem_limit", lambda info=None: V7X_VMEM_BUDGET)
    tokens, experts, hidden, inter = 1024, 128, 6144, 2048
    sds = jax.ShapeDtypeStruct
    _, slab_row, coeff = jax.eval_shape(
        functools.partial(
            nvfp4_kernel.fused_moe_prefill_nvfp4_one_core,
            return_slab=True,
            tile_order=True,
        ),
        sds((tokens, hidden), BF16),
        sds((experts, hidden, 2 * inter), FP4),
        sds((experts, inter, hidden), FP4),
        sds((experts, hidden // 512, 1, 2 * inter), F32),
        sds((experts, inter // 512, 1, hidden), F32),
        sds((tokens, topk), BF16),
        sds((tokens, topk), jnp.int32),
    )
    table = (tokens * topk // 128, 128)
    assert (slab_row.shape, slab_row.dtype) == (table, jnp.int32)
    assert (coeff.shape, coeff.dtype) == (table, F32)


@pytest.mark.tpu_test
@pytest.mark.parametrize("tokens", [2560, 4096])
def test_tpu_one_core_layer_bit_identical(tpu, tokens):
    """The one-core build's slab (return_slab) through the kernel equals its
    routed sum through the runner's shared down projection and sum, padded
    rows included."""

    def incumbent(x, w1, w2, s1, s2, tw, ids, mid, w2s, w2s_scale):
        routed = nvfp4_kernel.fused_moe_prefill_nvfp4_one_core(
            x, w1, w2, s1, s2, tw, ids
        )
        shared = xla_quantized_matmul(mid, w2s, w2s_scale)
        return shared + routed * jnp.asarray(SCALE, BF16)

    def fused(x, w1, w2, s1, s2, tw, ids, mid, w2s, w2s_scale):
        slab, slab_row, coeff = nvfp4_kernel.fused_moe_prefill_nvfp4_one_core(
            x, w1, w2, s1, s2, tw, ids, return_slab=True
        )
        return _fused(slab, coeff, slab_row, mid, w2s, w2s_scale)

    ops = _layer_operands(tokens)
    got = jax.jit(fused)(*ops)
    want = jax.jit(incumbent)(*ops)
    assert np.all(np.isfinite(np.asarray(got, np.float32)))
    assert np.array_equal(_bits(got), _bits(want))
