# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Interpret-mode checks of the per-channel FP8 dense stream."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.megakernel.deepseek_v41.kernels import dense

from .helpers import interpret_params
from .references import dense as dense_ref

pytestmark = pytest.mark.cpu_test


def _shard(rng, k, n):
    weight = np.asarray((rng.standard_normal((k, n)) * 64).astype(jnp.float8_e4m3fn))
    scale = (rng.uniform(0.5, 1.0, n) * 2.0**-14).astype(np.float32)
    return weight, scale


@pytest.mark.parametrize("quant", dense.QUANTS)
@pytest.mark.parametrize("n", [384, 320])
def test_stream_matches_reference(quant, n):
    rng = np.random.default_rng(0)
    k, rows, layers = 256, 8, 2
    spec = dense.DenseSpec(rows=rows, k=k, n=n, quant=quant, chunk_columns=128, depth=2)
    shards = [_shard(rng, k, n) for _ in range(layers)]
    weight = jnp.asarray(np.stack([dense.pack_weight(spec, w) for w, _ in shards]))
    scales = jnp.asarray(np.stack([dense.pack_scales(spec, s) for _, s in shards]))
    x = jnp.asarray(rng.standard_normal((rows, k)), jnp.bfloat16)
    call = dense.dense_call(spec, layers, interpret=interpret_params())
    # Three iterations end on layer 0 after the ring wrapped across layers.
    for iterations, layer in ((1, 0), (2, 1), (3, 0)):
        got = np.asarray(call(jnp.array([iterations], jnp.int32), x, weight, scales))
        w, s = shards[layer]
        want = np.asarray(dense_ref.reference(x, w, s, quant))
        # XLA may keep the group form's BF16 intermediates in FP32 (excess
        # precision), which moves its scale by a BF16 ulp; on TPU the kernel
        # matches the stock wo_a kernel bit for bit.
        rtol = 5e-3 if quant == "group" else 1e-5
        np.testing.assert_allclose(got[:, :n], want, rtol=rtol, atol=1e-9)
        np.testing.assert_array_equal(got[:, n:], 0)


def test_next_layer_prefetch_keeps_current_scales():
    """The next layer's column scales are issued while the current layer's
    last chunks still run: at large T (the dots outlast the copy; on CPU
    copies land when issued) those chunks must keep the current scales."""
    rng = np.random.default_rng(2)
    k, rows, n = 5120, 384, 512
    spec = dense.DenseSpec(rows=rows, k=k, n=n, chunk_columns=256, depth=2)
    shards = [_shard(rng, k, n) for _ in range(2)]
    # Distinct scales per layer: a mix-up is far outside any rounding.
    shards[1] = (shards[1][0], shards[1][1] * np.float32(2.0**8))
    weight = jnp.asarray(np.stack([dense.pack_weight(spec, w) for w, _ in shards]))
    scales = jnp.asarray(np.stack([dense.pack_scales(spec, s) for _, s in shards]))
    x = jnp.asarray(rng.standard_normal((rows, k)), jnp.bfloat16)
    interpret = interpret_params()
    if interpret is not None:
        interpret = pltpu.InterpretParams(dma_execution_mode="eager")
    call = dense.dense_call(spec, 2, interpret=interpret)
    # One iteration: layer 0 with layer 1's first chunks and scales prefetched.
    got = np.asarray(call(jnp.array([1], jnp.int32), x, weight, scales))
    w, s = shards[0]
    want = np.asarray(dense_ref.reference(x, w, s, spec.quant))
    np.testing.assert_allclose(got[:, :n], want, rtol=1e-5, atol=1e-9)


def test_external_row_scale():
    rng = np.random.default_rng(1)
    x = jnp.asarray(rng.standard_normal((8, 256)), jnp.bfloat16)
    halves = [x[:, :128], x[:, 128:]]
    # A contraction split in two: the row scale comes from both halves' maxima.
    amax = jnp.maximum(*(dense.row_amax(h) for h in halves))
    scale = dense.row_scale(amax)
    q_full, f_full = dense.quantize_rows(x, "reciprocal")
    q_half, f_half = dense.quantize_rows(halves[1], "reciprocal", scale)
    np.testing.assert_array_equal(np.asarray(f_half), np.asarray(f_full))
    np.testing.assert_array_equal(
        np.asarray(q_half.astype(jnp.float32)),
        np.asarray(q_full[:, 128:].astype(jnp.float32)),
    )


def test_column_parts_on_one_ring_match_the_whole_stream():
    """Two column parts of one weight on one ring: the first quantizes the
    LHS and issues the second's first chunks into its freed slots, the second
    reuses the LHS. Together they equal one stream over the whole weight."""
    from jax.experimental import pallas as pl

    rng = np.random.default_rng(3)
    k, rows, n = 256, 8, 384
    whole = dense.DenseSpec(rows=rows, k=k, n=2 * n, chunk_columns=128, depth=2)
    part = dense.DenseSpec(rows=rows, k=k, n=n, chunk_columns=128, depth=2)
    w, s = _shard(rng, k, 2 * n)
    weight = jnp.asarray(dense.pack_weight(whole, w)[None])
    scales = jnp.asarray(dense.pack_scales(whole, s)[None])
    x = jnp.asarray(rng.standard_normal((rows, k)), jnp.bfloat16)
    names = list(part.scratch())
    tiles = n // dense.LANES

    def kernel(x_ref, w_hbm, s_hbm, out0, out1, *scratch):
        refs = dict(zip(names, scratch))
        parts = [
            dense.DenseStream(
                part,
                w_hbm.at[:, :, pl.ds(p * n, n)],
                s_hbm.at[:, pl.ds(p * tiles, tiles), :],
                refs,
            )
            for p in range(2)
        ]
        parts[0].start(0)
        parts[0](x_ref, 0, out0, next_layer=0, next_stream=parts[1])
        parts[1](x_ref, 0, out1, base=part.chunks, quantized=True)

    vmem = pltpu.MemorySpace.VMEM
    hbm = pltpu.MemorySpace.HBM
    out = jax.ShapeDtypeStruct((rows, n), jnp.float32)
    interpret = interpret_params()
    call = pl.pallas_call(
        kernel,
        out_shape=[out, out],
        in_specs=[
            pl.BlockSpec(memory_space=vmem),
            pl.BlockSpec(memory_space=hbm),
            pl.BlockSpec(memory_space=hbm),
        ],
        out_specs=[pl.BlockSpec(memory_space=vmem)] * 2,
        scratch_shapes=[part.scratch()[name] for name in names],
        interpret=interpret if interpret is not None else False,
    )
    got = np.concatenate([np.asarray(o) for o in call(x, weight, scales)], axis=1)
    want = dense.dense_call(whole, 1, interpret=interpret)(
        jnp.array([1], jnp.int32), x, weight, scales
    )
    np.testing.assert_array_equal(got, np.asarray(want))
