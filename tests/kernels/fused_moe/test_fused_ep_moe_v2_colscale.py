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
"""The bf16 combine wire and the per-column e4m3 requantization of the fused
EP MoE kernel's four-bit weights, checked on the host."""

import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.fused_moe.v2 import host, kernel
from vllm_torchtpu.kernels.megablox import gmm_v2, scale_pairs


def test_wire_override_is_bf16_only():
    fp4 = host.WeightFormat.FP4
    assert host.weight_form(fp4).wire_dtype is host.FP8
    assert host.weight_form(fp4, jnp.bfloat16).wire_dtype is host.BF16
    assert host.weight_form(fp4, host.FP8) is host.weight_form(fp4)
    assert host.weight_form(fp4, jnp.bfloat16).act_dtype is host.FP8
    with pytest.raises(NotImplementedError):
        host.weight_form(fp4, jnp.float32)


def test_bf16_wire_buffers():
    kw = dict(weight_format=host.WeightFormat.FP4, rhs_qb=128)
    body = dict((n, d) for n, _, d in host.vmem_tile_body_arrays(128, 6144, 3072, **kw))
    body16 = dict(
        (n, d)
        for n, _, d in host.vmem_tile_body_arrays(
            128, 6144, 3072, wire_dtype=jnp.bfloat16, **kw
        )
    )
    assert "wire_rows" in body and "wire_rows" not in body16
    scratch = {
        n: (s, d)
        for n, s, d in host.vmem_scratch_arrays(
            18, 128, 6144, 3072, nbuf=1, wire_dtype=jnp.bfloat16, **kw
        )
    }
    # bf16 wire rows staged as word rows: two lane blocks per 32-bit word.
    assert scratch["out_vm"] == ((2, 128, 24, 128), jnp.uint32)
    # e4m3 token rows staged as word rows (12 per token), a sublane tile apart.
    assert scratch["lhs_vm"] == ((2, 128 * 16, 128), jnp.uint32)
    assert host.lhs_word_rows(6144, host.FP8) == (12, 16)
    assert host.lhs_word_rows(6144, host.BF16) is None
    assert host.out_word_rows(6144, host.BF16) == 24
    assert host.out_word_rows(6144, host.FP8) is None


@pytest.mark.parametrize("n_start", [0, 256])
def test_colscale_matches_gmm_requant(n_start):
    qb, n_blocks, width = 128, 4, 256
    rng = np.random.default_rng(n_start)
    w = jnp.asarray(rng.uniform(-6, 6, (n_blocks * qb, 512)), jnp.float32).astype(
        host.FP4
    )
    scales = jnp.asarray(rng.uniform(0.002, 0.006, (n_blocks, 512)), jnp.float32)

    def rhs_block(b, s, e):
        return w[b * qb : (b + 1) * qb, s:e].astype(jnp.bfloat16)

    n_end = n_start + width
    w8, col = kernel.requant_colscale_chunk(rhs_block, scales, n_blocks, n_start, n_end)
    ref_w8, ref_col = gmm_v2.requantize_fp8_colscale(
        w[:, n_start:n_end], scales[:, None, n_start:n_end], qb, jnp.bfloat16
    )
    np.testing.assert_array_equal(
        np.asarray(w8.astype(jnp.float32)), np.asarray(ref_w8.astype(jnp.float32))
    )
    np.testing.assert_array_equal(np.asarray(col), np.asarray(ref_col))
    # And it stands for the block-scaled weight, up to e4m3's rounding.
    deq = w8.astype(jnp.float32) * col
    exact = w[:, n_start:n_end].astype(jnp.float32) * jnp.repeat(
        scales[:, n_start:n_end], qb, axis=0
    )
    err = jnp.abs(deq - exact) / jnp.maximum(jnp.abs(exact), 1e-12)
    assert float(jnp.max(jnp.where(exact != 0, err, 0.0))) < 0.07
    # A dropped ratio (block scales ignored) is caught.
    assert (
        float(jnp.max(jnp.abs(w[:, n_start:n_end].astype(jnp.float32) * col - exact)))
        > 1e-3
    )


def test_explicit_height_rungs():
    # The SP op's build: 256-row tiles, rows_alloc within ep * g_local * tile_m.
    assert kernel.tile_height_rungs(256, 33280, 18, 8, rungs=2) == (128, 256)
    assert kernel.tile_height_rungs(256, 33280, 18, 8, rungs=1) == (256,)
    # Above the one-tile bound the ladder stays a single height.
    assert kernel.tile_height_rungs(128, 33152, 18, 8, rungs=2) == (128,)


def test_packed_scale_cols_read_as_their_f32_scales():
    # The SP op's packed_scales: bf16-pair words widened a chunk at a time
    # give the requantization the f32 tables' exact bits.
    qb, n_blocks, n = 128, 4, 1024
    rng = np.random.default_rng(7)
    w = jnp.asarray(rng.uniform(-6, 6, (n_blocks * qb, n)), jnp.float32).astype(
        host.FP4
    )
    scales = jnp.asarray(rng.uniform(0.002, 0.006, (n_blocks, n)), jnp.bfloat16)
    scales = scales.astype(jnp.float32)
    words = scale_pairs.pack(scales[:, None, :])[:, 0, :]
    packed = kernel.PackedScaleCols(words)
    assert packed.shape == (n_blocks, n)

    def rhs_block(b, s, e):
        return w[b * qb : (b + 1) * qb, s:e].astype(jnp.bfloat16)

    for n_start in range(0, n, 256):
        want = kernel.requant_colscale_chunk(
            rhs_block, scales, n_blocks, n_start, n_start + 256
        )
        got = kernel.requant_colscale_chunk(
            rhs_block, packed, n_blocks, n_start, n_start + 256
        )
        for g, x in zip(got, want):
            np.testing.assert_array_equal(
                np.asarray(g.astype(jnp.float32)), np.asarray(x.astype(jnp.float32))
            )
    # Words read from the wrong half are caught.
    swapped = kernel.PackedScaleCols(jnp.roll(words, 1, axis=1))
    _, col = kernel.requant_colscale_chunk(rhs_block, swapped, n_blocks, 0, 256)
    _, want_col = kernel.requant_colscale_chunk(rhs_block, scales, n_blocks, 0, 256)
    assert not np.array_equal(np.asarray(col), np.asarray(want_col))
    with pytest.raises(ValueError):
        packed[:, 384:640]


def test_packed_scale_buffers():
    kw = dict(weight_format=host.WeightFormat.FP4, rhs_qb=128, wire_dtype=jnp.bfloat16)
    plain = {
        n: (s, d)
        for n, s, d in host.vmem_scratch_arrays(20, 256, 6144, 3072, nbuf=1, **kw)
    }
    packed = {
        n: (s, d)
        for n, s, d in host.vmem_scratch_arrays(
            20, 256, 6144, 3072, nbuf=1, packed_scales=True, **kw
        )
    }
    assert plain["w1s_vm"] == ((1, 48, 6144), jnp.float32)
    assert packed["w1s_vm"] == ((1, 48, 3072), jnp.int32)
    assert packed["w2s_vm"] == ((1, 24, 3072), jnp.int32)


def test_visit_ahead_gives_the_down_scales_a_second_slot():
    """Only a visit-ahead one-slot four-bit build double-buffers its down
    scale table (`host.down_scale_slots`); the gate/up table stays one deep."""
    kw = dict(weight_format=host.WeightFormat.FP4, rhs_qb=128, wire_dtype=jnp.bfloat16)

    def bufs(nbuf, **extra):
        arrays = host.vmem_scratch_arrays(20, 256, 6144, 3072, nbuf=nbuf, **kw, **extra)
        return {n: s for n, s, _ in arrays}

    ahead = bufs(1, packed_scales=True, visit_ahead=True)
    assert ahead["w2s_vm"] == (2, 24, 3072)
    assert ahead["w1s_vm"] == (1, 48, 3072)
    assert bufs(2, visit_ahead=True)["w2s_vm"] == (2, 24, 6144)
    assert bufs(1)["w2s_vm"] == (1, 24, 6144)
