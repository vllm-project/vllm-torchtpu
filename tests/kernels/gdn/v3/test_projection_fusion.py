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
"""The GDN single launch's in_proj prologue and out_proj epilogue equal
gmm_v2 before and after the block, bit for bit (output and state pool), at
the decode buckets, on one rank's GDN shapes: 1 key head, 4 value heads of
128, an [8192, 1408] in_proj, a [512, 8192] out_proj, verify windows of 4."""

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
import pytest

from vllm_torchtpu.kernels.gdn.v3 import wrapper as gdn_v3_wrapper
from vllm_torchtpu.kernels.megablox.gmm_v2 import gmm_v2
from vllm_torchtpu.layers.core import gdn_attention

NSEQ, DIM, NV, DV, WIDTH, OUT, HIDDEN = 32, 768, 4, 128, 1408, 8192, 8192
KW = dict(
    n_kq=1,
    n_v=NV,
    d_k=128,
    d_v=DV,
    kernel_size=4,
    pool_block_tokens=640,
    norm_eps=1e-6,
    recurrent_state_dtype=jnp.float32,
    num_spec_tokens=3,
)


@pytest.fixture(autouse=True)
def _served_pool_layout(monkeypatch):
    # The served pool layout: sequence along lanes, 128-token pages under
    # 640-token GDN blocks (the pool shapes below).
    monkeypatch.setenv("VLLM_KV_CACHE_LAYOUT", "HND")


def _operands(num_reqs: int, rows: int, prefill: int):
    rng = np.random.default_rng(num_reqs)
    blocks_needed = 4 * num_reqs + 3
    blocks = rng.permutation(np.arange(1, blocks_needed))[: 4 * num_reqs]
    blocks = blocks.reshape(num_reqs, 4)
    qsl = np.full(NSEQ + 1, 4 * num_reqs + prefill, np.int32)
    qsl[: num_reqs + 1] = np.arange(num_reqs + 1) * 4
    state_idx = np.zeros(NSEQ, np.int32)
    state_idx[:num_reqs] = blocks[:, 0]
    ckpt = np.zeros((NSEQ, 4), np.int32)
    ckpt[:num_reqs] = blocks
    seq_lens = np.zeros(NSEQ, np.int32)
    seq_lens[:num_reqs] = 26000 + rng.integers(0, 4000, num_reqs)
    if prefill:
        state_idx[num_reqs] = ckpt[num_reqs] = blocks_needed - 1
        seq_lens[num_reqs] = 70000 + prefill
    n_seqs = num_reqs + (1 if prefill else 0)
    read_off = np.zeros(NSEQ, np.int32)
    read_off[:num_reqs] = rng.integers(0, 4, num_reqs)
    x = np.clip(rng.standard_normal((rows, WIDTH)), -4, 4)
    x[:, DIM + NV * DV + 2 * NV :] = 0
    hidden = rng.standard_normal((rows, HIDDEN))
    w_in = np.clip(rng.standard_normal((HIDDEN, WIDTH)) * 64, -448, 448)
    w_in[:, DIM + NV * DV + 2 * NV :] = 0
    pool = rng.standard_normal((blocks_needed * 5, 2, 64, 4, 128)) * 0.1
    w_out = np.clip(rng.standard_normal((NV * DV, OUT)) * 64, -448, 448)
    return (
        dict(
            mixed_qkvzba=jnp.asarray(x, jnp.bfloat16),
            recurrent_state=jnp.asarray(pool.astype(ml_dtypes.float8_e4m3fn)),
            conv_weight_t=jnp.asarray(
                rng.standard_normal((4, 1, DIM)) * 0.3, jnp.float32
            ),
            conv_bias=None,
            A_log=jnp.asarray(rng.standard_normal(NV), jnp.float32),
            dt_bias=jnp.asarray(rng.standard_normal(NV), jnp.float32),
            norm_weight=jnp.asarray(1 + 0.1 * rng.standard_normal(DV), jnp.bfloat16),
            query_start_loc=jnp.asarray(qsl),
            state_indices=jnp.asarray(state_idx),
            distribution=jnp.asarray([num_reqs, n_seqs, n_seqs], jnp.int32),
            seq_lens=jnp.asarray(seq_lens),
            read_offsets=jnp.asarray(read_off),
            ckpt_indices=jnp.asarray(ckpt),
        ),
        (
            jnp.asarray(w_out, jnp.float8_e4m3fn),
            jnp.asarray(rng.uniform(1e-4, 4e-4, (1, 1, 1, OUT)), jnp.float32),
        ),
        (
            jnp.asarray(hidden, jnp.bfloat16),
            jnp.asarray(w_in, jnp.float8_e4m3fn),
            jnp.asarray(
                rng.uniform(1e-4, 4e-4, (1, HIDDEN // 512, 1, WIDTH)), jnp.float32
            ),
        ),
    )


def _gmm(x, w, s):
    """quantized_matmul's blockwise gmm_v2 call."""
    return gmm_v2(
        lhs=x,
        rhs=w[None],
        group_sizes=jnp.array([x.shape[0]], jnp.int32),
        rhs_scale=s,
        group_offset=jnp.array([0], jnp.int32),
        preferred_element_type=x.dtype,
        maybe_quantize_lhs=True,
        zero_initialize=True,
    )


_CELLS = [(1, 64, 0), (5, 64, 0), (16, 64, 0), (9, 64, 20), (19, 128, 0)]


def _assert_bitwise(got, want):
    for g, w in zip(got, want, strict=True):
        assert g.shape == w.shape and g.dtype == w.dtype
        np.testing.assert_array_equal(
            np.asarray(g).view(np.uint8), np.asarray(w).view(np.uint8)
        )


@pytest.mark.tpu_test
@pytest.mark.parametrize("num_reqs, rows, prefill", _CELLS)
def test_out_proj_epilogue_matches_gmm_v2(num_reqs, rows, prefill):
    ops, (w_out, s_out), _ = _operands(num_reqs, rows, prefill)
    launch = gdn_attention.gdn_block_launch(
        rows, WIDTH, jnp.bfloat16, n_kq=1, n_v=NV, d_k=128, d_v=DV
    )
    assert launch.fuses_out_proj
    assert gdn_v3_wrapper.out_proj_epilogue_supported(rows, *w_out.shape)

    @jax.jit
    def separate(ops, w, s):
        pool, normed = gdn_attention.run_jax_gdn_block_pooled_local(**ops, **KW)
        return pool, _gmm(normed, w, s)

    @jax.jit
    def fused(ops, w, s):
        return gdn_attention.run_jax_gdn_block_pooled_local(
            **ops, out_proj_weight=w, out_proj_scale=s, **KW
        )

    out = fused(ops, w_out, s_out)
    assert out[1].shape == (rows, OUT) and out[1].dtype == jnp.bfloat16
    _assert_bitwise(out, separate(ops, w_out, s_out))


@pytest.mark.tpu_test
@pytest.mark.parametrize("num_reqs, rows, prefill", _CELLS)
def test_in_proj_prologue_matches_gmm_v2(num_reqs, rows, prefill):
    ops, (w_out, s_out), (hidden, w_in, s_in) = _operands(num_reqs, rows, prefill)
    assert gdn_v3_wrapper.in_proj_prologue_supported(rows, *w_in.shape, hidden.dtype)

    @jax.jit
    def separate(ops, hidden, w_in, s_in, w_out, s_out):
        ops = dict(ops, mixed_qkvzba=_gmm(hidden, w_in, s_in))
        pool, normed = gdn_attention.run_jax_gdn_block_pooled_local(**ops, **KW)
        return pool, _gmm(normed, w_out, s_out)

    @jax.jit
    def fused(ops, hidden, w_in, s_in, w_out, s_out):
        ops = dict(ops, mixed_qkvzba=hidden)
        return gdn_attention.run_jax_gdn_block_pooled_local(
            **ops,
            out_proj_weight=w_out,
            out_proj_scale=s_out,
            in_proj_weight=w_in,
            in_proj_scale=s_in,
            **KW,
        )

    args = (ops, hidden, w_in, s_in, w_out, s_out)
    _assert_bitwise(fused(*args), separate(*args))
