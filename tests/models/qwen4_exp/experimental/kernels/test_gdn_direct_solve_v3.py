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
"""CPU parity tests for the default-off VLLM_TPU_GDN_DIRECT_SOLVE path (Caslyn
Tonelli's GDN v3 direct-solve stack)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import pallas as pl

from vllm_torchtpu.models.qwen4_exp.experimental.kernels.gdn_v3 import (
    compute_conv1d,
    compute_gdn,
    config,
    wrapper,
)


def _make_cfg(
    num_kq_heads: int = 2,
    num_v_heads: int = 16,
    kq_head_dim: int = 64,
    v_head_dim: int = 128,
    chunk_size: int = 32,
    compute_dtype: jnp.dtype = jnp.float32,
    attention_mode: config.AttentionMode = config.AttentionMode.GDN,
    direct_solve: bool = False,
    chunk_pair: bool = False,
) -> config.GDNConfig:
    dim_size = 2 * num_kq_heads * kq_head_dim + num_v_heads * v_head_dim
    tile_size = 2 * chunk_size if chunk_pair else chunk_size
    return config.GDNConfig(
        mode=config.GDNMode.PER_SEQ,
        dtypes=config.Dtypes(
            act_in=compute_dtype,
            act_out=compute_dtype,
            compute=compute_dtype,
            recurrent_state=jnp.float32,
            conv_state=jnp.float32,
        ),
        batch_size=tile_size,
        dim_size=dim_size,
        kernel_size=4,
        tile_size=tile_size,
        num_kq_heads=num_kq_heads,
        num_v_heads=num_v_heads,
        kq_head_dim=kq_head_dim,
        v_head_dim=v_head_dim,
        attention_mode=attention_mode,
        direct_solve=direct_solve,
        chunk_pair=chunk_pair,
    )


@pytest.mark.parametrize(
    "chunk,block_size",
    [(8, 8), (16, 8), (32, 8), (32, 16), (64, 8), (64, 16), (23, 8), (23, 16)],
)
def test_solve_triangular_rhs_matches_linalg_solve(chunk: int, block_size: int):
    rng = np.random.default_rng(100 + chunk * 7 + block_size)
    num_heads, rhs_width = 4, 16
    raw = rng.standard_normal((num_heads, chunk, chunk)).astype(np.float32) * 0.1
    strict_lower = np.tril(raw, k=-1)
    rhs = rng.standard_normal((num_heads, chunk, rhs_width)).astype(np.float32)

    got = compute_gdn.solve_triangular_rhs(
        jnp.asarray(strict_lower), jnp.asarray(rhs), block_size=block_size
    )
    eye = np.broadcast_to(np.eye(chunk, dtype=np.float32), strict_lower.shape)
    ref = jnp.linalg.solve(jnp.asarray(eye + strict_lower), jnp.asarray(rhs))
    np.testing.assert_allclose(np.asarray(got), np.asarray(ref), rtol=1e-5, atol=1e-5)


def test_gdn_triangular_block_size_floor():
    for n_v, expected_off, expected_on in [
        (4, 16, 16),
        (8, 16, 16),
        (16, 8, 8),
        (24, 4, 8),
        (32, 4, 8),
        (48, 2, 8),
        (64, 2, 8),
    ]:
        cfg_off = _make_cfg(num_kq_heads=2, num_v_heads=n_v, direct_solve=False)
        cfg_on = _make_cfg(num_kq_heads=2, num_v_heads=n_v, direct_solve=True)
        assert cfg_off.triangular_block_size == expected_off
        assert cfg_on.triangular_block_size == expected_on
    kda_off = _make_cfg(
        num_kq_heads=2,
        num_v_heads=32,
        attention_mode=config.AttentionMode.KDA,
        direct_solve=False,
    )
    kda_on = _make_cfg(
        num_kq_heads=2,
        num_v_heads=32,
        attention_mode=config.AttentionMode.KDA,
        direct_solve=True,
    )
    assert kda_on.triangular_block_size == kda_off.triangular_block_size


@pytest.mark.parametrize("v_per_kq", [1, 2, 3, 4, 8])
@pytest.mark.parametrize("v_head_dim", [64, 128])
def test_dot_kq_with_v_heads_matches_naive(v_per_kq: int, v_head_dim: int):
    rng = np.random.default_rng(7 + v_per_kq * 13 + v_head_dim)
    num_kq = 2
    num_v = num_kq * v_per_kq
    m, k = 16, 32
    a = jnp.asarray(rng.standard_normal((num_kq, m, k)).astype(np.float32))
    b = jnp.asarray(rng.standard_normal((num_v, k, v_head_dim)).astype(np.float32))
    got = compute_gdn._dot_kq_with_v_heads(a, b, (((2,), (1,)), ((0,), (0,))))
    a_rep = jnp.repeat(a, v_per_kq, axis=0)
    ref = jax.lax.dot(
        a_rep,
        b,
        dimension_numbers=(((2,), (1,)), ((0,), (0,))),
        preferred_element_type=jnp.float32,
    )
    np.testing.assert_allclose(np.asarray(got), np.asarray(ref), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize(
    "num_kq,num_v,kq_dim,v_dim,chunk,real_size,chunk_pair",
    [
        (2, 16, 32, 128, 32, 32, False),  # Qwen3.8-like 8:1 group, paired V heads
        (1, 8, 32, 128, 32, 20, False),  # Partial masked tail
        (1, 8, 32, 128, 32, 12, False),  # Short real tail
        (2, 6, 32, 64, 16, 16, False),  # Odd v_per_kq=3, non-128 v_head_dim guard
        (2, 16, 32, 128, 16, 32, True),  # chunk_pair full two chunks
        (1, 8, 32, 128, 16, 22, True),  # chunk_pair with partly masked second chunk
    ],
)
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.bfloat16])
def test_chunked_gdn_direct_solve_matches_stock(
    num_kq, num_v, kq_dim, v_dim, chunk, real_size, chunk_pair, dtype
):
    aligned_v = 128
    tile = 2 * chunk if chunk_pair else chunk
    seed = num_v * 31 + real_size * 7 + (1 if dtype == jnp.bfloat16 else 0)
    rng = np.random.default_rng(seed)
    cfg_off = _make_cfg(
        num_kq_heads=num_kq,
        num_v_heads=num_v,
        kq_head_dim=kq_dim,
        v_head_dim=v_dim,
        chunk_size=chunk,
        compute_dtype=dtype,
        direct_solve=False,
        chunk_pair=chunk_pair,
    )
    cfg_on = _make_cfg(
        num_kq_heads=num_kq,
        num_v_heads=num_v,
        kq_head_dim=kq_dim,
        v_head_dim=v_dim,
        chunk_size=chunk,
        compute_dtype=dtype,
        direct_solve=True,
        chunk_pair=chunk_pair,
    )
    q = jnp.asarray(
        rng.standard_normal((1, num_kq, tile, kq_dim)).astype(np.float32) * 0.5
    )
    k = jnp.asarray(
        rng.standard_normal((1, num_kq, tile, kq_dim)).astype(np.float32) * 0.5
    )
    v = jnp.asarray(
        rng.standard_normal((1, num_v, tile, v_dim)).astype(np.float32) * 0.5
    )
    b = jnp.asarray(
        rng.standard_normal((1, 1, tile, aligned_v)).astype(np.float32) * 0.5
    )
    a = jnp.asarray(
        rng.standard_normal((1, 1, tile, aligned_v)).astype(np.float32) * 0.3
    )
    s0 = jnp.asarray(
        rng.standard_normal((1, num_v, kq_dim, v_dim)).astype(np.float32) * 0.2
    )
    a_log = jnp.asarray(rng.uniform(-2.0, -0.5, size=(aligned_v,)).astype(np.float32))
    dt_bias = jnp.asarray(rng.uniform(-0.5, 0.5, size=(aligned_v,)).astype(np.float32))
    real_sizes = jnp.asarray([real_size], dtype=jnp.int32)

    out_off, st_off = compute_gdn.chunked_gdn(
        real_sizes, q, k, v, b, a, s0, a_log, dt_bias, cfg_off
    )
    out_on, st_on = compute_gdn.chunked_gdn(
        real_sizes, q, k, v, b, a, s0, a_log, dt_bias, cfg_on
    )

    tol = 2e-2 if dtype == jnp.bfloat16 else 1e-4
    np.testing.assert_allclose(
        np.asarray(out_on), np.asarray(out_off), rtol=tol, atol=tol
    )
    np.testing.assert_allclose(
        np.asarray(st_on), np.asarray(st_off), rtol=tol, atol=tol
    )
    assert np.isfinite(np.asarray(out_on)).all()
    assert np.isfinite(np.asarray(st_on)).all()
    if real_size < tile:
        np.testing.assert_array_equal(np.asarray(out_on)[:, real_size:], 0.0)


def test_default_flag_off_keeps_kernel_name():
    cfg_off = _make_cfg(chunk_size=128, direct_solve=False)
    cfg_on = _make_cfg(chunk_size=128, direct_solve=True)
    name_off = cfg_off.get_kernel_name()
    assert "_ds" not in name_off
    assert "direct_solve" not in cfg_off.get_metadata()
    assert cfg_on.get_kernel_name() == f"{name_off}_ds"
    assert cfg_on.get_metadata().get("direct_solve") is True


def test_pick_conv_state_matches_select_loop():
    """`_pick_conv_state` equals `causal_conv1d`'s window-1 state for every
    real size of a PER_SEQ tile, empty and full included."""
    cfg = _make_cfg(
        num_kq_heads=1,
        num_v_heads=1,
        kq_head_dim=8,
        v_head_dim=112,
        direct_solve=True,
    )
    chunk, kprev, dim = cfg.chunk_size, cfg.prev_kernel_size, cfg.dim_size
    rng = np.random.default_rng(5)
    prev = jnp.asarray(rng.standard_normal((1, kprev, 1, dim)).astype(np.float32))
    rows = jnp.asarray(rng.standard_normal((1, chunk, 1, dim)).astype(np.float32))
    weight = jnp.zeros((cfg.kernel_size, 1, dim), jnp.float32)

    def pick(size_ref, prev_ref, rows_ref, out_ref):
        out_ref[...] = wrapper._pick_conv_state(
            size_ref[0], prev_ref[...], rows_ref, cfg
        )

    for real_size in range(chunk + 1):
        size = jnp.asarray([real_size], jnp.int32)
        got = pl.pallas_call(
            pick,
            out_shape=jax.ShapeDtypeStruct((1, 1, kprev, 1, dim), jnp.float32),
            interpret=True,
        )(size, prev, rows)
        _, want = compute_conv1d.causal_conv1d(
            size, jnp.concatenate([prev, rows], axis=1), weight, None, cfg
        )
        np.testing.assert_array_equal(np.asarray(got), np.asarray(want))
