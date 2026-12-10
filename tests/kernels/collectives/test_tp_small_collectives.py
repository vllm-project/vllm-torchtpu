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
"""The Pallas small collectives on 16-bit tensors and the small
reduce-scatter (interpret mode over 8 CPU devices), and the MiniMax M3 DCP
merge / query and K/V gathers that use them
(TPU_MINIMAX_M3_DCP_MERGE_RS_PALLAS_MAX_TOKENS,
TPU_MINIMAX_M3_DCP_Q_GATHER_PALLAS_MAX_TOKENS,
TPU_MINIMAX_M3_DCP_KV_GATHER_PALLAS_MAX_TOKENS)."""

import functools

import numpy as np
import pytest

jax = pytest.importorskip("jax")

import jax.numpy as jnp  # noqa: E402
from jax.experimental import pallas as pl  # noqa: E402
from jax.experimental.pallas import tpu as pltpu  # noqa: E402
from jax.sharding import Mesh  # noqa: E402
from jax.sharding import PartitionSpec as P  # noqa: E402

from vllm_torchtpu.kernels.collectives import tp_all_reduce as kernel  # noqa: E402

N = 8


@pytest.fixture
def interpret(monkeypatch):
    if len(jax.devices()) < N:
        pytest.skip("needs XLA_FLAGS=--xla_force_host_platform_device_count=8")
    monkeypatch.setattr(
        kernel.pl,
        "pallas_call",
        functools.partial(pl.pallas_call, interpret=pltpu.InterpretParams()),
    )
    kernel._gather_call.cache_clear()
    kernel._reduce_scatter_call.cache_clear()
    yield
    kernel._gather_call.cache_clear()
    kernel._reduce_scatter_call.cache_clear()


def _dcp_mesh():
    # A size-1 lane axis next to the gathered one, as the DCP mesh.
    return Mesh(np.array(jax.devices()[:N]).reshape(1, N), ("lane", "dcp"))


def _run(body, *xs):
    f = jax.shard_map(
        body,
        mesh=_dcp_mesh(),
        in_specs=(P("dcp"),) * len(xs),
        out_specs=P("dcp"),
        check_vma=False,
    )
    return np.asarray(jax.jit(f)(*xs))


def test_all_gather_small_bf16_heads(interpret):
    """bf16 query heads [T, Hl, D] gathered head-major: XLA's gather along
    heads, transposed, bit for bit."""
    t, hl, d = 16, 2, 128
    q = jax.random.normal(jax.random.key(0), (N * t, hl, d), jnp.bfloat16)

    def body(x):
        rank = jax.lax.axis_index("dcp")
        got = kernel.all_gather_small(x.transpose(1, 0, 2), rank, N, axis="dcp")
        want = jax.lax.all_gather(x, "dcp", axis=1, tiled=True).transpose(1, 0, 2)
        return jnp.all(got == want)[None]

    assert _run(body, q).all()


@pytest.mark.parametrize(
    "shape,dtype",
    [
        ((N * 2, 8, 128), jnp.bfloat16),
        ((N, 48, 128), jnp.bfloat16),
        ((N, 8, 128), jnp.float32),
    ],
)
def test_reduce_scatter_small_sums_in_rank_order(interpret, shape, dtype):
    xs = jax.random.normal(jax.random.key(1), (N * shape[0], *shape[1:]), jnp.float32)
    xs = xs.astype(dtype)

    def body(x):
        rank = jax.lax.axis_index("dcp")
        return kernel.reduce_scatter_small(x, rank, N, axis="dcp")

    got = _run(body, xs).reshape(N, shape[0] // N, *shape[1:])
    per_rank = np.asarray(xs.astype(jnp.float32))
    per_rank = per_rank.reshape(N, N, shape[0] // N, *shape[1:])
    acc = per_rank[0].copy()
    for r in range(1, N):
        acc = acc + per_rank[r]  # f32, rank order
    want = np.asarray(jnp.asarray(acc).astype(dtype))
    np.testing.assert_array_equal(got.astype(np.float32), want.astype(np.float32))


def test_reduce_scatter_small_refuses_padding():
    with pytest.raises(ValueError):
        kernel.reduce_scatter_small(
            jnp.zeros((N * 3, 5), jnp.bfloat16), jnp.zeros((1,), jnp.int32), N
        )


def test_reduce_scatter_small_many(interpret):
    """Several tensors of different dtypes in one call: each as alone."""
    a = jax.random.normal(jax.random.key(4), (N * N * 2, 8, 128), jnp.bfloat16)
    b = jax.random.normal(jax.random.key(5), (N * N * 8, 128), jnp.float32)

    def body(x, y):
        rank = jax.lax.axis_index("dcp")
        got = kernel.reduce_scatter_small_many((x, y), rank, N, axis="dcp")
        want = (
            kernel.reduce_scatter_small(x, rank, N, axis="dcp"),
            kernel.reduce_scatter_small(y, rank, N, axis="dcp"),
        )
        return jnp.stack(
            [jnp.all(g == w) for g, w in zip(got, want)]
        ).reshape(1, 2)

    assert _run(body, a, b).all()


@pytest.mark.parametrize(
    "glue,t", [("", 16), ("merge+unrot", 16), ("merge+unrot", 64)]
)
def test_fixed_offset_merge_pallas_rs_matches_xla(interpret, monkeypatch, glue, t):
    """TPU_MINIMAX_M3_DCP_MERGE_RS_PALLAS_MAX_TOKENS: the fixed-offset merge
    through the Pallas reduce-scatter equals XLA's within bf16 rounding of
    the sums (XLA sums bf16 in its own order, the kernel in f32)."""
    from vllm_torchtpu import envs
    from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp_heads as heads

    monkeypatch.setenv("TPU_MINIMAX_M3_DCP_FIXED_OFFSET_MERGE", "1")
    monkeypatch.setenv("TPU_MINIMAX_M3_DECODE_GLUE_K25", glue)
    h, d = 8 * N, 128
    out = jax.random.normal(jax.random.key(2), (N * h, t, d), jnp.float32)
    out = out.astype(jnp.bfloat16)
    lse = jax.random.normal(jax.random.key(3), (N * h, t), jnp.float32) * 2.0
    lse = lse.at[:h, :4].set(-jnp.inf)  # rank 0 attended nothing for 4 rows

    def merge(limit):
        monkeypatch.setenv("TPU_MINIMAX_M3_DCP_MERGE_RS_PALLAS_MAX_TOKENS", str(limit))
        assert limit == envs.TPU_MINIMAX_M3_DCP_MERGE_RS_PALLAS_MAX_TOKENS

        def body(o, lse_):
            assert heads.fixed_offset_merge_applies(o)
            rank = jax.lax.axis_index("dcp")
            return heads.merge_partials(
                o, lse_, "dcp", rs_out_precision=True, rank=rank, interpret=True
            )

        return _run(body, out, lse).astype(np.float32)

    base, pallas = merge(0), merge(64)
    assert np.isfinite(pallas).all()
    atol = 2**-6 * np.abs(base).max()
    np.testing.assert_allclose(pallas, base, rtol=2**-6, atol=atol)


@pytest.mark.parametrize("shape", [(1, 3, 3, 128), (1, 16, 384)])
def test_all_gather_small_bf16_pairs_as_words(interpret, shape):
    """`ops.msa._gather_kv_rows`: a replica-split bf16 part ``[1, ...]``
    gathered as 32-bit words (bf16 pairs of the last dim) and viewed back
    equals XLA's all-gather of the part along dim 0."""
    xs = jax.random.normal(jax.random.key(6), (N * shape[0], *shape[1:]), jnp.bfloat16)

    def body(x):
        rank = jax.lax.axis_index("dcp")
        words = jax.lax.bitcast_convert_type(
            x.reshape(*x.shape[:-1], x.shape[-1] // 2, 2), jnp.uint32
        )
        got = kernel.all_gather_small(words, rank, N, axis="dcp")
        got = jax.lax.bitcast_convert_type(got, jnp.bfloat16).reshape(N, *x.shape[1:])
        return jnp.all(got == jax.lax.all_gather(x, "dcp", axis=0, tiled=True))[None]

    assert _run(body, xs).all()
