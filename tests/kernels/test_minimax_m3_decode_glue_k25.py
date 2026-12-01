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
"""TPU_MINIMAX_M3_DECODE_GLUE_K25: every token gives the same bits as the
flag off (merge weighting kernel, one-hot index fold, k-major MoE counting
sort, group-size valid count)."""

import subprocess
import sys
import textwrap

import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402

from vllm_torchtpu.kernels.megablox import moe_onehot_bounded as mob  # noqa: E402
from vllm_torchtpu.layers.core import fused_moe_gmm as fmg  # noqa: E402
from vllm_torchtpu.models.minimax_m3.kernels import msa  # noqa: E402
from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp_heads as mdh  # noqa: E402

ENV = "TPU_MINIMAX_M3_DECODE_GLUE_K25"


def _xla_weighted(out, w_tm, out_dtype):
    weight = w_tm.T[..., None]
    x = jnp.where(weight > 0, out.astype(jnp.float32) * weight, 0.0)
    return x.astype(out_dtype)


@pytest.mark.parametrize("tokens", [32, 64, 96])
@pytest.mark.parametrize("out_dtype", [jnp.bfloat16, jnp.float32])
def test_weight_partials_bitwise(tokens, out_dtype):
    rng = np.random.default_rng(tokens)
    heads, d = 32, 128
    out = rng.standard_normal((heads, tokens, d)).astype(np.float32)
    out[3, 5] = np.nan  # a dead partial (weight 0) may hold NaN
    lse = rng.standard_normal((tokens, heads)).astype(np.float32) * 3
    w = np.exp(lse - 2.0)
    w[5, 3] = 0.0
    w[7, 1] = np.nan  # no rank attended: NaN weight -> 0
    out = jnp.asarray(out, jnp.bfloat16)
    w = jnp.asarray(w)
    want = np.asarray(jax.jit(_xla_weighted, static_argnums=2)(out, w, out_dtype))
    got = np.asarray(mdh.weight_partials(out, w, out_dtype=out_dtype, interpret=True))
    assert got.dtype == want.dtype
    assert np.array_equal(got.view(np.uint8), want.view(np.uint8))
    assert not np.isnan(got.astype(np.float32)).any()


_MERGE = textwrap.dedent(
    """
    import os
    os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=4"
    os.environ["JAX_PLATFORMS"] = "cpu"
    import numpy as np, jax, jax.numpy as jnp
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp_heads as H
    dcp, nh, rows, D = 4, 32, 64, 128
    rng = np.random.default_rng(1)
    out = rng.standard_normal((dcp, nh, rows, D)).astype(np.float32)
    lse = (rng.standard_normal((dcp, nh, rows)) * 3 + 5).astype(np.float32)
    dead = rng.uniform(size=(dcp, 1, rows)) < 0.25
    dead[0] = False
    out = np.where(dead[..., None], 0.0, out)
    lse = np.where(dead, -np.inf, lse).astype(np.float32)
    mesh = Mesh(np.array(jax.devices()), ("d",))
    sh = NamedSharding(mesh, P("d"))
    o_d = jax.device_put(jnp.asarray(out, jnp.bfloat16), sh)
    l_d = jax.device_put(jnp.asarray(lse), sh)

    def run(opt, rs):
        os.environ["TPU_MINIMAX_M3_DECODE_GLUE_K25"] = opt
        jax.clear_caches()
        f = jax.shard_map(
            lambda o, l: H.merge_partials(o[0], l[0], "d", rs_out_precision=rs,
                                          interpret=True)[None],
            mesh=mesh, in_specs=(P("d"), P("d")), out_specs=P("d"), check_vma=False)
        return np.asarray(jax.jit(f)(o_d, l_d).astype(jnp.float32))

    for rs in (True, False):
        a, b = run("", rs), run("merge", rs)
        assert np.isfinite(a).all()
        assert np.array_equal(a.view(np.uint32), b.view(np.uint32)), rs
    print("OK")
    """
)


@pytest.mark.timeout(600)
def test_merge_partials_flag_bitwise():
    r = subprocess.run(
        [sys.executable, "-c", _MERGE], capture_output=True, text=True, timeout=600
    )
    assert r.returncode == 0 and "OK" in r.stdout, r.stderr[-3000:]


FOLD_CASES = [
    # decode: 4 requests of 8 rows, 8 padding tokens
    ([128 * 40 + 5, 128 * 15, 128 * 33 + 1, 128 * 13], [8, 8, 8, 8], 40),
    # mixed lengths incl. an empty request, no padding
    ([128 * 20 + 3, 128 * 7, 128 * 9, 128 * 11 + 9], [8, 3, 0, 13], 24),
]


@pytest.mark.parametrize("case", range(len(FOLD_CASES)))
@pytest.mark.parametrize("base", ["gather", "gather+lookup"])
def test_fold_onehot_same_rows(monkeypatch, case, base):
    ctx, q_lens, num_tokens = FOLD_CASES[case]
    mns = 6
    seq_lens = np.zeros(mns, np.int32)
    seq_lens[: len(ctx)] = ctx
    cu = np.zeros(mns + 1, np.int32)
    cu[1 : len(ctx) + 1] = np.cumsum(q_lens)
    cu[len(ctx) + 1 :] = cu[len(ctx)]
    q = jax.random.normal(jax.random.PRNGKey(case), (num_tokens, 2, 128)).astype(
        jnp.bfloat16
    )
    out = {}
    for opt in ("", "fold"):
        monkeypatch.setenv("TPU_MINIMAX_M3_INDEX_FOLD_OPT", base)
        monkeypatch.setenv(ENV, opt)
        f = jax.jit(msa.fold_index_heads)
        jax.clear_caches()
        out[opt] = [np.asarray(x) for x in f(q, jnp.asarray(seq_lens), jnp.asarray(cu))]
    for a, b in zip(out[""], out["fold"]):
        assert a.dtype == b.dtype
        assert np.array_equal(a.view(np.uint8), b.view(np.uint8))


@pytest.mark.parametrize("tokens,topk,experts", [(128, 4, 16), (32, 4, 32), (64, 8, 32)])
def test_counting_sort_kmajor_same_positions(tokens, topk, experts):
    rng = np.random.default_rng(tokens * topk)
    keys = rng.integers(0, experts, (tokens, topk)).astype(np.int32)
    keys[rng.uniform(size=keys.shape) < 0.3] = experts  # non-local routes
    keys = jnp.asarray(keys.reshape(-1))
    f = jax.jit(fmg._counting_sort_positions, static_argnums=(1, 2))
    base = [np.asarray(x) for x in f(keys, experts + 1, 0)]
    got = [np.asarray(x) for x in f(keys, experts + 1, topk)]
    for a, b in zip(base, got):
        assert a.dtype == b.dtype and a.shape == b.shape
        np.testing.assert_array_equal(a, b)
    # the positions are a stable argsort's inverse
    order = np.argsort(np.asarray(keys), kind="stable")
    inv = np.empty_like(order)
    inv[order] = np.arange(order.size)
    np.testing.assert_array_equal(base[0], inv)
    # the bounded kernels' [topk, T] view
    t_view = jax.jit(lambda k: f(k, experts + 1, topk)[0].reshape(tokens, topk).T)(keys)
    np.testing.assert_array_equal(np.asarray(t_view), inv.reshape(tokens, topk).T)


def test_valid_count_sum():
    counts = np.array([3, 0, 7, 1, 5], np.int32)
    assert int(mob._valid_count(counts, True)) == 16
    assert int(mob._valid_count(np.array([9], np.int32), False)) == 9


def test_parse(monkeypatch):
    monkeypatch.setenv(ENV, "merge+fold+kmaj+cnt")
    assert msa.decode_glue_k25() == {"merge", "fold", "kmaj", "cnt"}
    assert fmg._k25_opts() == {"merge", "fold", "kmaj", "cnt"}
    monkeypatch.setenv(ENV, "")
    assert msa.decode_glue_k25() == frozenset()
    assert fmg._k25_opts() == frozenset()
