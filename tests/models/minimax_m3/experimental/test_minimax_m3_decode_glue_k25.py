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
"""decode_glue_k25: every token gives the same bits as the
flag off (merge weighting kernel, one-hot index fold)."""

import subprocess
import sys
import textwrap

import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402

from vllm_torchtpu.models.minimax_m3.experimental import plan as model_plan
from vllm_torchtpu.models.minimax_m3.experimental.kernels import msa  # noqa: E402
from vllm_torchtpu.models.minimax_m3.experimental.kernels import (
    msa_dcp_heads as mdh,  # noqa: E402
)

SLOT = "decode_glue_k25"


def _xla_weighted(out, w_tm, out_dtype):
    weight = w_tm.T[..., None]
    x = jnp.where(weight > 0, out.astype(jnp.float32) * weight, 0.0)
    return x.astype(out_dtype)


@pytest.mark.parametrize("tokens", [32, 64, 96, 128])
@pytest.mark.parametrize("out_dtype", [jnp.bfloat16, jnp.float32])
@pytest.mark.parametrize("block", [32, 8])
def test_weight_partials_bitwise(tokens, out_dtype, block):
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
    got = np.asarray(
        mdh.weight_partials(
            out, w.T, out_dtype=out_dtype, block=block, interpret=True,
        )
    )  # fmt: skip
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
    from vllm_torchtpu.models.minimax_m3.experimental.kernels import msa_dcp_heads as H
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
        from vllm_torchtpu.models.minimax_m3.experimental import plan as model_plan
        model_plan.pin_value("decode_glue_k25", opt)
        jax.clear_caches()
        f = jax.shard_map(
            lambda o, l: H.merge_partials(o[0], l[0], "d", rs_out_precision=rs,
                                          interpret=True)[None],
            mesh=mesh, in_specs=(P("d"), P("d")), out_specs=P("d"), check_vma=False)
        return np.asarray(jax.jit(f)(o_d, l_d).astype(jnp.float32))

    for rs in (True, False):
        a = run("", rs)
        assert np.isfinite(a).all()
        for opt in ("merge",):
            b = run(opt, rs)
            assert np.array_equal(a.view(np.uint32), b.view(np.uint32)), (rs, opt)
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
        model_plan.pin_value("index_fold_opt", base, monkeypatch)
        model_plan.pin_value(SLOT, opt, monkeypatch)
        f = jax.jit(msa.fold_index_heads)
        jax.clear_caches()
        out[opt] = [np.asarray(x) for x in f(q, jnp.asarray(seq_lens), jnp.asarray(cu))]
    for a, b in zip(out[""], out["fold"]):
        assert a.dtype == b.dtype
        assert np.array_equal(a.view(np.uint8), b.view(np.uint8))


def test_parse(monkeypatch):
    model_plan.pin_value(SLOT, "merge+fold", monkeypatch)
    assert msa.decode_glue_k25() == {"merge", "fold"}
    model_plan.pin_value(SLOT, "", monkeypatch)
    assert msa.decode_glue_k25() == frozenset()


def test_merge_gate():
    def fits(t):
        return mdh._weight_partials_fits(jnp.zeros((32, t, 128), jnp.bfloat16))

    assert [fits(t) for t in (32, 48, 64, 96, 128, 1024, 2048)] == [
        False, False, True, True, True, True, False,
    ]


def test_weight_block_heads():
    # Blocks within 2 MiB: 32 heads up to 256 bf16 rows, 8 heads at 1024
    # (wide decode, 64 heads at DCP 8: 8 MiB blocks ran out of scoped VMEM).
    bh = mdh._weight_block_heads
    assert bh(32, 128, 128, 2, 32) == 32
    assert bh(64, 256, 128, 2, 32) == 32
    assert bh(64, 512, 128, 2, 32) == 16
    assert bh(64, 1024, 128, 2, 32) == 8
    assert bh(64, 1024, 128, 4, 32) == 8
    assert bh(32, 128, 128, 4, 8) == 8
    assert bh(24, 64, 128, 2, 32) == 24


@pytest.mark.parametrize("tokens", [512, 1024])
def test_weight_partials_bitwise_wide(tokens):
    rng = np.random.default_rng(tokens)
    heads, d = 64, 128
    out = jnp.asarray(rng.standard_normal((heads, tokens, d)), jnp.bfloat16)
    w = jnp.asarray(np.exp(rng.standard_normal((tokens, heads)) * 3 - 2.0), jnp.float32)
    want = np.asarray(jax.jit(_xla_weighted, static_argnums=2)(out, w, jnp.bfloat16))
    got = np.asarray(mdh.weight_partials(out, w.T, out_dtype=jnp.bfloat16, interpret=True))
    assert np.array_equal(got.view(np.uint8), want.view(np.uint8))
