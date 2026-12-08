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
"""TPU_MINIMAX_M3_DCP_FIXED_OFFSET_MERGE: the DCP heads merge without the LSE
all-gather matches the LSE merge and an f64 reference on an 8-rank CPU mesh
(dead ranks, rows no rank attended, wide LSE spreads), its packed weight sums
survive a bf16 sum, the K25 weighting kernel writes the same packed tensor as
XLA, and a model whose score bound is past the max-free limit refuses it."""

import subprocess
import sys
import textwrap

import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402

from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp_heads as mdh  # noqa: E402


def test_weight_sums_survive_bf16_sum():
    rng = np.random.default_rng(0)
    heads, tokens, ranks = 8, 192, 8
    lse = rng.uniform(-60.0, 60.0, (ranks, heads, tokens)).astype(np.float32)
    weights = np.exp(lse.astype(np.float64))
    packed = [
        mdh._pack_weight_sums(jnp.asarray(w, jnp.float32), jnp.bfloat16)
        for w in weights
    ]
    summed = jnp.sum(jnp.stack(packed), axis=0, dtype=jnp.float32).astype(jnp.bfloat16)
    got = np.asarray(mdh._unpack_weight_sums(summed, tokens), np.float64)
    want = weights.sum(axis=0)
    # one bf16 rounding of each half's sum: ~2**-9 of the total at worst
    assert np.all(np.abs(got / want - 1) < 2.0**-8)
    single = np.asarray(mdh._unpack_weight_sums(packed[0], tokens), np.float64)
    assert np.all(np.abs(single / weights[0] - 1) < 2.0**-15)


@pytest.mark.parametrize("tokens", [64, 192])
@pytest.mark.parametrize("out_dtype", [jnp.bfloat16, jnp.float32])
def test_weight_partials_tail_matches_xla(tokens, out_dtype):
    rng = np.random.default_rng(tokens)
    heads, d = 64, 128
    out = rng.standard_normal((heads, tokens, d)).astype(np.float32)
    out[3, 5] = np.nan  # a dead partial (weight 0) may hold NaN
    w = np.exp(rng.standard_normal((heads, tokens)).astype(np.float32) * 3)
    w[3, 5] = 0.0
    out = jnp.asarray(out, jnp.bfloat16)
    w = jnp.asarray(w)
    tail = mdh._pack_weight_sums(w, out_dtype)
    got = np.asarray(
        mdh.weight_partials(out, w, out_dtype=out_dtype, tail=tail, interpret=True)
    )
    x = jnp.where(w[..., None] > 0, out.astype(jnp.float32) * w[..., None], 0.0)
    want = np.asarray(jnp.concatenate([x.astype(out_dtype), tail], axis=1))
    assert got.shape == (heads, tokens + mdh._FIXED_OFFSET_ROWS, d)
    assert np.array_equal(got.view(np.uint8), want.view(np.uint8))


def test_score_bound_past_max_free_limit_refuses(monkeypatch):
    monkeypatch.setenv("TPU_MINIMAX_M3_DCP_FIXED_OFFSET_MERGE", "1")
    monkeypatch.setattr(mdh, "_fixed_offset_refusal", [])
    out = jnp.zeros((64, 192, 128), jnp.bfloat16)
    mdh.check_fixed_offset_bound(72.2)  # MiniMax-M3.1-Flash, int4 keys
    assert mdh.fixed_offset_merge_applies(out)
    assert not mdh.fixed_offset_merge_applies(jnp.zeros((64, 1024, 128), jnp.bfloat16))
    mdh.check_fixed_offset_bound(75.5)
    assert len(mdh._fixed_offset_refusal) == 1
    assert not mdh.fixed_offset_merge_applies(out)


_MERGE = textwrap.dedent(
    """
    import os
    os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=8"
    os.environ["JAX_PLATFORMS"] = "cpu"
    import numpy as np, jax, jax.numpy as jnp
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp_heads as H
    from vllm_torchtpu.models.minimax_m3.kernels import msa_fp4
    dcp, nh, D = 8, 64, 128
    for rows, spread in ((64, 3.0), (192, 20.0)):
        rng = np.random.default_rng(rows)
        out = rng.standard_normal((dcp, nh, rows, D)).astype(np.float32)
        lse = (rng.standard_normal((dcp, nh, rows)) * spread + 5).astype(np.float32)
        lse[:, :, 7] = rng.uniform(-80, 80, (dcp, nh))  # past the bound's range
        lse = np.clip(lse, -80, 80)
        dead = rng.uniform(size=(dcp, 1, rows)) < 0.25
        dead[:, :, 3] = True  # a row no rank attended (padding)
        dead[0, :, 4:] = False
        out = np.where(dead[..., None], np.nan if rows == 64 else 0.0, out)
        lse = np.where(dead, -np.inf, lse).astype(np.float32)
        out_bf = np.asarray(jnp.asarray(out, jnp.bfloat16).astype(jnp.float32))
        w = np.exp(lse.astype(np.float64) - lse.max(axis=0, initial=-1e300))
        w = np.where(dead, 0.0, w)
        tot = w.sum(axis=0)
        ref = np.where(dead[..., None], 0.0, out_bf).astype(np.float64)
        ref = (ref * w[..., None]).sum(axis=0) / np.where(tot > 0, tot, 1)[..., None]
        hadamard = msa_fp4.hadamard(D) / D
        ref = ref @ hadamard  # unrotated [H, T, D]
        ref = ref.reshape(dcp, nh // dcp, rows, D).transpose(0, 2, 1, 3)
        mesh = Mesh(np.array(jax.devices()), ("d",))
        sh = NamedSharding(mesh, P("d"))
        o_d = jax.device_put(jnp.asarray(out, jnp.bfloat16), sh)
        l_d = jax.device_put(jnp.asarray(lse), sh)

        def run(fixed, k25, rs=True):
            os.environ["TPU_MINIMAX_M3_DCP_FIXED_OFFSET_MERGE"] = fixed
            os.environ["TPU_MINIMAX_M3_DECODE_GLUE_K25"] = k25
            jax.clear_caches()
            f = jax.shard_map(
                lambda o, l: H.merge_partials(o[0], l[0], "d", rs_out_precision=rs,
                                              interpret=True)[None],
                mesh=mesh, in_specs=(P("d"), P("d")), out_specs=P("d"),
                check_vma=False)
            return np.asarray(jax.jit(f)(o_d, l_d).astype(jnp.float32))

        base = run("0", "")
        scale = np.abs(ref).max()
        err_base = np.abs(base - ref).max() / scale
        for rs in (True, False):
            fixed = run("1", "", rs)
            assert np.isfinite(fixed).all()
            assert np.all(fixed[:, 3] == 0)  # nobody attended row 3
            err = np.abs(fixed - ref).max() / scale
            print(rows, rs, "rel err base", err_base, "fixed", err)
            assert err < 2.0**-6 and err < 3 * err_base, (err, err_base)
            k25 = run("1", "merge", rs)
            assert np.array_equal(fixed.view(np.uint32), k25.view(np.uint32))
    print("OK")
    """
)


@pytest.mark.timeout(900)
def test_merge_matches_lse_merge():
    r = subprocess.run(
        [sys.executable, "-c", _MERGE], capture_output=True, text=True, timeout=900
    )
    assert r.returncode == 0 and "OK" in r.stdout, r.stderr[-3000:] + r.stdout[-2000:]
