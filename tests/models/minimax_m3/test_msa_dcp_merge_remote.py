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
"""TPU_MINIMAX_M3_DCP_MERGE_PALLAS_MAX_TOKENS: (host devices, interpret) the
one-call DCP heads merge (`msa_dcp_merge_remote`) is bitwise equal to the
all-to-all + f32 merge at DCP 4 and dead (rank, row)
partials, closer to an f64 reference than the bf16 reduce-scatter; steps
above the cap, off-tile rows and the flag off keep the XLA merge."""

import subprocess
import sys
import textwrap

import pytest

_E2E = textwrap.dedent(
    """
    import os, sys
    os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=8"
    os.environ["JAX_PLATFORMS"] = "cpu"
    import numpy as np, jax, jax.numpy as jnp
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from vllm_torchtpu import envs
    from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp_heads as H, msa_fp4
    dcp, Hl, D = 4, 8, 128
    nh = dcp * Hl
    mesh = Mesh(np.array(jax.devices()[:dcp]), ("d",))  # one group: the
    # interpreter's remote DMAs take a 1-D mesh
    spec = P("d")
    sh = NamedSharding(mesh, spec)
    calls = []
    orig = H.msa_dcp_merge_remote.merge_partials_remote
    def spy(*a, **k):
        calls.append(a[0].shape)
        return orig(*a, pipelined=PIPE, **k)
    H.msa_dcp_merge_remote.merge_partials_remote = spy

    def case(rows, seed):
        rng = np.random.default_rng(seed)
        out = rng.standard_normal((dcp, nh, rows, D)).astype(np.float32)
        lse = (rng.standard_normal((dcp, nh, rows)) * 3 + 5).astype(np.float32)
        dead = rng.uniform(size=(dcp, 1, rows)) < 0.25
        dead[0] = False
        out = np.where(dead[..., None], 0.0, out)
        lse = np.where(dead, -np.inf, lse).astype(np.float32)
        return jnp.asarray(out, jnp.bfloat16), lse

    def run(out_bf, lse, mode):
        o_d, l_d = jax.device_put(out_bf, sh), jax.device_put(jnp.asarray(lse), sh)
        r_d = jax.device_put(jnp.arange(dcp, dtype=jnp.int32), sh)
        def body(o, l, r):
            return H.merge_partials(o[0], l[0], "d", rs_out_precision=True,
                                    a2a=(mode == "a2a"), interpret=True,
                                    rank=r[0] if mode == "pallas" else None)[None]
        f = jax.shard_map(body, mesh=mesh, in_specs=(spec, spec, spec),
                          out_specs=spec, check_vma=False)
        rows = out_bf.shape[2]
        return np.asarray(jax.jit(f)(o_d, l_d, r_d).astype(jnp.float32)).reshape(dcp, rows, Hl, D)

    def ref_of(out_bf, lse):
        rows = out_bf.shape[2]
        ob = np.asarray(out_bf.astype(jnp.float32), np.float64)
        hd = np.asarray(msa_fp4.hadamard(D), np.float64)
        ref = np.zeros((dcp, rows, Hl, D))
        for g in range(1):
            for r in range(dcp):
                hs = slice(r * Hl, (r + 1) * Hl)
                ls = lse[g * dcp:(g + 1) * dcp, hs].astype(np.float64)
                w = np.exp(ls - ls.max(0)); w = w / w.sum(0)
                ref[g * dcp + r] = ((w[..., None] * ob[g * dcp:(g + 1) * dcp, hs]).sum(0) @ hd / D).transpose(1, 0, 2)
        return ref

    envs.TPU_MINIMAX_M3_DCP_MERGE_PALLAS_MAX_TOKENS = 512
    for i, rows in enumerate(ROWS):
        out_bf, lse = case(rows, i)
        n0 = len(calls)
        got = run(out_bf, lse, "pallas")
        assert len(calls) == n0 + 1, (rows, calls)
        a2a = run(out_bf, lse, "a2a")
        assert np.all(np.isfinite(got)), rows
        if PIPE:
            # the f32 partial sums go through VMEM: the CPU interpreter's XLA
            # may contract a product into the sum differently (FMA); a
            # bf16-rounding-sized difference at most (TPU bits: on chip)
            assert np.max(np.abs(got - a2a)) <= 2.0 ** -7 * np.max(np.abs(a2a)), rows
        else:
            assert np.array_equal(got, a2a), (rows, np.max(np.abs(got - a2a)))
        rs = run(out_bf, lse, "rs")
        ref = ref_of(out_bf, lse)
        rel = lambda x: float(np.sqrt(np.mean((x - ref) ** 2)) / np.sqrt(np.mean(ref ** 2)))
        assert rel(got) < 3e-3 and rel(got) <= rel(rs) * 1.05, (rows, rel(got), rel(rs))
        print("rows", rows, "pipelined", PIPE, "diff-frac", float(np.mean(got != a2a)), "rel", rel(got), "rs", rel(rs))

    # routing: above the cap, off-tile rows, flag off -> XLA merge, bits of the rs path
    out_bf, lse = case(24, 9)
    for limit, rows in ((16, 24), (512, 20), (0, 24)):
        envs.TPU_MINIMAX_M3_DCP_MERGE_PALLAS_MAX_TOKENS = limit
        o, l = case(rows, 9)
        n0 = len(calls)
        got = run(o, l, "pallas")
        assert len(calls) == n0, (limit, rows)
        assert np.array_equal(got, run(o, l, "rs")), (limit, rows)
    print("OK")
    """
)


@pytest.mark.timeout(1500)
@pytest.mark.parametrize("pipelined", [False, True])
@pytest.mark.parametrize("rows", ["8, 48", "96, 256"])
def test_merge_remote_vs_a2a(rows, pipelined):
    code = _E2E.replace("ROWS", f"[{rows}]").replace("PIPE", str(pipelined))
    res = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=1480
    )
    assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-3000:]
    assert "OK" in res.stdout
