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
"""TPU_MINIMAX_M3_DCP_EXCHANGE_K22: (host devices, interpret)
`exchange_head_pages_k22` fills the live slots of both outputs (pages and
the two K/V scale rows) with the same bits as `exchange_head_pages` with
scales: pipelined forwarding with full and partial chunks (f<N>), chunked
forwarding (c<N>), in-flight depth; spec parsing; off by default."""

import subprocess
import sys
import textwrap

import pytest

_RUN = textwrap.dedent(
    """
    import os, functools
    os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=8"
    os.environ["JAX_PLATFORMS"] = "cpu"
    import numpy as np, jax, jax.numpy as jnp
    from jax.sharding import PartitionSpec as P, NamedSharding
    from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp_heads as H, msa_fp4
    dcp, R, D, S, pool, part = 4, 2, 128, 128, 40, 12
    heads = dcp // R
    mesh = jax.sharding.Mesh(np.array(jax.devices()[:8]).reshape(2, 4), ("g", "d"))
    SP = P(("g", "d"))
    put = lambda a: jax.device_put(jnp.asarray(a), NamedSharding(mesh, SP))
    rep = lambda a: jax.device_put(jnp.asarray(a), NamedSharding(mesh, P()))
    rng = np.random.default_rng(0)
    kv = put(rng.integers(0, 256, (8, pool, S // 8, 4, heads * 2 * D)).astype(np.uint8))
    sc = put(rng.uniform(0.01, 0.03, (8, pool, msa_fp4.SCALE_ROWS, S)).astype(np.float32))
    pages = rep(rng.permutation(pool)[: 2 * part].astype(np.int32))
    ranks = put(np.tile(np.arange(dcp, dtype=np.int32), 2)[:, None])
    def run(spec, live, row0):
        @jax.jit
        @functools.partial(jax.shard_map, mesh=mesh, in_specs=(SP, SP, SP, P(), P()), out_specs=(SP, SP), check_vma=False)
        def f(rank, kv, sc, pages, live):
            kw = dict(axis="d", dcp=dcp, replicas=R, head_width=2 * D, interpret=True, scale_cache=sc[0], scale_row0=row0)
            if spec is None:
                o, s = H.exchange_head_pages(kv[0], pages, live, rank[0], **kw)
            else:
                o, s = H.exchange_head_pages_k22(kv[0], pages, live, rank[0], opts=H.parse_k22(spec), **kw)
            return o[None], s[None]
        o, s = f(ranks, kv, sc, pages, rep(np.array([live], np.int32)))
        m = np.zeros((R, part), bool)
        for j in range(R):
            m[j, : int(np.clip((live - j + R - 1) // R, 0, part))] = True
        o = np.asarray(o).transpose(0, 2, 1, 3, 4, 5, 6)[:, :, m]
        s = np.asarray(s).transpose(0, 2, 1, 3, 4, 5)[:, :, m][..., :2, :]
        return o, s
    for live, row0 in ((21, 0), (8, 2), (0, 0)):
        ref = run(None, live, row0)
        for spec in ("f4", "f5+i3", "f16", "c3"):
            got = run(spec, live, row0)
            assert all(np.array_equal(a, b) for a, b in zip(ref, got)), (spec, live, row0)
    # Mutation: a probe without the forwarding stage leaves slots unset.
    got = run("nf", 21, 0)
    assert not np.array_equal(got[0], run(None, 21, 0)[0])
    print("K22_OK")
    """
)


def test_exchange_k22_matches_exchange_with_scales():
    out = subprocess.run(
        [sys.executable, "-c", _RUN], capture_output=True, text=True, timeout=5400
    )
    assert "K22_OK" in out.stdout, out.stdout[-3000:] + out.stderr[-6000:]


def test_parse_k22_and_default_off(monkeypatch):
    from vllm_torchtpu import envs
    from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp_heads as H

    monkeypatch.delenv("TPU_MINIMAX_M3_DCP_EXCHANGE_K22", raising=False)
    assert envs.TPU_MINIMAX_M3_DCP_EXCHANGE_K22 == ""
    assert H.exchange_k22_opts() == {}
    assert H.parse_k22("f32+i4") == {"f": 32, "i": 4}
    assert H.parse_k22("c32,nf") == {"c": 32, "nf": True}
    with pytest.raises(ValueError):
        H.parse_k22("v8")
    with pytest.raises(ValueError):
        H.parse_k22("f0")
