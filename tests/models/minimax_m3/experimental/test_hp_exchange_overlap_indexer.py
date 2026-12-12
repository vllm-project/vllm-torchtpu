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
"""TPU_MINIMAX_M3_HP_EXCHANGE_OVERLAP_INDEXER: (host devices, interpret) the
writes alone followed by the head-parallel attention op that runs the indexer
itself (`attend_and_merge_indexed`) give the same caches and output bits as
the scoring op (writes + candidates) followed by `attend_and_merge`, at DCP 4
and 8, with and without the scale rows riding the page exchange. The asynchronous start / wait pair itself
needs DMA semaphores that outlive a kernel, which interpret mode does not
model: interpret mode exchanges synchronously and the pair is checked on
TPU. The flag is off by default."""

import os
import subprocess
import sys
import textwrap

import pytest

from vllm_torchtpu.models.minimax_m3.experimental import settings

_SCRIPT = textwrap.dedent(
    """
    import os, sys
    dcp = int(sys.argv[1])
    os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=8"
    os.environ["JAX_PLATFORMS"] = "cpu"
    sys.path[:0] = [os.getcwd(), os.path.join(os.getcwd(), "src")]
    from vllm_torchtpu.models.minimax_m3.experimental import settings
    settings.ACTIVE.clear()
    settings.ACTIVE["TPU_MINIMAX_M3_DCP_HP_PREFILL_CONFIG"] = "8:16::64"
    import functools, numpy as np, jax, jax.numpy as jnp
    from jax.sharding import Mesh, PartitionSpec as P
    from tests.models.minimax_m3.experimental import test_msa_index_reuse as t
    from vllm_torchtpu.models.minimax_m3.experimental.kernels import msa_dcp, msa_dcp_heads as H, msa_fp4

    R = 2
    g = dcp // R
    rng, num_tokens, meta = t._setup(7, dcp)
    layer = t._layer(rng, num_tokens, dcp, g, "fp4")
    dist = jnp.asarray([0, 0, len(t.Q_LENS)], jnp.int32)
    caches, cands = t._full(layer, meta, dcp)
    writes = t._shared_writes(layer, meta, dcp)
    for (ka, ia, sa), (kb, ib, sb) in zip(caches, writes):
        for x, y in ((ka, kb), (ia, ib), (sa, sb)):
            assert np.array_equal(np.asarray(x), np.asarray(y)), "writes"
    q = msa_fp4.rotate_queries(layer["q"])  # [T, g * HEADS, D]
    hl = q.shape[1] // dcp
    q_r = jnp.concatenate([q[:, r * hl:(r + 1) * hl] for r in range(dcp)])
    mesh = Mesh(np.array(jax.devices()[:dcp]), ("d",))
    sh, rep = P("d"), P()
    cat = lambda i, src: jnp.concatenate([c[i] for c in src])
    common = dict(axis="d", dcp=dcp, kv_head_replicas=R, sm_scale=t.SCALE, topk=t.TOPK,
                  decode_rows=4, rs_out_precision=False, head_parallel_min_tokens=8,
                  interpret=True)
    calls = []
    orig = H._head_parallel_attend
    def spy(*a, **kw):
        calls.append(kw.get("indexer") is not None)
        return orig(*a, **kw)
    H._head_parallel_attend = spy

    def base(row0):
        f = lambda rank, q, kv, sc, cand, *m: H.attend_and_merge(
            rank, q, kv, msa_fp4.with_row0(sc, row0), cand, *m, **common)
        return jax.shard_map(f, mesh=mesh, in_specs=(sh,) * 5 + (rep,) * 4,
                             out_specs=sh, check_vma=False)(
            jnp.arange(dcp, dtype=jnp.int32), q_r, cat(0, caches), cat(2, caches),
            jnp.concatenate(list(cands)), *meta, dist)

    def indexed(row0):
        f = lambda rank, q, kv, sc, iq, ic, *m: H.attend_and_merge_indexed(
            rank, q, kv, msa_fp4.with_row0(sc, row0), iq, ic, *m, **common,
            **t.CONFIG)
        iq = jnp.concatenate([layer["iq"]] * dcp)
        return jax.shard_map(f, mesh=mesh, in_specs=(sh,) * 6 + (rep,) * 4,
                             out_specs=sh, check_vma=False)(
            jnp.arange(dcp, dtype=jnp.int32), q_r, cat(0, writes), cat(2, writes),
            iq, cat(1, writes), *meta, dist)

    for scales in ("0", "1"):
        settings.ACTIVE["TPU_MINIMAX_M3_DCP_EXCHANGE_SCALES"] = scales
        a = np.asarray(base(0).astype(jnp.float32))
        b = np.asarray(indexed(0).astype(jnp.float32))
        assert calls[-2:] == [False, True], calls
        assert np.all(np.isfinite(a[: sum(t.Q_LENS)])) and np.abs(a).sum() > 0
        assert np.array_equal(a, b), (scales, float(np.abs(a - b).max()))
    print("OK")
    """
)


# DCP 8 in interpret mode takes over the default 600 s on the CPU runner.
@pytest.mark.nightly
@pytest.mark.timeout(1800)
@pytest.mark.parametrize("dcp", [4, 8])
def test_overlap_indexer_same_bits(dcp):
    r = subprocess.run(
        [sys.executable, "-c", _SCRIPT, str(dcp)],
        capture_output=True,
        text=True,
        env=dict(os.environ),
        timeout=1800,
    )
    assert r.returncode == 0 and "OK" in r.stdout, r.stdout[-2000:] + r.stderr[-4000:]


def test_overlap_indexer_default_off(monkeypatch):
    from vllm_torchtpu.models.minimax_m3.experimental import envs

    monkeypatch.delitem(
        settings.ACTIVE, "TPU_MINIMAX_M3_HP_EXCHANGE_OVERLAP_INDEXER", raising=False
    )
    assert envs.TPU_MINIMAX_M3_HP_EXCHANGE_OVERLAP_INDEXER is False
    monkeypatch.setitem(
        settings.ACTIVE, "TPU_MINIMAX_M3_HP_EXCHANGE_OVERLAP_INDEXER", "1"
    )
    assert envs.TPU_MINIMAX_M3_HP_EXCHANGE_OVERLAP_INDEXER is True
