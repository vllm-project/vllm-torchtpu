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
"""TPU_MINIMAX_M3_DCP_HP_ALL_ROWS: a head-parallel step attends its
decode-sized requests in the head-parallel path (host devices, interpret,
DCP 4, `attend_and_merge` and `attend_and_merge_indexed`): the large
requests' rows keep their bits, the short ones are within 1e-2 rel L2 of
the DCP decode-row attention (also on a head-parallel-sized step of short
requests only), and a step without short requests is unchanged."""

import os
import subprocess
import sys
import textwrap

_SCRIPT = textwrap.dedent(
    """
    import os, sys
    os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=8"
    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ["TPU_MINIMAX_M3_DCP_HP_PREFILL_CONFIG"] = "8:16::64"
    sys.path[:0] = [os.getcwd(), os.path.join(os.getcwd(), "src")]
    import numpy as np, jax, jax.numpy as jnp
    from jax.sharding import Mesh, PartitionSpec as P
    from tests.models.minimax_m3 import test_msa_index_reuse as t
    from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp_heads as H, msa_fp4

    dcp, R = 4, 2
    g = dcp // R
    DECODE_ROWS = 4
    common = dict(axis="d", dcp=dcp, kv_head_replicas=R, sm_scale=t.SCALE, topk=t.TOPK,
                  decode_rows=DECODE_ROWS, rs_out_precision=False,
                  head_parallel_min_tokens=8, interpret=True)
    mesh = Mesh(np.array(jax.devices()[:dcp]), ("d",))
    sh, rep = P("d"), P()
    cat = lambda i, src: jnp.concatenate([c[i] for c in src])

    # Decode-sized requests (<= 4 rows) among a large one; only short ones,
    # padded to a head-parallel-sized step; none.
    for q_lens, overlaps, min_tokens in (
        ([1, 130, 3, 1], ("0", "1"), 0),
        ([1, 3, 1, 2], ("0", "1"), 40),
        ([130, 9, 40, 5], ("0",), 0),
    ):
        t.Q_LENS = q_lens
        rng, num_tokens, meta = t._setup(7, dcp)
        num_tokens = max(num_tokens, min_tokens)
        assert not H.uses_dcp_attention(num_tokens, t.MAX_SEQS, DECODE_ROWS, 8)
        layer = t._layer(rng, num_tokens, dcp, g, "fp4")
        dist = jnp.asarray([0, 0, len(t.Q_LENS)], jnp.int32)
        caches, cands = t._full(layer, meta, dcp)
        writes = t._shared_writes(layer, meta, dcp)
        q = msa_fp4.rotate_queries(layer["q"])
        hl = q.shape[1] // dcp
        q_r = jnp.concatenate([q[:, r * hl:(r + 1) * hl] for r in range(dcp)])

        def base():
            f = lambda rank, q, kv, sc, cand, *m: H.attend_and_merge(
                rank, q, kv, sc, cand, *m, **common)
            return jax.shard_map(f, mesh=mesh, in_specs=(sh,) * 5 + (rep,) * 4,
                                 out_specs=sh, check_vma=False)(
                jnp.arange(dcp, dtype=jnp.int32), q_r, cat(0, caches), cat(2, caches),
                jnp.concatenate(list(cands)), *meta, dist)

        def indexed():
            f = lambda rank, q, kv, sc, iq, ic, *m: H.attend_and_merge_indexed(
                rank, q, kv, sc, iq, ic, *m, **common, **t.CONFIG)
            iq = jnp.concatenate([layer["iq"]] * dcp)
            return jax.shard_map(f, mesh=mesh, in_specs=(sh,) * 6 + (rep,) * 4,
                                 out_specs=sh, check_vma=False)(
                jnp.arange(dcp, dtype=jnp.int32), q_r, cat(0, writes), cat(2, writes),
                iq, cat(1, writes), *meta, dist)

        for overlap in overlaps:
            os.environ["TPU_MINIMAX_M3_HP_EXCHANGE_OVERLAP_INDEXER"] = overlap
            os.environ["TPU_MINIMAX_M3_DCP_EXCHANGE_SCALES"] = overlap
            os.environ["TPU_MINIMAX_M3_DCP_HP_DECODE_BUCKETS"] = ""
            run = indexed if overlap == "1" else base
            res = {}
            for allr in ("0", "1"):
                os.environ["TPU_MINIMAX_M3_DCP_HP_ALL_ROWS"] = allr
                jax.clear_caches()
                res[allr] = np.asarray(jax.jit(run)().astype(jnp.float32))
            a, b = res["0"], res["1"]
            n = sum(t.Q_LENS)
            assert np.all(np.isfinite(b[:n])) and np.abs(b[:n]).sum() > 0
            starts = np.cumsum([0] + t.Q_LENS)
            for i, ql in enumerate(t.Q_LENS):
                rows = slice(starts[i], starts[i + 1])
                d = float(np.abs(a[rows] - b[rows]).max())
                rel = float(np.linalg.norm(a[rows] - b[rows]) / np.linalg.norm(a[rows]))
                if ql > DECODE_ROWS:
                    assert d == 0.0, (q_lens, overlap, i)
                else:
                    assert rel <= 1e-2, (q_lens, overlap, i, rel)
    print("OK")
    """
)


def test_all_rows_matches_decode_rows():
    r = subprocess.run(
        [sys.executable, "-c", _SCRIPT],
        capture_output=True,
        text=True,
        env=dict(os.environ),
        timeout=2400,
    )
    assert r.returncode == 0 and "OK" in r.stdout, r.stdout[-2000:] + r.stderr[-4000:]
