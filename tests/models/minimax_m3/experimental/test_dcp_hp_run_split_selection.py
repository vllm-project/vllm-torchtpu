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
"""(host devices, interpret) a head-parallel row split step whose replicas
merge the candidates of their own runs of rows (`_run_split_words`, keys
straight from the merge kernel, no all-gather of the selections) gives the
same output bits as `_own_selection` and the all-gather, with one round and
with further rounds (which gather every token's selection)."""

import os
import subprocess
import sys
import textwrap

import pytest

_E2E = textwrap.dedent(
    """
    import os, sys
    dcp, nreq = int(sys.argv[1]), int(sys.argv[2])
    os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=8"
    os.environ["JAX_PLATFORMS"] = "cpu"
    # The D tree's knobs plus this step's (plan pins, before the kernels load).
    from tests.models.minimax_m3.experimental.d_tree import pin_d_tree
    pin_d_tree(None, dcp_hp_prefill_config="8:16::64", dcp_hp_row_split="1")
    import functools, numpy as np, jax, jax.numpy as jnp
    from jax.sharding import PartitionSpec as P, NamedSharding
    from vllm_torchtpu.models.minimax_m3.experimental.kernels import msa_dcp, msa_dcp_heads as H, msa_fp4, msa
    R, Hl, D, S, K = 2, 8, 128, 128, 16
    heads = dcp // R
    C, T, TREAL = 8, 128, 104
    nseq, pool = 3, 20
    nblk = 64 if nreq == 1 else 6 * dcp
    rng = np.random.default_rng(dcp + nreq)
    mesh = jax.make_mesh((dcp,), ("d",), devices=jax.devices()[:dcp])
    put = lambda a: jax.device_put(jnp.asarray(a), NamedSharding(mesh, P("d")))
    rep = lambda a: jax.device_put(jnp.asarray(a), NamedSharding(mesh, P()))
    kv = np.stack([np.asarray(msa_fp4.pack_rows(jnp.asarray(
        rng.integers(0, 16, (pool, S, heads * 2 * D)), jnp.uint8))) for _ in range(dcp)])
    sc = rng.uniform(0.01, 0.05, (dcp, pool, msa_fp4.SCALE_ROWS, S)).astype(np.float32)
    q = rng.standard_normal((dcp, T, Hl, D)).astype(np.float32)
    bt = np.zeros((nseq, C), np.int32); bt[1] = rng.permutation(pool)[:C]; bt[2] = rng.permutation(pool)[:C]
    # Each rank's local top-K lists per token and head: its own blocks (block
    # mod dcp == rank), scores descending with ties, missing ones -inf / -1.
    per_rank = nblk // dcp
    scores = np.full((dcp, T, heads, K), -np.inf, np.float32)
    blocks = np.full((dcp, T, heads, K), -1, np.int32)
    for r in range(dcp):
        for t in range(T):
            for h in range(heads):
                n = rng.integers(0, per_rank + 1)
                scores[r, t, h, :n] = -np.sort(-np.round(rng.standard_normal(n) * 2) / 2)
                blocks[r, t, h, :n] = rng.choice(per_rank, n, replace=False) * dcp + r
    cands = np.asarray(msa_dcp.pack_candidates(jnp.asarray(scores), jnp.asarray(blocks)))
    cands = cands.reshape(dcp, T, heads * 2 * K)
    if nreq == 1:
        seq_lens = np.array([8, nblk * S, 0], np.int32); cu = np.array([0, 8, TREAL, TREAL], np.int32)
        hp = np.array([False, True, False])
    else:
        seq_lens = np.array([8, nblk * S, nblk * S], np.int32); cu = np.array([0, 8, 56, TREAL], np.int32)
        hp = np.array([False, True, True])
    def run(exact=None):
        @jax.jit
        @functools.partial(jax.shard_map, mesh=mesh, in_specs=(P("d"),) * 5 + (P(),) * 4,
                           out_specs=P("d"), check_vma=False)
        def f(rank, q, kv, sc, cands, seq_lens, bt, cu, hp):
            tokens = msa.token_positions(T, seq_lens, cu)
            # `exact`: the candidates come from an indexer whose scores carry
            # few bits (halves of small integers), sent as keys where exact.
            keys = None if exact is None else msa_dcp.CandidateKeys(8, jnp.asarray(exact))
            indexer = None if exact is None else (
                lambda c, scheduling_group_id: (c, keys), (cands[0],), None)
            out = H._head_parallel_attend(
                q[0], kv[0], sc[0], None if indexer else cands[0], seq_lens, bt.reshape(-1),
                cu, hp, tokens, axis="d", rank=rank[0], dcp=dcp, kv_head_replicas=R,
                sm_scale=D ** -0.5, topk=K, interpret=True, indexer=indexer)
            return out[None]
        return np.asarray(f(put(np.arange(dcp, dtype=np.int32)[:, None]), put(jnp.asarray(q, jnp.bfloat16)),
                            put(kv), put(sc), put(cands), rep(seq_lens), rep(bt), rep(cu),
                            rep(hp)).astype(jnp.float32))
    calls = []
    words = H._run_split_words
    H._run_split_words = lambda *a, **kw: calls.append(1) or words(*a, **kw)
    a = run()
    assert calls, "the row split step did not take the run split words"
    sends = []
    send = msa_dcp.send_candidate_words
    msa_dcp.send_candidate_words = lambda *a, **kw: sends.append(kw.get("key_bits", 0)) or send(*a, **kw)
    for exact in (True, False):
        c = run(exact)
        assert np.array_equal(a, c), (exact, float(np.abs(a - c).max()))
    assert msa_dcp.candidate_key_bits(8, C * dcp) in sends and 0 in sends, sends
    msa_dcp.send_candidate_words = send
    H._run_split_words = lambda *a, **kw: None
    b = run()
    assert np.abs(a).sum() > 0
    assert np.array_equal(a, b), float(np.abs(a - b).max())
    print("OK")
    """
)


@pytest.fixture(autouse=True)
def _d_tree(monkeypatch):
    """Tests written on the decode tree: its code paths (`d_tree`)."""
    from tests.models.minimax_m3.experimental.d_tree import pin_d_tree

    pin_d_tree(monkeypatch)


@pytest.mark.parametrize("dcp,nreq", [(8, 1), (8, 2), (4, 2)])
def test_run_split_selection_same_bits(dcp, nreq):
    r = subprocess.run(
        [sys.executable, "-c", _E2E, str(dcp), str(nreq)],
        capture_output=True,
        text=True,
        env=dict(os.environ),
        timeout=1800,
    )
    assert r.returncode == 0 and "OK" in r.stdout, r.stdout[-2000:] + r.stderr[-4000:]
