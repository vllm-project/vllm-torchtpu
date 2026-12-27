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
"""k29_glue "qsend": (host devices, interpret) the queries
rotated and exchanged by `rotate_queries_exchange`, token-major or as the
all-to-all lands them, are the bits of the rotation followed by the row
split's all-to-all, and give the same head-parallel attention as rotated
token-major queries (one round, and further rounds that exchange them
back), at DCP 4 and DCP 8."""

import os
import subprocess
import sys
import textwrap

import pytest

_E2E = textwrap.dedent(
    """
    import os, sys
    dcp, nreq, token_major = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3] == "1"
    os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=8"
    os.environ["JAX_PLATFORMS"] = "cpu"
    # The D tree's knobs plus this step's (plan pins, before the kernels load).
    from tests.models.minimax_m3.experimental.d_tree import pin_d_tree
    pin_d_tree(None, dcp_hp_prefill_config="8:16::64", dcp_hp_row_split="1",
               msa_prefill_k23="srt64+rot", k29_glue="qsend")
    import functools, numpy as np, jax, jax.numpy as jnp
    from jax.sharding import PartitionSpec as P, NamedSharding
    from vllm_torchtpu.models.minimax_m3.experimental.kernels import msa_dcp_heads as H, msa_fp4, msa
    # Prefill-sized rotation kernels at a test-sized step: 4 blocks of 32 rows.
    msa_fp4.ROT_INTERPRET = True
    msa_fp4._ROT_MIN_ROWS, msa_fp4._ROT_BLOCK, H._Q_EXCHANGE_BLOCK = 128, 32, 32
    H.q_exchange_token_major = lambda: token_major
    R, Hl, D, S, K = 2, 8, 128, 128, 16
    heads = dcp // R
    C, T, TREAL = 8, 128, 104
    nseq, pool, nblk = 3, 20, 64
    rng = np.random.default_rng(0)
    mesh = jax.make_mesh((dcp,), ("d",), devices=jax.devices()[:dcp])
    put = lambda a: jax.device_put(jnp.asarray(a), NamedSharding(mesh, P("d")))
    rep = lambda a: jax.device_put(jnp.asarray(a), NamedSharding(mesh, P()))
    groups = [list(range(g * R, (g + 1) * R)) for g in range(heads)]
    q = put(jnp.asarray(rng.standard_normal((dcp * T, Hl, D)), jnp.bfloat16))
    ranks = put(np.arange(dcp, dtype=np.int32))

    def sm(f, n_out):
        return jax.jit(jax.shard_map(f, mesh=mesh, in_specs=(P("d"), P("d")),
                                     out_specs=(P("d"),) * n_out, check_vma=False))

    hm = jnp.asarray(msa_fp4.hadamard(D), jnp.bfloat16)

    def rotated(rank, q):
        # The rotation kernel's arithmetic per head, token-major.
        y = jnp.einsum("thd,de->the", q, hm, preferred_element_type=jnp.float32)
        rot = (y * (1.0 / D)).astype(q.dtype)
        # The row split's all-to-all of runs of 8 rows.
        send = jnp.moveaxis(rot.reshape(T // (R * 8), R, 8, Hl, D), 1, 0)
        recv = jax.lax.all_to_all(send, "d", 0, 0, axis_index_groups=groups)
        # [src replica, tiles, 8, Hl, D]: token-major, or [src, Hl, tiles, 8, D].
        recv = jnp.moveaxis(recv, 0, 2) if token_major else jnp.moveaxis(recv, 3, 1)
        return rot, recv.reshape(q.shape), rot

    def exchanged(rank, q):
        x = H.rotate_queries_exchange(q, rank, axis="d", replicas=R, interpret=True)
        return x, H.q_exchanged_token_major(x, R, "d", dcp)

    q_rot, a, a_tm = sm(rotated, 3)(ranks, q)
    q_x, b_tm = sm(exchanged, 2)(ranks, q)
    bits = lambda x: np.asarray(x).view(np.uint16)
    assert np.array_equal(bits(a), bits(q_x)), "exchanged rows"
    assert np.array_equal(bits(a_tm), bits(b_tm)), "exchanged back"

    kv = np.stack([np.asarray(msa_fp4.pack_rows(jnp.asarray(
        rng.integers(0, 16, (pool, S, heads * 2 * D)), jnp.uint8))) for _ in range(dcp)])
    sc = rng.uniform(0.01, 0.05, (dcp, pool, msa_fp4.SCALE_ROWS, S)).astype(np.float32)
    bt = np.zeros((nseq, C), np.int32); bt[1] = rng.permutation(pool)[:C]; bt[2] = rng.permutation(pool)[:C]
    if nreq == 2:
        nblk = 6 * dcp  # two rounds of an 8-block buffer
    sel = np.full((dcp, T, K), -1, np.int32)
    widths = (64, 16, 32, 16) if nreq == 1 else (24, 16, 20, 16)
    for h in range(heads):
        w = widths[h]
        for t in range(8, TREAL):
            lo = rng.integers(0, nblk - w + 1) if h == 0 else 0
            sel[h * R:(h + 1) * R, t] = np.sort(rng.choice(np.arange(lo, lo + w), K, replace=False))[::-1]
    if nreq == 1:
        seq_lens = np.array([8, nblk * S, 0], np.int32); cu = np.array([0, 8, TREAL, TREAL], np.int32)
        hp = np.array([False, True, False])
    else:
        seq_lens = np.array([8, nblk * S, nblk * S], np.int32); cu = np.array([0, 8, 56, TREAL], np.int32)
        hp = np.array([False, True, True])
    H._own_selection = lambda candidates, **kw: candidates
    H._run_split_words = lambda *a, **kw: None

    def run(qq, **kw):
        @jax.jit
        @functools.partial(jax.shard_map, mesh=mesh, in_specs=(P("d"),) * 5 + (P(),) * 4,
                           out_specs=P("d"), check_vma=False)
        def f(rank, q, kv, sc, sel, seq_lens, bt, cu, hp):
            tokens = msa.token_positions(T, seq_lens, cu)
            out = H._head_parallel_attend(
                q, kv[0], sc[0], sel[0], seq_lens, bt.reshape(-1), cu, hp, tokens, axis="d",
                rank=rank[0], dcp=dcp, kv_head_replicas=R, sm_scale=D ** -0.5, topk=K,
                interpret=True, **kw)
            return out[None]
        return np.asarray(f(put(np.arange(dcp, dtype=np.int32)[:, None]), qq, put(kv), put(sc),
                            put(sel), rep(seq_lens), rep(bt), rep(cu), rep(hp)).astype(jnp.float32))

    base = run(q_rot)
    new = run(q_x, q_sent=True)
    assert np.abs(base).sum() > 0
    assert np.array_equal(base, new), float(np.abs(base - new).max())
    print("OK")
    """
)


@pytest.fixture(autouse=True)
def _d_tree(monkeypatch):
    """Tests written on the decode tree: its code paths (`d_tree`)."""
    from tests.models.minimax_m3.experimental.d_tree import pin_d_tree

    pin_d_tree(monkeypatch)


@pytest.mark.parametrize("token_major", [1, 0])
@pytest.mark.parametrize("dcp,nreq", [(4, 1), (8, 1), (4, 2)])
def test_q_exchange_same_bits(dcp, nreq, token_major):
    r = subprocess.run(
        [sys.executable, "-c", _E2E, str(dcp), str(nreq), str(token_major)],
        capture_output=True,
        text=True,
        env=dict(os.environ),
        timeout=1800,
    )
    assert r.returncode == 0 and "OK" in r.stdout, r.stdout[-2000:] + r.stderr[-4000:]
