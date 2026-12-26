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
"""TPU_MINIMAX_M3_HP_Q_EXCHANGE: (host devices, interpret) `q_exchange`'s
exchanged rows and decode rows equal the rotation's, the all-to-all's and the
row gather's bits, and the head-parallel attention over them (one round, and
further rounds under their cond) equals the row split's (the exchange at DCP
4 and 8, the attention at DCP 4). A fault (runs sent to the wrong head slot)
is caught. TPU_MINIMAX_M3_HP_OUT_LANDED: the landed outputs' unrotation and
decode-row merge equal the relayout + unrotation + merge."""

import os
import subprocess
import sys
import textwrap

import pytest

_E2E = textwrap.dedent(
    """
    import os, sys
    dcp, nreq, fault = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3] == "1"
    block_q = int(sys.argv[4])
    os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=8"
    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ["TPU_MINIMAX_M3_DCP_HP_PREFILL_CONFIG"] = f"{block_q}:16::64"
    if block_q < 8:  # c48's 4-row tiles: the row split's 8-row runs
        os.environ["TPU_MINIMAX_M3_K29_GLUE"] = "rs8"
    os.environ["TPU_MINIMAX_M3_DCP_HP_ROW_SPLIT"] = "1"
    os.environ["TPU_MINIMAX_M3_HP_Q_EXCHANGE"] = "1"
    import functools, numpy as np, jax, jax.numpy as jnp
    from jax.sharding import PartitionSpec as P, NamedSharding
    from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp_heads as H, msa_fp4, msa
    R, Hl, D, S, K = 2, 8, 128, 128, 16
    heads = dcp // R
    T = 2048 if nreq == 0 else 1024
    TREAL = T - 24
    C, nseq, pool, nblk = 8, 3, 20, 64
    ND = 6  # decode rows of request 0
    rng = np.random.default_rng(1)
    mesh = jax.make_mesh((dcp,), ("d",), devices=jax.devices()[:dcp])
    put = lambda a: jax.device_put(jnp.asarray(a), NamedSharding(mesh, P("d")))
    rep = lambda a: jax.device_put(jnp.asarray(a), NamedSharding(mesh, P()))
    q = jnp.asarray(rng.standard_normal((dcp, T, Hl, D)), jnp.bfloat16)
    rank = put(np.arange(dcp, dtype=np.int32)[:, None])
    if fault:
        # Misrouted runs: every remote copy goes to the sender itself (its
        # own head slot, which the local copy also writes).
        real = H.pltpu
        class Misroute:
            def __getattr__(self, name):
                return getattr(real, name)
            def make_async_remote_copy(self, *a, device_id, **kw):
                d = {k: jnp.bitwise_xor(jnp.int32(v), 1) for k, v in device_id.items()}
                return real.make_async_remote_copy(*a, device_id=d, **kw)
        H.pltpu = Misroute()

    # 1. q_exchange alone vs rotate + all-to-all + gather (src rows scattered
    # over the blocks, live ones ascending; the padding rows' src 0).
    P_ROWS = 48
    src = np.zeros(P_ROWS, np.int32)
    live = 20
    src[:live] = np.sort(rng.choice(np.arange(T), live, replace=False))
    @jax.jit
    @functools.partial(jax.shard_map, mesh=mesh, in_specs=(P("d"), P("d"), P()),
                       out_specs=(P("d"),) * 4, check_vma=False)
    def ex(rank, q, src):
        rows, dec = H.q_exchange(q[0], rank, src, jnp.int32(live), axis="d", replicas=R,
                                 interpret=True)
        rot = msa_fp4.rotate_queries(q[0])
        tiles = T // (R * 8)
        groups = [list(range(h * R, (h + 1) * R)) for h in range(dcp // R)]
        send = jnp.moveaxis(rot.reshape(tiles, R, 8, Hl, D), 1, 0)
        recv = jax.lax.all_to_all(send, "d", 0, 0, axis_index_groups=groups)
        ref_rows = jnp.moveaxis(recv, 0, 2).reshape(tiles * 8, R * Hl, D)
        return rows[None], dec[None], ref_rows[None], rot[src][None]
    rows, dec, ref_rows, ref_dec = (np.asarray(x.astype(jnp.float32)) for x in ex(rank, put(q), rep(src)))
    assert np.abs(ref_rows).sum() > 0
    if fault:
        assert not np.array_equal(rows, ref_rows), "fault not caught"
        print("OK")
        sys.exit(0)
    assert np.array_equal(rows, ref_rows), float(np.abs(rows - ref_rows).max())
    assert np.array_equal(dec, ref_dec), float(np.abs(dec - ref_dec).max())
    if nreq == 0:
        print("OK")
        sys.exit(0)

    # 2. The head-parallel attention: row split over rotated queries vs the
    # exchanged ones (nreq 2: further rounds, windows, under the cond).
    kv = np.stack([np.asarray(msa_fp4.pack_rows(jnp.asarray(
        rng.integers(0, 16, (pool, S, heads * 2 * D)), jnp.uint8))) for _ in range(dcp)])
    sc = rng.uniform(0.01, 0.05, (dcp, pool, msa_fp4.SCALE_ROWS, S)).astype(np.float32)
    bt = np.zeros((nseq, C), np.int32); bt[1] = rng.permutation(pool)[:C]; bt[2] = rng.permutation(pool)[:C]
    if nreq == 2:
        nblk = 6 * dcp
    sel = np.full((dcp, T, K), -1, np.int32)
    for h in range(heads):
        w = (64, 16, 32, 16)[h] if nreq == 1 else (24, 16, 20, 16)[h]
        for t in range(ND, TREAL):
            lo = rng.integers(0, nblk - w + 1) if h == 0 else 0
            sel[h * R:(h + 1) * R, t] = np.sort(rng.choice(np.arange(lo, lo + w), K, replace=False))[::-1]
    if nreq == 1:
        seq_lens = np.array([ND, nblk * S, 0], np.int32); cu = np.array([0, ND, TREAL, TREAL], np.int32)
        hp = np.array([False, True, False])
    else:
        seq_lens = np.array([ND, nblk * S, nblk * S], np.int32); cu = np.array([0, ND, 512, TREAL], np.int32)
        hp = np.array([False, True, True])
    H._own_selection = lambda candidates, **kw: candidates
    def run(exchanged):
        @jax.jit
        @functools.partial(jax.shard_map, mesh=mesh, in_specs=(P("d"),) * 5 + (P(),) * 4,
                           out_specs=P("d"), check_vma=False)
        def f(rank, q, kv, sc, sel, seq_lens, bt, cu, hp):
            tokens = msa.token_positions(T, seq_lens, cu)
            q_rows = None
            if exchanged:
                q_in = q[0]
                q_rows, _ = H.q_exchange(q_in, rank, jnp.zeros((8,), jnp.int32), jnp.int32(0),
                                         axis="d", replicas=R, interpret=True)
            else:
                q_in = msa_fp4.rotate_queries(q[0])
            out = H._head_parallel_attend(
                q_in, kv[0], sc[0], sel[0], seq_lens, bt.reshape(-1), cu, hp, tokens, axis="d",
                rank=rank[0], dcp=dcp, kv_head_replicas=R, sm_scale=D ** -0.5, topk=K,
                interpret=True, q_rows=q_rows)
            return out[None]
        return np.asarray(f(rank, put(q), put(kv), put(sc), put(sel), rep(seq_lens), rep(bt),
                            rep(cu), rep(hp)).astype(jnp.float32))
    a = run(False)
    b = run(True)
    assert np.abs(a[:, :, ND:TREAL]).sum() > 0
    assert np.array_equal(a, b), float(np.abs(a - b).max())
    print("OK")
    """
)


@pytest.mark.parametrize(
    "dcp,nreq,fault,block_q",
    [(4, 0, 0, 8), (8, 0, 0, 8), (4, 0, 1, 8), (4, 1, 0, 8), (4, 1, 0, 4), (4, 2, 0, 4)],
)
def test_q_exchange_same_bits(dcp, nreq, fault, block_q):
    r = subprocess.run(
        [sys.executable, "-c", _E2E, str(dcp), str(nreq), str(fault), str(block_q)],
        capture_output=True,
        text=True,
        env=dict(os.environ),
        timeout=1800,
    )
    assert r.returncode == 0 and "OK" in r.stdout, r.stdout[-2000:] + r.stderr[-4000:]


# The attention op (`attend_and_merge_indexed`) with unrotated queries
# (`q_raw`) vs rotated ones: a step `q_exchange` tiles (its block shrunk to
# the test's 144 rows; decode rows before and after the prefill request:
# scattered) and one it does not (the op rotates them itself).
_OP = textwrap.dedent(
    """
    import os, sys
    dcp, tiled, landed = int(sys.argv[1]), sys.argv[2] == "1", sys.argv[3] == "1"
    os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=8"
    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ["TPU_MINIMAX_M3_DCP_HP_PREFILL_CONFIG"] = "8:16::64"
    os.environ["TPU_MINIMAX_M3_DCP_HP_ROW_SPLIT"] = "1"
    os.environ["TPU_MINIMAX_M3_HP_Q_EXCHANGE"] = "1"
    sys.path[:0] = [os.getcwd(), os.path.join(os.getcwd(), "src")]
    import numpy as np, jax, jax.numpy as jnp
    from jax.sharding import Mesh, PartitionSpec as P
    from tests.models.minimax_m3 import test_msa_index_reuse as t
    from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp_heads as H, msa_fp4

    t.Q_LENS = [1, 136, 3, 1]  # 144 rows: 9 blocks of 16
    # 2 query heads per rank (8 run the interpreter ~10x slower): the gate's
    # whole-tile head count is the device's need, waived here.
    applies = H.q_exchange_applies
    H.q_exchange_applies = lambda shape, *a: applies((shape[0], 8, shape[2]), *a)
    H._Q_EXCHANGE_BLOCK = 16 if tiled else 4096
    if landed:
        # TPU_MINIMAX_M3_HP_OUT_LANDED too (its kernel's blocks shrunk alike).
        os.environ["TPU_MINIMAX_M3_K29_GLUE"] = "unrot2d"
        msa_fp4._ROT_BLOCK, msa_fp4.ROT_INTERPRET = 16, True
    R = 2
    g = dcp // R
    rng, num_tokens, meta = t._setup(7, dcp)
    assert num_tokens == 144, num_tokens
    layer = t._layer(rng, num_tokens, dcp, g, "fp4")
    dist = jnp.asarray([0, 0, len(t.Q_LENS)], jnp.int32)
    writes = t._shared_writes(layer, meta, dcp)
    q = layer["q"]  # [T, g * HEADS, D], unrotated
    hl = q.shape[1] // dcp
    per_rank = lambda x: jnp.concatenate([x[:, r * hl:(r + 1) * hl] for r in range(dcp)])
    mesh = Mesh(np.array(jax.devices()[:dcp]), ("d",))
    sh, rep = P("d"), P()
    cat = lambda i, src: jnp.concatenate([c[i] for c in src])
    common = dict(axis="d", dcp=dcp, kv_head_replicas=R, sm_scale=t.SCALE, topk=t.TOPK,
                  decode_rows=4, rs_out_precision=False, head_parallel_min_tokens=8,
                  interpret=True)
    seen = []
    orig = H.q_exchange
    def spy(*a, **kw):
        seen.append(True)
        return orig(*a, **kw)
    H.q_exchange = spy

    def run(q_in, q_raw):
        f = lambda rank, q, kv, sc, iq, ic, *m: H.attend_and_merge_indexed(
            rank, q, kv, sc, iq, ic, *m, **common, **t.CONFIG, q_raw=q_raw)
        iq = jnp.concatenate([layer["iq"]] * dcp)
        return np.asarray(jax.shard_map(f, mesh=mesh, in_specs=(sh,) * 6 + (rep,) * 4,
                                        out_specs=sh, check_vma=False)(
            jnp.arange(dcp, dtype=jnp.int32), per_rank(q_in), cat(0, writes), cat(2, writes),
            iq, cat(1, writes), *meta, dist).astype(jnp.float32))

    a = run(msa_fp4.rotate_queries(q), False)
    assert not seen
    if landed:
        os.environ["TPU_MINIMAX_M3_HP_OUT_LANDED"] = "1"
    b = run(q, True)
    assert H._out_landed_logged == landed
    assert seen == ([True] if tiled else []), seen
    assert np.all(np.isfinite(a[: sum(t.Q_LENS)])) and np.abs(a).sum() > 0
    assert np.array_equal(a, b), float(np.abs(a - b).max())
    print("OK")
    """
)


@pytest.mark.parametrize(
    "dcp,tiled,landed", [(4, 1, 0), (4, 0, 0), (4, 1, 1), (4, 0, 1)]
)
def test_q_raw_attention_op_same_bits(dcp, tiled, landed):
    r = subprocess.run(
        [sys.executable, "-c", _OP, str(dcp), str(tiled), str(landed)],
        capture_output=True,
        text=True,
        env=dict(os.environ),
        timeout=1800,
    )
    assert r.returncode == 0 and "OK" in r.stdout, r.stdout[-2000:] + r.stderr[-4000:]


def test_q_exchange_default_off(monkeypatch):
    from vllm_torchtpu import envs

    monkeypatch.delenv("TPU_MINIMAX_M3_HP_Q_EXCHANGE", raising=False)
    assert envs.TPU_MINIMAX_M3_HP_Q_EXCHANGE is False


def test_q_exchange_applies_to_rs8_runs(monkeypatch):
    """The c48 prefill kernel's 4-row tiles (K19 "bq4") take the row split's
    8-row runs under K29 "rs8": the exchange tiles those steps."""
    import jax.numpy as jnp

    from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp_heads as H

    monkeypatch.setenv("TPU_MINIMAX_M3_DCP_HP_PREFILL_CONFIG", "4:64::1024")
    shape = (8192, 8, 128)
    monkeypatch.setenv("TPU_MINIMAX_M3_K29_GLUE", "unrot2d+rs8+kvhm")
    assert H.q_exchange_applies(shape, jnp.bfloat16, 2)
    assert not H.q_exchange_applies((8200, 8, 128), jnp.bfloat16, 2)
    assert not H.q_exchange_applies(shape, jnp.float32, 2)
    assert not H.q_exchange_applies((8192, 4, 128), jnp.bfloat16, 2)
    monkeypatch.setenv("TPU_MINIMAX_M3_K29_GLUE", "unrot2d+kvhm")
    assert not H.q_exchange_applies(shape, jnp.bfloat16, 2)
