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
"""TPU_MINIMAX_M3_K29_GLUE "orows": a head-parallel row split step whose
page-major kernel lands unrotated token rows and their amax itself
(`_attend_row_split`'s `out_rows`) gives the bits of the sent outputs
unrotated by `msa_fp4.unrotate_split_rows` (`_head_parallel_attend`'s
epilogue): in one round and in two (the rounds' cond attends every round
again), with and without decode rows, the step's first rows or scattered.
On TPU only: the kernel sends its outputs by remote copy."""

import functools
import os

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.models.minimax_m3.kernels import (
    msa,
    msa_attention_lse,
    msa_fp4,
    sp_quant_rows,
)
from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp_heads as H

R, HL, D, S, K = 2, 8, 128, 128, 16
C, ROWS = 8, 64
NSEQ, POOL = 3, 20
BASE_GLUE = "unrot2d+rs8+osend"


def head_parallel(dcp, nreq, ndec, scatter, rows, tokens=1024):
    """`_head_parallel_attend`'s ``(rows, amax)`` of a step of ``tokens`` rows
    on the first `dcp` devices, with TPU_MINIMAX_M3_K29_GLUE "orows" when
    `rows`; from 4096 rows on, its queries rotated and exchanged by
    `rotate_queries_exchange` ("qsend")."""
    T, TREAL = tokens, tokens - 24
    q_sent = T >= 4096
    glue = BASE_GLUE + ("+qsend" if q_sent else "") + ("+orows" if rows else "")
    os.environ["TPU_MINIMAX_M3_K29_GLUE"] = glue
    os.environ["TPU_MINIMAX_M3_MSA_PREFILL_K23"] = "rot"
    os.environ["TPU_MINIMAX_M3_DCP_HP_PREFILL_CONFIG"] = "8:16::64"
    os.environ["TPU_MINIMAX_M3_DCP_HP_ROW_SPLIT"] = "1"
    os.environ["TPU_MINIMAX_M3_MSA_PREFILL_PAIRS"] = "0.5"
    msa_fp4._K29_ROUTES.clear()
    msa_attention_lse.MAX_FREE = msa_attention_lse.MAX_FREE_BF16_QUERIES = True
    jax.clear_caches()  # kernels and plans traced under the other levers
    heads = dcp // R
    nblk = 64 if nreq == 1 else 6 * dcp  # two rounds of an 8-block buffer
    rng = np.random.default_rng(0)
    mesh = Mesh(np.asarray(jax.devices()[:dcp]), ("d",))

    def put(a):  # sharded over the ranks
        return jax.device_put(jnp.asarray(a), NamedSharding(mesh, P("d")))

    def rep(a):  # on every rank
        return jax.device_put(jnp.asarray(a), NamedSharding(mesh, P()))

    nib = rng.integers(0, 16, (dcp, POOL, S, heads * 2 * D))
    kv = np.stack([msa_fp4.pack_rows(jnp.asarray(n, jnp.uint8)) for n in nib])
    sc = rng.uniform(0.01, 0.05, (dcp, POOL, msa_fp4.SCALE_ROWS, S)).astype(np.float32)
    q = rng.standard_normal((dcp, T, HL, D)).astype(np.float32)
    dec = rng.standard_normal((dcp, ROWS, HL * D)).astype(np.float32)
    bt = np.zeros((NSEQ, C), np.int32)
    bt[1] = rng.permutation(POOL)[:C]
    bt[2] = rng.permutation(POOL)[:C]
    sel = np.full((dcp, T, K), -1, np.int32)
    widths = (64, 16, 32, 16) if nreq == 1 else (24, 16, 20, 16)
    for h in range(heads):
        w = widths[h % 4]
        for t in range(ndec, TREAL):
            lo = rng.integers(0, nblk - w + 1) if h == 0 else 0
            pick = rng.choice(np.arange(lo, lo + w), K, replace=False)
            sel[h * R : (h + 1) * R, t] = np.sort(pick)[::-1]
    # Request 0: the decode rows (not head-parallel); then the prefill rows.
    if nreq == 1:
        seq_lens = np.array([8, nblk * S, 0], np.int32)
        cu = np.array([0, ndec, TREAL, TREAL], np.int32)
        hp = np.array([False, True, False])
    else:
        seq_lens = np.array([8, nblk * S, nblk * S], np.int32)
        cu = np.array([0, ndec, T // 2, TREAL], np.int32)
        hp = np.array([False, True, True])
    src = np.arange(ROWS, dtype=np.int32)
    if scatter:  # decode rows that are not the step's first rows
        src[:ndec] = np.arange(TREAL - ndec, TREAL)
    own_selection, run_split_words = H._own_selection, H._run_split_words
    H._own_selection = lambda candidates, **kw: candidates
    H._run_split_words = lambda *a, **kw: None

    @jax.jit
    @functools.partial(
        jax.shard_map,
        mesh=mesh,
        in_specs=(P("d"),) * 6 + (P(),) * 5,
        out_specs=(P("d"), P("d"), P("d")),
        check_vma=False,
    )
    def f(rank, q, kv, sc, sel, dec, seq_lens, bt, cu, hp, src):
        tokens = msa.token_positions(T, seq_lens, cu)
        nd = jnp.int32(ndec)
        q = q[0]
        if q_sent:
            q = H.rotate_queries_exchange(q, rank[0], axis="d", replicas=R)
        d = dec[0].astype(jnp.bfloat16)

        def unrotate(out, x):
            x = jnp.swapaxes(x.reshape(ROWS, HL, D), 0, 1)
            return H.merge_decode_rows_landed(out, x, src, nd, amax=True)

        def merge(out, x):
            return H._with_row_amax(H.merge_decode_rows_flat(out, x, src, nd), True)

        epilogue = (
            lambda o: msa_fp4.split_rows_ok(o.shape, o.dtype, ROWS),
            unrotate,
            (nd > 0, merge),
        )
        (out, amax), _ = H._head_parallel_attend(
            q, kv[0], sc[0], sel[0], seq_lens, bt.reshape(-1), cu, hp, tokens,
            axis="d", rank=rank[0], dcp=dcp, kv_head_replicas=R, sm_scale=D**-0.5,
            topk=K, interpret=False, between=lambda q, cand: d, q_sent=q_sent,
            landed=True, epilogue=epilogue,
        )  # fmt: skip
        assert out.shape == (T, HL * D), out.shape
        exact = jnp.all(amax == sp_quant_rows.row_amax(out).reshape(amax.shape))
        return out[None], amax[None], exact[None]

    try:
        out, amax, exact = f(
            put(np.arange(dcp, dtype=np.int32)[:, None]),
            put(jnp.asarray(q, jnp.bfloat16)),
            put(kv), put(sc), put(sel), put(dec), rep(seq_lens), rep(bt), rep(cu),
            rep(hp), rep(src),
        )  # fmt: skip
    finally:
        H._own_selection, H._run_split_words = own_selection, run_split_words
    assert np.all(np.asarray(exact)), "the amax is not the rows' max |row|"
    taken = {(lever, on) for lever, on, *_ in msa_fp4._K29_ROUTES}
    assert (("orows", True) in taken) == rows, taken
    return np.asarray(out.astype(jnp.float32)), np.asarray(amax)


@pytest.fixture
def tpu_devices():
    """At least 4 TPU devices (checked at setup: a module-scope check would
    claim the accelerator during collection)."""
    if jax.default_backend() != "tpu" or len(jax.devices()) < 4:
        pytest.skip("remote copies of the kernel's outputs need 4 TPU devices")
    return jax.devices()


@pytest.mark.multichip
@pytest.mark.parametrize(
    "nreq,ndec,scatter,tokens",
    [(1, 0, 0, 1024), (1, 8, 0, 1024), (1, 8, 1, 1024), (2, 0, 0, 1024),
     (2, 8, 1, 1024), (1, 0, 0, 4096), (2, 8, 0, 4096)],
)  # fmt: skip
def test_out_rows_same_bits(tpu_devices, monkeypatch, nreq, ndec, scatter, tokens):
    for name in ("TPU_MINIMAX_M3_K29_GLUE", "TPU_MINIMAX_M3_DCP_HP_PREFILL_CONFIG",
                 "TPU_MINIMAX_M3_DCP_HP_ROW_SPLIT", "TPU_MINIMAX_M3_MSA_PREFILL_PAIRS",
                 "TPU_MINIMAX_M3_MSA_PREFILL_K23"):  # fmt: skip
        monkeypatch.setenv(name, os.environ.get(name, ""))  # restored after the test
    monkeypatch.setattr(msa_attention_lse, "MAX_FREE", True)
    monkeypatch.setattr(msa_attention_lse, "MAX_FREE_BF16_QUERIES", True)
    dcp = 8 if len(tpu_devices) >= 8 else 4
    base = head_parallel(dcp, nreq, ndec, scatter, rows=False, tokens=tokens)
    new = head_parallel(dcp, nreq, ndec, scatter, rows=True, tokens=tokens)
    assert np.abs(base[0][:, ndec : tokens - 24 - ndec]).sum() > 0
    np.testing.assert_array_equal(new[0], base[0])
    np.testing.assert_array_equal(new[1], base[1])


def test_rows_run_needs_two_replicas_and_whole_chunks(monkeypatch):
    """Runs of `ROWS_RUN` rows (and outputs as rows) only with "orows" and
    "osend", 2 replicas and 1024-row multiples; the queries' runs follow."""
    monkeypatch.setenv("TPU_MINIMAX_M3_K29_GLUE", BASE_GLUE + "+orows")
    assert H.rows_run(8192, 2) and H.q_send_run(8192, 2) == 16
    assert not H.rows_run(8192, 4) and H.q_send_run(8192, 4) == 8
    assert not H.rows_run(1536, 2)
    monkeypatch.setenv("TPU_MINIMAX_M3_K29_GLUE", BASE_GLUE)
    assert not H.rows_run(8192, 2) and H.q_send_run(8192, 2) == 8
