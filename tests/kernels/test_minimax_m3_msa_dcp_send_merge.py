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
"""TPU_MINIMAX_M3_DCP_SEND_MERGE: the decode attention sends each KV head's
head blocks to their owners from inside the call (in a per-rank rotated KV
head order) and `msa_dcp_send_merge.finish` merges them: the bits of the
attention without sends followed by the one-hop merge
(`msa_dcp_merge_rh._call_direct`), on the 8 TensorCores of a tpu7x 2x2x1 (the
CPU interpreter does not run the attention kernel's bitcasts)."""

import functools

import numpy as np
import pytest

jax = pytest.importorskip("jax")

import jax.numpy as jnp  # noqa: E402
from jax.sharding import Mesh  # noqa: E402
from jax.sharding import PartitionSpec as P  # noqa: E402

from vllm_torchtpu.models.minimax_m3.kernels import (  # noqa: E402
    msa_attention_lse,
    msa_dcp,
    msa_dcp_merge_rh,
    msa_dcp_send_merge,
    msa_fp4,
)

N, G, HG, D, TOPK, PAGE = 8, 4, 16, 128, 16, 128


def _is_tpu() -> bool:
    return jax.devices()[0].platform == "tpu"


@pytest.fixture
def _require_8_tpu():
    if not _is_tpu() or len(jax.devices()) < N:
        pytest.skip("needs the 8 TensorCores of a tpu7x 2x2x1")


def needs_8_tpu(fn):
    return pytest.mark.multichip(
        pytest.mark.tpu_test(pytest.mark.usefixtures("_require_8_tpu")(fn))
    )
ROWS = 512  # page keys a request row


def _rank_inputs(rng, reqs, pool):
    """One rank's decode inputs: 8-row requests whose rows pick up to TOPK of
    `pool` of the request's keys (its pages on this rank)."""
    tokens = reqs * 8
    pages = reqs * pool + 8
    table = np.zeros(reqs * ROWS, np.int32)
    seq = np.arange(tokens) // 8
    sel = np.full((tokens, G, TOPK), -1, np.int32)
    perm = rng.permutation(pages)
    pools = []
    for r in range(reqs):
        p = np.sort(rng.choice(ROWS, pool, replace=False))
        table[r * ROWS + p] = perm[r * pool : (r + 1) * pool]
        pools.append(r * ROWS + p)
    for t in range(tokens):
        for h in range(G):
            # A rank holds none of some rows' blocks: -inf LSE, zero partial.
            n = rng.integers(0, min(pool, TOPK) + 1)
            sel[t, h, :n] = rng.choice(pools[seq[t]], n, replace=False)
    local = np.array([pools[s][-1] for s in seq], np.int32)
    limit = rng.integers(1, PAGE + 1, tokens).astype(np.int32)
    nib = rng.integers(0, 16, (pages, PAGE, G * 2 * D), dtype=np.uint8)
    kv = np.asarray(
        msa_fp4.pack_rows(jnp.asarray(np.where(nib == 8, 0, nib).astype(np.uint8)))
    )
    sc = rng.uniform(0.01, 0.05, (pages, msa_fp4.scale_rows(G), PAGE)).astype(
        np.float32
    )
    return sel, local, limit, table, kv, sc


def _inputs(reqs, pool=10, seed=0):
    rng = np.random.default_rng(seed)
    tokens = reqs * 8
    ranks = [_rank_inputs(rng, reqs, pool) for _ in range(N)]
    q = rng.standard_normal((tokens, G * HG, D)).astype(np.float32)
    stacked = [np.stack(x) for x in zip(*ranks)]
    return [jnp.asarray(q, jnp.bfloat16)] + [jnp.asarray(x) for x in stacked]


@pytest.fixture
def served(monkeypatch):
    """The served c48 / c64 4-bit decode levers (paired one-call calls)."""
    monkeypatch.setattr(msa_attention_lse, "MAX_FREE", True)
    monkeypatch.setattr(msa_attention_lse, "MXU_MASK", True)
    for k, v in (
        (msa_attention_lse.K1_ENV, "split16+w56"),
        (msa_attention_lse.K16_ENV, "1"),
        (msa_attention_lse.ONE_CALL_ENV, "1"),
        (msa_attention_lse.WORK_LIST_KERNEL_ENV, "1"),
        (msa_attention_lse.DECODE_OPT_ENV, "pair+rows"),
    ):
        monkeypatch.setenv(k, v)
    return monkeypatch


def _attend(q, sel, local, limit, table, kv, sc, **kw):
    return msa_attention_lse.msa_sparse_attention_lse_heads(
        q, kv, sel, local, limit, table, sm_scale=D**-0.5, block_q=8, scale_cache=sc,
        interpret=not _is_tpu(), head_major=True, pages_per_step=16,
        step_widths=msa_dcp.DECODE_PAIR_STEP_WIDTHS, **kw,
    )  # fmt: skip


def _table():
    return msa_dcp_merge_rh.layout_table(jax.devices()[:N])


def _run(args, send, defer=False, send_first=False, early=False, stage=False,
         chunks=None, late=False):
    """``send``: None (attention, then the one-hop merge), "raw" or "pairs"
    (`defer` / `send_first` / `early` / `stage` / `chunks` / `late`: the
    `DcpSend` fields)."""
    mesh = Mesh(np.array(jax.devices()[:N]), ("x",))
    rh_table = _table()
    # The served configuration: pairs only where the table pairs a chip's cores.
    assert send != "pairs" or msa_dcp_send_merge.pairs_ok(rh_table)
    hadamard = jnp.asarray(msa_fp4.hadamard(D).T, jnp.bfloat16)
    tokens = args[0].shape[0]

    def body(q, sel, local, limit, table, kv, sc, rank):
        ins = (sel[0], local[0], limit[0], table[0], kv[0], sc[0])
        if not send:
            out, lse = _attend(q, *ins)
            y = msa_dcp_merge_rh._call_direct(G * HG, tokens, D, "x", not _is_tpu())(
                rank, out, lse[:, :tokens], hadamard
            )
            return y[None]
        order = msa_dcp_send_merge.head_order(
            rank[0], rh_table, G * HG, G, N, late=late
        )
        spec = msa_dcp_send_merge.spec(
            "x", N, pairs=send == "pairs", defer=defer, send_first=send_first,
            early=early, stage=stage, chunks=chunks, late=late,
        )
        sel_rot = jnp.take(ins[0], order, axis=1)
        out, lse, recv, recv_lse, *late_sem = _attend(
            q, sel_rot, *ins[1:], dcp_send=spec, send_ids=(order, rank[0])
        )
        part = msa_dcp_send_merge.late_part(rh_table, G * HG, G, N)
        y = msa_dcp_send_merge.finish(
            out,
            lse,
            recv,
            recv_lse,
            rank[0],
            num_kv_heads=G,
            pairs=send == "pairs",
            interpret=not _is_tpu(),
            late=(*late_sem, part) if spec.late else None,
        )
        return y.reshape(tokens, -1)[None]

    f = jax.jit(
        jax.shard_map(
            body,
            mesh=mesh,
            in_specs=(P(),) + (P("x"),) * 7,
            out_specs=P("x"),
            check_vma=False,
        )
    )
    return np.asarray(f(*args, jnp.arange(N, dtype=jnp.int32)).astype(jnp.float32))


@needs_8_tpu
@pytest.mark.parametrize("reqs", [2, 4, 6, 16, 64])
def test_send_merge_same_bits(served, reqs):
    """16 / 32 / 48 / 128 / 512 tokens, one KV head a grid step (sends under
    the next steps): the bits of the attention and the one-hop merge."""
    args = _inputs(reqs, seed=reqs)
    jax.clear_caches()
    ref = _run(args, send=None)
    got = _run(args, send="raw")
    assert np.isfinite(got).all()
    np.testing.assert_array_equal(ref, got)


@needs_8_tpu
@pytest.mark.parametrize("reqs", [2, 16, 64])
def test_send_merge_pairs_close(served, reqs):
    """Pairs merge on chip first (a bf16 wire partial, as the recursive-
    halving merge): within two bf16 roundings of the one-hop merge, every
    token, and zero where no rank attended."""
    args = _inputs(reqs, seed=reqs + 1)
    jax.clear_caches()
    ref = _run(args, send=None)
    got = _run(args, send="pairs")
    assert np.isfinite(got).all()
    assert ((ref == 0) == (got == 0)).mean() > 0.999
    err = np.abs(got - ref) / np.maximum(np.abs(ref).max(axis=-1, keepdims=True), 1e-30)
    assert err.max() < 2 * 2.0**-8, err.max()


@needs_8_tpu
@pytest.mark.parametrize("reqs", [4, 24, 64])
def test_send_merge_pairs_defer_same_bits(served, reqs):
    """Pairs whose non-own steps merge at the next step's end (`DcpSend.defer`):
    the bits of the pairs merged at each step's end."""
    args = _inputs(reqs, seed=reqs + 2)
    jax.clear_caches()
    ref = _run(args, send="pairs")
    got = _run(args, send="pairs", defer=True)
    assert np.isfinite(got).all()
    np.testing.assert_array_equal(ref, got)


@needs_8_tpu
@pytest.mark.parametrize("reqs", [24, 64])
def test_send_merge_pairs_send_first_same_bits(served, reqs):
    """Deferring pairs whose first step still merges at its own end
    (`DcpSend.send_first`): the bits of the pairs merged at each step's end."""
    args = _inputs(reqs, seed=reqs + 3)
    jax.clear_caches()
    ref = _run(args, send="pairs")
    got = _run(args, send="pairs", defer=True, send_first=True)
    assert np.isfinite(got).all()
    np.testing.assert_array_equal(ref, got)


@needs_8_tpu
@pytest.mark.parametrize("reqs", [4, 8, 16, 64])
def test_send_merge_pairs_early_same_bits(served, reqs):
    """Deferring pairs whose last non-own step starts its copies before the
    kept merge, a merged buffer per step (`DcpSend.early`), also with
    `send_first`: the bits of the deferring pairs."""
    args = _inputs(reqs, seed=reqs + 5)
    jax.clear_caches()
    for send_first in (False, True):
        ref = _run(args, send="pairs", defer=True, send_first=send_first)
        got = _run(args, send="pairs", defer=True, send_first=send_first, early=True)
        assert np.isfinite(got).all()
        np.testing.assert_array_equal(ref, got)


@needs_8_tpu
@pytest.mark.parametrize("reqs", [4, 6, 8, 12, 16])
def test_send_merge_pairs_late_same_bits(served, monkeypatch, reqs):
    """Early pairs whose last non-own step's block the finish waits for
    (`DcpSend.late`, the in-place finish): the bits of the early pairs."""
    monkeypatch.setenv("TPU_MINIMAX_M3_DCP_SEND_MERGE_FINISH_IN_PLACE", "16-128")
    args = _inputs(reqs, seed=reqs + 11)
    jax.clear_caches()
    ref = _run(args, send="pairs", defer=True, early=True)
    got = _run(args, send="pairs", defer=True, early=True, late=True)
    assert np.isfinite(got).all()
    np.testing.assert_array_equal(ref, got)


@needs_8_tpu
@pytest.mark.parametrize("reqs", [4, 12, 16])
def test_send_merge_pair_chunks_same_bits(served, reqs):
    """Pairs exchanging a step's blocks in 1 / 2 head chunks
    (`DcpSend.chunks`): the bits of 4."""
    args = _inputs(reqs, seed=reqs + 7)
    jax.clear_caches()
    ref = _run(args, send="pairs", defer=True)
    for chunks in (1, 2):
        got = _run(args, send="pairs", defer=True, chunks=chunks)
        np.testing.assert_array_equal(ref, got)


@needs_8_tpu
@pytest.mark.parametrize("reqs", [2, 4, 16])
def test_send_merge_stage_same_bits(served, reqs):
    """Raw sends from per-step copies, retired at the call's end
    (`DcpSend.stage`): the bits of the raw sends."""
    args = _inputs(reqs, seed=reqs + 6)
    jax.clear_caches()
    ref = _run(args, send="raw")
    got = _run(args, send="raw", stage=True)
    assert np.isfinite(got).all()
    np.testing.assert_array_equal(ref, got)


def test_early_stage_apply(monkeypatch):
    from vllm_torchtpu import envs

    monkeypatch.setattr(
        envs, "TPU_MINIMAX_M3_DCP_SEND_MERGE_PAIR_EARLY", "32-64;96-128", raising=False
    )
    monkeypatch.setattr(envs, "TPU_MINIMAX_M3_DCP_SEND_MERGE_STAGE", "16-16",
                        raising=False)
    assert msa_dcp_send_merge.pair_early_applies(64)
    assert not msa_dcp_send_merge.pair_early_applies(160)
    assert msa_dcp_send_merge.stage_applies(16)
    assert not msa_dcp_send_merge.stage_applies(32)
    # Each field only where its send applies.
    assert msa_dcp_send_merge.spec("x", N, pairs=True, defer=True, early=True).early
    assert not msa_dcp_send_merge.spec("x", N, pairs=True, early=True).early
    assert not msa_dcp_send_merge.spec("x", N, pairs=True, stage=True).stage
    assert msa_dcp_send_merge.spec("x", N, stage=True).stage
    monkeypatch.setattr(envs, "TPU_MINIMAX_M3_DCP_SEND_MERGE_PAIR_LATE", "32-128",
                        raising=False)
    assert msa_dcp_send_merge.pair_late_applies(64)
    assert not msa_dcp_send_merge.pair_late_applies(160)
    assert msa_dcp_send_merge.spec("x", N, pairs=True, defer=True, early=True,
                                   late=True).late
    assert not msa_dcp_send_merge.spec("x", N, pairs=True, defer=True, late=True).late
    monkeypatch.setattr(envs, "TPU_MINIMAX_M3_DCP_SEND_MERGE_PAIR_CHUNKS",
                        "96-128:1", raising=False)
    assert msa_dcp_send_merge.pair_chunks(96) == 1
    assert msa_dcp_send_merge.pair_chunks(64) == msa_attention_lse.DCP_PAIR_CHUNKS


def test_order_ends_with_own_head():
    table = msa_dcp_merge_rh.layout_table(
        [
            type("D", (), dict(coords=((i // 2) % 2, i // 4, 0), core_on_chip=i % 2))
            for i in range(N)
        ]
    )
    assert msa_dcp_send_merge.pairs_ok(table)
    for t in (table, None):
        order = msa_dcp_send_merge.order_table(t, G * HG, G, N)
        for rank in range(N):
            assert sorted(order[rank]) == list(range(G))
            assert order[rank][-1] == rank // 2
            # Both cores of a chip attend the heads in step (pairs merge them).
            assert (order[rank] == order[rank ^ 1]).all()
    # On the 2x2x1 the first head is the diagonal chip's.
    order = msa_dcp_send_merge.order_table(table, G * HG, G, N)
    assert order[0][0] == 3 and order[2][0] == 2
    # Every rank's late block (`DcpSend.late`) is partial 3 of its sum: from
    # the chip two ahead (`finish`'s ``rank + 4``).
    assert msa_dcp_send_merge.late_part(table, G * HG, G, N) == 3
    # A mesh whose chips go round the 2x2 (a served decode mesh's order): the
    # late order ends each rank with the next chip, so every late block is
    # partial 4 (the chip one behind); both cores keep one order.
    coords = [(0, 0), (0, 1), (1, 1), (1, 0)]
    ring = msa_dcp_merge_rh.layout_table(
        [type("D", (), dict(coords=coords[i // 2] + (0,), core_on_chip=i % 2))
         for i in range(N)]
    )
    late = msa_dcp_send_merge.order_table(ring, G * HG, G, N, late=True)
    for rank in range(N):
        assert sorted(late[rank]) == list(range(G)) and late[rank][-1] == rank // 2
        assert late[rank][-2] == (rank // 2 + 1) % G
        assert (late[rank] == late[rank ^ 1]).all()
    assert msa_dcp_send_merge.late_part(ring, G * HG, G, N) == 4


@pytest.mark.parametrize("pairs,tokens", [(False, 16), (True, 32), (True, 96)])
def test_finish_in_place_same_bits(monkeypatch, pairs, tokens):
    """`finish` reading the partials in place gives the copying form's bits
    (interpret mode; every rank, NaN in the unused own slot of a raw recv)."""
    from vllm_torchtpu import envs

    rng = np.random.default_rng(tokens)
    local = G * HG // N
    out = jnp.asarray(rng.standard_normal((G * HG, tokens, D)), jnp.bfloat16)
    lse = jnp.asarray(3 * rng.standard_normal((G * HG, tokens)), jnp.float32)
    recv = jnp.asarray(rng.standard_normal((N, local, tokens, D)), jnp.bfloat16)
    recv_lse = jnp.asarray(3 * rng.standard_normal((N, local, tokens)), jnp.float32)
    for rank in range(N):
        r_o, r_l = recv, recv_lse
        if not pairs:  # no peer writes a rank's own slot
            r_o, r_l = r_o.at[rank].set(jnp.nan), r_l.at[rank].set(jnp.nan)
        got = []
        for spec in ("", f"{tokens}-{tokens}"):
            monkeypatch.setattr(envs, msa_dcp_send_merge.IN_PLACE_ENV, spec)
            y = msa_dcp_send_merge.finish(
                out, lse, r_o, r_l, rank, num_kv_heads=G, pairs=pairs, interpret=True
            )
            got.append(np.asarray(y).view(np.uint16))
        assert np.isfinite(got[0].view(jnp.bfloat16)).all()
        np.testing.assert_array_equal(got[0], got[1])


def test_order_heads_select_same_values(monkeypatch):
    """The one-hot select puts the selections in each rank's call order as
    `jnp.take` does (ids incl. -1 padding, a fault: the identity order)."""
    from vllm_torchtpu import envs

    table = msa_dcp_send_merge.order_table(None, G * HG, G, N)
    sel = np.random.default_rng(0).integers(-1, 5000, (16, G, TOPK)).astype(np.int32)
    for spec in ("", "16-16"):
        monkeypatch.setattr(envs, msa_dcp_send_merge.ORDER_SELECT_ENV, spec)
        for rank in range(N):
            order = jnp.asarray(table[rank])
            got = jax.jit(msa_dcp_send_merge.order_heads)(jnp.asarray(sel), order)
            np.testing.assert_array_equal(np.asarray(got), sel[:, table[rank]])
            assert got.dtype == jnp.int32
    assert not (sel[:, table[0]] == sel).all()


def test_rank_page_keys_commute_with_order_heads(monkeypatch):
    """`msa_dcp._attend_selected` orders the page keys, not the selections:
    the same arrays for every rank, padding tokens included."""
    from vllm_torchtpu import envs

    rng = np.random.default_rng(1)
    table = msa_dcp_send_merge.order_table(None, G * HG, G, N)
    sel = jnp.asarray(rng.integers(-1, 5000, (16, G, TOPK)).astype(np.int32))
    seq_id = jnp.asarray(rng.integers(0, 64, 16).astype(np.int32))
    valid = jnp.arange(16) < 13
    for spec in ("", "16-16"):
        monkeypatch.setattr(envs, msa_dcp_send_merge.ORDER_SELECT_ENV, spec)
        for rank in range(N):
            order = jnp.asarray(table[rank])
            keys = functools.partial(
                msa_dcp.rank_page_keys, seq_id=seq_id, valid=valid, rank=rank,
                dcp=N, pages_per_seq=1024,
            )  # fmt: skip
            want = keys(msa_dcp_send_merge.order_heads(sel, order))
            got = msa_dcp_send_merge.order_heads(keys(sel), order)
            np.testing.assert_array_equal(np.asarray(got), np.asarray(want))
            assert (np.asarray(got) >= 0).any()
    monkeypatch.setattr(envs, msa_dcp_send_merge.KEYS_FIRST_ENV, "16-160;256-256")
    applies = [msa_dcp_send_merge.keys_first_applies(t) for t in (16, 192, 256, 512)]
    assert applies == [True, False, True, False]


def test_applies(served):
    from vllm_torchtpu import envs

    monkeypatch = served

    monkeypatch.setattr(
        envs, "TPU_MINIMAX_M3_DCP_SEND_MERGE", "16-32,128-512", raising=False
    )
    assert msa_dcp_send_merge.applies(16, 64, 4, 128, 8)
    assert not msa_dcp_send_merge.applies(64, 64, 4, 128, 8)
    assert msa_dcp_send_merge.applies(512, 64, 4, 128, 8)
    assert not msa_dcp_send_merge.applies(128, 64, 4, 128, 4)
    assert not msa_dcp_send_merge.applies(1024, 64, 4, 128, 8)  # past one decode call
    assert not msa_dcp_send_merge.applies(20, 64, 4, 128, 8)  # not whole 8-row tiles
    monkeypatch.delenv(msa_attention_lse.ONE_CALL_ENV)
    assert not msa_dcp_send_merge.applies(16, 64, 4, 128, 8)
    monkeypatch.setenv(msa_attention_lse.ONE_CALL_ENV, "1")
    monkeypatch.setattr(envs, "TPU_MINIMAX_M3_DCP_SEND_MERGE", "", raising=False)
    assert not msa_dcp_send_merge.applies(16, 64, 4, 128, 8)


def test_pairs_apply(monkeypatch):
    from vllm_torchtpu import envs

    monkeypatch.setattr(
        envs, "TPU_MINIMAX_M3_DCP_SEND_MERGE_PAIRS", "16-16;192-512", raising=False
    )
    assert msa_dcp_send_merge.pairs_apply(16) and msa_dcp_send_merge.pairs_apply(256)
    assert not msa_dcp_send_merge.pairs_apply(128)

    monkeypatch.setattr(
        envs, "TPU_MINIMAX_M3_DCP_SEND_MERGE_PAIRS", "64-512", raising=False
    )
    assert msa_dcp_send_merge.pairs_apply(128) and not msa_dcp_send_merge.pairs_apply(
        32
    )


def test_tight_vmem_applies(monkeypatch):
    from vllm_torchtpu import envs

    monkeypatch.setattr(
        envs,
        "TPU_MINIMAX_M3_DCP_SEND_MERGE_TIGHT_VMEM",
        "16-16;192-192;256-512",
        raising=False,
    )
    assert msa_dcp_send_merge.tight_vmem_applies(16)
    assert msa_dcp_send_merge.tight_vmem_applies(512)
    assert not msa_dcp_send_merge.tight_vmem_applies(224)
    monkeypatch.setattr(
        envs, "TPU_MINIMAX_M3_DCP_SEND_MERGE_TIGHT_VMEM", "", raising=False
    )
    assert not msa_dcp_send_merge.tight_vmem_applies(16)
    assert msa_dcp_send_merge.spec("x", N, pairs=True).tight_vmem
    assert not msa_dcp_send_merge.spec("x", N, tight_vmem=False).tight_vmem
