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
"""dcp_send_merge: the decode attention sends each KV head's
head blocks to their owners from inside the call (in a per-rank rotated KV
head order) and `msa_dcp_send_merge.finish` merges them: the bits of the
attention without sends followed by the one-hop merge
(`msa_dcp_merge_rh._call_direct`), on the 8 TensorCores of a tpu7x 2x2x1 (the
CPU interpreter does not run the attention kernel's bitcasts)."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")

import jax.numpy as jnp  # noqa: E402
from jax.sharding import Mesh  # noqa: E402
from jax.sharding import PartitionSpec as P  # noqa: E402

from tests.models.minimax_m3.experimental.d_tree import pin_d_tree  # noqa: E402
from vllm_torchtpu.models.minimax_m3.experimental import plan as model_plan  # noqa: E402
from vllm_torchtpu.models.minimax_m3.experimental.kernels import (  # noqa: E402
    msa_attention_lse,
    msa_dcp,
    msa_dcp_merge_rh,
    msa_dcp_send_merge,
    msa_fp4,
)

N, G, HG, D, TOPK, PAGE = 8, 4, 16, 128, 16, 128


def _tpu() -> bool:
    """On TPU (read at test time: collection must not start a JAX backend)."""
    return jax.devices()[0].platform == "tpu"


# String condition: evaluated at test setup, not at import.
needs_8_tpu = pytest.mark.skipif(
    "not _tpu() or len(jax.devices()) < N",
    reason="needs the 8 TensorCores of a tpu7x 2x2x1",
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
        (msa_attention_lse.K1_SLOT, "split16+w56"),
        (msa_attention_lse.K16_SLOT, "1"),
        (msa_attention_lse.ONE_CALL_SLOT, "1"),
        (msa_attention_lse.WORK_LIST_KERNEL_SLOT, "1"),
        (msa_attention_lse.DECODE_OPT_SLOT, "pair+rows"),
    ):
        model_plan.pin_value(k, v, monkeypatch)
    # The send merge is a D decode path (paired one-call calls).
    pin_d_tree(monkeypatch)
    return monkeypatch


def _attend(q, sel, local, limit, table, kv, sc, **kw):
    return msa_attention_lse.msa_sparse_attention_lse_heads(
        q, kv, sel, local, limit, table, sm_scale=D**-0.5, block_q=8, scale_cache=sc,
        interpret=not _tpu(), head_major=True, pages_per_step=16,
        step_widths=msa_dcp.DECODE_PAIR_STEP_WIDTHS, **kw,
    )  # fmt: skip


def _table():
    return msa_dcp_merge_rh.layout_table(jax.devices()[:N])


def _run(args, send, **pipeline):
    """``send``: None (attention, then the one-hop merge), "raw" or "pairs";
    `pipeline`: the pairs knobs of `msa_dcp_send_merge.spec` (defer, ...)."""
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
            y = msa_dcp_merge_rh._call_direct(G * HG, tokens, D, "x", not _tpu())(
                rank, out, lse[:, :tokens], hadamard
            )
            return y[None]
        order = msa_dcp_send_merge.head_order(rank[0], rh_table, G * HG, G, N)
        spec = msa_dcp_send_merge.spec("x", N, pairs=send == "pairs", **pipeline)
        sel_rot = jnp.take(ins[0], order, axis=1)
        out, lse, *sent = _attend(
            q, sel_rot, *ins[1:], dcp_send=spec, send_ids=(order, rank[0])
        )
        y = msa_dcp_send_merge.finish(
            out,
            lse,
            *sent,
            rank[0],
            num_kv_heads=G,
            pairs=send == "pairs",
            interpret=not _tpu(),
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
@pytest.mark.parametrize("reqs", [4, 24, 36, 56, 64])
def test_send_merge_pairs_pipeline_same_bits(served, reqs):
    """32 / 192 / 288 / 448 / 512 tokens: pairs whose non-own steps merge at the next
    step's end (`DcpSend.defer`), with the first step's merge at its own end
    (`send_first`), the last non-own step's copies ahead of the kept merge
    (`early`), or 2 / 8 head chunks: the bits of the pairs merged at each
    step's end."""
    args = _inputs(reqs, seed=reqs + 2)
    jax.clear_caches()
    ref = _run(args, send="pairs")
    for pipeline in (
        dict(defer=True),
        dict(defer=True, send_first=True),
        dict(defer=True, early=True),
        dict(defer=True, send_first=True, early=True),
        dict(chunks=2),
        dict(defer=True, send_first=True, early=True, chunks=8),
    ):
        got = _run(args, send="pairs", **pipeline)
        assert np.isfinite(got).all(), pipeline
        np.testing.assert_array_equal(ref, got, err_msg=str(pipeline))


def test_pairs_pipeline_apply(monkeypatch):
    sm = msa_dcp_send_merge
    model_plan.pin_value(sm.DEFER_SLOT, "192-512", monkeypatch)
    model_plan.pin_value(sm.EARLY_SLOT, "288-448", monkeypatch)
    model_plan.pin_value(sm.CHUNKS_SLOT, "192-256:2;448-448:8", monkeypatch)
    assert sm.pair_defer_applies(256) and not sm.pair_defer_applies(160)
    assert sm.pair_early_applies(320) and not sm.pair_early_applies(256)
    assert not sm.pair_send_first_applies(448)
    assert sm.pair_chunks(224) == 2 and sm.pair_chunks(448) == 8
    assert sm.pair_chunks(320) == msa_attention_lse.DCP_PAIR_CHUNKS
    # Each field only where its send applies.
    assert sm.spec("x", N, pairs=True, defer=True, early=True).early
    assert not sm.spec("x", N, pairs=True, early=True).early
    assert not sm.spec("x", N, defer=True).defer


def test_order_heads_select_same_values(monkeypatch):
    """The one-hot select puts the selections in each rank's call order as
    `jnp.take` does (ids incl. -1 padding; a fault: the identity order)."""
    table = msa_dcp_send_merge.order_table(None, G * HG, G, N)
    sel = np.random.default_rng(0).integers(-1, 5000, (16, G, TOPK)).astype(np.int32)
    for spec in ("", "16-16"):
        model_plan.pin_value(msa_dcp_send_merge.ORDER_SELECT_SLOT, spec, monkeypatch)
        for rank in range(N):
            order = jnp.asarray(table[rank])
            got = jax.jit(msa_dcp_send_merge.order_heads)(jnp.asarray(sel), order)
            np.testing.assert_array_equal(np.asarray(got), sel[:, table[rank]])
            assert got.dtype == jnp.int32
    assert not (sel[:, table[0]] == sel).all()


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


def test_applies(served):
    monkeypatch = served
    slot = msa_dcp_send_merge.SLOT

    model_plan.pin_value(slot, "16-32,128-512", monkeypatch)
    assert msa_dcp_send_merge.applies(16, 64, 4, 128, 8)
    assert not msa_dcp_send_merge.applies(64, 64, 4, 128, 8)
    assert msa_dcp_send_merge.applies(512, 64, 4, 128, 8)
    assert not msa_dcp_send_merge.applies(128, 64, 4, 128, 4)
    assert not msa_dcp_send_merge.applies(1024, 64, 4, 128, 8)  # past one decode call
    assert not msa_dcp_send_merge.applies(20, 64, 4, 128, 8)  # not whole 8-row tiles
    model_plan.pin_value(msa_attention_lse.ONE_CALL_SLOT, "0", monkeypatch)
    assert not msa_dcp_send_merge.applies(16, 64, 4, 128, 8)
    model_plan.pin_value(msa_attention_lse.ONE_CALL_SLOT, "1", monkeypatch)
    model_plan.pin_value(slot, "", monkeypatch)
    assert not msa_dcp_send_merge.applies(16, 64, 4, 128, 8)


def test_pairs_apply(monkeypatch):
    slot = msa_dcp_send_merge.PAIRS_SLOT
    model_plan.pin_value(slot, "16-16;192-512", monkeypatch)
    assert msa_dcp_send_merge.pairs_apply(16) and msa_dcp_send_merge.pairs_apply(256)
    assert not msa_dcp_send_merge.pairs_apply(128)

    model_plan.pin_value(slot, "64-512", monkeypatch)
    assert msa_dcp_send_merge.pairs_apply(128) and not msa_dcp_send_merge.pairs_apply(
        32
    )


def test_tight_vmem_applies(monkeypatch):
    slot = msa_dcp_send_merge.TIGHT_SLOT
    model_plan.pin_value(slot, "16-16;192-192;256-512", monkeypatch)
    assert msa_dcp_send_merge.tight_vmem_applies(16)
    assert msa_dcp_send_merge.tight_vmem_applies(512)
    assert not msa_dcp_send_merge.tight_vmem_applies(224)
    model_plan.pin_value(slot, "", monkeypatch)
    assert not msa_dcp_send_merge.tight_vmem_applies(16)
    assert msa_dcp_send_merge.spec("x", N, pairs=True).tight_vmem
    assert not msa_dcp_send_merge.spec("x", N, tight_vmem=False).tight_vmem


@pytest.mark.parametrize("rows", [40, 64])
def test_lane_columns_same_bits(rows):
    """Every weight column comes back broadcast along the lanes with its exact
    bits, through the one-hot dot or the lane permutes: weights 0, 1, the
    smallest normal and random ones in between (pairs: 40 columns, raw: 64)."""
    rng = np.random.default_rng(rows)
    tp = 256
    fac = np.exp(rng.uniform(-87.0, 0.0, (tp, rows))).astype(np.float32)
    fac[0] = 0.0
    fac[1] = 1.0
    fac[2] = np.finfo(np.float32).tiny
    order = [r * 8 + h for h in range(8) for r in range(rows // 8)]

    def broadcast(f):
        column = msa_dcp_send_merge.lane_columns(f, tp - 16, order)
        return jnp.stack([column(c) * jnp.ones((1, 128), jnp.float32) for c in order])

    got = np.asarray(jax.jit(broadcast)(jnp.asarray(fac)))
    want = np.broadcast_to(fac[: tp - 16, order].T[:, :, None], got.shape)
    np.testing.assert_array_equal(got, want)


def test_split3_sums_back_in_any_order():
    """The three bf16 parts of a scaled weight restore it exactly whatever
    order the MXU adds them in (round-to-nearest parts do not: hi + lo can
    span 25 bits when hi rounds up to a power of two)."""
    rng = np.random.default_rng(0)
    w = np.exp(rng.uniform(-87.0, 0.0, 200_000)).astype(np.float32)
    w = np.concatenate([w, [0.0, 1.0, np.finfo(np.float32).tiny]]).astype(np.float32)
    up = w * np.float32(2.0**64)
    parts = msa_dcp_send_merge.split3(jnp.asarray(up))
    hi, mid, lo = (np.asarray(p, np.float32) for p in parts)
    for a, b, c in ((hi, mid, lo), (hi, lo, mid), (mid, lo, hi)):
        np.testing.assert_array_equal((a + b) + c, up)
