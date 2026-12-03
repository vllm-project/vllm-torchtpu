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
"""Whole-step prototype: two `[GDN, GDN, GDN, QSA]` groups chained in one kernel (CPU).

Every QSA layer is a full in-kernel layer (HC mix, projection, norms, RoPE,
sparse attention, gate, o_proj). The reference chains the library's block
references with `project_reference` + `reference_rows` for the QSA layers.
"""

from __future__ import annotations

import dataclasses
import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh

from vllm_torchtpu.megakernel import kernel
from vllm_torchtpu.megakernel.blocks.hc import RESIDUAL_OUT
from vllm_torchtpu.megakernel.exec_spec import ExecSpec, Tiles
from vllm_torchtpu.megakernel.models import qwen38
from vllm_torchtpu.megakernel.models.qwen38_pack import shard_step_inputs
from vllm_torchtpu.megakernel.ops import BF16, F32, FP8
from vllm_torchtpu.megakernel.wholestep import inputs as wi
from vllm_torchtpu.megakernel.wholestep.qsa_full import KV_NEW
from vllm_torchtpu.megakernel.wholestep.spec import wholestep_spec

_TILES = Tiles(bank=1 << 20, nbd=10, nbe=8, ebank=512 << 10, vmem_mib=64)
G = qwen38.TINY
BUDGET, PAGES, L = 64, 8, 8
KV_LEN = [0, 1, 9, 100, 255, 257, 130, 64]  # empty row, single token, tile edges


def _run(
    key: int = 11,
    T: int = 4,
    zero: tuple[str, ...] = (),
    identical_experts: bool = False,
    hc_fp8: bool = False,
    dense_fp8: bool = False,
):
    R = 2
    ex = ExecSpec(R=R, B=2 * T, T=T, ctx=128, interpret=True, tiles=_TILES)
    # Router gain: eight chained layers drift enough for a near-tied top-k router logit
    # to flip one row's expert set; the library tests use the same knob for the same
    # reason.
    d = wi.random_wholestep_inputs(
        key,
        G,
        ex,
        L,
        budget=BUDGET,
        n_pages=PAGES,
        kv_len=KV_LEN,
        zero=zero,
        identical_experts=identical_experts,
    )
    if hc_fp8:  # the reference sees the FP8-rounded HC weights
        for name in ("moe", "qsa_full", "gdn"):
            for k in ("down", "inj", "up"):
                w = d["hc"][name][k]
                q, sc = wi._fp8_columns(w)
                d["hc"][name][k] = (q.astype(jnp.float32) * sc[..., None, :]).astype(w.dtype)
    if dense_fp8:
        d = wi.dense_fp8_rounded(d)
    ref, kv_ref = wi.wholestep_reference(G, ex, d, L)
    spec = wholestep_spec(
        G, R, L=L, qsa=dict(budget=BUDGET), hc_fp8=hc_fp8, dense_fp8=dense_fp8
    )
    w_mk, states = wi.pack_wholestep(
        spec, G, ex, d, L, hc_fp8=hc_fp8, dense_fp8=dense_fp8
    )
    mesh = Mesh(np.array(jax.devices()[:R]), ("tp",))
    pos_mk, hid_mk, w_mk, st_mk = shard_step_inputs(
        mesh, ex, d["inp"].pos, d["inp"].x, w_mk, states
    )
    assert [x.name for x in kernel.extra_inputs(spec, ex)] == wi.EXTRA_NAMES
    step, _ = kernel.make_step(mesh, spec, ex)
    _, outs = step(pos_mk, hid_mk, w_mk, st_mk, *wi.extras(d, mesh, R))
    B = ex.B
    res = np.asarray(outs[RESIDUAL_OUT].reshape(R, ex.M, -1)[:, :B], np.float32)
    kv = np.asarray(outs[KV_NEW], np.float32).reshape(R, L // G.att_every, ex.M, -1)[
        :, :, :B
    ]
    x = np.asarray(d["inp"].x[:B], np.float32)
    return res, np.asarray(ref, np.float32), x, kv, np.asarray(kv_ref, np.float32)


def _assert_within_budget(res: np.ndarray, ref: np.ndarray, layers: int = L) -> None:
    """The segment test's budget (mean 1e-2, q999 5e-2, max 1e-1 of mean |ref|, set for
    L = 4: eight BF16-rounded sublayers), scaled by sqrt(sublayers / 8): BF16 rounding
    of the
    residual stream accumulates as a random walk over the sublayers. Measured with
    identical
    experts (no router flips, no outlier rows): L = 4 mean 0.0046 / q999 0.0475 / max
    0.098;
    L = 8 mean 0.0084 / q999 0.0590 / max 0.0755 (library segment L = 4: 0.0047 / 0.0446
    /
    0.047)."""
    k = np.sqrt(2 * layers / 8)
    scale = float(np.abs(ref).mean())
    for r in range(res.shape[0]):
        d = np.abs(res[r] - ref)
        assert d.mean() < 1e-2 * k * scale, (r, d.mean(), scale)
        # q999 6e-2 (was 5e-2): the sigmoid(z) GDN gate passes more BF16 rounding (first
        # QSA
        # layer's K/V rows: 0.0313 vs 0.0281); the segment parity tests moved 5e-2 ->
        # 6e-2.
        assert np.quantile(d, 0.999) < 6e-2 * k * scale, (
            r,
            np.quantile(d, 0.999),
            scale,
        )
        assert d.max() < 1e-1 * k * scale, (r, d.max(), scale)


def test_two_groups_identical_experts_match_reference():
    """Strict: with routing flips made harmless, every row is inside the budget."""
    res, ref, x, kv, kv_ref = _run(identical_experts=True)
    assert float(np.std(ref - x)) > 0.05
    _assert_within_budget(res, ref)
    # The step's K/V rows (cache-write payload): the first QSA layer's input has seen
    # three
    # layers of drift, the second's seven; both inside the residual's depth-scaled
    # budget.
    # atol 4e-2: Qwen3.8's sigmoid(z) GDN gate passes more of the BF16-rounded GDN
    # output
    # than silu did (5 of 8192 elements at 0.035; the segment tests widened likewise).
    np.testing.assert_allclose(kv[:, 0], kv_ref[:, 0], rtol=2e-2, atol=4e-2)
    for o in range(kv.shape[1]):
        for r in range(kv.shape[0]):  # per-rank projections: per-rank references
            _assert_within_budget(kv[r : r + 1, o], kv_ref[r, o], layers=4 * (o + 1))


def test_two_groups_fp8_hc_weights_match_reference():
    """VLLM_TPU_MK_HC_FP8: with FP8 E4M3 HC mix weights (per-column scales) the kernel
    matches a reference built from the same FP8-rounded weights inside the BF16
    budget, and differs from the BF16-weight kernel (the FP8 path is live)."""
    res8, ref8, _, _, _ = _run(identical_experts=True, hc_fp8=True)
    res, _, _, _, _ = _run(identical_experts=True)
    assert not np.array_equal(res8, res)
    _assert_within_budget(res8, ref8)


def test_two_groups_fp8_dense_weights_match_reference():
    """VLLM_TPU_MK_DENSE_FP8: with FP8 GDN, QSA and shared-expert projections
    (per-column scales) the kernel matches a reference built from the same FP8-rounded
    weights inside the BF16 budget, and differs from the BF16-weight kernel."""
    res8, ref8, _, kv8, kv_ref8 = _run(identical_experts=True, dense_fp8=True)
    res, _, _, _, _ = _run(identical_experts=True)
    assert not np.array_equal(res8, res)
    _assert_within_budget(res8, ref8)
    np.testing.assert_allclose(kv8[:, 0], kv_ref8[:, 0], rtol=2e-2, atol=4e-2)


def test_two_groups_random_experts_statistical():
    """Random experts: a 1-ulp difference upstream of a router may flip one row's top-k
    (seen as a single-row outlier, absent with MoE silenced); bound the mean and the
    number of outlier rows instead of every element."""
    res, ref, x, _, _ = _run()
    scale, k = float(np.abs(ref).mean()), np.sqrt(2 * L / 8)
    for r in range(res.shape[0]):
        d = np.abs(res[r] - ref)
        assert d.mean() < 1e-2 * k * scale, (r, d.mean(), scale)
        assert int((d.max(axis=1) > 1e-1 * k * scale).sum()) <= 2, (
            r,
            d.max(axis=1),
            scale,
        )


def test_two_groups_budget_catches_a_dropped_qsa_layer(monkeypatch):
    """Positive control: the strict budget rejects a kernel whose QSA layers add
    nothing."""
    from vllm_torchtpu.megakernel.wholestep.qsa_full import QSAFullBlock

    orig = QSAFullBlock.emit
    monkeypatch.setattr(
        QSAFullBlock,
        "emit",
        lambda self, ctx, ln, slot: 0.0 * orig(self, ctx, ln, slot),
    )
    res, ref, _, _, _ = _run(identical_experts=True)
    with pytest.raises(AssertionError):
        _assert_within_budget(res, ref)


# --------------------------------------------------------------------- stage B
MAX_GROUPS = 1024
CTX = [
    3000,
    100,
]  # request 0: n_vis 750 > K (top-K path); request 1: n_vis 25 <= K (select all)


def _run_b(key: int = 13, T: int = 4, identical_experts: bool = True):
    from vllm_torchtpu.megakernel.wholestep.qsa_full_b import DBG_IDS, DBG_IQ

    R = 2
    ex = ExecSpec(R=R, B=2 * T, T=T, ctx=128, interpret=True, tiles=_TILES)
    d = wi.random_wholestep_inputs(
        key, G, ex, L, budget=BUDGET, n_pages=PAGES, identical_experts=identical_experts
    )
    d = wi.add_indexer_inputs(key, G, ex, d, L, max_groups=MAX_GROUPS, ctx=CTX)
    ref, _ = wi.wholestep_reference(G, ex, d, L)
    pps = d["mtab"].shape[1]
    spec = wholestep_spec(
        G,
        R,
        L=L,
        qsa=dict(budget=BUDGET),
        indexed=dict(max_groups=MAX_GROUPS, pages_per_seq=pps, debug=True),
    )
    w_mk, states = wi.pack_wholestep(spec, G, ex, d, L)
    mesh = Mesh(np.array(jax.devices()[:R]), ("tp",))
    pos_mk, hid_mk, w_mk, st_mk = shard_step_inputs(
        mesh, ex, d["inp"].pos, d["inp"].x, w_mk, states
    )
    assert [x.name for x in kernel.extra_inputs(spec, ex)] == wi.EXTRA_NAMES_B
    step, _ = kernel.make_step(mesh, spec, ex)
    _, outs = step(pos_mk, hid_mk, w_mk, st_mk, *wi.extras_b(d, mesh, R))
    B, n_att = ex.B, L // G.att_every
    res = np.asarray(outs[RESIDUAL_OUT].reshape(R, ex.M, -1)[:, :B], np.float32)
    iq = np.asarray(outs[DBG_IQ], np.float32).reshape(R, n_att, ex.M, -1)[0, :, :B]
    ids = np.asarray(outs[DBG_IDS]).reshape(R, n_att, ex.M, -1)[0, :, :B]
    return (
        res,
        np.asarray(ref, np.float32),
        np.asarray(d["inp"].x[:B], np.float32),
        iq,
        ids,
        d,
        ex,
    )


def test_in_kernel_selection_exact_on_its_own_queries():
    """Strict: the kernel's selected group ids equal the stock rule (top-K, ties ->
    lower id;
    all visible groups when n_vis <= K) applied to the kernel's own index queries, every
    row
    and QSA layer. Separates selection logic (must be exact) from upstream rounding."""
    from vllm_torchtpu.megakernel.wholestep.indexer import score_rows, topk_reference

    _, _, _, iq, ids, d, ex = _run_b()
    T = ex.T
    for o in range(iq.shape[0]):
        for r in range(ex.B):
            qr = jnp.asarray(iq[o, r].reshape(4, -1), BF16)
            st = np.asarray(score_rows(qr, d["ck"][r // T]))[0]
            n = int(d["nvis"][r])
            want = set(topk_reference(st, n, BUDGET))
            got = set(ids[o, r, : min(n, BUDGET)].tolist())
            assert got == want, (o, r, len(got ^ want))


def test_two_groups_in_kernel_indexer_match_reference():
    """End to end: select-all rows (request 1) strictly inside the depth-scaled budget;
    top-K rows (request 0) may see a boundary flip from 1-ulp drift upstream of the
    indexer
    (as MoE routing does), so they are bounded statistically."""
    res, ref, x, _, _, _, ex = _run_b()
    assert float(np.std(ref - x)) > 0.05
    T = ex.T
    _assert_within_budget(res[:, T : 2 * T], ref[T : 2 * T])
    scale, k = float(np.abs(ref).mean()), np.sqrt(2 * L / 8)
    for r in range(res.shape[0]):
        d = np.abs(res[r, :T] - ref[:T])
        assert int((d.max(axis=1) > 1e-1 * k * scale).sum()) <= 2, (
            r,
            d.max(axis=1),
            scale,
        )


def test_selection_check_catches_an_off_by_one_id(monkeypatch):
    """Positive control for the strict selection check: ids shifted by one group fail
    it."""
    from vllm_torchtpu.megakernel.wholestep import indexer as ix

    orig = ix.compact_row
    monkeypatch.setattr(ix, "compact_row", lambda *a, **k: orig(*a, **k) + 1)
    with pytest.raises(AssertionError):
        test_in_kernel_selection_exact_on_its_own_queries()


# --------------------------------------------------------------------- stage C
CTX_C = [
    3001,
    100,
]  # request 0: g_a holds one old token; request 1: g_a starts at the step


def _run_c(key: int = 17, T: int = 4, long: bool = False, shard: bool = False, rank_ids: bool = False,
           union: bool = False, stats: bool = False, loop: bool = False, ctx: list | None = None,
           max_groups: int | None = None, phys: bool = False, dcp: int = 1, dcp_pool: bool = True,
           shared_kv: bool = False, cdcp: bool = False, cdcp_keys: bool = True, ck_fn=None,
           async_dma: bool = False, B: int | None = None, xreq: int = 0,
           skip_idle: bool = False, xmerge: bool = False, key_mp: int = 0, key_slots: int = 2,
           union_split: int = 0, R: int = 2, geom=None, early_loads: bool = False,
           pair_score: bool = False, row_io: bool = False, block_tokens: int = 128,
           sel_out: bool = False):
    from vllm_torchtpu.megakernel.wholestep.qsa_full_b import DBG_IDS, DBG_IQ
    from vllm_torchtpu.megakernel.wholestep.qsa_full_c import (
        CK_NEW,
        IR_NEW,
        KR_NEW,
        RING_NEW,
    )

    g_ = G if geom is None else geom  # geometry (`geom`: e.g. more heads for R = 4)
    CTX = CTX_C if ctx is None else ctx
    MG = MAX_GROUPS if max_groups is None else max_groups
    tiles = dataclasses.replace(_TILES, row_io=True) if row_io else _TILES
    ex = ExecSpec(R=R, B=2 * T if B is None else B, T=T, ctx=128, interpret=True, tiles=tiles)
    d = wi.random_wholestep_inputs(
        key, g_, ex, L, budget=BUDGET, n_pages=PAGES, identical_experts=True
    )
    d = wi.add_indexer_inputs(
        key, g_, ex, d, L, max_groups=MG, ctx=CTX, block_tokens=block_tokens
    )
    if ck_fn is not None:  # test-chosen compressed keys (e.g. tie-heavy scores)
        d["ck"] = ck_fn(d["ck"])
    d = wi.add_step_inputs(key, g_, ex, d, L, ctx=CTX)
    if (
        long
    ):  # served long-context mode: HBM page tables, one request's scores at a time
        d = wi.add_carrier(key, d, mp=key_mp)
        d["hbm_tables"] = True
    if shared_kv:  # the ranks share one KV head (a DCP pair): same K/V columns, same pool
        kv = 2 * g_.HD  # `[q0|g0|..|k|v]`: K and V are the last two 256-wide column blocks
        d["qkvg"] = d["qkvg"].at[1:, ..., -kv:].set(
            jnp.broadcast_to(d["qkvg"][:1, ..., -kv:], d["qkvg"][1:, ..., -kv:].shape)
        )
        d["pool"] = jnp.broadcast_to(d["pool"][:1], d["pool"].shape)
    ref, _ = wi.wholestep_reference(g_, ex, d, L)
    steps = d.pop("_step_out")
    pps = d["mtab"].shape[1]
    if dcp > 1 and dcp_pool:
        _dcp_split(d)
    if cdcp and cdcp_keys:
        _ck_split(d)
    long_kw = dict(carrier="bf16", chunk_pages=8, hbm_tables=True, per_request_scores=True,
                   bounded_chunks=True, shard_index=shard, union_attn=union,
                   union_stats=stats, union_phys=phys, loop_requests=loop, dcp=dcp,
                   compressed_dcp=cdcp, xreq_prefetch=xreq, skip_idle=skip_idle,
                   manager_pages=key_mp, key_slots=key_slots,
                   **(dict(xmerge=True) if xmerge else {}),
                   **(dict(union_split=union_split) if union_split else {}),
                   **(dict(early_loads=True) if early_loads else {}),
                   **(dict(pair_score=True) if pair_score else {}),
                   **(dict(sel_out=True) if sel_out else {}))
    spec = wholestep_spec(
        g_,
        R,
        L=L,
        qsa=dict(budget=BUDGET),
        step=True,
        indexed=dict(
            max_groups=MG, pages_per_seq=pps, debug=True, async_dma=async_dma,
            **(long_kw if long else {})
        ),
    )
    w_mk, states = wi.pack_wholestep(spec, g_, ex, d, L)
    mesh = Mesh(np.array(jax.devices()[:R]), ("tp",))
    pos_mk, hid_mk, w_mk, st_mk = shard_step_inputs(
        mesh, ex, d["inp"].pos, d["inp"].x, w_mk, states
    )
    io = ex.IO_ROWS  # `Tiles.row_io`: the hidden input and the row outputs at B rows
    if io < ex.M:
        hid_mk = jax.device_put(
            hid_mk.reshape(R, ex.M, -1)[:, :io].reshape(R * io, -1), hid_mk.sharding
        )
    names = list(wi.EXTRA_NAMES_C)
    if long:
        names.insert(names.index("qsa_ck") + 1, "qsa_cktab")
    assert [x.name for x in kernel.extra_inputs(spec, ex)] == names
    step, _ = kernel.make_step(mesh, spec, ex)
    _, outs = step(pos_mk, hid_mk, w_mk, st_mk, *wi.extras_c(d, mesh, R))
    B, n_att, nreq = ex.B, L // g_.att_every, ex.M // T
    res = np.asarray(outs[RESIDUAL_OUT].reshape(R, io, -1)[:, :B], np.float32)
    ck = np.asarray(outs[CK_NEW], np.float32).reshape(R, n_att, nreq, -1)[0]
    ring = np.asarray(outs[RING_NEW], np.float32).reshape(R, n_att, nreq, 8, -1)[0]
    iq = np.asarray(outs[DBG_IQ], np.float32).reshape(R, n_att, ex.M, -1)[0, :, :B]
    ids = np.asarray(outs[DBG_IDS]).reshape(R, n_att, ex.M, -1)[:, :, :B]
    ids = ids if rank_ids else ids[0]
    x0 = np.asarray(d["inp"].x[:B], np.float32)
    d["_kr_new"] = np.asarray(outs[KR_NEW], np.float32).reshape(R, n_att, io, -1)[
        :, :, :B
    ]
    d["_ir_new"] = np.asarray(outs[IR_NEW], np.float32).reshape(R, n_att, io, -1)[
        :, :, :B
    ]
    d["_kv_new"] = np.asarray(outs[KV_NEW], np.float32).reshape(R, n_att, io, -1)[
        :, :, :B
    ]
    if stats:
        from vllm_torchtpu.megakernel.wholestep.qsa_full_c import (
            UNION_STATS,
            UNION_STATS_REQS,
        )

        d["_stats"] = np.asarray(outs[UNION_STATS]).reshape(
            R, n_att, UNION_STATS_REQS, -1
        )[:, :, :nreq]
    if sel_out:
        from vllm_torchtpu.megakernel.wholestep.qsa_full_c import SEL_OUT

        d["_sel"] = np.asarray(outs[SEL_OUT]).reshape(R, n_att, nreq, -1)
    return res, np.asarray(ref, np.float32), x0, ck, ring, steps, iq, ids, d


def test_step_on_512_token_blocks_reads_the_last_table_column():
    """Main-pool blocks of 512 tokens (the served pools: a page-table column per block,
    `max_groups * 4 / 512` of them) with request 0's context reaching the last column:
    the union kernel's per-copy addresses (`tab[v >> shift]` from the SMEM table window)
    and the physical-id scan of the table row (`union_phys`) read the same rows, bit for
    bit."""
    kw = dict(long=True, rank_ids=True, union=True, ctx=[4 * 1024 - 8, 100],
              max_groups=1024)  # 4096 tokens: 8 columns of 512
    base = _run_c(**kw, block_tokens=512)
    phys = _run_c(**kw, block_tokens=512, phys=True)
    assert np.isfinite(base[0]).all()
    for i, name in ((0, "residual"), (3, "ck_new"), (4, "ring_new"), (7, "ids")):
        np.testing.assert_array_equal(phys[i], base[i], err_msg=name)


def test_row_io_bit_identical():
    """`Tiles.row_io` (the whole-step call's): hidden input and the residual / K-V /
    raw-key outputs at the B live rows instead of M give the same values bitwise."""
    base = _run_c()
    io = _run_c(row_io=True)
    for i in (0, 3, 4, 6, 7):  # residual, compressed keys, rings, queries, ids
        np.testing.assert_array_equal(np.asarray(base[i]), np.asarray(io[i]))
    for k in ("_kr_new", "_ir_new", "_kv_new"):
        np.testing.assert_array_equal(base[8][k], io[8][k])


def _dcp_split(d: dict) -> None:
    """Main-KV DCP-2 layout of the replicated test pool, in place: table column `c` now covers
    tokens `[2cB, 2(c+1)B)` at page `mtab[2c]`; rank 0 keeps that page (its first `B` tokens),
    rank 1's copy of it gets page `mtab[2c + 1]`'s rows (the next `B`), and every odd-column page
    is NaN-poisoned on both ranks (nothing may read it)."""
    pool = np.array(d["pool"])  # [R, pages, B, 1, 4, 256] FP8
    mtab = np.asarray(d["mtab"])
    even, odd = mtab[..., 0::2], mtab[..., 1::2]
    n = odd.shape[-1]
    nan = np.full(pool.shape[2:], np.nan, np.float32).astype(pool.dtype)
    for r in range(pool.shape[0]):
        src = pool[r].copy()
        for e, o in zip(even[..., :n].ravel(), odd.ravel()):
            if r == 1:
                pool[r, e] = src[o]
        for o in set(odd.ravel().tolist()) - set(even.ravel().tolist()):
            pool[r, o] = nan
    d["pool"] = jnp.asarray(pool)
    pad = np.zeros_like(mtab[..., : mtab.shape[-1] - even.shape[-1]])
    d["mtab"] = jnp.asarray(np.concatenate([even, pad], axis=-1))


def _ck_split(d: dict, R: int = 2) -> None:
    """Compressed-key DCP-2 layout of the test carrier, in place: rank r's copy of request q's
    first half of `cktab` pages holds its own groups in local order (local `l` -> group
    `(l // gpp) * 2 gpp + r gpp + l % gpp`, `gpp` = groups per pool block), and every other
    page is NaN-poisoned on that rank (nothing may read it)."""
    car = np.asarray(d["carrier"].astype(jnp.float32))  # [pages, 16, 2, width]
    n_pages, width = car.shape[0], car.shape[-1]
    flat = car.reshape(n_pages, 32, width)
    tab = np.asarray(d["cktab"])
    ck = np.asarray(d["ck"].astype(jnp.float32))  # [requests, groups, 128]
    gpp = d["pool"].shape[2] // 4
    half = tab.shape[1] // R
    l = np.arange(half * 32)
    out = np.full((R, n_pages, 32, width), np.nan, np.float32)
    for r in range(R):
        gid = (l // gpp) * (R * gpp) + r * gpp + l % gpp
        for q in range(tab.shape[0]):
            keys = np.zeros((half * 32, width), np.float32)
            keys[:, : ck.shape[-1]] = ck[q, gid]
            out[r, tab[q, :half]] = keys.reshape(half, 32, width)
    d["carrier"] = jnp.asarray(out.reshape(R, n_pages, 16, 2, width), BF16)


def _cdcp_runs(monkeypatch, **kw):
    """(replicated-key DCP-2 run, compressed-key DCP-2 run) of `_run_c(long, union, shard)`."""
    from vllm_torchtpu.models.vllm.qwen4_exp import pool_layout

    monkeypatch.setenv(pool_layout.MAIN_KV_DCP_ENV, "2")
    base_kw = dict(long=True, rank_ids=True, union=True, shard=True, shared_kv=True, dcp=2)
    base_kw.update(kw)
    return _run_c(**base_kw), _run_c(**base_kw, cdcp=True)


def _assert_same_selection(run: tuple, base: tuple) -> None:
    """Same pool-path ids per row (as sets: the pair layout lists rank 0's groups first), on
    every rank, and the same step outputs."""
    a, b = np.sort(run[7], axis=-1), np.sort(base[7], axis=-1)
    np.testing.assert_array_equal(a, b)
    assert np.isfinite(run[0]).all()
    for i, name in ((0, "residual"), (3, "ck_new"), (4, "ring_new")):
        np.testing.assert_array_equal(run[i], base[i], err_msg=name)


@pytest.mark.parametrize("loop", [False, True])
def test_compressed_dcp2_selection_matches_replicated_keys(monkeypatch, loop):
    """Compressed-key DCP-2 (`compressed_dcp`, R = 2 = one pair): each rank holds only its own
    groups' keys (`_ck_split`, the rest NaN-poisoned), scores them, the pair swaps score halves
    and both select over the whole set. Same selection and bit-identical outputs as the
    replicated-key DCP-2 kernel; the compressed kernel on unsplit keys (it would score the
    wrong groups for every odd-gpp span) is caught."""
    base, run = _cdcp_runs(monkeypatch, loop=loop)
    _assert_same_selection(run, base)
    with pytest.raises(AssertionError):
        _assert_same_selection(_run_c(long=True, rank_ids=True, union=True, shard=True,
                                      shared_kv=True, dcp=2, loop=loop, cdcp=True,
                                      cdcp_keys=False), base)


def test_compressed_dcp2_ties_break_to_the_lower_group(monkeypatch):
    """Tie-heavy: every key repeats with period 3 groups, so most scores tie and the top-K
    boundary lands inside a run of equal scores that spans both ranks' groups. The pair
    selection keeps the lower group ids exactly as the replicated selection does."""
    def ties(ck):
        G_ = ck.shape[1]
        return ck[:, np.arange(G_) % 3]

    base, run = _cdcp_runs(monkeypatch, loop=True, ck_fn=ties)
    _assert_same_selection(run, base)


def test_dcp2_union_attention_matches_replicated(monkeypatch):
    """Main-KV DCP-2 (`dcp=2`, R = 2 = one pair sharing a KV head): each rank holds half of every request's main
    KV (`_dcp_split`, the other half NaN-poisoned), attends both ranks' heads over the groups it
    owns and the pair combines by LSE. Matches the replicated union kernel to f32 combine
    rounding; the DCP kernel on the unsplit pool (wrong rows for every odd-B span) is caught."""
    from vllm_torchtpu.models.vllm.qwen4_exp import pool_layout

    base = _run_c(long=True, rank_ids=True, union=True, shard=True, shared_kv=True)
    scale = float(np.abs(base[1]).mean())

    def close(run: tuple) -> None:
        dd = np.abs(run[0] - base[0])
        assert np.isfinite(run[0]).all()
        assert dd.max() < 1e-2 * scale, dd.max() / scale
        np.testing.assert_array_equal(run[7], base[7])  # selection untouched

    monkeypatch.setenv(pool_layout.MAIN_KV_DCP_ENV, "2")
    close(_run_c(long=True, rank_ids=True, union=True, shard=True, shared_kv=True, dcp=2))
    with pytest.raises(AssertionError):
        close(_run_c(long=True, rank_ids=True, union=True, shard=True, shared_kv=True, dcp=2,
                     dcp_pool=False))


@pytest.mark.parametrize("long", [False, True])
def test_step_selection_exact_on_its_own_queries(long):
    """Strict: the pool-path ids are the stock selection (from the kernel's own queries
    and
    its own completed-group key) restricted to groups older than the step, every
    row/layer.
    `long`: HBM page tables with per-layer SMEM windows and per-request score buffers.
    """
    from vllm_torchtpu.megakernel.wholestep.indexer import score_rows, topk_reference

    _, _, _, ck, _, _, iq, ids, d = _run_c(long=long)
    T = 4
    for o in range(iq.shape[0]):
        for r in range(iq.shape[1]):
            q = r // T
            c0 = int(d["ctxq"][q])
            p3 = c0 + (3 - c0 % 4) % 4
            qr = jnp.asarray(iq[o, r].reshape(4, -1), BF16)
            st = np.array(score_rows(qr, d["ck"][q]))[0]
            st[p3 // 4] = np.asarray(
                score_rows(
                    qr, jnp.broadcast_to(jnp.asarray(ck[o, q], BF16), (8, ck.shape[-1]))
                )
            )[0, 0]
            n = int(d["nvis"][r])
            want = {i for i in topk_reference(st, n, BUDGET) if i < c0 // 4}
            got = set(ids[o, r, : len(want)].tolist())
            assert got == want, (o, r, len(got ^ want))


def test_sharded_indexer_matches_unsharded():
    """`shard_index`: each rank scores and selects its own request (R = 2, two
    requests), then
    the ranks exchange ids, lengths and `g_a` flags. Every rank ends with the unsharded
    kernel's
    pool-path ids, and the step's outputs are bit-identical (same ids, same attention
    order)."""
    base = _run_c(long=True, rank_ids=True)
    shard = _run_c(long=True, shard=True, rank_ids=True)
    ids_b, ids_s = base[7], shard[7]
    for r in range(
        ids_s.shape[0]
    ):  # every rank holds every row's ids after the exchange
        np.testing.assert_array_equal(ids_s[r], ids_b[0])
    for i, name in ((0, "residual"), (3, "ck_new"), (4, "ring_new")):
        np.testing.assert_array_equal(shard[i], base[i], err_msg=name)


@pytest.mark.parametrize("dcp", [1, 2])
def test_union_stacked_rows_bit_identical(monkeypatch, dcp):
    """`union_attn.STACK_ROWS`: a request's rows scored and accumulated as one stacked
    `[T * nh, 256]` matmul / softmax per tile give bit-identical outputs to the per-row loop,
    with and without main-KV DCP."""
    from vllm_torchtpu.megakernel.wholestep import union_attn as ua
    from vllm_torchtpu.models.vllm.qwen4_exp import pool_layout

    kw = dict(long=True, rank_ids=True, union=True, shard=True, shared_kv=True)
    if dcp > 1:
        monkeypatch.setenv(pool_layout.MAIN_KV_DCP_ENV, str(dcp))
        kw["dcp"] = dcp
    monkeypatch.setattr(ua, "STACK_ROWS", True)
    stacked = _run_c(**kw)
    monkeypatch.setattr(ua, "STACK_ROWS", False)
    per_row = _run_c(**kw)
    assert np.isfinite(stacked[0]).all()
    np.testing.assert_array_equal(stacked[0], per_row[0])


def test_union_attention_matches_per_row(monkeypatch):
    """`union_attn`: each request's rows attend one union of their selections (here 229
    of a
    possible 256 groups for request 0: four ring tiles instead of one per row). Every
    row attends
    the same tokens in the same order, so only the online softmax's tile partition
    differs: the
    outputs agree to BF16 rounding (on these inputs, exactly), alone and with
    `shard_index`. A
    corrupted row code (row 0 attending the whole union) is caught."""
    from vllm_torchtpu.megakernel.wholestep import union_attn as ua

    base = _run_c(long=True, rank_ids=True)
    scale = float(np.abs(base[1]).mean())

    def close(run: tuple) -> float:
        d = np.abs(run[0] - base[0])
        assert d.max() < 1e-2 * scale and (d == 0).mean() > 0.99, (
            d.max() / scale,
            (d == 0).mean(),
        )
        np.testing.assert_array_equal(
            run[7], base[7]
        )  # the selection itself is untouched
        return float(d.max())

    close(_run_c(long=True, rank_ids=True, union=True))
    close(_run_c(long=True, rank_ids=True, union=True, shard=True))
    orig = ua.compact_union

    def broken(code, KU, consts):  # noqa: ANN001
        ids, codes, n = orig(code, KU, consts)
        return ids, codes | 1, n

    monkeypatch.setattr(ua, "compact_union", broken)
    with pytest.raises(AssertionError):
        close(_run_c(long=True, rank_ids=True, union=True))


def test_physical_ids_match_the_copy_address_math():
    """`union_attn.physical_ids` (vector lookup) equals the per-copy scalar address
    `tab[v >> shift] * per_page + (v & (per_page - 1))` for every id of every table
    column,
    including id 0 (the zero-padded slots); a wrong shift is caught."""
    from vllm_torchtpu.megakernel.wholestep import union_attn as ua

    rng = np.random.default_rng(0)
    for per_page, pps in ((128, 256), (128, 512), (4, 9)):
        tab = rng.integers(0, 200_000, (1, pps)).astype(np.int32)
        ids = np.arange(per_page * pps, dtype=np.int32)
        ids = np.concatenate([ids, np.zeros((-len(ids)) % 128, np.int32)])
        want = tab[0, ids >> (per_page.bit_length() - 1)] * per_page + (
            ids & (per_page - 1)
        )
        got = np.concatenate(
            [
                np.asarray(
                    ua.physical_ids(
                        jnp.asarray(ids[None, i : i + 128]), jnp.asarray(tab), per_page
                    )
                )[0]
                for i in range(0, len(ids), 128)
            ]
        )
        np.testing.assert_array_equal(got, want)
        bad = np.asarray(
            ua.physical_ids(
                jnp.asarray(ids[None, :128] + 128 * per_page),
                jnp.asarray(tab),
                2 * per_page,
            )
        )[0]
        assert not np.array_equal(bad, want[:128])


def test_physical_ids_scan_only_the_visible_table_chunks():
    """`physical_ids` with `n_tab = table_chunks(n_vis, ...)` scans only the table chunks that
    hold the columns of groups `< n_vis` and equals the full scan; one chunk too few misses
    the ids of the last chunk (the bound is what makes it equal)."""
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    from vllm_torchtpu.megakernel.wholestep import union_attn as ua

    rng = np.random.default_rng(1)
    for per_page, pps, dcp in ((128, 512, 1), (128, 512, 2), (4, 256, 1)):
        tab = rng.integers(0, 200_000, (1, pps)).astype(np.int32)
        cs = per_page.bit_length() - 1 + dcp.bit_length() - 1
        for n_vis in (1, 5 << cs, (128 << cs) + 3, (pps << cs) - 1):
            ids = rng.integers(0, n_vis, (1, 128)).astype(np.int32)
            ids[0, :4] = (0, n_vis - 1, 0, n_vis - 1)
            want = np.asarray(ua.physical_ids(jnp.asarray(ids), jnp.asarray(tab), per_page, dcp))

            def run(n_tab, ids=ids, tab=tab, per_page=per_page, dcp=dcp):
                def kern(ids_ref, tab_ref, out_ref):
                    out_ref[...] = ua.physical_ids(
                        ids_ref[...], tab_ref, per_page, dcp, n_tab, table_bytes=3
                    )

                return np.asarray(pl.pallas_call(
                    kern, out_shape=jax.ShapeDtypeStruct((1, 128), jnp.int32),
                    in_specs=[pl.BlockSpec(memory_space=pltpu.VMEM)] * 2,
                    out_specs=pl.BlockSpec(memory_space=pltpu.VMEM), interpret=True,
                )(jnp.asarray(ids), jnp.asarray(tab)))

            n_tab = int(ua.table_chunks(jnp.int32(n_vis), per_page, dcp, pps))
            np.testing.assert_array_equal(run(n_tab), want, err_msg=f"{per_page} {dcp} {n_vis}")
            if n_tab > 1:
                assert not np.array_equal(run(n_tab - 1), want)


def test_union_physical_ids_bit_identical():
    """`union_phys`: the copies read the same addresses, so the step is bit-identical to
    the
    union kernel (alone and with `shard_index` + `loop_requests`)."""
    for kw in (dict(), dict(shard=True, loop=True)):
        base = _run_c(long=True, rank_ids=True, union=True, **kw)
        run = _run_c(long=True, rank_ids=True, union=True, phys=True, **kw)
        for i, name in ((0, "residual"), (3, "ck_new"), (4, "ring_new"), (7, "ids")):
            np.testing.assert_array_equal(run[i], base[i], err_msg=f"{name} {kw}")


@pytest.mark.parametrize("kw", [
    dict(),
    dict(xmerge=True),
    # Union tiles split over the ranks sharing one KV head (each still holds the union).
    dict(xmerge=True, union_split=2, shared_kv=True,
         geom=dataclasses.replace(G, NKV=1)),
    # The served draft form: paired scoring, early loads, idle request slots skipped.
    dict(ctx=[6000, 100], max_groups=2048, xreq=2, skip_idle=True, xmerge=True,
         key_slots=3, R=8, B=8, geom=dataclasses.replace(G, NH=8, KH=8, VH=24),
         early_loads=True, pair_score=True),
])
def test_sel_out_holds_each_rows_selection(kw):
    """`sel_out`: per QSA layer and request, the ascending union ids and row codes;
    row t's groups (code bit t) are exactly its pool-path ids, on every rank, and the
    residual is unchanged by the extra output."""
    kw = dict(long=True, rank_ids=True, union=True, shard=True, loop=True, **kw)
    base = _run_c(**kw)
    run = _run_c(sel_out=True, **kw)
    np.testing.assert_array_equal(run[0], base[0])
    ids, d = run[7][0], run[8]
    sel = d["_sel"]
    KU = sel.shape[-1] // 2
    for o in range(ids.shape[0]):
        for q in range(len(kw.get("ctx", CTX_C))):
            ga = int(d["ctxq"][q]) // 4
            for rk in range(sel.shape[0]):
                u_ids, codes = sel[rk, o, q, :KU], sel[rk, o, q, KU:]
                live = codes != 0
                assert np.all(np.diff(u_ids[live]) > 0), (rk, o, q)
                for t in range(4):
                    r = q * 4 + t
                    n = min(int(d["nvis"][r]), BUDGET)
                    want = {int(x) for x in ids[o, r, :n] if x < ga}
                    got = {int(x) for x in u_ids[(codes >> t) & 1 == 1]}
                    assert got == want, (rk, o, q, t, sorted(got ^ want)[:8])


def test_union_stats_count_the_rows_selections():
    """`union_stats`: per QSA layer and request, `[union size, sum of the rows'
    pool-path
    groups, max row, rows with groups]`, equal on every rank to the counts from the ids.
    """
    run = _run_c(long=True, rank_ids=True, union=True, shard=True, stats=True)
    ids, d = run[7][0], run[8]
    st = d["_stats"]
    for o in range(ids.shape[0]):
        for q in range(len(CTX_C)):
            ga = int(d["ctxq"][q]) // 4
            sets = []
            for t in range(4):
                r = q * 4 + t
                n = min(int(d["nvis"][r]), BUDGET)
                sets.append({int(x) for x in ids[o, r, :n] if x < ga})
            want = [
                len(set().union(*sets)),
                sum(map(len, sets)),
                max(map(len, sets)),
                sum(1 for x in sets if x),
            ]
            for r in range(st.shape[0]):
                assert st[r, o, q, :4].tolist() == want, (
                    r,
                    o,
                    q,
                    st[r, o, q, :4],
                    want,
                )


def test_request_loop_matches_unrolled():
    """`loop_requests`: the per-request work in a `fori_loop` (traced request index, the
    carrier prefetch chain on traced first/last flags) gives bit-identical outputs,
    alone and with
    the sharded indexer and union attention."""
    for kw in (dict(), dict(shard=True, union=True)):
        base = _run_c(long=True, rank_ids=True, **kw)
        loop = _run_c(long=True, rank_ids=True, loop=True, **kw)
        for i, name in ((0, "residual"), (3, "ck_new"), (4, "ring_new"), (7, "ids")):
            np.testing.assert_array_equal(loop[i], base[i], err_msg=f"{name} {kw}")


@pytest.mark.parametrize("kw", [dict(union=True, loop=True),
                                dict(shard=True, union=True, loop=True)])
def test_key_stream_ring_and_manager_pages_bit_identical(monkeypatch, kw):
    """VLLM_TPU_MEGAKERNEL wholekeyslots / wholekeymp: a 3- or 4-slot key ring and manager
    pages of 2 or 4 kernel pages per DMA give bit-identical residuals, completed keys, rings
    and selected ids. Request 0 streams 6 chunks (more than the slots), request 1 one chunk
    (fewer than the prefetch depth, after a cross-request prefetch); unsharded the two share
    one rank's stream (traced first/last flags), sharded each rank streams one. Positive
    control: scoring a stale ring (`SCORE_ARM = "compute"`, what a slot read before its copy
    lands sees) is caught."""
    from vllm_torchtpu.megakernel.wholestep import qsa_full_b

    run = functools.partial(_run_c, long=True, rank_ids=True, ctx=[6000, 100], max_groups=2048,
                            **kw)
    base = run()
    for mp, ks in ((0, 3), (4, 3), (2, 4)):
        got = run(key_mp=mp, key_slots=ks)
        for i, name in ((0, "residual"), (3, "ck_new"), (4, "ring_new"), (7, "ids")):
            np.testing.assert_array_equal(got[i], base[i], err_msg=f"{name} mp={mp} slots={ks}")
    monkeypatch.setattr(qsa_full_b, "SCORE_ARM", "compute")
    bad = run(key_slots=3)
    assert not np.array_equal(bad[7], base[7]), "stale-ring scores must change the selection"


@pytest.mark.parametrize("key_slots,async_dma,xreq", [(3, True, 2), (4, False, 2), (3, True, 3)])
def test_early_loads_bit_identical(key_slots, async_dma, xreq):
    """VLLM_TPU_MK_QSA_EARLY_LOADS: table rows copied before the HC mix, request 0's loop
    loads, the union's table rows and the owned request's first key chunks issued before the
    projection, and (async DMAs) the completed-group stores waited after the request loop,
    with and without the union stream across requests, give
    bit-identical residuals, completed keys, rings and selected ids. Request
    0 streams 6 chunks (more than the slots), request 1 one chunk (fewer than the early
    chunks)."""
    run = functools.partial(
        _run_c, long=True, rank_ids=True, ctx=[6000, 100], max_groups=2048, shard=True,
        union=True, loop=True, xreq=xreq, skip_idle=True, xmerge=True, key_slots=key_slots,
        phys=True, async_dma=async_dma,
    )
    late = run()
    early = run(early_loads=True)
    for i, name in ((0, "residual"), (3, "ck_new"), (4, "ring_new"), (7, "ids")):
        np.testing.assert_array_equal(early[i], late[i], err_msg=name)


def test_pair_score_bit_identical(monkeypatch):
    """VLLM_TPU_MK_QSA_PAIR_SCORE (request slots <= R / 2: 8 ranks, 4 slots): a core pair
    scores each request, half its key chunks each, the odd core sending its columns to the
    even one, which selects; the pair's results go out once. Bit-identical residuals,
    completed keys, rings and every rank's selected ids. Request 0 streams 6 chunks (3 per
    core), request 1 one chunk (the odd core scores none), requests 2-3 idle. Keys grow with
    the group id so the top-K reaches the odd core's half; positive control: an odd core that
    scores one chunk too early (its last column never sent) changes the selection."""
    from vllm_torchtpu.megakernel.wholestep import qsa_full_c

    def rising(ck):
        return ck * (1.0 + np.arange(ck.shape[1], dtype=np.float32) / 256.0)[None, :, None]

    geom = dataclasses.replace(G, NH=8, KH=8, VH=24)
    run = functools.partial(
        _run_c, long=True, rank_ids=True, ctx=[6000, 100], max_groups=2048, shard=True,
        union=True, loop=True, xreq=2, skip_idle=True, xmerge=True, key_slots=3, R=8, B=8,
        geom=geom, ck_fn=rising, early_loads=True,
    )
    one = run()
    pair = run(pair_score=True)
    for i, name in ((0, "residual"), (3, "ck_new"), (4, "ring_new"), (7, "ids")):
        np.testing.assert_array_equal(pair[i], one[i], err_msg=name)
    half = qsa_full_c.QSAFullStepBlock._half

    def early(self, ctx, q):  # noqa: ANN001
        c_lo, n, n_odd = half(self, ctx, q)
        return c_lo - (n > 0).astype(c_lo.dtype) * jax.lax.rem(ctx.me, 2), n, n_odd

    monkeypatch.setattr(qsa_full_c.QSAFullStepBlock, "_half", early)
    bad = run(pair_score=True)
    assert not np.array_equal(bad[7], one[7]), "a missing score column must change the ids"


def test_step_tokens_match_stock_semantics():
    """Stage C: the completed group's key and the new ring rows equal the stock write
    for
    every request and QSA layer (bf16-close: their inputs carry the residual's drift);
    the
    residual, with every row's own tokens attended from VMEM, is inside the depth-scaled
    budget
    on select-all rows (request 1). Top-K rows (request 0, 750 groups -> 64) are not
    held to
    the per-row budget: a 1-ulp drift of the index query flips boundary groups there
    (the
    selection itself is exact on the kernel's own queries, the strict test above); only
    their
    mean error is bounded, at 3x the depth-scaled mean budget."""
    res, ref, x, ck, ring, steps, _, _, d = _run_c()
    assert float(np.std(ref - x)) > 0.05
    for o, s in enumerate(steps):
        # Cache-writer inputs: raw index key (replicated) and each rank's un-normed key.
        for r in range(d["_kr_new"].shape[0]):
            np.testing.assert_allclose(
                d["_ir_new"][r, o],
                np.asarray(s["raw"], np.float32),
                atol=0.1,
                rtol=0.05,
            )
            np.testing.assert_allclose(
                d["_kr_new"][r, o],
                np.asarray(s["kr"][r], np.float32),
                atol=0.1,
                rtol=0.05,
            )
        for q in range(len(CTX_C)):
            np.testing.assert_allclose(
                ck[o, q], np.asarray(s["ck"][q], np.float32)[0], atol=0.1, rtol=0.05
            )
            np.testing.assert_allclose(
                ring[o, q], np.asarray(s["ring"][q], np.float32), atol=0.1, rtol=0.05
            )
    T = 4
    _assert_within_budget(res[:, T : 2 * T], ref[T : 2 * T])
    scale, k = float(np.abs(ref).mean()), np.sqrt(2 * L / 8)
    for r in range(res.shape[0]):
        dd = np.abs(res[r, :T] - ref[:T])
        assert dd.mean() < 3e-2 * k * scale, (
            r,
            dd.mean() / scale,
            dd.max(axis=1) / scale,
        )


def test_step_with_served_key_layout_matches_contiguous():
    """Stage C reading the served compressed-key layout (32-group kernel pages, two BF16
    keys per
    carrier row, 256 lanes, shuffled pages, streamed 32 pages per chunk; the BF16 view
    here, the
    FP8 carrier on TPU) gives the same residual as the contiguous-key kernel, bit for
    bit."""
    from vllm_torchtpu.megakernel.wholestep.qsa_full_c import CK_NEW

    T, R = 4, 2
    ex = ExecSpec(R=R, B=2 * T, T=T, ctx=128, interpret=True, tiles=_TILES)
    d = wi.random_wholestep_inputs(
        17, G, ex, L, budget=BUDGET, n_pages=PAGES, identical_experts=True
    )
    maxg = (
        2 * MAX_GROUPS
    )  # two 32-page chunks per request: exercises the double-buffered ring
    d = wi.add_indexer_inputs(17, G, ex, d, L, max_groups=maxg, ctx=CTX_C)
    d = wi.add_step_inputs(17, G, ex, d, L, ctx=CTX_C)
    mesh = Mesh(np.array(jax.devices()[:R]), ("tp",))
    pps = d["mtab"].shape[1]
    outs = []
    # contiguous keys; served layout per kernel page; per manager page (4 kernel pages
    # here,
    # 13 served) reading only the 128 real lanes.
    arms = (("", 0, 0), ("bf16", 0, 0), ("bf16", 4, 128))
    for carrier, mp, lanes in arms:
        dd = wi.add_carrier(17, d, mp=mp) if carrier else d
        idx = dict(
            max_groups=maxg,
            pages_per_seq=pps,
            carrier=carrier,
            chunk_pages=32,
            manager_pages=mp,
            ck_lanes=lanes,
        )
        spec = wholestep_spec(
            G, R, L=L, qsa=dict(budget=BUDGET), step=True, indexed=idx
        )
        w_mk, states = wi.pack_wholestep(spec, G, ex, dd, L)
        pos_mk, hid_mk, w_mk, st_mk = shard_step_inputs(
            mesh, ex, dd["inp"].pos, dd["inp"].x, w_mk, states
        )
        step, _ = kernel.make_step(mesh, spec, ex)
        _, o = step(pos_mk, hid_mk, w_mk, st_mk, *wi.extras_c(dd, mesh, R))
        outs.append(
            (np.asarray(o[RESIDUAL_OUT], np.float32), np.asarray(o[CK_NEW], np.float32))
        )
    for o in outs[1:]:
        np.testing.assert_array_equal(outs[0][0], o[0])
        np.testing.assert_array_equal(outs[0][1], o[1])


def test_qsa_first_layout_matches_reference():
    """Model layers 3..10 (cycle QSA, GDN, GDN, GDN): the layout that lets the head
    (layers 0-2,
    PLE before layer 1) stay a separate call while every QSA layer is in the whole-step
    kernel."""
    R, T = 2, 4
    ex = ExecSpec(R=R, B=2 * T, T=T, ctx=128, interpret=True, tiles=_TILES)
    d = wi.random_wholestep_inputs(
        11,
        G,
        ex,
        L,
        budget=BUDGET,
        n_pages=PAGES,
        kv_len=KV_LEN,
        identical_experts=True,
    )
    d["first"] = "qsa"
    ref, _ = wi.wholestep_reference(G, ex, d, L)
    d.pop("_step_out", None)
    spec = wholestep_spec(G, R, L=L, qsa=dict(budget=BUDGET), first="qsa")
    w_mk, states = wi.pack_wholestep(spec, G, ex, d, L)
    mesh = Mesh(np.array(jax.devices()[:R]), ("tp",))
    pos_mk, hid_mk, w_mk, st_mk = shard_step_inputs(
        mesh, ex, d["inp"].pos, d["inp"].x, w_mk, states
    )
    step, _ = kernel.make_step(mesh, spec, ex)
    _, outs = step(pos_mk, hid_mk, w_mk, st_mk, *wi.extras(d, mesh, R))
    res = np.asarray(outs[RESIDUAL_OUT].reshape(R, ex.M, -1)[:, : ex.B], np.float32)
    assert (
        float(np.std(np.asarray(ref) - np.asarray(d["inp"].x[: ex.B], np.float32)))
        > 0.05
    )
    _assert_within_budget(res, np.asarray(ref, np.float32))


@pytest.mark.parametrize("fp8", [False, True])
@pytest.mark.parametrize("V", [384, 8256])
def test_tail_greedy_tokens_match_reference(V, fp8):
    """Final HC mixer + lm_head + per-rank top token + argmax over ranks = the stock
    greedy
    verify (argmax of the full logits, ties to the lower index). `V = 8256`: two lm_head
    column blocks (`tail.vocab_chunks`), the second one padded past the vocab shard.
    `fp8`: the head streams as FP8 with per-column scales; the reference multiplies by
    the same dequantized weights."""
    from vllm_torchtpu.megakernel.models.qwen38_inputs import (
        _hc_params,
        hc_weight_arrays,
    )
    from vllm_torchtpu.megakernel.wholestep.tail import (
        LM_SCALE,
        TOP,
        greedy_tokens,
        tail_reference,
        tail_spec,
    )

    R, T = 2, 4
    ex = ExecSpec(R=R, B=2 * T, T=T, ctx=128, interpret=True, tiles=_TILES)
    k = jax.random.split(jax.random.PRNGKey(5), 3)
    hc = _hc_params(k[0], G, 1)
    # Wider vocab, closer top-2 logits: spread them so the pick is decided.
    lm = (jax.random.normal(k[1], (R, G.H, V), F32) * (0.05 if V < 1024 else 0.5)).astype(BF16)
    x = jax.random.normal(k[2], (ex.B, G.NHC * G.H), F32).astype(BF16)
    if fp8:  # per-column FP8, as `qwen38_wholestep_weights._fp8_columns`
        amax = jnp.abs(lm.astype(F32)).max(axis=-2, keepdims=True)
        scale = jnp.where(amax > 0, amax / 448.0, 1.0)
        lm = (lm.astype(F32) / scale).astype(FP8)
        ref_lm = lm.astype(F32) * scale
    else:
        ref_lm = lm
    want, logits = tail_reference(
        x, {n: v[0] for n, v in hc.items()}, ref_lm, nhc=G.NHC, eps=G.eps
    )
    spec = tail_spec(G, R, vocab_shard=V, fp8=fp8)
    from vllm_torchtpu.megakernel.models.qwen38_pack import pack_weights

    from vllm_torchtpu.megakernel.wholestep.tail import vocab_chunk_width, vocab_chunks

    w = {**hc_weight_arrays("tail", hc, G, R, mix=True)}
    for name, c0, width in vocab_chunks(V, vocab_chunk_width(ex)):
        blk = lm[:, :, c0 : c0 + width]
        w[name] = jnp.pad(blk, ((0, 0), (0, 0), (0, width - blk.shape[-1])))[:, None]
    sm = {"tail_hcn": jnp.broadcast_to(hc["norm"][None], (R, 1, hc["norm"].shape[-1]))}
    if fp8:
        cols = sum(width for _, _, width in vocab_chunks(V, vocab_chunk_width(ex)))
        s_pad = jnp.pad(scale[:, 0], ((0, 0), (0, cols - V)), constant_values=1.0)
        sm[LM_SCALE] = s_pad[:, None]
    w_mk = pack_weights(spec, ex, w, sm)
    mesh = Mesh(np.array(jax.devices()[:R]), ("tp",))
    pos = jnp.zeros((ex.M,), jnp.int32)
    pos_mk, hid_mk, w_mk, st_mk = shard_step_inputs(mesh, ex, pos, x, w_mk, {})
    step, _ = kernel.make_step(mesh, spec, ex)
    _, outs = step(pos_mk, hid_mk, w_mk, st_mk)
    got = np.asarray(greedy_tokens(outs[TOP], R, ex.M))[: ex.B]
    # The kernel picks on BF16-rounded logits: exact unless the reference's own top-2
    # gap is within one BF16 ulp of its maximum; within that ulp everywhere.
    ref = np.asarray(logits)
    top2 = np.sort(ref, axis=-1)[:, -2:]
    ulp = 2.0 ** (np.floor(np.log2(np.abs(top2[:, 1]))) - 7)
    clear = (top2[:, 1] - top2[:, 0]) > ulp
    assert clear.sum() >= ex.B // 2
    np.testing.assert_array_equal(got[clear], np.asarray(want)[clear])
    assert (ref[np.arange(ex.B), got] >= top2[:, 1] - ulp).all()


@pytest.mark.parametrize("fp8", [False, True])
def test_tail_draft_vocab_picks_the_subset_argmax(fp8):
    """`GreedyHead(ids=True)` (VLLM_TPU_DRAFT_VOCAB): each rank's head holds the
    columns of its slice of a draft vocabulary and `tail_lm_id` their token ids; the
    token is the argmax of the full logits restricted to those ids, as a target id.
    Two column blocks per rank (the second partial), ids spread over every vocab
    shard so a rank's columns come from other ranks' shards."""
    from vllm_torchtpu.megakernel.models.qwen38_inputs import (
        _hc_params,
        hc_weight_arrays,
    )
    from vllm_torchtpu.megakernel.models.qwen38_pack import pack_weights
    from vllm_torchtpu.megakernel.wholestep.tail import (
        LM_ID,
        LM_SCALE,
        TOP,
        greedy_tokens,
        tail_reference,
        tail_spec,
        vocab_chunk_width,
        vocab_chunks,
    )

    R, T, V, n = 2, 4, 4608, 4224  # n: draft columns per rank
    ex = ExecSpec(R=R, B=2 * T, T=T, ctx=128, interpret=True, tiles=_TILES)
    k = jax.random.split(jax.random.PRNGKey(7), 4)
    hc = _hc_params(k[0], G, 1)
    lm = (jax.random.normal(k[1], (R, G.H, V), F32) * 0.5).astype(BF16)
    x = jax.random.normal(k[2], (ex.B, G.NHC * G.H), F32).astype(BF16)
    if fp8:
        amax = jnp.abs(lm.astype(F32)).max(axis=-2, keepdims=True)
        scale = jnp.where(amax > 0, amax / 448.0, 1.0)
        lm = (lm.astype(F32) / scale).astype(FP8)
        ref_lm = lm.astype(F32) * scale
    else:
        ref_lm = lm
    _, logits = tail_reference(
        x, {n_: v[0] for n_, v in hc.items()}, ref_lm, nhc=G.NHC, eps=G.eps
    )
    ids = np.sort(np.asarray(jax.random.choice(k[3], R * V, (R * n,), replace=False)))
    full = jnp.concatenate([lm[r] for r in range(R)], axis=-1)  # [H, R * V]
    cols = full[:, ids].reshape(G.H, R, n).transpose(1, 0, 2)  # rank r: its n ids
    spec = tail_spec(G, R, vocab_shard=n, fp8=fp8, ids=True)
    w = {**hc_weight_arrays("tail", hc, G, R, mix=True)}
    chunks = vocab_chunks(n, vocab_chunk_width(ex))
    assert len(chunks) >= 2 and chunks[-1][2] < chunks[0][2]
    for name, c0, width in chunks:
        w[name] = cols[:, :, c0 : c0 + width][:, None]
    sm = {"tail_hcn": jnp.broadcast_to(hc["norm"][None], (R, 1, hc["norm"].shape[-1]))}
    if fp8:
        all_scales = jnp.concatenate([scale[r, 0] for r in range(R)])
        sm[LM_SCALE] = all_scales[ids].reshape(R, 1, n)
    sm[LM_ID] = jnp.asarray(ids, F32).reshape(R, 1, n)
    w_mk = pack_weights(spec, ex, w, sm)
    mesh = Mesh(np.array(jax.devices()[:R]), ("tp",))
    pos = jnp.zeros((ex.M,), jnp.int32)
    pos_mk, hid_mk, w_mk, st_mk = shard_step_inputs(mesh, ex, pos, x, w_mk, {})
    step, _ = kernel.make_step(mesh, spec, ex)
    _, outs = step(pos_mk, hid_mk, w_mk, st_mk)
    got = np.asarray(greedy_tokens(outs[TOP], R, ex.M))[: ex.B]
    sub = np.asarray(logits)[:, ids]
    want = ids[np.argmax(sub, axis=-1)]
    top2 = np.sort(sub, axis=-1)[:, -2:]
    ulp = 2.0 ** (np.floor(np.log2(np.abs(top2[:, 1]))) - 7)
    clear = (top2[:, 1] - top2[:, 0]) > ulp
    assert clear.sum() >= ex.B // 2
    assert np.isin(got, ids).all()
    np.testing.assert_array_equal(got[clear], want[clear])
    assert (np.asarray(logits)[np.arange(ex.B), got] >= top2[:, 1] - ulp).all()


def test_last_layer_with_tail_in_one_call():
    """Model layer 47 (QSA + MoE) and the decode tail (final HC mixer, lm_head, per-rank
    top
    token) in one kernel call: tokens equal the stock greedy pick on the reference
    residual."""
    from vllm_torchtpu.megakernel.wholestep.tail import (
        TOP,
        greedy_tokens,
        tail_reference,
    )

    R, T, V = 2, 4, 384
    ex = ExecSpec(R=R, B=2 * T, T=T, ctx=128, interpret=True, tiles=_TILES)
    d = wi.random_wholestep_inputs(
        19,
        G,
        ex,
        1,
        budget=BUDGET,
        n_pages=PAGES,
        kv_len=KV_LEN,
        identical_experts=True,
        first="qsa",
        vocab_shard=V,
    )
    d["lm_head"] = (d["lm_head"].astype(F32) * 10).astype(
        BF16
    )  # spread the top-2 logit gaps
    ref, _ = wi.wholestep_reference(G, ex, d, 1)
    d.pop("_step_out", None)
    want, logits = tail_reference(
        ref,
        {n: v[0] for n, v in d["hc"]["tail"].items()},
        d["lm_head"],
        nhc=G.NHC,
        eps=G.eps,
    )
    spec = wholestep_spec(
        G, R, L=1, qsa=dict(budget=BUDGET), first="qsa", tail=dict(vocab_shard=V)
    )
    w_mk, states = wi.pack_wholestep(spec, G, ex, d, 1)
    mesh = Mesh(np.array(jax.devices()[:R]), ("tp",))
    pos_mk, hid_mk, w_mk, st_mk = shard_step_inputs(
        mesh, ex, d["inp"].pos, d["inp"].x, w_mk, states
    )
    step, _ = kernel.make_step(mesh, spec, ex)
    _, outs = step(pos_mk, hid_mk, w_mk, st_mk, *wi.extras(d, mesh, R))
    got = np.asarray(greedy_tokens(outs[TOP], R, ex.M))[: ex.B]
    top2 = np.sort(np.asarray(logits), axis=-1)[:, -2:]
    clear = (top2[:, 1] - top2[:, 0]) > 5e-2  # the residual carries one layer of drift
    assert clear.sum() >= ex.B - 2, top2
    np.testing.assert_array_equal(got[clear], np.asarray(want)[clear])


@pytest.mark.parametrize("T", [1, 4])
def test_draft_step_kernel_row_io_bit_identical(T):
    """The MK draft step's `Tiles.row_io` (hidden in, residual and step K-V out at
    the B live rows): residual, step K-V rows and per-rank top tokens bitwise as at
    M rows."""
    from vllm_torchtpu.megakernel.wholestep.qsa_full_c import KR_NEW
    from vllm_torchtpu.megakernel.wholestep.tail import TOP

    R, V, Lt = 2, 384, 1

    def run(row_io):
        tiles = dataclasses.replace(_TILES, row_io=row_io)
        ex = ExecSpec(R=R, B=2 * T, T=T, ctx=128, interpret=True, tiles=tiles)
        d = wi.random_wholestep_inputs(
            31, G, ex, Lt, budget=BUDGET, n_pages=PAGES, identical_experts=True,
            first="qsa", vocab_shard=V,
        )
        d = wi.add_indexer_inputs(31, G, ex, d, Lt, max_groups=MAX_GROUPS, ctx=CTX_C)
        d = wi.add_step_inputs(31, G, ex, d, Lt, ctx=CTX_C)
        d = wi.add_per_layer(31, G, ex, d, Lt)
        d = wi.add_carrier(31, d)
        d.pop("_step_out", None)
        idx = dict(
            max_groups=MAX_GROUPS, pages_per_seq=d["mtab"].shape[-1], carrier="bf16",
            chunk_pages=32, n_layers=1,
        )
        spec = wholestep_spec(
            G, R, L=Lt, qsa=dict(budget=BUDGET), step=True, indexed=idx, first="qsa",
            tail=dict(vocab_shard=V),
        )
        w_mk, states = wi.pack_wholestep(spec, G, ex, d, Lt)
        mesh = Mesh(np.array(jax.devices()[:R]), ("tp",))
        pos_mk, hid_mk, w_mk, st_mk = shard_step_inputs(
            mesh, ex, d["inp"].pos, d["inp"].x, w_mk, states
        )
        io = ex.IO_ROWS
        if io < ex.M:
            hid_mk = jax.device_put(
                hid_mk.reshape(R, ex.M, -1)[:, :io].reshape(R * io, -1), hid_mk.sharding
            )
        step, _ = kernel.make_step(mesh, spec, ex)
        _, outs = step(pos_mk, hid_mk, w_mk, st_mk, *wi.extras_c(d, mesh, R))
        B = ex.B
        return [
            np.asarray(outs[RESIDUAL_OUT], np.float32).reshape(R, io, -1)[:, :B],
            np.asarray(outs[KV_NEW], np.float32).reshape(R, io, -1)[:, :B],
            np.asarray(outs[KR_NEW], np.float32).reshape(R, io, -1)[:, :B],
            np.asarray(outs[TOP]).reshape(R, ex.M, -1)[:, :B, :2],
        ]

    for a, b, name in zip(run(False), run(True), ("residual", "kv", "kr", "top")):
        np.testing.assert_array_equal(a, b, err_msg=name)


@pytest.mark.parametrize("T", [1, 4])
def test_draft_step_kernel_attention_moe_and_greedy_tail(T):
    """MTP draft step as one kernel call (VLLM_TPU_MK_DRAFT): one QSA layer at the served
    stage-C packing (in-kernel indexer, selection, step K/V) + MoE + final HC mixer +
    lm_head + per-rank top token. `T = 1` is a draft loop step (one row per request),
    `T = 4` draft step 0 over the verify rows. Tokens equal the stock greedy pick."""
    from vllm_torchtpu.megakernel.wholestep.tail import (
        TOP,
        greedy_tokens,
        tail_reference,
    )

    R, V, Lt = 2, 384, 1
    ex = ExecSpec(R=R, B=2 * T, T=T, ctx=128, interpret=True, tiles=_TILES)
    d = wi.random_wholestep_inputs(
        31, G, ex, Lt, budget=BUDGET, n_pages=PAGES, identical_experts=True,
        first="qsa", vocab_shard=V,
    )
    d = wi.add_indexer_inputs(31, G, ex, d, Lt, max_groups=MAX_GROUPS, ctx=CTX_C)
    d = wi.add_step_inputs(31, G, ex, d, Lt, ctx=CTX_C)
    d = wi.add_per_layer(31, G, ex, d, Lt)
    d = wi.add_carrier(31, d)
    d["lm_head"] = (d["lm_head"].astype(F32) * 10).astype(BF16)
    ref, _ = wi.wholestep_reference(G, ex, d, Lt)
    d.pop("_step_out")
    want, logits = tail_reference(
        ref, {n: v[0] for n, v in d["hc"]["tail"].items()}, d["lm_head"],
        nhc=G.NHC, eps=G.eps,
    )
    idx = dict(
        max_groups=MAX_GROUPS, pages_per_seq=d["mtab"].shape[-1], carrier="bf16",
        chunk_pages=32, n_layers=1,
    )
    spec = wholestep_spec(
        G, R, L=Lt, qsa=dict(budget=BUDGET), step=True, indexed=idx, first="qsa",
        tail=dict(vocab_shard=V),
    )
    w_mk, states = wi.pack_wholestep(spec, G, ex, d, Lt)
    mesh = Mesh(np.array(jax.devices()[:R]), ("tp",))
    pos_mk, hid_mk, w_mk, st_mk = shard_step_inputs(
        mesh, ex, d["inp"].pos, d["inp"].x, w_mk, states
    )
    step, _ = kernel.make_step(mesh, spec, ex)
    _, outs = step(pos_mk, hid_mk, w_mk, st_mk, *wi.extras_c(d, mesh, R))
    got = np.asarray(greedy_tokens(outs[TOP], R, ex.M))[: ex.B]
    top2 = np.sort(np.asarray(logits), axis=-1)[:, -2:]
    clear = (top2[:, 1] - top2[:, 0]) > 5e-2
    assert clear.sum() >= ex.B - 2, top2
    np.testing.assert_array_equal(got[clear], np.asarray(want)[clear])


@pytest.mark.parametrize("T", [1, 4])
def test_draft_step_skip_idle_requests_bit_identical(T):
    """`skip_idle` (the MK draft's request loops stop after the last live request) at the
    served request loop / sharded selection / union attention: live rows' residual and
    greedy tokens are byte-identical to the full loop over every request slot (a T = 1
    tile holds 16 request slots, 2 live here)."""
    from vllm_torchtpu.megakernel.wholestep.tail import TOP, greedy_tokens

    R, V, Lt = 2, 384, 1
    ex = ExecSpec(R=R, B=2 * T, T=T, ctx=128, interpret=True, tiles=_TILES)
    d = wi.random_wholestep_inputs(
        37, G, ex, Lt, budget=BUDGET, n_pages=PAGES, identical_experts=True,
        first="qsa", vocab_shard=V,
    )
    # Live requests first (contexts > 0), the rest of the tile's request slots idle.
    nreq, live = ex.M // T, ex.B // T
    ctx = [CTX_C[q % len(CTX_C)] or 37 for q in range(live)] + [0] * (nreq - live)
    d = wi.add_indexer_inputs(37, G, ex, d, Lt, max_groups=MAX_GROUPS, ctx=ctx)
    d = wi.add_step_inputs(37, G, ex, d, Lt, ctx=ctx)
    d = wi.add_per_layer(37, G, ex, d, Lt)
    d = wi.add_carrier(37, d)
    d["hbm_tables"] = True
    wi.wholestep_reference(G, ex, d, Lt)
    d.pop("_step_out")
    mesh = Mesh(np.array(jax.devices()[:R]), ("tp",))
    got = []
    for skip in (False, True):
        idx = dict(
            max_groups=MAX_GROUPS, pages_per_seq=d["mtab"].shape[-1], carrier="bf16",
            chunk_pages=8, n_layers=1, hbm_tables=True, per_request_scores=True,
            bounded_chunks=True, shard_index=True, union_attn=True, loop_requests=True,
            skip_idle=skip,
        )
        spec = wholestep_spec(
            G, R, L=Lt, qsa=dict(budget=BUDGET), step=True, indexed=idx, first="qsa",
            tail=dict(vocab_shard=V),
        )
        w_mk, states = wi.pack_wholestep(spec, G, ex, d, Lt)
        pos_mk, hid_mk, w_mk, st_mk = shard_step_inputs(
            mesh, ex, d["inp"].pos, d["inp"].x, w_mk, states
        )
        step, _ = kernel.make_step(mesh, spec, ex)
        _, outs = step(pos_mk, hid_mk, w_mk, st_mk, *wi.extras_c(d, mesh, R))
        res = np.asarray(outs[RESIDUAL_OUT].reshape(R, ex.M, -1)[:, : ex.B], np.float32)
        tok = np.asarray(greedy_tokens(outs[TOP], R, ex.M))[: ex.B]
        got.append((res, tok))
    np.testing.assert_array_equal(got[0][0], got[1][0])
    np.testing.assert_array_equal(got[0][1], got[1][1])


@pytest.mark.parametrize("dense_fp8", [False, True])
def test_step_with_per_layer_metadata_matches_reference(dense_fp8):
    """Served packing: every QSA layer has its own compressed keys, main page table, raw
    ring and
    head-pair offset (pages disjoint in one pool); the kernel indexes them by layer
    ordinal. `dense_fp8`: FP8 projections (incl. the indexer's) against a reference
    of the FP8-rounded weights."""
    R, T = 2, 4
    ex = ExecSpec(R=R, B=2 * T, T=T, ctx=128, interpret=True, tiles=_TILES)
    d = wi.random_wholestep_inputs(
        23, G, ex, L, budget=BUDGET, n_pages=PAGES, identical_experts=True
    )
    d = wi.add_indexer_inputs(23, G, ex, d, L, max_groups=MAX_GROUPS, ctx=CTX_C)
    d = wi.add_step_inputs(23, G, ex, d, L, ctx=CTX_C)
    d = wi.add_per_layer(23, G, ex, d, L)
    d = wi.add_carrier(23, d)
    if dense_fp8:
        d = wi.dense_fp8_rounded(d)
    ref, _ = wi.wholestep_reference(G, ex, d, L)
    d.pop("_step_out")
    pps = d["mtab"].shape[-1]
    idx = dict(
        max_groups=MAX_GROUPS,
        pages_per_seq=pps,
        carrier="bf16",
        chunk_pages=32,
        n_layers=L // G.att_every,
    )
    spec = wholestep_spec(
        G, R, L=L, qsa=dict(budget=BUDGET), step=True, indexed=idx, dense_fp8=dense_fp8
    )
    w_mk, states = wi.pack_wholestep(spec, G, ex, d, L, dense_fp8=dense_fp8)
    mesh = Mesh(np.array(jax.devices()[:R]), ("tp",))
    pos_mk, hid_mk, w_mk, st_mk = shard_step_inputs(
        mesh, ex, d["inp"].pos, d["inp"].x, w_mk, states
    )
    step, _ = kernel.make_step(mesh, spec, ex)
    _, outs = step(pos_mk, hid_mk, w_mk, st_mk, *wi.extras_c(d, mesh, R))
    res = np.asarray(outs[RESIDUAL_OUT].reshape(R, ex.M, -1)[:, : ex.B], np.float32)
    refn = np.asarray(ref, np.float32)
    assert float(np.std(refn - np.asarray(d["inp"].x[: ex.B], np.float32))) > 0.05
    _assert_within_budget(res[:, T : 2 * T], refn[T : 2 * T])  # select-all rows: strict
    scale, k = float(np.abs(refn).mean()), np.sqrt(2 * L / 8)
    for r in range(R):
        dd = np.abs(res[r, :T] - refn[:T])
        assert dd.mean() < 3e-2 * k * scale, (r, dd.mean() / scale)


@pytest.mark.parametrize("S", [8, 256, 512])
def test_compaction_exclusive_prefix_matches_reference(S):
    """`indexer.exclusive_prefix` (128-lane chunks + running total for S % 128 == 0,
    else one
    `[S, S]` matmul): `compact_row` returns the stock top-K ids ascending and
    `compact_union` the
    ascending union with its codes, at the 131K / 262K score widths (S = 256 / 512); a
    prefix
    shifted by one chunk is caught."""
    from vllm_torchtpu.megakernel.wholestep import indexer as ix
    from vllm_torchtpu.megakernel.wholestep import union_attn as ua

    G, K = S * 128, 64
    rng = np.random.default_rng(S)
    sc = rng.standard_normal(G).astype(np.float32)
    sc[rng.integers(0, G, 40)] = sc[5]  # ties across chunks
    nv = G - 37
    bits = np.where(np.arange(G) < nv, np.asarray(sc).view(np.int32), -1).reshape(
        1, S, 128
    )
    ids = np.arange(G, dtype=np.int32).reshape(1, S, 128)
    thr, tmax = ix.thresholds(
        jnp.asarray(bits), jnp.asarray(ids), jnp.full((1, 1, 1), nv), K, G
    )
    consts = ix.compact_consts(S, K)
    got = np.asarray(
        ix.compact_row(
            jnp.asarray(bits[0]), thr[0], tmax[0], jnp.full((1, 1), nv), K, consts
        )
    )[0]
    assert got.tolist() == sorted(ix.topk_reference(sc, nv, K))
    code = np.zeros((S, 128), np.int32)
    pick = rng.choice(G, 300, replace=False)
    code.reshape(-1)[pick] = rng.integers(1, 16, 300)
    KU = 512
    u_ids, u_codes, n = ua.compact_union(jnp.asarray(code), KU, ua.union_consts(S, KU))
    want = np.sort(pick)
    assert int(np.asarray(n)[0, 0]) == 300
    np.testing.assert_array_equal(np.asarray(u_ids)[0, :300], want)
    np.testing.assert_array_equal(np.asarray(u_codes)[0, :300], code.reshape(-1)[want])
    c = jnp.asarray(rng.integers(0, 129, (1, S)).astype(np.float32))
    want_p = np.concatenate([[0], np.cumsum(np.asarray(c)[0])[:-1]])
    np.testing.assert_array_equal(
        np.asarray(ix.exclusive_prefix(c, consts[1]))[0], want_p
    )
    if S % 128 == 0 and S > 128:  # positive control: drop the running total
        bad = jnp.concatenate(
            [
                jnp.dot(
                    c[:, i : i + 128].astype(jnp.bfloat16),
                    consts[1],
                    preferred_element_type=jnp.float32,
                )
                for i in range(0, S, 128)
            ],
            axis=1,
        )
        assert not np.array_equal(np.asarray(bad)[0], want_p)


@pytest.mark.parametrize("T", [4, 1])
def test_last_layer_step_with_per_layer_metadata_matches_reference(T):
    """Model layer 47 alone (`L = 1`, `first="qsa"`) at the served stage-C packing: the
    whole-step tail call that folds the last QSA layer (VLLM_TPU_MK_WHOLE_L47). `T = 1`:
    one query row per request, the MTP draft loop's shape (a draft-step kernel)."""
    R, Lt = 2, 1
    ex = ExecSpec(R=R, B=2 * T, T=T, ctx=128, interpret=True, tiles=_TILES)
    d = wi.random_wholestep_inputs(
        29, G, ex, Lt, budget=BUDGET, n_pages=PAGES, identical_experts=True, first="qsa"
    )
    d = wi.add_indexer_inputs(29, G, ex, d, Lt, max_groups=MAX_GROUPS, ctx=CTX_C)
    d = wi.add_step_inputs(29, G, ex, d, Lt, ctx=CTX_C)
    d = wi.add_per_layer(29, G, ex, d, Lt)
    d = wi.add_carrier(29, d)
    ref, _ = wi.wholestep_reference(G, ex, d, Lt)
    d.pop("_step_out")
    idx = dict(
        max_groups=MAX_GROUPS,
        pages_per_seq=d["mtab"].shape[-1],
        carrier="bf16",
        chunk_pages=32,
        n_layers=1,
    )
    spec = wholestep_spec(
        G, R, L=Lt, qsa=dict(budget=BUDGET), step=True, indexed=idx, first="qsa"
    )
    w_mk, states = wi.pack_wholestep(spec, G, ex, d, Lt)
    mesh = Mesh(np.array(jax.devices()[:R]), ("tp",))
    pos_mk, hid_mk, w_mk, st_mk = shard_step_inputs(
        mesh, ex, d["inp"].pos, d["inp"].x, w_mk, states
    )
    step, _ = kernel.make_step(mesh, spec, ex)
    _, outs = step(pos_mk, hid_mk, w_mk, st_mk, *wi.extras_c(d, mesh, R))
    res = np.asarray(outs[RESIDUAL_OUT].reshape(R, ex.M, -1)[:, : ex.B], np.float32)
    refn = np.asarray(ref, np.float32)
    assert float(np.std(refn - np.asarray(d["inp"].x[: ex.B], np.float32))) > 0.01
    _assert_within_budget(res[:, T : 2 * T], refn[T : 2 * T], layers=Lt)
    scale, k = float(np.abs(refn).mean()), np.sqrt(2 * Lt / 8)
    for r in range(R):
        dd = np.abs(res[r, :T] - refn[:T])
        assert dd.mean() < 3e-2 * k * scale, (r, dd.mean() / scale)


def _partial_last_cycle_run(tiles):
    """`L = 5`, `first="qsa"` whole-step call; returns (kernel residual, reference)."""
    R, T, Lt = 2, 4, 5
    ex = ExecSpec(R=R, B=2 * T, T=T, ctx=128, interpret=True, tiles=tiles)
    d = wi.random_wholestep_inputs(
        29, G, ex, Lt, budget=BUDGET, n_pages=PAGES, identical_experts=True, first="qsa"
    )
    d = wi.add_indexer_inputs(29, G, ex, d, Lt, max_groups=MAX_GROUPS, ctx=CTX_C)
    d = wi.add_step_inputs(29, G, ex, d, Lt, ctx=CTX_C)
    d = wi.add_per_layer(29, G, ex, d, Lt)
    d = wi.add_carrier(29, d)
    ref, _ = wi.wholestep_reference(G, ex, d, Lt)
    d.pop("_step_out")
    idx = dict(
        max_groups=MAX_GROUPS,
        pages_per_seq=d["mtab"].shape[-1],
        carrier="bf16",
        chunk_pages=32,
        n_layers=2,
    )
    spec = wholestep_spec(
        G, R, L=Lt, qsa=dict(budget=BUDGET), step=True, indexed=idx, first="qsa"
    )
    w_mk, states = wi.pack_wholestep(spec, G, ex, d, Lt)
    mesh = Mesh(np.array(jax.devices()[:R]), ("tp",))
    pos_mk, hid_mk, w_mk, st_mk = shard_step_inputs(
        mesh, ex, d["inp"].pos, d["inp"].x, w_mk, states
    )
    step, _ = kernel.make_step(mesh, spec, ex)
    _, outs = step(pos_mk, hid_mk, w_mk, st_mk, *wi.extras_c(d, mesh, R))
    res = np.asarray(outs[RESIDUAL_OUT].reshape(R, ex.M, -1)[:, : ex.B], np.float32)
    refn = np.asarray(ref, np.float32)
    assert float(np.std(refn - np.asarray(d["inp"].x[: ex.B], np.float32))) > 0.01
    return res, refn


def test_partial_last_cycle_ends_on_qsa_matches_reference():
    """`L = 5`, `first="qsa"`: one full cycle (QSA, GDN, GDN, GDN) and a partial cycle
    of its QSA layer, as layers 3..47 in one kernel (VLLM_TPU_MK_WHOLE_L45)."""
    R, T, Lt = 2, 4, 5
    res, refn = _partial_last_cycle_run(_TILES)
    _assert_within_budget(res[:, T : 2 * T], refn[T : 2 * T], layers=Lt)
    scale, k = float(np.abs(refn).mean()), np.sqrt(2 * Lt / 8)
    for r in range(R):
        dd = np.abs(res[r, :T] - refn[:T])
        assert dd.mean() < 3e-2 * k * scale, (r, dd.mean() / scale)


def test_partial_last_cycle_rel_fetch_bit_identical():
    """`rel_fetch` (trace-time-decoded dense refills, VLLM_TPU_MK_BUCKET_TUNE b4..b32) with a
    partial last cycle: its tiles must be refilled too. A `b < L // period` bound dropped
    them, and the L45 kernel hung on TPU at every rel_fetch bucket (exos j-ffbb37a8,
    j-a50b71fd). Scheduling only, so the outputs are byte-identical."""
    base, _ = _partial_last_cycle_run(_TILES)
    rel, _ = _partial_last_cycle_run(dataclasses.replace(_TILES, rel_fetch=True))
    np.testing.assert_array_equal(base, rel)


@pytest.mark.parametrize("kw", [
    dict(long=True, union=True, shard=True, loop=True),
    dict(long=True, union=True, shard=True),
    dict(long=True),
])
def test_async_selection_dmas_bit_identical(kw):
    """VLLM_TPU_MK_QSEL_ASYNC: the selection's SMEM id copies and the new group's loads /
    stores issued together (waited once) leave every output byte-identical."""
    base = _run_c(rank_ids=True, **kw)
    run = _run_c(rank_ids=True, async_dma=True, **kw)
    for a, b in ((base[0], run[0]), (base[3], run[3]), (base[4], run[4]), (base[7], run[7]),
                 (base[8]["_kr_new"], run[8]["_kr_new"]), (base[8]["_ir_new"], run[8]["_ir_new"])):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


# Ragged requests for the cross-request prefetch: 4 / 1 / 0 / 4 / 1 / 4 / 0 / 3 union tiles
# (ctx 3: no pool-path group; a one-tile request ahead of a full one).
CTX_XREQ = [3001, 100, 3, 2000, 50, 3001, 1, 777]


def _xreq_pair(monkeypatch, B: int, dcp: int = 1, skip_idle: bool = False, phys: bool = False,
               xreq: int = 3):
    from vllm_torchtpu.models.vllm.qwen4_exp import pool_layout

    kw = dict(long=True, rank_ids=True, union=True, shard=True, loop=True, B=B, phys=phys,
              ctx=CTX_XREQ, skip_idle=skip_idle, async_dma=True)
    if dcp > 1:
        monkeypatch.setenv(pool_layout.MAIN_KV_DCP_ENV, str(dcp))
        kw.update(dcp=dcp, shared_kv=True)
    return _run_c(**kw), _run_c(**kw, xreq=xreq)


def _assert_xreq_identical(base: tuple, run: tuple) -> None:
    for i, name in ((0, "residual"), (3, "ck_new"), (4, "ring_new"), (7, "ids")):
        np.testing.assert_array_equal(run[i], base[i], err_msg=name)
    for k in ("_kr_new", "_ir_new"):
        np.testing.assert_array_equal(run[8][k], base[8][k], err_msg=k)


@pytest.mark.parametrize("B,dcp,xreq", [
    (8, 1, 3), (8, 2, 3), (32, 1, 3), (32, 2, 3), (64, 2, 3), (8, 1, 2), (8, 2, 2),
])
def test_xreq_prefetch_bit_identical(monkeypatch, B, dcp, xreq):
    """VLLM_TPU_MK_QSA_XREQ_PREFETCH: the union tile stream continues across the request loop
    (request q+1's ids staged in the second `qu_row` bank, its first tiles issued into the
    slots request q's last tiles free); ragged unions incl. empty requests and a one-tile
    request ahead of a full one; bit 2 issues the request loop's loads one request ahead
    (alone and with the tile stream). Every output byte-identical, with and without main-KV
    DCP."""
    base, run = _xreq_pair(monkeypatch, B, dcp, xreq=xreq)
    assert np.isfinite(base[0]).all()
    _assert_xreq_identical(base, run)


def test_xreq_prefetch_skip_idle_and_phys_bit_identical(monkeypatch):
    """The prefetch under `skip_idle` (the loop stops at the last live request: no prefetch
    past it) and under `union_phys` (the next request's physical ids staged early)."""
    global CTX_XREQ
    ctx = CTX_XREQ
    try:
        CTX_XREQ = [3001, 100, 3, 2000, 0, 0, 0, 0]  # live first, then idle slots
        base, run = _xreq_pair(monkeypatch, 32, skip_idle=True)
        _assert_xreq_identical(base, run)
    finally:
        CTX_XREQ = ctx
    base, run = _xreq_pair(monkeypatch, 32, phys=True)
    _assert_xreq_identical(base, run)


def test_xreq_prefetch_wrong_request_is_caught(monkeypatch):
    """Mutation: the prefetched tiles read the current request's ids instead of the next
    one's; the comparison must fail."""
    from vllm_torchtpu.megakernel.wholestep import union_attn as ua

    base, _ = _xreq_pair(monkeypatch, 32)
    orig = ua.attend_request

    def wrong(**kw):  # noqa: ANN003
        if kw.get("stream") is not None:
            sbase, first, (live, nrow, trow, n_next) = kw["stream"]
            kw["stream"] = (sbase, first, (live, 1 - nrow, trow - 1, n_next))
        return orig(**kw)

    monkeypatch.setattr(ua, "attend_request", wrong)
    run = _run_c(long=True, rank_ids=True, union=True, shard=True, loop=True, B=32,
                 ctx=CTX_XREQ, async_dma=True, xreq=1)
    with pytest.raises(AssertionError):
        _assert_xreq_identical(base, run)


# Main-call geometry (T = 4, 16-row tile: 4 request slots, 2 per rank at R = 2): live
# requests first, then idle slots (context 0) for B < 16.
CTX_MAIN = [3001, 100, 2000, 777]


def _main_run(monkeypatch, B: int, dcp: int = 1, **kw):
    """`_run_c` in the served main-call form (sharded selection, union attention, request
    loop, async selection DMAs, both cross-request prefetches)."""
    from vllm_torchtpu.models.vllm.qwen4_exp import pool_layout

    nlive = B // 4
    run_kw = dict(long=True, rank_ids=True, union=True, shard=True, loop=True, B=B,
                  ctx=CTX_MAIN[:nlive] + [0] * (4 - nlive), async_dma=True, xreq=3)
    if dcp > 1:
        monkeypatch.setenv(pool_layout.MAIN_KV_DCP_ENV, str(dcp))
        run_kw.update(dcp=dcp, shared_kv=True)
    run_kw.update(kw)
    return _run_c(**run_kw)


def _assert_live_identical(base: tuple, run: tuple, nlive: int) -> None:
    """Every live row / request output byte-identical (idle request slots' cache rows are
    unwritten under `skip_idle` and read by no one)."""
    for i, name in ((0, "residual"), (7, "ids")):
        np.testing.assert_array_equal(run[i], base[i], err_msg=name)
    for i, name in ((3, "ck_new"), (4, "ring_new")):
        np.testing.assert_array_equal(run[i][:, :nlive], base[i][:, :nlive], err_msg=name)
    for k in ("_kr_new", "_ir_new"):
        np.testing.assert_array_equal(run[8][k], base[8][k], err_msg=k)


@pytest.mark.parametrize("B,dcp", [(4, 1), (8, 1), (16, 1), (8, 2)])
def test_qsa_xmerge_bit_identical(monkeypatch, B, dcp):
    """VLLM_TPU_MK_QSA_XMERGE: the selection rows and the unions in one exchange per QSA
    layer; every output byte-identical (b4 / b8 / b16-like tiles, with idle request slots
    at b4 / b8, with and without main-KV DCP)."""
    base = _main_run(monkeypatch, B, dcp)
    run = _main_run(monkeypatch, B, dcp, xmerge=True)
    assert np.isfinite(base[0]).all()
    _assert_live_identical(base, run, 4)


def test_qsa_xmerge_unrolled_bit_identical():
    """The merged exchange from the unrolled sharded path (no request loop)."""
    kw = dict(long=True, rank_ids=True, union=True, shard=True, async_dma=True)
    base = _run_c(**kw)
    run = _run_c(**kw, xmerge=True)
    _assert_live_identical(base, run, 2)


@pytest.mark.parametrize("B", [4, 8, 16])
def test_main_skip_idle_and_xmerge_bit_identical(monkeypatch, B):
    """VLLM_TPU_MK_WHOLE_SKIP_IDLE on the main-call geometry (1 / 2 / 4 live requests of 4
    slots), alone and with the merged exchange: live outputs byte-identical to the full
    request loops."""
    nlive = B // 4
    base = _main_run(monkeypatch, B)
    skip = _main_run(monkeypatch, B, skip_idle=True)
    both = _main_run(monkeypatch, B, skip_idle=True, xmerge=True)
    _assert_live_identical(base, skip, nlive)
    _assert_live_identical(base, both, nlive)


def _assert_split_close(base: tuple, run: tuple) -> None:
    """The union-split kernel against the unsplit one: residual to f32 combine rounding (the
    main-KV DCP test's bound), same selection."""
    dd = np.abs(run[0] - base[0])
    assert np.isfinite(run[0]).all()
    assert dd.max() < 1e-2 * float(np.abs(base[1]).mean()), dd.max()
    np.testing.assert_array_equal(run[7], base[7])


@pytest.mark.parametrize("ways,kw", [
    (2, dict()),
    # The served main-call form: request loop, both prefetches, physical ids, merged exchange,
    # idle request slots skipped; ragged unions (empty, one tile, full).
    (2, dict(loop=True, B=32, ctx=[3001, 100, 3, 2000, 0, 0, 0, 0], async_dma=True, xreq=3,
             phys=True, xmerge=True, skip_idle=True)),
    (4, dict(loop=True, B=32, ctx=[3001, 100, 3, 2000, 0, 0, 0, 0], async_dma=True, xreq=3,
             phys=True, xmerge=True, skip_idle=True)),
])
def test_union_split_attention_matches_unsplit(ways, kw):
    """VLLM_TPU_MK_QSA_UNION_SPLIT (R = `ways` ranks sharing one KV head, unsplit pool): each
    rank attends every rank's heads over its run of every request's union tiles and the
    group combines by LSE. Matches the unsplit union kernel to f32 combine rounding; grouping
    ranks that do not share a KV head (each attends the others' heads with its own K / V) is
    caught."""
    # One KV head shared by all `ways` ranks, as served (R = 4 needs heads divisible by 4)
    geom = dataclasses.replace(G, NH=8 if ways == 4 else G.NH, NKV=1)
    base_kw = dict(long=True, rank_ids=True, union=True, shard=True, shared_kv=True, R=ways,
                   geom=geom, **kw)
    base = _run_c(**base_kw)
    _assert_split_close(base, _run_c(**base_kw, union_split=ways))
    base_kw["shared_kv"] = False
    with pytest.raises(AssertionError):
        _assert_split_close(_run_c(**base_kw), _run_c(**base_kw, union_split=ways))


def test_qsa_xmerge_lost_union_is_caught(monkeypatch):
    """Mutation: the peer's union payload of the merged row arrives zeroed (mis-packed
    exchange); the comparison must fail."""
    from jax.experimental import pallas as pl

    from vllm_torchtpu.megakernel.wholestep import qsa_full_c as qc

    base = _main_run(monkeypatch, 16)
    orig = qc.QSAFullStepBlock._gather_runs

    def lossy(self, ctx, send, recv, ssem, rsem, own_rank=False):  # noqa: ANN001
        orig(self, ctx, send, recv, ssem, rsem, own_rank)
        if getattr(self, "xmerge", False):
            u0, wm = self._xmerge_width(ctx.ex)
            peer = 1 - self._run(ctx)
            recv[peer, :, :, pl.ds(u0, wm - u0)] = jnp.zeros(
                (recv.shape[1], 1, wm - u0), jnp.int32
            )

    monkeypatch.setattr(qc.QSAFullStepBlock, "_gather_runs", lossy)
    run = _main_run(monkeypatch, 16, xmerge=True)
    with pytest.raises(AssertionError):
        _assert_live_identical(base, run, 4)


def _gdn_pool_bytes(rng, n_blocks: int, kb: int, scale: float = 0.05) -> np.ndarray:
    """One rank's unified-pool bytes `[n_blocks * 512 / kb, kb, 1, 4, 256]`: random
    bytes, and in every manager block but the null block 0 a random f32 state (typed
    rows 0 .. 383) and conv history (rows 384 ..) in the pool's typed view."""
    raw = rng.integers(0, 120, (n_blocks * 512, 1, 4, 256), dtype=np.uint8)  # finite FP8
    vals = rng.standard_normal((n_blocks, 400 * 256)).astype(np.float32) * scale
    words = vals.view(np.uint8).reshape(n_blocks, 400, 256, 4).transpose(0, 1, 3, 2)
    raw = raw.reshape(n_blocks, 512, 1, 4, 256)
    raw[1:, :400, 0] = words[1:]
    return raw.reshape(n_blocks * 512 // kb, kb, 1, 4, 256)


@pytest.mark.parametrize("kb", [128, 512])
def test_pool_gdn_in_kernel_ckpt_writes_match_the_scatter(kb):
    """`Qwen38PoolGDN(ckpt_write=True)` in the whole-step layout (QSA, GDN, GDN, GDN x 2):
    the pool after the kernel's own checkpoint writes == after the kernel's checkpoint
    outputs and `scatter_gdn_ckpts_fast`, byte for byte (written and untouched rows),
    with one request without a prior state and checkpoints to the null block; the
    residual is unchanged. The same with the writes in the all-reduce's wait
    (`GDNTunables.ckpt_overlap`)."""
    from jax.sharding import NamedSharding
    from jax.sharding import PartitionSpec as P

    from vllm_torchtpu.megakernel.models.qwen38_gdn_pool import POOL
    from vllm_torchtpu.megakernel_runtime.qwen38_gdn_state import Qwen38GdnPoolLayout
    from vllm_torchtpu.megakernel_runtime.qwen38_scatter import scatter_gdn_ckpts_fast

    R, T = 2, 4
    ex = ExecSpec(R=R, B=2 * T, T=T, ctx=128, interpret=True, tiles=_TILES)
    NS, NGDN = ex.NS, L - L // G.att_every
    d = wi.random_wholestep_inputs(
        11, G, ex, L, budget=BUDGET, n_pages=PAGES, kv_len=KV_LEN, identical_experts=True
    )
    d["first"] = "qsa"
    rng = np.random.default_rng(2)
    n_blocks = 1 + NGDN * NS * (T + 1)
    ids = 1 + rng.permutation(n_blocks - 1).astype(np.int32)
    rb = ids[: NGDN * NS].reshape(NGDN, NS)
    wb = ids[NGDN * NS :].reshape(NGDN, NS, T)
    wb[1, 0, 2] = wb[4, 1, :] = 0  # not written
    hi = np.ones((NGDN, NS), np.int32)
    hi[2, 1] = 0
    pool = np.concatenate([_gdn_pool_bytes(rng, n_blocks, kb) for _ in range(R)])
    pool = jax.lax.bitcast_convert_type(jnp.asarray(pool), jnp.float8_e4m3fn)
    mesh = Mesh(np.array(jax.devices()[:R]), ("tp",))
    tp, rep = NamedSharding(mesh, P("tp")), NamedSharding(mesh, P())
    layout = Qwen38GdnPoolLayout(
        pool_shape=(n_blocks * 512 // kb, kb, 1, 4, 256), pool_dtype="float8_e4m3fn"
    )
    as_u8 = functools.partial(jax.lax.bitcast_convert_type, new_dtype=jnp.uint8)

    def run(ckpt_write: bool, overlap: bool = False):
        spec = wholestep_spec(
            G, R, L=L, qsa=dict(budget=BUDGET), first="qsa", pool_gdn=True,
            gdn_prefetch=True, gdn_ckpt_write=ckpt_write,
        )
        tiles = _TILES.with_blocks({"gdn": {"ckpt_overlap": overlap}})
        ex = ExecSpec(R=R, B=2 * T, T=T, ctx=128, interpret=True, tiles=tiles)
        w_mk, states = wi.pack_wholestep(spec, G, ex, d, L)
        pos_mk, hid_mk, w_mk, st_mk = shard_step_inputs(
            mesh, ex, d["inp"].pos, d["inp"].x, w_mk, {}
        )
        gdn = [  # the kernel's flat block-id tables
            jax.device_put(pool, tp),
            jax.device_put(jnp.asarray(rb).reshape(-1), rep),
            jax.device_put(jnp.asarray(hi).reshape(-1), rep),
        ]
        if ckpt_write:
            gdn.append(jax.device_put(jnp.asarray(wb).reshape(-1), rep))
        names = [x.name for x in kernel.extra_inputs(spec, ex)]
        assert names == wi.EXTRA_NAMES + ["gdn_pool", "gdn_rb", "gdn_hi"] + (
            ["gdn_wb"] if ckpt_write else []
        )
        step, _ = kernel.make_step(mesh, spec, ex)
        _, outs = step(pos_mk, hid_mk, w_mk, st_mk, *wi.extras(d, mesh, R), *gdn)
        if ckpt_write:
            assert "rec_ckpt" not in outs
            new_pool = outs[POOL]
        else:
            scatter = jax.shard_map(
                lambda p, c, r, w: scatter_gdn_ckpts_fast(
                    p, c, r, w, layout=layout, interpret=True
                ),
                mesh=mesh, in_specs=(P("tp"), P("tp"), P("tp"), P()), out_specs=P("tp"),
                check_vma=False,
            )
            new_pool = jax.jit(scatter)(
                gdn[0], outs["conv_ckpt"], outs["rec_ckpt"], jnp.asarray(wb)
            )
        return np.asarray(outs[RESIDUAL_OUT]), np.asarray(as_u8(new_pool))

    res0, pool0 = run(False)
    res1, pool1 = run(True)
    res2, pool2 = run(True, overlap=True)
    assert (pool0 != np.asarray(as_u8(pool))).any()
    np.testing.assert_array_equal(res1, res0)
    np.testing.assert_array_equal(pool1, pool0)
    np.testing.assert_array_equal(res2, res0)
    np.testing.assert_array_equal(pool2, pool0)
