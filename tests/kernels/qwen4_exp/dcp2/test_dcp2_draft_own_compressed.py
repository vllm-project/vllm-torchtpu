# SPDX-License-Identifier: Apache-2.0
"""The MTP draft's own selection under VLLM_TPU_QSA_COMPRESSED_DCP
(VLLM_TPU_QSA_DRAFT_SHARED_SELECTION unset), judged against a float64 oracle.

Every draft step runs its own indexer on its own query: draft step 0 at the
request's last row (``pooled_qsa_draft_compressed_dcp_select_rows_step``) and
each fused-loop step over its one row a request (the owned-group select step),
then the pair's local lists merge and the rows attend per row
(``pooled_qsa_draft_compressed_dcp_attend_step``, no union).

The indexer is a stand-in that reads the compressed keys where the writer put
them (table entry ``t // span``, pair ``(g % (B / ratio)) // 2``, half
``g % 2``): ``score = <unit query, key> + |key|^2``. Prompt keys are filled
small (1e-3), so a key the step writes outranks them and a later step's
selection shows whether it was written where the reader looks. The oracle reads
the replicated pool after the same steps, ranks every complete group in
float64, and attends the selected tokens in float64 (fp8 K / V times their
scales, gated by the step's own gate rows).

Controls that must fail: a merge missing one rank's list, a merge of each
rank's first half, the union attention's request coverage on 64 one-row
requests, the compressed-key writes of a step left out, and a loop step that
reuses step 0's selection.
"""

import dataclasses
import sys

import jax.numpy as jnp
import ml_dtypes
import numpy as np
import pytest
from dcp2_harness import (
    DEFAULT_TOL,
    ON_TPU,
    D,
    Tolerance,
    build_layout,
    check_gated,
    from_raw,
    poison_tail_rows,
    project_rank_pool,
    random_fp8,
    rank_operand,
    raw,
    selected_token_ids,
)
from test_dcp2_compressed import lax_topk
from test_dcp2_op import (
    DH,
    INDEX_DIM,
    INDEX_HEADS,
    K_SCALE,
    RATIO,
    ROTARY,
    TOPK,
    V_SCALE,
    B,
    H,
    partial_kernels,  # noqa: F401 (fixture)
)

from vllm_torchtpu.kernels.qwen4_exp import dcp_select, pooled_qsa, qsa_rpa
from vllm_torchtpu.kernels.qwen4_exp.qsa import produce

# Every test runs with the reference and the production partial attention.
pytestmark = pytest.mark.usefixtures("partial_kernels")

K = TOPK // RATIO  # groups a row selects
PAGE_BYTES = B * 4 * DH
PAIR_BYTES = 4 * DH
GROUPS_PER_PAGE = B // RATIO
OPTS = dict(
    compress_ratio=RATIO,
    token_topk=TOPK,
    norm_eps=1e-6,
    rotary_dim=ROTARY,
    k_scale=K_SCALE,
    v_scale=V_SCALE,
    main_slot=-1,
    max_query_len=4,
)
ATT = dict(
    kv_heads=1,
    compress_ratio=RATIO,
    token_topk=TOPK,
    k_scale=K_SCALE,
    v_scale=V_SCALE,
    main_slot=-1,
    max_query_len=4,
)
# Gated bf16 against the float64 oracle: two bf16 roundings (out, gated) and
# the pair combine's f32 sums.
TOL = Tolerance(max_ulp=3.0)
# The production kernels on TPU attend with bf16 operands: against the float64
# oracle and against the replicated kernels each (row, head) vector is held to
# this error over its largest element (measured 2026-12-11: ~0.5%).
ROW_REL_TPU = 0.02
PRECISION = {"row_rel": None}


@pytest.fixture(autouse=True)
def kernel_precision(request):
    params = getattr(request.node, "callspec", None)
    production = (
        params is not None and params.params.get("partial_kernels") == "production"
    )
    PRECISION["row_rel"] = ROW_REL_TPU if ON_TPU and production else None
    yield
    PRECISION["row_rel"] = None


def _encode_pairs(values):
    """bf16 ``[..., 2, W]`` (a pair's two keys) as the carrier's fp8 bytes
    ``[..., 4, W]``: key ``h`` element ``j`` is byte row ``2h`` (low byte) and
    ``2h + 1`` (high byte) of column ``j``, as the writer's ``tile.bitcast``
    lays it."""
    u = np.ascontiguousarray(values).view(np.uint16)
    out = np.empty(u.shape[:-2] + (4, u.shape[-1]), np.uint8)
    out[..., 0::2, :] = (u & 0xFF).astype(np.uint8)
    out[..., 1::2, :] = (u >> 8).astype(np.uint8)
    return out


def _decode_pairs(b):
    """``_encode_pairs``' inverse: carrier bytes ``[..., 4, W]`` -> float64
    keys ``[..., 2, W]``."""
    b = np.asarray(b, np.uint16)
    u = (b[..., 0::2, :] | (b[..., 1::2, :] << 8)).astype(np.uint16)
    return u.view(ml_dtypes.bfloat16).astype(np.float64)


def _small_keys(rng, scale):
    """A page of small bf16 keys in carrier bytes."""
    x = (rng.standard_normal((PAGE_BYTES // PAIR_BYTES, 2, DH)) * scale).astype(
        ml_dtypes.bfloat16
    )
    return _encode_pairs(x).reshape(-1)


def _fp8_to_f64(b):
    return np.asarray(b, np.uint8).view(ml_dtypes.float8_e4m3fn).astype(np.float64)


@dataclasses.dataclass
class Step:
    layout: object
    full: np.ndarray  # replicated pool bytes
    ranks: list  # per-rank pool bytes
    qgate: list
    shared: dict
    meta: dict  # replicated compressed table
    meta_dcp: dict  # DCP compressed table
    starts: np.ndarray
    comp: np.ndarray
    comp_dcp: np.ndarray


def make(seed, query_lens, contexts, *, alloc_extra=0):
    """One step's inputs: the replicated pool (main KV random fp8; compressed
    keys and rings small bf16), the DCP compressed table (an entry covers D
    pool blocks; rank k's page holds its owned block's groups, copied from the
    replicated page) and each rank's projected pool."""
    rng = np.random.default_rng(seed)
    query_lens, contexts = np.asarray(query_lens), np.asarray(contexts)
    requests = len(contexts)
    starts = np.concatenate([[0], np.cumsum(query_lens)]).astype(np.int32)
    tokens = max(8, -(-int(starts[-1]) // 8) * 8)
    seq = np.maximum(contexts + query_lens, 1)
    alloc = seq + alloc_extra
    cols = int(-(-alloc.max() // B))
    cols_dcp = -(-cols // D)
    num_pages = int(sum(-(-alloc // B)) * 2 + requests * (cols + cols_dcp + 1) + 8)
    layout = build_layout(rng, alloc, B, num_pages)
    free = iter(layout.free_pages)
    comp = np.array(
        [[next(free) for _ in range(cols)] for _ in range(requests)], np.int32
    )
    comp_dcp = np.array(
        [[next(free) for _ in range(cols_dcp)] for _ in range(requests)], np.int32
    )
    ring = np.array([next(free) for _ in range(requests)], np.int32)
    full = raw(random_fp8(rng, (num_pages, B, 1, 4, DH))).copy()
    small = [*comp.ravel().tolist(), *comp_dcp.ravel().tolist(), *ring.tolist()]
    flat = full.reshape(num_pages, -1)
    for p in small:
        flat[p] = _small_keys(rng, 1e-3)
    keep = sorted({0, *small})
    ranks = []
    for r in range(D):
        pool = project_rank_pool(full, layout, r, keep_pages=keep).reshape(
            num_pages, -1
        )
        for q in range(requests):
            for e in range(cols_dcp):
                if D * e + r < cols:
                    pool[comp_dcp[q, e]] = flat[comp[q, D * e + r]]
        ranks.append(poison_tail_rows(pool.reshape(full.shape), layout, r, alloc))
    positions = np.zeros(tokens, np.int32)
    for r in range(requests):
        positions[starts[r] : starts[r + 1]] = contexts[r] + np.arange(query_lens[r])

    def normal(*shape, scale=1.0):
        return jnp.asarray(rng.normal(0, scale, shape), jnp.bfloat16)

    qgate = [normal(tokens, 2 * H * DH) for _ in range(D)]
    shared = dict(
        key=normal(tokens, DH),
        value=normal(tokens, DH),
        index_qk=normal(tokens, (INDEX_HEADS + 1) * INDEX_DIM),
        nq=normal(DH, scale=0.1),
        nk=normal(DH, scale=0.1),
        niq=normal(INDEX_DIM, scale=0.1),
        nik=normal(INDEX_DIM, scale=0.1),
        positions=jnp.asarray(positions),
        trig=jnp.pad(normal(16384, ROTARY), ((0, 0), (0, 128 - ROTARY))),
    )
    meta = dict(
        starts=jnp.asarray(starts),
        context=jnp.asarray(contexts, jnp.int32),
        ring_ids=jnp.asarray(ring),
        compressed_table=jnp.asarray(comp),
    )
    meta_dcp = dict(meta, compressed_table=jnp.asarray(comp_dcp))
    return Step(
        layout, full, ranks, qgate, shared, meta, meta_dcp, starts, comp, comp_dcp
    )


def next_step(prev: Step, pools, full, seed, contexts):
    """A loop step after ``prev``: one row a request at ``contexts`` (the
    position past ``prev``'s rows), on the pools ``prev`` left."""
    rng = np.random.default_rng(seed)
    contexts = np.asarray(contexts)
    requests = len(contexts)
    starts = np.arange(requests + 1, dtype=np.int32)
    tokens = max(8, -(-requests // 8) * 8)
    positions = np.zeros(tokens, np.int32)
    positions[:requests] = contexts

    def normal(*shape, scale=1.0):
        return jnp.asarray(rng.normal(0, scale, shape), jnp.bfloat16)

    qgate = [normal(tokens, 2 * H * DH) for _ in range(D)]
    shared = dict(
        prev.shared,
        key=normal(tokens, DH),
        value=normal(tokens, DH),
        index_qk=normal(tokens, (INDEX_HEADS + 1) * INDEX_DIM),
        positions=jnp.asarray(positions),
    )
    meta = dict(
        prev.meta, starts=jnp.asarray(starts), context=jnp.asarray(contexts, jnp.int32)
    )
    meta_dcp = dict(meta, compressed_table=prev.meta_dcp["compressed_table"])
    return dataclasses.replace(
        prev,
        full=full,
        ranks=pools,
        qgate=qgate,
        shared=shared,
        meta=meta,
        meta_dcp=meta_dcp,
        starts=starts,
    )


def _args(qg, s, pool, m, table):
    return (
        qg,
        s["key"],
        s["value"],
        s["index_qk"],
        s["nq"],
        s["nk"],
        s["niq"],
        s["nik"],
        s["positions"],
        s["trig"],
        pool,
        m["starts"],
        m["context"],
        m["ring_ids"],
        jnp.asarray(table),
        m["compressed_table"],
    )


# ---------------------------------------------------------------------------
# The indexer stand-in and its float64 twin


def _group_keys(pool_bytes, pages, groups):
    """float64 keys [n, G, W] of ``groups`` at ``pages`` [n, G]: pair
    ``(g % (B / ratio)) // 2`` of the page, key ``g % 2`` of the pair."""
    pairs = pool_bytes.reshape(-1, PAGE_BYTES // PAIR_BYTES, 4, DH)
    j = (groups % GROUPS_PER_PAGE) // 2
    keys = _decode_pairs(pairs[pages, j[None, :]])  # [n, G, 2, W]
    return np.take_along_axis(keys, (groups % 2)[None, :, None, None], 2)[:, :, 0]


def _scores(query, pool_bytes, lengths, table, req, *, dcp, dtype):
    q = np.asarray(jnp.asarray(query, jnp.float32), dtype).reshape(len(query), -1)[
        :, :INDEX_DIM
    ]
    q = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-30)
    lengths = np.asarray(lengths)
    table = np.asarray(table)
    groups = np.arange(max(1, int(lengths.max(initial=0)) // RATIO))
    tok = groups * RATIO
    span = D * B if dcp is not None else B
    col = np.minimum(tok // span, table.shape[1] - 1)
    pages = table[np.asarray(req)][:, col]
    keys = _group_keys(pool_bytes, pages, groups).astype(dtype)
    keys = keys[..., :INDEX_DIM]
    score = np.einsum("nd,ngd->ng", q, keys) + (keys * keys).sum(-1)
    valid = groups[None] < (lengths // RATIO)[:, None]
    if dcp is not None:
        rank, size = dcp
        rank = int(np.asarray(rank).reshape(-1)[0])
        valid = valid & ((tok // B) % size == rank)[None]
    return np.where(valid, score, -np.inf), groups


def stub_select(
    query,
    pool,
    lengths,
    table,
    req,
    starts,
    context,
    *,
    ratio,
    block_topk,
    dcp=None,
    **_,
):
    """``select_blocks``: replicated ``[n, k]`` group ids (-1 empty), or with
    ``dcp`` this rank's local top-k ``(vals, pos)`` over its owned groups."""
    assert ratio == RATIO and block_topk == K
    score, groups = _scores(
        query, raw(pool), lengths, table, req, dcp=dcp, dtype=np.float32
    )
    order = np.argsort(-score, axis=1, kind="stable")[:, :block_topk]
    if order.shape[1] < block_topk:
        order = np.pad(order, ((0, 0), (0, block_topk - order.shape[1])))
    vals = np.take_along_axis(score, order, 1)
    vals = np.where(order < score.shape[1], vals, -np.inf).astype(np.float32)
    if dcp is not None:
        pos = np.where(np.isfinite(vals), order, int(dcp_select.EMPTY)).astype(np.int32)
        return jnp.asarray(vals), jnp.asarray(pos)
    return jnp.asarray(np.where(np.isfinite(vals), order, -1).astype(np.int32))


@pytest.fixture
def stand_in(monkeypatch, interpret, rpa_stand_in):
    monkeypatch.setattr(pooled_qsa, "select_blocks", stub_select)
    if not ON_TPU:
        monkeypatch.setattr(dcp_select, "_sc_topk", lax_topk)


# ---------------------------------------------------------------------------
# Oracle


@dataclasses.dataclass
class Oracle:
    groups: list  # per row: the oracle's selected group set
    band: list  # per row: groups within the tie band of the boundary
    gated: np.ndarray  # [rank][n, H, DH] float64
    live: np.ndarray  # [n] rows with a key
    rep: list | None = None  # the replicated step's gated output per rank


def oracle(step: Step, full_after, rows, lengths, req, rep=None):
    """Float64 selection and gated attention of ``rows`` (token rows of the
    step) over the replicated pool after the step."""
    s = step.shared
    iq = produce(
        step.qgate[0],
        s["key"],
        s["value"],
        s["index_qk"],
        s["nq"],
        s["nk"],
        s["niq"],
        s["positions"],
        s["trig"],
        1e-6,
        ROTARY,
    )[4]
    rows_np = np.asarray(rows)
    keep = rows_np >= 0
    picked = np.maximum(rows_np, 0)
    score, _ = _scores(
        np.asarray(iq)[picked],
        full_after,
        lengths,
        step.comp,
        req,
        dcp=None,
        dtype=np.float64,
    )
    blocks, groups, band = [], [], []
    for i in range(len(rows_np)):
        order = np.argsort(-score[i], kind="stable")
        count = int(min(np.isfinite(score[i]).sum(), K))
        top = order[:count]
        blocks.append(np.pad(top, (0, K - count), constant_values=-1))
        groups.append(set(top.tolist()) if keep[i] else set())
        if count == K and np.isfinite(score[i]).sum() > K:
            edge = score[i][order[K - 1]]
            near = np.abs(score[i] - edge) <= 1e-5 * max(1.0, abs(edge))
            band.append(set(np.nonzero(near)[0].tolist()))
        else:
            band.append(set())
    tokens = selected_token_ids(np.asarray(blocks), lengths, RATIO)
    flat = full_after.reshape(-1, B, 4, DH)
    table = step.layout.full_table
    gated = []
    for r in range(D):
        q = np.asarray(
            produce(
                step.qgate[r],
                s["key"],
                s["value"],
                s["index_qk"],
                s["nq"],
                s["nk"],
                s["niq"],
                s["positions"],
                s["trig"],
                1e-6,
                ROTARY,
            )[0],
            np.float64,
        )[picked]
        gate = np.asarray(jnp.asarray(step.qgate[r], jnp.float32), np.float64)[picked]
        gate = gate.reshape(len(picked), H, 2 * DH)[..., DH:]
        out = np.zeros((len(picked), H, DH))
        for i in range(len(picked)):
            t = tokens[i][tokens[i] >= 0]
            if not keep[i] or not len(t):
                continue
            page = table[req[i], t // B]
            kv = flat[page, t % B]  # [n_t, 4, DH] bytes
            k = _fp8_to_f64(kv[:, 0]) * K_SCALE
            v = _fp8_to_f64(kv[:, 1]) * V_SCALE
            logits = np.einsum("hd,td->ht", q[i], k) / np.sqrt(DH)
            p = np.exp(logits - logits.max(1, keepdims=True))
            p /= p.sum(1, keepdims=True)
            out[i] = (p @ v) * (1 / (1 + np.exp(-gate[i])))
        gated.append(out)
    return Oracle(groups, band, np.asarray(gated), keep & (tokens >= 0).any(1), rep)


def _check_row_rel(got, want, live, bound, what):
    got = np.asarray(got, np.float64)
    assert not np.isnan(got).any(), f"{what}: NaN"
    assert np.all(got[~live] == 0), f"{what}: rows with no key anywhere must be 0"
    scale = np.maximum(np.abs(want).max(-1), 1e-30)
    err = (np.abs(got - want).max(-1) / scale)[live]
    worst = float(err.max(initial=0))
    assert worst <= bound, f"{what}: row/head error {worst:.4g} over its max > {bound}"


def check(
    orc: Oracle, got, selected, lengths, rows_checked=None, what="draft", rep="oracle"
):
    """Selection (per row, as a group set modulo the tie band) and gated
    output of every rank against the oracle; with ``rep`` (the replicated
    step's gated output per rank, by default the oracle's) also against that
    at the harness's bar."""
    if isinstance(rep, str):
        rep = orc.rep
    selected = np.asarray(selected)
    lengths = np.asarray(lengths)
    idx = range(len(orc.groups)) if rows_checked is None else rows_checked
    for i in idx:
        tail = lengths[i] // RATIO
        mine = {int(t) // RATIO for t in selected[i] if t >= 0} - {int(tail)}
        diff = mine ^ orc.groups[i]
        assert diff <= orc.band[i], (
            f"{what} row {i}: groups off the oracle {sorted(diff)[:8]}"
        )
    rows = np.asarray(list(idx))
    live = np.repeat(orc.live[rows][:, None], H, 1)
    for r in range(D):
        mine = np.asarray(got[r], np.float32)[rows]
        if PRECISION["row_rel"] is None:
            check_gated(
                mine, orc.gated[r][rows], live, tol=TOL, what=f"{what} rank {r}"
            )
        else:
            _check_row_rel(
                mine, orc.gated[r][rows], live, PRECISION["row_rel"], f"{what} rank {r}"
            )
        if rep is not None:
            want = np.asarray(rep[r], np.float32).reshape(-1, H, DH)[rows]
            if ON_TPU:
                # Two bf16 kernels with different partial sums: held to the
                # float64 bar, not to ulps of each other.
                _check_row_rel(
                    mine, want, live, ROW_REL_TPU, f"{what} rank {r} vs replicated"
                )
            else:
                check_gated(
                    mine,
                    want,
                    live,
                    tol=DEFAULT_TOL,
                    what=f"{what} rank {r} vs replicated",
                )


# ---------------------------------------------------------------------------
# The draft's steps on both ranks


def run_rows(step: Step, rows):
    """Draft step 0 at ``rows`` on both ranks: select (rows as their own
    batch), merge, attend per row, combine. Returns (pools, gated per rank,
    selected of rank 0, the rows' lengths, the rows' requests)."""
    pair = jnp.concatenate(step.qgate, axis=1)
    sel = [
        pooled_qsa.pooled_qsa_draft_compressed_dcp_select_rows_step(
            *_args(
                pair,
                step.shared,
                from_raw(step.ranks[r]),
                step.meta_dcp,
                step.layout.dcp_table,
            ),
            rows,
            rank_operand(r),
            dcp_size=D,
            **OPTS,
        )
        for r in range(D)
    ]
    vals_pair = jnp.stack([x[8] for x in sel])
    pos_pair = jnp.stack([x[9] for x in sel])
    att = [
        pooled_qsa.pooled_qsa_draft_compressed_dcp_attend_step(
            *sel[r][1:6],
            sel[r][7],
            sel[r][6],
            sel[r][0],
            vals_pair,
            pos_pair,
            rank_operand(r),
            dcp_size=D,
            **ATT,
        )
        for r in range(D)
    ]
    return _finish(step, att, rows), np.asarray(sel[0][3])


def run_all(step: Step, rows=None, attend=None):
    """A draft step over every token (the fused loop's): the owned-group select,
    merge, attend per row (``attend``, default the draft's), combine; with
    ``rows``, the attended rows picked after (more rows than request slots)."""
    attend = attend or pooled_qsa.pooled_qsa_draft_compressed_dcp_attend_step
    pair = jnp.concatenate(step.qgate, axis=1)
    sel = [
        pooled_qsa.pooled_qsa_compressed_dcp_select_step(
            *_args(
                pair,
                step.shared,
                from_raw(step.ranks[r]),
                step.meta_dcp,
                step.layout.dcp_table,
            ),
            rank_operand(r),
            dcp_size=D,
            **OPTS,
        )
        for r in range(D)
    ]
    vals_pair = jnp.stack([x[6] for x in sel])
    pos_pair = jnp.stack([x[7] for x in sel])
    att = [
        attend(
            *sel[r][1:6],
            jnp.asarray(step.layout.dcp_table),
            step.meta["context"],
            sel[r][0],
            vals_pair,
            pos_pair,
            rank_operand(r),
            dcp_size=D,
            **ATT,
        )
        for r in range(D)
    ]
    n = len(step.qgate[0])
    if rows is None:
        rows = jnp.arange(n, dtype=jnp.int32)
        lengths = np.asarray(sel[0][3])
    else:
        keep = np.asarray(rows) >= 0
        picked = np.maximum(np.asarray(rows), 0)
        lengths = np.where(keep, np.asarray(sel[0][3])[picked], 0)
        att = [
            (
                a[0],
                jnp.where(keep[:, None, None], a[1][picked], 0),
                jnp.where(keep[:, None], a[2][picked], -jnp.inf),
                jnp.where(keep[:, None], a[3][picked], -1),
            )
            for a in att
        ]
    return _finish(step, att, rows), lengths


def _finish(step, att, rows):
    rows_np = np.asarray(rows)
    picked = np.maximum(rows_np, 0)
    out_pair = jnp.stack([jnp.asarray(a[1], jnp.float32) for a in att])
    lse_pair = jnp.stack([jnp.asarray(a[2], jnp.float32) for a in att])
    got = []
    for r in range(D):
        gate = step.qgate[r][picked].reshape(len(picked), H, 2 * DH)[..., DH:]
        got.append(qsa_rpa.dcp_combine(out_pair, lse_pair, gate, rank_operand(r)))
    pools = [raw(a[0]) for a in att]
    return pools, got, np.asarray(att[0][3])


def replicated(step: Step, rows=None):
    """The replicated draft step: its pool after the step (the oracle's
    cache) and each rank's gated output."""
    outs = []
    for r in range(D):
        args = _args(
            step.qgate[r],
            step.shared,
            from_raw(step.full),
            step.meta,
            step.layout.full_table,
        )
        if rows is None:
            res = pooled_qsa.pooled_qsa_step(*args, **OPTS)
        else:
            res = pooled_qsa.pooled_qsa_rows_step(*args, rows, **OPTS)
        if r == 0:
            pool = raw(res[0])
        outs.append(res[1])
    return pool, outs


def _requests_of(starts, rows):
    starts = np.asarray(starts)
    return np.searchsorted(starts[1:], np.maximum(np.asarray(rows), 0), side="right")


def _last_rows(starts):
    starts = np.asarray(starts)
    return jnp.asarray(
        np.where(starts[1:] > starts[:-1], starts[1:] - 1, -1).astype(np.int32)
    )


# ---------------------------------------------------------------------------
# Cases: contexts are multiples of 4, so a verify step completes exactly one
# group from its own rows and a loop step completes none (no ring row from
# before the step is compressed).

VERIFY_SMALL = dict(query_lens=[4, 4, 0, 4, 4], contexts=[300, 512, 0, 1020, 2044])


def _sixty_four(seed, rows_each):
    rng = np.random.default_rng(seed)
    contexts = (rng.integers(72, 136, 64) * 4).astype(np.int32)  # 72-135 groups
    return dict(query_lens=[rows_each] * 64, contexts=contexts.tolist())


@pytest.mark.parametrize("case", ["small", "c64"])
def test_draft_step0_rows_match_the_oracle(stand_in, case):
    cfg = VERIFY_SMALL if case == "small" else _sixty_four(1, 4)
    step = make(3, **cfg)
    rows = _last_rows(step.starts)
    (pools, got, selected), lengths = run_rows(step, rows)
    full_after, rep_outs = replicated(step, rows)
    req = _requests_of(step.starts, rows)
    check(
        oracle(step, full_after, rows, lengths, req, rep=rep_outs),
        got,
        selected,
        lengths,
        what=case,
    )


def test_draft_loop_step_64_one_row_requests_match_the_oracle(stand_in):
    cfg = _sixty_four(2, 1)
    step = make(5, **cfg)
    (pools, got, selected), lengths = run_all(step)
    rows = jnp.arange(64, dtype=jnp.int32)
    full_after, rep_outs = replicated(step)
    req = np.arange(64)
    orc = oracle(step, full_after, rows, lengths[:64], req, rep=rep_outs)
    # Slots 32..63, past one union call's 32 requests, first and on their own.
    check(
        orc, got, selected, lengths[:64], rows_checked=range(32, 64), what="loop 32..63"
    )
    check(orc, got, selected, lengths[:64], rows_checked=range(64), what="loop")


def test_draft_rows_past_the_request_slots_are_picked(stand_in):
    step = make(7, **VERIFY_SMALL)
    last = np.asarray(_last_rows(step.starts))
    rows = jnp.asarray(np.concatenate([last, [-1, 2, -1]]).astype(np.int32))
    (pools, got, selected), lengths = run_all(step, rows)
    full_after, rep_outs = replicated(step, rows)
    req = _requests_of(step.starts, rows)
    check(
        oracle(step, full_after, rows, lengths, req, rep=rep_outs),
        got,
        selected,
        lengths,
        what="pick",
    )


def _two_steps(seed=11, drop_writes=False):
    cfg = _sixty_four(seed, 4)
    contexts = np.asarray(cfg["contexts"])
    step0 = make(seed, **cfg, alloc_extra=4)
    rows = _last_rows(step0.starts)
    (pools, _, sel0), lengths0 = run_rows(step0, rows)
    full0, _ = replicated(step0, rows)
    if drop_writes:
        pools = [np.array(p, copy=True) for p in pools]
        for r in range(D):
            p = pools[r].reshape(pools[r].shape[0], -1)
            p[step0.comp_dcp.ravel()] = step0.ranks[r].reshape(p.shape[0], -1)[
                step0.comp_dcp.ravel()
            ]
    step1 = next_step(step0, pools, full0, seed + 1, contexts + 4)
    (pools1, got1, sel1), lengths1 = run_all(step1)
    full1, rep1 = replicated(step1)
    req = np.arange(64)
    orc1 = oracle(
        step1, full1, jnp.arange(64, dtype=jnp.int32), lengths1[:64], req, rep1
    )
    return step0, full0, pools, sel0, lengths0, orc1, got1, sel1, lengths1


def test_draft_writes_then_reads_its_compressed_keys(stand_in):
    """Step 0 (a verify step, one group completed per request) writes the
    draft's compressed keys on their owner only, each at the replicated value;
    the next loop step scores and attends them."""
    step0, full0, pools, _, _, orc1, got1, sel1, lengths1 = _two_steps()
    before = step0.full.reshape(step0.full.shape[0], -1)
    after = full0.reshape(before.shape)
    written = 0
    for q in range(64):
        for e in range(step0.comp_dcp.shape[1]):
            for r in range(D):
                b = D * e + r
                if b >= step0.comp.shape[1]:
                    continue
                want = after[step0.comp[q, b]]
                got = pools[r].reshape(before.shape)[step0.comp_dcp[q, e]]
                assert np.array_equal(got, want), (q, e, r)
                written += int((want != before[step0.comp[q, b]]).sum())
    assert written > 0, "step 0 wrote no compressed key"
    # Every new group (the one step 0 completed) outranks the prompt's keys.
    new = (np.asarray(step0.meta["context"]) + 4) // RATIO - 1
    assert all(int(g) in s for g, s in zip(new, orc1.groups))
    check(orc1, got1, sel1, lengths1[:64], what="loop after step 0")


def test_controls_fail(stand_in, monkeypatch):
    # (1) The compressed-key writes of step 0 left out on both ranks.
    *_, orc1, got1, sel1, lengths1 = _two_steps(drop_writes=True)
    with pytest.raises(AssertionError, match="groups off the oracle"):
        check(orc1, got1, sel1, lengths1[:64], what="writes left out")
    # (2) A loop step that reuses step 0's selection instead of its own.
    _, _, _, sel0, lengths0, orc1, got1, sel1, lengths1 = _two_steps()
    reused = sel0.copy()
    with pytest.raises(AssertionError, match="groups off the oracle"):
        check(orc1, got1, reused, lengths1[:64], what="step 0 reused")
    step = make(5, **_sixty_four(2, 1))
    rows = jnp.arange(64, dtype=jnp.int32)
    full_after, rep_outs = replicated(step)
    real_merge = pooled_qsa.compressed_dcp_blocks

    def judged(name):
        (_, got, selected), lengths = run_all(step)
        orc = oracle(step, full_after, rows, lengths[:64], np.arange(64), rep=rep_outs)
        with pytest.raises(AssertionError):
            check(orc, got, selected, lengths[:64], what=name)

    # (3) One rank's list missing from the merge.
    def dropped(vals_pair, pos_pair, block_topk, **kw):
        vals_pair = vals_pair.at[1].set(-jnp.inf)
        pos_pair = pos_pair.at[1].set(dcp_select.EMPTY)
        return real_merge(vals_pair, pos_pair, block_topk, **kw)

    monkeypatch.setattr(pooled_qsa, "compressed_dcp_blocks", dropped)
    judged("rank 1 dropped")

    # (4) Each rank's first half instead of the merged top-k.
    def halves(vals_pair, pos_pair, block_topk, **kw):
        half = block_topk // 2
        pos = jnp.concatenate([pos_pair[0, :, :half], pos_pair[1, :, :half]], axis=1)
        pos = jnp.sort(pos, axis=1)  # ascending ids, EMPTY last, as the merge returns
        return jnp.where(pos == dcp_select.EMPTY, -1, pos).astype(jnp.int32)

    monkeypatch.setattr(pooled_qsa, "compressed_dcp_blocks", halves)
    judged("halves")
    monkeypatch.setattr(pooled_qsa, "compressed_dcp_blocks", real_merge)

    # (5) The union attention's coverage on 64 one-row requests: requests past
    # union_request_slots are not attended (CPU stand-in of the TPU route).
    covered = qsa_rpa.union_request_slots(64, 64, 4)
    assert covered == 32

    def union_like(q, gate, lengths, req, starts, *a, **kw):
        lengths = jnp.where(req < covered, lengths, 0)
        return pooled_qsa.pooled_qsa_draft_compressed_dcp_attend_step(
            q, gate, lengths, req, starts, *a, **kw
        )

    (_, got, selected), lengths = run_all(step, attend=union_like)
    orc = oracle(step, full_after, rows, lengths[:64], np.arange(64), rep=rep_outs)
    check(orc, got, selected, lengths[:64], rows_checked=range(32), what="union 0..31")
    with pytest.raises(AssertionError):
        check(
            orc,
            got,
            selected,
            lengths[:64],
            rows_checked=range(32, 64),
            what="union 32..63",
        )


def test_draft_attend_keeps_the_union_off(monkeypatch):
    seen = []

    class Seen(Exception):
        pass

    def spy(*args, **kwargs):
        seen.append(kwargs.get("union"))
        raise Seen

    monkeypatch.setattr(pooled_qsa, "compressed_dcp_blocks", lambda *a, **k: None)
    monkeypatch.setattr(pooled_qsa, "_shard_attend", spy)
    with pytest.raises(Seen):
        pooled_qsa.pooled_qsa_draft_compressed_dcp_attend_step(
            *([jnp.zeros((1,))] * 11), **ATT
        )
    assert seen == [False]


UNION_ENV = {
    "VLLM_TPU_QSA_DECODE_RPA_UNION": "640",
    "VLLM_TPU_QSA_DECODE_COMPACT_SCHEDULE": "1",
    "VLLM_TPU_QSA_DECODE_SLOT_READ": "1",
}


@pytest.mark.skipif(not ON_TPU, reason="the union route runs on TPU only")
def test_union_route_misses_one_row_requests_past_its_coverage(
    stand_in, monkeypatch, request
):
    """Under the served union settings and the served budget (2048 tokens, the
    union kernel's), the target's attend step (union) on a loop step of 64
    one-row requests leaves requests 32..63 off the oracle, while the draft's
    attend step matches it on all 64. Production kernels only (the reference
    route does not take the union settings' call form)."""
    if request.node.callspec.params.get("partial_kernels") != "production":
        pytest.skip("the union route is a production kernel")
    topk = 2048
    monkeypatch.setattr(sys.modules[__name__], "K", topk // RATIO)
    monkeypatch.setattr(sys.modules[__name__], "OPTS", dict(OPTS, token_topk=topk))
    monkeypatch.setattr(sys.modules[__name__], "ATT", dict(ATT, token_topk=topk))
    calls = []
    real = qsa_rpa.union_decode_attention

    def counted(*a, **kw):
        calls.append(1)
        return real(*a, **kw)

    monkeypatch.setattr(qsa_rpa, "union_decode_attention", counted)
    step = make(5, **_sixty_four(2, 1))
    rows = jnp.arange(64, dtype=jnp.int32)
    full_after, rep_outs = replicated(step)
    (_, got, selected), lengths = run_all(step)
    orc = oracle(step, full_after, rows, lengths[:64], np.arange(64), rep=rep_outs)
    check(orc, got, selected, lengths[:64], what="draft")
    for k, v in UNION_ENV.items():
        monkeypatch.setenv(k, v)
    (_, got, selected), lengths = run_all(step)
    assert not calls, "the draft's attend took the union route"
    check(orc, got, selected, lengths[:64], what="draft, union settings")
    (_, got_u, selected_u), lengths_u = run_all(
        step, attend=pooled_qsa.pooled_qsa_compressed_dcp_attend_step
    )
    assert calls, "the union route did not engage on the target's attend"
    check(
        orc,
        got_u,
        selected_u,
        lengths_u[:64],
        rows_checked=range(32),
        what="union 0..31",
        rep=None,
    )
    with pytest.raises(AssertionError):
        check(
            orc,
            got_u,
            selected_u,
            lengths_u[:64],
            rows_checked=range(32, 64),
            what="union 32..63",
            rep=None,
        )


@pytest.mark.skipif(not ON_TPU, reason="the served decode settings run on TPU only")
@pytest.mark.parametrize("settings", ["plain", "served"])
def test_shared_selection_step_under_the_served_decode_settings(
    stand_in, monkeypatch, request, settings
):
    """Harness check: the shared-selection DCP draft step (the path the served
    draft took with the flag set) on the 64 one-row loop batch, given the
    oracle's own selection, against the oracle, with and without the served
    decode settings (union tile, compact schedule, slot read). A failure with the
    served settings only places the fault in the harness under those settings,
    not in the draft's own-selection ops."""
    if request.node.callspec.params.get("partial_kernels") != "production":
        pytest.skip("production kernels only")
    step = make(5, **_sixty_four(2, 1))
    rows = jnp.arange(64, dtype=jnp.int32)
    full_after, rep_outs = replicated(step)
    (_, got, selected), lengths = run_all(step)
    orc = oracle(step, full_after, rows, lengths[:64], np.arange(64), rep=rep_outs)
    blocks = np.full((len(selected), K), -1, np.int32)
    for i, g in enumerate(orc.groups):
        blocks[i, : len(g)] = sorted(g)
    shared = qsa_rpa.selected_tokens(
        jnp.asarray(blocks), jnp.asarray(lengths), TOPK, RATIO
    )
    if settings == "served":
        for k, v in UNION_ENV.items():
            monkeypatch.setenv(k, v)
    pair = jnp.concatenate(step.qgate, axis=1)
    att = [
        pooled_qsa.pooled_qsa_shared_dcp_step(
            *_args(
                pair,
                step.shared,
                from_raw(step.ranks[r]),
                step.meta_dcp,
                step.layout.dcp_table,
            ),
            shared,
            rank_operand(r),
            dcp_size=D,
            compressed_dcp=True,
            **OPTS,
        )
        for r in range(D)
    ]
    pools, got_s, sel_s = _finish(step, att, rows)
    check(
        orc,
        got_s,
        sel_s,
        lengths[:64],
        what=f"shared step, {settings} settings",
        rep=None,
    )
