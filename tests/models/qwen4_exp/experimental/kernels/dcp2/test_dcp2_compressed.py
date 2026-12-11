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
"""VLLM_TPU_QSA_COMPRESSED_DCP end to end (indexer stubbed): each rank's
owned-group select step, the pair's gathered local top-k lists, the exact merge
and the DCP attention vs the replicated step.

``select_blocks`` is a deterministic stub (``test_dcp2_op.stub_select``'s
scores); its DCP form returns each rank's local top-k over its owned groups as
``(vals, pos)``, so the merge must rebuild exactly the replicated top-k. Gated
outputs within the combine's rounding; ``selected`` equal as a set per row.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tests.models.qwen4_exp.experimental.kernels.dcp2.dcp2_harness import (
    ON_TPU,
    D,
    check_gated,
    from_raw,
    poison_tail_rows,
    project_rank_pool,
    rank_operand,
    raw,
)
from tests.models.qwen4_exp.experimental.kernels.dcp2.test_dcp2_op import (
    DH,
    K_SCALE,
    OP_CASES,
    RATIO,
    ROTARY,
    TOPK,
    V_SCALE,
    H,
    _args,
    make_step,
    partial_kernels,  # noqa: F401 (fixture)
    stub_select,
)
from vllm_torchtpu.models.qwen4_exp.experimental.kernels import (
    dcp_select,
    pooled_qsa,
    qsa_rpa,
)


def _scores(lengths):
    g = jnp.arange(8192, dtype=jnp.float32)
    return jnp.sin(
        (g[None] + 1) * 12.9898 + lengths[:, None].astype(jnp.float32) * 78.233
    )


def stub_select_dcp(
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
    **kw,
):
    """``stub_select``'s scores; with ``dcp`` the rank's local top-k over its
    owned complete groups as ``(vals, pos)``."""
    if dcp is None:
        return stub_select(
            query,
            pool,
            lengths,
            table,
            req,
            starts,
            context,
            ratio=ratio,
            block_topk=block_topk,
            **kw,
        )
    rank, size = dcp
    page = pool.shape[1]
    g = jnp.arange(8192, dtype=jnp.int32)
    owned = ((g * ratio) // page) % size == jnp.asarray(rank).reshape(-1)[0]
    valid = (g[None] < (lengths // ratio)[:, None]) & owned[None]
    score = jnp.where(valid, _scores(lengths), -jnp.inf)
    order = jnp.argsort(-score, axis=1)[:, :block_topk].astype(jnp.int32)
    vals = jnp.take_along_axis(score, order, axis=1)
    pos = jnp.where(jnp.isfinite(vals), order, dcp_select.EMPTY)
    return vals, pos


def lax_topk(bits, k):
    """The merge's top-k off TPU: slots of the k largest raw-bit keys, -1 for
    empty slots (only the threshold value is used, so tie order is free)."""
    neg_inf = jax.lax.bitcast_convert_type(jnp.float32(-jnp.inf), jnp.int32)
    slots = jax.lax.top_k(dcp_select.monotone_key(bits), k)[1].astype(jnp.int32)
    filled = jnp.take_along_axis(bits, slots, axis=1) != neg_inf
    return jnp.where(filled, slots, -1)


def check_compressed(query_lens, contexts, *, main_slot=0, max_query_len=1, seed=0):
    layout, full, keep, qgate, s, m, seq, starts = make_step(seed, query_lens, contexts)
    opts = dict(
        compress_ratio=RATIO,
        token_topk=TOPK,
        norm_eps=1e-6,
        rotary_dim=ROTARY,
        k_scale=K_SCALE,
        v_scale=V_SCALE,
        main_slot=main_slot,
        max_query_len=max_query_len,
    )
    rep = [
        pooled_qsa.pooled_qsa_step(
            *_args(qgate[r], s, full, m, layout.full_table), **opts
        )
        for r in range(D)
    ]
    pair_qgate = jnp.concatenate(qgate, axis=1)
    selects = []
    for r in range(D):
        pool = poison_tail_rows(
            project_rank_pool(raw(full), layout, r, keep_pages=keep), layout, r, seq
        )
        selects.append(
            pooled_qsa.pooled_qsa_compressed_dcp_select_step(
                *_args(pair_qgate, s, from_raw(pool), m, layout.dcp_table),
                rank_operand(r),
                dcp_size=D,
                **opts,
            )
        )
    vals_pair = jnp.stack([x[6] for x in selects])
    pos_pair = jnp.stack([x[7] for x in selects])
    att = dict(
        kv_heads=1,
        compress_ratio=RATIO,
        token_topk=TOPK,
        k_scale=K_SCALE,
        v_scale=V_SCALE,
        main_slot=main_slot,
        max_query_len=max_query_len,
    )
    dcp = []
    for r in range(D):
        pool, q, gate, lengths, req, st, _, _ = selects[r]
        dcp.append(
            pooled_qsa.pooled_qsa_compressed_dcp_attend_step(
                q,
                gate,
                lengths,
                req,
                st,
                jnp.asarray(layout.dcp_table),
                m["context"],
                pool,
                vals_pair,
                pos_pair,
                rank_operand(r),
                dcp_size=D,
                **att,
            )
        )
    tokens = int(starts[-1])
    for r in range(D):
        # Every rank merges the same global selection, equal to the replicated one as a
        # set.
        got = np.sort(np.asarray(dcp[r][3])[:tokens], axis=1)
        want = np.sort(np.asarray(rep[r][2])[:tokens], axis=1)
        np.testing.assert_array_equal(got, want)
    out_pair = jnp.stack([jnp.asarray(d[1], jnp.float32) for d in dcp])
    lse_pair = jnp.stack([jnp.asarray(d[2], jnp.float32) for d in dcp])
    live = np.zeros((out_pair.shape[1], H), bool)
    live[:tokens] = True
    reports = {}
    for r in range(D):
        gate = qgate[r].reshape(len(qgate[r]), H, 2 * DH)[..., DH:]
        got = qsa_rpa.dcp_combine(out_pair, lse_pair, gate, rank_operand(r))
        want = np.asarray(rep[r][1], np.float32).reshape(-1, H, DH)
        reports[r] = check_gated(got, want, live, what=f"compressed DCP rank {r}")
    return reports


@pytest.mark.parametrize("case", sorted(OP_CASES))
def test_compressed_dcp_matches_replicated(
    interpret,
    rpa_stand_in,
    monkeypatch,
    partial_kernels,  # noqa: F811
    case,  # noqa: F811
):
    monkeypatch.setattr(pooled_qsa, "select_blocks", stub_select_dcp)
    if not ON_TPU:
        monkeypatch.setattr(dcp_select, "_sc_topk", lax_topk)
    print(case, check_compressed(**OP_CASES[case]))


@pytest.mark.parametrize("padded_over_context", [False, True])
@pytest.mark.parametrize("local_merge", [False, True])
def test_compressed_dcp_rows_matches_replicated(
    interpret,
    rpa_stand_in,
    monkeypatch,
    partial_kernels,  # noqa: F811
    padded_over_context,
    local_merge,
):
    """MTP draft rows step under compressed DCP matches single-rank rows step."""
    monkeypatch.setattr(pooled_qsa, "select_blocks", stub_select_dcp)
    if not ON_TPU:
        monkeypatch.setattr(dcp_select, "_sc_topk", lax_topk)
    query_lens = [3, 2, 4]
    contexts = [10, 62, 70]
    layout, full, keep, qgate, s, m, seq, starts = make_step(7, query_lens, contexts)
    last_rows = [int(starts[i + 1]) - 1 for i in range(len(query_lens))]
    rows_list = (
        [*last_rows, -1, 0, -1]
        if padded_over_context
        else [last_rows[2], -1, last_rows[0]]
    )
    rows = jnp.asarray(rows_list, dtype=jnp.int32)
    opts = dict(
        compress_ratio=RATIO,
        token_topk=TOPK,
        norm_eps=1e-6,
        rotary_dim=ROTARY,
        k_scale=K_SCALE,
        v_scale=V_SCALE,
        main_slot=0,
        max_query_len=4,
    )
    rep = [
        pooled_qsa.pooled_qsa_rows_step(
            *_args(qgate[r], s, full, m, layout.full_table), rows, **opts
        )
        for r in range(D)
    ]
    pair_qgate = jnp.concatenate(qgate, axis=1)
    selects = []
    for r in range(D):
        pool = poison_tail_rows(
            project_rank_pool(raw(full), layout, r, keep_pages=keep), layout, r, seq
        )
        selects.append(
            pooled_qsa.pooled_qsa_compressed_dcp_select_rows_step(
                *_args(pair_qgate, s, from_raw(pool), m, layout.dcp_table),
                rows,
                rank_operand(r),
                dcp_size=D,
                **opts,
            )
        )
    vals_pair = jnp.stack([x[6] for x in selects])
    pos_pair = jnp.stack([x[7] for x in selects])
    expected_q = len(qgate[0]) if padded_over_context else len(rows_list)
    assert vals_pair.shape[:2] == (D, expected_q)
    dcp = []
    for r in range(D):
        pool, q, gate, lengths, req, st, _, _ = selects[r]
        dcp.append(
            pooled_qsa.pooled_qsa_compressed_dcp_attend_rows_step(
                q,
                gate,
                lengths,
                req,
                st,
                jnp.asarray(layout.dcp_table),
                m["context"],
                pool,
                vals_pair,
                pos_pair,
                rows,
                rank_operand(r),
                kv_heads=1,
                compress_ratio=RATIO,
                token_topk=TOPK,
                dcp_size=D,
                k_scale=K_SCALE,
                v_scale=V_SCALE,
                main_slot=0,
                max_query_len=4,
                local_merge=local_merge,
            )
        )
    keep_mask = np.asarray(rows_list) >= 0
    if not local_merge:
        for r in range(D):
            got = np.sort(np.asarray(dcp[r][3]), axis=1)
            want = np.sort(np.asarray(rep[r][2]), axis=1)
            np.testing.assert_array_equal(got, want)
    out_pair = jnp.stack([jnp.asarray(d[1], jnp.float32) for d in dcp])
    lse_pair = jnp.stack([jnp.asarray(d[2], jnp.float32) for d in dcp])
    live = np.broadcast_to(keep_mask[:, None], (len(rows_list), H)).copy()
    picked = np.maximum(np.asarray(rows_list), 0)
    for r in range(D):
        gate = qgate[r][picked].reshape(len(rows_list), H, 2 * DH)[..., DH:]
        got = qsa_rpa.dcp_combine(out_pair, lse_pair, gate, rank_operand(r))
        want = np.asarray(rep[r][1], np.float32).reshape(-1, H, DH)
        check_gated(got, want, live, what=f"compressed DCP rows rank {r}")
        np.testing.assert_array_equal(np.asarray(got)[~keep_mask], 0.0)


UNION_TILE = "640"  # the served VLLM_TPU_QSA_DECODE_RPA_UNION
LOOP_SLOTS = 64


def _union_stand_in(taken, kv_heads=1):
    """``qsa_rpa.union_decode_attention`` by its coverage contract: the first
    ``union_request_slots`` requests attended per row, rows past them 0 and
    -inf (the kernel itself needs the served 512-token decode layout and
    2048-token budget). Appends to ``taken`` each time the branch runs."""

    def union(
        q,
        blocks,
        lengths,
        table,
        cache,
        starts,
        *,
        ratio,
        k_scale,
        v_scale,
        kv_head_offset,
        max_query_len,
        dcp,
        **_,
    ):
        covered = qsa_rpa.union_request_slots(len(q), len(starts) - 1, max_query_len)
        own_list = len(dcp) > 3 and bool(dcp[3])
        out, lse, _ = qsa_rpa.decode_attention(
            q,
            q,
            blocks,
            lengths,
            table,
            cache,
            kv_heads=kv_heads,
            ratio=ratio,
            k_scale=k_scale,
            v_scale=v_scale,
            **({"kv_head_offset": kv_head_offset} if kv_head_offset else {}),
            dcp=dcp,
            return_lse=True,
            ascending=not own_list,
            read_only=True,
        )
        attended = jnp.arange(len(q)) < starts[min(covered, len(starts) - 1)]
        jax.debug.callback(lambda: taken.append(1))
        return (
            jnp.where(attended[:, None, None], out.astype(jnp.float32), 0),
            jnp.where(attended[:, None], lse.astype(jnp.float32), -jnp.inf),
            cache,
        )

    return union


def _loop_step_under_union(monkeypatch, live, local_merge):
    """An MTP draft fused-loop step: ``LOOP_SLOTS`` request slots, the first
    ``live`` holding one query row each (eagle3's loop ``query_start_loc``),
    at the draft's ``max_query_len`` (K + 1 = 4), through the target's attend
    step (``union=True``) under VLLM_TPU_QSA_DECODE_RPA_UNION. Returns the
    gated output and the replicated one per rank, the live row count and the
    union branch's runs."""
    monkeypatch.setattr(pooled_qsa, "select_blocks", stub_select_dcp)
    if not ON_TPU:
        monkeypatch.setattr(dcp_select, "_sc_topk", lax_topk)
    query_lens = [1] * live + [0] * (LOOP_SLOTS - live)
    contexts = [300 + (37 * i) % 800 for i in range(LOOP_SLOTS)]
    layout, full, keep, qgate, s, m, seq, starts = make_step(5, query_lens, contexts)
    opts = dict(
        compress_ratio=RATIO,
        token_topk=TOPK,
        norm_eps=1e-6,
        rotary_dim=ROTARY,
        k_scale=K_SCALE,
        v_scale=V_SCALE,
        main_slot=0,
        max_query_len=4,
    )
    rep = [
        pooled_qsa.pooled_qsa_step(
            *_args(qgate[r], s, full, m, layout.full_table), **opts
        )
        for r in range(D)
    ]
    taken = []
    monkeypatch.setenv("VLLM_TPU_QSA_DECODE_RPA_UNION", UNION_TILE)
    # The harness pool is not the served decode layout; the route's own
    # coverage check is what is under test.
    monkeypatch.setattr(
        qsa_rpa, "union_decode_applies", lambda cache, *, dcp, **_: dcp is not None
    )
    monkeypatch.setattr(qsa_rpa, "union_decode_attention", _union_stand_in(taken))
    pair_qgate = jnp.concatenate(qgate, axis=1)
    selects = []
    for r in range(D):
        pool = poison_tail_rows(
            project_rank_pool(raw(full), layout, r, keep_pages=keep), layout, r, seq
        )
        selects.append(
            pooled_qsa.pooled_qsa_compressed_dcp_select_step(
                *_args(pair_qgate, s, from_raw(pool), m, layout.dcp_table),
                rank_operand(r),
                dcp_size=D,
                **opts,
            )
        )
    vals_pair = jnp.stack([x[6] for x in selects])
    pos_pair = jnp.stack([x[7] for x in selects])
    dcp = []
    for r in range(D):
        pool, q, gate, lengths, req, st, _, _ = selects[r]
        dcp.append(
            pooled_qsa.pooled_qsa_compressed_dcp_attend_step(
                q,
                gate,
                lengths,
                req,
                st,
                jnp.asarray(layout.dcp_table),
                m["context"],
                pool,
                vals_pair,
                pos_pair,
                rank_operand(r),
                kv_heads=1,
                compress_ratio=RATIO,
                token_topk=TOPK,
                dcp_size=D,
                k_scale=K_SCALE,
                v_scale=V_SCALE,
                main_slot=0,
                max_query_len=4,
                local_merge=local_merge,
            )
        )
    jax.effects_barrier()
    out_pair = jnp.stack([jnp.asarray(d[1], jnp.float32) for d in dcp])
    lse_pair = jnp.stack([jnp.asarray(d[2], jnp.float32) for d in dcp])
    got, want = [], []
    for r in range(D):
        gate = qgate[r].reshape(len(qgate[r]), H, 2 * DH)[..., DH:]
        got.append(
            np.asarray(qsa_rpa.dcp_combine(out_pair, lse_pair, gate, rank_operand(r)))
        )
        want.append(np.asarray(rep[r][1], np.float32).reshape(-1, H, DH))
    return got, want, int(starts[-1]), len(taken)


def _check_rows(got, want, first, end, what):
    rows = slice(first, end)
    check_gated(got[rows], want[rows], np.ones((end - first, H), bool), what=what)


@pytest.mark.parametrize("local_merge", [False, True])
@pytest.mark.parametrize("live", [64, 40, 32])
def test_compressed_dcp_attend_covers_draft_loop_steps_under_union(
    interpret, rpa_stand_in, monkeypatch, live, local_merge
):
    """The MTP draft's fused-loop steps (one row a request, shared selection
    off) take the target's attend step, which asks for the union route. At 64
    request slots the union covers ``union_request_slots(64, 64, 4)`` = 32;
    ``qsa_attention`` takes it only when no live request sits past them, so
    requests 32..63 (checked first) are attended at 40 and 64 live through the
    per-row path, and all 32 at 32 live through the union."""
    assert qsa_rpa.union_request_slots(LOOP_SLOTS, LOOP_SLOTS, 4) == 32
    got, want, rows, union_runs = _loop_step_under_union(monkeypatch, live, local_merge)
    for r in range(D):
        if rows > 32:
            _check_rows(got[r], want[r], 32, rows, f"rank {r} requests 32..{rows - 1}")
        live_rows = np.zeros((len(got[r]), H), bool)
        live_rows[:rows] = True
        check_gated(got[r], want[r], live_rows, what=f"rank {r} all requests")
    assert union_runs == (2 if live <= 32 else 0), union_runs


def test_union_route_without_its_coverage_check_misses_requests_past_32(
    interpret, rpa_stand_in, monkeypatch
):
    """Control: with the route's coverage check off (``qsa_rpa._UNION_ROUTE``,
    the bench switch) the 64-live loop step takes the union and requests 32..63
    are not attended."""
    monkeypatch.setattr(qsa_rpa, "_UNION_ROUTE", False)
    got, want, rows, union_runs = _loop_step_under_union(monkeypatch, 64, False)
    assert rows == 64 and union_runs == 2
    for r in range(D):
        _check_rows(got[r], want[r], 0, 32, f"rank {r} requests 0..31")
        with pytest.raises(AssertionError):
            _check_rows(got[r], want[r], 32, 64, f"rank {r} requests 32..63")
