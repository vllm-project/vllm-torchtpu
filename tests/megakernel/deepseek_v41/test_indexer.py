# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Checks of the indexer phase against its JAX reference (interpret mode on
CPU, compiled on TPU).

Queries and weights must match the reference exactly. Scores are checked
with a tolerance: the MXU's FP8 logit sums differ from XLA's (on TPU) and
can flip a per-head BF16 rounding. The selection is then checked exactly
against the reference top-k of the kernel's own scores.
"""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.megakernel.deepseek_v41.kernels import indexer as ix
from vllm_torchtpu.megakernel.deepseek_v41.kernels import topk

from . import indexer_cases
from .helpers import interpret_params
from .references import indexer as indexer_ref

HIDDEN, Q_RANK = 512, 256


def _spec(**kw):
    base = dict(
        rows=8,
        rows_per_request=1,
        ratio=2,
        kind="dense",
        max_records=16384,
        page_slots=16,
        # Small loop steps keep the interpret-mode runs short (default 4096).
        chunk_keys=1024,
        hidden=HIDDEN,
        q_rank=Q_RANK,
    )
    base.update(kw)
    return ix.IndexerSpec(**base)


def _positions(spec, rng, low, high):
    positions = np.full(spec.rows, -1, np.int32)
    for b in range(spec.requests):
        start = int(rng.integers(low, high))
        for i in range(spec.rows_per_request):
            positions[b * spec.rows_per_request + i] = start + i
    return positions


def _run(spec, case, extra=()):
    call = ix.indexer_call(spec, 1, debug=True, interpret=interpret_params())
    dense = dataclasses.replace(spec.wq_b_spec(), k=Q_RANK)
    return call(
        jnp.array([1], jnp.int32), *indexer_cases.case_args(spec, case, dense), *extra
    )


def _kernel_scores(spec, out):
    groups = indexer_cases.span_layout(spec, out["scores"])
    flat = np.concatenate(
        [
            np.asarray(topk.from_group_layout(groups[g : g + 1], 8))
            for g in range(spec.groups)
        ]
    ).view(np.float32)
    rpg, rpr = spec.requests_per_group, spec.rows_per_request
    scores = np.full((spec.rows, flat.shape[1]), -np.inf, np.float32)
    for g in range(spec.groups):
        for i in range(rpg * rpr):
            t = g * rpg * rpr + i
            if t < spec.requests * rpr:
                scores[t] = flat[g * 8 + i]
    return scores


def _check(spec, case, out, want_scores):
    q8, w = indexer_ref.reference_query(
        jnp.asarray(case["qr"]),
        case["wq_b"][0],
        case["wq_b_scale"][0],
        jnp.asarray(case["x"]),
        case["weights_proj"][0],
        case["rope"],
    )
    live = case["owners"] >= 0
    got_q8 = np.asarray(out["q8"]).reshape(spec.rows, 32, 128)
    np.testing.assert_array_equal(got_q8[live], np.asarray(q8)[live])
    np.testing.assert_array_equal(
        np.asarray(out["weights"])[live, :32], np.asarray(w)[live]
    )
    got = _kernel_scores(spec, out)
    visible = case["visible"]
    cols = np.arange(spec.max_records)[None, :] < visible[:, None]
    finite = cols & np.isfinite(want_scores)
    scale = np.abs(want_scores[finite]).max()
    err = np.abs(got[finite] - want_scores[finite])
    # On TPU the FP8 MXU logit sums differ from XLA's FP32 einsum by ~1e-4
    # relative (the stock scorer's logits are the MXU ones, bit for bit).
    assert err.max() <= 2e-2 * scale, err.max() / scale
    assert (err > 5e-3 * scale).mean() < 0.02
    np.testing.assert_array_equal(
        np.isfinite(got[cols]), np.isfinite(want_scores[cols])
    )
    if visible.max() > ix.TOPK:
        np.testing.assert_array_equal(
            np.asarray(out["ids"]),
            indexer_ref.reference_topk(np.where(cols, got, -np.inf), visible, ix.TOPK),
        )
    return got


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "rows_per_request,ratio,page_size",
    [(1, 2, 128), (6, 2, 128), (1, 1, 256), (6, 1, 128)],
)
def test_dense_matches_reference(rows_per_request, ratio, page_size):
    rng = np.random.default_rng(rows_per_request * 10 + ratio)
    rows = 8 if rows_per_request == 1 else 16
    spec = _spec(
        rows=rows, rows_per_request=rows_per_request, ratio=ratio, page_size=page_size
    )
    case = indexer_cases.synthetic_case(
        spec, _positions(spec, rng, 1500, 5000), hidden=HIDDEN, q_rank=Q_RANK, seed=3
    )
    out = _run(spec, case)
    scores, _, _ = indexer_cases.reference_case(spec, case)
    _check(spec, case, out, scores)


@pytest.mark.cpu_test
def test_short_context_selects_all():
    rng = np.random.default_rng(0)
    spec = _spec()
    case = indexer_cases.synthetic_case(
        spec, _positions(spec, rng, 10, 1000), hidden=HIDDEN, q_rank=Q_RANK
    )
    got = np.asarray(_run(spec, case)["ids"])
    _, want, _ = indexer_cases.reference_case(spec, case)
    np.testing.assert_array_equal(got, want)


@pytest.mark.cpu_test
@pytest.mark.parametrize("kind", ["dense", "publish"])
def test_live_requests_skip_padding_groups(kind):
    """A step of one verify request padded to 16 rows: the padding group is
    not scored, and every row's ids (and the consumers' ids) are unchanged."""
    rng = np.random.default_rng(6)
    ratio = 2 if kind == "dense" else 1
    spec = _spec(
        rows=16,
        rows_per_request=6,
        ratio=ratio,
        kind=kind,
        max_records=32768 if kind == "publish" else 16384,
    )
    positions = np.full(spec.rows, -1, np.int32)
    low = 17000 if kind == "publish" else 3000
    start = int(rng.integers(low, 30000))
    positions[:6] = start + np.arange(6)
    case = indexer_cases.synthetic_case(
        spec, positions, hidden=HIDDEN, q_rank=Q_RANK, seed=8
    )
    live = dataclasses.replace(spec, live_requests=1)
    assert (spec.groups, live.groups) == (2, 1)
    out, got = _run(spec, case), _run(live, case)
    np.testing.assert_array_equal(np.asarray(got["ids"]), np.asarray(out["ids"]))
    assert (np.asarray(got["ids"])[6:] == -1).all()
    if kind == "publish":
        consumer = dataclasses.replace(spec, kind="consume")
        want = _run(consumer, case, (out["mask"],))["ids"]
        live_consumer = dataclasses.replace(live, kind="consume")
        mine = _run(live_consumer, case, (got["mask"],))["ids"]
        np.testing.assert_array_equal(np.asarray(mine), np.asarray(want))


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "kind,rows_per_request,piece_records",
    [("dense", 6, 0), ("dense", 1, 16384), ("publish", 6, 16384)],
)
def test_page_tables_filled_once(kind, rows_per_request, piece_records):
    """Later calls of a step reuse the page tables the first call filled, and
    select what calls that fill their own (one group's) tables select."""
    rng = np.random.default_rng(12)
    ratio = 2 if kind == "dense" else 1
    spec = _spec(
        rows=16,
        rows_per_request=rows_per_request,
        ratio=ratio,
        kind=kind,
        max_records=49152,
        page_size=128 if ratio == 2 else 256,
        piece_records=piece_records,
    )
    low = 17000 if kind == "publish" else 3000
    case = indexer_cases.synthetic_case(
        spec, _positions(spec, rng, low, 48000), hidden=HIDDEN, q_rank=Q_RANK, seed=4
    )
    dense = dataclasses.replace(spec.wq_b_spec(), k=Q_RANK)
    args = indexer_cases.case_args(spec, case, dense)
    kept = dataclasses.replace(spec, step_tables=True)
    once = ix.indexer_call(kept, 1, interpret=interpret_params(), fill_once=True)
    every = ix.indexer_call(spec, 1, interpret=interpret_params())
    want = every(jnp.array([1], jnp.int32), *args)
    for count in (1, 2):
        got = once(jnp.array([count], jnp.int32), *args)
        np.testing.assert_array_equal(np.asarray(got["ids"]), np.asarray(want["ids"]))
        if kind == "publish":
            for a, b in zip(
                _written_mask(spec, np.asarray(got["mask"]), case["visible"]),
                _written_mask(spec, np.asarray(want["mask"]), case["visible"]),
            ):
                np.testing.assert_array_equal(a, b)


@pytest.mark.cpu_test
def test_publish_and_consume():
    rng = np.random.default_rng(1)
    # Ratio 1 with more than 2048 blocks of 8: contexts above 16384 records.
    spec = _spec(
        ratio=1, kind="publish", max_records=32768, page_size=256, emit_candidates=True
    )
    positions = _positions(spec, rng, 17000, 30000)
    case = indexer_cases.synthetic_case(
        spec, positions, hidden=HIDDEN, q_rank=Q_RANK, seed=5
    )
    out = _run(spec, case)
    scores, _, _ = indexer_cases.reference_case(spec, case)
    got = _check(spec, case, out, scores)
    candidates = np.asarray(out["candidates"])
    np.testing.assert_array_equal(
        candidates, indexer_ref.reference_blocks(got, case["visible"])
    )
    consumer = dataclasses.replace(spec, kind="consume", emit_candidates=False)
    case2 = dict(case, wq_b=case["wq_b"] * 0.5)
    out2 = _run(consumer, case2, (out["mask"],))
    scores2, _, _ = indexer_cases.reference_case(consumer, case2, candidates)
    _check(consumer, case2, out2, scores2)
    # The mask-only publication (no candidate ids) gives the same consumers.
    lean = dataclasses.replace(spec, emit_candidates=False)
    out3 = _run(consumer, case2, (_run(lean, case)["mask"],))
    np.testing.assert_array_equal(np.asarray(out3["ids"]), np.asarray(out2["ids"]))


@pytest.mark.cpu_test
def test_candidates_cover_short_contexts():
    # At most 2048 visible blocks: every visible block is a candidate.
    rng = np.random.default_rng(2)
    spec = _spec(ratio=1, kind="publish", max_records=16384, emit_candidates=True)
    case = indexer_cases.synthetic_case(
        spec, _positions(spec, rng, 3000, 9000), hidden=HIDDEN, q_rank=Q_RANK, seed=7
    )
    out = _run(spec, case)
    blocks = -(-case["visible"] // 8)
    want = np.where(
        np.arange(ix.CAND_BLOCKS)[None, :] < blocks[:, None],
        np.arange(ix.CAND_BLOCKS)[None, :],
        -1,
    )
    np.testing.assert_array_equal(np.asarray(out["candidates"]), want)
    consumer = dataclasses.replace(spec, kind="consume", emit_candidates=False)
    out2 = _run(consumer, case, (out["mask"],))
    scores, _, _ = indexer_cases.reference_case(consumer, case)
    _check(consumer, case, out2, scores)


@pytest.mark.cpu_test
@pytest.mark.parametrize("owned_inputs", [False, True])
@pytest.mark.parametrize("rows_per_request,step_requests,rank", [(1, 16, 3), (6, 8, 5)])
def test_attention_dp_owner_rows(rows_per_request, step_requests, rank, owned_inputs):
    """A rank scores only its requests' rows (b % 8 == rank) from the step's
    inputs (or, full DP, from its owned rows only) and keeps the selections
    local."""
    rng = np.random.default_rng(rank)
    full = _spec(
        rows=-(-step_requests * rows_per_request // 8) * 8,
        rows_per_request=rows_per_request,
    )
    case = indexer_cases.synthetic_case(
        full, _positions(full, rng, 1500, 5000), hidden=HIDDEN, q_rank=Q_RANK, seed=11
    )
    scores, _, _ = indexer_cases.reference_case(full, case)
    ids = ix.IndexerSpec.owner_rows(step_requests, rows_per_request, rank)
    dp = dataclasses.replace(
        full,
        mode="dp",
        rows=-(-len(ids) // 8) * 8,
        step_rows=full.rows,
        owned_inputs=owned_inputs,
    )
    inputs = case
    if owned_inputs:
        mine = list(ids)

        def owned(a):
            out = np.zeros((dp.rows, *a.shape[1:]), a.dtype)
            out[: len(mine)] = a[mine]
            return out

        keys = np.zeros((case["new_keys"].shape[0], ix.LANES), np.int32)
        keys[:, : len(mine)] = case["new_keys"][:, mine]
        inputs = dict(
            case,
            qr=owned(case["qr"]),
            x=owned(case["x"]),
            rope=owned(case["rope"]),
            new_keys=keys,
        )
    call = ix.indexer_call(dp, 1, debug=True, interpret=interpret_params(), rank=rank)
    dense = dataclasses.replace(full.wq_b_spec(), k=Q_RANK)
    out = call(jnp.array([1], jnp.int32), *indexer_cases.case_args(full, inputs, dense))
    local = _kernel_scores(dp, out)[: len(ids)]
    want = scores[list(ids)]
    visible = case["visible"][list(ids)]
    cols = np.arange(dp.max_records)[None, :] < visible[:, None]
    scale = np.abs(want[cols]).max()
    assert np.abs(local[cols] - want[cols]).max() <= 2e-2 * scale
    np.testing.assert_array_equal(
        np.asarray(out["ids"])[: len(ids)],
        indexer_ref.reference_topk(np.where(cols, local, -np.inf), visible, ix.TOPK),
    )


@pytest.mark.multichip
@pytest.mark.parametrize("mode", ["rows", "dcp"])
@pytest.mark.parametrize("kind,rows_per_request", [("dense", 1), ("publish", 6)])
def test_modes_match_replicated(mode, kind, rows_per_request):
    """Row split and DCP8 give every rank the replicated ids, bit for bit."""
    from jax.sharding import Mesh

    if jax.devices()[0].platform != "tpu" or jax.device_count() < 8:
        pytest.skip("the rows / dcp all-gathers need the host's 8 TensorCores")

    mesh = Mesh(np.array(sorted(jax.devices(), key=lambda d: d.id)), ("x",))
    rng = np.random.default_rng(4)
    rows = 8 if rows_per_request == 1 else 16
    ratio = 2 if kind == "dense" else 1
    spec = _spec(
        rows=rows,
        rows_per_request=rows_per_request,
        ratio=ratio,
        kind=kind,
        max_records=32768 if kind == "publish" else 16384,
        page_slots=128,
    )
    low, high = (17000, 30000) if kind == "publish" else (3000, 30000)
    case = indexer_cases.synthetic_case(
        spec, _positions(spec, rng, low, high), hidden=HIDDEN, q_rank=Q_RANK, seed=9
    )
    dense = dataclasses.replace(spec.wq_b_spec(), k=Q_RANK)
    args = indexer_cases.case_args(spec, case, dense)
    want = np.asarray(ix.indexer_call(spec, 1)(jnp.array([1], jnp.int32), *args)["ids"])
    if mode == "rows":
        owned = ix.IndexerSpec.owner_rows(spec.requests, rows_per_request, 0)
        other = dataclasses.replace(
            spec, mode="rows", rows=-(-len(owned) // 8) * 8, step_rows=spec.rows
        )
    else:
        other = dataclasses.replace(spec, mode="dcp")
    got = np.asarray(
        ix.indexer_call(other, 1, mesh=mesh)(jnp.array([1], jnp.int32), *args)["ids"]
    )
    for r in range(8):
        np.testing.assert_array_equal(got[r], want)


@pytest.mark.multichip
@pytest.mark.parametrize("rows,ties", [(48, False), (32, True)])
def test_dcp_owner_merges_give_owner_rows(rows, ties):
    """dcp with owner merges (attention DP): each rank's ids are its own
    requests' rows of the replicated ids, in owner order, bit for bit (ties
    included: every page a copy of the first), at layer 20 and at a consumer
    of its mask."""
    from jax.sharding import Mesh

    if jax.devices()[0].platform != "tpu" or jax.device_count() < 8:
        pytest.skip("the dcp all-to-all and all-gathers need the host's 8 TensorCores")

    mesh = Mesh(np.array(sorted(jax.devices(), key=lambda d: d.id)), ("x",))
    rng = np.random.default_rng(5)
    spec = _spec(
        rows=rows,
        rows_per_request=6,
        ratio=1,
        kind="publish",
        max_records=32768,
        page_slots=128,
    )
    case = indexer_cases.synthetic_case(
        spec, _positions(spec, rng, 17000, 30000), hidden=HIDDEN, q_rank=Q_RANK, seed=7
    )
    if ties:
        page = case["pool"][: spec.page_rows]
        case["pool"] = np.tile(page, (len(case["pool"]) // spec.page_rows, 1))
    dense = dataclasses.replace(spec.wq_b_spec(), k=Q_RANK)
    one = jnp.array([1], jnp.int32)

    def run(s, *extra):
        args = indexer_cases.case_args(s, case, dense)
        return ix.indexer_call(s, 1, mesh=mesh)(one, *args, *extra)

    def owner_view(ids):
        """Each rank's owner-order rows of step-order ids (-1 elsewhere)."""
        out = np.full((8, -(-spec.groups // 8) * 8, ix.TOPK), -1, np.int32)
        for b in range(spec.requests):
            r, first = b % 8, b // 8 * 6
            out[r, first : first + 6] = ids[b * 6 : (b + 1) * 6]
        return out

    want = np.asarray(
        ix.indexer_call(spec, 1)(one, *indexer_cases.case_args(spec, case, dense))[
            "ids"
        ]
    )
    dcp = dataclasses.replace(spec, mode="dcp")
    owner = dataclasses.replace(dcp, owner_ids=True)
    got, plain = run(owner), run(dcp)
    np.testing.assert_array_equal(np.asarray(got["ids"]), owner_view(want))
    # Consumers of each rank's layer-20 mask (a second query weight).
    case["wq_b"] = case["wq_b"] * 0.5
    consume = dataclasses.replace(dcp, kind="consume")
    want2 = np.asarray(run(consume, plain["mask"])["ids"])
    got2 = run(dataclasses.replace(consume, owner_ids=True), got["mask"])
    for r in range(8):
        np.testing.assert_array_equal(want2[r], want2[0])
    np.testing.assert_array_equal(np.asarray(got2["ids"]), owner_view(want2[0]))


@pytest.mark.multichip
@pytest.mark.parametrize(
    "span,owner,piece_records,ties",
    [
        (2, True, 0, False),
        (2, False, 0, True),
        (4, True, 16384, False),
        (2, True, 16384, True),
    ],
)
def test_dcp_teams_match_replicated(span, owner, piece_records, ties):
    """dcp with teams of ``span`` ranks per request (5 requests: a team
    scores two groups) gives the replicated ids bit for bit (owner merges:
    each rank its own requests' rows), at layer 20 and at a consumer of its
    mask, whole spans or in pieces, ties included."""
    from jax.sharding import Mesh

    if jax.devices()[0].platform != "tpu" or jax.device_count() < 8:
        pytest.skip("the dcp all-to-all and all-gathers need the host's 8 TensorCores")

    mesh = Mesh(np.array(sorted(jax.devices(), key=lambda d: d.id)), ("x",))
    rng = np.random.default_rng(8)
    spec = _spec(
        rows=32,
        rows_per_request=6,
        ratio=1,
        kind="publish",
        max_records=65536 if piece_records else 32768,
        page_slots=128,
    )
    high = 60000 if piece_records else 30000
    case = indexer_cases.synthetic_case(
        spec, _positions(spec, rng, 17000, high), hidden=HIDDEN, q_rank=Q_RANK, seed=11
    )
    if ties:
        page = case["pool"][: spec.page_rows]
        case["pool"] = np.tile(page, (len(case["pool"]) // spec.page_rows, 1))
    dense = dataclasses.replace(spec.wq_b_spec(), k=Q_RANK)
    one = jnp.array([1], jnp.int32)

    def run(s, *extra):
        args = indexer_cases.case_args(s, case, dense)
        return ix.indexer_call(s, 1, mesh=mesh)(one, *args, *extra)

    def view(ids):
        """Every rank's rows of step-order ids (owner merges: its own)."""
        if not owner:
            return np.broadcast_to(ids, (8, *ids.shape))
        out = np.full((8, -(-spec.groups // 8) * 8, ix.TOPK), -1, np.int32)
        for b in range(spec.requests):
            r, first = b % 8, b // 8 * 6
            out[r, first : first + 6] = ids[b * 6 : (b + 1) * 6]
        return out

    replicated = ix.indexer_call(spec, 1)(
        one, *indexer_cases.case_args(spec, case, dense)
    )
    want = np.asarray(replicated["ids"])
    team = dataclasses.replace(
        spec, mode="dcp", dcp_span=span, owner_ids=owner, piece_records=piece_records
    )
    assert team.teams == 8 // span
    assert team.team_groups == -(-spec.groups // team.teams)
    got = run(team)
    np.testing.assert_array_equal(np.asarray(got["ids"]), view(want))
    case["wq_b"] = case["wq_b"] * 0.5
    consume = dataclasses.replace(spec, kind="consume")
    want2 = np.asarray(
        ix.indexer_call(consume, 1)(
            one, *indexer_cases.case_args(consume, case, dense), replicated["mask"]
        )["ids"]
    )
    got2 = run(dataclasses.replace(team, kind="consume"), got["mask"])
    np.testing.assert_array_equal(np.asarray(got2["ids"]), view(want2))


def _written_mask(spec, mask, visible):
    """Each group's mask over its visible blocks' 128-column windows (in the
    span's records; the rest of the buffer is never read)."""
    out = []
    span = spec.requests_per_group * spec.rows_per_request
    mask = indexer_cases.span_layout(spec, mask)
    for g in range(mask.shape[0]):
        ends = -(-visible[g * span : (g + 1) * span] // ix.CAND_BLOCK) * ix.CAND_BLOCK
        windows = -(-int(ends.max(initial=0)) // ix.LANES)
        out.append(np.asarray(mask[g, : windows * 8]))
    return out


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "kind,rows_per_request,max_records,low,high,ties",
    [
        ("dense", 1, 49152, 3000, 98000, False),
        ("dense", 6, 32768, 20000, 64000, True),
        ("publish", 1, 49152, 9000, 48000, False),
        ("publish", 6, 32768, 17000, 32000, True),
    ],
)
def test_pieces_match_whole_span(kind, rows_per_request, max_records, low, high, ties):
    """A span scored in 16384-column pieces gives the whole span's scores,
    ids, layer-20 candidates and mask, and its consumers' ids, bit for bit."""
    rng = np.random.default_rng(6)
    ratio = 2 if kind == "dense" else 1
    whole = _spec(
        rows=8 if rows_per_request == 1 else 16,
        rows_per_request=rows_per_request,
        ratio=ratio,
        kind=kind,
        max_records=max_records,
        page_size=128 if ratio == 2 else 256,
        emit_candidates=kind == "publish",
    )
    pieces = dataclasses.replace(whole, piece_records=16384)
    assert pieces.pieces == -(-max_records // pieces.piece_span)
    case = indexer_cases.synthetic_case(
        whole, _positions(whole, rng, low, high), hidden=HIDDEN, q_rank=Q_RANK, seed=3
    )
    if ties:  # every page a copy of the first: equal scores in every piece
        page = case["pool"][: whole.page_rows]
        case["pool"] = np.tile(page, (len(case["pool"]) // whole.page_rows, 1))
    want, got = _run(whole, case), _run(pieces, case)
    cols = np.arange(max_records)[None, :] < case["visible"][:, None]
    np.testing.assert_array_equal(
        _kernel_scores(pieces, got)[:, :max_records][cols],
        _kernel_scores(whole, want)[cols],
    )
    np.testing.assert_array_equal(np.asarray(got["ids"]), np.asarray(want["ids"]))
    if kind != "publish":
        return
    np.testing.assert_array_equal(
        np.asarray(got["candidates"]), np.asarray(want["candidates"])
    )
    for a, b in zip(
        _written_mask(pieces, np.asarray(got["mask"]), case["visible"]),
        _written_mask(whole, np.asarray(want["mask"]), case["visible"]),
    ):
        np.testing.assert_array_equal(a, b)
    consume = dataclasses.replace(whole, kind="consume", emit_candidates=False)
    case2 = dict(case, wq_b=case["wq_b"] * 0.5)
    want2 = _run(consume, case2, (want["mask"],))
    got2 = _run(
        dataclasses.replace(consume, piece_records=16384), case2, (got["mask"],)
    )
    np.testing.assert_array_equal(np.asarray(got2["ids"]), np.asarray(want2["ids"]))
