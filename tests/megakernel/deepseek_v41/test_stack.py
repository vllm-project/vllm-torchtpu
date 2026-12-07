# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU checks of the decode stack's plan and layer tables, and an
interpret-mode check of the commit kernel against the reference cache writers."""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.megakernel.deepseek_v41.kernels import caches, commit, engram, stack
from vllm_torchtpu.megakernel.deepseek_v41.kernels.config import Config

from .helpers import interpret_params


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "rows, group",
    [(1, 1), (2, 1), (4, 1), (8, 1), (16, 1), (32, 1), (64, 1)]
    + [(6, 6), (12, 6), (24, 6), (48, 6), (96, 6)],
)
def test_vmem_plan_fits_the_budget(rows, group):
    plan = stack.vmem_plan(stack.StackSpec(rows=rows, group=group))
    assert plan["peak"] <= plan["budget"]


@pytest.mark.cpu_test
def test_layer_tables_match_the_model_roles():
    specs = Config().layer_specs
    for spec in specs:
        layer = spec.layer
        kind = stack.core_kind(layer)
        if spec.compress_ratio == 0:
            expected_kind = 0
        elif spec.runs_indexer:
            expected_kind = 1 if spec.compress_ratio == 2 else 3
        else:
            expected_kind = 2
        assert kind == expected_kind
        ratio, source = stack.CORE_KINDS[kind][:2]
        assert (ratio > 0) == (spec.compress_ratio > 0)
        if source == "pool" and ratio:  # the gathered core does not use the ratio
            assert ratio == spec.compress_ratio
        if spec.kv_source is not None:
            source = stack.COMPRESSOR_SOURCES[stack.kv_source_index(layer)]
            assert source == spec.kv_source
        assert (layer in stack.COMPRESSOR_SOURCES) == spec.owns_compressor
        assert (layer in stack.ENGRAM_LAYERS) == spec.engram
        expected = {0: "swa", 1: "r1", 2: "r2"}[spec.compress_ratio]
        assert stack.attention_kind(layer).startswith(expected)
        # A traced index gives the same tables.
        traced = jax.jit(lambda x: stack.core_kind(x))(jnp.int32(layer))
        assert int(traced) == kind


def _commit_case(starts=(8191, 300), group=1, layers=2, seed=0, swa_only=False):
    """Requests starting at ``starts``, ``group`` consecutive rows each."""
    rng = np.random.default_rng(seed)
    requests = len(starts)
    rows = requests * group
    padded = 16
    swa_columns, block_columns = 4, 40
    spec = commit.CommitSpec(
        rows=rows,
        padded=padded,
        layers=layers,
        group=group,
        swa_columns=swa_columns,
        block_columns=block_columns,
        swa_pages=1 + requests * swa_columns,
        record_pages=1 + 2 * requests,
        swa_only=swa_only,
    )
    positions = np.full(padded, -1, np.int32)
    positions[:rows] = (np.asarray(starts)[:, None] + np.arange(group)).reshape(-1)
    first = np.asarray(starts, np.int32)
    swa_first = (first // 64 - 1).astype(np.int32)
    swa_pages = (
        (1 + np.arange(requests)[:, None] * swa_columns + np.arange(swa_columns))
        .reshape(-1)
        .astype(np.int32)
    )
    blocks = np.zeros((requests, block_columns), np.int32)
    for b in range(requests):
        blocks[b, first[b] // 256] = 1 + 2 * b
        blocks[b, (first[b] + group - 1) // 256] = (
            1 + 2 * b + ((first[b] + group - 1) // 256 != first[b] // 256)
        )
    ring_pages = np.arange(requests, dtype=np.int32)
    pools = {}
    for name, (shape, dtype) in spec.pool_shapes().items():
        if dtype == jnp.int32:
            pools[name] = rng.integers(-(2**31), 2**31 - 1, shape, np.int64).astype(
                np.int32
            )
        else:
            pools[name] = rng.standard_normal(shape).astype(np.float32)
    hand = {}
    for name, (shape, dtype) in spec.handoff_shapes().items():
        if dtype == jnp.bfloat16:
            hand[name] = np.asarray(jnp.asarray(rng.standard_normal(shape), dtype))
        elif dtype == jnp.int32:
            hand[name] = rng.integers(-(2**31), 2**31 - 1, shape, np.int64).astype(
                np.int32
            )
        else:
            hand[name] = rng.standard_normal(shape).astype(np.float32)
    scalars = (positions, swa_pages, swa_first, blocks.reshape(-1), ring_pages)
    return spec, scalars, pools, hand


def _expected(spec, scalars, pools, hand):
    positions, swa_pages, swa_first, blocks, ring_pages = scalars
    blocks = blocks.reshape(spec.requests, spec.block_columns)
    out = {k: jnp.asarray(v) for k, v in pools.items()}
    t = spec.rows
    p = positions[:t]
    request = np.arange(t) // spec.group
    column = p // 64 - swa_first[request]
    pages = swa_pages.reshape(spec.requests, spec.swa_columns)[request, column]
    slots = jnp.asarray(pages * 64 + p % 64)
    out["swa"] = jnp.stack(
        [
            caches.write_swa(out["swa"][layer], slots, hand["swa_rows"][layer, :t])
            for layer in range(spec.layers)
        ]
    )
    if spec.swa_only:
        return out
    records, scales = np.array(out["records"]), np.array(out["scales"])
    keys = np.array(out["index_keys"])
    rings = np.array(out["rings"])
    for source, ratio in enumerate(commit.RATIOS):
        per_page = commit.BLOCK_TOKENS // ratio
        parts = per_page // commit.INDEX_PART
        for r in range(t):
            if p[r] % ratio != ratio - 1:
                continue
            record = p[r] // ratio
            page = blocks[request[r], record // per_page]
            col = record % per_page
            row = page * per_page + col
            records[source, row] = hand["records"][source, r]
            scales[source, row] = hand["record_scales"][source, r, 0]
            first = page * commit.KEY_PAGE_ROWS
            key_page = keys[source, first : first + 33 * parts]
            written = caches.write_index_keys(
                jnp.asarray(np.stack([np.zeros_like(key_page), key_page])),
                jnp.asarray([1]),
                jnp.asarray([col]),
                jnp.asarray(hand["index_keys"][source, r, None, :33]),
            )
            keys[source, first : first + 33 * parts] = np.asarray(written[1])
        if ratio == 2:
            for r in range(t):
                record = ring_pages[request[r]] * 8 + p[r] % 8
                rings[source, record * 8 : record * 8 + 8] = hand["ring_rows"][
                    source, r * 8 : r * 8 + 8
                ]
    out["records"], out["scales"] = records, scales
    out["index_keys"], out["rings"] = keys, rings
    return out


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "starts, group",
    [((8191, 300), 1), ((8190, 301), 6), ((1023, 4096), 6), ((8194, 8199), 6)],
)
@pytest.mark.parametrize("batched", [True, False])
def test_commit_writes_the_reference_caches(starts, group, batched):
    spec, scalars, pools, hand = _commit_case(starts, group)
    spec = dataclasses.replace(spec, batched=batched)
    call = commit.commit_kernel(spec, interpret=interpret_params())
    names = list(spec.pool_shapes())
    got = call(
        *(jnp.asarray(s) for s in scalars),
        *(jnp.asarray(pools[n]) for n in names),
        *(jnp.asarray(hand[n]) for n in spec.handoff_shapes()),
    )
    expected = _expected(spec, scalars, pools, hand)
    for name, value in zip(names, got):
        np.testing.assert_array_equal(
            np.asarray(value), np.asarray(expected[name]), name
        )


@pytest.mark.cpu_test
@pytest.mark.parametrize("starts", [(8190, 301), (1023, 4096)])
def test_swa_only_commit_writes_the_reference_rows(starts):
    """The DSpark draft's pools: SWA rows only, verify rows merged per pair."""
    spec, scalars, pools, hand = _commit_case(starts, 6, layers=3, swa_only=True)
    call = commit.commit_kernel(spec, interpret=interpret_params())
    names = list(spec.pool_shapes())
    assert names == ["swa"] and list(spec.handoff_shapes()) == ["swa_rows"]
    got = call(
        *(jnp.asarray(s) for s in scalars),
        *(jnp.asarray(pools[n]) for n in names),
        *(jnp.asarray(hand[n]) for n in spec.handoff_shapes()),
    )
    expected = _expected(spec, scalars, pools, hand)
    np.testing.assert_array_equal(np.asarray(got[0]), np.asarray(expected["swa"]))


def _bound_commit_case(starts, group, layers=2, seed=0, swa_only=False):
    """``_commit_case`` on a two-bank vLLM pool: every layer's SWA units
    drawn across both banks, records / keys in their own blocks."""
    rng = np.random.default_rng(seed)
    requests = len(starts)
    rows = requests * group
    padded = 16
    swa_columns, block_columns = 4, 40
    pool = stack.BoundPool(
        bank_rows=(16 * 1024, 16 * 1024),
        block_rows=1024,
        records=(256, 384, 512, 0),
        keys=(712, 752, 792, 640),
        rings=(0, 64, 128),
    )
    spec = commit.CommitSpec(
        rows=rows,
        padded=padded,
        layers=layers,
        group=group,
        swa_columns=swa_columns,
        block_columns=block_columns,
        swa_banks=pool.units,
        pool=pool,
        swa_only=swa_only,
    )
    positions = np.full(padded, -1, np.int32)
    positions[:rows] = (np.asarray(starts)[:, None] + np.arange(group)).reshape(-1)
    first = np.asarray(starts, np.int32)
    swa_first = (first // 64 - 1).astype(np.int32)
    # SWA units in blocks 1..23 (both banks); records in 24..29, rings 30, 31.
    units = rng.permutation(np.arange(8, 24 * 8))[: layers * requests * swa_columns]
    swa_pages = units.astype(np.int32)
    blocks = np.zeros((requests, block_columns), np.int32)
    for b in range(requests):
        for k, column in enumerate(
            sorted({first[b] // 256, (first[b] + group - 1) // 256})
        ):
            blocks[b, column] = 24 + 2 * b + k
    ring_pages = ((30 + np.arange(requests)) * 1024 // 64).astype(np.int32)
    pools = {}
    for name, (shape, dtype) in spec.pool_shapes().items():
        if dtype == jnp.int32:
            pools[name] = rng.integers(-(2**31), 2**31 - 1, shape, np.int64).astype(
                np.int32
            )
        else:
            pools[name] = rng.standard_normal(shape).astype(np.float32)
    hand = {}
    for name, (shape, dtype) in spec.handoff_shapes().items():
        if dtype == jnp.bfloat16:
            hand[name] = np.asarray(jnp.asarray(rng.standard_normal(shape), dtype))
        elif dtype == jnp.int32:
            hand[name] = rng.integers(-(2**31), 2**31 - 1, shape, np.int64).astype(
                np.int32
            )
        else:
            hand[name] = rng.standard_normal(shape).astype(np.float32)
    scalars = (positions, swa_pages, swa_first, blocks.reshape(-1), ring_pages)
    return spec, scalars, pools, hand


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "starts, group, swa_only",
    [
        ((8191, 300), 1, False),
        ((8190, 301), 6, False),
        ((1023, 4097), 6, False),
        ((1023, 4097), 6, True),
    ],
)
def test_bound_commit_spans_write_the_reference_swa(starts, group, swa_only):
    """Verify spans on vLLM's banked pool: the SWA units equal the reference
    writer's, and every bank equals the per-pair path's (``swa_only``: the
    DSpark draft's three layers, nothing else written)."""
    layers = 3 if swa_only else 2
    spec, scalars, pools, hand = _bound_commit_case(
        starts, group, layers=layers, swa_only=swa_only
    )
    names = list(spec.pool_shapes())
    got = {}
    for batched in (True, False):
        call = commit.commit_kernel(
            dataclasses.replace(spec, batched=batched), interpret=interpret_params()
        )
        out = call(
            *(jnp.asarray(s) for s in scalars),
            *(jnp.asarray(pools[n]) for n in names),
            *(jnp.asarray(hand[n]) for n in spec.handoff_shapes()),
        )
        got[batched] = {n: np.asarray(v) for n, v in zip(names, out)}
    for name in names:
        np.testing.assert_array_equal(got[True][name], got[False][name], name)
    positions, swa_pages, swa_first = scalars[:3]
    words = np.concatenate([pools["pool_bank0"], pools["pool_bank1"]])
    units = jnp.asarray(words.reshape(-1, 128, 128))
    t = spec.rows
    p = positions[:t]
    request = np.arange(t) // spec.group
    column = p // 64 - swa_first[request]
    tables = swa_pages.reshape(spec.layers, spec.requests, spec.swa_columns)
    for layer in range(spec.layers):
        slots = jnp.asarray(tables[layer, request, column] * 64 + p % 64)
        units = caches.write_swa(units, slots, hand["swa_rows"][layer, :t])
    expected = np.asarray(units).reshape(words.shape)
    got_words = np.concatenate([got[True]["pool_bank0"], got[True]["pool_bank1"]])
    swa_rows = np.zeros(words.shape[0], bool)
    for unit in swa_pages:
        swa_rows[unit * 128 : (unit + 1) * 128] = True
    np.testing.assert_array_equal(got_words[swa_rows], expected[swa_rows])
    if swa_only:
        np.testing.assert_array_equal(got_words[~swa_rows], words[~swa_rows])


@pytest.mark.cpu_test
def test_shard_of_rank_plumbing():
    spec = stack.StackSpec(rows=8)
    assert spec.shard_of_rank == tuple(range(8)) == spec.rank_of_shard
    # vLLM TP rank t on device (0, 1, 4, 5, 6, 7, 2, 3)[t]: mesh rank r holds the
    # TP shard t with device[t] = r.
    device = (0, 1, 4, 5, 6, 7, 2, 3)
    shard_of_rank = tuple(device.index(r) for r in range(8))
    spec = stack.StackSpec(rows=8, shard_of_rank=shard_of_rank)
    assert spec.rank_of_shard == device
    assert spec.engram.rank_of_shard == device
    for rank in range(8):
        traced = jax.jit(lambda r: stack._lookup(r, shard_of_rank))(jnp.int32(rank))
        assert int(traced) == shard_of_rank[rank]
    with pytest.raises(ValueError):
        stack.StackSpec(rows=8, shard_of_rank=(0, 0, 1, 2, 3, 4, 5, 6))


@pytest.mark.cpu_test
def test_attention_mode_recipe():
    groups = len(stack.GROUP_LEADERS)
    for rows, group, mode in (
        (4, 1, "tp8"),
        (8, 1, "dp8"),
        (12, 6, "tp8"),
        (24, 6, "dp8"),
    ):
        spec = stack.StackSpec(rows=rows, group=group)
        assert spec.attention_modes == (mode,) * groups
    spec = stack.StackSpec(rows=16)
    layers = (0, 1, 2, 7, 8, 19, 20, 23, 39)
    assert [spec.index_group(layer) for layer in layers] == [0, 0, 1, 1, 2, 3, 4, 4, 8]
    assert spec.indexer_rows(30) == "owned" and spec.core_rows == 2
    # Owner rows: request b's rows on rank b % 8, in request order.
    verify = stack.StackSpec(rows=96, group=6)
    assert verify.exchange.rows == 12
    assert [verify.owner_row(i, 3)[0] for i in (0, 5, 6, 11)] == [18, 23, 66, 71]
    with pytest.raises(NotImplementedError):
        stack.StackSpec(rows=16, attention_modes=("dp8",) + ("tp8",) * (groups - 1))
    with pytest.raises(ValueError):
        stack.StackSpec(rows=16, attention_modes=("tp8",))


@pytest.mark.cpu_test
def test_full_dp_spec():
    """Verify from 192 rows: each rank's own contiguous requests end to end,
    full attention weights, owner-row MoE, every-row handoffs."""
    groups = len(stack.GROUP_LEADERS)
    for rows in (192, 384):
        spec = stack.StackSpec(rows=rows, group=6)
        assert spec.attention_modes == ("own",) * groups and spec.own
        rs = spec.row_spec
        assert (rs.rows, rs.global_rows, rs.index_mode) == (
            rows // 8,
            rows,
            "replicated",
        )
        assert rs.row_spec is rs and not spec.hbm_residual
        assert spec.moe.owned and not spec.moe.ar_scoped and spec.moe.rows == rows
        assert spec.head.rows == 8 * rs.padded
        shapes = spec.weight_shapes()
        for name in ("qb_w", "qb_s", "wa_w", "wa_s", "wb_w", "wb_s"):
            assert not shapes[name][2], name
        assert shapes["wa_w"][0][0] == 8 * spec.layers
        outs = spec.output_shapes()
        assert outs["swa_rows"][0][1] == spec.padded
        assert outs["own_swa_rows"][0][1] == rs.padded
        assert outs["own_ring_rows"][0][1] == 8 * rs.padded
        assert outs["own_draft_features"][0][0] == rs.padded
        assert outs["kept_words"][0][0] == rs.rows
        persistent = spec.persistent_scratch()
        assert persistent["own_s_positions"].shape == (rs.padded,)
        assert persistent["own_s_blocks"].shape == (rs.requests * spec.block_columns,)
        assert not any(k.startswith("ar_") for k in persistent)
        assert stack.vmem_plan(spec)["peak"] <= stack.vmem_plan(spec)["budget"]
    assert stack.StackSpec(rows=96, group=6).attention_modes[0] == "dp8"
    # The loop by recipe: segments except verify T96 (grouped) and a prefix of the
    # layers (traced); an explicit loop wins.
    assert stack.StackSpec(rows=384, group=6).loop == "segments"
    assert stack.StackSpec(rows=384, group=6).row_spec.loop == "segments"
    assert stack.StackSpec(rows=384, group=6, run_layers=4).loop == "traced"
    assert stack.StackSpec(rows=384, group=6, loop="traced").loop == "traced"
    assert stack.StackSpec(rows=96, group=6).loop == "grouped"
    assert stack.StackSpec(rows=8).loop == "segments"
    assert stack.StackSpec(rows=64, group=1).loop == "segments"
    assert stack.StackSpec(rows=48, group=6).loop == "segments"
    with pytest.raises(NotImplementedError):  # 3 requests per rank: 18 rows
        stack.StackSpec(
            rows=144, group=6, attention_modes=("own",) * groups
        ).local_spec()


@pytest.mark.cpu_test
def test_full_dp_sampling_rows_are_owner_major():
    """Full DP with temperature sampling: the head's table rows follow the
    owners' gathered rows (owner r's rows at r * owned_p), the local spec
    leaves sampling to the step's head, the other forms keep step order."""
    from vllm_torchtpu.megakernel.deepseek_v41 import decoder, step_bindings
    from vllm_torchtpu.megakernel.deepseek_v41.kernels import sampling

    spec = stack.StackSpec(rows=192, group=6, sampling=True)
    assert spec.own and not spec.row_spec.sampling
    owned, owned_p = 24, spec.moe.owner_rows_spec.owned_p
    rows = spec.head_row_of_step_row()
    assert rows.tolist() == [
        r * owned_p + i for r in range(spec.ranks) for i in range(owned)
    ]
    plain = stack.StackSpec(rows=96, group=6, sampling=True)
    assert plain.head_row_of_step_row().tolist() == list(range(96))
    for s in (spec, plain):
        b = s.requests
        seeds = np.stack([np.arange(b), np.arange(b) + 7], 1)
        values = {
            "inv_temp": np.arange(1, b + 1),
            "seeds": seeds,
            "positions": np.arange(s.padded) + 100,
        }
        head_rows = s.head_row_of_step_row()
        head = step_bindings.CarryFields(s).host_values(values)
        head["head_exclude"][head_rows] = np.arange(s.rows)
        head = {k: jnp.asarray(v, jnp.int32) for k, v in head.items()}
        table = np.asarray(decoder.verify_sample_table(s, head))
        assert table.shape == (s.head.padded_rows, 128)
        assert table[head_rows, 2].tolist() == list(range(s.rows))
        assert (
            table[head_rows, 0].tolist() == np.repeat(np.arange(1, b + 1), 6).tolist()
        )
        lo, hi = (jnp.asarray(np.repeat(seeds[:, i], 6), jnp.int32) for i in (0, 1))
        position = jnp.arange(s.rows, dtype=jnp.int32) + 100
        key = sampling.noise_key(lo, hi, position)
        np.testing.assert_array_equal(table[head_rows, 1], key)
        others = np.setdiff1d(np.arange(s.head.padded_rows), head_rows)
        assert not table[others, 0].any()  # greedy


@pytest.mark.cpu_test
def test_host_engram_tables_option():
    tables = engram.layout_tables((1, 14), 3000, 99092)
    rows = engram.HostTableSpec.of(tables, 8).layer_rows
    spec = stack.StackSpec(rows=64, engram_tables="host", engram_host_rows=rows)
    host = spec.engram_host
    assert spec.weight_shapes()["engram_table"][0] == host.shape
    staging = spec.output_shapes()["engram_staging"]
    assert staging[0] == spec.engram.staging_shape and staging[2] == "any"
    assert "host_sem" in stack.EngramSlot.persistent(spec)
    assert (
        stack.vmem_plan(spec)["peak"]
        == stack.vmem_plan(stack.StackSpec(rows=64))["peak"]
    )
    plain = stack.StackSpec(rows=64)
    assert plain.engram_host is None and "engram_staging" not in plain.output_shapes()
    with pytest.raises(ValueError):
        stack.StackSpec(rows=64, engram_tables="host")
    with pytest.raises(ValueError):
        stack.StackSpec(rows=64, engram_tables="disk")


@pytest.mark.cpu_test
def test_index_mode_policy():
    short, long = 8192 // 256 + 2, 131072 // 256 + 2
    table = {
        (1, 1): ("replicated", "replicated"),
        (2, 1): ("rows", "rows"),
        (4, 1): ("rows", "rows"),
        (8, 1): ("dp", "dp"),
        (6, 6): ("replicated", "dcp"),
        (12, 6): ("rows", "rows"),
        (24, 6): ("dp", "dp"),
    }
    for (rows, group), modes in table.items():
        for columns, mode in zip((short, long), modes):
            spec = stack.StackSpec(rows=rows, group=group, block_columns=columns)
            assert spec.index_mode == mode, (rows, group, columns)
    # A one-request dcp verify step keeps the one-chunk rings.
    assert stack.StackSpec(rows=6, group=6, block_columns=long).whole_projections


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "rows, group",
    [
        (1, 1),
        (2, 1),
        (4, 1),
        (8, 1),
        (16, 1),
        (6, 6),
        (12, 6),
        (18, 6),
        (24, 6),
        (48, 6),
    ],
)
def test_wide_tables_index_dcp_or_in_pieces_and_fit(rows, group):
    """Past WIDE_INDEX_COLUMNS tp8 attention indexes dcp (whole span up to
    DCP_SPAN_COLUMNS, then in pieces), and so does dp8 attention at verify
    steps of 3-4 requests (owner merges); the dp indexer scores in pieces;
    verify dcp keeps one-chunk attention rings for one request; dcp teams
    (fewer ranks per request) score their spans in larger pieces; the recipe
    rings and every op fit VMEM up to a 1M table (4096 columns)."""
    long = stack.StackSpec(rows=rows, group=group, block_columns=131072 // 256 + 2)
    assert not long.index_piece_records
    requests = rows // group
    for columns in (stack.WIDE_INDEX_COLUMNS + 1, stack.DCP_SPAN_COLUMNS, 2560, 4096):
        spec = stack.StackSpec(rows=rows, group=group, block_columns=columns)
        # Plain steps keep tp8 attention below WIDE_DP8_MIN_REQUESTS, verify
        # steps below WIDE_VERIFY_DP8_MIN_REQUESTS.
        tp8 = group == 1 or requests < stack.WIDE_VERIFY_DP8_MIN_REQUESTS
        assert spec.attention_modes[0] == ("tp8" if tp8 else "dp8")
        dcp = tp8 or requests <= stack.WIDE_DCP_DP8_MAX_REQUESTS
        assert spec.index_mode == ("dcp" if dcp else "dp")
        if dcp and group > 1:
            # One-chunk attention rings beside dcp's inboxes: one request.
            assert spec.whole_attention == (requests == 1), (rows, columns)
        whole = stack.DCP_SPAN_COLUMNS if dcp else stack.WIDE_INDEX_COLUMNS
        size = stack.DCP_PIECE_RECORDS if dcp else stack.WIDE_PIECE_RECORDS
        if dcp:
            # Verify steps: teams of the ranks the requests leave each.
            span = 8 >> (requests - 1).bit_length() if group > 1 else 8
            assert spec.index_span == span, (rows, group)
            if span < 8:
                whole = stack.DCP_SPAN_COLUMNS * span // 8
                size = stack.DCP_TEAM_PIECE_RECORDS
        pieces = size if columns > whole else 0
        assert spec.index_piece_records == pieces, (rows, group, columns)
        assert spec.qa_depth == long.qa_depth
        plan = stack.vmem_plan(spec)
        assert plan["peak"] <= plan["budget"], (rows, group, columns)


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "rows, group",
    [(b, 1) for b in (1, 2, 4, 8, 16, 32)]
    + [(6 * b, 6) for b in (*range(1, 9), 16, 32)],
)
def test_page_tables_are_kept_where_smem_holds_them(rows, group):
    """The indexer's step tables (and the rank's view of them) follow the
    static SMEM plan; without them every op up to 32 requests fits a 1M table
    (4096 columns)."""
    budget = stack.SMEM_LIMIT - stack.SMEM_RESERVE
    for columns in (544, stack.WIDE_INDEX_COLUMNS, stack.DCP_SPAN_COLUMNS, 4096):
        spec = stack.StackSpec(rows=rows, group=group, block_columns=columns)
        kept = dataclasses.replace(spec, index_step_tables=True)
        assert spec.step_tables == (stack.smem_plan(kept) <= budget)
        assert spec.step_tables == (columns < 4096 or rows // group < 32)
        assert spec.row_spec.step_tables == spec.step_tables
        assert stack.smem_plan(spec) <= budget, (rows, group, columns)
        inboxes = stack.AttentionSlot.index_inboxes(spec.row_spec)
        assert any(n.startswith("pt") for n in inboxes) == spec.step_tables


@pytest.mark.multichip
@pytest.mark.parametrize("rows, group", [(192, 6), (32, 1)])
def test_widest_tables_compile_in_smem(rows, group):
    """The op of 32 requests on a 1M table compiles (its block table alone is
    half of SMEM): the layers through the first two index phases, whose SMEM
    is the whole program's but for the layers' SWA page tables."""
    if jax.devices()[0].platform != "tpu" or len(jax.devices()) < 8:
        pytest.skip("compiles the 8-rank op")
    spec = stack.StackSpec(
        rows=rows,
        group=group,
        layers=3,
        experts_layout="ep",
        block_columns=4096,
        whole_attention=False,
        pool=stack.BoundPool(
            (1 << 20,), 1024, (256, 384, 512, 0), (712, 752, 792, 640), (0, 64, 128)
        ),
    )
    mesh = jax.sharding.Mesh(np.array(jax.devices()[:8]), ("x",))
    place = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    shapes = [(s, jnp.int32) for s in spec.scalar_shapes().values()]
    shapes += [v[:2] for v in spec.weight_shapes().values()]
    shapes += list(spec.cache_shapes().values())
    args = [jax.ShapeDtypeStruct(s, t, sharding=place) for s, t in shapes]
    kernel = stack.stack_kernel(spec, side_effects=False)
    op = jax.shard_map(
        lambda *xs: [out[None] for out in kernel(*xs)],
        mesh=mesh,
        in_specs=(jax.sharding.PartitionSpec(),) * len(args),
        out_specs=jax.sharding.PartitionSpec("x"),
        check_vma=False,
    )
    jax.jit(op).lower(*args).compile()


@pytest.mark.cpu_test
def test_attention_reads_the_indexer_ids_in_its_row_order():
    """dp8 attention reads owner-ordered ids (the dp indexer; at verify rows
    also dcp's owner merges), tp8 attention step-ordered ones (every mode but
    dp): a mismatched pair is refused."""
    groups = len(stack.GROUP_LEADERS)
    for attention, group, good, bad in (
        ("dp8", 1, ("dp",), ("dcp", "rows", "replicated")),
        ("dp8", 6, ("dp", "dcp"), ("rows", "replicated")),
        ("tp8", 1, ("dcp", "rows", "replicated"), ("dp",)),
    ):
        kw = dict(rows=8 * group, group=group, attention_modes=(attention,) * groups)
        for mode in good:
            spec = stack.StackSpec(**kw, index_mode=mode)
            assert spec.index_mode == mode
            spec.indexer_spec("publish")
        for mode in bad:
            with pytest.raises(ValueError, match="cannot read|reads step order"):
                stack.StackSpec(**kw, index_mode=mode)


def _own_tables_kernel(spec):
    """A kernel storing the rank's own step tables (full DP) as VMEM rows."""
    rs = spec.row_spec
    names = stack.OWN_SCALARS
    shapes = spec.scalar_shapes()
    sizes = {k: rs.scalar_shapes()[k][0] for k in names}
    lanes = max(sizes.values())

    def kernel(rank, *args):
        args, out, tables = args[: len(names)], args[len(names)], args[len(names) + 1 :]
        self = object.__new__(stack.Stack)
        self.spec, self.rs, self.rank = spec, rs, rank[0]
        self.s = dict(zip(names, args))
        self.refs = {"own_s_" + k: t for k, t in zip(names, tables)}
        self._own_tables()
        for i, name in enumerate(names):

            @pl.loop(0, sizes[name])
            def _(k, i=i, name=name):
                out[i, k] = self.refs["own_s_" + name][k]

    call = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((len(names), lanes), jnp.int32),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1 + len(names),
            grid=(),
            in_specs=[],
            out_specs=pl.BlockSpec(memory_space=pltpu.SMEM),
            scratch_shapes=[pltpu.SMEM((sizes[k],), jnp.int32) for k in names],
        ),
        interpret=interpret_params(),
    )
    values = {k: np.arange(shapes[k][0], dtype=np.int32) + 1000 for k in names}
    values["live"] = np.array([spec.requests], np.int32)
    return call, values, sizes


@pytest.mark.cpu_test
@pytest.mark.parametrize("rank", [0, 5])
@pytest.mark.parametrize("bound", [False, True])
def test_full_dp_own_tables_are_the_ranks_requests(bound, rank):
    """Full DP: every step table a rank rebuilds holds its own requests'
    entries, also in the SWA table that holds each layer's page units."""
    pool = stack.BoundPool(
        (64 * 2304,), 2304, (0, 128, 256, 512), (768, 832, 896, 960), (1024, 1032, 1040)
    )
    spec = stack.StackSpec(rows=192, group=6, pool=pool if bound else None)
    rs = spec.row_spec
    call, values, sizes = _own_tables_kernel(spec)
    out = np.asarray(
        call(
            jnp.array([rank], jnp.int32),
            *(jnp.asarray(values[k]) for k in stack.OWN_SCALARS),
        )
    )
    got = {k: out[i, : sizes[k]] for i, k in enumerate(stack.OWN_SCALARS)}
    own = slice(rank * rs.requests, (rank + 1) * rs.requests)
    for name in ("swa_first", "swa_min", "blocks"):
        every = values[name].reshape(spec.requests, -1)
        np.testing.assert_array_equal(got[name], every[own].reshape(-1), name)
    layers = spec.layers if bound else 1
    every = values["swa_pages"].reshape(layers, spec.requests, spec.swa_columns)
    np.testing.assert_array_equal(got["swa_pages"], every[:, own].reshape(-1))
    rows = slice(rank * rs.rows, (rank + 1) * rs.rows)
    np.testing.assert_array_equal(
        got["positions"][: rs.rows], values["positions"][rows]
    )
    assert got["live"][0] == rs.requests
