# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek-V4.1 decode stack step operands from the runner's step input:
token, position, window, Engram history, and the SWA page units of the v2
pools."""

import dataclasses

import numpy as np
import pytest

from vllm_torchtpu.megakernel.deepseek_v41 import kv_binding, step_bindings
from vllm_torchtpu.megakernel.deepseek_v41.kernels import engram, stack
from vllm_torchtpu.megakernel.program import RequestInput, SamplingSpec

pytestmark = pytest.mark.cpu_test

SWA = kv_binding.CacheGeometry(
    kind=kv_binding.CacheKind.SWA,
    blocks=100,
    records_per_block=64,
    record_shape=(512,),
    record_dtype="bfloat16",
    record_bytes=1024,
    block_stride_rows=1024,
    block_offset_rows=3 * 128,
    bank_rows=100 * 1024,
    banks=1,
)


def _request(position, tokens, table=None):
    ids = np.zeros(position + 1, np.int32)
    ids[: len(tokens)] = tokens
    return RequestInput(
        req_id=f"r{position}",
        computed=position,
        scheduled=1,
        token_ids=ids,
        num_tokens=position + 1,
        num_prompt_tokens=position,
        block_tables=() if table is None else (table,),
    )


def test_scalars_plain_decode():
    spec = stack.StackSpec(rows=2, layers=2)
    token_map = np.arange(1000, dtype=np.int32) + 7
    sentinel = spec.engram.sentinel
    tokens = list(range(10, 210))
    first = _request(199, tokens)
    second = _request(1, [5, 6])
    consts = np.arange(8 * 64, dtype=np.int32).reshape(8, 64)
    out = step_bindings.scalars(
        spec, [first, second], rank=3, token_map=token_map, engram_consts=consts
    )
    assert out["rank"].tolist() == [3]
    assert out["ids"][:2].tolist() == [tokens[199], 6]
    assert out["positions"][:3].tolist() == [199, 1, -1]
    assert out["lengths"][:2].tolist() == [200, 2]
    assert out["swa_first"].tolist() == [72 // 64, 0]
    assert out["prior"].tolist() == [
        tokens[198] + 7,
        tokens[197] + 7,
        tokens[196] + 7,
        5 + 7,
        2,
        2,
    ]
    assert out["live"].tolist() == [2]
    assert out["keep"][:3].tolist() == [1, 1, 0]
    np.testing.assert_array_equal(out["engram_consts"], consts[3])
    np.testing.assert_array_equal(out["swa_pages"], step_bindings.stack_pages(spec))
    assert sorted(out) == sorted(spec.scalar_shapes())
    assert step_bindings.history(token_map, [sentinel, 3], 2, sentinel) == [
        10,
        engram.DEAD_ID,
        2,
    ]


def test_scalars_refuse_a_prompt_chunk():
    spec = stack.StackSpec(rows=1, layers=2)
    chunk = dataclasses.replace(_request(9, [1] * 10), scheduled=4)
    with pytest.raises(ValueError, match="not a plain decode"):
        step_bindings.scalars(
            spec,
            [chunk],
            rank=0,
            token_map=np.zeros(10, np.int32),
            engram_consts=np.zeros((8, 64), np.int32),
        )


def test_window_pages_are_v2_page_units():
    spec = stack.StackSpec(rows=1, layers=2)
    table = np.arange(100, dtype=np.int32) * 2 + 1
    units = step_bindings.window_pages(spec, [_request(200, [1] * 201)], [table], SWA)
    first = step_bindings.window_first(200)
    expected = [int(table[first + c]) * 8 + 3 for c in range(200 // 64 - first + 1)]
    assert units[0, : len(expected)].tolist() == expected
    assert not units[0, len(expected) :].any()
    bound = stack.StackSpec(rows=1, layers=2, swa_banks=(400, 400))
    per_layer = np.stack([units, units + 1])
    out = step_bindings.scalars(
        bound,
        [_request(200, [1] * 201)],
        rank=0,
        token_map=np.zeros(10, np.int32),
        engram_consts=np.zeros((8, 64), np.int32),
        swa_units=per_layer,
    )
    np.testing.assert_array_equal(out["swa_pages"], per_layer.reshape(-1))


def test_verify_scalars_rows_of_a_request():
    spec = stack.StackSpec(rows=12, group=6, layers=2, swa_banks=(64,))
    token_map = np.arange(1000, dtype=np.int32) + 7
    tokens = list(range(10, 310))
    first = dataclasses.replace(_request(299, tokens), scheduled=6)
    second = _request(1, [5, 6])  # a first step: its prompt's last token
    consts = np.arange(8 * 64, dtype=np.int32).reshape(8, 64)
    tables = [np.arange(1, 5, dtype=np.int32), np.arange(5, 9, dtype=np.int32)]
    units = np.arange(2 * 2 * spec.swa_columns).reshape(2, 2, spec.swa_columns)
    out = step_bindings.verify_scalars(
        spec,
        [first, second],
        rank=1,
        token_map=token_map,
        engram_consts=consts,
        block_tables=tables,
        swa_units=units,
        swa_first=np.array([2, 0]),
        ring_bases=[16, 32],
    )
    assert out["ids"][:7].tolist() == [tokens[299], 0, 0, 0, 0, 0, 6]
    assert out["positions"][:12].tolist() == list(range(299, 305)) + list(range(1, 7))
    assert out["positions"][12:].tolist() == [-1] * (spec.padded - 12)
    assert out["lengths"][:7].tolist() == list(range(300, 306)) + [2]
    assert out["row_request"][:12].tolist() == [0] * 6 + [1] * 6
    assert out["keep"][:13].tolist() == [1] * 12 + [0]
    assert out["chunk_start"].tolist() == [299, 1]
    assert out["prior"][:3].tolist() == [
        tokens[298] + 7,
        tokens[297] + 7,
        tokens[296] + 7,
    ]
    assert out["prior"][3:].tolist() == [5 + 7, 2, 2]
    assert out["swa_first"].tolist() == [2, 0]
    assert out["swa_pages"].tolist() == units.reshape(-1).tolist()
    assert out["blocks"][: spec.block_columns][:4].tolist() == [1, 2, 3, 4]
    assert out["live"].tolist() == [2] and out["ring_base"].tolist() == [16, 32]
    assert out["engram_consts"].tolist() == consts[1].tolist()


def _packer_case(rng, spec, pool, n, swa_geometry, groups):
    """Plain decodes at mixed positions, block tables per group (SWA groups
    0..4, records 5, rings 6), some rows taking a carried token."""
    requests, carried = [], {}
    for b in range(n):
        p = (
            int(rng.integers(0, 3))
            if b == 0 and rng.random() < 0.5
            else int(rng.integers(0, 3000))
        )
        ids = rng.integers(0, 1000, p + 1).astype(np.int32)
        if b % 3 == 1 and p >= 2:
            ids[p - 2] = spec.engram.sentinel
        tables = tuple(
            rng.integers(1, 90, 64).astype(np.int32)
            for _ in range(len(set(groups)) + 2)
        )
        requests.append(RequestInput(f"q{b}", p, 1, ids, p + 1, max(p - 1, 0), tables))
        if b % 2:
            carried[f"q{b}"] = (b + 3, p - 1)
        else:
            carried[f"q{b}"] = (b, p - 5)
    return requests, carried


def _with_sampling(rng, requests):
    """Mixed greedy, T = 1 and T = 0.7 requests, seeds past 32 bits."""
    return [
        dataclasses.replace(
            r,
            sampling=SamplingSpec(
                temperature=float(rng.choice([0.0, 1.0, 0.7])),
                seed=int(rng.integers(0, 1 << 40)),
            ),
        )
        for r in requests
    ]


def _reference_vector(spec, packed, requests, carried, swa, groups, pool, **common):
    layers = []
    for layer in range(spec.layers):
        tables = [r.block_tables[groups[layer]] for r in requests]
        layers.append(step_bindings.window_pages(spec, requests, tables, swa[layer]))
    records = [r.block_tables[len(set(groups))] for r in requests]
    rings = step_bindings.ring_bases(
        pool, [r.block_tables[len(set(groups)) + 1] for r in requests]
    )
    values = step_bindings.scalars(
        spec,
        requests,
        block_tables=records,
        swa_units=np.stack(layers),
        ring_bases=rings,
        **common,
    )
    values |= step_bindings.index_pages(spec, records)
    source = np.full(spec.padded, -1, np.int32)
    for b, r in enumerate(requests):
        row, position = carried.get(r.req_id, (-1, -2))
        if position + 1 == r.computed:
            source[b] = row
    values["source"] = source
    values |= step_bindings.sampling_values(spec, requests)
    return np.concatenate([np.asarray(values[k], np.int32).reshape(-1) for k in packed])


@pytest.mark.parametrize("sampling", [False, True])
@pytest.mark.parametrize("rows", [1, 2, 4, 8])
def test_packer_matches_the_reference_bindings(rows, sampling):
    layers = 10
    pool = stack.BoundPool(
        (1 << 20,), 1024, (256, 384, 512, 0), (712, 752, 792, 640), (0, 64, 128)
    )
    spec = stack.StackSpec(
        rows=rows, layers=layers, pool=pool, block_columns=40, sampling=sampling
    )
    groups = [layer % 5 for layer in range(layers)]
    swa = [
        dataclasses.replace(SWA, block_offset_rows=(layer // 5) * 128)
        for layer in range(layers)
    ]
    shapes = spec.cache_shapes()
    packed = list(spec.scalar_shapes()) + ["index_pages_r2", "index_pages_r1", "source"]
    assert all(t in shapes for t in packed[-3:-1])
    packed += list(step_bindings.sampling_shapes(spec))
    token_map = (np.arange(1000, dtype=np.int32) * 7) % 991
    consts = np.arange(8 * 64, dtype=np.int32).reshape(8, 64)
    common = dict(rank=5, token_map=token_map, engram_consts=consts)
    # With the indexer's page tables packed, and without (the op builds them).
    for names in (packed, [k for k in packed if not k.startswith("index_pages")]):
        packer = step_bindings.Packer(
            spec,
            names,
            swa_geometry=[step_bindings.swa_units(g) for g in swa],
            swa_groups=groups,
            record_group=5,
            ring_group=6,
            pool=pool,
            **common,
        )
        rng = np.random.default_rng(rows)
        for n in sorted({0, 1, rows // 2, rows}):
            for _ in range(3):
                requests, carried = _packer_case(rng, spec, pool, n, swa, groups)
                requests = _with_sampling(rng, requests)
                want = _reference_vector(
                    spec, names, requests, carried, swa, groups, pool, **common
                )
                got = packer(requests, carried)
                assert got.dtype == np.int32 and got.shape == want.shape
                np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("rows, columns", [(1, 40), (4, 40), (8, 600), (16, 40)])
def test_index_pages_from_blocks_match_index_pages(rows, columns):
    """The op's page tables built from ``blocks`` equal the packed ones,
    rows wider and narrower than the table and padding requests included."""
    spec = stack.StackSpec(rows=rows, layers=2, block_columns=columns)
    rng = np.random.default_rng(rows)
    n = max(rows - 1, 1)
    records = [
        rng.integers(1, 1000, int(rng.integers(columns // 2, 2 * columns))).astype(
            np.int32
        )
        for _ in range(n)
    ]
    requests = [_request(int(rng.integers(1, 50)), [3, 4]) for _ in range(n)]
    out = step_bindings.scalars(
        spec,
        requests,
        rank=0,
        token_map=np.zeros(10, np.int32),
        engram_consts=np.zeros((8, 64), np.int32),
        block_tables=records,
    )
    want = step_bindings.index_pages(spec, records)
    got = step_bindings.index_pages_from_blocks(spec, out["blocks"])
    for name, table in want.items():
        np.testing.assert_array_equal(np.asarray(got[name]), table)


@pytest.mark.parametrize("sampling", [False, True])
@pytest.mark.parametrize("requests_per_step", [1, 2, 4, 16, 32])
def test_verify_packer_matches_pack_verify_inputs(requests_per_step, sampling):
    from vllm_torchtpu.megakernel.deepseek_v41 import decoder
    from vllm_torchtpu.megakernel.deepseek_v41.kernels import draft

    layers, group = 10, decoder.VERIFY
    pool = stack.BoundPool(
        (1 << 20,), 1024, (256, 384, 512, 0), (712, 752, 792, 640), (0, 64, 128)
    )
    spec = stack.StackSpec(
        rows=requests_per_step * group,
        group=group,
        layers=layers,
        pool=pool,
        block_columns=40,
        sampling=sampling,
    )
    groups = [layer % 5 for layer in range(layers)]
    swa = [
        dataclasses.replace(SWA, block_offset_rows=(layer // 5) * 128)
        for layer in range(layers)
    ]
    draft_swa = [
        dataclasses.replace(SWA, block_offset_rows=(2 + layer) * 128)
        for layer in range(draft.LAYERS)
    ]
    bound = decoder.BoundCaches(
        pool=pool,
        banks=[],
        scales=[],
        swa=swa,
        swa_group=groups,
        record_group=5,
        ring_group=6,
        record_columns=40,
        draft_swa=draft_swa,
        draft_group=[layer % 5 for layer in range(draft.LAYERS)],
    )
    fields = step_bindings.CarryFields(spec)
    packed = [*fields.shapes, *fields.head_shapes(), "carry_index"]
    packed += [k for k in spec.scalar_shapes() if k not in fields.shapes]
    packed += ["index_pages_r2", "index_pages_r1"]
    packed += ["d_swa_pages", "thresholds", "seed"]
    token_map = (np.arange(1000, dtype=np.int32) * 7) % 991
    consts = np.arange(8 * 64, dtype=np.int32).reshape(8, 64)
    thresholds = np.arange(8, dtype=np.int32) * 3
    for names in (packed, [k for k in packed if not k.startswith("index_pages")]):
        packer = step_bindings.VerifyPacker(
            spec,
            names,
            rank=2,
            token_map=token_map,
            engram_consts=consts,
            swa_geometry=[step_bindings.swa_units(g) for g in swa],
            swa_groups=groups,
            draft_geometry=[step_bindings.swa_units(g) for g in draft_swa],
            draft_groups=bound.draft_group,
            record_group=5,
            ring_group=6,
            pool=pool,
            block=draft.BLOCK,
        )
        rng = np.random.default_rng(requests_per_step)
        for n in sorted({0, 1, requests_per_step}):
            for step in range(3):
                requests, _ = _packer_case(rng, spec, pool, n, swa, groups)
                requests = [
                    dataclasses.replace(r, scheduled=int(rng.integers(1, group + 1)))
                    for r in _with_sampling(rng, requests)
                ]
                source = [int(x) for x in rng.integers(-1, 8, n)]
                want = decoder.pack_verify_inputs(
                    spec,
                    bound,
                    requests,
                    names,
                    rank=2,
                    token_map=token_map,
                    engram_consts=consts,
                    source=source,
                    thresholds=thresholds,
                    seed=(0, step),
                )
                got = packer(requests, source, thresholds, (0, step))
                np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("sampling", [False, True])
@pytest.mark.parametrize("requests", [1, 3, 8, 32])
def test_carry_fields_continue_from_the_carry(requests, sampling):
    """Merged by ``index`` and ``add``, a continuing request's words are its
    carry row's (the rows from its base, its drafts up to the ones the
    scheduler counts on); every other word is the host's."""
    from vllm_torchtpu.megakernel.deepseek_v41.kernels import draft

    g = draft.VERIFY
    layers = 40 if requests == 32 else 10  # 32: full DP, owner-major head rows
    spec = stack.StackSpec(rows=requests * g, group=g, layers=layers, sampling=sampling)
    fields = step_bindings.CarryFields(spec)
    rng = np.random.default_rng(requests)
    carry = rng.integers(0, 1000, (draft.CARRY, draft.CARRY_LANES)).astype(np.int32)
    source = np.array([-1 if b == 1 else (5 * b + 2) % 64 for b in range(requests)])
    ok = np.arange(requests) % (g + 1)
    index = fields.index(source, ok)
    host = np.arange(fields.size, dtype=np.int32) + 5000
    merged = np.where(index >= 0, carry.reshape(-1)[index] + fields.add, host)
    got, want, at = {}, {}, 0
    for name, (size,) in fields.shapes.items():
        got[name], want[name] = merged[at : at + size], host[at : at + size].copy()
        at += size
    assert at == fields.size
    head = spec.head_row_of_step_row()
    for b in np.flatnonzero(source >= 0):
        row = carry[source[b]]
        base, rows = row[draft.CARRY_BASE], slice(b * g, (b + 1) * g)
        want["ids"][rows] = row[:g]
        want["positions"][rows] = base + np.arange(g)
        want["lengths"][rows] = base + 1 + np.arange(g)
        want["chunk_start"][b] = base
        history = row[draft.CARRY_HISTORY : draft.CARRY_HISTORY + 3]
        want["prior"][3 * b : 3 * b + 3] = history
        n = min(ok[b], g - 1)
        want["drafts"][b * (g - 1) : b * (g - 1) + n] = row[1 : 1 + n]
        if sampling:
            want["head_positions"][head[rows]] = base + np.arange(g)
            want["head_exclude"][head[rows][:n]] = row[1 : 1 + n]
    for name in got:
        np.testing.assert_array_equal(got[name], want[name], err_msg=name)
