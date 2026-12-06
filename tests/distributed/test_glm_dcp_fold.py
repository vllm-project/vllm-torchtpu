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
"""GLM DCP fold: a DCP16 producer feeding a DCP4 decode (TPU_RAIDEN_GLM_DCP_FOLD).

The geometry is checked against both legs' own DCP cache writer
(`_get_dcp_page_and_slot`), the fold against a numpy reference and the
writer, and the device fold (Pallas DMA gather, XLA permutation, aliased
Pallas DMA scatter) in TPU interpret mode on the host. The spans replay
through the planner's page split, skip clip and coverage rules. No TPU
runtime or transport is involved.
"""

import math

import jax.numpy as jnp
import numpy as np
import pytest
import torch

from vllm_torchtpu.distributed.kv_transfer.raiden import glm_dcp_fold as gf
from vllm_torchtpu.distributed.kv_transfer.raiden.byte_spans import (
    glm_dcp_fold_target_units,
    lower_glm_dcp_fold_spans,
)
from vllm_torchtpu.kernels.mla import kv_cache_utils as kvu

from .test_glm_dcp_spans import _dcp_owner_slots, _global_span_pieces

PAGE = 256
INTERLEAVE = 4
SRC_DCP = 16
GEOM4 = gf.FoldGeometry(fold=4, page_tokens=PAGE, interleave=INTERLEAVE)


# ---------------------------------------------------------------------------
# Geometry.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dst_dcp", [8, 4, 2])
def test_fold_destination_matches_the_dcp_rule_over_three_source_pages(dst_dcp):
    geom = gf.FoldGeometry(
        fold=SRC_DCP // dst_dcp, page_tokens=PAGE, interleave=INTERLEAVE
    )
    positions = 3 * PAGE * SRC_DCP  # 12,288
    for pos in range(positions):
        r, j, s = gf.dcp_owner(
            pos, dcp=SRC_DCP, page_tokens=PAGE, interleave=INTERLEAVE
        )
        want = gf.dcp_owner(pos, dcp=dst_dcp, page_tokens=PAGE, interleave=INTERLEAVE)
        got = gf.fold_destination(
            geom, dst_dcp=dst_dcp, src_rank=r, src_page=j, src_slot=s
        )
        assert got == want, (pos, r, j, s)


def _writer_positions(num_tokens, dcp, table):
    """Per DCP rank, the global position the decode writer stores at each
    (block, slot), -1 where it stores none."""
    num_pages = max(table) + 1
    owners = _dcp_owner_slots(num_tokens, PAGE, dcp, INTERLEAVE, table, num_pages)
    ranks = []
    for page, slot in owners:
        where = np.full((num_pages, PAGE), -1, dtype=np.int64)
        tokens = np.flatnonzero(page != kvu.OOB_PAGE)
        where[page[tokens], slot[tokens]] = tokens
        ranks.append(where)
    return ranks


def test_fold_destination_matches_both_legs_cache_writers():
    num_tokens = 3 * PAGE * SRC_DCP
    src_table = [0, 1, 2]
    dst_table = list(range(12))
    src = _writer_positions(num_tokens, SRC_DCP, src_table)
    dst = _writer_positions(num_tokens, 4, dst_table)
    checked = 0
    for r in range(SRC_DCP):
        for j, block in enumerate(src_table):
            for s in range(PAGE):
                pos = src[r][block, s]
                d, page, slot = gf.fold_destination(
                    GEOM4, dst_dcp=4, src_rank=r, src_page=j, src_slot=s
                )
                assert dst[d][dst_table[page], slot] == pos
                checked += 1
    assert checked == num_tokens


def test_fold_token_order_is_the_inverse_of_fold_destination():
    order = gf.fold_token_order(GEOM4)
    assert sorted(order.reshape(-1)) == list(range(4 * PAGE))
    for q in range(4):
        for s in range(PAGE):
            _, page, slot = gf.fold_destination(
                GEOM4, dst_dcp=4, src_rank=q * 4, src_page=0, src_slot=s
            )
            assert order[page, slot] == q * PAGE + s


@pytest.mark.parametrize(
    ("fold", "page", "interleave", "message"),
    [(1, 256, 4, "at least 2"), (4, 256, 3, "must divide page"), (4, 8, 4, "fold 4")],
)
def test_fold_geometry_fails_closed(fold, page, interleave, message):
    with pytest.raises(ValueError, match=message):
        gf.FoldGeometry(fold=fold, page_tokens=page, interleave=interleave)


# ---------------------------------------------------------------------------
# The numpy fold against the writers, three cache forms.
# ---------------------------------------------------------------------------

# Page shapes as allocated: SparseCore nope u32[256, 128], packed rope
# u32[32, 128] (8 tokens a row), SEQ_ALONG_LANE indexer u8[33, 4, 256],
# HEAD_ALONG_SUBLANE indexer u8[64, 4, 256].
_FORMS = {
    "nope": ((256, 128), np.uint32, False),
    "rope_packed": ((32, 128), np.uint32, False),
    "idx_sal": ((33, 4, 256), np.uint8, True),
    "idx_has": ((64, 4, 256), np.uint8, False),
}


def _tag_page(form, pos_of_slot, pool):
    """One page whose bytes encode each slot's position and the pool."""
    shape, dtype, sal = _FORMS[form]
    kind = gf.page_kind((1, *shape), PAGE, seq_along_lane=sal)
    nbytes = int(np.prod(shape)) * np.dtype(dtype).itemsize
    width = nbytes // PAGE
    tokens = np.zeros((PAGE, width), dtype=np.uint8)
    for slot, pos in enumerate(pos_of_slot):
        word = np.array([(int(pos) + 1) & 0xFFFFFFFF], dtype="<u4").view(np.uint8)
        tokens[slot, :4] = word
        tokens[slot, 4:] = (np.arange(width - 4) * 7 + pool + int(pos)) & 0xFF
    raw = tokens if kind == gf.TOKEN_MAJOR else np.ascontiguousarray(tokens.T)
    return raw.reshape(-1).view(dtype).reshape(shape), kind


@pytest.mark.parametrize("form", sorted(_FORMS))
def test_reference_fold_puts_every_token_where_the_decode_writer_reads_it(form):
    num_tokens = PAGE * SRC_DCP  # one source page a rank: one group
    src = _writer_positions(num_tokens, SRC_DCP, [0])
    dst = _writer_positions(num_tokens, 4, [0, 1, 2, 3])
    for d in range(4):
        landing = []
        for q in range(4):
            page, kind = _tag_page(form, src[d + 4 * q][0], pool=5)
            landing.append(page)
        folded = gf.fold_pages_reference(np.stack(landing), kind, GEOM4)
        for h in range(4):
            want, _ = _tag_page(form, dst[d][h], pool=5)
            np.testing.assert_array_equal(folded[h], want, err_msg=f"{form} d{d} h{h}")


def test_reference_fold_catches_a_swapped_quarter(monkeypatch):
    """Mutant: destination page 0 takes landing block 0's second quarter
    instead of its first. The writer check must fail."""
    good = gf.fold_token_order(GEOM4)
    bad = good.copy()
    first = bad[0] < PAGE  # page 0's slots fed by landing block 0
    bad[0, first] = bad[0, first] + PAGE // 4
    monkeypatch.setattr(gf, "fold_token_order", lambda geom: bad)
    num_tokens = PAGE * SRC_DCP
    src = _writer_positions(num_tokens, SRC_DCP, [0])
    dst = _writer_positions(num_tokens, 4, [0, 1, 2, 3])
    landing = np.stack([_tag_page("nope", src[4 * q][0], 0)[0] for q in range(4)])
    folded = gf.fold_pages_reference(landing, gf.TOKEN_MAJOR, GEOM4)
    want = _tag_page("nope", dst[0][0], 0)[0]
    assert not np.array_equal(folded[0], want)


# ---------------------------------------------------------------------------
# The device fold in TPU interpret mode.
# ---------------------------------------------------------------------------


def _random_pool(form, num_blocks, rng):
    shape, dtype, sal = _FORMS[form]
    info = np.iinfo(dtype)
    pool = rng.integers(0, int(info.max) + 1, (num_blocks, *shape), dtype=np.uint64)
    return pool.astype(dtype), gf.page_kind((1, *shape), PAGE, seq_along_lane=sal)


def _expected_after_fold(pool, kind, groups):
    expect = pool.copy()
    for group in groups:
        folded = gf.fold_pages_reference(pool[list(group.land)], kind, GEOM4)
        for h, block in enumerate(group.out):
            if block != gf.NO_TARGET:
                expect[block] = folded[h]
    return expect


def _fold_with_jax(pool, kind, batch, geom=GEOM4, fold_pages=None):
    if fold_pages is not None:
        orig = gf.fold_pages_jax
        gf.fold_pages_jax = fold_pages
    try:
        out = gf.fold_pool_jax(
            jnp.asarray(pool),
            jnp.asarray([batch.num_land], jnp.int32),
            jnp.asarray(batch.land),
            jnp.arange(batch.land.shape[0], dtype=jnp.int32),
            jnp.asarray([batch.num_writes], jnp.int32),
            jnp.asarray(batch.src),
            jnp.asarray(batch.dst),
            kind=kind,
            geom=geom,
            interpret=True,
        )
    finally:
        if fold_pages is not None:
            gf.fold_pages_jax = orig
    return np.asarray(out)


def _demo_groups():
    # A whole group folding in place, a head group whose first page is a
    # prefix hit (block 3 held, block 20 scratch), and a tail group with
    # two pages past the prompt (blocks 21, 22 scratch).
    return [
        gf.FoldGroup(land=(4, 5, 6, 7), out=(4, 5, 6, 7)),
        gf.FoldGroup(land=(20, 8, 9, 10), out=(gf.NO_TARGET, 8, 9, 10)),
        gf.FoldGroup(land=(11, 12, 21, 22), out=(11, 12, gf.NO_TARGET, gf.NO_TARGET)),
    ]


@pytest.mark.parametrize("form", sorted(_FORMS))
def test_device_fold_matches_reference_in_place_and_with_scratch(form):
    rng = np.random.default_rng(7)
    pool, kind = _random_pool(form, 24, rng)
    groups = _demo_groups()
    (batch,) = gf.build_fold_batches(4, groups)
    assert (batch.groups, batch.num_land, batch.num_writes) == (4, 12, 9)
    got = _fold_with_jax(pool, kind, batch)
    np.testing.assert_array_equal(got, _expected_after_fold(pool, kind, groups))
    # Prefix block 3 and blocks outside the load are untouched.
    untouched = [b for b in range(24) if b not in {4, 5, 6, 7, 8, 9, 10, 11, 12}]
    np.testing.assert_array_equal(got[untouched], pool[untouched])


def test_device_fold_catches_a_swapped_quarter():
    rng = np.random.default_rng(11)
    pool, kind = _random_pool("nope", 24, rng)
    groups = _demo_groups()
    (batch,) = gf.build_fold_batches(4, groups)
    good = gf.fold_pages_jax

    def mutant(staging, kind, geom):
        out = good(staging, kind, geom)
        # Destination page 0 of each group swaps its first two 64-slot runs.
        x = out.reshape(-1, 4, *out.shape[1:])
        page0 = x[:, 0]
        swapped = jnp.concatenate(
            [page0[:, 64:128], page0[:, 0:64], page0[:, 128:]], axis=1
        )
        return x.at[:, 0].set(swapped).reshape(out.shape)

    got = _fold_with_jax(pool, kind, batch, fold_pages=mutant)
    assert not np.array_equal(got, _expected_after_fold(pool, kind, groups))


# ---------------------------------------------------------------------------
# The index operands: bucket-only constants on the device, the load's lists
# in one table upload a step.
# ---------------------------------------------------------------------------


def test_fold_constants_depend_only_on_the_bucket():
    consts = gf.fold_constants(4, "cpu")
    assert consts is gf.fold_constants(4, "cpu")
    assert sorted(consts.iota) == list(gf.FOLD_GROUP_BUCKETS)
    for bucket, iota in consts.iota.items():
        np.testing.assert_array_equal(iota.numpy(), np.arange(4 * bucket))
    assert [r.tolist() for r in consts.rows] == [[i] for i in range(gf.FOLD_TABLE_ROWS)]


def test_fold_table_cuts_each_batch_at_its_bucket():
    groups = [gf.FoldGroup(land=(1, 2, 3, 4), out=(1, 2, 3, gf.NO_TARGET))] * 17
    groups += [gf.FoldGroup(land=(9, 8, 7, 6), out=(gf.NO_TARGET, 8, 7, 6))] * 3
    batches = gf.build_fold_batches(4, groups[:17]) + gf.build_fold_batches(
        4, groups[17:]
    )
    assert [b.groups for b in batches] == [16, 1, 4]
    table = gf.pack_fold_table(4, batches)
    assert table.shape == (gf.FOLD_TABLE_ROWS, gf.fold_row_width(4))
    assert table.dtype == np.int32
    consts = gf.fold_constants(4, "cpu")
    for index, batch in enumerate(batches):
        operands = gf.select_fold_operands(
            torch.from_numpy(table), consts.rows[index], consts.iota[batch.groups]
        )
        num_land, land, iota, num_writes, src, dst = (t.numpy() for t in operands)
        assert num_land.tolist() == [batch.num_land]
        assert num_writes.tolist() == [batch.num_writes]
        np.testing.assert_array_equal(land, batch.land)
        np.testing.assert_array_equal(iota, np.arange(4 * batch.groups))
        np.testing.assert_array_equal(src, batch.src)
        np.testing.assert_array_equal(dst, batch.dst)
        # Past the bucket's cuts the row is zero.
        assert not table[index, 2 + 3 * 4 * batch.groups :].any()
    assert not table[len(batches) :].any()
    with pytest.raises(ValueError, match="exceed a table"):
        gf.pack_fold_table(4, batches * gf.FOLD_TABLE_ROWS)


# Loads named together in one step, then a step of a 16-group and a 4-group
# program: the spans test's (num_tokens, prefix_pages) cases plus the plan
# test's shortest and longest load.
_INDEX_PATH_STEPS = (
    (
        (4096, 0),
        (5000, 0),
        (5000, 1),
        (3 * 4096 + 17, 2),
        (3 * 4096 + 17, 4),
        (3 * 4096 + 17, 7),
        (2 * 4096 - 1, 3),
        (1, 0),
        (131_071, 5),
    ),
    ((77_824, 6),),
)


def _index_path_steps(rng):
    """Each step's batches over disjoint block ids, and the pool size."""
    dst_page = PAGE * 4
    needs = []
    for step in _INDEX_PATH_STEPS:
        for num_tokens, prefix_pages in step:
            head, tail = gf.fold_scratch_counts(
                fold=4,
                num_tokens=num_tokens,
                dst_page_tokens=dst_page,
                prefix_pages=prefix_pages,
            )
            needs.append(math.ceil(num_tokens / dst_page) + head + tail)
    num_blocks = sum(needs) + 8
    ids = iter(int(b) for b in rng.permutation(num_blocks))
    steps = []
    for step in _INDEX_PATH_STEPS:
        groups = []
        for num_tokens, prefix_pages in step:
            expected = math.ceil(num_tokens / dst_page)
            head, tail = gf.fold_scratch_counts(
                fold=4,
                num_tokens=num_tokens,
                dst_page_tokens=dst_page,
                prefix_pages=prefix_pages,
            )
            plan = gf.plan_fold_load(
                fold=4,
                num_tokens=num_tokens,
                dst_page_tokens=dst_page,
                request_block_ids=[next(ids) for _ in range(expected)],
                prefix_pages=prefix_pages,
                scratch_block_ids=[next(ids) for _ in range(head + tail)],
            )
            groups.extend(plan.groups)
        steps.append((groups, gf.build_fold_batches(4, groups)))
    return steps, num_blocks


def _fold_with_table(pool, kind, batches):
    """The serving path's operands: the bucket's constant iota, and the load's
    lists from one table upload for every FOLD_TABLE_ROWS batches."""
    consts = gf.fold_constants(4, "cpu")
    out = jnp.asarray(pool)
    for start in range(0, len(batches), gf.FOLD_TABLE_ROWS):
        chunk = batches[start : start + gf.FOLD_TABLE_ROWS]
        table = gf.upload_fold_table(4, chunk, "cpu")
        for index, batch in enumerate(chunk):
            operands = gf.select_fold_operands(
                table, consts.rows[index], consts.iota[batch.groups]
            )
            out = gf.fold_pool_jax(
                out,
                *(jnp.asarray(t.numpy()) for t in operands),
                kind=kind,
                geom=GEOM4,
                interpret=True,
            )
    return np.asarray(out)


@pytest.mark.parametrize("table_rows", [16, 2])
@pytest.mark.parametrize("form", sorted(_FORMS))
def test_table_operands_fold_byte_equal_to_per_batch_uploads(
    form, table_rows, monkeypatch
):
    """The folded pools match, byte for byte, the fold whose six index lists
    come straight from each batch (one upload a list). A table of 2 rows
    makes the first step take two uploads."""
    # The constants are cached with FOLD_TABLE_ROWS rows; take them first.
    gf.fold_constants(4, "cpu")
    monkeypatch.setattr(gf, "FOLD_TABLE_ROWS", table_rows)
    rng = np.random.default_rng(23)
    steps, num_blocks = _index_path_steps(rng)
    buckets = [b.groups for _, batches in steps for b in batches]
    assert sorted(set(buckets)) == list(gf.FOLD_GROUP_BUCKETS)
    assert buckets == [16, 16, 16, 1, 16, 4]
    pool, kind = _random_pool(form, num_blocks, rng)
    old, new, expect = pool, pool, pool
    for groups, batches in steps:
        for batch in batches:
            old = _fold_with_jax(old, kind, batch)
        new = _fold_with_table(new, kind, batches)
        expect = _expected_after_fold(expect, kind, groups)
    np.testing.assert_array_equal(new.view(np.uint8), old.view(np.uint8))
    np.testing.assert_array_equal(new, expect)
    assert not np.array_equal(new, pool)


def test_fold_batches_cut_and_pad_to_buckets():
    groups = [gf.FoldGroup(land=(1, 2, 3, 4), out=(1, 2, 3, 4))] * 70
    batches = gf.build_fold_batches(4, groups)
    assert [(b.groups, b.num_land, b.num_writes) for b in batches] == [
        (16, 64, 64)
    ] * 4 + [(16, 24, 24)]
    assert not batches[-1].land[24:].any()
    assert [b.groups for b in gf.build_fold_batches(4, groups[:3])] == [4]
    assert [b.groups for b in gf.build_fold_batches(4, groups[:1])] == [1]


# ---------------------------------------------------------------------------
# The per-load plan.
# ---------------------------------------------------------------------------


def _table(n, base=100):
    return list(range(base, base + n))


@pytest.mark.parametrize(
    "num_tokens", [1, 1023, 1024, 4095, 4096, 4097, 17_306, 131_071]
)
@pytest.mark.parametrize("prefix_pages", [0, 1, 2, 3, 4, 5, 7, 8])
def test_plan_covers_the_suffix_once_and_never_writes_the_prefix(
    num_tokens, prefix_pages
):
    dst_page = PAGE * 4
    expected = math.ceil(num_tokens / dst_page)
    if prefix_pages >= expected:
        pytest.skip("a full local hit loads nothing")
    head, tail = gf.fold_scratch_counts(
        fold=4,
        num_tokens=num_tokens,
        dst_page_tokens=dst_page,
        prefix_pages=prefix_pages,
    )
    assert 0 <= head <= 3 and 0 <= tail <= 3
    table = _table(expected)
    scratch = _table(head + tail, base=900)
    plan = gf.plan_fold_load(
        fold=4,
        num_tokens=num_tokens,
        dst_page_tokens=dst_page,
        request_block_ids=table,
        prefix_pages=prefix_pages,
        scratch_block_ids=scratch,
    )
    groups = math.ceil(expected / 4)
    assert plan.wire_skip_pages == 4 * (prefix_pages // 4)
    assert len(plan.landing_block_ids) == 4 * groups - plan.wire_skip_pages
    assert len(plan.groups) == groups - prefix_pages // 4
    assert sorted(plan.target_block_ids) == table[prefix_pages:]
    assert not set(plan.target_block_ids) & set(table[:prefix_pages])
    # Landing blocks are the suffix pages plus scratch, each once.
    assert sorted(plan.landing_block_ids) == sorted(table[prefix_pages:] + scratch)
    for group in plan.groups:
        for land, out in zip(group.land, group.out):
            assert out == gf.NO_TARGET or out == land  # targets fold in place
            assert out != gf.NO_TARGET or land in scratch


def test_plan_refuses_a_short_lease():
    with pytest.raises(ValueError, match="needs 4 scratch"):
        gf.plan_fold_load(
            fold=4,
            num_tokens=5 * 1024,
            dst_page_tokens=1024,
            request_block_ids=_table(5),
            prefix_pages=1,
            scratch_block_ids=[900],
        )


# ---------------------------------------------------------------------------
# Spans through the planner, then the fold: every token where the decode
# writer reads it.
# ---------------------------------------------------------------------------


def test_fold_target_units_are_the_lanes_of_the_shard():
    assert glm_dcp_fold_target_units(
        src_rank=13, src_dcp_size=16, dst_dcp_size=4, dst_shards=16
    ) == (1, 5, 9, 13)
    assert glm_dcp_fold_target_units(
        src_rank=13, src_dcp_size=16, dst_dcp_size=8, dst_shards=8
    ) == (5,)


@pytest.mark.parametrize(
    ("num_tokens", "prefix_pages"),
    [
        (4096, 0),
        (5000, 0),
        (5000, 1),
        (3 * 4096 + 17, 2),
        (3 * 4096 + 17, 4),
        (3 * 4096 + 17, 7),
        (2 * 4096 - 1, 3),
    ],
)
def test_spans_and_fold_reproduce_the_decode_writer(num_tokens, prefix_pages):
    width = 8  # bytes a token in this golden
    live = PAGE * width
    src_blocks = math.ceil(num_tokens / (PAGE * SRC_DCP))
    rng = np.random.default_rng(num_tokens + prefix_pages)
    src_table = [int(b) for b in rng.permutation(src_blocks + 5)[:src_blocks]]
    dst_page = PAGE * 4
    expected = math.ceil(num_tokens / dst_page)
    head, tail = gf.fold_scratch_counts(
        fold=4,
        num_tokens=num_tokens,
        dst_page_tokens=dst_page,
        prefix_pages=prefix_pages,
    )
    ids = [int(b) for b in rng.permutation(expected + head + tail + 6)]
    dst_table, scratch = ids[:expected], ids[expected : expected + head + tail]
    num_dst_blocks = max(ids) + 1
    plan = gf.plan_fold_load(
        fold=4,
        num_tokens=num_tokens,
        dst_page_tokens=dst_page,
        request_block_ids=dst_table,
        prefix_pages=prefix_pages,
        scratch_block_ids=scratch,
    )

    def token_bytes(pos):
        return np.array([pos + 1, (pos * 7 + 3) & 0xFFFFFFFF], dtype="<u4").view(
            np.uint8
        )

    # Producer pages as its DCP16 writer fills them (filler past the prompt).
    src_pos = _writer_positions(num_tokens, SRC_DCP, src_table)
    src_pages = []
    for r in range(SRC_DCP):
        pages = np.full((max(src_table) + 1, live), 0xEE, dtype=np.uint8)
        for block in src_table:
            for s in range(PAGE):
                if src_pos[r][block, s] >= 0:
                    pages[block, s * width : (s + 1) * width] = token_bytes(
                        src_pos[r][block, s]
                    )
        src_pages.append(pages)
    # The decode: its prefix pages as the writer would hold them, the rest
    # zero; scratch zero.
    dst_pos = _writer_positions(num_tokens, 4, dst_table)
    dst_pages = []
    for unit in range(16):
        d = unit % 4
        pages = np.zeros((num_dst_blocks, live), dtype=np.uint8)
        for block in dst_table[:prefix_pages]:
            for s in range(PAGE):
                if dst_pos[d][block, s] >= 0:
                    pages[block, s * width : (s + 1) * width] = token_bytes(
                        dst_pos[d][block, s]
                    )
        dst_pages.append(pages)
    prefix_before = [p[dst_table[:prefix_pages]].copy() for p in dst_pages]

    tag_skip = plan.wire_skip_pages * live
    landing = plan.landing_block_ids
    coverage = [[[] for _ in landing] for _ in range(16)]
    declared = covered = clipped = 0
    for r in range(SRC_DCP):
        registration = lower_glm_dcp_fold_spans(
            tag="mla.nope",
            num_tokens=num_tokens,
            page_tokens=PAGE,
            src_dcp_size=SRC_DCP,
            dst_dcp_size=4,
            src_rank=r,
            live_bytes_per_block=live,
            block_ids=src_table,
            dst_shards=16,
        )
        declared += registration.declared_bytes
        for span in registration.spans:
            assert span.dst_unit_ordinal % 4 == r % 4
            clipped += min(max(tag_skip - span.dst_offset_bytes, 0), span.size_bytes)
            src_page = src_pages[r][registration.block_ids[span.src_block_ordinal]]
            for index, in_page, offset, take in _global_span_pieces(
                span, live=live, tag_skip=tag_skip
            ):
                assert index < len(landing), "span past the landing set"
                unit = span.dst_unit_ordinal
                dst_pages[unit][landing[index], in_page : in_page + take] = src_page[
                    offset : offset + take
                ]
                coverage[unit][index].append((in_page, in_page + take))
                covered += take
    assert covered + clipped == declared
    for unit in range(16):
        for index, intervals in enumerate(coverage[unit]):
            assert sorted(intervals) == [(0, live)], f"unit {unit} ordinal {index}"

    for unit in range(16):
        pages = dst_pages[unit]
        for group in plan.groups:
            folded = gf.fold_pages_reference(
                pages[list(group.land)].reshape(4, PAGE, width).copy(),
                gf.TOKEN_MAJOR,
                GEOM4,
            ).reshape(4, live)
            for h, block in enumerate(group.out):
                if block != gf.NO_TARGET:
                    pages[block] = folded[h]
        np.testing.assert_array_equal(
            pages[dst_table[:prefix_pages]], prefix_before[unit], err_msg="prefix"
        )
        d = unit % 4
        for block in dst_table:
            for s in range(PAGE):
                pos = dst_pos[d][block, s]
                if pos >= 0:
                    np.testing.assert_array_equal(
                        pages[block, s * width : (s + 1) * width],
                        token_bytes(pos),
                        err_msg=f"unit {unit} block {block} slot {s}",
                    )


def test_fold_lowering_fails_closed():
    kwargs = dict(
        tag="dsa.idx",
        num_tokens=5000,
        page_tokens=PAGE,
        src_dcp_size=16,
        dst_dcp_size=4,
        src_rank=3,
        live_bytes_per_block=33 * 4 * PAGE,
        block_ids=[7, 9],
        dst_shards=16,
    )
    lower_glm_dcp_fold_spans(**kwargs)
    for overrides, message in [
        (dict(block_ids=[7]), "expected 2"),
        (dict(dst_dcp_size=16), "src_dcp_size > dst_dcp_size"),
        (dict(dst_dcp_size=3), "must divide"),
        (dict(dst_shards=6), "multiple of"),
        (dict(src_rank=16), "outside"),
    ]:
        with pytest.raises(ValueError, match=message):
            lower_glm_dcp_fold_spans(**{**kwargs, **overrides})


def test_one_lane_lowering_lands_every_ordinal_once_on_one_unit_a_shard():
    live, pages = 1000, 3
    landed = {}
    for src_rank in range(16):
        registration = lower_glm_dcp_fold_spans(
            tag="mla.nope",
            num_tokens=pages * PAGE * 16 - 5,
            page_tokens=PAGE,
            src_dcp_size=16,
            dst_dcp_size=4,
            src_rank=src_rank,
            live_bytes_per_block=live,
            block_ids=list(range(pages)),
            dst_shards=16,
            one_lane=True,
        )
        assert {span.dst_unit_ordinal for span in registration.spans} == {src_rank % 4}
        assert registration.declared_bytes == pages * live
        for span in registration.spans:
            key = (span.dst_unit_ordinal, span.dst_offset_bytes // live)
            assert key not in landed
            landed[key] = (src_rank, span.src_block_ordinal)
    # Unit ordinal d (shard d) gets landing ordinal 4j + q from rank d + 4q.
    assert landed == {
        (d, 4 * j + q): (d + 4 * q, j)
        for d in range(4)
        for j in range(pages)
        for q in range(4)
    }


# ---------------------------------------------------------------------------
# Chunk digests (the transfer check).
# ---------------------------------------------------------------------------


def test_chunk_digests_follow_the_fold_and_tell_chunks_apart():
    rng = np.random.default_rng(3)
    forms = ["nope", "rope_packed", "idx_sal"]
    pools = [_random_pool(form, 8, rng) for form in forms]
    kinds = [kind for _, kind in pools]
    # Fold block group 0..3 into 4..7 per pool.
    folded = [gf.fold_pages_reference(pool[:4], kind, GEOM4) for pool, kind in pools]
    src = np.stack(
        [
            gf.chunk_digests_reference([p[q] for p, _ in pools], kinds, GEOM4)
            for q in range(4)
        ]
    )
    order = gf.fold_token_order(GEOM4)
    for h in range(4):
        dst = gf.chunk_digests_reference([f[h] for f in folded], kinds, GEOM4)
        for c in range(GEOM4.chunks_per_page):
            flat = order[h, c * INTERLEAVE] // INTERLEAVE
            q, m = divmod(int(flat), GEOM4.chunks_per_page)
            assert dst[c] == src[q, m]
    assert len(set(src.reshape(-1).tolist())) == src.size
    dev = np.asarray(
        gf.chunk_digests_jax([jnp.asarray(p[:4]) for p, _ in pools], kinds, GEOM4)
    )
    np.testing.assert_array_equal(dev, src)
