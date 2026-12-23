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
"""DeepSeek-V4.1 (v2 kernels) pool manifest: the byte contract with the kernels.

The Raiden transfer copies one slab per (cache group, storage) and page: the
union of the group's per-layer page extents inside a block. Those extents are
only correct when the per-layer row order is the order the kernels actually
write, which for the v2 kernels differs from the upstream view shape in two
places:

* CSA2 SWA pages hold token pairs (`write_swa_word_pool`): tokens 2p and
  2p + 1 of a page share word rows 4p .. 4p + 3, interleaved in the low and
  high 16 bits of each int32 word.
* The compressor state is a ring (`CircularBufferSpec`): one block per
  request, slot = position % capacity, never paged by tokens.

These tests derive token -> byte offsets from the kernel formulas and check the
manifest against them, so a layout drift fails here rather than as a wrong
answer on a live P/D pair.
"""

import types

import pytest
import torch

from vllm_torchtpu.distributed.kv_transfer import tpu_connector
from vllm_torchtpu.distributed.kv_transfer.raiden import pool_manifest as rpm
from vllm_torchtpu.distributed.kv_transfer.raiden.byte_spans import lower_dsv4_row_spans

PAGE_BYTES = 32768
NUM_BLOCKS = 4
ROWS = NUM_BLOCKS * PAGE_BYTES // 512
ATTN = "model.layers.2.attn"
SWA = f"{ATTN}.swa_cache"
STATE = f"{ATTN}.compressor.state_cache"
IDX = f"{ATTN}.indexer.k_cache"


def _spec(block_size, tokens_per_state=1):
    return types.SimpleNamespace(block_size=block_size, tokens_per_state=tokens_per_state)


def _group(name, spec):
    return types.SimpleNamespace(layer_names=[name], kv_cache_spec=spec)


def _materialization(*, csa2=True):
    main = torch.zeros((ROWS, 128), dtype=torch.int32)
    scale = torch.zeros((ROWS,), dtype=torch.float32)
    # (shape, dtype, block stride bytes, byte offset in the shared pool).
    layouts = {
        SWA: ((NUM_BLOCKS, 32, 512), torch.bfloat16, PAGE_BYTES, 0),
        ATTN: ((NUM_BLOCKS, 64, 512), torch.uint8, PAGE_BYTES, 0),
        STATE: ((NUM_BLOCKS, 8, 1024), torch.float32, PAGE_BYTES, 0),
        IDX: ((NUM_BLOCKS, 128, 256), torch.uint8, PAGE_BYTES, 0),
    }
    named = {name: torch.empty(0) for name in layouts}
    materialized = types.SimpleNamespace(
        native_cache_layouts=layouts,
        native_raw_cache={name: main for name in layouts},
        rope_pools={},
        scale_pools={ATTN: scale},
        csa2_layers=frozenset({ATTN}) if csa2 else frozenset(),
    )
    groups = [
        _group(SWA, _spec(32)),
        _group(ATTN, _spec(128, tokens_per_state=2)),
        _group(STATE, _spec(8)),
        _group(IDX, _spec(256, tokens_per_state=2)),
    ]
    return named, groups, [main, scale], materialized


def _build(csa2=True):
    named, groups, raw, materialized = _materialization(csa2=csa2)
    return rpm.build_dsv4_pool_manifest(
        named_kv_caches=named,
        kv_cache_groups=groups,
        raw_tensors=raw,
        dsv41_materialized_kv=materialized,
    )


def _layer_pools(named, groups, raw, materialized):
    """The per-(layer, array) pools the slabs are folded from."""
    pools, _ = rpm._dsv41_layer_pools(
        named_kv_caches=named,
        kv_cache_groups=groups,
        raw_tensors=raw,
        materialized=materialized,
    )
    return types.SimpleNamespace(pools=pools)


def _pool(manifest, tag):
    (pool,) = [pool for pool in manifest.pools if pool.tag == tag]
    return pool


def _live_byte_ranges(pool, block, num_tokens, page_tokens):
    """Byte ranges of the shared pool a transfer of ``num_tokens`` ships."""
    registration = lower_dsv4_row_spans(
        tag=pool.tag,
        num_tokens=num_tokens,
        transfer_rank=0,
        parallelism=1,
        page_tokens=page_tokens,
        live_bytes_per_block=pool.live_bytes_per_block,
        row_bytes=pool.regions[0].unit_bytes,
        block_ids=[block],
    )
    return [
        (
            pool.base_offset_bytes + block * pool.block_stride_bytes + span.src_offset_bytes,
            pool.base_offset_bytes
            + block * pool.block_stride_bytes
            + span.src_offset_bytes
            + span.size_bytes,
        )
        for span in registration.spans
    ]


def _covered(ranges, start, size):
    return any(lo <= start and start + size <= hi for lo, hi in ranges)


def swa_token_bytes(block, token, page_tokens=32):
    """Where `write_swa_word_pool` puts token ``token`` of page ``block``.

    `_pack_native` (kernels/mla/paged_swa.py): with record = block * P +
    token, the token's 512 BF16 values are in physical word rows
    4 * (record // 2) + k, k = 0..3, 512 bytes per row (one 16-bit half of
    each word).
    """
    record = block * page_tokens + token
    return [((4 * (record // 2) + k) * 512, 512) for k in range(4)]


def test_swa_token_pair_pages_ship_whole_in_their_slab():
    layer = _pool(_layer_pools(*_materialization(csa2=True)), "dsv4.swa.pair.g0")
    assert layer.regions[0].unit_bytes == 2048 and layer.regions[0].num_units == 16
    swa = _pool(_build(csa2=True), "dsv4.slab.s0.g0")
    assert swa.base_offset_bytes == 0 and swa.block_stride_bytes == PAGE_BYTES
    assert (swa.regions[0].unit_bytes, swa.regions[0].num_units) == (32 * 1024, 1)

    # Every partial page length ships the whole page, so every byte the kernel
    # wrote for any token of the page is inside the transferred range.
    block = 3
    for live in range(1, 33):
        ranges = _live_byte_ranges(swa, block, live, 32)
        assert ranges == [(block * PAGE_BYTES, block * PAGE_BYTES + 32 * 1024)]
        for token in range(32):
            assert all(
                _covered(ranges, start, size)
                for start, size in swa_token_bytes(block, token)
            ), (live, token)


@pytest.mark.parametrize("live", [1, 2, 31, 63, 64])
def test_swa_transfer_round_trips_through_the_word_pool_writer(live):
    """Write a page with the CPU reference of the CSA2 SWA writer, copy only
    the bytes the manifest declares live into a pool of stale bytes, and read
    the live tokens back with the CSA2 SWA reader."""
    from vllm_torchtpu.models.vllm.deepseek_v41.v2.cache import PagedCacheRows

    page_tokens, num_blocks, block = 64, 4, 2
    stride = page_tokens * 1024
    layout = ((num_blocks, page_tokens, 512), torch.bfloat16, stride, 0)
    rows = num_blocks * stride // 512
    swa_layer = "model.layers.3.attn.swa_cache"
    src = torch.zeros((rows, 128), dtype=torch.int32)
    # Stale bytes on the receiver: FP8 / FP32 data of an earlier owner of the
    # block, which decode to NaN when read as BF16.
    dst = torch.full((rows, 128), -1, dtype=torch.int32)
    values = torch.randn(live, 512).to(torch.bfloat16)
    slots = block * page_tokens + torch.arange(live)
    PagedCacheRows(src, layout, swa_words=True).write(slots, values)

    manifest = rpm.build_dsv4_pool_manifest(
        named_kv_caches={swa_layer: torch.empty(0)},
        kv_cache_groups=[_group(swa_layer, _spec(page_tokens))],
        raw_tensors=[src],
        dsv41_materialized_kv=types.SimpleNamespace(
            native_cache_layouts={swa_layer: layout},
            native_raw_cache={swa_layer: src},
            rope_pools={},
            scale_pools={},
            csa2_layers=frozenset(),
            swa_word_layers=frozenset({swa_layer}),
        ),
    )
    src_bytes, dst_bytes = src.view(torch.uint8).flatten(), dst.view(torch.uint8).flatten()
    for pool in manifest.pools:
        for lo, hi in _live_byte_ranges(pool, block, live, page_tokens):
            dst_bytes[lo:hi] = src_bytes[lo:hi]

    received = PagedCacheRows(dst, layout, swa_words=True)[
        torch.full((live,), block), torch.arange(live)
    ]
    assert torch.equal(received.view(torch.int16), values.view(torch.int16))


def test_swa_without_csa2_keeps_the_view_rows():
    manifest = _layer_pools(*_materialization(csa2=False))
    swa = _pool(manifest, "dsv4.swa.g0")
    assert swa.regions[0].unit_bytes == 1024 and swa.regions[0].num_units == 32


def test_compressor_ring_pool_is_one_whole_block():
    manifest = _build()
    ring = _pool(manifest, "dsv4.slab.s0.g2")
    assert ring.live_bytes_per_block == PAGE_BYTES
    assert ring.regions[0].unit_bytes == PAGE_BYTES and ring.regions[0].num_units == 1
    # The connector lowers a slot group with num_tokens == page_tokens: the
    # whole block travels regardless of the request length.
    block = 2
    ranges = _live_byte_ranges(ring, block, 8, 8)
    assert ranges == [(block * PAGE_BYTES, (block + 1) * PAGE_BYTES)]


def test_csa2_records_and_scales_share_one_block_table():
    manifest = _build()
    nope = _pool(manifest, "dsv4.slab.s0.g1")
    scale = _pool(manifest, "dsv4.slab.s1.g1")
    assert nope.storage_index == 0 and scale.storage_index == 1
    assert nope.regions[0].unit_bytes == 64 * 512 and nope.regions[0].num_units == 1
    assert scale.regions[0].unit_bytes == 64 * 4 and scale.regions[0].num_units == 1
    assert scale.block_stride_bytes == PAGE_BYTES // 128
    # 13 tokens at ratio 2 are 7 records; the tail page ships all 64 rows of
    # both pools.
    assert _live_byte_ranges(nope, 1, 13, 128) == [(PAGE_BYTES, 2 * PAGE_BYTES)]
    assert _live_byte_ranges(scale, 1, 13, 128) == [(256, 512)]


def _layer_pools_with(materialized_overrides):
    named, groups, raw, materialized = _materialization()
    for key, value in materialized_overrides.items():
        setattr(materialized, key, value)
    return _layer_pools(named, groups, raw, materialized)


def test_layer_without_csa2_keeps_token_rows():
    """A layer whose attention does not run CSA2 (`_csa2=False`, e.g. the two
    compressor-less layers 0..1 of V4.1 Flash with a BF16 KV cache) keeps
    token-major 1024-byte SWA rows even while CSA2 layers write token pairs."""
    manifest = _layer_pools_with(
        {"csa2_layers": frozenset({"model.layers.9.attn"})}
    )
    swa = _pool(manifest, "dsv4.swa.g0")
    assert swa.regions[0].unit_bytes == 1024 and swa.regions[0].num_units == 32


def test_exact_swa_word_flag_wins_over_owner_heuristic():
    pairs = _layer_pools_with(
        {"csa2_layers": frozenset(), "swa_word_layers": frozenset({SWA})}
    )
    assert "dsv4.swa.pair.g0" in {p.tag for p in pairs.pools}
    rows = _layer_pools_with(
        {
            "csa2_layers": frozenset({ATTN}),
            "swa_word_layers": frozenset({"model.layers.9.attn.swa_cache"}),
        }
    )
    assert _pool(rows, "dsv4.swa.g0").regions[0].unit_bytes == 1024


def test_ring_groups_are_slot_groups_in_the_transfer_plan():
    from vllm.v1.kv_cache_interface import CircularBufferSpec

    ring_spec = CircularBufferSpec.__new__(CircularBufferSpec)
    object.__setattr__(ring_spec, "block_size", 8)
    groups = [
        _group(SWA, types.SimpleNamespace(block_size=32, sliding_window=128)),
        _group(ATTN, types.SimpleNamespace(block_size=128)),
        _group(STATE, ring_spec),
    ]
    plan = tpu_connector._stage3_transfer_groups(groups, multi_group=True)
    assert [group.slot for group in plan] == [False, False, True]
    assert plan[2].window_tokens is None and plan[2].page_tokens == 8
    assert plan[0].window_tokens == 128


@pytest.mark.parametrize("ids", [[], [0], [17, 18], [0, 17]])
def test_slot_block_rejects_missing_null_or_multiple_blocks(ids):
    """A ring-buffer group hands over exactly one live block; anything else
    is an allocator-contract change that must fail loudly, not be trimmed."""
    with pytest.raises(ValueError):
        tpu_connector._stage3_slot_block(ids, group_label="g2")


def test_slot_block_accepts_exactly_one_block():
    assert tpu_connector._stage3_slot_block([17], group_label="g2") == [17]


def test_dsv4_receive_plan_follows_the_pool_plan_order():
    """Both consumer paths build the receive plan from one helper: tags in
    plan order, each tag's destination pages = its group's live pages."""
    worker = tpu_connector.TPURaidenConnectorWorker.__new__(
        tpu_connector.TPURaidenConnectorWorker
    )
    worker._stage3_dsv4_transfer_groups = (
        tpu_connector._Stage3TransferGroup(cache_group_index=0, page_tokens=32,
                                           window_tokens=128),
        tpu_connector._Stage3TransferGroup(cache_group_index=1, page_tokens=8,
                                           slot=True),
    )
    worker._stage3_dsv4_plan = (
        types.SimpleNamespace(tag="dsv4.swa.pair.g0", plan_position=0, page_tokens=32),
        types.SimpleNamespace(tag="dsv4.state.csa.g1", plan_position=1, page_tokens=8),
    )
    # 160 tokens, window 128: the first page (tokens 0..31) is behind the
    # window and already the null block.
    req_meta = types.SimpleNamespace(group_block_ids=[[0, 11, 12, 13, 14], [7]])
    tags, blocks, counts = worker._stage3_dsv4_receive_plan(req_meta, 160, "r1")
    assert tags == ["dsv4.swa.pair.g0", "dsv4.state.csa.g1"]
    assert blocks == [11, 12, 13, 14, 7]
    assert counts == [4, 1]



def _skip_groups():
    return (
        tpu_connector._Stage3TransferGroup(
            cache_group_index=0, page_tokens=32, window_tokens=128,
            prefix_cacheable=False,
        ),
        tpu_connector._Stage3TransferGroup(cache_group_index=1, page_tokens=128),
        tpu_connector._Stage3TransferGroup(cache_group_index=2, page_tokens=64),
        tpu_connector._Stage3TransferGroup(
            cache_group_index=3, page_tokens=8, slot=True, prefix_cacheable=False,
        ),
    )


def _skip_worker():
    worker = tpu_connector.TPURaidenConnectorWorker.__new__(
        tpu_connector.TPURaidenConnectorWorker
    )
    worker._stage3_dsv4_transfer_groups = _skip_groups()
    worker._stage3_dsv4_plan = (
        types.SimpleNamespace(tag="dsv4.swa.g0", plan_position=0, page_tokens=32,
                              live_bytes_per_block=4096),
        types.SimpleNamespace(tag="dsv4.csa.nope.r2.g1", plan_position=1,
                              page_tokens=128, live_bytes_per_block=1000),
        types.SimpleNamespace(tag="dsv4.csa.rope.scale.r2.g1", plan_position=1,
                              page_tokens=128, live_bytes_per_block=10),
        types.SimpleNamespace(tag="dsv4.idx.r1.g2", plan_position=2,
                              page_tokens=64, live_bytes_per_block=500),
        types.SimpleNamespace(tag="dsv4.state.csa.g3", plan_position=3,
                              page_tokens=8, live_bytes_per_block=64),
    )
    return worker


def test_dsv4_prefix_hit_skips_only_the_cacheable_groups_hit_pages():
    """A decode-local hit of 512 tokens drops those pages of the
    prefix-cacheable groups (destination pages and producer bytes alike);
    the SWA window and the ring slot at the producer's length travel whole."""
    worker = _skip_worker()
    # 1023 tokens: SWA window 128 at 32/page keeps pages 28..31 (24 nulls).
    req_meta = types.SimpleNamespace(
        skip_tokens=512,
        group_block_ids=[
            [0] * 28 + [41, 42, 43, 44],
            [101, 102, 103, 104, 105, 106, 107, 108],
            list(range(201, 217)),
            [7],
        ],
    )
    tags, blocks, counts = worker._stage3_dsv4_receive_plan(req_meta, 1023, "r1")
    assert tags == [pool.tag for pool in worker._stage3_dsv4_plan]
    assert counts == [4, 4, 4, 8, 1]
    assert blocks == ([41, 42, 43, 44] + [105, 106, 107, 108] * 2
                      + list(range(209, 217)) + [7])
    assert worker._stage3_dsv4_skip_bytes(req_meta, 1023) == [0, 4000, 40, 4000, 0]


def test_dsv4_load_without_hit_is_unchanged():
    worker = _skip_worker()
    req_meta = types.SimpleNamespace(
        skip_tokens=0,
        group_block_ids=[[0] * 28 + [41, 42, 43, 44], list(range(101, 109)),
                         list(range(201, 217)), [7]],
    )
    _, blocks, counts = worker._stage3_dsv4_receive_plan(req_meta, 1023, "r1")
    assert counts == [4, 8, 8, 16, 1]
    assert worker._stage3_dsv4_skip_bytes(req_meta, 1023) == [0, 0, 0, 0, 0]


@pytest.mark.parametrize("num_pages", [1, 3, 8, 9, 545])
@pytest.mark.parametrize("hit_pages", [0, 1, 2])
def test_sliced_slab_moves_each_page_once(num_pages, hit_pages):
    """Producer runs and consumer runs of a sliced slab name the same pages:
    the slices partition the prompt, and a local hit clips only its pages."""
    if hit_pages >= num_pages:
        pytest.skip("a hit never covers the whole prompt")
    worker = _skip_worker()
    base = worker._stage3_dsv4_plan[1]
    worker._stage3_dsv4_plan = tuple(
        types.SimpleNamespace(**{**vars(base), "tag": f"dsv4.slab.s0.p{i}.g1"})
        for i in range(rpm.DSV41_SLAB_SLICES)
    )
    num_tokens = num_pages * 128 - 1
    table = list(range(1000, 1000 + num_pages))
    req_meta = types.SimpleNamespace(
        skip_tokens=hit_pages * 128, group_block_ids=[[], table, [], []]
    )
    worker._stage3_dsv4_group_blocks = lambda *_: [
        None, tpu_connector._Stage3Dsv4GroupPages(table, num_tokens)
    ]
    carried = worker._stage3_dsv4_pool_pages(req_meta, num_tokens)
    assert [p for _, group in carried for p in group.pages] == table
    assert sum(group.num_tokens for _, group in carried) == num_tokens

    tags, blocks, counts = worker._stage3_dsv4_receive_plan(req_meta, num_tokens, "r")
    skips = worker._stage3_dsv4_skip_bytes(req_meta, num_tokens)
    assert blocks == table[hit_pages:]
    sent = {pool.tag: len(group.pages) for pool, group in carried}
    assert [sent[tag] for tag in tags] == [
        count + skip // 1000 for count, skip in zip(counts, skips, strict=True)
    ]


def _skip_scheduler(replay=True, prefix_aware=True):
    scheduler = tpu_connector.TPURaidenConnectorScheduler.__new__(
        tpu_connector.TPURaidenConnectorScheduler
    )
    scheduler._stage3_transfer_groups = _skip_groups()
    scheduler._stage3_bounded_replay = replay
    scheduler._stage3_prefix_aware_load_enabled = prefix_aware
    scheduler._stage3_exact_load_reqs = {"dst-1"}
    return scheduler


def test_exact_loads_need_bounded_replay_and_prefix_aware_loads():
    assert _skip_scheduler()._stage3_exact_loads_enabled()
    assert not _skip_scheduler(replay=False)._stage3_exact_loads_enabled()
    assert not _skip_scheduler(prefix_aware=False)._stage3_exact_loads_enabled()
    scheduler = _skip_scheduler()
    assert scheduler.skips_prefix_replay(types.SimpleNamespace(request_id="dst-1"))
    assert not scheduler.skips_prefix_replay(types.SimpleNamespace(request_id="x"))


@pytest.mark.parametrize(
    "skip,external,ok",
    [
        (512, 511, True),
        (0, 1023, True),
        # Rounded load: does not end at the producer's length.
        (512, 256, False),
        # Local hit not aligned to group 1's 128-token pages.
        (576, 447, False),
    ],
)
def test_dsv4_skip_reason(skip, external, ok):
    reason = _skip_scheduler()._stage3_dsv4_skip_reason(skip, external, 1023)
    assert (reason is None) == ok, reason


def test_index_k_pages_travel_as_whole_halfplane_owner_rows():
    """Halfplane Index-K packs records 2r and 2r+1 into the low and high 16
    bits of owner row r, so a partial tail must ship whole owner rows: half
    a row would carry only half the channels of its records."""
    pool = _pool(_layer_pools(*_materialization()), "dsv4.idx.r2.g3")
    (region,) = pool.regions
    assert (region.unit_bytes, region.num_units) == (512, 64)
    assert pool.live_bytes_per_block == PAGE_BYTES
    # 6 tokens at 2 tokens per record = 3 records: owner rows 0 and 1, where
    # row 1 holds record 2 in its low halfplanes.
    base = pool.base_offset_bytes + pool.block_stride_bytes
    assert _live_byte_ranges(pool, 1, 6, 256) == [(base, base + 2 * 512)]


PRIVATE_SWA_PAGES = 7


def _build_private_swa():
    """The CSA2 SWA cache in its own window-sized BF16 pool (DeepseekV41SWAManager)."""
    named, groups, raw, materialized = _materialization()
    swa_owner = torch.zeros((PRIVATE_SWA_PAGES, 32, 512), dtype=torch.bfloat16)
    materialized.native_cache_layouts[SWA] = (
        (PRIVATE_SWA_PAGES, 32, 512),
        torch.bfloat16,
        32 * 512 * 2,
        0,
    )
    materialized.native_raw_cache[SWA] = swa_owner
    return rpm.build_dsv4_pool_manifest(
        named_kv_caches=named,
        kv_cache_groups=groups,
        raw_tensors=[*raw, swa_owner],
        dsv41_materialized_kv=materialized,
    )


def test_private_swa_pool_moves_whole_pages_with_its_own_block_count():
    manifest = _build_private_swa()
    swa = _pool(manifest, "dsv4.slab.s2.g0")
    page = 32 * 512 * 2
    assert swa.num_blocks == PRIVATE_SWA_PAGES
    assert swa.storage_index != _pool(manifest, "dsv4.slab.s0.g1").storage_index
    assert (swa.regions[0].unit_bytes, swa.regions[0].num_units) == (page, 1)
    # The XLA tiling interleaves rows inside the page, so even a partial page
    # ships whole.
    assert _live_byte_ranges(swa, 3, 5, 32) == [(3 * page, 4 * page)]
    # The other groups keep the shared pool's block count.
    assert _pool(manifest, "dsv4.slab.s0.g1").num_blocks == NUM_BLOCKS


def test_block_counts_must_agree_within_a_group_only():
    def manifest(*pools):
        return types.SimpleNamespace(
            pools=[types.SimpleNamespace(tag=t, num_blocks=n) for t, n in pools]
        )

    rpm._check_dsv4_group_block_counts(
        manifest(("dsv4.swa.g0", 7), ("dsv4.csa.nope.r2.g1", 4))
    )
    with pytest.raises(rpm.ManifestError, match="group 1 disagree"):
        rpm._check_dsv4_group_block_counts(
            manifest(("dsv4.csa.nope.r2.g1", 4), ("dsv4.csa.rope.scale.r2.g1", 5))
        )


def test_packed_fp8_index_pages_move_as_whole_owner_rows():
    named, groups, raw, materialized = _materialization()
    records = 64
    materialized.native_cache_layouts[IDX] = (
        (NUM_BLOCKS, records, rpm.DSV41_PACKED_FP8_INDEX_RECORD_BYTES),
        torch.uint8,
        PAGE_BYTES,
        0,
    )
    manifest = rpm.build_dsv4_pool_manifest(
        named_kv_caches=named,
        kv_cache_groups=groups,
        raw_tensors=raw,
        dsv41_materialized_kv=materialized,
    )
    idx = _pool(manifest, "dsv4.slab.s0.g3")
    page = -(-records * 132 // 512) * 512
    assert (idx.regions[0].unit_bytes, idx.regions[0].num_units) == (page, 1)
    assert idx.live_bytes_per_block == page
    assert _live_byte_ranges(idx, 2, 3, 256) == [
        (2 * PAGE_BYTES, 2 * PAGE_BYTES + page)
    ]


def test_block_outer_shared_swa_and_uniform_ring_groups():
    """Under the block-outer (BLHNC) layout (#3045), several SWA layers share a
    single cache group whose block stride is multiple 64 KiB pages, and ring
    state caches are wrapped in UniformTypeKVCacheSpecs."""
    from vllm.v1.kv_cache_interface import CircularBufferSpec, UniformTypeKVCacheSpecs

    from vllm_torchtpu.distributed.kv_transfer import tpu_connector as tc

    swa_page_rows = 64
    swa_page_bytes = swa_page_rows * 1024
    block_stride = 8 * swa_page_bytes  # 512 KiB block-outer stride
    total_rows = (NUM_BLOCKS * block_stride) // 512
    shared_raw = torch.zeros((total_rows, 128), dtype=torch.int32)
    scale_raw = torch.zeros((total_rows,), dtype=torch.float32)

    swa_l0 = "model.layers.0.self_attn.swa_cache"  # token-major
    swa_l2 = "model.layers.2.self_attn.swa_cache"  # CSA2 token pairs
    swa_l3 = "model.layers.3.self_attn.swa_cache"  # CSA2 token pairs
    ring_l2 = "model.layers.2.self_attn.compressor.state_cache"
    ring_l8 = "model.layers.8.self_attn.compressor.state_cache"

    named = {
        swa_l0: torch.zeros((NUM_BLOCKS, 1, swa_page_rows, 512), dtype=torch.bfloat16),
        swa_l2: torch.zeros((NUM_BLOCKS, 1, swa_page_rows, 512), dtype=torch.bfloat16),
        swa_l3: torch.zeros((NUM_BLOCKS, 1, swa_page_rows, 512), dtype=torch.bfloat16),
        ring_l2: torch.zeros((NUM_BLOCKS, 1, 8, 1024), dtype=torch.float32),
        ring_l8: torch.zeros((NUM_BLOCKS, 1, 8, 1024), dtype=torch.float32),
    }
    layouts = {
        swa_l0: ((NUM_BLOCKS, swa_page_rows, 512), torch.bfloat16, block_stride, 0),
        swa_l2: (
            (NUM_BLOCKS, swa_page_rows, 512),
            torch.bfloat16,
            block_stride,
            swa_page_bytes,
        ),
        swa_l3: (
            (NUM_BLOCKS, swa_page_rows, 512),
            torch.bfloat16,
            block_stride,
            2 * swa_page_bytes,
        ),
        ring_l2: ((NUM_BLOCKS, 8, 1024), torch.float32, block_stride, 0),
        ring_l8: ((NUM_BLOCKS, 8, 1024), torch.float32, block_stride, 32768),
    }
    materialized = types.SimpleNamespace(
        native_cache_layouts=layouts,
        native_raw_cache=dict.fromkeys(named, shared_raw),
        scale_pools={},
        csa2_layers=frozenset({"model.layers.2.self_attn", "model.layers.3.self_attn"}),
        swa_word_layers=frozenset({swa_l2, swa_l3}),
    )
    swa_spec = types.SimpleNamespace(
        block_size=swa_page_rows, sliding_window=128, tokens_per_state=1
    )
    ring_leaf = CircularBufferSpec(
        block_size=8, num_kv_heads=1, head_size=1024, head_size_v=0, dtype=torch.float32
    )
    ring_group_spec = UniformTypeKVCacheSpecs(
        block_size=8, kv_cache_specs={ring_l2: ring_leaf, ring_l8: ring_leaf}
    )
    groups = [
        types.SimpleNamespace(
            kv_cache_spec=swa_spec, layer_names=[swa_l0, swa_l2, swa_l3]
        ),
        types.SimpleNamespace(
            kv_cache_spec=ring_group_spec, layer_names=[ring_l2, ring_l8]
        ),
    ]

    layers = _layer_pools(named, groups, [shared_raw, scale_raw], materialized)
    # 1 token-major SWA pool + 2 token-pair SWA pools + 2 ring pools = 5 pools
    assert len(layers.pools) == 5
    pair_entries = [p for p in layers.pools if p.tag == "dsv4.swa.pair.g0"]
    assert [p.base_offset_bytes for p in pair_entries] == [
        swa_page_bytes,
        2 * swa_page_bytes,
    ]
    # One slab per group: the three SWA pages back to back, and both rings.
    manifest = rpm.build_dsv4_pool_manifest(
        named_kv_caches=named,
        kv_cache_groups=groups,
        raw_tensors=[shared_raw, scale_raw],
        dsv41_materialized_kv=materialized,
    )
    assert [
        (p.tag, p.base_offset_bytes, p.live_bytes_per_block) for p in manifest.pools
    ] == [
        ("dsv4.slab.s0.g0", 0, 3 * swa_page_bytes),
        ("dsv4.slab.s0.g1", 0, 2 * 32768),
    ]

    tgroups = tc._stage3_transfer_groups(groups, multi_group=True)
    assert len(tgroups) == 2
    assert tgroups[0].window_tokens == 128 and not tgroups[0].slot
    assert tgroups[1].slot is True and tgroups[1].window_tokens is None
    assert tgroups[1].prefix_cacheable is False



def _main_group():
    """A 256-token group like DeepSeek-V4.1's main one, in one block stride.

    Two FP8 CSA layers with FP32 scale companions and a halfplane indexer
    sit back to back in the shared word pool, so the group has 5 per-layer
    pools on 2 storages.
    """
    stride = 4 * PAGE_BYTES
    main = torch.zeros((NUM_BLOCKS * stride // 512, 128), dtype=torch.int32)
    scale = torch.zeros((main.shape[0],), dtype=torch.float32)
    attn = [f"model.layers.{i}.attn" for i in (4, 5)]
    idx = "model.layers.4.attn.indexer.k_cache"
    layouts = {
        attn[0]: ((NUM_BLOCKS, 64, 512), torch.uint8, stride, 0),
        attn[1]: ((NUM_BLOCKS, 64, 512), torch.uint8, stride, PAGE_BYTES),
        idx: ((NUM_BLOCKS, 128, 256), torch.uint8, stride, 2 * PAGE_BYTES),
    }
    materialized = types.SimpleNamespace(
        native_cache_layouts=layouts,
        native_raw_cache=dict.fromkeys(layouts, main),
        rope_pools={},
        scale_pools=dict.fromkeys(attn, scale),
        csa2_layers=frozenset(attn),
    )
    group = types.SimpleNamespace(
        layer_names=[*attn, idx], kv_cache_spec=_spec(256, tokens_per_state=1)
    )
    named = {name: torch.empty(0) for name in layouts}
    return named, [group], [main, scale], materialized


def _main_group_manifest():
    named, groups, raw, materialized = _main_group()
    return rpm.build_dsv4_pool_manifest(
        named_kv_caches=named,
        kv_cache_groups=groups,
        raw_tensors=raw,
        dsv41_materialized_kv=materialized,
    )


def test_main_group_ships_one_copy_per_page_per_storage():
    """Raiden copies once per (page, pool), so a group's copies per page are
    its pool count: 5 per-layer pools before, one slab per storage now."""
    assert len(_layer_pools(*_main_group()).pools) == 5
    manifest = _main_group_manifest()
    num_pages = 3
    copies = sum(
        len(
            lower_dsv4_row_spans(
                tag=pool.tag,
                num_tokens=num_pages * 256 - 100,
                transfer_rank=0,
                parallelism=1,
                page_tokens=256,
                live_bytes_per_block=pool.live_bytes_per_block,
                row_bytes=pool.regions[0].unit_bytes,
                block_ids=[0, 2, 3],
            ).spans
        )
        for pool in manifest.pools
    )
    assert copies == num_pages * len(manifest.storages) == 6


@pytest.mark.parametrize("block", [0, 3])
def test_slab_bytes_are_the_union_of_its_layers_pages(block):
    """A full page's slab ships exactly the bytes the per-layer pools
    shipped, so the receiver's live rows are bit-identical."""
    manifest = _main_group_manifest()
    layers = _layer_pools(*_main_group()).pools
    for slab in manifest.pools:
        union = set()
        for pool in layers:
            if pool.storage_index == slab.storage_index:
                for lo, hi in _live_byte_ranges(pool, block, 256, 256):
                    union.update(range(lo, hi))
        ((lo, hi),) = _live_byte_ranges(slab, block, 256, 256)
        assert set(range(lo, hi)) == union
        assert block * slab.block_stride_bytes <= lo
        assert hi <= (block + 1) * slab.block_stride_bytes


def test_slab_rejects_a_storage_paged_by_two_block_tables():
    region = rpm._dsv4_row_region(row_bytes=4096, num_rows=1)
    pools = [
        rpm.PoolEntry("dsv4.swa.g0", "a", 0, 0, 4096, 7, region, "int32"),
        rpm.PoolEntry("dsv4.hca.r1.g1", "b", 0, 0, 4096, 4, region, "int32"),
    ]
    with pytest.raises(rpm.ManifestError, match="another block-id"):
        rpm._dsv41_slab_pools(pools)
