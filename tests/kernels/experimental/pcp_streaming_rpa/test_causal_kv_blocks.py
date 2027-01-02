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
"""Causal-pass KV blocks in PCP RPA: two groups per online-softmax update
(causal_kv_groups, TPU_PCP_ATTN_CAUSAL_KV_GROUPS) and lighter causal masks
(causal_fast_blocks, TPU_PCP_ATTN_CAUSAL_FAST_BLOCKS).

On CPU: the schedule builder's block compaction, which blocks skip masks,
which causal kernel a trace builds and which updates its body traces (with
the one-group fallbacks and their log), and that the TPU cases take every
update path. On four TPU devices, with test_history_kv_blocks.py's PCP4 FP8
case builder: fast blocks give today's outputs bit for bit, two groups stay
within one bf16 ulp of each token's largest output, and the KV written to the
cache never changes.
"""

import collections
import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import vllm.logger as vllm_logger
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import (
    AbstractDevice,
    AbstractMesh,
    AxisType,
    Mesh,
    use_abstract_mesh,
)

from tests.log_capture import captured_records
from vllm_torchtpu.kernels.experimental.batched_rpa.configs import KVLayout
from vllm_torchtpu.kernels.experimental.pcp_streaming_rpa import (
    kernel as pcp_kernel,
)
from vllm_torchtpu.kernels.experimental.pcp_streaming_rpa.kernel import (
    current_kernel_name,
    history_kernel_name,
)
from vllm_torchtpu.kernels.experimental.pcp_streaming_rpa.schedule import (
    RuntimeScheduleField,
    TilePlanField,
    build_pcp_streaming_schedule_inputs_from_metadata_jax,
)
from vllm_torchtpu.kernels.experimental.pcp_streaming_rpa.wrapper import (
    PCP_AXIS_NAME,
    sharded_pcp_ragged_paged_attention,
)

from .test_history_kv_blocks import (
    HKV,
    HQ,
    PAGE,
    PCP,
    SM,
    D,
    _case,
    _record_pallas_names,
    _reference,
    _rel_l2,
    _run,
)

_CAUSAL_LOG = "PCP streaming attention causal block"
_TPU_7X_INFO = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)


def _causal_kernel(variant):
    return current_kernel_name(
        variant.get("causal_kv_groups", 1),
        variant.get("causal_fast_blocks", False),
        variant.get("lean", False),
    )


# --------------------------------------------------------------------------- #
# Schedule: the current pass in blocks of groups.
# --------------------------------------------------------------------------- #


def _schedule(histories, news, groups_per_block):
    kv_lens = np.asarray([h + n for h, n in zip(histories, news)], np.int32)
    cu = np.concatenate(([0], np.cumsum(news))).astype(np.int32)
    out = build_pcp_streaming_schedule_inputs_from_metadata_jax(
        kv_lens=kv_lens, page_indices=np.arange(len(news) * 8, dtype=np.int32),
        cu_q_lens=cu, distribution=np.asarray([0, 0, len(news)], np.int32),
        global_bucket_tokens=3072, local_kv_cache_num_blocks=64, page_size=PAGE,
        pcp_size=PCP, interleave_size=PAGE, q_block_size=256,
        current_groups_per_block=groups_per_block,
    )  # fmt: skip
    return [np.asarray(x) for x in out]


def test_schedule_compacts_the_current_pass_into_blocks_of_groups():
    # 1536 cold tokens: 384 rows per rank, a 256-row tile seeing 1024 tokens
    # (2 groups of 512) and a 128-row tile seeing 1536 (3). 512 tokens over
    # 1500 cached: one tile, a history boundary group and one fresh group (2).
    # 200 cold tokens: one group on ranks 0 and 1 (1). Blocks of two groups:
    # 1, 2 (the second holds one group), 1 and 1.
    histories, news = (0, 1500, 0), (1536, 512, 200)
    one = _schedule(histories, news, 1)
    two = _schedule(histories, news, 2)
    plan, tables, ids, starts, meta, h_ids, h_starts, h_meta = one
    active = int(meta[0])
    groups = plan[ids[0, :active], 0, TilePlanField.CURRENT_NUM_GROUPS]
    np.testing.assert_array_equal(groups, [2, 3, 2, 1])
    np.testing.assert_array_equal(starts[0, :active], [0, 2, 5, 7])
    np.testing.assert_array_equal(meta, [4, 8])
    # The blocks: same tiles, each tile's block count, compacted.
    np.testing.assert_array_equal(two[2], ids)
    np.testing.assert_array_equal(two[3][0, :active], [0, 1, 3, 4])
    np.testing.assert_array_equal(two[4], [4, 5])
    blocks = -(-groups // 2)
    np.testing.assert_array_equal(two[3][0, :active], np.cumsum(blocks) - blocks)
    # The tile plan keeps each tile's group count (the kernel stages group
    # block * 2 + sub-block from it), and the history pass is unchanged.
    for got, want in zip(two[:2] + two[5:], [plan, tables, h_ids, h_starts, h_meta]):
        np.testing.assert_array_equal(got, want)


def test_schedule_refuses_empty_blocks():
    with pytest.raises(ValueError, match="current_groups_per_block"):
        _schedule((0,), (512,), 0)


# --------------------------------------------------------------------------- #
# Which blocks skip masks (causal_fast_blocks).
# --------------------------------------------------------------------------- #

# A full 256-row Q tile on consumer rank 0 whose first query is at 4224.
_TILE = {"Q_GLOBAL_START": 4224, "Q_TILE_SIZE": 256}


def _group(start, valid=PAGE, req_id=0):
    return {"REQ_ID": req_id, "KV_GLOBAL_START": start, "KV_VALID_LEN": valid}


@pytest.mark.parametrize(
    ("rows", "page", "expected"),
    [
        # A page of one 128-token chunk ends at start + 127.
        pytest.param([_TILE | _group(4096)], 128, (True, True), id="before"),
        # Its last key at the first query's position: every row sees it.
        pytest.param([_TILE | _group(4097)], 128, (True, True), id="last_at_first"),
        pytest.param([_TILE | _group(4098)], 128, (True, False), id="last_after"),
        pytest.param([_TILE | _group(4224)], 128, (True, False), id="own_chunk"),
        pytest.param(
            [dict(_TILE, Q_TILE_SIZE=255) | _group(0)], 128, (False, False),
            id="partial_tile",
        ),
        pytest.param(
            [_TILE | _group(0, valid=127)], 128, (False, False), id="partial_group"
        ),
        pytest.param(
            [_TILE | _group(0, req_id=-1)], 128, (False, False), id="empty_entry"
        ),
        # Two groups: both must qualify.
        pytest.param([_TILE | _group(0), _group(512)], 128, (True, True), id="two"),
        pytest.param(
            [_TILE | _group(3584), _group(4608)], 128, (True, False),
            id="two_second_after",
        ),
        pytest.param(
            [_TILE | _group(3584), _group(0, valid=0, req_id=-1)], 128,
            (False, False), id="two_second_empty",
        ),
        # A 256-token page of two chunks ends at start + 512 + 127 (PCP4).
        pytest.param(
            [dict(_TILE, Q_GLOBAL_START=639) | _group(0, valid=256)], 256,
            (True, True), id="two_chunk_page_before",
        ),
        pytest.param(
            [dict(_TILE, Q_GLOBAL_START=638) | _group(0, valid=256)], 256,
            (True, False), id="two_chunk_page_after",
        ),
        # A fresh group holds one chunk, never a whole two-chunk page.
        pytest.param(
            [_TILE | _group(0, valid=128)], 256, (False, False),
            id="two_chunk_page_one_chunk",
        ),
    ],
)  # fmt: skip
def test_fast_blocks_are_the_blocks_every_row_sees(rows, page, expected):
    """full: the validity masks select everything (only the position mask is
    left); visible: so does the position mask. Either way the reduced update
    computes the masked one's bits, so a wrong answer here is a wrong result."""
    sched = np.zeros((1, len(rows), RuntimeScheduleField.PACKED_NUM_FIELDS), np.int32)
    for sub, row in enumerate(rows):
        for field, value in row.items():
            sched[0, sub, getattr(RuntimeScheduleField, field)] = value
    full, visible = pcp_kernel._causal_block_mask_state(
        sched, 0, sub_blocks=len(rows), q_block_size=256, page_size=page,
        pcp_size=PCP, interleave_size=128,
    )  # fmt: skip
    assert (bool(full), bool(visible)) == expected


# --------------------------------------------------------------------------- #
# Which causal kernel a trace builds (CPU, a TPU7x mesh).
# --------------------------------------------------------------------------- #


def test_current_kernel_name_carries_groups_fast_blocks_and_lean():
    base = "pcp_streaming_attention_current_state_page_groups_multi_head"
    assert current_kernel_name(1, False, False) == base
    assert current_kernel_name(1, False, True) == base + "_lean"
    assert current_kernel_name(1, True, True) == base + "_fb_lean"
    assert current_kernel_name(2, False, True) == base + "_g2_lean"
    assert current_kernel_name(2, True, True) == base + "_g2_fb_lean"
    assert current_kernel_name(2, True, False) == base + "_g2_fb"


def _trace(monkeypatch, kv_layout, **variant):
    """Trace the PCP4 wrapper on CPU for a TPU7x mesh with an FP8 cache.

    Returns the names of the Pallas kernels it builds, the schedule builder's
    current_groups_per_block, the causal-block log messages and the update
    paths the causal kernel's body traces: (causal_sub_blocks,
    causal_unmasked, causal_full_block) of each causal
    _consume_scheduled_kv_page_multi_head call.
    """
    monkeypatch.setattr(pltpu, "get_tpu_info", lambda: _TPU_7X_INFO)
    blocks = []
    build_schedule = pcp_kernel.build_pcp_streaming_schedule_inputs_from_metadata_jax

    def recording_build_schedule(*args, **kwargs):
        blocks.append(kwargs["current_groups_per_block"])
        return build_schedule(*args, **kwargs)

    monkeypatch.setattr(
        pcp_kernel,
        "build_pcp_streaming_schedule_inputs_from_metadata_jax",
        recording_build_schedule,
    )
    updates = set()
    consume = pcp_kernel._consume_scheduled_kv_page_multi_head

    def recording_consume(*args, **kwargs):
        if kwargs.get("causal"):
            updates.add(
                (
                    kwargs.get("causal_sub_blocks", 1),
                    kwargs.get("causal_unmasked", False),
                    kwargs.get("causal_full_block", False),
                )
            )
        return consume(*args, **kwargs)

    monkeypatch.setattr(
        pcp_kernel, "_consume_scheduled_kv_page_multi_head", recording_consume
    )
    names = _record_pallas_names(monkeypatch)
    tokens, pages, reqs = PCP * 1024, PCP * 16, 2
    if kv_layout == KVLayout.SEQ_ALONG_LANE:
        cache = (pages, 2 * HKV, D // 4, 4, PAGE)
    else:
        cache = (pages, PAGE, 2 * HKV // 4, 4, D)
    shapes = [
        jax.ShapeDtypeStruct(shape, dtype)
        for shape, dtype in (
            ((tokens, HQ, D), jnp.bfloat16),
            ((tokens, HKV, D), jnp.bfloat16),
            ((tokens, HKV, D), jnp.bfloat16),
            (cache, jnp.float8_e4m3fn),
            ((reqs,), jnp.int32),
            ((reqs * 8,), jnp.int32),
            ((reqs + 1,), jnp.int32),
            ((3,), jnp.int32),
        )
    ]
    mesh = AbstractMesh(
        (PCP,),
        (PCP_AXIS_NAME,),
        (AxisType.Auto,),
        abstract_device=AbstractDevice("TPU7x", 1, "tpu"),
    )
    fn = functools.partial(
        sharded_pcp_ragged_paged_attention, mesh, attention_sink=None,
        sm_scale=SM, k_scale=1.0, v_scale=1.0, cp_kv_cache_interleave_size=PAGE,
        q_block_size=256, kv_layout=kv_layout, **variant,
    )  # fmt: skip
    vllm_logger._print_info_once.cache_clear()
    with use_abstract_mesh(mesh), captured_records(pcp_kernel.logger) as records:
        jax.make_jaxpr(fn)(*shapes)
    messages = [
        r.getMessage() for r in records if r.getMessage().startswith(_CAUSAL_LOG)
    ]
    return names, blocks, messages, updates


_SEQ, _HEAD = KVLayout.SEQ_ALONG_LANE, KVLayout.HEAD_ALONG_SUBLANE


@pytest.mark.parametrize(
    ("kv_layout", "variant", "groups"),
    [
        pytest.param(_SEQ, dict(lean=True), 1, id="default"),
        pytest.param(_SEQ, dict(lean=True, causal_fast_blocks=True), 1, id="fb"),
        pytest.param(_SEQ, dict(lean=True, causal_kv_groups=2), 2, id="g2"),
        pytest.param(
            _SEQ, dict(lean=True, causal_kv_groups=2, causal_fast_blocks=True), 2,
            id="g2_fb",
        ),
        # Two groups need lean masks and an HND cache, else one group runs.
        pytest.param(_SEQ, dict(causal_kv_groups=2), 1, id="g2_lean_off"),
        pytest.param(
            _SEQ, dict(causal_kv_groups=2, causal_fast_blocks=True), 1,
            id="g2_fb_lean_off",
        ),
        pytest.param(_HEAD, dict(lean=True, causal_kv_groups=2), 1, id="g2_nhd"),
    ],
)  # fmt: skip
def test_causal_switches_pick_the_causal_kernel(
    monkeypatch, kv_layout, variant, groups
):
    """The causal kernel carries the block the trace runs (_g2 only where two
    groups apply), the schedule is compacted into blocks of those groups, the
    other kernels do not change, and a set switch logs the block it got. The
    kernel's body updates with that many groups, and only with fast blocks
    does it trace the unmasked and the position-mask-only updates: the name
    alone does not show that the body branches on the switch."""
    names, blocks, messages, updates = _trace(monkeypatch, kv_layout, **variant)
    lean = variant.get("lean", False)
    fast = variant.get("causal_fast_blocks", False)
    causal = current_kernel_name(groups, fast, lean)
    assert names == [
        causal,
        "pcp_write_captured_kv_to_local_cache",
        history_kernel_name(1, lean),
        "pcp_streaming_attention_zero_history_output_multi_head",
    ], names
    assert blocks == [groups]
    masked = (groups, False, False)
    if fast:
        assert updates == {masked, (groups, True, False), (groups, False, True)}, (
            updates
        )
    else:
        assert updates == {masked}, updates
    requested = variant.get("causal_kv_groups", 1)
    if requested == 1 and not fast:
        assert messages == []
    else:
        assert messages == [
            f"{_CAUSAL_LOG}: {groups} groups of {PAGE} tokens per update (requested "
            f"{requested}), fully visible blocks unmasked {'on' if fast else 'off'}, "
            f"kernel {causal}"
        ]


def test_causal_kv_groups_take_one_or_two(monkeypatch):
    with pytest.raises(ValueError, match="must be 1 or 2, got 3"):
        _trace(monkeypatch, _SEQ, lean=True, causal_kv_groups=3)


# --------------------------------------------------------------------------- #
# TPU: results against today's causal block.
# --------------------------------------------------------------------------- #

# PCP4 FP8 cases (test_history_kv_blocks._case), 128-token pages and
# interleave, 256-row Q tiles.
_PARITY_CASES = [
    # Full virtual pages and two full 512-token groups per 256-row tile: on
    # rank r, group 0's chunks from ranks below r end before the tile's first
    # query (unmasked), the rest keep only the position mask.
    pytest.param((4096, 2560), (1024, 1024), None, id="prefix"),
    # A cold request, and a history boundary group holding part of a page.
    pytest.param((0, 1500), (1024, 512), None, id="cold_and_mid_page"),
    # 128-row tiles; a boundary and two fresh groups, so the second block of
    # two groups holds one; an attention sink in the history.
    pytest.param((6144, 1700), (512, 1024), 12.0, id="sink_and_mid_page"),
    # Chunks off the interleave: partial tiles, a request starting mid-cycle
    # in the batch.
    pytest.param((1920, 0), (1300, 700), None, id="unaligned"),
    # 512 rows per rank: the second tile's first two groups (a whole
    # two-group block) end before its first query (unmasked).
    pytest.param((0,), (2048,), None, id="two_tiles"),
]


def _causal_paths(histories, news, groups):
    """How often the parity case's causal pass takes each update path with
    `groups` groups per update: the schedule rows the kernel stages for every
    tile, block and ring source, classified on every consumer rank."""
    c = _case(histories, news)
    out = build_pcp_streaming_schedule_inputs_from_metadata_jax(
        kv_lens=c["kv_lens"], page_indices=c["table"].ravel(), cu_q_lens=c["cu"],
        distribution=np.asarray([0, 0, len(news)], np.int32),
        global_bucket_tokens=len(c["order"]),
        local_kv_cache_num_blocks=c["cache"].shape[0] // PCP, page_size=PAGE,
        pcp_size=PCP, interleave_size=PAGE, q_block_size=256,
        current_groups_per_block=groups,
    )  # fmt: skip
    plan, tables, ids, _, meta = (np.asarray(x) for x in out[:5])
    paths = collections.Counter()
    for tile in ids[0, : meta[0]]:
        plan_row = plan[tile]
        table_row = tables[plan_row[0, TilePlanField.REQ_ID]]
        groups_in_tile = int(plan_row[0, TilePlanField.CURRENT_NUM_GROUPS])
        for block in range(-(-groups_in_tile // groups)):
            for source in range(PCP):
                sched = np.zeros(
                    (PCP, groups, RuntimeScheduleField.PACKED_NUM_FIELDS), np.int32
                )
                for sub in range(groups):
                    pcp_kernel._stage_current_schedule_step_from_tile_plan(
                        plan_row, table_row, sched, block * groups + sub, source,
                        pcp_size=PCP, page_size=PAGE, interleave_size=PAGE, lane=sub,
                    )  # fmt: skip
                for consumer in range(PCP):
                    full, visible = pcp_kernel._causal_block_mask_state(
                        sched, consumer, sub_blocks=groups, q_block_size=256,
                        page_size=PAGE, pcp_size=PCP, interleave_size=PAGE,
                    )  # fmt: skip
                    path = "unmasked" if visible else "position" if full else "masked"
                    paths[path] += 1
                    if (
                        groups > 1
                        and sched[consumer, 1, RuntimeScheduleField.REQ_ID] < 0
                    ):
                        paths["second_group_empty"] += 1
    return paths


def test_parity_cases_take_every_causal_path():
    """The TPU cases below run every update path (no masks, the position mask
    only, all masks) with one and with two groups per update, and blocks whose
    second group is empty: a parity test says nothing about a path it never
    takes."""
    for groups in (1, 2):
        paths = collections.Counter()
        for histories, news, _ in (case.values for case in _PARITY_CASES):
            paths += _causal_paths(histories, news, groups)
        assert all(paths[p] for p in ("unmasked", "position", "masked")), paths
    assert paths["second_group_empty"], paths


@pytest.fixture
def mesh():
    if jax.default_backend() != "tpu" or len(jax.local_devices()) < PCP:
        pytest.skip("PCP streaming RPA needs four TPU devices")
    return Mesh(np.asarray(jax.local_devices()[:PCP]), (PCP_AXIS_NAME,))


def _bf16_ulp(x):
    """bf16 spacing at |x| (8 significand bits)."""
    return np.exp2(np.floor(np.log2(np.abs(x))) - 7)


@pytest.mark.tpu_test
@pytest.mark.multichip
@pytest.mark.parametrize(
    ("reference", "variant", "exact"),
    [
        # Fast blocks: the same arithmetic on fewer masks, bit for bit.
        pytest.param(
            dict(lean=True),
            dict(lean=True, causal_fast_blocks=True),
            True,
            id="fast_blocks",
        ),
        pytest.param(
            {}, dict(causal_fast_blocks=True), True, id="fast_blocks_lean_off"
        ),
        # Two groups per update: the rounding of a two-page history block.
        pytest.param(
            dict(lean=True),
            dict(lean=True, causal_kv_groups=2),
            False,
            id="two_groups",
        ),
        pytest.param(
            dict(lean=True, causal_kv_groups=2),
            dict(lean=True, causal_kv_groups=2, causal_fast_blocks=True),
            True,
            id="two_groups_fast_blocks",
        ),
    ],
)
@pytest.mark.parametrize(("histories", "news", "sink"), _PARITY_CASES)
def test_causal_variants_match_today(
    mesh,
    release_jax_backend,
    monkeypatch,
    histories,
    news,
    sink,
    reference,
    variant,
    exact,
):
    c = _case(histories, news, sink_logit=sink)
    names = _record_pallas_names(monkeypatch)
    base_out, base_cache = _run(c, mesh, **reference)
    # Each run built its own causal kernel, so the comparison is real.
    assert _causal_kernel(reference) in names, names
    names.clear()
    out, cache = _run(c, mesh, **variant)
    assert _causal_kernel(variant) in names, names
    # The captured KV goes to the cache unchanged.
    np.testing.assert_array_equal(cache.view(np.uint8), base_cache.view(np.uint8))
    if exact:
        np.testing.assert_array_equal(out, base_out)
        return
    ref, valid = _reference(c)
    rows = int(np.count_nonzero(valid))
    base_rows = base_out[valid].reshape(rows, -1)
    out_rows = out[valid].reshape(rows, -1)
    row_max = np.max(np.abs(base_rows), axis=1)
    assert np.all(row_max > 0) and np.all(np.isfinite(out_rows))
    # Stated tolerance: per token (all heads), at most one bf16 ulp of the
    # row's largest output.
    ulps = np.max(np.abs(out_rows - base_rows), axis=1) / _bf16_ulp(row_max)
    base_err = _rel_l2(base_out[valid], ref[valid])
    err = _rel_l2(out[valid], ref[valid])
    print(
        f"worst {ulps.max():.3f} bf16 ulp of the row max, rows changed "
        f"{np.count_nonzero(ulps)}/{rows}; rel_l2 vs exact {err:.6f} (today "
        f"{base_err:.6f})"
    )
    assert ulps.max() <= 1.0, ulps.max()
    assert err < base_err * 1.05 + 1e-4, (err, base_err)
