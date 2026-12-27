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
"""Packed Stage-3 staging between a MiniMax M3 pipeline producer (PP 8 x
TP 1, each stage packing its own layers) and a TP 8 / DCP 8 decode (one
packed row of every layer): both peers agree on the full-model row, and the
stages' packed spans rebuild the rows the decode would pack from the
per-layer (unpacked) pipeline transfer."""

import numpy as np
import pytest

from vllm_torchtpu.distributed.kv_transfer.raiden import pool_manifest as rpm
from vllm_torchtpu.distributed.kv_transfer.raiden.byte_spans import (
    lower_glm_dcp_row_spans,
    lower_head_major_dcp_spans,
    lower_packed_pipeline_spans,
)
from vllm_torchtpu.distributed.kv_transfer.raiden.layout_fingerprint import (
    pipeline_packed_layout_fingerprint,
)
from vllm_torchtpu.distributed.kv_transfer.raiden.packed_staging import (
    packed_layer_plans,
    pipeline_packed_row_plan,
)
from vllm_torchtpu.distributed.kv_transfer.raiden.tags import class_tag
from vllm_torchtpu.offload.raiden_staging import layout_from_tensors

from .raiden_test_utils import minimax_m3_named_kv_caches

PARTITION = (8, 8, 8, 8, 7, 7, 7, 7)
NUM_LAYERS = sum(PARTITION)
NUM_BLOCKS = 16
PAGE_TOKENS = 128
DCP = 8
HEAD_RANKS = 2
DRAFT_HEADS = DCP // HEAD_RANKS


def _caches(first, count, draft):
    caches = minimax_m3_named_kv_caches(
        num_blocks=NUM_BLOCKS,
        num_layers=first + count,
        num_draft_layers=1 if draft else 0,
        dcp_kv_heads=4,
        shared_scales=1,
    )
    keep = {f"model.layers.{i}." for i in range(first, first + count + int(draft))}
    return {
        name: t
        for name, t in caches.items()
        if any((name + ".").startswith(k) for k in keep)
    }


def _engine(caches):
    manifest = rpm.build_minimax_m3_pool_manifest(
        named_kv_caches=caches,
        raw_tensors=(),
        block_size_tokens=PAGE_TOKENS,
        per_layer_tags=True,
    )
    raw = [manifest.storages[p.storage_index] for p in manifest.pools]
    layout = layout_from_tensors(raw, NUM_BLOCKS, 4)
    local = [
        (class_tag(p.tag), p.layer_name, page)
        for p, page in zip(manifest.pools, layout.page_bytes, strict=True)
    ]
    return manifest, layout, local


def _stages():
    out, first = [], 0
    for i, count in enumerate(PARTITION):
        out.append(_engine(_caches(first, count, draft=i == len(PARTITION) - 1)))
        first += count
    return out


def _decode():
    return _engine(_caches(0, NUM_LAYERS, draft=True))


_LOCAL_PAYLOAD = {
    "torch_tpu": "t",
    "libtpu": "l",
    "staging_page_shape": [1, 128],
    "staging_dtype_tag": "int8",
    "staging_minor_to_major": [2, 1, 0],
}


def _fingerprint(plan):
    return pipeline_packed_layout_fingerprint(
        local_payload=_LOCAL_PAYLOAD,
        raw_subset_fingerprint="raw",
        row_entries=plan.entries,
        payload_bytes=plan.payload_bytes,
        row_bytes=plan.row_bytes,
        page_tokens=PAGE_TOKENS,
    )[0]


def test_stages_and_decode_fingerprint_one_row():
    stages = _stages()
    gathered = [pool for _, _, local in stages for pool in local]
    _, d_layout, d_local = _decode()
    d_plan = pipeline_packed_row_plan(
        local=d_local, local_offsets=d_layout.offsets, pools=d_local
    )
    # The decode packs exactly the full-model row.
    assert d_plan.identity
    assert d_plan.row_bytes == d_layout.row_bytes
    want = _fingerprint(d_plan)
    covered = 0
    for i, (_, layout, local) in enumerate(stages):
        plan = pipeline_packed_row_plan(
            local=local, local_offsets=layout.offsets, pools=gathered
        )
        assert not plan.identity
        assert _fingerprint(plan) == want
        # One run per cache class (kv, idx, scale), the draft by head.
        last = i == len(stages) - 1
        assert len(plan.segments) == 3 + int(last)
        assert len(plan.draft_pages) == int(last)
        covered += sum(s.size_bytes for s in plan.segments)
        covered += sum(p.size_bytes for p in plan.draft_pages)
    assert covered == d_plan.row_bytes


def test_decode_missing_a_layer_fails_closed():
    stages = _stages()
    gathered = [pool for _, _, local in stages for pool in local]
    _, layout, local = stages[0]
    stage = _fingerprint(
        pipeline_packed_row_plan(
            local=local, local_offsets=layout.offsets, pools=gathered
        )
    )
    caches = _caches(0, NUM_LAYERS, draft=True)
    del caches["model.layers.30.self_attn.attn.index_cache"]
    _, d_layout, d_local = _engine(caches)
    d_plan = pipeline_packed_row_plan(
        local=d_local, local_offsets=d_layout.offsets, pools=d_local
    )
    assert _fingerprint(d_plan) != stage


def test_plan_refuses_a_pool_outside_the_row():
    _, layout, local = _stages()[0]
    with pytest.raises(rpm.ManifestError, match="not in the full packed row"):
        pipeline_packed_row_plan(
            local=local, local_offsets=layout.offsets, pools=local[1:]
        )


def _apply(spans_by_src, dst_units, dst_stride):
    """Controller semantics of request-global destination spans
    (``dst_space_version=1``): offset ``g`` is byte ``g % stride`` of the
    rank's request page ``g // stride``."""
    for src_rows, reg in spans_by_src:
        assert reg.dst_space_version == 1
        assert reg.declared_bytes == sum(s.size_bytes for s in reg.spans)
        for span in reg.spans:
            page, at = divmod(span.dst_offset_bytes, dst_stride)
            assert at + span.size_bytes <= dst_stride
            data = src_rows[span.src_block_ordinal][
                span.src_offset_bytes : span.src_offset_bytes + span.size_bytes
            ]
            dst_units[span.dst_unit_ordinal][page][at : at + span.size_bytes] = data


@pytest.mark.parametrize("num_pages", [10, 16, 1])
def test_packed_stage_spans_rebuild_decode_rows(num_pages):
    """Every stage's packed spans fill the decode's packed rows with exactly
    the bytes the per-layer pipeline transfer leaves in its pools."""
    rng = np.random.default_rng(num_pages)
    num_tokens = (num_pages - 1) * PAGE_TOKENS + 1
    stages = _stages()
    gathered = [pool for _, _, local in stages for pool in local]
    d_manifest, d_layout, d_local = _decode()
    logical = -(-num_pages // DCP)
    # Each pool's source pages (the stage holds every page of its layers).
    truth = {
        name: rng.integers(-128, 128, size=(num_pages, page), dtype=np.int8)
        for _, name, page in gathered
    }

    # Reference: the per-layer pipeline transfer into the decode pools,
    # then the decode's own packing of its rows.
    ref_pools = {
        name: [[np.zeros(page, np.int8) for _ in range(logical)] for _ in range(DCP)]
        for _, name, page in d_local
    }
    for tag, name, page in gathered:
        if tag == rpm.TAG_MM3_DRAFT:
            reg = lower_head_major_dcp_spans(
                tag=name,
                num_tokens=num_tokens,
                page_tokens=PAGE_TOKENS,
                live_bytes_per_block=page,
                num_heads=DRAFT_HEADS,
                block_ids=list(range(num_pages)),
                dst_dcp_size=DCP,
                dst_head_ranks=HEAD_RANKS,
            )
        else:
            reg = lower_glm_dcp_row_spans(
                tag=name,
                num_tokens=num_tokens,
                page_tokens=PAGE_TOKENS,
                live_bytes_per_block=page,
                row_bytes=page,
                block_ids=list(range(num_pages)),
                dst_dcp_size=DCP,
                interleave_tokens=PAGE_TOKENS,
            )
        _apply([(truth[name], reg)], ref_pools[name], page)
    want = [
        [
            np.concatenate([ref_pools[name][unit][j] for _, name, _ in d_local])
            for j in range(logical)
        ]
        for unit in range(DCP)
    ]

    # Packed: each stage packs its pages, then ships its spans.
    got = [
        [np.zeros(d_layout.row_bytes, np.int8) for _ in range(logical)]
        for _ in range(DCP)
    ]
    for _, layout, local in stages:
        plan = pipeline_packed_row_plan(
            local=local, local_offsets=layout.offsets, pools=gathered
        )
        rows = [
            np.concatenate(
                [truth[name][b] for _, name, _ in local]
                + [np.zeros(layout.row_bytes - layout.payload_bytes, np.int8)]
            )
            for b in range(num_pages)
        ]
        reg = lower_packed_pipeline_spans(
            tag="mm3.packed",
            num_tokens=num_tokens,
            page_tokens=PAGE_TOKENS,
            block_ids=list(range(num_pages)),
            dst_dcp_size=DCP,
            dst_row_bytes=plan.row_bytes,
            segments=plan.segments,
            draft_pages=plan.draft_pages,
            draft_heads=DRAFT_HEADS,
            draft_head_ranks=HEAD_RANKS,
        )
        _apply([(rows, reg)], got, plan.row_bytes)
    payload = d_layout.payload_bytes
    for unit in range(DCP):
        for j in range(logical):
            np.testing.assert_array_equal(got[unit][j][:payload], want[unit][j])


def _compact_to_row(regions, compact, size):
    """Physical row bytes of ``size`` compact-live bytes at ``compact`` in a
    pool whose live regions are ``regions`` (Raiden's compact live space:
    regions back to back in offset order); a span never straddles two."""
    cursor = 0
    for off, length in sorted(regions):
        if compact < cursor + length:
            at = compact - cursor
            assert at + size <= length, "span straddles two live regions"
            return off + at
        cursor += length
    raise AssertionError(f"compact offset {compact} outside the live bytes")


@pytest.mark.parametrize("num_pages", [10, 16, 1])
def test_per_layer_packed_tags_rebuild_decode_rows(num_pages):
    """Per-layer packed tags: every tag is owned by exactly one stage, its
    spans cover every live byte of that tag on every destination unit exactly
    once (Raiden's per-tag coverage check), and mapped through both pools'
    live regions they leave the decode's rows identical to the per-layer
    pipeline transfer."""
    rng = np.random.default_rng(100 + num_pages)
    num_tokens = (num_pages - 1) * PAGE_TOKENS + 1
    stages = _stages()
    gathered = [pool for _, _, local in stages for pool in local]
    d_manifest, d_layout, d_local = _decode()
    d_plan = pipeline_packed_row_plan(
        local=d_local, local_offsets=d_layout.offsets, pools=d_local
    )
    d_layers = {
        layer.tag: layer
        for layer in packed_layer_plans(
            local=d_local, local_offsets=d_layout.offsets, entries=d_plan.entries
        )
    }
    logical = -(-num_pages // DCP)
    truth = {
        name: rng.integers(-128, 128, size=(num_pages, page), dtype=np.int8)
        for _, name, page in gathered
    }
    want = [
        [np.zeros(d_layout.row_bytes, np.int8) for _ in range(logical)]
        for _ in range(DCP)
    ]
    # Reference: the symmetric row-span packed path's destination rows.
    for _, layout, local in stages:
        plan = pipeline_packed_row_plan(
            local=local, local_offsets=layout.offsets, pools=gathered
        )
        rows = [
            np.concatenate(
                [truth[name][b] for _, name, _ in local]
                + [np.zeros(layout.row_bytes - layout.payload_bytes, np.int8)]
            )
            for b in range(num_pages)
        ]
        reg = lower_packed_pipeline_spans(
            tag="mm3.packed",
            num_tokens=num_tokens,
            page_tokens=PAGE_TOKENS,
            block_ids=list(range(num_pages)),
            dst_dcp_size=DCP,
            dst_row_bytes=plan.row_bytes,
            segments=plan.segments,
            draft_pages=plan.draft_pages,
            draft_heads=DRAFT_HEADS,
            draft_head_ranks=HEAD_RANKS,
        )
        _apply([(rows, reg)], want, plan.row_bytes)

    got = [
        [np.zeros(d_layout.row_bytes, np.int8) for _ in range(logical)]
        for _ in range(DCP)
    ]
    owners: dict[str, int] = {}
    for stage, (_, layout, local) in enumerate(stages):
        plan = pipeline_packed_row_plan(
            local=local, local_offsets=layout.offsets, pools=gathered
        )
        rows = [
            np.concatenate(
                [truth[name][b] for _, name, _ in local]
                + [np.zeros(layout.row_bytes - layout.payload_bytes, np.int8)]
            )
            for b in range(num_pages)
        ]
        for layer in packed_layer_plans(
            local=local, local_offsets=layout.offsets, entries=plan.entries
        ):
            assert layer.tag not in owners, "a layer tag on two stages"
            owners[layer.tag] = stage
            dst = d_layers[layer.tag]
            assert layer.dst_live_bytes == sum(n for _, n in dst.src_regions)
            reg = lower_packed_pipeline_spans(
                tag=layer.tag,
                num_tokens=num_tokens,
                page_tokens=PAGE_TOKENS,
                block_ids=list(range(num_pages)),
                dst_dcp_size=DCP,
                dst_row_bytes=layer.dst_live_bytes,
                segments=layer.segments,
                draft_pages=layer.draft_pages,
                draft_heads=DRAFT_HEADS,
                draft_head_ranks=HEAD_RANKS,
            )
            assert reg.tag == layer.tag and reg.dst_space_version == 1
            src_live = sum(n for _, n in layer.src_regions)
            covered = np.zeros((DCP, logical, layer.dst_live_bytes), np.int32)
            for span in reg.spans:
                assert span.src_offset_bytes + span.size_bytes <= src_live
                page, at = divmod(span.dst_offset_bytes, layer.dst_live_bytes)
                assert at + span.size_bytes <= layer.dst_live_bytes
                src = _compact_to_row(
                    layer.src_regions, span.src_offset_bytes, span.size_bytes
                )
                dst_off = _compact_to_row(dst.src_regions, at, span.size_bytes)
                unit = span.dst_unit_ordinal
                got[unit][page][dst_off : dst_off + span.size_bytes] = rows[
                    span.src_block_ordinal
                ][src : src + span.size_bytes]
                covered[unit, page, at : at + span.size_bytes] += 1
            assert (covered == 1).all(), "per-tag destination coverage"
    assert set(owners) == set(d_layers)
    payload = d_layout.payload_bytes
    for unit in range(DCP):
        for j in range(logical):
            np.testing.assert_array_equal(got[unit][j][:payload], want[unit][j][:payload])
