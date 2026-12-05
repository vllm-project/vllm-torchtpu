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
"""GLM pipeline prefill -> TP/DCP decode with the SEQ_ALONG_LANE indexer cache.

A pipeline TP1 prefill feeds a TP/DCP decode. At interleave == block size
every indexer page belongs to one decode rank and ships whole. The pages are
written by the indexer cache writer's XLA golden, lowered by the pipeline
stage worker's span registration, replayed through test_glm_dcp_spans's
planner emulation, and compared byte for byte with the pages the same golden
writes at the decode's own DCP (page, slot) addressing
(`get_dcp_page_and_slot`, the address map of `coalesced_kv_append_dcp`); the
reader's `cp_local_to_global` must find every token's record where the
transfer left it. Also: the decode admits the layout only when launched at
interleave == block size, the producer only as a pipeline TP1 stage whose
DCP destination interleave is the block size, a packed-row
(HEAD_ALONG_SUBLANE) peer is refused by the layout fingerprint and by the
transfer parameters, and both legs' fingerprint payloads match one literal.
The MLA caches use the SparseCore word-row layouts. No TPU runtime or
transport is involved.
"""

import math
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import jax.numpy as jnp
import numpy as np
import pytest
from vllm.v1.request import RequestStatus

from vllm_torchtpu.distributed.kv_transfer.raiden import layout_fingerprint as rlf
from vllm_torchtpu.distributed.kv_transfer.raiden import pool_manifest as rpm
from vllm_torchtpu.distributed.kv_transfer.raiden.byte_spans import (
    glm_dcp_chunk_bytes,
)
from vllm_torchtpu.distributed.kv_transfer.tpu_connector import (
    TPUConnectorMetadata,
    TPURaidenConnectorScheduler,
    TPURaidenConnectorWorker,
)
from vllm_torchtpu.kernels.deepseek_v4.streamindex_topk import (
    KVLayout,
    kv_cache_utils,
    scatter_rows_reference,
)
from vllm_torchtpu.kernels.deepseek_v4.streamindex_topk.metadata import (
    cp_local_length,
    cp_local_to_global,
)

from .raiden_test_utils import FakeTensor
from .test_glm_dcp_spans import _decode_tag_skips, _replay
from .test_raiden_layout_fingerprint import _glm_layout_getter, _glm_versions
from .test_tpu_connector import (
    _FakeRaidenControllerFacade,
    _make_raiden_scheduler,
    _make_raiden_worker,
    _make_vllm_config,
)

_MOD = "vllm_torchtpu.distributed.kv_transfer.tpu_connector"
PAGE = 256
PP = 8
DCP = 8
HEAD_DIM = 128
# SEQ_ALONG_LANE page: head_dim // 4 key rows plus one scale row, 4 bytes per
# row and token, one token per lane.
SAL_ROWS = HEAD_DIM // 4 + 1
SAL_PAGE_BYTES = SAL_ROWS * 4 * PAGE
# Indexer K record: head_dim FP8 bytes, then the UE8M0 scale byte.
RECORD_BYTES = HEAD_DIM + 1
# SparseCore packed rope: eight 64-byte tokens per 512-byte word row.
ROPE_ROWS = PAGE // 8
# Stage 0 holds indexer layers 0, 1, 2 and 6; stage 7 holds 70, 74 and the
# MTP draft layer 78.
STAGE_LAYERS = {0: range(0, 9), 7: range(69, 79)}
TOKEN_COUNTS = [1, 255, 256, 257, 2047, 2048, 2049, 9192, 3 * 2048 + 300]

# The layout fingerprint both legs compute for the caches below, with the
# test stand-in versions. The pipeline prefill producer must emit the same
# payload for the same caches; its test is to assert this literal too, so
# drift on either side of the GLM fingerprint code shows up. Computed once
# with plain Python: sha256 over
# json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).
_WORD_ROWS = {
    "row_bytes": 512,
    "minor_to_major": [2, 1, 0],
    "tiles": [[8, 128]],
    "element_size_in_bits": 32,
}
GOLDEN_HAS_PAYLOAD = {
    "schema": "glm-mla-raw-layout-fingerprint-v1",
    "torch_tpu": "torch-tpu-test-version",
    "libtpu": "libtpu-test-version",
    "page_tokens": PAGE,
    "layouts": {
        "mla.nope": {**_WORD_ROWS, "page_shape": [PAGE, 1, 128]},
        "mla.rope": {**_WORD_ROWS, "page_shape": [ROPE_ROWS, 1, 128]},
    },
}
GOLDEN_SAL_PAYLOAD = {**GOLDEN_HAS_PAYLOAD, "indexer_layout": "seq_along_lane"}
GOLDEN_HAS_FINGERPRINT = (
    "745ca765779327e76a556890bc016d0142852dbeabe61733934716c82b59b33a"
)
GOLDEN_SAL_FINGERPRINT = (
    "9bba6ae18fb56361c1008457a9f538e4b6ba3e87fa31f040eac7d0ca30eb4a00"
)


def _has_indexer(layer):
    # GLM-5.2 IndexCache: a layer builds an indexer iff
    # max(layer - 3 + 1, 0) % 4 == 0; the MTP draft layer (78) always does.
    return layer == 78 or max(layer - 2, 0) % 4 == 0


def _stage_caches(layers, *, sal=True, num_blocks=16):
    named = {}
    for layer in layers:
        named[f"model.layers.{layer}.self_attn.mla_attn"] = (
            FakeTensor((num_blocks, PAGE, 128), 4, dtype="torch.uint32"),
            FakeTensor((num_blocks, ROPE_ROWS, 128), 4, dtype="torch.uint32"),
        )
        if _has_indexer(layer):
            shape = (SAL_ROWS, 4, PAGE) if sal else (PAGE // 4, 4, 256)
            named[f"model.layers.{layer}.self_attn.indexer"] = FakeTensor(
                (num_blocks, *shape), 1, dtype="torch.uint8"
            )
    return named


def _stage_manifest(layers, *, sal=True):
    return rpm.build_glm_mla_pool_manifest(
        named_kv_caches=_stage_caches(layers, sal=sal),
        raw_tensors=(),
        block_size_tokens=PAGE,
        per_layer_tags=True,
        indexer_seq_along_lane=sal,
    )


def _pp_producer(*, dst_dcp=DCP, dst_interleave=PAGE):
    worker = _make_raiden_worker(tp_rank=0, tp_size=1, pp_size=PP, block_size=PAGE)
    worker.vllm_config.kv_transfer_config.kv_connector_extra_config = {
        "destination_decode_context_parallel_size": dst_dcp,
        "destination_cp_kv_cache_interleave_size": dst_interleave,
    }
    return worker


def _identity_producer():
    worker = _make_raiden_worker(
        tp_rank=0, tp_size=DCP, block_size=PAGE, interleave_size=4
    )
    worker.vllm_config.parallel_config.decode_context_parallel_size = DCP
    worker.vllm_config.kv_transfer_config.kv_connector_extra_config = {
        "destination_decode_context_parallel_size": DCP,
        "destination_cp_kv_cache_interleave_size": 4,
    }
    return worker


def _dcp_decode(*, interleave=PAGE):
    worker = _make_raiden_worker(
        tp_rank=0,
        tp_size=DCP,
        is_producer=False,
        block_size=PAGE,
        interleave_size=interleave,
    )
    worker.vllm_config.parallel_config.decode_context_parallel_size = DCP
    return worker


# ---------------------------------------------------------------------------
# Round trip: PP8 -> DCP8 at interleave 256, byte-identical to native pages.
# ---------------------------------------------------------------------------


def _write_sal(num_pages, records, page, slot):
    cache = jnp.zeros((num_pages, SAL_ROWS, 4, PAGE), jnp.uint8)
    rows = kv_cache_utils.get_dst_rows(page, slot, PAGE)
    return np.asarray(
        scatter_rows_reference(
            cache, jnp.asarray(records), rows, KVLayout.SEQ_ALONG_LANE
        )
    )


def _seq(num_tokens, block_ids):
    return (
        jnp.array([num_tokens], jnp.int32),
        jnp.array([block_ids], jnp.int32),
        jnp.array([0, num_tokens], jnp.int32),
    )


def _producer_cache(records, src_ids, num_pages):
    """One pipeline stage's indexer cache, written as its prefill writes it."""
    num_tokens = records.shape[0]
    seq_lens, table, query_start_loc = _seq(num_tokens, src_ids)
    page, slot = kv_cache_utils.get_page_and_slot(
        num_tokens,
        seq_lens,
        table,
        query_start_loc,
        page_size=PAGE,
        num_pages=num_pages,
    )
    return _write_sal(num_pages, records, page, slot)


def _native_decode_caches(records, dst_ids, num_pages):
    """Each DCP rank's indexer cache, written at the decode writer's DCP
    (page, slot) addresses."""
    num_tokens = records.shape[0]
    seq_lens, table, query_start_loc = _seq(num_tokens, dst_ids)
    caches = []
    for rank in range(DCP):
        page, slot = kv_cache_utils.get_dcp_page_and_slot(
            num_tokens,
            seq_lens,
            table,
            query_start_loc,
            rank,
            page_size=PAGE,
            num_pages=num_pages,
            dcp_size=DCP,
            interleave_size=PAGE,
        )
        caches.append(_write_sal(num_pages, records, page, slot))
    return caches


def _register_stage(stage, layers, num_tokens, src_ids):
    """A pipeline stage worker's Stage-3 registration for one request."""
    worker = _pp_producer()
    with patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_POOL_TAGS_PER_LAYER", True, create=True):
        worker._stage3_row_geometry = worker._measure_glm_tag_geometry(
            _stage_manifest(layers)
        )
    facade = _FakeRaidenControllerFacade()
    worker._raiden_controller_facade = facade
    worker._raiden_controller_address = "prefill.test:27000"
    worker._raiden_work_unit = SimpleNamespace(job_name="prefill", rank=stage)
    meta = TPUConnectorMetadata()
    meta.reqs_to_send["request"] = SimpleNamespace(
        uuid=123,
        local_block_ids=list(src_ids),
        num_tokens=num_tokens,
        expiration_time=1e20,
    )
    with (
        patch(f"{_MOD}._use_raiden_glm_admission", return_value=True),
        patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_TRANSFER_PARALLELISM", PP, create=True),
        patch(f"{_MOD}._raiden_dst_shards", return_value=DCP),
        patch(
            "vllm.distributed.parallel_state.get_pp_group",
            return_value=SimpleNamespace(rank_in_group=stage),
        ),
    ):
        worker._register_stage3_request_row_spans(meta)
    (call,) = facade.register_request_blocks_calls
    return worker._stage3_row_geometry, call


@pytest.mark.parametrize("num_tokens", TOKEN_COUNTS)
def test_sal_pp_to_dcp_pages_land_byte_identical_to_native_decode_pages(num_tokens):
    num_src_pages = math.ceil(num_tokens / PAGE)
    num_dst_blocks = math.ceil(num_tokens / (PAGE * DCP))
    num_pages = 2 * max(num_src_pages, num_dst_blocks) + 3
    # Deliberately non-contiguous, distinct physical ids on both sides.
    rng = np.random.default_rng(num_tokens)
    src_ids = [int(i) for i in rng.permutation(num_pages)[:num_src_pages]]
    dst_ids = [int(i) for i in rng.permutation(num_pages)[:num_dst_blocks]]
    last = num_src_pages - 1
    chunks_per_rank = last // DCP + 1
    assert chunks_per_rank == num_dst_blocks

    for salt, (stage, tag) in enumerate(((0, "dsa.idx.l6"), (7, "dsa.idx.l78"))):
        geometry, call = _register_stage(
            stage, STAGE_LAYERS[stage], num_tokens, src_ids
        )
        # Every indexer layer of the stage declares its page as one unit.
        idx_tags = [name for name in geometry if name.startswith("dsa.idx.")]
        assert tag in idx_tags
        assert {geometry[name] for name in idx_tags} == {
            (SAL_PAGE_BYTES, SAL_PAGE_BYTES)
        }
        assert call["block_ids"] == src_ids
        (registration,) = [reg for reg in call["pool_spans"] if reg.tag == tag]
        # Page p ships whole to rank p % 8 at its local page p // 8; the last
        # page pads the ranks that own no page of the final scheduler block.
        assert [
            (
                span.src_block_ordinal,
                span.src_offset_bytes,
                span.dst_offset_bytes,
                span.size_bytes,
                span.dst_unit_ordinal,
            )
            for span in registration.spans
        ] == [
            (min(chunk, last), 0, chunk // DCP * SAL_PAGE_BYTES, SAL_PAGE_BYTES, rank)
            for chunk in range(chunks_per_rank * DCP)
            for rank in [chunk % DCP]
        ]

        records = np.random.default_rng([num_tokens, salt]).integers(
            0, 256, size=(num_tokens, RECORD_BYTES), dtype=np.uint8
        )
        src_cache = _producer_cache(records, src_ids, num_pages)
        dst = _replay(
            registration,
            dcp=DCP,
            live=SAL_PAGE_BYTES,
            dst_ids=dst_ids,
            src_pages=src_cache.reshape(num_pages, SAL_PAGE_BYTES),
            num_pages=num_pages,
        )
        native = _native_decode_caches(records, dst_ids, num_pages)
        for rank in range(DCP):
            for local_page, block in enumerate(dst_ids):
                landed = dst[rank][block]
                if local_page * DCP + rank <= last:
                    # Owned page, the partial tail included: every byte equals
                    # the page written at the decode's own addresses.
                    np.testing.assert_array_equal(
                        landed, native[rank][block].reshape(-1)
                    )
                else:
                    # Padding: a copy of the last page in a slot this rank
                    # holds no token of, so nothing reads it.
                    assert not native[rank][block].any()
                    np.testing.assert_array_equal(
                        landed, src_cache[src_ids[last]].reshape(-1)
                    )
            # The reader's side: local index l < cp_local_length maps through
            # cp_local_to_global to the token whose record the transfer left
            # at local page l // 256, lane l % 256, the last partial page
            # included.
            local = np.arange(int(cp_local_length(num_tokens, rank, DCP, PAGE)))
            positions = np.asarray(cp_local_to_global(local, rank, DCP, PAGE))
            owned = np.flatnonzero(np.arange(num_tokens) // PAGE % DCP == rank)
            np.testing.assert_array_equal(positions, owned)
            pages = dst[rank].reshape(num_pages, SAL_ROWS * 4, PAGE)
            read = pages[np.asarray(dst_ids)[local // PAGE], :, local % PAGE]
            np.testing.assert_array_equal(read[:, :RECORD_BYTES], records[positions])
            assert not read[:, RECORD_BYTES:].any()


_CACHED = 0xCA


def _suffix_cases():
    """(num_tokens, prefix_blocks): at least one cached scheduler block of
    PAGE * DCP tokens and at least one block left to pull."""
    block = PAGE * DCP
    out = []
    for num_tokens in (block + 1, 2 * block, 3 * block + 300):
        num_blocks = math.ceil(num_tokens / block)
        for prefix in sorted({1, num_blocks - 1}):
            out.append((num_tokens, prefix))
    return out


@pytest.mark.parametrize("num_tokens,prefix_blocks", _suffix_cases())
def test_sal_suffix_pull_past_a_decode_prefix_hit_lands_like_native_pages(
    num_tokens, prefix_blocks
):
    """Decode prefix caching on a SAL indexer tag: the decode holds the first
    prefix_blocks scheduler blocks, so its worker clips the tag by that many
    whole pages and the PP producer's pages past them land in the newly
    allocated pages, byte-identical to what the decode writes itself; the
    adopted cache pages are never written."""
    skip_tokens = prefix_blocks * PAGE * DCP
    num_src_pages = math.ceil(num_tokens / PAGE)
    num_dst_blocks = math.ceil(num_tokens / (PAGE * DCP))
    num_pages = 2 * max(num_src_pages, num_dst_blocks) + 3
    rng = np.random.default_rng([num_tokens, prefix_blocks])
    src_ids = [int(i) for i in rng.permutation(num_pages)[:num_src_pages]]
    dst_ids = [int(i) for i in rng.permutation(num_pages)[:num_dst_blocks]]
    cached_ids, suffix_ids = dst_ids[:prefix_blocks], dst_ids[prefix_blocks:]
    last = num_src_pages - 1
    tag = "dsa.idx.l6"

    geometry, call = _register_stage(0, STAGE_LAYERS[0], num_tokens, src_ids)
    assert geometry[tag] == (SAL_PAGE_BYTES, SAL_PAGE_BYTES)
    (registration,) = [reg for reg in call["pool_spans"] if reg.tag == tag]
    skips = _decode_tag_skips(
        {tag: SAL_PAGE_BYTES}, page_tokens=PAGE, dcp=DCP, skip_tokens=skip_tokens
    )
    # Whole pages only: the clip never cuts a SAL page's lanes.
    assert skips == {tag: prefix_blocks * SAL_PAGE_BYTES}

    records = np.random.default_rng([num_tokens, prefix_blocks, 1]).integers(
        0, 256, size=(num_tokens, RECORD_BYTES), dtype=np.uint8
    )
    src_cache = _producer_cache(records, src_ids, num_pages)
    dst = [np.zeros((num_pages, SAL_PAGE_BYTES), dtype=np.uint8) for _ in range(DCP)]
    for pages in dst:
        pages[cached_ids] = _CACHED
    dst = _replay(
        registration,
        dcp=DCP,
        live=SAL_PAGE_BYTES,
        dst_ids=suffix_ids,
        src_pages=src_cache.reshape(num_pages, SAL_PAGE_BYTES),
        num_pages=num_pages,
        tag_skip=skips[tag],
        dst=dst,
    )
    native = _native_decode_caches(records, dst_ids, num_pages)
    for rank in range(DCP):
        assert (dst[rank][cached_ids] == _CACHED).all()
        for local_page in range(prefix_blocks, num_dst_blocks):
            block = dst_ids[local_page]
            if local_page * DCP + rank <= last:
                np.testing.assert_array_equal(
                    dst[rank][block], native[rank][block].reshape(-1)
                )
        # The reader's side, for the pulled tokens only.
        local = np.arange(int(cp_local_length(num_tokens, rank, DCP, PAGE)))
        positions = np.asarray(cp_local_to_global(local, rank, DCP, PAGE))
        pulled = positions >= skip_tokens
        local, positions = local[pulled], positions[pulled]
        pages = dst[rank].reshape(num_pages, SAL_ROWS * 4, PAGE)
        read = pages[np.asarray(dst_ids)[local // PAGE], :, local % PAGE]
        np.testing.assert_array_equal(read[:, :RECORD_BYTES], records[positions])
        assert not read[:, RECORD_BYTES:].any()


@pytest.mark.parametrize("interleave", [128, 4])
def test_sal_page_never_splits_below_a_whole_page_interleave(interleave):
    geometry = dict(
        page_tokens=PAGE,
        live_bytes_per_block=SAL_PAGE_BYTES,
        row_bytes=SAL_PAGE_BYTES,
    )
    assert glm_dcp_chunk_bytes(**geometry, interleave_tokens=PAGE) == SAL_PAGE_BYTES
    with pytest.raises(ValueError, match="whole packed rows"):
        glm_dcp_chunk_bytes(**geometry, interleave_tokens=interleave)


# ---------------------------------------------------------------------------
# Admission: a DCP decode launched at interleave == block size, and the
# pipeline TP1 producer feeding it whole pages.
# ---------------------------------------------------------------------------


class _ManifestBuilt(Exception):
    """Admission got past the SEQ_ALONG_LANE checks and built the manifest."""


@pytest.mark.parametrize(
    ("engine", "message"),
    [
        ("dcp_decode", None),
        # The worker's interleave is vLLM's post-build override, so the
        # worker does not judge it; the scheduler checks the launch value.
        ("dcp_decode_interleave_4", None),
        ("tp1_decode", "only on a DCP engine, got topology dp1_decode"),
        # Its DCP destination keeps every page on one rank.
        ("pp_producer", None),
        # Under DCP identity a TP/DCP producer ships its SEQ_ALONG_LANE pages
        # to the same-index decode rank; the checks above do not apply.
        ("identity_producer", None),
    ],
)
def test_glm_worker_admits_sal_only_on_a_dcp_decode_and_its_pp_producer(
    engine, message
):
    worker = {
        "dcp_decode": lambda: _dcp_decode(),
        "dcp_decode_interleave_4": lambda: _dcp_decode(interleave=4),
        "tp1_decode": lambda: _make_raiden_worker(
            tp_rank=0, tp_size=1, is_producer=False, block_size=PAGE
        ),
        "pp_producer": _pp_producer,
        "identity_producer": _identity_producer,
    }[engine]()
    worker.named_kv_caches = _stage_caches(STAGE_LAYERS[0])
    with (
        patch(
            f"{_MOD}._raiden_glm_dcp_identity",
            return_value=engine == "identity_producer",
        ),
        patch.object(worker, "_raiden_stage3_enabled", return_value=True),
        patch.object(worker, "_maybe_host_reshard_store"),
        patch(f"{_MOD}._resolved_reshard_controller_address", return_value="c:1"),
        patch(f"{_MOD}._glm_indexer_seq_along_lane", return_value=True),
        patch(f"{_MOD}._raiden_dst_shards", return_value=DCP),
        patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_POOL_TAGS_PER_LAYER", True, create=True),
        patch("vllm_torchtpu.distributed.dcp.get_dcp_rank", return_value=0),
        patch.object(
            rpm, "verify_storage_binding", side_effect=_ManifestBuilt
        ) as verify,
        pytest.raises(_ManifestBuilt if message is None else ValueError) as error,
    ):
        worker._admit_raiden_glm_kv_cache(MagicMock(kv_cache_raw_tensors=()))
    if message is not None:
        assert message in str(error.value)
        verify.assert_not_called()
        return
    manifest = verify.call_args.kwargs["manifest"]
    pools = manifest.pools_of_class(rpm.TAG_DSA_IDX)
    assert [pool.tag for pool in pools] == [f"dsa.idx.l{i}" for i in (0, 1, 2, 6)]
    for pool in pools:
        assert [(r.unit_bytes, r.num_units) for r in pool.regions] == [
            (SAL_PAGE_BYTES, 1)
        ]


def test_sal_decode_check_refuses_a_producer():
    worker = _pp_producer()
    with pytest.raises(ValueError, match="only on a DCP decode, got topology tp1_"):
        worker._validate_glm_seq_along_lane_decode("tp1_prefill")


@pytest.mark.parametrize(
    ("dst_dcp", "dst_interleave", "message"),
    [
        (DCP, PAGE, None),
        (DCP, 128, "to the block size 256, got 128"),
        (DCP, 8, "to the block size 256, got 8"),
        (1, PAGE, "only on a DCP engine, got topology tp1_prefill"),
    ],
)
def test_pipeline_producer_admits_sal_only_as_whole_pages(
    dst_dcp, dst_interleave, message
):
    worker = _pp_producer(dst_dcp=dst_dcp, dst_interleave=dst_interleave)
    worker.named_kv_caches = _stage_caches(STAGE_LAYERS[0])
    with (
        patch.object(worker, "_raiden_stage3_enabled", return_value=True),
        patch.object(worker, "_maybe_host_reshard_store"),
        patch(f"{_MOD}._resolved_reshard_controller_address", return_value="c:1"),
        patch(f"{_MOD}._glm_indexer_seq_along_lane", return_value=True),
        patch(f"{_MOD}._raiden_dst_shards", return_value=DCP),
        patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_POOL_TAGS_PER_LAYER", True, create=True),
        patch.object(
            rpm, "verify_storage_binding", side_effect=_ManifestBuilt
        ) as verify,
        pytest.raises(_ManifestBuilt if message is None else ValueError) as error,
    ):
        worker._admit_raiden_glm_kv_cache(MagicMock(kv_cache_raw_tensors=()))
    if message is not None:
        assert message in str(error.value)
        verify.assert_not_called()
        return
    manifest = verify.call_args.kwargs["manifest"]
    pools = manifest.pools_of_class(rpm.TAG_DSA_IDX)
    assert [pool.tag for pool in pools] == [f"dsa.idx.l{i}" for i in (0, 1, 2, 6)]
    for pool in pools:
        assert [(r.unit_bytes, r.num_units) for r in pool.regions] == [
            (SAL_PAGE_BYTES, 1)
        ]


def test_sal_producer_check_refuses_a_decode_without_dcp():
    worker = _make_raiden_worker(tp_rank=0, tp_size=1, is_producer=False)
    with pytest.raises(ValueError, match="only on a DCP engine, got topology dp1_"):
        worker._validate_glm_seq_along_lane_producer("dp1_decode")


@pytest.mark.parametrize(
    ("tp_size", "pp_size", "is_producer", "refused"),
    [
        (1, PP, True, False),
        # One condition fails in each case below; the DCP destination keeps
        # every page on one rank, so only that condition refuses.
        (2, PP, True, True),
        (1, 1, True, True),
        (1, PP, False, True),
    ],
)
def test_sal_producer_check_refuses_each_condition_alone(
    tp_size, pp_size, is_producer, refused
):
    worker = _make_raiden_worker(
        tp_rank=0,
        tp_size=tp_size,
        pp_size=pp_size,
        is_producer=is_producer,
        block_size=PAGE,
    )
    worker.vllm_config.kv_transfer_config.kv_connector_extra_config = {
        "destination_decode_context_parallel_size": DCP,
        "destination_cp_kv_cache_interleave_size": PAGE,
    }
    with patch(f"{_MOD}._raiden_dst_shards", return_value=DCP):
        if not refused:
            worker._validate_glm_seq_along_lane_producer("tp1_prefill")
            return
        with pytest.raises(ValueError, match="a pipeline TP1 producer feeding a DCP"):
            worker._validate_glm_seq_along_lane_producer("tp1_prefill")


@pytest.mark.parametrize(
    ("dcp", "interleave", "sal", "identity", "refused"),
    [
        (DCP, PAGE, True, False, False),
        (DCP, 4, True, False, True),
        # Packed rows: no startup constraint; every load still compares the
        # producer's dst_interleave_size with this launch value.
        (DCP, 4, False, False, False),
        # No DCP: the worker's admission refuses SEQ_ALONG_LANE instead.
        (1, 1, True, False, False),
        # DCP identity keeps the configured interleave: rank k loads producer
        # rank k's pages whole, at any interleave.
        (DCP, 4, True, True, False),
    ],
)
def test_scheduler_checks_the_launch_interleave_of_a_sal_dcp_decode(
    dcp, interleave, sal, identity, refused
):
    cfg = _make_vllm_config(
        is_producer=False, block_size=PAGE, tp_size=DCP, interleave_size=interleave
    )
    cfg.parallel_config.decode_context_parallel_size = dcp
    with (
        patch(f"{_MOD}._use_raiden_stage3_transport", return_value=True),
        patch(f"{_MOD}._use_raiden_glm_admission", return_value=True),
        patch(f"{_MOD}._glm_indexer_seq_along_lane", return_value=sal),
        patch(f"{_MOD}._raiden_glm_dcp_identity", return_value=identity),
        patch(f"{_MOD}.dist_utils.get_kv_ips", return_value="127.0.0.1"),
        patch(f"{_MOD}.dist_utils.get_kv_ports", return_value=9100),
    ):
        if refused:
            with pytest.raises(
                ValueError,
                match="--cp-kv-cache-interleave-size equal to the block size 256, "
                "got 4",
            ):
                TPURaidenConnectorScheduler(cfg)
        else:
            TPURaidenConnectorScheduler(cfg)


# ---------------------------------------------------------------------------
# A packed-row peer never pairs with a SEQ_ALONG_LANE one.
# ---------------------------------------------------------------------------


def _fingerprint(layers, *, sal):
    return rlf.measured_glm_layout_fingerprint(
        _stage_manifest(layers, sal=sal),
        page_tokens=PAGE,
        layout_getter=_glm_layout_getter,
        package_version=_glm_versions,
        # Per-layer pool tags: the connector hashes no measured indexer page.
        hash_indexer=False,
        indexer_seq_along_lane=sal,
    )


def test_pp_dcp_fingerprint_matches_the_shared_golden():
    # Every stage, a short stage holding no indexer layer, and the decode's
    # full layer set hash alike, to the literal the producer side shares.
    for layers in (STAGE_LAYERS[0], STAGE_LAYERS[7], range(3, 6), range(79)):
        sal_fingerprint, sal_payload = _fingerprint(layers, sal=True)
        has_fingerprint, has_payload = _fingerprint(layers, sal=False)
        assert sal_payload == GOLDEN_SAL_PAYLOAD
        assert sal_fingerprint == GOLDEN_SAL_FINGERPRINT
        assert has_payload == GOLDEN_HAS_PAYLOAD
        assert has_fingerprint == GOLDEN_HAS_FINGERPRINT
    assert rlf.canonical_layout_fingerprint(GOLDEN_SAL_PAYLOAD) == (
        GOLDEN_SAL_FINGERPRINT
    )
    assert GOLDEN_SAL_FINGERPRINT != GOLDEN_HAS_FINGERPRINT


# The same caches with the rope NeoX permute on one or both legs
# (TPU_MLA_ROPE_NEOX_PERMUTE / TPU_INDEXER_ROPE_NEOX_PERMUTE): the payload
# declares mla_rope_order / indexer_rope_order = "half_split". A leg pair that
# permutes alike hashes to one of these on both sides, and any one-sided order
# does not pair. Computed with plain Python, as above.
_HALF_SPLIT_GOLDEN = {
    (True, "mla+indexer"): (
        "31e254c270b30d00b1e0546fbdc55cf5d947e3254e1b30b067f86f7019585496"
    ),
    (True, "mla"): "0fc0bb13593b02ea9c44e8e96d4466744746d558619d125e5056c3c6d918e3d1",
    (True, "indexer"): (
        "291f35ee37edfdf241998dea3a5cfa19f98b6e26762a886b00eb5a134466acbe"
    ),
    (False, "mla+indexer"): (
        "f216258c135d067ff3668e8566092a78061f8b0416c1ddb3b7288184b5a6b22e"
    ),
    (False, "mla"): (
        "99d23c033766770b9c3d909656ac9d95f14d7e1adf1844e32d2b8f4a97ba8cfe"
    ),
    (False, "indexer"): (
        "8e1c7bedfb788c9049538326ebb9fe4a0bcbf37b42810a86f75679b1c3a921b3"
    ),
}
_ROPE_ORDERS = {
    "mla+indexer": (True, True),
    "mla": (True, False),
    "indexer": (False, True),
}


def _pp_dcp_fingerprint(layers, *, sal, order=(False, False), versions=None):
    return rlf.measured_glm_layout_fingerprint(
        _stage_manifest(layers, sal=sal),
        page_tokens=PAGE,
        layout_getter=_glm_layout_getter,
        package_version=versions or _glm_versions,
        hash_indexer=False,
        indexer_seq_along_lane=sal,
        mla_rope_half_split=order[0],
        indexer_rope_half_split=order[1],
    )


@pytest.mark.parametrize("sal", [True, False])
@pytest.mark.parametrize("order", sorted(_ROPE_ORDERS))
def test_pp_dcp_half_split_fingerprint_matches_the_golden(sal, order):
    # Every stage, a short stage holding no indexer layer, and the decode's
    # full layer set hash alike, to one literal.
    for layers in (STAGE_LAYERS[0], STAGE_LAYERS[7], range(3, 6), range(79)):
        fingerprint, _ = _pp_dcp_fingerprint(layers, sal=sal, order=_ROPE_ORDERS[order])
        assert fingerprint == _HALF_SPLIT_GOLDEN[(sal, order)]


@pytest.mark.parametrize("sal", [True, False])
def test_pp_dcp_mixed_rope_orders_never_pair(sal):
    # A stage and the decode pair only on the same declared order: the four
    # orders (none, MLA, indexer, both) hash to four different values.
    stage = {
        order: _pp_dcp_fingerprint(STAGE_LAYERS[7], sal=sal, order=order)[0]
        for order in [(False, False), *_ROPE_ORDERS.values()]
    }
    decode = {
        order: _pp_dcp_fingerprint(range(79), sal=sal, order=order)[0]
        for order in stage
    }
    assert len(set(stage.values())) == 4
    for producer_order, producer in stage.items():
        for decode_order, decode_fp in decode.items():
            assert (producer == decode_fp) == (producer_order == decode_order)


def test_pp_dcp_fingerprints_with_the_run_wheels():
    # The fingerprint for these torch_tpu / libtpu versions (SEQ_ALONG_LANE):
    # 668dd54c... with the interleaved order on both legs, d8eedc4f... once
    # both legs permute both kinds.
    def run_wheels(package):
        return {
            "torch_tpu": "0.1.1+release.2026.9.22.20261003154636",
            "libtpu": "0.0.47",
        }[package]

    interleaved, payload = _pp_dcp_fingerprint(
        STAGE_LAYERS[7], sal=True, versions=run_wheels
    )
    assert payload["indexer_layout"] == "seq_along_lane"
    assert interleaved == (
        "668dd54c7291fe15856408760d4ba18e0dcf8949bdbfe0367c03dbd6fa1e9736"
    )
    half_split, payload = _pp_dcp_fingerprint(
        STAGE_LAYERS[7], sal=True, order=(True, True), versions=run_wheels
    )
    assert payload["mla_rope_order"] == payload["indexer_rope_order"] == "half_split"
    assert half_split == (
        "d8eedc4fda28c23fd370508b0a732837af9524a50e6cefd6a6e8aeea7aa87304"
    )


@pytest.mark.parametrize("per_layer_tags", [True, False])
@pytest.mark.parametrize("sal", [True, False])
def test_connector_hashes_the_measured_indexer_page_by_the_tag_policy(
    per_layer_tags, sal
):
    with (
        patch(
            f"{_MOD}.tpu_envs.TPU_RAIDEN_POOL_TAGS_PER_LAYER",
            per_layer_tags,
            create=True,
        ),
        patch.object(
            rlf, "measured_glm_layout_fingerprint", return_value=("fp", {})
        ) as measured,
    ):
        TPURaidenConnectorWorker._measure_raiden_glm_layout(
            "manifest", PAGE, indexer_seq_along_lane=sal
        )
    measured.assert_called_once_with(
        "manifest",
        page_tokens=PAGE,
        hash_indexer=not per_layer_tags,
        indexer_seq_along_lane=sal,
        # No rope order passed: the interleaved order, which declares nothing.
        mla_rope_half_split=False,
        indexer_rope_half_split=False,
    )


def _decode_scheduler():
    scheduler = _make_raiden_scheduler(is_producer=False, block_size=PAGE, tp_size=DCP)
    parallel_config = scheduler.vllm_config.parallel_config
    parallel_config.decode_context_parallel_size = DCP
    parallel_config.cp_kv_cache_interleave_size = PAGE
    return scheduler


def _load_params(src_layout):
    params = {
        "req_id": "prefill-request",
        "uuid": 11,
        "num_tokens": 4000,
        "src_controller_address": "prefill.test:27000",
        "src_job_name": "prefill",
        "src_engine_id": "prefill-0",
        "src_data_replica_idx": 0,
        "src_parallelism": PP,
        "dst_tp_size": DCP,
        "dst_dcp_size": DCP,
        "dst_interleave_size": PAGE,
    }
    if src_layout is not None:
        params["src_indexer_layout"] = src_layout
    return params


@pytest.mark.parametrize("decode_sal", [True, False])
@pytest.mark.parametrize("src_layout", ["seq_along_lane", "head_along_sublane", None])
def test_decode_refuses_a_producer_with_the_other_indexer_layout(
    decode_sal, src_layout
):
    scheduler = _decode_scheduler()
    request = SimpleNamespace(request_id="decode-request", num_prompt_tokens=4096)
    with (
        patch(f"{_MOD}._use_raiden_stage3_transport", return_value=True),
        patch(f"{_MOD}._use_raiden_glm_admission", return_value=True),
        patch(f"{_MOD}._glm_indexer_seq_along_lane", return_value=decode_sal),
    ):
        reason = scheduler._validate_load_params(request, _load_params(src_layout))
    # No key is a packed-row producer, as every producer before this one.
    if (src_layout == "seq_along_lane") == decode_sal:
        assert reason is None
    else:
        assert "indexer K cache layouts differ" in reason
        assert "VLLM_TPU_INDEXER_KV_CACHE_MODE" in reason


@pytest.mark.parametrize(
    ("sal", "identity"), [(True, False), (False, False), (True, True)]
)
def test_producer_names_only_a_sal_indexer_in_its_transfer_params(sal, identity):
    # A DCP identity pair compares the indexer page in its fingerprint, so its
    # params stay as they were.
    producer = _make_raiden_scheduler(is_producer=True, block_size=PAGE, pp_size=PP)
    producer.vllm_config.kv_transfer_config.kv_connector_extra_config = {
        "destination_decode_context_parallel_size": DCP,
        "destination_cp_kv_cache_interleave_size": PAGE,
    }
    req = SimpleNamespace(
        request_id="pipeline",
        num_prompt_tokens=5000,
        num_computed_tokens=5000,
        status=RequestStatus.FINISHED_LENGTH_CAPPED,
        kv_transfer_params=None,
    )
    with (
        patch(f"{_MOD}._use_raiden_stage3_transport", return_value=True),
        patch(f"{_MOD}._use_raiden_glm_admission", return_value=True),
        patch(f"{_MOD}._raiden_glm_dcp_identity", return_value=identity),
        patch(f"{_MOD}._glm_indexer_seq_along_lane", return_value=sal),
        patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_CONTROLLER_ADDRESS", "p:27000"),
        patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_ENGINE_ID", "producer"),
        patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_TRANSFER_PARALLELISM", PP),
        patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_MAX_TRANSFER_TOKENS", None),
        patch(f"{_MOD}._raiden_dst_shards", return_value=DCP),
    ):
        # 4999 transfer tokens over 256-token pages: 20 pages.
        delay, params = producer.request_finished(req, list(range(100, 120)))

    assert delay
    assert params["num_tokens"] == 4999
    assert params["dst_interleave_size"] == PAGE
    if sal and not identity:
        assert params["src_indexer_layout"] == "seq_along_lane"
    else:
        assert "src_indexer_layout" not in params
