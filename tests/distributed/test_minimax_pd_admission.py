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
"""MiniMax-M3 Stage-3 P/D admission (TPU_RAIDEN_MINIMAX_ADMISSION), CPU only.

Both legs run TP8/DCP4 at block 128: producer TP rank k ships its whole MSA
K/V, indexer, shared-scale and DSpark draft pages to decode TP rank k, one
page per 512-token scheduler block.
"""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from vllm.v1.request import RequestStatus

from vllm_torchtpu import envs as tpu_envs
from vllm_torchtpu.distributed.kv_transfer.raiden import pool_manifest as rpm
from vllm_torchtpu.distributed.kv_transfer.raiden.byte_spans import (
    lower_identity_spans,
)
from vllm_torchtpu.distributed.kv_transfer.raiden.layout_fingerprint import (
    measured_minimax_layout_fingerprint,
)
from vllm_torchtpu.distributed.kv_transfer.tpu_connector import (
    TPUConnectorMetadata,
)

from .test_tpu_connector import (
    _MOD,
    _FakeRaidenControllerFacade,
    _make_raiden_scheduler,
    _make_raiden_worker,
)

TP, DCP, PAGE = 8, 4, 128
NUM_BLOCKS = 6


class MiniMaxM3Cache:  # stands in for models.minimax_m3.attention.MiniMaxM3Cache
    pass


class MiniMaxM3ScaleCache(MiniMaxM3Cache):
    pass


class DraftAttention:
    pass


def _minimax_caches(num_layers=4, num_blocks=NUM_BLOCKS, draft_layers=1):
    """MiniMax-shaped per-rank caches at DCP4: int4 K/V with 2 KV heads per
    rank, the indexer with its folded scale row, a scale page on every 2nd
    (owner) layer, and fp8 DSpark draft caches whose names also end in
    ``.attn``."""
    named, layers = {}, {}
    for layer in range(num_layers):
        prefix = f"model.layers.{layer}.self_attn.attn"
        named[prefix] = torch.zeros(
            (num_blocks, PAGE // 8, 4, 2 * 128 * 2), dtype=torch.uint8
        )
        layers[prefix] = MiniMaxM3Cache()
        named[f"{prefix}.index_cache"] = torch.zeros(
            (num_blocks, PAGE // 8 + 1, 4, 128), dtype=torch.uint8
        )
        layers[f"{prefix}.index_cache"] = MiniMaxM3Cache()
        if layer % 2 == 0:
            named[f"{prefix}.scale_cache"] = torch.zeros(
                (num_blocks, 8, 128), dtype=torch.float32
            )
            layers[f"{prefix}.scale_cache"] = MiniMaxM3ScaleCache()
    for layer in range(draft_layers):
        name = f"draft.layers.{num_layers + layer}.self_attn.attn"
        named[name] = torch.zeros((num_blocks, PAGE, 2, 4, 128), dtype=torch.uint8)
        layers[name] = DraftAttention()
    return named, layers


def _manifest(**kwargs):
    named, layers = _minimax_caches(**kwargs)
    classes = {name: rpm.classify_minimax_cache(name, layers[name]) for name in named}
    return rpm.build_minimax_pool_manifest(
        named_kv_caches=named, raw_tensors=(), cache_classes=classes
    )


def _version(name):
    return {"torch_tpu": "t", "libtpu": "l"}[name]


def _attrs(**overrides):
    attrs = {
        "tp": TP,
        "dcp": DCP,
        "interleave": PAGE,
        "kv_cache_dtype": "int4_per_token_head",
        "kv4_shared_scales": True,
        "dspark_one_kv_write": True,
        "dspark_context_kv_cat": True,
        "draft_dcp_pair_merge": True,
    }
    attrs.update(overrides)
    return attrs


def _minimax_worker(*, tp_rank=5, is_producer=True, dst_interleave=PAGE):
    worker = _make_raiden_worker(
        tp_rank=tp_rank, tp_size=TP, is_producer=is_producer, block_size=PAGE
    )
    cfg = worker.vllm_config
    cfg.parallel_config.decode_context_parallel_size = DCP
    cfg.parallel_config.cp_kv_cache_interleave_size = PAGE
    cfg.kv_transfer_config.kv_connector_extra_config = {
        "destination_decode_context_parallel_size": DCP,
        "destination_cp_kv_cache_interleave_size": dst_interleave,
    }
    return worker


# ---------------------------------------------------------------------------
# Flag and spans
# ---------------------------------------------------------------------------


def test_minimax_admission_is_off_by_default(monkeypatch):
    monkeypatch.delenv("TPU_RAIDEN_MINIMAX_ADMISSION", raising=False)
    monkeypatch.setenv("TPU_USE_RAIDEN_KV_CACHE_MANAGER", "1")
    assert not tpu_envs.use_raiden_minimax_admission()
    monkeypatch.setenv("TPU_RAIDEN_MINIMAX_ADMISSION", "1")
    assert tpu_envs.use_raiden_minimax_admission()


def test_identity_spans_ship_every_page_whole_to_the_same_tp_rank():
    live = 4096
    # 1100 tokens over 512-token scheduler blocks: three pages, the tail whole.
    registration = lower_identity_spans(
        tag="msa.kv.l0",
        num_tokens=1100,
        scheduler_block_tokens=PAGE * DCP,
        dst_unit_ordinal=5,
        live_bytes_per_block=live,
        block_ids=[9, 3, 12],
    )
    assert registration.block_ids == (9, 3, 12)
    assert registration.declared_bytes == 3 * live
    assert [
        (s.src_block_ordinal, s.src_offset_bytes, s.dst_offset_bytes, s.size_bytes)
        for s in registration.spans
    ] == [(page, 0, page * live, live) for page in range(3)]
    assert {s.dst_unit_ordinal for s in registration.spans} == {5}


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"block_ids": [1, 2]}, "complete request scheduler block set"),
        ({"tag": ""}, "tag must not be empty"),
        ({"num_tokens": 0}, "num_tokens must be positive"),
        ({"dst_unit_ordinal": -1}, "dst_unit_ordinal"),
    ],
)
def test_identity_spans_fail_closed(overrides, message):
    kwargs = dict(
        tag="msa.idx.l0",
        num_tokens=1100,
        scheduler_block_tokens=PAGE * DCP,
        dst_unit_ordinal=0,
        live_bytes_per_block=64,
        block_ids=[1, 2, 3],
    )
    kwargs.update(overrides)
    with pytest.raises(ValueError, match=message):
        lower_identity_spans(**kwargs)


# ---------------------------------------------------------------------------
# Manifest and fingerprint
# ---------------------------------------------------------------------------


def test_manifest_covers_kv_index_shared_scale_and_draft_pages():
    manifest = _manifest()
    classes = [rpm.class_tag(pool.tag) for pool in manifest.pools]
    assert classes.count("msa.kv") == 4
    assert classes.count("msa.idx") == 4
    # Shared scales: owners only (layers 0 and 2).
    assert classes.count("msa.scale") == 2
    # The draft layer ends in `.attn` too; its layer object decides.
    assert classes.count("dspark.fa") == 1
    assert manifest.binding == rpm.BINDING_PRIVATE_TYPED
    assert len({pool.tag for pool in manifest.pools}) == len(manifest.pools)
    assert {pool.num_blocks for pool in manifest.pools} == {NUM_BLOCKS}
    by_tag = {pool.tag: pool for pool in manifest.pools}
    assert by_tag["msa.kv.l0"].block_stride_bytes == 16 * 4 * 512
    assert by_tag["msa.idx.l3"].block_stride_bytes == 17 * 4 * 128
    assert by_tag["msa.scale.l1"].layer_name.startswith("model.layers.2.")
    assert by_tag["msa.scale.l1"].block_stride_bytes == 8 * 128 * 4
    assert by_tag["dspark.fa.l0"].block_stride_bytes == PAGE * 2 * 4 * 128
    for pool in manifest.pools:
        (region,) = pool.regions
        assert region.num_units == 1
        assert region.unit_bytes == pool.block_stride_bytes
        assert pool.live_bytes_per_block == pool.block_stride_bytes


def test_manifest_storages_are_exactly_the_typed_caches():
    named, layers = _minimax_caches()
    classes = {name: rpm.classify_minimax_cache(name, layers[name]) for name in named}
    manifest = rpm.build_minimax_pool_manifest(
        named_kv_caches=named, raw_tensors=(), cache_classes=classes
    )
    assert rpm.verify_storage_binding(manifest, named, ()) == len(named)


def test_manifest_rejects_a_block_count_mismatch_and_unknown_classes():
    named, layers = _minimax_caches()
    classes = {name: rpm.classify_minimax_cache(name, layers[name]) for name in named}
    bad = dict(named)
    bad["model.layers.1.self_attn.attn"] = torch.zeros(
        (NUM_BLOCKS + 1, 16, 4, 512), dtype=torch.uint8
    )
    with pytest.raises(rpm.ManifestError, match="disagree on num_blocks"):
        rpm.build_minimax_pool_manifest(
            named_kv_caches=bad, raw_tensors=(), cache_classes=classes
        )
    classes.pop("model.layers.0.self_attn.attn.index_cache")
    with pytest.raises(rpm.ManifestError, match="no cache class"):
        rpm.build_minimax_pool_manifest(
            named_kv_caches=named, raw_tensors=(), cache_classes=classes
        )


def test_manifest_rejects_aliased_raw_storage():
    named, layers = _minimax_caches(num_layers=1, draft_layers=0)
    classes = {name: rpm.classify_minimax_cache(name, layers[name]) for name in named}
    raw = tuple(named.values())
    with pytest.raises(rpm.ManifestError, match="private typed"):
        rpm.build_minimax_pool_manifest(
            named_kv_caches=named, raw_tensors=raw, cache_classes=classes
        )


def test_fingerprint_matches_identical_peers_and_splits_on_any_layout_change():
    fingerprint, payload = measured_minimax_layout_fingerprint(
        _manifest(), page_tokens=PAGE, layout_attrs=_attrs(), package_version=_version
    )
    # Pool sizes stay out: a peer with a bigger pool matches.
    same, _ = measured_minimax_layout_fingerprint(
        _manifest(num_blocks=NUM_BLOCKS * 3),
        page_tokens=PAGE,
        layout_attrs=_attrs(),
        package_version=_version,
    )
    assert same == fingerprint
    assert payload["pools"]["msa.kv.l0"]["page_shape"] == [16, 4, 512]
    for changed in (
        measured_minimax_layout_fingerprint(
            _manifest(),
            page_tokens=PAGE,
            layout_attrs=_attrs(dcp=2),
            package_version=_version,
        ),
        measured_minimax_layout_fingerprint(
            _manifest(),
            page_tokens=PAGE,
            layout_attrs=_attrs(kv4_shared_scales=False),
            package_version=_version,
        ),
        measured_minimax_layout_fingerprint(
            _manifest(draft_layers=0),
            page_tokens=PAGE,
            layout_attrs=_attrs(),
            package_version=_version,
        ),
        measured_minimax_layout_fingerprint(
            _manifest(), page_tokens=64, layout_attrs=_attrs(), package_version=_version
        ),
    ):
        assert changed[0] != fingerprint


# ---------------------------------------------------------------------------
# Worker: topology, span registration, staging, flag exclusion
# ---------------------------------------------------------------------------


def test_topology_admits_tp8_dcp4_on_both_legs():
    with patch(f"{_MOD}._raiden_dst_shards", return_value=TP):
        producer = _minimax_worker()._raiden_minimax_admission_topology()
        consumer = _minimax_worker(
            is_producer=False
        )._raiden_minimax_admission_topology()
    assert producer == "tp8dcp4_prefill"
    assert consumer == "tp8dcp4_decode"


def test_topology_rejects_a_destination_of_other_geometry():
    with (
        patch(f"{_MOD}._raiden_dst_shards", return_value=TP),
        pytest.raises(ValueError, match="destination's TP, DCP"),
    ):
        _minimax_worker(dst_interleave=64)._raiden_minimax_admission_topology()
    with (
        patch(f"{_MOD}._raiden_dst_shards", return_value=DCP),
        pytest.raises(ValueError, match="destination's TP, DCP"),
    ):
        _minimax_worker()._raiden_minimax_admission_topology()
    worker = _minimax_worker()
    worker.vllm_config.parallel_config.data_parallel_size = 2
    with pytest.raises(ValueError, match="dp1"):
        worker._raiden_minimax_admission_topology()


def test_producer_registers_whole_pages_of_every_pool_to_its_tp_rank():
    manifest = _manifest()
    worker = _minimax_worker(tp_rank=5)
    worker._stage3_row_geometry = worker._measure_minimax_tag_geometry(manifest)
    facade = _FakeRaidenControllerFacade()
    worker._raiden_controller_facade = facade
    worker._raiden_controller_address = "localhost:27000"
    worker._raiden_work_unit = SimpleNamespace(job_name="prefill", rank=5)
    meta = TPUConnectorMetadata()
    # 1100 tokens at 512 per scheduler block: three pages.
    meta.reqs_to_send["request"] = SimpleNamespace(
        uuid=7, local_block_ids=[4, 1, 5], num_tokens=1100, expiration_time=1e20
    )
    with (
        patch(f"{_MOD}._use_raiden_minimax_admission", return_value=True),
        patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_TRANSFER_PARALLELISM", TP),
        patch(f"{_MOD}._raiden_dst_shards", return_value=TP),
    ):
        worker._register_stage3_request_row_spans(meta)

    (call,) = facade.register_request_blocks_calls
    assert call["block_ids"] == [4, 1, 5]
    tags = [registration.tag for registration in call["pool_spans"]]
    assert tags == [pool.tag for pool in manifest.pools]
    for registration in call["pool_spans"]:
        live = worker._stage3_row_geometry[registration.tag][0]
        assert [
            (s.src_block_ordinal, s.dst_offset_bytes, s.size_bytes, s.dst_unit_ordinal)
            for s in registration.spans
        ] == [(page, page * live, live, 5) for page in range(3)]


def test_minimax_pools_get_bounded_staging_hints():
    manifest = _manifest()
    worker = _minimax_worker()
    worker.vllm_config.model_config.max_model_len = 4096
    groups = [SimpleNamespace(layer_names=[pool.layer_name for pool in manifest.pools])]
    hints = worker._raiden_staging_blocks_per_pool(manifest, groups)
    # 4096 tokens / 512 per scheduler block: 8 pages per request, never the
    # full host mirror (0).
    assert hints == [8] * len(manifest.pools)


def test_minimax_admission_excludes_other_admissions():
    worker = _minimax_worker()
    with (
        patch(f"{_MOD}._use_raiden_glm_admission", return_value=True),
        patch(f"{_MOD}._use_raiden_minimax_admission", return_value=True),
        pytest.raises(RuntimeError, match="mutually exclusive"),
    ):
        worker.register_runner(SimpleNamespace())


def test_minimax_admission_dispatches_to_its_admit():
    worker = _minimax_worker()
    with (
        patch(f"{_MOD}._use_raiden_glm_admission", return_value=False),
        patch(f"{_MOD}._use_raiden_dsv4_admission", return_value=False),
        patch(f"{_MOD}._use_raiden_minimax_admission", return_value=True),
        patch.object(worker, "_admit_raiden_minimax_kv_cache") as admit,
    ):
        worker.register_runner(SimpleNamespace())
    admit.assert_called_once()


# ---------------------------------------------------------------------------
# Scheduler: producer handoff and consumer geometry check
# ---------------------------------------------------------------------------


def test_producer_publishes_whole_512_token_blocks_and_its_geometry():
    producer = _make_raiden_scheduler(is_producer=True, block_size=PAGE, tp_size=TP)
    cfg = producer.vllm_config
    cfg.parallel_config.decode_context_parallel_size = DCP
    cfg.parallel_config.cp_kv_cache_interleave_size = PAGE
    cfg.kv_transfer_config.kv_connector_extra_config = {
        "destination_decode_context_parallel_size": DCP,
        "destination_cp_kv_cache_interleave_size": PAGE,
    }
    req = SimpleNamespace(
        request_id="mm",
        num_prompt_tokens=1101,
        num_computed_tokens=1101,
        status=RequestStatus.FINISHED_LENGTH_CAPPED,
        kv_transfer_params=None,
    )
    with (
        patch(f"{_MOD}._use_raiden_stage3_transport", return_value=True),
        patch(f"{_MOD}._use_raiden_minimax_admission", return_value=True),
        patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_CONTROLLER_ADDRESS", "p:27000"),
        patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_ENGINE_ID", "producer"),
        patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_TRANSFER_PARALLELISM", TP),
        patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_MAX_TRANSFER_TOKENS", None),
        patch(f"{_MOD}._raiden_dst_shards", return_value=TP),
    ):
        delay, params = producer.request_finished(req, [10, 11, 12])

    assert delay
    # cached == prompt - 1 on the decode: the last token is recomputed there.
    assert params["num_tokens"] == 1100
    assert params["src_parallelism"] == TP
    assert params["dst_tp_size"] == TP
    assert params["dst_dcp_size"] == DCP
    assert params["dst_interleave_size"] == PAGE
    assert producer.reqs_to_send["mm"].local_block_ids == [10, 11, 12]
