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
"""Raiden Stage-3 for a MiniMax M3 pipeline producer (PP x TP 1): per-layer
pool tags, the admission topology, and whole-page spans to a TP 8 / DCP 8
decode (page ``b`` to rank ``b % 8``)."""

import importlib.util
import threading
import types

import pytest

from vllm_torchtpu.distributed.kv_transfer import tpu_connector as tc
from vllm_torchtpu.distributed.kv_transfer.raiden import pool_manifest as rpm
from vllm_torchtpu.distributed.kv_transfer.raiden.byte_spans import (
    lower_glm_dcp_row_spans,
    lower_head_major_dcp_spans,
)

from .raiden_test_utils import minimax_m3_named_kv_caches, minimax_m3_vllm_config


def _stage_caches(first_layer, num_layers, **kw):
    """One stage's caches: layers [first_layer, first_layer + num_layers)
    with all 4 KV heads per row (TP 1)."""
    caches = minimax_m3_named_kv_caches(
        num_layers=first_layer + num_layers, dcp_kv_heads=4, shared_scales=1, **kw
    )
    keep = {f"model.layers.{i}." for i in range(first_layer, first_layer + num_layers)}
    return {
        name: t
        for name, t in caches.items()
        if any((name + ".").startswith(k) for k in keep)
    }


def test_per_layer_tags_name_the_stage_layers():
    caches = _stage_caches(8, 3, num_draft_layers=0)
    manifest = rpm.build_minimax_m3_pool_manifest(
        named_kv_caches=caches,
        raw_tensors=(),
        block_size_tokens=128,
        per_layer_tags=True,
    )
    tags = [pool.tag for pool in manifest.pools]
    assert tags == [
        *(f"mm3.kv.l{i}" for i in (8, 9, 10)),
        *(f"mm3.idx.l{i}" for i in (8, 9, 10)),
        *(f"mm3.scale.l{i}" for i in (8, 9, 10)),
    ]
    # Geometry stays per cache class (the GLM per-layer convention).
    geo = manifest.geometry_by_tag()
    # [K_0 | V_0 | ... | K_3 | V_3] int4 rows: the decode DCP 8 rank's row.
    assert geo["mm3.kv"]["block_stride_bytes"] == 16 * 4 * 1024
    # Without the flag the tags are unchanged.
    plain = rpm.build_minimax_m3_pool_manifest(
        named_kv_caches=caches, raw_tensors=(), block_size_tokens=128
    )
    assert {p.tag for p in plain.pools} == {"mm3.kv", "mm3.idx", "mm3.scale"}


def test_per_layer_tags_refuse_shared_scale_storage():
    caches = minimax_m3_named_kv_caches(
        num_layers=4, num_draft_layers=0, shared_scales=2, alias_shared_scales=True
    )
    with pytest.raises(rpm.ManifestError, match="share one storage"):
        rpm.build_minimax_m3_pool_manifest(
            named_kv_caches=caches,
            raw_tensors=(),
            block_size_tokens=128,
            per_layer_tags=True,
        )


def _draft_config(draft_kv_heads=4, dst_dcp=8):
    cfg = minimax_m3_vllm_config(is_producer=True, dcp_size=dst_dcp, tp_size=1)
    cfg.speculative_config = types.SimpleNamespace(
        draft_model_config=types.SimpleNamespace(
            get_total_num_kv_heads=lambda: draft_kv_heads
        )
    )
    return cfg


def test_pipeline_draft_pools_need_head_major(monkeypatch):
    monkeypatch.setattr(tc.tpu_envs, "TPU_RAIDEN_DST_SHARDS", 8)
    cfg = _draft_config()
    caches = _stage_caches(0, 2, num_draft_layers=0)
    manifest = rpm.build_minimax_m3_pool_manifest(
        named_kv_caches=caches,
        raw_tensors=(),
        block_size_tokens=128,
        per_layer_tags=True,
    )
    monkeypatch.setattr(tc, "_minimax_m3_draft_head_major", lambda _: False)
    tc._check_minimax_m3_pipeline_pools(manifest, cfg)  # target caches only
    with_draft = minimax_m3_named_kv_caches(
        num_layers=2, num_draft_layers=1, dcp_kv_heads=4, shared_scales=1
    )
    manifest = rpm.build_minimax_m3_pool_manifest(
        named_kv_caches=with_draft,
        raw_tensors=(),
        block_size_tokens=128,
        per_layer_tags=True,
    )
    with pytest.raises(NotImplementedError, match="head-major"):
        tc._check_minimax_m3_pipeline_pools(manifest, cfg)
    monkeypatch.setattr(tc, "_minimax_m3_draft_head_major", lambda _: True)
    tc._check_minimax_m3_pipeline_pools(manifest, cfg)
    with pytest.raises(ValueError, match="must divide the destination DCP"):
        tc._check_minimax_m3_pipeline_pools(manifest, _draft_config(3))
    assert tc._minimax_m3_draft_head_ranks(cfg, 8) == 2


def test_head_major_draft_spans():
    """Page b, head h -> rank h * head_ranks + b % head_ranks, block slot
    (b % 8) // head_ranks of the page of logical block b // 8."""
    heads, head_ranks = 4, 2
    chunk = 128 * 2 * 128  # 128 fp8 token-heads (K, V) of 128 lanes
    num_tokens = 9 * 128 + 1  # 10 pages: logical blocks 0 and 1
    reg = lower_head_major_dcp_spans(
        tag="mm3.draft.l60",
        num_tokens=num_tokens,
        page_tokens=128,
        live_bytes_per_block=heads * chunk,
        num_heads=heads,
        block_ids=list(range(10)),
        dst_dcp_size=8,
        dst_head_ranks=head_ranks,
    )
    assert reg.dst_space_version == 1
    # Two whole logical blocks: 16 blocks x 4 heads, past page 9 page 9 again.
    assert len(reg.spans) == 16 * heads
    for i, span in enumerate(reg.spans):
        block, head = divmod(i, heads)
        assert span.src_block_ordinal == min(block, 9)
        assert span.src_offset_bytes == head * chunk
        assert span.size_bytes == chunk
        assert span.dst_unit_ordinal == head * head_ranks + block % head_ranks
        slot = block // 8 * heads + block % 8 // head_ranks
        assert span.dst_offset_bytes == slot * chunk
    # Every rank receives the same bytes: 2 logical blocks of 4 slots each.
    per_unit = {}
    for span in reg.spans:
        per_unit[span.dst_unit_ordinal] = per_unit.get(span.dst_unit_ordinal, 0) + 1
    assert per_unit == {u: 2 * heads for u in range(8)}
    with pytest.raises(ValueError, match="one block per source head"):
        lower_head_major_dcp_spans(
            tag="t",
            num_tokens=num_tokens,
            page_tokens=128,
            live_bytes_per_block=heads * chunk,
            num_heads=heads,
            block_ids=list(range(10)),
            dst_dcp_size=8,
            dst_head_ranks=4,
        )


def test_whole_pages_round_robin_over_decode_dcp():
    stride = 16 * 4 * 1024
    num_tokens = 20 * 128 + 5  # 21 pages
    blocks = list(range(100, 121))
    reg = lower_glm_dcp_row_spans(
        tag="mm3.kv.l8",
        num_tokens=num_tokens,
        page_tokens=128,
        live_bytes_per_block=stride,
        row_bytes=stride,
        block_ids=blocks,
        dst_dcp_size=8,
        interleave_tokens=128,
    )
    real = [s for s in reg.spans]
    # Every page whole, to rank page % 8 at slot page // 8 of its pages.
    for page in range(21):
        span = real[page]
        assert span.src_block_ordinal == page
        assert span.src_offset_bytes == 0
        assert span.size_bytes == stride
        assert span.dst_unit_ordinal == page % 8
        assert span.dst_offset_bytes == page // 8 * stride
    assert reg.block_ids == tuple(blocks)


def _topology(monkeypatch, *, pp=8, tp=1, dcp=1, dst_shards=8, dst_dcp=8,
              interleave=128, per_layer=True, producer=True):  # fmt: skip
    cfg = minimax_m3_vllm_config(is_producer=producer, dcp_size=dst_dcp, tp_size=tp)
    cfg.parallel_config.pipeline_parallel_size = pp
    cfg.parallel_config.decode_context_parallel_size = dcp
    cfg.kv_transfer_config.kv_connector_extra_config[
        "destination_cp_kv_cache_interleave_size"
    ] = interleave
    monkeypatch.setattr(tc.tpu_envs, "TPU_RAIDEN_DST_SHARDS", dst_shards)
    monkeypatch.setattr(tc.tpu_envs, "TPU_RAIDEN_POOL_TAGS_PER_LAYER", per_layer)
    worker = types.SimpleNamespace(vllm_config=cfg, tp_size=tp, is_producer=producer)
    worker._raiden_minimax_pipeline_topology = types.MethodType(
        tc.TPURaidenConnectorWorker._raiden_minimax_pipeline_topology, worker
    )
    return tc.TPURaidenConnectorWorker._raiden_minimax_admission_topology(worker)


def test_pipeline_producer_topology(monkeypatch):
    assert _topology(monkeypatch) == "pp8_prefill"
    assert _topology(monkeypatch, pp=4) == "pp4_prefill"
    with pytest.raises(ValueError, match="TPU_RAIDEN_POOL_TAGS_PER_LAYER"):
        _topology(monkeypatch, per_layer=False)
    with pytest.raises(ValueError, match="tensor_parallel_size=1"):
        _topology(monkeypatch, tp=2)
    with pytest.raises(ValueError, match="whole 128-token pages"):
        _topology(monkeypatch, interleave=64)
    with pytest.raises(ValueError, match="whole 128-token pages"):
        _topology(monkeypatch, dst_shards=8, dst_dcp=4)
    with pytest.raises(ValueError, match="consumer requires PP=1"):
        _topology(monkeypatch, producer=False)


# ---------------------------------------------------------------------------
# Startup: register_runner for a PP 8 x TP 1 producer stage and its TP 8 /
# DCP 8 destination, through the real admission path (fake engine,
# controller and TPU layouts).
# ---------------------------------------------------------------------------


def _fake_layout(tensor):
    shape = tuple(tensor.shape)
    order = tuple(range(len(shape) - 1, -1, -1))
    if len(shape) == 3:
        return (order, ((8, 128),), 32)
    p = shape[-2]
    return (order, ((p, 128), (p, 1)), 8 * tensor.element_size())


class _Engine:
    transfer_address = "10.0.0.7:24001"
    listener_address = "10.0.0.7:24002"

    def register_pools(self, pools, **kwargs):
        self.registered_pools = list(pools)
        return {"admitted": True, "pools": len(pools)}


class _Facade:
    def __init__(self):
        self.work_units = []
        self.request_blocks = []

    def register_work_unit(self, **kwargs):
        self.work_units.append(kwargs)

    def register_request_blocks(self, **kwargs):
        self.request_blocks.append(kwargs)


def _startup_env(monkeypatch, *, stage=7):
    from vllm_torchtpu.distributed.kv_transfer.raiden import layout_fingerprint as rlf

    for name, value in {
        "TPU_USE_RAIDEN_KV_CACHE_MANAGER": "1",
        "TPU_KV_RESHARD_TRANSPORT": "raiden",
        "TPU_RAIDEN_MINIMAX_ADMISSION": "1",
        "TPU_RAIDEN_CONTROLLER_ADDRESS": "10.0.0.1:47700",
        "TPU_RAIDEN_TRANSFER_PARALLELISM": "8",
        "TPU_RAIDEN_DST_SHARDS": "8",
        "TPU_RAIDEN_POOL_TAGS_PER_LAYER": "1",
    }.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(rlf, "_default_layout_getter", _fake_layout)
    monkeypatch.setattr(rpm, "materialize_storages", lambda _m: None)
    monkeypatch.setattr(
        "vllm.distributed.parallel_state.get_pp_group",
        lambda: types.SimpleNamespace(rank_in_group=stage),
    )


def _startup_worker(monkeypatch, *, producer, caches, tp_size, tp_rank=0, pp=8):
    cfg = minimax_m3_vllm_config(is_producer=producer, dcp_size=8, tp_size=tp_size)
    cfg.parallel_config.pipeline_parallel_size = pp
    if producer:
        cfg.parallel_config.decode_context_parallel_size = 1
    monkeypatch.setattr(
        f"{tc.__name__}.get_tensor_model_parallel_rank", lambda: tp_rank
    )
    monkeypatch.setattr(
        f"{tc.__name__}.get_tensor_model_parallel_world_size", lambda: tp_size
    )
    worker = tc.TPURaidenConnectorWorker(cfg)
    worker.named_kv_caches = dict(caches)
    engine, facade = _Engine(), _Facade()
    worker._construct_raiden_transfer_engine = lambda *a, **k: engine
    worker._new_raiden_controller_facade = lambda _addr: facade
    worker._new_raiden_id = lambda fields: types.SimpleNamespace(**fields)
    worker.register_runner(
        types.SimpleNamespace(kv_cache_raw_tensors=(), kv_cache_config=None)
    )
    return worker, facade


def _last_stage_caches():
    """Stage 7 of 8: layers 4 and 5 of a 6-layer stack plus the draft."""
    caches = minimax_m3_named_kv_caches(
        num_layers=6, num_draft_layers=1, dcp_kv_heads=4, shared_scales=1
    )
    return {
        n: t
        for n, t in caches.items()
        if not any(n.startswith(f"model.layers.{i}.") for i in range(4))
        and not any(n == f"model.layers.{i}.self_attn.attn" for i in range(4))
    }


def test_pipeline_producer_startup_registers_stage_unit(monkeypatch):
    _startup_env(monkeypatch, stage=7)
    monkeypatch.setattr(tc, "_minimax_m3_draft_head_major", lambda _: True)
    monkeypatch.setattr(tc, "_minimax_m3_draft_head_ranks", lambda _c, dcp: 2)
    caches = _last_stage_caches()
    worker, facade = _startup_worker(
        monkeypatch, producer=True, caches=caches, tp_size=1
    )
    assert not tc._uses_tp_stage3_source(worker.vllm_config)
    (unit,) = facade.work_units
    assert unit["transfer_parallelism"] == 8
    assert unit["transfer_rank"] == 7
    assert unit["unit"].job_replica_id.endswith("rank7")
    summary = worker.raiden_admission_summary()
    assert summary["topology"] == "pp8_prefill"
    # Geometry per exact (per-layer) pool tag, as the spans register.
    assert list(worker._stage3_row_geometry) == [
        "mm3.kv.l4",
        "mm3.kv.l5",
        "mm3.idx.l4",
        "mm3.idx.l5",
        "mm3.scale.l4",
        "mm3.scale.l5",
        "mm3.draft.l6",
    ]

    # A finished request registers row spans (page b to rank b % 8) for the
    # target pools and head-major spans for the draft.
    from vllm_torchtpu.distributed.kv_transfer.connector_metadata import (
        SendMeta,
        TPUConnectorMetadata,
    )

    worker.runner = types.SimpleNamespace()
    worker._flattened_kv_cache_tensors = lambda: []
    metadata = TPUConnectorMetadata(
        reqs_to_send={
            "r0": SendMeta(
                uuid=11,
                local_block_ids=list(range(10, 20)),
                expiration_time=4e9,
                num_tokens=10 * 128,
            )
        }
    )
    worker.process_send_load(metadata)
    (reg,) = facade.request_blocks
    spans = {r.tag: r for r in reg["pool_spans"]}
    assert set(spans) == set(worker._stage3_row_geometry)
    kv = spans["mm3.kv.l4"]
    assert [s.dst_unit_ordinal for s in kv.spans[:9]] == [0, 1, 2, 3, 4, 5, 6, 7, 0]
    draft = spans["mm3.draft.l6"]
    assert len(draft.spans) == 16 * 4  # 2 logical blocks x 8 blocks x 4 heads


def test_pipeline_producer_fails_closed_on_tp_parallelism(monkeypatch):
    """The stage count is the transfer parallelism, not TP."""
    _startup_env(monkeypatch, stage=0)
    monkeypatch.setenv("TPU_RAIDEN_TRANSFER_PARALLELISM", "1")
    caches = _stage_caches(0, 2, num_draft_layers=0)
    with pytest.raises(ValueError, match="complete PP stage count"):
        _startup_worker(monkeypatch, producer=True, caches=caches, tp_size=1)


def test_decode_destination_startup_pairs_with_pipeline_stages(monkeypatch):
    """The TP 8 / DCP 8 consumer (PP 1) registers per-layer tags, and its
    layout fingerprint equals every producer stage's."""
    _startup_env(monkeypatch)
    full = minimax_m3_named_kv_caches(
        num_layers=6, num_draft_layers=1, dcp_kv_heads=4, shared_scales=1
    )
    dst, dst_facade = _startup_worker(
        monkeypatch, producer=False, caches=full, tp_size=8, tp_rank=3, pp=1
    )
    (dst_unit,) = dst_facade.work_units
    assert dst_unit["transfer_rank"] == 3
    assert "mm3.kv.l0" in dst._stage3_row_geometry
    assert "mm3.draft.l6" in dst._stage3_row_geometry

    monkeypatch.setattr(tc, "_minimax_m3_draft_head_major", lambda _: True)
    monkeypatch.setattr(tc, "_minimax_m3_draft_head_ranks", lambda _c, dcp: 2)
    first = _stage_caches(0, 2, num_draft_layers=0)
    _startup_env(monkeypatch, stage=0)
    _, p0 = _startup_worker(monkeypatch, producer=True, caches=first, tp_size=1)
    _startup_env(monkeypatch, stage=7)
    _, p7 = _startup_worker(
        monkeypatch, producer=True, caches=_last_stage_caches(), tp_size=1
    )
    fingerprints = {
        dst_unit["layout_fingerprint"],
        p0.work_units[0]["layout_fingerprint"],
        p7.work_units[0]["layout_fingerprint"],
    }
    assert len(fingerprints) == 1


# ---------------------------------------------------------------------------
# Packed staging on both peers: each stage packs its own layers, the
# destination's row holds every layer (`_minimax_m3_pipeline_packed_row`).
# ---------------------------------------------------------------------------


class _FakeStaging:
    def __init__(
        self, pools, *, num_blocks, rows, tensor=None, min_row_bytes=0, **kwargs
    ):
        import dataclasses

        import torch

        from vllm_torchtpu.offload.raiden_staging import layout_from_tensors

        self.layout = layout_from_tensors(pools, num_blocks, rows)
        if min_row_bytes > self.layout.row_bytes:
            self.layout = dataclasses.replace(self.layout, min_row_bytes=min_row_bytes)
        self.row_bytes = self.layout.row_bytes
        self.tensor = (
            tensor
            if tensor is not None
            else torch.zeros(self.layout.staging_shape, dtype=torch.int8)
        )

    def precompile(self, **kwargs):
        pass


def _packed_env(monkeypatch, stage, stage_pools):
    from vllm_torchtpu.distributed.kv_transfer.raiden import packed_staging
    from vllm_torchtpu.offload import raiden_staging

    _startup_env(monkeypatch, stage=stage)
    monkeypatch.setattr(
        "vllm.distributed.parallel_state.get_pp_group",
        lambda: types.SimpleNamespace(
            rank_in_group=stage, world_size=len(stage_pools), cpu_group=None
        ),
    )

    def _gather(out, obj, group=None):
        assert obj == stage_pools[stage]
        out[:] = stage_pools

    monkeypatch.setattr("torch.distributed.all_gather_object", _gather)
    monkeypatch.setattr(raiden_staging, "StagingBuffer", _FakeStaging)
    monkeypatch.setattr(raiden_staging, "kv_cache_config_leaves", lambda _c: {})
    monkeypatch.setattr(
        tc, "packed_staging_hbm_reserve_from_leaves", lambda _r, _l: 1 << 62
    )
    monkeypatch.setattr(tc, "synchronize_tensors", lambda *a, **k: None)
    monkeypatch.setattr(packed_staging, "synchronize_tensors", lambda *a, **k: None)
    monkeypatch.setattr(tc, "_minimax_m3_draft_head_major", lambda _: True)
    monkeypatch.setattr(tc, "_minimax_m3_draft_head_ranks", lambda _c, dcp: 2)


def _packed_worker(
    monkeypatch,
    *,
    producer,
    caches,
    tp_size,
    tp_rank=0,
    pp=8,
    rows=512,
    preallocated=None,
):
    cfg = minimax_m3_vllm_config(
        is_producer=producer, dcp_size=8, tp_size=tp_size, packed_staging_rows=rows
    )
    cfg.parallel_config.pipeline_parallel_size = pp
    if producer:
        cfg.parallel_config.decode_context_parallel_size = 1
    monkeypatch.setattr(
        f"{tc.__name__}.get_tensor_model_parallel_rank", lambda: tp_rank
    )
    monkeypatch.setattr(
        f"{tc.__name__}.get_tensor_model_parallel_world_size", lambda: tp_size
    )
    worker = tc.TPURaidenConnectorWorker(cfg)
    worker.named_kv_caches = dict(caches)
    engine, facade = _Engine(), _Facade()
    worker._construct_raiden_transfer_engine = lambda *a, **k: engine
    worker._new_raiden_controller_facade = lambda _addr: facade
    worker._new_raiden_id = lambda fields: types.SimpleNamespace(**fields)
    worker.register_runner(
        types.SimpleNamespace(
            kv_cache_raw_tensors=(),
            kv_cache_config=types.SimpleNamespace(kv_cache_groups=None),
            pd_staging_preallocated=preallocated,
        )
    )
    return worker, facade


def _pp8_stage_caches():
    """8 stages over 8 layers, one layer each; the draft on the last."""
    stages = [_stage_caches(i, 1, num_draft_layers=0) for i in range(7)]
    full = minimax_m3_named_kv_caches(
        num_layers=8, num_draft_layers=1, dcp_kv_heads=4, shared_scales=1
    )
    stages.append(
        {
            n: t
            for n, t in full.items()
            if n.startswith(("model.layers.7.", "model.layers.8."))
            or n in ("model.layers.7.self_attn.attn", "model.layers.8.self_attn.attn")
        }
    )
    return full, stages


def _stage_pools(caches):
    from vllm_torchtpu.distributed.kv_transfer.raiden.tags import class_tag
    from vllm_torchtpu.offload.raiden_staging import layout_from_tensors

    manifest = rpm.build_minimax_m3_pool_manifest(
        named_kv_caches=caches,
        raw_tensors=(),
        block_size_tokens=128,
        per_layer_tags=True,
    )
    raw = [manifest.storages[p.storage_index] for p in manifest.pools]
    layout = layout_from_tensors(raw, raw[0].shape[0], 1)
    return [
        (class_tag(p.tag), p.layer_name, page)
        for p, page in zip(manifest.pools, layout.page_bytes, strict=True)
    ]


def test_packed_pipeline_startup_fingerprints_match_and_ship_rows(monkeypatch):
    full, stages = _pp8_stage_caches()
    stage_pools = [_stage_pools(c) for c in stages]

    _packed_env(monkeypatch, 0, stage_pools)
    dst, dst_facade = _packed_worker(
        monkeypatch, producer=False, caches=full, tp_size=8, tp_rank=3, pp=1
    )
    assert dst._stage3_packed is not None
    assert dst._stage3_packed_lowering is None
    # One pool of the destination's staging buffer per layer (8 + draft),
    # each live only over that layer's pages.
    # Every producer staging slot's tags alias that buffer
    # (pp_packed_staging_slots); slot 0 keeps the plain layer tags.
    layer_tags = [f"mm3.packed.p{i}" for i in range(9)]
    slot_tags = [f"mm3.packed.s{s}.p{i}" for s in range(1, 4) for i in range(9)]
    assert list(dst._stage3_row_geometry) == layer_tags + slot_tags
    assert dst._stage3_slot_transfer_tags(types.SimpleNamespace()) == layer_tags
    assert (
        dst._stage3_slot_transfer_tags(types.SimpleNamespace(packed_slot=2))
        == slot_tags[9:18]
    )
    dst_pools = dst._raiden_manifest.pools
    assert [p.tag for p in dst_pools] == layer_tags + slot_tags
    assert {p.storage_index for p in dst_pools} == {0}
    assert len({p.block_stride_bytes for p in dst_pools}) == 1
    for pool in dst_pools:
        assert dst._stage3_row_geometry[pool.tag] == (
            pool.live_bytes_per_block,
            pool.live_bytes_per_block,
        )
    fingerprints = {dst_facade.work_units[0]["layout_fingerprint"]}
    workers = {}
    for stage in (0, 3, 7):
        _packed_env(monkeypatch, stage, stage_pools)
        workers[stage], facade = _packed_worker(
            monkeypatch, producer=True, caches=stages[stage], tp_size=1
        )
        (unit,) = facade.work_units
        assert unit["transfer_rank"] == stage
        fingerprints.add(unit["layout_fingerprint"])
        workers[stage]._facade = facade
        # A stage registers one pool per own layer, under the same tags the
        # destination registers for those layers.
        own = [p.tag for p in workers[stage]._raiden_manifest.pools]
        assert own == (
            ["mm3.packed.p7", "mm3.packed.p8"] if stage == 7 else [f"mm3.packed.p{stage}"]
        )
    assert len(fingerprints) == 1

    last = workers[7]
    lowering = last._stage3_packed_lowering
    assert [layer.tag for layer in lowering["layers"]] == [
        "mm3.packed.p7",
        "mm3.packed.p8",
    ]
    main, draft = lowering["layers"]
    assert len(main.segments) == 3 and not main.draft_pages
    assert len(draft.draft_pages) == 1 and not draft.segments
    for layer in lowering["layers"]:
        assert layer.dst_live_bytes == dst._stage3_row_geometry[layer.tag][0]

    # A finished request packs the stage's pages and registers one packed
    # registration.
    from vllm_torchtpu.distributed.kv_transfer.connector_metadata import (
        SendMeta,
        TPUConnectorMetadata,
    )

    packed_calls = []
    monkeypatch.setattr(
        "vllm_torchtpu.distributed.kv_transfer.raiden.packed_staging."
        "pack_blocks_chunked",
        lambda staging, blocks, rows, chunk_max: packed_calls.append(list(blocks)),
    )
    last.runner = types.SimpleNamespace()
    last._flattened_kv_cache_tensors = lambda: []
    metadata = TPUConnectorMetadata(
        reqs_to_send={
            "r0": SendMeta(
                uuid=11,
                local_block_ids=list(range(10, 20)),
                expiration_time=4e9,
                num_tokens=10 * 128,
            )
        }
    )
    last.process_send_load(metadata)
    assert packed_calls == [list(range(10, 20))]
    (reg,) = last._facade.request_blocks
    main_spans, draft_spans = reg["pool_spans"]
    assert [main_spans.tag, draft_spans.tag] == ["mm3.packed.p7", "mm3.packed.p8"]
    assert {main_spans.dst_space_version, draft_spans.dst_space_version} == {1}
    # 2 logical blocks x 8 pages: 3 runs each, and 4 draft heads each.
    assert len(main_spans.spans) == 16 * 3
    assert len(draft_spans.spans) == 16 * 4
    for spans, layer in ((main_spans, main), (draft_spans, draft)):
        assert {s.dst_unit_ordinal for s in spans.spans} == set(range(8))
        assert max(s.dst_offset_bytes + s.size_bytes for s in spans.spans) == (
            2 * layer.dst_live_bytes
        )


@pytest.mark.parametrize("stage_major", [False, True])
def test_whole_row_tag_pipeline_ships_runs_into_the_destination_row(
    monkeypatch, stage_major
):
    """Packed staging without per-layer tags: the stages and the destination
    (PIPELINE_SOURCE_WHOLE_ROW_KEY) each register one whole-row pool tag;
    every stage ships its contiguous runs and head-major draft pages to the
    destination row offsets, and over all stages every destination row is
    written exactly once. ``stage_major`` (PIPELINE_SOURCE_LAYER_PARTITION_KEY
    on both peers): the destination row is stage-major, so every stage ships
    one run per page."""
    full, stages = _pp8_stage_caches()
    stage_pools = [_stage_pools(c) for c in stages]

    from vllm_torchtpu.offload.raiden_staging import padded_row_bytes

    stage_rows = [padded_row_bytes(sum(page for *_, page in p)) for p in stage_pools]
    assert len(set(stage_rows)) > 1  # the draft stage's row is larger

    def _whole_row(env_stage):
        _packed_env(monkeypatch, env_stage, stage_pools)
        monkeypatch.delenv("TPU_RAIDEN_POOL_TAGS_PER_LAYER")

        def _gather(out, obj, group=None):
            if isinstance(obj, int):  # the stage row sizes
                assert obj == stage_rows[env_stage]
                out[:] = stage_rows
            else:
                assert obj == stage_pools[env_stage]
                out[:] = stage_pools

        monkeypatch.setattr("torch.distributed.all_gather_object", _gather)
        monkeypatch.setattr(tc, "_PIPELINE_PACKED_ROW_BYTES", {})

    _whole_row(0)
    real_config = tc.raiden_connector_extra_config

    def _dst_extra(cfg):
        extra = dict(real_config(cfg) or {})
        if not cfg.kv_transfer_config.is_kv_producer:
            extra[tc.PIPELINE_SOURCE_WHOLE_ROW_KEY] = True
        if stage_major:
            extra[tc.PIPELINE_SOURCE_LAYER_PARTITION_KEY] = "1,1,1,1,1,1,1,1"
        return extra

    monkeypatch.setattr(tc, "raiden_connector_extra_config", _dst_extra)
    dst, dst_facade = _packed_worker(
        monkeypatch, producer=False, caches=full, tp_size=8, tp_rank=3, pp=1
    )
    assert dst._stage3_packed_lowering is None
    # One whole-row pool, and an alias of it for every producer slot.
    tags = ["mm3.packed"] + [f"mm3.packed.s{s}" for s in range(1, 4)]
    assert [p.tag for p in dst._raiden_manifest.pools] == tags
    assert {p.storage_index for p in dst._raiden_manifest.pools} == {0}
    assert dst._stage3_slot_transfer_tags(types.SimpleNamespace()) == ["mm3.packed"]
    assert dst._stage3_slot_transfer_tags(
        types.SimpleNamespace(packed_slot=2)
    ) == ["mm3.packed.s2"]
    entries, payload_bytes, row_bytes = dst._stage3_packed_row
    assert dst._stage3_row_geometry["mm3.packed"] == (row_bytes, row_bytes)

    fingerprints = {dst_facade.work_units[0]["layout_fingerprint"]}
    lowerings = {}
    geometries = set()
    for stage in range(8):
        _whole_row(stage)
        worker, facade = _packed_worker(
            monkeypatch, producer=True, caches=stages[stage], tp_size=1
        )
        (unit,) = facade.work_units
        fingerprints.add(unit["layout_fingerprint"])
        assert [p.tag for p in worker._raiden_manifest.pools] == ["mm3.packed"]
        # Raiden needs one pool geometry per tag across the stages: every
        # stage registers the largest stage row.
        (pool,) = worker._raiden_manifest.pools
        geometries.add((pool.block_stride_bytes, pool.live_bytes_per_block))
        assert worker._stage3_packed.staging.layout.row_bytes == max(stage_rows)
        lowering = worker._stage3_packed_lowering
        (layer,) = lowering["layers"]
        assert layer.tag == "mm3.packed"
        assert layer.dst_live_bytes == row_bytes
        lowerings[stage] = lowering
    assert len(fingerprints) == 1
    assert geometries == {(max(stage_rows), max(stage_rows))}

    from vllm_torchtpu.distributed.kv_transfer.raiden.byte_spans import (
        lower_packed_pipeline_spans,
    )

    pages = 13  # 2 logical blocks over 8 destination ranks, the last partial
    written: dict[int, list[tuple[int, int]]] = {u: [] for u in range(8)}
    spans_per_stage = {}
    for stage, lowering in lowerings.items():
        (layer,) = lowering["layers"]
        reg = lower_packed_pipeline_spans(
            tag=layer.tag,
            num_tokens=pages * 128,
            page_tokens=128,
            block_ids=list(range(pages)),
            dst_dcp_size=lowering["dst_dcp_size"],
            dst_row_bytes=layer.dst_live_bytes,
            segments=layer.segments,
            draft_pages=layer.draft_pages,
            draft_heads=lowering["draft_heads"],
            draft_head_ranks=lowering["draft_head_ranks"],
        )
        spans_per_stage[stage] = len(reg.spans)
        for span in reg.spans:
            written[span.dst_unit_ordinal].append(
                (span.dst_offset_bytes, span.size_bytes)
            )
    # One span per contiguous run (3 classes, or 1 stage-major) per page,
    # plus 4 draft heads per page on the last stage, not one per layer array.
    runs = 1 if stage_major else 3
    for stage, lowering in lowerings.items():
        (layer,) = lowering["layers"]
        draft = len(layer.draft_pages) * lowering["draft_heads"]
        assert spans_per_stage[stage] == 16 * (len(layer.segments) + draft)
        if stage < 7:
            assert len(layer.segments) == runs
    if stage_major:
        # Stage 7's run, then the row's tile padding after its draft pages.
        assert len(lowerings[7]["layers"][0].segments) <= 2
        stage_of = [
            rpm.minimax_m3_layer_stage(rpm.layer_index_from_name(e.layer_name), [1] * 8)
            for e in entries
        ]
        assert stage_of == sorted(stage_of)
    else:
        assert spans_per_stage[7] == 16 * 3 + 16 * 4
    for unit, spans in written.items():
        end = 0
        for off, size in sorted(spans):
            assert off == end, (unit, off, end)
            end = off + size
        assert end == 2 * row_bytes, unit


def test_pipeline_layer_partition_parses_and_checks_stages(monkeypatch):
    """The stage-major row's partition: parsed from the extra config only
    with whole-row tags, and checked against every stage's own pools."""
    cfg = minimax_m3_vllm_config(is_producer=False, dcp_size=8, packed_staging_rows=64)
    extra = {tc.PIPELINE_SOURCE_LAYER_PARTITION_KEY: "8, 8,4"}
    monkeypatch.setattr(tc, "raiden_connector_extra_config", lambda _: extra)
    monkeypatch.setattr(tc, "_pipeline_whole_row_tags", lambda _: False)
    assert tc._pipeline_layer_partition(cfg) is None
    monkeypatch.setattr(tc, "_pipeline_whole_row_tags", lambda _: True)
    assert tc._pipeline_layer_partition(cfg) == (8, 8, 4)
    extra[tc.PIPELINE_SOURCE_LAYER_PARTITION_KEY] = [2, 1]
    assert tc._pipeline_layer_partition(cfg) == (2, 1)
    extra[tc.PIPELINE_SOURCE_LAYER_PARTITION_KEY] = "2,0"
    with pytest.raises(ValueError, match="positive"):
        tc._pipeline_layer_partition(cfg)
    del extra[tc.PIPELINE_SOURCE_LAYER_PARTITION_KEY]
    assert tc._pipeline_layer_partition(cfg) is None

    def _pool(layer):
        return ("mm3.kv", f"model.layers.{layer}.self_attn.attn", 64)

    # Stage 1 holds layers 2 and the draft (layer 3).
    gathered = [[_pool(0), _pool(1)], [_pool(2), _pool(3)]]
    tc._check_pipeline_layer_partition(gathered, (2, 1))
    with pytest.raises(ValueError, match="stage 0"):
        tc._check_pipeline_layer_partition(gathered, (1, 2))
    with pytest.raises(ValueError, match="lists 3 stages"):
        tc._check_pipeline_layer_partition(gathered, (1, 1, 1))
    assert [rpm.minimax_m3_layer_stage(i, (2, 1)) for i in (None, 0, 1, 2, 9)] == [
        1, 0, 0, 1, 1
    ]
    assert rpm.minimax_m3_layer_stage(5, None) == 0


def test_pipeline_packed_row_bytes_gathers_once(monkeypatch):
    """The largest stage row under a whole-row tag, gathered once per engine;
    any other engine keeps its own row without a collective."""
    calls = []

    def _gather(out, obj, group=None):
        calls.append(obj)
        out[:] = [obj, 4096, 3 * 4096]

    monkeypatch.setattr("torch.distributed.all_gather_object", _gather)
    monkeypatch.setattr(
        "vllm.distributed.parallel_state.get_pp_group",
        lambda: types.SimpleNamespace(world_size=3, cpu_group=None),
    )
    monkeypatch.setattr(tc, "_PIPELINE_PACKED_ROW_BYTES", {})
    cfg = minimax_m3_vllm_config(is_producer=True, dcp_size=8, packed_staging_rows=64)
    cfg.parallel_config.pipeline_parallel_size = 3
    monkeypatch.setenv("TPU_RAIDEN_POOL_TAGS_PER_LAYER", "1")
    assert tc.pipeline_packed_row_bytes(cfg, 8192) == 8192  # per-layer tags
    monkeypatch.delenv("TPU_RAIDEN_POOL_TAGS_PER_LAYER")
    assert tc.pipeline_packed_row_bytes(cfg, 8192) == 3 * 4096
    assert tc.pipeline_packed_row_bytes(cfg, 8192) == 3 * 4096
    assert calls == [8192]
    dst = minimax_m3_vllm_config(is_producer=False, dcp_size=8, packed_staging_rows=64)
    assert tc.pipeline_packed_row_bytes(dst, 8192) == 8192
    assert calls == [8192]


def _draft_tag_env(monkeypatch, *, stage_pools, stage_rows, knob):
    """Whole-row tags with a stage-major row on both peers; ``knob`` sets
    pp_packed_draft_tag on both. Returns a per-stage env setter."""
    real_config = tc.raiden_connector_extra_config

    def _setup(env_stage):
        _packed_env(monkeypatch, env_stage, stage_pools)
        monkeypatch.delenv("TPU_RAIDEN_POOL_TAGS_PER_LAYER")

        def _gather(out, obj, group=None):
            if isinstance(obj, int):  # the stage row sizes
                assert obj == stage_rows[env_stage]
                out[:] = stage_rows
            else:
                assert obj == stage_pools[env_stage]
                out[:] = stage_pools

        monkeypatch.setattr("torch.distributed.all_gather_object", _gather)
        monkeypatch.setattr(tc, "_PIPELINE_PACKED_ROW_BYTES", {})

        def _extra(cfg):
            extra = dict(real_config(cfg) or {})
            if not cfg.kv_transfer_config.is_kv_producer:
                extra[tc.PIPELINE_SOURCE_WHOLE_ROW_KEY] = True
            extra[tc.PIPELINE_SOURCE_LAYER_PARTITION_KEY] = "1,1,1,1,1,1,1,1"
            if knob:
                extra["pp_packed_draft_tag"] = True
            return extra

        monkeypatch.setattr(tc, "raiden_connector_extra_config", _extra)

    return _setup


def _draft_tag_startup(monkeypatch, knob):
    """Destination and every stage of a PP8 whole-row startup."""
    from vllm_torchtpu.offload.raiden_staging import padded_row_bytes

    full, stages = _pp8_stage_caches()
    stage_pools = [_stage_pools(c) for c in stages]
    stage_rows = [padded_row_bytes(sum(page for *_, page in p)) for p in stage_pools]
    setup = _draft_tag_env(
        monkeypatch, stage_pools=stage_pools, stage_rows=stage_rows, knob=knob
    )
    setup(0)
    dst, dst_facade = _packed_worker(
        monkeypatch, producer=False, caches=full, tp_size=8, tp_rank=3, pp=1
    )
    workers = []
    for stage in range(8):
        setup(stage)
        worker, facade = _packed_worker(
            monkeypatch, producer=True, caches=stages[stage], tp_size=1
        )
        worker._facade = facade
        workers.append(worker)
    return dst, dst_facade, workers, stage_rows


def _dst_row_image(workers, row_bytes, split, pages, seed):
    """Every destination rank's received packed rows (as full rows) when
    each stage's staging row of page ``p`` holds pseudo-random bytes of its
    own payload: the bytes the destination then unpacks."""
    import random

    from vllm_torchtpu.distributed.kv_transfer.raiden.byte_spans import (
        lower_packed_pipeline_spans,
    )

    image = {u: bytearray(2 * row_bytes) for u in range(8)}
    for stage, worker in enumerate(workers):
        lowering = worker._stage3_packed_lowering
        (layer,) = lowering["layers"]
        # The same bytes whatever row width the stage registers: spans read
        # only its own payload.
        src_row = worker._stage3_packed.staging.layout.row_bytes
        rng = random.Random(seed * 100 + stage)
        src = [rng.randbytes(row_bytes)[:src_row] for _ in range(pages)]
        reg = lower_packed_pipeline_spans(
            tag=layer.tag,
            num_tokens=pages * 128,
            page_tokens=128,
            block_ids=list(range(pages)),
            dst_dcp_size=lowering["dst_dcp_size"],
            dst_row_bytes=layer.dst_live_bytes,
            segments=layer.segments,
            draft_pages=layer.draft_pages,
            draft_heads=lowering["draft_heads"],
            draft_head_ranks=lowering["draft_head_ranks"],
        )
        base = split if layer.tag == "mm3.packed.draft" else 0
        for span in reg.spans:
            row, off = divmod(span.dst_offset_bytes, layer.dst_live_bytes)
            assert off + span.size_bytes <= layer.dst_live_bytes
            at = row * row_bytes + base + off
            data = src[span.src_block_ordinal][
                span.src_offset_bytes : span.src_offset_bytes + span.size_bytes
            ]
            image[span.dst_unit_ordinal][at : at + span.size_bytes] = data
    return image


def test_packed_draft_tag_splits_the_whole_row(monkeypatch):
    """pp_packed_draft_tag on both peers: the last stage (with the draft)
    registers its own row under mm3.packed.draft, the other stages the
    largest of their rows under mm3.packed; the destination registers both
    tags over its one row, each live over its stages' bytes. Every
    destination row is still written exactly once, with the same bytes as
    without the knob."""
    off_dst, off_dst_facade, off_workers, stage_rows = _draft_tag_startup(
        monkeypatch, knob=False
    )
    dst, dst_facade, workers, _ = _draft_tag_startup(monkeypatch, knob=True)
    assert stage_rows[-1] > max(stage_rows[:-1])  # the draft stage

    # Knob off: one whole-row tag, every stage at the largest row.
    assert off_dst._stage3_packed_draft_split is None
    for worker in off_workers:
        assert [p.tag for p in worker._raiden_manifest.pools] == ["mm3.packed"]
        assert worker._stage3_packed.staging.layout.row_bytes == max(stage_rows)

    entries, payload_bytes, row_bytes = dst._stage3_packed_row
    assert dst._stage3_packed_row == off_dst._stage3_packed_row
    split = dst._stage3_packed_draft_split
    last_names = {name for _, name, _ in _stage_pools(_pp8_stage_caches()[1][7])}
    assert split == min(e.offset_bytes for e in entries if e.layer_name in last_names)
    tags = ["mm3.packed", "mm3.packed.draft"] + [
        f"mm3.packed.s{s}{suffix}" for s in range(1, 4) for suffix in ("", ".draft")
    ]
    assert [p.tag for p in dst._raiden_manifest.pools] == tags
    assert {p.storage_index for p in dst._raiden_manifest.pools} == {0}
    assert dst._stage3_slot_transfer_tags(types.SimpleNamespace()) == tags[:2]
    assert dst._stage3_slot_transfer_tags(
        types.SimpleNamespace(packed_slot=2)
    ) == ["mm3.packed.s2", "mm3.packed.s2.draft"]
    assert dst._stage3_row_geometry["mm3.packed"] == (split, split)
    live = row_bytes - split
    assert dst._stage3_row_geometry["mm3.packed.draft"] == (live, live)

    fingerprints = {dst_facade.work_units[0]["layout_fingerprint"]}
    for stage, worker in enumerate(workers):
        fingerprints.add(worker._facade.work_units[0]["layout_fingerprint"])
        last = stage == 7
        tag = "mm3.packed.draft" if last else "mm3.packed"
        (pool,) = worker._raiden_manifest.pools
        assert pool.tag == tag
        own = stage_rows[7] if last else max(stage_rows[:7])
        assert (pool.block_stride_bytes, pool.live_bytes_per_block) == (own, own)
        assert worker._stage3_packed.staging.layout.row_bytes == own
        assert worker._stage3_packed.tag == tag
        (layer,) = worker._stage3_packed_lowering["layers"]
        assert layer.tag == tag
        assert layer.dst_live_bytes == dst._stage3_row_geometry[tag][0]
        assert bool(layer.draft_pages) == last
    assert len(fingerprints) == 1
    # A peer without the knob (or with another split) does not match.
    assert off_dst_facade.work_units[0]["layout_fingerprint"] not in fingerprints

    pages = 13  # 2 logical blocks over 8 destination ranks, the last partial
    on = _dst_row_image(workers, row_bytes, split, pages, seed=7)
    off = _dst_row_image(off_workers, row_bytes, 0, pages, seed=7)
    assert on == off
    # Every byte of every destination row is written, under its own tag.
    from vllm_torchtpu.distributed.kv_transfer.raiden.byte_spans import (
        lower_packed_pipeline_spans,
    )

    written: dict[tuple[str, int], list[tuple[int, int]]] = {}
    for worker in workers:
        lowering = worker._stage3_packed_lowering
        (layer,) = lowering["layers"]
        reg = lower_packed_pipeline_spans(
            tag=layer.tag,
            num_tokens=pages * 128,
            page_tokens=128,
            block_ids=list(range(pages)),
            dst_dcp_size=lowering["dst_dcp_size"],
            dst_row_bytes=layer.dst_live_bytes,
            segments=layer.segments,
            draft_pages=layer.draft_pages,
            draft_heads=lowering["draft_heads"],
            draft_head_ranks=lowering["draft_head_ranks"],
        )
        for span in reg.spans:
            written.setdefault((layer.tag, span.dst_unit_ordinal), []).append(
                (span.dst_offset_bytes, span.size_bytes)
            )
    for (tag, unit), spans in written.items():
        end = 0
        for off_, size in sorted(spans):
            assert off_ == end, (tag, unit, off_, end)
            end = off_ + size
        assert end == 2 * dst._stage3_row_geometry[tag][0], (tag, unit)
    assert len(written) == 16


def test_packed_draft_tag_row_bytes_and_parsing(monkeypatch):
    """pp_packed_draft_tag: parsed as a bool, only under whole-row tags, and
    needs the stage-major partition; the last stage keeps its own row and
    the others register the largest of theirs."""
    from vllm_torchtpu.distributed.kv_transfer.raiden.byte_spans import (
        PackedRowSegment,
    )
    from vllm_torchtpu.distributed.kv_transfer.raiden.packed_staging import (
        PipelinePackedRowPlan,
        parse_pp_packed_draft_tag,
        pipeline_draft_tag_layer_plan,
        pipeline_draft_tag_split,
    )

    assert parse_pp_packed_draft_tag({}) is False
    assert parse_pp_packed_draft_tag({"pp_packed_draft_tag": "true"}) is True
    assert parse_pp_packed_draft_tag({"pp_packed_draft_tag": 0}) is False
    with pytest.raises(ValueError, match="boolean"):
        parse_pp_packed_draft_tag({"pp_packed_draft_tag": "yes"})

    extra = {"pp_packed_draft_tag": True}
    monkeypatch.setattr(tc, "raiden_connector_extra_config", lambda _: extra)
    cfg = minimax_m3_vllm_config(is_producer=True, dcp_size=8, packed_staging_rows=64)
    cfg.parallel_config.pipeline_parallel_size = 3
    monkeypatch.setattr(tc, "_pipeline_whole_row_tags", lambda _: False)
    assert tc._pipeline_packed_draft_tag(cfg) is False
    monkeypatch.setattr(tc, "_pipeline_whole_row_tags", lambda _: True)
    with pytest.raises(ValueError, match="pipeline_source_layer_partition"):
        tc._pipeline_packed_draft_tag(cfg)
    extra[tc.PIPELINE_SOURCE_LAYER_PARTITION_KEY] = "2,2,1"
    assert tc._pipeline_packed_draft_tag(cfg) is True

    for stage, want in ((0, 2 * 4096), (1, 2 * 4096), (2, 5 * 4096)):
        monkeypatch.setattr(
            "vllm.distributed.parallel_state.get_pp_group",
            lambda stage=stage: types.SimpleNamespace(
                rank_in_group=stage, world_size=3, cpu_group=None
            ),
        )
        rows = [4096, 2 * 4096, 5 * 4096]
        monkeypatch.setattr(
            "torch.distributed.all_gather_object",
            lambda out, obj, group=None, rows=rows: out.__setitem__(
                slice(None), rows
            ),
        )
        monkeypatch.setattr(tc, "_PIPELINE_PACKED_ROW_BYTES", {})
        assert tc.pipeline_packed_row_bytes(cfg, rows[stage]) == want
    extra["pp_packed_draft_tag"] = False
    monkeypatch.setattr(tc, "_PIPELINE_PACKED_ROW_BYTES", {})
    assert tc.pipeline_packed_row_bytes(cfg, 4096) == 5 * 4096

    entry = types.SimpleNamespace
    entries = [
        entry(layer_name="model.layers.0.self_attn.attn", offset_bytes=0),
        entry(layer_name="model.layers.1.self_attn.attn", offset_bytes=100),
        entry(layer_name="model.layers.2.self_attn.attn", offset_bytes=300),
    ]
    assert pipeline_draft_tag_split(entries, (1, 1, 1)) == 300
    with pytest.raises(rpm.ManifestError, match="two"):
        pipeline_draft_tag_split(entries, None)
    with pytest.raises(rpm.ManifestError, match="before the last"):
        pipeline_draft_tag_split(entries, (0, 0, 3))
    plan = PipelinePackedRowPlan(
        entries=(),
        payload_bytes=500,
        row_bytes=512,
        segments=(PackedRowSegment(0, 300, 100), PackedRowSegment(0, 500, 12)),
        draft_pages=(PackedRowSegment(100, 400, 100),),
        identity=False,
    )
    layer = pipeline_draft_tag_layer_plan(
        plan, split=300, last_stage=True, src_row_bytes=256
    )
    assert layer.tag == "mm3.packed.draft"
    assert layer.dst_live_bytes == 212
    assert layer.src_regions == ((0, 256),)
    assert [s.dst_offset_bytes for s in layer.segments] == [0, 200]
    assert [s.dst_offset_bytes for s in layer.draft_pages] == [100]
    with pytest.raises(rpm.ManifestError, match="outside"):
        pipeline_draft_tag_layer_plan(
            plan, split=300, last_stage=False, src_row_bytes=256
        )


def test_packed_staging_slots_pack_only_idle_slots(monkeypatch):
    """pp_packed_staging_slots=2: a stage registers each slot's layer pools
    over its own buffer, packs a send into the slot the scheduler named,
    and packs a slot again only once its sends are done; a send over one
    slot fails closed."""
    from vllm_torchtpu.distributed.kv_transfer.connector_metadata import (
        SendMeta,
        TPUConnectorMetadata,
    )

    full, stages = _pp8_stage_caches()
    stage_pools = [_stage_pools(c) for c in stages]
    _packed_env(monkeypatch, 7, stage_pools)
    monkeypatch.setattr(tc, "_stage3_packed_staging_slots", lambda _c: 2)
    # Each slot holds a max_model_len request (512 pages).
    last, facade = _packed_worker(
        monkeypatch, producer=True, caches=stages[7], tp_size=1, rows=1024
    )
    last._facade = facade
    pools = last._raiden_manifest.pools
    assert [(p.tag, p.storage_index) for p in pools] == [
        ("mm3.packed.p7", 0),
        ("mm3.packed.p8", 0),
        ("mm3.packed.s1.p7", 1),
        ("mm3.packed.s1.p8", 1),
    ]
    assert len(last._raiden_manifest.storages) == 2
    ctl0, ctl1 = last._stage3_packed_slot_ctls
    assert ctl0 is last._stage3_packed
    assert (ctl0.num_rows, ctl1.num_rows) == (512, 512)
    assert [p.num_blocks for p in pools] == [512] * 4
    assert ctl0.staging is not ctl1.staging

    packed_calls = []
    monkeypatch.setattr(
        "vllm_torchtpu.distributed.kv_transfer.raiden.packed_staging."
        "pack_blocks_chunked",
        lambda staging, blocks, rows, chunk_max: packed_calls.append(
            (staging, list(blocks))
        ),
    )
    last.runner = types.SimpleNamespace()
    last._flattened_kv_cache_tensors = lambda: []

    def _send(req_id, uuid, first, slot, pages=2):
        return SendMeta(
            uuid=uuid,
            local_block_ids=list(range(first, first + pages)),
            expiration_time=4e9,
            num_tokens=pages * 128,
            packed_slot=slot,
        )

    last.process_send_load(
        TPUConnectorMetadata(reqs_to_send={"r0": _send("r0", 11, 10, 0)})
    )
    # Slot 0 still sends r0: r1 waits; r2 packs into the idle slot 1.
    last.process_send_load(
        TPUConnectorMetadata(
            reqs_to_send={"r1": _send("r1", 12, 20, 0), "r2": _send("r2", 13, 30, 1)}
        )
    )
    assert packed_calls == [
        (ctl0.staging, [10, 11]),
        (ctl1.staging, [30, 31]),
    ]
    assert ctl0.pending_send_ids == {"r1"}
    regs = {reg["req_id"]: reg for reg in facade.request_blocks}
    assert [s.tag for s in regs["r0"]["pool_spans"]] == [
        "mm3.packed.p7",
        "mm3.packed.p8",
    ]
    assert [s.tag for s in regs["r2"]["pool_spans"]] == [
        "mm3.packed.s1.p7",
        "mm3.packed.s1.p8",
    ]
    # r0 done: slot 0 packs r1.
    ctl0.release_send_rows("r0")
    last._drain_stage3_packed_pending_sends()
    assert packed_calls[-1] == (ctl0.staging, [20, 21])
    assert not ctl0.pending_send_ids

    # Over one slot's rows: never queued, reported done (the pull fails).
    last.process_send_load(
        TPUConnectorMetadata(reqs_to_send={"r3": _send("r3", 14, 0, 1, pages=600)})
    )
    assert "r3" in last._done_sending and "r3" in last._stage3_terminal_sends
    assert not ctl1.pending_send_ids


def test_scheduler_assigns_least_loaded_packed_slot():
    sched = types.SimpleNamespace(
        _stage3_packed_slots=3,
        _stage3_packed_slot_rows=[8192, 2048, 2048],
        _stage3_send_slot={},
        _stage3_next_slot=0,
        _stage3_finished_sends={},
    )
    assign = tc.TPURaidenConnectorScheduler._assign_stage3_packed_slot

    def _send(rid, pages=100):
        slot = assign(sched, rid, pages)
        sched._stage3_finished_sends[rid] = ()
        return slot

    # Small sends fill the small slots before the max-length slot 0.
    assert [_send(r) for r in ("a", "b", "c", "d")] == [1, 2, 0, 1]
    # A send over the small slots' rows always takes slot 0.
    assert _send("big", pages=5000) == 0
    # b and c finish: the idle slots come first.
    del sched._stage3_finished_sends["b"], sched._stage3_finished_sends["c"]
    assert [_send(r) for r in ("e", "f")] == [2, 2]
    sched._stage3_packed_slots = 1
    assert assign(sched, "h", 100) == 0


def test_packed_destination_row_must_follow_manifest_order(monkeypatch):
    """A destination whose staging row is not the manifest-order row fails
    at startup rather than receiving misplaced pages."""
    from vllm_torchtpu.offload.raiden_staging import StagingLayout

    full, stages = _pp8_stage_caches()
    _packed_env(monkeypatch, 0, [_stage_pools(c) for c in stages])
    original = StagingLayout.offsets.func
    monkeypatch.setattr(
        StagingLayout,
        "offsets",
        property(lambda self: tuple(reversed(original(self)))),
    )
    with pytest.raises(RuntimeError, match="manifest order"):
        _packed_worker(
            monkeypatch, producer=False, caches=full, tp_size=8, tp_rank=3, pp=1
        )


# ---------------------------------------------------------------------------
# pp_register_ahead: the PP prefill profile registers each Stage-3 send on
# every stage in the prompt-completing step (with packed staging, packed
# and registered after that step's forward); other profiles and a TP
# producer keep finish-time registration.
# ---------------------------------------------------------------------------


# The model-plan profiles live in the experimental MiniMax M3 package; on a
# tree without it the profile cases skip (the knobs then stay unregistered).
_HAS_MODEL_PLAN = importlib.util.find_spec(
    "vllm_torchtpu.models.minimax_m3.experimental"
) is not None
_needs_model_plan = pytest.mark.skipif(
    not _HAS_MODEL_PLAN, reason="needs the MiniMax M3 model plan (experimental/)"
)


def _plan_config(*, profile=None, pp=8, packed_staging_rows=0):
    if _HAS_MODEL_PLAN:
        from vllm_torchtpu.models.minimax_m3.experimental import register

        register()
    cfg = minimax_m3_vllm_config(
        is_producer=True,
        dcp_size=8,
        tp_size=1 if pp > 1 else 8,
        packed_staging_rows=packed_staging_rows,
    )
    cfg.parallel_config.pipeline_parallel_size = pp
    cfg.model_config.architectures = [cfg.model_config.architecture]
    if profile is not None:
        cfg.additional_config = {"model_plan": {"profile": profile}}
    return cfg


@_needs_model_plan
@pytest.mark.parametrize(
    ("profile", "pp", "packed", "expected"),
    (
        ("agentx-disagg-prefill-pp", 8, 0, True),
        ("agentx-disagg-prefill-pp", 8, 1024, True),
        ("agentx-disagg-prefill-r1-c", 8, 0, False),
        (None, 8, 0, False),
        ("agentx-disagg-prefill-r1-c", 1, 0, False),
    ),
)
def test_minimax_pipeline_registers_ahead_by_profile(profile, pp, packed, expected):
    cfg = _plan_config(profile=profile, pp=pp, packed_staging_rows=packed)
    assert tc._minimax_pipeline_registers_ahead(cfg) is expected


@pytest.mark.parametrize("ahead", (True, False))
def test_minimax_scheduler_register_ahead_gate(monkeypatch, ahead):
    """The scheduler gate opens for MiniMax admission only through the
    pipeline knob; GLM / DSv4 and TP sources stay closed."""
    monkeypatch.setattr(tc, "_use_raiden_stage3_transport", lambda: True)
    monkeypatch.setattr(tc, "_use_raiden_minimax_admission", lambda: True)
    monkeypatch.setattr(tc, "_use_raiden_glm_admission", lambda: False)
    monkeypatch.setattr(tc, "_use_raiden_dsv4_admission", lambda: False)
    monkeypatch.setattr(tc, "_uses_tp_stage3_source", lambda _c: False)
    monkeypatch.setattr(tc, "_minimax_pipeline_registers_ahead", lambda _c: ahead)
    sched = types.SimpleNamespace(
        is_producer=True,
        vllm_config=_plan_config(pp=8),
        _minimax_registers_ahead=None,
    )
    sched._minimax_registers_ahead = types.MethodType(
        tc.TPURaidenConnectorScheduler._minimax_registers_ahead, sched
    )
    gate = tc.TPURaidenConnectorScheduler._stage3_register_ahead_enabled
    assert gate(sched) is ahead
    monkeypatch.setattr(tc, "_uses_tp_stage3_source", lambda _c: True)
    assert gate(sched) is False


@pytest.mark.parametrize("ahead", (True, False))
def test_pipeline_row_span_registration_ahead_waits_for_finish(monkeypatch, ahead):
    """A send published ahead of the finish registers its row spans with the
    TTL held (finish_pending) and skips the worker's KV-wide sync even with
    a drafter; a finish-time send keeps its TTL and the sync."""
    _startup_env(monkeypatch, stage=7)
    monkeypatch.setattr(tc, "_minimax_m3_draft_head_major", lambda _: True)
    monkeypatch.setattr(tc, "_minimax_m3_draft_head_ranks", lambda _c, dcp: 2)
    worker, facade = _startup_worker(
        monkeypatch, producer=True, caches=_last_stage_caches(), tp_size=1
    )
    from vllm_torchtpu.distributed.kv_transfer.connector_metadata import (
        SendMeta,
        TPUConnectorMetadata,
    )

    syncs = []
    monkeypatch.setattr(tc, "synchronize_tensors", lambda *a, **k: syncs.append(a))
    worker.vllm_config.speculative_config = types.SimpleNamespace(method="dspark")
    worker.runner = types.SimpleNamespace()
    worker._flattened_kv_cache_tensors = lambda: []
    metadata = TPUConnectorMetadata(
        reqs_to_send={
            "r0": SendMeta(
                uuid=11,
                local_block_ids=list(range(10, 20)),
                expiration_time=4e9,
                num_tokens=10 * 128,
                registered_ahead=ahead,
            )
        }
    )
    worker.process_send_load(metadata)
    assert len(facade.request_blocks) == 1
    registration = worker._stage3_registered_sends["r0"]
    assert registration.finish_pending is ahead
    assert registration.expiration_time == (float("inf") if ahead else 4e9)
    assert bool(syncs) is (not ahead)


@pytest.mark.parametrize("ahead", (True, False))
def test_packed_registration_ahead_packs_after_forward(monkeypatch, ahead):
    """A packed send published ahead of the finish is packed and registered
    in wait_for_save (after the step's forward wrote its last pages), with
    its TTL held until the finish; a finish-time send packs at once."""
    full, stages = _pp8_stage_caches()
    stage_pools = [_stage_pools(c) for c in stages]
    _packed_env(monkeypatch, 7, stage_pools)
    last, facade = _packed_worker(
        monkeypatch, producer=True, caches=stages[7], tp_size=1
    )
    from vllm_torchtpu.distributed.kv_transfer.connector_metadata import (
        SendMeta,
        TPUConnectorMetadata,
    )

    packed_calls = []
    monkeypatch.setattr(
        "vllm_torchtpu.distributed.kv_transfer.raiden.packed_staging."
        "pack_blocks_chunked",
        lambda staging, blocks, rows, chunk_max: packed_calls.append(list(blocks)),
    )
    last.runner = types.SimpleNamespace()
    last._flattened_kv_cache_tensors = lambda: []
    metadata = TPUConnectorMetadata(
        reqs_to_send={
            "r0": SendMeta(
                uuid=11,
                local_block_ids=list(range(10, 20)),
                expiration_time=4e9,
                num_tokens=10 * 128,
                registered_ahead=ahead,
            )
        }
    )
    last.process_send_load(metadata)
    if ahead:
        assert packed_calls == [] and facade.request_blocks == []
        connector = types.SimpleNamespace(connector_worker=last)
        tc.TPUConnector.wait_for_save(connector)
    assert packed_calls == [list(range(10, 20))]
    assert len(facade.request_blocks) == 1
    registration = last._stage3_registered_sends["r0"]
    assert registration.finish_pending is ahead
    assert registration.expiration_time == (float("inf") if ahead else 4e9)
    # A second wait_for_save has nothing left to pack.
    tc.TPUConnector.wait_for_save(types.SimpleNamespace(connector_worker=last))
    assert len(packed_calls) == 1


def test_packed_ahead_send_finished_while_queued_registers_finished(monkeypatch):
    """A send registered ahead whose finish arrives while it still waits for
    packed rows registers with the TTL running (no finish_pending leak)."""
    full, stages = _pp8_stage_caches()
    _packed_env(monkeypatch, 7, [_stage_pools(c) for c in stages])
    last, facade = _packed_worker(
        monkeypatch, producer=True, caches=stages[7], tp_size=1
    )
    from vllm_torchtpu.distributed.kv_transfer.connector_metadata import (
        SendMeta,
        TPUConnectorMetadata,
    )

    monkeypatch.setattr(
        "vllm_torchtpu.distributed.kv_transfer.raiden.packed_staging."
        "pack_blocks_chunked",
        lambda staging, blocks, rows, chunk_max: None,
    )
    last.runner = types.SimpleNamespace()
    last._flattened_kv_cache_tensors = lambda: []
    taken = last._stage3_packed.rows.take(last._stage3_packed.num_rows)
    last.process_send_load(
        TPUConnectorMetadata(
            reqs_to_send={
                "r0": SendMeta(
                    uuid=11,
                    local_block_ids=list(range(10, 20)),
                    expiration_time=4e9,
                    num_tokens=10 * 128,
                    registered_ahead=True,
                )
            }
        )
    )
    tc.TPUConnector.wait_for_save(types.SimpleNamespace(connector_worker=last))
    assert facade.request_blocks == []  # no free rows: still queued
    last._raiden_transfer_engine.poll_stats = lambda: ([], [], [])
    monkeypatch.setattr(last, "_poll_finished", lambda engine: None)
    last.get_finished({"r0"})
    assert "r0" in last._stage3_packed_finished_ahead
    last._stage3_packed.rows.give(taken)
    last._drain_stage3_packed_pending_sends()
    registration = last._stage3_registered_sends["r0"]
    assert registration.finish_pending is False
    assert registration.expiration_time < float("inf")
    assert "r0" not in last._stage3_packed_finished_ahead


@_needs_model_plan
@pytest.mark.parametrize(
    ("profile", "pp", "packed", "expected"),
    (
        ("agentx-disagg-prefill-pp", 8, 16384, 2),
        ("agentx-disagg-prefill-pp", 8, 0, 1),
        ("agentx-disagg-prefill-r1-c", 8, 16384, 1),
        ("agentx-disagg-prefill-r1-c", 1, 16384, 1),
    ),
)
def test_packed_staging_slots_by_profile(profile, pp, packed, expected):
    cfg = _plan_config(profile=profile, pp=pp, packed_staging_rows=packed)
    assert tc._stage3_packed_staging_slots(cfg) == expected



@_needs_model_plan
@pytest.mark.parametrize(
    ("profile", "pp", "packed", "expected"),
    (
        ("agentx-disagg-prefill-pp", 8, 16384, (0, False)),
        ("agentx-disagg-prefill-pp-cap1", 8, 16384, (1, False)),
        ("agentx-disagg-prefill-pp-cap2", 8, 16384, (2, False)),
        ("agentx-disagg-prefill-pp-pafter", 8, 16384, (0, True)),
        ("agentx-disagg-prefill-pp-cap1", 8, 0, (0, False)),
        ("agentx-disagg-prefill-pp-cap1", 1, 16384, (0, False)),
        ("agentx-disagg-prefill-r1-c", 8, 16384, (0, False)),
    ),
)
def test_stage3_send_policy_by_profile(profile, pp, packed, expected):
    cfg = _plan_config(profile=profile, pp=pp, packed_staging_rows=packed)
    assert tc._stage3_send_policy(cfg) == expected


def _two_slot_last_stage(monkeypatch, *, cap=0, after=False):
    full, stages = _pp8_stage_caches()
    stage_pools = [_stage_pools(c) for c in stages]
    _packed_env(monkeypatch, 7, stage_pools)
    monkeypatch.setattr(tc, "_stage3_packed_staging_slots", lambda _c: 2)
    monkeypatch.setattr(tc, "_stage3_send_policy", lambda _c: (cap, after))
    last, facade = _packed_worker(
        monkeypatch, producer=True, caches=stages[7], tp_size=1, rows=1024
    )
    last._facade = facade
    packed_calls = []
    monkeypatch.setattr(
        "vllm_torchtpu.distributed.kv_transfer.raiden.packed_staging."
        "pack_blocks_chunked",
        lambda staging, blocks, rows, chunk_max: packed_calls.append(
            (staging, list(blocks))
        ),
    )
    last.runner = types.SimpleNamespace()
    last._flattened_kv_cache_tensors = lambda: []
    return last, facade, packed_calls


def _slot_send(uuid, first, slot, pages=2):
    from vllm_torchtpu.distributed.kv_transfer.connector_metadata import SendMeta

    return SendMeta(
        uuid=uuid,
        local_block_ids=list(range(first, first + pages)),
        expiration_time=4e9,
        num_tokens=pages * 128,
        packed_slot=slot,
    )


def test_stage3_max_inflight_sends_caps_registrations(monkeypatch):
    """pp_stage3_max_inflight_sends=1: a stage registers one send at a time
    across its slots; the next packs once the first reaches its terminal."""
    from vllm_torchtpu.distributed.kv_transfer.connector_metadata import (
        TPUConnectorMetadata,
    )

    last, facade, packed_calls = _two_slot_last_stage(monkeypatch, cap=1)
    ctl0, ctl1 = last._stage3_packed_slot_ctls
    last.process_send_load(
        TPUConnectorMetadata(
            reqs_to_send={
                "r0": _slot_send(11, 10, 0),
                "r1": _slot_send(12, 20, 0),
                "r2": _slot_send(13, 30, 1),
            }
        )
    )
    assert packed_calls == [(ctl0.staging, [10, 11])]
    assert [reg["req_id"] for reg in facade.request_blocks] == ["r0"]
    assert ctl0.pending_send_ids == {"r1"} and ctl1.pending_send_ids == {"r2"}
    ctl0.release_send_rows("r0")
    last._drain_stage3_packed_pending_sends()
    # Slot 0 is idle again: it packs r1 (one send), slot 1 waits for it.
    assert packed_calls[-1] == (ctl0.staging, [20, 21])
    assert ctl1.pending_send_ids == {"r2"}
    ctl0.release_send_rows("r1")
    last._drain_stage3_packed_pending_sends()
    assert packed_calls[-1] == (ctl1.staging, [30, 31])
    assert [reg["req_id"] for reg in facade.request_blocks] == ["r0", "r1", "r2"]


def test_stage3_max_inflight_sends_limits_one_pack_batch(monkeypatch):
    """With a cap of 2 one drain packs at most 2 queued sends of a slot."""
    from vllm_torchtpu.distributed.kv_transfer.connector_metadata import (
        TPUConnectorMetadata,
    )

    last, facade, packed_calls = _two_slot_last_stage(monkeypatch, cap=2)
    ctl0, _ = last._stage3_packed_slot_ctls
    last.process_send_load(
        TPUConnectorMetadata(
            reqs_to_send={
                f"r{i}": _slot_send(11 + i, 10 + 10 * i, 0) for i in range(3)
            }
        )
    )
    assert packed_calls == [(ctl0.staging, [10, 11, 20, 21])]
    assert ctl0.pending_send_ids == {"r2"}


def test_stage3_pack_after_forward_defers_to_wait_for_save(monkeypatch):
    """pp_stage3_pack_after_forward: start_load_kv only queues the sends;
    wait_for_save (after the step's forward) packs and registers them."""
    from vllm_torchtpu.distributed.kv_transfer.connector_metadata import (
        TPUConnectorMetadata,
    )

    last, facade, packed_calls = _two_slot_last_stage(monkeypatch, after=True)
    ctl0, _ = last._stage3_packed_slot_ctls
    last.process_send_load(
        TPUConnectorMetadata(reqs_to_send={"r0": _slot_send(11, 10, 0)})
    )
    assert packed_calls == [] and facade.request_blocks == []
    tc.TPUConnector.wait_for_save(types.SimpleNamespace(connector_worker=last))
    assert packed_calls == [(ctl0.staging, [10, 11])]
    assert [reg["req_id"] for reg in facade.request_blocks] == ["r0"]


def test_packed_staging_slots_adopt_preallocated_buffers(monkeypatch):
    """Slots allocated before the KV caches are adopted when they match the
    staging layout, and replaced (allocated at admission) when not."""
    import torch

    full, stages = _pp8_stage_caches()
    stage_pools = [_stage_pools(c) for c in stages]
    _packed_env(monkeypatch, 7, stage_pools)
    monkeypatch.setattr(tc, "_stage3_packed_staging_slots", lambda _c: 2)
    probe, _ = _packed_worker(
        monkeypatch, producer=True, caches=stages[7], tp_size=1, rows=1024
    )
    shape = tuple(probe._stage3_packed.staging.tensor.shape[1:])
    early = [torch.zeros((512, *shape), dtype=torch.int8) for _ in range(2)]
    worker, _ = _packed_worker(
        monkeypatch,
        producer=True,
        caches=stages[7],
        tp_size=1,
        rows=1024,
        preallocated=early,
    )
    assert [c.staging.tensor for c in worker._stage3_packed_slot_ctls] == early
    wrong = [torch.zeros((512, 1, 128), dtype=torch.int8) for _ in range(2)]
    worker, _ = _packed_worker(
        monkeypatch,
        producer=True,
        caches=stages[7],
        tp_size=1,
        rows=1024,
        preallocated=wrong,
    )
    assert all(
        c.staging.tensor is not w
        for c, w in zip(worker._stage3_packed_slot_ctls, wrong, strict=True)
    )


def test_preallocate_pd_staging_slots_matches_slot_rows(monkeypatch):
    import torch

    from vllm_torchtpu.offload import raiden_staging

    monkeypatch.setattr(tc, "_stage3_packed_staging_slots", lambda _c: 1)
    assert tc.preallocate_pd_staging_slots(None, {}, "cpu") == []
    monkeypatch.setattr(tc, "_stage3_packed_staging_slots", lambda _c: 3)
    monkeypatch.setattr(tc, "_stage3_packed_slot_rows", lambda _c: [8, 2, 2])
    monkeypatch.setattr(raiden_staging, "flatten_runner_kv_cache_specs", dict)
    monkeypatch.setattr(
        raiden_staging,
        "staged_layer_page_bytes",
        lambda leaves, skip_draft_kv: {"a": 1000, "b": 300},
    )
    slots = tc.preallocate_pd_staging_slots(None, {"a": 0, "b": 0}, "cpu")
    row = raiden_staging.padded_row_bytes(1300)
    assert [tuple(t.shape) for t in slots] == [
        (8, row // 128, 128),
        (2, row // 128, 128),
        (2, row // 128, 128),
    ]
    assert all(t.dtype == torch.int8 for t in slots)



def test_packed_slot_rows_are_equal_and_hold_a_max_request(monkeypatch):
    monkeypatch.setattr(tc, "_stage3_packed_staging_slots", lambda _c: 2)
    monkeypatch.setattr(tc, "_stage3_max_request_blocks", lambda _c: 8192)
    monkeypatch.setattr(tc, "pd_staging_rows", lambda _c: 16384)
    assert tc._stage3_packed_slot_rows(None) == [8192, 8192]
    monkeypatch.setattr(tc, "pd_staging_rows", lambda _c: 12288)
    with pytest.raises(ValueError, match="max_request_blocks"):
        tc._stage3_packed_slot_rows(None)


@_needs_model_plan
@pytest.mark.parametrize(
    ("profile", "pp", "packed", "expected"),
    (
        ("agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-ra", 8, 16384, True),
        ("agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-s18", 8, 16384, True),
        ("agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-s18x6", 8, 16384, True),
        ("agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-s18k", 8, 16384, True),
        ("agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-ra", 8, 0, False),
        ("agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-ra", 1, 16384, False),
        ("agentx-disagg-prefill-r1-c-r5-pp8-s1-pv", 8, 16384, False),
        ("agentx-disagg-prefill-pp", 8, 16384, False),
    ),
)
def test_stage3_register_async_by_profile(profile, pp, packed, expected):
    cfg = _plan_config(profile=profile, pp=pp, packed_staging_rows=packed)
    assert tc._stage3_register_async(cfg) is expected


@pytest.mark.parametrize(
    ("profile", "pp", "expected"),
    (
        ("agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-s18kx-rw4", 8, 4),
        ("agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-s18kx", 8, 1),
        ("agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-s18kx-rw4", 1, 1),
        ("agentx-disagg-prefill-pp", 8, 1),
    ),
)
def test_stage3_register_workers_by_profile(profile, pp, expected):
    cfg = _plan_config(profile=profile, pp=pp, packed_staging_rows=16384)
    assert tc._stage3_register_workers(cfg) == expected


class _GatedFacade(_Facade):
    """Registration blocks until `gate` is set (the native RPC on a long
    prompt); `error` makes it raise instead."""

    def __init__(self):
        super().__init__()
        self.gate = threading.Event()
        self.started = threading.Event()
        self.threads = []
        self.error = None

    def register_request_blocks(self, **kwargs):
        self.threads.append(threading.current_thread().name)
        self.started.set()
        assert self.gate.wait(10)
        if self.error is not None:
            raise self.error
        super().register_request_blocks(**kwargs)


def _async_last_stage(monkeypatch):
    full, stages = _pp8_stage_caches()
    _packed_env(monkeypatch, 7, [_stage_pools(c) for c in stages])
    last, _ = _packed_worker(monkeypatch, producer=True, caches=stages[7], tp_size=1)
    facade = _GatedFacade()
    last._raiden_controller_facade = facade
    last._stage3_register_async = True
    monkeypatch.setattr(
        "vllm_torchtpu.distributed.kv_transfer.raiden.packed_staging."
        "pack_blocks_chunked",
        lambda staging, blocks, rows, chunk_max: None,
    )
    last.runner = types.SimpleNamespace()
    last._flattened_kv_cache_tensors = lambda: []
    last._raiden_transfer_engine.poll_stats = lambda: ([], [], [])
    monkeypatch.setattr(last, "_poll_finished", lambda engine: None)
    return last, facade


def _ahead_send(ahead=True):
    from vllm_torchtpu.distributed.kv_transfer.connector_metadata import (
        SendMeta,
        TPUConnectorMetadata,
    )

    return TPUConnectorMetadata(
        reqs_to_send={
            "r0": SendMeta(
                uuid=11,
                local_block_ids=list(range(10, 20)),
                expiration_time=4e9,
                num_tokens=10 * 128,
                registered_ahead=ahead,
            )
        }
    )


def test_packed_register_async_leaves_step_and_applies_finish(monkeypatch):
    """pp_stage3_register_async: wait_for_save returns while the registration
    still blocks on the worker; a finish arriving meanwhile is applied when
    the registration completes (TTL running, no finish_pending leak)."""
    last, facade = _async_last_stage(monkeypatch)
    free_before = last._stage3_packed.rows.num_free
    last.process_send_load(_ahead_send())
    tc.TPUConnector.wait_for_save(types.SimpleNamespace(connector_worker=last))
    assert facade.started.wait(10)
    assert "r0" in last._stage3_register_inflight
    assert "r0" not in last._stage3_registered_sends
    assert "r0" in last._stage3_packed.send_rows
    last.get_finished({"r0"})  # finish while still registering
    assert "r0" in last._stage3_packed_finished_ahead
    facade.gate.set()
    last._complete_stage3_async_registrations(wait_for=("r0",))
    assert facade.threads == ["stage3-register_0"]
    (call,) = facade.request_blocks
    assert call["pool_spans"]  # lowered on the worker
    registration = last._stage3_registered_sends["r0"]
    assert registration.finish_pending is False
    assert registration.expiration_time < float("inf")
    assert not last._stage3_register_inflight
    assert "r0" not in last._stage3_packed_finished_ahead
    assert last._stage3_packed.rows.num_free == free_before - 10


def test_packed_register_async_spans_match_sync(monkeypatch):
    """The worker registers the same block ids and spans as the step path."""
    last, facade = _async_last_stage(monkeypatch)
    facade.gate.set()
    last.process_send_load(_ahead_send(ahead=False))
    last._complete_stage3_async_registrations(wait_for=("r0",))
    async_call = facade.request_blocks[0]
    sync, sync_facade = _async_last_stage(monkeypatch)
    sync._stage3_register_async = False
    sync_facade.gate.set()
    sync.process_send_load(_ahead_send(ahead=False))
    (sync_call,) = sync_facade.request_blocks
    assert sync_facade.threads != ["stage3-register_0"]
    assert async_call["block_ids"] == sync_call["block_ids"]
    assert async_call["pool_spans"] == sync_call["pool_spans"]
    assert last._stage3_registered_sends["r0"].expiration_time == 4e9


def test_packed_register_async_cancelled_returns_rows(monkeypatch):
    """A registration the controller already cancelled tombstones the send
    and returns its rows when it completes."""
    last, facade = _async_last_stage(monkeypatch)
    free_before = last._stage3_packed.rows.num_free
    facade.error = RuntimeError(tc._STAGE3_REGISTRATION_CANCELLED_ERROR)
    facade.gate.set()
    last.process_send_load(_ahead_send(ahead=False))
    last._complete_stage3_async_registrations(wait_for=("r0",))
    assert "r0" in last._stage3_terminal_sends
    assert "r0" in last._done_sending
    assert "r0" not in last._stage3_packed.send_rows
    assert last._stage3_packed.rows.num_free == free_before


def test_packed_register_async_error_raises_on_step_thread(monkeypatch):
    """Any other registration error returns the rows and raises on the step
    thread at the next completion point."""
    last, facade = _async_last_stage(monkeypatch)
    free_before = last._stage3_packed.rows.num_free
    facade.error = ValueError("boom")
    facade.gate.set()
    last.process_send_load(_ahead_send(ahead=False))
    with pytest.raises(ValueError, match="boom"):
        last._complete_stage3_async_registrations(wait_for=("r0",))
    assert last._stage3_packed.rows.num_free == free_before


def test_packed_register_workers_register_requests_concurrently(monkeypatch):
    """pp_stage3_register_workers=2: two requests' registrations block on the
    native RPC at the same time on two workers; the bookkeeping still lands
    on the step thread for both."""
    from vllm_torchtpu.distributed.kv_transfer.connector_metadata import (
        SendMeta,
        TPUConnectorMetadata,
    )

    last, facade = _async_last_stage(monkeypatch)
    last._stage3_register_workers = 2
    both = threading.Barrier(2, timeout=10)
    gated = facade.register_request_blocks

    def register(**kwargs):
        both.wait()  # raises BrokenBarrierError unless both run at once
        facade.gate.set()
        gated(**kwargs)

    facade.register_request_blocks = register
    last.process_send_load(
        TPUConnectorMetadata(
            reqs_to_send={
                rid: SendMeta(
                    uuid=11 + k,
                    local_block_ids=list(range(10 + 5 * k, 15 + 5 * k)),
                    expiration_time=4e9,
                    num_tokens=5 * 128,
                    registered_ahead=False,
                )
                for k, rid in enumerate(("r0", "r1"))
            }
        )
    )
    tc.TPUConnector.wait_for_save(types.SimpleNamespace(connector_worker=last))
    last._complete_stage3_async_registrations(wait_for=("r0", "r1"))
    assert sorted(facade.threads) == ["stage3-register_0", "stage3-register_1"]
    assert {"r0", "r1"} <= set(last._stage3_registered_sends)
    assert not last._stage3_register_inflight
    assert not last._stage3_register_submit_t


@pytest.mark.parametrize(
    ("profile", "pp", "expected"),
    (
        ("agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-s18kx-psd", 8, True),
        ("agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-s18kx", 8, False),
        ("agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-s18kx-psd", 1, False),
    ),
)
def test_stage3_pack_sync_deferred_by_profile(profile, pp, expected):
    cfg = _plan_config(profile=profile, pp=pp, packed_staging_rows=16384)
    assert tc._stage3_pack_sync_deferred(cfg) is expected


class _GatedFence:
    """A device fence whose synchronize() blocks until `done` is set."""

    def __init__(self, log):
        self.done = threading.Event()
        self.log = log

    def synchronize(self):
        assert self.done.wait(10)
        self.log.append("fence")


def test_packed_pack_sync_deferred_registers_only_after_the_fence(monkeypatch):
    """pp_stage3_pack_sync_deferred: wait_for_save returns without a blocking
    staging sync; the register worker waits on the pack fence, and the native
    registration (the point a consumer can pull) happens only after it."""
    from vllm_torchtpu.distributed.kv_transfer.raiden import packed_staging

    last, facade = _async_last_stage(monkeypatch)
    last._stage3_pack_sync_deferred = True
    log: list[str] = []
    fences: list[_GatedFence] = []

    def fence_event():
        fences.append(_GatedFence(log))
        return fences[-1]

    waits: list[bool] = []
    monkeypatch.setattr(packed_staging, "record_fence_event", fence_event)
    monkeypatch.setattr(
        packed_staging,
        "synchronize_tensors",
        lambda tensors, wait=True: waits.append(wait),
    )
    gated = _Facade.register_request_blocks

    def register(**kwargs):
        log.append("register")
        gated(facade, **kwargs)

    facade.register_request_blocks = register
    last.process_send_load(_ahead_send())
    tc.TPUConnector.wait_for_save(types.SimpleNamespace(connector_worker=last))
    # The step thread enqueued the pack (no blocking sync) and moved on.
    assert waits == [False]
    assert len(fences) == 1
    assert "r0" in last._stage3_register_inflight
    assert not facade.request_blocks and log == []
    fences[0].done.set()
    last._complete_stage3_async_registrations(wait_for=("r0",))
    assert log == ["fence", "register"]
    assert "r0" in last._stage3_registered_sends
    assert not last._stage3_register_inflight


def test_packed_pack_sync_stays_on_step_thread_by_default(monkeypatch):
    """Knob off: the staging sync blocks in wait_for_save, as before."""
    from vllm_torchtpu.distributed.kv_transfer.raiden import packed_staging

    last, facade = _async_last_stage(monkeypatch)
    facade.gate.set()
    waits: list[bool] = []
    monkeypatch.setattr(
        packed_staging,
        "synchronize_tensors",
        lambda tensors, wait=True: waits.append(wait),
    )
    last.process_send_load(_ahead_send())
    tc.TPUConnector.wait_for_save(types.SimpleNamespace(connector_worker=last))
    last._complete_stage3_async_registrations(wait_for=("r0",))
    assert waits == [True]
    assert last._stage3_packed.pack_fence is None
