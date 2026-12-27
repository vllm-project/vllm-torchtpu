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
"""Dump one peer's Raiden Stage-3 wire contract as JSON (MiniMax M3).

Run from a source tree's root (``PYTHONPATH=src:.``), so each peer is built
by its own tree's connector code:

    python tests/distributed/pp8_contract_dump.py <scenario> <out.json>

Scenarios:

- ``pp8_producer``: the 8 stages of a PP 8 x TP 1 producer (60 layers split
  ``9,9,8,8,8,8,8,2`` plus the DSpark draft on the last stage) with packed
  staging under the stage-major whole-row tag, for a TP 8 / DCP 8 decode.
  The pipeline knobs come from the model plan profile in
  ``PD_CONTRACT_PRODUCER_PROFILE`` when the tree has one.
- ``pp8_consumer``: the TP 8 / DCP 8 decode of that producer (ranks 0..7)
  with the pipeline-source extra-config keys, under the environment in
  ``PD_CONTRACT_ENV`` (``K=V,K=V``) and, on a tree with a model plan, the
  profile in ``PD_CONTRACT_CONSUMER_PROFILE``. ``PD_CONTRACT_LOAD_PARAMS``
  (JSON) is a producer's kv_transfer_params, admitted or refused here.
- ``tp_pair``: a TP 8 / DCP 8 producer and the TP 8 / DCP 8 decode with no pipeline
  keys (the TP producer pairing), for a tree-vs-tree identity check.
- ``pp8_owned_producer``: the 8 stages of the PP 8 x TP 1 producer for a
  request-owned decode (``destination_kv_rank_partitions=8``, destination
  DCP 1), per-layer pool tags, packed staging off; each stage's registered
  byte spans for sample requests. ``PD_CONTRACT_DRAFT=0`` leaves the DSpark
  draft out. ``PD_CONTRACT_PACKED_ROWS`` (default 0) sets packed staging
  rows: a refused admission is dumped as ``{"refused": <message>}``.
- ``owned_consumer``: the TP 8 / DCP 1 decode with ``kv_rank_partitions=8``
  (ranks 0..7), per-layer pool tags, packed staging off, its owner routing
  of a sample load, and its verdict on ``PD_CONTRACT_LOAD_PARAMS``.

`test_pp8_producer_contract.py` compares the dumps of two trees.
"""

from __future__ import annotations

import contextlib
import dataclasses
import inspect
import json
import os
import sys
import types
from typing import Any

import pytest

PARTITION = (9, 9, 8, 8, 8, 8, 8, 2)
NUM_LAYERS = sum(PARTITION)  # the draft is layer NUM_LAYERS
MAX_MODEL_LEN = 8192
ROWS = 64
DST_TP = DST_DCP = 8
DRAFT_KV_HEADS = 4
SAMPLE_TOKENS = (1, 13 * 128 + 5, 64 * 128)


def _env_pairs() -> list[tuple[str, str]]:
    raw = os.environ.get("PD_CONTRACT_ENV", "")
    out = []
    for item in raw.split(","):
        if item.strip():
            key, _, value = item.partition("=")
            out.append((key.strip(), value.strip()))
    return out


def _jsonable(value: Any) -> Any:
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {
            f.name: _jsonable(getattr(value, f.name)) for f in dataclasses.fields(value)
        }
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return repr(value)


def _caches(first: int, count: int, draft: bool) -> dict[str, Any]:
    from tests.distributed.raiden_test_utils import minimax_m3_named_kv_caches

    full = minimax_m3_named_kv_caches(
        num_layers=NUM_LAYERS,
        num_draft_layers=1,
        dcp_kv_heads=4,
        shared_scales=1,
        num_blocks=4,
    )
    keep = [f"model.layers.{i}." for i in range(first, first + count)]
    if draft:
        keep.append(f"model.layers.{NUM_LAYERS}.")
    return {n: t for n, t in full.items() if any((n + ".").startswith(k) for k in keep)}


def _stage_ranges() -> list[tuple[int, int]]:
    out, lo = [], 0
    for count in PARTITION:
        out.append((lo, count))
        lo += count
    return out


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


def _staging_class():
    """StagingBuffer's layout without allocating device programs: the same
    `layout_from_tensors` call (dma / wide / min_row_bytes) as the tree's
    StagingBuffer, host rows only."""
    from vllm_torchtpu.offload import raiden_staging

    accepts_wide = (
        "wide" in inspect.signature(raiden_staging.layout_from_tensors).parameters
    )

    class _Staging:
        def __init__(self, pools, *, num_blocks, rows, dma=None, wide=None,
                     tensor=None, min_row_bytes=0, **_):  # fmt: skip
            import torch

            kw = {"dma": dma}
            if accepts_wide:
                kw["wide"] = wide
            self.layout = raiden_staging.layout_from_tensors(
                pools, num_blocks, rows, **kw
            )
            if min_row_bytes > self.layout.row_bytes:
                self.layout = dataclasses.replace(
                    self.layout, min_row_bytes=min_row_bytes
                )
            self.row_bytes = self.layout.row_bytes
            self.tensor = (
                tensor
                if tensor is not None
                else torch.zeros(self.layout.staging_shape, dtype=torch.int8)
            )

        def precompile(self, **kwargs):
            pass

    return _Staging


def _base_env(mp, *, stage: int, stage_rows: list[int] | None, stage_pools=None):
    from vllm_torchtpu.distributed.kv_transfer import tpu_connector as tc
    from vllm_torchtpu.distributed.kv_transfer.raiden import layout_fingerprint as rlf
    from vllm_torchtpu.distributed.kv_transfer.raiden import packed_staging
    from vllm_torchtpu.distributed.kv_transfer.raiden import pool_manifest as rpm
    from vllm_torchtpu.offload import raiden_staging

    for name, value in {
        "TPU_USE_RAIDEN_KV_CACHE_MANAGER": "1",
        "TPU_KV_RESHARD_TRANSPORT": "raiden",
        "TPU_RAIDEN_MINIMAX_ADMISSION": "1",
        "TPU_RAIDEN_CONTROLLER_ADDRESS": "10.0.0.1:47700",
        "TPU_RAIDEN_TRANSFER_PARALLELISM": "8",
        "TPU_RAIDEN_DST_SHARDS": str(DST_TP),
    }.items():
        mp.setenv(name, value)
    mp.delenv("TPU_RAIDEN_POOL_TAGS_PER_LAYER", raising=False)

    def _fake_layout(tensor):
        shape = tuple(tensor.shape)
        order = tuple(range(len(shape) - 1, -1, -1))
        if len(shape) == 3:
            return (order, ((8, 128),), 32)
        p = shape[-2]
        return (order, ((p, 128), (p, 1)), 8 * tensor.element_size())

    mp.setattr(rlf, "_default_layout_getter", _fake_layout)
    mp.setattr(rpm, "materialize_storages", lambda _m: None)
    mp.setattr(
        "vllm.distributed.parallel_state.get_pp_group",
        lambda: types.SimpleNamespace(
            rank_in_group=stage, world_size=len(PARTITION), cpu_group=None
        ),
    )

    def _gather(out, obj, group=None):
        if isinstance(obj, int):
            out[:] = stage_rows
        else:
            out[:] = stage_pools

    mp.setattr("torch.distributed.all_gather_object", _gather)
    mp.setattr(raiden_staging, "StagingBuffer", _staging_class())
    mp.setattr(raiden_staging, "kv_cache_config_leaves", lambda _c: {})
    mp.setattr(tc, "packed_staging_hbm_reserve_from_leaves", lambda _r, _l: 1 << 62)
    mp.setattr(tc, "synchronize_tensors", lambda *a, **k: None)
    mp.setattr(packed_staging, "synchronize_tensors", lambda *a, **k: None)
    if hasattr(tc, "_PIPELINE_PACKED_ROW_BYTES"):
        mp.setattr(tc, "_PIPELINE_PACKED_ROW_BYTES", {})


def _draft_spec():
    return types.SimpleNamespace(
        method="dspark",
        draft_model_config=types.SimpleNamespace(
            get_total_num_kv_heads=lambda: DRAFT_KV_HEADS
        ),
    )


def _config(
    *, producer: bool, tp: int, dcp: int, pp: int, extra: dict[str, Any], rows=ROWS
):
    from tests.distributed.raiden_test_utils import minimax_m3_vllm_config

    cfg = minimax_m3_vllm_config(
        is_producer=producer,
        dcp_size=DST_DCP,
        tp_size=tp,
        max_model_len=MAX_MODEL_LEN,
        packed_staging_rows=rows,
    )
    cfg.parallel_config.pipeline_parallel_size = pp
    cfg.parallel_config.decode_context_parallel_size = dcp
    cfg.kv_transfer_config.kv_connector_extra_config.update(extra)
    cfg.model_config.architectures = [cfg.model_config.architecture]
    cfg.speculative_config = _draft_spec()
    return cfg


def _worker(mp, cfg, caches, *, tp_rank: int):
    from vllm_torchtpu.distributed.kv_transfer import tpu_connector as tc

    tp = int(cfg.parallel_config.tensor_parallel_size)
    mp.setattr(f"{tc.__name__}.get_tensor_model_parallel_rank", lambda: tp_rank)
    mp.setattr(f"{tc.__name__}.get_tensor_model_parallel_world_size", lambda: tp)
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
            pd_staging_preallocated=None,
            kv_rank_draft_slabs=dict(OWNED_DRAFT_SLABS),
        )
    )
    return worker, facade


def _unit(facade) -> dict[str, Any]:
    (unit,) = facade.work_units
    return {
        "layout_fingerprint": unit.get("layout_fingerprint"),
        "transfer_rank": unit.get("transfer_rank"),
        "transfer_parallelism": unit.get("transfer_parallelism"),
        "replica": getattr(unit.get("unit"), "job_replica_id", None),
    }


def _pools(worker) -> list[list[Any]]:
    return [
        [
            p.tag,
            int(p.storage_index),
            int(p.block_stride_bytes),
            int(p.live_bytes_per_block),
        ]
        for p in worker._raiden_manifest.pools
    ]


def _pool_entries(worker) -> list[Any]:
    """Every field of every registered pool (regions, dtype, block count)."""
    return [_jsonable(p) for p in worker._raiden_manifest.pools]


def _spans(reg) -> list[list[int]]:
    return [
        [
            s.dst_unit_ordinal,
            s.dst_offset_bytes,
            s.size_bytes,
            s.src_block_ordinal,
            s.src_offset_bytes,
            getattr(s, "count", 1),
            getattr(s, "src_stride_bytes", 0),
            getattr(s, "dst_stride_bytes", 0),
        ]  # fmt: skip
        for s in reg.spans
    ]


def _plan_knobs(cfg) -> dict[str, Any]:
    """The pipeline knobs this tree resolves for ``cfg`` (registered by the
    model plan, or the unregistered defaults)."""
    from vllm_torchtpu.distributed.kv_transfer import tpu_connector as tc
    from vllm_torchtpu.platforms import pp_validation as ppv

    out = {}
    for name in (
        "pp_draft_kv_head_major",
        "pp_stage3_register_ahead",
        "pp_stage3_packed_slots",
        "pp_stage3_send_policy",
        "pp_stage3_register_async",
        "pp_stage3_pull_chunk_tokens",
        "pp_stage3_staging_lease_blocks",
        "stage3_pull_inflight_bytes",
    ):
        fn = getattr(ppv, name, None)
        out[name] = _jsonable(fn(cfg)) if fn is not None else None
    out["connector_pull_inflight_bytes"] = tc._stage3_pull_inflight_bytes(cfg)
    return out


def _register_plan(cfg, profile: str | None) -> str | None:
    try:
        from vllm_torchtpu.models.minimax_m3.experimental import register
    except ImportError:
        return None
    register()
    if profile:
        cfg.additional_config = {"model_plan": {"profile": profile}}
    return profile


def _stage_pools(caches) -> list[tuple[str, str, int]]:
    from vllm_torchtpu.distributed.kv_transfer.raiden import pool_manifest as rpm
    from vllm_torchtpu.distributed.kv_transfer.raiden.tags import class_tag
    from vllm_torchtpu.offload.raiden_staging import layout_from_tensors

    manifest = rpm.build_minimax_m3_pool_manifest(
        named_kv_caches=caches,
        raw_tensors=(),
        block_size_tokens=128,
        per_layer_tags=True,
    )
    raw = [manifest.storages[p.storage_index] for p in manifest.pools]
    layout = layout_from_tensors(raw, raw[0].shape[0], 1, dma=False)
    return [
        (class_tag(p.tag), p.layer_name, page)
        for p, page in zip(manifest.pools, layout.page_bytes, strict=True)
    ]


PARTITION_KEY = "pipeline_source_layer_partition"
WHOLE_ROW_KEY = "pipeline_source_whole_row"


def dump_pp8_producer() -> dict[str, Any]:
    from vllm_torchtpu.distributed.kv_transfer import tpu_connector as tc
    from vllm_torchtpu.distributed.kv_transfer.raiden.byte_spans import (
        lower_packed_pipeline_spans,
    )
    from vllm_torchtpu.offload.raiden_staging import padded_row_bytes

    ranges = _stage_ranges()
    stage_caches = [
        _caches(lo, n, draft=(s == len(ranges) - 1)) for s, (lo, n) in enumerate(ranges)
    ]
    stage_pools = [_stage_pools(c) for c in stage_caches]
    stage_rows = [padded_row_bytes(sum(page for *_, page in p)) for p in stage_pools]
    extra = {PARTITION_KEY: ",".join(str(n) for n in PARTITION)}
    out: dict[str, Any] = {"stages": []}
    for stage, caches in enumerate(stage_caches):
        with pytest.MonkeyPatch.context() as mp:
            _base_env(mp, stage=stage, stage_rows=stage_rows, stage_pools=stage_pools)
            for key, value in _env_pairs():
                mp.setenv(key, value)
            cfg = _config(producer=True, tp=1, dcp=1, pp=len(PARTITION), extra=extra)
            out["profile"] = _register_plan(
                cfg, os.environ.get("PD_CONTRACT_PRODUCER_PROFILE")
            )
            knobs = _plan_knobs(cfg)
            # The draft check reads the plan; the destination's head ranks
            # (DST_DCP // DRAFT_KV_HEADS) come from the draft config.
            worker, facade = _worker(mp, cfg, caches, tp_rank=0)
            lowering = worker._stage3_packed_lowering
            entry = {
                "unit": _unit(facade),
                "topology": worker.raiden_admission_summary().get("topology"),
                "pools": _pools(worker),
                "staging_row_bytes": worker._stage3_packed.staging.layout.row_bytes,
                "knobs": knobs,
                "lowering": {
                    "dst_dcp_size": lowering["dst_dcp_size"],
                    "draft_heads": lowering["draft_heads"],
                    "draft_head_ranks": lowering["draft_head_ranks"],
                    "layers": [
                        {
                            "tag": layer.tag,
                            "dst_live_bytes": layer.dst_live_bytes,
                            "segments": _jsonable(layer.segments),
                            "draft_pages": _jsonable(layer.draft_pages),
                        }
                        for layer in lowering["layers"]
                    ],
                },
                "spans": {},
            }
            for num_tokens in SAMPLE_TOKENS:
                pages = -(-num_tokens // 128)
                regs = [
                    lower_packed_pipeline_spans(
                        tag=layer.tag,
                        num_tokens=num_tokens,
                        page_tokens=128,
                        block_ids=list(range(pages)),
                        dst_dcp_size=lowering["dst_dcp_size"],
                        dst_row_bytes=layer.dst_live_bytes,
                        segments=layer.segments,
                        draft_pages=layer.draft_pages,
                        draft_heads=lowering["draft_heads"],
                        draft_head_ranks=lowering["draft_head_ranks"],
                    )
                    for layer in lowering["layers"]
                ]
                entry["spans"][str(num_tokens)] = [
                    {"tag": r.tag, "spans": _spans(r)} for r in regs
                ]
            out["stages"].append(entry)
            if stage == len(PARTITION) - 1:
                chunk = int(knobs.get("pp_stage3_pull_chunk_tokens") or 0)
                num_tokens = 5000 if not chunk else 2 * chunk + 1000
                pull = tc._stage3_pull_chunks(num_tokens, chunk) if chunk else []
                params = {
                    "req_id": "src-1",
                    "uuid": 12345,
                    "num_tokens": num_tokens,
                    "src_controller_address": "10.0.0.1:47700",
                    "src_job_name": "prefill",
                    "src_engine_id": "prefill-engine",
                    "src_data_replica_idx": 0,
                    "src_parallelism": len(PARTITION),
                    "dst_tp_size": tc._raiden_dst_shards(),
                    "dst_dcp_size": tc._raiden_dst_dcp_size(cfg),
                    "dst_interleave_size": tc._raiden_dst_interleave_tokens(cfg),
                }
                if pull:
                    params["stage3_chunk_tokens"] = chunk
                    params["stage3_chunk_count"] = len(pull)
                out["load_params"] = params
                out["pull_chunks"] = _jsonable(pull)
    return out


def dump_pp8_consumer() -> dict[str, Any]:
    from vllm_torchtpu.distributed.kv_transfer import tpu_connector as tc

    extra = {
        WHOLE_ROW_KEY: True,
        PARTITION_KEY: ",".join(str(n) for n in PARTITION),
    }
    full = _caches(0, NUM_LAYERS, draft=True)
    out: dict[str, Any] = {"env": dict(_env_pairs()), "ranks": []}
    for rank in range(DST_TP):
        with pytest.MonkeyPatch.context() as mp:
            _base_env(mp, stage=0, stage_rows=None)
            for key, value in _env_pairs():
                mp.setenv(key, value)
            cfg = _config(producer=False, tp=DST_TP, dcp=DST_DCP, pp=1, extra=extra)
            out["profile"] = _register_plan(
                cfg, os.environ.get("PD_CONTRACT_CONSUMER_PROFILE")
            )
            worker, facade = _worker(mp, cfg, full, tp_rank=rank)
            entries, payload_bytes, row_bytes = worker._stage3_packed_row
            out["ranks"].append(
                {
                    "unit": _unit(facade),
                    "topology": worker.raiden_admission_summary().get("topology"),
                    "pools": _pools(worker),
                    "pool_entries": _pool_entries(worker),
                    "row_geometry": _jsonable(worker._stage3_row_geometry),
                    "packed_row": {
                        "entries": _jsonable(entries),
                        "payload_bytes": payload_bytes,
                        "row_bytes": row_bytes,
                    },
                    "slot0_tags": worker._stage3_slot_transfer_tags(
                        types.SimpleNamespace()
                    ),
                    "interleave": int(cfg.parallel_config.cp_kv_cache_interleave_size),
                }
            )
            if rank == 0:
                sched = tc.TPURaidenConnectorScheduler(cfg)
                out["chunked_pull_supported"] = sched._stage3_chunked_pull_supported()
                params = json.loads(os.environ.get("PD_CONTRACT_LOAD_PARAMS", "null"))
                if params is not None:
                    req = types.SimpleNamespace(
                        request_id="dst-1", num_prompt_tokens=params["num_tokens"] + 1
                    )
                    out["load_params_reason"] = sched._validate_load_params(req, params)
                    out["load_params_chunk_tokens"] = tc._stage3_chunk_tokens(params)
    return out


def dump_tp_pair() -> dict[str, Any]:
    """TP 8 / DCP 8 producer and TP 8 / DCP 8 decode, no pipeline keys: the
    registered pools, fingerprints and a packed send's registration."""
    from vllm_torchtpu.distributed.kv_transfer.connector_metadata import (
        SendMeta,
        TPUConnectorMetadata,
    )

    tp_caches = _caches(0, NUM_LAYERS, draft=True)
    out: dict[str, Any] = {"env": dict(_env_pairs())}
    for role in ("producer", "consumer"):
        ranks = []
        for rank in (0, 3, 7):
            with pytest.MonkeyPatch.context() as mp:
                _base_env(mp, stage=0, stage_rows=None)
                for key, value in _env_pairs():
                    mp.setenv(key, value)
                producer = role == "producer"
                cfg = _config(producer=producer, tp=DST_TP, dcp=DST_DCP, pp=1, extra={})
                worker, facade = _worker(mp, cfg, tp_caches, tp_rank=rank)
                entry = {
                    "unit": _unit(facade),
                    "topology": worker.raiden_admission_summary().get("topology"),
                    "pools": _pools(worker),
                    "pool_entries": _pool_entries(worker),
                    "row_geometry": _jsonable(worker._stage3_row_geometry),
                }
                if producer:
                    packed = []
                    mp.setattr(
                        "vllm_torchtpu.distributed.kv_transfer.raiden.packed_staging."
                        "pack_blocks_chunked",
                        lambda staging, blocks, rows, chunk_max, _out=packed: (
                            _out.append(list(blocks))
                        ),
                    )
                    worker.runner = types.SimpleNamespace()
                    worker._flattened_kv_cache_tensors = lambda: []
                    worker.process_send_load(
                        TPUConnectorMetadata(
                            reqs_to_send={
                                "r0": SendMeta(
                                    uuid=11,
                                    local_block_ids=list(range(10, 15)),
                                    expiration_time=4e9,
                                    num_tokens=4500,
                                )
                            }
                        )
                    )
                    entry["packed"] = packed
                    entry["registrations"] = [
                        {
                            "req_id": r["req_id"],
                            "uuid": r["uuid"],
                            "block_ids": list(r["block_ids"]),
                            "pool_spans": [
                                {"tag": s.tag, "spans": _spans(s)}
                                for s in r["pool_spans"]
                            ],
                        }
                        for r in facade.request_blocks
                    ]
                ranks.append(entry)
        out[role] = ranks
    return out


OWNED_KEY = "destination_kv_rank_partitions"
PARTS = 8
# Decode pages per rank (kv_rank_partitions) and engine blocks (the draft
# keeps every engine block id).
OWNED_PAGES_PER_RANK = 16
# The last sample has the consumer route's 4 pages (`dump_owned_consumer`).
OWNED_SAMPLE_TOKENS = (1, 13 * 128 + 5, 16 * 128, 3 * 128 + 77)
# With pp_stage3_pull_chunk_tokens C (the chunked owned split) one more
# sample: two whole chunks and a tail of the consumer route's 4 pages.
OWNED_CHUNK_TAIL_TOKENS = 3 * 128 + 77


def owned_chunked_tokens(chunk: int) -> int:
    return 2 * chunk + OWNED_CHUNK_TAIL_TOKENS
# The decode's split DSpark draft page: 128 tokens // 2 head ranks // ... =
# 64 token-heads at the producer's 128 B per token-head.
OWNED_DECODE_DRAFT_PAGE = (16, 1, 4, 128)


def _owned_draft() -> bool:
    return os.environ.get("PD_CONTRACT_DRAFT", "1") != "0"


def _owned_env(mp) -> None:
    mp.setenv("TPU_RAIDEN_POOL_TAGS_PER_LAYER", "1")
    for key, value in _env_pairs():
        mp.setenv(key, value)


def _registrations(facade) -> list[dict[str, Any]]:
    return [
        {
            "req_id": r["req_id"],
            "uuid": r["uuid"],
            "unit": repr(r["unit"]),
            "block_ids": list(r["block_ids"]),
            "pool_spans": [
                {
                    "tag": s.tag,
                    "declared_bytes": int(s.declared_bytes),
                    "dst_space_version": int(getattr(s, "dst_space_version", 0)),
                    "spans": _spans(s),
                }
                for s in r["pool_spans"]
            ],
        }
        for r in facade.request_blocks
    ]


def dump_pp8_owned_producer() -> dict[str, Any]:
    from vllm_torchtpu.distributed.kv_transfer import tpu_connector as tc
    from vllm_torchtpu.distributed.kv_transfer.connector_metadata import (
        SendMeta,
        TPUConnectorMetadata,
    )

    draft = _owned_draft()
    rows = int(os.environ.get("PD_CONTRACT_PACKED_ROWS", "0"))
    ranges = _stage_ranges()
    extra = {OWNED_KEY: PARTS, "destination_decode_context_parallel_size": 1}
    owned_chunk = int(os.environ.get("PD_CONTRACT_OWNED_CHUNK_TOKENS", "0"))
    if owned_chunk:
        # The chunked owned split (`_stage3_owned_split_chunk_tokens`).
        extra["stage3_owned_chunk_tokens"] = owned_chunk
    out: dict[str, Any] = {"stages": []}
    for stage, (lo, count) in enumerate(ranges):
        last = stage == len(ranges) - 1
        caches = _caches(lo, count, draft=draft and last)
        with pytest.MonkeyPatch.context() as mp:
            _base_env(mp, stage=stage, stage_rows=None)
            _owned_env(mp)
            cfg = _config(
                producer=True, tp=1, dcp=1, pp=len(PARTITION), extra=extra, rows=rows
            )
            if not draft:
                cfg.speculative_config = None
            out["profile"] = _register_plan(
                cfg, os.environ.get("PD_CONTRACT_PRODUCER_PROFILE")
            )
            knobs = _plan_knobs(cfg)
            if out["profile"] is None:
                # No model plan on this tree: the PP 8 plan stores the
                # draft head-major (pp_draft_kv_head_major).
                mp.setattr(tc, "_minimax_m3_draft_head_major", lambda _c: True)
            try:
                worker, facade = _worker(mp, cfg, caches, tp_rank=0)
            except (ValueError, NotImplementedError) as exc:
                out["stages"].append({"refused": str(exc)})
                continue
            owned_draft = worker._stage3_owned_draft
            entry = {
                "unit": _unit(facade),
                "topology": worker.raiden_admission_summary().get("topology"),
                "pools": _pools(worker),
                "row_geometry": _jsonable(worker._stage3_row_geometry),
                "packed": worker._stage3_packed is not None,
                "knobs": {"pp_draft_kv_head_major": knobs["pp_draft_kv_head_major"]},
                "owned_draft": _jsonable(owned_draft),
                "spans": {},
            }
            worker.runner = types.SimpleNamespace()
            worker._flattened_kv_cache_tensors = lambda: []
            chunk = int(getattr(worker, "_stage3_pull_chunk_tokens", 0) or 0)
            samples = OWNED_SAMPLE_TOKENS
            if chunk:
                samples = (*samples, owned_chunked_tokens(chunk))
            for i, num_tokens in enumerate(samples):
                pages = -(-num_tokens // 128)
                facade.request_blocks.clear()
                worker._register_stage3_request_row_spans(
                    TPUConnectorMetadata(
                        reqs_to_send={
                            f"r{i}": SendMeta(
                                uuid=100 + i,
                                local_block_ids=list(range(1000, 1000 + pages)),
                                expiration_time=4e9,
                                num_tokens=num_tokens,
                            )
                        }
                    )
                )
                entry["spans"][str(num_tokens)] = _registrations(facade)
            out["stages"].append(entry)
            if last:
                out["load_params"] = {
                    "req_id": "src-1",
                    "uuid": 12345,
                    "num_tokens": 5000,
                    "src_controller_address": "10.0.0.1:47700",
                    "src_job_name": "prefill",
                    "src_engine_id": "prefill-engine",
                    "src_data_replica_idx": 0,
                    "src_parallelism": len(PARTITION),
                    "dst_tp_size": tc._raiden_dst_shards(),
                    "dst_dcp_size": tc._raiden_dst_dcp_size(cfg),
                    "dst_kv_rank_partitions": tc._stage3_request_owned(cfg),
                }
                pull = tc._stage3_pull_chunks(5000, chunk) if chunk else []
                if pull:
                    out["load_params"]["stage3_chunk_tokens"] = chunk
                    out["load_params"]["stage3_chunk_count"] = len(pull)
    return out


def _owned_decode_caches(draft: bool) -> dict[str, Any]:
    import torch

    from tests.distributed.raiden_test_utils import minimax_m3_named_kv_caches

    caches = minimax_m3_named_kv_caches(
        num_layers=NUM_LAYERS,
        num_draft_layers=0,
        dcp_kv_heads=4,
        shared_scales=1,
        num_blocks=OWNED_PAGES_PER_RANK,
    )
    if draft:
        # Owner-minor draft slab base [bpr, PARTS, *page], read through the
        # [bpr * PARTS, *page] view (`KVCacheManager._allocate_draft_slab`).
        base = torch.zeros(
            (OWNED_PAGES_PER_RANK, PARTS, *OWNED_DECODE_DRAFT_PAGE),
            dtype=torch.float8_e4m3fn,
        )
        name = f"model.layers.{NUM_LAYERS}.self_attn.attn"
        caches[name] = base.view(OWNED_PAGES_PER_RANK * PARTS, *OWNED_DECODE_DRAFT_PAGE)
        OWNED_DRAFT_SLABS[name] = base
    return caches


# Draft slab bases of the owned decode caches (runner.kv_rank_draft_slabs).
OWNED_DRAFT_SLABS: dict[str, Any] = {}


def dump_owned_consumer() -> dict[str, Any]:
    from vllm_torchtpu.distributed.kv_transfer import tpu_connector as tc

    draft = _owned_draft()
    full = _owned_decode_caches(draft)
    out: dict[str, Any] = {"env": dict(_env_pairs()), "ranks": []}
    # A request on owner 5, engine blocks out of order.
    engine_blocks = [5 * OWNED_PAGES_PER_RANK + b for b in (3, 0, 7, 1)]
    for rank in range(DST_TP):
        with pytest.MonkeyPatch.context() as mp:
            _base_env(mp, stage=0, stage_rows=None)
            _owned_env(mp)
            cfg = _config(
                producer=False, tp=DST_TP, dcp=1, pp=1, extra={}, rows=0
            )
            cfg.parallel_config.decode_context_parallel_size = 1
            cfg.additional_config = {"kv_rank_partitions": PARTS}
            if not draft:
                cfg.speculative_config = None
            worker, facade = _worker(mp, cfg, full, tp_rank=rank)
            worker.tp_rank = rank
            mp.setattr(
                worker,
                "_raiden_destination_work_units",
                lambda: [f"u{i}" for i in range(DST_TP)],
            )
            owner, local = worker._stage3_request_owner(engine_blocks)
            # Target tags plus only the owner's draft slab tags, as a load names them.
            tags = worker._stage3_owned_slab_tags(
                list(worker._stage3_row_geometry), engine_blocks
            )
            dst_blocks, dst_counts = worker._stage3_tag_dst_blocks(
                tags, local, engine_blocks
            )
            dst_units = worker._stage3_owned_dst_units(owner)
            # The load's transfers, for request "REQ" uuid 1 (the contract
            # test renames them to a producer sample's request).
            chunk_transfers = None
            if worker._stage3_owned_split():
                transfers = worker._stage3_owned_transfers(
                    source_req_id="REQ",
                    uuid=1,
                    dst_units=dst_units,
                    transfer_tags=tags,
                    transfer_blocks=local,
                    engine_blocks=engine_blocks,
                )
                chunk_pages = int(os.environ.get("PD_CONTRACT_CHUNK_PAGES", "0"))
                if chunk_pages:
                    # A whole chunk's two transfers (a load of the chunk's
                    # own blocks, `_submit_stage3_chunked_load`) at
                    # owner-local pages 0.. and distinct engine blocks.
                    chunk_transfers = worker._stage3_owned_transfers(
                        source_req_id="REQ",
                        uuid=1,
                        dst_units=dst_units,
                        transfer_tags=tags,
                        transfer_blocks=list(range(chunk_pages)),
                        engine_blocks=[
                            5 * OWNED_PAGES_PER_RANK + b for b in range(chunk_pages)
                        ],
                    )
            else:
                transfers = [
                    {
                        "part": None,
                        "req_id": "REQ",
                        "uuid": 1,
                        "dst_units": dst_units,
                        "tags": tags,
                        "dst_blocks": dst_blocks,
                        "dst_counts": dst_counts,
                    }
                ]
            out["ranks"].append(
                {
                    "unit": _unit(facade),
                    "topology": worker.raiden_admission_summary().get("topology"),
                    "pools": _pools(worker),
                    "row_geometry": _jsonable(worker._stage3_row_geometry),
                    "packed": worker._stage3_packed is not None,
                    "pages_per_rank": worker._stage3_owned_pages_per_rank,
                    "owned_draft": _jsonable(worker._stage3_owned_draft),
                    "route": {
                        "engine_blocks": engine_blocks,
                        "owner": owner,
                        "local": local,
                        "dst_units": dst_units,
                        "tags": tags,
                        "dst_blocks": dst_blocks,
                        "dst_counts": dst_counts,
                        "transfers": transfers,
                        "chunk_transfers": chunk_transfers,
                    },
                }
            )
            if rank == 0:
                sched = tc.TPURaidenConnectorScheduler(cfg)
                params = json.loads(os.environ.get("PD_CONTRACT_LOAD_PARAMS", "null"))
                if params is not None:
                    req = types.SimpleNamespace(
                        request_id="dst-1", num_prompt_tokens=params["num_tokens"] + 1
                    )
                    out["load_params_reason"] = sched._validate_load_params(req, params)
                    out["chunked_pull_supported"] = (
                        sched._stage3_chunked_pull_supported()
                    )
    return out


def main(argv: list[str]) -> int:
    scenario, path = argv[1], argv[2]
    fn = {
        "pp8_producer": dump_pp8_producer,
        "pp8_consumer": dump_pp8_consumer,
        "tp_pair": dump_tp_pair,
        "pp8_owned_producer": dump_pp8_owned_producer,
        "owned_consumer": dump_owned_consumer,
    }[scenario]
    with contextlib.redirect_stdout(sys.stderr):
        result = fn()
    with open(path, "w") as f:
        json.dump(_jsonable(result), f, indent=1, sort_keys=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
