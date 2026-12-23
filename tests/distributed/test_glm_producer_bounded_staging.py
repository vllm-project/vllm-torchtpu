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
"""Bounded host staging on a Raiden GLM pipeline producer
(TPU_RAIDEN_PRODUCER_GLM_BOUNDED_STAGING).

Without the flag every GLM pool hints 0 and tpu-sync keeps each storage on
the full host mirror, except on a PP x DCP producer stage, which bounds its
GLM pools at one page per scheduler block either way. With it, a GLM
producer that is a TP1 / PCP1 / DCP1 pipeline stage hints every GLM pool
ceil(max_model_len / block_size) pages (4,096 at 1,048,576 / 256), a
TP == DCP stage ceil(max_model_len / (block_size * dcp)) (2,048 at DCP2),
any other engine refuses to start, and a stage
refuses to boot unless tpu-sync reports every storage bounded at
leases x 4,096 pages of its own stride. The manifests are the GLM-5.2 PP8
stage manifests of test_glm_pool_tags_per_stage.py (22 and 23 pools, one
per storage), at the pool size of a GLM-5.2 PP8 stage (15,863 pages). No TPU
runtime or transport is involved.
"""

import contextlib
import copy
import re
import types
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from vllm_torchtpu import envs as tpu_envs
from vllm_torchtpu.distributed.kv_transfer import tpu_connector
from vllm_torchtpu.distributed.kv_transfer.raiden import pool_manifest as rpm
from vllm_torchtpu.distributed.kv_transfer.raiden import tags as rtags
from vllm_torchtpu.distributed.kv_transfer.tpu_connector import (
    TPURaidenConnectorWorker,
)

from .raiden_test_utils import FakeTensor, kimi_pool_manifest
from .test_glm_pool_tags_per_stage import (
    CLASSES,
    GLM_PP8,
    NUM_LAYERS,
    PAGE,
    PP,
    STAGE_SAL,
    _caches,
    _manifest,
    _stage_layers,
)
from .test_tpu_connector import (
    _FakeAdmissionRaidenEngine,
    _make_raiden_worker,
    _make_vllm_config,
    _synthetic_qwen35_materialization,
)

_MOD = "vllm_torchtpu.distributed.kv_transfer.tpu_connector"
FLAG = "TPU_RAIDEN_PRODUCER_GLM_BOUNDED_STAGING"
MAX_MODEL_LEN = 1_048_576
HINT = 4096
LEASES = 2
SLOTS = LEASES * HINT
# The KV pool of each GLM storage on a GLM-5.2 PP8 producer stage, in pages.
POOL_PAGES = 15_863
# Host bytes per GLM page of each stage kind (the PP8 caches: nope 131,072,
# rope 16,384 and the SEQ_ALONG_LANE indexer page 33,792 bytes per page).
PAGE_BYTES = {0: 1_462_272, 1: 1_575_936, 2: 1_542_144}
# The bounded arena per shard at leases=2, as the PP8 producer's stages would
# report it: s0, the 10 + 3 stages (s1, s3, s5, s7), the 10 + 2 stages.
ARENA_BYTES = {0: 11_978_932_224, 1: 12_910_067_712, 2: 12_633_243_648}
SCOPE = (
    "TPU_RAIDEN_PRODUCER_GLM_BOUNDED_STAGING=1 covers Raiden GLM producers "
    "that are pipeline stages with PCP1 and TP1 / DCP1 or TP == DCP only"
)

# The run's log check for a flagged PP8 producer at leases=2. Counted
# lines: each pattern must appear on exactly that many lines of the eight
# stage logs (grep -cF). Must-lines: at least once. Must-nots and live
# patterns: never (the live ones on both legs, at any time).
GATE_COUNTED = {
    "Raiden host staging mode=bounded leases=2 ": 8,
    "bounded_bytes_per_shard=11978932224 full_mirror_bytes_per_shard=0 storages=22": 1,
    "bounded_bytes_per_shard=12633243648 full_mirror_bytes_per_shard=0 storages=22": 3,
    "bounded_bytes_per_shard=12910067712 full_mirror_bytes_per_shard=0 storages=23": 4,
    "Raiden producer host staging arena: all ": 8,
}
GATE_MUST = ("Raiden host staging mode=",)
GATE_MUST_NOT = tuple(f"full_mirror_bytes_per_shard={d}" for d in range(1, 10)) + (
    "Raiden bounded host staging unavailable",
    "Raiden host staging mode=full",
)
GATE_LIVE = (
    "Stage-3 producer native transfer failed",
    "failed_sending=",
    "Pool reshard send failed",
    "but the arena holds only",
)


@contextlib.contextmanager
def _env(*, flag=True, glm=True, qwen=False, kimi=False, dsv4=False):
    """The flag and the admission selected on this engine."""
    with (
        patch(f"{_MOD}.tpu_envs.{FLAG}", flag, create=True),
        patch(
            f"{_MOD}.tpu_envs.TPU_USE_RAIDEN_KV_CACHE_MANAGER",
            glm or qwen or kimi or dsv4,
            create=True,
        ),
        patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_QWEN35_ADMISSION", qwen, create=True),
        patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_KIMIK3_ADMISSION", kimi, create=True),
        patch(f"{_MOD}._use_raiden_glm_admission", return_value=glm),
        patch(f"{_MOD}._use_raiden_dsv4_admission", return_value=dsv4),
    ):
        yield


def _leases(leases=LEASES):
    return patch(
        f"{_MOD}.dist_utils.get_raiden_pool_staging_leases", return_value=leases
    )


def _worker(
    *,
    is_producer=True,
    pp_size=PP,
    tp_size=1,
    pcp_size=1,
    dcp_size=1,
    architecture=None,
    kv_role=None,
    max_model_len=MAX_MODEL_LEN,
):
    """A worker of one pipeline stage (or another engine shape) at the GLM-5.2 PP8
    geometry: 256-token pages, max_model_len 1,048,576."""
    cfg = _make_vllm_config(
        is_producer=is_producer,
        block_size=PAGE,
        architecture=architecture,
        tp_size=tp_size,
        pcp_size=pcp_size,
        pp_size=pp_size,
    )
    cfg.parallel_config.decode_context_parallel_size = dcp_size
    cfg.model_config.max_model_len = max_model_len
    cfg.additional_config = {"raiden_pd_send_completion": False}
    cfg.kv_transfer_config.kv_connector = "TPURaidenConnector"
    if kv_role is not None:
        cfg.kv_transfer_config.kv_role = kv_role
    with (
        patch(f"{_MOD}.get_tensor_model_parallel_rank", return_value=0),
        patch(f"{_MOD}.get_tensor_model_parallel_world_size", return_value=tp_size),
        patch(f"{_MOD}.dist_utils.get_node_id", return_value=0),
        patch(f"{_MOD}.dist_utils.get_host_ip", return_value="127.0.0.1"),
        patch(f"{_MOD}.dist_utils.get_kv_transfer_port", return_value=9100),
    ):
        return TPURaidenConnectorWorker(cfg)


def _pool_caches(layers, pages):
    """The PP8 caches of ``layers`` (test_glm_pool_tags_per_stage's) with
    ``pages`` pages per pool."""

    def resized(tensor):
        return FakeTensor(
            (pages, *tensor.shape[1:]), tensor.element_size(), dtype=tensor.dtype
        )

    return {
        name: tuple(resized(t) for t in cache)
        if isinstance(cache, tuple)
        else resized(cache)
        for name, cache in _caches(layers, sal=STAGE_SAL).items()
    }


def _stage_manifest(stage, *, tags="stage", pages=POOL_PAGES):
    """Pipeline stage ``stage``'s GLM manifest under stage, layer or class
    tags, with ``pages`` pages per pool."""
    kwargs = {}
    if tags == "stage":
        kwargs = {"stage_layer_counts": GLM_PP8, "pipeline_stage": stage}
    return rpm.build_glm_mla_pool_manifest(
        named_kv_caches=_pool_caches(_stage_layers(stage), pages),
        raw_tensors=(),
        block_size_tokens=PAGE,
        per_layer_tags=tags != "class",
        indexer_seq_along_lane=STAGE_SAL,
        **kwargs,
    )


def _summary(manifest, *, leases=LEASES, hint=HINT):
    """What tpu-sync reports for a manifest bounded on every storage."""
    storages = []
    for index in range(len(manifest.storages)):
        (pool,) = [pool for pool in manifest.pools if pool.storage_index == index]
        storages.append(
            {
                "bounded": True,
                "blocks_per_lease": hint,
                "host_bytes_per_shard": leases * hint * pool.block_stride_bytes,
                "free_slots": leases * hint,
            }
        )
    return {
        "mode": "bounded",
        "leases": leases,
        "bounded_storage_bytes_per_shard": sum(
            entry["host_bytes_per_shard"] for entry in storages
        ),
        "full_storage_bytes_per_shard": 0,
        "storages": storages,
    }


class _BoundedEngine(_FakeAdmissionRaidenEngine):
    """Reports each storage bounded at the largest hint of its pools, the way
    tpu-sync sizes an arena (leases x hint pages of the storage's stride)."""

    def register_pools(self, pools, **kwargs):
        summary = super().register_pools(pools, **kwargs)
        leases = int(kwargs.get("staging_leases", 0))
        hints = list(kwargs.get("staging_blocks_per_pool") or [0] * len(pools))
        by_storage: dict[int, list[tuple[dict, int]]] = {}
        for pool, hint in zip(pools, hints):
            by_storage.setdefault(pool["storage_index"], []).append((pool, hint))
        storages = []
        for index in sorted(by_storage):
            stride = max(pool["block_stride_bytes"] for pool, _ in by_storage[index])
            per_lease = max(hint for _, hint in by_storage[index])
            storages.append(
                {
                    "bounded": True,
                    "blocks_per_lease": per_lease,
                    "host_bytes_per_shard": leases * per_lease * stride,
                    "free_slots": leases * per_lease,
                }
            )
        summary["host_staging"] = {
            "mode": "bounded",
            "leases": leases,
            "bounded_storage_bytes_per_shard": sum(
                entry["host_bytes_per_shard"] for entry in storages
            ),
            "full_storage_bytes_per_shard": 0,
            "storages": storages,
        }
        return summary


class _NativeEngine(_FakeAdmissionRaidenEngine):
    """Returns the summary in the shape of tpu-sync's register_pools: the
    wrapper's top-level keys (``storages`` there is a count) and the native
    host_staging dict. It picks mirror or arena per storage the way tpu-sync
    does: a storage whose largest hint is 0, or whose leases x hint reaches
    its pages, or one listed in ``mirrored``, keeps the full mirror. A
    mirrored entry is assumed to read not bounded, no lease pages or free
    slots, and the mirror's bytes, which count as full-mirror bytes only.
    ``extra_entries`` appends that many bounded entries for storages the
    manifest does not have."""

    def __init__(self, *, mirrored=(), extra_entries=0):
        super().__init__()
        self.mirrored = set(mirrored)
        self.extra_entries = extra_entries

    def register_pools(self, pools, **kwargs):
        super().register_pools(pools, **kwargs)
        leases = int(kwargs.get("staging_leases", 0))
        hints = list(kwargs.get("staging_blocks_per_pool") or [0] * len(pools))
        by_storage: dict[int, list[tuple[dict, int]]] = {}
        for pool, hint in zip(pools, hints):
            by_storage.setdefault(pool["storage_index"], []).append((pool, hint))
        entries = []
        bounded_bytes = full_bytes = 0
        for index in sorted(by_storage):
            stride = max(pool["block_stride_bytes"] for pool, _ in by_storage[index])
            pages = min(pool["num_blocks"] for pool, _ in by_storage[index])
            per_lease = max(hint for _, hint in by_storage[index])
            if index in self.mirrored or not 0 < leases * per_lease < pages:
                nbytes = pages * stride
                full_bytes += nbytes
                entries.append(
                    {
                        "bounded": False,
                        "blocks_per_lease": 0,
                        "host_bytes_per_shard": nbytes,
                        "free_slots": 0,
                    }
                )
            else:
                nbytes = leases * per_lease * stride
                bounded_bytes += nbytes
                entries.append(
                    {
                        "bounded": True,
                        "blocks_per_lease": per_lease,
                        "host_bytes_per_shard": nbytes,
                        "free_slots": leases * per_lease,
                    }
                )
        for _ in range(self.extra_entries):
            extra = dict(entries[-1])
            bounded_bytes += extra["host_bytes_per_shard"]
            entries.append(extra)
        tags: dict[str, int] = {}
        for pool in pools:
            tags[pool["tag"]] = tags.get(pool["tag"], 0) + 1
        return {
            "admitted": True,
            "pools": len(pools),
            "storages": len(by_storage),
            "tags": tags,
            "host_staging": {
                "mode": "bounded" if bounded_bytes else "full",
                "leases": leases,
                "bounded_storage_bytes_per_shard": bounded_bytes,
                "full_storage_bytes_per_shard": full_bytes,
                "storages": entries,
            },
        }


class _NoStagingEngine(_FakeAdmissionRaidenEngine):
    """A tpu_sync that predates bounded staging: register_pools takes the
    pools only."""

    def register_pools(self, pools):
        return super().register_pools(pools)


class _FailingStagingEngine(_FakeAdmissionRaidenEngine):
    """A tpu_sync with bounded staging whose register_pools fails inside with
    a TypeError of its own."""

    def register_pools(self, pools, *, staging_leases=0, staging_blocks_per_pool=None):
        raise TypeError("pool 3: region 1 has a non-integer stride")


def _render(call):
    args = call.args
    return str(args[0]) % args[1:] if len(args) > 1 else str(args[0])


def _rendered(log):
    """Every line logged through the patched logger, rendered."""
    return [
        _render(call)
        for method in (log.debug, log.info, log.warning, log.error)
        for call in method.call_args_list
        if call.args
    ]


def _arena_lines(log):
    return [
        call
        for call in log.info.call_args_list
        if call.args and str(call.args[0]).startswith("Raiden producer host staging")
    ]


def _staging_lines(log):
    return [
        call
        for call in log.info.call_args_list
        if call.args and str(call.args[0]).startswith("Raiden host staging mode=")
    ]


def _refusal(fn, *args, **kwargs):
    """The text of the ValueError ``fn(*args, **kwargs)`` raises."""
    with pytest.raises(ValueError) as refused:
        fn(*args, **kwargs)
    return str(refused.value)


# ---------------------------------------------------------------------------
# The flag.
# ---------------------------------------------------------------------------


def test_the_flag_is_off_by_default_and_read_from_the_environment(monkeypatch):
    read = tpu_envs.environment_variables[FLAG]
    monkeypatch.delenv(FLAG, raising=False)
    assert read() is False
    monkeypatch.setenv(FLAG, "1")
    assert read() is True


def test_the_flag_stays_out_of_the_compile_cache_key(monkeypatch):
    # It only sizes the producer's host staging arena: setting it must not
    # change the compile-cache key, so a bounded and a mirrored boot share
    # one compile cache.
    from vllm_torchtpu.compilation import tpu_compiler

    assert FLAG in tpu_compiler._TPU_COMPILE_ENV_IGNORED
    monkeypatch.delenv(FLAG, raising=False)
    unset = tpu_compiler._tpu_compile_env_factors()
    assert FLAG not in unset
    monkeypatch.setenv(FLAG, "1")
    assert tpu_compiler._tpu_compile_env_factors() == unset


# ---------------------------------------------------------------------------
# Scope: one engine shape, refused everywhere else at worker init.
# ---------------------------------------------------------------------------

# name -> (engine shape, admission, a reason the refusal names)
OUT_OF_SCOPE = {
    "decode": ({"is_producer": False, "pp_size": 1}, {}, "a kv_consumer"),
    "glm_dcp_decode": (
        {"is_producer": False, "pp_size": 1, "tp_size": 8, "dcp_size": 8},
        {},
        "a kv_consumer",
    ),
    "kv_both": ({"kv_role": "kv_both"}, {}, "the engine is kv_both"),
    "non_pipeline_producer": ({"pp_size": 1}, {}, "not a pipeline stage"),
    "glm_dcp_producer": (
        {"pp_size": 1, "tp_size": 8, "dcp_size": 8},
        {},
        "not a pipeline stage",
    ),
    "glm_admission_off": ({}, {"glm": False}, "Raiden GLM admission is off"),
    "tp2_stage": (
        {"tp_size": 2},
        {},
        "tensor_parallel_size=2 and decode_context_parallel_size=1 within the stage",
    ),
    "tp4_dcp2_stage": (
        {"tp_size": 4, "dcp_size": 2},
        {},
        "tensor_parallel_size=4 and decode_context_parallel_size=2 within the stage",
    ),
    "pcp2_stage": (
        {"pcp_size": 2},
        {},
        "prefill_context_parallel_size=2 within the stage",
    ),
    "qwen": ({}, {"glm": False, "qwen": True}, "Raiden GLM admission is off"),
    "kimi": (
        {"architecture": "KimiK3ForConditionalGeneration"},
        {"glm": False, "kimi": True},
        "Raiden GLM admission is off",
    ),
    "dsv4": ({}, {"glm": False, "dsv4": True}, "Raiden GLM admission is off"),
}


@pytest.mark.parametrize("case", sorted(OUT_OF_SCOPE))
def test_the_flag_is_refused_at_worker_init_off_its_scope(case):
    shape, admission, reason = OUT_OF_SCOPE[case]
    with (
        _env(**admission),
        pytest.raises(ValueError, match=re.escape(SCOPE)) as refused,
    ):
        _worker(**shape)
    assert reason in str(refused.value)
    assert "Unset it on this engine" in str(refused.value)


@pytest.mark.parametrize("case", sorted(OUT_OF_SCOPE))
def test_without_the_flag_every_engine_starts_as_before(case):
    shape, admission, _ = OUT_OF_SCOPE[case]
    with _env(flag=False, **admission):
        worker = _worker(**shape)
        assert worker._glm_producer_bounded_staging_scope_errors()
        assert worker._glm_producer_staging_pages() == 0


def test_a_tp1_glm_pipeline_producer_starts_with_the_flag():
    with _env():
        worker = _worker()
        assert worker._glm_producer_bounded_staging_scope_errors() == []
        assert worker._max_request_blocks() == HINT
        assert worker._glm_producer_staging_pages() == HINT


@pytest.mark.parametrize("dcp", [2, 4])
def test_a_tp_eq_dcp_glm_pipeline_producer_starts_with_the_flag(dcp):
    # Each TP rank is one DCP shard of the stage and holds one page per
    # scheduler block of PAGE * dcp tokens, so a max-length request touches
    # HINT / dcp pages of each GLM pool on it.
    with _env():
        worker = _worker(pp_size=4, tp_size=dcp, dcp_size=dcp)
        assert worker._glm_producer_bounded_staging_scope_errors() == []
        assert worker._glm_producer_staging_pages() == HINT // dcp


@pytest.mark.parametrize(("dcp", "pages"), [(2, 10), (4, 5)])
def test_a_tp_eq_dcp_stage_rounds_its_hint_up(dcp, pages):
    # 4700 tokens are 19 pages of 256 (an odd count), so rounding the page
    # count down by dcp would give 9 at DCP2 and 4 at DCP4, one page short of
    # ceil(4700 / 512) = 10 and ceil(4700 / 1024) = 5.
    with _env():
        worker = _worker(pp_size=4, tp_size=dcp, dcp_size=dcp, max_model_len=4700)
        assert worker._max_request_blocks() == 19
        assert worker._glm_producer_staging_pages() == pages


def test_off_its_scope_the_hint_is_zero_and_says_so_once():
    # Init refuses such an engine, so only a partly built worker gets here:
    # the hint is still 0 (the full mirror), and the log says why, once.
    with _env(flag=False):
        worker = _worker(pp_size=1)
    with _env(), patch(f"{_MOD}.logger") as log:
        assert worker._glm_producer_staging_pages() == 0
        assert worker._glm_producer_staging_pages() == 0
    (line,) = [line for line in _rendered(log) if line.startswith(f"{FLAG}=1")]
    assert "outside its scope" in line
    assert "not a pipeline stage" in line
    assert "keep the full host mirror" in line


# ---------------------------------------------------------------------------
# The hint.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("stage", "pools"), [(0, 22), (1, 23), (2, 22)])
@pytest.mark.parametrize("tags", ["stage", "layer", "class"])
def test_every_glm_pool_hints_a_max_length_request(stage, pools, tags):
    manifest = _stage_manifest(stage, tags=tags)
    assert len(manifest.pools) == pools == len(manifest.storages)
    assert {pool.num_blocks for pool in manifest.pools} == {POOL_PAGES}
    assert {rtags.class_tag(pool.tag) for pool in manifest.pools} == set(CLASSES)
    if tags == "stage":
        assert {pool.tag for pool in manifest.pools} == {
            f"{name}.s{stage}" for name in CLASSES
        }
    elif tags == "layer":
        assert all(
            rtags.split_layer_tag(pool.tag)[1] is not None for pool in manifest.pools
        )
    # One kv-cache group holding every layer, or none: one pool per storage
    # either way.
    one_group = (
        SimpleNamespace(layer_names=tuple(pool.layer_name for pool in manifest.pools)),
    )
    with _env():
        worker = _worker()
        assert worker._raiden_staging_blocks_per_pool(manifest, None) == [HINT] * pools
        assert worker._raiden_staging_blocks_per_pool(manifest, one_group) == (
            [HINT] * pools
        )


def test_without_the_flag_glm_pools_hint_zero():
    manifest = _stage_manifest(1)
    with _env(flag=False):
        worker = _worker()
        assert worker._raiden_staging_blocks_per_pool(manifest, None) == [0] * 23


@pytest.mark.parametrize("dcp_size", [2, 4])
def test_without_the_flag_a_pp_dcp_producer_hints_one_page_per_scheduler_block(
    dcp_size,
):
    """A PP x TP/DCP producer stage ships one whole page per block_size * dcp
    scheduler block, so its GLM pools are bounded with the flag off; the same
    shape as a consumer keeps the full host mirror."""
    manifest = _stage_manifest(1)
    with _env(flag=False):
        producer = _worker(pp_size=2, tp_size=dcp_size, dcp_size=dcp_size)
        assert (
            producer._raiden_staging_blocks_per_pool(manifest, None)
            == [MAX_MODEL_LEN // (PAGE * dcp_size)] * 23
        )
        consumer = _worker(
            is_producer=False, pp_size=2, tp_size=dcp_size, dcp_size=dcp_size
        )
        assert consumer._raiden_staging_blocks_per_pool(manifest, None) == [0] * 23


def test_fa_and_gdn_hints_are_unchanged_without_the_flag():
    """A Qwen-shaped manifest (FA pages plus one GDN state block) hints as
    before with the flag off (with it on such an engine never starts; see
    the scope tests)."""
    groups = (
        SimpleNamespace(layer_names=("fa.0", "fa.1")),
        SimpleNamespace(layer_names=("gdn.0",)),
    )
    manifest = SimpleNamespace(
        pools=[
            SimpleNamespace(tag="fa", layer_name="fa.0", storage_index=0),
            SimpleNamespace(tag="gdn.conv.g0", layer_name="gdn.0", storage_index=0),
            SimpleNamespace(tag="gdn.ssm.g0", layer_name="gdn.0", storage_index=0),
            SimpleNamespace(tag="fa", layer_name="fa.1", storage_index=1),
            SimpleNamespace(tag="mla.nope", layer_name="mla.0", storage_index=2),
        ]
    )
    with _env(flag=False, glm=False, qwen=True):
        worker = _worker()
        hints = worker._raiden_staging_blocks_per_pool(manifest, groups)
    assert hints == [HINT + 1] * 3 + [HINT, 0]


def test_a_max_model_len_off_the_page_grid_rounds_the_hint_up():
    # 1,000,000 / 256 = 3,906.25: a max-length request touches 3,907 pages.
    manifest = _stage_manifest(1)
    engine = _BoundedEngine()
    with _env(), _leases():
        worker = _worker(max_model_len=1_000_000)
        assert worker._max_request_blocks() == 3907
        assert worker._glm_producer_staging_pages() == 3907
        with patch(f"{_MOD}.logger") as log:
            worker._register_raiden_pools(engine, manifest, None)
    assert engine.register_pools_kwargs == {
        "staging_leases": LEASES,
        "staging_blocks_per_pool": [3907] * 23,
    }
    (arena,) = _arena_lines(log)
    assert arena.args[1:5] == (23, 7814, LEASES, 3907)
    assert arena.args[-1] == 7814 * PAGE_BYTES[1]


# ---------------------------------------------------------------------------
# Registration.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("stage", [0, 1, 2])
def test_a_stage_registers_bounded_and_logs_its_arena(stage):
    manifest = _stage_manifest(stage)
    engine = _BoundedEngine()
    with _env(), _leases():
        worker = _worker()
        with patch(f"{_MOD}.logger") as log:
            summary = worker._register_raiden_pools(engine, manifest, None)
    assert engine.register_pools_kwargs == {
        "staging_leases": LEASES,
        "staging_blocks_per_pool": [HINT] * len(manifest.pools),
    }
    staging = summary["host_staging"]
    assert staging["bounded_storage_bytes_per_shard"] == ARENA_BYTES[stage]
    assert ARENA_BYTES[stage] == SLOTS * PAGE_BYTES[stage]
    assert len(_staging_lines(log)) == 1
    (arena,) = _arena_lines(log)
    assert arena.args[0] == (
        "Raiden producer host staging arena: all %d storages bounded at %d "
        "pages per storage (leases=%d x hint %d), host bytes per storage "
        "min=%d max=%d total=%d"
    )
    # min: a rope storage (16,384 B per page); max: a nope storage (131,072).
    assert arena.args[1:] == (
        len(manifest.pools),
        SLOTS,
        LEASES,
        HINT,
        SLOTS * 16_384,
        SLOTS * 131_072,
        ARENA_BYTES[stage],
    )


@pytest.mark.parametrize(
    "shape",
    [
        {},
        {"pp_size": 1},
        {"pp_size": 1, "tp_size": 8, "dcp_size": 8},
        {"is_producer": False, "pp_size": 1, "tp_size": 8, "dcp_size": 8},
    ],
    ids=["pipeline_producer", "producer", "dcp_producer", "dcp_decode"],
)
def test_without_the_flag_registration_is_unchanged(shape):
    manifest = (
        _stage_manifest(1)
        if shape.get("pp_size", PP) > 1
        else _manifest(range(NUM_LAYERS))
    )
    engine = _FakeAdmissionRaidenEngine()
    with _env(flag=False), _leases():
        worker = _worker(**shape)
        with patch(f"{_MOD}.logger") as log:
            summary = worker._register_raiden_pools(engine, manifest, None)
    assert engine.register_pools_kwargs == {
        "staging_leases": LEASES,
        "staging_blocks_per_pool": [0] * len(manifest.pools),
    }
    # The older summary without per-storage entries is not checked.
    assert summary["host_staging"] == {"mode": "bounded", "leases": LEASES}
    assert len(_staging_lines(log)) == 1
    assert _arena_lines(log) == []


def test_without_the_flag_qwen_registration_is_unchanged():
    """The Qwen3.5 admission path (the existing golden's PCP8 producer) with
    the flag off: the same kwargs (FA pages per max-length request, one block
    per GDN state pool), one staging line, no boot check."""
    worker = _make_raiden_worker(tp_rank=0, tp_size=1, is_producer=True, pcp_size=8)
    named, groups = _synthetic_qwen35_materialization(tp_size=1, pcp_size=8)
    raw_tensors = [torch.empty((8,), dtype=torch.uint8) for _ in range(60)]
    runner = SimpleNamespace(
        kv_caches=list(named.values()),
        kv_cache_raw_tensors=raw_tensors,
        kv_cache_config=SimpleNamespace(kv_cache_groups=groups),
        bm_pool_layout=None,
    )
    worker.named_kv_caches = named
    engine = _FakeAdmissionRaidenEngine()
    worker._construct_raiden_transfer_engine = MagicMock(return_value=engine)
    with (
        _env(flag=False, glm=False, qwen=True),
        _leases(),
        patch.object(
            TPURaidenConnectorWorker, "_stage3_fa_token_bytes", return_value=1024
        ),
        patch.object(
            TPURaidenConnectorWorker, "_check_producer_bounded_staging"
        ) as check,
        patch(f"{_MOD}.logger.info") as info,
    ):
        worker.register_runner(runner)
    assert len(engine.registered_pools) == 105
    fa_pages = worker._max_request_blocks()
    assert engine.register_pools_kwargs == {
        "staging_leases": LEASES,
        "staging_blocks_per_pool": [
            fa_pages if str(pool["tag"]).startswith("fa") else 1
            for pool in engine.registered_pools
        ],
    }
    check.assert_not_called()
    lines = [
        _render(call)
        for call in info.call_args_list
        if call.args and str(call.args[0]).startswith("Raiden")
    ]
    (staging,) = [line for line in lines if line.startswith("Raiden host staging")]
    assert staging.startswith(f"Raiden host staging mode=bounded leases={LEASES} ")
    assert not any(line.startswith("Raiden producer host staging") for line in lines)


def test_without_the_flag_kimi_registration_is_unchanged():
    """A Kimi K3 manifest (one raw storage holding an FA layer and one KDA
    layer's conv and ssm pools) with the flag off: every pool reports FA
    pages plus the state block, one staging line, no boot check."""
    manifest = kimi_pool_manifest(3)
    assert len(manifest.storages) == 1
    engine = _FakeAdmissionRaidenEngine()
    with _env(flag=False, glm=False, kimi=True), _leases():
        worker = _make_raiden_worker(
            tp_rank=0, tp_size=1, architecture="KimiK3ForConditionalGeneration"
        )
        with (
            patch.object(
                TPURaidenConnectorWorker, "_check_producer_bounded_staging"
            ) as check,
            patch(f"{_MOD}.logger") as log,
        ):
            worker._register_raiden_pools(engine, manifest, None)
    assert sorted(pool.tag for pool in manifest.pools) == [
        "fa",
        "gdn.conv.g0",
        "gdn.ssm.g0",
    ]
    assert engine.register_pools_kwargs == {
        "staging_leases": LEASES,
        "staging_blocks_per_pool": [worker._max_request_blocks() + 1] * 3,
    }
    check.assert_not_called()
    (staging,) = [_render(call) for call in _staging_lines(log)]
    assert staging.startswith(f"Raiden host staging mode=bounded leases={LEASES} ")
    assert _arena_lines(log) == []


def test_without_the_flag_an_old_tpu_sync_still_falls_back():
    manifest = _stage_manifest(0)
    engine = _NoStagingEngine()
    with _env(flag=False), _leases():
        worker = _worker()
        with patch(f"{_MOD}.logger") as log:
            worker._register_raiden_pools(engine, manifest, None)
    assert len(engine.registered_pools) == len(manifest.pools)
    assert engine.register_pools_kwargs == {}
    log.warning.assert_called_once()


def test_the_flag_refuses_an_old_tpu_sync_without_mirroring():
    engine = _NoStagingEngine()
    with (
        _env(),
        _leases(),
        pytest.raises(ValueError, match="needs a tpu_sync with bounded host staging"),
    ):
        _worker()._register_raiden_pools(engine, _stage_manifest(0), None)
    assert engine.registered_pools == []


def test_under_the_flag_a_type_error_inside_register_pools_keeps_its_message():
    # Not reported as an old tpu_sync: the signature takes the staging
    # keywords, so the TypeError is register_pools' own.
    with (
        _env(),
        _leases(),
        pytest.raises(TypeError, match="non-integer stride"),
    ):
        _worker()._register_raiden_pools(
            _FailingStagingEngine(), _stage_manifest(0), None
        )


def test_register_pools_signature_probe():
    def wheel(pools, *, staging_leases=0, staging_blocks_per_pool=None):
        pass

    def old(pools):
        pass

    def forwarding(pools, **kwargs):
        pass

    class Opaque:
        # inspect.signature raises on a __signature__ that is no Signature.
        __signature__ = 0

        def __call__(self, pools, **kwargs):
            pass

    probe = tpu_connector._register_pools_takes_staging
    assert probe(wheel) is True
    assert probe(old) is False
    assert probe(forwarding) is True
    assert probe(Opaque()) is True


def test_the_flag_refuses_zero_leases_before_registering():
    engine = _BoundedEngine()
    with (
        _env(),
        _leases(0),
        pytest.raises(
            ValueError, match=re.escape("TPU_RAIDEN_POOL_STAGING_LEASES >= 1")
        ),
    ):
        _worker()._register_raiden_pools(engine, _stage_manifest(0), None)
    assert engine.registered_pools == []


def test_the_flag_refuses_full_mirror_tags_before_registering(monkeypatch):
    # TPU_RAIDEN_FULL_MIRROR_TAGS asks for full-mirror storages, which the
    # flag's boot check would refuse after registering.
    engine = _BoundedEngine()
    monkeypatch.setenv("TPU_RAIDEN_FULL_MIRROR_TAGS", " mla.rope,dsa.idx ")
    with _env(), _leases():
        text = _refusal(
            _worker()._register_raiden_pools, engine, _stage_manifest(0), None
        )
    assert "TPU_RAIDEN_FULL_MIRROR_TAGS=dsa.idx,mla.rope" in text
    assert "set at most one of them" in text
    assert engine.registered_pools == []


@pytest.mark.parametrize("leases", [4, 8])
def test_the_flag_refuses_leases_that_reach_the_pool_before_registering(leases):
    # tpu-sync keeps a storage whose leases x hint reaches its pages on the
    # full mirror; 8 is TPU_RAIDEN_POOL_STAGING_LEASES' default.
    engine = _BoundedEngine()
    with _env(), _leases(leases):
        worker = _worker()
        text = _refusal(worker._register_raiden_pools, engine, _stage_manifest(0), None)
    assert f"TPU_RAIDEN_POOL_STAGING_LEASES={leases} x {HINT} pages" in text
    assert (
        f"= {leases * HINT} pages per storage, at or over the KV pool's "
        f"{POOL_PAGES} pages" in text
    )
    assert "would keep the full host mirror; use at most 3 lease(s)" in text
    assert engine.registered_pools == []


def test_the_most_leases_that_fit_register_bounded():
    engine = _BoundedEngine()
    with _env(), _leases(3), patch(f"{_MOD}.logger") as log:
        _worker()._register_raiden_pools(engine, _stage_manifest(0), None)
    assert engine.register_pools_kwargs["staging_leases"] == 3
    (arena,) = _arena_lines(log)
    assert arena.args[2:4] == (3 * HINT, 3)


def test_the_flag_refuses_a_pool_smaller_than_one_request():
    engine = _BoundedEngine()
    with (
        _env(),
        _leases(1),
        pytest.raises(ValueError, match="not even one lease fits"),
    ):
        _worker()._register_raiden_pools(engine, _stage_manifest(0, pages=HINT), None)
    assert engine.registered_pools == []


def test_the_flag_refuses_a_summary_without_storage_entries():
    # The summary of a wheel that reports no per-storage entries.
    engine = _FakeAdmissionRaidenEngine()
    with (
        _env(),
        _leases(),
        pytest.raises(ValueError, match="0 storage entries for the manifest's 22"),
    ):
        _worker()._register_raiden_pools(engine, _stage_manifest(0), None)


@pytest.mark.parametrize("stage", [0, 1, 2])
def test_a_summary_in_tpu_sync_shape_passes(stage):
    manifest = _stage_manifest(stage)
    engine = _NativeEngine()
    with _env(), _leases():
        worker = _worker()
        with patch(f"{_MOD}.logger") as log:
            summary = worker._register_raiden_pools(engine, manifest, None)
    # The wrapper's top-level storages is a count; the check reads the
    # host_staging entries.
    assert summary["storages"] == len(manifest.storages)
    staging = summary["host_staging"]
    assert staging["bounded_storage_bytes_per_shard"] == ARENA_BYTES[stage]
    (arena,) = _arena_lines(log)
    assert arena.args[-1] == ARENA_BYTES[stage]


def test_a_partly_mirrored_manager_in_tpu_sync_shape_is_refused():
    # tpu-sync mirrors one indexer storage and still reports mode=bounded:
    # only the per-storage entries and the full-mirror bytes show it.
    manifest = _stage_manifest(1)
    index = next(
        pool.storage_index
        for pool in manifest.pools
        if rtags.class_tag(pool.tag) == "dsa.idx"
    )
    (pool,) = [pool for pool in manifest.pools if pool.storage_index == index]
    engine = _NativeEngine(mirrored={index})
    with _env(), _leases():
        worker = _worker()
        text = _refusal(worker._register_raiden_pools, engine, manifest, None)
    # The manager still says mode=bounded, so no mode problem is named.
    assert "mode=" not in text
    assert "1 storage(s) differ" in text
    assert (
        f"full_storage_bytes_per_shard={POOL_PAGES * pool.block_stride_bytes}, "
        "not 0" in text
    )
    assert "sum to" in text
    (row,) = [row for row in text.splitlines() if row.startswith(f"  storage {index} ")]
    assert "<- not bounded" in row
    assert text.count("\n  storage ") == len(manifest.storages)


def test_more_summary_entries_than_storages_are_refused():
    manifest = _stage_manifest(1)
    engine = _NativeEngine(extra_entries=1)
    with _env(), _leases():
        worker = _worker()
        text = _refusal(worker._register_raiden_pools, engine, manifest, None)
    assert "24 storage entries for the manifest's 23 storages" in text
    (row,) = [row for row in text.splitlines() if row.startswith("  storage 23 ")]
    assert "no such storage in the manifest" in row
    assert text.count("\n  storage ") == 24


def test_a_summary_whose_storages_is_a_count_refuses_without_a_type_error():
    # The staging line reads len(storages): under the flag the check runs
    # first and names the shape.
    class CountingEngine(_BoundedEngine):
        def register_pools(self, pools, **kwargs):
            summary = super().register_pools(pools, **kwargs)
            staging = summary["host_staging"]
            staging["storages"] = len(staging["storages"])
            return summary

    with (
        _env(),
        _leases(),
        pytest.raises(ValueError, match="storages is of type int, not a list"),
    ):
        _worker()._register_raiden_pools(CountingEngine(), _stage_manifest(0), None)


# ---------------------------------------------------------------------------
# The per-storage boot check.
# ---------------------------------------------------------------------------


def _storage_of(manifest, name):
    """The first storage holding a pool of class tag ``name``."""
    return next(
        pool.storage_index
        for pool in manifest.pools
        if rtags.class_tag(pool.tag) == name
    )


def _mode_full(manifest, staging):
    staging["mode"] = "full"
    for index, entry in enumerate(staging["storages"]):
        (pool,) = [pool for pool in manifest.pools if pool.storage_index == index]
        entry.update(
            bounded=False,
            free_slots=0,
            host_bytes_per_shard=pool.num_blocks * pool.block_stride_bytes,
        )
    staging["full_storage_bytes_per_shard"] = sum(
        entry["host_bytes_per_shard"] for entry in staging["storages"]
    )
    staging["bounded_storage_bytes_per_shard"] = 0


def _mixed(manifest, staging):
    # tpu-sync mirrors one indexer storage; the manager still says bounded.
    # The mirrored entry reads not bounded with the mirror's bytes, which
    # count as full-mirror bytes only (the entry's fields are assumed).
    index = _storage_of(manifest, "dsa.idx")
    (pool,) = [pool for pool in manifest.pools if pool.storage_index == index]
    entry = staging["storages"][index]
    staging["bounded_storage_bytes_per_shard"] -= entry["host_bytes_per_shard"]
    entry.update(
        bounded=False,
        blocks_per_lease=0,
        free_slots=0,
        host_bytes_per_shard=pool.num_blocks * pool.block_stride_bytes,
    )
    staging["full_storage_bytes_per_shard"] = entry["host_bytes_per_shard"]


def _byte_reading(manifest, staging):
    # Every storage sized at the largest stride instead of its own.
    largest = max(pool.block_stride_bytes for pool in manifest.pools)
    for entry in staging["storages"]:
        entry["host_bytes_per_shard"] = SLOTS * largest
    staging["bounded_storage_bytes_per_shard"] = (
        SLOTS * largest * len(staging["storages"])
    )


def _permuted(manifest, staging):
    nope = _storage_of(manifest, "mla.nope")
    rope = _storage_of(manifest, "mla.rope")
    entries = staging["storages"]
    entries[nope], entries[rope] = entries[rope], entries[nope]


def _set(index, **fields):
    def edit(manifest, staging):
        staging["storages"][index].update(fields)

    return edit


def _drop_free_slots(manifest, staging):
    del staging["storages"][0]["free_slots"]


def _top(**fields):
    def edit(manifest, staging):
        staging.update(fields)

    return edit


def _short(manifest, staging):
    dropped = staging["storages"].pop()
    staging["bounded_storage_bytes_per_shard"] -= dropped["host_bytes_per_shard"]


def _sum_off(manifest, staging):
    staging["bounded_storage_bytes_per_shard"] += 1


def _keyed_by_index(manifest, staging):
    staging["storages"] = dict(enumerate(staging["storages"]))


def _entries_as_pairs(manifest, staging):
    staging["storages"] = [tuple(entry.items()) for entry in staging["storages"]]


# name -> (edit of a correct stage-1 summary, what the refusal says)
REFUSED_SUMMARIES = {
    "mode_full": (_mode_full, "mode=full, not bounded"),
    "mixed": (_mixed, "not bounded"),
    "full_bytes": (_top(full_storage_bytes_per_shard=1), "=1, not 0"),
    "leases": (_top(leases=1), "leases=1, requested 2"),
    "blocks_per_lease": (_set(3, blocks_per_lease=2048), "blocks_per_lease != 4096"),
    "free_slots": (_set(0, free_slots=0), "free_slots != 8192"),
    "free_slots_missing": (_drop_free_slots, "free_slots != 8192"),
    "byte_reading": (_byte_reading, "host bytes != leases x hint x stride"),
    "sum": (_sum_off, "sum to"),
    "permuted": (_permuted, "host bytes != leases x hint x stride"),
    "short": (_short, "22 storage entries for the manifest's 23 storages"),
    "string_mode": (_top(mode="BOUNDED"), "not bounded"),
    "storages_keyed_by_index": (
        _keyed_by_index,
        "storages is of type dict, not a list of per-storage entries",
    ),
    "storages_a_count": (
        _top(storages=23),
        "storages is of type int, not a list of per-storage entries",
    ),
    "entries_not_mappings": (
        _entries_as_pairs,
        "the entry is of type tuple, not a mapping",
    ),
}


@pytest.mark.parametrize("case", sorted(REFUSED_SUMMARIES))
def test_the_boot_check_refuses_a_partly_bounded_arena(case):
    manifest = _stage_manifest(1)
    staging = _summary(manifest)
    edit, message = REFUSED_SUMMARIES[case]
    edit(manifest, staging)
    with pytest.raises(ValueError, match=re.escape(message)) as refused:
        TPURaidenConnectorWorker._check_producer_bounded_staging(
            staging, manifest, LEASES, HINT
        )
    text = str(refused.value)
    assert "refusing to boot" in text
    # The per-storage table, one row per storage.
    assert text.count("\n  storage ") == len(manifest.storages)


def test_the_boot_check_refuses_no_summary():
    with pytest.raises(ValueError, match="reported no host staging summary"):
        TPURaidenConnectorWorker._check_producer_bounded_staging(
            None, _stage_manifest(0), LEASES, HINT
        )


def test_the_boot_check_refuses_a_storage_holding_two_pools():
    manifest = SimpleNamespace(
        storages=[object()],
        pools=[
            SimpleNamespace(tag="mla.nope.s0", storage_index=0, block_stride_bytes=8),
            SimpleNamespace(tag="mla.rope.s0", storage_index=0, block_stride_bytes=2),
        ],
    )
    staging = {
        "mode": "bounded",
        "leases": LEASES,
        "bounded_storage_bytes_per_shard": SLOTS * 8,
        "full_storage_bytes_per_shard": 0,
        "storages": [
            {
                "bounded": True,
                "blocks_per_lease": HINT,
                "host_bytes_per_shard": SLOTS * 8,
                "free_slots": SLOTS,
            }
        ],
    }
    with pytest.raises(ValueError, match="2 pools, the flag needs one per storage"):
        TPURaidenConnectorWorker._check_producer_bounded_staging(
            staging, manifest, LEASES, HINT
        )


@pytest.mark.parametrize("stage", [0, 1, 2])
def test_the_boot_check_passes_the_pp8_stage_geometry(stage):
    manifest = _stage_manifest(stage)
    staging = _summary(manifest)
    assert staging["bounded_storage_bytes_per_shard"] == ARENA_BYTES[stage]
    pristine = copy.deepcopy(staging)
    with patch(f"{_MOD}.logger") as log:
        TPURaidenConnectorWorker._check_producer_bounded_staging(
            staging, manifest, LEASES, HINT
        )
    assert staging == pristine
    (arena,) = _arena_lines(log)
    assert arena.args[1:4] == (len(manifest.storages), SLOTS, LEASES)
    assert arena.args[-1] == ARENA_BYTES[stage]


def test_the_boot_check_accepts_read_only_mapping_entries():
    manifest = _stage_manifest(0)
    staging = _summary(manifest)
    staging["storages"] = tuple(
        types.MappingProxyType(entry) for entry in staging["storages"]
    )
    with patch(f"{_MOD}.logger") as log:
        TPURaidenConnectorWorker._check_producer_bounded_staging(
            staging, manifest, LEASES, HINT
        )
    (arena,) = _arena_lines(log)
    assert arena.args[-1] == ARENA_BYTES[0]


# ---------------------------------------------------------------------------
# The run's log contract.
# ---------------------------------------------------------------------------


def test_eight_flagged_stages_log_what_the_log_check_counts():
    # One worker per stage, each logging its own lines; the gate greps the
    # rendered text, so render it.
    lines = []
    for stage in range(PP):
        with _env(), _leases():
            worker = _worker()
            with patch(f"{_MOD}.logger") as log:
                worker._register_raiden_pools(
                    _BoundedEngine(), _stage_manifest(stage), None
                )
        lines += _rendered(log)
    assert not any("\n" in line for line in lines)
    for pattern, count in GATE_COUNTED.items():
        assert sum(pattern in line for line in lines) == count, pattern
    for pattern in GATE_MUST:
        assert any(pattern in line for line in lines), pattern
    for pattern in GATE_MUST_NOT + GATE_LIVE:
        assert not any(pattern in line for line in lines), pattern


def _refusal_texts():
    """name -> the text of each refusal the flag can give (and the one line
    it logs off its scope)."""
    check = TPURaidenConnectorWorker._check_producer_bounded_staging
    texts = {}
    for case, (shape, admission, _) in sorted(OUT_OF_SCOPE.items()):
        with _env(**admission):
            texts[f"scope:{case}"] = _refusal(_worker, **shape)

    def register(engine, leases=LEASES, pages=POOL_PAGES):
        with _env(), _leases(leases):
            worker = _worker()
            return _refusal(
                worker._register_raiden_pools,
                engine,
                _stage_manifest(1, pages=pages),
                None,
            )

    texts["leases_0"] = register(_BoundedEngine(), leases=0)
    texts["leases_4"] = register(_BoundedEngine(), leases=4)
    texts["leases_default_8"] = register(_BoundedEngine(), leases=8)
    texts["pool_below_one_request"] = register(_BoundedEngine(), leases=1, pages=HINT)
    texts["old_tpu_sync"] = register(_NoStagingEngine())
    texts["no_entries"] = register(_FakeAdmissionRaidenEngine())
    texts["native_mixed"] = register(_NativeEngine(mirrored={0}))
    texts["native_extra_entry"] = register(_NativeEngine(extra_entries=1))
    for case, (edit, _) in sorted(REFUSED_SUMMARIES.items()):
        manifest = _stage_manifest(1)
        staging = _summary(manifest)
        edit(manifest, staging)
        texts[f"boot:{case}"] = _refusal(check, staging, manifest, LEASES, HINT)
    texts["boot:no_summary"] = _refusal(check, None, _stage_manifest(0), LEASES, HINT)
    with _env(flag=False):
        worker = _worker(pp_size=1)
    with _env(), patch(f"{_MOD}.logger") as log:
        worker._glm_producer_staging_pages()
    (texts["off_scope_line"],) = _rendered(log)
    return texts


def test_no_refusal_text_matches_a_gate_pattern():
    # A refused stage must never count toward a pass (no counted or must
    # line) nor be misread as another failure (no must-not or live line).
    patterns = (*GATE_COUNTED, *GATE_MUST, *GATE_MUST_NOT, *GATE_LIVE)
    texts = _refusal_texts()
    assert len(texts) == len(OUT_OF_SCOPE) + len(REFUSED_SUMMARIES) + 10
    for name, text in texts.items():
        hits = [pattern for pattern in patterns if pattern in text]
        assert hits == [], (name, hits)
