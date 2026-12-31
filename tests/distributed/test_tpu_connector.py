# Copyright 2025 Google LLC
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
"""
Unit tests for TPUConnector, TPURaidenConnector, TPURaidenConnectorScheduler,
and TPURaidenConnectorWorker.

Heavy dependencies (Raiden transfer engine, controller facades, TPU device
queries) are mocked at construction time so that all tests run without a real
TPU.
"""

import contextlib
import dataclasses
import sys
import threading
import time
import unittest
from functools import partial
from types import SimpleNamespace
from typing import Any
from unittest.mock import ANY, MagicMock, patch

import pytest
import torch
from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    MambaSpec,
)
from vllm.v1.request import RequestStatus

from vllm_torchtpu import envs as tpu_envs
from vllm_torchtpu.block_major_pool import BlockMajorPoolLayout
from vllm_torchtpu.distributed.kv_transfer.raiden import pool_manifest as rpm
from vllm_torchtpu.distributed.kv_transfer.raiden.telemetry_utils import (
    DEFAULT_LABEL_VALUE,
    METRIC_TYPE_COUNTER,
    METRIC_TYPE_GAUGE,
    METRIC_TYPE_HISTOGRAM,
    RaidenDynamicPromMetrics,
)
from vllm_torchtpu.distributed.kv_transfer.raiden_pd_validation import (
    raiden_dsv4_admission_topology,
)
from vllm_torchtpu.distributed.kv_transfer.tpu_connector_stats import (
    TpuKVConnectorPromMetrics,
    TpuKVConnectorStats,
)

from .raiden_test_utils import (
    dsv4_kv_cache_groups,
    dsv4_materialization,
    glm_named_kv_caches,
    uniform_type_group,
)

from vllm_torchtpu.distributed.kv_transfer.tpu_connector import (  # isort: skip
    LoadMeta,
    SendMeta,
    TPUConnector,
    TPUConnectorMetadata,
    TPURaidenConnector,
    TPURaidenConnectorScheduler,
    TPURaidenConnectorWorker,
    _KV_PARAMS_ADMITTED,
    _KV_PARAMS_REJECTED,
    _STAGE3_REGISTRY_STATUS_CANCELLED,
    _STAGE3_REGISTRY_STATUS_UNKNOWN,
    _Stage3ReceiveWait,
    _Stage3RegisteredSend,
    _Stage3SubmitOutcome,
    _Stage3TransferGroup,
    _reshard_advertise_host,
    _select_committed_mamba_blocks,
    _stage3_transfer_groups,
    stage3_fa_raiden_id_fields,
)

# ---------------------------------------------------------------------------
# Shared test helpers
# ---------------------------------------------------------------------------

_MOD = "vllm_torchtpu.distributed.kv_transfer.tpu_connector"
# Drops a key from a kv_transfer_params fixture.
_MISSING = object()


def _with_overrides(params: dict[str, Any], overrides: dict[str, Any]):
    params = {**params, **overrides}
    return {key: value for key, value in params.items() if value is not _MISSING}


def _make_test_kv_cache_config() -> KVCacheConfig:
    return KVCacheConfig(
        num_blocks=0,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(
                layer_names=["model.layers.0.self_attn"],
                kv_cache_spec=FullAttentionSpec(
                    block_size=16,
                    num_kv_heads=1,
                    head_size=8,
                    dtype=torch.bfloat16,
                ),
            )
        ],
    )


def _make_stage3_hybrid_kv_cache_config(
    *,
    fa_group_index: int = 2,
    num_speculative_blocks: int = 0,
) -> KVCacheConfig:
    fa_group = KVCacheGroupSpec(
        layer_names=["model.layers.2.self_attn"],
        kv_cache_spec=FullAttentionSpec(
            block_size=16,
            num_kv_heads=1,
            head_size=8,
            dtype=torch.bfloat16,
        ),
    )
    mamba_groups = [
        KVCacheGroupSpec(
            layer_names=[f"model.layers.{index}.linear_attn"],
            kv_cache_spec=MambaSpec(
                block_size=16,
                shapes=((1,),),
                dtypes=(torch.bfloat16,),
                num_speculative_blocks=num_speculative_blocks,
            ),
        )
        for index in range(3)
    ]
    groups = list(mamba_groups)
    groups.insert(fa_group_index, fa_group)
    return KVCacheConfig(num_blocks=0, kv_cache_tensors=[], kv_cache_groups=groups)


def _make_stage3_dsv4_kv_cache_config() -> KVCacheConfig:
    """A DeepSeek-V4-shaped config: several attention groups, no Mamba."""
    return KVCacheConfig(
        num_blocks=0, kv_cache_tensors=[], kv_cache_groups=dsv4_kv_cache_groups()
    )


def _mamba_only_groups():
    hybrid = _make_stage3_hybrid_kv_cache_config(fa_group_index=0)
    return [
        group
        for group in hybrid.kv_cache_groups
        if isinstance(group.kv_cache_spec, MambaSpec)
    ]


@pytest.mark.parametrize(
    "groups,multi_group,expected",
    [
        # Mamba state rides the state-class tags, not the page transfer.
        (
            lambda: (
                _make_stage3_hybrid_kv_cache_config(fa_group_index=2).kv_cache_groups
            ),
            False,
            [(2, 16)],
        ),
        # Group order is preserved and each group keeps its own page size.
        (
            lambda: _make_stage3_dsv4_kv_cache_config().kv_cache_groups,
            True,
            [(0, 1024), (1, 1024), (2, 128)],
        ),
    ],
)
def test_stage3_transfer_groups_keeps_each_groups_page_size(
    groups, multi_group, expected
):
    plan = _stage3_transfer_groups(groups(), multi_group=multi_group)
    assert [(group.cache_group_index, group.page_tokens) for group in plan] == expected


def test_stage3_transfer_groups_match_between_worker_and_scheduler_configs():
    groups = _make_stage3_dsv4_kv_cache_config().kv_cache_groups
    worker_groups = [
        uniform_type_group(group.layer_names, group.kv_cache_spec) for group in groups
    ]
    plan = _stage3_transfer_groups(worker_groups, multi_group=True)
    assert plan == _stage3_transfer_groups(groups, multi_group=True)
    assert [group.window_tokens for group in plan] == [None, None, 512]


@pytest.mark.parametrize(
    "groups,multi_group,match",
    [
        (
            lambda: _make_stage3_dsv4_kv_cache_config().kv_cache_groups,
            False,
            "exactly one",
        ),
        # DSv4 admission on a one-group model is rejected at startup: the
        # scheduler builds per-group block tables only when the plan has more
        # than one group, while the worker's DSv4 path needs them for every
        # request. Unchecked, that disagreement surfaces as a mid-transfer
        # RuntimeError that takes the engine down.
        (
            lambda: (
                _make_stage3_hybrid_kv_cache_config(fa_group_index=2).kv_cache_groups
            ),
            True,
            "TPU_RAIDEN_DSV4_ADMISSION",
        ),
        (_mamba_only_groups, True, "at least one non-Mamba"),
    ],
)
def test_stage3_transfer_groups_rejects_a_plan_it_cannot_serve(
    groups, multi_group, match
):
    with pytest.raises(ValueError, match=match):
        _stage3_transfer_groups(groups(), multi_group=multi_group)


# 1: two-slot GDN checkpoints, whose committed state at a hand-off is the
# pair's first block.
@pytest.mark.parametrize(
    ("num_speculative_blocks", "expected"), ((0, 14), (1, 13), (3, 11))
)
def test_select_committed_mamba_blocks(num_speculative_blocks, expected):
    assert _select_committed_mamba_blocks(
        [[10, 11, 12, 13, 14]],
        num_speculative_blocks,
    ) == [expected]


def _make_vllm_config(
    *,
    is_producer: bool = True,
    block_size: int = 16,
    enable_prefix_caching: bool = False,
    architecture: str | None = None,
    dp_rank: int = 0,
    dp_size: int = 1,
    tp_size: int = 1,
    pcp_size: int = 1,
    interleave_size: int = 1,
    pp_size: int = 1,
):
    cfg = MagicMock()
    cfg.speculative_config = None
    cfg.additional_config = {}
    cfg.kv_transfer_config.kv_role = "kv_producer" if is_producer else "kv_consumer"
    cfg.kv_transfer_config.kv_load_failure_policy = "recompute"
    cfg.kv_transfer_config.is_kv_producer = is_producer
    cfg.kv_transfer_config.kv_connector_extra_config = {}
    cfg.cache_config.block_size = block_size
    cfg.num_hash_lookahead_tokens = 0
    cfg.cache_config.enable_prefix_caching = enable_prefix_caching
    cfg.model_config.max_model_len = 64
    cfg.model_config.architecture = architecture
    cfg.model_config.hf_config = SimpleNamespace(
        num_key_value_heads=2,
        linear_num_key_heads=16,
        linear_num_value_heads=32,
        linear_key_head_dim=2,
        linear_value_head_dim=2,
    )
    cfg.model_config.hf_text_config = SimpleNamespace(
        linear_attn_config={"num_heads": 96}
    )
    cfg.parallel_config.data_parallel_rank = dp_rank
    cfg.parallel_config.data_parallel_size = dp_size
    cfg.parallel_config.tensor_parallel_size = tp_size
    cfg.parallel_config.prefill_context_parallel_size = pcp_size
    cfg.parallel_config.decode_context_parallel_size = 1
    cfg.parallel_config.cp_kv_cache_interleave_size = interleave_size
    cfg.parallel_config.pipeline_parallel_size = pp_size
    return cfg


@pytest.fixture(autouse=True)
def _restore_lazy_tpu_env_attributes():
    # monkeypatch.setattr resolves lazy __getattr__ values and restores them
    # as concrete attributes. Remove those additions so later setenv-based
    # connector tests still exercise the environment they configure.
    original = {
        key: vars(tpu_envs)[key]
        for key in tpu_envs.environment_variables
        if key in vars(tpu_envs)
    }
    yield
    for key in tpu_envs.environment_variables:
        if key in original:
            setattr(tpu_envs, key, original[key])
        else:
            vars(tpu_envs).pop(key, None)


def _make_raiden_scheduler(
    *,
    is_producer: bool = False,
    block_size: int = 16,
    enable_prefix_caching: bool = False,
    dp_rank: int = 0,
    dp_size: int = 1,
    tp_size: int = 1,
    pcp_size: int = 1,
    pp_size: int = 1,
    architecture: str | None = None,
    send_completion: bool = False,
):
    """Construct a TPURaidenConnectorScheduler."""
    cfg = _make_vllm_config(
        is_producer=is_producer,
        block_size=block_size,
        enable_prefix_caching=enable_prefix_caching,
        architecture=architecture,
        dp_rank=dp_rank,
        dp_size=dp_size,
        tp_size=tp_size,
        pcp_size=pcp_size,
        pp_size=pp_size,
    )
    cfg.additional_config = {"raiden_pd_send_completion": send_completion}
    cfg.kv_transfer_config.kv_connector = "TPURaidenConnector"
    return TPURaidenConnectorScheduler(cfg, hash_block_size=block_size)


def _make_raiden_worker(
    *,
    tp_rank: int = 1,
    tp_size: int = 4,
    is_producer: bool = True,
    dp_rank: int = 0,
    dp_size: int = 1,
    pcp_size: int = 1,
    interleave_size: int = 1,
    block_size: int = 16,
    architecture: str | None = None,
    pp_size: int = 1,
    send_completion: bool = False,
    load_failure_policy: str = "recompute",
) -> TPURaidenConnectorWorker:
    cfg = _make_vllm_config(
        is_producer=is_producer,
        block_size=block_size,
        architecture=architecture,
        dp_rank=dp_rank,
        dp_size=dp_size,
        tp_size=tp_size,
        pcp_size=pcp_size,
        interleave_size=interleave_size,
        pp_size=pp_size,
    )
    cfg.additional_config = {"raiden_pd_send_completion": send_completion}
    cfg.kv_transfer_config.kv_connector = "TPURaidenConnector"
    cfg.kv_transfer_config.kv_load_failure_policy = load_failure_policy
    with (
        patch(f"{_MOD}.get_tensor_model_parallel_rank", return_value=tp_rank),
        patch(f"{_MOD}.get_tensor_model_parallel_world_size", return_value=tp_size),
        patch(f"{_MOD}.dist_utils.get_kv_transfer_port", return_value=9100),
    ):
        return TPURaidenConnectorWorker(cfg)


@pytest.mark.parametrize("block_ids", [[41, 43], []])
@pytest.mark.parametrize("inline_load", [False, True])
def test_pd_decode_failure_uses_transfer_results_failed_recving(
    block_ids, inline_load, monkeypatch
):
    monkeypatch.setattr(
        f"{_MOD}.dist_utils.get_raiden_inline_load", lambda: inline_load
    )
    worker = _make_raiden_worker(is_producer=False, load_failure_policy="fail")
    engine = _FakeRaidenEngine()
    engine.poll_results = [([], [], [])]
    worker._raiden_transfer_engine = engine
    worker._failed_block_ids.add(99)
    worker._record_stage3_load_failure("failed-load", block_ids)
    connector = TPURaidenConnector.__new__(TPURaidenConnector)
    connector.connector_worker = worker
    connector._stage3_fa_group_index = 3

    results = connector.get_transfer_results(set())
    assert results.finished_sending == set()
    assert results.finished_recving == {"failed-load"}
    if inline_load:
        assert results.failed_recving == set()
        assert connector.get_block_ids_with_load_errors() == set(block_ids) | {99}
    else:
        assert results.failed_recving == {"failed-load"}
        assert connector.get_block_ids_with_load_errors() == {99}


@pytest.mark.parametrize("send_completion", [False, True])
def test_pd_send_results_preserve_outcomes_without_changing_cleanup(
    send_completion, monkeypatch
):
    from vllm_torchtpu.distributed.kv_transfer.raiden_pd_completion import (
        RaidenSendOutcome,
    )

    worker = _make_raiden_worker(tp_rank=0, tp_size=1, send_completion=send_completion)
    worker._stage3_send_outcomes = {
        "ok": "done",
        "bad": "failed",
        "unused": "cancelled",
    }
    assert worker._stage3_ready_producer_send_terminals(
        worker._raiden_transfer_engine
    ) == (
        {"ok"},
        {"bad"},
        {"unused"},
    )
    connector = TPURaidenConnector.__new__(TPURaidenConnector)
    connector.connector_worker = worker
    results = connector.build_connector_worker_meta()
    if send_completion:
        assert results is not None
        assert results.outcomes == {
            "ok": RaidenSendOutcome.SUCCESS,
            "bad": RaidenSendOutcome.SEND_FAILURE,
            "unused": RaidenSendOutcome.UNCLAIMED_TIMEOUT,
        }
    else:
        assert results is None
    assert connector.build_connector_worker_meta() is None


@pytest.mark.parametrize("invalid", [None, 1, "true"])
def test_pd_send_completion_requires_boolean_config(invalid):
    from vllm_torchtpu.distributed.kv_transfer.raiden_pd_completion import (
        send_completion_enabled,
    )

    cfg = _make_vllm_config()
    cfg.kv_transfer_config.kv_connector = "TPURaidenConnector"
    cfg.additional_config = {"raiden_pd_send_completion": invalid}
    with pytest.raises(ValueError, match="must be a bool"):
        send_completion_enabled(cfg)


def test_pd_completion_preserves_hash_only_additional_config():
    from vllm_torchtpu.distributed.kv_transfer.raiden_pd_completion import (
        send_completion_enabled,
    )

    cfg = _make_vllm_config()
    cfg.additional_config = SimpleNamespace(compile_factors=lambda: {"name": "test"})
    assert send_completion_enabled(cfg) is False


@pytest.mark.parametrize("connector_name", ["TPURaidenConnector", "TPUConnector"])
@pytest.mark.parametrize("unsupported", ["role", "tp", "dp", "pp", "connector"])
def test_pd_send_completion_checks_its_deployment_boundary(unsupported, connector_name):
    from vllm_torchtpu.distributed.kv_transfer.raiden_pd_completion import (
        send_completion_enabled,
    )

    cfg = _make_vllm_config(tp_size=1, pcp_size=4)
    cfg.kv_transfer_config.kv_connector = connector_name
    cfg.additional_config = {"raiden_pd_send_completion": True}
    assert send_completion_enabled(cfg) is True
    if unsupported == "role":
        cfg.kv_transfer_config.kv_role = "kv_consumer"
    elif unsupported == "connector":
        cfg.kv_transfer_config.kv_connector = "TPUMultiConnector"
        cfg.kv_transfer_config.kv_connector_extra_config = {
            "connectors": [{"kv_connector": connector_name}] * 2
        }
    else:
        name = {"tp": "tensor", "dp": "data", "pp": "pipeline"}[unsupported]
        setattr(cfg.parallel_config, f"{name}_parallel_size", 2)
    with pytest.raises(ValueError, match="raiden_pd_send_completion requires"):
        send_completion_enabled(cfg)


@pytest.mark.parametrize("send_completion", [False, True])
def test_stage3_publish_send_sets_kv_transfer_pending_only_when_opted_in(
    send_completion, monkeypatch
):
    monkeypatch.setenv("TPU_RAIDEN_CONTROLLER_ADDRESS", "prefill-controller.test:27000")
    monkeypatch.setenv("TPU_RAIDEN_TRANSFER_PARALLELISM", "8")
    producer = _make_raiden_scheduler(
        is_producer=True,
        block_size=4096,
        pcp_size=8,
        send_completion=send_completion,
    )
    req = MagicMock()
    req.request_id = "req-opt-in"
    req.prompt_token_ids = [0] * 65_024
    req.num_prompt_tokens = 65_024
    req.num_computed_tokens = 65_024
    req.status = RequestStatus.FINISHED_LENGTH_CAPPED
    delay, params = producer.request_finished(req, [100, 101])
    assert delay is True
    assert ("kv_transfer_pending" in params) is send_completion
    if send_completion:
        assert params["kv_transfer_pending"] is True


# ---------------------------------------------------------------------------
# TestTPUConnector — role initialisation and method delegation
# ---------------------------------------------------------------------------


class TestTPUConnector:
    @pytest.mark.parametrize("connector_cls", [TPUConnector, TPURaidenConnector])
    @pytest.mark.parametrize(
        (
            "kv_role",
            "prefix_aware",
            "suffix_supported",
            "composition",
            "divergent",
        ),
        [
            ("kv_producer", True, True, "direct", False),
            ("kv_both", True, True, "direct", False),
            ("kv_consumer", True, True, "direct", True),
            ("kv_consumer", False, True, "direct", False),
            ("kv_consumer", True, False, "direct", False),
            ("kv_consumer", True, True, "multi", True),
            ("kv_consumer", True, True, "offloading", True),
            ("kv_consumer", False, True, "offloading", False),
            ("kv_consumer", True, False, "offloading", False),
            ("kv_producer", True, True, "offloading", False),
        ],
    )
    def test_upstream_prefix_lookup_uses_connector_capability(
        self,
        connector_cls,
        kv_role,
        prefix_aware,
        suffix_supported,
        composition,
        divergent,
        raiden_pd_env,
        monkeypatch,
    ):
        from vllm_torchtpu.distributed.kv_transfer import tpu_connector
        from vllm_torchtpu.distributed.kv_transfer.tpu_multi_connector import (
            TPUMultiConnector,
        )
        from vllm_torchtpu.offload.raiden_connector import TPURaidenOffloadingConnector

        monkeypatch.setenv("TPU_RAIDEN_PREFIX_AWARE_LOAD", "1" if prefix_aware else "0")
        monkeypatch.setattr(
            tpu_connector, "_prefix_aware_load_supported", lambda: suffix_supported
        )
        cfg = _make_vllm_config(is_producer=kv_role != "kv_consumer")
        cfg.kv_transfer_config.kv_role = kv_role
        connector = connector_cls(
            cfg, KVConnectorRole.SCHEDULER, _make_stage3_hybrid_kv_cache_config()
        )
        if composition != "direct":
            children = [connector]
            if composition == "offloading":
                # Capability lookup needs no store or worker resources.
                children.append(object.__new__(TPURaidenOffloadingConnector))
            connector = object.__new__(TPUMultiConnector)
            connector._connectors = children

        manager = SimpleNamespace(
            get_computed_blocks=lambda request, max_cache_hit_length=None: (
                ("common",),
                3072,
                6144,
            ),
            get_computed_blocks_for_connector=lambda request,
            max_cache_hit_length=None: (
                ("divergent",),
                9216,
                0,
                True,
            ),
        )
        scheduler = SimpleNamespace(connector=connector, kv_cache_manager=manager)
        result = Scheduler._get_local_prefix_cache_hit(scheduler, object())
        expected = (
            (("divergent",), 9216, 0, True)
            if divergent
            else (("common",), 3072, 6144, False)
        )
        assert result == expected

    @pytest.mark.parametrize(
        ("prefix_aware", "suffix_supported", "expected"),
        [(True, True, True), (False, True, False), (True, False, False)],
    )
    def test_offloading_connector_capability_follows_prefix_aware_flag(
        self, prefix_aware, suffix_supported, expected, monkeypatch
    ):
        # Standalone offload must keep the common-boundary lookup unless the
        # Stage-3 suffix loads it is composed with are on.
        from vllm_torchtpu.distributed.kv_transfer import tpu_connector
        from vllm_torchtpu.offload.raiden_connector import TPURaidenOffloadingConnector

        monkeypatch.setenv("TPU_RAIDEN_PREFIX_AWARE_LOAD", "1" if prefix_aware else "0")
        monkeypatch.setattr(
            tpu_connector, "_prefix_aware_load_supported", lambda: suffix_supported
        )
        # Capability lookup needs no store or worker resources.
        connector = object.__new__(TPURaidenOffloadingConnector)

        assert connector.supports_divergent_local_hybrid_hits is expected

    def test_tpu_connector_is_an_alias_of_tpu_raiden_connector(self):
        assert TPUConnector is TPURaidenConnector

    @pytest.mark.parametrize("connector_cls", [TPUConnector, TPURaidenConnector])
    @pytest.mark.parametrize(
        "role", [KVConnectorRole.SCHEDULER, KVConnectorRole.WORKER]
    )
    @pytest.mark.parametrize("transport", [None, "raiden", "RAIDEN"])
    @patch(f"{_MOD}.TPURaidenConnectorWorker")
    @patch(f"{_MOD}.TPURaidenConnectorScheduler")
    def test_init_builds_raiden_half_for_role(
        self,
        mock_sched_cls,
        mock_worker_cls,
        transport,
        role,
        connector_cls,
        raiden_pd_env,
        monkeypatch,
    ):
        """Both names build the Raiden Stage-3 scheduler or worker half for
        the role, whether TPU_KV_RESHARD_TRANSPORT is unset or 'raiden'."""
        raiden_pd_env(
            TPU_RAIDEN_QWEN35_ADMISSION="1",
            TPU_KV_RESHARD_TRANSPORT=transport,
        )
        cfg = _make_vllm_config(pcp_size=4)

        cache = _make_test_kv_cache_config()
        cache.hash_block_size = 8
        connector = connector_cls(cfg, role, cache)

        if role == KVConnectorRole.SCHEDULER:
            mock_sched_cls.assert_called_once_with(cfg, hash_block_size=8)
            mock_worker_cls.assert_not_called()
            assert connector.connector_scheduler is mock_sched_cls.return_value
            assert connector.connector_worker is None
        else:
            mock_worker_cls.assert_called_once_with(cfg)
            mock_sched_cls.assert_not_called()
            assert connector.connector_scheduler is None
            assert connector.connector_worker is mock_worker_cls.return_value

    @pytest.mark.parametrize("connector_cls", [TPUConnector, TPURaidenConnector])
    @patch(f"{_MOD}.TPURaidenConnectorWorker")
    @patch(f"{_MOD}.TPURaidenConnectorScheduler")
    def test_scheduler_method_delegation(
        self, mock_sched_cls, mock_worker_cls, connector_cls, raiden_pd_env
    ):
        cfg = _make_vllm_config(pcp_size=4)
        connector = connector_cls(
            cfg, KVConnectorRole.SCHEDULER, _make_test_kv_cache_config()
        )
        sched = mock_sched_cls.return_value
        req, blocks, sched_out = MagicMock(), MagicMock(), MagicMock()

        connector.on_new_request(req)
        sched.on_new_request.assert_called_once_with(req)

        connector.get_num_new_matched_tokens(req, 16)
        sched.get_num_new_matched_tokens.assert_called_once_with(req, 16)

        connector.update_state_after_alloc(req, blocks, 16)
        sched.update_state_after_alloc.assert_called_once_with(req, blocks, 16)

        # build_connector_meta hands scheduler_output to the scheduler half.
        connector.build_connector_meta(sched_out)
        sched.build_connector_meta.assert_called_once_with(sched_out)

        connector.request_finished(req, [1, 2])
        sched.request_finished.assert_called_once_with(req, [1, 2])

        connector.get_finished_count()
        sched.get_finished_count.assert_called_once_with()

        connector_out = MagicMock()
        connector.update_connector_output(connector_out)
        sched.update_connector_output.assert_called_once_with(connector_out)

        assert connector.get_block_ids_with_load_errors() == set()
        with pytest.raises(ValueError, match="absent from request block tables"):
            connector.request_finished_all_groups(req, ())

    @pytest.mark.parametrize("connector_cls", [TPUConnector, TPURaidenConnector])
    @patch(f"{_MOD}.TPURaidenConnectorWorker")
    @patch(f"{_MOD}.TPURaidenConnectorScheduler")
    def test_worker_method_delegation(
        self, mock_sched_cls, mock_worker_cls, connector_cls, raiden_pd_env
    ):
        cfg = _make_vllm_config(pcp_size=4)
        connector = connector_cls(
            cfg, KVConnectorRole.WORKER, _make_test_kv_cache_config()
        )
        worker = mock_worker_cls.return_value
        runner, meta = MagicMock(), TPUConnectorMetadata()

        connector.register_runner(runner)
        worker.register_runner.assert_called_once_with(runner)

        connector._connector_metadata = meta
        connector.start_load_kv(None)
        worker.process_send_load.assert_called_once_with(
            meta, wait_for_completion=False, report_completion=True
        )

        connector.start_load_kv(None, wait_for_completion=True, report_completion=False)
        worker.process_send_load.assert_called_with(
            meta, wait_for_completion=True, report_completion=False
        )

        connector.get_finished(set())
        worker.get_finished.assert_called_once_with(set())

        finished = {"req-a"}
        assert (
            connector.get_transfer_results(finished)
            is worker.get_transfer_results.return_value
        )
        worker.get_transfer_results.assert_called_once_with(finished)

        assert (
            connector.build_connector_worker_meta()
            is worker.take_pd_send_results.return_value
        )
        worker.take_pd_send_results.assert_called_once_with()

        connector.get_kv_connector_stats()
        worker.get_kv_connector_stats.assert_called_once_with()

    @pytest.mark.parametrize("connector_cls", [TPUConnector, TPURaidenConnector])
    @pytest.mark.parametrize(
        "role", [KVConnectorRole.SCHEDULER, KVConnectorRole.WORKER]
    )
    @pytest.mark.parametrize("transport", ["zmq", "custom", ""])
    @patch(f"{_MOD}.TPURaidenConnectorWorker")
    @patch(f"{_MOD}.TPURaidenConnectorScheduler")
    def test_init_with_unsupported_transport_is_rejected(
        self,
        mock_raiden_sched_cls,
        mock_raiden_worker_cls,
        transport,
        role,
        connector_cls,
        monkeypatch,
    ):
        """TPU_KV_RESHARD_TRANSPORT only accepts 'raiden': the removed 'zmq',
        custom names and an explicit empty value fail before either half is
        built."""
        monkeypatch.delitem(vars(tpu_envs), "TPU_KV_RESHARD_TRANSPORT", raising=False)
        monkeypatch.setenv("TPU_KV_RESHARD_TRANSPORT", transport)
        cfg = _make_vllm_config()

        with pytest.raises(ValueError, match=r"Valid options: \['raiden'\]"):
            connector_cls(cfg, role, _make_test_kv_cache_config())

        mock_raiden_sched_cls.assert_not_called()
        mock_raiden_worker_cls.assert_not_called()

    @pytest.mark.parametrize("connector_cls", [TPUConnector, TPURaidenConnector])
    @pytest.mark.parametrize(
        "role", [KVConnectorRole.SCHEDULER, KVConnectorRole.WORKER]
    )
    @pytest.mark.parametrize("flag_value", [False, True])
    @patch(f"{_MOD}.TPURaidenConnectorWorker")
    @patch(f"{_MOD}.TPURaidenConnectorScheduler")
    def test_init_rejects_removed_use_raiden_connector_extra_config(
        self,
        mock_raiden_sched_cls,
        mock_raiden_worker_cls,
        flag_value,
        role,
        connector_cls,
    ):
        cfg = _make_vllm_config()
        cfg.kv_transfer_config.kv_connector_extra_config = {
            "use_raiden_connector": flag_value
        }

        with pytest.raises(
            ValueError,
            match=(
                r"kv_connector_extra_config\['use_raiden_connector'\] "
                r"has been removed"
            ),
        ):
            connector_cls(cfg, role, _make_test_kv_cache_config())

        mock_raiden_sched_cls.assert_not_called()
        mock_raiden_worker_cls.assert_not_called()

    @patch(f"{_MOD}.TPURaidenConnectorWorker")
    @patch(f"{_MOD}.TPURaidenConnectorScheduler")
    def test_stage3_hybrid_wrapper_routes_request_finish_to_fa_group(
        self, mock_raiden_sched_cls, mock_raiden_worker_cls, raiden_pd_env
    ):
        cfg = _make_vllm_config(is_producer=True, pcp_size=8)
        cache_config = _make_stage3_hybrid_kv_cache_config(
            fa_group_index=2, num_speculative_blocks=3
        )

        connector = TPUConnector(cfg, KVConnectorRole.SCHEDULER, cache_config)
        request = MagicMock()
        block_ids = ([10], [20], [30, 31], [40])
        expected = (True, {"uuid": 7})
        mock_raiden_sched_cls.return_value.request_finished.return_value = expected

        assert connector.request_finished_all_groups(request, block_ids) == expected
        assert connector.get_block_ids_with_load_errors_group_index() == 2

        mock_raiden_sched_cls.return_value.request_finished.assert_called_once_with(
            request, [30, 31], mamba_block_ids=[[10], [20], [40]], group_block_ids=None
        )
        assert (
            mock_raiden_sched_cls.return_value._stage3_mamba_num_speculative_blocks == 3
        )
        mock_raiden_worker_cls.assert_not_called()

    @patch(f"{_MOD}.TPURaidenConnectorWorker")
    @patch(f"{_MOD}.TPURaidenConnectorScheduler")
    def test_stage3_worker_connector_finds_mamba_groups_under_the_wrapper(
        self, mock_raiden_sched_cls, mock_raiden_worker_cls, raiden_pd_env
    ):
        """A worker's config can hold each group's specs under
        `UniformTypeKVCacheSpecs`; the scheduler's never does."""
        cfg = _make_vllm_config(is_producer=True, pcp_size=8)
        bare = _make_stage3_hybrid_kv_cache_config(fa_group_index=2)
        cache_config = KVCacheConfig(
            num_blocks=0,
            kv_cache_tensors=[],
            kv_cache_groups=[
                uniform_type_group(group.layer_names, group.kv_cache_spec)
                for group in bare.kv_cache_groups
            ],
        )

        connector = TPUConnector(cfg, KVConnectorRole.WORKER, cache_config)

        assert connector._stage3_mamba_group_indices == [0, 1, 3]
        assert connector.get_block_ids_with_load_errors_group_index() == 2
        mock_raiden_sched_cls.assert_not_called()

    @patch(f"{_MOD}.TPURaidenConnectorWorker")
    @patch(f"{_MOD}.TPURaidenConnectorScheduler")
    def test_stage3_dsv4_admission_plans_every_attention_group(
        self, mock_raiden_sched_cls, mock_raiden_worker_cls, raiden_pd_env
    ):
        cfg = _make_vllm_config(is_producer=True)
        cache_config = _make_stage3_dsv4_kv_cache_config()
        raiden_pd_env(
            TPU_RAIDEN_DSV4_ADMISSION="1", TPU_RAIDEN_TRANSFER_PARALLELISM="1"
        )

        connector = TPUConnector(cfg, KVConnectorRole.SCHEDULER, cache_config)

        assert [
            group.cache_group_index for group in connector._stage3_transfer_groups
        ] == [0, 1, 2]
        assert connector.get_block_ids_with_load_errors_group_index() == 0
        assert (
            mock_raiden_sched_cls.return_value._stage3_transfer_groups
            is connector._stage3_transfer_groups
        )

        # Every attention group's pages reach the scheduler, in the
        # transfer plan's order.
        expected = (True, {"uuid": 11})
        mock_raiden_sched_cls.return_value.request_finished.return_value = expected
        request = MagicMock()
        assert (
            connector.request_finished_all_groups(request, ([1], [2], [3, 4]))
            == expected
        )

        mock_raiden_sched_cls.return_value.request_finished.assert_called_once_with(
            request, [1], mamba_block_ids=None, group_block_ids=[[1], [2], [3, 4]]
        )
        mock_raiden_worker_cls.assert_not_called()

    @patch(f"{_MOD}.TPURaidenConnectorWorker", wraps=TPURaidenConnectorWorker)
    @patch(f"{_MOD}.TPURaidenConnectorScheduler")
    def test_stage3_multi_group_without_dsv4_admission_is_rejected(
        self, mock_raiden_sched_cls, mock_raiden_worker_cls, raiden_pd_env
    ):
        """Only DSv4 admission lowers per-group spans. Any other multi-group
        model must fail rather than ship group 0's pages alone."""
        cfg = _make_vllm_config(is_producer=True)
        cache_config = _make_stage3_dsv4_kv_cache_config()
        raiden_pd_env(
            TPU_RAIDEN_DSV4_ADMISSION="1", TPU_RAIDEN_TRANSFER_PARALLELISM="1"
        )

        with (
            patch.object(
                TPURaidenConnectorWorker,
                "_uses_stage3_grouped_pages",
                return_value=False,
            ),
            pytest.raises(NotImplementedError, match="grouped pages"),
        ):
            TPUConnector(cfg, KVConnectorRole.SCHEDULER, cache_config)

        mock_raiden_sched_cls.assert_not_called()
        mock_raiden_worker_cls.assert_not_called()

    @patch(f"{_MOD}.TPURaidenConnectorWorker")
    @patch(f"{_MOD}.TPURaidenConnectorScheduler")
    def test_raiden_connector_registers_named_kv_caches(
        self, mock_sched_cls, mock_worker_cls, raiden_pd_env
    ):
        cfg = _make_vllm_config(pcp_size=4)
        connector = TPURaidenConnector(
            cfg, KVConnectorRole.WORKER, _make_test_kv_cache_config()
        )
        named = {"model.layers.0.self_attn": object()}

        connector.register_kv_caches(named)

        assert mock_worker_cls.return_value.named_kv_caches is named
        mock_sched_cls.assert_not_called()

    @pytest.mark.parametrize("connector_cls", [TPUConnector, TPURaidenConnector])
    @patch(f"{_MOD}.TPURaidenConnectorWorker")
    @patch(f"{_MOD}.TPURaidenConnectorScheduler")
    def test_request_finished_all_groups_routes_single_fa_group(
        self, mock_sched_cls, mock_worker_cls, connector_cls, raiden_pd_env
    ):
        """vLLM routes every SupportsHMA connector through
        request_finished_all_groups, forwarding the single FA group's block
        table to TPURaidenConnectorScheduler.request_finished."""
        cfg = _make_vllm_config(pcp_size=4)
        connector = connector_cls(
            cfg, KVConnectorRole.SCHEDULER, _make_test_kv_cache_config()
        )
        sched = mock_sched_cls.return_value
        req = MagicMock()

        connector.request_finished_all_groups(req, ([1, 2, 3],))
        sched.request_finished.assert_called_once_with(
            req, [1, 2, 3], mamba_block_ids=None, group_block_ids=None
        )
        sched.request_finished_all_groups.assert_not_called()


# ---------------------------------------------------------------------------
# TestTPURaidenConnectorScheduler — Raiden Stage-3 scheduler behavior
# ---------------------------------------------------------------------------


class TestTPURaidenConnectorScheduler:
    def setup_method(self):
        self.consumer = _make_raiden_scheduler(is_producer=False)
        self.producer = _make_raiden_scheduler(is_producer=True)

    def test_consumer_ignores_non_dict_params(self):
        req = MagicMock()
        req.request_id = "not-a-dict"
        req.kv_transfer_params = ["uuid", 42]

        self.consumer.on_new_request(req)

        assert req.kv_transfer_params is None

    def test_build_meta_drains_reqs_to_send_and_load(self):
        self.producer.reqs_to_send = {"r1": "m1"}  # type: ignore[dict-item]
        send_meta = self.producer.build_connector_meta()
        assert send_meta.reqs_to_send == {"r1": "m1"}
        assert len(self.producer.reqs_to_send) == 0

        self.consumer.reqs_to_load = {"r2": "m2"}  # type: ignore[dict-item]
        load_meta = self.consumer.build_connector_meta()
        assert load_meta.reqs_to_load == {"r2": "m2"}
        assert len(self.consumer.reqs_to_load) == 0

    @pytest.mark.parametrize("local_hit", [0, 16, 32])
    @pytest.mark.parametrize("inline", [False, True])
    @pytest.mark.parametrize("prefix_aware", [False, True])
    def test_stage3_prefill_is_consumed_once_across_preemption(
        self, local_hit, inline, prefix_aware
    ):
        from vllm.sampling_params import SamplingParams
        from vllm.v1.core.kv_cache_manager import KVCacheBlocks
        from vllm.v1.core.kv_cache_utils import KVCacheBlock
        from vllm.v1.request import Request

        req = Request("decode", [1] * 33, SamplingParams(max_tokens=128), None)
        req.kv_transfer_params = {
            "req_id": "prefill",
            "uuid": 42,
            "num_tokens": 32,
            "src_controller_address": "source.test:27000",
            "src_job_name": "prefill",
            "src_engine_id": "prefill-engine",
            "src_data_replica_idx": 0,
            "src_parallelism": 4,
            "dst_tp_size": 1,
            "dst_dcp_size": 1,
            "other_connector_data": {"key": "preserved"},
        }
        blocks = KVCacheBlocks(
            ([KVCacheBlock(101), KVCacheBlock(102)], [KVCacheBlock(201)])
        )
        consumer = self.consumer
        consumer._stage3_prefix_aware_load_enabled = prefix_aware
        consumer._stage3_mamba_group_indices = [1]
        with (
            patch(f"{_MOD}.dist_utils.get_raiden_inline_load", return_value=inline),
        ):
            # A cache query is not an admission: failed allocation may retry it.
            for _ in range(2):
                assert consumer.get_num_new_matched_tokens(req, local_hit) == (
                    32 - local_hit,
                    local_hit < 32 and not inline,
                )
            consumer.update_state_after_alloc(req, blocks, 32 - local_hit)
            first_loads = consumer.build_connector_meta().reqs_to_load
            if local_hit == 32 and not prefix_aware:
                # Without prefix-aware loads, a full local hit leaves the
                # producer registration to its TTL, but consumes remote intent.
                assert first_loads == {}
            else:
                first = first_loads["decode"]
                assert first.source_req_id == "prefill"
                assert first.release_only == (local_hit == 32)

            # Resuming a completed pull must not issue a release or another pull.
            req.num_computed_tokens = 32
            consumer.update_state_after_alloc(req, blocks, 0)
            assert consumer.build_connector_meta().reqs_to_load == {}
            req.append_output_token_ids([7, 8])
            for _ in range(2):
                req.status = RequestStatus.PREEMPTED
                req.num_computed_tokens = 0
                req.num_preemptions += 1
                # Recompute the prompt and generated tokens locally; the old
                # P registration and first receive notification are consumed.
                assert consumer.get_num_new_matched_tokens(req, 0) == (0, False)
                consumer.update_state_after_alloc(req, blocks, 0)
                assert consumer.build_connector_meta().reqs_to_load == {}
            assert req.kv_transfer_params["other_connector_data"] == {
                "key": "preserved"
            }

    def test_stage3_mamba_truncation_happens_at_admission(self):
        producer = _make_raiden_scheduler(is_producer=True)
        producer._stage3_mamba_group_indices = [1]
        req = MagicMock()
        req.request_id = "req-mamba-p"
        req.prompt_token_ids = list(range(33))
        req._all_token_ids = list(range(33))
        req.num_prompt_tokens = 33
        req.kv_transfer_params = {"do_remote_decode": True}

        producer.on_new_request(req)
        assert len(req.prompt_token_ids) == 32
        assert req.num_prompt_tokens == 32
        assert req.kv_transfer_params["_p_side_truncated"] is True
        # The dropped token seeds a prefill-only draft's boundary row.
        assert req.kv_transfer_params["_p_side_next_prompt_token_id"] == 32

        # Re-admission after preemption must not truncate again.
        producer.on_new_request(req)
        assert len(req.prompt_token_ids) == 32

        # The lookup path runs once the prefix-cache hit is fixed, so
        # it must leave the length alone.
        assert producer.get_num_new_matched_tokens(req, 0) == (0, False)
        assert len(req.prompt_token_ids) == 32

    def test_stage3_truncation_skipped_without_mamba_groups(self):
        producer = _make_raiden_scheduler(is_producer=True)
        req = MagicMock()
        req.request_id = "req-fa-p"
        req.prompt_token_ids = list(range(33))
        req._all_token_ids = list(range(33))
        req.num_prompt_tokens = 33
        req.kv_transfer_params = {"do_remote_decode": True}

        producer.on_new_request(req)

        assert len(req.prompt_token_ids) == 33
        assert "_p_side_truncated" not in req.kv_transfer_params

    @pytest.mark.parametrize(
        "status",
        [
            RequestStatus.RUNNING,
            RequestStatus.FINISHED_ABORTED,
            RequestStatus.FINISHED_IGNORED,
            RequestStatus.FINISHED_ERROR,
        ],
    )
    def test_stage3_unsuccessful_finish_returns_no_metadata(self, status):
        req = MagicMock()
        req.status = status
        delay, params = self.producer.request_finished(req, [1, 2])
        assert not delay
        assert params is None
        assert self.producer.build_connector_meta().reqs_to_send == {}

    @pytest.mark.parametrize(
        "status",
        [
            RequestStatus.FINISHED_LENGTH_CAPPED,
            RequestStatus.FINISHED_STOPPED,
        ],
    )
    def test_stage3_producer_transfers_committed_mamba_checkpoint(self, status):
        producer = _make_raiden_scheduler(is_producer=True, block_size=16, pcp_size=1)
        producer._stage3_mamba_group_indices = [1]
        producer._stage3_mamba_num_speculative_blocks = 3
        req = MagicMock()
        req.request_id = "mtp-producer"
        req.num_prompt_tokens = 17
        req.num_computed_tokens = 16
        req.status = status
        req.kv_transfer_params = None

        with (
            patch(
                f"{_MOD}.tpu_envs.TPU_RAIDEN_CONTROLLER_ADDRESS",
                "prefill-controller.test:27000",
                create=True,
            ),
            patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_JOB_NAME", "prefill", create=True),
            patch(
                f"{_MOD}.tpu_envs.TPU_RAIDEN_ENGINE_ID", "producer-engine", create=True
            ),
            patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_TRANSFER_PARALLELISM", 1, create=True),
            patch(f"{_MOD}.get_uuid", return_value=777),
            patch(f"{_MOD}.dist_utils.get_p2p_wait_pull_timeout", return_value=30.0),
        ):
            delay, _ = producer.request_finished(
                req,
                [100],
                mamba_block_ids=[[10, 11, 12, 13, 14]],
            )
            meta = producer.build_connector_meta()

        assert delay
        assert meta.reqs_to_send[req.request_id].mamba_state_block_ids == [11]

    @pytest.mark.parametrize(
        ("hybrid", "prompt_tokens", "expected_delay"),
        (
            (True, 1, False),
            (True, 2, True),
            (True, 3, True),
            (True, 2048, True),
            (False, 3, False),
            (False, 2048, False),
            (False, 2049, True),
        ),
    )
    def test_stage3_short_request_transfer_is_hybrid_only(
        self, hybrid, prompt_tokens, expected_delay
    ):
        producer = _make_raiden_scheduler(is_producer=True, block_size=768, pcp_size=8)
        producer.vllm_config.parallel_config.cp_kv_cache_interleave_size = 256
        consumer = _make_raiden_scheduler(block_size=4608)
        if hybrid:
            producer._stage3_mamba_group_indices = [1]
            consumer._stage3_mamba_group_indices = [1]
        req = SimpleNamespace(
            request_id="short",
            truncate_block_hashes=MagicMock(),
            prompt_token_ids=[0] * prompt_tokens,
            _all_token_ids=[0] * prompt_tokens,
            num_prompt_tokens=prompt_tokens,
            kv_transfer_params=None,
            status=RequestStatus.FINISHED_LENGTH_CAPPED,
        )
        with (
            patch(
                f"{_MOD}.tpu_envs.TPU_RAIDEN_CONTROLLER_ADDRESS",
                "prefill-controller.test:27000",
            ),
            patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_TRANSFER_PARALLELISM", 8),
            patch(f"{_MOD}.dist_utils.get_raiden_inline_load", return_value=False),
        ):
            producer.on_new_request(req)
            req.num_computed_tokens = req.num_prompt_tokens
            delay, params = producer.request_finished(
                req, [100], mamba_block_ids=[[17]] if hybrid else None
            )
            assert delay is expected_delay
            if not expected_delay:
                assert params == {}
                assert producer.build_connector_meta().reqs_to_send == {}
                return

            send = producer.build_connector_meta().reqs_to_send[req.request_id]
            assert send.num_tokens == params["num_tokens"] == prompt_tokens - 1
            assert send.local_block_ids == [100]
            assert send.mamba_state_block_ids == ([17] if hybrid else None)
            req.kv_transfer_params = params
            matched, is_async = consumer.get_num_new_matched_tokens(req, 0)
            assert (matched, is_async) == (prompt_tokens - 1, True)
            blocks = MagicMock()
            blocks.get_block_ids.return_value = ([200], [27])
            consumer.update_state_after_alloc(req, blocks, matched)
            load = consumer.build_connector_meta().reqs_to_load[req.request_id]
            assert load.num_tokens == prompt_tokens - 1
            assert load.local_block_ids == [200]
            assert load.mamba_state_block_ids == ([27] if hybrid else None)

    @pytest.mark.parametrize("num_computed_tokens", (65_023, 65_024))
    @pytest.mark.parametrize(
        "status",
        [
            RequestStatus.FINISHED_LENGTH_CAPPED,
            RequestStatus.FINISHED_STOPPED,
        ],
    )
    def test_v3_stage3_finish_keeps_partial_page_and_exact_token_count(
        self, num_computed_tokens, status
    ):
        producer = _make_raiden_scheduler(is_producer=True, block_size=4096, pcp_size=8)
        req = MagicMock()
        req.request_id = f"tail-{num_computed_tokens}"
        # num_computed_tokens is scheduler-owned transfer extent. It may be
        # prompt_tokens - 1 or the full prompt under the one-token prefill
        # proxy; the wire extent excludes the final prompt token either way.
        req.prompt_token_ids = [0] * 65_024
        req.num_prompt_tokens = 65_024
        req.num_computed_tokens = num_computed_tokens
        req.status = status
        # Under PCP8 each scheduler block represents 8 physical 4096-token
        # pages. Every PCP rank sees this same two-ID block-table prefix.
        block_ids = [100, 101]

        with (
            patch(
                f"{_MOD}.tpu_envs.TPU_RAIDEN_CONTROLLER_ADDRESS",
                "prefill-controller.test:27000",
                create=True,
            ),
            patch(
                f"{_MOD}.tpu_envs.TPU_RAIDEN_JOB_NAME",
                "custom-prefill-job",
                create=True,
            ),
            patch(
                f"{_MOD}.tpu_envs.TPU_RAIDEN_ENGINE_ID",
                "producer-engine-9",
                create=True,
            ),
            patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_TRANSFER_PARALLELISM", 8, create=True),
            patch(f"{_MOD}.get_uuid", return_value=777),
            patch(f"{_MOD}.dist_utils.get_p2p_wait_pull_timeout", return_value=30.0),
            patch(f"{_MOD}.time.time", return_value=1_700_000_000.0),
        ):
            delay, params = producer.request_finished(req, block_ids)
            first_meta = producer.build_connector_meta()
            duplicate_delay, duplicate_params = producer.request_finished(
                req, block_ids
            )
            duplicate_meta = producer.build_connector_meta()

        assert delay and duplicate_delay
        assert (
            params
            == duplicate_params
            == {
                "req_id": req.request_id,
                "uuid": 777,
                "num_tokens": 65_023,
                "src_controller_address": "prefill-controller.test:27000",
                "src_job_name": "custom-prefill-job",
                "src_engine_id": "producer-engine-9",
                "src_data_replica_idx": 0,
                "src_parallelism": 8,
                "dst_tp_size": 1,
                "dst_dcp_size": 1,
            }
        )
        assert "remote_block_ids" not in params
        assert first_meta.reqs_to_send[req.request_id].local_block_ids == (block_ids)
        assert first_meta.reqs_to_send[req.request_id].num_tokens == (65_023)
        assert (
            first_meta.reqs_to_send[req.request_id].expiration_time == 1_700_000_030.0
        )
        assert duplicate_meta.reqs_to_send == {}
        assert req.status == status

    @pytest.mark.parametrize("num_computed_tokens", [32_775, 32_768])
    def test_v3_stage3_finish_trims_blocks_past_the_transfer_prefix(
        self, num_computed_tokens
    ):
        """Blocks opened by tokens kept on the producer are trimmed."""
        producer = _make_raiden_scheduler(is_producer=True, block_size=4096, pcp_size=8)
        req = MagicMock()
        req.request_id = f"trim-{num_computed_tokens}"
        req.prompt_token_ids = [0] * 32_768
        req.num_prompt_tokens = 32_768
        req.num_computed_tokens = num_computed_tokens
        req.status = RequestStatus.FINISHED_LENGTH_CAPPED
        # Generation crossed the 32768-token scheduler block, so the producer
        # table carries a second ID that is outside the transfer prefix.
        block_ids = [100, 101]

        with (
            patch(
                f"{_MOD}.tpu_envs.TPU_RAIDEN_CONTROLLER_ADDRESS",
                "prefill-controller.test:27000",
                create=True,
            ),
            patch(f"{_MOD}.get_uuid", return_value=778),
            patch(f"{_MOD}.dist_utils.get_p2p_wait_pull_timeout", return_value=30.0),
        ):
            delay, params = producer.request_finished(req, block_ids)
            meta = producer.build_connector_meta()

        assert delay
        assert params["num_tokens"] == 32_767
        # Only the block covering the transferred prefix is published.
        assert list(meta.reqs_to_send[req.request_id].local_block_ids) == [100]

    def test_v3_stage3_finish_rejects_exceeding_max_transfer_tokens(self):
        """Tokens exceeding TPU_RAIDEN_MAX_TRANSFER_TOKENS must bypass transfer
        and free blocks.
        """
        producer = _make_raiden_scheduler(is_producer=True, block_size=4096, pcp_size=8)
        req = MagicMock()
        req.request_id = "too-long"
        req.prompt_token_ids = [0] * 10_000
        req.num_prompt_tokens = 10_000
        req.num_computed_tokens = 10_000
        req.status = RequestStatus.FINISHED_LENGTH_CAPPED
        block_ids = [100]

        with (
            patch(
                f"{_MOD}.tpu_envs.TPU_RAIDEN_CONTROLLER_ADDRESS",
                "prefill-controller.test:27000",
                create=True,
            ),
            patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_MAX_TRANSFER_TOKENS", 8192, create=True),
        ):
            delay, params = producer.request_finished(req, block_ids)
            meta = producer.build_connector_meta()

        assert not delay
        assert params == {}
        assert req.request_id not in meta.reqs_to_send

    def test_v3_stage3_finish_still_rejects_too_few_blocks(self):
        """Trimming the tail must not mask a genuinely short block table; the
        request skips the transfer rather than failing the engine."""
        producer = _make_raiden_scheduler(is_producer=True, block_size=4096, pcp_size=8)
        req = MagicMock()
        req.request_id = "short"
        req.prompt_token_ids = [0] * 65_536
        req.num_prompt_tokens = 65_536
        req.num_computed_tokens = 65_536
        req.status = RequestStatus.FINISHED_LENGTH_CAPPED
        # 65535 transferred tokens need 2 scheduler blocks; only one given.
        with (
            patch(
                f"{_MOD}.tpu_envs.TPU_RAIDEN_CONTROLLER_ADDRESS",
                "prefill-controller.test:27000",
                create=True,
            ),
        ):
            assert producer.request_finished(req, [100]) == (False, {})

        assert producer.reqs_to_send == {}
        assert not producer._stage3_finished_sends

    @pytest.mark.parametrize("interleave_size,transfers", [(256, False), (64, True)])
    def test_v3_stage3_finish_applies_the_pcp_interleave_minimum(
        self, interleave_size, transfers
    ):
        """A PCP producer skips transfers shorter than pcp * interleave."""
        cfg = _make_vllm_config(
            is_producer=True, block_size=16, pcp_size=8, interleave_size=interleave_size
        )
        producer = TPURaidenConnectorScheduler(cfg)
        req = MagicMock()
        req.request_id = f"interleave-{interleave_size}"
        req.kv_transfer_params = None
        req.prompt_token_ids = [0] * 1025
        req.num_prompt_tokens = 1025
        req.num_computed_tokens = 1025
        req.status = RequestStatus.FINISHED_LENGTH_CAPPED
        # 1024 transferred tokens fill 8 scheduler blocks of 16 * 8 tokens.
        block_ids = list(range(100, 108))
        with (
            patch(
                f"{_MOD}.tpu_envs.TPU_RAIDEN_CONTROLLER_ADDRESS",
                "prefill-controller.test:27000",
                create=True,
            ),
            patch(
                f"{_MOD}.tpu_envs.TPU_RAIDEN_ENGINE_ID",
                "producer-engine-9",
                create=True,
            ),
            patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_TRANSFER_PARALLELISM", 8, create=True),
            patch(f"{_MOD}.get_uuid", return_value=777),
        ):
            delay, params = producer.request_finished(req, block_ids)
        if transfers:
            assert delay is True
            assert params["num_tokens"] == 1024
        else:
            assert (delay, params) == (False, {})

    @pytest.mark.parametrize(
        "status",
        [
            RequestStatus.FINISHED_LENGTH_CAPPED,
            RequestStatus.FINISHED_STOPPED,
        ],
    )
    @pytest.mark.parametrize("hybrid", [False, True])
    @pytest.mark.parametrize("prompt_tokens", [1, 2, 65, 2048, 2049, 8192])
    def test_stage3_short_hybrid_pcp16tp2_metadata(self, status, hybrid, prompt_tokens):
        producer = _make_raiden_scheduler(
            is_producer=True, block_size=384, pcp_size=16, tp_size=2
        )
        producer.vllm_config.parallel_config.cp_kv_cache_interleave_size = 128
        producer.vllm_config.kv_transfer_config.kv_connector_extra_config = {
            "destination_decode_context_parallel_size": 8,
        }
        producer._stage3_mamba_group_indices = [1] if hybrid else []
        req = SimpleNamespace(
            request_id="short-hybrid",
            num_prompt_tokens=prompt_tokens,
            num_computed_tokens=prompt_tokens,
            status=status,
            kv_transfer_params=None,
        )
        num_tokens = prompt_tokens - 1
        block_ids = list(range(100, 100 + (num_tokens + 6143) // 6144))
        with (
            patch(f"{_MOD}._use_raiden_glm_admission", return_value=False),
            patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_CONTROLLER_ADDRESS", "p:27000"),
            patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_ENGINE_ID", "producer"),
            patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_TRANSFER_PARALLELISM", 32),
            patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_MAX_TRANSFER_TOKENS", None),
            patch(f"{_MOD}._raiden_dst_shards", return_value=32),
        ):
            delay, params = producer.request_finished(
                req, block_ids, mamba_block_ids=[[200]] if hybrid else None
            )
        if num_tokens > 0 and (hybrid or num_tokens >= 2048):
            assert delay
            assert params["num_tokens"] == num_tokens
            assert params["dst_tp_size"] == 32
            assert params["dst_dcp_size"] == 8
            send = producer.reqs_to_send[req.request_id]
            assert send.local_block_ids == block_ids
            assert send.mamba_state_block_ids == ([200] if hybrid else None)
        else:
            assert (delay, params) == (False, {})
            assert not producer.reqs_to_send

    def test_v3_stage3_finish_dedup_refuses_unsafe_inflight_eviction(self):
        producer = _make_raiden_scheduler(is_producer=True, block_size=4096, pcp_size=8)
        requests = []
        for index in range(3):
            req = MagicMock()
            req.request_id = f"bounded-{index}"
            req.num_prompt_tokens = 32_769
            req.num_computed_tokens = 32_768
            req.status = RequestStatus.FINISHED_LENGTH_CAPPED
            requests.append(req)

        with (
            patch(
                f"{_MOD}.tpu_envs.TPU_RAIDEN_CONTROLLER_ADDRESS",
                "prefill-controller.test:27000",
                create=True,
            ),
            patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_JOB_NAME", "prefill", create=True),
            patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_ENGINE_ID", "0", create=True),
            patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_TRANSFER_PARALLELISM", 8, create=True),
            patch(f"{_MOD}.get_uuid", side_effect=(11, 12, 13)),
            patch(f"{_MOD}.dist_utils.get_p2p_wait_pull_timeout", return_value=30.0),
            patch(f"{_MOD}._STAGE3_FINISH_DEDUP_LIMIT", 2),
        ):
            producer.request_finished(requests[0], [0])
            producer.request_finished(requests[1], [0])
            assert producer.request_finished(requests[2], [0]) == (False, {})
            assert "bounded-2" not in producer.reqs_to_send
            producer.update_connector_output(
                SimpleNamespace(finished_sending={"bounded-0"})
            )
            producer.request_finished(requests[2], [0])

        assert list(producer._stage3_finished_sends) == ["bounded-1", "bounded-2"]

    @pytest.mark.parametrize("num_computed_tokens", (32_768, 32_769))
    def test_stage3_finish_trims_last_token_only_scheduler_block(
        self, num_computed_tokens
    ):
        producer = _make_raiden_scheduler(is_producer=True, block_size=4096, pcp_size=8)
        req = MagicMock()
        req.request_id = "boundary-tail"
        req.num_prompt_tokens = 32_769
        req.num_computed_tokens = num_computed_tokens
        req.status = RequestStatus.FINISHED_LENGTH_CAPPED

        with (
            patch(
                f"{_MOD}.tpu_envs.TPU_RAIDEN_CONTROLLER_ADDRESS",
                "prefill-controller.test:27000",
                create=True,
            ),
            patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_TRANSFER_PARALLELISM", 8, create=True),
            patch(f"{_MOD}.get_uuid", return_value=778),
            patch(f"{_MOD}.dist_utils.get_p2p_wait_pull_timeout", return_value=30.0),
        ):
            delay, params = producer.request_finished(req, [100, 101])
            meta = producer.build_connector_meta()

        assert delay
        assert params["num_tokens"] == 32_768
        assert meta.reqs_to_send["boundary-tail"].local_block_ids == [100]
        assert meta.reqs_to_send["boundary-tail"].num_tokens == 32_768

    def test_stage3_completion_aggregation_is_role_aware(self):
        producer = _make_raiden_scheduler(is_producer=True, pcp_size=8)
        consumer = _make_raiden_scheduler(is_producer=False, pcp_size=1)

        assert producer.get_finished_count() == 8
        assert consumer.get_finished_count() == 1

    @pytest.mark.parametrize("pcp,tp", [(4, 2), (16, 2), (8, 1), (1, 1)])
    def test_pcp_tp_completion_requires_every_producer_worker(self, pcp, tp):
        producer = _make_raiden_scheduler(is_producer=True, pcp_size=pcp, tp_size=tp)
        consumer = _make_raiden_scheduler(
            is_producer=False, pcp_size=1, tp_size=pcp * tp
        )
        assert producer.get_finished_count() == pcp * tp
        assert consumer.get_finished_count() == pcp * tp

    def test_v4_stage3_consumer_uses_declared_transfer_extent(self):
        consumer = _make_raiden_scheduler(is_producer=False, block_size=1024)
        req = MagicMock()
        req.request_id = "tail-load"
        req.num_prompt_tokens = 65_024
        req.prompt_token_ids = [0] * 65_024
        req.kv_transfer_params = {
            "req_id": "tail-load",
            "uuid": 991,
            "num_tokens": 65_023,
            "src_controller_address": "prefill-controller.test:27000",
            "src_job_name": "nondefault-prefill",
            "src_engine_id": "producer-engine",
            "src_data_replica_idx": 0,
            "src_parallelism": 8,
            "dst_tp_size": 1,
            "dst_dcp_size": 1,
        }
        blocks = MagicMock()
        blocks.get_block_ids.return_value = (list(range(200, 264)),)

        with (
            patch(f"{_MOD}.dist_utils.get_raiden_inline_load", return_value=False),
        ):
            matched, is_async = consumer.get_num_new_matched_tokens(req, 0)
            consumer.update_state_after_alloc(req, blocks, matched)

        assert matched == 65_023
        assert is_async
        load = consumer.reqs_to_load["tail-load"]
        assert load.num_tokens == 65_023
        assert load.local_block_ids == list(range(200, 264))
        assert load.src_job_name == "nondefault-prefill"
        assert load.src_engine_id == "producer-engine"
        assert not hasattr(load, "remote_block_ids")

    def test_stage3_consumer_writes_committed_mamba_checkpoint(self):
        consumer = _make_raiden_scheduler(is_producer=False, block_size=16)
        consumer._stage3_fa_group_index = 0
        consumer._stage3_mamba_group_indices = [1]
        consumer._stage3_mamba_num_speculative_blocks = 3
        req = MagicMock()
        req.request_id = "mtp-consumer"
        req.num_prompt_tokens = 17
        req.kv_transfer_params = {
            "req_id": "mtp-producer",
            "uuid": 991,
            "num_tokens": 16,
            "src_controller_address": "prefill-controller.test:27000",
            "src_job_name": "prefill",
            "src_engine_id": "producer-engine",
            "src_data_replica_idx": 0,
            "src_parallelism": 1,
            "dst_tp_size": 1,
            "dst_dcp_size": 1,
        }
        blocks = MagicMock()
        blocks.get_block_ids.return_value = ([200], [10, 11, 12, 13, 14])

        consumer.update_state_after_alloc(req, blocks, 16)

        load = consumer.reqs_to_load[req.request_id]
        assert load.mamba_state_block_ids == [11]

    @pytest.mark.parametrize("hybrid", [False, True])
    def test_stage3_consumer_prefix_hit_pulls_suffix_pages_only(self, hybrid):
        req = MagicMock()
        req.request_id = "suffix-load"
        req.num_prompt_tokens = 4096
        req.num_computed_tokens = 0
        req.prompt_token_ids = [0] * 4096
        req.kv_transfer_params = {
            "req_id": "suffix-load-src",
            "uuid": 993,
            "num_tokens": 4095,
            "src_controller_address": "prefill-controller.test:27000",
            "src_job_name": "prefill",
            "src_engine_id": "producer-engine",
            "src_data_replica_idx": 0,
            "src_parallelism": 8,
            "dst_tp_size": 1,
            "dst_dcp_size": 1,
        }
        blocks = MagicMock()
        blocks.get_block_ids.return_value = ([50, 51, 52, 53],)
        if hybrid:
            blocks.get_block_ids.return_value = ([50, 51, 52, 53], [10, 11, 12, 13, 14])

        with (
            patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_PREFIX_AWARE_LOAD", True, create=True),
            patch(f"{_MOD}._prefix_aware_load_supported", return_value=True),
            patch(f"{_MOD}.dist_utils.get_raiden_inline_load", return_value=False),
        ):
            consumer = _make_raiden_scheduler(
                is_producer=False, block_size=1024, enable_prefix_caching=True
            )
            if hybrid:
                consumer._stage3_mamba_group_indices = [1]
                consumer._stage3_mamba_num_speculative_blocks = 3
            matched, is_async = consumer.get_num_new_matched_tokens(req, 2048)
            consumer.update_state_after_alloc(req, blocks, matched)

        assert matched == 2047
        assert is_async
        load = consumer.reqs_to_load["suffix-load"]
        assert load.skip_tokens == 2048
        assert load.local_block_ids == [52, 53]
        assert load.num_tokens == 4095
        assert not load.release_only
        assert load.mamba_state_block_ids == ([11] if hybrid else None)

    @pytest.mark.parametrize(("requested", "supported"), ((False, True), (True, False)))
    def test_stage3_consumer_partial_hit_without_feature_pulls_full_payload(
        self, requested, supported
    ):
        """Feature off: legacy full pull into every page, no release."""
        req = MagicMock()
        req.request_id = "legacy-partial-hit"
        req.num_prompt_tokens = 4096
        req.num_computed_tokens = 0
        req.prompt_token_ids = [0] * 4096
        req.kv_transfer_params = {
            "req_id": "legacy-partial-hit-src",
            "uuid": 994,
            "num_tokens": 4095,
            "src_controller_address": "prefill-controller.test:27000",
            "src_job_name": "prefill",
            "src_engine_id": "producer-engine",
            "src_data_replica_idx": 0,
            "src_parallelism": 8,
            "dst_tp_size": 1,
            "dst_dcp_size": 1,
        }
        blocks = MagicMock()
        blocks.get_block_ids.return_value = ([50, 51, 52, 53],)

        with (
            patch(
                f"{_MOD}.tpu_envs.TPU_RAIDEN_PREFIX_AWARE_LOAD", requested, create=True
            ),
            patch(f"{_MOD}._prefix_aware_load_supported", return_value=supported),
            patch(f"{_MOD}.dist_utils.get_raiden_inline_load", return_value=False),
        ):
            consumer = _make_raiden_scheduler(
                is_producer=False, block_size=1024, enable_prefix_caching=True
            )
            matched, is_async = consumer.get_num_new_matched_tokens(req, 2048)
            consumer.update_state_after_alloc(req, blocks, matched)

        assert matched == 2047
        assert is_async
        load = consumer.reqs_to_load[req.request_id]
        assert not load.release_only
        assert load.skip_tokens == 0
        assert load.local_block_ids == [50, 51, 52, 53]
        assert load.num_tokens == 4095
        assert load.source_req_id == "legacy-partial-hit-src"

    @staticmethod
    def _full_hit_request():
        req = MagicMock()
        req.request_id = "full-hit"
        req.num_prompt_tokens = 2048
        req.num_computed_tokens = 0
        req.prompt_token_ids = [0] * 2048
        req.kv_transfer_params = {
            "req_id": "full-hit-src",
            "uuid": 995,
            "num_tokens": 2047,
            "src_controller_address": "prefill-controller.test:27000",
            "src_job_name": "prefill",
            "src_engine_id": "producer-engine",
            "src_data_replica_idx": 0,
            "src_parallelism": 8,
            "dst_tp_size": 1,
            "dst_dcp_size": 1,
        }
        return req

    def test_stage3_consumer_full_hit_enqueues_release_only(self):
        req = self._full_hit_request()
        blocks = MagicMock()

        with (
            patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_PREFIX_AWARE_LOAD", True, create=True),
            patch(f"{_MOD}._prefix_aware_load_supported", return_value=True),
        ):
            consumer = _make_raiden_scheduler(
                is_producer=False, block_size=1024, enable_prefix_caching=True
            )
            matched, is_async = consumer.get_num_new_matched_tokens(req, 2048)
            consumer.update_state_after_alloc(req, blocks, matched)

        assert matched == 0
        assert not is_async
        load = consumer.reqs_to_load["full-hit"]
        assert load.release_only
        assert load.local_block_ids == []
        assert load.uuid == 995
        assert load.source_req_id == "full-hit-src"

    @pytest.mark.parametrize(("requested", "supported"), ((False, True), (True, False)))
    def test_stage3_consumer_full_hit_without_feature_emits_no_release(
        self, requested, supported
    ):
        """Feature off: a full hit leaves the registration to the TTL."""
        req = self._full_hit_request()
        blocks = MagicMock()

        with (
            patch(
                f"{_MOD}.tpu_envs.TPU_RAIDEN_PREFIX_AWARE_LOAD", requested, create=True
            ),
            patch(f"{_MOD}._prefix_aware_load_supported", return_value=supported),
        ):
            consumer = _make_raiden_scheduler(
                is_producer=False, block_size=1024, enable_prefix_caching=True
            )
            matched, is_async = consumer.get_num_new_matched_tokens(req, 2048)
            consumer.update_state_after_alloc(req, blocks, matched)

        assert matched == 0
        assert not is_async
        assert consumer.reqs_to_load == {}
        blocks.get_block_ids.assert_not_called()

    def test_stage3_consumer_post_load_resume_does_not_release(self):
        req = MagicMock()
        req.request_id = "resumed"
        # The async-load completion set num_computed_tokens before this
        # re-admission; a release here would spuriously cancel the claimed
        # producer registration on every resumed request.
        req.num_computed_tokens = 2047
        req.num_prompt_tokens = 2048
        req.kv_transfer_params = {
            "req_id": "resumed-src",
            "uuid": 996,
            "num_tokens": 2047,
            "src_controller_address": "prefill-controller.test:27000",
            "src_job_name": "prefill",
            "src_engine_id": "producer-engine",
            "src_data_replica_idx": 0,
            "src_parallelism": 8,
            "dst_tp_size": 1,
            "dst_dcp_size": 1,
        }
        blocks = MagicMock()

        with (
            patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_PREFIX_AWARE_LOAD", True, create=True),
            patch(f"{_MOD}._prefix_aware_load_supported", return_value=True),
        ):
            consumer = _make_raiden_scheduler(
                is_producer=False, block_size=1024, enable_prefix_caching=True
            )
            consumer.update_state_after_alloc(req, blocks, 0)

        assert consumer.reqs_to_load == {}

    def test_stage3_consumer_preserves_distinct_source_request_id(self):
        consumer = _make_raiden_scheduler(is_producer=False, block_size=1024)
        req = MagicMock()
        req.request_id = "proxy-id-decode5678"
        req.num_prompt_tokens = 1537
        req.kv_transfer_params = {
            "req_id": "proxy-id-prefill1234",
            "uuid": 992,
            "num_tokens": 1536,
            "src_controller_address": "prefill-controller.test:27000",
            "src_job_name": "prefill",
            "src_engine_id": "producer-engine",
            "src_data_replica_idx": 0,
            "src_parallelism": 8,
            "dst_tp_size": 1,
            "dst_dcp_size": 1,
        }
        blocks = MagicMock()
        blocks.get_block_ids.return_value = ([200, 201],)

        consumer.update_state_after_alloc(req, blocks, 1536)

        load = consumer.reqs_to_load["proxy-id-decode5678"]
        assert load.source_req_id == "proxy-id-prefill1234"
        assert load.local_block_ids == [200, 201]

    # ---- untrusted kv_transfer_params ----------------------------------------

    _VALID_STAGE3_PARAMS = {
        "req_id": "wire-src",
        "uuid": 997,
        "num_tokens": 2047,
        "src_controller_address": "prefill-controller.test:27000",
        "src_job_name": "prefill",
        "src_engine_id": "producer-engine",
        "src_data_replica_idx": 0,
        "src_parallelism": 8,
        "dst_tp_size": 1,
        "dst_dcp_size": 1,
    }

    @classmethod
    def _stage3_request(cls, request_id="wire-dst", **overrides):
        req = MagicMock()
        req.request_id = request_id
        req.num_computed_tokens = 0
        req.num_prompt_tokens = 2048
        req.prompt_token_ids = [0] * 2048
        req.status = RequestStatus.RUNNING
        req.kv_transfer_params = _with_overrides(cls._VALID_STAGE3_PARAMS, overrides)
        return req

    @pytest.mark.parametrize(
        ("overrides", "releases"),
        [
            ({"num_tokens": "abc"}, True),
            ({"num_tokens": _MISSING}, True),
            ({"num_tokens": 0}, True),
            ({"num_tokens": -5}, True),
            ({"num_tokens": 2049}, True),
            ({"num_tokens": 3.5}, True),
            ({"num_tokens": True}, True),
            ({"src_job_name": _MISSING}, True),
            ({"src_engine_id": "  "}, True),
            ({"src_data_replica_idx": -1}, True),
            ({"src_parallelism": "eight"}, True),
            ({"remote_host": "1.2.3.4"}, True),
            ({"uuid": _MISSING}, False),
            ({"uuid": "abc"}, False),
            ({"uuid": 0}, False),
            ({"req_id": ""}, False),
            ({"req_id": 7}, False),
            ({"src_controller_address": _MISSING}, False),
        ],
    )
    def test_stage3_consumer_rejects_malformed_params_at_admission(
        self, overrides, releases
    ):
        req = self._stage3_request(**overrides)
        blocks = MagicMock()
        blocks.get_block_ids.return_value = ([50, 51],)

        with (
            patch(f"{_MOD}.dist_utils.get_raiden_inline_load", return_value=False),
        ):
            consumer = _make_raiden_scheduler(is_producer=False, block_size=1024)
            consumer.on_new_request(req)
            assert consumer.get_num_new_matched_tokens(req, 0) == (0, False)
            consumer.update_state_after_alloc(req, blocks, 0)
            consumer.update_state_after_alloc(req, blocks, 2047)
            consumer.request_finished(req, [50, 51])

        assert req.kv_transfer_params[_KV_PARAMS_REJECTED]
        if releases:
            load = consumer.reqs_to_load.pop("wire-dst")
            assert load.release_only
            assert not load.report_completion
            assert load.source_req_id == "wire-src"
            assert load.uuid == 997
        assert consumer.reqs_to_load == {}
        assert consumer._stage3_active_source_req_ids == {}

    @pytest.mark.parametrize(("src_parallelism", "rejected"), [(1, False), (8, True)])
    def test_stage3_dsv4_consumer_requires_one_source_unit(
        self, raiden_pd_env, src_parallelism, rejected
    ):
        raiden_pd_env(TPU_RAIDEN_DSV4_ADMISSION="1")
        req = self._stage3_request(src_parallelism=src_parallelism)
        consumer = _make_raiden_scheduler(is_producer=False, block_size=1024)

        reason = consumer._validate_load_params(req, req.kv_transfer_params)

        if rejected:
            assert reason is not None
            assert "requires src_parallelism=1, got 8" in reason
        else:
            assert reason is None

    def test_stage3_consumer_normalizes_numeric_strings(self):
        req = self._stage3_request(
            uuid="997", num_tokens="2047", src_data_replica_idx="0"
        )
        blocks = MagicMock()
        blocks.get_block_ids.return_value = ([50, 51],)

        with (
            patch(f"{_MOD}.dist_utils.get_raiden_inline_load", return_value=False),
        ):
            consumer = _make_raiden_scheduler(is_producer=False, block_size=1024)
            consumer.on_new_request(req)
            matched, is_async = consumer.get_num_new_matched_tokens(req, 0)
            consumer.update_state_after_alloc(req, blocks, matched)

        assert (matched, is_async) == (2047, True)
        load = consumer.reqs_to_load["wire-dst"]
        assert (load.uuid, load.num_tokens, load.src_data_replica_idx) == (997, 2047, 0)
        assert not load.fail_only

    def test_stage3_consumer_rejects_a_second_request_for_one_source(self):
        first = self._stage3_request("dst-a")
        second = self._stage3_request("dst-b")
        third = self._stage3_request("dst-c")

        consumer = _make_raiden_scheduler(is_producer=False, block_size=1024)
        consumer.on_new_request(first)
        consumer.on_new_request(second)
        assert second.kv_transfer_params[_KV_PARAMS_REJECTED]
        # Releasing would cancel the registration dst-a is about to pull.
        assert consumer.reqs_to_load == {}

        first.status = RequestStatus.FINISHED_STOPPED
        first.kv_transfer_params["_remote_kv_processed"] = True
        consumer.request_finished(first, [])
        consumer.on_new_request(third)

        assert third.kv_transfer_params[_KV_PARAMS_ADMITTED]
        assert consumer._stage3_active_source_req_ids == {"wire-src": "dst-c"}

    def test_stage3_consumer_page_mismatch_fails_only_that_load(self):
        req = self._stage3_request()
        blocks = MagicMock()
        # 2047 tokens need two 1024-token pages; only one was allocated.
        blocks.get_block_ids.return_value = ([50],)

        consumer = _make_raiden_scheduler(is_producer=False, block_size=1024)
        consumer.on_new_request(req)
        consumer.update_state_after_alloc(req, blocks, 2047)

        load = consumer.reqs_to_load["wire-dst"]
        assert load.fail_only
        assert load.local_block_ids == [50]
        assert load.source_req_id == "wire-src"
        assert req.kv_transfer_params["_remote_kv_processed"]

    def test_stage3_consumer_abort_with_malformed_params_does_not_raise(self):
        req = MagicMock()
        req.request_id = "aborted"
        req.status = RequestStatus.FINISHED_ABORTED
        req.kv_transfer_params = {"req_id": "src", "uuid": "abc"}

        consumer = _make_raiden_scheduler(is_producer=False, block_size=1024)
        assert consumer.request_finished(req, []) == (False, None)

        assert consumer.reqs_to_load == {}


class _FakeRaidenEngine:
    def __init__(self):
        self.calls = []
        self.poll_results = [(["sent"], ["recv"], [])]

    def poll_stats(self):
        self.calls.append(("poll_stats",))
        if self.poll_results:
            return self.poll_results.pop(0)
        return [], [], []

    def cancel(self, uuid):
        self.calls.append(("cancel", int(uuid)))
        return True


class _FakeAdmissionRaidenEngine:
    def __init__(
        self, *, transfer_address="10.20.0.1:24001", listener_address="10.20.0.1:24002"
    ):
        self.registered_pools = []
        self.transfer_address = transfer_address
        self.listener_address = listener_address

    def register_pools(self, pools, **kwargs):
        self.registered_pools = list(pools)
        # Bounded host staging kwargs (RESHARD_BOUNDED_STAGING_DESIGN.md).
        self.register_pools_kwargs = dict(kwargs)
        storage_indices = {pool["storage_index"] for pool in self.registered_pools}
        return {
            "admitted": True,
            "pools": len(self.registered_pools),
            "storages": len(storage_indices),
            "host_staging": {
                "mode": "bounded" if kwargs.get("staging_leases") else "full",
                "leases": kwargs.get("staging_leases", 0),
            },
        }


class _FakeRaidenControllerFacade:
    def __init__(self):
        self.register_work_unit_calls = []
        self.register_request_blocks_calls = []
        self.release_request_blocks_calls = []
        self.complete_request_blocks_calls = []
        self.cancel_request_blocks_calls = []
        self.start_transfer_calls = []
        self.start_transfer_result = True
        self.cancel_request_blocks_result = True
        # (req_id, uuid) -> GetRequestBlockStatusResponse.Status; keys not
        # listed read as registered (2).
        self.request_block_statuses = {}
        self.get_request_block_status_calls = []

    def get_request_block_status(self, keys):
        self.get_request_block_status_calls.append(list(keys))
        return [self.request_block_statuses.get(tuple(key), 2) for key in keys]

    def register_work_unit(self, **kwargs):
        self.register_work_unit_calls.append(kwargs)

    def register_request_blocks(self, **kwargs):
        self.register_request_blocks_calls.append(kwargs)

    def release_request_blocks(self, **kwargs):
        self.release_request_blocks_calls.append(kwargs)

    def complete_request_blocks(self, **kwargs):
        self.complete_request_blocks_calls.append(kwargs)

    def cancel_request_blocks_if_unclaimed(self, **kwargs):
        self.cancel_request_blocks_calls.append(kwargs)
        return self.cancel_request_blocks_result

    def start_transfer(self, **kwargs):
        self.start_transfer_calls.append(kwargs)
        return self.start_transfer_result


def _flush_stage3_submits(worker):
    """Waits until every queued Stage-3 submission has posted its outcome.

    Coordination RPCs run on background submit workers; joining the task
    queue fences the outcome mailbox so the next poll drains it
    deterministically.
    """
    worker._stage3_submit_queue.join()


def _seed_stateful_stage3_producer(worker, facade, *, req_id="stateful", uuid=123):
    """Registers one tiny conv/SSM sibling pair plus its scheduler base."""
    from vllm_torchtpu.distributed.kv_transfer.raiden.pool_manifest import (  # noqa: E501
        BINDING_ALIASED_RAW,
        PoolEntry,
        PoolManifest,
        RegionSpec,
    )

    worker._raiden_manifest = PoolManifest(
        binding=BINDING_ALIASED_RAW,
        storages=[],
        pools=[
            PoolEntry(
                "gdn.conv.g0",
                "linear.0",
                0,
                64,
                4096,
                32,
                (
                    RegionSpec("gdn_conv_q", 0, 32, 4, 3, 2),
                    RegionSpec("gdn_conv_k", 8, 32, 4, 3, 2),
                    RegionSpec("gdn_conv_v", 16, 32, 4, 3, 4),
                ),
                "bfloat16",
            ),
            PoolEntry(
                "gdn.ssm.g0",
                "linear.0",
                0,
                0,
                4096,
                32,
                (RegionSpec("gdn_ssm", 0, 16, 16, 4),),
                "float32",
            ),
        ],
    )
    worker._stage3_state_group_count = 1
    worker._stage3_register_state_blocks(facade, req_id, uuid, 0, [17])
    worker._stage3_registered_sends[req_id] = _Stage3RegisteredSend(
        uuid=uuid,
        local_block_ids=(11,),
        num_tokens=1,
        expiration_time=1e20,
    )
    return {
        call["req_id"]: call["uuid"] for call in facade.register_request_blocks_calls
    }


def _synthetic_qwen35_materialization(*, tp_size: int, pcp_size: int = 1):
    """Builds the 15-FA/45-GDN Qwen3.5 live-cache shape at tiny scale."""
    key_heads = 16 // tp_size // pcp_size
    value_heads = 32 // tp_size // pcp_size
    conv_dim = 2 * key_heads * 2 + value_heads * 2
    fa_kv_heads = max(2 // tp_size, 1)

    fa_layers = tuple(range(3, 60, 4))
    named = {}
    for idx in range(60):
        if idx in fa_layers:
            named[f"model.layers.{idx}.self_attn.attn"] = torch.empty(
                (4, 8, 1, 4, 4), dtype=torch.uint8
            )
        else:
            named[f"model.layers.{idx}.linear_attn"] = (
                torch.empty((4, 3, conv_dim), dtype=torch.bfloat16),
                torch.empty((4, value_heads, 2, 2), dtype=torch.float32),
            )

    fa_names = [name for name in named if "self_attn" in name]
    gdn_names = [name for name in named if "linear_attn" in name]
    groups = (
        SimpleNamespace(
            layer_names=tuple(fa_names),
            kv_cache_spec=SimpleNamespace(
                block_size=8, num_kv_heads=fa_kv_heads, head_size=4
            ),
        ),
        SimpleNamespace(
            layer_names=tuple(gdn_names[:15]), kv_cache_spec=SimpleNamespace()
        ),
        SimpleNamespace(
            layer_names=tuple(gdn_names[15:30]), kv_cache_spec=SimpleNamespace()
        ),
        SimpleNamespace(
            layer_names=tuple(gdn_names[30:]), kv_cache_spec=SimpleNamespace()
        ),
    )
    return named, groups


def _synthetic_qwen35_unified_pool_materialization(*, tp_size: int, pcp_size: int = 1):
    """PR #106 materialization: 105 logical caches over 15 raw pools."""
    key_heads = 16 // tp_size // pcp_size
    value_heads = 32 // tp_size // pcp_size
    conv_dim = 2 * key_heads * 2 + value_heads * 2
    fa_kv_heads = max(2 // tp_size, 1)
    manager_page_bytes = 4096
    manager_block_tokens = 256

    fa_layers = tuple(range(3, 60, 4))
    fa_names = [f"model.layers.{idx}.self_attn.attn" for idx in fa_layers]
    gdn_names = [
        f"model.layers.{idx}.linear_attn" for idx in range(60) if idx not in fa_layers
    ]
    raw_tensors = [
        torch.empty((4, manager_block_tokens, 1, 4, 4), dtype=torch.uint8)
        for _ in fa_names
    ]
    named = {}
    for pool_index, pool in enumerate(raw_tensors):
        named[fa_names[pool_index]] = pool
        for group_ordinal in range(3):
            gdn_name = gdn_names[group_ordinal * len(fa_names) + pool_index]
            named[gdn_name] = [pool]

    fa_spec = FullAttentionSpec(
        block_size=manager_block_tokens,
        num_kv_heads=fa_kv_heads,
        head_size=4,
        dtype=torch.uint8,
        page_size_padded=manager_page_bytes,
    )
    mamba_specs = [
        MambaSpec(
            block_size=manager_block_tokens,
            shapes=((3, conv_dim), (value_heads, 2, 2)),
            dtypes=(torch.bfloat16, torch.float32),
            page_size_padded=manager_page_bytes,
        )
        for _ in range(3)
    ]
    groups = (
        KVCacheGroupSpec(layer_names=fa_names, kv_cache_spec=fa_spec),
        *(
            KVCacheGroupSpec(
                layer_names=gdn_names[
                    index * len(fa_names) : (index + 1) * len(fa_names)
                ],
                kv_cache_spec=mamba_specs[index],
            )
            for index in range(3)
        ),
    )
    return named, groups, raw_tensors


class TestTPURaidenConnectorWorker:
    def test_pcp_tp1_transfer_rank_is_the_pcp_rank(self):
        """At tp_size == 1 the transfer rank is the PCP rank.

        This case used to assert the opposite -- that the rank came from
        `get_pcp_cache_rank`, the device-id readback #554 added -- and was
        named for it. That readback existed because Torchtpu built the kernel
        DeviceAssignment from device enumeration rather than from the mesh, so
        the chunk a worker's kernels computed was not its PCP rank.
        google-pytorch/torch_tpu#3522 removed the enumeration, the readback
        went with it, and `_local_raiden_transfer_rank` now reads the PCP rank
        directly. Measured, not assumed: with the mesh built from the process
        group, a rank's compiled partition index equals its rank in that group
        even for a non-contiguous group (ring_probe.py, split [0,2,4,6],
        8/8 match).
        """
        worker = _make_raiden_worker(tp_size=1, pcp_size=8)
        with patch("vllm_torchtpu.distributed.pcp.get_pcp_rank", return_value=1):
            assert worker._local_raiden_transfer_rank() == 1

    @pytest.mark.parametrize(
        "pcp,tp,k,v",
        [
            (4, 2, 4, 32),
            (16, 2, 16, 128),
            (1, 8, 4, 32),
            (1, 32, 16, 128),
            (8, 1, 8, 32),
        ],
    )
    def test_pd_gdn_admission_uses_compute_head_geometry(self, pcp, tp, k, v):
        worker = _make_raiden_worker(tp_rank=0, tp_size=tp, pcp_size=pcp)
        worker.vllm_config.model_config.hf_config.linear_num_key_heads = k
        worker.vllm_config.model_config.hf_config.linear_num_value_heads = v
        geometry = worker._gdn_head_geometry()
        assert geometry.parallel_size == pcp * tp
        assert geometry.local_num_kq_heads == 1
        assert geometry.local_num_v_heads == 4
        assert geometry.kq_replication_factor == pcp * tp // k

    @pytest.mark.parametrize("pcp,tp", [(4, 2), (16, 2), (8, 1)])
    def test_pcp_tp_source_work_units_are_unique(self, pcp, tp):
        ranks, units = [], []
        for pcp_rank in range(pcp):
            for tp_rank in range(tp):
                worker = _make_raiden_worker(tp_rank=tp_rank, tp_size=tp, pcp_size=pcp)
                # Only the PCP rank is patched: since torch_tpu#3522 the
                # transfer rank IS the PCP rank, and `get_pcp_cache_rank` --
                # the device-id readback that stood in for it -- is gone.
                # Both patches set the same value here anyway, so nothing
                # this case asserts changes.
                with patch(
                    "vllm_torchtpu.distributed.pcp.get_pcp_rank",
                    return_value=pcp_rank,
                ):
                    rank = worker._local_raiden_transfer_rank()
                ranks.append(rank)
                fields = worker._raiden_work_unit_fields(rank)
                units.append(tuple(sorted(fields.items())))
        assert ranks == list(range(pcp * tp))
        assert len(set(units)) == pcp * tp

    @pytest.fixture(autouse=True)
    def _byte_lowering_defaults(self):
        # Every producer worker gets the measured FA token bytes required by
        # registration-time lowering. (T3.4: destination page geometry is
        # controller-derived; no producer env exists.)
        with patch.object(
            TPURaidenConnectorWorker, "_stage3_fa_token_bytes", return_value=1024
        ):
            yield

    def setup_method(self):
        self.worker = _make_raiden_worker(is_producer=True)
        self.engine = _FakeRaidenEngine()
        self.worker._raiden_transfer_engine = self.engine

    def test_stage3_request_id_binding_is_bijective(self):
        worker = _make_raiden_worker(is_producer=False)
        worker._bind_stage3_request_ids("decode-a", "prefill-a")

        with pytest.raises(ValueError, match="Conflicting Stage-3 source"):
            worker._bind_stage3_request_ids("decode-a", "prefill-b")
        with pytest.raises(ValueError, match="already bound"):
            worker._bind_stage3_request_ids("decode-b", "prefill-a")

    def test_v1_qwen35_explicit_pool_admission_golden(self):
        cases = (
            (True, "pcp8_prefill", 8, 1),
            (False, "dp8_decode", 1, 8),
        )
        for is_producer, expected_topology, pcp_size, dp_size in cases:
            worker = _make_raiden_worker(
                tp_rank=0,
                tp_size=1,
                is_producer=is_producer,
                dp_size=dp_size,
                pcp_size=pcp_size,
            )
            named, groups = _synthetic_qwen35_materialization(
                tp_size=1, pcp_size=pcp_size
            )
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
            worker._register_raiden_stage3_work_unit = MagicMock(
                return_value={"registered": True}
            )

            with (
                patch(
                    f"{_MOD}.tpu_envs.TPU_USE_RAIDEN_KV_CACHE_MANAGER",
                    True,
                    create=True,
                ),
                patch(
                    f"{_MOD}.tpu_envs.TPU_RAIDEN_QWEN35_ADMISSION", True, create=True
                ),
                patch(
                    f"{_MOD}.tpu_envs.TPU_RAIDEN_CONTROLLER_ADDRESS",
                    "controller.test:27000",
                    create=True,
                ),
                patch(f"{_MOD}.logger.info") as log,
            ):
                worker.register_runner(runner)

            construct_call = worker._construct_raiden_transfer_engine.call_args
            wrapped_storages = construct_call.args[0]
            assert construct_call.kwargs == {}
            # Bounded host staging: the connector passes the lease count and
            # one hint per pool: the distinct blocks one transfer touches on
            # the pool's storage. Every typed cache is its own storage here,
            # so FA pools report pages per max-length request and GDN state
            # pools report their single block.
            staging_kwargs = engine.register_pools_kwargs
            assert staging_kwargs["staging_leases"] == 8
            hints = staging_kwargs["staging_blocks_per_pool"]
            assert len(hints) == len(engine.registered_pools)
            for pool_dict, hint in zip(engine.registered_pools, hints):
                tag = str(pool_dict["tag"])
                if tag.startswith("fa"):
                    assert hint == worker._max_request_blocks()
                else:
                    assert hint == 1, (tag, hint)
            typed_storages = set()
            for cache in named.values():
                tensors = cache if isinstance(cache, tuple) else (cache,)
                typed_storages.update(id(tensor) for tensor in tensors)
            wrapped_storage_ids = {id(tensor) for tensor in wrapped_storages}
            raw_storage_ids = {id(tensor) for tensor in raw_tensors}
            assert wrapped_storage_ids == typed_storages
            assert not wrapped_storage_ids & raw_storage_ids

            assert len(engine.registered_pools) == 105
            tag_counts = {}
            for pool in engine.registered_pools:
                tag_counts[pool["tag"]] = tag_counts.get(pool["tag"], 0) + 1
            assert tag_counts == {
                "fa": 15,
                "gdn.conv": 45,
                "gdn.ssm": 45,
            }
            summary = worker.raiden_admission_summary()
            assert summary["admitted"] is True
            assert summary["topology"] == expected_topology
            assert summary["model_server_role"] == (
                "kv_producer" if is_producer else "kv_consumer"
            )
            assert summary["binding"] == "private_typed"
            assert summary["pools"] == 105
            assert summary["storages"] == 105
            assert summary["tag_counts"] == tag_counts
            assert summary["geometry"]["fa"] == {
                "num_blocks": 4,
                "block_stride_bytes": 128,
                "live_bytes_per_block": 128,
            }

            messages = [call.args[0] % call.args[1:] for call in log.call_args_list]
            assert any(
                f"Raiden pool admission complete topology={expected_topology}"
                in message
                and "pools=105 storages=105 fa=15 gdn.conv=45 gdn.ssm=45" in message
                for message in messages
            )
            assert any(
                "Raiden pool binding verified: 105/105 pool storages matched "
                "typed KV cache storages" in message
                for message in messages
            )

    def test_v1_qwen35_unified_pool_admission_golden(self):
        worker = _make_raiden_worker(tp_rank=0, tp_size=1, is_producer=True, pcp_size=8)
        named, groups, raw_tensors = _synthetic_qwen35_unified_pool_materialization(
            tp_size=1, pcp_size=8
        )
        runner = SimpleNamespace(
            kv_caches=list(named.values()),
            kv_cache_raw_tensors=raw_tensors,
            kv_cache_config=SimpleNamespace(kv_cache_groups=groups),
            bm_pool_layout=None,
        )
        worker.named_kv_caches = named
        engine = _FakeAdmissionRaidenEngine()
        worker._construct_raiden_transfer_engine = MagicMock(return_value=engine)
        worker._register_raiden_stage3_work_unit = MagicMock(
            return_value={"registered": True}
        )

        with (
            patch(
                f"{_MOD}.tpu_envs.TPU_USE_RAIDEN_KV_CACHE_MANAGER", True, create=True
            ),
            patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_QWEN35_ADMISSION", True, create=True),
            patch(
                f"{_MOD}.tpu_envs.TPU_RAIDEN_CONTROLLER_ADDRESS",
                "controller.test:27000",
                create=True,
            ),
        ):
            worker.register_runner(runner)

        construct_call = worker._construct_raiden_transfer_engine.call_args
        assert construct_call.args[0] == raw_tensors
        assert construct_call.kwargs == {}
        assert len(engine.registered_pools) == 105
        assert len({pool["storage_index"] for pool in engine.registered_pools}) == 15
        # Every raw storage hosts one FA layer plus one layer of each of the
        # three GDN groups (conv + ssm). Raiden sizes a storage's staging
        # arena from max(hint) over its pools, so each pool reports the
        # storage-wide union: FA pages plus one block per GDN group.
        staging_kwargs = engine.register_pools_kwargs
        assert staging_kwargs["staging_leases"] == 8
        hints = staging_kwargs["staging_blocks_per_pool"]
        assert len(hints) == 105
        assert set(hints) == {worker._max_request_blocks() + 3}
        summary = worker.raiden_admission_summary()
        assert summary["binding"] == "aliased_raw"
        assert summary["pools"] == 105
        assert summary["storages"] == 15
        assert summary["tag_counts"] == {
            "fa": 15,
            "gdn.conv.g0": 15,
            "gdn.conv.g1": 15,
            "gdn.conv.g2": 15,
            "gdn.ssm.g0": 15,
            "gdn.ssm.g1": 15,
            "gdn.ssm.g2": 15,
        }
        assert summary["geometry"]["fa"] == {
            "num_blocks": 4,
            "block_stride_bytes": 4096,
            "live_bytes_per_block": 4096,
        }
        conv_pool = next(
            pool for pool in engine.registered_pools if pool["tag"] == "gdn.conv.g0"
        )
        assert [region["units_per_stride"] for region in conv_pool["regions"]] == [
            2,
            2,
            4,
        ]

    @pytest.mark.parametrize(
        "architecture", ("KimiK3ForConditionalGeneration", "KimiLinearForCausalLM")
    )
    def test_kimi_requires_its_admission_flag(self, monkeypatch, architecture):
        worker = _make_raiden_worker(architecture=architecture)
        worker._admit_raiden_hybrid_kv_cache = MagicMock()
        for name, value in {
            "TPU_USE_RAIDEN_KV_CACHE_MANAGER": True,
            "TPU_RAIDEN_QWEN35_ADMISSION": True,
            "TPU_RAIDEN_KIMIK3_ADMISSION": False,
            "TPU_RAIDEN_GLM_ADMISSION": False,
            "TPU_RAIDEN_POOL_TAGS_PER_LAYER": False,
        }.items():
            monkeypatch.setattr(tpu_envs, name, value)

        with pytest.raises(ValueError, match="requires.*KIMIK3_ADMISSION"):
            worker.register_runner(SimpleNamespace())
        monkeypatch.setattr(tpu_envs, "TPU_RAIDEN_QWEN35_ADMISSION", False)
        monkeypatch.setattr(tpu_envs, "TPU_RAIDEN_KIMIK3_ADMISSION", True)
        worker.register_runner(SimpleNamespace())
        worker._admit_raiden_hybrid_kv_cache.assert_called_once()

        monkeypatch.setattr(tpu_envs, "TPU_RAIDEN_POOL_TAGS_PER_LAYER", True)
        with pytest.raises(ValueError, match="POOL_TAGS_PER_LAYER"):
            worker.register_runner(SimpleNamespace())

    @pytest.mark.parametrize("is_producer", [True, False])
    def test_kimi_stage3_requires_destination_shards(self, monkeypatch, is_producer):
        monkeypatch.delenv("TPU_RAIDEN_DST_SHARDS", raising=False)
        worker = _make_raiden_worker(
            tp_size=8,
            is_producer=is_producer,
            architecture="KimiK3ForConditionalGeneration",
        )
        with pytest.raises(
            ValueError, match="TPU_RAIDEN_DST_SHARDS must be explicitly set"
        ):
            worker._raiden_hybrid_admission_topology()

    def test_kimi_stage3_topologies_and_work_units(self):
        req_meta = LoadMeta(
            uuid=1,
            source_req_id="prefill-request",
            local_block_ids=[7],
            num_tokens=16,
            src_controller_address="prefill.test:27000",
            src_job_name="prefill-job",
            src_engine_id="prefill-engine",
            src_data_replica_idx=0,
            src_parallelism=32,
        )
        with (
            patch(f"{_MOD}.tpu_envs.TPU_USE_RAIDEN_KV_CACHE_MANAGER", True),
            patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_KIMIK3_ADMISSION", True),
            patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_TRANSFER_PARALLELISM", 32),
            patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_DST_SHARDS", 32),
            patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_JOB_NAME", "decode-job"),
            patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_ENGINE_ID", "decode-engine"),
        ):
            producer = _make_raiden_worker(
                tp_rank=31, tp_size=32, architecture="KimiK3ForConditionalGeneration"
            )
            assert producer._raiden_hybrid_admission_topology() == ("tp32dp1_prefill")
            assert producer._local_raiden_transfer_rank() == 31
            for tp_size, dp_size in ((32, 1), (8, 4)):
                with patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_DST_SHARDS", tp_size):
                    consumer = _make_raiden_worker(
                        tp_rank=tp_size - 1,
                        tp_size=tp_size,
                        is_producer=False,
                        dp_rank=2 if dp_size > 1 else 0,
                        dp_size=dp_size,
                        architecture="KimiK3ForConditionalGeneration",
                    )
                    consumer._new_raiden_id = MagicMock(
                        side_effect=lambda fields: SimpleNamespace(**fields)
                    )
                    assert consumer._raiden_hybrid_admission_topology() == (
                        f"tp{tp_size}dp{dp_size}_decode"
                    )
                    assert len(consumer._stage3_source_work_units(req_meta)) == 32
                    consumer._raiden_work_unit = SimpleNamespace(local=True)
                    assert len(consumer._raiden_destination_work_units()) == tp_size

    @pytest.mark.parametrize(("dp_size", "dp_rank"), ((2, 1), (4, 3)))
    def test_kimi_dp_prefill_handoff_targets_its_own_store(self, dp_size, dp_rank):
        hosts = [f"10.20.0.{rank + 1}" for rank in range(dp_size)]
        request = MagicMock()
        request.request_id = f"dp{dp_rank}-request"
        request.prompt_token_ids = [0] * 16
        request.num_prompt_tokens = 16
        request.num_computed_tokens = 16
        request.status = RequestStatus.FINISHED_LENGTH_CAPPED
        with (
            patch(f"{_MOD}.tpu_envs.TPU_USE_RAIDEN_KV_CACHE_MANAGER", True),
            patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_KIMIK3_ADMISSION", True),
            patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_RESHARD_IMPL", "store"),
            patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_TRANSFER_PARALLELISM", 8),
            patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_DST_SHARDS", 8),
            patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_ADVERTISE_HOST", ",".join(hosts)),
            patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_RESHARD_PORT_BASE", 27340),
            patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_JOB_NAME", "prefill-job"),
            patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_ENGINE_ID", "prefill-engine"),
            patch(f"{_MOD}.get_uuid", return_value=123),
        ):
            worker = _make_raiden_worker(
                tp_rank=7,
                tp_size=8,
                dp_rank=dp_rank,
                dp_size=dp_size,
                architecture="KimiK3ForConditionalGeneration",
            )
            assert worker._raiden_hybrid_admission_topology() == (
                f"tp8dp{dp_size}_prefill"
            )
            assert worker._raiden_work_unit_fields(7)["data_replica_idx"] == dp_rank
            assert _reshard_advertise_host(dp_rank) == hosts[dp_rank]

            producer = _make_raiden_scheduler(
                is_producer=True,
                dp_rank=dp_rank,
                dp_size=dp_size,
                tp_size=8,
                architecture="KimiK3ForConditionalGeneration",
            )
            delay, params = producer.request_finished(request, [42])

        assert delay
        assert params["src_controller_address"] == f"{hosts[dp_rank]}:{27340 + dp_rank}"
        assert params["src_data_replica_idx"] == dp_rank
        assert params["src_parallelism"] == 8

    @pytest.mark.parametrize(
        ("kv_dtype", "block_size"), [("bfloat16", 162), ("float8_e4m3fn", 324)]
    )
    @pytest.mark.parametrize("dst_shards", [32, 8])
    def test_kimi_short_prefill_retains_state_until_native_done(
        self, dst_shards, kv_dtype, block_size
    ):
        from .raiden_test_utils import kimi_pool_manifest

        worker = _make_raiden_worker(
            tp_rank=31,
            tp_size=32,
            block_size=block_size,
            architecture="KimiK3ForConditionalGeneration",
        )
        worker.vllm_config.model_config.hf_text_config.linear_attn_config.update(
            short_conv_kernel_size=4, head_dim=128
        )
        worker._raiden_manifest = kimi_pool_manifest(3, kv_dtype=kv_dtype)
        worker._stage3_row_geometry = {"fa": (207360, 2560)}
        worker._stage3_state_group_count = 1
        worker._raiden_transfer_engine = engine = _FakeRaidenEngine()
        engine.poll_results = [([], [], []), (["short"], [], [])]
        worker._raiden_controller_facade = facade = _FakeRaidenControllerFacade()
        worker._raiden_controller_address = "prefill.test:27000"
        worker._raiden_work_unit = SimpleNamespace(rank=31)
        metadata = TPUConnectorMetadata()
        metadata.reqs_to_send["short"] = SendMeta(
            uuid=123,
            local_block_ids=[1],
            mamba_state_block_ids=[2],
            num_tokens=100,
            expiration_time=1e20,
        )

        with (
            patch(f"{_MOD}.tpu_envs.TPU_USE_RAIDEN_KV_CACHE_MANAGER", True),
            patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_KIMIK3_ADMISSION", True),
            patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_TRANSFER_PARALLELISM", 32),
            patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_DST_SHARDS", dst_shards),
        ):
            worker.process_send_load(metadata)
            assert worker.get_finished() == (set(), set())
            assert worker.get_finished() == ({"short"}, set())

        _, conv, ssm = facade.register_request_blocks_calls[0]["pool_spans"]
        assert {conv.tag, ssm.tag} == {"gdn.conv.g0", "gdn.ssm.g0"}
        assert all(
            span.dst_unit_ordinal == 31 // (32 // dst_shards)
            for state in (conv, ssm)
            for span in state.spans
        )
        assert len(facade.complete_request_blocks_calls) == 1

    @pytest.mark.parametrize("architecture", [None, "KimiK3ForConditionalGeneration"])
    @pytest.mark.parametrize("outcome", ["accepted", "uncertain"])
    def test_tp_follower_waits_for_leader_at_step_boundary(
        self, monkeypatch, architecture, outcome
    ):
        worker = _make_raiden_worker(
            tp_rank=1,
            tp_size=2,
            is_producer=False,
            architecture=architecture,
        )
        engine = _FakeRaidenEngine()
        engine.poll_results = []
        pending = SimpleNamespace(destination_req_id="dst", task=object())
        group = MagicMock()
        monkeypatch.setattr(f"{_MOD}.time.perf_counter", lambda: 125.0)
        with (
            patch(f"{_MOD}.get_tp_group", return_value=group),
            patch(f"{_MOD}.dist_utils.get_p2p_wait_pull_timeout", return_value=10.0),
        ):
            worker._dispatch_stage3_load_submit(pending)
            assert worker._stage3_submit_queue.empty()
            assert worker._stage3_inflight_submits == {"dst"}
            # Native polls run independently on each rank: no collectives.
            worker._poll_finished(engine)
            worker._poll_finished(engine)
            group.broadcast_object.assert_not_called()
            group.broadcast_object.return_value = {}
            worker._drain_stage3_submit_outcomes()
            assert worker._stage3_tp_submits == {"dst"}
            group.broadcast_object.return_value = {"dst": outcome}
            worker._drain_stage3_submit_outcomes()
            assert worker._stage3_tp_submits == set()
            assert worker._stage3_inflight_submits == set()
            assert worker._stage3_controller_accepted == {"dst"}
            assert worker._stage3_receive_waits == {
                "dst": _Stage3ReceiveWait(135.0, uncertain=outcome == "uncertain")
            }

    def test_tp_leader_sync_stage3_tp_submit_states_broadcasts_outcome_kind(self):
        worker = _make_raiden_worker(tp_rank=0, tp_size=2, is_producer=False)
        worker._stage3_tp_submits.update({"dst-accepted", "dst-uncertain"})
        worker._stage3_controller_accepted.update({"dst-accepted", "dst-uncertain"})
        worker._stage3_receive_waits["dst-accepted"] = _Stage3ReceiveWait(
            135.0, uncertain=False
        )
        worker._stage3_receive_waits["dst-uncertain"] = _Stage3ReceiveWait(
            135.0, uncertain=True
        )
        group = MagicMock()
        group.broadcast_object.side_effect = lambda states, src=0: states
        with patch(f"{_MOD}.get_tp_group", return_value=group):
            worker._sync_stage3_tp_submit_states()

        group.broadcast_object.assert_called_once_with(
            {"dst-accepted": "accepted", "dst-uncertain": "uncertain"},
            src=0,
        )
        assert worker._stage3_tp_submits == set()

    @pytest.mark.parametrize(
        "pcp,dcp,block_size,max_model_len,expected",
        [
            (8, 1, 768, 262144, 43),
            (8, 1, 768, 6144, 1),
            (8, 1, 768, 6145, 2),
            (1, 4, 16, 127, 2),
            (1, 1, 2304, 262144, 114),
            (1, 1, 768, 262144, 342),
        ],
    )
    def test_raiden_request_capacity_uses_context_parallel_pages(
        self, pcp, dcp, block_size, max_model_len, expected
    ):
        worker = _make_raiden_worker(pcp_size=pcp, block_size=block_size)
        worker.vllm_config.parallel_config.decode_context_parallel_size = dcp
        worker.vllm_config.model_config.max_model_len = max_model_len
        assert worker._max_request_blocks() == expected

    def test_raiden_staging_hints_cover_every_block_table_on_a_storage(self):
        worker = _make_raiden_worker(tp_rank=0, tp_size=1, is_producer=True)
        fa_pages = worker._max_request_blocks()
        groups = (
            SimpleNamespace(layer_names=("fa.0", "fa.1")),
            SimpleNamespace(layer_names=("gdn.0",)),
            SimpleNamespace(layer_names=("gdn.1",)),
            SimpleNamespace(layer_names=("gdn.2",)),
        )

        def pool(tag, layer_name, storage_index):
            return SimpleNamespace(
                tag=tag, layer_name=layer_name, storage_index=storage_index
            )

        manifest = SimpleNamespace(
            pools=[
                # Storage 0: FA pages plus one block per GDN group; a group's
                # conv and ssm pools share that block.
                pool("fa", "fa.0", 0),
                pool("gdn.conv.g0", "gdn.0", 0),
                pool("gdn.ssm.g0", "gdn.0", 0),
                pool("gdn.conv.g1", "gdn.1", 0),
                pool("gdn.ssm.g1", "gdn.1", 0),
                pool("gdn.conv.g2", "gdn.2", 0),
                pool("gdn.ssm.g2", "gdn.2", 0),
                # Storage 1: only full attention.
                pool("fa", "fa.1", 1),
                # Storage 2: an unknown pool kind keeps the whole storage on the
                # full host mirror.
                pool("fa", "fa.1", 2),
                pool("opaque", "fa.1", 2),
            ]
        )

        hints = worker._raiden_staging_blocks_per_pool(manifest, groups)

        assert hints == [fa_pages + 3] * 7 + [fa_pages] + [0, 0]

    @staticmethod
    def _window_manifest(stride: int = 1 << 20):
        """Two bounded storages: storage 0 stages FA pages plus one GDN
        group's state block, storage 1 only FA pages."""
        groups = (
            SimpleNamespace(layer_names=("fa.0", "fa.1")),
            SimpleNamespace(layer_names=("gdn.0",)),
        )

        def pool(tag, layer_name, storage_index):
            return SimpleNamespace(
                tag=tag,
                layer_name=layer_name,
                storage_index=storage_index,
                block_stride_bytes=stride,
            )

        manifest = SimpleNamespace(
            pools=[
                pool("fa", "fa.0", 0),
                pool("gdn.conv.g0", "gdn.0", 0),
                pool("gdn.ssm.g0", "gdn.0", 0),
                pool("fa", "fa.1", 1),
            ]
        )
        return manifest, groups

    def test_raiden_staging_budget_windows_fa_pages_on_the_consumer(self):
        worker = _make_raiden_worker(
            tp_rank=0, tp_size=1, is_producer=False, block_size=16
        )
        # max_model_len 64 / block 16: four FA pages per max-length request.
        assert worker._max_request_blocks() == 4
        manifest, groups = self._window_manifest(stride=1 << 20)
        # 12 MiB over two bounded storages = 6 one-MiB slots each; two
        # leases make 3 slots per sub-transfer; storage 0 keeps one for its
        # state block, so the window is 2 FA pages (the smallest storage
        # window wins).
        with (
            patch(f"{_MOD}.dist_utils.get_raiden_pool_staging_leases", return_value=2),
            patch(
                f"{_MOD}.dist_utils.get_raiden_pool_staging_budget_mb",
                return_value=12,
            ),
        ):
            hints = worker._raiden_staging_blocks_per_pool(manifest, groups)
        assert worker._stage3_fa_window_blocks == 2
        assert hints == [3, 3, 3, 2]

    def test_raiden_staging_window_override(self):
        worker = _make_raiden_worker(
            tp_rank=0, tp_size=1, is_producer=False, block_size=16
        )
        manifest, groups = self._window_manifest()
        # An explicit window overrides the budget-derived one.
        with (
            patch(
                f"{_MOD}.dist_utils.get_raiden_pool_staging_window_blocks",
                return_value=3,
            ),
            patch(
                f"{_MOD}.dist_utils.get_raiden_pool_staging_budget_mb",
                return_value=12,
            ),
        ):
            hints = worker._raiden_staging_blocks_per_pool(manifest, groups)
        assert worker._stage3_fa_window_blocks == 3
        assert hints == [4, 4, 4, 3]
        # A window at least as large as the request is no window at all.
        with (
            patch(
                f"{_MOD}.dist_utils.get_raiden_pool_staging_window_blocks",
                return_value=4,
            ),
        ):
            hints = worker._raiden_staging_blocks_per_pool(manifest, groups)
        assert worker._stage3_fa_window_blocks == 0
        assert hints == [5, 5, 5, 4]

    def test_raiden_staging_budget_ignored_by_producers_and_fails_when_tiny(self):
        producer = _make_raiden_worker(
            tp_rank=0, tp_size=1, is_producer=True, block_size=16
        )
        manifest, groups = self._window_manifest()
        with (
            patch(
                f"{_MOD}.dist_utils.get_raiden_pool_staging_budget_mb",
                return_value=12,
            ),
        ):
            hints = producer._raiden_staging_blocks_per_pool(manifest, groups)
        assert producer._stage3_fa_window_blocks == 0
        assert hints == [5, 5, 5, 4]

        consumer = _make_raiden_worker(
            tp_rank=0, tp_size=1, is_producer=False, block_size=16
        )
        # 2 MiB over two storages holds one slot each: not even one FA page
        # next to storage 0's state block.
        with (
            patch(f"{_MOD}.dist_utils.get_raiden_pool_staging_leases", return_value=1),
            patch(
                f"{_MOD}.dist_utils.get_raiden_pool_staging_budget_mb",
                return_value=2,
            ),
            pytest.raises(ValueError, match="TPU_RAIDEN_POOL_STAGING_BUDGET_MB"),
        ):
            consumer._raiden_staging_blocks_per_pool(manifest, groups)

    def test_raiden_staging_budget_ignored_under_per_layer_tags(self):
        """Per-layer FA tags replay one destination list, which the source
        controller does not window: the arena keeps whole-request leases
        instead of being sized for a window no request would get."""
        worker = _make_raiden_worker(
            tp_rank=0, tp_size=1, is_producer=False, block_size=16
        )
        manifest, groups = self._window_manifest()
        with (
            patch(f"{_MOD}._use_per_layer_pool_tags", return_value=True),
            patch(
                f"{_MOD}.dist_utils.get_raiden_pool_staging_budget_mb",
                return_value=12,
            ),
            patch(f"{_MOD}.logger.warning") as warning,
        ):
            hints = worker._raiden_staging_blocks_per_pool(manifest, groups)
        assert worker._stage3_fa_window_blocks == 0
        assert hints == [5, 5, 5, 4]
        warning.assert_called_once()

    @pytest.mark.parametrize("hybrid", [False, True])
    def test_inline_sharded_leader_path_sends_the_window(self, hybrid):
        """The synchronous leader submit (TPU_RAIDEN_INLINE_LOAD on a
        head-sharded consumer) carries the same clip kwargs as the
        asynchronous task: a request over the window gets it on its FA tags
        and state tags ride whole."""
        worker = _make_raiden_worker(
            is_producer=False, block_size=1024, tp_rank=0, tp_size=2
        )
        worker._stage3_state_group_count = 1 if hybrid else 0
        worker._stage3_fa_window_blocks = 2
        facade = MagicMock()
        worker._stage3_source_facades["prefill-controller.test:27000"] = facade
        req_meta = LoadMeta(
            uuid=1999,
            source_req_id="src-long",
            local_block_ids=[50, 51, 52, 53],
            num_tokens=4095,
            src_controller_address="prefill-controller.test:27000",
            src_job_name="prefill",
            src_engine_id="producer-engine",
            src_data_replica_idx=0,
            src_parallelism=8,
            mamba_state_block_ids=[11] if hybrid else None,
        )
        with (
            patch.object(
                worker, "_stage3_source_work_units", return_value=[MagicMock()]
            ),
            patch.object(worker, "_raiden_hbm_memory_type", MagicMock(return_value=3)),
            patch.object(
                worker, "_start_stage3_transfer_with_d5_retry", return_value=True
            ) as start,
        ):
            outcome = worker._submit_stage3_load_as_leader(
                req_meta=req_meta,
                source_req_id="src-long",
                destination_req_id="dst-long",
                uuid=1999,
                num_tokens=4095,
                local_blocks=[50, 51, 52, 53],
                dst_controller_address="10.0.0.2:28000",
                dst_units=[MagicMock(), MagicMock()],
            )
        assert outcome[0] == "accepted"
        assert start.call_args.args[0] is facade
        kwargs = start.call_args.kwargs
        assert kwargs["dst_window_blocks"] == ([2, 0, 0] if hybrid else [2])
        assert kwargs["dst_device_block_ids"] == (
            [50, 51, 52, 53, 11, 11] if hybrid else [50, 51, 52, 53]
        )
        assert kwargs["dst_block_counts"] == ([4, 1, 1] if hybrid else [4])
        assert kwargs["transfer_pool_tags"][0] == "fa"
        assert "dst_skip_bytes" not in kwargs

    def test_inline_sharded_leader_path_reports_a_released_transfer(self):
        """A released failure is "released"; the same text as a plain
        RuntimeError stays "uncertain"."""

        class TransferReleasedError(RuntimeError):
            pass

        fake_client = MagicMock()
        fake_client.TransferReleasedError = TransferReleasedError
        torch_pkg = MagicMock()
        torch_pkg.reshard_client = fake_client
        modules = {
            "tpu_sync": MagicMock(),
            "tpu_sync.api": MagicMock(),
            "tpu_sync.api.torch": torch_pkg,
            "tpu_sync.api.torch.reshard_client": fake_client,
        }
        worker = _make_raiden_worker(
            is_producer=False, block_size=1024, tp_rank=0, tp_size=2
        )
        worker._stage3_source_facades["prefill-controller.test:27000"] = MagicMock()
        req_meta = LoadMeta(
            uuid=1999,
            source_req_id="src-long",
            local_block_ids=[50, 51],
            num_tokens=2047,
            src_controller_address="prefill-controller.test:27000",
            src_job_name="prefill",
            src_engine_id="producer-engine",
            src_data_replica_idx=0,
            src_parallelism=8,
        )
        text = "Remote Controller Server execution failed: injected arm refusal"
        statuses = []
        for error in (TransferReleasedError(text), RuntimeError(text)):
            with (
                patch.dict(sys.modules, modules),
                patch.object(
                    worker, "_stage3_source_work_units", return_value=[MagicMock()]
                ),
                patch.object(
                    worker, "_raiden_hbm_memory_type", MagicMock(return_value=3)
                ),
                patch.object(
                    worker, "_start_stage3_transfer_with_d5_retry", side_effect=error
                ),
            ):
                outcome = worker._submit_stage3_load_as_leader(
                    req_meta=req_meta,
                    source_req_id="src-long",
                    destination_req_id="dst-long",
                    uuid=1999,
                    num_tokens=2047,
                    local_blocks=[50, 51],
                    dst_controller_address="10.0.0.2:28000",
                    dst_units=[MagicMock(), MagicMock()],
                )
            statuses.append(outcome[0])
        assert statuses == ["released", "uncertain"]

    @pytest.mark.parametrize("hybrid", [False, True])
    def test_stage3_consumer_window_kwarg_only_for_requests_over_the_window(
        self, hybrid
    ):
        worker = _make_raiden_worker(
            is_producer=False, block_size=1024, tp_rank=0, tp_size=1
        )
        worker._stage3_state_group_count = 1 if hybrid else 0
        worker._stage3_fa_window_blocks = 2
        worker._raiden_work_unit = MagicMock()
        facade = MagicMock()
        facade.start_transfer.return_value = True
        worker._stage3_source_facades["prefill-controller.test:27000"] = facade
        common = dict(
            num_tokens=4095,
            src_controller_address="prefill-controller.test:27000",
            src_job_name="prefill",
            src_engine_id="producer-engine",
            src_data_replica_idx=0,
            src_parallelism=8,
            mamba_state_block_ids=[11] if hybrid else None,
        )
        meta = TPUConnectorMetadata()
        meta.reqs_to_load["dst-long"] = LoadMeta(
            uuid=1997,
            source_req_id="src-long",
            local_block_ids=[50, 51, 52, 53],
            **common,
        )
        meta.reqs_to_load["dst-short"] = LoadMeta(
            uuid=1998,
            source_req_id="src-short",
            local_block_ids=[60, 61],
            **common,
        )

        with (
            patch.object(
                worker,
                "_require_stage3_controller",
                return_value=(MagicMock(), "10.0.0.2:28000"),
            ),
            patch.object(
                worker, "_stage3_source_work_units", return_value=[MagicMock()]
            ),
            patch.object(worker, "_raiden_hbm_memory_type", MagicMock(return_value=3)),
            patch.object(worker, "_stage3_fa_token_bytes", return_value=64),
        ):
            worker._submit_stage3_loads(meta, MagicMock())
            _flush_stage3_submits(worker)

        assert facade.start_transfer.call_count == 2
        by_uuid = {
            call.kwargs["uuid"]: call.kwargs
            for call in facade.start_transfer.call_args_list
        }
        # Four FA pages over a two-page window: every FA tag gets the window,
        # state tags none (they ride whole in the last sub-transfer).
        long = by_uuid[1997]
        assert long["dst_window_blocks"] == ([2, 0, 0] if hybrid else [2])
        assert long["dst_device_block_ids"] == (
            [50, 51, 52, 53, 11, 11] if hybrid else [50, 51, 52, 53]
        )
        # A request that fits one window stays byte-identical on the wire.
        assert "dst_window_blocks" not in by_uuid[1998]

    def test_v2_stage3_startup_registration_payload_golden(self):
        cases = (
            # role, dp rank, transfer rank, unit replica, data/listener hosts
            (True, 0, 3, "engine7-rank3", "10.30.0.3"),
            (False, 5, 0, "engine7", "10.40.0.5"),
        )
        for is_producer, dp_rank, transfer_rank, replica_id, host in cases:
            worker = _make_raiden_worker(
                tp_rank=0,
                tp_size=1,
                is_producer=is_producer,
                dp_rank=dp_rank,
                dp_size=1 if is_producer else 8,
                pcp_size=8 if is_producer else 1,
                interleave_size=4,
            )
            named, groups = _synthetic_qwen35_materialization(
                tp_size=1, pcp_size=8 if is_producer else 1
            )
            runner = SimpleNamespace(
                kv_caches=list(named.values()),
                kv_cache_raw_tensors=[],
                kv_cache_config=SimpleNamespace(kv_cache_groups=groups),
                bm_pool_layout=None,
            )
            worker.named_kv_caches = named
            engine = _FakeAdmissionRaidenEngine(
                transfer_address=f"{host}:31001",
                listener_address=f"{host}:31002",
            )
            facade = _FakeRaidenControllerFacade()
            worker._construct_raiden_transfer_engine = MagicMock(return_value=engine)
            worker._measure_raiden_fa_layout = MagicMock(
                return_value=(
                    "layout-fingerprint-golden",
                    {
                        "schema": "qwen35-fa-raw-layout-fingerprint-v1",
                        "torch_tpu": "test-torch-tpu",
                        "libtpu": "test-libtpu",
                        "minor_to_major": [4, 3, 2, 1, 0],
                        "tiles": [[4, 128], [4, 1]],
                        "element_size_in_bits": 8,
                    },
                )
            )
            worker._local_raiden_transfer_rank = MagicMock(return_value=transfer_rank)
            worker._new_raiden_controller_facade = MagicMock(return_value=facade)
            worker._new_raiden_id = MagicMock(
                side_effect=lambda fields: SimpleNamespace(**fields)
            )

            with (
                patch(
                    f"{_MOD}.tpu_envs.TPU_USE_RAIDEN_KV_CACHE_MANAGER",
                    True,
                    create=True,
                ),
                patch(
                    f"{_MOD}.tpu_envs.TPU_RAIDEN_QWEN35_ADMISSION", True, create=True
                ),
                patch(
                    f"{_MOD}.tpu_envs.TPU_RAIDEN_CONTROLLER_ADDRESS",
                    "controller.test:27000",
                    create=True,
                ),
                patch(
                    f"{_MOD}.tpu_envs.TPU_RAIDEN_JOB_NAME",
                    "prefill-job" if is_producer else "decode-job",
                    create=True,
                ),
                patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_ENGINE_ID", "engine7", create=True),
                patch(
                    f"{_MOD}.tpu_envs.TPU_RAIDEN_TRANSFER_PARALLELISM", 8, create=True
                ),
                patch(f"{_MOD}.logger.info") as info_log,
            ):
                worker.register_runner(runner)

            (registered,) = [
                call.args[0] % call.args[1:]
                for call in info_log.call_args_list
                if "Raiden work unit registered" in call.args[0]
            ]
            assert registered.endswith(
                'layout_fingerprint_payload={"element_size_in_bits": 8, '
                '"libtpu": "test-libtpu", "minor_to_major": [4, 3, 2, 1, 0], '
                '"schema": "qwen35-fa-raw-layout-fingerprint-v1", '
                '"tiles": [[4, 128], [4, 1]], "torch_tpu": "test-torch-tpu"}'
            )

            assert len(facade.register_work_unit_calls) == 1
            call = facade.register_work_unit_calls[0]
            unit = call["unit"]
            assert vars(unit) == {
                "job_name": "prefill-job" if is_producer else "decode-job",
                "job_replica_id": replica_id,
                "data_name": "kv.fa",
                "data_replica_idx": dp_rank,
            }
            assert call["shards"] == [f"{host}:31001"]
            assert call["control_plane_rpc_address"] == f"{host}:31002"
            assert call["layout_fingerprint"] == "layout-fingerprint-golden"
            assert call["page_tokens"] == 8
            assert "page_slice_tokens" not in call
            assert call["transfer_parallelism"] == 8
            assert call["transfer_rank"] == transfer_rank
            assert call["pool_manifest"] == engine.registered_pools
            assert len(call["pool_manifest"]) == 105
            assert [pool["tag"] for pool in call["pool_manifest"]].count("fa") == 15

            registration = worker.raiden_admission_summary()["stage3_registration"]
            assert registration["unit"] == vars(unit)
            assert registration["shards"] == [f"{host}:31001"]
            assert registration["control_plane_rpc_address"] == f"{host}:31002"
            assert registration["interleave_tokens"] == (4 if is_producer else 8)
            assert worker._raiden_controller_facade is facade
            assert worker._raiden_work_unit is unit

    def test_on_new_request_without_prompt_token_ids_keeps_prompt_length(self):
        """A request with no prompt token ids is not truncated to a Mamba
        boundary by the producer."""
        producer = _make_raiden_scheduler(is_producer=True)
        producer._stage3_mamba_group_indices = [0]
        tokenless_req = SimpleNamespace(
            num_prompt_tokens=8, kv_transfer_params={}, prompt_token_ids=None
        )

        producer.on_new_request(tokenless_req)

        assert tokenless_req.num_prompt_tokens == 8

    def test_transfer_engine_requires_register_runner(self):
        uninitialized = _make_raiden_worker()
        with pytest.raises(
            RuntimeError, match="register_runner must be called before transfer"
        ):
            uninitialized._ensure_raiden_transfer_engine()

    @pytest.mark.parametrize("admission", ["glm", "dsv4"])
    def test_register_runner_admits_glm_and_dsv4(self, admission):
        """GLM and DSv4 reach Stage-3 pool admission through register_runner
        with only the cache manager and their own admission flag set."""
        if admission == "glm":
            named = glm_named_kv_caches()
            worker = _make_raiden_worker(
                tp_rank=0, tp_size=8, is_producer=True, block_size=1024
            )
            kv_cache_config = None
            measure_layout = "_measure_raiden_glm_layout"
            host, engine_id, parallelism = "10.0.0.1", "glm0", 8
            topology = "tp8_prefill"
        else:
            named, groups = dsv4_materialization()
            worker = _make_raiden_worker(
                tp_rank=0,
                tp_size=1,
                pcp_size=1,
                dp_size=8,
                is_producer=True,
                block_size=1024,
            )
            kv_cache_config = SimpleNamespace(kv_cache_groups=groups)
            measure_layout = "_measure_raiden_dsv4_layout"
            host, engine_id, parallelism = "10.0.0.2", "dsv4-0", 1
            topology = "dp8_prefill"
        worker.named_kv_caches = named
        runner = SimpleNamespace(
            kv_caches=list(named.values()),
            kv_cache_raw_tensors=[],
            kv_cache_config=kv_cache_config,
            bm_pool_layout=None,
        )
        engine = _FakeAdmissionRaidenEngine(
            transfer_address=f"{host}:31001", listener_address=f"{host}:31002"
        )
        worker._construct_raiden_transfer_engine = MagicMock(return_value=engine)
        setattr(
            worker,
            measure_layout,
            MagicMock(return_value=(f"{admission}-layout-fp", {"schema": admission})),
        )
        worker._local_raiden_transfer_rank = MagicMock(return_value=0)
        worker._new_raiden_controller_facade = MagicMock(
            return_value=_FakeRaidenControllerFacade()
        )
        worker._new_raiden_id = MagicMock(
            side_effect=lambda fields: SimpleNamespace(**fields)
        )
        admission_flag = f"TPU_RAIDEN_{admission.upper()}_ADMISSION"
        with (
            patch(
                f"{_MOD}.tpu_envs.TPU_USE_RAIDEN_KV_CACHE_MANAGER", True, create=True
            ),
            patch(f"{_MOD}.tpu_envs.{admission_flag}", True, create=True),
            patch(
                f"{_MOD}.tpu_envs.TPU_RAIDEN_CONTROLLER_ADDRESS",
                "controller.test:27000",
                create=True,
            ),
            patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_JOB_NAME", "prefill-job", create=True),
            patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_ENGINE_ID", engine_id, create=True),
            patch(
                f"{_MOD}.tpu_envs.TPU_RAIDEN_TRANSFER_PARALLELISM",
                parallelism,
                create=True,
            ),
        ):
            worker.register_runner(runner)

        worker._construct_raiden_transfer_engine.assert_called_once()
        assert worker.raiden_admission_summary()["topology"] == topology
        if admission == "dsv4":
            assert len(worker._stage3_dsv4_plan) > 0

    def test_stage3_producer_unit_ids_are_unique_and_enumerable(self):
        fields = [
            stage3_fa_raiden_id_fields(
                job_name="prefill",
                engine_id="engine0",
                dp_rank=0,
                transfer_rank=rank,
                is_producer=True,
            )
            for rank in range(8)
        ]
        assert [field["job_replica_id"] for field in fields] == [
            f"engine0-rank{rank}" for rank in range(8)
        ]
        assert len({tuple(field.items()) for field in fields}) == 8
        stage = stage3_fa_raiden_id_fields(
            job_name="decode",
            engine_id="engine1",
            dp_rank=0,
            transfer_rank=3,
            is_producer=False,
            per_rank_unit=True,
        )
        assert stage["job_replica_id"] == "engine1-rank3"

    def test_stage3_registration_requires_explicit_controller_address(self):
        worker = _make_raiden_worker(
            tp_rank=0,
            tp_size=1,
            is_producer=True,
            dp_size=1,
            pcp_size=8,
            interleave_size=256,
            block_size=4096,
        )
        runner = SimpleNamespace(kv_caches=[])
        with (
            patch(
                f"{_MOD}.tpu_envs.TPU_USE_RAIDEN_KV_CACHE_MANAGER", True, create=True
            ),
            patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_QWEN35_ADMISSION", True, create=True),
            patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_CONTROLLER_ADDRESS", "", create=True),
            pytest.raises(ValueError, match="TPU_RAIDEN_CONTROLLER_ADDRESS"),
        ):
            worker.register_runner(runner)

    def test_stage3_manager_owns_listener_and_uses_pcp_rank_endpoint(self):
        worker = _make_raiden_worker(
            tp_rank=0, tp_size=1, is_producer=True, dp_size=1, pcp_size=8
        )
        worker._local_raiden_transfer_rank = MagicMock(return_value=3)
        engine = _FakeAdmissionRaidenEngine()
        worker._new_raiden_manager = MagicMock(return_value=engine)
        storage = object()

        with (
            patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_TRANSFER_PARALLELISM", 8, create=True),
            patch(f"{_MOD}.dist_utils.get_p2p_wait_pull_timeout", return_value=12.0),
        ):
            result = worker._construct_raiden_transfer_engine([storage])

        assert result is engine
        worker._new_raiden_manager.assert_called_once_with(
            kv_caches=[storage],
            node_id=3,
            local_control_port=9106,
            # ceil(max_model_len=64 / (block_size=16 * PCP8)).
            max_blocks=1,
            num_slots=1,
            timeout_s=12.0,
            listener_port=0,
            parallelism=8,
        )

    @pytest.mark.parametrize(("streams", "expected"), ((0, 8), (1, 1), (4, 4), (16, 8)))
    def test_stage3_manager_streams_follow_transfer_streams_env(
        self, streams, expected
    ):
        worker = _make_raiden_worker(
            tp_rank=0, tp_size=1, is_producer=True, dp_size=1, pcp_size=8
        )
        worker._local_raiden_transfer_rank = MagicMock(return_value=3)
        engine = _FakeAdmissionRaidenEngine()
        worker._new_raiden_manager = MagicMock(return_value=engine)

        with (
            patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_TRANSFER_PARALLELISM", 8, create=True),
            patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_TRANSFER_STREAMS", streams, create=True),
            patch(f"{_MOD}.dist_utils.get_p2p_wait_pull_timeout", return_value=12.0),
        ):
            worker._construct_raiden_transfer_engine([object()])

        assert worker._new_raiden_manager.call_args.kwargs["parallelism"] == expected

    @pytest.mark.parametrize("transfer_rank", (0, 3, 7))
    def test_stage3_gdn_registration_declares_every_pcp_head_shard(self, transfer_rank):
        from vllm_torchtpu.distributed.kv_transfer.raiden.byte_spans import PoolByteSpan
        from vllm_torchtpu.distributed.kv_transfer.raiden.pool_manifest import (  # noqa: E501
            BINDING_ALIASED_RAW,
            PoolEntry,
            PoolManifest,
            RegionSpec,
        )

        # Qwen3.5-35B TP8 shard geometry with the QK pair-blocked layout:
        # every raw extent is a whole 1024-byte physical pool token.
        conv_regions = (
            RegionSpec("gdn_conv_qk", 0, 2048, 1024, 3, 1),
            RegionSpec("gdn_conv_v", 1024, 2048, 256, 3, 4),
        )
        ssm_regions = (RegionSpec("gdn_ssm", 0, 1024, 1024, 4),)
        manifest = PoolManifest(
            binding=BINDING_ALIASED_RAW,
            storages=[],
            pools=[
                PoolEntry(
                    "gdn.conv.g0",
                    "linear.0",
                    0,
                    2048,
                    8192,
                    32,
                    conv_regions,
                    "bfloat16",
                ),
                PoolEntry(
                    "gdn.ssm.g0", "linear.0", 0, 0, 4096, 32, ssm_regions, "float32"
                ),
            ],
        )
        worker = _make_raiden_worker(
            tp_rank=0, tp_size=1, is_producer=True, dp_size=1, pcp_size=8
        )
        worker._raiden_manifest = manifest
        worker._raiden_layout_fingerprint_payload = {
            "minor_to_major": [4, 3, 2, 1, 0],
            "tiles": [[4, 128], [4, 1]],
            "element_size_in_bits": 8,
        }
        worker._raiden_work_unit = SimpleNamespace(job_name="prefill")
        worker._stage3_state_group_count = 1
        facade = _FakeRaidenControllerFacade()

        registrations = worker._stage3_state_pool_spans([17], transfer_rank, 8)

        # T3.1 collapse: the state classes ride the base registration as
        # additional PoolSpanRegistrations — no derived req-ids, no
        # sibling facade calls.
        assert len(facade.register_request_blocks_calls) == 0
        assert len(registrations) == 2
        conv, ssm = registrations
        assert conv.tag == "gdn.conv.g0"
        assert conv.block_ids == (17,)
        assert conv.declared_bytes == 6144
        assert conv.spans == (
            PoolByteSpan(0, 0, 0, transfer_rank * 1024, 1024, 2048, 16384, 3),
            PoolByteSpan(0, 1024, 0, 8192 + transfer_rank * 1024, 1024, 2048, 16384, 3),
        )
        assert ssm.tag == "gdn.ssm.g0"
        assert ssm.block_ids == (17,)
        assert ssm.declared_bytes == 4096
        assert ssm.spans == (PoolByteSpan(0, 0, 0, transfer_rank * 4096, 4096),)

    @pytest.mark.parametrize(
        ("minor_to_major", "kv_layout", "admitted"),
        [
            ([5, 4, 3, 2, 1, 0], "block-major", True),
            ([4, 3, 2, 1, 0], "layer-major", True),
            ([4, 3, 2, 1, 0], "block-major", False),
            ([5, 4, 3, 2, 1, 0], "layer-major", False),
        ],
    )
    def test_stage3_gdn_registration_admits_the_fingerprinted_layout(
        self, minor_to_major, kv_layout, admitted
    ):
        from vllm_torchtpu.distributed.kv_transfer.raiden.pool_manifest import (  # noqa: E501
            BINDING_ALIASED_RAW,
            PoolEntry,
            PoolManifest,
            RegionSpec,
        )

        # In block-major layout, `block_stride_bytes` spans the full 10-region row
        # (10 * 8192 B) while `base_offset_bytes` points to the region's page offset.
        conv_regions = (
            RegionSpec("gdn_conv_qk", 0, 2048, 1024, 3, 1),
            RegionSpec("gdn_conv_v", 1024, 2048, 256, 3, 4),
        )
        ssm_regions = (RegionSpec("gdn_ssm", 0, 1024, 1024, 4),)
        manifest = PoolManifest(
            binding=BINDING_ALIASED_RAW,
            storages=[],
            pools=[
                PoolEntry(
                    "gdn.conv.g0",
                    "linear.0",
                    0,
                    3 * 8192 + 2048,
                    10 * 8192,
                    32,
                    conv_regions,
                    "bfloat16",
                ),
                PoolEntry(
                    "gdn.ssm.g0",
                    "linear.0",
                    0,
                    3 * 8192,
                    10 * 8192,
                    32,
                    ssm_regions,
                    "float32",
                ),
            ],
        )
        worker = _make_raiden_worker(
            tp_rank=0, tp_size=1, is_producer=True, dp_size=1, pcp_size=8
        )
        worker._raiden_manifest = manifest
        worker._raiden_layout_fingerprint_payload = {
            "minor_to_major": minor_to_major,
            "tiles": [[4, 128], [4, 1]],
            "element_size_in_bits": 8,
            "kv_layout": kv_layout,
        }
        worker._raiden_work_unit = SimpleNamespace(job_name="prefill")
        worker._stage3_state_group_count = 1

        if admitted:
            conv, ssm = worker._stage3_state_pool_spans([17], 0, 8)
            assert (conv.declared_bytes, ssm.declared_bytes) == (6144, 4096)
        else:
            with pytest.raises(RuntimeError, match="admitted physical layout"):
                worker._stage3_state_pool_spans([17], 0, 8)

    def test_v3_stage3_producer_registers_rank_stripe_and_releases_on_done(self):
        worker = _make_raiden_worker(
            tp_rank=0,
            tp_size=1,
            is_producer=True,
            dp_size=1,
            pcp_size=8,
            interleave_size=256,
            block_size=4096,
        )
        engine = _FakeRaidenEngine()
        engine.poll_results = [([], [], []), (["striped"], [], [])]
        facade = _FakeRaidenControllerFacade()
        unit = SimpleNamespace(
            job_name="custom-prefill",
            job_replica_id="producer-engine-rank3",
            data_name="kv.fa",
            data_replica_idx=0,
        )
        worker._raiden_transfer_engine = engine
        worker._raiden_controller_facade = facade
        worker._raiden_controller_address = "prefill-controller.test:27000"
        worker._raiden_work_unit = unit
        worker._local_raiden_transfer_rank = MagicMock(return_value=3)
        meta = TPUConnectorMetadata()
        meta.reqs_to_send["striped"] = MagicMock(
            uuid=1234,
            local_block_ids=[100, 101],
            num_tokens=65_023,
            expiration_time=1e20,
        )

        with (
            patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_TRANSFER_PARALLELISM", 8, create=True),
        ):
            worker.process_send_load(meta)
            worker.process_send_load(meta)
            assert worker.get_finished() == (set(), set())
            assert facade.complete_request_blocks_calls == []
            assert worker.get_finished() == ({"striped"}, set())

        assert len(facade.register_request_blocks_calls) == 1
        registration_call = facade.register_request_blocks_calls[0]
        assert registration_call["req_id"] == "striped"
        assert registration_call["uuid"] == 1234
        assert registration_call["unit"] is unit
        assert registration_call["block_ids"] == [100, 101]
        # The declared source map rides the registration and is generated by
        # the kernel's own layout function, lowered to the byte-span IR
        # (the default plan vocabulary since the M4 cutover).
        from vllm_torchtpu.distributed.kv_transfer.raiden.byte_spans import (
            lower_fa_spans,
        )

        expected_registration = lower_fa_spans(
            num_tokens=65_023,
            transfer_rank=3,
            parallelism=8,
            interleave_tokens=256,
            page_tokens=4096,
            token_bytes=1024,
            block_ids=[100, 101],
        )
        assert registration_call["pool_spans"] == [expected_registration]
        assert expected_registration.declared_bytes <= 2 * 4096 * 1024
        assert all(
            span.src_offset_bytes + span.size_bytes <= 4096 * 1024
            for span in expected_registration.spans
        )
        assert facade.complete_request_blocks_calls == [
            {
                "req_id": "striped",
                "uuid": 1234,
                "unit": unit,
            }
        ]
        assert worker._stage3_registered_sends == {}
        worker.process_send_load(meta)
        assert worker.get_finished() == (set(), set())
        assert len(facade.register_request_blocks_calls) == 1

    def test_v3_stage3_late_registration_cancellation_is_local_terminal(self):
        worker = _make_raiden_worker(
            tp_rank=0,
            tp_size=1,
            is_producer=True,
            dp_size=1,
            pcp_size=8,
            block_size=4096,
        )
        engine = _FakeRaidenEngine()
        engine.poll_results = [([], [], []), ([], [], [])]
        facade = _FakeRaidenControllerFacade()
        facade.register_request_blocks = MagicMock(
            side_effect=RuntimeError(
                "Remote Controller Server execution failed: Request block "
                "registration was cancelled for req_id=late-rank, uuid=2468"
            )
        )
        worker._raiden_transfer_engine = engine
        worker._raiden_controller_facade = facade
        worker._raiden_controller_address = "prefill-controller.test:27000"
        worker._raiden_work_unit = SimpleNamespace(job_name="prefill")
        worker._local_raiden_transfer_rank = MagicMock(return_value=7)
        meta = TPUConnectorMetadata()
        meta.reqs_to_send["late-rank"] = MagicMock(
            uuid=2468,
            local_block_ids=[90, 91],
            num_tokens=65_023,
            expiration_time=time.time() - 1.0,
        )

        with (
            patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_TRANSFER_PARALLELISM", 8, create=True),
            patch(f"{_MOD}.dist_utils.get_p2p_wait_pull_timeout", return_value=30.0),
        ):
            worker.process_send_load(meta)
            # Replays both before and after reporting the terminal vote are
            # local no-ops and never retry the rejected controller RPC.
            worker.process_send_load(meta)
            assert worker.get_finished() == ({"late-rank"}, set())
            worker.process_send_load(meta)
            assert worker.get_finished() == (set(), set())

        facade.register_request_blocks.assert_called_once_with(
            req_id="late-rank",
            uuid=2468,
            unit=worker._raiden_work_unit,
            block_ids=[90, 91],
            pool_spans=ANY,
        )
        assert worker._stage3_registered_sends == {}
        tombstone = worker._stage3_terminal_sends["late-rank"]
        assert tombstone.uuid == 2468
        assert tombstone.local_block_ids == (90, 91)
        assert tombstone.num_tokens == 65_023
        assert tombstone.expiration_time > time.time()
        assert worker._stage3_terminal_cleanup == {}
        assert facade.complete_request_blocks_calls == []
        assert facade.cancel_request_blocks_calls == []

    @pytest.mark.parametrize(
        "registration_error",
        (
            RuntimeError("controller unavailable"),
            ValueError("Request block registration is already claimed"),
        ),
    )
    def test_v3_stage3_non_cancellation_registration_error_propagates(
        self, registration_error
    ):
        worker = _make_raiden_worker(
            tp_rank=0,
            tp_size=1,
            is_producer=True,
            dp_size=1,
            pcp_size=8,
            block_size=4096,
        )
        worker._raiden_transfer_engine = _FakeRaidenEngine()
        facade = _FakeRaidenControllerFacade()
        facade.register_request_blocks = MagicMock(side_effect=registration_error)
        worker._raiden_controller_facade = facade
        worker._raiden_controller_address = "prefill-controller.test:27000"
        worker._raiden_work_unit = SimpleNamespace(job_name="prefill")
        worker._local_raiden_transfer_rank = MagicMock(return_value=7)
        meta = TPUConnectorMetadata()
        meta.reqs_to_send["registration-error"] = MagicMock(
            uuid=2469,
            local_block_ids=[92, 93],
            num_tokens=65_023,
            expiration_time=1e20,
        )

        with (
            patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_TRANSFER_PARALLELISM", 8, create=True),
            pytest.raises(type(registration_error), match=str(registration_error)),
        ):
            worker.process_send_load(meta)

        assert worker._stage3_registered_sends == {}
        assert worker._stage3_terminal_sends == {}
        assert worker._done_sending == set()
        assert facade.complete_request_blocks_calls == []
        assert facade.cancel_request_blocks_calls == []

    @pytest.mark.parametrize(
        ("transfer_rank", "expected_ids"),
        ((0, [77]), (1, [77]), (2, [77]), (7, [77])),
    )
    def test_v3_stage3_partial_pcp_group_registers_rank_prefix(
        self, transfer_rank, expected_ids
    ):
        worker = _make_raiden_worker(
            tp_rank=0,
            tp_size=1,
            is_producer=True,
            dp_size=1,
            pcp_size=8,
            block_size=4096,
        )
        engine = _FakeRaidenEngine()
        engine.poll_results = [([], [], [])]
        worker._raiden_transfer_engine = engine
        facade = _FakeRaidenControllerFacade()
        worker._raiden_controller_facade = facade
        worker._raiden_controller_address = "prefill-controller.test:27000"
        worker._raiden_work_unit = SimpleNamespace(job_name="prefill")
        worker._local_raiden_transfer_rank = MagicMock(return_value=transfer_rank)
        meta = TPUConnectorMetadata()
        # 4,097 logical tokens span two complete 2,048-token interleave cycles
        # plus rank 0's first token in cycle 2. Every PCP rank therefore owns
        # live bytes in the shared scheduler block.
        meta.reqs_to_send["partial"] = MagicMock(
            uuid=4321, local_block_ids=[77], num_tokens=4097, expiration_time=1e20
        )

        with (
            patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_TRANSFER_PARALLELISM", 8, create=True),
        ):
            worker.process_send_load(meta)
            done_sending, done_recving = worker.get_finished()
            worker.process_send_load(meta)
            replay_done = worker.get_finished()

        assert len(facade.register_request_blocks_calls) == 1
        registration_call = facade.register_request_blocks_calls[0]
        assert registration_call["req_id"] == "partial"
        assert registration_call["uuid"] == 4321
        assert registration_call["unit"] is worker._raiden_work_unit
        assert registration_call["block_ids"] == expected_ids
        declared = sum(
            span.size_bytes // 1024
            for entry in registration_call["pool_spans"]
            for span in entry.spans
        )
        assert declared <= len(expected_ids) * 4096
        if expected_ids:
            assert declared > (len(expected_ids) - 1) * 4096
        else:
            assert registration_call["pool_spans"] == []
        assert done_sending == ({"partial"} if not expected_ids else set())
        assert done_recving == set()
        assert replay_done == (set(), set())
        assert facade.complete_request_blocks_calls == (
            [
                {
                    "req_id": "partial",
                    "uuid": 4321,
                    "unit": worker._raiden_work_unit,
                }
            ]
            if not expected_ids
            else []
        )

    @pytest.mark.parametrize("perf_counter_s", [1.0, 1_700_000_000.0 + 7 * 86400])
    def test_v3_stage3_unconsumed_send_cancels_only_if_unclaimed(self, perf_counter_s):
        worker = _make_raiden_worker(
            tp_rank=0,
            tp_size=1,
            is_producer=True,
            dp_size=1,
            pcp_size=8,
            block_size=4096,
        )
        engine = _FakeRaidenEngine()
        engine.poll_results = [([], [], [])]
        facade = _FakeRaidenControllerFacade()
        worker._raiden_transfer_engine = engine
        worker._raiden_controller_facade = facade
        worker._raiden_controller_address = "prefill-controller.test:27000"
        worker._raiden_work_unit = SimpleNamespace(job_name="prefill")
        worker._local_raiden_transfer_rank = MagicMock(return_value=0)
        wall_time_s = 1_700_000_000.0
        meta = TPUConnectorMetadata()
        meta.reqs_to_send["unconsumed"] = MagicMock(
            uuid=765,
            local_block_ids=[12],
            num_tokens=1,
            expiration_time=wall_time_s + 10.0,
        )

        with (
            patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_TRANSFER_PARALLELISM", 8, create=True),
            patch(f"{_MOD}.time.time", return_value=wall_time_s) as wall_clock,
            patch(f"{_MOD}.time.perf_counter", return_value=perf_counter_s),
        ):
            worker.process_send_load(meta)
            assert worker.get_finished() == (set(), set())
            assert facade.cancel_request_blocks_calls == []
            wall_clock.return_value = wall_time_s + 11.0
            assert worker.get_finished() == ({"unconsumed"}, set())

        assert facade.cancel_request_blocks_calls == [
            {
                "req_id": "unconsumed",
                "uuid": 765,
            }
        ]
        assert facade.complete_request_blocks_calls == []
        assert worker._stage3_registered_sends == {}

    def test_v3_stage3_cross_host_send_does_not_expire_under_perf_counter_skew(
        self,
    ):
        producer = _make_raiden_scheduler(is_producer=True, block_size=4096, pcp_size=8)
        req = MagicMock()
        req.request_id = "cross-host-req"
        req.prompt_token_ids = [0] * 32_768
        req.num_prompt_tokens = 32_768
        req.num_computed_tokens = 32_768
        req.status = RequestStatus.FINISHED_LENGTH_CAPPED

        worker = _make_raiden_worker(
            tp_rank=0,
            tp_size=1,
            is_producer=True,
            dp_size=1,
            pcp_size=8,
            block_size=4096,
        )
        engine = _FakeRaidenEngine()
        engine.poll_results = [([], [], [])]
        facade = _FakeRaidenControllerFacade()
        worker._raiden_transfer_engine = engine
        worker._raiden_controller_facade = facade
        worker._raiden_controller_address = "prefill-controller.test:27000"
        worker._raiden_work_unit = SimpleNamespace(job_name="prefill")
        worker._local_raiden_transfer_rank = MagicMock(return_value=0)

        with (
            patch(
                f"{_MOD}.tpu_envs.TPU_RAIDEN_CONTROLLER_ADDRESS",
                "prefill-controller.test:27000",
                create=True,
            ),
            patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_TRANSFER_PARALLELISM", 8, create=True),
            patch(f"{_MOD}.get_uuid", return_value=766),
            patch(f"{_MOD}.dist_utils.get_p2p_wait_pull_timeout", return_value=30.0),
        ):
            # Host A (Prefill Scheduler): recently booted (perf_counter=100s).
            with (
                patch(f"{_MOD}.time.perf_counter", return_value=100.0),
                patch(f"{_MOD}.time.time", return_value=1_700_000_000.0),
            ):
                delay, _ = producer.request_finished(req, [12])
                assert delay
                meta = producer.build_connector_meta()

            # Host B (Prefill Worker): 1s later in wall clock, but 7 days uptime
            # (perf_counter=604800s).
            with (
                patch(f"{_MOD}.time.perf_counter", return_value=604_800.0),
                patch(f"{_MOD}.time.time", return_value=1_700_000_001.0),
            ):
                worker.process_send_load(meta)
                assert worker.get_finished() == (set(), set())

        assert facade.cancel_request_blocks_calls == []
        assert "cross-host-req" in worker._stage3_registered_sends

    def test_v3_stage3_claimed_send_cannot_expire_under_active_transfer(self):
        worker = _make_raiden_worker(
            tp_rank=0,
            tp_size=1,
            is_producer=True,
            dp_size=1,
            pcp_size=8,
            block_size=4096,
        )
        engine = _FakeRaidenEngine()
        engine.poll_results = [([], [], [])]
        facade = _FakeRaidenControllerFacade()
        facade.cancel_request_blocks_result = False
        worker._raiden_transfer_engine = engine
        worker._raiden_controller_facade = facade
        worker._raiden_controller_address = "prefill-controller.test:27000"
        worker._raiden_work_unit = SimpleNamespace(job_name="prefill")
        worker._local_raiden_transfer_rank = MagicMock(return_value=0)
        meta = TPUConnectorMetadata()
        meta.reqs_to_send["claimed"] = MagicMock(
            uuid=766,
            local_block_ids=[13],
            num_tokens=1,
            expiration_time=time.time() - 1.0,
        )

        with (
            patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_TRANSFER_PARALLELISM", 8, create=True),
        ):
            worker.process_send_load(meta)
            assert worker.get_finished() == (set(), set())

        assert facade.cancel_request_blocks_calls == [
            {
                "req_id": "claimed",
                "uuid": 766,
            }
        ]
        assert "claimed" in worker._stage3_registered_sends
        assert facade.complete_request_blocks_calls == []

    def test_v4_stage3_retries_only_missing_d5_registration(self):
        facade = MagicMock()
        facade.start_transfer.side_effect = (
            RuntimeError("Missing producer block registration for rank 7"),
            True,
        )

        with (
            patch(f"{_MOD}.dist_utils.get_p2p_wait_pull_timeout", return_value=30.0),
            patch(f"{_MOD}.time.sleep") as sleep,
        ):
            accepted = TPURaidenConnectorWorker._start_stage3_transfer_with_d5_retry(
                facade, req_id="d5-race", uuid=987
            )

        assert accepted is True
        assert facade.start_transfer.call_count == 2
        sleep.assert_called_once_with(0.01)

        facade.start_transfer.reset_mock()
        facade.start_transfer.side_effect = RuntimeError("fingerprint mismatch")
        with (
            patch(f"{_MOD}.dist_utils.get_p2p_wait_pull_timeout", return_value=30.0),
            pytest.raises(RuntimeError, match="fingerprint mismatch"),
        ):
            TPURaidenConnectorWorker._start_stage3_transfer_with_d5_retry(
                facade, req_id="not-retryable", uuid=988
            )
        facade.start_transfer.assert_called_once()

    @pytest.mark.parametrize("hybrid", [False, True])
    def test_stage3_consumer_clip_kwarg_reflects_skip_tokens(self, hybrid):
        worker = _make_raiden_worker(
            is_producer=False, block_size=1024, tp_rank=0, tp_size=1
        )
        worker._stage3_state_group_count = 1 if hybrid else 0
        worker._raiden_work_unit = MagicMock()
        facade = MagicMock()
        facade.start_transfer.return_value = True
        worker._stage3_source_facades["prefill-controller.test:27000"] = facade
        common = dict(
            num_tokens=4095,
            src_controller_address="prefill-controller.test:27000",
            src_job_name="prefill",
            src_engine_id="producer-engine",
            src_data_replica_idx=0,
            src_parallelism=8,
            mamba_state_block_ids=[11] if hybrid else None,
        )
        meta = TPUConnectorMetadata()
        meta.reqs_to_load["dst-suffix"] = LoadMeta(
            uuid=997,
            source_req_id="src-suffix",
            local_block_ids=[52, 53],
            skip_tokens=2048,
            **common,
        )
        meta.reqs_to_load["dst-full"] = LoadMeta(
            uuid=998,
            source_req_id="src-full",
            local_block_ids=[50, 51, 52, 53],
            **common,
        )

        with (
            patch.object(
                worker,
                "_require_stage3_controller",
                return_value=(MagicMock(), "10.0.0.2:28000"),
            ),
            patch.object(
                worker, "_stage3_source_work_units", return_value=[MagicMock()]
            ),
            patch.object(worker, "_raiden_hbm_memory_type", MagicMock(return_value=3)),
            patch.object(worker, "_stage3_fa_token_bytes", return_value=64),
        ):
            worker._submit_stage3_loads(meta, MagicMock())
            _flush_stage3_submits(worker)

        assert facade.start_transfer.call_count == 2
        # Submit workers run concurrently, so match the calls by uuid rather
        # than by execution order.
        by_uuid = {
            call.kwargs["uuid"]: call.kwargs
            for call in facade.start_transfer.call_args_list
        }
        clipped = by_uuid[997]
        assert clipped["dst_skip_bytes"] == ([131072, 0, 0] if hybrid else [131072])
        assert clipped["dst_device_block_ids"] == (
            [52, 53, 11, 11] if hybrid else [52, 53]
        )
        assert clipped["dst_block_counts"] == ([2, 1, 1] if hybrid else [2])
        assert clipped["transfer_pool_tags"] == (
            ["fa", "gdn.conv.g0", "gdn.ssm.g0"] if hybrid else ["fa"]
        )
        assert clipped["num_tokens"] == 4095
        assert worker._stage3_submitted_loads["dst-suffix"] == 997
        assert worker._load_block_ids["dst-suffix"] == [52, 53]
        # Skip-free submissions must stay byte-identical on the wire: the
        # kwarg is omitted entirely rather than passed as zeros.
        unclipped = by_uuid[998]
        assert "dst_skip_bytes" not in unclipped
        assert unclipped["dst_device_block_ids"] == (
            [50, 51, 52, 53, 11, 11] if hybrid else [50, 51, 52, 53]
        )

    @pytest.mark.parametrize(("tp_rank", "tp_size"), [(0, 1), (0, 2), (1, 2)])
    @pytest.mark.parametrize("report_completion", [False, True])
    def test_stage3_release_only_meta_cancels_producer_registration(
        self, tp_rank, tp_size, report_completion
    ):
        worker = _make_raiden_worker(
            tp_rank=tp_rank,
            tp_size=tp_size,
            is_producer=False,
            block_size=1024,
            architecture="KimiK3ForConditionalGeneration" if tp_size > 1 else None,
        )
        worker._raiden_work_unit = MagicMock()
        facade = MagicMock()
        facade.cancel_request_blocks_if_unclaimed.return_value = True
        worker._stage3_source_facades["prefill-controller.test:27000"] = facade
        meta = TPUConnectorMetadata()
        meta.reqs_to_load["dst-hit"] = LoadMeta(
            uuid=999,
            source_req_id="src-hit",
            local_block_ids=[],
            num_tokens=2047,
            src_controller_address="prefill-controller.test:27000",
            src_job_name="prefill",
            src_engine_id="producer-engine",
            src_data_replica_idx=0,
            src_parallelism=8,
            release_only=True,
            report_completion=report_completion,
        )

        with (
            patch.object(
                worker,
                "_require_stage3_controller",
                return_value=(MagicMock(), "10.0.0.2:28000"),
            ),
            patch(f"{_MOD}.get_tp_group", return_value=MagicMock()),
        ):
            worker._submit_stage3_loads(meta, MagicMock())
            _flush_stage3_submits(worker)

        if tp_rank == 0:
            facade.cancel_request_blocks_if_unclaimed.assert_called_once_with(
                req_id="src-hit", uuid=999
            )
        else:
            facade.cancel_request_blocks_if_unclaimed.assert_not_called()
        facade.start_transfer.assert_not_called()
        assert worker._done_recving == ({"dst-hit"} if report_completion else set())
        assert worker._stage3_submitted_loads == {}
        assert "dst-hit" not in worker._load_block_ids

    def test_stage3_fail_only_meta_reports_a_load_error(self):
        worker = _make_raiden_worker(tp_rank=0, tp_size=1, is_producer=False)
        worker._raiden_work_unit = MagicMock()
        worker._raiden_transfer_engine = _FakeRaidenEngine()
        worker._raiden_transfer_engine.poll_results = []
        facade = MagicMock()
        facade.cancel_request_blocks_if_unclaimed.return_value = True
        worker._stage3_source_facades["prefill-controller.test:27000"] = facade
        meta = TPUConnectorMetadata()
        meta.reqs_to_load["dst-fail"] = LoadMeta(
            uuid=999,
            source_req_id="src-fail",
            local_block_ids=[7, 8],
            num_tokens=2047,
            src_controller_address="prefill-controller.test:27000",
            src_job_name="prefill",
            src_engine_id="producer-engine",
            src_data_replica_idx=0,
            src_parallelism=8,
            fail_only=True,
        )

        with (
            patch.object(
                worker,
                "_require_stage3_controller",
                return_value=(MagicMock(), "10.0.0.2:28000"),
            ),
        ):
            worker._submit_stage3_loads(meta, MagicMock())
            _flush_stage3_submits(worker)
            assert worker.get_finished() == (set(), {"dst-fail"})

        assert worker.get_block_ids_with_load_errors() == {7, 8}
        facade.cancel_request_blocks_if_unclaimed.assert_called_once_with(
            req_id="src-fail", uuid=999
        )
        facade.start_transfer.assert_not_called()

    def test_stage3_source_binding_conflict_fails_the_load(self):
        worker = _make_raiden_worker(tp_rank=0, tp_size=1, is_producer=False)
        worker._raiden_work_unit = MagicMock()
        worker._bind_stage3_request_ids("dst-a", "shared-src")
        meta = self._make_stage3_load_meta("dst-b", "shared-src", 999, [7, 8])

        with patch.object(
            worker,
            "_require_stage3_controller",
            return_value=(MagicMock(), "10.0.0.2:28000"),
        ):
            worker._submit_stage3_loads(meta, MagicMock())

        assert worker._failed_recving == {"dst-b"}
        assert worker.get_block_ids_with_load_errors() == {7, 8}
        assert worker._stage3_submitted_loads == {}

    def test_stage3_release_skips_an_unreachable_controller(self):
        worker = _make_raiden_worker(tp_rank=0, tp_size=1, is_producer=False)
        worker._new_raiden_controller_facade = MagicMock(
            side_effect=ValueError("bad address")
        )
        req_meta = LoadMeta(
            uuid=999,
            source_req_id="src",
            local_block_ids=[],
            num_tokens=0,
            src_controller_address="::garbage::",
            src_job_name="",
            src_engine_id="",
            src_data_replica_idx=0,
            src_parallelism=0,
            release_only=True,
            report_completion=True,
        )

        worker._stage3_release_producer_registration("dst", req_meta)

        assert worker._done_recving == {"dst"}

    @pytest.mark.parametrize("meta_report_completion", [False, True])
    def test_stage3_inline_load_does_not_wait_on_release_only_entries(
        self, monkeypatch, meta_report_completion
    ):
        # A release-only entry arms no receiver and never reaches the native
        # manager, so (as on the legacy path) the inline wait must not block
        # the model step on it, nor leave a suppression record behind.
        monkeypatch.setitem(vars(tpu_envs), "TPU_KV_RESHARD_TRANSPORT", "raiden")
        worker = _make_raiden_worker(tp_rank=0, tp_size=1, is_producer=False)
        worker._raiden_work_unit = MagicMock()
        worker._raiden_transfer_engine = _FakeRaidenEngine()
        worker._raiden_transfer_engine.poll_results = []
        facade = MagicMock()
        facade.cancel_request_blocks_if_unclaimed.return_value = True
        worker._stage3_source_facades["prefill-controller.test:27000"] = facade
        meta = TPUConnectorMetadata()
        meta.reqs_to_load["dst-release"] = LoadMeta(
            uuid=999,
            source_req_id="src-release",
            local_block_ids=[],
            num_tokens=2047,
            src_controller_address="prefill-controller.test:27000",
            src_job_name="prefill",
            src_engine_id="producer-engine",
            src_data_replica_idx=0,
            src_parallelism=8,
            release_only=True,
            report_completion=meta_report_completion,
        )
        now_s = [100.0]

        def _fake_time():
            now_s[0] += 1.0
            return now_s[0]

        monkeypatch.setattr(f"{_MOD}.dist_utils.get_p2p_wait_pull_timeout", lambda: 2.0)
        monkeypatch.setattr(f"{_MOD}.time.time", _fake_time)
        monkeypatch.setattr(f"{_MOD}.time.sleep", lambda _s: None)

        with (
            patch.object(
                worker,
                "_require_stage3_controller",
                return_value=(MagicMock(), "10.0.0.2:28000"),
            ),
            patch(f"{_MOD}.logger.warning") as warn_log,
        ):
            worker.process_send_load(
                meta, wait_for_completion=True, report_completion=False
            )

        assert warn_log.call_count == 0
        facade.cancel_request_blocks_if_unclaimed.assert_called_once_with(
            req_id="src-release", uuid=999
        )
        # Only the entry's own report_completion governs its terminal.
        assert worker._suppress_done_recving == set()
        assert worker.get_finished() == (
            set(),
            {"dst-release"} if meta_report_completion else set(),
        )
        assert worker._suppress_done_recving == set()

    @staticmethod
    def _make_stage3_load_meta(
        destination_req_id, source_req_id, uuid, local_block_ids
    ):
        meta = TPUConnectorMetadata()
        meta.reqs_to_load[destination_req_id] = LoadMeta(
            uuid=uuid,
            source_req_id=source_req_id,
            local_block_ids=local_block_ids,
            num_tokens=2048,
            src_controller_address="prefill-controller.test:27000",
            src_job_name="prefill",
            src_engine_id="producer-engine",
            src_data_replica_idx=0,
            src_parallelism=8,
        )
        return meta

    @pytest.mark.parametrize("prearm_failure", [False, True])
    def test_qwen_tp_submits_are_serial_without_blocking_model_step(
        self, prearm_failure
    ):
        worker = _make_raiden_worker(
            is_producer=False, tp_rank=0, tp_size=2, block_size=1024
        )
        worker._raiden_work_unit = MagicMock()
        worker._raiden_transfer_engine = engine = _FakeRaidenEngine()
        engine.poll_results = []
        gate, entered, returned, fast_done = (threading.Event() for _ in range(4))
        errors = []

        def transfer(**kwargs):
            if kwargs["req_id"] == "src-slow":
                entered.set()
                assert gate.wait(10), "test did not release the controller RPC"
                if prearm_failure:
                    raise RuntimeError(
                        "Control RPC connection failed before sending request to "
                        "prefill-controller.test:27000"
                    )
            else:
                fast_done.set()
            return True

        facade = MagicMock()
        facade.start_transfer.side_effect = transfer
        worker._stage3_source_facades["prefill-controller.test:27000"] = facade
        slow = self._make_stage3_load_meta("dst-slow", "src-slow", 1001, [7, 8])
        fast = self._make_stage3_load_meta("dst-fast", "src-fast", 1002, [9, 10])
        group = SimpleNamespace(
            world_size=2, cpu_group=object(), broadcast_object=lambda obj, src: obj
        )

        def submit_slow():
            try:
                worker._submit_stage3_loads(slow, engine)
            except BaseException as exc:
                errors.append(exc)
            finally:
                returned.set()

        with (
            patch(f"{_MOD}.get_tp_group", return_value=group),
            patch.object(worker, "_stage3_tp_group", return_value=group),
            patch(
                f"{_MOD}.min_over_group",
                side_effect=lambda value, cpu_group: value,
            ),
            patch.object(
                worker,
                "_require_stage3_controller",
                return_value=(MagicMock(), "10.0.0.2:28000"),
            ),
            patch.object(
                worker, "_stage3_source_work_units", return_value=[MagicMock()]
            ),
            patch.object(
                worker,
                "_raiden_destination_work_units",
                return_value=[MagicMock(), MagicMock()],
            ),
            patch.object(worker, "_raiden_hbm_memory_type", return_value=3),
        ):
            step = threading.Thread(target=submit_slow)
            step.start()
            try:
                assert entered.wait(2), "the slow control RPC was not entered"
                assert returned.wait(1), "control RPC blocked the model step"
                assert not errors
                worker._submit_stage3_loads(fast, engine)
                # Parallel coordinate RPCs can arm A on TP0 and B on TP1,
                # each exhausting the slots needed by its sibling. Preserve
                # the old TP submit order while both model steps stay free.
                assert not fast_done.wait(0.2), "TP receiver arms overlapped"
                assert worker.get_finished() == (set(), set())
                assert worker._stage3_inflight_submits == {"dst-slow", "dst-fast"}
            finally:
                gate.set()
                step.join(5)
                _flush_stage3_submits(worker)
            assert not step.is_alive()
            assert not errors
            assert fast_done.is_set() is not prearm_failure
            failed = {"dst-slow", "dst-fast"} if prearm_failure else set()
            accepted = {"dst-slow", "dst-fast"} - failed
            assert worker.get_finished() == (set(), failed)
            assert worker._stage3_controller_accepted == accepted
            assert worker.get_block_ids_with_load_errors() == (
                {7, 8, 9, 10} if prearm_failure else set()
            )
            assert facade.start_transfer.call_count == (1 if prearm_failure else 2)
            if not prearm_failure:
                engine.poll_results = [([], ["src-slow", "src-fast"], [])]
                assert worker.get_finished() == (set(), accepted)

    def test_stage3_async_submit_defers_native_terminal_until_outcome(self):
        worker = _make_raiden_worker(
            is_producer=False, tp_rank=0, tp_size=1, block_size=1024
        )
        worker._raiden_work_unit = MagicMock()
        engine = _FakeRaidenEngine()
        # The armed receiver completes while the coordination RPC is still
        # blocked on the source controller.
        engine.poll_results = [([], ["src-slow"], []), ([], [], [])]
        worker._raiden_transfer_engine = engine
        rpc_gate = threading.Event()
        facade = MagicMock()
        facade.start_transfer.side_effect = lambda **kwargs: rpc_gate.wait(10.0)
        worker._stage3_source_facades["prefill-controller.test:27000"] = facade
        meta = self._make_stage3_load_meta("dst-slow", "src-slow", 1001, [7, 8])

        with (
            patch.object(
                worker,
                "_require_stage3_controller",
                return_value=(MagicMock(), "10.0.0.2:28000"),
            ),
            patch.object(
                worker, "_stage3_source_work_units", return_value=[MagicMock()]
            ),
            patch.object(worker, "_raiden_hbm_memory_type", MagicMock(return_value=3)),
        ):
            worker._submit_stage3_loads(meta, MagicMock())
            # The step thread is not blocked on the in-flight RPC.
            assert "dst-slow" in worker._stage3_inflight_submits
            # The native terminal is parked, not dropped and not reported.
            assert worker.get_finished() == (set(), set())
            assert worker._stage3_deferred_native_failures == {"dst-slow": False}
            rpc_gate.set()
            _flush_stage3_submits(worker)
            assert worker.get_finished() == (set(), {"dst-slow"})
            assert worker._stage3_deferred_native_failures == {}
            assert worker._stage3_inflight_submits == set()
        assert worker.get_block_ids_with_load_errors() == set()

    @pytest.mark.parametrize("queued", [False, True])
    def test_stage3_async_submit_keeps_blocks_until_rpc_settles(self, queued):
        worker = _make_raiden_worker(
            is_producer=False, tp_rank=0, tp_size=1, block_size=1024
        )
        worker._raiden_work_unit = MagicMock()
        engine = _FakeRaidenEngine()
        engine.poll_results = []
        worker._raiden_transfer_engine = engine
        rpc_gate, entered = threading.Event(), threading.Event()
        start_workers = worker._ensure_stage3_submit_workers

        def transfer(**kwargs):
            entered.set()
            return rpc_gate.wait(10.0)

        facade = MagicMock()
        facade.start_transfer.side_effect = transfer
        worker._stage3_source_facades["prefill-controller.test:27000"] = facade
        meta = self._make_stage3_load_meta("dst-hang", "src-hang", 1002, [9, 10])

        with (
            patch.object(
                worker,
                "_ensure_stage3_submit_workers",
                side_effect=None if queued else start_workers,
            ),
            patch(f"{_MOD}.dist_utils.get_p2p_wait_pull_timeout", return_value=0.0),
            patch.object(
                worker,
                "_require_stage3_controller",
                return_value=(MagicMock(), "10.0.0.2:28000"),
            ),
            patch.object(
                worker, "_stage3_source_work_units", return_value=[MagicMock()]
            ),
            patch.object(worker, "_raiden_hbm_memory_type", MagicMock(return_value=3)),
        ):
            worker._submit_stage3_loads(meta, MagicMock())
            try:
                if not queued:
                    assert entered.wait(2)
                # Enqueue age cannot prove that a queued/running RPC has
                # stopped accessing these blocks, even after scheduler abort.
                assert worker.get_finished({"dst-hang"}) == (set(), set())
                assert worker.get_block_ids_with_load_errors() == set()
                assert "dst-hang" in worker._stage3_inflight_submits
                assert worker._load_block_ids["dst-hang"] == [9, 10]
            finally:
                rpc_gate.set()
                start_workers()
                _flush_stage3_submits(worker)
            engine.poll_results = [([], ["src-hang"], [])]
            assert worker.get_finished() == (set(), {"dst-hang"})
        assert facade.start_transfer.call_count == (0 if queued else 1)

    def _park_missing_registration_load(
        self, worker, facade_side_effect, registration_wait_s
    ):
        """Submits one load whose first coordination attempt reports a
        missing producer registration and returns the facade."""
        worker._raiden_work_unit = MagicMock()
        engine = _FakeRaidenEngine()
        engine.poll_results = []
        worker._raiden_transfer_engine = engine
        facade = MagicMock()
        facade.start_transfer.side_effect = facade_side_effect
        worker._stage3_source_facades["prefill-controller.test:27000"] = facade
        meta = self._make_stage3_load_meta("dst-late", "src-late", 1003, [11, 12])
        with (
            patch(
                f"{_MOD}.dist_utils.get_stage3_deferred_submit_enabled",
                return_value=True,
            ),
            patch(
                f"{_MOD}.dist_utils.get_stage3_registration_wait_s",
                return_value=registration_wait_s,
            ),
            patch.object(
                worker,
                "_require_stage3_controller",
                return_value=(MagicMock(), "10.0.0.2:28000"),
            ),
            patch.object(
                worker, "_stage3_source_work_units", return_value=[MagicMock()]
            ),
            patch.object(worker, "_raiden_hbm_memory_type", MagicMock(return_value=3)),
        ):
            worker._submit_stage3_loads(meta, MagicMock())
            _flush_stage3_submits(worker)
        return engine, facade

    def test_stage3_unreachable_source_skips_rpcs_only_for_that_source(self):
        worker = _make_raiden_worker(
            is_producer=False, tp_rank=0, tp_size=1, block_size=1024
        )
        engine, facade = self._park_missing_registration_load(
            worker,
            [
                RuntimeError(
                    "Control RPC connection failed before sending request to "
                    "prefill-controller.test:27000"
                )
            ],
            registration_wait_s=30.0,
        )
        healthy = MagicMock()
        healthy.start_transfer.return_value = True
        worker._stage3_source_facades["healthy-prefill.test:27000"] = healthy
        dead_meta = self._make_stage3_load_meta("dst-2", "src-2", 1005, [21, 22])
        healthy_meta = self._make_stage3_load_meta("dst-3", "src-3", 1006, [31])
        healthy_meta.reqs_to_load[
            "dst-3"
        ].src_controller_address = "healthy-prefill.test:27000"
        with (
            patch.object(
                worker,
                "_require_stage3_controller",
                return_value=(MagicMock(), "10.0.0.2:28000"),
            ),
            patch.object(
                worker, "_stage3_source_work_units", return_value=[MagicMock()]
            ),
            patch.object(worker, "_raiden_hbm_memory_type", MagicMock(return_value=3)),
        ):
            assert worker.get_finished() == (set(), {"dst-late"})
            worker._submit_stage3_loads(dead_meta, engine)
            worker._submit_stage3_loads(healthy_meta, engine)
            _flush_stage3_submits(worker)
            assert worker.get_finished() == (set(), {"dst-2"})
            assert worker.get_block_ids_with_load_errors() == {11, 12, 21, 22}
            assert "dst-3" in worker._stage3_controller_accepted
        assert facade.start_transfer.call_count == 1
        assert healthy.start_transfer.call_count == 1

    def test_stage3_stock_connect_timeout_skips_later_rpcs_but_holds_its_load(
        self,
    ):
        worker = _make_raiden_worker(
            is_producer=False, tp_rank=0, tp_size=1, block_size=1024
        )
        engine, facade = self._park_missing_registration_load(
            worker,
            [
                RuntimeError(
                    "Timeout (300s) failed to connect to robust endpoint "
                    "prefill-controller.test:27000: connect failed to "
                    "prefill-controller.test:27000: Connection refused"
                )
            ],
            registration_wait_s=30.0,
        )
        dead_meta = self._make_stage3_load_meta("dst-2", "src-2", 1005, [21, 22])
        with (
            patch.object(
                worker,
                "_require_stage3_controller",
                return_value=(MagicMock(), "10.0.0.2:28000"),
            ),
            patch.object(
                worker, "_stage3_source_work_units", return_value=[MagicMock()]
            ),
            patch.object(worker, "_raiden_hbm_memory_type", MagicMock(return_value=3)),
        ):
            assert worker.get_finished() == (set(), set())
            assert worker._stage3_receive_waits["dst-late"].uncertain
            assert worker._load_block_ids["dst-late"] == [11, 12]
            worker._submit_stage3_loads(dead_meta, engine)
            _flush_stage3_submits(worker)
            assert worker.get_finished() == (set(), {"dst-2"})
            assert worker.get_block_ids_with_load_errors() == {21, 22}
        assert facade.start_transfer.call_count == 1

    def test_stage3_async_submit_parks_missing_registration_then_retries(self):
        worker = _make_raiden_worker(
            is_producer=False, tp_rank=0, tp_size=1, block_size=1024
        )
        engine, facade = self._park_missing_registration_load(
            worker,
            [
                RuntimeError("Missing producer block registration for rank 3"),
                True,
            ],
            registration_wait_s=30.0,
        )
        # The missing-registration outcome parks the request instead of
        # failing it; nothing is reported and no block is invalidated.
        assert worker.get_finished() == (set(), set())
        assert "dst-late" in worker._stage3_pending_submits
        assert "dst-late" not in worker._stage3_inflight_submits
        assert worker.get_block_ids_with_load_errors() == set()
        # Re-attempts are paced by the interval; once it has elapsed the
        # next step re-dispatches the prepared call to a submit worker.
        with patch(f"{_MOD}._STAGE3_REGISTRATION_REATTEMPT_MIN_INTERVAL_S", 0.0):
            assert worker.get_finished() == (set(), set())
        assert "dst-late" not in worker._stage3_pending_submits
        assert "dst-late" in worker._stage3_inflight_submits
        _flush_stage3_submits(worker)
        engine.poll_results = [([], ["src-late"], [])]
        assert worker.get_finished() == (set(), {"dst-late"})
        assert worker._stage3_inflight_submits == set()
        assert facade.start_transfer.call_count == 2
        assert worker.get_block_ids_with_load_errors() == set()

    @pytest.mark.parametrize(
        "error_text, terminal",
        [
            (
                "Remote Controller Server execution failed: Request block registration "
                "was cancelled for req_id=src-late, uuid=1003",
                True,
            ),
            (
                "Remote Controller Server execution failed: Request block registration "
                "was cancelled for req_id=another-source, uuid=1003",
                False,
            ),
            (
                "Remote Controller Server execution failed: Request block registration "
                "was cancelled for req_id=src-late, uuid=1004",
                False,
            ),
            (
                "Remote Controller Server execution failed: Raiden remote native "
                "execution failed: Request block registration was cancelled for "
                "req_id=src-late, uuid=1003",
                False,
            ),
            ("connection closed after receiver arming", False),
            (
                "Control RPC connection failed before sending request to "
                "prefill-controller.test:27000",
                True,
            ),
            (
                "Remote Controller Server execution failed: Control RPC connection "
                "failed before sending request to prefill-controller.test:27000",
                False,
            ),
            (
                "Control RPC connection failed before sending request to another:27000",
                False,
            ),
            (
                "Remote Controller Server execution failed: Layout fingerprint "
                "mismatch between source and destination",
                True,
            ),
            (
                "Remote Controller Server execution failed: Raiden remote native "
                "execution failed: Layout fingerprint mismatch between source and "
                "destination",
                False,
            ),
        ],
    )
    def test_stage3_only_exact_prearm_failure_releases_blocks(
        self, error_text, terminal
    ):
        worker = _make_raiden_worker(
            is_producer=False, tp_rank=0, tp_size=1, block_size=1024
        )
        _, facade = self._park_missing_registration_load(
            worker, [RuntimeError(error_text)], registration_wait_s=30.0
        )
        if terminal:
            assert worker.get_finished() == (set(), {"dst-late"})
            assert worker.get_block_ids_with_load_errors() == {11, 12}
            assert worker._stage3_pending_submits == {}
            assert worker._stage3_receive_waits == {}
            assert worker._stage3_inflight_submits == set()
            # No second terminal or retry; acknowledgement clears tables.
            assert worker.get_finished({"dst-late"}) == (set(), set())
            assert worker.get_block_ids_with_load_errors() == set()
            assert worker._stage3_submitted_loads == {}
            assert worker._load_block_ids == {}
        else:
            assert worker.get_finished() == (set(), set())
            assert worker.get_block_ids_with_load_errors() == set()
            assert worker._stage3_receive_waits["dst-late"].uncertain
            assert "dst-late" in worker._stage3_submitted_loads
            assert worker._load_block_ids["dst-late"] == [11, 12]
        assert facade.start_transfer.call_count == 1

    @pytest.mark.parametrize("prior_state", ["accepted", "uncertain"])
    @pytest.mark.parametrize(
        "error_text",
        [
            "Remote Controller Server execution failed: Request block "
            "registration was cancelled for req_id=src-late, uuid=1003",
            "Control RPC connection failed before sending request to "
            "prefill-controller.test:27000",
            "Remote Controller Server execution failed: Layout fingerprint "
            "mismatch between source and destination",
        ],
    )
    def test_stage3_prearm_reply_does_not_release_previously_armed_load(
        self, prior_state, error_text
    ):
        worker = _make_raiden_worker(
            is_producer=False, tp_rank=0, tp_size=1, block_size=1024
        )
        if prior_state == "accepted":
            worker._stage3_controller_accepted.add("dst-late")
        if prior_state == "uncertain":
            worker._stage3_receive_waits["dst-late"] = _Stage3ReceiveWait(
                time.perf_counter() + 120, uncertain=True
            )
        _, facade = self._park_missing_registration_load(
            worker,
            [RuntimeError(error_text)],
            registration_wait_s=30.0,
        )
        assert worker.get_finished() == (set(), set())
        assert worker.get_block_ids_with_load_errors() == set()
        assert worker._stage3_receive_waits["dst-late"].uncertain
        assert worker._load_block_ids["dst-late"] == [11, 12]
        assert facade.start_transfer.call_count == 1

    @pytest.mark.parametrize("prior_state", [None, "accepted", "uncertain"])
    def test_stage3_released_transfer_frees_blocks(self, prior_state):
        """A released failure frees the blocks at once, unless an earlier
        attempt was accepted or is still uncertain."""

        class TransferReleasedError(RuntimeError):
            pass

        # The import reads reshard_client off the package, so set it there too.
        fake_client = MagicMock()
        fake_client.TransferReleasedError = TransferReleasedError
        torch_pkg = MagicMock()
        torch_pkg.reshard_client = fake_client
        modules = {
            "tpu_sync": MagicMock(),
            "tpu_sync.api": MagicMock(),
            "tpu_sync.api.torch": torch_pkg,
            "tpu_sync.api.torch.reshard_client": fake_client,
        }
        worker = _make_raiden_worker(
            is_producer=False, tp_rank=0, tp_size=1, block_size=1024
        )
        if prior_state == "accepted":
            worker._stage3_controller_accepted.add("dst-late")
        if prior_state == "uncertain":
            worker._stage3_receive_waits["dst-late"] = _Stage3ReceiveWait(
                time.perf_counter() + 120, uncertain=True
            )
        error = TransferReleasedError(
            "Remote Controller Server execution failed: Raiden remote native "
            "execution failed: pool staging: uuid 1003 waited 10s for 2 slots "
            "on storage 0 (free=0 of 16, active leases=8)"
        )
        with patch.dict(sys.modules, modules):
            _, facade = self._park_missing_registration_load(
                worker, [error], registration_wait_s=30.0
            )
            with patch(f"{_MOD}.logger.error") as log:
                if prior_state is None:
                    assert worker.get_finished() == (set(), {"dst-late"})
                    assert worker.get_block_ids_with_load_errors() == {11, 12}
                    assert worker._stage3_receive_waits == {}
                    assert worker._stage3_inflight_submits == set()
                    message = log.call_args.args[0] % log.call_args.args[1:]
                    assert "with no receiver left" in message
                else:
                    assert worker.get_finished() == (set(), set())
                    assert worker.get_block_ids_with_load_errors() == set()
                    assert worker._stage3_receive_waits["dst-late"].uncertain
                    assert worker._load_block_ids["dst-late"] == [11, 12]
        assert facade.start_transfer.call_count == 1

    def test_stage3_layout_mismatch_log_names_the_fingerprints_to_compare(self):
        worker = _make_raiden_worker(
            is_producer=False, tp_rank=0, tp_size=1, block_size=1024
        )
        self._park_missing_registration_load(
            worker,
            [
                RuntimeError(
                    "Remote Controller Server execution failed: Layout "
                    "fingerprint mismatch between source and destination"
                )
            ],
            registration_wait_s=30.0,
        )
        with (
            patch(f"{_MOD}.logger.error") as log,
        ):
            assert worker.get_finished() == (set(), {"dst-late"})
        log.assert_called_once()
        message = log.call_args.args[0] % log.call_args.args[1:]
        assert "before receiver arming" in message
        assert "tpu_rope_in_graph" in message
        assert "compare layout_fingerprint and layout_fingerprint_payload" in message

    def test_stage3_missing_registration_then_cancelled_does_not_retry(self):
        worker = _make_raiden_worker(
            is_producer=False, tp_rank=0, tp_size=1, block_size=1024
        )
        _, facade = self._park_missing_registration_load(
            worker,
            [
                RuntimeError("Missing producer block registration for rank 3"),
                RuntimeError(
                    "Remote Controller Server execution failed: "
                    "Request block registration was cancelled for "
                    "req_id=src-late, uuid=1003"
                ),
            ],
            registration_wait_s=30.0,
        )
        worker._drain_stage3_submit_outcomes()
        assert "dst-late" in worker._stage3_pending_submits
        with patch(f"{_MOD}._STAGE3_REGISTRATION_REATTEMPT_MIN_INTERVAL_S", 0.0):
            worker._drain_stage3_pending_submits(None)
        _flush_stage3_submits(worker)
        assert worker.get_finished() == (set(), {"dst-late"})
        assert worker.get_block_ids_with_load_errors() == {11, 12}
        assert worker._stage3_pending_submits == {}
        assert worker.get_finished({"dst-late"}) == (set(), set())
        assert facade.start_transfer.call_count == 2

    def test_stage3_async_submit_parked_load_aborted_by_scheduler(self):
        worker = _make_raiden_worker(
            is_producer=False, tp_rank=0, tp_size=1, block_size=1024
        )
        _, facade = self._park_missing_registration_load(
            worker,
            [RuntimeError("Missing producer block registration for rank 3")],
            registration_wait_s=30.0,
        )
        assert worker.get_finished() == (set(), set())
        assert "dst-late" in worker._stage3_pending_submits
        # The scheduler finishes (aborts) the request while it is parked:
        # the load resolves as a pre-arm failure with its destination
        # blocks staged, so vLLM's delayed block free completes.
        assert worker.get_finished({"dst-late"}) == (set(), {"dst-late"})
        assert worker.get_block_ids_with_load_errors() == {11, 12}
        assert worker._stage3_pending_submits == {}
        assert facade.start_transfer.call_count == 1

    def test_stage3_async_submit_registration_wait_deadline_fails(self):
        worker = _make_raiden_worker(
            is_producer=False, tp_rank=0, tp_size=1, block_size=1024
        )
        _, facade = self._park_missing_registration_load(
            worker,
            [RuntimeError("Missing producer block registration for rank 3")],
            registration_wait_s=0.0,
        )
        # The wait budget is already exhausted when the outcome lands, so
        # the same missing-registration error is the pre-arm failure
        # terminal.
        assert worker.get_finished() == (set(), {"dst-late"})
        assert worker.get_block_ids_with_load_errors() == {11, 12}
        assert worker._stage3_pending_submits == {}
        assert facade.start_transfer.call_count == 1

    def test_v3_stage3_sender_failure_is_terminal_and_releases_d5(self):
        worker = _make_raiden_worker(
            tp_rank=0,
            tp_size=1,
            is_producer=True,
            dp_size=1,
            pcp_size=8,
            block_size=4096,
        )
        engine = _FakeRaidenEngine()
        # Native ReshardPush failures use poll_stats' historical third tuple.
        engine.poll_results = [([], [], ["failed-send"])]
        facade = _FakeRaidenControllerFacade()
        unit = SimpleNamespace(
            job_name="prefill",
            job_replica_id="engine-rank0",
            data_name="kv.fa",
            data_replica_idx=0,
        )
        worker._raiden_transfer_engine = engine
        worker._raiden_controller_facade = facade
        worker._raiden_controller_address = "prefill-controller.test:27000"
        worker._raiden_work_unit = unit
        worker._local_raiden_transfer_rank = MagicMock(return_value=0)
        meta = TPUConnectorMetadata()
        meta.reqs_to_send["failed-send"] = MagicMock(
            uuid=55, local_block_ids=[0, 1], num_tokens=65_023, expiration_time=1e20
        )

        with (
            patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_TRANSFER_PARALLELISM", 8, create=True),
        ):
            worker.process_send_load(meta)
            done_sending, done_recving = worker.get_finished()

        assert done_sending == {"failed-send"}
        assert done_recving == set()
        assert facade.complete_request_blocks_calls == [
            {
                "req_id": "failed-send",
                "uuid": 55,
                "unit": unit,
            }
        ]
        assert worker._stage3_registered_sends == {}

    @staticmethod
    def _registered_stage3_producer(req_id="cancelled-by-consumer", uuid=77):
        """A producer rank with one registered send and no native terminal:
        the state a consumer's release-only cancel leaves behind."""
        worker = _make_raiden_worker(
            tp_rank=0,
            tp_size=1,
            is_producer=True,
            dp_size=1,
            pcp_size=8,
            block_size=4096,
        )
        engine = _FakeRaidenEngine()
        engine.poll_results = []
        facade = _FakeRaidenControllerFacade()
        worker._raiden_transfer_engine = engine
        worker._raiden_controller_facade = facade
        worker._raiden_controller_address = "prefill-controller.test:27000"
        worker._raiden_work_unit = SimpleNamespace(
            job_name="prefill",
            job_replica_id="rank0",
            data_name="kv.fa",
            data_replica_idx=0,
        )
        worker._local_raiden_transfer_rank = MagicMock(return_value=0)
        meta = TPUConnectorMetadata()
        meta.reqs_to_send[req_id] = MagicMock(
            uuid=uuid, local_block_ids=[0, 1], num_tokens=65_023, expiration_time=1e20
        )
        with (
            patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_TRANSFER_PARALLELISM", 8, create=True),
        ):
            worker.process_send_load(meta)
        assert req_id in worker._stage3_registered_sends
        return worker, facade

    def test_v3_stage3_status_probe_reports_consumer_cancel_as_terminal(self):
        """The PR #487 producer leak: a release-only cancel retires only the
        registry row. The probe turns it into a send terminal within one
        interval instead of p2p_wait_pull_timeout."""
        worker, facade = self._registered_stage3_producer()
        with (
            patch(f"{_MOD}.dist_utils.get_stage3_status_probe_s", return_value=1e-9),
        ):
            # First poll only arms the probe (grace period); the row is
            # still registered, so nothing is terminal.
            assert worker.get_finished() == (set(), set())
            assert worker.get_finished() == (set(), set())
            assert facade.get_request_block_status_calls == [
                [("cancelled-by-consumer", 77)]
            ]
            # The consumer's cancel lands at the store.
            facade.request_block_statuses[("cancelled-by-consumer", 77)] = 4
            done_sending, done_recving = worker.get_finished()

        assert done_sending == {"cancelled-by-consumer"}
        assert done_recving == set()
        # Cancelled, not completed: no completion vote, no force release.
        assert facade.complete_request_blocks_calls == []
        assert facade.cancel_request_blocks_calls == []
        assert worker._stage3_registered_sends == {}
        assert "cancelled-by-consumer" in worker._stage3_terminal_sends
        # Reported exactly once.
        assert worker.get_finished() == (set(), set())

    def test_v3_stage3_status_probe_is_rate_limited_and_optional(self):
        worker, facade = self._registered_stage3_producer()
        with (
            patch(f"{_MOD}.dist_utils.get_stage3_status_probe_s", return_value=3600.0),
        ):
            for _ in range(3):
                assert worker.get_finished() == (set(), set())
        # Within the interval the registry is never queried.
        assert facade.get_request_block_status_calls == []

        # Older clients without the probe degrade to the TTL backstop.
        facade.get_request_block_status = None
        with (
            patch(f"{_MOD}.dist_utils.get_stage3_status_probe_s", return_value=1e-9),
        ):
            assert worker.get_finished() == (set(), set())
            assert worker.get_finished() == (set(), set())
        assert "cancelled-by-consumer" in worker._stage3_registered_sends

    def test_v3_stage3_d5_release_failure_retries_without_ttl_leak(self):
        worker = _make_raiden_worker(
            tp_rank=0,
            tp_size=1,
            is_producer=True,
            dp_size=1,
            pcp_size=8,
            block_size=4096,
        )
        engine = _FakeRaidenEngine()
        engine.poll_results = [(["release-retry"], [], []), ([], [], [])]
        facade = _FakeRaidenControllerFacade()
        facade.complete_request_blocks = MagicMock(
            side_effect=(RuntimeError("controller unavailable"), None)
        )
        worker._raiden_transfer_engine = engine
        worker._raiden_controller_facade = facade
        worker._raiden_controller_address = "prefill-controller.test:27000"
        worker._raiden_work_unit = SimpleNamespace(
            job_name="prefill",
            job_replica_id="engine-rank0",
            data_name="kv.fa",
            data_replica_idx=0,
        )
        worker._local_raiden_transfer_rank = MagicMock(return_value=0)
        meta = TPUConnectorMetadata()
        meta.reqs_to_send["release-retry"] = MagicMock(
            uuid=66, local_block_ids=[0, 1], num_tokens=65_023, expiration_time=1e20
        )

        with (
            patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_TRANSFER_PARALLELISM", 8, create=True),
        ):
            worker.process_send_load(meta)
            with pytest.raises(RuntimeError, match="controller unavailable"):
                worker.get_finished()
            assert "release-retry" in worker._stage3_registered_sends
            assert worker.get_finished() == ({"release-retry"}, set())

        assert facade.complete_request_blocks.call_count == 2
        facade.complete_request_blocks.assert_called_with(
            req_id="release-retry",
            uuid=66,
            unit=worker._raiden_work_unit,
        )
        assert worker._stage3_registered_sends == {}

    def test_v4_stage3_consumer_maps_source_id_to_local_lifecycle(self):
        scheduler = _make_raiden_scheduler(is_producer=False, block_size=1024)
        req = MagicMock()
        req.request_id = "proxy-id-decode5678"
        req.num_prompt_tokens = 65_024
        req.kv_transfer_params = {
            "req_id": "proxy-id-prefill1234",
            "uuid": 808,
            "num_tokens": 65_023,
            "src_controller_address": "source-controller.test:27000",
            "src_job_name": "custom-source-job",
            "src_engine_id": "producer-engine-9",
            "src_data_replica_idx": 0,
            "src_parallelism": 8,
            "dst_tp_size": 1,
            "dst_dcp_size": 1,
        }
        blocks = MagicMock()
        blocks.get_block_ids.return_value = (list(range(300, 364)),)
        scheduler.update_state_after_alloc(req, blocks, 65_023)
        meta = scheduler.build_connector_meta()

        worker = _make_raiden_worker(
            tp_rank=0, tp_size=1, is_producer=False, dp_rank=5, dp_size=8, pcp_size=1
        )
        engine = _FakeRaidenEngine()
        # A stale native ID equal to the active destination ID must not be
        # accepted; only the explicitly bound producer/controller ID may
        # complete the decode-local lifecycle.
        engine.poll_results = [
            ([], ["proxy-id-decode5678"], []),
            ([], ["proxy-id-prefill1234"], []),
            ([], [], []),
        ]
        facade = _FakeRaidenControllerFacade()
        destination_unit = SimpleNamespace(
            job_name="decode-job",
            job_replica_id="decode-engine-4",
            data_name="kv.fa",
            data_replica_idx=5,
        )
        worker._raiden_transfer_engine = engine
        worker._raiden_controller_facade = facade
        worker._raiden_controller_address = "dest-controller.test:28000"
        # P2: load submissions go to the SOURCE controller facade.
        worker._new_raiden_controller_facade = MagicMock(return_value=facade)
        worker._raiden_work_unit = destination_unit
        worker._raiden_manifest = SimpleNamespace(
            tag_counts=lambda: {
                "fa": 15,
                "gdn.conv": 45,
                "gdn.ssm": 45,
            }
        )
        worker._new_raiden_id = MagicMock(
            side_effect=lambda fields: SimpleNamespace(**fields)
        )
        worker._raiden_hbm_memory_type = MagicMock(return_value="HBM")

        with (
            patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_TRANSFER_PARALLELISM", 8, create=True),
            patch(
                f"{_MOD}.tpu_envs.TPU_RAIDEN_ENGINE_ID",
                "different-decode-engine",
                create=True,
            ),
            patch(f"{_MOD}.logger.info") as log,
        ):
            worker.process_send_load(meta)
            worker.process_send_load(meta)
            _flush_stage3_submits(worker)
            assert worker.get_finished() == (set(), set())
            assert worker.get_finished() == (set(), {"proxy-id-decode5678"})
            # _reported_recving preserves the existing at-most-once contract.
            assert worker.get_finished() == (set(), set())
            assert worker.get_finished({"proxy-id-decode5678"}) == (set(), set())

        assert worker._stage3_source_req_ids == {}
        assert worker._stage3_destination_req_ids == {}
        assert worker._stage3_submitted_loads == {}
        assert worker._stage3_submitted_load_tokens == {}
        assert worker._stage3_load_start_times == {}

        assert len(facade.start_transfer_calls) == 1
        call = facade.start_transfer_calls[0]
        assert [unit.job_replica_id for unit in call["src_units"]] == [
            f"producer-engine-9-rank{rank}" for rank in range(8)
        ]
        assert {unit.job_name for unit in call["src_units"]} == {"custom-source-job"}
        assert {unit.data_replica_idx for unit in call["src_units"]} == {0}
        assert call["dst_units"] == [destination_unit]
        # Controller/native identity must match the producer's D5 key, while
        # vLLM completion above remains keyed by the decode-local request ID.
        assert call["req_id"] == "proxy-id-prefill1234"
        assert call["uuid"] == 808
        assert call["dst_device_block_ids"] == list(range(300, 364))
        assert call["num_tokens"] == 65_023
        assert call["src_controller_address"] == ("source-controller.test:27000")
        assert call["dst_controller_address"] == ("dest-controller.test:28000")
        assert call["is_sender"] is True
        assert call["use_block_chunks"] is True
        assert call["dst_mem_type"] == "HBM"
        # Pool selection is request data: the connector names manifest tags;
        # parallelism comes from the producer's registration, not this wire.
        assert call["transfer_pool_tags"] == ["fa"]
        assert "parallelism" not in call
        assert "src_block_ids" not in call
        assert worker.get_block_ids_with_load_errors() == set()
        info_messages = [
            record.args[0] % record.args[1:] for record in log.call_args_list
        ]
        assert any(
            '"event": "raiden_stage3_transfer_submitted"' in message
            and '"req_id": "proxy-id-prefill1234"' in message
            and '"destination_req_id": "proxy-id-decode5678"' in message
            for message in info_messages
        )
        assert any(
            '"event": "raiden_stage3_receiver_complete"' in message
            and '"req_id": "proxy-id-prefill1234"' in message
            and '"destination_req_id": "proxy-id-decode5678"' in message
            for message in info_messages
        )
        assert any(
            "recv_armed_before_push=1 state_groups=0" in message
            for message in info_messages
        )

    def test_v4_stage3_native_failure_surfaces_exact_destination_blocks(self):
        scheduler = _make_raiden_scheduler(is_producer=False, block_size=1024)
        req = MagicMock()
        req.request_id = "failed-load-decode"
        req.num_prompt_tokens = 1537
        req.kv_transfer_params = {
            "req_id": "failed-load-prefill",
            "uuid": 909,
            "num_tokens": 1536,
            "src_controller_address": "source-controller.test:27000",
            "src_job_name": "prefill",
            "src_engine_id": "source-engine",
            "src_data_replica_idx": 0,
            "src_parallelism": 8,
            "dst_tp_size": 1,
            "dst_dcp_size": 1,
        }
        blocks = MagicMock()
        blocks.get_block_ids.return_value = ([41, 43],)
        scheduler.update_state_after_alloc(req, blocks, 1536)
        meta = scheduler.build_connector_meta()

        worker = _make_raiden_worker(
            tp_rank=0, tp_size=1, is_producer=False, dp_size=8, pcp_size=1
        )
        engine = _FakeRaidenEngine()
        engine.poll_results = [([], [], ["failed-load-prefill"]), ([], [], [])]
        facade = _FakeRaidenControllerFacade()
        worker._raiden_transfer_engine = engine
        worker._raiden_controller_facade = facade
        worker._raiden_controller_address = "dest-controller.test:28000"
        # P2: load submissions go to the SOURCE controller facade.
        worker._new_raiden_controller_facade = MagicMock(return_value=facade)
        worker._raiden_work_unit = SimpleNamespace(
            job_name="decode",
            job_replica_id="decode",
            data_name="kv.fa",
            data_replica_idx=0,
        )
        worker._raiden_manifest = SimpleNamespace(
            tag_counts=lambda: {
                "fa": 15,
                "gdn.conv": 45,
                "gdn.ssm": 45,
            }
        )
        worker._new_raiden_id = MagicMock(
            side_effect=lambda fields: SimpleNamespace(**fields)
        )
        worker._raiden_hbm_memory_type = MagicMock(return_value="HBM")

        with (
            patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_TRANSFER_PARALLELISM", 8, create=True),
        ):
            worker.process_send_load(meta)
            worker.process_send_load(meta)
            _flush_stage3_submits(worker)
            assert worker.get_finished() == (set(), {"failed-load-decode"})
            assert worker.get_finished() == (set(), set())

        assert len(facade.start_transfer_calls) == 1
        assert facade.start_transfer_calls[0]["req_id"] == ("failed-load-prefill")
        assert worker.get_block_ids_with_load_errors() == {41, 43}
        assert worker.get_block_ids_with_load_errors() == set()

    @pytest.mark.parametrize("terminal_result", ("failure", "success"))
    def test_v4_stage3_post_arm_rpc_error_waits_for_native_terminal(
        self, terminal_result
    ):
        scheduler = _make_raiden_scheduler(is_producer=False, block_size=1024)
        req = MagicMock()
        req.request_id = "uncertain-load"
        req.num_prompt_tokens = 1537
        req.kv_transfer_params = {
            "req_id": "uncertain-load",
            "uuid": 910,
            "num_tokens": 1536,
            "src_controller_address": "source-controller.test:27000",
            "src_job_name": "prefill",
            "src_engine_id": "source-engine",
            "src_data_replica_idx": 0,
            "src_parallelism": 8,
            "dst_tp_size": 1,
            "dst_dcp_size": 1,
        }
        blocks = MagicMock()
        blocks.get_block_ids.return_value = ([41, 43],)
        scheduler.update_state_after_alloc(req, blocks, 1536)
        meta = scheduler.build_connector_meta()

        worker = _make_raiden_worker(
            tp_rank=0, tp_size=1, is_producer=False, dp_size=8, pcp_size=1
        )
        engine = _FakeRaidenEngine()
        terminal_poll = (
            ([], [], ["uncertain-load"])
            if terminal_result == "failure"
            else ([], ["uncertain-load"], [])
        )
        engine.poll_results = [([], [], []), terminal_poll]
        facade = _FakeRaidenControllerFacade()
        facade.start_transfer = MagicMock(
            side_effect=RuntimeError("sender dispatch failed after arm")
        )
        worker._raiden_transfer_engine = engine
        worker._raiden_controller_facade = facade
        worker._raiden_controller_address = "dest-controller.test:28000"
        # P2: load submissions go to the SOURCE controller facade.
        worker._new_raiden_controller_facade = MagicMock(return_value=facade)
        worker._raiden_work_unit = SimpleNamespace(job_name="decode")
        worker._raiden_manifest = SimpleNamespace(
            tag_counts=lambda: {
                "fa": 15,
                "gdn.conv": 45,
                "gdn.ssm": 45,
            }
        )
        worker._new_raiden_id = MagicMock(
            side_effect=lambda fields: SimpleNamespace(**fields)
        )
        worker._raiden_hbm_memory_type = MagicMock(return_value="HBM")

        with (
            patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_TRANSFER_PARALLELISM", 8, create=True),
            patch(f"{_MOD}.dist_utils.get_p2p_wait_pull_timeout", return_value=30.0),
        ):
            worker.process_send_load(meta)
            _flush_stage3_submits(worker)
            assert worker.get_finished() == (set(), set())
            assert worker.get_block_ids_with_load_errors() == set()
            assert worker.get_finished() == (set(), {"uncertain-load"})

        expected_errors = {41, 43} if terminal_result == "failure" else set()
        assert worker.get_block_ids_with_load_errors() == expected_errors

    def test_v4_stage3_uncertain_rpc_times_out_before_recompute(self):
        # Exercise the no-native-terminal fallback without duplicating the
        # full scheduler setup used above.
        worker = _make_raiden_worker(
            tp_rank=0, tp_size=1, is_producer=False, dp_size=8, pcp_size=1
        )
        engine = _FakeRaidenEngine()
        engine.poll_results = [([], [], [])]
        worker._raiden_transfer_engine = engine
        worker._bind_stage3_request_ids("timed-out-load", "timed-out-source")
        worker._stage3_controller_accepted.add("timed-out-load")
        worker._stage3_receive_waits["timed-out-load"] = _Stage3ReceiveWait(0.0, True)
        worker._load_block_ids["timed-out-load"] = [51, 53]

        assert worker.get_finished() == (set(), {"timed-out-load"})

        assert worker.get_block_ids_with_load_errors() == {51, 53}

    @pytest.mark.parametrize(
        ("expiry_poll", "expected_errors"),
        [
            (([], [], []), {71, 73}),
            (([], ["stalled-load"], []), set()),
        ],
        ids=("timeout", "native_done_same_poll"),
    )
    def test_v4_stage3_accepted_load_times_out_on_pull_timeout(
        self, monkeypatch, expiry_poll, expected_errors
    ):
        scheduler = _make_raiden_scheduler(is_producer=False, block_size=1024)
        req = MagicMock()
        req.request_id = "stalled-load"
        req.num_prompt_tokens = 1537
        req.kv_transfer_params = {
            "req_id": "stalled-load",
            "uuid": 777,
            "num_tokens": 1536,
            "src_controller_address": "source-controller.test:27000",
            "src_job_name": "prefill",
            "src_engine_id": "source-engine",
            "src_data_replica_idx": 0,
            "src_parallelism": 8,
            "dst_tp_size": 1,
            "dst_dcp_size": 1,
        }
        blocks = MagicMock()
        blocks.get_block_ids.return_value = ([71, 73],)
        scheduler.update_state_after_alloc(req, blocks, 1536)
        meta = scheduler.build_connector_meta()

        worker = _make_raiden_worker(
            tp_rank=0, tp_size=1, is_producer=False, dp_size=8, pcp_size=1
        )
        engine = _FakeRaidenEngine()
        engine.poll_results = [([], [], []), ([], [], []), expiry_poll]
        facade = _FakeRaidenControllerFacade()
        worker._raiden_transfer_engine = engine
        worker._raiden_controller_facade = facade
        worker._raiden_controller_address = "dest-controller.test:28000"
        worker._new_raiden_controller_facade = MagicMock(return_value=facade)
        worker._raiden_work_unit = SimpleNamespace(job_name="decode")
        worker._raiden_manifest = SimpleNamespace(
            tag_counts=lambda: {"fa": 15, "gdn.conv": 45, "gdn.ssm": 45}
        )
        worker._new_raiden_id = MagicMock(
            side_effect=lambda fields: SimpleNamespace(**fields)
        )
        worker._raiden_hbm_memory_type = MagicMock(return_value="HBM")

        now = [100.0]
        monkeypatch.setattr(f"{_MOD}.time.perf_counter", lambda: now[0])
        with (
            patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_TRANSFER_PARALLELISM", 8, create=True),
            patch(f"{_MOD}.dist_utils.get_p2p_wait_pull_timeout", return_value=10.0),
        ):
            worker.process_send_load(meta)
            # Deadline must start at controller acceptance, not staging.
            assert "stalled-load" not in worker._stage3_receive_waits
            _flush_stage3_submits(worker)
            now[0] = 125.0
            assert worker.get_finished() == (set(), set())
            assert worker._stage3_receive_waits["stalled-load"] == _Stage3ReceiveWait(
                135.0, False
            )

            # Still armed past staging + timeout (110s), before accept + timeout (135s).
            now[0] = 134.0
            assert worker.get_finished() == (set(), set())
            assert worker.get_block_ids_with_load_errors() == set()

            # Add an inflight and an unaccepted entry with expired deadlines to
            # confirm the filter ignores both.
            worker._stage3_receive_waits["inflight-req"] = _Stage3ReceiveWait(
                1.0, False
            )
            worker._stage3_controller_accepted.add("inflight-req")
            worker._stage3_inflight_submits.add("inflight-req")
            worker._stage3_receive_waits["unaccepted-req"] = _Stage3ReceiveWait(
                1.0, False
            )

            now[0] = 135.5
            assert worker.get_finished() == (set(), {"stalled-load"})
            assert worker.get_block_ids_with_load_errors() == expected_errors
            assert "stalled-load" in worker._stage3_terminal_loads
            assert "stalled-load" not in worker._stage3_receive_waits
            assert "inflight-req" in worker._stage3_receive_waits
            assert "unaccepted-req" in worker._stage3_receive_waits

    @pytest.mark.parametrize("timeout", [0, -1])
    @pytest.mark.parametrize("uncertain", [False, True])
    def test_v4_stage3_nonpositive_pull_timeout_gates_accepted_only(
        self, monkeypatch, timeout, uncertain
    ):
        worker = _make_raiden_worker(
            tp_rank=0, tp_size=1, is_producer=False, dp_size=8, pcp_size=1
        )
        engine = _FakeRaidenEngine()
        engine.poll_results = [([], [], [])]
        worker._raiden_transfer_engine = engine
        worker._bind_stage3_request_ids("timed-out-load", "timed-out-source")
        worker._load_block_ids["timed-out-load"] = [51, 53]

        monkeypatch.setattr(f"{_MOD}.time.perf_counter", lambda: 100.0)
        with patch(
            f"{_MOD}.dist_utils.get_p2p_wait_pull_timeout", return_value=timeout
        ):
            worker._track_stage3_receive("timed-out-load", uncertain=uncertain)

        if not uncertain:
            assert worker._stage3_receive_waits == {}
            assert worker.get_finished() == (set(), set())
            assert worker.get_block_ids_with_load_errors() == set()
        else:
            assert worker._stage3_receive_waits == {
                "timed-out-load": _Stage3ReceiveWait(100.0 + timeout, True)
            }
            assert worker.get_finished() == (set(), {"timed-out-load"})
            assert worker.get_block_ids_with_load_errors() == {51, 53}

    @pytest.mark.parametrize(
        "terminal_poll",
        [
            ([], ["aborted-load-prefill"], []),
            ([], [], ["aborted-load-prefill"]),
            ([], [], []),
        ],
        ids=("late_done", "late_failure", "no_native_terminal"),
    )
    def test_v4_stage3_aborted_load_retains_state_until_cancel_settles(
        self, monkeypatch, terminal_poll
    ):
        worker = _make_raiden_worker(
            tp_rank=0, tp_size=1, is_producer=False, dp_size=8, pcp_size=1
        )
        engine = _FakeRaidenEngine()
        engine.poll_results = [([], [], []), terminal_poll]
        cancel_results = [False, True]

        def _draining_cancel(uuid):
            engine.calls.append(("cancel", int(uuid)))
            return cancel_results.pop(0)

        engine.cancel = _draining_cancel
        worker._raiden_transfer_engine = engine
        worker._stage3_submitted_loads["aborted-load-decode"] = 911
        worker._stage3_submitted_load_tokens["aborted-load-decode"] = 1536
        worker._stage3_load_start_times["aborted-load-decode"] = 100.0
        worker._bind_stage3_request_ids("aborted-load-decode", "aborted-load-prefill")
        monkeypatch.setattr(f"{_MOD}.time.perf_counter", lambda: 100.0)
        with patch(f"{_MOD}.dist_utils.get_p2p_wait_pull_timeout", return_value=10):
            worker._track_stage3_receive("aborted-load-decode", uncertain=False)
        worker._load_block_ids["aborted-load-decode"] = [61, 63]

        # vLLM has marked the request finished, but its delayed block free
        # still needs a connector terminal. While native cancel(911) reports
        # DMA still in flight (False), every field required to drain and
        # free blocks safely is retained, while the receive wait is cleared
        # immediately when cancellation starts.
        assert worker.get_finished({"aborted-load-decode"}) == (set(), set())
        assert ("cancel", 911) in engine.calls
        assert worker._stage3_receive_waits == {}
        assert worker._stage3_submitted_loads == {"aborted-load-decode": 911}
        assert worker._stage3_load_start_times == {"aborted-load-decode": 100.0}
        assert worker._stage3_controller_accepted == {"aborted-load-decode"}
        assert worker._load_block_ids == {"aborted-load-decode": [61, 63]}
        assert worker._stage3_source_req_ids == {
            "aborted-load-decode": "aborted-load-prefill"
        }
        assert worker._stage3_destination_req_ids == {
            "aborted-load-prefill": "aborted-load-decode"
        }
        assert worker._stage3_finished_loads_pending_cleanup == {"aborted-load-decode"}
        assert worker._stage3_draining_cancelled_loads == {"aborted-load-decode": 911}
        assert worker.get_block_ids_with_load_errors() == set()

        # Once native cancel(911) reports settled (True), even if a late
        # done_recving or failed_recving races in, the cancelled load reports
        # once with its failed blocks so the scheduler frees delayed blocks,
        # and only then retires the retained state.
        assert worker.get_finished() == (set(), {"aborted-load-decode"})
        assert worker._stage3_receive_waits == {}

        assert worker._stage3_submitted_loads == {}
        assert worker._stage3_submitted_load_tokens == {}
        assert worker._stage3_load_start_times == {}
        assert worker._stage3_controller_accepted == set()
        assert worker._load_block_ids == {}
        assert worker._stage3_finished_loads_pending_cleanup == set()
        assert worker._stage3_draining_cancelled_loads == {}
        assert worker._stage3_terminal_loads == set()
        assert worker._stage3_source_req_ids == {}
        assert worker._stage3_destination_req_ids == {}
        assert worker.get_block_ids_with_load_errors() == {61, 63}
        assert worker.get_finished() == (set(), set())

    @pytest.mark.parametrize(
        ("env", "match"),
        [
            pytest.param(
                {
                    "TPU_USE_RAIDEN_KV_CACHE_MANAGER": "0",
                    "TPU_RAIDEN_QWEN35_ADMISSION": "0",
                },
                r"TPURaidenConnector requires TPU_USE_RAIDEN_KV_CACHE_MANAGER=1 "
                r"and one of TPU_RAIDEN_QWEN35_ADMISSION=1.*legacy ZMQ "
                r"transport has been removed",
                id="manager_off_and_qwen35_off",
            ),
            pytest.param(
                {"TPU_USE_RAIDEN_KV_CACHE_MANAGER": "1"},
                r"TPURaidenConnector requires TPU_USE_RAIDEN_KV_CACHE_MANAGER=1 "
                r"and one of TPU_RAIDEN_QWEN35_ADMISSION=1",
                id="manager_on_no_admission_flag",
            ),
            pytest.param(
                {
                    "TPU_USE_RAIDEN_KV_CACHE_MANAGER": "0",
                    "TPU_RAIDEN_QWEN35_ADMISSION": "1",
                },
                r"TPURaidenConnector requires TPU_USE_RAIDEN_KV_CACHE_MANAGER=1 "
                r"and one of TPU_RAIDEN_QWEN35_ADMISSION=1",
                id="manager_off_with_qwen35_on",
            ),
            pytest.param(
                {
                    "TPU_USE_RAIDEN_KV_CACHE_MANAGER": "1",
                    "TPU_RAIDEN_QWEN35_ADMISSION": "1",
                    "TPU_RAIDEN_KIMIK3_ADMISSION": "1",
                },
                r"TPU_RAIDEN_QWEN35_ADMISSION and TPU_RAIDEN_KIMIK3_ADMISSION "
                r"are mutually exclusive",
                id="conflicting_qwen35_and_kimik3",
            ),
            pytest.param(
                {
                    "TPU_USE_RAIDEN_KV_CACHE_MANAGER": "0",
                    "TPU_RAIDEN_QWEN35_ADMISSION": "1",
                    "TPU_RAIDEN_KIMIK3_ADMISSION": "1",
                },
                r"TPURaidenConnector requires TPU_USE_RAIDEN_KV_CACHE_MANAGER=1 "
                r"and one of TPU_RAIDEN_QWEN35_ADMISSION=1",
                id="manager_off_precedes_conflicting_flags",
            ),
            pytest.param(
                {
                    "TPU_USE_RAIDEN_CONNECTOR": "0",
                    "TPU_RAIDEN_QWEN35_ADMISSION": "1",
                },
                r"TPU_USE_RAIDEN_CONNECTOR has been removed",
                id="removed_use_raiden_connector_env",
            ),
        ],
    )
    def test_register_runner_requires_explicit_pool_admission(
        self, raiden_pd_env, env, match
    ):
        worker = _make_raiden_worker(tp_rank=0, tp_size=1, pcp_size=4)
        runner = SimpleNamespace(kv_caches=[torch.empty((4, 8), dtype=torch.bfloat16)])
        worker._construct_raiden_transfer_engine = MagicMock()
        raiden_pd_env(**env)

        with pytest.raises(ValueError, match=match):
            worker.register_runner(runner)

        worker._construct_raiden_transfer_engine.assert_not_called()
        assert worker.raiden_admission_summary() == {"admitted": False}

    def test_v1_admission_accepts_tp2_decode_topology(self):
        # Decision D1/D2 (RESHARD_DP4TP2_SEQ_ON_LANE_PLAN.md): a head-sharded
        # decode engine is admitted; each TP worker is its own destination
        # unit (transfer_rank = tp_rank).
        for tp_rank in (0, 1):
            worker = _make_raiden_worker(
                tp_rank=tp_rank, tp_size=2, is_producer=False, dp_size=4, pcp_size=1
            )
            assert worker._raiden_qwen35_admission_topology() == ("dp4tp2_decode")
            assert worker._local_raiden_transfer_rank() == tp_rank

    def test_dp8tp4_units_are_isolated_between_replicas(self):
        units = set()
        for dp_rank in range(8):
            for tp_rank in range(4):
                worker = _make_raiden_worker(
                    tp_rank=tp_rank,
                    tp_size=4,
                    is_producer=False,
                    dp_rank=dp_rank,
                    dp_size=8,
                    pcp_size=1,
                )
                assert worker._raiden_qwen35_admission_topology() == "dp8tp4_decode"
                fields = worker._raiden_work_unit_fields(tp_rank)
                units.add(tuple(sorted(fields.items())))
                siblings = worker._raiden_destination_work_units()
                assert len(siblings) == 4
                assert all(unit.data_replica_idx == dp_rank for unit in siblings)
                assert len({unit.job_replica_id for unit in siblings}) == 4
        assert len(units) == 32

    def test_tp2_decode_sibling_units_are_distinct_and_enumerable(self):
        # Live pair r1 (2026-08-22) failed with "dst_units must not contain
        # duplicates": both TP workers of a decode engine registered the same
        # RaidenId.
        with (
            patch(
                f"{_MOD}.tpu_envs.TPU_RAIDEN_ENGINE_ID", "decode-engine", create=True
            ),
            patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_JOB_NAME", "", create=True),
        ):
            units = []
            for tp_rank in (0, 1):
                worker = _make_raiden_worker(
                    tp_rank=tp_rank, tp_size=2, is_producer=False, dp_size=4, pcp_size=1
                )
                fields = worker._raiden_work_unit_fields(
                    worker._local_raiden_transfer_rank()
                )
                assert fields["job_replica_id"] == (f"decode-engine-rank{tp_rank}")
                assert fields["data_replica_idx"] == worker.dp_rank
                units.append(tuple(sorted(fields.items())))
                siblings = worker._raiden_destination_work_units()
                assert [unit.job_replica_id for unit in siblings] == [
                    "decode-engine-rank0",
                    "decode-engine-rank1",
                ]
            assert len(set(units)) == 2

            # DP8/TP1 keeps the golden identity (no rank suffix).
            worker = _make_raiden_worker(
                tp_rank=0, tp_size=1, is_producer=False, dp_size=8, pcp_size=1
            )
            fields = worker._raiden_work_unit_fields(0)
            assert fields["job_replica_id"] == "decode-engine"

    @pytest.mark.parametrize("tp_size", [2, 8, 32])
    @pytest.mark.parametrize("tp_rank", [0, 1])
    def test_inline_tp_load_leader_submits_once_and_broadcasts(self, tp_rank, tp_size):
        worker = _make_raiden_worker(
            tp_rank=tp_rank, tp_size=tp_size, is_producer=False, dp_size=4
        )
        worker._raiden_work_unit = MagicMock()
        meta = self._make_stage3_load_meta("dst-tp2", "src-tp2", 901, [7, 8])
        group = MagicMock()
        outcome = ("accepted", 1.0, "", 0, 0)
        group.broadcast_object.return_value = outcome
        with (
            patch.object(
                worker,
                "_require_stage3_controller",
                return_value=(MagicMock(), "decode:28000"),
            ),
            patch.object(worker, "_stage3_tp_group", return_value=group),
            patch.object(
                worker, "_submit_stage3_load_as_leader", return_value=outcome
            ) as submit,
        ):
            worker._submit_stage3_loads(meta, MagicMock(), synchronous=True)
        assert submit.call_count == (1 if tp_rank == 0 else 0)
        if tp_rank == 0:
            assert len(submit.call_args.kwargs["dst_units"]) == tp_size
        group.broadcast_object.assert_called_once_with(
            outcome if tp_rank == 0 else None, src=0
        )
        assert "dst-tp2" in worker._stage3_controller_accepted
        assert not worker._stage3_receive_waits["dst-tp2"].uncertain

    @pytest.mark.parametrize("tp_rank", [0, 1])
    @pytest.mark.parametrize(
        ("status", "phrase"),
        [
            ("failed", "before receiver arming"),
            ("released", "with no receiver left"),
        ],
    )
    def test_inline_tp_load_failure_is_recorded_on_every_rank(
        self, tp_rank, status, phrase
    ):
        """A failed or released leader outcome fails the load on the leader
        and on a follower, and the log says which of the two it was."""
        worker = _make_raiden_worker(
            tp_rank=tp_rank, tp_size=2, is_producer=False, dp_size=4
        )
        worker._raiden_work_unit = MagicMock()
        meta = self._make_stage3_load_meta("dst-tp2", "src-tp2", 901, [7, 8])
        group = MagicMock()
        outcome = (status, None, "injected failure", 0, 0)
        group.broadcast_object.return_value = outcome
        with (
            patch.object(
                worker,
                "_require_stage3_controller",
                return_value=(MagicMock(), "decode:28000"),
            ),
            patch.object(worker, "_stage3_tp_group", return_value=group),
            patch.object(worker, "_submit_stage3_load_as_leader", return_value=outcome),
            patch(f"{_MOD}.logger.error") as log,
        ):
            worker._submit_stage3_loads(meta, MagicMock(), synchronous=True)
        assert worker._failed_recving == {"dst-tp2"}
        assert worker.get_block_ids_with_load_errors() == {7, 8}
        assert "dst-tp2" not in worker._stage3_controller_accepted
        message = log.call_args.args[0] % log.call_args.args[1:]
        assert phrase in message

    def test_v1_admission_rejects_tp3_decode_topology(self):
        worker = _make_raiden_worker(
            tp_rank=0, tp_size=3, is_producer=False, dp_size=2, pcp_size=1
        )

        with unittest.TestCase().assertRaisesRegex(
            ValueError, r"dp\{N\}tp\{2,4\}_decode requires"
        ):
            worker._raiden_qwen35_admission_topology()

    @pytest.mark.parametrize("dp_size", [4, 8])
    def test_v1_admission_accepts_dp_prefill_topology(self, dp_size):
        worker = _make_raiden_worker(
            tp_rank=0, tp_size=1, is_producer=True, dp_size=dp_size, pcp_size=1
        )

        assert worker._raiden_qwen35_admission_topology() == (f"dp{dp_size}_prefill")

    @pytest.mark.parametrize("write_fails", [False, True])
    @pytest.mark.parametrize("method", ["mtp", "eagle3", "dflash", "ngram"])
    def test_spec_source_publication_waits_for_kv_writes(
        self, monkeypatch, write_fails, method
    ):
        worker = _make_raiden_worker(tp_rank=0, tp_size=1)
        worker.vllm_config.speculative_config = SimpleNamespace(method=method)
        # Real typed cache views, including a hybrid state tuple.
        # The external transfer may read immediately when the source is published.
        caches = [torch.zeros(1) for _ in range(4)]
        worker.runner = SimpleNamespace(kv_caches=[caches[0], caches[1:3], caches[3]])
        worker._raiden_transfer_engine = self.engine
        worker._raiden_work_unit = SimpleNamespace()
        facade = _FakeRaidenControllerFacade()
        worker._raiden_controller_facade = facade
        worker._raiden_controller_address = "producer:27000"
        published = []

        def read_source(*args, **kwargs):
            published.append([t.item() for t in caches])

        monkeypatch.setattr(facade, "register_request_blocks", read_source)
        fences = []

        def complete_writes(tensors, *, wait):
            assert [id(t) for t in tensors] == [id(t) for t in caches]
            assert wait is True
            fences.append(1)
            if write_fails:
                raise RuntimeError("device KV write failed")
            for value, tensor in enumerate(tensors, 1):
                tensor.fill_(value)

        monkeypatch.setattr(f"{_MOD}.synchronize_tensors", complete_writes)
        meta = TPUConnectorMetadata()
        for index in range(2):
            meta.reqs_to_send[f"req-{index}"] = SendMeta(
                uuid=index + 1,
                local_block_ids=[7 + index],
                num_tokens=1,
                expiration_time=1e20,
            )
        if write_fails:
            with pytest.raises(RuntimeError, match="device KV write failed"):
                worker.process_send_load(meta)
            assert published == []
            assert worker._stage3_registered_sends == {}
        else:
            worker.process_send_load(meta)
            assert published == [[1, 2, 3, 4], [1, 2, 3, 4]]
        assert fences == [1]  # One completion boundary for the whole send batch.

    @pytest.mark.parametrize(
        "producer,method,send",
        [
            (True, None, True),
            (True, None, False),
            (True, "mtp", False),
            (False, "mtp", False),
        ],
    )
    def test_spec_source_fence_does_not_change_other_paths(
        self, monkeypatch, producer, method, send
    ):
        worker = _make_raiden_worker(tp_rank=0, tp_size=1, is_producer=producer)
        worker._raiden_transfer_engine = self.engine
        worker._raiden_work_unit = SimpleNamespace()
        facade = _FakeRaidenControllerFacade()
        worker._raiden_controller_facade = facade
        worker._raiden_controller_address = (
            "producer:27000" if producer else "consumer:27000"
        )
        worker.vllm_config.speculative_config = (
            SimpleNamespace(method=method) if method else None
        )

        def unexpected_fence(*args, **kwargs):
            pytest.fail("No speculative source publication needs a fence on this path")

        monkeypatch.setattr(f"{_MOD}.synchronize_tensors", unexpected_fence)
        meta = TPUConnectorMetadata()
        if send:
            meta.reqs_to_send["req"] = SendMeta(
                uuid=1, local_block_ids=[7], num_tokens=1, expiration_time=1e20
            )
        worker.process_send_load(meta)
        assert len(facade.register_request_blocks_calls) == (1 if send else 0)

    @staticmethod
    def _accepting_stage3_submit(worker, submitted):
        """Stands in for the source-controller RPC of `_submit_stage3_loads`:
        records each load as accepted under its native (source) request ID,
        as a successful inline submit does."""

        def submit(metadata, engine, synchronous=False):
            submitted.append((sorted(metadata.reqs_to_load), synchronous))
            for destination_req_id, load in metadata.reqs_to_load.items():
                worker._bind_stage3_request_ids(destination_req_id, load.source_req_id)
                worker._stage3_controller_accepted.add(destination_req_id)

        return submit

    def test_consumer_load_without_wait_does_not_poll(self):
        worker = _make_raiden_worker(tp_rank=0, tp_size=1, is_producer=False)
        engine = _FakeRaidenEngine()
        worker._raiden_transfer_engine = engine
        meta = self._make_stage3_load_meta("dst-async", "src-async", 4, [1])
        submitted = []

        with patch.object(
            worker,
            "_submit_stage3_loads",
            side_effect=self._accepting_stage3_submit(worker, submitted),
        ):
            worker.process_send_load(meta)

        assert submitted == [(["dst-async"], False)]
        assert engine.calls == []
        assert worker._suppress_done_recving == set()

    def test_consumer_waits_for_submitted_load_completion(self):
        """Inline Stage-3 loads (wait_for_completion=True) submit
        synchronously, then poll until the native completion lands, and the
        load is reported as finished_recving."""
        worker = _make_raiden_worker(tp_rank=0, tp_size=1, is_producer=False)
        engine = _FakeRaidenEngine()
        engine.poll_results = [([], [], []), ([], ["src-wait"], [])]
        worker._raiden_transfer_engine = engine
        meta = self._make_stage3_load_meta("dst-wait", "src-wait", 5, [1])
        submitted = []

        with patch.object(
            worker,
            "_submit_stage3_loads",
            side_effect=self._accepting_stage3_submit(worker, submitted),
        ):
            worker.process_send_load(meta, wait_for_completion=True)

        assert submitted == [(["dst-wait"], True)]
        assert engine.calls == [("poll_stats",), ("poll_stats",)]
        assert worker._done_recving == {"dst-wait"}
        assert worker._suppress_done_recving == set()
        assert worker.get_finished(set()) == (set(), {"dst-wait"})

    def test_consumer_wait_can_suppress_completion_report(self):
        """report_completion=False (another MultiConnector child owns the
        load) still waits for the load but never surfaces it as
        finished_recving; the suppression entry is consumed on completion."""
        worker = _make_raiden_worker(tp_rank=0, tp_size=1, is_producer=False)
        engine = _FakeRaidenEngine()
        engine.poll_results = [([], [], []), ([], ["src-quiet"], [])]
        worker._raiden_transfer_engine = engine
        meta = self._make_stage3_load_meta("dst-quiet", "src-quiet", 6, [1])
        submitted = []

        with patch.object(
            worker,
            "_submit_stage3_loads",
            side_effect=self._accepting_stage3_submit(worker, submitted),
        ):
            worker.process_send_load(
                meta, wait_for_completion=True, report_completion=False
            )

        assert submitted == [(["dst-quiet"], True)]
        assert worker._done_recving == {"dst-quiet"}
        assert worker._suppress_done_recving == {"dst-quiet"}
        assert worker.get_finished(set()) == (set(), set())
        assert worker._suppress_done_recving == set()

    def test_consumer_wait_gives_up_at_the_pull_timeout(self):
        """_wait_for_recving returns at the pull deadline rather than blocking
        the model step forever on a load that never completes."""
        worker = _make_raiden_worker(tp_rank=0, tp_size=1, is_producer=False)
        engine = _FakeRaidenEngine()
        engine.poll_results = []
        worker._raiden_transfer_engine = engine
        worker._bind_stage3_request_ids("dst-stuck", "src-stuck")
        worker._stage3_controller_accepted.add("dst-stuck")

        with patch(f"{_MOD}.dist_utils.get_p2p_wait_pull_timeout", return_value=0):
            worker._wait_for_recving({"dst-stuck"})

        assert engine.calls == [("poll_stats",)]
        assert worker._done_recving == set()

    def test_finished_req_ids_prune_suppression_state(self):
        # A suppressed request whose recv never surfaces (or that finished
        # generating first) must not leak bookkeeping forever.
        worker = _make_raiden_worker(tp_rank=0, tp_size=1, is_producer=False)
        engine = _FakeRaidenEngine()
        engine.poll_results = [([], [], [])]
        worker._raiden_transfer_engine = engine
        worker._suppress_done_recving.add("req")

        worker.get_finished(finished_req_ids={"req"})

        assert worker._suppress_done_recving == set()

    def test_dp_port_configurations(self):
        worker = _make_raiden_worker(dp_rank=0, tp_size=1)
        assert worker.kv_transfer_port == 9100

        worker = _make_raiden_worker(dp_rank=1, tp_size=1)
        assert worker.kv_transfer_port == 9102

        worker = _make_raiden_worker(dp_rank=0, tp_size=4)
        assert worker.kv_transfer_port == 9100

        worker = _make_raiden_worker(dp_rank=1, tp_size=4)
        assert worker.kv_transfer_port == 9108

    def test_raiden_worker_queue_length_stats_producer_stage3(self):
        worker = _make_raiden_worker(tp_rank=0, is_producer=True)
        worker._stage3_registered_sends = {
            "req1": MagicMock(),
            "req2": MagicMock(),
            "req3": MagicMock(),
        }
        stats = worker.get_kv_connector_stats()
        assert stats is not None
        assert stats.data["prefill_queue_length"] == [3]

    def test_raiden_worker_queue_length_stats_consumer_stage3(self):
        worker = _make_raiden_worker(tp_rank=0, is_producer=False)
        worker._stage3_submitted_loads = {
            "req1": 1,
            "req2": 1,
            "req3": 1,
            "req4": 1,
            "req5": 1,
        }
        worker._stage3_terminal_loads = {"req1", "req2"}
        stats = worker.get_kv_connector_stats()
        assert stats is not None
        assert stats.data["decode_queue_length"] == [3]

    def test_raiden_worker_queue_length_stats_non_zero_tp_rank(self):
        worker = _make_raiden_worker(tp_rank=1, is_producer=True)
        worker._stage3_registered_sends = {"req1": MagicMock()}
        stats = worker.get_kv_connector_stats()
        assert stats is None


class TestTPUConnectorStats(unittest.TestCase):
    def setUp(self):
        self.registry = CollectorRegistry()
        metric_types = {
            Gauge: partial(Gauge, registry=self.registry),
            Counter: partial(Counter, registry=self.registry),
            Histogram: partial(Histogram, registry=self.registry),
        }
        labelnames = ["model_name", "engine"]
        per_engine_labelvalues = {0: ["my_model", "0"]}
        self.metrics = TpuKVConnectorPromMetrics(
            vllm_config=MagicMock(),
            metric_types=metric_types,
            labelnames=labelnames,
            per_engine_labelvalues=per_engine_labelvalues,
        )

    def test_tpu_stats_aggregation_queue_lengths(self):
        stats = TpuKVConnectorStats()
        reduced = stats.reduce()
        assert reduced["Prefill queue length"] == 0
        assert reduced["Decode queue length"] == 0
        assert stats.is_empty() is True

        stats.record_prefill_queue_length(5)
        stats.record_decode_queue_length(3)
        reduced = stats.reduce()
        assert reduced["Prefill queue length"] == 5
        assert reduced["Decode queue length"] == 3
        assert stats.is_empty() is False

    def test_prometheus_gauge_queue_lengths(self):
        mock_data = {
            "prefill_queue_length": [4],
            "decode_queue_length": [2],
        }
        self.metrics.observe(mock_data, engine_idx=0)
        prefill_gauge = self.metrics.gauge_tpu_prefill_queue_length[0]
        decode_gauge = self.metrics.gauge_tpu_decode_queue_length[0]
        assert prefill_gauge._value.get() == 4.0
        assert decode_gauge._value.get() == 2.0

    def test_tpu_connector_stats_constants(self):
        assert METRIC_TYPE_HISTOGRAM == "histogram"
        assert METRIC_TYPE_COUNTER == "counter"
        assert METRIC_TYPE_GAUGE == "gauge"
        assert DEFAULT_LABEL_VALUE == ""

    def test_dynamic_metrics_registration_and_observation(self):
        mock_telemetry = MagicMock()
        mock_desc = MagicMock()
        mock_desc.name = "dma_latency_ms"
        mock_desc.help = "DMA latency"
        mock_desc.type = "histogram"
        mock_desc.buckets = [1.0, 10.0, 100.0]
        mock_desc.label_names = []
        mock_telemetry.get_metric_metadata.return_value = [mock_desc]

        with (
            patch(
                "vllm_torchtpu.distributed.utils.get_raiden_telemetry_module",
                return_value=mock_telemetry,
            ),
            patch("vllm_torchtpu.distributed.utils.configure_raiden_telemetry"),
        ):
            registry = CollectorRegistry()
            metric_types = {
                Gauge: partial(Gauge, registry=registry),
                Counter: partial(Counter, registry=registry),
                Histogram: partial(Histogram, registry=registry),
            }
            metrics = TpuKVConnectorPromMetrics(
                vllm_config=MagicMock(),
                metric_types=metric_types,
                labelnames=["model_name", "engine"],
                per_engine_labelvalues={0: ["my_model", "0"]},
            )

            assert "tpu_raiden_dma_latency_ms" in metrics.dynamic_metrics

            mock_data = {
                "tpu_raiden_dma_latency_ms": [5.0, 15.0],
            }
            metrics.observe(mock_data, engine_idx=0)

            mtype, per_engine_obj, label_names = metrics.dynamic_metrics[
                "tpu_raiden_dma_latency_ms"
            ]
            hist = per_engine_obj[0]
            assert hist._sum.get() == 20.0

    def test_multi_dimensional_labeled_metrics_registration_and_observation(self):
        mock_telemetry = MagicMock()
        mock_desc1 = MagicMock()
        mock_desc1.name = "sent_bytes_total"
        mock_desc1.help = "Sent bytes"
        mock_desc1.type = "counter"
        mock_desc1.label_names = ["direction"]

        mock_desc2 = MagicMock()
        mock_desc2.name = "transfer_duration_ms"
        mock_desc2.help = "Transfer duration"
        mock_desc2.type = "histogram"
        mock_desc2.buckets = [1.0, 10.0, 100.0]
        mock_desc2.label_names = ["direction", "mode"]

        mock_desc3 = MagicMock()
        mock_desc3.name = "buffer_allocated_bytes"
        mock_desc3.help = "Allocated buffer bytes"
        mock_desc3.type = "gauge"
        mock_desc3.label_names = ["buffer_type"]

        mock_telemetry.get_metric_metadata.return_value = [
            mock_desc1,
            mock_desc2,
            mock_desc3,
        ]

        with (
            patch(
                "vllm_torchtpu.distributed.utils.get_raiden_telemetry_module",
                return_value=mock_telemetry,
            ),
            patch("vllm_torchtpu.distributed.utils.configure_raiden_telemetry"),
        ):
            registry = CollectorRegistry()
            metric_types = {
                Gauge: partial(Gauge, registry=registry),
                Counter: partial(Counter, registry=registry),
                Histogram: partial(Histogram, registry=registry),
            }
            metrics = TpuKVConnectorPromMetrics(
                vllm_config=MagicMock(),
                metric_types=metric_types,
                labelnames=["model_name", "engine"],
                per_engine_labelvalues={0: ["my_model", "0"]},
            )

            assert "tpu_raiden_sent_bytes_total" in metrics.dynamic_metrics
            assert "tpu_raiden_transfer_duration_ms" in metrics.dynamic_metrics
            assert "tpu_raiden_buffer_allocated_bytes" in metrics.dynamic_metrics

            mock_data = {
                'tpu_raiden_sent_bytes_total{direction="push"}': [1024.0],
                'tpu_raiden_sent_bytes_total{direction="pull"}': [512.0],
                'tpu_raiden_transfer_duration_ms{direction="pull",mode="direct"}': [
                    15.5
                ],
                'tpu_raiden_buffer_allocated_bytes{buffer_type="host_dram"}': [4096.0],
            }
            metrics.observe(mock_data, engine_idx=0)

            counter_obj = metrics.dynamic_metrics["tpu_raiden_sent_bytes_total"][1]
            push_counter = counter_obj.labels(
                model_name="my_model", engine="0", direction="push"
            )
            pull_counter = counter_obj.labels(
                model_name="my_model", engine="0", direction="pull"
            )
            assert push_counter._value.get() == 1024.0
            assert pull_counter._value.get() == 512.0

            hist_obj = metrics.dynamic_metrics["tpu_raiden_transfer_duration_ms"][1]
            pull_direct_hist = hist_obj.labels(
                model_name="my_model", engine="0", direction="pull", mode="direct"
            )
            assert pull_direct_hist._sum.get() == 15.5

            gauge_obj = metrics.dynamic_metrics["tpu_raiden_buffer_allocated_bytes"][1]
            host_gauge = gauge_obj.labels(
                model_name="my_model",
                engine="0",
                buffer_type="host_dram",
                local_rank="",
            )
            assert host_gauge._value.get() == 4096.0

            # Test observation with extra unexpected labels (safely ignored)
            mock_data_extra = {
                'tpu_raiden_sent_bytes_total{direction="push",unexpected="ignore"}': [
                    100.0
                ],
            }
            metrics.observe(mock_data_extra, engine_idx=0)
            assert push_counter._value.get() == 1124.0

    def test_raiden_metric_definitions_with_none_labelnames(self):
        mock_telemetry = MagicMock()
        mock_desc1 = MagicMock()
        mock_desc1.name = "unlabeled_metric"
        mock_desc1.help = "Unlabeled metric"
        mock_desc1.type = "counter"
        mock_desc1.label_names = None

        mock_desc2 = MagicMock()
        mock_desc2.name = "labeled_metric"
        mock_desc2.help = "Labeled metric"
        mock_desc2.type = "gauge"
        mock_desc2.label_names = ["dim"]

        mock_desc3 = MagicMock()
        mock_desc3.name = "hist_metric"
        mock_desc3.help = "Hist metric"
        mock_desc3.type = "histogram"
        mock_desc3.buckets = [1.0, 10.0]
        mock_desc3.label_names = None

        mock_telemetry.get_metric_metadata.return_value = [
            mock_desc1,
            mock_desc2,
            mock_desc3,
        ]

        with (
            patch(
                "vllm_torchtpu.distributed.utils.get_raiden_telemetry_module",
                return_value=mock_telemetry,
            ),
            patch("vllm_torchtpu.distributed.utils.configure_raiden_telemetry"),
        ):
            registry = CollectorRegistry()
            defs = RaidenDynamicPromMetrics(
                metric_types={
                    Gauge: partial(Gauge, registry=registry),
                    Counter: partial(Counter, registry=registry),
                    Histogram: partial(Histogram, registry=registry),
                },
                labelnames=None,
                per_engine_labelvalues={0: ["my_model", "0"]},
            ).dynamic_metrics
            assert "tpu_raiden_unlabeled_metric" in defs
            assert "tpu_raiden_labeled_metric" in defs
            assert "tpu_raiden_hist_metric" in defs
            assert isinstance(defs["tpu_raiden_unlabeled_metric"][1], dict)
            assert 0 in defs["tpu_raiden_unlabeled_metric"][1]
            assert defs["tpu_raiden_unlabeled_metric"][2] == []
            assert defs["tpu_raiden_labeled_metric"][2] == ["dim", "local_rank"]
            assert defs["tpu_raiden_hist_metric"][2] == []


# ---------------------------------------------------------------------------
# GLM-5.2 admission topology: prefill tp{N}/dp1 -> decode tp1/dp{M} only.
# ---------------------------------------------------------------------------


def test_glm_tag_geometry_measures_manifest_in_fixed_tag_order():
    from vllm_torchtpu.distributed.kv_transfer.raiden import pool_manifest as rpm

    from .raiden_test_utils import glm_named_kv_caches

    manifest = rpm.build_glm_mla_pool_manifest(
        named_kv_caches=glm_named_kv_caches(), raw_tensors=(), block_size_tokens=1024
    )
    geometry = TPURaidenConnectorWorker._measure_glm_tag_geometry(manifest)
    assert list(geometry) == ["mla.nope", "mla.rope", "dsa.idx"]
    assert geometry["mla.nope"] == (1024 * 512, 512)
    assert geometry["mla.rope"] == (256 * 512, 512)
    assert geometry["dsa.idx"] == (256 * 1024, 1024)


@pytest.mark.parametrize(
    ("is_producer", "tp_size", "dp_size", "expected"),
    [
        (True, 8, 1, "tp8_prefill"),
        (False, 1, 8, "dp8_decode"),
        (False, 1, 1, "dp1_decode"),
    ],
)
def test_glm_admission_topology_accepts_supported_shapes(
    is_producer, tp_size, dp_size, expected
):
    worker = _make_raiden_worker(
        tp_rank=0, tp_size=tp_size, is_producer=is_producer, dp_size=dp_size, pcp_size=1
    )

    assert worker._raiden_glm_admission_topology() == expected


@pytest.mark.parametrize(
    ("is_producer", "tp_size", "dp_size", "pcp_size", "message"),
    [
        # A TP>1 decode engine would need one plan per destination worker
        (False, 4, 2, 1, "consumer tensor_parallel_size=4"),
        # A DP>1 prefill engine has no single source unit set.
        (True, 8, 2, 1, "producer tensor_parallel_size=8"),
        # PCP is not supported on either role.
        (False, 1, 8, 2, "prefill_context_parallel_size=2"),
    ],
)
def test_glm_admission_topology_rejects_unsupported_shapes(
    is_producer, tp_size, dp_size, pcp_size, message
):
    worker = _make_raiden_worker(
        tp_rank=0,
        tp_size=tp_size,
        is_producer=is_producer,
        dp_size=dp_size,
        pcp_size=pcp_size,
    )

    with pytest.raises(ValueError, match=message):
        worker._raiden_glm_admission_topology()


@pytest.mark.parametrize(
    ("rope_layout", "good_interleave", "bad_interleave", "expected_min"),
    [
        ("sparsecore", 8, 4, 8),
        ("tensorcore", 4, 2, 4),
    ],
)
def test_glm_pp_to_dcp_destination_interleave_tracks_rope_layout(
    monkeypatch, rope_layout, good_interleave, bad_interleave, expected_min
):
    """PP -> DCP GLM transfers copy whole packed rows: SparseCore RoPE packs
    8 tokens/row (min interleave 8), while TensorCore packs 4 tokens/row."""
    monkeypatch.setenv("TPU_SPARSE_MLA_ROPE_LAYOUT", rope_layout)
    worker = _make_raiden_worker(
        tp_rank=0, tp_size=1, pp_size=4, is_producer=True, block_size=256
    )
    extra = {
        "destination_decode_context_parallel_size": 8,
        "destination_cp_kv_cache_interleave_size": good_interleave,
    }
    worker.vllm_config.kv_transfer_config.kv_connector_extra_config = extra
    with patch(f"{_MOD}._raiden_dst_shards", return_value=8):
        assert worker._raiden_glm_admission_topology() == "tp1_prefill"
        extra["destination_cp_kv_cache_interleave_size"] = bad_interleave
        with pytest.raises(
            ValueError,
            match=f"multiple of {expected_min} that divides the page",
        ):
            worker._raiden_glm_admission_topology()


# ---------------------------------------------------------------------------
# GLM-5.2 DCP producer -> DCP decode: each rank ships its own pages whole.
# ---------------------------------------------------------------------------


def _glm_dcp_config(cfg, *, dst_interleave=4):
    cfg.parallel_config.decode_context_parallel_size = 16
    cfg.parallel_config.cp_kv_cache_interleave_size = 4
    cfg.kv_transfer_config.kv_connector_extra_config = {
        "destination_decode_context_parallel_size": 16,
        "destination_cp_kv_cache_interleave_size": dst_interleave,
    }


def _glm_dcp_worker(*, dst_interleave=4):
    worker = _make_raiden_worker(tp_rank=3, tp_size=16, block_size=256)
    _glm_dcp_config(worker.vllm_config, dst_interleave=dst_interleave)
    return worker


def test_glm_admission_topology_admits_dcp_producer_of_same_geometry():
    with (
        patch(f"{_MOD}._raiden_dst_shards", return_value=16),
        patch("vllm_torchtpu.distributed.dcp.get_dcp_rank", return_value=3),
    ):
        topology = _glm_dcp_worker()._raiden_glm_admission_topology()
        with pytest.raises(ValueError, match="TP size and interleave to equal"):
            _glm_dcp_worker(dst_interleave=256)._raiden_glm_admission_topology()

    assert topology == "tp16dcp16_prefill"


def test_glm_dcp_producer_publishes_whole_scheduler_blocks():
    producer = _make_raiden_scheduler(is_producer=True, block_size=256, tp_size=16)
    _glm_dcp_config(producer.vllm_config)
    req = SimpleNamespace(
        request_id="dcp",
        num_prompt_tokens=10_000,
        num_computed_tokens=10_000,
        status=RequestStatus.FINISHED_LENGTH_CAPPED,
        kv_transfer_params=None,
    )
    with (
        patch(f"{_MOD}._use_raiden_glm_admission", return_value=True),
        patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_CONTROLLER_ADDRESS", "p:27000"),
        patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_ENGINE_ID", "producer"),
        patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_TRANSFER_PARALLELISM", 16),
        patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_MAX_TRANSFER_TOKENS", None),
        patch(f"{_MOD}._raiden_dst_shards", return_value=16),
    ):
        # 9999 transfer tokens over 256-token pages at DCP16: three 4096-token
        # scheduler blocks.
        delay, params = producer.request_finished(req, [100, 101, 102])

    assert delay
    assert params["num_tokens"] == 9999
    assert producer.reqs_to_send["dcp"].local_block_ids == [100, 101, 102]


# The producer's own DCP size fixes its pages; the destination's, equal by
# admission (bypassed at 8), does not.
@pytest.mark.parametrize("dst_dcp", [16, 8])
def test_glm_dcp_producer_registers_its_pages_whole_to_its_dcp_rank(dst_dcp):
    worker = _glm_dcp_worker()
    extra = worker.vllm_config.kv_transfer_config.kv_connector_extra_config
    extra["destination_decode_context_parallel_size"] = dst_dcp
    geometry = {
        "mla.nope": (256 * 512, 512),
        "mla.rope": (64 * 512, 512),
        "dsa.idx": (64 * 1024, 1024),
    }
    worker._stage3_row_geometry = geometry
    facade = _FakeRaidenControllerFacade()
    worker._raiden_controller_facade = facade
    worker._raiden_controller_address = "localhost:27000"
    worker._raiden_work_unit = SimpleNamespace(job_name="prefill", rank=3)
    meta = TPUConnectorMetadata()
    meta.reqs_to_send["request"] = SendMeta(
        uuid=123, local_block_ids=[40, 7, 19], num_tokens=9999, expiration_time=1e20
    )

    with (
        patch(f"{_MOD}._use_raiden_glm_admission", return_value=True),
        patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_TRANSFER_PARALLELISM", 16),
        patch(f"{_MOD}._raiden_dst_shards", return_value=16),
    ):
        worker._register_stage3_request_blocks(meta)

    (call,) = facade.register_request_blocks_calls
    assert call["block_ids"] == [40, 7, 19]
    assert [registration.tag for registration in call["pool_spans"]] == list(geometry)
    for registration in call["pool_spans"]:
        live = geometry[registration.tag][0]
        assert [
            (
                span.src_block_ordinal,
                span.src_offset_bytes,
                span.dst_offset_bytes,
                span.size_bytes,
                span.dst_unit_ordinal,
            )
            for span in registration.spans
        ] == [(page, 0, page * live, live, 3) for page in range(3)]


# ---------------------------------------------------------------------------
# DeepSeek-V4 worker plan and per-group span registration
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("tp_size", "pcp_size", "pp_size"), [(2, 1, 1), (1, 4, 1), (1, 1, 2)]
)
def test_dsv4_admission_rejects_striped_topology(
    raiden_pd_env, tp_size, pcp_size, pp_size
):
    raiden_pd_env(TPU_RAIDEN_DSV4_ADMISSION="1", TPU_RAIDEN_TRANSFER_PARALLELISM="1")
    cfg = _make_vllm_config(
        tp_size=tp_size, dp_size=4, pcp_size=pcp_size, pp_size=pp_size
    )

    with pytest.raises(ValueError, match=r"DP attention only \(tp1/pcp1/pp1\)"):
        raiden_dsv4_admission_topology(cfg, is_producer=True)


@pytest.mark.parametrize("is_producer", [True, False])
def test_dsv4_admission_rejects_non_unit_transfer_parallelism(
    raiden_pd_env, is_producer
):
    raiden_pd_env(TPU_RAIDEN_DSV4_ADMISSION="1", TPU_RAIDEN_TRANSFER_PARALLELISM="8")
    cfg = _make_vllm_config(is_producer=is_producer, tp_size=1, dp_size=4)

    with pytest.raises(ValueError, match=r"TPU_RAIDEN_TRANSFER_PARALLELISM=1"):
        raiden_dsv4_admission_topology(cfg, is_producer=is_producer)


@pytest.mark.parametrize(
    ("is_producer", "name"), [(True, "dp4_prefill"), (False, "dp4_decode")]
)
def test_dsv4_admission_accepts_dp_topology(raiden_pd_env, is_producer, name):
    raiden_pd_env(TPU_RAIDEN_DSV4_ADMISSION="1", TPU_RAIDEN_TRANSFER_PARALLELISM="1")
    cfg = _make_vllm_config(is_producer=is_producer, tp_size=1, dp_size=4)

    assert raiden_dsv4_admission_topology(cfg, is_producer=is_producer) == name


def _dsv4_worker_plan(worker):
    named, groups = dsv4_materialization()
    manifest = rpm.build_dsv4_pool_manifest(
        named_kv_caches=named, kv_cache_groups=groups, raw_tensors=()
    )
    return worker._measure_dsv4_pool_plan(manifest, groups), groups


def test_dsv4_pool_plan_binds_each_tag_to_its_groups_page_geometry():
    worker = _make_raiden_worker(tp_rank=0, tp_size=1, is_producer=True, dp_size=8)
    plan, _ = _dsv4_worker_plan(worker)

    # Byte geometry, per tag. Two tags of one group share a plan position and
    # differ only in how many bytes a row carries.
    assert [
        (
            pool.tag,
            pool.plan_position,
            pool.page_tokens,
            pool.live_bytes_per_block,
            pool.row_bytes,
        )
        for pool in plan
    ] == [
        ("dsv4.csa.nope.g0", 0, 1024, 131072, 512),
        ("dsv4.csa.rope.g0", 0, 1024, 32768, 512),
        ("dsv4.idx.g1", 1, 1024, 33792, 1024),
        ("dsv4.hca.g2", 2, 256, 262144, 512),
        ("dsv4.swa.g3", 3, 128, 131072, 512),
        ("dsv4.state.csa.g4", 4, 1024, 131072, 512),
        ("dsv4.state.idx.g5", 5, 1024, 33792, 1024),
        ("dsv4.state.hca.g6", 6, 256, 131072, 512),
    ]
    # Trim geometry lives on the groups instead, one entry per block table the
    # scheduler sends. SWA and each compressor state role carry a window.
    assert [
        (group.cache_group_index, group.page_tokens, group.window_tokens)
        for group in worker._stage3_dsv4_transfer_groups
    ] == [
        (0, 1024, None),
        (1, 1024, None),
        (2, 256, None),
        (3, 128, 128),
        (4, 1024, 1024),
        (5, 1024, 1024),
        (6, 256, 256),
    ]


def _dsv4_trim_worker(*groups):
    worker = _make_raiden_worker(tp_rank=0, tp_size=1, is_producer=True)
    worker._stage3_dsv4_transfer_groups = tuple(
        _Stage3TransferGroup(
            cache_group_index=index,
            page_tokens=page_tokens,
            window_tokens=window_tokens,
        )
        for index, (page_tokens, window_tokens) in enumerate(groups)
    )
    return worker


def test_dsv4_window_trim_keeps_only_the_live_pages():
    """Each group is trimmed against its own page size and window.

    1534 tokens over 128-token pages is 12 pages, and the window keeps the
    last two, matching SlidingWindowManager's (1534 - 128 + 1) // 128 == 10
    skip. The dropped entries are all the same null block, and Raiden rejects
    a destination list that repeats an ID. The full-attention group beside it
    keeps every page and every token.
    """
    worker = _dsv4_trim_worker((128, 128), (1024, None))
    trimmed = worker._stage3_dsv4_group_blocks(
        SimpleNamespace(group_block_ids=[[0] * 10 + [41, 42], [7, 8]]), 1534
    )

    assert [(group.pages, group.num_tokens) for group in trimmed] == [
        ([41, 42], 1534 - 10 * 128),
        ([7, 8], 1534),
    ]


def test_dsv4_window_trim_rejects_a_table_that_still_repeats_a_page():
    worker = _dsv4_trim_worker((128, 128))
    with pytest.raises(ValueError, match="still repeats a page"):
        worker._stage3_dsv4_group_blocks(
            SimpleNamespace(group_block_ids=[[0] * 10 + [41, 41]]), 1534
        )


def test_dsv4_pool_plan_rejects_a_tag_outside_the_transfer_plan():
    worker = _make_raiden_worker(tp_rank=0, tp_size=1, is_producer=True)
    named, groups = dsv4_materialization()
    manifest = rpm.build_dsv4_pool_manifest(
        named_kv_caches=named, kv_cache_groups=groups, raw_tensors=()
    )
    with pytest.raises(RuntimeError, match="not in the Stage-3 transfer plan"):
        worker._measure_dsv4_pool_plan(manifest, groups[:3])


def test_dsv4_group_blocks_must_match_the_admitted_plan():
    worker = _make_raiden_worker(tp_rank=0, tp_size=1, is_producer=True)
    _dsv4_worker_plan(worker)

    with pytest.raises(RuntimeError, match="the scheduler supplied none"):
        worker._stage3_dsv4_group_blocks(SimpleNamespace(group_block_ids=None), 1024)
    with pytest.raises(RuntimeError, match="do not match the admitted"):
        worker._stage3_dsv4_group_blocks(
            SimpleNamespace(group_block_ids=[[1], [2]]), 1024
        )


def test_dsv4_producer_registers_one_span_set_per_cache_group():
    """Every tag replays over its own group's pages, and no page is shared."""
    worker = _make_raiden_worker(
        tp_rank=0, tp_size=1, is_producer=True, dp_size=8, block_size=1024
    )
    plan, _ = _dsv4_worker_plan(worker)
    worker._stage3_dsv4_plan = plan
    facade = _FakeRaidenControllerFacade()
    unit = SimpleNamespace(
        job_name="dsv4-prefill",
        job_replica_id="producer-engine-rank0",
        data_name="kv.dsv4",
        data_replica_idx=0,
    )
    worker._raiden_transfer_engine = _FakeRaidenEngine()
    worker._raiden_controller_facade = facade
    worker._raiden_controller_address = "prefill-controller.test:27000"
    worker._raiden_work_unit = unit

    # 1024 tokens: one page for the 1024-token groups, four for HCA's
    # 256-token pages, eight for SWA's 128-token pages. The tables are
    # disjoint, which is the only thing keeping the aliased arrays apart.
    # SWA and HCA state each have a one-page window, so vLLM has already
    # replaced their leading entries with the null block.
    group_block_ids = [
        [10],
        [20],
        [30, 31, 32, 33],
        [0, 0, 0, 0, 0, 0, 0, 47],
        [50],
        [60],
        [0, 0, 0, 73],
    ]
    live_override = {"dsv4.swa.g3": [47], "dsv4.state.hca.g6": [73]}
    meta = TPUConnectorMetadata()
    meta.reqs_to_send["dsv4-req"] = MagicMock(
        uuid=99,
        local_block_ids=[10],
        group_block_ids=group_block_ids,
        num_tokens=1024,
        expiration_time=1e20,
    )

    with (
        patch(f"{_MOD}.tpu_envs.TPU_USE_RAIDEN_KV_CACHE_MANAGER", True, create=True),
        patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_DSV4_ADMISSION", True, create=True),
        patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_TRANSFER_PARALLELISM", 1, create=True),
    ):
        worker.process_send_load(meta)

    assert len(facade.register_request_blocks_calls) == 1
    call = facade.register_request_blocks_calls[0]
    assert call["req_id"] == "dsv4-req"
    assert call["uuid"] == 99
    assert call["unit"] is unit
    # D5 keys on one list per request; the per-tag pages ride in the spans.
    assert call["block_ids"] == [10]
    assert [(reg.tag, list(reg.block_ids)) for reg in call["pool_spans"]] == [
        (
            pool.tag,
            live_override.get(pool.tag, group_block_ids[pool.plan_position]),
        )
        for pool in plan
    ]
    assert all(reg.dst_space_version == 1 for reg in call["pool_spans"])
    # Each pool declares its whole request: full pages everywhere, because
    # 1024 tokens divides every group's page size. SWA and HCA state declare
    # only the one page still inside their windows.
    declared = {reg.tag: reg.declared_bytes for reg in call["pool_spans"]}
    assert declared["dsv4.csa.nope.g0"] == 131072
    assert declared["dsv4.hca.g2"] == 4 * 262144
    assert declared["dsv4.swa.g3"] == 131072
    assert declared["dsv4.state.hca.g6"] == 131072


def test_dsv4_producer_trims_the_block_list_it_registers():
    """The registered list is trimmed the same way the spans are.

    On hardware the first plan position is windowed, so its table arrives with
    a null-block prefix. Registering that table raw made the controller reject
    the request with "block_ids must not contain duplicates" as soon as a
    prompt ran long enough to push a page out of the window.
    """
    worker = _make_raiden_worker(
        tp_rank=0, tp_size=1, is_producer=True, dp_size=8, block_size=1024
    )
    plan, _ = _dsv4_worker_plan(worker)
    worker._stage3_dsv4_plan = plan
    # Give the first position a window one page wide, as the served config
    # does. Everything else keeps the geometry admission measured.
    groups = list(worker._stage3_dsv4_transfer_groups)
    groups[0] = _Stage3TransferGroup(
        cache_group_index=0, page_tokens=1024, window_tokens=1024
    )
    worker._stage3_dsv4_transfer_groups = tuple(groups)

    facade = _FakeRaidenControllerFacade()
    unit = SimpleNamespace(
        job_name="dsv4-prefill",
        job_replica_id="producer-engine-rank0",
        data_name="kv.dsv4",
        data_replica_idx=0,
    )
    worker._raiden_transfer_engine = _FakeRaidenEngine()
    worker._raiden_controller_facade = facade
    worker._raiden_controller_address = "prefill-controller.test:27000"
    worker._raiden_work_unit = unit

    # 2048 tokens. Every windowed group has already had its out-of-window
    # entries replaced with the null block: one of each 1024-token windowed
    # group's two pages, seven of HCA state's eight, and fifteen of SWA's
    # sixteen.
    group_block_ids = [
        [0, 11],
        [20, 21],
        list(range(30, 38)),
        [0] * 15 + [47],
        [0, 51],
        [0, 61],
        [0] * 7 + [77],
    ]
    meta = TPUConnectorMetadata()
    meta.reqs_to_send["dsv4-req"] = MagicMock(
        uuid=99,
        local_block_ids=[11],
        group_block_ids=group_block_ids,
        num_tokens=2048,
        expiration_time=1e20,
    )

    with (
        patch(f"{_MOD}.tpu_envs.TPU_USE_RAIDEN_KV_CACHE_MANAGER", True, create=True),
        patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_DSV4_ADMISSION", True, create=True),
        patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_TRANSFER_PARALLELISM", 1, create=True),
    ):
        worker.process_send_load(meta)

    call = facade.register_request_blocks_calls[0]
    assert call["block_ids"] == [11]
    spans = {reg.tag: list(reg.block_ids) for reg in call["pool_spans"]}
    assert spans["dsv4.csa.nope.g0"] == [11]
    assert spans["dsv4.csa.rope.g0"] == [11]
    assert spans["dsv4.swa.g3"] == [47]
    # One live page, so one page of bytes, not the two the raw table spans.
    declared = {reg.tag: reg.declared_bytes for reg in call["pool_spans"]}
    assert declared["dsv4.csa.nope.g0"] == 131072


class TestPipelineParallelProducer:
    """Pipeline-parallel prefill (PP x TP1) as a Stage-3 source: each stage
    transfers every token of its own layers and pools pair up by layer."""

    @staticmethod
    def _stage_manifest():
        from vllm_torchtpu.distributed.kv_transfer.raiden.pool_manifest import (
            PoolEntry,
            PoolManifest,
            RegionSpec,
        )

        def pool(tag, layer):
            return PoolEntry(
                tag=tag,
                layer_name=f"model.layers.{layer}.x",
                storage_index=0,
                base_offset_bytes=0,
                block_stride_bytes=1024,
                num_blocks=4,
                regions=(RegionSpec("live", 0, 1024, 1024, 1),),
                dtype_tag="uint8",
            )

        # Stage holding layers 0..4: one FA layer (3), four GDN layers.
        return PoolManifest(
            binding="private_typed",
            storages=[object()],
            pools=[
                pool("gdn.conv.g0.l0", 0),
                pool("gdn.ssm.g0.l0", 0),
                pool("gdn.conv.g0.l1", 1),
                pool("gdn.ssm.g0.l1", 1),
                pool("fa.l3", 3),
                pool("gdn.conv.g0.l4", 4),
                pool("gdn.ssm.g0.l4", 4),
            ],
        )

    def test_topology_names_the_stage_count(self):
        worker = _make_raiden_worker(tp_rank=0, tp_size=1, pp_size=8)
        assert worker._raiden_qwen35_admission_topology() == "pp8_prefill"
        consumer = _make_raiden_worker(
            tp_rank=0, tp_size=1, is_producer=False, dp_size=8
        )
        assert consumer._raiden_qwen35_admission_topology() == "dp8_decode"

    def test_transfer_rank_is_the_stage_and_spans_are_contiguous(self):
        worker = _make_raiden_worker(tp_rank=0, tp_size=1, pp_size=4)
        group = SimpleNamespace(rank_in_group=2)
        with patch("vllm.distributed.parallel_state.get_pp_group", return_value=group):
            assert worker._local_raiden_transfer_rank() == 2
        # A stage owns every token: no PCP interleave applies.
        assert worker._raiden_interleave_tokens(4096, 4) == 4096

    def test_parallelism_must_be_the_stage_count_with_per_layer_tags(self):
        worker = _make_raiden_worker(tp_rank=0, tp_size=1, pp_size=4)
        with patch(
            f"{_MOD}.tpu_envs.TPU_RAIDEN_POOL_TAGS_PER_LAYER", True, create=True
        ):
            worker._validate_stage3_transfer_parallelism(4)
            with pytest.raises(ValueError, match="PP stage count"):
                worker._validate_stage3_transfer_parallelism(8)
        with (
            patch(
                f"{_MOD}.tpu_envs.TPU_RAIDEN_POOL_TAGS_PER_LAYER", False, create=True
            ),
            pytest.raises(ValueError, match="TPU_RAIDEN_POOL_TAGS_PER_LAYER"),
        ):
            worker._validate_stage3_transfer_parallelism(4)

    def test_registration_tags_follow_the_stage_manifest(self):
        worker = _make_raiden_worker(tp_rank=0, tp_size=1, pp_size=8)
        worker._raiden_manifest = self._stage_manifest()
        worker._stage3_state_group_count = 1
        with patch(
            f"{_MOD}.tpu_envs.TPU_RAIDEN_POOL_TAGS_PER_LAYER", True, create=True
        ):
            assert worker._stage3_fa_registration_tags() == ["fa.l3"]
            assert worker._stage3_state_registration_tags() == [
                ("gdn.conv.g0.l0", 0),
                ("gdn.conv.g0.l1", 0),
                ("gdn.conv.g0.l4", 0),
                ("gdn.ssm.g0.l0", 0),
                ("gdn.ssm.g0.l1", 0),
                ("gdn.ssm.g0.l4", 0),
            ]
        with patch(
            f"{_MOD}.tpu_envs.TPU_RAIDEN_POOL_TAGS_PER_LAYER", False, create=True
        ):
            assert worker._stage3_fa_registration_tags() == ["fa"]
            assert worker._stage3_state_registration_tags() == [
                ("gdn.conv.g0", 0),
                ("gdn.ssm.g0", 0),
            ]

    def test_scheduler_expects_one_report_per_stage(self):
        cfg = _make_vllm_config(is_producer=True, pp_size=8)
        scheduler = TPURaidenConnectorScheduler(cfg)
        assert scheduler.get_finished_count() == 8


class TestPipelineParallelConsumer:
    """Pipeline-parallel decode (PP x TP1) as a Stage-3 destination."""

    def test_topology_and_transfer_rank(self):
        worker = _make_raiden_worker(tp_rank=0, tp_size=1, is_producer=False, pp_size=8)
        assert worker._raiden_qwen35_admission_topology() == "pp8_decode"
        group = SimpleNamespace(rank_in_group=5)
        with patch("vllm.distributed.parallel_state.get_pp_group", return_value=group):
            assert worker._local_raiden_transfer_rank() == 5

    def test_stage_names_every_prefill_stage_as_source(self):
        worker = _make_raiden_worker(tp_rank=0, tp_size=1, is_producer=False, pp_size=8)
        meta = SimpleNamespace(
            src_parallelism=8,
            src_job_name="prefill",
            src_engine_id="p",
            src_data_replica_idx=0,
        )
        group = SimpleNamespace(rank_in_group=3)
        with (
            patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_TRANSFER_PARALLELISM", 8, create=True),
            patch("vllm.distributed.parallel_state.get_pp_group", return_value=group),
        ):
            units = worker._stage3_source_work_units(meta)
        assert [unit.job_replica_id for unit in units] == [
            f"p-rank{rank}" for rank in range(8)
        ]

    def test_each_stage_is_its_own_endpoint_and_unit(self):
        worker = _make_raiden_worker(tp_rank=0, tp_size=1, is_producer=False, pp_size=8)
        group = SimpleNamespace(rank_in_group=5)
        with patch("vllm.distributed.parallel_state.get_pp_group", return_value=group):
            assert worker._raiden_endpoint_identity() == (5, 5)
            fields = worker._raiden_work_unit_fields(5)
        assert fields["job_replica_id"].endswith("-rank5")
        assert fields["data_replica_idx"] == worker.dp_rank

    def test_non_pipelined_consumer_is_one_endpoint_per_engine(self):
        worker = _make_raiden_worker(tp_rank=0, tp_size=1, is_producer=False, pp_size=1)
        assert worker._raiden_endpoint_identity() == (0, worker.dp_rank)
        fields = worker._raiden_work_unit_fields(0)
        assert "-rank" not in fields["job_replica_id"]

    def test_stage_count_mismatch_is_rejected(self):
        worker = _make_raiden_worker(tp_rank=0, tp_size=1, is_producer=False, pp_size=4)
        meta = SimpleNamespace(
            src_parallelism=8,
            src_job_name="prefill",
            src_engine_id="p",
            src_data_replica_idx=0,
        )
        with (
            patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_TRANSFER_PARALLELISM", 8, create=True),
            pytest.raises(ValueError, match="same stage count"),
        ):
            worker._stage3_source_work_units(meta)

    def test_scheduler_expects_one_report_per_decode_stage(self):
        cfg = _make_vllm_config(is_producer=False, pp_size=8)
        scheduler = TPURaidenConnectorScheduler(cfg)
        assert scheduler.get_finished_count() == 8


class _FakeReshardStoreModule:
    def __init__(self, supports_ttl: bool):
        self.SUPPORTS_REQUEST_REGISTRY_TTL = supports_ttl
        self.calls: list[dict] = []
        module = self

        class RaidenId:
            def __init__(self, **fields):
                self.fields = fields

        class ReshardStore:
            def __init__(self, **kwargs):
                if (
                    "request_registry_ttl_s" in kwargs
                    and not module.SUPPORTS_REQUEST_REGISTRY_TTL
                ):
                    raise TypeError(
                        "unexpected keyword argument 'request_registry_ttl_s'"
                    )
                module.calls.append(dict(kwargs))
                self.request_registry_ttl_s = kwargs.get(
                    "request_registry_ttl_s", 600.0
                )
                self.reshard_service_port = kwargs["reshard_service_port"]

        self.RaidenId = RaidenId
        self.ReshardStore = ReshardStore


def _host_reshard_store(supports_ttl: bool, pull_timeout: int):
    worker = _make_raiden_worker(
        tp_rank=0, tp_size=1, is_producer=True, dp_size=1, pcp_size=8, block_size=4096
    )
    worker._local_raiden_transfer_rank = MagicMock(return_value=0)
    fake = _FakeReshardStoreModule(supports_ttl)
    # `from tpu_sync.api.torch import reshard_store` resolves the attribute
    # on the package object, so the fake must hang off it as well.
    torch_pkg = MagicMock()
    torch_pkg.reshard_store = fake
    modules = {
        "tpu_sync": MagicMock(),
        "tpu_sync.api": MagicMock(),
        "tpu_sync.api.torch": torch_pkg,
        "tpu_sync.api.torch.reshard_store": fake,
    }
    with (
        patch.dict(sys.modules, modules),
        patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_RESHARD_IMPL", "store", create=True),
        patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_ADVERTISE_HOST", "10.0.0.1", create=True),
        patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_RESHARD_PORT_BASE", 27000, create=True),
        patch(
            f"{_MOD}.tpu_envs.TPU_RAIDEN_STORE_DISPATCH_PORT_BASE", 27100, create=True
        ),
        patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_JOB_NAME", "prefill", create=True),
        patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_ENGINE_ID", "prefill-engine", create=True),
        patch(
            f"{_MOD}.dist_utils.get_p2p_wait_pull_timeout", return_value=pull_timeout
        ),
    ):
        worker._maybe_host_reshard_store()
    return worker, fake


def test_maybe_host_reshard_store_passes_registry_ttl_from_lease():
    """Store mode sizes the registry TTL from the producer lease: pull
    timeout + max(60s, 10%), so the registry outlives the pinned blocks."""
    worker, fake = _host_reshard_store(supports_ttl=True, pull_timeout=6000)
    assert worker._reshard_store is not None
    assert len(fake.calls) == 1
    call = fake.calls[0]
    assert call["request_registry_ttl_s"] == 6600.0
    assert call["store_server_ip"] == "10.0.0.1"
    assert call["reshard_service_port"] == 27000
    assert call["raiden_controller_port"] == 27100
    assert call["raiden_id"].fields == {
        "job_name": "prefill",
        "job_replica_id": "prefill-engine",
        "data_name": "reshard_store",
        "data_replica_idx": 0,
    }


def test_store_mode_peer_rank_waits_past_30s_for_dispatch_controller_ready():
    """Peer ranks constructing the Raiden transfer engine in store mode must
    tolerate >30s initialization skew while rank-0 brings up ReshardStore."""
    worker = _make_raiden_worker(
        tp_rank=0, tp_size=1, is_producer=True, dp_size=1, pcp_size=8
    )
    worker._local_raiden_transfer_rank = MagicMock(return_value=3)
    engine = _FakeAdmissionRaidenEngine()
    worker._new_raiden_manager = MagicMock(return_value=engine)
    storage = object()

    now = [1_700_000_000.0]
    ready_at = now[0] + 45.0
    dialed_addresses: list[tuple[str, int]] = []

    def fake_create_connection(address: tuple[str, int], timeout: float = 0.5):
        dialed_addresses.append(address)
        if now[0] < ready_at:
            raise ConnectionRefusedError("rank-0 dispatch controller not ready")
        return MagicMock()

    with (
        patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_TRANSFER_PARALLELISM", 8, create=True),
        patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_RESHARD_IMPL", "store", create=True),
        patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_ADVERTISE_HOST", "10.0.0.1", create=True),
        patch(
            f"{_MOD}.tpu_envs.TPU_RAIDEN_STORE_DISPATCH_PORT_BASE", 27100, create=True
        ),
        patch(f"{_MOD}.dist_utils.get_p2p_wait_pull_timeout", return_value=12.0),
        patch(f"{_MOD}.time.time", side_effect=lambda: now[0]),
        patch(
            f"{_MOD}.time.sleep",
            side_effect=lambda _dt: now.__setitem__(0, now[0] + 15.0),
        ),
        patch("socket.create_connection", side_effect=fake_create_connection),
    ):
        result = worker._construct_raiden_transfer_engine([storage])

    assert result is engine
    assert len(dialed_addresses) == 4
    assert set(dialed_addresses) == {("10.0.0.1", 27100)}
    worker._new_raiden_manager.assert_called_once_with(
        kv_caches=[storage],
        node_id=3,
        local_control_port=9106,
        max_blocks=worker._max_request_blocks(),
        num_slots=1,
        timeout_s=12.0,
        listener_port=0,
        parallelism=8,
        raiden_worker_port=0,
        raiden_controller_address="10.0.0.1:27100",
        worker_id="worker_3",
    )

    # Exceeding the 300s deadline still raises TimeoutError.
    now[0] = 1_700_000_000.0
    ready_at = now[0] + 305.0
    with (
        patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_TRANSFER_PARALLELISM", 8, create=True),
        patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_RESHARD_IMPL", "store", create=True),
        patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_ADVERTISE_HOST", "10.0.0.1", create=True),
        patch(
            f"{_MOD}.tpu_envs.TPU_RAIDEN_STORE_DISPATCH_PORT_BASE", 27100, create=True
        ),
        patch(f"{_MOD}.dist_utils.get_p2p_wait_pull_timeout", return_value=12.0),
        patch(f"{_MOD}.time.time", side_effect=lambda: now[0]),
        patch(
            f"{_MOD}.time.sleep",
            side_effect=lambda _dt: now.__setitem__(0, now[0] + 60.0),
        ),
        patch("socket.create_connection", side_effect=fake_create_connection),
        pytest.raises(
            TimeoutError,
            match="Timed out waiting for address 10.0.0.1:27100 to be ready",
        ),
    ):
        worker._construct_raiden_transfer_engine([storage])


# ---------------------------------------------------------------------------
# Block-major unified pool
# ---------------------------------------------------------------------------

_FINGERPRINT = "vllm_torchtpu.distributed.kv_transfer.raiden.layout_fingerprint"
_BM_LAYOUT = BlockMajorPoolLayout(
    num_blocks=4, num_pools=3, split=4, pool_index_by_layer={}
)


class _ManifestBuilt(Exception):
    pass


def _block_major_admission_worker():
    """A Qwen3.5 producer worker whose runner reports a block-major pool."""
    worker = _make_raiden_worker(tp_rank=0, tp_size=1, is_producer=True, pcp_size=8)
    named, groups, raw_tensors = _synthetic_qwen35_unified_pool_materialization(
        tp_size=1, pcp_size=8
    )
    runner = SimpleNamespace(
        kv_caches=list(named.values()),
        kv_cache_raw_tensors=raw_tensors,
        kv_cache_config=SimpleNamespace(kv_cache_groups=groups),
        bm_pool_layout=_BM_LAYOUT,
    )
    worker.named_kv_caches = named
    return worker, runner


def test_block_major_layout_reaches_the_qwen35_manifest(monkeypatch):
    from vllm_torchtpu.distributed.kv_transfer.raiden import pool_manifest as rpm

    monkeypatch.setattr(
        tpu_envs, "TPU_RAIDEN_CONTROLLER_ADDRESS", "controller.test:27000"
    )
    worker, runner = _block_major_admission_worker()
    seen = {}

    def fake_build(**kwargs):
        seen.update(kwargs)
        raise _ManifestBuilt

    monkeypatch.setattr(rpm, "build_qwen35_pool_manifest", fake_build)
    with pytest.raises(_ManifestBuilt):
        worker._admit_raiden_hybrid_kv_cache(runner)

    assert seen["block_major"] is _BM_LAYOUT
    assert seen["named_kv_caches"] is worker.named_kv_caches
    assert seen["raw_tensors"] == tuple(runner.kv_cache_raw_tensors)


def test_hybrid_admission_numbers_mamba_groups_under_the_wrapper(monkeypatch):
    monkeypatch.setattr(
        tpu_envs, "TPU_RAIDEN_CONTROLLER_ADDRESS", "controller.test:27000"
    )
    worker, runner = _block_major_admission_worker()
    bare = runner.kv_cache_config.kv_cache_groups
    runner.kv_cache_config = SimpleNamespace(
        kv_cache_groups=tuple(
            uniform_type_group(group.layer_names, group.kv_cache_spec) for group in bare
        )
    )
    seen = {}

    def fake_build(**kwargs):
        seen.update(kwargs)
        raise _ManifestBuilt

    monkeypatch.setattr(rpm, "build_qwen35_pool_manifest", fake_build)
    with pytest.raises(_ManifestBuilt):
        worker._admit_raiden_hybrid_kv_cache(runner)

    assert seen["mamba_group_ordinal_by_layer"] == {
        name: ordinal
        for ordinal, group in enumerate(bare[1:])
        for name in group.layer_names
    }


def test_kimi_manifest_rejects_the_block_major_pool(monkeypatch):
    monkeypatch.setattr(
        tpu_envs, "TPU_RAIDEN_CONTROLLER_ADDRESS", "controller.test:27000"
    )
    worker, runner = _block_major_admission_worker()
    worker._stage3_kimi = True
    worker._raiden_hybrid_admission_topology = lambda: "tp1_prefill"
    with pytest.raises(NotImplementedError, match="Kimi K3"):
        worker._admit_raiden_hybrid_kv_cache(runner)


def test_seq_on_lane_manifest_rejects_the_block_major_pool(monkeypatch):
    monkeypatch.setattr(
        tpu_envs, "TPU_RAIDEN_CONTROLLER_ADDRESS", "controller.test:27000"
    )
    worker, runner = _block_major_admission_worker()
    with (
        patch(f"{_MOD}._raiden_seq_on_lane_layout", return_value=True),
        pytest.raises(NotImplementedError, match="seq-on-lane"),
    ):
        worker._admit_raiden_hybrid_kv_cache(runner)


def test_stage3_layout_measures_the_block_major_pool():
    worker, runner = _block_major_admission_worker()
    worker.runner = runner
    manifest = object()
    payload = {"kv_layout": "block-major"}
    with (
        patch(
            f"{_FINGERPRINT}.measured_fa_layout_fingerprint",
            return_value=("fingerprint", payload),
        ) as measure,
        patch(f"{_FINGERPRINT}.fa_page_tokens", return_value=256),
    ):
        result = worker._measure_stage3_layout(manifest)

    measure.assert_called_once_with(manifest, block_major=True, rope_in_graph=False)
    assert result == ("fingerprint", payload, 256)


@pytest.mark.parametrize("in_graph", [True, False])
@pytest.mark.parametrize("family", ["fa", "dsv4", "glm", "kimi", "sol"])
def test_stage3_layout_forwards_rope_in_graph(family, in_graph):
    worker, runner = _block_major_admission_worker()
    worker.runner = runner
    worker.vllm_config.additional_config = {"tpu_rope_in_graph": in_graph}
    manifest = object()
    sol_mod = "vllm_torchtpu.distributed.kv_transfer.raiden.seq_on_lane"
    payload = {"rope_in_graph": in_graph}

    if family == "dsv4":
        with (
            patch(f"{_MOD}._use_raiden_dsv4_admission", return_value=True),
            patch(
                f"{_FINGERPRINT}.measured_dsv4_layout_fingerprint",
                return_value=("fp", payload),
            ) as measure,
        ):
            result = worker._measure_stage3_layout(manifest)
        measure.assert_called_once_with(manifest, rope_in_graph=in_graph)
        expected_tokens = int(worker.vllm_config.cache_config.block_size)
    elif family == "kimi":
        worker._stage3_kimi = True
        worker.vllm_config.model_config.hf_text_config.linear_attn_config = {
            "num_heads": 8
        }
        with (
            patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_TRANSFER_PARALLELISM", 4),
            patch(
                f"{_FINGERPRINT}.measured_kimi_k3_layout_fingerprint",
                return_value=("fp", payload),
            ) as measure,
        ):
            result = worker._measure_stage3_layout(manifest)
        expected_tokens = int(worker.vllm_config.cache_config.block_size)
        measure.assert_called_once_with(
            manifest,
            page_tokens=expected_tokens,
            state_fragment_heads=2,
            state_fragments=4,
            rope_in_graph=in_graph,
        )
    elif family == "glm":
        with (
            patch(f"{_MOD}._use_raiden_glm_admission", return_value=True),
            patch(f"{_MOD}._use_per_layer_pool_tags", return_value=False),
            patch(
                f"{_FINGERPRINT}.measured_glm_layout_fingerprint",
                return_value=("fp", payload),
            ) as measure,
        ):
            result = worker._measure_stage3_layout(manifest)
        expected_tokens = int(worker.vllm_config.cache_config.block_size)
        measure.assert_called_once_with(
            manifest,
            page_tokens=expected_tokens,
            rope_in_graph=in_graph,
            hash_indexer=True,
        )
    elif family == "sol":
        with (
            patch(f"{_MOD}._raiden_seq_on_lane_layout", return_value=True),
            patch(
                f"{sol_mod}.measured_sol_layout_fingerprint",
                return_value=("fp", payload),
            ) as measure,
            patch(f"{sol_mod}.sol_fa_page_tokens", return_value=128),
        ):
            result = worker._measure_stage3_layout(manifest)
        measure.assert_called_once_with(manifest, rope_in_graph=in_graph)
        expected_tokens = 128
    else:
        with (
            patch(
                f"{_FINGERPRINT}.measured_fa_layout_fingerprint",
                return_value=("fp", payload),
            ) as measure,
            patch(f"{_FINGERPRINT}.fa_page_tokens", return_value=256),
        ):
            result = worker._measure_stage3_layout(manifest)
        measure.assert_called_once_with(
            manifest, block_major=True, rope_in_graph=in_graph
        )
        expected_tokens = 256

    assert result == ("fp", payload, expected_tokens)


class TestGlmPipelineParallelProducer:
    """GLM-5.2 pipeline prefill (PP x TP1) as a Stage-3 source: each stage
    registers every page of its own layers under per-layer pool tags."""

    @staticmethod
    def _stage_manifest(layers, per_layer_tags=True):
        from vllm_torchtpu.distributed.kv_transfer.raiden import pool_manifest as rpm

        from .raiden_test_utils import glm_named_kv_caches

        full = glm_named_kv_caches()
        named = {
            name: cache
            for name, cache in full.items()
            if rpm.layer_index_from_name(name) in layers
        }
        return rpm.build_glm_mla_pool_manifest(
            named_kv_caches=named,
            raw_tensors=(),
            block_size_tokens=1024,
            per_layer_tags=per_layer_tags,
        )

    @staticmethod
    def _glm_env(per_layer_tags=True):
        return (
            patch(f"{_MOD}.tpu_envs.TPU_USE_RAIDEN_KV_CACHE_MANAGER", True),
            patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_GLM_ADMISSION", True),
            patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_TRANSFER_PARALLELISM", 8),
            patch(
                f"{_MOD}.tpu_envs.TPU_RAIDEN_POOL_TAGS_PER_LAYER",
                per_layer_tags,
                create=True,
            ),
        )

    def test_stage_without_indexer_measures_its_own_tags(self):
        with self._glm_env()[3]:
            geometry = TPURaidenConnectorWorker._measure_glm_tag_geometry(
                self._stage_manifest({1})
            )
            assert list(geometry) == ["mla.nope.l1", "mla.rope.l1"]
            geometry = TPURaidenConnectorWorker._measure_glm_tag_geometry(
                self._stage_manifest({0, 1})
            )
            assert list(geometry) == [
                "mla.nope.l0",
                "mla.nope.l1",
                "mla.rope.l0",
                "mla.rope.l1",
                "dsa.idx.l0",
            ]
        with (
            self._glm_env(per_layer_tags=False)[3],
            pytest.raises(RuntimeError, match="missing tag 'dsa.idx'"),
        ):
            TPURaidenConnectorWorker._measure_glm_tag_geometry(
                self._stage_manifest({1}, per_layer_tags=False)
            )

    def test_pipeline_checks_and_completion_count(self):
        cfg = _make_vllm_config(is_producer=True, pp_size=8, tp_size=1)
        worker = _make_raiden_worker(tp_rank=0, tp_size=1, pp_size=8)
        env = self._glm_env()
        with env[0], env[1], env[2], env[3]:
            scheduler = TPURaidenConnectorScheduler(cfg)
            assert scheduler.get_finished_count() == 8
            worker._validate_stage3_transfer_parallelism(8)
            with pytest.raises(ValueError, match="PP stage count"):
                worker._validate_stage3_transfer_parallelism(1)

    def test_stage_registers_every_page_of_its_layers(self):
        worker = _make_raiden_worker(tp_rank=0, tp_size=1, pp_size=8, block_size=1024)
        env = self._glm_env()
        with env[3]:
            worker._stage3_row_geometry = worker._measure_glm_tag_geometry(
                self._stage_manifest({1})
            )
        worker._raiden_transfer_engine = _FakeRaidenEngine()
        worker._raiden_controller_facade = facade = _FakeRaidenControllerFacade()
        worker._raiden_controller_address = "prefill.test:27000"
        worker._raiden_work_unit = SimpleNamespace(rank=5)
        metadata = TPUConnectorMetadata()
        metadata.reqs_to_send["req"] = SendMeta(
            uuid=7,
            local_block_ids=[10, 11, 12],
            num_tokens=2500,
            expiration_time=1e20,
        )
        group = SimpleNamespace(rank_in_group=5)
        with (
            env[0],
            env[1],
            env[2],
            env[3],
            patch("vllm.distributed.parallel_state.get_pp_group", return_value=group),
        ):
            worker.process_send_load(metadata)

        (call,) = facade.register_request_blocks_calls
        spans = call["pool_spans"]
        assert [reg.tag for reg in spans] == ["mla.nope.l1", "mla.rope.l1"]
        assert all(len(reg.spans) == 3 for reg in spans)
        assert call["block_ids"] == [10, 11, 12]
        reg = worker._stage3_registered_sends["req"]
        assert not reg.finish_pending
        assert reg.expiration_time == 1e20


# ---------------------------------------------------------------------------
# Pipeline producer: Stage-3 registration in the prompt-completing step
# ---------------------------------------------------------------------------

_STAGE3_CONTROLLER = "prefill-controller.test:27000"


@contextlib.contextmanager
def _stage3_producer_env(*uuids: int):
    """Raiden Stage-3 transport with transfer parallelism 8, minting the
    given uuids in order (a further get_uuid call raises StopIteration)."""
    with (
        patch(
            f"{_MOD}.tpu_envs.TPU_RAIDEN_CONTROLLER_ADDRESS",
            _STAGE3_CONTROLLER,
            create=True,
        ),
        patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_TRANSFER_PARALLELISM", 8, create=True),
        patch(f"{_MOD}.get_uuid", side_effect=list(uuids)),
        patch(f"{_MOD}.dist_utils.get_p2p_wait_pull_timeout", return_value=30.0),
    ):
        yield


@contextlib.contextmanager
def _stage3_worker_env():
    with (
        patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_TRANSFER_PARALLELISM", 8, create=True),
    ):
        yield


def _stage3_request(
    req_id: str, prompt_tokens: int, *, max_tokens: int = 1, resumable: bool = False
) -> MagicMock:
    """A producer request whose whole prompt is computed at finish."""
    req = MagicMock()
    req.request_id = req_id
    req.num_prompt_tokens = prompt_tokens
    req.prompt_token_ids = [0] * prompt_tokens
    req.num_computed_tokens = prompt_tokens
    req.max_tokens = max_tokens
    req.resumable = resumable
    req.kv_transfer_params = None
    req.status = RequestStatus.FINISHED_LENGTH_CAPPED
    return req


def _scheduler_output(
    *, new_reqs=(), cached_reqs=(), num_scheduled_tokens=None, preempted_req_ids=()
):
    """SchedulerOutput stand-in.

    new_reqs: (req_id, per-group block ids, num_computed_tokens) triples.
    cached_reqs: (req_id, per-group new block ids or None,
    num_computed_tokens) triples.
    """
    return SimpleNamespace(
        scheduled_new_reqs=[
            SimpleNamespace(
                req_id=req_id, block_ids=block_ids, num_computed_tokens=computed
            )
            for req_id, block_ids, computed in new_reqs
        ],
        scheduled_cached_reqs=SimpleNamespace(
            req_ids=[entry[0] for entry in cached_reqs],
            new_block_ids=[entry[1] for entry in cached_reqs],
            num_computed_tokens=[entry[2] for entry in cached_reqs],
        ),
        num_scheduled_tokens=dict(num_scheduled_tokens or {}),
        preempted_req_ids=set(preempted_req_ids),
    )


def _stage3_send(
    uuid: int,
    *,
    block_ids=(100, 101),
    num_tokens: int = 8_191,
    expiration_time: float = 1e20,
) -> MagicMock:
    return MagicMock(
        uuid=uuid,
        local_block_ids=list(block_ids),
        num_tokens=num_tokens,
        expiration_time=expiration_time,
    )


class TestPipelineParallelRegisterAhead:
    """A PP8 producer publishes a request's Stage-3 send in the step whose
    chunk completes the prompt; the finish adopts or releases that uuid."""

    # Two 16-token scheduler blocks; the transfer excludes the last token.
    PROMPT = 32

    def _register_ahead(self, producer, req, block_ids=(100, 101)):
        """Schedules the whole prompt in one step and returns its metadata."""
        producer.update_state_after_alloc(req, MagicMock(), 0)
        return producer.build_connector_meta(
            _scheduler_output(
                new_reqs=[(req.request_id, (list(block_ids),), 0)],
                num_scheduled_tokens={req.request_id: self.PROMPT},
            )
        )

    def test_stage3_pp_registers_in_prompt_completing_step(self):
        producer = _make_raiden_scheduler(is_producer=True, pp_size=8)
        req = _stage3_request("early", self.PROMPT)
        with _stage3_producer_env(777):
            meta = self._register_ahead(producer, req)
            delay, params = producer.request_finished(req, [100, 101])
            after_finish = producer.build_connector_meta(_scheduler_output())

        send = meta.reqs_to_send["early"]
        assert send.uuid == 777
        assert send.num_tokens == self.PROMPT - 1
        assert send.local_block_ids == [100, 101]
        assert meta.reqs_to_release == {}
        assert delay
        assert params["uuid"] == 777
        assert params["num_tokens"] == self.PROMPT - 1
        # The finish adopted the published uuid: no second SendMeta.
        assert after_finish.reqs_to_send == {}
        assert after_finish.reqs_to_release == {}
        assert producer._stage3_early_sends == {}
        assert producer._stage3_early_requests == {}
        assert producer._stage3_block_tables == {}

    def test_stage3_pp_chunked_prompt_registers_only_when_complete(self):
        producer = _make_raiden_scheduler(is_producer=True, pp_size=8)
        req = _stage3_request("chunked", self.PROMPT)
        with _stage3_producer_env(777):
            producer.update_state_after_alloc(req, MagicMock(), 0)
            first = producer.build_connector_meta(
                _scheduler_output(
                    new_reqs=[("chunked", ([100],), 0)],
                    num_scheduled_tokens={"chunked": 16},
                )
            )
            second = producer.build_connector_meta(
                _scheduler_output(
                    cached_reqs=[("chunked", ([101],), 16)],
                    num_scheduled_tokens={"chunked": 16},
                )
            )
            delay, params = producer.request_finished(req, [100, 101])

        assert first.reqs_to_send == {}
        send = second.reqs_to_send["chunked"]
        assert send.uuid == 777
        assert send.local_block_ids == [100, 101]
        assert send.num_tokens == self.PROMPT - 1
        assert delay
        assert params["uuid"] == 777

    def test_stage3_pp_abort_releases_ahead_registration(self):
        producer = _make_raiden_scheduler(is_producer=True, pp_size=8)
        req = _stage3_request("aborted", self.PROMPT)
        with _stage3_producer_env(777):
            self._register_ahead(producer, req)
            req.status = RequestStatus.FINISHED_ABORTED
            delay, params = producer.request_finished(req, [100, 101])
            meta = producer.build_connector_meta(_scheduler_output())

        assert (delay, params) == (False, None)
        assert meta.reqs_to_release == {"aborted": 777}
        assert meta.reqs_to_send == {}
        assert producer._stage3_finished_sends == {}
        assert producer._stage3_early_sends == {}
        assert producer._stage3_early_requests == {}
        assert producer._stage3_block_tables == {}

    def test_stage3_pp_preemption_releases_and_reregisters_fresh_uuid(self):
        producer = _make_raiden_scheduler(is_producer=True, pp_size=8)
        req = _stage3_request("preempted", self.PROMPT)
        with _stage3_producer_env(777, 778):
            self._register_ahead(producer, req)
            preempted = producer.build_connector_meta(
                _scheduler_output(preempted_req_ids={"preempted"})
            )
            assert producer._stage3_finished_sends == {}
            resumed = producer.build_connector_meta(
                # vLLM >= 0.34 re-sends a resumed request as a new one.
                _scheduler_output(
                    new_reqs=[("preempted", ([200, 201],), 0)],
                    num_scheduled_tokens={"preempted": self.PROMPT},
                )
            )
            delay, params = producer.request_finished(req, [200, 201])
            after_finish = producer.build_connector_meta(_scheduler_output())

        assert preempted.reqs_to_release == {"preempted": 777}
        assert preempted.reqs_to_send == {}
        send = resumed.reqs_to_send["preempted"]
        assert send.uuid == 778
        assert send.local_block_ids == [200, 201]
        assert resumed.reqs_to_release == {}
        assert delay
        assert params["uuid"] == 778
        assert after_finish.reqs_to_send == {}
        assert after_finish.reqs_to_release == {}

    def test_stage3_pp_shorter_finish_mints_fresh_transfer(self):
        producer = _make_raiden_scheduler(is_producer=True, pp_size=8)
        req = _stage3_request("shorter", self.PROMPT)
        with _stage3_producer_env(777, 778):
            self._register_ahead(producer, req)
            # One block's worth of tokens fewer than the published send.
            req.num_computed_tokens = 16
            delay, params = producer.request_finished(req, [100, 101])
            meta = producer.build_connector_meta(_scheduler_output())

        assert delay
        assert params["uuid"] == 778
        assert params["num_tokens"] == 16
        assert meta.reqs_to_release == {"shorter": 777}
        send = meta.reqs_to_send["shorter"]
        assert send.uuid == 778
        assert send.local_block_ids == [100]
        assert send.num_tokens == 16
        assert [record[0] for record in producer._stage3_finished_sends.values()] == [
            778
        ]

    def test_stage3_pp_conflicting_duplicate_finish_keeps_first_registration(self):
        producer = _make_raiden_scheduler(is_producer=True, pp_size=8)
        req = _stage3_request("duplicate", self.PROMPT)
        with _stage3_producer_env(777):
            delay, params = producer.request_finished(req, [100, 101])
            assert delay and params["uuid"] == 777
            req.num_computed_tokens = 17
            # Not published ahead: the conflict mints no fresh transfer.
            assert producer.request_finished(req, [100, 101]) == (True, params)
            meta = producer.build_connector_meta(_scheduler_output())

        assert list(meta.reqs_to_send) == ["duplicate"]
        assert meta.reqs_to_send["duplicate"].num_tokens == self.PROMPT - 1
        assert meta.reqs_to_release == {}

    @pytest.mark.parametrize(("max_tokens", "resumable"), ((4, False), (1, True)))
    def test_stage3_pp_skips_requests_that_may_outlive_the_prompt(
        self, max_tokens, resumable
    ):
        producer = _make_raiden_scheduler(is_producer=True, pp_size=8)
        req = _stage3_request(
            "later", self.PROMPT, max_tokens=max_tokens, resumable=resumable
        )
        with _stage3_producer_env(777):
            meta = self._register_ahead(producer, req)
            delay, params = producer.request_finished(req, [100, 101])
            finish_meta = producer.build_connector_meta(_scheduler_output())

        assert meta.reqs_to_send == {}
        assert producer._stage3_early_sends == {}
        # The finish registers as before.
        assert delay
        assert params["uuid"] == 777
        assert finish_meta.reqs_to_send["later"].uuid == 777
        assert finish_meta.reqs_to_release == {}

    def test_stage3_pp_released_early_records_do_not_exhaust_dedup(self):
        producer = _make_raiden_scheduler(is_producer=True, pp_size=8)
        with (
            _stage3_producer_env(1, 2, 3, 4),
            patch(f"{_MOD}._STAGE3_FINISH_DEDUP_LIMIT", 2),
        ):
            for index in range(2):
                req = _stage3_request(f"aborted-{index}", self.PROMPT)
                meta = self._register_ahead(producer, req)
                assert meta.reqs_to_send[req.request_id].uuid == index + 1
                req.status = RequestStatus.FINISHED_ABORTED
                assert producer.request_finished(req, [100, 101]) == (False, None)
                released = producer.build_connector_meta(_scheduler_output())
                assert released.reqs_to_release == {req.request_id: index + 1}
            assert producer._stage3_finished_sends == {}
            for index in range(2, 4):
                req = _stage3_request(f"live-{index}", self.PROMPT)
                meta = self._register_ahead(producer, req)
                assert meta.reqs_to_send[req.request_id].uuid == index + 1
        assert list(producer._stage3_finished_sends) == ["live-2", "live-3"]

    def test_stage3_pcp_build_meta_ignores_scheduler_output_when_disabled(self):
        producer = _make_raiden_scheduler(is_producer=True, block_size=4096, pcp_size=8)
        req = _stage3_request("pcp", 65_024)
        with (
            _stage3_producer_env(777),
            patch(
                f"{_MOD}.dist_utils.get_stage3_register_ahead_enabled",
                return_value=False,
            ),
        ):
            producer.update_state_after_alloc(req, MagicMock(), 0)
            meta = producer.build_connector_meta(
                _scheduler_output(
                    new_reqs=[("pcp", ([100, 101],), 0)],
                    num_scheduled_tokens={"pcp": 65_024},
                )
            )
            delay, params = producer.request_finished(req, [100, 101])
            finish_meta = producer.build_connector_meta(_scheduler_output())

        assert meta.reqs_to_send == {}
        assert meta.reqs_to_release == {}
        assert producer._stage3_early_requests == {}
        assert producer._stage3_early_sends == {}
        assert delay
        assert params["uuid"] == 777
        assert finish_meta.reqs_to_send["pcp"].uuid == 777
        assert finish_meta.reqs_to_release == {}


class TestPipelineParallelRegisterAheadWorker:
    """A pipeline stage registers ahead of the finish, retires released
    uuids, and arms the TTL and status probe from finished_req_ids."""

    @staticmethod
    def _stage_worker():
        worker = _make_raiden_worker(
            tp_rank=0,
            tp_size=1,
            is_producer=True,
            dp_size=1,
            pcp_size=1,
            block_size=4096,
            pp_size=8,
        )
        engine = _FakeRaidenEngine()
        engine.poll_results = []
        facade = _FakeRaidenControllerFacade()
        worker._raiden_transfer_engine = engine
        worker._raiden_controller_facade = facade
        worker._raiden_controller_address = _STAGE3_CONTROLLER
        worker._raiden_work_unit = SimpleNamespace(
            job_name="prefill",
            job_replica_id="producer-engine-rank3",
            data_name="kv.fa",
            data_replica_idx=0,
        )
        worker._local_raiden_transfer_rank = MagicMock(return_value=3)
        from vllm_torchtpu.distributed.kv_transfer.raiden.pool_manifest import (
            PoolEntry,
            PoolManifest,
            RegionSpec,
        )

        # One FA pool whose live bytes span the 4096-token page (two bytes
        # per token), so an 8,191-token send lowers onto two blocks; the
        # stage holds no state pools.
        worker._raiden_manifest = PoolManifest(
            binding="private_typed",
            storages=[object()],
            pools=[
                PoolEntry(
                    tag="fa",
                    layer_name="model.layers.3.x",
                    storage_index=0,
                    base_offset_bytes=0,
                    block_stride_bytes=8192,
                    num_blocks=4,
                    regions=(RegionSpec("live", 0, 8192, 8192, 1),),
                    dtype_tag="uint8",
                ),
            ],
        )
        worker._stage3_state_group_count = 0
        return worker, facade

    def test_v3_stage3_release_meta_drops_registration_silently(self):
        worker, facade = self._stage_worker()
        register = TPUConnectorMetadata()
        register.reqs_to_send["early"] = _stage3_send(1234)
        release = TPUConnectorMetadata(reqs_to_release={"early": 1234})
        register_again = TPUConnectorMetadata()
        register_again.reqs_to_send["early"] = _stage3_send(1235)
        with _stage3_worker_env():
            worker.process_send_load(register)
            assert worker._stage3_registered_sends["early"].finish_pending
            worker.process_send_load(release)
            assert worker._stage3_registered_sends == {}
            assert worker.get_finished() == (set(), set())
            worker.process_send_load(register_again)

        assert facade.release_request_blocks_calls == [
            {"req_id": "early", "uuid": 1234}
        ]
        assert [call["uuid"] for call in facade.register_request_blocks_calls] == [
            1234,
            1235,
        ]
        assert worker._stage3_registered_sends["early"].uuid == 1235
        assert facade.cancel_request_blocks_calls == []
        assert facade.complete_request_blocks_calls == []
        assert worker._stage3_terminal_sends == {}
        assert worker._done_sending == set()

    def test_v3_stage3_release_with_mismatched_uuid_is_noop(self):
        worker, facade = self._stage_worker()
        register = TPUConnectorMetadata()
        register.reqs_to_send["early"] = _stage3_send(1234)
        stale_release = TPUConnectorMetadata(reqs_to_release={"early": 999})
        # One metadata carrying the release of the published uuid and the
        # fresh registration of its replacement.
        replace_meta = TPUConnectorMetadata(reqs_to_release={"early": 1234})
        replace_meta.reqs_to_send["early"] = _stage3_send(
            1235, block_ids=[100], num_tokens=4_095
        )
        with _stage3_worker_env():
            worker.process_send_load(register)
            worker.process_send_load(stale_release)
            assert facade.release_request_blocks_calls == []
            assert worker._stage3_registered_sends["early"].uuid == 1234
            worker.process_send_load(replace_meta)

        # The release ran before the registration: it matched uuid 1234 and
        # the fresh registration survived it.
        assert facade.release_request_blocks_calls == [
            {"req_id": "early", "uuid": 1234}
        ]
        registration = worker._stage3_registered_sends["early"]
        assert registration.uuid == 1235
        assert registration.local_block_ids == (100,)
        assert registration.finish_pending
        assert [call["uuid"] for call in facade.register_request_blocks_calls] == [
            1234,
            1235,
        ]

    def test_v3_stage3_pipeline_registration_is_armed_by_finished_req_ids(self):
        worker, facade = self._stage_worker()
        meta = TPUConnectorMetadata()
        meta.reqs_to_send["early"] = _stage3_send(
            1234, expiration_time=time.time() - 1.0
        )
        # Consumer cancelled while this stage is still finish_pending.
        facade.request_block_statuses[("early", 1234)] = (
            _STAGE3_REGISTRY_STATUS_CANCELLED
        )
        with (
            _stage3_worker_env(),
            patch(f"{_MOD}.dist_utils.get_stage3_status_probe_s", return_value=1e-9),
            patch(f"{_MOD}.dist_utils.get_p2p_wait_pull_timeout", return_value=30.0),
        ):
            worker.process_send_load(meta)
            pending = worker._stage3_registered_sends["early"]
            assert pending.finish_pending
            assert not pending.registered_ahead
            assert pending.expiration_time == float("inf")
            # Pending: the CANCELLED row is not probed and nothing expires.
            assert worker.get_finished() == (set(), set())
            assert worker.get_finished() == (set(), set())
            assert facade.cancel_request_blocks_calls == []
            assert facade.get_request_block_status_calls == []
            # The scheduler's finish arms the registration.
            assert worker.get_finished({"early"}) == (set(), set())
            registration = worker._stage3_registered_sends["early"]
            assert not registration.finish_pending
            assert registration.expiration_time > time.time()
            # Armed, the probe runs as for a finish-time registration.
            assert worker.get_finished() == ({"early"}, set())

        assert facade.get_request_block_status_calls == [[("early", 1234)]]
        assert facade.cancel_request_blocks_calls == []
        assert worker._stage3_registered_sends == {}
        assert "early" in worker._stage3_terminal_sends

    def test_v3_stage3_pipeline_armed_registration_expires_by_ttl(self):
        worker, facade = self._stage_worker()
        meta = TPUConnectorMetadata()
        meta.reqs_to_send["early"] = _stage3_send(
            1234, expiration_time=time.time() - 1.0
        )
        with (
            _stage3_worker_env(),
            patch(f"{_MOD}.dist_utils.get_stage3_status_probe_s", return_value=0.0),
            patch(f"{_MOD}.dist_utils.get_p2p_wait_pull_timeout", return_value=0.0),
        ):
            worker.process_send_load(meta)
            assert worker.get_finished() == (set(), set())
            assert facade.cancel_request_blocks_calls == []
            # Armed with a zero TTL, the same sweep cancels it unclaimed.
            assert worker.get_finished({"early"}) == ({"early"}, set())

        assert facade.cancel_request_blocks_calls == [{"req_id": "early", "uuid": 1234}]
        assert worker._stage3_registered_sends == {}
        assert "early" in worker._stage3_terminal_sends


class TestContextParallelRegisterAhead:
    """A PCP8 producer (TPU_RAIDEN_STAGE3_REGISTER_AHEAD, default on)
    publishes a request's Stage-3 send in the step whose chunk completes
    the prompt; the finish adopts or releases that uuid exactly as a
    pipeline producer's does."""

    # Two 32_768-token PCP scheduler blocks (4096-token pages x 8 ranks);
    # the transfer excludes the last token.
    PROMPT = 65_024

    @staticmethod
    def _producer(**kwargs):
        return _make_raiden_scheduler(
            is_producer=True, block_size=4096, pcp_size=8, **kwargs
        )

    def _register_ahead(self, producer, req, block_ids=(100, 101), num_tokens=None):
        producer.update_state_after_alloc(req, MagicMock(), 0)
        return producer.build_connector_meta(
            _scheduler_output(
                new_reqs=[(req.request_id, (list(block_ids),), 0)],
                num_scheduled_tokens={
                    req.request_id: num_tokens or int(req.num_prompt_tokens)
                },
            )
        )

    def test_stage3_pcp_registers_in_prompt_completing_step(self):
        producer = self._producer()
        req = _stage3_request("pcp", self.PROMPT)
        with _stage3_producer_env(777):
            meta = self._register_ahead(producer, req)
            delay, params = producer.request_finished(req, [100, 101])
            after_finish = producer.build_connector_meta(_scheduler_output())

        send = meta.reqs_to_send["pcp"]
        assert send.uuid == 777
        assert send.registered_ahead is True
        assert send.num_tokens == self.PROMPT - 1
        assert send.local_block_ids == [100, 101]
        assert meta.reqs_to_release == {}
        assert delay
        assert params["uuid"] == 777
        assert params["num_tokens"] == self.PROMPT - 1
        # The finish adopted the published uuid: no second SendMeta.
        assert after_finish.reqs_to_send == {}
        assert after_finish.reqs_to_release == {}
        assert producer._stage3_early_sends == {}
        assert producer._stage3_early_requests == {}
        assert producer._stage3_block_tables == {}

    def test_stage3_send_carries_the_dropped_prompt_token(self):
        producer = self._producer()
        req = _stage3_request("seed", self.PROMPT)
        req.kv_transfer_params = {"_p_side_next_prompt_token_id": 4242}
        with _stage3_producer_env(777):
            meta = self._register_ahead(producer, req)
        assert meta.reqs_to_send["seed"].next_prompt_token_id == 4242

    def test_stage3_finish_time_send_is_not_marked_ahead(self):
        producer = self._producer()
        req = _stage3_request("late", self.PROMPT)
        with _stage3_producer_env(777):
            delay, params = producer.request_finished(req, [100, 101])
            meta = producer.build_connector_meta(_scheduler_output())

        assert delay and params["uuid"] == 777
        assert meta.reqs_to_send["late"].registered_ahead is False

    def test_stage3_pcp_chunked_prompt_registers_only_when_complete(self):
        producer = self._producer()
        req = _stage3_request("chunked", self.PROMPT)
        with _stage3_producer_env(777):
            producer.update_state_after_alloc(req, MagicMock(), 0)
            first = producer.build_connector_meta(
                _scheduler_output(
                    new_reqs=[("chunked", ([100],), 0)],
                    num_scheduled_tokens={"chunked": 32_768},
                )
            )
            second = producer.build_connector_meta(
                _scheduler_output(
                    cached_reqs=[("chunked", ([101],), 32_768)],
                    num_scheduled_tokens={"chunked": self.PROMPT - 32_768},
                )
            )
            delay, params = producer.request_finished(req, [100, 101])

        assert first.reqs_to_send == {}
        send = second.reqs_to_send["chunked"]
        assert send.uuid == 777
        assert send.registered_ahead is True
        assert send.local_block_ids == [100, 101]
        assert send.num_tokens == self.PROMPT - 1
        assert delay
        assert params["uuid"] == 777

    def test_stage3_pcp_short_prefix_is_bypassed_ahead_and_at_finish(self):
        # FA-only PCP sends fewer than pcp_size * interleave tokens are not
        # transferred: nothing is published ahead and nothing at the finish.
        producer = self._producer()
        req = _stage3_request("short", 4)
        with _stage3_producer_env(777):
            meta = self._register_ahead(producer, req, block_ids=(100,), num_tokens=4)
            delay, params = producer.request_finished(req, [100])
            finish_meta = producer.build_connector_meta(_scheduler_output())

        assert meta.reqs_to_send == {}
        assert producer._stage3_early_sends == {}
        assert (delay, params) == (False, {})
        assert finish_meta.reqs_to_send == {}
        assert finish_meta.reqs_to_release == {}

    def test_stage3_pcp_abort_releases_ahead_registration(self):
        producer = self._producer()
        req = _stage3_request("aborted", self.PROMPT)
        with _stage3_producer_env(777):
            self._register_ahead(producer, req)
            req.status = RequestStatus.FINISHED_ABORTED
            delay, params = producer.request_finished(req, [100, 101])
            meta = producer.build_connector_meta(_scheduler_output())

        assert (delay, params) == (False, None)
        assert meta.reqs_to_release == {"aborted": 777}
        assert meta.reqs_to_send == {}
        assert producer._stage3_finished_sends == {}
        assert producer._stage3_early_sends == {}

    def test_stage3_pcp_shorter_finish_mints_fresh_transfer(self):
        producer = self._producer()
        req = _stage3_request("shorter", self.PROMPT)
        with _stage3_producer_env(777, 778):
            self._register_ahead(producer, req)
            # One PCP scheduler block fewer than the published send.
            req.num_computed_tokens = 32_768
            delay, params = producer.request_finished(req, [100, 101])
            meta = producer.build_connector_meta(_scheduler_output())

        assert delay
        assert params["uuid"] == 778
        assert params["num_tokens"] == 32_768
        assert meta.reqs_to_release == {"shorter": 777}
        send = meta.reqs_to_send["shorter"]
        assert send.uuid == 778
        assert send.local_block_ids == [100]
        assert send.registered_ahead is False

    def test_stage3_dp_producer_registers_ahead(self):
        producer = _make_raiden_scheduler(is_producer=True, block_size=16)
        req = _stage3_request("dp", 32)
        with (
            _stage3_producer_env(777),
            patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_TRANSFER_PARALLELISM", 1, create=True),
        ):
            meta = self._register_ahead(producer, req, num_tokens=32)
            delay, params = producer.request_finished(req, [100, 101])

        send = meta.reqs_to_send["dp"]
        assert send.uuid == 777
        assert send.registered_ahead is True
        assert send.num_tokens == 31
        assert delay and params["uuid"] == 777

    @pytest.mark.parametrize(
        ("pcp_size", "tp_size", "pp_size"), ((8, 1, 1), (4, 2, 1), (1, 1, 1))
    )
    def test_stage3_register_ahead_gate(self, pcp_size, tp_size, pp_size):
        producer = _make_raiden_scheduler(
            is_producer=True, pcp_size=pcp_size, tp_size=tp_size, pp_size=pp_size
        )
        consumer = _make_raiden_scheduler(is_producer=False, pcp_size=pcp_size)
        with _stage3_producer_env():
            assert producer._stage3_register_ahead_enabled()
            assert not consumer._stage3_register_ahead_enabled()
            with patch(
                f"{_MOD}.dist_utils.get_stage3_register_ahead_enabled",
                return_value=False,
            ):
                assert not producer._stage3_register_ahead_enabled()
            for gate in (
                "_use_raiden_glm_admission",
                "_use_raiden_dsv4_admission",
                "_uses_tp_stage3_source",
            ):
                with patch(f"{_MOD}.{gate}", return_value=True):
                    assert not producer._stage3_register_ahead_enabled()

    def test_stage3_pipeline_register_ahead_ignores_the_flag(self):
        producer = _make_raiden_scheduler(is_producer=True, pp_size=8)
        with (
            _stage3_producer_env(),
            patch(
                f"{_MOD}.dist_utils.get_stage3_register_ahead_enabled",
                return_value=False,
            ),
        ):
            assert producer._stage3_register_ahead_enabled()


class TestContextParallelRegisterAheadWorker:
    """A PCP rank's registration of a send published ahead of the finish
    starts finish_pending, like a pipeline stage's; a finish-time send
    keeps its TTL."""

    @staticmethod
    def _pcp_worker():
        worker = _make_raiden_worker(
            tp_rank=0,
            tp_size=1,
            is_producer=True,
            dp_size=1,
            pcp_size=8,
            interleave_size=256,
            block_size=4096,
        )
        engine = _FakeRaidenEngine()
        engine.poll_results = []
        facade = _FakeRaidenControllerFacade()
        worker._raiden_transfer_engine = engine
        worker._raiden_controller_facade = facade
        worker._raiden_controller_address = _STAGE3_CONTROLLER
        worker._raiden_work_unit = SimpleNamespace(
            job_name="prefill",
            job_replica_id="producer-engine-rank3",
            data_name="kv.fa",
            data_replica_idx=0,
        )
        worker._local_raiden_transfer_rank = MagicMock(return_value=3)
        # 1024 bytes per token: an 8,191-token stripe lowers onto one page.
        worker._stage3_fa_token_bytes = MagicMock(return_value=1024)
        return worker, facade

    @staticmethod
    def _send(uuid: int, *, registered_ahead: bool, expiration_time: float):
        return SendMeta(
            uuid=uuid,
            local_block_ids=[100, 101],
            num_tokens=65_023,
            expiration_time=expiration_time,
            registered_ahead=registered_ahead,
        )

    def test_empty_pcp_rank_waits_for_finish_before_reporting_ahead(self):
        worker, _ = self._pcp_worker()
        meta = TPUConnectorMetadata()
        meta.reqs_to_send["plain"] = SendMeta(
            uuid=1233,
            local_block_ids=[100],
            num_tokens=16,
            expiration_time=1e20,
            registered_ahead=True,
        )
        meta.reqs_to_send["early"] = SendMeta(
            uuid=1234,
            local_block_ids=[100],
            num_tokens=16,
            expiration_time=1e20,
            registered_ahead=True,
        )
        with _stage3_worker_env():
            worker.process_send_load(meta)
            assert worker.get_finished() == (set(), set())
            # Plain path (no release/replacement): the held "done" outcome is
            # reported once finished_req_ids arms the request.
            assert worker.get_finished({"plain"}) == ({"plain"}, set())
            assert worker.get_finished() == (set(), set())
            # Replacement path: replacing the ahead send before finish succeeds
            # without hitting a premature terminal tombstone.
            replace = TPUConnectorMetadata()
            replace.reqs_to_release["early"] = 1234
            replace.reqs_to_send["early"] = SendMeta(
                uuid=1235,
                local_block_ids=[100],
                num_tokens=16,
                expiration_time=1e20,
                registered_ahead=False,
            )
            worker.process_send_load(replace)
            assert worker.get_finished({"early"}) == ({"early"}, set())
            assert worker.get_finished() == (set(), set())
    def test_v3_stage3_pcp_ahead_registration_is_armed_by_finished_req_ids(self):
        worker, facade = self._pcp_worker()
        meta = TPUConnectorMetadata()
        meta.reqs_to_send["early"] = self._send(
            1234, registered_ahead=True, expiration_time=time.time() - 1.0
        )
        # Consumer cancelled while this rank is still finish_pending.
        facade.request_block_statuses[("early", 1234)] = (
            _STAGE3_REGISTRY_STATUS_CANCELLED
        )
        with (
            _stage3_worker_env(),
            patch(f"{_MOD}.dist_utils.get_stage3_status_probe_s", return_value=1e-9),
            patch(f"{_MOD}.dist_utils.get_p2p_wait_pull_timeout", return_value=30.0),
        ):
            worker.process_send_load(meta)
            pending = worker._stage3_registered_sends["early"]
            assert pending.finish_pending
            assert pending.expiration_time == float("inf")
            assert worker.get_finished() == (set(), set())
            assert worker.get_finished() == (set(), set())
            assert facade.cancel_request_blocks_calls == []
            assert facade.get_request_block_status_calls == []
            assert worker.get_finished({"early"}) == (set(), set())
            registration = worker._stage3_registered_sends["early"]
            assert not registration.finish_pending
            assert registration.expiration_time > time.time()
            assert worker.get_finished() == ({"early"}, set())

        assert [call["uuid"] for call in facade.register_request_blocks_calls] == [1234]
        assert facade.get_request_block_status_calls == [[("early", 1234)]]
        assert facade.cancel_request_blocks_calls == []
        assert worker._stage3_registered_sends == {}
        assert "early" in worker._stage3_terminal_sends

    def test_v3_stage3_pcp_finish_time_registration_keeps_its_ttl(self):
        worker, facade = self._pcp_worker()
        meta = TPUConnectorMetadata()
        meta.reqs_to_send["late"] = self._send(
            1234, registered_ahead=False, expiration_time=time.time() - 1.0
        )
        with (
            _stage3_worker_env(),
            patch(f"{_MOD}.dist_utils.get_stage3_status_probe_s", return_value=0.0),
            patch(f"{_MOD}.dist_utils.get_p2p_wait_pull_timeout", return_value=0.0),
        ):
            worker.process_send_load(meta)
            registration = worker._stage3_registered_sends["late"]
            assert not registration.finish_pending
            assert registration.expiration_time < float("inf")
            # Already expired: the sweep cancels it unclaimed.
            assert worker.get_finished() == ({"late"}, set())

        assert facade.cancel_request_blocks_calls == [{"req_id": "late", "uuid": 1234}]
        assert worker._stage3_registered_sends == {}

    def test_v3_stage3_pcp_legacy_send_meta_is_finish_time(self):
        worker, facade = self._pcp_worker()
        meta = TPUConnectorMetadata()
        meta.reqs_to_send["mock"] = _stage3_send(
            1234, block_ids=[100, 101], num_tokens=65_023
        )
        with _stage3_worker_env():
            worker.process_send_load(meta)
        registration = worker._stage3_registered_sends["mock"]
        assert not registration.finish_pending
        assert registration.expiration_time == 1e20


class TestSpecSourceFenceRegisterAhead:
    """A send published ahead of the finish is registered before its own
    forward, so the worker-side KV fence (which would wait for the previous
    batch) is skipped for it; a finish-time send still fences."""

    def _worker(self, monkeypatch):
        monkeypatch.setattr(f"{_MOD}.tpu_envs.TPU_RAIDEN_TRANSFER_PARALLELISM", 1)
        worker = _make_raiden_worker(tp_rank=0, tp_size=1)
        worker.vllm_config.speculative_config = SimpleNamespace(method="mtp")
        caches = [torch.zeros(1) for _ in range(2)]
        worker.runner = SimpleNamespace(kv_caches=caches)
        worker._raiden_transfer_engine = _FakeRaidenEngine()
        worker._raiden_work_unit = SimpleNamespace()
        facade = _FakeRaidenControllerFacade()
        worker._raiden_controller_facade = facade
        worker._raiden_controller_address = "producer:27000"
        worker._stage3_fa_token_bytes = MagicMock(return_value=64)
        fences = []
        monkeypatch.setattr(
            f"{_MOD}.synchronize_tensors",
            lambda tensors, *, wait: fences.append((len(tensors), wait)),
        )
        return worker, facade, fences

    @staticmethod
    def _meta(**sends):
        meta = TPUConnectorMetadata()
        for index, (req_id, ahead) in enumerate(sends.items()):
            meta.reqs_to_send[req_id] = SendMeta(
                uuid=index + 1,
                local_block_ids=[7 + index],
                num_tokens=1,
                expiration_time=1e20,
                registered_ahead=ahead,
            )
        return meta

    def test_ahead_sends_skip_the_worker_fence(self, monkeypatch):
        worker, facade, fences = self._worker(monkeypatch)
        worker.process_send_load(self._meta(a=True, b=True))
        assert fences == []
        assert [c["req_id"] for c in facade.register_request_blocks_calls] == [
            "a",
            "b",
        ]

    def test_finish_time_sends_still_fence_once(self, monkeypatch):
        worker, facade, fences = self._worker(monkeypatch)
        worker.process_send_load(self._meta(a=True, b=False))
        assert fences == [(2, True)]
        worker.process_send_load(self._meta(c=False))
        assert fences == [(2, True), (2, True)]


@pytest.mark.parametrize("policy", ["fail", "recompute"])
def test_pd_native_load_failure_retains_identity_across_cleanup(policy, monkeypatch):
    monkeypatch.setattr(f"{_MOD}.dist_utils.get_raiden_inline_load", lambda: False)
    worker = _make_raiden_worker(is_producer=False, load_failure_policy=policy)
    engine = _FakeRaidenEngine()
    engine.poll_results = [([], [], ["source"])]
    worker._raiden_transfer_engine = engine
    worker._stage3_source_req_ids = {"destination": "source"}
    worker._stage3_destination_req_ids = {"source": "destination"}
    worker._stage3_submitted_loads = {"destination": 123}
    worker._stage3_controller_accepted = {"destination"}
    worker._load_block_ids = {"destination": [41]}
    results = worker.get_transfer_results(set())
    assert results.finished_sending == set()
    assert results.finished_recving == {"destination"}
    assert results.failed_recving == {"destination"}
    assert worker.get_block_ids_with_load_errors() == set()
    assert worker.get_transfer_results({"destination"}).failed_recving == set()
    assert "destination" not in worker._failed_recving


class _DmaDrainEngine(_FakeRaidenEngine):
    def __init__(self):
        super().__init__()
        self.poll_results = []
        self.cancel_calls = []
        self.settled = False

    def cancel(self, uuid):
        self.cancel_calls.append(int(uuid))
        self.calls.append(("cancel", int(uuid)))
        return self.settled


class TestStage3DmaDrainSafety:
    """Regression suite for Stage-3 Decode H2D and Prefill D2H DMA-drain gates."""

    @staticmethod
    def _seeded_decode_worker(
        *,
        dst_req_id="dst-req",
        src_req_id="src-req",
        uuid=601,
        blocks=None,
        tp_rank=0,
        tp_size=1,
    ):
        worker = _make_raiden_worker(
            tp_rank=tp_rank,
            tp_size=tp_size,
            is_producer=False,
            dp_size=4,
            pcp_size=1,
        )
        engine = _DmaDrainEngine()
        worker._raiden_transfer_engine = engine
        worker._bind_stage3_request_ids(dst_req_id, src_req_id)
        worker._stage3_submitted_loads[dst_req_id] = uuid
        worker._stage3_submitted_load_tokens[dst_req_id] = 1024
        worker._stage3_load_start_times[dst_req_id] = 10.0
        worker._load_block_ids[dst_req_id] = list([0, 2] if blocks is None else blocks)
        return worker, engine

    @staticmethod
    def _seeded_prefill_worker(
        *,
        req_id="send-req",
        uuid=701,
        expiration_time=1e20,
        send_completion=True,
    ):
        worker = _make_raiden_worker(
            tp_rank=0,
            tp_size=1,
            is_producer=True,
            dp_size=1,
            pcp_size=1,
            block_size=1024,
            send_completion=send_completion,
        )
        engine = _DmaDrainEngine()
        facade = _FakeRaidenControllerFacade()
        worker._raiden_transfer_engine = engine
        worker._raiden_controller_facade = facade
        worker._raiden_controller_address = "prefill-controller.test:27000"
        worker._raiden_work_unit = SimpleNamespace(
            job_name="prefill",
            job_replica_id="rank0",
            data_name="kv.fa",
            data_replica_idx=0,
        )
        worker._local_raiden_transfer_rank = MagicMock(return_value=0)
        worker._stage3_registered_sends[req_id] = _Stage3RegisteredSend(
            uuid=uuid,
            local_block_ids=(0,),
            num_tokens=1024,
            expiration_time=expiration_time,
            finish_pending=False,
        )
        return worker, engine, facade

    @pytest.mark.parametrize("uncertain", [False, True])
    def test_decode_late_done_recving_after_timeout_waits_for_dma(
        self, monkeypatch, uncertain
    ):
        monkeypatch.setitem(vars(tpu_envs), "TPU_KV_RESHARD_TRANSPORT", "raiden")
        worker, engine = self._seeded_decode_worker(
            dst_req_id="dst-timeout-late-done",
            src_req_id="src-timeout-late-done",
            uuid=601,
            blocks=[0, 2],
        )
        now = [100.0]
        monkeypatch.setattr(f"{_MOD}.time.perf_counter", lambda: now[0])
        monkeypatch.setattr(f"{_MOD}.dist_utils.get_p2p_wait_pull_timeout", lambda: 10)
        worker._track_stage3_receive("dst-timeout-late-done", uncertain=uncertain)
        now[0] += 10

        # Poll 1: Python wait timeout expires while H2D is still in flight.
        assert worker.get_finished() == (set(), set())
        assert engine.cancel_calls == [601]
        assert worker._stage3_draining_cancelled_loads == {"dst-timeout-late-done": 601}
        assert worker._load_block_ids["dst-timeout-late-done"] == [0, 2]
        assert worker.get_block_ids_with_load_errors() == set()

        # Poll 2: Even if C++ emits done_recving while DMA is not yet settled,
        # the connector withholds completion and preserves the failure outcome.
        engine.poll_results.append(([], ["src-timeout-late-done"], []))
        assert worker.get_finished() == (set(), set())
        assert engine.cancel_calls == [601, 601]
        assert worker.get_block_ids_with_load_errors() == set()

        # Poll 3: Once H2D settles, the expired load surfaces as failed->done
        # once and records failed blocks for recompute.
        engine.settled = True
        assert worker.get_finished() == (set(), {"dst-timeout-late-done"})
        assert engine.cancel_calls == [601, 601, 601]
        assert worker.get_block_ids_with_load_errors() == {0, 2}
        assert worker._stage3_draining_cancelled_loads == {}

        # Poll 4: Replayed native records do not duplicate completion/errors.
        engine.poll_results.append(([], [], ["src-timeout-late-done"]))
        assert worker.get_finished() == (set(), set())
        assert worker.get_block_ids_with_load_errors() == set()
        assert worker.get_finished({"dst-timeout-late-done"}) == (set(), set())
        assert worker._load_block_ids == {}

    def test_decode_deferred_failure_not_overwritten_and_native_fail_drains(
        self, monkeypatch
    ):
        monkeypatch.setitem(vars(tpu_envs), "TPU_KV_RESHARD_TRANSPORT", "raiden")

        # Case 1: Late done_recving while inflight must not overwrite a
        # deferred native failure.
        worker1, engine1 = self._seeded_decode_worker(
            dst_req_id="dst-def-fail",
            src_req_id="src-def-fail",
            uuid=640,
            blocks=[1, 2],
        )
        worker1._stage3_inflight_submits.add("dst-def-fail")
        engine1.poll_results.append(([], [], ["src-def-fail"]))
        assert worker1.get_finished() == (set(), set())
        assert worker1._stage3_deferred_native_failures == {"dst-def-fail": True}

        engine1.poll_results.append(([], ["src-def-fail"], []))
        assert worker1.get_finished() == (set(), set())
        assert worker1._stage3_deferred_native_failures == {"dst-def-fail": True}

        worker1._stage3_inflight_submits.discard("dst-def-fail")
        worker1._stage3_controller_accepted.add("dst-def-fail")
        engine1.settled = True
        assert worker1.get_finished() == (set(), {"dst-def-fail"})
        assert worker1.get_block_ids_with_load_errors() == {1, 2}
        assert engine1.cancel_calls == [640]

        # Case 2: Native failed_recving calls cancel(root_uuid) and holds
        # destination blocks in _stage3_draining_cancelled_loads until
        # cancel(root_uuid) returns True.
        worker2, engine2 = self._seeded_decode_worker(
            dst_req_id="dst-native-fail-drain",
            src_req_id="src-native-fail-drain",
            uuid=641,
            blocks=[3, 4],
        )
        worker2._stage3_controller_accepted.add("dst-native-fail-drain")
        engine2.poll_results.append(([], [], ["src-native-fail-drain"]))
        assert worker2.get_finished() == (set(), set())
        assert engine2.cancel_calls == [641]
        assert worker2._stage3_draining_cancelled_loads == {
            "dst-native-fail-drain": 641
        }
        assert worker2.get_block_ids_with_load_errors() == set()

        engine2.settled = True
        assert worker2.get_finished() == (set(), {"dst-native-fail-drain"})
        assert engine2.cancel_calls == [641, 641]
        assert worker2.get_block_ids_with_load_errors() == {3, 4}
        assert worker2._stage3_draining_cancelled_loads == {}

        # Case 3: Same-poll done_recving + failed_recving suppresses
        # done_recving and avoids logging raiden_stage3_receiver_complete.
        worker3, engine3 = self._seeded_decode_worker(
            dst_req_id="dst-same-poll-both",
            src_req_id="src-same-poll-both",
            uuid=642,
            blocks=[5],
        )
        worker3._stage3_controller_accepted.add("dst-same-poll-both")
        engine3.settled = True
        engine3.poll_results.append(
            ([], ["src-same-poll-both"], ["src-same-poll-both"])
        )
        with patch(f"{_MOD}.logger.info") as info_log:
            assert worker3.get_finished() == (set(), {"dst-same-poll-both"})
        assert not any(
            "raiden_stage3_receiver_complete" in str(call.args)
            for call in info_log.call_args_list
        )
        assert worker3.get_block_ids_with_load_errors() == {5}
        assert engine3.cancel_calls == [642]

    def test_decode_draining_receive_and_immediate_settle(self, monkeypatch):
        monkeypatch.setitem(vars(tpu_envs), "TPU_KV_RESHARD_TRANSPORT", "raiden")
        worker, engine = self._seeded_decode_worker(
            dst_req_id="dst-drain-settle",
            src_req_id="src-drain-settle",
            uuid=602,
            blocks=[4, 5],
        )
        worker._stage3_controller_accepted.add("dst-drain-settle")
        worker._stage3_receive_waits["dst-drain-settle"] = _Stage3ReceiveWait(
            0.0, uncertain=True
        )

        assert worker.get_finished() == (set(), set())
        assert worker.get_finished() == (set(), set())
        assert engine.cancel_calls == [602, 602]
        assert worker._load_block_ids["dst-drain-settle"] == [4, 5]

        engine.settled = True
        engine.poll_results.append(([], [], ["src-drain-settle"]))
        assert worker.get_finished() == (set(), {"dst-drain-settle"})
        assert engine.cancel_calls == [602, 602, 602]
        assert worker.get_block_ids_with_load_errors() == {4, 5}
        assert worker.get_finished() == (set(), set())

        # Also exercise immediate settlement when cancel returns True.
        worker2, engine2 = self._seeded_decode_worker(
            dst_req_id="dst-settled", src_req_id="src-settled", uuid=603, blocks=[7]
        )
        engine2.settled = True
        worker2._stage3_controller_accepted.add("dst-settled")
        worker2._stage3_receive_waits["dst-settled"] = _Stage3ReceiveWait(
            0.0, uncertain=True
        )
        with patch(f"{_MOD}.logger.error") as err_log:
            assert worker2.get_finished() == (set(), {"dst-settled"})
        messages = [call.args[0] % call.args[1:] for call in err_log.call_args_list]
        assert any(
            "Stage-3 receiver native transfer failed "
            "req_id=src-settled destination_req_id=dst-settled uuid=603" in msg
            for msg in messages
        )
        assert not any("Stage-3 consumer load timed out" in msg for msg in messages)
        assert engine2.cancel_calls == [603]
        assert worker2.get_block_ids_with_load_errors() == {7}

    def test_decode_scheduler_abort_holds_blocks_until_h2d_settled(self, monkeypatch):
        monkeypatch.setitem(vars(tpu_envs), "TPU_KV_RESHARD_TRANSPORT", "raiden")
        worker, engine = self._seeded_decode_worker(
            dst_req_id="dst-abort", src_req_id="src-abort", uuid=604, blocks=[9, 10]
        )
        worker._stage3_controller_accepted.add("dst-abort")

        # Abort while H2D is unsettled: blocks remain pinned and unreported.
        assert worker.get_finished({"dst-abort"}) == (set(), set())
        assert engine.cancel_calls == [604]
        assert worker._load_block_ids == {"dst-abort": [9, 10]}
        assert worker._stage3_draining_cancelled_loads == {"dst-abort": 604}

        # Repeat finished_req_ids while still draining keeps blocks pinned.
        assert worker.get_finished({"dst-abort"}) == (set(), set())
        assert engine.cancel_calls == [604, 604]
        assert worker._load_block_ids == {"dst-abort": [9, 10]}

        # Once DMA settles, delayed block free completes and cleans up state.
        engine.settled = True
        assert worker.get_finished() == (set(), {"dst-abort"})
        assert engine.cancel_calls == [604, 604, 604]
        assert worker.get_block_ids_with_load_errors() == {9, 10}
        assert worker._load_block_ids == {}
        assert worker._stage3_draining_cancelled_loads == {}
        assert worker.get_finished() == (set(), set())

        # Immediate-settled abort completes in one step.
        worker_now, engine_now = self._seeded_decode_worker(
            dst_req_id="dst-abort-now",
            src_req_id="src-abort-now",
            uuid=605,
            blocks=[11],
        )
        engine_now.settled = True
        worker_now._stage3_controller_accepted.add("dst-abort-now")
        assert worker_now.get_finished({"dst-abort-now"}) == (
            set(),
            {"dst-abort-now"},
        )
        assert engine_now.cancel_calls == [605]
        assert worker_now.get_block_ids_with_load_errors() == {11}
        assert worker_now._load_block_ids == {}

    def test_decode_inflight_abort_recancels_after_submit_resolves(self, monkeypatch):
        monkeypatch.setitem(vars(tpu_envs), "TPU_KV_RESHARD_TRANSPORT", "raiden")

        class _PostSubmitArmEngine(_DmaDrainEngine):
            def __init__(self):
                super().__init__()
                self.armed = False
                self.draining_polls_left = 0

            def arm_post_prearm_cancel(self, draining_polls=1):
                self.armed = True
                self.draining_polls_left = draining_polls

            def cancel(self, uuid):
                self.cancel_calls.append(int(uuid))
                self.calls.append(("cancel", int(uuid)))
                if self.armed:
                    self.armed = False
                if self.draining_polls_left > 0:
                    self.draining_polls_left -= 1
                    return False
                return True

        # Case 1 (TP=1): abort while start_transfer is in flight, then RPC arms
        # the receiver and succeeds; post-RPC poll must re-issue cancel and
        # hold blocks until the cancelled session finishes draining.
        worker1, _ = self._seeded_decode_worker(
            dst_req_id="dst-recancel-tp1",
            src_req_id="src-recancel-tp1",
            uuid=608,
            blocks=[16, 17],
        )
        eng1 = _PostSubmitArmEngine()
        worker1._raiden_transfer_engine = eng1
        worker1._stage3_inflight_submits.add("dst-recancel-tp1")

        assert worker1.get_finished({"dst-recancel-tp1"}) == (set(), set())
        assert eng1.cancel_calls == [608]

        eng1.arm_post_prearm_cancel(draining_polls=1)
        pending1 = SimpleNamespace(
            destination_req_id="dst-recancel-tp1",
            source_req_id="src-recancel-tp1",
            uuid=608,
            num_tokens=1024,
            local_blocks=[16, 17],
            defer_deadline=None,
            req_meta=SimpleNamespace(src_controller_address="src:27000"),
            wait_logged=False,
            first_attempt_s=1.0,
        )
        task1 = SimpleNamespace(
            pending=pending1, skip_tokens=0, fa_skip_bytes=0, source_units=1
        )
        worker1._stage3_submit_outcomes.append(
            _Stage3SubmitOutcome(
                task=task1, error=None, submit_ms=1.0, attempted_at=1.0
            )
        )

        # Post-RPC poll re-cancels (clearing armed), sees 1 draining poll left.
        assert worker1.get_finished() == (set(), set())
        assert eng1.cancel_calls == [608, 608]
        assert not eng1.armed
        assert worker1._load_block_ids == {"dst-recancel-tp1": [16, 17]}

        # Next poll observes settled DMA and releases the aborted load cleanly.
        assert worker1.get_finished() == (set(), {"dst-recancel-tp1"})
        assert eng1.cancel_calls == [608, 608, 608]
        assert worker1.get_block_ids_with_load_errors() == {16, 17}
        assert worker1._load_block_ids == {}

        # Case 2 (TP=2 sharded consumer): both leader and follower must re-cancel
        # once TP submit sync releases them after the leader RPC arms both ranks.
        leader, _ = self._seeded_decode_worker(
            dst_req_id="dst-recancel-tp2",
            src_req_id="src-recancel-tp2",
            uuid=609,
            blocks=[18],
            tp_rank=0,
            tp_size=2,
        )
        follower, _ = self._seeded_decode_worker(
            dst_req_id="dst-recancel-tp2",
            src_req_id="src-recancel-tp2",
            uuid=609,
            blocks=[19],
            tp_rank=1,
            tp_size=2,
        )
        leader_eng = _PostSubmitArmEngine()
        follower_eng = _PostSubmitArmEngine()
        leader._raiden_transfer_engine = leader_eng
        follower._raiden_transfer_engine = follower_eng
        for rank_worker in (leader, follower):
            rank_worker._stage3_inflight_submits.add("dst-recancel-tp2")
            rank_worker._stage3_tp_submits.add("dst-recancel-tp2")

        bcast_box: dict[str, Any] = {"states": {}}

        def _leader_bcast(obj, src=0):
            assert src == 0
            bcast_box["states"] = dict(obj)
            return bcast_box["states"]

        def _follower_bcast(_obj, src=0):
            assert src == 0
            return dict(bcast_box["states"])

        leader_group = SimpleNamespace(broadcast_object=_leader_bcast)
        follower_group = SimpleNamespace(broadcast_object=_follower_bcast)

        with patch(f"{_MOD}.get_tp_group", return_value=leader_group):
            assert leader.get_finished({"dst-recancel-tp2"}) == (set(), set())
        with patch(f"{_MOD}.get_tp_group", return_value=follower_group):
            assert follower.get_finished({"dst-recancel-tp2"}) == (set(), set())
        assert leader_eng.cancel_calls == [609]
        assert follower_eng.cancel_calls == [609]

        leader_eng.arm_post_prearm_cancel(draining_polls=0)
        follower_eng.arm_post_prearm_cancel(draining_polls=1)
        pending2 = SimpleNamespace(
            destination_req_id="dst-recancel-tp2",
            source_req_id="src-recancel-tp2",
            uuid=609,
            num_tokens=1024,
            local_blocks=[18],
            defer_deadline=None,
            req_meta=SimpleNamespace(src_controller_address="src:27000"),
            wait_logged=False,
            first_attempt_s=1.0,
        )
        task2 = SimpleNamespace(
            pending=pending2, skip_tokens=0, fa_skip_bytes=0, source_units=1
        )
        leader._stage3_submit_outcomes.append(
            _Stage3SubmitOutcome(
                task=task2, error=None, submit_ms=1.0, attempted_at=1.0
            )
        )

        with patch(f"{_MOD}.get_tp_group", return_value=leader_group):
            assert leader.get_finished() == (set(), {"dst-recancel-tp2"})
        with patch(f"{_MOD}.get_tp_group", return_value=follower_group):
            assert follower.get_finished() == (set(), set())
        assert leader_eng.cancel_calls == [609, 609]
        assert follower_eng.cancel_calls == [609, 609]
        assert not follower_eng.armed
        assert follower._load_block_ids == {"dst-recancel-tp2": [19]}

        with patch(f"{_MOD}.get_tp_group", return_value=follower_group):
            assert follower.get_finished() == (set(), {"dst-recancel-tp2"})
        assert follower_eng.cancel_calls == [609, 609, 609]
        assert follower.get_block_ids_with_load_errors() == {19}
        assert follower._load_block_ids == {}

        # Case 3: native cancel raising RuntimeError logs error once and
        # keeps the load parked until a native cancel succeeds rather than
        # crashing or releasing without poisoning late sub-plans.
        worker_err, eng_err = self._seeded_decode_worker(
            dst_req_id="dst-cancel-err",
            src_req_id="src-cancel-err",
            uuid=611,
            blocks=[22],
        )
        worker_err._stage3_controller_accepted.add("dst-cancel-err")
        fail_cancel = [True]

        def _raising_cancel(uuid):
            eng_err.cancel_calls.append(int(uuid))
            if fail_cancel[0]:
                raise RuntimeError("injected native cancel failure")
            return True

        eng_err.cancel = _raising_cancel
        with patch(f"{_MOD}.logger.error") as err_log:
            assert worker_err.get_finished({"dst-cancel-err"}) == (set(), set())
            assert eng_err.cancel_calls == [611]
            assert err_log.call_count == 1
            assert worker_err._load_block_ids == {"dst-cancel-err": [22]}
            assert worker_err.get_finished() == (set(), set())
            assert eng_err.cancel_calls == [611, 611]
            assert err_log.call_count == 1
            assert worker_err._load_block_ids == {"dst-cancel-err": [22]}
            fail_cancel[0] = False
            assert worker_err.get_finished() == (set(), {"dst-cancel-err"})
        assert eng_err.cancel_calls == [611, 611, 611]
        assert worker_err.get_block_ids_with_load_errors() == {22}
        assert worker_err._load_block_ids == {}

    def test_decode_tp2_inflight_abort_syncs_and_drains_per_rank(self, monkeypatch):
        monkeypatch.setitem(vars(tpu_envs), "TPU_KV_RESHARD_TRANSPORT", "raiden")
        leader, leader_engine = self._seeded_decode_worker(
            dst_req_id="dst-tp",
            src_req_id="src-tp",
            uuid=606,
            blocks=[12],
            tp_rank=0,
            tp_size=2,
        )
        follower, follower_engine = self._seeded_decode_worker(
            dst_req_id="dst-tp",
            src_req_id="src-tp",
            uuid=606,
            blocks=[13],
            tp_rank=1,
            tp_size=2,
        )
        for rank_worker in (leader, follower):
            rank_worker._stage3_inflight_submits.add("dst-tp")
            rank_worker._stage3_tp_submits.add("dst-tp")

        broadcast_box: dict[str, Any] = {"states": {}}

        def _leader_bcast(obj, src=0):
            assert src == 0
            broadcast_box["states"] = dict(obj)
            return broadcast_box["states"]

        def _follower_bcast(_obj, src=0):
            assert src == 0
            return dict(broadcast_box["states"])

        leader_group = SimpleNamespace(broadcast_object=_leader_bcast)
        follower_group = SimpleNamespace(broadcast_object=_follower_bcast)

        # Step 1: Both ranks abort while leader submit is still in flight;
        # both cancel locally and wait for submit sync + local DMA drain.
        with patch(f"{_MOD}.get_tp_group", return_value=leader_group):
            assert leader.get_finished({"dst-tp"}) == (set(), set())
        with patch(f"{_MOD}.get_tp_group", return_value=follower_group):
            assert follower.get_finished({"dst-tp"}) == (set(), set())
        assert leader_engine.cancel_calls == [606]
        assert follower_engine.cancel_calls == [606]

        # Step 2: Leader RPC posts outcome; TP sync drains _stage3_tp_submits
        # while follower DMA remains unsettled until Step 3.
        pending = SimpleNamespace(
            destination_req_id="dst-tp",
            source_req_id="src-tp",
            uuid=606,
            num_tokens=1024,
            local_blocks=[12],
            defer_deadline=None,
            req_meta=SimpleNamespace(src_controller_address="src:27000"),
            wait_logged=False,
        )
        task = SimpleNamespace(
            pending=pending, skip_tokens=0, fa_skip_bytes=0, source_units=1
        )
        leader._stage3_submit_outcomes.append(
            _Stage3SubmitOutcome(
                task=task,
                error=RuntimeError("post-arm timeout"),
                submit_ms=1.0,
                attempted_at=1.0,
            )
        )
        leader_engine.settled = True
        with patch(f"{_MOD}.get_tp_group", return_value=leader_group):
            assert leader.get_finished() == (set(), {"dst-tp"})
        with patch(f"{_MOD}.get_tp_group", return_value=follower_group):
            assert follower.get_finished() == (set(), set())
        assert follower._stage3_tp_submits == set()
        assert follower._load_block_ids == {"dst-tp": [13]}

        follower_engine.settled = True
        with patch(f"{_MOD}.get_tp_group", return_value=follower_group):
            assert follower.get_finished() == (set(), {"dst-tp"})
        assert follower.get_block_ids_with_load_errors() == {13}
        assert follower._load_block_ids == {}

    def test_decode_tp2_inflight_abort_keeps_followers_parked_until_rpc_outcome(
        self, monkeypatch
    ):
        monkeypatch.setitem(vars(tpu_envs), "TPU_KV_RESHARD_TRANSPORT", "raiden")
        leader, leader_engine = self._seeded_decode_worker(
            dst_req_id="dst-tp-early",
            src_req_id="src-tp-early",
            uuid=607,
            blocks=[14],
            tp_rank=0,
            tp_size=2,
        )
        follower, follower_engine = self._seeded_decode_worker(
            dst_req_id="dst-tp-early",
            src_req_id="src-tp-early",
            uuid=607,
            blocks=[15],
            tp_rank=1,
            tp_size=2,
        )
        # Follower reports locally settled (e.g., receiver not yet armed while
        # leader's start_transfer RPC is still in flight).
        follower_engine.settled = True
        for rank_worker in (leader, follower):
            rank_worker._stage3_inflight_submits.add("dst-tp-early")
            rank_worker._stage3_tp_submits.add("dst-tp-early")

        broadcast_box: dict[str, Any] = {"states": {}}

        def _leader_bcast(obj, src=0):
            assert src == 0
            broadcast_box["states"] = dict(obj)
            return broadcast_box["states"]

        def _follower_bcast(_obj, src=0):
            assert src == 0
            return dict(broadcast_box["states"])

        leader_group = SimpleNamespace(broadcast_object=_leader_bcast)
        follower_group = SimpleNamespace(broadcast_object=_follower_bcast)

        # Step 1: Abort on both ranks while RPC is still in flight.
        with patch(f"{_MOD}.get_tp_group", return_value=leader_group):
            assert leader.get_finished({"dst-tp-early"}) == (set(), set())
        with patch(f"{_MOD}.get_tp_group", return_value=follower_group):
            assert follower.get_finished({"dst-tp-early"}) == (set(), set())
        assert "dst-tp-early" in leader._stage3_draining_cancelled_loads
        assert "dst-tp-early" in follower._stage3_draining_cancelled_loads

        # Step 2: Sync BEFORE the leader's RPC posts an outcome. Rank 0 must
        # not broadcast "uncertain" yet, and follower must stay parked in
        # _stage3_inflight_submits / _stage3_tp_submits with blocks pinned.
        with patch(f"{_MOD}.get_tp_group", return_value=leader_group):
            assert leader.get_finished() == (set(), set())
        assert broadcast_box["states"] == {}
        with patch(f"{_MOD}.get_tp_group", return_value=follower_group):
            assert follower.get_finished() == (set(), set())
        assert "dst-tp-early" in follower._stage3_inflight_submits
        assert "dst-tp-early" in follower._stage3_tp_submits
        assert follower._load_block_ids == {"dst-tp-early": [15]}
        assert follower.get_block_ids_with_load_errors() == set()

        # Step 3: Once leader RPC posts its outcome, TP sync broadcasts
        # "uncertain" and releases followers to run their settle check.
        pending = SimpleNamespace(
            destination_req_id="dst-tp-early",
            source_req_id="src-tp-early",
            uuid=607,
            num_tokens=1024,
            local_blocks=[14],
            defer_deadline=None,
            req_meta=SimpleNamespace(src_controller_address="src:27000"),
            wait_logged=False,
        )
        task = SimpleNamespace(
            pending=pending, skip_tokens=0, fa_skip_bytes=0, source_units=1
        )
        leader._stage3_submit_outcomes.append(
            _Stage3SubmitOutcome(
                task=task,
                error=RuntimeError("post-arm timeout"),
                submit_ms=1.0,
                attempted_at=1.0,
            )
        )
        leader_engine.settled = True
        with patch(f"{_MOD}.get_tp_group", return_value=leader_group):
            assert leader.get_finished() == (set(), {"dst-tp-early"})
        assert broadcast_box["states"] == {"dst-tp-early": "uncertain"}
        with patch(f"{_MOD}.get_tp_group", return_value=follower_group):
            assert follower.get_finished() == (set(), {"dst-tp-early"})
        assert follower._stage3_inflight_submits == set()
        assert follower._stage3_tp_submits == set()
        assert follower.get_block_ids_with_load_errors() == {15}
        assert follower._load_block_ids == {}

    def test_decode_inline_wait_for_recving_waits_for_draining_cancelled_load(
        self, monkeypatch
    ):
        monkeypatch.setitem(vars(tpu_envs), "TPU_KV_RESHARD_TRANSPORT", "raiden")
        worker, engine = self._seeded_decode_worker(
            dst_req_id="dst-inline-drain",
            src_req_id="src-inline-drain",
            uuid=610,
            blocks=[20, 21],
        )
        worker._stage3_controller_accepted.add("dst-inline-drain")
        worker._stage3_receive_waits["dst-inline-drain"] = _Stage3ReceiveWait(
            0.0, uncertain=True
        )

        now_s = [100.0]
        settle_checks = [0]

        def _fake_time():
            now_s[0] += 1.0
            return now_s[0]

        def _fake_cancel(uuid):
            engine.cancel_calls.append(int(uuid))
            engine.calls.append(("cancel", int(uuid)))
            settle_checks[0] += 1
            # Remain unsettled past _wait_for_recving's deadline, then settle.
            return settle_checks[0] >= 4

        engine.cancel = _fake_cancel
        monkeypatch.setattr(f"{_MOD}.dist_utils.get_p2p_wait_pull_timeout", lambda: 2.0)
        monkeypatch.setattr(f"{_MOD}.time.time", _fake_time)
        monkeypatch.setattr(f"{_MOD}.time.sleep", lambda _s: None)

        with patch(f"{_MOD}.logger.warning") as warn_log:
            worker._wait_for_recving({"dst-inline-drain"})

        assert engine.cancel_calls == [610, 610, 610, 610]
        assert settle_checks[0] == 4
        assert "dst-inline-drain" in worker._failed_recving
        assert worker._stage3_draining_cancelled_loads == {}
        assert worker.get_block_ids_with_load_errors() == {20, 21}
        assert warn_log.call_count == 1
        assert "waiting past inline-load deadline" in warn_log.call_args.args[0]

    @pytest.mark.parametrize("pending_failure_deadline", [None, 1e9])
    @pytest.mark.parametrize("settle_on_cancel", [True, False])
    def test_decode_inline_wait_deadline_cancels_unterminated_accepted_load(
        self, monkeypatch, settle_on_cancel, pending_failure_deadline
    ):
        """An inline wait never returns while an accepted receive is armed.

        The model forward runs right after _wait_for_recving returns, and a
        decode-side request frees its blocks without any delay, so at the
        inline deadline the receive must be cancelled and drained and its
        blocks reported for recompute, whether the load was accepted or its
        uncertain-RPC deadline has not elapsed yet.
        """
        monkeypatch.setitem(vars(tpu_envs), "TPU_KV_RESHARD_TRANSPORT", "raiden")
        worker, engine = self._seeded_decode_worker(
            dst_req_id="dst-inline-armed",
            src_req_id="src-inline-armed",
            uuid=611,
            blocks=[30, 31],
        )
        worker._stage3_controller_accepted.add("dst-inline-armed")
        if pending_failure_deadline is not None:
            worker._stage3_receive_waits["dst-inline-armed"] = _Stage3ReceiveWait(
                time.perf_counter() + pending_failure_deadline, uncertain=True
            )
        engine.settled = settle_on_cancel

        now_s = [100.0]

        def _fake_time():
            now_s[0] += 1.0
            return now_s[0]

        def _fake_sleep(_s):
            # The in-flight H2D lands while the wait loop drains it.
            engine.settled = True

        monkeypatch.setattr(f"{_MOD}.dist_utils.get_p2p_wait_pull_timeout", lambda: 2.0)
        monkeypatch.setattr(f"{_MOD}.time.time", _fake_time)
        monkeypatch.setattr(f"{_MOD}.time.sleep", _fake_sleep)

        worker._wait_for_recving({"dst-inline-armed"})

        expected_calls = [611] if settle_on_cancel else [611, 611]
        assert engine.cancel_calls == expected_calls
        assert "dst-inline-armed" in worker._failed_recving
        assert "dst-inline-armed" in worker._stage3_terminal_loads
        assert worker._stage3_draining_cancelled_loads == {}
        assert worker._stage3_receive_waits == {}
        assert worker.get_block_ids_with_load_errors() == {30, 31}
        # A native terminal replayed after the drain is not re-reported.
        engine.poll_results.append((["src-inline-armed"], [], []))
        worker._poll_finished(engine)
        assert "dst-inline-armed" not in worker._done_recving
        assert worker.get_block_ids_with_load_errors() == set()

    def test_decode_inline_timeout_report_completion_false_stays_suppressed(
        self, monkeypatch
    ):
        """A timed-out inline load with report_completion=False stays suppressed
        across subsequent get_finished() steps instead of re-emitting
        finished_recving from _failed_recving."""
        monkeypatch.setitem(vars(tpu_envs), "TPU_KV_RESHARD_TRANSPORT", "raiden")
        worker = _make_raiden_worker(
            is_producer=False, block_size=1024, tp_rank=0, tp_size=1
        )
        worker._raiden_work_unit = MagicMock()
        engine = _DmaDrainEngine()
        engine.settled = True
        worker._raiden_transfer_engine = engine
        facade = MagicMock()
        facade.start_transfer.return_value = True
        worker._stage3_source_facades["prefill-controller.test:27000"] = facade

        meta = TPUConnectorMetadata()
        meta.reqs_to_load["dst-inline-nocomp"] = LoadMeta(
            uuid=612,
            source_req_id="src-inline-nocomp",
            local_block_ids=[32, 33],
            num_tokens=2048,
            src_controller_address="prefill-controller.test:27000",
            src_job_name="prefill",
            src_engine_id="producer-engine",
            src_data_replica_idx=0,
            src_parallelism=8,
        )

        now_s = [100.0]

        def _fake_time():
            now_s[0] += 1.0
            return now_s[0]

        monkeypatch.setattr(f"{_MOD}.dist_utils.get_p2p_wait_pull_timeout", lambda: 2.0)
        monkeypatch.setattr(f"{_MOD}.time.time", _fake_time)
        monkeypatch.setattr(f"{_MOD}.time.sleep", lambda _s: None)

        with (
            patch.object(
                worker,
                "_require_stage3_controller",
                return_value=(MagicMock(), "10.0.0.2:28000"),
            ),
            patch.object(
                worker, "_stage3_source_work_units", return_value=[MagicMock()]
            ),
            patch.object(worker, "_raiden_hbm_memory_type", MagicMock(return_value=3)),
        ):
            worker.process_send_load(
                meta, wait_for_completion=True, report_completion=False
            )

        assert engine.cancel_calls == [612]
        assert worker.get_block_ids_with_load_errors() == {32, 33}

        # Step 1: suppressed once and recorded in _reported_recving.
        assert worker.get_finished() == (set(), set())
        assert worker._suppress_done_recving == set()
        assert "dst-inline-nocomp" in worker._reported_recving

        # Step 2 (request still RUNNING): must NOT emit finished_recving from
        # _failed_recving.
        assert worker.get_finished() == (set(), set())
        assert worker.get_block_ids_with_load_errors() == set()

        # Step 3 (request finishes): cleanup clears all per-request state and
        # still never emits finished_recving.
        assert worker.get_finished(finished_req_ids={"dst-inline-nocomp"}) == (
            set(),
            set(),
        )
        assert "dst-inline-nocomp" not in worker._reported_recving
        assert "dst-inline-nocomp" not in worker._failed_recving
        assert worker._load_block_ids == {}
        assert worker._stage3_submitted_load_metas == {}
        assert worker.get_finished() == (set(), set())

    def test_decode_windowed_load_drains_using_root_uuid(self, monkeypatch):
        monkeypatch.setitem(vars(tpu_envs), "TPU_KV_RESHARD_TRANSPORT", "raiden")
        worker = _make_raiden_worker(
            is_producer=False, block_size=1024, tp_rank=0, tp_size=1
        )
        worker._stage3_fa_window_blocks = 2
        worker._raiden_work_unit = MagicMock()
        engine = _DmaDrainEngine()
        worker._raiden_transfer_engine = engine
        facade = MagicMock()
        facade.start_transfer.return_value = True
        worker._stage3_source_facades["prefill-controller.test:27000"] = facade

        meta = TPUConnectorMetadata()
        meta.reqs_to_load["dst-window"] = LoadMeta(
            uuid=1997,
            source_req_id="src-window",
            local_block_ids=[50, 51, 52, 53],
            num_tokens=4095,
            src_controller_address="prefill-controller.test:27000",
            src_job_name="prefill",
            src_engine_id="producer-engine",
            src_data_replica_idx=0,
            src_parallelism=8,
        )
        with (
            patch.object(
                worker,
                "_require_stage3_controller",
                return_value=(MagicMock(), "10.0.0.2:28000"),
            ),
            patch.object(
                worker, "_stage3_source_work_units", return_value=[MagicMock()]
            ),
            patch.object(worker, "_raiden_hbm_memory_type", MagicMock(return_value=3)),
            patch.object(worker, "_stage3_fa_token_bytes", return_value=64),
        ):
            worker._submit_stage3_loads(meta, engine)
            _flush_stage3_submits(worker)

        assert facade.start_transfer.call_count == 1
        kwargs = facade.start_transfer.call_args.kwargs
        assert kwargs["uuid"] == 1997
        assert kwargs["dst_window_blocks"] == [2]

        # Abort while sub-plans are still draining: root uuid 1997 is passed to
        # cancel(uuid), pinning destination blocks until the full sub-plan
        # chain settles.
        assert worker.get_finished({"dst-window"}) == (set(), set())
        assert engine.cancel_calls == [1997]
        assert worker._load_block_ids == {"dst-window": [50, 51, 52, 53]}
        assert worker._stage3_draining_cancelled_loads == {"dst-window": 1997}

        # Next poll queries cancel(1997) and keeps blocks pinned
        # while any sub-plan remains unsettled.
        assert worker.get_finished() == (set(), set())
        assert engine.cancel_calls == [1997, 1997]
        assert worker._load_block_ids == {"dst-window": [50, 51, 52, 53]}

        engine.settled = True
        assert worker.get_finished() == (set(), {"dst-window"})
        assert engine.cancel_calls == [1997, 1997, 1997]
        assert worker.get_block_ids_with_load_errors() == {50, 51, 52, 53}
        assert worker._load_block_ids == {}
        assert worker._stage3_draining_cancelled_loads == {}

    def test_stuck_drain_logs_error_once_past_timeout_on_decode_and_prefill(
        self, monkeypatch
    ):
        monkeypatch.setitem(vars(tpu_envs), "TPU_KV_RESHARD_TRANSPORT", "raiden")
        monkeypatch.setattr(
            f"{_MOD}.dist_utils.get_p2p_wait_pull_timeout", lambda: 10.0
        )

        # Decode stuck-drain logging.
        now_s = [100.0]
        monkeypatch.setattr(f"{_MOD}.time.time", lambda: now_s[0])
        decode_worker, decode_engine = self._seeded_decode_worker(
            dst_req_id="dst-stuck",
            src_req_id="src-stuck",
            uuid=620,
            blocks=[30, 31, 32],
        )
        decode_worker._stage3_controller_accepted.add("dst-stuck")
        decode_worker._stage3_receive_waits["dst-stuck"] = _Stage3ReceiveWait(
            0.0, uncertain=True
        )

        with patch(f"{_MOD}.logger.error") as decode_err:
            assert decode_worker.get_finished() == (set(), set())
            assert decode_worker._stage3_draining_cancelled_load_since == {
                "dst-stuck": 100.0
            }
            now_s[0] = 105.0
            assert decode_worker.get_finished() == (set(), set())
            assert decode_err.call_count == 0

            now_s[0] = 111.0
            assert decode_worker.get_finished() == (set(), set())
            assert decode_err.call_count == 1
            msg = decode_err.call_args.args[0] % decode_err.call_args.args[1:]
            assert "src-stuck" in msg
            assert "dst-stuck" in msg
            assert "uuid=620" in msg
            assert "blocks=3" in msg

            # Subsequent polls do not spam error logs.
            now_s[0] = 125.0
            assert decode_worker.get_finished() == (set(), set())
            assert decode_err.call_count == 1

        decode_engine.settled = True
        assert decode_worker.get_finished() == (set(), {"dst-stuck"})
        assert decode_worker._stage3_draining_cancelled_load_since == {}
        assert decode_worker._stage3_draining_cancelled_load_logged == set()

        # Prefill stuck-drain logging.
        now_s[0] = 200.0
        prefill_worker, prefill_engine, _ = self._seeded_prefill_worker(
            req_id="send-stuck", uuid=720, expiration_time=199.0
        )
        prefill_worker._stage3_registered_sends["send-stuck"] = _Stage3RegisteredSend(
            uuid=720,
            local_block_ids=(1, 2, 3, 4),
            num_tokens=4096,
            expiration_time=199.0,
            finish_pending=False,
        )

        with patch(f"{_MOD}.logger.error") as prefill_err:
            assert prefill_worker.get_finished() == (set(), set())
            assert prefill_worker._stage3_draining_send_since == {"send-stuck": 200.0}
            now_s[0] = 205.0
            assert prefill_worker.get_finished() == (set(), set())
            assert prefill_err.call_count == 0

            now_s[0] = 211.0
            assert prefill_worker.get_finished() == (set(), set())
            assert prefill_err.call_count == 1
            msg = prefill_err.call_args.args[0] % prefill_err.call_args.args[1:]
            assert "send-stuck" in msg
            assert "uuid=720" in msg
            assert "blocks=4" in msg

            # Subsequent polls do not spam error logs.
            now_s[0] = 225.0
            assert prefill_worker.get_finished() == (set(), set())
            assert prefill_err.call_count == 1

        prefill_engine.settled = True
        assert prefill_worker.get_finished() == ({"send-stuck"}, set())
        assert prefill_worker._stage3_draining_send_since == {}
        assert prefill_worker._stage3_draining_send_logged == set()

    def test_prefill_status_probe_ignores_status_unknown(self, monkeypatch):
        from vllm_torchtpu.distributed.kv_transfer.raiden_pd_completion import (
            RaidenSendOutcome,
        )

        monkeypatch.setitem(vars(tpu_envs), "TPU_KV_RESHARD_TRANSPORT", "raiden")
        monkeypatch.setattr(
            f"{_MOD}.dist_utils.get_stage3_status_probe_s", lambda: 1e-9
        )
        worker, engine, facade = self._seeded_prefill_worker(
            req_id="prefill-probe-status", uuid=701
        )
        engine.settled = True
        facade.request_block_statuses[("prefill-probe-status", 701)] = (
            _STAGE3_REGISTRY_STATUS_UNKNOWN
        )

        # Arm probe, then probe STATUS_UNKNOWN(1) twice: never retired.
        assert worker.get_finished() == (set(), set())
        assert worker.get_finished() == (set(), set())
        assert worker.get_finished() == (set(), set())
        assert len(facade.get_request_block_status_calls) == 2
        assert "prefill-probe-status" in worker._stage3_registered_sends
        assert engine.cancel_calls == []
        assert worker.take_pd_send_results() is None

        # Explicit STATUS_CANCELLED(4) retires once DMA is settled.
        facade.request_block_statuses[("prefill-probe-status", 701)] = (
            _STAGE3_REGISTRY_STATUS_CANCELLED
        )
        assert worker.get_finished() == ({"prefill-probe-status"}, set())
        assert engine.cancel_calls == [701]
        results = worker.take_pd_send_results()
        assert results is not None
        assert results.outcomes == {
            "prefill-probe-status": RaidenSendOutcome.UNCLAIMED_TIMEOUT
        }

    def test_prefill_draining_failed_send_not_overwritten_by_late_done(
        self, monkeypatch
    ):
        from vllm_torchtpu.distributed.kv_transfer.raiden_pd_completion import (
            RaidenSendOutcome,
        )

        monkeypatch.setitem(vars(tpu_envs), "TPU_KV_RESHARD_TRANSPORT", "raiden")
        worker, engine, _ = self._seeded_prefill_worker(
            req_id="send-fail-drain", uuid=705
        )

        # Poll 1: failed_sending arrives while D2H is still unsettled.
        engine.poll_results.append(([], [], ["send-fail-drain"]))
        assert worker.get_finished() == (set(), set())
        assert engine.cancel_calls == [705]
        assert worker._stage3_draining_sends == {"send-fail-drain": "failed"}
        assert worker.take_pd_send_results() is None

        # Poll 2: Late done_sending arrives while still draining; must not
        # overwrite the draining "failed" outcome.
        engine.poll_results.append((["send-fail-drain"], [], []))
        assert worker.get_finished() == (set(), set())
        assert engine.cancel_calls == [705, 705]
        assert worker._stage3_draining_sends == {"send-fail-drain": "failed"}
        assert worker.take_pd_send_results() is None

        # Poll 3: Once D2H settles (even with another late done_sending),
        # report SEND_FAILURE rather than SUCCESS.
        engine.poll_results.append((["send-fail-drain"], [], []))
        engine.settled = True
        assert worker.get_finished() == ({"send-fail-drain"}, set())
        assert engine.cancel_calls == [705, 705, 705]
        results = worker.take_pd_send_results()
        assert results is not None
        assert results.outcomes == {"send-fail-drain": RaidenSendOutcome.SEND_FAILURE}
        assert worker._stage3_draining_sends == {}

    def test_prefill_release_and_terminal_cleanup_ignore_stale_send_outcomes(
        self, monkeypatch
    ):
        from vllm_torchtpu.distributed.kv_transfer.raiden_pd_completion import (
            RaidenSendOutcome,
        )

        monkeypatch.setitem(vars(tpu_envs), "TPU_KV_RESHARD_TRANSPORT", "raiden")

        # Case 1: reqs_to_release purges stale _stage3_send_outcomes and
        # _stage3_terminal_cleanup so no spurious finished_sending is reported.
        worker1, engine1, facade1 = self._seeded_prefill_worker(
            req_id="send-rel-outcome", uuid=790
        )
        engine1.settled = True
        worker1._stage3_send_outcomes["send-rel-outcome"] = "done"
        worker1._stage3_terminal_cleanup["send-rel-outcome"] = True
        worker1.process_send_load(
            TPUConnectorMetadata(reqs_to_release={"send-rel-outcome": 790})
        )
        assert "send-rel-outcome" not in worker1._stage3_send_outcomes
        assert "send-rel-outcome" not in worker1._stage3_terminal_cleanup
        assert worker1.get_finished() == (set(), set())
        assert engine1.cancel_calls == []
        assert worker1.take_pd_send_results() is None
        assert facade1.release_request_blocks_calls == [
            {"req_id": "send-rel-outcome", "uuid": 790}
        ]

        # Case 2: Replayed native terminal while complete_request_blocks retry
        # is pending in _stage3_terminal_cleanup must not re-enter draining
        # sends or emit a follow-up failure on a retired registration.
        worker2, engine2, facade2 = self._seeded_prefill_worker(
            req_id="send-cleanup-retry", uuid=791
        )
        engine2.settled = True
        fail_once = [True]
        orig_complete = facade2.complete_request_blocks

        def _flaky_complete(**kwargs):
            if fail_once[0]:
                fail_once[0] = False
                raise RuntimeError("transient controller RPC error")
            return orig_complete(**kwargs)

        facade2.complete_request_blocks = _flaky_complete
        engine2.poll_results.append((["send-cleanup-retry"], [], []))
        with pytest.raises(RuntimeError, match="transient controller RPC error"):
            worker2.get_finished()
        assert engine2.cancel_calls == []
        assert worker2._stage3_terminal_cleanup == {"send-cleanup-retry": True}

        engine2.settled = False
        engine2.poll_results.append(([], [], ["send-cleanup-retry"]))
        assert worker2.get_finished() == ({"send-cleanup-retry"}, set())
        assert engine2.cancel_calls == []
        assert worker2._stage3_draining_sends == {}
        assert worker2._stage3_send_outcomes == {}
        assert worker2._stage3_terminal_cleanup == {}
        results2 = worker2.take_pd_send_results()
        assert results2 is not None
        assert results2.outcomes == {"send-cleanup-retry": RaidenSendOutcome.SUCCESS}
        assert worker2.get_finished() == (set(), set())
        assert worker2.take_pd_send_results() is None

    def test_prefill_send_drain_gate_holds_cancelled_and_expired_sends(
        self, monkeypatch
    ):
        from vllm_torchtpu.distributed.kv_transfer.raiden_pd_completion import (
            RaidenSendOutcome,
        )

        monkeypatch.setitem(vars(tpu_envs), "TPU_KV_RESHARD_TRANSPORT", "raiden")
        monkeypatch.setattr(
            f"{_MOD}.dist_utils.get_stage3_status_probe_s", lambda: 1e-9
        )

        # Case A: STATUS_CANCELLED(4) held while cancel(uuid) returns False.
        worker, engine, facade = self._seeded_prefill_worker(
            req_id="send-cancel-drain", uuid=702
        )
        facade.request_block_statuses[("send-cancel-drain", 702)] = (
            _STAGE3_REGISTRY_STATUS_CANCELLED
        )
        assert worker.get_finished() == (set(), set())
        assert worker.get_finished() == (set(), set())
        assert engine.cancel_calls == [702]
        assert worker._stage3_draining_sends == {"send-cancel-drain": "cancelled"}
        assert "send-cancel-drain" in worker._stage3_registered_sends
        assert worker.take_pd_send_results() is None
        # While draining, status probe is not re-issued.
        assert len(facade.get_request_block_status_calls) == 1

        engine.settled = True
        assert worker.get_finished() == ({"send-cancel-drain"}, set())
        assert engine.cancel_calls == [702, 702]
        results = worker.take_pd_send_results()
        assert results is not None
        assert results.outcomes == {
            "send-cancel-drain": RaidenSendOutcome.UNCLAIMED_TIMEOUT
        }
        assert worker._stage3_draining_sends == {}
        assert worker.get_finished() == (set(), set())

        # Case B: Store-restart race where lease expiry cancels unclaimed=True
        # while D2H is still in flight, then a late native done_sending arrives.
        # Monotonic priority (failed > cancelled > done) preserves
        # UNCLAIMED_TIMEOUT and avoids force-releasing via complete_request_blocks.
        worker2, engine2, facade2 = self._seeded_prefill_worker(
            req_id="send-restart-drain", uuid=703, expiration_time=0.0
        )
        assert worker2.get_finished() == (set(), set())
        assert len(facade2.cancel_request_blocks_calls) == 1
        assert engine2.cancel_calls == [703]
        assert worker2._stage3_draining_sends == {"send-restart-drain": "cancelled"}
        assert "send-restart-drain" in worker2._stage3_registered_sends
        # Subsequent poll while draining does not spam cancel_request_blocks RPCs.
        assert worker2.get_finished() == (set(), set())
        assert len(facade2.cancel_request_blocks_calls) == 1
        assert engine2.cancel_calls == [703, 703]

        # Late native done_sending while still draining must not downgrade
        # "cancelled" to "done".
        engine2.poll_results.append((["send-restart-drain"], [], []))
        assert worker2.get_finished() == (set(), set())
        assert worker2._stage3_draining_sends == {"send-restart-drain": "cancelled"}

        engine2.settled = True
        assert worker2.get_finished() == ({"send-restart-drain"}, set())
        results2 = worker2.take_pd_send_results()
        assert results2 is not None
        assert results2.outcomes == {
            "send-restart-drain": RaidenSendOutcome.UNCLAIMED_TIMEOUT
        }
        assert facade2.complete_request_blocks_calls == []

        # Case C: Draining "cancelled" send followed by native failed_sending
        # (e.g., active D2H aborted by cancel) upgrades monotonically to
        # SEND_FAILURE and force-releases via complete_request_blocks.
        worker3, engine3, facade3 = self._seeded_prefill_worker(
            req_id="send-cancel-then-fail", uuid=805, expiration_time=0.0
        )
        assert worker3.get_finished() == (set(), set())
        assert worker3._stage3_draining_sends == {"send-cancel-then-fail": "cancelled"}
        engine3.poll_results.append(([], [], ["send-cancel-then-fail"]))
        assert worker3.get_finished() == (set(), set())
        assert worker3._stage3_draining_sends == {"send-cancel-then-fail": "failed"}
        engine3.settled = True
        assert worker3.get_finished() == ({"send-cancel-then-fail"}, set())
        results3 = worker3.take_pd_send_results()
        assert results3 is not None
        assert results3.outcomes == {
            "send-cancel-then-fail": RaidenSendOutcome.SEND_FAILURE
        }
        assert len(facade3.complete_request_blocks_calls) == 1

        # Seed _stage3_draining_sends (plus timestamp/logged tracking) for BOTH
        # an expired tombstone and a registered send named in reqs_to_release,
        # and verify process_send_load removes both entries.
        worker2._stage3_terminal_sends["send-restart-drain"] = _Stage3RegisteredSend(
            uuid=703,
            local_block_ids=(0,),
            num_tokens=1024,
            expiration_time=0.0,
        )
        worker2._stage3_draining_sends["send-restart-drain"] = "cancelled"
        worker2._stage3_draining_send_since["send-restart-drain"] = 1.0
        worker2._stage3_draining_send_logged.add("send-restart-drain")

        worker2._stage3_registered_sends["send-release-drain"] = _Stage3RegisteredSend(
            uuid=704,
            local_block_ids=(1,),
            num_tokens=1024,
            expiration_time=1e20,
            finish_pending=True,
        )
        worker2._stage3_draining_sends["send-release-drain"] = "cancelled"
        worker2._stage3_draining_send_since["send-release-drain"] = 2.0
        worker2._stage3_draining_send_logged.add("send-release-drain")

        worker2.process_send_load(
            TPUConnectorMetadata(reqs_to_release={"send-release-drain": 704})
        )
        assert "send-restart-drain" not in worker2._stage3_draining_sends
        assert "send-restart-drain" not in worker2._stage3_draining_send_since
        assert "send-restart-drain" not in worker2._stage3_draining_send_logged
        assert "send-release-drain" not in worker2._stage3_draining_sends
        assert "send-release-drain" not in worker2._stage3_draining_send_since
        assert "send-release-drain" not in worker2._stage3_draining_send_logged
        assert "send-release-drain" not in worker2._stage3_registered_sends
        assert facade2.release_request_blocks_calls == [
            {"req_id": "send-release-drain", "uuid": 704}
        ]

    def test_prefill_cancel_unblocks_stalled_drain_and_skips_done(self, monkeypatch):
        from vllm_torchtpu.distributed.kv_transfer.raiden_pd_completion import (
            RaidenSendOutcome,
        )

        monkeypatch.setitem(vars(tpu_envs), "TPU_KV_RESHARD_TRANSPORT", "raiden")
        monkeypatch.setattr(
            f"{_MOD}.dist_utils.get_stage3_status_probe_s", lambda: 1e-9
        )

        # Case 1: Stalled expired send drains while cancel(uuid) returns False,
        # then retires once cancel(uuid) returns True.
        class _StalledUntilCancelEngine(_DmaDrainEngine):
            def cancel(self, uuid):
                self.cancel_calls.append(int(uuid))
                self.calls.append(("cancel", int(uuid)))
                return len(self.cancel_calls) >= 2

        worker1, _, _ = self._seeded_prefill_worker(
            req_id="send-stalled-cancel", uuid=777, expiration_time=0.0
        )
        engine1 = _StalledUntilCancelEngine()
        worker1._raiden_transfer_engine = engine1

        assert worker1.get_finished() == (set(), set())
        assert engine1.cancel_calls == [777]
        assert worker1._stage3_draining_sends == {"send-stalled-cancel": "cancelled"}

        assert worker1.get_finished() == ({"send-stalled-cancel"}, set())
        assert engine1.cancel_calls == [777, 777]
        results1 = worker1.take_pd_send_results()
        assert results1 is not None
        assert results1.outcomes == {
            "send-stalled-cancel": RaidenSendOutcome.UNCLAIMED_TIMEOUT
        }

        # Case 2: Failed send calls cancel(uuid) on each draining poll until
        # True, and never again after retiring.
        worker2, engine2, _ = self._seeded_prefill_worker(
            req_id="send-failed-cancel", uuid=778
        )
        engine2.poll_results.append(([], [], ["send-failed-cancel"]))
        assert worker2.get_finished() == (set(), set())
        assert worker2.get_finished() == (set(), set())
        assert engine2.cancel_calls == [778, 778]

        engine2.settled = True
        assert worker2.get_finished() == ({"send-failed-cancel"}, set())
        assert engine2.cancel_calls == [778, 778, 778]
        results2 = worker2.take_pd_send_results()
        assert results2 is not None
        assert results2.outcomes == {
            "send-failed-cancel": RaidenSendOutcome.SEND_FAILURE
        }
        assert worker2.get_finished() == (set(), set())
        assert engine2.cancel_calls == [778, 778, 778]

        # Case 3: Healthy done_sending must NEVER call engine.cancel(...),
        # retiring immediately even when engine.settled is False.
        worker3, engine3, _ = self._seeded_prefill_worker(
            req_id="send-done-drain", uuid=779
        )
        engine3.settled = False
        engine3.poll_results.append((["send-done-drain"], [], []))
        assert worker3.get_finished() == ({"send-done-drain"}, set())
        assert engine3.cancel_calls == []
        assert worker3._stage3_draining_sends == {}
        results3 = worker3.take_pd_send_results()
        assert results3 is not None
        assert results3.outcomes == {"send-done-drain": RaidenSendOutcome.SUCCESS}

        # Case 4: Unclaimed STATUS_CANCELLED still calls cancel(uuid) even
        # when already settled, poisoning late sub-plan dispatches.
        worker4, engine4, facade4 = self._seeded_prefill_worker(
            req_id="send-probe-poison", uuid=780
        )
        engine4.settled = True
        facade4.request_block_statuses[("send-probe-poison", 780)] = (
            _STAGE3_REGISTRY_STATUS_CANCELLED
        )
        assert worker4.get_finished() == (set(), set())
        assert worker4.get_finished() == ({"send-probe-poison"}, set())
        assert engine4.cancel_calls == [780]

    def test_prefill_cancel_runtime_error_preserves_batch(self, monkeypatch):
        from vllm_torchtpu.distributed.kv_transfer.raiden_pd_completion import (
            RaidenSendOutcome,
        )

        monkeypatch.setitem(vars(tpu_envs), "TPU_KV_RESHARD_TRANSPORT", "raiden")
        worker, engine, _ = self._seeded_prefill_worker(req_id="send-err", uuid=751)
        worker._stage3_registered_sends["send-ok"] = _Stage3RegisteredSend(
            uuid=752,
            local_block_ids=(1,),
            num_tokens=1024,
            expiration_time=1e20,
            finish_pending=False,
        )

        cancel_calls: list[int] = []
        fail_cancel_751 = [True]

        def _raising_cancel(uuid):
            cancel_calls.append(int(uuid))
            if int(uuid) == 751 and fail_cancel_751[0]:
                raise RuntimeError("injected native cancel failure")
            return True

        engine.cancel = _raising_cancel
        worker._stage3_send_outcomes["send-err"] = "failed"
        worker._stage3_send_outcomes["send-ok"] = "done"

        # Poll 1: cancel(751) raising RuntimeError must log an error once,
        # keep send-err parked in _stage3_draining_sends, and still report send-ok
        # without calling cancel(752).
        with patch(f"{_MOD}.logger.error") as err_log:
            assert worker.get_finished() == ({"send-ok"}, set())
            assert cancel_calls == [751]
            assert err_log.call_count == 1
            assert "Stage-3 cancel %s failed" in err_log.call_args.args[0]
            assert err_log.call_args.args[1] == "send"
            assert worker._stage3_draining_sends == {"send-err": "failed"}
            assert "send-err" in worker._stage3_cancel_send_error_logged
            results1 = worker.take_pd_send_results()
            assert results1 is not None
            assert results1.outcomes == {"send-ok": RaidenSendOutcome.SUCCESS}

            # Poll 2: a second raised cancel keeps send-err parked without
            # duplicating the error log.
            assert worker.get_finished() == (set(), set())
            assert cancel_calls == [751, 751]
            assert err_log.call_count == 1
            assert worker._stage3_draining_sends == {"send-err": "failed"}

            # Poll 3: once cancel(751) succeeds, send-err retires as
            # SEND_FAILURE and clears the log-once tracker.
            fail_cancel_751[0] = False
            assert worker.get_finished() == ({"send-err"}, set())
        assert cancel_calls == [751, 751, 751]
        results2 = worker.take_pd_send_results()
        assert results2 is not None
        assert results2.outcomes == {"send-err": RaidenSendOutcome.SEND_FAILURE}
        assert worker._stage3_draining_sends == {}
        assert worker._stage3_cancel_send_error_logged == set()

    def test_transient_cancel_errors_retry_on_prefill_inline_and_async_decode(
        self, monkeypatch
    ):
        from vllm_torchtpu.distributed.kv_transfer.raiden_pd_completion import (
            RaidenSendOutcome,
        )

        monkeypatch.setitem(vars(tpu_envs), "TPU_KV_RESHARD_TRANSPORT", "raiden")

        # Prefill: first cancel raises, second returns False (draining), third settles.
        class _TransientCancelSendEngine(_DmaDrainEngine):
            def cancel(self, uuid):
                self.cancel_calls.append(int(uuid))
                self.calls.append(("cancel", int(uuid)))
                if len(self.cancel_calls) == 1:
                    raise RuntimeError("transient cancel send")
                return len(self.cancel_calls) >= 3

        prefill_worker, _, _ = self._seeded_prefill_worker(
            req_id="send-retry", uuid=802, expiration_time=0.0
        )
        prefill_engine = _TransientCancelSendEngine()
        prefill_worker._raiden_transfer_engine = prefill_engine

        assert prefill_worker.get_finished() == (set(), set())
        assert prefill_engine.cancel_calls == [802]
        assert prefill_worker._stage3_draining_sends == {"send-retry": "cancelled"}

        assert prefill_worker.get_finished() == (set(), set())
        assert prefill_engine.cancel_calls == [802, 802]

        assert prefill_worker.get_finished() == ({"send-retry"}, set())
        assert prefill_engine.cancel_calls == [802, 802, 802]
        prefill_res = prefill_worker.take_pd_send_results()
        assert prefill_res is not None
        assert prefill_res.outcomes == {
            "send-retry": RaidenSendOutcome.UNCLAIMED_TIMEOUT
        }

        # Decode engine where first cancel raises, second succeeds and settles.
        class _TransientCancelRecvEngine(_DmaDrainEngine):
            def cancel(self, uuid):
                self.cancel_calls.append(int(uuid))
                self.calls.append(("cancel", int(uuid)))
                if len(self.cancel_calls) == 1:
                    raise RuntimeError("transient cancel receive")
                return True

        # Inline decode: _wait_for_recving retries cancel without hanging.
        inline_worker, _ = self._seeded_decode_worker(
            dst_req_id="dst-inline-retry",
            src_req_id="src-inline-retry",
            uuid=803,
            blocks=[5],
        )
        inline_engine = _TransientCancelRecvEngine()
        inline_worker._raiden_transfer_engine = inline_engine
        inline_worker._stage3_controller_accepted.add("dst-inline-retry")

        now_s = [100.0]

        def _fake_time():
            now_s[0] += 1.0
            return now_s[0]

        sleeps = [0]

        def _bounded_sleep(_s):
            sleeps[0] += 1
            assert sleeps[0] <= 20, "inline _wait_for_recving hung on cancel retry"

        monkeypatch.setattr(f"{_MOD}.dist_utils.get_p2p_wait_pull_timeout", lambda: 2.0)
        monkeypatch.setattr(f"{_MOD}.time.time", _fake_time)
        monkeypatch.setattr(f"{_MOD}.time.sleep", _bounded_sleep)

        inline_worker._wait_for_recving({"dst-inline-retry"})
        assert inline_engine.cancel_calls == [803, 803]
        assert "dst-inline-retry" in inline_worker._failed_recving
        assert inline_worker._stage3_draining_cancelled_loads == {}
        assert inline_worker.get_block_ids_with_load_errors() == {5}

        # Async decode: expired uncertain load retries cancel on next poll.
        monkeypatch.setattr(f"{_MOD}.dist_utils.get_raiden_inline_load", lambda: False)
        async_worker, _ = self._seeded_decode_worker(
            dst_req_id="dst-async-retry",
            src_req_id="src-async-retry",
            uuid=804,
            blocks=[6],
        )
        async_engine = _TransientCancelRecvEngine()
        async_worker._raiden_transfer_engine = async_engine
        async_worker._stage3_controller_accepted.add("dst-async-retry")
        async_worker._stage3_receive_waits["dst-async-retry"] = _Stage3ReceiveWait(
            0.0, uncertain=True
        )

        assert async_worker.get_finished() == (set(), set())
        assert async_engine.cancel_calls == [804]
        assert async_worker._stage3_draining_cancelled_loads == {"dst-async-retry": 804}

        assert async_worker.get_finished() == (set(), {"dst-async-retry"})
        assert async_engine.cancel_calls == [804, 804]
        assert async_worker._stage3_draining_cancelled_loads == {}
        assert async_worker.get_block_ids_with_load_errors() == {6}

    def test_raised_cancel_keeps_load_parked_until_cancel_succeeds(self, monkeypatch):
        """A raised cancel keeps the load parked across the initial cancel
        and retry polls, logging once per request until cancel succeeds."""
        monkeypatch.setitem(vars(tpu_envs), "TPU_KV_RESHARD_TRANSPORT", "raiden")
        monkeypatch.setattr(f"{_MOD}.dist_utils.get_raiden_inline_load", lambda: False)
        worker, engine = self._seeded_decode_worker(
            dst_req_id="dst-settled-err",
            src_req_id="src-settled-err",
            uuid=805,
            blocks=[7],
        )

        def _flaky_cancel(uuid):
            engine.cancel_calls.append(int(uuid))
            if len(engine.cancel_calls) <= 2:
                raise RuntimeError("transient cancel failure")
            return True

        engine.cancel = _flaky_cancel
        worker._stage3_controller_accepted.add("dst-settled-err")
        worker._stage3_receive_waits["dst-settled-err"] = _Stage3ReceiveWait(
            0.0, uncertain=True
        )

        # Poll 1 (_cancel_or_drain_stage3_load): cancel raises -> logs once and
        # stays parked.
        with patch(f"{_MOD}.logger.error") as err_log:
            assert worker.get_finished() == (set(), set())
            assert engine.cancel_calls == [805]
            assert err_log.call_count == 1
            assert "Stage-3 cancel %s failed" in err_log.call_args.args[0]
            assert err_log.call_args.args[1] == "receive"
            assert worker._stage3_draining_cancelled_loads == {"dst-settled-err": 805}
            assert "dst-settled-err" in worker._stage3_cancel_receive_error_logged
            assert worker.get_block_ids_with_load_errors() == set()

            # Poll 2 (_poll_finished retry): cancel raises again -> still parked
            # without logging a duplicate error.
            assert worker.get_finished() == (set(), set())
            assert engine.cancel_calls == [805, 805]
            assert err_log.call_count == 1
            assert worker._stage3_draining_cancelled_loads == {"dst-settled-err": 805}
            assert worker.get_block_ids_with_load_errors() == set()

            # Poll 3: cancel succeeds -> settles, reports failed blocks,
            # and clears the log-once tracker.
            assert worker.get_finished() == (set(), {"dst-settled-err"})
        assert engine.cancel_calls == [805, 805, 805]
        assert worker._stage3_draining_cancelled_loads == {}
        assert worker._stage3_cancel_receive_error_logged == set()
        assert worker.get_block_ids_with_load_errors() == {7}


class TestStage3HandoffAlign:
    @pytest.mark.parametrize(
        "key,value",
        [
            ("destination_hash_block_size", -1),
            ("destination_num_hash_lookahead_tokens", -1),
            ("destination_drop_eagle_block", "false"),
        ],
    )
    def test_invalid_destination_config_fails_at_startup(self, key, value):
        cfg = _make_vllm_config(is_producer=True)
        cfg.kv_transfer_config.kv_connector_extra_config = {key: value}
        with pytest.raises(ValueError, match=key):
            TPURaidenConnectorScheduler(cfg)

    @pytest.mark.parametrize(
        "length,unit,drop,lookahead,keep",
        [
            (33, 16, False, 0, 32),
            (40, 16, False, 0, 32),
            (40, 16, True, 0, 16),
            (33, 16, False, 2, 16),
            (16, 16, False, 0, 15),
            (10, 16, False, 0, 9),
            (31, 16, True, 0, 30),
            (64, 16, False, 0, 48),
            (48, 32, False, 0, 32),
            (32, 0, False, 0, 31),
        ],
    )
    def test_mamba_truncation_aligns_and_refreshes_block_hashes(
        self, monkeypatch, raiden_pd_env, length, unit, drop, lookahead, keep
    ):
        from vllm.sampling_params import SamplingParams
        from vllm.utils.hashing import sha256
        from vllm.v1.core import kv_cache_utils
        from vllm.v1.request import Request

        monkeypatch.setattr(kv_cache_utils, "NONE_HASH", None, raising=False)
        kv_cache_utils.init_none_hash(sha256)
        cfg = _make_vllm_config(is_producer=True, block_size=8)
        cfg.num_hash_lookahead_tokens = 1 if unit == 32 else 0
        cfg.kv_transfer_config.kv_connector_extra_config = {
            "destination_hash_block_size": unit,
            "destination_drop_eagle_block": drop,
            "destination_num_hash_lookahead_tokens": lookahead,
        }
        cache = _make_stage3_hybrid_kv_cache_config()
        cache.hash_block_size = 16
        producer = TPURaidenConnector(cfg, KVConnectorRole.SCHEDULER, cache)
        hasher = kv_cache_utils.get_request_block_hasher(
            16, sha256, cfg.num_hash_lookahead_tokens
        )
        tokens = [3 * i + 7 for i in range(length)]

        def make_request(ids):
            return Request(
                request_id="req-align",
                prompt_token_ids=ids,
                sampling_params=SamplingParams(max_tokens=1),
                pooling_params=None,
                block_hasher=hasher,
            )

        req = make_request(tokens.copy())
        producer.on_new_request(req)
        assert req.num_prompt_tokens == keep
        assert req.prompt_token_ids == req._all_token_ids == tokens[:keep]
        assert req.kv_transfer_params["_p_side_next_prompt_token_id"] == tokens[keep]
        assert req.block_hashes == make_request(tokens[:keep]).block_hashes

    @pytest.mark.parametrize(
        "offset,expected", [(20, 32), (25, 32), (26, 39), (32, 39), (None, 39)]
    )
    def test_alignment_preserves_mm_items_and_skips_window_only(self, offset, expected):
        cfg = _make_vllm_config(is_producer=True)
        cfg.kv_transfer_config.kv_connector_extra_config = {
            "destination_hash_block_size": 16
        }
        producer = TPURaidenConnectorScheduler(cfg, hash_block_size=16)
        producer._stage3_transfer_groups = (
            _Stage3TransferGroup(cache_group_index=0, page_tokens=16, window_tokens=64),
        )
        producer._stage3_mamba_group_indices = [] if offset is None else [1]
        req = SimpleNamespace(
            request_id="req-window",
            prompt_token_ids=list(range(40)),
            _all_token_ids=list(range(40)),
            num_prompt_tokens=40,
            kv_transfer_params=None,
            truncate_block_hashes=MagicMock(),
            mm_features=[]
            if offset is None
            else [
                SimpleNamespace(mm_position=SimpleNamespace(offset=offset, length=7))
            ],
        )
        producer.on_new_request(req)
        assert req.num_prompt_tokens == expected
        assert req.kv_transfer_params["_p_side_next_prompt_token_id"] == expected


def test_release_only_supersedes_parked_destination_wait():
    worker = _make_raiden_worker(is_producer=False)
    worker._raiden_transfer_engine = _FakeRaidenEngine()
    worker._raiden_controller_facade = _FakeRaidenControllerFacade()
    worker._raiden_controller_address = "decode:27000"
    worker._raiden_work_unit = SimpleNamespace()
    worker._stage3_reserve_destination = lambda dest, meta, tp_group: False
    parked_meta = LoadMeta(
        uuid=55,
        source_req_id="src-1",
        local_block_ids=[1],
        num_tokens=16,
        src_controller_address="prefill:27000",
        src_job_name="prefill",
        src_engine_id="p0",
        src_data_replica_idx=0,
        src_parallelism=1,
    )
    first_meta = TPUConnectorMetadata()
    first_meta.reqs_to_load["dst-1"] = parked_meta
    worker._submit_stage3_loads(first_meta, worker._raiden_transfer_engine)
    assert "dst-1" in worker._stage3_destination_waits
    assert "dst-1" in worker._stage3_submitted_load_metas
    assert "dst-1" not in worker._stage3_submitted_loads

    released = []

    def _fake_release(dest, meta, synchronous=False):
        released.append((dest, meta.uuid))
        if meta.report_completion:
            worker._done_recving.add(dest)

    worker._stage3_release_producer_registration = _fake_release
    settled = []
    worker._stage3_finish_destination = lambda req_id, ok: settled.append((req_id, ok))
    meta = TPUConnectorMetadata()
    meta.reqs_to_load["dst-1"] = dataclasses.replace(
        parked_meta, release_only=True, report_completion=True
    )
    worker._submit_stage3_loads(meta, worker._raiden_transfer_engine)
    assert "dst-1" not in worker._stage3_destination_waits
    assert released == [("dst-1", 55)]

    _, done_recving = worker.get_finished(set())
    assert done_recving == {"dst-1"}
    assert settled == [("dst-1", False)]


@pytest.mark.parametrize("mode", ["glm", "dsv4"])
def test_unified_stage3_registration_handles_release_for_row_spans_and_dsv4(mode):
    """GLM row-span and DSv4 paths share _register_stage3_request_blocks's
    release and stale-tracking cleanup."""
    facade = _FakeRaidenControllerFacade()
    with contextlib.ExitStack() as env:
        if mode == "glm":
            worker = _glm_dcp_worker()
            worker._stage3_row_geometry = {
                "mla.nope": (256 * 512, 512),
                "mla.rope": (64 * 512, 512),
                "dsa.idx": (64 * 1024, 1024),
            }
            send_meta = SendMeta(
                uuid=701,
                local_block_ids=[40, 7, 19],
                num_tokens=9999,
                expiration_time=1e20,
            )
            env.enter_context(
                patch(f"{_MOD}.tpu_envs.TPU_USE_RAIDEN_KV_CACHE_MANAGER", True)
            )
            env.enter_context(
                patch(f"{_MOD}._use_raiden_glm_admission", return_value=True)
            )
            env.enter_context(
                patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_TRANSFER_PARALLELISM", 16)
            )
            env.enter_context(patch(f"{_MOD}._raiden_dst_shards", return_value=16))
        else:
            worker = _make_raiden_worker(
                tp_rank=0, tp_size=1, is_producer=True, dp_size=8, block_size=1024
            )
            plan, _ = _dsv4_worker_plan(worker)
            worker._stage3_dsv4_plan = plan
            send_meta = SendMeta(
                uuid=701,
                local_block_ids=[10],
                group_block_ids=[
                    [10],
                    [20],
                    [30, 31, 32, 33],
                    [0, 0, 0, 0, 0, 0, 0, 47],
                    [50],
                    [60],
                    [0, 0, 0, 73],
                ],
                num_tokens=1024,
                expiration_time=1e20,
            )
            env.enter_context(
                patch(f"{_MOD}.tpu_envs.TPU_USE_RAIDEN_KV_CACHE_MANAGER", True)
            )
            env.enter_context(patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_DSV4_ADMISSION", True))
            env.enter_context(
                patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_TRANSFER_PARALLELISM", 1)
            )

        worker._raiden_transfer_engine = _FakeRaidenEngine()
        worker._raiden_controller_facade = facade
        worker._raiden_controller_address = "localhost:27000"
        worker._raiden_work_unit = SimpleNamespace(job_name="prefill", rank=0)

        register = TPUConnectorMetadata(reqs_to_send={"req-u": send_meta})
        release = TPUConnectorMetadata(reqs_to_release={"req-u": 701})
        worker.process_send_load(register)
        assert "req-u" in worker._stage3_registered_sends
        worker._stage3_status_probe_next["req-u"] = 123.0
        worker._stage3_send_outcomes["req-u"] = "done"
        worker._stage3_draining_sends["req-u"] = "cancelled"
        worker._stage3_terminal_cleanup["req-u"] = True
        worker.process_send_load(release)

    assert "req-u" not in worker._stage3_registered_sends
    assert "req-u" not in worker._stage3_status_probe_next
    assert "req-u" not in worker._stage3_send_outcomes
    assert "req-u" not in worker._stage3_draining_sends
    assert "req-u" not in worker._stage3_terminal_cleanup
    assert facade.release_request_blocks_calls == [{"req_id": "req-u", "uuid": 701}]


class TestStage3TransferGroupsAndRegisterAhead:
    @pytest.mark.parametrize(
        "options",
        [
            {"request_state": True, "speculative_blocks": -1},
            {"positional_state": True},
            {"speculative_blocks": 1},
        ],
    )
    def test_invalid_state_layout(self, options):
        with pytest.raises(ValueError):
            _Stage3TransferGroup(0, 16, **options)

    def test_grouped_connector_roles(self, raiden_pd_env):
        class Worker(TPURaidenConnectorWorker):
            def __init__(self, config):
                pass

            @staticmethod
            def _uses_stage3_grouped_pages():
                return True

        class Connector(TPURaidenConnector):
            supports_stage3_grouped_prefix_loads = True

            @staticmethod
            def _raiden_worker_type():
                return Worker

            @staticmethod
            def _build_stage3_transfer_groups(config):
                return (
                    _Stage3TransferGroup(0, 16),
                    _Stage3TransferGroup(1, 16, request_state=True),
                )

        class NoPrefixConnector(Connector):
            supports_stage3_grouped_prefix_loads = False

        cfg = _make_vllm_config(is_producer=False, enable_prefix_caching=True)
        cache = _make_stage3_hybrid_kv_cache_config(fa_group_index=0)
        with patch(f"{_MOD}._prefix_aware_load_enabled", return_value=True):
            connector = Connector(cfg, KVConnectorRole.SCHEDULER, cache)
            no_prefix = NoPrefixConnector(cfg, KVConnectorRole.SCHEDULER, cache)
        with patch(f"{_MOD}._prefix_aware_load_enabled", return_value=False):
            disabled_prefix = Connector(cfg, KVConnectorRole.SCHEDULER, cache)

        scheduler = connector.connector_scheduler
        assert scheduler._stage3_mamba_group_indices == [2, 3]
        assert scheduler._stage3_grouped_prefix_loads
        assert not no_prefix.connector_scheduler._stage3_grouped_prefix_loads
        assert not disabled_prefix.connector_scheduler._stage3_grouped_prefix_loads
        assert isinstance(
            Connector(cfg, KVConnectorRole.WORKER, cache).connector_worker, Worker
        )

    @pytest.mark.parametrize("pcp,dcp,window", [(2, 1, None), (1, 2, None), (1, 1, 16)])
    def test_unsupported_state_layout_fails_at_startup(self, pcp, dcp, window):
        cfg = _make_vllm_config(is_producer=False, pcp_size=pcp)
        cfg.parallel_config.decode_context_parallel_size = dcp
        groups = (
            _Stage3TransferGroup(0, 16, window),
            _Stage3TransferGroup(1, 16, request_state=True),
        )
        with (
            patch(f"{_MOD}.validate_raiden_pd_config"),
            patch.object(
                TPURaidenConnector, "_build_stage3_transfer_groups", return_value=groups
            ),
            patch.object(
                TPURaidenConnectorWorker,
                "_uses_stage3_grouped_pages",
                return_value=True,
            ),
            pytest.raises(NotImplementedError, match="request state"),
        ):
            cache = _make_stage3_hybrid_kv_cache_config(fa_group_index=0)
            TPURaidenConnector(cfg, KVConnectorRole.SCHEDULER, cache)

    @pytest.mark.parametrize("is_producer", [True, False])
    @pytest.mark.parametrize(
        "role", [KVConnectorRole.SCHEDULER, KVConnectorRole.WORKER]
    )
    def test_grouped_plan_without_grouped_pages_fails_at_startup(
        self, is_producer, role
    ):
        cfg = _make_vllm_config(is_producer=is_producer)
        groups = (
            _Stage3TransferGroup(
                cache_group_index=0, page_tokens=16, request_state=True
            ),
        )
        cache = _make_stage3_hybrid_kv_cache_config(fa_group_index=0)
        with (
            patch(f"{_MOD}.validate_raiden_pd_config"),
            patch.object(
                TPURaidenConnector, "_build_stage3_transfer_groups", return_value=groups
            ),
            patch.object(
                TPURaidenConnectorWorker,
                "_uses_stage3_grouped_pages",
                return_value=False,
            ),
            pytest.raises(NotImplementedError, match="grouped pages"),
        ):
            TPURaidenConnector(cfg, role, cache)

    def test_transfer_group_page_count_and_transfer_pages(self):
        paged = _Stage3TransferGroup(cache_group_index=0, page_tokens=16)
        assert [paged.page_count(n) for n in (0, 1, 16, 17)] == [0, 1, 1, 2]
        assert paged.transfer_pages([10, 11], 17) == [10, 11]

        state = _Stage3TransferGroup(
            cache_group_index=1, page_tokens=16, request_state=True
        )
        assert [state.page_count(n) for n in (0, 1, 100)] == [0, 1, 1]
        assert state.transfer_pages([7], 17) == [7]

        spec_state = _Stage3TransferGroup(
            cache_group_index=1,
            page_tokens=16,
            request_state=True,
            speculative_blocks=2,
        )
        assert spec_state.transfer_pages([7, 8, 9], 17) == [7]
        assert spec_state.transfer_pages([7, 8], 17) is None

        pos_state = _Stage3TransferGroup(
            cache_group_index=1,
            page_tokens=16,
            request_state=True,
            positional_state=True,
            speculative_blocks=1,
        )
        assert pos_state.transfer_pages([1, 2, 3], 17) == [2]
        assert pos_state.transfer_pages([1, 2], 17) is None

    def test_register_ahead_maps_tables_by_cache_group_index(self):
        producer = _make_raiden_scheduler(is_producer=True, block_size=16)
        producer._stage3_transfer_groups = (
            _Stage3TransferGroup(cache_group_index=0, page_tokens=16),
            _Stage3TransferGroup(
                cache_group_index=2, page_tokens=16, request_state=True
            ),
        )
        req = SimpleNamespace(
            request_id="req-g",
            prompt_token_ids=list(range(17)),
            _all_token_ids=list(range(17)),
            num_prompt_tokens=17,
            max_tokens=1,
            resumable=False,
            kv_transfer_params=None,
            truncate_block_hashes=MagicMock(),
        )
        producer.on_new_request(req)
        producer._stage3_early_requests["req-g"] = req
        # Cache group 1 is not transferred; transfer groups select 0 and 2.
        sched_out = SimpleNamespace(
            preempted_req_ids=(),
            scheduled_new_reqs=[
                SimpleNamespace(
                    req_id="req-g",
                    block_ids=[[10, 11], [99], [20]],  # 11 is drafter lookahead.
                    num_computed_tokens=0,
                )
            ],
            scheduled_cached_reqs=SimpleNamespace(
                req_ids=[], new_block_ids=[], num_computed_tokens=[]
            ),
            num_scheduled_tokens={"req-g": 16},
        )
        with (
            patch(
                f"{_MOD}.tpu_envs.TPU_RAIDEN_CONTROLLER_ADDRESS",
                "prefill-controller.test:27000",
            ),
            patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_TRANSFER_PARALLELISM", 1),
        ):
            producer._stage3_register_ahead(sched_out)

        send = producer.reqs_to_send["req-g"]
        assert send.registered_ahead is True
        assert send.group_block_ids == [[10], [20]]

    @pytest.mark.parametrize("pp_size", [1, 2])
    def test_grouped_worker_register_ahead_release_replace_and_dsv4_conflict(
        self, pp_size
    ):
        worker = _make_raiden_worker(
            tp_rank=0,
            tp_size=1,
            pp_size=pp_size,
            is_producer=True,
            dp_size=8,
            block_size=1024,
        )
        plan, _ = _dsv4_worker_plan(worker)
        worker._stage3_dsv4_plan = plan
        facade = _FakeRaidenControllerFacade()
        worker._raiden_transfer_engine = _FakeRaidenEngine()
        worker._raiden_controller_facade = facade
        worker._raiden_controller_address = "prefill-controller.test:27000"
        worker._raiden_work_unit = SimpleNamespace(
            job_name="prefill",
            job_replica_id="producer-engine-rank0",
            data_name="kv.dsv4",
            data_replica_idx=0,
        )
        group_ids = [
            [10],
            [20],
            [30, 31, 32, 33],
            [0, 0, 0, 0, 0, 0, 0, 47],
            [50],
            [60],
            [0, 0, 0, 73],
        ]

        def _send(uuid: int, *, ahead: bool) -> SendMeta:
            return SendMeta(
                uuid=uuid,
                local_block_ids=[10],
                group_block_ids=group_ids,
                num_tokens=1024,
                expiration_time=1e20,
                registered_ahead=ahead,
            )

        with (
            patch(
                f"{_MOD}.tpu_envs.TPU_USE_RAIDEN_KV_CACHE_MANAGER", True, create=True
            ),
            patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_DSV4_ADMISSION", True, create=True),
            patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_TRANSFER_PARALLELISM", 1, create=True),
            patch(
                "vllm.distributed.parallel_state.get_pp_group",
                return_value=SimpleNamespace(rank_in_group=0),
            ),
        ):
            with patch.object(
                worker, "_stage3_grouped_spans", return_value=(((10,),), [])
            ):
                worker._raiden_transfer_engine.poll_results = []
                empty = TPUConnectorMetadata()
                empty.reqs_to_send["empty"] = _send(98, ahead=True)
                worker.process_send_load(empty)
                assert worker.get_finished() == (set(), set())
                empty.reqs_to_send["empty"] = _send(99, ahead=False)
                worker.process_send_load(empty)
                assert ("empty", 98) in [
                    (c["req_id"], c["uuid"])
                    for c in facade.release_request_blocks_calls
                ]
                assert worker.get_finished({"empty"}) == ({"empty"}, set())
                assert worker.get_finished() == (set(), set())

            # 1. Ahead registration starts finish_pending with infinite TTL.
            meta_ahead = TPUConnectorMetadata()
            meta_ahead.reqs_to_send["r-ahead"] = _send(101, ahead=True)
            worker.process_send_load(meta_ahead)
            reg = worker._stage3_registered_sends["r-ahead"]
            assert reg.finish_pending and reg.registered_ahead
            assert reg.expiration_time == float("inf")

            # 2. Finish replacement retires the ahead uuid even after
            # finish_pending was cleared, and clears stale outcome/cleanup state.
            worker._stage3_registered_sends["r-ahead"] = dataclasses.replace(
                reg, finish_pending=False
            )
            worker._stage3_send_outcomes["r-ahead"] = "done"
            worker._stage3_draining_sends["r-ahead"] = "cancelled"
            worker._stage3_terminal_cleanup["r-ahead"] = True
            meta_replace = TPUConnectorMetadata()
            meta_replace.reqs_to_send["r-ahead"] = _send(102, ahead=False)
            worker.process_send_load(meta_replace)
            reg_final = worker._stage3_registered_sends["r-ahead"]
            assert reg_final.uuid == 102
            assert reg_final.registered_ahead is False
            assert reg_final.finish_pending is False
            assert reg_final.expiration_time == 1e20
            assert "r-ahead" not in worker._stage3_send_outcomes
            assert "r-ahead" not in worker._stage3_draining_sends
            assert "r-ahead" not in worker._stage3_terminal_cleanup
            assert ("r-ahead", 101) in [
                (c["req_id"], c["uuid"]) for c in facade.release_request_blocks_calls
            ]

            # 3. Non-ahead duplicate with different uuid or modified secondary
            # group page still raises (even in pipeline mode) without releasing 102.
            meta_conflict = TPUConnectorMetadata()
            meta_conflict.reqs_to_send["r-ahead"] = _send(103, ahead=False)
            with pytest.raises(ValueError, match="Conflicting duplicate"):
                worker.process_send_load(meta_conflict)
            alt_groups = [list(g) for g in group_ids]
            alt_groups[1] = [21]
            meta_grp_conflict = TPUConnectorMetadata()
            meta_grp_conflict.reqs_to_send["r-ahead"] = SendMeta(
                uuid=102,
                local_block_ids=[10],
                group_block_ids=alt_groups,
                num_tokens=1024,
                expiration_time=1e20,
                registered_ahead=False,
            )
            with pytest.raises(ValueError, match="Conflicting duplicate"):
                worker.process_send_load(meta_grp_conflict)
            assert ("r-ahead", 102) not in [
                (c["req_id"], c["uuid"]) for c in facade.release_request_blocks_calls
            ]
            if pp_size > 1:
                # A non-DSv4 grouped pipeline subclass starts finish_pending,
                # yet non-ahead conflicting duplicates still raise.
                with (
                    patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_DSV4_ADMISSION", False),
                    patch.object(
                        worker, "_uses_stage3_grouped_pages", return_value=True
                    ),
                ):
                    meta_pp = TPUConnectorMetadata()
                    meta_pp.reqs_to_send["r-pp"] = _send(105, ahead=False)
                    worker.process_send_load(meta_pp)
                    reg_pp = worker._stage3_registered_sends["r-pp"]
                    assert reg_pp.finish_pending and not reg_pp.registered_ahead
                    meta_pp_conflict = TPUConnectorMetadata()
                    meta_pp_conflict.reqs_to_send["r-pp"] = _send(106, ahead=False)
                    with pytest.raises(ValueError, match="Conflicting duplicate"):
                        worker.process_send_load(meta_pp_conflict)

            # 4. reqs_to_release retires a matching registration and clears stale
            # outcome/cleanup bookkeeping.
            worker._stage3_send_outcomes["r-ahead"] = "done"
            worker._stage3_draining_sends["r-ahead"] = "cancelled"
            worker._stage3_terminal_cleanup["r-ahead"] = True
            meta_release = TPUConnectorMetadata()
            meta_release.reqs_to_release["r-ahead"] = 102
            worker.process_send_load(meta_release)
            assert "r-ahead" not in worker._stage3_registered_sends
            assert "r-ahead" not in worker._stage3_send_outcomes
            assert "r-ahead" not in worker._stage3_draining_sends
            assert "r-ahead" not in worker._stage3_terminal_cleanup
            assert ("r-ahead", 102) in [
                (c["req_id"], c["uuid"]) for c in facade.release_request_blocks_calls
            ]

            # 5. Terminal tombstone retains group_block_ids and rejects replay
            # with a modified secondary group page.
            meta_term = TPUConnectorMetadata()
            meta_term.reqs_to_send["r-term"] = _send(104, ahead=False)
            worker.process_send_load(meta_term)
            expected_term_groups = worker._stage3_registered_sends[
                "r-term"
            ].group_block_ids
            assert expected_term_groups
            worker._stage3_registered_sends["r-term"] = dataclasses.replace(
                worker._stage3_registered_sends["r-term"], finish_pending=False
            )
            worker._raiden_transfer_engine.poll_results = [(["r-term"], [], [])]
            assert worker.get_finished() == ({"r-term"}, set())
            assert "r-term" in worker._stage3_terminal_sends
            assert (
                worker._stage3_terminal_sends["r-term"].group_block_ids
                == expected_term_groups
            )
            meta_term_same = TPUConnectorMetadata()
            meta_term_same.reqs_to_send["r-term"] = _send(104, ahead=False)
            worker.process_send_load(meta_term_same)
            assert "r-term" not in worker._stage3_registered_sends
            meta_term_alt = TPUConnectorMetadata()
            meta_term_alt.reqs_to_send["r-term"] = SendMeta(
                uuid=104,
                local_block_ids=[10],
                group_block_ids=alt_groups,
                num_tokens=1024,
                expiration_time=1e20,
                registered_ahead=False,
            )
            with pytest.raises(ValueError, match="Conflicting replay after terminal"):
                worker.process_send_load(meta_term_alt)

    def test_grouped_prefix_load_records_only_suffix_local_block_ids(self):
        consumer = _make_raiden_scheduler(
            is_producer=False, block_size=16, enable_prefix_caching=True
        )
        consumer._stage3_grouped_prefix_loads = True
        consumer._stage3_transfer_groups = (
            _Stage3TransferGroup(cache_group_index=0, page_tokens=16),
            _Stage3TransferGroup(
                cache_group_index=1, page_tokens=16, request_state=True
            ),
        )
        req = MagicMock()
        req.request_id = "grp-pfx"
        req.num_prompt_tokens = 32
        req.num_computed_tokens = 0
        req.prompt_token_ids = list(range(32))
        req.kv_transfer_params = {
            "req_id": "grp-pfx-src",
            "uuid": 501,
            "num_tokens": 32,
            "src_controller_address": "prefill-controller.test:27000",
            "src_job_name": "prefill",
            "src_engine_id": "producer-engine",
            "src_data_replica_idx": 0,
            "src_parallelism": 1,
            "dst_tp_size": 1,
            "dst_dcp_size": 1,
        }
        blocks = MagicMock()
        blocks.get_block_ids.return_value = ([10, 11], [20])

        consumer.update_state_after_alloc(req, blocks, 16)
        load = consumer.reqs_to_load["grp-pfx"]
        assert load.skip_tokens == 16
        assert load.group_block_ids == [[10, 11], [20]]
        assert load.local_block_ids == [11]

        worker = _make_raiden_worker(
            tp_rank=0, tp_size=1, is_producer=False, block_size=16
        )
        worker._record_stage3_load_failure("grp-pfx", load.local_block_ids)
        assert worker.get_block_ids_with_load_errors() == {11}

    def test_grouped_prefix_fail_only_preserves_shared_prefix_blocks(self):
        def _make_req(req_id: str, *, dcp_size: int = 1) -> MagicMock:
            req = MagicMock()
            req.request_id = req_id
            req.num_prompt_tokens = 32
            req.num_computed_tokens = 0
            req.prompt_token_ids = list(range(32))
            req.kv_transfer_params = {
                "req_id": f"{req_id}-src",
                "uuid": 503,
                "num_tokens": 32,
                "src_controller_address": "prefill-controller.test:27000",
                "src_job_name": "prefill",
                "src_engine_id": "producer-engine",
                "src_data_replica_idx": 0,
                "src_parallelism": 1,
                "dst_tp_size": 1,
                "dst_dcp_size": dcp_size,
            }
            return req

        # Case 1: Secondary positional-state group is incomplete.
        consumer1 = _make_raiden_scheduler(
            is_producer=False, block_size=16, enable_prefix_caching=True
        )
        consumer1._stage3_grouped_prefix_loads = True
        consumer1._stage3_transfer_groups = (
            _Stage3TransferGroup(cache_group_index=0, page_tokens=16),
            _Stage3TransferGroup(
                cache_group_index=1,
                page_tokens=16,
                request_state=True,
                positional_state=True,
            ),
        )
        blocks1 = MagicMock()
        blocks1.get_block_ids.return_value = ([10, 11], [20])
        consumer1.update_state_after_alloc(_make_req("grp-fail-pos"), blocks1, 16)
        fail1 = consumer1.reqs_to_load["grp-fail-pos"]
        assert fail1.fail_only is True
        assert fail1.local_block_ids == [11]

        short = _make_req("short-primary")
        short.num_prompt_tokens = 48
        short.prompt_token_ids = list(range(48))
        short.kv_transfer_params["num_tokens"] = 48
        blocks1.get_block_ids.return_value = ([10, 11], [20, 21, 22])
        consumer1.update_state_after_alloc(short, blocks1, 32)
        failed = consumer1.reqs_to_load["short-primary"]
        assert failed.fail_only and failed.local_block_ids == [11]

        # Case 2: Secondary token group page boundary is misaligned (skip=16 vs 32).
        consumer2 = _make_raiden_scheduler(
            is_producer=False, block_size=16, enable_prefix_caching=True
        )
        consumer2._stage3_grouped_prefix_loads = True
        consumer2._stage3_transfer_groups = (
            _Stage3TransferGroup(cache_group_index=0, page_tokens=16),
            _Stage3TransferGroup(cache_group_index=1, page_tokens=32),
        )
        blocks2 = MagicMock()
        blocks2.get_block_ids.return_value = ([10, 11], [30])
        consumer2.update_state_after_alloc(_make_req("grp-fail-align"), blocks2, 16)
        fail2 = consumer2.reqs_to_load["grp-fail-align"]
        assert fail2.fail_only is True
        assert fail2.local_block_ids == [11]

        # Case 3: Request-state partial prefix hit with grouped_prefix disabled
        # still excludes shared local prefix blocks from load-error reporting.
        consumer3 = _make_raiden_scheduler(
            is_producer=False, block_size=16, enable_prefix_caching=True
        )
        consumer3._stage3_grouped_prefix_loads = False
        consumer3._stage3_transfer_groups = (
            _Stage3TransferGroup(cache_group_index=0, page_tokens=16),
            _Stage3TransferGroup(
                cache_group_index=1, page_tokens=16, request_state=True
            ),
        )
        blocks3 = MagicMock()
        blocks3.get_block_ids.return_value = ([10, 11], [20])
        consumer3.update_state_after_alloc(_make_req("grp-fail-no-pfx"), blocks3, 16)
        fail3 = consumer3.reqs_to_load["grp-fail-no-pfx"]
        assert fail3.fail_only is True
        assert fail3.local_block_ids == [11]

        # Case 4: Grouped prefix load with DCP > 1 fails closed while preserving
        # shared prefix blocks.
        consumer4 = _make_raiden_scheduler(
            is_producer=False, block_size=8, enable_prefix_caching=True
        )
        consumer4.vllm_config.parallel_config.decode_context_parallel_size = 2
        consumer4._stage3_grouped_prefix_loads = True
        consumer4._stage3_transfer_groups = (
            _Stage3TransferGroup(cache_group_index=0, page_tokens=8),
            _Stage3TransferGroup(cache_group_index=1, page_tokens=8),
        )
        req4 = _make_req("grp-fail-dcp", dcp_size=2)
        req4.num_prompt_tokens = 64
        req4.prompt_token_ids = list(range(64))
        req4.kv_transfer_params["num_tokens"] = 64
        blocks4 = MagicMock()
        blocks4.get_block_ids.return_value = ([10, 11, 12, 13], [20, 21, 22, 23])
        with patch(f"{_MOD}.logger") as mock_logger:
            consumer4.update_state_after_alloc(req4, blocks4, 32)
        fail4 = consumer4.reqs_to_load["grp-fail-dcp"]
        assert fail4.fail_only is True
        assert fail4.local_block_ids == [12, 13]
        assert any(
            "DCP=1" in str(arg)
            for call in mock_logger.error.call_args_list
            for arg in call.args
        )

    def test_grouped_load_wire_args_uses_custom_destination_pages_and_dst_skip_bytes(
        self,
    ):
        class CustomGroupedWorker(TPURaidenConnectorWorker):
            @staticmethod
            def _uses_stage3_grouped_pages() -> bool:
                return True

            def _stage3_grouped_destination_pages(
                self, req_meta: LoadMeta, num_tokens: int
            ) -> tuple[list[str], list[int], list[int]]:
                assert req_meta.group_block_ids is not None
                del num_tokens
                return (
                    ["attn.g0", "state.g1"],
                    req_meta.group_block_ids[0][1:] + req_meta.group_block_ids[1],
                    [1, 1],
                )

            def _stage3_dst_skip_bytes(
                self, req_meta: Any, skip_tokens: int, num_tags: int, fa_tag_count: int
            ) -> list[int]:
                del req_meta, num_tags, fa_tag_count
                return [skip_tokens * 64, 0]

        cfg = _make_vllm_config(is_producer=False, block_size=16, tp_size=1)
        with (
            patch(f"{_MOD}.get_tensor_model_parallel_rank", return_value=0),
            patch(f"{_MOD}.get_tensor_model_parallel_world_size", return_value=1),
            patch(f"{_MOD}.dist_utils.get_kv_transfer_port", return_value=9100),
        ):
            worker = CustomGroupedWorker(cfg)
        load_meta = LoadMeta(
            uuid=702,
            source_req_id="src-custom",
            local_block_ids=[11],
            group_block_ids=[[10, 11], [20]],
            num_tokens=32,
            skip_tokens=16,
            src_controller_address="prefill-controller.test:27000",
            src_job_name="prefill",
            src_engine_id="producer-engine",
            src_data_replica_idx=0,
            src_parallelism=1,
        )
        tags, dst_blocks, dst_counts, clip_kwargs, skip_tokens, fa_skip_bytes = (
            worker._stage3_load_wire_args(load_meta, [11], 32)
        )
        assert tags == ["attn.g0", "state.g1"]
        assert dst_blocks == [11, 20]
        assert dst_counts == [1, 1]
        assert skip_tokens == 16
        assert fa_skip_bytes == 1024
        assert clip_kwargs == {"dst_skip_bytes": [1024, 0]}

    def test_single_request_state_group_consumer_matches_producer(self):
        consumer = _make_raiden_scheduler(is_producer=False, block_size=16)
        consumer._stage3_transfer_groups = (
            _Stage3TransferGroup(
                cache_group_index=0, page_tokens=16, request_state=True
            ),
        )
        req = MagicMock()
        req.request_id = "single-state"
        req.num_prompt_tokens = 32
        req.num_computed_tokens = 0
        req.prompt_token_ids = list(range(32))
        req.kv_transfer_params = {
            "req_id": "single-state-src",
            "uuid": 502,
            "num_tokens": 32,
            "src_controller_address": "prefill-controller.test:27000",
            "src_job_name": "prefill",
            "src_engine_id": "producer-engine",
            "src_data_replica_idx": 0,
            "src_parallelism": 1,
            "dst_tp_size": 1,
            "dst_dcp_size": 1,
        }
        blocks = MagicMock()
        blocks.get_block_ids.return_value = ([20],)

        consumer.update_state_after_alloc(req, blocks, 32)
        load = consumer.reqs_to_load["single-state"]
        assert load.local_block_ids == [20]
        assert load.group_block_ids == [[20]]

        # Producer single request-state group matches via request_finished_all_groups.
        producer = _make_raiden_scheduler(is_producer=True, block_size=16)
        producer._stage3_transfer_groups = (
            _Stage3TransferGroup(
                cache_group_index=0, page_tokens=16, request_state=True
            ),
        )
        conn = object.__new__(TPURaidenConnector)
        conn.connector_scheduler = producer
        conn._stage3_transfer_groups = producer._stage3_transfer_groups
        conn._stage3_fa_group_index = 0
        conn._stage3_mamba_group_indices = ()
        prod_req = SimpleNamespace(
            request_id="single-state-prod",
            status=RequestStatus.FINISHED_LENGTH_CAPPED,
            prompt_token_ids=list(range(32)),
            _all_token_ids=list(range(32)),
            num_prompt_tokens=32,
            num_computed_tokens=31,
            max_tokens=1,
            resumable=False,
            kv_transfer_params=None,
        )
        with (
            patch(
                f"{_MOD}.tpu_envs.TPU_RAIDEN_CONTROLLER_ADDRESS",
                "prefill-controller.test:27000",
            ),
            patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_TRANSFER_PARALLELISM", 1),
        ):
            delay, params = conn.request_finished_all_groups(prod_req, ([20],))
        assert delay is True
        assert params is not None
        assert producer.reqs_to_send["single-state-prod"].group_block_ids == [[20]]

    def test_grouped_scheduler_ahead_replace_and_duplicate_finish_conflict(self):
        producer = _make_raiden_scheduler(is_producer=True, block_size=16)
        producer._stage3_transfer_groups = (
            _Stage3TransferGroup(cache_group_index=0, page_tokens=16),
            _Stage3TransferGroup(
                cache_group_index=1, page_tokens=16, request_state=True
            ),
        )
        req = SimpleNamespace(
            request_id="req-grp-sched",
            status=RequestStatus.FINISHED_LENGTH_CAPPED,
            prompt_token_ids=list(range(17)),
            _all_token_ids=list(range(17)),
            num_prompt_tokens=17,
            num_computed_tokens=16,
            max_tokens=1,
            resumable=False,
            kv_transfer_params=None,
            truncate_block_hashes=MagicMock(),
        )
        producer.on_new_request(req)
        producer._stage3_early_requests["req-grp-sched"] = req
        sched_out = SimpleNamespace(
            preempted_req_ids=(),
            scheduled_new_reqs=[
                SimpleNamespace(
                    req_id="req-grp-sched",
                    block_ids=[[10], [20]],
                    num_computed_tokens=0,
                )
            ],
            scheduled_cached_reqs=SimpleNamespace(
                req_ids=[], new_block_ids=[], num_computed_tokens=[]
            ),
            num_scheduled_tokens={"req-grp-sched": 16},
        )
        with (
            patch(
                f"{_MOD}.tpu_envs.TPU_RAIDEN_CONTROLLER_ADDRESS",
                "prefill-controller.test:27000",
            ),
            patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_TRANSFER_PARALLELISM", 1),
        ):
            producer._stage3_register_ahead(sched_out)
            ahead_uuid = producer.reqs_to_send["req-grp-sched"].uuid

            # Finish with changed secondary group page mints a fresh UUID and
            # queues the ahead UUID in reqs_to_release.
            delay1, params1 = producer.request_finished(
                req, [10], group_block_ids=[[10], [21]]
            )
            assert delay1 is True and params1 is not None
            finish_uuid = params1["uuid"]
            assert finish_uuid != ahead_uuid
            assert producer.reqs_to_release["req-grp-sched"] == ahead_uuid

            # Conflicting duplicate non-ahead finish keeps first registration
            # (logs error, does not raise ValueError).
            delay2, params2 = producer.request_finished(
                req, [10], group_block_ids=[[10], [22]]
            )
            assert delay2 is True and params2 is not None
            assert params2["uuid"] == finish_uuid

    def test_grouped_consumer_load_meta_copy_and_conflict_replay(self):
        worker = _make_raiden_worker(
            tp_rank=0, tp_size=1, is_producer=False, dp_size=8, block_size=1024
        )
        plan, _ = _dsv4_worker_plan(worker)
        worker._stage3_dsv4_plan = plan
        worker._raiden_transfer_engine = _FakeRaidenEngine()
        worker._raiden_controller_facade = _FakeRaidenControllerFacade()
        worker._raiden_controller_address = "consumer-controller.test:28000"
        worker._raiden_work_unit = SimpleNamespace(
            job_name="decode",
            job_replica_id="consumer-engine-rank0",
            data_name="kv.dsv4",
            data_replica_idx=0,
        )
        group_ids = [
            [10],
            [20],
            [30, 31, 32, 33],
            [0, 0, 0, 0, 0, 0, 0, 47],
            [50],
            [60],
            [0, 0, 0, 73],
        ]
        load_meta = LoadMeta(
            uuid=701,
            source_req_id="src-grp",
            local_block_ids=[10],
            group_block_ids=[list(g) for g in group_ids],
            num_tokens=1024,
            src_controller_address="prefill-controller.test:27000",
            src_job_name="prefill",
            src_engine_id="producer-engine",
            src_data_replica_idx=0,
            src_parallelism=1,
        )
        meta1 = TPUConnectorMetadata()
        meta1.reqs_to_load["dst-grp"] = load_meta
        with (
            patch(
                f"{_MOD}.tpu_envs.TPU_USE_RAIDEN_KV_CACHE_MANAGER", True, create=True
            ),
            patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_DSV4_ADMISSION", True, create=True),
            patch(f"{_MOD}.dist_utils.get_raiden_inline_load", return_value=False),
            patch.object(worker, "_dispatch_stage3_load_submit"),
        ):
            worker.process_send_load(meta1)
            # Mutating original LoadMeta must not affect the stored copy.
            load_meta.group_block_ids[0][0] = 999
            saved = worker._stage3_submitted_load_metas["dst-grp"]
            assert saved.group_block_ids[0] == [10]

            # Equal replay is a no-op.
            meta_same = TPUConnectorMetadata()
            meta_same.reqs_to_load["dst-grp"] = dataclasses.replace(
                load_meta, group_block_ids=[list(g) for g in group_ids]
            )
            worker.process_send_load(meta_same)

            # Conflicting group_block_ids replay raises ValueError.
            alt_groups = [list(g) for g in group_ids]
            alt_groups[1] = [21]
            meta_diff = TPUConnectorMetadata()
            meta_diff.reqs_to_load["dst-grp"] = dataclasses.replace(
                load_meta, group_block_ids=alt_groups
            )
            with pytest.raises(
                ValueError, match="Conflicting grouped Stage-3 load replay"
            ):
                worker.process_send_load(meta_diff)

    @pytest.mark.parametrize(
        ("computed_tokens", "group_block_ids", "expected_log"),
        [
            (33, [[10, 11], [20]], "committed prefix"),
            (32, None, "committed prefix"),
            (32, [[10, 0], [20]], "complete valid pages"),
            (32, [[10, 10], [20]], "complete valid pages"),
            (32, [[10, 11], [True]], "complete valid pages"),
            (32, [[10], [20]], "complete valid pages"),
        ],
    )
    def test_request_state_producer_rejects_mismatched_prefix_and_invalid_pages(
        self, computed_tokens, group_block_ids, expected_log
    ):
        producer = _make_raiden_scheduler(is_producer=True, block_size=16)
        producer._stage3_transfer_groups = (
            _Stage3TransferGroup(cache_group_index=0, page_tokens=16),
            _Stage3TransferGroup(
                cache_group_index=1, page_tokens=16, request_state=True
            ),
        )
        req = SimpleNamespace(
            request_id="req-state-bad",
            status=RequestStatus.FINISHED_LENGTH_CAPPED,
            prompt_token_ids=list(range(33)),
            _all_token_ids=list(range(33)),
            num_prompt_tokens=33,
            num_computed_tokens=computed_tokens,
            max_tokens=1,
            resumable=False,
            kv_transfer_params=None,
        )
        primary_blocks = group_block_ids[0] if group_block_ids else [10, 11]
        with (
            patch(
                f"{_MOD}.tpu_envs.TPU_RAIDEN_CONTROLLER_ADDRESS",
                "prefill-controller.test:27000",
            ),
            patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_TRANSFER_PARALLELISM", 1),
            patch(f"{_MOD}.logger") as mock_logger,
        ):
            delay, params = producer.request_finished(
                req, primary_blocks, group_block_ids=group_block_ids
            )
        assert delay is False
        assert not params
        assert "req-state-bad" not in producer.reqs_to_send
        assert any(
            expected_log in str(arg)
            for call in mock_logger.error.call_args_list
            for arg in call.args
        )

    @pytest.mark.parametrize(
        "block_groups",
        [
            ([10, 0], [20]),
            ([10, 10], [20]),
            ([10, 11], [0]),
            ([10, 11], [True]),
        ],
    )
    def test_request_state_consumer_rejects_invalid_page_ids(self, block_groups):
        consumer = _make_raiden_scheduler(is_producer=False, block_size=16)
        consumer._stage3_transfer_groups = (
            _Stage3TransferGroup(cache_group_index=0, page_tokens=16),
            _Stage3TransferGroup(
                cache_group_index=1, page_tokens=16, request_state=True
            ),
        )
        req = MagicMock()
        req.request_id = "dst-state-bad"
        req.num_prompt_tokens = 32
        req.num_computed_tokens = 0
        req.prompt_token_ids = list(range(32))
        req.kv_transfer_params = {
            "req_id": "src-state-bad",
            "uuid": 509,
            "num_tokens": 32,
            "src_controller_address": "prefill-controller.test:27000",
            "src_job_name": "prefill",
            "src_engine_id": "producer-engine",
            "src_data_replica_idx": 0,
            "src_parallelism": 1,
            "dst_tp_size": 1,
            "dst_dcp_size": 1,
        }
        blocks = MagicMock()
        blocks.get_block_ids.return_value = block_groups
        with patch(f"{_MOD}.logger") as mock_logger:
            consumer.update_state_after_alloc(req, blocks, 32)
        load = consumer.reqs_to_load["dst-state-bad"]
        assert load.fail_only is True
        assert any(
            "invalid page IDs" in str(arg)
            for call in mock_logger.error.call_args_list
            for arg in call.args
        )
