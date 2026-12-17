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
"""Tests for physical-device ordering of multi-host DCP groups."""

from __future__ import annotations

import contextlib
import os
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from tests.log_capture import captured_records
from vllm_torchtpu.additional_config_flags import DCP_TOPOLOGY_ORDER_KEY
from vllm_torchtpu.distributed import dcp_rank_order as order_mod
from vllm_torchtpu.distributed import mesh_utils, pcp_rank_order


@pytest.fixture(autouse=True)
def _isolate_device_ids_by_order(monkeypatch):
    monkeypatch.setattr(order_mod, "_DEVICE_IDS_BY_ORDER", {})


def _parallel_config(
    *,
    tp: int = 32,
    dcp: int = 8,
    pp: int = 1,
    pcp: int = 1,
    enable_eplb: bool = False,
    enable_elastic_ep: bool = False,
    world_size: int | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        tensor_parallel_size=tp,
        decode_context_parallel_size=dcp,
        pipeline_parallel_size=pp,
        prefill_context_parallel_size=pcp,
        enable_eplb=enable_eplb,
        enable_elastic_ep=enable_elastic_ep,
        world_size=tp * pp if world_size is None else world_size,
        data_parallel_size=1,
    )


def _model_config(
    *,
    architecture: str = "Qwen3_5MoeForConditionalGeneration",
    architectures: list[str] | None = None,
    use_mla: bool = False,
    is_moe: bool = True,
) -> SimpleNamespace:
    return SimpleNamespace(
        architecture=architecture,
        architectures=[architecture] if architectures is None else architectures,
        use_mla=use_mla,
        is_moe=is_moe,
    )


def _scrambled_32_device_map() -> dict[int, int]:
    """Eight 4-device hosts ordered by arbitrary host IDs.

    Contiguous physical device blocks are 8-device groups: 0..7, 8..15, 16..23,
    24..31. Under default contiguous ranks [0..7], every DCP8 group pairs two
    hosts from different physical blocks (for example ranks 0..3 in block 0 and
    4..7 in block 2).
    """
    host_device_bases = [4, 20, 24, 0, 16, 8, 12, 28]
    return {
        host_idx * 4 + local: base + local
        for host_idx, base in enumerate(host_device_bases)
        for local in range(4)
    }


# --- build_device_ordered_dcp_groups ---------------------------------------


def test_groups_scrambled_hosts_into_single_block_dcp_groups():
    rank_to_device = _scrambled_32_device_map()

    got = order_mod.build_device_ordered_dcp_groups(rank_to_device, dcp_size=8)

    assert got is not None
    assert set(got) == {"tp", "dcp"}
    assert got["dcp"] == [
        [0, 1, 2, 3, 12, 13, 14, 15],
        [20, 21, 22, 23, 24, 25, 26, 27],
        [16, 17, 18, 19, 4, 5, 6, 7],
        [8, 9, 10, 11, 28, 29, 30, 31],
    ]
    assert got["tp"] == [[r for group in got["dcp"] for r in group]]

    # Every DCP group stays inside one contiguous 8-device physical block.
    for group in got["dcp"]:
        blocks = {rank_to_device[r] // 8 for r in group}
        assert len(blocks) == 1

    # Global rank 0 stays at tp_rank=0 and dcp_rank=0 (driver worker invariant).
    assert got["tp"][0][0] == 0
    assert got["dcp"][0][0] == 0

    # Every DCP group is a contiguous tp_rank slice so GQA KV heads stay aligned.
    tp_pos = {r: i for i, r in enumerate(got["tp"][0])}
    for group_idx, group in enumerate(got["dcp"]):
        assert [tp_pos[r] for r in group] == list(
            range(group_idx * 8, (group_idx + 1) * 8)
        )


def test_anchors_rank_zero_when_head_host_lands_on_non_zero_block():
    # Head host (ranks 0..3) sits in block 2 (devices 20..23), not block 0.
    host_device_bases = [20, 4, 24, 0, 16, 8, 12, 28]
    rank_to_device = {
        host_idx * 4 + local: base + local
        for host_idx, base in enumerate(host_device_bases)
        for local in range(4)
    }

    got = order_mod.build_device_ordered_dcp_groups(rank_to_device, dcp_size=8)

    assert got is not None
    assert got["tp"][0][0] == 0
    assert got["dcp"][0][0] == 0
    assert sorted(got["tp"][0]) == list(range(32))
    assert got["dcp"][0] == [0, 1, 2, 3, 16, 17, 18, 19]
    # Blocks rotate cyclically from block 2 -> 3 -> 0 -> 1.
    block_order = [rank_to_device[group[0]] // 8 for group in got["dcp"]]
    assert block_order == [2, 3, 0, 1]
    for group in got["dcp"]:
        assert len({rank_to_device[r] // 8 for r in group}) == 1


@pytest.mark.parametrize(
    "host_device_bases",
    [
        # Strictly ascending device order.
        [0, 4, 8, 12, 16, 20, 24, 28],
        # Two halves of block 0 swapped, and blocks permuted, yet every default
        # DCP8 slice [8k..8k+7] already covers exactly one physical block.
        [20, 16, 4, 0, 8, 12, 28, 24],
    ],
)
def test_returns_none_when_default_dcp_groups_already_match_device_blocks(
    host_device_bases,
):
    rank_to_device = {
        host_idx * 4 + local: base + local
        for host_idx, base in enumerate(host_device_bases)
        for local in range(4)
    }

    assert order_mod.build_device_ordered_dcp_groups(rank_to_device, dcp_size=8) is None


def test_returns_none_when_all_ranks_report_same_device_id(monkeypatch):
    warnings: list[str] = []
    monkeypatch.setattr(
        order_mod.logger,
        "warning_once",
        lambda msg, *args: warnings.append(msg % args if args else msg),
    )
    rank_to_device = {r: 0 for r in range(8)}
    assert order_mod.build_device_ordered_dcp_groups(rank_to_device, dcp_size=4) is None
    assert any("reported TPU device ID 0" in msg for msg in warnings)


def test_raises_on_partial_duplicate_device_ids():
    rank_to_device = {0: 0, 1: 0, 2: 2, 3: 3}
    with pytest.raises(RuntimeError, match="Duplicate TPU global device IDs"):
        order_mod.build_device_ordered_dcp_groups(rank_to_device, dcp_size=2)


def test_raises_when_rank_map_is_incomplete():
    with pytest.raises(RuntimeError, match="cover ranks 0..world_size-1"):
        order_mod.build_device_ordered_dcp_groups({0: 0, 1: 1, 2: 2, 4: 3}, dcp_size=2)


def test_raises_when_dcp_does_not_divide_world_size():
    rank_to_device = {r: r for r in range(6)}
    with pytest.raises(RuntimeError, match="must divide"):
        order_mod.build_device_ordered_dcp_groups(rank_to_device, dcp_size=4)


# --- resolve_dcp_topology_order: scope gates -------------------------------


@pytest.mark.parametrize(
    "pc_kwargs,use_mla,local_world_size,dp_size",
    [
        ({"tp": 32, "dcp": 1}, False, 4, 1),  # DCP disabled
        ({"tp": 8, "dcp": 8}, False, 4, 1),  # Single DCP group covers all of TP
        ({"tp": 12, "dcp": 8}, False, 4, 1),  # dcp_size does not divide tp_size
        ({"tp": 8, "dcp": 4}, False, 4, 2),  # Multi-engine DP
        ({"tp": 16, "dcp": 8, "pp": 2}, False, 4, 1),  # Pipeline parallel
        ({"tp": 16, "dcp": 8, "pcp": 2}, False, 4, 1),  # Prefill CP active
        ({"tp": 8, "dcp": 4}, False, 8, 1),  # Intra-host DCP (single host)
        ({"tp": 16, "dcp": 8}, False, 8, 1),  # Intra-host DCP (multi-host)
        ({"tp": 32, "dcp": 8}, False, 0, 1),  # Invalid local_world_size < 1
        ({"tp": 32, "dcp": 8}, True, 4, 1),  # MLA uses rank-aligned Pallas mesh
        ({"tp": 32, "dcp": 8, "enable_elastic_ep": True}, False, 4, 1),  # Elastic EP
    ],
)
def test_resolve_skips_out_of_scope_configs_without_collective(
    monkeypatch, pc_kwargs, use_mla, local_world_size, dp_size
):
    from vllm.distributed import parallel_state

    def _explode(*_args, **_kwargs):
        raise AssertionError("collective must not run for out-of-scope configs")

    warnings: list[str] = []
    monkeypatch.setattr(
        order_mod.logger,
        "warning_once",
        lambda msg, *args: warnings.append(msg % args if args else msg),
    )
    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(parallel_state, "get_world_group", _explode)
    monkeypatch.setattr(mesh_utils, "_collect_rank_to_device_id", _explode)

    got = order_mod.resolve_dcp_topology_order(
        _parallel_config(**pc_kwargs),
        model_config=_model_config(use_mla=use_mla),
        local_world_size=local_world_size,
        dp_size=dp_size,
    )
    assert got is None
    assert len(warnings) == 1
    assert "DCP topology order skipped" in warnings[0]


def test_resolve_raises_when_dist_not_initialized(monkeypatch):
    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: False)

    with pytest.raises(RuntimeError, match="requires torch.distributed"):
        order_mod.resolve_dcp_topology_order(
            _parallel_config(tp=32, dcp=8),
            model_config=_model_config(use_mla=False),
            local_world_size=4,
            dp_size=1,
        )


@pytest.mark.parametrize(
    "rank_to_device,expect_match_log",
    [
        # Degenerate all-zero IDs: skip without falsely claiming block alignment.
        ({r: 0 for r in range(8)}, False),
        # Unique device IDs already in aligned 4-device blocks: log the match.
        ({r: r for r in range(8)}, True),
    ],
)
def test_resolve_logs_physical_block_match_only_for_unique_device_ids(
    monkeypatch, rank_to_device, expect_match_log
):
    from vllm.distributed import parallel_state

    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(
        parallel_state,
        "get_world_group",
        lambda: SimpleNamespace(world_size=8, cpu_group=object()),
    )
    monkeypatch.setattr(mesh_utils, "_get_current_global_rank", lambda: 0)
    monkeypatch.setattr(mesh_utils, "_get_tpu_global_device_id", lambda: 0)
    monkeypatch.setattr(
        mesh_utils,
        "_collect_rank_to_device_id",
        lambda _group, _rank, _dev: rank_to_device,
    )

    with captured_records(order_mod.logger._resolve()) as records:
        got = order_mod.resolve_dcp_topology_order(
            _parallel_config(tp=8, dcp=4),
            model_config=_model_config(use_mla=False),
            local_world_size=2,
            dp_size=1,
        )

    assert got is None
    messages = [record.getMessage() for record in records]
    assert (
        any("already matches physical blocks" in msg for msg in messages)
        is expect_match_log
    )


def test_resolve_raises_when_world_size_disagrees_with_tp_size(monkeypatch):
    from vllm.distributed import parallel_state

    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(
        parallel_state,
        "get_world_group",
        lambda: SimpleNamespace(world_size=16, cpu_group=object()),
    )

    with pytest.raises(RuntimeError, match="single-engine TP world"):
        order_mod.resolve_dcp_topology_order(
            _parallel_config(tp=32, dcp=8),
            model_config=_model_config(use_mla=False),
            local_world_size=4,
            dp_size=1,
        )


@pytest.mark.parametrize(
    "is_moe,enable_eplb,expected_axes",
    [
        (False, False, {"tp", "dcp"}),
        (True, False, {"tp", "dcp", "ep"}),
        (True, True, {"tp", "dcp", "ep", "eplb"}),
    ],
)
def test_resolve_gathers_device_ids_and_returns_block_order(
    monkeypatch, is_moe, enable_eplb, expected_axes
):
    from vllm.distributed import parallel_state

    rank_to_device = _scrambled_32_device_map()
    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(
        parallel_state,
        "get_world_group",
        lambda: SimpleNamespace(world_size=32, cpu_group=object()),
    )
    monkeypatch.setattr(mesh_utils, "_get_current_global_rank", lambda: 0)
    monkeypatch.setattr(mesh_utils, "_get_tpu_global_device_id", lambda: 4)
    monkeypatch.setattr(
        mesh_utils,
        "_collect_rank_to_device_id",
        lambda _group, _rank, _dev: rank_to_device,
    )

    got = order_mod.resolve_dcp_topology_order(
        _parallel_config(tp=32, dcp=8, enable_eplb=enable_eplb),
        model_config=_model_config(use_mla=False, is_moe=is_moe),
        local_world_size=4,
        dp_size=1,
    )

    assert got is not None
    assert set(got) == expected_axes
    assert got["dcp"][0] == [0, 1, 2, 3, 12, 13, 14, 15]
    assert got["tp"][0][:8] == [0, 1, 2, 3, 12, 13, 14, 15]
    if is_moe:
        assert got["ep"] == got["tp"]
    if enable_eplb:
        assert got["eplb"] == got["tp"]


# --- verify_dcp_topology_order ---------------------------------------------


def test_verify_detects_mismatched_group_ranks(monkeypatch):
    from vllm.distributed import parallel_state

    monkeypatch.setattr(dist, "get_rank", lambda: 0)
    monkeypatch.setattr(
        parallel_state,
        "get_tp_group",
        lambda: SimpleNamespace(ranks=[0, 1, 2, 3], device_group=None, cpu_group=None),
    )
    with pytest.raises(RuntimeError, match="resolved DCP topology order expected"):
        order_mod.verify_dcp_topology_order({"tp": [[0, 2, 3, 1]]})


def test_verify_raises_on_unknown_axis(monkeypatch):
    monkeypatch.setattr(dist, "get_rank", lambda: 0)
    with pytest.raises(RuntimeError, match="Unsupported axis 'bogus'"):
        order_mod.verify_dcp_topology_order({"bogus": [[0, 1]]})


def test_verify_raises_when_rank_absent_from_layout(monkeypatch):
    monkeypatch.setattr(dist, "get_rank", lambda: 3)
    with pytest.raises(RuntimeError, match="Rank 3 is absent"):
        order_mod.verify_dcp_topology_order({"tp": [[0, 1, 2]]})


def test_verify_detects_mismatched_process_group_ranks(monkeypatch):
    from vllm.distributed import parallel_state

    class _FakePG:
        pass

    fake_pg = _FakePG()
    monkeypatch.setattr(dist, "get_rank", lambda: 0)
    monkeypatch.setattr(dist, "ProcessGroup", _FakePG)
    monkeypatch.setattr(dist, "get_process_group_ranks", lambda _pg: [0, 1, 2, 3])
    monkeypatch.setattr(
        parallel_state,
        "get_tp_group",
        lambda: SimpleNamespace(
            ranks=[0, 2, 3, 1], device_group=fake_pg, cpu_group=None
        ),
    )
    with pytest.raises(
        RuntimeError, match="ProcessGroup creation sorted or rewrote the rank order"
    ):
        order_mod.verify_dcp_topology_order({"tp": [[0, 2, 3, 1]]})


# --- dcp_topology_order_cache_key & compile cache registration -------------


@pytest.mark.parametrize(
    "tp_group_ranks,dcp_group_ranks,dcp_world_size,expected",
    [
        # Default arithmetic order -> None (compile cache key unchanged).
        ([[0, 1, 2, 3]], [[0, 1], [2, 3]], 2, None),
        # Multi-TP-group world (DP/PP/PCP > 1) -> None across every engine.
        ([[0, 1, 2, 3], [4, 5, 6, 7]], [[0, 1], [2, 3], [4, 5], [6, 7]], 2, None),
        # Reordered single-TP-group world -> identical slice-wide factor.
        (
            [[0, 2, 1, 3]],
            [[0, 2], [1, 3]],
            2,
            ((0, 2, 1, 3), ((0, 2), (1, 3)), None),
        ),
    ],
)
def test_cache_key_only_fires_for_reordered_single_engine_groups(
    monkeypatch, tp_group_ranks, dcp_group_ranks, dcp_world_size, expected
):
    from vllm_torchtpu.distributed import dcp as dcp_mod

    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(
        dcp_mod,
        "get_tp_group_or_none",
        lambda: SimpleNamespace(group_ranks=tp_group_ranks),
    )
    monkeypatch.setattr(
        dcp_mod,
        "get_dcp_group",
        lambda: SimpleNamespace(group_ranks=dcp_group_ranks, world_size=dcp_world_size),
    )

    assert order_mod.dcp_topology_order_cache_key() == expected


def test_cache_key_raises_when_dist_not_initialized(monkeypatch):
    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: False)

    with pytest.raises(RuntimeError, match="requires torch.distributed"):
        order_mod.dcp_topology_order_cache_key()


def test_register_dcp_compile_cache_key_wires_env_factors_only(monkeypatch):
    from vllm_torchtpu.compilation import tpu_compiler

    monkeypatch.setattr(tpu_compiler, "_COMPILE_HASH_COMPUTED", False)
    monkeypatch.setattr(tpu_compiler, "_MODEL_CACHE_KEY_PATHS", {})
    monkeypatch.setattr(tpu_compiler, "_MODEL_ENV_FACTORS", {})
    monkeypatch.setattr(
        order_mod,
        "dcp_topology_order_cache_key",
        lambda: ((0, 2, 3, 1), ((0, 2), (3, 1)), (1, 0, 2, 3)),
    )

    order_mod.register_dcp_compile_cache_key()
    # Calling twice with the same owner/env_factors must be idempotent.
    order_mod.register_dcp_compile_cache_key()

    assert tpu_compiler._MODEL_CACHE_KEY_PATHS[order_mod._CACHE_KEY_OWNER] == ()
    factors = tpu_compiler._model_env_factors(
        cast(tpu_compiler.VllmConfig, SimpleNamespace())
    )
    assert factors["model:dcp_rank_order"] == {
        "dcp_topology_order": ((0, 2, 3, 1), ((0, 2), (3, 1)), (1, 0, 2, 3))
    }


# --- resolve_worker_dcp_topology_order -------------------------------------


def test_worker_resolver_runs_when_opt_in_enabled(monkeypatch):
    resolved = {"tp": [[0, 2, 3, 1]], "dcp": [[0, 2], [3, 1]], "ep": [[0, 2, 3, 1]]}
    seen_calls: list[tuple[int, int]] = []

    def _fake_resolve(pc, *, model_config, local_world_size, dp_size):
        del pc, model_config
        seen_calls.append((local_world_size, dp_size))
        return resolved

    monkeypatch.setattr(order_mod, "resolve_dcp_topology_order", _fake_resolve)
    fake_cfg = SimpleNamespace(
        model_config=_model_config(),
        parallel_config=_parallel_config(tp=4, dcp=2),
        additional_config={DCP_TOPOLOGY_ORDER_KEY: True},
    )

    got = order_mod.resolve_worker_dcp_topology_order(
        cast(Any, fake_cfg),
        local_world_size=1,
        dp_size=1,
    )
    assert got == resolved
    assert seen_calls == [(1, 1)]


@pytest.mark.parametrize("additional_config", [{}, {DCP_TOPOLOGY_ORDER_KEY: False}])
def test_worker_resolver_is_off_by_default(monkeypatch, additional_config):
    def _explode(*_args, **_kwargs):
        raise AssertionError("resolve_dcp_topology_order must not run without opt-in")

    monkeypatch.setattr(order_mod, "resolve_dcp_topology_order", _explode)
    fake_cfg = SimpleNamespace(
        model_config=_model_config(),
        parallel_config=_parallel_config(tp=4, dcp=2),
        additional_config=additional_config,
    )

    assert (
        order_mod.resolve_worker_dcp_topology_order(
            cast(Any, fake_cfg),
            local_world_size=1,
            dp_size=1,
        )
        is None
    )


def test_worker_resolver_rejects_non_bool_additional_config():
    bad_cfg = SimpleNamespace(additional_config={DCP_TOPOLOGY_ORDER_KEY: "true"})
    with pytest.raises(ValueError, match="must be a bool"):
        order_mod.resolve_worker_dcp_topology_order(
            cast(Any, bad_cfg),
            local_world_size=1,
            dp_size=1,
        )


def test_tpu_worker_init_device_applies_opt_in_dcp_order(monkeypatch):
    """Exercise TPUWorker.init_device() with the opt-in DCP order enabled."""
    from vllm import platforms as vllm_platforms
    from vllm.config import ParallelConfig
    from vllm.distributed import parallel_state

    from vllm_torchtpu.worker import tpu_worker as worker_mod

    for env_key in (
        "TPU_PROCESS_BOUNDS",
        "TPU_CHIPS_PER_HOST_BOUNDS",
        "TPU_VISIBLE_DEVICES",
        "TPU_VISIBLE_DEVICE_PATHS",
        "TPU_WORKER_ID",
        "TPU_WORKER_HOSTNAMES",
        "LOCAL_WORLD_SIZE",
        "MASTER_ADDR",
        "MASTER_PORT",
        "RANK",
        "LOCAL_RANK",
        "WORLD_SIZE",
        "DEBUG_TPU_LOCAL_RANK_OFFSET",
    ):
        monkeypatch.setenv(env_key, os.environ.get(env_key, ""))
        monkeypatch.delenv(env_key)
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "4")

    rank_to_device = _scrambled_32_device_map()
    seen_pcp_orders: list[tuple[dict[str, list[list[int]]] | None, bool]] = []
    verified: list[dict[str, list[list[int]]]] = []
    registered: list[bool] = []

    @contextlib.contextmanager
    def _fake_pcp_topology_order(orders, *, preserve_dcp_order=False):
        seen_pcp_orders.append((orders, preserve_dcp_order))
        yield

    monkeypatch.setattr(
        vllm_platforms,
        "current_platform",
        MagicMock(get_worker_distributed_backend=MagicMock(return_value="gloo")),
    )
    monkeypatch.setattr(
        worker_mod, "_reconcile_tpu_visible_device_paths", lambda _lw: None
    )
    monkeypatch.setattr(worker_mod, "init_distributed_environment", lambda **_: None)
    monkeypatch.setattr(worker_mod, "pcp_topology_order", _fake_pcp_topology_order)
    monkeypatch.setattr(
        worker_mod, "ensure_model_parallel_initialized", lambda **_: None
    )
    monkeypatch.setattr(
        worker_mod,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True),
    )
    monkeypatch.setattr(
        worker_mod,
        "verify_dcp_topology_order",
        lambda orders: verified.append(orders),
    )
    monkeypatch.setattr(
        worker_mod,
        "register_dcp_compile_cache_key",
        lambda: registered.append(True),
    )
    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(
        parallel_state,
        "get_world_group",
        lambda: SimpleNamespace(world_size=32, cpu_group=object()),
    )
    monkeypatch.setattr(mesh_utils, "_get_current_global_rank", lambda: 0)
    monkeypatch.setattr(mesh_utils, "_get_tpu_global_device_id", lambda: 4)
    monkeypatch.setattr(
        mesh_utils,
        "_collect_rank_to_device_id",
        lambda _group, _rank, _dev: rank_to_device,
    )

    pc = ParallelConfig(
        tensor_parallel_size=32,
        decode_context_parallel_size=8,
        enable_expert_parallel=True,
        numa_bind=False,
    )
    worker = worker_mod.TPUWorker.__new__(worker_mod.TPUWorker)
    worker.vllm_config = cast(
        Any,
        SimpleNamespace(
            parallel_config=pc,
            model_config=_model_config(
                architecture="Qwen3_5MoeForConditionalGeneration",
                use_mla=False,
                is_moe=True,
            ),
            additional_config={DCP_TOPOLOGY_ORDER_KEY: True},
            compilation_config=SimpleNamespace(pass_config=None),
        ),
    )
    worker.parallel_config = pc
    worker.rank = 0
    worker.local_rank = 0
    worker.distributed_init_method = "tcp://127.0.0.1:29500"
    worker.devices = [torch.device("cpu")]
    worker.is_driver_worker = True
    worker.model_runner_cls = MagicMock()

    worker.init_device()

    assert len(seen_pcp_orders) == 1
    passed_orders, preserve_dcp = seen_pcp_orders[0]
    assert preserve_dcp is False
    assert passed_orders is not None
    assert passed_orders["dcp"][0] == [0, 1, 2, 3, 12, 13, 14, 15]
    assert passed_orders["ep"] == passed_orders["tp"]
    assert verified == [passed_orders]
    assert registered == [True]


# --- Real multi-process gloo integration test ------------------------------


def _gloo_dcp_order_worker(
    rank: int,
    init_file: str,
    enable_expert_parallel: bool,
    enable_eplb: bool,
) -> None:
    """Run real vLLM model-parallel group init + collectives through the worker hook.

    Synthetic 4-host x 1-device MoE world with scrambled device IDs:
      rank 0 -> dev 1 (block 0)
      rank 1 -> dev 3 (block 1)
      rank 2 -> dev 0 (block 0)
      rank 3 -> dev 2 (block 1)

    Without reordering, DCP2 pairs (0, 1) across blocks 0 and 1.
    With the worker DCP topology resolver active, ``pcp_topology_order(dcp_orders)``
    reorders DCP2 into (0, 2) in block 0 and (3, 1) in block 1, aligns
    TP4/EP4(/EPLB4) as [0, 2, 3, 1] so rank 0 stays rank_in_group=0,
    verifies the resulting process groups, and registers the compile cache key.
    """
    from vllm.config import ParallelConfig, VllmConfig, set_current_vllm_config
    from vllm.distributed.parallel_state import (
        destroy_distributed_environment,
        destroy_model_parallel,
        ensure_model_parallel_initialized,
        get_dcp_group,
        get_ep_group,
        get_eplb_group,
        get_tp_group,
        init_distributed_environment,
    )
    from vllm.model_executor.layers.fused_moe.config import FusedMoEParallelConfig
    from vllm.platforms import current_platform

    from vllm_torchtpu.compilation import tpu_compiler

    # Run gloo collectives on CPU without needing a registered TPU backend.
    current_platform.is_out_of_tree = lambda: False

    device_by_rank = {0: 1, 1: 3, 2: 0, 3: 2}
    orig_get_dev = mesh_utils._get_tpu_global_device_id
    mesh_utils._get_tpu_global_device_id = lambda: device_by_rank[rank]
    try:
        init_distributed_environment(
            world_size=4,
            rank=rank,
            local_rank=0,
            distributed_init_method=f"file://{init_file}",
            backend="gloo",
        )
        pc = ParallelConfig(
            tensor_parallel_size=4,
            decode_context_parallel_size=2,
            enable_expert_parallel=enable_expert_parallel,
        )
        if enable_eplb:
            # ParallelConfig validates enable_eplb against CUDA/ROCm/XPU at
            # construction time; set it post-init to exercise upstream
            # initialize_model_parallel's _EPLB group creation directly.
            pc.enable_eplb = True
        fake_vllm_config = cast(
            VllmConfig,
            SimpleNamespace(
                parallel_config=pc,
                model_config=_model_config(
                    architecture="Qwen3_5MoeForConditionalGeneration",
                    use_mla=False,
                    is_moe=True,
                ),
                additional_config={DCP_TOPOLOGY_ORDER_KEY: True},
                engram_config=None,
            ),
        )
        dcp_orders = order_mod.resolve_worker_dcp_topology_order(
            fake_vllm_config,
            local_world_size=1,
            dp_size=1,
        )
        assert dcp_orders is not None
        with (
            set_current_vllm_config(fake_vllm_config),
            pcp_rank_order.pcp_topology_order(dcp_orders),
        ):
            ensure_model_parallel_initialized(
                tensor_model_parallel_size=4,
                pipeline_model_parallel_size=1,
                prefill_context_model_parallel_size=1,
                decode_context_model_parallel_size=2,
            )
        order_mod.verify_dcp_topology_order(dcp_orders)
        order_mod.register_dcp_compile_cache_key()

        expected_tp = [0, 2, 3, 1]
        tp_group = get_tp_group()
        dcp_group = get_dcp_group()
        ep_group = get_ep_group()
        full_world_groups = [tp_group, ep_group]
        if enable_eplb:
            full_world_groups.append(get_eplb_group())

        for group in full_world_groups:
            assert group.ranks == expected_tp
            assert group.rank_in_group == expected_tp.index(rank)
            assert dist.get_process_group_ranks(group.device_group) == expected_tp
            assert dist.get_process_group_ranks(group.cpu_group) == expected_tp

        # Expert weight loading derives ep_rank from tp_rank; ep_group must match.
        moe_pc = FusedMoEParallelConfig.make(
            tp_size_=4, pcp_size_=1, dp_size_=1, sp_size_=1, vllm_parallel_config=pc
        )
        if enable_expert_parallel:
            assert moe_pc.ep_rank == ep_group.rank_in_group == tp_group.rank_in_group

        expected_dcp = [0, 2] if rank in (0, 2) else [3, 1]
        assert dcp_group.ranks == expected_dcp
        assert dcp_group.rank_in_group == expected_dcp.index(rank)
        assert dist.get_process_group_ranks(dcp_group.device_group) == expected_dcp
        assert dist.get_process_group_ranks(dcp_group.cpu_group) == expected_dcp

        # Real all-gather on tp, ep, eplb (when enabled), and dcp must assemble
        # slots in the reordered sequence, matching rank_in_group.
        local = torch.tensor([rank], dtype=torch.int64)
        for group in full_world_groups:
            out = torch.empty(4, dtype=torch.int64)
            dist.all_gather_into_tensor(out, local, group=group.device_group)
            assert out.tolist() == expected_tp

        dcp_out = torch.empty(2, dtype=torch.int64)
        dist.all_gather_into_tensor(dcp_out, local, group=dcp_group.device_group)
        assert dcp_out.tolist() == expected_dcp

        # Compile cache key was registered automatically and carries physical IDs.
        factors = tpu_compiler._model_env_factors(fake_vllm_config)
        assert factors["model:dcp_rank_order"] == {
            "dcp_topology_order": (
                (0, 2, 3, 1),
                ((0, 2), (3, 1)),
                (1, 0, 2, 3),
            )
        }
    finally:
        mesh_utils._get_tpu_global_device_id = orig_get_dev
        destroy_model_parallel()
        destroy_distributed_environment()


@pytest.mark.parametrize(
    "enable_expert_parallel,enable_eplb",
    [
        (False, False),
        (True, True),
    ],
)
def test_real_gloo_group_init_and_collectives_preserve_reordered_ranks(
    tmp_path, enable_expert_parallel, enable_eplb
):
    init_file = str(tmp_path / "dcp_rank_order_store")
    ctx = mp.spawn(
        _gloo_dcp_order_worker,
        args=(init_file, enable_expert_parallel, enable_eplb),
        nprocs=4,
        join=False,
    )
    assert ctx is not None
    try:
        while not ctx.join():
            pass
    finally:
        for proc in ctx.processes:
            if proc.is_alive():
                proc.terminate()
        for proc in ctx.processes:
            proc.join(timeout=5)
            if proc.is_alive():
                proc.kill()
                proc.join(timeout=5)
