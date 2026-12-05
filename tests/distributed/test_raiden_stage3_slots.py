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
"""Deviceless unit tests for Stage-3 slots, spec unwrapping, and DSv4 topology.

Covers ring-buffer slot groups, `UniformTypeKVCacheSpecs` unwrapping, and the
DP-attention checks DSv4 admission and load validation share.
"""

from __future__ import annotations

import logging
import types
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
import torch
from vllm.v1.kv_cache_interface import (
    CircularBufferSpec,
    MambaSpec,
    UniformTypeKVCacheSpecs,
)

from vllm_torchtpu.distributed.kv_transfer import tpu_connector
from vllm_torchtpu.distributed.kv_transfer.raiden import pool_manifest as rpm


def _spec(
    block_size: int,
    *,
    sliding_window: int | None = None,
) -> types.SimpleNamespace:
    return types.SimpleNamespace(
        block_size=block_size,
        sliding_window=sliding_window,
        # The real wrapper copies this off its first member when it is built.
        dcp_sharded=False,
    )


def _uniform(specs: dict[str, Any]) -> UniformTypeKVCacheSpecs:
    block_size = max((int(spec.block_size) for spec in specs.values()), default=1)
    return UniformTypeKVCacheSpecs(block_size=block_size, kv_cache_specs=specs)


def _group(name: str, spec: object) -> types.SimpleNamespace:
    return types.SimpleNamespace(layer_names=[name], kv_cache_spec=spec)


def _ring_spec(block_size: int = 8) -> CircularBufferSpec:
    return CircularBufferSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=64,
        dtype=torch.bfloat16,
    )


def _mamba_spec(block_size: int = 16, num_speculative_blocks: int = 0) -> MambaSpec:
    spec = object.__new__(MambaSpec)
    object.__setattr__(spec, "block_size", block_size)
    object.__setattr__(spec, "num_speculative_blocks", num_speculative_blocks)
    return spec


def _make_vllm_config(
    *,
    tp_size: int = 1,
    pcp_size: int = 1,
    dcp_size: int = 1,
    pp_size: int = 1,
    dp_size: int = 2,
    kv_role: str = "kv_consumer",
) -> Any:
    is_producer = kv_role == "kv_producer"
    cfg = MagicMock()
    cfg.speculative_config = None
    cfg.additional_config = {}
    cfg.cache_config = types.SimpleNamespace(block_size=64, enable_prefix_caching=False)
    cfg.parallel_config = types.SimpleNamespace(
        tensor_parallel_size=tp_size,
        prefill_context_parallel_size=pcp_size,
        decode_context_parallel_size=dcp_size,
        pipeline_parallel_size=pp_size,
        data_parallel_size=dp_size,
        data_parallel_rank=0,
        cp_kv_cache_interleave_size=1,
    )
    cfg.kv_transfer_config = types.SimpleNamespace(
        kv_role=kv_role,
        is_kv_producer=is_producer,
        kv_load_failure_policy="recompute",
        kv_connector="TPURaidenConnector",
        kv_connector_extra_config={},
        engine_id="eng-0",
    )
    cfg.model_config = types.SimpleNamespace(
        architecture=None,
        hf_config=types.SimpleNamespace(
            architectures=[],
            num_key_value_heads=2,
            linear_num_key_heads=2,
            linear_num_value_heads=4,
            linear_key_head_dim=2,
            linear_value_head_dim=2,
        ),
        hf_text_config=types.SimpleNamespace(linear_attn_config={"num_heads": 4}),
        max_model_len=8192,
    )
    return cfg


def _make_scheduler(
    groups: tuple[tpu_connector._Stage3TransferGroup, ...],
    *,
    kv_role: str = "kv_consumer",
    tp_size: int = 1,
    pcp_size: int = 1,
    dcp_size: int = 1,
    pp_size: int = 1,
) -> tpu_connector.TPURaidenConnectorScheduler:
    sched = tpu_connector.TPURaidenConnectorScheduler(
        _make_vllm_config(
            tp_size=tp_size,
            pcp_size=pcp_size,
            dcp_size=dcp_size,
            pp_size=pp_size,
            kv_role=kv_role,
        )
    )
    sched._stage3_transfer_groups = groups
    sched._stage3_fa_group_index = tpu_connector._stage3_primary_transfer_group(
        groups
    ).cache_group_index
    return sched


@pytest.mark.parametrize(
    ("block_ids", "match"),
    [
        ([], "has no block"),
        ([0], "null or negative"),
        ([-1], "null or negative"),
        ([4, 5], "exactly one state block"),
    ],
)
def test_slot_block_rejects_invalid_tables(block_ids: list[int], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        tpu_connector._stage3_slot_block(block_ids, group_label="g1")


def test_slot_block_accepts_single_nonzero_block() -> None:
    assert tpu_connector._stage3_slot_block([7], group_label="g1") == [7]


def test_leaf_spec_rejects_empty_uniform_wrapper() -> None:
    with pytest.raises(ValueError, match="at least one KV cache spec"):
        tpu_connector._stage3_leaf_spec(_uniform({}))


def test_leaf_spec_only_unwraps_the_upstream_wrapper_type() -> None:
    lookalike = types.SimpleNamespace(kv_cache_specs={"l0": _ring_spec(8)})
    assert tpu_connector._stage3_leaf_spec(lookalike) is lookalike
    ring = _ring_spec(8)
    assert tpu_connector._stage3_leaf_spec(_uniform({"l0": ring})) is ring


def test_transfer_groups_unwrap_uniform_spec_for_ring_and_mamba() -> None:
    ring_wrapper = _uniform({"l0": _ring_spec(8), "l1": _ring_spec(8)})
    mamba_wrapper = _uniform({"m0": _mamba_spec(16)})
    swa_wrapper = _uniform({"s0": _spec(64, sliding_window=512)})
    groups = [
        _group("l_attn", _spec(64)),
        _group("l_ring", ring_wrapper),
        _group("l_mamba", mamba_wrapper),
        _group("l_swa", swa_wrapper),
    ]
    plan = tpu_connector._stage3_transfer_groups(groups, multi_group=True)
    got = [(g.cache_group_index, g.page_tokens, g.window_tokens, g.slot) for g in plan]
    assert got == [
        (0, 64, None, False),
        (1, 8, None, True),
        (3, 64, 512, False),
    ]


def test_primary_transfer_group_skips_leading_slot_group() -> None:
    groups = [
        _group("l_ring", _ring_spec(8)),
        _group("l_attn", _spec(64)),
    ]
    plan = tpu_connector._stage3_transfer_groups(groups, multi_group=True)
    primary = tpu_connector._stage3_primary_transfer_group(plan)
    assert primary.cache_group_index == 1
    assert primary.page_tokens == 64

    with pytest.raises(ValueError, match="at least one paged"):
        tpu_connector._stage3_transfer_groups(
            [_group("l_ring", _ring_spec(8))], multi_group=True
        )


def test_connector_init_unwraps_mamba_and_picks_non_slot_fa_group(
    raiden_pd_env: Any,
) -> None:
    raiden_pd_env(TPU_RAIDEN_DSV4_ADMISSION="1")
    mamba_wrapper = _uniform({"m0": _mamba_spec(16, num_speculative_blocks=2)})
    kv_cache_config = types.SimpleNamespace(
        kv_cache_groups=[
            _group("l_ring", _ring_spec(8)),
            _group("l_mamba", mamba_wrapper),
            _group("l_attn", _spec(64)),
        ]
    )
    vllm_config = _make_vllm_config(kv_role="kv_producer")
    conn = tpu_connector.TPURaidenConnector(
        vllm_config,
        tpu_connector.KVConnectorRole.SCHEDULER,
        kv_cache_config,
    )
    assert conn._stage3_fa_group_index == 2
    assert conn._stage3_mamba_group_indices == [1]
    assert conn.connector_scheduler is not None
    assert conn.connector_scheduler._stage3_fa_group_index == 2
    assert conn.connector_scheduler._stage3_mamba_num_speculative_blocks == 2


def test_hybrid_admission_unwraps_uniform_mamba_spec(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TPU_RAIDEN_CONTROLLER_ADDRESS", "controller.test:27000")
    worker = object.__new__(tpu_connector.TPURaidenConnectorWorker)
    worker.vllm_config = _make_vllm_config(kv_role="kv_producer", dp_size=1)
    worker.tp_size = 1
    worker.tp_rank = 0
    worker.dp_rank = 0
    worker.is_producer = True
    worker._stage3_kimi = False
    worker._raiden_transfer_engine = None
    worker._reshard_store = None
    worker.named_kv_caches = {"m0": torch.zeros((2, 4), dtype=torch.bfloat16)}
    worker._raiden_hybrid_admission_topology = (  # type: ignore[assignment]
        lambda: "tp1_prefill"
    )

    mamba_wrapper = _uniform({"m0": _mamba_spec(16)})
    runner = types.SimpleNamespace(
        kv_cache_config=types.SimpleNamespace(
            kv_cache_groups=[
                _group("a0", _spec(64)),
                _group("m0", mamba_wrapper),
            ]
        ),
        kv_cache_raw_tensors=[],
        bm_pool_layout=None,
    )
    captured: dict[str, Any] = {}

    class _Stop(Exception):
        pass

    def _fake_build(**kwargs: Any) -> Any:
        captured.update(kwargs)
        raise _Stop

    with (
        patch.object(tpu_connector, "_raiden_seq_on_lane_layout", return_value=False),
        patch.object(rpm, "build_qwen35_pool_manifest", _fake_build),
        pytest.raises(_Stop),
    ):
        worker._admit_raiden_hybrid_kv_cache(runner)

    assert captured["mamba_group_ordinal_by_layer"] == {"m0": 0}


def test_measure_dsv4_pool_plan_unwraps_uniform_spec() -> None:
    worker = object.__new__(tpu_connector.TPURaidenConnectorWorker)
    region = types.SimpleNamespace(unit_bytes=512)
    p0 = types.SimpleNamespace(tag="dsv4.hca.g1", regions=(region,))
    p1 = types.SimpleNamespace(tag="dsv4.state.csa.g2", regions=(region,))
    manifest = types.SimpleNamespace(
        pools=(p0, p1),
        geometry_by_tag=lambda: {
            "dsv4.hca.g1": {"live_bytes_per_block": 4096},
            "dsv4.state.csa.g2": {"live_bytes_per_block": 4096},
        },
    )
    # A wrapped Mamba group ahead of the paged groups. It is left out of the
    # plan only when the wrapper is looked through, and the positions of the
    # groups behind it shift by one otherwise.
    groups = [
        _group("m0", _uniform({"m0": _mamba_spec(16)})),
        _group("l0", _uniform({"l0": _spec(128)})),
        _group("s0", _uniform({"s0": _ring_spec(8)})),
    ]
    plan = worker._measure_dsv4_pool_plan(manifest, groups)
    assert [(p.tag, p.plan_position, p.page_tokens) for p in plan] == [
        ("dsv4.hca.g1", 0, 128),
        ("dsv4.state.csa.g2", 1, 8),
    ]


@pytest.mark.parametrize(
    ("groups", "expected"),
    [
        ((tpu_connector._Stage3TransferGroup(0, 64),), False),
        (
            (
                tpu_connector._Stage3TransferGroup(0, 64),
                tpu_connector._Stage3TransferGroup(1, 8, slot=True),
            ),
            True,
        ),
    ],
)
def test_slot_group_triggers_prompt_truncation(
    groups: tuple[tpu_connector._Stage3TransferGroup, ...], expected: bool
) -> None:
    sched = _make_scheduler(groups, kv_role="kv_producer")
    assert sched._stage3_truncates_prompt() is expected


@pytest.mark.parametrize("slot_first", [False, True])
def test_update_stage3_state_after_alloc_accepts_single_slot_block(
    slot_first: bool,
) -> None:
    if slot_first:
        groups = (
            tpu_connector._Stage3TransferGroup(0, 8, slot=True),
            tpu_connector._Stage3TransferGroup(1, 64),
        )
        block_ids = ([99], [10, 11, 12, 13])
        expected_groups = [[99], [10, 11, 12, 13]]
    else:
        groups = (
            tpu_connector._Stage3TransferGroup(0, 64),
            tpu_connector._Stage3TransferGroup(1, 8, slot=True),
        )
        block_ids = ([10, 11, 12, 13], [99])
        expected_groups = [[10, 11, 12, 13], [99]]

    sched = _make_scheduler(groups, kv_role="kv_consumer")
    request = types.SimpleNamespace(
        request_id="dec-slot-ok",
        num_computed_tokens=0,
        kv_transfer_params={
            "req_id": "prefill-1",
            "uuid": 42,
            "num_tokens": 256,
            "src_controller_address": "127.0.0.1:27000",
            "src_job_name": "prefill",
            "src_engine_id": "eng-0",
            "src_data_replica_idx": 0,
            "src_parallelism": 1,
        },
    )
    blocks = types.SimpleNamespace(get_block_ids=lambda: block_ids)
    sched._update_stage3_state_after_alloc(request, blocks, num_external_tokens=256)

    meta = sched.reqs_to_load["dec-slot-ok"]
    assert meta.local_block_ids == [10, 11, 12, 13]
    assert meta.group_block_ids == expected_groups
    assert request.kv_transfer_params["_remote_kv_processed"] is True


@pytest.mark.parametrize("bad_slot_ids", [[], [0], [-1], [99, 100]])
def test_update_stage3_state_after_alloc_fails_load_on_bad_slot_block(
    bad_slot_ids: list[int],
) -> None:
    groups = (
        tpu_connector._Stage3TransferGroup(0, 64),
        tpu_connector._Stage3TransferGroup(1, 8, slot=True),
    )
    sched = _make_scheduler(groups, kv_role="kv_consumer")
    request = types.SimpleNamespace(
        request_id="dec-slot-bad",
        num_computed_tokens=0,
        kv_transfer_params={
            "req_id": "prefill-1",
            "uuid": 42,
            "num_tokens": 256,
            "src_controller_address": "127.0.0.1:27000",
            "src_job_name": "prefill",
            "src_engine_id": "eng-0",
            "src_data_replica_idx": 0,
            "src_parallelism": 1,
        },
    )
    blocks = types.SimpleNamespace(
        get_block_ids=lambda: ([10, 11, 12, 13], bad_slot_ids)
    )
    reasons: list[str] = []
    fail_load = sched._fail_load

    def _record(req: Any, block_ids: list[int], reason: str) -> None:
        reasons.append(reason)
        fail_load(req, block_ids, reason)

    with patch.object(sched, "_fail_load", side_effect=_record):
        sched._update_stage3_state_after_alloc(request, blocks, num_external_tokens=256)

    assert len(reasons) == 1 and "ring-buffer state group g1" in reasons[0]
    assert sched.reqs_to_load["dec-slot-bad"].fail_only is True


@pytest.mark.parametrize("slot_first", [False, True])
def test_stage3_publish_send_accepts_single_slot_block(
    slot_first: bool,
    raiden_pd_env: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raiden_pd_env(TPU_RAIDEN_DSV4_ADMISSION="1")
    monkeypatch.setenv("TPU_RAIDEN_CONTROLLER_ADDRESS", "127.0.0.1:27000")
    monkeypatch.setenv("TPU_RAIDEN_TRANSFER_PARALLELISM", "1")
    monkeypatch.setenv("TPU_RAIDEN_ENGINE_ID", "eng-0")
    if slot_first:
        groups = (
            tpu_connector._Stage3TransferGroup(0, 8, slot=True),
            tpu_connector._Stage3TransferGroup(1, 64),
        )
        group_block_ids = [[99], [10, 11, 12, 13]]
    else:
        groups = (
            tpu_connector._Stage3TransferGroup(0, 64),
            tpu_connector._Stage3TransferGroup(1, 8, slot=True),
        )
        group_block_ids = [[10, 11, 12, 13], [99]]

    sched = _make_scheduler(groups, kv_role="kv_producer")
    request = types.SimpleNamespace(
        request_id="pref-slot-ok",
        num_prompt_tokens=256,
        num_computed_tokens=256,
        kv_transfer_params={},
    )
    delay, params = sched._stage3_publish_send(
        request,
        [10, 11, 12, 13],
        None,
        256,
        computed_tokens=256,
        group_block_ids=group_block_ids,
    )

    assert delay is True
    assert params["num_tokens"] == 256
    send_meta = sched.reqs_to_send["pref-slot-ok"]
    assert send_meta.group_block_ids == group_block_ids


@pytest.mark.parametrize("bad_slot_ids", [[], [0], [-1], [99, 100]])
def test_stage3_publish_send_skips_on_bad_slot_block(
    bad_slot_ids: list[int], caplog: pytest.LogCaptureFixture
) -> None:
    groups = (
        tpu_connector._Stage3TransferGroup(0, 64),
        tpu_connector._Stage3TransferGroup(1, 8, slot=True),
    )
    sched = _make_scheduler(groups, kv_role="kv_producer")
    request = types.SimpleNamespace(
        request_id="pref-slot-bad",
        num_prompt_tokens=256,
        num_computed_tokens=256,
        kv_transfer_params={},
    )
    with (
        caplog.at_level(logging.ERROR),
        patch.object(tpu_connector, "_use_raiden_dsv4_admission", return_value=True),
    ):
        delay, params = sched._stage3_publish_send(
            request,
            [10, 11, 12, 13],
            None,
            256,
            computed_tokens=256,
            group_block_ids=[[10, 11, 12, 13], bad_slot_ids],
        )

    assert (delay, params) == (False, {})
    assert "pref-slot-bad" not in sched.reqs_to_send
    assert any("cannot publish req_id=pref-slot-bad" in m for m in caplog.messages)


def test_stage3_publish_send_skips_slot_group_when_producer_ran_past_handoff(
    caplog: pytest.LogCaptureFixture,
) -> None:
    groups = (
        tpu_connector._Stage3TransferGroup(0, 64),
        tpu_connector._Stage3TransferGroup(1, 8, slot=True),
    )
    sched = _make_scheduler(groups, kv_role="kv_producer")
    # A producer that was not truncated: it computed the whole 256-token
    # prompt, one token past the 255-token transfer prefix.
    request = types.SimpleNamespace(
        request_id="pref-slot-overrun",
        num_prompt_tokens=256,
        num_computed_tokens=256,
        kv_transfer_params={},
    )
    with (
        caplog.at_level(logging.ERROR),
        patch.object(tpu_connector, "_use_raiden_dsv4_admission", return_value=True),
    ):
        # Valid tables: the only thing wrong is that the ring kept advancing.
        delay, params = sched._stage3_publish_send(
            request,
            [10, 11, 12, 13],
            None,
            255,
            computed_tokens=256,
            group_block_ids=[[10, 11, 12, 13], [99]],
        )

    assert (delay, params) == (False, {})
    assert "pref-slot-overrun" not in sched.reqs_to_send
    assert any("ring-buffer group g1 no longer holds" in m for m in caplog.messages)


def test_worker_dsv4_group_blocks_and_register_use_primary_non_slot_group() -> None:
    worker = object.__new__(tpu_connector.TPURaidenConnectorWorker)
    worker.vllm_config = _make_vllm_config(kv_role="kv_producer")
    worker.dp_rank = 0
    worker.tp_rank = 0
    worker.tp_size = 1
    worker._raiden_work_unit = object()
    worker._stage3_dsv4_transfer_groups = (
        tpu_connector._Stage3TransferGroup(0, 8, None, True),
        tpu_connector._Stage3TransferGroup(1, 64, None, False),
    )
    worker._stage3_dsv4_plan = (
        tpu_connector._Stage3Dsv4Pool("dsv4.state.csa.g0", 0, 8, 4096, 512),
        tpu_connector._Stage3Dsv4Pool("dsv4.hca.g1", 1, 64, 32768, 512),
    )
    worker._stage3_registered_sends = {}
    worker._stage3_terminal_sends = {}
    worker._stage3_reported_sends = set()
    worker._stage3_status_probe_next = {}
    worker._stage3_send_outcomes = {}

    req_meta = types.SimpleNamespace(
        uuid=7,
        num_tokens=256,
        expiration_time=9999999999.0,
        group_block_ids=[[77], [10, 11, 12, 13]],
        local_block_ids=[10, 11, 12, 13],
    )
    result = worker._stage3_dsv4_group_blocks(req_meta, num_tokens=256)
    assert [(g.pages, g.num_tokens) for g in result] == [
        ([77], 8),
        ([10, 11, 12, 13], 256),
    ]

    recorded: dict[str, Any] = {}
    facade = MagicMock()
    facade.register_request_blocks.side_effect = lambda **kw: recorded.update(kw)
    worker._require_stage3_controller = (  # type: ignore[assignment]
        lambda: (facade, None)
    )
    worker._local_raiden_transfer_rank = lambda: 0  # type: ignore[assignment]
    worker._raiden_transfer_parallelism = lambda: 1  # type: ignore[assignment]
    meta = types.SimpleNamespace(
        reqs_to_send={"req-slot0": req_meta}, reqs_to_release={}
    )
    worker._register_stage3_request_blocks_dsv4(meta)
    assert recorded["block_ids"] == [10, 11, 12, 13]


@pytest.mark.parametrize(
    ("tp_size", "pcp_size", "dcp_size", "pp_size", "should_fail"),
    [
        (1, 1, 1, 1, False),
        (2, 1, 1, 1, True),
        (1, 2, 1, 1, True),
        (1, 1, 2, 1, True),
        (1, 1, 1, 2, True),
    ],
)
def test_dsv4_admission_topology_enforces_dp_attention(
    tp_size: int, pcp_size: int, dcp_size: int, pp_size: int, should_fail: bool
) -> None:
    worker = object.__new__(tpu_connector.TPURaidenConnectorWorker)
    worker.vllm_config = _make_vllm_config(
        tp_size=tp_size,
        pcp_size=pcp_size,
        dcp_size=dcp_size,
        pp_size=pp_size,
        dp_size=4,
    )
    worker.tp_size = tp_size
    worker.is_producer = True
    if should_fail:
        with pytest.raises(ValueError, match="DP attention only"):
            worker._raiden_dsv4_admission_topology()
    else:
        assert worker._raiden_dsv4_admission_topology() == "dp4_prefill"


@pytest.mark.parametrize(
    ("src_parallelism", "tp_size", "pcp_size", "dcp_size", "pp_size", "expect_err"),
    [
        (1, 1, 1, 1, 1, False),
        (2, 1, 1, 1, 1, True),
        (1, 2, 1, 1, 1, True),
        (1, 1, 2, 1, 1, True),
        (1, 1, 1, 2, 1, True),
        (1, 1, 1, 1, 2, True),
    ],
)
def test_dsv4_validate_load_params_enforces_dp_attention(
    src_parallelism: int,
    tp_size: int,
    pcp_size: int,
    dcp_size: int,
    pp_size: int,
    expect_err: bool,
) -> None:
    groups = (tpu_connector._Stage3TransferGroup(0, 64),)
    sched = _make_scheduler(
        groups,
        tp_size=tp_size,
        pcp_size=pcp_size,
        dcp_size=dcp_size,
        pp_size=pp_size,
        kv_role="kv_consumer",
    )
    params = {
        "req_id": "prefill-1",
        "uuid": 7,
        "num_tokens": 128,
        "src_controller_address": "127.0.0.1:27000",
        "src_job_name": "prefill",
        "src_engine_id": "eng-0",
        "src_data_replica_idx": 0,
        "src_parallelism": src_parallelism,
        "dst_tp_size": tp_size,
        "dst_dcp_size": dcp_size,
    }
    request = types.SimpleNamespace(request_id="dec-1", num_prompt_tokens=128)
    with patch.object(tpu_connector, "_use_raiden_dsv4_admission", return_value=True):
        err = sched._validate_load_params(request, params)
    assert (err is not None) is expect_err
    if expect_err:
        assert err is not None and "DP attention only" in err
