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
from vllm_torchtpu.distributed.kv_transfer.raiden_pd_validation import (
    validate_raiden_pd_config,
)


def _spec(
    block_size: int,
    *,
    sliding_window: int | None = None,
    prefix_cacheable: bool = True,
) -> types.SimpleNamespace:
    return types.SimpleNamespace(
        block_size=block_size,
        sliding_window=sliding_window,
        # The real wrapper copies this off its first member when it is built.
        dcp_sharded=False,
        prefix_cacheable=prefix_cacheable,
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
    block_size: int = 64,
    tp_size: int = 1,
    pcp_size: int = 1,
    dcp_size: int = 1,
    pp_size: int = 1,
    dp_size: int = 2,
    kv_role: str = "kv_consumer",
    enable_prefix_caching: bool = False,
) -> Any:
    is_producer = kv_role == "kv_producer"
    cfg = MagicMock()
    cfg.speculative_config = None
    cfg.additional_config = {}
    cfg.cache_config = types.SimpleNamespace(
        block_size=block_size, enable_prefix_caching=enable_prefix_caching
    )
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
    block_size: int = 64,
    tp_size: int = 1,
    pcp_size: int = 1,
    dcp_size: int = 1,
    pp_size: int = 1,
) -> tpu_connector.TPURaidenConnectorScheduler:
    sched = tpu_connector.TPURaidenConnectorScheduler(
        _make_vllm_config(
            block_size=block_size,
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


def test_prefix_cacheable_is_read_off_the_group_spec() -> None:
    planned = tpu_connector._stage3_transfer_groups(
        [
            _group("w", _uniform({"w": _spec(32, sliding_window=128)})),
            _group("c", _uniform({"c": _spec(128)})),
            # One member that is not prefix-cacheable makes the group not.
            _group(
                "m",
                _uniform({"m0": _spec(64), "m1": _spec(64, prefix_cacheable=False)}),
            ),
            # A ring-buffer slot never is.
            _group("s", _uniform({"s": _ring_spec(8)})),
        ],
        multi_group=True,
    )
    assert [(g.slot, g.prefix_cacheable) for g in planned] == [
        (False, True),
        (False, True),
        (False, False),
        (True, False),
    ]
    assert [tpu_connector._stage3_keeps_local_prefix(g) for g in planned] == [
        True,
        True,
        False,
        False,
    ]


def test_dsv4_prefix_aware_load_wire_args_skips_only_cacheable_groups() -> None:
    page_bytes = 32768
    worker = object.__new__(tpu_connector.TPURaidenConnectorWorker)
    worker._stage3_state_group_count = 0
    worker._stage3_fa_window_blocks = 0
    worker._stage3_dsv4_transfer_groups = (
        tpu_connector._Stage3TransferGroup(0, 32, 128, False, False),
        tpu_connector._Stage3TransferGroup(1, 128, None, False, True),
        tpu_connector._Stage3TransferGroup(2, 8, None, True, False),
    )
    worker._stage3_dsv4_plan = (
        tpu_connector._Stage3Dsv4Pool("dsv4.swa.g0", 0, 32, page_bytes, page_bytes),
        tpu_connector._Stage3Dsv4Pool("dsv4.csa.nope.g1", 1, 128, page_bytes, 512),
        tpu_connector._Stage3Dsv4Pool("dsv4.csa.rope.g1", 1, 128, 256, 4),
        tpu_connector._Stage3Dsv4Pool("dsv4.state.csa.g2", 2, 8, page_bytes, 4096),
    )
    # The window has dropped 5 pages (160 tokens), so a 256-token hit reaches
    # three live pages of the windowed group. That group is not
    # prefix-cacheable, so all five of its live pages are still pulled.
    swa_ids = [0, 0, 0, 0, 0, 10, 11, 12, 13, 14]
    csa_ids = [20, 21, 22]
    req_meta = types.SimpleNamespace(
        group_block_ids=[swa_ids, csa_ids, [99]],
        mamba_state_block_ids=None,
        skip_tokens=256,
    )
    with patch.object(tpu_connector, "_use_raiden_dsv4_admission", return_value=True):
        tags, dst_blocks, dst_counts, clip_kwargs, skip_tokens, fa_skip_bytes = (
            worker._stage3_load_wire_args(req_meta, csa_ids, num_tokens=300)
        )
    assert skip_tokens == 256
    assert fa_skip_bytes == 2 * page_bytes + 2 * 256
    assert tags == [
        "dsv4.swa.g0",
        "dsv4.csa.nope.g1",
        "dsv4.csa.rope.g1",
        "dsv4.state.csa.g2",
    ]
    assert dst_counts == [5, 1, 1, 1]
    assert dst_blocks == [10, 11, 12, 13, 14, 22, 22, 99]
    assert clip_kwargs == {"dst_skip_bytes": [0, 2 * page_bytes, 2 * 256, 0]}


@pytest.mark.parametrize(
    ("skip_tokens", "expected_blocks", "expected_skip_pages"),
    [
        # window_dropped = (300 - 128 + 1) // 32 = 5 (tokens [0, 160)).
        # skip_tokens=128 (4 pages) lies entirely inside the trimmed window.
        (128, [10, 11, 12, 13, 14], 0),
        # skip_tokens=224 (7 pages) overlaps the first 2 live pages [10, 11].
        (224, [12, 13, 14], 2),
    ],
)
def test_dsv4_prefix_aware_load_sliding_window_prefix_cacheable(
    skip_tokens: int, expected_blocks: list[int], expected_skip_pages: int
) -> None:
    page_bytes = 32768
    worker = object.__new__(tpu_connector.TPURaidenConnectorWorker)
    worker._stage3_state_group_count = 0
    worker._stage3_fa_window_blocks = 0
    worker._stage3_dsv4_transfer_groups = (
        tpu_connector._Stage3TransferGroup(0, 32, 128, False, True),
        tpu_connector._Stage3TransferGroup(1, 32, None, False, True),
    )
    worker._stage3_dsv4_plan = (
        tpu_connector._Stage3Dsv4Pool("dsv4.swa.g0", 0, 32, page_bytes, page_bytes),
        tpu_connector._Stage3Dsv4Pool("dsv4.hca.g1", 1, 32, page_bytes, 512),
    )
    swa_ids = [0, 0, 0, 0, 0, 10, 11, 12, 13, 14]
    hca_ids = [20, 21, 22, 23, 24, 25, 26, 27, 28, 29]
    req_meta = types.SimpleNamespace(
        group_block_ids=[swa_ids, hca_ids],
        mamba_state_block_ids=None,
        skip_tokens=skip_tokens,
    )
    with patch.object(tpu_connector, "_use_raiden_dsv4_admission", return_value=True):
        _, dst_blocks, dst_counts, clip_kwargs, _, _ = worker._stage3_load_wire_args(
            req_meta, hca_ids, num_tokens=300
        )
    hca_skip_pages = skip_tokens // 32
    assert dst_counts == [len(expected_blocks), len(hca_ids) - hca_skip_pages]
    assert dst_blocks == expected_blocks + hca_ids[hca_skip_pages:]
    assert clip_kwargs == {
        "dst_skip_bytes": [
            expected_skip_pages * page_bytes,
            hca_skip_pages * page_bytes,
        ]
    }


def test_dsv4_load_wire_args_omit_the_clip_when_no_live_page_is_skipped() -> None:
    # The only group that keeps the hit has already lost the hit's pages to
    # its window, so nothing is left to skip and the wire carries no clip.
    page_bytes = 32768
    worker = object.__new__(tpu_connector.TPURaidenConnectorWorker)
    worker._stage3_state_group_count = 0
    worker._stage3_fa_window_blocks = 0
    worker._stage3_dsv4_transfer_groups = (
        tpu_connector._Stage3TransferGroup(0, 32, 128, False, True),
        tpu_connector._Stage3TransferGroup(1, 32, 128, False, False),
    )
    worker._stage3_dsv4_plan = (
        tpu_connector._Stage3Dsv4Pool("dsv4.swa.g0", 0, 32, page_bytes, page_bytes),
        tpu_connector._Stage3Dsv4Pool("dsv4.state.hca.g1", 1, 32, page_bytes, 512),
    )
    swa_ids = [0, 0, 0, 0, 0, 10, 11, 12, 13, 14]
    state_ids = [0, 0, 0, 0, 0, 20, 21, 22, 23, 24]
    req_meta = types.SimpleNamespace(
        group_block_ids=[swa_ids, state_ids],
        mamba_state_block_ids=None,
        skip_tokens=128,
    )
    with patch.object(tpu_connector, "_use_raiden_dsv4_admission", return_value=True):
        _, dst_blocks, dst_counts, clip_kwargs, skip_tokens, fa_skip_bytes = (
            worker._stage3_load_wire_args(req_meta, swa_ids, num_tokens=300)
        )
    assert dst_blocks == swa_ids[5:] + state_ids[5:]
    assert dst_counts == [5, 5]
    assert (skip_tokens, fa_skip_bytes) == (128, 0)
    assert clip_kwargs == {}


def test_dsv4_load_wire_args_rejects_skip_covering_all_live_pages() -> None:
    # A hit past the transfer extent never gets this far: the scheduler only
    # sends skip_tokens below num_tokens. This is the worker's own backstop.
    page_bytes = 32768
    worker = object.__new__(tpu_connector.TPURaidenConnectorWorker)
    worker._stage3_state_group_count = 0
    worker._stage3_fa_window_blocks = 0
    worker._stage3_dsv4_transfer_groups = (
        tpu_connector._Stage3TransferGroup(0, 32, 128, False, True),
        tpu_connector._Stage3TransferGroup(1, 32, None, False, True),
    )
    worker._stage3_dsv4_plan = (
        tpu_connector._Stage3Dsv4Pool("dsv4.swa.g0", 0, 32, page_bytes, page_bytes),
        tpu_connector._Stage3Dsv4Pool("dsv4.hca.g1", 1, 32, page_bytes, 512),
    )
    swa_ids = [0, 0, 0, 0, 0, 10, 11, 12, 13, 14]
    hca_ids = [20, 21, 22, 23, 24, 25, 26, 27, 28, 29]
    req_meta = types.SimpleNamespace(
        group_block_ids=[swa_ids, hca_ids],
        mamba_state_block_ids=None,
        skip_tokens=320,
    )
    with (
        patch.object(tpu_connector, "_use_raiden_dsv4_admission", return_value=True),
        pytest.raises(ValueError, match="skips all"),
    ):
        worker._stage3_load_wire_args(req_meta, hca_ids, num_tokens=300)


def test_dsv4_skipped_pages_rejects_unaligned_skip_tokens() -> None:
    worker = object.__new__(tpu_connector.TPURaidenConnectorWorker)
    worker._stage3_dsv4_transfer_groups = (
        tpu_connector._Stage3TransferGroup(0, 128, None, False, True),
    )
    pool = tpu_connector._Stage3Dsv4Pool("dsv4.csa.nope.g0", 0, 128, 32768, 512)
    req_meta = types.SimpleNamespace(skip_tokens=64)
    with pytest.raises(ValueError, match="not a non-negative multiple"):
        worker._stage3_dsv4_skipped_pages(req_meta, pool, num_tokens=256)


def _load_params(req_id: str, uuid: int, num_tokens: int) -> dict[str, Any]:
    return {
        "req_id": req_id,
        "uuid": uuid,
        "num_tokens": num_tokens,
        "src_controller_address": "10.0.0.1:8000",
        "src_job_name": "prefill",
        "src_engine_id": "p0",
        "src_data_replica_idx": 0,
        "src_parallelism": 1,
        tpu_connector._KV_PARAMS_ADMITTED: True,
    }


def _recorded_failures(
    sched: tpu_connector.TPURaidenConnectorScheduler,
) -> tuple[Any, list[tuple[list[int], str]]]:
    """Patches `_fail_load` to also record the blocks and reason it reports."""
    failures: list[tuple[list[int], str]] = []
    fail_load = sched._fail_load

    def _record(request: Any, local_block_ids: list[int], reason: str) -> None:
        failures.append((list(local_block_ids), reason))
        fail_load(request, local_block_ids, reason)

    return patch.object(sched, "_fail_load", side_effect=_record), failures


def test_loaded_kv_cache_group_ids_follow_the_flag_and_the_load() -> None:
    # The primary group (the first paged one) is a sliding-window group the
    # prefix cache does not cover, so a local hit adopts none of its pages.
    groups = (
        tpu_connector._Stage3TransferGroup(0, 32, 128, False, False),
        tpu_connector._Stage3TransferGroup(1, 128, None, False, True),
        tpu_connector._Stage3TransferGroup(2, 8, None, True, False),
    )
    sched = _make_scheduler(groups, block_size=128, kv_role="kv_consumer")
    params = _load_params("src-1", 11, 200)
    req = types.SimpleNamespace(
        request_id="dst-1",
        num_prompt_tokens=201,
        num_computed_tokens=0,
        kv_transfer_params=dict(params),
    )
    swa_ids = [1, 2, 3, 4, 5, 6, 7]
    blocks = types.SimpleNamespace(get_block_ids=lambda: [swa_ids, [10, 11], [99]])

    # Flag off: the hook claims nothing, cold or warm, so vLLM keeps the
    # answer it had before the hook existed.
    sched._stage3_prefix_aware_load_enabled = False
    assert sched.get_num_new_matched_tokens(req, num_computed_tokens=0) == (200, True)
    assert sched.get_loaded_kv_cache_group_ids(req) is None
    assert sched.get_num_new_matched_tokens(req, num_computed_tokens=128) == (72, True)
    assert sched.get_loaded_kv_cache_group_ids(req) is None
    # ... and a load over a local hit fails instead of pulling over it.
    recording, failures = _recorded_failures(sched)
    with recording:
        sched._update_stage3_state_after_alloc(req, blocks, num_external_tokens=72)
    ((failed_blocks, reason),) = failures
    assert "TPU_RAIDEN_PREFIX_AWARE_LOAD=1" in reason
    assert failed_blocks == swa_ids
    assert sched.reqs_to_load.pop("dst-1").fail_only is True

    sched._stage3_prefix_aware_load_enabled = True
    req.kv_transfer_params = dict(params)
    # A cold load restores every group.
    assert sched.get_num_new_matched_tokens(req, num_computed_tokens=0) == (200, True)
    assert sched.get_loaded_kv_cache_group_ids(req) == (0, 1, 2)
    # A hit that splits a 128-token page of group 1 restores nothing.
    assert sched.get_num_new_matched_tokens(req, num_computed_tokens=64) == (136, True)
    assert sched.get_loaded_kv_cache_group_ids(req) is None
    # An aligned hit does, and the primary group's table stays whole because
    # that group is pulled whole.
    assert sched.get_num_new_matched_tokens(req, num_computed_tokens=128) == (72, True)
    assert sched.get_loaded_kv_cache_group_ids(req) == (0, 1, 2)
    sched._update_stage3_state_after_alloc(req, blocks, num_external_tokens=72)
    meta = sched.reqs_to_load.pop("dst-1")
    assert (meta.fail_only, meta.skip_tokens) == (False, 128)
    assert meta.local_block_ids == swa_ids
    assert sched.get_loaded_kv_cache_group_ids(req) == (0, 1, 2)

    # A worker reporting the load failed withdraws the claim.
    sched.update_connector_output(
        types.SimpleNamespace(finished_sending=(), failed_recving={"dst-1"})
    )
    assert sched.get_loaded_kv_cache_group_ids(req) is None

    # So does re-entry once the load is over, as a recompute fallback does.
    sched._stage3_exact_load_reqs.add("dst-1")
    req.kv_transfer_params["_remote_kv_processed"] = True
    assert sched.get_num_new_matched_tokens(req, num_computed_tokens=0) == (0, False)
    assert sched.get_loaded_kv_cache_group_ids(req) is None

    # A full local hit loads nothing.
    req.kv_transfer_params = {**params, "num_tokens": 128}
    assert sched.get_num_new_matched_tokens(req, num_computed_tokens=128) == (0, False)
    assert sched.get_loaded_kv_cache_group_ids(req) is None


@pytest.mark.parametrize(
    ("kv_role", "multi_group", "prefix_caching", "flag", "supported", "rejected"),
    [
        # Flag off, or flag on with a tpu-sync client that cannot skip.
        ("kv_consumer", True, True, False, True, True),
        ("kv_consumer", True, True, True, False, True),
        ("kv_consumer", True, True, True, True, False),
        ("kv_consumer", True, False, False, True, False),
        ("kv_consumer", False, True, False, True, False),
        ("kv_producer", True, True, False, True, False),
    ],
)
def test_multi_group_consumer_rejects_prefix_caching_without_prefix_aware_load(
    raiden_pd_env: Any,
    kv_role: str,
    multi_group: bool,
    prefix_caching: bool,
    flag: bool,
    supported: bool,
    rejected: bool,
) -> None:
    groups = [_group("csa", _spec(128))]
    flag_env = "1" if flag else None
    if multi_group:
        raiden_pd_env(
            TPU_RAIDEN_DSV4_ADMISSION="1", TPU_RAIDEN_PREFIX_AWARE_LOAD=flag_env
        )
        groups += [
            _group("swa", _spec(32, sliding_window=128, prefix_cacheable=False)),
            _group("ring", _ring_spec(8)),
        ]
    else:
        # One group does not use DSv4 admission.
        raiden_pd_env(
            TPU_RAIDEN_GLM_ADMISSION="1", TPU_RAIDEN_PREFIX_AWARE_LOAD=flag_env
        )
    kv_cache_config = types.SimpleNamespace(kv_cache_groups=groups)
    vllm_config = _make_vllm_config(
        block_size=128, kv_role=kv_role, enable_prefix_caching=prefix_caching
    )

    def _build() -> tpu_connector.TPURaidenConnector:
        return tpu_connector.TPURaidenConnector(
            vllm_config, tpu_connector.KVConnectorRole.SCHEDULER, kv_cache_config
        )

    with patch.object(
        tpu_connector, "_prefix_aware_load_supported", return_value=supported
    ):
        if rejected:
            with pytest.raises(ValueError, match="TPU_RAIDEN_PREFIX_AWARE_LOAD=1"):
                _build()
        else:
            assert _build().connector_scheduler is not None


def test_dsv4_config_check_rejects_prefix_caching_before_model_load(
    raiden_pd_env: Any,
) -> None:
    """The check the platform runs on the parsed config, with no connector."""
    consumer = _make_vllm_config(kv_role="kv_consumer", enable_prefix_caching=True)
    raiden_pd_env(TPU_RAIDEN_DSV4_ADMISSION="1")
    with pytest.raises(ValueError, match="--no-enable-prefix-caching"):
        validate_raiden_pd_config(consumer)
    # Producers, replicas without prefix caching, and other admissions pass.
    validate_raiden_pd_config(
        _make_vllm_config(kv_role="kv_producer", enable_prefix_caching=True)
    )
    validate_raiden_pd_config(_make_vllm_config(kv_role="kv_consumer"))
    raiden_pd_env(TPU_RAIDEN_GLM_ADMISSION="1")
    validate_raiden_pd_config(consumer)

    raiden_pd_env(TPU_RAIDEN_DSV4_ADMISSION="1", TPU_RAIDEN_PREFIX_AWARE_LOAD="1")
    with patch.object(tpu_connector, "_prefix_aware_load_supported", return_value=True):
        assert validate_raiden_pd_config(consumer) == "TPU_RAIDEN_DSV4_ADMISSION"
    with (
        patch.object(tpu_connector, "_prefix_aware_load_supported", return_value=False),
        pytest.raises(ValueError, match="dst_skip_bytes"),
    ):
        validate_raiden_pd_config(consumer)


def test_dsv4_prefix_aware_state_after_alloc_and_connector_forwarding(
    raiden_pd_env: Any,
) -> None:
    raiden_pd_env(TPU_RAIDEN_DSV4_ADMISSION="1")
    kv_cache_config = types.SimpleNamespace(
        kv_cache_groups=[
            _group("csa", _spec(128, prefix_cacheable=True)),
            _group("swa", _spec(32, sliding_window=128, prefix_cacheable=False)),
            _group("ring", _ring_spec(8)),
        ],
        prefix_cacheable_group_ids=(0,),
    )
    conn = tpu_connector.TPURaidenConnector(
        _make_vllm_config(block_size=128, kv_role="kv_consumer"),
        tpu_connector.KVConnectorRole.SCHEDULER,
        kv_cache_config,
    )
    sched = conn.connector_scheduler
    assert sched is not None
    sched._stage3_prefix_aware_load_enabled = True
    req = types.SimpleNamespace(
        request_id="dst-ok",
        num_prompt_tokens=301,
        num_computed_tokens=0,
        status=tpu_connector.RequestStatus.FINISHED_LENGTH_CAPPED,
        kv_transfer_params=_load_params("src-ok", 19, 300),
    )
    csa_ids = [20, 21, 22]
    blocks = types.SimpleNamespace(
        get_block_ids=lambda: (csa_ids, list(range(10, 20)), [99])
    )
    assert sched.get_num_new_matched_tokens(req, num_computed_tokens=128) == (172, True)
    assert conn.get_loaded_kv_cache_group_ids(req) == (0, 1, 2)

    sched._update_stage3_state_after_alloc(req, blocks, num_external_tokens=172)
    meta = sched.reqs_to_load["dst-ok"]
    assert meta.fail_only is False
    assert meta.skip_tokens == 128
    # The primary group (CSA) keeps the hit: adopted block 20 is not a target.
    assert meta.local_block_ids == [21, 22]
    assert meta.group_block_ids == [csa_ids, list(range(10, 20)), [99]]
    # The claim holds across the async wait until the request finishes, and
    # the connector then falls back to the base class's answer.
    assert conn.get_loaded_kv_cache_group_ids(req) == (0, 1, 2)
    sched.request_finished(req, csa_ids)
    assert sched.get_loaded_kv_cache_group_ids(req) is None
    assert conn.get_loaded_kv_cache_group_ids(req) == (0,)

    # Every failure reports only the blocks the hit did not adopt, so a
    # shared prefix page is never marked invalid.
    for req_id, flag, external, match, failed_blocks in [
        # The hit ends inside a 128-token CSA page, so it adopted none.
        ("dst-align", True, 236, "not aligned", csa_ids),
        ("dst-flag-off", False, 172, "TPU_RAIDEN_PREFIX_AWARE_LOAD=1", [21, 22]),
        ("dst-over", True, 428, "exceeds the published", csa_ids),
    ]:
        sched._stage3_prefix_aware_load_enabled = flag
        bad_req = types.SimpleNamespace(
            request_id=req_id,
            num_prompt_tokens=301,
            num_computed_tokens=0,
            kv_transfer_params=_load_params(f"src-{req_id}", 19, 300),
        )
        sched._stage3_exact_load_reqs.add(req_id)
        recording, failures = _recorded_failures(sched)
        with recording:
            sched._update_stage3_state_after_alloc(
                bad_req, blocks, num_external_tokens=external
            )
        ((reported, reason),) = failures
        assert match in reason
        assert reported == failed_blocks
        assert sched.reqs_to_load[req_id].fail_only is True
        assert sched.get_loaded_kv_cache_group_ids(bad_req) is None
