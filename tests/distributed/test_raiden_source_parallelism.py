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
"""TPU_RAIDEN_SOURCE_PARALLELISM: a GLM DCP decode (TP16 / DCP8) pulling from a
PP8 prefill, whose Stage-3 source count (8 stages) is not the decode's own
TPU_RAIDEN_TRANSFER_PARALLELISM (16), and the TP > DCP admission it needs."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from .test_tpu_connector import _MOD, _make_raiden_worker

STAGES = "9,10,10,10,10,10,10,9"


def _meta(src_parallelism):
    return SimpleNamespace(
        src_parallelism=src_parallelism,
        src_job_name="prefill",
        src_engine_id="p",
        src_data_replica_idx=0,
    )


def _decode(monkeypatch, tp_rank=0):
    monkeypatch.setenv("TPU_RAIDEN_TRANSFER_PARALLELISM", "16")
    worker = _make_raiden_worker(
        is_producer=False, tp_rank=tp_rank, tp_size=16, block_size=256
    )
    worker.vllm_config.parallel_config.decode_context_parallel_size = 8
    monkeypatch.setattr(worker, "_new_raiden_id", lambda fields: fields)
    return worker


def test_unset_keeps_the_decode_transfer_parallelism(monkeypatch):
    monkeypatch.delenv("TPU_RAIDEN_SOURCE_PARALLELISM", raising=False)
    worker = _decode(monkeypatch)
    with pytest.raises(ValueError, match="source=8, destination=16"):
        worker._stage3_source_work_units(_meta(8))
    assert len(worker._stage3_source_work_units(_meta(16))) == 16


def test_set_pulls_every_pp_stage(monkeypatch):
    monkeypatch.setenv("TPU_RAIDEN_SOURCE_PARALLELISM", "8")
    worker = _decode(monkeypatch)
    units = worker._stage3_source_work_units(_meta(8))
    assert [unit["job_replica_id"] for unit in units] == [
        f"p-rank{rank}" for rank in range(8)
    ]
    with pytest.raises(ValueError, match="TPU_RAIDEN_SOURCE_PARALLELISM=8"):
        worker._stage3_source_work_units(_meta(16))


def test_registration_refusals(monkeypatch):
    monkeypatch.setenv("TPU_RAIDEN_SOURCE_PARALLELISM", "8")
    producer = _make_raiden_worker(is_producer=True, tp_rank=0, tp_size=1)
    with pytest.raises(ValueError, match="consumer-only"):
        producer._validate_source_parallelism_registration(8)

    worker = _decode(monkeypatch)
    with (
        patch(f"{_MOD}._use_raiden_glm_admission", return_value=False),
        pytest.raises(ValueError, match="TPU_RAIDEN_GLM_ADMISSION=1"),
    ):
        worker._validate_source_parallelism_registration(16)
    with (
        patch(f"{_MOD}._use_raiden_glm_admission", return_value=True),
        patch(f"{_MOD}._raiden_glm_dcp_identity", return_value=False),
        patch(f"{_MOD}._use_raiden_dsv4_admission", return_value=False),
        patch(f"{_MOD}._use_per_stage_pool_tags", return_value=True),
    ):
        worker._stage3_kimi = False
        monkeypatch.setenv("TPU_RAIDEN_PRODUCER_STAGE_LAYERS", "")
        with pytest.raises(ValueError, match="counts pipeline"):
            worker._validate_source_parallelism_registration(16)
        monkeypatch.setenv("TPU_RAIDEN_PRODUCER_STAGE_LAYERS", "39,39")
        with pytest.raises(ValueError, match="stages=2"):
            worker._validate_source_parallelism_registration(16)
        monkeypatch.setenv("TPU_RAIDEN_PRODUCER_STAGE_LAYERS", STAGES)
        assert worker._validate_source_parallelism_registration(16) == 8


@pytest.mark.parametrize("tp_rank", [0, 7, 8, 15])
def test_tp16_dcp8_decode_is_admitted(monkeypatch, tp_rank):
    """vLLM forms DCP groups from consecutive TP ranks: worker tp_rank holds
    DCP shard tp_rank % 8, the unit its producer spans are routed to."""
    worker = _decode(monkeypatch, tp_rank=tp_rank)
    with (
        patch(f"{_MOD}._raiden_glm_dcp_identity", return_value=False),
        patch("vllm_torchtpu.distributed.dcp.get_dcp_rank", return_value=tp_rank % 8),
    ):
        assert worker._raiden_glm_admission_topology() == "tp16dcp8_decode"
    with (
        patch(f"{_MOD}._raiden_glm_dcp_identity", return_value=False),
        patch(
            "vllm_torchtpu.distributed.dcp.get_dcp_rank",
            return_value=(tp_rank + 1) % 8,
        ),
        pytest.raises(ValueError, match="dcp_rank == tp_rank % dcp_size"),
    ):
        worker._raiden_glm_admission_topology()


def _glm_decode_patches():
    return (
        patch(f"{_MOD}._use_raiden_glm_admission", return_value=True),
        patch(f"{_MOD}._raiden_glm_dcp_identity", return_value=False),
        patch(f"{_MOD}._use_raiden_dsv4_admission", return_value=False),
        patch(f"{_MOD}._use_per_stage_pool_tags", return_value=True),
    )


@pytest.mark.parametrize(
    "tp, dcp, pp, message",
    [
        (16, 1, 1, "decode_context_parallel_size > 1"),  # not a DCP decode
        (16, 6, 1, "dividing tensor_parallel_size"),  # DCP does not divide TP
        (16, 8, 2, "pipeline=True"),  # a pipeline decode
    ],
)
def test_registration_refuses_a_non_dcp_or_pipeline_decode(
    monkeypatch, tp, dcp, pp, message
):
    monkeypatch.setenv("TPU_RAIDEN_SOURCE_PARALLELISM", "8")
    monkeypatch.setenv("TPU_RAIDEN_PRODUCER_STAGE_LAYERS", STAGES)
    worker = _make_raiden_worker(
        is_producer=False, tp_rank=0, tp_size=tp, pp_size=pp, block_size=256
    )
    worker.vllm_config.parallel_config.decode_context_parallel_size = dcp
    worker._stage3_kimi = False
    p1, p2, p3, p4 = _glm_decode_patches()
    with p1, p2, p3, p4, pytest.raises(ValueError, match=message):
        worker._validate_source_parallelism_registration(16)


def test_registration_unset_is_a_no_op(monkeypatch):
    monkeypatch.delenv("TPU_RAIDEN_SOURCE_PARALLELISM", raising=False)
    producer = _make_raiden_worker(is_producer=True, tp_rank=0, tp_size=1)
    assert producer._validate_source_parallelism_registration(8) == 0


@pytest.mark.parametrize("shards, ok", [(8, True), (16, True), (24, True), (12, False)])
def test_glm_dcp_destination_admits_whole_dcp_lanes(shards, ok):
    """A PP TP1 producer feeding a DCP8 destination: TPU_RAIDEN_DST_SHARDS must
    be a whole number of DCP lanes (16 = TP16/DCP8); 12 is refused."""
    worker = _make_raiden_worker(tp_rank=0, tp_size=1, pp_size=8, block_size=256)
    worker.vllm_config.kv_transfer_config.kv_connector_extra_config = {
        "destination_decode_context_parallel_size": 8,
        "destination_cp_kv_cache_interleave_size": 256,
    }
    with patch(f"{_MOD}._raiden_dst_shards", return_value=shards):
        if ok:
            worker._validate_glm_dcp_destination("supported")
        else:
            with pytest.raises(ValueError, match="destination DCP size must divide"):
                worker._validate_glm_dcp_destination("supported")
