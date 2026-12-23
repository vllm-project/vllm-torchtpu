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
"""Emitter: the parallel-config log line."""

from __future__ import annotations

import json
from types import SimpleNamespace

from vllm.config import ParallelConfig

from tests.log_capture import captured_records
from vllm_torchtpu.telemetry import placement_emitter as emitter


def parallel_config(**kw):
    # Every field has its own value, so two fields read the wrong way round
    # cannot pass.
    base = dict(
        tensor_parallel_size=4,
        pipeline_parallel_size=2,
        data_parallel_size=3,
        enable_expert_parallel=True,
        prefill_context_parallel_size=5,
        decode_context_parallel_size=6,
        world_size=40,
        nnodes=7,
    )
    base.update(kw)
    return SimpleNamespace(**base)


def published_payloads(vllm_config):
    with captured_records(emitter.logger) as records:
        emitter.publish_placement(vllm_config)
    lines = [r.getMessage() for r in records]
    assert all(line.startswith("rank_placement ") for line in lines)
    return [json.loads(line.split(" ", 1)[1]) for line in lines]


def test_parallel_summary_mirrors_parallel_config():
    summary = emitter.parallel_summary(parallel_config())
    assert summary.to_dict() == {
        "tensor_parallel_size": 4,
        "pipeline_parallel_size": 2,
        "data_parallel_size": 3,
        "enable_expert_parallel": True,
        "prefill_context_parallel_size": 5,
        "decode_context_parallel_size": 6,
        "world_size": 40,
        "nnodes": 7,
    }


def test_parallel_summary_reads_vllm_parallel_config_at_the_pin():
    """Every field is read from the real ParallelConfig, so a rename at a pin
    bump fails here rather than at server startup."""
    config = ParallelConfig(
        tensor_parallel_size=4,
        pipeline_parallel_size=3,
        data_parallel_size=5,
        enable_expert_parallel=True,
        prefill_context_parallel_size=2,
        decode_context_parallel_size=8,
    )
    summary = emitter.parallel_summary(config).to_dict()
    assert summary == {name: getattr(config, name) for name in summary}
    assert summary == {
        "tensor_parallel_size": 4,
        "pipeline_parallel_size": 3,
        "data_parallel_size": 5,
        "enable_expert_parallel": True,
        "prefill_context_parallel_size": 2,
        "decode_context_parallel_size": 8,
        "world_size": 24,
        "nnodes": 1,
    }


def test_publish_logs_the_engine_config_as_one_json_line():
    config = SimpleNamespace(parallel_config=parallel_config())
    payloads = published_payloads(config)
    assert payloads == [
        {"parallel": emitter.parallel_summary(parallel_config()).to_dict()}
    ]


def test_world_size_counts_one_engine_not_data_parallel_replicas():
    """At the pinned vLLM, world_size is PP x TP x PCP; DP replicas are separate
    engines, and DCP does not change it."""
    config = ParallelConfig(
        tensor_parallel_size=2,
        pipeline_parallel_size=2,
        data_parallel_size=4,
        decode_context_parallel_size=2,
    )
    summary = emitter.parallel_summary(config)
    assert summary.world_size == 4
    assert summary.data_parallel_size == 4
