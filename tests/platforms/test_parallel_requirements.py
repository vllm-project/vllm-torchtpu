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
"""Unit tests for models/parallel_requirements.py and dp_collectives binding."""

from __future__ import annotations

from types import SimpleNamespace

from vllm_torchtpu.models.parallel_requirements import requires_dp_collectives
from vllm_torchtpu.worker.tpu_rank_binding import get_tpu_worker_binding


def _cfg(
    *,
    ep: bool = False,
    arch: str | None = "LlamaForCausalLM",
    additional_config: dict | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        parallel_config=SimpleNamespace(enable_expert_parallel=ep),
        model_config=None if arch is None else SimpleNamespace(architecture=arch),
        additional_config={} if additional_config is None else additional_config,
    )


def test_requires_dp_collectives_for_ep_and_dp_embeddings():
    assert requires_dp_collectives(_cfg(ep=True)) is True
    assert requires_dp_collectives(_cfg(ep=False)) is False
    assert requires_dp_collectives(_cfg(ep=False, arch=None)) is False

    dp_emb = {"qwen4_exp": {"engram_config": {"embedding_across_dp": True}}}
    assert (
        requires_dp_collectives(
            _cfg(ep=False, arch="Qwen4ExpForCausalLM", additional_config=dp_emb)
        )
        is True
    )
    assert (
        requires_dp_collectives(
            _cfg(
                ep=False,
                arch="Qwen4ExpForConditionalGeneration",
                additional_config=dp_emb,
            )
        )
        is True
    )
    assert (
        requires_dp_collectives(
            _cfg(ep=False, arch="LlamaForCausalLM", additional_config=dp_emb)
        )
        is False
    )


def test_worker_binding_uses_unified_dp_world_when_dp_collectives_enabled():
    pc = SimpleNamespace(
        world_size=2,
        prefill_context_parallel_size=1,
        data_parallel_size=2,
        data_parallel_size_local=None,
        data_parallel_index=1,
        data_parallel_rank_local=None,
        enable_expert_parallel=False,
        local_world_size=2,
    )
    unified = get_tpu_worker_binding(
        pc, rank=0, local_rank=0, env={}, dp_collectives=True
    )
    isolated = get_tpu_worker_binding(
        pc, rank=0, local_rank=0, env={}, dp_collectives=False
    )
    assert unified.world_size == 4
    assert unified.rank == 2
    assert isolated.world_size == 2
    assert isolated.rank == 0
