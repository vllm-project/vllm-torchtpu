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
"""SRPT / sibling hold stacked on the pipeline chunk scheduler
(`pp_prefill_spacing_scheduler`): the class order, the platform's
recognition of it, and the chunk clipping it inherits."""

from types import SimpleNamespace

from vllm.v1.core.sched.scheduler import Scheduler

from tests.test_pp_chunk_scheduler import _model, _request, _scheduler
from vllm_torchtpu.core import pp_chunk_scheduler, pp_prefill_spacing_scheduler
from vllm_torchtpu.core.pp_chunk_scheduler import TpuPipelineChunkScheduler
from vllm_torchtpu.core.prefill_spacing_scheduler import (
    SyncPrefillSpacingScheduler,
    _PrefillSpacingMixin,
)
from vllm_torchtpu.core.prefix_aware_scheduler import _PrefixAwareMixin

Composed = pp_prefill_spacing_scheduler.SyncPrefillSpacingPipelineChunkScheduler


def test_policy_runs_before_chunk_sizing_before_vllm():
    mro = Composed.__mro__
    order = [
        mro.index(c)
        for c in (
            SyncPrefillSpacingScheduler,
            _PrefillSpacingMixin,
            _PrefixAwareMixin,
            TpuPipelineChunkScheduler,
            Scheduler,
        )
    ]
    assert order == sorted(order)
    # The chunk clip and the step prelude are the pipeline scheduler's.
    assert Composed._mamba_block_aligned_split is (
        TpuPipelineChunkScheduler._mamba_block_aligned_split
    )
    assert Composed.update_from_output is SyncPrefillSpacingScheduler.update_from_output


def test_platform_recognizes_the_composed_scheduler():
    assert pp_prefill_spacing_scheduler.SCHEDULER_CLS in (
        pp_chunk_scheduler.PIPELINE_CHUNK_SCHEDULERS
    )
    cfg = SimpleNamespace(
        parallel_config=SimpleNamespace(pipeline_parallel_size=8),
        scheduler_config=SimpleNamespace(
            scheduler_cls=pp_prefill_spacing_scheduler.SCHEDULER_CLS
        ),
    )
    assert pp_chunk_scheduler.uses_dynamic_chunks(cfg)
    cfg.parallel_config.pipeline_parallel_size = 1
    assert not pp_chunk_scheduler.uses_dynamic_chunks(cfg)


def test_inherited_chunk_clip():
    # The pipeline scheduler's state on a composed instance clips alike.
    plain = _scheduler(cost=_model())
    composed = Composed.__new__(Composed)
    composed.__dict__.update(plain.__dict__)
    got = composed._mamba_block_aligned_split(_request(16384, 65536), 16384)
    assert got == plain._mamba_block_aligned_split(_request(16384, 65536), 16384)
    assert composed._clips == 1
