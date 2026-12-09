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

from unittest.mock import MagicMock, patch

import pytest
from vllm.config import CacheConfig
from vllm.v1.executor.multiproc_executor import MultiprocExecutor

from vllm_torchtpu.executors.tpu_multiproc_executor import TpuMultiprocExecutor

# Sentinel returned by the parent get_kv_cache_specs; the override plumbing must
# pass this through unchanged.
_SPECS = [{"layer": MagicMock()}]


def _make_executor(engine_override, worker_overrides, pipeline_parallel_size=1):
    """Build an executor without running __init__, with a mocked engine
    cache_config and a collective_rpc that returns the per-worker overrides."""
    executor = TpuMultiprocExecutor.__new__(TpuMultiprocExecutor)
    executor.vllm_config = MagicMock()
    executor.vllm_config.cache_config = MagicMock(spec=CacheConfig)
    executor.vllm_config.cache_config.num_gpu_blocks_override = engine_override
    executor.vllm_config.parallel_config.world_size = len(worker_overrides)
    executor.vllm_config.parallel_config.pipeline_parallel_size = pipeline_parallel_size
    executor.collective_rpc = MagicMock(return_value=worker_overrides)
    return executor


@patch.object(MultiprocExecutor, "get_kv_cache_specs", return_value=_SPECS)
def test_copies_override_from_workers_when_engine_unset(mock_super):
    """Engine override is None -> copy the agreed worker value to the engine."""
    executor = _make_executor(engine_override=None, worker_overrides=[5428, 5428, 5428])

    specs = executor.get_kv_cache_specs()

    assert specs is _SPECS
    executor.collective_rpc.assert_called_once_with("get_num_gpu_blocks_override")
    assert executor.vllm_config.cache_config.num_gpu_blocks_override == 5428


@patch.object(MultiprocExecutor, "get_kv_cache_specs", return_value=_SPECS)
def test_does_not_overwrite_existing_engine_override(mock_super):
    """A user-supplied engine override (e.g. --num-gpu-blocks-override) wins;
    the worker value is never queried."""
    executor = _make_executor(engine_override=1234, worker_overrides=[5428, 5428, 5428])

    specs = executor.get_kv_cache_specs()

    assert specs is _SPECS
    executor.collective_rpc.assert_not_called()
    assert executor.vllm_config.cache_config.num_gpu_blocks_override == 1234


@patch.object(MultiprocExecutor, "get_kv_cache_specs", return_value=_SPECS)
def test_raises_when_workers_disagree(mock_super):
    """Workers must agree on the override; a mismatch is a sizing bug, not
    something to silently pick one of. 5428 -> 6840 is 26%, far outside the
    relative tolerance."""
    executor = _make_executor(engine_override=None, worker_overrides=[5428, 6840, 5428])

    with pytest.raises(ValueError, match="workers disagree"):
        executor.get_kv_cache_specs()


@patch.object(MultiprocExecutor, "get_kv_cache_specs", return_value=_SPECS)
def test_small_blocks_tolerate_measurement_jitter(mock_super):
    """The tolerance must scale with the block count.

    Workers size the pool from their own measured free HBM, so the counts
    never match exactly. With a small per-block size the same ~0.02 GiB of
    allocator jitter is hundreds of blocks: these are the eight values
    observed serving Kimi-Linear-48B at TP=8 (~140 KiB/block), a spread of
    158. Against an absolute tolerance of 4 this fails 100% of the time, so
    the model cannot be served at all, while Kimi-K3 (~14 MiB/block) passes
    on the same code because the identical jitter is only a few blocks."""
    observed = [551506, 551425, 551415, 551403, 551426, 551358, 551348, 551356]
    executor = _make_executor(engine_override=None, worker_overrides=observed)

    specs = executor.get_kv_cache_specs()

    assert specs is _SPECS
    # Smallest budget wins, so no worker is asked for more than it measured.
    assert executor.vllm_config.cache_config.num_gpu_blocks_override == 551348


@patch.object(MultiprocExecutor, "get_kv_cache_specs", return_value=_SPECS)
def test_absolute_floor_applies_to_tiny_block_counts(mock_super):
    """The relative tolerance must not shrink below the absolute floor: at
    100 blocks 0.5% rounds to 0, which would demand exact agreement."""
    executor = _make_executor(engine_override=None, worker_overrides=[100, 102, 101])

    specs = executor.get_kv_cache_specs()

    assert specs is _SPECS
    assert executor.vllm_config.cache_config.num_gpu_blocks_override == 100


@patch.object(MultiprocExecutor, "get_kv_cache_specs", return_value=_SPECS)
def test_no_override_when_workers_return_none(mock_super):
    """If no worker computed an override (uniform sizing skipped), the engine
    stays None and vLLM falls back to its own num_blocks computation."""
    executor = _make_executor(engine_override=None, worker_overrides=[None, None, None])

    specs = executor.get_kv_cache_specs()

    assert specs is _SPECS
    assert executor.vllm_config.cache_config.num_gpu_blocks_override is None


@patch.object(MultiprocExecutor, "get_kv_cache_specs", return_value=_SPECS)
def test_pipeline_stages_may_disagree_and_the_smallest_stage_wins(mock_super):
    """Each pipeline stage holds different layers, so its workers measure a
    different count; vLLM sizes every stage's pool to the minimum."""
    executor = _make_executor(
        engine_override=None,
        worker_overrides=[100, 100, 100, 100] + [80, 80, 80, 80],
        pipeline_parallel_size=2,
    )

    specs = executor.get_kv_cache_specs()

    assert specs is _SPECS
    assert executor.vllm_config.cache_config.num_gpu_blocks_override == 80


@patch.object(MultiprocExecutor, "get_kv_cache_specs", return_value=_SPECS)
def test_workers_within_a_pipeline_stage_must_still_agree(mock_super):
    executor = _make_executor(
        engine_override=None,
        worker_overrides=[100, 100, 100, 150] + [80, 80, 80, 80],
        pipeline_parallel_size=2,
    )

    with pytest.raises(ValueError, match="workers disagree"):
        executor.get_kv_cache_specs()


@patch.object(MultiprocExecutor, "get_kv_cache_specs", return_value=_SPECS)
def test_pipeline_stage_without_an_override_is_rejected(mock_super):
    """vLLM applies the override to every stage, so a stage that set none
    (no attention or no mamba layers in it) has no measured capacity for
    the value the others computed."""
    executor = _make_executor(
        engine_override=None,
        worker_overrides=[None, None] + [80, 81],
        pipeline_parallel_size=2,
    )

    with pytest.raises(ValueError, match=r"stage\(s\) \[0\] set no"):
        executor.get_kv_cache_specs()


@patch.object(MultiprocExecutor, "get_kv_cache_specs", return_value=_SPECS)
def test_pipeline_stages_without_any_override_leave_it_unset(mock_super):
    executor = _make_executor(
        engine_override=None,
        worker_overrides=[None, None, None, None],
        pipeline_parallel_size=2,
    )

    executor.get_kv_cache_specs()

    assert executor.vllm_config.cache_config.num_gpu_blocks_override is None


def _make_ray_executor(engine_override, worker_overrides):
    """Same shape as _make_executor but for the Ray multi-host executor."""
    from vllm_torchtpu.executors.ray_distributed_executor_v2 import (
        RayDistributedExecutorV2,
    )

    executor = RayDistributedExecutorV2.__new__(RayDistributedExecutorV2)
    executor.vllm_config = MagicMock()
    executor.vllm_config.cache_config = MagicMock(spec=CacheConfig)
    executor.vllm_config.cache_config.num_gpu_blocks_override = engine_override
    executor.vllm_config.parallel_config.world_size = len(worker_overrides)
    executor.vllm_config.parallel_config.pipeline_parallel_size = 1
    executor.collective_rpc = MagicMock(return_value=worker_overrides)
    return executor


def test_ray_executor_tolerates_measurement_jitter():
    """Regression for dev build 155: the Ray multi-host executor demanded
    EXACT agreement (assert len(set(overrides)) == 1) while the multiproc
    executor already tolerated jitter. Kimi-K3 at TP=32 landed 6456..6459
    (~14 MiB blocks, a 3-block spread from per-worker HBM measurement) and
    the whole engine start died on the bare assert."""
    from vllm.v1.executor.ray_executor_v2 import RayExecutorV2

    observed = [6459, 6456] * 16
    executor = _make_ray_executor(engine_override=None, worker_overrides=observed)
    with patch.object(RayExecutorV2, "get_kv_cache_specs", return_value=_SPECS):
        specs = executor.get_kv_cache_specs()

    assert specs is _SPECS
    # Smallest budget wins, so no worker is asked for more than it measured.
    assert executor.vllm_config.cache_config.num_gpu_blocks_override == 6456


def test_ray_executor_raises_on_real_disagreement():
    from vllm.v1.executor.ray_executor_v2 import RayExecutorV2

    executor = _make_ray_executor(
        engine_override=None, worker_overrides=[6456, 8000] * 16
    )
    with (
        patch.object(RayExecutorV2, "get_kv_cache_specs", return_value=_SPECS),
        pytest.raises(ValueError, match="workers disagree"),
    ):
        executor.get_kv_cache_specs()


def _cached_reqs(token_lists, num_output_tokens, scheduled_last_step=()):
    """CachedRequestData as the scheduler builds it: `all_token_ids` holds a
    copy of the whole list for each request the previous step did not run."""
    from vllm.v1.core.sched.output import CachedRequestData

    req_ids = list(token_lists)
    return CachedRequestData(
        req_ids=req_ids,
        resumed_req_ids=set(),
        new_token_ids=[],
        all_token_ids={
            r: list(ids)
            for r, ids in token_lists.items()
            if r not in scheduled_last_step
        },
        new_block_ids=[None] * len(req_ids),
        num_computed_tokens=[len(ids) for ids in token_lists.values()],
        num_output_tokens=[num_output_tokens[r] for r in req_ids],
    )


def _runner_reads(cached):
    """What GPUModelRunner._update_states reads from `all_token_ids` for a
    request missing from the persistent batch (async scheduling)."""
    reads = {}
    for i, req_id in enumerate(cached.req_ids):
        n = cached.num_output_tokens[i]
        if req_id in cached.all_token_ids and n > 0:
            reads[req_id] = cached.all_token_ids[req_id][-n:]
    return reads


def test_trim_keeps_exactly_what_the_runner_reads():
    from vllm_torchtpu.executors.tpu_multiproc_executor import _trim_resumed_token_ids

    prompt = list(range(100_000, 220_000))
    token_lists = {
        "held-prefill": prompt,
        "resumed-decode": prompt + [7, 8, 9],
        "short-with-placeholders": [1, 2],
        "ran-last-step": prompt + [5],
    }
    # 5 output slots for a 2-token list: the runner's slice is the whole list.
    num_output = {
        "held-prefill": 0,
        "resumed-decode": 3,
        "short-with-placeholders": 5,
        "ran-last-step": 1,
    }
    whole = _cached_reqs(token_lists, num_output, scheduled_last_step={"ran-last-step"})
    trimmed = _cached_reqs(
        token_lists, num_output, scheduled_last_step={"ran-last-step"}
    )
    scheduler_output = MagicMock(scheduled_cached_reqs=trimmed)

    _trim_resumed_token_ids(scheduler_output)

    assert _runner_reads(trimmed) == _runner_reads(whole)
    assert trimmed.all_token_ids == {
        "held-prefill": [],
        "resumed-decode": [7, 8, 9],
        "short-with-placeholders": [1, 2],
    }


def test_trim_shrinks_the_broadcast_payload():
    import pickle

    from vllm_torchtpu.executors.tpu_multiproc_executor import _trim_resumed_token_ids

    cached = _cached_reqs({"held-prefill": list(range(118_000))}, {"held-prefill": 0})
    before = len(pickle.dumps(cached))
    _trim_resumed_token_ids(MagicMock(scheduled_cached_reqs=cached))

    assert before > 300_000
    assert len(pickle.dumps(cached)) < 1_000


@pytest.mark.parametrize(
    "enabled, kv_transfer_config, expected",
    [(False, None, False), (True, None, True), (True, MagicMock(), False)],
)
def test_trim_only_when_enabled_and_no_kv_connector(
    monkeypatch, enabled, kv_transfer_config, expected
):
    from vllm_torchtpu.executors import tpu_multiproc_executor as executor_module

    monkeypatch.setenv("VLLM_TPU_TRIM_RESUMED_TOKEN_IDS", "1" if enabled else "0")
    vllm_config = MagicMock(kv_transfer_config=kv_transfer_config)

    assert executor_module._may_trim_resumed_token_ids(vllm_config) is expected


@pytest.mark.parametrize("trim", [False, True])
def test_execute_model_trims_before_the_broadcast(trim):
    executor = TpuMultiprocExecutor.__new__(TpuMultiprocExecutor)
    executor._trim_resumed_ids = trim
    cached = _cached_reqs({"held-prefill": [1, 2, 3]}, {"held-prefill": 0})
    scheduler_output = MagicMock(scheduled_cached_reqs=cached)
    broadcast = []  # the lists as the parent's execute_model sends them

    def send(output, non_block):
        broadcast.append(dict(output.scheduled_cached_reqs.all_token_ids))
        return "output"

    with patch.object(MultiprocExecutor, "execute_model", side_effect=send) as mock:
        assert executor.execute_model(scheduler_output) == "output"

    mock.assert_called_once_with(scheduler_output, False)
    assert broadcast == [{"held-prefill": [] if trim else [1, 2, 3]}]
