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

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from vllm.config import CacheConfig
from vllm.distributed.ec_transfer.ec_connector.example_connector import (
    ECExampleConnectorMetadata,
    MMMeta,
)
from vllm.v1.executor.multiproc_executor import MultiprocExecutor

from vllm_torchtpu.distributed.ec_transfer.tpu_example_connector import (
    TPUECConnectorMetadata,
)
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


def _executor_and_parent(kind, engine_override, worker_overrides):
    """An executor of each kind, and the vLLM class whose
    determine_available_memory it extends."""
    if kind == "multiproc":
        return _make_executor(engine_override, worker_overrides), MultiprocExecutor
    from vllm.v1.executor.ray_executor_v2 import RayExecutorV2

    return _make_ray_executor(engine_override, worker_overrides), RayExecutorV2


@pytest.mark.parametrize("kind", ["multiproc", "ray_v2"])
def test_adopts_the_count_workers_set_after_the_profile_run(kind):
    """Compact-mamba sizing sets the workers' count in determine_available_memory,
    after their profile run, so get_kv_cache_specs found none to copy; every
    executor must copy it after determine_available_memory."""
    executor, parent = _executor_and_parent(kind, None, [5310, 5312])

    with patch.object(parent, "determine_available_memory", return_value=[1 << 30]):
        assert executor.determine_available_memory() == [1 << 30]

    executor.collective_rpc.assert_called_once_with("get_num_gpu_blocks_override")
    assert executor.vllm_config.cache_config.num_gpu_blocks_override == 5310


@pytest.mark.parametrize("kind", ["multiproc", "ray_v2"])
def test_engine_override_is_kept_after_the_profile_run(kind):
    """A count the engine already has (--num-gpu-blocks-override, or one copied
    in get_kv_cache_specs) is not queried again."""
    executor, parent = _executor_and_parent(kind, 1234, [5310, 5312])

    with patch.object(parent, "determine_available_memory", return_value=[1 << 30]):
        executor.determine_available_memory()

    executor.collective_rpc.assert_not_called()
    assert executor.vllm_config.cache_config.num_gpu_blocks_override == 1234


def _make_ec_executor(
    *,
    ec_agg=None,
    is_mm_encoder_only=False,
    runner_type="generate",
    output_rank=0,
):
    executor = TpuMultiprocExecutor.__new__(TpuMultiprocExecutor)
    executor.vllm_config = SimpleNamespace(
        is_mm_encoder_only=is_mm_encoder_only,
        model_config=SimpleNamespace(runner_type=runner_type),
    )
    executor.output_rank = output_rank
    executor.kv_output_aggregator = None
    executor.ec_output_aggregator = ec_agg
    executor.collective_rpc = MagicMock()
    return executor


def _scheduler_output(
    *,
    total_tokens=4,
    ec_meta=None,
    scheduled_encoder_inputs=None,
):
    return SimpleNamespace(
        total_num_scheduled_tokens=total_tokens,
        ec_connector_metadata=ec_meta,
        scheduled_encoder_inputs=scheduled_encoder_inputs or {},
    )


def test_decode_step_skips_ec_aggregation_on_both_execute_and_sample():
    """Pure decode steps have empty EC metadata and collect only output_rank."""
    ec_agg = object()
    executor = _make_ec_executor(ec_agg=ec_agg)
    so = _scheduler_output(ec_meta=TPUECConnectorMetadata())

    executor.execute_model(so, non_block=True)
    executor.sample_tokens(None, non_block=True)

    assert executor.collective_rpc.call_count == 2
    exec_kwargs = executor.collective_rpc.call_args_list[0].kwargs
    sample_kwargs = executor.collective_rpc.call_args_list[1].kwargs
    assert exec_kwargs["ec_output_aggregator"] is None
    assert sample_kwargs["ec_output_aggregator"] is None


@pytest.mark.parametrize(
    "case",
    ["mm_datas", "publish_again", "scheduled_encoder_inputs", "unknown_meta"],
)
def test_ec_active_step_aggregates_on_sample_tokens_only(case):
    """Generation steps with EC work skip execute_model aggregation (which
    always returns None) and keep all-worker aggregation on sample_tokens."""
    ec_agg = object()
    executor = _make_ec_executor(ec_agg=ec_agg)
    scheduled_encoder_inputs = {}
    if case == "mm_datas":
        meta = ECExampleConnectorMetadata()
        meta.add_mm_data(MMMeta.make_meta("img-1", 16))
    elif case == "publish_again":
        meta = TPUECConnectorMetadata()
        meta.publish_again = ["img-2"]
    elif case == "scheduled_encoder_inputs":
        meta = TPUECConnectorMetadata()
        scheduled_encoder_inputs = {"req-0": [0]}
    else:
        meta = object()

    so = _scheduler_output(
        ec_meta=meta, scheduled_encoder_inputs=scheduled_encoder_inputs
    )
    executor.execute_model(so, non_block=True)
    executor.sample_tokens(None, non_block=True)

    exec_kwargs = executor.collective_rpc.call_args_list[0].kwargs
    sample_kwargs = executor.collective_rpc.call_args_list[1].kwargs
    assert exec_kwargs["ec_output_aggregator"] is None
    assert sample_kwargs["ec_output_aggregator"] is ec_agg


def test_batched_steps_preserve_fifo_ec_aggregation_flags():
    """With batch_queue_size > 1, execute_model(N+1) can run before
    sample_tokens(N) or back-to-back steps interleave active and decode steps."""
    ec_agg = object()
    executor = _make_ec_executor(ec_agg=ec_agg)
    load_meta = TPUECConnectorMetadata()
    load_meta.add_mm_data(MMMeta.make_meta("img-1", 16))
    decode_meta = TPUECConnectorMetadata()

    executor.execute_model(_scheduler_output(ec_meta=load_meta), non_block=True)
    executor.execute_model(_scheduler_output(ec_meta=decode_meta), non_block=True)
    executor.sample_tokens(None, non_block=True)
    executor.sample_tokens(None, non_block=True)

    calls = executor.collective_rpc.call_args_list
    assert calls[0].kwargs["ec_output_aggregator"] is None
    assert calls[1].kwargs["ec_output_aggregator"] is None
    assert calls[2].kwargs["ec_output_aggregator"] is ec_agg
    assert calls[3].kwargs["ec_output_aggregator"] is None


@pytest.mark.parametrize(
    ("is_mm_encoder_only", "runner_type", "total_tokens"),
    [
        (True, "generate", 16),
        (False, "pooling", 16),
        (False, "generate", 0),
    ],
)
def test_non_sampling_steps_aggregate_on_execute_model_directly(
    is_mm_encoder_only, runner_type, total_tokens
):
    """Steps without a paired sample_tokens call pass the EC aggregator directly
    to execute_model and do not leave stale entries in the FIFO queue."""
    ec_agg = object()
    executor = _make_ec_executor(
        ec_agg=ec_agg,
        is_mm_encoder_only=is_mm_encoder_only,
        runner_type=runner_type,
    )
    active_meta = TPUECConnectorMetadata()
    active_meta.publish_again = ["img-1"]
    idle_meta = TPUECConnectorMetadata()

    executor.execute_model(
        _scheduler_output(total_tokens=total_tokens, ec_meta=active_meta),
        non_block=True,
    )
    executor.execute_model(
        _scheduler_output(total_tokens=total_tokens, ec_meta=idle_meta),
        non_block=True,
    )

    calls = executor.collective_rpc.call_args_list
    assert calls[0].kwargs["ec_output_aggregator"] is ec_agg
    assert calls[1].kwargs["ec_output_aggregator"] is None
    assert not getattr(executor, "_pending_sample_ec_agg", ())


def test_sample_tokens_defaults_to_safe_aggregation_when_queue_is_empty():
    ec_agg = object()
    executor = _make_ec_executor(ec_agg=ec_agg)

    executor.sample_tokens(None)

    assert executor.collective_rpc.call_args.kwargs["ec_output_aggregator"] is ec_agg
