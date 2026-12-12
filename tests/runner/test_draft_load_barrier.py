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
"""The draft load barrier: ranks meet on the gloo world group before the draft
model load, with vLLM's CPU distributed timeout when it is set, and the CPU
collective timeout reaches the world group from the same vLLM option. Every
pipeline stage joins it, not only the last one, which hosts the draft."""

import multiprocessing
import os
import socket
import time
from contextlib import contextmanager, nullcontext
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.distributed as dist
from vllm.config import ParallelConfig

from vllm_torchtpu.runner import tpu_runner
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner
from vllm_torchtpu.worker import tpu_worker
from vllm_torchtpu.worker.tpu_worker import TPUWorker


def _run_barrier(world_size, timeout):
    runner = SimpleNamespace(
        parallel_config=SimpleNamespace(cpu_distributed_timeout=timeout)
    )
    world = SimpleNamespace(world_size=world_size, rank=0, cpu_group="gloo-world")
    with (
        patch.object(tpu_runner, "get_world_group", return_value=world),
        patch("torch.distributed.barrier") as barrier,
        patch("torch.distributed.monitored_barrier") as monitored,
    ):
        TPUModelRunner._draft_load_barrier(runner)
    return barrier, monitored


def test_single_rank_world_skips_the_barrier():
    barrier, monitored = _run_barrier(1, timedelta(hours=3))
    barrier.assert_not_called()
    monitored.assert_not_called()


def test_without_a_timeout_ranks_meet_on_a_plain_barrier():
    barrier, monitored = _run_barrier(8, None)
    barrier.assert_called_once_with(group="gloo-world")
    monitored.assert_not_called()


def test_with_a_timeout_ranks_meet_on_a_monitored_barrier():
    barrier, monitored = _run_barrier(8, timedelta(seconds=10800))
    barrier.assert_not_called()
    monitored.assert_called_once_with(
        group="gloo-world", timeout=timedelta(seconds=10800), wait_all_ranks=True
    )


@pytest.mark.parametrize("seconds", [None, 10800])
def test_the_world_group_gets_the_cpu_timeout_only_when_set(seconds):
    config = ParallelConfig(cpu_distributed_timeout_seconds=seconds)
    expected = {} if seconds is None else {"timeout": timedelta(seconds=seconds)}
    assert tpu_worker._world_group_init_kwargs(config) == expected


def _world_group_init(seconds):
    """Run TPUWorker.init_device on CPU for a one-rank engine whose
    --cpu-distributed-timeout-seconds is `seconds`. Returns the keyword
    arguments of its init_distributed_environment call, and whether the
    worker's vLLM config was the current one during that call."""
    worker = TPUWorker.__new__(TPUWorker)
    worker.vllm_config = MagicMock()
    worker.parallel_config = ParallelConfig(
        tensor_parallel_size=1,
        numa_bind=False,
        cpu_distributed_timeout_seconds=seconds,
    )
    worker.rank = 0
    worker.local_rank = 0
    worker.distributed_init_method = "tcp://127.0.0.1:29500"
    worker.devices = [torch.device("cpu")]
    worker.is_driver_worker = True
    worker.model_runner_cls = MagicMock()

    current = []
    calls = []

    @contextmanager
    def set_current_vllm_config(vllm_config):
        current.append(vllm_config)
        try:
            yield
        finally:
            current.pop()

    def init_distributed_environment(**kwargs):
        calls.append((kwargs, current == [worker.vllm_config]))

    backend = MagicMock(get_worker_distributed_backend=MagicMock(return_value="gloo"))
    with (
        patch.dict(os.environ),
        patch("vllm.platforms.current_platform", backend),
        patch.object(tpu_worker, "set_current_vllm_config", set_current_vllm_config),
        patch.object(
            tpu_worker, "init_distributed_environment", init_distributed_environment
        ),
        patch.object(
            tpu_worker, "pcp_topology_order", side_effect=lambda *_, **__: nullcontext()
        ),
        patch.object(tpu_worker, "ensure_model_parallel_initialized"),
        patch.object(
            tpu_worker,
            "get_pp_group",
            return_value=SimpleNamespace(is_first_rank=True, is_last_rank=True),
        ),
        patch.object(tpu_worker, "TPUModelRunner"),
        patch.object(tpu_worker.vllm_utils, "report_usage_stats"),
    ):
        for key in (
            "DEBUG_TPU_LOCAL_RANK_OFFSET",
            "LOCAL_WORLD_SIZE",
            "TPU_LOCAL_RANK_OFFSET",
            "TPU_MULTIHOST_BACKEND",
            "TPU_VISIBLE_DEVICE_PATHS",
            "VLLM_TPU_DEVICE_ORDER",
        ):
            os.environ.pop(key, None)
        worker.init_device()
    (call,) = calls
    return call


@pytest.mark.parametrize("seconds", [None, 10800])
def test_init_device_hands_the_timeout_to_the_world_group(seconds):
    """init_device passes vLLM's CPU timeout to init_distributed_environment,
    with the worker's vLLM config current, and no timeout when the option is
    unset, so the world TCPStore keeps torch's 30 min default. The world
    group's gloo cpu_group takes its timeout from the vLLM config either way
    (the two-rank test below)."""
    kwargs, config_current = _world_group_init(seconds)
    if seconds is None:
        assert "timeout" not in kwargs
    else:
        assert kwargs["timeout"] == timedelta(seconds=seconds)
    assert kwargs["backend"] == "gloo"
    assert config_current


class _Spec:
    def __init__(self, method):
        self.method = method

    def use_eagle(self):
        return self.method in ("eagle", "eagle3", "mtp")


def _barrier_calls_per_stage(method, num_stages=8):
    """Run the pre-draft-load step on a fake world of pipeline stages, with
    the runner's own drafter predicates: only the last stage hosts the draft.
    Returns the barrier calls per stage and which stages host the draft."""
    calls = [0] * num_stages
    hosts_draft = []
    for pp_rank in range(num_stages):
        stage = SimpleNamespace(
            speculative_config=None if method is None else _Spec(method),
            _pp_is_last=pp_rank == num_stages - 1,
        )
        hosts_draft.append(TPUModelRunner._is_async_drafter.fget(stage))

        def barrier(pp_rank=pp_rank):
            calls[pp_rank] += 1

        stage._draft_load_barrier = barrier
        TPUModelRunner._maybe_draft_load_barrier(stage)
    return calls, hosts_draft


@pytest.mark.parametrize("method", ["mtp", "eagle3", "dflash"])
def test_every_pipeline_stage_joins_the_draft_load_barrier(method):
    # A world-group barrier that only the last stage entered would leave it
    # waiting for the other stages, which never arrive.
    calls, hosts_draft = _barrier_calls_per_stage(method)
    assert calls == [1] * 8
    assert hosts_draft == [False] * 7 + [True]


@pytest.mark.parametrize("method", [None, "ngram"])
def test_no_draft_load_barrier_without_a_hidden_state_drafter(method):
    calls, hosts_draft = _barrier_calls_per_stage(method)
    assert calls == [0] * 8
    assert hosts_draft == [False] * 8


class _AfterTheDrafter(Exception):
    """Raised by load_model's first call after the drafter block."""


def _load_model_steps(monkeypatch, method, pp_is_last):
    """Run TPUModelRunner.load_model on CPU for one stage of a two-stage
    pipeline, with a stub model loader, until the first call after the
    drafter block. Returns the order of the target load, the draft load
    barrier and the draft load. The runner's own drafter predicates decide
    which stage hosts the draft."""
    steps = []
    real_device = torch.device
    # CPU-only CI runs without torch_tpu registering the "tpu" device backend.
    monkeypatch.setattr(
        torch,
        "device",
        lambda dev, *args, **kwargs: (
            real_device("cpu") if dev == "tpu" else real_device(dev, *args, **kwargs)
        ),
    )

    def load_target(**_):
        steps.append("target load")
        return torch.nn.Linear(1, 1)

    def after_the_drafter(_vllm_config):
        raise _AfterTheDrafter

    loader = SimpleNamespace(load_model=load_target)
    monkeypatch.setattr(tpu_runner, "get_tpu_quantization_config", lambda _: None)
    monkeypatch.setattr(tpu_runner, "get_model_loader", lambda _: loader)
    monkeypatch.setattr(
        tpu_runner, "set_vllm_model_wrapper_context", lambda **_: nullcontext()
    )
    monkeypatch.setattr(
        tpu_runner, "set_current_vllm_config", lambda *_, **__: nullcontext()
    )
    monkeypatch.setattr(
        tpu_runner.moe_skip_policy, "bf16_policy_scope", lambda _: nullcontext()
    )
    monkeypatch.setattr(tpu_runner.expert_placement, "reset_model_state", lambda: None)
    monkeypatch.setattr(tpu_runner, "validate_online_fp8", lambda *_: None)
    monkeypatch.setattr(
        tpu_runner.dp_vocab_parallel, "check_layers_sharded_over_dp", lambda _: False
    )
    monkeypatch.setattr(
        tpu_runner.rope_in_graph_flag, "in_graph_enabled", after_the_drafter
    )

    runner = TPUModelRunner.__new__(TPUModelRunner)
    runner.device_config = SimpleNamespace(device=None)
    runner.vllm_config = SimpleNamespace(
        device_config=None, quant_config=None, additional_config={}
    )
    # load_model looks the model adapter up by architecture (there is none
    # for None) and hands it to the KV cache manager.
    runner.model_config = SimpleNamespace(quantization=None, architecture=None)
    runner.kv_cache_manager = SimpleNamespace()
    runner.load_config = None
    runner.mesh = None
    runner.lora_config = None
    runner.is_pooling_model = False
    runner.parallel_config = SimpleNamespace(pipeline_parallel_size=2)
    runner.speculative_config = None if method is None else _Spec(method)
    runner._pp_is_last = pp_is_last
    runner.drafter = SimpleNamespace()
    runner._get_sampling_generator = lambda: None
    runner._resolve_bf16_moe_skip_policy = lambda: None
    runner._prompt_logprobs_unsupported_reason = lambda: None
    runner._draft_load_barrier = lambda: steps.append("barrier")
    runner._load_async_drafter = lambda: steps.append("draft load")
    runner._relayout_tables = lambda _model: None
    with pytest.raises(_AfterTheDrafter):
        TPUModelRunner.load_model(runner)
    return steps


@pytest.mark.parametrize("method", ["mtp", "dflash"])
@pytest.mark.parametrize("pp_is_last", [False, True], ids=["first", "last"])
def test_load_model_meets_at_the_barrier_on_every_stage_before_the_draft_load(
    monkeypatch, method, pp_is_last
):
    """Every stage reaches the barrier after its target load, the stage that
    hosts no draft included: a world-group barrier that only the last stage
    entered would wait for stages that never arrive. The last stage reaches it
    before the draft load, whose group creation is what the barrier aligns."""
    steps = _load_model_steps(monkeypatch, method, pp_is_last)
    assert steps == ["target load", "barrier"] + (["draft load"] if pp_is_last else [])


@pytest.mark.parametrize("method", [None, "ngram"])
def test_load_model_skips_the_barrier_without_a_hidden_state_drafter(
    monkeypatch, method
):
    assert _load_model_steps(monkeypatch, method, pp_is_last=True) == ["target load"]


# The failure the barrier fixes, on two gloo ranks. torch_tpu's new_group,
# which the draft load calls, waits a fixed 300 s for every rank; a
# monitored_barrier with a 1 s timeout stands in for it, and rank 1 finishes
# "loading the target weights" 3 s after rank 0.
_GROUP_WAIT = timedelta(seconds=1)
_LATE_S = 3.0


def _draft_load_on_rank(rank, port, align, results):
    dist.init_process_group(
        "gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=60),
    )
    try:
        if rank == 1:
            time.sleep(_LATE_S)
        if align:
            runner = SimpleNamespace(
                parallel_config=SimpleNamespace(cpu_distributed_timeout=None)
            )
            world = SimpleNamespace(world_size=2, rank=rank, cpu_group=dist.group.WORLD)
            with patch.object(tpu_runner, "get_world_group", return_value=world):
                TPUModelRunner._draft_load_barrier(runner)
        dist.monitored_barrier(timeout=_GROUP_WAIT, wait_all_ranks=True)
        results.put((rank, "ok"))
    except Exception as e:  # the stand-in's timeout, reported to the parent
        results.put((rank, type(e).__name__))
    finally:
        dist.destroy_process_group()


def _draft_load_outcomes(align):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    ctx = multiprocessing.get_context("spawn")
    results = ctx.Queue()
    procs = [
        ctx.Process(target=_draft_load_on_rank, args=(rank, port, align, results))
        for rank in range(2)
    ]
    try:
        for proc in procs:
            proc.start()
        return dict(results.get(timeout=240) for _ in procs)
    finally:
        for proc in procs:
            proc.join(timeout=60)
            if proc.is_alive():
                proc.terminate()
                proc.join(5)


def test_a_late_rank_fails_the_fixed_group_wait_without_the_barrier():
    assert _draft_load_outcomes(align=False)[0] != "ok"


def test_the_barrier_lets_a_late_rank_pass_the_fixed_group_wait():
    assert _draft_load_outcomes(align=True) == {0: "ok", 1: "ok"}


# The world group's gloo cpu_group, which the draft load barrier waits on, gets
# vLLM's CPU timeout: vLLM's GroupCoordinator builds it with new_group(...,
# timeout=...) from the current vLLM config, whatever the default group's own
# timeout. Here the default group waits 120 s, the option says 2 s, and rank 1
# stays away from the barrier until rank 0 has given up on it; gloo's error
# names the wait that fired.
_CPU_TIMEOUT_S = 2
_DEFAULT_GROUP_TIMEOUT = timedelta(seconds=120)


def _world_cpu_group_wait_on_rank(rank, port, results, rank0_done):
    import vllm.platforms
    from vllm.config import set_current_vllm_config
    from vllm.distributed import parallel_state
    from vllm.platforms.cpu import CpuPlatform

    # The group coordinator also picks a device from the platform; without a
    # TPU that has to be the CPU. The CPU group it builds does not depend on it.
    vllm.platforms._current_platform = CpuPlatform()
    dist.init_process_group(
        "gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=2,
        timeout=_DEFAULT_GROUP_TIMEOUT,
    )
    try:
        config = SimpleNamespace(
            parallel_config=ParallelConfig(
                cpu_distributed_timeout_seconds=_CPU_TIMEOUT_S
            )
        )
        try:
            with set_current_vllm_config(config):
                world = parallel_state.init_world_group([0, 1], rank, "gloo")
        except Exception as e:  # reported at once instead of a queue timeout
            results.put((rank, f"setup failed: {type(e).__name__}: {e}"))
            return
        if rank == 1:
            rank0_done.wait(timeout=120)
            results.put((rank, "absent"))
            return
        try:
            dist.barrier(group=world.cpu_group)
            outcome = "passed"
        except Exception as e:  # the gloo timeout, reported to the parent
            outcome = f"{type(e).__name__}: {e}"
        results.put((rank, outcome))
    finally:
        if rank == 0:
            rank0_done.set()
        dist.destroy_process_group()


def test_the_world_cpu_group_waits_the_cpu_timeout_not_the_default_groups():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    ctx = multiprocessing.get_context("spawn")
    results = ctx.Queue()
    rank0_done = ctx.Event()
    procs = [
        ctx.Process(
            target=_world_cpu_group_wait_on_rank, args=(rank, port, results, rank0_done)
        )
        for rank in range(2)
    ]
    try:
        for proc in procs:
            proc.start()
        outcomes = dict(results.get(timeout=240) for _ in procs)
    finally:
        rank0_done.set()
        for proc in procs:
            proc.join(timeout=60)
            if proc.is_alive():
                proc.terminate()
                proc.join(5)
    assert not any(o.startswith("setup failed") for o in outcomes.values()), outcomes
    assert outcomes[1] == "absent"
    assert f"Timed out waiting {_CPU_TIMEOUT_S * 1000}ms" in outcomes[0], outcomes
