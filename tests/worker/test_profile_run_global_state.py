"""profile_run compiles under the serving global state.

Dynamo guards on grad mode and torch's thread count (GLOBAL_STATE). profile_run
used to compile the model and sampler programs with grad on and the startup
thread count (25 on tpu7x), before compile_or_warm_up_model drops to the
serving count (1). Serving then missed those cache entries ("GLOBAL_STATE
changed: grad_mode num_threads" / "num_threads" recompiles of the keyed verify
sampler, copy_mamba_state_blocks and _substitute_placeholder_token in served
c16 runs), which kills the engine under TPU_HOST_SKIP_GUARD_EVAL_AFTER_STEPS.
"""

import types

import pytest
import torch

from vllm_torchtpu.runner import tpu_runner
from vllm_torchtpu.worker import tpu_worker

STARTUP_THREADS = 4


@pytest.fixture
def startup_threads(monkeypatch):
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    before = torch.get_num_threads()
    torch.set_num_threads(STARTUP_THREADS)
    yield
    torch.set_num_threads(before)


class _Recorder:
    """A model runner that records the global state of each call and stops."""

    def __init__(self):
        self.seen = {}

    def _record(self, name):
        self.seen[name] = (torch.get_num_threads(), torch.is_grad_enabled())
        raise StopIteration

    def profile_run(self, num_tokens):
        self._record("profile")

    def capture_model(self):
        self._record("capture")

    max_num_tokens = 16


def _worker(speculative):
    worker = object.__new__(tpu_worker.TPUWorker)
    worker.cache_config = types.SimpleNamespace(kv_cache_memory_bytes=None)
    worker.speculative_config = object() if speculative else None
    worker.model_runner = _Recorder()
    return worker


def _call(fn):
    try:
        fn()
    except StopIteration:
        pass


def test_profile_run_uses_serving_threads_with_spec(startup_threads):
    worker = _worker(speculative=True)
    _call(worker.determine_available_memory)
    assert worker.model_runner.seen["profile"][0] == 1


def test_profile_run_keeps_startup_threads_without_spec(startup_threads):
    worker = _worker(speculative=False)
    _call(worker.determine_available_memory)
    assert worker.model_runner.seen["profile"][0] == STARTUP_THREADS


def test_profile_and_capture_threads_match(startup_threads):
    worker = _worker(speculative=True)
    _call(worker.determine_available_memory)
    torch.set_num_threads(STARTUP_THREADS)  # anything that resets it between
    _call(worker.compile_or_warm_up_model)
    seen = worker.model_runner.seen
    assert seen["profile"][0] == seen["capture"][0] == 1


def test_profile_run_runs_without_grad():
    class _Config:
        @property
        def compilation_config(self):
            seen.append(torch.is_grad_enabled())
            raise StopIteration

    seen = []
    runner = object.__new__(tpu_runner.TPUModelRunner)
    runner.vllm_config = _Config()
    assert torch.is_grad_enabled()
    _call(lambda: runner.profile_run(16))
    assert seen == [False]
