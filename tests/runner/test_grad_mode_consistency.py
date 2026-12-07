"""Warmup and serving run every compiled program in one grad mode.

Dynamo guards on grad mode (GLOBAL_STATE). capture_model used to warm with
grad on while execute_model served under no_grad (verify split head:
"GLOBAL_STATE changed: grad_mode" recompiles) and sample_tokens served with
grad on (keyed verify sampler), so serving missed warmed cache entries and
recompiled; under TPU_HOST_SKIP_GUARD_EVAL_AFTER_STEPS that kills the engine.
"""

import torch

from vllm_torchtpu.runner import tpu_runner


def _runner():
    runner = object.__new__(tpu_runner.TPUModelRunner)
    runner._pp_wave = None
    runner._token_copy_handoff = None
    return runner


def test_sample_tokens_runs_without_grad(monkeypatch):
    seen = []
    monkeypatch.setattr(
        tpu_runner.TPUModelRunner,
        "_sample_tokens",
        lambda self, g: seen.append(torch.is_grad_enabled()),
    )
    assert torch.is_grad_enabled()
    _runner().sample_tokens(None)
    assert seen == [False]


def test_capture_model_runs_without_grad(monkeypatch):
    seen = []

    def stop(self):
        seen.append(torch.is_grad_enabled())
        raise StopIteration

    monkeypatch.setattr(tpu_runner.TPUModelRunner, "_add_pipeline_chunk_buckets", stop)
    assert torch.is_grad_enabled()
    try:
        _runner().capture_model()
    except StopIteration:
        pass
    assert seen == [False]


def test_serving_and_warmup_grad_mode_match(monkeypatch):
    """execute_model, sample_tokens and capture_model agree on grad mode."""
    modes = {}
    monkeypatch.setattr(
        tpu_runner.TPUModelRunner,
        "_sample_tokens",
        lambda self, g: modes.setdefault("sample", torch.is_grad_enabled()),
    )

    def stop(self):
        modes["capture"] = torch.is_grad_enabled()
        raise StopIteration

    monkeypatch.setattr(tpu_runner.TPUModelRunner, "_add_pipeline_chunk_buckets", stop)
    runner = _runner()
    runner.sample_tokens(None)
    try:
        runner.capture_model()
    except StopIteration:
        pass
    # execute_model serves under @torch.no_grad(); both must match it.
    assert modes == {"sample": False, "capture": False}
