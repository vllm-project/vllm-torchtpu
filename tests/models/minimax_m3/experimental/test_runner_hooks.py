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
"""MiniMaxM3Hooks on the stock runner: the top-k choice reaches the rejection
sampler, a synthetic verify chunk is sampled by the hooks, and the verify
warm-up runs in `precompile`."""

from types import SimpleNamespace

import pytest
import torch

from vllm_torchtpu.models.minimax_m3.experimental import envs
from vllm_torchtpu.models.minimax_m3.experimental import runner as mm_runner
from vllm_torchtpu.runner import model_adapters

MiniMaxM3Hooks = mm_runner.MiniMaxM3Hooks
VerifyChunk = model_adapters.VerifyChunk


def _runner(no_top_k: bool, spec: bool = True):
    return SimpleNamespace(
        speculative_config=SimpleNamespace(num_speculative_tokens=3) if spec else None,
        input_batch=SimpleNamespace(no_top_k=no_top_k),
        _sampler_applies_topk_topp=lambda: True,
        _hidden_states_dtype=torch.float32,
        device="cpu",
    )


def _chunk(md, **kwargs):
    return VerifyChunk(
        logits=torch.zeros(2, 8),
        md=md,
        grammar_output=None,
        scheduler_output=None,
        cur_start_idx=0,
        cur_end_idx=2,
        all_greedy=False,
        sampling_generator=None,
        **kwargs,
    )


def test_sampler_applies_top_k_only_when_a_request_sets_it():
    assert MiniMaxM3Hooks.sampler_applies_top_k(_runner(no_top_k=False))
    assert not MiniMaxM3Hooks.sampler_applies_top_k(_runner(no_top_k=True))
    # Without spec decode the stock graph keeps top-k.
    assert MiniMaxM3Hooks.sampler_applies_top_k(_runner(True, spec=False))


def test_sample_verify_chunk_returns_planned_outputs_else_stock():
    hooks = MiniMaxM3Hooks()
    out = torch.ones(2, 4, dtype=torch.int32)
    assert (
        hooks.sample_verify_chunk(
            object(), _chunk(SimpleNamespace(synthetic_output=out))
        )
        is out
    )
    # Not planned: the stock rejection sampler, with the step's top-k choice.
    md = SimpleNamespace(synthetic_output=None, synthetic_verify=None)
    assert hooks.sample_verify_chunk(_runner(no_top_k=True), _chunk(md)) is None
    assert hooks.verify_applies_top_k is False


def test_verify_logits_declines_without_synthetic_verify(monkeypatch):
    monkeypatch.setattr(envs, "TPU_SPEC_SYNTHETIC_ONE_ROW_VERIFY", False, raising=False)
    hooks = MiniMaxM3Hooks()
    md = SimpleNamespace(draft_token_ids=torch.zeros(4, dtype=torch.int32))
    runner = SimpleNamespace(rejection_sampler=None)
    assert hooks.verify_logits(runner, None, torch.zeros(4, 2), None, md=md) is None
    assert hooks.verify_logits(runner, None, torch.zeros(4, 2), None) is None


def test_verify_warm_up_runs_in_precompile(monkeypatch):
    """The runner's rejection-sampler sweep runs (the predicate does not skip
    it) and `precompile` warms its top-p-only variant next to it."""
    monkeypatch.setattr(envs, "TPU_SPEC_SYNTHETIC_ONE_ROW_VERIFY", False, raising=False)
    hooks = MiniMaxM3Hooks()
    seen = []
    runner = SimpleNamespace(
        _is_async_drafter=True,
        _mtp_prefill_only=False,
        _greedy_head_owner=None,
        rejection_sampler=SimpleNamespace(synthetic_mode=False),
    )
    monkeypatch.setattr(
        hooks, "_precompile_rejection_sampler_top_p", lambda r: seen.append("top_p")
    )
    monkeypatch.setattr(hooks, "_precompile_synthetic_verify_heads", lambda r, p: None)
    monkeypatch.setattr(hooks, "rejection_sampler_pairs", lambda r: [])
    assert hooks.skip_verify_precompile(runner) is False
    hooks.precompile(runner)
    assert seen == ["top_p"]
    # Prefill-only MTP warms no verify.
    seen.clear()
    runner._mtp_prefill_only = True
    hooks.precompile(runner)
    assert seen == []


def test_skip_verify_precompile_only_for_the_synthetic_verify_only(monkeypatch):
    monkeypatch.setattr(envs, "TPU_SPEC_SYNTHETIC_ONE_ROW_VERIFY", True, raising=False)
    monkeypatch.setattr(
        envs, "TPU_SPEC_PRECOMPILE_SYNTHETIC_VERIFY_ONLY", True, raising=False
    )
    hooks = MiniMaxM3Hooks()
    runner = SimpleNamespace(
        _greedy_head_owner=None,
        rejection_sampler=SimpleNamespace(synthetic_mode=True),
    )
    assert hooks.skip_verify_precompile(runner) is True
    # A greedy head reaches the runner's sweep shapes: keep it.
    runner._greedy_head_owner = object()
    assert hooks.skip_verify_precompile(runner) is False
    runner._greedy_head_owner = None
    monkeypatch.setattr(
        envs, "TPU_SPEC_PRECOMPILE_SYNTHETIC_VERIFY_ONLY", False, raising=False
    )
    assert hooks.skip_verify_precompile(runner) is False


def test_on_load_installs_the_reference_rejection_sampler(monkeypatch):
    from vllm_torchtpu.models.minimax_m3.experimental import canonical_buffers

    monkeypatch.setattr(canonical_buffers, "canonicalize", lambda model, name: None)
    monkeypatch.setattr(envs, "TPU_SAMPLER_TOP_P_KERNEL", False, raising=False)
    monkeypatch.setattr(envs, "TPU_DRAFT_DCP_PAIR_MERGE", False, raising=False)
    monkeypatch.setattr(envs, "TPU_SPEC_SYNTHETIC_ROW_SPLIT", False, raising=False)
    created = []
    monkeypatch.setattr(
        mm_runner._TopKRejectionSampler,
        "__init__",
        lambda self, hooks, cfg, device: created.append(hooks),
    )
    hooks = MiniMaxM3Hooks()
    runner = SimpleNamespace(
        rejection_sampler=object(),
        speculative_config=SimpleNamespace(),
        device="cpu",
        model=None,
        _is_async_drafter=False,
        _pp_is_last=True,
        vllm_config=_plan_config(),
    )
    hooks.on_load(runner)
    assert isinstance(runner.rejection_sampler, mm_runner._TopKRejectionSampler)
    assert created == [hooks]
    # The default plan's spec_verify slot: the fused verify.
    from vllm_torchtpu.models.minimax_m3.experimental.spec_verify import (
        FusedSpecVerify,
    )

    assert isinstance(hooks.spec_verify, FusedSpecVerify)


def _plan_config():
    """A vllm_config the default plan resolves on (TP8 EP, DSpark)."""
    return SimpleNamespace(
        parallel_config=SimpleNamespace(
            tensor_parallel_size=8,
            data_parallel_size=1,
            prefill_context_parallel_size=1,
            enable_expert_parallel=True,
        ),
        speculative_config=SimpleNamespace(method="dspark"),
        cache_config=SimpleNamespace(cache_dtype="fp8"),
        additional_config={},
    )


@pytest.mark.parametrize("pp_is_last,spec", [(False, True), (True, False)])
def test_on_load_keeps_the_runner_verify_off_the_last_stage_or_without_spec(
    monkeypatch, pp_is_last, spec
):
    """Not the last PP stage, or no speculative decoding: no fused verify."""
    from vllm_torchtpu.models.minimax_m3.experimental import canonical_buffers

    monkeypatch.setattr(canonical_buffers, "canonicalize", lambda model, name: None)
    monkeypatch.setattr(envs, "TPU_SAMPLER_TOP_P_KERNEL", False, raising=False)
    monkeypatch.setattr(envs, "TPU_DRAFT_DCP_PAIR_MERGE", False, raising=False)
    monkeypatch.setattr(envs, "TPU_SPEC_SYNTHETIC_ROW_SPLIT", False, raising=False)
    hooks = MiniMaxM3Hooks()
    runner = SimpleNamespace(
        rejection_sampler=None,
        speculative_config=SimpleNamespace() if spec else None,
        device="cpu",
        model=None,
        _is_async_drafter=False,
        _pp_is_last=pp_is_last,
        vllm_config=_plan_config(),
    )
    hooks.on_load(runner)
    assert hooks.spec_verify is None
