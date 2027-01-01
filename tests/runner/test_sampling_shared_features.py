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
"""Sampling shared feature sampling_params_memo (default off == main)."""

from types import SimpleNamespace

import pytest
import torch
from model_features_test_utils import turn_on

from vllm_torchtpu.runner import tpu_runner
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner


def _features(monkeypatch, **kwargs) -> None:
    turn_on(monkeypatch, **kwargs)


def _bind(runner, *names):
    for name in names:
        setattr(runner, name, getattr(TPUModelRunner, name).__get__(runner))
    return runner


def _sampling_runner():
    temperature = torch.tensor([0.7, 1.0, 0.9], dtype=torch.float32)
    top_k = torch.tensor([20, 1024, 5], dtype=torch.int32)
    top_p = torch.tensor([0.95, 1.0, 0.8], dtype=torch.float32)
    input_batch = SimpleNamespace(
        temperature_cpu_tensor=temperature,
        top_k_cpu_tensor=top_k,
        top_p_cpu_tensor=top_p,
        # InputBatch's numpy views share the tensors' memory.
        temperature_cpu=temperature.numpy(),
        top_k_cpu=top_k.numpy(),
        top_p_cpu=top_p.numpy(),
    )
    runner = SimpleNamespace(
        _sampling_params_memo={},
        _topk_candidates_memo=None,
        _registered_h2d_sources=set(),
        _unfenced_h2d_sources=[],
        device=torch.device("cpu"),
        vocab_size=512,
        input_batch=input_batch,
    )
    return _bind(
        runner,
        "_padded_sampling_params",
        "_padded_sampling_params_uncached",
        "_build_padded_sampling_params",
    )


@pytest.mark.parametrize("memo", [False, True])
def test_padded_sampling_params_values_match(monkeypatch, memo):
    _features(monkeypatch, sampling_params_memo=memo)
    runner = _sampling_runner()
    for _ in range(2):
        temps, top_k, top_p = runner._padded_sampling_params(
            0, 3, 4, torch.float32, torch.device("cpu")
        )
        assert temps.squeeze(1).tolist() == pytest.approx([0.7, 1.0, 0.9, 1.0])
        assert top_k.squeeze(1).tolist() == [20, 0, 5, 0]
        assert top_p.squeeze(1).tolist() == pytest.approx([0.95, 1.0, 0.8, 1.0])


def test_padded_sampling_params_default_has_no_memo(monkeypatch):
    _features(monkeypatch)
    runner = _sampling_runner()
    first = runner._padded_sampling_params(0, 2, 4, torch.float32, runner.device)
    again = runner._padded_sampling_params(0, 2, 4, torch.float32, runner.device)
    assert all(a is not b for a, b in zip(first, again))
    assert runner._sampling_params_memo == {}


def test_padded_sampling_params_memo_hits_until_values_change(monkeypatch):
    _features(monkeypatch, sampling_params_memo=True)
    runner = _sampling_runner()
    first = runner._padded_sampling_params(0, 2, 4, torch.float32, runner.device)
    again = runner._padded_sampling_params(0, 2, 4, torch.float32, runner.device)
    assert again is first
    runner.input_batch.temperature_cpu_tensor[0] = 0.3
    changed = runner._padded_sampling_params(0, 2, 4, torch.float32, runner.device)
    assert changed is not first
    assert changed[0].squeeze(1).tolist() == pytest.approx([0.3, 1.0, 1.0, 1.0])
    runner.input_batch.top_k_cpu_tensor[1] = 15
    changed_top_k = runner._padded_sampling_params(
        0, 2, 4, torch.float32, runner.device
    )
    assert changed_top_k is not changed
    assert changed_top_k[1].squeeze(1).tolist() == [20, 15, 0, 0]
    runner.input_batch.top_p_cpu_tensor[0] = 0.5
    changed_top_p = runner._padded_sampling_params(
        0, 2, 4, torch.float32, runner.device
    )
    assert changed_top_p is not changed_top_k
    assert changed_top_p[2].squeeze(1).tolist() == pytest.approx([0.5, 1.0, 1.0, 1.0])
    # Another slot (padded rows) is its own entry.
    other = runner._padded_sampling_params(0, 2, 8, torch.float32, runner.device)
    assert other[0].shape == (8, 1)


@pytest.mark.parametrize("memo", [False, True])
def test_padded_sampling_params_memo_miss_stages_uploads(monkeypatch, memo):
    """Both memo misses and the off path upload via `stage_h2d_upload`
    (non-blocking, with host temporaries retained until the staging fence)."""
    _features(monkeypatch, sampling_params_memo=memo)
    runner = _sampling_runner()
    flags = []
    to = torch.Tensor.to

    def record(self, *args, **kwargs):
        flags.append(kwargs.get("non_blocking"))
        return to(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", record)
    first = runner._padded_sampling_params(0, 2, 4, torch.float32, runner.device)
    assert flags == [True, True, True]
    assert [id(t) for t in first] == [
        id(host) for host, _ in runner._unfenced_h2d_sources
    ]
    # A repeat call with memo on hits without staging another upload.
    runner._padded_sampling_params(0, 2, 4, torch.float32, runner.device)
    assert len(flags) == (3 if memo else 6)


@pytest.mark.parametrize(
    "top_k, expected",
    [([3, 4, 1], 16), ([3, 9, 1], 0), ([0, 2, 2], 0), ([8, 8, 8], 16)],
)
def test_topk_candidates_memo_matches_shared_rule(monkeypatch, top_k, expected):
    results = []
    for memo in (False, True):
        _features(monkeypatch, sampling_params_memo=memo)
        runner = _sampling_runner()
        runner.input_batch.top_k_cpu_tensor[:] = torch.tensor(top_k)
        runner._topk_candidate_blocks = lambda: 16
        _bind(runner, "_sampler_topk_candidates")
        results.append(runner._sampler_topk_candidates(0, 3, None))
        results.append(runner._sampler_topk_candidates(0, 3, None))
        # A grammar mask never takes candidates.
        assert runner._sampler_topk_candidates(0, 3, object()) == 0
        assert (runner._topk_candidates_memo is not None) == memo
    assert results == [expected] * 4


def test_topk_candidates_memo_invalidates_on_top_k_change(monkeypatch):
    _features(monkeypatch, sampling_params_memo=True)
    runner = _sampling_runner()
    runner._topk_candidate_blocks = lambda: 16
    _bind(runner, "_sampler_topk_candidates")
    calls = 0
    orig = tpu_runner.select_topk_candidates

    def spy(*args, **kwargs):
        nonlocal calls
        calls += 1
        return orig(*args, **kwargs)

    monkeypatch.setattr(tpu_runner, "select_topk_candidates", spy)
    runner.input_batch.top_k_cpu_tensor[:] = torch.tensor([3, 4, 1], dtype=torch.int32)
    assert runner._sampler_topk_candidates(0, 3, None) == 16
    assert calls == 1
    # Repeated call with unchanged top_k hits the memo without recomputing.
    assert runner._sampler_topk_candidates(0, 3, None) == 16
    assert calls == 1
    # Qualifying -> non-qualifying in place.
    runner.input_batch.top_k_cpu_tensor[1] = 9
    assert runner._sampler_topk_candidates(0, 3, None) == 0
    assert calls == 2
    assert runner._sampler_topk_candidates(0, 3, None) == 0
    assert calls == 2
    # Non-qualifying -> qualifying in place.
    runner.input_batch.top_k_cpu_tensor[1] = 4
    assert runner._sampler_topk_candidates(0, 3, None) == 16
    assert calls == 3
