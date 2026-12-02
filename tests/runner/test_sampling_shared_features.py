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
"""Sampling shared features: sampling_params_memo, sampling_copies_whole and
skip_device_sampling_metadata (default off == main)."""

from types import SimpleNamespace

import pytest
import torch

from vllm_torchtpu import model_features
from vllm_torchtpu.runner import sampling_copies
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner
from vllm_torchtpu.runner.vllm_v1 import utils as v1_utils
from vllm_torchtpu.runner.vllm_v1.worker import gpu_input_batch


def _features(monkeypatch, **kwargs) -> None:
    monkeypatch.setattr(
        model_features, "_current", model_features.SharedFeatures(**kwargs)
    )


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
        _h2d_reuse={},
        device=torch.device("cpu"),
        vocab_size=512,
        input_batch=input_batch,
    )
    return _bind(
        runner,
        "_upload_keyed",
        "_upload_unless_unchanged",
        "_padded_sampling_params",
        "_padded_sampling_params_uncached",
        "_build_padded_sampling_params",
    )


@pytest.mark.parametrize("memo", [False, True])
def test_padded_sampling_params_values_match(monkeypatch, memo):
    _features(monkeypatch, sampling_params_memo=memo)
    runner = _sampling_runner()
    temps, top_k, top_p = runner._padded_sampling_params(
        0, 3, 4, torch.float32, torch.device("cpu"), pad_top_k=8
    )
    assert temps.squeeze(1).tolist() == pytest.approx([0.7, 1.0, 0.9, 1.0])
    assert top_k.squeeze(1).tolist() == [20, 0, 5, 8]
    assert top_p.squeeze(1).tolist() == pytest.approx([0.95, 1.0, 0.8, 1.0])


def test_padded_sampling_params_default_has_no_memo(monkeypatch):
    _features(monkeypatch)
    runner = _sampling_runner()
    first = runner._padded_sampling_params(0, 2, 4, torch.float32, runner.device)
    again = runner._padded_sampling_params(0, 2, 4, torch.float32, runner.device)
    assert all(a is not b for a, b in zip(first, again))
    assert "_sampling_params_memo" not in runner.__dict__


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
    # Another slot (padded rows) is its own entry.
    other = runner._padded_sampling_params(0, 2, 8, torch.float32, runner.device)
    assert other[0].shape == (8, 1)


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
        assert ("_topk_candidates_memo" in runner.__dict__) == memo
    assert results == [expected] * 4


def test_copy_slice_whole_falls_back_on_cpu_and_mismatch():
    src = torch.arange(6, dtype=torch.float32)
    dst = torch.zeros(6, dtype=torch.float32)
    out = sampling_copies.copy_slice_whole(src, dst, 3)
    assert out.tolist() == [0.0, 1.0, 2.0]
    # The shared slice copy leaves the tail alone.
    assert dst.tolist() == [0.0, 1.0, 2.0, 0.0, 0.0, 0.0]
    short = torch.zeros(4, dtype=torch.float32)
    assert sampling_copies.copy_slice_whole(src, short, 2).tolist() == [0.0, 1.0]


def test_copy_slice_whole_copies_whole_device_buffer():
    src = torch.arange(6, dtype=torch.float32)
    dst = torch.empty(6, dtype=torch.float32, device="meta")
    out = sampling_copies.copy_slice_whole(src, dst, 3)
    assert out.shape == (3,)
    assert out.device.type == "meta"


def test_install_routes_input_batch_copies(monkeypatch):
    monkeypatch.setattr(gpu_input_batch, "copy_slice", v1_utils.copy_slice)
    assert sampling_copies.install()
    assert gpu_input_batch.copy_slice is sampling_copies.copy_slice_whole


@pytest.mark.parametrize("enabled", [False, True])
def test_precompile_sampling_copies(monkeypatch, enabled):
    _features(monkeypatch, sampling_copies_whole=enabled)
    calls = []
    input_batch = SimpleNamespace(
        temperature=torch.zeros(4),
        temperature_cpu_tensor=torch.ones(4),
        top_p=torch.zeros(4),
        top_p_cpu_tensor=torch.ones(4),
    )
    runner = SimpleNamespace(input_batch=input_batch)

    class _Timed:
        def __enter__(self):
            calls.append("timed")

        def __exit__(self, *exc):
            return False

    runner._precompile_timed = lambda name: _Timed()
    _bind(runner, "_precompile_sampling_copies")
    runner._precompile_sampling_copies()
    assert calls == (["timed"] if enabled else [])
    expected = 1.0 if enabled else 0.0
    assert input_batch.temperature.tolist() == [expected] * 4
    assert input_batch.top_p.tolist() == [expected] * 4


@pytest.mark.parametrize("enabled", [False, True])
def test_skip_device_sampling_metadata(monkeypatch, enabled):
    _features(monkeypatch, skip_device_sampling_metadata=enabled)

    def rebuild():
        return "rebuilt"

    input_batch = SimpleNamespace(
        is_pooling_model=False,
        sampling_metadata="current",
        _make_sampling_metadata=rebuild,
        update_req_spec_token_ids=lambda request, scheduled: None,
    )
    runner = _bind(
        SimpleNamespace(input_batch=input_batch),
        "_install_spec_token_room_guard",
        "_skip_device_sampling_metadata",
    )
    runner._install_spec_token_room_guard()
    runner._install_spec_token_room_guard()
    expected = "current" if enabled else "rebuilt"
    assert input_batch._make_sampling_metadata() == expected
