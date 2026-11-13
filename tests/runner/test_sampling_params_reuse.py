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

from types import SimpleNamespace

import pytest
import torch

from vllm_torchtpu import model_features
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner


def _features(monkeypatch, enabled: bool) -> None:
    monkeypatch.setattr(
        model_features,
        "_current",
        model_features.SharedFeatures(sampling_params_reuse=enabled),
    )


def _sampling_runner():
    input_batch = SimpleNamespace(
        temperature_cpu_tensor=torch.tensor([0.7, 1.0, 0.9], dtype=torch.float32),
        top_k_cpu_tensor=torch.tensor([20, 1024, 5], dtype=torch.int32),
        top_p_cpu_tensor=torch.tensor([0.95, 1.0, 0.8], dtype=torch.float32),
    )
    runner = SimpleNamespace(
        _h2d_reuse={},
        device=torch.device("cpu"),
        vocab_size=512,
        input_batch=input_batch,
    )
    for name in (
        "_upload_unless_unchanged",
        "_padded_sampling_params",
        "_build_padded_sampling_params",
    ):
        setattr(runner, name, getattr(TPUModelRunner, name).__get__(runner))
    return runner


def test_upload_unless_unchanged_with_values_key():
    """`values` keys a dtype numpy cannot view (bfloat16)."""
    runner = SimpleNamespace(_h2d_reuse={}, device="cpu")
    upload = TPUModelRunner._upload_unless_unchanged
    temps = torch.tensor([[0.7], [1.0]], dtype=torch.bfloat16)
    first = upload(runner, "t", temps, values=temps.float().numpy().tobytes())
    again = upload(runner, "t", temps.clone(), values=temps.float().numpy().tobytes())
    assert again is first
    changed = torch.tensor([[0.5], [1.0]], dtype=torch.bfloat16)
    third = upload(runner, "t", changed, values=changed.float().numpy().tobytes())
    assert third is not first and torch.equal(third, changed)


def test_padded_sampling_params_uploads_blocking(monkeypatch):
    """The reuse branch runs in sample_tokens(), after the input-staging
    fence: all three uploads pass non_blocking=False."""
    _features(monkeypatch, True)
    runner = _sampling_runner()
    calls = []
    real = runner._upload_unless_unchanged

    def spy(slot, host, non_blocking=True, **kwargs):
        calls.append((slot, non_blocking))
        return real(slot, host, non_blocking, **kwargs)

    runner._upload_unless_unchanged = spy
    runner._padded_sampling_params(0, 2, 4, torch.bfloat16, torch.device("cpu"))
    assert calls == [
        ("sampling_temps_0", False),
        ("sampling_top_k_0", False),
        ("sampling_top_p_0", False),
    ]


def test_padded_sampling_params_two_chunks_keep_their_uploads(monkeypatch):
    """sample_tokens() calls once per chunk: each chunk start keeps its own
    slots, so a step with two chunks of different size or values reuses both
    chunks' uploads on the next step."""
    _features(monkeypatch, True)
    runner = _sampling_runner()
    cpu = torch.device("cpu")

    def step():
        return (
            runner._padded_sampling_params(0, 2, 4, torch.bfloat16, cpu),
            runner._padded_sampling_params(2, 3, 2, torch.bfloat16, cpu),
        )

    (t0, k0, p0), (t1, k1, p1) = step()
    assert k0.squeeze(1).tolist() == [20, 0, 0, 0]
    assert k1.squeeze(1).tolist() == [5, 0]
    (t0b, k0b, p0b), (t1b, k1b, p1b) = step()
    assert t0b is t0 and k0b is k0 and p0b is p0
    assert t1b is t1 and k1b is k1 and p1b is p1


def test_padded_sampling_params_reuses_on_an_indexed_device(monkeypatch):
    """torch_tpu tensors carry an indexed device (tpu:0) while the runner's
    `device` has no index: the reuse branch compares device types."""
    _features(monkeypatch, True)
    runner = _sampling_runner()
    runner.device = torch.device("cpu")
    indexed = torch.device("cpu", 0)
    assert indexed != runner.device
    t1, k1, p1 = runner._padded_sampling_params(0, 2, 4, torch.bfloat16, indexed)
    t2, k2, p2 = runner._padded_sampling_params(0, 2, 4, torch.bfloat16, indexed)
    assert t2 is t1 and k2 is k1 and p2 is p1


@pytest.mark.tpu_test
def test_padded_sampling_params_reuses_tpu_uploads(monkeypatch):
    """On TPU (runner device `tpu`, logits on `tpu:0`) a second call with the
    same values returns the same device tensors."""
    _features(monkeypatch, True)
    runner = _sampling_runner()
    runner.device = torch.device("tpu")
    logits = torch.zeros(4, 8, dtype=torch.bfloat16, device=runner.device)
    first = runner._build_padded_sampling_params(0, 3, logits)
    second = runner._build_padded_sampling_params(0, 3, logits)
    for a, b in zip(first, second, strict=True):
        assert b is a
    assert first[1].cpu().squeeze(1).tolist() == [20, 0, 5, 0]


def test_padded_sampling_params_reuses_until_inputs_change(monkeypatch):
    _features(monkeypatch, True)
    runner = _sampling_runner()
    input_batch = runner.input_batch

    t1, k1, p1 = runner._padded_sampling_params(
        0, 2, 4, torch.bfloat16, torch.device("cpu")
    )
    t2, k2, p2 = runner._padded_sampling_params(
        0, 2, 4, torch.bfloat16, torch.device("cpu")
    )
    assert t2 is t1
    assert k2 is k1
    assert p2 is p1
    # top_k >= vocab_size clamps to 0; inactive slots pad with (1.0, 0, 1.0)
    assert k1.squeeze(1).tolist() == [20, 0, 0, 0]

    input_batch.temperature_cpu_tensor[0] = 0.3
    t3, k3, p3 = runner._padded_sampling_params(
        0, 2, 4, torch.bfloat16, torch.device("cpu")
    )
    assert t3 is not t1
    assert k3 is k1
    assert p3 is p1

    # Changing the active request slice invalidates top_k and top_p as well.
    t4, k4, p4 = runner._padded_sampling_params(
        0, 3, 4, torch.bfloat16, torch.device("cpu")
    )
    assert t4 is not t3
    assert k4 is not k3
    assert p4 is not p3
    assert k4.squeeze(1).tolist() == [20, 0, 5, 0]


def test_padded_sampling_params_default_uploads_every_call(monkeypatch):
    """Off by default: every call uploads fresh tensors with the same values."""
    _features(monkeypatch, False)
    runner = _sampling_runner()
    t1, k1, p1 = runner._padded_sampling_params(
        0, 2, 4, torch.bfloat16, torch.device("cpu")
    )
    t2, k2, p2 = runner._padded_sampling_params(
        0, 2, 4, torch.bfloat16, torch.device("cpu")
    )
    assert t2 is not t1 and k2 is not k1 and p2 is not p1
    assert torch.equal(t1, t2) and torch.equal(k1, k2) and torch.equal(p1, p2)
    assert runner._h2d_reuse == {}


@pytest.mark.parametrize("enabled", [False, True])
def test_build_padded_sampling_params_values(monkeypatch, enabled):
    """The logits-shaped entry point returns the same values either way."""
    _features(monkeypatch, enabled)
    runner = _sampling_runner()
    logits = torch.zeros(4, 8, dtype=torch.bfloat16)
    temps, top_k, top_p = runner._build_padded_sampling_params(0, 3, logits)
    assert temps.dtype == torch.bfloat16
    assert temps.squeeze(1).tolist() == pytest.approx([0.69921875, 1.0, 0.8984375, 1.0])
    assert top_k.squeeze(1).tolist() == [20, 0, 5, 0]
    assert top_p.squeeze(1).tolist() == pytest.approx([0.95, 1.0, 0.8, 1.0])
    temps32, _, _ = runner._build_padded_sampling_params(
        0, 3, logits, temp_dtype=torch.float32
    )
    assert temps32.dtype == torch.float32
