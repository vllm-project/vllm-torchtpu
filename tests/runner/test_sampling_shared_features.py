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
"""Sampling shared features: sampling_copies_whole and
skip_device_sampling_metadata (default off == main)."""

from types import SimpleNamespace

import pytest
import torch
from vllm import SamplingParams

from vllm_torchtpu import model_features
from vllm_torchtpu.runner import sampling_copies
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner
from vllm_torchtpu.runner.vllm_v1.sample.logits_processor import LogitsProcessors
from vllm_torchtpu.runner.vllm_v1.worker import gpu_input_batch
from vllm_torchtpu.runner.vllm_v1.worker.gpu_input_batch import CachedRequestState


def _features(monkeypatch, **kwargs) -> None:
    monkeypatch.setattr(
        model_features, "_current", model_features.SharedFeatures(**kwargs)
    )


def _bind(runner, *names):
    for name in names:
        setattr(runner, name, getattr(TPUModelRunner, name).__get__(runner))
    return runner


def test_copy_slice_whole_falls_back_on_cpu_and_mismatch():
    src = torch.arange(6, dtype=torch.float32)
    dst = torch.zeros(6, dtype=torch.float32)
    out = sampling_copies.copy_slice_whole(src, dst, 3)
    assert out.tolist() == [0.0, 1.0, 2.0]
    # The shared slice copy leaves the tail alone.
    assert dst.tolist() == [0.0, 1.0, 2.0, 0.0, 0.0, 0.0]
    short = torch.zeros(4, dtype=torch.float32)
    assert sampling_copies.copy_slice_whole(src, short, 2).tolist() == [0.0, 1.0]


class _DeviceBuffer:
    """Stand-in for a 1-D TPU buffer that records what `copy_` receives."""

    def __init__(self, n):
        self.device = SimpleNamespace(type="tpu")
        self.shape = torch.Size([n])
        self.dtype = torch.float32
        self.data = torch.zeros(n)
        self.copied = []

    def dim(self):
        return 1

    def copy_(self, src, non_blocking=False):
        self.copied.append(src.clone())
        self.data.copy_(src)
        return self

    def __getitem__(self, idx):
        return self.data[idx]


def test_copy_slice_whole_copies_whole_device_buffer():
    src = torch.arange(6, dtype=torch.float32)
    dst = _DeviceBuffer(6)
    out = sampling_copies.copy_slice_whole(src, dst, 3)
    assert len(dst.copied) == 1
    assert dst.copied[0].tolist() == src.tolist()
    assert out.tolist() == [0.0, 1.0, 2.0]


def _input_batch_buffers(dev_value=0.0, cpu_value=1.0, n=4):
    names = (
        "temperature",
        "top_p",
        "top_k",
        "frequency_penalties",
        "presence_penalties",
        "repetition_penalties",
    )
    buffers = {}
    for name in names:
        buffers[name] = torch.full((n,), dev_value)
        buffers[f"{name}_cpu_tensor"] = torch.full((n,), cpu_value)
    return buffers


class _Stop(Exception):
    pass


@pytest.mark.parametrize("enabled", [False, True])
def test_make_sampling_metadata_routes_copies(monkeypatch, enabled):
    _features(monkeypatch, sampling_copies_whole=enabled)
    used = []

    def _record(kind):
        def copy(src, dst, length):
            used.append((kind, dst is ib.temperature, length))
            raise _Stop  # the first refresh is enough

        return copy

    monkeypatch.setattr(gpu_input_batch, "copy_slice_whole", _record("whole"))
    monkeypatch.setattr(gpu_input_batch, "copy_slice", _record("slice"))
    ib = SimpleNamespace(num_reqs=2, all_greedy=False, **_input_batch_buffers())
    with pytest.raises(_Stop):
        gpu_input_batch.InputBatch._make_sampling_metadata(ib)
    assert used == [("whole" if enabled else "slice", True, 2)]


@pytest.mark.parametrize("enabled", [False, True])
def test_precompile_sampling_copies(monkeypatch, enabled):
    _features(monkeypatch, sampling_copies_whole=enabled)
    calls = []
    input_batch = SimpleNamespace(**_input_batch_buffers())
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
    for dev, _ in sampling_copies.warm_pairs(input_batch):
        assert dev.tolist() == [expected] * 4


@pytest.mark.parametrize("enabled", [False, True])
def test_skip_device_sampling_metadata(monkeypatch, enabled):
    """refresh_metadata on a real InputBatch: a batch change rebuilds the
    sampling metadata only with the feature off; the logits processors see
    the update either way."""
    _features(monkeypatch, skip_device_sampling_metadata=enabled)
    ib = gpu_input_batch.InputBatch(
        max_num_reqs=4,
        max_model_len=64,
        max_num_batched_tokens=16,
        device=torch.device("cpu"),
        vocab_size=16,
        block_sizes=[16],
        max_num_blocks_per_req=[4],
        logitsprocs=LogitsProcessors(),
        logitsprocs_need_output_token_ids=True,
    )
    before = ib.sampling_metadata
    ib.add_request(
        CachedRequestState(
            req_id="a",
            prompt_token_ids=[1, 2, 3],
            mm_features=[],
            sampling_params=SamplingParams(temperature=0.5, top_k=4),
            generator=None,
            block_ids=([0],),
            num_computed_tokens=3,
            output_token_ids=[],
        )
    )
    ib.refresh_metadata()
    if enabled:
        assert ib.sampling_metadata is before
    else:
        assert ib.sampling_metadata is not before
        assert ib.sampling_metadata.temperature.tolist() == pytest.approx([0.5])
    # The batch update was consumed in both modes.
    assert not ib.batch_update_builder.get_and_reset(ib.num_reqs)
