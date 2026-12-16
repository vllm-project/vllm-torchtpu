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

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
from model_features_test_utils import turn_on
from vllm import SamplingParams

from vllm_torchtpu.runner import sampling_copies, tpu_runner
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner
from vllm_torchtpu.runner.vllm_v1.sample.logits_processor import LogitsProcessors
from vllm_torchtpu.runner.vllm_v1.worker import gpu_input_batch
from vllm_torchtpu.runner.vllm_v1.worker.gpu_input_batch import CachedRequestState
from vllm_torchtpu.utils import synchronize_tensors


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
        _h2d_reuse={},
        _sampling_params_memo={},
        _topk_candidates_memo=None,
        device=torch.device("cpu"),
        vocab_size=512,
        input_batch=input_batch,
    )
    return _bind(
        runner,
        "_upload_unless_unchanged",
        "_padded_sampling_params",
        "_padded_sampling_params_uncached",
        "_build_padded_sampling_params",
    )


@pytest.mark.parametrize("reuse", [False, True])
@pytest.mark.parametrize("memo", [False, True])
def test_padded_sampling_params_values_match(monkeypatch, memo, reuse):
    _features(monkeypatch, sampling_params_memo=memo, sampling_params_reuse=reuse)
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
    # Another slot (padded rows) is its own entry.
    other = runner._padded_sampling_params(0, 2, 8, torch.float32, runner.device)
    assert other[0].shape == (8, 1)


@pytest.mark.parametrize("memo", [False, True])
def test_padded_sampling_params_memo_miss_uploads_blocking(monkeypatch, memo):
    """The memo keeps a miss's uploads for later steps, so they block and do
    not read the freed CPU temporaries; without the memo they stay
    non-blocking, as on main."""
    _features(monkeypatch, sampling_params_memo=memo)
    runner = _sampling_runner()
    flags = []
    to = torch.Tensor.to

    def record(self, *args, **kwargs):
        flags.append(kwargs.get("non_blocking"))
        return to(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", record)
    runner._padded_sampling_params(0, 2, 4, torch.float32, runner.device)
    assert flags == [not memo] * 3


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


def test_copy_slice_whole_falls_back_on_cpu():
    src = torch.arange(6, dtype=torch.float32)
    dst = torch.zeros(6, dtype=torch.float32)
    out = sampling_copies.copy_slice_whole(src, dst, 3)
    assert out.tolist() == [0.0, 1.0, 2.0]
    # The shared slice copy leaves the tail alone.
    assert dst.tolist() == [0.0, 1.0, 2.0, 0.0, 0.0, 0.0]


class _DeviceBuffer:
    """Stand-in for a TPU buffer that records what a whole `copy_` receives."""

    def __init__(self, *shape, dtype=torch.float32):
        self.device = SimpleNamespace(type="tpu")
        self.shape = torch.Size(shape)
        self.dtype = dtype
        self.data = torch.zeros(shape, dtype=dtype)
        self.copied = []

    def dim(self):
        return len(self.shape)

    def copy_(self, src, non_blocking=False):
        self.copied.append(src.clone())
        self.data.copy_(src)
        return self

    def __getitem__(self, idx):
        return self.data[idx]


@pytest.mark.parametrize(
    "src, dst",
    [
        # A 2-D target (allowed_token_ids_mask), a shorter 1-D target and a
        # dtype mismatch: each takes the shared slice copy.
        (torch.ones(4, 3), _DeviceBuffer(4, 3)),
        (torch.arange(6, dtype=torch.float32), _DeviceBuffer(4)),
        (torch.arange(4, dtype=torch.int32), _DeviceBuffer(4)),
    ],
    ids=["2d", "shorter", "dtype"],
)
def test_copy_slice_whole_falls_back_on_device_mismatch(src, dst):
    out = sampling_copies.copy_slice_whole(src, dst, 2)
    assert dst.copied == []  # no whole-buffer copy_
    assert torch.equal(out, src[:2].to(dst.dtype))
    assert torch.equal(dst.data[:2], src[:2].to(dst.dtype))
    assert not dst.data[2:].any()  # only the [:length] slice was written


def test_copy_slice_whole_copies_whole_device_buffer():
    src = torch.arange(6, dtype=torch.float32)
    dst = _DeviceBuffer(6)
    out = sampling_copies.copy_slice_whole(src, dst, 3)
    assert len(dst.copied) == 1
    assert dst.copied[0].tolist() == src.tolist()
    assert out.tolist() == [0.0, 1.0, 2.0]


_SAMPLING_BUFFERS = (
    "temperature",
    "top_p",
    "top_k",
    "frequency_penalties",
    "presence_penalties",
    "repetition_penalties",
)


def _input_batch_buffers(dev_value=0.0, cpu_value=1.0, n=4):
    buffers = {}
    for name in _SAMPLING_BUFFERS:
        buffers[name] = torch.full((n,), dev_value)
        buffers[f"{name}_cpu_tensor"] = torch.full((n,), cpu_value)
    return buffers


@pytest.mark.parametrize("enabled", [False, True])
def test_make_sampling_metadata_routes_copies(monkeypatch, enabled):
    _features(monkeypatch, sampling_copies_whole=enabled)
    used = []

    def _record(kind):
        def copy(src, dst, length):
            name = next(n for n, t in vars(ib).items() if t is dst)
            used.append((kind, name, length))
            return dst[:length]

        return copy

    monkeypatch.setattr(gpu_input_batch, "copy_slice_whole", _record("whole"))
    monkeypatch.setattr(gpu_input_batch, "copy_slice", _record("slice"))
    ib = SimpleNamespace(
        num_reqs=2,
        all_greedy=False,
        all_random=True,
        no_top_p=False,
        no_top_k=False,
        no_penalties=False,
        no_allowed_token_ids=False,
        allowed_token_ids_mask=torch.zeros(4, 3, dtype=torch.bool),
        allowed_token_ids_mask_cpu_tensor=torch.zeros(4, 3, dtype=torch.bool),
        logits_processing_needs_token_ids=torch.zeros(4, dtype=torch.bool),
        _make_prompt_token_ids_cpu_tensor=lambda: None,
        bad_words_token_ids={},
        logitsprocs_need_output_token_ids=False,
        req_output_token_ids=[[], []],
        logprob_token_ids={},
        generators={},
        max_num_logprobs=None,
        spec_token_ids=[[], []],
        logitsprocs=LogitsProcessors(),
        **_input_batch_buffers(),
    )
    gpu_input_batch.InputBatch._make_sampling_metadata(ib)
    kind = "whole" if enabled else "slice"
    names = [*_SAMPLING_BUFFERS, "allowed_token_ids_mask"]
    assert used == [(kind, name, 2) for name in names]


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

    def whole(src, dst, length):
        calls.append(("whole", id(src), id(dst), length))
        return dst

    runner._precompile_timed = lambda name: _Timed()
    monkeypatch.setattr(sampling_copies, "copy_slice_whole", whole)
    monkeypatch.setattr(
        tpu_runner, "synchronize_tensors", lambda t: calls.append(("sync", id(t)))
    )
    _bind(runner, "_precompile_sampling_copies")
    runner._precompile_sampling_copies()
    if not enabled:
        assert calls == []
        return
    expected = ["timed"]
    for name in _SAMPLING_BUFFERS:
        dev = getattr(input_batch, name)
        cpu = getattr(input_batch, f"{name}_cpu_tensor")
        expected += [("whole", id(cpu), id(dev), 4), ("sync", id(dev))]
    assert calls == expected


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


def _num_compilations() -> int:
    return torch.tpu._get_cache_stats().num_compilations


def _sampled_request(
    req_id: str, temperature: float, top_k: int, top_p: float, **penalties
):
    return CachedRequestState(
        req_id=req_id,
        prompt_token_ids=[1, 2, 3],
        mm_features=[],
        sampling_params=SamplingParams(
            temperature=temperature, top_k=top_k, top_p=top_p, **penalties
        ),
        generator=None,
        block_ids=([0],),
        num_computed_tokens=3,
        output_token_ids=[],
    )


@pytest.fixture
def defer_and_fuse(device):
    """torch_tpu's DEFER_AND_FUSE eager mode for one test, put back afterwards.

    Serving sets DEFER_AND_FUSE (`_configure_torchtpu_eager_mode`), and the
    eager mode decides which ops torch_tpu fuses into which programs. Same
    pattern as the `eager_mode` fixture in
    tests/layers/adapter/test_indexer_topk_rows_update.py.
    """
    if device.type != "tpu":
        pytest.skip("needs the TPU compile cache")
    previous = torch.tpu.eager_mode
    try:
        torch.tpu.eager_mode = torch.tpu.EagerMode.DEFER_AND_FUSE
        yield
    finally:
        torch.tpu.eager_mode = previous


@pytest.mark.tpu_test
def test_warmed_sampling_copies_serve_refresh_without_compiling(
    monkeypatch, device, defer_and_fuse
):
    """With `sampling_copies_whole` and the serving eager mode
    (DEFER_AND_FUSE), `_precompile_sampling_copies` warms the whole-buffer
    copies; served `refresh_metadata` calls then issue the subset of copies
    the live requests need (a greedy-only batch skips temperature, top_p and
    top_k; penalties add three more), for 1 to 4 live requests, and compile no
    new program."""
    _features(monkeypatch, sampling_copies_whole=True)
    ib = gpu_input_batch.InputBatch(
        max_num_reqs=8,
        max_model_len=64,
        max_num_batched_tokens=16,
        device=device,
        vocab_size=16,
        block_sizes=[16],
        max_num_blocks_per_req=[4],
        logitsprocs=LogitsProcessors(),
        logitsprocs_need_output_token_ids=False,
    )
    runner = SimpleNamespace(
        input_batch=ib, _precompile_timed=lambda name: nullcontext()
    )
    _bind(runner, "_precompile_sampling_copies")
    runner._precompile_sampling_copies()
    before = _num_compilations()

    penalties = dict(
        frequency_penalty=0.2, presence_penalty=0.3, repetition_penalty=1.1
    )
    # A greedy row first (all_greedy batch), then sampled rows, one of them
    # with penalties.
    params = [
        (0.0, 0, 1.0, {}),
        (0.5, 4, 0.9, {}),
        (0.7, 8, 0.8, penalties),
        (0.9, 2, 0.95, {}),
    ]
    buffers = [
        ib.temperature,
        ib.top_p,
        ib.top_k,
        ib.frequency_penalties,
        ib.presence_penalties,
        ib.repetition_penalties,
    ]
    for i, (temperature, top_k, top_p, extra) in enumerate(params):
        ib.add_request(_sampled_request(f"r{i}", temperature, top_k, top_p, **extra))
        ib.refresh_metadata()
        # The copies run when their buffers are materialized, as one
        # sequence, the way a served step reaches them.
        synchronize_tensors(buffers)
    assert _num_compilations() == before, (
        "a served refresh compiled a program after the warm-up"
    )

    sampled = params[1:]
    assert ib.temperature.cpu()[1:4].tolist() == pytest.approx([p[0] for p in sampled])
    assert ib.top_k.cpu()[1:4].tolist() == [p[1] for p in sampled]
    assert ib.top_p.cpu()[1:4].tolist() == pytest.approx([p[2] for p in sampled])
    assert ib.frequency_penalties.cpu()[2].item() == pytest.approx(0.2)
    assert ib.presence_penalties.cpu()[2].item() == pytest.approx(0.3)
    assert ib.repetition_penalties.cpu()[2].item() == pytest.approx(1.1)
