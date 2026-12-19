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
"""Runner side of FlashNucleus: load-time setup, warmup, and per-chunk
sampling through ``TPUModelRunner``."""

import logging
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
from vllm import SamplingParams
from vllm.v1.outputs import LogprobsTensors

from tests.layers.adapter.flash_nucleus_test_utils import (
    HIDDEN,
    assert_exact_sample,
    exact_inputs,
    install_host_op,
    make_owner,
)
from tests.runner.test_distributed_sampling import _capture_vllm_logs, _make_batch
from vllm_torchtpu.layers.adapter.custom_ops import flash_nucleus_op
from vllm_torchtpu.layers.adapter.sample import flash_nucleus as flash_nucleus_ops
from vllm_torchtpu.layers.adapter.sample.flash_nucleus import (
    FlashNucleusMode,
    FlashNucleusSample,
)
from vllm_torchtpu.runner import (
    distributed_sampling,
    flash_nucleus,
    token_id_logprobs,
)
from vllm_torchtpu.runner.distributed_sampling import (
    VocabParallelSamplingConfig as Config,
)
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

VOCAB = 2000
BF16 = torch.bfloat16
BUCKET = 8


def _init(owner, **overrides):
    kwargs = {"dp_lockstep": False, "speculative": False, "hidden_dtype": BF16}
    return flash_nucleus.init(owner, **(kwargs | overrides))


class _Call(SimpleNamespace):
    temperatures: torch.Tensor
    top_k: torch.Tensor
    top_p: torch.Tensor
    u: torch.Tensor
    need_rank: torch.Tensor
    out: FlashNucleusSample


def _host_runner(monkeypatch, owner, device: str = "cpu"):
    """A ``TPUModelRunner`` holding only what FlashNucleus sampling reads.

    On the host the compiled method is replaced by its uncompiled body, over
    an op that runs the kernel's jax function; ``calls`` records what it
    received.
    """
    sampler = _init(owner)
    assert sampler is not None
    runner = object.__new__(TPUModelRunner)
    runner._distributed_sampling_owner = sampler.owner
    runner._flash_nucleus_head = sampler.head
    runner.device = torch.device(device)
    runner.vocab_size = VOCAB
    runner._unfenced_h2d_sources = []
    runner._registered_h2d_sources = set()
    runner.calls = []
    if device == "cpu":
        install_host_op(monkeypatch, sampler.head)
        compiled = TPUModelRunner.sample_flash_nucleus.__wrapped__

        def record(hidden_states, temperatures, top_k, top_p, u, need_rank):
            out = compiled(
                runner, hidden_states, temperatures, top_k, top_p, u, need_rank
            )
            runner.calls.append(
                _Call(
                    temperatures=temperatures,
                    top_k=top_k,
                    top_p=top_p,
                    u=u,
                    need_rank=need_rank,
                    out=out,
                )
            )
            return out

        runner.sample_flash_nucleus = record
    return runner


def test_init_resolves_the_head_and_registers_its_op():
    table, _ = exact_inputs(VOCAB, 1, BF16, seed=0)
    owner = make_owner(table, soft_cap=8.0)

    sampler = _init(owner, dp_lockstep=True)

    assert sampler is not None and sampler.owner is owner
    assert sampler.head == flash_nucleus_ops.resolve_head(owner, BF16)
    assert sampler.head.config in flash_nucleus_op._ops


def test_init_resolves_a_tensor_parallel_head_as_all_and_logs_it(monkeypatch):
    table, _ = exact_inputs(VOCAB, 1, BF16, seed=0)
    owner = make_owner(table)
    owner.lm_head.tp_size = 2
    build_op = mock.Mock()
    monkeypatch.setattr(flash_nucleus_ops, "build_op", build_op)

    with _capture_vllm_logs(logging.INFO) as records:
        sampler = _init(owner)

    assert sampler == flash_nucleus.FlashNucleusSampler(owner, None)
    assert sampler.owner is distributed_sampling.resolve_head_owner(
        owner, False, config=Config.ALL
    )
    build_op.assert_not_called()
    messages = [record.getMessage() for record in records]
    assert messages == [
        "tpu_vocab_parallel_sampling=flash_nucleus: FlashNucleus applies at TP=1. "
        'Using the "all" sampling paths at TP=2.'
    ]


@pytest.mark.parametrize(
    ("owner_kwargs", "tensor_parallel", "init_kwargs", "reason"),
    [
        ({}, False, {"speculative": True}, "speculative decoding"),
        ({}, True, {"dp_lockstep": True}, "expert-parallel data parallelism"),
        ({"bias": True}, False, {}, "lm_head has a bias"),
        ({}, False, {"hidden_dtype": torch.float32}, "torch.float32 hidden states"),
    ],
)
def test_init_warns_once_and_returns_none(
    owner_kwargs, tensor_parallel, init_kwargs, reason
):
    table, _ = exact_inputs(VOCAB, 1, BF16, seed=0)
    owner = make_owner(table, **owner_kwargs)
    if tensor_parallel:
        owner.lm_head.tp_size = 2

    with _capture_vllm_logs(logging.WARNING) as records:
        assert _init(owner, **init_kwargs) is None

    messages = [record.getMessage() for record in records]
    assert len(messages) == 1, messages
    assert "tpu_vocab_parallel_sampling=flash_nucleus" in messages[0]
    assert reason in messages[0]


def _sampling_batch(*params: SamplingParams, logprobs: tuple[str, ...] = ()):
    """A batch of requests ``r0, r1, ...``; those in ``logprobs`` ask for the
    sampled token's logprob."""
    input_batch, _ = _make_batch(
        *params, max_num_logprobs=0 if logprobs else None, vocab_size=VOCAB
    )
    input_batch.num_logprobs = dict.fromkeys(logprobs, 0)
    return input_batch


@pytest.fixture
def chunk(monkeypatch):
    """A runner whose batch holds three requests; the chunk under test is the
    last two, padded to a bucket of four rows."""
    table, hidden_states = exact_inputs(VOCAB, 4, BF16, seed=4)
    owner = make_owner(table, soft_cap=8.0)
    runner = _host_runner(monkeypatch, owner)
    runner.input_batch = _sampling_batch(
        SamplingParams(temperature=0.5, top_k=3),
        SamplingParams(temperature=0.75, top_k=40, top_p=0.5),
        SamplingParams(temperature=1.5),
    )
    return SimpleNamespace(
        runner=runner,
        hidden_states=hidden_states,
        logits=owner.logits_processor(owner.lm_head, hidden_states).float(),
    )


def _sample(chunk, generator=None):
    tokens, logprobs = chunk.runner._sample_distributed(
        chunk.hidden_states, FlashNucleusMode.CANDIDATES, 1, 3, generator
    )
    assert logprobs is None
    return tokens


def test_sample_chunk_returns_logprobs_with_exact_ranks_for_requests_that_asked(
    chunk,
):
    chunk.runner.input_batch = _sampling_batch(
        SamplingParams(temperature=1.0),
        SamplingParams(temperature=1.0, top_k=40),
        SamplingParams(temperature=0.0),
        logprobs=("r2",),
    )

    tokens, logprobs = chunk.runner._sample_distributed(
        chunk.hidden_states, FlashNucleusMode.CANDIDATES, 1, 3, None
    )

    (call,) = chunk.runner.calls
    assert call.need_rank.tolist() == [False, True, False, False]
    assert logprobs is call.out.logprobs
    assert torch.equal(logprobs.logprob_token_ids, tokens.to(torch.int32))
    assert_exact_sample(
        chunk.logits[1:2],
        torch.tensor([0.0]),
        torch.tensor([0]),
        torch.tensor([1.0]),
        tokens[1:2, 0],
        logprobs.logprobs[1:2, 0],
        logprobs.selected_token_ranks[1:2],
    )


def test_chunk_logprobs_come_from_the_sampler_or_the_full_logits():
    runner = object.__new__(TPUModelRunner)
    runner.gather_logprobs = lambda logits, tokens: ("gathered", logits, tokens)
    sampled = LogprobsTensors(torch.zeros(1), torch.zeros(1), torch.zeros(1))
    logits, tokens = torch.zeros((1, 4)), torch.zeros((1, 1))

    step = dict(cur_start_idx=0, num_reqs=1, plan=token_id_logprobs.StepPlan())

    assert token_id_logprobs.chunk_logprobs(runner, sampled, tokens, **step) is sampled
    assert token_id_logprobs.chunk_logprobs(runner, logits, tokens, **step) == (
        "gathered",
        logits,
        tokens,
    )


def test_sample_chunk_pads_the_bucket_with_greedy_rows(chunk):
    tokens = _sample(chunk)

    (call,) = chunk.runner.calls
    assert call.temperatures.tolist() == [0.75, 1.5, 0.0, 0.0]
    assert call.temperatures.dtype == torch.float32
    # An unset top_k, stored as the vocabulary size, is uploaded as 0.
    assert call.top_k.tolist() == [40, 0, 0, 0]
    assert call.top_k.dtype == torch.int32
    assert call.top_p.tolist() == [0.5, 1.0, 1.0, 1.0]
    assert call.need_rank.tolist() == [False] * 4
    assert tokens.shape == (4, 1) and tokens.dtype == torch.int64
    assert torch.equal(tokens[2:, 0], chunk.logits[2:].argmax(dim=-1))


def test_sample_chunk_tokens_are_exact(chunk):
    tokens = _sample(chunk, torch.Generator().manual_seed(5))

    (call,) = chunk.runner.calls
    assert tokens is call.out.token_ids
    assert_exact_sample(
        chunk.logits,
        call.temperatures,
        call.top_k,
        call.top_p,
        tokens[:, 0],
        call.out.logprobs.logprobs[:, 0],
        # Ranks are not requested, so compare the ones the kernel would give.
        (chunk.logits >= chunk.logits.gather(1, tokens)).sum(dim=-1),
    )


def test_sample_chunk_draws_uniforms_from_the_shared_generator(chunk):
    _sample(chunk, torch.Generator().manual_seed(6))

    width = flash_nucleus_ops.rng_width(chunk.runner._flash_nucleus_head)
    want = torch.rand((4, width), generator=torch.Generator().manual_seed(6))
    assert torch.equal(chunk.runner.calls[0].u, want)


def test_sample_chunk_keeps_its_host_tensors_until_the_next_fence(chunk):
    _sample(chunk)

    staged = [host for host, _ in chunk.runner._unfenced_h2d_sources]
    assert [host.dtype for host in staged] == [
        torch.float32,
        torch.int32,
        torch.float32,
        torch.bool,
    ]
    assert all(host.shape == (4,) for host in staged)


def test_precompile_warms_every_bucket(monkeypatch):
    table, _ = exact_inputs(VOCAB, 1, BF16, seed=0)
    runner = _host_runner(monkeypatch, make_owner(table))
    runner.model_config = SimpleNamespace(get_hidden_size=lambda: HIDDEN, seed=6)
    runner._sampling_generator = None
    runner._hidden_states_dtype = BF16
    runner.num_reqs_paddings = [4, BUCKET]
    runner.check_recompilation = False
    monkeypatch.setattr(flash_nucleus, "synchronize_tensors", lambda tensors: None)

    flash_nucleus.precompile(runner)

    width = flash_nucleus_ops.rng_width(runner._flash_nucleus_head)
    assert [tuple(call.u.shape) for call in runner.calls] == [
        (4, width),
        (BUCKET, width),
    ]
    # Drawn from the serving generator, which compiles its own program.
    want = torch.rand((4, width), generator=torch.Generator().manual_seed(6))
    assert torch.equal(runner.calls[0].u, want)
    # Greedy rows keep warmup off the kernel's exact fallback.
    assert all(not call.temperatures.any() for call in runner.calls)
    assert all(not call.need_rank.any() for call in runner.calls)


def _tpu_runner(**owner_kwargs):
    """The runner of ``_host_runner`` on TPU, with the real compiled method."""
    import torch_tpu  # noqa: F401

    table, hidden_states = exact_inputs(VOCAB, BUCKET, BF16, seed=7)
    owner = make_owner(table, **owner_kwargs).to("tpu")
    runner = _host_runner(None, owner, device="tpu")
    runner.model_config = SimpleNamespace(get_hidden_size=lambda: HIDDEN, seed=8)
    runner._sampling_generator = None
    runner._hidden_states_dtype = BF16
    runner.num_reqs_paddings = [BUCKET]
    runner.check_recompilation = False

    @torch.compile(backend="tpu", fullgraph=True, dynamic=False)
    def full_logits(hidden_states):
        return owner.logits_processor(owner.lm_head, hidden_states)

    hidden_states = hidden_states.to("tpu")
    logits = full_logits(hidden_states).cpu().float()
    return runner, hidden_states, logits


@pytest.mark.tpu_test
def test_compiled_sampling_is_exact_and_warmed_by_precompile_on_tpu():
    """After ``precompile``, serving a chunk compiles nothing, and its tokens
    are exact against the compiled ``LogitsProcessor``."""
    runner, hidden_states, logits = _tpu_runner(soft_cap=30.0, scale=0.9)
    params = [
        SamplingParams(temperature=0.0),
        SamplingParams(temperature=0.5, top_k=3),
        SamplingParams(temperature=0.75, top_k=40, top_p=0.5),
        SamplingParams(temperature=1.0, top_p=0.9),
        SamplingParams(temperature=1.5),
    ]
    requests = tuple(f"r{i}" for i in range(len(params)))
    runner.input_batch = _sampling_batch(*params, logprobs=requests)
    generator = runner._get_sampling_generator()
    padding = BUCKET - len(params)
    temperatures = torch.tensor([p.temperature for p in params] + [0.0] * padding)
    top_k = torch.tensor([max(p.top_k, 0) for p in params] + [0] * padding)
    top_p = torch.tensor([p.top_p for p in params] + [1.0] * padding)

    flash_nucleus.precompile(runner)
    graphs = len(torch.tpu._get_cache_stats().per_entry_stats)
    tokens, logprobs = runner._sample_distributed(
        hidden_states, FlashNucleusMode.CANDIDATES, 0, len(params), generator
    )
    assert len(torch.tpu._get_cache_stats().per_entry_stats) == graphs

    tokens = tokens.cpu()
    assert tokens.shape == (BUCKET, 1) and tokens.dtype == torch.int64
    assert torch.equal(logprobs.logprob_token_ids.cpu(), tokens.to(torch.int32))
    # The padding rows did not ask for a rank; check them as greedy rows.
    ranks = logprobs.selected_token_ranks.cpu()
    ranks[len(params) :] = 1
    assert_exact_sample(
        logits,
        temperatures,
        top_k,
        top_p,
        tokens[:, 0],
        logprobs.logprobs.cpu()[:, 0],
        ranks,
    )
