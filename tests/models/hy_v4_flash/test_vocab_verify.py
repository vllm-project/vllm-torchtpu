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
"""Tests for Hy4-Flash's vocab-parallel verify (models/hy_v4_flash/vocab_verify.py).
`verify_spec_vocab_parallel` itself is tested in
tests/runner/test_distributed_sampling.py."""

from types import SimpleNamespace

import pytest
import torch

from tests.models.hy_v4_flash.settings_test_utils import install_settings
from vllm_torchtpu.layers.adapter.sample.rejection_sampler import (
    PLACEHOLDER_TOKEN_ID,
)
from vllm_torchtpu.models.hy_v4_flash import vocab_verify


def test_verify_chunk_calls_main_verify_in_pure_temp_mode(monkeypatch):
    seen = {}

    def fake_verify(*args, mode):
        seen.update(args=args, mode=mode)
        return "tokens"

    monkeypatch.setattr(
        vocab_verify.sampling_ops, "verify_spec_vocab_parallel", fake_verify
    )
    names = [
        "rows",
        "bonus",
        "target",
        "drafts",
        "num_drafts",
        "segments",
        "groups",
        "temps",
        "top_k",
        "top_p",
        "accept_u",
        "sample_u",
    ]
    args = {name: object() for name in names}

    out = vocab_verify.verify_chunk(None, *args.values(), 5)

    assert out == "tokens"
    assert seen["mode"] is vocab_verify.sampling_ops.DistributedSamplingMode.PURE_TEMP
    a = args
    assert seen["args"] == (
        None,
        a["rows"],
        a["drafts"],
        a["num_drafts"],
        a["target"],
        a["bonus"],
        a["segments"],
        a["groups"],
        5,
        a["temps"],
        a["top_k"],
        a["top_p"],
        a["accept_u"],
        a["sample_u"],
    )


def _runner(eligible, temps, top_k, top_p):
    batch = SimpleNamespace(
        temperature_cpu_tensor=torch.tensor(temps),
        top_k_cpu_tensor=torch.tensor(top_k, dtype=torch.int32),
        top_p_cpu_tensor=torch.tensor(top_p),
    )
    return SimpleNamespace(
        vocab_shard_sampling_eligible=lambda: eligible,
        input_batch=batch,
        vocab_size=1000,
        select_sample_hidden_states=lambda hidden, indices: hidden[indices],
    )


@pytest.mark.parametrize(
    "eligible, top_k, top_p, keeps_rows",
    [
        (True, [1000, 0], [1.0, 1.0], True),
        (False, [1000, 0], [1.0, 1.0], False),
        (True, [50, 0], [1.0, 1.0], False),
        (True, [1000, 0], [0.9, 1.0], False),
    ],
)
def test_logits_keeps_rows_only_for_plain_temperature_chunks(
    eligible, top_k, top_p, keeps_rows
):
    owner = SimpleNamespace(
        lm_head=SimpleNamespace(tp_size=2, num_embeddings_per_partition=500)
    )
    verify = vocab_verify.VocabParallelVerify(owner)
    runner = _runner(eligible, [0.7, 0.0], top_k, top_p)
    hidden = torch.arange(12, dtype=torch.float32).view(6, 2)
    indices = torch.tensor([4, 1])
    rows = verify.logits(runner, hidden, indices, 0, 2)
    if keeps_rows:
        assert isinstance(rows, vocab_verify.VerifyRows)
        assert torch.equal(rows.hidden, hidden[indices])
    else:
        assert rows is None


def test_sample_leaves_full_logits_to_the_runner():
    owner = SimpleNamespace(
        lm_head=SimpleNamespace(tp_size=2, num_embeddings_per_partition=500)
    )
    verify = vocab_verify.VocabParallelVerify(owner)
    chunk = SimpleNamespace(logits=torch.zeros(4, 1000))
    assert verify.sample(None, chunk) is None


def test_resolve_needs_the_switch_and_speculative_decoding(monkeypatch):
    runner = SimpleNamespace(speculative_config=None)
    install_settings(monkeypatch, vocab_parallel_verify=True)
    assert vocab_verify.VocabParallelVerify.resolve(runner) is None
    runner.speculative_config = SimpleNamespace(num_speculative_tokens=5)
    install_settings(monkeypatch, vocab_parallel_verify=False)
    assert vocab_verify.VocabParallelVerify.resolve(runner) is None


@pytest.mark.tpu_test
def test_compiled_verify_accepts_rejects_and_recovers(
    tensor_parallel_group, monkeypatch
):
    """`_verify` compiled on one chip (one rank, so the all-gather and the
    all-reduce are the identity): a greedy request keeps its argmax drafts
    up to a wrong one, a request drawn u = 0 keeps every draft and gets a
    bonus token, and one drawn u = 1 rejects its first draft and recovers
    another token."""
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.logits_processor import LogitsProcessor
    from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead

    from vllm_torchtpu.layers.adapter.sample import distributed_sampling as ops

    monkeypatch.setattr(ops, "tensor_model_parallel_all_gather", lambda t, dim=-1: t)
    monkeypatch.setattr(ops, "tensor_model_parallel_all_reduce", lambda t: t)
    vocab, hidden, k = 4224, 256, 5
    gen = torch.Generator().manual_seed(3)
    owner = torch.nn.Module()
    owner.lm_head = ParallelLMHead(vocab, hidden, params_dtype=torch.bfloat16)
    owner.lm_head.weight.data = (torch.randn(vocab, hidden, generator=gen) * 0.1).to(
        torch.bfloat16
    )
    # The shard bounds the TPU plugin registers on every lm_head.
    for name in ("org_vocab_start_index", "num_org_vocab_padding"):
        owner.lm_head.register_buffer(name, torch.tensor(0), persistent=False)
    with set_current_vllm_config(VllmConfig()):
        owner.logits_processor = LogitsProcessor(vocab)
    owner = owner.to("tpu")
    rows = torch.randn(18, hidden, generator=gen).to(torch.bfloat16)
    logits = owner.logits_processor(owner.lm_head, rows.to("tpu")).float().cpu()
    argmax = logits.argmax(dim=-1).to(torch.int32)
    # Request r verifies rows 6r .. 6r + 4; row 6r + 5 is its bonus row.
    target = torch.tensor([*range(0, 5), *range(6, 11), *range(12, 17), 0])
    drafts = argmax[target].clone()
    drafts[3] = (argmax[3] + 1) % vocab
    drafts[-1] = -1
    accept_u = torch.cat([torch.full((10,), 0.0), torch.full((6,), 1.0)])
    width = ops.rng_width(ops.DistributedSamplingMode.PURE_TEMP, 1, vocab)
    args = [
        rows,
        torch.tensor([5, 11, 17], dtype=torch.int32),
        target.to(torch.int32),
        drafts,
        torch.tensor([k, k, k], dtype=torch.int32),
        torch.tensor([0] * 5 + [1] * 5 + [2] * 5 + [3], dtype=torch.int64),
        torch.tensor([*range(5)] * 3 + [0], dtype=torch.int32),
        torch.tensor([[0.0], [1.0], [1.0]]),
        torch.zeros((3, 1), dtype=torch.int32),
        torch.ones((3, 1)),
        accept_u,
        torch.rand((3, width), generator=gen),
    ]

    out = vocab_verify._verify(owner, *(a.to("tpu") for a in args), k).cpu()

    assert out[0].tolist() == [*argmax[[0, 1, 2, 3]].tolist(), -1, -1]
    assert out[1, :k].tolist() == drafts[5:10].tolist()
    assert 0 <= int(out[1, k]) < vocab
    assert out[2, 0] != drafts[10] and 0 <= int(out[2, 0]) < vocab
    assert out[2, 1:].tolist() == [PLACEHOLDER_TOKEN_ID] * k
