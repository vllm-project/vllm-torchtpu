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
"""The exporter's sampler is a copy of the TPU runner's; the two must agree."""

from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from vllm_torchtpu.experimental.export import random_sample
from vllm_torchtpu.runner import tpu_runner
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner


def _runner_sample(*args, **kwargs):
    runner = SimpleNamespace()
    runner._apply_temperature = TPUModelRunner._apply_temperature.__get__(runner)
    return TPUModelRunner.sample_from_logits.__wrapped__(runner, *args, **kwargs)


@pytest.mark.parametrize(
    "all_greedy,apply_topk_topp", [(False, True), (False, False), (True, True)]
)
def test_exporter_sampler_matches_the_tpu_runner(all_greedy, apply_topk_topp):
    generator = torch.Generator().manual_seed(0)
    rows, vocab = 6, 97
    logits = torch.randn(rows, vocab, generator=generator)
    # Greedy rows (0 and below SAMPLING_EPS) next to sampled ones.
    temperatures = torch.tensor([[0.0], [0.5], [1.0], [1.5], [1e-6], [0.8]])
    u = torch.rand(rows, vocab, generator=generator)
    top_k = torch.tensor([[0], [5], [0], [20], [3], [1]], dtype=torch.int32)
    top_p = torch.tensor([[1.0], [0.9], [0.5], [1.0], [0.7], [0.95]])
    kwargs = {"all_greedy": all_greedy, "apply_topk_topp": apply_topk_topp}

    expected = _runner_sample(logits, temperatures, u, top_k, top_p, **kwargs)
    actual = random_sample.sample_from_logits(
        logits, temperatures, u, top_k, top_p, **kwargs
    )
    torch.testing.assert_close(actual, expected)


def test_exporter_greedy_threshold_matches_the_tpu_runner():
    assert random_sample.SAMPLING_EPS == tpu_runner.SAMPLING_EPS


def test_exporter_candidate_blocks_match_the_tpu_runner():
    """The exporter's candidate path (blocks by sort) samples as the runner's
    (blocks by `torch.topk`), on mixed rows of a vocabulary of whole blocks."""
    generator = torch.Generator().manual_seed(1)
    rows, vocab, blocks = 8, 128 * 80, 16
    logits = torch.randn(rows, vocab, generator=generator) * 3
    temperatures = torch.tensor(
        [[0.0], [0.5], [1.0], [1.5], [0.7], [0.8], [1.2], [0.9]]
    )
    u = torch.rand(rows, vocab, generator=generator)
    top_k = torch.tensor([[0], [1], [3], [8], [5], [2], [8], [0]]).to(torch.int32)
    top_p = torch.tensor([[1.0], [0.9], [0.5], [1.0], [0.95], [1.0], [0.7], [1.0]])
    kwargs = {"all_greedy": False, "topk_candidates": blocks}

    expected = _runner_sample(logits, temperatures, u, top_k, top_p, **kwargs)
    with mock.patch.object(
        random_sample,
        "apply_top_k_top_p_candidates",
        wraps=random_sample.apply_top_k_top_p_candidates,
    ) as spy:
        actual = random_sample.sample_from_logits(
            logits, temperatures, u, top_k, top_p, **kwargs
        )
        spy.assert_called_once()
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("seed", range(4))
def test_exporter_candidate_mask_matches_the_layer(seed):
    from vllm_torchtpu.layers.adapter.sample import top_k_top_p

    generator = torch.Generator().manual_seed(seed)
    rows, vocab, blocks = 16, 128 * 96, 64
    logits = torch.randn(rows, vocab, generator=generator) * 3
    top_k = torch.randint(1, blocks // 2 + 1, (rows, 1), generator=generator)
    top_p = torch.where(torch.rand(rows, 1, generator=generator) < 0.5, 0.9, 1.0)
    torch.testing.assert_close(
        random_sample.apply_top_k_top_p_candidates(logits, top_k, top_p, blocks),
        top_k_top_p.apply_top_k_top_p_candidates(logits, top_k, top_p, blocks),
    )


@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("tpu", marks=pytest.mark.tpu_test)]
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@torch.inference_mode()
def test_exporter_candidate_blocks_with_masked_logits_compiled(device, dtype):
    from vllm_torchtpu.layers.adapter.sample import top_k_top_p

    gen = torch.Generator().manual_seed(0)
    vocab_size = 128 * 400
    logits = (torch.randn(4, vocab_size, generator=gen) * 3).to(dtype)
    logits[:, -200:] = float("-inf")
    logits[:, 5000] = float("-inf")
    logits[3] = float("-inf")
    logits[3, 100:160] = torch.randn(60, generator=gen).to(dtype)
    top_k = torch.full((4, 1), 20, dtype=torch.int32)
    top_p_val = 1.0 if dtype == torch.bfloat16 else 0.95
    top_p = torch.full((4, 1), top_p_val, dtype=torch.float32)

    expected = top_k_top_p.apply_top_k_top_p(logits.float(), top_k, top_p).to(dtype)
    compiled = torch.compile(
        lambda x, k, p: random_sample.apply_top_k_top_p_candidates(x, k, p, 64),
        backend="eager" if device == "cpu" else "tpu",
        fullgraph=True,
        dynamic=False,
    )
    result = compiled(logits.to(device), top_k.to(device), top_p.to(device)).cpu()
    torch.testing.assert_close(result, expected, rtol=0, atol=0)
