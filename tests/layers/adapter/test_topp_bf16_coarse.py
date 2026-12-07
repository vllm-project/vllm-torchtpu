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
"""TPU_SAMPLER_TOPP_BF16_COARSE: the float32 bisection on bfloat16 values
resolves the 16 low bits in one predicate call and returns the same
threshold (and so the same masks and sampled tokens) as the 32-step search."""

import pytest
import torch

import vllm_torchtpu.envs as envs
from vllm_torchtpu.layers.adapter.sample import top_k_top_p as sampling
from vllm_torchtpu.layers.adapter.sample.rejection_sampler import sample_bonus

_MAX = torch.finfo(torch.bfloat16).max
_TINY = torch.finfo(torch.bfloat16).tiny

# bfloat16-representable thresholds over the whole float32 order.
_THRESHOLDS = torch.tensor(
    [-_MAX, -3.0e38, -1.0e10, -10.5, -1.0, -_TINY, -1e-40, -0.0, 0.0, 1e-40,
     _TINY, 1e-6, 0.0078125, 0.5, 1.0, 3.25, 1.0e10, 3.0e38, _MAX],
    dtype=torch.bfloat16,
).to(torch.float32)


def _calls(monkeypatch):
    """Records the ``low_bits`` of every `_int32_bsearch` call."""
    seen = []
    real = sampling._int32_bsearch

    def spy(batch_shape, predicate, device, low_bits=0):
        seen.append(low_bits)
        return real(batch_shape, predicate, device, low_bits)

    monkeypatch.setattr(sampling, "_int32_bsearch", spy)
    return seen


@pytest.mark.parametrize("strict", [False, True])
def test_float32_search_low_bits_same_on_bf16_steps(strict):
    thr = _THRESHOLDS

    def predicate(x):
        return x > thr if strict else x >= thr

    full = sampling._float32_bsearch(thr.shape, predicate, thr.device)
    coarse = sampling._float32_bsearch(thr.shape, predicate, thr.device, 16)
    assert torch.equal(full.view(torch.int32), coarse.view(torch.int32))


def test_float32_search_low_bits_constant_predicates():
    shape = (3,)
    for value in (False, True):
        def predicate(x, value=value):
            return torch.full(x.shape, value)

        full = sampling._float32_bsearch(shape, predicate, torch.device("cpu"))
        coarse = sampling._float32_bsearch(
            shape, predicate, torch.device("cpu"), 16
        )
        assert torch.equal(full.view(torch.int32), coarse.view(torch.int32))


def test_int32_search_low_bits_needs_bf16_steps():
    # A step inside a run breaks the condition: the shortcut must not be
    # used on float32 values (the flag keys on bfloat16 only).
    thr = torch.tensor([0x12345, -0x12345], dtype=torch.int32)
    full = sampling._int32_bsearch(thr.shape, lambda x: x > thr, thr.device)
    coarse = sampling._int32_bsearch(thr.shape, lambda x: x > thr, thr.device, 16)
    assert torch.equal(full, thr)
    assert not torch.equal(coarse, thr)


def _bf16_logits(seed, rows=6, vocab=4096):
    g = torch.Generator().manual_seed(seed)
    logits = torch.randn(rows, vocab, generator=g) * torch.tensor(
        [[0.5], [2.0], [6.0], [12.0], [1.0], [30.0]]
    )[:rows]
    logits[0, :64] = 4.0  # ties at the top
    logits[4] = 0.0  # flat row
    return logits.to(torch.bfloat16)


def _boundary_p(logits):
    """p values on the exact bf16 cumulative masses (the adversarial case)."""
    probs = torch.softmax(logits, dim=-1)
    top = torch.sort(probs, dim=-1, descending=True).values
    cum = torch.cumsum(top, dim=-1)
    return torch.stack([cum[r, min(r * 7 + 3, cum.shape[1] - 1)] for r in range(len(cum))]).to(
        torch.float32
    )


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("p_kind", ["random", "boundary", "edge"])
def test_topp_mask_bf16_coarse_bitwise(monkeypatch, seed, p_kind):
    logits = _bf16_logits(seed)
    rows = logits.shape[0]
    if p_kind == "random":
        p = torch.rand(rows, generator=torch.Generator().manual_seed(seed)) * 0.98 + 0.01
    elif p_kind == "boundary":
        p = _boundary_p(logits)
    else:
        p = torch.tensor([1e-9, 0.95, 0.999999, 1.0, 0.5, 1.5])[:rows]
    p = p.view(rows, 1)
    monkeypatch.setattr(envs, "TPU_SAMPLER_TOPP_BF16_COARSE", False)
    expected = sampling.topp_mask(logits, p)
    monkeypatch.setattr(envs, "TPU_SAMPLER_TOPP_BF16_COARSE", True)
    seen = _calls(monkeypatch)
    out = sampling.topp_mask(logits, p)
    assert seen == [16]
    assert torch.equal(out.view(torch.int16), expected.view(torch.int16))


@pytest.mark.parametrize("seed", range(4))
def test_topk_mask_bf16_coarse_bitwise(monkeypatch, seed):
    logits = _bf16_logits(seed)
    logits[1, :8] = -3.0  # negative cutoffs with ties
    k = torch.tensor([[1], [5], [40], [4096], [3], [100]])
    monkeypatch.setattr(envs, "TPU_SAMPLER_TOPP_BF16_COARSE", False)
    expected = sampling.topk_mask(logits, k)
    neg = sampling.topk_mask(-logits.abs(), k)
    monkeypatch.setattr(envs, "TPU_SAMPLER_TOPP_BF16_COARSE", True)
    seen = _calls(monkeypatch)
    out = sampling.topk_mask(logits, k)
    neg_out = sampling.topk_mask(-logits.abs(), k)
    assert seen == [16, 16]
    assert torch.equal(out.view(torch.int16), expected.view(torch.int16))
    assert torch.equal(neg_out.view(torch.int16), neg.view(torch.int16))


def test_float32_values_keep_full_search(monkeypatch):
    logits = _bf16_logits(0).to(torch.float32)
    p = torch.full((logits.shape[0], 1), 0.9)
    monkeypatch.setattr(envs, "TPU_SAMPLER_TOPP_BF16_COARSE", True)
    seen = _calls(monkeypatch)
    sampling.topp_mask(logits, p)
    assert seen == [0]


def test_flag_off_keeps_full_search(monkeypatch):
    logits = _bf16_logits(0)
    p = torch.full((logits.shape[0], 1), 0.9)
    monkeypatch.setattr(envs, "TPU_SAMPLER_TOPP_BF16_COARSE", False)
    seen = _calls(monkeypatch)
    sampling.topp_mask(logits, p)
    assert seen == [0]


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("apply_top_k", [False, True])
def test_bonus_sample_tokens_bitwise(monkeypatch, seed, apply_top_k):
    """The keyed verify's bonus sampler on bf16 logits and temperatures."""
    g = torch.Generator().manual_seed(100 + seed)
    rows, vocab = 8, 4096
    logits = (torch.randn(rows, vocab, generator=g) * 4).to(torch.bfloat16)
    temps = torch.tensor([1.0, 0.7, 0.0, 1.3, 1.0, 0.5, 1.0, 2.0]).view(rows, 1)
    temps = temps.to(torch.bfloat16)
    u = torch.rand(rows, vocab, generator=g)
    top_k = torch.tensor([0, 20, 0, 0, 5, 0, 0, 50]).view(rows, 1)
    top_p = torch.tensor([0.95, 0.9, 1.0, 0.8, 0.95, 0.99, 1.0, 0.6]).view(rows, 1)
    monkeypatch.setattr(envs, "TPU_SAMPLER_TOPP_BF16_COARSE", False)
    expected = sample_bonus(logits, temps, u, top_k, top_p, 0, True, apply_top_k)
    monkeypatch.setattr(envs, "TPU_SAMPLER_TOPP_BF16_COARSE", True)
    out = sample_bonus(logits, temps, u, top_k, top_p, 0, True, apply_top_k)
    assert torch.equal(out, expected)
