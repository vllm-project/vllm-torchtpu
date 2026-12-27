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
"""TPU_SAMPLER_TOPP_LOGIT_SEARCH: `_logit_threshold` keeps, on every row,
the tokens the 32-step `_float32_bsearch` threshold keeps (boundary p, ties
the scaling collapses, top-k masked rows, p outside (0, 1], NaN p), with the
reduction counts it claims."""

import pytest
import torch

import vllm_torchtpu.envs as envs
from vllm_torchtpu.layers.adapter.sample import top_k_top_p as sampling

# Mass reductions over the vocabulary per search, then one min.
_CALLS = {1: 16, 3: 8 * 3}


def _mass_below_p(probs, p, calls):
    """`_rows_threshold`'s predicate on a kept set, op for op."""
    zero = torch.zeros_like(probs)

    def mass_below_p(kept):
        calls.append(1)
        return torch.sum(torch.where(kept, probs, zero), dim=-1) < p

    return mass_below_p


def _scaled(seed, rows, vocab, temps=None):
    """bf16 logits with ties at the top and near zero, and their f32 scaled
    copy (as `_target_probs` scales them)."""
    g = torch.Generator().manual_seed(seed)
    scale = torch.tensor([0.3, 1.0, 3.0, 8.0, 20.0, 1.0, 2.0, 5.0, 40.0])
    logits = torch.randn(rows, vocab, generator=g) * scale[:rows, None]
    logits[0, : vocab // 8] = logits[0].max()
    # Distinct tiny logits that one f32 value of logit - max covers.
    logits[1, : vocab // 4] = torch.linspace(-1e-6, 1e-6, vocab // 4)
    logits = logits.to(torch.bfloat16)
    if temps is None:
        temps = torch.rand(rows, 1, generator=g) * 1.5 + 0.2
    return logits, logits.to(torch.float32) / (temps + 1e-9)


def _boundary_p(probs, seed):
    g = torch.Generator().manual_seed(seed)
    rows = probs.shape[0]
    ranked = probs.sort(dim=-1, descending=True).values
    idx = torch.randint(0, 64, (rows,), generator=g)
    value = ranked[torch.arange(rows), idx]
    mass = torch.where(probs >= value[:, None], probs, torch.zeros_like(probs))
    mass = mass.sum(dim=-1)
    nudge = torch.randint(-1, 2, (rows,), generator=g)
    up = torch.nextafter(mass, torch.full_like(mass, 2.0))
    down = torch.nextafter(mass, torch.zeros_like(mass))
    return torch.where(nudge > 0, up, torch.where(nudge < 0, down, mass))


def _check(order, probs, p, probes):
    def predicate(threshold):
        return _mass_below_p(probs, p, [])(probs >= threshold.unsqueeze(-1))

    want = sampling._float32_bsearch(probs.shape[:-1], predicate, probs.device)
    calls = []
    got = sampling._logit_threshold(
        probs, order, _mass_below_p(probs, p, calls), p, probes
    )
    assert torch.equal(probs >= got[:, None], probs >= want[:, None])
    three = probes == 3 and probs.shape[0] <= sampling._THREE_PROBE_MAX_ROWS
    assert len(calls) == _CALLS[3 if three else 1]


@pytest.mark.parametrize("probes", [1, 3])
@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("p_kind", ["random", "boundary"])
@pytest.mark.parametrize("rows", [8, 9])
def test_same_kept_tokens(probes, seed, p_kind, rows):
    order, scaled = _scaled(seed, rows, 3000)
    probs = torch.softmax(scaled, dim=-1)
    if p_kind == "random":
        g = torch.Generator().manual_seed(seed)
        p = torch.rand(rows, generator=g) * 0.98 + 0.01
    else:
        p = _boundary_p(probs, seed)
    _check(order, probs, p, probes)


@pytest.mark.parametrize("probes", [1, 3])
def test_same_kept_tokens_edge_p(probes):
    order, scaled = _scaled(7, 9, 1024)
    probs = torch.softmax(scaled, dim=-1)
    # p above the total mass, at 1, 0, negative, NaN, tiny, inf.
    p = torch.tensor(
        [1.5, 1.0, 0.0, -0.5, float("nan"), 1e-30, float("inf"), 0.95, 0.5]
    )
    _check(order, probs, p, probes)
    _check(order[1:], probs[1:], p[1:], probes)  # 8 rows: 3 probes apply


@pytest.mark.parametrize("probes", [1, 3])
def test_same_kept_tokens_greedy_and_topk_rows(probes):
    """Temperature 0 (scaled by 1e9) and top-k masked rows keep the order."""
    temps = torch.tensor([0.0, 1.0, 0.7, 1.0]).view(-1, 1)
    order, scaled = _scaled(5, 4, 2048, temps)
    top_k = torch.tensor([0, 50, 7, 0]).view(-1, 1)
    masked = torch.where(
        top_k > 0, sampling.topk_mask(scaled, top_k.clamp(min=1)), scaled
    )
    probs = torch.softmax(masked, dim=-1)
    _check(order, probs, _boundary_p(probs, 5), probes)


@pytest.mark.parametrize("probes", [0, 3])
def test_topp_mask_same_logits(monkeypatch, probes):
    order, scaled = _scaled(11, 8, 4096)
    p = torch.tensor([0.95, 0.9, 1.0, 0.8, 0.5, 0.99, 0.1, 0.6]).view(8, 1)
    monkeypatch.setattr(envs, "TPU_SAMPLER_TOPP_SEARCH_PROBES", probes)
    monkeypatch.setattr(envs, "TPU_SAMPLER_TOPP_LOGIT_SEARCH", False)
    want = sampling.topp_mask(scaled, p, order=order)
    monkeypatch.setattr(envs, "TPU_SAMPLER_TOPP_LOGIT_SEARCH", True)
    got = sampling.topp_mask(scaled, p, order=order)
    assert torch.equal(got.view(torch.int32), want.view(torch.int32))
    monkeypatch.setattr(envs, "TPU_SAMPLER_TOPP_ROW_CHUNK", 4)
    got = sampling.topp_mask(scaled, p, order=order)
    assert torch.equal(got.view(torch.int32), want.view(torch.int32))


def test_row_blocks_keep_the_bisection(monkeypatch):
    calls = []
    real = sampling._logit_threshold

    def spy(*args):
        calls.append(1)
        return real(*args)

    monkeypatch.setattr(sampling, "_logit_threshold", spy)
    order, scaled = _scaled(3, 8, 1024)
    p = torch.full((8, 1), 0.9)
    monkeypatch.setattr(envs, "TPU_SAMPLER_TOPP_LOGIT_SEARCH", True)
    monkeypatch.setattr(envs, "TPU_SAMPLER_TOPP_ROW_CHUNK", 4)
    sampling.topp_mask(scaled, p, order=order)
    assert not calls


def test_flag_routes_the_search(monkeypatch):
    calls = []
    real = sampling._logit_threshold

    def spy(*args):
        calls.append(1)
        return real(*args)

    monkeypatch.setattr(sampling, "_logit_threshold", spy)
    order, scaled = _scaled(2, 4, 1024)
    p = torch.full((4, 1), 0.9)
    monkeypatch.setattr(envs, "TPU_SAMPLER_TOPP_LOGIT_SEARCH", True)
    sampling.topp_mask(scaled, p)  # no order: the bisection
    assert not calls
    sampling.topp_mask(scaled, p, order=order)
    assert calls == [1]


def test_key_values_are_the_bf16_order():
    u = torch.arange(1 << 16, dtype=torch.int32)
    values = sampling._bf16_key_value(u)
    assert not values.isnan().any()
    assert (values[1:] >= values[:-1]).all()
    assert values[0] == float("-inf") and values[-1] == float("inf")
    assert torch.equal(values.to(torch.bfloat16).to(torch.float32), values)
    # Every finite bf16 value is a key.
    finite = torch.arange(1 << 16, dtype=torch.int32).to(torch.int16)
    finite = finite.view(torch.bfloat16).to(torch.float32)
    finite = finite[finite.isfinite()]
    assert torch.isin(finite, values).all()


def test_order_must_be_bf16():
    probs = torch.softmax(torch.randn(2, 128), dim=-1)
    p = torch.full((2,), 0.9)
    with pytest.raises(ValueError):
        sampling._logit_threshold(probs, probs, _mass_below_p(probs, p, []), p, 1)
