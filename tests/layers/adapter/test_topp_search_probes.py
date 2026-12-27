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
"""TPU_SAMPLER_TOPP_SEARCH_PROBES: `_probability_threshold` returns the
32-step `_float32_bsearch` threshold bit for bit, on every row (boundary p,
flat, one-hot, p outside (0, 1], NaN), with the reduction counts it claims."""

import pytest
import torch

import vllm_torchtpu.envs as envs
from vllm_torchtpu.layers.adapter.sample import top_k_top_p as sampling

# Predicate calls (reductions over the vocabulary) per search; 3 probes
# apply on at most `_THREE_PROBE_MAX_ROWS` rows.
_CALLS = {
    (torch.float32, 1): 31,
    (torch.float32, 3): 1 + 15 * 3,
    (torch.bfloat16, 1): 15,
    (torch.bfloat16, 3): 1 + 7 * 3,
}


def _calls(dtype, probes, rows):
    if rows > sampling._THREE_PROBE_MAX_ROWS:
        probes = 1
    return _CALLS[(dtype, probes)]


def _predicate(probs, p, calls):
    """`topp_mask`'s predicate, op for op."""
    zero = torch.zeros_like(probs)

    def predicate(threshold):
        calls.append(1)
        mass = torch.sum(
            torch.where(probs >= threshold.unsqueeze(-1), probs, zero), dim=-1
        )
        return mass < p

    return predicate


def _probs(seed, rows, vocab, dtype):
    g = torch.Generator().manual_seed(seed)
    scale = torch.tensor([0.3, 1.0, 3.0, 8.0, 20.0, 1.0, 2.0, 5.0, 0.0])
    logits = torch.randn(rows, vocab, generator=g) * scale[:rows, None]
    logits[0, : vocab // 8] = logits[0].max()  # ties at the top
    if rows > 5:
        logits[5] = float("-inf")
        logits[5, 7] = 0.0  # one-hot
    return torch.softmax(logits.to(dtype), dim=-1)


def _boundary_p(probs, seed):
    """Per row, the predicate's own mass at one of the row's values (the
    exact boundary) or a float32 neighbour of it."""
    g = torch.Generator().manual_seed(seed)
    rows = probs.shape[0]
    ranked = probs.float().sort(dim=-1, descending=True).values
    idx = torch.randint(0, 64, (rows,), generator=g)
    value = ranked[torch.arange(rows), idx].to(probs.dtype)
    mass = torch.where(probs >= value[:, None], probs, torch.zeros_like(probs))
    mass = mass.sum(dim=-1).float()
    nudge = torch.randint(-1, 2, (rows,), generator=g)
    up = torch.nextafter(mass, torch.full_like(mass, 2.0))
    down = torch.nextafter(mass, torch.zeros_like(mass))
    return torch.where(nudge > 0, up, torch.where(nudge < 0, down, mass))


def _check(probs, p, probes):
    want = sampling._float32_bsearch(
        probs.shape[:-1], _predicate(probs, p, []), probs.device
    )
    calls = []
    got = sampling._probability_threshold(probs, _predicate(probs, p, calls), p, probes)
    assert torch.equal(got.view(torch.int32), want.view(torch.int32))
    assert len(calls) == _calls(probs.dtype, probes, probs.shape[0])


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("probes", [1, 3])
@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("p_kind", ["random", "boundary"])
@pytest.mark.parametrize("rows", [8, 9])
def test_same_threshold_bits(dtype, probes, seed, p_kind, rows):
    vocab = 3000
    probs = _probs(seed, rows, vocab, dtype)
    if p_kind == "random":
        g = torch.Generator().manual_seed(seed)
        p = torch.rand(rows, generator=g) * 0.98 + 0.01
    else:
        p = _boundary_p(probs, seed)
    _check(probs, p, probes)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("probes", [1, 3])
def test_same_threshold_bits_edge_p(dtype, probes):
    probs = _probs(7, 9, 1024, dtype)
    # p above the total mass, at 1, 0, negative, NaN, tiny, inf.
    p = torch.tensor(
        [1.5, 1.0, 0.0, -0.5, float("nan"), 1e-30, float("inf"), 0.95, 0.5]
    )
    _check(probs, p, probes)
    _check(probs[1:].contiguous(), p[1:], probes)  # 8 rows: 3 probes apply


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("probes", [1, 3])
def test_same_threshold_bits_nan_and_zero_rows(dtype, probes):
    probs = _probs(3, 4, 512, dtype)
    probs[1] = float("nan")  # softmax of an all -inf row
    probs[2] = 0.0
    probs[3, 100:] = float("nan")
    _check(probs, torch.tensor([0.9, 0.9, 0.9, 0.3]), probes)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("probes", [1, 3])
def test_topp_mask_same_logits(monkeypatch, dtype, probes):
    g = torch.Generator().manual_seed(11)
    logits = (torch.randn(8, 4096, generator=g) * 4).to(dtype)
    p = torch.tensor([0.95, 0.9, 1.0, 0.8, 0.5, 0.99, 0.1, 0.6]).view(8, 1)
    monkeypatch.setattr(envs, "TPU_SAMPLER_TOPP_SEARCH_PROBES", 0)
    want = sampling.topp_mask(logits, p)
    monkeypatch.setattr(envs, "TPU_SAMPLER_TOPP_SEARCH_PROBES", probes)
    got = sampling.topp_mask(logits, p)
    bits = torch.int16 if dtype == torch.bfloat16 else torch.int32
    assert torch.equal(got.view(bits), want.view(bits))


def test_probes_must_be_one_or_three():
    probs = _probs(0, 2, 128, torch.float32)
    p = torch.full((2,), 0.9)
    with pytest.raises(ValueError):
        sampling._probability_threshold(probs, _predicate(probs, p, []), p, 2)


def _keyed_verify(seed, monkeypatch, probes):
    """The keyed non-greedy verify (bonus sample + rejection) on bf16 logits."""
    from vllm_torchtpu.layers.adapter.sample import rejection_sampler as rs

    g = torch.Generator().manual_seed(seed)
    reqs, k, vocab = 4, 3, 2048
    tl = (torch.randn(reqs * k, vocab, generator=g) * 3).to(torch.bfloat16)
    bl = (torch.randn(reqs, vocab, generator=g) * 3).to(torch.bfloat16)
    draft = torch.randint(0, vocab, (reqs * k,), generator=g)
    nd = torch.full((reqs,), k, dtype=torch.int32)
    seg = torch.arange(reqs).repeat_interleave(k)
    grp = torch.arange(k).repeat(reqs).to(torch.int32)
    temps = torch.tensor([1.0, 0.8, 1.0, 1.2]).view(-1, 1)
    top_k = torch.zeros(reqs, 1, dtype=torch.int32)
    top_p = torch.tensor([0.95, 0.9, 1.0, 0.7]).view(-1, 1)
    monkeypatch.setattr(envs, "TPU_SAMPLER_TOPP_SEARCH_PROBES", probes)
    return rs._random_rejection_sample_keyed_impl(
        draft,
        tl,
        bl,
        nd,
        seg,
        grp,
        k,
        temps,
        top_k,
        top_p,
        torch.tensor(seed + 3, dtype=torch.int32),
        None,
        False,
        0,
        True,
        False,
    )[0]


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("probes", [1, 3])
def test_keyed_verify_same_tokens(monkeypatch, seed, probes):
    want = _keyed_verify(seed, monkeypatch, 0)
    assert torch.equal(_keyed_verify(seed, monkeypatch, probes), want)


def test_search_traces_fullgraph():
    probs = _probs(1, 4, 1024, torch.bfloat16)
    p = torch.full((4,), 0.9)
    torch._dynamo.reset()
    fn = torch.compile(
        lambda pr, pp: sampling._probability_threshold(
            pr, _predicate(pr, pp, []), pp, 3
        ),
        backend="eager",
        fullgraph=True,
        dynamic=False,
    )
    want = sampling._float32_bsearch((4,), _predicate(probs, p, []), probs.device)
    assert torch.equal(fn(probs, p).view(torch.int32), want.view(torch.int32))
    torch._dynamo.reset()


def test_env_takes_only_known_probe_counts(monkeypatch):
    monkeypatch.setenv("TPU_SAMPLER_TOPP_SEARCH_PROBES", "3")
    assert envs.TPU_SAMPLER_TOPP_SEARCH_PROBES == 3
    monkeypatch.setenv("TPU_SAMPLER_TOPP_SEARCH_PROBES", "2")
    with pytest.raises(ValueError):
        _ = envs.TPU_SAMPLER_TOPP_SEARCH_PROBES


@pytest.mark.parametrize("probes", [0, 1])
def test_row_chunks_same_masks(monkeypatch, probes):
    """TPU_SAMPLER_TOPP_ROW_CHUNK: thresholds searched on blocks of rows give
    `topp_mask`'s rows."""
    g = torch.Generator().manual_seed(5)
    logits = torch.randn(8, 4096, generator=g) * 3
    p = torch.tensor([0.95, 0.9, 1.0, 0.8, 0.5, 0.99, 0.1, 0.6]).view(8, 1)
    monkeypatch.setattr(envs, "TPU_SAMPLER_TOPP_SEARCH_PROBES", probes)
    monkeypatch.setattr(envs, "TPU_SAMPLER_TOPP_ROW_CHUNK", 0)
    want = sampling.topp_mask(logits, p)
    for chunk in (2, 4, 8, 16):
        monkeypatch.setattr(envs, "TPU_SAMPLER_TOPP_ROW_CHUNK", chunk)
        got = sampling.topp_mask(logits, p)
        assert torch.equal(got.view(torch.int32), want.view(torch.int32))
    monkeypatch.setattr(envs, "TPU_SAMPLER_TOPP_ROW_CHUNK", 3)  # does not divide 8
    got = sampling.topp_mask(logits, p)
    assert torch.equal(got.view(torch.int32), want.view(torch.int32))


def test_row_chunks_only_on_float32(monkeypatch):
    calls = []
    real = sampling._rows_threshold

    def spy(probs, p, order=None):
        calls.append(probs.shape[0])
        return real(probs, p, order)

    monkeypatch.setattr(sampling, "_rows_threshold", spy)
    monkeypatch.setattr(envs, "TPU_SAMPLER_TOPP_ROW_CHUNK", 4)
    logits = torch.randn(8, 1024, generator=torch.Generator().manual_seed(2))
    p = torch.full((8, 1), 0.9)
    sampling.topp_mask(logits, p)
    sampling.topp_mask(logits.to(torch.bfloat16), p)
    assert calls == [4, 4, 8]


def test_row_chunks_fenced_loop_traces(monkeypatch):
    """The TPU path's fence between blocks (here an identity pair) keeps the
    rows and traces with fullgraph."""
    fenced = []

    def fence(a, b):
        fenced.append(1)
        return a, b

    monkeypatch.setattr(sampling, "_row_chunk_fence", fence)
    monkeypatch.setattr(envs, "TPU_SAMPLER_TOPP_ROW_CHUNK", 0)
    logits = torch.randn(8, 1024, generator=torch.Generator().manual_seed(4)) * 3
    p = torch.full((8, 1), 0.9)
    want = sampling.topp_mask(logits, p)
    monkeypatch.setattr(envs, "TPU_SAMPLER_TOPP_ROW_CHUNK", 2)
    torch._dynamo.reset()
    fn = torch.compile(sampling.topp_mask, backend="eager", fullgraph=True)
    got = fn(logits, p)
    torch._dynamo.reset()
    assert torch.equal(got.view(torch.int32), want.view(torch.int32))
    assert len(fenced) == 3
