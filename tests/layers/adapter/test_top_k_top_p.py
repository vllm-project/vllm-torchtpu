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

import numpy as np
import pytest
import torch

import vllm_torchtpu.envs as envs
from vllm_torchtpu.layers.adapter.sample import top_k_top_p as sampling
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner


@pytest.mark.parametrize(
    "dtype, expected_bits, expected_key_dtype",
    [
        (torch.bfloat16, 16, torch.int16),
        (torch.float32, 32, torch.int32),
        (torch.float16, 32, torch.int32),
    ],
)
def test_monotonic_int_keys_ordering_and_zero_canonicalization(
    dtype, expected_bits, expected_key_dtype
):
    fmax = torch.finfo(dtype).max
    tiny = torch.finfo(dtype).tiny
    vals = torch.tensor([-fmax, -10.5, -tiny, -0.0, 0.0, tiny, 3.25, fmax], dtype=dtype)
    keys, total_bits = sampling.monotonic_int_keys(vals)
    assert keys.dtype == expected_key_dtype
    assert total_bits == expected_bits
    assert int(keys[3]) == int(keys[4])
    strict = torch.cat([keys[:3], keys[4:]])
    assert bool((strict[1:] > strict[:-1]).all())


@pytest.mark.parametrize(
    "key_dtype, total_bits", [(torch.int16, 16), (torch.int32, 32)]
)
def test_4way_count_search_exact_boundaries(key_dtype, total_bits):
    lo = torch.iinfo(key_dtype).min
    hi = torch.iinfo(key_dtype).max
    vals = torch.tensor(
        [lo, lo + 1, -37, -36, -1, 0, 1, 127, 128, 129, hi - 1, hi], dtype=key_dtype
    )
    sorted_desc = vals.sort(descending=True).values
    n = vals.numel()
    # Query every rank k=1..n plus out-of-range k=0 and k=n+1.
    keys_batch = vals.unsqueeze(0).expand(n + 2, n)
    ks = torch.arange(0, n + 2, dtype=torch.int32)
    expected = torch.cat(
        [
            torch.tensor([hi], dtype=key_dtype),
            sorted_desc,
            torch.tensor([lo], dtype=key_dtype),
        ]
    )
    result = sampling._4way_count_search(keys_batch, ks, total_bits)
    assert torch.equal(result, expected)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32, torch.float16])
def test_4way_prob_search_exact_boundaries(dtype):
    one = torch.tensor(1.0, dtype=dtype)
    p_lo = torch.tensor(0.25, dtype=dtype)
    p_mid = torch.nextafter(p_lo, one)  # low bits 0b01 in bf16 and fp32
    p_hi = torch.nextafter(p_mid, one)
    probs = torch.stack(
        [
            torch.stack([p_hi, p_mid, p_lo, torch.tensor(0.0, dtype=dtype)]),
            torch.tensor([0.2, 0.1, 0.05, 0.0], dtype=dtype),
        ]
    )
    p_req = torch.stack([p_hi + p_mid, torch.tensor(0.9, dtype=dtype)])
    result = sampling._4way_prob_search(probs, p_req)
    assert float(result[0].item()) == float(p_mid.item())
    assert float(result[1].item()) == 0.0


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32, torch.float16])
def test_topk_mask_handles_extremes_and_nonfinite(dtype):
    fmax = torch.finfo(dtype).max
    logits = torch.tensor(
        [
            [float("-inf"), -fmax, -0.0, 0.0, fmax],
            [float("nan"), float("inf"), 2.0, -1.0, float("-inf")],
            # Fewer than k valid entries (e.g. grammar masks) -> theta == min_key.
            [float("-inf"), float("nan"), 1.5, float("-inf"), float("nan")],
            [float("-inf"), float("-inf"), float("-inf"), float("-inf"), float("-inf")],
        ],
        dtype=dtype,
    )
    result = sampling.topk_mask(logits, torch.tensor([[2], [2], [3], [2]]), -999.0)
    keep = torch.tensor(
        [
            [False, False, True, True, True],
            [False, True, True, False, False],
            [False, False, True, False, False],
            [False, False, False, False, False],
        ]
    )
    expected = torch.where(keep, logits, torch.tensor(-999.0, dtype=dtype))
    torch.testing.assert_close(result, expected, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32, torch.float16])
def test_topk_and_topp_mask_distinguish_adjacent_ulps_and_short_sum(dtype):
    pos_inf = torch.tensor(float("inf"), dtype=dtype)
    neg_inf = torch.tensor(float("-inf"), dtype=dtype)

    # Top-k with 1-ULP neighbors around cutoffs that have non-zero low bits.
    c_pos = torch.nextafter(torch.tensor(1.25, dtype=dtype), pos_inf)
    c_neg = torch.nextafter(torch.tensor(-1.25, dtype=dtype), pos_inf)
    topk_logits = torch.stack(
        [
            torch.stack(
                [
                    torch.nextafter(c_pos, neg_inf),
                    c_pos,
                    torch.nextafter(c_pos, pos_inf),
                    torch.tensor(-5.0, dtype=dtype),
                ]
            ),
            torch.stack(
                [
                    torch.nextafter(c_neg, neg_inf),
                    c_neg,
                    torch.nextafter(c_neg, pos_inf),
                    torch.tensor(-5.0, dtype=dtype),
                ]
            ),
        ]
    )
    topk_res = sampling.topk_mask(topk_logits, torch.tensor([[2], [2]]), -999.0)
    keep = torch.tensor([[False, True, True, False], [False, True, True, False]])
    torch.testing.assert_close(
        topk_res,
        torch.where(keep, topk_logits, torch.tensor(-999.0, dtype=dtype)),
        rtol=0,
        atol=0,
    )

    # Top-p with nextafter-adjacent logits whose softmax probabilities differ
    # in the lowest 2 bits (so dropping the final 2-bit round falsely keeps p[2]).
    b = torch.tensor(1.0, dtype=dtype)
    topp_logits = torch.stack(
        [
            torch.tensor(1.5, dtype=dtype),
            torch.nextafter(b, pos_inf),
            b,
            torch.nextafter(b, neg_inf),
        ]
    ).unsqueeze(0)
    probs = torch.softmax(topp_logits, dim=-1)
    assert bool(probs[0, 1] > probs[0, 2])
    p_req = (probs[0, 0] + probs[0, 1]).reshape(1, 1)
    topp_res = sampling.topp_mask(topp_logits, p_req, -999.0)
    topp_keep = torch.tensor([[True, True, False, False]])
    torch.testing.assert_close(
        topp_res,
        torch.where(topp_keep, topp_logits, torch.tensor(-999.0, dtype=dtype)),
        rtol=0,
        atol=0,
    )

    # Top-p when sum(probs) < p keeps all logits (threshold falls back to 0.0).
    short_res = sampling.topp_mask(topp_logits, torch.tensor([[1.05]]), -999.0)
    torch.testing.assert_close(short_res, topp_logits, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32, torch.float16])
@pytest.mark.parametrize("shape", [(5,), (2, 5), (2, 3, 5)])
@pytest.mark.parametrize("k", [1, 2, 5])
def test_topk_matches_sorted_cutoff(dtype, shape, k):
    logits = torch.tensor([-4.0, 3.0, 1.0, 3.0, -2.0], dtype=dtype).expand(shape)
    cutoff = logits.sort(dim=-1).values[..., -k, None]
    expected = torch.where(logits >= cutoff, logits, torch.tensor(-999.0, dtype=dtype))
    result = sampling.topk_mask(logits, torch.full((*shape[:-1], 1), k), -999.0)
    torch.testing.assert_close(result, expected, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32, torch.float16])
@pytest.mark.parametrize(
    "p, keep",
    [
        (0.1, [True, False, False, False, False]),
        (0.65, [True, True, True, False, False]),
        (1.0, [True, True, True, True, True]),
    ],
)
def test_topp_includes_cutoff_ties(dtype, p, keep):
    logits = torch.log(torch.tensor([0.5, 0.2, 0.2, 0.08, 0.02])).to(dtype)
    expected = torch.where(
        torch.tensor(keep), logits, torch.tensor(-999.0, dtype=dtype)
    )
    result = sampling.topp_mask(logits, torch.tensor([p]), -999.0)
    torch.testing.assert_close(result, expected, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_topp_peaked_one_hot_keeps_only_argmax(dtype):
    logits = torch.tensor([[100.0, -100.0, -100.0, -100.0]], dtype=dtype)
    result = sampling.topp_mask(logits, torch.tensor([[0.95]]), -999.0)
    expected = torch.tensor([[100.0, -999.0, -999.0, -999.0]], dtype=dtype)
    torch.testing.assert_close(result, expected, rtol=0, atol=0)


def test_apply_top_k_top_p_per_request():
    probabilities = np.array(
        [
            [0.40, 0.30, 0.20, 0.10],
            [0.40, 0.30, 0.20, 0.10],
            [0.40, 0.30, 0.20, 0.10],
            [0.40, 0.30, 0.20, 0.10],
        ],
        dtype=np.float32,
    )
    logits = torch.from_numpy(np.log(probabilities))
    top_k = torch.tensor([[0], [2], [-1], [3]])
    top_p = torch.tensor([[1.0], [1.0], [0.65], [0.5]])
    # In row 3, top-k renormalizes .4/.3/.2; top-p needs two tokens to reach .5.
    keep = torch.tensor(
        [
            [True, True, True, True],
            [True, True, False, False],
            [True, True, False, False],
            [True, True, False, False],
        ]
    )
    expected = torch.where(keep, logits, sampling.MASKED_LOGIT_VALUE)
    original = logits.clone()
    result = sampling.apply_top_k_top_p(logits, top_k, top_p)
    torch.testing.assert_close(result, expected)
    torch.testing.assert_close(logits, original)


def test_candidate_blocks_match_full_vocab_for_top_k_sampling():
    gen = torch.Generator().manual_seed(0)
    logits = (torch.randn(6, 128 * 400, generator=gen) * 3).bfloat16().float() / 0.6
    top_k = torch.full((6, 1), 20, dtype=torch.int32)
    top_p = torch.full((6, 1), 0.95)
    expected = sampling.apply_top_k_top_p(logits, top_k, top_p)
    result = sampling.apply_top_k_top_p_candidates(logits, top_k, top_p, 64)
    torch.testing.assert_close(result, expected, rtol=0, atol=0)


def test_candidate_blocks_keep_ties_within_the_documented_bound():
    # 19 distinct large logits plus 13 ties at the 20th value, one per block:
    # 32 logits >= the 20th largest, exactly num_blocks.
    num_blocks, k = 32, 20
    logits = torch.full((1, 128 * 100), -5.0)
    for i in range(k - 1):
        logits[0, 128 * i] = 10.0 + i
    for j in range(num_blocks - k + 1):
        logits[0, 128 * (k - 1 + j) + 7] = 9.0
    top_k = torch.tensor([[k]], dtype=torch.int32)
    for p in (1.0, 0.9):
        top_p = torch.tensor([[p]])
        expected = sampling.apply_top_k_top_p(logits, top_k, top_p)
        result = sampling.apply_top_k_top_p_candidates(logits, top_k, top_p, num_blocks)
        torch.testing.assert_close(result, expected, rtol=0, atol=0)


def test_candidate_blocks_leave_rows_without_top_k_unmasked():
    gen = torch.Generator().manual_seed(1)
    logits = torch.randn(3, 128 * 50, generator=gen)
    top_k = torch.tensor([[0], [-1], [5]], dtype=torch.int32)
    top_p = torch.tensor([[1.0], [1.0], [0.9]])
    expected = sampling.apply_top_k_top_p(logits, top_k, top_p)
    result = sampling.apply_top_k_top_p_candidates(logits, top_k, top_p, 16)
    torch.testing.assert_close(result[:2], logits[:2], rtol=0, atol=0)
    torch.testing.assert_close(result, expected, rtol=0, atol=0)


def test_topk_candidate_blocks_gating(monkeypatch):
    runner = TPUModelRunner.__new__(TPUModelRunner)
    runner.vocab_size = 248320

    monkeypatch.setattr(envs, "TPU_SAMPLER_TOPK_CANDIDATES", 0)
    assert runner._topk_candidate_blocks() == 0

    monkeypatch.setattr(envs, "TPU_SAMPLER_TOPK_CANDIDATES", 64)
    runner.vocab_size = 248321
    assert runner._topk_candidate_blocks() == 0
    runner.vocab_size = 248320
    assert runner._topk_candidate_blocks() == 64


def test_sampler_topk_candidates_gating(monkeypatch):
    runner = TPUModelRunner.__new__(TPUModelRunner)
    runner.vocab_size = 248320
    monkeypatch.setattr(envs, "TPU_SAMPLER_TOPK_CANDIDATES", 64)

    input_batch = SimpleNamespace(
        top_k_cpu_tensor=torch.tensor([20, 20, 20, 20], dtype=torch.int64)
    )
    runner.input_batch = input_batch

    assert runner._sampler_topk_candidates(0, 4, None) == 64
    assert runner._sampler_topk_candidates(0, 4, object()) == 0

    input_batch.top_k_cpu_tensor = torch.tensor([40, 20, 20, 20], dtype=torch.int64)
    assert runner._sampler_topk_candidates(0, 4, None) == 0

    input_batch.top_k_cpu_tensor = torch.tensor([0, 20, 20, 20], dtype=torch.int64)
    assert runner._sampler_topk_candidates(0, 4, None) == 0


def test_rejection_sampler_topk_candidates_cpu_parity():
    gen = torch.Generator().manual_seed(42)
    vocab_size = 128 * 400
    rows = 4
    logits = (torch.randn(rows, vocab_size, generator=gen) * 3).float() / 0.6
    top_k = torch.full((rows, 1), 20, dtype=torch.int32)
    top_p = torch.full((rows, 1), 0.95)

    expected = sampling.apply_top_k_top_p(logits, top_k, top_p, topk_candidates=0)
    result = sampling.apply_top_k_top_p(logits, top_k, top_p, topk_candidates=64)
    torch.testing.assert_close(result, expected, rtol=0, atol=0)


def test_gumbel_noise_from_uniform_stays_finite_at_endpoints():
    u = torch.tensor([0.0, 0.5, 1.0], dtype=torch.float32)
    g = sampling.gumbel_noise_from_uniform(u)
    assert torch.isfinite(g).all()
    assert float(g[0]) < float(g[1]) < float(g[2])
