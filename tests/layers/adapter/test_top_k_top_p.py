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
    "dtype, expected_key_dtype",
    [
        (torch.bfloat16, torch.int16),
        (torch.float32, torch.int32),
        (torch.float16, torch.int32),
    ],
)
def test_monotonic_int_keys_ordering_and_zero_canonicalization(
    dtype, expected_key_dtype
):
    fmax = torch.finfo(dtype).max
    tiny = torch.finfo(dtype).tiny
    vals = torch.tensor([-fmax, -10.5, -tiny, -0.0, 0.0, tiny, 3.25, fmax], dtype=dtype)
    keys = sampling.monotonic_int_keys(vals)
    assert keys.dtype == expected_key_dtype
    assert int(keys[3]) == int(keys[4])
    strict = torch.cat([keys[:3], keys[4:]])
    assert bool((strict[1:] > strict[:-1]).all())


@pytest.mark.parametrize("key_dtype", [torch.int16, torch.int32])
def test_kth_largest_key_exact_boundaries(key_dtype):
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
    result = sampling._kth_largest_key(keys_batch, ks)
    assert torch.equal(result, expected)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32, torch.float16])
def test_nucleus_threshold_exact_boundaries(dtype):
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
    result = sampling._nucleus_threshold(probs, p_req)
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


def _masked(logits: torch.Tensor, keep: list[list[bool]]) -> torch.Tensor:
    return torch.where(
        torch.tensor(keep), logits, torch.tensor(-999.0, dtype=logits.dtype)
    )


def _ulp_neighbors(center: float, dtype: torch.dtype) -> list[torch.Tensor]:
    """``[below, value, above]`` around a value with non-zero low mantissa bits."""
    inf = torch.tensor(float("inf"), dtype=dtype)
    value = torch.nextafter(torch.tensor(center, dtype=dtype), inf)
    return [torch.nextafter(value, -inf), value, torch.nextafter(value, inf)]


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32, torch.float16])
@pytest.mark.parametrize("center", [1.25, -1.25])
def test_topk_mask_separates_adjacent_ulps(dtype, center):
    logits = torch.stack(
        [*_ulp_neighbors(center, dtype), torch.tensor(-5.0, dtype=dtype)]
    ).unsqueeze(0)
    result = sampling.topk_mask(logits, torch.tensor([[2]]), -999.0)
    expected = _masked(logits, [[False, True, True, False]])
    torch.testing.assert_close(result, expected, rtol=0, atol=0)


def _adjacent_prob_logits(dtype: torch.dtype) -> torch.Tensor:
    below, value, above = _ulp_neighbors(1.0, dtype)
    return torch.stack([torch.tensor(1.5, dtype=dtype), above, value, below]).unsqueeze(
        0
    )


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32, torch.float16])
def test_topp_mask_separates_adjacent_ulps(dtype):
    # probs[1] and probs[2] differ only in their lowest bits, so a search that
    # stops one round early keeps probs[2] as well.
    logits = _adjacent_prob_logits(dtype)
    probs = torch.softmax(logits, dim=-1)
    assert bool(probs[0, 1] > probs[0, 2])
    p = (probs[0, 0] + probs[0, 1]).reshape(1, 1)
    result = sampling.topp_mask(logits, p, -999.0)
    expected = _masked(logits, [[True, True, False, False]])
    torch.testing.assert_close(result, expected, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32, torch.float16])
def test_topp_mask_keeps_all_when_mass_below_p(dtype):
    logits = _adjacent_prob_logits(dtype)
    result = sampling.topp_mask(logits, torch.tensor([[1.05]]), -999.0)
    torch.testing.assert_close(result, logits, rtol=0, atol=0)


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


@pytest.mark.parametrize("key_dtype", [torch.int16, torch.int32])
def test_kth_largest_key_sorted_matches_quaternary_search(key_dtype):
    lo = torch.iinfo(key_dtype).min
    hi = torch.iinfo(key_dtype).max
    vals = torch.tensor(
        [lo, lo + 1, -37, -36, -1, 0, 1, 127, 128, 129, hi - 1, hi], dtype=key_dtype
    )
    n = vals.numel()
    keys_batch = vals.unsqueeze(0).expand(n + 3, n)
    ks = torch.cat(
        [
            torch.tensor([-2], dtype=torch.int32),
            torch.arange(0, n + 2, dtype=torch.int32),
        ]
    )
    ref = sampling._kth_largest_key(keys_batch, ks)
    got = sampling._kth_largest_key_sorted(keys_batch, ks)
    assert got.dtype == key_dtype
    assert torch.equal(got, ref)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_topk_mask_sorted_cutoff_bitwise_matches_default(dtype):
    torch.manual_seed(2)
    logits = torch.randn((11, 16), dtype=dtype)
    logits[1, [2, 5, 9]] = logits[1, 2].item()
    logits[2, :] = float("-inf")
    logits[3, 0] = float("inf")
    logits[4, 3] = float("nan")
    logits[8, 0] = float("inf")
    logits[9, 0] = float("inf")
    logits[10, :] = torch.tensor(-0.0, dtype=dtype)
    logits[10, 4] = torch.tensor(0.0, dtype=dtype)
    k = torch.tensor(
        [[1], [3], [2], [1], [4], [0], [20], [-2], [0], [-1], [2]], dtype=torch.int32
    )
    ref = sampling.topk_mask(logits, k)
    got = sampling.topk_mask(logits, k, sorted_cutoff=True)
    assert torch.equal(got.isnan(), ref.isnan())
    mask = ~ref.isnan()
    assert torch.equal(got[mask], ref[mask])


def test_apply_top_k_top_p_sorted_cutoff_matches_default():
    torch.manual_seed(3)
    logits = torch.randn((6, 16), dtype=torch.float32)
    top_k = torch.tensor([[0], [4], [8], [1], [16], [5]], dtype=torch.int32)
    top_p = torch.tensor(
        [[1.0], [0.9], [0.5], [0.8], [1.0], [0.95]], dtype=torch.float32
    )
    ref = sampling.apply_top_k_top_p(logits, top_k, top_p)
    got = sampling.apply_top_k_top_p(logits, top_k, top_p, sorted_cutoff=True)
    assert torch.equal(got, ref)


@pytest.mark.tpu_test
def test_tpu_compiled_monotonic_keys_and_sorted_cutoff_match_cpu():
    import torch_tpu  # noqa: F401

    from vllm_torchtpu.utils import synchronize_tensors

    tpu = torch.device("tpu")
    # Verify integer-space -0.0 canonicalization survives OpenXLA compilation
    # for both the bfloat16 (int16) and float32 (int32) branches.
    compiled_keys = torch.compile(
        sampling.monotonic_int_keys, backend="tpu", fullgraph=True, dynamic=False
    )
    for dtype in (torch.bfloat16, torch.float32):
        zeros = torch.tensor([-0.0, 0.0, -1.0, 1.0], dtype=dtype)
        with torch.compiler.set_stance("force_eager"):
            cpu_keys = sampling.monotonic_int_keys(zeros)
        tpu_keys = compiled_keys(zeros.to(tpu))
        synchronize_tensors([tpu_keys])
        assert torch.equal(tpu_keys.cpu(), cpu_keys)
        assert int(tpu_keys.cpu()[0]) == int(tpu_keys.cpu()[1])

    torch.manual_seed(11)
    cand_logits = torch.randn((5, 16), dtype=torch.float32)
    cand_logits[4, :] = float("-inf")
    cand_logits[4, 3] = 2.0
    top_k = torch.tensor([[0], [4], [1], [8], [4]], dtype=torch.int32)
    top_p = torch.tensor([[0.9], [0.85], [1.0], [0.5], [1.0]], dtype=torch.float32)

    def run_cutoff(x, k, p):
        return sampling.apply_top_k_top_p(x, k, p, sorted_cutoff=True)

    with torch.compiler.set_stance("force_eager"):
        cpu_masked = run_cutoff(cand_logits, top_k, top_p)
    compiled_cutoff = torch.compile(
        run_cutoff, backend="tpu", fullgraph=True, dynamic=False
    )
    tpu_masked = compiled_cutoff(cand_logits.to(tpu), top_k.to(tpu), top_p.to(tpu))
    synchronize_tensors([tpu_masked])
    assert torch.equal(tpu_masked.cpu(), cpu_masked)


def test_apply_temperature_fp32_preserves_fp32_precision():
    logits = torch.tensor([[1.0, 2.0, 3.0], [-1.5, 0.25, 4.0]], dtype=torch.bfloat16)
    temps = torch.tensor([[0.6], [0.7]], dtype=torch.bfloat16)

    out = sampling.apply_temperature_fp32(logits, temps)
    expected = logits.to(torch.float32) / temps.to(torch.float32)

    assert out.dtype == torch.float32
    torch.testing.assert_close(out, expected, rtol=0, atol=0)
    assert not torch.equal(out, (logits / temps).to(torch.float32))


def test_apply_temperature_fp32_clamps_greedy_threshold_to_scale_one():
    logits = torch.tensor([[1.0, -2.0, 3.0]] * 4, dtype=torch.bfloat16)
    temps = torch.tensor(
        [
            [0.0],
            [0.5 * sampling.SAMPLING_EPS],
            [sampling.SAMPLING_EPS],
            [0.5],
        ],
        dtype=torch.float32,
    )

    out = sampling.apply_temperature_fp32(logits, temps)

    assert out.dtype == torch.float32
    torch.testing.assert_close(out[:3], logits[:3].to(torch.float32), rtol=0, atol=0)
    torch.testing.assert_close(
        out[3], logits[3].to(torch.float32) / 0.5, rtol=0, atol=0
    )


@pytest.mark.parametrize("apply_topk_topp", [True, False])
def test_sample_masked_bf16_logits_mixed_greedy_and_random(apply_topk_topp):
    logits = torch.tensor(
        [
            [1.0, 3.0, 2.0, -1.0],
            [1.0, 2.0, 1.5, -1.0],
        ],
        dtype=torch.bfloat16,
    )
    temps = torch.tensor([[0.5 * sampling.SAMPLING_EPS], [0.6]], dtype=torch.float32)
    scaled_logits = sampling.apply_temperature_fp32(logits, temps)
    u = torch.tensor(
        [
            [0.999999, 0.000001, 0.000001, 0.000001],
            [0.999999, 0.000001, 0.000001, 0.000001],
        ],
        dtype=torch.float32,
    )
    top_k = torch.tensor([[0], [3]], dtype=torch.int32)
    top_p = torch.tensor([[1.0], [0.95]], dtype=torch.float32)

    tokens, masked_logits = sampling.sample_masked(
        logits,
        scaled_logits,
        temps,
        u,
        top_k,
        top_p,
        topk_candidates=0,
        apply_topk_topp=apply_topk_topp,
    )

    assert masked_logits.dtype == torch.float32
    assert int(tokens[0, 0].item()) == int(logits[0].argmax().item())
    assert int(tokens[1, 0].item()) == 0
    expected_row1_tok3 = (
        sampling.MASKED_LOGIT_VALUE
        if apply_topk_topp
        else float(scaled_logits[1, 3].item())
    )
    assert float(masked_logits[1, 3].item()) == pytest.approx(expected_row1_tok3)


@pytest.mark.tpu_test
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@torch.inference_mode()
def test_candidate_blocks_with_masked_logits_compiled(dtype):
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

    expected = sampling.apply_top_k_top_p(logits.float(), top_k, top_p).to(dtype)
    compiled = torch.compile(
        lambda x, k, p: sampling.apply_top_k_top_p_candidates(x, k, p, 64),
        backend="tpu",
        fullgraph=True,
        dynamic=False,
    )
    result = compiled(logits.to("tpu"), top_k.to("tpu"), top_p.to("tpu")).cpu()
    torch.testing.assert_close(result, expected, rtol=0, atol=0)
