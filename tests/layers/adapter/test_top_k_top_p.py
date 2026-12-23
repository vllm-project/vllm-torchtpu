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
from model_features_test_utils import turn_on

import vllm_torchtpu.envs as envs
from vllm_torchtpu import model_features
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


def test_topp_row_chunk_matches_unchunked_masks(monkeypatch):
    """Chunked ``topp_mask`` runs per-block and matches unchunked bit for bit."""
    gen = torch.Generator().manual_seed(5)
    logits = torch.randn(8, 4096, generator=gen) * 3
    # Include peaked top-1 boundary rows (p <= max_prob) where a threshold/mask
    # softmax mismatch would mask the entire row.
    logits[6] = -10.0
    logits[6, 17] = 12.0
    logits[7] = -10.0
    logits[7, 42] = 12.0
    probs = torch.softmax(logits, dim=-1)
    top2 = probs.topk(2, dim=-1).values
    p = torch.tensor(
        [
            float(top2[0, 0] + top2[0, 1]),  # exact two-token boundary
            0.9,
            1.0,
            0.8,
            0.5,
            0.99,
            0.5,  # peaked row with p < max_prob
            float(top2[7, 0]),  # peaked row at exact top-1 boundary
        ],
        dtype=torch.float32,
    ).view(8, 1)
    want = sampling.topp_mask(logits, p)
    assert not torch.equal(want, logits)

    chunked_calls: list[int] = []
    real_chunked = sampling._topp_mask_chunked

    def spy_chunked(logits_in, p_1d, replace_tensor, chunk):
        chunked_calls.append(chunk)
        return real_chunked(logits_in, p_1d, replace_tensor, chunk)

    monkeypatch.setattr(sampling, "_topp_mask_chunked", spy_chunked)

    for chunk in (2, 4):
        turn_on(monkeypatch, sampler_top_p_row_chunk=chunk)
        got = sampling.topp_mask(logits, p)
        assert torch.equal(got.view(torch.int32), want.view(torch.int32))
        assert bool((got > sampling.MASKED_LOGIT_VALUE).any(dim=-1).all())
    assert chunked_calls == [2, 4]


def test_topp_row_chunk_gating(monkeypatch):
    """Only 2D float32 inputs with divisible rows > chunk and per-row p chunk."""
    calls: list[int] = []
    real = sampling._nucleus_threshold

    def spy(probs, p_1d):
        calls.append(probs.shape[0])
        return real(probs, p_1d)

    monkeypatch.setattr(sampling, "_nucleus_threshold", spy)
    turn_on(monkeypatch, sampler_top_p_row_chunk=4)

    gen = torch.Generator().manual_seed(2)
    logits = torch.randn(8, 1024, generator=gen)
    p = torch.full((8, 1), 0.9)

    sampling.topp_mask(logits, p)  # 2D f32 divisible -> two 4-row chunks
    sampling.topp_mask(logits.to(torch.bfloat16), p)  # bf16 -> unchunked
    sampling.topp_mask(logits[:6], p[:6])  # non-divisible -> unchunked
    sampling.topp_mask(logits[:4], p[:4])  # rows == chunk -> unchunked
    sampling.topp_mask(logits[:2], p[:2])  # rows < chunk -> unchunked
    sampling.topp_mask(logits.view(2, 4, 1024), p.view(2, 4, 1))  # 3D -> unchunked
    sampling.topp_mask(logits, torch.tensor([[0.9]]))  # broadcast p -> unchunked
    assert calls == [4, 4, 8, 6, 4, 2, 2, 8]


def test_topp_row_chunk_fenced_loop_traces(monkeypatch):
    """The pair barrier runs between blocks and traces with fullgraph."""
    fenced: list[tuple[tuple[int, ...], tuple[int, ...]]] = []

    def fence(prev, src):
        fenced.append((tuple(prev.shape), tuple(src.shape)))
        return prev, src

    monkeypatch.setattr(sampling, "_chunk_fence", fence)
    logits = torch.randn(8, 1024, generator=torch.Generator().manual_seed(4)) * 3
    p = torch.full((8, 1), 0.9)
    want = sampling.topp_mask(logits, p)

    turn_on(monkeypatch, sampler_top_p_row_chunk=2)
    torch._dynamo.reset()
    fn = torch.compile(sampling.topp_mask, backend="eager", fullgraph=True)
    got = fn(logits, p)
    torch._dynamo.reset()
    assert torch.equal(got.view(torch.int32), want.view(torch.int32))
    assert fenced == [((2, 1024), (8, 1024))] * 3


def test_chunk_fence_dispatches_on_tpu_only(monkeypatch):
    """`_chunk_fence` calls `optimization_barrier_pair` only on TPU tensors."""
    dispatched: list[tuple[object, object]] = []

    def fake_pair(prev, src):
        dispatched.append((prev, src))
        return prev, src

    monkeypatch.setattr(sampling, "optimization_barrier_pair", fake_pair)

    cpu_prev = torch.zeros(2, 4)
    cpu_src = torch.ones(4, 4)
    out_prev, out_src = sampling._chunk_fence(cpu_prev, cpu_src)
    assert out_prev is cpu_prev and out_src is cpu_src
    assert dispatched == []

    tpu_prev = SimpleNamespace(device=SimpleNamespace(type="tpu"))
    tpu_src = SimpleNamespace(device=SimpleNamespace(type="tpu"))
    out_prev, out_src = sampling._chunk_fence(
        tpu_prev,  # type: ignore[arg-type]
        tpu_src,  # type: ignore[arg-type]
    )
    assert out_prev is tpu_prev and out_src is tpu_src
    assert dispatched == [(tpu_prev, tpu_src)]


def test_topp_row_chunk_negative_value_and_cache_key(monkeypatch):
    """Negative chunk sizes fail fast; positive values enter the compile key."""
    assert model_features.compile_key_features() == {}
    with pytest.raises(ValueError, match="sampler_top_p_row_chunk"):
        turn_on(monkeypatch, sampler_top_p_row_chunk=-1)

    turn_on(monkeypatch, sampler_top_p_row_chunk=32)
    assert model_features.compile_key_features() == {"sampler_top_p_row_chunk": 32}


@pytest.mark.tpu_test
@torch.inference_mode()
def test_topp_row_chunk_compiled_tpu_parity(monkeypatch):
    """Compiled TPU chunked ``topp_mask`` matches compiled unchunked on TPU."""
    gen = torch.Generator().manual_seed(7)
    vocab_size = 200064
    rows = 64
    logits = torch.randn(rows, vocab_size, generator=gen) * 3
    # Peaked rows where nucleus is the top-1 token (p <= max_prob).
    logits[0] = -12.0
    logits[0, 1234] = 15.0
    logits[32] = -12.0
    logits[32, 98765] = 15.0
    p = torch.full((rows, 1), 0.95, dtype=torch.float32)
    p[0, 0] = 0.5
    p[32, 0] = 0.99

    logits_tpu = logits.to("tpu")
    p_tpu = p.to("tpu")

    compiled_unchunked = torch.compile(
        sampling.topp_mask,
        backend="tpu",
        fullgraph=True,
        dynamic=False,
    )
    expected = compiled_unchunked(logits_tpu, p_tpu).cpu()

    turn_on(monkeypatch, sampler_top_p_row_chunk=32)
    barrier_calls: list[int] = []
    real_barrier = sampling.optimization_barrier_pair

    def counting_barrier(prev, src):
        barrier_calls.append(1)
        return real_barrier(prev, src)

    monkeypatch.setattr(sampling, "optimization_barrier_pair", counting_barrier)
    torch._dynamo.reset()
    compiled_chunked = torch.compile(
        sampling.topp_mask,
        backend="tpu",
        fullgraph=True,
        dynamic=False,
    )
    result = compiled_chunked(logits_tpu, p_tpu).cpu()
    torch._dynamo.reset()

    assert len(barrier_calls) == rows // 32 - 1
    assert bool((result > sampling.MASKED_LOGIT_VALUE).any(dim=-1).all())
    torch.testing.assert_close(result, expected, rtol=0, atol=0)
