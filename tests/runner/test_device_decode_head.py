# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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
"""device_decode.head: given the same uniforms, the head samples the stock TPU
sampler's tokens and logprobs, advances only the batch's slots, and packs one
int32 buffer that unpacks to the stock dtypes."""

import contextlib
import functools
import itertools
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from vllm.v1.outputs import LogprobsTensors

from tests.runner.precompile_sweep_checks import ops_outside_aten
from vllm_torchtpu.layers.adapter.sample.top_k_top_p import (
    CANDIDATE_BLOCK,
    SAMPLING_EPS,
    topk_candidate_blocks,
)
from vllm_torchtpu.runner.device_decode import head
from vllm_torchtpu.runner.device_decode.head import (
    LOGPROB_KINDS,
    NO_LOGPROBS,
    SAMPLER_KINDS,
    PackedLayout,
    SamplerVariant,
    decode_head,
    decode_head_impl,
    head_key,
    precompile_head,
)
from vllm_torchtpu.runner.device_decode.rng import counter_uniform_impl
from vllm_torchtpu.runner.device_decode.slots import stock_temperature
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

MAX_NUM_REQS = 16
NULL_SLOT = MAX_NUM_REQS
VOCAB = 8 * CANDIDATE_BLOCK
# Rows that all set 1 <= top_k <= 2 sample from 4 candidate blocks.
CANDIDATE_BLOCKS = 4
MAX_LOGPROBS = 5
SLOT_FIELDS = (
    "num_computed",
    "last_token",
    "temperature",
    "top_k",
    "top_p",
    "seed_lo",
    "seed_hi",
)
UNSET = VOCAB  # vLLM's InputBatch stores vocab_size as an unset top_k.
CPU = torch.device("cpu")

# Per-row (temperature, top_k, top_p) of InputBatch, tiled over the batch
# (temperature 0.0 is a greedy request), and the (all_greedy,
# topk_candidates, apply_topk_topp) the stock sampler picks for it.
SCENARIOS = {
    "greedy": ([(0.0, UNSET, 1.0)], (True, 0, True)),
    "random": (
        [(0.7, UNSET, 1.0), (0.0, UNSET, 1.0), (1.0, UNSET, 1.0), (1.3, UNSET, 1.0)],
        (False, 0, False),
    ),
    "top_k_top_p": (
        [(0.7, 5, 1.0), (0.0, UNSET, 0.9), (1.0, 3, 0.8), (1.3, UNSET, 1.0)],
        (False, 0, True),
    ),
    "candidates": (
        [(0.7, 1, 1.0), (1.0, 2, 0.9), (0.0, 2, 1.0), (1.3, 1, 0.7)],
        (False, CANDIDATE_BLOCKS, True),
    ),
}
# InputBatch.max_num_logprobs -> SamplerVariant.num_logprobs
LOGPROBS = {None: NO_LOGPROBS, 0: 0, 3: MAX_LOGPROBS}


def _runner(
    scenario: str,
    num_reqs: int,
    max_num_logprobs: int | None,
    *,
    max_num_reqs: int = MAX_NUM_REQS,
    device: torch.device = CPU,
):
    """A runner stand-in whose stock sampling helpers are the real ones; on
    TPU they run the stock compiled sampler and logprobs programs."""
    rows, _ = SCENARIOS[scenario]
    temperature, top_k, top_p = zip(*(rows[i % len(rows)] for i in range(num_reqs)))
    runner = SimpleNamespace(
        vocab_size=VOCAB,
        max_num_reqs=max_num_reqs,
        device=device,
        model_config=SimpleNamespace(max_logprobs=MAX_LOGPROBS),
        # The state `stage_h2d_upload` uses for the padded sampling params.
        _unfenced_h2d_sources=[],
        _registered_h2d_sources=set(),
        input_batch=SimpleNamespace(
            temperature_cpu_tensor=torch.tensor(temperature, dtype=torch.float32),
            top_k_cpu_tensor=torch.tensor(top_k, dtype=torch.int32),
            top_p_cpu_tensor=torch.tensor(top_p, dtype=torch.float32),
            all_greedy=all(t == 0.0 for t in temperature),
            no_top_k=all(not 0 < k < VOCAB for k in top_k),
            no_top_p=all(p >= 1.0 for p in top_p),
            max_num_logprobs=max_num_logprobs,
        ),
        _topk_candidate_blocks=lambda: topk_candidate_blocks(CANDIDATE_BLOCKS, VOCAB),
    )
    for fn in (
        TPUModelRunner._build_padded_sampling_params,
        TPUModelRunner._sampler_topk_candidates,
        TPUModelRunner._sampler_applies_topk_topp,
        TPUModelRunner._sample_chunk_logits,
        TPUModelRunner._greedy_sample,
    ):
        setattr(runner, fn.__name__, fn.__get__(runner))
    if device.type == "tpu":
        runner.sample_from_logits_func = TPUModelRunner.sample_from_logits.__get__(
            runner
        )
        runner.gather_logprobs = TPUModelRunner.gather_logprobs.__get__(runner)
    else:
        runner.sample_from_logits_func = functools.partial(
            TPUModelRunner.sample_from_logits.__wrapped__, runner
        )
        runner.gather_logprobs = functools.partial(
            TPUModelRunner.gather_logprobs.__wrapped__, runner
        )
    return runner


def _slots(
    runner,
    num_reqs: int,
    gen: torch.Generator,
    logits_dtype: torch.dtype = torch.bfloat16,
):
    """CPU slot tensors, every slot filled; batch row i sits at a scattered
    slot holding the row's sampling params as DecodeSlots writes them (the
    temperature rounded to the logits dtype), and the null slot
    (runner.max_num_reqs) holds its neutral values. Returns (slots,
    idx_mapping)."""
    null_slot = runner.max_num_reqs
    num_slots = null_slot + 1

    def words():
        return torch.randint(-(2**31), 2**31, (num_slots,), generator=gen).int()

    slots = {
        "num_computed": torch.randint(0, 2**20, (num_slots,), generator=gen).int(),
        "last_token": torch.randint(0, VOCAB, (num_slots,), generator=gen).int(),
        "temperature": torch.rand(num_slots, generator=gen) + 0.5,
        "top_k": torch.randint(1, 3, (num_slots,), generator=gen).int(),
        "top_p": torch.full((num_slots,), 0.5),
        "seed_lo": words(),
        "seed_hi": words(),
    }
    for field, null in zip(SLOT_FIELDS, (0, 0, 1.0, 0, 1.0, 0, 0)):
        slots[field][null_slot] = null
    order = torch.randperm(null_slot, generator=gen)[:num_reqs]
    idx_mapping = torch.full((null_slot,), null_slot, dtype=torch.int32)
    idx_mapping[:num_reqs] = order.int()
    batch = runner.input_batch
    top_k = batch.top_k_cpu_tensor[:num_reqs]
    slots["temperature"][order] = torch.tensor(
        [
            stock_temperature(t, logits_dtype)
            for t in batch.temperature_cpu_tensor[:num_reqs].tolist()
        ]
    )
    slots["top_k"][order] = torch.where(top_k >= VOCAB, 0, top_k)
    slots["top_p"][order] = batch.top_p_cpu_tensor[:num_reqs]
    return slots, idx_mapping


def _stock_tokens(runner, logits, u, num_reqs, monkeypatch):
    """The stock chunk sampler's tokens, with `u` as its uniforms."""

    def rand_like(like, *, dtype, generator):
        assert like is logits and dtype == torch.float32
        return u

    with monkeypatch.context() as patch:
        patch.setattr(torch, "rand_like", rand_like)
        tokens, _ = runner._sample_chunk_logits(
            logits,
            cur_start_idx=0,
            cur_end_idx=num_reqs,
            all_greedy=runner.input_batch.all_greedy,
            grammar_output=None,
            sampling_generator=None,
        )
    return tokens


def _bits(array: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(array).view(np.int32)


def _assert_same_floats(got: np.ndarray, want: np.ndarray) -> None:
    ulps = np.abs(_bits(got).astype(np.int64) - _bits(want).astype(np.int64))
    np.testing.assert_array_equal(
        _bits(got), _bits(want), err_msg=f"max {ulps.max()} ulp"
    )


def _untied_token_rows(runner, logits, num_reqs, got, want) -> list[int]:
    """Batch rows whose head token `got` differs from the stock token `want`
    other than at a greedy tie: a greedy row may differ only where both
    tokens' logits equal the row max. A sampled row must match. Both samplers
    keep every logit at the top-k and top-p cuts and add the same noise, so
    equal tempered logits give the same token, and a sampled row that differs
    had other tempered logits or other noise. `logits` are on CPU."""
    temperatures, _, _ = runner._build_padded_sampling_params(0, num_reqs, logits)
    untied = []
    for row in torch.nonzero(got.view(-1) != want.view(-1)).view(-1).tolist():
        values = logits[row]
        row_max = values.max()
        greedy = bool(temperatures[row, 0] <= SAMPLING_EPS)
        tied = values[int(got[row])] == row_max and values[int(want[row])] == row_max
        if not (greedy and tied):
            untied.append(row)
    return untied


def _untied_logprob_rows(got_ids, want_ids, logits, got, want) -> list[int]:
    """Rows whose logprob token ids differ other than at a tie. Column 0 holds
    each side's sampled token (`got`, `want`). In the top-logprob columns ids
    of equal logits, so equal logprobs, may come in another order, and the
    run of equal logits that reaches the last column may hold other ids of
    that logit: a tie across torch.topk's cut. `logits` are on CPU."""
    untied = []
    for row in range(got_ids.shape[0]):
        got_top, want_top = got_ids[row, 1:], want_ids[row, 1:]
        if got_ids[row, 0] != int(got[row]) or want_ids[row, 0] != int(want[row]):
            untied.append(row)
            continue
        values = logits[row].float().numpy()[want_top]
        if not np.array_equal(logits[row].float().numpy()[got_top], values):
            untied.append(row)
            continue
        start = 0
        while start < len(values):
            end = start + 1
            while end < len(values) and values[end] == values[start]:
                end += 1
            ids = set(got_top[start:end].tolist())
            moved = ids == set(want_top[start:end].tolist())
            cut_tie = end == len(values) and len(ids) == end - start
            if not (moved or cut_tie):
                untied.append(row)
                break
            start = end
    return untied


def _check_head_matches_stock(
    runner,
    num_reqs,
    num_rows,
    monkeypatch,
    *,
    seed,
    check_sampler_inputs,
    allow_ties=False,
    edit_slots=None,
    logits_dtype=torch.bfloat16,
):
    """The head against the stock sampler on the same logits and uniforms.
    With `allow_ties`, a greedy row's token or a logprob id may differ at an
    exact tie (`_untied_token_rows`, `_untied_logprob_rows`); everything else
    must be equal. `edit_slots(slots, live)` may change the head's slot
    values first (`live[i]` is batch row i's slot). The logits are
    `logits_dtype`, and the slots hold temperatures rounded to it."""
    device, null_slot = runner.device, runner.max_num_reqs
    gen = torch.Generator().manual_seed(seed)
    variant = SamplerVariant.for_batch(runner, num_reqs)
    logits = (torch.randn(num_rows, VOCAB, generator=gen) * 3).to(logits_dtype)
    logits = logits.to(device)
    before, idx_mapping = _slots(runner, num_reqs, gen, logits.dtype)
    if edit_slots is not None:
        edit_slots(before, idx_mapping[:num_reqs].long())
    slots = {field: t.clone().to(device) for field, t in before.items()}
    rows = idx_mapping[:num_rows].long()
    # Each row's keyed noise, drawn on the host; the head draws its own.
    u = counter_uniform_impl(
        before["seed_lo"][rows],
        before["seed_hi"][rows],
        before["num_computed"][rows],
        VOCAB,
    ).to(device)
    fed = {}
    if check_sampler_inputs:
        sample = head.sample_from_logits_impl

        def spy(logits, temperatures, u, top_k, top_p, **kwargs):
            fed.update(temperatures=temperatures, u=u, top_k=top_k, top_p=top_p)
            return sample(logits, temperatures, u, top_k, top_p, **kwargs)

        monkeypatch.setattr(head, "sample_from_logits_impl", spy)

    next_tokens, packed = decode_head(
        logits,
        idx_mapping.to(device),
        *(slots[field] for field in SLOT_FIELDS),
        variant=variant,
        null_slot=null_slot,
    )

    if check_sampler_inputs:
        # The sampler sees the padded params stock builds, in its dtypes
        # (temperature in the logits dtype); padded rows read the null slot.
        temperatures, top_k, top_p = runner._build_padded_sampling_params(
            0, num_reqs, logits
        )
        assert fed["temperatures"].dtype == logits.dtype
        assert torch.equal(fed["temperatures"], temperatures)
        assert torch.equal(fed["top_k"], top_k)
        assert torch.equal(fed["top_p"], top_p)
        if not variant.all_greedy:
            assert torch.equal(fed["u"], u)
        # No output aliases another output or an input.
        inputs = [logits, *slots.values()]
        pointers = {t.untyped_storage().data_ptr() for t in inputs}
        outputs = {t.untyped_storage().data_ptr() for t in (next_tokens, packed)}
        assert len(outputs) == 2 and not outputs & pointers

    layout = PackedLayout(num_rows, variant.num_logprobs)
    next_tokens, packed = next_tokens.cpu(), packed.cpu()
    assert packed.dtype == torch.int32 and packed.shape == (num_rows, layout.width)
    tokens, echo, logprobs = layout.unpack(packed, num_reqs)
    stock = _stock_tokens(runner, logits, u, num_reqs, monkeypatch)
    # The tokens for the next step's substitution come as the stock sampler
    # returns its tokens, int64 [rows, 1]; the buffer holds them as int32.
    assert next_tokens.dtype == stock.dtype == torch.int64
    assert next_tokens.shape == stock.shape == (num_rows, 1)
    assert torch.equal(next_tokens.view(-1), packed[:, 0].long())
    assert tokens.dtype == torch.int64 and tokens.shape == (num_reqs, 1)
    stock_tokens = stock[:num_reqs].cpu()
    if allow_ties:
        untied = _untied_token_rows(
            runner, logits.cpu(), num_reqs, tokens, stock_tokens
        )
        assert not untied, (
            f"rows {untied} differ without a tie: head "
            f"{tokens[untied].view(-1).tolist()}, stock "
            f"{stock_tokens[untied].view(-1).tolist()}"
        )
    else:
        assert torch.equal(tokens, stock_tokens)
    live = idx_mapping[:num_reqs].long()
    assert echo.dtype == np.int32
    np.testing.assert_array_equal(echo, before["num_computed"][live].numpy())

    if variant.num_logprobs == NO_LOGPROBS:
        assert logprobs is None
    else:
        lp = runner.gather_logprobs(logits, stock)
        want = LogprobsTensors(
            lp.logprob_token_ids[:num_reqs],
            lp.logprobs[:num_reqs],
            lp.selected_token_ranks[:num_reqs],
        ).tolists()
        cols = layout.logprob_cols
        assert logprobs.logprob_token_ids.dtype == np.int32
        assert logprobs.logprobs.dtype == np.float32
        assert logprobs.sampled_token_ranks.dtype == np.int32
        assert logprobs.cu_num_generated_tokens is None
        if allow_ties:
            untied = _untied_logprob_rows(
                logprobs.logprob_token_ids,
                want.logprob_token_ids[:, :cols],
                logits.cpu(),
                tokens,
                stock_tokens,
            )
            assert not untied, f"rows {untied}: logprob ids differ without a tie"
        else:
            np.testing.assert_array_equal(
                logprobs.logprob_token_ids, want.logprob_token_ids[:, :cols]
            )
        _assert_same_floats(logprobs.logprobs, want.logprobs[:, :cols])
        np.testing.assert_array_equal(
            logprobs.sampled_token_ranks, want.sampled_token_ranks
        )

    # post_update: only the batch's slots advance; the null slot and the
    # sampling params never change.
    after = {field: t.cpu() for field, t in slots.items()}
    expect_computed = before["num_computed"].clone()
    expect_computed[live] += 1
    expect_last = before["last_token"].clone()
    expect_last[live] = tokens.view(-1).int()
    assert torch.equal(after["num_computed"], expect_computed)
    assert torch.equal(after["last_token"], expect_last)
    for field in SLOT_FIELDS[2:]:
        assert torch.equal(after[field], before[field]), field


# Some models return float32 logits from bfloat16 hidden states
# (test_precompile_head_compiles_for_the_logits_dtype_the_warmup_records).
# The head then has to temper by float32 temperatures, as the stock sampler
# does; casting them to bfloat16 would round them.
@pytest.mark.parametrize(
    "logits_dtype", [torch.bfloat16, torch.float32], ids=["bfloat16", "float32"]
)
@pytest.mark.parametrize("max_num_logprobs", list(LOGPROBS))
@pytest.mark.parametrize("scenario", list(SCENARIOS))
@pytest.mark.parametrize("num_reqs", [5, MAX_NUM_REQS])
def test_head_matches_the_stock_sampler(
    num_reqs, scenario, max_num_logprobs, logits_dtype, monkeypatch
):
    runner = _runner(scenario, num_reqs, max_num_logprobs)
    assert SamplerVariant.for_batch(runner, num_reqs) == SamplerVariant(
        *SCENARIOS[scenario][1], LOGPROBS[max_num_logprobs]
    )
    _check_head_matches_stock(
        runner,
        num_reqs,
        8 if num_reqs <= 8 else 16,
        monkeypatch,
        seed=num_reqs * 100 + len(scenario),
        check_sampler_inputs=True,
        logits_dtype=logits_dtype,
    )


# (num_reqs, num_rows) of the TPU test.
TPU_CASES = [(5, 8), (200, 256)]


def _check_tpu_case(device, num_reqs, num_rows, monkeypatch):
    """Every scenario and logprob width of one TPU case, tie-aware."""
    for scenario in SCENARIOS:
        for max_num_logprobs in LOGPROBS:
            runner = _runner(
                scenario, num_reqs, max_num_logprobs, max_num_reqs=256, device=device
            )
            _check_head_matches_stock(
                runner,
                num_reqs,
                num_rows,
                monkeypatch,
                seed=num_rows + len(scenario),
                check_sampler_inputs=False,
                allow_ties=True,
            )


@pytest.mark.tpu_test
@pytest.mark.parametrize("num_reqs,num_rows", TPU_CASES)
def test_head_matches_the_stock_sampler_on_tpu(device, num_reqs, num_rows, monkeypatch):
    """Every head variant against the stock compiled sampler and logprobs
    programs on TPU: tokens, ranks and logprob bits equal. The head and the
    stock sampler are separate programs, which may break an exact tie
    differently, so a greedy row's token or a logprob id may differ at an
    exact tie and nowhere else."""
    # Each (rows, variant) is its own dynamic=False head program: 12 per case,
    # past Dynamo's default limit of 8 per function, which fullgraph=True
    # turns into FailOnRecompileLimitHit. The runner raises the limits in
    # TPUModelRunner.__init__, which this stand-in skips. config.patch, not
    # monkeypatch.setattr: under pytest 9.2 monkeypatch's undo deletes torch
    # config entries for the rest of the session (pytest-dev/pytest#15287).
    try:
        with torch._dynamo.config.patch(
            cache_size_limit=1024, accumulated_recompile_limit=1024
        ):
            _check_tpu_case(device, num_reqs, num_rows, monkeypatch)
    finally:
        # Drop the entries compiled past the default limit, so a later test
        # that compiles the head or the stock sampler starts afresh.
        torch._dynamo.reset()


@pytest.mark.parametrize("num_reqs,num_rows", TPU_CASES)
def test_tpu_cases_pass_the_tie_aware_check_on_cpu(num_reqs, num_rows, monkeypatch):
    """The TPU test's cases and comparison, run on CPU."""
    _check_tpu_case(CPU, num_reqs, num_rows, monkeypatch)


def test_tie_aware_check_fails_a_planted_mismatch(monkeypatch):
    """A mismatch that is not a tie still fails the TPU test's comparison:
    here the head reads temperature 1.0 for the greedy rows of the TPU test's
    [200-256] random case, so it samples rows the stock sampler takes the
    argmax of."""
    runner = _runner("random", 200, None, max_num_reqs=256)
    greedy = runner.input_batch.temperature_cpu_tensor == 0.0

    def sample_greedy_rows(slots, live):
        slots["temperature"][live[greedy]] = 1.0

    with pytest.raises(AssertionError, match="differ without a tie"):
        _check_head_matches_stock(
            runner,
            200,
            256,
            monkeypatch,
            seed=256 + len("random"),
            check_sampler_inputs=False,
            allow_ties=True,
            edit_slots=sample_greedy_rows,
        )


@pytest.mark.parametrize("scenario", ["greedy", "candidates"])
def test_tie_aware_check_takes_a_planted_tie(scenario, monkeypatch):
    """A head that breaks exact ties at the last index, not the first, fails
    the strict comparison on the TPU test's [200-256] case (greedy rows with
    tied maxima) and passes the tie-aware one."""
    sample = head.sample_from_logits_impl

    def last_index_on_ties(logits, temperatures, u, *args, **kwargs):
        # The same sampler on the vocabulary reversed.
        flipped = sample(logits.flip(-1), temperatures, u.flip(-1), *args, **kwargs)
        return logits.shape[-1] - 1 - flipped

    monkeypatch.setattr(head, "sample_from_logits_impl", last_index_on_ties)
    runner = _runner(scenario, 200, 3, max_num_reqs=256)
    kwargs = {"seed": 256 + len(scenario), "check_sampler_inputs": False}
    with pytest.raises(AssertionError):
        _check_head_matches_stock(runner, 200, 256, monkeypatch, **kwargs)
    _check_head_matches_stock(runner, 200, 256, monkeypatch, allow_ties=True, **kwargs)


@pytest.mark.parametrize("seed", [3038, 3042, 3058, 3082])
def test_tie_aware_check_fails_float32_tempering(seed, monkeypatch):
    """A head that tempers in float32 with InputBatch's unrounded
    temperatures fails the TPU test's comparison. In these candidates cases
    it differs from the stock sampler in a single top_k=1 row, where the
    stock sampler's bfloat16 tempering makes two logits equal at the cut
    (seed 3038: 7.46875 and 7.4375 both become 5.75 at 1.296875)."""
    sample = head.sample_from_logits_impl
    runner = _runner("candidates", 200, None, max_num_reqs=256)
    batch = runner.input_batch.temperature_cpu_tensor

    def float32_tempering(logits, temperatures, u, *args, **kwargs):
        raw = torch.ones_like(temperatures, dtype=torch.float32)
        raw[: batch.shape[0], 0] = batch
        return sample(logits.float(), raw, u, *args, **kwargs)

    monkeypatch.setattr(head, "sample_from_logits_impl", float32_tempering)
    with pytest.raises(AssertionError, match="differ without a tie"):
        _check_head_matches_stock(
            runner,
            200,
            256,
            monkeypatch,
            seed=seed,
            check_sampler_inputs=False,
            allow_ties=True,
        )


def test_tie_aware_token_check_takes_only_greedy_ties():
    # Rows: temperature 0.7 with top_k 1; 1.0 with top_k 2; greedy; 1.3 with
    # top_k 1.
    runner = _runner("candidates", 4, None)
    logits = torch.zeros((8, VOCAB), dtype=torch.bfloat16)
    logits[0, [10, 20]] = 5.0  # a tie at the top-1 cut
    logits[1, [30, 31, 32]] = torch.tensor([4.0, 3.0, 3.0], dtype=torch.bfloat16)
    logits[2, [40, 41, 42]] = torch.tensor([6.0, 6.0, 5.0], dtype=torch.bfloat16)
    logits[3, [50, 51]] = torch.tensor([7.8125, 7.78125], dtype=torch.bfloat16)
    want = torch.tensor([[10], [31], [40], [50]])
    # The greedy row may take the other of its two maxima.
    greedy_tie = torch.tensor([[10], [31], [41], [50]])
    assert _untied_token_rows(runner, logits, 4, greedy_tie, want) == []
    # A sampled row must match, at a tie of its tempered logits too.
    ties = torch.tensor([[20], [32], [41], [50]])
    assert _untied_token_rows(runner, logits, 4, ties, want) == [0, 1]
    others = torch.tensor([[11], [30], [42], [51]])
    assert _untied_token_rows(runner, logits, 4, others, want) == [0, 1, 2, 3]


def test_tie_aware_logprob_check_takes_only_ties():
    logits = torch.zeros((1, VOCAB), dtype=torch.bfloat16)
    logits[0, 1:8] = torch.tensor([9, 8, 8, 7, 6, 6, 6], dtype=torch.bfloat16)
    tokens = torch.tensor([[1]])
    # The sampled token, then the top 5.
    want = np.array([[1, 1, 2, 3, 4, 5]], dtype=np.int32)

    def untied(got_ids):
        got_ids = np.array([got_ids], dtype=np.int32)
        return _untied_logprob_rows(got_ids, want, logits, tokens, tokens)

    assert untied([1, 1, 3, 2, 4, 5]) == []  # 2 and 3 tie at 8
    assert untied([1, 1, 2, 3, 4, 7]) == []  # 5, 6 and 7 tie at 6, at the cut
    assert untied([1, 2, 1, 3, 4, 5]) == [0]  # 9 and 8
    assert untied([1, 1, 2, 3, 4, 0]) == [0]  # token 0's logit is 0
    assert untied([2, 1, 2, 3, 4, 5]) == [0]  # not the sampled token


def test_variant_follows_the_stock_decisions():
    for scenario, (_, flags) in SCENARIOS.items():
        for max_num_logprobs, num_logprobs in LOGPROBS.items():
            runner = _runner(scenario, 6, max_num_logprobs)
            variant = SamplerVariant.for_batch(runner, 6)
            assert variant == SamplerVariant(*flags, num_logprobs)
            assert variant in SamplerVariant.all_variants(runner)
    with pytest.raises(NotImplementedError, match="full logprobs"):
        SamplerVariant.for_batch(_runner("random", 6, -1), 6)


def test_all_variants_cover_each_sampler_graph_and_logprob_width():
    runner = _runner("random", 6, None)
    samplers = {(False, 0, True), (False, 0, False), (False, 4, True), (True, 0, True)}
    variants = SamplerVariant.all_variants(runner)
    assert len(variants) == len(set(variants)) == 12
    assert {(v.all_greedy, v.topk_candidates, v.apply_topk_topp) for v in variants} == (
        samplers
    )
    assert {v.num_logprobs for v in variants} == {NO_LOGPROBS, 0, MAX_LOGPROBS}
    runner.model_config.max_logprobs = 0
    runner._topk_candidate_blocks = lambda: 0
    assert len(SamplerVariant.all_variants(runner)) == 3 * 2


# The sampler graph and logprob width names of SCENARIOS and LOGPROBS.
SAMPLER_KIND = {
    "greedy": "greedy",
    "random": "random",
    "top_k_top_p": "top_k_top_p",
    "candidates": "top_k_top_p",
}
LOGPROB_KIND = {None: "none", 0: "sampled", 3: "top"}


def test_variant_kinds_name_the_sampling_of_the_batch():
    for scenario, max_num_logprobs in itertools.product(SCENARIOS, LOGPROBS):
        variant = SamplerVariant.for_batch(_runner(scenario, 6, max_num_logprobs), 6)
        assert variant.sampler_kind == SAMPLER_KIND[scenario]
        assert variant.logprob_kind == LOGPROB_KIND[max_num_logprobs]
    assert {v.sampler_kind for v in _variants()} == set(SAMPLER_KINDS)
    assert {v.logprob_kind for v in _variants()} == set(LOGPROB_KINDS)


def _subsets(names):
    return [
        set(s) for n in range(len(names) + 1) for s in itertools.combinations(names, n)
    ]


def test_named_kinds_keep_exactly_the_batches_they_name():
    """Restricted to some sampler graphs and logprob widths, `all_variants`
    still holds the variant of every batch it names, and no other."""
    for scenario, max_num_logprobs in itertools.product(SCENARIOS, LOGPROBS):
        runner = _runner(scenario, 6, max_num_logprobs)
        variant = SamplerVariant.for_batch(runner, 6)
        reachable = set(SamplerVariant.all_variants(runner))
        for samplers, logprobs in itertools.product(
            _subsets(SAMPLER_KINDS), _subsets(LOGPROB_KINDS)
        ):
            kept = SamplerVariant.all_variants(runner, samplers, logprobs)
            assert set(kept) <= reachable
            named = (
                SAMPLER_KIND[scenario] in samplers
                and LOGPROB_KIND[max_num_logprobs] in logprobs
            )
            assert (variant in kept) == named


def test_named_kinds_within_the_configuration():
    runner = _runner("random", 6, None)
    assert SamplerVariant.all_variants(runner, {"random"}, {"sampled"}) == [
        SamplerVariant(False, 0, False, 0)
    ]
    # With TPU_SAMPLER_TOPK_CANDIDATES, "top_k_top_p" keeps both top-k graphs.
    kept = SamplerVariant.all_variants(runner, {"top_k_top_p"}, {"none"})
    assert kept == [
        SamplerVariant(False, 0, True, NO_LOGPROBS),
        SamplerVariant(False, CANDIDATE_BLOCKS, True, NO_LOGPROBS),
    ]
    runner._topk_candidate_blocks = lambda: 0
    kept = SamplerVariant.all_variants(runner, {"top_k_top_p"}, {"none"})
    assert kept == [SamplerVariant(False, 0, True, NO_LOGPROBS)]
    # At max_logprobs 0 no batch asks for top logprobs; logprobs=0 still
    # takes the sampled token's column.
    runner.model_config.max_logprobs = 0
    assert SamplerVariant.all_variants(runner, None, {"top"}) == []
    assert {v.logprob_kind for v in SamplerVariant.all_variants(runner)} == {
        "none",
        "sampled",
    }
    with pytest.raises(ValueError, match="unknown sampler kinds"):
        SamplerVariant.all_variants(runner, {"candidates"}, None)
    with pytest.raises(ValueError, match="unknown logprob kinds"):
        SamplerVariant.all_variants(runner, None, {"all"})


def test_packed_layout_widths():
    for num_logprobs, cols, width in ((NO_LOGPROBS, 0, 2), (0, 1, 5), (5, 6, 15)):
        layout = PackedLayout(8, num_logprobs)
        assert (layout.logprob_cols, layout.width) == (cols, width)


def test_unpack_copies_every_logprob_bit():
    special = np.array(
        [-0.0, -np.inf, np.inf, 1e-45, -1.5, 0.0], dtype=np.float32
    ).view(np.int32)
    special[5] = 0x7FC12345  # a NaN with a payload
    layout = PackedLayout(4, 2)
    packed = torch.zeros((4, layout.width), dtype=torch.int32)
    packed[:, 0] = torch.tensor([7, 8, 9, 10])
    packed[:, 1] = torch.tensor([100, 200, 300, 400])
    packed[:, 2:5] = torch.tensor([[7, 1, 2], [8, 3, 4], [9, 5, 6], [10, 0, 0]])
    packed[:2, 5:8] = torch.from_numpy(special.reshape(2, 3))
    packed[:, 8] = torch.tensor([1, 2, 3, 4])

    tokens, echo, logprobs = layout.unpack(packed, 3)

    assert tokens.tolist() == [[7], [8], [9]]
    assert echo.tolist() == [100, 200, 300]
    assert logprobs.logprob_token_ids.tolist() == [[7, 1, 2], [8, 3, 4], [9, 5, 6]]
    np.testing.assert_array_equal(_bits(logprobs.logprobs[:2]), special.reshape(2, 3))
    assert logprobs.sampled_token_ranks.tolist() == [1, 2, 3]
    # The host arrays are copies: zeroing the buffer changes none of them.
    packed.zero_()
    assert tokens.tolist() == [[7], [8], [9]]
    assert echo.tolist() == [100, 200, 300]
    assert logprobs.logprob_token_ids.tolist() == [[7, 1, 2], [8, 3, 4], [9, 5, 6]]
    np.testing.assert_array_equal(_bits(logprobs.logprobs[:2]), special.reshape(2, 3))
    assert logprobs.sampled_token_ranks.tolist() == [1, 2, 3]


def test_unpack_rejects_a_buffer_of_another_layout():
    layout = PackedLayout(8, 0)
    with pytest.raises(ValueError, match="expected int32"):
        layout.unpack(torch.zeros((8, 2), dtype=torch.int32), 4)
    with pytest.raises(ValueError, match="expected int32"):
        layout.unpack(torch.zeros((8, 5), dtype=torch.int64), 4)
    for num_reqs in (9, -1):
        with pytest.raises(ValueError, match="do not fit"):
            layout.unpack(torch.zeros((8, 5), dtype=torch.int32), num_reqs)


def test_head_rejects_more_rows_than_idx_mapping():
    runner = _runner("random", 5, None)
    slots, idx_mapping = _slots(runner, 5, torch.Generator().manual_seed(5))
    before = {field: t.clone() for field, t in slots.items()}
    logits = torch.zeros((MAX_NUM_REQS + 1, VOCAB), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="exceed the 16-entry idx_mapping"):
        decode_head(
            logits,
            idx_mapping,
            *(slots[field] for field in SLOT_FIELDS),
            variant=SamplerVariant(False, 0, False, NO_LOGPROBS),
            null_slot=NULL_SLOT,
        )
    for field in SLOT_FIELDS:
        assert torch.equal(slots[field], before[field]), field


def _uniform_batch(num_slots, gen, **fields):
    slots = {
        "num_computed": torch.zeros(num_slots, dtype=torch.int32),
        "last_token": torch.zeros(num_slots, dtype=torch.int32),
        "temperature": torch.ones(num_slots),
        "top_k": torch.zeros(num_slots, dtype=torch.int32),
        "top_p": torch.ones(num_slots),
        "seed_lo": torch.randint(-(2**31), 2**31, (num_slots,), generator=gen).int(),
        "seed_hi": torch.randint(-(2**31), 2**31, (num_slots,), generator=gen).int(),
    }
    for field, values in fields.items():
        slots[field][: len(values)] = values
    return slots


def test_draws_follow_the_tempered_softmax():
    """A chi-square test of 20480 draws from one row of logits, one per
    (seed, position) key, against softmax(logits / temperature)."""
    gen = torch.Generator().manual_seed(1)
    rows, vocab, steps, temperature = 512, 16, 40, 0.7
    row = torch.linspace(-2.0, 2.0, vocab)
    slots = _uniform_batch(rows + 1, gen, temperature=torch.full((rows,), temperature))
    idx_mapping = torch.arange(rows, dtype=torch.int32)
    logits = row.expand(rows, vocab).contiguous()
    counts = torch.zeros(vocab, dtype=torch.float64)
    variant = SamplerVariant(False, 0, False, NO_LOGPROBS)
    for _ in range(steps):
        sampled, _ = decode_head(
            logits,
            idx_mapping,
            *(slots[field] for field in SLOT_FIELDS),
            variant=variant,
            null_slot=rows,
        )
        counts += torch.bincount(sampled.view(-1), minlength=vocab).double()
    # Each step sampled at the next position.
    assert torch.equal(slots["num_computed"][:rows], torch.full((rows,), steps).int())

    scaled = (row / torch.tensor(temperature)).double()
    expected = torch.softmax(scaled, dim=0) * rows * steps
    chi2 = ((counts - expected) ** 2 / expected).sum()
    df = torch.tensor((vocab - 1) / 2, dtype=torch.float64)
    p_value = torch.special.gammaincc(df, chi2 / 2).item()
    assert p_value > 0.01, (p_value, counts.tolist(), expected.tolist())


def test_draws_stay_in_the_top_k_and_top_p_sets():
    gen = torch.Generator().manual_seed(2)
    rows, vocab, steps = 512, 2 * CANDIDATE_BLOCK, 20
    half = rows // 2
    # Token i has logit -0.05 i: the top-p 0.5 set is tokens 0..13 (mass
    # 0.503; tokens 0..12 hold 0.478).
    logits = (-0.05 * torch.arange(vocab, dtype=torch.float32)).expand(rows, vocab)
    slots = _uniform_batch(
        rows + 1,
        gen,
        top_k=torch.full((half,), 3, dtype=torch.int32),
        top_p=torch.cat([torch.ones(half), torch.full((half,), 0.5)]),
    )
    idx_mapping = torch.arange(rows, dtype=torch.int32)
    variant = SamplerVariant(False, 0, True, NO_LOGPROBS)
    draws = []
    for _ in range(steps):
        sampled, _ = decode_head(
            logits.contiguous(),
            idx_mapping,
            *(slots[field] for field in SLOT_FIELDS),
            variant=variant,
            null_slot=rows,
        )
        draws.append(sampled.view(-1))
    draws = torch.stack(draws)
    assert set(draws[:, :half].unique().tolist()) == {0, 1, 2}
    assert set(draws[:, half:].unique().tolist()) == set(range(14))


def _variants():
    samplers = [(True, 0, True), (False, 0, False), (False, 0, True)]
    samplers.append((False, CANDIDATE_BLOCKS, True))
    return [
        SamplerVariant(*s, k) for s in samplers for k in (NO_LOGPROBS, 0, MAX_LOGPROBS)
    ]


def _variant_id(v: SamplerVariant) -> str:
    sampler = (
        "greedy" if v.all_greedy else f"c{v.topk_candidates}-t{v.apply_topk_topp:d}"
    )
    return f"{sampler}-k{v.num_logprobs}"


def _compile_and_compare(variant, backend):
    """Run the head compiled with `backend` and eagerly on equal inputs;
    outputs and slots must end equal."""
    gen = torch.Generator().manual_seed(3)
    runner = _runner("candidates", 5, None)
    logits = (torch.randn(8, VOCAB, generator=gen) * 3).to(torch.bfloat16)
    slots, idx_mapping = _slots(runner, 5, gen)
    compiled_slots = {field: t.clone() for field, t in slots.items()}
    args = (
        variant.all_greedy,
        variant.topk_candidates,
        variant.apply_topk_topp,
        variant.num_logprobs,
        NULL_SLOT,
    )
    want = decode_head_impl(logits, idx_mapping, *slots.values(), *args)
    torch._dynamo.reset()
    try:
        got = torch.compile(
            decode_head_impl, backend=backend, fullgraph=True, dynamic=False
        )(logits, idx_mapping, *compiled_slots.values(), *args)
    finally:
        # Drop this backend's entries so later tests compile afresh.
        torch._dynamo.reset()
    for g, w in zip(got, want):
        assert torch.equal(g, w)
    for field in SLOT_FIELDS:
        assert torch.equal(compiled_slots[field], slots[field]), field


@pytest.mark.parametrize("variant", _variants(), ids=_variant_id)
def test_head_traces_to_one_graph(variant):
    """Each variant is one graph, with no host sync (fullgraph) and nothing
    that may communicate, computing what the eager head computes."""
    graphs = []

    def record(gm, example_inputs):
        graphs.append(gm)
        return gm.forward

    _compile_and_compare(variant, record)
    assert len(graphs) == 1
    assert ops_outside_aten(graphs[0]) == []


@pytest.mark.parametrize(
    "variant",
    [SamplerVariant(True, 0, True, MAX_LOGPROBS), SamplerVariant(False, 0, False, 0)],
    ids=_variant_id,
)
def test_functionalized_head_keeps_its_slot_updates(variant):
    """AOT autograd functionalizes the in-place slot updates, as a TPU compile
    does; the slots still end as the eager head leaves them."""
    _compile_and_compare(variant, "aot_eager")


def test_precompile_head_compiles_every_variant_and_returns_its_keys(monkeypatch):
    synced, calls, timed = [], [], []
    monkeypatch.setattr(head, "synchronize_tensors", synced.append)
    real_decode_head = head.decode_head

    def spy(logits, idx_mapping, *slot_tensors, variant, null_slot):
        calls.append((logits.shape, idx_mapping.clone(), slot_tensors, null_slot))
        return real_decode_head(
            logits, idx_mapping, *slot_tensors, variant=variant, null_slot=null_slot
        )

    monkeypatch.setattr(head, "decode_head", spy)
    runner = _runner("random", 4, None)
    runner._dummy_logits = lambda n: torch.zeros((n, VOCAB), dtype=torch.bfloat16)
    runner._precompile_timed = lambda name: timed.append(name) or (
        contextlib.nullcontext()
    )
    variants = SamplerVariant.all_variants(runner)

    keys = precompile_head(runner, variants, [8, 16])

    assert keys == [head_key(n, v) for n in (8, 16) for v in variants]
    assert all(key[3] is False for key in keys)
    assert timed == ["device_decode_head"]
    assert len(synced) == len(calls) == len(keys)
    for (shape, idx_mapping, slot_tensors, null_slot), key in zip(calls, keys):
        assert shape == (key[1], VOCAB)
        assert null_slot == NULL_SLOT
        assert torch.equal(idx_mapping, torch.full((MAX_NUM_REQS,), NULL_SLOT).int())
        assert [t.dtype for t in slot_tensors] == [
            torch.int32,
            torch.int32,
            torch.float32,
            torch.int32,
            torch.float32,
            torch.int32,
            torch.int32,
        ]
        assert all(t.shape == (MAX_NUM_REQS + 1,) for t in slot_tensors)
        assert all(t.is_contiguous() for t in slot_tensors)


class _Float32LogitsModel:
    """bfloat16 hidden states in, float32 logits out: a compute_logits that
    ends in `.float()`."""

    hidden_size = 8

    def compute_logits(self, hidden_states):
        assert hidden_states.dtype == torch.bfloat16
        return torch.zeros((hidden_states.shape[0], VOCAB), dtype=torch.float32)


def test_precompile_head_compiles_for_the_logits_dtype_the_warmup_records(
    monkeypatch,
):
    """With float32 logits from bfloat16 hidden states, the logits warmup
    records float32 as `_logits_dtype`. precompile_head takes its logits
    from `_dummy_logits`, so every head program warms on float32 logits, the
    dtype a served step's logits have, and the first step does not compile
    them again."""
    warmed = []
    monkeypatch.setattr(head, "synchronize_tensors", lambda _out: None)
    real_decode_head = head.decode_head

    def spy(logits, *args, **kwargs):
        warmed.append(logits.dtype)
        return real_decode_head(logits, *args, **kwargs)

    monkeypatch.setattr(head, "decode_head", spy)
    runner = _runner("random", 4, None)
    runner.model = _Float32LogitsModel()
    runner.model_config.get_hidden_size = lambda: _Float32LogitsModel.hidden_size
    runner.is_pooling_model = False
    runner.num_tokens_paddings = [16]
    runner.num_reqs_paddings = [8, 16]
    runner._hidden_states_dtype = torch.bfloat16
    runner._logits_dtype = None
    runner._precompile_timed = lambda _name: contextlib.nullcontext()
    for fn in (
        TPUModelRunner._dummy_logits,
        TPUModelRunner._precompile_compute_selected_logits,
        TPUModelRunner.compute_selected_logits,
    ):
        setattr(runner, fn.__name__, fn.__get__(runner))
    hidden = torch.zeros((16, _Float32LogitsModel.hidden_size), dtype=torch.bfloat16)
    indices = torch.zeros(8, dtype=torch.int32)
    with torch.compiler.set_stance("force_eager"):
        runner._precompile_compute_selected_logits()
        served = runner.compute_selected_logits(hidden, indices)
    assert served.dtype == runner._logits_dtype == torch.float32
    variants = SamplerVariant.all_variants(runner)

    keys = precompile_head(runner, variants, [8, 16])

    assert keys == [head_key(n, v) for n in (8, 16) for v in variants]
    assert warmed == [served.dtype] * len(keys)
