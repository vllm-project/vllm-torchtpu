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
"""CPU unit tests for the decode ``InputBatch.add_request`` prompt-copy skip."""

from __future__ import annotations

import copy
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from vllm.sampling_params import SamplingParams
from vllm.v1.sample.logits_processor import build_logitsprocs
from vllm.v1.worker.gpu_input_batch import CachedRequestState, InputBatch

from vllm_torchtpu import envs
from vllm_torchtpu.runner import decode_prompt_copy
from vllm_torchtpu.runner.decode_prompt_copy import (
    TAIL_KEEP_TOKENS,
    install_decode_skip_prompt_copy,
    spec_method_eligible,
)

VOCAB_SIZE = 151936
BLOCK_SIZE = 2048


def _make_input_batch(
    *,
    max_num_reqs: int = 8,
    max_model_len: int = 262_144,
    num_spec_tokens: int = 3,
    is_pooling_model: bool = False,
    use_replayssm: bool = False,
    with_builtin_logitsprocs: bool = True,
) -> InputBatch:
    max_blocks = (max_model_len + BLOCK_SIZE - 1) // BLOCK_SIZE + 2
    logitsprocs = (
        build_logitsprocs(
            vllm_config=SimpleNamespace(
                model_config=SimpleNamespace(),
                speculative_config=None,
                scheduler_config=SimpleNamespace(max_num_seqs=max_num_reqs),
            ),
            device=torch.device("cpu"),
            is_pin_memory=False,
            is_pooling_model=is_pooling_model,
            custom_logitsprocs=[],
        )
        if with_builtin_logitsprocs and not is_pooling_model
        else None
    )
    return InputBatch(
        max_num_reqs=max_num_reqs,
        max_model_len=max_model_len,
        max_num_batched_tokens=max_model_len,
        device=torch.device("cpu"),
        vocab_size=VOCAB_SIZE,
        block_sizes=[BLOCK_SIZE],
        kernel_block_sizes=[BLOCK_SIZE],
        max_num_blocks_per_req=[max_blocks],
        logitsprocs=logitsprocs,
        num_spec_tokens=num_spec_tokens,
        is_pooling_model=is_pooling_model,
        use_replayssm=use_replayssm,
    )


def _make_request(
    req_id: str,
    prompt_len: int,
    *,
    num_computed_tokens: int | None = None,
    output_token_ids: list[int] | None = None,
    sampling_params: SamplingParams | None = None,
    prompt_is_token_ids: list[bool] | None = None,
    seed: int = 0,
) -> CachedRequestState:
    # Build distinct boxed Python int objects (realistic deserialized list[int]).
    base = (seed * 1009) % 50_000 + 10
    prompt_ids = [(base + i) % VOCAB_SIZE for i in range(prompt_len)]
    if num_computed_tokens is None:
        num_computed_tokens = max(0, prompt_len - 1)
    num_blocks = max(1, (prompt_len + BLOCK_SIZE - 1) // BLOCK_SIZE)
    block_ids = (list(range(1, num_blocks + 1)),)
    return CachedRequestState(
        req_id=req_id,
        prompt_token_ids=prompt_ids,
        mm_features=[],
        sampling_params=sampling_params
        if sampling_params is not None
        else SamplingParams(temperature=0.6, top_p=0.95, max_tokens=128),
        generator=None,
        block_ids=block_ids,
        num_computed_tokens=num_computed_tokens,
        output_token_ids=list(output_token_ids)
        if output_token_ids is not None
        else [42],
        prompt_is_token_ids=prompt_is_token_ids,
    )


def test_env_flag_defaults_off(monkeypatch):
    monkeypatch.delenv("VLLM_TPU_DECODE_SKIP_PROMPT_COPY", raising=False)
    assert envs.environment_variables["VLLM_TPU_DECODE_SKIP_PROMPT_COPY"]() is False

    batch = _make_input_batch(max_model_len=4096)
    orig_add = batch.add_request
    assert install_decode_skip_prompt_copy(batch) is False
    assert batch.add_request == orig_add


def test_spec_method_eligibility():
    assert spec_method_eligible(None) is True
    assert spec_method_eligible(SimpleNamespace(method="mtp")) is True
    assert spec_method_eligible(SimpleNamespace(method="eagle3")) is True
    for host_method in ("ngram", "ngram_gpu", "suffix", "custom_class"):
        assert spec_method_eligible(SimpleNamespace(method=host_method)) is False


@pytest.mark.parametrize(
    "computed_mode",
    ["raiden_last_prompt", "raiden_all_prompt", "zmq_page_aligned"],
)
def test_skip_prompt_copy_matches_reference_tail_and_metadata(
    monkeypatch, computed_mode
):
    monkeypatch.setattr(envs, "VLLM_TPU_DECODE_SKIP_PROMPT_COPY", True)
    prompt_len = 200_123
    if computed_mode == "raiden_last_prompt":
        num_computed = prompt_len - 1
        out_tokens = []
    elif computed_mode == "raiden_all_prompt":
        num_computed = prompt_len
        out_tokens = [9001]
    else:
        num_computed = (prompt_len // BLOCK_SIZE) * BLOCK_SIZE
        out_tokens = []

    ref_batch = _make_input_batch(max_model_len=204_800, use_replayssm=True)
    opt_batch = _make_input_batch(max_model_len=204_800, use_replayssm=True)
    # Poison opt_batch prefix with sentinel to prove [0, copy_start) is untouched.
    opt_batch.token_ids_cpu.fill(-777)

    assert (
        install_decode_skip_prompt_copy(
            opt_batch, speculative_config=SimpleNamespace(method="mtp")
        )
        is True
    )

    req_ref = _make_request(
        "r0",
        prompt_len,
        num_computed_tokens=num_computed,
        output_token_ids=out_tokens,
        seed=3,
    )
    req_opt = copy.deepcopy(req_ref)

    idx_ref = ref_batch.add_request(req_ref)
    idx_opt = opt_batch.add_request(req_opt)
    assert idx_opt == idx_ref == 0

    # batch_update_builder.added must preserve full prompt_token_ids for logitsprocs.
    assert len(opt_batch.batch_update_builder.added) == 1
    assert opt_batch.batch_update_builder.added[0][2] == req_ref.prompt_token_ids
    assert req_opt.prompt_token_ids == req_ref.prompt_token_ids
    assert req_opt.output_token_ids == req_ref.output_token_ids

    copy_start = min(prompt_len, num_computed - TAIL_KEEP_TOKENS)
    assert copy_start > 190_000
    # Prefix before copy_start was NOT touched!
    assert np.all(opt_batch.token_ids_cpu[0, :copy_start] == -777)
    assert not np.any(opt_batch.is_token_ids[0, :copy_start])

    # Materialized tail + output tokens + MTP spec tokens match reference bit-for-bit.
    spec_map = {"r0": [777, 888, 999]}
    ref_batch.update_req_spec_token_ids(req_ref, spec_map)
    opt_batch.update_req_spec_token_ids(req_opt, spec_map)
    ref_batch.refresh_metadata()
    opt_batch.refresh_metadata()

    active_end = prompt_len + len(out_tokens) + 3
    assert (
        opt_batch.num_prompt_tokens[0] == ref_batch.num_prompt_tokens[0] == prompt_len
    )
    assert (
        opt_batch.num_tokens_no_spec[0]
        == ref_batch.num_tokens_no_spec[0]
        == prompt_len + len(out_tokens)
    )
    assert (
        opt_batch.replayssm_decode_base[0]
        == ref_batch.replayssm_decode_base[0]
        == prompt_len + len(out_tokens)
    )
    np.testing.assert_array_equal(
        opt_batch.token_ids_cpu[0, copy_start:active_end],
        ref_batch.token_ids_cpu[0, copy_start:active_end],
    )
    np.testing.assert_array_equal(
        opt_batch.is_token_ids[0, copy_start:active_end],
        ref_batch.is_token_ids[0, copy_start:active_end],
    )
    # Every token read by _prepare_inputs starts at num_computed >= copy_start + 64.
    np.testing.assert_array_equal(
        opt_batch.token_ids_cpu[0, num_computed:active_end],
        ref_batch.token_ids_cpu[0, num_computed:active_end],
    )


def test_slot_reuse_longer_and_shorter_requests(monkeypatch):
    monkeypatch.setattr(envs, "VLLM_TPU_DECODE_SKIP_PROMPT_COPY", True)
    ref_batch = _make_input_batch(max_num_reqs=4, max_model_len=262_144)
    opt_batch = _make_input_batch(max_num_reqs=4, max_model_len=262_144)
    assert install_decode_skip_prompt_copy(opt_batch) is True

    # 1) Long 200K request in slot 0 -> remove -> reuse slot 0 immediately (no condense)
    #    with a shorter 12K request -> remove -> reuse with a tiny 32-token request ->
    #    remove -> reuse with a 240K request.
    sequence = [
        ("r_200k", 200_000, 199_999, [501, 502]),
        ("r_12k", 12_345, 12_000, [601]),
        ("r_tiny", 32, 31, [701, 702, 703]),
        ("r_240k", 240_000, 239_616, [801]),
    ]
    for step_idx, (req_id, plen, ncomp, out_ids) in enumerate(sequence):
        r_ref = _make_request(
            req_id,
            plen,
            num_computed_tokens=ncomp,
            output_token_ids=out_ids,
            seed=step_idx + 1,
        )
        r_opt = copy.deepcopy(r_ref)
        i_ref = ref_batch.add_request(r_ref)
        i_opt = opt_batch.add_request(r_opt)
        assert i_opt == i_ref == 0

        spec = {req_id: [910 + step_idx, 920 + step_idx]}
        ref_batch.update_req_spec_token_ids(r_ref, spec)
        opt_batch.update_req_spec_token_ids(r_opt, spec)

        start = max(0, ncomp - TAIL_KEEP_TOKENS) if ncomp > TAIL_KEEP_TOKENS else 0
        end = plen + len(out_ids) + 2
        assert opt_batch.num_prompt_tokens[0] == plen
        assert opt_batch.num_tokens_no_spec[0] == plen + len(out_ids)
        np.testing.assert_array_equal(
            opt_batch.token_ids_cpu[0, start:end],
            ref_batch.token_ids_cpu[0, start:end],
        )
        np.testing.assert_array_equal(
            opt_batch.is_token_ids[0, start:end],
            ref_batch.is_token_ids[0, start:end],
        )

        ref_batch.refresh_metadata()
        opt_batch.refresh_metadata()

        ref_batch.remove_request(req_id)
        opt_batch.remove_request(req_id)


def test_swap_states_and_condense_preserve_active_tails(monkeypatch):
    monkeypatch.setattr(envs, "VLLM_TPU_DECODE_SKIP_PROMPT_COPY", True)
    ref_batch = _make_input_batch(max_num_reqs=6, max_model_len=150_000)
    opt_batch = _make_input_batch(max_num_reqs=6, max_model_len=150_000)
    opt_batch.token_ids_cpu.fill(-777)
    assert install_decode_skip_prompt_copy(opt_batch) is True

    configs = [
        ("r0", 120_000, 119_999, [11, 12]),  # skipped prefix
        ("r1", 40, 39, [21]),  # materialized short request
        ("r2", 90_000, 88_064, [31, 32, 33]),  # skipped prefix (page-aligned)
        ("r3", 140_000, 139_999, [41]),  # skipped prefix
        ("r4", 50, 10, [51, 52]),  # materialized short request
    ]
    reqs_ref = {}
    reqs_opt = {}
    expected_start = {}
    for idx, (rid, plen, ncomp, outs) in enumerate(configs):
        rr = _make_request(
            rid, plen, num_computed_tokens=ncomp, output_token_ids=outs, seed=idx + 5
        )
        ro = copy.deepcopy(rr)
        ref_batch.add_request(rr)
        opt_batch.add_request(ro)
        spec = {rid: [1000 + idx, 2000 + idx]}
        ref_batch.update_req_spec_token_ids(rr, spec)
        opt_batch.update_req_spec_token_ids(ro, spec)
        reqs_ref[rid] = rr
        reqs_opt[rid] = ro
        expected_start[rid] = (
            max(0, ncomp - TAIL_KEEP_TOKENS) if ncomp > TAIL_KEEP_TOKENS else 0
        )

    # Swap skipped <-> materialized and skipped <-> skipped.
    for a, b in [(0, 1), (1, 3), (2, 4), (0, 2)]:
        ref_batch.swap_states(a, b)
        opt_batch.swap_states(a, b)

    # Remove two non-adjacent slots and condense.
    for rid in ("r1", "r2"):
        ref_batch.remove_request(rid)
        opt_batch.remove_request(rid)
    ref_batch.condense()
    opt_batch.condense()
    ref_batch.refresh_metadata()
    opt_batch.refresh_metadata()

    assert opt_batch.req_ids == ref_batch.req_ids
    assert opt_batch.req_id_to_index == ref_batch.req_id_to_index
    for rid, slot in opt_batch.req_id_to_index.items():
        start = expected_start[rid]
        active = int(ref_batch.num_tokens_no_spec[slot]) + len(
            ref_batch.spec_token_ids[slot]
        )
        assert opt_batch.num_prompt_tokens[slot] == ref_batch.num_prompt_tokens[slot]
        assert opt_batch.num_tokens_no_spec[slot] == ref_batch.num_tokens_no_spec[slot]
        np.testing.assert_array_equal(
            opt_batch.token_ids_cpu[slot, start:active],
            ref_batch.token_ids_cpu[slot, start:active],
        )
        np.testing.assert_array_equal(
            opt_batch.is_token_ids[slot, start:active],
            ref_batch.is_token_ids[slot, start:active],
        )

    # A penalized request joining later fills the moved slots' skipped prefixes.
    sp_pen = SamplingParams(temperature=0.8, repetition_penalty=1.05, max_tokens=32)
    r_pen = _make_request("r_pen", 100, sampling_params=sp_pen, seed=40)
    ref_batch.add_request(r_pen)
    opt_batch.add_request(copy.deepcopy(r_pen))
    ref_batch.refresh_metadata()
    opt_batch.refresh_metadata()
    assert ref_batch.sampling_metadata.prompt_token_ids is not None
    assert torch.equal(
        opt_batch.sampling_metadata.prompt_token_ids,
        ref_batch.sampling_metadata.prompt_token_ids,
    )


@pytest.mark.parametrize(
    "sp_kwargs",
    [
        {"frequency_penalty": 0.4},
        {"presence_penalty": 0.3},
        {"repetition_penalty": 1.1},
        {"prompt_logprobs": 1},
    ],
)
def test_automatic_fallback_on_penalties_or_prompt_logprobs(monkeypatch, sp_kwargs):
    monkeypatch.setattr(envs, "VLLM_TPU_DECODE_SKIP_PROMPT_COPY", True)
    opt_batch = _make_input_batch(max_num_reqs=4, max_model_len=16_384)
    ref_batch = _make_input_batch(max_num_reqs=4, max_model_len=16_384)
    opt_batch.token_ids_cpu.fill(-999)
    assert install_decode_skip_prompt_copy(opt_batch) is True

    sp = SamplingParams(temperature=0.7, max_tokens=32, **sp_kwargs)
    r_ref = _make_request("r_pen", 10_000, sampling_params=sp, seed=17)
    r_opt = copy.deepcopy(r_ref)

    ref_batch.add_request(r_ref)
    opt_batch.add_request(r_opt)

    # Full prefix was copied on admission, before any lazy fill could run.
    np.testing.assert_array_equal(
        opt_batch.token_ids_cpu[0, :10_001],
        ref_batch.token_ids_cpu[0, :10_001],
    )
    ref_batch.refresh_metadata()
    opt_batch.refresh_metadata()
    if ref_batch.sampling_metadata.prompt_token_ids is not None:
        assert opt_batch.sampling_metadata.prompt_token_ids is not None
        assert torch.equal(
            opt_batch.sampling_metadata.prompt_token_ids,
            ref_batch.sampling_metadata.prompt_token_ids,
        )


@pytest.mark.parametrize(
    "case",
    ["prompt_embeds", "prompt_is_token_ids", "batch_has_penalties", "short_prompt"],
)
def test_full_prefix_is_copied_when_a_request_cannot_skip(monkeypatch, case):
    monkeypatch.setattr(envs, "VLLM_TPU_DECODE_SKIP_PROMPT_COPY", True)
    opt_batch = _make_input_batch(max_num_reqs=4, max_model_len=16_384)
    ref_batch = _make_input_batch(max_num_reqs=4, max_model_len=16_384)
    opt_batch.token_ids_cpu.fill(-999)
    assert install_decode_skip_prompt_copy(opt_batch) is True

    if case == "batch_has_penalties":
        # An unpenalized request joins a batch that already holds a penalized one.
        sp_pen = SamplingParams(temperature=0.7, max_tokens=32, repetition_penalty=1.1)
        pen = _make_request("r_pen", 1_000, sampling_params=sp_pen, seed=30)
        ref_batch.add_request(pen)
        opt_batch.add_request(copy.deepcopy(pen))
    if case == "short_prompt":
        # A resumed request whose computed tokens reach into its outputs.
        r_ref = _make_request(
            "r_case", 50, num_computed_tokens=120, output_token_ids=list(range(100))
        )
    else:
        r_ref = _make_request("r_case", 10_000, seed=31)
    if case == "prompt_embeds":
        r_ref.prompt_embeds = torch.zeros(10_000, 4)
    if case == "prompt_is_token_ids":
        r_ref.prompt_is_token_ids = [i % 2 == 0 for i in range(10_000)]
    r_opt = copy.deepcopy(r_ref)

    idx = ref_batch.add_request(r_ref)
    assert opt_batch.add_request(r_opt) == idx
    n = r_ref.num_tokens
    np.testing.assert_array_equal(
        opt_batch.token_ids_cpu[idx, :n], ref_batch.token_ids_cpu[idx, :n]
    )
    np.testing.assert_array_equal(
        opt_batch.is_token_ids[idx, :n], ref_batch.is_token_ids[idx, :n]
    )


def test_pooling_batches_are_not_wrapped(monkeypatch):
    monkeypatch.setattr(envs, "VLLM_TPU_DECODE_SKIP_PROMPT_COPY", True)
    batch = _make_input_batch(max_model_len=4096, is_pooling_model=True)
    orig_add = batch.add_request
    assert install_decode_skip_prompt_copy(batch) is False
    assert batch.add_request == orig_add


@pytest.mark.parametrize("policy", ["fail", "recompute"])
def test_recompute_kv_load_policy_keeps_full_prompt_copies(monkeypatch, policy):
    """With kv_load_failure_policy="recompute", a failed KV load lowers the
    num_computed_tokens of a request that stays in the batch below the copied
    tail (Scheduler._update_requests_with_invalid_blocks, then
    _update_states), and the forward reads token ids from there. The skip
    would leave those positions stale, so it is not installed."""
    monkeypatch.setattr(envs, "VLLM_TPU_DECODE_SKIP_PROMPT_COPY", True)
    warnings = []
    monkeypatch.setattr(
        decode_prompt_copy.logger, "warning_once", lambda *a: warnings.append(a)
    )
    ref = _make_input_batch(max_model_len=65_536)
    opt = _make_input_batch(max_model_len=65_536)
    opt.token_ids_cpu.fill(-555)
    kv_transfer_config = SimpleNamespace(kv_load_failure_policy=policy)
    installed = install_decode_skip_prompt_copy(
        opt, kv_transfer_config=kv_transfer_config
    )
    assert installed is (policy == "fail")
    assert len(warnings) == (policy == "recompute")
    req = _make_request("r", 50_000, num_computed_tokens=49_999, seed=5)
    ref.add_request(req)
    opt.add_request(copy.deepcopy(req))
    recompute_from = 10 * BLOCK_SIZE
    ref.num_computed_tokens_cpu[0] = recompute_from
    opt.num_computed_tokens_cpu[0] = recompute_from
    read = slice(recompute_from, recompute_from + 2048)
    same = np.array_equal(opt.token_ids_cpu[0, read], ref.token_ids_cpu[0, read])
    # Under "fail" these positions are never read again; they are stale.
    assert same is (policy == "recompute")


def test_lazy_materialization_when_penalized_request_joins_later(monkeypatch):
    """If an unpenalized request skips its prefix and a penalized request joins
    later, ``refresh_metadata`` lazily materializes slot 0's prefix so
    ``sampling_metadata.prompt_token_ids`` is bit-for-bit identical."""
    monkeypatch.setattr(envs, "VLLM_TPU_DECODE_SKIP_PROMPT_COPY", True)
    ref_batch = _make_input_batch(max_num_reqs=4, max_model_len=65_536)
    opt_batch = _make_input_batch(max_num_reqs=4, max_model_len=65_536)
    opt_batch.token_ids_cpu.fill(-555)
    assert install_decode_skip_prompt_copy(opt_batch) is True

    # Step 1: admit unpenalized 50K request -> prefix skipped!
    r0_ref = _make_request("r0_unpen", 50_000, num_computed_tokens=49_999, seed=21)
    r0_opt = copy.deepcopy(r0_ref)
    ref_batch.add_request(r0_ref)
    opt_batch.add_request(r0_opt)
    ref_batch.refresh_metadata()
    opt_batch.refresh_metadata()

    assert opt_batch.sampling_metadata.prompt_token_ids is None
    assert np.all(opt_batch.token_ids_cpu[0, :1000] == -555)

    # Swap slot 0 with another unpenalized request so lazy state moves across slots.
    r1_ref = _make_request("r1_unpen", 40_000, num_computed_tokens=39_999, seed=22)
    r1_opt = copy.deepcopy(r1_ref)
    ref_batch.add_request(r1_ref)
    opt_batch.add_request(r1_opt)
    ref_batch.swap_states(0, 1)
    opt_batch.swap_states(0, 1)

    # Step 2: admit penalized request -> batch.no_penalties becomes False!
    sp_pen = SamplingParams(temperature=0.8, repetition_penalty=1.05, max_tokens=32)
    r2_ref = _make_request(
        "r2_pen", 12_000, num_computed_tokens=11_999, sampling_params=sp_pen, seed=23
    )
    r2_opt = copy.deepcopy(r2_ref)
    ref_batch.add_request(r2_ref)
    opt_batch.add_request(r2_opt)
    ref_batch.refresh_metadata()
    opt_batch.refresh_metadata()

    assert ref_batch.sampling_metadata.prompt_token_ids is not None
    assert opt_batch.sampling_metadata.prompt_token_ids is not None
    assert torch.equal(
        opt_batch.sampling_metadata.prompt_token_ids,
        ref_batch.sampling_metadata.prompt_token_ids,
    )


@pytest.mark.parametrize("policy", [None, "recompute"])
def test_runner_installs_the_skip_before_the_base_adds_requests(monkeypatch, policy):
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.worker.gpu_model_runner import GPUModelRunner

    from vllm_torchtpu.runner.decode_prompt_copy import _STATE_ATTR
    from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

    monkeypatch.setenv("VLLM_TPU_DECODE_SKIP_PROMPT_COPY", "1")
    installed = []

    def base_update(runner, _scheduler_output):
        installed.append(getattr(runner.input_batch, _STATE_ATTR, None) is not None)

    monkeypatch.setattr(GPUModelRunner, "_update_states", base_update)
    runner = object.__new__(TPUModelRunner)
    runner.requests = {}
    runner._mamba_state_pos = {}
    runner._mamba_offset_seeded = set()
    runner._pre_async_results = None
    runner._install_spec_token_room_guard = lambda: None
    runner.input_batch = _make_input_batch(max_model_len=4096)
    runner.speculative_config = SimpleNamespace(method="mtp")
    runner.vllm_config = SimpleNamespace(
        kv_transfer_config=None
        if policy is None
        else SimpleNamespace(kv_load_failure_policy=policy)
    )
    TPUModelRunner._update_states(runner, SchedulerOutput.make_empty())
    if policy == "recompute":
        # The runner hands the KV transfer config to the installer, which
        # refuses the skip under the recompute policy.
        assert installed == [False]
        assert getattr(runner.input_batch, _STATE_ATTR, None) is None
        return
    wrapped_add = runner.input_batch.add_request
    state = getattr(runner.input_batch, _STATE_ATTR)
    # Every step installs again; the batch keeps the one wrapper and state.
    TPUModelRunner._update_states(runner, SchedulerOutput.make_empty())
    assert installed == [True, True]
    assert runner.input_batch.add_request is wrapped_add
    assert getattr(runner.input_batch, _STATE_ATTR) is state
