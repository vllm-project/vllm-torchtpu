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
from unittest.mock import patch

import numpy as np
import pytest
import torch

from vllm_torchtpu.bounded_cache import BoundedCache
from vllm_torchtpu.kernels.experimental.pcp_streaming_rpa.pcp_layout import (
    build_pcp_rank_major_token_order,
)
from vllm_torchtpu.layers.core.sequence_layout import (
    PCP_STREAMING_SEQUENCE_LAYOUT_PROTOCOL,
    SequenceLayoutDescriptor,
    SequenceLayoutKind,
    SequenceLayoutPlan,
)
from vllm_torchtpu.runner import tpu_runner
from vllm_torchtpu.runner.tpu_runner import (
    SUBST_INDEX_CACHE_SIZE,
    TPUModelRunner,
    _padded_substitution_indices,
)


def _runner_with_async_state(
    req_ids, previous_req_positions=None, sequence_layout_plan=None
):
    if previous_req_positions is None:
        pre_async_results = None
    else:
        pre_async_results = SimpleNamespace(
            req_id_to_index_copy=dict(previous_req_positions),
            spec_decode_num_rejected_tokens=None,
        )
    return SimpleNamespace(
        input_batch=SimpleNamespace(req_ids=list(req_ids)),
        _pre_async_results=pre_async_results,
        speculative_config=None,
        _last_sequence_layout_plan=sequence_layout_plan,
        pcp_manager=None,
        _async_subst_prep_cache=BoundedCache(SUBST_INDEX_CACHE_SIZE),
    )


def _current_async_substitution_indices(
    *,
    req_ids,
    previous_req_positions,
    scheduled_tokens,
    sequence_layout_plan=None,
):
    runner = _runner_with_async_state(
        req_ids, previous_req_positions, sequence_layout_plan
    )
    return TPUModelRunner._prepare_async_token_substitution_indices(
        runner,
        start_index=0,
        num_reqs=len(req_ids),
        num_scheduled_tokens_per_req=np.asarray(scheduled_tokens, dtype=np.int32),
    )


def _expected_pcp_local_async_substitution_indices(
    *,
    req_ids,
    previous_req_positions,
    scheduled_tokens,
    token_start_offsets,
    pcp_size,
    interleave_size,
    local_padded_tokens,
    pcp_rank,
):
    """Expected non-spec async substitution indices after PCP token packing.

    Source indices stay request-position based because next_tokens_tpu is a
    replicated sampled-token vector. Destination indices must be local indices
    into this PCP rank's rank-major token slice.
    """
    _, inverse_order = build_pcp_rank_major_token_order(
        np.asarray(scheduled_tokens, dtype=np.int32),
        pcp_size,
        interleave_size,
        int(local_padded_tokens) * int(pcp_size),
        token_start_offsets_per_req=np.asarray(token_start_offsets, dtype=np.int64),
    )

    local_start = int(pcp_rank) * int(local_padded_tokens)
    local_end = local_start + int(local_padded_tokens)
    cur_indices: list[int] = []
    src_indices: list[int] = []
    req_major_start = 0
    for req_id, n_sched in zip(req_ids, scheduled_tokens):
        n_sched = int(n_sched)
        previous_position = previous_req_positions.get(req_id)
        if previous_position is not None:
            for offset in range(n_sched):
                packed_index = int(inverse_order[req_major_start + offset])
                if local_start <= packed_index < local_end:
                    cur_indices.append(packed_index - local_start)
                    src_indices.append(int(previous_position) + offset)
        req_major_start += n_sched

    cur_indices_array = np.asarray(cur_indices, dtype=np.int32)
    src_indices_array = np.asarray(src_indices, dtype=np.int32)
    return cur_indices_array, src_indices_array


def _pcp_sequence_layout_plan(
    *,
    scheduled_tokens,
    token_start_offsets,
    pcp_size,
    interleave_size,
    local_padded_tokens,
    pcp_rank,
):
    _, inverse_order = build_pcp_rank_major_token_order(
        np.asarray(scheduled_tokens, dtype=np.int32),
        pcp_size,
        interleave_size,
        int(local_padded_tokens) * int(pcp_size),
        token_start_offsets_per_req=np.asarray(token_start_offsets, dtype=np.int64),
    )
    local_start = int(pcp_rank) * int(local_padded_tokens)
    local_end = local_start + int(local_padded_tokens)
    return SequenceLayoutPlan(
        descriptor=SequenceLayoutDescriptor(
            kind=SequenceLayoutKind.PARTIAL,
            protocol=PCP_STREAMING_SEQUENCE_LAYOUT_PROTOCOL,
        ),
        token_slice=slice(local_start, local_start + int(local_padded_tokens)),
        global_num_tokens=int(np.sum(scheduled_tokens)),
        global_padded_num_tokens=int(local_padded_tokens) * int(pcp_size),
        local_num_tokens=int(
            np.count_nonzero(
                (local_start <= inverse_order) & (inverse_order < local_end)
            )
        ),
        local_padded_num_tokens=int(local_padded_tokens),
        _request_major_to_packed_token_indices=inverse_order,
    )


def test_prefill_only_without_prior_async_results_has_no_substitution():
    cur_indices, src_indices = _current_async_substitution_indices(
        req_ids=["long_prefill"],
        previous_req_positions=None,
        scheduled_tokens=[64],
    )

    assert cur_indices.tolist() == []
    assert src_indices.tolist() == []


def test_prefill_only_new_request_ignores_disjoint_prior_async_results():
    cur_indices, src_indices = _current_async_substitution_indices(
        req_ids=["new_long_prefill"],
        previous_req_positions={"finished_short": 0},
        scheduled_tokens=[64],
    )

    assert cur_indices.tolist() == []
    assert src_indices.tolist() == []


def test_cached_index_arrays_are_kept_apart_by_the_source_stride():
    """After a speculative step a request's source span starts at
    `position * (1 + K)`, after a plain step at `position`: the same requests
    and token counts must not reuse the other stride's cached index arrays."""
    runner = _runner_with_async_state(["a", "b"], {"a": 0, "b": 1})
    runner.speculative_config = SimpleNamespace(num_speculative_tokens=2)

    def indices(rejected):
        runner._pre_async_results.spec_decode_num_rejected_tokens = rejected
        cur, src = TPUModelRunner._prepare_async_token_substitution_indices(
            runner,
            start_index=0,
            num_reqs=2,
            num_scheduled_tokens_per_req=np.array([1, 1], dtype=np.int32),
        )
        return cur.tolist(), src.tolist()

    plain = indices(None)
    spec = indices(torch.zeros(2, dtype=torch.int32))
    assert (plain, spec) == (([0, 1], [0, 1]), ([0, 1], [0, 3]))
    assert indices(None) == plain
    assert len(runner._async_subst_prep_cache) == 2


def test_decode_only_rank0_indices_match_pcp_local_layout_when_aligned():
    req_ids = ["decode0", "decode1", "decode2"]
    scheduled_tokens = [1, 1, 1]
    token_start_offsets = [16, 16, 16]
    previous_req_positions = {
        "decode0": 0,
        "decode1": 1,
        "decode2": 2,
    }
    sequence_layout_plan = _pcp_sequence_layout_plan(
        scheduled_tokens=scheduled_tokens,
        token_start_offsets=token_start_offsets,
        pcp_size=4,
        interleave_size=4,
        local_padded_tokens=32,
        pcp_rank=0,
    )

    current = _current_async_substitution_indices(
        req_ids=req_ids,
        previous_req_positions=previous_req_positions,
        scheduled_tokens=scheduled_tokens,
        sequence_layout_plan=sequence_layout_plan,
    )
    expected = _expected_pcp_local_async_substitution_indices(
        req_ids=req_ids,
        previous_req_positions=previous_req_positions,
        scheduled_tokens=scheduled_tokens,
        token_start_offsets=token_start_offsets,
        pcp_size=4,
        interleave_size=4,
        local_padded_tokens=32,
        pcp_rank=0,
    )

    np.testing.assert_array_equal(current[0], expected[0])
    np.testing.assert_array_equal(current[1], expected[1])


def test_mixed_prefill_decode_requires_pcp_local_destination_indices():
    """Reproduce the mixed prefill/decode corruption seen in service E2E.

    req0 is a new long prefill chunk and is not present in the previous async
    result. req1-req3 are decode tokens whose placeholder slots must be
    replaced with sampled tokens from the previous async step.

    Request-major indices are [16, 17, 18]. After PCP rank-major packing with
    pcp_size=4/interleave=4, those three decode tokens live at local indices
    [4, 5, 6] on rank 0. Using [16, 17, 18] writes the sampled tokens into
    unrelated local token slots, which is the unit-level form of the mixed
    request pollution observed end-to-end.
    """
    req_ids = ["new_long_prefill", "decode0", "decode1", "decode2"]
    scheduled_tokens = [16, 1, 1, 1]
    token_start_offsets = [0, 16, 16, 16]
    previous_req_positions = {
        "decode0": 0,
        "decode1": 1,
        "decode2": 2,
    }
    sequence_layout_plan = _pcp_sequence_layout_plan(
        scheduled_tokens=scheduled_tokens,
        token_start_offsets=token_start_offsets,
        pcp_size=4,
        interleave_size=4,
        local_padded_tokens=32,
        pcp_rank=0,
    )

    current = _current_async_substitution_indices(
        req_ids=req_ids,
        previous_req_positions=previous_req_positions,
        scheduled_tokens=scheduled_tokens,
        sequence_layout_plan=sequence_layout_plan,
    )
    expected = _expected_pcp_local_async_substitution_indices(
        req_ids=req_ids,
        previous_req_positions=previous_req_positions,
        scheduled_tokens=scheduled_tokens,
        token_start_offsets=token_start_offsets,
        pcp_size=4,
        interleave_size=4,
        local_padded_tokens=32,
        pcp_rank=0,
    )

    assert expected[0].tolist() == [4, 5, 6]
    np.testing.assert_array_equal(current[0], expected[0])
    np.testing.assert_array_equal(current[1], expected[1])


def _separate_padded_rows(num_tokens, cur_indices, src_indices):
    """The two index rows of the [2, N] upload, built independently: the
    substituted positions, then every other position in ascending order."""
    missing_values = np.setdiff1d(np.arange(num_tokens), cur_indices).astype(np.int32)
    padded_cur = np.concatenate((cur_indices, missing_values))
    padded_src = np.pad(
        src_indices,
        (0, num_tokens - len(cur_indices)),
        mode="constant",
        constant_values=-1,
    )
    return padded_cur, padded_src


def _separate_substitute(input_ids, padded_cur, padded_src, next_tokens):
    """`_substitute_placeholder_token`'s body over the two separate rows."""
    mask = padded_src > -1
    new_values = next_tokens[torch.clamp_min(padded_src, 0)].to(input_ids.dtype)
    update = torch.where(mask, new_values, input_ids[padded_cur])
    return input_ids.scatter(0, padded_cur, update)


def _mtp_substitution_indices(num_spec, scheduled_tokens, previous_req_positions):
    req_ids = list(scheduled_tokens)
    runner = _runner_with_async_state(req_ids, previous_req_positions)
    runner.speculative_config = SimpleNamespace(num_speculative_tokens=num_spec)
    runner._pre_async_results.spec_decode_num_rejected_tokens = np.zeros(
        len(req_ids), dtype=np.int32
    )
    return TPUModelRunner._prepare_async_token_substitution_indices(
        runner,
        start_index=0,
        num_reqs=len(req_ids),
        num_scheduled_tokens_per_req=np.asarray(
            list(scheduled_tokens.values()), dtype=np.int32
        ),
    )


_SUBSTITUTION_CASE_NAMES = [
    "all_padding",
    "decode",
    "mixed_prefill_decode",
    "mtp_uneven_schedule",
    "unpadded",
]


def _substitution_case(name):
    """(num_tokens, (cur_indices, src_indices)) for a named layout. Built when
    a test asks for it, so a failure in the code under test fails that case
    instead of the collection of the whole file."""
    cases = {
        "decode": (
            8,
            _current_async_substitution_indices(
                req_ids=["a", "b", "c"],
                previous_req_positions={"a": 2, "b": 0, "c": 1},
                scheduled_tokens=[1, 1, 1],
            ),
        ),
        "mixed_prefill_decode": (
            32,
            _current_async_substitution_indices(
                req_ids=["prefill", "a", "b"],
                previous_req_positions={"a": 0, "b": 1},
                scheduled_tokens=[16, 1, 1],
            ),
        ),
        # MTP k=3: each request's source span starts at position * 4. Every
        # rejected count is zero here: the requests schedule different token
        # counts this step, and none is rejected.
        "mtp_uneven_schedule": (
            16,
            _mtp_substitution_indices(
                3, {"a": 4, "b": 2, "c": 1}, {"a": 1, "b": 0, "c": 2}
            ),
        ),
        "all_padding": (8, (np.array([], np.int32), np.array([], np.int32))),
        "unpadded": (4, (np.arange(4, dtype=np.int32), np.arange(4, dtype=np.int32))),
    }
    return cases[name]


@pytest.mark.parametrize("case", _SUBSTITUTION_CASE_NAMES)
def test_one_upload_index_rows_equal_the_two_separate_rows(case):
    num_tokens, (cur_indices, src_indices) = _substitution_case(case)

    stacked = _padded_substitution_indices(num_tokens, cur_indices, src_indices)

    padded_cur, padded_src = _separate_padded_rows(num_tokens, cur_indices, src_indices)
    assert stacked.dtype == np.int32
    assert stacked.shape == (2, num_tokens)
    np.testing.assert_array_equal(stacked[0], padded_cur)
    np.testing.assert_array_equal(stacked[1], padded_src)

    input_ids = torch.arange(1000, 1000 + num_tokens, dtype=torch.int32)
    next_tokens = torch.arange(1, 65, dtype=torch.int64)
    substitute = tpu_runner._substitute_placeholder_token._torchdynamo_orig_callable
    out = substitute(input_ids.clone(), torch.from_numpy(stacked), next_tokens)
    expected = _separate_substitute(
        input_ids,
        torch.from_numpy(padded_cur),
        torch.from_numpy(padded_src),
        next_tokens,
    )
    assert torch.equal(out, expected)


def _substitution_runner(fast):
    """The runner state `_apply_async_token_substitution` reads, with
    `_fast_token_substitution` set to `fast`."""
    return SimpleNamespace(
        _fast_token_substitution=fast,
        device=torch.device("cpu"),
        _pre_async_results=SimpleNamespace(
            next_tokens_tpu=torch.arange(4, dtype=torch.int64)
        ),
        _registered_h2d_sources=set(),
        _unfenced_h2d_sources=[],
        _async_subst_dev_cache=BoundedCache(SUBST_INDEX_CACHE_SIZE),
        _cached_subst_key=None,
        _cached_substitution_indices=None,
    )


@pytest.mark.parametrize("fast", [False, True])
def test_async_substitution_uploads_one_index_tensor(fast):
    num_tokens, (cur_indices, src_indices) = _substitution_case("mixed_prefill_decode")
    runner = _substitution_runner(fast)
    input_ids = torch.zeros(num_tokens, dtype=torch.int32)
    with patch.object(tpu_runner, "_substitute_placeholder_token") as kernel:
        for _ in range(2):
            TPUModelRunner._apply_async_token_substitution(
                runner, input_ids, cur_indices, src_indices
            )
    assert kernel.call_count == 2
    first, second = (call.args[1] for call in kernel.call_args_list)
    expected = np.stack(_separate_padded_rows(num_tokens, cur_indices, src_indices))
    np.testing.assert_array_equal(first.numpy(), expected)
    np.testing.assert_array_equal(second.numpy(), expected)
    # The fast path's cache hands the same device tensor to the second step.
    assert (first is second) == fast
    # The uncached path stages each temporary host source until the next
    # input-staging fence; the cached path uploads synchronously.
    assert len(runner._unfenced_h2d_sources) == (0 if fast else 2)


def test_without_the_flag_a_tpu_engine_stages_each_index_upload(monkeypatch):
    """VLLM_TPU_FAST_TOKEN_SUBSTITUTION alone turns the index cache on, as on
    main: without it a TPU engine stages a fresh upload every step and caches
    nothing. (The device below is only a stand-in for a TPU device; the cached
    path's synchronous `.to(device)` would reject it.)"""
    num_tokens, (cur_indices, src_indices) = _substitution_case("mixed_prefill_decode")
    runner = _substitution_runner(fast=False)
    runner.device = SimpleNamespace(type="tpu")
    staged = []

    def stage(runner_, host):
        staged.append(host)
        return host

    monkeypatch.setattr(tpu_runner, "stage_h2d_upload", stage)
    input_ids = torch.zeros(num_tokens, dtype=torch.int32)
    with patch.object(tpu_runner, "_substitute_placeholder_token") as kernel:
        for _ in range(2):
            TPUModelRunner._apply_async_token_substitution(
                runner, input_ids, cur_indices, src_indices
            )
    assert kernel.call_count == 2 and len(staged) == 2
    assert len(runner._async_subst_dev_cache) == 0
    assert runner._cached_substitution_indices is None


def test_async_substitution_cache_hits_each_layout_and_evicts_in_insertion_order():
    """The device copy of each index layout is uploaded once and served again
    from the cache, also after another layout ran in between; at 256 layouts
    the first inserted goes first, since a hit does not refresh an entry."""
    runner = _substitution_runner(fast=True)
    one = np.zeros(1, dtype=np.int32)

    def indices(num_tokens):
        """The index tensor the substitution kernel gets for one substituted
        token in a step of `num_tokens` tokens (a distinct layout per size)."""
        with patch.object(tpu_runner, "_substitute_placeholder_token") as kernel:
            TPUModelRunner._apply_async_token_substitution(
                runner, torch.zeros(num_tokens, dtype=torch.int32), one, one
            )
        return kernel.call_args.args[1]

    first, second = indices(2), indices(3)
    assert indices(2) is first  # from the cache, not the last-layout slot
    for num_tokens in range(4, 4 + 254):  # 256 layouts in all
        indices(num_tokens)
    assert len(runner._async_subst_dev_cache) == 256
    assert indices(3) is second
    indices(4 + 254)  # a 257th layout evicts the first inserted, the 2-token one
    assert len(runner._async_subst_dev_cache) == 256
    assert indices(3) is second
    assert indices(2) is not first
