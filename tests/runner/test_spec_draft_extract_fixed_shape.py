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
"""TPU_SPEC_DRAFT_EXTRACT_FIXED_SHAPE: the draft ids re-sourced from the
substitution source and host values equal `extract_draft_token_ids` over the
substituted input_ids, padded slots included. CPU only."""

import numpy as np
import pytest
import torch

from vllm_torchtpu.runner.tpu_runner_async_output import (
    draft_positions_from_padded_indices,
    extract_draft_token_ids,
    gather_drafts_from_async_source,
    plan_drafts_from_async_source,
)


def _substitute(input_ids, cur, pre, next_tokens):
    """`_substitute_placeholder_token` on its padded inputs, eagerly."""
    n = input_ids.shape[0]
    missing = np.ones(n, dtype=bool)
    missing[cur] = False
    cur_p = np.concatenate((cur, np.flatnonzero(missing))).astype(np.int64)
    pre_p = np.pad(pre, (0, n - len(cur)), constant_values=-1).astype(np.int64)
    cur_t, pre_t = torch.from_numpy(cur_p), torch.from_numpy(pre_p)
    mask = pre_t > -1
    new = next_tokens[pre_t.clamp_min(0)].to(input_ids.dtype)
    out = input_ids.clone()
    out.scatter_(0, cur_t, torch.where(mask, new, out[cur_t]))
    return out


def _spec_indices(num_draft, num_sched, pad_len):
    """The padded logits / target indices `get_spec_decode_metadata` builds."""
    num_sampled = num_draft + 1
    cu_sched = np.cumsum(num_sched)
    cu_sampled = np.cumsum(num_sampled)
    logits = np.repeat(cu_sched - num_sampled, num_sampled)
    logits += np.concatenate([np.arange(n) for n in num_sampled])
    target = np.repeat(cu_sampled - num_sampled, num_draft)
    if num_draft.any():
        target += np.concatenate([np.arange(n) for n in num_draft])
    padded_logits = np.zeros(pad_len, dtype=np.int32)
    padded_logits[: logits.shape[0]] = logits
    padded_target = np.zeros(pad_len, dtype=np.int32)
    padded_target[: target.shape[0]] = target
    return padded_logits, padded_target


@pytest.mark.parametrize("seed", range(40))
def test_matches_eager_extract_on_mixed_chunk(seed):
    rng = np.random.default_rng(seed)
    k = int(rng.integers(1, 4))
    num_decode = int(rng.integers(1, 6))
    num_prefill = int(rng.integers(1, 3))
    num_draft = np.array([k] * num_decode + [0] * num_prefill)
    num_sched = np.array([k + 1] * num_decode + list(rng.integers(5, 300, num_prefill)))
    total = int(num_sched.sum())
    n = int(2 ** np.ceil(np.log2(total + 1)))  # token bucket
    pad_len = int(2 ** np.ceil(np.log2(int((num_draft + 1).sum()) + 1)))
    padded_logits, padded_target = _spec_indices(num_draft, num_sched, pad_len)

    host = rng.integers(1000, 2000, n).astype(np.int32)
    host[total:] = 0
    source_len = 16 * (k + 1)
    next_tokens = torch.from_numpy(rng.integers(5000, 6000, source_len)).to(torch.int64)
    # Substitute every decode row of some requests (placeholders), as the
    # async scheduler does for drafts proposed on the device.
    rows = [
        r
        for i in range(num_decode)
        if rng.random() < 0.8
        for r in range(i * (k + 1), (i + 1) * (k + 1))
    ]
    cur = np.array(rows, dtype=np.int32)
    pre = rng.permutation(source_len)[: len(rows)].astype(np.int32)
    if len(pre):
        pre[rng.random(len(pre)) < 0.1] = -1

    input_ids = torch.from_numpy(host.copy())
    substituted = (
        _substitute(input_ids, cur, pre, next_tokens) if len(cur) else input_ids
    )
    want = extract_draft_token_ids(
        substituted,
        torch.from_numpy(padded_logits).long(),
        torch.from_numpy(padded_target).long(),
    )

    positions = draft_positions_from_padded_indices(padded_logits, padded_target)
    index = plan_drafts_from_async_source(positions, host, cur, pre, source_len)
    assert index is not None
    host_values = torch.from_numpy(host[np.clip(positions, 0, n - 1)])
    got = gather_drafts_from_async_source(
        next_tokens, host_values, torch.from_numpy(index).long(), input_ids.dtype
    )
    assert got.dtype == want.dtype
    assert torch.equal(got, want)
    # No shape of the new program depends on the token bucket.
    assert index.shape == (pad_len,) and host_values.shape == (pad_len,)


def test_identity_substitution():
    """Fast path 1: every row substituted from the source's first rows."""
    n, source_len = 32, 64
    rng = np.random.default_rng(0)
    host = np.zeros(n, dtype=np.int32)
    next_tokens = torch.from_numpy(rng.integers(1, 99, source_len)).to(torch.int32)
    num_draft = np.array([3] * 8)
    padded_logits, padded_target = _spec_indices(num_draft, num_draft + 1, 32)
    want = extract_draft_token_ids(
        next_tokens[:n].clone(),
        torch.from_numpy(padded_logits).long(),
        torch.from_numpy(padded_target).long(),
    )
    positions = draft_positions_from_padded_indices(padded_logits, padded_target)
    ar = np.arange(n, dtype=np.int32)
    index = plan_drafts_from_async_source(positions, host, ar, ar, source_len)
    got = gather_drafts_from_async_source(
        next_tokens,
        torch.from_numpy(host[positions]),
        torch.from_numpy(index).long(),
        torch.int32,
    )
    assert torch.equal(got, want)


def test_repeated_rows_fall_back():
    host = np.zeros(8, dtype=np.int32)
    positions = np.array([1, 2], dtype=np.int32)
    cur = np.array([1, 1], dtype=np.int32)
    pre = np.array([0, 1], dtype=np.int32)
    assert plan_drafts_from_async_source(positions, host, cur, pre, 4) is None


def test_positions_clamp_like_device_gather():
    logits = np.array([5], dtype=np.int32)
    target = np.array([0], dtype=np.int32)
    # target + 1 is out of range for a one-row bucket: clamps to the last row.
    assert draft_positions_from_padded_indices(logits, target).tolist() == [5]
