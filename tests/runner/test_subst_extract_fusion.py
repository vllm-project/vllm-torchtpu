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
"""TPU_SPEC_SUBST_EXTRACT_FUSION: the fused program gives the eager token
substitution + extract_draft_token_ids values bit for bit, and the fused
path is taken exactly when the substitution writes an in-order prefix of the
rows from the source's first rows."""

import types

import numpy as np
import pytest
import torch

from vllm_torchtpu.runner.tpu_runner import TPUModelRunner
from vllm_torchtpu.runner.tpu_runner_async_output import (
    _substitute_and_extract_drafts,
    extract_draft_token_ids,
)


@pytest.mark.parametrize("num_reqs,k,src_reqs", [(1, 7, 4), (3, 7, 4), (4, 7, 4), (6, 7, 16)])
@pytest.mark.parametrize("ids_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("pad_rows", [0, 24])
def test_fused_matches_eager(num_reqs, k, src_reqs, ids_dtype, pad_rows):
    """Every row substituted (fast path 1) or the first m rows with the
    rest kept (the scatter path's result), then the gather."""
    gen = torch.Generator().manual_seed(num_reqs)
    m = num_reqs * (k + 1)
    n = m + pad_rows
    src = torch.randint(0, 200000, (src_reqs * (k + 1),), generator=gen, dtype=torch.int64)
    if src.numel() < n:
        pytest.skip("source shorter than the token bucket")
    input_ids = torch.randint(0, 200000, (n,), generator=gen, dtype=ids_dtype)
    logits_idx = torch.arange(n, dtype=torch.int32)
    seg = torch.arange(num_reqs, dtype=torch.int32).repeat_interleave(k)
    target = torch.arange(num_reqs * k, dtype=torch.int32) + seg
    ref_ids = input_ids.clone()
    ref_ids[:m] = src[:m].to(ids_dtype)
    ref_drafts = extract_draft_token_ids(ref_ids, logits_idx, target)
    prefix_len = torch.tensor(m, dtype=torch.int32)
    ids, drafts = _substitute_and_extract_drafts(
        src, input_ids, prefix_len, logits_idx, target
    )
    assert ids.dtype == ref_ids.dtype and torch.equal(ids, ref_ids)
    assert drafts.dtype == ref_drafts.dtype and torch.equal(drafts, ref_drafts)


def _runner(src):
    return types.SimpleNamespace(
        _fast_token_substitution=True,
        _pre_async_results=types.SimpleNamespace(next_tokens_tpu=src),
        _upload_unless_unchanged=lambda slot, host: host,
    )


def test_prefix_source_only_on_in_order_prefixes():
    fn = TPUModelRunner._prefix_substitution_source
    src = torch.zeros(32, dtype=torch.int32)
    ids = torch.zeros(16, dtype=torch.int32)
    a = np.arange(16, dtype=np.int32)
    got, m = fn(_runner(src), ids, a, a)
    assert got is src and int(m) == 16
    got, m = fn(_runner(src), ids, a[:8], a[:8])  # the first 8 rows
    assert got is src and int(m) == 8
    assert fn(_runner(src), ids, a[1:9], a[1:9]) is None  # not a prefix
    assert fn(_runner(src), ids, a[:8], a[1:9]) is None  # other source rows
    b = a.copy(); b[[0, 1]] = b[[1, 0]]
    assert fn(_runner(src), ids, b, a) is None  # reordered rows
    assert fn(_runner(src), ids, a, b) is None
    assert fn(_runner(torch.zeros(8, dtype=torch.int32)), ids, a, a) is None  # short source
    r = _runner(src); r._fast_token_substitution = False
    assert fn(r, ids, a, a) is None
    r = _runner(None)
    assert fn(r, ids, a, a) is None
