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
"""Drafter / spec-glue cuts on CPU, bitwise against the flag off, each with a
fault control:

- TPU_SPEC_SUBTRACT_REJECTED_ONEHOT: the async rejected-count subtraction.
- TPU_DRAFT_KV_WRITE_PAGE_IN_BOUNDS: the draft KV write's per-token pages and
  the whole written cache (`cp_draft_attention.write_kv`, interpret mode).
(TPU_DSPARK_MARKOV_KERNEL_LANES: tests/sampdraft/test_markov_lanes_fault.py.)
"""

import numpy as np
import pytest
import torch

from vllm_torchtpu import envs
from vllm_torchtpu.runner import tpu_runner_async_output as ao

# --- TPU_SPEC_SUBTRACT_REJECTED_ONEHOT --------------------------------------


def _subtract_inputs(num_reqs, num_tokens, sources, seed=0):
    g = torch.Generator().manual_seed(seed)
    seq_lens = torch.randint(100, 10_000, (num_reqs,), generator=g, dtype=torch.int32)
    positions = torch.randint(0, 10_000, (num_tokens,), generator=g, dtype=torch.int64)
    num_rejected = torch.randint(0, 8, (sources,), generator=g, dtype=torch.int32)
    seq_idx = torch.randint(-1, sources, (num_reqs,), generator=g, dtype=torch.int32)
    pos_idx = torch.randint(-1, sources, (num_tokens,), generator=g, dtype=torch.int32)
    return seq_lens, positions, num_rejected, seq_idx, pos_idx


@pytest.mark.parametrize(
    "num_reqs,num_tokens,sources", [(16, 96, 16), (32, 160, 32), (24, 192, 32), (4, 8, 4)]
)
def test_subtract_onehot_bitwise(monkeypatch, num_reqs, num_tokens, sources):
    args = _subtract_inputs(num_reqs, num_tokens, sources, seed=num_tokens)
    monkeypatch.setattr(envs, "TPU_SPEC_SUBTRACT_REJECTED_ONEHOT", False, raising=False)
    want = ao.subtract_num_rejected_tokens(*args)
    monkeypatch.setattr(envs, "TPU_SPEC_SUBTRACT_REJECTED_ONEHOT", True, raising=False)
    got = ao.subtract_num_rejected_tokens(*args)
    for a, b in zip(got, want):
        assert a.dtype == b.dtype and torch.equal(a, b)


def test_subtract_onehot_fault_control():
    """A lookup off by one source is caught by the same comparison."""
    seq_lens, positions, num_rejected, seq_idx, pos_idx = _subtract_inputs(32, 160, 32)
    want = torch.where(pos_idx >= 0, num_rejected[pos_idx.clamp(min=0)], 0)
    assert torch.equal(ao._onehot_lookup(num_rejected, pos_idx), want)
    shifted = torch.roll(num_rejected, 1)
    assert not torch.equal(ao._onehot_lookup(shifted, pos_idx), want)


@pytest.mark.parametrize("buckets", [(96, 160, 192), (8, 24, 40)])
def test_subtract_onehot_keeps_placeholders(monkeypatch, buckets):
    from tests.utils.placeholder_signature import assert_flag_keeps_placeholders

    # Only the token dim follows the bucket; the request dims stay fixed.
    reqs = 8 * max(buckets) // 8 // 8

    def make_args(t):
        return _subtract_inputs(reqs, t, reqs, seed=t)

    assert_flag_keeps_placeholders(
        ao.subtract_num_rejected_tokens,
        make_args,
        flag="TPU_SPEC_SUBTRACT_REJECTED_ONEHOT",
        monkeypatch=monkeypatch,
        num_tokens=buckets,
    )


# --- TPU_DRAFT_KV_WRITE_PAGE_IN_BOUNDS --------------------------------------

jnp = pytest.importorskip("jax.numpy")
from vllm_torchtpu.layers.adapter import cp_draft_attention as cda  # noqa: E402

PAGE = 128
HEAD_DIM = 128


def _cache(pages, heads, dtype):
    packing = 4 // jnp.dtype(dtype).itemsize
    words = -(-2 * heads // packing)
    return jnp.zeros((pages, PAGE, words, packing, HEAD_DIM), dtype)


def _write_inputs(dcp, q_len, ctx, seed):
    rng = np.random.default_rng(seed)
    ctx = np.asarray(ctx, np.int32)
    q_len = np.asarray(q_len, np.int32)
    total = ctx + q_len
    reqs = len(q_len)
    logical = -(-int(total.max()) // (PAGE * dcp)) + 1
    perm = rng.permutation(reqs * logical + 1)[: reqs * logical]
    tables = jnp.asarray(perm, jnp.int32)
    cu = jnp.asarray(np.concatenate([[0], np.cumsum(q_len)]), jnp.int32)
    num_tokens = int(q_len.sum()) + 5  # padding tokens past the last request
    key = jnp.asarray(rng.standard_normal((num_tokens, 1, HEAD_DIM)), jnp.bfloat16)
    value = jnp.asarray(rng.standard_normal((num_tokens, 1, HEAD_DIM)), jnp.bfloat16)
    cache = _cache(reqs * logical + 1, dcp // 2, jnp.float8_e4m3fn)
    return cache, key, value, jnp.asarray(total), tables, cu


@pytest.mark.parametrize(
    "dcp,q_len,ctx",
    [
        (2, [8] * 4, [300, 7000, 127, 256]),  # c4 T32-ish, a block edge
        (2, [8] * 20, list(range(1000, 61000, 3000))),  # c32 T160
        (8, [8, 9, 300], [500, 0, 129]),
    ],
)
def test_page_in_bounds_write_bitwise(monkeypatch, dcp, q_len, ctx):
    cache, key, value, total, tables, cu = _write_inputs(dcp, q_len, ctx, seed=dcp)
    for rank in range(dcp):
        kw = dict(dcp=dcp, head_ranks=2, rank=jnp.int32(rank), k_scale=0.7,
                  v_scale=0.3, interpret=True)
        monkeypatch.setattr(envs, "TPU_DRAFT_KV_WRITE_PAGE_IN_BOUNDS", False, raising=False)
        want = cda.write_kv(cache, key, value, total, tables, cu, **kw)
        monkeypatch.setattr(envs, "TPU_DRAFT_KV_WRITE_PAGE_IN_BOUNDS", True, raising=False)
        got = cda.write_kv(cache, key, value, total, tables, cu, **kw)
        np.testing.assert_array_equal(
            np.asarray(got.astype(jnp.float32)), np.asarray(want.astype(jnp.float32))
        )


def test_page_in_bounds_pages_and_fault_control(monkeypatch):
    rng = np.random.default_rng(0)
    tables = jnp.asarray(rng.integers(0, 1000, (6, 40)), jnp.int32)
    seq = jnp.asarray(rng.integers(0, 6, 200), jnp.int32)
    col = jnp.asarray(rng.integers(0, 40, 200), jnp.int32)
    monkeypatch.setattr(envs, "TPU_DRAFT_KV_WRITE_PAGE_IN_BOUNDS", False, raising=False)
    want = np.asarray(cda._token_pages(tables, seq, col))
    monkeypatch.setattr(envs, "TPU_DRAFT_KV_WRITE_PAGE_IN_BOUNDS", True, raising=False)
    got = np.asarray(cda._token_pages(tables, seq, col))
    np.testing.assert_array_equal(got, want)
    # Fault control: a row-major index off by one column is caught.
    bad = np.asarray(tables.reshape(-1)[seq * 40 + jnp.minimum(col + 1, 39)])
    assert not np.array_equal(bad, want)
