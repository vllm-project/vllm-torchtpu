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
"""`candidates_dcp(scheduling_group_id=...)` on CPU (interpret mode): the
large tile class's scoring and picks carry the XLA scheduling group, and the
packed candidates are the same bits as without it."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp, msa_fp4

_PAGE, _D, _TOPK = 128, 128, 16


def _step(dcp, q_lens, seed=0):
    rng = np.random.default_rng(seed)
    q_lens = np.array(q_lens)
    ctx = np.array([5000, 9000, 700, 3000])[: len(q_lens)]
    reqs, g = len(q_lens), dcp // 2
    t = int(q_lens.sum())
    max_seqs = reqs + 1
    seq_lens = ctx + q_lens
    logical = -(-seq_lens // (dcp * _PAGE))
    num_pages = int(logical.sum()) + 2
    tables = np.zeros((max_seqs, int(logical.max()) + 1), np.int32)
    perm = rng.permutation(np.arange(1, num_pages))
    at = 0
    for j in range(reqs):
        tables[j, : logical[j]] = perm[at : at + logical[j]]
        at += logical[j]
    sl = np.zeros(max_seqs, np.int32)
    sl[:reqs] = seq_lens
    cu = np.full(max_seqs + 1, t, np.int32)
    cu[: reqs + 1] = np.concatenate([[0], np.cumsum(q_lens)])
    dist = np.array([0, 0, reqs], np.int32)
    nib = rng.integers(0, 16, (num_pages, _PAGE, _D), np.uint8)
    scale = rng.uniform(0.05, 0.2, (num_pages, _PAGE)).astype(np.float32)
    idx = msa_fp4.pack_rows(jnp.asarray(nib), jnp.asarray(scale))
    sc = jnp.asarray(
        rng.uniform(0.02, 0.1, (num_pages, msa_fp4.SCALE_ROWS, _PAGE)), jnp.float32
    )
    iq = jnp.asarray(rng.standard_normal((t, g, _D)), jnp.bfloat16)
    meta = [jnp.asarray(x) for x in (sl, tables.reshape(-1), cu, dist)]
    return iq, idx, meta, sc


def _candidates(dcp, group):
    return functools.partial(
        msa_dcp.candidates_dcp,
        block_size=_PAGE, topk=_TOPK, init_blocks=1, local_blocks=1, rank=1,
        dcp=dcp, interpret=True, decode_rows=8, scheduling_group_id=group,
    )  # fmt: skip


@pytest.mark.parametrize("dcp", [2, 4])
def test_group_keeps_the_candidates(dcp):
    iq, idx, meta, sc = _step(dcp, [200, 8, 8, 8])  # a large request
    outs = [
        np.asarray(_candidates(dcp, group)(iq, idx, *meta, scale_cache=sc))
        for group in (None, 3)
    ]
    assert outs[0].shape == (iq.shape[0], iq.shape[1] * 2 * _TOPK)
    np.testing.assert_array_equal(outs[1].view(np.uint32), outs[0].view(np.uint32))


def test_group_reaches_the_lowered_hlo():
    iq, idx, meta, sc = _step(2, [200, 8, 8, 8])
    texts = [
        jax.jit(functools.partial(_candidates(2, group), scale_cache=sc))
        .lower(iq, idx, *meta)
        .as_text()
        for group in (None, 3)
    ]
    assert "_scheduling_group_id" not in texts[0]
    assert '_scheduling_group_id = "3"' in texts[1]


def test_group_is_ignored_below_the_prefill_bound():
    iq, idx, meta, sc = _step(2, [8, 8, 8, 8])  # 32 rows: a decode-sized step
    outs = [
        np.asarray(_candidates(2, group)(iq, idx, *meta, scale_cache=sc))
        for group in (None, 3)
    ]
    np.testing.assert_array_equal(outs[1].view(np.uint32), outs[0].view(np.uint32))


def test_group_with_the_prefill_slot_lever(monkeypatch):
    """TPU_MINIMAX_M3_PREFILL_CANDIDATES_SLOTS routes the transposed class
    picks to `prefill_slot_candidates`, which takes none of the
    `local_candidates`-only options `_class_candidates` passes."""
    iq, idx, meta, sc = _step(2, [200, 8, 8, 8])
    ref = np.asarray(_candidates(2, None)(iq, idx, *meta, scale_cache=sc))
    calls = []
    slot = msa_dcp.prefill_slot_candidates

    def spy(*args, **kwargs):
        calls.append(kwargs)
        return slot(*args, **kwargs)

    monkeypatch.setattr(msa_dcp, "prefill_slot_candidates", spy)
    monkeypatch.setenv("TPU_MINIMAX_M3_PREFILL_CANDIDATES_SLOTS", "6")
    for group in (None, 3):
        out = np.asarray(_candidates(2, group)(iq, idx, *meta, scale_cache=sc))
        np.testing.assert_array_equal(out.view(np.uint32), ref.view(np.uint32))
    assert calls and not any("block_rows" in c or "scores_in_hbm" in c for c in calls)
