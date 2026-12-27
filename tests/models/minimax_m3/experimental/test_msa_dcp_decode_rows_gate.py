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
"""`candidates_dcp(decode_rows=...)` on CPU (interpret mode): a step with more
tokens than ``max_num_seqs`` decode requests but at most ``max_num_seqs *
_SMALL_TILE_Q`` takes the per-class (prefill) form instead of the conditional
one, with the same packed candidates bit for bit, with and without a large
request."""

import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.models.minimax_m3.experimental.kernels import msa_dcp, msa_fp4, msa_indexer
from vllm_torchtpu.models.minimax_m3.experimental import plan as model_plan

_DECODE_ROWS = 8


def test_is_prefill_step_decode_rows():
    assert not msa_indexer.is_prefill_step(2048, 32)
    assert msa_indexer.is_prefill_step(2048, 32, _DECODE_ROWS)
    assert not msa_indexer.is_prefill_step(256, 32, _DECODE_ROWS)
    assert msa_indexer.is_prefill_step(288, 32, _DECODE_ROWS)
    # Never later than without it.
    assert not msa_indexer.is_prefill_step(2048, 32, 1000)


@pytest.mark.parametrize("slots", [0, 6])
@pytest.mark.parametrize(
    "dcp,q_lens",
    [
        (2, [200, 8, 8, 8]),  # a large request (> block_q rows)
        (2, [100, 20, 8, 8]),  # none
        (2, [40, 20, 8, 8]),  # none, and no room for one (max_large 0)
        (4, [100, 8, 8, 8]),  # two folded heads: 200 rows, large
        (4, [40, 20, 8, 8]),  # none
    ],
)
def test_decode_rows_gate_matches_conditional(monkeypatch, dcp, q_lens, slots):
    """`slots`: dcp_candidates_slots, the conditional form's
    pick (`decode_candidates_packed` when > 0, as served)."""
    model_plan.pin_value("dcp_candidates_slots", str(slots), monkeypatch)
    picks = []
    slot_picks = msa_dcp.decode_candidates_packed
    monkeypatch.setattr(
        msa_dcp,
        "decode_candidates_packed",
        lambda *a, **kw: picks.append(1) or slot_picks(*a, **kw),
    )
    page, d, topk = 128, 128, 16
    rng = np.random.default_rng(dcp + q_lens[0])
    q_lens = np.array(q_lens)
    ctx = np.array([5000, 9000, 700, 3000])
    reqs, g = len(q_lens), dcp // 2
    t = int(q_lens.sum())
    max_seqs = reqs + 1
    # The conditional form without decode_rows, the per-class one with it.
    assert not msa_indexer.is_prefill_step(g * t, max_seqs)
    assert msa_indexer.is_prefill_step(g * t, max_seqs, g * _DECODE_ROWS)
    seq_lens = ctx + q_lens
    logical = -(-seq_lens // (dcp * page))
    pps = int(logical.max()) + 1
    num_pages = int(logical.sum()) + 2
    tables = np.zeros((max_seqs, pps), np.int32)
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
    kv = jnp.asarray(
        rng.integers(0, 256, (num_pages, page // 8, 4, 2 * g * d), np.uint8)
    )
    nib = rng.integers(0, 16, (num_pages, page, d), np.uint8)
    scale = rng.uniform(0.05, 0.2, (num_pages, page)).astype(np.float32)
    idx = msa_fp4.pack_rows(jnp.asarray(nib), jnp.asarray(scale))
    sc = jnp.asarray(
        rng.uniform(0.02, 0.1, (num_pages, msa_fp4.SCALE_ROWS, page)), jnp.float32
    )
    iq = jnp.asarray(rng.standard_normal((t, g, d)), jnp.bfloat16)
    k = jnp.asarray(rng.standard_normal((t, g, d)), jnp.bfloat16)
    ik = jnp.asarray(rng.standard_normal((t, d)), jnp.bfloat16)
    meta = [jnp.asarray(x) for x in (sl, tables.reshape(-1), cu, dist)]
    outs = []
    for decode_rows in (None, _DECODE_ROWS):
        out = msa_dcp.msa_write_and_candidates_dcp(
            k, k, iq, ik, kv, idx, *meta, topk=topk, init_blocks=1, local_blocks=1,
            rank=1, dcp=dcp, scale_cache=sc, interpret=True, decode_rows=decode_rows,
        )  # fmt: skip
        outs.append(np.asarray(out[-1]))
    assert len(picks) == (1 if slots else 0)
    assert outs[0].shape == (t, g * 2 * topk)
    np.testing.assert_array_equal(outs[1].view(np.uint32), outs[0].view(np.uint32))
