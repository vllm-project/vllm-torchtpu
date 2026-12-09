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
"""TPU_MINIMAX_M3_INDEXER_PREFILL_GLUE levers on CPU (interpret mode): a
prefill step's packed candidates equal the levers-off ones bit for bit."""

import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp, msa_dcp_heads, msa_fp4


@pytest.mark.parametrize("spec", ["f32fold", "wide+peel", "f32fold+wide+peel"])
def test_prefill_glue_keeps_the_candidates(monkeypatch, spec):
    page, d, topk, dcp = 128, 128, 16, 4
    rng = np.random.default_rng(7)
    q_lens = np.array([300, 9, 140, 3, 200])
    # Contexts whose rank widths end inside a 32-column group, at a group
    # edge, past a whole 128-column chunk and within one chunk.
    ctx = np.array([5000, 9000, 70000, 3000, 40000])
    reqs, g = len(q_lens), dcp // 2
    t = int(q_lens.sum())
    seq_lens = ctx + q_lens
    logical = -(-seq_lens // (dcp * page))
    max_seqs = reqs + 1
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
    nib = rng.integers(0, 16, (num_pages, page, d), np.uint8)
    scale = rng.uniform(0.05, 0.2, (num_pages, page)).astype(np.float32)
    idx = msa_fp4.pack_rows(jnp.asarray(nib), jnp.asarray(scale))
    sc = jnp.asarray(
        rng.uniform(0.02, 0.1, (num_pages, msa_fp4.SCALE_ROWS, page)), jnp.float32
    )
    iq = jnp.asarray(rng.standard_normal((t, g, d)), jnp.bfloat16)
    meta = [jnp.asarray(x) for x in (sl, tables.reshape(-1), cu, dist)]
    outs = []
    for glue in ("", spec):
        monkeypatch.setenv("TPU_MINIMAX_M3_INDEXER_PREFILL_GLUE", glue)
        out = msa_dcp.candidates_dcp(
            iq, idx, *meta, block_size=page, topk=topk, init_blocks=1,
            local_blocks=1, rank=1, dcp=dcp, scale_cache=sc, interpret=True,
        )  # fmt: skip
        outs.append(np.asarray(out))
    assert outs[0].shape == (t, g * 2 * topk)
    np.testing.assert_array_equal(outs[1].view(np.uint32), outs[0].view(np.uint32))


@pytest.mark.parametrize("t", [256, 384])
def test_merge_candidates_lanes_matches(t):
    """Lever "lanes": the token-minor merge equals `merge_head_candidates`."""
    dcp, topk = 8, 16
    rng = np.random.default_rng(3)
    # Few distinct scores (ties across ranks), -inf misses, disjoint blocks.
    scores = rng.integers(0, 6, (dcp, t, topk)).astype(np.float32)
    scores[rng.random((dcp, t, topk)) < 0.1] = -np.inf
    blocks = (
        rng.permutation(8192)[: topk * t].reshape(t, topk)[None] * dcp
        + np.arange(dcp)[:, None, None]
    ).astype(np.float32)
    packed = jnp.asarray(np.concatenate([scores, blocks], axis=-1))
    want = msa_dcp.merge_head_candidates(packed, topk, interpret=True)[:, 0]
    got = msa_dcp.merge_candidates_lanes(
        packed.transpose(0, 2, 1), topk, interpret=True
    ).T
    np.testing.assert_array_equal(np.asarray(got), np.asarray(want))


@pytest.mark.parametrize("t, replicas", [(512, 2), (512, 4), (510, 4)])
def test_selection_send_lanes_is_the_transposed_send(t, replicas):
    """Lever "lanes": the all-to-all operand is `selection_send`'s, token-minor
    (token split, a repeat per replica, and the unsplit case)."""
    dcp, topk = 8, 16
    rng = np.random.default_rng(t + replicas)
    cand = jnp.asarray(
        rng.standard_normal((t, dcp // replicas * 2 * topk)), jnp.float32
    )
    kw = dict(dcp=dcp, replicas=replicas, topk=topk)
    want = msa_dcp_heads.selection_send(cand, **kw)
    got = msa_dcp_heads.selection_send_lanes(cand, **kw)
    np.testing.assert_array_equal(np.asarray(got), np.asarray(want).transpose(0, 2, 1))
