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
"""The SparseCore compaction of DSA verify windows' selected KV groups: the
verify attention over the compact pages against the attention over the
caches."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.sparse_core.support import get_sparse_core_info
from vllm_torchtpu.models.hy_v4_flash.kernels import dsa_compact_sc, mla

pytestmark = pytest.mark.tpu_test

PAGE = 512
GPP = PAGE // 4
PPS = 8
SLOTS = 8
Q = 6
HEADS = 4
BUDGET = 511
# The MLA kernel reads the selection words as 128-lane tiles; a request's
# pages cover the first PPS * PAGE // 128 of them. The chat profile serves
# three tiles (`WIDE`), whose words past the pages stay zero here.
WIDTH = 128
WIDE = 3 * WIDTH
TOKENS = 64
MAX_PAGES = 24
# A decode, three verify windows (one across a page edge, one whose first
# query starts a group, one short of the budget), then a prefill chunk.
REQUESTS = [(900, 1), (3500, Q), (2053, Q), (1201, Q), (700, 20)]
DISTRIBUTION = [1, 4, 5]


class _Batch:
    def __init__(self, seed, width=WIDTH):
        rng = np.random.default_rng(seed)
        self.rng = rng
        self.seq = np.zeros(SLOTS, np.int32)
        self.starts = np.zeros(SLOTS + 1, np.int32)
        for i, (kv, q) in enumerate(REQUESTS):
            self.seq[i] = kv
            self.starts[i + 1] = self.starts[i] + q
        self.starts[len(REQUESTS) + 1 :] = self.starts[len(REQUESTS)]
        pages = SLOTS * PPS + 1
        self.tables = rng.permutation(pages)[: SLOTS * PPS].reshape(SLOTS, PPS)
        # Valid FP8 bytes (below the 0x7F NaN pattern).
        self.nope = rng.integers(0, 120, (pages, PAGE, 4, 128), dtype=np.uint8)
        self.rope = rng.integers(0, 120, (pages, GPP, 4, 128), dtype=np.uint8)
        self.rope[..., 64:] = 0
        bits = np.zeros((TOKENS, 1, width), np.uint32)
        for i, (kv, q) in enumerate(REQUESTS):
            shared = rng.choice(kv // 4, size=min(300, (kv - q) // 4), replace=False)
            for j in range(q):
                t, pos = self.starts[i] + j, kv - q + j
                rest = rng.choice(pos // 4, size=min(BUDGET, pos // 4), replace=False)
                chosen = np.unique(np.concatenate([shared[shared < pos // 4], rest]))
                chosen = set(chosen[rng.permutation(len(chosen))][:BUDGET].tolist())
                chosen.add(pos // 4)
                for c in chosen:
                    bits[t, 0, c // 32] |= np.uint32(1 << (c % 32))
        self.words = jnp.asarray(bits.view(np.int32))
        self.meta = [
            jnp.asarray(self.seq),
            jnp.asarray(self.tables.reshape(-1).astype(np.int32)),
            jnp.asarray(self.starts),
            jnp.asarray(DISTRIBUTION, jnp.int32),
        ]


def _attention(batch, stages):
    rng = np.random.default_rng(7)
    q_nope = jnp.asarray(rng.standard_normal((TOKENS, HEADS, 512)) * 0.05, jnp.bfloat16)
    q_pe = jnp.asarray(rng.standard_normal((TOKENS, HEADS, 64)) * 0.05, jnp.bfloat16)
    sinks = jnp.asarray(rng.standard_normal((HEADS, 3)), jnp.float32)

    def attend(nope, rope, words, seq_lens, tables, starts, distribution):
        compact_verify = None
        if stages:
            compact_verify = functools.partial(
                dsa_compact_sc.attend_compacted,
                words=words,
                seq_lens=seq_lens,
                block_tables=tables,
                query_start_loc=starts,
                distribution=distribution,
                cache_nope=nope,
                cache_rope=rope,
                verify_q_len=Q,
                bkv=PAGE,
                stage_pages=MAX_PAGES,
                stages=stages,
                sc_info=get_sparse_core_info(),
            )
        return mla.hy4_flash_mla(
            q_nope,
            q_pe,
            nope,
            rope,
            seq_lens,
            tables,
            starts,
            distribution,
            sinks,
            jnp.asarray([1], jnp.int32),
            words,
            window=None,
            sm_scale=0.0625,
            decode_bkv=PAGE,
            prefill_bkv=PAGE,
            verify_bq=8,
            compact_verify=compact_verify,
        )

    out = jax.jit(attend)(
        jnp.asarray(batch.nope), jnp.asarray(batch.rope), batch.words, *batch.meta
    )
    return np.asarray(out, np.float32)


@pytest.mark.parametrize(
    "forced,stages,split,width",
    [
        (True, 1, False, WIDTH),
        (True, 2, False, WIDTH),
        (True, 2, True, WIDTH),
        (False, 1, False, WIDTH),
        (False, 2, False, WIDTH),
        (True, 2, False, WIDE),
    ],
    ids=[
        "one",
        "two-in-one-run",
        "two-runs",
        "one-gated-off",
        "two-gated-off",
        "two-in-one-run-three-tiles",
    ],
)
def test_verify_attention_over_compact_pages_matches_the_caches(
    forced, stages, split, width, monkeypatch
):
    if forced:
        monkeypatch.setattr(dsa_compact_sc, "_FIXED_BLOCKS", -(10**6))
    if split:
        monkeypatch.setattr(dsa_compact_sc, "_RUN_BLOCKS", -(10**3))
    # Unless forced, these contexts are too short for the compaction to pay.
    batch = _Batch(1, width)
    want = _attention(batch, 0)
    got = _attention(batch, stages)
    verify = slice(batch.starts[DISTRIBUTION[0]], batch.starts[DISTRIBUTION[1]])
    rest = np.ones(TOKENS, bool)
    rest[verify] = False
    np.testing.assert_array_equal(got[rest], want[rest])
    if forced:
        a, b = got[verify], want[verify]
        assert np.linalg.norm(a - b) / np.linalg.norm(b) < 2e-3
        np.testing.assert_allclose(a, b, rtol=2e-2, atol=2e-2 * np.abs(b).max())
    else:
        np.testing.assert_array_equal(got[verify], want[verify])
