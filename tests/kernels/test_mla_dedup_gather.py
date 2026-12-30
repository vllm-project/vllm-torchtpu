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
"""`native_sc_dedup`: the de-dup plan maps every live entry to the Spmem row of
its union row, which holds its physical row, and the de-dup gather writes
every live stream's rows exactly as the skip-dead gather and XLA's gather do:
groups that share most rows, big groups (union past the cap, held in both
Spmem buffers), groups past twice the cap (gathered from HBM), each next to
every other kind, and short and empty rows."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.mla.sparse import native_sc_dedup as dd
from vllm_torchtpu.kernels.mla.sparse import native_sc_gather as G

TOKENS, TOPK, CHUNK = 512, 2048, 256
PAGES, PAGE = 2048, 256


def _require_tpu():
    if jax.devices()[0].platform != "tpu":
        pytest.skip("the de-dup gather requires a TPU SparseCore")


def _rows(rng, pools):
    """Stream-marked rows: 16-token group g draws from a pool of
    `pools[g % len(pools)]` rows (big or overflowing when large), kv lens
    from 0 to TOPK, pad lanes pointing anywhere."""
    kv = rng.integers(0, TOPK + 1, TOKENS)
    kv[::37] = 0
    kv[5] = 1
    kv[6] = TOPK
    rows = rng.integers(0, PAGES * PAGE, (TOKENS, TOPK))
    for g in range(TOKENS // dd.GROUP_TOKENS):
        pool = pools[g % len(pools)]
        cand = rng.choice(PAGES * PAGE, pool, replace=False)
        for t in range(g * 16, g * 16 + 16):
            n = min(kv[t], pool)
            kv[t] = n
            rows[t, :n] = rng.permutation(cand)[:n]
    stream = np.arange(TOPK) // 16 * 16
    rows = np.where(stream[None, :] >= kv[:, None], G.DEAD_STREAM, rows)
    return rows.astype(np.int32), kv.astype(np.int32)


@pytest.mark.tpu_test
@pytest.mark.parametrize(
    "pools",
    [(1500,), (3000,), (5000,), (9000,), (3000, 5000, 9000, 1500, 5000, 5000)],
)
def test_plan_and_gather_match_skip_dead(pools):
    _require_tpu()
    rng = np.random.default_rng(sum(pools))
    rows, kv = _rows(rng, pools)
    entries, union, meta = jax.block_until_ready(
        dd.prepare_dedup_plan(
            jnp.asarray(rows.reshape(-1)),
            jnp.asarray(kv),
            topk=TOPK,
            num_rows=PAGES * PAGE,
        )
    )
    entries = np.asarray(entries).reshape(TOKENS, TOPK)
    union, meta = np.asarray(union), np.asarray(meta)
    rows_per_group = 2 * dd.DEDUP_CAP
    per_sub = rows_per_group // 16
    live = np.arange(TOPK)[None, :] < kv[:, None]
    for g in range(TOKENS // 16):
        q = slice(g * 16, g * 16 + 16)
        size = meta[g * 16]
        assert (meta[g * 16 : g * 16 + 16] == size).all()
        if size == dd.OVERFLOW:  # gathered from its rows, which it keeps
            assert np.unique(rows[q][live[q]]).size > rows_per_group
            np.testing.assert_array_equal(entries[q], rows[q])
            continue
        # Subcore k's union piece, its streams in order, is exactly its rows of
        # the group's Spmem layout: the pieces back to back index by entry.
        spm = union[g * rows_per_group : (g + 1) * rows_per_group]
        assert size >= np.unique(rows[q][live[q]]).size
        ent = entries[q][live[q]]
        k, rest = ent // per_sub, ent % per_sub
        pos = (rest // 16 * 16 + k) * 16 + rest % 16  # undo `spmem_offset`
        np.testing.assert_array_equal(
            dd.spmem_offset(pos.astype(np.int32), per_sub), ent
        )
        assert (pos < size).all()
        np.testing.assert_array_equal(spm[ent], rows[q][live[q]])
        dead = rows[q] == G.DEAD_STREAM
        np.testing.assert_array_equal(entries[q][dead], rows[q][dead])

    nope = jnp.asarray(rng.integers(0, 2**32, (PAGES, PAGE, 128), dtype=np.uint32))
    rope = jnp.asarray(rng.integers(0, 2**32, (PAGES, PAGE // 8, 128), dtype=np.uint32))
    for c in range(TOKENS // CHUNK):
        want = G.dsa_gather_native_sc(
            nope,
            rope,
            jnp.asarray(rows[c * CHUNK : (c + 1) * CHUNK]),
            out_size=CHUNK * TOPK,
            atoms_per_batch=16,
            linear_indices=True,
            in_buffers=4,
            skip_dead=True,
            rotate_deal=True,
            packed_rope=True,
            packed_out=True,
        )
        got = dd.dsa_gather_dedup_sc(
            nope,
            rope,
            jnp.asarray(entries.reshape(-1)),
            jnp.asarray(union),
            jnp.asarray(meta),
            chunk=c,
            chunk_tokens=CHUNK,
            topk=TOPK,
        )
        # Live slots only: pad lanes of a live stream and dead streams' tokens
        # inside a live atom hold whatever each gather last read (masked by the
        # attention as past kv_len).
        slot_live = live[c * CHUNK : (c + 1) * CHUNK].reshape(-1)
        np.testing.assert_array_equal(
            np.asarray(got[0])[slot_live], np.asarray(want[0])[slot_live]
        )
        atom_live = slot_live.reshape(-1, G.OCCURRENCES_PER_ATOM).all(1)

        def rope_rows(r):
            return np.asarray(r).reshape(-1, G.PACKED_OUT_ROWS, 128)

        np.testing.assert_array_equal(
            rope_rows(got[1])[atom_live], rope_rows(want[1])[atom_live]
        )


def test_dedup_supported_bounds():
    # The served geometry, and the limits that send a call to the skip-dead
    # gather instead of failing at trace time.
    rows = 10911 * 256
    assert dd.dedup_supported(4096, TOPK, CHUNK, dd.DEDUP_CAP, rows)
    assert dd.dedup_supported(16384, TOPK, CHUNK, dd.DEDUP_CAP, rows)
    assert not dd.dedup_supported(4096, TOPK, 512, dd.DEDUP_CAP, rows)
    assert not dd.dedup_supported(4096, TOPK, CHUNK, dd.DEDUP_CAP, 1 << 28)
    assert not dd.dedup_supported(4096 + 16, TOPK, CHUNK, dd.DEDUP_CAP, rows)
    assert not dd.dedup_supported(4096, 2 * TOPK, CHUNK, dd.DEDUP_CAP, rows)
