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
"""Kernel v3's decode tiles copy only the block-table runs their work items
read (`msa_indexer._kernel_v3_table_runs`): block scores match a NumPy
reference for int32 and packed tables, with the last request's run at the
table's end, beside prefill tiles in the same step, and with rows that are
not a whole number of groups, which scalar-prefetch the whole table instead
(Pallas interpret mode)."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.models.minimax_m3.experimental import plan as model_plan
from vllm_torchtpu.models.minimax_m3.experimental.kernels import (
    msa,
    msa_fp4,
    msa_indexer,
)
from vllm_torchtpu.models.minimax_m3.experimental.kernels import page_table as pt

S, D = 128, 128


def _case(seed, ctx, max_num_seqs, pages_per_seq, rows=None):
    rng = np.random.default_rng(seed)
    num = len(ctx)
    rows = rows or [8] * num
    pool = max_num_seqs * pages_per_seq + 8
    bt = rng.permutation(pool)[: max_num_seqs * pages_per_seq].astype(np.int32)
    seq_lens = np.zeros(max_num_seqs, np.int32)
    seq_lens[max_num_seqs - num :] = ctx  # the last request owns the table's end
    cu = np.zeros(max_num_seqs + 1, np.int32)
    cu[max_num_seqs - num + 1 :] = np.cumsum(rows)
    key = jax.random.PRNGKey(seed)
    nib = jax.random.randint(key, (pool, S, D), 0, 16, jnp.int32).astype(jnp.uint8)
    scl = jax.random.uniform(
        jax.random.fold_in(key, 1), (pool, D), jnp.float32, 0.01, 0.03
    )
    q = jax.random.normal(jax.random.fold_in(key, 2), (sum(rows), 1, D), jnp.float32)
    args = (
        q.astype(jnp.bfloat16),
        msa_fp4.pack_rows(nib, scl),
        jnp.asarray(seq_lens),
        jnp.asarray(bt),
        jnp.asarray(cu),
        jnp.asarray(max_num_seqs, jnp.int32),
    )
    keys = np.where(np.asarray(nib) >= 8, np.asarray(nib, np.float64) - 16, nib)
    keys = keys * np.asarray(scl, np.float64)[:, :, None]
    return args, keys


def _reference(args, keys):
    q, _, seq_lens, bt, cu, num = (np.asarray(a) for a in args)
    tables = bt.reshape(int(num), -1)
    rows = []
    for r in range(int(num)):
        if cu[r + 1] == cu[r]:
            continue
        pages = keys[tables[r, : -(-int(seq_lens[r]) // S)]]
        s = np.einsum("td,psd->tps", q[cu[r] : cu[r + 1], 0].astype(np.float64), pages)
        rows.append(s.max(axis=2))
    return rows


def _scores(args):
    f = jax.jit(
        functools.partial(
            msa_indexer.block_scores.__wrapped__,
            interpret=True,
            fp8_q=False,
            **msa.block_score_options(1),
        )
    )
    out = np.asarray(f(*args), np.float64)
    _, _, seq_lens, _, cu, num = (np.asarray(a) for a in args)
    return [
        out[cu[r] : cu[r + 1], 0, : -(-int(seq_lens[r]) // S)]
        for r in range(int(num))
        if cu[r + 1] > cu[r]
    ]


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize(
    "pages_per_seq, ctx",
    [
        (512, [128 * 300 + 5, 128 * 33 + 1, 128 * 512]),
        (471, [128 * 150, 128 * 471, 128 * 129 + 77]),
    ],
)
def test_table_runs_match_reference(monkeypatch, packed, pages_per_seq, ctx):
    model_plan.pin_value("indexer_decode_opt", "noclamp+defer+lanes", monkeypatch)
    if packed:
        monkeypatch.setattr(pt, "prefetch", lambda table, _: pt.pack(table.reshape(-1)))
    jax.clear_caches()
    args, keys = _case(5, ctx, 4, pages_per_seq)
    for got, want in zip(_scores(args), _reference(args, keys)):
        np.testing.assert_allclose(got, want, rtol=2e-6, atol=1e-5)


def test_table_runs_prefill_tiles(monkeypatch):
    """A 200-row request takes the large (prefill) tiles, with the whole
    table, beside decode tiles copying their runs. Those tiles scale the
    4-bit keys in bf16 (~3e-3 of the largest score off the float64
    reference); a page read through a wrong table entry is off by the
    scores' own scale."""
    model_plan.pin_value("indexer_decode_opt", "noclamp+defer+lanes", monkeypatch)
    jax.clear_caches()
    ctx = [128 * 300 + 5, 128 * 97 + 3, 128 * 512]
    args, keys = _case(7, ctx, 4, 512, rows=[8, 200, 8])
    assert msa_indexer.table_runs_fit(args[3], 512, 128)
    for got, want in zip(_scores(args), _reference(args, keys)):
        np.testing.assert_allclose(got, want, rtol=0, atol=1e-2 * np.abs(want).max())


def test_first_group_pages():
    """The first work items' page ids are their groups' slices of their
    requests' table rows."""
    pages_per_seq, step = 512, 128
    bt = np.random.default_rng(0).permutation(8 * pages_per_seq).astype(np.int32)
    seqs = [5, 0, 7]
    tile_info = np.array([(8 * i) << 10 | s for i, s in enumerate(seqs)], np.int32)
    items = [(2, 3), (0, 1), (1, 0)]  # (tile, group)
    work = np.array([t << 16 | g for t, g in items], np.int32)
    got = msa_indexer.first_group_pages(
        jnp.asarray(bt),
        jnp.asarray(work),
        jnp.asarray(tile_info),
        pages_per_seq=pages_per_seq,
        pages_per_step=step,
        count=2,
    )
    want = np.concatenate(
        [bt[seqs[t] * pages_per_seq + g * step :][:step] for t, g in items[:2]]
    )
    np.testing.assert_array_equal(np.asarray(got), want)
