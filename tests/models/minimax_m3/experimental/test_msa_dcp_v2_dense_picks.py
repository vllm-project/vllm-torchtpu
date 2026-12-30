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
"""`_class_candidates_v2`' large class picks with `_candidates_kernel_dense`
in column slots of `_V2_DENSE_COLS` (CPU, interpret mode): the packed
candidates are the same bits as `_candidates_kernel_t`'s on either side of
the cap, and with an empty large class (whose one grid block reads unused
tiles' positions)."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.models.minimax_m3.experimental import plan as model_plan
from vllm_torchtpu.models.minimax_m3.experimental.kernels import msa_dcp, msa_fp4

_PAGE, _D, _TOPK, _HEADS = 128, 128, 16, 4
# Block-table columns per request: 256 score columns, scanned in 128-column
# chunks and 32-column steps (streamed picks); the dense picks' slots hold
# one chunk.
_TABLE_COLS, _CAP = 256, 128


@pytest.fixture(autouse=True)
def _v2_wide_tiles(monkeypatch):
    """1024-row large tiles: the dense picks' row blocks."""
    model_plan.pin_value("idx_prefill_picks_v2", "1", monkeypatch)
    model_plan.pin_value("kv4_indexer_large_block_q", "1024", monkeypatch)


def _step(q_lens, ctx, seed=0):
    rng = np.random.default_rng(seed)
    q_lens, ctx = np.array(q_lens), np.array(ctx)
    reqs, t = len(q_lens), int(q_lens.sum())
    seq_lens = ctx + q_lens
    pages = -(-seq_lens // _PAGE)
    num_pages = int(pages.sum()) + 2
    tables = np.zeros((reqs, _TABLE_COLS), np.int32)
    perm = rng.permutation(np.arange(1, num_pages))
    at = 0
    for j in range(reqs):
        tables[j, : pages[j]] = perm[at : at + pages[j]]
        at += pages[j]
    cu = np.concatenate([[0], np.cumsum(q_lens)]).astype(np.int32)
    dist = np.array([0, 0, reqs], np.int32)
    nib = rng.integers(0, 16, (num_pages, _PAGE, _D), np.uint8)
    scale = rng.uniform(0.05, 0.2, (num_pages, _PAGE)).astype(np.float32)
    idx = msa_fp4.pack_rows(jnp.asarray(nib), jnp.asarray(scale))
    sc = jnp.asarray(
        rng.uniform(0.02, 0.1, (num_pages, msa_fp4.SCALE_ROWS, _PAGE)), jnp.float32
    )
    iq = jnp.asarray(rng.standard_normal((t, _HEADS, _D)), jnp.bfloat16)
    meta = [
        jnp.asarray(x)
        for x in (seq_lens.astype(np.int32), tables.reshape(-1), cu, dist)
    ]
    return iq, idx, meta, sc


def _packed(step, cap, monkeypatch, corrupt=False):
    """The packed candidates' bits with the dense picks' column cap `cap`
    (None: no dense picks); `corrupt`: the dense picks' scores come out + 1.
    The jitted picks are traced afresh: their cache does not key on these."""
    jax.clear_caches()
    with monkeypatch.context() as m:
        if cap is None:
            m.setattr(msa_dcp, "_dense_v2_picks", lambda *_: False)
        else:
            m.setattr(msa_dcp, "_V2_DENSE_COLS", cap)
        if corrupt:
            dense = msa_dcp._candidates_kernel_dense

            def broken(*args, **kwargs):
                dense(*args, **kwargs)
                args[4][...] = args[4][...] + 1.0  # score_out_ref

            m.setattr(msa_dcp, "_candidates_kernel_dense", broken)
        iq, idx, meta, sc = step
        fn = functools.partial(
            msa_dcp.candidates_dcp,
            block_size=_PAGE, topk=_TOPK, init_blocks=1, local_blocks=1, rank=0,
            dcp=1, interpret=True, decode_rows=8,
        )  # fmt: skip
        return np.asarray(fn(iq, idx, *meta, scale_cache=sc)).view(np.uint32)


@pytest.mark.parametrize(
    "q_lens,ctx,dense_picks",
    [
        # The large request's rows see at most 44 columns.
        ([600, 8, 8, 8], [5000, 9000, 700, 3000], True),
        # Up to 166 columns, past the cap.
        ([600, 8, 8, 8], [20500, 9000, 700, 3000], False),
        # No large request: the dense picks' one block reads unused tiles.
        ([200, 200, 200, 200], [700, 3000, 900, 30000], False),
    ],
)
def test_dense_picks_keep_the_candidates(q_lens, ctx, dense_picks, monkeypatch):
    """The step's bits match the never-dense picks'; a corrupted dense kernel
    shows in them exactly when its picks are the large class's."""
    step = _step(q_lens, ctx)
    want = _packed(step, None, monkeypatch)
    np.testing.assert_array_equal(_packed(step, _CAP, monkeypatch), want)
    bad = _packed(step, _CAP, monkeypatch, corrupt=True)
    assert (bad != want).any() == dense_picks
