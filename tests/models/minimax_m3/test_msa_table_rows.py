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
"""Streamed MSA attention calls copy the page table rows they need into SMEM
(`msa_attention_lse._kernel` `table_rows`) instead of prefetching the table:
each group's one window of rows, or one row per page when its keys span more
than a window, from plain and packed (``TPU_MINIMAX_M3_PT16``) tables, and
tables of fewer words than a window or not a whole number of rows. Checked
against a float64 oracle (interpret), padding tiles included."""

import os

import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.models.minimax_m3.kernels import msa_attention_lse, msa_fp4
from vllm_torchtpu.models.minimax_m3.kernels import page_table as page_table_lib

INTERPRET = os.environ.get("INTERPRET", "1") == "1"
S, D, K, HG, POOL = 128, 128, 16, 16, 48


def make(T, table_size, span, seed, packed=False, at_end=False):
    """Inputs whose tiles each select keys from their own `span` keys (a
    window holds 16 * 128 words; `at_end`: the table's last `span` keys), the
    last tile padding."""
    rng = np.random.default_rng(seed)
    sel = np.full((T, K), -1, np.int64)
    for t0 in range(0, T - 8, 8):
        lo = table_size - span if at_end else int(rng.integers(0, table_size - span + 1))
        union = lo + rng.choice(span, size=10, replace=False)
        if packed:
            # Keys in both halves, the last one's word next to the first's: a
            # window from the first word holds both ends but not the middle.
            lo = int(rng.integers(0, 64))
            union = lo + np.array(
                [0, 3, 9, 20, 40, 60, 80, 99, 3000, table_size // 2 + 5]
            )
        for t in range(t0, t0 + 8):
            sel[t, :8] = rng.choice(union, size=8, replace=False)
    local = sel[:, 0].copy()
    limit = np.where(local >= 0, rng.integers(1, S + 1, size=T), 0)
    table = rng.integers(0, POOL, size=table_size)
    q = jnp.asarray(rng.standard_normal((HG, T, D)), jnp.bfloat16)
    nib = jnp.asarray(rng.integers(0, 16, size=(POOL, S, 2 * D)), jnp.uint8)
    scales = rng.uniform(0.02, 0.3, size=(POOL, msa_fp4.scale_rows(1), S))
    args = (
        q,
        msa_fp4.pack_rows(nib),
        jnp.asarray(sel, jnp.int32),
        jnp.asarray(local, jnp.int32),
        jnp.asarray(limit, jnp.int32),
        page_table_lib.pack(jnp.asarray(table, jnp.int32))
        if packed
        else jnp.asarray(table, jnp.int32),
    )
    return (
        args,
        jnp.asarray(scales, jnp.float32),
        (nib, scales, sel, local, limit, table),
    )


def oracle(q, raw):
    nib, scales, sel, local, limit, table = raw
    nib = np.asarray(nib).astype(np.int64)
    vals = np.where(nib >= 8, nib - 16, nib).astype(np.float64)
    q = np.asarray(q.astype(jnp.float32), np.float64)
    T = q.shape[1]
    out = np.zeros((HG, T, D))
    lse = np.full((HG, T), -np.inf)
    for t in range(T):
        ks, vs = [], []
        for key in np.unique(sel[t][sel[t] >= 0]):
            p = table[key]
            n = limit[t] if key == local[t] else S
            ks.append(vals[p, :n, :D] * scales[p, 0, :n, None])
            vs.append(vals[p, :n, D:] * scales[p, 1, :n, None])
        if not ks:
            continue
        s = q[:, t] @ np.concatenate(ks).T / np.sqrt(D)
        m = s.max(axis=1, keepdims=True)
        e = np.exp(s - m)
        out[:, t] = e @ np.concatenate(vs) / e.sum(axis=1, keepdims=True)
        lse[:, t] = m[:, 0] + np.log(e.sum(axis=1))
    return out, lse


CASES = {
    "window": (4096, 1500, False),
    # unions spanning fewer words: the 512 / 1024-word copies (`_ROW_WINDOWS`)
    "tight": (4096, 300, False),
    "mid": (4096, 900, False),
    # a small window clamped to the table's end
    "end": (4096, 300, False, True),
    "rows": (8192, 8192, False),
    "packed": (8192, 8192, True),
    "short": (100, 100, False),
}


@pytest.mark.parametrize("case", list(CASES))
def test_table_rows_vs_oracle(case):
    table_size, span, packed, *at_end = CASES[case]
    args, scales, raw = make(32, table_size, span, seed=len(case), packed=packed, at_end=bool(at_end))
    out, lse = msa_attention_lse.msa_sparse_attention_lse(
        *args,
        sm_scale=1 / np.sqrt(D),
        block_q=8,
        pages_per_step=16,
        head=0,
        scale_cache=scales,
        k_scale_row=0,
        v_scale_row=1,
        head_major=True,
        q_head_major=True,
        interpret=INTERPRET,
    )
    out = np.asarray(out.astype(jnp.float32), np.float64)
    lse = np.asarray(lse, np.float64)
    ref_out, ref_lse = oracle(args[0], raw)
    seen = np.isfinite(ref_lse)
    assert np.array_equal(np.isfinite(lse), seen)
    assert np.all(out[~seen] == 0)
    err = np.sqrt(np.mean((out - ref_out) ** 2) / np.mean(ref_out**2))
    assert err < 1e-2, err
    assert np.max(np.abs(np.where(seen, lse - ref_lse, 0))) < 1e-4
