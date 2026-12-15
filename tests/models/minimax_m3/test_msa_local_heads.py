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
"""`msa_local_heads.msa_forward_local_heads` (several KV heads on one rank,
as decode DP attention runs them) against `msa.msa_forward` run per KV head on
that head's slice of the caches, in Pallas interpret mode."""

import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.models.minimax_m3.kernels import (
    msa,
    msa_fp4,
    msa_local_heads,
)

PAGE = 128
D = 128
HG = 4  # query heads per KV head
G = 4  # KV heads on the rank
MAX_SEQS = 4
PAGES = 40
SCALE = D**-0.5
TOPK, CONFIG = 3, dict(init_blocks=0, local_blocks=1)
# A decode row, a chunk, spec-decode rows and a short request.
Q_LENS, CTX_LENS = [1, 130, 3, 1], [1100, 200, 0, 40]


def _setup(seed):
    rng = np.random.default_rng(seed)
    logical = -(-max(np.add(Q_LENS, CTX_LENS)) // PAGE)
    num_seqs, num_real = len(Q_LENS), sum(Q_LENS)
    num_tokens = num_real + 3
    seq_lens = np.zeros(MAX_SEQS, np.int32)
    seq_lens[:num_seqs] = np.add(CTX_LENS, Q_LENS)
    cu_q = np.full(MAX_SEQS + 1, num_real, np.int32)
    cu_q[: num_seqs + 1] = np.concatenate([[0], np.cumsum(Q_LENS)])
    tables = np.zeros((MAX_SEQS, logical), np.int32)
    tables[:num_seqs] = rng.permutation(np.arange(1, PAGES))[
        : num_seqs * logical
    ].reshape(num_seqs, logical)
    meta = (
        jnp.asarray(seq_lens),
        jnp.asarray(tables.reshape(-1)),
        jnp.asarray(cu_q),
        jnp.asarray([0, 0, num_seqs], jnp.int32),
    )
    return rng, num_tokens, num_real, meta


def _pack(rows, dtype):
    pages, page, width = rows.shape
    p = {jnp.bfloat16: 2, jnp.float8_e4m3fn: 4}[dtype]
    return jnp.asarray(rows.reshape(pages, page // p, p, width)).astype(dtype)


def _inputs(rng, num_tokens):
    def bf16(*shape):
        return jnp.asarray(rng.standard_normal(shape)).astype(jnp.bfloat16)

    return dict(
        q=bf16(num_tokens, G * HG, D),
        k=bf16(num_tokens, G, D),
        v=bf16(num_tokens, G, D),
        iq=bf16(num_tokens, G, D),
        ik=bf16(num_tokens, D),
    )


def _f32(x):
    return np.asarray(jnp.asarray(x).astype(jnp.float32))


@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float8_e4m3fn])
def test_local_heads_match_per_head_msa(dtype):
    rng, num_tokens, num_real, meta = _setup(3)
    x = _inputs(rng, num_tokens)
    kv_rows = rng.standard_normal((PAGES, PAGE, 2 * G * D))
    index_rows = rng.standard_normal((PAGES, PAGE, D))
    kv, index, out = msa_local_heads.msa_forward_local_heads(
        x["q"],
        x["k"],
        x["v"],
        x["iq"],
        x["ik"],
        _pack(kv_rows, dtype),
        _pack(index_rows, dtype),
        *meta,
        sm_scale=SCALE,
        topk=TOPK,
        interpret=True,
        **CONFIG,
    )
    assert out.shape == (num_tokens, G * HG, D)
    for h in range(G):
        cols = slice(2 * h * D, 2 * (h + 1) * D)
        kv_h, index_h, out_h = msa.msa_forward(
            x["q"][:, h * HG : (h + 1) * HG],
            x["k"][:, h : h + 1],
            x["v"][:, h : h + 1],
            x["iq"][:, h : h + 1],
            x["ik"],
            _pack(kv_rows[..., cols], dtype),
            _pack(index_rows, dtype),
            *meta,
            sm_scale=SCALE,
            topk=TOPK,
            interpret=True,
            **CONFIG,
        )
        np.testing.assert_allclose(
            _f32(out[:num_real, h * HG : (h + 1) * HG]),
            _f32(out_h[:num_real]),
            rtol=2e-2,
            atol=2e-2,
        )
        # The head's K/V rows and the shared index keys land where the
        # per-head forward writes them.
        np.testing.assert_array_equal(_f32(kv[..., cols]), _f32(kv_h))
        np.testing.assert_array_equal(_f32(index), _f32(index_h))


def test_fp4_local_heads_match_per_head_msa():
    rng, num_tokens, num_real, meta = _setup(5)
    x = _inputs(rng, num_tokens)
    nibbles = rng.integers(0, 16, (PAGES, PAGE, 2 * G * D))
    index_nib = rng.integers(0, 16, (PAGES, PAGE, D))
    index_scales = rng.uniform(0.05, 0.2, (PAGES, PAGE)).astype(np.float32)
    scales = rng.uniform(0.05, 0.2, (PAGES, msa_fp4.scale_rows(G), PAGE)).astype(
        np.float32
    )

    def index_cache():
        return msa_fp4.pack_rows(
            jnp.asarray(index_nib), scales=jnp.asarray(index_scales)
        )

    kv, index, scale, out = msa_local_heads.msa_forward_local_heads(
        x["q"],
        x["k"],
        x["v"],
        x["iq"],
        x["ik"],
        msa_fp4.pack_rows(jnp.asarray(nibbles)),
        index_cache(),
        *meta,
        sm_scale=SCALE,
        topk=TOPK,
        scale_cache=jnp.asarray(scales),
        interpret=True,
        **CONFIG,
    )
    for h in range(G):
        cols = slice(2 * h * D, 2 * (h + 1) * D)
        scale_h = np.zeros((PAGES, msa_fp4.scale_rows(1), PAGE), np.float32)
        scale_h[:, :2] = scales[:, 2 * h : 2 * h + 2]
        _, _, new_scale_h, out_h = msa.msa_forward(
            x["q"][:, h * HG : (h + 1) * HG],
            x["k"][:, h : h + 1],
            x["v"][:, h : h + 1],
            x["iq"][:, h : h + 1],
            x["ik"],
            msa_fp4.pack_rows(jnp.asarray(nibbles[..., cols])),
            index_cache(),
            *meta,
            sm_scale=SCALE,
            topk=TOPK,
            scale_cache=jnp.asarray(scale_h),
            interpret=True,
            **CONFIG,
        )
        np.testing.assert_allclose(
            _f32(out[:num_real, h * HG : (h + 1) * HG]),
            _f32(out_h[:num_real]),
            rtol=3e-2,
            atol=3e-2,
        )
        np.testing.assert_array_equal(
            _f32(scale)[:, 2 * h : 2 * h + 2], _f32(new_scale_h)[:, :2]
        )


def test_local_heads_tiles_merge_unaligned_stores(monkeypatch):
    """Under decode DP attention a rank's MSA groups hold 16 query heads, so
    8-token prefill tiles store 8 bf16 rows at run-time offsets inside a
    16-row packed tile, which Mosaic rejects (E2003, seen on a TP 1
    local-heads stage). With `dp_plan.active` those stores go through the
    merged window (`_store_unaligned_rows`)."""
    import jax.numpy as jnp

    from vllm_torchtpu.models.minimax_m3 import dp_plan
    from vllm_torchtpu.models.minimax_m3.kernels import msa_attention_lse as L

    monkeypatch.delenv("TPU_MINIMAX_M3_DCP_HEADS_FOLD_MAX_TOKENS", raising=False)
    monkeypatch.setattr(dp_plan, "_ACTIVE", False)
    assert L._merged_store_rows(8, 16, jnp.bfloat16) == 1  # unchanged off
    monkeypatch.setattr(dp_plan, "_ACTIVE", True)
    assert L._merged_store_rows(8, 16, jnp.bfloat16) == 16
    assert L._merged_store_rows(16, 16, jnp.bfloat16) == 1  # aligned tiles
    assert L._merged_store_rows(8, 16, jnp.float32) == 1  # f32 tile is 8 rows


def test_dp_attend_full_and_shared():
    """`ops.msa_dp.dp_attend` (decode DP attention) picks this rank's row of
    the plan metadata and runs the local-heads forward; a Shared layer given
    the Full layer's candidates writes the same caches and attends to the
    same output."""
    from vllm_torchtpu.models.minimax_m3.ops import msa_dp

    rng, num_tokens, num_real, meta = _setup(7)
    x = _inputs(rng, num_tokens)
    nibbles = rng.integers(0, 16, (PAGES, PAGE, 2 * G * D))
    index_nib = rng.integers(0, 16, (PAGES, PAGE, D))
    index_scales = rng.uniform(0.05, 0.2, (PAGES, PAGE)).astype(np.float32)
    scales = rng.uniform(0.05, 0.2, (PAGES, msa_fp4.scale_rows(G), PAGE)).astype(
        np.float32
    )
    caches = (
        msa_fp4.pack_rows(jnp.asarray(nibbles)),
        msa_fp4.pack_rows(jnp.asarray(index_nib), scales=jnp.asarray(index_scales)),
        jnp.asarray(scales),
    )
    # Rank 1 of a group of 2: row 0 of the plan is another owner's (zeros).
    plan = tuple(jnp.stack([jnp.zeros_like(m), m]) for m in meta)
    rank = jnp.asarray([1], jnp.int32)
    args = (x["q"], x["k"], x["v"], x["iq"], x["ik"])
    common = dict(sm_scale=SCALE, topk=TOPK, interpret=True, **CONFIG)
    kv, idx, sc, out, cand = msa_dp.dp_attend(*args, *caches, rank, *plan, **common)
    _, _, _, want = msa_local_heads.msa_forward_local_heads(
        *args, *caches[:2], *meta, scale_cache=caches[2], **common
    )
    np.testing.assert_array_equal(_f32(out[:num_real]), _f32(want[:num_real]))
    assert cand.shape == (num_tokens, G * 2 * TOPK)
    kv2, idx2, sc2, out2, cand2 = msa_dp.dp_attend(
        *args, *caches, rank, *plan, cand, **common
    )
    np.testing.assert_array_equal(_f32(out2[:num_real]), _f32(out[:num_real]))
    np.testing.assert_array_equal(_f32(kv2), _f32(kv))
    np.testing.assert_array_equal(_f32(idx2), _f32(idx))
    np.testing.assert_array_equal(_f32(sc2), _f32(sc))
