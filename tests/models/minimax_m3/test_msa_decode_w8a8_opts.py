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
"""Unit, Pallas interpret, and deviceless tpu7x Mosaic AOT lowering tests for
compliant MSA decode, token-major FP4 window writes, Bitonic-16/VMEM candidate
selection, and VMEM-staged dense FP8 W8A8 kernels."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch

from vllm_torchtpu import envs
from vllm_torchtpu.models.minimax_m3 import quant
from vllm_torchtpu.models.minimax_m3.kernels import (
    e4m3_dot,
    msa,
    msa_attention_lse,
    msa_dcp,
    msa_dcp_heads,
    msa_dcp_send_merge,
    msa_fp4,
    msa_indexer,
    msa_select,
    msa_write,
)

BLOCK_SIZE = 128
TOPK = 16


def _tpu7x_topology():
    from jax.experimental import topologies

    try:
        return topologies.get_topology_desc("tpu7x:2x2x1", "tpu")
    except (ValueError, RuntimeError) as e:
        pytest.skip(f"no deviceless tpu7x topology: {e}")


# ---------------------------------------------------------------------------
# 1. Whole-set MSA decode padding
# ---------------------------------------------------------------------------


def test_decode_whole_set_tokens_gating(monkeypatch):
    monkeypatch.setattr(msa_attention_lse, "decode_pair", lambda: True)
    monkeypatch.setattr(
        envs, "TPU_MINIMAX_M3_MSA_DECODE_WHOLE_SETS_MIN_TOKENS", 0
    )
    assert msa_attention_lse.decode_whole_set_tokens(224) == 224

    monkeypatch.setattr(
        envs, "TPU_MINIMAX_M3_MSA_DECODE_WHOLE_SETS_MIN_TOKENS", 224
    )
    assert msa_attention_lse.decode_whole_set_tokens(192) == 192
    assert msa_attention_lse.decode_whole_set_tokens(224) == 256
    assert msa_attention_lse.decode_whole_set_tokens(256) == 256
    assert msa_attention_lse.decode_whole_set_tokens(448) == 448
    assert msa_attention_lse.decode_whole_set_tokens(512) == 512
    # Non-multiple of SMALL_BATCH_BLOCK_Q (8) stays untouched.
    assert msa_attention_lse.decode_whole_set_tokens(225) == 225

    # Disabled when decode_pair() is off.
    monkeypatch.setattr(msa_attention_lse, "decode_pair", lambda: False)
    assert msa_attention_lse.decode_whole_set_tokens(224) == 224


def test_whole_set_rows_choice_guard_and_proof(monkeypatch):
    monkeypatch.setattr(msa_attention_lse, "decode_pair", lambda: True)
    monkeypatch.setattr(
        envs, "TPU_MINIMAX_M3_MSA_DECODE_WHOLE_SETS_MIN_TOKENS", 224
    )
    monkeypatch.setattr(msa_dcp_send_merge, "applies", lambda *a: True)
    monkeypatch.setattr(msa_dcp_send_merge, "pairs_apply", lambda n: True)
    monkeypatch.setattr(msa_dcp_send_merge, "tight_vmem_applies", lambda n: True)
    monkeypatch.setattr(msa_dcp_send_merge, "pair_defer_applies", lambda n: True)
    monkeypatch.setattr(msa_dcp_send_merge, "pair_send_first_applies", lambda n: False)
    monkeypatch.setattr(msa_attention_lse, "decode_qk8", lambda n: True)
    monkeypatch.setattr(msa_attention_lse, "decode_lean", lambda n: True)
    monkeypatch.setattr(msa_attention_lse, "decode_wide_widths", lambda n: False)

    proofs = []
    monkeypatch.setattr(
        msa_attention_lse, "_proof", lambda env, msg: proofs.append((env, msg))
    )

    assert msa_dcp_heads._whole_set_rows(224, 32, 4, 128, 8) == 256
    assert len(proofs) == 1

    # Crossing any choice boundary refuses padding and emits no proof log.
    for target, attr, fn in (
        (msa_attention_lse, "decode_qk8", lambda n: n < 256),
        (msa_dcp_send_merge, "pair_defer_applies", lambda n: n < 256),
        (msa_dcp_send_merge, "pair_send_first_applies", lambda n: n >= 256),
    ):
        proofs.clear()
        orig = getattr(target, attr)
        monkeypatch.setattr(target, attr, fn)
        assert msa_dcp_heads._whole_set_rows(224, 32, 4, 128, 8) == 224
        assert proofs == []
        monkeypatch.setattr(target, attr, orig)


def test_dcp_attend_whole_set_padding_end_to_end(monkeypatch):
    """End-to-end `_dcp_attend` test verifying `q` and `selected` padding
    (with `-1` empty-pick sentinels) and final output slicing `[:num_tokens]`
    produce bit-identical outputs vs unpadded execution."""
    num_tokens, padded_rows, heads, num_kv_heads, d, dcp = 224, 256, 32, 4, 128, 8
    rng = np.random.default_rng(123)
    q = jnp.asarray(rng.standard_normal((num_tokens, heads, d)), jnp.bfloat16)
    candidates = jnp.zeros((num_tokens, num_kv_heads * 2 * TOPK), jnp.float32)
    kv_cache = jnp.zeros((1,), jnp.uint8)
    scale_cache = jnp.ones((1,), jnp.float32)
    seq_lens = jnp.ones((4,), jnp.int32)
    block_tables = jnp.zeros((4, 8), jnp.int32)
    cu = jnp.array([0, num_tokens], jnp.int32)
    sel_real = jnp.asarray(
        rng.integers(0, 16, (num_tokens, num_kv_heads, TOPK)), jnp.int32
    )

    monkeypatch.setattr(msa_attention_lse, "decode_pair", lambda: True)
    monkeypatch.setattr(msa_dcp_heads, "cand_exchange_applies", lambda *a, **kw: True)
    monkeypatch.setattr(msa_dcp_send_merge, "applies", lambda *a, **kw: True)
    monkeypatch.setattr(msa_dcp_send_merge, "pairs_apply", lambda n: True)
    monkeypatch.setattr(msa_dcp_send_merge, "pairs_ok", lambda tbl: False)
    monkeypatch.setattr(msa_dcp_send_merge, "tight_vmem_applies", lambda n: True)
    monkeypatch.setattr(msa_dcp_send_merge, "pair_defer_applies", lambda n: True)
    monkeypatch.setattr(msa_dcp_send_merge, "pair_send_first_applies", lambda n: False)
    monkeypatch.setattr(msa_dcp_send_merge, "pair_early_applies", lambda n: False)
    monkeypatch.setattr(msa_dcp_send_merge, "stage_applies", lambda n: False)
    monkeypatch.setattr(msa_dcp_send_merge, "pair_chunks", lambda n: 0)
    monkeypatch.setattr(msa_dcp_send_merge, "late_applies", lambda n: False)
    monkeypatch.setattr(
        msa_dcp_send_merge,
        "spec",
        lambda *a, **kw: type("S", (), {"late": False})(),
    )
    monkeypatch.setattr(msa_dcp_send_merge, "head_order", lambda *a, **kw: None)
    monkeypatch.setattr(msa_attention_lse, "decode_qk8", lambda n: True)
    monkeypatch.setattr(msa_attention_lse, "decode_lean", lambda n: True)
    monkeypatch.setattr(msa_attention_lse, "decode_wide_widths", lambda n: False)
    monkeypatch.setattr(msa_dcp_heads, "exchange_selection", lambda *a, **kw: sel_real)

    seen_shapes = []

    def fake_attend(q_all, kv, selected, *a, **kw):
        seen_shapes.append((q_all.shape[0], selected.shape[0]))
        if selected.shape[0] > num_tokens:
            # Padded tail rows must be zero-padded q and -1 sentinel selected.
            np.testing.assert_array_equal(np.asarray(q_all[num_tokens:]), 0)
            np.testing.assert_array_equal(np.asarray(selected[num_tokens:]), -1)
        valid_mask = (selected >= 0).astype(jnp.float32).sum(axis=-1, keepdims=True)
        out = q_all[:, : heads // dcp, :] * (
            1.0 + valid_mask[:, :1, :].astype(jnp.bfloat16)
        )
        lse = jnp.zeros((q_all.shape[0], heads // dcp), jnp.float32)
        return out, lse, out, lse

    def fake_finish(out, lse, recv, recv_lse, *a, **kw):
        return out

    monkeypatch.setattr(msa_dcp, "msa_attend_selected_dcp", fake_attend)
    monkeypatch.setattr(msa_dcp_send_merge, "finish", fake_finish)

    kw = dict(
        axis="x",
        rank=jnp.int32(0),
        dcp=dcp,
        sm_scale=1.0,
        topk=TOPK,
        rs_out_precision=None,
        interpret=True,
        q_gathered=True,
        q_rotated=True,
        cand_exchange=True,
    )
    monkeypatch.setattr(
        envs, "TPU_MINIMAX_M3_MSA_DECODE_WHOLE_SETS_MIN_TOKENS", 0
    )
    out_unpadded = msa_dcp_heads._dcp_attend(
        q, kv_cache, scale_cache, candidates, seq_lens, block_tables, cu, **kw
    )

    monkeypatch.setattr(
        envs, "TPU_MINIMAX_M3_MSA_DECODE_WHOLE_SETS_MIN_TOKENS", 224
    )
    out_padded = msa_dcp_heads._dcp_attend(
        q, kv_cache, scale_cache, candidates, seq_lens, block_tables, cu, **kw
    )

    assert seen_shapes == [(num_tokens, num_tokens), (padded_rows, padded_rows)]
    assert out_padded.shape == (num_tokens, heads // dcp, d)
    np.testing.assert_array_equal(
        np.asarray(out_padded).view(np.uint16),
        np.asarray(out_unpadded).view(np.uint16),
    )


# ---------------------------------------------------------------------------
# 2. Token-major FP4 window write
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("heads,row0", [(1, 2), (2, 4), (4, 0)])
def test_write_fp4_window_token_major_bitwise(monkeypatch, heads, row0):
    monkeypatch.setattr(envs, "TPU_MINIMAX_M3_MSA_WRITE_RUNS_IN_KERNEL_MAX_TOKENS", 0)
    rng = np.random.default_rng(100 + heads * 7 + row0)
    page, d, dcp, rank, pages_total = 128, 128, 4, 1, 32
    q_lens, starts = [300, 340], [50, 1200]
    pages, pos = [], []
    free = list(rng.permutation(np.arange(1, pages_total)))
    for q, s in zip(q_lens, starts):
        owned = {}
        for p in range(s, s + q):
            blk = p // page
            if blk % dcp == rank and blk not in owned:
                owned[blk] = free.pop()
            pages.append(owned.get(blk, msa._DROPPED_PAGE))
            pos.append(p)
    t = len(pos)
    kv = jnp.asarray(
        rng.integers(0, 256, (pages_total, page // 8, 4, 2 * heads * d), np.uint8)
    )
    idx = jnp.asarray(
        rng.integers(0, 256, (pages_total, page // 8 + 1, 4, d), np.uint8)
    )
    sc = jnp.asarray(
        rng.uniform(0.0, 1.0, (pages_total, msa_fp4.SCALE_ROWS, page)).astype(
            np.float32
        )
    )
    k = jnp.asarray(rng.standard_normal((t, heads, d)), jnp.bfloat16)
    v = jnp.asarray(rng.standard_normal((t, heads, d)), jnp.bfloat16)
    ik = jnp.asarray(rng.standard_normal((t, d)), jnp.bfloat16)
    pages_j = jnp.asarray(pages, jnp.int32)
    pos_j = jnp.asarray(pos, jnp.int32)

    assert msa_write.fp4_window_fits(
        kv, sc, row0, k, v, ik, head_dim=d, token_major=True
    )
    assert not msa_write.fp4_window_fits(
        kv, sc, row0, k, v, ik, head_dim=2 * d, token_major=True
    )

    sc_tagged = msa_fp4.with_row0(sc, row0)
    ref = msa.write_fp4_xla(
        kv, idx, sc_tagged, k, v, ik, pages_j, pos_j, max_num_seqs=3, interpret=True
    )
    got = msa.write_fp4(
        kv, idx, sc_tagged, k, v, ik, pages_j, pos_j, max_num_seqs=3, interpret=True
    )
    for a, b in zip(ref, got):
        np.testing.assert_array_equal(
            np.asarray(msa_fp4.pages_of(a)), np.asarray(msa_fp4.pages_of(b))
        )
    bad = msa.write_fp4(
        kv,
        idx,
        sc_tagged,
        jnp.roll(k, 1, axis=0),
        v,
        ik,
        pages_j,
        pos_j,
        max_num_seqs=3,
        interpret=True,
    )
    assert not np.array_equal(np.asarray(ref[0]), np.asarray(bad[0]))


# ---------------------------------------------------------------------------
# 3. Bitonic-16 & scores_in_vmem candidate selection
# ---------------------------------------------------------------------------


def test_decode_opt_bit16_parsing(monkeypatch):
    monkeypatch.setattr(
        envs, "TPU_MINIMAX_M3_INDEXER_DECODE_OPT", "vout+lanes+bit16"
    )
    opt = msa_indexer.decode_opt()
    assert opt.bit16 is True
    assert opt.vmem_out is True
    assert opt.lanes is True

    monkeypatch.setattr(envs, "TPU_MINIMAX_M3_INDEXER_DECODE_OPT", "vout")
    assert msa_indexer.decode_opt().bit16 is False


def test_local_col_key_bits():
    assert msa_dcp._local_col_key_bits(1) == 0
    assert msa_dcp._local_col_key_bits(128) == 7
    assert msa_dcp._local_col_key_bits(256) == 8
    assert msa_dcp._local_col_key_bits(1024) == 10
    assert msa_dcp._local_col_key_bits(16384) == 14
    assert msa_dcp._local_col_key_bits(32768) == 0


def _ref_candidates(scores, pos, *, init_blocks, local_blocks, rank, dcp):
    num_cols = scores.shape[1]
    blocks = np.arange(num_cols)[None] * dcp + rank
    nv = (pos.astype(np.int64) // BLOCK_SIZE + 1)[:, None]
    visible = blocks < nv
    s = np.where(visible, scores, -np.inf)
    s = np.where(
        visible & (blocks >= nv - local_blocks), msa_select._FORCED_LOCAL_SCORE, s
    )
    s = np.where(visible & (blocks < init_blocks), msa_select._FORCED_INIT_SCORE, s)
    order = np.argsort(-s, axis=1, kind="stable")[:, :TOPK]
    picked = np.take_along_axis(s, order, axis=1).astype(np.float32)
    ids = np.where(picked > -np.inf, order * dcp + rank, -1)
    return np.concatenate([picked, ids.astype(np.float32)], axis=1)


def _ref_candidates_truncated(scores, pos, *, init_blocks, local_blocks, rank, dcp):
    """Exact reference for static-`key_bits` bit16 candidate packing."""
    kb = msa_dcp._local_col_key_bits(scores.shape[1])
    low = np.int32((1 << kb) - 1)
    clamped = np.where(scores > -np.inf, np.clip(scores, -1e37, 1e37), -np.inf)
    u = clamped.astype(np.float32).view(np.int32)
    trunc = np.where(
        clamped == 0,
        np.float32(0.0),
        np.where(clamped > -np.inf, (u & ~low).view(np.float32), np.float32(-np.inf)),
    )
    return _ref_candidates(
        trunc,
        pos,
        init_blocks=init_blocks,
        local_blocks=local_blocks,
        rank=rank,
        dcp=dcp,
    )


@pytest.mark.parametrize("scores_vmem", [False, True])
@pytest.mark.parametrize("token_rows", [1, 4])
def test_decode_candidates_bit16_and_scores_vmem_interpret(
    scores_vmem, token_rows
):
    rng = np.random.default_rng(77 + int(scores_vmem) + token_rows)
    num_rows, num_cols, dcp, rank = 128, 256, 8, 0
    scores = (rng.standard_normal((num_rows, num_cols)) * 3.0).astype(np.float32)
    top = num_cols * dcp * BLOCK_SIZE
    pos = rng.integers(0, top, num_rows).astype(np.int32)
    pos[0] = -1  # invisible row -> all (-inf, -1)
    pos[1] = 0  # only block 0 visible (rank=0 -> forced init)
    pos[2] = 8 * BLOCK_SIZE  # rank 0 sees block 0 (init) and block 8 (local)
    pos[3] = 20 * BLOCK_SIZE
    pos[4] = 20 * BLOCK_SIZE  # block 0 init, block 8 normal (-3e38), block 16 -inf
    vis_cols = -(-(pos // BLOCK_SIZE + 1) // dcp)
    garbage = np.arange(num_cols)[None] >= vis_cols[:, None] + 1
    scores = np.where(garbage & (np.arange(num_cols) % 3 == 0)[None], np.nan, scores)
    scores = np.where(garbage & (np.arange(num_cols) % 3 == 1)[None], np.inf, scores)
    scores[3, 1] = 2.5e38  # visible >1.7e38 would overflow +(1<<23) without clamp
    scores[4, :] = -np.inf
    scores[4, 1] = -3e38  # finite visible score <= -1e38 stays valid (not dropped)

    s_j = jnp.asarray(scores[:, None, :])
    p_j = jnp.asarray(pos)
    kw = dict(
        block_size=BLOCK_SIZE,
        topk=TOPK,
        init_blocks=1,
        local_blocks=2,
        rank=rank,
        dcp=dcp,
        depth=6,
        stream=True,
        token_rows=token_rows,
        interpret=True,
    )
    ref_r = _ref_candidates(
        scores, pos, init_blocks=1, local_blocks=2, rank=rank, dcp=dcp
    )
    got_exact = np.asarray(
        msa_dcp.decode_candidates_packed(
            s_j,
            p_j,
            bit16=False,
            scores_vmem_enabled=scores_vmem,
            tight_vmem_on=True,
            **kw,
        )
    )
    np.testing.assert_array_equal(
        got_exact.reshape(num_rows, 2 * TOPK).view(np.uint32),
        ref_r.view(np.uint32),
    )

    got_bit16 = np.asarray(
        msa_dcp.decode_candidates_packed(
            s_j,
            p_j,
            bit16=True,
            scores_vmem_enabled=scores_vmem,
            tight_vmem_on=True,
            **kw,
        )
    )
    b16_r = got_bit16.reshape(num_rows, 2 * TOPK)

    np.testing.assert_array_equal(b16_r[0, :TOPK], -np.inf)
    np.testing.assert_array_equal(b16_r[0, TOPK:], -1.0)
    assert not np.any(np.isnan(b16_r))
    assert np.isfinite(b16_r[3, 0]) and b16_r[3, 0] > 1e36
    assert b16_r[3, TOPK] == 8.0
    # Extreme negative finite visible score stays valid (clamped to -1e37, block 8).
    assert np.isfinite(b16_r[4, 1]) and b16_r[4, 1] < -1e36
    assert b16_r[4, TOPK + 1] == 8.0

    for forced in (msa_select._FORCED_INIT_SCORE, msa_select._FORCED_LOCAL_SCORE):
        forced_f32 = np.float32(forced)
        mask = ref_r[:, :TOPK] == forced_f32
        assert mask.any()
        np.testing.assert_array_equal(b16_r[:, :TOPK][mask], forced_f32)
        np.testing.assert_array_equal(b16_r[:, TOPK:][mask], ref_r[:, TOPK:][mask])

    ref_trunc = _ref_candidates_truncated(
        scores, pos, init_blocks=1, local_blocks=2, rank=rank, dcp=dcp
    )
    np.testing.assert_array_equal(b16_r.view(np.uint32), ref_trunc.view(np.uint32))


def test_decode_candidates_bit16_bf16_exact_and_rank_invariant():
    """Verify two core invariants of static-width `bit16`:
    (1) On bf16-derived indexer scores, picks are 100% bit-exact vs exact path.
    (2) Across a chunk boundary where rank 0 has 129 visible cols (2 chunks)
        and rank 1 has 128 visible cols (1 chunk), both ranks apply the exact
        same static `key_bits` truncation so cross-rank tie-breaking is
        rank-invariant."""
    rng = np.random.default_rng(7)
    num_rows, num_cols, dcp = 128, 256, 8
    # (1) bf16-derived scores: 7 mantissa bits << 23 - 8 = 15 kept bits.
    scores_bf16 = np.asarray(
        jnp.asarray(rng.standard_normal((num_rows, num_cols)) * 3.0, jnp.bfloat16),
        np.float32,
    )
    pos = rng.integers(0, num_cols * dcp * BLOCK_SIZE, num_rows).astype(np.int32)
    kw = dict(
        block_size=BLOCK_SIZE,
        topk=TOPK,
        init_blocks=1,
        local_blocks=2,
        dcp=dcp,
        depth=6,
        stream=True,
        interpret=True,
    )
    ref_bf16 = _ref_candidates(
        scores_bf16, pos, init_blocks=1, local_blocks=2, rank=3, dcp=dcp
    )
    got_bf16 = np.asarray(
        msa_dcp.decode_candidates_packed(
            jnp.asarray(scores_bf16[:, None, :]),
            jnp.asarray(pos),
            rank=3,
            bit16=True,
            scores_vmem_enabled=True,
            tight_vmem_on=True,
            **kw,
        )
    )
    np.testing.assert_array_equal(got_bf16.view(np.uint32), ref_bf16.view(np.uint32))

    # (2) Cross-rank boundary nv = 128 * dcp + 1: rank 0 sees 129 cols (2 chunks),
    # rank 1 sees 128 cols (1 chunk). Bit pattern 0x42480080 (50.000488) has bit 7
    # set: dynamic 7-bit vs 8-bit truncation would diverge (0x42480080 vs
    # 0x42480000), whereas static 8-bit truncation yields 0x42480000 on both ranks.
    nv_boundary = 128 * dcp + 1
    pos_b = np.full((num_rows,), (nv_boundary - 1) * BLOCK_SIZE, np.int32)
    s_same = np.full((num_rows, num_cols), -10.0, np.float32)
    s_same[:, 5] = np.uint32(0x42480080).view(np.float32)
    p0 = np.asarray(
        msa_dcp.decode_candidates_packed(
            jnp.asarray(s_same[:, None, :]),
            jnp.asarray(pos_b),
            rank=0,
            bit16=True,
            scores_vmem_enabled=True,
            tight_vmem_on=True,
            block_size=BLOCK_SIZE,
            topk=TOPK,
            init_blocks=0,
            local_blocks=0,
            dcp=dcp,
            depth=6,
            stream=True,
            interpret=True,
        )
    )
    p1 = np.asarray(
        msa_dcp.decode_candidates_packed(
            jnp.asarray(s_same[:, None, :]),
            jnp.asarray(pos_b),
            rank=1,
            bit16=True,
            scores_vmem_enabled=True,
            tight_vmem_on=True,
            block_size=BLOCK_SIZE,
            topk=TOPK,
            init_blocks=0,
            local_blocks=0,
            dcp=dcp,
            depth=6,
            stream=True,
            interpret=True,
        )
    )
    # Identical static 8-bit truncated score (0x42480000) on both ranks -> rank 0
    # (block id 40) cleanly beats rank 1 (block id 41) in cross-rank merge.
    np.testing.assert_array_equal(p0[:, 0].view(np.uint32), np.uint32(0x42480000))
    np.testing.assert_array_equal(p1[:, 0].view(np.uint32), np.uint32(0x42480000))
    np.testing.assert_array_equal(p0[:, TOPK], 40.0)
    np.testing.assert_array_equal(p1[:, TOPK], 41.0)
    merged = np.asarray(
        msa_dcp.merge_packed_candidates(jnp.stack([p0, p1], axis=0), TOPK)
    )
    np.testing.assert_array_equal(merged[:, TOPK], 40.0)
    np.testing.assert_array_equal(merged[:, TOPK + 1], 41.0)


def test_decode_candidates_group2_and_live_rows_interpret():
    """Cover group=2 (num_rows=512 >= _STREAM_GROUP_MIN_BLOCKS*128) and dynamic
    live_rows=300 for both exact (scores_vmem=True) and bit16=True paths."""
    rng = np.random.default_rng(7)
    num_rows, num_cols, dcp, rank, live = 512, 256, 8, 5, 300
    scores = (rng.standard_normal((num_rows, num_cols)) * 3.0).astype(np.float32)
    pos = rng.integers(0, num_cols * dcp * BLOCK_SIZE, num_rows).astype(np.int32)
    kw = dict(
        block_size=BLOCK_SIZE,
        topk=TOPK,
        init_blocks=1,
        local_blocks=2,
        rank=rank,
        dcp=dcp,
        depth=6,
        live_rows=jnp.int32(live),
        step_rows=num_rows,
        stream=True,
        interpret=True,
    )
    got_exact = np.asarray(
        msa_dcp.decode_candidates_packed(
            jnp.asarray(scores[:, None, :]),
            jnp.asarray(pos),
            bit16=False,
            scores_vmem_enabled=True,
            tight_vmem_on=True,
            **kw,
        )
    )
    ref_exact = _ref_candidates(
        scores[:live], pos[:live], init_blocks=1, local_blocks=2, rank=rank, dcp=dcp
    )
    np.testing.assert_array_equal(
        got_exact[:live].view(np.uint32), ref_exact.view(np.uint32)
    )

    got_b16 = np.asarray(
        msa_dcp.decode_candidates_packed(
            jnp.asarray(scores[:, None, :]),
            jnp.asarray(pos),
            bit16=True,
            scores_vmem_enabled=True,
            tight_vmem_on=True,
            **kw,
        )
    )
    ref_b16 = _ref_candidates_truncated(
        scores[:live], pos[:live], init_blocks=1, local_blocks=2, rank=rank, dcp=dcp
    )
    np.testing.assert_array_equal(
        got_b16[:live].view(np.uint32), ref_b16.view(np.uint32)
    )


def test_decode_candidates_bit16_tie_breaking():
    """All-equal positive, zero, and negative scores pick lowest visible block
    IDs in ascending order (<256 visible cols so XOR inversion cannot cancel)."""
    num_rows, num_cols, dcp, rank = 128, 256, 8, 2
    scores = np.zeros((num_rows, num_cols), np.float32)
    scores[1::3, :] = 1.5
    scores[2::3, :] = -1.5
    pos = np.full((num_rows,), (20 * dcp + rank - 1) * BLOCK_SIZE, np.int32)
    s_j, p_j = jnp.asarray(scores[:, None, :]), jnp.asarray(pos)
    kw = dict(
        block_size=BLOCK_SIZE,
        topk=TOPK,
        init_blocks=0,
        local_blocks=0,
        rank=rank,
        dcp=dcp,
        depth=6,
        stream=True,
        interpret=True,
    )
    ref = _ref_candidates(
        scores, pos, init_blocks=0, local_blocks=0, rank=rank, dcp=dcp
    )
    got = np.asarray(
        msa_dcp.decode_candidates_packed(
            s_j, p_j, bit16=True, scores_vmem_enabled=True, tight_vmem_on=True, **kw
        )
    )
    np.testing.assert_array_equal(got[:, TOPK:], ref[:, TOPK:])


@pytest.mark.parametrize(
    "bit16,scores_vmem,tight_vmem_on,token_rows",
    [
        (True, True, True, 4),
        (True, False, True, 4),
        (False, True, True, 4),
        (True, False, False, 1),
    ],
)
def test_decode_candidates_bit16_aot_tpu7x(
    bit16, scores_vmem, tight_vmem_on, token_rows
):
    """Deviceless tpu7x:2x2x1 Mosaic AOT lowering & static-shape check (does
    not validate runtime VMEM capacity fit)."""
    from jax.sharding import NamedSharding
    from jax.sharding import PartitionSpec as P

    topo = _tpu7x_topology()
    mesh = jax.sharding.Mesh(np.array(topo.devices[:1]), ("x",))
    sh = NamedSharding(mesh, P())
    num_rows, num_cols = 512, 1024
    s = jax.ShapeDtypeStruct((num_rows, 1, num_cols), jnp.float32, sharding=sh)
    p = jax.ShapeDtypeStruct((num_rows,), jnp.int32, sharding=sh)
    rank = jax.ShapeDtypeStruct((), jnp.int32, sharding=sh)
    live = jax.ShapeDtypeStruct((), jnp.int32, sharding=sh)
    with jax.sharding.use_abstract_mesh(mesh.abstract_mesh):
        msa_dcp._decode_candidates_packed_jit.lower(
            s,
            p,
            block_size=BLOCK_SIZE,
            topk=TOPK,
            init_blocks=1,
            local_blocks=2,
            rank=rank,
            dcp=8,
            depth=6,
            pair=2,
            live_rows=live,
            static_rows=256,
            interpret=False,
            stream=True,
            step_rows=num_rows,
            token_rows=token_rows,
            bit16=bit16,
            scores_vmem_enabled=scores_vmem,
            tight_vmem_on=tight_vmem_on,
        ).compile()


# ---------------------------------------------------------------------------
# 4. Dense FP8 W8A8 Pallas kernel & quant.py dispatch
# ---------------------------------------------------------------------------


def _ref_w8a8(x, w, w_scale):
    xf = x.astype(jnp.float32)
    amax = jnp.max(jnp.abs(xf), axis=1, keepdims=True)
    rs = jnp.where(amax > 0.0, amax / e4m3_dot._FP8_E4M3_MAX, 1.0)
    x8 = (xf * (1.0 / rs)).astype(jnp.float8_e4m3fn)
    y = jnp.dot(x8, w, preferred_element_type=jnp.float32)
    return (y * rs * w_scale.astype(jnp.float32).reshape(1, -1)).astype(x.dtype)


@pytest.mark.parametrize(
    "rows,k,n",
    [
        (32, 256, 256),  # whole-VMEM
        (64, 256, 640),  # whole-VMEM with 128-col tail
        (16, 256, 256),  # sub-32 rows multiple of 8
    ],
)
def test_w8a8_matmul_interpret_parity(rows, k, n):
    rng = np.random.default_rng(rows + k + n)
    x_np = (rng.standard_normal((rows, k)) * 2.5).astype(np.float32)
    x_np[0, :] = 0.0  # all-zero row: amax == 0 -> zero output, no NaN
    x = jnp.asarray(x_np, jnp.bfloat16)
    w = jnp.asarray(rng.standard_normal((k, n)) * 0.5, jnp.float8_e4m3fn)
    s = jnp.asarray(2.0 ** rng.integers(-6, -1, n), jnp.bfloat16)

    got = e4m3_dot.w8a8_matmul(x, w, s, interpret=True)
    want = _ref_w8a8(x, w, s)
    assert not np.any(np.isnan(np.asarray(got, np.float32)))
    np.testing.assert_allclose(
        np.asarray(got, np.float32), np.asarray(want, np.float32), rtol=1e-2, atol=1e-2
    )
    np.testing.assert_array_equal(np.asarray(got, np.float32)[0], 0.0)


def test_w8a8_matmul_tiled_branch_interpret(monkeypatch):
    """Force the row-tiled branch by lowering `_W8A8_WHOLE_VMEM_LIMIT`."""
    monkeypatch.setattr(e4m3_dot, "_W8A8_WHOLE_VMEM_LIMIT", 1)
    rng = np.random.default_rng(19)
    rows, k, n = 128, 256, 384
    x = jnp.asarray(rng.standard_normal((rows, k)) * 2.0, jnp.bfloat16)
    w = jnp.asarray(rng.standard_normal((k, n)) * 0.5, jnp.float8_e4m3fn)
    s = jnp.asarray(2.0 ** rng.integers(-5, -1, n), jnp.bfloat16)

    got = e4m3_dot.w8a8_matmul(x, w, s, interpret=True)
    want = _ref_w8a8(x, w, s)
    np.testing.assert_allclose(
        np.asarray(got, np.float32), np.asarray(want, np.float32), rtol=1e-2, atol=1e-2
    )


def test_w8a8_applies_and_scoped_budget():
    assert e4m3_dot.w8a8_matmul_applies(448, 6144, 1536) is True
    assert e4m3_dot.w8a8_matmul_applies(512, 6144, 2688) is True
    assert e4m3_dot.w8a8_matmul_applies(512, 1024, 6144) is True
    assert e4m3_dot.w8a8_matmul_applies(7, 6144, 1536) is False  # rows % 8 != 0
    assert e4m3_dot.w8a8_matmul_applies(64, 6100, 1536) is False  # k % 128 != 0
    assert e4m3_dot.w8a8_matmul_applies(64, 6144, 300) is False  # bad n
    assert e4m3_dot.w8a8_matmul_applies(64, 6144, 4608) is False  # k*n > 24 MiB

    # Tiled scoped VMEM budget must include stationary weight (k * n) and stay
    # within MAX_VMEM_LIMIT for every tile chosen by _w8a8_row_tile.
    tile_r = e4m3_dot._w8a8_row_tile(512, 6144, 2688)
    assert tile_r > 0
    scoped = e4m3_dot._w8a8_tiled_scoped(tile_r, 6144, 2688)
    assert scoped > 6144 * 2688
    assert scoped <= e4m3_dot.MAX_VMEM_LIMIT


@pytest.mark.parametrize(
    "rows,k,n",
    [
        (448, 6144, 1536),  # whole-VMEM qkv
        (512, 1024, 6144),  # whole-VMEM o_proj
        (512, 6144, 2688),  # row-tiled wide group-KV qkv
    ],
)
def test_w8a8_kernels_aot_tpu7x(rows, k, n):
    """Deviceless tpu7x:2x2x1 Mosaic AOT lowering & static-shape check (does
    not validate runtime VMEM capacity fit)."""
    from jax.sharding import NamedSharding
    from jax.sharding import PartitionSpec as P

    topo = _tpu7x_topology()
    mesh = jax.sharding.Mesh(np.array(topo.devices[:1]), ("x",))
    sh = NamedSharding(mesh, P())
    x = jax.ShapeDtypeStruct((rows, k), jnp.bfloat16, sharding=sh)
    w = jax.ShapeDtypeStruct((k, n), jnp.float8_e4m3fn, sharding=sh)
    s = jax.ShapeDtypeStruct((n,), jnp.bfloat16, sharding=sh)
    with jax.sharding.use_abstract_mesh(mesh.abstract_mesh):
        assert e4m3_dot.w8a8_matmul_applies(rows, k, n)
        e4m3_dot.w8a8_matmul.lower(x, w, s).compile()


class _FakeLinear(torch.nn.Module):
    def __init__(self, prefix, k, n):
        super().__init__()
        self.prefix = prefix
        self.register_parameter(
            "weight",
            torch.nn.Parameter(
                torch.zeros((k, n), dtype=torch.float8_e4m3fn), requires_grad=False
            ),
        )
        self.register_parameter(
            "weight_scale",
            torch.nn.Parameter(
                torch.ones((n,), dtype=torch.bfloat16), requires_grad=False
            ),
        )


def test_quant_w8a8_dispatch(monkeypatch):
    monkeypatch.setattr(envs, "TPU_MINIMAX_M3_FP8_W8A8_MIN_ROWS", 448)
    monkeypatch.setattr(envs, "TPU_MINIMAX_M3_FP8_W8A8_MAX_ROWS", 512)
    monkeypatch.setattr(envs, "TPU_MINIMAX_M3_FP8_SPLIT_MAX_ROWS", 0)
    monkeypatch.setattr(envs, "TPU_MINIMAX_M3_FP8_CAST_MIN_ROWS", 0)

    qkv = _FakeLinear("model.layers.0.self_attn.qkv_proj", 6144, 1536)
    oproj = _FakeLinear("model.layers.0.self_attn.o_proj", 1024, 6144)
    down = _FakeLinear("model.layers.0.mlp.down_proj", 1536, 6144)
    for mod in (qkv, oproj, down):
        mod.__dict__[quant._WIDEN_ATTR] = ("97-512", 97, 512)

    # Every linear honors explicit W8A8 on [448, 512] and stays on widen below.
    for mod in (qkv, oproj, down):
        assert quant.widen_norm_applies(mod, 448) is False
        assert quant.widen_norm_applies(mod, 512) is False
        assert quant.widen_norm_applies(mod, 256) is True
    assert quant.widen_kernel_applies(oproj, 448) is False
    assert quant.widen_kernel_applies(oproj, 256) is True

    # apply() routes wide linears to _w8a8_vmem, narrow large to quantized_matmul.
    method = quant.MiniMaxM3Mxfp8LinearMethod(keep_fp8=True)
    routed = []
    monkeypatch.setattr(
        quant,
        "_w8a8_vmem",
        lambda x, w, s: (
            routed.append("vmem")
            or torch.zeros((x.shape[0], w.shape[1]), dtype=x.dtype)
        ),
    )
    monkeypatch.setattr(
        quant,
        "quantized_matmul",
        lambda x, w, s: (
            routed.append("xla_qmm")
            or torch.zeros((x.shape[0], w.shape[1]), dtype=x.dtype)
        ),
    )
    wide_layer = _FakeLinear("model.layers.0.mlp.down_proj", 256, 1024)
    narrow_layer = _FakeLinear(
        "model.layers.0.block_sparse_moe.shared_experts.gate_up_proj", 256, 768
    )
    tx512 = torch.zeros((512, 256), dtype=torch.bfloat16)
    method.apply(wide_layer, tx512)
    method.apply(narrow_layer, tx512)
    assert routed == ["vmem", "xla_qmm"]
