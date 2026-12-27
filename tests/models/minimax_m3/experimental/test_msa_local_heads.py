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
e.g. a TP 1 pipeline stage, or as decode DP attention runs them) against
`msa.msa_forward` run per KV head on that head's slice of the caches, in
Pallas interpret mode."""

import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.models.minimax_m3.experimental.kernels import (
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
    """A TP 1 rank's MSA groups hold 16 query heads, so 8-token prefill
    tiles store 8 bf16 rows at run-time offsets inside a 16-row packed tile,
    which Mosaic rejects (E2003, PP8 boot j-e09d8bc3). With msa_local_kv_heads
    those stores go through the merged window (`_store_unaligned_rows`)."""
    import jax.numpy as jnp

    from vllm_torchtpu.models.minimax_m3.experimental import plan as model_plan
    from vllm_torchtpu.models.minimax_m3.experimental.kernels import (
        msa_attention_lse as L,
    )

    model_plan.pin_value("dcp_heads_fold_max_tokens", 0, monkeypatch)
    model_plan.pin_value("msa_local_kv_heads", False, monkeypatch)
    assert L._merged_store_rows(8, 16, jnp.bfloat16) == 1  # unchanged off
    model_plan.pin_value("msa_local_kv_heads", True, monkeypatch)
    assert L._merged_store_rows(8, 16, jnp.bfloat16) == 16
    assert L._merged_store_rows(16, 16, jnp.bfloat16) == 1  # aligned tiles
    assert L._merged_store_rows(8, 16, jnp.float32) == 1  # f32 tile is 8 rows


def _s18k_case(monkeypatch):
    """A prefill-sized 4-bit TP 1 step at test sizes: -> (run, num_real, g),
    ``run()`` the `msa_forward_local_heads` outputs under the pinned knobs."""
    import jax

    from vllm_torchtpu.models.minimax_m3.experimental import plan as model_plan
    from vllm_torchtpu.models.minimax_m3.experimental.kernels import (
        msa_attention_lse as lse_mod,
    )
    from vllm_torchtpu.models.minimax_m3.experimental.kernels import (
        msa_dcp,
        msa_prefill_pairs_v2,
    )

    # Prefill-sized steps at test sizes (test_minimax_m3_msa_prefill_pairs).
    monkeypatch.setattr(msa_dcp, "_MIN_CANDIDATE_TOKENS", 64)
    monkeypatch.setattr(msa_dcp, "DCP_SMALL_BATCH_TOKENS", 64)
    monkeypatch.setattr(lse_mod, "PREFILL_PAGE_CACHE_SLOTS", 512)
    monkeypatch.setattr(lse_mod, "PREFILL_PAGES_PER_STEP", 32)
    monkeypatch.setattr(lse_mod, "PREFILL_BLOCK_Q", 16)
    monkeypatch.setattr(lse_mod, "PAGE_CACHE_TILE_PAGES", 64)
    monkeypatch.setattr(lse_mod, "MAX_FREE", True)
    monkeypatch.setattr(lse_mod, "MAX_FREE_BF16_QUERIES", True)
    monkeypatch.setattr(lse_mod, "_DECODE_MAX_TOKENS", 64)
    model_plan.pin_value(lse_mod.ADAPTIVE_SLOT, None, monkeypatch)
    monkeypatch.setattr(msa_prefill_pairs_v2, "CHUNK_TOKENS", 128)
    monkeypatch.setattr(msa_prefill_pairs_v2, "MAX_CALL_TOKENS", 256)
    monkeypatch.setattr(msa_fp4, "ROT_INTERPRET", True)
    monkeypatch.setattr(msa_fp4, "_ROT_MIN_ROWS", 64)
    monkeypatch.setattr(msa_fp4, "_ROT_BLOCK", 8)
    monkeypatch.setattr(msa_fp4, "_ROT_BLOCK_ROWS", 8 * 8)
    g, hg, topk = 4, 16, 16
    q_lens, ctx_lens = [1, 309, 2], [2300, 1700, 40]
    rng = np.random.default_rng(17)
    pages = 64
    logical = -(-max(np.add(q_lens, ctx_lens)) // PAGE)
    num_real = sum(q_lens)
    num_tokens = num_real + 8  # 320: whole 8-token rotation blocks
    seq_lens = np.zeros(MAX_SEQS, np.int32)
    seq_lens[:3] = np.add(ctx_lens, q_lens)
    cu_q = np.full(MAX_SEQS + 1, num_real, np.int32)
    cu_q[:4] = np.concatenate([[0], np.cumsum(q_lens)])
    tables = np.zeros((MAX_SEQS, logical), np.int32)
    tables[:3] = rng.permutation(np.arange(1, pages))[: 3 * logical].reshape(3, logical)
    meta = (
        jnp.asarray(seq_lens),
        jnp.asarray(tables.reshape(-1)),
        jnp.asarray(cu_q),
        jnp.asarray([0, 0, 3], jnp.int32),
    )

    def bf16(*shape):
        return jnp.asarray(rng.standard_normal(shape)).astype(jnp.bfloat16)

    x = [bf16(num_tokens, g * hg, D)] + [bf16(num_tokens, g, D) for _ in range(3)]
    x.append(bf16(num_tokens, D))
    nibbles = jnp.asarray(rng.integers(0, 16, (pages, PAGE, 2 * g * D)))
    index_nib = jnp.asarray(rng.integers(0, 16, (pages, PAGE, D)))
    index_scales = jnp.asarray(rng.uniform(0.05, 0.2, (pages, PAGE)), jnp.float32)
    scales = jnp.asarray(
        rng.uniform(0.01, 0.03, (pages, msa_fp4.scale_rows(g), PAGE)), jnp.float32
    )

    def run():
        jax.clear_caches()
        return msa_local_heads.msa_forward_local_heads(
            *x,
            msa_fp4.pack_rows(nibbles),
            msa_fp4.pack_rows(index_nib, scales=index_scales),
            *meta,
            sm_scale=SCALE,
            topk=topk,
            scale_cache=scales,
            interpret=True,
            **CONFIG,
        )

    for slot, value in (
        ("msa_prefill_pairs_v2", "1"),
        ("msa_prefill_pairs", "1"),
        ("kv4_indexer_large_block_q", "128"),
        ("indexer_prefill_opt", "unpair+chunk16"),
    ):
        model_plan.pin_value(slot, value, monkeypatch)
    return run, num_real, g


def test_fp4_s18k_levers_same_bits(monkeypatch):
    """The -s18k TP 1 stage levers on a prefill-sized 4-bit step (picks v2,
    wide indexer tiles with chunk8 pages per dot and k20 "ds", the in-place page-major
    layout with one call for every KV head and the one-pass lse mask +
    unrotation, the unpack hoist): caches and out array_equal to the -s18x6
    path. The indexer tiles narrow to 128 rows to keep interpret mode small
    (the served path above 64 rows is the same), and the rotation blocks to
    8 tokens."""
    from vllm_torchtpu.models.minimax_m3.experimental import plan as model_plan
    from vllm_torchtpu.models.minimax_m3.experimental.kernels import msa_dcp

    run, num_real, g = _s18k_case(monkeypatch)
    calls = []
    real = msa_dcp._attend_pairs
    monkeypatch.setattr(
        msa_dcp,
        "_attend_pairs",
        lambda *a, **k: calls.append(k.get("heads_per_call")) or real(*a, **k),
    )
    want = run()
    for slot, value in (
        ("idx_prefill_picks_v2", "1"),
        ("indexer_prefill_opt", "unpair+chunk8"),
        ("indexer_k20", "ds"),
        ("msa_local_heads_glue", "1"),
        ("msa_local_heads_pairs_merge", "1"),
        ("msa_prefill_pairs_unpack_hoist", "1"),
    ):
        model_plan.pin_value(slot, value, monkeypatch)
    got = run()
    assert calls == [0, g], calls
    out = _f32(want[-1])
    assert np.abs(out[:num_real]).max() > 0
    for a, b in zip(want, got):
        np.testing.assert_array_equal(_f32(a), _f32(b))


def test_fp4_pairs_fused_epilogue(monkeypatch):
    """msa_pairs_fused_epilogue (default off) on the -s18kp TP 1 path (pairs
    merge, page-major kernel on every prefill step, two 256-row calls): the
    kernel's finish masks, unrotates and writes the token-major rows; caches
    and out array_equal to the XLA glue's."""
    from vllm_torchtpu.models.minimax_m3.experimental import plan as model_plan
    from vllm_torchtpu.models.minimax_m3.experimental import variants
    from vllm_torchtpu.models.minimax_m3.experimental.kernels import (
        msa_prefill_pairs_v2,
    )

    assert variants.KNOBS["msa_pairs_fused_epilogue"].default is False
    run, num_real, g = _s18k_case(monkeypatch)
    for slot, value in (
        ("msa_local_heads_pairs_merge", "1"),
        ("msa_prefill_pairs_always", "1"),
    ):
        model_plan.pin_value(slot, value, monkeypatch)
    calls = []
    real = msa_prefill_pairs_v2._pairs_call
    monkeypatch.setattr(
        msa_prefill_pairs_v2,
        "_pairs_call",
        lambda *a, **k: calls.append(k.get("fused_epilogue")) or real(*a, **k),
    )
    want = run()
    model_plan.pin_value("msa_pairs_fused_epilogue", "1", monkeypatch)
    got = run()
    assert calls == [False, False, True, True], calls
    for a, b in zip(want[:-1], got[:-1]):
        np.testing.assert_array_equal(_f32(a), _f32(b))
    want, got = _f32(want[-1]), _f32(got[-1])
    assert got.shape == want.shape
    assert np.abs(want[:num_real]).max() > 0
    assert not got[num_real:].any()  # padding rows select nothing: zeros
    np.testing.assert_array_equal(got, want)


def test_fp4_prerotated_queries_same_bits():
    """pp_prefill_q_prerotate: q and index_q rotated ahead (as the qk norm +
    rope kernel's ``rotate`` emits them) give the same caches and output,
    bit for bit, as the op's own rotations of the plain queries."""
    rng, num_tokens, _, meta = _setup(9)
    x = _inputs(rng, num_tokens)
    nibbles = rng.integers(0, 16, (PAGES, PAGE, 2 * G * D))
    index_nib = rng.integers(0, 16, (PAGES, PAGE, D))
    index_scales = rng.uniform(0.05, 0.2, (PAGES, PAGE)).astype(np.float32)
    scales = rng.uniform(0.05, 0.2, (PAGES, msa_fp4.scale_rows(G), PAGE)).astype(
        np.float32
    )

    def run(q, iq, prerotated):
        return msa_local_heads.msa_forward_local_heads(
            q,
            x["k"],
            x["v"],
            iq,
            x["ik"],
            msa_fp4.pack_rows(jnp.asarray(nibbles)),
            msa_fp4.pack_rows(jnp.asarray(index_nib), scales=jnp.asarray(index_scales)),
            *meta,
            sm_scale=SCALE,
            topk=TOPK,
            scale_cache=jnp.asarray(scales),
            queries_prerotated=prerotated,
            interpret=True,
            **CONFIG,
        )

    ref = run(x["q"], x["iq"], False)
    got = run(
        msa_fp4.rotate_queries(x["q"]), msa_fp4.rotate_queries(x["iq"]), True
    )
    for a, b in zip(got, ref, strict=True):
        np.testing.assert_array_equal(_f32(a), _f32(b))


def test_local_heads_tiles_merge_unaligned_stores_dp(monkeypatch):
    """Under decode DP attention a rank's MSA groups hold 16 query heads, so
    8-token prefill tiles store 8 bf16 rows at run-time offsets inside a
    16-row packed tile, which Mosaic rejects (E2003, seen on a TP 1
    local-heads stage). With `dp_plan.active` those stores go through the
    merged window (`_store_unaligned_rows`)."""
    import jax.numpy as jnp

    from vllm_torchtpu.models.minimax_m3.experimental import dp_plan
    from vllm_torchtpu.models.minimax_m3.experimental import plan as model_plan
    from vllm_torchtpu.models.minimax_m3.experimental.kernels import (
        msa_attention_lse as L,
    )

    model_plan.pin_value("dcp_heads_fold_max_tokens", 0, monkeypatch)
    model_plan.pin_value("msa_local_kv_heads", False, monkeypatch)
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
    from vllm_torchtpu.models.minimax_m3.experimental.ops import msa_dp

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
