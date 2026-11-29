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
"""Tests for Qwen4Exp QSA against the HF reference math."""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch

from vllm_torchtpu import rope_in_graph
from vllm_torchtpu.models.qwen4_exp.ops.qsa import (
    _decode_mrope_positions,
    _encode_mrope_positions,
    _qsa_attention,
    qsa_attention,
)
from vllm_torchtpu.models.qwen4_exp.qsa import _apply_partial_rope

H, KVH, D, DI, IH = 4, 2, 32, 16, 3
RATIO, TOPK = 4, 2
PAGE, PAGES_PER_REQ = 4, 10
ROTARY = 8
SCALE = D**-0.5
_QSA_KWARGS = {
    "num_kv_heads": KVH,
    "compress_ratio": RATIO,
    "topk_blocks": TOPK,
    "scale": SCALE,
    "norm_eps": 1e-6,
}


def _cos_sin(max_pos: int) -> torch.Tensor:
    inv_freq = 1.0 / (1e4 ** (torch.arange(0, ROTARY, 2).float() / ROTARY))
    freqs = torch.arange(max_pos).float()[:, None] * inv_freq
    return torch.cat([freqs.cos(), freqs.sin()], dim=-1)


def _gemma_norm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * (1 + weight)


def _reference(seq, p, k_norm_weight, cos_sin):
    """HF's indexer and masked attention for the query at position p."""
    visible = p + 1
    num_blocks = visible // RATIO
    selected = list(range(visible))
    if num_blocks > 0:
        raw = seq["raw"][: num_blocks * RATIO].view(num_blocks, RATIO, DI)
        pooled = _gemma_norm(raw.mean(1), k_norm_weight)
        starts = torch.arange(num_blocks) * RATIO
        keys = _apply_partial_rope(pooled[:, None], starts, cos_sin)[:, 0]
        scores = torch.relu(seq["iq"][p] @ keys.T).sum(0) / math.sqrt(DI)
        top = scores.topk(min(TOPK, num_blocks)).indices
        selected = [b * RATIO + i for b in top.tolist() for i in range(RATIO)]
        selected += list(range(num_blocks * RATIO, visible))
    idx = torch.tensor(sorted(selected))
    k = seq["k"][idx].repeat_interleave(H // KVH, dim=1)  # [S, H, D]
    v = seq["v"][idx].repeat_interleave(H // KVH, dim=1)
    logits = torch.einsum("hd,shd->hs", seq["q"][p], k) * SCALE
    return torch.einsum("hs,shd->hd", logits.softmax(-1), v)


def _dense(seq, p):
    k = seq["k"][: p + 1].repeat_interleave(H // KVH, dim=1)
    v = seq["v"][: p + 1].repeat_interleave(H // KVH, dim=1)
    logits = torch.einsum("hd,shd->hs", seq["q"][p], k) * SCALE
    return torch.einsum("hs,shd->hd", logits.softmax(-1), v)


def _write_main(pool, tables, req, positions, seq):
    """What ragged paged attention writes: K/V of each kv head at 2h / 2h+1."""
    for p in positions:
        page = tables[req, p // PAGE]
        for h in range(KVH):
            pool[page, p % PAGE, 2 * h, 0, :D] = seq["k"][p, h]
            pool[page, p % PAGE, 2 * h + 1, 0, :D] = seq["v"][p, h]


@pytest.mark.parametrize("block_tile", [4096, 3], ids=["single_tile", "multi_tile"])
@pytest.mark.parametrize(
    "chunks",
    [[[23], [30]], [[11, 1, 1, 10], [7, 9, 1, 13]], [[1] * 23, [20, 10]]],
    ids=["one_step", "mixed", "decode"],
)
def test_any_chunking_matches_reference_math(chunks, block_tile) -> None:
    with jax.default_matmul_precision("highest"):
        _run_any_chunking_matches_reference_math(chunks, block_tile=block_tile)


def _run_any_chunking_matches_reference_math(chunks, *, block_tile: int = 4096) -> None:
    torch.manual_seed(0)
    lengths = [sum(c) for c in chunks]
    seqs = [
        {
            "q": torch.randn(n, H, D),
            "k": torch.randn(n, KVH, D),
            "v": torch.randn(n, KVH, D),
            "iq": torch.randn(n, IH, DI),
            "raw": torch.randn(n, DI),
        }
        for n in lengths
    ]
    k_norm_weight = torch.randn(DI) * 0.1
    cos_sin = _cos_sin(64)
    num_pages = 1 + len(seqs) * PAGES_PER_REQ
    # Request r owns pages 1 + r, 1 + r + 2, ...; page 0 is the null page.
    tables = torch.tensor(
        [
            [1 + r + len(seqs) * i for i in range(PAGES_PER_REQ)]
            for r in range(len(seqs))
        ]
    )
    main_pool = torch.zeros(num_pages, PAGE, 2 * KVH, 1, 128)
    index_pool = jnp.zeros((num_pages, PAGE, 2 * KVH, 1, 128), jnp.float32)
    done = [0] * len(seqs)
    for step in range(max(map(len, chunks))):
        rows = []
        for r, c in enumerate(chunks):
            n = c[step] if step < len(c) else 0
            rows.append(list(range(done[r], done[r] + n)))
            _write_main(main_pool, tables, r, rows[r], seqs[r])
            done[r] += n
        flat = [(r, p) for r in range(len(seqs)) for p in rows[r]]
        pad = 3
        query_start_loc = np.cumsum([0] + [len(x) for x in rows])
        q = torch.stack([seqs[r]["q"][p] for r, p in flat] + [torch.zeros(H, D)] * pad)
        iq = torch.stack(
            [seqs[r]["iq"][p] for r, p in flat] + [torch.zeros(IH, DI)] * pad
        )
        raw = torch.stack(
            [seqs[r]["raw"][p] for r, p in flat] + [torch.zeros(DI)] * pad
        )
        dense = torch.stack(
            [_dense(seqs[r], p) for r, p in flat] + [torch.zeros(H, D)] * pad
        )
        positions = [p for _, p in flat] + [0] * pad
        out, index_pool = _qsa_attention(
            jnp.asarray(q.numpy()),
            jnp.asarray(iq.numpy()),
            jnp.asarray(raw.numpy()),
            jnp.asarray(dense.numpy()),
            jnp.asarray(positions, jnp.int32),
            jnp.asarray(query_start_loc, jnp.int32),
            jnp.asarray(done, jnp.int32),
            jnp.asarray(tables.reshape(-1).numpy(), jnp.int32),
            jnp.asarray(main_pool.numpy()),
            index_pool,
            jnp.asarray(cos_sin.numpy()),
            jnp.asarray(k_norm_weight.numpy()),
            jnp.ones(2, jnp.float32),
            **_QSA_KWARGS,
            token_batch=4,
            block_tile=block_tile,
        )
        out = torch.from_numpy(np.asarray(out))
        for i, (r, p) in enumerate(flat):
            expected = _reference(seqs[r], p, k_norm_weight, cos_sin)
            torch.testing.assert_close(out[i], expected, rtol=1e-5, atol=1e-5)


def test_short_queries_return_dense_output_unchanged() -> None:
    """Steps whose queries all see at most TOPK complete blocks skip the
    sparse path and return dense_out unchanged."""
    torch.manual_seed(1)
    n = (TOPK + 1) * RATIO - 1
    dense = torch.randn(n, H, D)
    out, _ = _qsa_attention(
        jnp.zeros((n, H, D)),
        jnp.zeros((n, IH, DI)),
        jnp.zeros((n, DI)),
        jnp.asarray(dense.numpy()),
        jnp.arange(n, dtype=jnp.int32),
        jnp.asarray([0, n], jnp.int32),
        jnp.asarray([n], jnp.int32),
        jnp.arange(1, 1 + PAGES_PER_REQ, dtype=jnp.int32),
        jnp.zeros((1 + PAGES_PER_REQ, PAGE, 2 * KVH, 1, 128)),
        jnp.zeros((1 + PAGES_PER_REQ, PAGE, 2 * KVH, 1, 128)),
        jnp.asarray(_cos_sin(64).numpy()),
        jnp.zeros(DI),
        jnp.ones(2, jnp.float32),
        **_QSA_KWARGS,
        token_batch=4,
    )
    np.testing.assert_array_equal(np.asarray(out), dense.numpy())


def test_nan_in_unwritten_tail_does_not_reach_output() -> None:
    """Uninitialized fp8 NaNs in masked-out tail slots must not poison output."""
    n = (TOPK + 1) * RATIO
    main_pool = jnp.full(
        (1 + PAGES_PER_REQ, PAGE, 2 * KVH, 1, 128), jnp.nan, dtype=jnp.float8_e4m3fn
    )
    # Write finite values only to the [0, n) positions used by the request.
    slots = jnp.arange(PAGE, PAGE + n)
    flat = main_pool.reshape(-1, 2 * KVH, 1, 128)
    main_pool = (
        flat.at[slots]
        .set(jnp.ones((n, 2 * KVH, 1, 128), dtype=jnp.float8_e4m3fn))
        .reshape(main_pool.shape)
    )
    out, _ = _qsa_attention(
        jnp.ones((n, H, D), dtype=jnp.bfloat16),
        jnp.ones((n, IH, DI), dtype=jnp.bfloat16),
        jnp.ones((n, DI), dtype=jnp.bfloat16),
        jnp.zeros((n, H, D), dtype=jnp.bfloat16),
        jnp.arange(n, dtype=jnp.int32),
        jnp.asarray([0, n], jnp.int32),
        jnp.asarray([n], jnp.int32),
        jnp.arange(1, 1 + PAGES_PER_REQ, dtype=jnp.int32),
        main_pool,
        jnp.zeros((1 + PAGES_PER_REQ, PAGE, 2 * KVH, 1, 128), dtype=jnp.float8_e4m3fn),
        jnp.asarray(_cos_sin(64).numpy()),
        jnp.zeros(DI, dtype=jnp.bfloat16),
        jnp.ones(2, jnp.float32),
        **_QSA_KWARGS,
        token_batch=4,
    )
    assert np.isfinite(np.asarray(out, dtype=np.float32)).all()


def test_mismatched_input_shapes_are_rejected() -> None:
    n = 4
    pool = jnp.zeros((1 + PAGES_PER_REQ, PAGE, 2 * KVH, 1, 128))
    with pytest.raises(ValueError, match="q and dense_out"):
        _qsa_attention(
            jnp.zeros((n, H, D)),
            jnp.zeros((n, IH, DI)),
            jnp.zeros((n, DI)),
            jnp.zeros((n, H, D + 1)),
            jnp.arange(n, dtype=jnp.int32),
            jnp.asarray([0, n], jnp.int32),
            jnp.asarray([n], jnp.int32),
            jnp.arange(1, 1 + PAGES_PER_REQ, dtype=jnp.int32),
            pool,
            pool,
            jnp.asarray(_cos_sin(64).numpy()),
            jnp.zeros(DI),
            jnp.ones(2, jnp.float32),
            **_QSA_KWARGS,
        )


def test_fp8_main_pool_with_kv_scales_matches_reference() -> None:
    """Sparse QSA dequantizes fp8 main_pool K/V with kv_scales accurately."""
    torch.manual_seed(2)
    n = 23
    k_scale, v_scale = 0.5, 0.25
    seq = {
        "q": torch.randn(n, H, D, dtype=torch.bfloat16),
        "k": (torch.randn(n, KVH, D) * 2.0).to(torch.float8_e4m3fn),
        "v": (torch.randn(n, KVH, D) * 2.0).to(torch.float8_e4m3fn),
        "iq": torch.randn(n, IH, DI, dtype=torch.bfloat16),
        "raw": torch.randn(n, DI, dtype=torch.bfloat16),
    }
    k_norm_weight = torch.randn(DI, dtype=torch.bfloat16) * 0.1
    cos_sin = _cos_sin(64)
    num_pages = 1 + PAGES_PER_REQ
    tables = torch.arange(1, num_pages, dtype=torch.int32)
    main_pool = torch.zeros(num_pages, PAGE, 2 * KVH, 1, 128, dtype=torch.float8_e4m3fn)
    _write_main(main_pool, tables[None], 0, range(n), seq)
    index_pool = jnp.zeros((num_pages, PAGE, 2 * KVH, 1, 128), jnp.bfloat16)

    with jax.default_matmul_precision("highest"):
        out, _ = _qsa_attention(
            jnp.asarray(seq["q"].float().numpy(), jnp.bfloat16),
            jnp.asarray(seq["iq"].float().numpy(), jnp.bfloat16),
            jnp.asarray(seq["raw"].float().numpy(), jnp.bfloat16),
            jnp.zeros((n, H, D), jnp.bfloat16),
            jnp.arange(n, dtype=jnp.int32),
            jnp.asarray([0, n], jnp.int32),
            jnp.asarray([n], jnp.int32),
            jnp.asarray(tables.numpy(), jnp.int32),
            jnp.asarray(main_pool.view(torch.uint8).numpy()).view(jnp.float8_e4m3fn),
            index_pool,
            jnp.asarray(cos_sin.numpy()),
            jnp.asarray(k_norm_weight.float().numpy(), jnp.bfloat16),
            jnp.asarray([k_scale, v_scale], jnp.float32),
            **_QSA_KWARGS,
            token_batch=4,
        )
    ref_seq = {
        "q": seq["q"].float(),
        "k": seq["k"].float() * k_scale,
        "v": seq["v"].float() * v_scale,
        "iq": seq["iq"].float(),
        "raw": seq["raw"].float(),
    }
    out_t = torch.from_numpy(np.asarray(out, dtype=np.float32))
    # Positions >= (TOPK + 1) * RATIO - 1 take the sparse path.
    first_sparse = (TOPK + 1) * RATIO - 1
    for p in range(first_sparse, n):
        expected = _reference(ref_seq, p, k_norm_weight.float(), cos_sin)
        torch.testing.assert_close(out_t[p], expected, rtol=2e-2, atol=2e-2)


def test_qsa_attention_op_traces_with_symbolic_fake_tensors() -> None:
    """Static jax_op registration traces cleanly under symbolic FakeTensorMode."""
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.fx.experimental.symbolic_shapes import ShapeEnv

    shape_env = ShapeEnv()
    with FakeTensorMode(shape_env=shape_env):
        num_tokens = shape_env.create_unbacked_symint()
        q = torch.empty((num_tokens, H, D), dtype=torch.bfloat16)
        dense_out = torch.empty((num_tokens, H, D), dtype=torch.bfloat16)
        pool = torch.empty(
            (1 + PAGES_PER_REQ, PAGE, 2 * KVH, 1, 128), dtype=torch.bfloat16
        )
        index_pool = torch.empty_like(pool)
        out = qsa_attention(
            q=q,
            index_q=torch.empty((num_tokens, IH, DI), dtype=torch.bfloat16),
            raw_keys=torch.empty((num_tokens, DI), dtype=torch.bfloat16),
            dense_out=dense_out,
            positions=torch.empty((num_tokens,), dtype=torch.int32),
            query_start_loc=torch.empty((2,), dtype=torch.int32),
            seq_lens=torch.empty((1,), dtype=torch.int32),
            block_tables=torch.empty((PAGES_PER_REQ,), dtype=torch.int32),
            main_pool=pool,
            index_pool=index_pool,
            cos_sin_cache=torch.empty((64, ROTARY), dtype=torch.float32),
            k_norm_weight=torch.empty((DI,), dtype=torch.bfloat16),
            kv_scales=torch.empty((2,), dtype=torch.float32),
            **_QSA_KWARGS,
        )
        assert out.shape == (num_tokens, H, D)
        assert out.dtype == torch.bfloat16


def _multimodal_positions(length: int, *, prefix: int = 3, h: int = 3, w: int = 4):
    """Realistic 3-D M-RoPE [3, length] positions: text -> 2-D image -> text.

    Image tokens share constant temporal coordinate ``prefix`` while varying
    (H, W), and post-image text resumes at ``prefix + max(h, w)``, producing a
    negative mrope_position_delta relative to 1-D logical KV slots.
    """
    t_axis, h_axis, w_axis = [], [], []
    for i in range(min(prefix, length)):
        t_axis.append(i)
        h_axis.append(i)
        w_axis.append(i)
    for r in range(h):
        for c in range(w):
            if len(t_axis) >= length:
                break
            t_axis.append(prefix)
            h_axis.append(prefix + r)
            w_axis.append(prefix + c)
    next_pos = prefix + max(h, w)
    while len(t_axis) < length:
        t_axis.append(next_pos)
        h_axis.append(next_pos)
        w_axis.append(next_pos)
        next_pos += 1
    return torch.tensor([t_axis, h_axis, w_axis], dtype=torch.int32)


def _reference_mrope(seq, p, k_norm_weight, cos_sin, mrope_dim_modalities):
    """HF reference QSA math with 3-D M-RoPE block-start coordinates."""
    visible = p + 1
    num_blocks = visible // RATIO
    selected = list(range(visible))
    if num_blocks > 0:
        raw = seq["raw"][: num_blocks * RATIO].view(num_blocks, RATIO, DI)
        pooled = _gemma_norm(raw.mean(1), k_norm_weight)
        starts = seq["pos3"][:, torch.arange(num_blocks) * RATIO]
        keys = _apply_partial_rope(
            pooled[:, None],
            starts,
            cos_sin,
            mrope_dim_modalities=mrope_dim_modalities,
        )[:, 0]
        scores = torch.relu(seq["iq"][p] @ keys.T).sum(0) / math.sqrt(DI)
        top = scores.topk(min(TOPK, num_blocks)).indices
        selected = [b * RATIO + i for b in top.tolist() for i in range(RATIO)]
        selected += list(range(num_blocks * RATIO, visible))
    idx = torch.tensor(sorted(selected))
    k = seq["k"][idx].repeat_interleave(H // KVH, dim=1)
    v = seq["v"][idx].repeat_interleave(H // KVH, dim=1)
    logits = torch.einsum("hd,shd->hs", seq["q"][p], k) * SCALE
    return torch.einsum("hs,shd->hd", logits.softmax(-1), v)


@pytest.mark.parametrize(
    "mrope_modalities",
    [(0, 1, 2, 0), (0, 0, 1, 2)],
    ids=["interleaved", "contiguous"],
)
@pytest.mark.parametrize("block_tile", [4096, 3], ids=["single_tile", "multi_tile"])
@pytest.mark.parametrize(
    "chunks",
    [[[23], [30]], [[11, 1, 1, 10], [7, 9, 1, 13]], [[1] * 23, [20, 10]]],
    ids=["one_step", "mixed", "decode"],
)
def test_mrope_any_chunking_matches_reference_math(
    chunks, block_tile, mrope_modalities
) -> None:
    """3-D M-RoPE sparse QSA matches reference math across chunk boundaries."""
    with jax.default_matmul_precision("highest"):
        torch.manual_seed(7)
        lengths = [sum(c) for c in chunks]
        cos_sin = _cos_sin(64)
        seqs = []
        for idx, n in enumerate(lengths):
            pos3 = _multimodal_positions(n, prefix=2 + idx, h=3, w=4 + idx)
            iq_raw = torch.randn(n, IH, DI)
            iq = _apply_partial_rope(
                iq_raw, pos3, cos_sin, mrope_dim_modalities=mrope_modalities
            )
            seqs.append(
                {
                    "q": torch.randn(n, H, D),
                    "k": torch.randn(n, KVH, D),
                    "v": torch.randn(n, KVH, D),
                    "iq": iq,
                    "raw": torch.randn(n, DI),
                    "pos3": pos3,
                }
            )
        k_norm_weight = torch.randn(DI) * 0.1
        num_pages = 1 + len(seqs) * PAGES_PER_REQ
        tables = torch.tensor(
            [
                [1 + r + len(seqs) * i for i in range(PAGES_PER_REQ)]
                for r in range(len(seqs))
            ]
        )
        main_pool = torch.zeros(num_pages, PAGE, 2 * KVH, 1, 128)
        index_pool = jnp.zeros((num_pages, PAGE, 2 * KVH, 1, 128), jnp.float32)
        done = [0] * len(seqs)
        for step in range(max(map(len, chunks))):
            rows = []
            for r, c in enumerate(chunks):
                n = c[step] if step < len(c) else 0
                rows.append(list(range(done[r], done[r] + n)))
                _write_main(main_pool, tables, r, rows[r], seqs[r])
                done[r] += n
            flat = [(r, p) for r in range(len(seqs)) for p in rows[r]]
            pad = 3
            query_start_loc = np.cumsum([0] + [len(x) for x in rows])
            q = torch.stack(
                [seqs[r]["q"][p] for r, p in flat] + [torch.zeros(H, D)] * pad
            )
            iq = torch.stack(
                [seqs[r]["iq"][p] for r, p in flat] + [torch.zeros(IH, DI)] * pad
            )
            raw = torch.stack(
                [seqs[r]["raw"][p] for r, p in flat] + [torch.zeros(DI)] * pad
            )
            dense = torch.stack(
                [_dense(seqs[r], p) for r, p in flat] + [torch.zeros(H, D)] * pad
            )
            pos3 = torch.stack(
                [seqs[r]["pos3"][:, p] for r, p in flat]
                + [torch.zeros(3, dtype=torch.int32)] * pad,
                dim=1,
            )
            out, index_pool = _qsa_attention(
                jnp.asarray(q.numpy()),
                jnp.asarray(iq.numpy()),
                jnp.asarray(raw.numpy()),
                jnp.asarray(dense.numpy()),
                jnp.asarray(pos3.numpy(), jnp.int32),
                jnp.asarray(query_start_loc, jnp.int32),
                jnp.asarray(done, jnp.int32),
                jnp.asarray(tables.reshape(-1).numpy(), jnp.int32),
                jnp.asarray(main_pool.numpy()),
                index_pool,
                jnp.asarray(cos_sin.numpy()),
                jnp.asarray(k_norm_weight.numpy()),
                jnp.ones(2, jnp.float32),
                **_QSA_KWARGS,
                token_batch=4,
                block_tile=block_tile,
                mrope_dim_modalities=mrope_modalities,
            )
            out = torch.from_numpy(np.asarray(out))
            for i, (r, p) in enumerate(flat):
                expected = _reference_mrope(
                    seqs[r], p, k_norm_weight, cos_sin, mrope_modalities
                )
                torch.testing.assert_close(out[i], expected, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize(
    "pool_dtype", [jnp.bfloat16, jnp.float8_e4m3fn, jnp.float32], ids=str
)
def test_mrope_position_nibble_round_trip(pool_dtype) -> None:
    """4-bit nibble encoding survives bf16/fp8 storage without bit corruption."""
    # Covers 0, large positions, every nibble 0..15, and NaN/subnormal byte patterns.
    pos = jnp.asarray(
        [
            [0, 1, 2],
            [1972, 2048, 262144],
            [0x01234567, 0x089ABCDE, 0x7F800001],
            [0x00FF00FF, 0x7FFFFFFF, 0x10203040],
        ],
        dtype=jnp.int32,
    )
    encoded = _encode_mrope_positions(pos, jnp.bfloat16).astype(pool_dtype)
    decoded = _decode_mrope_positions(encoded)
    np.testing.assert_array_equal(np.asarray(decoded), np.asarray(pos))


def test_mrope_with_full_width_index_dim_and_fp8_pool() -> None:
    """3-D M-RoPE works when DI == pool width (no tail columns) and KVH == 1."""
    torch.manual_seed(11)
    n, width, kvh = 20, 32, 1
    modalities = (0, 1, 2, 0)
    cos_sin = _cos_sin(64)
    pos3 = _multimodal_positions(n, prefix=2, h=3, w=4)
    raw = torch.randn(n, width, dtype=torch.bfloat16)
    iq = _apply_partial_rope(
        torch.randn(n, IH, width, dtype=torch.bfloat16),
        pos3,
        cos_sin,
        mrope_dim_modalities=modalities,
    )
    q = torch.randn(n, H, width, dtype=torch.bfloat16)
    k = torch.randn(n, kvh, width, dtype=torch.bfloat16)
    v = torch.randn(n, kvh, width, dtype=torch.bfloat16)
    k_norm_weight = torch.randn(width, dtype=torch.bfloat16) * 0.1
    num_pages = 1 + PAGES_PER_REQ
    tables = torch.arange(1, num_pages, dtype=torch.int32)
    main_pool = torch.zeros(num_pages, PAGE, 2 * kvh, 1, width, dtype=torch.bfloat16)
    for p in range(n):
        page = tables[p // PAGE]
        main_pool[page, p % PAGE, 0, 0, :width] = k[p, 0]
        main_pool[page, p % PAGE, 1, 0, :width] = v[p, 0]
    index_pool = jnp.zeros((num_pages, PAGE, 2 * kvh, 1, width), jnp.float8_e4m3fn)

    # Split mid-block (chunks of 6, 7, 7) to force nibble cache reads on fp8 pool.
    done = 0
    for step_len in (6, 7, 7):
        sl = slice(done, done + step_len)
        done += step_len
        out, index_pool = _qsa_attention(
            jnp.asarray(q[sl].float().numpy(), jnp.bfloat16),
            jnp.asarray(iq[sl].float().numpy(), jnp.bfloat16),
            jnp.asarray(raw[sl].float().numpy(), jnp.bfloat16),
            jnp.zeros((step_len, H, width), jnp.bfloat16),
            jnp.asarray(pos3[:, sl].numpy(), jnp.int32),
            jnp.asarray([0, step_len], jnp.int32),
            jnp.asarray([done], jnp.int32),
            jnp.asarray(tables.numpy(), jnp.int32),
            jnp.asarray(main_pool.float().numpy(), jnp.bfloat16),
            index_pool,
            jnp.asarray(cos_sin.numpy()),
            jnp.asarray(k_norm_weight.float().numpy(), jnp.bfloat16),
            jnp.ones(2, jnp.float32),
            num_kv_heads=kvh,
            compress_ratio=RATIO,
            topk_blocks=TOPK,
            scale=width**-0.5,
            norm_eps=1e-6,
            token_batch=4,
            mrope_dim_modalities=modalities,
        )
        assert np.isfinite(np.asarray(out, dtype=np.float32)).all()


def test_in_graph_cos_sin_matches_table() -> None:
    """InGraphCosSinCache and 1-D inv_freq match precomputed cos_sin_cache."""
    torch.manual_seed(13)
    inv_freq = 1.0 / (1e4 ** (torch.arange(0, ROTARY, 2).float() / ROTARY))
    mscale = 1.15
    freqs = torch.arange(64).float()[:, None] * inv_freq
    table = (torch.cat([freqs.cos(), freqs.sin()], dim=-1) * mscale).to(torch.bfloat16)
    in_graph = rope_in_graph.InGraphCosSinCache(
        segments=(
            rope_in_graph.CosSinSegment(
                0, 64, tuple(float(v) for v in inv_freq.tolist()), mscale=mscale
            ),
        ),
        dtype=torch.bfloat16,
        num_rows=64,
        width=ROTARY,
    )
    modalities = (0, 1, 2, 0)
    pos1 = torch.arange(16, dtype=torch.int32)
    pos3 = _multimodal_positions(16)
    x = torch.randn(16, IH, DI, dtype=torch.bfloat16)

    torch.testing.assert_close(
        _apply_partial_rope(x, pos1, in_graph),
        _apply_partial_rope(x, pos1, table),
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        _apply_partial_rope(x, pos3, in_graph, mrope_dim_modalities=modalities),
        _apply_partial_rope(x, pos3, table, mrope_dim_modalities=modalities),
        rtol=0,
        atol=0,
    )

    # Also verify JAX _qsa_attention with 1-D inv_freq matches 2-D table.
    n = 20
    pos3_n = _multimodal_positions(n)
    q = jnp.asarray(torch.randn(n, H, D).numpy())
    iq = jnp.asarray(torch.randn(n, IH, DI).numpy())
    raw = jnp.asarray(torch.randn(n, DI).numpy())
    dense = jnp.zeros((n, H, D), jnp.float32)
    main_pool = jnp.asarray(
        torch.randn(1 + PAGES_PER_REQ, PAGE, 2 * KVH, 1, 128).numpy()
    )
    tables = jnp.arange(1, 1 + PAGES_PER_REQ, dtype=jnp.int32)
    k_norm = jnp.asarray(torch.randn(DI).numpy() * 0.1)
    common = dict(
        query_start_loc=jnp.asarray([0, n], jnp.int32),
        seq_lens=jnp.asarray([n], jnp.int32),
        block_tables=tables,
        main_pool=main_pool,
        index_pool=jnp.zeros_like(main_pool),
        k_norm_weight=k_norm,
        kv_scales=jnp.ones(2, jnp.float32),
        **_QSA_KWARGS,
        token_batch=4,
        mrope_dim_modalities=modalities,
    )
    out_table, _ = _qsa_attention(
        q,
        iq,
        raw,
        dense,
        jnp.asarray(pos3_n.numpy(), jnp.int32),
        cos_sin=jnp.asarray(table.float().numpy(), jnp.bfloat16),
        **common,
    )
    out_inv, _ = _qsa_attention(
        q,
        iq,
        raw,
        dense,
        jnp.asarray(pos3_n.numpy(), jnp.int32),
        cos_sin=jnp.asarray(inv_freq.numpy(), jnp.float32),
        rope_mscale=mscale,
        rope_cache_dtype="bfloat16",
        **common,
    )
    torch.testing.assert_close(
        torch.from_numpy(np.asarray(out_inv)),
        torch.from_numpy(np.asarray(out_table)),
        rtol=1e-5,
        atol=1e-5,
    )


def test_qsa_attention_op_traces_mrope_with_symbolic_fake_tensors() -> None:
    """3-D M-RoPE [3, T] and in-graph 1-D inv_freq trace under FakeTensorMode."""
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.fx.experimental.symbolic_shapes import ShapeEnv

    shape_env = ShapeEnv()
    with FakeTensorMode(shape_env=shape_env):
        num_tokens = shape_env.create_unbacked_symint()
        q = torch.empty((num_tokens, H, D), dtype=torch.bfloat16)
        dense_out = torch.empty((num_tokens, H, D), dtype=torch.bfloat16)
        pool = torch.empty(
            (1 + PAGES_PER_REQ, PAGE, 2 * KVH, 1, 128), dtype=torch.bfloat16
        )
        out = qsa_attention(
            q=q,
            index_q=torch.empty((num_tokens, IH, DI), dtype=torch.bfloat16),
            raw_keys=torch.empty((num_tokens, DI), dtype=torch.bfloat16),
            dense_out=dense_out,
            positions=torch.empty((3, num_tokens), dtype=torch.int32),
            query_start_loc=torch.empty((2,), dtype=torch.int32),
            seq_lens=torch.empty((1,), dtype=torch.int32),
            block_tables=torch.empty((PAGES_PER_REQ,), dtype=torch.int32),
            main_pool=pool,
            index_pool=torch.empty_like(pool),
            cos_sin_cache=torch.empty((ROTARY // 2,), dtype=torch.float32),
            k_norm_weight=torch.empty((DI,), dtype=torch.bfloat16),
            kv_scales=torch.empty((2,), dtype=torch.float32),
            mrope_dim_modalities=(0, 1, 2, 0),
            rope_mscale=1.0,
            rope_cache_dtype="bfloat16",
            **_QSA_KWARGS,
        )
        assert out.shape == (num_tokens, H, D)
        assert out.dtype == torch.bfloat16


def test_mrope_rejects_missing_modalities() -> None:
    pos3 = _multimodal_positions(4)
    with pytest.raises(ValueError, match="dim modalities"):
        _apply_partial_rope(torch.zeros(4, IH, DI), pos3, _cos_sin(32))
