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
"""CPU Pallas interpret parity of the pipelined TurboQuant sparse-MLA body.

`run_tq_batch_pipelined` (TPU_SPARSE_MLA_TQ_PIPELINE) must give bit for bit
the outputs and log-sum-exps of the bounded `run_tq_batch` loop it replaces on
prefill buckets, on GLM-5.2 shapes (64 heads, 512-dim latent, 64-dim rope),
for every live width, split and joined q, partial rope scale and kv_len (0,
partial, full). The tiles are built exactly as the SparseCore gather lays them
out (two 64-word NoPE tokens per delta-swapped row, four transposed RoPE
tokens per row with the bf16 norm at byte 64). A DCP8 case shards each
token's keys over eight ranks (interleave 4) and checks the log-sum-exp merge
of the per-rank partials against an f32 dequantized reference.
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.mla import kv_cache_utils
from vllm_torchtpu.kernels.mla.sparse import native_sc_gather
from vllm_torchtpu.kernels.mla.sparse import turboquant as sparse_tq
from vllm_torchtpu.layers.core import attention_interface
from vllm_torchtpu.layers.core import turboquant as tq

HEADS = 64
NOPE = 512
ROPE = 64
BATCH = 16
SM_SCALE = (NOPE + ROPE) ** -0.5
TABLES = tq.make_mla_latent_tables()


def _pack_tiles(latent: jax.Array, k_pe: jax.Array) -> tuple[jax.Array, jax.Array]:
    """`[R, 512]` latents + `fp8[R, 64]` rope -> the gathered TQ tile of R keys:
    (u32[R / 2, 128] NoPE rows, u32[R / 4, 128] RoPE rows)."""
    codes, rope_row = attention_interface._tq_pack_sparse_mla_latent(
        latent, k_pe, TABLES
    )
    nw = kv_cache_utils.pack_tokens(codes, tq.MLA_TQ_NOPE_BYTES)  # u32[R, 64]
    rw = kv_cache_utils.pack_tokens(rope_row, 128)  # u32[R, 32]
    x, y = native_sc_gather._delta_swap(
        nw[0::2], nw[1::2], 16, jnp.uint32(0x0000FFFF)
    )
    nope = jnp.concatenate([x, y], axis=-1)
    quads = native_sc_gather.transpose_quad([rw[j::4] for j in range(4)])
    rope = jnp.concatenate(quads, axis=-1)
    return nope, rope


def _make_inputs(seed: int, *, batch: int, rows: int, kv_lens=None, scale=1.0):
    rng = np.random.default_rng(seed)
    outliers = 1 + 3 * (rng.random(NOPE) < 0.02)
    lat = jnp.asarray(
        rng.standard_normal((batch, rows, NOPE)) * outliers * scale, jnp.bfloat16
    )
    k_pe = jnp.asarray(
        rng.standard_normal((batch, rows, ROPE)) * 0.5, jnp.float32
    ).astype(jnp.float8_e4m3fn)
    tiles = [_pack_tiles(lat[b], k_pe[b]) for b in range(batch)]
    nope = jnp.stack([t[0] for t in tiles])
    rope = jnp.stack([t[1] for t in tiles])
    q_nope = jnp.asarray(rng.standard_normal((batch, HEADS, NOPE)), jnp.bfloat16)
    q_pe = jnp.asarray(rng.standard_normal((batch, HEADS, ROPE)), jnp.bfloat16)
    q_pe_128 = jnp.pad(q_pe, ((0, 0), (0, 0), (0, 128 - ROPE)))
    if kv_lens is None:
        kv_lens = rng.integers(0, rows + 1, size=batch)
        kv_lens[0], kv_lens[1], kv_lens[-1] = 0, rows, 1
    return dict(
        lat=lat,
        k_pe=k_pe,
        nope=nope,
        rope=rope,
        q_nope=q_nope,
        q_pe_128=q_pe_128,
        kv_lens=jnp.asarray(kv_lens, jnp.int32),
    )


def _run_body(
    p: dict,
    *,
    pipelined: bool,
    bkv_sz: int,
    rows: int | None,
    split_q: bool,
    rope_scale: float,
    pace: bool | None = None,
    dcp_mask: bool = False,
    race_check: bool = True,
    fuse_qk: bool | None = None,
):
    """Runs `run_tq_batch` / `run_tq_batch_pipelined` over the batch in one
    interpreted grid step; returns (out [B, H, o_dim], lse [B, H, 1])."""
    batch = p["q_nope"].shape[0]
    o_dim = NOPE if split_q else NOPE + 128
    if split_q:
        q_main = p["q_nope"]
    else:
        q_main = jnp.concatenate([p["q_nope"], p["q_pe_128"]], axis=-1)
    args = (q_main[None], p["q_pe_128"][None], p["nope"][None], p["rope"][None])

    def kernel(kv_lens_ref, q_ref, qpe_ref, nope_ref, rope_ref, o_ref, lse_ref):
        def write_blse(batch_idx, m, l_sum):
            lse = m + jnp.log(l_sum)
            if dcp_mask:
                lse = jnp.where(kv_lens_ref[batch_idx] > 0, lse, -jnp.inf)
            lse_ref.at[0, batch_idx][...] = lse

        def load_bq(bi, b):
            return q_ref.at[bi, b][...]

        fn = (
            sparse_tq.run_tq_batch_pipelined if pipelined else sparse_tq.run_tq_batch
        )
        kw = dict(pace=pace) if pipelined else {}
        if fuse_qk is not None:
            kw["fuse_qk"] = fuse_qk
        fn(
            batch_size=batch,
            batch_start_seq_idx=0,
            bi_sem_idx=0,
            bo_sem_idx=0,
            split_q=split_q,
            kv_lens_ref=kv_lens_ref,
            bq_x2_ref=q_ref,
            bq_pe_x2_ref=qpe_ref if split_q else None,
            load_bq=load_bq,
            bkv_nope_x2_ref=nope_ref,
            bkv_rope_x2_ref=rope_ref,
            bo_x2_ref=o_ref,
            write_blse=write_blse,
            bkv_sz=bkv_sz,
            rope_scale=rope_scale,
            sm_scale=SM_SCALE,
            q_dtype=jnp.bfloat16,
            o_dim=o_dim,
            rows=rows,
            **kw,
        )

    def full(a):
        return pl.BlockSpec(a.shape, lambda i, *_: (0,) * a.ndim)

    out_shape = (
        jax.ShapeDtypeStruct((1, batch, HEADS, o_dim), jnp.bfloat16),
        jax.ShapeDtypeStruct((1, batch, HEADS, 1), jnp.float32),
    )
    call = pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(1,),
            in_specs=[full(a) for a in args],
            out_specs=[full(s) for s in out_shape],
        ),
        out_shape=out_shape,
        interpret=pltpu.InterpretParams(detect_races=race_check),
    )
    pltpu.reset_tpu_interpret_mode_state()
    out, lse = jax.block_until_ready(jax.jit(call)(p["kv_lens"], *args))
    if race_check:
        from jax._src.pallas.mosaic.interpret import interpret_pallas_call

        assert not interpret_pallas_call.races.races_found
    return np.asarray(out[0]), np.asarray(lse[0])


def _reference(p: dict, *, rows: int, rope_scale: float):
    """Exact f32 TurboQuant attention from the FP8-level centroids and bf16 norm
    (without intermediate bf16 rounding of `centroid * norm`)."""
    outs, lses = [], []
    for b in range(p["q_nope"].shape[0]):
        codes, norm_bytes = tq.quantize_mla_latent(p["lat"][b], TABLES)
        lo = codes & jnp.uint8(0xF)
        hi = codes >> jnp.uint8(4)
        c_f32 = jnp.concatenate(
            [
                tq._fp8_levels_vreg(lo, jnp.float32),
                tq._fp8_levels_vreg(hi, jnp.float32),
            ],
            axis=-1,
        )
        norm_f32 = tq._bf16_u16_to_f32_vreg(
            norm_bytes[:, :1].astype(jnp.uint32), norm_bytes[:, 1:2].astype(jnp.uint32)
        )
        k_nope = (c_f32 * norm_f32)[:rows]
        k_pe = p["k_pe"][b].astype(jnp.float32)[:rows] * rope_scale
        q_nope = p["q_nope"][b].astype(jnp.float32)
        q_pe = p["q_pe_128"][b, :, :ROPE].astype(jnp.float32)
        s = (q_nope @ k_nope.T + q_pe @ k_pe.T) * SM_SCALE
        kv_len = int(p["kv_lens"][b])
        s = jnp.where(jnp.arange(rows)[None, :] < kv_len, s, -jnp.inf)
        m = jnp.max(s, axis=-1, keepdims=True)
        e = jnp.exp(s - m)
        outs.append((e @ k_nope) / jnp.sum(e, axis=-1, keepdims=True))
        lses.append(m + jnp.log(jnp.sum(e, axis=-1, keepdims=True)))
    return np.asarray(jnp.stack(outs)), np.asarray(jnp.stack(lses))


def _assert_bitwise(a, b):
    a, b = np.asarray(a), np.asarray(b)
    assert a.shape == b.shape and a.dtype == b.dtype
    view = np.uint16 if a.dtype.itemsize == 2 else np.uint32
    np.testing.assert_array_equal(a.view(view), b.view(view))


@pytest.mark.parametrize(
    ("bkv_sz", "rows", "split_q", "rope_scale"),
    [
        pytest.param(128, None, True, 1.0, id="w128"),
        pytest.param(512, 192, True, 1.0, id="w192_of_512"),
        pytest.param(512, 256, True, 0.8, id="w256_of_512_kscale"),
        pytest.param(512, 384, True, 1.0, id="w384_of_512"),
        pytest.param(512, None, True, 1.0, id="w512"),
        pytest.param(256, None, False, 1.0, id="joined_q_w256"),
    ],
)
def test_pipelined_matches_loop_bitwise(bkv_sz, rows, split_q, rope_scale):
    width = bkv_sz if rows is None else rows
    p = _make_inputs(7 + width, batch=BATCH, rows=bkv_sz)
    p["kv_lens"] = jnp.minimum(p["kv_lens"], width)
    common = dict(bkv_sz=bkv_sz, rows=rows, split_q=split_q, rope_scale=rope_scale)
    out_loop, lse_loop = _run_body(p, pipelined=False, **common)
    for pace in (False, True):
        out_pipe, lse_pipe = _run_body(p, pipelined=True, pace=pace, **common)
        _assert_bitwise(out_pipe, out_loop)
        _assert_bitwise(lse_pipe, lse_loop)
    # Against the exact f32 dequantized reference (live tokens only).
    want, want_lse = _reference(p, rows=width, rope_scale=rope_scale)
    live = np.asarray(p["kv_lens"]) > 0
    got = out_pipe[live, :, :NOPE].astype(np.float32)
    np.testing.assert_allclose(got, want[live], atol=3e-2, rtol=3e-2)
    np.testing.assert_allclose(lse_pipe[live], want_lse[live], atol=1e-4, rtol=1e-5)
    cos = np.sum(got * want[live], -1) / (
        np.linalg.norm(got, axis=-1) * np.linalg.norm(want[live], axis=-1)
    )
    assert cos.min() > 0.9999


def test_mxu_norm_extract_exhaustive_all_u16():
    """`_unpack_tq_rope_and_norm_row_mxu` matches `unpack_tq_rope_and_norm`
    bit-for-bit across all 65,536 possible 16-bit bf16 norm bit patterns."""
    u16 = np.arange(65536, dtype=np.uint16)
    lo = (u16 & 0xFF).astype(np.uint8)
    hi = (u16 >> 8).astype(np.uint8)
    rope_bytes = np.zeros((65536, 128), dtype=np.uint8)
    rng = np.random.default_rng(19)
    rope_bytes[:, :ROPE] = rng.integers(0, 0x7F, size=(65536, ROPE), dtype=np.uint8)
    rope_bytes[:, tq.MLA_TQ_NORM_BYTE_OFFSET] = lo
    rope_bytes[:, tq.MLA_TQ_NORM_BYTE_OFFSET + 1] = hi
    rw = kv_cache_utils.pack_tokens(jnp.asarray(rope_bytes), 128)
    quads = native_sc_gather.transpose_quad([rw[j::4] for j in range(4)])
    packed_all = jnp.concatenate(quads, axis=-1)  # u32[16384, 128]

    def kernel(rope_ref, r0_ref, n0_ref, r1_ref, n1_ref):
        r0, n0_col = sparse_tq.unpack_tq_rope_and_norm(rope_ref, 512)
        r1, n1_row = sparse_tq._unpack_tq_rope_and_norm_row_mxu(rope_ref, 512)
        r0_ref[...] = r0
        n0_ref[...] = jnp.swapaxes(n0_col, 0, 1)
        r1_ref[...] = r1
        n1_ref[...] = n1_row

    out_shapes = (
        jax.ShapeDtypeStruct((512, 128), jnp.float8_e4m3fn),
        jax.ShapeDtypeStruct((1, 512), jnp.float32),
        jax.ShapeDtypeStruct((512, 128), jnp.float8_e4m3fn),
        jax.ShapeDtypeStruct((1, 512), jnp.float32),
    )
    fn = jax.jit(
        pl.pallas_call(
            kernel,
            out_shape=out_shapes,
            interpret=pltpu.InterpretParams(detect_races=False),
        )
    )
    for chunk in range(0, 16384, 128):
        r0, n0, r1, n1 = fn(packed_all[chunk : chunk + 128])
        np.testing.assert_array_equal(
            np.asarray(r0.view(jnp.uint8)), np.asarray(r1.view(jnp.uint8))
        )
        np.testing.assert_array_equal(
            np.asarray(n0).view(np.uint32), np.asarray(n1).view(np.uint32)
        )


def test_pipelined_zero_and_full_rows():
    """All-empty and all-full batches (kv_len 0 / bkv_sz everywhere)."""
    for lens in ([0] * BATCH, [128] * BATCH):
        p = _make_inputs(3, batch=BATCH, rows=128, kv_lens=lens)
        common = dict(bkv_sz=128, rows=None, split_q=True, rope_scale=1.0)
        out_loop, lse_loop = _run_body(p, pipelined=False, dcp_mask=True, **common)
        out_pipe, lse_pipe = _run_body(p, pipelined=True, dcp_mask=True, **common)
        _assert_bitwise(out_pipe, out_loop)
        _assert_bitwise(lse_pipe, lse_loop)
        assert not np.isnan(out_pipe).any()
        if lens[0] == 0:
            assert np.all(out_pipe == 0) and np.all(np.isneginf(lse_pipe))


def _owner(pos: np.ndarray, world: int = 8, interleave: int = 4) -> np.ndarray:
    return (pos // interleave) % world


@pytest.mark.parametrize("keys", [512, 2048])
def test_pipelined_dcp8_lse_merge_matches_reference(keys):
    """DCP8 (interleave 4): each rank attends its share of every token's top-k
    with the pipelined body; the log-sum-exp merge of the eight partials
    matches the unsharded f32 reference, and every rank's partial is bitwise
    the loop body's."""
    world, batch = 8, BATCH
    rng = np.random.default_rng(keys)
    ctx = 4 * keys
    lat_all = jnp.asarray(rng.standard_normal((ctx, NOPE)), jnp.bfloat16)
    kpe_all = jnp.asarray(rng.standard_normal((ctx, ROPE)) * 0.5, jnp.float32).astype(
        jnp.float8_e4m3fn
    )
    topk = np.stack([rng.choice(ctx, size=keys, replace=False) for _ in range(batch)])
    per_rank = [[topk[b][_owner(topk[b]) == r] for b in range(batch)] for r in range(world)]
    bkv_sz = max(len(x) for rk in per_rank for x in rk)
    bkv_sz = -(-bkv_sz // 64) * 64
    q_nope = jnp.asarray(rng.standard_normal((batch, HEADS, NOPE)), jnp.bfloat16)
    q_pe = jnp.asarray(rng.standard_normal((batch, HEADS, ROPE)), jnp.bfloat16)
    q_pe_128 = jnp.pad(q_pe, ((0, 0), (0, 0), (0, 128 - ROPE)))
    outs, lses = [], []
    for r in range(world):
        tiles, lens = [], []
        for b in range(batch):
            idx = per_rank[r][b]
            pad = np.zeros(bkv_sz - len(idx), np.int64)  # finite filler rows
            sel = np.concatenate([idx, pad])
            tiles.append(_pack_tiles(lat_all[sel], kpe_all[sel]))
            lens.append(len(idx))
        p = dict(
            nope=jnp.stack([t[0] for t in tiles]),
            rope=jnp.stack([t[1] for t in tiles]),
            q_nope=q_nope,
            q_pe_128=q_pe_128,
            kv_lens=jnp.asarray(lens, jnp.int32),
        )
        common = dict(
            bkv_sz=bkv_sz, rows=None, split_q=True, rope_scale=1.0, dcp_mask=True,
            race_check=(r == 0),
        )
        o_pipe, l_pipe = _run_body(p, pipelined=True, **common)
        o_loop, l_loop = _run_body(p, pipelined=False, **common)
        _assert_bitwise(o_pipe, o_loop)
        _assert_bitwise(l_pipe, l_loop)
        outs.append(o_pipe.astype(np.float32))
        lses.append(l_pipe)
    lse = np.stack(lses)  # [world, B, H, 1]
    big = np.max(lse, axis=0)
    w = np.exp(lse - big)
    merged = np.sum(w * np.stack(outs), axis=0) / np.sum(w, axis=0)
    # Unsharded f32 reference over each token's whole top-k.
    codes, norm_bytes = tq.quantize_mla_latent(lat_all, TABLES)
    k_all = np.asarray(
        tq.dequant_mla_latent_vreg(
            codes, norm_bytes[:, :1], norm_bytes[:, 1:2], TABLES.centroids, jnp.float32
        )
    )
    kpe_f = np.asarray(kpe_all.astype(jnp.float32))
    for b in range(batch):
        k = k_all[topk[b]]
        s = (
            np.asarray(q_nope[b], np.float32) @ k.T
            + np.asarray(q_pe[b], np.float32) @ kpe_f[topk[b]].T
        ) * SM_SCALE
        s = s - s.max(-1, keepdims=True)
        e = np.exp(s)
        want = (e @ k) / e.sum(-1, keepdims=True)
        got = merged[b]
        np.testing.assert_allclose(got, want, atol=3e-2, rtol=3e-2)
        cos = np.sum(got * want, -1) / (
            np.linalg.norm(got, axis=-1) * np.linalg.norm(want, axis=-1)
        )
        assert cos.min() > 0.9999


def test_kernel_flag_plumbs_to_pipelined_body(monkeypatch):
    """`sparse_ragged_paged_attention(turboquant_pipeline=True)` reaches the
    attention body: the pipelined runner is what `run_steps` calls."""
    import inspect

    from vllm_torchtpu.kernels.mla.sparse import kernel as sparse_kernel

    sig = inspect.signature(sparse_kernel.sparse_ragged_paged_attention)
    assert sig.parameters["turboquant_pipeline"].default is False
    assert "turboquant_pipeline" in inspect.signature(
        sparse_kernel.sparse_attention_chunk
    ).parameters
    assert "turboquant_pipeline" in inspect.signature(
        sparse_kernel._attention_kernel
    ).parameters
    src = inspect.getsource(sparse_kernel._attention_kernel)
    assert "run_tq_batch_pipelined" in src


def test_env_flag_default_and_decode_gate(monkeypatch):
    from vllm_torchtpu import envs

    monkeypatch.delenv("TPU_SPARSE_MLA_TQ_PIPELINE", raising=False)
    assert envs.TPU_SPARSE_MLA_TQ_PIPELINE is False
    monkeypatch.setenv("TPU_SPARSE_MLA_TQ_PIPELINE", "1")
    assert envs.TPU_SPARSE_MLA_TQ_PIPELINE is True
    src = functools.reduce(
        lambda a, b: a + b,
        [
            __import__("inspect").getsource(attention_interface.sparse_mla_attention_dcp),
        ],
    )
    assert "envs.TPU_SPARSE_MLA_TQ_PIPELINE and not decode_bucket" in src


@pytest.mark.parametrize("pipelined", [False, True])
@pytest.mark.parametrize("split_q", [True, False])
def test_fuse_qk_matches_unfused_loop(pipelined, split_q):
    """Fused K=512 QK matmul (`fuse_qk=True`) matches the unfused `fuse_qk=False`
    reference in both `run_tq_batch` and `run_tq_batch_pipelined`."""
    p = _make_inputs(rows=256, batch=4, seed=42)
    ref_out, ref_lse = _run_body(
        p,
        pipelined=False,
        bkv_sz=256,
        rows=256,
        split_q=split_q,
        rope_scale=1.0,
        fuse_qk=False,
        race_check=False,
    )
    got_out, got_lse = _run_body(
        p,
        pipelined=pipelined,
        bkv_sz=256,
        rows=256,
        split_q=split_q,
        rope_scale=1.0,
        fuse_qk=True,
        race_check=True,
    )
    got_out_f = np.asarray(got_out, np.float32)
    ref_out_f = np.asarray(ref_out, np.float32)
    got_lse_f = np.asarray(got_lse, np.float32)
    ref_lse_f = np.asarray(ref_lse, np.float32)

    np.testing.assert_allclose(got_out_f, ref_out_f, atol=2e-2, rtol=2e-2)
    np.testing.assert_allclose(got_lse_f[1:], ref_lse_f[1:], atol=2e-2, rtol=2e-2)
    cos = np.sum(got_out_f[1:] * ref_out_f[1:], -1) / (
        np.linalg.norm(got_out_f[1:], axis=-1)
        * np.linalg.norm(ref_out_f[1:], axis=-1)
    )
    assert cos.min() > 0.9999


def test_fuse_qk_flag_plumbing_and_env_gate(monkeypatch):
    """`TPU_SPARSE_MLA_TQ_FUSE_QK` defaults off, gates decode off, and plumbs
    `turboquant_fuse_qk` and the `-fqk` scope suffix through the sparse MLA kernel."""
    import inspect

    from vllm_torchtpu import envs
    from vllm_torchtpu.kernels.mla.sparse import kernel as sparse_kernel

    monkeypatch.delenv("TPU_SPARSE_MLA_TQ_FUSE_QK", raising=False)
    assert envs.TPU_SPARSE_MLA_TQ_FUSE_QK is False
    monkeypatch.setenv("TPU_SPARSE_MLA_TQ_FUSE_QK", "1")
    assert envs.TPU_SPARSE_MLA_TQ_FUSE_QK is True

    sig = inspect.signature(sparse_kernel.sparse_ragged_paged_attention)
    assert sig.parameters["turboquant_fuse_qk"].default is False
    assert (
        inspect.signature(sparse_kernel.sparse_attention_chunk)
        .parameters["turboquant_fuse_qk"]
        .default
        is False
    )
    assert (
        inspect.signature(sparse_kernel._attention_kernel)
        .parameters["turboquant_fuse_qk"]
        .default
        is False
    )
    assert "-fqk" in inspect.getsource(sparse_kernel.sparse_attention_chunk)
    assert "fuse_qk=" in inspect.getsource(sparse_kernel._attention_kernel)
    assert (
        "envs.TPU_SPARSE_MLA_TQ_FUSE_QK and not decode_bucket"
        in inspect.getsource(attention_interface.sparse_mla_attention_dcp)
    )
    assert "envs.TPU_SPARSE_MLA_TQ_FUSE_QK" in inspect.getsource(
        attention_interface.sparse_mla_attention
    )
