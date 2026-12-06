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
"""CPU parity & TPU7x MLIR tests for scatter-free QSA/GDN metadata & composition."""

from __future__ import annotations

from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import AbstractDevice, AbstractMesh, use_abstract_mesh

from vllm_torchtpu import envs as root_envs
from vllm_torchtpu.models.qwen4_exp.experimental import envs as exp_envs
from vllm_torchtpu.models.qwen4_exp.experimental.kernels import pooled_qsa
from vllm_torchtpu.models.qwen4_exp.experimental.kernels.gdn_v3 import (
    config as gdn_config,
)
from vllm_torchtpu.models.qwen4_exp.experimental.kernels.gdn_v3 import (
    metadata as gdn_metadata,
)
from vllm_torchtpu.models.qwen4_exp.experimental.kernels.gdn_v3 import (
    pool_state_source,
)
from vllm_torchtpu.models.qwen4_exp.experimental.kernels.gdn_v3 import (
    wrapper as gdn_wrapper,
)
from vllm_torchtpu.models.qwen4_exp.experimental.kernels.streamindex_topk import (
    metadata as streamidx_metadata,
)


def _tpu7x_mesh() -> AbstractMesh:
    return AbstractMesh((), (), (), abstract_device=AbstractDevice("TPU7x", 1, "tpu"))


def test_scatter_free_env_flags_default_off():
    assert root_envs.VLLM_TPU_GDN_SCATTER_FREE_META is False
    assert exp_envs.VLLM_TPU_GDN_SCATTER_FREE_META is False
    assert root_envs.VLLM_TPU_QSA_SCATTER_FREE_META is False
    assert exp_envs.VLLM_TPU_QSA_SCATTER_FREE_META is False
    assert root_envs.VLLM_TPU_GDN_G1_BODY is False
    assert exp_envs.VLLM_TPU_GDN_G1_BODY is False
    assert root_envs.VLLM_TPU_GDN_PACK_KB3_DMA is False
    assert exp_envs.VLLM_TPU_GDN_PACK_KB3_DMA is False


@pytest.mark.parametrize(
    "seq_lens_vals,q_lens_vals,start_seq,end_seq",
    [
        # Empty range
        ([0] * 16, [0] * 16, 4, 4),
        # Sparse non-empty segments with leading/middle/trailing zero-length seq tiles
        (
            [0, 0, 0, 0, 0, 0, 0, 0, 512, 1024, 0, 0, 0, 0, 0, 0] + [0] * 112,
            [0, 0, 0, 0, 0, 0, 0, 0, 4, 1, 0, 0, 0, 0, 0, 0] + [0] * 112,
            8,
            10,
        ),
        # Multi-chunk mixed decode/verify across 128 sequences
        (
            [1024 + (i % 7) * 512 if i % 3 != 1 else 0 for i in range(128)],
            [4 if i % 4 == 0 else (1 if i % 3 != 1 else 0) for i in range(128)],
            0,
            120,
        ),
        # Tail sequences active only in chunk 2
        (
            [0] * 96 + [2048 + i * 256 for i in range(32)],
            [1] * 96 + [4] * 32,
            0,
            128,
        ),
    ],
)
def test_streamindex_schedule_metadata_cpu_parity(
    monkeypatch, seq_lens_vals, q_lens_vals, start_seq, end_seq
):
    seq_lens = jnp.asarray(seq_lens_vals + [0] * (128 - len(seq_lens_vals)), jnp.int32)
    q_lens = np.asarray(q_lens_vals + [0] * (128 - len(q_lens_vals)), np.int32)
    cu_q_lens = jnp.asarray(np.concatenate([[0], np.cumsum(q_lens)]), jnp.int32)

    kwargs = dict(
        seq_lens=seq_lens,
        cu_q_lens=cu_q_lens,
        start_seq_idx=jnp.asarray(start_seq, jnp.int32),
        end_seq_idx=jnp.asarray(end_seq, jnp.int32),
        bq_sz=4,
        bkv_sz=208,
        pages_per_seq=64,
        page_size=128,
        max_num_tokens=512,
        compression_ratio=4,
        seq_batch_size=8,
        chunk_token_start=(0, 256),
        chunk_tokens=256,
    )

    monkeypatch.setenv("VLLM_TPU_QSA_SCATTER_FREE_META", "0")
    ref = streamidx_metadata.compute_batched_seq_metadata(**kwargs)

    monkeypatch.setenv("VLLM_TPU_QSA_SCATTER_FREE_META", "1")
    cand = streamidx_metadata.compute_batched_seq_metadata(**kwargs)

    for name in ("num_steps", "batch_tile_idx", "bq_idx", "bkv_idx"):
        assert np.array_equal(
            np.asarray(getattr(ref, name)), np.asarray(getattr(cand, name))
        ), name


def test_streamindex_schedule_metadata_tpu7x_scatter_free(monkeypatch):
    xs = (
        jax.ShapeDtypeStruct((128,), jnp.int32),
        jax.ShapeDtypeStruct((129,), jnp.int32),
        jax.ShapeDtypeStruct((), jnp.int32),
        jax.ShapeDtypeStruct((), jnp.int32),
    )

    def _lower(flag: str) -> str:
        monkeypatch.setenv("VLLM_TPU_QSA_SCATTER_FREE_META", flag)
        jax.clear_caches()
        with use_abstract_mesh(_tpu7x_mesh()):
            return (
                jax.jit(
                    lambda s, cu, lo, hi: (
                        streamidx_metadata.compute_batched_seq_metadata(
                            seq_lens=s,
                            cu_q_lens=cu,
                            start_seq_idx=lo,
                            end_seq_idx=hi,
                            bq_sz=4,
                            bkv_sz=208,
                            pages_per_seq=64,
                            page_size=128,
                            max_num_tokens=512,
                            compression_ratio=4,
                            seq_batch_size=8,
                            chunk_token_start=(0, 256),
                            chunk_tokens=256,
                        )
                    )
                )
                .trace(*xs)
                .lower(lowering_platforms=("tpu",))
                .as_text()
            )

    off_mlir = _lower("0")
    on_mlir = _lower("1")
    assert "stablehlo.scatter" in off_mlir
    assert "stablehlo.scatter" not in on_mlir
    assert "sparsecore" not in on_mlir.lower()


def test_streamindex_large_c128_chunked_tpu7x_scatter_free(monkeypatch):
    """Ensure c128-scale schedules (max_steps > 8192) tile without scatter."""
    seq_lens = jnp.asarray(
        [77825 if i % 2 == 0 else 4096 for i in range(128)], jnp.int32
    )
    q_lens = np.asarray([4 if i < 64 else 1 for i in range(128)], np.int32)
    cu_q_lens = jnp.asarray(np.concatenate([[0], np.cumsum(q_lens)]), jnp.int32)
    kwargs = dict(
        seq_lens=seq_lens,
        cu_q_lens=cu_q_lens,
        start_seq_idx=jnp.asarray(0, jnp.int32),
        end_seq_idx=jnp.asarray(128, jnp.int32),
        bq_sz=4,
        bkv_sz=208,
        pages_per_seq=640,
        page_size=128,
        max_num_tokens=512,
        compression_ratio=4,
        seq_batch_size=8,
        chunk_token_start=(0, 256),
        chunk_tokens=256,
    )

    monkeypatch.setenv("VLLM_TPU_QSA_SCATTER_FREE_META", "0")
    ref = streamidx_metadata.compute_batched_seq_metadata(**kwargs)
    assert ref.batch_tile_idx.shape[0] > 8192

    monkeypatch.setenv("VLLM_TPU_QSA_SCATTER_FREE_META", "1")
    cand = streamidx_metadata.compute_batched_seq_metadata(**kwargs)
    for name in ("num_steps", "batch_tile_idx", "bq_idx", "bkv_idx"):
        assert np.array_equal(
            np.asarray(getattr(ref, name)), np.asarray(getattr(cand, name))
        ), name

    xs = (
        jax.ShapeDtypeStruct((128,), jnp.int32),
        jax.ShapeDtypeStruct((129,), jnp.int32),
        jax.ShapeDtypeStruct((), jnp.int32),
        jax.ShapeDtypeStruct((), jnp.int32),
    )
    jax.clear_caches()
    with use_abstract_mesh(_tpu7x_mesh()):
        on_mlir = (
            jax.jit(
                lambda s, cu, lo, hi: streamidx_metadata.compute_batched_seq_metadata(
                    seq_lens=s,
                    cu_q_lens=cu,
                    start_seq_idx=lo,
                    end_seq_idx=hi,
                    bq_sz=4,
                    bkv_sz=208,
                    pages_per_seq=640,
                    page_size=128,
                    max_num_tokens=512,
                    compression_ratio=4,
                    seq_batch_size=8,
                    chunk_token_start=(0, 256),
                    chunk_tokens=256,
                )
            )
            .trace(*xs)
            .lower(lowering_platforms=("tpu",))
            .as_text()
        )
    assert "stablehlo.scatter" not in on_mlir
    assert "sparsecore" not in on_mlir.lower()


@pytest.mark.parametrize(
    "t0,size,q_lens,ctx",
    [
        # Zero overlaps
        (100, 128, [0, 4, 4, 0, 1], [100, 200, 300, 0, 50]),
        # Partial overlaps with zero-length gaps
        (0, 128, [0, 4, 0, 1, 4, 0, 4, 1], [10, 20, 30, 40, 50, 60, 70, 80]),
        # Window cuts across request boundaries at t0 > 0
        (8, 16, [5, 0, 6, 4, 4, 10], [100, 0, 200, 300, 400, 500]),
        # Overflow (> size active requests in [t0, t0+size))
        (0, 8, [1] * 16, [100 + i for i in range(16)]),
        # Exact full fit (= size active requests)
        (0, 8, [1] * 8 + [0] * 8, [50 + i for i in range(16)]),
        # Large chunk (> 65536 elements -> tiled branch)
        (
            0,
            640,
            [4 if i % 3 != 0 else 0 for i in range(128)],
            [1000 + i for i in range(128)],
        ),
    ],
)
def test_request_window_cpu_parity(monkeypatch, t0, size, q_lens, ctx):
    starts = jnp.asarray(np.concatenate([[0], np.cumsum(q_lens)]), jnp.int32)
    context = jnp.asarray(ctx, jnp.int32)

    monkeypatch.setenv("VLLM_TPU_QSA_SCATTER_FREE_META", "0")
    ref = pooled_qsa._request_window(t0, size, starts, context)

    monkeypatch.setenv("VLLM_TPU_QSA_SCATTER_FREE_META", "1")
    cand = pooled_qsa._request_window(t0, size, starts, context)

    assert len(ref) == len(cand) == 4
    for i, (r, c) in enumerate(zip(ref, cand)):
        assert np.array_equal(np.asarray(r), np.asarray(c)), f"field {i}"


def test_request_window_tpu7x_scatter_and_sort_free(monkeypatch):
    xs = (
        jax.ShapeDtypeStruct((129,), jnp.int32),
        jax.ShapeDtypeStruct((128,), jnp.int32),
    )

    def _lower(flag: str) -> str:
        monkeypatch.setenv("VLLM_TPU_QSA_SCATTER_FREE_META", flag)
        jax.clear_caches()
        with use_abstract_mesh(_tpu7x_mesh()):
            return (
                jax.jit(lambda st, cx: pooled_qsa._request_window(0, 128, st, cx))
                .trace(*xs)
                .lower(lowering_platforms=("tpu",))
                .as_text()
            )

    off_mlir = _lower("0")
    on_mlir = _lower("1")
    assert off_mlir != on_mlir
    assert "stablehlo.scatter" not in on_mlir
    assert "stablehlo.sort" not in on_mlir
    assert "sparsecore" not in on_mlir.lower()


@pytest.mark.parametrize(
    "q_lens_vals,start_seq,end_seq,tile_sized",
    [
        ([0] * 16, 0, 0, False),
        ([0, 4, 0, 1, 0, 3, 2, 0] + [0] * 56, 0, 8, False),
        ([0, 16, 0, 4, 0, 8, 1, 0] + [0] * 56, 1, 7, True),
        ([4 if i % 5 != 0 else 0 for i in range(64)], 4, 60, False),
        # Tiled branch (> 65536 elements)
        ([4 if i % 2 == 0 else 0 for i in range(128)], 0, 128, False),
    ],
)
def test_gdn_per_seq_metadata_cpu_parity(
    monkeypatch, q_lens_vals, start_seq, end_seq, tile_sized
):
    max_seqs = len(q_lens_vals)
    q_lens = np.asarray(q_lens_vals, np.int32)
    q_loc = jnp.asarray(np.concatenate([[0], np.cumsum(q_lens)]), jnp.int32)
    seq_lens = jnp.asarray(q_lens + 100, jnp.int32)
    state_indices = jnp.arange(1, max_seqs + 1, dtype=jnp.int32)
    read_offsets = jnp.zeros((max_seqs,), dtype=jnp.int32)

    cfg = gdn_config.GDNConfig(
        mode=gdn_config.GDNMode.PER_SEQ,
        dtypes=gdn_config.Dtypes(
            jnp.dtype(jnp.bfloat16),
            jnp.dtype(jnp.bfloat16),
            jnp.dtype(jnp.float32),
            jnp.dtype(jnp.float32),
            jnp.dtype(jnp.float32),
        ),
        batch_size=512 if max_seqs > 64 else 256,
        dim_size=1280,
        kernel_size=4,
        tile_size=8,
        num_kq_heads=2,
        num_v_heads=6,
        kq_head_dim=128,
        v_head_dim=128,
    )

    monkeypatch.setenv("VLLM_TPU_GDN_SCATTER_FREE_META", "0")
    ref = gdn_metadata.compute_per_seq_metadata(
        cfg,
        seq_lens,
        q_loc,
        state_indices,
        read_offsets,
        start_seq,
        end_seq,
        tile_sized=tile_sized,
    )

    monkeypatch.setenv("VLLM_TPU_GDN_SCATTER_FREE_META", "1")
    cand = gdn_metadata.compute_per_seq_metadata(
        cfg,
        seq_lens,
        q_loc,
        state_indices,
        read_offsets,
        start_seq,
        end_seq,
        tile_sized=tile_sized,
    )

    n = int(ref.num_tiles)
    assert int(cand.num_tiles) == n
    s_idx_cand = np.asarray(cand.p_id_to_s_idx.data)
    assert np.all((s_idx_cand >= 0) & (s_idx_cand < max_seqs))
    if n > 0:
        for field in (
            "p_id_to_s_idx",
            "p_id_to_r_base",
            "p_id_to_r_size",
            "p_id_is_first_tile",
            "p_id_is_last_tile",
        ):
            assert np.array_equal(
                np.asarray(getattr(ref, field).data)[:n],
                np.asarray(getattr(cand, field).data)[:n],
            ), field


def test_gdn_per_seq_metadata_tpu7x_scatter_free(monkeypatch):
    cfg = gdn_config.GDNConfig(
        mode=gdn_config.GDNMode.PER_SEQ,
        dtypes=gdn_config.Dtypes(
            jnp.dtype(jnp.bfloat16),
            jnp.dtype(jnp.bfloat16),
            jnp.dtype(jnp.float32),
            jnp.dtype(jnp.float32),
            jnp.dtype(jnp.float32),
        ),
        batch_size=256,
        dim_size=1280,
        kernel_size=4,
        tile_size=8,
        num_kq_heads=2,
        num_v_heads=6,
        kq_head_dim=128,
        v_head_dim=128,
    )
    xs = (
        jax.ShapeDtypeStruct((64,), jnp.int32),
        jax.ShapeDtypeStruct((65,), jnp.int32),
        jax.ShapeDtypeStruct((64,), jnp.int32),
        jax.ShapeDtypeStruct((64,), jnp.int32),
        jax.ShapeDtypeStruct((), jnp.int32),
        jax.ShapeDtypeStruct((), jnp.int32),
    )

    def _lower(flag: str) -> str:
        monkeypatch.setenv("VLLM_TPU_GDN_SCATTER_FREE_META", flag)
        jax.clear_caches()
        with use_abstract_mesh(_tpu7x_mesh()):
            return (
                jax.jit(
                    lambda sl, ql, si, ro, s0, s1: (
                        gdn_metadata.compute_per_seq_metadata(
                            cfg, sl, ql, si, ro, s0, s1
                        )
                    )
                )
                .trace(*xs)
                .lower(lowering_platforms=("tpu",))
                .as_text()
            )

    off_mlir = _lower("0")
    on_mlir = _lower("1")
    assert off_mlir != on_mlir
    assert "stablehlo.scatter" not in on_mlir
    assert "sparsecore" not in on_mlir.lower()


def test_gdn_full_decode_combo_tpu7x_lowering(monkeypatch):
    """Verify full Track A GDN decode flag composition under TPU7x lowering."""
    monkeypatch.setenv("VLLM_TPU_GDN_G1_BODY", "1")
    monkeypatch.setenv("VLLM_TPU_GDN_PACK_KB3_DMA", "1")
    monkeypatch.setenv("VLLM_TPU_GDN_V3_SINGLE_LAUNCH", "1")
    monkeypatch.setenv("VLLM_TPU_GDN_STEP_KERNEL_METADATA", "1")
    monkeypatch.setenv("VLLM_TPU_GDN_SCATTER_FREE_META", "1")
    monkeypatch.setenv("TPU_ENABLE_GDN_DYNAMIC_TILING", "1")
    monkeypatch.setattr(gdn_wrapper, "logger", mock.MagicMock())
    jax.clear_caches()

    n_kq, n_v, d, ks, dim = 2, 6, 128, 4, 1280
    f32 = jnp.dtype(jnp.float32)
    bf16 = jnp.dtype(jnp.bfloat16)
    pool = jax.ShapeDtypeStruct((200, 128, 8, 128), jnp.float8_e4m3fn)
    plan = pool_state_source.v3_state_source(
        pool,
        split=4,
        ssm_ntok=384,
        conv_tok0=384,
        conv_ntok=16,
        conv_dim=dim,
        n_v=n_v,
        d_k=d,
        d_v=d,
        kernel_size=ks,
        recurrent_state_dtype=f32,
        conv_state_dtype=f32,
        log_positions=3,
        n_kq=n_kq,
    )
    w, nseq, rows = 4, 128, 256
    xs = [
        jax.ShapeDtypeStruct((rows, dim), bf16),
        jax.ShapeDtypeStruct((rows, n_v), bf16),
        jax.ShapeDtypeStruct((rows, n_v), bf16),
        pool,
        jax.ShapeDtypeStruct((ks, 1, dim), f32),
        jax.ShapeDtypeStruct((n_v,), f32),
        jax.ShapeDtypeStruct((n_v,), f32),
        jax.ShapeDtypeStruct((nseq + 1,), jnp.int32),
        jax.ShapeDtypeStruct((nseq,), jnp.int32),
        jax.ShapeDtypeStruct((3,), jnp.int32),
        jax.ShapeDtypeStruct((nseq,), jnp.int32),
        jax.ShapeDtypeStruct((nseq,), jnp.int32),
        jax.ShapeDtypeStruct((nseq, w), jnp.int32),
    ]
    with use_abstract_mesh(_tpu7x_mesh()):
        hlo = (
            jax.jit(
                lambda *a: gdn_wrapper.fused_conv1d_gdn(
                    a[0],
                    a[1],
                    a[2],
                    None,
                    None,
                    a[4],
                    None,
                    a[5],
                    a[6],
                    a[7],
                    a[8],
                    a[9],
                    a[10],
                    a[11],
                    a[12],
                    n_kq=n_kq,
                    n_v=n_v,
                    d_k=d,
                    d_v=d,
                    kernel_size=ks,
                    state_source=a[3],
                    state_plan=plan,
                    num_spec_tokens=3,
                    conv_weight_kmajor=True,
                    batched_only=False,
                    decode_tile_size=8,
                    factored_window=True,
                    lean_glue=True,
                )
            )
            .trace(*xs)
            .lower(lowering_platforms=("tpu",))
            .as_text()
        )
    assert "_both_segments_kernel" in hlo or "fused_conv1d_gdn" in hlo
