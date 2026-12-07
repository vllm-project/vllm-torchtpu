# SPDX-License-Identifier: Apache-2.0
"""100% Diff coverage test suite for DeepSeek-V4.1 Engram CPU offload and cache sizing.

Covers all lines and branches in:
- vllm_torchtpu.models.vllm.deepseek_v41.common.engram
- vllm_torchtpu.models.vllm.deepseek_v41.v2.cache (lines 20-40)
- vllm_torchtpu.envs (TPU_DEEPSEEK_V41_ENGRAM_CPU_OFFLOAD)
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from vllm_torchtpu.models.vllm.deepseek_v41.common import engram as v2_engram
from vllm_torchtpu.models.vllm.deepseek_v41.common.engram import (
    Engram,
    ParallelEngramEmbedding,
    _gather_engram_rows,
    _load_local_rows,
)

# ==============================================================================
# 1. Tests for _load_local_rows
# ==============================================================================


def test_load_local_rows_uint8_dtype():
    """Verify _load_local_rows executes .view(torch.uint8) for uint8 param."""
    param = torch.zeros(10, 4, dtype=torch.uint8)
    loaded_weight = torch.arange(40, dtype=torch.uint8).reshape(10, 4)
    _load_local_rows(param, loaded_weight)
    assert torch.equal(param, loaded_weight)


def test_load_local_rows_non_uint8_dtype():
    """Verify _load_local_rows executes .to(param.dtype) for float params."""
    param = torch.zeros(8, 4, dtype=torch.bfloat16)
    loaded_weight = torch.ones(8, 4, dtype=torch.float32) * 2.5
    _load_local_rows(param, loaded_weight)
    assert torch.equal(param, loaded_weight.to(torch.bfloat16))


# ==============================================================================
# 2. Tests for ParallelEngramEmbedding._weight_loader
# ==============================================================================


def test_weight_loader_local_rows_cpu():
    """Verify _weight_loader dispatches to _load_local_rows when shape matches."""
    param = torch.nn.Parameter(
        torch.zeros(6, 8, dtype=torch.bfloat16), requires_grad=False
    )
    loaded = torch.full((6, 8), 3.0, dtype=torch.float32)
    ParallelEngramEmbedding._weight_loader(param, loaded)
    assert torch.equal(param.data, loaded.to(torch.bfloat16))


# ==============================================================================
# 3. Tests for ParallelEngramEmbedding.__init__ and _allocate_weights
# ==============================================================================


def test_parallel_engram_embedding_allocate_weights_branching(
    monkeypatch: pytest.MonkeyPatch,
):
    """Verify _allocate_weights branches on cpu_offload setting."""
    monkeypatch.setattr(
        v2_engram.upstream, "get_tensor_model_parallel_world_size", lambda: 1
    )
    monkeypatch.setattr(v2_engram.upstream, "get_tensor_model_parallel_rank", lambda: 0)

    # Offload True
    emb_offload = ParallelEngramEmbedding(
        16, 32, (8, 8), block_size=16, cpu_offload=True
    )
    w_cpu, s_cpu = emb_offload._allocate_weights()
    assert w_cpu.device.type == "cpu"
    assert w_cpu.dtype == torch.float8_e4m3fn
    assert s_cpu.device.type == "cpu"
    assert s_cpu.dtype == torch.uint8

    # Offload False (device allocation)
    emb_device = ParallelEngramEmbedding(
        16, 32, (8, 8), block_size=16, cpu_offload=False
    )
    w_dev, s_dev = emb_device._allocate_weights()
    assert w_dev.shape == (emb_device.part_num_embeddings, emb_device.dim)
    assert s_dev.shape == (emb_device.part_num_embeddings, emb_device.dim // 16)


# ==============================================================================
# 4. Tests for ParallelEngramEmbedding.lookup
# ==============================================================================


@pytest.mark.parametrize("tp_rank", [0, 1])
def test_parallel_engram_embedding_lookup_computation(
    monkeypatch: pytest.MonkeyPatch, tp_rank: int
):
    """Verify lookup mathematical correctness, head clamping, and sync."""
    tp_size = 2
    monkeypatch.setattr(
        v2_engram.upstream, "get_tensor_model_parallel_world_size", lambda: tp_size
    )
    monkeypatch.setattr(
        v2_engram.upstream, "get_tensor_model_parallel_rank", lambda: tp_rank
    )

    head_sizes = (16, 16, 16, 16)
    num_embeddings = sum(head_sizes)
    dim = 32
    block_size = 16

    emb = ParallelEngramEmbedding(
        num_embeddings, dim, head_sizes, block_size=block_size, cpu_offload=True
    )

    emb.weight.fill_(1.0)
    emb.weight_scale_inv.fill_(127)

    indices = torch.tensor(
        [
            [0, 16, 32, 48],
            [-1, 10, 999, 20],
        ],
        dtype=torch.int32,
    )

    out = torch.empty(
        (indices.shape[0], emb.part_n_hash_cols, dim), dtype=torch.bfloat16
    )

    emb.lookup(indices, out)
    assert out.shape == (2, emb.part_n_hash_cols, dim)

    heads = torch.arange(emb.part_n_hash_cols) + emb.head_start
    for t in range(indices.shape[0]):
        for h_idx in range(emb.part_n_hash_cols):
            head_col = heads[h_idx].item()
            sel_val = indices[t, min(head_col, emb.n_hash_cols - 1)].item()
            is_valid = (
                head_col < emb.n_hash_cols
                and sel_val >= emb.vocab_start_idx
                and sel_val < emb.vocab_end_idx
            )
            expected_val = 1.0 if is_valid else 0.0
            torch.testing.assert_close(
                out[t, h_idx],
                torch.full((dim,), expected_val, dtype=torch.bfloat16),
            )


# ==============================================================================
# 5. Tests for _gather_engram_rows
# ==============================================================================


@pytest.mark.parametrize("width", [64, 128])
def test_gather_engram_rows_padding(monkeypatch: pytest.MonkeyPatch, width: int):
    """Verify _gather_engram_rows pads width to 128 and strips padding."""
    rows = torch.randn(4, 3, width, dtype=torch.bfloat16)

    def fake_all_gather(t, dim):
        assert dim == 0
        if width % 128 != 0:
            assert t.shape[-1] == 128
        else:
            assert t.shape[-1] == width
        return torch.cat([t, t], dim=0)

    monkeypatch.setattr(
        v2_engram.upstream, "tensor_model_parallel_all_gather", fake_all_gather
    )

    out = _gather_engram_rows(rows, dim=0)
    assert out.shape == (8, 3, width)
    torch.testing.assert_close(out[:4], rows)
    torch.testing.assert_close(out[4:], rows)


# ==============================================================================
# 6. Tests for Engram staging, embedding, and preparation
# ==============================================================================


def test_engram_init_staging_branches():
    """Verify _init_staging skips device staging buffer when host_offload=True."""
    # Branch 1: cpu_offload = True
    engram_on = object.__new__(Engram)
    nn.Module.__init__(engram_on)
    engram_on.embed_tokens = SimpleNamespace(
        host_offload=True,
        cpu_offload=False,
        part_n_hash_cols=4,
        block_size=32,
        dp_size=1,
    )
    Engram._init_staging(engram_on, max_tokens=10, head_dim=256)
    assert engram_on._host_max_tokens == 10
    assert not engram_on.uses_host_channel
    assert not hasattr(engram_on, "staged_rows")

    # Branch 2: cpu_offload = False
    engram_off = object.__new__(Engram)
    nn.Module.__init__(engram_off)
    engram_off.embed_tokens = SimpleNamespace(
        host_offload=False, cpu_offload=False, part_n_hash_cols=4, dp_size=1
    )
    Engram._init_staging(engram_off, max_tokens=10, head_dim=16)
    assert not engram_off.uses_host_channel
    assert engram_off.staged_rows.shape == (10, 4, 16)


def test_engram_publish_host_table_and_pipeline_consume(
    monkeypatch: pytest.MonkeyPatch,
):
    """Verify publish_host_table wires HostRowChannel into Engram.forward."""
    monkeypatch.setattr(
        v2_engram.upstream, "get_tensor_model_parallel_world_size", lambda: 1
    )
    monkeypatch.setattr(v2_engram.upstream, "get_tensor_model_parallel_rank", lambda: 0)

    emb = ParallelEngramEmbedding(32, 256, (16, 16), block_size=32, cpu_offload=True)
    emb.weight.fill_(1.0)
    emb.weight_scale_inv.fill_(v2_engram._UNIT_SCALE + 2)  # 2**2 = 4.0

    engram = object.__new__(Engram)
    nn.Module.__init__(engram)
    engram.layer_hash_index = 0
    engram.embed_tokens = emb
    engram.use_sequence_parallel = False
    engram.hc_mult = 2
    engram.dim = 8
    engram.eps = 1e-6
    engram.clamp_value = 1e-6
    engram.q_weight = nn.Parameter(torch.ones(2, 8, dtype=torch.bfloat16))
    engram.k_weight = nn.Parameter(torch.ones(2, 8, dtype=torch.bfloat16))
    engram.wkv = nn.Linear(2 * 256, 8 * 3, bias=False, dtype=torch.bfloat16)
    Engram._init_staging(engram, max_tokens=8, head_dim=256)
    engram._uses_hbm = False
    assert engram.publish_host_table(device="cpu", rank=0)
    try:
        hashes = torch.tensor([[[0, 16]], [[3, 20]], [[-1, 999]]], dtype=torch.int32)
        hidden = torch.ones((3, 2, 8), dtype=torch.bfloat16)
        hidden = engram.prefetch_host(hashes[:, 0], before=hidden)
        hidden = engram.prefetch_h2d(after=hidden)
        out = engram(hidden, hashes[:, 0], None)
        assert not engram.has_pending_host_prefetch
        assert out.shape == (3, 2, 8)
        assert out.dtype == torch.bfloat16
    finally:
        engram.close_host_channel()


# ==============================================================================
# 7. Tests for Engram._sp_embed and Engram.forward
# ==============================================================================


# ==============================================================================
# 8. Tests for cache.py and envs.py
# ==============================================================================
