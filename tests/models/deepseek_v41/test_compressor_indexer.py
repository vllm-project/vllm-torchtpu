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
"""Unit and TPU7x tests for DeepSeek-V4.1 metadata, compressor, and indexer."""

from __future__ import annotations

import inspect
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
import torch.nn as nn
from jax.sharding import Mesh
from vllm.config import set_current_vllm_config
from vllm.forward_context import override_forward_context
from vllm.ir.ops import rms_norm
from vllm.model_executor.layers import rotary_embedding as rope_lib
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.models.deepseek_v41 import attention as upstream_attn
from vllm.models.deepseek_v41 import compressor as compressor_upstream
from vllm.v1.attention.backend import (
    AttentionBackend as VllmAttentionBackend,
)
from vllm.v1.attention.backend import CommonAttentionMetadata, MultipleOf
from vllm.v1.core import kv_cache_planning as kcu
from vllm.v1.kv_cache_interface import (
    CircularBufferSpec,
    KVCacheLayout,
    KVCacheSpec,
    MLAAttentionSpec,
)

from tests.models.deepseek_v41.dsv41_test_utils import (
    GIB_BYTES,
    HIDDEN_SIZE,
    MAIN_HEAD_DIM,
    Q_LORA_RANK,
    ROPE_HEAD_DIM,
)
from tests.models.deepseek_v41.dsv41_test_utils import (
    JaxBackedTensor as _JaxBackedTensor,
)
from tests.models.deepseek_v41.dsv41_test_utils import (
    RunnerTestHarness as _RunnerTestHarness,
)
from tests.models.deepseek_v41.dsv41_test_utils import (
    cpu_trailing_rope as _cpu_trailing_rope,
)
from tests.models.deepseek_v41.dsv41_test_utils import (
    forward_ctx as _forward_ctx,
)
from tests.models.deepseek_v41.dsv41_test_utils import (
    make_attn_meta as _make_attn_meta,
)
from tests.models.deepseek_v41.dsv41_test_utils import (
    make_dsv41_vllm_config as _make_dsv41_vllm_config,
)
from tests.models.deepseek_v41.dsv41_test_utils import (
    ref_paged_indexer_topk as _ref_paged_indexer_topk,
)
from tests.models.deepseek_v41.dsv41_test_utils import (
    ref_paged_indexer_topk_with_candidates as _ref_paged_indexer_topk_with_candidates,
)
from vllm_torchtpu import rope_in_graph_flag
from vllm_torchtpu.layers.adapter.attention import PallasAttentionBackend
from vllm_torchtpu.layers.core.attention_metadata import (
    AttentionMetadataBuilder,
    AttentionMetadataBuilderContext,
)
from vllm_torchtpu.models.deepseek_v41 import cache as cache_mod
from vllm_torchtpu.models.deepseek_v41 import compressor as comp_mod
from vllm_torchtpu.models.deepseek_v41 import indexer as idx_mod
from vllm_torchtpu.models.deepseek_v41 import metadata as meta_mod
from vllm_torchtpu.models.deepseek_v41.cache import (
    ROW_BYTES,
    ROW_WORDS,
    DsV41CacheMixin,
    PagedCacheRows,
)
from vllm_torchtpu.models.deepseek_v41.compressor import (
    CompressorStateCache,
    DeepseekCompressor,
    save_compress_norm,
)
from vllm_torchtpu.models.deepseek_v41.indexer import (
    INDEX_HEAD_DIM,
    DeepseekV41Indexer,
    IndexerCache,
    TpuSparseAttnIndexer,
)
from vllm_torchtpu.models.deepseek_v41.metadata import (
    AttentionBackend,
    active_cache,
    block_table,
    cache_slots,
    gather_cos_sin,
    get_kv_rope_op,
    layer_meta,
    non_replay_write_mask,
    query_token_requests,
    replay_starts,
    rotate_rope,
    token_requests,
)
from vllm_torchtpu.models.deepseek_v41.ops import (
    rope_op as rope_op_mod,
)
from vllm_torchtpu.models.vllm.vllm_model_wrapper_context import (
    set_vllm_model_wrapper_context,
)
from vllm_torchtpu.platforms.tpu_platform import TpuPlatform
from vllm_torchtpu.rope_in_graph import InGraphCosSinCache
from vllm_torchtpu.runner.kv_cache_manager import KVCacheManager


def _cos_sin_table_cpu(rotary: Any) -> torch.Tensor:
    cache: Any = rotary.cos_sin_cache
    if isinstance(cache, torch.Tensor):
        return cache.detach().cpu()
    # Evaluate InGraphCosSinCache on CPU when tpu_rope_in_graph=True.
    return cache.to("cpu")[:]


def _init_module_bf16(module: nn.Module, seed: int) -> None:
    gen = torch.Generator().manual_seed(seed)
    module.to(torch.bfloat16)
    with torch.no_grad():
        for name, param in module.named_parameters():
            if "norm" in name or "weight" not in name:
                param.fill_(1.0)
            else:
                param.copy_(torch.randn(param.shape, generator=gen) * 0.05)


class _DummyMlaCacheLayer(DsV41CacheMixin, AttentionLayerBase):
    def __init__(self, spec: KVCacheSpec | None) -> None:
        super().__init__()
        self.spec = spec
        self.kv_cache = torch.tensor([])

    def get_attn_backend(self) -> type[Any]:
        return AttentionBackend

    def get_kv_cache_spec(self, vllm_config: Any) -> KVCacheSpec | None:
        del vllm_config
        return self.spec


class _PlainDenseCacheLayer(nn.Module):
    def __init__(self, kv_cache: torch.Tensor) -> None:
        super().__init__()
        self.kv_cache = kv_cache


class _DummyRotaryEmb(nn.Module):
    def __init__(self, max_pos: int = 128, rope_dim: int = ROPE_HEAD_DIM) -> None:
        super().__init__()
        self.cos_sin_cache = torch.arange(
            max_pos * rope_dim, dtype=torch.float32
        ).reshape(max_pos, rope_dim)


def _identity_rope_op(inputs: torch.Tensor, cos_sin: torch.Tensor) -> torch.Tensor:
    positions = (cos_sin[:, 0] // cos_sin.shape[-1]).to(inputs.dtype)
    out = inputs.clone()
    out[..., -1] = out[..., -1] + positions.view(
        positions.shape[0], *([1] * (inputs.ndim - 2))
    )
    return out


def test_should_route_metadata_slots_rope_and_replay_windows_when_batched(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rotary = _DummyRotaryEmb(max_pos=10, rope_dim=8)
    seen_cos_sin: list[torch.Tensor] = []

    def _capture_rope(inputs: torch.Tensor, cos_sin: torch.Tensor) -> torch.Tensor:
        seen_cos_sin.append(cos_sin)
        return inputs

    raw_in = torch.zeros((4, 8), dtype=torch.bfloat16)
    rotate_rope(
        raw_in, torch.tensor([-5, 0, 9, 99], dtype=torch.int32), rotary, _capture_rope
    )
    assert len(seen_cos_sin) == 1
    assert torch.equal(
        seen_cos_sin[0],
        rotary.cos_sin_cache[torch.tensor([0, 0, 9, 9], dtype=torch.long)],
    )

    # Verify gather_cos_sin always returns float32 even when InGraphCosSinCache
    # (#3352) is cast to bfloat16 (required by Pallas rope_op's fp32 contract).
    vcfg_rope = _make_dsv41_vllm_config(block_size=16)
    vcfg_rope.additional_config[rope_in_graph_flag.KEY] = True
    with monkeypatch.context() as mp:
        mp.setattr(rope_lib, "_ROPE_DICT", {})
        with set_current_vllm_config(vcfg_rope):
            in_graph_rotary = upstream_attn.build_deepseek_v4_rope(
                vcfg_rope.model_config.hf_config,
                head_dim=MAIN_HEAD_DIM,
                rope_head_dim=ROPE_HEAD_DIM,
                max_position_embeddings=16,
                compress_ratio=1,
            )
        in_graph_rotary.to(torch.bfloat16)
        assert isinstance(in_graph_rotary.cos_sin_cache, InGraphCosSinCache)
        gathered_cs = gather_cos_sin(
            torch.tensor([-2, 0, 5, 99], dtype=torch.int32), in_graph_rotary
        )
        assert gathered_cs.dtype == torch.float32
        assert gathered_cs.shape == (4, ROPE_HEAD_DIM)
        assert torch.equal(
            gathered_cs,
            in_graph_rotary.cos_sin_cache[
                torch.tensor([0, 0, 5, 15], dtype=torch.long)
            ].float(),
        )

    # active_cache returns PagedCacheRows when bound, else dense kv_cache tensor.
    dense_layer = _PlainDenseCacheLayer(torch.ones((2, 4), dtype=torch.bfloat16))
    assert active_cache(dense_layer) is dense_layer.kv_cache

    mla_layer = _DummyMlaCacheLayer(None)
    assert active_cache(mla_layer) is mla_layer.kv_cache
    raw_pool = torch.zeros((4, 4, ROW_WORDS), dtype=torch.int32)
    mla_layer.bind_kv_cache(
        raw_pool,
        raw_cache=raw_pool,
        layout=((4, 4, 256), torch.bfloat16, 4 * ROW_BYTES, 0),
    )
    pcr_null = active_cache(mla_layer)
    assert isinstance(pcr_null, PagedCacheRows) and pcr_null.null_block is True

    # layer_meta handles both dict and direct AttentionMetadata payloads.
    meta_a = _make_attn_meta(
        block_tables=torch.tensor([[1, 2], [0, 3]], dtype=torch.int32),
        seq_lens=torch.tensor([5, 3], dtype=torch.int32),
        query_start_loc=torch.tensor([0, 3, 4], dtype=torch.int32),
    )
    with override_forward_context(_forward_ctx({"layer.a": meta_a})):
        assert layer_meta("layer.a") is meta_a
        assert layer_meta("missing") is None
        assert replay_starts(2, torch.device("cpu")) is None
        assert non_replay_write_mask(
            meta_a, torch.arange(4, dtype=torch.int32), 4
        ).all()
    with override_forward_context(_forward_ctx(meta_a)):
        assert layer_meta("any") is meta_a

    # block_table & query_token_requests / token_requests.
    assert block_table(meta_a).tolist() == [[1, 2], [0, 3]]
    positions = torch.tensor([0, 3, 4, 0, -1, 0], dtype=torch.int32)
    assert query_token_requests(meta_a.query_start_loc, positions).tolist() == [
        0,
        0,
        0,
        1,
        2,
        2,
    ]
    assert token_requests(meta_a, positions).tolist() == [0, 0, 0, 1, 2, 2]

    # Paged slots with null_block=True mask block 0, negative pos, and padded tokens.
    slots_c1 = cache_slots(pcr_null, meta_a, positions, compress_ratio=1, ring=False)
    assert slots_c1.tolist() == [1 * 4 + 0, 1 * 4 + 3, 2 * 4 + 0, -1, -1, -1]

    # OOB raw_cols >= num_cols must return -1 rather than clamping to last block col.
    oob_slots = cache_slots(
        pcr_null,
        meta_a,
        torch.tensor([8, 0, 0, 0], dtype=torch.int32),
        compress_ratio=1,
        ring=False,
    )
    assert oob_slots[0].item() == -1

    # Paged slots with null_block=False allow block 0; compress_ratio=2 scales pos.
    pcr_nonull = PagedCacheRows(
        raw_pool, ((2, 4, 256), torch.bfloat16, 2048, 0), null_block=False
    )
    slots_c2 = cache_slots(pcr_nonull, meta_a, positions, compress_ratio=2, ring=False)
    assert slots_c2.tolist() == [1 * 4 + 0, 1 * 4 + 1, 1 * 4 + 2, 0 * 4 + 0, -1, -1]

    # Ring slots wrap modulo rows_per_page on col 0 and mask null_block=0 and pad rows.
    ring_pos = torch.tensor([0, 7, 9, 2, -1, 0], dtype=torch.int32)
    slots_ring = cache_slots(pcr_null, meta_a, ring_pos, ring=True)
    assert slots_ring.tolist() == [1 * 4 + 0, 1 * 4 + 3, 1 * 4 + 1, -1, -1, -1]

    # Empty seq_lens or zero-width block_tables return all -1.
    empty_seq_meta = _make_attn_meta(
        torch.zeros((2, 2), dtype=torch.int32),
        torch.empty((0,), dtype=torch.int32),
        torch.tensor([0], dtype=torch.int32),
    )
    assert cache_slots(pcr_null, empty_seq_meta, positions).tolist() == [-1] * 6
    zero_col_meta = _make_attn_meta(
        torch.empty((2, 0), dtype=torch.int32),
        torch.tensor([2, 2], dtype=torch.int32),
        torch.tensor([0, 2, 4], dtype=torch.int32),
    )
    assert cache_slots(pcr_null, zero_col_meta, positions).tolist() == [-1] * 6

    # Replay starts & non_replay_write_mask coverage across window and decoder starts.
    win_t = torch.tensor([0, 10], dtype=torch.int32)
    dec_t = torch.tensor([4, 6], dtype=torch.int32)
    rep_meta = _make_attn_meta(
        torch.ones((2, 2), dtype=torch.int32),
        torch.tensor([20, 20], dtype=torch.int32),
        torch.tensor([0, 2, 6], dtype=torch.int32),
    )
    rep_pos = torch.tensor([0, 2, 9, 10, 13, 14], dtype=torch.int32)
    with override_forward_context(
        _forward_ctx(
            meta_a,
            {
                "deepseek_v41_window_starts": torch.empty(0, dtype=torch.int32),
                "deepseek_v41_replay_starts": dec_t,
            },
        )
    ):
        rs_enc = replay_starts(2, torch.device("cpu"), ced_decoder=False)
        rs_dec = replay_starts(2, torch.device("cpu"), ced_decoder=True)
        assert rs_enc is None
        assert rs_dec is not None and rs_dec.tolist() == [4, 6]
        assert (
            non_replay_write_mask(rep_meta, rep_pos, window_size=4).tolist()
            == [True] * 6
        )
    with override_forward_context(
        _forward_ctx(meta_a, {"deepseek_v41_window_starts": win_t})
    ):
        rs_win_enc = replay_starts(2, torch.device("cpu"), ced_decoder=False)
        rs_win_dec = replay_starts(2, torch.device("cpu"), ced_decoder=True)
        assert rs_win_enc is not None and rs_win_enc.tolist() == [0, 10]
        assert rs_win_dec is not None and rs_win_dec.tolist() == [0, 10]
    with override_forward_context(
        _forward_ctx(
            meta_a,
            {"deepseek_v41_window_starts": win_t, "deepseek_v41_replay_starts": dec_t},
        )
    ):
        rs_both_enc = replay_starts(2, torch.device("cpu"), ced_decoder=False)
        rs_both_dec = replay_starts(2, torch.device("cpu"), ced_decoder=True)
        assert rs_both_enc is not None and rs_both_enc.tolist() == [0, 10]
        assert rs_both_dec is not None and rs_both_dec.tolist() == [4, 10]
        mask = non_replay_write_mask(rep_meta, rep_pos, window_size=4)
        # Req 0 has start=0 (all writable); req 1 has start=10 -> [10, 14) skipped.
        assert mask.tolist() == [True, True, True, False, False, True]

    # Shorter replay-start tensors right-pad with 0 (never duplicating the last
    # sequence's non-zero start onto trailing sequences); longer tensors slice.
    with override_forward_context(
        _forward_ctx(
            meta_a,
            {"deepseek_v41_window_starts": torch.tensor([10], dtype=torch.int32)},
        )
    ):
        rs_short = replay_starts(3, torch.device("cpu"), ced_decoder=False)
        assert rs_short is not None and rs_short.tolist() == [10, 0, 0]
    with override_forward_context(
        _forward_ctx(
            meta_a,
            {"deepseek_v41_window_starts": torch.tensor([2, 4, 6], dtype=torch.int32)},
        )
    ):
        rs_long = replay_starts(2, torch.device("cpu"), ced_decoder=False)
        assert rs_long is not None and rs_long.tolist() == [2, 4]


def test_should_reexport_and_forward_kv_rope_op_in_model_layers(
    cpu_dist_ctx: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    del cpu_dist_ctx
    assert meta_mod.get_kv_rope_op is rope_op_mod.get_kv_rope_op
    monkeypatch.setattr(rope_op_mod, "_kv_rope_op_cache", {})

    def _ref_rope_jax(x: jax.Array, cos_sin: jax.Array) -> jax.Array:
        scale = cos_sin[:, :1]
        if x.ndim == 3:
            scale = scale[:, None, :]
        return (x.astype(jnp.float32) + scale).astype(x.dtype)

    monkeypatch.setattr(rope_op_mod, "rope", _ref_rope_jax)

    single_mesh = Mesh(np.array([jax.devices()[0]]), ("data",))
    with set_vllm_model_wrapper_context(mesh=single_mesh):
        op_single = get_kv_rope_op()

        # Verify JAX bridge forwarding through JaxBackedTensor without Pallas.
        x_np = np.arange(2 * 128, dtype=np.float32).reshape(2, 128)
        cs_np = np.arange(2 * 64, dtype=np.float32).reshape(2, 64)
        out = op_single(
            _JaxBackedTensor(jnp.asarray(x_np, dtype=jnp.bfloat16)),
            _JaxBackedTensor(jnp.asarray(cs_np, dtype=jnp.float32)),
        )
        assert isinstance(out, _JaxBackedTensor)
        expected = _ref_rope_jax(
            jnp.asarray(x_np, dtype=jnp.bfloat16),
            jnp.asarray(cs_np, dtype=jnp.float32),
        )
        np.testing.assert_array_equal(
            np.asarray(out.to_numpy(), dtype=np.float32),
            np.asarray(expected, dtype=np.float32),
        )

        # Verify DeepseekCompressor & DeepseekV41Indexer expose kv_rope_op properties.
        assert hasattr(DeepseekCompressor, "kv_rope_op")
        assert hasattr(DeepseekV41Indexer, "kv_rope_op")
        vcfg = _make_dsv41_vllm_config(block_size=16, index_n_heads=4, index_topk=4)
        with set_current_vllm_config(vcfg):
            comp = DeepseekCompressor(
                vllm_config=vcfg,
                compress_ratio=1,
                hidden_size=HIDDEN_SIZE,
                head_dim=MAIN_HEAD_DIM,
                prefix="model.layers.20.attn.compressor",
                k_cache_prefix="model.layers.20.attn",
            )
            idx_cache = IndexerCache(
                INDEX_HEAD_DIM,
                torch.bfloat16,
                "model.layers.20.attn.indexer.k_cache",
                vcfg.cache_config,
                compress_ratio=1,
            )
            idx = DeepseekV41Indexer(
                vllm_config=vcfg,
                config=vcfg.model_config.hf_config,
                hidden_size=HIDDEN_SIZE,
                q_lora_rank=Q_LORA_RANK,
                quant_config=None,
                cache_config=vcfg.cache_config,
                topk_indices_buffer=None,
                compress_ratio=1,
                prefix="model.layers.20.attn.indexer",
                owns_k=False,
                k_cache=idx_cache,
                main_head_dim=MAIN_HEAD_DIM,
            )
        assert comp.kv_rope_op is op_single
        assert idx.kv_rope_op is op_single


def _oracle_pair_compress(
    kv_score_even: torch.Tensor,
    kv_score_odd: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    head_dim = norm_weight.shape[0]
    kv0, s0 = kv_score_even[:, :head_dim].float(), kv_score_even[:, head_dim:].float()
    kv1, s1 = kv_score_odd[:, :head_dim].float(), kv_score_odd[:, head_dim:].float()
    gates = torch.softmax(torch.stack((s0, s1), dim=1), dim=1)
    pooled = gates[:, 0] * kv0 + gates[:, 1] * kv1
    return rms_norm(pooled, norm_weight.float(), eps).to(torch.bfloat16)


def test_should_compress_cold_and_warm_cross_step_pairs_when_running_compressor(
    cpu_dist_ctx: None,
    cpu_cache_ops: list[bool],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    del cpu_dist_ctx, cpu_cache_ops
    assert issubclass(AttentionBackend, VllmAttentionBackend)
    assert not issubclass(AttentionBackend, compressor_upstream.CompressorBackend)
    assert not inspect.isabstract(AttentionBackend)
    assert AttentionBackend.get_name() == "DEEPSEEK_V41_TPU"
    assert AttentionBackend.uses_rpa_smem_page_table is False
    assert AttentionBackend.supports_pcp() is False
    assert AttentionBackend.supports_dcp() is False
    assert AttentionBackend.get_supported_head_sizes() == [128, 512, 1024]
    assert AttentionBackend.supports_head_size(128) is True
    assert AttentionBackend.supports_head_size(512) is True
    assert AttentionBackend.supports_head_size(1024) is True
    assert AttentionBackend.supports_head_size(64) is False
    with pytest.raises(NotImplementedError, match="without AttentionImpl"):
        AttentionBackend.get_impl_cls()
    with pytest.raises(NotImplementedError, match="shared metadata builder"):
        AttentionBackend.get_builder_cls()

    vcfg_none_bs = _make_dsv41_vllm_config(block_size=None)
    vcfg_none_bs.cache_config.block_size = None
    assert AttentionBackend.get_page_size(vcfg_none_bs) == 16
    assert AttentionBackend.get_min_page_size(vcfg_none_bs) == 1
    assert AttentionBackend.get_supported_kernel_block_sizes() == [MultipleOf(1)]
    assert AttentionBackend.supported_kv_cache_layouts() == (KVCacheLayout.BLHNC,)

    vcfg = _make_dsv41_vllm_config(block_size=32)
    assert AttentionBackend.get_page_size(vcfg) == 32
    comp_rope_calls: list[list[int]] = []

    def _spy_comp_rope(inputs: torch.Tensor, cos_sin: torch.Tensor) -> torch.Tensor:
        comp_rope_calls.append((cos_sin[:, 0] // cos_sin.shape[-1]).int().tolist())
        return _identity_rope_op(inputs, cos_sin)

    monkeypatch.setattr(DeepseekCompressor, "kv_rope_op", staticmethod(_spy_comp_rope))

    with set_current_vllm_config(vcfg):
        comp2 = DeepseekCompressor(
            vllm_config=vcfg,
            compress_ratio=2,
            hidden_size=HIDDEN_SIZE,
            head_dim=MAIN_HEAD_DIM,
            rotate=True,
            prefix="model.layers.2.attn.compressor",
            k_cache_prefix="model.layers.2.attn",
        )
        comp1 = DeepseekCompressor(
            vllm_config=vcfg,
            compress_ratio=1,
            hidden_size=HIDDEN_SIZE,
            head_dim=MAIN_HEAD_DIM,
            rotate=True,
            prefix="model.layers.20.attn.compressor",
            k_cache_prefix="model.layers.20.attn",
        )
        real_rotary = upstream_attn.build_deepseek_v4_rope(
            vcfg.model_config.hf_config,
            head_dim=MAIN_HEAD_DIM,
            rope_head_dim=ROPE_HEAD_DIM,
            max_position_embeddings=256,
            compress_ratio=1,
        )
    assert real_rotary.cos_sin_cache.shape == (256, ROPE_HEAD_DIM)
    _init_module_bf16(comp2, 11)
    _init_module_bf16(comp1, 12)

    assert isinstance(comp2.state_cache, CompressorStateCache)
    assert isinstance(comp2.state_cache, DsV41CacheMixin)
    assert comp2.state_cache.get_attn_backend() is AttentionBackend
    assert (
        vcfg.compilation_config.static_forward_context[
            "model.layers.2.attn.compressor.state_cache"
        ]
        is comp2.state_cache
    )
    assert comp1.state_cache is None

    # Before binding state_cache (numel == 0), forward falls back to per-token RMSNorm.
    gen = torch.Generator().manual_seed(42)
    hidden = torch.randn((8, HIDDEN_SIZE), generator=gen, dtype=torch.bfloat16)
    kv_score_all = comp2.project(hidden)
    assert kv_score_all.shape == (8, 2 * MAIN_HEAD_DIM)
    assert kv_score_all.dtype == torch.float32

    # TP > 1 replicates compressor projections identically to TP = 1.
    vcfg_tp4 = _make_dsv41_vllm_config(block_size=32, tp_size=4)
    with set_current_vllm_config(vcfg_tp4):
        comp2_tp4 = DeepseekCompressor(
            vllm_config=vcfg_tp4,
            compress_ratio=2,
            hidden_size=HIDDEN_SIZE,
            head_dim=MAIN_HEAD_DIM,
            rotate=True,
            prefix="model.layers.2.attn.compressor",
            k_cache_prefix="model.layers.2.attn",
        ).to(torch.bfloat16)
    comp2_tp4.load_state_dict(comp2.state_dict())
    assert torch.equal(comp2_tp4.project(hidden), kv_score_all)

    with override_forward_context(_forward_ctx(None)):
        unbound_out = comp2(kv_score_all[:2], torch.tensor([0, 1], dtype=torch.int32))
        assert torch.allclose(
            unbound_out.float(),
            rms_norm(kv_score_all[:2, :MAIN_HEAD_DIM], comp2.norm.weight.float(), 1e-6),
            atol=1e-2,
        )

    # Bind TPU PagedCacheRows to comp2.state_cache (ring_cap=8, state_dim=1024 fp32).
    ring_cap = comp2.state_cache.block_size
    state_raw = torch.zeros((4, ring_cap * 8, ROW_WORDS), dtype=torch.int32)
    comp2.state_cache.bind_kv_cache(
        torch.empty(0),
        raw_cache=state_raw,
        layout=(
            (4, ring_cap, 2 * MAIN_HEAD_DIM),
            torch.float32,
            ring_cap * 8 * ROW_BYTES,
            0,
        ),
    )

    # Step 1 (Cold ring): pos [0..4] on req 0 (block 1) -> pairs (0,1),(2,3), saves 4.
    pos_step1 = torch.tensor([0, 1, 2, 3, 4], dtype=torch.int32)
    meta_step1 = _make_attn_meta(
        block_tables=torch.tensor([[1]], dtype=torch.int32),
        seq_lens=torch.tensor([5], dtype=torch.int32),
        query_start_loc=torch.tensor([0, 5], dtype=torch.int32),
    )
    ctx_map1 = {"model.layers.2.attn.compressor.state_cache": meta_step1}
    with override_forward_context(_forward_ctx(ctx_map1)):
        lat_step1 = comp2(kv_score_all[:5], pos_step1)

    oracle_01 = _oracle_pair_compress(
        kv_score_all[0:1], kv_score_all[1:2], comp2.norm.weight, comp2.rms_norm_eps
    )
    oracle_23 = _oracle_pair_compress(
        kv_score_all[2:3], kv_score_all[3:4], comp2.norm.weight, comp2.rms_norm_eps
    )
    assert torch.allclose(lat_step1[1:2], oracle_01, atol=1e-2, rtol=1e-2)
    assert torch.allclose(lat_step1[3:4], oracle_23, atol=1e-2, rtol=1e-2)

    # Step 2 (Warm cross-step odd start): pos [5, 6, 7] pairs token 5 with cached 4.
    pos_step2 = torch.tensor([5, 6, 7], dtype=torch.int32)
    meta_step2 = _make_attn_meta(
        block_tables=torch.tensor([[1]], dtype=torch.int32),
        seq_lens=torch.tensor([8], dtype=torch.int32),
        query_start_loc=torch.tensor([0, 3], dtype=torch.int32),
    )
    ctx_map2 = {"model.layers.2.attn.compressor.state_cache": meta_step2}
    with override_forward_context(_forward_ctx(ctx_map2)):
        lat_step2 = comp2(kv_score_all[5:8], pos_step2)

    oracle_45 = _oracle_pair_compress(
        kv_score_all[4:5], kv_score_all[5:6], comp2.norm.weight, comp2.rms_norm_eps
    )
    oracle_67 = _oracle_pair_compress(
        kv_score_all[6:7], kv_score_all[7:8], comp2.norm.weight, comp2.rms_norm_eps
    )
    assert torch.allclose(lat_step2[0:1], oracle_45, atol=1e-2, rtol=1e-2)
    assert torch.allclose(lat_step2[2:3], oracle_67, atol=1e-2, rtol=1e-2)

    # Test comp1 and insert_cache across None, missing layer, empty cache, and writes.
    rotary = _DummyRotaryEmb(max_pos=64)
    comp2.insert_cache(None, pos_step1, rotary)
    with override_forward_context(_forward_ctx({})):
        comp2.insert_cache(lat_step1, pos_step1, rotary)

    mla_layer2 = _DummyMlaCacheLayer(None)
    vcfg.compilation_config.static_forward_context["model.layers.2.attn"] = mla_layer2
    mla_meta2 = _make_attn_meta(
        block_tables=torch.tensor([[1, 2]], dtype=torch.int32),
        seq_lens=torch.tensor([6], dtype=torch.int32),
        query_start_loc=torch.tensor([0, 6], dtype=torch.int32),
    )
    with override_forward_context(_forward_ctx({"model.layers.2.attn": mla_meta2})):
        comp2.insert_cache(lat_step1, pos_step1, rotary)

    # Bind FP8 PagedCacheRows to model.layers.2.attn and check T // 2 writes.
    mla_nope = torch.zeros((4, 16, ROW_WORDS), dtype=torch.int32)
    mla_rope = torch.zeros((4, 4, ROW_WORDS), dtype=torch.int32)
    mla_layer2.bind_kv_cache(
        (mla_nope, mla_rope),
        raw_cache=mla_nope,
        layout=((4, 16, MAIN_HEAD_DIM), torch.uint8, 16 * ROW_BYTES, 0),
        rope_pool=mla_rope,
    )
    pos_6 = torch.arange(6, dtype=torch.int32)
    lat_6 = (
        torch.arange(1, 7, dtype=torch.bfloat16)
        .unsqueeze(1)
        .expand(6, MAIN_HEAD_DIM)
        .contiguous()
    )
    with override_forward_context(_forward_ctx({"model.layers.2.attn": mla_meta2})):
        comp2.insert_cache(lat_6, pos_6, rotary)
    # Positions 0..5 with compress_ratio=2 write ONLY odd boundary tokens 1, 3, 5
    # and rotate compressed group j at position (pos // 2) * 2 = [0, 0, 2, 2, 4, 4].
    written_rows = mla_nope[1, :, 0].tolist()
    assert written_rows[:4] == [2, 4, 6, 0]
    assert comp_rope_calls[-1] == [0, 0, 2, 2, 4, 4]

    # Ratio-1 compressor forward + insert_cache writes all T active non-replayed tokens.
    mla_layer20 = _DummyMlaCacheLayer(None)
    mla20_nope = torch.zeros((4, 16, ROW_WORDS), dtype=torch.int32)
    mla20_rope = torch.zeros((4, 4, ROW_WORDS), dtype=torch.int32)
    mla_layer20.bind_kv_cache(
        (mla20_nope, mla20_rope),
        raw_cache=mla20_nope,
        layout=((4, 16, MAIN_HEAD_DIM), torch.uint8, 16 * ROW_BYTES, 0),
        rope_pool=mla20_rope,
    )
    vcfg.compilation_config.static_forward_context["model.layers.20.attn"] = mla_layer20
    with override_forward_context(_forward_ctx({"model.layers.20.attn": mla_meta2})):
        kv1 = comp1.project(hidden[:6])
        lat1 = comp1(kv1, pos_6)
        assert lat1.shape == (6, MAIN_HEAD_DIM)
        comp1.insert_cache(lat_6, pos_6, rotary)
    assert mla20_nope[1, :7, 0].tolist() == [1, 2, 3, 4, 5, 6, 0]
    assert comp_rope_calls[-1] == [0, 1, 2, 3, 4, 5]

    # Passing optional rotary_emb to forward() matches calling insert_cache(lat1, ...).
    mla20_nope.zero_()
    with override_forward_context(_forward_ctx({"model.layers.20.attn": mla_meta2})):
        comp1.insert_cache(lat1, pos_6, rotary)
    expected_nope = mla20_nope.clone()
    mla20_nope.zero_()
    comp_rope_calls.clear()
    with override_forward_context(_forward_ctx({"model.layers.20.attn": mla_meta2})):
        lat1_direct = comp1(kv1, pos_6, rotary_emb=rotary)
    assert torch.equal(lat1_direct, lat1)
    assert torch.equal(mla20_nope, expected_nope)
    assert comp_rope_calls == [[0, 1, 2, 3, 4, 5]]

    # Adjacent positions across a request boundary (req 0 pos=4 -> req 1 pos=5) must
    # NOT pair in-chunk across requests; req 1 must read its own ring state at slot 4.
    boundary_state = torch.zeros((4, 8, 2 * MAIN_HEAD_DIM), dtype=torch.float32)
    boundary_state[2, 4, :MAIN_HEAD_DIM] = 1.25
    boundary_state[2, 4, MAIN_HEAD_DIM:] = 8.0
    kv_boundary = torch.zeros((2, 2 * MAIN_HEAD_DIM), dtype=torch.float32)
    kv_boundary[0, :MAIN_HEAD_DIM] = -9.0
    kv_boundary[0, MAIN_HEAD_DIM:] = 10.0
    kv_boundary[1, :MAIN_HEAD_DIM] = 0.5
    kv_boundary[1, MAIN_HEAD_DIM:] = -8.0
    boundary_out = save_compress_norm(
        kv_boundary,
        torch.tensor([4, 5], dtype=torch.int32),
        boundary_state,
        torch.tensor([1 * 8 + 4, 2 * 8 + 5], dtype=torch.int32),
        comp2.norm.weight,
        comp2.rms_norm_eps,
        2,
        query_start_loc=torch.tensor([0, 1, 2], dtype=torch.int32),
    )
    oracle_req1 = _oracle_pair_compress(
        boundary_state[2, 4:5], kv_boundary[1:2], comp2.norm.weight, comp2.rms_norm_eps
    )
    assert torch.allclose(boundary_out[1:2], oracle_req1, atol=1e-2, rtol=1e-2)

    # Dense Tensor fallback must ignore negative (-1) slot_mapping on even rows.
    dense_neg = torch.zeros((3, 8, 2 * MAIN_HEAD_DIM), dtype=torch.float32)
    save_compress_norm(
        kv_score_all[:2],
        torch.tensor([0, 2], dtype=torch.int32),
        dense_neg,
        torch.tensor([-1, -1], dtype=torch.int32),
        comp2.norm.weight,
        comp2.rms_norm_eps,
        2,
        query_start_loc=torch.tensor([0, 2], dtype=torch.int32),
    )
    assert torch.equal(dense_neg, torch.zeros_like(dense_neg))

    # Direct save_compress_norm with query_start_loc=None and dense state_cache tensor.
    dense_state = torch.zeros((3, 8, 2 * MAIN_HEAD_DIM), dtype=torch.float32)
    direct_out = save_compress_norm(
        kv_score_all[:4],
        torch.tensor([0, 1, 2, 3], dtype=torch.int32),
        dense_state,
        torch.tensor([8, 9, 10, 11], dtype=torch.int32),
        comp2.norm.weight,
        comp2.rms_norm_eps,
        2,
        query_start_loc=None,
    )
    assert torch.allclose(direct_out[1:2], oracle_01, atol=1e-2, rtol=1e-2)
    assert torch.allclose(direct_out[3:4], oracle_23, atol=1e-2, rtol=1e-2)

    # Unsupported compress_ratio values must fail fast rather than silently drop rows.
    for bad_ratio in (0, 4):
        with pytest.raises(NotImplementedError, match="compress_ratio"):
            save_compress_norm(
                kv_score_all[:4],
                torch.tensor([0, 1, 2, 3], dtype=torch.int32),
                dense_state,
                torch.tensor([0, 1, 2, 3], dtype=torch.int32),
                cast(torch.Tensor, comp2.norm.weight),
                comp2.rms_norm_eps,
                bad_ratio,
                query_start_loc=None,
            )

    # Chunk longer than ring_capacity: positions 0, 8, and 16 all hash to ring
    # slot 0 (ring_cap=8). Publish window `token_rows >= req_ends - ring_cap`
    # must prevent older even rows (0, 8) from overwriting position 16 before
    # the next step's odd position 17 reads ring slot 0.
    long_ring_cap = 8
    long_head_dim = 16
    long_state = torch.zeros((2, long_ring_cap, 2 * long_head_dim), dtype=torch.float32)
    long_norm = torch.ones(long_head_dim, dtype=torch.bfloat16)
    gen_long = torch.Generator().manual_seed(77)
    kv_long = torch.randn(
        (2 * long_ring_cap + 1, 2 * long_head_dim), generator=gen_long
    )
    # Amplify positions 0 and 8 so a wrong overwrite would diverge unmistakably.
    kv_long[0] = 50.0
    kv_long[8] = -50.0
    pos_long = torch.arange(2 * long_ring_cap + 1, dtype=torch.int32)
    slots_long = long_ring_cap + (pos_long % long_ring_cap)
    qsl_long = torch.tensor([0, 2 * long_ring_cap + 1], dtype=torch.int32)
    seen_publish_masks: list[torch.Tensor] = []
    real_write_cache = comp_mod.write_cache

    def _spy_write_cache(
        cache: Any,
        slots: torch.Tensor,
        values: torch.Tensor,
        valid: torch.Tensor,
        *,
        after: torch.Tensor | None = None,
    ) -> None:
        seen_publish_masks.append(valid.detach().clone())
        real_write_cache(cache, slots, values, valid, after=after)

    with monkeypatch.context() as mp:
        mp.setattr(comp_mod, "write_cache", _spy_write_cache)
        save_compress_norm(
            kv_long,
            pos_long,
            long_state,
            slots_long,
            long_norm,
            1e-6,
            compress_ratio=2,
            query_start_loc=qsl_long,
        )
    # Publish window `token_rows >= req_ends - ring_cap` (rows 9..16) must
    # exclude older even positions 0..8 so colliding slot-0 writes never occur.
    assert len(seen_publish_masks) == 1
    assert torch.nonzero(seen_publish_masks[0], as_tuple=False).flatten().tolist() == [
        10,
        12,
        14,
        16,
    ]
    assert torch.equal(long_state[1, 0], kv_long[16])
    kv_next = torch.randn((1, 2 * long_head_dim), generator=gen_long)
    out_next = save_compress_norm(
        kv_next,
        torch.tensor([17], dtype=torch.int32),
        long_state,
        torch.tensor([long_ring_cap + 1], dtype=torch.int32),
        long_norm,
        1e-6,
        compress_ratio=2,
        query_start_loc=torch.tensor([0, 1], dtype=torch.int32),
    )
    expected_next = _oracle_pair_compress(kv_long[16:17], kv_next, long_norm, 1e-6)
    assert torch.allclose(out_next, expected_next, atol=1e-2, rtol=1e-2)


def test_should_propagate_cross_step_nan_without_contaminating_even_or_in_chunk_rows(
    cpu_cache_ops: list[bool],
) -> None:
    del cpu_cache_ops
    head_dim = 16
    ring_cap = 8
    dense_state = torch.zeros((4, ring_cap, 2 * head_dim), dtype=torch.float32)
    dense_state[1].fill_(float("nan"))

    kv_score = torch.ones((4, 2 * head_dim), dtype=torch.float32) * 1.5
    positions = torch.tensor([2, 3, 1, 1], dtype=torch.int32)
    slot_mapping = torch.tensor(
        [1 * ring_cap + 2, 1 * ring_cap + 3, 2 * ring_cap + 1, 1 * ring_cap + 1],
        dtype=torch.int32,
    )
    query_start_loc = torch.tensor([0, 2, 3, 4], dtype=torch.int32)
    norm_w = torch.ones(head_dim, dtype=torch.bfloat16)

    out = save_compress_norm(
        kv_score,
        positions,
        dense_state,
        slot_mapping,
        norm_w,
        1e-6,
        compress_ratio=2,
        query_start_loc=query_start_loc,
    )
    assert torch.isfinite(out[:3]).all()
    assert torch.isnan(out[3]).all()


def test_should_match_zeroed_ring_bit_exact_across_chunks_on_unzeroed_nan_paged_ring(
    cpu_cache_ops: list[bool],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify save_compress_norm never reads unwritten ring slots across chunks.

    Even when a newly claimed CircularBufferSpec ring block is filled with FP32
    NaN bit patterns (0x7FC07FC0) and never zeroed, chunk 0 (pos=[0, 1, 2])
    followed by chunk 1 (pos=[3]) produces finite outputs bit-exact with a
    zero-initialized ring block on both eager and torch.compile paths.
    """
    del cpu_cache_ops
    head_dim = 128
    ring_cap = 8
    rows_per_block = ring_cap * (2 * head_dim * 4 // ROW_BYTES)
    layout = ((4, ring_cap, 2 * head_dim), torch.float32, rows_per_block * ROW_BYTES, 0)
    nan_word = int(torch.tensor([0x7FC07FC0], dtype=torch.uint32).view(torch.int32)[0])

    gen = torch.Generator().manual_seed(41)
    kv_chunk0 = torch.randn((3, 2 * head_dim), generator=gen, dtype=torch.float32)
    kv_chunk1 = torch.randn((1, 2 * head_dim), generator=gen, dtype=torch.float32)
    norm_w = torch.ones(head_dim, dtype=torch.bfloat16)
    pos0 = torch.tensor([0, 1, 2], dtype=torch.int32)
    slots0 = torch.tensor([ring_cap + 0, ring_cap + 1, ring_cap + 2], dtype=torch.int32)
    qsl0 = torch.tensor([0, 3], dtype=torch.int32)
    pos1 = torch.tensor([3], dtype=torch.int32)
    slots1 = torch.tensor([ring_cap + 3], dtype=torch.int32)
    qsl1 = torch.tensor([0, 1], dtype=torch.int32)

    def _make_rings() -> tuple[PagedCacheRows, PagedCacheRows]:
        zero_raw = torch.zeros((4, rows_per_block, ROW_WORDS), dtype=torch.int32)
        nan_raw = torch.zeros((4, rows_per_block, ROW_WORDS), dtype=torch.int32)
        nan_raw[1].fill_(nan_word)
        return (
            PagedCacheRows(zero_raw, layout, null_block=True),
            PagedCacheRows(nan_raw, layout, null_block=True),
        )

    # Eager path: chunk 0 -> chunk 1.
    zero_pcr, nan_pcr = _make_rings()
    z_out0 = save_compress_norm(
        kv_chunk0, pos0, zero_pcr, slots0, norm_w, 1e-6, 2, query_start_loc=qsl0
    )
    n_out0 = save_compress_norm(
        kv_chunk0, pos0, nan_pcr, slots0, norm_w, 1e-6, 2, query_start_loc=qsl0
    )
    z_out1 = save_compress_norm(
        kv_chunk1, pos1, zero_pcr, slots1, norm_w, 1e-6, 2, query_start_loc=qsl1
    )
    n_out1 = save_compress_norm(
        kv_chunk1, pos1, nan_pcr, slots1, norm_w, 1e-6, 2, query_start_loc=qsl1
    )
    assert torch.isfinite(n_out0).all() and torch.equal(n_out0, z_out0)
    assert torch.isfinite(n_out1).all() and torch.equal(n_out1, z_out1)

    # Direct callers passing negative padding position (-1, where -1 % 2 == 1)
    # with an active block-1 slot_mapping must not read uninitialized/NaN ring slots.
    _, nan_neg_pcr = _make_rings()
    neg_pos = torch.tensor([-1, 0], dtype=torch.int32)
    nonneg_slots = torch.tensor([ring_cap + 0, ring_cap + 1], dtype=torch.int32)
    neg_out = save_compress_norm(
        kv_chunk0[:2], neg_pos, nan_neg_pcr, nonneg_slots, norm_w, 1e-6, 2
    )
    assert torch.isfinite(neg_out).all()
    expected_row0 = rms_norm(kv_chunk0[:1, :head_dim].float(), norm_w.float(), 1e-6).to(
        torch.bfloat16
    )
    assert torch.equal(neg_out[:1], expected_row0)

    # torch.compile fullgraph path (exercises `after=raw_prev` ordering).
    def _traceable_write(
        bank: torch.Tensor,
        updates: torch.Tensor,
        slots: torch.Tensor,
        *,
        after: torch.Tensor | None = None,
        page_tokens: int = 16,
    ) -> None:
        assert after is not None
        assert page_tokens > 0 and (page_tokens & (page_tokens - 1)) == 0
        sub = bank.view(-1, updates.shape[1])
        loc = slots.long()
        valid = (loc >= 0) & (loc < sub.shape[0])
        safe_loc = loc.masked_fill(~valid, 0)
        merged = torch.where(
            valid.unsqueeze(-1), updates, sub.index_select(0, safe_loc)
        )
        sub.index_copy_(0, safe_loc, merged)

    monkeypatch.setattr(
        cache_mod.cache_op, "dsv41_write_sub_rows_in_place", _traceable_write
    )
    zero_c_pcr, nan_c_pcr = _make_rings()

    def _run_compiled(
        ring: PagedCacheRows,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        def _step(
            kv: torch.Tensor,
            pos: torch.Tensor,
            slots: torch.Tensor,
            qsl: torch.Tensor,
        ) -> torch.Tensor:
            return save_compress_norm(
                kv, pos, ring, slots, norm_w, 1e-6, 2, query_start_loc=qsl
            )

        torch.compiler.reset()
        compiled_step = torch.compile(_step, backend="eager", fullgraph=True)
        out0 = compiled_step(kv_chunk0, pos0, slots0, qsl0)
        out1 = compiled_step(kv_chunk1, pos1, slots1, qsl1)
        return out0, out1

    zc_out0, zc_out1 = _run_compiled(zero_c_pcr)
    nc_out0, nc_out1 = _run_compiled(nan_c_pcr)
    assert torch.isfinite(nc_out0).all() and torch.equal(nc_out0, zc_out0)
    assert torch.isfinite(nc_out1).all() and torch.equal(nc_out1, zc_out1)
    assert torch.equal(nc_out0, z_out0) and torch.equal(nc_out1, z_out1)


def test_should_select_dsv41_allocator_and_skip_dsv4_when_real_caches_registered(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    vcfg = _make_dsv41_vllm_config(block_size=16)
    with pytest.raises(ValueError, match="IndexerCache requires head_dim=128"):
        IndexerCache(64, torch.bfloat16, "bad.dim", vcfg.cache_config)
    with pytest.raises(ValueError, match="IndexerCache requires head_dim=128"):
        IndexerCache(INDEX_HEAD_DIM, torch.float16, "bad.dtype", vcfg.cache_config)

    with set_current_vllm_config(vcfg):
        idx_l2 = IndexerCache(
            INDEX_HEAD_DIM,
            torch.bfloat16,
            "model.layers.2.attn.indexer.k_cache",
            vcfg.cache_config,
            compress_ratio=2,
        )
        idx_l20 = IndexerCache(
            INDEX_HEAD_DIM,
            torch.bfloat16,
            "model.layers.20.attn.indexer.k_cache",
            vcfg.cache_config,
            compress_ratio=1,
        )
        state_l2 = CompressorStateCache(
            state_dim=2 * MAIN_HEAD_DIM,
            dtype=torch.float32,
            prefix="model.layers.2.attn.compressor.state_cache",
        )
        mla_l20 = _DummyMlaCacheLayer(
            MLAAttentionSpec(
                block_size=16,
                num_kv_heads=1,
                head_size=MAIN_HEAD_DIM,
                dtype=torch.uint8,
                tokens_per_state=1,
                cache_dtype_str="fp8",
                alignment=ROW_BYTES,
                model_version="deepseek_v4",
                state_content_bytes=640,
            )
        )
        vcfg.compilation_config.static_forward_context["model.layers.20.attn"] = mla_l20

    assert idx_l2.get_attn_backend() is AttentionBackend
    raw_idx_spec = idx_l2.get_kv_cache_spec(vcfg)
    assert isinstance(raw_idx_spec, MLAAttentionSpec)
    assert raw_idx_spec.alignment == ROW_BYTES
    assert raw_idx_spec.page_size_padded is None

    dsv4_spy = MagicMock(
        side_effect=AssertionError("DsV4KVCacheAllocator must not run")
    )
    monkeypatch.setattr(
        TpuPlatform, "_find_non_ssm_backend", lambda *_a: PallasAttentionBackend
    )

    runner = _RunnerTestHarness(vcfg, torch.device("cpu"))
    mgr = KVCacheManager(runner)
    monkeypatch.setattr(mgr.ds_v4, "_initialize_ds_v4_kv_cache", dsv4_spy)
    specs = mgr.get_kv_cache_spec()
    assert set(specs.keys()) == {
        "model.layers.2.attn.indexer.k_cache",
        "model.layers.20.attn.indexer.k_cache",
        "model.layers.2.attn.compressor.state_cache",
        "model.layers.20.attn",
    }
    groups = kcu.get_kv_cache_groups(vcfg, specs.copy())
    bpb = (
        kcu.get_kv_cache_config_from_groups(vcfg, groups, GIB_BYTES)
        .kv_cache_tensors[0]
        .block_stride
    )
    kv_cfg = kcu.get_kv_cache_config_from_groups(vcfg, groups, bpb * 4)
    mgr.initialize_kv_cache(kv_cfg)

    dsv4_spy.assert_not_called()
    assert getattr(runner, "_kv_block_zeroer", None) is not None
    assert idx_l2.paged_cache_rows is not None
    assert idx_l20.paged_cache_rows is not None
    assert state_l2.paged_cache_rows is not None


def test_should_preserve_3d_pool_identity_and_dyadic_subpages_and_candidates_in_indexer(
    cpu_dist_ctx: None,
    cpu_cache_ops: list[bool],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    del cpu_dist_ctx, cpu_cache_ops
    # 1. IndexerCache fp8_ds_mla alignment and unbound/empty forward behavior.
    vcfg_fp8 = _make_dsv41_vllm_config(block_size=16, index_n_heads=4, index_topk=4)
    vcfg_fp8.cache_config.cache_dtype = "fp8_ds_mla"
    with set_current_vllm_config(vcfg_fp8):
        idx_fp8 = IndexerCache(
            INDEX_HEAD_DIM,
            torch.bfloat16,
            "model.layers.2.attn.indexer.k_cache",
            vcfg_fp8.cache_config,
            compress_ratio=2,
        )
    spec_fp8 = idx_fp8.get_kv_cache_spec(vcfg_fp8)
    assert isinstance(spec_fp8, MLAAttentionSpec)
    assert spec_fp8.alignment == ROW_BYTES
    assert spec_fp8.page_size_padded is None

    vcfg = _make_dsv41_vllm_config(block_size=16, index_n_heads=4, index_topk=4)
    idx_rope_calls: list[tuple[int, list[int]]] = []

    def _spy_idx_rope(inputs: torch.Tensor, cos_sin: torch.Tensor) -> torch.Tensor:
        idx_rope_calls.append(
            (inputs.ndim, (cos_sin[:, 0] // cos_sin.shape[-1]).int().tolist())
        )
        return _identity_rope_op(inputs, cos_sin)

    monkeypatch.setattr(DeepseekV41Indexer, "kv_rope_op", staticmethod(_spy_idx_rope))

    with set_current_vllm_config(vcfg):
        idx_cache = IndexerCache(
            INDEX_HEAD_DIM,
            torch.bfloat16,
            "model.layers.19.attn.indexer.k_cache",
            vcfg.cache_config,
            compress_ratio=2,
        )
        standalone_op = TpuSparseAttnIndexer(idx_cache, topk_tokens=4)
        with override_forward_context(_forward_ctx(None)):
            standalone_out = standalone_op(
                torch.zeros((2, HIDDEN_SIZE), dtype=torch.bfloat16),
                torch.zeros((2, 4, INDEX_HEAD_DIM), dtype=torch.bfloat16),
                torch.tensor([0, 1], dtype=torch.int32),
                torch.ones((2, 4, 1), dtype=torch.float32),
            )
            assert standalone_out.tolist() == [[-1] * 4, [-1] * 4]

        topk_buf = torch.full((8, 4), -9, dtype=torch.int32)
        cand_buf = torch.full((8, 6), -9, dtype=torch.int32)
        producer_idx = DeepseekV41Indexer(
            vllm_config=vcfg,
            config=vcfg.model_config.hf_config,
            hidden_size=HIDDEN_SIZE,
            q_lora_rank=Q_LORA_RANK,
            quant_config=None,
            cache_config=vcfg.cache_config,
            topk_indices_buffer=topk_buf,
            compress_ratio=2,
            prefix="model.layers.19.attn.indexer",
            owns_k=True,
            k_cache=idx_cache,
            main_head_dim=MAIN_HEAD_DIM,
            candidate_block_buffer=cand_buf,
            candidate_block_size=4,
            candidate_write=True,
        )
        consumer_idx = DeepseekV41Indexer(
            vllm_config=vcfg,
            config=vcfg.model_config.hf_config,
            hidden_size=HIDDEN_SIZE,
            q_lora_rank=Q_LORA_RANK,
            quant_config=None,
            cache_config=vcfg.cache_config,
            topk_indices_buffer=None,
            compress_ratio=1,
            prefix="model.layers.20.attn.indexer",
            owns_k=False,
            k_cache=idx_cache,
            main_head_dim=MAIN_HEAD_DIM,
            candidate_block_buffer=cand_buf,
            candidate_block_size=4,
            candidate_write=False,
        )
    _init_module_bf16(producer_idx, 21)
    _init_module_bf16(consumer_idx, 22)

    rotary = _DummyRotaryEmb(max_pos=64)
    q_lora = torch.randn((2, Q_LORA_RANK), dtype=torch.bfloat16)
    idx_w = torch.ones((2, 4), dtype=torch.bfloat16)
    pos2 = torch.tensor([0, 1], dtype=torch.int32)
    hidden2 = torch.zeros((2, HIDDEN_SIZE), dtype=torch.bfloat16)
    with override_forward_context(_forward_ctx(None)):
        q_split, q_scale, scaled_w = producer_idx(
            q_lora,
            torch.ones((2, MAIN_HEAD_DIM), dtype=torch.bfloat16),
            idx_w,
            pos2,
            rotary,
        )
        assert q_scale is None
        assert q_split is not None and scaled_w is not None
        out_empty = producer_idx.indexer_op(hidden2, (q_split, None), pos2, scaled_w)
        assert out_empty.tolist() == [[-1] * 4, [-1] * 4]
        assert topk_buf[:2].tolist() == [[-1] * 4, [-1] * 4]
        cq, _, cw = consumer_idx(
            q_lora,
            torch.ones((2, MAIN_HEAD_DIM), dtype=torch.bfloat16),
            idx_w,
            pos2,
            rotary,
        )
        assert cq is not None and cw is not None
        assert consumer_idx.indexer_op(hidden2, (cq, None), pos2, cw).tolist() == [
            [-1] * 4,
            [-1] * 4,
        ]

    # Spy on single-bank indexer ops to verify root-pool pass-through,
    # block-max candidate_write routing, and consumer candidate expansion.
    calls: list[dict[str, Any]] = []
    cand_calls: list[dict[str, Any]] = []

    def _spy_paged_topk(
        q: torch.Tensor,
        weights: torch.Tensor,
        k_pool: torch.Tensor,
        block_tables: torch.Tensor,
        seq_lens: torch.Tensor,
        cu_q_lens: torch.Tensor,
        topk: int,
        candidate_indices: torch.Tensor | None = None,
        compress_ratio: int = 1,
        page_rows: int = 0,
    ) -> torch.Tensor:
        del weights, seq_lens, cu_q_lens, compress_ratio
        calls.append(
            {
                "k_pool": k_pool,
                "block_tables": block_tables.clone(),
                "candidate_indices": None
                if candidate_indices is None
                else candidate_indices.clone(),
                "page_rows": page_rows,
            }
        )
        return (
            torch.arange(topk, dtype=torch.int32, device=q.device)
            .unsqueeze(0)
            .expand(q.shape[0], topk)
            .contiguous()
        )

    def _spy_paged_topk_with_candidates(
        q: torch.Tensor,
        weights: torch.Tensor,
        k_pool: torch.Tensor,
        block_tables: torch.Tensor,
        seq_lens: torch.Tensor,
        cu_q_lens: torch.Tensor,
        topk: int,
        candidate_block_size: int,
        candidate_topk_blocks: int,
        compress_ratio: int = 1,
        page_rows: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del weights, seq_lens, cu_q_lens
        cand_calls.append(
            {
                "k_pool": k_pool,
                "block_tables": block_tables.clone(),
                "topk": topk,
                "candidate_block_size": candidate_block_size,
                "candidate_topk_blocks": candidate_topk_blocks,
                "compress_ratio": compress_ratio,
                "page_rows": page_rows,
            }
        )
        topk_out = (
            torch.arange(topk, dtype=torch.int32, device=q.device)
            .unsqueeze(0)
            .expand(q.shape[0], topk)
            .contiguous()
        )
        # Emit more candidate blocks (6) than topk_tokens (4) to prove
        # candidate_write preserves full block-max output without topk cap.
        published = (
            torch.tensor([9, 7, 5, 3, 1, 0], dtype=torch.int32, device=q.device)
            .unsqueeze(0)
            .expand(q.shape[0], candidate_topk_blocks)
            .contiguous()
        )
        return topk_out, published

    monkeypatch.setattr(idx_mod.indexer_op, "dsv41_paged_indexer_topk", _spy_paged_topk)
    monkeypatch.setattr(
        idx_mod.indexer_op,
        "dsv41_paged_indexer_topk_with_candidates",
        _spy_paged_topk_with_candidates,
    )

    # Case A: Unit-scale 3D root pool (scale=1, records_per_page=32 -> page_rows=16).
    raw_unit = torch.zeros((4, 16, ROW_WORDS), dtype=torch.int32)
    idx_cache.bind_kv_cache(
        raw_unit,
        raw_cache=raw_unit,
        layout=((4, 32, INDEX_HEAD_DIM), torch.bfloat16, 16 * ROW_BYTES, 0),
    )
    meta_idx = _make_attn_meta(
        block_tables=torch.tensor([[0, 2]], dtype=torch.int32),
        seq_lens=torch.tensor([40], dtype=torch.int32),
        query_start_loc=torch.tensor([0, 2], dtype=torch.int32),
    )
    idx_rope_calls.clear()
    with override_forward_context(
        _forward_ctx({"model.layers.19.attn.indexer.k_cache": meta_idx})
    ):
        pos_38_39 = torch.tensor([38, 39], dtype=torch.int32)
        q_s, _, w_s = producer_idx(
            q_lora,
            torch.ones((2, MAIN_HEAD_DIM), dtype=torch.bfloat16),
            idx_w,
            pos_38_39,
            rotary,
        )
        producer_idx.indexer_op(
            hidden2,
            (cast(torch.Tensor, q_s), None),
            pos_38_39,
            cast(torch.Tensor, w_s),
        )
    # Ratio-2 key RoPE uses (pos // 2) * 2 ([38, 38]); query RoPE uses raw [38, 39].
    assert idx_rope_calls == [(2, [38, 38]), (3, [38, 39])]
    assert not calls
    assert len(cand_calls) == 1
    assert cand_calls[-1]["k_pool"] is raw_unit
    assert cand_calls[-1]["page_rows"] == 16
    assert cand_calls[-1]["block_tables"].tolist() == [[-1, 2]]
    assert cand_calls[-1]["topk"] == 4
    assert cand_calls[-1]["candidate_block_size"] == 4
    assert cand_calls[-1]["candidate_topk_blocks"] == 6
    assert cand_calls[-1]["compress_ratio"] == 2
    assert cand_buf[1].tolist() == [9, 7, 5, 3, 1, 0]

    # Case B: Folded dyadic 3D root pool (scale=4, page_offset=2, raw=(4, 64, 128)).
    # Pass raw_folded unchanged with page_rows=16 so folding happens in JAX.
    raw_folded = torch.zeros((4, 64, ROW_WORDS), dtype=torch.int32)
    idx_cache.bind_kv_cache(
        raw_folded,
        raw_cache=raw_folded,
        layout=(
            (4, 32, INDEX_HEAD_DIM),
            torch.bfloat16,
            64 * ROW_BYTES,
            32 * ROW_BYTES,
        ),
    )
    with override_forward_context(
        _forward_ctx({"model.layers.19.attn.indexer.k_cache": meta_idx})
    ):
        consumer_idx.indexer_op(
            hidden2,
            (cast(torch.Tensor, q_s), None),
            pos_38_39,
            cast(torch.Tensor, w_s),
        )
    assert calls[-1]["k_pool"] is raw_folded
    assert calls[-1]["page_rows"] == 16
    assert calls[-1]["block_tables"].tolist() == [[-1, 2 * 4 + 2]]
    assert calls[-1]["candidate_indices"] is not None
    assert calls[-1]["candidate_indices"].shape == (2, 24)
    expected_expanded = [
        bid * 4 + off for bid in (9, 7, 5, 3, 1, 0) for off in range(4)
    ]
    assert calls[-1]["candidate_indices"][0].tolist() == expected_expanded
    assert calls[-1]["candidate_indices"][1].tolist() == expected_expanded

    # Verify -1 sentinel block IDs expand to four -1 entries rather than
    # negative key arithmetic (`-1 * 4 + offsets = [-4, -3, -2, -1]`).
    cand_buf[0, 2] = -1
    cand_buf[1, 5] = -1
    with override_forward_context(
        _forward_ctx({"model.layers.19.attn.indexer.k_cache": meta_idx})
    ):
        consumer_idx.indexer_op(
            hidden2,
            (cast(torch.Tensor, q_s), None),
            pos_38_39,
            cast(torch.Tensor, w_s),
        )
    exp_row0 = [
        -1 if bid < 0 else bid * 4 + off
        for bid in (9, 7, -1, 3, 1, 0)
        for off in range(4)
    ]
    exp_row1 = [
        -1 if bid < 0 else bid * 4 + off
        for bid in (9, 7, 5, 3, 1, -1)
        for off in range(4)
    ]
    assert calls[-1]["candidate_indices"][0].tolist() == exp_row0
    assert calls[-1]["candidate_indices"][1].tolist() == exp_row1

    # Case C: Consumer skips candidate_indices when max_keys <= candidate window.
    dense_idx_pool = torch.zeros((3, 8, ROW_WORDS), dtype=torch.int32)
    idx_cache.bind_kv_cache(
        dense_idx_pool,
        raw_cache=dense_idx_pool,
        layout=((3, 16, INDEX_HEAD_DIM), torch.bfloat16, 8 * ROW_BYTES, 0),
    )
    meta_small = _make_attn_meta(
        block_tables=torch.tensor([[1]], dtype=torch.int32),
        seq_lens=torch.tensor([8], dtype=torch.int32),
        query_start_loc=torch.tensor([0, 2], dtype=torch.int32),
    )
    with override_forward_context(
        _forward_ctx({"model.layers.19.attn.indexer.k_cache": meta_small})
    ):
        consumer_idx.indexer_op(
            hidden2,
            (cast(torch.Tensor, q_s), None),
            pos_38_39,
            cast(torch.Tensor, w_s),
        )
    assert calls[-1]["k_pool"] is dense_idx_pool
    assert calls[-1]["page_rows"] == 8
    assert calls[-1]["block_tables"].tolist() == [[1]]
    assert calls[-1]["candidate_indices"] is None

    # Non-empty raw Tensor assigned without PagedCacheRows binding fails fast.
    with set_current_vllm_config(vcfg):
        raw_idx_cache = IndexerCache(
            INDEX_HEAD_DIM,
            torch.bfloat16,
            "model.layers.19.attn.indexer.raw_only",
            vcfg.cache_config,
            compress_ratio=1,
        )
    raw_idx_cache.kv_cache = dense_idx_pool
    raw_op = TpuSparseAttnIndexer(raw_idx_cache, topk_tokens=4)
    with (
        override_forward_context(
            _forward_ctx({"model.layers.19.attn.indexer.raw_only": meta_small})
        ),
        pytest.raises(TypeError, match="PagedCacheRows"),
    ):
        raw_op(
            hidden2,
            (cast(torch.Tensor, q_s), None),
            pos_38_39,
            cast(torch.Tensor, w_s),
        )

    # Case D: Folded short-context pool distinguishes page_rows (8) from
    # raw_folded.shape[1] (64) when computing max_keys:
    # 2 * 1 * page_rows = 16 <= 24 (candidate window) < 2 * 1 * 64 = 128.
    idx_cache.bind_kv_cache(
        raw_folded,
        raw_cache=raw_folded,
        layout=(
            (4, 16, INDEX_HEAD_DIM),
            torch.bfloat16,
            64 * ROW_BYTES,
            16 * ROW_BYTES,
        ),
    )
    with override_forward_context(
        _forward_ctx({"model.layers.19.attn.indexer.k_cache": meta_small})
    ):
        consumer_idx.indexer_op(
            hidden2,
            (cast(torch.Tensor, q_s), None),
            pos_38_39,
            cast(torch.Tensor, w_s),
        )
    assert calls[-1]["k_pool"] is raw_folded
    assert calls[-1]["page_rows"] == 8
    assert calls[-1]["block_tables"].tolist() == [[1 * 8 + 2]]
    assert calls[-1]["candidate_indices"] is None

    # Case E: Misaligned PagedCacheRows layout (offset not divisible by page
    # byte size) fails fast instead of silently misindexing.
    idx_cache.bind_kv_cache(
        raw_folded,
        raw_cache=raw_folded,
        layout=(
            (4, 32, INDEX_HEAD_DIM),
            torch.bfloat16,
            64 * ROW_BYTES,
            8 * ROW_BYTES,
        ),
    )
    with (
        override_forward_context(
            _forward_ctx({"model.layers.19.attn.indexer.k_cache": meta_small})
        ),
        pytest.raises(ValueError, match="page-aligned block layout"),
    ):
        consumer_idx.indexer_op(
            hidden2,
            (cast(torch.Tensor, q_s), None),
            pos_38_39,
            cast(torch.Tensor, w_s),
        )


def test_should_skip_replay_window_rows_in_compressor_and_indexer_writes(
    cpu_dist_ctx: None,
    cpu_cache_ops: list[bool],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify non_replay_write_mask protects [start, start + window) in both caches."""
    del cpu_dist_ctx, cpu_cache_ops
    vcfg = _make_dsv41_vllm_config(
        block_size=16,
        sliding_window=4,
        index_n_heads=4,
        index_topk=4,
    )
    monkeypatch.setattr(
        DeepseekCompressor, "kv_rope_op", staticmethod(_identity_rope_op)
    )
    monkeypatch.setattr(
        DeepseekV41Indexer, "kv_rope_op", staticmethod(_identity_rope_op)
    )
    with set_current_vllm_config(vcfg):
        comp = DeepseekCompressor(
            vllm_config=vcfg,
            compress_ratio=2,
            hidden_size=HIDDEN_SIZE,
            head_dim=MAIN_HEAD_DIM,
            prefix="model.layers.2.attn.compressor",
            k_cache_prefix="model.layers.2.attn",
        )
        idx_cache = IndexerCache(
            INDEX_HEAD_DIM,
            torch.bfloat16,
            "model.layers.2.attn.indexer.k_cache",
            vcfg.cache_config,
            compress_ratio=2,
        )
        indexer = DeepseekV41Indexer(
            vllm_config=vcfg,
            config=vcfg.model_config.hf_config,
            hidden_size=HIDDEN_SIZE,
            q_lora_rank=Q_LORA_RANK,
            quant_config=None,
            cache_config=vcfg.cache_config,
            topk_indices_buffer=None,
            compress_ratio=2,
            prefix="model.layers.2.attn.indexer",
            owns_k=True,
            k_cache=idx_cache,
            main_head_dim=MAIN_HEAD_DIM,
        )
    _init_module_bf16(comp, 31)
    _init_module_bf16(indexer, 32)

    # Bind sentinel-filled pools so unwritten replay slots are clearly detectable.
    sentinel = 777
    kv_raw = torch.full((2, 8, ROW_WORDS), sentinel, dtype=torch.int32)
    kv_rope = torch.full((2, 2, ROW_WORDS), sentinel, dtype=torch.int32)
    kv_layer = _DummyMlaCacheLayer(None)
    kv_layer.bind_kv_cache(
        kv_raw,
        raw_cache=kv_raw,
        layout=((2, 8, MAIN_HEAD_DIM), torch.uint8, 8 * ROW_BYTES, 0),
        rope_pool=kv_rope,
    )
    vcfg.compilation_config.static_forward_context["model.layers.2.attn"] = kv_layer

    idx_raw = torch.full((2, 8, ROW_WORDS), sentinel, dtype=torch.int32)
    idx_cache.bind_kv_cache(
        idx_raw,
        raw_cache=idx_raw,
        layout=((2, 16, INDEX_HEAD_DIM), torch.bfloat16, 8 * ROW_BYTES, 0),
    )

    # Positions 0..7 with compress_ratio=2 emit groups 0..3 at odd positions
    # 1, 3, 5, 7. With window_start=2 and window_size=4, replay span [2, 6)
    # covers groups 1 (pos 3) and 2 (pos 5); only groups 0 and 3 may be written.
    positions = torch.arange(8, dtype=torch.int32)
    latent = (
        torch.arange(1, 9, dtype=torch.bfloat16)
        .unsqueeze(1)
        .expand(8, MAIN_HEAD_DIM)
        .contiguous()
    )
    rotary = _DummyRotaryEmb(max_pos=32)
    meta = _make_attn_meta(
        block_tables=torch.tensor([[1]], dtype=torch.int32),
        seq_lens=torch.tensor([8], dtype=torch.int32),
        query_start_loc=torch.tensor([0, 8], dtype=torch.int32),
    )
    meta_map = {
        "model.layers.2.attn": meta,
        "model.layers.2.attn.indexer.k_cache": meta,
    }
    with override_forward_context(
        _forward_ctx(
            meta_map,
            {"deepseek_v41_window_starts": torch.tensor([2], dtype=torch.int32)},
        )
    ):
        comp.insert_cache(latent, positions, rotary)
        indexer.produce_k(latent, positions, rotary)

    # Compressed KV bank (block 1, slots 0..3): groups 0 & 3 written; 1 & 2 untouched.
    assert int(kv_raw[1, 0, 0].item()) != sentinel
    assert int(kv_raw[1, 3, 0].item()) != sentinel
    assert torch.all(kv_raw[1, 1] == sentinel)
    assert torch.all(kv_raw[1, 2] == sentinel)

    # Indexer K bank (block 1, 2 sub-rows per physical row -> groups 0..3 live
    # in row 0 [0:64, 64:128] and row 1 [0:64, 64:128]): only 0 & 3 written.
    assert not torch.all(idx_raw[1, 0, :64] == sentinel)
    assert torch.all(idx_raw[1, 0, 64:] == sentinel)
    assert torch.all(idx_raw[1, 1, :64] == sentinel)
    assert not torch.all(idx_raw[1, 1, 64:] == sentinel)

    # Setting only deepseek_v41_replay_starts (no window_starts) must NOT mask
    # compressed-KV or indexer-K writes, so groups 1 & 2 are now written.
    with override_forward_context(
        _forward_ctx(
            meta_map,
            {"deepseek_v41_replay_starts": torch.tensor([2], dtype=torch.int32)},
        )
    ):
        comp.insert_cache(latent, positions, rotary)
        indexer.produce_k(latent, positions, rotary)
    assert int(kv_raw[1, 1, 0].item()) != sentinel
    assert int(kv_raw[1, 2, 0].item()) != sentinel
    assert not torch.all(idx_raw[1, 0, 64:] == sentinel)
    assert not torch.all(idx_raw[1, 1, :64] == sentinel)


def test_should_use_cache_latent_and_cache_positions_overrides_in_indexer_forward(
    cpu_dist_ctx: None,
    cpu_cache_ops: list[bool],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify cache_latent/cache_positions drive produce_k, not forward_q."""
    del cpu_dist_ctx, cpu_cache_ops
    vcfg = _make_dsv41_vllm_config(
        block_size=16, max_model_len=256, index_n_heads=4, index_topk=4
    )
    monkeypatch.setattr(
        DeepseekV41Indexer, "kv_rope_op", staticmethod(_cpu_trailing_rope)
    )
    with set_current_vllm_config(vcfg):
        idx_cache = IndexerCache(
            INDEX_HEAD_DIM,
            torch.bfloat16,
            "model.layers.20.attn.indexer.k_cache",
            vcfg.cache_config,
            compress_ratio=1,
        )
        indexer = DeepseekV41Indexer(
            vllm_config=vcfg,
            config=vcfg.model_config.hf_config,
            hidden_size=HIDDEN_SIZE,
            q_lora_rank=Q_LORA_RANK,
            quant_config=None,
            cache_config=vcfg.cache_config,
            topk_indices_buffer=None,
            compress_ratio=1,
            prefix="model.layers.20.attn.indexer",
            owns_k=True,
            k_cache=idx_cache,
            main_head_dim=MAIN_HEAD_DIM,
        )
        with monkeypatch.context() as mp:
            mp.setattr(rope_lib, "_ROPE_DICT", {})
            rotary = upstream_attn.build_deepseek_v4_rope(
                vcfg.model_config.hf_config,
                head_dim=MAIN_HEAD_DIM,
                rope_head_dim=ROPE_HEAD_DIM,
                max_position_embeddings=32,
                compress_ratio=1,
            )
    _init_module_bf16(indexer, 37)
    cos_sin_cpu = _cos_sin_table_cpu(rotary)

    sentinel = 777
    idx_raw = torch.full((2, 8, ROW_WORDS), sentinel, dtype=torch.int32)
    idx_cache.bind_kv_cache(
        idx_raw,
        raw_cache=idx_raw,
        layout=((2, 16, INDEX_HEAD_DIM), torch.bfloat16, 8 * ROW_BYTES, 0),
    )
    assert idx_cache.paged_cache_rows is not None

    gen = torch.Generator().manual_seed(77)
    qr = torch.randn((2, Q_LORA_RANK), generator=gen, dtype=torch.bfloat16) * 0.25
    weights = torch.tensor(
        [[1.0, 1.5, 2.0, 0.5], [0.75, 1.25, 1.75, 2.25]], dtype=torch.bfloat16
    )
    positions = torch.tensor([1, 2], dtype=torch.int32)
    cache_positions = torch.tensor([5, 6], dtype=torch.int32)
    latent = torch.randn((2, MAIN_HEAD_DIM), generator=gen, dtype=torch.bfloat16) * 0.25
    cache_latent = (
        torch.randn((2, MAIN_HEAD_DIM), generator=gen, dtype=torch.bfloat16) * 0.25
        + 1.5
    )

    meta = _make_attn_meta(
        block_tables=torch.tensor([[1]], dtype=torch.int32),
        seq_lens=torch.tensor([8], dtype=torch.int32),
        query_start_loc=torch.tensor([0, 2], dtype=torch.int32),
    )
    with override_forward_context(
        _forward_ctx({"model.layers.20.attn.indexer.k_cache": meta})
    ):
        q_split, q_scale, _ = indexer(
            qr,
            latent,
            weights,
            positions,
            rotary,
            cache_latent=cache_latent,
            cache_positions=cache_positions,
        )

    # Query positions [1, 2] must remain untouched sentinel rows in block 1,
    # while cache_positions [5, 6] receive the written index-K rows.
    assert torch.all(idx_raw[1, 0, 64:] == sentinel)
    assert torch.all(idx_raw[1, 1, :64] == sentinel)
    assert not torch.all(idx_raw[1, 2, 64:] == sentinel)
    assert not torch.all(idx_raw[1, 3, :64] == sentinel)

    stored_k = idx_cache.paged_cache_rows[
        torch.ones(2, dtype=torch.int32), cache_positions
    ]
    k_pre_cache, _ = indexer.wk(cache_latent)
    expected_k = _cpu_trailing_rope(
        indexer.k_norm(k_pre_cache), cos_sin_cpu[cache_positions.long()]
    )
    k_pre_latent, _ = indexer.wk(latent)
    wrong_k_latent = _cpu_trailing_rope(
        indexer.k_norm(k_pre_latent), cos_sin_cpu[cache_positions.long()]
    )
    wrong_k_pos = _cpu_trailing_rope(
        indexer.k_norm(k_pre_cache), cos_sin_cpu[positions.long()]
    )
    assert torch.equal(stored_k, expected_k)
    assert not torch.allclose(stored_k, wrong_k_latent, atol=1e-2)
    assert not torch.allclose(stored_k, wrong_k_pos, atol=1e-2)

    # forward_q must rotate queries with positions [1, 2], not cache_positions [5, 6].
    assert q_split is not None and q_scale is None
    q_pre, _ = indexer.wq_b(qr)
    q_heads = q_pre.view(-1, indexer.n_head, indexer.head_dim)
    q_rot_pos = _cpu_trailing_rope(q_heads, cos_sin_cpu[positions.long()])
    expected_q = torch.cat((q_rot_pos[..., 0::2], q_rot_pos[..., 1::2]), dim=-1)
    q_rot_cache_pos = _cpu_trailing_rope(q_heads, cos_sin_cpu[cache_positions.long()])
    wrong_q = torch.cat(
        (q_rot_cache_pos[..., 0::2], q_rot_cache_pos[..., 1::2]), dim=-1
    )
    assert torch.equal(q_split, expected_q)
    assert not torch.allclose(q_split, wrong_q, atol=1e-2)


def test_should_compose_allocator_compressor_and_indexer_with_stubbed_ops(
    cpu_dist_ctx: None,
    cpu_cache_ops: list[bool],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    del cpu_dist_ctx, cpu_cache_ops
    monkeypatch.setattr(
        TpuPlatform, "_find_non_ssm_backend", lambda *_a: PallasAttentionBackend
    )
    monkeypatch.setattr(
        idx_mod.indexer_op, "dsv41_paged_indexer_topk", _ref_paged_indexer_topk
    )
    monkeypatch.setattr(
        idx_mod.indexer_op,
        "dsv41_paged_indexer_topk_with_candidates",
        _ref_paged_indexer_topk_with_candidates,
    )
    monkeypatch.setattr(
        DeepseekCompressor, "kv_rope_op", staticmethod(_cpu_trailing_rope)
    )
    monkeypatch.setattr(
        DeepseekV41Indexer, "kv_rope_op", staticmethod(_cpu_trailing_rope)
    )
    vcfg = _make_dsv41_vllm_config(
        block_size=16, max_model_len=256, index_n_heads=4, index_topk=4
    )

    with set_current_vllm_config(vcfg):
        idx_l2 = IndexerCache(
            INDEX_HEAD_DIM,
            torch.bfloat16,
            "model.layers.2.attn.indexer.k_cache",
            vcfg.cache_config,
            compress_ratio=2,
        )
        idx_l8 = IndexerCache(
            INDEX_HEAD_DIM,
            torch.bfloat16,
            "model.layers.8.attn.indexer.k_cache",
            vcfg.cache_config,
            compress_ratio=2,
        )
        idx_l14 = IndexerCache(
            INDEX_HEAD_DIM,
            torch.bfloat16,
            "model.layers.14.attn.indexer.k_cache",
            vcfg.cache_config,
            compress_ratio=2,
        )
        idx_l20 = IndexerCache(
            INDEX_HEAD_DIM,
            torch.bfloat16,
            "model.layers.20.attn.indexer.k_cache",
            vcfg.cache_config,
            compress_ratio=1,
        )
        comp_l2 = DeepseekCompressor(
            vllm_config=vcfg,
            compress_ratio=2,
            hidden_size=HIDDEN_SIZE,
            head_dim=MAIN_HEAD_DIM,
            rotate=True,
            prefix="model.layers.2.attn.compressor",
            k_cache_prefix="model.layers.2.attn",
        )
        comp_l20 = DeepseekCompressor(
            vllm_config=vcfg,
            compress_ratio=1,
            hidden_size=HIDDEN_SIZE,
            head_dim=MAIN_HEAD_DIM,
            rotate=True,
            prefix="model.layers.20.attn.compressor",
            k_cache_prefix="model.layers.20.attn",
        )
        for lid, ratio in ((2, 2), (20, 1)):
            vcfg.compilation_config.static_forward_context[
                f"model.layers.{lid}.attn"
            ] = _DummyMlaCacheLayer(
                MLAAttentionSpec(
                    block_size=16,
                    num_kv_heads=1,
                    head_size=MAIN_HEAD_DIM,
                    dtype=torch.uint8,
                    tokens_per_state=ratio,
                    cache_dtype_str="fp8",
                    alignment=ROW_BYTES,
                    model_version="deepseek_v4",
                    state_content_bytes=640,
                )
            )
        cand_buf = torch.full((16, 2), -1, dtype=torch.int32)
        topk_buf = torch.full((16, 4), -1, dtype=torch.int32)
        indexer_l2 = DeepseekV41Indexer(
            vllm_config=vcfg,
            config=vcfg.model_config.hf_config,
            hidden_size=HIDDEN_SIZE,
            q_lora_rank=Q_LORA_RANK,
            quant_config=None,
            cache_config=vcfg.cache_config,
            topk_indices_buffer=topk_buf,
            compress_ratio=2,
            prefix="model.layers.2.attn.indexer",
            owns_k=True,
            k_cache=idx_l2,
            main_head_dim=MAIN_HEAD_DIM,
        )
        indexer_l20 = DeepseekV41Indexer(
            vllm_config=vcfg,
            config=vcfg.model_config.hf_config,
            hidden_size=HIDDEN_SIZE,
            q_lora_rank=Q_LORA_RANK,
            quant_config=None,
            cache_config=vcfg.cache_config,
            topk_indices_buffer=topk_buf,
            compress_ratio=1,
            prefix="model.layers.20.attn.indexer",
            owns_k=True,
            k_cache=idx_l20,
            main_head_dim=MAIN_HEAD_DIM,
            candidate_block_buffer=cand_buf,
            candidate_block_size=4,
            candidate_write=True,
        )
        indexer_l24 = DeepseekV41Indexer(
            vllm_config=vcfg,
            config=vcfg.model_config.hf_config,
            hidden_size=HIDDEN_SIZE,
            q_lora_rank=Q_LORA_RANK,
            quant_config=None,
            cache_config=vcfg.cache_config,
            topk_indices_buffer=topk_buf,
            compress_ratio=1,
            prefix="model.layers.24.attn.indexer",
            owns_k=False,
            k_cache=idx_l20,
            main_head_dim=MAIN_HEAD_DIM,
            candidate_block_buffer=cand_buf,
            candidate_block_size=4,
            candidate_write=False,
        )
    for seed_i, mod in enumerate(
        (comp_l2, comp_l20, indexer_l2, indexer_l20, indexer_l24), start=31
    ):
        _init_module_bf16(mod, seed_i)

    runner = _RunnerTestHarness(vcfg, torch.device("cpu"))
    mgr = KVCacheManager(runner)
    specs = mgr.get_kv_cache_spec()
    groups = kcu.get_kv_cache_groups(vcfg, specs.copy())
    bpb = (
        kcu.get_kv_cache_config_from_groups(vcfg, groups, GIB_BYTES)
        .kv_cache_tensors[0]
        .block_stride
    )
    kv_cfg = kcu.get_kv_cache_config_from_groups(vcfg, groups, bpb * 4)
    mgr.initialize_kv_cache(kv_cfg)

    assert idx_l2.paged_cache_rows is not None
    assert idx_l8.paged_cache_rows is not None
    assert idx_l14.paged_cache_rows is not None
    assert idx_l20.paged_cache_rows is not None
    # L2/L8 pack into a 32-row homogeneous pool while L14 (16 rows) and L20 (32 rows)
    # stay unit-scale.
    assert idx_l2.paged_cache_rows.page_record_stride > idx_l2.paged_cache_rows.shape[1]
    assert (
        idx_l14.paged_cache_rows.page_record_stride == idx_l14.paged_cache_rows.shape[1]
    )
    assert idx_l20.paged_cache_rows.raw.shape == (4, 32, ROW_WORDS)

    with set_current_vllm_config(vcfg):
        rotary = upstream_attn.build_deepseek_v4_rope(
            vcfg.model_config.hf_config,
            head_dim=MAIN_HEAD_DIM,
            rope_head_dim=ROPE_HEAD_DIM,
            max_position_embeddings=128,
            compress_ratio=1,
        )
    cos_sin_cpu = _cos_sin_table_cpu(rotary)
    num_tokens = 12
    positions = torch.arange(num_tokens, dtype=torch.int32)
    gen_comp = torch.Generator().manual_seed(123)
    hidden = (
        torch.randn((num_tokens, HIDDEN_SIZE), generator=gen_comp, dtype=torch.bfloat16)
        * 0.2
    )
    q_lora = (
        torch.randn((num_tokens, Q_LORA_RANK), generator=gen_comp, dtype=torch.bfloat16)
        * 0.2
    )
    weights = (0.5 + torch.rand((num_tokens, 4), generator=gen_comp) * 2.5).bfloat16()

    shared_meta = _make_attn_meta(
        block_tables=torch.tensor([[1, 2]], dtype=torch.int32),
        seq_lens=torch.tensor([num_tokens], dtype=torch.int32),
        query_start_loc=torch.tensor([0, num_tokens], dtype=torch.int32),
    )
    meta_dict = {
        "model.layers.2.attn.compressor.state_cache": shared_meta,
        "model.layers.2.attn": shared_meta,
        "model.layers.2.attn.indexer.k_cache": shared_meta,
        "model.layers.20.attn": shared_meta,
        "model.layers.20.attn.indexer.k_cache": shared_meta,
    }

    def _independent_row11_topk(
        idx_layer: DeepseekV41Indexer,
        lat_all: torch.Tensor,
        ratio: int,
        allowed_keys: list[int] | None = None,
        k_owner: DeepseekV41Indexer | None = None,
    ) -> list[int]:
        # Compute unsplit q_rot, unsplit k_rot, and head-scaled weights directly
        # from raw inputs so a missing `[even_64 | odd_64]` split-lane transform
        # in `forward_q` fails this assertion.
        key_src = idx_layer if k_owner is None else k_owner
        q_pre, _ = idx_layer.wq_b(q_lora[11:12])
        q_rot = _cpu_trailing_rope(
            q_pre.view(1, idx_layer.n_head, idx_layer.head_dim),
            cos_sin_cpu[torch.tensor([11], dtype=torch.long)],
        )[0].float()
        w_scale = (
            weights[11].float() * (idx_layer.n_head**-0.5) * idx_layer.softmax_scale
        )
        valid_pos = torch.arange(ratio - 1, num_tokens, ratio, dtype=torch.int32)
        rope_pos = (valid_pos // ratio) * ratio
        k_pre, _ = key_src.wk(lat_all[valid_pos])
        k_rot = _cpu_trailing_rope(
            key_src.k_norm(k_pre),
            cos_sin_cpu[rope_pos.long()],
        ).float()
        scores = (torch.relu(q_rot @ k_rot.T) * w_scale.unsqueeze(-1)).sum(dim=0)
        key_pool = (
            range(scores.shape[0])
            if allowed_keys is None
            else [k for k in allowed_keys if 0 <= k < scores.shape[0]]
        )
        scored = sorted(
            ((float(scores[i].item()), i) for i in key_pool),
            key=lambda pair: (-pair[0], pair[1]),
        )
        return [idx for _, idx in scored[:4]]

    with override_forward_context(_forward_ctx(meta_dict)):
        lat2 = comp_l2(comp_l2.project(hidden), positions)
        comp_l2.insert_cache(lat2, positions, rotary)
        q2, _, w2 = indexer_l2(q_lora, lat2, weights, positions, rotary)
        assert q2 is not None and w2 is not None
        topk_l2 = indexer_l2.indexer_op(hidden, (q2, None), positions, w2)
        # Row 11 has 6 valid compressed keys (0..5) > topk=4; compare against an
        # unsplit-layout reference computed directly from q_lora/weights/lat2.
        assert topk_l2.shape == (num_tokens, 4)
        assert topk_l2[11].tolist() == _independent_row11_topk(
            indexer_l2, lat2, ratio=2
        )

        # Ratio-1 producer `indexer_l20` populates `idx_l20` (12 keys -> blocks
        # 0, 1, 2) and writes the top-2 block-max candidates (8 keys < 12) to
        # `cand_buf` so ratio-1 consumer `indexer_l24` must drop one block.
        lat20 = comp_l20(comp_l20.project(hidden), positions)
        comp_l20.insert_cache(lat20, positions, rotary)
        q20, _, w20 = indexer_l20(q_lora, lat20, weights, positions, rotary)
        assert q20 is not None and w20 is not None
        topk_l20 = indexer_l20.indexer_op(hidden, (q20, None), positions, w20)
        assert topk_l20.shape == (num_tokens, 4)
        assert topk_l20[11].tolist() == _independent_row11_topk(
            indexer_l20, lat20, ratio=1
        )
        cand11 = cand_buf[11].tolist()
        assert len(set(cand11)) == 2 and all(0 <= b < 3 for b in cand11)
        assert 2 in cand11

        q24, _, w24 = indexer_l24(q_lora, None, weights, positions, rotary)
        assert q24 is not None and w24 is not None
        topk_l24 = indexer_l24.indexer_op(hidden, (q24, None), positions, w24)
        cand_keys_row11 = [
            bid * 4 + off for bid in cand11 if bid >= 0 for off in range(4)
        ]
        assert len(cand_keys_row11) == 8
        restricted_top4 = _independent_row11_topk(
            indexer_l24,
            lat20,
            ratio=1,
            allowed_keys=cand_keys_row11,
            k_owner=indexer_l20,
        )
        unrestricted_top4 = _independent_row11_topk(
            indexer_l24,
            lat20,
            ratio=1,
            allowed_keys=None,
            k_owner=indexer_l20,
        )
        assert set(restricted_top4) != set(unrestricted_top4)
        assert topk_l24.shape == (num_tokens, 4)
        assert topk_l24[11].tolist() == restricted_top4


def test_should_keep_null_block_zero_when_builder_clamps_ring_and_runner_zeroes(
    cpu_dist_ctx: None,
    cpu_cache_ops: list[bool],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    del cpu_dist_ctx
    monkeypatch.setattr(
        TpuPlatform, "_find_non_ssm_backend", lambda *_a: PallasAttentionBackend
    )
    vcfg = _make_dsv41_vllm_config(
        block_size=16, max_model_len=256, max_num_seqs=4, index_n_heads=4, index_topk=4
    )
    monkeypatch.setattr(
        DeepseekCompressor, "kv_rope_op", staticmethod(_identity_rope_op)
    )

    with set_current_vllm_config(vcfg):
        comp = DeepseekCompressor(
            vllm_config=vcfg,
            compress_ratio=2,
            hidden_size=HIDDEN_SIZE,
            head_dim=MAIN_HEAD_DIM,
            rotate=True,
            prefix="model.layers.2.attn.compressor",
            k_cache_prefix="model.layers.2.attn",
        )
        _init_module_bf16(comp, 41)
        vcfg.compilation_config.static_forward_context["model.layers.2.attn"] = (
            _DummyMlaCacheLayer(
                MLAAttentionSpec(
                    block_size=16,
                    num_kv_heads=1,
                    head_size=MAIN_HEAD_DIM,
                    dtype=torch.uint8,
                    tokens_per_state=2,
                    cache_dtype_str="fp8",
                    alignment=ROW_BYTES,
                    model_version="deepseek_v4",
                    state_content_bytes=640,
                )
            )
        )

    assert comp.state_cache is not None
    state_spec = comp.state_cache.get_kv_cache_spec(vcfg)
    assert isinstance(state_spec, CircularBufferSpec)

    runner = _RunnerTestHarness(vcfg, torch.device("cpu"), max_num_reqs=4)
    mgr = KVCacheManager(runner)
    specs = mgr.get_kv_cache_spec()
    groups = kcu.get_kv_cache_groups(vcfg, specs.copy())
    bpb = (
        kcu.get_kv_cache_config_from_groups(vcfg, groups, GIB_BYTES)
        .kv_cache_tensors[0]
        .block_stride
    )
    kv_cfg = kcu.get_kv_cache_config_from_groups(vcfg, groups, bpb * 5)
    mgr.initialize_kv_cache(kv_cfg)

    state_gid = next(
        idx
        for idx, g in enumerate(kv_cfg.kv_cache_groups)
        if comp.state_cache.prefix in g.layer_names
    )
    cpu_bt = torch.tensor([[1], [2], [9], [9]], dtype=torch.int32)
    runner.input_batch.block_table[state_gid] = SimpleNamespace(
        max_num_blocks_per_req=1,
        get_cpu_tensor=lambda: cpu_bt,
    )
    runner.position_ids = torch.tensor([0, 1, 0, 0, 0, 0, 0, 0], dtype=torch.int32)
    seq_lens = torch.tensor([2, 1, 0, 0], dtype=torch.int32)
    query_start_loc = torch.tensor([0, 2, 3, 3, 3], dtype=torch.int32)
    builder = AttentionMetadataBuilder(
        kv_cache_spec=kv_cfg.kv_cache_groups[state_gid].kv_cache_spec,
        layer_names=kv_cfg.kv_cache_groups[state_gid].layer_names,
        vllm_config=vcfg,
        device=torch.device("cpu"),
        runner=runner,
        kv_cache_group_id=state_gid,
    )
    builder_ctx = AttentionMetadataBuilderContext(
        num_reqs=2,
        start_index=0,
        use_max_model_len=True,
        seq_lens=seq_lens,
        query_start_loc=query_start_loc,
        request_distribution=torch.tensor([0, 0, 2], dtype=torch.int32),
    )
    runner.set_builder_context(builder_ctx)
    common_meta = CommonAttentionMetadata(
        query_start_loc=query_start_loc,
        query_start_loc_cpu=query_start_loc,
        seq_lens=seq_lens,
        num_reqs=4,
        num_actual_tokens=3,
        max_query_len=2,
        max_seq_len=2,
        block_table_tensor=cpu_bt,
        slot_mapping=torch.zeros(8, dtype=torch.int64),
    )
    built_meta = builder.build(0, common_meta)
    assert built_meta.block_tables is not None
    assert built_meta.block_tables.tolist() == [1, 2, 0, 0]

    kv_score = torch.full((8, 2 * MAIN_HEAD_DIM), 3.25, dtype=torch.float32)
    with override_forward_context(_forward_ctx({comp.state_cache.prefix: built_meta})):
        comp(kv_score, runner.position_ids)

    for raw_root in runner.kv_cache_raw_tensors:
        assert int(raw_root[0].abs().max().item()) == 0
    state_pcr = comp.state_cache.paged_cache_rows
    assert state_pcr is not None
    assert int(state_pcr.raw[1].abs().max().item()) > 0
    assert int(state_pcr.raw[2].abs().max().item()) > 0

    runner.zero_blocks_public([0, 1, 2])
    for raw_root in runner.kv_cache_raw_tensors:
        assert int(raw_root[0].abs().max().item()) == 0
        assert int(raw_root[1].abs().max().item()) == 0
        assert int(raw_root[2].abs().max().item()) == 0

    # Direct save_compress_norm must also mask raw block-0 slots (< ring_capacity).
    ring_cap = state_pcr.shape[1]
    kv_block0_probe = torch.ones((4, 2 * MAIN_HEAD_DIM), dtype=torch.float32)
    kv_block0_probe[2, :MAIN_HEAD_DIM] = 5.0
    kv_block0_probe[2, MAIN_HEAD_DIM:] = 10.0
    kv_block0_probe[3, :MAIN_HEAD_DIM] = -1.0
    kv_block0_probe[3, MAIN_HEAD_DIM:] = -10.0
    block0_slots = torch.tensor([ring_cap, ring_cap + 1, 0, 1], dtype=torch.int32)
    block0_pos = torch.tensor([0, 1, 0, 1], dtype=torch.int32)
    direct_block0_out = save_compress_norm(
        kv_block0_probe,
        block0_pos,
        state_pcr,
        block0_slots,
        comp.norm.weight,
        comp.rms_norm_eps,
        2,
        query_start_loc=torch.tensor([0, 2, 4], dtype=torch.int32),
    )
    assert int(state_pcr.raw[0].abs().max().item()) == 0
    expected_unpaired_r3 = rms_norm(
        kv_block0_probe[3:4, :MAIN_HEAD_DIM],
        comp.norm.weight.float(),
        comp.rms_norm_eps,
    ).to(torch.bfloat16)[0]
    assert torch.allclose(direct_block0_out[3], expected_unpaired_r3, atol=1e-2)

    cpu_cache_ops.clear()
    compiled_fn = torch.compile(
        lambda kvs, pos, sm: save_compress_norm(
            kvs, pos, state_pcr, sm, comp.norm.weight, comp.rms_norm_eps, 2
        ),
        backend="eager",
        fullgraph=True,
    )
    with torch.no_grad():
        lat_traced = compiled_fn(
            kv_score,
            runner.position_ids,
            torch.tensor([8, 9, 16, -1, -1, -1, -1, -1], dtype=torch.int32),
        )
    assert lat_traced.shape == (8, MAIN_HEAD_DIM)
    assert cpu_cache_ops and all(cpu_cache_ops)


@pytest.mark.tpu_test
def test_tpu_should_compile_and_run_compressor_indexer_on_tpu7x(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import torch_tpu  # noqa: F401 -- TPU-only test

    request.getfixturevalue("dist_ctx")
    dev = torch.device("tpu:0")
    vcfg = _make_dsv41_vllm_config(
        block_size=16,
        max_model_len=256,
        max_num_seqs=4,
        index_n_heads=4,
        index_topk=4,
        device="tpu",
    )
    with set_current_vllm_config(vcfg):
        idx_l2 = IndexerCache(
            INDEX_HEAD_DIM,
            torch.bfloat16,
            "model.layers.2.attn.indexer.k_cache",
            vcfg.cache_config,
            compress_ratio=2,
        )
        idx_l8 = IndexerCache(
            INDEX_HEAD_DIM,
            torch.bfloat16,
            "model.layers.8.attn.indexer.k_cache",
            vcfg.cache_config,
            compress_ratio=2,
        )
        idx_l14 = IndexerCache(
            INDEX_HEAD_DIM,
            torch.bfloat16,
            "model.layers.14.attn.indexer.k_cache",
            vcfg.cache_config,
            compress_ratio=2,
        )
        idx_l20 = IndexerCache(
            INDEX_HEAD_DIM,
            torch.bfloat16,
            "model.layers.20.attn.indexer.k_cache",
            vcfg.cache_config,
            compress_ratio=1,
        )
        comp_l2 = DeepseekCompressor(
            vllm_config=vcfg,
            compress_ratio=2,
            hidden_size=HIDDEN_SIZE,
            head_dim=MAIN_HEAD_DIM,
            rotate=True,
            prefix="model.layers.2.attn.compressor",
            k_cache_prefix="model.layers.2.attn",
        )
        comp_l20 = DeepseekCompressor(
            vllm_config=vcfg,
            compress_ratio=1,
            hidden_size=HIDDEN_SIZE,
            head_dim=MAIN_HEAD_DIM,
            rotate=True,
            prefix="model.layers.20.attn.compressor",
            k_cache_prefix="model.layers.20.attn",
        )
        for lid, ratio in ((2, 2), (20, 1)):
            vcfg.compilation_config.static_forward_context[
                f"model.layers.{lid}.attn"
            ] = _DummyMlaCacheLayer(
                MLAAttentionSpec(
                    block_size=16,
                    num_kv_heads=1,
                    head_size=MAIN_HEAD_DIM,
                    dtype=torch.uint8,
                    tokens_per_state=ratio,
                    cache_dtype_str="fp8",
                    alignment=ROW_BYTES,
                    model_version="deepseek_v4",
                    state_content_bytes=640,
                )
            )
        cand_buf = torch.full((16, 2), -1, dtype=torch.int32, device=dev)
        topk_buf = torch.full((16, 4), -1, dtype=torch.int32, device=dev)
        indexer_l2 = DeepseekV41Indexer(
            vllm_config=vcfg,
            config=vcfg.model_config.hf_config,
            hidden_size=HIDDEN_SIZE,
            q_lora_rank=Q_LORA_RANK,
            quant_config=None,
            cache_config=vcfg.cache_config,
            topk_indices_buffer=topk_buf,
            compress_ratio=2,
            prefix="model.layers.2.attn.indexer",
            owns_k=True,
            k_cache=idx_l2,
            main_head_dim=MAIN_HEAD_DIM,
        )
        indexer_l20 = DeepseekV41Indexer(
            vllm_config=vcfg,
            config=vcfg.model_config.hf_config,
            hidden_size=HIDDEN_SIZE,
            q_lora_rank=Q_LORA_RANK,
            quant_config=None,
            cache_config=vcfg.cache_config,
            topk_indices_buffer=topk_buf,
            compress_ratio=1,
            prefix="model.layers.20.attn.indexer",
            owns_k=True,
            k_cache=idx_l20,
            main_head_dim=MAIN_HEAD_DIM,
            candidate_block_buffer=cand_buf,
            candidate_block_size=4,
            candidate_write=True,
        )
        indexer_l24 = DeepseekV41Indexer(
            vllm_config=vcfg,
            config=vcfg.model_config.hf_config,
            hidden_size=HIDDEN_SIZE,
            q_lora_rank=Q_LORA_RANK,
            quant_config=None,
            cache_config=vcfg.cache_config,
            topk_indices_buffer=topk_buf,
            compress_ratio=1,
            prefix="model.layers.24.attn.indexer",
            owns_k=False,
            k_cache=idx_l20,
            main_head_dim=MAIN_HEAD_DIM,
            candidate_block_buffer=cand_buf,
            candidate_block_size=4,
            candidate_write=False,
        )
        with monkeypatch.context() as mp:
            mp.setattr(rope_lib, "_ROPE_DICT", {})
            rotary = upstream_attn.build_deepseek_v4_rope(
                vcfg.model_config.hf_config,
                head_dim=MAIN_HEAD_DIM,
                rope_head_dim=ROPE_HEAD_DIM,
                max_position_embeddings=256,
                compress_ratio=1,
            )
    for seed_i, mod in enumerate(
        (comp_l2, comp_l20, indexer_l2, indexer_l20, indexer_l24), start=51
    ):
        _init_module_bf16(mod, seed_i)

    # Snapshot CPU reference inputs & compute independent CPU references before
    # moving modules to TPU so we verify actual compiled kernel numerics,
    # ranking (> topk valid keys), and block-max candidates.
    positions_cpu = torch.tensor(
        [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 0, 1, 0, 0], dtype=torch.int32
    )
    gen = torch.Generator().manual_seed(99)
    hidden_cpu = (
        torch.randn((16, HIDDEN_SIZE), generator=gen, dtype=torch.float32) * 0.25
    ).bfloat16()
    q_lora_cpu = (
        torch.randn((16, Q_LORA_RANK), generator=gen, dtype=torch.float32) * 0.25
    ).bfloat16()
    weights_cpu = (0.5 + torch.rand((16, 4), generator=gen) * 2.5).bfloat16()
    cos_sin_cpu = _cos_sin_table_cpu(rotary)

    with torch.no_grad():
        kv_score_2_ref = comp_l2.project(hidden_cpu)
        lat2_ref_odd_req0 = torch.cat(
            [
                _oracle_pair_compress(
                    kv_score_2_ref[i : i + 1],
                    kv_score_2_ref[i + 1 : i + 2],
                    cast(torch.Tensor, comp_l2.norm.weight),
                    comp_l2.rms_norm_eps,
                )
                for i in range(0, 12, 2)
            ],
            dim=0,
        )
        lat2_ref_odd_req1 = _oracle_pair_compress(
            kv_score_2_ref[12:13],
            kv_score_2_ref[13:14],
            cast(torch.Tensor, comp_l2.norm.weight),
            comp_l2.rms_norm_eps,
        )
        lat20_ref_req0 = rms_norm(
            comp_l20.project(hidden_cpu[:12]).float(),
            cast(torch.Tensor, comp_l20.norm.weight).float(),
            comp_l20.rms_norm_eps,
        ).to(torch.bfloat16)

        def _ref_row_scores(
            idx_mod_cpu: DeepseekV41Indexer,
            lat_keys: torch.Tensor,
            key_positions: torch.Tensor,
            q_row_in: torch.Tensor,
            q_pos: int,
            w_row_in: torch.Tensor,
            k_owner: DeepseekV41Indexer | None = None,
        ) -> torch.Tensor:
            key_src = idx_mod_cpu if k_owner is None else k_owner
            q_pre, _ = idx_mod_cpu.wq_b(q_row_in)
            q_rot = _cpu_trailing_rope(
                q_pre.view(1, idx_mod_cpu.n_head, idx_mod_cpu.head_dim),
                cos_sin_cpu[torch.tensor([q_pos], dtype=torch.long)],
            )[0].float()
            k_pre, _ = key_src.wk(lat_keys)
            k_rot = _cpu_trailing_rope(
                key_src.k_norm(k_pre),
                cos_sin_cpu[key_positions.long()],
            ).float()
            w_scale = (
                w_row_in.float()
                * (idx_mod_cpu.n_head**-0.5)
                * idx_mod_cpu.softmax_scale
            )
            return (torch.relu(q_rot @ k_rot.T) * w_scale.unsqueeze(-1)).sum(dim=0)

        scores_l2_row11 = _ref_row_scores(
            indexer_l2,
            lat2_ref_odd_req0,
            torch.arange(0, 12, 2, dtype=torch.int32),
            q_lora_cpu[11:12],
            11,
            weights_cpu[11],
        )
        scores_l24_row11 = _ref_row_scores(
            indexer_l24,
            lat20_ref_req0,
            torch.arange(0, 12, dtype=torch.int32),
            q_lora_cpu[11:12],
            11,
            weights_cpu[11],
            k_owner=indexer_l20,
        )

    rotary = rotary.to(dev)
    for mod in (comp_l2, comp_l20, indexer_l2, indexer_l20, indexer_l24):
        mod.to(dev)

    runner = _RunnerTestHarness(vcfg, dev, max_num_reqs=4)
    mgr = KVCacheManager(runner)
    specs = mgr.get_kv_cache_spec()
    groups = kcu.get_kv_cache_groups(vcfg, specs.copy())
    bpb = (
        kcu.get_kv_cache_config_from_groups(vcfg, groups, GIB_BYTES)
        .kv_cache_tensors[0]
        .block_stride
    )
    kv_cfg = kcu.get_kv_cache_config_from_groups(vcfg, groups, bpb * 4)
    mgr.initialize_kv_cache(kv_cfg)

    assert idx_l2.paged_cache_rows is not None and idx_l8.paged_cache_rows is not None
    assert idx_l14.paged_cache_rows is not None and idx_l20.paged_cache_rows is not None
    assert idx_l2.paged_cache_rows.raw.device.type == "tpu"
    assert (
        idx_l14.paged_cache_rows.page_record_stride == idx_l14.paged_cache_rows.shape[1]
    )
    assert idx_l20.paged_cache_rows.raw.shape == (4, 32, ROW_WORDS)

    assert comp_l2.state_cache is not None
    state_gid = next(
        idx
        for idx, g in enumerate(kv_cfg.kv_cache_groups)
        if comp_l2.state_cache.prefix in g.layer_names
    )
    cpu_bt = torch.tensor([[1], [2], [9], [9]], dtype=torch.int32)
    runner.input_batch.block_table[state_gid] = SimpleNamespace(
        max_num_blocks_per_req=1,
        get_cpu_tensor=lambda: cpu_bt,
    )
    positions_tpu = positions_cpu.to(dev)
    runner.position_ids = positions_tpu
    seq_lens_tpu = torch.tensor([12, 2, 0, 0], dtype=torch.int32, device=dev)
    cu_q_cpu = torch.tensor([0, 12, 14, 14, 14], dtype=torch.int32)
    cu_q_tpu = cu_q_cpu.to(dev)
    builder = AttentionMetadataBuilder(
        kv_cache_spec=kv_cfg.kv_cache_groups[state_gid].kv_cache_spec,
        layer_names=kv_cfg.kv_cache_groups[state_gid].layer_names,
        vllm_config=vcfg,
        device=dev,
        runner=runner,
        kv_cache_group_id=state_gid,
    )
    builder_ctx = AttentionMetadataBuilderContext(
        num_reqs=2,
        start_index=0,
        use_max_model_len=True,
        seq_lens=seq_lens_tpu,
        query_start_loc=cu_q_tpu,
        request_distribution=torch.tensor([0, 0, 2], dtype=torch.int32, device=dev),
    )
    runner.set_builder_context(builder_ctx)
    common_meta = CommonAttentionMetadata(
        query_start_loc=cu_q_tpu,
        query_start_loc_cpu=cu_q_cpu,
        seq_lens=seq_lens_tpu,
        num_reqs=4,
        num_actual_tokens=14,
        max_query_len=12,
        max_seq_len=12,
        block_table_tensor=cpu_bt,
        slot_mapping=torch.zeros(16, dtype=torch.int64, device=dev),
    )
    state_meta_tpu = builder.build(0, common_meta)

    paged_meta_tpu = _make_attn_meta(
        block_tables=torch.tensor(
            [[1, 2], [2, 3], [0, 0], [0, 0]], dtype=torch.int32, device=dev
        ),
        seq_lens=seq_lens_tpu,
        query_start_loc=cu_q_tpu,
    )
    meta_map_tpu = {
        comp_l2.state_cache.prefix: state_meta_tpu,
        "model.layers.2.attn": paged_meta_tpu,
        "model.layers.2.attn.indexer.k_cache": paged_meta_tpu,
        "model.layers.20.attn": paged_meta_tpu,
        "model.layers.20.attn.indexer.k_cache": paged_meta_tpu,
    }

    hidden_tpu = hidden_cpu.to(dev)
    q_lora_tpu = q_lora_cpu.to(dev)
    weights_tpu = weights_cpu.to(dev)

    def _compiled_step(
        h_in: torch.Tensor,
        qr_in: torch.Tensor,
        w_in: torch.Tensor,
        pos_in: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        lat2 = comp_l2(comp_l2.project(h_in), pos_in)
        comp_l2.insert_cache(lat2, pos_in, rotary)
        q2, _, w2 = indexer_l2(qr_in, lat2, w_in, pos_in, rotary)
        assert q2 is not None and w2 is not None
        tk2 = indexer_l2.indexer_op(h_in, (q2, None), pos_in, w2)
        lat20 = comp_l20(comp_l20.project(h_in), pos_in)
        comp_l20.insert_cache(lat20, pos_in, rotary)
        q20, _, w20 = indexer_l20(qr_in, lat20, w_in, pos_in, rotary)
        assert q20 is not None and w20 is not None
        indexer_l20.indexer_op(h_in, (q20, None), pos_in, w20)
        q24, _, w24 = indexer_l24(qr_in, None, w_in, pos_in, rotary)
        assert q24 is not None and w24 is not None
        tk24 = indexer_l24.indexer_op(h_in, (q24, None), pos_in, w24)
        return lat2, tk2, tk24

    torch.compiler.reset()
    compiled_fn = torch.compile(
        _compiled_step, backend="tpu", fullgraph=True, dynamic=False
    )
    with (
        set_vllm_model_wrapper_context(mesh=cast(Any, None), vllm_config=vcfg),
        override_forward_context(_forward_ctx(meta_map_tpu)),
        torch.no_grad(),
    ):
        for mod in (comp_l2, comp_l20, indexer_l2, indexer_l20, indexer_l24):
            _ = mod.kv_rope_op
        lat2_out, tk2_out, tk24_out = compiled_fn(
            hidden_tpu, q_lora_tpu, weights_tpu, positions_tpu
        )

    lat2_cpu = lat2_out.cpu()
    assert torch.isfinite(lat2_cpu).all()
    assert torch.allclose(lat2_cpu[1:12:2], lat2_ref_odd_req0, atol=5e-2, rtol=5e-2)
    assert torch.allclose(lat2_cpu[13:14], lat2_ref_odd_req1, atol=5e-2, rtol=5e-2)

    tk2_cpu = tk2_out.cpu()
    tk24_cpu = tk24_out.cpu()
    assert tk2_cpu.shape == (16, 4) and tk24_cpu.shape == (16, 4)
    # Row 11 has 6 valid ratio-2 keys and 12 valid ratio-1 keys (both > topk=4);
    # verify TPU top-K matches CPU reference scores within BF16 tolerance.
    sel2 = tk2_cpu[11].tolist()
    assert len(set(sel2)) == 4 and all(0 <= idx < 6 for idx in sel2)
    ref_top2 = torch.topk(scores_l2_row11, k=4).values
    ref_bot2 = torch.topk(scores_l2_row11, k=4, largest=False).values
    assert float(ref_top2.sum() - ref_bot2.sum()) > 1e-2
    assert torch.isclose(
        scores_l2_row11[sel2].sum(), ref_top2.sum(), atol=1e-3, rtol=2e-2
    )
    assert tk2_cpu[13, 0].item() == 0

    cand11 = cand_buf.cpu()[11].tolist()
    assert len(set(cand11)) == 2 and all(0 <= b < 3 for b in cand11)
    assert 2 in cand11
    assert cand_buf.cpu()[13, 0].item() == 0

    # Consumer `indexer_l24` scores only the 8 keys expanded from `cand11`
    # (tail block 2 plus the winning block of {0, 1}), excluding 4 keys so
    # ignoring `candidate_indices` yields an out-of-candidate, higher-scoring
    # unrestricted top-4 and fails both assertions below.
    allowed24 = [bid * 4 + off for bid in cand11 if bid >= 0 for off in range(4)]
    assert len(allowed24) == 8
    unres_top24 = torch.topk(scores_l24_row11, k=4)
    ref_top24 = torch.topk(scores_l24_row11[allowed24], k=4)
    ref_bot24 = torch.topk(scores_l24_row11[allowed24], k=4, largest=False)
    assert set(unres_top24.indices.tolist()) - set(allowed24)
    assert not torch.isclose(
        unres_top24.values.sum(), ref_top24.values.sum(), atol=1e-3, rtol=2e-2
    )
    sel24 = tk24_cpu[11].tolist()
    assert len(set(sel24)) == 4 and all(idx in allowed24 for idx in sel24)
    assert float(ref_top24.values.sum() - ref_bot24.values.sum()) > 1e-2
    assert torch.isclose(
        scores_l24_row11[sel24].sum(), ref_top24.values.sum(), atol=1e-3, rtol=2e-2
    )

    for raw_root in runner.kv_cache_raw_tensors:
        assert int(raw_root[0].cpu().abs().max().item()) == 0
    runner.zero_blocks_public([0, 1, 2])
    for raw_root in runner.kv_cache_raw_tensors:
        assert int(raw_root[0].cpu().abs().max().item()) == 0
        assert int(raw_root[1].cpu().abs().max().item()) == 0
        assert int(raw_root[2].cpu().abs().max().item()) == 0
