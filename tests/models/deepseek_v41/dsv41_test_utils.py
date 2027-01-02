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
"""Shared test configs, cache stubs, runner harness, and references for DSv4.1."""

from __future__ import annotations

from collections.abc import Callable
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
from vllm.config import (
    AttentionConfig,
    CacheConfig,
    DeviceConfig,
    ParallelConfig,
    SchedulerConfig,
    VllmConfig,
)
from vllm.forward_context import ForwardContext
from vllm.transformers_utils.configs.deepseek_v41 import DeepseekV41Config
from vllm.v1.kv_cache_interface import KVCacheConfig

from vllm_torchtpu.layers.core.attention_metadata import (
    AttentionMetadata,
    AttentionMetadataBuilderContext,
)
from vllm_torchtpu.models.deepseek_v41 import cache as cache_mod
from vllm_torchtpu.models.deepseek_v41.cache import ROW_WORDS
from vllm_torchtpu.models.deepseek_v41.indexer import INDEX_HEAD_DIM
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

GIB_BYTES: int = 1 << 30
MAIN_HEAD_DIM: int = 512
ROPE_HEAD_DIM: int = 64
HIDDEN_SIZE: int = 64
Q_LORA_RANK: int = 32
SLIDING_WINDOW: int = 8
KEYS_PER_WORD_ROW: int = 2
BF16_SHIFT_BITS: int = 16
BF16_ODD_MASK: int = -65536


class JaxBackedTensor(torch.Tensor):
    """Minimal JAX-backed tensor wrapper for CPU custom-op bridge unit tests."""

    @staticmethod
    def __new__(cls, elem: jax.Array, env: object = None) -> JaxBackedTensor:
        del env
        dtype_map = {
            jnp.dtype(jnp.int32): torch.int32,
            jnp.dtype(jnp.bfloat16): torch.bfloat16,
            jnp.dtype(jnp.uint8): torch.uint8,
            jnp.dtype(jnp.float32): torch.float32,
        }
        shape = tuple(int(dim) for dim in elem.shape)
        base = torch.empty(shape, dtype=dtype_map[jnp.dtype(elem.dtype)])
        return base.as_subclass(cls)

    def __init__(self, elem: jax.Array, env: object = None) -> None:
        self._elem = elem
        self._env = env

    def to_numpy(self) -> np.ndarray:
        return np.asarray(self._elem)


class StubModelConfig:
    """Minimal ModelConfig stand-in for DeepSeek-V4.1 unit tests."""

    def __init__(
        self,
        hf_config: DeepseekV41Config,
        max_model_len: int,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        self.hf_config = hf_config
        self.hf_text_config = hf_config
        self.dtype = dtype
        self.max_model_len = max_model_len
        self.model = "deepseek-v41"
        self.tokenizer = "deepseek-v41"
        self.is_hybrid = False
        self.encoder_config = None
        self.disable_sliding_window = False
        self.quantization = None
        self.enable_trace_replay = False

    def get_sliding_window(self) -> int | None:
        return int(self.hf_config.sliding_window)


def make_dsv41_vllm_config(
    *,
    block_size: int | None = 16,
    cache_dtype: str = "auto",
    model_dtype: torch.dtype = torch.bfloat16,
    max_model_len: int = 256,
    max_position_embeddings: int | None = None,
    max_num_seqs: int = 4,
    max_num_batched_tokens: int = 64,
    num_attention_heads: int = 4,
    hidden_size: int = HIDDEN_SIZE,
    q_lora_rank: int = Q_LORA_RANK,
    o_groups: int = 1,
    o_lora_rank: int = 32,
    index_n_heads: int = 4,
    index_topk: int = 8,
    sliding_window: int = SLIDING_WINDOW,
    compress_ratios: list[int] | None = None,
    kv_source_layer_ids: list[int] | None = None,
    index_source_layer_ids: list[int] | None = None,
    candidate_source_layer_id: int = 19,
    candidate_block_size: int = 4,
    candidate_topk_blocks: int = 4,
    tp_size: int = 1,
    device: str = "cpu",
    swa_bounded_replay: bool = False,
    enable_prefix_caching: bool | None = None,
) -> VllmConfig:
    """Build a compact DeepSeek-V4.1 VllmConfig for CPU and TPU unit tests."""
    hf_cfg = DeepseekV41Config(
        vocab_size=256,
        hidden_size=hidden_size,
        intermediate_size=128,
        moe_intermediate_size=64,
        num_hidden_layers=40,
        num_attention_heads=num_attention_heads,
        num_key_value_heads=num_attention_heads,
        n_routed_experts=4,
        n_shared_experts=1,
        num_experts_per_tok=2,
        kv_lora_rank=MAIN_HEAD_DIM - ROPE_HEAD_DIM,
        q_lora_rank=q_lora_rank,
        o_lora_rank=o_lora_rank,
        o_groups=o_groups,
        qk_nope_head_dim=64,
        qk_rope_head_dim=ROPE_HEAD_DIM,
        v_head_dim=64,
        head_dim=MAIN_HEAD_DIM,
        index_n_heads=index_n_heads,
        index_head_dim=INDEX_HEAD_DIM,
        index_topk=index_topk,
        sliding_window=sliding_window,
        max_position_embeddings=(
            max_model_len
            if max_position_embeddings is None
            else max_position_embeddings
        ),
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        compress_rope_theta=10000.0,
        candidate_source_layer_id=candidate_source_layer_id,
        candidate_block_size=candidate_block_size,
        candidate_topk_blocks=candidate_topk_blocks,
        text_config={"rope_scaling": {"rope_type": "default"}},
    )
    if compress_ratios is not None:
        hf_cfg.compress_ratios = list(compress_ratios)
    if kv_source_layer_ids is not None:
        hf_cfg.kv_source_layer_ids = list(kv_source_layer_ids)
    if index_source_layer_ids is not None:
        hf_cfg.index_source_layer_ids = list(index_source_layer_ids)

    cache_cfg = CacheConfig(
        block_size=cast(Any, block_size),
        cache_dtype=cast(Any, cache_dtype),
        enable_prefix_caching=(
            swa_bounded_replay
            if enable_prefix_caching is None
            else enable_prefix_caching
        ),
        swa_bounded_replay=swa_bounded_replay,
    )
    cache_cfg.kv_cache_layout = "BLHNC"
    vcfg = VllmConfig(
        cache_config=cache_cfg,
        parallel_config=ParallelConfig(tensor_parallel_size=1),
        device_config=DeviceConfig(device=cast(Any, device)),
        attention_config=AttentionConfig(sparse_mla_prefill_workspace_factor=5),
    )
    vcfg.parallel_config.tensor_parallel_size = tp_size
    vcfg.model_config = cast(Any, StubModelConfig(hf_cfg, max_model_len, model_dtype))
    vcfg.scheduler_config = SchedulerConfig(
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=max_num_batched_tokens,
        max_model_len=max_model_len,
        is_encoder_decoder=False,
    )
    return vcfg


def make_attn_meta(
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    query_start_loc: torch.Tensor,
    positions: torch.Tensor | None = None,
) -> AttentionMetadata:
    dev = seq_lens.device
    pos = (
        torch.zeros(1, dtype=torch.int32, device=dev)
        if positions is None
        else positions
    )
    return AttentionMetadata(
        input_positions=pos,
        block_tables=block_tables.reshape(-1),
        seq_lens=seq_lens,
        query_start_loc=query_start_loc,
        request_distribution=torch.zeros(3, dtype=torch.int32, device=dev),
    )


def forward_ctx(
    attn_metadata: Any,
    additional_kwargs: dict[str, Any] | None = None,
) -> ForwardContext:
    return ForwardContext(
        no_compile_layers={},
        attn_metadata=attn_metadata,
        slot_mapping={},
        additional_kwargs={} if additional_kwargs is None else dict(additional_kwargs),
    )


def cpu_trailing_rope(inputs: torch.Tensor, cos_sin: torch.Tensor) -> torch.Tensor:
    """Reference trailing-channel rotary embedding on CPU."""
    rot_dim = cos_sin.shape[-1]
    cs = cos_sin.float()
    if inputs.ndim == 3:
        cs = cs.unsqueeze(1)
    cos, sin = cs.chunk(2, dim=-1)
    x_rot = inputs[..., -rot_dim:].float()
    x_even, x_odd = x_rot[..., 0::2], x_rot[..., 1::2]
    y_even = x_even * cos - x_odd * sin
    y_odd = x_even * sin + x_odd * cos
    y_rot = torch.stack((y_even, y_odd), dim=-1).flatten(-2).to(inputs.dtype)
    return torch.cat((inputs[..., :-rot_dim], y_rot), dim=-1)


class RunnerTestHarness(TPUModelRunner):
    """Lightweight TPUModelRunner harness for KV cache allocation tests."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        device: torch.device,
        max_num_reqs: int = 4,
        max_model_len: int = 256,
    ) -> None:
        self.vllm_config = vllm_config
        self.cache_config = vllm_config.cache_config
        self.model_config = vllm_config.model_config
        self.parallel_config = vllm_config.parallel_config
        self.scheduler_config = vllm_config.scheduler_config
        self.speculative_config = None
        self.device = device
        self.kv_cache_dtype = torch.bfloat16
        self._unified_kv_layout = False
        self._mamba_num_blocks = None
        self._uniform_mamba_layout = False
        self._subpage_kernel_block_size = None
        self.pcp_manager = None
        self.use_spmd = False
        self.enforce_eager = True
        self.max_num_reqs = max_num_reqs
        self.most_model_len = max_model_len
        self.kv_cache_config = None
        self.kv_caches = []
        self.kv_cache_raw_tensors = []
        self.shared_kv_cache_layers = {}
        self.runner_only_attn_layers = set()
        self.block_table_cpu = torch.zeros((max_num_reqs, 8), dtype=torch.int32)
        self.attn_groups = []
        self._pool_block_split = 1
        self._mamba_copy_plan = []
        self.bm_pool_layout = None
        self._registered_h2d_sources = set()
        self._free_h2d_sources = {}
        self._unfenced_h2d_sources = []
        self.position_ids = torch.zeros(16, dtype=torch.int32, device=device)
        self.input_batch = SimpleNamespace(block_table=[])
        self._precompile_dense_kv_cache_block_copies = MagicMock()
        self._precompile_side_buffer_block_copies = MagicMock()
        self._initialize_attention_kernels = MagicMock()
        self._precompile_substitute_placeholder_token = MagicMock()
        self._precompile_mamba_state_seed_copies = MagicMock()

    def may_reinitialize_input_batch(
        self,
        kv_cache_config: KVCacheConfig,
        kernel_block_sizes: list[int] | None = None,
    ) -> None:
        del kernel_block_sizes
        tables = [
            SimpleNamespace(
                max_num_blocks_per_req=4,
                get_cpu_tensor=lambda: torch.zeros(
                    (self.max_num_reqs, 4), dtype=torch.int32
                ),
            )
            for _ in kv_cache_config.kv_cache_groups
        ]
        self.input_batch = SimpleNamespace(block_table=tables)

    def set_builder_context(self, ctx: AttentionMetadataBuilderContext) -> None:
        self._attn_metadata_builder_ctx = ctx

    def zero_blocks_public(self, block_ids: list[int]) -> None:
        self._zero_block_ids(block_ids)


def cpu_gather_cache_rows(pool: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    pool_2d = pool.reshape(-1, ROW_WORDS)
    valid = (idx >= 0) & (idx < pool_2d.shape[0])
    safe = idx.masked_fill(~valid, 0).long()
    return pool_2d.index_select(0, safe).masked_fill(~valid.unsqueeze(-1), 0)


def cpu_write_sub_rows_in_place(
    bank: torch.Tensor,
    updates: torch.Tensor,
    slots: torch.Tensor,
    *,
    after: torch.Tensor | None = None,
    page_tokens: int = 16,
    write_after_flags: list[bool] | None = None,
) -> None:
    assert page_tokens > 0 and (page_tokens & (page_tokens - 1)) == 0, (
        f"page_tokens must be a positive power of two; got {page_tokens}"
    )
    if write_after_flags is not None:
        write_after_flags.append(after is not None)
    sub = bank.view(-1, updates.shape[1])
    loc = slots.long()
    valid = (loc >= 0) & (loc < sub.shape[0])
    sub[loc[valid]] = updates[valid]


def install_cpu_cache_ops(
    monkeypatch: pytest.MonkeyPatch,
    *,
    pack_fp8: Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]],
) -> list[bool]:
    """Patch DeepSeek-V4.1 cache custom ops with shared CPU reference stubs."""
    write_after_flags: list[bool] = []

    def _write(
        bank: torch.Tensor,
        updates: torch.Tensor,
        slots: torch.Tensor,
        *,
        after: torch.Tensor | None = None,
        page_tokens: int = 16,
    ) -> None:
        cpu_write_sub_rows_in_place(
            bank,
            updates,
            slots,
            after=after,
            page_tokens=page_tokens,
            write_after_flags=write_after_flags,
        )

    monkeypatch.setattr(
        cache_mod.cache_op, "dsv41_gather_cache_rows", cpu_gather_cache_rows
    )
    monkeypatch.setattr(cache_mod.cache_op, "dsv41_write_sub_rows_in_place", _write)
    monkeypatch.setattr(cache_mod.cache_op, "dsv41_pack_fp8_kv_rows", pack_fp8)
    return write_after_flags


def unpack_split_bf16_keys(words: torch.Tensor) -> torch.Tensor:
    keys_words = words.reshape(-1, INDEX_HEAD_DIM // 2)
    even = (keys_words << BF16_SHIFT_BITS).view(torch.float32).to(torch.bfloat16)
    odd = (keys_words & BF16_ODD_MASK).view(torch.float32).to(torch.bfloat16)
    return torch.cat((even, odd), dim=-1).float()


def _fold_ref_k_pool(k_pool: torch.Tensor, page_rows: int) -> torch.Tensor:
    if page_rows <= 0 or (k_pool.ndim == 3 and k_pool.shape[1] == page_rows):
        return k_pool
    return k_pool.reshape(-1, page_rows, k_pool.shape[-1])


def ref_paged_indexer_topk(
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
    k_pool = _fold_ref_k_pool(k_pool, page_rows)
    num_tokens = q.shape[0]
    rows_per_page = k_pool.shape[1]
    keys_per_page = KEYS_PER_WORD_ROW * rows_per_page
    pool_keys = unpack_split_bf16_keys(k_pool).view(
        k_pool.shape[0], keys_per_page, INDEX_HEAD_DIM
    )
    out = torch.full((num_tokens, topk), -1, dtype=torch.int32, device=q.device)
    for s in range(seq_lens.shape[0]):
        start = int(cu_q_lens[s].item())
        end = int(cu_q_lens[s + 1].item())
        q_len = end - start
        if q_len <= 0:
            continue
        seq_len = int(seq_lens[s].item())
        ctx_base = seq_len - q_len
        for row_i in range(start, end):
            pos = ctx_base + (row_i - start)
            num_valid = (pos + 1) // compress_ratio
            if candidate_indices is not None:
                cands = candidate_indices[row_i].tolist()
                valid_pos = [c for c in cands if 0 <= c < num_valid]
            else:
                valid_pos = list(range(num_valid))
            if not valid_pos:
                continue
            scored: list[tuple[float, int]] = []
            q_row = q[row_i].float()
            w_row = weights[row_i].float().squeeze(-1)
            for kp in valid_pos:
                page_col = kp // keys_per_page
                in_page = kp % keys_per_page
                phys_page = int(block_tables[s, page_col].item())
                k_vec = pool_keys[phys_page, in_page]
                dot = torch.relu(q_row @ k_vec)
                score = float((dot * w_row).sum().item())
                scored.append((score, kp))
            scored.sort(key=lambda pair: (-pair[0], pair[1]))
            chosen = [kp for _, kp in scored[:topk]]
            out[row_i, : len(chosen)] = torch.tensor(
                chosen, dtype=torch.int32, device=q.device
            )
    return out


def ref_paged_indexer_topk_with_candidates(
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
    k_pool = _fold_ref_k_pool(k_pool, page_rows)
    num_tokens = q.shape[0]
    rows_per_page = k_pool.shape[1]
    keys_per_page = KEYS_PER_WORD_ROW * rows_per_page
    pool_keys = unpack_split_bf16_keys(k_pool).view(
        k_pool.shape[0], keys_per_page, INDEX_HEAD_DIM
    )
    topk_out = torch.full((num_tokens, topk), -1, dtype=torch.int32, device=q.device)
    cand_out = torch.full(
        (num_tokens, candidate_topk_blocks), -1, dtype=torch.int32, device=q.device
    )
    for s in range(seq_lens.shape[0]):
        start = int(cu_q_lens[s].item())
        end = int(cu_q_lens[s + 1].item())
        q_len = end - start
        if q_len <= 0:
            continue
        seq_len = int(seq_lens[s].item())
        ctx_base = seq_len - q_len
        for row_i in range(start, end):
            pos = ctx_base + (row_i - start)
            num_valid = (pos + 1) // compress_ratio
            if num_valid <= 0:
                continue
            scored: list[tuple[float, int]] = []
            block_max: dict[int, float] = {}
            q_row = q[row_i].float()
            w_row = weights[row_i].float().squeeze(-1)
            for kp in range(num_valid):
                page_col = kp // keys_per_page
                in_page = kp % keys_per_page
                phys_page = int(block_tables[s, page_col].item())
                k_vec = pool_keys[phys_page, in_page]
                score = float((torch.relu(q_row @ k_vec) * w_row).sum().item())
                scored.append((score, kp))
                bid = kp // candidate_block_size
                if bid not in block_max or score > block_max[bid]:
                    block_max[bid] = score
            scored.sort(key=lambda pair: (-pair[0], pair[1]))
            chosen = [kp for _, kp in scored[:topk]]
            topk_out[row_i, : len(chosen)] = torch.tensor(
                chosen, dtype=torch.int32, device=q.device
            )
            tail_block = (num_valid - 1) // candidate_block_size
            block_max[tail_block] = float("inf")
            ranked_blocks = sorted(
                block_max.items(), key=lambda pair: (-pair[1], pair[0])
            )
            chosen_blocks = [bid for bid, _ in ranked_blocks[:candidate_topk_blocks]]
            cand_out[row_i, : len(chosen_blocks)] = torch.tensor(
                chosen_blocks, dtype=torch.int32, device=q.device
            )
    return topk_out, cand_out
