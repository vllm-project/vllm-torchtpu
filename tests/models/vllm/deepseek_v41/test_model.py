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
"""Unit tests for DeepSeek-V4.1 TPU backbone assembly, CED replay, and guards."""

from __future__ import annotations

import dataclasses
import os
import subprocess
import sys
from collections import Counter
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer
from vllm import forward_context as fc_mod
from vllm.config import (
    AttentionConfig,
    CacheConfig,
    CompilationMode,
    DeviceConfig,
    EngramConfig,
    ParallelConfig,
    SchedulerConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.distributed import parallel_state as ps_mod
from vllm.forward_context import BatchDescriptor, DPMetadata, ForwardContext
from vllm.model_executor.kernels.mhc.torch import mhc_post_torch
from vllm.models.deepseek_v41.common import engram as upstream_engram
from vllm.platforms import current_platform
from vllm.transformers_utils.configs.deepseek_v41 import DeepseekV41Config
from vllm.utils.torch_utils import set_default_torch_dtype
from vllm.v1.core import kv_cache_planning as kv_cache_utils
from vllm.v1.kv_cache_interface import KVCacheConfig

from vllm_torchtpu.layers.adapter import token_padding
from vllm_torchtpu.layers.adapter.custom_ops import deepseek_v41 as dsv41_ops
from vllm_torchtpu.layers.core.attention_metadata import (
    AttentionMetadata,
    HostScheduleSnapshot,
)
from vllm_torchtpu.models.vllm.deepseek_v41 import (
    ROPE_WORDS,
    ROW_WORDS,
    DsV41CacheMixin,
    TpuDPSharedEngramStorage,
)
from vllm_torchtpu.models.vllm.deepseek_v41 import engram as engram_mod
from vllm_torchtpu.models.vllm.deepseek_v41 import model as model_mod
from vllm_torchtpu.models.vllm.deepseek_v41 import (
    moe as moe_mod,
)
from vllm_torchtpu.models.vllm.deepseek_v41.attention import DeepseekV41Attention
from vllm_torchtpu.models.vllm.deepseek_v41.compressor import DeepseekCompressor
from vllm_torchtpu.models.vllm.deepseek_v41.indexer import DeepseekV41Indexer
from vllm_torchtpu.models.vllm.deepseek_v41.metadata import replay_starts
from vllm_torchtpu.models.vllm.deepseek_v41.model import (
    DeepseekV41DecoderLayer,
    DeepseekV41ForCausalLM,
    DeepseekV41FullStage,
    DeepseekV41Model,
    _ced_config,
    _mean_hc_streams,
    collapse,
    mhc_post,
)
from vllm_torchtpu.models.vllm.vllm_model_wrapper_context import (
    set_vllm_model_wrapper_context,
)
from vllm_torchtpu.runner.kv_cache_manager import KVCacheManager
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner
from vllm_torchtpu.spec_decode.utils import normalize_draft_config


def _host_meta(
    *,
    host_query_start_loc: tuple[int, ...],
    host_seq_lens: tuple[int, ...],
    host_prompt_lens: tuple[int, ...],
    host_replay_starts: tuple[int, ...] | None = None,
    **meta_kwargs: Any,
) -> AttentionMetadata:
    """Build ``AttentionMetadata`` with the runner's ``host_schedule`` snapshot."""
    meta = AttentionMetadata(**meta_kwargs)
    meta.host_schedule = HostScheduleSnapshot(
        query_start_loc=tuple(host_query_start_loc),
        seq_lens=tuple(host_seq_lens),
        prompt_lens=tuple(host_prompt_lens),
        replay_starts=(
            (0,) * len(host_seq_lens)
            if host_replay_starts is None
            else tuple(host_replay_starts)
        ),
    )
    return meta


class _StubCache(DsV41CacheMixin):
    def __init__(self, prefix: str, block_size: int = 4, dim: int = 16) -> None:
        super().__init__()
        self.prefix = prefix
        self.block_size = block_size
        self.kv_cache = torch.zeros((8, block_size, dim), dtype=torch.float32)


class _StubAttention(nn.Module):
    def __init__(
        self,
        vllm_config: Any,
        prefix: str = "",
        topk_indices_buffer: torch.Tensor | None = None,
        _aux: Any = None,
        candidate_block_buffer: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        hf_cfg = vllm_config.model_config.hf_config
        self.prefix = prefix
        self.window_size = int(hf_cfg.sliding_window)
        self.ced_global_from_encoder = False
        self.ced_decoder = False
        self.swa_cache_layer = _StubCache(
            f"{prefix}.swa",
            block_size=int(vllm_config.cache_config.block_size),
            dim=int(hf_cfg.hidden_size),
        )
        local_heads = max(
            1,
            int(hf_cfg.num_attention_heads)
            // max(1, int(vllm_config.parallel_config.tensor_parallel_size)),
        )
        self.attn_sink = nn.Parameter(
            torch.full((local_heads,), -float("inf"), dtype=torch.float32),
            requires_grad=False,
        )
        self.proj = nn.Linear(hf_cfg.hidden_size, hf_cfg.hidden_size, bias=False)
        self.kv_proj = nn.Linear(hf_cfg.hidden_size, hf_cfg.hidden_size, bias=False)
        self.register_buffer(
            "global_kv_cache",
            torch.zeros((64, hf_cfg.hidden_size), dtype=torch.float32),
            persistent=False,
        )
        self.encoder_kv_calls: list[torch.Tensor] = []
        self.topk_indices_buffer = topk_indices_buffer
        self.candidate_block_buffer = candidate_block_buffer

    def write_encoder_global_kv(
        self, hidden_states: torch.Tensor, positions: torch.Tensor
    ) -> None:
        if not torch.compiler.is_compiling():
            self.encoder_kv_calls.append(positions.detach().clone())
        kv_rows = self.kv_proj(hidden_states).float()
        self.global_kv_cache = self.global_kv_cache.index_copy(
            0, positions.long(), kv_rows
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        _kv_cache: Any = None,
    ) -> torch.Tensor:
        q = self.proj(hidden_states)
        meta: AttentionMetadata | None = None
        if fc_mod.is_forward_context_available():
            attn_meta = fc_mod.get_forward_context().attn_metadata
            if isinstance(attn_meta, dict):
                meta = cast(
                    AttentionMetadata | None,
                    attn_meta.get(self.swa_cache_layer.prefix),
                )

        active_count = (
            positions.shape[0]
            if meta is None
            else int(cast(torch.Tensor, meta.query_start_loc)[-1].item())
        )
        if not self.ced_global_from_encoder and active_count > 0:
            kv_rows = self.kv_proj(hidden_states[:active_count]).float()
            self.global_kv_cache = self.global_kv_cache.index_copy(
                0, positions[:active_count].long(), kv_rows
            )

        if meta is None:
            return q

        cache = self.swa_cache_layer.kv_cache
        starts = replay_starts(
            cast(torch.Tensor, meta.seq_lens).shape[0],
            hidden_states.device,
            ced_decoder=self.ced_decoder,
        )
        min_start = 0 if starts is None else int(starts[0].item())
        out_rows: list[torch.Tensor] = []
        table = cast(torch.Tensor, meta.block_tables)[0]
        bs = self.swa_cache_layer.block_size
        for row_idx, pos in enumerate(positions.tolist()):
            pos_i = int(pos)
            blk = int(table[pos_i // bs].item())
            if row_idx < active_count and blk >= 1:
                cache[blk, pos_i % bs] = hidden_states[row_idx].float()
            acc = q[row_idx].float()
            win_lo = max(min_start, pos_i - self.window_size + 1)
            for p in range(win_lo, pos_i + 1):
                b_p = int(table[p // bs].item())
                if b_p >= 1:
                    acc = acc + 0.1 * cache[b_p, p % bs]
            acc = acc + 0.05 * self.global_kv_cache[pos_i]
            out_rows.append(acc.to(hidden_states.dtype))
        return torch.stack(out_rows, dim=0)


class _StubMoE(nn.Module):
    def __init__(self, vllm_config: Any, prefix: str = "") -> None:
        super().__init__()
        hf_cfg = vllm_config.model_config.hf_config
        dim = int(hf_cfg.hidden_size)
        self.prefix = prefix
        self.use_native_mega_moe = False
        self.n_routed_experts = int(hf_cfg.n_routed_experts)
        self.n_redundant_experts = 0
        self.experts = nn.Linear(dim, dim, bias=False)
        self.observed_padding_masks: list[torch.Tensor] = []

    def forward(
        self, hidden_states: torch.Tensor, input_ids: torch.Tensor | None = None
    ) -> torch.Tensor:
        del input_ids
        if token_padding._padding_state is not None:
            self.observed_padding_masks.append(
                token_padding._padding_state.local_padding_mask.clone()
            )
        return self.experts(hidden_states)


class _StubEngram(nn.Module):
    def __init__(
        self,
        hf_config: Any,
        _quant_config: Any,
        _layout: Any,
        layer_hash_index: int,
        _tp: bool,
        prefix: str,
    ) -> None:
        super().__init__()
        self.layer_hash_index = layer_hash_index
        self.prefix = prefix
        self.bias = nn.Parameter(
            torch.linspace(0.2, 0.8, hf_config.hc_mult, dtype=torch.float32).unsqueeze(
                -1
            ),
            requires_grad=False,
        )
        self.staged = False
        self.prepared_hashes: list[torch.Tensor] = []
        self.forward_calls = 0

    def is_staged(self) -> bool:
        return self.staged

    def prepare_embeddings(self, hashes: torch.Tensor) -> None:
        self.prepared_hashes.append(hashes.detach().clone())

    def staged_device_tensors(self) -> tuple[torch.Tensor, ...]:
        return (self.bias,) if self.staged else ()

    def forward(
        self,
        hidden_states: torch.Tensor,
        hashes: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        self.forward_calls += 1
        scale = (hashes.float().mean(dim=-1, keepdim=True) + 1.0).unsqueeze(-1) * 0.1
        delta = self.bias.to(hidden_states.dtype) * scale.to(hidden_states.dtype)
        if mask is not None:
            delta = delta * mask[:, None, None].to(hidden_states.dtype)
        return hidden_states + delta


class _StubHashState(nn.Module):
    def __init__(self, _vllm_config: Any, layout: Any, swa_module: Any) -> None:
        super().__init__()
        self.num_layers = len(layout.layer_ids)
        self.swa_cache_module = swa_module
        self.lookback_depth = 3
        self.ready = True
        self.last_lookback: torch.Tensor | None = None

    def ensure_cache(self) -> bool:
        return self.ready

    def dummy_hashes(
        self, input_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        n = input_ids.numel()
        return (
            torch.zeros((n, self.num_layers, 2), dtype=torch.int32),
            torch.zeros((n,), dtype=torch.bool),
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        _query_start_loc: torch.Tensor,
        _dead_mask: torch.Tensor,
        lookback: torch.Tensor,
        _lookback_dead: torch.Tensor,
        _slots: torch.Tensor,
        _block_table: torch.Tensor,
    ) -> torch.Tensor:
        self.last_lookback = lookback.detach().clone()
        base = (input_ids.int() + positions.int()).unsqueeze(-1).unsqueeze(-1)
        return base.expand(input_ids.numel(), self.num_layers, 2).contiguous()


class _RealGateLinear(nn.Module):
    def __init__(
        self,
        input_size: int,
        output_size: int,
        bias: bool = False,
        out_dtype: torch.dtype = torch.float32,
        prefix: str = "",
    ) -> None:
        super().__init__()
        del prefix
        self.out_dtype = out_dtype
        self.weight = nn.Parameter(
            torch.empty(output_size, input_size), requires_grad=False
        )
        self.bias = nn.Parameter(torch.empty(output_size)) if bias else None

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, None]:
        return F.linear(x.to(self.out_dtype), self.weight.to(self.out_dtype)), None


class _RealSwiGLUExperts(nn.Module):
    def __init__(
        self,
        *,
        num_experts: int,
        top_k: int,
        hidden_size: int,
        intermediate_size: int,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        del kwargs
        self.top_k = top_k
        self.w13_weight = nn.Parameter(
            torch.empty(num_experts, 2 * intermediate_size, hidden_size),
            requires_grad=False,
        )
        self.w2_weight = nn.Parameter(
            torch.empty(num_experts, hidden_size, intermediate_size),
            requires_grad=False,
        )
        self.moe_config = SimpleNamespace(
            dp_size=1,
            pcp_size=1,
            moe_parallel_config=SimpleNamespace(use_ep=False),
        )
        self.routed_experts = SimpleNamespace(
            quant_method=SimpleNamespace(
                is_monolithic=False, supports_internal_mk=False
            ),
            custom_routing_function=None,
        )

    def forward(
        self,
        *,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        input_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del router_logits, input_ids
        return hidden_states


def _make_stub_config(
    *,
    num_hidden_layers: int = 4,
    kv_source_layer_ids: Sequence[int] = (2,),
    engram_layer_ids: Sequence[int] = (1,),
    sliding_window: int = 4,
    enable_prefix_caching: bool = False,
    swa_bounded_replay: bool = False,
    pp_size: int = 1,
    tp_size: int = 1,
    dp_size: int = 1,
    enable_ep: bool = False,
    pcp_size: int = 1,
    dcp_size: int = 1,
    use_ubatching: bool = False,
    lora_config: Any = None,
    spec_method: str | None = None,
    draft_window: int | None = 4,
    draft_layer_types: Sequence[str] | None = None,
    draft_tp_size: int | None = None,
) -> Any:
    hf_config = SimpleNamespace(
        hidden_size=16,
        vocab_size=32,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=4,
        n_group=1,
        n_routed_experts=8,
        num_experts_per_tok=2,
        n_shared_experts=None,
        dspark_n_routed_experts=4,
        dspark_num_experts_per_tok=2,
        dspark_target_layer_ids=[2, 3],
        dspark_markov_rank=4,
        dspark_block_size=2,
        num_nextn_predict_layers=2,
        hc_mult=4,
        hc_eps=1e-4,
        hc_sinkhorn_iters=2,
        rms_norm_eps=1e-6,
        sliding_window=sliding_window,
        index_topk=4,
        candidate_source_layer_id=0,
        candidate_topk_blocks=2,
        kv_source_layer_ids=list(kv_source_layer_ids),
        expert_dtype="fp8",
        engram_layer_ids=list(engram_layer_ids),
        engram_stub_layout=(
            SimpleNamespace(layer_ids=tuple(engram_layer_ids))
            if engram_layer_ids
            else None
        ),
    )
    draft_hf = SimpleNamespace(
        sliding_window=draft_window,
        layer_types=draft_layer_types,
        dspark_target_layer_ids=[2, 3],
    )
    spec_cfg = (
        None
        if spec_method is None
        else SimpleNamespace(
            method=spec_method,
            num_speculative_tokens=2,
            draft_tensor_parallel_size=draft_tp_size,
            draft_model_config=(
                SimpleNamespace(hf_config=draft_hf) if spec_method == "dspark" else None
            ),
        )
    )
    return SimpleNamespace(
        model_config=SimpleNamespace(hf_config=hf_config, dtype=torch.float32),
        quant_config=None,
        lora_config=lora_config,
        cache_config=SimpleNamespace(
            block_size=4,
            cache_dtype="auto",
            enable_prefix_caching=enable_prefix_caching,
            swa_bounded_replay=swa_bounded_replay,
        ),
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=pp_size,
            tensor_parallel_size=tp_size,
            data_parallel_size=dp_size,
            enable_expert_parallel=enable_ep,
            prefill_context_parallel_size=pcp_size,
            decode_context_parallel_size=dcp_size,
            use_ubatching=use_ubatching,
        ),
        scheduler_config=SimpleNamespace(
            max_num_batched_tokens=16,
            max_num_seqs=4,
            disable_hybrid_kv_cache_manager=False,
        ),
        compilation_config=SimpleNamespace(
            mode=0,
            compile_sizes=[6, 8],
            static_forward_context={},
            custom_ops=["none"],
            enabled_custom_ops=Counter(),
            disabled_custom_ops=Counter(),
        ),
        engram_config=(
            SimpleNamespace(dp_shared_memory=True) if engram_layer_ids else None
        ),
        speculative_config=spec_cfg,
        num_speculative_tokens=0 if spec_method is None else 2,
        num_lookahead_tokens=0 if spec_method is None else 2,
        additional_config={},
    )


def _install_stub_submodules(monkeypatch: pytest.MonkeyPatch) -> None:
    dummy_grp = SimpleNamespace(
        world_size=1,
        rank_in_group=0,
        is_first_rank=True,
        is_last_rank=True,
        cpu_group=None,
    )
    for group_attr in ("_TP", "_PP", "_DP", "_EP"):
        monkeypatch.setattr(ps_mod, group_attr, dummy_grp)
    monkeypatch.setattr("vllm.config.vllm._current_vllm_config", _make_stub_config())
    monkeypatch.setattr(model_mod, "get_mhc_post_op", lambda: mhc_post_torch)
    monkeypatch.setattr(model_mod, "DeepseekV41Attention", _StubAttention)
    monkeypatch.setattr(model_mod, "DeepseekV41MoE", _StubMoE)
    monkeypatch.setattr(model_mod, "Engram", _StubEngram)
    monkeypatch.setattr(model_mod, "NgramHashState", _StubHashState)
    monkeypatch.setattr(
        model_mod.upstream.EngramLayout,
        "from_config",
        classmethod(lambda _cls, cfg: cfg.engram_stub_layout),
    )
    monkeypatch.setattr(
        model_mod.upstream, "can_share_engram_tables", lambda _layout: True
    )
    monkeypatch.setattr(
        model_mod.upstream,
        "gather_engram_hashes",
        lambda hashes, *, dp_shared_memory=False: hashes,
    )
    monkeypatch.setattr(
        model_mod.upstream,
        "image_sentinel_mask",
        lambda ids: ids == 31,
    )
    monkeypatch.setattr(
        model_mod,
        "VocabParallelEmbedding",
        lambda num_embeddings, embedding_dim, **_kw: nn.Embedding(
            num_embeddings, embedding_dim
        ),
    )
    monkeypatch.setattr(
        model_mod.upstream,
        "ParallelLMHead",
        lambda num_embeddings, embedding_dim, **_kw: nn.Linear(
            embedding_dim, num_embeddings, bias=False
        ),
    )
    monkeypatch.setattr(
        model_mod.upstream,
        "LogitsProcessor",
        lambda _vocab_size, **_kw: lambda head, hidden, **_lkw: head(hidden),
    )


@contextmanager
def _forward_ctx(
    monkeypatch: pytest.MonkeyPatch,
    attn_meta: Any,
    *,
    dp_metadata: Any = None,
    batch_descriptor: Any = None,
) -> Iterator[ForwardContext]:
    ctx = ForwardContext(
        no_compile_layers={},
        attn_metadata=attn_meta,
        slot_mapping={},
        dp_metadata=dp_metadata,
        batch_descriptor=batch_descriptor,
    )
    with monkeypatch.context() as mp, fc_mod.override_forward_context(ctx):
        mp.setattr(
            model_mod.upstream,
            "is_forward_context_available",
            fc_mod.is_forward_context_available,
        )
        mp.setattr(
            model_mod.upstream,
            "get_forward_context",
            fc_mod.get_forward_context,
        )
        yield ctx


def _seed_deterministic(module: nn.Module, seed: int = 1234) -> None:
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for param in module.parameters():
            if param.is_floating_point():
                vals = torch.randn(param.shape, generator=gen, dtype=torch.float32)
                param.copy_((vals * 0.15).to(param.dtype))


@pytest.mark.parametrize("hc_mult", [1, 2, 4])
def test_collapse_mean_and_mhc_post_numerics(
    monkeypatch: pytest.MonkeyPatch, hc_mult: int
) -> None:
    monkeypatch.setattr(model_mod, "get_mhc_post_op", lambda: mhc_post_torch)
    gen = torch.Generator().manual_seed(42 + hc_mult)
    hidden = torch.randn((5, hc_mult, 16), generator=gen, dtype=torch.float32).to(
        torch.bfloat16
    )
    pre_mix = torch.softmax(
        torch.randn((5, hc_mult), generator=gen, dtype=torch.float32), dim=-1
    )
    expected_collapse = (hidden.float() * pre_mix.unsqueeze(-1)).sum(dim=1).bfloat16()
    expected_mean = hidden.float().mean(dim=1).bfloat16()
    torch.testing.assert_close(collapse(hidden, pre_mix), expected_collapse)
    torch.testing.assert_close(_mean_hc_streams(hidden), expected_mean)
    empty_hidden = torch.empty((0, hc_mult, 16), dtype=torch.bfloat16)
    assert _mean_hc_streams(empty_hidden).shape == (0, 16)

    layer_out = torch.randn((5, 16), generator=gen, dtype=torch.float32).bfloat16()
    post_mix = torch.rand((5, hc_mult, 1), generator=gen, dtype=torch.float32)
    res_mix = torch.softmax(
        torch.randn((5, hc_mult, hc_mult), generator=gen, dtype=torch.float32), dim=-1
    )
    recombined = mhc_post(layer_out, hidden, post_mix, res_mix)
    ref_recombined = mhc_post_torch(layer_out, hidden, post_mix, res_mix)
    assert recombined.dtype == torch.bfloat16
    torch.testing.assert_close(recombined, ref_recombined)


def test_decoder_layer_fp32_params_broadcast_and_layer0_engram(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_stub_submodules(monkeypatch)
    cfg = _make_stub_config(engram_layer_ids=(0,))
    with set_default_torch_dtype(torch.bfloat16):
        layer_no_eng = DeepseekV41DecoderLayer(cfg, prefix="model.layers.1")
        layer_eng0 = DeepseekV41DecoderLayer(
            cfg,
            prefix="model.layers.0",
            engram_layout=cfg.model_config.hf_config.engram_stub_layout,
        )
    for param in (
        layer_no_eng.hc_attn_fn,
        layer_no_eng.hc_ffn_fn,
        layer_no_eng.hc_attn_base,
        layer_no_eng.hc_ffn_base,
        layer_no_eng.hc_attn_scale,
        layer_no_eng.hc_ffn_scale,
    ):
        assert param.dtype == torch.float32

    _seed_deterministic(layer_no_eng, seed=77)
    _seed_deterministic(layer_eng0, seed=88)
    model_mod.finalize_mhc_broadcast_weights(nn.ModuleList([layer_no_eng]), 0, 1)
    model_mod.finalize_mhc_broadcast_weights(nn.ModuleList([layer_eng0]), 0, 1)

    x_2d = torch.randn((3, 16), dtype=torch.bfloat16)
    x_3d = x_2d.unsqueeze(1).expand(-1, 4, -1).contiguous()
    pos = torch.arange(3, dtype=torch.int32)
    ids = torch.tensor([1, 2, 3], dtype=torch.int32)
    one_hot_pre = torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 3, dtype=torch.float32)

    out_2d = layer_no_eng(x_2d, pos, ids)
    out_3d = layer_no_eng(x_3d, pos, ids, pre_mix=one_hot_pre)
    for got, ref in zip(out_2d[:5], out_3d[:5]):
        torch.testing.assert_close(got, ref, rtol=1e-2, atol=1e-2)

    # Layer-0 Engram must execute on both 2D and 3D stage-entry inputs and
    # project the Engram-modified streams rather than stale pre-Engram x_2d.
    hashes = torch.full((3, 1, 2), 5, dtype=torch.int32)
    mask = torch.tensor([True, True, False])
    eng_module = cast(_StubEngram, layer_eng0.engram)
    assert eng_module is not None
    eng0_without_hashes = layer_eng0(x_2d, pos, ids)
    eng0_with_2d = layer_eng0(x_2d, pos, ids, engram_hashes=hashes, engram_mask=mask)
    eng0_with_3d = layer_eng0(
        x_3d,
        pos,
        ids,
        pre_mix=one_hot_pre,
        engram_hashes=hashes,
        engram_mask=mask,
    )
    assert eng_module.forward_calls == 2
    assert not torch.allclose(eng0_without_hashes[0], eng0_with_2d[0])
    for got, ref in zip(eng0_with_2d[:5], eng0_with_3d[:5]):
        torch.testing.assert_close(got, ref, rtol=1e-2, atol=1e-2)

    # Intra-stage call captures pre-Engram stream mean when capture_previous_aux=True.
    ffn_out, res_state, post_mix, res_mix, ffn_pre, _ = eng0_without_hashes
    expected_pre_eng_aux = _mean_hc_streams(
        mhc_post(ffn_out, res_state, post_mix, res_mix)
    )
    _, _, _, _, _, captured_aux = layer_eng0(
        ffn_out,
        pos,
        ids,
        pre_mix=ffn_pre,
        post_mix=post_mix,
        res_mix=res_mix,
        residual=res_state,
        engram_hashes=hashes,
        engram_mask=mask,
        capture_previous_aux=True,
    )
    assert captured_aux is not None
    torch.testing.assert_close(captured_aux, expected_pre_eng_aux)


def test_stage_wrappers_avoid_cyclic_modules_and_trace_eager_compile(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_stub_submodules(monkeypatch)
    cfg = _make_stub_config(engram_layer_ids=())
    model = DeepseekV41Model(vllm_config=cfg, prefix="model")
    _seed_deterministic(model, seed=101)
    model.finalize_mhc_broadcast_weights()

    for stage_wrapper in (model.encoder_stage, model.decoder_stage):
        assert len(list(stage_wrapper.parameters())) == 0
        assert dict(stage_wrapper.named_children()) == {}

    full_stage = DeepseekV41FullStage(owner=model, stage_prefix="model.full_stage")
    assert dict(full_stage.named_children()) == {}

    stage_base = model_mod._StageBase(
        owner=model, stage_prefix="model.enc", compile_tag="v41_encoder"
    )
    assert stage_base.prefix == "v41_encoder"
    assert not hasattr(stage_base, "_compile_prefix")

    compiled_enc = torch.compile(
        model.encoder_stage.forward, backend="eager", fullgraph=True
    )
    compiled_dec = torch.compile(
        model.decoder_stage.forward, backend="eager", fullgraph=True
    )
    ids = torch.tensor([1, 2, 3, 4], dtype=torch.int32)
    pos = torch.arange(4, dtype=torch.int32)
    hidden, pre_mix, enc_aux = compiled_enc(ids, pos, None, None, None, None)
    assert enc_aux == []
    dec_out = compiled_dec(ids, pos, hidden, pre_mix)
    assert isinstance(dec_out, torch.Tensor)
    assert dec_out.shape == (4, 16)


@pytest.mark.parametrize(
    ("kwargs", "expected_enabled", "expected_cut"),
    [
        ({}, True, 2),
        ({"kv_source_layer_ids": ()}, False, 0),
        ({"kv_source_layer_ids": (0,), "num_hidden_layers": 4}, False, 0),
        ({"kv_source_layer_ids": (4,), "num_hidden_layers": 4}, False, 4),
        ({"use_ubatching": True}, False, 2),
        ({"lora_config": object()}, False, 2),
        (
            {"enable_prefix_caching": True, "swa_bounded_replay": False},
            False,
            2,
        ),
        (
            {"enable_prefix_caching": True, "swa_bounded_replay": True},
            True,
            2,
        ),
        ({"engram_layer_ids": (2,)}, False, 2),
        (
            {"spec_method": "dspark", "draft_window": 8, "sliding_window": 4},
            False,
            2,
        ),
        ({"spec_method": "dspark", "draft_window": None}, False, 2),
        (
            {
                "spec_method": "dspark",
                "draft_window": 4,
                "draft_layer_types": ("sliding_attention", "full_attention"),
            },
            False,
            2,
        ),
        (
            {
                "spec_method": "dspark",
                "draft_window": 4,
                "draft_layer_types": ("sliding_attention",),
            },
            True,
            2,
        ),
    ],
)
def test_ced_config_gate_matrix(
    kwargs: dict[str, Any], expected_enabled: bool, expected_cut: int
) -> None:
    cfg = _make_stub_config(**kwargs)
    engram_ids = cfg.model_config.hf_config.engram_layer_ids
    assert _ced_config(cfg, engram_ids) == (expected_enabled, expected_cut)


@pytest.mark.parametrize(
    ("bad_kwargs", "match"),
    [
        ({"pp_size": 2}, "pipeline_parallel_size=1"),
        ({"dp_size": 2, "enable_ep": False}, "enable_expert_parallel=True"),
        ({"pcp_size": 2}, "prefill_context_parallel_size"),
        ({"dcp_size": 2}, "decode_context_parallel_size"),
        ({"use_ubatching": True}, "use_ubatching"),
        ({"lora_config": object()}, "LoRA"),
        ({"spec_method": "eagle"}, "Unsupported speculative method"),
        (
            {"spec_method": "dspark", "draft_tp_size": 2},
            "draft_tensor_parallel_size to match tensor_parallel_size",
        ),
    ],
)
def test_causal_lm_rejects_unsupported_startup_configs(
    monkeypatch: pytest.MonkeyPatch, bad_kwargs: dict[str, Any], match: str
) -> None:
    _install_stub_submodules(monkeypatch)
    cfg = _make_stub_config(**bad_kwargs)
    with pytest.raises(NotImplementedError, match=match):
        DeepseekV41ForCausalLM(vllm_config=cfg, prefix="model")


def test_model_exposes_mhc_post_op_for_runner_prebuild(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_stub_submodules(monkeypatch)
    assert hasattr(DeepseekV41Model, "mhc_post_op")
    cfg = _make_stub_config(engram_layer_ids=())
    lm = DeepseekV41ForCausalLM(vllm_config=cfg, prefix="model")

    calls: list[int] = []

    def _spy_get_mhc_post_op() -> Any:
        calls.append(1)
        return mhc_post_torch

    monkeypatch.setattr(model_mod, "get_mhc_post_op", _spy_get_mhc_post_op)
    op_name = "mhc_post_op"
    discovered = [
        getattr(module, op_name)
        for module in lm.modules()
        if hasattr(type(module), op_name)
    ]
    assert len(calls) == 1
    assert discovered == [mhc_post_torch]


def test_causal_lm_gates_draft_tp_validation_to_dspark(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_stub_submodules(monkeypatch)
    cfg_ngram = _make_stub_config(tp_size=4, spec_method="ngram", draft_tp_size=1)
    lm_ngram = DeepseekV41ForCausalLM(vllm_config=cfg_ngram, prefix="model")
    assert lm_ngram.model.parallel_config.tensor_parallel_size == 4

    cfg_dspark = _make_stub_config(tp_size=4, spec_method="dspark", draft_tp_size=1)
    with pytest.raises(
        NotImplementedError,
        match="draft_tensor_parallel_size to match tensor_parallel_size",
    ):
        DeepseekV41ForCausalLM(vllm_config=cfg_dspark, prefix="model")


def test_causal_lm_accepts_dp_with_ep_and_rejects_specialized_decode_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_stub_submodules(monkeypatch)
    cfg = _make_stub_config(dp_size=2, enable_ep=True, spec_method="ngram")
    lm = DeepseekV41ForCausalLM(vllm_config=cfg, prefix="model")
    assert lm.num_local_physical_experts == 4
    with pytest.raises(NotImplementedError, match="Specialized decode"):
        lm.model(
            torch.tensor([1, 2], dtype=torch.int32),
            torch.tensor([0, 1], dtype=torch.int32),
            decode_step=object(),
        )
    with pytest.raises(NotImplementedError, match="intermediate_tensors"):
        lm.model(
            torch.tensor([1, 2], dtype=torch.int32),
            torch.tensor([0, 1], dtype=torch.int32),
            intermediate_tensors=cast(Any, object()),
        )


def test_full_vs_ced_replay_parity_aux_shift_and_garbage_prefix_isolation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_stub_submodules(monkeypatch)
    ids = torch.tensor([2, 3, 4, 5, 6, 7, 8, 9], dtype=torch.int32)
    pos = torch.arange(8, dtype=torch.int32)

    cfg_full = _make_stub_config(
        kv_source_layer_ids=(0,),
        engram_layer_ids=(1,),
        sliding_window=4,
        spec_method="dspark",
    )
    cfg_ced = _make_stub_config(
        kv_source_layer_ids=(2,),
        engram_layer_ids=(1,),
        sliding_window=4,
        spec_method="dspark",
    )
    lm_full = DeepseekV41ForCausalLM(vllm_config=cfg_full, prefix="model")
    lm_ced = DeepseekV41ForCausalLM(vllm_config=cfg_ced, prefix="model")
    assert lm_full.model._ced_enabled is False
    assert lm_ced.model._ced_enabled is True

    _seed_deterministic(lm_full, seed=2026)
    lm_ced.load_state_dict(lm_full.state_dict())
    lm_full.process_weights_after_loading()
    lm_ced.process_weights_after_loading()

    # DFlashProposer passes 1-based (3, 4); set_aux_hidden_state_layers shifts
    # back to 0-based (2, 3).
    lm_full.set_aux_hidden_state_layers((3, 4))
    lm_ced.set_aux_hidden_state_layers((3, 4))
    assert lm_full.model.aux_hidden_state_layers == (2, 3)
    assert lm_ced.model.aux_hidden_state_layers == (2, 3)

    def _build_meta_map(
        lm_obj: DeepseekV41ForCausalLM,
        *,
        decoder_replay_starts: tuple[int, ...] | None = None,
    ) -> dict[str, AttentionMetadata]:
        # Block 0 is null_block; blocks 1 and 2 hold positions 0..3 and 4..7;
        # block 3 is poisoned with NaN to prove unmapped pages are never read.
        meta_map: dict[str, AttentionMetadata] = {}
        for layer_idx, raw_layer in enumerate(lm_obj.model.layers):
            attn = cast(_StubAttention, cast(DeepseekV41DecoderLayer, raw_layer).attn)
            attn.swa_cache_layer.kv_cache.zero_()
            attn.swa_cache_layer.kv_cache[3].fill_(float("nan"))
            rs = decoder_replay_starts if layer_idx >= 2 else None
            meta_map[attn.swa_cache_layer.prefix] = _host_meta(
                input_positions=pos.clone(),
                block_tables=torch.tensor([[1, 2]], dtype=torch.int32),
                seq_lens=torch.tensor([8], dtype=torch.int32),
                query_start_loc=torch.tensor([0, 8], dtype=torch.int32),
                request_distribution=torch.tensor([0, 0, 1], dtype=torch.int32),
                host_query_start_loc=(0, 8),
                host_seq_lens=(8,),
                host_prompt_lens=(8,),
                host_replay_starts=rs,
            )
        return meta_map

    token_padding.set_padding_state(
        token_padding.TokenPaddingState.create(8, torch.device("cpu"))
    )
    try:
        assert lm_ced.model.candidate_block_buffer is not None
        lm_ced.model.candidate_block_buffer[:8] = torch.arange(
            16, dtype=torch.int32
        ).view(8, 2)
        dp_meta = DPMetadata(torch.tensor([8], dtype=torch.int32))
        batch_desc = BatchDescriptor(num_tokens=8)

        with _forward_ctx(monkeypatch, _build_meta_map(lm_full)):
            _, aux_unmasked = cast(
                tuple[torch.Tensor, list[torch.Tensor]], lm_full(ids, pos)
            )

        # Evaluate full-stage reference with the same replay_start=4 SWA lower
        # bound on decoder layers L2..L3 to verify bit-exact narrowed parity.
        meta_bounded = _build_meta_map(lm_full, decoder_replay_starts=(4,))
        first_key = next(iter(meta_bounded))
        first_meta = meta_bounded[first_key]
        assert first_meta.host_schedule is not None
        first_meta.host_schedule = dataclasses.replace(
            first_meta.host_schedule, replay_starts=(0,)
        )
        orig_ctx_helper = model_mod._ctx_with_replay
        monkeypatch.setattr(
            model_mod,
            "_ctx_with_replay",
            lambda ctx, ws, _rs, n, dev: orig_ctx_helper(ctx, ws, (4,), n, dev),
        )
        for raw_layer in lm_full.model.layers[2:]:
            cast(DeepseekV41DecoderLayer, raw_layer).attn.ced_decoder = True
        with _forward_ctx(monkeypatch, meta_bounded):
            out_full, aux_full = cast(
                tuple[torch.Tensor, list[torch.Tensor]], lm_full(ids, pos)
            )
        monkeypatch.setattr(model_mod, "_ctx_with_replay", orig_ctx_helper)

        with _forward_ctx(
            monkeypatch,
            _build_meta_map(lm_ced),
            dp_metadata=dp_meta,
            batch_descriptor=batch_desc,
        ):
            out_ced, aux_ced = cast(
                tuple[torch.Tensor, list[torch.Tensor]], lm_ced(ids, pos)
            )

        # Outer padding state is restored after narrowed 6-token decoder replay.
        assert token_padding._padding_state is not None
        assert not bool(token_padding._padding_state.local_padding_mask.any())
    finally:
        token_padding._padding_state = None

    dec_moe = cast(_StubMoE, cast(DeepseekV41DecoderLayer, lm_ced.model.layers[2]).ffn)
    assert len(dec_moe.observed_padding_masks) == 1
    observed_mask = dec_moe.observed_padding_masks[0]
    assert observed_mask[:4].tolist() == [False, False, False, False]
    assert observed_mask[4:6].tolist() == [True, True]

    # Encoder boundary layer L2 wrote global KV across all 8 tokens, while
    # decoder replay narrowed trailing 4 tokens (indices 4..7) into bucket 6.
    boundary_attn = cast(
        _StubAttention, cast(DeepseekV41DecoderLayer, lm_ced.model.layers[2]).attn
    )
    assert len(boundary_attn.encoder_kv_calls) == 1
    assert boundary_attn.encoder_kv_calls[0].tolist() == list(range(8))
    assert lm_ced.model.candidate_block_buffer[:4, 0].tolist() == [8, 10, 12, 14]

    # Against unmasked full-stage: L2 entry stream mean matches on all 4 rows
    # and L3 entry stream mean matches bit-for-bit on final prompt token 7.
    assert torch.equal(aux_ced[0][4:], aux_unmasked[0][4:])
    assert torch.equal(aux_ced[1][7], aux_unmasked[1][7])

    # Against replay-bounded full-stage: all 4 trailing rows match exactly.
    assert torch.all(out_ced[:4] == 0)
    assert torch.isfinite(out_ced).all()
    torch.testing.assert_close(out_ced[4:], out_full[4:], rtol=1e-5, atol=1e-5)
    for got_aux, ref_aux in zip(aux_ced, aux_full):
        assert torch.all(got_aux[:4] == 0)
        torch.testing.assert_close(got_aux[4:], ref_aux[4:], rtol=1e-5, atol=1e-5)


def test_ced_zero_token_fast_exit_dp_sync_and_engram_staging(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_stub_submodules(monkeypatch)
    cfg = _make_stub_config(
        kv_source_layer_ids=(2,),
        engram_layer_ids=(1,),
        sliding_window=4,
        dp_size=2,
        enable_ep=True,
    )
    lm = DeepseekV41ForCausalLM(vllm_config=cfg, prefix="model")
    lm.process_weights_after_loading()
    lm.set_aux_hidden_state_layers((2, 4))

    eng1 = cast(_StubEngram, cast(DeepseekV41DecoderLayer, lm.model.layers[1]).engram)
    assert eng1 is not None
    eng1.staged = True

    sync_calls: list[int] = []
    orig_sync = model_mod.ced_mod.sync_decoder_replay_plan

    def _spy_sync(plan: Any, *args: Any, **kwargs: Any) -> Any:
        sync_calls.append(0 if plan is None else plan.padded_num_tokens)
        return orig_sync(plan, *args, **kwargs)

    monkeypatch.setattr(model_mod.ced_mod, "sync_decoder_replay_plan", _spy_sync)

    # First 4-token chunk of a 12-token prompt precedes prompt_len - window (8),
    # yielding padded_num_tokens == 0 and skipping decoder_stage completely.
    ids = torch.tensor([1, 31, 3, 4], dtype=torch.int32)
    pos = torch.arange(4, dtype=torch.int32)
    meta = _host_meta(
        input_positions=pos,
        block_tables=torch.tensor([[1, 2, 3]], dtype=torch.int32),
        seq_lens=torch.tensor([4], dtype=torch.int32),
        query_start_loc=torch.tensor([0, 4], dtype=torch.int32),
        request_distribution=torch.tensor([0, 0, 1], dtype=torch.int32),
        host_query_start_loc=(0, 4),
        host_seq_lens=(4,),
        host_prompt_lens=(12,),
        host_replay_starts=None,
    )
    meta_map = {
        cast(
            _StubAttention, cast(DeepseekV41DecoderLayer, lyr).attn
        ).swa_cache_layer.prefix: meta
        for lyr in lm.model.layers
    }
    with _forward_ctx(monkeypatch, meta_map):
        zero_out, zero_aux = cast(tuple[torch.Tensor, list[torch.Tensor]], lm(ids, pos))
    assert sync_calls == [0]
    assert len(eng1.prepared_hashes) == 1
    assert lm.token_lookback_depth == 3
    hash_state = cast(_StubHashState, lm.model.engram_hash)
    assert hash_state.last_lookback is not None
    assert (hash_state.last_lookback == -1).all()
    assert zero_out.shape == (4, 16) and torch.all(zero_out == 0)
    assert len(zero_aux) == 2 and all(torch.all(t == 0) for t in zero_aux)

    # Asymmetric DP lockstep: when another DP rank forces target_tokens=6 while
    # this rank has kept_tokens=0, decoder_stage runs with all-True padding mask
    # and scatters back all-zero outputs.
    monkeypatch.setattr(
        model_mod.ced_mod,
        "sync_decoder_replay_plan",
        lambda plan, *_a, **_kw: model_mod.ced_mod.DecoderReplayPlan(
            indices=(),
            query_start_loc=(0, 0),
            ced_replay_starts=(8,),
            padded_num_tokens=6,
            is_identity=False,
        ),
    )
    token_padding.set_padding_state(
        token_padding.TokenPaddingState.create(6, torch.device("cpu"))
    )
    try:
        with _forward_ctx(monkeypatch, meta_map):
            lock_out, lock_aux = cast(
                tuple[torch.Tensor, list[torch.Tensor]], lm(ids, pos)
            )
        assert token_padding._padding_state is not None
        assert not bool(token_padding._padding_state.local_padding_mask.any())
    finally:
        token_padding._padding_state = None
    dec_moe = cast(_StubMoE, cast(DeepseekV41DecoderLayer, lm.model.layers[2]).ffn)
    assert dec_moe.observed_padding_masks[-1][:6].tolist() == [True] * 6
    assert torch.all(lock_out == 0)
    assert torch.all(lock_aux[1] == 0)


def test_target_weight_loading_and_vllm_033_mapper(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dummy_grp = SimpleNamespace(
        world_size=1,
        rank_in_group=0,
        is_first_rank=True,
        is_last_rank=True,
        cpu_group=None,
    )
    for group_attr in ("_TP", "_PP", "_DP", "_EP"):
        monkeypatch.setattr(ps_mod, group_attr, dummy_grp)
    monkeypatch.setattr(
        upstream_engram,
        "build_compressed_token_map",
        lambda _tok: (np.arange(64, dtype=np.int32) % 16, 16),
    )
    monkeypatch.setattr(
        AutoTokenizer,
        "from_pretrained",
        classmethod(lambda _cls, *_a, **_kw: object()),
    )
    monkeypatch.setattr(moe_mod, "GateLinear", _RealGateLinear)
    monkeypatch.setattr(moe_mod, "FusedMoEFactory", _RealSwiGLUExperts)
    monkeypatch.setattr(moe_mod, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(
        model_mod,
        "VocabParallelEmbedding",
        lambda n, d, **_kw: nn.Embedding(n, d, dtype=torch.bfloat16),
    )
    monkeypatch.setattr(
        model_mod.upstream,
        "ParallelLMHead",
        lambda n, d, **_kw: nn.Linear(d, n, bias=False, dtype=torch.bfloat16),
    )
    monkeypatch.setattr(
        model_mod.upstream,
        "LogitsProcessor",
        lambda _v, **_kw: lambda head, hidden, **_lkw: head(hidden),
    )
    for cls in (DeepseekCompressor, DeepseekV41Indexer, DeepseekV41Attention):
        monkeypatch.setattr(cls, "kv_rope_op", property(lambda _s: lambda x, *_a: x))
    monkeypatch.setattr(
        DeepseekV41Attention, "o_proj_op", property(lambda _s: lambda x, *_a: x)
    )

    hf_cfg = DeepseekV41Config(
        vocab_size=64,
        hidden_size=128,
        intermediate_size=128,
        moe_intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=16,
        num_key_value_heads=16,
        n_routed_experts=4,
        n_shared_experts=None,
        num_experts_per_tok=2,
        kv_lora_rank=448,
        q_lora_rank=32,
        o_lora_rank=128,
        o_groups=2,
        qk_nope_head_dim=64,
        qk_rope_head_dim=64,
        v_head_dim=64,
        head_dim=512,
        index_n_heads=8,
        index_head_dim=128,
        index_topk=16,
        sliding_window=32,
        max_position_embeddings=256,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        compress_rope_theta=10000.0,
        candidate_source_layer_id=1,
        candidate_block_size=4,
        candidate_topk_blocks=4,
        hc_mult=4,
        hc_eps=1e-4,
        hc_sinkhorn_iters=2,
        num_nextn_predict_layers=1,
        text_config={"rope_scaling": {"rope_type": "default"}},
    )
    hf_cfg.compress_ratios = [0, 2, 0]
    hf_cfg.kv_source_layer_ids = [1]
    hf_cfg.index_source_layer_ids = [1]
    hf_cfg.expert_dtype = "fp8"
    hf_cfg.swiglu_limit = None
    hf_cfg.norm_topk_prob = True

    cache_cfg = CacheConfig(block_size=16, cache_dtype="fp8")
    cache_cfg.kv_cache_layout = "BLHNC"
    vcfg = VllmConfig(
        cache_config=cache_cfg,
        parallel_config=ParallelConfig(tensor_parallel_size=1),
        device_config=DeviceConfig(device="cpu"),
        attention_config=AttentionConfig(sparse_mla_prefill_workspace_factor=5),
    )
    vcfg.model_config = cast(
        Any,
        SimpleNamespace(
            hf_config=hf_cfg,
            hf_text_config=hf_cfg,
            dtype=torch.bfloat16,
            max_model_len=64,
            is_deepseek_mla=True,
        ),
    )
    vcfg.scheduler_config = SchedulerConfig(
        max_num_seqs=4,
        max_num_batched_tokens=16,
        max_model_len=64,
        is_encoder_decoder=False,
    )
    vcfg.compilation_config.mode = CompilationMode.NONE

    with set_current_vllm_config(vcfg), set_default_torch_dtype(torch.bfloat16):
        lm = DeepseekV41ForCausalLM(vllm_config=vcfg, prefix="model")

    first_layer = cast(DeepseekV41DecoderLayer, lm.model.layers[0])
    assert first_layer.hc_attn_fn_broadcast is None
    assert len(lm.get_expert_mapping()) > 0

    embed_w = cast(torch.Tensor, lm.model.embed_tokens.weight)
    norm_w = cast(torch.Tensor, lm.model.norm.weight)
    loaded = lm.load_weights(
        [
            ("embed.weight", torch.zeros_like(embed_w)),
            ("norm.weight", torch.ones_like(norm_w)),
            ("head.weight", torch.zeros_like(cast(nn.Linear, lm.lm_head).weight)),
            ("layers.0.ffn.gate.bias_vl", torch.ones((4,))),
            ("layers.0.attn.wq_a.weight", torch.ones((32, 128), dtype=torch.bfloat16)),
            ("layers.0.attn.wkv.weight", torch.ones((512, 128), dtype=torch.bfloat16)),
            (
                "layers.1.attn.compressor.wkv.weight",
                torch.ones((512, 128), dtype=torch.bfloat16),
            ),
            (
                "layers.1.attn.compressor.wgate.weight",
                torch.ones((512, 128), dtype=torch.bfloat16),
            ),
            ("mtp.0.norm.weight", torch.ones((128,), dtype=torch.bfloat16)),
        ]
    )
    assert "model.embed_tokens.weight" in loaded
    assert "lm_head.weight" in loaded
    assert "model.layers.0.attn.fused_wqa_wkv.weight" in loaded
    assert "model.layers.1.attn.compressor.fused_wkv_wgate.weight" in loaded
    assert all("bias_vl" not in name and "mtp." not in name for name in loaded)
    # vLLM 0.34 finalizes mHC broadcast weights from the model loader's
    # process_weights_after_loading() call, not inside load_weights().
    assert first_layer.hc_attn_fn_broadcast is None
    lm.process_weights_after_loading()
    assert first_layer.hc_attn_fn_broadcast is not None

    # Verify TP=2 rank=1 slices layers.0.attn.attn_sink via load_attention_sink.
    tp2_rank1 = SimpleNamespace(
        world_size=2,
        rank_in_group=1,
        is_first_rank=False,
        is_last_rank=True,
        cpu_group=None,
    )
    monkeypatch.setattr(ps_mod, "_TP", tp2_rank1)
    monkeypatch.setattr(moe_mod, "get_tensor_model_parallel_world_size", lambda: 2)
    vcfg_tp2 = VllmConfig(
        cache_config=cache_cfg,
        parallel_config=ParallelConfig(tensor_parallel_size=2),
        device_config=DeviceConfig(device="cpu"),
        attention_config=AttentionConfig(sparse_mla_prefill_workspace_factor=5),
    )
    vcfg_tp2.model_config = vcfg.model_config
    vcfg_tp2.scheduler_config = vcfg.scheduler_config
    vcfg_tp2.compilation_config.mode = CompilationMode.NONE
    with set_current_vllm_config(vcfg_tp2), set_default_torch_dtype(torch.bfloat16):
        lm_tp2 = DeepseekV41ForCausalLM(vllm_config=vcfg_tp2, prefix="model")
    loaded_tp2 = lm_tp2.load_weights(
        [("layers.0.attn.attn_sink", torch.arange(16, dtype=torch.float32))]
    )
    assert "model.layers.0.attn.attn_sink" in loaded_tp2
    layer0_tp2 = cast(DeepseekV41DecoderLayer, lm_tp2.model.layers[0])
    torch.testing.assert_close(
        layer0_tp2.attn.attn_sink, torch.arange(8, 16, dtype=torch.float32)
    )


def test_unquantized_hf_config_omits_optional_fields_and_runs_ced_without_ctx(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_stub_submodules(monkeypatch)
    hf_cfg = DeepseekV41Config(
        text_config={
            "vocab_size": 32,
            "hidden_size": 16,
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "n_routed_experts": 8,
            "num_experts_per_tok": 2,
            "n_shared_experts": None,
            "hc_mult": 4,
            "hc_eps": 1e-4,
            "hc_sinkhorn_iters": 2,
            "rms_norm_eps": 1e-6,
            "sliding_window": 4,
            "index_topk": 4,
            "rope_scaling": {"rope_type": "default"},
        }
    )
    hf_cfg.engram_stub_layout = None
    assert not hasattr(hf_cfg, "expert_dtype")
    assert not hasattr(hf_cfg, "candidate_source_layer_id")
    assert not hasattr(hf_cfg, "candidate_topk_blocks")
    assert not hasattr(hf_cfg, "kv_source_layer_ids")

    cfg_full = _make_stub_config(engram_layer_ids=())
    cfg_full.model_config.hf_config = hf_cfg
    cfg_ced = _make_stub_config(engram_layer_ids=())
    hf_ced = DeepseekV41Config(text_config=hf_cfg.to_dict())
    hf_ced.engram_stub_layout = None
    hf_ced.kv_source_layer_ids = [2]
    cfg_ced.model_config.hf_config = hf_ced

    lm_full = DeepseekV41ForCausalLM(vllm_config=cfg_full, prefix="model")
    lm_ced = DeepseekV41ForCausalLM(vllm_config=cfg_ced, prefix="model")
    assert lm_full.model.candidate_block_buffer is None
    assert lm_full.model._ced_enabled is False
    assert lm_ced.model._ced_enabled is True
    assert lm_ced.model._ced_boundary == 2

    _seed_deterministic(lm_full, seed=3030)
    lm_ced.load_state_dict(lm_full.state_dict())
    ids = torch.tensor([1, 2, 3, 4], dtype=torch.int32)
    pos = torch.arange(4, dtype=torch.int32)
    # Forward before process_weights_after_loading() falls back cleanly from
    # hc_attn_fn_broadcast=None to full hc_attn_fn with matching numerics.
    out_pre_bcast = cast(torch.Tensor, lm_ced(ids, pos))
    lm_full.process_weights_after_loading()
    lm_ced.process_weights_after_loading()
    torch.testing.assert_close(
        cast(torch.Tensor, lm_ced(ids, pos)), out_pre_bcast, rtol=1e-5, atol=1e-5
    )
    lm_full.set_aux_hidden_state_layers((2, 4))
    lm_ced.set_aux_hidden_state_layers((2, 4))

    assert not fc_mod.is_forward_context_available()
    out_ced, aux_ced = cast(tuple[torch.Tensor, list[torch.Tensor]], lm_ced(ids, pos))
    out_full, aux_full = cast(
        tuple[torch.Tensor, list[torch.Tensor]], lm_full(ids, pos)
    )
    assert torch.isfinite(out_ced).all() and not torch.all(out_ced == 0)
    torch.testing.assert_close(out_ced, out_full, rtol=1e-5, atol=1e-5)
    for got_aux, ref_aux in zip(aux_ced, aux_full):
        torch.testing.assert_close(got_aux, ref_aux, rtol=1e-5, atol=1e-5)

    cfg_dp = _make_stub_config(dp_size=2, enable_ep=True, engram_layer_ids=(1,))
    lm_dp = DeepseekV41ForCausalLM(vllm_config=cfg_dp, prefix="model")
    lm_dp.process_weights_after_loading()
    embed_spy = MagicMock(wraps=lm_dp.model.embed_input_ids)
    engram_spy = MagicMock(wraps=lm_dp.model._prepare_engram)
    monkeypatch.setattr(lm_dp.model, "embed_input_ids", embed_spy)
    monkeypatch.setattr(lm_dp.model, "_prepare_engram", engram_spy)
    with pytest.raises(RuntimeError, match="requires an active ForwardContext"):
        lm_dp(_as_fake_tpu(ids), _as_fake_tpu(pos))
    assert embed_spy.call_count == 0
    assert engram_spy.call_count == 0


@pytest.mark.parametrize(
    ("draft_fields", "expected_aux_layers"),
    [
        ({"dspark_target_layer_ids": [2, 3]}, (2, 3)),
        ({"target_layer_ids": [2, 3]}, (2, 3)),
        ({"dflash_config": {"mask_token_id": 0, "target_layer_ids": [2, 3]}}, (2, 3)),
        ({"eagle_aux_hidden_state_layer_ids": [3, 4]}, (3, 4)),
        ({"dspark_target_layer_ids": [3]}, (3,)),
        ({"target_layer_ids": [3]}, (3,)),
        ({"dflash_config": {"mask_token_id": 0, "target_layer_ids": [3]}}, (3,)),
        ({"eagle_aux_hidden_state_layer_ids": [4]}, (4,)),
    ],
)
def test_target_aux_layer_resolution_and_no_eagle_double_shift(
    monkeypatch: pytest.MonkeyPatch,
    draft_fields: dict[str, Any],
    expected_aux_layers: tuple[int, ...],
) -> None:
    _install_stub_submodules(monkeypatch)
    draft_hf = DeepseekV41Config(
        text_config={
            "sliding_window": 4,
            "mask_token_id": 0,
            **draft_fields,
        }
    )
    normalized = normalize_draft_config(draft_hf)
    resolved_ids, _ = model_mod.resolve_draft_target_layers(draft_hf)
    assert resolved_ids == tuple(normalized["target_layer_ids"])
    cfg = _make_stub_config(spec_method="dspark")
    cfg.speculative_config.draft_model_config.hf_config = draft_hf

    lm = DeepseekV41ForCausalLM(vllm_config=cfg, prefix="model")
    proposer_layers = tuple(idx + 1 for idx in normalized["target_layer_ids"])
    lm.set_aux_hidden_state_layers(proposer_layers)
    assert lm.model.aux_hidden_state_layers == expected_aux_layers


def test_resolve_draft_target_layers_validation_and_object_dflash_config() -> None:
    with pytest.raises(ValueError, match="1-based layer indices"):
        model_mod.resolve_draft_target_layers(
            SimpleNamespace(eagle_aux_hidden_state_layer_ids=[0, 1])
        )
    assert model_mod.resolve_draft_target_layers(
        SimpleNamespace(dflash_config=SimpleNamespace(target_layer_ids=[37, 38, 39]))
    ) == ((37, 38, 39), False)
    assert model_mod.resolve_draft_target_layers(
        SimpleNamespace(
            dflash_config=SimpleNamespace(),
            dspark_target_layer_ids=[2, 3],
        )
    ) == ((2, 3), False)


class _FakeTpuDevice(str):
    type = "tpu"


class _FakeTpuTensor(torch.Tensor):
    @property
    # pyrefly: ignore[bad-override]
    def device(self) -> Any:
        return _FakeTpuDevice("cpu")

    def cpu(self, *args: Any, **kwargs: Any) -> torch.Tensor:
        return self.as_subclass(torch.Tensor).cpu(*args, **kwargs)


def _as_fake_tpu(tensor: torch.Tensor) -> _FakeTpuTensor:
    return tensor.as_subclass(_FakeTpuTensor)


def test_inputs_embeds_and_tpu_dp_eager_embedding_materialization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_stub_submodules(monkeypatch)
    ids = torch.tensor([2, 4, 6, 8, 10, 12, 14, 16], dtype=torch.int32)
    pos = torch.arange(8, dtype=torch.int32)

    # 1. Pre-computed inputs_embeds parity in two-stage CED (with Engram) and
    #    single-stage full_stage (input_ids=None, without Engram).
    cfg_ced = _make_stub_config(
        kv_source_layer_ids=(2,), engram_layer_ids=(1,), sliding_window=4
    )
    lm_ced = DeepseekV41ForCausalLM(vllm_config=cfg_ced, prefix="model")
    _seed_deterministic(lm_ced, seed=8181)
    lm_ced.process_weights_after_loading()
    lm_ced.set_aux_hidden_state_layers((0, 2))

    meta_map = {
        cast(
            _StubAttention, cast(DeepseekV41DecoderLayer, lyr).attn
        ).swa_cache_layer.prefix: _host_meta(
            input_positions=pos.clone(),
            block_tables=torch.tensor([[1, 2]], dtype=torch.int32),
            seq_lens=torch.tensor([8], dtype=torch.int32),
            query_start_loc=torch.tensor([0, 8], dtype=torch.int32),
            request_distribution=torch.tensor([0, 0, 1], dtype=torch.int32),
            host_query_start_loc=(0, 8),
            host_seq_lens=(8,),
            host_prompt_lens=(8,),
            host_replay_starts=None,
        )
        for lyr in lm_ced.model.layers
    }
    with _forward_ctx(monkeypatch, meta_map):
        ref_out, ref_aux = cast(
            tuple[torch.Tensor, list[torch.Tensor]], lm_ced(ids, pos)
        )

    for lyr in lm_ced.model.layers:
        attn = cast(_StubAttention, cast(DeepseekV41DecoderLayer, lyr).attn)
        attn.swa_cache_layer.kv_cache.zero_()
        attn.global_kv_cache.zero_()

    embeds_ced = lm_ced.embed_input_ids(ids).detach().clone()
    ced_embed_calls = 0
    orig_ced_embed = lm_ced.model.embed_input_ids

    def _forbid_ced_embed(tok_ids: torch.Tensor) -> torch.Tensor:
        nonlocal ced_embed_calls
        ced_embed_calls += 1
        return orig_ced_embed(tok_ids)

    monkeypatch.setattr(lm_ced.model, "embed_input_ids", _forbid_ced_embed)
    with _forward_ctx(monkeypatch, meta_map):
        got_out, got_aux = cast(
            tuple[torch.Tensor, list[torch.Tensor]],
            lm_ced(ids, pos, inputs_embeds=embeds_ced),
        )
    assert ced_embed_calls == 0
    assert torch.equal(got_out, ref_out)
    assert [torch.equal(g, r) for g, r in zip(got_aux, ref_aux)] == [True, True]

    cfg_no_eng = _make_stub_config(kv_source_layer_ids=(), engram_layer_ids=())
    lm_no_eng = DeepseekV41ForCausalLM(vllm_config=cfg_no_eng, prefix="model")
    _seed_deterministic(lm_no_eng, seed=9191)
    lm_no_eng.process_weights_after_loading()
    ref_single = cast(torch.Tensor, lm_no_eng.model(ids[:4], pos[:4]))
    embeds_single = lm_no_eng.embed_input_ids(ids[:4]).detach().clone()
    monkeypatch.setattr(
        lm_no_eng.model,
        "embed_input_ids",
        lambda _ids: (_ for _ in ()).throw(AssertionError("unexpected embed lookup")),
    )
    got_single = cast(
        torch.Tensor, lm_no_eng.model(None, pos[:4], inputs_embeds=embeds_single)
    )
    assert torch.equal(got_single, ref_single)

    # 2. Simulated TPU DP > 1 eager embedding materialization outside full_stage.
    cfg_dp = _make_stub_config(
        kv_source_layer_ids=(),
        engram_layer_ids=(),
        dp_size=2,
        enable_ep=True,
    )
    lm_dp = DeepseekV41ForCausalLM(vllm_config=cfg_dp, prefix="model")
    _seed_deterministic(lm_dp, seed=9292)
    lm_dp.process_weights_after_loading()

    sync_calls: list[tuple[tuple[torch.Tensor, ...], bool]] = []
    monkeypatch.setattr(
        model_mod,
        "synchronize_tensors",
        lambda tensors, wait=True: sync_calls.append((tuple(tensors), wait)),
    )
    embed_events: list[tuple[bool, torch.Tensor]] = []
    in_full_stage = False
    model_dp = cast(DeepseekV41Model, lm_dp.model)
    orig_dp_embed = model_dp.embed_input_ids
    orig_full_stage_fwd = model_dp.full_stage.forward

    def _spy_dp_embed(tok_ids: torch.Tensor) -> torch.Tensor:
        out = orig_dp_embed(tok_ids.as_subclass(torch.Tensor))
        embed_events.append((in_full_stage, out))
        return out

    def _spy_full_stage(*args: Any, **kwargs: Any) -> Any:
        nonlocal in_full_stage
        in_full_stage = True
        try:
            return orig_full_stage_fwd(*args, **kwargs)
        finally:
            in_full_stage = False

    monkeypatch.setattr(model_dp, "embed_input_ids", _spy_dp_embed)
    monkeypatch.setattr(model_dp.full_stage, "forward", _spy_full_stage)

    fake_ids = _as_fake_tpu(ids[:4])
    fake_pos = _as_fake_tpu(pos[:4])
    out_tpu_dp = cast(torch.Tensor, lm_dp(fake_ids, fake_pos))
    assert len(embed_events) == 1
    assert embed_events[0][0] is False
    assert len(sync_calls) == 1
    assert sync_calls[0][1] is False
    assert sync_calls[0][0][0] is embed_events[0][1]

    # Passing pre-computed inputs_embeds on TPU DP > 1 skips eager lookup/sync.
    pre_embeds = orig_dp_embed(ids[:4])
    embed_events.clear()
    sync_calls.clear()
    out_tpu_pre = cast(
        torch.Tensor,
        lm_dp(fake_ids, fake_pos, inputs_embeds=pre_embeds),
    )
    assert embed_events == []
    assert sync_calls == []
    assert torch.equal(
        out_tpu_dp.as_subclass(torch.Tensor),
        out_tpu_pre.as_subclass(torch.Tensor),
    )

    # Negative controls: CPU positions on DP=2, and TPU positions on DP=1.
    out_cpu_dp = cast(torch.Tensor, lm_dp(ids[:4], pos[:4]))
    assert len(embed_events) == 1 and embed_events[0][0] is True
    assert sync_calls == []
    assert torch.equal(out_cpu_dp, out_tpu_dp.as_subclass(torch.Tensor))

    embed_events.clear()
    lm_dp.model.parallel_config.data_parallel_size = 1
    _ = lm_dp(fake_ids, fake_pos)
    assert len(embed_events) == 1 and embed_events[0][0] is True
    assert sync_calls == []


@pytest.fixture
def cpu_dist_ctx(
    monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    monkeypatch.setattr(current_platform, "device_name", "cpu")
    monkeypatch.setattr(current_platform, "device_type", "cpu")
    request.getfixturevalue("dist_ctx")


def test_prepare_engram_explicit_lookback_dp_gather_and_tpu_staging(
    cpu_dist_ctx: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    del cpu_dist_ctx
    monkeypatch.setattr(
        upstream_engram,
        "build_compressed_token_map",
        lambda _tok: (np.arange(32, dtype=np.int32) % 16, 16),
    )
    monkeypatch.setattr(
        AutoTokenizer,
        "from_pretrained",
        classmethod(lambda _cls, *_a, **_kw: object()),
    )
    monkeypatch.setattr(upstream_engram, "SHM_PATH", str(tmp_path))
    monkeypatch.setattr(upstream_engram, "check_shm_free_space", lambda _n, **_kw: None)
    monkeypatch.setattr(model_mod, "get_mhc_post_op", lambda: mhc_post_torch)
    monkeypatch.setattr(model_mod, "DeepseekV41Attention", _StubAttention)
    monkeypatch.setattr(model_mod, "DeepseekV41MoE", _StubMoE)
    monkeypatch.setattr(
        model_mod.upstream, "image_sentinel_mask", lambda ids: ids == 31
    )
    monkeypatch.setattr(
        model_mod,
        "VocabParallelEmbedding",
        lambda n, d, **_kw: nn.Embedding(n, d, dtype=torch.bfloat16),
    )
    monkeypatch.setattr(
        model_mod.upstream,
        "ParallelLMHead",
        lambda n, d, **_kw: nn.Linear(d, n, bias=False, dtype=torch.bfloat16),
    )
    monkeypatch.setattr(
        model_mod.upstream,
        "LogitsProcessor",
        lambda _v, **_kw: lambda head, hidden, **_lkw: head(hidden),
    )
    monkeypatch.setattr(
        engram_mod.upstream,
        "ColumnParallelLinear",
        lambda in_sz, out_sz, **_kw: nn.Linear(
            in_sz, out_sz, bias=False, dtype=torch.bfloat16
        ),
    )

    def _make_real_engram_vcfg(
        *, dp_size: int = 1, dp_shared_memory: bool = False
    ) -> VllmConfig:
        hf_cfg = DeepseekV41Config(
            vocab_size=32,
            hidden_size=32,
            intermediate_size=64,
            moe_intermediate_size=32,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=4,
            n_routed_experts=4,
            n_shared_experts=None,
            num_experts_per_tok=2,
            hc_mult=4,
            hc_eps=1e-4,
            hc_sinkhorn_iters=2,
            rms_norm_eps=1e-6,
            sliding_window=4,
            index_topk=4,
            engram_layer_ids=[1],
            engram_num_embeddings=[512],
            engram_head_dim=32,
            engram_compressed_vocab_size=16,
            engram_pad_token_id=0,
            engram_vocab_size=32,
            engram_max_ngram_size=3,
            engram_n_heads=2,
            engram_kernel_size=2,
            text_config={"rope_scaling": {"rope_type": "default"}},
        )
        hf_cfg.kv_source_layer_ids = [2]
        hf_cfg.expert_dtype = "fp8"
        vcfg = VllmConfig(
            cache_config=CacheConfig(block_size=4, cache_dtype="auto"),
            parallel_config=ParallelConfig(
                tensor_parallel_size=1,
                data_parallel_size=dp_size,
                # All DP ranks on this host: the default local size of 1 means
                # multi-host DP, whose host rendezvous blocks on a TPU host.
                data_parallel_size_local=dp_size,
                enable_expert_parallel=(dp_size > 1),
            ),
            device_config=DeviceConfig(device="cpu"),
            attention_config=AttentionConfig(),
        )
        vcfg.model_config = cast(
            Any,
            SimpleNamespace(
                hf_config=hf_cfg,
                hf_text_config=hf_cfg,
                dtype=torch.bfloat16,
                max_model_len=32,
                is_deepseek_mla=True,
                tokenizer="stub",
                trust_remote_code=False,
                revision=None,
                head_dtype=None,
            ),
        )
        vcfg.engram_config = EngramConfig(
            cpu_offload=True, dp_shared_memory=dp_shared_memory
        )
        vcfg.scheduler_config = SchedulerConfig(
            max_num_seqs=4,
            max_num_batched_tokens=16,
            max_model_len=32,
            is_encoder_decoder=False,
        )
        vcfg.compilation_config.mode = CompilationMode.NONE
        vcfg.compilation_config.compile_sizes = [4, 8]
        return vcfg

    # 1. DP=1 downgrades dp_shared_memory=True via real can_share_engram_tables;
    #    explicit lookback_token_ids matches unchunked 8-token hashes and masks.
    vcfg_dp1 = _make_real_engram_vcfg(dp_size=1, dp_shared_memory=True)
    with set_current_vllm_config(vcfg_dp1), set_default_torch_dtype(torch.bfloat16):
        lm = DeepseekV41ForCausalLM(vllm_config=vcfg_dp1, prefix="model")
    model_dp1 = cast(DeepseekV41Model, lm.model)
    assert vcfg_dp1.engram_config is not None
    assert vcfg_dp1.engram_config.dp_shared_memory is False
    assert model_dp1.engram_dp_shared_memory is False
    assert lm.token_lookback_depth == 2

    eng_layer = cast(DeepseekV41DecoderLayer, model_dp1.layers[1]).engram
    assert eng_layer is not None and eng_layer.is_staged() is True
    gen = torch.Generator().manual_seed(606)
    with torch.no_grad():
        eng_layer.embed_tokens.weight.copy_(
            torch.randn(eng_layer.embed_tokens.weight.shape, generator=gen).to(
                torch.float8_e4m3fn
            )
        )
        eng_layer.embed_tokens.weight_scale_inv.fill_(127)
        wkv_w = cast(torch.Tensor, eng_layer.wkv.weight)
        wkv_w.copy_(torch.randn(wkv_w.shape, generator=gen, dtype=torch.bfloat16) * 0.1)
        eng_layer.q_weight.fill_(0.5)
        eng_layer.k_weight.fill_(0.5)

    def _meta_for(
        model_obj: DeepseekV41ForCausalLM, positions_t: torch.Tensor, seq_len: int
    ) -> dict[str, AttentionMetadata]:
        meta = _host_meta(
            input_positions=positions_t,
            block_tables=torch.tensor([[1, 2]], dtype=torch.int32),
            seq_lens=torch.tensor([seq_len], dtype=torch.int32),
            query_start_loc=torch.tensor([0, positions_t.numel()], dtype=torch.int32),
            request_distribution=torch.tensor([0, 0, 1], dtype=torch.int32),
            host_query_start_loc=(0, int(positions_t.numel())),
            host_seq_lens=(seq_len,),
            host_prompt_lens=(seq_len,),
        )
        return {
            cast(
                _StubAttention, cast(DeepseekV41DecoderLayer, lyr).attn
            ).swa_cache_layer.prefix: meta
            for lyr in model_obj.model.layers
        }

    assert model_dp1.engram_hash is not None
    model_dp1.engram_hash.ensure_cache()
    full_ids = torch.tensor([3, 5, 7, 9, 11, 13, 31, 15], dtype=torch.int32)
    full_pos = torch.arange(8, dtype=torch.int32)
    with _forward_ctx(monkeypatch, _meta_for(lm, full_pos, 8)):
        ref_hashes, ref_mask = model_dp1._prepare_engram(
            full_ids, full_pos, None, model_mod._EngramScope.ENCODER
        )
    assert ref_hashes is not None and ref_mask is not None
    assert ref_mask[4:].tolist() == [True, True, False, True]
    eng_layer.prepare_embeddings(ref_hashes[4:, 0])
    probe_streams = torch.ones((4, 4, 32), dtype=torch.bfloat16)
    ref_eng_out = eng_layer(probe_streams, ref_hashes[4:, 0], ref_mask[4:])

    # Reset slot cache to simulate evicted/remote-prefilled chunk 1, then run
    # chunk 2 (pos=4..7) without vs. with explicit lookback_token_ids=[[9, 7]].
    assert model_dp1.engram_hash._cache is not None
    model_dp1.engram_hash._cache.fill_(upstream_engram.DEAD_ID)
    chunk2_ids = full_ids[4:]
    chunk2_pos = full_pos[4:]
    with _forward_ctx(monkeypatch, _meta_for(lm, chunk2_pos, 8)):
        hashes_no_lb, _ = model_dp1._prepare_engram(
            chunk2_ids, chunk2_pos, None, model_mod._EngramScope.ENCODER
        )
    assert hashes_no_lb is not None
    assert not torch.equal(hashes_no_lb[:2], ref_hashes[4:6])

    model_dp1.engram_hash._cache.fill_(upstream_engram.DEAD_ID)
    explicit_lb = torch.tensor([[9, 7]], dtype=torch.int32)
    with _forward_ctx(monkeypatch, _meta_for(lm, chunk2_pos, 8)):
        hashes_lb, mask_lb = model_dp1._prepare_engram(
            chunk2_ids, chunk2_pos, explicit_lb, model_mod._EngramScope.ENCODER
        )
    assert hashes_lb is not None and mask_lb is not None
    assert torch.equal(hashes_lb, ref_hashes[4:])
    assert torch.equal(mask_lb, ref_mask[4:])
    got_eng_out = eng_layer(probe_streams, hashes_lb[:, 0], mask_lb)
    assert torch.equal(got_eng_out, ref_eng_out)

    # Sentinel token 31 inside lookback_token_ids masks rolling 2-gram/3-gram orders.
    sentinel_full = torch.tensor([3, 5, 7, 31, 11, 13, 14, 15], dtype=torch.int32)
    model_dp1.engram_hash._cache.fill_(upstream_engram.DEAD_ID)
    with _forward_ctx(monkeypatch, _meta_for(lm, full_pos, 8)):
        ref_sent_hashes, _ = model_dp1._prepare_engram(
            sentinel_full, full_pos, None, model_mod._EngramScope.ENCODER
        )
    model_dp1.engram_hash._cache.fill_(upstream_engram.DEAD_ID)
    with _forward_ctx(monkeypatch, _meta_for(lm, chunk2_pos, 8)):
        got_sent_hashes, _ = model_dp1._prepare_engram(
            sentinel_full[4:],
            chunk2_pos,
            torch.tensor([[31, 7]], dtype=torch.int32),
            model_mod._EngramScope.ENCODER,
        )
    assert ref_sent_hashes is not None and got_sent_hashes is not None
    assert torch.equal(got_sent_hashes, ref_sent_hashes[4:])

    # 2. Simulated TPU host-offload staging: gathered_hashes.cpu() and
    #    synchronize_tensors(staged_tensors, wait=True).
    sync_calls: list[tuple[tuple[torch.Tensor, ...], bool]] = []
    monkeypatch.setattr(
        model_mod,
        "synchronize_tensors",
        lambda tensors, wait=True: sync_calls.append((tuple(tensors), wait)),
    )
    seen_prepare_types: list[type[torch.Tensor]] = []
    orig_prepare = eng_layer.prepare_embeddings

    def _spy_prepare(h_ids: torch.Tensor) -> None:
        seen_prepare_types.append(type(h_ids))
        orig_prepare(h_ids)

    monkeypatch.setattr(eng_layer, "prepare_embeddings", _spy_prepare)
    fake_tpu_chunk = _as_fake_tpu(chunk2_ids)
    with _forward_ctx(monkeypatch, _meta_for(lm, chunk2_pos, 8)):
        tpu_hashes, _ = model_dp1._prepare_engram(
            fake_tpu_chunk, chunk2_pos, explicit_lb, model_mod._EngramScope.ENCODER
        )
    assert isinstance(tpu_hashes, _FakeTpuTensor)
    assert seen_prepare_types == [torch.Tensor]
    assert len(sync_calls) == 1
    assert sync_calls[0][1] is True
    assert len(sync_calls[0][0]) == 2

    # 3. DP=2 real gather_engram_hashes (pads 4 -> slot=6, all-gathers to 12) and
    #    DP=2 /dev/shm TpuDPSharedEngramStorage via real can_share_engram_tables.
    dp2_grp = SimpleNamespace(
        world_size=2,
        rank_in_group=0,
        is_first_rank=True,
        is_last_rank=False,
        cpu_group=None,
        broadcast_object=lambda obj: obj,
        all_gather=lambda x, dim=0: torch.cat((x, x), dim=dim),
    )
    monkeypatch.setattr(ps_mod, "_DP", dp2_grp)
    monkeypatch.setattr(ps_mod, "_ENGRAM_DP", dp2_grp)
    monkeypatch.setattr(
        engram_mod.dist,
        "all_gather_object",
        lambda out, val, group=None: out.__setitem__(0, val) or out.__setitem__(1, val),
    )

    vcfg_dp2_gather = _make_real_engram_vcfg(dp_size=2, dp_shared_memory=False)
    with (
        set_current_vllm_config(vcfg_dp2_gather),
        set_default_torch_dtype(torch.bfloat16),
    ):
        lm_dp2 = DeepseekV41ForCausalLM(vllm_config=vcfg_dp2_gather, prefix="model_dp2")
    model_dp2 = cast(DeepseekV41Model, lm_dp2.model)
    assert model_dp2.engram_hash is not None
    model_dp2.engram_hash.ensure_cache()
    eng_dp2 = cast(DeepseekV41DecoderLayer, model_dp2.layers[1]).engram
    assert eng_dp2 is not None
    with torch.no_grad():
        eng_dp2.embed_tokens.weight.fill_(1.0)
        eng_dp2.embed_tokens.weight_scale_inv.fill_(127)
    gathered_seen: list[torch.Tensor] = []
    orig_dp2_prep = eng_dp2.prepare_embeddings
    monkeypatch.setattr(
        eng_dp2,
        "prepare_embeddings",
        lambda h_ids: gathered_seen.append(h_ids.clone()) or orig_dp2_prep(h_ids),
    )
    dp_meta = DPMetadata(torch.tensor([4, 6], dtype=torch.int32))
    with _forward_ctx(
        monkeypatch, _meta_for(lm_dp2, chunk2_pos, 8), dp_metadata=dp_meta
    ):
        model_dp2._prepare_engram(
            chunk2_ids, chunk2_pos, explicit_lb, model_mod._EngramScope.ENCODER
        )
    assert len(gathered_seen) == 1
    assert gathered_seen[0].shape[0] == 12
    assert torch.all(gathered_seen[0][4:6] == upstream_engram.DEAD_ID)
    assert 12 in eng_dp2._staged_by_tokens

    # DP-sharded Engram without dp_metadata or without ForwardContext must fail
    # fast before prepare_embeddings instead of silently skipping the DP gather.
    gathered_seen.clear()
    with (
        _forward_ctx(monkeypatch, _meta_for(lm_dp2, chunk2_pos, 8), dp_metadata=None),
        pytest.raises(RuntimeError, match="dp_metadata"),
    ):
        model_dp2._prepare_engram(
            chunk2_ids, chunk2_pos, explicit_lb, model_mod._EngramScope.ENCODER
        )
    assert gathered_seen == []

    assert not fc_mod.is_forward_context_available()
    with pytest.raises(RuntimeError, match="dp_metadata"):
        model_dp2._prepare_engram(
            chunk2_ids, chunk2_pos, explicit_lb, model_mod._EngramScope.ENCODER
        )
    assert gathered_seen == []

    vcfg_dp2_shm = _make_real_engram_vcfg(dp_size=2, dp_shared_memory=True)
    with set_current_vllm_config(vcfg_dp2_shm), set_default_torch_dtype(torch.bfloat16):
        lm_shm = DeepseekV41ForCausalLM(vllm_config=vcfg_dp2_shm, prefix="model_shm")
    assert lm_shm.model.engram_dp_shared_memory is True
    eng_shm = cast(DeepseekV41DecoderLayer, lm_shm.model.layers[1]).engram
    assert eng_shm is not None
    assert isinstance(eng_shm.embed_tokens._shared_memory, TpuDPSharedEngramStorage)


def _cpu_rope_real(
    inputs: torch.Tensor, positions: torch.Tensor, cos_sin_cache: torch.Tensor
) -> torch.Tensor:
    rot_dim = cos_sin_cache.shape[-1]
    cs = cos_sin_cache[positions.clamp(0, cos_sin_cache.shape[0] - 1).long()].float()
    if inputs.ndim == 3:
        cs = cs.unsqueeze(1)
    cos, sin = cs.chunk(2, dim=-1)
    cos = cos.repeat_interleave(2, dim=-1)
    sin = sin.repeat_interleave(2, dim=-1)
    tail = inputs[..., -rot_dim:].float()
    rotated = torch.stack((-tail[..., 1::2], tail[..., 0::2]), dim=-1).flatten(-2)
    out_tail = (tail * cos + rotated * sin).to(inputs.dtype)
    return torch.cat((inputs[..., :-rot_dim], out_tail), dim=-1)


def _cpu_inverse_rope_wo_a_real(
    attn_out: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    wo_a: torch.Tensor,
    wo_a_scale: torch.Tensor,
) -> torch.Tensor:
    rot_dim = cos_sin_cache.shape[-1]
    cs = cos_sin_cache[positions.clamp(0, cos_sin_cache.shape[0] - 1).long()].float()
    cos, sin = cs.unsqueeze(1).chunk(2, dim=-1)
    cos = cos.repeat_interleave(2, dim=-1)
    sin = sin.repeat_interleave(2, dim=-1)
    tail = attn_out[..., -rot_dim:].float()
    rot_inv = torch.stack((tail[..., 1::2], -tail[..., 0::2]), dim=-1).flatten(-2)
    unrotated = torch.cat(
        (attn_out[..., :-rot_dim].float(), tail * cos + rot_inv * sin), dim=-1
    )
    num_tokens, num_heads, head_dim = unrotated.shape
    num_groups = num_heads // 8
    reduction = 8 * head_dim
    lora_rank = wo_a.shape[1] // num_groups
    x_group = unrotated.reshape(num_tokens, num_groups, reduction)
    w_group = wo_a.float().reshape(reduction, num_groups, lora_rank)
    s_group = wo_a_scale.float().reshape(1, num_groups, lora_rank)
    out = torch.einsum("tgd,dgr->tgr", x_group, w_group) * s_group
    return out.reshape(num_tokens, num_groups * lora_rank).to(attn_out.dtype)


class _StandaloneRunnerHarness(TPUModelRunner):
    def __init__(self, vllm_config: VllmConfig, device: torch.device) -> None:
        self.vllm_config = vllm_config
        self.cache_config = vllm_config.cache_config
        self.model_config = vllm_config.model_config
        self.parallel_config = vllm_config.parallel_config
        self.scheduler_config = vllm_config.scheduler_config
        self.speculative_config = vllm_config.speculative_config
        self.device = device
        self.kv_cache_dtype = torch.bfloat16
        self._unified_kv_layout = False
        self._mamba_num_blocks = None
        self._uniform_mamba_layout = False
        self.use_spmd = False
        self.enforce_eager = True
        self.max_num_reqs = 4
        self.max_num_local_reqs = 4
        self.max_model_len = 64
        self.most_model_len = 64
        self._pp_is_last = True
        self.drafter = None
        self.kv_cache_config = None
        self.kv_caches = []
        self.kv_cache_raw_tensors = []
        self.shared_kv_cache_layers = {}
        self.runner_only_attn_layers = set()
        self.block_table_cpu = torch.zeros((4, 8), dtype=torch.int32)
        self.attn_groups = []
        self.ds_v41_zero_owner = None
        self._pool_block_split = 1
        self._mamba_copy_plan = []
        self.bm_pool_layout = None
        self._registered_h2d_sources = set()
        self._free_h2d_sources = {}
        self._unfenced_h2d_sources = []
        self.position_ids = torch.zeros(32, dtype=torch.int32, device=device)
        self.input_batch = cast(Any, SimpleNamespace(block_table=[]))
        self._precompile_dense_kv_cache_block_copies = MagicMock()
        self._initialize_attention_kernels = MagicMock()
        self._precompile_substitute_placeholder_token = MagicMock()
        self._precompile_mamba_state_seed_copies = MagicMock()

    def may_reinitialize_input_batch(
        self,
        kv_cache_config: KVCacheConfig,
        kernel_block_sizes: list[int] | None = None,
    ) -> None:
        del kernel_block_sizes
        tables = []
        for _ in kv_cache_config.kv_cache_groups:
            cpu_buf = torch.zeros((4, 4), dtype=torch.int32)
            tables.append(
                SimpleNamespace(
                    max_num_blocks_per_req=4,
                    cpu_buf=cpu_buf,
                    get_cpu_tensor=lambda buf=cpu_buf: buf,
                )
            )
        self.input_batch = cast(Any, SimpleNamespace(block_table=tables))


def test_composed_real_sublayers_4l_ced_forward_with_engram(
    cpu_dist_ctx: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    del cpu_dist_ctx
    fp8_max = float(torch.finfo(torch.float8_e4m3fn).max)

    def _pack_fp8_rows(latents: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        lat_f32 = latents.float()
        mask3 = torch.arange(ROW_WORDS, device=latents.device) < 64
        s0 = lat_f32[:, :ROW_WORDS]
        s1 = lat_f32[:, ROW_WORDS : 2 * ROW_WORDS]
        s2 = lat_f32[:, 2 * ROW_WORDS : 3 * ROW_WORDS]
        s3 = lat_f32[:, 3 * ROW_WORDS : 512]
        amax = torch.maximum(
            torch.maximum(s0.abs(), s1.abs()),
            torch.maximum(s2.abs(), torch.where(mask3[None, :], s3.abs(), 0.0)),
        )
        amax = torch.maximum(amax, torch.roll(amax, shifts=64, dims=1)).clamp_min(1e-12)
        exp_i32 = torch.ceil(torch.log2(amax / fp8_max)).to(torch.int32)
        inv_scale = ((127 - exp_i32) << 23).view(torch.float32)

        def _qb(sub: torch.Tensor) -> torch.Tensor:
            return (
                (sub * inv_scale)
                .to(torch.float8_e4m3fn)
                .view(torch.uint8)
                .to(torch.int64)
            )

        top_b = torch.where(
            mask3[None, :], _qb(s3), (exp_i32 + 127).clamp(0, 255).to(torch.int64)
        )
        nope = (
            (_qb(s0) | (_qb(s1) << 8) | (_qb(s2) << 16) | (top_b << 24))
            .to(torch.uint32)
            .view(torch.int32)
        )
        tail_u16 = (
            latents.bfloat16()[:, 3 * ROW_WORDS : 512]
            .view(torch.uint16)
            .to(torch.int64)
        )
        r_lo = torch.roll(tail_u16, shifts=64, dims=1)[:, :ROPE_WORDS]
        r_hi = torch.roll(tail_u16, shifts=32, dims=1)[:, :ROPE_WORDS]
        rope = (r_lo | (r_hi << 16)).to(torch.uint32).view(torch.int32)
        return nope, rope

    def _write_sub(
        bank: torch.Tensor, updates: torch.Tensor, slots: torch.Tensor, **_kw: Any
    ) -> torch.Tensor:
        out = bank.clone()
        sub = out.view(-1, updates.shape[1])
        loc = slots.long()
        valid = (loc >= 0) & (loc < sub.shape[0])
        sub[loc[valid]] = updates[valid]
        return out

    def _gather_rows(pool: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        pool_2d = pool.reshape(-1, ROW_WORDS)
        valid = (idx >= 0) & (idx < pool_2d.shape[0])
        safe = idx.masked_fill(~valid, 0).long()
        return pool_2d.index_select(0, safe).masked_fill(~valid.unsqueeze(-1), 0)

    def _gather_swa(
        pool: torch.Tensor,
        page_ids: torch.Tensor,
        phase_rows: torch.Tensor,
        *,
        window_rows: int,
        rows_per_page: int,
        page_row_stride: int,
        page_row_offset: int = 0,
    ) -> torch.Tensor:
        pool_2d = pool.reshape(-1, ROW_WORDS)
        win_iota = torch.arange(window_rows, dtype=torch.int64, device=pool.device)
        rel_rows = phase_rows.to(torch.int64)[:, None] + win_iota[None, :]
        pids = page_ids.to(torch.int64).gather(1, rel_rows // rows_per_page)
        valid = pids >= 0
        phys = (
            pids.clamp_min(0) * page_row_stride
            + page_row_offset
            + rel_rows % rows_per_page
        ).clamp(0, pool_2d.shape[0] - 1)
        out = pool_2d[phys.reshape(-1)].reshape(
            page_ids.shape[0], window_rows, ROW_WORDS
        )
        return out.masked_fill(~valid.unsqueeze(-1), 0x7FC07FC0)

    monkeypatch.setattr(
        upstream_engram,
        "build_compressed_token_map",
        lambda _tok: (np.arange(64, dtype=np.int32) % 16, 16),
    )
    monkeypatch.setattr(
        AutoTokenizer,
        "from_pretrained",
        classmethod(lambda _cls, *_a, **_kw: object()),
    )
    monkeypatch.setattr(moe_mod, "GateLinear", _RealGateLinear)
    monkeypatch.setattr(moe_mod, "FusedMoEFactory", _RealSwiGLUExperts)
    monkeypatch.setattr(moe_mod, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(
        model_mod,
        "VocabParallelEmbedding",
        lambda n, d, **_kw: nn.Embedding(n, d, dtype=torch.bfloat16),
    )
    monkeypatch.setattr(
        model_mod.upstream,
        "ParallelLMHead",
        lambda n, d, **_kw: nn.Linear(d, n, bias=False, dtype=torch.bfloat16),
    )
    monkeypatch.setattr(
        model_mod.upstream,
        "LogitsProcessor",
        lambda _v, **_kw: lambda head, hidden, **_lkw: head(hidden),
    )
    orig_mm = torch.mm
    monkeypatch.setattr(
        torch,
        "mm",
        lambda a, b, *, out_dtype=None, **kw: (
            orig_mm(a.to(out_dtype), b.to(out_dtype), **kw)
            if out_dtype is not None
            else orig_mm(a, b, **kw)
        ),
    )
    monkeypatch.setattr(model_mod, "get_mhc_post_op", lambda: mhc_post_torch)
    for cls in (DeepseekCompressor, DeepseekV41Indexer, DeepseekV41Attention):
        monkeypatch.setattr(cls, "kv_rope_op", property(lambda _s: _cpu_rope_real))
    monkeypatch.setattr(
        DeepseekV41Attention,
        "o_proj_op",
        property(lambda _s: _cpu_inverse_rope_wo_a_real),
    )
    def _write_sub_in_place(
        bank: torch.Tensor, updates: torch.Tensor, slots: torch.Tensor, **_kw: Any
    ) -> None:
        bank.copy_(_write_sub(bank, updates, slots))

    monkeypatch.setattr(
        dsv41_ops.cache_op,
        "dsv41_write_sub_rows_in_place",
        torch.compiler.disable(_write_sub_in_place),
    )
    monkeypatch.setattr(
        dsv41_ops.cache_op,
        "dsv41_pack_fp8_kv_rows",
        torch.compiler.disable(_pack_fp8_rows),
    )
    monkeypatch.setattr(
        dsv41_ops.cache_op,
        "dsv41_gather_cache_rows",
        torch.compiler.disable(_gather_rows),
    )
    monkeypatch.setattr(
        dsv41_ops.swa_window_op,
        "dsv41_gather_swa_windows",
        torch.compiler.disable(_gather_swa),
    )
    monkeypatch.setattr(
        dsv41_ops.indexer_op,
        "dsv41_paged_indexer_topk",
        torch.compiler.disable(
            lambda q, _w, _kp, _bt, _sl, _cq, topk, *_a, **_k: torch.zeros(
                (q.shape[0], topk), dtype=torch.int32, device=q.device
            )
        ),
    )
    monkeypatch.setattr(
        dsv41_ops.indexer_op,
        "dsv41_paged_indexer_topk_with_candidates",
        torch.compiler.disable(
            lambda q, _w, _kp, _bt, _sl, _cq, topk, _cbs, cand_blocks, *_a, **_k: (
                torch.zeros((q.shape[0], topk), dtype=torch.int32, device=q.device),
                torch.zeros(
                    (q.shape[0], cand_blocks), dtype=torch.int32, device=q.device
                ),
            )
        ),
    )
    monkeypatch.setattr(
        dsv41_ops.attention_op,
        "dsv41_gather_sparse_fp8_kv",
        torch.compiler.disable(
            lambda kv_p, rope_p, topk_idx, *_a, **_k: (
                torch.zeros(
                    (topk_idx.shape[0], topk_idx.shape[1], ROW_WORDS),
                    dtype=torch.int32,
                    device=kv_p.device,
                ),
                torch.zeros(
                    (topk_idx.shape[0], topk_idx.shape[1] // 4, ROW_WORDS),
                    dtype=torch.int32,
                    device=rope_p.device,
                ),
            )
        ),
    )
    monkeypatch.setattr(
        dsv41_ops.attention_op,
        "dsv41_sparse_mla_swa_attention",
        torch.compiler.disable(
            lambda q, *_a, **_k: torch.tanh(q * 0.25).to(torch.bfloat16)
        ),
    )

    hf_cfg = DeepseekV41Config(
        vocab_size=64,
        hidden_size=128,
        intermediate_size=128,
        moe_intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=16,
        num_key_value_heads=16,
        n_routed_experts=4,
        n_shared_experts=None,
        num_experts_per_tok=2,
        kv_lora_rank=448,
        q_lora_rank=32,
        o_lora_rank=128,
        o_groups=2,
        qk_nope_head_dim=64,
        qk_rope_head_dim=64,
        v_head_dim=64,
        head_dim=512,
        index_n_heads=8,
        index_head_dim=128,
        index_topk=16,
        sliding_window=16,
        max_position_embeddings=256,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        compress_rope_theta=10000.0,
        candidate_source_layer_id=1,
        candidate_block_size=4,
        candidate_topk_blocks=4,
        hc_mult=4,
        hc_eps=1e-4,
        hc_sinkhorn_iters=2,
        num_nextn_predict_layers=0,
        engram_layer_ids=[0],
        engram_num_embeddings=[512],
        engram_head_dim=64,
        engram_compressed_vocab_size=16,
        engram_pad_token_id=2,
        engram_vocab_size=64,
        engram_max_ngram_size=3,
        engram_n_heads=2,
        engram_kernel_size=2,
        text_config={"rope_scaling": {"rope_type": "default"}},
    )
    hf_cfg.compress_ratios = [0, 2, 1, 0]
    hf_cfg.kv_source_layer_ids = [1, 2]
    hf_cfg.index_source_layer_ids = [1, 2]
    hf_cfg.expert_dtype = "fp8"
    hf_cfg.swiglu_limit = None
    hf_cfg.norm_topk_prob = True

    cache_cfg = CacheConfig(
        block_size=16,
        cache_dtype="fp8",
        enable_prefix_caching=True,
        swa_bounded_replay=True,
    )
    cache_cfg.kv_cache_layout = "BLHNC"
    vcfg = VllmConfig(
        cache_config=cache_cfg,
        parallel_config=ParallelConfig(tensor_parallel_size=1),
        device_config=DeviceConfig(device="cpu"),
        attention_config=AttentionConfig(sparse_mla_prefill_workspace_factor=5),
    )
    vcfg.model_config = cast(
        Any,
        SimpleNamespace(
            hf_config=hf_cfg,
            hf_text_config=hf_cfg,
            dtype=torch.bfloat16,
            max_model_len=64,
            is_deepseek_mla=True,
            quantization=None,
            is_multimodal_model=False,
            tokenizer="stub",
            trust_remote_code=False,
            revision=None,
            head_dtype=None,
            get_head_size=lambda: 512,
            get_num_kv_heads=lambda _pc: 1,
            get_num_attention_heads=lambda _pc: 16,
            get_layers_start_end_indices=lambda _pc: (0, 4),
            compute_hash=lambda: "dsv41-4l-standalone",
        ),
    )
    vcfg.engram_config = EngramConfig(cpu_offload=True, dp_shared_memory=False)
    vcfg.scheduler_config = SchedulerConfig(
        max_num_seqs=4,
        max_num_batched_tokens=32,
        max_model_len=64,
        is_encoder_decoder=False,
    )
    vcfg.compilation_config.mode = CompilationMode.NONE
    vcfg.compilation_config.compile_sizes = [16, 20, 32]

    with set_current_vllm_config(vcfg), set_default_torch_dtype(torch.bfloat16):
        lm = DeepseekV41ForCausalLM(vllm_config=vcfg, prefix="model")
        lm.set_aux_hidden_state_layers((1, 3))
    assert lm.model._ced_enabled is True and lm.model._ced_boundary == 2

    gen = torch.Generator().manual_seed(2028)
    with torch.no_grad():
        for name, param in lm.named_parameters():
            if name.endswith("weight_scale_inv"):
                param.data.fill_(127)
            elif param.is_floating_point():
                if name.endswith("attn_sink"):
                    param.data.copy_(
                        torch.linspace(-1.5, 0.5, param.numel(), dtype=param.dtype)
                    )
                elif name.endswith("norm.weight"):
                    param.data.fill_(1.0)
                else:
                    vals = torch.randn(param.shape, generator=gen, dtype=torch.float32)
                    param.data.copy_((vals * 0.05).to(param.dtype))
        for raw_layer in lm.model.layers:
            attn = cast(DeepseekV41DecoderLayer, raw_layer).attn
            wo_a_w = cast(torch.Tensor, attn.wo_a.weight)
            w_fp8 = (
                torch.randn(wo_a_w.shape, generator=gen, dtype=torch.float32) * 0.05
            ).to(torch.float8_e4m3fn)
            attn.wo_a.weight = nn.Parameter(w_fp8, requires_grad=False)
            attn.wo_a.weight_scale = nn.Parameter(
                torch.full((wo_a_w.shape[0],), 0.05, dtype=torch.float32),
                requires_grad=False,
            )
            attn.process_weights_after_loading(torch.bfloat16)
    lm.process_weights_after_loading()

    dev = torch.device("cpu")
    runner = _StandaloneRunnerHarness(vcfg, dev)
    mgr = KVCacheManager(runner)
    specs = mgr.get_kv_cache_spec()
    groups = kv_cache_utils.get_kv_cache_groups(vcfg, specs)
    kv_cfg = kv_cache_utils.get_kv_cache_config_from_groups(
        vcfg, groups, available_memory=32 * 1024 * 1024
    )
    with set_vllm_model_wrapper_context(mesh=cast(Any, None)):
        mgr.initialize_kv_cache(kv_cfg)

    # 20-token prompt across blocks [1, 2] with sliding_window=16 narrows decoder
    # replay to trailing 16 tokens (pos 4..19), zeroing rows 0..3.
    pos = torch.arange(20, dtype=torch.int32)
    ids = (torch.arange(20, dtype=torch.int32) * 3 + 1) % 64
    next_bid = 1
    meta_dict: dict[str, AttentionMetadata] = {}
    for group in kv_cfg.kv_cache_groups:
        g_bt = torch.tensor([[next_bid, next_bid + 1]], dtype=torch.int32)
        next_bid += 2
        g_meta = _host_meta(
            input_positions=pos,
            block_tables=g_bt,
            seq_lens=torch.tensor([20], dtype=torch.int32),
            query_start_loc=torch.tensor([0, 20], dtype=torch.int32),
            request_distribution=torch.zeros(3, dtype=torch.int32),
            host_query_start_loc=(0, 20),
            host_seq_lens=(20,),
            host_prompt_lens=(20,),
            host_replay_starts=None,
        )
        for layer_name in group.layer_names:
            meta_dict[layer_name] = g_meta
    for raw_layer in lm.model.layers:
        attn = cast(DeepseekV41DecoderLayer, raw_layer).attn
        if attn.prefix not in meta_dict and attn.compressed_cache_prefix in meta_dict:
            meta_dict[attn.prefix] = meta_dict[attn.compressed_cache_prefix]
        meta_dict.setdefault(attn.prefix, meta_dict[attn.swa_cache_layer.prefix])

    with (
        set_vllm_model_wrapper_context(mesh=cast(Any, None)),
        fc_mod.override_forward_context(
            ForwardContext(
                no_compile_layers={},
                attn_metadata=cast(Any, meta_dict),
                slot_mapping={},
            )
        ),
    ):
        out, aux = cast(tuple[torch.Tensor, list[torch.Tensor]], lm(ids, pos))
        logits = lm.compute_logits(out)

    assert out.shape == (20, 128) and torch.isfinite(out).all()
    assert torch.all(out[:4] == 0) and not torch.all(out[4:] == 0)
    assert len(aux) == 2
    assert aux[0].shape == (20, 128) and not torch.all(aux[0][:4] == 0)
    assert aux[1].shape == (20, 128) and torch.all(aux[1][:4] == 0)
    assert not torch.all(aux[1][4:] == 0)
    assert logits is not None
    assert logits.shape == (20, 64) and torch.isfinite(logits).all()
    assert all(int((raw[0] != 0).sum()) == 0 for raw in runner.kv_cache_raw_tensors)


def test_runner_kv_allocator_stays_isolated_from_deepseek_v41_package() -> None:
    src_root = str(Path(__file__).resolve().parents[4] / "src")
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join([src_root, *(p for p in sys.path if p)]),
    }
    proc = subprocess.run(
        [
            sys.executable,
            "-P",
            "-c",
            (
                "import sys, vllm_torchtpu.runner.kv_cache_dsv41, "
                "vllm_torchtpu.utils; "
                "assert 'vllm_torchtpu.models.vllm.deepseek_v41' not in sys.modules"
            ),
        ],
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
