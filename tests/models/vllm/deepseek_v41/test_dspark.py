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
"""Standalone CPU unit tests for DeepSeek-V4.1 DSpark speculative drafter."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import LlamaConfig
from vllm.config import KernelConfig, ModelConfig, set_current_vllm_config
from vllm.distributed import parallel_state as ps_mod
from vllm.model_executor.kernels.mhc.torch import mhc_post_torch
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.quantization.fp8 import Fp8Config
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
from vllm.model_executor.models.interfaces import is_mixture_of_experts
from vllm.model_executor.models.utils import extract_layer_index
from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_default_torch_dtype

from vllm_torchtpu.layers.adapter.quantization.fp8 import VllmFp8Config
from vllm_torchtpu.layers.core.attention_metadata import AttentionMetadata
from vllm_torchtpu.models.vllm import deepseek_v41 as dsv41_pkg
from vllm_torchtpu.models.vllm.deepseek_v41 import (
    DeepseekV41DecoderLayer,
    DSparkDeepseekV41ForCausalLM,
    DSparkDeepseekV41Model,
)
from vllm_torchtpu.models.vllm.deepseek_v41 import (
    dspark as dspark_mod,
)
from vllm_torchtpu.models.vllm.deepseek_v41 import (
    model as model_mod,
)
from vllm_torchtpu.spec_decode.utils import normalize_draft_config

_EXPECTED_BARREL_EXPORTS: tuple[str, ...] = (
    "DSparkDeepseekV41ForCausalLM",
    "DSparkDeepseekV41Model",
    "DeepseekV41DecoderLayer",
    "DeepseekV41ForCausalLM",
    "DeepseekV41Model",
)


@pytest.fixture
def cpu_dist_ctx(
    monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    monkeypatch.setattr(current_platform, "device_name", "cpu")
    monkeypatch.setattr(current_platform, "device_type", "cpu")
    request.getfixturevalue("dist_ctx")


class _StubMarkovHead(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        draft_vocab_size: int,
        rank: int,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.draft_vocab_size = draft_vocab_size
        self.markov_w1 = nn.Embedding(vocab_size, rank, dtype=dtype)
        self.markov_w2 = nn.Linear(rank, draft_vocab_size, bias=False, dtype=dtype)

    def embed(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.markov_w1(token_ids)

    def bias(self, markov_embed: torch.Tensor, logits_processor: Any) -> torch.Tensor:
        return logits_processor(self.markov_w2, markov_embed)


class _StubReplicatedLinear(nn.Linear):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        dtype: torch.dtype = torch.float32,
        **kwargs: Any,
    ) -> None:
        del kwargs
        super().__init__(in_features, out_features, bias=bias, dtype=dtype)


class _StubConfidenceHead(nn.Module):
    def __init__(self, in_dim: int, dtype: torch.dtype = torch.float32) -> None:
        super().__init__()
        self.proj = nn.Linear(in_dim, 1, bias=False, dtype=dtype)

    def forward(self, hidden: torch.Tensor, markov_embed: torch.Tensor) -> torch.Tensor:
        return self.proj(torch.cat((hidden, markov_embed), dim=-1)).squeeze(-1)


class _StubRoutedExperts(nn.Module):
    def __init__(
        self,
        num_experts: int,
        intermediate_size: int,
        hidden_size: int,
        expert_dtype: str = "fp8",
    ) -> None:
        super().__init__()
        self.w13_weight = nn.Parameter(
            torch.empty(num_experts, 2 * intermediate_size, hidden_size),
            requires_grad=False,
        )
        self.w2_weight = nn.Parameter(
            torch.empty(num_experts, hidden_size, intermediate_size),
            requires_grad=False,
        )
        # One scale per expert / shard, named like the real quant methods:
        # fp4 (MXFP4, E8M0 bytes) registers weight_scale, block-fp8
        # registers weight_scale_inv.
        fp4 = expert_dtype == "fp4"
        suffix = "weight_scale" if fp4 else "weight_scale_inv"
        scale_dtype = torch.uint8 if fp4 else torch.float32
        w13_scale = nn.Parameter(
            torch.zeros(num_experts, 2, 1, dtype=scale_dtype), requires_grad=False
        )
        w2_scale = nn.Parameter(
            torch.zeros(num_experts, 1, dtype=scale_dtype), requires_grad=False
        )
        self.register_parameter(f"w13_{suffix}", w13_scale)
        self.register_parameter(f"w2_{suffix}", w2_scale)
        for param in (self.w13_weight, self.w2_weight, w13_scale, w2_scale):
            param.weight_loader = self._load_expert_weight  # type: ignore[attr-defined]

    @staticmethod
    def _load_expert_weight(
        param: nn.Parameter,
        loaded_weight: torch.Tensor,
        _weight_name: str,
        *,
        shard_id: str,
        expert_id: int,
        return_success: bool = False,
    ) -> bool:
        if shard_id == "w1":
            half = param.shape[1] // 2
            param.data[expert_id, :half].copy_(loaded_weight)
        elif shard_id == "w3":
            half = param.shape[1] // 2
            param.data[expert_id, half:].copy_(loaded_weight)
        else:
            param.data[expert_id].copy_(loaded_weight)
        return return_success


class _StubSwiGLUExperts(nn.Module):
    def __init__(
        self,
        *,
        num_experts: int,
        top_k: int,
        hidden_size: int,
        intermediate_size: int,
        expert_dtype: str = "fp8",
    ) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.routed_experts = _StubRoutedExperts(
            num_experts, intermediate_size, hidden_size, expert_dtype
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return hidden_states


class _StubSharedMLP(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        quant_config: Any,
        prefix: str,
    ) -> None:
        super().__init__()
        self.gate_up_proj = MergedColumnParallelLinear(
            hidden_size,
            [intermediate_size] * 2,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.gate_up_proj",
        )
        self.down_proj = RowParallelLinear(
            intermediate_size,
            hidden_size,
            bias=False,
            quant_config=quant_config,
            reduce_results=False,
            prefix=f"{prefix}.down_proj",
        )


class _StubDsparkMoE(nn.Module):
    def __init__(self, vllm_config: Any, prefix: str = "") -> None:
        super().__init__()
        hf_cfg = vllm_config.model_config.hf_config
        self.prefix = prefix
        n_routed = int(hf_cfg.n_routed_experts)
        top_k = int(hf_cfg.num_experts_per_tok)
        if extract_layer_index(prefix) >= int(hf_cfg.num_hidden_layers):
            n_routed = int(getattr(hf_cfg, "dspark_n_routed_experts", 0) or n_routed)
            top_k = int(getattr(hf_cfg, "dspark_num_experts_per_tok", 0) or top_k)
        self.n_routed_experts = n_routed
        self.shared_experts: nn.Module | None = None
        if hf_cfg.n_shared_experts is not None:
            self.shared_experts = _StubSharedMLP(
                hidden_size=int(hf_cfg.hidden_size),
                intermediate_size=int(hf_cfg.moe_intermediate_size)
                * int(hf_cfg.n_shared_experts),
                quant_config=vllm_config.quant_config,
                prefix=f"{prefix}.shared_experts",
            )
        self.experts = _StubSwiGLUExperts(
            num_experts=n_routed,
            top_k=top_k,
            hidden_size=int(hf_cfg.hidden_size),
            intermediate_size=int(hf_cfg.moe_intermediate_size),
            expert_dtype=str(getattr(hf_cfg, "expert_dtype", "fp8")),
        )
        # The checkpoint's ffn.gate.bias loads into e_score_correction_bias.
        self.gate = nn.Module()
        self.gate.e_score_correction_bias = nn.Parameter(
            torch.zeros(n_routed), requires_grad=False
        )

    def forward(
        self, hidden_states: torch.Tensor, input_ids: torch.Tensor | None = None
    ) -> torch.Tensor:
        del input_ids
        return self.experts(hidden_states)


class _StubDsparkCache(nn.Module):
    """SWA cache placeholder exposing only the KV-cache layer prefix."""

    def __init__(self, prefix: str) -> None:
        super().__init__()
        self.prefix = prefix


class _StubDsparkAttention(nn.Module):
    def __init__(
        self,
        vllm_config: Any,
        prefix: str = "",
        topk_indices_buffer: torch.Tensor | None = None,
        _aux: Any = None,
        candidate_block_buffer: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        del topk_indices_buffer, _aux, candidate_block_buffer
        hf_cfg = vllm_config.model_config.hf_config
        dim = int(hf_cfg.hidden_size)
        self.prefix = prefix
        self.window_size = int(hf_cfg.sliding_window)
        self.non_causal_multi_token_decode = False
        self.dspark_block_size = 0
        self.swa_cache_layer = _StubDsparkCache(f"{prefix}.swa")
        local_heads = max(
            1,
            int(hf_cfg.num_attention_heads)
            // max(1, int(vllm_config.parallel_config.tensor_parallel_size)),
        )
        self.attn_sink = nn.Parameter(
            torch.full((local_heads,), -float("inf"), dtype=torch.float32),
            requires_grad=False,
        )
        self.ctx_proj = nn.Linear(dim, dim, bias=False)
        self.q_proj = nn.Linear(dim, dim, bias=False)
        # Checkpoint attn.wq_a (shard 0) and attn.wkv (shard 1) stack here.
        self.fused_wqa_wkv = nn.Linear(dim, 2 * dim, bias=False)
        self.fused_wqa_wkv.weight.weight_loader = self._load_fused_wqa_wkv  # type: ignore[attr-defined]

    @staticmethod
    def _load_fused_wqa_wkv(
        param: nn.Parameter, loaded_weight: torch.Tensor, shard_id: int
    ) -> None:
        rows = param.shape[0] // 2
        param.data[shard_id * rows : (shard_id + 1) * rows].copy_(loaded_weight)

    def project_context_kv(self, main_hidden: torch.Tensor) -> torch.Tensor:
        return self.ctx_proj(main_hidden)

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        _kv_cache: Any = None,
    ) -> torch.Tensor:
        del positions, _kv_cache
        return self.q_proj(hidden_states)


def _make_stub_dspark_vllm_config(
    *,
    sliding_window: int = 16,
    num_spec: int = 2,
    lookahead_tokens: int = 2,
    enable_confidence_head: bool = True,
    draft_vocab_size: int | None = None,
    use_n_mtp_layers: bool = False,
    tp_size: int = 1,
    dp_size: int = 1,
    enable_ep: bool = False,
    draft_tp_size: int | None = None,
    quant_config: Any = None,
) -> Any:
    target_hf = SimpleNamespace(
        hidden_size=16,
        vocab_size=32,
        moe_intermediate_size=32,
        hidden_act="silu",
        num_hidden_layers=4,
        num_attention_heads=4,
        n_routed_experts=8,
        num_experts_per_tok=2,
        n_shared_experts=None,
        dspark_n_routed_experts=4,
        dspark_num_experts_per_tok=1,
        dspark_target_layer_ids=[2, 3],
        dspark_markov_rank=4,
        dspark_block_size=num_spec,
        hc_mult=2,
        hc_eps=1e-4,
        hc_sinkhorn_iters=2,
        rms_norm_eps=1e-6,
        sliding_window=sliding_window,
        index_topk=4,
        expert_dtype="fp8",
        swiglu_limit=None,
        norm_topk_prob=True,
        enable_confidence_head=enable_confidence_head,
        draft_vocab_size=draft_vocab_size,
    )
    if use_n_mtp_layers:
        target_hf.n_mtp_layers = 3
        target_hf.num_nextn_predict_layers = None
    else:
        target_hf.num_nextn_predict_layers = 3
    return SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=target_hf, dtype=torch.float32, head_dtype=None
        ),
        quant_config=quant_config,
        lora_config=None,
        cache_config=SimpleNamespace(
            block_size=4,
            cache_dtype="auto",
            enable_prefix_caching=False,
            swa_bounded_replay=False,
        ),
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=1,
            tensor_parallel_size=tp_size,
            data_parallel_size=dp_size,
            enable_expert_parallel=enable_ep,
            enable_eplb=False,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            use_ubatching=False,
        ),
        kernel_config=KernelConfig(),
        scheduler_config=SimpleNamespace(
            max_num_batched_tokens=16,
            max_num_seqs=4,
            disable_hybrid_kv_cache_manager=False,
        ),
        compilation_config=SimpleNamespace(
            mode=0,
            compile_sizes=[4, 8],
            static_forward_context={},
            custom_ops=["none"],
            enabled_custom_ops=Counter(),
            disabled_custom_ops=Counter(),
        ),
        engram_config=None,
        speculative_config=SimpleNamespace(
            method="dspark",
            num_speculative_tokens=num_spec,
            draft_tensor_parallel_size=draft_tp_size,
            draft_model_config=SimpleNamespace(hf_config=target_hf),
        ),
        num_speculative_tokens=num_spec,
        num_lookahead_tokens=lookahead_tokens,
        additional_config={},
    )


def _patch_stub_dspark_submodules(
    monkeypatch: pytest.MonkeyPatch,
    *,
    patch_decoder_sublayers: bool = True,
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
        "vllm.config.vllm._current_vllm_config", _make_stub_dspark_vllm_config()
    )
    monkeypatch.setattr(model_mod, "get_mhc_post_op", lambda: mhc_post_torch)
    if patch_decoder_sublayers:
        monkeypatch.setattr(model_mod, "DeepseekV41Attention", _StubDsparkAttention)
        monkeypatch.setattr(model_mod, "_DummyMoE", _StubDsparkMoE)
    monkeypatch.setattr(dspark_mod, "ReplicatedLinear", _StubReplicatedLinear)
    monkeypatch.setattr(
        dspark_mod,
        "DSparkMarkovHead",
        lambda vocab, draft_vocab, rank, **_kw: _StubMarkovHead(
            vocab, draft_vocab, rank
        ),
    )
    monkeypatch.setattr(
        dspark_mod,
        "DSparkConfidenceHead",
        lambda in_dim, prefix="", **_kw: _StubConfidenceHead(in_dim),
    )
    monkeypatch.setattr(
        dspark_mod,
        "LogitsProcessor",
        lambda _vocab_size, **_kw: lambda head, hidden, **_lkw: head(hidden),
    )


def _seed_model_params(module: nn.Module, seed: int, dev: torch.device) -> None:
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, param in module.named_parameters():
            if name.endswith("weight_scale_inv"):
                param.data.fill_(127)
                continue
            if not param.is_floating_point():
                continue
            if name.endswith("attn_sink"):
                vals = torch.linspace(-1.5, 0.5, param.numel(), dtype=param.dtype)
                param.data.copy_(vals.reshape(param.shape).to(dev))
            elif name.endswith("norm.weight"):
                param.data.fill_(1.0)
            elif "embed_tokens" in name:
                vals = torch.randn(param.shape, generator=gen, dtype=torch.float32)
                param.data.copy_(vals.to(dtype=param.dtype, device=dev))
            else:
                vals = torch.randn(param.shape, generator=gen, dtype=torch.float32)
                param.data.copy_((vals * 0.05).to(dtype=param.dtype, device=dev))


def test_barrel_exports_match_public_symbols() -> None:
    exports = dsv41_pkg.__all__
    assert len(exports) == len(set(exports))
    assert set(exports) == set(_EXPECTED_BARREL_EXPORTS)
    for symbol in _EXPECTED_BARREL_EXPORTS:
        assert getattr(dsv41_pkg, symbol) is not None


def test_dspark_kv_cache_layer_names_and_moe_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_stub_dspark_submodules(monkeypatch)
    cfg = _make_stub_dspark_vllm_config()
    dspark = DSparkDeepseekV41ForCausalLM(vllm_config=cfg, prefix="draft")
    assert dspark.get_draft_kv_cache_layer_names() == [
        f"draft.model.layers.{4 + i}.attn.swa" for i in range(3)
    ]
    assert dspark.get_draft_attn_causal() == [False] * 3
    assert is_mixture_of_experts(dspark)
    assert dspark.num_routed_experts == 4


def test_dspark_precompute_rejects_kv_caches_length_mismatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_stub_dspark_submodules(monkeypatch)
    cfg = _make_stub_dspark_vllm_config()
    dspark = DSparkDeepseekV41ForCausalLM(vllm_config=cfg, prefix="draft")
    aux = torch.zeros((2, 32), dtype=torch.float32)
    pos = torch.arange(2, dtype=torch.int32)
    num_layers = len(dspark.model.layers)
    for bad_len in (num_layers - 1, num_layers + 1):
        with pytest.raises(ValueError, match="zip"):
            dspark.precompute_and_store_context_kv(aux, pos, [None] * bad_len)


def test_dspark_context_kv_placeholder_warns_at_init_and_compiles_fullgraph(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The placeholder warns once at construction, never inside the graph.

    The proposer runs context-KV insertion under
    ``torch.compile(fullgraph=True)`` with real ``AttentionMetadata``, where a
    logger call is unsupported and would break precompile.
    """
    _patch_stub_dspark_submodules(monkeypatch)
    warnings: list[str] = []
    cfg = _make_stub_dspark_vllm_config()
    # Scope only the logger patch; the submodule stubs stay in place.
    with monkeypatch.context() as m:
        m.setattr(
            dspark_mod.logger,
            "warning_once",
            lambda msg, *args, **kwargs: warnings.append(msg),
            raising=False,
        )
        dspark = DSparkDeepseekV41ForCausalLM(vllm_config=cfg, prefix="draft")
    assert len(warnings) == 1 and "placeholder" in warnings[0]

    aux = torch.zeros((2, 32), dtype=torch.float32)
    pos = torch.arange(2, dtype=torch.int32)
    meta = AttentionMetadata(
        input_positions=pos,
        block_tables=torch.tensor([[1]], dtype=torch.int32),
        seq_lens=torch.tensor([2], dtype=torch.int32),
        query_start_loc=torch.tensor([0, 2], dtype=torch.int32),
        request_distribution=torch.tensor([0, 0, 1], dtype=torch.int32),
    )

    @torch.compile(backend="eager", fullgraph=True)
    def _compiled(aux_states: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        return dspark.precompute_and_store_context_kv(
            aux_states, positions, (meta,) * 3
        )

    torch.testing.assert_close(_compiled(aux, pos), dspark.combine_hidden_states(aux))


def test_dspark_load_weights_does_not_finalize_until_post_load_hook(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_stub_dspark_submodules(monkeypatch)
    cfg = _make_stub_dspark_vllm_config()
    dspark = DSparkDeepseekV41ForCausalLM(vllm_config=cfg, prefix="draft")
    layer0 = cast(DeepseekV41DecoderLayer, dspark.model.layers[0])
    sink_vals = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float32)
    loaded = dspark.load_weights(
        [
            (f"mtp.{stage}.attn.attn_sink", sink_vals.clone())
            for stage in range(len(dspark.model.layers))
        ]
        + [("mtp.0.hc_attn_fn", torch.ones_like(layer0.hc_attn_fn))]
    )
    assert "model.layers.0.attn.attn_sink" in loaded
    assert "model.layers.0.hc_attn_fn" in loaded
    assert torch.equal(layer0.attn.attn_sink, sink_vals)
    # The model loader calls process_weights_after_loading once after all
    # (possibly chunked) load_weights calls; load_weights itself must not.
    assert layer0.hc_attn_fn_broadcast is None
    dspark.process_weights_after_loading()
    assert layer0.hc_attn_fn_broadcast is not None


def test_dspark_rejects_checkpoint_stage_count_mismatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_stub_dspark_submodules(monkeypatch)
    cfg = _make_stub_dspark_vllm_config()
    sink = torch.zeros(4, dtype=torch.float32)

    # Matching stage count, loaded in chunks (one call per stage): OK.
    dspark = DSparkDeepseekV41ForCausalLM(vllm_config=cfg, prefix="draft")
    assert len(dspark.model.layers) == 3
    for stage in range(3):
        dspark.load_weights([(f"mtp.{stage}.attn.attn_sink", sink.clone())])
    dspark.process_weights_after_loading()

    # Fewer stages than draft layers: crash after loading.
    dspark = DSparkDeepseekV41ForCausalLM(vllm_config=cfg, prefix="draft")
    for stage in range(2):
        dspark.load_weights([(f"mtp.{stage}.attn.attn_sink", sink.clone())])
    with pytest.raises(ValueError, match="must match"):
        dspark.process_weights_after_loading()

    # A stage missing from the middle ({0, 2} for 3 layers): crash too, even
    # though max(stage) + 1 == num_layers.
    dspark = DSparkDeepseekV41ForCausalLM(vllm_config=cfg, prefix="draft")
    for stage in (0, 2):
        dspark.load_weights([(f"mtp.{stage}.attn.attn_sink", sink.clone())])
    with pytest.raises(ValueError, match=r"stage\(s\) \[0, 2\].*must match"):
        dspark.process_weights_after_loading()

    # A stage that only ships head-stack weights (mtp.1.norm) does not count
    # as a loaded decoder layer.
    dspark = DSparkDeepseekV41ForCausalLM(vllm_config=cfg, prefix="draft")
    dspark.load_weights(
        [
            ("mtp.0.attn.attn_sink", sink.clone()),
            ("mtp.1.norm.weight", torch.ones(16)),
            ("mtp.2.attn.attn_sink", sink.clone()),
        ]
    )
    assert dspark._loaded_mtp_stages == {0, 2}
    with pytest.raises(ValueError, match="must match"):
        dspark.process_weights_after_loading()

    # More stages than draft layers: the extra stage has no target layer.
    dspark = DSparkDeepseekV41ForCausalLM(vllm_config=cfg, prefix="draft")
    with pytest.raises(KeyError, match="model.layers.3"):
        dspark.load_weights([("mtp.3.attn.attn_sink", sink.clone())])
    dspark._loaded_mtp_stages = {0, 1, 2, 3}
    with pytest.raises(ValueError, match="must match"):
        dspark.process_weights_after_loading()


def test_dspark_post_load_hook_skips_stage_check_without_checkpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """vLLM's DummyModelLoader (random-init) never calls load_weights."""
    _patch_stub_dspark_submodules(monkeypatch)
    cfg = _make_stub_dspark_vllm_config()
    dspark = DSparkDeepseekV41ForCausalLM(vllm_config=cfg, prefix="draft")
    dspark.process_weights_after_loading()
    layer0 = cast(DeepseekV41DecoderLayer, dspark.model.layers[0])
    assert layer0.hc_attn_fn_broadcast is not None


def test_dspark_rejects_load_without_mtp_decoder_weights(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A real load whose checkpoint ships no mtp decoder stage must raise.

    E.g. a target-only checkpoint or a wrong path: every draft layer would stay
    ``torch.empty``, and FP8 loads skip vLLM's weights-not-loaded check.
    """
    _patch_stub_dspark_submodules(monkeypatch)
    cfg = _make_stub_dspark_vllm_config()
    for ckpt in (
        [],
        [
            ("layers.0.attn.wq_a.weight", torch.zeros(4)),
            ("embed.weight", torch.zeros(4)),
        ],
        [("mtp.2.norm.weight", torch.ones(16))],  # head-stack only
    ):
        dspark = DSparkDeepseekV41ForCausalLM(vllm_config=cfg, prefix="draft")
        dspark.load_weights(ckpt)
        assert dspark._loaded_mtp_stages == set()
        with pytest.raises(ValueError, match=r"stage\(s\) \[\].*must match"):
            dspark.process_weights_after_loading()


def test_dspark_confidence_head_tracked_across_chunked_loads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Confidence weights in a later chunk keep the head enabled."""
    _patch_stub_dspark_submodules(monkeypatch)
    cfg = _make_stub_dspark_vllm_config(enable_confidence_head=True)
    sink = torch.zeros(4, dtype=torch.float32)

    dspark = DSparkDeepseekV41ForCausalLM(vllm_config=cfg, prefix="draft")
    conf_head = cast(_StubConfidenceHead, dspark.model.confidence_head)
    conf_w = torch.full_like(conf_head.proj.weight, 0.5)
    for stage in range(3):  # first chunks carry no confidence weights
        dspark.load_weights([(f"mtp.{stage}.attn.attn_sink", sink.clone())])
    loaded = dspark.load_weights([("mtp.2.confidence_head.proj.weight", conf_w)])
    assert loaded == {"model.confidence_head.proj.weight"}
    dspark.process_weights_after_loading()
    assert dspark.model.confidence_head is conf_head
    torch.testing.assert_close(conf_head.proj.weight, conf_w)

    # A random-init (dummy) load never calls load_weights: keep the head.
    dummy = DSparkDeepseekV41ForCausalLM(vllm_config=cfg, prefix="draft")
    dummy.process_weights_after_loading()
    assert dummy.model.confidence_head is not None


def test_make_draft_model_config_rebinds_hf_text_config(tmp_path: Path) -> None:
    """The draft ModelConfig copy must describe the draft, not the target.

    ``ModelConfig.get_model_arch_config()`` reads ``hf_text_config``, which
    ``__post_init__`` derives once; rebinding only ``hf_config`` on a shallow
    copy would rebuild the target's arch config.
    """
    target_hf = {
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "num_hidden_layers": 2,
        "vocab_size": 128,
        "max_position_embeddings": 256,
    }
    (tmp_path / "config.json").write_text(json.dumps(target_hf))
    target = ModelConfig(model=str(tmp_path), skip_tokenizer_init=True, dtype="float32")
    # Real DSV4.1 drafts reuse the target's config.json, so both report the
    # same num_hidden_layers (the draft depth comes from n_mtp_layers). Make
    # the draft differ here only so a stale hf_text_config is observable.
    draft_hf = LlamaConfig(**{**target_hf, "num_hidden_layers": 5})

    draft = dspark_mod._make_draft_model_config(target, draft_hf)

    assert draft.hf_config is draft_hf
    assert draft.hf_text_config is draft_hf
    assert draft.model_arch_config.total_num_hidden_layers == 5
    # The caller's target config is untouched.
    assert target.hf_text_config is target.hf_config
    assert target.model_arch_config.total_num_hidden_layers == 2


def test_dspark_target_layers_match_proposer_normalization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Model and proposer must pick the same aux layers when keys disagree."""
    _patch_stub_dspark_submodules(monkeypatch)
    cfg = _make_stub_dspark_vllm_config()
    hf_config = cfg.model_config.hf_config
    hf_config.eagle_aux_hidden_state_layer_ids = [2, 3]  # 1-based -> (1, 2)
    hf_config.dflash_config = {"target_layer_ids": [3, 2]}
    hf_config.dspark_noise_token_id = 31
    hf_config.to_dict = lambda: dict(vars(hf_config))

    proposer_ids = tuple(normalize_draft_config(hf_config)["target_layer_ids"])
    dspark = DSparkDeepseekV41ForCausalLM(vllm_config=cfg, prefix="draft")
    assert dspark.model.target_layer_ids == proposer_ids == (3, 2)


@pytest.mark.parametrize("expert_dtype", ["fp8", "fp4"])
def test_dspark_loader_name_rules(
    monkeypatch: pytest.MonkeyPatch, expert_dtype: str
) -> None:
    """Every loader rename lands in the right param with the right bytes."""
    _patch_stub_dspark_submodules(monkeypatch)
    cfg = _make_stub_dspark_vllm_config()
    cfg.model_config.hf_config.expert_dtype = expert_dtype
    dspark = DSparkDeepseekV41ForCausalLM(vllm_config=cfg, prefix="draft")
    layer0 = cast(DeepseekV41DecoderLayer, dspark.model.layers[0])
    attn = cast(_StubDsparkAttention, layer0.attn)
    ffn = cast(_StubDsparkMoE, layer0.ffn)
    routed = ffn.experts.routed_experts

    wq_a = torch.full((16, 16), 1.0)
    wkv = torch.full((16, 16), 2.0)
    gate_bias = torch.arange(4, dtype=torch.float32)
    if expert_dtype == "fp4":
        # E8M0 scales must keep their raw exponent bytes (2**3 -> 130).
        w1_scale = torch.full((1, 1), 8.0).to(torch.float8_e8m0fnu)
        w2_scale = torch.full((1,), 0.5).to(torch.float8_e8m0fnu)
        scale_suffix = "weight_scale"
    else:
        w1_scale = torch.full((1, 1), 0.25)
        w2_scale = torch.full((1,), 0.5)
        scale_suffix = "weight_scale_inv"

    loaded = dspark.load_weights(
        [
            ("mtp.0.attn.wq_a.weight", wq_a),
            ("mtp.0.attn.wkv.weight", wkv),
            ("mtp.0.ffn.gate.bias", gate_bias),
            ("mtp.0.ffn.experts.1.w1.scale", w1_scale),
            ("mtp.0.ffn.experts.1.w2.scale", w2_scale),
        ]
    )

    prefix = "model.layers.0"
    assert loaded == {
        f"{prefix}.attn.fused_wqa_wkv.weight",
        f"{prefix}.ffn.gate.e_score_correction_bias",
        f"{prefix}.ffn.experts.routed_experts.w13_{scale_suffix}",
        f"{prefix}.ffn.experts.routed_experts.w2_{scale_suffix}",
    }
    fused = attn.fused_wqa_wkv.weight
    assert torch.equal(fused[:16], wq_a) and torch.equal(fused[16:], wkv)
    assert torch.equal(ffn.gate.e_score_correction_bias, gate_bias)
    w13_scale = getattr(routed, f"w13_{scale_suffix}")
    w2_scale_param = getattr(routed, f"w2_{scale_suffix}")
    if expert_dtype == "fp4":
        assert w13_scale.dtype == torch.uint8
        assert w13_scale[1, 0].item() == w1_scale.view(torch.uint8).item() == 130
        assert w2_scale_param[1].item() == w2_scale.view(torch.uint8).item()
    else:
        assert w13_scale[1, 0].item() == 0.25
        assert w2_scale_param[1].item() == 0.5
    # Expert 0 was not in the checkpoint batch and stays untouched.
    assert w13_scale[0].abs().sum().item() == 0


def test_dspark_load_weights_stages_writes_and_flushes_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Loaders must write host stand-ins, never the module's own params.

    Slice copy_() into device params doubles peak HBM on TPU while loading,
    so load_weights stages every write through _HostStagedParams and flushes
    each param once at the end. On CPU, ``.to("cpu")`` aliases the real
    storage, so stage with a clone here to make the stand-in distinct and
    observe when the flush lands.
    """
    _patch_stub_dspark_submodules(monkeypatch)
    flushes: list[list[str]] = []

    class _CloningStaged(dspark_mod._HostStagedParams):
        def stage(self, name: str, param: nn.Parameter) -> nn.Parameter:
            if name not in self._staged:
                host = cast(
                    nn.Parameter,
                    torch.Tensor._make_subclass(type(param), param.data.clone(), False),
                )
                host.__dict__.update(param.__dict__)
                self._staged[name] = (param, host)
            return self._staged[name][1]

        def flush_all(self) -> None:
            flushes.append(sorted(self._staged))
            super().flush_all()

    monkeypatch.setattr(dspark_mod, "_HostStagedParams", _CloningStaged)
    cfg = _make_stub_dspark_vllm_config()
    dspark = DSparkDeepseekV41ForCausalLM(vllm_config=cfg, prefix="draft")
    routed = cast(
        _StubDsparkMoE, cast(DeepseekV41DecoderLayer, dspark.model.layers[0]).ffn
    ).experts.routed_experts
    real = routed.w13_weight
    with torch.no_grad():
        real.zero_()
    original_loader = real.weight_loader  # type: ignore[attr-defined]
    seen: list[bool] = []

    def _spy_loader(param: nn.Parameter, *args: Any, **kwargs: Any) -> Any:
        out = original_loader(param, *args, **kwargs)
        seen.append(param is real)
        # The write went to the stand-in; the real param is untouched until
        # the single flush after the loop.
        assert int(torch.count_nonzero(real)) == 0
        return out

    real.weight_loader = _spy_loader  # type: ignore[attr-defined]
    w1 = torch.full((32, 16), 3.0)
    w3 = torch.full((32, 16), 4.0)
    loaded = dspark.load_weights(
        [
            ("mtp.0.ffn.experts.1.w1.weight", w1),
            ("mtp.0.ffn.experts.1.w3.weight", w3),
        ]
    )

    assert loaded == {"model.layers.0.ffn.experts.routed_experts.w13_weight"}
    assert seen == [False, False]
    assert flushes == [["model.layers.0.ffn.experts.routed_experts.w13_weight"]]
    assert torch.equal(real[1, :32], w1) and torch.equal(real[1, 32:], w3)
    assert int(torch.count_nonzero(real[0])) == 0


@pytest.mark.parametrize(
    "ckpt_name",
    [
        "mtp.0.ffn.experts.4.w1.weight",  # stub config: 4 dspark experts
        "mtp.0.ffn.experts.0.w4.weight",  # unknown shard name
    ],
)
def test_dspark_rejects_unmapped_routed_expert(
    monkeypatch: pytest.MonkeyPatch, ckpt_name: str
) -> None:
    """A routed-expert tensor that matches no mapping must not be dropped."""
    _patch_stub_dspark_submodules(monkeypatch)
    cfg = _make_stub_dspark_vllm_config()
    dspark = DSparkDeepseekV41ForCausalLM(vllm_config=cfg, prefix="draft")
    with pytest.raises(ValueError, match="matches no expert parameter mapping"):
        dspark.load_weights([(ckpt_name, torch.zeros(64, 16))])


def test_dspark_routed_expert_owned_by_other_ep_rank_loads_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A mapped expert whose loader reports False (another EP rank owns it)
    must be skipped, not rejected: only a name with no mapping at all raises."""
    _patch_stub_dspark_submodules(monkeypatch)
    cfg = _make_stub_dspark_vllm_config()
    dspark = DSparkDeepseekV41ForCausalLM(vllm_config=cfg, prefix="draft")
    routed = cast(
        _StubDsparkMoE, cast(DeepseekV41DecoderLayer, dspark.model.layers[0]).ffn
    ).experts.routed_experts
    real = routed.w13_weight
    with torch.no_grad():
        real.zero_()
    calls: list[int] = []

    def _not_local(
        param: nn.Parameter, *args: Any, expert_id: int, **kwargs: Any
    ) -> bool:
        del param, args, kwargs
        calls.append(expert_id)
        return False  # expert lives on another EP rank: nothing written

    real.weight_loader = _not_local  # type: ignore[attr-defined]
    loaded = dspark.load_weights(
        [("mtp.0.ffn.experts.1.w1.weight", torch.full((32, 16), 3.0))]
    )

    assert calls == [1]
    assert loaded == set()
    assert int(torch.count_nonzero(real)) == 0


@pytest.mark.parametrize(
    ("enable_confidence", "ckpt_name", "expected"),
    [
        (True, "mtp.0.attn.wq_a.weight", "model.layers.0.attn.wq_a.weight"),
        (True, "mtp.1.ffn.gate.bias", "model.layers.1.ffn.gate.bias"),
        (True, "mtp.0.main_proj.weight", "model.main_proj.weight"),
        (True, "mtp.0.main_norm.weight", "model.main_norm.weight"),
        (True, "mtp.2.norm.weight", "model.norm.weight"),
        (
            True,
            "mtp.2.markov_head.embed.weight",
            "model.markov_head.markov_w1.weight",
        ),
        (
            True,
            "mtp.2.markov_head.head.weight",
            "model.markov_head.markov_w2.weight",
        ),
        (
            True,
            "mtp.2.confidence_head.proj.weight",
            "model.confidence_head.proj.weight",
        ),
        (False, "mtp.2.confidence_head.proj.weight", None),
        (True, "mtp.1.ffn.gate.bias_vl", None),
        # Not an mtp.{i}.* name, so the drafter does not own it.
        (True, "context_wkv_proj.weight", None),
        (True, "layers.0.attn.wq_a.weight", None),
        (True, "embed.weight", None),
    ],
)
def test_dspark_checkpoint_name_remapping(
    monkeypatch: pytest.MonkeyPatch,
    enable_confidence: bool,
    ckpt_name: str,
    expected: str | None,
) -> None:
    _patch_stub_dspark_submodules(monkeypatch)
    cfg = _make_stub_dspark_vllm_config(enable_confidence_head=enable_confidence)
    dspark = DSparkDeepseekV41ForCausalLM(vllm_config=cfg, prefix="draft")
    assert dspark._remap_dspark_name(ckpt_name) == expected
    assert dspark.is_unused_checkpoint_weight(ckpt_name) is (expected is None)


def test_dspark_construction_head_options_and_expert_isolation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_stub_dspark_submodules(monkeypatch)
    cfg = _make_stub_dspark_vllm_config(
        enable_confidence_head=False,
        draft_vocab_size=32,
        use_n_mtp_layers=True,
    )
    # Use a distinct draft hf_config to verify shallow-copy isolation leaves
    # caller's target model_config.hf_config untouched.
    target_hf = cfg.model_config.hf_config
    draft_hf = SimpleNamespace(**vars(target_hf))
    draft_hf.dspark_target_layer_ids = [1, 3]
    draft_hf.sliding_window = 20
    cfg.speculative_config.draft_model_config = SimpleNamespace(hf_config=draft_hf)
    dspark = DSparkDeepseekV41ForCausalLM(vllm_config=cfg, prefix="draft")
    assert cfg.model_config.hf_config is target_hf
    assert dspark.model.config is draft_hf
    assert dspark.model.target_layer_ids == (1, 3)
    assert cast(DeepseekV41DecoderLayer, dspark.model.layers[0]).attn.window_size == 20

    assert dspark.owns_context_kv is True
    assert dspark.has_own_embed_tokens is False
    assert dspark.has_own_lm_head is False
    assert dspark.get_draft_attn_causal() == [False, False, False]
    assert dspark.get_draft_kv_cache_layer_names() == [
        f"draft.model.layers.{4 + i}.attn.swa" for i in range(3)
    ]
    assert dspark.model.confidence_head is None
    markov = cast(_StubMarkovHead, dspark.model.markov_head)
    assert markov.vocab_size == 32
    assert markov.draft_vocab_size == 32
    mapped_ids = dspark.map_draft_to_target(torch.tensor([1, 5], dtype=torch.int64))
    assert mapped_ids.dtype == torch.int32

    # Draft MoE uses dspark_* expert counts without mutating caller target config,
    # and populates MixtureOfExperts metadata for EP-DP lockstep detection.
    assert cfg.model_config.hf_config.n_routed_experts == 8
    assert cfg.model_config.hf_config.num_experts_per_tok == 2
    assert is_mixture_of_experts(dspark)
    assert dspark.num_moe_layers == 3
    assert dspark.num_routed_experts == 4
    assert dspark.num_local_physical_experts == 4
    assert len(dspark.moe_layers) == 3
    draft_ffn = cast(
        _StubDsparkMoE, cast(DeepseekV41DecoderLayer, dspark.model.layers[0]).ffn
    )
    assert draft_ffn.n_routed_experts == 4
    assert draft_ffn.experts.top_k == 1
    assert all(
        cast(DeepseekV41DecoderLayer, lyr).attn.non_causal_multi_token_decode
        for lyr in dspark.model.layers
    )

    ep_cfg = _make_stub_dspark_vllm_config(dp_size=2, enable_ep=True)
    dspark_ep = DSparkDeepseekV41ForCausalLM(vllm_config=ep_cfg, prefix="draft_ep")
    assert dspark_ep.num_local_physical_experts == 2

    # Each side of the window check trips on its own, and the boundary
    # (block == window) is accepted.
    for window, num_spec, lookahead in (
        (3, 2, 4),  # only query_block_size > window (num_spec + 1 == window)
        (3, 3, 3),  # only num_spec + 1 > window (query_block_size == window)
        (2, 2, 3),  # both sides exceed the window
    ):
        bad_cfg = _make_stub_dspark_vllm_config(
            sliding_window=window, num_spec=num_spec, lookahead_tokens=lookahead
        )
        with pytest.raises(ValueError, match="exceeds sliding window"):
            DSparkDeepseekV41ForCausalLM(vllm_config=bad_cfg, prefix="draft")
    edge_cfg = _make_stub_dspark_vllm_config(
        sliding_window=3, num_spec=2, lookahead_tokens=3
    )
    DSparkDeepseekV41ForCausalLM(vllm_config=edge_cfg, prefix="draft")

    bad_tp_cfg = _make_stub_dspark_vllm_config(tp_size=2, draft_tp_size=1)
    with pytest.raises(
        NotImplementedError,
        match="draft_tensor_parallel_size to match tensor_parallel_size",
    ):
        DSparkDeepseekV41ForCausalLM(vllm_config=bad_tp_cfg, prefix="draft")

    for bad_draft_vocab in (24, 0):
        bad_vocab_cfg = _make_stub_dspark_vllm_config(draft_vocab_size=bad_draft_vocab)
        with pytest.raises(NotImplementedError, match="full-vocab drafts only"):
            DSparkDeepseekV41ForCausalLM(vllm_config=bad_vocab_cfg, prefix="draft")

    default_layers_cfg = _make_stub_dspark_vllm_config()
    default_layers_cfg.model_config.hf_config.num_nextn_predict_layers = None
    dspark_default = DSparkDeepseekV41ForCausalLM(
        vllm_config=default_layers_cfg, prefix="draft_default"
    )
    assert len(dspark_default.model.layers) == 3


def test_dspark_exposes_mhc_post_op_for_runner_prebuild(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_stub_dspark_submodules(monkeypatch)
    assert hasattr(DSparkDeepseekV41Model, "mhc_post_op")
    assert model_mod.get_mhc_post_op() is mhc_post_torch

    cfg = _make_stub_dspark_vllm_config()
    dspark = DSparkDeepseekV41ForCausalLM(vllm_config=cfg, prefix="draft")
    assert dspark.model.mhc_post_op is mhc_post_torch

    calls = 0

    def _sentinel_op(
        layer_output: torch.Tensor,
        residual: torch.Tensor,
        post_mix: torch.Tensor,
        res_mix: torch.Tensor,
    ) -> torch.Tensor:
        return mhc_post_torch(layer_output, residual, post_mix, res_mix)

    def _fake_get_mhc_post_op() -> Any:
        nonlocal calls
        calls += 1
        return _sentinel_op

    monkeypatch.setattr(dspark_mod, "get_mhc_post_op", _fake_get_mhc_post_op)
    op_name = "mhc_post_op"
    matched_modules = [
        module for module in dspark.modules() if hasattr(type(module), op_name)
    ]
    matched_ops = [getattr(module, op_name) for module in matched_modules]
    assert matched_modules == [dspark.model]
    assert calls == 1
    assert matched_ops == [_sentinel_op]


@pytest.mark.parametrize(
    ("n_mtp_layers", "num_nextn_predict_layers"),
    [
        (0, None),
        (0, 3),
        (None, 0),
        (-1, None),
        (None, -2),
    ],
)
def test_dspark_rejects_non_positive_mtp_layer_count(
    monkeypatch: pytest.MonkeyPatch,
    n_mtp_layers: int | None,
    num_nextn_predict_layers: int | None,
) -> None:
    _patch_stub_dspark_submodules(monkeypatch)
    cfg = _make_stub_dspark_vllm_config()
    cfg.model_config.hf_config.n_mtp_layers = n_mtp_layers
    cfg.model_config.hf_config.num_nextn_predict_layers = num_nextn_predict_layers
    with pytest.raises(ValueError, match="requires at least 1 MTP layer"):
        DSparkDeepseekV41ForCausalLM(vllm_config=cfg, prefix="draft")


@pytest.mark.parametrize(
    ("draft_fields", "expected_target_ids"),
    [
        ({"dspark_target_layer_ids": [1, 2, 3]}, (1, 2, 3)),
        ({"target_layer_ids": [1, 2, 3]}, (1, 2, 3)),
        ({"dflash_config": {"target_layer_ids": [1, 2, 3]}}, (1, 2, 3)),
        (
            {"dflash_config": SimpleNamespace(target_layer_ids=[1, 2, 3])},
            (1, 2, 3),
        ),
        ({"eagle_aux_hidden_state_layer_ids": [2, 3, 4]}, (1, 2, 3)),
        ({"dspark_target_layer_ids": [3]}, (3,)),
        ({"target_layer_ids": [3]}, (3,)),
        ({"dflash_config": {"target_layer_ids": [3]}}, (3,)),
        ({"dflash_config": SimpleNamespace(target_layer_ids=[3])}, (3,)),
        ({"eagle_aux_hidden_state_layer_ids": [4]}, (3,)),
    ],
)
def test_dspark_target_layer_config_spellings_and_empty_error(
    monkeypatch: pytest.MonkeyPatch,
    draft_fields: dict[str, Any],
    expected_target_ids: tuple[int, ...],
) -> None:
    _patch_stub_dspark_submodules(monkeypatch)
    cfg = _make_stub_dspark_vllm_config()
    delattr(cfg.model_config.hf_config, "dspark_target_layer_ids")
    for key, val in draft_fields.items():
        setattr(cfg.model_config.hf_config, key, val)
    dspark = DSparkDeepseekV41ForCausalLM(vllm_config=cfg, prefix="draft")
    assert dspark.model.target_layer_ids == expected_target_ids
    assert dspark.model.main_proj.in_features == 16 * len(expected_target_ids)

    empty_cfg = _make_stub_dspark_vllm_config()
    delattr(empty_cfg.model_config.hf_config, "dspark_target_layer_ids")
    with pytest.raises(ValueError, match="requires non-empty target layer IDs"):
        DSparkDeepseekV41ForCausalLM(vllm_config=empty_cfg, prefix="draft")


@pytest.mark.parametrize("bad_eagle_ids", [[0], [2, 0], [-1]])
def test_dspark_rejects_non_positive_eagle_aux_layer_ids(
    monkeypatch: pytest.MonkeyPatch, bad_eagle_ids: list[int]
) -> None:
    _patch_stub_dspark_submodules(monkeypatch)
    cfg = _make_stub_dspark_vllm_config()
    delattr(cfg.model_config.hf_config, "dspark_target_layer_ids")
    cfg.model_config.hf_config.eagle_aux_hidden_state_layer_ids = bad_eagle_ids
    with pytest.raises(ValueError, match="1-based layer indices"):
        dspark_mod._resolve_draft_target_layers(cfg.model_config.hf_config)
    with pytest.raises(ValueError, match="1-based layer indices"):
        DSparkDeepseekV41ForCausalLM(vllm_config=cfg, prefix="draft")

    # Real flow: the proposer normalizes the shared draft hf_config first,
    # writing the aux IDs minus 1 (so -1 for a 0) into dflash_config.
    hf_config = cfg.model_config.hf_config
    hf_config.dspark_noise_token_id = 31
    hf_config.to_dict = lambda: dict(vars(hf_config))
    normalize_draft_config(hf_config)
    assert min(hf_config.dflash_config["target_layer_ids"]) < 0
    with pytest.raises(ValueError, match="1-based layer indices"):
        DSparkDeepseekV41ForCausalLM(vllm_config=cfg, prefix="draft")


def test_dspark_single_target_layer_precompute_applies_main_proj_and_norm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_stub_dspark_submodules(monkeypatch)
    cfg = _make_stub_dspark_vllm_config(sliding_window=4)
    cfg.model_config.hf_config.dspark_target_layer_ids = [3]
    dspark = DSparkDeepseekV41ForCausalLM(vllm_config=cfg, prefix="draft")
    assert dspark.model.target_layer_ids == (3,)
    assert dspark.model.main_proj.in_features == dspark.model.config.hidden_size == 16

    with torch.no_grad():
        proj_w = torch.roll(torch.eye(16, dtype=torch.float32) * 2.0, shifts=1, dims=1)
        cast(torch.Tensor, dspark.model.main_proj.weight).copy_(proj_w)
        dspark.model.main_norm.weight.copy_(
            torch.linspace(0.5, 2.0, 16, dtype=torch.float32)
        )

    projected_inputs: list[torch.Tensor] = []
    for raw_layer in dspark.model.layers:
        attn = cast(_StubDsparkAttention, cast(DeepseekV41DecoderLayer, raw_layer).attn)
        original = attn.project_context_kv

        def _record(main_hidden: torch.Tensor, _orig: Any = original) -> torch.Tensor:
            projected_inputs.append(main_hidden)
            return _orig(main_hidden)

        monkeypatch.setattr(attn, "project_context_kv", _record)

    positions = torch.arange(4, dtype=torch.int32)
    aux_single = torch.linspace(0.1, 1.6, 4 * 16, dtype=torch.float32).reshape(4, 16)
    expected_main = dspark.combine_hidden_states(aux_single)
    assert not torch.allclose(expected_main, aux_single)

    got = dspark.precompute_and_store_context_kv(aux_single, positions, None)
    assert got is not aux_single
    assert not torch.allclose(got, aux_single)
    torch.testing.assert_close(got, expected_main)
    # Every draft layer projects the combined main hidden, not the raw aux.
    assert len(projected_inputs) == len(dspark.model.layers)
    for main_hidden in projected_inputs:
        torch.testing.assert_close(main_hidden, expected_main)


def test_dspark_inputs_embeds_positional_and_keyword_without_embed_tokens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_stub_dspark_submodules(monkeypatch)
    cfg = _make_stub_dspark_vllm_config()
    dspark = DSparkDeepseekV41ForCausalLM(vllm_config=cfg, prefix="draft")
    _seed_model_params(dspark, 314, torch.device("cpu"))
    dspark.process_weights_after_loading()
    assert dspark.model.embed_tokens is None

    ids = torch.tensor([1, 5, 9, 13], dtype=torch.int32)
    pos = torch.arange(4, dtype=torch.int32)
    with pytest.raises(AssertionError):
        dspark(ids, pos)
    with pytest.raises(AssertionError):
        dspark.model(ids, pos)

    gen = torch.Generator().manual_seed(2718)
    target_embed = nn.Embedding(32, 16)
    with torch.no_grad():
        target_embed.weight.copy_(torch.randn((32, 16), generator=gen))
    embeds = target_embed(ids)

    # DSparkProposer passes inputs_embeds as the 3rd positional arg while
    # embed_tokens is still None (or aliased under TPU DP > 1).
    out_model_pos = dspark.model(ids, pos, embeds)
    out_wrap_pos = dspark(ids, pos, embeds)
    out_wrap_kw = dspark(ids, pos, inputs_embeds=embeds)

    embed_calls = 0

    class _CountingEmbed(nn.Module):
        def forward(self, tok_ids: torch.Tensor) -> torch.Tensor:
            nonlocal embed_calls
            embed_calls += 1
            return target_embed(tok_ids)

    dspark.model.embed_tokens = _CountingEmbed()
    out_from_ids = dspark(ids, pos)
    assert embed_calls == 1
    out_aliased_embeds = dspark.model(ids, pos, embeds)
    assert embed_calls == 1
    assert torch.equal(out_model_pos, out_from_ids)
    assert torch.equal(out_wrap_pos, out_from_ids)
    assert torch.equal(out_wrap_kw, out_from_ids)
    assert torch.equal(out_aliased_embeds, out_from_ids)

    # Empty T=0 batch runs cleanly without indexing or shape errors.
    empty_ids = torch.zeros((0,), dtype=torch.int32)
    empty_pos = torch.zeros((0,), dtype=torch.int32)
    empty_embeds = torch.zeros((0, 16), dtype=torch.float32)
    empty_aux = torch.zeros((0, 32), dtype=torch.float32)
    assert dspark(empty_ids, empty_pos, empty_embeds).shape == (0, 16)
    assert dspark.precompute_and_store_context_kv(empty_aux, empty_pos, None).shape == (
        0,
        16,
    )


def test_dspark_logit_markov_and_confidence_hooks(
    cpu_dist_ctx: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    del cpu_dist_ctx
    monkeypatch.setattr(model_mod, "get_mhc_post_op", lambda: mhc_post_torch)
    monkeypatch.setattr(model_mod, "DeepseekV41Attention", _StubDsparkAttention)
    monkeypatch.setattr(model_mod, "_DummyMoE", _StubDsparkMoE)

    cfg = _make_stub_dspark_vllm_config(
        enable_confidence_head=True, draft_vocab_size=None
    )
    cfg.model_config.dtype = torch.bfloat16
    with set_current_vllm_config(cfg), set_default_torch_dtype(torch.bfloat16):
        dspark = DSparkDeepseekV41ForCausalLM(vllm_config=cfg, prefix="draft")
        target_lm_head = ParallelLMHead(32, 16, bias=False, prefix="lm_head")

    _seed_model_params(dspark, 4242, torch.device("cpu"))
    _seed_model_params(target_lm_head, 4343, torch.device("cpu"))
    dspark.process_weights_after_loading()

    ids = torch.tensor([2, 7, 11, 19], dtype=torch.int32)
    pos = torch.arange(4, dtype=torch.int32)
    embeds = torch.randn(
        (4, 16), generator=torch.Generator().manual_seed(99), dtype=torch.bfloat16
    )
    hidden = dspark(ids, pos, embeds)
    assert dspark.lm_head is None
    with pytest.raises(RuntimeError, match="lm_head is not set"):
        dspark.compute_draft_logits(hidden)

    dspark.lm_head = target_lm_head
    base_logits = dspark.compute_logits(hidden)
    draft_logits = dspark.compute_draft_logits(hidden)
    target_lm_w = cast(nn.Parameter, target_lm_head.weight)
    expected_logits = F.linear(dspark.model.norm(hidden), target_lm_w[:32])
    assert draft_logits.shape == (4, 32)
    assert torch.equal(draft_logits, base_logits)
    torch.testing.assert_close(draft_logits, expected_logits)

    m_embed = dspark.markov_embed(ids)
    assert m_embed.shape == (4, 4)
    assert torch.equal(m_embed, dspark.model.markov_head.markov_w1(ids))
    m_bias = dspark.markov_bias(m_embed)
    assert m_bias.shape == (4, 32)
    markov_w2_w = cast(nn.Parameter, dspark.model.markov_head.markov_w2.weight)
    torch.testing.assert_close(m_bias, F.linear(m_embed, markov_w2_w[:32]))

    assert dspark.model.confidence_head is not None
    conf = dspark.compute_confidence(hidden, m_embed)
    expected_conf = torch.sigmoid(dspark.model.confidence_head(hidden, m_embed))
    assert conf.shape == (4,)
    assert bool(((conf > 0.0) & (conf < 1.0)).all())
    torch.testing.assert_close(conf, expected_conf)

    # Disabled confidence_head path with full vocab (draft_vocab_size=None)
    # produces compatible draft logits and Markov bias shapes for addition.
    cfg_no_conf = _make_stub_dspark_vllm_config(
        enable_confidence_head=False, draft_vocab_size=None
    )
    cfg_no_conf.model_config.dtype = torch.bfloat16
    with set_current_vllm_config(cfg_no_conf), set_default_torch_dtype(torch.bfloat16):
        dspark_no_conf = DSparkDeepseekV41ForCausalLM(
            vllm_config=cfg_no_conf, prefix="draft_no_conf"
        )
    _seed_model_params(dspark_no_conf, 4444, torch.device("cpu"))
    dspark_no_conf.process_weights_after_loading()
    dspark_no_conf.lm_head = target_lm_head
    assert dspark_no_conf.model.confidence_head is None
    assert dspark_no_conf.model.markov_head.markov_w2.org_vocab_size == 32
    hidden_no_conf = dspark_no_conf(ids, pos, embeds)
    draft_logits_no_conf = dspark_no_conf.compute_draft_logits(hidden_no_conf)
    m_embed_no_conf = dspark_no_conf.markov_embed(ids)
    bias_no_conf = dspark_no_conf.markov_bias(m_embed_no_conf)
    combined_logits = draft_logits_no_conf + bias_no_conf
    assert draft_logits_no_conf.shape == (4, 32)
    assert bias_no_conf.shape == (4, 32)
    assert combined_logits.shape == (4, 32)
    with pytest.raises(AssertionError):
        dspark_no_conf.compute_confidence(hidden_no_conf, m_embed_no_conf)

    # Pruned draft_vocab_size != vocab_size fails closed with NotImplementedError.
    cfg_pruned = _make_stub_dspark_vllm_config(
        enable_confidence_head=False, draft_vocab_size=24
    )
    cfg_pruned.model_config.dtype = torch.bfloat16
    with (
        set_current_vllm_config(cfg_pruned),
        set_default_torch_dtype(torch.bfloat16),
        pytest.raises(
            NotImplementedError,
            match=r"full-vocab drafts only.*vocab_size=32.*draft_vocab_size=24",
        ),
    ):
        DSparkDeepseekV41ForCausalLM(vllm_config=cfg_pruned, prefix="draft_pruned")


def test_dspark_pad_shared_expert_and_routed_expert_weight_loading(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_stub_dspark_submodules(monkeypatch)
    fp8_cfg = VllmFp8Config(
        is_checkpoint_fp8_serialized=True, weight_block_size=[16, 16]
    )
    assert isinstance(fp8_cfg, Fp8Config)
    cfg = _make_stub_dspark_vllm_config(tp_size=2, quant_config=fp8_cfg)
    cfg.model_config.hf_config.n_shared_experts = 1
    # Padded per-rank block allocation (64 = 2 ranks * 2 blocks * 16) matching
    # block-FP8 TP=2 shard sizing while checkpoint tensors remain unpadded (48).
    cfg.model_config.hf_config.moe_intermediate_size = 64
    tp2_rank1 = SimpleNamespace(
        world_size=2,
        rank_in_group=1,
        is_first_rank=False,
        is_last_rank=True,
        cpu_group=None,
    )
    monkeypatch.setattr(ps_mod, "_TP", tp2_rank1)

    dspark = DSparkDeepseekV41ForCausalLM(vllm_config=cfg, prefix="draft")
    assert dspark.pad_shared_expert is True
    assert dspark.num_shared_experts == 1

    # Unpadded checkpoint intermediate=48 (3 blocks of 16) requires padding up
    # to 64 (4 blocks of 16) for TP=2 rank=1 to slice rows [32:64] / blocks [2:4].
    w1_ckpt = torch.ones((48, 16), dtype=torch.float8_e4m3fn)
    w3_ckpt = torch.full((48, 16), 2.0, dtype=torch.float8_e4m3fn)
    w2_ckpt = torch.full((16, 48), 0.5, dtype=torch.float8_e4m3fn)
    s_up = torch.full((3, 1), 0.25, dtype=torch.float32)
    s_down = torch.full((1, 3), 0.5, dtype=torch.float32)
    exp_w1 = torch.full((64, 16), 3.0, dtype=torch.float32)
    exp_w3 = torch.full((64, 16), 4.0, dtype=torch.float32)
    exp_w2 = torch.full((16, 64), 5.0, dtype=torch.float32)

    loaded = dspark.load_weights(
        [
            ("mtp.0.ffn.shared_experts.w1.weight", w1_ckpt),
            ("mtp.0.ffn.shared_experts.w1.scale", s_up),
            ("mtp.0.ffn.shared_experts.w3.weight", w3_ckpt),
            ("mtp.0.ffn.shared_experts.w3.scale", s_up),
            ("mtp.0.ffn.shared_experts.w2.weight", w2_ckpt),
            ("mtp.0.ffn.shared_experts.w2.scale", s_down),
            ("mtp.0.ffn.experts.0.w1.weight", exp_w1),
            ("mtp.0.ffn.experts.0.w3.weight", exp_w3),
            ("mtp.0.ffn.experts.0.w2.weight", exp_w2),
            ("mtp.0.attn.attn_sink", torch.arange(4, dtype=torch.float32)),
        ]
    )
    assert "model.layers.0.ffn.shared_experts.gate_up_proj.weight" in loaded
    assert "model.layers.0.ffn.shared_experts.gate_up_proj.weight_scale_inv" in loaded
    assert "model.layers.0.ffn.shared_experts.down_proj.weight" in loaded
    assert "model.layers.0.ffn.shared_experts.down_proj.weight_scale_inv" in loaded
    assert "model.layers.0.ffn.experts.routed_experts.w13_weight" in loaded
    assert "model.layers.0.ffn.experts.routed_experts.w2_weight" in loaded
    assert "model.layers.0.attn.attn_sink" in loaded

    layer0 = cast(DeepseekV41DecoderLayer, dspark.model.layers[0])
    torch.testing.assert_close(
        layer0.attn.attn_sink, torch.tensor([2.0, 3.0], dtype=torch.float32)
    )
    ffn0 = cast(_StubDsparkMoE, layer0.ffn)
    shared = cast(_StubSharedMLP, ffn0.shared_experts)
    # Rank 1 gets rows [32:48] filled from checkpoint and rows [48:64] zero-padded.
    gate_rank1 = cast(torch.Tensor, shared.gate_up_proj.weight).float()[:32]
    assert torch.all(gate_rank1[:16] == 1.0)
    assert torch.all(gate_rank1[16:] == 0.0)
    down_rank1 = cast(torch.Tensor, shared.down_proj.weight).float()
    assert torch.all(down_rank1[:, :16] == 0.5)
    assert torch.all(down_rank1[:, 16:] == 0.0)
    experts = ffn0.experts
    assert torch.all(experts.routed_experts.w13_weight[0, :64] == 3.0)
    assert torch.all(experts.routed_experts.w13_weight[0, 64:] == 4.0)
    assert torch.all(experts.routed_experts.w2_weight[0] == 5.0)


@pytest.mark.parametrize("include_confidence", [True, False])
def test_dspark_load_weights_populates_broadcast_and_forwards_exact(
    monkeypatch: pytest.MonkeyPatch, include_confidence: bool
) -> None:
    _patch_stub_dspark_submodules(monkeypatch)
    cfg = _make_stub_dspark_vllm_config(enable_confidence_head=True)
    dspark = DSparkDeepseekV41ForCausalLM(vllm_config=cfg, prefix="draft")
    dspark.model.embed_tokens = nn.Embedding(32, 16)
    _seed_model_params(dspark, 777, torch.device("cpu"))

    ids = torch.tensor([1, 2, 3, 4], dtype=torch.int32)
    pos = torch.arange(4, dtype=torch.int32)
    first_layer = cast(DeepseekV41DecoderLayer, dspark.model.layers[0])
    assert first_layer.hc_attn_fn_broadcast is None
    out_3d = dspark(ids, pos)

    main_proj_w = cast(torch.Tensor, dspark.model.main_proj.weight)
    ckpt: list[tuple[str, torch.Tensor]] = [
        ("mtp.0.main_proj.weight", main_proj_w.detach().clone()),
        ("mtp.0.main_norm.weight", dspark.model.main_norm.weight.detach().clone()),
        ("mtp.2.norm.weight", dspark.model.norm.weight.detach().clone()),
        ("mtp.0.ffn.gate.bias_vl", torch.ones(4)),
        ("layers.0.norm.weight", torch.ones(16)),
    ]
    # One decoder weight per stage so the post-load stage check sees a full
    # checkpoint; values are the current ones, keeping the forward unchanged.
    ckpt += [
        (
            f"mtp.{stage}.attn.attn_sink",
            cast(DeepseekV41DecoderLayer, layer).attn.attn_sink.detach().clone(),
        )
        for stage, layer in enumerate(dspark.model.layers)
    ]
    if include_confidence:
        assert dspark.model.confidence_head is not None
        conf_head = cast(_StubConfidenceHead, dspark.model.confidence_head)
        ckpt.append(
            ("mtp.2.confidence_head.proj.weight", conf_head.proj.weight.clone())
        )

    loaded = dspark.load_weights(ckpt)
    assert "model.main_proj.weight" in loaded
    assert all("bias_vl" not in k and not k.startswith("layers.") for k in loaded)
    if include_confidence:
        assert "model.confidence_head.proj.weight" in loaded
    assert first_layer.hc_attn_fn_broadcast is None
    dspark.process_weights_after_loading()
    assert first_layer.hc_attn_fn_broadcast is not None
    # A checkpoint without confidence weights disables the head instead of
    # leaving it uninitialized (vLLM >= 0.34 upstream no longer does this).
    if include_confidence:
        assert dspark.model.confidence_head is not None
    else:
        assert dspark.model.confidence_head is None

    out_2d = dspark(ids, pos)
    torch.testing.assert_close(out_2d, out_3d, rtol=1e-4, atol=1e-4)
