# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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
"""Unit tests for DeepSeek-V4.1 v2 DSpark speculative decoding."""

from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
import torch
import torch.nn as nn

from vllm_torchtpu.models.deepseek_v41.experimental.v2 import (
    attention_kernels as v2_kernels,
)
from vllm_torchtpu.models.deepseek_v41.experimental.v2 import (
    dspark as v2_dspark,
)


def test_get_dspark_swa_index_width():
    assert v2_dspark.get_dspark_swa_index_width(512, 16) == 576
    assert v2_dspark.get_dspark_swa_index_width(512, 64) == 576
    assert v2_dspark.get_dspark_swa_index_width(512, 65) == 640


def test_remap_dspark_name():
    assert v2_dspark._remap_dspark_name("model.layers.0.attn.wo.weight") is None
    assert (
        v2_dspark._remap_dspark_name(
            "mtp.0.confidence_head.w1.weight", enable_confidence_head=False
        )
        is None
    )
    assert (
        v2_dspark._remap_dspark_name(
            "mtp.0.confidence_head.w1.weight", enable_confidence_head=True
        )
        == "model.confidence_head.w1.weight"
    )
    assert (
        v2_dspark._remap_dspark_name("mtp.0.markov_head.embed.weight")
        == "model.markov_head.markov_w1.weight"
    )
    assert (
        v2_dspark._remap_dspark_name("mtp.0.markov_head.head.weight")
        == "model.markov_head.markov_w2.weight"
    )
    assert (
        v2_dspark._remap_dspark_name("mtp.0.markov_head.other.weight")
        == "model.markov_head.other.weight"
    )
    assert (
        v2_dspark._remap_dspark_name("mtp.0.main_proj.weight")
        == "model.main_proj.weight"
    )
    assert (
        v2_dspark._remap_dspark_name("mtp.0.main_norm.weight")
        == "model.main_norm.weight"
    )
    assert v2_dspark._remap_dspark_name("mtp.2.norm.weight") == "model.norm.weight"
    assert (
        v2_dspark._remap_dspark_name("mtp.1.ffn.gate.bias_vl")
        == "model.layers.1.ffn.gate.bias"
    )
    assert (
        v2_dspark._remap_dspark_name("mtp.2.attn.wo.weight")
        == "model.layers.2.attn.wo.weight"
    )


@pytest.mark.parametrize(
    "name,confidence_head,expected",
    [
        ("layers.0.attn.wq_a.weight", False, False),
        ("mtp.invalid.attn.wq_a.weight", False, False),
        ("mtp.0.main_proj.weight", False, True),
        ("mtp.2.attn.wq_a.weight", False, True),
        ("mtp.0.markov_head.embed.weight", False, True),
        ("mtp.0.confidence_head.w1.weight", False, False),
        ("mtp.0.confidence_head.w1.weight", True, True),
    ],
)
def test_checkpoint_weight_filter(name, confidence_head, expected):
    model = v2_dspark.DSparkDeepseekV41ForCausalLM.__new__(
        v2_dspark.DSparkDeepseekV41ForCausalLM
    )
    nn.Module.__init__(model)
    model.model = SimpleNamespace(confidence_head=object() if confidence_head else None)
    assert model.should_load_weight(name) is expected


def test_insert_context_kv(monkeypatch: pytest.MonkeyPatch):
    inserted: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []

    def fake_insert(cache, slots, kv, valid):
        inserted.append((slots.clone(), kv.clone(), valid.clone()))

    monkeypatch.setattr(v2_dspark, "_insert", fake_insert)

    attn = SimpleNamespace(
        window_size=4,
        swa_cache_layer=SimpleNamespace(kv_cache=torch.empty(0)),
        _rotate=lambda kv, pos: kv + pos.unsqueeze(-1),
    )
    kv = torch.ones((3, 8))
    positions = torch.tensor([0, 1, 2], dtype=torch.long)

    # 1. Empty cache or metadata=None -> early return
    v2_dspark._insert_context_kv(attn, kv, positions, None)
    assert len(inserted) == 0

    attn.swa_cache_layer.kv_cache = torch.zeros((2, 4, 1, 8))
    v2_dspark._insert_context_kv(attn, kv, positions, None)
    assert len(inserted) == 0

    # 2. Tensor metadata (direct slot mapping)
    slot_tensor = torch.tensor([2, -1, 5], dtype=torch.long)
    v2_dspark._insert_context_kv(attn, kv, positions, slot_tensor)
    assert len(inserted) == 1
    assert torch.equal(inserted[0][0], slot_tensor)
    assert torch.equal(inserted[0][2], torch.tensor([True, False, True]))

    # 3. Object metadata with non-empty seq_lens
    inserted.clear()
    monkeypatch.setattr(
        v2_dspark, "_cache_slots", lambda cache, md, pos: torch.tensor([1, 2, 3])
    )
    monkeypatch.setattr(
        v2_dspark,
        "_token_requests",
        lambda md, pos: torch.tensor([0, 0, 0], dtype=torch.long),
    )
    md_nonempty = SimpleNamespace(seq_lens=torch.tensor([6], dtype=torch.int32))
    pos2 = torch.tensor([1, 2, 5], dtype=torch.long)
    v2_dspark._insert_context_kv(attn, kv, pos2, md_nonempty)
    assert len(inserted) == 1
    assert torch.equal(inserted[0][2], torch.tensor([False, True, True]))

    # 4. Object metadata with empty seq_lens
    inserted.clear()
    md_empty = SimpleNamespace(seq_lens=torch.empty(0, dtype=torch.int32))
    v2_dspark._insert_context_kv(attn, kv, pos2, md_empty)
    assert len(inserted) == 1
    assert torch.equal(inserted[0][2], torch.tensor([True, True, True]))


def test_attend_window_width_over_512(monkeypatch: pytest.MonkeyPatch):
    attend_called = False

    def fake_attend(q, pool, records, state, scale):
        nonlocal attend_called
        attend_called = True
        return state

    monkeypatch.setattr(v2_kernels, "_attend", fake_attend)
    q = torch.zeros((128, 4, 16))
    pool = torch.zeros((4, 64, 1, 16))
    records = torch.zeros((128, 576), dtype=torch.int32)
    state = (
        torch.zeros((128, 4)),
        torch.zeros((128, 4)),
        torch.zeros((1, 128, 4, 16)),
    )
    out = v2_kernels._attend_window(q, pool, records, state, 1.0)
    assert attend_called is True
    assert out is state


class _FakeDraftAttn(nn.Module):
    def __init__(self, hidden_size: int, window_size: int = 512, prefix: str = ""):
        super().__init__()
        self.window_size = window_size
        self.non_causal_multi_token_decode = False
        self.dspark_block_size = 0
        self._csa2 = False
        self._fused_preprocess = False
        self.swa_cache_layer = SimpleNamespace(
            prefix=f"{prefix}.swa_cache",
            kv_cache=torch.zeros((4, 16, 1, hidden_size)),
        )
        self.fused_wqa_wkv = nn.Linear(hidden_size, hidden_size, bias=False)
        self.attn_sink = nn.Parameter(torch.zeros(4))

    def _fused_wqa_wkv_gemm(self, x: torch.Tensor) -> torch.Tensor:
        return self.fused_wqa_wkv(x)

    def _split_qkv_and_norm(
        self, qr_kv: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return qr_kv, qr_kv, qr_kv

    def _rotate(self, kv: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        return kv


class _FakeDraftFFN(nn.Module):
    def __init__(self, hidden_size: int, use_native_mega_moe: bool = False):
        super().__init__()
        self.use_native_mega_moe = use_native_mega_moe
        self.gate = nn.Module()
        self.gate.e_score_correction_bias = nn.Parameter(torch.zeros(4))
        self.shared_experts = nn.Module()
        self.shared_experts.gate_up_proj = nn.Parameter(
            torch.zeros(hidden_size, hidden_size)
        )
        self.shared_experts.down_proj = nn.Parameter(
            torch.zeros(hidden_size, hidden_size)
        )
        self.experts = nn.Module()
        self.experts.w13_weight = nn.Parameter(torch.zeros(2, hidden_size, hidden_size))
        self.experts.w2_weight = nn.Parameter(torch.zeros(2, hidden_size, hidden_size))
        self.experts.w13_weight_scale = nn.Parameter(
            torch.zeros(2, 4, dtype=torch.uint8), requires_grad=False
        )
        self.experts.w13_weight_scale_inv = nn.Parameter(
            torch.zeros(2, 4, dtype=torch.float32), requires_grad=False
        )
        self.finalized = False

    def finalize_mega_moe_weights(self) -> None:
        self.finalized = True


class _FakeDraftDecoderLayer(nn.Module):
    def __init__(
        self,
        vllm_config: Any,
        prefix: str = "",
        topk_indices_buffer: torch.Tensor | None = None,
    ):
        super().__init__()
        hidden_size = 16
        self.attn = _FakeDraftAttn(
            hidden_size, window_size=512, prefix=f"{prefix}.attn"
        )
        self.ffn = _FakeDraftFFN(hidden_size)
        self.hc_attn_fn = nn.Parameter(
            torch.zeros((2, hidden_size), dtype=torch.float32)
        )
        self.hc_ffn_fn = nn.Parameter(
            torch.zeros((2, hidden_size), dtype=torch.float32)
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        input_ids: torch.Tensor,
        pre_mix: torch.Tensor | None,
        post_mix: torch.Tensor | None,
        res_mix: torch.Tensor | None,
        residual: torch.Tensor | None,
    ):
        n, k, d = residual.shape if residual is not None else hidden_states.shape
        x = (
            hidden_states + 1.0
            if hidden_states.ndim == 2
            else hidden_states[:, 0] + 1.0
        )
        return (
            x,
            torch.zeros((n, k, d)),
            torch.ones((n, k, 1)),
            torch.eye(k).unsqueeze(0).expand(n, -1, -1),
            torch.full((n, k), 1.0 / k),
            None,
        )


def _make_dspark_vllm_config(
    *,
    num_speculative_tokens: int = 15,
    enable_confidence_head: bool = True,
    expert_dtype: str = "fp4",
    weight_block_size: list[int] | None = None,
) -> Any:
    hf_config = SimpleNamespace(
        hidden_size=16,
        hc_mult=2,
        hc_eps=1e-6,
        rms_norm_eps=1e-6,
        num_hidden_layers=4,
        dspark_target_layer_ids=[1, 2, 3],
        n_mtp_layers=2,
        index_topk=4,
        dspark_block_size=num_speculative_tokens + 1,
        vocab_size=32,
        draft_vocab_size=32,
        dspark_markov_rank=8,
        enable_confidence_head=enable_confidence_head,
        dspark_n_routed_experts=2,
        n_routed_experts=2,
        num_attention_heads=4,
        expert_dtype=expert_dtype,
    )
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod

    quant_config = (
        SimpleNamespace(
            weight_block_size=weight_block_size,
            online_quantization_config=None,
            get_quant_method=lambda layer, prefix: UnquantizedLinearMethod(),
        )
        if weight_block_size is not None
        else None
    )
    return SimpleNamespace(
        additional_config={},
        engram_config=None,
        speculative_config=SimpleNamespace(
            method="dspark",
            num_speculative_tokens=num_speculative_tokens,
            draft_model_config=SimpleNamespace(hf_config=hf_config),
        ),
        quant_config=quant_config,
        scheduler_config=SimpleNamespace(max_num_batched_tokens=64),
        model_config=SimpleNamespace(max_model_len=1024),
    )


def _patch_dspark_env(monkeypatch: pytest.MonkeyPatch):
    from vllm_torchtpu.models.deepseek_v41.experimental.v2 import dspark_sampling

    monkeypatch.setattr(dspark_sampling, "initialize_collapse", MagicMock)
    fake_cur_cfg = SimpleNamespace(
        additional_config={},
        engram_config=None,
        model_config=SimpleNamespace(
            max_logprobs=20, logits_processor_pattern=None, head_dtype=None
        ),
        kernel_config=SimpleNamespace(linear_backend="auto"),
        compilation_config=SimpleNamespace(
            custom_ops=["none"],
            enabled_custom_ops=set(),
            disabled_custom_ops=set(),
        ),
    )
    monkeypatch.setattr("vllm.config.vllm._current_vllm_config", fake_cur_cfg)
    monkeypatch.setattr(
        "vllm.distributed.parallel_state._TP",
        SimpleNamespace(
            world_size=1,
            rank_in_group=0,
            is_first_rank=True,
            is_last_rank=True,
            all_reduce=lambda x: x,
            gather=lambda x, dst=0, dim=-1: x,
        ),
    )
    monkeypatch.setattr(
        "vllm.model_executor.custom_op.get_cached_compilation_config",
        lambda: fake_cur_cfg.compilation_config,
    )
    monkeypatch.setattr(v2_dspark, "initialize_cache_ops", lambda: None)
    monkeypatch.setattr(v2_dspark, "initialize_delayed_mhc", lambda: None)
    monkeypatch.setattr(v2_dspark, "initialize_mhc_post", lambda: None)
    monkeypatch.setattr(v2_dspark, "initialize_paged_attention", lambda: None)
    monkeypatch.setattr(v2_dspark, "compact_rope_caches", lambda *a: None)
    monkeypatch.setattr(v2_dspark, "get_current_vllm_config", lambda: SimpleNamespace())
    monkeypatch.setattr(v2_dspark, "DeepseekV41DecoderLayer", _FakeDraftDecoderLayer)
    monkeypatch.setattr(
        v2_dspark,
        "pack_mix_weights",
        lambda layers: [
            setattr(
                layer,
                "hc_attn_fn",
                nn.Parameter(layer.hc_attn_fn.to(torch.bfloat16), requires_grad=False),
            )
            for layer in layers
        ],
    )
    monkeypatch.setattr(v2_dspark, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(v2_dspark, "get_tensor_model_parallel_rank", lambda: 0)


def test_dspark_deepseek_v41_for_causal_lm_forward_and_hooks(
    monkeypatch: pytest.MonkeyPatch,
):
    _patch_dspark_env(monkeypatch)
    vllm_cfg = _make_dspark_vllm_config()
    draft_lm = v2_dspark.DSparkDeepseekV41ForCausalLM(vllm_config=vllm_cfg)

    # Share embeddings & lm_head and initialize uninitialized linear weights
    draft_lm.model.embed_tokens = nn.Embedding(32, 16)
    draft_lm.lm_head = v2_dspark.ReplicatedLinear(16, 32, bias=False, return_bias=False)
    for p in draft_lm.parameters():
        if p.is_floating_point():
            p.data.normal_(0.0, 0.02)

    assert draft_lm.get_draft_attn_causal() == [False, False]
    assert len(draft_lm.get_draft_kv_cache_layer_names()) == 2
    assert len(draft_lm.model.layers) == 2
    for layer in draft_lm.model.layers:
        assert layer.attn.non_causal_multi_token_decode is True
        assert layer.attn.dspark_block_size == 16

    input_ids = torch.tensor([1, 2, 3, 4], dtype=torch.long)
    positions = torch.tensor([0, 1, 2, 3], dtype=torch.long)
    embeds = draft_lm.embed_input_ids(input_ids)
    assert embeds.shape == (4, 16)

    # Combine 3 target aux hidden states (4, 48) -> (4, 16)
    raw_aux = torch.randn(4, 48)
    combined = draft_lm.combine_hidden_states(raw_aux)
    assert combined.shape == (4, 16)

    # precompute_and_store_context_kv with raw (4, 48) and already-combined (4, 16)
    inserted_calls = []
    monkeypatch.setattr(
        v2_dspark,
        "_insert_context_kv",
        lambda attn, kv, pos, md: inserted_calls.append((kv.shape, md)),
    )
    main_x1 = draft_lm.precompute_and_store_context_kv(
        raw_aux, positions, metadata=None
    )
    assert main_x1.shape == (4, 16)
    assert len(inserted_calls) == 2
    assert inserted_calls[0][1] is None

    inserted_calls.clear()
    main_x2 = draft_lm.precompute_and_store_context_kv(
        combined, positions, metadata=["md0", "md1"]
    )
    assert torch.equal(main_x2, combined)
    assert [c[1] for c in inserted_calls] == ["md0", "md1"]

    # Forward both with inputs_embeds=None and inputs_embeds provided
    out_from_ids = draft_lm(input_ids, positions)
    out_from_embeds = draft_lm(input_ids, positions, inputs_embeds=embeds)
    assert out_from_ids.shape == (4, 16)
    assert torch.allclose(out_from_ids, out_from_embeds)

    # Logits, Markov head, and Confidence head
    logits = draft_lm.compute_draft_logits(out_from_ids)
    assert logits.shape == (4, 32)
    assert torch.equal(draft_lm.map_draft_to_target(input_ids), input_ids)

    m_embed = draft_lm.markov_embed(input_ids)
    assert m_embed.shape == (4, 8)
    m_bias = draft_lm.markov_bias(m_embed)
    assert m_bias.shape == (4, 32)
    conf = draft_lm.compute_confidence(out_from_ids, m_embed)
    assert conf.shape == (4,)
    assert torch.all((conf >= 0.0) & (conf <= 1.0))

    # process_weights_after_loading idempotency
    draft_lm.process_weights_after_loading()
    assert draft_lm.model.layers[0].hc_attn_fn.dtype == torch.bfloat16
    draft_lm.process_weights_after_loading()
    assert draft_lm.model.layers[0].hc_attn_fn.dtype == torch.bfloat16

    # Window size validation error when num_speculative_tokens + 1 > window_size
    bad_cfg = _make_dspark_vllm_config(num_speculative_tokens=600)
    with pytest.raises(ValueError, match="exceeds the DSV4.1 sliding window"):
        v2_dspark.DSparkDeepseekV41ForCausalLM(vllm_config=bad_cfg)


def test_dspark_load_weights(monkeypatch: pytest.MonkeyPatch):
    _patch_dspark_env(monkeypatch)
    vllm_cfg = _make_dspark_vllm_config(
        enable_confidence_head=True,
        expert_dtype="fp4",
        weight_block_size=[128, 128],
    )
    draft_lm = v2_dspark.DSparkDeepseekV41ForCausalLM(vllm_config=vllm_cfg)

    stacked_calls: list[tuple[str, int]] = []
    expert_calls: list[tuple[str, int, str]] = []

    def fake_stacked_loader(param, weight, shard_id):
        stacked_calls.append((str(shard_id), weight.numel()))

    def fake_expert_loader(
        param, weight, name_mapped, *, shard_id, expert_id, return_success=True
    ):
        expert_calls.append((name_mapped, expert_id, shard_id))
        return True

    layer0 = draft_lm.model.layers[0]
    layer0.attn.fused_wqa_wkv.weight.weight_loader = fake_stacked_loader  # type: ignore[attr-defined]
    layer0.ffn.shared_experts.gate_up_proj.weight_loader = fake_stacked_loader  # type: ignore[attr-defined]
    layer0.ffn.experts.w13_weight.weight_loader = fake_expert_loader  # type: ignore[attr-defined]
    layer0.ffn.experts.w13_weight_scale.weight_loader = fake_expert_loader  # type: ignore[attr-defined]
    draft_lm.model.main_proj.weight_scale_inv = nn.Parameter(
        torch.zeros(1), requires_grad=False
    )

    monkeypatch.setattr(
        v2_dspark.upstream.DeepseekV4Model,
        "_pad_shared_expert_weight",
        staticmethod(lambda qcfg, name, w: w),
    )
    monkeypatch.setattr(
        v2_dspark,
        "fused_moe_make_expert_params_mapping",
        lambda *a, **kw: [
            ("experts.w13_weight", "experts.0.w1.weight", 0, "w1"),
            ("experts.w13_weight_scale", "experts.0.w1.weight_scale", 0, "w1"),
        ],
    )

    weights = [
        ("model.layers.0.attn.wo.weight", torch.zeros(16, 16)),  # non-mtp skipped
        ("mtp.0.main_proj.scale", torch.ones(1)),  # linear .scale -> .weight_scale_inv
        ("mtp.0.main_norm.weight", torch.ones(16)),
        ("mtp.0.ffn.shared_experts.w2", torch.zeros(16, 16)),
        ("mtp.0.ffn.shared_experts.w1", torch.zeros(16, 16)),
        ("mtp.0.attn.wq_a.weight", torch.zeros(16, 16)),
        ("mtp.0.attn.attn_sink", torch.ones(4)),
        ("mtp.0.ffn.gate.bias_vl", torch.ones(4)),
        ("mtp.0.ffn.experts.0.w1.weight", torch.zeros(16, 16)),
        (
            "mtp.0.ffn.experts.0.w1.scale",
            torch.ones((2, 4), dtype=torch.float8_e8m0fnu),
        ),
    ]
    loaded = draft_lm.load_weights(weights)
    assert "model.main_proj.weight_scale_inv" in loaded
    assert "model.main_norm.weight" in loaded
    assert "model.layers.0.ffn.shared_experts.down_proj" in loaded
    assert "model.layers.0.ffn.shared_experts.gate_up_proj" in loaded
    assert "model.layers.0.attn.fused_wqa_wkv.weight" in loaded
    assert "model.layers.0.attn.attn_sink" in loaded
    assert "model.layers.0.ffn.gate.e_score_correction_bias" in loaded
    assert "model.layers.0.ffn.experts.w13_weight" in loaded
    assert "model.layers.0.ffn.experts.w13_weight_scale" in loaded
    assert draft_lm.model.confidence_head is None

    # Test use_native_mega_moe=True and confidence_head loaded
    vllm_cfg2 = _make_dspark_vllm_config(
        enable_confidence_head=True, expert_dtype="fp8"
    )
    draft_lm2 = v2_dspark.DSparkDeepseekV41ForCausalLM(vllm_config=vllm_cfg2)
    draft_lm2.model.layers[0].ffn.use_native_mega_moe = True
    monkeypatch.setattr(
        v2_dspark.upstream,
        "make_deepseek_v4_expert_params_mapping",
        lambda n: [
            ("experts.w13_weight_scale_inv", "experts.0.w1.weight_scale_inv", 0, "w1")
        ],
    )
    draft_lm2.model.layers[0].ffn.experts.w13_weight_scale_inv.weight_loader = (  # type: ignore[attr-defined]
        fake_expert_loader
    )
    loaded2 = draft_lm2.load_weights(
        [
            ("mtp.0.confidence_head.proj.weight", torch.zeros(1, 24)),
            ("mtp.0.ffn.experts.0.w1.scale", torch.ones(2, 4)),
        ]
    )
    assert "model.confidence_head.proj.weight" in loaded2
    assert "model.layers.0.ffn.experts.w13_weight_scale_inv" in loaded2
    assert draft_lm2.model.confidence_head is not None


def test_decode_sampler_uses_pallas_logits_head_when_enabled(
    monkeypatch, plan_features
):
    from vllm_torchtpu.models.deepseek_v41.experimental.v2 import dspark_sampling

    plan_features(TPU_DEEPSEEK_V41_DSPARK_PALLAS_LOGITS=True)
    model = v2_dspark.DSparkDeepseekV41ForCausalLM.__new__(
        v2_dspark.DSparkDeepseekV41ForCausalLM
    )
    nn.Module.__init__(model)
    weight = torch.empty((129280, 5120), dtype=torch.bfloat16, device="meta")
    model.lm_head = SimpleNamespace(weight=weight)
    embedding = torch.empty((129280, 256), dtype=torch.bfloat16, device="meta")
    normed = torch.empty((240, 5120), dtype=torch.bfloat16, device="meta")
    norm = MagicMock(return_value=normed)
    model.model = SimpleNamespace(
        norm=norm,
        markov_head=SimpleNamespace(
            markov_w1=SimpleNamespace(weight=embedding),
            markov_w2=SimpleNamespace(weight=torch.empty_like(embedding)),
        ),
    )
    compute_logits = MagicMock()
    monkeypatch.setattr(model, "compute_logits", compute_logits)
    logits = torch.empty((240, 129280), dtype=torch.bfloat16, device="meta")
    head = MagicMock(return_value=logits)
    monkeypatch.setattr(dspark_sampling, "initialize_logits_head", lambda: head)
    tokens = torch.zeros((48, 5), dtype=torch.int64)
    sample = MagicMock(return_value=tokens)
    monkeypatch.setattr(dspark_sampling, "initialize_samples", lambda: sample)
    sampler = model.prepare_tpu_draft_sampler(
        tp_size=1, block_size=5, sample_from_anchor=True
    )
    hidden = torch.arange(240, dtype=torch.bfloat16)[:, None].expand(240, 5120)
    assert sampler(hidden, torch.arange(240), 5) is tokens
    compute_logits.assert_not_called()
    torch.testing.assert_close(
        norm.call_args.args[0][:, 0],
        torch.arange(240, dtype=torch.bfloat16).view(48, 5).T.reshape(-1),
    )
    assert head.call_args.args[0] is normed and head.call_args.args[1] is weight
    assert sample.call_args.args[0] is logits


def test_decode_sampler_uses_standard_logits_without_copying_lm_weight(
    monkeypatch, plan_features
):
    from vllm_torchtpu.models.deepseek_v41.experimental.v2 import dspark_sampling

    # This test is about the XLA logits path; the Pallas head is on by default.
    plan_features(TPU_DEEPSEEK_V41_DSPARK_PALLAS_LOGITS=False)

    model = v2_dspark.DSparkDeepseekV41ForCausalLM.__new__(
        v2_dspark.DSparkDeepseekV41ForCausalLM
    )
    nn.Module.__init__(model)
    weight = torch.empty((129280, 5120), dtype=torch.bfloat16, device="meta")
    model.lm_head = SimpleNamespace(weight=weight)
    embedding = torch.empty((129280, 256), dtype=torch.bfloat16, device="meta")
    markov_weight = torch.empty_like(embedding)
    model.model = SimpleNamespace(
        markov_head=SimpleNamespace(
            markov_w1=SimpleNamespace(weight=embedding),
            markov_w2=SimpleNamespace(weight=markov_weight),
        )
    )
    logits = torch.empty((240, 129280), dtype=torch.bfloat16, device="meta")
    compute_logits = MagicMock(return_value=logits)
    monkeypatch.setattr(model, "compute_logits", compute_logits)
    tokens = torch.zeros((48, 5), dtype=torch.int64)
    sample = MagicMock(return_value=tokens)
    monkeypatch.setattr(dspark_sampling, "initialize_samples", lambda: sample)
    sampler = model.prepare_tpu_draft_sampler(
        tp_size=1, block_size=5, sample_from_anchor=True
    )
    assert sampler is not None
    assert model.lm_head.weight is weight
    # Preparation must not attach any persistent tensor representation.
    assert not any(isinstance(value, torch.Tensor) for value in vars(model).values())
    hidden = torch.arange(240, dtype=torch.bfloat16)[:, None].expand(240, 5120)
    input_ids = torch.arange(240)
    assert sampler(hidden, input_ids, 5) is tokens
    torch.testing.assert_close(
        compute_logits.call_args.args[0][:, 0],
        torch.arange(240, dtype=torch.bfloat16).view(48, 5).T.reshape(-1),
    )
    actual_logits, actual_embedding, actual_weight, anchors = sample.call_args.args
    assert actual_logits is logits
    assert actual_embedding is embedding
    assert actual_weight is markov_weight
    torch.testing.assert_close(anchors, input_ids[::5])
    assert sampler(hidden[:235], input_ids[:235], 5) is None
    assert compute_logits.call_count == 1
    compute_logits.return_value = logits.float()
    assert sampler(hidden, input_ids, 5) is None
    assert sample.call_count == 1


@pytest.mark.parametrize(
    "tp_size,block_size,anchor", [(2, 5, True), (1, 4, True), (1, 5, False)]
)
def test_decode_sampler_preserves_other_configurations(tp_size, block_size, anchor):
    model = v2_dspark.DSparkDeepseekV41ForCausalLM.__new__(
        v2_dspark.DSparkDeepseekV41ForCausalLM
    )
    nn.Module.__init__(model)
    assert (
        model.prepare_tpu_draft_sampler(
            tp_size=tp_size, block_size=block_size, sample_from_anchor=anchor
        )
        is None
    )
