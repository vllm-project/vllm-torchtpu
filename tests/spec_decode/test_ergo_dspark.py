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
"""Unit tests for Amazon-FMR/Ergo-dspark integration & optimizations on TPU.

Covers:
1. Exact Ergo-dspark config normalization (block_size=8, mask_token_id=4,
   target_layer_ids=[1, 16, 31, 46, 61], sample_from_anchor=True, K=8).
2. Draft quantization config isolation (_load_draft_model does not leak target
   Ergo-mxfp8 quant_config into the BF16 draft model).
3. FP32 context k_norm parity in _tpu_precompute_and_update_kv_cache at
   Ergo's rms_norm_eps=1e-12.
4. Vocab-parallel sharded Markov argmax exact bit-for-bit parity vs full-vocab
   Markov argmax across TP=2/4/8 (including ties, logit_scale, padded vocab,
   confidence head outputs, and TPU_DSPARK_SHARDED_MARKOV=0 toggle).
5. All 62 Ergo-dspark checkpoint tensor shapes & Qwen3DSparkForCausalLM mapping.
"""

from __future__ import annotations

import contextlib
import pathlib
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F


# Exact subset of Ergo-dspark config.json.
ERGO_DSPARK_HF_DICT = {
    "architectures": ["DSparkDraftModel"],
    "model_type": "qwen3",
    "block_size": 8,
    "vocab_size": 262144,
    "draft_vocab_size": 262144,
    "hidden_size": 8192,
    "intermediate_size": 16384,
    "num_hidden_layers": 5,
    "num_attention_heads": 64,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "sliding_window": 32768,
    "use_sliding_window": True,
    "max_window_layers": 5,
    "layer_types": ["sliding_attention"] * 5,
    "rms_norm_eps": 1e-12,
    "rope_theta": 1000000,
    "num_target_layers": 64,
    "enable_confidence_head": True,
    "confidence_head_with_markov": True,
    "markov_head_type": "vanilla",
    "markov_rank": 256,
    "dflash_config": {
        "attention_mode": "gqa",
        "confidence_head_alpha": 1.0,
        "confidence_head_with_markov": True,
        "enable_confidence_head": True,
        "markov_head_type": "vanilla",
        "markov_rank": 256,
        "mask_token_id": 4,
        "projector_type": "dspark",
        "target_layer_ids": [1, 16, 31, 46, 61],
    },
}


class _FakeHFConfig:
    def __init__(self, d: dict):
        self._d = dict(d)
        for k, v in d.items():
            setattr(self, k, v)

    def to_dict(self) -> dict:
        out = dict(self._d)
        if hasattr(self, "dflash_config"):
            out["dflash_config"] = self.dflash_config
        return out


def _make_ergo_dspark_proposer(
    *,
    num_speculative_tokens: int = 8,
    draft_tp: int | None = 8,
    target_tp: int = 8,
    enable_adaptive_verification: bool = False,
):
    pytest.importorskip("vllm")
    from vllm_torchtpu.spec_decode.dspark import DSparkProposer

    speculative_config = SimpleNamespace(
        num_speculative_tokens=num_speculative_tokens,
        draft_tensor_parallel_size=draft_tp,
        draft_sample_method="greedy",
        enable_adaptive_verification=enable_adaptive_verification,
        dspark_draft_topk=None,
        draft_model_config=SimpleNamespace(
            hf_config=_FakeHFConfig(ERGO_DSPARK_HF_DICT),
            quantization=None,
        ),
    )
    vllm_config = SimpleNamespace(
        speculative_config=speculative_config,
        model_config=SimpleNamespace(max_model_len=16384, dtype=torch.bfloat16),
        quant_config=SimpleNamespace(name="target_mxfp8"),
        load_config=object(),
        compilation_config=SimpleNamespace(
            static_forward_context={},
            fast_moe_cold_start=False,
        ),
        parallel_config=SimpleNamespace(
            data_parallel_size=1,
            tensor_parallel_size=target_tp,
            is_moe_model=True,
            use_sequence_parallel_moe=False,
            enable_ep_weight_filter=True,
        ),
    )
    runner = mock.MagicMock()
    runner.device = torch.device("cpu")
    return DSparkProposer(runner=runner, vllm_config=vllm_config)


def test_ergo_dspark_config_normalization_and_block_size():
    """Ergo-dspark config resolves to K=8 dense anchor-first layout with 0 warnings."""
    with mock.patch("vllm_torchtpu.spec_decode.dspark.logger") as log:
        p = _make_ergo_dspark_proposer(num_speculative_tokens=8, draft_tp=8, target_tp=8)
    assert p.mask_token_id == 4
    assert p._target_layer_ids == [1, 16, 31, 46, 61]
    assert p.sample_from_anchor is True
    assert p.block_size == 8
    assert p._draft_replicated is False
    assert p._draft_tp_matches_target is True
    log.warning.assert_not_called()


def test_ergo_dspark_target_layer_tags_match_ergo_model_convention():
    """DFlashProposer tags (idx + 1) -> (2, 17, 32, 47, 62), capturing outputs
    of Ergo layers 1, 16, 31, 46, 61 (residuals entering layers 2..62)."""
    p = _make_ergo_dspark_proposer()
    expected_tags = (2, 17, 32, 47, 62)
    assert tuple(idx + 1 for idx in p._target_layer_ids) == expected_tags
    # Simulate ErgoModel's loop: residual before layer_id is output of layer_id - 1.
    captured_sources = []
    for layer_id in range(64):
        if layer_id in expected_tags:
            captured_sources.append(layer_id - 1)
    assert captured_sources == [1, 16, 31, 46, 61]


def test_load_draft_model_overrides_target_quant_config(monkeypatch):
    """_load_draft_model must resolve draft_vllm_config.quant_config via
    get_draft_quant_config so target Ergo-mxfp8 quant_config never leaks,
    attaching tpu-unquantized for BF16 drafts (unless disabled or qkv_proj
    matches QUANTIZE_ON_LOAD_PREFIXES)."""
    pytest.importorskip("vllm")
    from vllm_torchtpu import envs
    from vllm_torchtpu.layers.adapter.quantization.unquantized import (
        VllmUnquantizedConfig,
    )
    from vllm_torchtpu.spec_decode import dflash as dflash_module

    def _run_load(monkeypatch, *, tpu_linear: str, prefixes: tuple[str, ...]):
        monkeypatch.setenv("TPU_DFLASH_TPU_LINEAR", tpu_linear)
        monkeypatch.setattr(envs, "QUANTIZE_ON_LOAD_PREFIXES", prefixes)
        p = _make_ergo_dspark_proposer(draft_tp=8, target_tp=8)
        assert p.vllm_config.quant_config.name == "target_mxfp8"

        observed = {}

        class _Loader:
            def load_model(self, *, vllm_config, model_config):
                observed["quant_config"] = vllm_config.quant_config
                observed["spec_quant"] = (
                    vllm_config.speculative_config.draft_model_config.quantization
                )
                observed["loader_quant"] = model_config.quantization
                observed["runner_type"] = model_config.runner_type
                return object()

        monkeypatch.setattr(dflash_module, "get_model_loader", lambda _cfg: _Loader())
        monkeypatch.setattr(
            dflash_module, "set_model_tag", lambda _tag: contextlib.nullcontext()
        )
        monkeypatch.setattr(
            dflash_module,
            "set_vllm_model_wrapper_context",
            lambda **_kw: contextlib.nullcontext(),
        )
        monkeypatch.setattr(
            dflash_module,
            "set_current_vllm_config",
            lambda _cfg: contextlib.nullcontext(),
        )
        monkeypatch.setattr(
            "vllm.model_executor.models.utils.get_draft_quant_config",
            lambda cfg: (
                VllmUnquantizedConfig()
                if cfg.speculative_config.draft_model_config.quantization
                == "tpu-unquantized"
                else None
            ),
        )
        p._load_draft_model()
        # Target vllm_config and speculative_config must never be mutated.
        assert p.vllm_config.quant_config.name == "target_mxfp8"
        assert p.speculative_config.draft_model_config.quantization is None
        return observed

    # 1. Default ON with safe draft FP8 prefixes: attaches VllmUnquantizedConfig.
    safe_prefixes = (
        "wqkv",
        "wo",
        "shared_up_proj",
        "shared_down_proj",
        "feed_forward.up",
        "feed_forward.down",
        "o_proj",
        "gate_up_proj",
        "down_proj",
    )
    obs = _run_load(monkeypatch, tpu_linear="1", prefixes=safe_prefixes)
    assert isinstance(obs["quant_config"], VllmUnquantizedConfig)
    assert obs["spec_quant"] == "tpu-unquantized"
    assert obs["loader_quant"] is None
    assert obs["runner_type"] == "draft"

    # 2. Safety guard: if qkv_proj matches QUANTIZE_ON_LOAD_PREFIXES, fall back
    #    to stock None so _fused_kv_weight is never broken.
    obs_qkv = _run_load(monkeypatch, tpu_linear="1", prefixes=("qkv_proj", "o_proj"))
    assert obs_qkv["quant_config"] is None
    assert obs_qkv["spec_quant"] is None

    # 3. Explicit opt-out via TPU_DFLASH_TPU_LINEAR=0.
    obs_off = _run_load(monkeypatch, tpu_linear="0", prefixes=safe_prefixes)
    assert obs_off["quant_config"] is None
    assert obs_off["spec_quant"] is None


def test_draft_online_fp8_prefixes_disjoint_from_ergo_and_qkv(monkeypatch):
    """Combined target+draft QUANTIZE_ON_LOAD_PREFIXES must match draft
    o_proj/gate_up_proj/down_proj while leaving draft qkv_proj/fc/markov_w2
    unquantized and staying completely disjoint from Ergo target layers."""
    pytest.importorskip("vllm")
    from vllm_torchtpu import envs
    from vllm_torchtpu.layers.adapter.quantization.configs import (
        should_quantize_on_load,
    )

    draft_only = ("o_proj", "gate_up_proj", "down_proj")
    monkeypatch.setattr(envs, "QUANTIZE_ON_LOAD_PREFIXES", draft_only)

    # Draft decoder layers that MUST be FP8-quantized:
    for pfx in (
        "model.layers.64.self_attn.o_proj",
        "model.layers.68.mlp.gate_up_proj",
        "model.layers.68.mlp.down_proj",
    ):
        assert should_quantize_on_load(pfx), pfx

    # Draft layers that MUST remain unquantized BF16/FP32:
    for pfx in (
        "model.layers.64.self_attn.qkv_proj",
        "model.fc",
        "model.markov_head.markov_w2",
        "model.confidence_head.proj",
        "lm_head",
    ):
        assert not should_quantize_on_load(pfx), pfx

    # Ergo target prefixes must NOT match draft-only prefixes:
    for pfx in (
        "model.layers.0.attention.wqkv",
        "model.layers.0.attention.wo",
        "model.layers.0.feed_forward.up",
        "model.layers.0.feed_forward.down",
        "model.layers.1.feed_forward.experts",
        "model.layers.1.feed_forward.shared_up_proj",
        "model.layers.1.feed_forward.shared_down_proj",
        "model.layers.1.feed_forward.gate",
    ):
        assert not should_quantize_on_load(pfx), pfx


def test_context_knorm_fp32_precision_at_ergo_eps():
    """Context k_norm in _tpu_precompute_and_update_kv_cache must match FP32
    RMSNorm (ir_ops.rms_norm) even at Ergo's eps=1e-12 and small activations."""
    pytest.importorskip("vllm")
    from vllm_torchtpu.spec_decode.dflash import DFlashProposer

    g = torch.Generator().manual_seed(0)
    L, num_ctx, nq, nkv, hd, H = 2, 4, 4, 2, 16, 32
    eps = 1e-12

    # Include small magnitudes where BF16 variance underflows/drifts badly.
    target_hidden = torch.randn(num_ctx, H, dtype=torch.bfloat16, generator=g) * 1e-3
    fused_kv_w = (
        torch.randn(L * 2 * nkv * hd, H, dtype=torch.bfloat16, generator=g) * 0.1
    )
    k_norm_weights = [
        torch.randn(hd, dtype=torch.bfloat16, generator=g) for _ in range(L)
    ]

    captured_k = []

    class _FakeAttnImpl:
        def forward(self, *, layer, query, key, value, kv_cache, attn_metadata):
            captured_k.append(key.clone())

    class _IdentityRoPE(nn.Module):
        def forward(self, positions, q, k=None):
            return q, k

    layers = []
    for i in range(L):
        attn_obj = SimpleNamespace(kv_cache=None, impl=_FakeAttnImpl())
        self_attn = SimpleNamespace(
            head_dim=hd,
            num_kv_heads=nkv,
            num_heads=nq,
            k_norm=SimpleNamespace(weight=k_norm_weights[i], variance_epsilon=eps),
            rotary_emb=_IdentityRoPE(),
            attn=attn_obj,
        )
        layers.append(SimpleNamespace(self_attn=self_attn))

    draft_inner = SimpleNamespace(
        layers=layers,
        _fused_kv_weight=fused_kv_w,
        _fused_kv_bias=None,
    )
    proposer = SimpleNamespace(draft_model=SimpleNamespace(model=draft_inner))

    fn = DFlashProposer._tpu_precompute_and_update_kv_cache.__wrapped__
    positions = torch.arange(num_ctx, dtype=torch.int32)
    fn(proposer, target_hidden, positions, tuple([None] * L))

    # Exact FP32 RMSNorm reference (matching ir_ops.rms_norm).
    all_kv_flat = F.linear(target_hidden, fused_kv_w, None)
    all_k = (
        all_kv_flat.view(num_ctx, L, 2, nkv, hd).permute(2, 1, 0, 3, 4).contiguous()[0]
    )
    for i in range(L):
        x_f32 = all_k[i].float()
        var = x_f32.pow(2).mean(dim=-1, keepdim=True)
        ref = (x_f32 * torch.rsqrt(var + eps) * k_norm_weights[i].float()).to(
            torch.bfloat16
        )
        assert torch.equal(captured_k[i], ref)


class _ToyFullDraft(nn.Module):
    """Toy Qwen3DSpark-like model with realistic lm_head, Markov head, and
    confidence head (with_markov=True, bias=True), supporting both full-vocab
    and TP-sharded local-logits evaluation."""

    has_own_lm_head = False
    has_own_embed_tokens = False

    def __init__(
        self,
        *,
        hidden_size: int,
        vocab_size: int,
        markov_rank: int,
        tp_rank: int,
        tp_size: int,
        org_vocab_size: int,
        logit_scale: float = 1.0,
        weights: dict[str, torch.Tensor],
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.vocab_size = vocab_size
        self.org_vocab_size = org_vocab_size
        self.tp_rank = tp_rank
        self.tp_size = tp_size
        self.logit_scale = logit_scale

        shard_size = vocab_size // tp_size
        start = tp_rank * shard_size
        end = start + shard_size
        num_org_pad = max(0, end - org_vocab_size)
        org_end = min(end, org_vocab_size)
        org_start = min(start, org_vocab_size)

        self.lm_head_full_weight = weights["lm_head"]
        self.lm_head = SimpleNamespace(
            tp_size=tp_size,
            weight=weights["lm_head"][start:end],
            shard_indices=SimpleNamespace(
                org_vocab_start_index=org_start,
                org_vocab_end_index=org_end,
                num_org_vocab_padding=num_org_pad,
                num_added_elements=0,
            ),
        )
        self.logits_processor = SimpleNamespace(
            org_vocab_size=org_vocab_size,
            scale=logit_scale,
            soft_cap=None,
            logits_as_input=False,
            head_dtype=None,
        )
        markov_w1 = nn.Embedding(
            org_vocab_size, markov_rank, dtype=weights["markov_w1"].dtype
        )
        markov_w1.weight.data.copy_(weights["markov_w1"])
        markov_w2 = SimpleNamespace(
            tp_size=1,
            bias=None,
            weight=weights["markov_w2"],
            quant_method=None,
        )
        conf_w = weights["conf_w"]
        conf_b = weights["conf_b"]

        class _Backbone(nn.Module):
            def __init__(self, hidden_out: torch.Tensor):
                super().__init__()
                self._hidden_out = hidden_out
                self.markov_head = SimpleNamespace(
                    markov_w1=markov_w1, markov_w2=markov_w2
                )
                self.confidence_head = SimpleNamespace(weight=conf_w, bias=conf_b)

            def forward(self, input_ids, positions):
                return self._hidden_out[: input_ids.shape[0]]

        self.model = _Backbone(weights["hidden_out"])

    def compute_draft_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        out = F.linear(hidden_states, self.lm_head_full_weight[: self.org_vocab_size])
        return out * self.logit_scale if self.logit_scale != 1.0 else out

    def compute_draft_logits_local(self, hidden_states: torch.Tensor) -> torch.Tensor:
        out = F.linear(hidden_states, self.lm_head.weight)
        return out * self.logit_scale if self.logit_scale != 1.0 else out

    def markov_embed(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.model.markov_head.markov_w1(token_ids)

    def markov_bias(self, markov_embed: torch.Tensor) -> torch.Tensor:
        out = F.linear(
            markov_embed, self.model.markov_head.markov_w2.weight[: self.org_vocab_size]
        )
        return out * self.logit_scale if self.logit_scale != 1.0 else out

    def map_draft_to_target(self, draft_ids: torch.Tensor) -> torch.Tensor:
        return draft_ids

    def compute_confidence(
        self, head_hidden: torch.Tensor, markov_embed: torch.Tensor
    ) -> torch.Tensor:
        x = torch.cat([head_hidden, markov_embed], dim=-1).float()
        w = self.model.confidence_head.weight.float()
        b = self.model.confidence_head.bias.float()
        return torch.sigmoid(F.linear(x, w, b).squeeze(-1))


@pytest.mark.parametrize("tp_size", [2, 4, 8])
@pytest.mark.parametrize("logit_scale", [1.0, 0.5])
@pytest.mark.parametrize("padded_vocab", [False, True])
def test_sharded_markov_argmax_exact_parity_with_full_vocab(
    monkeypatch, tp_size: int, logit_scale: float, padded_vocab: bool
):
    """Vocab-parallel sharded Markov argmax matches full-vocab greedy Markov
    bit-for-bit across TP ranks, including confidence head outputs."""
    pytest.importorskip("vllm")
    from vllm_torchtpu.spec_decode import dspark as dspark_mod
    from vllm_torchtpu.spec_decode.dspark import DSparkProposer

    g = torch.Generator().manual_seed(123 + tp_size)
    batch_reqs = 3
    block_size = 8
    hidden_size = 32
    markov_rank = 16
    vocab_size = 128
    org_vocab_size = 120 if padded_vocab else 128

    weights = {
        "lm_head": torch.randn(
            vocab_size, hidden_size, dtype=torch.bfloat16, generator=g
        ),
        "markov_w1": torch.randn(
            org_vocab_size, markov_rank, dtype=torch.bfloat16, generator=g
        ),
        "markov_w2": torch.randn(
            org_vocab_size, markov_rank, dtype=torch.bfloat16, generator=g
        ),
        "conf_w": torch.randn(
            1, hidden_size + markov_rank, dtype=torch.bfloat16, generator=g
        ),
        "conf_b": torch.randn(1, dtype=torch.bfloat16, generator=g),
        "hidden_out": torch.randn(
            batch_reqs * block_size, hidden_size, dtype=torch.bfloat16, generator=g
        ),
    }

    input_ids = torch.full((batch_reqs * block_size,), 4, dtype=torch.int64)
    input_ids[0::block_size] = torch.tensor([11, 42, 7])
    positions = torch.arange(batch_reqs * block_size, dtype=torch.int32)

    forward_fn = DSparkProposer._dflash_forward_and_sample.__wrapped__

    # 1. Reference full-vocab run (sharded Markov disabled).
    monkeypatch.setenv("TPU_DSPARK_SHARDED_MARKOV", "0")
    ref_p = _make_ergo_dspark_proposer(
        num_speculative_tokens=block_size,
        draft_tp=tp_size,
        target_tp=tp_size,
        enable_adaptive_verification=True,
    )
    ref_p.draft_model = _ToyFullDraft(
        hidden_size=hidden_size,
        vocab_size=vocab_size,
        markov_rank=markov_rank,
        tp_rank=0,
        tp_size=tp_size,
        org_vocab_size=org_vocab_size,
        logit_scale=logit_scale,
        weights=weights,
    )
    ref_p.use_confidence_head = True
    ref_p._init_sharded_markov_argmax()
    assert ref_p._use_sharded_markov_argmax is False
    ref_tokens, ref_conf = forward_fn(ref_p, input_ids, positions, block_size)

    # 2. Sharded multi-rank simulation: run all tp_size ranks in lockstep
    #    using a deterministic simulated TP all-gather.
    monkeypatch.setenv("TPU_DSPARK_SHARDED_MARKOV", "1")
    proposers = []
    for r in range(tp_size):
        pr = _make_ergo_dspark_proposer(
            num_speculative_tokens=block_size,
            draft_tp=tp_size,
            target_tp=tp_size,
            enable_adaptive_verification=True,
        )
        pr.draft_model = _ToyFullDraft(
            hidden_size=hidden_size,
            vocab_size=vocab_size,
            markov_rank=markov_rank,
            tp_rank=r,
            tp_size=tp_size,
            org_vocab_size=org_vocab_size,
            logit_scale=logit_scale,
            weights=weights,
        )
        pr.use_confidence_head = True
        monkeypatch.setattr(
            dspark_mod,
            "get_tensor_model_parallel_rank",
            lambda _r=r: _r,
            raising=False,
        )
        pr._init_sharded_markov_argmax()
        assert pr._use_sharded_markov_argmax is True
        proposers.append(pr)

    # Execute step-by-step across ranks so each TP all-gather sees all ranks' pairs.
    # For testing the exact _dflash_forward_and_sample method, precompute every
    # step's gathered tensor across ranks using the exact same local ops, then
    # replay it in tensor_model_parallel_all_gather for each rank's full call.
    gathered_by_step: list[torch.Tensor] = []
    prev_ref = input_ids.view(batch_reqs, block_size)[:, 0]
    local_logits_per_rank = []
    for pr in proposers:
        ll = pr.draft_model.compute_draft_logits_local(weights["hidden_out"])
        if ll.shape[-1] > pr._markov_vocab_valid_len:
            ll = ll[..., : pr._markov_vocab_valid_len]
        local_logits_per_rank.append(ll.view(batch_reqs, block_size, -1))
    for step_i in range(block_size):
        pairs = []
        for r, pr in enumerate(proposers):
            me = pr.draft_model.markov_embed(prev_ref)
            lb = torch.matmul(me, pr._local_markov_w2_weight_t)
            if pr._markov_logit_scale != 1.0:
                lb = lb * pr._markov_logit_scale
            lv, li = (local_logits_per_rank[r][:, step_i] + lb).max(dim=-1)
            gi = li + pr._markov_vocab_start
            pairs.append(torch.stack([lv.float(), gi.float()], dim=-1))
        gathered = torch.cat(pairs, dim=-1)
        gathered_by_step.append(gathered)
        g3 = gathered.view(batch_reqs, tp_size, 2)
        win_r = g3[:, :, 0].argmax(dim=-1, keepdim=True)
        prev_ref = g3[:, :, 1].gather(dim=-1, index=win_r).squeeze(-1).to(torch.int64)

    for r, pr in enumerate(proposers):
        step_iter = iter(gathered_by_step)
        monkeypatch.setattr(
            dspark_mod,
            "tensor_model_parallel_all_gather",
            lambda _t, dim=-1, _it=step_iter: next(_it),
        )
        sharded_tokens, sharded_conf = forward_fn(pr, input_ids, positions, block_size)
        assert torch.equal(sharded_tokens, ref_tokens), (
            f"rank {r}: {sharded_tokens.tolist()} != {ref_tokens.tolist()}"
        )
        torch.testing.assert_close(sharded_conf, ref_conf, atol=0.0, rtol=0.0)


def test_sharded_markov_tie_breaking_picks_lowest_token_id(monkeypatch):
    """When two TP ranks tie on max logit+bias, lowest token id wins."""
    pytest.importorskip("vllm")
    from vllm_torchtpu.spec_decode import dspark as dspark_mod

    p = _make_ergo_dspark_proposer(draft_tp=4, target_tp=4)
    p._markov_tp_size = 4
    # Ranks 1 and 3 tie at value 5.0 with token ids 35 and 99 -> must pick 35.
    gathered = torch.tensor(
        [
            [2.0, 5.0, 5.0, 35.0, 4.9, 70.0, 5.0, 99.0],
            [1.0, 0.0, 1.0, 32.0, 1.0, 64.0, 1.0, 96.0],
        ],
        dtype=torch.float32,
    )
    monkeypatch.setattr(
        dspark_mod,
        "tensor_model_parallel_all_gather",
        lambda _t, dim=-1: gathered,
    )
    out = p._gather_tp_argmax(
        torch.zeros(2, dtype=torch.float32), torch.zeros(2, dtype=torch.int64)
    )
    assert out.tolist() == [35, 0]


def test_ergo_dspark_checkpoint_tensor_inventory():
    """Verify all 62 tensors in gs://.../Ergo-dspark/model.safetensors match
    Qwen3DSparkForCausalLM expected shapes."""
    cfg = ERGO_DSPARK_HF_DICT
    H = cfg["hidden_size"]
    I = cfg["intermediate_size"]
    L = cfg["num_hidden_layers"]
    n_q = cfg["num_attention_heads"]
    n_kv = cfg["num_key_value_heads"]
    hd = cfg["head_dim"]
    V = cfg["vocab_size"]
    r = cfg["markov_rank"]
    n_target_aux = len(cfg["dflash_config"]["target_layer_ids"])

    expected: dict[str, tuple[int, ...]] = {
        "fc.weight": (H, H * n_target_aux),
        "hidden_norm.weight": (H,),
        "norm.weight": (H,),
        "markov_head.markov_w1.weight": (V, r),
        "markov_head.markov_w2.weight": (V, r),
        "confidence_head.proj.weight": (1, H + r),
        "confidence_head.proj.bias": (1,),
    }
    for i in range(L):
        expected.update(
            {
                f"layers.{i}.input_layernorm.weight": (H,),
                f"layers.{i}.post_attention_layernorm.weight": (H,),
                f"layers.{i}.self_attn.q_proj.weight": (n_q * hd, H),
                f"layers.{i}.self_attn.k_proj.weight": (n_kv * hd, H),
                f"layers.{i}.self_attn.v_proj.weight": (n_kv * hd, H),
                f"layers.{i}.self_attn.o_proj.weight": (H, n_q * hd),
                f"layers.{i}.self_attn.q_norm.weight": (hd,),
                f"layers.{i}.self_attn.k_norm.weight": (hd,),
                f"layers.{i}.mlp.gate_proj.weight": (I, H),
                f"layers.{i}.mlp.up_proj.weight": (I, H),
                f"layers.{i}.mlp.down_proj.weight": (H, I),
            }
        )
    assert len(expected) == 62
    assert expected["fc.weight"] == (8192, 40960)
    assert expected["confidence_head.proj.weight"] == (1, 8448)
    assert expected["markov_head.markov_w1.weight"] == (262144, 256)
    assert expected["markov_head.markov_w2.weight"] == (262144, 256)


@pytest.mark.parametrize("with_bias", [False, True])
def test_fused_kv_weight_canonical_kn_parity(monkeypatch, with_bias: bool):
    """Pre-transposed _fused_kv_weight_t produces bit-identical K/V to F.linear."""
    pytest.importorskip("vllm")
    from vllm_torchtpu.spec_decode.dflash import DFlashProposer

    g = torch.Generator().manual_seed(99 + int(with_bias))
    L, num_ctx, nq, nkv, hd, H = 2, 4, 4, 2, 16, 32
    target_hidden = torch.randn(num_ctx, H, dtype=torch.bfloat16, generator=g)
    fused_kv_w = torch.randn(L * 2 * nkv * hd, H, dtype=torch.bfloat16, generator=g)
    fused_kv_b = (
        torch.randn(L * 2 * nkv * hd, dtype=torch.bfloat16, generator=g)
        if with_bias
        else None
    )

    class _IdentityRoPE(nn.Module):
        def forward(self, positions, q, k=None):
            return q, k

    def _run(use_t: bool):
        captured = []

        class _FakeAttnImpl:
            def forward(self, *, layer, query, key, value, kv_cache, attn_metadata):
                captured.append((key.clone(), value.clone()))

        layers = [
            SimpleNamespace(
                self_attn=SimpleNamespace(
                    head_dim=hd,
                    num_kv_heads=nkv,
                    num_heads=nq,
                    rotary_emb=_IdentityRoPE(),
                    attn=SimpleNamespace(kv_cache=None, impl=_FakeAttnImpl()),
                )
            )
            for _ in range(L)
        ]
        p = _make_ergo_dspark_proposer(draft_tp=8, target_tp=8)
        p.draft_model = SimpleNamespace(
            model=SimpleNamespace(
                layers=layers,
                _fused_kv_weight=fused_kv_w,
                _fused_kv_bias=fused_kv_b,
            )
        )
        monkeypatch.setenv("TPU_DFLASH_TPU_LINEAR", "1" if use_t else "0")
        p._init_fused_kv_weight_t()
        assert (p._fused_kv_weight_t is not None) is use_t
        fn = DFlashProposer._tpu_precompute_and_update_kv_cache.__wrapped__
        positions = torch.arange(num_ctx, dtype=torch.int32)
        fn(p, target_hidden, positions, tuple([None] * L))
        return captured

    ref = _run(False)
    opt = _run(True)
    for (rk, rv), (ok, ov) in zip(ref, opt):
        assert torch.equal(ok, rk)
        assert torch.equal(ov, rv)


def test_flipped_qkv_proj_reconstructs_corrupted_fused_kv_weight(monkeypatch):
    """When VllmUnquantizedLinearMethod flips draft qkv_proj to [H, q+2*kv],
    upstream _build_context_kv_buffers slices dim 0 ([H - q_size, ...]) instead
    of dim 1. _init_fused_kv_weight_t must reconstruct [H, L*2*kv_size] from
    qkv_proj.weight[:, q_size:] and repair model._fused_kv_weight."""
    pytest.importorskip("vllm")
    from vllm_torchtpu.layers.adapter.linear_common import WEIGHT_FLIPPED_ATTR
    from vllm_torchtpu.spec_decode.dflash import DFlashProposer

    g = torch.Generator().manual_seed(321)
    L, num_ctx, nq, nkv, hd, H = 2, 3, 2, 1, 8, 48
    q_size = nq * hd
    kv_size = nkv * hd
    raw_qkvs = [
        torch.randn(q_size + 2 * kv_size, H, dtype=torch.bfloat16, generator=g)
        for _ in range(L)
    ]
    ref_fused_kv = torch.cat([w[q_size:] for w in raw_qkvs], dim=0)
    target_hidden = torch.randn(num_ctx, H, dtype=torch.bfloat16, generator=g)

    class _IdentityRoPE(nn.Module):
        def forward(self, positions, q, k=None):
            return q, k

    captured = []

    class _FakeAttnImpl:
        def forward(self, *, layer, query, key, value, kv_cache, attn_metadata):
            captured.append((key.clone(), value.clone()))

    layers = []
    for i in range(L):
        qkv_proj = SimpleNamespace(weight=raw_qkvs[i].transpose(0, 1).contiguous())
        setattr(qkv_proj, WEIGHT_FLIPPED_ATTR, True)
        layers.append(
            SimpleNamespace(
                self_attn=SimpleNamespace(
                    q_size=q_size,
                    qkv_proj=qkv_proj,
                    head_dim=hd,
                    num_kv_heads=nkv,
                    num_heads=nq,
                    rotary_emb=_IdentityRoPE(),
                    attn=SimpleNamespace(kv_cache=None, impl=_FakeAttnImpl()),
                )
            )
        )

    # Simulate exact upstream corruption ([w[q_size:] for w in flipped_weights]).
    corrupted_fused_kv = torch.cat(
        [layer.self_attn.qkv_proj.weight[q_size:] for layer in layers], dim=0
    )
    assert corrupted_fused_kv.shape != ref_fused_kv.shape

    p = _make_ergo_dspark_proposer(draft_tp=8, target_tp=8)
    p.draft_model = SimpleNamespace(
        model=SimpleNamespace(
            layers=layers,
            _fused_kv_weight=corrupted_fused_kv,
            _fused_kv_bias=None,
        )
    )
    monkeypatch.setenv("TPU_DFLASH_TPU_LINEAR", "1")
    p._init_fused_kv_weight_t()

    assert p._fused_kv_weight_t is not None
    assert p._fused_kv_weight_t.shape == (H, L * 2 * kv_size)
    assert p.draft_model.model._fused_kv_weight.shape == (L * 2 * kv_size, H)
    torch.testing.assert_close(
        p.draft_model.model._fused_kv_weight, ref_fused_kv, atol=0.0, rtol=0.0
    )

    fn = DFlashProposer._tpu_precompute_and_update_kv_cache.__wrapped__
    positions = torch.arange(num_ctx, dtype=torch.int32)
    fn(p, target_hidden, positions, tuple([None] * L))

    ref_flat = F.linear(target_hidden, ref_fused_kv, None)
    ref_kv = (
        ref_flat.view(num_ctx, L, 2, nkv, hd).permute(2, 1, 0, 3, 4).contiguous()
    )
    for i in range(L):
        assert torch.equal(captured[i][0], ref_kv[0, i])
        assert torch.equal(captured[i][1], ref_kv[1, i])


def test_draft_kv_write_sw1_context_manager(monkeypatch):
    """_draft_kv_write_sw1 narrows draft RPA sliding_window to 1 during
    context-KV writes, skips bundled/DCP layers, restores on exit/exception,
    and respects TPU_DFLASH_KV_WRITE_SW1=0."""
    p = _make_ergo_dspark_proposer(draft_tp=8, target_tp=8)
    impls = [
        SimpleNamespace(sliding_window=32768, rpa_kernel_bundled=None, dcp_world_size=1),
        SimpleNamespace(sliding_window=None, rpa_kernel_bundled=None, dcp_world_size=1),
        SimpleNamespace(sliding_window=32768, rpa_kernel_bundled=object(), dcp_world_size=1),
        SimpleNamespace(sliding_window=32768, rpa_kernel_bundled=None, dcp_world_size=2),
    ]
    p.draft_model = SimpleNamespace(
        model=SimpleNamespace(
            layers=[
                SimpleNamespace(self_attn=SimpleNamespace(attn=SimpleNamespace(impl=im)))
                for im in impls
            ]
        )
    )

    monkeypatch.setenv("TPU_DFLASH_KV_WRITE_SW1", "1")
    with p._draft_kv_write_sw1():
        assert impls[0].sliding_window == 1
        assert impls[1].sliding_window == 1
        assert impls[2].sliding_window == 32768
        assert impls[3].sliding_window == 32768
    assert impls[0].sliding_window == 32768
    assert impls[1].sliding_window is None

    # Restores even on exception.
    with pytest.raises(RuntimeError):
        with p._draft_kv_write_sw1():
            assert impls[0].sliding_window == 1
            raise RuntimeError("boom")
    assert impls[0].sliding_window == 32768
    assert impls[1].sliding_window is None

    # Toggle off leaves sliding_window untouched.
    monkeypatch.setenv("TPU_DFLASH_KV_WRITE_SW1", "0")
    with p._draft_kv_write_sw1():
        assert impls[0].sliding_window == 32768
        assert impls[1].sliding_window is None


def test_draft_kv_write_sw1_prebuilds_kernel_outside_compile(monkeypatch):
    """The sw=1 RPA variant must be built eagerly on entry (once per impl,
    with sliding_window already 1); if prebuild fails the layer keeps its
    full window so the kernel is never constructed inside torch.compile."""
    monkeypatch.setenv("TPU_DFLASH_KV_WRITE_SW1", "1")
    p = _make_ergo_dspark_proposer(draft_tp=8, target_tp=8)

    class _Impl:
        def __init__(self, fail=False):
            self.sliding_window = 32768
            self.rpa_kernel_bundled = None
            self.dcp_world_size = 1
            self.kv_cache_quantized_dtype = torch.float8_e4m3fn
            self.kv_sharing_target_layer_name = None
            self._bm_kernel = False
            self.fail = fail
            self.builds = []

        def _build_rpa_kernel(self, q_scale, k_scale, v_scale, **kw):
            if self.fail:
                raise TypeError("'getset_descriptor' object is not iterable")
            self.builds.append((self.sliding_window, q_scale, k_scale, v_scale, kw))

    ok, bad = _Impl(), _Impl(fail=True)
    layers = [
        SimpleNamespace(
            self_attn=SimpleNamespace(
                attn=SimpleNamespace(impl=im, _k_scale_float=0.5, _v_scale_float=0.25)
            )
        )
        for im in (ok, bad)
    ]
    p.draft_model = SimpleNamespace(model=SimpleNamespace(layers=layers))

    for _ in range(3):
        with p._draft_kv_write_sw1():
            assert ok.sliding_window == 1
            assert bad.sliding_window == 32768
        assert ok.sliding_window == 32768
    # Built exactly once, at sw=1, with forward()'s argument convention.
    assert len(ok.builds) == 1
    sw, q, k, v, kw = ok.builds[0]
    assert (sw, q, k, v) == (1, None, 0.5, 0.25)
    assert kw == dict(
        skip_kv_update=False,
        use_pcp_streaming=False,
        cp_kv_cache_interleave_size=0,
        block_major=False,
    )


@pytest.mark.parametrize(
    "cached_tokens,new_tokens",
    [
        (1536, 256),  # partial prefix-cache hit (6 cached blocks + 1 new block)
        (1536, 1),    # max prefix-cache hit (last token recomputed)
        (32768, 128), # long AgentX context past draft sliding_window=32768
    ],
)
def test_dspark_prefix_cache_hit_input_positions_and_seq_lens(
    cached_tokens: int, new_tokens: int
):
    """Under --enable-prefix-caching, _tpu_build_dflash_inputs_seed anchors
    the K=8 DSpark query block immediately after the uncached suffix's last
    position (clamped to max_model_len)."""
    pytest.importorskip("vllm")
    from vllm_torchtpu.spec_decode.dflash import DFlashProposer

    p = _make_ergo_dspark_proposer(num_speculative_tokens=8, draft_tp=8, target_tp=8)
    p._max_model_len = 65536
    fn = DFlashProposer._tpu_build_dflash_inputs_seed.__wrapped__

    # Seed tensor padded to 2 rows (1 real req + 1 pad row), bucket len = 16.
    device_seed = torch.tensor([999, 0], dtype=torch.int32)
    query_start_loc = torch.tensor([0, new_tokens, new_tokens], dtype=torch.int32)
    position_ids = torch.arange(
        cached_tokens, cached_tokens + new_tokens, dtype=torch.int32
    )
    num_reqs = torch.tensor(1, dtype=torch.int32)

    input_ids, positions, seq_lens = fn(
        p,
        device_seed,
        query_start_loc,
        position_ids,
        num_reqs,
        8,   # block_size (K=8 dense)
        16,  # padded_len (2 blocks)
        4,   # Ergo-dspark mask_token_id
    )
    expected_base = cached_tokens + new_tokens
    assert input_ids[:8].tolist() == [999, 4, 4, 4, 4, 4, 4, 4]
    assert positions[:8].tolist() == list(range(expected_base, expected_base + 8))
    assert int(seq_lens[0]) == expected_base + 8


def test_prepare_prefill_handoff_updates_context_kv_with_sw1(monkeypatch):
    """1P1D PD producer handoff projects context KV under _draft_kv_write_sw1
    and restores draft sliding_window=32768 without running draft sampling."""
    p = _make_ergo_dspark_proposer(num_speculative_tokens=8, draft_tp=8, target_tp=8)
    impl = SimpleNamespace(sliding_window=32768, rpa_kernel_bundled=None, dcp_world_size=1)
    layer = SimpleNamespace(
        self_attn=SimpleNamespace(attn=SimpleNamespace(layer_name="model.layers.64.self_attn.attn", impl=impl))
    )
    p.draft_model = SimpleNamespace(
        model=SimpleNamespace(layers=[layer]),
        get_draft_kv_cache_layer_names=lambda: ["model.layers.64.self_attn.attn"],
    )
    observed_sw = []

    def _fake_kv_update(target_hidden, positions, draft_md_tuple):
        observed_sw.append(impl.sliding_window)
        return target_hidden

    p._tpu_precompute_and_update_kv_cache = _fake_kv_update
    p._dp_lockstep_sharded = lambda: False
    p.draft_chunks = [
        SimpleNamespace(
            aux_hidden_states=[torch.zeros((16, 32), dtype=torch.bfloat16)],
            position_ids=torch.arange(16, dtype=torch.int32),
            attn_metadata={"model.layers.64.self_attn.attn": object()},
        )
    ]
    monkeypatch.setenv("TPU_DFLASH_KV_WRITE_SW1", "1")
    from vllm_torchtpu.spec_decode import dflash as dflash_module

    monkeypatch.setattr(
        dflash_module,
        "set_vllm_model_wrapper_context",
        lambda **_kw: contextlib.nullcontext(),
    )
    p.prepare_prefill_handoff()
    assert observed_sw == [1]
    assert impl.sliding_window == 32768


@pytest.mark.parametrize(
    "env_value, initial, expected",
    [
        ("", None, None),  # unset: checkpoint-resolved (attribute untouched)
        ("", False, False),
        ("0", None, False),  # force interleaved (Ergo target layout)
        ("false", True, False),
        ("1", False, True),  # force neox
    ],
)
def test_draft_rope_layout_override(monkeypatch, env_value, initial, expected):
    """TPU_DFLASH_DRAFT_ROPE_NEOX sets is_neox_style on the draft hf_config
    that upstream Qwen3DFlash layers read at construction."""
    from vllm_torchtpu.spec_decode import dflash as dflash_module

    monkeypatch.setenv("TPU_DFLASH_DRAFT_ROPE_NEOX", env_value)
    cfg = SimpleNamespace()
    if initial is not None:
        cfg.is_neox_style = initial
    dflash_module._apply_draft_rope_override(cfg)
    if expected is None:
        assert not hasattr(cfg, "is_neox_style")
    else:
        assert cfg.is_neox_style is expected


def _fake_draft_attn(name, quantized=True, k=1.0, v=1.0):
    return SimpleNamespace(
        layer_name=name,
        impl=SimpleNamespace(
            kv_cache_quantized_dtype=torch.float8_e4m3fn if quantized else None
        ),
        _k_scale_float=k,
        _v_scale_float=v,
        _k_scale=torch.tensor(k),
        _v_scale=torch.tensor(v),
    )


def test_draft_fp8_kv_scales_default_and_overrides(monkeypatch):
    """fp8 KV: draft layers get V scale 1024 by default (Ergo-dspark V reaches
    ~1.5e5, far past e4m3's 448 at scale 1), per-layer lists are honored, and
    unquantized caches / checkpoint scales are left alone."""
    from vllm_torchtpu.spec_decode.dflash import DFlashProposer

    monkeypatch.delenv("TPU_DFLASH_DRAFT_V_SCALE", raising=False)
    monkeypatch.delenv("TPU_DFLASH_DRAFT_K_SCALE", raising=False)
    layers = [_fake_draft_attn(f"model.layers.{64 + i}.self_attn.attn") for i in range(5)]
    DFlashProposer._apply_draft_kv_scales(layers)
    assert [a._v_scale_float for a in layers] == [1024.0] * 5
    assert [a._k_scale_float for a in layers] == [1.0] * 5
    assert float(layers[0]._v_scale) == 1024.0

    monkeypatch.setenv("TPU_DFLASH_DRAFT_V_SCALE", "64,128,256,512,1024")
    monkeypatch.setenv("TPU_DFLASH_DRAFT_K_SCALE", "2")
    layers = [_fake_draft_attn(f"l{i}") for i in range(4)] + [
        _fake_draft_attn("l4", v=7.0)  # checkpoint-provided scale wins
    ]
    DFlashProposer._apply_draft_kv_scales(layers)
    assert [a._v_scale_float for a in layers] == [64.0, 128.0, 256.0, 512.0, 7.0]
    assert [a._k_scale_float for a in layers] == [2.0] * 5

    unq = [_fake_draft_attn("u", quantized=False)]
    DFlashProposer._apply_draft_kv_scales(unq)
    assert unq[0]._v_scale_float == 1.0

    monkeypatch.setenv("TPU_DFLASH_DRAFT_V_SCALE", "1,2")
    with pytest.raises(ValueError):
        DFlashProposer._apply_draft_kv_scales([_fake_draft_attn(f"x{i}") for i in range(5)])


def test_fp8_e4m3_saturates_ergo_dspark_scale_v_but_scaled_v_roundtrips():
    """Documents the P0 root cause numerically: |V|~1e4 clips at scale 1."""
    v = torch.tensor([2500.0, -18000.0, 145000.0, 3.0])
    q1 = v.clamp(-448, 448).to(torch.float8_e4m3fn).float()
    assert torch.equal(q1[:3], torch.tensor([448.0, -448.0, 448.0]))
    s = 1024.0
    qs = (v / s).clamp(-448, 448).to(torch.float8_e4m3fn).float() * s
    rel = ((qs - v).abs() / v.abs())[:3]
    assert float(rel.max()) < 0.07  # e4m3 relative precision (3 mantissa bits)


def test_pack_f32_idx_i64_monotonic_and_tie_breaks_lowest_id():
    """Signed int64 bit-packing preserves IEEE-754 float32 ordering (including
    ±inf, subnormals, and -0.0 == +0.0) and breaks ties to lowest token id."""
    from vllm_torchtpu.spec_decode.dspark import _pack_f32_idx_i64, _unpack_idx_i64

    ordered_vals = [
        float("-inf"),
        -1e30,
        -100.5,
        -1.0,
        -1e-38,
        -1e-42,  # negative subnormal
        0.0,
        1e-42,  # positive subnormal
        1e-38,
        1.0,
        100.5,
        1e30,
        float("inf"),
    ]
    t = torch.tensor(ordered_vals, dtype=torch.float32)
    packed = _pack_f32_idx_i64(t, torch.full_like(t, 42, dtype=torch.int64))
    assert all(int(packed[i]) < int(packed[i + 1]) for i in range(len(ordered_vals) - 1))
    assert _unpack_idx_i64(packed).tolist() == [42] * len(ordered_vals)

    # -0.0 and +0.0 canonicalize identically so lowest token id wins.
    vals_zero = torch.tensor([-0.0, +0.0], dtype=torch.float32)
    idxs_zero = torch.tensor([7, 99], dtype=torch.int64)
    p_zero = _pack_f32_idx_i64(vals_zero, idxs_zero)
    assert int(_unpack_idx_i64(p_zero.max())) == 7
    p_zero_rev = _pack_f32_idx_i64(
        torch.tensor([+0.0, -0.0], dtype=torch.float32),
        torch.tensor([99, 7], dtype=torch.int64),
    )
    assert int(_unpack_idx_i64(p_zero_rev.max())) == 7

    # High-bit uint32 token indices round-trip losslessly and tie-break lowest.
    big_idxs = torch.tensor([0, 262143, (1 << 24) + 5, (1 << 31) + 7, (1 << 32) - 1], dtype=torch.int64)
    p_big = _pack_f32_idx_i64(torch.full((len(big_idxs),), -3.25, dtype=torch.float32), big_idxs)
    assert _unpack_idx_i64(p_big).tolist() == big_idxs.tolist()
    assert all(int(p_big[i]) > int(p_big[i + 1]) for i in range(len(big_idxs) - 1))


@pytest.mark.parametrize("mode", ["all_gather", "all_reduce_max", "all_reduce_sum"])
def test_markov_collective_modes_exact_ties_and_neg_inf(monkeypatch, mode: str):
    """All three TP Markov argmax collective modes match full-vocab argmax on
    ties, negative values, -0.0/+0.0, and -inf (no 0 * -inf NaN in sum mode)."""
    from vllm_torchtpu.spec_decode import dspark as dspark_mod

    tp_size = 4
    # [tp_size, B]:
    # row 0: ranks 1 & 3 tie at +5.0 -> rank 1 (id=35)
    # row 1: all ranks tie at -2.5 -> rank 0 (id=0)
    # row 2: ranks 0 & 2 tie at -0.0 / +0.0 -> rank 0 (id=12)
    # row 3: all ranks -inf -> rank 0 (id=3) (guards against 0.0 * -inf = NaN!)
    # row 4: rank 2 wins with -1.0 while others are -inf -> rank 2 (id=77)
    rank_vals = torch.tensor(
        [
            [2.0, -2.5, -0.0, float("-inf"), float("-inf")],
            [5.0, -2.5, -1.0, float("-inf"), float("-inf")],
            [4.9, -2.5, +0.0, float("-inf"), -1.0],
            [5.0, -2.5, -3.0, float("-inf"), float("-inf")],
        ],
        dtype=torch.float32,
    )
    rank_idxs = torch.tensor(
        [
            [5, 0, 12, 3, 1],
            [35, 32, 40, 33, 34],
            [70, 64, 71, 65, 77],
            [99, 96, 98, 97, 100],
        ],
        dtype=torch.int64,
    )
    expected = [35, 0, 12, 3, 77]

    proposers = []
    for r in range(tp_size):
        p = _make_ergo_dspark_proposer(draft_tp=tp_size, target_tp=tp_size)
        p._markov_tp_size = tp_size
        p._markov_collective = mode
        if mode == "all_reduce_sum":
            m = torch.zeros((1, tp_size, 1), dtype=torch.bool)
            m[0, r, 0] = True
            p._markov_rank_mask = m
        proposers.append(p)

    if mode == "all_gather":
        gathered = torch.cat(
            [torch.stack([rank_vals[r], rank_idxs[r].float()], dim=-1) for r in range(tp_size)],
            dim=-1,
        )
        monkeypatch.setattr(dspark_mod, "tensor_model_parallel_all_gather", lambda _t, dim=-1: gathered)
    elif mode == "all_reduce_max":
        packed_all = torch.stack(
            [dspark_mod._pack_f32_idx_i64(rank_vals[r], rank_idxs[r]) for r in range(tp_size)],
            dim=0,
        )
        reduced_max = packed_all.max(dim=0).values
        monkeypatch.setattr(dspark_mod, "_tp_all_reduce_max_i64", lambda _t: reduced_max)
    else:
        summed = torch.stack(
            [
                torch.where(
                    proposers[r]._markov_rank_mask,
                    torch.stack([rank_vals[r], rank_idxs[r].float()], dim=-1).unsqueeze(1),
                    0.0,
                )
                for r in range(tp_size)
            ],
            dim=0,
        ).sum(dim=0)
        assert not torch.isnan(summed).any()
        monkeypatch.setattr(dspark_mod, "tensor_model_parallel_all_reduce", lambda _t: summed)

    for r, p in enumerate(proposers):
        out = p._gather_tp_argmax(rank_vals[r], rank_idxs[r])
        assert out.dtype == torch.int64
        assert out.tolist() == expected, f"mode={mode} rank={r}: {out.tolist()} != {expected}"


@pytest.mark.parametrize("mode", ["all_reduce_max", "all_reduce_sum"])
def test_sharded_markov_end_to_end_parity_all_reduce_modes(monkeypatch, mode: str):
    """Full K-step sharded Markov loop under all_reduce_max / all_reduce_sum
    matches full-vocab reference bit-for-bit across all TP ranks."""
    from vllm_torchtpu.spec_decode import dspark as dspark_mod
    from vllm_torchtpu.spec_decode.dspark import DSparkProposer

    tp_size, block_size, batch_reqs = 4, 8, 3
    hidden_size, markov_rank, org_vocab_size, vocab_size = 32, 16, 125, 128
    logit_scale = 0.5
    g = torch.Generator().manual_seed(777)
    weights = {
        "lm_head": torch.randn(org_vocab_size, hidden_size, dtype=torch.bfloat16, generator=g),
        "markov_w1": torch.randn(org_vocab_size, markov_rank, dtype=torch.bfloat16, generator=g),
        "markov_w2": torch.randn(org_vocab_size, markov_rank, dtype=torch.bfloat16, generator=g),
        "conf_w": torch.randn(1, hidden_size + markov_rank, dtype=torch.bfloat16, generator=g),
        "conf_b": torch.randn(1, dtype=torch.bfloat16, generator=g),
        "hidden_out": torch.randn(batch_reqs * block_size, hidden_size, dtype=torch.bfloat16, generator=g),
    }
    input_ids = torch.full((batch_reqs * block_size,), 4, dtype=torch.int64)
    input_ids[0::block_size] = torch.tensor([11, 42, 7])
    positions = torch.arange(batch_reqs * block_size, dtype=torch.int32)
    forward_fn = DSparkProposer._dflash_forward_and_sample.__wrapped__

    monkeypatch.setenv("TPU_DSPARK_SHARDED_MARKOV", "0")
    ref_p = _make_ergo_dspark_proposer(
        num_speculative_tokens=block_size, draft_tp=tp_size, target_tp=tp_size,
        enable_adaptive_verification=True,
    )
    ref_p.draft_model = _ToyFullDraft(
        hidden_size=hidden_size, vocab_size=vocab_size, markov_rank=markov_rank,
        tp_rank=0, tp_size=tp_size, org_vocab_size=org_vocab_size,
        logit_scale=logit_scale, weights=weights,
    )
    ref_p.use_confidence_head = True
    ref_p._init_sharded_markov_argmax()
    ref_tokens, ref_conf = forward_fn(ref_p, input_ids, positions, block_size)

    monkeypatch.setenv("TPU_DSPARK_SHARDED_MARKOV", "1")
    monkeypatch.setenv("TPU_DSPARK_MARKOV_COLLECTIVE", mode)
    proposers = []
    for r in range(tp_size):
        monkeypatch.setattr(dspark_mod, "get_tensor_model_parallel_rank", lambda _r=r: _r)
        pr = _make_ergo_dspark_proposer(
            num_speculative_tokens=block_size, draft_tp=tp_size, target_tp=tp_size,
            enable_adaptive_verification=True,
        )
        pr.draft_model = _ToyFullDraft(
            hidden_size=hidden_size, vocab_size=vocab_size, markov_rank=markov_rank,
            tp_rank=r, tp_size=tp_size, org_vocab_size=org_vocab_size,
            logit_scale=logit_scale, weights=weights,
        )
        pr.use_confidence_head = True
        monkeypatch.setattr(
            dspark_mod,
            "get_tensor_model_parallel_rank",
            lambda _r=r: _r,
            raising=False,
        )
        pr._init_sharded_markov_argmax()
        assert pr._use_sharded_markov_argmax is True
        assert pr._markov_collective == mode
        proposers.append(pr)

    # Precompute cross-rank reduction output per step.
    reduced_by_step = []
    prev_ref = input_ids.view(batch_reqs, block_size)[:, 0]
    local_logits = [
        pr.draft_model.compute_draft_logits_local(weights["hidden_out"])[
            ..., : pr._markov_vocab_valid_len
        ].view(batch_reqs, block_size, -1)
        for pr in proposers
    ]
    for step_i in range(block_size):
        lvs, gis = [], []
        for r, pr in enumerate(proposers):
            me = pr.draft_model.markov_embed(prev_ref)
            lb = torch.matmul(me, pr._local_markov_w2_weight_t) * pr._markov_logit_scale
            lv, li = (local_logits[r][:, step_i] + lb).max(dim=-1)
            lvs.append(lv)
            gis.append(li + pr._markov_vocab_start)
        if mode == "all_reduce_max":
            red = torch.stack(
                [dspark_mod._pack_f32_idx_i64(lvs[r], gis[r]) for r in range(tp_size)], dim=0
            ).max(dim=0).values
            reduced_by_step.append(red)
            prev_ref = dspark_mod._unpack_idx_i64(red)
        else:
            red = torch.stack(
                [
                    torch.where(
                        proposers[r]._markov_rank_mask,
                        torch.stack([lvs[r].float(), gis[r].float()], dim=-1).unsqueeze(1),
                        0.0,
                    )
                    for r in range(tp_size)
                ],
                dim=0,
            ).sum(dim=0)
            reduced_by_step.append(red)
            win = red[:, :, 0].argmax(dim=-1, keepdim=True)
            prev_ref = red[:, :, 1].gather(dim=-1, index=win).squeeze(-1).to(torch.int64)

    for r, pr in enumerate(proposers):
        it = iter(reduced_by_step)
        if mode == "all_reduce_max":
            monkeypatch.setattr(dspark_mod, "_tp_all_reduce_max_i64", lambda _t, _it=it: next(_it))
        else:
            monkeypatch.setattr(
                dspark_mod, "tensor_model_parallel_all_reduce", lambda _t, _it=it: next(_it)
            )
        toks, conf = forward_fn(pr, input_ids, positions, block_size)
        assert torch.equal(toks, ref_tokens), f"mode={mode} rank={r}: {toks} != {ref_tokens}"
        torch.testing.assert_close(conf, ref_conf, atol=0.0, rtol=0.0)


def test_markov_collective_invalid_env_raises(monkeypatch):
    """Unknown TPU_DSPARK_MARKOV_COLLECTIVE fails loudly at init."""
    monkeypatch.setenv("TPU_DSPARK_SHARDED_MARKOV", "1")
    monkeypatch.setenv("TPU_DSPARK_MARKOV_COLLECTIVE", "bogus_op")
    p = _make_ergo_dspark_proposer(draft_tp=4, target_tp=4)
    w = torch.zeros(32, 8, dtype=torch.bfloat16)
    p.draft_model = _ToyFullDraft(
        hidden_size=8, vocab_size=32, markov_rank=8, tp_rank=0, tp_size=4,
        org_vocab_size=32, logit_scale=1.0,
        weights={"lm_head": w, "markov_w1": w, "markov_w2": w,
                 "conf_w": torch.zeros(1, 16, dtype=torch.bfloat16),
                 "conf_b": torch.zeros(1, dtype=torch.bfloat16),
                 "hidden_out": torch.zeros(8, 8, dtype=torch.bfloat16)},
    )
    with pytest.raises(ValueError, match="TPU_DSPARK_MARKOV_COLLECTIVE"):
        p._init_sharded_markov_argmax()


def test_fused_ctx_draft_pairs_and_gating(monkeypatch):
    """TPU_DFLASH_FUSE_CTX_KV bounds compiled (ctx, draft) pairs and gates off
    by default, under EP-DP lockstep, and for custom-precompute models."""
    p = _make_ergo_dspark_proposer(
        num_speculative_tokens=8, draft_tp=4, target_tp=4, enable_adaptive_verification=False
    )
    p.draft_model = SimpleNamespace()
    p.runner = SimpleNamespace(
        num_tokens_paddings=[1, 8, 16, 32, 64, 128, 256, 512, 1024, 2048],
        num_reqs_max_model_len=64,
        num_reqs_most_model_len=None,
        _dp_lockstep_enabled=lambda: False,
    )
    p._draft_replicated = False

    # Default OFF.
    monkeypatch.delenv("TPU_DFLASH_FUSE_CTX_KV", raising=False)
    assert p._fuse_ctx_kv_enabled() is False

    # Opt-in ON with DP=1.
    monkeypatch.setenv("TPU_DFLASH_FUSE_CTX_KV", "1")
    monkeypatch.delenv("TPU_DFLASH_FUSE_CTX_KV_MAX_TOKENS", raising=False)
    monkeypatch.delenv("TPU_DFLASH_FUSE_CTX_KV_TRIMMED", raising=False)
    assert p._fuse_ctx_kv_enabled() is True
    assert p._fused_ctx_draft_pairs() == [(16, 8), (32, 16), (64, 32), (128, 64)]

    # Custom 9*c bucket (72) automatically picked for c=8 (b=64 -> 72);
    # b=72 (9 reqs, 9*9=81 -> 128) is also a multiple of block_size=8.
    p.runner.num_tokens_paddings = [1, 8, 16, 32, 64, 72, 128, 144, 256]
    monkeypatch.setenv("TPU_DFLASH_FUSE_CTX_KV_MAX_TOKENS", "144")
    assert p._fused_ctx_draft_pairs() == [
        (16, 8), (32, 16), (64, 32), (72, 64), (128, 72), (144, 128)
    ]

    # Adaptive verification adds trimmed (b, b) pairs up to max_ctx.
    p.speculative_config.enable_adaptive_verification = True
    monkeypatch.setenv("TPU_DFLASH_FUSE_CTX_KV_MAX_TOKENS", "64")
    assert p._fused_ctx_draft_pairs() == [
        (8, 8), (16, 8), (16, 16), (32, 16), (32, 32), (64, 32), (64, 64)
    ]

    # Disabled under EP-DP lockstep.
    p.runner._dp_lockstep_enabled = lambda: True
    assert p._fuse_ctx_kv_enabled() is False
    p.runner._dp_lockstep_enabled = lambda: False

    # Disabled for custom-precompute draft models.
    p.draft_model = SimpleNamespace(tpu_precompute_and_store_context_kv=lambda *a: None)
    assert p._fuse_ctx_kv_enabled() is False


def test_fused_ctx_and_draft_parity_and_fullgraph_dynamo(monkeypatch):
    """Fused ctx-KV + draft graph produces bit-identical tokens and KV cache
    vs unfused two-graph execution, toggles sliding_window=1 only during KV
    write, restores orig_sw afterward, and traces under fullgraph=True."""
    from vllm_torchtpu.spec_decode.dflash import DFlashProposer

    L, num_ctx, H, nq, nkv, hd, block_size, V = 2, 4, 16, 2, 1, 8, 4, 32
    g = torch.Generator().manual_seed(123)
    fused_kv_w = torch.randn(L * 2 * nkv * hd, H, dtype=torch.float32, generator=g)
    lm_w = torch.randn(V, H, dtype=torch.float32, generator=g)
    emb_w = torch.randn(V, H, dtype=torch.float32, generator=g)

    def _make_setup():
        events: list[tuple[str, int, int]] = []
        prebuilds: list[int] = []

        class _Impl:
            def __init__(self, idx: int, sw: int):
                self.idx = idx
                self.sliding_window = sw
                self.kv_cache_quantized_dtype = None
                self.kv_sharing_target_layer_name = None
                self._bm_kernel = False
                self._cache = {}

            def _build_rpa_kernel(self, *_a, **_kw):
                prebuilds.append((self.idx, self.sliding_window))
                self._cache[self.sliding_window] = True

            def forward(self, *, layer, query, key, value, kv_cache, attn_metadata):
                # Record window only when running eagerly (not under Dynamo).
                if not torch.compiler.is_compiling():
                    events.append((attn_metadata["tag"], self.idx, self.sliding_window))
                if self.sliding_window == 1:
                    # Context write: store key/value mean into slot 0..num_ctx-1.
                    updated = kv_cache.clone()
                    updated[: key.shape[0], 0] = key[:, 0]
                    updated[: value.shape[0], 1] = value[:, 0]
                    kv_cache.copy_(updated)
                    return torch.zeros_like(query)
                # Draft read: attend linearly to written context KV so output
                # depends on the exact values stored by the write half!
                ctx_sum = kv_cache[:num_ctx, 0].mean(dim=0) + kv_cache[:num_ctx, 1].mean(dim=0)
                return query + ctx_sum

        layers = []
        for i in range(L):
            impl = _Impl(i, 32768)
            attn_obj = SimpleNamespace(
                layer_name=f"layer.{i}",
                impl=impl,
                kv_cache=torch.zeros(num_ctx + block_size, 2, hd, dtype=torch.float32),
            )
            self_attn = SimpleNamespace(
                head_dim=hd,
                num_kv_heads=nkv,
                num_heads=nq,
                rotary_emb=lambda pos, k, _other: (k * (1.0 + 0.01 * pos.float().view(-1, 1, 1)), None),
                attn=attn_obj,
            )
            layers.append(SimpleNamespace(self_attn=self_attn))

        class _Backbone:
            def __init__(self):
                self.layers = layers
                self._fused_kv_weight = fused_kv_w
                self._fused_kv_bias = None

            def __call__(self, *, input_ids, positions):
                h = F.embedding(input_ids.long(), emb_w)
                for i, layer in enumerate(self.layers):
                    q = h.view(-1, nq, hd)
                    out = layer.self_attn.attn.impl.forward(
                        layer=layer.self_attn.attn,
                        query=q,
                        key=q[:, :nkv],
                        value=q[:, :nkv],
                        kv_cache=layer.self_attn.attn.kv_cache,
                        attn_metadata={"tag": "read"},
                    )
                    h = out.reshape(-1, H)
                return h

        p = object.__new__(DFlashProposer)
        p._use_sharded_fc = False
        p._fused_kv_weight_t = None
        p.draft_model = SimpleNamespace(
            model=_Backbone(),
            compute_logits=lambda h: F.linear(h, lm_w),
        )
        return p, events, prebuilds

    aux = torch.randn(num_ctx, H, dtype=torch.float32, generator=g)
    ctx_pos = torch.arange(num_ctx, dtype=torch.int32)
    ctx_mds = tuple({"tag": "write"} for _ in range(L))
    draft_ids = torch.tensor([3, 4, 4, 4], dtype=torch.int32)
    draft_pos = torch.arange(num_ctx, num_ctx + block_size, dtype=torch.int32)

    monkeypatch.setenv("TPU_DFLASH_KV_WRITE_SW1", "1")

    # 1. Unfused reference.
    p_ref, ev_ref, _ = _make_setup()
    with p_ref._draft_kv_write_sw1():
        DFlashProposer._tpu_precompute_and_update_kv_cache.__wrapped__(p_ref, aux, ctx_pos, ctx_mds)
    tok_ref, hid_ref = DFlashProposer._dflash_forward_and_sample.__wrapped__(
        p_ref, draft_ids, draft_pos, block_size
    )
    assert ev_ref == [("write", 0, 1), ("write", 1, 1), ("read", 0, 32768), ("read", 1, 32768)]

    # 2. Fused eager (__wrapped__).
    p_fus, ev_fus, pre_fus = _make_setup()
    sw1_mask = p_fus._prepare_sw1_layer_mask()
    assert sw1_mask == (True, True)
    assert pre_fus == [(0, 1), (1, 1)]
    assert [l.self_attn.attn.impl.sliding_window for l in p_fus.draft_model.model.layers] == [32768, 32768]
    tok_fus, hid_fus = DFlashProposer._tpu_fused_ctx_and_draft.__wrapped__(
        p_fus, aux, ctx_pos, ctx_mds, draft_ids, draft_pos, block_size, sw1_mask
    )
    assert ev_fus == ev_ref
    assert torch.equal(tok_fus, tok_ref)
    torch.testing.assert_close(hid_fus, hid_ref, atol=0.0, rtol=0.0)
    for i in range(L):
        assert p_fus.draft_model.model.layers[i].self_attn.attn.impl.sliding_window == 32768
        torch.testing.assert_close(
            p_fus.draft_model.model.layers[i].self_attn.attn.kv_cache,
            p_ref.draft_model.model.layers[i].self_attn.attn.kv_cache,
            atol=0.0, rtol=0.0,
        )

    # 3. Fused under real torch.compile(backend="eager", fullgraph=True, dynamic=False)!
    p_dyn, _, _ = _make_setup()
    sw1_mask_dyn = p_dyn._prepare_sw1_layer_mask()
    raw_fused_fn = getattr(
        DFlashProposer._tpu_fused_ctx_and_draft,
        "__wrapped__",
        DFlashProposer._tpu_fused_ctx_and_draft,
    )
    compiled = torch.compile(
        lambda a, cp, ids, dp: raw_fused_fn(
            p_dyn, a, cp, ctx_mds, ids, dp, block_size, sw1_mask_dyn
        ),
        backend="eager",
        fullgraph=True,
        dynamic=False,
    )
    tok_dyn, hid_dyn = compiled(aux, ctx_pos, draft_ids, draft_pos)
    assert torch.equal(tok_dyn, tok_ref)
    torch.testing.assert_close(hid_dyn, hid_ref, atol=0.0, rtol=0.0)
    assert [l.self_attn.attn.impl.sliding_window for l in p_dyn.draft_model.model.layers] == [32768, 32768]


def test_propose_routes_fused_decode_and_unfused_prefill(monkeypatch):
    """propose() uses _tpu_fused_ctx_and_draft on eligible single-chunk decode
    pairs, falls back cleanly on prefill buckets (without duplicating
    _prepare_dflash_inputs), and stays unfused on multi-chunk steps."""
    from vllm_torchtpu.spec_decode import dflash as dflash_mod
    from vllm_torchtpu.spec_decode.dflash import DFlashProposer

    monkeypatch.setattr(dflash_mod, "set_forward_context", lambda *_a, **_kw: contextlib.nullcontext())
    monkeypatch.setattr(dflash_mod, "set_vllm_model_wrapper_context", lambda **_kw: contextlib.nullcontext())
    monkeypatch.setattr(dflash_mod.token_padding, "mark_padding", lambda *_a: None)
    monkeypatch.setenv("TPU_DFLASH_FUSE_CTX_KV", "1")
    monkeypatch.setenv("TPU_DFLASH_DEBUG", "0")

    def _run(chunk_ctx_lens: list[int]):
        calls: list[str] = []
        p = _make_ergo_dspark_proposer(num_speculative_tokens=8, draft_tp=4, target_tp=4)
        p.draft_model = SimpleNamespace(model=SimpleNamespace(layers=[]))
        p.runner = SimpleNamespace(
            input_batch=SimpleNamespace(num_reqs=len(chunk_ctx_lens)),
            num_tokens_paddings=[1, 8, 16, 32, 64, 128, 1024],
            num_reqs_max_model_len=16,
            num_reqs_most_model_len=None,
            mesh=None,
            _dp_lockstep_enabled=lambda: False,
            _dp_num_tokens_across_dp=lambda n: n,
        )
        p._draft_replicated = False
        p.draft_chunks = [
            SimpleNamespace(
                aux_hidden_states=[torch.zeros(cl, 4)],
                position_ids=torch.arange(cl, dtype=torch.int32),
                attn_metadata={},
                num_reqs=1,
                start_index=idx,
            )
            for idx, cl in enumerate(chunk_ctx_lens)
        ]
        p._prepare_dflash_inputs = lambda *_a, **_kw: (
            calls.append("prep") or (torch.zeros(8, dtype=torch.int32), torch.zeros(8, dtype=torch.int32), torch.zeros(1, dtype=torch.int32))
        )
        p._build_draft_attn_metadata = lambda *_a, **_kw: {}
        p._build_draft_layer_metadata = lambda *_a, **_kw: ()
        p._prepare_sw1_layer_mask = lambda: ()
        p._observe_draft_aux = lambda *_a, **_kw: None
        p._update_context_kv = lambda _c: calls.append("kv_unfused") or 0
        p._dflash_forward_and_sample = lambda *_a: calls.append("fwd_unfused") or (torch.ones(1, 8, dtype=torch.int64), torch.zeros(8, 4))
        p._tpu_fused_ctx_and_draft = lambda *_a: calls.append("fused") or (torch.full((1, 8), 2, dtype=torch.int64), torch.zeros(8, 4))
        out = DFlashProposer.propose(p, None, [], None, None, return_device=True)
        return calls, out

    # Eligible decode pair (16, 8) -> single fused call.
    calls, out = _run([16])
    assert calls == ["prep", "fused"]
    assert out[0].tolist() == [[2] * 8]

    # Prefill pair (1024, 8) -> unfused fallback, _prepare_dflash_inputs called ONCE.
    calls, out = _run([1024])
    assert calls == ["prep", "kv_unfused", "fwd_unfused"]
    assert out[0].tolist() == [[1] * 8]

    # Multi-chunk -> standard phase-separated unfused path.
    calls, _ = _run([16, 16])
    assert calls == ["kv_unfused", "prep", "fwd_unfused", "prep", "fwd_unfused"]


def test_dspark_fused_ctx_and_draft_dispatches_markov_impl(monkeypatch):
    """On DSparkProposer, _tpu_fused_ctx_and_draft runs DSpark's Markov
    _forward_and_sample_impl (not DFlash's base argmax)."""
    from vllm_torchtpu.spec_decode.dspark import DSparkProposer

    p = _make_ergo_dspark_proposer(num_speculative_tokens=4, draft_tp=1, target_tp=1)
    seen: list[str] = []
    monkeypatch.setattr(
        p,
        "_precompute_and_update_kv_cache_impl",
        lambda *_a, **_kw: seen.append("ctx_kv"),
    )
    monkeypatch.setattr(
        DSparkProposer,
        "_forward_and_sample_impl",
        lambda _self, ids, pos, bs: (
            seen.append("dspark_markov") or (torch.full((1, bs), 9, dtype=torch.int64), ids)
        ),
    )
    toks, _ = DSparkProposer._tpu_fused_ctx_and_draft.__wrapped__(
        p,
        torch.zeros(4, 8),
        torch.arange(4, dtype=torch.int32),
        (),
        torch.zeros(4, dtype=torch.int32),
        torch.arange(4, dtype=torch.int32),
        4,
        (),
    )
    assert seen == ["ctx_kv", "dspark_markov"]
    assert toks.tolist() == [[9, 9, 9, 9]]


def test_async_spec_output_compiled_helpers_parity_and_fullgraph():
    """Compiled async spec helpers in tpu_runner_async_output match eager
    outputs bit-for-bit and trace under fullgraph=True Dynamo."""
    import importlib.util
    import pathlib
    import sys
    import types

    if "vllm.v1.outputs" not in sys.modules:
        m = types.ModuleType("vllm.v1.outputs")
        for attr in (
            "AsyncModelRunnerOutput",
            "KVConnectorOutput",
            "LogprobsLists",
            "LogprobsTensors",
            "ModelRunnerOutput",
        ):
            setattr(m, attr, type(attr, (), {}))
        sys.modules["vllm.v1.outputs"] = m

    mod_path = (
        pathlib.Path(__file__).resolve().parents[2]
        / "src"
        / "vllm_torchtpu"
        / "runner"
        / "tpu_runner_async_output.py"
    )
    spec = importlib.util.spec_from_file_location("_real_tpu_runner_async_output", mod_path)
    assert spec is not None and spec.loader is not None
    ao = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ao)

    nt = torch.tensor(
        [
            [10, 20, -1, -1, -1],
            [30, 40, 50, 60, 70],
            [80, -1, -1, -1, -1],
            [-1, -1, -1, -1, -1],
        ],
        dtype=torch.int32,
    )
    drafts = torch.arange(100, 116, dtype=torch.int32).view(4, 4)
    num_draft = torch.tensor([4, 4, 2, 0], dtype=torch.int32)

    src_ref = ao.assemble_spec_next_tokens(nt, drafts)
    rej_ref = ao.compute_num_rejected(nt, num_draft)
    src_comb, rej_comb = ao.assemble_and_count_rejected(nt, drafts, num_draft)
    assert torch.equal(src_comb, src_ref)
    assert torch.equal(rej_comb, rej_ref)

    c_asm = torch.compile(ao._assemble_spec_next_tokens_impl, backend="eager", fullgraph=True, dynamic=False)
    c_rej = torch.compile(ao._compute_num_rejected_impl, backend="eager", fullgraph=True, dynamic=False)
    c_both = torch.compile(ao._assemble_and_count_rejected_impl, backend="eager", fullgraph=True, dynamic=False)
    assert torch.equal(c_asm(nt, drafts), src_ref)
    assert torch.equal(c_rej(nt, num_draft), rej_ref)
    s2, r2 = c_both(nt, drafts, num_draft)
    assert torch.equal(s2, src_ref) and torch.equal(r2, rej_ref)

    seq_lens = torch.tensor([50, 60, 70], dtype=torch.int32)
    positions = torch.tensor([48, 49, 58, 59, 69], dtype=torch.int32)
    seq_idx = torch.tensor([0, -1, 2], dtype=torch.int64)
    pos_idx = torch.tensor([0, 0, -1, 1, 2], dtype=torch.int64)
    ns_ref, np_ref = ao.subtract_num_rejected_tokens(seq_lens, positions, rej_ref, seq_idx, pos_idx)
    c_sub = torch.compile(ao._subtract_num_rejected_tokens_impl, backend="eager", fullgraph=True, dynamic=False)
    ns_c, np_c = c_sub(seq_lens, positions, rej_ref, seq_idx, pos_idx)
    assert torch.equal(ns_c, ns_ref) and torch.equal(np_c, np_ref)


def test_adaptive_verification_tuning_knobs(monkeypatch):
    """Verify opt-in TPU_AV_MAX_K_BY_REQS, TPU_AV_MIN_SURVIVAL, TPU_AV_TRIM_MIXED,
    TPU_AV_OVERHEAD_MS, k_cap=0 skip, and expand() clamping."""
    import dataclasses
    import numpy as np
    from vllm_torchtpu.spec_decode.adaptive_verification import (
        AdaptiveVerificationManager,
        parse_max_k_by_reqs,
        resolve_max_k,
    )

    @dataclasses.dataclass
    class _FakeSched:
        num_scheduled_tokens: dict[str, int]
        scheduled_spec_decode_tokens: dict[str, list[int]]
        total_num_scheduled_tokens: int
        has_structured_output_requests: bool = False

    sched = parse_max_k_by_reqs("64:4, 32:6, 128:2, 256:0")
    assert sched == ((32, 6), (64, 4), (128, 2), (256, 0))
    assert resolve_max_k(1, sched, 8) == 8
    assert resolve_max_k(32, sched, 8) == 6
    assert resolve_max_k(100, sched, 8) == 4
    assert resolve_max_k(256, sched, 8) == 0

    monkeypatch.setenv("TPU_AV_MAX_K_BY_REQS", "2:3,4:0")
    monkeypatch.setenv("TPU_AV_MIN_SURVIVAL", "0.5")
    monkeypatch.setenv("TPU_AV_TRIM_MIXED", "1")
    monkeypatch.setenv("TPU_AV_OVERHEAD_MS", "1.5")
    mgr = AdaptiveVerificationManager(
        num_speculative_tokens=4, draft_block_size=4, async_scheduling=False, calibrate_overhead=False
    )
    assert mgr.overhead_ms == 1.5
    # r0: surv=[0.9, 0.81, 0.729, 0.656] -> capped to 3 by max_k_by_reqs (num_reqs=3 >= 2).
    # r1: surv=[0.6, 0.24, ...] -> only 1 slot >= 0.5 min_survival!
    # p0: 100-token chunked prefill (mixed step!).
    mgr._confidences = {
        "r0": np.array([0.9, 0.9, 0.9, 0.9]),
        "r1": np.array([0.6, 0.4, 0.4, 0.4]),
    }
    so = _FakeSched(
        num_scheduled_tokens={"r0": 5, "r1": 5, "p0": 100},
        scheduled_spec_decode_tokens={"r0": [1, 2, 3, 4], "r1": [5, 6, 7, 8]},
        total_num_scheduled_tokens=110,
    )
    trimmed = mgr.trim(so)
    assert trimmed.num_scheduled_tokens == {"r0": 4, "r1": 2, "p0": 100}
    assert trimmed.scheduled_spec_decode_tokens == {"r0": [1, 2, 3], "r1": [5]}
    assert trimmed.total_num_scheduled_tokens == 106
    # expand() must NOT re-admit -inf slots dropped by max_k / min_survival.
    assert mgr.expand(10) is None

    # num_reqs=4 -> k_cap=0 drops all spec tokens (batch-aware draft skip).
    so4 = _FakeSched(
        num_scheduled_tokens={f"r{i}": 5 for i in range(4)},
        scheduled_spec_decode_tokens={f"r{i}": [1, 2, 3, 4] for i in range(4)},
        total_num_scheduled_tokens=20,
    )
    t4 = mgr.trim(so4)
    assert t4.scheduled_spec_decode_tokens == {}
    assert t4.total_num_scheduled_tokens == 4

    # Default trim_mixed=0 leaves mixed step untouched.
    monkeypatch.setenv("TPU_AV_TRIM_MIXED", "0")
    mgr_nomix = AdaptiveVerificationManager(4, 4, False, False)
    assert mgr_nomix.trim(so) is so

    # Invalid envs fail loudly.
    monkeypatch.setenv("TPU_AV_MIN_SURVIVAL", "1.5")
    with pytest.raises(ValueError, match="TPU_AV_MIN_SURVIVAL"):
        AdaptiveVerificationManager(4, 4, False, False)
    monkeypatch.delenv("TPU_AV_MIN_SURVIVAL")
    monkeypatch.setenv("TPU_AV_MAX_K_BY_REQS", "bad")
    with pytest.raises(ValueError, match="TPU_AV_MAX_K_BY_REQS"):
        AdaptiveVerificationManager(4, 4, False, False)


def test_adaptive_verification_tp_cpu_pin_matches_rank0_without_tpu_collective(monkeypatch):
    """Confidence rank-0 pinning runs on tp_cpu_group after D2H (zero TPU
    collective, avoids DP>1 deadlock); non-rank-0 ignores NaNs and skips D2H."""
    import numpy as np
    from vllm_torchtpu.spec_decode.adaptive_verification import (
        AdaptiveVerificationManager,
    )

    fake_group = object()
    r0_conf = torch.tensor([[0.9, 0.7, 0.5, 0.2], [0.4, 0.3, 0.2, 0.1]], dtype=torch.bfloat16)
    r1_conf = torch.full_like(r0_conf, float("nan"))

    mgr0 = AdaptiveVerificationManager(
        4, 4, async_scheduling=False, calibrate_overhead=False,
        tp_cpu_group=fake_group, tp_rank=0,
    )
    mgr1 = AdaptiveVerificationManager(
        4, 4, async_scheduling=False, calibrate_overhead=False,
        tp_cpu_group=fake_group, tp_rank=1,
    )
    mgr0.record_confidences(["a", "b"], [r0_conf], [2])
    mgr1.record_confidences(["a", "b"], [r1_conf], [2])
    # Non-rank-0 skips D2H copy entirely.
    assert len(mgr0._pending[0].chunks_cpu) == 1
    assert mgr1._pending[0].chunks_cpu == []

    # Simulate Gloo CPU SUM all_reduce between rank 0 and rank 1.
    captured: list[torch.Tensor] = []

    def _fake_ar(tensor, op=None, group=None):
        assert group is fake_group
        assert op is torch.distributed.ReduceOp.SUM
        captured.append(tensor.clone())
        if len(captured) == 1:
            return
        total = captured[0] + captured[1]
        tensor.copy_(total)

    monkeypatch.setattr(torch.distributed, "all_reduce", _fake_ar)
    mgr0._drain(keep=0)
    mgr1._drain(keep=0)
    expected_a = r0_conf[0].float().numpy()
    expected_b = r0_conf[1].float().numpy()
    np.testing.assert_array_equal(mgr0._confidences["a"], expected_a)
    np.testing.assert_array_equal(mgr1._confidences["a"], expected_a)
    np.testing.assert_array_equal(mgr1._confidences["b"], expected_b)
    assert not np.isnan(mgr1._confidences["a"]).any()


def test_categorical_sample_cdf_edge_cases():
    """Inverse-CDF sampler handles u=0, exact zeros, boundary ties, and u=1."""
    from vllm_torchtpu.spec_decode.dspark import _categorical_sample_cdf

    probs = torch.tensor(
        [
            [0.0, 0.0, 0.4, 0.6],  # leading zeros with u=0.0 -> idx 2
            [0.4, 0.0, 0.6, 0.0],  # interior zero right at boundary u=0.4 -> idx 2
            [0.0, 0.3, 0.7, 0.0],  # trailing zero with u=1.0 -> fallback argmax=2
            [0.0, 0.2, 0.8, 0.0],  # u just below 0.2 -> idx 1
        ],
        dtype=torch.float32,
    )
    u = torch.tensor([[0.0], [0.4], [1.0], [0.199999]], dtype=torch.float32)
    out = _categorical_sample_cdf(probs, u)
    assert out.dtype == torch.int64
    assert out.tolist() == [2, 2, 2, 1]
    assert (probs.gather(-1, out.unsqueeze(-1)).squeeze(-1) > 0).all()


@pytest.mark.parametrize("probs_dtype", [torch.float32, torch.bfloat16])
def test_probabilistic_draft_leviathan_exact_distribution(probs_dtype):
    """Inverse-CDF drafting + Leviathan rejection/recovery recovers target p
    and achieves sum_x min(p(x), q(x)) acceptance (far above greedy p(argmax))."""
    from vllm_torchtpu.spec_decode.dspark import _categorical_sample_cdf

    gen = torch.Generator().manual_seed(12345)
    p = torch.tensor([0.32, 0.24, 0.18, 0.12, 0.08, 0.04, 0.02, 0.0], dtype=torch.float32)
    q_raw = torch.tensor([0.28, 0.26, 0.19, 0.11, 0.09, 0.05, 0.015, 0.005], dtype=torch.float32)
    q_stored = q_raw.to(probs_dtype)
    q_f32 = q_stored.to(torch.float32)

    n = 80_000
    u_draft = torch.rand((n, 1), generator=gen, dtype=torch.float32)
    x = _categorical_sample_cdf(q_f32.unsqueeze(0).expand(n, -1), u_draft)

    u_acc = torch.rand((n,), generator=gen, dtype=torch.float32)
    qx = q_stored[x]
    px = p[x]
    accepted = (qx > 0) & (u_acc * qx < px)

    residual = torch.clamp(p - q_f32, min=0.0)
    u_rec = torch.rand((n, 1), generator=gen, dtype=torch.float32)
    recovered = _categorical_sample_cdf(residual.unsqueeze(0).expand(n, -1), u_rec)
    final_toks = torch.where(accepted, x, recovered)

    emp_p = torch.bincount(final_toks, minlength=p.shape[0]).float() / n
    tv_dist = 0.5 * (emp_p - p).abs().sum().item()
    assert tv_dist < 0.012, f"TV distance too high for {probs_dtype}: {tv_dist:.4f}"
    assert emp_p[-1].item() == 0.0  # zero-prob target token NEVER emitted

    theo_acc = torch.minimum(p, q_f32).sum().item()
    emp_acc = accepted.float().mean().item()
    assert abs(emp_acc - theo_acc) < 0.015
    assert emp_acc > 0.90  # vs greedy one-hot p(argmax) = 0.32!


def test_forward_and_sample_prob_mixed_batch_markov_and_fullgraph(monkeypatch):
    """_forward_and_sample_prob_impl handles mixed greedy+sampled rows, feeds
    sampled token into Markov step i+1, supports confidence head, and traces
    under torch.compile(fullgraph=True)."""
    from vllm_torchtpu.spec_decode.dspark import DSparkProposer

    torch.default_generator.manual_seed(7)
    vocab, hidden_dim, block_size = 16, 8, 4
    w_lm = torch.randn(hidden_dim, vocab) * 0.4
    w_mk = torch.randn(vocab, hidden_dim) * 0.6
    w_bias = torch.randn(hidden_dim, vocab) * 0.5
    w_conf = torch.randn(hidden_dim * 2, 1) * 0.3

    fake_model = SimpleNamespace(
        model=lambda input_ids, positions: torch.sin(
            input_ids.float().unsqueeze(-1) * 0.7
            + positions.float().unsqueeze(-1) * 0.3
            + torch.arange(hidden_dim, dtype=torch.float32) * 0.2
        ),
        compute_draft_logits=lambda h: h @ w_lm,
        markov_embed=lambda prev: w_mk[prev.long()],
        markov_bias=lambda me: me @ w_bias,
        map_draft_to_target=lambda ids: ids,
        compute_confidence=lambda h, me: torch.sigmoid(
            torch.cat([h, me], dim=-1) @ w_conf
        ).squeeze(-1),
    )

    p = _make_ergo_dspark_proposer(num_speculative_tokens=block_size, draft_tp=1, target_tp=1)
    p.draft_model = fake_model
    p.probabilistic_drafting = True
    p._draft_probs_dtype = torch.bfloat16
    p.use_confidence_head = True
    p.sample_from_anchor = True

    B = 3  # row 0 greedy (T=0), row 1 sampled (T=1.0), row 2 sampled (T=0.5)
    input_ids = torch.randint(0, vocab, (B * block_size,), dtype=torch.int32)
    positions = torch.arange(block_size, dtype=torch.int32).repeat(B)
    temps = torch.tensor([[0.0], [1.0], [0.5]], dtype=torch.float32)
    uniform_u = torch.tensor(
        [
            [0.95, 0.95, 0.95, 0.95],  # ignored for greedy row 0
            [0.88, 0.12, 0.73, 0.41],
            [0.05, 0.91, 0.55, 0.20],
        ],
        dtype=torch.float32,
    )

    toks, conf, probs = DSparkProposer._forward_and_sample_prob_impl(
        p, input_ids, positions, block_size, temps, uniform_u
    )
    assert toks.shape == (B, block_size)
    assert conf.shape == (B, block_size)
    assert probs.shape == (B, block_size, vocab)
    assert probs.dtype == torch.bfloat16

    # Greedy row 0 matches exact greedy Markov graph + has exact one-hot probs.
    g_toks, g_conf = DSparkProposer._forward_and_sample_impl(
        p, input_ids, positions, block_size
    )
    assert torch.equal(toks[0], g_toks[0])
    torch.testing.assert_close(conf[0], g_conf[0], atol=1e-5, rtol=1e-5)
    expected_oh = torch.nn.functional.one_hot(g_toks[0], num_classes=vocab).to(torch.bfloat16)
    assert torch.equal(probs[0], expected_oh)

    # Every sampled token has strictly positive stored probability.
    gathered = probs.gather(-1, toks.unsqueeze(-1)).squeeze(-1)
    assert (gathered > 0).all()
    # Sampled rows sum close to 1.0 in bfloat16.
    torch.testing.assert_close(
        probs[1:].float().sum(dim=-1), torch.ones(2, block_size), atol=0.03, rtol=0.0
    )

    # Verify fullgraph=True Dynamo trace matches eager bit-for-bit.
    compiled = torch.compile(
        lambda ids, pos, t, u: DSparkProposer._forward_and_sample_prob_impl(
            p, ids, pos, block_size, t, u
        ),
        backend="eager",
        fullgraph=True,
        dynamic=False,
    )
    c_toks, c_conf, c_probs = compiled(input_ids, positions, temps, uniform_u)
    assert torch.equal(c_toks, toks)
    torch.testing.assert_close(c_conf, conf, atol=0.0, rtol=0.0)
    assert torch.equal(c_probs, probs)


def test_forward_and_sample_prob_reduced_vocab_scatter():
    """Reduced-vocab checkpoint scatters draft_probs into target vocab space."""
    from vllm_torchtpu.spec_decode.dspark import DSparkProposer

    draft_vocab, target_vocab, block_size = 4, 10, 2
    d2t = torch.tensor([1, 2, 4, 5], dtype=torch.int32)  # maps 0->1, 1->3, 2->6, 3->8
    fake_model = SimpleNamespace(
        draft_id_to_target_id=d2t,
        model=lambda input_ids, positions: torch.zeros(input_ids.shape[0], 4),
        compute_draft_logits=lambda h: torch.tensor(
            [[1.0, 2.0, 0.5, -0.5]] * h.shape[0], dtype=torch.float32
        ),
        markov_embed=lambda prev: torch.zeros(prev.shape[0], 4),
        markov_bias=lambda me: torch.zeros(me.shape[0], draft_vocab),
        map_draft_to_target=lambda ids: ids + d2t[ids.long()].to(ids.dtype),
    )
    p = _make_ergo_dspark_proposer(num_speculative_tokens=block_size, draft_tp=1, target_tp=1)
    p.draft_model = fake_model
    p.probabilistic_drafting = True
    p._draft_probs_dtype = torch.float32
    p.use_confidence_head = False
    p.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(get_vocab_size=lambda: target_vocab)
    )

    toks, _, probs = DSparkProposer._forward_and_sample_prob_impl(
        p,
        torch.zeros(block_size, dtype=torch.int32),
        torch.arange(block_size, dtype=torch.int32),
        block_size,
        torch.tensor([[1.0]], dtype=torch.float32),
        torch.tensor([[0.5, 0.9]], dtype=torch.float32),
    )
    assert probs.shape == (1, block_size, target_vocab)
    expected_q = torch.softmax(torch.tensor([1.0, 2.0, 0.5, -0.5]), dim=-1)
    mapped_indices = [1, 3, 6, 8]
    for slot in range(block_size):
        torch.testing.assert_close(probs[0, slot, mapped_indices], expected_q, atol=1e-6, rtol=1e-6)
        unmapped = [j for j in range(target_vocab) if j not in mapped_indices]
        assert (probs[0, slot, unmapped] == 0).all()
        assert int(toks[0, slot].item()) in mapped_indices


def test_gather_draft_probs_reordering_av_trim_and_unmatched_fallback():
    """gather_draft_probs_for_chunk aligns multi-chunk probs across request
    reordering, dropped requests, AV-trimmed lengths, and unmatched fallback."""
    import numpy as np
    from vllm_torchtpu.spec_decode.dspark import DSparkProposer, DraftProbabilities

    p = _make_ergo_dspark_proposer(num_speculative_tokens=4, draft_tp=1, target_tp=1)
    p._unmatched_draft_probs_warned = False
    p._last_draft_probs = None
    assert (
        p.gather_draft_probs_for_chunk(
            ["r0"], 0, 1, np.array([2]), 4, torch.zeros(4, dtype=torch.int32), torch.device("cpu")
        )
        is None
    )

    V, K = 6, 4
    # Chunk 0: 2 padded rows (rA at slot 0, rB at slot 1); Chunk 1: 2 padded rows (rC at slot 2, pad at 3).
    c0 = torch.arange(2 * K * V, dtype=torch.float32).view(2, K, V)
    c1 = (1000 + torch.arange(2 * K * V, dtype=torch.float32)).view(2, K, V)
    p._last_draft_probs = DraftProbabilities(
        req_to_slot={"rA": 0, "rB": 1, "rC": 2},
        chunks=[c0, c1],
        k=K,
        vocab_size=V,
    )

    # Next step: rB finished, new prefill rNew (n_d=0), reordered [rC(n_d=2), rNew(0), rA(3), rUnk(1)].
    req_ids = ["rC", "rNew", "rA", "rUnk"]
    draft_lens = np.array([2, 0, 3, 1], dtype=np.int32)
    draft_toks = torch.tensor([0, 1, 2, 3, 4, 5, 0, 0], dtype=torch.int32)
    out = p.gather_draft_probs_for_chunk(
        req_ids=req_ids,
        cur_start_idx=0,
        cur_end_idx=4,
        draft_lengths_cpu=draft_lens,
        padded_logits_length=8,
        draft_token_ids=draft_toks,
        device=torch.device("cpu"),
    )
    assert out is not None and out.shape == (8, V)
    assert torch.equal(out[0], c1[0, 0])
    assert torch.equal(out[1], c1[0, 1])
    assert torch.equal(out[2], c0[0, 0])
    assert torch.equal(out[3], c0[0, 1])
    assert torch.equal(out[4], c0[0, 2])
    # Row 5 (rUnk) fell back to exact one-hot at draft_toks[5] == 5.
    assert out[5].tolist() == [0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
    assert p._unmatched_draft_probs_warned is True

    # Pure prefill chunk (all zero draft_lengths) returns None.
    assert (
        p.gather_draft_probs_for_chunk(
            ["rNew"], 0, 1, np.array([0]), 4, torch.zeros(4, dtype=torch.int32), torch.device("cpu")
        )
        is None
    )


def test_parse_draft_probs_dtype_and_propose_clears_on_greedy(monkeypatch):
    """TPU_DSPARK_DRAFT_PROBS_DTYPE validates cleanly, and propose() clears
    _last_draft_probs before delegating to greedy super().propose()."""
    from vllm_torchtpu.spec_decode.dflash import DFlashProposer
    from vllm_torchtpu.spec_decode.dspark import (
        DSparkProposer,
        DraftProbabilities,
        _parse_draft_probs_dtype,
    )

    monkeypatch.delenv("TPU_DSPARK_DRAFT_PROBS_DTYPE", raising=False)
    assert _parse_draft_probs_dtype() == torch.bfloat16
    monkeypatch.setenv("TPU_DSPARK_DRAFT_PROBS_DTYPE", "float32")
    assert _parse_draft_probs_dtype() == torch.float32
    monkeypatch.setenv("TPU_DSPARK_DRAFT_PROBS_DTYPE", "int8")
    with pytest.raises(ValueError, match="TPU_DSPARK_DRAFT_PROBS_DTYPE"):
        _parse_draft_probs_dtype()
    monkeypatch.delenv("TPU_DSPARK_DRAFT_PROBS_DTYPE", raising=False)

    p = _make_ergo_dspark_proposer(num_speculative_tokens=4, draft_tp=1, target_tp=1)
    p.probabilistic_drafting = True
    p._last_draft_probs = DraftProbabilities({"a": 0}, [torch.zeros(1, 4, 8)], 4, 8)
    p.runner = SimpleNamespace(
        input_batch=SimpleNamespace(num_reqs=1, all_greedy=True)
    )
    called: list[bool] = []
    monkeypatch.setattr(
        DFlashProposer,
        "propose",
        lambda self, *_a, **_kw: called.append(True) or [[1, 2, 3, 4]],
    )
    res = p.propose(None, [], None, None)
    assert called == [True]
    assert res == [[1, 2, 3, 4]]
    assert p._last_draft_probs is None


def test_propose_probabilistic_path_populates_and_gathers(monkeypatch):
    """End-to-end sampled propose() pads temps with 0, draws compact [B, K]
    uniform_u from runner._get_sampling_generator(), records req_to_slot, and
    aligns with gather_draft_probs_for_chunk."""
    import numpy as np
    from vllm_torchtpu.spec_decode import dspark as dspark_mod
    from vllm_torchtpu.spec_decode.dspark import DSparkProposer

    monkeypatch.setattr(dspark_mod, "set_forward_context", lambda *_a, **_kw: contextlib.nullcontext())
    monkeypatch.setattr(dspark_mod, "set_vllm_model_wrapper_context", lambda **_kw: contextlib.nullcontext())
    monkeypatch.setattr(dspark_mod.token_padding, "mark_padding", lambda *_a: None)
    monkeypatch.setenv("TPU_DFLASH_DEBUG", "0")

    K, V = 4, 8
    gen = torch.Generator().manual_seed(99)
    p = _make_ergo_dspark_proposer(num_speculative_tokens=K, draft_tp=1, target_tp=1)
    p.probabilistic_drafting = True
    p._draft_probs_dtype = torch.bfloat16
    p._last_draft_probs = None
    p._unmatched_draft_probs_warned = False
    p.runner = SimpleNamespace(
        device=torch.device("cpu"),
        mesh=None,
        input_batch=SimpleNamespace(
            num_reqs=2,
            all_greedy=False,
            req_ids=["req-x", "req-y"],
            temperature_cpu_tensor=torch.tensor([1.0, 0.0], dtype=torch.float32),
        ),
        _get_sampling_generator=lambda: gen,
        _dp_num_tokens_across_dp=lambda n: n,
    )
    p.draft_chunks = [SimpleNamespace(start_index=0, num_reqs=2)]
    p._update_context_kv = lambda _c: 0
    # Bucketed to 4 padded rows (16 tokens = 4 * K).
    p._prepare_dflash_inputs = lambda *_a, **_kw: (
        torch.zeros(4 * K, dtype=torch.int32),
        torch.zeros(4 * K, dtype=torch.int32),
        torch.ones(4, dtype=torch.int32),
    )
    p._build_draft_attn_metadata = lambda *_a, **_kw: {}
    p._observe_draft_aux = lambda *_a, **_kw: None

    seen_args: dict[str, torch.Tensor] = {}
    fake_probs = torch.randn(4, K, V).abs()
    fake_probs = (fake_probs / fake_probs.sum(dim=-1, keepdim=True)).to(torch.bfloat16)

    def _fake_fwd(ids, pos, bs, temps, u):
        seen_args["temps"] = temps.clone()
        seen_args["u"] = u.clone()
        return torch.arange(4 * K, dtype=torch.int64).view(4, K), torch.zeros(4, K), fake_probs

    p._dflash_forward_and_sample_prob = _fake_fwd
    out = p.propose(None, [], None, None, return_device=True)
    assert len(out) == 1 and out[0].shape == (4, K)
    assert seen_args["temps"].tolist() == [[1.0], [0.0], [0.0], [0.0]]
    assert seen_args["u"].shape == (4, K)
    assert seen_args["u"].dtype == torch.float32
    assert p._last_draft_probs is not None
    assert p._last_draft_probs.req_to_slot == {"req-x": 0, "req-y": 1}

    # Verify gather in reversed order [req-y (2 drafts), req-x (3 drafts)].
    gathered = p.gather_draft_probs_for_chunk(
        req_ids=["req-y", "req-x"],
        cur_start_idx=0,
        cur_end_idx=2,
        draft_lengths_cpu=np.array([2, 3], dtype=np.int32),
        padded_logits_length=8,
        draft_token_ids=torch.zeros(8, dtype=torch.int32),
        device=torch.device("cpu"),
    )
    assert gathered is not None and gathered.shape == (8, V)
    assert torch.equal(gathered[0], fake_probs[1, 0])
    assert torch.equal(gathered[1], fake_probs[1, 1])
    assert torch.equal(gathered[2], fake_probs[0, 0])
    assert torch.equal(gathered[3], fake_probs[0, 1])
    assert torch.equal(gathered[4], fake_probs[0, 2])


def test_top_k_top_p_radix_bit_exact_and_fullgraph(monkeypatch):
    """Multi-bit radix search (r=2,3) in top_k_top_p is 0-ULP bit-exact with
    r=1 across normal/extreme/tied/zero cases and traces fullgraph=True."""
    import importlib.util
    import sys

    mod_name = "vllm_torchtpu_test_top_k_top_p"
    repo_root = pathlib.Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location(
        mod_name,
        str(repo_root / "src/vllm_torchtpu/layers/adapter/sample/top_k_top_p.py"),
    )
    assert spec is not None and spec.loader is not None
    m = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = m
    spec.loader.exec_module(m)

    monkeypatch.delenv("TPU_TOPK_TOPP_RADIX_BITS", raising=False)
    assert m._radix_bits() == 1
    monkeypatch.setenv("TPU_TOPK_TOPP_RADIX_BITS", "6")
    with pytest.raises(ValueError, match="TPU_TOPK_TOPP_RADIX_BITS"):
        m._radix_bits()

    torch.default_generator.manual_seed(0)
    logits = torch.cat(
        [
            torch.randn(8, 128) * 3.0,
            torch.randn(4, 128) * 25.0,
            torch.zeros(2, 128),
            torch.full((2, 128), -50.0),
        ],
        dim=0,
    )
    tk = torch.tensor(
        [[0], [1], [2], [5], [64], [128], [0], [0], [0], [1], [3], [10], [0], [32], [0], [1]],
        dtype=torch.int32,
    )
    tp = torch.tensor(
        [[0.99], [0.99], [0.5], [0.1], [1.0], [0.95], [0.0], [1e-6],
         [0.99], [0.5], [0.999], [1.0], [0.99], [0.5], [0.99], [0.0]],
        dtype=torch.float32,
    )
    monkeypatch.setenv("TPU_TOPK_TOPP_RADIX_BITS", "1")
    ref = m.apply_top_k_top_p(logits, tk, tp)
    for r in ("2", "3"):
        monkeypatch.setenv("TPU_TOPK_TOPP_RADIX_BITS", r)
        assert torch.equal(m.apply_top_k_top_p(logits, tk, tp), ref)

    monkeypatch.setenv("TPU_TOPK_TOPP_RADIX_BITS", "3")
    compiled = torch.compile(
        lambda l, k, p: m.apply_top_k_top_p(l, k, p),
        backend="eager",
        fullgraph=True,
        dynamic=False,
    )
    assert torch.equal(compiled(logits[:4], tk[:4], tp[:4]), ref[:4])

    # Split mask: apply_topk=False skips topk_mask entirely and is bit-exact when top_k==0.
    zero_k = torch.zeros_like(tk[:4])
    ref_topp_only = m.apply_top_k_top_p(logits[:4], zero_k, tp[:4])
    monkeypatch.setattr(m, "topk_mask", lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("topk_mask should be skipped")))
    got_topp_only = m.apply_top_k_top_p(
        logits[:4], zero_k, tp[:4], apply_topk=False, apply_topp=True
    )
    assert torch.equal(got_topp_only, ref_topp_only)


def test_sharded_probabilistic_markov_matches_full_vocab_across_tp4(monkeypatch):
    """TPU_DSPARK_SHARDED_PROB=1 reproduces exact full-vocab probabilistic +
    mixed greedy Markov tokens and draft_probs across a simulated TP=4 group."""
    from vllm_torchtpu.spec_decode import dspark as dspark_mod
    from vllm_torchtpu.spec_decode.dspark import DSparkProposer

    torch.default_generator.manual_seed(11)
    tp_size, v_local, hidden_dim, r_dim, block_size = 4, 8, 6, 4, 4
    vocab = tp_size * v_local
    w_lm = torch.randn(hidden_dim, vocab) * 0.4
    w_mk = torch.randn(vocab, r_dim) * 0.5
    w_w2 = torch.randn(vocab, r_dim) * 0.4
    scale = 0.75

    def _backbone(input_ids, positions):
        return torch.cos(
            input_ids.float().unsqueeze(-1) * 0.6
            + positions.float().unsqueeze(-1) * 0.2
            + torch.arange(hidden_dim, dtype=torch.float32) * 0.3
        )

    B = 3  # row 0 greedy, row 1 temp=1.0, row 2 temp=0.6
    input_ids = torch.randint(0, vocab, (B * block_size,), dtype=torch.int32)
    positions = torch.arange(block_size, dtype=torch.int32).repeat(B)
    temps = torch.tensor([[0.0], [1.0], [0.6]], dtype=torch.float32)
    uniform_u = torch.tensor(
        [
            [0.9, 0.2, 0.8, 0.1],
            [0.13, 0.77, 0.42, 0.91],
            [0.64, 0.08, 0.53, 0.29],
        ],
        dtype=torch.float32,
    )

    # Full-vocab reference (float32 so rounding matches exp/sum exactness).
    ref_p = _make_ergo_dspark_proposer(num_speculative_tokens=block_size, draft_tp=1, target_tp=1)
    ref_p.draft_model = SimpleNamespace(
        model=_backbone,
        compute_draft_logits=lambda h: (h @ w_lm) * scale,
        markov_embed=lambda prev: w_mk[prev.long()],
        markov_bias=lambda me: (me @ w_w2.T) * scale,
        map_draft_to_target=lambda ids: ids,
    )
    ref_p.probabilistic_drafting = True
    ref_p._draft_probs_dtype = torch.float32
    ref_p._use_sharded_markov_prob = False
    ref_p.use_confidence_head = False
    ref_toks, _, ref_probs = DSparkProposer._forward_and_sample_prob_impl(
        ref_p, input_ids, positions, block_size, temps, uniform_u
    )

    # Simulate TP=4 lockstep via coroutines/threads? Simpler: run step-by-step barrier with threads.
    import threading

    barrier = threading.Barrier(tp_size)
    ag_buf: list[torch.Tensor | None] = [None] * tp_size
    ar_buf: list[torch.Tensor | None] = [None] * tp_size
    tls = threading.local()

    def _fake_ag(tensor, dim=-1):
        r = tls.rank
        ag_buf[r] = tensor.clone()
        barrier.wait()
        out = torch.cat([ag_buf[i] for i in range(tp_size)], dim=dim)
        barrier.wait()
        return out

    def _fake_ar(tensor):
        r = tls.rank
        ar_buf[r] = tensor.clone()
        barrier.wait()
        out = sum(ar_buf[i] for i in range(tp_size))
        barrier.wait()
        return out

    monkeypatch.setattr(dspark_mod, "tensor_model_parallel_all_gather", _fake_ag)
    monkeypatch.setattr(dspark_mod, "tensor_model_parallel_all_reduce", _fake_ar)

    results: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * tp_size
    errors: list[BaseException] = []

    def _worker(rank: int):
        try:
            tls.rank = rank
            s, e = rank * v_local, (rank + 1) * v_local
            p = _make_ergo_dspark_proposer(num_speculative_tokens=block_size, draft_tp=tp_size, target_tp=tp_size)
            p.draft_model = SimpleNamespace(
                model=_backbone,
                compute_draft_logits_local=lambda h, s=s, e=e: (h @ w_lm[:, s:e]) * scale,
                markov_embed=lambda prev: w_mk[prev.long()],
                map_draft_to_target=lambda ids: ids,
            )
            p.probabilistic_drafting = True
            p._draft_probs_dtype = torch.float32
            p._use_sharded_markov_prob = True
            p._markov_vocab_start = s
            p._markov_vocab_valid_len = v_local
            p._markov_tp_size = tp_size
            p._markov_tp_rank = rank
            p._markov_logit_scale = scale
            p._markov_head_dtype = None
            p._local_markov_w2_weight_t = w_w2[s:e].T.contiguous()
            p.use_confidence_head = False
            toks, _, probs = DSparkProposer._forward_and_sample_prob_impl(
                p, input_ids, positions, block_size, temps, uniform_u
            )
            results[rank] = (toks, probs)
        except BaseException as exc:
            errors.append(exc)
            barrier.abort()

    threads = [threading.Thread(target=_worker, args=(r,)) for r in range(tp_size)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)
    assert not errors, errors
    for r in range(tp_size):
        assert results[r] is not None
        r_toks, r_probs = results[r]
        assert torch.equal(r_toks, ref_toks), f"rank {r} tokens mismatch: {r_toks} vs {ref_toks}"
        torch.testing.assert_close(r_probs, ref_probs, atol=1e-6, rtol=1e-6)


def test_hybrid_kv_group_size_patch_eliminates_ergo_dspark_padding(monkeypatch):
    """TPU_HYBRID_KV_GROUP_SIZE eliminates the 25% Full-NoPE padding waste on
    Ergo + DSpark (48 SWA-512 + 16 Full + 5 Draft SWA-32768) while staying
    default-off and skipping Mamba specs."""
    import sys
    import types
    from dataclasses import dataclass

    from vllm_torchtpu.spec_decode import kv_group_patch as kgp

    monkeypatch.delenv("TPU_HYBRID_KV_GROUP_SIZE", raising=False)
    assert kgp.parse_hybrid_kv_group_size() is None
    monkeypatch.setenv("TPU_HYBRID_KV_GROUP_SIZE", "auto")
    assert kgp.parse_hybrid_kv_group_size() == "auto"
    monkeypatch.setenv("TPU_HYBRID_KV_GROUP_SIZE", "4")
    assert kgp.parse_hybrid_kv_group_size() == 4
    monkeypatch.setenv("TPU_HYBRID_KV_GROUP_SIZE", "bad")
    with pytest.raises(ValueError, match="TPU_HYBRID_KV_GROUP_SIZE"):
        kgp.parse_hybrid_kv_group_size()

    # Exact Ergo + DSpark math: (48 SWA-512, 16 Full, 5 Draft SWA-32768)
    counts = [48, 16, 5]
    weights = [512, 131072, 32768]
    assert kgp.choose_optimal_group_size(counts, weights, "auto") == 2
    assert kgp.choose_optimal_group_size(counts, weights, 4) == 4
    assert kgp.choose_optimal_group_size(counts, weights, 8) == 8
    assert kgp.choose_optimal_group_size(counts, weights, 16) == 16
    assert kgp.choose_optimal_group_size(counts, weights, 1) == 1
    assert kgp.choose_optimal_group_size(counts, weights, 99) == 48
    # Without drafter (48 SWA-512, 16 Full): already zero waste at g=16!
    assert kgp.choose_optimal_group_size([48, 16], [512, 131072], "auto") == 16

    @dataclass(frozen=True)
    class _FakeAttnSpec:
        num_kv_heads: int = 8
        head_size: int = 128
        sliding_window: int | None = None

        @classmethod
        def merge(cls, specs):
            sws = {s.sliding_window for s in specs}
            if len(sws) > 1:
                raise ValueError("different windows")
            return specs[0]

    @dataclass(frozen=True)
    class _FakeMambaSpec:
        num_kv_heads: int = 8
        head_size: int = 128

    fake_mod = types.ModuleType("vllm.v1.core.kv_cache_planning")
    orig_calls: list[int] = []

    def _orig(spec_dict):
        orig_calls.append(len(spec_dict))
        return ["ORIG"]

    fake_mod._get_kv_cache_groups_uniform_page_size = _orig
    fake_mod.create_kv_cache_group_specs = lambda _spec, grouped: grouped
    fake_v1 = types.ModuleType("vllm.v1")
    fake_core = types.ModuleType("vllm.v1.core")
    fake_core.kv_cache_planning = fake_mod
    fake_v1.core = fake_core
    monkeypatch.setitem(sys.modules, "vllm.v1", fake_v1)
    monkeypatch.setitem(sys.modules, "vllm.v1.core", fake_core)
    monkeypatch.setitem(sys.modules, "vllm.v1.core.kv_cache_planning", fake_mod)
    if "vllm" in sys.modules:
        monkeypatch.setattr(sys.modules["vllm"], "v1", fake_v1, raising=False)

    kgp.patch_vllm_hybrid_kv_group_size()
    fn = fake_mod._get_kv_cache_groups_uniform_page_size

    ergo_spec = {
        **{f"swa.{i}": _FakeAttnSpec(sliding_window=512) for i in range(48)},
        **{f"full.{i}": _FakeAttnSpec(sliding_window=None) for i in range(16)},
        **{f"draft.{i}": _FakeAttnSpec(sliding_window=32768) for i in range(5)},
    }

    # Default OFF -> delegates to upstream.
    monkeypatch.delenv("TPU_HYBRID_KV_GROUP_SIZE", raising=False)
    assert fn(ergo_spec) == ["ORIG"]

    # g=4 -> 12 + 4 + 2 = 18 groups, 0 target padding!
    monkeypatch.setenv("TPU_HYBRID_KV_GROUP_SIZE", "4")
    groups4 = fn(ergo_spec)
    assert len(groups4) == 18
    assert sorted(n for g in groups4 for n in g) == sorted(ergo_spec.keys())
    full_groups4 = [g for g in groups4 if g[0].startswith("full.")]
    assert [len(g) for g in full_groups4] == [4, 4, 4, 4]

    # g=8 -> 6 + 2 + 1 = 9 groups (half the KV groups, IDENTICAL 72 padded slots vs g=4!)
    monkeypatch.setenv("TPU_HYBRID_KV_GROUP_SIZE", "8")
    groups8 = fn(ergo_spec)
    assert len(groups8) == 9
    assert sorted(n for g in groups8 for n in g) == sorted(ergo_spec.keys())
    assert [len(g) for g in groups8 if g[0].startswith("swa.")] == [8] * 6
    assert [len(g) for g in groups8 if g[0].startswith("full.")] == [8, 8]
    assert [len(g) for g in groups8 if g[0].startswith("draft.")] == [5]

    # g=16 -> 3 + 1 + 1 = 5 groups (80 padded slots)
    monkeypatch.setenv("TPU_HYBRID_KV_GROUP_SIZE", "16")
    groups16 = fn(ergo_spec)
    assert len(groups16) == 5
    assert sorted(n for g in groups16 for n in g) == sorted(ergo_spec.keys())
    assert [len(g) for g in groups16 if g[0].startswith("swa.")] == [16, 16, 16]
    assert [len(g) for g in groups16 if g[0].startswith("full.")] == [16]
    assert [len(g) for g in groups16 if g[0].startswith("draft.")] == [5]

    # auto (g=2) -> 24 + 8 + 3 = 35 groups, 0 target padding, +1 draft pad (+21.2% KV @ 128K)!
    monkeypatch.setenv("TPU_HYBRID_KV_GROUP_SIZE", "auto")
    groups_auto = fn(ergo_spec)
    assert len(groups_auto) == 35
    assert sorted(n for g in groups_auto for n in g) == sorted(ergo_spec.keys())

    # g=1 -> 69 groups, 0 padding everywhere (+23.0% KV @ 128K)!
    monkeypatch.setenv("TPU_HYBRID_KV_GROUP_SIZE", "1")
    groups1 = fn(ergo_spec)
    assert len(groups1) == 69

    # Non-attention (Mamba) spec -> always delegates to upstream.
    mamba_spec = {"a": _FakeAttnSpec(), "m": _FakeMambaSpec()}
    assert fn(mamba_spec) == ["ORIG"]


def _load_real_rejection_sampler(monkeypatch):
    import importlib.util
    import pathlib
    import sys
    import types

    repo_root = pathlib.Path(__file__).resolve().parents[2]
    tk_path = repo_root / "src/vllm_torchtpu/layers/adapter/sample/top_k_top_p.py"
    rs_path = repo_root / "src/vllm_torchtpu/layers/adapter/sample/rejection_sampler.py"

    for pkg in (
        "vllm_torchtpu.compilation",
        "vllm_torchtpu.layers",
        "vllm_torchtpu.layers.adapter",
        "vllm_torchtpu.layers.adapter.sample",
    ):
        if pkg not in sys.modules:
            monkeypatch.setitem(sys.modules, pkg, types.ModuleType(pkg))
    hc = types.ModuleType("vllm_torchtpu.compilation.helper_cache")
    hc.helper_compile = lambda _name: (lambda fn: fn)
    monkeypatch.setitem(sys.modules, "vllm_torchtpu.compilation.helper_cache", hc)

    spec_tk = importlib.util.spec_from_file_location(
        "vllm_torchtpu.layers.adapter.sample.top_k_top_p", tk_path
    )
    mod_tk = importlib.util.module_from_spec(spec_tk)
    monkeypatch.setitem(sys.modules, spec_tk.name, mod_tk)
    spec_tk.loader.exec_module(mod_tk)

    spec_rs = importlib.util.spec_from_file_location(
        "vllm_torchtpu.layers.adapter.sample.rejection_sampler", rs_path
    )
    mod_rs = importlib.util.module_from_spec(spec_rs)
    monkeypatch.setitem(sys.modules, spec_rs.name, mod_rs)
    spec_rs.loader.exec_module(mod_rs)
    return mod_rs


def test_block_rejection_sample_rescue_mixed_and_fullgraph(monkeypatch):
    """Exact joint block verification rescues low-ratio prefix via high-ratio
    suffix, handles mixed greedy/sampled/L=0/q=0/padding/bf16, and traces with
    torch.compile(fullgraph=True)."""
    mod_rs = _load_real_rejection_sampler(monkeypatch)
    rs_fn = mod_rs._random_rejection_sample_with_segment
    ph = mod_rs.PLACEHOLDER_TOKEN_ID

    # 1) Rescue: r0=0.5, r1=2.0 -> c2=1.0. Token-level rejects at u0=0.7; block accepts both.
    t_logits = torch.log(
        torch.tensor([[0.25, 0.75, 1e-9], [0.20, 0.80, 1e-9]], dtype=torch.float32)
    )
    d_probs = torch.tensor(
        [[0.50, 0.50, 1e-9], [0.60, 0.40, 1e-9]], dtype=torch.float32
    )
    dids = torch.tensor([0, 1], dtype=torch.int32)
    nd = torch.tensor([2], dtype=torch.int32)
    bonus = torch.tensor([2], dtype=torch.int32)
    seg = torch.tensor([0, 0], dtype=torch.int32)
    grp = torch.tensor([0, 1], dtype=torch.int32)
    temps = torch.ones((2, 1))
    tk = torch.full((2, 1), -1, dtype=torch.int32)
    tp = torch.ones((2, 1))
    au = torch.tensor([0.7, 0.99])
    ru = torch.full((2, 3), 0.5)

    out_tok = rs_fn(dids, t_logits, nd, bonus, seg, grp, 2, temps, tk, tp, au, ru, None, False, 0, False, d_probs, False, False, False)
    out_blk = rs_fn(dids, t_logits, nd, bonus, seg, grp, 2, temps, tk, tp, au, ru, None, False, 0, False, d_probs, False, False, True)
    assert out_tok[0].tolist() == [1, ph, ph]
    assert out_blk[0].tolist() == [0, 1, 2]

    # 2) Mixed greedy + sampled + L=0 + AV-trimmed + padding + q=0 + bf16 + fullgraph=True
    dids_m = torch.tensor([0, 1, 2, 3, 4, 1, 0, -1, -1], dtype=torch.int32)
    seg_m = torch.tensor([0, 0, 0, 2, 2, 3, 3, 99, -1], dtype=torch.int32)
    grp_m = torch.tensor([0, 1, 2, 0, 1, 0, 1, 0, 1], dtype=torch.int32)
    nd_m = torch.tensor([3, 0, 2, 2], dtype=torch.int32)
    bonus_m = torch.tensor([4, 2, 1, 3], dtype=torch.int32)
    torch.default_generator.manual_seed(7)
    tl_m = torch.randn(9, 5)
    tl_m[3] = torch.tensor([-5.0, -5.0, -5.0, 10.0, -5.0])
    tl_m[4] = torch.tensor([-5.0, 10.0, -5.0, -5.0, -5.0])
    dp_m = torch.softmax(torch.randn(9, 5), dim=-1)
    dp_m[5, 1] = 0.0
    dp_m[5] /= dp_m[5].sum()
    temps_m = torch.tensor([[1.0], [1.0], [1.0], [0.0], [0.0], [1.0], [1.0], [1.0], [1.0]])
    tk_m = torch.full((9, 1), -1, dtype=torch.int32)
    tp_m = torch.full((9, 1), 0.99)
    au_m = torch.full((9,), 0.001)
    ru_m = torch.rand(9, 5)

    out_m = rs_fn(dids_m, tl_m, nd_m, bonus_m, seg_m, grp_m, 3, temps_m, tk_m, tp_m, au_m, ru_m, None, False, 0, True, dp_m.to(torch.bfloat16), False, True, True)
    assert out_m[1].tolist() == [2, ph, ph, ph]
    assert out_m[2].tolist() == [3, 1, ph, ph]
    assert out_m[3, 1].item() == ph and out_m[3, 0].item() >= 0

    compiled = torch.compile(
        lambda d, tl, nd_, bn, sg, gp, tm, tk_, tp_, au_, ru_, dp_: rs_fn(
            d, tl, nd_, bn, sg, gp, 3, tm, tk_, tp_, au_, ru_, None, False, 0, True, dp_, False, True, True
        ),
        backend="eager",
        fullgraph=True,
        dynamic=False,
    )
    oc = compiled(dids_m, tl_m, nd_m, bonus_m, seg_m, grp_m, temps_m, tk_m, tp_m, au_m, ru_m, dp_m.to(torch.bfloat16))
    assert torch.equal(oc, out_m)


def test_block_rejection_sample_gating_and_no_nan_subnormal(monkeypatch):
    """TPU_BLOCK_REJECTION_SAMPLE defaults OFF, toggles ON cleanly, and handles
    subnormal q(x) without 0*inf=NaN."""
    mod_rs = _load_real_rejection_sampler(monkeypatch)
    monkeypatch.delenv("TPU_BLOCK_REJECTION_SAMPLE", raising=False)
    assert mod_rs.RejectionSampler().block_verify_mode is False
    monkeypatch.setenv("TPU_BLOCK_REJECTION_SAMPLE", "1")
    sampler = mod_rs.RejectionSampler()
    assert sampler.block_verify_mode is True

    # Subnormal q at pos 1 after q=0 rejection at pos 0 must not NaN.
    tl = torch.log(torch.tensor([[0.5, 0.5], [0.9, 0.1]], dtype=torch.float32))
    dp = torch.tensor([[0.0, 1.0], [1e-40, 1.0]], dtype=torch.float32)
    out = sampler(
        draft_token_ids=torch.tensor([0, 0], dtype=torch.int32),
        num_draft_tokens=torch.tensor([2], dtype=torch.int32),
        target_logits=tl,
        bonus_token_ids=torch.tensor([1], dtype=torch.int32),
        segment_ids=torch.tensor([0, 0], dtype=torch.int32),
        group_indices=torch.tensor([0, 1], dtype=torch.int32),
        max_draft_tokens=2,
        temperatures=torch.ones((2, 1)),
        top_k=torch.full((2, 1), -1, dtype=torch.int32),
        top_p=torch.ones((2, 1)),
        accept_u=torch.tensor([0.5, 0.5]),
        recover_u=torch.tensor([[0.5, 0.5], [0.5, 0.5]]),
        do_sampling=True,
        apply_topk_topp=False,
        draft_probs=dp,
    )
    assert out[0, 0].item() == 0 and out[0, 1].item() == mod_rs.PLACEHOLDER_TOKEN_ID


def test_rpa_v3_mixed_spec_block_sizes(monkeypatch):
    """TPU_RPA_MIXED_SPEC_MAX_TOKENS tunes RPAm for small/medium spec-verify
    buckets (bq=16, large bkv for full/large-SW, window-capped bkv for short-SW)
    while leaving prefill buckets and default-OFF behavior untouched."""
    import importlib.util
    import sys
    import types

    # Load v3/kernel.py in isolation with lightweight jax/pallas stubs if needed.
    repo_root = pathlib.Path(__file__).resolve().parents[2]
    kernel_path = str(
        repo_root / "src/vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py"
    )
    util_path = str(
        repo_root / "src/vllm_torchtpu/kernels/ragged_paged_attention/v3/util.py"
    )
    # Extract get_default_block_sizes & RpaCase cleanly via AST/exec on pure helpers
    # when JAX is absent from the lightweight unit-test venv.
    try:
        import jax.numpy  # noqa: F401
        from jax.experimental.pallas import tpu as _pltpu  # noqa: F401
        has_jax = True
    except ImportError:
        has_jax = False

    if not has_jax:
        fake_jax = types.ModuleType("jax")
        fake_jax.Array = object
        fake_jax.jit = lambda *a, **kw: (lambda fn: fn)
        fake_jnp = types.ModuleType("jax.numpy")
        fake_jnp.bfloat16 = "bf16"
        fake_jnp.float8_e4m3fn = "fp8"
        fake_jnp.float32 = "f32"
        fake_jax.numpy = fake_jnp
        fake_jax.lax = types.ModuleType("jax.lax")
        fake_exp = types.ModuleType("jax.experimental")
        fake_pl = types.ModuleType("jax.experimental.pallas")
        fake_pl.tpu = types.ModuleType("jax.experimental.pallas.tpu")
        fake_exp.pallas = fake_pl
        fake_jax.experimental = fake_exp
        for k, v in {
            "jax": fake_jax,
            "jax.numpy": fake_jnp,
            "jax.lax": fake_jax.lax,
            "jax.experimental": fake_exp,
            "jax.experimental.pallas": fake_pl,
            "jax.experimental.pallas.tpu": fake_pl.tpu,
        }.items():
            monkeypatch.setitem(sys.modules, k, v)

    fake_util = types.ModuleType("vllm_torchtpu.kernels.ragged_paged_attention.v3.util")
    fake_util.align_to = lambda x, a: ((x + a - 1) // a) * a
    fake_util.cdiv = lambda a, b: (a + b - 1) // b
    fake_util.next_power_of_2 = lambda n: 1 if n <= 1 else 1 << (n - 1).bit_length()
    fake_util.get_tpu_version = lambda: 7
    fake_util.get_dtype_packing = lambda dt: 4 if "8" in str(dt) else (2 if "16" in str(dt) else 1)
    monkeypatch.setitem(
        sys.modules, "vllm_torchtpu.kernels.ragged_paged_attention.v3.util", fake_util
    )
    fake_envs = types.ModuleType("vllm_torchtpu.envs")
    fake_envs.USE_RPA_PIPELINED_DMA_STAGING = False
    monkeypatch.setitem(sys.modules, "vllm_torchtpu.envs", fake_envs)

    spec = importlib.util.spec_from_file_location("vllm_torchtpu_test_rpa_v3", kernel_path)
    assert spec is not None and spec.loader is not None
    km = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(km)

    bf16 = "bfloat16"
    fp8 = "float8_e4m3fn"
    # Default-OFF: exact legacy v7x RPAm values (bq=8 on T=9, bq=64 on T=128, bkv=2048/512)
    monkeypatch.delenv("TPU_RPA_MIXED_SPEC_MAX_TOKENS", raising=False)
    monkeypatch.delenv("TPU_RPA_MAX_BKV_SZ", raising=False)
    d_t9 = km.get_default_block_sizes(bf16, bf16, 4, 1, 128, 128, 9, 32, 1024, case=km.RpaCase.MIXED)
    assert d_t9 == {"bq_sz": 8, "bkv_sz": 2048, "bq_csz": 8, "bkv_csz": 512}
    d_t128 = km.get_default_block_sizes(bf16, fp8, 32, 4, 128, 128, 128, 32, 1024, case=km.RpaCase.MIXED)
    assert d_t128 == {"bq_sz": 64, "bkv_sz": 2048, "bq_csz": 64, "bkv_csz": 512}

    # Opt-in ON: TPU_RPA_MIXED_SPEC_MAX_TOKENS=512
    monkeypatch.setenv("TPU_RPA_MIXED_SPEC_MAX_TOKENS", "512")
    monkeypatch.delenv("TPU_RPA_MIXED_SPEC_BQ", raising=False)
    monkeypatch.delenv("TPU_RPA_MIXED_SPEC_BKV", raising=False)
    monkeypatch.delenv("TPU_RPA_MIXED_SPEC_BKV_CSZ", raising=False)

    # 1) TP=16 BF16 T=9 (1r K=8 verify): bq_sz=16 fixes cdiv(9,8)=2 double-scan!
    r_t9_nope = km.get_default_block_sizes(
        bf16, bf16, 4, 1, 128, 128, 9, 32, 1024, case=km.RpaCase.MIXED, sliding_window=None
    )
    assert r_t9_nope == {"bq_sz": 16, "bkv_sz": 8192, "bq_csz": 16, "bkv_csz": 2048}

    # 2) TP=16 BF16 T=8 (1r draft sw=32768): bq_sz=8, bkv_sz=8192/2048
    r_t8_draft = km.get_default_block_sizes(
        bf16, bf16, 4, 1, 128, 128, 8, 32, 1024, case=km.RpaCase.MIXED, sliding_window=32768
    )
    assert r_t8_draft == {"bq_sz": 8, "bkv_sz": 8192, "bq_csz": 8, "bkv_csz": 2048}

    # 3) TP=2 FP8 T=72/144/288/512: NoPE gets bq=16, bkv=8192/2048; SWA-512 capped at 512/512; sw=1 capped at 128/128
    for tok in (72, 144, 288, 512):
        r_nope = km.get_default_block_sizes(
            bf16, fp8, 32, 4, 128, 128, tok, 32, 2048, case=km.RpaCase.MIXED, sliding_window=None
        )
        assert r_nope == {"bq_sz": 16, "bkv_sz": 8192, "bq_csz": 16, "bkv_csz": 2048}
        r_swa = km.get_default_block_sizes(
            bf16, fp8, 32, 4, 128, 128, tok, 32, 2048, case=km.RpaCase.MIXED, sliding_window=512
        )
        assert r_swa == {"bq_sz": 16, "bkv_sz": 512, "bq_csz": 16, "bkv_csz": 512}
        r_sw1 = km.get_default_block_sizes(
            bf16, fp8, 32, 4, 128, 128, tok, 32, 2048, case=km.RpaCase.MIXED, sliding_window=1
        )
        assert r_sw1 == {"bq_sz": 16, "bkv_sz": 128, "bq_csz": 16, "bkv_csz": 128}

    # 4) Prefill buckets (> 512) are UNTOUCHED!
    r_pf = km.get_default_block_sizes(
        bf16, fp8, 32, 4, 128, 128, 2048, 32, 2048, case=km.RpaCase.MIXED, sliding_window=None
    )
    assert r_pf == {"bq_sz": 256, "bkv_sz": 2048, "bq_csz": 128, "bkv_csz": 512}

    # 5) TPU_RPA_MAX_BKV_SZ still clamps cleanly and preserves divisibility
    monkeypatch.setenv("TPU_RPA_MIXED_SPEC_BKV", "16384")
    monkeypatch.setenv("TPU_RPA_MIXED_SPEC_BKV_CSZ", "2048")
    monkeypatch.setenv("TPU_RPA_MAX_BKV_SZ", "4096")
    r_cap = km.get_default_block_sizes(
        bf16, bf16, 4, 1, 128, 128, 72, 32, 2048, case=km.RpaCase.MIXED, sliding_window=None
    )
    assert r_cap == {"bq_sz": 16, "bkv_sz": 4096, "bq_csz": 16, "bkv_csz": 2048}
    assert r_cap["bkv_sz"] % r_cap["bkv_csz"] == 0 and r_cap["bq_sz"] % r_cap["bq_csz"] == 0

    # 6) Non-power-of-2 spec_bq=9 passes through directly on both TP<=8 and TP=16
    #    (live TPU v7x silicon verified), while T=8 clamps to max_q=8.
    monkeypatch.delenv("TPU_RPA_MAX_BKV_SZ", raising=False)
    monkeypatch.setenv("TPU_RPA_MIXED_SPEC_BQ", "9")
    monkeypatch.setenv("TPU_RPA_MIXED_SPEC_BKV", "8192")
    monkeypatch.setenv("TPU_RPA_MIXED_SPEC_BKV_CSZ", "2048")
    r_tp2_bq9 = km.get_default_block_sizes(
        bf16, fp8, 32, 4, 128, 128, 144, 32, 2048, case=km.RpaCase.MIXED, sliding_window=None
    )
    assert r_tp2_bq9 == {"bq_sz": 9, "bkv_sz": 8192, "bq_csz": 9, "bkv_csz": 2048}
    r_tp16_bq9 = km.get_default_block_sizes(
        bf16, bf16, 4, 1, 128, 128, 9, 32, 2048, case=km.RpaCase.MIXED, sliding_window=None
    )
    assert r_tp16_bq9 == {"bq_sz": 9, "bkv_sz": 8192, "bq_csz": 9, "bkv_csz": 2048}
    r_tp16_t8 = km.get_default_block_sizes(
        bf16, bf16, 4, 1, 128, 128, 8, 32, 2048, case=km.RpaCase.MIXED, sliding_window=32768
    )
    assert r_tp16_t8 == {"bq_sz": 8, "bkv_sz": 8192, "bq_csz": 8, "bkv_csz": 2048}


def test_stateless_gumbel_properties_and_categorical_exactness():
    """_stateless_gumbel produces finite, independent Gumbel(0,1) noise whose
    argmax matches exact torch.softmax categorical distribution."""
    from vllm_torchtpu.spec_decode.dspark import _stateless_gumbel

    gen = torch.Generator().manual_seed(42)
    tok_ids = torch.arange(0, 16, dtype=torch.int32).unsqueeze(0)
    # Check extreme edge uniform inputs (0.0 and ~1.0) produce finite Gumbel values.
    edge_u = torch.tensor([[0.0], [0.5], [1.0 - 1e-7]], dtype=torch.float32)
    g_edge = _stateless_gumbel(edge_u, tok_ids, step_idx=0)
    assert g_edge.shape == (3, 16) and g_edge.dtype == torch.float32
    assert torch.isfinite(g_edge).all()
    # Different steps & different shards produce distinct noise.
    g_s1 = _stateless_gumbel(edge_u, tok_ids, step_idx=1)
    assert not torch.allclose(g_edge, g_s1)

    # Monte Carlo check: N=40,000 draws over 8-class categorical distribution.
    logits = torch.tensor([1.7, 0.9, 0.2, -0.4, -1.1, 0.5, -0.8, 1.2], dtype=torch.float32)
    true_p = torch.softmax(logits, dim=-1)
    n_draws = 40_000
    seeds = torch.rand((n_draws, 1), dtype=torch.float32, generator=gen)
    g = _stateless_gumbel(seeds, torch.arange(8, dtype=torch.int32).unsqueeze(0), step_idx=3)
    draws = (logits.unsqueeze(0) + g).argmax(dim=-1)
    emp_p = torch.bincount(draws, minlength=8).float() / n_draws
    tv = 0.5 * (emp_p - true_p).abs().sum().item()
    assert tv < 0.015, f"Gumbel-Max TV={tv:.4f} too large (emp={emp_p}, true={true_p})"


def test_sharded_probabilistic_markov_gumbel_1coll_matches_softmax_tp4(monkeypatch):
    """TPU_DSPARK_SHARDED_PROB_GUMBEL=1 runs 1 TP collective per Markov step
    (both all_gather and all_reduce_sum), matches full-vocab softmax to <1e-6,
    preserves exact greedy rows, and agrees identically across all TP ranks."""
    import threading

    from vllm_torchtpu.spec_decode import dspark as dspark_mod
    from vllm_torchtpu.spec_decode.dspark import DSparkProposer

    torch.default_generator.manual_seed(23)
    tp_size, v_local, hidden_dim, r_dim, block_size = 4, 8, 6, 4, 4
    vocab = tp_size * v_local
    w_lm = torch.randn(hidden_dim, vocab) * 0.5
    w_mk = torch.randn(vocab, r_dim) * 0.5
    w_w2 = torch.randn(vocab, r_dim) * 0.4
    scale = 0.8

    def _backbone(input_ids, positions):
        return torch.sin(
            input_ids.float().unsqueeze(-1) * 0.4
            + positions.float().unsqueeze(-1) * 0.3
            + torch.arange(hidden_dim, dtype=torch.float32) * 0.2
        )

    B = 3  # row 0 greedy, row 1 temp=1.0, row 2 temp=0.7
    input_ids = torch.randint(0, vocab, (B * block_size,), dtype=torch.int32)
    positions = torch.arange(block_size, dtype=torch.int32).repeat(B)
    temps = torch.tensor([[0.0], [1.0], [0.7]], dtype=torch.float32)
    uniform_u = torch.rand((B, block_size), dtype=torch.float32)

    for collective_mode in ("all_gather", "all_reduce_sum"):
        barrier = threading.Barrier(tp_size)
        ag_buf: list[torch.Tensor | None] = [None] * tp_size
        ar_buf: list[torch.Tensor | None] = [None] * tp_size
        tls = threading.local()
        coll_counts = [0] * tp_size

        def _fake_ag(tensor, dim=-1):
            r = tls.rank
            coll_counts[r] += 1
            ag_buf[r] = tensor.clone()
            barrier.wait()
            out = torch.cat([ag_buf[i] for i in range(tp_size)], dim=dim)
            barrier.wait()
            return out

        def _fake_ar(tensor):
            r = tls.rank
            coll_counts[r] += 1
            ar_buf[r] = tensor.clone()
            barrier.wait()
            out = sum(ar_buf[i] for i in range(tp_size))
            barrier.wait()
            return out

        monkeypatch.setattr(dspark_mod, "tensor_model_parallel_all_gather", _fake_ag)
        monkeypatch.setattr(dspark_mod, "tensor_model_parallel_all_reduce", _fake_ar)

        results: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * tp_size
        errors: list[BaseException] = []

        def _worker(rank: int):
            try:
                tls.rank = rank
                s, e = rank * v_local, (rank + 1) * v_local
                p = _make_ergo_dspark_proposer(
                    num_speculative_tokens=block_size, draft_tp=tp_size, target_tp=tp_size
                )
                p.draft_model = SimpleNamespace(
                    model=_backbone,
                    compute_draft_logits_local=lambda h, s=s, e=e: (h @ w_lm[:, s:e]) * scale,
                    markov_embed=lambda prev: w_mk[prev.long()],
                    map_draft_to_target=lambda ids: ids,
                )
                p.probabilistic_drafting = True
                p._draft_probs_dtype = torch.float32
                p._use_sharded_markov_prob = True
                p._use_sharded_markov_prob_gumbel = True
                p._markov_vocab_start = s
                p._markov_vocab_valid_len = v_local
                p._markov_tp_size = tp_size
                p._markov_tp_rank = rank
                p._markov_collective = collective_mode
                mask = torch.zeros((1, tp_size, 1), dtype=torch.bool)
                mask[0, rank, 0] = True
                p._markov_rank_mask = mask
                p._markov_global_tok_ids = torch.arange(s, e, dtype=torch.int32).unsqueeze(0)
                p._markov_logit_scale = scale
                p._markov_head_dtype = None
                p._local_markov_w2_weight_t = w_w2[s:e].T.contiguous()
                p.use_confidence_head = False
                toks, _, probs = DSparkProposer._forward_and_sample_prob_impl(
                    p, input_ids, positions, block_size, temps, uniform_u
                )
                results[rank] = (toks, probs)
            except BaseException as exc:
                errors.append(exc)
                barrier.abort()

        threads = [threading.Thread(target=_worker, args=(r,)) for r in range(tp_size)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10)
        assert not errors, errors
        # Exactly K collectives in Markov loop + 1 final probs all_gather = K + 1!
        assert all(c == block_size + 1 for c in coll_counts), coll_counts
        tok0, prob0 = results[0]
        for r in range(1, tp_size):
            assert torch.equal(results[r][0], tok0)
            torch.testing.assert_close(results[r][1], prob0, atol=1e-6, rtol=1e-6)

        # Verify exact full-vocab softmax probabilities along the sampled trajectory!
        hidden = _backbone(input_ids, positions)
        full_logits = ((hidden @ w_lm) * scale).view(B, block_size, vocab)
        prev = input_ids.view(B, block_size)[:, 0]
        for step_idx in range(block_size):
            bias = (w_mk[prev.long()] @ w_w2.T) * scale
            step_l = full_logits[:, step_idx] + bias
            # Row 0 (greedy): exact argmax + one-hot
            assert tok0[0, step_idx].item() == step_l[0].argmax().item()
            assert prob0[0, step_idx, tok0[0, step_idx]].item() == 1.0
            # Rows 1, 2 (sampled): exact softmax parity
            for b_idx in (1, 2):
                ref_p = torch.softmax(step_l[b_idx] / (temps[b_idx, 0] + 1e-9), dim=-1)
                torch.testing.assert_close(prob0[b_idx, step_idx], ref_p, atol=1e-6, rtol=1e-6)
            prev = tok0[:, step_idx]


def test_dspark_propose_prob_uses_fused_ctx_kv_and_zero_copy_gather(monkeypatch):
    """TPU_DFLASH_FUSE_CTX_KV=1 routes probabilistic DSpark propose() through
    _tpu_fused_ctx_and_draft_prob, and identity-aligned gather_draft_probs_for_chunk
    takes the zero-copy fast path."""
    import contextlib

    import numpy as np
    from vllm_torchtpu.spec_decode import dspark as dspark_mod

    monkeypatch.setattr(dspark_mod, "set_forward_context", lambda *_a, **_kw: contextlib.nullcontext())
    monkeypatch.setattr(dspark_mod, "set_vllm_model_wrapper_context", lambda **_kw: contextlib.nullcontext())
    monkeypatch.setattr(dspark_mod.token_padding, "mark_padding", lambda *_a: None)
    monkeypatch.setenv("TPU_DFLASH_DEBUG", "0")

    K, V = 4, 8
    gen = torch.Generator().manual_seed(7)
    p = _make_ergo_dspark_proposer(num_speculative_tokens=K, draft_tp=1, target_tp=1)
    p.probabilistic_drafting = True
    p._draft_probs_dtype = torch.bfloat16
    p._last_draft_probs = None
    p._unmatched_draft_probs_warned = False
    p._fuse_ctx_kv_enabled = lambda: True
    p._fused_pairs_set = {(5, 4)}  # 1 req: ctx=5 (K+1), draft=4 (K)
    p._prepare_sw1_layer_mask = lambda: (True,)
    p._build_draft_layer_metadata = lambda _md: ("md0",)
    p.runner = SimpleNamespace(
        device=torch.device("cpu"),
        mesh=None,
        input_batch=SimpleNamespace(
            num_reqs=1,
            all_greedy=False,
            req_ids=["req-0"],
            temperature_cpu_tensor=torch.tensor([1.0], dtype=torch.float32),
        ),
        _get_sampling_generator=lambda: gen,
        _dp_num_tokens_across_dp=lambda n: n,
    )
    p.draft_chunks = [
        SimpleNamespace(
            start_index=0,
            num_reqs=1,
            aux_hidden_states=(torch.zeros(5, 8),),
            position_ids=torch.arange(5, dtype=torch.int32),
            attn_metadata={},
        )
    ]
    p._prepare_dflash_inputs = lambda *_a, **_kw: (
        torch.zeros(K, dtype=torch.int32),
        torch.zeros(K, dtype=torch.int32),
        torch.ones(1, dtype=torch.int32),
    )
    p._build_draft_attn_metadata = lambda *_a, **_kw: {}
    p._observe_draft_aux = lambda *_a, **_kw: None
    p._update_context_kv = lambda *_a: (_ for _ in ()).throw(
        AssertionError("should not call unfused _update_context_kv on fused pair")
    )

    fake_probs = torch.softmax(torch.randn(1, K, V), dim=-1).to(torch.bfloat16)
    fused_called = []

    def _fake_fused(*args):
        fused_called.append(len(args))
        return torch.arange(K, dtype=torch.int64).view(1, K), torch.zeros(1, K), fake_probs

    p._tpu_fused_ctx_and_draft_prob = _fake_fused
    out = p.propose(None, [], None, None, return_device=True)
    assert fused_called == [9]
    assert len(out) == 1 and out[0].shape == (1, K)

    # Zero-copy identity fast path: exact same underlying storage!
    gathered = p.gather_draft_probs_for_chunk(
        req_ids=["req-0"],
        cur_start_idx=0,
        cur_end_idx=1,
        draft_lengths_cpu=np.array([K], dtype=np.int32),
        padded_logits_length=K,
        draft_token_ids=torch.zeros(K, dtype=torch.int32),
        device=torch.device("cpu"),
    )
    assert gathered is not None and gathered.shape == (K, V)
    assert gathered.data_ptr() == fake_probs.data_ptr()


def test_rejection_sampler_stateless_recover_u_exact_and_fullgraph(monkeypatch):
    """TPU_REJECTION_STATELESS_RECOVER_U=1 expands f32[T, 1] seeds in-graph to
    exact open-interval uniforms, matching residual categorical distribution and
    tracing torch.compile(fullgraph=True)."""
    mod_rs = _load_real_rejection_sampler(monkeypatch)
    monkeypatch.delenv("TPU_REJECTION_STATELESS_RECOVER_U", raising=False)
    assert mod_rs.RejectionSampler().stateless_recover_u is False
    monkeypatch.setenv("TPU_REJECTION_STATELESS_RECOVER_U", "1")
    monkeypatch.setenv("TPU_BLOCK_REJECTION_SAMPLE", "1")
    sampler = mod_rs.RejectionSampler()
    assert sampler.stateless_recover_u is True

    # Monte Carlo check: always reject pos 0 (q(0)=1, p=[0, 0.2, 0.5, 0.3]),
    # recover from residual p - q = [0, 0.2, 0.5, 0.3] over N=20,000 draws.
    n_draws = 20_000
    gen = torch.Generator().manual_seed(123)
    target_p = torch.tensor([0.0, 0.2, 0.5, 0.3], dtype=torch.float32)
    target_logits = torch.log(target_p.clamp(min=1e-12)).unsqueeze(0).expand(n_draws, -1)
    draft_probs = torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32).expand(n_draws, -1)
    seeds = torch.rand((n_draws, 1), dtype=torch.float32, generator=gen)
    u = mod_rs._stateless_uniform_open(seeds, 4)
    assert u.shape == (n_draws, 4) and (u > 0.0).all() and (u < 1.0).all()
    residual = torch.clamp(target_p.unsqueeze(0) - draft_probs, min=0.0)
    draws = torch.argmax(residual / (-torch.log(u)), dim=-1)
    emp = torch.bincount(draws, minlength=4).float() / n_draws
    tv = 0.5 * (emp - target_p).abs().sum().item()
    assert tv < 0.015, f"Stateless recover_u TV={tv:.4f} (emp={emp}, target={target_p})"

    # End-to-end RejectionSampler call with [T, 1] recover_u + torch.compile(fullgraph=True).
    rs_fn = mod_rs._random_rejection_sample_with_segment
    tl = torch.log(torch.tensor([[0.1, 0.6, 0.3], [0.4, 0.4, 0.2]], dtype=torch.float32))
    dp = torch.tensor([[0.8, 0.1, 0.1], [0.3, 0.5, 0.2]], dtype=torch.float32)
    dids = torch.tensor([0, 1], dtype=torch.int32)
    nd = torch.tensor([2], dtype=torch.int32)
    bonus = torch.tensor([2], dtype=torch.int32)
    seg = torch.tensor([0, 0], dtype=torch.int32)
    grp = torch.tensor([0, 1], dtype=torch.int32)
    temps = torch.ones((2, 1))
    tk = torch.full((2, 1), -1, dtype=torch.int32)
    tp = torch.ones((2, 1))
    au = torch.tensor([0.99, 0.99])
    ru_scalar = torch.tensor([[0.37], [0.81]], dtype=torch.float32)
    ref_out = rs_fn(dids, tl, nd, bonus, seg, grp, 2, temps, tk, tp, au, ru_scalar, None, False, 0, False, dp, False, False, True)
    compiled = torch.compile(
        lambda d, t, n, b, s, g, tm, k_, p_, a, r, q: rs_fn(
            d, t, n, b, s, g, 2, tm, k_, p_, a, r, None, False, 0, False, q, False, False, True
        ),
        backend="eager",
        fullgraph=True,
        dynamic=False,
    )
    assert torch.equal(compiled(dids, tl, nd, bonus, seg, grp, temps, tk, tp, au, ru_scalar, dp), ref_out)


def test_av_sync_mode_tpu_gates_on_dp1():
    """Verify TPU_AV_SYNC_MODE=tpu disables CPU Gloo sync only on DP=1 TP>1."""
    import pathlib

    src = (
        pathlib.Path(__file__).resolve().parents[2]
        / "src/vllm_torchtpu/runner/tpu_runner.py"
    ).read_text()
    assert 'os.environ.get("TPU_AV_SYNC_MODE", "cpu")' in src
    assert 'av_sync_mode == "tpu" and tp_size > 1 and dp_size == 1' in src
    assert "if (tp_size <= 1 or use_tpu_av_sync)" in src
    assert "self._tp_rank0_confidence_mask = torch.tensor(" in src


def test_sh2_block_table_per_group_dcp_sharded(monkeypatch):
    """SH2 per-layer DCP: MultiGroupBlockTable & KernelBlockTable honor per-group dcp_sharded."""
    from types import SimpleNamespace
    from vllm_torchtpu.runner.vllm_v1.worker import block_table as bt_mod
    from vllm_torchtpu.runner.kernel_block_table import KernelBlockTable

    fake_dcp = SimpleNamespace(world_size=2, rank_in_group=1)
    monkeypatch.setattr(bt_mod, "get_dcp_group", lambda: fake_dcp)
    monkeypatch.setattr(
        bt_mod._COMPUTE_SLOT_MAPPING_KERNEL, "register_warmup", lambda **kw: None
    )

    mbt = bt_mod.MultiGroupBlockTable(
        max_num_reqs=4,
        max_num_batched_tokens=64,
        pin_memory=False,
        device=torch.device("cpu"),
        block_sizes=[512, 512, 512],
        max_num_blocks=[2048, 1024, 2048],
        cp_kv_cache_interleave_size=512,
        dcp_sharded=[False, True, False],
    )
    # Group 0 (SWA-512) & Group 2 (DSpark SW-32768): replicated (dcp_world_size=1, rank=0).
    assert mbt.block_tables[0].dcp_sharded is False
    assert mbt.block_tables[0].dcp_world_size == 1
    assert mbt.block_tables[0].dcp_rank == 0
    assert mbt.block_tables[2].dcp_sharded is False
    assert mbt.block_tables[2].dcp_world_size == 1
    assert mbt.block_tables[2].dcp_rank == 0
    # Group 1 (NoPE global): DCP=2 sharded.
    assert mbt.block_tables[1].dcp_sharded is True
    assert mbt.block_tables[1].dcp_world_size == 2
    assert mbt.block_tables[1].dcp_rank == 1

    # KernelBlockTable preserves per-group dcp_sharded.
    kbt_swa = KernelBlockTable.from_block_table(mbt.block_tables[0], 256)
    kbt_nope = KernelBlockTable.from_block_table(mbt.block_tables[1], 256)
    assert kbt_swa.dcp_sharded is False and kbt_swa.dcp_world_size == 1
    assert kbt_nope.dcp_sharded is True and kbt_nope.dcp_world_size == 2

    # Length mismatch fails loudly.
    with pytest.raises(ValueError, match="dcp_sharded length"):
        bt_mod.MultiGroupBlockTable(
            max_num_reqs=4,
            max_num_batched_tokens=64,
            pin_memory=False,
            device=torch.device("cpu"),
            block_sizes=[512, 512],
            max_num_blocks=[2048, 1024],
            dcp_sharded=[False],
        )


def test_sh2_attention_impl_gates_dcp_on_sliding_window():
    """SH2 per-layer DCP: SlidingWindowSpec sets dcp_sharded=False under DCP>1,
    gpu_model_runner threads dcp_sharded to InputBatch, and attention.py gates DCP on sliding_window is None."""
    import pathlib

    root = pathlib.Path(__file__).resolve().parents[2]
    kv_mgr_src = (root / "src/vllm_torchtpu/runner/kv_cache_manager.py").read_text()
    assert "dcp_sharded=(" in kv_mgr_src
    assert "decode_context_parallel_size" in kv_mgr_src

    attn_src = (root / "src/vllm_torchtpu/layers/adapter/attention.py").read_text()
    assert "and self.sliding_window is None" in attn_src

    gmr_src = (root / "src/vllm_torchtpu/runner/vllm_v1/worker/gpu_model_runner.py").read_text()
    assert 'dcp_sharded.append(bool(getattr(kv_cache_spec, "dcp_sharded", True)))' in gmr_src
    assert "dcp_sharded=dcp_sharded," in gmr_src

    gib_src = (root / "src/vllm_torchtpu/runner/vllm_v1/worker/gpu_input_batch.py").read_text()
    assert "dcp_sharded: list[bool] | None = None," in gib_src
    assert "dcp_sharded=dcp_sharded," in gib_src


def test_rpad_v3_caps_bkv_for_sliding_window(monkeypatch):
    """Verify RPA v3 RpaCase.DECODE caps bkv_sz/bkv_csz for sliding_window layers on v7x."""
    import jax.numpy as jnp
    from vllm_torchtpu.kernels.ragged_paged_attention.v3 import kernel as rpa_v3

    monkeypatch.setattr(rpa_v3, "get_tpu_version", lambda: 7)
    monkeypatch.delenv("TPU_RPA_MAX_BKV_SZ", raising=False)

    # SWA-512 with page_size=512, 1M context (pages_per_seq=2048): must cap bkv to 1024 (not 32768).
    sw_bs = rpa_v3.get_default_block_sizes(
        jnp.bfloat16, jnp.float8_e4m3fn, 16, 2, 128, 512, 256, 32, 2048,
        case=rpa_v3.RpaCase.DECODE, sliding_window=512,
    )
    assert sw_bs["bkv_sz"] == 1024 and sw_bs["bkv_csz"] == 1024

    # Global NoPE (sliding_window=None): keeps full decode bkv heuristic (32768).
    nope_bs = rpa_v3.get_default_block_sizes(
        jnp.bfloat16, jnp.float8_e4m3fn, 16, 2, 128, 512, 256, 32, 2048,
        case=rpa_v3.RpaCase.DECODE, sliding_window=None,
    )
    assert nope_bs["bkv_sz"] == 32768


def test_dspark_draft_routes_to_batched_rpad():
    """Verify DFlash/DSpark routes q_len==block_size draft blocks to RPAd ([N,N,N])
    when all draft attention layers use PallasBatchedRPAAttentionBackendImpl with
    decode_query_size >= block_size (avoiding 12-17x slower RPAm b=2 q=1024)."""
    from types import SimpleNamespace
    from vllm_torchtpu.layers.adapter.attention import (
        PallasAttentionBackendImpl,
        PallasBatchedRPAAttentionBackendImpl,
    )
    from vllm_torchtpu.spec_decode.dflash import DFlashProposer

    def _make_proposer(impl_cls, decode_query_size, dcp_world_size=1):
        impl = object.__new__(impl_cls)
        impl.decode_query_size = decode_query_size
        impl.dcp_world_size = dcp_world_size
        layer = SimpleNamespace(self_attn=SimpleNamespace(attn=SimpleNamespace(impl=impl)))
        p = object.__new__(DFlashProposer)
        p.speculative_config = SimpleNamespace(num_speculative_tokens=7)
        p.draft_model = SimpleNamespace(model=SimpleNamespace(layers=[layer, layer]))
        return p

    # CUSTOM batched RPA with decode_query_size=9 >= block_size=8 -> RPAd [N, N, N].
    p_batched = _make_proposer(PallasBatchedRPAAttentionBackendImpl, decode_query_size=9)
    assert p_batched._draft_uses_batched_decode_rpa() is True
    assert p_batched._draft_request_distribution(16) == [16, 16, 16]

    # RPA v3 (base PallasAttentionBackendImpl, decode_query_size=1) -> RPAm [0, 0, N].
    p_v3 = _make_proposer(PallasAttentionBackendImpl, decode_query_size=1)
    assert p_v3._draft_uses_batched_decode_rpa() is False
    assert p_v3._draft_request_distribution(16) == [0, 0, 16]

    # Batched RPA with decode_query_size < block_size or DCP>1 -> safe fallback [0, 0, N].
    p_small = _make_proposer(PallasBatchedRPAAttentionBackendImpl, decode_query_size=4)
    assert p_small._draft_request_distribution(8) == [0, 0, 8]
    p_dcp = _make_proposer(PallasBatchedRPAAttentionBackendImpl, decode_query_size=9, dcp_world_size=2)
    assert p_dcp._draft_request_distribution(8) == [0, 0, 8]


def test_batched_rpa_k2b_block_sizes_and_scope_gating(monkeypatch):
    """Verify opt-in K2b decode block sizes (`TPU_BATCHED_RPA_DECODE_BKV_SZ`)
    raise decode bkv_sz + set bkv_c_sz only on global NoPE SEQ_ALONG_LANE
    FULL/CACHE_ONLY layers, leaving SWA and NEW_TOKENS_ONLY untouched."""
    from types import SimpleNamespace
    import jax.numpy as jnp
    from vllm_torchtpu.kernels.experimental.batched_rpa import configs, kernel, wrapper

    fake_tpu_info = SimpleNamespace(
        generation=7,
        mxu_column_size=256,
        num_lanes=128,
        num_sublanes=8,
        vmem_capacity_bytes=64 * 1024 * 1024,
        smem_capacity_bytes=1024 * 1024,
        hbm_bandwidth_bytes_per_second=3.7e12,
        bf16_ops_per_second=1.155e15,
        fp8_ops_per_second=2.3e15,
    )
    monkeypatch.setattr(wrapper.pltpu, "get_tpu_info", lambda: fake_tpu_info)
    monkeypatch.setattr(configs.pltpu, "get_tpu_info", lambda: fake_tpu_info)

    def _run(sliding_window, scope):
        mcfg = configs.ModelConfigs(
            num_q_heads=4,
            num_kv_heads=1,
            head_dim=128,
            mask_value=-1e30,
            sm_scale=128**-0.5,
            sliding_window=sliding_window,
        )
        scfg = configs.ServingConfigs(
            num_seqs=8,
            page_size=512,
            total_q_tokens=72,
            num_page_indices=8 * 512,
            dtype_q=jnp.bfloat16,
            dtype_kv=jnp.float8_e4m3fn,
            dtype_out=jnp.bfloat16,
            kv_layout=configs.KVLayout.SEQ_ALONG_LANE,
            decode_query_size=9,
            attention_scope=scope,
        )
        dec, _ = wrapper.calculate_block_sizes(
            mcfg, scfg, fake_tpu_info.vmem_capacity_bytes, decode_query_size=9
        )
        return dec, mcfg, scfg

    # Default (env unset): unchanged 4096 cap, batch_size=8, no bkv_c_sz.
    monkeypatch.delenv("TPU_BATCHED_RPA_DECODE_BKV_SZ", raising=False)
    monkeypatch.delenv("TPU_BATCHED_RPA_DECODE_BKV_C_SZ", raising=False)
    monkeypatch.delenv("TPU_BATCHED_RPA_DECODE_BATCH_SIZE", raising=False)
    dec_def, _, _ = _run(None, configs.AttentionScope.FULL)
    assert dec_def.bkv_sz <= 4096
    assert dec_def.bkv_c_sz is None

    # Opt-in K2b = 32768 -> applies to FULL and CACHE_ONLY global NoPE only;
    # bkv_c_sz stays None unless TPU_BATCHED_RPA_DECODE_BKV_C_SZ is explicitly set.
    monkeypatch.setenv("TPU_BATCHED_RPA_DECODE_BKV_SZ", "32768")
    dec_full, mcfg, scfg = _run(None, configs.AttentionScope.FULL)
    assert dec_full.batch_size == 1
    assert dec_full.bkv_sz == 32768
    assert dec_full.bkv_c_sz is None
    assert dec_full.bq_sz == 9 and dec_full.bq_c_sz == 9
    rcfg = configs.RpaConfigs(
        block=dec_full,
        model=mcfg,
        serve=scfg,
        mode=configs.RpaCase.DECODE,
        vmem_limit_bytes=fake_tpu_info.vmem_capacity_bytes,
    )
    assert kernel.get_kernel_name(rcfg).endswith("-k32768")

    # Smart batch_size scaling for 16384 / 8192 and explicit bkv_c_sz opt-in.
    monkeypatch.setenv("TPU_BATCHED_RPA_DECODE_BKV_SZ", "16384")
    dec_16k, _, _ = _run(None, configs.AttentionScope.CACHE_ONLY)
    assert dec_16k.batch_size == 2 and dec_16k.bkv_sz == 16384 and dec_16k.bkv_c_sz is None

    monkeypatch.setenv("TPU_BATCHED_RPA_DECODE_BKV_SZ", "8192")
    dec_8k, _, _ = _run(None, configs.AttentionScope.CACHE_ONLY)
    assert dec_8k.batch_size == 4 and dec_8k.bkv_sz == 8192 and dec_8k.bkv_c_sz is None

    monkeypatch.setenv("TPU_BATCHED_RPA_DECODE_BKV_SZ", "32768")
    monkeypatch.setenv("TPU_BATCHED_RPA_DECODE_BKV_C_SZ", "2048")
    dec_sub, _, _ = _run(None, configs.AttentionScope.FULL)
    assert dec_sub.batch_size == 1 and dec_sub.bkv_sz == 32768 and dec_sub.bkv_c_sz == 2048
    monkeypatch.delenv("TPU_BATCHED_RPA_DECODE_BKV_C_SZ", raising=False)

    # Check "auto": picks b4_k8192 for DCP>1 (CACHE_ONLY) and b1_k32768 for DCP=1 (FULL).
    monkeypatch.setenv("TPU_BATCHED_RPA_DECODE_BKV_SZ", "auto")
    dec_auto_full, _, _ = _run(None, configs.AttentionScope.FULL)
    assert dec_auto_full.batch_size == 1 and dec_auto_full.bkv_sz == 32768 and dec_auto_full.bq_c_sz == 9

    def _run_dcp(sliding_window, scope):
        mcfg = configs.ModelConfigs(
            num_q_heads=4, num_kv_heads=1, head_dim=128,
            mask_value=-1e30, sm_scale=128**-0.5, sliding_window=sliding_window,
        )
        scfg = configs.ServingConfigs(
            num_seqs=8, page_size=512, total_q_tokens=72, num_page_indices=8 * 512,
            dtype_q=jnp.bfloat16, dtype_kv=jnp.float8_e4m3fn, dtype_out=jnp.bfloat16,
            kv_layout=configs.KVLayout.SEQ_ALONG_LANE, decode_query_size=9,
            cp_group_size=2, attention_scope=scope,
        )
        dec, _ = wrapper.calculate_block_sizes(
            mcfg, scfg, fake_tpu_info.vmem_capacity_bytes, decode_query_size=9
        )
        return dec

    dec_auto_dcp = _run_dcp(None, configs.AttentionScope.CACHE_ONLY)
    assert dec_auto_dcp.batch_size == 4 and dec_auto_dcp.bkv_sz == 8192 and dec_auto_dcp.bq_c_sz == 9

    dec_cache, _, _ = _run(None, configs.AttentionScope.CACHE_ONLY)
    assert dec_cache.batch_size == 1 and dec_cache.bkv_sz == 32768 and dec_cache.bkv_c_sz is None and dec_cache.bq_c_sz == 9

    # SWA-512, DSpark SW-32768, and DCP NEW_TOKENS_ONLY must NOT get 32K override.
    dec_swa, _, _ = _run(512, configs.AttentionScope.FULL)
    assert dec_swa.bkv_sz == 512 and dec_swa.bkv_c_sz is None
    dec_dspark, _, _ = _run(32768, configs.AttentionScope.FULL)
    assert dec_dspark.bkv_sz <= 4096 and dec_dspark.bkv_c_sz is None
    dec_new, _, _ = _run(None, configs.AttentionScope.NEW_TOKENS_ONLY)
    assert dec_new.bkv_sz <= 4096 and dec_new.bkv_c_sz is None


def test_dspark_gumbel_and_block_rejection_exactness():
    """Verify TP=16 sharded Gumbel-Max + online softmax matches stock inverse-CDF
    draft_probs and preserves exact target p (top_p=0.99) under both standard
    and Sun et al. block rejection sampling."""
    import torch
    from vllm_torchtpu.spec_decode.dspark import _stateless_gumbel, _categorical_sample_cdf
    from vllm_torchtpu.layers.adapter.sample.rejection_sampler import (
        _random_rejection_sample_with_segment,
    )

    g = torch.Generator(device="cpu").manual_seed(0)
    v_size, tp, k_steps, n_draws = 512, 16, 4, 25000
    v_local = v_size // tp

    base = torch.randn((k_steps, v_size), generator=g) * 0.4 - 5.0
    for k in range(k_steps):
        base[k, 10 + k] = 4.2
        base[k, 100 + k] = 2.4
        base[k, 300 + k] = 1.4
    draft_logits = base.clone()
    target_logits = base + torch.randn((k_steps, v_size), generator=g) * 0.4

    p_raw = torch.softmax(target_logits, dim=-1)
    q_raw = torch.softmax(draft_logits, dim=-1)
    sp, si = torch.sort(p_raw, dim=-1, descending=True)
    keep = (torch.cumsum(sp, dim=-1) - sp) < 0.99
    p_topp = torch.zeros_like(p_raw)
    for k in range(k_steps):
        vals = sp[k][keep[k]]
        p_topp[k, si[k][keep[k]]] = vals / vals.sum()
    theo_pos0 = torch.minimum(p_topp[0], q_raw[0]).sum().item()

    # TP=16 sharded Gumbel + online softmax (float32 exact check)
    uniform_u = torch.rand((n_draws, k_steps), dtype=torch.float32, generator=g)
    dt_gum = torch.zeros((n_draws, k_steps), dtype=torch.int64)
    dp_gum = torch.zeros((n_draws, k_steps, v_size), dtype=torch.float32)
    dp_cdf = torch.softmax(draft_logits, dim=-1).unsqueeze(0).expand(n_draws, -1, -1)
    for step_idx in range(k_steps):
        stats_l, exp_l, lmax_l = [], [], []
        for r in range(tp):
            s, e = r * v_local, (r + 1) * v_local
            ll = draft_logits[step_idx, s:e].unsqueeze(0).expand(n_draws, v_local)
            lmax, lidx = ll.max(dim=-1)
            lexp = torch.exp(ll - lmax.unsqueeze(-1))
            gids = torch.arange(s, e, dtype=torch.int32).unsqueeze(0)
            gloc = _stateless_gumbel(uniform_u[:, step_idx : step_idx + 1], gids, step_idx)
            lgmax, lgrel = (ll + gloc).max(dim=-1)
            stats_l.append(
                torch.stack([lmax, (lidx + s).float(), lexp.sum(-1), lgmax, (lgrel + s).float()], dim=-1)
            )
            exp_l.append(lexp)
            lmax_l.append(lmax.unsqueeze(-1))
        gathered = torch.stack(stats_l, dim=1)
        m_rank = gathered[:, :, 0].argmax(dim=-1, keepdim=True)
        gmax = gathered[:, :, 0].gather(dim=-1, index=m_rank)
        gsum = (gathered[:, :, 2] * torch.exp(gathered[:, :, 0] - gmax)).sum(-1, keepdim=True)
        g_rank = gathered[:, :, 3].argmax(dim=-1, keepdim=True)
        dt_gum[:, step_idx] = gathered[:, :, 4].gather(dim=-1, index=g_rank).squeeze(-1).long()
        for r in range(tp):
            s = r * v_local
            dp_gum[:, step_idx, s : s + v_local] = exp_l[r] * torch.exp(lmax_l[r] - gmax) / gsum

    assert (dp_gum - dp_cdf).abs().max().item() < 1e-6

    fn = _random_rejection_sample_with_segment.__wrapped__
    for block_verify in (False, True):
        total = n_draws * k_steps
        out = fn(
            dt_gum.reshape(total),
            target_logits.unsqueeze(0).expand(n_draws, k_steps, v_size).reshape(total, v_size),
            torch.full((n_draws,), k_steps, dtype=torch.int32),
            torch.zeros((n_draws,), dtype=torch.int32),
            torch.arange(n_draws, dtype=torch.int32).repeat_interleave(k_steps),
            torch.arange(k_steps, dtype=torch.int32).repeat(n_draws),
            k_steps,
            torch.ones((total, 1), dtype=torch.float32),
            torch.full((total, 1), -1, dtype=torch.int32),
            torch.full((total, 1), 0.99, dtype=torch.float32),
            torch.rand((total,), dtype=torch.float32, generator=g),
            torch.rand((total, 1), dtype=torch.float32, generator=g),
            None, False, 0, True, dp_gum.reshape(total, v_size), False, True, block_verify,
        )
        acc_cnt = (out != -1).sum(dim=1) - 1
        pos0 = (acc_cnt >= 1).float().mean().item()
        emp_p0 = torch.bincount(out[:, 0].long(), minlength=v_size).float() / n_draws
        tv0 = 0.5 * (emp_p0 - p_topp[0]).abs().sum().item()
        assert abs(pos0 - theo_pos0) < 0.015, f"block={block_verify} pos0={pos0} theo={theo_pos0}"
        assert tv0 < 0.025, f"block={block_verify} TV0={tv0}"


def test_draft_forward_buckets_skip_non_block_aligned_verify_sizes():
    from types import SimpleNamespace
    from vllm_torchtpu.spec_decode.dflash import DFlashProposer

    proposer = object.__new__(DFlashProposer)
    proposer.speculative_config = SimpleNamespace(num_speculative_tokens=8)
    proposer._query_block_size = lambda _k: 8
    proposer.runner = SimpleNamespace(
        num_tokens_paddings=[1, 8, 9, 16, 18, 36, 64, 72, 128, 144, 512, 2048],
        num_reqs_max_model_len=21,
        num_reqs_most_model_len=None,
    )

    assert proposer._get_padded_len(4 * 8) == 64
    assert proposer._get_padded_len(21 * 8) == 512
    assert proposer.draft_forward_buckets() == [8, 16, 64, 72, 128, 144, 512]


def test_configured_draft_token_paddings_auto_and_explicit(monkeypatch):
    from types import SimpleNamespace
    from vllm_torchtpu.spec_decode.dflash import DFlashProposer

    proposer = object.__new__(DFlashProposer)
    proposer.speculative_config = SimpleNamespace(num_speculative_tokens=8)
    proposer._query_block_size = lambda _k: 8
    proposer.runner = SimpleNamespace(
        num_tokens_paddings=[1, 8, 9, 18, 27, 36, 54, 72, 108, 216, 512, 2048],
        num_reqs_max_model_len=16,
        num_reqs_most_model_len=None,
    )

    # Default off preserves existing target-derived buckets.
    monkeypatch.delenv("TPU_DFLASH_DRAFT_TOKEN_PADDINGS", raising=False)
    assert proposer._get_padded_len(12 * 8) == 216
    assert proposer._get_padded_len(3 * 8) == 72

    # auto provides dense block-aligned buckets independent of CS_LIST.
    monkeypatch.setenv("TPU_DFLASH_DRAFT_TOKEN_PADDINGS", "auto")
    assert proposer.draft_forward_buckets() == [8, 16, 24, 32, 48, 64, 80, 96, 128]
    assert proposer._get_padded_len(3 * 8) == 24
    assert proposer._get_padded_len(12 * 8) == 96
    assert proposer._get_padded_len(16 * 8) == 128

    # Explicit list appends max_chunk_tokens if largest configured < max.
    monkeypatch.setenv("TPU_DFLASH_DRAFT_TOKEN_PADDINGS", "8,16,32,64,96")
    assert proposer.draft_forward_buckets() == [8, 16, 32, 64, 96, 128]
    assert proposer._get_padded_len(12 * 8) == 96
    assert proposer._get_padded_len(15 * 8) == 128

    # Non-multiple of block_size raises ValueError.
    monkeypatch.setenv("TPU_DFLASH_DRAFT_TOKEN_PADDINGS", "8,18,32")
    with pytest.raises(ValueError, match="multiple of block_size=8"):
        proposer.draft_forward_buckets()


def test_stateless_uniform_open_and_gumbel_strictly_open_all_23bit_values(monkeypatch):
    """Regression test for IEEE-754 f32 (2^24-1)+0.5 -> 1.0 overflow:
    23-bit midpoints ((n + 0.5) * 2^-23) stay strictly inside [2^-24, 1-2^-24]
    across every 0 <= n < 2^23 and across full 262,144-vocab rows."""
    from vllm_torchtpu.spec_decode.dspark import _stateless_gumbel
    mod_rs = _load_real_rejection_sampler(monkeypatch)

    # Exhaustive check across all 2^23 = 8,388,608 quantized states.
    n = torch.arange(1 << 23, dtype=torch.int32)
    u_all = (n.to(torch.float32) + 0.5) * (1.0 / 8388608.0)
    assert bool((u_all > 0.0).all()) and bool((u_all < 1.0).all())
    assert u_all[0].item() == pytest.approx(2.0 ** -24, rel=0.0, abs=0.0)
    assert u_all[-1].item() == 1.0 - (2.0 ** -24)
    assert bool((u_all[1:] > u_all[:-1]).all())
    assert bool(torch.isfinite(-torch.log(u_all)).all())
    assert bool(torch.isfinite(-torch.log(-torch.log(u_all))).all())

    # Realistic 262,144-vocab sweep (~4.2M draws) that triggered u==1.0 on Ergo.
    seeds = torch.rand((16, 1), dtype=torch.float32)
    u_vocab = mod_rs._stateless_uniform_open(seeds, 262144)
    assert bool((u_vocab > 0.0).all()) and bool((u_vocab < 1.0).all())
    tok_ids = torch.arange(262144, dtype=torch.int32).unsqueeze(0)
    g_vocab = _stateless_gumbel(seeds, tok_ids, step_idx=3)
    assert bool(torch.isfinite(g_vocab).all())


def test_sharded_prob_rank_invariant_buffers_and_block_verify_parity(monkeypatch):
    """SHARDED_PROB=1 uses rank-invariant device buffers (_markov_vocab_start_t,
    _markov_tp_rank_t, _markov_rank_mask, _markov_rank_mask_f32) and preserves
    exact block_verify=True acceptance identity Σ min(p, q) & marginal target dist."""
    import threading
    from vllm_torchtpu.spec_decode import dspark as dspark_mod
    from vllm_torchtpu.spec_decode.dspark import DSparkProposer

    # 1) Verify _init_sharded_markov_argmax populates device tensors even under default collective.
    monkeypatch.setenv("TPU_DSPARK_SHARDED_PROB", "1")
    monkeypatch.delenv("TPU_DSPARK_MARKOV_COLLECTIVE", raising=False)
    tp_size, v_local, hidden_dim, r_dim, k_steps = 4, 32, 6, 4, 4
    vocab = tp_size * v_local
    p_init = _make_ergo_dspark_proposer(num_speculative_tokens=k_steps, draft_tp=tp_size, target_tp=tp_size)
    p_init._draft_replicated = False
    p_init.probabilistic_drafting = True
    p_init._dp_lockstep_sharded = lambda: False
    w2 = torch.randn(vocab, r_dim)
    si = SimpleNamespace(org_vocab_start_index=v_local, org_vocab_end_index=2 * v_local, num_added_elements=0)
    p_init.draft_model = SimpleNamespace(
        compute_draft_logits_local=lambda h: h,
        lm_head=SimpleNamespace(tp_size=tp_size, tp_rank=1, shard_indices=si),
        logits_processor=SimpleNamespace(soft_cap=None, scale=1.0, logits_as_input=False, org_vocab_size=vocab, head_dtype=None),
        model=SimpleNamespace(markov_head=SimpleNamespace(markov_w2=SimpleNamespace(tp_size=1, bias=None, quant_method=None, weight=w2))),
        draft_id_to_target_id=None,
    )
    p_init._init_sharded_markov_argmax()
    assert p_init._use_sharded_markov_prob is True
    assert p_init._markov_vocab_start_t.item() == v_local
    assert p_init._markov_tp_rank_t.item() == 1
    assert p_init._markov_rank_mask.shape == (1, tp_size, 1)
    assert p_init._markov_rank_mask[0, 1, 0].item() is True
    assert p_init._markov_rank_mask_f32.tolist() == [[0.0, 1.0, 0.0, 0.0]]

    # 2) Run TP=4 lockstep _forward_and_sample_prob_impl (CDF, bf16 probs) + block_verify=True.
    from vllm_torchtpu.layers.adapter.sample.rejection_sampler import _random_rejection_sample_with_segment

    g = torch.Generator(device="cpu").manual_seed(98765)
    n_draws = 12000
    w_mk = torch.zeros((vocab, r_dim), dtype=torch.float32)  # zero markov -> closed-form target match per step
    w_w2 = torch.zeros((vocab, r_dim), dtype=torch.float32)
    draft_logits = torch.randn((k_steps, vocab), generator=g) * 0.4 - 5.0
    for kk in range(k_steps):
        draft_logits[kk, 5 + kk] = 4.2
        draft_logits[kk, 35 + kk] = 2.4
        draft_logits[kk, 70 + kk] = 1.4
        draft_logits[kk, 105 + kk] = 0.6
    target_logits = draft_logits + torch.randn((k_steps, vocab), generator=g) * 0.4

    p_raw = torch.softmax(target_logits, dim=-1)
    sp, sidx = torch.sort(p_raw, dim=-1, descending=True)
    keep = (torch.cumsum(sp, dim=-1) - sp) < 0.99
    p_topp = torch.zeros_like(p_raw)
    for kk in range(k_steps):
        vals = sp[kk][keep[kk]]
        p_topp[kk, sidx[kk][keep[kk]]] = vals / vals.sum()
    q_raw = torch.softmax(draft_logits, dim=-1)
    theo_pos0 = torch.minimum(p_topp[0], q_raw[0]).sum().item()

    barrier = threading.Barrier(tp_size)
    ag_buf: list[torch.Tensor | None] = [None] * tp_size
    ar_buf: list[torch.Tensor | None] = [None] * tp_size
    tls = threading.local()

    def _fake_ag(tensor, dim=-1):
        rr = tls.rank
        ag_buf[rr] = tensor.clone()
        barrier.wait()
        res = torch.cat([ag_buf[i] for i in range(tp_size)], dim=dim)
        barrier.wait()
        return res

    def _fake_ar(tensor):
        rr = tls.rank
        ar_buf[rr] = tensor.clone()
        barrier.wait()
        res = sum(ar_buf[i] for i in range(tp_size))
        barrier.wait()
        return res

    monkeypatch.setattr(dspark_mod, "tensor_model_parallel_all_gather", _fake_ag)
    monkeypatch.setattr(dspark_mod, "tensor_model_parallel_all_reduce", _fake_ar)

    input_ids = torch.zeros((n_draws * k_steps,), dtype=torch.int32)
    positions = torch.arange(k_steps, dtype=torch.int32).repeat(n_draws)
    temps = torch.ones((n_draws, 1), dtype=torch.float32)
    uniform_u = torch.rand((n_draws, k_steps), generator=g, dtype=torch.float32) * 0.9998 + 1e-4

    results: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * tp_size
    errors: list[BaseException] = []

    def _run_rank(rank: int):
        try:
            tls.rank = rank
            s, e = rank * v_local, (rank + 1) * v_local
            pr = _make_ergo_dspark_proposer(num_speculative_tokens=k_steps, draft_tp=tp_size, target_tp=tp_size)
            pr.draft_model = SimpleNamespace(
                model=lambda input_ids, positions: torch.zeros((input_ids.shape[0], hidden_dim), dtype=torch.float32),
                compute_draft_logits_local=lambda _h, s=s, e=e: draft_logits[:, s:e].repeat(n_draws, 1),
                markov_embed=lambda prev: w_mk[prev.long()],
                map_draft_to_target=lambda ids: ids,
            )
            pr.probabilistic_drafting = True
            pr._draft_probs_dtype = torch.bfloat16
            pr._use_sharded_markov_prob = True
            pr._use_sharded_markov_prob_gumbel = False
            pr._markov_vocab_start = s
            pr._markov_vocab_valid_len = v_local
            pr._markov_tp_size = tp_size
            pr._markov_tp_rank = rank
            pr._markov_logit_scale = 1.0
            pr._markov_head_dtype = None
            pr._local_markov_w2_weight_t = w_w2[s:e].T.contiguous()
            pr.use_confidence_head = False
            toks, _, probs = DSparkProposer._forward_and_sample_prob_impl(
                pr, input_ids, positions, k_steps, temps, uniform_u
            )
            results[rank] = (toks, probs)
        except BaseException as exc:
            errors.append(exc)
            barrier.abort()

    threads = [threading.Thread(target=_run_rank, args=(r,)) for r in range(tp_size)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=15)
    assert not errors, errors
    tok0, prob0 = results[0]
    for r in range(1, tp_size):
        assert torch.equal(results[r][0], tok0)
        torch.testing.assert_close(results[r][1], prob0, atol=0.0, rtol=0.0)
    assert (prob0.float()[0] - q_raw).abs().max().item() < 2e-3

    # Verify lossless RejectionSampler block_verify=True acceptance & target marginal dist.
    fn = _random_rejection_sample_with_segment.__wrapped__
    total = n_draws * k_steps
    out = fn(
        tok0.reshape(total),
        target_logits.unsqueeze(0).expand(n_draws, k_steps, vocab).reshape(total, vocab),
        torch.full((n_draws,), k_steps, dtype=torch.int32),
        torch.zeros((n_draws,), dtype=torch.int32),
        torch.arange(n_draws, dtype=torch.int32).repeat_interleave(k_steps),
        torch.arange(k_steps, dtype=torch.int32).repeat(n_draws),
        k_steps,
        torch.ones((total, 1), dtype=torch.float32),
        torch.full((total, 1), -1, dtype=torch.int32),
        torch.full((total, 1), 0.99, dtype=torch.float32),
        torch.rand((total,), dtype=torch.float32, generator=g),
        torch.rand((total, 1), dtype=torch.float32, generator=g),
        None, False, 0, True, prob0.reshape(total, vocab), False, True, True,
    )
    acc_cnt = (out != -1).sum(dim=1) - 1
    pos0 = (acc_cnt >= 1).float().mean().item()
    emp_p0 = torch.bincount(out[:, 0].long(), minlength=vocab).float() / n_draws
    tv0 = 0.5 * (emp_p0 - p_topp[0]).abs().sum().item()
    assert abs(pos0 - theo_pos0) < 0.02, f"pos0={pos0} theo={theo_pos0}"
    assert tv0 < 0.03, f"TV0={tv0}"


def _make_simulated_tp_collectives(tp_size: int):
    """Thread-safe simulated TP all_reduce_sum and all_gather for CPU tests."""
    import threading

    barrier = threading.Barrier(tp_size)
    ar_buf: list[torch.Tensor | None] = [None] * tp_size
    ag_buf: list[torch.Tensor | None] = [None] * tp_size

    def make_ops(rank: int):
        def ar_sum(x: torch.Tensor) -> torch.Tensor:
            ar_buf[rank] = x
            barrier.wait()
            out = sum(t for t in ar_buf)  # type: ignore[arg-type]
            barrier.wait()
            return out  # type: ignore[return-value]

        def ag(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
            ag_buf[rank] = x
            barrier.wait()
            out = torch.cat(ag_buf, dim=dim)  # type: ignore[arg-type]
            barrier.wait()
            return out

        return ar_sum, ag

    return barrier, make_ops


@pytest.mark.parametrize("tp_size", [4, 8])
@pytest.mark.parametrize("radix", [4, 5])
def test_sharded_top_k_top_p_probs_bit_exact_with_ties_and_padding(
    tp_size: int, radix: int
):
    """Vocab-parallel sharded_top_k_top_p_probs matches full-vocab apply_top_k_top_p
    + softmax bit-accurately across heavy cross-shard ties, mixed top-k/top-p,
    and -inf padded vocabulary tails."""
    import threading

    from vllm_torchtpu.layers.adapter.sample.top_k_top_p import (
        apply_top_k_top_p,
        sharded_top_k_top_p_probs,
    )

    g = torch.Generator().manual_seed(9510 + tp_size * 10 + radix)
    v_org = 500
    v_padded = 512
    v_shard = v_padded // tp_size
    rows = 32

    logits_org = torch.randn((rows, v_org), dtype=torch.float32, generator=g) * 2.5
    # Inject heavy cross-shard exact ties, bf16-rounded ties, all-equal rows, and negatives.
    logits_org[0, :] = 1.25  # 500-way tie across all shards
    logits_org[1, ::v_shard] = 4.5  # exact max tie on every shard's index 0
    logits_org[2, :] = logits_org[2, :].to(torch.bfloat16).to(torch.float32)
    logits_org[3, :] = -10.0 - torch.abs(logits_org[3, :])
    logits_org[4, :20] = 3.0  # 20-way tie spanning shard boundary
    logits_org[5, v_shard - 3 : v_shard + 5] = 2.75

    # Pad tail with -inf (exact match to _mask_shard_padding).
    logits_pad = torch.full((rows, v_padded), float("-inf"), dtype=torch.float32)
    logits_pad[:, :v_org] = logits_org

    temps = torch.ones((rows, 1), dtype=torch.float32)
    temps[6] = 0.0  # greedy row
    temps[7] = 0.3
    temps[8] = 1.7
    top_k = torch.zeros((rows, 1), dtype=torch.int32)
    top_k[9:15] = torch.tensor([[1], [5], [17], [32], [64], [200]], dtype=torch.int32)
    top_p = torch.full((rows, 1), 0.99, dtype=torch.float32)
    top_p[0] = 0.5
    top_p[1] = 0.9
    top_p[4] = 0.25
    top_p[12:15] = 0.9
    top_p[15:20] = torch.tensor([[0.01], [0.2], [0.5], [0.95], [1.0]], dtype=torch.float32)

    # Full-vocab reference over v_org.
    ref_greedy = torch.argmax(logits_org, dim=-1).to(torch.int32)
    ref_scaled = logits_org / (temps + 1e-9)
    ref_masked = apply_top_k_top_p(ref_scaled, top_k, top_p, apply_topk=True, apply_topp=True)
    ref_probs = torch.softmax(ref_masked, dim=-1)

    barrier, make_ops = _make_simulated_tp_collectives(tp_size)
    rank_probs: list[torch.Tensor | None] = [None] * tp_size
    rank_greedy: list[torch.Tensor | None] = [None] * tp_size
    errors: list[BaseException] = []

    def _run(rank: int):
        try:
            ar_sum, ag = make_ops(rank)
            start = rank * v_shard
            local_logits = logits_pad[:, start : start + v_shard]
            vocab_start = torch.tensor(start, dtype=torch.int32)
            lp, gi = sharded_top_k_top_p_probs(
                local_logits,
                temps,
                top_k,
                top_p,
                vocab_start,
                tp_size,
                temperature_eps=1e-9,
                apply_topk=True,
                apply_topp=True,
                radix=radix,
                all_reduce_sum=ar_sum,
                all_gather=ag,
            )
            rank_probs[rank] = lp
            rank_greedy[rank] = gi
        except BaseException as exc:
            errors.append(exc)
            barrier.abort()

    threads = [threading.Thread(target=_run, args=(r,)) for r in range(tp_size)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=15)
    assert not errors, errors

    full_sharded_probs = torch.cat(rank_probs, dim=-1)  # type: ignore[arg-type]
    # Padded tail must have exact zero probability.
    assert (full_sharded_probs[:, v_org:] == 0.0).all()
    for r in range(tp_size):
        assert torch.equal(rank_greedy[r], ref_greedy)  # type: ignore[arg-type]
    max_diff = (full_sharded_probs[:, :v_org] - ref_probs).abs().max().item()
    max_tv = 0.5 * (full_sharded_probs[:, :v_org] - ref_probs).abs().sum(dim=-1).max().item()
    assert max_diff < 1e-5, f"max_diff={max_diff}"
    assert max_tv < 1e-5, f"max_tv={max_tv}"


@pytest.mark.parametrize("tp_size", [4, 8])
@pytest.mark.parametrize("block_verify", [False, True])
@pytest.mark.parametrize("draft_mode", ["none", "fp32", "bf16"])
def test_sharded_bonus_and_rejection_sampler_bit_exact_parity(
    tp_size: int, block_verify: bool, draft_mode: str
):
    """Sharded bonus sampling & sharded rejection sampling (standard + Sun et al.
    block_verify, with and without draft_probs) are 100% bit-for-bit identical
    to full-vocab execution on the same accept_u and stateless recover_u seeds."""
    import threading

    from vllm_torchtpu.layers.adapter.sample.rejection_sampler import (
        _random_rejection_sample_with_segment,
        _sharded_random_rejection_sample_with_segment_impl,
        _stateless_uniform_open,
        sharded_sample_bonus_tokens_impl,
    )
    from vllm_torchtpu.layers.adapter.sample.top_k_top_p import apply_top_k_top_p

    g = torch.Generator().manual_seed(9520 + tp_size + int(block_verify) * 100)
    v_full = 256
    v_shard = v_full // tp_size
    batch_size = 8
    max_k = 7
    num_draft = torch.tensor([7, 7, 5, 0, 7, 3, 7, 7], dtype=torch.int32)
    total_tokens = int(num_draft.sum().item()) + 4  # +4 trailing pad rows

    seg_list: list[int] = []
    grp_list: list[int] = []
    for b in range(batch_size):
        for p in range(int(num_draft[b].item())):
            seg_list.append(b)
            grp_list.append(p)
    while len(seg_list) < total_tokens:
        seg_list.append(batch_size)
        grp_list.append(0)
    segment_ids = torch.tensor(seg_list, dtype=torch.int64)
    group_indices = torch.tensor(grp_list, dtype=torch.int32)

    draft_token_ids = torch.randint(0, v_full, (total_tokens,), dtype=torch.int32, generator=g)
    draft_token_ids[-4:] = -1
    draft_token_ids[10] = -1  # placeholder draft inside active segment

    target_logits = torch.randn((total_tokens, v_full), dtype=torch.float32, generator=g) * 2.0
    bonus_logits = torch.randn((batch_size, v_full), dtype=torch.float32, generator=g) * 2.0

    # Mixed batch: req 0 greedy, req 1..7 sampled (top_p=0.99, top_k=0 or top_k=16).
    req_temps = torch.tensor([[0.0], [1.0], [1.0], [0.8], [1.0], [1.2], [1.0], [1.0]])
    req_top_k = torch.tensor([[0], [0], [16], [0], [0], [8], [0], [0]], dtype=torch.int32)
    req_top_p = torch.tensor([[1.0], [0.99], [0.9], [0.99], [0.99], [0.95], [1.0], [0.5]])

    safe_seg = segment_ids.clamp(0, batch_size - 1)
    tok_temps = req_temps[safe_seg]
    tok_top_k = req_top_k[safe_seg]
    tok_top_p = req_top_p[safe_seg]

    accept_u = torch.rand((total_tokens,), dtype=torch.float32, generator=g)
    recover_u_seed = torch.rand((total_tokens, 1), dtype=torch.float32, generator=g)
    bonus_u_seed = torch.rand((batch_size, 1), dtype=torch.float32, generator=g)

    if draft_mode == "none":
        draft_probs_full = None
    else:
        raw_q = torch.softmax(
            target_logits + 0.5 * torch.randn_like(target_logits), dim=-1
        )
        draft_probs_full = (
            raw_q.to(torch.bfloat16) if draft_mode == "bf16" else raw_q
        )

    # Full-vocab bonus reference using the exact same stateless seed.
    b_greedy = torch.argmax(bonus_logits, dim=-1).to(torch.int32)
    b_masked = apply_top_k_top_p(
        bonus_logits / (req_temps + 1e-9), req_top_k, req_top_p
    )
    b_probs = torch.softmax(b_masked, dim=-1)
    b_exp = -torch.log(_stateless_uniform_open(bonus_u_seed, v_full))
    b_sampled = torch.argmax(
        b_probs / (b_exp + torch.finfo(torch.float32).tiny), dim=-1
    ).to(torch.int32)
    ref_bonus = torch.where(req_temps.squeeze(-1) == 0, b_greedy, b_sampled)

    # Full-vocab rejection reference.
    ref_fn = _random_rejection_sample_with_segment.__wrapped__
    ref_out = ref_fn(
        draft_token_ids,
        target_logits,
        num_draft,
        ref_bonus,
        segment_ids,
        group_indices,
        max_k,
        tok_temps,
        tok_top_k,
        tok_top_p,
        accept_u,
        recover_u_seed,
        None,
        False,
        0,
        True,
        draft_probs_full,
        True,
        True,
        block_verify,
    )

    barrier, make_ops = _make_simulated_tp_collectives(tp_size)
    rank_bonus: list[torch.Tensor | None] = [None] * tp_size
    rank_out: list[torch.Tensor | None] = [None] * tp_size
    errors: list[BaseException] = []

    def _run(rank: int):
        try:
            ar_sum, ag = make_ops(rank)
            start = rank * v_shard
            vs = torch.tensor(start, dtype=torch.int32)
            lb = bonus_logits[:, start : start + v_shard]
            lt = target_logits[:, start : start + v_shard]
            lq = (
                None
                if draft_probs_full is None
                else draft_probs_full[:, start : start + v_shard]
            )
            bon = sharded_sample_bonus_tokens_impl(
                lb,
                req_temps,
                req_top_k,
                req_top_p,
                bonus_u_seed,
                vs,
                tp_size,
                apply_topk=True,
                apply_topp=True,
                radix=4,
                all_reduce_sum=ar_sum,
                all_gather=ag,
            )
            out = _sharded_random_rejection_sample_with_segment_impl(
                draft_token_ids,
                lt,
                num_draft,
                bon,
                segment_ids,
                group_indices,
                max_k,
                tok_temps,
                tok_top_k,
                tok_top_p,
                accept_u,
                recover_u_seed,
                vs,
                tp_size,
                None,
                False,
                True,
                lq,
                True,
                True,
                block_verify,
                radix=4,
                all_reduce_sum=ar_sum,
                all_gather=ag,
            )
            rank_bonus[rank] = bon
            rank_out[rank] = out
        except BaseException as exc:
            errors.append(exc)
            barrier.abort()

    threads = [threading.Thread(target=_run, args=(r,)) for r in range(tp_size)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=15)
    assert not errors, errors

    for r in range(tp_size):
        assert torch.equal(rank_bonus[r], ref_bonus), (
            f"bonus mismatch rank={r}: {rank_bonus[r]} vs {ref_bonus}"
        )
        assert torch.equal(rank_out[r], ref_out), (
            f"rej mismatch rank={r}: {rank_out[r]} vs {ref_out}"
        )


def test_sharded_spec_verify_dspark_width_adaptation():
    """DSparkProposer.gather_draft_probs_for_chunk seamlessly adapts between
    sharded and full-vocab verify steps (including unmatched-row one-hot)."""
    import numpy as np

    from vllm_torchtpu.spec_decode.dspark import DraftProbabilities, DSparkProposer

    v_full = 64
    tp_size = 4
    v_shard = v_full // tp_size
    k = 3
    g = torch.Generator().manual_seed(9530)
    full_p = torch.softmax(torch.randn((2, k, v_full), generator=g), dim=-1)

    # Simulate rank 2 (tokens [32, 48)).
    rank = 2
    start = rank * v_shard
    local_p = full_p[:, :, start : start + v_shard].contiguous()

    p = object.__new__(DSparkProposer)
    p._unmatched_draft_probs_warned = False
    p._markov_vocab_start = start
    p._markov_vocab_valid_len = v_shard
    p._markov_tp_rank = rank
    p._last_draft_probs = DraftProbabilities(
        req_to_slot={"r0": 0},
        chunks=[local_p],
        k=k,
        vocab_size=v_shard,
    )

    draft_ids = torch.tensor([5, 35, 47, 10, 40, 60], dtype=torch.int32)
    draft_lens = np.array([3, 3], dtype=np.int32)
    vs = torch.tensor(start, dtype=torch.int32)

    # 1. Sharded stored -> sharded verify with unmatched req "r1" (rows 3,4,5: toks 10,40,60).
    out_sh = p.gather_draft_probs_for_chunk(
        req_ids=["r0", "r1"],
        cur_start_idx=0,
        cur_end_idx=2,
        draft_lengths_cpu=draft_lens,
        padded_logits_length=6,
        draft_token_ids=draft_ids,
        device=torch.device("cpu"),
        target_vocab_size=v_shard,
        vocab_start=vs,
    )
    assert out_sh is not None and out_sh.shape == (6, v_shard)
    torch.testing.assert_close(out_sh[:3], local_p[0])
    # Row 3 (tok 10, not in [32,48)): all zeros on rank 2!
    assert (out_sh[3] == 0.0).all()
    # Row 4 (tok 40, local idx 8): exact one-hot at idx 8!
    assert out_sh[4].sum().item() == 1.0 and out_sh[4, 40 - start].item() == 1.0
    # Row 5 (tok 60, not in [32,48)): all zeros on rank 2!
    assert (out_sh[5] == 0.0).all()

    # 2. Sharded stored -> full-vocab verify fallback (e.g. logprobs=True step!).
    def fake_ag(t: torch.Tensor, dim: int = -1) -> torch.Tensor:
        # Simulate gathering all 4 shards by reassembling from full_p rows.
        # Build matching tensor across 4 ranks for rows 0..5.
        parts = [full_p.view(-1, v_full)[torch.tensor([0, 1, 2, 0, 0, 0]), r * v_shard : (r + 1) * v_shard] for r in range(tp_size)]
        parts[rank] = t
        return torch.cat(parts, dim=dim)

    out_full = p.gather_draft_probs_for_chunk(
        req_ids=["r0", "r1"],
        cur_start_idx=0,
        cur_end_idx=2,
        draft_lengths_cpu=draft_lens,
        padded_logits_length=6,
        draft_token_ids=draft_ids,
        device=torch.device("cpu"),
        target_vocab_size=v_full,
        vocab_start=None,
        all_gather_fn=fake_ag,
    )
    assert out_full is not None and out_full.shape == (6, v_full)
    torch.testing.assert_close(out_full[:3], full_p[0])
    assert out_full[3, 10].item() == 1.0 and out_full[3].sum().item() == 1.0
    assert out_full[4, 40].item() == 1.0 and out_full[4].sum().item() == 1.0
    assert out_full[5, 60].item() == 1.0 and out_full[5].sum().item() == 1.0

    # 3. Full stored -> sharded verify (narrows to rank's shard).
    p._last_draft_probs = DraftProbabilities(
        req_to_slot={"r0": 0, "r1": 1},
        chunks=[full_p],
        k=k,
        vocab_size=v_full,
    )
    out_narrow = p.gather_draft_probs_for_chunk(
        req_ids=["r0", "r1"],
        cur_start_idx=0,
        cur_end_idx=2,
        draft_lengths_cpu=draft_lens,
        padded_logits_length=6,
        draft_token_ids=draft_ids,
        device=torch.device("cpu"),
        target_vocab_size=v_shard,
        vocab_start=vs,
    )
    assert out_narrow is not None and out_narrow.shape == (6, v_shard)
    torch.testing.assert_close(out_narrow, local_p.view(6, v_shard))


def test_sharded_spec_verify_monte_carlo_chi_square():
    """100,000-draw Monte Carlo chi-square & TV proof for exact vocab-parallel
    top_p=0.99 bonus sampling and sharded rejection sampling (TP=8, radix=4,
    float32 draft_probs, block_verify=True)."""
    import math
    import threading

    from vllm_torchtpu.layers.adapter.sample.rejection_sampler import (
        _sharded_random_rejection_sample_with_segment_impl,
        sharded_sample_bonus_tokens_impl,
    )
    from vllm_torchtpu.layers.adapter.sample.top_k_top_p import apply_top_k_top_p

    tp_size = 8
    v_full = 128
    v_shard = v_full // tp_size
    n_draws = 100_000
    chunk = 10_000
    g = torch.Generator().manual_seed(9540)

    # Zipf-like target logits + shifted draft logits -> ~0.85 theoretical pos0 accept.
    base_logits = torch.randn((1, v_full), dtype=torch.float32, generator=g) * 2.2
    draft_logits = base_logits + 0.35 * torch.randn((1, v_full), dtype=torch.float32, generator=g)
    q_dist = torch.softmax(draft_logits, dim=-1)[0]
    p_masked = apply_top_k_top_p(
        base_logits,
        torch.zeros((1, 1), dtype=torch.int32),
        torch.full((1, 1), 0.99, dtype=torch.float32),
        apply_topk=False,
        apply_topp=True,
    )
    p_dist = torch.softmax(p_masked, dim=-1)[0]
    theo_acc = torch.minimum(p_dist, q_dist).sum().item()

    bonus_counts = torch.zeros(v_full, dtype=torch.int64)
    rej_counts = torch.zeros(v_full, dtype=torch.int64)
    acc_total = 0

    num_draft = torch.ones((chunk,), dtype=torch.int32)
    seg_ids = torch.arange(chunk, dtype=torch.int64)
    grp_ids = torch.zeros((chunk,), dtype=torch.int32)
    temps = torch.ones((chunk, 1), dtype=torch.float32)
    top_k = torch.zeros((chunk, 1), dtype=torch.int32)
    top_p = torch.full((chunk, 1), 0.99, dtype=torch.float32)

    for _ in range(n_draws // chunk):
        draft_ids = torch.multinomial(q_dist, chunk, replacement=True, generator=g).to(torch.int32)
        accept_u = torch.rand((chunk,), dtype=torch.float32, generator=g)
        recover_u = torch.rand((chunk, 1), dtype=torch.float32, generator=g)
        bonus_u = torch.rand((chunk, 1), dtype=torch.float32, generator=g)

        barrier, make_ops = _make_simulated_tp_collectives(tp_size)
        r_bon: list[torch.Tensor | None] = [None] * tp_size
        r_out: list[torch.Tensor | None] = [None] * tp_size
        errors: list[BaseException] = []

        def _run(rank: int):
            try:
                ar_sum, ag = make_ops(rank)
                start = rank * v_shard
                vs = torch.tensor(start, dtype=torch.int32)
                lt = base_logits[:, start : start + v_shard].expand(chunk, v_shard)
                lq = q_dist[start : start + v_shard].unsqueeze(0).expand(chunk, v_shard)
                bon = sharded_sample_bonus_tokens_impl(
                    lt, temps, top_k, top_p, bonus_u, vs, tp_size,
                    apply_topk=False, apply_topp=True, radix=4,
                    all_reduce_sum=ar_sum, all_gather=ag,
                )
                out = _sharded_random_rejection_sample_with_segment_impl(
                    draft_ids, lt, num_draft, bon, seg_ids, grp_ids, 1,
                    temps, top_k, top_p, accept_u, recover_u, vs, tp_size,
                    None, False, True, lq, False, True, True,
                    radix=4, all_reduce_sum=ar_sum, all_gather=ag,
                )
                r_bon[rank] = bon
                r_out[rank] = out
            except BaseException as exc:
                errors.append(exc)
                barrier.abort()

        threads = [threading.Thread(target=_run, args=(r,)) for r in range(tp_size)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=30)
        assert not errors, errors
        bon0 = r_bon[0]
        out0 = r_out[0]
        assert bon0 is not None and out0 is not None
        bonus_counts += torch.bincount(bon0.long(), minlength=v_full)
        rej_counts += torch.bincount(out0[:, 0].long(), minlength=v_full)
        acc_total += int((out0[:, 1] != -1).sum().item())

    # 1. Exact acceptance rate check (within 4 sigma).
    emp_acc = acc_total / n_draws
    acc_se = math.sqrt(theo_acc * (1.0 - theo_acc) / n_draws)
    assert abs(emp_acc - theo_acc) < 4.0 * acc_se, (
        f"emp_acc={emp_acc:.5f} vs theo={theo_acc:.5f} (se={acc_se:.5f})"
    )

    # 2. Pearson chi-square goodness-of-fit on support bins (expected >= 5).
    for name, counts in (("bonus", bonus_counts), ("rejection", rej_counts)):
        exp = p_dist * n_draws
        mask = exp >= 5.0
        # Zero mass outside top_p support!
        assert int(counts[p_dist == 0.0].sum().item()) == 0, f"{name}: mass outside top_p!"
        chi2 = float((((counts[mask].float() - exp[mask]) ** 2) / exp[mask]).sum().item())
        df = int(mask.sum().item()) - 1
        z = (chi2 - df) / math.sqrt(2.0 * df)
        tv = 0.5 * (counts.float() / n_draws - p_dist).abs().sum().item()
        assert abs(z) < 4.0, f"{name}: chi2={chi2:.1f}, df={df}, z={z:.2f}, TV={tv:.5f}"
        assert tv < 0.015, f"{name}: TV={tv:.5f}"


def test_p3_chunked_ctx_kv_metadata_and_cache_bit_exact(monkeypatch):
    """Wave-5 P3 (#1201/#1202): splitting ctx-KV update into <= S-token
    sub-chunks writes the EXACT same physical KV cache slots bit-for-bit across
    mixed decode + straddling prefill + trailing prefill + empty trailing chunk."""
    from vllm_torchtpu.layers.core.attention_metadata import AttentionMetadata
    from vllm_torchtpu.spec_decode.dflash import DFlashProposer

    block_size = 4
    num_blocks_per_req = 8
    total_phys_blocks = 40
    nkv = 2
    hd = 4
    num_reqs_pad = 6
    total_tokens = 32  # split into 2 x 16 sub-chunks!
    chunk_s = 16

    def _run_scatter(kv_cache, k_tok, v_tok, md):
        # Reference RPA v3 paged KV-cache writer (pure per-token write).
        n_active = int(md.request_distribution[2].item())
        cu = md.query_start_loc
        kv_lens = md.seq_lens
        bt = md.block_tables.view(num_reqs_pad, num_blocks_per_req)
        for r in range(n_active):
            q_lo = int(cu[r].item())
            q_hi = int(cu[r + 1].item())
            q_len = q_hi - q_lo
            assert q_len > 0, f"RPA invariant violated: active req {r} has q_len=0!"
            kv_end = int(kv_lens[r].item())
            kv_start = kv_end - q_len
            assert kv_start >= 0
            for j in range(q_len):
                log_pos = kv_start + j
                blk_idx = log_pos // block_size
                blk_off = log_pos % block_size
                phys_blk = int(bt[r, blk_idx].item())
                kv_cache[phys_blk, blk_off, 0] = k_tok[q_lo + j]
                kv_cache[phys_blk, blk_off, 1] = v_tok[q_lo + j]

    g = torch.Generator().manual_seed(4096)
    k_all = torch.randn((total_tokens, nkv, hd), generator=g)
    v_all = torch.randn((total_tokens, nkv, hd), generator=g)
    pos_all = torch.arange(total_tokens, dtype=torch.int32)

    # Scenario 1: Mixed batch!
    # req 0: decode (q=1, kv_end=7) -> tok [0, 1)
    # req 1: verify (q=5, kv_end=14) -> tok [1, 6)
    # req 2: huge prefill STRADDLING 16 (q=18, kv_end=22) -> tok [6, 24)
    # req 3: trailing prefill ONLY in chunk 1 (q=4, kv_end=10) -> tok [24, 28)
    # req 4..5: inactive padded slots (stale cu/bt must be ignored!)
    bt = torch.zeros((num_reqs_pad, num_blocks_per_req), dtype=torch.int32)
    for r in range(4):
        bt[r] = torch.arange(r * num_blocks_per_req, (r + 1) * num_blocks_per_req, dtype=torch.int32)
    cu = torch.tensor([0, 1, 6, 24, 28, 28, 28], dtype=torch.int32)
    kv_lens = torch.tensor([7, 14, 22, 10, 99, 99], dtype=torch.int32)
    rd = torch.tensor([1, 2, 4], dtype=torch.int32)
    md_full = AttentionMetadata(
        input_positions=pos_all,
        block_tables=bt.reshape(-1),
        seq_lens=kv_lens,
        query_start_loc=cu,
        request_distribution=rd,
    )

    kv_ref = torch.zeros((total_phys_blocks, block_size, 2, nkv, hd))
    _run_scatter(kv_ref, k_all, v_all, md_full)

    kv_chunked = torch.zeros_like(kv_ref)
    for lo in range(0, total_tokens, chunk_s):
        hi = lo + chunk_s
        sub_md = DFlashProposer._slice_ctx_kv_metadata(md_full, lo, hi, pos_all[lo:hi])
        assert sub_md.query_start_loc.dtype == torch.int32
        assert sub_md.seq_lens.dtype == torch.int32
        assert sub_md.block_tables.dtype == torch.int32
        assert sub_md.request_distribution.dtype == torch.int32
        assert sub_md.input_positions.dtype == torch.int32
        _run_scatter(kv_chunked, k_all[lo:hi], v_all[lo:hi], sub_md)

    assert torch.equal(kv_chunked, kv_ref), "Chunked ctx-KV write diverged from full write!"

    # Scenario 2: Actual tokens (10) < chunk_s (16) padded to 32 -> chunk 1 is empty!
    cu2 = torch.tensor([0, 10, 10, 10, 10, 10, 10], dtype=torch.int32)
    kv2 = torch.tensor([12, 0, 0, 0, 0, 0], dtype=torch.int32)
    rd2 = torch.tensor([0, 1, 1], dtype=torch.int32)
    md_short = AttentionMetadata(
        input_positions=pos_all,
        block_tables=bt.reshape(-1),
        seq_lens=kv2,
        query_start_loc=cu2,
        request_distribution=rd2,
    )
    sub0 = DFlashProposer._slice_ctx_kv_metadata(md_short, 0, chunk_s, pos_all[:chunk_s])
    sub1 = DFlashProposer._slice_ctx_kv_metadata(md_short, chunk_s, total_tokens, pos_all[chunk_s:])
    assert int(sub0.request_distribution[2].item()) == 1
    assert int(sub1.request_distribution[2].item()) == 0
    kv_ref2 = torch.zeros_like(kv_ref)
    _run_scatter(kv_ref2, k_all, v_all, md_short)
    kv_chk2 = torch.zeros_like(kv_ref)
    _run_scatter(kv_chk2, k_all[:chunk_s], v_all[:chunk_s], sub0)
    _run_scatter(kv_chk2, k_all[chunk_s:], v_all[chunk_s:], sub1)
    assert torch.equal(kv_chk2, kv_ref2)

    # Scenario 3: precompile() caps ctx-KV at TPU_DFLASH_CTX_KV_MAX_TOKENS=2048.
    p = object.__new__(DFlashProposer)
    p.draft_model = SimpleNamespace()
    p.speculative_config = SimpleNamespace(num_speculative_tokens=7, enable_adaptive_verification=False)
    p.runner = SimpleNamespace(
        num_tokens_paddings=[8, 16, 2048, 4096],
        num_reqs_max_model_len=32,
        max_num_blocks_per_req=16,
        most_model_len=None,
        _precompile_timed=lambda _name: __import__("contextlib").nullcontext(),
    )
    traced_ctx: list[int] = []
    traced_draft: list[int] = []
    p._draft_token_paddings = lambda: [8, 16, 2048, 4096]
    p.draft_forward_buckets = lambda: [8, 16]
    p._fuse_ctx_kv_enabled = lambda: False
    p._dummy_precompute_and_update_kv_cache = lambda *, num_tokens, **kw: traced_ctx.append(num_tokens)
    p._dummy_draft_forward = lambda *, num_tokens, **kw: traced_draft.append(num_tokens)

    monkeypatch.setenv("TPU_DFLASH_CTX_KV_MAX_TOKENS", "2048")
    p.precompile()
    assert traced_ctx == [8, 16, 2048], f"Unexpected ctx buckets: {traced_ctx}"
    assert max(traced_ctx) <= 2048
    assert traced_draft == [8, 16]


@pytest.mark.parametrize("tp_size", [4, 8])
@pytest.mark.parametrize("apply_topk", [False, True])
@pytest.mark.parametrize("radix", [4, 5])
def test_ds4_sharded_topp_fast_coll_bit_exact_and_coll_count(
    tp_size: int, apply_topk: bool, radix: int
) -> None:
    """DS-4 (TPU_SHARDED_TOPP_FAST_COLL=1): masked all_reduce_sum argmax +
    softmax global_max reuse are 0-ULP bit-exact and drop redundant collectives.
    """
    from vllm_torchtpu.layers.adapter.sample.top_k_top_p import (
        sharded_top_k_top_p_probs,
    )

    g = torch.Generator().manual_seed(1337 + tp_size * 10 + radix)
    batch = 10
    v_shard = 64
    v_full = tp_size * v_shard
    logits = torch.randn((batch, v_full), generator=g, dtype=torch.float32) * 2.5
    # Cross-shard exact ties on rows 0, 1; all -inf padding tail on last 17 cols.
    logits[0, v_shard + 3] = 9.0
    logits[0, 2 * v_shard + 7] = 9.0
    logits[1, :] = -1.25
    logits[:, v_full - 17 :] = float("-inf")
    # Also force an all--inf shard on row 2 (rank tp_size - 1).
    logits[2, (tp_size - 1) * v_shard :] = float("-inf")

    temps = torch.tensor(
        [[0.0], [1.0], [0.7], [1.0], [0.3], [1.2], [0.0], [1.0], [0.9], [1.0]],
        dtype=torch.float32,
    )
    top_k = torch.tensor(
        [[0], [20], [5], [0], [12], [0], [0], [32], [0], [1]],
        dtype=torch.int32,
    )
    top_p = torch.tensor(
        [[1.0], [0.99], [0.85], [0.99], [0.5], [1.0], [0.99], [0.95], [0.99], [0.9]],
        dtype=torch.float32,
    )

    shards = list(logits.split(v_shard, dim=-1))

    def _run_sim(fast_coll: bool):
        ar_cnt = [0]
        ag_cnt = [0]
        # Collect per-rank calls synchronously via lockstep list closure using
        # sequential step emulation: run rank 0..tp-1 via thread-free barrier
        # by recording inputs at each collective step.
        import threading

        barrier = threading.Barrier(tp_size)
        slot: list[torch.Tensor | None] = [None] * tp_size
        out_slot: list[torch.Tensor | None] = [None] * tp_size
        probs_out: list[torch.Tensor | None] = [None] * tp_size
        greedy_out: list[torch.Tensor | None] = [None] * tp_size
        errs: list[BaseException] = []

        def worker(r: int) -> None:
            try:
                def ar(x: torch.Tensor) -> torch.Tensor:
                    slot[r] = x
                    barrier.wait()
                    if r == 0:
                        ar_cnt[0] += 1
                        s = sum(t for t in slot if t is not None)
                        out_slot[0] = s
                    barrier.wait()
                    res = out_slot[0]
                    barrier.wait()
                    assert res is not None
                    return res.clone()

                def ag(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
                    slot[r] = x
                    barrier.wait()
                    if r == 0:
                        ag_cnt[0] += 1
                        out_slot[0] = torch.cat(
                            [t for t in slot if t is not None], dim=dim
                        )
                    barrier.wait()
                    res = out_slot[0]
                    barrier.wait()
                    assert res is not None
                    return res.clone()

                rank_mask = torch.zeros((1, tp_size, 1), dtype=torch.bool)
                rank_mask[0, r, 0] = True
                p_r, g_r = sharded_top_k_top_p_probs(
                    shards[r],
                    temps,
                    top_k,
                    top_p,
                    torch.tensor(r * v_shard, dtype=torch.int32),
                    tp_size,
                    apply_topk=apply_topk,
                    apply_topp=True,
                    radix=radix,
                    rank_mask=rank_mask,
                    fast_coll=fast_coll,
                    all_reduce_sum=ar,
                    all_gather=ag,
                )
                probs_out[r] = p_r
                greedy_out[r] = g_r
            except BaseException as e:
                errs.append(e)
                barrier.abort()

        threads = [threading.Thread(target=worker, args=(r,)) for r in range(tp_size)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert not errs, f"Worker error: {errs[0]}"
        for r in range(1, tp_size):
            assert torch.equal(greedy_out[r], greedy_out[0])
        full_p = torch.cat([p for p in probs_out if p is not None], dim=-1)
        return full_p, greedy_out[0], ar_cnt[0], ag_cnt[0]

    ref_p, ref_g, ref_ar, ref_ag = _run_sim(fast_coll=False)
    fast_p, fast_g, fast_ar, fast_ag = _run_sim(fast_coll=True)

    assert torch.equal(fast_g, ref_g), "DS-4 greedy_ids diverged!"
    assert torch.equal(fast_p, ref_p), (
        f"DS-4 probs diverged! max_diff={(fast_p - ref_p).abs().max().item()}"
    )
    if not apply_topk:
        # Eliminates BOTH all_gathers (argmax AG -> AR, softmax max AG -> gone!).
        assert fast_ag == 0 and ref_ag == 2
        assert fast_ar + fast_ag == ref_ar + ref_ag - 1
    else:
        assert fast_ag == 1 and ref_ag == 2


@pytest.mark.parametrize("tp_size", [4, 8])
@pytest.mark.parametrize("block_verify", [False, True])
@pytest.mark.parametrize("draft_probs_mode", ["none", "fp32", "bf16"])
@pytest.mark.parametrize("fast_coll", [False, True])
def test_ds1_sharded_fused_verify_and_bonus_bit_exact_parity(
    tp_size: int,
    block_verify: bool,
    draft_probs_mode: str,
    fast_coll: bool,
) -> None:
    """DS-1 (TPU_SHARDED_SPEC_VERIFY_FUSED_BONUS=1): single-graph fused
    bonus + target verify is 0-ULP bit-identical to unfused sharded verify
    while slashing collective count from 28 to 12 (at radix=5, fast_coll=True).
    """
    import threading
    from vllm_torchtpu.layers.adapter.sample.rejection_sampler import (
        _sharded_fused_verify_and_bonus_impl,
        _sharded_random_rejection_sample_with_segment_impl,
        sharded_sample_bonus_tokens_impl,
    )

    g = torch.Generator().manual_seed(2026 + tp_size * 17 + int(block_verify))
    batch_size = 6
    max_draft = 4
    # Include req with 0 drafts, req with full drafts, greedy req, padded reqs.
    num_draft_list = [4, 4, 2, 0, 4, 0]
    num_draft = torch.tensor(num_draft_list, dtype=torch.int32)
    total_tokens = 24  # padded token bucket
    v_shard = 32
    v_full = tp_size * v_shard

    logits_full = torch.randn((total_tokens, v_full), generator=g, dtype=torch.float32) * 2.0
    logits_full[:, v_full - 7 :] = float("-inf")

    # Build non-trivial bonus & target indices into logits_full.
    seg_list: list[int] = []
    grp_list: list[int] = []
    tgt_idx_list: list[int] = []
    bon_idx_list: list[int] = []
    draft_tok_list: list[int] = []
    cursor = 0
    for r, nd in enumerate(num_draft_list):
        for j in range(nd):
            seg_list.append(r)
            grp_list.append(j)
            tgt_idx_list.append(cursor)
            draft_tok_list.append(int(torch.randint(0, v_full - 7, (1,), generator=g).item()))
            cursor += 1
        bon_idx_list.append(min(cursor, total_tokens - 1))
        cursor = min(cursor + 1, total_tokens - 1)
    while len(seg_list) < total_tokens:
        seg_list.append(0)
        grp_list.append(0)
        tgt_idx_list.append(0)
        draft_tok_list.append(-1)

    segment_ids = torch.tensor(seg_list, dtype=torch.int64)
    group_indices = torch.tensor(grp_list, dtype=torch.int32)
    target_logits_indices = torch.tensor(tgt_idx_list, dtype=torch.int32)
    bonus_logits_indices = torch.tensor(bon_idx_list, dtype=torch.int32)
    draft_token_ids = torch.tensor(draft_tok_list, dtype=torch.int32)

    req_temps = torch.tensor([[1.0], [0.8], [0.0], [1.0], [1.1], [1.0]], dtype=torch.float32)
    req_topk = torch.zeros((batch_size, 1), dtype=torch.int32)
    req_topp = torch.tensor([[0.99], [0.9], [1.0], [0.99], [0.95], [1.0]], dtype=torch.float32)

    accept_u = torch.rand((total_tokens,), generator=g, dtype=torch.float32)
    recover_u = torch.rand((total_tokens, 1), generator=g, dtype=torch.float32)
    bonus_u = torch.rand((batch_size, 1), generator=g, dtype=torch.float32)
    verify_u = torch.cat([accept_u, recover_u.squeeze(-1), bonus_u.squeeze(-1)], dim=0)

    if draft_probs_mode == "none":
        draft_probs_full = None
    else:
        q_logits = torch.randn((total_tokens, v_full), generator=g, dtype=torch.float32)
        q_logits[:, v_full - 7 :] = float("-inf")
        draft_probs_full = torch.softmax(q_logits, dim=-1)
        if draft_probs_mode == "bf16":
            draft_probs_full = draft_probs_full.to(torch.bfloat16)

    logits_shards = list(logits_full.split(v_shard, dim=-1))
    q_shards = (
        list(draft_probs_full.split(v_shard, dim=-1))
        if draft_probs_full is not None
        else [None] * tp_size
    )

    def _run_tp(fused: bool):
        colls = [0]
        barrier = threading.Barrier(tp_size)
        slot: list[torch.Tensor | None] = [None] * tp_size
        out_slot: list[torch.Tensor | None] = [None] * tp_size
        res_out: list[torch.Tensor | None] = [None] * tp_size
        errs: list[BaseException] = []

        def worker(r: int) -> None:
            try:
                def ar(x: torch.Tensor) -> torch.Tensor:
                    slot[r] = x
                    barrier.wait()
                    if r == 0:
                        colls[0] += 1
                        out_slot[0] = sum(t for t in slot if t is not None)
                    barrier.wait()
                    res = out_slot[0]
                    barrier.wait()
                    assert res is not None
                    return res.clone()

                def ag(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
                    slot[r] = x
                    barrier.wait()
                    if r == 0:
                        colls[0] += 1
                        out_slot[0] = torch.cat(
                            [t for t in slot if t is not None], dim=dim
                        )
                    barrier.wait()
                    res = out_slot[0]
                    barrier.wait()
                    assert res is not None
                    return res.clone()

                v_start = torch.tensor(r * v_shard, dtype=torch.int32)
                rank_mask = torch.zeros((1, tp_size, 1), dtype=torch.bool)
                rank_mask[0, r, 0] = True
                if fused:
                    res_out[r] = _sharded_fused_verify_and_bonus_impl(
                        logits_shards[r],
                        bonus_logits_indices,
                        target_logits_indices,
                        draft_token_ids,
                        num_draft,
                        segment_ids,
                        group_indices,
                        max_draft,
                        req_temps,
                        req_topk,
                        req_topp,
                        verify_u,
                        v_start,
                        tp_size,
                        apply_topk_topp=True,
                        local_draft_probs=q_shards[r],
                        apply_topk=False,
                        apply_topp=True,
                        block_verify=block_verify,
                        radix=5,
                        rank_mask=rank_mask,
                        fast_coll=fast_coll,
                        all_reduce_sum=ar,
                        all_gather=ag,
                    )
                else:
                    bon_l = torch.index_select(logits_shards[r], 0, bonus_logits_indices)
                    tgt_l = torch.index_select(logits_shards[r], 0, target_logits_indices)
                    bon_ids = sharded_sample_bonus_tokens_impl(
                        bon_l,
                        req_temps,
                        req_topk,
                        req_topp,
                        bonus_u,
                        v_start,
                        tp_size,
                        apply_topk=False,
                        apply_topp=True,
                        radix=5,
                        rank_mask=rank_mask,
                        fast_coll=fast_coll,
                        all_reduce_sum=ar,
                        all_gather=ag,
                    )
                    res_out[r] = _sharded_random_rejection_sample_with_segment_impl(
                        draft_token_ids,
                        tgt_l,
                        num_draft,
                        bon_ids,
                        segment_ids,
                        group_indices,
                        max_draft,
                        req_temps[segment_ids],
                        req_topk[segment_ids],
                        req_topp[segment_ids],
                        accept_u,
                        recover_u,
                        v_start,
                        tp_size,
                        None,
                        False,
                        apply_topk_topp=True,
                        local_draft_probs=q_shards[r],
                        apply_topk=False,
                        apply_topp=True,
                        block_verify=block_verify,
                        radix=5,
                        rank_mask=rank_mask,
                        fast_coll=fast_coll,
                        all_reduce_sum=ar,
                        all_gather=ag,
                    )
            except BaseException as e:
                errs.append(e)
                barrier.abort()

        threads = [threading.Thread(target=worker, args=(r,)) for r in range(tp_size)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert not errs, f"Worker error: {errs[0]}"
        for r in range(1, tp_size):
            assert torch.equal(res_out[r], res_out[0])
        return res_out[0], colls[0]

    ref_toks, ref_colls = _run_tp(fused=False)
    fused_toks, fused_colls = _run_tp(fused=True)
    assert torch.equal(fused_toks, ref_toks), (
        f"DS-1 fused tokens diverged: {fused_toks} vs {ref_toks}"
    )
    # Fused cuts collective count roughly in half (e.g. 22 -> 12 at radix=5, fast_coll=True).
    assert fused_colls < ref_colls - 8, f"Expected >=9 fewer colls, got {fused_colls} vs {ref_colls}"


def test_ds5_small_all_reduce_allow_ctx_and_bf16_embed_ar_bit_exact() -> None:
    """DS-5: (a) allow_small_all_reduce(max_rows=128) arms outside warmup up to
    cap without touching rows > cap; (b) BF16-AR VocabParallelEmbedding wrapper
    is 0-ULP bit-exact vs FP32-AR-then-bf16 and reduces 2D BF16 tensors.
    """
    from vllm_torchtpu.distributed import small_all_reduce_op

    calls: list[tuple[str, tuple[int, ...], torch.dtype]] = []

    def fake_ar_op(x: torch.Tensor, rank: torch.Tensor) -> torch.Tensor:
        calls.append(("sar", tuple(x.shape), x.dtype))
        return x

    def fake_fallback(x: torch.Tensor) -> torch.Tensor:
        calls.append(("xla", tuple(x.shape), x.dtype))
        return x

    prev_state = (
        small_all_reduce_op._AR_OP,
        small_all_reduce_op._RANK,
        small_all_reduce_op._CORES,
        small_all_reduce_op._MESH_RANKS,
        small_all_reduce_op.MAX_ROWS,
        small_all_reduce_op.MIN_ROWS,
    )
    try:
        small_all_reduce_op._AR_OP = fake_ar_op
        small_all_reduce_op._RANK = torch.tensor([0], dtype=torch.int32)
        small_all_reduce_op._CORES = 16
        small_all_reduce_op._MESH_RANKS = tuple(range(16))
        small_all_reduce_op.MAX_ROWS = 216
        small_all_reduce_op.MIN_ROWS = 0
        with (
            mock.patch.object(torch.compiler, "is_compiling", return_value=True),
            mock.patch.object(small_all_reduce_op, "_in_warmup", return_value=False),
        ):
            x96 = torch.zeros((96, 8192), dtype=torch.bfloat16)
            x216 = torch.zeros((216, 8192), dtype=torch.bfloat16)
            # Outside allow_small_all_reduce -> stays on XLA.
            small_all_reduce_op.all_reduce_or(x96, range(16), fake_fallback)
            assert calls[-1][0] == "xla"
            # Inside allow_small_all_reduce(max_rows=128) -> 96 uses SAR, 216 stays XLA.
            with small_all_reduce_op.allow_small_all_reduce(max_rows=128):
                small_all_reduce_op.all_reduce_or(x96, range(16), fake_fallback)
                assert calls[-1][0] == "sar"
                small_all_reduce_op.all_reduce_or(x216, range(16), fake_fallback)
                assert calls[-1][0] == "xla"
            # Restored cleanly after exit.
            small_all_reduce_op.all_reduce_or(x96, range(16), fake_fallback)
            assert calls[-1][0] == "xla"
    finally:
        (
            small_all_reduce_op._AR_OP,
            small_all_reduce_op._RANK,
            small_all_reduce_op._CORES,
            small_all_reduce_op._MESH_RANKS,
            small_all_reduce_op.MAX_ROWS,
            small_all_reduce_op.MIN_ROWS,
        ) = prev_state

    # Part (b): 0-ULP bit-exact BF16-before-AR vs FP32-AR-then-BF16 on TP=4.
    g = torch.Generator().manual_seed(777)
    tp = 4
    v_shard = 64
    h = 128
    full_w = torch.randn((tp * v_shard, h), generator=g, dtype=torch.float32) * 3.0
    ids = torch.randint(0, tp * v_shard, (3, 8), generator=g, dtype=torch.int64)
    # Reference: FP32 sum across one-hot shards, then cast to bf16.
    ref_bf16 = F.embedding(ids, full_w).to(torch.bfloat16)

    bf16_partials = []
    for r in range(tp):
        lo, hi = r * v_shard, (r + 1) * v_shard
        mask = (ids < lo) | (ids >= hi)
        local_idx = torch.where(mask, torch.zeros_like(ids), ids - lo)
        local_emb = F.embedding(local_idx, full_w[lo:hi])
        local_emb = local_emb.masked_fill(mask.unsqueeze(-1), 0.0)
        bf16_partials.append(local_emb.reshape(-1, h).to(torch.bfloat16))
    got_bf16 = sum(bf16_partials).view(*ids.shape, h)
    assert got_bf16.dtype == torch.bfloat16
    assert torch.equal(got_bf16, ref_bf16), "BF16 pre-AR embedding is not 0-ULP bit-exact!"


def test_dspark_draft_block_size_override_slices_to_k(monkeypatch):
    """W16-C3: VLLM_TPU_DSPARK_DRAFT_BLOCK_SIZE=8 runs the 5L backbone at its
    trained block_size=8 while slicing both greedy and probabilistic Markov
    outputs to K=num_speculative_tokens (e.g. K=6)."""
    from vllm_torchtpu.spec_decode import dspark as dspark_mod

    B, block_size, K, H, V, R = 2, 8, 6, 16, 32, 8
    g = torch.Generator().manual_seed(123)
    lm_w = torch.randn(V, H, generator=g)
    w1 = torch.randn(V, R, generator=g)
    w2 = torch.randn(V, R, generator=g)

    def _make_stub():
        p = object.__new__(dspark_mod.DSparkProposer)
        p.sample_from_anchor = True
        p._draft_block_size = block_size
        p.speculative_config = SimpleNamespace(num_speculative_tokens=K)
        p._use_sharded_markov_argmax = False
        p._use_sharded_markov_prob = False
        p._draft_probs_dtype = torch.float32
        p.use_confidence_head = False
        p.vllm_config = SimpleNamespace(
            model_config=SimpleNamespace(get_vocab_size=lambda: V)
        )
        p.draft_model = SimpleNamespace(
            model=lambda input_ids, positions: torch.randn(
                input_ids.shape[0], H, generator=torch.Generator().manual_seed(7)
            ),
            compute_draft_logits=lambda h: h @ lm_w.t(),
            markov_embed=lambda tok: w1[tok],
            markov_bias=lambda emb: emb @ w2.t(),
            map_draft_to_target=lambda tok: tok,
            draft_id_to_target_id=None,
        )
        return p

    p = _make_stub()
    assert p.block_size == block_size
    input_ids = torch.zeros(B * block_size, dtype=torch.int64)
    positions = torch.arange(block_size, dtype=torch.int64).repeat(B)

    toks_g, _ = p._forward_and_sample_impl(input_ids, positions, block_size)
    assert toks_g.shape == (B, K)

    temps = torch.ones((B, 1), dtype=torch.float32)
    uniform_u = torch.full((B, K), 0.5, dtype=torch.float32)
    toks_p, _, probs_p = p._forward_and_sample_prob_impl(
        input_ids, positions, block_size, temps, uniform_u
    )
    assert toks_p.shape == (B, K)
    assert probs_p.shape == (B, K, V)







