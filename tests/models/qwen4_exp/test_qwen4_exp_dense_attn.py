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
"""CPU unit tests for Qwen4Exp dense Batched RPA (tokamax) and w8a8 gating."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import pytest
import torch
import vllm.model_executor.layers.linear as vllm_linear
import vllm.model_executor.layers.rotary_embedding as vllm_rope
import vllm.model_executor.parameter as vllm_parameter
from transformers import Qwen4ExpTextConfig
from vllm.config import (
    CacheConfig,
    DeviceConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.distributed import parallel_state
from vllm.v1.kv_cache_layout import KVCacheLayout

from vllm_torchtpu.models.qwen4_exp import config as qwen4_config_mod
from vllm_torchtpu.models.qwen4_exp.adapter import dense_attn as dense_attn_mod
from vllm_torchtpu.models.qwen4_exp.layers.attention import Qwen4ExpAttention
from vllm_torchtpu.models.qwen4_exp.layers.attention import attention as attn_mod
from vllm_torchtpu.models.qwen4_exp.layers.attention.plan import (
    AttentionDesc,
    AttentionPlan,
    CoreAttn,
)

if TYPE_CHECKING:
    from vllm.config import ModelConfig


def _make_fake_tokamax_op(
    *, with_quantize_p: bool = True, bad_kv_shape: bool = False
) -> tuple[Any, list[dict[str, Any]]]:
    calls: list[dict[str, Any]] = []

    if with_quantize_p:

        def fake_op(
            queries: torch.Tensor,
            keys: torch.Tensor,
            values: torch.Tensor,
            kv_cache: torch.Tensor,
            kv_lens: torch.Tensor,
            page_indices: torch.Tensor,
            cu_q_lens: torch.Tensor,
            distribution: torch.Tensor,
            cp_rank: torch.Tensor | None = None,
            *,
            use_causal_mask: bool = True,
            sm_scale: float = 1.0,
            sliding_window: int | None = None,
            soft_cap: float | None = None,
            q_scale: float | None = None,
            k_scale: float | None = None,
            v_scale: float | None = None,
            skip_kv_update: bool = False,
            kv_layout: str = "head_along_sublane",
            decode_query_size: int = 1,
            quantize_p: bool = False,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            del cp_rank
            calls.append(
                {
                    "args": (
                        queries,
                        keys,
                        values,
                        kv_cache,
                        kv_lens,
                        page_indices,
                        cu_q_lens,
                        distribution,
                    ),
                    "kwargs": {
                        "use_causal_mask": use_causal_mask,
                        "sm_scale": sm_scale,
                        "sliding_window": sliding_window,
                        "soft_cap": soft_cap,
                        "q_scale": q_scale,
                        "k_scale": k_scale,
                        "v_scale": v_scale,
                        "skip_kv_update": skip_kv_update,
                        "kv_layout": kv_layout,
                        "decode_query_size": decode_query_size,
                        "quantize_p": quantize_p,
                    },
                }
            )
            out = torch.full_like(queries, 3.0)
            new_kv = (
                torch.zeros((1,), dtype=kv_cache.dtype)
                if bad_kv_shape
                else torch.ones_like(kv_cache)
            )
            return out, new_kv

    else:

        def fake_op(
            queries: torch.Tensor,
            keys: torch.Tensor,
            values: torch.Tensor,
            kv_cache: torch.Tensor,
            kv_lens: torch.Tensor,
            page_indices: torch.Tensor,
            cu_q_lens: torch.Tensor,
            distribution: torch.Tensor,
            cp_rank: torch.Tensor | None = None,
            *,
            use_causal_mask: bool = True,
            sm_scale: float = 1.0,
            sliding_window: int | None = None,
            soft_cap: float | None = None,
            q_scale: float | None = None,
            k_scale: float | None = None,
            v_scale: float | None = None,
            skip_kv_update: bool = False,
            kv_layout: str = "head_along_sublane",
            decode_query_size: int = 1,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            del cp_rank
            calls.append(
                {
                    "args": (
                        queries,
                        keys,
                        values,
                        kv_cache,
                        kv_lens,
                        page_indices,
                        cu_q_lens,
                        distribution,
                    ),
                    "kwargs": {
                        "use_causal_mask": use_causal_mask,
                        "sm_scale": sm_scale,
                        "sliding_window": sliding_window,
                        "soft_cap": soft_cap,
                        "q_scale": q_scale,
                        "k_scale": k_scale,
                        "v_scale": v_scale,
                        "skip_kv_update": skip_kv_update,
                        "kv_layout": kv_layout,
                        "decode_query_size": decode_query_size,
                    },
                }
            )
            return torch.full_like(queries, 3.0), torch.ones_like(kv_cache)

    return fake_op, calls


def _sample_inputs(kv_dtype: torch.dtype = torch.float8_e4m3fn) -> dict[str, Any]:
    packing = 4 // kv_dtype.itemsize
    return {
        "q": torch.ones((4, 8, 128), dtype=torch.bfloat16),
        "k": torch.full((4, 2, 128), 2.0, dtype=torch.bfloat16),
        "v": torch.full((4, 2, 128), 4.0, dtype=torch.bfloat16),
        "kv_cache": torch.zeros((4, 16, 4 // packing, packing, 128), dtype=kv_dtype),
        "seq_lens": torch.tensor([4, 0], dtype=torch.int64),
        "block_tables": torch.arange(8, dtype=torch.int64).view(2, 4),
        "query_start_loc": torch.tensor([0, 4, 4], dtype=torch.int64),
        "request_distribution": torch.tensor([0, 0, 1], dtype=torch.int64),
        "sm_scale": 128**-0.5,
    }


def test_plan_selects_batched_rpa_for_dense_nhd_and_falls_back_for_hd64() -> None:
    desc_128 = AttentionDesc(
        num_heads=16,
        num_kv_heads=2,
        head_dim=128,
        dtype=torch.bfloat16,
        kv_cache_dtype=torch.float8_e4m3fn,
        kv_layout=KVCacheLayout.LBNHC,
        sparse=False,
    )
    assert AttentionPlan.resolve(desc_128).core_attn is CoreAttn.BATCHED_RPA
    assert (
        AttentionPlan.resolve(desc_128, core_attn=CoreAttn.RPA_V3).core_attn
        is CoreAttn.RPA_V3
    )

    desc_64 = AttentionDesc(
        num_heads=16,
        num_kv_heads=2,
        head_dim=64,
        dtype=torch.bfloat16,
        kv_cache_dtype=torch.float8_e4m3fn,
        kv_layout=KVCacheLayout.LBNHC,
        sparse=False,
    )
    assert AttentionPlan.resolve(desc_64).core_attn is CoreAttn.RPA_V3

    # Folded FP8 KV (head_dim > 128) falls back; bf16 head_dim=256 uses BATCHED_RPA.
    desc_256_fp8 = AttentionDesc(
        num_heads=16,
        num_kv_heads=2,
        head_dim=256,
        dtype=torch.bfloat16,
        kv_cache_dtype=torch.float8_e4m3fn,
        kv_layout=KVCacheLayout.LBNHC,
        sparse=False,
    )
    assert AttentionPlan.resolve(desc_256_fp8).core_attn is CoreAttn.RPA_V3
    with pytest.raises(ValueError, match="No compatible"):
        AttentionPlan.resolve(desc_256_fp8, core_attn=CoreAttn.BATCHED_RPA)

    desc_256_bf16 = AttentionDesc(
        num_heads=16,
        num_kv_heads=2,
        head_dim=256,
        dtype=torch.bfloat16,
        kv_cache_dtype=torch.bfloat16,
        kv_layout=KVCacheLayout.LBNHC,
        sparse=False,
    )
    assert AttentionPlan.resolve(desc_256_bf16).core_attn is CoreAttn.BATCHED_RPA


def test_adapter_forwards_args_quantizes_fp8_kv_and_writes_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_op, calls = _make_fake_tokamax_op(with_quantize_p=True)
    monkeypatch.setattr(dense_attn_mod, "_load_batched_rpa_op", lambda: fake_op)

    inputs = _sample_inputs(torch.float8_e4m3fn)
    out = dense_attn_mod.batched_rpa_attention(
        **inputs,
        q_scale=0.25,
        k_scale=0.5,
        v_scale=2.0,
        skip_kv_update=True,
        decode_query_size=2,
        quantize_p=True,
    )

    assert len(calls) == 1
    args = calls[0]["args"]
    kwargs = calls[0]["kwargs"]
    # K/V quantized to fp8 using k_scale / v_scale.
    assert args[1].dtype == torch.float8_e4m3fn
    assert args[2].dtype == torch.float8_e4m3fn
    assert torch.all(args[1].float() == 4.0)
    assert torch.all(args[2].float() == 2.0)
    # 5D KV cache passed directly; metadata cast to int32 and block_tables 1D.
    assert args[3].shape == inputs["kv_cache"].shape
    assert args[4].dtype == torch.int32
    assert args[5].dtype == torch.int32
    assert args[5].ndim == 1
    assert args[6].dtype == torch.int32
    assert args[7].dtype == torch.int32
    assert kwargs["q_scale"] == 0.25
    assert kwargs["k_scale"] == 0.5
    assert kwargs["v_scale"] == 2.0
    assert kwargs["skip_kv_update"] is True
    assert kwargs["decode_query_size"] == 2
    assert kwargs["quantize_p"] is True
    assert torch.all(out == 3.0)
    assert torch.all(inputs["kv_cache"].float() == 1.0)


def test_adapter_warns_once_and_drops_w8a8_when_tokamax_lacks_quantize_p(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    fake_op, calls = _make_fake_tokamax_op(with_quantize_p=False)
    monkeypatch.setattr(dense_attn_mod, "_load_batched_rpa_op", lambda: fake_op)
    monkeypatch.setattr(dense_attn_mod, "_WARNED_QUANTIZE_P_UNSUPPORTED", False)

    inputs = _sample_inputs(torch.float8_e4m3fn)
    with caplog.at_level("WARNING"):
        dense_attn_mod.batched_rpa_attention(
            **inputs,
            q_scale=0.25,
            k_scale=1.0,
            v_scale=1.0,
            quantize_p=True,
        )
        dense_attn_mod.batched_rpa_attention(
            **inputs,
            q_scale=0.25,
            k_scale=1.0,
            v_scale=1.0,
            quantize_p=True,
        )

    assert len(calls) == 2
    for call in calls:
        assert call["kwargs"]["q_scale"] is None
        assert "quantize_p" not in call["kwargs"]
    w8a8_warnings = [r for r in caplog.records if "tpu_attn_w8a8" in r.message]
    assert len(w8a8_warnings) == 1


def test_adapter_guards_invalid_kv_shapes_and_missing_scales(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_op, _ = _make_fake_tokamax_op(bad_kv_shape=True)
    monkeypatch.setattr(dense_attn_mod, "_load_batched_rpa_op", lambda: fake_op)

    inputs = _sample_inputs(torch.bfloat16)
    with pytest.raises(RuntimeError, match="incompatible KV cache shape"):
        dense_attn_mod.batched_rpa_attention(**inputs)

    inputs_4d = _sample_inputs(torch.bfloat16)
    inputs_4d["kv_cache"] = torch.zeros((4, 16, 2, 128), dtype=torch.bfloat16)
    with pytest.raises(NotImplementedError, match="5D KV cache"):
        dense_attn_mod.batched_rpa_attention(**inputs_4d)

    inputs_fp8 = _sample_inputs(torch.float8_e4m3fn)
    with pytest.raises(ValueError, match="k_scale and v_scale"):
        dense_attn_mod.batched_rpa_attention(**inputs_fp8)


def _build_qwen4_attn(
    monkeypatch: pytest.MonkeyPatch,
    *,
    sparse: bool = False,
    cache_dtype: str = "fp8",
    attn_w8a8: bool = False,
    core_attn: CoreAttn | None = None,
) -> tuple[Qwen4ExpAttention, Qwen4ExpTextConfig]:
    for mod in (parallel_state, vllm_linear, vllm_parameter, attn_mod):
        if hasattr(mod, "get_tensor_model_parallel_rank"):
            monkeypatch.setattr(mod, "get_tensor_model_parallel_rank", lambda: 0)
        if hasattr(mod, "get_tensor_model_parallel_world_size"):
            monkeypatch.setattr(mod, "get_tensor_model_parallel_world_size", lambda: 1)

    cfg = Qwen4ExpTextConfig(
        vocab_size=512,
        hidden_size=256,
        num_hidden_layers=1,
        layer_types=["indexed_attention"],
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=128,
        indexer_n_heads=4,
        indexer_kv_heads=1,
        indexer_head_dim=128,
        indexer_budget=16,
        indexer_compress_ratio=4,
        rope_parameters={"rope_type": "default", "rope_theta": 1e7},
        max_position_embeddings=512,
    )
    cache_cfg = CacheConfig(cache_dtype=cache_dtype, block_size=16)
    monkeypatch.setattr(
        cache_cfg, "get_resolved_kv_cache_layout", lambda: KVCacheLayout.LBNHC
    )
    model_cfg = cast(
        "ModelConfig",
        SimpleNamespace(
            dtype=torch.bfloat16,
            max_model_len=64 if sparse else 16,
            hf_text_config=cfg,
            hf_config=cfg,
        ),
    )
    vllm_cfg = VllmConfig(device_config=DeviceConfig(device="cpu"))
    vllm_rope._ROPE_DICT.clear()
    with set_current_vllm_config(vllm_cfg):
        torch.set_default_dtype(torch.bfloat16)
        try:
            layer = Qwen4ExpAttention(
                cfg,
                model_config=model_cfg,
                cache_config=cache_cfg,
                quant_config=None,
                prefix="model.layers.0.self_attn",
                attn_w8a8=attn_w8a8,
                core_attn=core_attn,
            )
        finally:
            vllm_rope._ROPE_DICT.clear()
            torch.set_default_dtype(torch.float32)
    return layer, cfg


@pytest.mark.parametrize(
    ("sparse", "cache_dtype", "core_attn", "expect_w8a8"),
    [
        (False, "fp8", None, True),
        (False, "fp8_e4m3", None, True),
        (False, "fp8_e5m2", None, False),
        (False, "auto", None, False),
        (True, "fp8", None, False),
        (False, "fp8", CoreAttn.RPA_V3, False),
    ],
)
def test_qwen4_attention_w8a8_gating(
    monkeypatch: pytest.MonkeyPatch,
    sparse: bool,
    cache_dtype: str,
    core_attn: CoreAttn | None,
    expect_w8a8: bool,
) -> None:
    warnings: list[tuple[object, ...]] = []
    monkeypatch.setattr(
        attn_mod,
        "init_logger",
        lambda _name: SimpleNamespace(warning_once=lambda *args: warnings.append(args)),
    )
    layer, _ = _build_qwen4_attn(
        monkeypatch,
        sparse=sparse,
        cache_dtype=cache_dtype,
        attn_w8a8=True,
        core_attn=core_attn,
    )
    assert layer.w8a8 is expect_w8a8
    assert len(warnings) == (0 if expect_w8a8 else 1)


@pytest.mark.parametrize("raw_q_scale", [0.25, 0.0, None])
def test_qwen4_attention_batched_rpa_forward_plumbs_metadata_and_scales(
    monkeypatch: pytest.MonkeyPatch,
    raw_q_scale: float | None,
) -> None:
    layer, _ = _build_qwen4_attn(
        monkeypatch, sparse=False, cache_dtype="fp8", attn_w8a8=True
    )
    assert layer.plan.core_attn is CoreAttn.BATCHED_RPA
    assert layer.w8a8 is True

    captured: list[dict[str, object]] = []

    def fake_batched_rpa(**kwargs: object) -> torch.Tensor:
        captured.append(kwargs)
        q = kwargs["q"]
        assert isinstance(q, torch.Tensor)
        return torch.zeros_like(q)

    monkeypatch.setattr(attn_mod, "batched_rpa_attention", fake_batched_rpa)

    num_tokens = 4
    kv_cache = torch.zeros((4, 16, 1, 4, 128), dtype=torch.float8_e4m3fn)

    class _FakeAttn(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.kv_cache = kv_cache
            self.layer_name = "model.layers.0.self_attn.attn"
            self._q_scale_float = raw_q_scale
            self._k_scale_float = 0.5
            self._v_scale_float = 0.75

    fake_attn = _FakeAttn()
    monkeypatch.setattr(layer, "attn", fake_attn)

    md = SimpleNamespace(
        seq_lens=torch.tensor([num_tokens, 0], dtype=torch.int32),
        block_tables=torch.arange(8, dtype=torch.int32),
        query_start_loc=torch.tensor([0, num_tokens, num_tokens], dtype=torch.int32),
        request_distribution=torch.tensor([0, 0, 1], dtype=torch.int32),
    )
    monkeypatch.setattr(
        attn_mod,
        "get_forward_context",
        lambda: SimpleNamespace(attn_metadata={fake_attn.layer_name: md}),
    )

    out = layer(
        torch.arange(num_tokens, dtype=torch.int64),
        torch.zeros((num_tokens, 256), dtype=torch.bfloat16),
    )
    assert out.shape == (num_tokens, 256)
    assert len(captured) == 1
    assert captured[0]["kv_cache"] is kv_cache
    assert captured[0]["k_scale"] == 0.5
    assert captured[0]["v_scale"] == 0.75
    assert captured[0]["q_scale"] == (0.25 if raw_q_scale == 0.25 else 1.0)
    assert captured[0]["quantize_p"] is True


def test_config_rejects_non_bool_tpu_attn_w8a8(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        qwen4_config_mod.Qwen4ExpForCausalLMConfig,
        "verify_and_update_config",
        staticmethod(lambda _cfg: None),
    )
    monkeypatch.setattr(
        qwen4_config_mod,
        "unified_kv_layout_enabled_for_architecture",
        lambda _arch: True,
    )
    monkeypatch.setattr(
        qwen4_config_mod, "unified_block_major_enabled", lambda _cfg: False
    )

    text_cfg = SimpleNamespace(
        ple_layer_ids=[],
        indexer_budget=16,
        layer_types=["indexed_attention"],
    )
    vllm_cfg = cast(
        "VllmConfig",
        SimpleNamespace(
            model_config=SimpleNamespace(
                hf_text_config=text_cfg,
                max_model_len=16,
                architecture="Qwen4ExpForCausalLM",
            ),
            parallel_config=SimpleNamespace(
                pipeline_parallel_size=1,
                data_parallel_size=1,
                use_sequence_parallel_moe=False,
                prefill_context_parallel_size=1,
                decode_context_parallel_size=1,
            ),
            speculative_config=None,
            additional_config={"tpu_attn_w8a8": "yes"},
        ),
    )
    with pytest.raises(ValueError, match="tpu_attn_w8a8"):
        qwen4_config_mod.TPUQwen4ExpConfig.verify_and_update_config(vllm_cfg)
