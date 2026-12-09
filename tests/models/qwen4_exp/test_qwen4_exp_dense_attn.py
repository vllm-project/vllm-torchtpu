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
"""CPU unit tests for Qwen4Exp dense Batched RPA (tokamax) and fp8 attention gating."""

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

from vllm_torchtpu.dtype_utils import to_torch_dtype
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


def _dense_desc(
    *,
    head_dim: int = 128,
    kv_cache_dtype: torch.dtype = torch.float8_e4m3fn,
    kv_layout: KVCacheLayout = KVCacheLayout.LBNHC,
    sparse: bool = False,
    batched_rpa: bool = True,
) -> AttentionDesc:
    return AttentionDesc(
        num_heads=16,
        num_kv_heads=2,
        head_dim=head_dim,
        dtype=torch.bfloat16,
        kv_cache_dtype=kv_cache_dtype,
        kv_layout=kv_layout,
        sparse=sparse,
        batched_rpa=batched_rpa,
    )


def test_plan_batched_rpa_opt_in_and_admission() -> None:
    # Default (flag off) stays on RPA_V3.
    desc_default = _dense_desc(batched_rpa=False)
    assert AttentionPlan.resolve(desc_default).core_attn is CoreAttn.RPA_V3
    with pytest.raises(ValueError, match="No compatible"):
        AttentionPlan.resolve(desc_default, core_attn=CoreAttn.BATCHED_RPA)

    # Opt-in dense NHD -> BATCHED_RPA; explicit RPA_V3 override works.
    assert AttentionPlan.resolve(_dense_desc()).core_attn is CoreAttn.BATCHED_RPA
    assert (
        AttentionPlan.resolve(_dense_desc(), core_attn=CoreAttn.RPA_V3).core_attn
        is CoreAttn.RPA_V3
    )

    # Non-NHD layouts fall back to RPA_V3: HND, and BLNHC, which the TPU
    # attention backends resolve to under VLLM_TPU_BLOCK_MAJOR_KV=1.
    for layout in (KVCacheLayout.LBHNC, KVCacheLayout.BLNHC):
        for dtype in (torch.bfloat16, torch.float8_e4m3fn):
            desc_layout = _dense_desc(kv_layout=layout, kv_cache_dtype=dtype)
            assert AttentionPlan.resolve(desc_layout).core_attn is CoreAttn.RPA_V3

    # float8_e5m2 falls back to RPA_V3.
    assert (
        AttentionPlan.resolve(_dense_desc(kv_cache_dtype=torch.float8_e5m2)).core_attn
        is CoreAttn.RPA_V3
    )

    # head_dim not a multiple of 128 falls back to RPA_V3.
    for bad_head_dim in (64, 192):
        assert (
            AttentionPlan.resolve(_dense_desc(head_dim=bad_head_dim)).core_attn
            is CoreAttn.RPA_V3
        )

    # Folded FP8 KV (head_dim > 128) falls back; bf16 head_dim=256 uses BATCHED_RPA.
    desc_256_fp8 = _dense_desc(head_dim=256, kv_cache_dtype=torch.float8_e4m3fn)
    assert AttentionPlan.resolve(desc_256_fp8).core_attn is CoreAttn.RPA_V3
    with pytest.raises(ValueError, match="No compatible"):
        AttentionPlan.resolve(desc_256_fp8, core_attn=CoreAttn.BATCHED_RPA)

    desc_256_bf16 = _dense_desc(head_dim=256, kv_cache_dtype=torch.bfloat16)
    assert AttentionPlan.resolve(desc_256_bf16).core_attn is CoreAttn.BATCHED_RPA


def test_quantize_kv_tensor_guards_zero_scale_and_clamps_out_of_range() -> None:
    x = torch.tensor([-1e6, -1.0, 2.0, 1e6], dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="non-zero"):
        dense_attn_mod._quantize_kv_tensor(x, torch.float8_e4m3fn, 0.0)

    q = dense_attn_mod._quantize_kv_tensor(x, torch.float8_e4m3fn, 0.5)
    info = torch.finfo(torch.float8_e4m3fn)
    assert q.dtype == torch.float8_e4m3fn
    assert q[0].float().item() == info.min
    assert q[1].float().item() == -2.0
    assert q[2].float().item() == 4.0
    assert q[3].float().item() == info.max


def test_adapter_forwards_args_quantizes_fp8_kv_and_writes_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_op, calls = _make_fake_tokamax_op(with_quantize_p=True)
    monkeypatch.setattr(dense_attn_mod, "load_batched_rpa_op", lambda: fake_op)

    inputs = _sample_inputs(torch.float8_e4m3fn)
    out = dense_attn_mod.batched_rpa_attention(
        **inputs,
        q_scale=0.25,
        k_scale=0.5,
        v_scale=2.0,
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
    assert torch.equal(args[5], inputs["block_tables"].reshape(-1).to(torch.int32))
    assert args[6].dtype == torch.int32
    assert args[7].dtype == torch.int32
    assert kwargs["sm_scale"] == inputs["sm_scale"]
    assert kwargs["use_causal_mask"] is True
    assert kwargs["sliding_window"] is None
    assert kwargs["soft_cap"] is None
    assert kwargs["skip_kv_update"] is False
    assert kwargs["kv_layout"] == "head_along_sublane"
    assert kwargs["decode_query_size"] == 1
    assert kwargs["q_scale"] == 0.25
    assert kwargs["k_scale"] == 0.5
    assert kwargs["v_scale"] == 2.0
    assert kwargs["quantize_p"] is True
    assert torch.all(out == 3.0)
    assert torch.all(inputs["kv_cache"].float() == 1.0)


@pytest.mark.parametrize("with_quantize_p", [True, False])
def test_supports_quantize_p_probes_installed_op(
    monkeypatch: pytest.MonkeyPatch, with_quantize_p: bool
) -> None:
    fake_op, calls = _make_fake_tokamax_op(with_quantize_p=with_quantize_p)
    monkeypatch.setattr(dense_attn_mod, "load_batched_rpa_op", lambda: fake_op)
    assert dense_attn_mod.batched_rpa_supports_quantize_p() is with_quantize_p
    assert calls == []


def test_adapter_omits_quantize_p_kwarg_when_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A tokamax op without quantize_p would raise TypeError if it were passed.
    fake_op, calls = _make_fake_tokamax_op(with_quantize_p=False)
    monkeypatch.setattr(dense_attn_mod, "load_batched_rpa_op", lambda: fake_op)

    inputs = _sample_inputs(torch.float8_e4m3fn)
    dense_attn_mod.batched_rpa_attention(
        **inputs, q_scale=None, k_scale=1.0, v_scale=1.0, quantize_p=False
    )

    assert len(calls) == 1
    assert calls[0]["kwargs"]["q_scale"] is None


def test_adapter_guards_invalid_kv_shapes_and_missing_scales(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_op, _ = _make_fake_tokamax_op(bad_kv_shape=True)
    monkeypatch.setattr(dense_attn_mod, "load_batched_rpa_op", lambda: fake_op)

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
    block_size: int = 16,
    attn_batched_rpa: bool = True,
    attn_dtype: torch.dtype | None = None,
    core_attn: CoreAttn | None = None,
    quantize_p_supported: bool = True,
) -> tuple[Qwen4ExpAttention, Qwen4ExpTextConfig]:
    monkeypatch.setattr(
        attn_mod, "batched_rpa_supports_quantize_p", lambda: quantize_p_supported
    )
    preload_calls = 0

    def _stub_load_op() -> object:
        nonlocal preload_calls
        preload_calls += 1
        return lambda *_a, **_kw: None

    monkeypatch.setattr(attn_mod, "load_batched_rpa_op", _stub_load_op)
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
    cache_cfg = CacheConfig(cache_dtype=cache_dtype, block_size=block_size)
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
                attn_batched_rpa=attn_batched_rpa,
                attn_dtype=attn_dtype,
                core_attn=core_attn,
            )
        finally:
            vllm_rope._ROPE_DICT.clear()
            torch.set_default_dtype(torch.float32)
    assert preload_calls == (1 if layer.plan.core_attn is CoreAttn.BATCHED_RPA else 0)
    return layer, cfg


@pytest.mark.parametrize(
    (
        "sparse",
        "cache_dtype",
        "attn_batched_rpa",
        "core_attn",
        "expect_fp8_attn",
    ),
    [
        (False, "fp8", True, None, True),
        (False, "fp8_e4m3", True, None, True),
        (False, "fp8", False, None, False),
        (False, "fp8_e5m2", True, None, False),
        (False, "auto", True, None, False),
        (True, "fp8", True, None, False),
        (False, "fp8", True, CoreAttn.RPA_V3, False),
    ],
)
def test_qwen4_attention_fp8_attn_gating(
    monkeypatch: pytest.MonkeyPatch,
    sparse: bool,
    cache_dtype: str,
    attn_batched_rpa: bool,
    core_attn: CoreAttn | None,
    expect_fp8_attn: bool,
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
        attn_batched_rpa=attn_batched_rpa,
        attn_dtype=torch.float8_e4m3fn,
        core_attn=core_attn,
    )
    assert layer.fp8_attn is expect_fp8_attn
    dtype_warnings = [w for w in warnings if "tpu_attn_dtype" in str(w[0])]
    assert len(dtype_warnings) == (0 if expect_fp8_attn else 1)


@pytest.mark.parametrize(
    ("sparse", "cache_dtype", "core_attn", "expect_core", "expect_warn"),
    [
        (False, "fp8", None, CoreAttn.BATCHED_RPA, False),
        (False, "fp8_e5m2", None, CoreAttn.RPA_V3, True),
        (True, "fp8", None, CoreAttn.QSA, True),
        (False, "fp8", CoreAttn.RPA_V3, CoreAttn.RPA_V3, True),
    ],
)
def test_qwen4_attention_batched_rpa_fallback_warns(
    monkeypatch: pytest.MonkeyPatch,
    sparse: bool,
    cache_dtype: str,
    core_attn: CoreAttn | None,
    expect_core: CoreAttn,
    expect_warn: bool,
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
        attn_batched_rpa=True,
        attn_dtype=None,
        core_attn=core_attn,
    )
    assert layer.plan.core_attn is expect_core
    assert len(warnings) == (1 if expect_warn else 0)
    if expect_warn:
        fmt, *fmt_args = warnings[0]
        msg = str(fmt) % tuple(fmt_args)
        assert "tpu_attn_batched_rpa" in msg
        assert f"core_attn={expect_core}" in msg
        assert f"sparse={sparse}" in msg


def test_qwen4_attention_fp8_attn_off_when_tokamax_lacks_quantize_p(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    warnings: list[tuple[object, ...]] = []
    monkeypatch.setattr(
        attn_mod,
        "init_logger",
        lambda _name: SimpleNamespace(warning_once=lambda *args: warnings.append(args)),
    )
    layer, _ = _build_qwen4_attn(
        monkeypatch,
        sparse=False,
        cache_dtype="fp8",
        attn_batched_rpa=True,
        attn_dtype=torch.float8_e4m3fn,
        quantize_p_supported=False,
    )
    assert layer.plan.core_attn is CoreAttn.BATCHED_RPA
    assert layer.fp8_attn is False
    assert len(warnings) == 1
    assert "tpu_attn_dtype" in str(warnings[0][0])
    assert "quantize_p" in str(warnings[0][0])


def _attach_fake_attn_and_metadata(
    monkeypatch: pytest.MonkeyPatch,
    layer: Qwen4ExpAttention,
    *,
    kv_cache: torch.Tensor,
    num_tokens: int = 4,
    raw_q_scale: float | None = None,
    k_scale: float = 0.5,
    v_scale: float = 0.75,
) -> tuple[SimpleNamespace, list[tuple[tuple[int, ...], ...]]]:
    rpa_v3_calls: list[tuple[tuple[int, ...], ...]] = []

    class _FakeAttn(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.kv_cache = kv_cache
            self.layer_name = "model.layers.0.self_attn.attn"
            self._q_scale_float = raw_q_scale
            self._k_scale_float = k_scale
            self._v_scale_float = v_scale

        def forward(
            self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
        ) -> torch.Tensor:
            rpa_v3_calls.append((tuple(q.shape), tuple(k.shape), tuple(v.shape)))
            return torch.zeros_like(q)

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
    return md, rpa_v3_calls


@pytest.mark.parametrize(
    (
        "cache_dtype",
        "kv_dtype",
        "attn_dtype",
        "raw_q_scale",
        "expect_k_scale",
        "expect_v_scale",
        "expect_q_scale",
        "expect_quantize_p",
    ),
    [
        ("auto", torch.bfloat16, None, None, None, None, None, False),
        ("fp8", torch.float8_e4m3fn, None, None, 0.5, 0.75, None, False),
        ("fp8", torch.float8_e4m3fn, torch.float8_e4m3fn, 0.25, 0.5, 0.75, 0.25, True),
        ("fp8", torch.float8_e4m3fn, torch.float8_e4m3fn, None, 0.5, 0.75, 1.0, True),
    ],
)
def test_qwen4_attention_batched_rpa_forward_plumbs_metadata_and_scales(
    monkeypatch: pytest.MonkeyPatch,
    cache_dtype: str,
    kv_dtype: torch.dtype,
    attn_dtype: torch.dtype | None,
    raw_q_scale: float | None,
    expect_k_scale: float | None,
    expect_v_scale: float | None,
    expect_q_scale: float | None,
    expect_quantize_p: bool,
) -> None:
    layer, _ = _build_qwen4_attn(
        monkeypatch,
        sparse=False,
        cache_dtype=cache_dtype,
        attn_batched_rpa=True,
        attn_dtype=attn_dtype,
    )
    assert layer.plan.core_attn is CoreAttn.BATCHED_RPA
    assert layer.fp8_attn is expect_quantize_p

    captured: list[dict[str, object]] = []

    def fake_batched_rpa(**kwargs: object) -> torch.Tensor:
        captured.append(kwargs)
        q = kwargs["q"]
        assert isinstance(q, torch.Tensor)
        return torch.zeros_like(q)

    monkeypatch.setattr(attn_mod, "batched_rpa_attention", fake_batched_rpa)

    num_tokens = 4
    packing = 4 // kv_dtype.itemsize
    kv_cache = torch.zeros((4, 16, 4 // packing, packing, 128), dtype=kv_dtype)
    md, rpa_v3_calls = _attach_fake_attn_and_metadata(
        monkeypatch,
        layer,
        kv_cache=kv_cache,
        num_tokens=num_tokens,
        raw_q_scale=raw_q_scale,
    )

    out = layer(
        torch.arange(num_tokens, dtype=torch.int64),
        torch.zeros((num_tokens, 256), dtype=torch.bfloat16),
    )
    assert out.shape == (num_tokens, 256)
    assert rpa_v3_calls == []
    assert len(captured) == 1
    assert captured[0]["kv_cache"] is kv_cache
    assert captured[0]["seq_lens"] is md.seq_lens
    assert captured[0]["block_tables"] is md.block_tables
    assert captured[0]["query_start_loc"] is md.query_start_loc
    assert captured[0]["request_distribution"] is md.request_distribution
    assert captured[0]["sm_scale"] == layer.scaling
    assert captured[0]["k_scale"] == expect_k_scale
    assert captured[0]["v_scale"] == expect_v_scale
    assert captured[0]["q_scale"] == expect_q_scale
    assert captured[0]["quantize_p"] is expect_quantize_p


@pytest.mark.parametrize(
    ("kv_shape", "expect_batched_rpa"),
    [
        ((2, 16, 1, 4, 128), True),
        ((2, 128, 1, 4, 128), True),
        ((2, 4096, 1, 4, 128), True),
        ((2, 400, 1, 4, 128), False),
        ((2, 1600, 1, 4, 128), False),
        ((2, 8192, 1, 4, 128), False),
        # Block-major pool: (num_blocks, num_pools * split, page_size, ...).
        ((2, 4, 16, 1, 4, 128), False),
    ],
)
def test_qwen4_attention_batched_rpa_runtime_kv_geometry(
    monkeypatch: pytest.MonkeyPatch,
    kv_shape: tuple[int, ...],
    expect_batched_rpa: bool,
) -> None:
    # Layer is built with block_size=16 (pre-adjustment), so init admits BATCHED_RPA.
    layer, _ = _build_qwen4_attn(
        monkeypatch,
        sparse=False,
        cache_dtype="fp8",
        block_size=16,
        attn_batched_rpa=True,
        attn_dtype=None,
    )
    assert layer.plan.core_attn is CoreAttn.BATCHED_RPA

    fake_op, batched_calls = _make_fake_tokamax_op(with_quantize_p=False)
    monkeypatch.setattr(dense_attn_mod, "load_batched_rpa_op", lambda: fake_op)

    num_tokens = 4
    kv_cache = torch.zeros(kv_shape, dtype=torch.float8_e4m3fn)
    _, rpa_v3_calls = _attach_fake_attn_and_metadata(
        monkeypatch, layer, kv_cache=kv_cache, num_tokens=num_tokens
    )

    def run() -> torch.Tensor:
        return layer(
            torch.arange(num_tokens, dtype=torch.int64),
            torch.zeros((num_tokens, 256), dtype=torch.bfloat16),
        )

    if expect_batched_rpa:
        assert run().shape == (num_tokens, 256)
        assert len(batched_calls) == 1
    else:
        with pytest.raises(NotImplementedError, match="tpu_attn_batched_rpa"):
            run()
        assert batched_calls == []
    assert rpa_v3_calls == []


def test_qwen4_attention_batched_rpa_rejects_strided_block_major_view(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    layer, _ = _build_qwen4_attn(
        monkeypatch,
        sparse=False,
        cache_dtype="fp8",
        block_size=16,
        attn_batched_rpa=True,
        attn_dtype=None,
    )
    fake_op, batched_calls = _make_fake_tokamax_op(with_quantize_p=False)
    monkeypatch.setattr(dense_attn_mod, "load_batched_rpa_op", lambda: fake_op)

    # 6D dense block-major bundle sliced per layer -> non-contiguous 5D view.
    bundle = torch.zeros((2, 2, 16, 1, 4, 128), dtype=torch.float8_e4m3fn)
    kv_view = bundle[:, 0]
    assert kv_view.ndim == 5
    assert not kv_view.is_contiguous()
    num_tokens = 4
    _attach_fake_attn_and_metadata(
        monkeypatch, layer, kv_cache=kv_view, num_tokens=num_tokens
    )
    with pytest.raises(NotImplementedError, match="contiguous 5D"):
        layer(
            torch.arange(num_tokens, dtype=torch.int64),
            torch.zeros((num_tokens, 256), dtype=torch.bfloat16),
        )
    assert batched_calls == []


def test_qwen4_attention_batched_rpa_rejects_zero_q_scale(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    layer, _ = _build_qwen4_attn(
        monkeypatch,
        sparse=False,
        cache_dtype="fp8",
        attn_batched_rpa=True,
        attn_dtype=torch.float8_e4m3fn,
    )
    num_tokens = 4
    kv_cache = torch.zeros((4, 16, 1, 4, 128), dtype=torch.float8_e4m3fn)
    _attach_fake_attn_and_metadata(
        monkeypatch, layer, kv_cache=kv_cache, num_tokens=num_tokens, raw_q_scale=0.0
    )

    with pytest.raises(ValueError, match="q_scale must be non-zero"):
        layer(
            torch.arange(num_tokens, dtype=torch.int64),
            torch.zeros((num_tokens, 256), dtype=torch.bfloat16),
        )


def _mock_config_verify_vllm_cfg(
    monkeypatch: pytest.MonkeyPatch,
    additional_config: dict[str, object] | None,
) -> VllmConfig:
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
    return cast(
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
            additional_config=additional_config,
        ),
    )


def test_config_rejects_non_bool_tpu_attn_batched_rpa(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    vllm_cfg = _mock_config_verify_vllm_cfg(
        monkeypatch, {"tpu_attn_batched_rpa": "yes"}
    )
    with pytest.raises(ValueError, match="tpu_attn_batched_rpa"):
        qwen4_config_mod.TPUQwen4ExpConfig.verify_and_update_config(vllm_cfg)


@pytest.mark.parametrize(
    ("additional", "expected_name"),
    [
        (None, "auto"),
        ({}, "auto"),
        ({"tpu_attn_dtype": "auto"}, "auto"),
        ({"tpu_attn_dtype": "AUTO"}, "auto"),
        ({"tpu_attn_dtype": "fp8"}, "fp8"),
        ({"tpu_attn_dtype": "fp8_e4m3"}, "fp8_e4m3"),
        ({"tpu_attn_dtype": " FP8 "}, "fp8"),
    ],
)
def test_config_accepts_valid_tpu_attn_dtype(
    monkeypatch: pytest.MonkeyPatch,
    additional: dict[str, object] | None,
    expected_name: str,
) -> None:
    vllm_cfg = _mock_config_verify_vllm_cfg(monkeypatch, additional)
    qwen4_config_mod.TPUQwen4ExpConfig.verify_and_update_config(vllm_cfg)
    assert (
        qwen4_config_mod.additional_config_choice(
            vllm_cfg,
            qwen4_config_mod.ATTN_DTYPE_KEY,
            qwen4_config_mod.SUPPORTED_ATTN_DTYPE_NAMES,
            default="auto",
        )
        == expected_name
    )
    if expected_name != "auto":
        assert to_torch_dtype(expected_name) == torch.float8_e4m3fn


@pytest.mark.parametrize(
    "bad_value",
    [True, 123, None, "yes", "bfloat16", "fp8_e5m2"],
)
def test_config_rejects_invalid_tpu_attn_dtype(
    monkeypatch: pytest.MonkeyPatch,
    bad_value: object,
) -> None:
    vllm_cfg = _mock_config_verify_vllm_cfg(monkeypatch, {"tpu_attn_dtype": bad_value})
    with pytest.raises(ValueError, match="tpu_attn_dtype"):
        qwen4_config_mod.TPUQwen4ExpConfig.verify_and_update_config(vllm_cfg)
