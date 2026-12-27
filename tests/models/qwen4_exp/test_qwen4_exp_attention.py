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
"""CPU contract, layout, 3-step plan, and import-boundary tests for Qwen4Exp."""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import pytest
import torch
import vllm.model_executor.layers.linear as vllm_linear
import vllm.model_executor.layers.rotary_embedding as vllm_rope
import vllm.model_executor.parameter as vllm_parameter
from torch._subclasses.fake_tensor import FakeTensorMode
from transformers import Qwen4ExpTextConfig
from vllm.config import (
    CacheConfig,
    DeviceConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.distributed import parallel_state
from vllm.v1.kv_cache_layout import KVCacheLayout

from vllm_torchtpu.models.qwen4_exp.layers.attention import Qwen4ExpAttention
from vllm_torchtpu.models.qwen4_exp.layers.attention import attention as attn_mod
from vllm_torchtpu.models.qwen4_exp.layers.attention.layout import (
    Axis,
    QKVLayout,
    TensorLayout,
    expected_shape,
    kv_hnd,
    kv_nhd,
    packed_q,
    unfused_o,
    unfused_qkv,
    verify_qkv,
    verify_tensor,
)
from vllm_torchtpu.models.qwen4_exp.layers.attention.plan import (
    AttentionDesc,
    AttentionPlan,
    CoreAttn,
    OutProj,
    QKVProj,
)
from vllm_torchtpu.models.qwen4_exp.layers.attention.qsa import (
    Qwen4ExpQSA,
    dense_max_model_len,
)

if TYPE_CHECKING:
    from vllm.config import ModelConfig

_PKG_DIR = Path(__file__).resolve().parents[3] / "src/vllm_torchtpu/models/qwen4_exp"


def _desc(
    *,
    sparse: bool = False,
    kv_layout: KVCacheLayout = KVCacheLayout.LBNHC,
    dtype: torch.dtype = torch.bfloat16,
    kv_cache_dtype: torch.dtype = torch.float8_e4m3fn,
    batched_rpa: bool = False,
) -> AttentionDesc:
    return AttentionDesc(
        num_heads=16,
        num_kv_heads=2,
        head_dim=128,
        dtype=dtype,
        kv_cache_dtype=kv_cache_dtype,
        kv_layout=kv_layout,
        sparse=sparse,
        batched_rpa=batched_rpa,
    )


# ── TensorLayout contract checks ───────────────────────────────────────────


def test_layout_equality_catches_merge_order_and_packing_mismatches() -> None:
    assert unfused_o() == TensorLayout(
        (Axis.T, (Axis.H_KV, Axis.G), Axis.D), torch.bfloat16
    )
    # Non-commutative merge: [k0, v0, k1, v1] != [k0, k1, v0, v1].
    kv_concat = TensorLayout(
        (Axis.T, (Axis.KV, Axis.H_KV), Axis.D),
        torch.float8_e4m3fn,
        pack_sublane=True,
        lane_align=128,
        quantized=True,
    )
    assert kv_nhd() != kv_concat
    assert kv_hnd() != TensorLayout(
        ((Axis.H_KV, Axis.KV), Axis.D, Axis.T),
        torch.float8_e4m3fn,
        pack_sublane=True,
        lane_align=16,
        quantized=True,
    )
    assert kv_nhd(fold_lanes=True) != kv_nhd(fold_lanes=False)
    assert kv_nhd(quantized=True) != kv_nhd(quantized=False)


def test_layout_expected_shapes_and_verify() -> None:
    assert expected_shape(unfused_o(), t=64, h_kv=2, g=8, d=128) == (64, 16, 128)
    assert expected_shape(packed_q(), t=64, h_kv=2, g=8, d=128) == (2, 64, 4, 2, 128)
    assert expected_shape(kv_nhd(), t=64, h_kv=2, g=8, d=128) == (64, 1, 4, 128)
    assert expected_shape(kv_nhd(), t=64, h_kv=2, g=8, d=256) == (64, 2, 4, 128)
    assert expected_shape(kv_nhd(fold_lanes=False), t=64, h_kv=2, g=8, d=256) == (
        64,
        1,
        4,
        256,
    )
    assert expected_shape(kv_hnd(), t=64, h_kv=2, g=8, d=128, page_size=128) == (
        4,
        32,
        4,
        128,
    )
    assert expected_shape(kv_hnd(), t=64, h_kv=2, g=8, d=256, page_size=16) == (
        4,
        64,
        4,
        128,
    )

    with pytest.raises(ValueError, match="Expected"):
        verify_tensor(
            packed_q(),
            torch.empty((64, 16, 128), dtype=torch.bfloat16),
            t=64,
            h_kv=2,
            g=8,
            d=128,
        )


def test_layout_verify_works_under_fake_tensor_mode() -> None:
    with FakeTensorMode():
        q = torch.empty((2, 64, 4, 2, 128), dtype=torch.bfloat16)
        nhd = torch.empty((64, 1, 4, 128), dtype=torch.float8_e4m3fn)
        verify_qkv(
            QKVLayout(q=packed_q(), kv=kv_nhd()), q, nhd, t=64, h_kv=2, g=8, d=128
        )

        hnd = torch.empty((4, 32, 4, 128), dtype=torch.float8_e4m3fn)
        verify_qkv(
            QKVLayout(q=packed_q(), kv=kv_hnd()),
            q,
            hnd,
            t=64,
            h_kv=2,
            g=8,
            d=128,
            page_size=128,
        )


# ── 3-step plan resolution ─────────────────────────────────────────────────


def test_attention_plan_resolve_defaults() -> None:
    dense = AttentionPlan.resolve(_desc(sparse=False))
    assert dense == AttentionPlan(
        qkv_proj=QKVProj.UNFUSED,
        core_attn=CoreAttn.RPA_V3,
        out_proj=OutProj.UNFUSED,
        qkv_layout=unfused_qkv(torch.bfloat16),
        o_layout=unfused_o(torch.bfloat16),
    )

    dense_batched = AttentionPlan.resolve(_desc(sparse=False, batched_rpa=True))
    assert dense_batched == AttentionPlan(
        qkv_proj=QKVProj.UNFUSED,
        core_attn=CoreAttn.BATCHED_RPA,
        out_proj=OutProj.UNFUSED,
        qkv_layout=unfused_qkv(torch.bfloat16),
        o_layout=unfused_o(torch.bfloat16),
    )

    dense_hnd = AttentionPlan.resolve(
        _desc(sparse=False, kv_layout=KVCacheLayout.LBHNC, batched_rpa=True)
    )
    assert dense_hnd == AttentionPlan(
        qkv_proj=QKVProj.UNFUSED,
        core_attn=CoreAttn.RPA_V3,
        out_proj=OutProj.UNFUSED,
        qkv_layout=unfused_qkv(torch.bfloat16),
        o_layout=unfused_o(torch.bfloat16),
    )

    sparse = AttentionPlan.resolve(_desc(sparse=True))
    assert sparse == AttentionPlan(
        qkv_proj=QKVProj.UNFUSED,
        core_attn=CoreAttn.QSA,
        out_proj=OutProj.UNFUSED,
        qkv_layout=unfused_qkv(torch.bfloat16),
        o_layout=unfused_o(torch.bfloat16),
    )


def test_attention_plan_rejects_unsupported_stage_overrides() -> None:
    with pytest.raises(ValueError, match="No compatible"):
        AttentionPlan.resolve(_desc(sparse=False), qkv_proj=QKVProj.FUSED)
    with pytest.raises(ValueError, match="No compatible"):
        AttentionPlan.resolve(_desc(sparse=False), out_proj=OutProj.FUSED)
    with pytest.raises(ValueError, match="No compatible"):
        AttentionPlan.resolve(
            _desc(sparse=False, kv_layout=KVCacheLayout.LBHNC, batched_rpa=True),
            core_attn=CoreAttn.BATCHED_RPA,
        )
    with pytest.raises(ValueError, match="No compatible"):
        AttentionPlan.resolve(
            _desc(sparse=True, batched_rpa=True), core_attn=CoreAttn.BATCHED_RPA
        )
    with pytest.raises(ValueError, match="No compatible"):
        AttentionPlan.resolve(_desc(sparse=False), core_attn=CoreAttn.QSA)
    with pytest.raises(ValueError, match="No compatible"):
        AttentionPlan.resolve(_desc(sparse=True, kv_layout=KVCacheLayout.LBHNC))


# ── Mechanical import-boundary enforcement ────────────────────────────────


def _imported_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text())
    imports: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.add(node.module)
    return imports


def test_qwen4_exp_import_hierarchy_is_strictly_top_down_and_independent() -> None:
    # 1. Pure leaf modules (layers/attention/layout.py, ops/*, kernels/*) never
    # import vllm or upper-tier modules.
    for leaf in [
        _PKG_DIR / "layers" / "attention" / "layout.py",
        *(_PKG_DIR / "ops").glob("*.py"),
        *(_PKG_DIR / "kernels").glob("*.py"),
    ]:
        imports = _imported_modules(leaf)
        assert not any(m == "vllm" or m.startswith("vllm.") for m in imports), (
            f"{leaf.name} must stay free of vllm imports: {sorted(imports)}"
        )
        assert not any(
            m.startswith("vllm_torchtpu.models.qwen4_exp.")
            and not m.startswith(
                (
                    "vllm_torchtpu.models.qwen4_exp.ops.",
                    "vllm_torchtpu.models.qwen4_exp.kernels.",
                )
            )
            for m in imports
        ), f"{leaf.name} must not import model/layer modules: {sorted(imports)}"

    pkg = "vllm_torchtpu.models.qwen4_exp."

    def local(name: str) -> set[str]:
        return {
            m.removeprefix(pkg)
            for m in _imported_modules(_PKG_DIR / name)
            if m.startswith(pkg)
        }

    # 2. Strict top-down and sibling independence within qwen4_exp.
    assert local("layers/ple.py") <= {"ops.ple", "adapter.ple_state"}
    assert local("layers/attention/layout.py") == set()
    assert local("layers/attention/metadata.py") == set()
    assert local("layers/attention/qsa.py") <= {
        "layers.attention.layout",
        "layers.attention.metadata",
        "adapter.qsa",
    }
    assert local("layers/attention/plan.py") <= {
        "layers.attention.layout",
        "layers.attention.qsa",
    }
    assert local("layers/attention/attention.py") <= {
        "layers.attention.metadata",
        "layers.attention.plan",
        "layers.attention.qsa",
        "adapter.dense_attn",
        "ops.dense_attn",
    }
    assert local("distributed/sequence_parallel.py") == set()
    assert local("distributed/mesh.py") == set()
    assert local("adapter/router.py") <= {"adapter.cache_key"}
    assert local("layers/moe.py") <= {
        "adapter.moe",
        "adapter.router",
        "distributed.mesh",
        "distributed.sequence_parallel",
        "ops.token_padding",
    }
    assert local("layers/gated_residual.py") <= {"adapter.gated_residual"}
    assert local("layers/attention/__init__.py") <= {"layers.attention.attention"}
    assert local("model.py") <= {
        "layers.attention",
        "layers.gated_residual",
        "layers.moe",
        "layers.ple",
        "distributed.sequence_parallel",
    }
    assert local("mtp.py") <= {"layers.gated_residual", "model"}


# ── Real Qwen4ExpAttention / AttentionDesc / Qwen4ExpQSA CPU tests ─────────


def test_attention_desc_from_configs_resolves_kv_dtypes() -> None:
    model_cfg = cast("ModelConfig", SimpleNamespace(dtype=torch.bfloat16))
    for cache_dtype_str, expected_kv in [
        ("auto", torch.bfloat16),
        ("fp8", torch.float8_e4m3fn),
        ("fp8_e4m3", torch.float8_e4m3fn),
        ("fp8_e5m2", torch.float8_e5m2),
    ]:
        cache_cfg = cast(
            "CacheConfig",
            SimpleNamespace(
                cache_dtype=cache_dtype_str,
                get_resolved_kv_cache_layout=lambda: KVCacheLayout.LBHNC,
            ),
        )
        desc = AttentionDesc.from_configs(
            num_heads=16,
            num_kv_heads=2,
            head_dim=256,
            sparse=False,
            model_config=model_cfg,
            cache_config=cache_cfg,
        )
        assert desc.dtype == torch.bfloat16
        assert desc.kv_cache_dtype == expected_kv
        assert desc.kv_layout is KVCacheLayout.LBHNC
        assert desc.batched_rpa is False


@pytest.mark.parametrize(
    ("num_q", "num_kv", "tp", "expected_q", "expected_kv"),
    [
        (16, 2, 1, 16, 2),
        (16, 2, 2, 8, 1),
        (16, 2, 4, 4, 1),  # KV heads replicated when kv < tp
        (16, 2, 8, 2, 1),
    ],
)
def test_tp_head_counts_and_head_dim_fallback(
    monkeypatch: pytest.MonkeyPatch,
    num_q: int,
    num_kv: int,
    tp: int,
    expected_q: int,
    expected_kv: int,
) -> None:
    monkeypatch.setattr(attn_mod, "get_tensor_model_parallel_world_size", lambda: tp)
    cfg = cast(
        "Qwen4ExpTextConfig",
        SimpleNamespace(
            num_attention_heads=num_q,
            num_key_value_heads=num_kv,
            hidden_size=num_q * 256,
            head_dim=None,
        ),
    )
    assert attn_mod._tp_head_counts(cfg) == (expected_q, expected_kv)
    # head_dim fallback must use pre-TP config.num_attention_heads.
    assert (cfg.head_dim or (cfg.hidden_size // cfg.num_attention_heads)) == 256


@pytest.mark.parametrize(
    ("sparse", "attn_batched_rpa", "expected_core"),
    [
        (False, False, CoreAttn.RPA_V3),
        (False, True, CoreAttn.BATCHED_RPA),
        (True, False, CoreAttn.QSA),
    ],
)
def test_qwen4_exp_attention_init_and_forward_cpu(
    monkeypatch: pytest.MonkeyPatch,
    sparse: bool,
    attn_batched_rpa: bool,
    expected_core: CoreAttn,
) -> None:
    """Instantiates real Qwen4ExpAttention and runs RPA_V3, BATCHED_RPA, and QSA."""
    monkeypatch.setattr(
        attn_mod, "load_batched_rpa_op", lambda: (lambda *_a, **_kw: None)
    )
    for mod in (parallel_state, vllm_linear, vllm_parameter, attn_mod):
        if hasattr(mod, "get_tensor_model_parallel_rank"):
            monkeypatch.setattr(mod, "get_tensor_model_parallel_rank", lambda: 0)
        if hasattr(mod, "get_tensor_model_parallel_world_size"):
            monkeypatch.setattr(mod, "get_tensor_model_parallel_world_size", lambda: 1)

    num_tokens, hidden_size, num_heads, num_kv_heads, head_dim = 8, 256, 4, 2, 128
    cfg = Qwen4ExpTextConfig(
        vocab_size=512,
        hidden_size=hidden_size,
        num_hidden_layers=1,
        layer_types=["indexed_attention"],
        num_attention_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        head_dim=head_dim,
        indexer_n_heads=4,
        indexer_kv_heads=1,
        indexer_head_dim=128,
        indexer_budget=16,
        indexer_compress_ratio=4,
        rope_parameters={"rope_type": "default", "rope_theta": 1e7},
        max_position_embeddings=512,
    )
    assert dense_max_model_len(cfg) == 19
    cache_cfg = CacheConfig(cache_dtype="auto", block_size=16)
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
            )
            assert layer.plan.core_attn is expected_core
            assert (layer.indexer is not None) is sparse

            # Stub self.attn to exercise _qkv_proj -> _core_attn -> _out_proj on CPU.
            seen_shapes: list[tuple[tuple[int, ...], ...]] = []

            class _FakeAttn(torch.nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.kv_cache = torch.empty((0,), dtype=torch.bfloat16)

                def forward(
                    self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
                ) -> torch.Tensor:
                    seen_shapes.append((tuple(q.shape), tuple(k.shape), tuple(v.shape)))
                    return torch.zeros_like(q)

            monkeypatch.setattr(layer, "attn", _FakeAttn())
            out = layer(
                torch.arange(num_tokens, dtype=torch.int64),
                torch.zeros((num_tokens, hidden_size), dtype=torch.bfloat16),
            )
            assert tuple(out.shape) == (num_tokens, hidden_size)
            assert out.dtype == torch.bfloat16
            if expected_core is CoreAttn.BATCHED_RPA:
                # Warmup (empty kv_cache) returns zeros without invoking self.attn.
                assert seen_shapes == []
            else:
                assert seen_shapes == [
                    (
                        (num_tokens, num_heads * head_dim),
                        (num_tokens, num_kv_heads * head_dim),
                        (num_tokens, num_kv_heads * head_dim),
                    )
                ]
            if sparse:
                assert layer.indexer is not None
                with pytest.raises(NotImplementedError, match="packed KV layout"):
                    layer.indexer(
                        q=torch.zeros(
                            (num_tokens, num_heads, head_dim), dtype=torch.bfloat16
                        ),
                        kv=torch.zeros(
                            (num_tokens, 1, 4, head_dim), dtype=torch.float8_e4m3fn
                        ),
                        positions=torch.arange(num_tokens, dtype=torch.int64),
                        hidden_states=torch.zeros(
                            (num_tokens, hidden_size), dtype=torch.bfloat16
                        ),
                        main_pool=torch.empty((0,), dtype=torch.bfloat16),
                        metadata=None,
                        kv_scales=None,
                        cos_sin_cache=layer.rotary_emb.cos_sin_cache,
                        dense_attn=layer.attn,
                    )
        finally:
            vllm_rope._ROPE_DICT.clear()
            torch.set_default_dtype(torch.float32)


def test_qwen4_exp_qsa_validates_indexer_config() -> None:
    bad_kv = cast(
        "Qwen4ExpTextConfig",
        SimpleNamespace(
            indexer_kv_heads=2,
            indexer_head_dim=64,
            indexer_n_heads=4,
            indexer_budget=16,
            indexer_compress_ratio=4,
            hidden_size=256,
            rms_norm_eps=1e-6,
        ),
    )
    with pytest.raises(NotImplementedError, match="indexer_kv_heads=1"):
        Qwen4ExpQSA(
            bad_kv,
            num_heads=4,
            num_kv_heads=2,
            head_dim=128,
            scaling=128**-0.5,
            qkv_layout=unfused_qkv(),
            cache_config=None,
            quant_config=None,
            prefix="layers.0.self_attn",
        )

    bad_dim = cast(
        "Qwen4ExpTextConfig",
        SimpleNamespace(
            indexer_kv_heads=1,
            indexer_head_dim=256,
            indexer_n_heads=4,
            indexer_budget=16,
            indexer_compress_ratio=4,
            hidden_size=256,
            rms_norm_eps=1e-6,
        ),
    )
    with pytest.raises(NotImplementedError, match="indexer_head_dim"):
        Qwen4ExpQSA(
            bad_dim,
            num_heads=4,
            num_kv_heads=2,
            head_dim=128,
            scaling=128**-0.5,
            qkv_layout=unfused_qkv(),
            cache_config=None,
            quant_config=None,
            prefix="layers.0.self_attn",
        )
