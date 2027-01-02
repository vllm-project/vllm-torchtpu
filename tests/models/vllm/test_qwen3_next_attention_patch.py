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
"""Unit tests for Qwen3-Next / Qwen3.5 fused q/k norm + RoPE attention patch."""

from __future__ import annotations

from types import SimpleNamespace
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
from jax.experimental.pallas import tpu as pltpu
from transformers import Qwen3NextConfig
from vllm import ir
from vllm.config import (
    CacheConfig,
    DeviceConfig,
    ModelConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.distributed import (
    destroy_distributed_environment,
    destroy_model_parallel,
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm.distributed.parallel_state import model_parallel_is_initialized
from vllm.model_executor.layers import rotary_embedding as upstream_rope_mod
from vllm.model_executor.layers.layernorm import GemmaRMSNorm
from vllm.model_executor.models import qwen3_next

from vllm_torchtpu import envs, rope_in_graph
from vllm_torchtpu.kernels.fused_attn_proj.gqa import qk_norm_rope as kernel
from vllm_torchtpu.layers.adapter import attention, ir_ops, rotary_embedding
from vllm_torchtpu.models.vllm import qwen3_next_attention_patch as patch_mod


def _make_stub_attn(
    *,
    num_heads: int = 2,
    num_kv_heads: int = 1,
    head_dim: int = 256,
    rotary_dim: int = 64,
    attn_output_gate: bool = True,
    use_fused_qk_norm_rope_gate: bool = False,
    dual_chunk_attention_config: object | None = None,
    q_eps: float = 1e-6,
    k_eps: float = 1e-6,
    in_graph_spec: rope_in_graph.RopeInGraphSpec | None = None,
    table_rope: bool = False,
    mrope_table: bool = False,
) -> qwen3_next.Qwen3NextAttention:
    attn = qwen3_next.Qwen3NextAttention.__new__(qwen3_next.Qwen3NextAttention)
    torch.nn.Module.__init__(attn)
    attn.num_heads = num_heads
    attn.num_kv_heads = num_kv_heads
    attn.head_dim = head_dim
    attn.q_size = num_heads * head_dim
    attn.kv_size = num_kv_heads * head_dim
    attn.attn_output_gate = attn_output_gate
    attn.use_fused_qk_norm_rope_gate = use_fused_qk_norm_rope_gate
    attn.dual_chunk_attention_config = dual_chunk_attention_config
    with set_current_vllm_config(VllmConfig(device_config=DeviceConfig(device="cpu"))):
        attn.q_norm = GemmaRMSNorm(head_dim, eps=q_eps)
        attn.k_norm = GemmaRMSNorm(head_dim, eps=k_eps)
    if in_graph_spec is not None:
        attn.rotary_emb = SimpleNamespace(
            _in_graph_spec=in_graph_spec,
            rotary_dim=in_graph_spec.rotary_dim,
            is_neox_style=in_graph_spec.is_neox_style,
        )
    elif mrope_table:
        mrope_cls = rotary_embedding.TPU_MROPE_CLASSES["MRotaryEmbedding"]
        rope = mrope_cls.__new__(mrope_cls)
        torch.nn.Module.__init__(rope)
        rope._in_graph_spec = None
        rope.rotary_dim = rotary_dim
        rope.is_neox_style = True
        rope.register_buffer(
            "cos_sin_cache",
            torch.zeros(16, rotary_dim, dtype=torch.bfloat16),
            persistent=False,
        )
        attn.rotary_emb = rope
    elif table_rope:
        rope_cls = rotary_embedding.TpuRotaryEmbedding
        rope = rope_cls.__new__(rope_cls)
        torch.nn.Module.__init__(rope)
        rope._in_graph_spec = None
        rope.head_size = head_dim
        rope.rotary_dim = rotary_dim
        rope.is_neox_style = True
        rope.dtype = torch.bfloat16
        rope.register_buffer(
            "cos_sin_cache",
            torch.zeros(16, rotary_dim, dtype=torch.bfloat16),
            persistent=False,
        )
        attn.rotary_emb = rope
    else:
        attn.rotary_emb = SimpleNamespace(
            _in_graph_spec=None, rotary_dim=rotary_dim, is_neox_style=True
        )
    return attn


def _in_graph_spec(*, is_neox_style: bool = True, is_mrope: bool = False):
    inv = tuple(1.0 / (1e7 ** (i / 64.0)) for i in range(0, 64, 2))
    dim_modalities = tuple(i % 3 for i in range(32)) if is_mrope else None
    return rope_in_graph.RopeInGraphSpec(
        segments=(rope_in_graph.CosSinSegment(0, 1024, inv),),
        num_rows=1024,
        rotary_dim=64,
        cache_dtype=torch.bfloat16,
        match_query_dtype=True,
        is_neox_style=is_neox_style,
        is_mrope=is_mrope,
        dim_modalities=dim_modalities,
    )


def test_maybe_patch_qwen3_next_qk_norm_rope_gates_on_flag_and_model_type(monkeypatch):
    orig_init = qwen3_next.Qwen3NextAttention.__init__
    orig_proj = qwen3_next.Qwen3NextAttention._project_qkv_gate
    monkeypatch.setattr(qwen3_next.Qwen3NextAttention, "__init__", orig_init)
    monkeypatch.setattr(qwen3_next.Qwen3NextAttention, "_project_qkv_gate", orig_proj)

    # Flag off: returns None and leaves class methods untouched.
    monkeypatch.setattr(envs, "TPU_FUSED_QK_NORM_ROPE", False)
    qwen3_cfg = SimpleNamespace(hf_text_config=SimpleNamespace(model_type="qwen3_next"))
    assert patch_mod.maybe_patch_qwen3_next_qk_norm_rope(qwen3_cfg) is None
    assert qwen3_next.Qwen3NextAttention.__init__ is orig_init
    assert qwen3_next.Qwen3NextAttention._project_qkv_gate is orig_proj

    # Flag on with None or non-Qwen3-Next/3.5 model_type: returns False, no patch.
    monkeypatch.setattr(envs, "TPU_FUSED_QK_NORM_ROPE", True)
    assert patch_mod.maybe_patch_qwen3_next_qk_norm_rope(None) is False
    llama_cfg = SimpleNamespace(hf_text_config=SimpleNamespace(model_type="llama"))
    assert patch_mod.maybe_patch_qwen3_next_qk_norm_rope(llama_cfg) is False
    assert qwen3_next.Qwen3NextAttention.__init__ is orig_init
    assert qwen3_next.Qwen3NextAttention._project_qkv_gate is orig_proj

    # Flag on with Qwen3-Next / Qwen3.5 model_type: installs patch and returns None.
    for model_type in ("qwen3_next", "qwen3_5_text", "qwen3_5_moe_text"):
        monkeypatch.setattr(qwen3_next.Qwen3NextAttention, "__init__", orig_init)
        monkeypatch.setattr(
            qwen3_next.Qwen3NextAttention, "_project_qkv_gate", orig_proj
        )
        cfg = SimpleNamespace(hf_text_config=SimpleNamespace(model_type=model_type))
        assert patch_mod.maybe_patch_qwen3_next_qk_norm_rope(cfg) is None
        assert qwen3_next.Qwen3NextAttention.__init__ is patch_mod._init
        assert (
            qwen3_next.Qwen3NextAttention._project_qkv_gate
            is patch_mod._project_qkv_gate
        )


def test_fused_qk_norm_rope_blocker_reasons():
    info = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)
    with (
        mock.patch.object(pltpu, "get_tpu_info_for_chip", return_value=info),
        ir.ops.rms_norm.set_priority([ir_ops.TPU_IR_PROVIDER, "native"]),
    ):
        # Admissible: full table, in-graph 1-D, and in-graph mRoPE.
        assert (
            patch_mod.fused_qk_norm_rope_blocker(_make_stub_attn(table_rope=True))
            is None
        )
        assert (
            patch_mod.fused_qk_norm_rope_blocker(
                _make_stub_attn(in_graph_spec=_in_graph_spec(is_mrope=False))
            )
            is None
        )
        assert (
            patch_mod.fused_qk_norm_rope_blocker(
                _make_stub_attn(in_graph_spec=_in_graph_spec(is_mrope=True))
            )
            is None
        )

        # Table-mode mRoPE is blocked.
        blocker = patch_mod.fused_qk_norm_rope_blocker(
            _make_stub_attn(mrope_table=True)
        )
        assert blocker is not None and "is not an f32 NeoX row RoPE" in blocker

        # Non-NeoX in-graph spec is blocked.
        blocker = patch_mod.fused_qk_norm_rope_blocker(
            _make_stub_attn(in_graph_spec=_in_graph_spec(is_neox_style=False))
        )
        assert blocker is not None and "is not an f32 NeoX row RoPE" in blocker

        # Missing output gate or upstream fused path.
        assert (
            patch_mod.fused_qk_norm_rope_blocker(
                _make_stub_attn(table_rope=True, attn_output_gate=False)
            )
            == "no output gate, or upstream's own fused path"
        )
        assert (
            patch_mod.fused_qk_norm_rope_blocker(
                _make_stub_attn(table_rope=True, use_fused_qk_norm_rope_gate=True)
            )
            == "no output gate, or upstream's own fused path"
        )

        # Dual chunk attention.
        assert (
            patch_mod.fused_qk_norm_rope_blocker(
                _make_stub_attn(
                    table_rope=True, dual_chunk_attention_config={"chunk_size": 128}
                )
            )
            == "dual chunk attention"
        )

        # Odd head count rejected by kernel.supports.
        blocker = patch_mod.fused_qk_norm_rope_blocker(
            _make_stub_attn(table_rope=True, num_heads=3)
        )
        assert blocker is not None and "see qk_norm_rope.supports" in blocker

        # Different q/k norm eps.
        assert (
            patch_mod.fused_qk_norm_rope_blocker(
                _make_stub_attn(table_rope=True, q_eps=1e-6, k_eps=1e-5)
            )
            == "q and k norms with different eps"
        )

        # Non-TPU rms_norm IR priority.
        with ir.ops.rms_norm.set_priority(["native"]):
            blocker = patch_mod.fused_qk_norm_rope_blocker(
                _make_stub_attn(table_rope=True)
            )
            assert blocker is not None and "rms_norm IR priority" in blocker


def _interpret_op(hq: int, hkv: int, d: int, eps: float, kv_dtype: torch.dtype | None):
    jax_kv_dtype = None if kv_dtype is None else str(kv_dtype).removeprefix("torch.")

    def _to_jax(t: torch.Tensor) -> jax.Array:
        if t.dtype == torch.bfloat16:
            return jnp.asarray(t.float().numpy(), jnp.bfloat16)
        return jnp.asarray(t.numpy(), jnp.float32)

    def _to_torch(a: jax.Array) -> torch.Tensor:
        if a.dtype == jnp.bfloat16:
            return torch.from_numpy(np.array(a.astype(jnp.float32), copy=True)).to(
                torch.bfloat16
            )
        if a.dtype == jnp.float8_e4m3fn:
            return torch.from_numpy(np.array(a.astype(jnp.float32), copy=True)).to(
                torch.float8_e4m3fn
            )
        return torch.from_numpy(np.array(a, copy=True))

    def _op(qkv, qw, kw, cs, scales=None):
        outs = kernel.qk_norm_rope(
            _to_jax(qkv),
            _to_jax(qw),
            _to_jax(kw),
            _to_jax(cs),
            None if scales is None else _to_jax(scales),
            num_q_heads=hq,
            num_kv_heads=hkv,
            head_dim=d,
            gate=True,
            eps=eps,
            kv_dtype=jax_kv_dtype,
            interpret=True,
        )
        return tuple(_to_torch(o) for o in outs)

    return _op


def _assert_bf16_close_ulp(
    got: torch.Tensor,
    want: torch.Tensor,
    *,
    head_dim: int,
    rotary_dim: int,
    err_msg: str,
) -> None:
    """Assert bf16 tensors match within tight ULP + rotated-pair bounds."""
    got_f32 = got.float().numpy()
    want_f32 = want.float().numpy()
    assert np.all(np.isfinite(got_f32)) and np.all(np.isfinite(want_f32)), err_msg

    def _to_ordered_int(t: torch.Tensor) -> np.ndarray:
        bits = t.contiguous().view(torch.uint16).numpy().astype(np.int32)
        return np.where(bits < 0x8000, bits, 0x8000 - bits)

    ulp = np.abs(_to_ordered_int(got) - _to_ordered_int(want))
    diff_frac = float(np.mean(ulp > 0))
    assert diff_frac <= 1e-3, f"{err_msg}: diff_frac={diff_frac:.6f} > 1e-3"
    want_2d = want_f32.reshape(-1, head_dim)
    ulp_2d = ulp.reshape(-1, head_dim)
    abs_2d = np.abs(got_f32.reshape(-1, head_dim) - want_2d)
    ok = ulp_2d <= 1
    n = rotary_dim // 2
    pair_norm = np.hypot(want_2d[:, :n], want_2d[:, n:rotary_dim])
    pair_norm_full = np.concatenate([pair_norm, pair_norm], axis=-1)
    ok[:, :rotary_dim] = (ulp_2d[:, :rotary_dim] <= 2) | (
        abs_2d[:, :rotary_dim] <= (2.0**-6) * pair_norm_full
    )
    assert np.all(ok), (
        f"{err_msg}: max_ulp={int(ulp.max())}, "
        f"max_abs={float(abs_2d.max()):.3e}, diff_frac={diff_frac:.6f}"
    )


@pytest.mark.parametrize("rope_mode", ["table", "in_graph", "mrope_in_graph"])
@pytest.mark.parametrize("kv_dtype", [None, torch.float8_e4m3fn])
def test_patched_project_qkv_gate_cpu_interpret_matches_upstream(rope_mode, kv_dtype):
    """Exercise _project_qkv_gate glue on CPU (table, in-graph, and (3, N) mRoPE)
    with Pallas interpret mode against UPSTREAM_PROJECT_QKV_GATE."""
    num_tokens, hq, hkv, d, rot = 16, 2, 1, 256, 64
    rng = np.random.default_rng(7)
    info = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)

    vllm_cfg = VllmConfig(
        device_config=DeviceConfig(device="cpu"),
        additional_config={"tpu_rope_in_graph": rope_mode != "table"},
    )
    attn = _make_stub_attn(head_dim=d, rotary_dim=rot)
    with set_current_vllm_config(vllm_cfg):
        if rope_mode == "mrope_in_graph":
            mrope_cls = rotary_embedding.TPU_MROPE_CLASSES["MRotaryEmbedding"]
            attn.rotary_emb = mrope_cls(
                head_size=d,
                rotary_dim=rot,
                max_position_embeddings=64,
                base=1e7,
                is_neox_style=True,
                dtype=torch.bfloat16,
                mrope_section=[11, 11, 10],
                mrope_interleaved=True,
            )
            positions = torch.from_numpy(rng.integers(0, 64, size=(3, num_tokens))).to(
                torch.int32
            )
        else:
            attn.rotary_emb = rotary_embedding.TpuRotaryEmbedding(
                head_size=d,
                rotary_dim=rot,
                max_position_embeddings=64,
                base=1e7,
                is_neox_style=True,
                dtype=torch.bfloat16,
            )
            positions = torch.from_numpy(rng.integers(0, 64, size=(num_tokens,))).to(
                torch.int32
            )

    gen = torch.Generator().manual_seed(7)
    with torch.no_grad():
        attn.q_norm.weight.copy_(torch.randn(d, generator=gen) * 0.25)
        attn.k_norm.weight.copy_(torch.randn(d, generator=gen) * 0.25)

    attn.tpu_qk_kv_dtype = kv_dtype
    attn.tpu_qk_norm_rope = _interpret_op(hq, hkv, d, 1e-6, kv_dtype)
    attn.attn = SimpleNamespace(_k_scale_float=0.5, _v_scale_float=1.5)

    qkv = (torch.randn(num_tokens, (2 * hq + 2 * hkv) * d, generator=gen) * 2.0).to(
        torch.bfloat16
    )
    with (
        mock.patch("jax.experimental.pallas.tpu.get_tpu_info", return_value=info),
        ir.ops.rms_norm.set_priority([ir_ops.TPU_IR_PROVIDER, "native"]),
        torch.no_grad(),
    ):
        q_got, k_got, v_got, gate_got = patch_mod._project_qkv_gate(
            attn, qkv, positions
        )
        q_ref, k_ref, v_ref, gate_ref = patch_mod.UPSTREAM_PROJECT_QKV_GATE(
            attn, qkv, positions
        )

    if kv_dtype is not None:
        k_ref, v_ref = attention.quantize_kv(kv_dtype, k_ref, v_ref, 0.5, 1.5)
    assert gate_got is not None and gate_ref is not None
    assert torch.equal(gate_got.view(torch.uint16), gate_ref.view(torch.uint16))
    # CPU interpret compares PyTorch CPU rms_norm against JAX XLA:CPU rsqrt, so
    # bound bf16 q/k by tight ULP + rotated-pair cancellation (TPU stays bit-exact).
    for name, g, r in (("q", q_got, q_ref), ("k", k_got, k_ref), ("v", v_got, v_ref)):
        assert g.dtype == r.dtype and g.shape == r.shape, name
        if name in ("q", "k") and g.dtype == torch.bfloat16:
            _assert_bf16_close_ulp(g, r, head_dim=d, rotary_dim=rot, err_msg=name)
        elif g.dtype == torch.bfloat16:
            assert torch.equal(g.view(torch.uint16), r.view(torch.uint16)), name
        else:
            assert torch.equal(g.view(torch.uint8), r.view(torch.uint8)), name


@pytest.mark.tpu_test
@pytest.mark.parametrize("rope_mode", ["table", "in_graph", "mrope_in_graph"])
@pytest.mark.parametrize("kv_dtype", [None, torch.float8_e4m3fn])
def test_patched_project_qkv_gate_matches_upstream_on_tpu(
    monkeypatch, tmp_path, rope_mode, kv_dtype
):
    """Build real Qwen3NextAttention with the patch installed and verify
    _project_qkv_gate against UPSTREAM_PROJECT_QKV_GATE on TPU."""
    if jax.default_backend() != "tpu":
        pytest.skip("requires TPU backend")

    monkeypatch.setattr(upstream_rope_mod, "_ROPE_DICT", {})
    monkeypatch.setattr(envs, "TPU_FUSED_QK_NORM_ROPE", True)
    monkeypatch.setattr(
        qwen3_next.Qwen3NextAttention, "__init__", patch_mod.UPSTREAM_INIT
    )
    monkeypatch.setattr(
        qwen3_next.Qwen3NextAttention,
        "_project_qkv_gate",
        patch_mod.UPSTREAM_PROJECT_QKV_GATE,
    )

    model_type = "qwen3_5_text" if rope_mode == "mrope_in_graph" else "qwen3_next"
    rope_parameters: dict[str, object] = {
        "rope_theta": 1e7,
        "partial_rotary_factor": 0.25,
    }
    if rope_mode == "mrope_in_graph":
        rope_parameters["mrope_section"] = [11, 11, 10]
        rope_parameters["mrope_interleaved"] = True

    hf_cfg = Qwen3NextConfig(
        hidden_size=512,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=256,
        max_position_embeddings=4096,
        rms_norm_eps=1e-6,
        attn_output_gate=True,
        rope_parameters=rope_parameters,
    )
    hf_cfg.model_type = model_type

    additional_config = {"tpu_rope_in_graph": rope_mode != "table"}
    vllm_cfg = VllmConfig(
        model_config=ModelConfig(
            model="Qwen/Qwen3-Next-stub",
            dtype=torch.bfloat16,
            hf_config=hf_cfg,
            hf_text_config=hf_cfg,
        ),
        cache_config=CacheConfig(cache_dtype="fp8" if kv_dtype is not None else "auto"),
        device_config=DeviceConfig(device="tpu"),
        additional_config=additional_config,
    )

    inited_dist = False
    inited_mp = False
    try:
        if not torch.distributed.is_initialized():
            init_distributed_environment(
                world_size=1,
                rank=0,
                local_rank=0,
                distributed_init_method=f"file://{tmp_path / 'dist_init'}",
                backend="gloo",
            )
            inited_dist = True
        if not model_parallel_is_initialized():
            initialize_model_parallel(tensor_model_parallel_size=1)
            inited_mp = True

        patch_mod.maybe_patch_qwen3_next_qk_norm_rope(vllm_cfg.model_config)
        with (
            set_current_vllm_config(vllm_cfg),
            ir.ops.rms_norm.set_priority([ir_ops.TPU_IR_PROVIDER, "native"]),
        ):
            attn = qwen3_next.Qwen3NextAttention(
                hf_cfg,
                model_config=vllm_cfg.model_config,
                cache_config=vllm_cfg.cache_config,
                prefix="model.layers.0.self_attn",
            ).to("tpu")
            assert getattr(attn, "tpu_qk_norm_rope", None) is not None
            gen = torch.Generator().manual_seed(7)
            with torch.no_grad():
                attn.q_norm.weight.copy_(
                    (torch.randn(256, generator=gen) * 0.25)
                    .to(torch.bfloat16)
                    .to("tpu")
                )
                attn.k_norm.weight.copy_(
                    (torch.randn(256, generator=gen) * 0.25)
                    .to(torch.bfloat16)
                    .to("tpu")
                )
            attn.attn._k_scale_float = 0.5
            attn.attn._v_scale_float = 1.5

            num_tokens = 32
            qkv = (
                (torch.randn(num_tokens, 6 * 256, generator=gen) * 2.0)
                .to(torch.bfloat16)
                .to("tpu")
            )
            pos_shape = (
                (3, num_tokens) if rope_mode == "mrope_in_graph" else (num_tokens,)
            )
            positions = torch.randint(0, 1024, pos_shape, dtype=torch.int32).to("tpu")

            with torch.no_grad():
                q_got, k_got, v_got, gate_got = attn._project_qkv_gate(qkv, positions)
                q_ref, k_ref, v_ref, gate_ref = patch_mod.UPSTREAM_PROJECT_QKV_GATE(
                    attn, qkv, positions
                )
            if kv_dtype is not None:
                k_ref, v_ref = attention.quantize_kv(kv_dtype, k_ref, v_ref, 0.5, 1.5)

            for name, g, r in (
                ("q", q_got, q_ref),
                ("k", k_got, k_ref),
                ("v", v_got, v_ref),
                ("gate", gate_got, gate_ref),
            ):
                assert g is not None and r is not None, name
                assert g.dtype == r.dtype and g.shape == r.shape, name
                assert torch.equal(
                    g.cpu().to(torch.float32), r.cpu().to(torch.float32)
                ), name
    finally:
        if inited_mp:
            destroy_model_parallel()
        if inited_dist:
            destroy_distributed_environment()
