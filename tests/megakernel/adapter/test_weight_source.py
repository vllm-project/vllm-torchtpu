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
"""Model-free tests of `megakernel.adapter.weight_source` / `weight_collector`.

Every vLLM weight load runs on `SynthHybridVLLM`, a synthetic hybrid
(`GDN` + `GQA` + `MoE`) `ModelDef` built from library module bindings only,
and on a synthetic vLLM-layout PyTorch backbone that follows those bindings'
`VLLMAlias` sources. No model folder is imported.
"""

from __future__ import annotations

import ast
import dataclasses
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch

import vllm_torchtpu.megakernel.adapter.weight_collector as wc_mod
import vllm_torchtpu.megakernel.adapter.weight_source as ws_mod
import vllm_torchtpu.megakernel.core as mk
from tests.dispatch_test_utils import RecordOps
from tests.megakernel.core.megakernel_fakes import TINY_TILES
from vllm_torchtpu.megakernel.adapter.weight_collector import (
    apply_tp_moe_flags,
    extract_ecopy_layer,
    load_vllm_weights,
    reshard_layer_experts_ep_to_tp,
)
from vllm_torchtpu.megakernel.adapter.weight_source import (
    KEEP_VLLM_LAYOUT_ATTR,
    WEIGHT_FLIPPED_ATTR,
    TorchArrayOps,
    VLLMWeightSource,
    _fresh_buffer,
    _orient_2d_kn,
    _own,
    _stack,
    find_backbone,
    get_routed_experts,
)
from vllm_torchtpu.megakernel.core import planner
from vllm_torchtpu.megakernel.core.decls import (
    HFParamDecl,
    ParamTransform,
    ResolvedModuleGeometry,
    VLLMAlias,
)
from vllm_torchtpu.megakernel.core.errors import MegakernelLayoutError
from vllm_torchtpu.megakernel.core.exec_spec import ExecSpec
from vllm_torchtpu.megakernel.core.geometry import ModelGeometry
from vllm_torchtpu.megakernel.core.model_def import (
    Every,
    FromHF,
    LMHead,
    ModelDef,
    Schedule,
)
from vllm_torchtpu.megakernel.core.modules import GDN, GQA, Embedding, MoE, Norm
from vllm_torchtpu.megakernel.core.modules.gdn import GDNModule
from vllm_torchtpu.megakernel.core.modules.norm import EmbeddingModule
from vllm_torchtpu.megakernel.core.pool.config import CacheExec
from vllm_torchtpu.megakernel.core.weights.ops import JaxArrayOps


class SynthHybridVLLM(ModelDef):
    """Synthetic hybrid `ModelDef`: `GDN`/`GQA` alternating (`att_every=2`) + `MoE`."""

    default_hf_config = {
        "model_type": "synth_hybrid",
        "architectures": ["SynthHybridForCausalLM"],
        "hidden_size": 256,
        "num_hidden_layers": 4,
        "vocab_size": 64,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "partial_rotary_factor": 0.25,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
        "num_experts": 128,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 256,
        "shared_expert_intermediate_size": 256,
    }
    geometry = FromHF(
        hidden="hidden_size",
        layers="num_hidden_layers",
        vocab="vocab_size",
        eps="rms_norm_eps",
        rope_theta="rope_theta",
        rope_partial=("partial_rotary_factor", 1.0),
    )
    attn = GQA.bind(
        prefix="self_attn",
        heads="num_attention_heads",
        kv_heads="num_key_value_heads",
        head_dim="head_dim",
        qk_norm=True,
        output_gate=True,
    )
    linear = GDN.bind(
        prefix="linear_attn",
        k_heads="linear_num_key_heads",
        v_heads="linear_num_value_heads",
        k_dim="linear_key_head_dim",
        v_dim="linear_value_head_dim",
        conv_kernel="linear_conv_kernel_dim",
    )
    moe = MoE.bind(
        prefix="mlp",
        experts="num_experts",
        top_k="num_experts_per_tok",
        inter="moe_intermediate_size",
        shared_inter="shared_expert_intermediate_size",
        shared_gate=True,
    )
    schedule = Schedule(
        mixer=Every(n=2, last=attn, rest=linear),
        ffn=moe,
        pre_norm=Norm.bind("input_layernorm", zero_centered=True),
        post_norm=Norm.bind("post_attention_layernorm", zero_centered=True),
    )
    embed = Embedding("model.embed_tokens")
    final_norm = Norm.bind("model.norm", zero_centered=True)
    lm_head = LMHead("lm_head", tied_to=None)


def _ep_geom() -> ModelGeometry:
    """`SynthHybridVLLM` geometry with EP experts and `e_slots=68` (`ER=64`)."""
    return SynthHybridVLLM.geometry(moe_tp=False, e_slots=68)


def _exec(*, stack_e: bool = False) -> ExecSpec:
    """`R=2` paged-KV `ExecSpec` on tiny tiles (512 KiB banks, `kv_blk == ctx`)."""
    return ExecSpec(
        R=2,
        B=4,
        T=1,
        ctx=256,
        stack_e=stack_e,
        tiles=replace(TINY_TILES, bank=512 << 10).with_modules(
            {"gqa": {"kv_blk": 256}}
        ),
        interpret=True,
        cache=CacheExec(paged_kv=True, num_pages=64, max_pages_per_seq=2),
    )


def _param(t: torch.Tensor) -> torch.nn.Parameter:
    return torch.nn.Parameter(t, requires_grad=False)


def _fp8(*shape: int) -> torch.Tensor:
    return torch.randint(1, 120, shape, dtype=torch.uint8).view(torch.float8_e4m3fn)


def _vec(n: int, dtype: torch.dtype = torch.bfloat16) -> SimpleNamespace:
    return SimpleNamespace(weight=_param(torch.randn(n, dtype=dtype)))


def _fp8_linear(in_dim: int, out_dim: int, *, flipped: bool = True) -> SimpleNamespace:
    """A vLLM FP8 linear: `[K, N]` when `flipped`, else `[N, K]`; `[N, 1]` scale."""
    w = _fp8(in_dim, out_dim) if flipped else _fp8(out_dim, in_dim)
    s = torch.rand((out_dim, 1), dtype=torch.float32) + 0.1
    ns = SimpleNamespace(weight=_param(w), weight_scale=_param(s))
    setattr(ns, WEIGHT_FLIPPED_ATTR, flipped)
    return ns


def _synth_backbone(
    g: ModelGeometry,
    ex: ExecSpec,
    *,
    fused_mlp: bool = True,
    fused_qkv: bool = False,
    e_cores: list[list[list[int]]] | None = None,
) -> SimpleNamespace:
    """A vLLM-layout decoder backbone for `SynthHybridVLLM` at geometry `g`.

    Attribute paths are the `VLLMAlias` sources of the library `GQA`, `GDN`,
    `MoE` and `Norm` modules (fused or split QKV, fused or split router and
    shared expert); routed experts are FP8 `[EW, H, 2*IR]` / `[EW, IR, H]`.
    """
    R = ex.R
    gdn_lay = GDNModule.lin_in_layout(g, ex)
    nh, nai = g.nh(R), g.NAI(R)
    q_dim = 2 * nh * g.HD
    kv_dim = (nai - q_dim) // 2
    ew, ir, f_r = g.EW(R), g.IR(R), g.ISR(R)
    layers = []
    for l_idx in range(g.L):
        is_att = (l_idx % g.att_every) == (g.att_every - 1)
        self_attn = linear_attn = None
        if is_att:
            norms = dict(q_norm=_vec(g.HD), k_norm=_vec(g.HD))
            o_proj = _fp8_linear(nh * g.HD, g.H)
            if fused_qkv:
                qkv = dict(qkv_proj=_fp8_linear(g.H, nai))
            else:
                qkv = dict(
                    q_proj=_fp8_linear(g.H, q_dim),
                    k_proj=_fp8_linear(g.H, kv_dim, flipped=False),
                    v_proj=_fp8_linear(g.H, kv_dim),
                )
            self_attn = SimpleNamespace(**qkv, o_proj=o_proj, **norms)
        else:
            ba = torch.randn((2 * gdn_lay.vh, g.H), dtype=torch.bfloat16) * 0.05
            linear_attn = SimpleNamespace(
                in_proj_qkvz=_fp8_linear(g.H, gdn_lay.QKV + gdn_lay.Z),
                in_proj_ba=SimpleNamespace(weight=_param(ba)),
                out_proj=_fp8_linear(gdn_lay.Z, g.H),
                conv1d=SimpleNamespace(
                    weight=_param(
                        torch.randn((gdn_lay.QKV, 1, 4), dtype=torch.bfloat16)
                    )
                ),
                A_log=_param(torch.randn(gdn_lay.vh, dtype=torch.float32)),
                dt_bias=_param(torch.randn(gdn_lay.vh, dtype=torch.bfloat16)),
                norm=_vec(gdn_lay.VD, torch.float32),
            )

        experts = SimpleNamespace(
            w13_weight=_param(_fp8(ew, g.H, 2 * ir)),
            w2_weight=_param(_fp8(ew, ir, g.H)),
            w13_weight_scale=_param(torch.rand((ew, 1, 2 * ir)) + 0.1),
            w2_weight_scale=_param(torch.rand((ew, 1, g.H)) + 0.1),
        )
        if e_cores is not None:
            experts._ecopy_cores = e_cores[l_idx]
        if fused_mlp:
            gu_cols = g.E + 2 * g.IS
            mlp = SimpleNamespace(
                experts=experts,
                _fused_gate_gu_fp8_weight=_fp8(g.H, gu_cols),
                _fused_gate_gu_fp8_scale=torch.rand((1, gu_cols)) + 0.1,
                _fused_se_down_fp8_weight=_fp8(g.IS, g.H),
                _fused_se_down_fp8_scale=torch.rand((1, g.H)) + 0.1,
                _fused_se_gate_weight=torch.randn((1, g.H), dtype=torch.bfloat16),
            )
        else:
            mlp = SimpleNamespace(
                experts=experts,
                gate=SimpleNamespace(
                    weight=_param(torch.randn((g.E, g.H), dtype=torch.bfloat16))
                ),
                shared_expert=SimpleNamespace(
                    gate_up_proj=_fp8_linear(g.H, 2 * f_r),
                    down_proj=_fp8_linear(f_r, g.H, flipped=False),
                ),
                shared_expert_gate=SimpleNamespace(
                    weight=_param(torch.randn((1, g.H), dtype=torch.bfloat16))
                ),
            )
        layers.append(
            SimpleNamespace(
                layer_type="full_attention" if is_att else "linear_attention",
                input_layernorm=_vec(g.H),
                post_attention_layernorm=_vec(g.H),
                linear_attn=linear_attn,
                self_attn=self_attn,
                mlp=mlp,
            )
        )
    embed = torch.nn.Embedding(64, g.H, dtype=torch.bfloat16)
    return SimpleNamespace(embed_tokens=embed, layers=layers, norm=_vec(g.H))


def test_synth_backbone_matches_model_def_schedule() -> None:
    """The synthetic geometry is a 2-attention / 2-`GDN` hybrid with EP slots."""
    g = _ep_geom()
    assert (g.L, g.att_every, g.NATT, g.NGDN) == (4, 2, 2, 2)
    assert (g.ER(2), g.EW(2), g.moe_tp) == (64, 68, False)
    bb = _synth_backbone(g, _exec())
    assert [lyr.self_attn is not None for lyr in bb.layers] == [
        False,
        True,
        False,
        True,
    ]


def test_own_and_stack_allocate_base_buffers() -> None:
    """Verify `_own` and `_stack` return non-view exact-storage base buffers,
    including for `Parameter` leading slices and `_fresh_buffer`'s TPU op path."""
    base = torch.arange(32, dtype=torch.float32).reshape(4, 8).clone()
    assert _own(base).data_ptr() == base.data_ptr()

    sliced = base[1:3, 2:6]
    assert sliced._is_view() or sliced.storage_offset() != 0

    owned = _own(sliced)
    assert not owned._is_view()
    assert owned.storage_offset() == 0
    assert owned.untyped_storage().nbytes() == owned.numel() * owned.element_size()
    assert torch.equal(owned, sliced)

    # A Parameter wrapping a leading slice has `_is_view() == False` and
    # `storage_offset() == 0`, yet retains the larger base storage; `_own` must
    # materialize an exact-sized copy.
    lead_param = _param(base[:2])
    assert not lead_param._is_view() and lead_param.storage_offset() == 0
    assert lead_param.untyped_storage().nbytes() > (
        lead_param.numel() * lead_param.element_size()
    )
    owned_lead = _own(lead_param)
    assert owned_lead.data_ptr() != lead_param.data_ptr()
    assert (
        owned_lead.untyped_storage().nbytes()
        == owned_lead.numel() * owned_lead.element_size()
    )
    assert torch.equal(owned_lead, lead_param)

    # Verify the TPU materialization branch (`force_tpu_op=True`): float8 uses
    # a bfloat16 round-trip keeping every non-NaN code exact (dispatches
    # `aten._to_copy`, never `aten.add`); non-float8 uses `+ 0` (`aten.add`).
    fp8_codes = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn)
    with RecordOps() as rec_fp8:
        fp8_fresh = _fresh_buffer(fp8_codes, force_tpu_op=True)
    assert "aten._to_copy" in rec_fp8.ops, rec_fp8.ops
    assert "aten.add" not in rec_fp8.ops, rec_fp8.ops
    nan_mask = torch.isnan(fp8_codes.float())
    assert fp8_fresh.dtype == torch.float8_e4m3fn
    assert torch.equal(
        fp8_fresh.view(torch.uint8)[~nan_mask], fp8_codes.view(torch.uint8)[~nan_mask]
    )
    assert torch.isnan(fp8_fresh.float()[nan_mask]).all()

    bf16_slice = base.to(torch.bfloat16)[:2]
    with RecordOps() as rec_bf16:
        bf16_fresh = _fresh_buffer(bf16_slice, force_tpu_op=True)
    assert "aten.add" in rec_bf16.ops, rec_bf16.ops
    assert bf16_fresh.dtype == torch.bfloat16
    assert torch.equal(bf16_fresh, bf16_slice)

    stacked = _stack([sliced, sliced])
    assert not stacked._is_view()
    assert stacked.storage_offset() == 0
    assert stacked.shape == (2, 2, 4)


def test_buffer_helpers_match_utils_and_owned_args() -> None:
    """Inlined `_FLOAT8_DTYPES`, `_is_owned_buffer`, and `_fresh_buffer` stay
    in sync with `utils.py` and `compilation/owned_args.py` (including the
    torch_tpu issue #7425 removal TODO)."""
    pkg_root = Path(ws_mod.__file__).parents[2]
    utils_path = pkg_root / "utils.py"
    owned_args_path = pkg_root / "compilation" / "owned_args.py"
    ws_path = Path(ws_mod.__file__)

    utils_src = utils_path.read_text(encoding="utf-8")
    owned_src = owned_args_path.read_text(encoding="utf-8")
    ws_src = ws_path.read_text(encoding="utf-8")

    utils_tree = ast.parse(utils_src, filename=str(utils_path))
    owned_tree = ast.parse(owned_src, filename=str(owned_args_path))
    ws_tree = ast.parse(ws_src, filename=str(ws_path))

    # 1. `_FLOAT8_DTYPES` matches `vllm_torchtpu.utils._FLOAT8_DTYPES`.
    utils_fp8_names: set[str] | None = None
    for node in utils_tree.body:
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id == "_FLOAT8_DTYPES"
            and isinstance(node.value, ast.Call)
            and len(node.value.args) == 1
            and isinstance(node.value.args[0], ast.Set)
        ):
            utils_fp8_names = {
                elt.attr
                for elt in node.value.args[0].elts
                if isinstance(elt, ast.Attribute)
                and isinstance(elt.value, ast.Name)
                and elt.value.id == "torch"
            }
    assert utils_fp8_names is not None
    utils_fp8_dtypes = frozenset(getattr(torch, name) for name in utils_fp8_names)
    assert utils_fp8_dtypes == ws_mod._FLOAT8_DTYPES

    # 2. Both copies and `owned_args.py` carry the torch_tpu #7425 removal TODO,
    # and `owned_args.py` lists `weight_source` in its TODO.
    issue_url = "https://github.com/google-pytorch/torch_tpu/issues/7425"

    def _find_fn(tree: ast.Module, name: str) -> ast.FunctionDef:
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name == name:
                return node
        raise AssertionError(f"Function {name!r} not found")

    utils_fresh_fn = _find_fn(utils_tree, "fresh_buffer")
    ws_fresh_fn = _find_fn(ws_tree, "_fresh_buffer")
    owned_fn = _find_fn(owned_tree, "is_owned")

    assert issue_url in (ast.get_docstring(utils_fresh_fn) or "")
    assert issue_url in (ast.get_docstring(ws_fresh_fn) or "")
    owned_doc = ast.get_docstring(owned_tree) or ""
    assert issue_url in owned_doc
    assert "weight_source" in owned_doc

    # 3. TPU materialization branch inside `_fresh_buffer` matches `utils.fresh_buffer`.
    def _find_fp8_branch(fn: ast.FunctionDef) -> ast.If:
        for node in ast.walk(fn):
            if (
                isinstance(node, ast.If)
                and isinstance(node.test, ast.Compare)
                and len(node.test.comparators) == 1
                and isinstance(node.test.comparators[0], ast.Name)
                and node.test.comparators[0].id == "_FLOAT8_DTYPES"
            ):
                return node
        raise AssertionError(f"Missing `_FLOAT8_DTYPES` branch in {fn.name}")

    assert ast.dump(_find_fp8_branch(ws_fresh_fn)) == ast.dump(
        _find_fp8_branch(utils_fresh_fn)
    )

    # The branch must still run on TPU devices: `_fresh_buffer`'s outer `if`
    # keeps `utils.fresh_buffer`'s device check (`force_tpu_op` is test-only).
    def _outer_device_test(fn: ast.FunctionDef) -> ast.expr:
        inner = _find_fp8_branch(fn)
        for node in ast.walk(fn):
            if isinstance(node, ast.If) and inner in node.body:
                return node.test
        raise AssertionError(f"Missing device check around the branch in {fn.name}")

    ws_test = _outer_device_test(ws_fresh_fn)
    ws_terms = (
        ws_test.values
        if isinstance(ws_test, ast.BoolOp) and isinstance(ws_test.op, ast.Or)
        else [ws_test]
    )
    assert {ast.dump(term) for term in ws_terms} == {
        ast.dump(_outer_device_test(utils_fresh_fn)),
        ast.dump(ast.Name(id="force_tpu_op", ctx=ast.Load())),
    }

    # 4. `_is_owned_buffer` matches `owned_args.is_owned` behaviorally across
    # owned tensors, views, slices, and Parameters wrapping slices.
    owned_ns: dict[str, Any] = {"torch": torch}
    exec(
        compile(
            ast.Module(body=[owned_fn], type_ignores=[]), str(owned_args_path), "exec"
        ),
        owned_ns,
    )
    orig_is_owned = owned_ns["is_owned"]

    base = torch.arange(24, dtype=torch.bfloat16).reshape(3, 2, 4)
    samples = [
        base,
        _param(base),
        base[:2],
        base[1:],
        base.transpose(1, 2),
        base.view(3, 8),
        _param(base[:2]),
        _param(base[:2].clone()),
        _fp8(2, 3, 4),
        _param(_fp8(2, 3, 4)),
        _fp8(3, 3, 4)[:2],
        _fp8(2, 12).view(2, 3, 4),
        _param(_fp8(3, 3, 4)[:2]),
        torch.randint(1, 120, (3, 3, 4), dtype=torch.uint8)[:2].view(
            torch.float8_e4m3fn
        ),
    ]
    for sample in samples:
        assert ws_mod._is_owned_buffer(sample) == orig_is_owned(sample)


def test_weight_flipped_attr_matches_linear_common() -> None:
    """`WEIGHT_FLIPPED_ATTR` and `KEEP_VLLM_LAYOUT_ATTR` stay equal to their
    owners in `linear_common.py`."""
    linear_common_path = (
        Path(ws_mod.__file__).parents[2] / "layers" / "adapter" / "linear_common.py"
    )
    tree = ast.parse(
        linear_common_path.read_text(encoding="utf-8"),
        filename=str(linear_common_path),
    )
    owner_vals: dict[str, str] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if (
                    isinstance(target, ast.Name)
                    and target.id in ("WEIGHT_FLIPPED_ATTR", "KEEP_VLLM_LAYOUT_ATTR")
                    and isinstance(node.value, ast.Constant)
                    and isinstance(node.value.value, str)
                ):
                    owner_vals[target.id] = node.value.value
    assert owner_vals == {
        "WEIGHT_FLIPPED_ATTR": WEIGHT_FLIPPED_ATTR,
        "KEEP_VLLM_LAYOUT_ATTR": KEEP_VLLM_LAYOUT_ATTR,
    }


def test_adapter_package_lazy_exports_weight_source_and_collector() -> None:
    """Every weight-source and weight-collector lazy export resolves through
    `vllm_torchtpu.megakernel.adapter` and is listed in `__all__`."""
    import vllm_torchtpu.megakernel.adapter as adapter_pkg

    expected_ws = frozenset(
        {
            "KEEP_VLLM_LAYOUT_ATTR",
            "TorchArrayOps",
            "VLLMWeightSource",
            "WEIGHT_FLIPPED_ATTR",
            "get_routed_experts",
            "load_vllm_weights",
        }
    )
    expected_wc = frozenset(
        {
            "apply_tp_moe_flags",
            "extract_ecopy_layer",
            "reshard_experts_ep_to_tp_local",
            "reshard_layer_experts_ep_to_tp",
        }
    )
    assert expected_ws == adapter_pkg._WEIGHT_SOURCE_EXPORTS
    assert expected_wc == adapter_pkg._COLLECTOR_EXPORTS
    for name in sorted(expected_ws):
        assert name in adapter_pkg.__all__
        assert getattr(adapter_pkg, name) is getattr(ws_mod, name)
    for name in sorted(expected_wc):
        assert name in adapter_pkg.__all__
        assert getattr(adapter_pkg, name) is getattr(wc_mod, name)


def test_torch_array_ops_matches_jax_array_ops_bitwise() -> None:
    """Every `TorchArrayOps` method matches `JaxArrayOps` bit for bit."""
    t_ops = TorchArrayOps(device=torch.device("cpu"))
    j_ops = JaxArrayOps()

    def _u8_t(t: torch.Tensor) -> np.ndarray:
        return t.contiguous().view(torch.uint8).numpy()

    def _u8_j(a: jax.Array) -> np.ndarray:
        return np.asarray(a).view(np.uint8)

    torch.manual_seed(7)
    x_bf16 = torch.randn((4, 6), dtype=torch.bfloat16)
    x_bf16_j = jnp.asarray(x_bf16.float().numpy(), dtype=jnp.bfloat16)
    x_fp8 = _fp8(4, 6)
    x_fp8_j = jnp.asarray(x_fp8.view(torch.uint8).numpy()).view(jnp.float8_e4m3fn)
    scale = (torch.rand((1, 6), dtype=torch.float32) + 0.1).contiguous()
    scale_j = jnp.asarray(scale.numpy(), dtype=jnp.float32)

    # slice_axis: full-range passthrough and sub-slice (positive & negative axis).
    assert t_ops.slice_axis(x_bf16, 1, 0, 6) is x_bf16
    np.testing.assert_array_equal(
        _u8_t(t_ops.slice_axis(x_bf16, -1, 1, 5)),
        _u8_j(j_ops.slice_axis(x_bf16_j, -1, 1, 5)),
    )
    np.testing.assert_array_equal(
        _u8_t(t_ops.slice_axis(x_fp8, 0, 1, 3)),
        _u8_j(j_ops.slice_axis(x_fp8_j, 0, 1, 3)),
    )

    # concat, transpose, and reshape (contiguous + non-contiguous).
    np.testing.assert_array_equal(
        _u8_t(t_ops.concat([x_bf16, x_bf16], axis=-1)),
        _u8_j(j_ops.concat([x_bf16_j, x_bf16_j], axis=-1)),
    )
    t_tr = t_ops.transpose(x_bf16, (1, 0))
    j_tr = j_ops.transpose(x_bf16_j, (1, 0))
    assert not t_tr.is_contiguous()
    np.testing.assert_array_equal(_u8_t(t_tr), _u8_j(j_tr))
    np.testing.assert_array_equal(
        _u8_t(t_ops.reshape(x_bf16, (2, 12))),
        _u8_j(j_ops.reshape(x_bf16_j, (2, 12))),
    )
    np.testing.assert_array_equal(
        _u8_t(t_ops.reshape(t_tr, (3, 8))),
        _u8_j(j_ops.reshape(j_tr, (3, 8))),
    )

    # pad: zero-pad passthrough, bf16, fp8 contiguous, and fp8 transposed.
    assert t_ops.pad(x_bf16, ((0, 0), (0, 0))) is x_bf16
    np.testing.assert_array_equal(
        _u8_t(t_ops.pad(x_bf16, ((1, 2), (0, 3)))),
        _u8_j(j_ops.pad(x_bf16_j, ((1, 2), (0, 3)))),
    )
    np.testing.assert_array_equal(
        _u8_t(t_ops.pad(x_fp8, ((0, 1), (2, 1)))),
        _u8_j(j_ops.pad(x_fp8_j, ((0, 1), (2, 1)))),
    )
    fp8_tr = t_ops.transpose(x_fp8, (1, 0))
    fp8_tr_j = j_ops.transpose(x_fp8_j, (1, 0))
    assert fp8_tr.stride(-1) != 1
    np.testing.assert_array_equal(
        _u8_t(t_ops.pad(fp8_tr, ((1, 1), (0, 2)))),
        _u8_j(j_ops.pad(fp8_tr_j, ((1, 1), (0, 2)))),
    )

    # cast, is_fp8, dequantize.
    assert t_ops.cast(x_bf16, jnp.bfloat16) is x_bf16
    assert t_ops.cast(x_bf16, torch.bfloat16) is x_bf16
    np.testing.assert_array_equal(
        t_ops.cast(x_bf16, jnp.float32).numpy(),
        np.asarray(j_ops.cast(x_bf16_j, jnp.float32)),
    )
    assert t_ops.is_fp8(x_fp8) is True and j_ops.is_fp8(x_fp8_j) is True
    assert t_ops.is_fp8(x_bf16) is False and j_ops.is_fp8(x_bf16_j) is False
    for out_dt in (jnp.bfloat16, jnp.float32):
        np.testing.assert_array_equal(
            _u8_t(t_ops.dequantize(x_fp8, scale, out_dt)),
            _u8_j(j_ops.dequantize(x_fp8_j, scale_j, out_dt)),
        )

    # quantize_fp8: non-zero columns plus an all-zero column (amax == 0).
    q_in = x_bf16.clone()
    q_in[:, 2] = 0.0
    q_in_j = jnp.asarray(q_in.float().numpy(), dtype=jnp.bfloat16)
    wq_t, sq_t = t_ops.quantize_fp8(q_in)
    wq_j, sq_j = j_ops.quantize_fp8(q_in_j)
    np.testing.assert_array_equal(_u8_t(wq_t), _u8_j(wq_j))
    np.testing.assert_array_equal(sq_t.numpy(), np.asarray(sq_j))
    assert sq_t[2].item() == 1.0

    # zeros, stack_layers, own.
    np.testing.assert_array_equal(
        t_ops.zeros((2, 3), jnp.int32).numpy(),
        np.asarray(j_ops.zeros((2, 3), jnp.int32)),
    )
    stacked_t = t_ops.stack_layers([x_bf16, x_bf16])
    stacked_j = j_ops.stack_layers([x_bf16_j, x_bf16_j])
    assert not stacked_t._is_view() and stacked_t.storage_offset() == 0
    np.testing.assert_array_equal(_u8_t(stacked_t), _u8_j(stacked_j))
    owned_t = t_ops.own(t_tr)
    owned_j = j_ops.own(j_tr)
    assert not owned_t._is_view() and owned_t.storage_offset() == 0
    np.testing.assert_array_equal(_u8_t(owned_t), _u8_j(owned_j))


def test_orient_2d_kn_square_orientation() -> None:
    """Verify square `[D, D]` weights respect `WEIGHT_FLIPPED_ATTR`."""
    d = 64
    w_raw = (
        torch.arange(d * d, dtype=torch.int32)
        .remainder(120)
        .add(1)
        .to(torch.uint8)
        .reshape(d, d)
        .view(torch.float8_e4m3fn)
    )
    w_fl = _orient_2d_kn(w_raw.clone(), True, "sq", {d}, {d})
    assert torch.equal(w_fl.view(torch.uint8), w_raw.view(torch.uint8))

    w_unfl = _orient_2d_kn(w_raw.clone(), False, "sq", {d}, {d})
    assert torch.equal(
        w_unfl.view(torch.uint8), w_raw.transpose(0, 1).contiguous().view(torch.uint8)
    )

    with pytest.raises(ValueError, match="Ambiguous square weight shape"):
        _orient_2d_kn(w_raw.clone(), None, "sq", {d}, {d})

    # Non-square already-KN (`explicit_flip=None`) returns unchanged; bad shape raises.
    w_rect = _fp8(16, 32)
    assert _orient_2d_kn(w_rect, None, "rect", {16}, {32}) is w_rect
    with pytest.raises(ValueError, match="Unexpected weight shape"):
        _orient_2d_kn(w_rect, None, "rect", {8}, {8})


def test_keep_vllm_layout_attr_disambiguates_square_gdn_projection() -> None:
    """Square 2D projections with `KEEP_VLLM_LAYOUT_ATTR=True` (and unset
    `WEIGHT_FLIPPED_ATTR`, as GDN `in_proj_qkvz` sets) transpose `[N, K] -> [K, N]`."""
    d = 64
    w_nk = (
        torch.arange(d * d, dtype=torch.int32)
        .remainder(120)
        .add(1)
        .to(torch.uint8)
        .reshape(d, d)
        .view(torch.float8_e4m3fn)
    )
    scale = torch.linspace(0.5, 2.0, d, dtype=torch.float32).reshape(d, 1)
    assert not torch.equal(
        w_nk.view(torch.uint8), w_nk.T.contiguous().view(torch.uint8)
    )

    w_decl = HFParamDecl("in_proj_qkvz", "in_proj_qkvz", (d, d), jnp.float8_e4m3fn)
    s_decl = HFParamDecl(
        "in_proj_qkvz_s",
        "in_proj_qkvz_s",
        (d,),
        jnp.float32,
        transform=ParamTransform(scale_for="in_proj_qkvz"),
    )
    mod_alias = VLLMAlias(
        "linear_attn.in_proj_qkvz",
        ("in_proj_qkvz",),
        scale_targets=("in_proj_qkvz_s",),
    )

    # 1. Module alias with `KEEP_VLLM_LAYOUT_ATTR=True` and no `WEIGHT_FLIPPED_ATTR`.
    proj = SimpleNamespace(weight=_param(w_nk.clone()), weight_scale=_param(scale))
    setattr(proj, KEEP_VLLM_LAYOUT_ATTR, True)
    src = VLLMWeightSource.from_layers(
        [SimpleNamespace(linear_attn=SimpleNamespace(in_proj_qkvz=proj))]
    )
    got = src.resolve_alias(
        0, 0, mod_alias, (w_decl,), {"in_proj_qkvz_s": s_decl}, R=1, tp_rank=0
    )
    assert torch.equal(
        got["in_proj_qkvz"].view(torch.uint8),
        w_nk.transpose(0, 1).contiguous().view(torch.uint8),
    )
    assert torch.equal(got["in_proj_qkvz_s"], scale.reshape(d))

    # 2. Direct-tensor alias inherits `KEEP_VLLM_LAYOUT_ATTR=True` from parent.
    direct_alias = VLLMAlias(
        "linear_attn.in_proj_qkvz.weight",
        ("in_proj_qkvz",),
        scale_targets=("in_proj_qkvz_s",),
        scale_source="linear_attn.in_proj_qkvz.weight_scale",
        flipped=True,
    )
    got_direct = src.resolve_alias(
        0, 0, direct_alias, (w_decl,), {"in_proj_qkvz_s": s_decl}, R=1, tp_rank=0
    )
    assert torch.equal(
        got_direct["in_proj_qkvz"].view(torch.uint8),
        w_nk.transpose(0, 1).contiguous().view(torch.uint8),
    )

    # 3. Explicit `WEIGHT_FLIPPED_ATTR=True` beats `KEEP_VLLM_LAYOUT_ATTR`.
    setattr(proj, WEIGHT_FLIPPED_ATTR, True)
    got_flipped = src.resolve_alias(
        0, 0, mod_alias, (w_decl,), {"in_proj_qkvz_s": s_decl}, R=1, tp_rank=0
    )
    assert torch.equal(
        got_flipped["in_proj_qkvz"].view(torch.uint8), w_nk.view(torch.uint8)
    )

    # 4. Neither marker set raises an ambiguity error on square weights.
    plain_proj = SimpleNamespace(
        weight=_param(w_nk.clone()), weight_scale=_param(scale)
    )
    plain_src = VLLMWeightSource.from_layers(
        [SimpleNamespace(linear_attn=SimpleNamespace(in_proj_qkvz=plain_proj))]
    )
    with pytest.raises(ValueError, match="Ambiguous square weight shape"):
        plain_src.resolve_alias(
            0, 0, mod_alias, (w_decl,), {"in_proj_qkvz_s": s_decl}, R=1, tp_rank=0
        )


@pytest.mark.parametrize("q_dtype", [torch.int8, torch.float8_e5m2])
def test_resolve_alias_dequantizes_scaled_non_e4m3_2d_linears(
    q_dtype: torch.dtype,
) -> None:
    """Per-channel scaled `int8` / `float8_e5m2` 2D linears apply `weight_scale`
    before `slice_alias_targets` instead of dropping it, and reject missing or
    blockwise scales."""
    k, n = 8, 12
    raw_vals = torch.linspace(-12.0, 12.0, k * n, dtype=torch.float32).reshape(k, n)
    w_q = raw_vals.to(q_dtype)
    scale = torch.linspace(0.05, 0.35, n, dtype=torch.float32)
    deq_f32 = w_q.float() * scale.reshape(1, n)

    proj = SimpleNamespace(weight=_param(w_q), weight_scale=_param(scale.reshape(n, 1)))
    setattr(proj, WEIGHT_FLIPPED_ATTR, True)
    src = VLLMWeightSource.from_layers([SimpleNamespace(proj=proj)])

    # 1. `bf16` target (e.g. `weight_dtypes={...: "bf16"}`): exact dequantized values.
    decl_bf16 = HFParamDecl("p", "p", (k, n), jnp.bfloat16)
    alias_fp8_flag = VLLMAlias("proj", ("p",), already_fp8=True)
    got_bf16 = src.resolve_alias(0, 0, alias_fp8_flag, (decl_bf16,), {}, R=1, tp_rank=0)
    want_bf16 = deq_f32.to(torch.bfloat16)
    assert torch.equal(got_bf16["p"], want_bf16)
    assert not torch.equal(got_bf16["p"], w_q.to(torch.bfloat16))

    # 2. `already_fp8=False` with FP8 target (e.g. `in_proj_ba` requantized):
    #    requantizes the dequantized float32 values rather than raw quantized codes.
    decl_fp8 = HFParamDecl("p", "p", (k, n), jnp.float8_e4m3fn)
    decl_s = HFParamDecl(
        "p_s", "p_s", (n,), jnp.float32, transform=ParamTransform(scale_for="p")
    )
    alias_requant = VLLMAlias("proj", ("p",), scale_targets=("p_s",), already_fp8=False)
    got_rq = src.resolve_alias(
        0, 0, alias_requant, (decl_fp8,), {"p_s": decl_s}, R=1, tp_rank=0
    )
    want_wq, want_sq = TorchArrayOps().quantize_fp8(deq_f32)
    assert torch.equal(got_rq["p"].view(torch.uint8), want_wq.view(torch.uint8))
    assert torch.equal(got_rq["p_s"], want_sq)

    # 3. `already_fp8=True` with FP8 target rejects non-e4m3 instead of dropping scale.
    alias_e4m3 = VLLMAlias("proj", ("p",), scale_targets=("p_s",), already_fp8=True)
    with pytest.raises(ValueError, match="declared already_fp8=True, got is_fp8=False"):
        src.resolve_alias(
            0, 0, alias_e4m3, (decl_fp8,), {"p_s": decl_s}, R=1, tp_rank=0
        )

    # 4. Missing scale raises.
    proj_no_scale = SimpleNamespace(weight=_param(w_q))
    setattr(proj_no_scale, WEIGHT_FLIPPED_ATTR, True)
    src_no_scale = VLLMWeightSource.from_layers([SimpleNamespace(proj=proj_no_scale)])
    with pytest.raises(ValueError, match="missing weight_scale"):
        src_no_scale.resolve_alias(
            0, 0, alias_fp8_flag, (decl_bf16,), {}, R=1, tp_rank=0
        )

    # 5. Blockwise (non-per-channel) scale raises.
    proj_blk = SimpleNamespace(
        weight=_param(w_q),
        weight_scale=_param(torch.ones((1, 2, 1, n), dtype=torch.float32)),
    )
    setattr(proj_blk, WEIGHT_FLIPPED_ATTR, True)
    src_blk = VLLMWeightSource.from_layers([SimpleNamespace(proj=proj_blk)])
    with pytest.raises(ValueError, match=f"weight_scale for 'proj'.*expected {n}"):
        src_blk.resolve_alias(0, 0, alias_fp8_flag, (decl_bf16,), {}, R=1, tp_rank=0)


def test_find_backbone_wrappers() -> None:
    """Verify `find_backbone` locates `(layers, norm)` across nested vLLM wrappers."""
    inner = SimpleNamespace(layers=[1], norm=object())
    for wrapped in (
        inner,
        SimpleNamespace(model=inner),
        SimpleNamespace(model=SimpleNamespace(model=inner)),
        SimpleNamespace(language_model=SimpleNamespace(model=inner)),
        SimpleNamespace(
            model=SimpleNamespace(language_model=SimpleNamespace(model=inner))
        ),
    ):
        assert find_backbone(wrapped) is inner

    with pytest.raises(ValueError, match="Cannot locate decoder backbone"):
        find_backbone(SimpleNamespace(foo=1))


def test_reshard_layer_experts_ep_to_tp() -> None:
    """Verify `reshard_layer_experts_ep_to_tp` slices exact TP columns per rank
    (gate/up order and scales) and updates MoE flags."""
    g = SynthHybridVLLM.geometry(moe_tp=True, e_slots=0)
    ex_ep = ExecSpec(
        R=2, B=4, T=1, ctx=256, stack_e=False, tiles=TINY_TILES, interpret=True
    )
    g_ep = replace(g, moe_tp=False, e_slots=68)
    er, ir = g_ep.ER(ex_ep.R), g.I // ex_ep.R

    # Build distinct rank-0 and rank-1 primary EP shards so rank-offset, gate/up,
    # and scale slicing are checked against independent reference slices.
    torch.manual_seed(11)
    bb_r0 = _synth_backbone(g_ep, ex_ep)
    torch.manual_seed(29)
    bb_r1 = _synth_backbone(g_ep, ex_ep)
    ex0, ex1 = bb_r0.layers[0].mlp.experts, bb_r1.layers[0].mlp.experts
    w13_all = torch.cat([ex0.w13_weight.data[:er], ex1.w13_weight.data[:er]], dim=0)
    w2_all = torch.cat([ex0.w2_weight.data[:er], ex1.w2_weight.data[:er]], dim=0)
    s13_all = torch.cat(
        [
            ex0.w13_weight_scale.data[:er].reshape(er, 2 * g.I),
            ex1.w13_weight_scale.data[:er].reshape(er, 2 * g.I),
        ],
        dim=0,
    )
    s2_all = torch.cat(
        [
            ex0.w2_weight_scale.data[:er].reshape(er, g.H),
            ex1.w2_weight_scale.data[:er].reshape(er, g.H),
        ],
        dim=0,
    )

    with pytest.raises(ValueError, match="all_gather_fn must be provided"):
        reshard_layer_experts_ep_to_tp(bb_r0.layers[0].mlp, tp_rank=1, g=g, ex=ex_ep)

    for tp_rank, bb in ((0, bb_r0), (1, bb_r1)):
        mlp = bb.layers[0].mlp
        mlp.experts.moe_config = SimpleNamespace(
            use_ep=True,
            is_sequence_parallel=True,
            moe_parallel_config=SimpleNamespace(
                use_ep=True,
                ep_size=2,
                ep_rank=tp_rank,
                tp_size=1,
                tp_rank=0,
                sp_size=2,
                is_sequence_parallel=True,
            ),
        )
        gather_map = {
            (er, g.H, 2 * g.I): w13_all,
            (er, g.I, g.H): w2_all,
            (er, 2 * g.I): s13_all,
            (er, g.H): s2_all,
        }
        reshard_layer_experts_ep_to_tp(
            mlp,
            tp_rank=tp_rank,
            g=g,
            ex=ex_ep,
            all_gather_fn=lambda t, gm=gather_map: gm[tuple(t.shape)],
        )
        g0, u0 = tp_rank * ir, g.I + tp_rank * ir
        want_w13 = torch.cat(
            [w13_all[:, :, g0 : g0 + ir], w13_all[:, :, u0 : u0 + ir]], dim=-1
        )
        want_w2 = w2_all[:, g0 : g0 + ir, :]
        want_s13 = torch.cat(
            [s13_all[:, g0 : g0 + ir], s13_all[:, u0 : u0 + ir]], dim=-1
        ).reshape(g.E, 1, 1, 2 * ir)
        want_s2 = s2_all.reshape(g.E, 1, 1, g.H)

        assert torch.equal(
            mlp.experts.w13_weight.data.view(torch.uint8),
            want_w13.contiguous().view(torch.uint8),
        )
        assert torch.equal(
            mlp.experts.w2_weight.data.view(torch.uint8),
            want_w2.contiguous().view(torch.uint8),
        )
        assert torch.equal(mlp.experts.w13_weight_scale.data, want_s13)
        assert torch.equal(mlp.experts.w2_weight_scale.data, want_s2)
        assert not mlp.experts.w13_weight.data._is_view()
        assert not mlp.experts.w2_weight.data._is_view()
        assert mlp.experts.moe_config.use_ep is False
        assert mlp.experts.moe_config.is_sequence_parallel is True
        assert mlp.experts.moe_config.moe_parallel_config.tp_size == 2
        assert mlp.experts.moe_config.moe_parallel_config.tp_rank == tp_rank
        assert mlp.experts.moe_config.moe_parallel_config.ep_size == 1
        assert mlp.experts.moe_config.moe_parallel_config.ep_rank == 0
        assert mlp.experts.moe_config.moe_parallel_config.sp_size == 2
        assert mlp.experts.moe_config.moe_parallel_config.is_sequence_parallel is True

    # R=1 needs no all_gather_fn.
    ex_r1 = ExecSpec(
        R=1, B=4, T=1, ctx=256, stack_e=False, tiles=TINY_TILES, interpret=True
    )
    g_r1 = replace(g, moe_tp=True, e_slots=0)
    mlp_r1 = _synth_backbone(g_r1, ex_r1).layers[0].mlp
    w13_r1_before = mlp_r1.experts.w13_weight.data.clone()
    reshard_layer_experts_ep_to_tp(mlp_r1, tp_rank=0, g=g_r1, ex=ex_r1)
    assert torch.equal(
        mlp_r1.experts.w13_weight.data.view(torch.uint8),
        w13_r1_before.view(torch.uint8),
    )


def test_apply_tp_moe_flags_clears_ep_ops_fails_fast_and_forwards_prebuild() -> None:
    """`apply_tp_moe_flags` disarms all EP/decode ops, writes required
    `moe_parallel_config` fields directly (failing fast on schema drift), and
    forwards quant-method settings into `prebuild_moe_fn`."""

    class _ParallelCfg:
        """Mimics `FusedMoEParallelConfig`: writable fields + read-only prop."""

        def __init__(self) -> None:
            self.use_ep = True
            self.ep_size = 4
            self.ep_rank = 2
            self.tp_size = 1
            self.tp_rank = 0
            self.sp_size = 2

        @property
        def is_sequence_parallel(self) -> bool:
            return self.sp_size > 1

    class _MoECfg:
        """Mimics vLLM `FusedMoEConfig`: read-only delegating properties."""

        def __init__(self, p_cfg: _ParallelCfg) -> None:
            self.moe_parallel_config = p_cfg
            self.experts_per_token = 8

        @property
        def use_ep(self) -> bool:
            return self.moe_parallel_config.use_ep

        @property
        def is_sequence_parallel(self) -> bool:
            return self.moe_parallel_config.is_sequence_parallel

    class _RunnerModule(torch.nn.Module):
        def __init__(self, qm: Any, p_cfg: Any, activation: Any) -> None:
            super().__init__()
            self.moe_config = _MoECfg(p_cfg)
            self.activation = activation
            self.global_num_experts = 128
            self.local_num_experts = 32
            self._fused_moe_decode_armed = True
            self._quant_method = qm
            self.register_buffer("_experts_start", torch.tensor(64), persistent=False)
            self.register_buffer("_expert_map", torch.arange(128), persistent=False)
            self.expert_mask = torch.ones(128)

    # 1. FP8 quant method with every EP/decode op armed + custom activation/topk dtype.
    qm_fp8 = SimpleNamespace(
        _fused_moe_ep_op=object(),
        _use_adaptive_fused_moe=True,
        _adaptive_fused_moe_op=object(),
        _routing_moe_op=object(),
        _fused_moe_decode_op=object(),
        _fused_moe_decode_qm_static_dispatch=True,
        _tpu_activation_str="silu_bf16",
        _tpu_topk_weights_float32=True,
    )
    runner = _RunnerModule(qm_fp8, _ParallelCfg(), SimpleNamespace(value="silu"))
    calls: list[dict[str, Any]] = []
    apply_tp_moe_flags(runner, prebuild_moe_fn=lambda **kw: calls.append(kw))

    assert runner.moe_config.use_ep is False
    assert runner.moe_config.is_sequence_parallel is True
    assert runner.moe_config.moe_parallel_config.tp_size == 4
    assert runner.moe_config.moe_parallel_config.tp_rank == 2
    assert runner.moe_config.moe_parallel_config.ep_size == 1
    assert runner.moe_config.moe_parallel_config.ep_rank == 0
    assert runner.moe_config.moe_parallel_config.sp_size == 2
    assert runner._experts_start is None
    assert runner._expert_map is None
    assert runner.expert_mask is None
    assert runner.local_num_experts == 128
    assert runner._fused_moe_decode_armed is False
    assert qm_fp8._fused_moe_ep_op is None
    assert qm_fp8._use_adaptive_fused_moe is False
    assert qm_fp8._adaptive_fused_moe_op is None
    assert qm_fp8._routing_moe_op is None
    assert qm_fp8._fused_moe_decode_op is None
    assert qm_fp8._fused_moe_decode_qm_static_dispatch is False
    assert calls == [
        {
            "topk": 8,
            "activation": "silu_bf16",
            "use_ep": False,
            "topk_weights_float32": True,
        }
    ]

    # 2. BF16 unquantized quant method forwards `skip_padded_tokens`/`has_row_info`
    # and falls back to `tgt.activation` when `_tpu_activation_str` is None.
    qm_bf16 = SimpleNamespace(
        _tpu_activation_str=None,
        _tpu_topk_weights_float32=False,
        _skip_padded_tokens=True,
    )
    routed = SimpleNamespace(
        moe_config=_MoECfg(_ParallelCfg()),
        activation=SimpleNamespace(value="swiglu"),
        quant_method=qm_bf16,
    )
    wrapper = SimpleNamespace(routed_experts=routed)
    calls_bf16: list[dict[str, Any]] = []
    apply_tp_moe_flags(wrapper, prebuild_moe_fn=lambda **kw: calls_bf16.append(kw))
    assert calls_bf16 == [
        {
            "topk": 8,
            "activation": "swiglu",
            "use_ep": False,
            "topk_weights_float32": False,
            "skip_padded_tokens": True,
            "has_row_info": True,
        }
    ]

    # 3. Load-bearing `moe_parallel_config` writes fail fast on a frozen object.
    @dataclasses.dataclass(frozen=True)
    class _FrozenPCfg:
        use_ep: bool = True
        ep_size: int = 2
        ep_rank: int = 0
        tp_size: int = 1
        tp_rank: int = 0
        sp_size: int = 1

    frozen_experts = SimpleNamespace(
        moe_config=SimpleNamespace(moe_parallel_config=_FrozenPCfg())
    )
    with pytest.raises((AttributeError, dataclasses.FrozenInstanceError)):
        apply_tp_moe_flags(frozen_experts)

    # 4. Already-TP (`ep_size == 1`), `moe_parallel_config=None`, and both
    # `quant_method` / `_quant_method` set are handled cleanly.
    p_tp = _ParallelCfg()
    p_tp.ep_size, p_tp.tp_size = 1, 2
    qm_dup = SimpleNamespace(_routing_moe_op=object())
    already_tp = SimpleNamespace(
        moe_config=_MoECfg(p_tp), quant_method=qm_dup, _quant_method=qm_dup
    )
    apply_tp_moe_flags(already_tp)
    assert p_tp.tp_size == 2 and qm_dup._routing_moe_op is None
    no_pcfg = SimpleNamespace(moe_config=SimpleNamespace(use_ep=True))
    apply_tp_moe_flags(no_pcfg)
    assert no_pcfg.moe_config.use_ep is False


def test_reshard_layer_experts_rejects_bad_dtypes_and_bf16_scales() -> None:
    """`reshard_layer_experts_ep_to_tp` admits only fp8 (with scales) or bf16
    (without scales), raising `ValueError` for int8, f32, mismatched dtypes,
    or bf16 experts carrying scales."""
    g, ex_ep = _ep_geom(), _exec()
    g_tp = replace(g, moe_tp=True, e_slots=0)
    kw: dict[str, Any] = dict(
        tp_rank=0, g=g_tp, ex=ex_ep, all_gather_fn=lambda t: torch.cat([t, t], dim=0)
    )

    for dt13, dt2, match in (
        (torch.int8, torch.int8, "float8_e4m3fn or bfloat16.*int8"),
        (torch.float32, torch.float32, "float8_e4m3fn or bfloat16.*float32"),
        (torch.float16, torch.float16, "float8_e4m3fn or bfloat16.*float16"),
        (torch.bfloat16, torch.float32, "dtypes differ"),
        (torch.float8_e4m3fn, torch.bfloat16, "dtypes differ"),
    ):
        mlp = _synth_backbone(g, ex_ep).layers[0].mlp
        mlp.experts.w13_weight = _param(mlp.experts.w13_weight.data.float().to(dt13))
        mlp.experts.w2_weight = _param(mlp.experts.w2_weight.data.float().to(dt2))
        with pytest.raises(ValueError, match=match):
            reshard_layer_experts_ep_to_tp(mlp, **kw)

    # bf16 experts that still carry a scale tensor are rejected.
    mlp_bf16_scaled = _synth_backbone(g, ex_ep).layers[0].mlp
    mlp_bf16_scaled.experts.w13_weight = _param(
        mlp_bf16_scaled.experts.w13_weight.data.to(torch.bfloat16)
    )
    mlp_bf16_scaled.experts.w2_weight = _param(
        mlp_bf16_scaled.experts.w2_weight.data.to(torch.bfloat16)
    )
    with pytest.raises(ValueError, match="bfloat16 experts must not carry w13_weight"):
        reshard_layer_experts_ep_to_tp(mlp_bf16_scaled, **kw)

    # `I % 128 != 0`, `I % R != 0`, `(I // R) % 128 != 0`, `tp_rank`, EP shapes,
    # and scale shapes raise before any mutation.
    g_unaligned = replace(g_tp, I=192)
    with pytest.raises(ValueError, match="positive multiple of 128"):
        wc_mod.reshard_experts_ep_to_tp_local(
            _fp8(g.E, g.H, 2 * 192),
            _fp8(g.E, 192, g.H),
            None,
            None,
            0,
            g_unaligned,
            ex_ep,
        )

    ex_r3 = ExecSpec(
        R=3, B=4, T=1, ctx=256, stack_e=False, tiles=TINY_TILES, interpret=True
    )
    with pytest.raises(ValueError, match="must be divisible by R=3"):
        wc_mod.reshard_experts_ep_to_tp_local(
            _fp8(g.E, g.H, 2 * g.I),
            _fp8(g.E, g.I, g.H),
            None,
            None,
            0,
            g_tp,
            ex_r3,
        )

    # `I=1024, R=16` -> `I // R = 64` (fails gmm_v2 128-lane fused-act constraint).
    g_1024 = replace(g_tp, I=1024)
    ex_r16 = ExecSpec(
        R=16, B=4, T=1, ctx=256, stack_e=False, tiles=TINY_TILES, interpret=True
    )
    with pytest.raises(ValueError, match="I // R = 64.*multiple of 128"):
        wc_mod.reshard_experts_ep_to_tp_local(
            _fp8(g.E, g.H, 2 * 1024),
            _fp8(g.E, 1024, g.H),
            None,
            None,
            0,
            g_1024,
            ex_r16,
        )

    for bad_rank in (-1, ex_ep.R):
        with pytest.raises(ValueError, match=f"tp_rank={bad_rank} must be in"):
            wc_mod.reshard_experts_ep_to_tp_local(
                _fp8(g.E, g.H, 2 * g.I),
                _fp8(g.E, g.I, g.H),
                None,
                None,
                bad_rank,
                g_tp,
                ex_ep,
            )

    with pytest.raises(ValueError, match=r"EP w13 has shape"):
        wc_mod.reshard_experts_ep_to_tp_local(
            _fp8(g.E, g.H, 2 * g.I + 128),
            _fp8(g.E, g.I, g.H),
            None,
            None,
            0,
            g_tp,
            ex_ep,
        )
    with pytest.raises(ValueError, match=r"EP w2 has shape"):
        wc_mod.reshard_experts_ep_to_tp_local(
            _fp8(g.E, g.H, 2 * g.I),
            _fp8(g.E, g.I + 128, g.H),
            None,
            None,
            0,
            g_tp,
            ex_ep,
        )
    with pytest.raises(ValueError, match="Expert scale for 's13_all'"):
        wc_mod.reshard_experts_ep_to_tp_local(
            _fp8(g.E, g.H, 2 * g.I),
            _fp8(g.E, g.I, g.H),
            torch.ones((g.E, 1, 2 * g.I + 4), dtype=torch.float32),
            torch.ones((g.E, 1, g.H), dtype=torch.float32),
            0,
            g_tp,
            ex_ep,
        )


def test_reshard_layer_experts_validates_before_all_gather_or_mutation() -> None:
    """`reshard_layer_experts_ep_to_tp` rejects bad `tp_rank`, unaligned `I` /
    `I // R`, and padded/wrong EP shapes before calling `all_gather_fn` or
    mutating `experts`."""
    g_ep, ex_ep = _ep_geom(), _exec()
    g_tp = replace(g_ep, moe_tp=True, e_slots=0)
    er = g_ep.ER(ex_ep.R)
    gather_called = False

    def _forbid_gather(t: torch.Tensor) -> torch.Tensor:
        nonlocal gather_called
        gather_called = True
        return torch.cat([t, t], dim=0)

    def _make_mlp(
        *,
        w13_shape: tuple[int, ...] | None = None,
        w2_shape: tuple[int, ...] | None = None,
    ) -> Any:
        mlp = _synth_backbone(g_ep, ex_ep).layers[0].mlp
        mlp.experts.moe_config = SimpleNamespace(
            use_ep=True,
            moe_parallel_config=SimpleNamespace(
                use_ep=True, ep_size=2, ep_rank=0, tp_size=1, tp_rank=0, sp_size=1
            ),
        )
        if w13_shape is not None:
            mlp.experts.w13_weight = _param(
                torch.zeros(w13_shape, dtype=torch.bfloat16)
            )
            delattr(mlp.experts, "w13_weight_scale")
        if w2_shape is not None:
            mlp.experts.w2_weight = _param(torch.zeros(w2_shape, dtype=torch.bfloat16))
            delattr(mlp.experts, "w2_weight_scale")
        return mlp

    cases: list[tuple[Any, int, Any, ExecSpec, str]] = [
        (_make_mlp(), -1, g_tp, ex_ep, r"tp_rank=-1 must be in"),
        (_make_mlp(), 2, g_tp, ex_ep, r"tp_rank=2 must be in"),
        # Unaligned BF16 `I=192` with 128-lane padded `w13` (`2 * 256` width).
        (
            _make_mlp(w13_shape=(er, g_ep.H, 512), w2_shape=(er, 256, g_ep.H)),
            0,
            replace(g_tp, I=192),
            ex_ep,
            r"positive multiple of 128",
        ),
        # `I=1024, R=16` -> `I // R = 64` fails 128-lane fused-activation GMM.
        (
            _make_mlp(w13_shape=(8, g_ep.H, 2048), w2_shape=(8, 1024, g_ep.H)),
            0,
            replace(g_tp, I=1024),
            ExecSpec(
                R=16, B=4, T=1, ctx=256, stack_e=False, tiles=TINY_TILES, interpret=True
            ),
            r"I // R = 64.*multiple of 128",
        ),
        # Too few experts (`er - 1 < er`).
        (
            _make_mlp(
                w13_shape=(er - 1, g_ep.H, 2 * g_ep.I), w2_shape=(er, g_ep.I, g_ep.H)
            ),
            0,
            g_tp,
            ex_ep,
            rf"EP w13 has shape .* expected \(>={er},",
        ),
        # Wrong `w13` trailing dim (e.g. extra padding columns).
        (
            _make_mlp(
                w13_shape=(er, g_ep.H, 2 * g_ep.I + 256), w2_shape=(er, g_ep.I, g_ep.H)
            ),
            0,
            g_tp,
            ex_ep,
            r"EP w13 has shape",
        ),
        # Wrong `w2` shape.
        (
            _make_mlp(
                w13_shape=(er, g_ep.H, 2 * g_ep.I), w2_shape=(er, g_ep.I, g_ep.H + 16)
            ),
            0,
            g_tp,
            ex_ep,
            r"EP w2 has shape",
        ),
    ]
    for mlp, rank, geom, ex, match in cases:
        w13_before = mlp.experts.w13_weight
        w2_before = mlp.experts.w2_weight
        with pytest.raises(ValueError, match=match):
            reshard_layer_experts_ep_to_tp(
                mlp, tp_rank=rank, g=geom, ex=ex, all_gather_fn=_forbid_gather
            )
        assert not gather_called
        assert mlp.experts.w13_weight is w13_before
        assert mlp.experts.w2_weight is w2_before
        assert mlp.experts.moe_config.use_ep is True


def test_load_vllm_weights_does_not_touch_jax_devices(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`load_vllm_weights` with `tiles=None` never calls `jax.devices()`."""
    g = _ep_geom()
    ex = ExecSpec(R=2, B=4, T=1, ctx=2048, stack_e=False, tiles=None)
    backbone = _synth_backbone(g, ex)
    monkeypatch.setattr(
        jax,
        "devices",
        lambda *_a, **_k: (_ for _ in ()).throw(
            AssertionError("jax.devices() must not be called during load_vllm_weights")
        ),
    )
    packed = load_vllm_weights(SynthHybridVLLM, backbone, ex, g=g, tp_rank=1)
    assert set(packed["plan"].w_names) <= set(packed)


def test_routed_experts_wrapper_and_scale_inv_fallback() -> None:
    """Verify `_walk_attr` reaches `experts.routed_experts` with `*_scale_inv`."""
    g, ex = _ep_geom(), _exec()
    e_cores = mk.default_eplb_cores(g, ex.R)
    backbone = _synth_backbone(g, ex, e_cores=e_cores)
    for layer in backbone.layers:
        inner = layer.mlp.experts
        routed = SimpleNamespace(
            w13_weight=inner.w13_weight,
            w2_weight=inner.w2_weight,
            w13_weight_scale_inv=inner.w13_weight_scale,
            w2_weight_scale_inv=inner.w2_weight_scale,
            _ecopy_cores=inner._ecopy_cores,
        )
        layer.mlp.experts = SimpleNamespace(routed_experts=routed)

    packed = load_vllm_weights(SynthHybridVLLM, backbone, ex, g=g, tp_rank=0)
    for l_idx in range(g.L):
        routed = backbone.layers[l_idx].mlp.experts.routed_experts
        assert packed["e13"][l_idx].data_ptr() == routed.w13_weight.data_ptr()
        assert packed["e2"][l_idx].data_ptr() == routed.w2_weight.data_ptr()
    ecopy_off, ecopy_w = packed["plan"].smalls_layout["ecopy"]
    assert torch.any(packed["smalls"][:, 0, ecopy_off : ecopy_off + ecopy_w] > 0.0)


def _resolve_expert(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    experts = SimpleNamespace(
        w13_weight=weight,
        w2_weight=weight,
        w13_weight_scale_inv=None,
        w13_weight_scale=scale,
    )
    source = VLLMWeightSource.from_layers([experts])
    alias = VLLMAlias(
        "experts.w13_weight", ("e13",), scale_source="experts.w13_weight_scale_inv"
    )
    decl = HFParamDecl(
        "e13",
        "w13",
        (2, 3, 4),
        jnp.float8_e4m3fn,
        transform=ParamTransform(expert_axis=0),
    )
    return source.resolve_alias(0, 0, alias, (decl,), {}, R=1, tp_rank=0)["e13"]


def test_direct_expert_alias_preserves_parameter() -> None:
    weight = _param(_fp8(2, 3, 4))
    assert _resolve_expert(weight, torch.ones(2, 1, 1, 4)) is weight


def test_incomplete_expert_alias_does_not_block_other_aliases() -> None:
    layer = SimpleNamespace(w13_weight=_fp8(2, 3, 4))
    source = VLLMWeightSource.from_layers([layer])
    assert not source.has_layer_alias(0, 0, "experts.w13_weight")
    assert source.has_layer_alias(0, 0, "w13_weight")
    with pytest.raises(ValueError, match="w2_weight") as exc_info:
        get_routed_experts(layer)
    assert not isinstance(exc_info.value, MegakernelLayoutError)


def test_read_layer_ecopy_all_sources_and_protocol() -> None:
    """`VLLMWeightSource.read_layer_ecopy` / `extract_ecopy_layer` cover `_ecopy`,
    `_ecopy_cores`, `ExpertCopyPlacement`, non-copy placements, and non-EPLB."""
    g, ex = _ep_geom(), _exec()
    er, ew = g.ER(ex.R), g.EW(ex.R)
    e_cores = mk.default_eplb_cores(g, ex.R)
    want_l0 = torch.tensor(
        planner.encode_ecopy(g.E, er, ew, g.moe_tp, e_cores[0]), dtype=torch.float32
    )

    class _Manifest:
        def layer_index(self, prefix: str) -> int | None:
            return 0 if prefix == "model.layers.0.mlp.experts" else None

        def has_copies(self) -> bool:
            return True

        def slots(self) -> int:
            return ew

        def global_count(self) -> int:
            return g.E

        def shards(self) -> int:
            return ex.R

        def data(self) -> dict[str, Any]:
            return {"layers": {"0": e_cores[0]}}

        def cores(self, layer_idx: int) -> Any:
            return e_cores[layer_idx]

    # 1. Explicit `_ecopy` tensor buffer.
    ec_buf = torch.arange(g.E, dtype=torch.bfloat16)
    l_buf = SimpleNamespace(mlp=SimpleNamespace(experts=SimpleNamespace(_ecopy=ec_buf)))
    src_buf = VLLMWeightSource.from_layers([l_buf], device=torch.device("cpu"))
    got_buf = src_buf.read_layer_ecopy(0, g, ex)
    assert got_buf is not None and got_buf.dtype == torch.float32
    assert torch.equal(got_buf, ec_buf.float())

    # 2. Explicit `_ecopy_cores`.
    l_cores = SimpleNamespace(
        mlp=SimpleNamespace(experts=SimpleNamespace(_ecopy_cores=e_cores[0]))
    )
    got_cores = VLLMWeightSource.from_layers(
        [l_cores], device=torch.device("cpu")
    ).read_layer_ecopy(0, g, ex)
    assert got_cores is not None and torch.equal(got_cores, want_l0)

    # 3. `ExpertCopyPlacement` manifest (via kwarg and via `_expert_placement`,
    #    including `layer_idx=None` resolved through `layer_index(prefix)`).
    l_man = SimpleNamespace(
        mlp=SimpleNamespace(
            experts=SimpleNamespace(layer_name="model.layers.0.mlp.experts")
        )
    )
    got_man = VLLMWeightSource.from_layers(
        [l_man], device=torch.device("cpu")
    ).read_layer_ecopy(0, g, ex, expert_placement=_Manifest())
    assert got_man is not None and torch.equal(got_man, want_l0)

    l_man.mlp.experts._expert_placement = _Manifest()
    got_none_idx = extract_ecopy_layer(None, l_man, g, ex, torch.device("cpu"))
    assert got_none_idx is not None and torch.equal(got_none_idx, want_l0)

    # 4. A permutation-only placement module (lacking `ExpertCopyPlacement`
    #    methods) cleanly returns `None` instead of raising `AttributeError`,
    #    and a conforming manifest with `has_copies() == False` returns `None`.
    perm_only = SimpleNamespace(layer_index=lambda _p: 0)
    l_plain = SimpleNamespace(mlp=SimpleNamespace(experts=SimpleNamespace()))
    assert (
        VLLMWeightSource.from_layers(
            [l_plain], device=torch.device("cpu")
        ).read_layer_ecopy(0, g, ex, expert_placement=perm_only)
        is None
    )

    class _NoCopiesManifest(_Manifest):
        def has_copies(self) -> bool:
            return False

    assert (
        VLLMWeightSource.from_layers(
            [l_plain], device=torch.device("cpu")
        ).read_layer_ecopy(0, g, ex, expert_placement=_NoCopiesManifest())
        is None
    )

    # 5. Missing experts path or non-EPLB geometry (`moe_tp=True` / `e_slots <= ER`).
    assert extract_ecopy_layer(0, SimpleNamespace(), g, ex, torch.device("cpu")) is None
    assert (
        extract_ecopy_layer(
            0, l_cores, replace(g, moe_tp=True, e_slots=0), ex, torch.device("cpu")
        )
        is None
    )


@pytest.mark.parametrize("shape", [(8,), (1, 2, 4), (2, 4, 1), (2, 2, 4)])
def test_expert_alias_requires_per_channel_scale(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match="per-channel"):
        _resolve_expert(_param(_fp8(2, 3, 4)), torch.ones(shape))


@pytest.mark.parametrize(
    ("weight", "message"),
    [
        (_param(_fp8(3, 3, 4)[1:]), "offset"),
        (_param(_fp8(2, 4, 3).transpose(1, 2)), "contiguous"),
        (_fp8(3, 3, 4)[:2], "owned base buffer"),
        (_fp8(2, 12).view(2, 3, 4), "owned base buffer"),
        (
            torch.randint(1, 120, (3, 3, 4), dtype=torch.uint8)[:2].view(
                torch.float8_e4m3fn
            ),
            "owned base buffer",
        ),
        (_param(_fp8(3, 3, 4)[:2]), "owned base buffer"),
        (torch.ones((3, 3, 4), dtype=torch.bfloat16)[:2], "owned base buffer"),
        (_param(torch.ones((3, 3, 4), dtype=torch.bfloat16)[:2]), "owned base buffer"),
        (_param(torch.ones(2, 3, 4)), "dtype"),
    ],
)
def test_expert_alias_rejects_implicit_copy(weight: torch.Tensor, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _resolve_expert(weight, torch.ones(2, 4))


def test_load_vllm_weights_validation_errors() -> None:
    """Verify scale shape, expert shape, missing alias, and `g=None` behavior."""
    g, ex = _ep_geom(), _exec()

    # 1. Wrong 2D scale length raises ValueError.
    bb_2d = _synth_backbone(g, ex, fused_mlp=False)
    bb_2d.layers[0].linear_attn.out_proj.weight_scale = _param(
        torch.ones((17, 1), dtype=torch.float32)
    )
    with pytest.raises(ValueError, match="weight_scale for 'linear_attn.out_proj'"):
        load_vllm_weights(SynthHybridVLLM, bb_2d, ex, g=g, tp_rank=0)

    # 2. Wrong 3D expert scale shape raises ValueError.
    bb_3d = _synth_backbone(g, ex, fused_mlp=True)
    bb_3d.layers[0].mlp.experts.w13_weight_scale = _param(
        torch.ones((68, 1, 7), dtype=torch.float32)
    )
    with pytest.raises(ValueError, match="scale for 'mlp.experts.w13_weight'"):
        load_vllm_weights(SynthHybridVLLM, bb_3d, ex, g=g, tp_rank=0)

    # 3. Wrong expert EW (unpadded ER=64 when EW=68) raises ValueError on stack_e=False.
    bb_ew = _synth_backbone(g, ex, fused_mlp=True)
    ew_experts = bb_ew.layers[0].mlp.experts
    ew_experts.w13_weight = _param(ew_experts.w13_weight[:64].clone())
    ew_experts.w13_weight_scale = _param(ew_experts.w13_weight_scale[:64].clone())
    with pytest.raises(ValueError, match="Layer 0 weight 'e13' has shape"):
        load_vllm_weights(SynthHybridVLLM, bb_ew, ex, g=g, tp_rank=0)

    # 4. Missing alias lists all attempted vllm_aliases sources.
    bb_miss = _synth_backbone(g, ex, fused_mlp=False)
    delattr(bb_miss.layers[0].mlp, "gate")
    with pytest.raises(
        ValueError,
        match=r"\['mlp\._fused_gate_gu_fp8_weight', 'mlp\.gate\.weight'\]",
    ):
        load_vllm_weights(SynthHybridVLLM, bb_miss, ex, g=g, tp_rank=0)

    # 5. `load_vllm_weights(model_def, backbone, ex)` works without passing `g=`.
    g_default = SynthHybridVLLM.geometry()
    bb_def = _synth_backbone(g_default, ex, fused_mlp=True)
    packed_no_g = load_vllm_weights(SynthHybridVLLM, bb_def, ex, tp_rank=0)
    assert len(packed_no_g["e13"]) == 4

    # 6. `VLLMWeightSource.read_model_param` validates `EmbeddingModule` shards
    # via `slice_alias_targets` and declines a padded `VocabParallelEmbedding`
    # shard by name (`model.embed_tokens.weight`).
    vocab = 64
    emb_geom = ResolvedModuleGeometry(
        EmbeddingModule, "model.embed_tokens", {"vocab": vocab, "H": g_default.H}
    )
    emb_decl = EmbeddingModule("model.embed_tokens").hf_params(g=emb_geom)[0]

    def _embed(rows: int, cols: int) -> SimpleNamespace:
        return SimpleNamespace(
            weight=_param(torch.ones((rows, cols), dtype=torch.bfloat16))
        )

    bb_def.embed_tokens = _embed(vocab // ex.R, g_default.H)
    src_emb = VLLMWeightSource(bb_def, g_default)
    emb_shard = src_emb.read_model_param(emb_decl, R=ex.R, tp_rank=0)
    assert tuple(emb_shard.shape) == (vocab // ex.R, g_default.H)
    bb_def.embed_tokens = _embed(vocab // ex.R + 8, g_default.H)
    with pytest.raises(
        ValueError,
        match=(
            r"Alias 'model\.embed_tokens\.weight' \(already_sharded=True\) "
            r"axis 0 width 40 != expected 32"
        ),
    ):
        src_emb.read_model_param(emb_decl, R=ex.R, tp_rank=0)
    bb_def.embed_tokens = _embed(vocab // ex.R, g_default.H + 8)
    with pytest.raises(
        ValueError,
        match=(
            r"Model parameter 'embed_tokens' shard has shape \(32, 264\), "
            r"expected \(32, 256\)"
        ),
    ):
        src_emb.read_model_param(emb_decl, R=ex.R, tp_rank=0)


def test_load_vllm_weights_non_qwen_synth_hybrid_model() -> None:
    """Verify `load_vllm_weights` loads a non-Qwen `ModelDef` (`att_every=2`)."""
    g, ex = _ep_geom(), _exec()
    backbone = _synth_backbone(g, ex, fused_mlp=True, fused_qkv=True)
    packed = load_vllm_weights(SynthHybridVLLM, backbone, ex, g=g, tp_rank=0)
    assert packed["att_in"].shape[0] == 2
    assert packed["lin_in"].shape[0] == 2
    for l_idx in range(g.L):
        assert (
            packed["e13"][l_idx].data_ptr()
            == backbone.layers[l_idx].mlp.experts.w13_weight.data_ptr()
        )
        assert (
            packed["e2"][l_idx].data_ptr()
            == backbone.layers[l_idx].mlp.experts.w2_weight.data_ptr()
        )


def _to_bf16_experts(experts: Any) -> None:
    """Dequantize fp8 experts in place (as an unquantized checkpoint loads)."""
    for w in ("w13_weight", "w2_weight"):
        s = getattr(experts, f"{w}_scale").data.float()
        deq = (getattr(experts, w).data.float() * s).to(torch.bfloat16)
        setattr(experts, w, _param(deq))
        delattr(experts, f"{w}_scale")


def test_bf16_experts_load_without_scales() -> None:
    """bf16 routed experts load with no scale (same packed weights as their fp8
    source dequantized by the library); fp8 experts still require a scale."""

    base_schedule = SynthHybridVLLM.schedule
    assert base_schedule is not None

    class Bf16Experts(SynthHybridVLLM):
        name = "test_bf16_experts"
        moe = dataclasses.replace(
            SynthHybridVLLM.moe,
            options={
                **SynthHybridVLLM.moe.options,
                "weight_dtypes": {"e13": "bf16", "e2": "bf16"},
            },
        )
        schedule = dataclasses.replace(base_schedule, ffn=moe)

    g, ex = _ep_geom(), _exec()
    torch.manual_seed(0)
    backbone = _synth_backbone(g, ex)
    ref = load_vllm_weights(Bf16Experts, backbone, ex, g=g, tp_rank=1)
    for layer in backbone.layers:
        _to_bf16_experts(layer.mlp.experts)
    got = load_vllm_weights(Bf16Experts, backbone, ex, g=g, tp_rank=1)
    for l_idx in range(g.L):
        assert (
            got["e13"][l_idx].data_ptr()
            == backbone.layers[l_idx].mlp.experts.w13_weight.data_ptr()
        )
        assert (
            got["e2"][l_idx].data_ptr()
            == backbone.layers[l_idx].mlp.experts.w2_weight.data_ptr()
        )
    assert len(got["w_flat"]) == len(ref["w_flat"])
    for a, b in zip(got["w_flat"], ref["w_flat"], strict=True):
        assert a.dtype == b.dtype and a.shape == b.shape
        assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))

    # A wrong-width bf16 fused expert alias raises instead of silently binding.
    bb_bad_w = _synth_backbone(g, ex)
    _to_bf16_experts(bb_bad_w.layers[0].mlp.experts)
    bb_bad_w.layers[0].mlp.experts.w13_weight = _param(
        bb_bad_w.layers[0].mlp.experts.w13_weight.data[:, :, :-2].contiguous()
    )
    with pytest.raises(ValueError, match="width .* != expected"):
        load_vllm_weights(Bf16Experts, bb_bad_w, ex, g=g, tp_rank=1)

    # An fp8 expert weight without its scale is a clear error.
    torch.manual_seed(0)
    bb_fp8 = _synth_backbone(g, ex)
    delattr(bb_fp8.layers[0].mlp.experts, "w13_weight_scale")
    with pytest.raises(ValueError, match="w13_weight.* is missing its scale"):
        load_vllm_weights(SynthHybridVLLM, bb_fp8, ex, g=g, tp_rank=1)


def test_reshard_bf16_experts_ep_to_tp_without_scales() -> None:
    """bf16 experts reshard EP -> TP without scales, matching the dequantized
    fp8 reshard; fp8 experts missing a scale raise."""
    g, ex_ep = _ep_geom(), _exec()
    g_tp = replace(g, moe_tp=True, e_slots=0)
    torch.manual_seed(0)
    fp8_mlp = _synth_backbone(g, ex_ep).layers[0].mlp
    torch.manual_seed(0)
    bf16_mlp = _synth_backbone(g, ex_ep).layers[0].mlp
    _to_bf16_experts(bf16_mlp.experts)

    def gather(t: torch.Tensor) -> torch.Tensor:
        return torch.cat([t, t], dim=0)

    kw: dict[str, Any] = dict(tp_rank=1, g=g_tp, ex=ex_ep, all_gather_fn=gather)
    reshard_layer_experts_ep_to_tp(fp8_mlp, **kw)
    reshard_layer_experts_ep_to_tp(bf16_mlp, **kw)
    ir = g.I // ex_ep.R
    bf16_ex, fp8_ex = bf16_mlp.experts, fp8_mlp.experts
    assert tuple(bf16_ex.w13_weight.shape) == (g.E, g.H, 2 * ir)
    assert tuple(bf16_ex.w2_weight.shape) == (g.E, ir, g.H)
    assert bf16_ex.w13_weight.dtype == torch.bfloat16
    assert not hasattr(bf16_ex, "w13_weight_scale")
    assert not hasattr(bf16_ex, "w2_weight_scale")
    # Same slices as the fp8 path, dequantized.
    for w, s in (("w13_weight", "w13_weight_scale"), ("w2_weight", "w2_weight_scale")):
        sc = getattr(fp8_ex, s).data.float().reshape(g.E, 1, -1)
        deq = (getattr(fp8_ex, w).data.float() * sc).to(torch.bfloat16)
        assert torch.equal(getattr(bf16_ex, w).data, deq)

    torch.manual_seed(0)
    bad = _synth_backbone(g, ex_ep).layers[0].mlp
    delattr(bad.experts, "w2_weight_scale")
    with pytest.raises(ValueError, match="missing w2_weight_scale"):
        reshard_layer_experts_ep_to_tp(bad, **kw)


def test_direct_tensor_scale_source_ignores_parent_weight_scale() -> None:
    """Explicit `alias.scale_source` wins over an unrelated parent `weight_scale`,
    and `from_layers` infers `_dev` from resolved weights."""
    w = _fp8(4, 8)
    s_good = torch.full((1, 8), 2.5, dtype=torch.float32)
    s_wrong = torch.full((1, 8), 99.0, dtype=torch.float32)
    mlp = SimpleNamespace(
        weight=_fp8(4, 8),
        weight_scale=s_wrong,
        _fused_weight=w,
        _fused_scale=s_good,
    )
    source = VLLMWeightSource.from_layers([SimpleNamespace(mlp=mlp)])
    alias = VLLMAlias(
        "mlp._fused_weight",
        ("proj",),
        scale_targets=("proj_s",),
        scale_source="mlp._fused_scale",
        flipped=True,
    )
    w_decl = HFParamDecl("proj", "proj", (4, 8), jnp.float8_e4m3fn)
    s_decl = HFParamDecl(
        "proj_s",
        "proj_s",
        (8,),
        jnp.float32,
        transform=ParamTransform(scale_for="proj"),
    )
    resolved = source.resolve_alias(
        0, 0, alias, (w_decl,), {"proj_s": s_decl}, R=1, tp_rank=0
    )
    assert torch.equal(resolved["proj_s"], s_good.reshape(8))
    assert source._dev == w.device
    assert source.ops.zeros((2,), jnp.float32).device == w.device

    # Without `_fused_scale` (or with `scale_source=None`), a direct-tensor alias
    # must NOT fall back to the parent module's `weight_scale`.
    delattr(mlp, "_fused_scale")
    with pytest.raises(ValueError, match="is missing weight_scale"):
        source.resolve_alias(0, 0, alias, (w_decl,), {"proj_s": s_decl}, R=1, tp_rank=0)
    alias_no_src = VLLMAlias(
        "mlp._fused_weight",
        ("proj",),
        scale_targets=("proj_s",),
        scale_source=None,
        flipped=True,
    )
    with pytest.raises(ValueError, match="is missing weight_scale"):
        source.resolve_alias(
            0, 0, alias_no_src, (w_decl,), {"proj_s": s_decl}, R=1, tp_rank=0
        )

    # For a module (not a direct tensor) with `scale_source=None`, `_read_scale`
    # reads `weight_scale` / `weight_scale_inv` off the projection module.
    alias_mod = VLLMAlias(
        "mlp",
        ("proj",),
        scale_targets=("proj_s",),
        scale_source=None,
        flipped=True,
    )
    setattr(mlp, WEIGHT_FLIPPED_ATTR, True)
    resolved_mod = source.resolve_alias(
        0, 0, alias_mod, (w_decl,), {"proj_s": s_decl}, R=1, tp_rank=0
    )
    assert torch.equal(resolved_mod["proj_s"], s_wrong.reshape(8))

    # Non-tensor attribute without `.weight` tensor raises cleanly.
    bad_src = VLLMWeightSource.from_layers(
        [SimpleNamespace(mlp=SimpleNamespace(bad=SimpleNamespace(weight=None)))]
    )
    with pytest.raises(ValueError, match="expected tensor for 'mlp.bad'"):
        bad_src.resolve_alias(
            0,
            0,
            VLLMAlias("mlp.bad", ("proj",)),
            (w_decl,),
            {},
            R=1,
            tp_rank=0,
        )


def test_reshard_experts_ep_to_tp_local_validates_scales() -> None:
    """`reshard_experts_ep_to_tp_local` rejects mismatched optional scales."""
    g, ex = _ep_geom(), _exec()
    w13 = _fp8(g.E, g.H, 2 * g.I)
    w2 = _fp8(g.E, g.I, g.H)
    s13 = torch.ones((g.E, 1, 2 * g.I), dtype=torch.float32)
    with pytest.raises(ValueError, match="s13_all and s2_all"):
        wc_mod.reshard_experts_ep_to_tp_local(w13, w2, s13, None, 0, g, ex)


def test_read_model_param_skips_non_tensor_candidate() -> None:
    """`read_model_param` skips candidate objects without a tensor `.weight`."""
    norm_w = _param(torch.ones((16,), dtype=torch.bfloat16))
    bb = SimpleNamespace(
        layers=[],
        bad_norm=SimpleNamespace(weight=None),
        norm=SimpleNamespace(weight=norm_w),
    )
    decl = HFParamDecl(
        "final_norm",
        "model.norm.weight",
        (16,),
        jnp.bfloat16,
        vllm_aliases=(VLLMAlias("bad_norm", ("final_norm",)),),
    )
    src = VLLMWeightSource(bb, None)
    got = src.read_model_param(decl, R=1, tp_rank=0)
    assert torch.equal(got, norm_w)

    missing_decl = HFParamDecl(
        "missing_norm", "model.missing.weight", (16,), jnp.bfloat16
    )
    with pytest.raises(ValueError, match="Cannot resolve model parameter"):
        src.read_model_param(missing_decl, R=1, tp_rank=0)


def test_read_model_param_uses_matched_alias_and_hf_name_fallback() -> None:
    """`read_model_param` passes the alias that actually matched (or an
    unsharded `hf_name` alias) to `slice_alias_targets`."""
    vocab, hidden, R = 64, 16, 2
    full_emb = (
        torch.arange(vocab * hidden, dtype=torch.int32)
        .reshape(vocab, hidden)
        .to(torch.bfloat16)
    )
    al_sharded = VLLMAlias(
        "sharded_embed",
        ("embed_tokens",),
        shard_axis=0,
        already_sharded=True,
        already_fp8=False,
    )
    al_unsharded = VLLMAlias(
        "unsharded_embed",
        ("embed_tokens",),
        shard_axis=0,
        already_sharded=False,
        already_fp8=False,
    )

    # 1. Alias 0 is `already_sharded=True` (absent); alias 1 is `already_sharded=False`
    #    (present, full unsharded tensor) -> slices per `tp_rank`.
    decl_sh_first = HFParamDecl(
        "embed_tokens",
        "model.embed_tokens.weight",
        (vocab, hidden),
        jnp.bfloat16,
        transform=ParamTransform(shard_axis=0),
        vllm_aliases=(al_sharded, al_unsharded),
    )
    bb_second = SimpleNamespace(
        layers=[], unsharded_embed=SimpleNamespace(weight=_param(full_emb))
    )
    src_second = VLLMWeightSource(bb_second, None)
    assert torch.equal(
        src_second.read_model_param(decl_sh_first, R=R, tp_rank=0), full_emb[:32]
    )
    assert torch.equal(
        src_second.read_model_param(decl_sh_first, R=R, tp_rank=1), full_emb[32:]
    )

    # 2. Alias 0 is `already_sharded=False` (absent); alias 1 is `already_sharded=True`
    #    (present, already-sharded tensor) -> returns shard without double-slicing.
    decl_unsh_first = HFParamDecl(
        "embed_tokens",
        "model.embed_tokens.weight",
        (vocab, hidden),
        jnp.bfloat16,
        transform=ParamTransform(shard_axis=0),
        vllm_aliases=(al_unsharded, al_sharded),
    )
    rank1_shard = full_emb[32:].clone()
    bb_sh_second = SimpleNamespace(
        layers=[], sharded_embed=SimpleNamespace(weight=_param(rank1_shard))
    )
    got_sh_second = VLLMWeightSource(bb_sh_second, None).read_model_param(
        decl_unsh_first, R=R, tp_rank=1
    )
    assert torch.equal(got_sh_second, rank1_shard)

    # 3. `decl.hf_name` fallback uses an unsharded alias even when alias 0 was
    #    `already_sharded=True` (and also when `vllm_aliases` is empty).
    bb_hf = SimpleNamespace(
        layers=[], embed_tokens=SimpleNamespace(weight=_param(full_emb))
    )
    src_hf = VLLMWeightSource(bb_hf, None)
    assert torch.equal(
        src_hf.read_model_param(decl_sh_first, R=R, tp_rank=1), full_emb[32:]
    )
    decl_no_aliases = HFParamDecl(
        "embed_tokens",
        "model.embed_tokens.weight",
        (vocab, hidden),
        jnp.bfloat16,
        transform=ParamTransform(shard_axis=0),
    )
    assert torch.equal(
        src_hf.read_model_param(decl_no_aliases, R=R, tp_rank=1), full_emb[32:]
    )


def test_weight_source_and_collector_have_no_vllm_imports() -> None:
    """Verify `weight_collector` and `weight_source` are framework-portable.

    Neither may import from `vllm` or `vllm_torchtpu` outside
    `vllm_torchtpu.megakernel.{core,adapter}`, so they can be extracted into a
    standalone library alongside `megakernel`.
    """
    allowed_prefixes = (
        "vllm_torchtpu.megakernel.core",
        "vllm_torchtpu.megakernel.adapter",
    )
    for mod in (wc_mod, ws_mod):
        path = Path(mod.__file__)
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    name = alias.name
                    if name.startswith("vllm"):
                        assert name.startswith(allowed_prefixes), (
                            f"{path.name} has disallowed import {name!r}"
                        )
            elif isinstance(node, ast.ImportFrom):
                mod_name = node.module or ""
                if node.level == 0:
                    if mod_name.startswith("vllm"):
                        assert mod_name.startswith(allowed_prefixes), (
                            f"{path.name} has disallowed from-import {mod_name!r}"
                        )
                elif node.level == 2:
                    if mod_name:
                        assert mod_name.split(".")[0] in ("core", "adapter"), (
                            f"{path.name} has disallowed relative import ..{mod_name}"
                        )
                    else:
                        for alias in node.names:
                            assert alias.name in ("core", "adapter"), (
                                f"{path.name} has disallowed relative import "
                                f"from .. import {alias.name}"
                            )
                elif node.level > 2:
                    raise AssertionError(
                        f"{path.name} has relative import escaping megakernel: "
                        f"{'.' * node.level}{mod_name}"
                    )
