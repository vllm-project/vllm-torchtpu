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
"""AST, behavioral, barrier-order, and TPU7x MLIR tests for Brief #46 Whale B:
Standalone ERGO_PREFILL_ULYSSES_QKV_FSDP_OVERLAP=1 across all non-SharedFSDP
SP MoE branches (including Half-Cube EP=8 + TP=8 Shared).
"""

from __future__ import annotations

import ast
import os
import re
from types import SimpleNamespace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import export as jax_export
from jax.sharding import Mesh, PartitionSpec as P

from vllm_torchtpu.kernels.collectives import ulysses_fsdp_attn

MODEL_PATH = os.path.abspath(
    os.path.join(
        os.path.dirname(__file__),
        "..",
        "..",
        "src",
        "vllm_torchtpu",
        "models",
        "ergo",
        "model.py",
    )
)


def _load_ergo_moe_ast():
    with open(MODEL_PATH, encoding="utf-8") as f:
        src = f.read()
    tree = ast.parse(src)
    ergo_moe = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "ErgoMoE"
    )
    init_fn = next(
        n for n in ergo_moe.body if isinstance(n, ast.FunctionDef) and n.name == "__init__"
    )
    fwd_sp = next(
        n for n in ergo_moe.body if isinstance(n, ast.FunctionDef) and n.name == "forward_sp"
    )
    return src, ergo_moe, init_fn, fwd_sp


def test_brief46_whale_b_ast_and_barrier_invariants():
    """Verify prebuild registration, all 6 SP branches, and Barrier 2.5/3 placement."""
    src, _, init_fn, fwd_sp = _load_ergo_moe_ast()
    init_src = ast.get_source_segment(src, init_fn) or ""
    fwd_src = ast.get_source_segment(src, fwd_sp) or ""

    # 1. ErgoMoE.__init__ prebuilds barrier pair/quad + return_early_gate kernels
    #    for standalone QKV_FSDP_OVERLAP across both R2 and Half-Cube EP=8.
    assert "_has_wqkv_overlap" in init_src
    assert "if _has_wqkv_overlap:" in init_src
    assert "prebuild_sp_opt_barrier_pair()" in init_src
    assert "prebuild_sp_opt_barrier_quad()" in init_src
    assert "((False, False), (True, True), (True, False))" in init_src
    assert "else ((False, False), (True, False))" in init_src

    # 2. All 5 SP MoE _fused_expert_output calls forward hidden_scale, halfcube_ep8,
    #    and return_early_gate cleanly.
    calls = [
        n
        for n in ast.walk(fwd_sp)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id == "_fused_expert_output"
    ]
    assert len(calls) == 5, f"Expected 5 SP _fused_expert_output calls, got {len(calls)}"
    for c in calls:
        kw = {k.arg: ast.unparse(k.value) for k in c.keywords}
        assert kw.get("hidden_scale") == "None", f"L{c.lineno} unexpected hidden_scale={kw.get('hidden_scale')}"
        assert kw.get("halfcube_ep8") == "use_halfcube_ep8", f"L{c.lineno} missing halfcube_ep8"
        assert kw.get("return_early_gate") in ("True", "do_prefetch_wqkv"), (
            f"L{c.lineno} missing return_early_gate"
        )

    # 3. _prefetch_next_wqkv called across all 5 overlap paths.
    pf_calls = [
        n
        for n in ast.walk(fwd_sp)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id == "_prefetch_next_wqkv"
    ]
    assert len(pf_calls) == 5, f"Expected 5 _prefetch_next_wqkv calls, got {len(pf_calls)}"

    # 4. Barrier 2.5 anchors BOTH (w_nq, s_nq) + overlap_out strictly before _reduce_shared
    #    on both _sp_overlap_shared_gather branches, and Barrier 3 quad joins all SP branches.
    assert fwd_src.count("w_nq, s_nq, overlap_out, _ = sp_optimization_barrier_quad(") == 2
    assert fwd_src.count("sp_optimization_barrier_quad(") == 9
    assert "if not use_fsdp_overlap and shared_sp_rep is None and not self._pack_tp_ar:" not in fwd_src


class _FakeTensor:
    def __init__(self, tag: str, shape: tuple[int, ...] = (1600, 8192), dtype: str = "bf16"):
        self.tag = tag
        self.shape = shape
        self.dtype = dtype

    def to(self, dtype: str) -> "_FakeTensor":
        return _FakeTensor(self.tag, self.shape, dtype)

    def float(self) -> "_FakeTensor":
        return _FakeTensor(self.tag, self.shape, "f32")

    def contiguous(self) -> "_FakeTensor":
        return self

    def narrow(self, dim: int, start: int, length: int) -> "_FakeTensor":
        sh = list(self.shape)
        sh[dim] = length
        return _FakeTensor(self.tag, tuple(sh), self.dtype)

    def __getitem__(self, item: Any) -> "_FakeTensor":
        return _FakeTensor(f"{self.tag}[slice]", self.shape, self.dtype)


def _compile_forward_sp_harness(events: list[tuple[Any, ...]]):
    """Compile ErgoMoE.forward_sp from model.py AST with pure-Python mocks."""
    _, _, _, fwd_sp = _load_ergo_moe_ast()
    mod = ast.Module(body=[fwd_sp], type_ignores=[])
    ast.fix_missing_locations(mod)

    class _FakeTorch:
        bfloat16 = "bf16"
        float32 = "f32"
        Tensor = _FakeTensor

        class compiler:
            @staticmethod
            def is_compiling() -> bool:
                return False

        @staticmethod
        def cat(tensors, dim=-1):
            events.append(("cat", tuple(t.tag for t in tensors), dim))
            return _FakeTensor("cat(" + "+".join(t.tag for t in tensors) + ")", tensors[0].shape, tensors[0].dtype)

        @staticmethod
        def zeros_like(t):
            return _FakeTensor("zeros", t.shape, t.dtype)

        @staticmethod
        def where(m, a, b):
            return b

    def _fused_expert_output(
        experts,
        routed_in,
        weights_full,
        ids_full,
        norm_scale,
        eps,
        *,
        skip_padded_tokens=False,
        ep_num_replicas=1,
        ep_size=1,
        overlap_tensor=None,
        hidden_scale=None,
        split_output_halves=False,
        return_early_gate=False,
        halfcube_ep8=False,
        return_sorted=False,
    ):
        events.append((
            "fused_expert_output",
            {
                "overlap_tag": overlap_tensor.tag if overlap_tensor is not None else None,
                "split": split_output_halves,
                "return_early_gate": return_early_gate,
                "halfcube_ep8": halfcube_ep8,
                "has_hidden_scale": hidden_scale is not None,
            },
        ))
        ag_gate = _FakeTensor("ag_gate", (1,), "i32")
        ov_out = (
            _FakeTensor(f"post_gmm2({overlap_tensor.tag})", overlap_tensor.shape, overlap_tensor.dtype)
            if overlap_tensor is not None
            else None
        )
        if split_output_halves:
            h0 = _FakeTensor("routed_h0", (12800, 4096), "bf16")
            h1 = _FakeTensor("routed_h1", (12800, 4096), "bf16")
            if overlap_tensor is not None:
                if return_early_gate:
                    return h0, h1, ag_gate, ov_out
                return h0, h1, ov_out
            return h0, h1
        rf = _FakeTensor("routed_full", (12800, 8192), "bf16")
        if overlap_tensor is not None:
            if return_early_gate:
                return rf, ag_gate, ov_out
            return rf, ov_out
        return rf

    def _retain_params_on_gate(gate, params):
        events.append(("retain_params_on_gate", tuple(p.tag for p in params)))
        return _FakeTensor(f"retained({gate.tag})", gate.shape, gate.dtype)

    def _retain_linear_params(t, lin):
        events.append(("retain_linear_params", lin.tag))
        return t

    def sp_optimization_barrier_pair(a, b):
        events.append(("barrier_pair", a.tag, b.tag))
        return a, b

    def sp_optimization_barrier_quad(a, b, c, d):
        events.append(("barrier_quad", a.tag, b.tag, c.tag, d.tag))
        return a, b, c, d

    def _sp_reduce_scatter(t, hierrs, **kwargs):
        events.append(("sp_reduce_scatter", t.tag, kwargs))
        return _FakeTensor(f"rs({t.tag})", (1600, t.shape[-1]), t.dtype)

    def _sp_all_gather(t, num_tokens, hierag):
        events.append(("sp_all_gather", t.tag))
        return _FakeTensor(f"ag({t.tag})", (num_tokens, t.shape[-1]), t.dtype)

    class _FakeDSP:
        @staticmethod
        def slice_token_shard(t, num_tokens, tp_rank_buf, tp_size):
            events.append(("slice_token_shard", t.tag))
            return _FakeTensor(f"slice({t.tag})", (num_tokens // tp_size, t.shape[-1]), t.dtype)

        @staticmethod
        def all_gather_tokens(t, num_tokens):
            return _FakeTensor(f"ag_tok({t.tag})", (num_tokens, t.shape[-1]), t.dtype)

    ns: dict[str, Any] = {
        "torch": _FakeTorch,
        "cast": lambda _typ, val: val,
        "Any": Any,
        "nn": SimpleNamespace(Module=object),
        "shape_variants": SimpleNamespace(can_branch_on_token_count=lambda: True),
        "token_padding": SimpleNamespace(
            _padding_state=None,
            zero_routing_weights_for_padding=lambda ids, w, is_local_tensor=True: (ids, w),
        ),
        "dense_sequence_parallel": _FakeDSP,
        "fp8_linear_op": SimpleNamespace(
            quantize_fp8_activations=lambda x: (_FakeTensor("xq", x.shape, "u8"), _FakeTensor("xs", (x.shape[0], 1), "f32")),
            dequantize_fp8_activations=lambda xq, xs: _FakeTensor("x_full_deq", xq.shape, "bf16"),
        ),
        "_fused_expert_output": _fused_expert_output,
        "_retain_params_on_gate": _retain_params_on_gate,
        "_retain_linear_params": _retain_linear_params,
        "_is_fsdp_fp8_linear_loaded_ok": lambda lin: True,
        "sp_optimization_barrier_pair": sp_optimization_barrier_pair,
        "sp_optimization_barrier_quad": sp_optimization_barrier_quad,
        "_sp_reduce_scatter": _sp_reduce_scatter,
        "_sp_all_gather": _sp_all_gather,
        "tensor_model_parallel_reduce_scatter": lambda t, dim: _FakeTensor(f"tp_rs({t.tag})", (1600, t.shape[-1]), t.dtype),
    }
    exec(compile(mod, MODEL_PATH, "exec"), ns)
    return ns["forward_sp"]


@pytest.mark.parametrize("use_sc_col_split", [True, False])
@pytest.mark.parametrize("overlap_shared_gather", [True, False])
@pytest.mark.parametrize("do_prefetch_wqkv", [True, False])
@pytest.mark.parametrize("use_halfcube_ep8", [True, False])
@pytest.mark.parametrize("pack_tp_ar", [True, False])
def test_brief46_whale_b_behavioral_all_branches(
    use_sc_col_split: bool,
    overlap_shared_gather: bool,
    do_prefetch_wqkv: bool,
    use_halfcube_ep8: bool,
    pack_tp_ar: bool,
):
    """Execute ErgoMoE.forward_sp across every standalone SP MoE branch."""
    events: list[tuple[Any, ...]] = []
    forward_sp = _compile_forward_sp_harness(events)

    class _FakeHalfCubeMoE:
        armed = True

        @staticmethod
        def is_eligible(x_sp):
            return True

        @staticmethod
        def is_dequant_eligible(xq, xs):
            return True

        @staticmethod
        def all_gather_dequant(xq, xs):
            events.append(("hc8_ag_dequant", xq.tag))
            return _FakeTensor("hc8_xq_full", (12800, 8192), "u8"), _FakeTensor("hc8_x_full", (12800, 8192), "bf16")

        @staticmethod
        def all_gather_bf16(x_sp):
            return _FakeTensor("hc8_x_full", (12800, 8192), "bf16")

        @staticmethod
        def all_gather_meta(meta):
            return _FakeTensor("hc8_meta", (12800, 17), "f32")

        @staticmethod
        def reduce_scatter(t):
            events.append(("hc8_rs", t.tag))
            return _FakeTensor(f"hc8_rs({t.tag})", (1600, t.shape[-1]), t.dtype)

    class _FakeWqkvFSDP:
        overlap_armed = True

        @staticmethod
        def ag_weights(gate, w, s):
            events.append(("wqkv_ag_weights", gate.tag, w.tag, s.tag))
            return _FakeTensor("w_nq", (8192, 10240), "u8"), _FakeTensor("s_nq", (10240,), "f32")

    moe = SimpleNamespace(
        _sp_replicated_shared=False,
        shared_up_rep=None,
        shared_down_rep=None,
        _sp_halfcube_tp8_shared=use_halfcube_ep8,
        shared_up_hc8=object() if use_halfcube_ep8 else None,
        shared_down_hc8=object() if use_halfcube_ep8 else None,
        _sp_halfcube_moe=_FakeHalfCubeMoE() if use_halfcube_ep8 else None,
        _sp_shared_fsdp=None,
        _sp_shared_fsdp_overlap=False,
        _sp_ulysses_qkv_fsdp=_FakeWqkvFSDP() if do_prefetch_wqkv else None,
        _sp_fp8_moe_ag=True,
        _sp_hierag_tc=SimpleNamespace(armed=False),
        _sp_hierrs_tc=SimpleNamespace(armed=True),
        _sp_async_scale_ag=False,
        _sp_fp8_gmm1_lhs=False,
        _sp_ragged_gather_fp8_v3=False,
        _sp_hierag_fused_dequant=True,
        _sp_sc_col_split=use_sc_col_split,
        _sp_overlap_shared_gather=overlap_shared_gather,
        _sp_shared_async_rs_mode="off",
        _ep_direct_write_combine=None,
        use_ep=True,
        use_fused_expert_norm=True,
        use_bf16_combine=True,
        ep_num_replicas=2,
        ep_size=16,
        tp_size=16,
        skip_padded_tokens=True,
        _pack_tp_ar=pack_tp_ar,
        eps=1e-6,
        experts=object(),
        expert_output_norm=SimpleNamespace(scale=_FakeTensor("expert_norm_s", (8192,), "f32")),
        shared_expert_output_norm=SimpleNamespace(scale=_FakeTensor("shared_out_norm_s", (8192,), "f32")),
        route=lambda x: (_FakeTensor("w_sp", (1600, 8), "f32"), _FakeTensor("ids_sp", (1600, 8), "i32")),
        _can_use_shared_fsdp=lambda x: False,
        _can_use_prequant_shared_up_hc8=lambda n: False,
        _can_use_prequant_shared_up=lambda n: False,
        _record_expert_hist=lambda w, i: None,
        _shared_expert_hc8=lambda x: (
            events.append(("shared_expert_hc8", x.tag)) or _FakeTensor("shared_partial_hc8", (12800, 8192), "bf16")
        ),
        _shared_expert=lambda x: (
            events.append(("shared_expert", x.tag)) or _FakeTensor("shared_partial", (25600, 8192), "bf16")
        ),
    )

    next_wqkv_linear = (
        SimpleNamespace(
            weight=_FakeTensor("L+1.wqkv.weight", (8192, 768), "f8"),
            weight_scale=_FakeTensor("L+1.wqkv.scale", (768,), "f32"),
        )
        if do_prefetch_wqkv
        else None
    )
    post_ffn_norm = SimpleNamespace(weight=_FakeTensor("L.post_ffn_norm.w", (8192,), "f32"))
    post_ffn_residual = SimpleNamespace(
        branch_coefficient=_FakeTensor("L.post_ffn_res.branch", (1,), "f32"),
        residual_coefficient=_FakeTensor("L.post_ffn_res.resid", (1,), "f32"),
    )
    next_norm = SimpleNamespace(weight=_FakeTensor("L+1.input_norm.w", (8192,), "f32"))

    out = forward_sp(
        moe,
        _FakeTensor("x_sp", (1600, 8192), "bf16"),
        25600,
        _FakeTensor("tp_rank", (1,), "i32"),
        prequant_x=(_FakeTensor("x_q_sp", (1600, 8192), "u8"), _FakeTensor("x_s_sp", (1600, 1), "f32")),
        next_wqkv_linear=next_wqkv_linear,
        post_ffn_norm=post_ffn_norm if do_prefetch_wqkv else None,
        post_ffn_residual=post_ffn_residual if do_prefetch_wqkv else None,
        next_norm=next_norm if do_prefetch_wqkv else None,
    )

    if do_prefetch_wqkv:
        assert len(out) == 3
        routed_sp, shared_sp, prefetched = out
        assert prefetched is not None
        assert prefetched[0].tag == "w_nq" and prefetched[1].tag == "s_nq"

        # 1. Exact 5 post-FFN params retained in decode order BEFORE wqkv.ag_weights.
        ret_idx = next(i for i, e in enumerate(events) if e[0] == "retain_params_on_gate")
        ag_idx = next(i for i, e in enumerate(events) if e[0] == "wqkv_ag_weights")
        assert events[ret_idx][1] == (
            "shared_out_norm_s",
            "L.post_ffn_norm.w",
            "L.post_ffn_res.branch",
            "L.post_ffn_res.resid",
            "L+1.input_norm.w",
        )
        assert ret_idx < ag_idx

        # 2. _fused_expert_output received return_early_gate=True and non-None overlap_tensor.
        moe_idx = next(i for i, e in enumerate(events) if e[0] == "fused_expert_output")
        moe_kw = events[moe_idx][1]
        assert moe_kw["return_early_gate"] is True
        assert moe_kw["halfcube_ep8"] is use_halfcube_ep8
        assert moe_kw["overlap_tag"] is not None
        assert moe_idx < ret_idx

        # 3. Verify strict ICI-conflict-free barrier ordering:
        #    - When overlap_shared_gather & pack_tp_ar:
        #      wqkv_ag_weights < Barrier 2.5 quad(w_nq, s_nq, overlap_out, ag_gate)
        #      < shared_RS < Barrier 3 quad < routed_RS!
        #    - Otherwise: shared_sp is produced BEFORE fused_expert_output (anchored via
        #      overlap_tensor=shared_sp), then wqkv_ag_weights < Barrier 3 quad < routed_RS!
        quad_indices = [i for i, e in enumerate(events) if e[0] == "barrier_quad"]
        rs_op = "hc8_rs" if use_halfcube_ep8 else "sp_reduce_scatter"
        rs_indices = [i for i, e in enumerate(events) if e[0] == rs_op]
        if pack_tp_ar and overlap_shared_gather:
            assert len(quad_indices) == 2
            b25, b3 = quad_indices
            assert events[b25][1:3] == ("w_nq", "s_nq")
            shared_rs_idx = rs_indices[0]
            routed_rs_idx = rs_indices[1]
            assert ag_idx < b25 < shared_rs_idx < b3 < routed_rs_idx
        else:
            assert len(quad_indices) == 1
            b3 = quad_indices[0]
            if pack_tp_ar:
                shared_rs_idx = rs_indices[0]
                routed_rs_idx = rs_indices[1]
                assert shared_rs_idx < moe_idx < ag_idx < b3 < routed_rs_idx
            else:
                routed_rs_idx = rs_indices[0]
                assert moe_idx < ag_idx < b3 < routed_rs_idx
    else:
        assert len(out) == 2
        assert not any(e[0] == "wqkv_ag_weights" for e in events)
        assert not any(e[0] == "barrier_quad" for e in events)
        moe_kw = next(e[1] for e in events if e[0] == "fused_expert_output")
        assert moe_kw["return_early_gate"] is False
        assert moe_kw["halfcube_ep8"] is use_halfcube_ep8


def test_brief46_wqkv_fsdp_s32_tpu7x_zero_scf_for():
    """Confirm ulysses_wqkv_fsdp_ag(use_s32=True) + compute_prequant has scf.for=0 on TPU7x."""
    devs = jax.devices()
    if len(devs) < 16:
        pytest.skip(f"Need 16 JAX devices, got {len(devs)}")
    mesh = Mesh(np.array(devs[:16]), ("ep",))
    local_ag = ulysses_fsdp_attn.make_ulysses_wqkv_fsdp_ag(
        "ep", q_per_rank=512, kv_per_rank=128, use_s32=True
    )

    def _fn(g, w, s, flag, xq, xs):
        def _body(g_l, w_l, s_l, fl_l, xq_l, xs_l):
            wf, sf = local_ag(g_l, w_l, s_l, fl_l)
            return ulysses_fsdp_attn.ulysses_wqkv_compute_prequant(xq_l, xs_l, wf, sf)

        return jax.shard_map(
            _body,
            mesh=mesh,
            in_specs=(P("ep"), P("ep", None), P("ep"), P("ep"), P("ep", None), P("ep", None)),
            out_specs=P("ep", None),
            check_vma=False,
        )(g, w, s, flag, xq, xs)

    exp = jax_export.export(jax.jit(_fn), platforms=("tpu",))(
        jax.ShapeDtypeStruct((16,), jnp.int32),
        jax.ShapeDtypeStruct((16 * 8192, 768), jnp.float8_e4m3fn),
        jax.ShapeDtypeStruct((16 * 768,), jnp.float32),
        jax.ShapeDtypeStruct((16,), jnp.int32),
        jax.ShapeDtypeStruct((25600, 8192), jnp.uint8),
        jax.ShapeDtypeStruct((25600, 1), jnp.float32),
    )
    mlir = exp.mlir_module()
    assert "stablehlo.partition_id" not in mlir
    assert "scf.for" not in mlir
    assert mlir.count("stablehlo.all_gather") == 1
    assert mlir.count("stablehlo.optimization_barrier") >= 2
    assert tuple(exp.out_avals[0].shape) == (25600, 10240)
    assert exp.out_avals[0].dtype == jnp.bfloat16


def _validate_adapter_fused_moe_flags(
    *,
    return_sorted: bool = False,
    return_early_gate: bool = False,
    return_rows: bool = False,
    split_output_halves: bool = False,
    has_hidden_scale: bool = False,
    has_overlap_tensor: bool = False,
    has_prequant_x: bool = False,
    **_ignored,
) -> str:
    """Exact mirror of layers/adapter/fused_moe.py:319-377 validation."""
    if return_sorted:
        if (
            has_overlap_tensor
            or has_hidden_scale
            or split_output_halves
            or return_early_gate
        ):
            raise ValueError(
                "return_sorted=True cannot be combined with overlap_tensor, hidden_scale, split_output_halves, or return_early_gate"
            )
        return "fused_moe_func_sorted"
    if return_early_gate:
        if return_rows or not has_overlap_tensor:
            raise ValueError(
                "return_early_gate=True requires has_overlap_tensor=True and return_rows=False"
            )
        return "fused_moe_func_dual_overlap"
    if split_output_halves:
        if return_rows or (has_hidden_scale and has_overlap_tensor):
            raise ValueError(
                "split_output_halves=True cannot be combined with return_rows or both hidden_scale and overlap_tensor"
            )
        return "fused_moe_func_split"
    if has_prequant_x:
        if (
            has_overlap_tensor
            or has_hidden_scale
            or split_output_halves
            or return_early_gate
            or return_rows
        ):
            raise ValueError(
                "has_prequant_x=True cannot be combined with overlap_tensor, hidden_scale, split_output_halves, return_early_gate, or return_rows"
            )
        return "fused_moe_func_prequant_x"
    return "fused_moe_func"


def test_ergo_moe_halfcube_prebuild_loop_skips_illegal_adapter_combo():
    """Verify every prebuild_fused_moe_kernel call in ErgoMoE.__init__ passes adapter validation.

    Regression test ensuring prebuild never emits the illegal adapter combination
    (_hs=True, _sp=True, _ov=True, _eg=False) that raises ValueError in
    layers/adapter/fused_moe.py.
    """
    from pathlib import Path

    model_py = (
        Path(__file__).resolve().parents[2]
        / "src/vllm_torchtpu/models/ergo/model.py"
    )
    src = model_py.read_text(encoding="utf-8")
    tree = ast.parse(src)
    # Locate the `if self._sp_halfcube_moe is not None:` prebuild block inside ErgoMoE.__init__
    ergo_moe = next(
        n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == "ErgoMoE"
    )
    init_fn = next(
        n for n in ergo_moe.body if isinstance(n, ast.FunctionDef) and n.name == "__init__"
    )
    hc_if = None
    for n in ast.walk(init_fn):
        if isinstance(n, ast.If) and "self._sp_halfcube_moe is not None" in ast.unparse(n.test):
            hc_if = n
            break
    assert hc_if is not None, "Half-Cube prebuild block missing in ErgoMoE.__init__"

    # Execute the actual AST of the Half-Cube prebuild block under overlap & decoupled modes
    block_code = compile(ast.Module(body=[hc_if], type_ignores=[]), str(model_py), "exec")
    for wqkv_ov, decoupled in [(False, False), (True, False), (False, True), (True, True)]:
        recorded: list[dict] = []

        def _fake_prebuild(**kwargs):
            _validate_adapter_fused_moe_flags(**kwargs)
            recorded.append(kwargs)

        ns = {
            "self": SimpleNamespace(
                _sp_halfcube_moe=object(),
                _sp_sc_col_split=decoupled,
                _sp_sc_col_split_decoupled=decoupled,
                _pack_tp_ar=decoupled,
                _sp_overlap_shared_gather=decoupled,
                top_k=8,
                use_ep=True,
                skip_padded_tokens=True,
                eps=1e-6,
                ep_num_replicas=2,
                ep_size=16,
            ),
            "_has_wqkv_overlap": wqkv_ov,
            "prebuild_sp_opt_barrier_pair": lambda: None,
            "prebuild_sp_opt_barrier_quad": lambda: None,
            "prebuild_sc_rgr_half_op": lambda **_kw: None,
            "prebuild_fused_moe_kernel": _fake_prebuild,
        }
        exec(block_code, ns)
        # Must prebuild (True, False) for (_hs=False, _sp=False) (final-layer fallback)
        assert any(
            k.get("has_overlap_tensor") is True
            and k.get("return_early_gate") is False
            and k.get("has_hidden_scale") is False
            and k.get("split_output_halves") is False
            and k.get("halfcube_ep8") is True
            for k in recorded
        )
        # Must NOT emit the illegal (_sp=True, _hs=True, _ov=True, _eg=False) tuple
        assert not any(
            k.get("split_output_halves") is True
            and k.get("has_hidden_scale") is True
            and k.get("has_overlap_tensor") is True
            and k.get("return_early_gate") is False
            for k in recorded
        )
        expected = (6 if wqkv_ov else 4) + (1 if decoupled else 0)
        assert len(recorded) == expected

    # Also statically audit EVERY direct prebuild_fused_moe_kernel(...) call in ErgoMoE.__init__
    direct_calls = 0
    for n in ast.walk(init_fn):
        if (
            isinstance(n, ast.Call)
            and isinstance(n.func, ast.Name)
            and n.func.id == "prebuild_fused_moe_kernel"
        ):
            kw_vals = {}
            all_const = True
            for kw in n.keywords:
                if isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, bool):
                    kw_vals[kw.arg] = kw.value.value
                elif kw.arg in (
                    "return_sorted",
                    "return_early_gate",
                    "return_rows",
                    "split_output_halves",
                    "has_hidden_scale",
                    "has_overlap_tensor",
                    "has_prequant_x",
                ):
                    all_const = False
            if all_const:
                _validate_adapter_fused_moe_flags(**kw_vals)
                direct_calls += 1
    assert direct_calls >= 6

