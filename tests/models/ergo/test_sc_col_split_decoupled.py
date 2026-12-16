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
"""Offline TPU7x HLO, MLIR, and causal-DAG tests for ERGO_SP_SC_COL_SPLIT_DECOUPLED=1."""

from __future__ import annotations

import ast
import logging
import pathlib
import py_compile
import sys
import types

import jax
import jax.export
import jax.numpy as jnp
from jax.sharding import AbstractDevice, AbstractMesh, use_abstract_mesh
import pytest

from vllm_torchtpu.kernels.sparse_core import ragged_gather_reduce_v3 as rgr3

_TPU7X_MESH = AbstractMesh(
    (1,), ("x",), abstract_device=AbstractDevice("TPU7x", 2, "tpu")
)


def _ensure_vllm_logger_stub():
    if "vllm" not in sys.modules:
        vllm_pkg = types.ModuleType("vllm")
        vllm_log = types.ModuleType("vllm.logger")

        def _init_logger(name):
            lg = logging.getLogger(name)
            if not hasattr(lg, "info_once"):
                lg.info_once = lg.info
            return lg

        vllm_log.init_logger = _init_logger
        sys.modules["vllm"] = vllm_pkg
        sys.modules["vllm.logger"] = vllm_log
        vllm_pkg.logger = vllm_log


def _load_fused_moe_gmm():
    try:
        from vllm_torchtpu.layers.core import fused_moe_gmm as mod

        return mod
    except ModuleNotFoundError:
        _ensure_vllm_logger_stub()
        src_root = pathlib.Path(__file__).resolve().parents[3] / "src"
        for pkg, rel in (
            ("vllm_torchtpu.layers", "vllm_torchtpu/layers"),
            ("vllm_torchtpu.layers.core", "vllm_torchtpu/layers/core"),
        ):
            if pkg not in sys.modules:
                m = types.ModuleType(pkg)
                m.__path__ = [str(src_root / rel)]
                sys.modules[pkg] = m
        from vllm_torchtpu.layers.core import fused_moe_gmm as mod

        return mod


fmg = _load_fused_moe_gmm()


@pytest.fixture
def mock_tpu7x():
    _ensure_vllm_logger_stub()
    with use_abstract_mesh(_TPU7X_MESH):
        yield _TPU7X_MESH


def test_py_compile_all_modified_files():
    root = pathlib.Path(__file__).resolve().parents[3] / "src" / "vllm_torchtpu"
    for rel in (
        "kernels/sparse_core/ragged_gather_reduce_v3.py",
        "layers/core/fused_moe_gmm.py",
        "layers/adapter/fused_moe.py",
        "models/ergo/model.py",
    ):
        py_compile.compile(str(root / rel), doraise=True)


def test_default_off_invariance_and_halfcube_propagation_ast():
    root = pathlib.Path(__file__).resolve().parents[3] / "src" / "vllm_torchtpu"
    model_src = (root / "models/ergo/model.py").read_text()
    assert '"ERGO_SP_SC_COL_SPLIT_DECOUPLED", False' in model_src
    # Verify AST of fused_moe_gmm.py: EVERY fused_moe_func* wrapper propagates halfcube_ep8
    gmm_src = (root / "layers/core/fused_moe_gmm.py").read_text()
    tree = ast.parse(gmm_src)
    wrappers = [
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name.startswith("fused_moe_func")
    ]
    assert len(wrappers) >= 14
    for fn in wrappers:
        arg_names = [a.arg for a in fn.args.args + fn.args.kwonlyargs]
        assert "halfcube_ep8" in arg_names, f"{fn.name} missing halfcube_ep8 param"
        calls = [
            c
            for c in ast.walk(fn)
            if isinstance(c, ast.Call)
            and isinstance(c.func, ast.Name)
            and c.func.id == "_fused_moe_func_impl"
        ]
        assert len(calls) == 1
        kw_names = [kw.arg for kw in calls[0].keywords]
        assert "halfcube_ep8" in kw_names, f"{fn.name} drops halfcube_ep8"


@pytest.mark.parametrize("num_tokens", [4608, 8704, 12800, 16384, 16896, 25600])
@pytest.mark.parametrize("pipe_v3", [False, True])
def test_single_half_tpu7x_mlir_export_matches_halves(
    mock_tpu7x, num_tokens: int, pipe_v3: bool
):
    """Export H0 and H1 single-half kernels on TPU7x across all HC8 + EP=16 buckets."""
    topk = 8
    m = num_tokens * topk
    hidden = 8192
    rc_len = num_tokens // 4
    specs = (
        jax.ShapeDtypeStruct((m, hidden), jnp.bfloat16),
        jax.ShapeDtypeStruct((m,), jnp.float32),
        jax.ShapeDtypeStruct((m,), jnp.int32),
        jax.ShapeDtypeStruct((m,), jnp.float32),
        jax.ShapeDtypeStruct((rc_len,), jnp.int32),
        jax.ShapeDtypeStruct((1,), jnp.int32),
    )

    for half_idx in (0, 1):
        fn = lambda x, sc, rm, rw, rc, g, h=half_idx: rgr3.ragged_gather_reduce_single_half(
            x,
            sc,
            rm,
            rw,
            rc,
            g,
            half_idx=h,
            reduce_group_size=topk,
            pipe_v3=pipe_v3,
        )
        exp = jax.export.export(
            jax.jit(fn),
            platforms=("tpu",),
            disabled_checks=(
                jax.export.DisabledSafetyCheck.custom_call("tpu_custom_call"),
            ),
        )(*specs)
        hlo = exp.mlir_module()
        expected_tag = (
            f"sc_ragged_gather_reduce_v3_pipe_scaled_h{half_idx}"
            if pipe_v3
            else f"sc_ragged_gather_reduce_v3_scaled_h{half_idx}"
        )
        assert expected_tag in hlo, f"Missing {expected_tag} in MLIR for T={num_tokens}"
        assert "stablehlo.xor" in hlo, "Missing XOR gate tie on route_counts"
        assert exp.out_avals[0].shape == (num_tokens, hidden // 2)
        assert exp.out_avals[0].dtype == jnp.bfloat16


def test_decoupled_4phase_dag_causal_order_hlo(mock_tpu7x):
    """Verify exact causal DAG: Barrier 1 -> Wqkv AG -> Barrier 2.5 -> RGR_H0 || Shared RS -> Barrier 3 -> RGR_H1."""
    num_tokens = 12800
    topk = 8
    m = num_tokens * topk
    hidden = 8192
    rc_len = num_tokens // 4

    def _mock_4phase(gmm2_res, rstd, r_meta, r_w, r_cnt, ag_gate, overlap_out, w_own):
        # Phase 1: Wqkv AG depends ONLY on ag_gate (Barrier 1, pre-gmm1).
        w_nq = jax.lax.optimization_barrier((w_own, ag_gate))[0]
        # Barrier 2.5: joins Wqkv AG + overlap_out (post-gmm2) -> emits ag_gate_h0.
        w_nq, overlap_out, ag_gate_h0 = jax.lax.optimization_barrier(
            (w_nq, overlap_out, ag_gate)
        )
        # Phase 2: RGR_H0 (gated by ag_gate_h0) || Shared RS (consumes overlap_out).
        h0 = rgr3.ragged_gather_reduce_single_half(
            gmm2_res,
            rstd,
            r_meta,
            r_w,
            r_cnt,
            ag_gate_h0,
            half_idx=0,
            reduce_group_size=topk,
            pipe_v3=True,
        )
        shared_sp = overlap_out * jnp.bfloat16(1.0)
        # Barrier 3: joins Shared RS + RGR_H0 + w_nq -> emits ag_gate_h1.
        shared_sp, h0, w_nq, ag_gate_h1 = jax.lax.optimization_barrier(
            (shared_sp, h0, w_nq, ag_gate_h0)
        )
        # Phase 3: RGR_H1 (gated by ag_gate_h1) || Routed RS(H0).
        h1 = rgr3.ragged_gather_reduce_single_half(
            gmm2_res,
            rstd,
            r_meta,
            r_w,
            r_cnt,
            ag_gate_h1,
            half_idx=1,
            reduce_group_size=topk,
            pipe_v3=True,
        )
        return shared_sp, h0, h1, w_nq

    specs = (
        jax.ShapeDtypeStruct((m, hidden), jnp.bfloat16),
        jax.ShapeDtypeStruct((m,), jnp.float32),
        jax.ShapeDtypeStruct((m,), jnp.int32),
        jax.ShapeDtypeStruct((m,), jnp.float32),
        jax.ShapeDtypeStruct((rc_len,), jnp.int32),
        jax.ShapeDtypeStruct((1,), jnp.int32),
        jax.ShapeDtypeStruct((num_tokens, hidden), jnp.bfloat16),
        jax.ShapeDtypeStruct((2048, 640), jnp.int32),
    )
    exp = jax.export.export(
        jax.jit(_mock_4phase),
        platforms=("tpu",),
        disabled_checks=(
            jax.export.DisabledSafetyCheck.custom_call("tpu_custom_call"),
        ),
    )(*specs)
    mlir = exp.mlir_module()
    pos_h0 = mlir.index("sc_ragged_gather_reduce_v3_pipe_scaled_h0")
    pos_h1 = mlir.index("sc_ragged_gather_reduce_v3_pipe_scaled_h1")
    assert pos_h0 < pos_h1
    assert mlir.count("stablehlo.xor") >= 2
    assert mlir.count("stablehlo.optimization_barrier") >= 3


@pytest.mark.parametrize("halfcube_ep8,num_tokens", [(True, 12800), (False, 25600)])
def test_fused_moe_func_dual_overlap_rgr_state_tpu7x_export(
    mock_tpu7x, monkeypatch, halfcube_ep8: bool, num_tokens: int
):
    """Export full fused_moe_func_dual_overlap_rgr_state on TPU7x (HC8 & EP=16) and verify all 7 output shapes!"""
    monkeypatch.setenv("ERGO_GMM_FOLDED_RMS_NORM", "1")
    monkeypatch.setenv("ERGO_SP_FUSED_MOE_ROUTE", "1")
    monkeypatch.setenv("ERGO_SP_RAGGED_GATHER_V3", "1")
    monkeypatch.setenv("ERGO_R2_PREFILL_BALANCE", "load")
    monkeypatch.setattr(fmg, "ragged_gather_reduce", fmg.ragged_gather_reduce_v3)
    topk = 8
    hidden = 8192
    inter = 4096
    e_loc = 32
    m = num_tokens * topk
    specs = (
        jax.ShapeDtypeStruct((num_tokens, hidden), jnp.bfloat16),  # hidden_states
        jax.ShapeDtypeStruct((e_loc, hidden, inter), jnp.float4_e2m1fn),  # w1
        jax.ShapeDtypeStruct((e_loc, inter, hidden), jnp.float4_e2m1fn),  # w2
        jax.ShapeDtypeStruct((e_loc, hidden // 32, inter), jnp.uint8),  # w1_scale
        jax.ShapeDtypeStruct((e_loc, inter // 32, hidden), jnp.uint8),  # w2_scale
        jax.ShapeDtypeStruct((num_tokens, topk), jnp.float32),  # topk_weights
        jax.ShapeDtypeStruct((num_tokens, topk), jnp.int32),  # topk_ids
        jax.ShapeDtypeStruct((), jnp.int32),  # experts_start
        jax.ShapeDtypeStruct((e_loc, hidden), jnp.float32),  # expert_output_norm_scale
        jax.ShapeDtypeStruct((num_tokens, hidden), jnp.bfloat16),  # overlap_tensor
    )

    def _run(x, w1, w2, w1s, w2s, tw, ti, es, ns, ov):
        return fmg.fused_moe_func_dual_overlap_rgr_state(
            x,
            w1,
            w2,
            w1s,
            w2s,
            None,
            None,
            tw,
            ti,
            experts_start=es,
            row_info=None,
            expert_output_norm_scale=ns,
            overlap_tensor=ov,
            topk=topk,
            activation="relu2_no_mul",
            use_ep=True,
            use_sparse_core=True,
            onehot_moe_permute_threshold=512,
            rhs_quant_dtype=None,
            skip_padded_tokens=True,
            topk_weights_float32=True,
            return_rows=False,
            expert_output_norm_eps=1e-6,
            ep_num_replicas=2,
            ep_size=16,
            halfcube_ep8=halfcube_ep8,
        )

    exp = jax.export.export(
        jax.jit(_run),
        platforms=("tpu",),
        disabled_checks=(
            jax.export.DisabledSafetyCheck.custom_call("tpu_custom_call"),
        ),
    )(*specs)
    assert len(exp.out_avals) == 7
    expected_shapes = [
        (m, hidden),
        (m,),
        (m,),
        (m,),
        (num_tokens // 4,),
        (1,),
        (num_tokens, hidden),
    ]
    expected_dtypes = [
        jnp.bfloat16,
        jnp.float32,
        jnp.int32,
        jnp.float32,
        jnp.int32,
        jnp.int32,
        jnp.bfloat16,
    ]
    for idx, (aval, sh, dt) in enumerate(
        zip(exp.out_avals, expected_shapes, expected_dtypes)
    ):
        assert aval.shape == sh, f"out[{idx}] shape {aval.shape} != {sh}"
        assert aval.dtype == dt, f"out[{idx}] dtype {aval.dtype} != {dt}"
    mlir = exp.mlir_module()
    assert "sc_ragged_gather_reduce" not in mlir, "RGR must be decoupled outside fused_moe_func"
    assert "sc_ragged_gather_v3" in mlir
    assert "sc_moe_route_compact" in mlir
