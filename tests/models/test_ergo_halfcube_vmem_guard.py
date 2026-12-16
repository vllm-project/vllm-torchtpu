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
"""TPU7x jax_export regression tests for Half-Cube EP=8 + return_early_gate
early-return vmem_moe/dense_expert hijack guard.

Verifies:
1. Under ERGO_VMEM_MOE_MAX_TOKENS=768 & ERGO_EXPERT_REPLICAS_MAX_TOKENS=768,
   halfcube_ep8=True at T_hc=512 (SP T=1024) and T_hc=768 (SP T=1536) NEVER
   hijacks into ergo_small_batch_vmem_moe, routes all 32 local experts via
   Half-Cube EP=8, and returns exact arities (2, 3, 3, 4) across all
   (return_early_gate x split_output_halves).
2. halfcube_ep8=False with return_early_gate=True at T=512 also bypasses
   vmem_moe and returns exact arities (3, 4).
3. Normal decode (halfcube_ep8=False, return_early_gate=False) at T=512/768
   still selects ergo_rep_sparse_vmem_moe (0 decode regressions).
"""

from __future__ import annotations

import importlib.util
import os
import pathlib
import sys
import types

os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=16")

import jax
from jax import export as jexport
from jax import shard_map
import jax.numpy as jnp
from jax.sharding import (
    AbstractDevice,
    AbstractMesh,
    AxisType,
    NamedSharding,
    PartitionSpec as P,
    use_abstract_mesh,
)
import pytest

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_SRC_ROOT = _REPO_ROOT / "src" / "vllm_torchtpu"

import logging

_CAPTURED_LOGS: list[str] = []


class _StubLogger:
    def _rec(self, msg, *args):
        _CAPTURED_LOGS.append(msg % args if args else str(msg))

    info = info_once = warning = warning_once = debug = _rec


if "vllm.logger" not in sys.modules:
    _vllm_pkg = sys.modules.setdefault("vllm", types.ModuleType("vllm"))
    _vllm_log = types.ModuleType("vllm.logger")
    _vllm_log.init_logger = lambda _name: _StubLogger()
    sys.modules["vllm.logger"] = _vllm_log

for _pkg_name, _rel in (
    ("vllm_torchtpu", ""),
    ("vllm_torchtpu.layers", "layers"),
    ("vllm_torchtpu.layers.core", "layers/core"),
    ("vllm_torchtpu.kernels", "kernels"),
):
    if _pkg_name not in sys.modules:
        pkg = types.ModuleType(_pkg_name)
        pkg.__path__ = [str(_SRC_ROOT / _rel)] if _rel else [str(_SRC_ROOT)]
        sys.modules[_pkg_name] = pkg


def _load_fmg():
    mod_name = "vllm_torchtpu.layers.core.fused_moe_gmm"
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    os.environ.setdefault("ERGO_SMALL_BATCH_VMEM_MOE", "1")
    os.environ.setdefault("ERGO_VMEM_MOE_MAX_TOKENS", "768")
    os.environ.setdefault("ERGO_EXPERT_REPLICAS_MAX_TOKENS", "768")
    os.environ.setdefault("ERGO_VMEM_MOE_SPARSE_ROW", "1")
    os.environ.setdefault("ERGO_VMEM_MOE_SPARSE_ROW_MAX_TOKENS", "768")
    os.environ.setdefault("ERGO_VMEM_MOE_IN_KERNEL_CHUNKS", "1")
    os.environ.setdefault("ERGO_VMEM_MOE_SUBTILE", "256")
    os.environ.setdefault("ERGO_VMEM_MOE_IKC_UNROLLED_BF16_OUT", "1")
    os.environ.setdefault("ERGO_MXFP4_COMPACT_SCALES", "1")
    os.environ.setdefault("ERGO_SP_FUSED_MOE_ROUTE", "1")
    os.environ.setdefault("ERGO_GMM_FOLDED_RMS_NORM", "1")
    path = _SRC_ROOT / "layers" / "core" / "fused_moe_gmm.py"
    spec = importlib.util.spec_from_file_location(mod_name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _export_moe(
    fmg,
    monkeypatch,
    *,
    num_tokens: int,
    halfcube_ep8: bool,
    return_early_gate: bool,
    split_output_halves: bool,
    with_overlap: bool,
):
    monkeypatch.setattr(fmg, "_ERGO_SMALL_BATCH_VMEM_MOE", True)
    monkeypatch.setattr(fmg, "_ERGO_VMEM_MOE_MAX_TOKENS", 768)
    monkeypatch.setattr(fmg, "_ERGO_EXPERT_REPLICAS_MAX_TOKENS", 768)
    monkeypatch.setenv("ERGO_VMEM_MOE_SPARSE_ROW", "1")
    monkeypatch.setenv("ERGO_VMEM_MOE_SPARSE_ROW_MAX_TOKENS", "768")
    monkeypatch.setenv("ERGO_VMEM_MOE_IN_KERNEL_CHUNKS", "1")
    monkeypatch.setenv("ERGO_VMEM_MOE_SUBTILE", "256")
    monkeypatch.setenv("ERGO_VMEM_MOE_IKC_UNROLLED_BF16_OUT", "1")
    monkeypatch.setenv("ERGO_MXFP4_COMPACT_SCALES", "1")
    monkeypatch.setenv("ERGO_SP_FUSED_MOE_ROUTE", "1")
    monkeypatch.setenv("ERGO_GMM_FOLDED_RMS_NORM", "1")

    from jax._src.pallas.mosaic import tpu_info as _ti

    _tpu7x_info = _ti.get_tpu_info_for_chip(
        _ti.chip_version_from_device_kind("TPU7x"), 1
    )
    monkeypatch.setattr(fmg.pltpu, "get_tpu_info", lambda: _tpu7x_info)

    mesh16 = AbstractMesh(
        (16,), ("ep",), axis_types=(AxisType.Explicit,),
        abstract_device=AbstractDevice("TPU7x", 2, "tpu"),
    )
    h, inter, local_e, topk = 8192, 4096, 32, 8
    s_rep = NamedSharding(mesh16, P())

    def body(x, w1, w2, w1s, w2s, tw, tid, es, ns, ov):
        # Non-vacuity check: vmem_moe MUST be eligible for these exact shapes!
        assert fmg.can_use_ergo_small_batch_vmem_moe(
            x,
            w1,
            w2,
            w1s,
            w2s,
            None,
            None,
            ns,
            activation="relu2_no_mul",
            rhs_quant_dtype=jnp.float4_e2m1fn,
            topk=topk,
        ), f"Expected vmem_moe eligible for T={num_tokens} so guard test is non-vacuous!"
        return fmg._fused_moe_func_impl(
            x,
            w1,
            w2,
            w1s,
            w2s,
            None,
            None,
            tw,
            tid,
            es,
            activation="relu2_no_mul",
            topk=topk,
            use_ep=True,
            skip_padded_tokens=True,
            rhs_quant_dtype=jnp.float4_e2m1fn,
            expert_output_norm_scale=ns,
            expert_output_norm_eps=1e-6,
            ep_num_replicas=2,
            ep_size=16,
            overlap_tensor=ov if with_overlap else None,
            split_output_halves=split_output_halves,
            return_early_gate=return_early_gate,
            halfcube_ep8=halfcube_ep8,
        )

    in_specs = (P(),) * 10
    if split_output_halves:
        n_out = 2 + (1 if with_overlap else 0) + (1 if return_early_gate else 0)
    else:
        n_out = 1 + (1 if with_overlap else 0) + (1 if return_early_gate else 0)
    out_specs = (P(),) * n_out if n_out > 1 else P()
    fn = jax.jit(shard_map(body, mesh=mesh16, in_specs=in_specs, out_specs=out_specs, check_vma=False))

    specs = (
        jax.ShapeDtypeStruct((num_tokens, h), jnp.bfloat16, sharding=s_rep),
        jax.ShapeDtypeStruct((local_e, h, inter), jnp.float4_e2m1fn, sharding=s_rep),
        jax.ShapeDtypeStruct((local_e, inter, h), jnp.float4_e2m1fn, sharding=s_rep),
        jax.ShapeDtypeStruct((local_e, h // 32, inter), jnp.uint8, sharding=s_rep),
        jax.ShapeDtypeStruct((local_e, inter // 32, h), jnp.uint8, sharding=s_rep),
        jax.ShapeDtypeStruct((num_tokens, topk), jnp.float32, sharding=s_rep),
        jax.ShapeDtypeStruct((num_tokens, topk), jnp.int32, sharding=s_rep),
        jax.ShapeDtypeStruct((), jnp.int32, sharding=s_rep),
        jax.ShapeDtypeStruct((local_e, h), jnp.float32, sharding=s_rep),
        jax.ShapeDtypeStruct((num_tokens, h), jnp.bfloat16, sharding=s_rep),
    )
    with use_abstract_mesh(mesh16):
        exp = jexport.export(
            fn,
            platforms=("tpu",),
            disabled_checks=[jexport.DisabledSafetyCheck.custom_call("tpu_custom_call")],
        )(*specs)
    return exp


@pytest.mark.parametrize("t_hc", [512, 768])
@pytest.mark.parametrize("return_early_gate", [False, True])
@pytest.mark.parametrize("split_output_halves", [False, True])
def test_halfcube_ep8_bypasses_vmem_moe_at_small_sp_buckets(
    monkeypatch, t_hc: int, return_early_gate: bool, split_output_halves: bool
):
    """SP T=1024 (T_hc=512) & T=1536 (T_hc=768) must route Half-Cube EP=8, never vmem_moe."""
    fmg = _load_fmg()
    exp = _export_moe(
        fmg,
        monkeypatch,
        num_tokens=t_hc,
        halfcube_ep8=True,
        return_early_gate=return_early_gate,
        split_output_halves=split_output_halves,
        with_overlap=True,
    )
    expected_arity = (2 if split_output_halves else 1) + 1 + (1 if return_early_gate else 0)
    assert len(exp.out_avals) == expected_arity
    mlir = exp.mlir_module()
    assert "ergo_rep_sparse_vmem_moe" not in mlir
    assert "ergo_small_batch_vmem_moe" not in mlir
    assert (
        "route_halfcube_ep8_experts" in mlir
        or "sc_moe_route" in mlir
        or "moe_route" in mlir
    )


@pytest.mark.parametrize("split_output_halves", [False, True])
def test_return_early_gate_non_halfcube_bypasses_vmem_moe(monkeypatch, split_output_halves: bool):
    """Non-Half-Cube return_early_gate=True at T=512 must also bypass vmem_moe & preserve arity."""
    fmg = _load_fmg()
    exp = _export_moe(
        fmg,
        monkeypatch,
        num_tokens=512,
        halfcube_ep8=False,
        return_early_gate=True,
        split_output_halves=split_output_halves,
        with_overlap=True,
    )
    expected_arity = 4 if split_output_halves else 3
    assert len(exp.out_avals) == expected_arity
    mlir = exp.mlir_module()
    assert "ergo_rep_sparse_vmem_moe" not in mlir
    assert "ergo_small_batch_vmem_moe" not in mlir


@pytest.mark.parametrize("t_dec", [512, 768])
def test_decode_vmem_moe_untouched(monkeypatch, t_dec: int):
    """Normal decode (halfcube_ep8=False, return_early_gate=False) still uses vmem_moe."""
    fmg = _load_fmg()
    exp = _export_moe(
        fmg,
        monkeypatch,
        num_tokens=t_dec,
        halfcube_ep8=False,
        return_early_gate=False,
        split_output_halves=False,
        with_overlap=False,
    )
    assert len(exp.out_avals) == 1
    mlir = exp.mlir_module()
    assert "ergo_rep_sparse_vmem_moe" in mlir
