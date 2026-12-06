# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0
"""DP-aware ``moe_tp_decode_nvfp4`` verification on 16 devices (``DP2 x TP8``,
``EP4 x TP4``) and deviceless ``tpu7x:2x2x2`` AoT compilation.

Covers:
  1. Env flag ``TPU_MOE_TP_DECODE_NVFP4_DP`` default-off gating, ``DP_ROW_BUCKETS``
     admission up to 192 combined rows, VMEM planning (``row_gather=False`` and
     ``row_gather=True``) on ``tpu7x`` across ``M_total = 32..192``, and EP mesh
     rank-order preservation.
  2. Full ``VllmMoERunner`` + ``VllmNvfp4MoEMethod`` / ``VllmFp8MoEMethodTPU``
     arming and forward integration under ``dp_size=2, tp_size=8, ep_size=4,
     ep_tp_size=4``: ``supports_internal_mk`` suppresses ``MoERunner``'s naive
     ``dp_group`` ``all_gather`` and ``reduce_scatter``, ``_fused_output_is_reduced``
     suppresses external TP ``all_reduce``, and ``shared_experts`` ``ss2`` is
     scaled by ``1 / dp_size`` without mutating ``down_proj.weight_scale``.
  3. 16-CPU-device (``XLA_FLAGS="--xla_force_host_platform_device_count=16"``)
     end-to-end numerical equivalence + Pallas TPU interpreter race-checked
     16-rank ``all_reduce`` across:
       - ``M_rep in (16, 32, 48, 64, 80, 96)`` (``M_total = 32..192``),
       - padded non-bucket ``M_rep in (1, 12, 20)`` (``M_total = 2, 24, 40``),
       - asymmetric valid-row counts and NaN-poisoned padded rows across DP
         replicas (including ``nv = 0``),
       - ``M_rep > 96`` fallback (``M_rep in (128, 256)`` -> ``M_total = 256, 512``),
     verifying ``cos_sim > 0.999`` and ``rel_l2`` within W4A8 tolerance against an
     independent per-replica reference (with 8-rank TP ``shared_experts`` so any
     2x double-counting fails immediately) and bit-for-bit equality between
     ``row_gather=False`` and ``row_gather=True``.
  4. Deviceless ``tpu7x:2x2x2`` (16 TensorCores) AoT compilation and LLO bundle
     inspection at GLM-5.2 ``EP4 x TP4`` shapes (``H=6144, I=512, E_local=64,
     E_global=256, I_shared=256, topk=8``) across ``M_rep = 32, 48, 64, 80, 96``
     (``M_total = 64, 96, 128, 160, 192``) with ``row_gather=True``, plus padded
     ``M_rep = 12`` and fallback ``M_rep = 128``, verifying zero spills.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from types import SimpleNamespace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
import vllm.distributed.parallel_state as parallel_state
from jax.experimental.pallas import tpu as pltpu
from vllm.model_executor.layers.fused_moe.fused_moe_method_base import (
    FusedMoEMethodBase,
)
from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
from vllm.model_executor.layers.fused_moe.runner import moe_runner as moe_runner_mod

import vllm_torchtpu.envs as envs
from vllm_torchtpu.distributed import ep_mesh as ep_mesh_mod
from vllm_torchtpu.kernels.experimental import moe_tp_decode_nvfp4 as nvfp4_pkg
from vllm_torchtpu.kernels.experimental.moe_tp_decode import all_reduce as ar_mod
from vllm_torchtpu.kernels.experimental.moe_tp_decode_nvfp4 import (
    kernel as nvfp4_kernel_impl,
)
from vllm_torchtpu.layers.adapter import (
    moe_routing,
    moe_tp_decode,
    moe_tp_decode_nvfp4,
    token_padding,
)
from vllm_torchtpu.layers.adapter.custom_ops.moe_runner import VllmMoERunner
from vllm_torchtpu.layers.adapter.linear_common import WEIGHT_FLIPPED_ATTR
from vllm_torchtpu.layers.adapter.quantization import fp8 as fp8_mod
from vllm_torchtpu.layers.adapter.quantization import nvfp4 as nvfp4_mod

DP = 2
TP = 8
WORLD = DP * TP
EP = 4
EP_TP = 4
ROUTED_SCALE = 2.5

# GLM-5.2 EP4 x TP4 over 16 TensorCores (DP=2, TP=8).
GLM52_DP2_EP4TP4 = dict(
    h=6144, e=256, el=64, i=512, fs=256, topk=8, b13=512, b2=256, ep=4
)
# Scaled 16-device numerical test shape (H=4096 -> chunk=256 = 2 lane groups,
# exercising fold/trim/full, ag_pairs, exchange_pieces, EP4xTP4, and TP8 shared).
SCALED_DP2_EP4TP4 = dict(
    h=4096, e=16, el=4, i=256, fs=128, topk=4, b13=512, b2=256, ep=4
)


def _tpu7x():
    return pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)


def _shapes_for(m: int, cfg: dict):
    sds = jax.ShapeDtypeStruct
    h, e, el, i, fs = cfg["h"], cfg["e"], cfg["el"], cfg["i"], cfg["fs"]
    return (
        sds((m, h), jnp.bfloat16),
        sds((m, e), jnp.float32),
        sds((e,), jnp.float32),
        sds((el, h, 2 * i), jnp.float4_e2m1fn),
        sds((el, i, h), jnp.float4_e2m1fn),
        sds((el, h // cfg["b13"], 1, 2 * i), jnp.float32),
        sds((el, i // cfg["b2"], 1, h), jnp.float32),
        sds((h, 2 * fs), jnp.float8_e4m3fn),
        sds((2 * fs,), jnp.float32),
        sds((fs, h), jnp.float8_e4m3fn),
        sds((h,), jnp.float32),
    )


def _run_subprocess(mode: str, extra_env: dict[str, str] | None = None) -> dict:
    repo_root = os.path.dirname(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    )
    src_root = os.path.join(repo_root, "src")
    cur_pypath = os.environ.get("PYTHONPATH", "")
    pypath_parts = [repo_root, src_root] + ([cur_pypath] if cur_pypath else [])
    flags = os.environ.get("XLA_FLAGS", "")
    if "--xla_force_host_platform_device_count=" not in flags:
        flags = f"{flags} --xla_force_host_platform_device_count={WORLD}"
    if "--xla_allow_excess_precision=" not in flags:
        flags = f"{flags} --xla_allow_excess_precision=false"
    env = dict(
        os.environ,
        ALLOW_MULTIPLE_LIBTPU_LOAD="true",
        JAX_PLATFORMS="cpu",
        PYTHONPATH=os.pathsep.join(pypath_parts),
        XLA_FLAGS=flags.strip(),
        PYTHONDONTWRITEBYTECODE="1",
    )
    if extra_env:
        env.update(extra_env)
    proc = subprocess.run(
        [sys.executable, __file__, mode],
        env=env,
        capture_output=True,
        text=True,
        timeout=1200,
    )
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("RESULT ")]
    assert proc.returncode == 0 and lines, proc.stdout[-4000:] + proc.stderr[-4000:]
    return json.loads(lines[-1][len("RESULT ") :])


@pytest.fixture(scope="module")
def dp16_numerical_results() -> dict:
    return _run_subprocess("numerical_worker")


@pytest.fixture(scope="module")
def tpu7x_dp_aot_results() -> dict:
    return _run_subprocess("aot_worker")


# ---------------------------------------------------------------------------
# 1. Unit tests: env flag, DP_ROW_BUCKETS, VMEM plan, EP mesh rank order,
#    and full VllmMoERunner + VllmNvfp4MoEMethod / VllmFp8MoEMethodTPU arming.
# ---------------------------------------------------------------------------


def test_dp_env_flag_and_bucket_constants(monkeypatch):
    monkeypatch.delenv("TPU_MOE_TP_DECODE_NVFP4_DP", raising=False)
    assert envs.TPU_MOE_TP_DECODE_NVFP4_DP is False
    monkeypatch.setenv("TPU_MOE_TP_DECODE_NVFP4_DP", "1")
    assert envs.TPU_MOE_TP_DECODE_NVFP4_DP is True

    assert nvfp4_pkg.ROW_BUCKETS == (16, 32, 48, 64, 80, 96)
    assert nvfp4_pkg.EXTENDED_ROW_BUCKETS == (16, 32, 48, 64, 80, 96, 112, 128)
    assert nvfp4_pkg.DP_ROW_BUCKETS == (
        16,
        32,
        48,
        64,
        80,
        96,
        112,
        128,
        144,
        160,
        176,
        192,
    )
    assert moe_tp_decode_nvfp4._row_buckets(False, dp_size=1) == nvfp4_pkg.ROW_BUCKETS
    assert (
        moe_tp_decode_nvfp4._row_buckets(True, dp_size=1)
        == nvfp4_pkg.EXTENDED_ROW_BUCKETS
    )
    assert (
        moe_tp_decode_nvfp4._row_buckets(False, dp_size=2) == nvfp4_pkg.DP_ROW_BUCKETS
    )


@pytest.mark.parametrize("b2_block", [512, 256], ids=["w2_b512", "w2_b256"])
def test_glm52_dp2_ep4tp4_vmem_plan_and_admission_up_to_192(monkeypatch, b2_block):
    info = _tpu7x()
    monkeypatch.setattr(pltpu, "get_tpu_info", lambda: info)
    cap = int(info.vmem_capacity_bytes * nvfp4_kernel_impl.VMEM_FRACTION)
    cfg = dict(GLM52_DP2_EP4TP4, b2=b2_block)
    for m in nvfp4_pkg.DP_ROW_BUCKETS:
        shapes = _shapes_for(m, cfg)
        for rg in (False, True):
            assert nvfp4_pkg.can_use_moe_tp_decode_nvfp4(
                *shapes,
                topk=cfg["topk"],
                n_ranks=WORLD,
                ag_pairs=32,
                exchange_pieces=32,
                row_buckets=nvfp4_pkg.DP_ROW_BUCKETS,
                row_gather=rg,
            ), f"Expected admission at m={m}, row_gather={rg}, b2_block={b2_block}"
            spec = ar_mod.make_spec(WORLD, m, cfg["h"], 32, 32)
            plan = nvfp4_kernel_impl._select_vmem_plan(
                m,
                cfg["h"],
                cfg["i"],
                cfg["h"] // cfg["b13"],
                cfg["i"] // cfg["b2"],
                1,
                cfg["e"],
                cfg["fs"],
                info,
                spec,
                row_gather=rg,
            )
            assert plan is not None and plan[2] <= cap
            if b2_block == 512 and not rg:
                assert plan[0] == (4 if m <= 144 else 3)
    # Above 192 (e.g. M_total = 256) is rejected by can_use so _op_body falls back.
    assert not nvfp4_pkg.can_use_moe_tp_decode_nvfp4(
        *_shapes_for(256, cfg),
        topk=cfg["topk"],
        n_ranks=WORLD,
        ag_pairs=32,
        exchange_pieces=32,
        row_buckets=nvfp4_pkg.DP_ROW_BUCKETS,
        row_gather=True,
    )


def test_ep_mesh_keeps_rank_order_when_nvfp4_dp_enabled(monkeypatch):
    monkeypatch.setattr(
        parallel_state, "get_dp_group", lambda: SimpleNamespace(world_size=2)
    )
    monkeypatch.setattr(
        parallel_state, "get_tp_group", lambda: SimpleNamespace(world_size=8)
    )
    monkeypatch.setattr(envs, "TPU_SMALL_ALL_REDUCE_DP_TP", False)
    monkeypatch.setattr(envs, "USE_MOE_TP_DECODE_NVFP4_KERNEL", True)
    monkeypatch.setattr(envs, "TPU_MOE_TP_DECODE_NVFP4_DP", False)
    assert ep_mesh_mod._keep_rank_order_for_dp_tp(16) is False
    monkeypatch.setattr(envs, "TPU_MOE_TP_DECODE_NVFP4_DP", True)
    assert ep_mesh_mod._keep_rank_order_for_dp_tp(16) is True


class _FakeFp8Linear(torch.nn.Module):
    def __init__(self, k: int, n: int, *, reduce_results=None):
        super().__init__()
        self.weight = torch.nn.Parameter(
            (torch.randn(k, n) / math.sqrt(k)).to(torch.float8_e4m3fn),
            requires_grad=False,
        )
        self.weight_scale = torch.nn.Parameter(
            torch.linspace(0.5, 1.5, n, dtype=torch.float32), requires_grad=False
        )
        self.bias = None
        if reduce_results is not None:
            self.reduce_results = reduce_results
        setattr(self, WEIGHT_FLIPPED_ATTR, True)
        self.quant_method = fp8_mod.VllmFp8LinearMethodTPU.__new__(
            fp8_mod.VllmFp8LinearMethodTPU
        )


class _FakeSharedMLP(torch.nn.Module):
    def __init__(self, h: int, fs: int):
        super().__init__()
        self.gate_up_proj = _FakeFp8Linear(h, 2 * fs)
        self.down_proj = _FakeFp8Linear(fs, h, reduce_results=False)
        self.calls = 0

    def forward(self, x):
        self.calls += 1
        return x


class _FakeGate(torch.nn.Module):
    def __init__(self, h: int, e: int):
        super().__init__()
        self.weight = torch.nn.Parameter(
            (torch.randn(e, h) / math.sqrt(h)).to(torch.bfloat16),
            requires_grad=False,
        )

    def forward(self, x):
        return torch.nn.functional.linear(x, self.weight).float(), None


def _build_dp2_runner(
    *, use_fp8_method: bool = False, ep_rank: int = 2
) -> VllmMoERunner:
    cfg = SCALED_DP2_EP4TP4
    h, e, el, i, fs, topk = (
        cfg["h"],
        cfg["e"],
        cfg["el"],
        cfg["i"],
        cfg["fs"],
        cfg["topk"],
    )
    par = SimpleNamespace(
        use_ep=True,
        ep_size=EP,
        ep_rank=ep_rank,
        tp_size=EP_TP,
        dp_size=DP,
        pcp_size=1,
        enable_eplb=False,
        all2all_backend="allgather_reducescatter",
        use_fi_nvl_two_sided_kernels=False,
        use_all2all_kernels=False,
    )
    mcfg = SimpleNamespace(
        moe_parallel_config=par,
        experts_per_token=topk,
        is_sequence_parallel=False,
        skip_final_all_reduce=False,
        tp_size=EP_TP,
        ep_size=EP,
        ep_rank=ep_rank,
        dp_size=DP,
        pcp_size=1,
        sp_size=1,
        hidden_dim=h,
        hidden_dim_unpadded=h,
        has_bias=False,
        is_act_and_mul=True,
    )
    if use_fp8_method:
        qm: Any = fp8_mod.VllmFp8MoEMethodTPU.__new__(fp8_mod.VllmFp8MoEMethodTPU)
        FusedMoEMethodBase.__init__(qm, mcfg)
    else:
        qm = nvfp4_mod.VllmNvfp4MoEMethod(SimpleNamespace(group_size=16), mcfg)
    qm._tpu_activation_str = "silu"

    class _Routed(torch.nn.Module):
        forward_monolithic = RoutedExperts.forward_monolithic

        def __init__(self):
            super().__init__()
            self.moe_config = mcfg
            self.quant_method = qm
            self.global_num_experts = e
            self.scoring_func = "sigmoid"
            self.renormalize = True
            self.use_grouped_topk = False
            self.num_expert_group = 1
            self.topk_group = 1
            self.custom_routing_function = None
            self.routed_scaling_factor = 1.0
            self.expert_placement_strategy = "linear"
            self.w13_weight = torch.nn.Parameter(
                torch.zeros((el, h, i), dtype=torch.uint8).view(torch.float4_e2m1fn_x2),
                requires_grad=False,
            )
            self.w2_weight = torch.nn.Parameter(
                torch.zeros((el, i, h // 2), dtype=torch.uint8).view(
                    torch.float4_e2m1fn_x2
                ),
                requires_grad=False,
            )
            s13 = torch.ones((el, h // cfg["b13"], 1, 2 * i), dtype=torch.float32)
            s2 = torch.ones((el, i // cfg["b2"], 1, h), dtype=torch.float32)
            if use_fp8_method:
                self.w13_weight_scale_inv = torch.nn.Parameter(s13, requires_grad=False)
                self.w2_weight_scale_inv = torch.nn.Parameter(s2, requires_grad=False)
            else:
                self.w13_weight_scale = torch.nn.Parameter(s13, requires_grad=False)
                self.w2_weight_scale = torch.nn.Parameter(s2, requires_grad=False)
            self.e_score_correction_bias = torch.nn.Parameter(
                torch.zeros(e, dtype=torch.float32), requires_grad=False
            )
            moe_routing.register_experts_start_buffer(self, device=torch.device("cpu"))

        def _ensure_moe_quant_config_init(self):
            pass

    routed = _Routed()
    runner = VllmMoERunner(
        layer_name="model.layers.0.mlp.experts",
        moe_config=mcfg,
        router=SimpleNamespace(),
        routed_experts=routed,
        gate=_FakeGate(h, e),
        shared_experts=_FakeSharedMLP(h, fs),
        routed_scaling_factor=ROUTED_SCALE,
    )
    return runner


@pytest.mark.parametrize("use_fp8_method", [False, True], ids=["nvfp4_qm", "fp8_qm"])
def test_dp2_runner_arming_suppresses_outer_collectives_and_scales_shared_ss2(
    monkeypatch, use_fp8_method
):
    torch.manual_seed(0)
    info = _tpu7x()
    monkeypatch.setattr(pltpu, "get_tpu_info", lambda: info)
    monkeypatch.setattr(envs, "USE_MOE_TP_DECODE_NVFP4_KERNEL", True)
    monkeypatch.setattr(envs, "TPU_MOE_SKIP_PADDED_TOKENS", True)
    monkeypatch.setattr(envs, "TPU_MOE_TP_DECODE_NVFP4_ROW_GATHER", True)

    layers: dict[str, Any] = {}
    monkeypatch.setattr(moe_runner_mod, "get_current_vllm_config", lambda: None)
    monkeypatch.setattr(
        moe_runner_mod, "register_layer_for_moe_forward_op", lambda _c, _l: None
    )
    monkeypatch.setattr(moe_runner_mod, "get_layer_from_name", layers.__getitem__)
    monkeypatch.setattr(
        moe_runner_mod,
        "get_forward_context",
        lambda: SimpleNamespace(dp_metadata=None, all_moe_layers=None),
    )
    monkeypatch.setattr(moe_runner_mod, "is_forward_context_available", lambda: False)

    tp_ar_calls = 0
    dp_ag_calls = 0
    dp_rs_calls = 0

    def _tp_ar(t):
        nonlocal tp_ar_calls
        tp_ar_calls += 1
        return t

    def _dp_dispatch(h_in, r_in, _sp=False):
        nonlocal dp_ag_calls
        dp_ag_calls += 1
        return torch.cat([h_in, h_in], dim=0), torch.cat([r_in, r_in], dim=0)

    def _dp_combine(h_in, _sp=False):
        nonlocal dp_rs_calls
        dp_rs_calls += 1
        return h_in[: h_in.shape[0] // 2]

    monkeypatch.setattr(moe_runner_mod, "tensor_model_parallel_all_reduce", _tp_ar)
    monkeypatch.setattr(
        moe_runner_mod,
        "get_ep_group",
        lambda: SimpleNamespace(
            dispatch_router_logits=_dp_dispatch, combine=_dp_combine
        ),
    )
    padding = token_padding.TokenPaddingState.create(256, torch.device("cpu"))
    padding.update(48, 64)
    monkeypatch.setattr(token_padding, "_padding_state", padding)

    topo = moe_tp_decode._Topology(
        mesh=SimpleNamespace(size=WORLD), mesh_index=9, dp_size=DP
    )
    monkeypatch.setattr(moe_tp_decode, "_RANK_BUFFER", None)
    monkeypatch.setattr(moe_tp_decode, "_topology", lambda: topo)
    monkeypatch.setattr(
        moe_tp_decode,
        "_gather",
        lambda obj: [dict(obj, mesh_index=i) for i in range(WORLD)],
    )
    monkeypatch.setattr(moe_tp_decode, "_selftest", lambda *_a, **_k: [])

    op_calls: list[tuple[Any, ...]] = []

    def _stub_get_op(_mesh, statics, prequant=False, split=False):
        del prequant, split

        def _op(x, *operands):
            op_calls.append((statics, x, *operands))
            return x * 2.0

        return _op

    monkeypatch.setattr(moe_tp_decode_nvfp4, "_get_op", _stub_get_op)

    runner = _build_dp2_runner(use_fp8_method=use_fp8_method, ep_rank=2)
    layers[runner.layer_name] = runner
    shared_mlp = runner.shared_experts._layer
    orig_ss2 = shared_mlp.down_proj.weight_scale.detach().clone()
    model = torch.nn.Module()
    model.runner = runner

    # 1. With TPU_MOE_TP_DECODE_NVFP4_DP=False, DP=2 is refused cleanly.
    monkeypatch.setattr(envs, "TPU_MOE_TP_DECODE_NVFP4_DP", False)
    assert moe_tp_decode_nvfp4.arm(model) == 0
    assert runner.routed_experts.quant_method.supports_internal_mk is False
    assert runner.do_naive_dispatch_combine is True

    # 2. With TPU_MOE_TP_DECODE_NVFP4_DP=True, DP=2 arms cleanly.
    monkeypatch.setattr(envs, "TPU_MOE_TP_DECODE_NVFP4_DP", True)
    assert moe_tp_decode_nvfp4.arm(model) == 1
    qm = runner.routed_experts.quant_method
    assert qm.supports_internal_mk is True
    assert runner.do_naive_dispatch_combine is False
    assert runner._fused_output_is_reduced is True
    assert runner.shared_experts is None
    assert runner.routed_scaling_factor == 1.0

    # Original down_proj.weight_scale is untouched; staged ss2 buffer is scaled by 1/DP.
    torch.testing.assert_close(shared_mlp.down_proj.weight_scale, orig_ss2)
    torch.testing.assert_close(
        runner.routed_experts._moe_tp_decode_nvfp4_ss2, orig_ss2 * (1.0 / DP)
    )
    assert runner.routed_experts._moe_tp_decode_nvfp4_rank.tolist() == [[9]]
    assert runner.routed_experts._moe_tp_decode_nvfp4_e0.tolist() == [
        [2 * SCALED_DP2_EP4TP4["el"]]
    ]

    # Forward passes local [M_rep, H] straight to the fused op with ZERO outer
    # dp_group all_gather, ZERO dp_group reduce_scatter, and ZERO tp_group all_reduce.
    x_rep = torch.randn(64, SCALED_DP2_EP4TP4["h"], dtype=torch.bfloat16)
    y_rep = runner(x_rep, x_rep)
    assert y_rep.shape == x_rep.shape
    torch.testing.assert_close(y_rep, x_rep * 2.0)
    assert dp_ag_calls == 0
    assert dp_rs_calls == 0
    assert tp_ar_calls == 0
    assert shared_mlp.calls == 0
    assert len(op_calls) == 1
    st, x_seen, *_ = op_calls[0]
    assert st.dp_size == DP
    assert st.pad_rows is True
    assert st.row_gather is True
    assert x_seen.shape == (64, SCALED_DP2_EP4TP4["h"])


# ---------------------------------------------------------------------------
# 2. 16-Device Numerical Equivalence + Row-Gather Bitwise Parity + Fallback
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "m_rep",
    [16, 32, 48, 64, 80, 96],
    ids=[f"mrep_{m}" for m in (16, 32, 48, 64, 80, 96)],
)
def test_dp2_tp8_ep4tp4_16dev_decode_buckets_numerical_and_rg_bitwise(
    dp16_numerical_results, m_rep
):
    got = dp16_numerical_results[f"bucket_{m_rep}"]
    assert not got["races"], got
    assert got["rg_bitwise_equal"], f"row_gather!=dense at M_rep={m_rep}: {got}"
    assert got["dp_replicas_distinct"], got
    assert got["tp_replicas_identical"], got
    for d in (0, 1):
        rep = got[f"dp{d}"]
        assert rep["cos_f32"] > 0.9985, (m_rep, d, rep)
        assert rep["cos_w4a8"] > 0.9998, (m_rep, d, rep)
        assert rep["rel_l2_f32"] < 0.05, (m_rep, d, rep)
        assert rep["rel_l2_w4a8"] < 0.02, (m_rep, d, rep)


@pytest.mark.parametrize(
    "m_rep",
    [1, 12, 20],
    ids=[f"padded_mrep_{m}" for m in (1, 12, 20)],
)
def test_dp2_tp8_ep4tp4_16dev_padded_non_bucket_rows(dp16_numerical_results, m_rep):
    got = dp16_numerical_results[f"padded_{m_rep}"]
    assert not got["races"], got
    assert got["rg_bitwise_equal"], got
    assert got["tp_replicas_identical"], got
    for d in (0, 1):
        rep = got[f"dp{d}"]
        assert rep["cos_f32"] > 0.9985, (m_rep, d, rep)
        assert rep["cos_w4a8"] > 0.9998, (m_rep, d, rep)
        assert rep["rel_l2_f32"] < 0.05, (m_rep, d, rep)
        assert rep["rel_l2_w4a8"] < 0.02, (m_rep, d, rep)


@pytest.mark.parametrize(
    "case",
    ["asym_nv48_vs_64_nan", "asym_nv5_vs_0", "asym_nv0_vs_12", "asym_nv0_vs_0"],
)
def test_dp2_tp8_ep4tp4_16dev_asymmetric_padding_and_nan_isolation(
    dp16_numerical_results, case
):
    got = dp16_numerical_results[case]
    assert not got["races"], got
    assert got["rg_bitwise_equal"], got
    assert got["pad_rows_pos_zero"], got
    assert got["finite"], got
    for d in (0, 1):
        if f"dp{d}" in got:
            rep = got[f"dp{d}"]
            assert rep["cos_f32"] > 0.9985, (case, d, rep)
            assert rep["cos_w4a8"] > 0.9998, (case, d, rep)
            assert rep["rel_l2_w4a8"] < 0.02, (case, d, rep)


@pytest.mark.parametrize("m_rep", [128, 256], ids=["fallback_128", "fallback_256"])
def test_dp2_tp8_ep4tp4_16dev_above_96_fallback(dp16_numerical_results, m_rep):
    got = dp16_numerical_results[f"fallback_{m_rep}"]
    assert got["used_fallback"], got
    assert got["tp_replicas_identical"], got
    assert got["pad_rows_pos_zero"], got
    for d in (0, 1):
        rep = got[f"dp{d}"]
        assert rep["cos_f32"] > 0.999, (m_rep, d, rep)
        assert rep["rel_l2_f32"] < 0.05, (m_rep, d, rep)


@pytest.mark.parametrize("m_tot", [16, 32, 48, 64, 96, 128, 160, 192])
def test_dense_row_gather_false_reused_xq_16dev_bit_identity(
    dp16_numerical_results, m_tot
):
    got = dp16_numerical_results["dense_16dev_bit_identity"][str(m_tot)]
    assert got["all_16_partials_bitwise_equal"] is True, (m_tot, got)
    assert got["all_16_reduced_bitwise_equal"] is True, (m_tot, got)


# ---------------------------------------------------------------------------
# 3. Deviceless tpu7x:2x2x2 AoT Compilation + LLO Bundle Inspection
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("m_rep", [32, 48, 64, 80, 96])
def test_deviceless_tpu7x_2x2x2_glm52_dp2_ep4tp4_aot_and_llo_bundles(
    tpu7x_dp_aot_results, m_rep
):
    entry = tpu7x_dp_aot_results[f"mrep_{m_rep}"]
    assert entry["compiled"] is True, entry
    assert entry["has_rg_kernel"] is True, entry
    assert entry["num_partitions_16"] is True, entry
    assert entry["spill_bytes"] == 0, entry
    assert entry["vmem_to_hbm_spills"] == 0, entry
    assert entry["llo_bundles"] > 0, entry


@pytest.mark.parametrize(
    "m_tot,want_nb",
    [(96, 4), (128, 4), (160, 3), (192, 3)],
)
def test_deviceless_tpu7x_2x2x2_glm52_dp2_ep4tp4_dense_nb_and_zero_spills(
    tpu7x_dp_aot_results, m_tot, want_nb
):
    entry = tpu7x_dp_aot_results[f"dense_m_{m_tot}"]
    assert entry["compiled"] is True, entry
    assert entry["has_dense_kernel"] is True, entry
    assert entry["nb"] == want_nb, entry
    assert entry["num_partitions_16"] is True, entry
    assert entry["spill_bytes"] == 0, entry
    assert entry["vmem_to_hbm_spills"] == 0, entry
    assert entry["llo_bundles"] > 0, entry


def test_deviceless_tpu7x_2x2x2_glm52_dp2_padded_and_fallback_aot(
    tpu7x_dp_aot_results,
):
    pad_entry = tpu7x_dp_aot_results["mrep_12_padded"]
    assert pad_entry["compiled"] is True and pad_entry["spill_bytes"] == 0
    assert pad_entry["has_nvfp4_kernel"] is True

    fb_entry = tpu7x_dp_aot_results["mrep_128_fallback"]
    assert fb_entry["compiled"] is True and fb_entry["spill_bytes"] == 0
    assert fb_entry["has_gmm_v2"] is True and not fb_entry["has_nvfp4_kernel"]


# ---------------------------------------------------------------------------
# Subprocess workers (16 host CPU devices + deviceless tpu7x:2x2x2 compiler)
# ---------------------------------------------------------------------------


def _numerical_worker() -> None:
    from jax import lax
    from jax._src.pallas.mosaic import tpu_info as mosaic_tpu_info
    from jax._src.pallas.mosaic.interpret import interpret_pallas_call
    from jax.experimental import pallas as pl
    from jax.sharding import Mesh, NamedSharding
    from jax.sharding import PartitionSpec as P

    from tests.kernels.test_moe_tp_decode_nvfp4_row_compaction import (
        _exact_matmul,
        _fake_fori_loop,
        _FakeCopy,
        _FakeRef,
        _FakeSem,
        _JnpWithMatmul,
        _unpack_u32_fp4,
    )
    from vllm_torchtpu.kernels.quantized_matmul.util import quantize_block

    info = _tpu7x()
    pltpu.get_tpu_info = lambda: info
    mosaic_tpu_info.get_tpu_info = lambda: info

    devices = sorted(jax.devices("cpu"), key=lambda d: d.id)[:WORLD]
    assert len(devices) == WORLD, devices
    mesh = Mesh(np.asarray(devices), ("d",))
    sh = NamedSharding(mesh, P("d"))
    rep = NamedSharding(mesh, P())

    cfg = SCALED_DP2_EP4TP4
    h, e, el, i, fs, topk = (
        cfg["h"],
        cfg["e"],
        cfg["el"],
        cfg["i"],
        cfg["fs"],
        cfg["topk"],
    )
    b13 = h // cfg["b13"]
    b2 = i // cfg["b2"]
    fp4_max = 6.0
    fp8_max = float(jnp.finfo(jnp.float8_e4m3fn).max)
    rng = np.random.default_rng(20261123)

    # Sharded EP4 x TP4 routed weights across 16 cores (4 EP blocks x 4 TP slices)
    # and TP8 shared-expert weights replicated across the 2 DP replicas!
    w13_q_list, w2_q_list, s13_list, s2_list = [], [], [], []
    w13_deq_list, w2_deq_list = [], []
    for r in range(WORLD):
        w13_f = (rng.standard_normal((el, h, 2 * i)).astype(np.float32)) / math.sqrt(h)
        w2_f = (rng.standard_normal((el, i, h)).astype(np.float32)) / math.sqrt(
            i * EP_TP
        )
        wb13 = w13_f.reshape(el, b13, cfg["b13"], 2 * i)
        sc13 = np.maximum(np.max(np.abs(wb13), axis=2), 1e-6) / fp4_max
        q13 = np.asarray(
            jnp.asarray(wb13 / sc13[:, :, None, :], jnp.float4_e2m1fn)
        ).reshape(el, h, 2 * i)
        deq13 = (
            q13.astype(np.float32).reshape(el, b13, cfg["b13"], 2 * i)
            * sc13[:, :, None, :]
        ).reshape(el, h, 2 * i)

        wb2 = w2_f.reshape(el, b2, cfg["b2"], h)
        sc2 = np.maximum(np.max(np.abs(wb2), axis=2), 1e-6) / fp4_max
        q2 = np.asarray(
            jnp.asarray(wb2 / sc2[:, :, None, :], jnp.float4_e2m1fn)
        ).reshape(el, i, h)
        deq2 = (
            q2.astype(np.float32).reshape(el, b2, cfg["b2"], h) * sc2[:, :, None, :]
        ).reshape(el, i, h)

        w13_q_list.append(q13)
        w2_q_list.append(q2)
        s13_list.append(sc13[:, :, None, :].astype(np.float32))
        s2_list.append(sc2[:, :, None, :].astype(np.float32))
        w13_deq_list.append(deq13)
        w2_deq_list.append(deq2)

    sw13_tp, ss13_tp, sw2_tp, ss2_tp_unscaled = [], [], [], []
    sw13_deq_tp, sw2_deq_tp = [], []
    for t in range(TP):
        sw13_f = rng.standard_normal((h, 2 * fs)).astype(np.float32) / math.sqrt(h)
        sw2_f = rng.standard_normal((fs, h)).astype(np.float32) / math.sqrt(fs * TP)
        sc_sw13 = np.maximum(np.max(np.abs(sw13_f), axis=0), 1e-6) / fp8_max
        q_sw13 = np.asarray(jnp.asarray(sw13_f / sc_sw13[None, :], jnp.float8_e4m3fn))
        sc_sw2 = np.maximum(np.max(np.abs(sw2_f), axis=0), 1e-6) / fp8_max
        q_sw2 = np.asarray(jnp.asarray(sw2_f / sc_sw2[None, :], jnp.float8_e4m3fn))
        sw13_tp.append(q_sw13)
        ss13_tp.append(sc_sw13.astype(np.float32))
        sw2_tp.append(q_sw2)
        ss2_tp_unscaled.append(sc_sw2.astype(np.float32))
        sw13_deq_tp.append(q_sw13.astype(np.float32) * sc_sw13[None, :])
        sw2_deq_tp.append(q_sw2.astype(np.float32) * sc_sw2[None, :])

    # Replicate shared_experts across DP=2, with ss2 scaled by 1/DP as arm() does!
    sw13_16 = np.concatenate(sw13_tp * DP, axis=0)
    ss13_16 = np.concatenate(ss13_tp * DP, axis=0)
    sw2_16 = np.concatenate(sw2_tp * DP, axis=0)
    ss2_16_scaled = np.concatenate(
        [(s * (1.0 / DP)).astype(np.float32) for s in ss2_tp_unscaled] * DP, axis=0
    )
    w13_16 = np.concatenate(w13_q_list, axis=0)
    w2_16 = np.concatenate(w2_q_list, axis=0)
    s13_16 = np.concatenate(s13_list, axis=0)
    s2_16 = np.concatenate(s2_list, axis=0)
    bias_np = rng.uniform(-0.04, 0.04, size=(e,)).astype(np.float32)
    gate_np = rng.standard_normal((e, h)).astype(np.float32) / math.sqrt(h)
    ranks_16 = np.arange(WORLD, dtype=np.int32).reshape(WORLD, 1, 1)
    e0_per_rank = np.array([(r // EP_TP) * el for r in range(WORLD)], dtype=np.int32)
    e0_16 = e0_per_rank.reshape(WORLD, 1, 1)

    dev_weights = [
        jax.device_put(jnp.asarray(arr), sh)
        for arr in (
            w13_16,
            w2_16,
            s13_16,
            s2_16,
            sw13_16,
            ss13_16,
            sw2_16,
            ss2_16_scaled,
        )
    ]
    dev_bias = jax.device_put(jnp.asarray(bias_np), rep)
    dev_ranks = jax.device_put(jnp.asarray(ranks_16), sh)
    dev_e0 = jax.device_put(jnp.asarray(e0_16), sh)

    # Independent per-DP-replica references (computed on replica d's [M_rep, H]
    # ALONE, summing shared_experts over ONLY the 8 TP shards t=0..7!).
    def independent_replica_refs(
        x_rep_bf16: np.ndarray, sc_rep_f32: np.ndarray, nv: int
    ) -> tuple[np.ndarray, np.ndarray]:
        m_loc = x_rep_bf16.shape[0]
        if nv == 0:
            z = np.zeros((m_loc, h), dtype=np.float32)
            return z, z
        xv = x_rep_bf16[:nv].astype(np.float32)
        sv = sc_rep_f32[:nv].astype(np.float32)
        # Exact top-k routing with e_score_correction_bias + renormalization.
        biased = sv + bias_np[None, :]
        wtab = np.zeros((nv, e), dtype=np.float32)
        for row in range(nv):
            order = np.lexsort((np.arange(e), -biased[row]))[:topk]
            picked = sv[row, order]
            denom = max(float(np.sum(picked)), 1e-20)
            w_bf16 = np.asarray(
                jnp.asarray(picked / denom, jnp.bfloat16), dtype=np.float32
            )
            wtab[row, order] = w_bf16

        # 1. Pure float32 dequantized reference:
        sh_f32 = np.zeros((nv, h), dtype=np.float32)
        for t in range(TP):
            gu = xv @ sw13_deq_tp[t]
            act = (gu[:, :fs] / (1.0 + np.exp(-gu[:, :fs]))) * gu[:, fs:]
            sh_f32 += act @ sw2_deq_tp[t]
        rt_f32 = np.zeros((nv, h), dtype=np.float32)
        for r in range(WORLD):
            e0_r = int(e0_per_rank[r])
            for loc_e in range(el):
                coeff = wtab[:, e0_r + loc_e : e0_r + loc_e + 1]
                if not np.any(coeff != 0):
                    continue
                gu = xv @ w13_deq_list[r][loc_e]
                act = (gu[:, :i] / (1.0 + np.exp(-gu[:, :i]))) * gu[:, i:]
                rt_f32 += (act * coeff) @ w2_deq_list[r][loc_e]
        ref_f32 = np.zeros((m_loc, h), dtype=np.float32)
        ref_f32[:nv] = sh_f32 + ROUTED_SCALE * rt_f32

        # 2. Independent per-replica W4A8 + online-FP8 shared-expert oracle:
        xq_sh, xs_sh = quantize_block(
            jnp.asarray(x_rep_bf16[:nv]), axis=1, target_dtype=jnp.float8_e4m3fn
        )
        xq_sh_np = np.asarray(xq_sh, dtype=np.float32)
        xs_sh_np = np.asarray(xs_sh, dtype=np.float32)
        sh_w4a8 = np.zeros((nv, h), dtype=np.float32)
        for t in range(TP):
            gu = (
                (xq_sh_np @ sw13_tp[t].astype(np.float32))
                * xs_sh_np
                * ss13_tp[t][None, :]
            )
            gu = np.asarray(jnp.asarray(gu, jnp.bfloat16), dtype=np.float32)
            silu_g = np.asarray(
                jnp.asarray(jax.nn.silu(jnp.asarray(gu[:, :fs])), jnp.bfloat16),
                dtype=np.float32,
            )
            act = silu_g * gu[:, fs:]
            aq, asc = quantize_block(
                jnp.asarray(act, jnp.bfloat16), axis=1, target_dtype=jnp.float8_e4m3fn
            )
            y_t = (
                (np.asarray(aq, dtype=np.float32) @ sw2_tp[t].astype(np.float32))
                * np.asarray(asc, dtype=np.float32)
                * ss2_tp_unscaled[t][None, :]
            )
            sh_w4a8 += np.asarray(jnp.asarray(y_t, jnp.bfloat16), dtype=np.float32)

        # Block-512 FP8 quantization of xv:
        xq_blk = np.zeros((nv, h), dtype=np.float32)
        xs_blk = np.zeros((b13, nv, 1), dtype=np.float32)
        for b in range(b13):
            blk = xv[:, b * 512 : (b + 1) * 512]
            sc_b = np.max(np.abs(blk), axis=1, keepdims=True) / fp8_max
            inv_b = np.where(sc_b == 0, 0.0, 1.0 / sc_b)
            q_b = np.asarray(
                jnp.asarray(blk * inv_b, jnp.float8_e4m3fn), dtype=np.float32
            )
            xq_blk[:, b * 512 : (b + 1) * 512] = q_b
            xs_blk[b] = sc_b

        rt_w4a8 = np.zeros((nv, h), dtype=np.float32)
        bk2 = cfg["b2"]
        for r in range(WORLD):
            e0_r = int(e0_per_rank[r])
            own_r = np.zeros((nv, h), dtype=np.float32)
            for loc_e in range(el):
                coeff = wtab[:, e0_r + loc_e : e0_r + loc_e + 1]
                if not np.any(coeff != 0):
                    continue
                acc1 = np.zeros((nv, 2 * i), dtype=np.float32)
                w1_e = w13_q_list[r][loc_e].astype(np.float32)
                s1_e = s13_list[r][loc_e]
                for b in range(b13):
                    part = (
                        xq_blk[:, b * 512 : (b + 1) * 512]
                        @ w1_e[b * 512 : (b + 1) * 512, :]
                    )
                    acc1 += part * xs_blk[b] * s1_e[b]
                act = (
                    np.asarray(jax.nn.silu(jnp.asarray(acc1[:, :i])), dtype=np.float32)
                    * acc1[:, i:]
                )
                mid = np.where(coeff != 0, act * coeff, 0.0)
                ms = np.max(np.abs(mid), axis=1, keepdims=True) / fp8_max
                inv_ms = np.where(ms == 0, 0.0, 1.0 / np.where(ms == 0, 1.0, ms))
                mq = np.asarray(
                    jnp.asarray(mid * inv_ms, jnp.float8_e4m3fn),
                    dtype=np.float32,
                )
                acc2 = np.zeros((nv, h), dtype=np.float32)
                w2_e = w2_q_list[r][loc_e].astype(np.float32)
                s2_e = s2_list[r][loc_e]
                for c in range(b2):
                    part2 = (
                        mq[:, c * bk2 : (c + 1) * bk2]
                        @ w2_e[c * bk2 : (c + 1) * bk2, :]
                    )
                    acc2 += part2 * s2_e[c]
                own_r += acc2 * ms
            scaled_r = np.asarray(
                jnp.asarray(
                    np.asarray(jnp.asarray(own_r, jnp.bfloat16), dtype=np.float32)
                    * ROUTED_SCALE,
                    jnp.bfloat16,
                ),
                dtype=np.float32,
            )
            rt_w4a8 += scaled_r
        ref_w4a8 = np.zeros((m_loc, h), dtype=np.float32)
        ref_w4a8[:nv] = np.asarray(
            jnp.asarray(sh_w4a8 + rt_w4a8, jnp.bfloat16), dtype=np.float32
        )
        return ref_f32, ref_w4a8

    from vllm_torchtpu.kernels.experimental.moe_tp_decode import (
        kernel as fp8_kernel_impl,
    )

    moe_tp_decode.router_select = lax.top_k

    def _jax_single_rank_partial(
        x_in,
        sc_in,
        bias_in,
        nv_in,
        w13_in,
        w2_in,
        s13_in,
        s2_in,
        sw13_in,
        ss13_in,
        sw2_in,
        ss2_in,
        e0_in,
    ):
        m = x_in.shape[0]
        nv = jnp.asarray(nv_in, jnp.int32).reshape(())
        e0_v = jnp.asarray(e0_in, jnp.int32).reshape(())
        valid = (jnp.arange(m, dtype=jnp.int32) < nv)[:, None]
        xv = jnp.where(valid, x_in, jnp.zeros_like(x_in))
        sv = jnp.where(valid, sc_in, jnp.zeros_like(sc_in))

        _, ids = lax.top_k(sv + bias_in.astype(jnp.float32)[None, :], topk)
        picked = jnp.take_along_axis(sv, ids, axis=-1)
        denom = jnp.maximum(jnp.sum(picked, axis=-1, keepdims=True), 1e-20)
        w_bf16 = jnp.where(
            valid,
            (picked / denom).astype(jnp.bfloat16),
            jnp.zeros((m, topk), jnp.bfloat16),
        )
        w_f32 = w_bf16.astype(jnp.float32)

        # Shared expert (_shared_expert math, with bf16 shared_ref for m > 128).
        sxq, sxs = quantize_block(xv, axis=1, target_dtype=jnp.float8_e4m3fn)
        gu_sh = jnp.dot(sxq, sw13_in, preferred_element_type=jnp.float32)
        gu_sh = (
            (gu_sh * sxs * ss13_in[None, :]).astype(jnp.bfloat16).astype(jnp.float32)
        )
        act_sh = (
            jax.nn.silu(gu_sh[:, :fs]).astype(jnp.bfloat16).astype(jnp.float32)
            * gu_sh[:, fs:]
        )
        aq_sh, asc_sh = quantize_block(
            act_sh.astype(jnp.bfloat16), axis=1, target_dtype=jnp.float8_e4m3fn
        )
        shared_dt = jnp.bfloat16 if m > 128 else jnp.float32
        shared_out = (
            jnp.dot(aq_sh, sw2_in, preferred_element_type=jnp.float32)
            * asc_sh
            * ss2_in[None, :]
        ).astype(shared_dt)

        # Routed experts (exact _quantize_blocks_f32 + per-active-expert order).
        xq_blocks = []
        xs_blocks = []
        for b in range(b13):
            blk = xv[:, b * 512 : (b + 1) * 512].astype(jnp.float32)
            sc_b = jnp.max(jnp.abs(blk), axis=1, keepdims=True) / fp8_max
            inv_b = jnp.where(sc_b == 0.0, 0.0, 1.0 / sc_b)
            xq_blocks.append((blk * inv_b).astype(jnp.float8_e4m3fn))
            xs_blocks.append(sc_b)

        bk2 = cfg["b2"]
        owner = jnp.zeros((m, h), jnp.float32)
        for loc_e in range(el):
            col = e0_v + loc_e
            coeff = jnp.sum(jnp.where(ids == col, w_f32, 0.0), axis=1, keepdims=True)
            live = jnp.any(coeff != 0.0)
            acc1 = jnp.zeros((m, 2 * i), jnp.float32)
            for b in range(b13):
                wb1 = w13_in[loc_e, b * 512 : (b + 1) * 512, :].astype(
                    jnp.float8_e4m3fn
                )
                part1 = jnp.matmul(
                    xq_blocks[b], wb1, preferred_element_type=jnp.float32
                )
                acc1 = acc1 + part1 * xs_blocks[b] * s13_in[loc_e, b]
            act = jax.nn.silu(acc1[:, :i]) * acc1[:, i:]
            mid = jnp.where(coeff != 0.0, act * coeff, 0.0)
            ms = jnp.max(jnp.abs(mid), axis=1, keepdims=True) / fp8_max
            mq = (mid * jnp.where(ms == 0.0, 0.0, 1.0 / ms)).astype(jnp.float8_e4m3fn)
            acc2 = jnp.zeros((m, h), jnp.float32)
            for c in range(b2):
                wb2 = w2_in[loc_e, c * bk2 : (c + 1) * bk2, :].astype(jnp.float8_e4m3fn)
                part2 = jnp.matmul(
                    mq[:, c * bk2 : (c + 1) * bk2],
                    wb2,
                    preferred_element_type=jnp.float32,
                )
                acc2 = acc2 + part2 * s2_in[loc_e, c]
            owner = jnp.where(live, owner + acc2 * ms, owner)

        return fp8_kernel_impl._combine(owner, shared_out, ROUTED_SCALE)

    # 1. Single-threaded bitwise proof across ALL 12 DP_ROW_BUCKETS (16..192):
    #    _kernel(row_gather=False) == _kernel(row_gather=True) vs JAX partial.
    orig_bitcast = pltpu.bitcast
    orig_when = pl.when
    orig_fori = lax.fori_loop
    orig_async = pltpu.make_async_copy
    orig_pro = ar_mod.prologue
    orig_epi = ar_mod.epilogue
    orig_jnp = nvfp4_kernel_impl.jnp

    def _run_real_kernel_cpu(
        x_np, sc_np, nv: int, rk: int, *, row_gather: bool
    ) -> np.ndarray:
        m = int(x_np.shape[0])
        e0_val = int(e0_per_rank[rk])
        e_pad = 128
        nb = 4 if m <= 144 else (3 if not row_gather else (3 if m == 160 else 2))
        rows = m + 8 if row_gather else m
        shared_dt = jnp.bfloat16 if m > 128 else np.float32
        captured: list[np.ndarray] = []

        def _capture_epi(_spec, _rk, _nv, partial, out_ref, _scr):
            arr = np.array(jnp.asarray(partial, jnp.bfloat16), copy=True)
            out_ref[...] = arr
            captured.append(arr)

        log: list[Any] = []
        pltpu.bitcast = lambda v, dt: (
            _unpack_u32_fp4(v) if dt == jnp.float4_e2m1fn else orig_bitcast(v, dt)
        )
        pl.when = lambda cond: (lambda fn: fn() if bool(np.asarray(cond)) else None)
        lax.fori_loop = _fake_fori_loop
        pltpu.make_async_copy = lambda src, dst, sem: _FakeCopy(src, dst, sem)
        ar_mod.prologue = lambda _spec: None
        ar_mod.epilogue = _capture_epi
        nvfp4_kernel_impl.jnp = _JnpWithMatmul(_exact_matmul, log)
        try:
            g = nvfp4_pkg.group_size(i, el)
            scores_pad = np.pad(np.asarray(sc_np, np.float32), ((0, 0), (0, e_pad - e)))
            bias_pad = np.pad(bias_np, (0, e_pad - e), constant_values=-np.inf).reshape(
                1, e_pad
            )
            out = np.array(jnp.zeros((m, h), dtype=jnp.bfloat16), copy=True)
            owner = np.full((rows, h), np.nan, np.float32)
            ring_sem = _FakeSem((nb, 4 * g))
            shared_sem, hit_sem, rg_sem = _FakeSem((4,)), _FakeSem((1,)), _FakeSem((1,))
            rg = (
                [
                    _FakeRef(np.array(jnp.zeros((m, h), jnp.float8_e4m3fn), copy=True)),
                    _FakeRef(
                        np.full(
                            (nvfp4_kernel_impl._rg_slots(m) + 1, e_pad), -1, np.int32
                        )
                    ),
                    _FakeRef(
                        np.full(
                            (nvfp4_kernel_impl._rg_slots(m) + 1, e_pad), -1, np.int32
                        )
                    ),
                    rg_sem,
                ]
                if row_gather
                else []
            )
            t_idx = rk % TP
            ss2_scaled_rk = (ss2_tp_unscaled[t_idx] * (1.0 / DP)).astype(np.float32)
            nvfp4_kernel_impl._kernel(
                _FakeRef(np.array([nv, rk, e0_val], np.int32)),
                _FakeRef(np.array(x_np, copy=True)),
                _FakeRef(scores_pad),
                _FakeRef(bias_pad),
                _FakeRef(np.array(w13_q_list[rk], copy=True)),
                _FakeRef(np.array(w2_q_list[rk], copy=True)),
                _FakeRef(np.array(s13_list[rk], copy=True)),
                _FakeRef(np.array(s2_list[rk], copy=True)),
                _FakeRef(np.array(sw13_tp[t_idx], copy=True)),
                _FakeRef(ss13_tp[t_idx].reshape(1, 2 * fs)),
                _FakeRef(np.array(sw2_tp[t_idx], copy=True)),
                _FakeRef(ss2_scaled_rk.reshape(1, h)),
                _FakeRef(out),
                _FakeRef(np.zeros((nb, h // 8, g * 2 * i), np.uint32)),
                _FakeRef(np.zeros((nb, g, i // 8, h), np.uint32)),
                _FakeRef(np.zeros((nb, b13, 1, g * 2 * i), np.float32)),
                _FakeRef(np.zeros((nb, g, b2, 1, h), np.float32)),
                _FakeRef(
                    np.array(jnp.zeros((h, 2 * fs), jnp.float8_e4m3fn), copy=True)
                ),
                _FakeRef(np.zeros((1, 2 * fs), np.float32)),
                _FakeRef(np.array(jnp.zeros((fs, h), jnp.float8_e4m3fn), copy=True)),
                _FakeRef(np.zeros((1, h), np.float32)),
                _FakeRef(
                    np.full((rows, h), np.nan, np.float32)
                    if row_gather
                    else np.array(jnp.full((m, h), 3.0, jnp.float8_e4m3fn), copy=True)
                ),
                _FakeRef(np.full((b13, rows, 128), np.nan, np.float32)),
                _FakeRef(owner),
                _FakeRef(np.array(jnp.zeros((m, h), dtype=shared_dt), copy=True)),
                _FakeRef(np.full((rows, e_pad), np.nan, np.float32)),
                _FakeRef(np.zeros((4, e_pad), np.int32)),
                _FakeRef(np.zeros((4, e_pad), np.int32)),
                _FakeRef(np.zeros((max(1, ((el + g - 1) // g) * g),), np.int32)),
                ring_sem,
                shared_sem,
                hit_sem,
                *rg,
                local_experts=el,
                group=g,
                bk2=cfg["b2"],
                topk=topk,
                routed_scale=ROUTED_SCALE,
                ar_spec=ar_mod.make_spec(WORLD, m, h, 32, 32),
                fast=True,
                w2_n_chunk=2048,
                row_gather=row_gather,
            )
            for sem in (ring_sem, shared_sem, hit_sem, rg_sem):
                for q in sem.pending.values():
                    assert not q
            return captured[0]
        finally:
            pltpu.bitcast = orig_bitcast
            pl.when = orig_when
            lax.fori_loop = orig_fori
            pltpu.make_async_copy = orig_async
            ar_mod.prologue = orig_pro
            ar_mod.epilogue = orig_epi
            nvfp4_kernel_impl.jnp = orig_jnp

    mesh_cpu16 = Mesh(np.asarray(jax.devices()[:WORLD]), ("d",))
    sh_cpu16 = NamedSharding(mesh_cpu16, P("d"))

    @jax.jit
    def _reduce_16dev(partials_16, nv_in):
        def _body(p_loc, nv_s):
            gathered = lax.all_gather(p_loc, "d", axis=0, tiled=False)
            summed = jnp.sum(gathered.astype(jnp.float32), axis=0).astype(jnp.bfloat16)
            valid = (jnp.arange(p_loc.shape[0], dtype=jnp.int32) < nv_s.reshape(()))[
                :, None
            ]
            return jnp.where(valid, summed, jnp.zeros_like(summed))

        return jax.shard_map(
            _body, mesh=mesh_cpu16, in_specs=(P("d"), P()), out_specs=P("d")
        )(partials_16, nv_in)

    jax_partial_jit = jax.jit(_jax_single_rank_partial)
    kernel_parity: dict[str, bool] = {}
    dense_16dev_bit_identity: dict[str, dict[str, bool]] = {}
    dense_16dev_buckets = {16, 32, 48, 64, 96, 128, 160, 192}
    for m_tot in nvfp4_pkg.DP_ROW_BUCKETS:
        nv_probe = m_tot - 5 if m_tot in (48, 160, 192) else m_tot
        x_p_f = rng.standard_normal((m_tot, h)).astype(np.float32)
        sc_p_f = (1.0 / (1.0 + np.exp(-(x_p_f @ gate_np.T)))).astype(np.float32)
        x_p = np.array(jnp.asarray(x_p_f, jnp.bfloat16), copy=True)
        if m_tot in dense_16dev_buckets:
            kd_all = np.concatenate(
                [
                    _run_real_kernel_cpu(x_p, sc_p_f, nv_probe, rk, row_gather=False)
                    for rk in range(WORLD)
                ],
                axis=0,
            )
            kr_all = np.concatenate(
                [
                    _run_real_kernel_cpu(x_p, sc_p_f, nv_probe, rk, row_gather=True)
                    for rk in range(WORLD)
                ],
                axis=0,
            )
            red_d = np.asarray(
                jax.block_until_ready(
                    _reduce_16dev(
                        jax.device_put(jnp.asarray(kd_all), sh_cpu16),
                        jnp.int32(nv_probe),
                    )
                )
            )
            red_r = np.asarray(
                jax.block_until_ready(
                    _reduce_16dev(
                        jax.device_put(jnp.asarray(kr_all), sh_cpu16),
                        jnp.int32(nv_probe),
                    )
                )
            )
            part_eq = bool(
                np.array_equal(kd_all.view(np.uint16), kr_all.view(np.uint16))
            )
            red_eq = bool(np.array_equal(red_d.view(np.uint16), red_r.view(np.uint16)))
            assert part_eq and red_eq, f"16-CPU dense bit mismatch at m={m_tot}"
            dense_16dev_bit_identity[str(m_tot)] = dict(
                all_16_partials_bitwise_equal=part_eq,
                all_16_reduced_bitwise_equal=red_eq,
            )
            rk_probe = (m_tot // 16) % WORLD
            kd = kd_all.reshape(WORLD, m_tot, h)[rk_probe]
            kr = kr_all.reshape(WORLD, m_tot, h)[rk_probe]
        else:
            rk_probe = (m_tot // 16) % WORLD
            kd = _run_real_kernel_cpu(x_p, sc_p_f, nv_probe, rk_probe, row_gather=False)
            kr = _run_real_kernel_cpu(x_p, sc_p_f, nv_probe, rk_probe, row_gather=True)
        t_idx = rk_probe % TP
        kj = np.asarray(
            jax_partial_jit(
                jnp.asarray(x_p),
                jnp.asarray(sc_p_f),
                jnp.asarray(bias_np),
                jnp.int32(nv_probe),
                jnp.asarray(w13_q_list[rk_probe]),
                jnp.asarray(w2_q_list[rk_probe]),
                jnp.asarray(s13_list[rk_probe]),
                jnp.asarray(s2_list[rk_probe]),
                jnp.asarray(sw13_tp[t_idx]),
                jnp.asarray(ss13_tp[t_idx]),
                jnp.asarray(sw2_tp[t_idx]),
                jnp.asarray((ss2_tp_unscaled[t_idx] * (1.0 / DP)).astype(np.float32)),
                jnp.int32(e0_per_rank[rk_probe]),
            )
        )
        eq_rg = bool(np.array_equal(kd.view(np.uint16), kr.view(np.uint16)))
        kf = kr[:nv_probe].astype(np.float64).ravel()
        jf = kj[:nv_probe].astype(np.float64).ravel()
        rel_kj = float(np.linalg.norm(kf - jf) / (np.linalg.norm(kf) + 1e-30))
        assert eq_rg and rel_kj < 5e-4, (
            f"Kernel mismatch at m={m_tot}: rg_eq={eq_rg}, rel_kj={rel_kj}"
        )
        kernel_parity[str(m_tot)] = True

    # 2. 16-device end-to-end shard_map execution (100% pure JAX + real 16-rank
    #    ar_mod.standalone in force_tpu_interpret_mode on zero/fold/full+pairs+pieces).
    rg_trace_seen: dict[int, set[bool]] = {}
    use_pallas_ar = False

    def _decode_16dev_bridge(
        x_in,
        sc_in,
        bias_in,
        nv_in,
        rk_in,
        w13_in,
        w2_in,
        s13_in,
        s2_in,
        sw13_in,
        ss13_in,
        sw2_in,
        ss2_in,
        e0_in=0,
        *,
        routed_scale: float,
        topk: int,
        n_ranks: int,
        fast: bool = False,
        hbm_operands: bool = False,
        split_meta: bool = True,
        w2_n_chunk: int = 2048,
        ag_pairs: int = 0,
        exchange_pieces: int = 0,
        row_gather: bool = False,
    ):
        del routed_scale, topk, fast, hbm_operands, split_meta, w2_n_chunk
        m = int(x_in.shape[0])
        rg_trace_seen.setdefault(m, set()).add(bool(row_gather))
        partial = _jax_single_rank_partial(
            x_in,
            sc_in,
            bias_in,
            nv_in,
            w13_in,
            w2_in,
            s13_in,
            s2_in,
            sw13_in,
            ss13_in,
            sw2_in,
            ss2_in,
            e0_in,
        )
        if use_pallas_ar:
            spec = ar_mod.make_spec(n_ranks, m, h, ag_pairs, exchange_pieces)
            meta = jnp.stack(
                [
                    jnp.asarray(nv_in, jnp.int32).reshape(()),
                    jnp.asarray(rk_in, jnp.int32).reshape(()),
                ]
            )
            return ar_mod.standalone(spec)(meta, partial)
        gathered_p = lax.all_gather(partial, "d", axis=0, tiled=False)
        summed = jnp.sum(gathered_p.astype(jnp.float32), axis=0).astype(jnp.bfloat16)
        valid_rows = (
            jnp.arange(m, dtype=jnp.int32) < jnp.asarray(nv_in, jnp.int32).reshape(())
        )[:, None]
        return jnp.where(valid_rows, summed, jnp.zeros_like(summed))

    fallback_traced: set[int] = set()

    def _jax_fused_moe_func(
        x_in,
        w13_in,
        w2_in,
        s13_in,
        s2_in,
        _b1,
        _b2,
        tw_in,
        ti_in,
        e0_in,
        **_kw,
    ):
        fallback_traced.add(int(x_in.shape[0]))
        xv = x_in.astype(jnp.float32)
        tw_f = tw_in.astype(jnp.float32)
        ti_i = ti_in.astype(jnp.int32)
        e0_v = jnp.asarray(e0_in, jnp.int32).reshape(())
        deq13 = (
            w13_in.astype(jnp.float32).reshape(el, b13, cfg["b13"], 2 * i) * s13_in
        ).reshape(el, h, 2 * i)
        deq2 = (
            w2_in.astype(jnp.float32).reshape(el, b2, cfg["b2"], h) * s2_in
        ).reshape(el, i, h)
        acc = jnp.zeros_like(xv)
        for loc_e in range(el):
            coeff = jnp.sum(
                jnp.where(ti_i == (e0_v + loc_e), tw_f, 0.0), axis=1, keepdims=True
            )
            gu = jnp.matmul(xv, deq13[loc_e], preferred_element_type=jnp.float32)
            act = jax.nn.silu(gu[:, :i]) * gu[:, i:]
            acc = acc + jnp.matmul(
                act * coeff, deq2[loc_e], preferred_element_type=jnp.float32
            )
        return acc.astype(x_in.dtype)

    moe_tp_decode_nvfp4.kernel.moe_tp_decode_nvfp4 = _decode_16dev_bridge
    moe_tp_decode.fused_moe_func = _jax_fused_moe_func

    def make_16dev_fn(row_gather: bool, *, pallas_ar: bool = False):
        nonlocal use_pallas_ar
        use_pallas_ar = pallas_ar
        st = moe_tp_decode_nvfp4._OpStatics(
            topk=topk,
            routed_scale=ROUTED_SCALE,
            activation="silu",
            use_sparse_core=False,
            onehot_threshold=0,
            use_ep=True,
            router_bias=False,
            fast=True,
            ag_pairs=32,
            exchange_pieces=32,
            pad_rows=True,
            row_gather=row_gather,
            row_gather_min_rows=16,
            dp_size=DP,
        )
        body = moe_tp_decode_nvfp4._op_body(st, WORLD, "d")
        specs = (P("d"), P("d"), P(), P("d")) + (P("d"),) * 10
        return jax.jit(
            jax.shard_map(
                body, mesh=mesh, in_specs=specs, out_specs=P("d"), check_vma=False
            )
        )

    fn_dense = make_16dev_fn(False, pallas_ar=False)
    fn_rg = make_16dev_fn(True, pallas_ar=False)
    fn_rg_pallas = make_16dev_fn(True, pallas_ar=True)

    def metrics(
        got_bf16: np.ndarray, ref_f32: np.ndarray, ref_w4a8: np.ndarray, nv: int
    ):
        g = got_bf16[:nv].astype(np.float64).ravel()
        rf = ref_f32[:nv].astype(np.float64).ravel()
        rw = ref_w4a8[:nv].astype(np.float64).ravel()
        cos_f = float(np.dot(g, rf) / (np.linalg.norm(g) * np.linalg.norm(rf) + 1e-30))
        cos_w = float(np.dot(g, rw) / (np.linalg.norm(g) * np.linalg.norm(rw) + 1e-30))
        rel_f = float(np.linalg.norm(g - rf) / (np.linalg.norm(rf) + 1e-30))
        rel_w = float(np.linalg.norm(g - rw) / (np.linalg.norm(rw) + 1e-30))
        return dict(
            cos_f32=cos_f,
            cos_w4a8=cos_w,
            rel_l2_f32=rel_f,
            rel_l2_w4a8=rel_w,
        )

    def make_dp_inputs(m_rep: int, nv0: int, nv1: int, *, poison_pad: bool = False):
        xs, scs, pads = [], [], []
        pad_len = max(m_rep, 256)
        for d, nv in enumerate((nv0, nv1)):
            x_f = rng.standard_normal((m_rep, h)).astype(np.float32) * (
                1.0 if d == 0 else 1.35
            )
            logits = x_f @ gate_np.T
            sc_f = (1.0 / (1.0 + np.exp(-logits))).astype(np.float32)
            if poison_pad and nv < m_rep:
                x_f[nv:] = np.nan
                sc_f[nv:] = np.nan
            x_b = np.array(jnp.asarray(x_f, jnp.bfloat16), copy=True)
            pm = np.zeros((pad_len,), dtype=bool)
            pm[nv:m_rep] = True
            xs.append(x_b)
            scs.append(sc_f)
            pads.append(pm)
        x_16 = np.concatenate(
            [np.tile(xs[0], (TP, 1)), np.tile(xs[1], (TP, 1))], axis=0
        )
        sc_16 = np.concatenate(
            [np.tile(scs[0], (TP, 1)), np.tile(scs[1], (TP, 1))], axis=0
        )
        pm_16 = np.concatenate([np.tile(pads[0], (TP)), np.tile(pads[1], (TP))], axis=0)
        return (
            xs,
            scs,
            jax.device_put(jnp.asarray(x_16), sh),
            jax.device_put(jnp.asarray(sc_16), sh),
            jax.device_put(jnp.asarray(pm_16), sh),
        )

    def run_pair(x_dev, sc_dev, pm_dev, m_rep: int, *, check_races: bool = False):
        nonlocal use_pallas_ar
        args = (x_dev, sc_dev, dev_bias, pm_dev, *dev_weights, dev_ranks, dev_e0)
        use_pallas_ar = False
        out_d = np.asarray(jax.block_until_ready(fn_dense(*args))).reshape(
            WORLD, m_rep, h
        )
        out_r = np.asarray(jax.block_until_ready(fn_rg(*args))).reshape(WORLD, m_rep, h)
        races_r = False
        if check_races:
            use_pallas_ar = True
            pltpu.reset_tpu_interpret_mode_state()
            with pltpu.force_tpu_interpret_mode(
                pltpu.InterpretParams(detect_races=True)
            ):
                out_p = np.asarray(jax.block_until_ready(fn_rg_pallas(*args))).reshape(
                    WORLD, m_rep, h
                )
                races_r = bool(interpret_pallas_call.races.races_found)
            assert np.array_equal(out_p.view(np.uint16), out_r.view(np.uint16))
        return out_d, out_r, races_r

    results: dict[str, Any] = {
        "kernel_parity": kernel_parity,
        "dense_16dev_bit_identity": dense_16dev_bit_identity,
    }

    # A. Decode buckets M_rep = 16, 32, 48, 64, 80, 96 (M_total = 32..192).
    for m_rep in (16, 32, 48, 64, 80, 96):
        xs, scs, xd, sd, pmd = make_dp_inputs(m_rep, m_rep, m_rep)
        out_d, out_r, races = run_pair(xd, sd, pmd, m_rep, check_races=(m_rep == 16))
        m_tot = DP * m_rep
        rg_eq = (
            bool(np.array_equal(out_d.view(np.uint16), out_r.view(np.uint16)))
            and kernel_parity[str(m_tot)]
            and rg_trace_seen.get(m_tot) == {False, True}
        )
        tp_eq = all(
            np.array_equal(
                out_r[d * TP + t].view(np.uint16), out_r[d * TP].view(np.uint16)
            )
            for d in range(DP)
            for t in range(1, TP)
        )
        dp_diff = not np.array_equal(
            out_r[0].view(np.uint16), out_r[TP].view(np.uint16)
        )
        entry: dict[str, Any] = dict(
            races=races,
            rg_bitwise_equal=rg_eq,
            tp_replicas_identical=tp_eq,
            dp_replicas_distinct=dp_diff,
        )
        for d in range(DP):
            rf, rw = independent_replica_refs(xs[d], scs[d], m_rep)
            entry[f"dp{d}"] = metrics(out_r[d * TP], rf, rw, m_rep)
        results[f"bucket_{m_rep}"] = entry

    # B. Padded non-bucket M_rep = 1, 12, 20 (M_total = 2->16, 24->32, 40->48).
    for m_rep in (1, 12, 20):
        xs, scs, xd, sd, pmd = make_dp_inputs(m_rep, m_rep, m_rep)
        out_d, out_r, races = run_pair(xd, sd, pmd, m_rep, check_races=(m_rep == 1))
        rg_eq = bool(np.array_equal(out_d.view(np.uint16), out_r.view(np.uint16)))
        tp_eq = all(
            np.array_equal(
                out_r[d * TP + t].view(np.uint16), out_r[d * TP].view(np.uint16)
            )
            for d in range(DP)
            for t in range(1, TP)
        )
        entry = dict(races=races, rg_bitwise_equal=rg_eq, tp_replicas_identical=tp_eq)
        for d in range(DP):
            rf, rw = independent_replica_refs(xs[d], scs[d], m_rep)
            entry[f"dp{d}"] = metrics(out_r[d * TP], rf, rw, m_rep)
        results[f"padded_{m_rep}"] = entry

    # C. Asymmetric padding + NaN-poisoned padded rows across DP replicas.
    for tag, m_rep, nv0, nv1 in (
        ("asym_nv48_vs_64_nan", 64, 48, 64),
        ("asym_nv5_vs_0", 16, 5, 0),
        ("asym_nv0_vs_12", 16, 0, 12),
        ("asym_nv0_vs_0", 16, 0, 0),
    ):
        xs, scs, xd, sd, pmd = make_dp_inputs(m_rep, nv0, nv1, poison_pad=True)
        out_d, out_r, races = run_pair(
            xd, sd, pmd, m_rep, check_races=(tag == "asym_nv0_vs_0")
        )
        rg_eq = bool(np.array_equal(out_d.view(np.uint16), out_r.view(np.uint16)))
        finite = bool(np.all(np.isfinite(out_r.astype(np.float32))))
        pos_zero = True
        entry = dict(races=races, rg_bitwise_equal=rg_eq, finite=finite)
        for d, nv in enumerate((nv0, nv1)):
            pad_slice = out_r[d * TP, nv:].astype(np.float32)
            if pad_slice.size and not np.all((pad_slice == 0) & ~np.signbit(pad_slice)):
                pos_zero = False
            if nv > 0:
                rf, rw = independent_replica_refs(xs[d], scs[d], nv)
                entry[f"dp{d}"] = metrics(out_r[d * TP], rf, rw, nv)
        entry["pad_rows_pos_zero"] = pos_zero
        results[tag] = entry

    # D. M_rep > 96 fallback (M_rep = 128, 256 -> M_total = 256, 512).
    for m_rep, nv0, nv1 in ((128, 120, 128), (256, 256, 240)):
        xs, scs, xd, sd, pmd = make_dp_inputs(m_rep, nv0, nv1, poison_pad=True)
        args = (xd, sd, dev_bias, pmd, *dev_weights, dev_ranks, dev_e0)
        out_fb = np.asarray(jax.block_until_ready(fn_rg(*args))).reshape(
            WORLD, m_rep, h
        )
        tp_eq = all(
            np.array_equal(
                out_fb[d * TP + t].view(np.uint16), out_fb[d * TP].view(np.uint16)
            )
            for d in range(DP)
            for t in range(1, TP)
        )
        pos_zero = True
        entry = dict(
            used_fallback=((DP * m_rep) in fallback_traced),
            tp_replicas_identical=tp_eq,
        )
        for d, nv in enumerate((nv0, nv1)):
            pad_slice = out_fb[d * TP, nv:].astype(np.float32)
            if pad_slice.size and not np.all((pad_slice == 0) & ~np.signbit(pad_slice)):
                pos_zero = False
            rf, rw = independent_replica_refs(xs[d], scs[d], nv)
            entry[f"dp{d}"] = metrics(out_fb[d * TP], rf, rw, nv)
        entry["pad_rows_pos_zero"] = pos_zero
        results[f"fallback_{m_rep}"] = entry

    print("RESULT " + json.dumps(results), flush=True)


def _aot_worker() -> None:
    import glob
    import re
    import tempfile

    with tempfile.TemporaryDirectory() as llo_dir:
        os.environ["LIBTPU_INIT_ARGS"] = (
            f"--xla_jf_dump_to={llo_dir} --xla_jf_dump_llo_text=true"
        )
        from jax._src import tpu_custom_call
        from jax.experimental import pallas as pl
        from jax.experimental import topologies
        from jax.sharding import Mesh, NamedSharding
        from jax.sharding import PartitionSpec as P

        topo = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x:2x2x2")
        assert len(topo.devices) == WORLD
        probe_sh = NamedSharding(Mesh(topo.devices[:1], ("x",)), P())
        probe_fn = jax.jit(
            lambda x: pl.pallas_call(lambda src, dst: dst.set(src[...]), out_shape=x)(x)
        )
        try:
            probe_fn.trace(
                jax.ShapeDtypeStruct((8, 128), jnp.bfloat16, sharding=probe_sh)
            ).lower().compile()
        except jax.errors.JaxRuntimeError as exc:
            m_re = re.search(r"expected <= (\d+)", str(exc))
            if m_re is None:
                raise
            max_ver = int(m_re.group(1))
            tpu_custom_call.ir_version_override = lambda: max_ver

        mesh = Mesh(np.asarray(topo.devices), ("d",))
        sh = NamedSharding(mesh, P("d"))
        rep = NamedSharding(mesh, P())
        S = jax.ShapeDtypeStruct

        cfg = GLM52_DP2_EP4TP4
        h, e, el, i, fs, topk = (
            cfg["h"],
            cfg["e"],
            cfg["el"],
            cfg["i"],
            cfg["fs"],
            cfg["topk"],
        )
        b13 = h // cfg["b13"]
        b2 = i // cfg["b2"]

        statics = moe_tp_decode_nvfp4._OpStatics(
            topk=topk,
            routed_scale=ROUTED_SCALE,
            activation="silu",
            use_sparse_core=True,
            onehot_threshold=511,
            use_ep=True,
            router_bias=True,
            fast=True,
            hbm_operands=True,
            ag_pairs=32,
            exchange_pieces=32,
            pad_rows=True,
            split_meta=True,
            row_gather=True,
            row_gather_min_rows=48,
            dp_size=DP,
        )
        body = moe_tp_decode_nvfp4._op_body(statics, WORLD, "d")
        specs = (P("d"), P("d"), P(), P("d")) + (P("d"),) * 10
        fn = jax.jit(
            jax.shard_map(
                body, mesh=mesh, in_specs=specs, out_specs=P("d"), check_vma=False
            )
        )

        import dataclasses

        dense_statics = dataclasses.replace(statics, row_gather=False)
        dense_body = moe_tp_decode_nvfp4._op_body(dense_statics, WORLD, "d")
        dense_fn = jax.jit(
            jax.shard_map(
                dense_body, mesh=mesh, in_specs=specs, out_specs=P("d"), check_vma=False
            )
        )

        def compile_mrep(m_rep: int, target_fn=fn):
            compiled = (
                target_fn.trace(
                    S((WORLD * m_rep, h), jnp.bfloat16, sharding=sh),
                    S((WORLD * m_rep, e), jnp.float32, sharding=sh),
                    S((e,), jnp.float32, sharding=rep),
                    S((WORLD * 512,), jnp.bool_, sharding=sh),
                    S((WORLD * el, h, 2 * i), jnp.float4_e2m1fn, sharding=sh),
                    S((WORLD * el, i, h), jnp.float4_e2m1fn, sharding=sh),
                    S((WORLD * el, b13, 1, 2 * i), jnp.float32, sharding=sh),
                    S((WORLD * el, b2, 1, h), jnp.float32, sharding=sh),
                    S((WORLD * h, 2 * fs), jnp.float8_e4m3fn, sharding=sh),
                    S((WORLD * 2 * fs,), jnp.float32, sharding=sh),
                    S((WORLD * fs, h), jnp.float8_e4m3fn, sharding=sh),
                    S((WORLD * h,), jnp.float32, sharding=sh),
                    S((WORLD, 1, 1), jnp.int32, sharding=sh),
                    S((WORLD, 1, 1), jnp.int32, sharding=sh),
                )
                .lower()
                .compile()
            )
            mem = compiled.memory_analysis()
            hlo = compiled.as_text()
            return mem, hlo

        out: dict[str, Any] = {}
        for m_rep in (32, 48, 64, 80, 96):
            m_tot = DP * m_rep
            mem, hlo = compile_mrep(m_rep)
            sched_files = sorted(
                glob.glob(
                    f"{llo_dir}/*moe_tp_decode_nvfp4*-m_{m_tot}-*-rg*schedule-analysis_final_bundles.txt"
                )
            )
            final_files = sorted(
                glob.glob(
                    f"{llo_dir}/*moe_tp_decode_nvfp4*-m_{m_tot}-*-rg*final_bundles.txt"
                )
            )
            bundles = 0
            if sched_files:
                with open(sched_files[-1]) as fh:
                    for ln in fh:
                        if "total scheduled bundles:" in ln:
                            bundles = int(ln.strip().split()[-1])
                            break
            vmem_to_hbm_spills = 0
            if final_files:
                with open(final_files[-1]) as fh:
                    for ln in fh:
                        if "dma.vmem_to_hbm" in ln and "spill" in ln.lower():
                            vmem_to_hbm_spills += 1
            out[f"mrep_{m_rep}"] = dict(
                compiled=True,
                m_total=m_tot,
                has_rg_kernel=f"-m_{m_tot}-" in hlo and "-rg" in hlo,
                num_partitions_16="num_partitions=16" in hlo,
                spill_bytes=int(getattr(mem, "host_temp_size_in_bytes", 0)),
                vmem_to_hbm_spills=vmem_to_hbm_spills,
                llo_bundles=bundles,
            )

        for m_rep in (48, 64, 80, 96):
            m_tot = DP * m_rep
            mem_d, hlo_d = compile_mrep(m_rep, target_fn=dense_fn)
            nb_m = re.search(
                rf"moe_tp_decode_nvfp4-e_{el}-m_{m_tot}-h_{h}-i_{i}-g_1-fs_{fs}-nb_(\d+)-n_{WORLD}[^\s\"]*",
                hlo_d,
            )
            found_name = nb_m.group(0) if nb_m else ""
            found_nb = int(nb_m.group(1)) if nb_m else 0
            sched_d = sorted(
                p
                for p in glob.glob(
                    f"{llo_dir}/*moe_tp_decode_nvfp4-e_{el}-m_{m_tot}-*schedule-analysis_final_bundles.txt"
                )
                if "-rg" not in os.path.basename(p)
            )
            final_d = sorted(
                p
                for p in glob.glob(
                    f"{llo_dir}/*moe_tp_decode_nvfp4-e_{el}-m_{m_tot}-*final_bundles.txt"
                )
                if "-rg" not in os.path.basename(p)
            )
            bundles_d = 0
            if sched_d:
                with open(sched_d[-1]) as fh:
                    for ln in fh:
                        if "total scheduled bundles:" in ln:
                            bundles_d = int(ln.strip().split()[-1])
                            break
            spills_d = 0
            if final_d:
                with open(final_d[-1]) as fh:
                    for ln in fh:
                        if "dma.vmem_to_hbm" in ln and "spill" in ln.lower():
                            spills_d += 1
            out[f"dense_m_{m_tot}"] = dict(
                compiled=True,
                m_total=m_tot,
                nb=found_nb,
                kernel_name=found_name,
                has_dense_kernel=bool(found_name) and "-rg" not in found_name,
                num_partitions_16="num_partitions=16" in hlo_d,
                spill_bytes=int(getattr(mem_d, "host_temp_size_in_bytes", 0)),
                vmem_to_hbm_spills=spills_d,
                llo_bundles=bundles_d,
            )

        mem_12, hlo_12 = compile_mrep(12)
        out["mrep_12_padded"] = dict(
            compiled=True,
            has_nvfp4_kernel="moe_tp_decode_nvfp4-e_" in hlo_12 and "-m_32-" in hlo_12,
            spill_bytes=int(getattr(mem_12, "host_temp_size_in_bytes", 0)),
        )

        mem_128, hlo_128 = compile_mrep(128)
        out["mrep_128_fallback"] = dict(
            compiled=True,
            has_nvfp4_kernel="moe_tp_decode_nvfp4-e_" in hlo_128,
            has_gmm_v2="gmm_v2" in hlo_128,
            spill_bytes=int(getattr(mem_128, "host_temp_size_in_bytes", 0)),
        )

        print("RESULT " + json.dumps(out), flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["numerical_worker"]:
        _numerical_worker()
    elif sys.argv[1:] == ["aot_worker"]:
        _aot_worker()
