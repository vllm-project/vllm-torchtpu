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
"""TPU_MINIMAX_M3_COMBINE_RS keeps the compiled region's placeholder lists
(tests/utils/placeholder_signature.py): the fused combine reduce-scatter op
must take the MoE layer's buffers in the order the served shared-in-combine
op followed by the qrs row reduce-scatter does, or the warmup cannot hand
buckets between traces (ShapeSpecializationError at startup).

Checked at the op (per-layer and MK-backbone stacked operands, bf16 and e4m3
rows) and through MiniMaxM3MoE's shared-in-combine forward with the real
NVFP4 apply_monolithic_shared, with TPU_MINIMAX_M3_SP_LOCAL_ROUTE's routing
input and with the MoE's own router."""

import os

os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=8")

import types  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

pytest.importorskip("torch_tpu")
jax = pytest.importorskip("jax")

from jax.sharding import Mesh  # noqa: E402

from tests.utils.placeholder_signature import assert_same_placeholders  # noqa: E402

N, H, E, TOPK, KS, INTER, L = 8, 6144, 16, 4, 384, 768, 4
ACT = "swigluoai_uninterleave"
NUM_TOKENS = (4096, 8192)


class _Group:
    ranks = list(range(N))
    world_size = N


def _param(*shape, dtype=torch.bfloat16):
    return torch.nn.Parameter(
        torch.empty(*shape, dtype=dtype, device="meta"), requires_grad=False
    )


@pytest.fixture(name="armed")
def armed_fixture(monkeypatch):
    """A qar_reduce_scatter armed over 8 CPU devices (the served op object;
    the layout table's values are only read when the fused op is built)."""
    if len(jax.devices()) < N:
        pytest.skip("needs XLA_FLAGS=--xla_force_host_platform_device_count=8")
    from vllm_torchtpu import envs
    from vllm_torchtpu.distributed import pallas_all_reduce as par
    from vllm_torchtpu.kernels.collectives import qar_reduce_scatter as qrs
    from vllm_torchtpu.layers.adapter import fused_moe as fm
    from vllm_torchtpu.models.minimax_m3 import model

    mesh = Mesh(np.array(jax.devices()[:N]), ("x",))
    monkeypatch.setattr(model, "get_tp_group", lambda: _Group())
    monkeypatch.setattr(envs, "TPU_MINIMAX_M3_SP_QRS", True)
    monkeypatch.setattr(fm, "_fused_moe_shared_rs_cache", {})
    monkeypatch.setattr(fm, "_fused_moe_shared_kernel_cache", {})
    monkeypatch.setenv("ONEHOT_MOE_PERMUTE_THRESHOLD", "2048")
    tab = np.zeros((6, N), np.int32)
    tab[qrs.OWNER] = np.arange(N)
    rec = par._Armed(
        ranks=tuple(range(N)),
        op=None,
        rank=torch.zeros((1, 1), dtype=torch.int32, device="meta"),
        rank_ordered=True,
        rs_op=par._make_rs_op(mesh, 4096),
        qrs_tab=tab,
        qrs_min_rows=4096,
        mesh=mesh,
    )
    monkeypatch.setattr(par, "_ARMED", rec)
    return rec


class _Experts(torch.nn.Module):
    """A routed-experts layer's buffers, per layer or as [L, ...] stacks."""

    def __init__(self, stacked):
        super().__init__()
        lead = (L,) if stacked else ()
        self.w13_weight = _param(*lead, E, H, 2 * INTER, dtype=torch.float8_e4m3fn)
        self.w2_weight = _param(*lead, E, INTER, H, dtype=torch.float8_e4m3fn)
        self.w13_weight_scale = _param(*lead, E, 1, 1, 2 * INTER, dtype=torch.float32)
        self.w2_weight_scale = _param(*lead, E, 1, 1, H, dtype=torch.float32)
        self.shared_w = _param(*lead, KS, H, dtype=torch.float8_e4m3fn)
        self.shared_scale = _param(*lead, H, dtype=torch.float32)
        self.register_buffer(
            "_experts_start", torch.empty((), dtype=torch.int32, device="meta")
        )
        self.stacked = stacked

    def op_args(self, e4m3_rows):
        from vllm_torchtpu.layers.adapter import fused_moe as fm

        statics = dict(topk=TOPK, activation=ACT, native_experts=None)
        stacked = dict(stacked=True) if self.stacked else {}
        if e4m3_rows:
            stacked["e4m3_rows"] = True
        fm.prebuild_fused_moe_shared_kernel(use_ep=True, **statics, **stacked)
        return statics

    def call(self, x, row_scale, weights, ids, act, reduce_scatter):
        from vllm_torchtpu.layers.adapter import fused_moe as fm

        layer = (
            torch.full((1,), 2, dtype=torch.int32, device="meta")
            if self.stacked
            else None
        )
        return fm.fused_moe_gmm_shared(
            hidden_states=x,
            w1=self.w13_weight,
            w2=self.w2_weight,
            w1_scale=self.w13_weight_scale,
            w2_scale=self.w2_weight_scale,
            topk_weights=weights,
            topk_ids=ids,
            experts_start=self._experts_start,
            shared_act=act,
            shared_w=self.shared_w,
            shared_scale=self.shared_scale,
            topk=TOPK,
            activation=ACT,
            layer=layer,
            hidden_row_scale=row_scale,
            reduce_scatter=reduce_scatter,
        )


@pytest.mark.parametrize("stacked", [False, True], ids=["per_layer", "stacked"])
@pytest.mark.parametrize("e4m3_rows", [False, True], ids=["bf16_rows", "e4m3_rows"])
def test_fused_op_keeps_placeholders(armed, stacked, e4m3_rows):
    from vllm_torchtpu.layers.adapter import fused_moe as fm
    from vllm_torchtpu.models.minimax_m3 import model

    layer = _Experts(stacked)
    statics = layer.op_args(e4m3_rows)
    fm.prebuild_fused_moe_shared_rs_kernel(
        armed, parts=4, stacked=stacked, e4m3_rows=e4m3_rows, **statics
    )

    def served(x, s, w, i, act):
        out = layer.call(x, s if e4m3_rows else None, w, i, act, None)
        return model._reduce_scatter_rows(out)

    def fused(x, s, w, i, act):
        return layer.call(x, s if e4m3_rows else None, w, i, act, armed)

    def make_args(t):
        dt = torch.float8_e4m3fn if e4m3_rows else torch.bfloat16
        return (
            torch.empty((t, H), dtype=dt, device="meta"),
            torch.empty((t, 1), dtype=torch.float32, device="meta"),
            torch.empty((t, TOPK), dtype=torch.bfloat16, device="meta"),
            torch.empty((t, TOPK), dtype=torch.int32, device="meta"),
            torch.empty((t, KS), dtype=torch.bfloat16, device="meta"),
        )

    assert_same_placeholders({"served": served, "fused": fused}, make_args, NUM_TOKENS)


class _NvMethod:
    """VllmNvfp4MoEMethod's state apply_monolithic_shared reads, with its
    routing reduced to parameter reads in the same places (the router path
    reads the score bias; the routing-input path does not)."""

    _tpu_activation_str = ACT

    def _gmm_route(self, layer, x, router_logits):
        scores = torch.sigmoid(router_logits) + layer.bias
        w, i = torch.topk(scores, TOPK, dim=-1)
        return w.to(torch.bfloat16), i.to(torch.int32)

    def route_physical(self, layer, weights, ids, padding_done):
        return weights, ids, ids


class _Gate(torch.nn.Module):
    """GateLinear's call: f32 router logits."""

    def __init__(self):
        super().__init__()
        self.weight = _param(E, H, dtype=torch.float32)

    def forward(self, x):
        return torch.nn.functional.linear(x.float(), self.weight), None


class _Shared(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_up = _param(H, 2 * KS)
        self.down_proj = types.SimpleNamespace(
            weight=_param(KS, H, dtype=torch.float8_e4m3fn),
            weight_scale=_param(H, dtype=torch.float32),
        )
        # Registered so dynamo lifts them as the module's parameters.
        self.dw = self.down_proj.weight
        self.ds = self.down_proj.weight_scale

    def activation(self, x):
        if isinstance(x, tuple):
            x = (x[0].float() * x[1]).to(torch.bfloat16)
        return (x @ self.gate_up)[:, :KS]


def _moe(armed):
    from vllm_torchtpu.layers.adapter.quantization.nvfp4 import VllmNvfp4MoEMethod
    from vllm_torchtpu.models.minimax_m3 import moe as mm

    experts = _Experts(stacked=False)
    experts.bias = _param(E, dtype=torch.float32)
    experts.moe_config = types.SimpleNamespace(experts_per_token=TOPK)
    method = _NvMethod()
    method.apply_monolithic_shared = types.MethodType(
        VllmNvfp4MoEMethod.apply_monolithic_shared, method
    )
    method.prebuild_shared_rs = types.MethodType(
        VllmNvfp4MoEMethod.prebuild_shared_rs, method
    )
    experts.quant_method = method
    moe = object.__new__(mm.MiniMaxM3MoE)
    torch.nn.Module.__init__(moe)
    moe.gate = _Gate()
    moe.shared_experts = _Shared()
    moe.routed = experts
    moe.experts = types.SimpleNamespace(routed_experts=experts)
    return moe


@pytest.mark.parametrize("local_route", [False, True], ids=["router", "local_route"])
def test_moe_forward_keeps_placeholders(armed, monkeypatch, local_route):
    """MiniMaxM3MoE.forward on an SP step's e4m3 rows, through the real
    _forward_shared_in_combine and NVFP4 apply_monolithic_shared: with the
    fused op the layer reads its buffers in the served order, whether the
    routing comes in (TPU_MINIMAX_M3_SP_LOCAL_ROUTE) or from the router."""
    from vllm_torchtpu import envs
    from vllm_torchtpu.layers.adapter import fused_moe as fm
    from vllm_torchtpu.models.minimax_m3 import model
    from vllm_torchtpu.models.minimax_m3 import moe as mm

    for flag in ("TPU_MINIMAX_M3_SP_E4M3_SHARED", "TPU_MOE_SP_E4M3_LHS"):
        monkeypatch.setattr(envs, flag, True)
    monkeypatch.setattr(envs, "TPU_MINIMAX_M3_SP_LOCAL_ROUTE", local_route)
    monkeypatch.setattr(mm.MiniMaxM3MoE, "_shared_in_combine", lambda self, n: True)
    moe = _moe(armed)
    statics = dict(topk=TOPK, activation=ACT, native_experts=None)
    for e4m3_rows in (False, True):
        fm.prebuild_fused_moe_shared_kernel(
            use_ep=True, **statics, **({"e4m3_rows": True} if e4m3_rows else {})
        )
    moe.experts.routed_experts.quant_method.prebuild_shared_rs(moe.routed, armed, 4)

    def forward(q8, scale, w, i, reduce_scatter):
        routing = (lambda: (w, i, False)) if local_route else None
        return moe((q8, scale), routing=routing, reduce_scatter=reduce_scatter)

    def served(q8, scale, w, i):
        return model._reduce_scatter_rows(forward(q8, scale, w, i, None))

    def fused(q8, scale, w, i):
        return forward(q8, scale, w, i, armed)

    def make_args(t):
        return (
            torch.empty((t, H), dtype=torch.float8_e4m3fn, device="meta"),
            torch.empty((t, 1), dtype=torch.float32, device="meta"),
            torch.empty((t, TOPK), dtype=torch.bfloat16, device="meta"),
            torch.empty((t, TOPK), dtype=torch.int32, device="meta"),
        )

    assert_same_placeholders({"served": served, "fused": fused}, make_args, NUM_TOKENS)


def test_fused_op_reads_rank_last(armed):
    """The fused op's operands are the shared-in-combine op's, then the rank
    (where the qrs op reads it): checked on the op schema."""
    from vllm_torchtpu.layers.adapter import fused_moe as fm

    names = fm._shared_rs_operand_names(tp_dense=True, stacked=True, e4m3_rows=True)
    assert names[:2] == ["hidden_states", "hidden_row_scale"]
    assert names[-3:] == ["tp_dense_s", "layer", "rank"]


def test_per_rank_scalar_under_replicated_spec():
    """The fused op passes experts_start (a 0-d value that differs per rank)
    with spec P(), as its op body takes it: each device's shard_map body must
    read its own buffer, not device 0's."""
    if len(jax.devices()) < N:
        pytest.skip("needs XLA_FLAGS=--xla_force_host_platform_device_count=8")
    from jax.sharding import NamedSharding
    from jax.sharding import PartitionSpec as P

    devs = jax.devices()[:N]
    mesh = Mesh(np.array(devs), ("x",))
    rep = NamedSharding(mesh, P())
    start = jax.make_array_from_single_device_arrays(
        (), rep, [jax.device_put(np.int32(18 * i), d) for i, d in enumerate(devs)]
    )
    x = jax.device_put(np.zeros(N, np.int32), NamedSharding(mesh, P("x")))
    f = jax.shard_map(
        lambda s, x: s.reshape(1) + x,
        mesh=mesh,
        in_specs=(P(), P("x")),
        out_specs=P("x"),
        check_vma=False,
    )
    got = jax.jit(lambda s, x: f(jax.device_put(s, rep), x))(start, x)
    np.testing.assert_array_equal(np.asarray(got), 18 * np.arange(N))
