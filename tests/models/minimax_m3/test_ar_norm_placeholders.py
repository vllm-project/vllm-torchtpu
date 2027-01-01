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
"""TPU_MINIMAX_M3_AR_NORM_* (models/minimax_m3/ar_norm.py): the op pair over
8 CPU devices (jax_op smoke) and the armed layer forward's placeholder lists
(tests/utils/placeholder_signature.py) across buckets that take the stats op
(a qkv_proj that normalizes in its kernel) or the stats_qkv op (qkv_proj in the
all-reduce call), buckets that take the norm op, and buckets whose o_proj runs
in the attention-exit call (the norm_o op).
The ops pick the kernel or the XLA math per static size inside, so only the
layer's own branch can change the inputs; flag off vs on legitimately differs
(o_proj's and the FFN's reductions move into the ops)."""

import os

os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=8")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402

pytest.importorskip("torch_tpu")
jax = pytest.importorskip("jax")

from jax.sharding import Mesh  # noqa: E402

from tests.utils.placeholder_signature import assert_same_placeholders  # noqa: E402

N = 8
H, QKV_N, OPROJ_K = 512, 256, 256
# norm-op bucket, then stats (or stats_qkv) + norm_o buckets (WIDEN_FROM): the
# ops pick their fused kernel per static size inside
NUM_TOKENS = (16, 64, 128)
WIDEN_FROM = 64


def _mesh():
    if len(jax.devices()) < N:
        pytest.skip("needs XLA_FLAGS=--xla_force_host_platform_device_count=8")
    return Mesh(np.array(jax.devices()[:N]), ("x",))


def _ops():
    from vllm_torchtpu.distributed import pallas_all_reduce as par
    from vllm_torchtpu.models.minimax_m3 import ar_norm

    mesh = _mesh()
    armed = par._Armed(
        ranks=tuple(range(N)),
        op=None,
        rank=torch.zeros((1, 1), dtype=torch.int32, device="meta"),
        rank_ordered=True,
        mesh=mesh,
        max_bytes=1 << 20,
        op_args=(mesh, 1 << 20, 0, 0, 0, None, None),
    )
    return ar_norm._make_ops(armed, H, 1e-6, 128, 512)


def _param(*shape, dtype=torch.bfloat16):
    return nn.Parameter(
        torch.empty(shape, dtype=dtype, device="meta"), requires_grad=False
    )


class _Linear(nn.Module):
    def __init__(self, k, n):
        super().__init__()
        self.weight = _param(k, n)
        self.weight_scale = _param(n)


class _Norm(nn.Module):
    def __init__(self, hoist: bool = False):
        super().__init__()
        self.weight = _param(H)
        self.variance_epsilon = 1e-6
        if hoist:
            self.register_buffer(
                "_hoisted_weight_f32",
                torch.empty((H,), dtype=torch.float32, device="meta"),
                persistent=False,
            )

    def forward(self, x):
        w = getattr(self, "_hoisted_weight_f32", None)
        if w is not None:
            return x * w.to(x.dtype)
        return x * (1.0 + self.weight)


class _Attn(nn.Module):
    """qkv_proj / o_proj and an attention stand-in; takes NormedRows."""

    def __init__(self):
        super().__init__()
        self.qkv_proj = _Linear(H, QKV_N)
        self.o_proj = _Linear(OPROJ_K, H)

    def forward(
        self, positions, hidden_states, index_reuse=None, project=True, qkv=None
    ):
        from vllm_torchtpu.models.minimax_m3.quant import NormedRows

        if qkv is not None:
            hidden_states = None
        elif isinstance(hidden_states, NormedRows):
            hidden_states = (
                hidden_states.rows.float()
                * hidden_states.inv_rms[:, None]
                * hidden_states.weight
            ).to(torch.bfloat16)
        if qkv is None:  # `apply` / `apply_normed_rows` read the scale too
            qkv = hidden_states @ self.qkv_proj.weight * self.qkv_proj.weight_scale
        if not project:
            return qkv[:, :OPROJ_K]
        return qkv[:, :OPROJ_K] @ self.o_proj.weight * self.o_proj.weight_scale


class _Mlp(nn.Module):
    def forward(self, x):
        return x * 3


class _Layer(nn.Module):
    def __init__(self, ops, qkv_in_ar=True, hoist=False):
        super().__init__()
        self.self_attn = _Attn()
        self.input_layernorm = _Norm(hoist=hoist)
        self.post_attention_layernorm = _Norm(hoist=hoist)
        self.mlp = _Mlp()
        self.is_moe_layer = False
        self._ar_norm_ops = ops[:2]
        self._ar_norm_proj_op = ops[2]
        self._ar_norm_qkv_op = ops[3] if qkv_in_ar else None
        self.register_buffer(
            "_mesh_rank",
            torch.zeros((1, 1), dtype=torch.int32, device="meta"),
            persistent=False,
        )


def _forward(layers):
    from vllm_torchtpu.models.minimax_m3.model import MiniMaxM3DecoderLayer

    def fn(positions, x):
        partial, residual = x, None
        for layer in layers:
            partial, residual, _ = MiniMaxM3DecoderLayer.forward_ar_norm(
                layer, positions, partial, residual
            )
        return partial + residual

    return fn


def _args(t):
    return (
        torch.empty((t,), dtype=torch.int64, device="meta"),
        torch.empty((t, H), dtype=torch.bfloat16, device="meta"),
    )


def test_ops_construct():
    op_stats, op_norm, op_norm_o, op_stats_qkv = _ops()
    assert "minimax_m3_ar_stats" in str(op_stats)
    assert "minimax_m3_ar_norm" in str(op_norm)
    assert "minimax_m3_ar_norm_o" in str(op_norm_o)
    assert "minimax_m3_ar_stats_qkv" in str(op_stats_qkv)


@pytest.mark.parametrize("hoist", [False, True])
@pytest.mark.parametrize("qkv_in_ar", [True, False])
def test_stats_and_norm_buckets_keep_placeholders(monkeypatch, qkv_in_ar, hoist):
    from vllm_torchtpu.models.minimax_m3 import quant

    monkeypatch.setattr(
        quant, "widen_norm_applies", lambda layer, rows: rows >= WIDEN_FROM
    )
    ops = _ops()
    layers = [_Layer(ops, qkv_in_ar, hoist=hoist), _Layer(ops, qkv_in_ar, hoist=hoist)]
    assert_same_placeholders({"armed": _forward(layers)}, _args, NUM_TOKENS)


def test_proj_block_is_the_widening_kernels():
    """The prologue's bits equal the widening kernel's only on its column block."""
    from vllm_torchtpu.kernels.collectives import tp_all_reduce_rh as rh
    from vllm_torchtpu.models.minimax_m3.kernels import e4m3_dot

    assert rh.PROJ_COLS == e4m3_dot._WIDEN_COLS


@pytest.mark.parametrize("wire", ["e4m3", "e4m3rs"])
def test_ar_norm_e4m3_kernel_args_and_vmem(monkeypatch, wire):
    """ar_norm accepts e4m3/e4m3rs payload modes, uses bf16 rh_transport (xchg,
    parts) on M=96 fallback, and accounts for q_ag VMEM on e4m3 vs e4m3rs."""
    from vllm_torchtpu.distributed import pallas_all_reduce as par
    from vllm_torchtpu.kernels.collectives import tp_all_reduce_rh as rh
    from vllm_torchtpu.models.minimax_m3 import ar_norm

    monkeypatch.setenv("TPU_TP_PALLAS_ALL_REDUCE_RH_MODE", "bf16")
    monkeypatch.setenv("TPU_TP_PALLAS_ALL_REDUCE_RH_WIRE", wire)
    monkeypatch.setenv("TPU_TP_PALLAS_ALL_REDUCE_RH_MIN_ROWS", "64")
    monkeypatch.setenv("TPU_TP_PALLAS_ALL_REDUCE_RH_MAX_ROWS", "512")
    monkeypatch.setenv("TPU_TP_PALLAS_ALL_REDUCE_RH_BF16_ROWS", "512")
    monkeypatch.setenv("TPU_TP_PALLAS_ALL_REDUCE_RH_PARTS", "2")
    monkeypatch.setenv("TPU_TP_PALLAS_ALL_REDUCE_HIER_ROWS", "64")
    monkeypatch.setenv("TPU_TP_PALLAS_ALL_REDUCE_HIER_MIN_ROWS", "32")
    monkeypatch.delenv("TPU_TP_PALLAS_ALL_REDUCE_RH_PLAN", raising=False)

    mesh = _mesh()
    rh_tab = np.zeros((16, N), dtype=np.int32)
    hier_tab = np.zeros((4, N), dtype=np.int32)
    armed = par._Armed(
        ranks=tuple(range(N)),
        op=None,
        rank=torch.zeros((1, 1), dtype=torch.int32, device="meta"),
        rank_ordered=True,
        mesh=mesh,
        max_bytes=786432,
        op_args=(mesh, 786432, 16, 0, 0, hier_tab, rh_tab),
    )
    hidden = 6144
    # M=64: captured by hier_full -> ar_norm leaves it to the fallback path.
    assert ar_norm.kernel_args(armed, 64, hidden, 64, 512, "norm") is None
    # M=96: falls back to bf16 with PLANS[6144] (xchg=True, parts=3) for norm;
    # stats and o_proj prologue are skipped on non-q_supported rows.
    args_96 = ar_norm.kernel_args(armed, 96, hidden, 64, 512, "norm")
    assert args_96 is not None
    assert args_96["mode"] == wire
    assert args_96["xchg"] is True and args_96["parts"] == 3
    assert ar_norm.kernel_args(armed, 96, hidden, 64, 512, "stats") is None
    assert ar_norm.proj_kernel_args(armed, 96, hidden, 1024, 64, 512) is None
    # M=128: native e4m3/e4m3rs path for norm, stats, and o_proj prologue.
    for op in ("norm", "stats"):
        args_128 = ar_norm.kernel_args(armed, 128, hidden, 64, 512, op)
        assert args_128 is not None and args_128["mode"] == wire
        assert "xchg" not in args_128 and args_128["parts"] == 2
    proj_128 = ar_norm.proj_kernel_args(armed, 128, hidden, 1024, 64, 512)
    assert proj_128 is not None and proj_128["mode"] == wire
    assert "xchg" not in proj_128
    # Verify full MiniMax-M3.1 row windows under the 48 MiB epilogue cap and
    # 54 MiB total cap (both o_proj prologue and 2688-col stats_qkv up to 480).
    if wire == "e4m3":
        assert [
            r
            for r in range(128, 513, 32)
            if ar_norm.proj_kernel_args(armed, r, hidden, 1024, 64, 512) is not None
        ] == list(range(128, 481, 32))
        assert [
            r
            for r in range(128, 513, 32)
            if ar_norm.stats_qkv_kernel_args(armed, r, hidden, 2688, 64, 512)
            is not None
        ] == list(range(128, 481, 32))
        assert [
            r
            for r in range(128, 513, 32)
            if ar_norm.stats_qkv_kernel_args(armed, r, hidden, 1536, 64, 512)
            is not None
        ] == list(range(128, 513, 32))
    # Verify q_ag VMEM accounting: e4m3 (q_ag=True) needs strictly more VMEM
    # than e4m3rs (q_ag=False); tighten cap right between the two budgets.
    vmem_ag = rh.q_vmem_bytes(128, hidden, True, "norm", 1024)
    vmem_rs = rh.q_vmem_bytes(128, hidden, False, "norm", 1024)
    assert vmem_ag > vmem_rs
    mid_cap = (vmem_ag + vmem_rs) // 2 + (4 << 20)
    monkeypatch.setattr(par, "RH_EXT_VMEM_BYTES", mid_cap)
    got_mid = ar_norm.proj_kernel_args(armed, 128, hidden, 1024, 64, 512)
    if wire == "e4m3":
        assert got_mid is None
    else:
        assert got_mid is not None
    # Verify stats_qkv_kernel_args enforces q_limit_bytes vs RH_EXT_VMEM_BYTES
    # and q_vmem_total_bytes vs Q_VMEM_TOTAL_BYTES.
    lim_ag = rh.q_limit_bytes(256, hidden, 2, True, "stats", 0, 2688, "e4m3")
    lim_rs = rh.q_limit_bytes(256, hidden, 2, False, "stats", 0, 2688, "e4m3")
    assert lim_ag > lim_rs
    monkeypatch.setattr(par, "RH_EXT_VMEM_BYTES", (lim_ag + lim_rs) // 2)
    got_qkv = ar_norm.stats_qkv_kernel_args(armed, 256, hidden, 2688, 64, 512)
    if wire == "e4m3":
        assert got_qkv is None
    else:
        assert got_qkv is not None
    # Tighten Q_VMEM_TOTAL_BYTES below 480-row total (while RH_EXT_VMEM_BYTES allows).
    monkeypatch.setattr(par, "RH_EXT_VMEM_BYTES", 48 << 20)
    tot_480 = rh.q_vmem_total_bytes(
        480, hidden, 2, rh._q_ag(wire), "stats", 0, 2688, "e4m3"
    )
    monkeypatch.setattr(rh, "Q_VMEM_TOTAL_BYTES", tot_480 - 1)
    assert ar_norm.stats_qkv_kernel_args(armed, 480, hidden, 2688, 64, 512) is None
    monkeypatch.setattr(rh, "Q_VMEM_TOTAL_BYTES", 54 << 20)
    # Verify kernel_args enforces q_ag VMEM accounting for e4m3 vs e4m3rs.
    vmem_k_ag = rh.q_vmem_bytes(512, hidden, True, "norm")
    vmem_k_rs = rh.q_vmem_bytes(512, hidden, False, "norm")
    assert vmem_k_ag > vmem_k_rs
    mid_k = (vmem_k_ag + vmem_k_rs) // 2 + (4 << 20)
    monkeypatch.setattr(par, "RH_EXT_VMEM_BYTES", mid_k)
    got_k512 = ar_norm.kernel_args(armed, 512, hidden, 64, 512, "norm")
    if wire == "e4m3":
        assert got_k512 is None
    else:
        assert got_k512 is not None
    # Verify M=96 norm VMEM check accounts for xchg buffer.
    vmem_96_x = rh.vmem_bytes(96, hidden, "bf16", True, True)
    vmem_96_no = rh.vmem_bytes(96, hidden, "bf16", True, False)
    assert vmem_96_x > vmem_96_no
    mid_96 = (vmem_96_x + vmem_96_no) // 2 + (4 << 20)
    monkeypatch.setattr(par, "RH_EXT_VMEM_BYTES", mid_96)
    assert ar_norm.kernel_args(armed, 96, hidden, 64, 512, "norm") is None


def test_body_stats_qkv_dispatch_and_norm_epilogue_fallback(monkeypatch):
    """body_stats_qkv dispatches to all_reduce_add_norm_proj across qkv_rows
    whenever plan_holds (even where widen_norm_matmul_kernel is False, e.g.
    rows=448, n=2688), falls back to norm epilogue + widen_planned_matmul on
    non-kernel fallback rows (e.g. rows=512), and keeps stats +
    widen_norm_planned_matmul where widen_norm_matmul_kernel is True (rows=128)."""
    from vllm_torchtpu.distributed import pallas_all_reduce as par
    from vllm_torchtpu.kernels.collectives import tp_all_reduce_rh as rh
    from vllm_torchtpu.models.minimax_m3 import ar_norm, quant

    monkeypatch.setenv("TPU_TP_PALLAS_ALL_REDUCE_RH_MODE", "bf16")
    monkeypatch.setenv("TPU_TP_PALLAS_ALL_REDUCE_RH_WIRE", "e4m3")
    monkeypatch.setenv("TPU_TP_PALLAS_ALL_REDUCE_RH_MIN_ROWS", "64")
    monkeypatch.setenv("TPU_TP_PALLAS_ALL_REDUCE_RH_MAX_ROWS", "512")
    monkeypatch.setenv("TPU_TP_PALLAS_ALL_REDUCE_RH_BF16_ROWS", "512")
    monkeypatch.setenv("TPU_TP_PALLAS_ALL_REDUCE_RH_PARTS", "2")
    monkeypatch.setenv("TPU_TP_PALLAS_ALL_REDUCE_HIER_ROWS", "64")
    monkeypatch.setenv("TPU_TP_PALLAS_ALL_REDUCE_HIER_MIN_ROWS", "32")
    monkeypatch.delenv("TPU_TP_PALLAS_ALL_REDUCE_RH_PLAN", raising=False)

    mesh = _mesh()
    armed = par._Armed(
        ranks=tuple(range(N)),
        op=None,
        rank=torch.zeros((1, 1), dtype=torch.int32, device="meta"),
        rank_ordered=True,
        mesh=mesh,
        max_bytes=786432,
        op_args=(
            mesh,
            786432,
            16,
            0,
            0,
            np.zeros((4, N), np.int32),
            np.zeros((16, N), np.int32),
        ),
    )
    calls = []
    monkeypatch.setattr(
        rh,
        "all_reduce_add_norm_proj",
        lambda x, res, weight, w, s, rank, **kw: (
            calls.append("proj") or (x[:, : w.shape[1]], res)
        ),
    )
    monkeypatch.setattr(
        rh,
        "all_reduce_add_norm",
        lambda x, res, weight, rank, **kw: calls.append("norm") or (x, res),
    )
    monkeypatch.setattr(
        rh,
        "all_reduce_add_stats",
        lambda x, res, rank, **kw: calls.append("stats") or (res, x[:, 0]),
    )
    monkeypatch.setattr(
        quant,
        "widen_planned_matmul",
        lambda x, w, s, plan: calls.append("widen_matmul") or x[:, : w.shape[1]],
    )
    monkeypatch.setattr(
        quant,
        "widen_norm_planned_matmul",
        lambda r, inv, weight, w, s, plan: (
            calls.append("widen_norm_matmul") or r[:, : w.shape[1]]
        ),
    )
    hidden, qkv_n = 6144, 2688
    _, _, _, body_stats_qkv = ar_norm._op_bodies(
        armed,
        hidden,
        1e-6,
        64,
        512,
        qkv_plan="97-512",
        qkv_rows=(256, 448),
    )
    w = np.zeros((hidden, qkv_n), dtype=np.float32)
    s = np.ones((qkv_n,), dtype=np.float32)
    gw = np.ones((hidden,), dtype=np.float32)
    rank = np.zeros((1,), dtype=np.int32)

    # 448 rows: widen_norm_matmul_kernel is False for 2688 cols, yet stats_qkv
    # fuses via plan_holds + stats_qkv_kernel_args.
    assert not quant.widen_norm_matmul_kernel("97-512", 448, hidden, qkv_n)
    calls.clear()
    body_stats_qkv(np.zeros((448, hidden)), np.zeros((448, hidden)), gw, rank, w, s)
    assert calls == ["proj"]

    # 512 rows: outside qkv_rows, widen_norm_matmul_kernel is False -> norm
    # epilogue + widen_planned_matmul (no XLA norm).
    assert not quant.widen_norm_matmul_kernel("97-512", 512, hidden, qkv_n)
    calls.clear()
    body_stats_qkv(np.zeros((512, hidden)), np.zeros((512, hidden)), gw, rank, w, s)
    assert calls == ["norm", "widen_matmul"]

    # 128 rows: outside qkv_rows (256..448), widen_norm_matmul_kernel is True ->
    # stats epilogue + widen_norm_planned_matmul.
    assert quant.widen_norm_matmul_kernel("97-512", 128, hidden, qkv_n)
    calls.clear()
    body_stats_qkv(np.zeros((128, hidden)), np.zeros((128, hidden)), gw, rank, w, s)
    assert calls == ["stats", "widen_norm_matmul"]


def test_arm_qkv_rows_respects_plan_gaps(monkeypatch):
    """arm() must filter qkv_rows with quant.plan_holds so a multi-span plan
    gap (e.g. 128-128;384-448 with QKV_MIN..MAX=224..288) does not arm
    _ar_norm_qkv_op on gap rows."""
    import types

    from vllm.model_executor.layers.layernorm import GemmaRMSNorm

    from vllm_torchtpu.distributed import pallas_all_reduce as par
    from vllm_torchtpu.models.minimax_m3 import ar_norm, quant, sp_o_proj
    from vllm_torchtpu.models.minimax_m3 import model as mm_mod

    monkeypatch.setenv("TPU_TP_PALLAS_ALL_REDUCE_RH_MODE", "bf16")
    monkeypatch.setenv("TPU_TP_PALLAS_ALL_REDUCE_RH_WIRE", "e4m3")
    monkeypatch.setenv("TPU_TP_PALLAS_ALL_REDUCE_RH_MIN_ROWS", "64")
    monkeypatch.setenv("TPU_TP_PALLAS_ALL_REDUCE_RH_MAX_ROWS", "512")
    monkeypatch.setenv("TPU_TP_PALLAS_ALL_REDUCE_RH_BF16_ROWS", "512")
    monkeypatch.setenv("TPU_TP_PALLAS_ALL_REDUCE_RH_PARTS", "2")
    monkeypatch.setenv("TPU_TP_PALLAS_ALL_REDUCE_HIER_ROWS", "64")
    monkeypatch.setenv("TPU_TP_PALLAS_ALL_REDUCE_HIER_MIN_ROWS", "32")
    monkeypatch.setenv("TPU_MINIMAX_M3_AR_NORM_QKV", "1")
    monkeypatch.setenv("TPU_MINIMAX_M3_AR_NORM_QKV_MIN_ROWS", "224")
    monkeypatch.setenv("TPU_MINIMAX_M3_AR_NORM_QKV_MAX_ROWS", "288")
    monkeypatch.setenv("TPU_MINIMAX_M3_AR_NORM_O_PROJ", "0")
    monkeypatch.delenv("TPU_TP_PALLAS_ALL_REDUCE_RH_PLAN", raising=False)
    monkeypatch.delenv("TPU_MINIMAX_M3_FP8_W8A8_MAX_ROWS", raising=False)
    monkeypatch.delenv("TPU_MINIMAX_M3_FP8_CAST_MIN_ROWS", raising=False)
    monkeypatch.delenv("TPU_MINIMAX_M3_FP8_CAST_NORM", raising=False)

    hidden, qkv_n = 6144, 2688
    mesh = _mesh()
    armed = par._Armed(
        ranks=tuple(range(N)),
        op=None,
        rank=torch.zeros((1, 1), dtype=torch.int32),
        rank_ordered=True,
        mesh=mesh,
        max_bytes=786432,
        op_args=(
            mesh,
            786432,
            16,
            0,
            0,
            np.zeros((4, N), np.int32),
            np.zeros((16, N), np.int32),
        ),
    )

    class _FakeLinear(torch.nn.Module):
        def __init__(self, k, n, plan=None):
            super().__init__()
            self.reduce_results = True
            self.weight = torch.nn.Parameter(
                torch.zeros((n, k), dtype=torch.float8_e4m3fn), requires_grad=False
            )
            if plan is not None:
                self.__dict__[quant._WIDEN_ATTR] = (plan, 128, 448)

    class _FakeNorm(GemmaRMSNorm):
        def __init__(self):
            torch.nn.Module.__init__(self)
            self.variance_epsilon = 1e-6
            self.weight = torch.nn.Parameter(
                torch.ones((hidden,), dtype=torch.float32), requires_grad=False
            )

    class _FakeLayer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = types.SimpleNamespace(
                o_proj=_FakeLinear(1024, hidden),
                qkv_proj=_FakeLinear(hidden, qkv_n, plan="128-128;384-448"),
            )
            self.input_layernorm = _FakeNorm()
            self.post_attention_layernorm = _FakeNorm()
            self.ffn_owner = types.SimpleNamespace(reduce_results=True)

    class _FakeModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.residual_ar_armed = False
            self.config = types.SimpleNamespace(hidden_size=hidden)
            self.layers = torch.nn.ModuleList([_FakeLayer()])
            self.norm = _FakeNorm()

    root = _FakeModel()
    layer = root.layers[0]
    tp = types.SimpleNamespace(ranks=list(range(N)), world_size=N, cpu_group=None)
    monkeypatch.setattr(mm_mod, "MiniMaxM3Model", _FakeModel)
    monkeypatch.setattr(mm_mod, "MiniMaxM3DecoderLayer", _FakeLayer)
    monkeypatch.setattr(ar_norm, "get_tp_group", lambda: tp)
    monkeypatch.setattr(par, "armed_for", lambda ranks: armed)
    monkeypatch.setattr(sp_o_proj, "local_weight", lambda lin: lin.weight.T)
    monkeypatch.setattr(ar_norm, "_ffn_reduces_itself", lambda lyr: False)
    monkeypatch.setattr(
        ar_norm,
        "_ffn_reduction_owner",
        lambda lyr: (lyr.ffn_owner, "reduce_results", False),
    )

    def _fake_gather(out, obj, group=None):
        out[:] = [obj] * len(out)

    monkeypatch.setattr(torch.distributed, "all_gather_object", _fake_gather)
    monkeypatch.setattr(
        ar_norm,
        "_make_ops",
        lambda *a, **kw: ("stats_op", "norm_op", "proj_op", "qkv_op"),
    )
    monkeypatch.setattr(
        ar_norm,
        "_selftest",
        lambda *a, **kw: {"base": True, "norm_o": True, "stats_qkv": True},
    )

    assert ar_norm.arm(root, 64, 512) == 1
    # 224..288 falls inside the hull 128..448 but in the gap of "128-128;384-448",
    # so _ar_norm_qkv_op must NOT be armed.
    assert layer._ar_norm_qkv_op is None

    # Positive control: when QKV_MIN..MAX overlaps an active span (384..448),
    # _ar_norm_qkv_op IS armed.
    monkeypatch.setenv("TPU_MINIMAX_M3_AR_NORM_QKV_MIN_ROWS", "384")
    monkeypatch.setenv("TPU_MINIMAX_M3_AR_NORM_QKV_MAX_ROWS", "448")
    root2 = _FakeModel()
    assert ar_norm.arm(root2, 64, 512) == 1
    assert root2.layers[0]._ar_norm_qkv_op == "qkv_op"


def test_ar_norm_q_group_96_f8_xchg_and_qkv_overlap(monkeypatch):
    """With RH_Q_GROUP_MIN_ROWS=96, RH_F8_XCHG_MIN_ROWS=64, and
    AR_NORM_QKV_OVERLAP=1, ar_norm admits M=96 into stats/norm/norm_o/stats_qkv
    with xchg=True and forwards qkv_overlap=True on e4m3 (False on e4m3rs)."""
    from vllm_torchtpu.distributed import pallas_all_reduce as par
    from vllm_torchtpu.kernels.collectives import tp_all_reduce_rh as rh
    from vllm_torchtpu.models.minimax_m3 import ar_norm

    monkeypatch.setenv("TPU_TP_PALLAS_ALL_REDUCE_RH_MODE", "bf16")
    monkeypatch.setenv("TPU_TP_PALLAS_ALL_REDUCE_RH_WIRE", "e4m3")
    monkeypatch.setenv("TPU_TP_PALLAS_ALL_REDUCE_RH_MIN_ROWS", "64")
    monkeypatch.setenv("TPU_TP_PALLAS_ALL_REDUCE_RH_MAX_ROWS", "512")
    monkeypatch.setenv("TPU_TP_PALLAS_ALL_REDUCE_RH_BF16_ROWS", "512")
    monkeypatch.setenv("TPU_TP_PALLAS_ALL_REDUCE_RH_PARTS", "2")
    monkeypatch.setenv("TPU_TP_PALLAS_ALL_REDUCE_HIER_ROWS", "48")
    monkeypatch.setenv("TPU_TP_PALLAS_ALL_REDUCE_HIER_MIN_ROWS", "32")
    monkeypatch.setenv("TPU_TP_PALLAS_ALL_REDUCE_RH_Q_GROUP_MIN_ROWS", "96")
    monkeypatch.setenv("TPU_TP_PALLAS_ALL_REDUCE_RH_F8_XCHG_MIN_ROWS", "64")
    monkeypatch.setenv("TPU_MINIMAX_M3_AR_NORM_QKV_OVERLAP", "1")
    monkeypatch.delenv("TPU_TP_PALLAS_ALL_REDUCE_RH_PLAN", raising=False)

    mesh = _mesh()
    rh_tab = np.zeros((16, N), dtype=np.int32)
    hier_tab = np.zeros((4, N), dtype=np.int32)
    armed = par._Armed(
        ranks=tuple(range(N)),
        op=None,
        rank=torch.zeros((1, 1), dtype=torch.int32, device="meta"),
        rank_ordered=True,
        mesh=mesh,
        max_bytes=786432,
        op_args=(mesh, 786432, 16, 0, 0, hier_tab, rh_tab),
    )
    hidden = 6144
    for rows in (64, 96, 128):
        for op in ("norm", "stats"):
            a = ar_norm.kernel_args(armed, rows, hidden, 64, 512, op)
            assert a is not None
            assert a["q_group_min_rows"] == 96
            assert a["xchg"] is True
        p = ar_norm.proj_kernel_args(armed, rows, hidden, 1024, 64, 512)
        assert p is not None and p["xchg"] is True
        q = ar_norm.stats_qkv_kernel_args(armed, rows, hidden, 2688, 64, 512)
        assert q is not None and q["xchg"] is True

    # Verify body_stats_qkv forwards qkv_overlap=True on e4m3, False on e4m3rs.
    seen = []
    monkeypatch.setattr(
        rh,
        "all_reduce_add_norm_proj",
        lambda x, res, g, w, s, rank, **kw: seen.append(kw) or (x[:, :2688], res),
    )
    _, _, _, body_qkv = ar_norm._op_bodies(
        armed, hidden, 1e-6, 64, 512, qkv_plan="64-448", qkv_rows=(64, 448)
    )
    dummy_x = np.zeros((96, hidden), dtype=np.float32)
    dummy_w = np.zeros((hidden, 2688), dtype=np.float32)
    body_qkv(dummy_x, dummy_x, None, None, dummy_w, None)
    assert len(seen) == 1
    assert seen[0]["xchg"] is True and seen[0]["qkv_overlap"] is True

    monkeypatch.setenv("TPU_TP_PALLAS_ALL_REDUCE_RH_WIRE", "e4m3rs")
    body_qkv(dummy_x, dummy_x, None, None, dummy_w, None)
    assert len(seen) == 2
    assert seen[1]["xchg"] is True and seen[1]["qkv_overlap"] is False
