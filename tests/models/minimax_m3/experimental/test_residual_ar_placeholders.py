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
"""fused_residual_ar (models/minimax_m3/experimental/residual_ar.py): the
op pair over 8 CPU devices (jax_op smoke) and the compiled region's
placeholder lists (tests/utils/placeholder_signature.py).

Arming legitimately changes the decode graph's inputs against the unarmed
one (o_proj's and the FFN's reductions move into the fused ops, which also
read the layer's `_mesh_rank` buffer), so flag off vs on is not compared.
Checked instead: the armed layer forward gives buckets inside and above the
fused calls' row cap the same inputs (the ops pick the kernel per static size
inside), and _QKV / _FOLD (read when the ops are built, acting only inside
their JAX bodies) leave them unchanged."""

import os

os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=8")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402

pytest.importorskip("torch_tpu")
jax = pytest.importorskip("jax")

from jax.sharding import Mesh  # noqa: E402

from tests.utils.placeholder_signature import (  # noqa: E402
    assert_same_placeholders,
    compare,
    trace_placeholders,
)
from vllm_torchtpu.models.minimax_m3.experimental import (
    plan as model_plan,  # noqa: E402
)

N = 8
H, QKV_N, OPROJ_K = 512, 256, 256
MAX_ROWS = 48
NUM_TOKENS = (16, 64)  # inside and above MAX_ROWS


def _armed(mesh):
    from vllm_torchtpu.distributed import pallas_all_reduce as par

    rank = torch.zeros((1, 1), dtype=torch.int32, device="meta")
    return par._Armed(
        ranks=tuple(range(N)),
        op=None,
        rank=rank,
        rank_ordered=True,
        mesh=mesh,
        max_bytes=1 << 20,
        op_args=(mesh, 1 << 20, 0, 0, 0, None, None),
    )


def _mesh():
    if len(jax.devices()) < N:
        pytest.skip("needs XLA_FLAGS=--xla_force_host_platform_device_count=8")
    return Mesh(np.array(jax.devices()[:N]), ("x",))


def _ops(monkeypatch, qkv=False, fold=False):
    from vllm_torchtpu.models.minimax_m3.experimental import residual_ar

    model_plan.pin_value("fused_residual_ar_qkv", qkv, monkeypatch)
    model_plan.pin_value("fused_residual_ar_fold", fold, monkeypatch)
    return residual_ar._make_ops(_armed(_mesh()), MAX_ROWS, 1e-6)


def _param(*shape, dtype=torch.bfloat16):
    return nn.Parameter(
        torch.empty(shape, dtype=dtype, device="meta"), requires_grad=False
    )


class _Linear(nn.Module):
    def __init__(self, k, n):
        super().__init__()
        self.weight = _param(k, n, dtype=torch.float8_e4m3fn)
        self.weight_scale = _param(n)


class _Norm(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = _param(H)

    def forward(self, x):
        return x * (1.0 + self.weight)


class _Attn(nn.Module):
    """qkv_proj / o_proj and an attention stand-in (heads from qkv)."""

    def __init__(self):
        super().__init__()
        self.qkv_proj = _Linear(H, QKV_N)
        self.o_proj = _Linear(OPROJ_K, H)

    def forward(
        self, positions, hidden_states, index_reuse=None, project=True, qkv=None
    ):
        if qkv is None:
            qkv = hidden_states @ self.qkv_proj.weight.to(torch.bfloat16)
        return qkv[:, :OPROJ_K] * 2


class _Mlp(nn.Module):
    def forward(self, x):
        return x * 3


class _Layer(nn.Module):
    def __init__(self, ops):
        super().__init__()
        self.self_attn = _Attn()
        self.input_layernorm = _Norm()
        self.post_attention_layernorm = _Norm()
        self.mlp = _Mlp()
        self.is_moe_layer = False
        self._residual_ar_ops = ops
        self.register_buffer(
            "_mesh_rank",
            torch.zeros((1, 1), dtype=torch.int32, device="meta"),
            persistent=False,
        )


def _forward(layers):
    from vllm_torchtpu.models.minimax_m3.experimental.model import MiniMaxM3DecoderLayer

    def fn(positions, x):
        partial, residual = x, None
        for layer in layers:
            partial, residual, _ = MiniMaxM3DecoderLayer.forward_residual_ar(
                layer, positions, partial, residual
            )
        return partial + residual

    return fn


def _args(t):
    return (
        torch.empty((t,), dtype=torch.int64, device="meta"),
        torch.empty((t, H), dtype=torch.bfloat16, device="meta"),
    )


def test_ops_construct(monkeypatch):
    """jax_op smoke: both op pairs build over the CPU mesh."""
    for qkv, fold in ((False, False), (True, False), (True, True)):
        op_a, op_b = _ops(monkeypatch, qkv, fold)
        assert "minimax_m3_residual_ar_a" in str(op_a)
        assert "minimax_m3_residual_ar_b" in str(op_b)


def test_armed_forward_keeps_placeholders_across_buckets(monkeypatch):
    ops = _ops(monkeypatch)
    layers = [_Layer(ops), _Layer(ops)]
    assert_same_placeholders({"armed": _forward(layers)}, _args, NUM_TOKENS)


def test_qkv_fold_keep_placeholders(monkeypatch):
    """The same layers (parameters) with each variant's op pair."""
    layers = [_Layer(None), _Layer(None)]
    traces = []
    for label, qkv, fold in (
        ("off", False, False),
        ("qkv", True, False),
        ("qkv+fold", True, True),
    ):
        ops = _ops(monkeypatch, qkv, fold)
        for layer in layers:
            layer._residual_ar_ops = ops
        traces += trace_placeholders(_forward(layers), _args, NUM_TOKENS, label=label)
    problems = [p for p in (compare(traces[0], t) for t in traces[1:]) if p]
    assert not problems, "placeholder lists differ:\n" + "\n".join(problems)
