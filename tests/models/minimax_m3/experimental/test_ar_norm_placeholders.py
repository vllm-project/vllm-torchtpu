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
"""ar_norm_* (models/minimax_m3/experimental/ar_norm.py): the op pair over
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


@pytest.fixture(autouse=True)
def _d_tree(monkeypatch):
    """Tests written on the decode tree: its code paths (`d_tree`)."""
    from tests.models.minimax_m3.experimental.d_tree import pin_d_tree

    pin_d_tree(monkeypatch)


def _mesh():
    if len(jax.devices()) < N:
        pytest.skip("needs XLA_FLAGS=--xla_force_host_platform_device_count=8")
    return Mesh(np.array(jax.devices()[:N]), ("x",))


def _ops():
    from vllm_torchtpu.distributed import pallas_all_reduce as par
    from vllm_torchtpu.models.minimax_m3.experimental import ar_norm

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
    def __init__(self):
        super().__init__()
        self.weight = _param(H)
        self.variance_epsilon = 1e-6

    def forward(self, x):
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
        from vllm_torchtpu.models.minimax_m3.experimental.quant import NormedRows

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
    def __init__(self, ops, qkv_in_ar=True):
        super().__init__()
        self.self_attn = _Attn()
        self.input_layernorm = _Norm()
        self.post_attention_layernorm = _Norm()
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
    from vllm_torchtpu.models.minimax_m3.experimental.model import MiniMaxM3DecoderLayer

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


@pytest.mark.parametrize("qkv_in_ar", [True, False])
def test_stats_and_norm_buckets_keep_placeholders(monkeypatch, qkv_in_ar):
    from vllm_torchtpu.models.minimax_m3.experimental import quant

    monkeypatch.setattr(
        quant, "widen_norm_applies", lambda layer, rows: rows >= WIDEN_FROM
    )
    ops = _ops()
    layers = [_Layer(ops, qkv_in_ar), _Layer(ops, qkv_in_ar)]
    assert_same_placeholders({"armed": _forward(layers)}, _args, NUM_TOKENS)


def test_proj_block_is_the_widening_kernels():
    """The prologue's bits equal the widening kernel's only on its column block."""
    from vllm_torchtpu.kernels.collectives import tp_all_reduce_rh as rh
    from vllm_torchtpu.models.minimax_m3.experimental.kernels import e4m3_dot

    assert rh.PROJ_COLS == e4m3_dot._WIDEN_COLS
