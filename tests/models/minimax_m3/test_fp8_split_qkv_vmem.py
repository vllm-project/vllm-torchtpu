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
"""TPU_MINIMAX_M3_FP8_SPLIT_QKV_VMEM: the split-e4m3 qkv dot as a Pallas
kernel over a VMEM-resident weight (models/minimax_m3/kernels/e4m3_dot.py)."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.models.minimax_m3 import fp8_split
from vllm_torchtpu.models.minimax_m3.kernels import e4m3_dot


def _interpret_split_dot(x, s, w):
    """e4m3_dot.split_dot's kernel in Pallas interpret mode (CPU)."""
    rows, k = x.shape
    n = w.shape[1]
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    return pl.pallas_call(
        e4m3_dot._kernel,
        in_specs=[vmem, vmem, vmem],
        out_specs=vmem,
        out_shape=jax.ShapeDtypeStruct((2 * rows, n), jnp.float32),
        interpret=True,
    )(x, s.reshape(rows), w)


def _case(rows, k, n, seed):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((rows, k)).astype(np.float32)
    x[:, rng.choice(k, max(1, k // 64), replace=False)] *= 40.0
    x = jnp.asarray(x, jnp.bfloat16)
    w = jnp.asarray(rng.standard_normal((k, n)) * 0.5, jnp.float8_e4m3fn)
    s = jnp.asarray(2.0 ** rng.integers(-8, -3, n), jnp.bfloat16)
    return x, w, s


@pytest.mark.parametrize("rows", [1, 8, 24])
def test_vmem_kernel_matches_default_split(rows):
    """The kernel forms the same e4m3 terms as the default (f32) split, so
    the matmul's result is the same bits."""
    x, w, s = _case(rows, 256, 384, rows)
    want = fp8_split.split_e4m3_matmul(x, w, s)
    got = fp8_split.split_e4m3_dot_matmul(x, w, s, _interpret_split_dot)
    assert got.shape == want.shape and got.dtype == want.dtype
    np.testing.assert_array_equal(
        np.asarray(got.astype(jnp.float32)), np.asarray(want.astype(jnp.float32))
    )


def test_vmem_limit_fits_tp8_qkv_at_decode_buckets():
    # MiniMax-M3 TP8 qkv_proj (hidden 6144 -> per-rank qkv + index columns).
    assert e4m3_dot.vmem_limit_bytes(64, 6144, 1536) <= e4m3_dot.MAX_VMEM_LIMIT
    assert e4m3_dot.vmem_limit_bytes(64, 6144, 6144) > e4m3_dot.MAX_VMEM_LIMIT


class _Linear(torch.nn.Module):
    def __init__(self, k, n, prefix):
        super().__init__()
        self.prefix = prefix
        self.weight = torch.nn.Parameter(
            torch.empty((k, n), dtype=torch.float8_e4m3fn, device="meta"),
            requires_grad=False,
        )
        self.weight_scale = torch.nn.Parameter(
            torch.empty((n,), dtype=torch.bfloat16, device="meta"),
            requires_grad=False,
        )


@pytest.mark.parametrize("prefix", ["model.layers.0.self_attn.qkv_proj"])
def test_qkv_vmem_keeps_placeholders(monkeypatch, prefix):
    pytest.importorskip("torch_tpu")
    from tests.utils.placeholder_signature import assert_flag_keeps_placeholders
    from vllm_torchtpu import envs
    from vllm_torchtpu.models.minimax_m3 import quant

    monkeypatch.setattr(envs, "TPU_MINIMAX_M3_FP8_SPLIT_MAX_ROWS", 64)
    monkeypatch.setattr(envs, "TPU_MINIMAX_M3_FP8_SPLIT_MIN_ROWS", 1)
    calls = []
    real = quant._split_e4m3_vmem
    monkeypatch.setattr(
        quant,
        "_split_e4m3_vmem",
        functools.wraps(real)(lambda *a: calls.append(1) or real(*a)),
    )
    layer = _Linear(256, 384, prefix)
    method = quant.MiniMaxM3Mxfp8LinearMethod(keep_fp8=True)
    assert_flag_keeps_placeholders(
        lambda x: method.apply(layer, x),
        lambda t: (torch.empty((t, 256), dtype=torch.bfloat16, device="meta"),),
        flag="TPU_MINIMAX_M3_FP8_SPLIT_QKV_VMEM",
        monkeypatch=monkeypatch,
        num_tokens=(8, 16),
    )
    assert calls, "the flag-on trace did not take the VMEM kernel"


def _tpu7x_topology():
    from jax.experimental import topologies

    try:
        return topologies.get_topology_desc("tpu7x:2x2x1", "tpu")
    except Exception as e:  # no libtpu
        pytest.skip(f"no deviceless tpu7x topology: {e}")


@pytest.mark.parametrize("rows", [8, 64])
def test_split_dot_compiles_for_tpu7x(rows):
    """Mosaic lowers the VMEM split dot deviceless for tpu7x at the TP8 qkv
    weight shape (hidden 6144)."""
    from jax.sharding import NamedSharding
    from jax.sharding import PartitionSpec as P

    topo = _tpu7x_topology()
    mesh = jax.sharding.Mesh(np.array(topo.devices[:1]), ("x",))
    sh = NamedSharding(mesh, P())
    k, n = 6144, 1536
    assert e4m3_dot.vmem_limit_bytes(rows, k, n) <= e4m3_dot.MAX_VMEM_LIMIT
    x = jax.ShapeDtypeStruct((rows, k), jnp.bfloat16, sharding=sh)
    w = jax.ShapeDtypeStruct((k, n), jnp.float8_e4m3fn, sharding=sh)
    s = jax.ShapeDtypeStruct((n,), jnp.bfloat16, sharding=sh)
    f = jax.jit(
        lambda x, w, s: fp8_split.split_e4m3_dot_matmul(x, w, s, e4m3_dot.split_dot)
    )
    with jax.sharding.use_abstract_mesh(mesh.abstract_mesh):
        f.lower(x, w, s).compile()


# TPU_MINIMAX_M3_FP8_SPLIT_VMEM_PROJS: more linears on the same kernel.
_SHARED_DOWN = "model.layers.3.mlp.shared_experts.down_proj"


@pytest.mark.parametrize("rows", [1, 8])
def test_vmem_kernel_matches_default_split_shared_down(rows):
    """TP8 shared-expert down weight [384, 6144]: same bits as the default split."""
    x, w, s = _case(rows, 384, 6144, 100 + rows)
    want = fp8_split.split_e4m3_matmul(x, w, s)
    got = fp8_split.split_e4m3_dot_matmul(x, w, s, _interpret_split_dot)
    np.testing.assert_array_equal(
        np.asarray(got.astype(jnp.float32)), np.asarray(want.astype(jnp.float32))
    )


def test_vmem_projs_parse():
    from vllm_torchtpu.models.minimax_m3 import quant

    assert quant._vmem_projs("") == ()
    assert quant._vmem_projs("shared_experts.down_proj:8, o_proj") == (
        ("shared_experts.down_proj", 8),
        ("o_proj", 1 << 30),
    )


@pytest.mark.parametrize(
    "spec,qkv_flag,prefix,rows,want",
    [
        ("", False, _SHARED_DOWN, 8, False),  # default off
        ("shared_experts.down_proj:8", False, _SHARED_DOWN, 8, True),
        ("shared_experts.down_proj:8", False, _SHARED_DOWN, 16, False),  # row cap
        ("shared_experts.down_proj:8", False, "model.layers.0.mlp.down_proj", 8, False),
        ("shared_experts.down_proj:8", False, "model.layers.0.self_attn.qkv_proj", 8, False),
        ("shared_experts.down_proj:8", True, "model.layers.0.self_attn.qkv_proj", 64, True),
        ("", True, _SHARED_DOWN, 8, False),  # QKV flag alone keeps other linears off
    ],
)
def test_vmem_dot_applies_projs(monkeypatch, spec, qkv_flag, prefix, rows, want):
    from vllm_torchtpu import envs
    from vllm_torchtpu.models.minimax_m3 import quant

    monkeypatch.setattr(envs, "TPU_MINIMAX_M3_FP8_SPLIT_VMEM_PROJS", spec)
    monkeypatch.setattr(envs, "TPU_MINIMAX_M3_FP8_SPLIT_QKV_VMEM", qkv_flag)
    k, n = (6144, 1536) if prefix.endswith("qkv_proj") else (384, 6144)
    layer = _Linear(k, n, prefix)
    assert quant._vmem_dot_applies(layer, layer.weight, rows) is want


@pytest.mark.parametrize("rows", [4, 8])
def test_split_dot_compiles_for_tpu7x_shared_down(rows):
    """Mosaic lowers the VMEM split dot deviceless for tpu7x at the TP8
    shared-expert down weight shape [384, 6144]."""
    from jax.sharding import NamedSharding
    from jax.sharding import PartitionSpec as P

    topo = _tpu7x_topology()
    mesh = jax.sharding.Mesh(np.array(topo.devices[:1]), ("x",))
    sh = NamedSharding(mesh, P())
    k, n = 384, 6144
    assert e4m3_dot.vmem_limit_bytes(rows, k, n) <= e4m3_dot.MAX_VMEM_LIMIT
    x = jax.ShapeDtypeStruct((rows, k), jnp.bfloat16, sharding=sh)
    w = jax.ShapeDtypeStruct((k, n), jnp.float8_e4m3fn, sharding=sh)
    s = jax.ShapeDtypeStruct((n,), jnp.bfloat16, sharding=sh)
    f = jax.jit(
        lambda x, w, s: fp8_split.split_e4m3_dot_matmul(x, w, s, e4m3_dot.split_dot)
    )
    with jax.sharding.use_abstract_mesh(mesh.abstract_mesh):
        f.lower(x, w, s).compile()
