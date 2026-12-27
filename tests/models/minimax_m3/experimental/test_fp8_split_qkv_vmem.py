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
"""fp8_split_qkv_vmem: the split-e4m3 qkv dot as a Pallas
kernel over a VMEM-resident weight (models/minimax_m3/experimental/kernels/e4m3_dot.py)."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.models.minimax_m3.experimental import fp8_split
from vllm_torchtpu.models.minimax_m3.experimental import plan as model_plan
from vllm_torchtpu.models.minimax_m3.experimental.kernels import e4m3_dot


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
    from vllm_torchtpu.models.minimax_m3.experimental import quant

    model_plan.pin_value("fp8_split_max_rows", 64, monkeypatch)
    model_plan.pin_value("fp8_split_min_rows", 1, monkeypatch)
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
        flag="fp8_split_qkv_vmem",
        monkeypatch=monkeypatch,
        set_flag=lambda v: model_plan.pin_value("fp8_split_qkv_vmem", v, monkeypatch),
        num_tokens=(8, 16),
    )
    assert calls, "the flag-on trace did not take the VMEM kernel"


_ATTN, _SHARED = "model.layers.3.self_attn.", "model.layers.3.mlp.shared_experts."


@pytest.mark.parametrize(
    "qkv_flag,linears,prefix,want",
    [
        (False, "", _ATTN + "qkv_proj", ""),
        (False, "qkv_proj@48-96", _ATTN + "qkv_proj", "48-96"),
        (False, "o_proj,down_proj", _ATTN + "o_proj", "0-1073741824"),
        (False, "o_proj, down_proj@32-48", _SHARED + "down_proj", "32-48"),
        (False, "o_proj;down_proj@32-48", _SHARED + "down_proj", "32-48"),
        (True, "qkv_proj@48-96", _ATTN + "qkv_proj", "48-96;0-1073741824"),
        (True, "o_proj@48-48", _ATTN + "qkv_proj", ""),  # the QKV flag's own path
        (False, "o_proj", _ATTN + "qkv_proj", ""),
    ],
)
def test_kernel_plan(monkeypatch, qkv_flag, linears, prefix, want):
    from vllm_torchtpu.models.minimax_m3.experimental import quant

    model_plan.pin_value("fp8_split_qkv_vmem", qkv_flag, monkeypatch)
    model_plan.pin_value("fp8_split_vmem_linears", linears, monkeypatch)
    assert quant._kernel_plan(_Linear(256, 384, prefix)) == want


@pytest.mark.parametrize(
    "plan,rows,k,n,want",
    [
        ("48-96", 48, 6144, 1536, "vmem"),
        ("48-96", 32, 6144, 1536, "xla"),
        ("16-16;48-64", 64, 1024, 6144, "vmem"),
        ("0-1073741824", 96, 6144, 6144, "xla"),  # past the VMEM limit
    ],
)
def test_planned_split_dispatch(monkeypatch, plan, rows, k, n, want):
    """The plan picks the kernel per bucket from the static row count."""
    from vllm_torchtpu.models.minimax_m3.experimental import quant

    took = []
    monkeypatch.setattr(
        quant, "split_e4m3_dot_matmul",
        lambda x, w, s, dot: took.append("vmem") or jnp.zeros((rows, n), x.dtype),
    )
    monkeypatch.setattr(
        quant, "split_e4m3_matmul",
        lambda x, w, s, bf16: took.append("xla") or jnp.zeros((rows, n), x.dtype),
    )
    x = jnp.zeros((rows, k), jnp.bfloat16)
    w = jnp.zeros((k, n), jnp.float8_e4m3fn)
    out = quant._planned_split_matmul(x, w, jnp.ones((n,), jnp.bfloat16), plan, False)
    assert took == [want] and out.shape == (rows, n)


@pytest.mark.parametrize(
    "rows,n,stream,want",
    [
        (64, 2688, True, "split_dot_streamed"),  # a group-KV qkv_proj
        (64, 2688, False, "xla"),  # unmarked: as before
        (48, 2688, True, "split_dot"),  # the whole weight fits
        (32, 2688, True, "xla"),  # outside the plan
    ],
)
def test_planned_split_dispatch_streams_marked_wide_weights(
    monkeypatch, rows, n, stream, want
):
    """A marked linear (`quant.STREAM_WIDE_ATTR`) whose weight does not fit
    takes the streamed split dot in its planned buckets."""
    from vllm_torchtpu.models.minimax_m3.experimental import quant

    took = []
    monkeypatch.setattr(
        quant, "split_e4m3_dot_matmul",
        lambda x, w, s, dot: took.append(dot.__name__) or jnp.zeros((rows, n), x.dtype),
    )
    monkeypatch.setattr(
        quant, "split_e4m3_matmul",
        lambda x, w, s, bf16: took.append("xla") or jnp.zeros((rows, n), x.dtype),
    )
    x = jnp.zeros((rows, 6144), jnp.bfloat16)
    w = jnp.zeros((6144, n), jnp.float8_e4m3fn)
    s = jnp.ones((n,), jnp.bfloat16)
    out = quant._planned_split_matmul(x, w, s, "48-96", False, stream)
    assert took == [want] and out.shape == (rows, n)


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


@pytest.mark.parametrize("rows", [64, 96])
def test_split_dot_streamed_compiles_for_tpu7x(rows):
    """Mosaic lowers the streamed split dot deviceless for tpu7x at the
    group-KV qkv weight shape (dcp_group_kv_proj, TP8 / DCP8:
    6144 x 2688), where the VMEM split dot does not fit."""
    from jax.sharding import NamedSharding
    from jax.sharding import PartitionSpec as P

    topo = _tpu7x_topology()
    mesh = jax.sharding.Mesh(np.array(topo.devices[:1]), ("x",))
    sh = NamedSharding(mesh, P())
    k, n = 6144, 2688
    assert e4m3_dot.vmem_limit_bytes(rows, k, n) > e4m3_dot.MAX_VMEM_LIMIT
    assert e4m3_dot.split_dot_streamed_applies(rows, k, n)
    x = jax.ShapeDtypeStruct((rows, k), jnp.bfloat16, sharding=sh)
    w = jax.ShapeDtypeStruct((k, n), jnp.float8_e4m3fn, sharding=sh)
    s = jax.ShapeDtypeStruct((n,), jnp.bfloat16, sharding=sh)
    dot = e4m3_dot.split_dot_streamed
    f = jax.jit(lambda x, w, s: fp8_split.split_e4m3_dot_matmul(x, w, s, dot))
    with jax.sharding.use_abstract_mesh(mesh.abstract_mesh):
        f.lower(x, w, s).compile()
