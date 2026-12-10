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
"""TPU_MINIMAX_M3_FP8_SPLIT_FUSED_LINEARS: the split-e4m3 linear as one
Pallas kernel (models/minimax_m3/kernels/e4m3_dot.py `split_matmul`)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.models.minimax_m3 import fp8_split
from vllm_torchtpu.models.minimax_m3.kernels import e4m3_dot


def _interpret(kernel, x, w, s):
    rows, k = x.shape
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    return pl.pallas_call(
        kernel,
        in_specs=[vmem] * 3,
        out_specs=vmem,
        out_shape=jax.ShapeDtypeStruct((rows, w.shape[1]), x.dtype),
        scratch_shapes=[pltpu.VMEM((2 * rows, k), jnp.float8_e4m3fn)],
        interpret=True,
    )(x, w, s)


def _case(rows, k, n, seed):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((rows, k)).astype(np.float32) * 3
    x[:, rng.choice(k, max(1, k // 64), replace=False)] *= 40.0
    x[1] *= 1e-20  # a small row
    x[2] = 0.0  # an all-zero row
    x = jnp.asarray(x, jnp.bfloat16)
    w = jnp.asarray(rng.standard_normal((k, n)) * 0.5, jnp.float8_e4m3fn)
    s = jnp.asarray(2.0 ** rng.integers(-8, -3, n), jnp.bfloat16)
    return x, w, s


def _f32(a):
    return np.asarray(a.astype(jnp.float32))


@pytest.mark.parametrize(
    "rows,k,n", [(64, 1024, 1024), (96, 512, 768), (32, 384, 640), (64, 640, 256)]
)
def test_split_matmul_matches_bf16_split(rows, k, n):
    x, w, s = _case(rows, k, n, rows + k)
    got = _interpret(e4m3_dot._split_kernel, x, w, s)
    want = fp8_split.split_e4m3_matmul(x, w, s, bf16=True)
    np.testing.assert_array_equal(_f32(got), _f32(want))


def test_split_matmul_needs_the_low_term(monkeypatch):
    """Fault control: the kernel with the low term mis-scaled misses the split."""
    x, w, s = _case(64, 512, 256, 7)
    monkeypatch.setattr(e4m3_dot, "_SPLIT_LO", 8.0)
    got = _interpret(e4m3_dot._split_kernel, x, w, s)
    want = fp8_split.split_e4m3_matmul(x, w, s, bf16=True)
    assert not np.array_equal(_f32(got), _f32(want))


def test_pow2_row_scales_match_the_split():
    """Every bf16 abs-max from _MIN_AMAX up gets the bf16 split's scale."""
    lo = int(np.float32(e4m3_dot._MIN_AMAX).view(np.uint32)) >> 16
    bits = np.arange(lo, 0x7F7F + 1, dtype=np.uint32) << 16
    amax = jnp.asarray(bits.view(np.float32)).reshape(-1, 1)
    s, inv = e4m3_dot._pow2_row_scales(amax)
    want = fp8_split._pow2_scale(amax)
    np.testing.assert_array_equal(np.asarray(s), np.asarray(want))
    np.testing.assert_array_equal(np.asarray(s * inv), 1.0)


@pytest.mark.parametrize(
    "rows,k,n,fits",
    [
        (96, 6144, 1536, True),  # TP8 qkv_proj
        (64, 1024, 6144, True),  # TP8 o_proj
        (96, 6144, 768, True),  # TP8 shared-expert gate_up
        (96, 384, 6144, True),  # TP8 shared-expert down
        (48, 6144, 1536, False),  # stacked terms off the e4m3 row tile
        (96, 6144, 6144, False),  # past the VMEM limit
    ],
)
def test_split_matmul_applies(rows, k, n, fits):
    assert e4m3_dot.split_matmul_applies(rows, k, n) == fits


@pytest.mark.parametrize(
    "fused,plan,rows,want",
    [
        ("64-96", "", 96, "fused"),
        ("64-96", "48-96", 64, "fused"),
        ("64-96", "48-96", 48, "vmem"),
        ("16-96", "", 48, "xla"),  # 48 rows: not fused (row tile)
        ("", "", 96, "xla"),
    ],
)
def test_fused_dispatch(monkeypatch, fused, plan, rows, want):
    """The fused plan picks its kernel per bucket before the VMEM plan; the
    rest keep the VMEM split dot or the XLA split."""
    from vllm_torchtpu.models.minimax_m3 import quant

    k, n = 1024, 1536
    took = []
    monkeypatch.setattr(
        e4m3_dot,
        "split_matmul",
        lambda x, w, s: took.append("fused") or jnp.zeros((rows, n), x.dtype),
    )
    monkeypatch.setattr(
        quant,
        "split_e4m3_dot_matmul",
        lambda x, w, s, dot: took.append("vmem") or jnp.zeros((rows, n), x.dtype),
    )
    monkeypatch.setattr(
        quant,
        "split_e4m3_matmul",
        lambda x, w, s, bf16: took.append("xla") or jnp.zeros((rows, n), x.dtype),
    )
    x = jnp.zeros((rows, k), jnp.bfloat16)
    w = jnp.zeros((k, n), jnp.float8_e4m3fn)
    s = jnp.ones((n,), jnp.bfloat16)
    out = quant._planned_split_matmul(x, w, s, plan, True, fused)
    assert took == [want] and out.shape == (rows, n)


class _Linear:
    def __init__(self, prefix):
        self.prefix = prefix


@pytest.mark.parametrize(
    "vmem_linears,fused,want",
    [
        ("", "", ""),
        ("", "64-96", "0-1073741824"),
        ("qkv_proj@48-48", "", "48-48;0-1073741824"),
    ],
)
def test_fused_qkv_keeps_the_qkv_vmem_dot(monkeypatch, vmem_linears, fused, want):
    """A qkv_proj the fused plan alone plans keeps TPU_MINIMAX_M3_FP8_SPLIT_QKV_VMEM's
    VMEM dot in its other buckets, as a VMEM-planned one does."""
    from vllm_torchtpu import envs
    from vllm_torchtpu.models.minimax_m3 import quant

    monkeypatch.setattr(envs, "TPU_MINIMAX_M3_FP8_SPLIT_QKV_VMEM", True)
    monkeypatch.setattr(envs, "TPU_MINIMAX_M3_FP8_SPLIT_VMEM_LINEARS", vmem_linears)
    layer = _Linear("model.layers.3.self_attn.qkv_proj")
    assert quant._kernel_plan(layer, fused) == want


def _tpu7x_topology():
    from jax.experimental import topologies

    try:
        return topologies.get_topology_desc("tpu7x:2x2x1", "tpu")
    except Exception as e:  # no libtpu
        pytest.skip(f"no deviceless tpu7x topology: {e}")


@pytest.mark.parametrize("rows", [64, 96])
@pytest.mark.parametrize(
    # (6144, 1920): qkv_proj under TPU_MINIMAX_M3_DCP_GROUP_KV_PROJ (384-col steps).
    "w_shape",
    [(6144, 1536), (6144, 1920), (1024, 6144), (6144, 768), (384, 6144)],
)
def test_split_matmul_compiles_for_tpu7x(rows, w_shape):
    """Mosaic lowers the kernel deviceless for tpu7x at the TP8 decode shapes."""
    from jax.sharding import NamedSharding
    from jax.sharding import PartitionSpec as P

    topo = _tpu7x_topology()
    mesh = jax.sharding.Mesh(np.array(topo.devices[:1]), ("x",))
    sh = NamedSharding(mesh, P())
    k, n = w_shape
    x = jax.ShapeDtypeStruct((rows, k), jnp.bfloat16, sharding=sh)
    w = jax.ShapeDtypeStruct(w_shape, jnp.float8_e4m3fn, sharding=sh)
    s = jax.ShapeDtypeStruct((n,), jnp.bfloat16, sharding=sh)
    with jax.sharding.use_abstract_mesh(mesh.abstract_mesh):
        e4m3_dot.split_matmul.lower(x, w, s).compile()
