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
"""fp8_widen_linears: e4m3 linears as a Pallas matmul that
widens the VMEM-resident weight to bf16 once per call
(models/minimax_m3/kernels/e4m3_dot.py `widen_matmul`, `widen_norm_matmul`)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.models.minimax_m3.experimental import plan as model_plan
from vllm_torchtpu.models.minimax_m3.experimental.kernels import e4m3_dot


@pytest.fixture(autouse=True)
def _d_tree(monkeypatch):
    """Tests written on the decode tree: its code paths (`d_tree`)."""
    from tests.models.minimax_m3.experimental.d_tree import pin_d_tree

    pin_d_tree(monkeypatch)


def _interpret(kernel, outs, scratch, *args):
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    return pl.pallas_call(
        kernel,
        in_specs=[vmem] * len(args),
        out_specs=vmem,
        out_shape=outs,
        scratch_shapes=scratch,
        interpret=True,
    )(*args)


def _case(rows, k, n, seed):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((rows, k)).astype(np.float32) * 3
    x[:, rng.choice(k, max(1, k // 64), replace=False)] *= 40.0
    x = jnp.asarray(x, jnp.bfloat16)
    w = jnp.asarray(rng.standard_normal((k, n)) * 0.5, jnp.float8_e4m3fn)
    s = jnp.asarray(2.0 ** rng.integers(-8, -3, n), jnp.bfloat16)
    g = jnp.asarray(1 + rng.standard_normal(k) * 0.1, jnp.float32)
    return x, w, s, g


def _xla(x, w, s):
    """`MiniMaxM3Mxfp8LinearMethod.apply`'s bf16 path."""
    return jnp.dot(x, w.astype(jnp.bfloat16)) * s


@pytest.mark.parametrize(
    # 640: two whole 256-column blocks and a 128-column tail.
    "rows,k,n",
    [(128, 256, 768), (96, 512, 256), (160, 384, 1024), (96, 512, 640)],
)
def test_widen_matmul_matches_xla_dot(rows, k, n):
    x, w, s, _ = _case(rows, k, n, rows)
    out = jax.ShapeDtypeStruct((rows, n), x.dtype)
    got = _interpret(e4m3_dot._widen_kernel, out, [], x, w, s)
    want = _xla(x, w, s)
    np.testing.assert_array_equal(
        np.asarray(got.astype(jnp.float32)), np.asarray(want.astype(jnp.float32))
    )


@pytest.mark.parametrize(
    "rows,k,n", [(128, 256, 768), (160, 384, 1024), (128, 256, 640)]
)
def test_widen_norm_matmul_matches_norm_then_dot(rows, k, n):
    """The in-kernel normalization rounds the rows as GemmaRMSNorm's
    multiplies do (layers/adapter/ir_ops.py), then contracts them."""
    r, w, s, g = _case(rows, k, n, rows)
    inv = jax.lax.rsqrt(jnp.mean(jnp.square(r.astype(jnp.float32)), axis=-1) + 1e-6)
    x = (r.astype(jnp.float32) * inv[:, None] * g).astype(jnp.bfloat16)
    out = jax.ShapeDtypeStruct((rows, n), r.dtype)
    scratch = [pltpu.VMEM((rows, k), r.dtype)]
    got = _interpret(e4m3_dot._widen_norm_kernel, out, scratch, r, inv, g, w, s)
    want = _xla(x, w, s)
    np.testing.assert_array_equal(
        np.asarray(got.astype(jnp.float32)), np.asarray(want.astype(jnp.float32))
    )


@pytest.mark.parametrize(
    "rows,k,n,fits",
    [
        (128, 6144, 1536, True),  # TP8 qkv_proj
        (384, 6144, 1536, True),
        (512, 6144, 1536, False),
        (100, 6144, 1536, False),  # not a whole number of normalization steps
        (192, 6144, 1920, True),  # dcp_group_kv_proj at DCP4
    ],
)
def test_widen_norm_matmul_vmem_fit(rows, k, n, fits):
    assert e4m3_dot.widen_norm_matmul_applies(rows, k, n) == fits


class _Linear(torch.nn.Module):
    def __init__(self, prefix):
        super().__init__()
        self.prefix = prefix


@pytest.mark.parametrize(
    "linears,prefix,want",
    [
        ("", "model.layers.3.self_attn.qkv_proj", None),
        ("qkv_proj@97-512", "model.layers.3.self_attn.qkv_proj", ("97-512", 97, 512)),
        ("qkv_proj@97", "model.layers.3.self_attn.qkv_proj", ("97-4095", 97, 4095)),
        ("qkv_proj@97-512", "model.layers.3.self_attn.o_proj", None),
    ],
)
def test_widen_plan(monkeypatch, linears, prefix, want):
    from vllm_torchtpu.models.minimax_m3.experimental import quant

    model_plan.pin_value("fp8_widen_linears", linears, monkeypatch)
    assert quant._widen_plan(_Linear(prefix)) == want


@pytest.mark.parametrize(
    "plan,rows,want",
    [("97-512", 128, "kernel"), ("97-512", 600, "xla"), ("97-128;256-512", 192, "xla")],
)
def test_widen_planned_dispatch(monkeypatch, plan, rows, want):
    """The plan picks the kernel per bucket from the static row count; the
    rest take the XLA dot."""
    from vllm_torchtpu.models.minimax_m3.experimental import quant

    took = []
    monkeypatch.setattr(
        e4m3_dot,
        "widen_matmul",
        lambda x, w, s: took.append("kernel") or jnp.zeros((rows, w.shape[1]), x.dtype),
    )
    x, w, s, _ = _case(rows, 256, 384, 0)
    quant.widen_planned_matmul(x, w, s, plan)
    assert took == ([want] if want == "kernel" else [])


@pytest.mark.parametrize(
    "plan,rows,want",
    [
        (("16-512", 16, 512), 96, True),  # a hull reaching into the split takes it
        (("97-512", 97, 512), 96, False),  # one above the split leaves it there
        (("16-512", 16, 512), 128, True),
        (("16-512", 16, 512), 1024, False),
        (None, 128, False),
    ],
)
def test_widen_norm_applies_split_buckets(monkeypatch, plan, rows, want):
    from vllm_torchtpu.models.minimax_m3.experimental import quant

    model_plan.pin_value("fp8_split_max_rows", 96, monkeypatch)
    layer = _Linear("model.layers.3.self_attn.qkv_proj")
    if plan is not None:
        layer.__dict__[quant._WIDEN_ATTR] = plan
    assert quant.widen_norm_applies(layer, rows) == want


@pytest.mark.parametrize(
    "plan,rows,want",
    [
        (None, 64, True),
        (("97-512", 97, 512), 64, True),
        (("64-512", 64, 512), 64, False),
        # a bucket in a gap of the plan still leaves the split (the widening
        # op runs it as the XLA bf16 dot, `test_widen_planned_dispatch`)
        (("16-32;64-512", 16, 512), 48, False),
        (("64-512", 64, 512), 128, False),  # above the split: not a split bucket
    ],
)
def test_split_takes(monkeypatch, plan, rows, want):
    from vllm_torchtpu.models.minimax_m3.experimental import quant

    model_plan.pin_value("fp8_split_max_rows", 96, monkeypatch)
    layer = _Linear("model.layers.3.block_sparse_moe.shared_experts.gate_up_proj")
    if plan is not None:
        layer.__dict__[quant._WIDEN_ATTR] = plan
    assert quant._split_takes(layer, rows) == want


@pytest.mark.parametrize(
    "rows,k,n,want",
    [
        (384, 6144, 2688, 0),  # TP8 / DCP8 group-KV qkv_proj: fits whole
        (448, 6144, 2688, 2),
        (512, 6144, 2688, 2),
        (512, 6144, 1920, 0),  # DCP4 group-KV qkv_proj: fits whole
        (512, 1536, 6144, 0),  # o_proj
        (520, 6144, 2688, 0),  # no split into whole 16-row tiles
    ],
)
def test_widen_row_pieces(rows, k, n, want):
    assert e4m3_dot.widen_row_pieces(rows, k, n) == want
    if want:
        assert e4m3_dot.widen_matmul_applies(rows // want, k, n)


def _interpret_widen(x, w, s):
    out = jax.ShapeDtypeStruct((x.shape[0], w.shape[1]), x.dtype)
    return _interpret(e4m3_dot._widen_kernel, out, [], x, w, s)


@pytest.mark.parametrize("split", [True, False])
@pytest.mark.parametrize("rows,pieces", [(128, 2), (192, 3), (256, 4)])
def test_widen_row_split_matches_xla_dot(monkeypatch, split, rows, pieces):
    """fp8_widen_row_split: a planned bucket that does not fit the VMEM limit
    whole runs the widening kernel in row pieces, bit for bit the XLA dot
    (and the unsplit kernel); off, it takes the XLA dot."""
    from vllm_torchtpu.models.minimax_m3.experimental import quant

    k, n = 256, 640
    x, w, s, _ = _case(rows, k, n, rows)
    # A limit that holds `rows // pieces` rows but not one more 16-row tile.
    limit = e4m3_dot.widen_matmul_vmem_bytes(rows // pieces, k, n)
    assert e4m3_dot.widen_matmul_vmem_bytes(rows // pieces + 16, k, n) > limit
    monkeypatch.setattr(e4m3_dot, "MAX_VMEM_LIMIT", limit)
    model_plan.pin_value("fp8_widen_row_split", split, monkeypatch)
    took = []
    monkeypatch.setattr(
        e4m3_dot,
        "widen_matmul",
        lambda x, w, s: took.append(x.shape[0]) or _interpret_widen(x, w, s),
    )
    got = quant.widen_planned_matmul(x, w, s, "97-512")
    assert took == ([rows // pieces] * pieces if split else [])
    want = _xla(x, w, s)
    np.testing.assert_array_equal(
        np.asarray(got.astype(jnp.float32)), np.asarray(want.astype(jnp.float32))
    )
    whole = _interpret_widen(x, w, s)
    np.testing.assert_array_equal(
        np.asarray(got.astype(jnp.float32)), np.asarray(whole.astype(jnp.float32))
    )


def test_widen_row_split_outside_plan(monkeypatch):
    """Row pieces only inside the plan's row ranges."""
    from vllm_torchtpu.models.minimax_m3.experimental import quant

    model_plan.pin_value("fp8_widen_row_split", True, monkeypatch)
    assert quant.widen_row_split_pieces("97-512", 512, 6144, 2688) == 2
    assert quant.widen_row_split_pieces("97-448", 512, 6144, 2688) == 0
    assert quant.widen_row_split_pieces("97-512", 384, 6144, 2688) == 0
    model_plan.pin_value("fp8_widen_row_split", False, monkeypatch)
    assert quant.widen_row_split_pieces("97-512", 512, 6144, 2688) == 0


def _tpu7x_topology():
    from jax.experimental import topologies

    try:
        return topologies.get_topology_desc("tpu7x:2x2x1", "tpu")
    except Exception as e:  # no libtpu
        pytest.skip(f"no deviceless tpu7x topology: {e}")


@pytest.mark.parametrize("rows", [128, 384])
@pytest.mark.parametrize("n", [1536, 1920])
def test_widen_kernels_compile_for_tpu7x(rows, n):
    """Mosaic lowers both kernels deviceless for tpu7x at the TP8 qkv_proj
    shapes (1920 columns: dcp_group_kv_proj at DCP4)."""
    from jax.sharding import NamedSharding
    from jax.sharding import PartitionSpec as P

    topo = _tpu7x_topology()
    mesh = jax.sharding.Mesh(np.array(topo.devices[:1]), ("x",))
    sh = NamedSharding(mesh, P())
    k = 6144
    x = jax.ShapeDtypeStruct((rows, k), jnp.bfloat16, sharding=sh)
    inv = jax.ShapeDtypeStruct((rows,), jnp.float32, sharding=sh)
    g = jax.ShapeDtypeStruct((k,), jnp.float32, sharding=sh)
    w = jax.ShapeDtypeStruct((k, n), jnp.float8_e4m3fn, sharding=sh)
    s = jax.ShapeDtypeStruct((n,), jnp.bfloat16, sharding=sh)
    with jax.sharding.use_abstract_mesh(mesh.abstract_mesh):
        e4m3_dot.widen_matmul.lower(x, w, s).compile()
        e4m3_dot.widen_norm_matmul.lower(x, inv, g, w, s).compile()


@pytest.mark.parametrize("rows", [448, 512])
def test_widen_row_split_compiles_for_tpu7x(rows):
    """The TP8 / DCP8 group-KV qkv_proj [6144, 2688] in row pieces lowers
    deviceless for tpu7x, each piece within its scratch-only VMEM limit."""
    from jax.sharding import NamedSharding
    from jax.sharding import PartitionSpec as P

    topo = _tpu7x_topology()
    mesh = jax.sharding.Mesh(np.array(topo.devices[:1]), ("x",))
    sh = NamedSharding(mesh, P())
    k, n = 6144, 2688
    pieces = e4m3_dot.widen_row_pieces(rows, k, n)
    assert pieces == 2
    x = jax.ShapeDtypeStruct((rows, k), jnp.bfloat16, sharding=sh)
    w = jax.ShapeDtypeStruct((k, n), jnp.float8_e4m3fn, sharding=sh)
    s = jax.ShapeDtypeStruct((n,), jnp.bfloat16, sharding=sh)
    fn = jax.jit(lambda x, w, s: e4m3_dot.widen_matmul_rows(x, w, s, pieces))
    with jax.sharding.use_abstract_mesh(mesh.abstract_mesh):
        fn.lower(x, w, s).compile()


@pytest.mark.parametrize(
    "rows,k,n",
    [
        # TP8 shared expert gate_up / down, dense gate_up / down, o_proj, qkv
        (r, k, n)
        for k, n in (
            (6144, 768),
            (384, 6144),
            (6144, 3072),
            (1536, 6144),
            (1024, 6144),
            (6144, 1536),
        )
        for r in (16, 64, 96, 128, 192, 448, 512)
    ],
)
def test_scoped_limits_compile_for_tpu7x(rows, k, n):
    """Every call the applicability gates admit at these TP8 shapes compiles
    within its scratch-only VMEM limit (`*_scoped_bytes`)."""
    from jax.sharding import NamedSharding
    from jax.sharding import PartitionSpec as P

    topo = _tpu7x_topology()
    mesh = jax.sharding.Mesh(np.array(topo.devices[:1]), ("x",))
    sh = NamedSharding(mesh, P())
    x = jax.ShapeDtypeStruct((rows, k), jnp.bfloat16, sharding=sh)
    w = jax.ShapeDtypeStruct((k, n), jnp.float8_e4m3fn, sharding=sh)
    s = jax.ShapeDtypeStruct((n,), jnp.bfloat16, sharding=sh)
    with jax.sharding.use_abstract_mesh(mesh.abstract_mesh):
        if e4m3_dot.widen_matmul_applies(rows, k, n):
            e4m3_dot.widen_matmul.lower(x, w, s).compile()
        if e4m3_dot.widen_norm_matmul_applies(rows, k, n):
            inv = jax.ShapeDtypeStruct((rows,), jnp.float32, sharding=sh)
            g = jax.ShapeDtypeStruct((k,), jnp.float32, sharding=sh)
            e4m3_dot.widen_norm_matmul.lower(x, inv, g, w, s).compile()
        if e4m3_dot.vmem_limit_bytes(rows, k, n) <= e4m3_dot.MAX_VMEM_LIMIT:
            sc = jax.ShapeDtypeStruct((rows, 1), jnp.float32, sharding=sh)
            e4m3_dot.split_dot.lower(x, sc, w).compile()
