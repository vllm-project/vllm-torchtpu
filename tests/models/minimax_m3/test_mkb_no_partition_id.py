# SPDX-License-Identifier: Apache-2.0
"""The MKB call-site op bodies read no device id outside their Pallas kernels.

The c32 split arms died at served boot on the first MKB bucket: XLA "partitionId instruction is not supported for
SPMD partitioning". The layer-op body took `me = lax.axis_index(...)` outside the kernels; the served torch_tpu
graph compiles the op under GSPMD, where an HLO partition-id cannot partition (the deviceless AOT pre-gate's plain
shard_map lowering accepts it). In-kernel device ids (pallas_call bodies) are Mosaic ops and are fine."""

import jax
import pytest
from jax.sharding import PartitionSpec as P

from tests.models.minimax_m3.test_mkb_c32split import (  # noqa: F401 (the c32 env fixture)
    BF16, N, PER, _c32, _cfg, _local, _prologue, _sds, mb)


def _axis_index_outside_kernels(jaxpr) -> list[str]:
    found = []

    def walk(j):
        for e in j.eqns:
            if e.primitive.name == "axis_index":
                found.append(str(e))
            if e.primitive.name == "pallas_call":
                continue  # in-kernel device ids lower to Mosaic, not HLO partition-id
            for v in e.params.values():
                for sub in (v if isinstance(v, (list, tuple)) else [v]):
                    inner = getattr(sub, "jaxpr", None)
                    if inner is not None:
                        walk(getattr(inner, "jaxpr", inner))
                    elif hasattr(sub, "eqns"):
                        walk(sub)

    walk(jaxpr.jaxpr)
    return found


@pytest.mark.parametrize("t", [32, 128])
def test_c32split_layer_body_has_no_partition_id(t):
    ins, p = _prologue(t)
    fixed = dict(p, qkv=_sds((t, 1536), BF16), sl=ins[0], bt=ins[1], cu=ins[2], dist=ins[3])
    args = [fixed[nm] for nm in mb.C32_LAYER_ARGS[:-len(mb.C32_PER)]] + [_sds(*PER[nm]) for nm in mb.C32_PER]
    fn = jax.shard_map(mb.c32_layer_body(_cfg()), mesh=_local.__globals__["_mesh"](),
                       in_specs=tuple(P("x") for _ in args), out_specs=P("x"), check_vma=False)
    bad = _axis_index_outside_kernels(jax.make_jaxpr(fn)(*args))
    assert not bad, bad


def test_detector_catches_axis_index():
    from jax import lax

    mesh = _local.__globals__["_mesh"]()
    fn = jax.shard_map(lambda x: x + lax.axis_index("x"), mesh=mesh, in_specs=P("x"), out_specs=P("x"),
                       check_vma=False)
    assert _axis_index_outside_kernels(jax.make_jaxpr(fn)(_sds((4,), jax.numpy.int32)))


def _canonical_tabs():
    """The hier / RH layout tables of a tpu7x 2x2x1 slice (mesh index = 2 * chip + core), as c32b_mb._canonical_tab."""
    import dataclasses

    from vllm_torchtpu.kernels.collectives import tp_all_reduce_hier as hier_ar
    from vllm_torchtpu.kernels.collectives import tp_all_reduce_rh as rh_ar

    @dataclasses.dataclass(frozen=True)
    class _Dev:
        id: int
        coords: tuple
        core_on_chip: int

    devs = [_Dev(i, ((i // 2) // 2, (i // 2) % 2, 0), i % 2) for i in range(N)]
    return {"hier": hier_ar.layout_table(devs), "rh": rh_ar.layout_table(devs)}


@pytest.mark.parametrize("t,form", [(48, "hier_full:ovl=a+b"), (64, "rh_i8@4:s3:ovl=a+b2+d"),
                                    (96, "rh_bf16@4:s3:ovl=a+b2+d")])
def test_c32_ep_op_body_has_no_partition_id(t, form):
    """TPU_MINIMAX_M3_MK_BACKBONE_C32_EP: the EP op body (mkb_c32_ep.op_body -> ep_layer.ep_moe) at the served c32
    geometry and the arm's per-T forms: the rank only from in-kernel device ids."""
    import jax.numpy as jnp

    from vllm_torchtpu.models.minimax_m3 import mkb_c32_ep as ep

    forms = ep.parse_forms(f"{t}={form}")
    cfg = ep.EpCfg(axis="x", n=N, num_experts=128, local=16, groups=18, topk=4, routed_scale=2.0, eps=1e-6, refine=1,
                   skip_padded=True, chunk=1536, forms=tuple(forms.items()))
    h, f, g = 6144, 3072, 18
    shapes = [((t, h), BF16), ((t, h), BF16), ((h,), jnp.float32), ((128, h), jnp.float32), ((128,), jnp.float32),
              ((h, 768), jnp.float8_e4m3fn), ((768,), BF16), ((384, h), jnp.float8_e4m3fn), ((h,), BF16),
              ((g, h, 2 * f), jnp.float4_e2m1fn), ((g, h // 128, 1, f), jnp.int32), ((g, f, h), jnp.float4_e2m1fn),
              ((g, f // 128, 1, h // 2), jnp.int32), ((32,), jnp.int32), ((t + 128,), jnp.bool_)]
    args = [_sds(s, d) for s, d in shapes]
    fn = jax.shard_map(ep.op_body(cfg, _canonical_tabs()), mesh=_local.__globals__["_mesh"](),
                       in_specs=tuple(P("x") for _ in args), out_specs=(P("x"), P("x")), check_vma=False)
    bad = _axis_index_outside_kernels(jax.make_jaxpr(fn)(*args))
    assert not bad, bad
