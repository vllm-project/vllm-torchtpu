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
