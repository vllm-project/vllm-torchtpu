# SPDX-License-Identifier: Apache-2.0
"""The c32 call-site layer ops keep the in-op large-class lax.cond only on buckets that can hold a large-class
request (mb16: the cond costs up to ~19 us/layer). c32split folds 4 index heads: T * 4 <= 128 rows (T <= 32) is
always small; c32ns folds none: T <= 128 is always small."""

import jax
import pytest
from jax.sharding import PartitionSpec as P

from tests.models.minimax_m3 import test_mkb_c32split as CS
from tests.models.minimax_m3 import test_mkb_c32ns as NS


def _has_cond(jaxpr) -> bool:
    def walk(j):
        for e in j.eqns:
            if e.primitive.name == "cond":
                return True
            if e.primitive.name == "pallas_call":
                continue
            for v in e.params.values():
                for sub in (v if isinstance(v, (list, tuple)) else [v]):
                    inner = getattr(sub, "jaxpr", None)
                    if inner is not None and walk(getattr(inner, "jaxpr", inner)):
                        return True
        return False

    return walk(jaxpr.jaxpr)


def _jaxpr(body, args):
    fn = jax.shard_map(body, mesh=CS._mesh(), in_specs=tuple(P("x") for _ in args), out_specs=P("x"),
                       check_vma=False)
    return jax.make_jaxpr(fn)(*args)


@pytest.mark.parametrize("t,cond", [(16, False), (32, False), (48, True), (128, True)])
def test_c32split_cond_only_where_large_is_possible(CS_env, t, cond):
    ins, p = CS._prologue(t)
    fixed = dict(p, qkv=CS._sds((t, 1536), CS.BF16), sl=ins[0], bt=ins[1], cu=ins[2], dist=ins[3])
    args = [fixed[nm] for nm in CS.mb.C32_LAYER_ARGS[:-len(CS.mb.C32_PER)]] + [CS._sds(*CS.PER[nm])
                                                                                for nm in CS.mb.C32_PER]
    assert _has_cond(_jaxpr(CS.mb.c32_layer_body(CS._cfg()), args)) == cond


@pytest.mark.parametrize("t,cond", [(32, False), (128, False), (160, True)])
def test_c32ns_cond_only_where_large_is_possible(NS_env, t, cond):
    ins, p = NS._prologue(t)
    args = NS._layer_args(t, ins, p)
    assert _has_cond(_jaxpr(NS.mb.ns_layer_body(CS._cfg()), args)) == cond


@pytest.fixture
def CS_env(monkeypatch):
    yield from CS._c32.__wrapped__(monkeypatch)


@pytest.fixture
def NS_env(monkeypatch):
    yield from NS._c32ns.__wrapped__(monkeypatch)
