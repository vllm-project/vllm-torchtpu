# SPDX-License-Identifier: Apache-2.0
"""MKB c32 non-split layer (mkb.c32_ns.ns_prologue + c32_ns_layer, one parent call; bench arm mkb_c32_nsx) vs the
served c32 non-split composition (mkb.c32_attn.served_c32_nosplit: msa_write_and_candidates_dcp -> rotate_queries
-> fused call over merged [T, 2K] candidates -> served o_proj) on the mb case operands (c32 env, 8 ranks, DCP 2),
CPU interpret mode, bitwise: candidates, fused attention output, kv / idx / scale caches; xa within the CPU
interpreter's in-kernel fp8 dot bound (test_mkb_c32_split.XA_MAX_*; TPU bits from the mb pair).
Run with XLA_FLAGS=--xla_force_host_platform_device_count=8."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")

from jax.sharding import Mesh  # noqa: E402
from jax.sharding import PartitionSpec as P  # noqa: E402

# c32_attn first: it applies the c32 env before the kernels read it.
from vllm_torchtpu.kernels.experimental.mkb import c32_attn as M  # noqa: E402,I001
from vllm_torchtpu.kernels.experimental.mkb.tools import cases as C  # noqa: E402
from vllm_torchtpu.kernels.experimental.mkb.tools import harness  # noqa: E402
from tests.kernels.experimental import test_mkb_c32_nosplit as NS  # noqa: E402
from tests.kernels.experimental import test_mkb_c32_split as S  # noqa: E402

N = S.N


def _setup(t):
    if len(jax.devices()) < N:
        pytest.skip("needs XLA_FLAGS=--xla_force_host_platform_device_count=8")
    cfg = C.served(layers=1, interpret=True, ctx=S.CTX)
    mesh = Mesh(np.array(jax.devices()[:N]), ("x",))
    case = M.mkb_c32_nsx(t, cfg)
    args = harness.Pool(mesh, seed=0).args(case)
    return cfg, mesh, case, {n: np.asarray(a) for n, a in zip(case.names(), args)}


def _mkb(cfg, mesh, case, ops):
    sn = C._scale_name(cfg, 0)
    names = case.names()

    def body(*arrs):
        out = M.mkb_attn_nsx(dict(zip(names, arrs)), cfg, debug=True)
        return (out["xa"], out["kv_00"], out["idx_00"], out[sn], out["cand"][None], out["attn"][None])

    f = jax.shard_map(body, mesh=mesh, in_specs=tuple(harness.specs(case)), out_specs=(P("x"),) * 6,
                      check_vma=False)
    xa, kv, idx, sc, cand, attn = jax.jit(f)(*[ops[n] for n in names])
    return dict(xa=xa.reshape(N, -1, xa.shape[-1]), kv_00=kv, idx_00=idx, sc=sc, cand=cand, attn=attn)


@pytest.mark.parametrize("t", [32, 64])
def test_c32_nsx_layer_bitwise(t):
    cfg, mesh, case, ops = _setup(t)
    want = NS._nosplit(cfg, mesh, case, ops)
    got = _mkb(cfg, mesh, case, ops)
    assert np.isfinite(np.asarray(want["xa"], np.float32)).all()
    assert np.isfinite(np.asarray(want["cand"])[..., :C.TOPK]).any(axis=-1).all()
    bad = S._compare(want, got)
    assert not bad, bad
