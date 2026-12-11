# SPDX-License-Identifier: Apache-2.0
"""mkb.c32_idx: the stage-isolating mb arms of the c32 served non-split attention, CPU interpret mode.

- idx_cands' decomposition (msa_write_dcp + candidates_dcp) is bit for bit served_nosplit_front's candidates and
  caches (8 ranks, the mb case operands, T32).
- cand_fix (attn_only's host-built candidates) has the served format: per rank, block ids owned by the rank
  (b % DCP == rank) below the row's block count, the newest owned block present (as in the served picks,
  local_blocks = 1), scores descending, missing picks (-inf, -1).
- every arm runs `one` and a chained call (harness.programs) at T32 on the 2-rank smoke geometry (the CPU
  interpreter's fused call needs a bare DCP axis), with finite outputs.
Run with XLA_FLAGS=--xla_force_host_platform_device_count=8."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")

from jax.sharding import Mesh  # noqa: E402
from jax.sharding import PartitionSpec as P  # noqa: E402

from vllm_torchtpu.kernels.experimental.mkb import c32_idx as X  # noqa: E402,I001  (applies the env first)
from vllm_torchtpu.kernels.experimental.mkb import c32_attn as A  # noqa: E402
from vllm_torchtpu.kernels.experimental.mkb.tools import cases as C  # noqa: E402
from vllm_torchtpu.kernels.experimental.mkb.tools import harness  # noqa: E402

N = 8
CTX = (2000, 30000)
T = 32


def _bits(x):
    x = np.asarray(x)
    return x.view({1: np.uint8, 2: np.uint16, 4: np.uint32}[x.dtype.itemsize])


@pytest.fixture(scope="module")
def front():
    if len(jax.devices()) < N:
        pytest.skip("needs XLA_FLAGS=--xla_force_host_platform_device_count=8")
    cfg = C.served(layers=1, interpret=True, ctx=CTX)
    mesh = Mesh(np.array(jax.devices()[:N]), ("x",))
    case = X.idx_cands(T, cfg)
    names = case.names()
    args = harness.Pool(mesh, seed=0).args(case)
    sn = C._scale_name(cfg, 0)
    row0 = A._row0(cfg)

    def body(*arrs):
        o = dict(zip(names, arrs))
        meta = X._meta(o)
        _, cand_s, kv_s, idx_s, sc_s = A.served_nosplit_front(o["qkv"], o["cos_sin"], o["qkt_00"], o["kv_00"],
                                                              o["idx_00"], o[sn], row0, meta, cfg)
        _, iq, kv, idx, sc_v = X.rope_write(o, cfg)
        cand = X.candidates(iq, idx, sc_v, meta, cfg)
        return cand_s[None], kv_s, idx_s, sc_s, cand[None], kv, idx, X._out(o, cfg, None, kv, idx, sc_v)[sn]

    f = jax.jit(jax.shard_map(body, mesh=mesh, in_specs=tuple(harness.specs(case)), out_specs=(P("x"),) * 8,
                              check_vma=False))
    return cfg, [np.asarray(x) for x in f(*args)]


def test_idx_cands_bitwise_served_front(front):
    _, (cand_s, kv_s, idx_s, sc_s, cand, kv, idx, sc) = front
    assert np.isfinite(cand_s[..., :C.TOPK]).any(axis=-1).all()
    for a, b in ((cand_s, cand), (kv_s, kv), (idx_s, idx), (sc_s, sc)):
        assert (_bits(a) == _bits(b)).all()


def test_fixed_candidates_format(front):
    cfg, (cand_s, *_) = front
    fix = X.fixed_candidates(T, cfg)  # [n, T, 2K]
    (sl, _, cu, _), _ = C.step_meta(T, cfg, cfg.seed)
    assert fix.shape == cand_s.shape
    for name, c in (("served", cand_s), ("fixed", fix)):
        for r in range(N):
            for j in range(T // C.ROWS):
                for i in range(cu[j], cu[j + 1]):
                    pos = sl[j] - (cu[j + 1] - i)
                    nblk = pos // C.PAGE + 1
                    s, b = c[r, i, :C.TOPK], c[r, i, C.TOPK:]
                    live = b >= 0
                    assert live.sum() == min(C.TOPK, len(range(r % 2, nblk, 2))), (name, r, i)
                    assert np.all(np.isneginf(s[~live])) and np.all(b[~live] == -1), (name, r, i)
                    bl = b[live].astype(np.int64)
                    assert np.all(bl % 2 == r % 2) and np.all(bl < nblk) and len(set(bl)) == bl.size, (name, r, i)
                    if (nblk - 1) % 2 == r % 2:  # the local block (local_blocks = 1) is this rank's: forced
                        assert nblk - 1 in bl, (name, r, i)
                    assert np.all(np.diff(s[live]) <= 0), (name, r, i)


@pytest.mark.parametrize("arm", X.ARMS)
def test_arm_runs_t32_smoke(arm):
    if len(jax.devices()) < 2:
        pytest.skip("needs 2 devices")
    cfg = C.smoke(layers=1)
    mesh = Mesh(np.array(jax.devices()[:cfg.n]), ("x",))
    case = getattr(X, arm)(T, cfg)
    args = harness.Pool(mesh, seed=0).args(case)
    one, chain, outs, chained = harness.programs(case, mesh)
    first = one(*args)
    for k, v in zip(outs, first):
        assert np.isfinite(np.asarray(v, np.float32)).all(), k
    names = case.names()
    pos = {k: i for i, k in enumerate(outs)}
    for k, v in case.carry.items():
        args[names.index(v)] = first[pos[k]]
    res = chain(jax.numpy.ones((1,), jax.numpy.int32), *args)
    jax.block_until_ready(res)
