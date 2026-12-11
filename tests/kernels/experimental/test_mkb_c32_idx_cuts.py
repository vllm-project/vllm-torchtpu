# SPDX-License-Identifier: Apache-2.0
"""mkb.c32_idx indexer cut arms (idx_cuts.md), CPU interpret mode.

- msa_indexer.decode_tight parses TPU_MINIMAX_M3_INDEXER_DECODE_TIGHT (off by default: the served graph unchanged).
- every cut arm runs `one` and a chained call at T32 on the 2-rank smoke geometry, finite outputs.
- the bitwise options give the served candidates bit for bit: pages512, DECODE_TIGHT rows8 (T160: no large class,
  2 S tiles), defer on vs off (DECODE_TIGHT defer1 turns it off at T160: the claim behind defer12), the tied
  (in-chain) metadata of idx_chain.
- quad runs and its candidates are valid packed lists (numerics: idx_cuts.md, c32_idx.quad_numerics).
Run with XLA_FLAGS=--xla_force_host_platform_device_count=8."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")

from jax.sharding import Mesh  # noqa: E402
from jax.sharding import PartitionSpec as P  # noqa: E402

from vllm_torchtpu.kernels.experimental.mkb import c32_idx as X  # noqa: E402,I001  (applies the env first)
from vllm_torchtpu.kernels.experimental.mkb.tools import cases as C  # noqa: E402
from vllm_torchtpu.kernels.experimental.mkb.tools import harness  # noqa: E402
from vllm_torchtpu.models.minimax_m3.kernels import msa_indexer  # noqa: E402


def _bits(x):
    x = np.asarray(x)
    return x.view({1: np.uint8, 2: np.uint16, 4: np.uint32}[x.dtype.itemsize])


def test_decode_tight_parse(monkeypatch):
    monkeypatch.delenv(msa_indexer.DECODE_TIGHT_ENV, raising=False)
    assert msa_indexer.decode_tight() == msa_indexer.DecodeTight(msa_indexer._DEFER_MAX_OUT_BYTES, 0)
    monkeypatch.setenv(msa_indexer.DECODE_TIGHT_ENV, "defer12+rows8")
    assert msa_indexer.decode_tight() == msa_indexer.DecodeTight(12 << 20, 8)
    monkeypatch.setenv(msa_indexer.DECODE_TIGHT_ENV, "rows")
    with pytest.raises(ValueError):
        msa_indexer.decode_tight()


@pytest.mark.parametrize("arm", X.CUT_ARMS)
def test_cut_arm_runs_t32_smoke(arm):
    if len(jax.devices()) < 2:
        pytest.skip("needs 2 devices")
    cfg = C.smoke(layers=1)
    mesh = Mesh(np.array(jax.devices()[:cfg.n]), ("x",))
    case = getattr(X, arm)(32, cfg)
    args = harness.Pool(mesh, seed=0).args(case)
    one, chain, outs, _ = harness.programs(case, mesh)
    first = one(*args)
    for k, v in zip(outs, first):
        assert np.isfinite(np.asarray(v, np.float32)).all(), k
    names = case.names()
    pos = {k: i for i, k in enumerate(outs)}
    for k, v in case.carry.items():
        args[names.index(v)] = first[pos[k]]
    jax.block_until_ready(chain(jax.numpy.ones((1,), jax.numpy.int32), *args))


def _cands(t, cfg, envs, tie=False):
    """Per env: this rank's packed candidates [n, T, 2K] on the idx_cands operands (one jit, 2 ranks)."""
    mesh = Mesh(np.array(jax.devices()[:cfg.n]), ("x",))
    case = X.idx_cands(t, cfg)
    names = case.names()
    args = harness.Pool(mesh, seed=0).args(case)

    def body(*arrs):
        o = dict(zip(names, arrs))
        _, iq, _, idx, sc_v = X.rope_write(o, cfg)
        out = []
        for env in envs:
            meta = X._tied(o)[0] if tie else X._meta(o)
            with X.arm_env(env):
                out.append(X.candidates(iq, idx, sc_v, meta, cfg)[None])
        return tuple(out)

    f = jax.jit(jax.shard_map(body, mesh=mesh, in_specs=tuple(harness.specs(case)),
                              out_specs=(P("x"),) * len(envs), check_vma=False))
    return [np.asarray(x) for x in f(*args)]


def test_bitwise_options_t32():
    if len(jax.devices()) < 2:
        pytest.skip("needs 2 devices")
    cfg = C.smoke(layers=1, pages_per_seq=512, ctx=(20000, 60000))
    envs = [X._dopt(), X.CUT_ENVS["idx_p512"], X.CUT_ENVS["idx_rows8"], X.CUT_ENVS["idx_stack"]]
    ref, *rest = _cands(32, cfg, envs)
    assert np.isfinite(ref[..., :C.TOPK]).any(axis=-1).all()
    for env, c in zip(envs[1:], rest):
        assert (_bits(ref) == _bits(c)).all(), env
    tied, = _cands(32, cfg, [X._dopt()], tie=True)
    assert (_bits(ref) == _bits(tied)).all()


def test_bitwise_rows8_defer_t160():
    """T160 > block_q 128: the served form has the large class (conditional) and T/8 + 60 tiles; rows8 drops both.
    defer1 (1 MiB cap) turns defer off for the 7.5 MB output: the same bits as defer on."""
    if len(jax.devices()) < 2:
        pytest.skip("needs 2 devices")
    cfg = C.smoke(layers=1, max_seqs=20, pages_per_seq=4096, ctx=(200, 3000))
    envs = [X._dopt(), X.CUT_ENVS["idx_rows8"], {X.TIGHT: "defer1"}, X.CUT_ENVS["idx_defer12"]]
    ref, *rest = _cands(160, cfg, envs)
    for env, c in zip(envs[1:], rest):
        assert (_bits(ref) == _bits(c)).all(), env


def test_quad_candidates_valid_t32():
    if len(jax.devices()) < 2:
        pytest.skip("needs 2 devices")
    cfg = C.smoke(layers=1, pages_per_seq=512, ctx=(20000, 60000))
    ref, quad = _cands(32, cfg, [X._dopt(), X.CUT_ENVS["idx_quad"]])
    k = C.TOPK
    for c in (ref, quad):
        live = c[..., k:] >= 0
        assert ((c[..., k:] % 2 == np.arange(cfg.n)[:, None, None] % 2) | ~live).all()
        assert (live.sum(-1) == (ref[..., k:] >= 0).sum(-1)).all()
    overlap = np.mean([len(set(ref[r, i, k:]) & set(quad[r, i, k:])) / k
                       for r in range(cfg.n) for i in range(32)])
    assert overlap > 0.5, overlap
