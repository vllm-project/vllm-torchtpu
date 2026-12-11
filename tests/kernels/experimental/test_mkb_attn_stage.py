# SPDX-License-Identifier: Apache-2.0
"""MKB attention stage: the served fused DCP decode attention body (OPT rows+mt+pk+rp+et+cs, from scores) run
through stage.run in a parent kernel under the 1-D 8-rank TP mesh (DCP partner r ^ 1) vs the served call under
a (4, dcp 2) mesh. Pallas TPU interpret mode over 8 CPU devices; bitwise.
Run with XLA_FLAGS=--xla_force_host_platform_device_count=8."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")

import jax.numpy as jnp  # noqa: E402
from jax.sharding import Mesh  # noqa: E402
from jax.sharding import PartitionSpec as P  # noqa: E402

from tests.models.minimax_m3 import dcp_fused_spmd as spmd  # noqa: E402
from vllm_torchtpu.kernels.experimental.mkb import attn_stage  # noqa: E402
from vllm_torchtpu.models.minimax_m3.kernels import msa_attention_lse, msa_dcp, msa_dcp_fused, msa_fp4  # noqa: E402

N, DCP, HL, D, TOPK = 8, 2, 8, 128, 16
FROM = dict(init_blocks=0, local_blocks=1, depth=6)


@pytest.fixture(autouse=True)
def _served(monkeypatch):
    monkeypatch.setenv(msa_dcp_fused.FUSED_OPT_ENV, "rows+mt+pk+rp+et+cs")
    monkeypatch.setenv("TPU_MINIMAX_M3_DCP_CANDIDATES_SLOTS", "6")
    msa_attention_lse.configure_max_free(0.0, enabled=True, mxu_mask=True)
    yield


def _inputs(ctx, seed=0):
    rng = np.random.default_rng(seed)
    num_tokens, _, meta, pages = spmd.step(ctx, 0, rng, 128)
    bf = lambda *s: jnp.asarray(rng.standard_normal(s)).astype(jnp.bfloat16)  # noqa: E731
    q = bf(num_tokens, 2 * HL, D)
    k, v, iq = (bf(num_tokens, 1, D) for _ in range(3))
    ik = bf(num_tokens, D)
    dist = jnp.asarray([0, 0, len(ctx)], jnp.int32)
    kv, scale, scores = [], [], []
    for r, (kv_r, index_r, scale_r) in enumerate(spmd.caches(True, pages, rng)):
        out = msa_dcp.msa_write_and_candidates_dcp(
            k, v, iq, ik, kv_r, index_r, *meta, dist, topk=TOPK, init_blocks=0, local_blocks=1, rank=r, dcp=DCP,
            scale_cache=scale_r, interpret=True, return_scores=True, decode_rows=8)
        kv.append(out[0]); scale.append(out[2]); scores.append(out[3])
    qh = msa_fp4.rotate_queries(q).transpose(1, 0, 2)  # [2 HL, T, D]
    per = lambda xs: jnp.stack([xs[r % DCP] for r in range(N)])  # noqa: E731  flat rank r holds DCP rank r % 2
    return dict(rank=jnp.asarray([[r % DCP] for r in range(N)], jnp.int32),
                q=jnp.stack([qh[(r % DCP) * HL:(r % DCP + 1) * HL] for r in range(N)]),
                kv=per(kv), scores=per(scores), scale=per(scale), meta=meta,
                had=jnp.asarray(msa_fp4.hadamard(D), jnp.bfloat16))


def _run(x, mkb):
    sh, rep = P("x"), P()
    kw = dict(dcp=DCP, sm_scale=D ** -0.5, topk=TOPK, interpret=True, from_scores=FROM)

    def body(rank, q, kv, sc, scale, sl, bt, cu, had):
        args = (rank[0], q[0], kv[0], sc[0], sl, bt, cu, scale[0], had)
        if mkb:
            parts = msa_dcp_fused.fused_attend_and_merge(*args, axis=attn_stage.dcp_partner("x"), parts=True, **kw)
            me = jax.lax.axis_index("x").reshape(1).astype(jnp.int32)
            return attn_stage.fused_standalone(parts, me=me, interpret=True)[None]
        return msa_dcp_fused.fused_attend_and_merge(*args, axis="dcp", **kw)[None]

    # The CPU interpreter addresses remote DMAs by a bare index on a 1-D mesh only: the served call runs on one
    # DCP pair (flat ranks 0, 1); every pair of the 8-rank run holds the same data.
    n = N if mkb else DCP
    mesh = Mesh(np.array(jax.devices()[:n]), ("x",) if mkb else ("dcp",))
    spec = P(mesh.axis_names[0])
    f = jax.shard_map(body, mesh=mesh, in_specs=(spec,) * 5 + (rep,) * 4, out_specs=spec, check_vma=False)
    out = np.asarray(jax.jit(f)(*(x[k][:n] for k in ("rank", "q", "kv", "scores", "scale")), *x["meta"], x["had"])
                     .astype(jnp.float32))
    return out if mkb else np.concatenate([out] * (N // DCP))


@pytest.mark.parametrize("ctx", [[300], [900, 40]])
def test_attn_stage_bitwise(ctx):
    x = _inputs(ctx)
    want, got = _run(x, False), _run(x, True)
    assert np.isfinite(want).all() and np.abs(want).max() > 0
    np.testing.assert_array_equal(got, want)


def test_attn_stage_negctl():
    x = _inputs([300])
    want = _run(x, False)
    x["q"] = x["q"].at[1, 0, 0, 0].add(1.0)
    got = _run(x, True)
    assert not np.array_equal(got, want)
