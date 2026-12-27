# SPDX-License-Identifier: Apache-2.0
"""Worker of `test_mkb_dcp4_stage.py` on a 4-rank DCP mesh (of 8 host
devices): `mkb.dcp4_stage.attend_partials` against the served program it
replaces (`served_partials`: all-gathers + `msa_dcp.msa_attend_dcp`), bit for
bit, under the served c48 / c56 decode options (set by the caller's env).

    mkb_dcp4_spmd.py <ctx,ctx,...> <padding rows> [mode,mode,...]

modes: ``empty`` (rows no rank / only rank 0 selects), ``control`` (rank 1
drops its candidates: the output changes and still matches), ``mutate`` (a
stage whose page keys skip the ownership test must differ), ``merge``
(`attend_merged` vs the partials + all-to-all merge), ``route``
(TPU_MINIMAX_M3_DCP4_STAGE_MAX_TOKENS routes `msa_dcp_heads.attend_and_merge`
to the stage, bitwise to the flag-off path with the all-to-all merge),
``route_xq`` (the same with TPU_MINIMAX_M3_DCP4_STAGE_XLA_Q_MIN_TOKENS: the query
heads gathered by XLA ahead of the call)."""

import os
import sys

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh
from jax.sharding import PartitionSpec as P

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dcp4_fused_spmd import DCP, G, HL, ROWS, SCALE, TOPK, D, caches, step  # noqa: E402

from vllm_torchtpu.kernels.experimental.mkb import dcp4_stage  # noqa: E402
from vllm_torchtpu.models.minimax_m3.kernels import (  # noqa: E402
    msa_dcp,
    msa_dcp_heads,
    msa_fp4,
)


XQ_ENV = "TPU_MINIMAX_M3_DCP4_STAGE_XLA_Q_MIN_TOKENS"


def mutated_module():
    import types

    with open(dcp4_stage.__file__) as f:
        src = f.read()
    old = "own = (sel >= 0) & ((sel & (dcp - 1)) == me) & (base >= 0)"
    assert src.count(old) == 1
    src = src.replace(old, "own = (sel >= 0) & (base >= 0)")
    mod = types.ModuleType("dcp4_stage_mutated")
    exec(compile(src, "dcp4_stage_mutated", "exec"), mod.__dict__)
    return mod


def main():
    ctx = [int(x) for x in sys.argv[1].split(",")]
    pad = int(sys.argv[2])
    modes = set(sys.argv[3].split(",")) if len(sys.argv) > 3 else set()
    rng = np.random.default_rng(len(ctx) * 7 + pad)
    num_tokens, num_real, meta, pages = step(ctx, pad, rng)

    def bf16(*shape):
        return jnp.asarray(rng.standard_normal(shape)).astype(jnp.bfloat16)

    q = bf16(num_tokens, DCP * HL, D)
    k, v, iq = (bf16(num_tokens, G, D) for _ in range(3))
    ik = bf16(num_tokens, D)
    dist = jnp.asarray([0, 0, len(ctx)], jnp.int32)
    kv, scale, cands = [], [], []
    for r, (kv_r, index_r, scale_r) in enumerate(caches(pages, rng)):
        out = msa_dcp.msa_write_and_candidates_dcp(
            k, v, iq, ik, kv_r, index_r, *meta, dist,
            topk=TOPK, init_blocks=1, local_blocks=1, rank=r, dcp=DCP,
            scale_cache=scale_r, interpret=True,
        )  # fmt: skip
        kv.append(out[0])
        scale.append(out[2])
        cands.append(np.asarray(out[-1]))
    cand = np.stack(cands)
    if "empty" in modes:
        for g in range(G):
            s = slice(g * 2 * TOPK, g * 2 * TOPK + TOPK)
            b = slice(g * 2 * TOPK + TOPK, (g + 1) * 2 * TOPK)
            cand[:, :ROWS, s], cand[:, :ROWS, b] = -np.inf, -1
            if len(ctx) > 1:
                cand[1:, ROWS : 2 * ROWS, s] = -np.inf
                cand[1:, ROWS : 2 * ROWS, b] = -1
    cand = jnp.asarray(cand.reshape(DCP * num_tokens, -1))
    q_in = msa_fp4.rotate_queries(q)
    mesh = Mesh(np.array(jax.devices()[:DCP]), ("dcp",))
    sh, rep = P("dcp"), P()
    ranks = jnp.arange(DCP, dtype=jnp.int32)
    kvs = jnp.concatenate(kv)
    scales = jnp.concatenate(scale)

    def run(fn, cand, merged=False, **kw):
        def body(rank, q_, kv_, sc, c, sl, bt, cu):
            return fn(
                rank, q_, kv_, sc, c, sl, bt, cu, axis="dcp", dcp=DCP,
                sm_scale=SCALE, topk=TOPK, interpret=True, **kw,
            )  # fmt: skip

        res = jax.jit(
            jax.shard_map(
                body,
                mesh=mesh,
                in_specs=(sh, P(None, "dcp"), sh, sh, sh, rep, rep, rep),
                out_specs=P(None, "dcp") if merged else (P("dcp"), P("dcp")),
                check_vma=False,
            )
        )(ranks, q_in, kvs, scales, cand, *meta)
        if merged:
            return np.asarray(res.astype(jnp.float32))
        out, lse = res
        return np.asarray(out.astype(jnp.float32)), np.asarray(lse)

    if "route" in modes or "route_xq" in modes:
        # TPU_MINIMAX_M3_DCP4_STAGE_MAX_TOKENS routes attend_and_merge to the
        # stage (counted); off, the served path with the a2a merge gives the
        # same bits and the bf16 reduce-scatter merge the last bits only.
        calls = [0]
        merged_fn = dcp4_stage.attend_merged

        def counted(*a, **k):
            calls[0] += 1
            return merged_fn(*a, **k)

        dcp4_stage.attend_merged = counted

        def routed(rank, q_, kv_, sc, c, sl, bt, cu, *, axis, dcp, sm_scale, topk,
                   interpret):
            return msa_dcp_heads.attend_and_merge(
                rank, q_, kv_, sc, c, sl, bt, cu, jnp.asarray([0, 0, len(ctx)], jnp.int32),
                axis=axis, dcp=dcp, kv_head_replicas=1, sm_scale=sm_scale, topk=topk,
                decode_rows=ROWS, rs_out_precision=True, interpret=interpret,
            )  # fmt: skip

        def with_env(**env):
            old = {k: os.environ.get(k) for k in env}
            os.environ.update(env)
            try:
                return run(routed, cand, True)
            finally:
                for k, v in old.items():
                    if v is None:
                        os.environ.pop(k)
                    else:
                        os.environ[k] = v

        stage_env, a2a_env = dcp4_stage.STAGE_ENV, "TPU_MINIMAX_M3_DCP_HEADS_MERGE_A2A_MAX_TOKENS"
        xq = "1" if "route_xq" in modes else "0"
        on = with_env(**{stage_env: "512", a2a_env: "0", XQ_ENV: xq})
        assert calls[0] == 1, f"stage not routed ({calls[0]})"
        off = with_env(**{stage_env: "0", a2a_env: "512"})
        rs = with_env(**{stage_env: "0", a2a_env: "0"})
        assert calls[0] == 1, f"stage routed with the flag off ({calls[0]})"
        same = (on == off) | (np.isnan(on) & np.isnan(off))
        assert same.all(), f"route differs {int((~same).sum())} of {on.size}"
        print("route vs rs maxabs", float(np.nanmax(np.abs(on - rs))))
        dcp4_stage.attend_merged = merged_fn
        print("OK route" + ("_xq" if xq == "1" else ""), num_tokens)
        if modes <= {"route", "route_xq"}:
            return
    if "merge" in modes:
        # The stage through the merge vs the partials + all-to-all merge.
        want = run(dcp4_stage.served_merged, cand, True)
        got = run(dcp4_stage.attend_merged, cand, True)
        rs = run(dcp4_stage.served_merged, cand, True, rs=True)
        assert np.isfinite(want).all() and np.abs(want).max() > 0
        same = (want == got) | (np.isnan(want) & np.isnan(got))
        assert same.all(), f"merged differs {int((~same).sum())} of {want.size}"
        print("merge vs rs maxabs", float(np.abs(got - rs).max()))
        # q head-major ([Hl, T, D], msa_fp4.rotate_queries_head_major's form).
        hm = run(
            lambda rank, q_, *a, **k: dcp4_stage.attend_merged(
                rank, q_.transpose(1, 0, 2), *a, q_head_major=True, **k
            ),
            cand, True,
        )
        assert np.array_equal(hm, got), "q_head_major differs"
        c = np.asarray(cand).copy().reshape(DCP, num_tokens, -1)
        for g in range(G):
            c[2, :, g * 2 * TOPK : g * 2 * TOPK + TOPK] = -np.inf
            c[2, :, g * 2 * TOPK + TOPK : (g + 1) * 2 * TOPK] = -1
        c = jnp.asarray(c.reshape(DCP * num_tokens, -1))
        alt = run(dcp4_stage.attend_merged, c, True)
        assert not np.array_equal(alt, got), "merge control"
        assert np.array_equal(alt, run(dcp4_stage.served_merged, c, True)), (
            "merge control differs"
        )
        print("OK merge", num_tokens)
        if modes == {"merge"}:
            return

    want = run(dcp4_stage.served_partials, cand)
    got = run(dcp4_stage.attend_partials, cand)
    assert np.isfinite(want[0]).all(), "non-finite"
    assert np.abs(want[0]).max() > 0, "all-zero output"
    for name, w, g in zip(("out", "lse"), want, got):
        same = (w == g) | (np.isnan(w) & np.isnan(g))
        assert same.all(), f"{name} differs {int((~same).sum())} of {w.size}"
    if "control" in modes:
        c = np.asarray(cand).copy().reshape(DCP, num_tokens, -1)
        for g in range(G):
            c[1, :, g * 2 * TOPK : g * 2 * TOPK + TOPK] = -np.inf
            c[1, :, g * 2 * TOPK + TOPK : (g + 1) * 2 * TOPK] = -1
        c = jnp.asarray(c.reshape(DCP * num_tokens, -1))
        alt = run(dcp4_stage.attend_partials, c)
        assert not np.array_equal(alt[0], got[0]), "control"
        ref = run(dcp4_stage.served_partials, c)
        assert np.array_equal(alt[0], ref[0]), "control differs"
    if "mutate" in modes:
        bad = run(mutated_module().attend_partials, cand)
        assert not np.array_equal(bad[0], want[0]), "mutation not detected"
    print("OK")


if __name__ == "__main__":
    main()
