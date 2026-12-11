# SPDX-License-Identifier: Apache-2.0
"""Worker of `test_mkb_dcp4_stage.py` on a 4-rank DCP mesh (of 8 host
devices): `mkb.dcp4_stage.attend_partials` against the served program it
replaces (`served_partials`: all-gathers + `msa_dcp.msa_attend_dcp`), bit for
bit, under the served c48 / c56 decode options (set by the caller's env).

    mkb_dcp4_spmd.py <ctx,ctx,...> <padding rows> [mode,mode,...]

modes: ``empty`` (rows no rank / only rank 0 selects), ``control`` (rank 1
drops its candidates: the output changes and still matches), ``mutate`` (a
stage whose page keys skip the ownership test must differ)."""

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
from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp, msa_fp4  # noqa: E402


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

    if "merge" in modes:
        # The stage through the merge vs the partials + all-to-all merge.
        want = run(dcp4_stage.served_merged, cand, True)
        got = run(dcp4_stage.attend_merged, cand, True)
        rs = run(dcp4_stage.served_merged, cand, True, rs=True)
        assert np.isfinite(want).all() and np.abs(want).max() > 0
        same = (want == got) | (np.isnan(want) & np.isnan(got))
        assert same.all(), f"merged differs {int((~same).sum())} of {want.size}"
        print("merge vs rs maxabs", float(np.abs(got - rs).max()))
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
