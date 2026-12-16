# SPDX-License-Identifier: Apache-2.0
"""Barrier-protocol stress for the ws period program (TPU only; testing tool).

Per (T, seed / ctx variant): build the case once per env setting, run `chain(R)` (R dependent calls, each call
n_periods = layers / 4 periods; carried qkv / residual / caches) from the same initial operands, and compare the
final compare outputs bitwise against the reference setting (barrier rounds on, no jitter). Every setting must
match the reference; the negative control (NEGCTL under ONEBAR + jitter) must NOT match or must be reported.

    python -m vllm_torchtpu.kernels.experimental.mkb.tools.ws_stress --arm ws_mb:ws_period_tp_bs --tokens 32,64 \\
        --reps 2500 --seeds 0,1,2 --jitter 20000

Env settings per run (the kernel reads them at trace time; every setting re-traces):
  ref     : ONEBAR 0, no jitter
  ref_j   : ONEBAR 0, jitter (the barrier protocol under skew; must equal ref)
  onebar  : ONEBAR 1, no jitter
  onebar_j: ONEBAR 1, jitter (k jitter seeds)
  neg_ref : NEGCTL 1, ONEBAR 0, jitter (late reader is safe with rounds: must equal ref)
  neg     : NEGCTL 1, ONEBAR 1, jitter (late reader races: must DIFFER somewhere)
Prints one line per run: STRESS t seed setting reps periods digest match_ref secs.
"""
import argparse
import hashlib
import os
import time


def _digest(arrs):
    import numpy as np
    h = hashlib.sha1()
    for x in arrs:
        h.update(np.ascontiguousarray(np.asarray(x)).view(np.uint8).tobytes())
    return h.hexdigest()[:16]


SETTINGS = {
    "ref": dict(TPU_MKB_WS_ATT_ONEBAR="0", TPU_MKB_WS_ATT_NEGCTL="0", jit=False),
    "ref_j": dict(TPU_MKB_WS_ATT_ONEBAR="0", TPU_MKB_WS_ATT_NEGCTL="0", jit=True),
    "onebar": dict(TPU_MKB_WS_ATT_ONEBAR="1", TPU_MKB_WS_ATT_NEGCTL="0", jit=False),
    "onebar_j": dict(TPU_MKB_WS_ATT_ONEBAR="1", TPU_MKB_WS_ATT_NEGCTL="0", jit=True),
    "neg_ref": dict(TPU_MKB_WS_ATT_ONEBAR="0", TPU_MKB_WS_ATT_NEGCTL="1", jit=True),
    "neg": dict(TPU_MKB_WS_ATT_ONEBAR="1", TPU_MKB_WS_ATT_NEGCTL="1", jit=True),
}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--arm", default="vllm_torchtpu.kernels.experimental.mkb.ws_mb:ws_period_tp_bs")
    p.add_argument("--tokens", default="32,64")
    p.add_argument("--reps", type=int, default=2500, help="chained calls per run (periods = reps * layers / 4)")
    p.add_argument("--seeds", default="0,1,2", help="operand seeds (randomized ctx / page layouts)")
    p.add_argument("--ctx", default="", help="Cfg ctx override a:b (else the served default)")
    p.add_argument("--jitter", type=int, default=30000, help="max delay per site in ns (pl.delay)")
    p.add_argument("--jseeds", default="1,2", help="jitter seeds for the jitter settings")
    p.add_argument("--settings", default="ref,ref_j,onebar,onebar_j,neg_ref,neg")
    p.add_argument("--neg-tokens", default="32", help="T for the NEGCTL settings (its fingerprint does not fit VMEM at T64)")
    p.add_argument("--fresh", type=int, default=1, help="1: a new operand Pool per run")
    a = p.parse_args(argv)

    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.sharding import Mesh
    from vllm_torchtpu.kernels.experimental.mkb.tools import cases, harness, mb

    devs = mb._devices(8)
    mesh = Mesh(np.array(devs), ("x",))
    fails = 0
    for seed in [int(s) for s in a.seeds.split(",")]:
        ov = {"seed": str(seed)}
        if a.ctx:
            ov["ctx"] = a.ctx
        from vllm_torchtpu.kernels.experimental.mkb.tools import aot_sweep
        cfg = cases.served(**aot_sweep._parse_set([f"{k}={v}" for k, v in ov.items()]))
        pool = harness.Pool(mesh, cfg.seed)
        for t in [int(x) for x in a.tokens.split(",")]:
            ref = None
            for name in a.settings.split(","):
                if name.startswith("neg") and str(t) not in a.neg_tokens.split(","):
                    continue
                st = SETTINGS[name]
                for js in ([int(x) for x in a.jseeds.split(",")] if st["jit"] else [0]):
                    for k, v in st.items():
                        if k != "jit":
                            os.environ[k] = v
                    os.environ["TPU_MKB_WS_ATT_JITTER"] = f"{a.jitter}:{js}" if st["jit"] else ""
                    case = cases.resolve(a.arm)(t, cfg)
                    if a.fresh:  # regenerate every operand (the pool's arrays must not carry a previous run's state)
                        pool = harness.Pool(mesh, cfg.seed)
                    args = pool.args(case)
                    op_dig = [_digest([np.asarray(x)]) for x in args]
                    in_dig = _digest([np.asarray(x) for x in args])  # the chain must start from the same operands
                    _, chain, outs, _ = harness.programs(case, mesh)
                    out_pos = {k: i for i, k in enumerate(outs)}
                    t0 = time.perf_counter()
                    res = chain(jax.device_put(jnp.full((1,), a.reps, jnp.int32)), *args)
                    jax.block_until_ready(res)
                    secs = time.perf_counter() - t0
                    dig = _digest([np.asarray(res[out_pos[k]]) for k in case.compare])
                    keep = [pool.get(case, o) for o in case.operands]
                    moved = [o.name for o, x, d0 in zip(case.operands, keep, op_dig) if _digest([np.asarray(x)]) != d0]
                    stats = []
                    for k in case.compare:
                        x = np.asarray(res[out_pos[k]]).astype(np.float32)
                        stats.append(f"{k}:nonfinite={int((~np.isfinite(x)).sum())},absmax={float(np.nanmax(np.abs(x))):.3g}")
                    print(f"STATS setting={name} jseed={js} pool_operands_changed={moved} {' '.join(stats)}", flush=True)
                    if name == "ref":
                        ref = dig
                    match = dig == ref
                    want = not name.startswith("neg") or name == "neg_ref"
                    ok = match == want
                    fails += 0 if ok or name == "neg" else 1
                    periods = a.reps * case.meta["layers"] // 4
                    print(f"STRESS t={t} seed={seed} setting={name} jseed={js} reps={a.reps} periods={periods} "
                          f"in={in_dig} digest={dig} match_ref={match} expect_match={want} {'OK' if ok else 'UNEXPECTED'} "
                          f"secs={secs:.1f}", flush=True)
    print(f"STRESS_DONE fails={fails}", flush=True)


if __name__ == "__main__":
    main()
