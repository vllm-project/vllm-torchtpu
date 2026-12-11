# SPDX-License-Identifier: Apache-2.0
"""Worker of test_mkb_dcp4_cases.py (a subprocess: the CPU device count is fixed at JAX start-up).

    mkb_dcp4_worker.py <T> <arm,arm,...> [pairs a:b,...] [k=v cfg overrides ...]

Builds each cases_dcp4 arm at T on the smoke geometry (one DCP group of 4 CPU devices, Pallas interpret mode,
the served c48 env), runs one call and one chained call, and prints one JSON line "RESULT {...}": per arm its
body record (what the chain ran), output checksums / finiteness, and per pair the differing element counts.
"""

import json
import sys


def main():
    t = int(sys.argv[1])
    arms = [a for a in sys.argv[2].split(",") if a]
    pairs = [tuple(p.split(":")) for p in (sys.argv[3].split(",") if len(sys.argv) > 3 else []) if p]
    from vllm_torchtpu.kernels.experimental.mkb.tools import aot_sweep, served_env
    ov = aot_sweep._parse_set(sys.argv[4:])
    served_env.apply("c48")
    import jax
    import jax.numpy as jnp
    import numpy as np
    from vllm_torchtpu.kernels.experimental.mkb.tools import cases, cases_dcp4, harness, mb

    served_env.configure_max_free("c48")
    cfg = cases_dcp4.smoke(**ov)
    mesh = harness.make_mesh(jax.devices()[:cfg.n], cfg)
    pool = harness.Pool(mesh, cfg.seed)
    res, outs = {"t": t, "mesh": dict(mesh.shape), "arms": {}, "pairs": {}}, {}
    for arm in arms:
        jax.clear_caches()
        case = cases.resolve(f"vllm_torchtpu.kernels.experimental.mkb.tools.cases_dcp4:{arm}")(t, cfg)
        one, chain, names, chained = harness.programs(case, mesh)
        args = pool.args(case)
        first = one(*args)
        jax.block_until_ready(first)
        pos = {k: i for i, k in enumerate(names)}
        cmp = {k: np.asarray(first[pos[k]]) for k in case.compare}
        outs[arm] = cmp
        rec = dict(case=case.name, body=case.meta.get("body"), pages=case.meta.get("pages"),
                   checksum=mb._digest([cmp[k] for k in case.compare]),
                   finite=not bool(np.isnan(np.asarray(cmp["o"], np.float32)).any()),  # -inf: empty candidates
                   o_absmax=float(np.abs(np.nan_to_num(np.asarray(cmp["o"], np.float32), neginf=0.0)).max()))
        a2 = pool.args(case)
        r = chain(jnp.ones((1,), jnp.int32), *a2)
        jax.block_until_ready(r)
        rec["chain_ok"] = True
        res["arms"][arm] = rec
    for a, b in pairs:
        nd = {k: int((mb._bits(outs[a][k]) != mb._bits(outs[b][k])).sum()) for k in outs[a] if k in outs[b]}
        det = {k: mb._diff_detail(outs[a][k], outs[b][k]) for k, v in nd.items() if v}
        res["pairs"][f"{a}:{b}"] = dict(ndiff=nd, size={k: int(outs[a][k].size) for k in nd}, detail=det)
    print("RESULT " + json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
