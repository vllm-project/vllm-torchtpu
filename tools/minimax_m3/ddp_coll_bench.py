"""Decode-DP collectives on the 8 cores of a TPU v7x D slice (4 chips x 2).

Per total step rows R (H = 6144 bf16), time per op of:
  ar_psum  XLA all-reduce [R, H]                    (today's TP AR, fallback)
  ar_rh    Pallas recursive-halving bf16 AR [R, H]  (today's TP AR, <= 512 rows)
  ag       all-gather [R/8, H] -> [R, H]            (DP attention -> MoE input)
  rs       reduce-scatter [R, H] -> [R/8, H]        (MoE output -> DP rows)
  ag_rs    the pair (one DP layer's collectives)
  a2a      dense all-to-all [8, R/8, H]             (EP dispatch at full capacity)
  a2a_q    dense all-to-all [8, ceil(.45 R/8), H]   (EP dispatch sized for
           top-4 of 128 experts over 8 ranks: ~41% of a rank's rows reach a
           given rank; 0.45 leaves margin)
Each is a chain of N dependent ops in one jit, median of REPS.
Usage: ddp_coll_bench.py [R,...] [N] [REPS]
"""

import sys
import time

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

ROWS = [int(r) for r in (sys.argv[1] if len(sys.argv) > 1 else "128,256,512,1024,2048").split(",")]
N = int(sys.argv[2]) if len(sys.argv) > 2 else 20
REPS = int(sys.argv[3]) if len(sys.argv) > 3 else 10
H = 6144
devs = sorted(jax.devices(), key=lambda d: d.id)
G = len(devs)  # 8 on a 2x2x1 slice, 16 on 2x2x2
mesh = Mesh(np.array(devs), ("x",))
spec = P("x")
try:
    from vllm_torchtpu.kernels.collectives import tp_all_reduce_rh as rh

    tab = rh.layout_table(devs)
except Exception as e:  # noqa: BLE001
    rh = None
    print(f"DDPC rh unavailable: {type(e).__name__}: {e}", flush=True)
print("DDPC G", G, "devices", [(d.id, tuple(d.coords), d.core_on_chip) for d in devs], flush=True)
rank = jax.device_put(jnp.arange(G, dtype=jnp.int32), NamedSharding(mesh, spec))


def bounded(y):
    return (y.astype(jnp.float32) * 0.35).astype(jnp.bfloat16)


def ops(rows):
    loc = rows // G
    cap = max(8, -(-int(0.45 * loc) // 8) * 8)

    def ar_psum(x, r):  # x [rows, H] per rank
        return bounded(lax.psum(x, "x"))

    def ar_rh(x, r):
        return bounded(rh.all_reduce(x, r, tab, "bf16", 2))

    def ag(x, r):  # x [loc, H]
        g = lax.all_gather(x, "x", tiled=True)
        return bounded(g[:loc] + g[-loc:])

    def rs(x, r):  # x [rows, H]
        s = lax.psum_scatter(x, "x", tiled=True)
        return bounded(jnp.tile(s, (G, 1)))

    def ag_rs(x, r):  # x [loc, H]
        g = lax.all_gather(x, "x", tiled=True)
        return bounded(lax.psum_scatter(g, "x", tiled=True))

    def a2a(x, r):  # x [8, loc, H]
        return bounded(lax.all_to_all(x, "x", 0, 0, tiled=False))

    def a2a_q(x, r):  # x [8, cap, H]
        return bounded(lax.all_to_all(x, "x", 0, 0, tiled=False))

    shapes = {
        "ar_psum": (rows, H),
        "ar_rh": (rows, H),
        "ag": (loc, H),
        "rs": (rows, H),
        "ag_rs": (loc, H),
        "a2a": (G, loc, H),
        "a2a_q": (G, cap, H),
    }
    fns = {"ar_psum": ar_psum, "ag": ag, "rs": rs, "ag_rs": ag_rs, "a2a": a2a, "a2a_q": a2a_q}
    if rh is not None and rows <= 512 and G == 8:
        fns["ar_rh"] = ar_rh
    return fns, shapes


def chain(f):
    def body(x, r):
        return lax.fori_loop(0, N, lambda i, y: f(y, r), x)

    return jax.jit(jax.shard_map(body, mesh=mesh, in_specs=(spec, spec), out_specs=spec, check_vma=False))


IS0 = jax.process_index() == 0
for rows in ROWS:
    fns, shapes = ops(rows)
    for name, f in fns.items():
        shp = shapes[name]
        xg = jax.random.normal(jax.random.PRNGKey(rows), (G * shp[0],) + shp[1:], jnp.float32)
        x = jax.device_put(xg.astype(jnp.bfloat16), NamedSharding(mesh, spec))
        try:
            g = chain(f)
            g(x, rank).block_until_ready()
            ts = []
            for _ in range(REPS):
                t = time.perf_counter()
                g(x, rank).block_until_ready()
                ts.append((time.perf_counter() - t) / N * 1e6)
            IS0 and print(f"DDPC rows={rows} op={name} shape={shp} us={float(np.median(ts)):.1f} min={min(ts):.1f}", flush=True)
        except Exception as e:  # noqa: BLE001
            IS0 and print(f"DDPC rows={rows} op={name} ERROR {type(e).__name__}: {str(e)[:300]}", flush=True)
