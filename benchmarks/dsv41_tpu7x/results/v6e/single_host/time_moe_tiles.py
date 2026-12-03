"""Fused MoE kernel: tile height (capacity) sweep on one 8-chip host.

DeepSeek sizes (hidden 5120, inter 2048, top-6, 12 fp4 experts per rank, EP8).
For each (capacity, tokens/rank) ONE program is compiled: a jitted fori_loop
whose body is one MoE layer. ms/layer = (t[N_HI layers] - t[N_LO layers]) /
(N_HI - N_LO), each t the min (and median) over REPS calls, so the per-call
dispatch floor cancels. The loop body also does one elementwise add on x
(to make the layer depend on the previous one); it is the same for every case.

Routing is data, so "uniform" and "skew" reuse the same compiled program.
Outputs of every capacity are compared bit-for-bit with capacity 128.

env: CAPS, TOKENS, ROUTING, N_LO, N_HI, REPS, HOT (expert ids), HOT_X (target
load of a hot expert as a multiple of the mean).
"""
import logging
import os
import time

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from vllm_torchtpu.kernels.fused_moe.v2 import AXIS, WeightFormat, fused_ep_moe_v2, host, kernel

logging.basicConfig(level=logging.WARNING)
HID, INTER, EP, G_LOCAL, TOPK, QB = 5120, 2048, 8, 12, 6, 512
INTER = int(os.environ.get("INTER", INTER))  # the engine pads inter to 2560
ACT = os.environ.get("ACT", "silu")  # the engine: silu_and_mul_with_clamp
E = EP * G_LOCAL
CAPS = [int(c) for c in os.environ.get("CAPS", "128,256,512").split(",")]
TOKENS = [int(c) for c in os.environ.get("TOKENS", "192,384,768").split(",")]
ROUTING = os.environ.get("ROUTING", "uniform,skew").split(",")
N_LO, N_HI, REPS = (int(os.environ.get(k, d)) for k, d in (("N_LO", 3), ("N_HI", 23), ("REPS", 7)))
# Hot experts: two on rank 0, one on rank 3, one on rank 5.
HOT = [int(c) for c in os.environ.get("HOT", "0,5,40,66").split(",")]
HOT_X = float(os.environ.get("HOT_X", "3"))
mesh = Mesh(np.asarray(jax.devices()[:EP]), axis_names=(AXIS,))
shard = NamedSharding(mesh, P(AXIS))
print(
    f"device={jax.devices()[0].device_kind} hidden={HID} inter={INTER} act={ACT} experts={E} ({G_LOCAL}/rank) topk={TOPK} "
    f"max_tile_rows={host.max_tile_rows()} rungs_override={os.environ.get('MOE_FUSED_EP_V2_HEIGHT_RUNGS_OVERRIDE')} "
    f"N_LO={N_LO} N_HI={N_HI} REPS={REPS}",
    flush=True,
)


@jax.jit
def make_w(key):
    def one(k, shape):
        w = jax.random.randint(k, shape, 0, 16, jnp.int32).astype(jnp.uint4)
        return lax.with_sharding_constraint(lax.bitcast_convert_type(w, jnp.float4_e2m1fn), shard)

    k1, k2, k3, k4 = jax.random.split(key, 4)
    w1 = one(k1, (E, HID, 2 * INTER))
    w2 = one(k2, (E, INTER, HID))
    s1 = lax.with_sharding_constraint(jax.random.uniform(k3, (E, HID // QB, 2 * INTER), jnp.float32, 0.01, 0.02), shard)
    s2 = lax.with_sharding_constraint(jax.random.uniform(k4, (E, INTER // QB, HID), jnp.float32, 0.01, 0.02), shard)
    return w1, w2, s1, s2


W = make_w(jax.random.key(0))
for a in W:
    a.block_until_ready()


def expert_rows(g):
    top = np.argpartition(-g, TOPK - 1, axis=1)[:, :TOPK]
    return np.bincount(top.reshape(-1), minlength=E)


def make_inputs(t_rank, routing):
    """x and gating logits on the host; skew adds one logit bias to HOT experts,
    bisected so that their mean load is HOT_X times the all-expert mean."""
    T = t_rank * EP
    rng = np.random.default_rng(7 + t_rank)
    x = (rng.standard_normal((T, HID), dtype=np.float32) / 10).astype(jnp.bfloat16)
    g = rng.standard_normal((T, E), dtype=np.float32)
    if routing == "skew":
        mean = T * TOPK / E
        lo, hi = 0.0, 6.0
        for _ in range(30):
            b = (lo + hi) / 2
            gb = g.copy()
            gb[:, HOT] += b
            if expert_rows(gb)[HOT].mean() < HOT_X * mean:
                lo = b
            else:
                hi = b
        g[:, HOT] += hi
    rows = expert_rows(g)
    per_rank = rows.reshape(EP, G_LOCAL)
    desc = (
        f"rows/expert mean={rows.mean():.0f} max={rows.max()} min={rows.min()} hot={rows[HOT].tolist() if routing == 'skew' else '-'} "
        f"rows/rank={per_rank.sum(1).tolist()}"
    )
    tiles = {c: int((-(-per_rank // c)).sum(1).max()) for c in (32, 64, 128, 256, 512)}
    return jax.device_put(x, shard), jax.device_put(g, shard), desc + f" max-rank tiles@32/64/128/256/512={tiles[32]}/{tiles[64]}/{tiles[128]}/{tiles[256]}/{tiles[512]}"


def build(cap):
    def layer(x, g, w1, w2, s1, s2):
        return fused_ep_moe_v2(
            x, w1, w2, s1, s2, g, sharded_plan=True, topk=TOPK, renormalize=True, mesh=mesh,
            capacity=cap, weight_format=WeightFormat.FP4, rhs_qb=QB, act_fn=ACT,
        )

    @jax.jit
    def run_n(n, x, g, w1, w2, s1, s2):
        def body(_, c):
            xi, _y = c
            y = layer(xi, g, w1, w2, s1, s2)
            return xi + (y * 0).astype(xi.dtype), y.astype(x.dtype)

        return lax.fori_loop(0, n, body, (x, jnp.zeros_like(x)))[1]

    return run_n


def describe(cap, t_rank):
    T = t_rank * EP
    rows_alloc = host.ragged_stride_bound(T, TOPK, E, cap)
    s = host.fit_weight_slots(G_LOCAL, cap, HID, INTER, weight_format=WeightFormat.FP4, rhs_qb=QB)
    return (
        f"rows_alloc={rows_alloc} one_tile_mode(push_from_vmem,chunked)={rows_alloc <= E * cap} "
        f"rungs={kernel.tile_height_rungs(cap, rows_alloc, G_LOCAL, EP)} prefetch_distance={s.distance} nbuf={s.nbuf} "
        f"vmem_est={s.vmem_bytes / 2**20:.1f}MiB limit={s.limit / 2**20:.1f}MiB fits={s.fits}"
    )


def timed(f, n, args):
    ts = []
    for _ in range(REPS):
        t = time.perf_counter()
        f(n, *args).block_until_ready()
        ts.append(time.perf_counter() - t)
    return min(ts), sorted(ts)[len(ts) // 2]


for t_rank in TOKENS:
    data = {r: make_inputs(t_rank, r) for r in ROUTING}
    for r in ROUTING:
        print(f"INPUT tokens/rank={t_rank} routing={r}: {data[r][2]}", flush=True)
    ref = {}
    for cap in CAPS:
        try:
            print(f"BUILD cap={cap} tokens/rank={t_rank}: {describe(cap, t_rank)}", flush=True)
            f = build(cap)
            for r in ROUTING:
                x, g, _ = data[r]
                args = (x, g, *W)
                t = time.perf_counter()
                y = np.asarray(f(1, *args).astype(jnp.float32))
                first = time.perf_counter() - t
                finite = bool(np.isfinite(y).all())
                if cap == CAPS[0]:
                    ref[r] = y
                    same = "ref"
                else:
                    same = (
                        "BITEXACT"
                        if np.array_equal(y, ref[r])
                        else f"DIFFERS(n={int((y != ref[r]).sum())} of {y.size}, max|d|={float(np.nanmax(np.abs(y - ref[r]))):.4g}, "
                        f"rel_l2={float(np.linalg.norm(y - ref[r]) / np.linalg.norm(ref[r])):.4g})"
                    )
                lo_min, lo_med = timed(f, N_LO, args)
                hi_min, hi_med = timed(f, N_HI, args)
                d = N_HI - N_LO
                print(
                    f"OK   cap={cap:3d} tokens/rank={t_rank:3d} routing={r:7s}: {(hi_min - lo_min) / d * 1e3:7.3f} ms/layer "
                    f"(from medians {(hi_med - lo_med) / d * 1e3:7.3f}; t{N_LO}={lo_min * 1e3:.2f} ms t{N_HI}={hi_min * 1e3:.2f} ms; "
                    f"first {first:.1f}s) vs_cap{CAPS[0]}={same} finite={finite} |y|mean={float(np.abs(y).mean()):.4g}",
                    flush=True,
                )
        except Exception as e:  # noqa: BLE001
            m = " ".join(str(e).split())
            print(f"FAIL cap={cap} tokens/rank={t_rank}: {type(e).__name__}: {m[:600]}", flush=True)
            if "Halt" in m or "halt" in m:
                print("core halted; stopping this process", flush=True)
                raise SystemExit(3)
