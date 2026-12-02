"""v6e, 8 chips: fused EP MoE kernel with FP8 expert weights (per-channel scales), at DeepSeek-V4.1 shapes.
G_LOCAL local experts per rank: 6 mimics a 64-rank engine, 12 a 32-rank one (fp8 at 12/rank would not fit 32 GiB).
Usage: time_moe_fp8.py <g_local> [inter]
"""
import sys, time
import numpy as np, jax, jax.numpy as jnp
from jax import lax
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
from vllm_torchtpu.kernels.fused_moe.v2 import AXIS, WeightFormat, fused_ep_moe_v2

FP8 = jnp.float8_e4m3fn
G_LOCAL = int(sys.argv[1]); INTER = int(sys.argv[2]) if len(sys.argv) > 2 else 2560
HID, EP, TOPK = 5120, 8, 6
E = EP * G_LOCAL
mesh = Mesh(np.asarray(jax.devices()[:EP]), axis_names=(AXIS,)); shard = NamedSharding(mesh, P(AXIS))
print(f"device: {jax.devices()[0].device_kind} fp8 weights hidden={HID} inter={INTER} experts={E} ({G_LOCAL}/rank) topk={TOPK}", flush=True)


def local(_):
    me = lax.axis_index(AXIS)
    k1, k2 = jax.random.split(jax.random.fold_in(jax.random.key(0), me))
    out = []
    for key, shape in ((k1, (G_LOCAL, HID, 2 * INTER)), (k2, (G_LOCAL, INTER, HID))):
        w = jax.random.normal(key, shape, jnp.bfloat16) / 10
        amax = jnp.max(jnp.abs(w), axis=1, keepdims=True).astype(jnp.float32)
        scale = jnp.where(amax == 0, 1.0, amax / float(jnp.finfo(FP8).max))
        out.append(((w.astype(jnp.float32) / scale).astype(FP8), scale.reshape(shape[0], shape[2])))
    (w1, s1), (w2, s2) = out
    return w1, w2, s1, s2


w1, w2, s1, s2 = jax.jit(jax.shard_map(local, mesh=mesh, in_specs=(P(AXIS),), out_specs=(P(AXIS),) * 4, check_vma=False))(jnp.zeros((EP,), jnp.float32))
for a in (w1, w2, s1, s2): a.block_until_ready()
print("weights ready", w1.shape, w1.dtype, flush=True)


def inputs(tokens, seed):
    @jax.jit
    def build():
        kx, kg = jax.random.split(jax.random.key(seed))
        x = (jax.random.normal(kx, (tokens, HID), jnp.float32) / 10).astype(jnp.bfloat16)
        g = jax.random.normal(kg, (tokens, E), jnp.float32)
        return lax.with_sharding_constraint(x, shard), lax.with_sharding_constraint(g, shard)
    return build()


for cap, t_rank in ((64, 8), (64, 48), (128, 192), (128, 384)):
    x, g = inputs(t_rank * EP, 7)
    try:
        f = jax.jit(lambda x, g, w1, w2, s1, s2, cap=cap: fused_ep_moe_v2(x, w1, w2, s1, s2, g, sharded_plan=True, topk=TOPK, renormalize=True, mesh=mesh, capacity=cap, weight_format=WeightFormat.FP8))
        t = time.perf_counter(); y = f(x, g, w1, w2, s1, s2); y.block_until_ready(); first = time.perf_counter() - t
        ts = []
        for _ in range(8):
            t = time.perf_counter(); f(x, g, w1, w2, s1, s2).block_until_ready(); ts.append(time.perf_counter() - t)
        print(f"OK   fp8 g_local={G_LOCAL} cap={cap:3d} tokens/rank={t_rank:3d}: {min(ts) * 1e3:8.3f} ms/call (median {sorted(ts)[4] * 1e3:8.3f}; first {first:5.1f}s)  x43 = {min(ts) * 43e3:6.1f} ms/step", flush=True)
    except Exception as e:  # noqa: BLE001
        m = " ".join(str(e).split())
        print(f"FAIL fp8 g_local={G_LOCAL} cap={cap} tokens/rank={t_rank}: {type(e).__name__}: {m[:300]}", flush=True)
