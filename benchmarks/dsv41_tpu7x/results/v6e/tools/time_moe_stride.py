"""v6e, 8 chips: time the real fused EP MoE kernel at DeepSeek-V4.1 expert shapes.

12 local experts per rank (as on the 32-rank decode engine) and the same tokens-per-expert as there.
Usage: time_moe_kernel.py [f32]   (f32 = the original float32 fp4 rebuild, for A/B)
"""
import sys, time
import numpy as np, jax, jax.numpy as jnp
from jax import lax
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
from jax.experimental.pallas import tpu as pltpu
from vllm_torchtpu.kernels.fused_moe.v2 import AXIS, WeightFormat, fused_ep_moe_v2, kernel

if len(sys.argv) > 1 and sys.argv[1] == "f32":
    def _f32(words, native):
        t = pltpu.bitcast(words, jnp.int4).astype(jnp.float32)
        k = jnp.where(t < 0, t + 8.0, t)
        mag = 0.5 * (k + jnp.maximum(k - 4.0, 0.0)) + jnp.maximum(k - 6.0, 0.0)
        return jnp.where(t < 0, -mag, mag).astype(kernel.FP8)
    kernel._widen_fp4 = _f32
VARIANT = sys.argv[1] if len(sys.argv) > 1 else "i16"
HID, INTER, EP, G_LOCAL, TOPK, QB = 5120, 2048, 8, 12, 6, 512
E = EP * G_LOCAL
mesh = Mesh(np.asarray(jax.devices()[:EP]), axis_names=(AXIS,)); shard = NamedSharding(mesh, P(AXIS))
print(f"device: {jax.devices()[0].device_kind} variant={VARIANT} hidden={HID} inter={INTER} experts={E} ({G_LOCAL}/rank) topk={TOPK} chunk={kernel.FP4_OUTPUT_CHUNK}", flush=True)


@jax.jit
def make_w(key):
    def one(k, shape):
        w = jax.random.randint(k, shape, 0, 16, jnp.int32).astype(jnp.uint4)
        return lax.with_sharding_constraint(lax.bitcast_convert_type(w, jnp.float4_e2m1fn), shard)
    k1, k2, k3, k4 = jax.random.split(key, 4)
    w1 = one(k1, (E, HID, 2 * INTER)); w2 = one(k2, (E, INTER, HID))
    s1 = lax.with_sharding_constraint(jax.random.uniform(k3, (E, HID // QB, 2 * INTER), jnp.float32, 0.01, 0.02), shard)
    s2 = lax.with_sharding_constraint(jax.random.uniform(k4, (E, INTER // QB, HID), jnp.float32, 0.01, 0.02), shard)
    return w1, w2, s1, s2


w1, w2, s1, s2 = make_w(jax.random.key(0))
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


import os
INTER = int(os.environ.get("INTER", INTER))
for cap, t_rank, stride in ((256, 384, None), (256, 768, None), (128, 768, None), (256, 192, None)):
    x, g = inputs(t_rank * EP, 7)
    try:
        kw = {} if stride is None else {"ragged_stride": stride}
        if os.environ.get("COALESCE"): kw["coalesce_peer_push"] = True
        f = jax.jit(lambda x, g, w1, w2, s1, s2, cap=cap, kw=kw: fused_ep_moe_v2(x, w1, w2, s1, s2, g, sharded_plan=True, topk=TOPK, renormalize=True, mesh=mesh, capacity=cap, weight_format=WeightFormat.FP4, rhs_qb=QB, **kw))
        t = time.perf_counter(); y = f(x, g, w1, w2, s1, s2); y.block_until_ready(); first = time.perf_counter() - t
        ts = []
        for _ in range(8):
            t = time.perf_counter(); f(x, g, w1, w2, s1, s2).block_until_ready(); ts.append(time.perf_counter() - t)
        print(f"OK   cap={cap:3d} tokens/rank={t_rank:3d} ragged_stride={stride} coalesce={os.environ.get("COALESCE","")} vmem_push={os.environ.get("VLLM_TPU_MOE_PUSH_FROM_VMEM","auto")}: {min(ts) * 1e3:8.3f} ms/call (median {sorted(ts)[4] * 1e3:8.3f}; first {first:5.1f}s)", flush=True)
    except Exception as e:  # noqa: BLE001
        m = " ".join(str(e).split())
        print(f"FAIL cap={cap} tokens/rank={t_rank} stride={stride}: {type(e).__name__}: {m[:260]}", flush=True)
