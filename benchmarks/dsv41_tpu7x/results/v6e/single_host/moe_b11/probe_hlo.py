"""HLO check: no bitcast-convert of the gathered token rows outside the kernel.

Compiles the split route/compute stages (the engine's path) and the fused
stage for the fp4 form with VLLM_TPU_MOE_FP4_B11=1, at the engine's per-rank
shape, and lists every bitcast-convert / copy / convert in the optimized HLO
whose operand or result is a uint8 or e4m3b11fnuz array of the gathered size.
"""
import os
import re

os.environ["VLLM_TPU_MOE_FP4_B11"] = "1"
import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from vllm_torchtpu.kernels.fused_moe.v2 import AXIS, WeightFormat, fused_ep_moe_v2

EP = len(jax.devices())
HID, INTER, G, TOPK, QB, T_RANK = 5120, 2560, 12, 6, 512, int(os.environ.get("T_RANK", 192))
E = EP * G
mesh = Mesh(np.asarray(jax.devices()[:EP]), axis_names=(AXIS,))
sh = NamedSharding(mesh, P(AXIS))
rng = np.random.default_rng(0)
w1 = jax.device_put(jnp.zeros((E, HID, 2 * INTER), jnp.float4_e2m1fn), sh)
w2 = jax.device_put(jnp.zeros((E, INTER, HID), jnp.float4_e2m1fn), sh)
s1 = jax.device_put(jnp.ones((E, HID // QB, 2 * INTER), jnp.float32), sh)
s2 = jax.device_put(jnp.ones((E, INTER // QB, HID), jnp.float32), sh)
x = jax.device_put(jnp.asarray(rng.standard_normal((EP * T_RANK, HID)) / 10, jnp.bfloat16), sh)
g = jax.device_put(jnp.asarray(rng.standard_normal((EP * T_RANK, E)), jnp.float32), sh)
common = dict(topk=TOPK, renormalize=True, mesh=mesh, capacity=256, weight_format=WeightFormat.FP4,
              rhs_qb=QB, sharded_plan=True, act_fn="silu_and_mul_with_clamp")

q, rw, payload = fused_ep_moe_v2(x, w1, w2, s1, s2, g, stage="route", **common)
print(f"route q: dtype={q.dtype} shape={q.shape}", flush=True)
q_g = jax.device_put(np.concatenate([np.asarray(q)] * EP), sh)

pat = re.compile(r"(bitcast-convert|copy|convert)\(")


def report(tag, f, *args):
    hlo = jax.jit(f).lower(*args).compile().as_text()
    bad = []
    for line in hlo.splitlines():
        s = line.strip()
        if not pat.search(s) or s.startswith(("ROOT tuple", "//")):
            continue
        if ("u8[" in s or "f8e4m3b11fnuz[" in s) and "fused_computation" not in s:
            bad.append(s[:220])
    n_bc = sum(1 for l in hlo.splitlines() if "bitcast-convert(" in l and ("u8[" in l or "f8e4m3b11fnuz[" in l))
    print(f"{tag}: bitcast-convert ops on u8/b11 arrays (incl. inside fusions) = {n_bc}; "
          f"top-level copy/convert/bitcast-convert on u8/b11 = {len(bad)}", flush=True)
    for b in bad:
        print(f"   {b}", flush=True)
    return hlo


h = report("COMPUTE stage (engine path)",
           lambda q_g, rw, payload: fused_ep_moe_v2(x, w1, w2, s1, s2, g, stage="compute",
                                                    routed=(q_g, rw, payload), **common),
           q_g, rw, payload)
report("FUSED stage", lambda x: fused_ep_moe_v2(x, w1, w2, s1, s2, g, **common), x)
report("ROUTE stage", lambda x: fused_ep_moe_v2(x, w1, w2, s1, s2, g, stage="route", **common)[0], x)
# The kernel custom call's token operand type, as seen by XLA.
for line in h.splitlines():
    if "custom-call" in line and "tpu_custom_call" in line and ("u8[" in line or "f8e4m3b11fnuz[" in line):
        m = re.findall(r"(u8\[[0-9,]+\]|f8e4m3b11fnuz\[[0-9,]+\])", line)
        print(f"kernel custom-call u8/b11 operand types: {sorted(set(m))}", flush=True)
