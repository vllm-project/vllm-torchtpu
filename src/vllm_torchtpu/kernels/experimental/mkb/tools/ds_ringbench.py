# SPDX-License-Identifier: Apache-2.0
"""F1 ring microbench on one TPU core: a weight stream of [tiles, K, tn] bf16 through a VMEM ring of `slots`, with or
without a [rows, K] x tile dot per tile, vs XLA's x @ W. Prints RING {..., us, gbps}."""
import functools
import json
import time

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

F32, BF16 = jnp.float32, jnp.bfloat16


def ring_call(x, w, *, slots, dot, flat):
    tiles, k, tn = w.shape
    rows = x.shape[0]

    def body(x_ref, w_hbm, o_ref, buf, sems):
        def cp(i):
            return pltpu.make_async_copy(w_hbm.at[i], buf.at[i % slots], sems.at[i % slots])
        for i in range(min(slots, tiles)):
            cp(i).start()
        acc = jnp.zeros((rows, tn), F32)
        for i in range(tiles):
            cp(i).wait()
            if dot:
                o_ref[:, pl.ds(i * tn, tn)] = jnp.dot(x_ref[...], buf[i % slots],
                                                      preferred_element_type=F32).astype(BF16)
            else:
                acc = acc + buf[i % slots, :rows, :].astype(F32)
            if i + slots < tiles:
                cp(i + slots).start()
        if not dot:
            o_ref[:, pl.ds(0, tn)] = acc.astype(BF16)

    vm, anyspec = pl.BlockSpec(memory_space=pltpu.VMEM), pl.BlockSpec(memory_space=pl.ANY)
    return pl.pallas_call(
        body, out_shape=jax.ShapeDtypeStruct((rows, tiles * tn), BF16), in_specs=[vm, anyspec], out_specs=vm,
        scratch_shapes=[pltpu.VMEM((slots, k, tn), BF16), pltpu.SemaphoreType.DMA((slots,))],
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=62 << 20), name="ringbench")(x, w)


def bench(f, *args, iters=50):
    f = jax.jit(f)
    jax.block_until_ready(f(*args))
    t0 = time.perf_counter()
    for _ in range(iters):
        out = f(*args)
    jax.block_until_ready(out)
    return (time.perf_counter() - t0) / iters * 1e6


def main():
    # 8 layers' worth so the host dispatch hides: gu-shaped stream K=6144 N=3072 x 8 = 302 MB
    for rows in (16, 32):
        for k, n, tn in ((6144, 3072 * 8, 512), (6144, 3072 * 8, 256), (6144, 3072 * 8, 1024), (1536, 6144 * 8, 1024)):
            tiles = n // tn
            x = jnp.ones((rows, k), BF16)
            w = jax.random.normal(jax.random.PRNGKey(0), (tiles, k, tn), F32).astype(BF16)
            wf = w.transpose(1, 0, 2).reshape(k, n)
            mb = k * n * 2 / 1e6
            us = bench(lambda a, b: jnp.dot(a, b, preferred_element_type=F32).astype(BF16), x, wf)
            print("RING " + json.dumps(dict(rows=rows, k=k, n=n, tn=tn, var="xla", us=round(us, 1),
                                            gbps=round(mb / us * 1e3, 0))), flush=True)
            for slots in (2, 3, 4):
                if slots * k * tn * 2 > 40 << 20:
                    continue
                for dot in (False, True):
                    us = bench(functools.partial(ring_call, slots=slots, dot=dot, flat=False), x, w)
                    print("RING " + json.dumps(dict(rows=rows, k=k, n=n, tn=tn, var=f"s{slots}{'_dot' if dot else '_dma'}",
                                                    us=round(us, 1), gbps=round(mb / us * 1e3, 0))), flush=True)
    print("RING_DONE", flush=True)




# ---- does a weight DMA stream in flight delay the in-kernel TP all-reduce? (8 cores) ----

def ar_dma_call(x, w, *, nar, stream, ar_on=True):
    from vllm_torchtpu.kernels.collectives import tp_all_reduce as flat
    from vllm_torchtpu.kernels.experimental.mkb import stage
    m, h = x.shape
    arp = flat.parts(8, m, h)
    tiles, k, tn = w.shape

    def body(rank_ref, x_ref, w_hbm, o_ref, buf, sems, a_v, b_v):
        cps = [pltpu.make_async_copy(w_hbm.at[i], buf.at[i], sems.at[i]) for i in range(tiles)]
        if stream == "ilv":   # per iteration: one 6 MB tile DMA started, then the AR (or nothing), then wait
            a_v[...] = x_ref[...]
            for j in range(nar):
                c = pltpu.make_async_copy(w_hbm.at[j % tiles], buf.at[j % 2], sems.at[j % 2])
                c.start()
                if ar_on:
                    stage.run(arp.kern, [a_v if j % 2 == 0 else b_v], [b_v if j % 2 == 0 else a_v], arp.scratch,
                              lead=(rank_ref,))
                c.wait()
            o_ref[...] = a_v[...]
            o_ref[:, :128] = a_v[:, :128] + buf[0, :m, :128]
            return
        if stream:
            for c in cps:
                c.start()
        a_v[...] = x_ref[...]
        if ar_on:
            for j in range(nar):
                stage.run(arp.kern, [a_v if j % 2 == 0 else b_v], [b_v if j % 2 == 0 else a_v], arp.scratch,
                          lead=(rank_ref,))
        if stream:
            for c in cps:
                c.wait()
        o_ref[...] = a_v[...]
        if stream:
            o_ref[:, :128] = a_v[:, :128] + buf[0, :m, :128]

    vm, anyspec = pl.BlockSpec(memory_space=pltpu.VMEM), pl.BlockSpec(memory_space=pl.ANY)
    return pl.pallas_call(
        body, out_shape=jax.ShapeDtypeStruct((m, h), BF16),
        grid_spec=pltpu.PrefetchScalarGridSpec(num_scalar_prefetch=1, grid=(1,), in_specs=[vm, anyspec],
                                               out_specs=vm,
                                               scratch_shapes=[pltpu.VMEM((tiles, k, tn), BF16),
                                                               pltpu.SemaphoreType.DMA((tiles,)),
                                                               pltpu.VMEM((m, h), BF16), pltpu.VMEM((m, h), BF16)]),
        compiler_params=pltpu.CompilerParams(collective_id=arp.collective_id if ar_on else None,
                                             vmem_limit_bytes=62 << 20),
        name="ardma")(lax.axis_index("x").astype(jnp.int32).reshape(1), x, w)


def main_ar():
    import numpy as np
    from jax.sharding import Mesh, PartitionSpec as P
    from vllm_torchtpu.kernels.experimental.mkb.tools import mb
    devs = mb._devices(8)
    mesh = Mesh(np.array(devs), ("x",))
    for m in (16, 32):
        x = jnp.ones((8 * m, 6144), BF16)
        # 36 MB stream per rank: 6 tiles of [6144, 512] (gu-like ring depth); h=6144 cols >= x cols
        w = jnp.ones((8 * 6, 6144, 512), BF16)
        for nar, stream, ar_on, var in ((1, False, True, "ar1"), (40, False, True, "ar40"),
                                        (1, True, False, "dma36MB"), (1, True, True, "ar1+dma36MB"),
                                        (40, True, True, "ar40+dma36MB"), (40, "ilv", False, "ilv_dma40x6MB"),
                                        (40, "ilv", True, "ilv_ar40+dma40x6MB"), (120, "ilv", False, "ilv_dma120x6MB"),
                                        (120, "ilv", True, "ilv_ar120+dma120x6MB"), (120, False, True, "ar120")):
            f = jax.shard_map(functools.partial(ar_dma_call, nar=nar, stream=stream, ar_on=ar_on), mesh=mesh,
                              in_specs=(P("x"), P("x")), out_specs=P("x"), check_vma=False)
            us = bench(f, x, w, iters=100)
            print("ARDMA " + json.dumps(dict(m=m, var=var, us=round(us, 1))), flush=True)
    print("RING_DONE", flush=True)


if __name__ == "__main__":
    import os
    main_ar() if os.environ.get("RB", "") == "ar" else main()
