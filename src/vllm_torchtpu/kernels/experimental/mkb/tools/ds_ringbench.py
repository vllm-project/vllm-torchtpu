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


if __name__ == "__main__":
    main()
