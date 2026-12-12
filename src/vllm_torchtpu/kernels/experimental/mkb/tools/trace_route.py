# SPDX-License-Identifier: Apache-2.0
"""Real-routing mb inputs: layer-26 expert hit sets of decode steps from the arm143 c32 routing trace (dec.npz,
17,205 steps; per step / layer the set of experts hit), one step per (T, q) picked at the q-th percentile of the
busiest-rank-minus-mean hit count (native placement, 16 experts / rank) with the median distinct count.

inits(t, key) -> (xa_init, gate_init): token i routes to S[(topk i + k) % |S|], k < topk (every hit expert used);
gate_w = one-hot rows (expert e reads lane e), xa = +8 on the chosen experts' lanes over N(0, 0.3) noise (0.1 on
lanes < 128); every rank's xa partial is x / n so the AR sum is x. With residual 0 and bias 0 the router's top-k
reproduces S exactly (any norm_w near 1). link(case): the chained calls carry xa_link = xa + moe_out * 0 into xa, so
every call routes the same, the whole moe_out stays live and each call depends on the previous one (an unread carry
lets XLA hoist the served path out of the timing loop: measured 10-48 us "served" with a sink carry).
"""
import dataclasses
import jax
import jax.numpy as jnp
import numpy as np

F32 = jnp.float32

TRACE26 = {'16_p50': [3, 11, 15, 18, 23, 24, 35, 41, 44, 47, 53, 54, 55, 56, 58, 61, 68, 70, 71, 72, 77, 78, 84, 87, 91, 94, 98, 100, 102, 106, 124, 127], '16_p90': [0, 1, 3, 6, 10, 11, 12, 15, 20, 23, 25, 28, 30, 35, 36, 42, 53, 54, 56, 63, 75, 76, 77, 80, 82, 84, 86, 87, 90, 91, 94, 96, 99, 117, 120, 123], '32_p50': [0, 6, 9, 10, 14, 15, 18, 19, 20, 21, 22, 23, 24, 30, 35, 40, 41, 43, 45, 53, 54, 55, 56, 57, 58, 59, 66, 67, 68, 70, 72, 77, 80, 81, 82, 84, 85, 86, 87, 91, 94, 99, 101, 106, 110, 112, 114, 116, 117, 123, 125, 126, 127], '32_p90': [3, 12, 18, 20, 21, 23, 26, 29, 31, 33, 35, 36, 40, 41, 43, 45, 46, 49, 54, 55, 56, 58, 65, 70, 71, 72, 75, 77, 82, 84, 86, 87, 88, 91, 92, 93, 94, 96, 98, 99, 100, 103, 104, 106, 107, 108, 111, 112, 114, 120, 123, 126], '48_p50': [0, 3, 6, 9, 10, 11, 14, 15, 18, 20, 21, 23, 25, 26, 30, 32, 34, 35, 36, 38, 40, 41, 42, 43, 45, 46, 49, 51, 53, 55, 56, 58, 59, 60, 61, 63, 64, 68, 70, 71, 75, 76, 77, 78, 80, 82, 83, 84, 88, 91, 92, 94, 96, 98, 99, 100, 103, 104, 106, 111, 114, 116, 117, 120, 123, 124, 125, 126, 127], '48_p90': [0, 3, 6, 9, 10, 14, 15, 18, 19, 20, 21, 22, 23, 26, 30, 33, 34, 36, 38, 41, 42, 43, 45, 46, 47, 49, 52, 53, 55, 56, 57, 58, 60, 61, 62, 63, 64, 66, 71, 75, 77, 80, 82, 83, 84, 85, 86, 87, 88, 90, 92, 94, 95, 96, 99, 101, 103, 104, 106, 107, 110, 113, 117, 119, 120, 122, 123, 126, 127], '64_p50': [0, 1, 3, 5, 6, 7, 9, 10, 11, 14, 15, 18, 20, 21, 22, 23, 24, 26, 28, 30, 31, 32, 33, 35, 40, 41, 42, 43, 45, 49, 51, 52, 53, 54, 55, 56, 57, 59, 64, 66, 70, 71, 72, 73, 75, 76, 77, 79, 81, 82, 84, 86, 88, 90, 91, 92, 93, 94, 96, 98, 99, 100, 101, 102, 103, 104, 106, 107, 110, 111, 112, 114, 115, 117, 120, 122, 123, 124, 126, 127], '64_p90': [0, 1, 10, 12, 14, 15, 16, 18, 19, 20, 23, 24, 26, 29, 30, 31, 32, 33, 35, 36, 40, 41, 42, 43, 45, 52, 53, 54, 55, 56, 57, 58, 62, 63, 68, 70, 71, 72, 75, 76, 77, 79, 80, 81, 82, 84, 85, 86, 87, 88, 90, 92, 93, 94, 95, 96, 98, 99, 100, 101, 103, 105, 106, 109, 110, 111, 114, 115, 116, 117, 118, 119, 120, 122, 123, 124, 125, 126, 127], '96_p50': [0, 1, 2, 3, 5, 6, 9, 10, 11, 14, 15, 18, 19, 20, 21, 23, 24, 26, 29, 30, 31, 32, 33, 34, 35, 37, 40, 41, 43, 44, 45, 46, 49, 52, 53, 54, 55, 56, 58, 59, 60, 61, 64, 66, 68, 70, 71, 73, 75, 76, 77, 78, 79, 80, 82, 83, 84, 85, 86, 87, 88, 90, 91, 92, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 106, 108, 110, 111, 114, 115, 117, 118, 119, 120, 123, 124, 126, 127], '96_p90': [0, 1, 3, 6, 8, 9, 10, 11, 14, 15, 18, 19, 20, 23, 26, 29, 30, 31, 32, 33, 34, 35, 40, 41, 42, 43, 44, 45, 46, 49, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 70, 71, 73, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 96, 97, 98, 99, 100, 103, 104, 107, 108, 110, 112, 116, 117, 118, 119, 120, 123, 124, 125, 126, 127]}


def inits(t, key, topk=4):
    if int(key.split("_")[0]) != t:
        raise ValueError(f"trace {key} at T{t}")
    hit = TRACE26[key]

    def xa_init(k, shape, dtype):  # traced under jit: static numpy mask, jnp noise
        n_all, hh = shape
        sel = np.zeros((t, hh), bool)
        for i in range(t):
            for j in range(topk):
                sel[i, hit[(topk * i + j) % len(hit)]] = True
        sc = np.full((1, hh), 0.3, np.float32)
        sc[0, :128] = 0.1
        x = jnp.where(jnp.asarray(sel), 8.0, jax.random.normal(k, (t, hh), F32) * jnp.asarray(sc))
        return jnp.tile(x / (n_all // t), (n_all // t, 1)).astype(dtype)

    def gate_init(k, shape, dtype):
        del k
        e = shape[0]
        return jnp.zeros(shape, dtype).at[jnp.arange(e), jnp.arange(e)].set(1.0)

    return xa_init, gate_init


def link(case):
    """case with outputs + xa_link (= xa + moe_out * 0, bitwise xa for finite moe_out) carried into xa."""
    fn0 = case.fn

    def fn(o):
        r = dict(fn0(o))
        if "moe_out" in r:
            r["xa_link"] = o["xa"] + (r["moe_out"] * 0).astype(o["xa"].dtype)
        else:  # e.g. (qkv [T, Nq], residual): every output reduced into a 0 scalar (all of it stays live)
            z = sum(jnp.sum(v.astype(F32)) for v in r.values()) * 0
            r["xa_link"] = o["xa"] + z.astype(o["xa"].dtype)
        return r

    return dataclasses.replace(case, fn=fn, outputs=tuple(case.outputs) + ("xa_link",), carry={"xa_link": "xa"})


# T8 (no T8 steps in the c32 trace): one request ~ half of a two-request T16 step's distinct experts. Derived, not
# measured: a seeded half of the T16 p50 hit set (16 of 32 experts).
def _derive_t8():
    import random
    TRACE26["8_p50"] = sorted(random.Random(0).sample(TRACE26["16_p50"], len(TRACE26["16_p50"]) // 2))


_derive_t8()
