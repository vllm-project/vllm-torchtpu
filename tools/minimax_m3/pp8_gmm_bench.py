# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""PP 8 prefill stage MoE GMM microbench (one TensorCore, EP 1, 128 experts).

Times gmm_v2 gate_up (fused SwiGLU-OAI), down and gmm_v2_mlp on the PP 8
stage shape (T tokens x top-4 -> 4T expert-sorted rows, H 6144, I 3072,
NVFP4 block-128 weights with bf16 scales, TPU_GMM_FP8_W8A8 buckets) for
each variant: TPU_GMM_V2_W8A8_RHS_CACHE off / on and the prefill tile_m.
Every variant's output SHA-256 is printed next to the baseline's (variants
that must be bitwise: same SHA). Group splits: ``real`` (uniform random
top-4 routing), ``wonly`` (16 rows per expert: the weight pass alone) and
``mxu8`` (all rows on 8 experts: the matmul alone).

Lines: ``PP8GMM {json}`` per measurement and ``PP8GMM_DONE``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
import traceback

H, I, E, TOPK = 6144, 3072, 128, 4

T320, T512 = "320:128/256/320", "512:128/256/384/512"
VARIANTS = {
    # name: (rhs cache, TPU_GMM_V2_PREFILL_TILES, TPU_MOE_NONEP_ROWS)
    "base": (False, T320, "combine"),
    "cache": (True, T320, "combine"),
    "base_t512": (False, T512, "combine"),
    "cache_t512": (True, T512, "combine"),
    "e4m3": (False, T320, "combine+e4m3"),
    "cache_e4m3": (True, T320, "combine+e4m3"),
    "cache_e4m3_t512": (True, T512, "combine+e4m3"),
}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--tokens", default="16384,8192")
    p.add_argument("--variants", default=",".join(VARIANTS))
    p.add_argument("--splits", default="real,wonly,mxu8")
    p.add_argument("--calls", default="gmm1,gmm2,mlp,gmm1_e4m3,routed")
    p.add_argument("--iters", type=int, default=10)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--inner", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args(argv)


def group_sizes(split: str, rows: int, rng) -> "list[int]":
    import numpy as np

    if split == "wonly":
        return [16] * E
    if split == "mxu8":
        g = [0] * E
        for i in range(8):
            g[i * (E // 8)] = rows // 8
        return g
    ids = np.argsort(rng.random((rows // TOPK, E)), axis=1)[:, :TOPK]
    return np.bincount(ids.reshape(-1), minlength=E).astype(np.int32).tolist()


def main(argv=None) -> None:
    args = parse_args(argv)
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax import lax

    from vllm_torchtpu import envs
    from vllm_torchtpu.kernels.megablox import gmm_v2 as G
    from vllm_torchtpu.layers.core import fused_moe_gmm as fmg

    envs.TPU_GMM_FP8_W8A8 = True
    dev = jax.devices()[0]
    print(f"[pp8gmm] device {dev} jax {jax.__version__}", flush=True)
    rng = np.random.default_rng(args.seed)
    f4 = jnp.float4_e2m1fn

    def weights(key, k, n):
        w = jax.random.normal(key, (E, k, n), jnp.float32)
        wb = w.reshape(E, k // 128, 128, n)
        s = jnp.max(jnp.abs(wb), axis=2, keepdims=True) / 6.0
        wq = (wb / s).astype(f4).reshape(E, k, n)
        return wq, s.reshape(E, k // 128, 1, n).astype(jnp.bfloat16)

    def make_w(key):
        k1, k2 = jax.random.split(key)
        w1, s1 = jax.jit(weights, static_argnums=(1, 2))(k1, H, 2 * I)
        w2, s2 = jax.jit(weights, static_argnums=(1, 2))(k2, I, H)
        return w1, s1, w2, s2

    w1, s1, w2, s2 = make_w(jax.random.key(args.seed + 1))
    zero = jnp.zeros((1,), jnp.int32)

    def gmm1(x, gs):
        return G.gmm_v2(
            x, w1, gs, rhs_scale=s1, group_offset=zero, zero_initialize=False,
            fuse_act="swigluoai", maybe_quantize_lhs=False,
        )

    def gmm2(h, gs):
        return G.gmm_v2(
            h, w2, gs, rhs_scale=s2, group_offset=zero, zero_initialize=False,
            preferred_element_type=jnp.bfloat16, maybe_quantize_lhs=False,
        )

    def mlp(x, gs, max_group):
        return G.gmm_v2_mlp(
            x, w1, w2, gs, rhs1_scale=s1, rhs2_scale=s2, group_offset=zero,
            fuse_act="swigluoai", preferred_element_type=jnp.bfloat16,
            maybe_quantize_lhs=False, max_group_size=max_group,
        )

    def gmm1_e4m3(x8, gs, xs):
        return G.gmm_v2(
            x8, w1, gs, rhs_scale=s1, group_offset=zero, zero_initialize=False,
            fuse_act="swigluoai", maybe_quantize_lhs=False, lhs_scale=xs,
        )

    def routed(xt, w, ids):
        return fmg.fused_moe_func(
            xt, w1, w2, s1, s2, None, None, w, ids, zero[0], topk=TOPK,
            activation="swigluoai", use_ep=False, use_sparse_core=True,
            onehot_moe_permute_threshold=fmg.resolve_onehot_permute_threshold(),
            skip_padded_tokens=bool(envs.TPU_MOE_SKIP_PADDED_TOKENS),
        )

    def timed(fn, *a, rows=None):
        inner = args.inner

        def looped(*a):
            outs, prev = [], ()
            for _ in range(inner):
                a, prev = lax.optimization_barrier((a, prev))
                prev = fn(*a)
                outs.append(prev)
            # Every copy's output is returned: a dropped one would be dead
            # code, and XLA would skip that call.
            return tuple(outs)

        f = jax.jit(looped)
        t0 = time.perf_counter()
        out = jax.block_until_ready(f(*a))[-1]
        comp = time.perf_counter() - t0
        for _ in range(args.warmup):
            jax.block_until_ready(f(*a))
        ss = []
        for _ in range(args.iters):
            t0 = time.perf_counter()
            jax.block_until_ready(f(*a))
            ss.append((time.perf_counter() - t0) * 1e3 / inner)
        ss.sort()
        if rows is None:
            rows = int(np.asarray(a[1]).sum())
        host = np.asarray(jax.device_get(out[:rows]).view(jnp.uint16))
        return {
            "ms": round(ss[len(ss) // 2], 4),
            "min_ms": round(ss[0], 4),
            "compile_s": round(comp, 1),
            "sha": hashlib.sha256(host.tobytes()).hexdigest()[:16],
        }

    for t in [int(x) for x in args.tokens.split(",") if x]:
        rows = TOPK * t
        x = jax.random.normal(jax.random.key(args.seed + 2), (rows, H), jnp.float32)
        x = x.astype(jnp.bfloat16)
        x8, xs = jax.jit(G.quantize_rows_fp8)(x)
        xt = jax.random.normal(jax.random.key(args.seed + 3), (t, H), jnp.float32)
        xt = xt.astype(jnp.bfloat16)
        ids = jnp.asarray(
            np.argsort(rng.random((t, E)), axis=1)[:, :TOPK].astype(np.int32)
        )
        tw = jax.random.uniform(jax.random.key(args.seed + 4), (t, TOPK), jnp.float32)
        tw = (tw / tw.sum(-1, keepdims=True)).astype(jnp.bfloat16)
        for split in args.splits.split(","):
            gs_l = group_sizes(split, rows, rng)
            gs = jnp.asarray(gs_l, jnp.int32)
            h = None
            for v in args.variants.split(","):
                cache, tiles, nonep = VARIANTS[v]
                envs.TPU_GMM_V2_W8A8_RHS_CACHE = cache
                fmg._NONEP_ROWS = fmg._nonep_rows_items(nonep)
                os.environ[G._PREFILL_TILES_ENV] = tiles
                G._tile_env.cache_clear()
                jax.clear_caches()
                for call in args.calls.split(","):
                    rec = {"tokens": t, "split": split, "variant": v, "call": call,
                           "max_group": max(gs_l)}
                    try:
                        if call == "gmm1":
                            rec.update(timed(gmm1, x, gs))
                        elif call == "gmm2":
                            if h is None:
                                h = jax.block_until_ready(jax.jit(gmm1)(x, gs))
                            rec.update(timed(gmm2, h, gs))
                        elif call == "gmm1_e4m3":
                            rec.update(timed(gmm1_e4m3, x8, gs, xs))
                        elif call == "routed":
                            if split != "real":
                                continue
                            rec.update(timed(routed, xt, tw, ids, rows=t))
                        else:
                            rec.update(timed(lambda a, g: mlp(a, g, max(gs_l)), x, gs))
                        rec["ok"] = True
                    except Exception as e:  # noqa: BLE001
                        traceback.print_exc()
                        rec.update(ok=False, error=f"{type(e).__name__}: {e}"[:800])
                    print("PP8GMM " + json.dumps(rec), flush=True)
    print("PP8GMM_DONE", flush=True)


if __name__ == "__main__":
    main()
