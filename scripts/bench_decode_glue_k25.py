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
"""Microbench (K25): MiniMax M3 decode glue at the served c64 layout, flag
`decode_glue_k25` off vs on, per layer.

Parts (fori chains, slope between `--layers / 4` and `--layers`):
- ``merge``: `msa_dcp_heads.merge_partials` (reduce-scatter path, bf16 RS
  input) over 8 devices as 2 DCP-4 groups: ``out [32, T, 128]`` bf16 and
  ``lse [32, T]`` per rank.
- ``fold``: `msa.fold_index_heads` of ``index_q [T, 2, 128]`` (8 rows per
  request, 64 request slots), one device.
- ``moe``: `fused_moe_gmm.prepare_routed_gmm_inputs` (EP, SparseCore, one-hot
  permute: counting sort + bounded permute) + `bounded_onehot_combine` of the
  permuted rows, T tokens, top-4 of 128 experts, 16 local, hidden 6144.

Each arm is ``name=TOKENS`` (the env value). Every arm's outputs are compared
bit for bit with the first arm's. With `--xprof` each arm's chain is traced
and its TPU:0 device ops summed by name (pod-side). Also per arm: compile
time and process peak RSS.

    PYTHONPATH=src python scripts/bench_decode_glue_k25.py --smoke
"""

import argparse
import functools
import glob
import os
import resource
import statistics
import tempfile
import time

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P
from minimax_knob_env import environ  # noqa: E402  (scripts/)

ENV = "decode_glue_k25"
ROWS, HEADS, D, HIDDEN, EXPERTS, LOCAL, TOPK = 8, 32, 128, 6144, 128, 16, 4


def _parse():
    p = argparse.ArgumentParser()
    p.add_argument("--tokens", default="32,64,96,128")
    p.add_argument("--arms", default="base=,k25=merge+fold")
    p.add_argument("--parts", default="merge,fold,moe")
    p.add_argument("--layers", type=int, default=16)
    p.add_argument("--iters", type=int, default=8)
    p.add_argument("--mns", type=int, default=64)
    p.add_argument("--xprof", default="")
    p.add_argument("--smoke", action="store_true")
    return p.parse_args()


def op_sums(trace_dir, n):
    from vllm_torchtpu.tools import xplane_pb2

    sums = {}
    for path in glob.glob(os.path.join(trace_dir, "**", "*.xplane.pb"), recursive=True):
        space = xplane_pb2.XSpace()
        with open(path, "rb") as f:
            space.ParseFromString(f.read())
        for plane in space.planes:
            if not plane.name.startswith("/device:TPU:0"):
                continue
            for line in plane.lines:
                if line.name != "XLA Ops":
                    continue
                for ev in line.events:
                    raw = plane.event_metadata[ev.metadata_id].name.lstrip("%")
                    name = raw[:120]
                    sums[name] = sums.get(name, 0.0) + ev.duration_ps / 1e6 / n
    return sorted(sums.items(), key=lambda kv: -kv[1])


def chain(fn, n, *xs):
    """`n` dependent calls of ``fn(*(x + link))``: every input depends on
    the previous call, so nothing (metadata included) is hoisted out of the
    loop, as in the served program where each layer's inputs are new."""

    def body(_, c):
        link, acc = c
        y = fn(*(x + link.astype(x.dtype) for x in xs))
        leaves = jax.tree_util.tree_leaves(y)
        v = sum(leaf.reshape(-1)[0].astype(jnp.float32) for leaf in leaves)
        return v * 0, acc + v

    init = (jnp.zeros((), jnp.float32), jnp.zeros((), jnp.float32))
    return jax.lax.fori_loop(0, n, body, init)[1]


def make_parts(T, A, rng):
    """{part: (fn(n) -> chain value, fn() -> outputs for the bitwise check)}."""
    from vllm_torchtpu.kernels.megablox.moe_onehot_bounded import bounded_onehot_combine
    from vllm_torchtpu.layers.core import fused_moe_gmm as fmg
    from vllm_torchtpu.models.minimax_m3.experimental.kernels import msa, msa_dcp_heads

    parts = {}
    devs = jax.devices()
    if "merge" in A.parts and len(devs) >= 8:
        mesh = Mesh(np.array(devs[:8]).reshape(2, 4), ("g", "d"))
        spec = P(("g", "d"))
        sh = NamedSharding(mesh, spec)
        out = rng.standard_normal((8, HEADS, T, D)).astype(np.float32)
        lse = (rng.standard_normal((8, HEADS, T)) * 3 + 5).astype(np.float32)
        dead = rng.uniform(size=(8, 1, T)) < 0.25
        dead[0] = dead[4] = False
        out = np.where(dead[..., None], 0.0, out)
        lse = np.where(dead, -np.inf, lse).astype(np.float32)
        o_d = jax.device_put(jnp.asarray(out, jnp.bfloat16), sh)
        l_d = jax.device_put(jnp.asarray(lse), sh)

        def merge(o, lse_):
            return msa_dcp_heads.merge_partials(
                o, lse_, "d", rs_out_precision=True, interpret=A.smoke
            )

        def sm(f):
            return jax.shard_map(
                f, mesh=mesh, in_specs=(spec, spec), out_specs=spec, check_vma=False
            )

        def m_chain(n):
            g = sm(lambda o, lse_: chain(merge, n, o[0], lse_[0]).reshape(1))
            return jax.jit(g)(o_d, l_d)

        def m_out():
            g = sm(lambda o, lse_: merge(o[0], lse_[0])[None])
            return [jax.jit(g)(o_d, l_d)]

        parts["merge"] = (m_chain, m_out)

    if "fold" in A.parts:
        reqs = max(1, T // ROWS)
        sl = np.zeros(A.mns, np.int32)
        sl[:reqs] = rng.integers(20000, 200000, reqs)
        cu = np.full(A.mns + 1, reqs * ROWS, np.int32)
        cu[: reqs + 1] = np.arange(reqs + 1) * ROWS
        sl, cu = jnp.asarray(sl), jnp.asarray(cu)
        iq = jnp.asarray(rng.standard_normal((T, 2, D)), jnp.bfloat16)

        def fold(q, sl_, cu_):
            return msa.fold_index_heads(q, sl_, cu_)

        parts["fold"] = (
            lambda n: jax.jit(functools.partial(chain, fold, n))(iq, sl, cu),
            lambda: list(jax.jit(fold)(iq, sl, cu)),
        )

    if "moe" in A.parts:
        hid = jnp.asarray(rng.standard_normal((T, HIDDEN)), jnp.bfloat16)
        ids = np.stack([rng.permutation(EXPERTS)[:TOPK] for _ in range(T)])
        ids = jnp.asarray(ids.astype(np.int32))
        w = jnp.asarray(rng.uniform(0.05, 0.5, (T, TOPK)), jnp.bfloat16)
        start = 3 * LOCAL

        def moe(h, ids, w):
            local = ids - start
            valid = (local >= 0) & (local < LOCAL)
            ww = jnp.where(valid, w, 0)
            li = jnp.where(valid, local, -1)
            x, gs, revert, wf, vmask, _, vc = fmg.prepare_routed_gmm_inputs(
                h, li, ww, local_num_experts=LOCAL, topk=TOPK, use_ep=True,
                use_sparse_core=True, onehot_moe_permute_threshold=1 << 20,
                with_valid_count=True,
            )  # fmt: skip
            comb = bounded_onehot_combine(
                x, revert, jnp.where(vmask.reshape(T, TOPK), wf.reshape(T, TOPK), 0), vc
            )
            # The permute writes only the valid prefix of x: mask the rest.
            rows = jnp.arange(x.shape[0])[:, None] < vc[0]
            return comb, jnp.where(rows, x, 0), gs, revert

        # The chain takes the combine only (as the served layer: the other
        # outputs are not materialized for their own sake).
        parts["moe"] = (
            lambda n: jax.jit(functools.partial(chain, lambda *a: moe(*a)[0], n))(
                hid, ids, w
            ),
            lambda: list(jax.jit(moe)(hid, ids, w)),
        )
    return parts


def main():
    A = _parse()
    if A.smoke:
        A.layers, A.iters, A.tokens = 2, 1, "32"
    arms = [tuple(a.split("=", 1)) for a in A.arms.split(",")]
    print(f"devices {len(jax.devices())} arms {arms} parts {A.parts}", flush=True)
    for T in (int(t) for t in A.tokens.split(",")):
        rng = np.random.default_rng(T)
        ref, base_us = {}, {}
        for name, val in arms:
            environ[ENV] = val
            jax.clear_caches()
            try:
                parts = make_parts(T, A, np.random.default_rng(T))
            except Exception as e:  # keep the other arms
                print(f"RES T{T} {name} FAILED setup {type(e).__name__}: {str(e)[:300]}")
                continue
            for part, (run, outs) in parts.items():
                key = f"T{T} {part}"
                try:
                    got = [np.asarray(o) for o in outs()]
                    if part not in ref:
                        ref[part] = got
                    same = all(
                        a.shape == b.shape and a.tobytes() == b.tobytes()
                        for a, b in zip(ref[part], got)
                    )
                    if not same:
                        for i, (a, b) in enumerate(zip(ref[part], got)):
                            if a.shape != b.shape:
                                print(f"DIFF {key} {name} out{i} shape {a.shape} {b.shape}")
                                continue
                            af = a.astype(np.float64).reshape(-1)
                            bf = b.astype(np.float64).reshape(-1)
                            bad = a.reshape(-1).view(np.uint8).reshape(af.size, -1)
                            bad = (bad != b.reshape(-1).view(np.uint8).reshape(af.size, -1)).any(1)
                            if bad.any():
                                d = np.abs(af - bf)[bad]
                                print(f"DIFF {key} {name} out{i} {int(bad.sum())}/{af.size} "
                                      f"max|d| {np.nanmax(d):.3g} max|ref| {np.nanmax(np.abs(af)):.3g} "
                                      f"nan_ref {int(np.isnan(af).sum())} nan_got {int(np.isnan(bf).sum())}",
                                      flush=True)  # fmt: skip
                    t0 = time.perf_counter()
                    jax.block_until_ready(run(A.layers))
                    comp = time.perf_counter() - t0
                    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20

                    def timed(n):
                        jax.block_until_ready(run(n))
                        ts = []
                        for _ in range(A.iters):
                            t0 = time.perf_counter()
                            jax.block_until_ready([run(n) for _ in range(4)])
                            ts.append((time.perf_counter() - t0) / 4)
                        return statistics.median(ts)

                    nlo, nhi = max(1, A.layers // 4), A.layers
                    us = (timed(nhi) - timed(nlo)) / (nhi - nlo) * 1e6
                    base_us.setdefault(part, us)
                    print(f"RES {key:12s} {name:10s} {us:8.2f} us/layer "
                          f"({us - base_us[part]:+.2f}) bitwise {same} "
                          f"first-compile {comp:.1f} s peakRSS {rss:.2f} GiB", flush=True)  # fmt: skip
                    if A.xprof:
                        d = tempfile.mkdtemp(dir=A.xprof)
                        jax.block_until_ready(run(nhi))
                        with jax.profiler.trace(d):
                            jax.block_until_ready(run(nhi))
                        top = op_sums(d, nhi)
                        total = sum(t for _, t in top)
                        print(f"OPS {key} {name}: device {total:.2f} us/layer", flush=True)
                        for n_, t in top[:14]:
                            print(f"OPS   {t:8.2f}  {n_}", flush=True)
                except Exception as e:  # keep the other parts
                    print(f"RES {key:12s} {name:10s} FAILED {type(e).__name__}: {str(e)[:400]}",
                          flush=True)  # fmt: skip


if __name__ == "__main__":
    main()
