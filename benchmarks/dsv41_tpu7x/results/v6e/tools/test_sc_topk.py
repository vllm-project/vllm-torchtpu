"""Exactness of the DSv4.1 SparseCore top-k kernels on this TPU generation, against numpy."""
import os, sys, traceback
import numpy as np, jax, jax.numpy as jnp

from vllm_torchtpu.kernels.deepseek_v4 import sparsecore_topk as v4
from vllm_torchtpu.kernels.deepseek_v41 import sparsecore_topk as v41

print("device:", jax.devices()[0].device_kind, "LANES", v4.LANES, "tile words", v4.SC_TILE_WORDS, flush=True)
rng = np.random.default_rng(0)


def want_sets(scores, lens, k, allowed=None):
    out = []
    for r in range(scores.shape[0]):
        idx = np.arange(lens[r]) if allowed is None else allowed[r]
        idx = idx[idx < lens[r]]
        s = scores[r, idx]
        order = np.argsort(-s, kind="stable")[:k]
        out.append((set(idx[order].tolist()), float(s[order[-1]]) if len(order) else None, len(order)))
    return out


def check(name, got, scores, lens, k, allowed=None):
    bad = 0; first = None
    for r, (wset, thr, cnt) in enumerate(want_sets(scores, lens, k, allowed)):
        g = got[r]; sel = g[g >= 0]
        ok = len(sel) == cnt and len(set(sel.tolist())) == cnt
        if ok and cnt:
            ok = bool(np.all(sel < lens[r])) and float(scores[r, sel].min()) >= thr and (allowed is None or set(sel.tolist()) <= set(allowed[r].tolist()))
            # same multiset of scores as the exact answer (ties may be broken differently)
            ok = ok and np.array_equal(np.sort(scores[r, sel]), np.sort(scores[r, sorted(wset)]))
        if not ok:
            bad += 1
            if first is None:
                first = (r, int(lens[r]), len(sel), cnt, len(set(sel.tolist()) & wset))
    print(f"{'OK  ' if bad == 0 else 'FAIL'} {name}: bad rows {bad}/{scores.shape[0]}" + ("" if bad == 0 else f" first(row,len,got,want,overlap)={first}"), flush=True)


def run(name, fn):
    try:
        fn()
    except Exception as e:  # noqa: BLE001
        m = str(e).replace("\n", " ")
        print(f"ERR  {name}: {type(e).__name__}: {m[:300]}", flush=True)


def t_direct(b, n, k, ragged):
    scores = rng.standard_normal((b, n)).astype(np.float32)
    lens = rng.integers(1, n + 1, size=b).astype(np.int32) if ragged else np.full(b, n, np.int32)
    lens[0] = n; 
    if b > 2: lens[1] = max(1, k // 2); lens[2] = 0
    got = np.asarray(v41.sparsecore_topk(jnp.asarray(scores), k, jnp.asarray(lens)))
    check(f"v41.sparsecore_topk b={b} n={n} k={k} ragged={ragged} p={v4._pick_partition(b, n, k)}", got, scores, lens, k)


def t_cand(b, n, cb, k):
    scores = rng.standard_normal((b, n)).astype(np.float32)
    lens = rng.integers(n // 2, n + 1, size=b).astype(np.int32); lens[0] = n
    nblk = n // 8
    cands = np.stack([rng.permutation(nblk)[:cb] for _ in range(b)]).astype(np.int32)
    cands[:, cb - cb // 4:] = -1          # unused candidate slots
    allowed = [np.sort((c[c >= 0][:, None] * 8 + np.arange(8)[None]).reshape(-1)) for c in cands]
    got = np.asarray(v41.sc_cand_gather_topk(jnp.asarray(scores), jnp.asarray(cands), jnp.asarray(lens), k=k))
    check(f"v41.sc_cand_gather_topk b={b} n={n} cb={cb} k={k}", got, scores, lens, k, allowed)


for b, n, k in [(32, 4096, 512), (64, 32768, 512), (192, 32768, 512), (1024, 32768, 512), (64, 131072, 512), (16, 131072, 512)]:
    for ragged in (False, True):
        run(f"direct {b},{n},{k},{ragged}", lambda: t_direct(b, n, k, ragged))
for b, n, cb, k in [(16, 131072, 2048, 512), (64, 131072, 2048, 512), (192, 131072, 2048, 512)]:
    run(f"cand {b},{n},{cb},{k}", lambda: t_cand(b, n, cb, k))
