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
"""TPU check of TPU_MINIMAX_M3_DCP_FUSED_COMMS (B4) on the 8 cores of a
2x2x1 at served decode shapes: TP8 per-rank 3 query heads / 1 KV head, DCP 8
over 4 KV heads (2 replicas), 128-token MSA pages (the XLA write this tool
runs takes 128-slot pages; the attention is page-agnostic), top-16, 8-row
requests, 4-bit caches, T = 8..512 tokens, the served decode envs
(`tests/models/minimax_m3/dcp_fused_comms_spmd.SERVED`).

One DCP decode layer per program, as the op runs it on a DCP-attention
step: the K/V / index-query rows' gather, the write + scoring
(`msa_dcp.msa_write_and_candidates_dcp`), then `attend_and_merge`:

- ``a2a``: rows by the one-shot Pallas gather, the query heads gathered in
  the heads op, candidates by the Pallas gather / exchange, with
  TPU_MINIMAX_M3_DCP_HEADS_MERGE_A2A_MAX_TOKENS=512 and no recursive-halving
  table (the all-to-all merge at every T);
- ``b4``: TPU_MINIMAX_M3_DCP_FUSED_COMMS=1-512 (the pre-rotated query heads,
  e4m3 where `q_gather_fp8`, as served, ride the
  rows' call; the head merge's exchange inside the attention call), handed
  the recursive-halving table (the fused merge dispatches ahead of it);
- ``base``: the served base (recursive-halving bf16 merge at 1-512 rows):
  its difference from ``a2a`` is reported (not bitwise by design).

Checks ``b4`` == ``a2a`` bit for bit: merged attention output, caches (K/V,
index, scales), candidates. Prints the DCP collectives of each path's jaxpr
and the device time of 16 chained layers per program (one jit, a fori
loop). Run: PYTHONPATH=src:. python tools/check_dcp_b4_tpu.py"""

import sys
import time

import jax
import jax.numpy as jnp
import numpy as np
from jax.extend import core as jax_core
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

import os

from tests.models.minimax_m3.dcp_fused_comms_spmd import SERVED
from vllm_torchtpu.models.minimax_m3.kernels import (
    msa_attention_lse,
    msa_dcp,
    msa_dcp_gather,
    msa_dcp_heads,
    msa_fp4,
)

DCP, REPS, HL, D, PAGE, TOPK, ROWS = 8, 2, 3, 128, 128, 16, 8
G = DCP // REPS
TOKENS = (8, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512)
LAYERS = 16
XLA_COLLECTIVES = ("all_gather", "all_to_all", "psum", "psum_scatter", "reduce_scatter",
                   "ppermute")  # fmt: skip
PALLAS_COLLECTIVES = ("minimax_m3_msa_dcp_gather", "minimax_m3_msa_dcp_exchange_selection",
                      "minimax_m3_msa_dcp_merge_rh", "minimax_m3_msa_dcp_merge_direct",
                      "minimax_m3_msa_dcp_owner", "all_gather_small",
                      "reduce_scatter_small")  # fmt: skip
# path: (envs over SERVED, recursive-halving table given)
PATHS = {
    "a2a": ({"TPU_MINIMAX_M3_DCP_HEADS_MERGE_A2A_MAX_TOKENS": "512"}, False),
    "b4": ({"TPU_MINIMAX_M3_DCP_FUSED_COMMS": "1-512"}, True),
    "base": ({}, True),
}

devs = jax.devices()
assert len(devs) == DCP, devs
mesh = Mesh(np.array(devs), ("dcp",))
peers = msa_dcp_gather.chip_peers(devs)
os.environ.update(SERVED)
RH_TABLE = msa_dcp_heads.merge_rh_table(devs, DCP)
assert RH_TABLE is not None, "not the 8 cores of a 2x2x1"
fails = 0


def pin(path):
    os.environ.update(SERVED)
    os.environ.update(PATHS[path][0])
    msa_attention_lse.configure_max_free(60.0, enabled=True, mxu_mask=True)
    jax.clear_caches()


def count_collectives(closed) -> list:
    names = []

    def walk(j):
        for eqn in j.eqns:
            prim = eqn.primitive.name
            if prim == "pallas_call":
                name = str(eqn.params.get("name", ""))
                if any(name.startswith(p) for p in PALLAS_COLLECTIVES):
                    names.append(name.replace("minimax_m3_msa_dcp_", ""))
                continue
            if prim in XLA_COLLECTIVES:
                names.append(prim)
            for sub in jax_core.jaxprs_in_params(eqn.params):
                walk(sub)

    walk(closed.jaxpr)
    return names


def check(label, ok):
    global fails
    fails += not ok
    return f"{label} {'OK' if ok else 'MISMATCH'}"


def step_inputs(num_tokens, rng):
    reqs = num_tokens // ROWS
    max_seqs = max(reqs, 4)
    ctx = rng.integers(2000, 60000, reqs)
    seq = ctx + ROWS
    logical = -(-seq // (PAGE * DCP))
    pages = int(logical.sum()) + 2
    sl = np.zeros(max_seqs, np.int32)
    sl[:reqs] = seq
    cu = np.full(max_seqs + 1, num_tokens, np.int32)
    cu[: reqs + 1] = np.arange(reqs + 1) * ROWS
    blocks = int(logical.max())
    tables = np.zeros((max_seqs, blocks), np.int32)
    perm = rng.permutation(np.arange(1, pages))
    at = 0
    for j in range(reqs):
        tables[j, : logical[j]] = perm[at : at + logical[j]]
        at += logical[j]
    bf = lambda *s: jnp.asarray(rng.standard_normal(s), jnp.bfloat16)  # noqa: E731
    q = bf(num_tokens, DCP * HL, D)  # unrotated; rank r holds heads [3r, 3r + 3)
    k, v, iq = (bf(num_tokens, G, D) for _ in range(3))
    ik = bf(num_tokens, D)
    part = num_tokens // REPS
    # Rank r = h * REPS + j: KV head h's rows of token part j, lane-dense.
    rows = jnp.concatenate(
        [
            jnp.concatenate([k[:, r // REPS], v[:, r // REPS], iq[:, r // REPS]], -1)[
                (r % REPS) * part : (r % REPS + 1) * part
            ]
            for r in range(DCP)
        ]
    )
    nib = lambda w: rng.integers(0, 16, (DCP * pages, PAGE, w)).astype(np.uint8)  # noqa: E731
    kv = msa_fp4.pack_rows(jnp.asarray(nib(2 * G * D)))
    idx_scales = jnp.asarray(rng.uniform(0.05, 0.2, (DCP * pages, D)), jnp.float32)
    idx = msa_fp4.pack_rows(jnp.asarray(nib(D)), scales=idx_scales)
    sc = jnp.asarray(
        rng.uniform(0.05, 0.2, (DCP * pages, msa_fp4.scale_rows(G), PAGE)), jnp.float32
    )
    dist = np.asarray([0, 0, reqs], np.int32)
    meta = tuple(jnp.asarray(x) for x in (sl, tables.reshape(-1), cu, dist))
    return q, rows, ik, kv, idx, sc, meta


def layer(path, num_tokens, rank, q, rows, ik, kv, idx, sc, sl, bt, cu, dist):
    """One DCP decode layer on this rank: (out [T, Hl, D], caches,
    candidates)."""
    part = num_tokens // REPS
    q_all = None
    rh = {"rh_table": RH_TABLE} if PATHS[path][1] else {}
    if path == "b4":
        # As `ops.msa` sends them on the served (pre-rotated) path: rotated,
        # e4m3 where the step gathers its heads so (`q_gather_fp8`).
        wire = msa_fp4.rotate_queries(q)
        if msa_dcp_heads.q_gather_fp8(num_tokens):
            wire = wire.astype(jnp.float8_e4m3fn)
        parts, q_parts = msa_dcp_gather.all_gather_many(
            (rows, wire.transpose(1, 0, 2)), rank[0], axis="dcp", dcp=DCP, peers=peers
        )
        q_all = q_parts.reshape(-1, num_tokens, D).transpose(1, 0, 2)
    else:
        nbytes = DCP * rows.size * rows.dtype.itemsize
        parts = msa_dcp_gather.all_gather(
            rows, rank[0], axis="dcp", dcp=DCP, peers=peers if nbytes >= 524288 else None
        )
    per_head = (
        parts.reshape(G, REPS, part, 3, D).transpose(1, 2, 0, 3, 4).reshape(num_tokens, G, 3, D)
    )
    k, v, iq = (per_head[:, :, i] for i in range(3))
    kv, idx, sc, *_, cand = msa_dcp.msa_write_and_candidates_dcp(
        k, v, iq, ik, kv, idx, sl, bt, cu, dist, topk=TOPK, init_blocks=1,
        local_blocks=1, rank=rank, dcp=DCP, scale_cache=sc,
    )  # fmt: skip
    common = dict(axis="dcp", dcp=DCP, kv_head_replicas=REPS, sm_scale=D**-0.5, topk=TOPK,
                  decode_rows=ROWS, rs_out_precision=True,
                  queries_prerotated=True)  # fmt: skip
    if q_all is not None:
        out = msa_dcp_heads.attend_and_merge(
            rank, q_all, kv, sc, cand, sl, bt, cu, dist, q_gathered=True, **common, **rh
        )
    else:
        out = msa_dcp_heads.attend_and_merge(
            rank, msa_fp4.rotate_queries(q), kv, sc, cand, sl, bt, cu, dist, **common, **rh
        )
    return out, kv, idx, sc, cand


SH, REP, HS = P("dcp"), P(), P(None, "dcp")
IN_SPECS = (SH, HS, SH, REP, SH, SH, SH, REP, REP, REP, REP)
OUT_SPECS = (HS, SH, SH, SH, SH)


def program(path, num_tokens):
    one = jax.shard_map(
        lambda *a: layer(path, num_tokens, *a),
        mesh=mesh, in_specs=IN_SPECS, out_specs=OUT_SPECS, check_vma=False,
    )  # fmt: skip

    def chained(rank, q, rows, ik, kv, idx, sc, *meta):
        def body(_, carry):
            q, kv, idx, sc = carry
            out, kv, idx, sc, _ = one(rank, q, rows, ik, kv, idx, sc, *meta)
            # The next layer's queries wait for this one's output.
            q = q + (out[:1, :1, :1] * 0).astype(q.dtype)
            return q, kv, idx, sc

        return jax.lax.fori_loop(0, LAYERS, body, (q, kv, idx, sc))[0]

    return jax.jit(one), jax.jit(chained)


def bench(f, args, n=5):
    jax.block_until_ready(f(*args))
    t = time.perf_counter()
    for _ in range(n):
        out = f(*args)
    jax.block_until_ready(out)
    return (time.perf_counter() - t) / n / LAYERS * 1e6


put = lambda x, s: jax.device_put(x, NamedSharding(mesh, s))  # noqa: E731
print(f"DCP {DCP} = {G} KV heads x {REPS}; Hl {HL}; page {PAGE}; top-{TOPK}", flush=True)
for t in TOKENS:
    rng = np.random.default_rng(t)
    q, rows, ik, kv, idx, sc, meta = step_inputs(t, rng)
    args = tuple(
        put(x, s)
        for x, s in zip(
            (jnp.arange(DCP, dtype=jnp.int32), q, rows, ik, kv, idx, sc, *meta), IN_SPECS
        )
    )
    res, row = {}, [f"T{t}"]
    for path in ("a2a", "b4", "base"):
        pin(path)
        one, chained = program(path, t)
        names = count_collectives(jax.make_jaxpr(one)(*args))
        res[path] = [np.asarray(x) for x in one(*args)]
        us = bench(chained, args)
        row.append(f"{path}: {len(names)} coll {names} {us:.1f} us/layer")
    same = all(
        np.array_equal(a.view(np.uint8), b.view(np.uint8)) for a, b in zip(res["b4"], res["a2a"])
    )
    row.append(check("b4==a2a(out,caches,cand)", same))
    a, b = res["base"][0].astype(np.float32), res["a2a"][0].astype(np.float32)
    row.append(f"base-vs-a2a max abs {np.abs(a - b).max():.2e} differ {int((a != b).sum())}")
    print(" | ".join(row), flush=True)

print("RESULT", "PASS" if fails == 0 else f"FAIL {fails}", flush=True)
sys.exit(1 if fails else 0)
