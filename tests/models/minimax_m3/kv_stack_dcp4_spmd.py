# SPDX-License-Identifier: Apache-2.0
"""Worker of `test_msa_kv_stack_dcp4_ops.py`: the served 4-bit DCP-4 MSA op
factory (`ops.msa._get_msa_dcp_fp4_op`, 2 KV heads a DCP group, 2 replicas a
head) on layer-stacked caches (TPU_MINIMAX_M3_MK_BACKBONE_KV_STACK) against
the per-layer op set, bit for bit, on a 4-rank DCP mesh of 8 CPU devices
(Pallas interpret mode), under the served c48 / c56 attention env.

    kv_stack_dcp4_spmd.py <c48|c56> <decode|hp> <q_lens> <ctx> <layer>

The JAX bodies the factory hands `pallas.jax_op` are captured (per-layer and
stacked op sets, the same scale row0) and run as torch_tpu runs them: the
per-rank write / score ops on each rank's caches, the head-parallel attention
ops over the DCP mesh with the factory's partition specs.

- decode: score op (writes + packed candidates) + head-parallel op
  (`msa_dcp_heads.attend_and_merge`: a DCP-attention step; the c48
  DCP4_STAGE_MAX_TOKENS stage for T <= 96, counted, else `_dcp_attend`).
- hp: a head-parallel step (K29 "kvhm": head-major write op + indexed op,
  the indexer under the page exchange, decode rows + prefill rounds).
  The token-major write + indexed op pair (T % replicas != 0) is not reached
  at the served buckets (T even).

Checks: the write / score outputs, the layer's written stack rows equal the
per-layer op's caches, every other stack row is untouched, the attention
output is equal (finite, non-zero); a wrong layer differs (negative control).
"""

import functools
import os
import sys
import types

PROFILE, MODE = sys.argv[1], sys.argv[2]
Q_LENS = [int(x) for x in sys.argv[3].split(",")]
CTX = [int(x) for x in sys.argv[4].split(",")]
LAYER = int(sys.argv[5])

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(_HERE)))
sys.path[:0] = [_ROOT, os.path.join(_ROOT, "src")]

from tests.models.minimax_m3.kv_stack_dcp4_env import all_keys, served_env  # noqa: E402

for _k in all_keys():
    os.environ.pop(_k, None)
os.environ.update(served_env(PROFILE))
os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=8"
os.environ["JAX_PLATFORMS"] = "cpu"
if MODE != "decode":
    # A CPU-sized head-parallel prefill config (the served 8:64::1024 rounds
    # take hours in interpret mode); the same kernels.
    os.environ["TPU_MINIMAX_M3_DCP_HP_PREFILL_CONFIG"] = "8:16::64"

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from jax.sharding import Mesh  # noqa: E402

from vllm_torchtpu.distributed import dcp as dcp_mod  # noqa: E402
from vllm_torchtpu.kernels.experimental.mkb import dcp4_stage  # noqa: E402
from vllm_torchtpu.models.minimax_m3.kernels import (  # noqa: E402
    msa_attention_lse,
    msa_dcp,
    msa_dcp_heads,
    msa_fp4,
)
from vllm_torchtpu.models.minimax_m3.ops import msa as ops  # noqa: E402

PAGE, D, HL, G, R, TOPK, DCP, ROWS = 128, 128, 8, 2, 2, 16, 4, 8
L, SHARE = 4, 2  # two shared scale pages a rank (2 layers a page at 2 KV heads)
SCALE = D**-0.5
assert msa_fp4.layers_per_scale_page(G) == SHARE

msa_attention_lse.configure_max_free(0.0, enabled=True, mxu_mask=True)
msa_fp4.ROT_INTERPRET = True  # the K23 "rot" hadamard kernel (head-parallel row counts)
MESH = Mesh(np.array(jax.devices()[:DCP]), (dcp_mod.DCP_AXIS_NAME,))
dcp_mod.get_or_create_dcp_mesh = lambda *a: MESH
dcp_mod.get_dcp_group = lambda: types.SimpleNamespace(world_size=DCP)
for mod, name in (
    (msa_dcp, "msa_write_and_candidates_dcp"),
    (msa_dcp, "msa_write_dcp"),
    (msa_dcp_heads, "attend_and_merge_indexed"),
):
    setattr(mod, name, functools.partial(getattr(mod, name), interpret=True))
_am = {} if MODE == "decode" else {"head_parallel_min_tokens": 8}
msa_dcp_heads.attend_and_merge = functools.partial(
    msa_dcp_heads.attend_and_merge, interpret=True, **_am
)
# The stage's calls (and whether each got the layer).
STAGE_CALLS: list = []
_stage = dcp4_stage.attend_merged


def _counted_stage(*a, **k):
    STAGE_CALLS.append(k.get("layer") is not None)
    return _stage(*a, **k)


dcp4_stage.attend_merged = _counted_stage


class _Rec:
    def __init__(self, fn, kw):
        self.fn, self.kw = fn, kw

    def register_fake(self, fake):
        pass


def bodies(row0, stacked):
    recs: dict = {}

    def jax_op(name, fn, **kw):
        recs[name] = _Rec(fn, kw)
        return recs[name]

    ops.pallas = types.SimpleNamespace(jax_op=jax_op)
    stk = {"kv_stack": True, "scale_share": SHARE} if stacked else {}
    ops._get_msa_dcp_fp4_op(SCALE, TOPK, 1, 1, DCP, R, ROWS, scale_row0=row0, **stk)
    for n in recs:
        assert ("_kvs2" in n) == stacked, n

    def one(pred):
        names = [n for n in recs if pred(n)]
        assert len(names) == 1, (names, sorted(recs))
        return recs[names[0]]

    return dict(
        score=one(lambda n: n.startswith("pallas::minimax_m3_msa_dcp_fp4_score_t")),
        heads=one(lambda n: n.startswith("pallas::minimax_m3_msa_dcp_heads_attend_t")),
        write_hm=one(lambda n: "_reuse_write_hm_" in n),
        write=one(lambda n: n.startswith("pallas::minimax_m3_msa_dcp_fp4_reuse_write_t")),
        indexed_hm=one(lambda n: "_attend_ix_" in n and n.endswith("_hm")),
        indexed=one(lambda n: "_attend_ix_" in n and not n.endswith("_hm")),
    )


def make_case(seed):
    rng = np.random.default_rng(seed)
    reqs = len(Q_LENS)
    max_seqs = max(reqs, 4)
    seq = np.add(CTX, Q_LENS)
    logical = -(-seq // (PAGE * DCP))
    pages = int(logical.sum()) + 2
    num = int(sum(Q_LENS))
    sl = np.zeros(max_seqs, np.int32)
    sl[:reqs] = seq
    cu = np.full(max_seqs + 1, num, np.int32)
    cu[: reqs + 1] = np.concatenate([[0], np.cumsum(Q_LENS)])
    tables = np.zeros((max_seqs, int(logical.max())), np.int32)
    perm = rng.permutation(np.arange(1, pages))
    at = 0
    for j in range(reqs):
        tables[j, : logical[j]] = perm[at : at + logical[j]]
        at += logical[j]
    meta = (jnp.asarray(sl), jnp.asarray(tables.reshape(-1)), jnp.asarray(cu))

    def bf(*s):
        return jnp.asarray(rng.standard_normal(s)).astype(jnp.bfloat16)

    def nib(width):
        return jnp.asarray(rng.integers(0, 16, (pages, PAGE, width)))

    def uni(*shape):
        return np.asarray(rng.uniform(0.05, 0.2, shape), np.float32)

    kv = [jnp.stack([msa_fp4.pack_rows(nib(2 * G * D)) for _ in range(L)]) for _ in range(DCP)]
    idx = [
        jnp.stack(
            [msa_fp4.pack_rows(nib(D), scales=jnp.asarray(uni(pages, PAGE))) for _ in range(L)]
        )
        for _ in range(DCP)
    ]
    scale = [
        jnp.asarray(uni(L // SHARE, pages, msa_fp4.SCALE_ROWS, PAGE)) for _ in range(DCP)
    ]
    return dict(
        num=num,
        k=bf(num, G, D),
        v=bf(num, G, D),
        iq=bf(num, G, D),
        ik=bf(num, D),
        q=[bf(num, HL, D) for _ in range(DCP)],
        meta=meta,
        dist=jnp.asarray([0, 0, reqs], jnp.int32),
        kv=kv,
        idx=idx,
        scale=scale,
    )


def u(x):
    x = np.asarray(x)
    return x.view({1: np.uint8, 2: np.uint16, 4: np.uint32}[x.dtype.itemsize])


def lay(n):
    return jnp.asarray([n], jnp.int32)


def caches(x, r, layer, stacked):
    if stacked:
        return x["kv"][r], x["idx"][r], x["scale"][r]
    return x["kv"][r][layer], x["idx"][r][layer], x["scale"][r][layer // SHARE]


def kvq(x):
    # gather_group_kv_head_major's [G, T, 3 * D] ([k | v | index_q] a row).
    return jnp.concatenate([x["k"], x["v"], x["iq"]], axis=-1).transpose(1, 0, 2)


def per_rank(x, body, layer, stacked, r, at):
    """One rank's write / score op: returns (kv, idx, scale, *rest)."""
    rank = jnp.asarray([r], jnp.int32)
    extra = (lay(at),) if stacked else ()
    c = caches(x, r, layer, stacked)
    if MODE == "decode":
        args = (x["k"], x["v"], x["iq"], x["ik"], *c, *x["meta"], x["dist"], rank)
    else:
        args = (kvq(x), x["ik"], *c, *x["meta"], rank)
    return jax.jit(body.fn)(*args, *extra, x["q"][r])


def attend(x, body, outs, stacked, at):
    """The head-parallel op over the DCP mesh: global operands as torch_tpu
    builds them from each rank's tensors (its partition specs)."""
    specs = body.kw["input_partition_specs"]
    axis = dcp_mod.DCP_AXIS_NAME

    def cat(xs, spec):
        return jnp.concatenate(xs, axis=list(spec).index(axis))

    ranks = jnp.arange(DCP, dtype=jnp.int32)
    q = cat([o[3] if MODE != "decode" else o[4] for o in outs], specs[1])
    kv = cat([o[0] for o in outs], specs[2])
    sc = cat([o[2] for o in outs], specs[3])
    if MODE == "decode":
        args = (ranks, q, kv, sc, cat([o[3] for o in outs], specs[4]), *x["meta"], x["dist"])
    else:
        args = (ranks, q, kv, sc, cat([kvq(x)] * DCP, specs[4]),
                cat([o[1] for o in outs], specs[5]), *x["meta"], x["dist"])  # fmt: skip
    if stacked:
        assert tuple(specs[2]) == (None, axis) and tuple(specs[3]) == (None, axis)
        assert tuple(specs[-1]) == ()
        args += (lay(at),)
    assert len(specs) == len(args), (len(specs), len(args))
    out = jax.jit(body.fn)(*args)
    return np.asarray(out.astype(jnp.float32))


def main():
    x = make_case(100 * LAYER + len(Q_LENS))
    assert x["num"] < 2048 and (MODE == "decode") == (
        x["num"] < 2 * max(len(Q_LENS), 4) * ROWS
    ), "decode: a DCP-attention step; hp: a head-parallel step"
    if MODE == "hp":
        assert x["num"] % R == 0
    row0 = 2 * G * (LAYER % SHARE)
    off, on = bodies(row0, False), bodies(row0, True)
    w_role, a_role = {
        "decode": ("score", "heads"),
        "hp": ("write_hm", "indexed_hm"),
    }[MODE]
    want = [per_rank(x, off[w_role], LAYER, False, r, LAYER) for r in range(DCP)]
    got = [per_rank(x, on[w_role], LAYER, True, r, LAYER) for r in range(DCP)]
    for r in range(DCP):
        w, g = want[r], got[r]
        for i in range(3, len(w)):  # candidates, rotated queries
            assert np.array_equal(u(g[i]), u(w[i])), f"r{r} out{i}"
        for i, (stack, row) in enumerate(
            ((x["kv"][r], LAYER), (x["idx"][r], LAYER), (x["scale"][r], LAYER // SHARE))
        ):
            gs, orig = u(g[i]), u(stack)
            assert gs.shape == orig.shape, (i, gs.shape, orig.shape)
            assert np.array_equal(gs[row], u(w[i])), f"r{r} cache{i} row"
            assert not np.array_equal(gs[row], orig[row]), f"r{r} cache{i} unwritten"
            others = [j for j in range(orig.shape[0]) if j != row]
            assert np.array_equal(gs[others], orig[others]), f"r{r} cache{i} others"
    print("writes OK", MODE, x["num"])
    n0 = len(STAGE_CALLS)
    out_w = attend(x, off[a_role], want, False, LAYER)
    real = int(sum(Q_LENS))
    assert np.isfinite(out_w[:real]).all() and np.abs(out_w).max() > 0
    stage_off = STAGE_CALLS[n0:]
    n1 = len(STAGE_CALLS)
    out_g = attend(x, on[a_role], got, True, LAYER)
    stage_on = STAGE_CALLS[n1:]
    same = (out_g == out_w) | (np.isnan(out_g) & np.isnan(out_w))
    assert same.all(), f"attention differs {int((~same).sum())} of {out_w.size}"
    stage_limit = int(os.environ.get(dcp4_stage.STAGE_ENV, "0") or 0)
    if MODE == "decode" and stage_limit and x["num"] <= stage_limit:
        assert stage_off == [False] and stage_on == [True], (stage_off, stage_on)
    else:
        assert not stage_off and not stage_on, (stage_off, stage_on)
    print("attention OK", MODE, x["num"], "stage", stage_off, stage_on)
    # Negative control: the same stacks at another layer (a different scale
    # page row and kv / index rows).
    wrong = LAYER + 1 if LAYER + 1 < L else LAYER - 1
    neg = [per_rank(x, on[w_role], LAYER, True, r, wrong) for r in range(DCP)]
    if MODE == "decode":
        assert not np.array_equal(u(neg[0][3]), u(want[0][3])), "wrong-layer candidates"
    out_n = attend(x, on[a_role], got, True, wrong)
    assert not np.array_equal(out_n, out_w), "wrong-layer attention"
    print("OK", PROFILE, MODE, x["num"], "layer", LAYER)


if __name__ == "__main__":
    main()
