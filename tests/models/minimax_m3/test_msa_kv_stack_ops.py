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
"""The served 4-bit DCP-2 MSA op factory (`ops.msa._get_msa_dcp_fp4_op`) on
layer-stacked caches (TPU_MINIMAX_M3_MK_BACKBONE_KV_STACK): kv / index
``[L, NB, ...]`` stacks (row = layer) and ``[L / 4, NB, ...]`` shared scale
pages (row = layer // 4, the static row0 = 2 * (layer % 4)) plus the layer's
``int32[1]`` operand.

The JAX bodies the factory hands `pallas.jax_op` are captured and run on CPU
(Pallas interpret mode, the attention ops over a 2-device DCP mesh with the
factory's own partition specs): the stacked score / attention ops give the
per-layer ops' outputs bit for bit, write the layer's rows (and its scale
page rows) exactly as the per-layer op, and leave every other row of the
stacks untouched; a wrong layer differs. Served c16 decode (score "cs" +
fused attention, T = 16), a mixed step (score + attend+merge, T = 64), the
c4 fused options (score + fused, T = 16 / 32), the c32 non-split options
(pair: score + fused, T = 32 / 64), both with the served indexer decode env.
The real jax_ops are constructed (stacked score / attention / write ops)
and the whole torch op runs under ``FakeTensorMode`` with the stacks.

Run with XLA_FLAGS=--xla_force_host_platform_device_count=8.
"""

import functools
import types

import numpy as np
import pytest

pytest.importorskip("torch_tpu")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import torch  # noqa: E402
from jax.sharding import Mesh  # noqa: E402

from tests.models.minimax_m3 import dcp_fused_spmd as spmd  # noqa: E402
from vllm_torchtpu.distributed import dcp as dcp_mod  # noqa: E402
from vllm_torchtpu.models.minimax_m3.kernels import (  # noqa: E402
    msa_attention_lse,
    msa_dcp,
    msa_dcp_fused,
    msa_fp4,
)
from vllm_torchtpu.models.minimax_m3.ops import msa as ops  # noqa: E402

PAGE, D, HL, TOPK, DCP = 128, 128, 8, 16, 2
L, SHARE = 8, 4  # two shared scale pages per rank
SCALE = D**-0.5
SERVED = "rows+mt+pk+rp+et+cs"
# c4 (allconc_env c4_j-ee66444a: fused decode <= 32 rows, no "cs": score + fused)
C4_OPT, C4_MAX = "rows+mt+pk+rp+et+rls+one+pv1+g32", 32
# c32 (c32_j-0049019a: pair+rows+mt+rls+one+pv1+g32+ip+pes, <= 256 rows). "pes"
# is not a fused item in this tree (ValueError); "ip" only acts on index-split
# steps, which the stacked ops refuse; "pair" drops "cs" (score + fused).
C32_OPT, C32_MAX = "pair+rows+mt+rls+one+pv1+g32+ip", 256
# The served indexer decode options (all of c4 / c16 / c32).
IDX_ENV = {
    "TPU_MINIMAX_M3_INDEXER_DECODE_OPT": "noclamp+defer+lanes+ds+spread+pages256+even",
    "TPU_MINIMAX_M3_INDEXER_BSL": "st4",
    "TPU_MINIMAX_M3_MSA_DECODE_WORK_LIST_KERNEL": "1",
    "TPU_MINIMAX_M3_MSA_PAGE_CACHE_SORT": "packed",
}


def _configure(monkeypatch, opt, fused_max):
    """A served fused option set; the kernels in interpret mode."""
    monkeypatch.setenv(msa_dcp_fused.FUSED_OPT_ENV, opt)
    monkeypatch.setenv("TPU_MINIMAX_M3_DCP_CANDIDATES_SLOTS", "6")
    monkeypatch.setenv("TPU_MINIMAX_M3_DCP_FUSED_DECODE_MAX_TOKENS", str(fused_max))
    msa_attention_lse.configure_max_free(0.0, enabled=True, mxu_mask=True)
    for mod, name in (
        (msa_dcp, "msa_write_and_candidates_dcp"),
        (msa_dcp, "attend_and_merge"),
        (msa_dcp_fused, "fused_attend_and_merge"),
    ):
        monkeypatch.setattr(
            mod, name, functools.partial(getattr(mod, name), interpret=True)
        )
    # One DCP pair on a 1-D mesh (served: a (TP / DCP lanes, DCP) mesh;
    # interpret mode's remote DMAs need a 1-D mesh, as in the fused tests).
    mesh = Mesh(np.array(jax.devices()[:DCP]), ("dcp",))
    monkeypatch.setattr(dcp_mod, "get_or_create_dcp_mesh", lambda *a: mesh)
    monkeypatch.setattr(
        dcp_mod, "get_dcp_group", lambda: types.SimpleNamespace(world_size=DCP)
    )


@pytest.fixture
def served(monkeypatch):
    """The served c16 decode options; the kernels in interpret mode."""
    _configure(monkeypatch, SERVED, 64)


class _Rec:
    """A `pallas.jax_op` stand-in: keeps the JAX body and the op kwargs."""

    def __init__(self, fn, kw):
        self.fn, self.kw = fn, kw

    def register_fake(self, fake):
        pass


def _bodies(monkeypatch, row0, stacked):
    """The factory's JAX bodies by role (per-layer or stacked op set)."""
    recs: dict[str, _Rec] = {}

    def jax_op(name, fn, **kw):
        recs[name] = _Rec(fn, kw)
        return recs[name]

    monkeypatch.setattr(ops, "pallas", types.SimpleNamespace(jax_op=jax_op))
    stk = {"kv_stack": True, "scale_share": SHARE} if stacked else {}
    ops._get_msa_dcp_fp4_op(SCALE, TOPK, 0, 1, DCP, 2, 8, scale_row0=row0, **stk)

    def one(pred):
        names = [n for n in recs if pred(n)]
        if not names:  # not built under these options
            return None
        (name,) = names
        assert ("_kvs4" in name) == stacked, name
        return recs[name]

    return dict(
        score=one(lambda n: n.startswith("pallas::minimax_m3_msa_dcp_fp4_score_t")),
        score_cs=one(lambda n: "_fp4_score_cs_" in n),
        fused=one(lambda n: n.endswith("_fp41_fused")),
        fused_cs=one(lambda n: n.endswith("_fp41_fused_cs")),
        attend=one(lambda n: "attend_merge" in n and n.endswith("_fp41")),
    )


def _step(ctx, q_lens, rng):
    """``(num_tokens, (seq_lens, block_tables, cu_q_lens), pages)``:
    requests of `q_lens` new rows after `ctx` tokens, 128-entry table rows."""
    reqs, max_seqs = len(ctx), max(len(ctx), 4)
    seq = np.add(ctx, q_lens)
    logical = -(-seq // (PAGE * DCP))
    pages = int(logical.sum()) + 2
    sl = np.zeros(max_seqs, np.int32)
    sl[:reqs] = seq
    num = int(np.sum(q_lens))
    cu = np.full(max_seqs + 1, num, np.int32)
    cu[: reqs + 1] = np.concatenate([[0], np.cumsum(q_lens)])
    tables = np.zeros((max_seqs, 128), np.int32)
    perm = rng.permutation(np.arange(1, pages))
    at = 0
    for j in range(reqs):
        tables[j, : logical[j]] = perm[at : at + logical[j]]
        at += logical[j]
    meta = (jnp.asarray(sl), jnp.asarray(tables.reshape(-1)), jnp.asarray(cu))
    return num, meta, pages


def _case(ctx, q_lens, seed):
    rng = np.random.default_rng(seed)
    num, meta, pages = _step(ctx, q_lens, rng)
    bf = lambda *s: jnp.asarray(rng.standard_normal(s)).astype(jnp.bfloat16)  # noqa: E731
    layers = [spmd.caches(True, pages, rng) for _ in range(L)]  # [layer][rank]
    scale = [
        jnp.asarray(
            rng.uniform(0.05, 0.2, (L // SHARE, pages, msa_fp4.SCALE_ROWS, PAGE)),
            jnp.float32,
        )
        for _ in range(DCP)
    ]
    return dict(
        k=bf(num, 1, D),
        v=bf(num, 1, D),
        iq=bf(num, 1, D),
        ik=bf(num, D),
        q=[bf(HL, num, D) for _ in range(DCP)],  # head-major, this rank's heads
        meta=meta,
        dist=jnp.asarray([0, 0, len(ctx)], jnp.int32),
        kv=[jnp.stack([layers[i][r][0] for i in range(L)]) for r in range(DCP)],
        idx=[jnp.stack([layers[i][r][1] for i in range(L)]) for r in range(DCP)],
        scale=scale,
        had=jnp.asarray(msa_fp4.hadamard(D), jnp.bfloat16),
    )


def _u(x):
    x = np.asarray(x)
    return x.view({1: np.uint8, 2: np.uint16, 4: np.uint32}[x.dtype.itemsize])


def _lay(n):
    return jnp.asarray([n], jnp.int32)


def _score(x, body, layer, stacked, r, lay=None):
    """One rank's score op: per layer (the layer's caches and its shared
    page) or stacked (the stacks and the layer operand)."""
    if stacked:
        caches, extra = (x["kv"][r], x["idx"][r], x["scale"][r]), (_lay(lay),)
    else:
        caches = (x["kv"][r][layer], x["idx"][r][layer], x["scale"][r][layer // SHARE])
        extra = ()
    rank = jnp.asarray([r], jnp.int32)
    return jax.jit(body.fn)(
        x["k"], x["v"], x["iq"], x["ik"], *caches, *x["meta"], x["dist"], rank,
        *extra, x["q"][r],
    )  # fmt: skip


def _attend(x, body, outs, stacked, lay=None):
    """The attention op over the DCP mesh: global operands as torch_tpu
    builds them from each rank's tensors (its partition specs)."""
    specs = body.kw["input_partition_specs"]
    kv_spec = specs[2]
    cat = lambda xs, spec: jnp.concatenate(xs, axis=list(spec).index("dcp"))  # noqa: E731
    args = (
        jnp.arange(DCP, dtype=jnp.int32),
        cat([o[4] for o in outs], specs[1]),  # rotated queries
        cat([o[0] for o in outs], kv_spec),
        cat([o[3] for o in outs], specs[3]),  # candidates / block scores
        *x["meta"],
        cat([o[2] for o in outs], specs[7]),
        x["had"],
    )
    if stacked:
        assert tuple(kv_spec) == (None, "dcp") and tuple(specs[7]) == (None, "dcp")
        assert len(specs) == 10 and tuple(specs[9]) == ()
        args += (_lay(lay),)
    else:
        assert len(specs) == 9
    out = jax.jit(body.fn)(*args)
    return np.asarray(out.astype(jnp.float32))


def _check_chain(monkeypatch, x, layer, score_role, attend_role):
    row0 = 2 * (layer % SHARE)
    off = _bodies(monkeypatch, row0, False)
    on = _bodies(monkeypatch, row0, True)
    want = [_score(x, off[score_role], layer, False, r) for r in range(DCP)]
    got = [_score(x, on[score_role], layer, True, r, layer) for r in range(DCP)]
    for r in range(DCP):
        w, g = want[r], got[r]
        for i in (3, 4):  # candidates / scores, rotated queries
            np.testing.assert_array_equal(_u(g[i]), _u(w[i]), err_msg=f"r{r} out{i}")
        # written caches: the layer's rows as the per-layer op, others untouched
        for i, (stack, row) in enumerate(
            ((x["kv"][r], layer), (x["idx"][r], layer), (x["scale"][r], layer // SHARE))
        ):
            gs, orig = _u(g[i]), _u(stack)
            assert gs.shape == orig.shape
            np.testing.assert_array_equal(gs[row], _u(w[i]), err_msg=f"r{r} cache{i}")
            assert not np.array_equal(gs[row], orig[row]), f"r{r} cache{i} unwritten"
            others = [j for j in range(orig.shape[0]) if j != row]
            np.testing.assert_array_equal(gs[others], orig[others])
    out_w = _attend(x, off[attend_role], want, False)
    assert np.isfinite(out_w).all() and np.abs(out_w).max() > 0
    np.testing.assert_array_equal(_attend(x, on[attend_role], got, True, layer), out_w)
    # negative control: the same stacks read at another layer (in range: a
    # dynamic row past L clamps back to the last one)
    wrong = layer + 1 if layer + 1 < L else layer - 1
    neg = [_score(x, on[score_role], layer, True, r, wrong) for r in range(DCP)]
    assert not np.array_equal(_u(neg[0][3]), _u(want[0][3]))
    assert not np.array_equal(_attend(x, on[attend_role], got, True, wrong), out_w)


@pytest.mark.parametrize("layer", [1, 6])
def test_decode_cs_fused_stacked(served, monkeypatch, layer):
    """Served c16 decode, T = 16 (8 rows x 2 requests): score "cs" + fused."""
    x = _case([900, 40], [8, 8], seed=layer)
    _check_chain(monkeypatch, x, layer, "score_cs", "fused_cs")


def test_mixed_score_attend_stacked(served, monkeypatch):
    """A mixed step, T = 64 (two decode requests + a 48-token chunk): score
    candidates + the attend+merge op."""
    x = _case([900, 40, 200], [8, 8, 48], seed=7)
    _check_chain(monkeypatch, x, 5, "score", "attend")


# ---- the c4 and c32 fused option sets ------------------------------------------


@pytest.fixture
def c4(monkeypatch):
    _configure(monkeypatch, C4_OPT, C4_MAX)


@pytest.fixture
def c32(monkeypatch):
    _configure(monkeypatch, C32_OPT, C32_MAX)


@pytest.mark.parametrize(
    "layer,q_lens", [(1, [8, 8]), (6, [16, 8, 8])], ids=["l1_t16", "l6_t32"]
)
def test_c4_decode_fused_stacked(c4, monkeypatch, layer, q_lens):
    """Served c4 decode (rls+one+pv1+g32 on the c16 items, no cs): score
    candidates + the fused call, T = 16 and T = 32 (the c4 fused max)."""
    ctx = [900, 40, 300][: len(q_lens)]
    x = _case(ctx, q_lens, seed=10 + layer)
    _check_chain(monkeypatch, x, layer, "score", "fused")


@pytest.mark.parametrize(
    "layer,q_lens", [(2, [8, 8, 8, 8]), (7, [24, 16, 8, 16])], ids=["l2_t32", "l7_t64"]
)
def test_c32_decode_pair_fused_stacked(c32, monkeypatch, layer, q_lens):
    """Served c32 decode, non-split (pair+rows+mt+rls+one+pv1+g32+ip; pair
    has no cs, ip is idle off the split path): score + fused, T = 32 / 64."""
    x = _case([900, 40, 300, 1500], q_lens, seed=20 + layer)
    on = _bodies(monkeypatch, 2 * (layer % SHARE), True)
    assert on["score_cs"] is None and on["fused_cs"] is None  # pair: no cs
    _check_chain(monkeypatch, x, layer, "score", "fused")


def test_c32_pes_known(c32):
    """The c32 dash fused option set (with pes) parses in this tree."""
    msa_dcp_fused.fused_opt(C32_OPT + "+pes")


def _split_bodies(monkeypatch, row0, stacked):
    recs = {}

    def jax_op(name, fn, **kw):
        recs[name] = _Rec(fn, kw)
        return recs[name]

    monkeypatch.setattr(ops, "pallas", types.SimpleNamespace(jax_op=jax_op))
    stk = {"kv_stack": True, "scale_share": SHARE} if stacked else {}
    suffix = "t" + ("_kvs4" if stacked else "")
    ops._get_msa_dcp_split_ops(TOPK, 0, 1, DCP, 1, suffix, scale_row0=row0, **stk)
    (name,) = [n for n in recs if "_split_score_" in n]
    return recs[name]


@pytest.mark.parametrize("layer,q", [(1, 8), (6, 8), (6, 16)], ids=["l1_t32", "l6_t32", "l6_t64"])
def test_c32_split_score_stacked(c32, monkeypatch, layer, q):
    """The c32 split index scoring (MSA_INDEX_SPLIT, c32 MIN 1 / MAX 224) on the layer-stacked caches: every lane's
    parts, the rotated q and the written rows equal the per-layer op; the other rows are untouched. T64: 256 folded
    index rows > block_q, so the indexer has its large/small conditional (the stacked candidates run inside it)."""
    for name in ("msa_write_dcp", "split_candidates"):
        monkeypatch.setattr(msa_dcp, name, functools.partial(getattr(msa_dcp, name), interpret=True))
    if q > 8:  # the c32 dash fold / lookup env: the conditional's small branch composes the scores
        monkeypatch.setenv("TPU_MINIMAX_M3_INDEX_FOLD_OPT", "gather+compose+lookup+heads")
        monkeypatch.setenv("TPU_MINIMAX_M3_INDEXER_COL_LOOKUP", "1")
    x = _case([900, 40, 300, 1500], [q] * 4, seed=40 + layer)
    lanes = 4
    rng = np.random.default_rng(7 + layer)
    iq = jnp.asarray(rng.standard_normal((x["k"].shape[0], lanes, D))).astype(jnp.bfloat16)
    row0 = 2 * (layer % SHARE)
    off, on = _split_bodies(monkeypatch, row0, False), _split_bodies(monkeypatch, row0, True)
    for r in range(DCP):
        rank = jnp.asarray([r], jnp.int32)
        for lane in range(lanes):
            ln = jnp.asarray([lane], jnp.int32)
            per = (x["kv"][r][layer], x["idx"][r][layer], x["scale"][r][layer // SHARE])
            w = jax.jit(off.fn)(x["k"], x["v"], iq, x["ik"], *per, *x["meta"], x["dist"], rank, ln, x["q"][r])
            g = jax.jit(on.fn)(x["k"], x["v"], iq, x["ik"], x["kv"][r], x["idx"][r], x["scale"][r], *x["meta"],
                               x["dist"], rank, ln, _lay(layer), x["q"][r])
            for i in (3, 4):
                np.testing.assert_array_equal(_u(g[i]), _u(w[i]), err_msg=f"r{r} lane{lane} out{i}")
            for i, (stack, row) in enumerate(((x["kv"][r], layer), (x["idx"][r], layer),
                                               (x["scale"][r], layer // SHARE))):
                gs, orig = _u(g[i]), _u(stack)
                np.testing.assert_array_equal(gs[row], _u(w[i]), err_msg=f"r{r} lane{lane} cache{i}")
                others = [j for j in range(orig.shape[0]) if j != row]
                np.testing.assert_array_equal(gs[others], orig[others])


@pytest.mark.parametrize("opt", ["c4", "c32"])
def test_served_indexer_env_stacked(monkeypatch, opt):
    """c4 / c32 options with the served indexer decode env on: stacked ==
    per-layer at T = 32."""
    _configure(monkeypatch, *((C4_OPT, C4_MAX) if opt == "c4" else (C32_OPT, C32_MAX)))
    for k, v in IDX_ENV.items():
        monkeypatch.setenv(k, v)
    x = _case([900, 40, 300, 1500], [8, 8, 8, 8], seed=31)
    _check_chain(monkeypatch, x, 3, "score", "fused")


# ---- the real jax_ops and the torch op ---------------------------------------


_KEEP: dict = {}


class _Metadata:
    def __init__(self, seq_lens, block_tables, query_start_loc, distribution):
        self.seq_lens = seq_lens
        self.block_tables = block_tables
        self.query_start_loc = query_start_loc
        self.request_distribution = distribution


@pytest.fixture
def stub_group(monkeypatch):
    monkeypatch.setenv(msa_dcp_fused.FUSED_OPT_ENV, SERVED)
    monkeypatch.setenv("TPU_MINIMAX_M3_DCP_CANDIDATES_SLOTS", "6")
    monkeypatch.setenv("TPU_MINIMAX_M3_DCP_FUSED_DECODE_MAX_TOKENS", "64")
    monkeypatch.setattr(
        dcp_mod, "get_dcp_group", lambda: types.SimpleNamespace(world_size=DCP)
    )


@pytest.mark.parametrize("num_tokens", [16, 72], ids=["fused_cs", "attend_merge"])
def test_torch_op_fake_stacks(stub_group, num_tokens):
    """The stacked torch op (real jax_ops) under FakeTensorMode: the stacks
    in, the stacks written back, the layer's output out; it needs the layer
    operand."""
    from torch._subclasses.fake_tensor import FakeTensorMode

    if "op" not in _KEEP:  # one registration per op name (torch's registry)
        _KEEP["op"] = ops.get_msa_dcp_op(
            SCALE * 1.125, TOPK, 0, 1, DCP, 2, fp4=True, decode_rows=8,
            scale_row0=2, kv_stack=True, scale_share=SHARE,
        )  # fmt: skip
    op = _KEEP["op"]
    pages, seqs, pps = 64, 16, 128
    e = torch.empty
    with FakeTensorMode() as mode:
        kv = e((L, pages, 16, 4, 2 * D), dtype=torch.uint8)
        idx = e((L, pages, 17, 4, D), dtype=torch.uint8)
        sc = e((L // SHARE, pages, msa_fp4.SCALE_ROWS, PAGE), dtype=torch.float32)
        meta = _Metadata(
            e((seqs,), dtype=torch.int32),
            e((seqs * pps,), dtype=torch.int32),
            e((seqs + 1,), dtype=torch.int32),
            e((3,), dtype=torch.int32),
        )
        bf = lambda *s: e(s, dtype=torch.bfloat16)  # noqa: E731
        args = (bf(HL, num_tokens, D), bf(num_tokens, 1, D), bf(num_tokens, 1, D),
                bf(num_tokens, 1, D), bf(num_tokens, D), kv, idx, meta)  # fmt: skip
        kw = dict(
            dcp_rank=e((1,), dtype=torch.int32),
            scale_cache=sc,
            hadamard=bf(D, D),
        )
        out = op(*args, **kw, kv_stack_layer=e((1,), dtype=torch.int32))
        assert out.shape == (num_tokens, HL * D) and out.dtype == torch.bfloat16
        assert kv.shape == (L, pages, 16, 4, 2 * D) and sc.shape[0] == L // SHARE
        with pytest.raises(ValueError, match="kv_stack_layer"):
            op(*args, **kw)
    del mode


def test_stacked_write_ops_construct(stub_group):
    """The index-reuse write ops' stacked variants build (fp4, token- and
    head-major); 8/16-bit and refused paths raise at build time."""
    for hm in (False, True):
        ops._get_msa_dcp_write_op(
            DCP, f"kvstk_w{int(hm)}", True, scale_row0=2, head_major=hm,
            kv_stack=True, scale_share=SHARE,
        )  # fmt: skip
    with pytest.raises(NotImplementedError, match="KV_STACK"):
        ops._get_msa_dcp_write_op(DCP, "kvstk_w8", False, kv_stack=True)
    with pytest.raises(NotImplementedError, match="KV_STACK"):
        ops.get_msa_dcp_op(SCALE, TOPK, 0, 1, DCP, 2, fp4=False, kv_stack=True)

    with pytest.raises(NotImplementedError, match="index reuse"):
        ops.get_msa_dcp_op(
            SCALE, TOPK, 0, 1, DCP, 2, fp4=True, decode_rows=8, index_reuse=True,
            kv_stack=True, scale_share=SHARE,
        )  # fmt: skip


def test_dcp4_stacked_refusals(stub_group, monkeypatch):
    """DCP 4 (2 KV heads a group) takes the stacks (test_msa_kv_stack_dcp4_ops);
    the index split and the folded heads with several KV heads are refused."""
    monkeypatch.setenv("TPU_MINIMAX_M3_MSA_INDEX_SPLIT_MAX_TOKENS", "64")
    with pytest.raises(NotImplementedError, match="index split"):
        ops._get_msa_dcp_fp4_op(
            SCALE, TOPK, 0, 1, 4, 2, 8, kv_stack=True, scale_share=2
        )
    monkeypatch.delenv("TPU_MINIMAX_M3_MSA_INDEX_SPLIT_MAX_TOKENS")
    monkeypatch.setenv("TPU_MINIMAX_M3_DCP_HEADS_FOLD_MAX_TOKENS", "64")
    with pytest.raises(NotImplementedError, match="folded"):
        ops._get_msa_dcp_fp4_op(
            SCALE, TOPK, 0, 1, 4, 2, 8, kv_stack=True, scale_share=2
        )
