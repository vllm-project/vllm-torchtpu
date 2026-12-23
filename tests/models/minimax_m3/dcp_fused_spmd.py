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
"""Worker of `test_msa_dcp_fused.py` on a 2-device CPU platform: the fused
DCP decode attention call against `msa_dcp.attend_and_merge`, bit for bit.

    dcp_fused_spmd.py <fp8|fp4> <ctx,ctx,...> <padding rows> <control 0|1> [maxfree|shared|close]

``prechange``: also bit for bit the fused call in its order before the
latest scheduling changes (`msa_dcp_fused` test flags).
``shared`` (4-bit): the fused call reads the layer's K/V scales at rows 6 / 7
of a scale page shared with three other layers (whose rows hold other
values; TPU_MINIMAX_M3_KV4_SHARED_SCALES) and must match the unfused call
over the layer's own page. ``close``: within bf16 rounding of the unfused
call, not bit for bit. ``vs=<OPT>``: also bit for bit the fused call with
TPU_MINIMAX_M3_DCP_FUSED_DECODE_OPT=OPT (a new item against the same
options without it, when ``close`` leaves the unfused check loose).
``mutpes``: `_pair_loop` calls its write hook before the store; the "pes"
interpret check must change the output.
``u8`` / ``smem`` / ``pm``: the fused call under test passes
``issue_unroll=8`` / ``table_in_smem=True`` / ``pair_match=True`` (the
whole-step program's knobs; with ``vs=`` the same options without them).

8 verify rows per request over the given contexts, then the padding rows.
"""

import os
import sys

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.models.minimax_m3.kernels import (
    msa_attention_lse,
    msa_dcp,
    msa_dcp_fused,
    msa_fp4,
)

PAGE, D, HL, TOPK, DCP, ROWS = 128, 128, 8, 16, 2, 8
SCALE = D**-0.5
# Keyword arguments of the fused call under test ("u8" / "smem" modes).
_UNDER_TEST: dict = {}


def _fused_under_test(*a, **k):
    return msa_dcp_fused.fused_attend_and_merge(*a, **_UNDER_TEST, **k)


def step(ctx, pad, rng, pps=0):
    """``(num_tokens, num_real, (seq_lens, block_tables, cu_q_lens), pages)``."""
    reqs = len(ctx)
    max_seqs = max(reqs, 4)
    seq = np.add(ctx, ROWS)
    logical = -(-seq // (PAGE * DCP))
    pages = int(logical.sum()) + 2
    num_real = reqs * ROWS
    sl = np.zeros(max_seqs, np.int32)
    sl[:reqs] = seq
    cu = np.full(max_seqs + 1, num_real, np.int32)
    cu[: reqs + 1] = np.arange(reqs + 1) * ROWS
    tables = np.zeros((max_seqs, max(pps, int(logical.max()))), np.int32)
    perm = rng.permutation(np.arange(1, pages))
    at = 0
    for j in range(reqs):
        tables[j, : logical[j]] = perm[at : at + logical[j]]
        at += logical[j]
    meta = (jnp.asarray(sl), jnp.asarray(tables.reshape(-1)), jnp.asarray(cu))
    return num_real + pad, num_real, meta, pages


def caches(fp4, pages, rng):
    """Per-rank random ``(kv, index, scale)`` caches."""
    if not fp4:

        def f8(width):
            x = rng.standard_normal((pages, PAGE // 4, 4, width))
            return jnp.asarray(x).astype(jnp.float8_e4m3fn)

        return [(f8(2 * D), f8(D), None) for _ in range(DCP)]

    def nib(width):
        return jnp.asarray(rng.integers(0, 16, (pages, PAGE, width)))

    def uniform(*shape):
        return jnp.asarray(rng.uniform(0.05, 0.2, shape), jnp.float32)

    return [
        (
            msa_fp4.pack_rows(nib(2 * D)),
            msa_fp4.pack_rows(nib(D), scales=uniform(pages, PAGE)),
            uniform(pages, msa_fp4.scale_rows(1), PAGE),
        )
        for _ in range(DCP)
    ]


def main():
    modes = set(sys.argv[5].split(",")) if len(sys.argv) > 5 else set()
    if "maxfree" in modes:
        # Both calls run the max-free softmax (TPU_MINIMAX_M3_MSA_MAX_FREE).
        msa_attention_lse.configure_max_free(0.0, enabled=True, mxu_mask=True)
    shared = "shared" in modes
    fp4 = sys.argv[1] == "fp4"
    ctx = [int(x) for x in sys.argv[2].split(",")]
    pad, control = int(sys.argv[3]), sys.argv[4] == "1"
    rng = np.random.default_rng(len(ctx) * 7 + pad)
    # "bigtable": 1024 table pages a sequence (a table past one 24-row window);
    # "pps128": served-like block-table rows (a multiple of 128 entries).
    num_tokens, num_real, meta, pages = step(
        ctx, pad, rng, 1024 if "bigtable" in modes else 128 if "pps128" in modes else 0
    )

    def bf16(*shape):
        return jnp.asarray(rng.standard_normal(shape)).astype(jnp.bfloat16)

    q = bf16(num_tokens, 2 * HL, D)
    k, v, iq = (bf16(num_tokens, 1, D) for _ in range(3))
    ik = bf16(num_tokens, D)
    dist = jnp.asarray([0, 0, len(ctx)], jnp.int32)
    kv, scale, cands = [], [], []
    for r, (kv_r, index_r, scale_r) in enumerate(caches(fp4, pages, rng)):
        out = msa_dcp.msa_write_and_candidates_dcp(
            k, v, iq, ik, kv_r, index_r, *meta, dist,
            topk=TOPK, init_blocks=1, local_blocks=1, rank=r, dcp=DCP,
            scale_cache=scale_r, interpret=True,
        )  # fmt: skip
        kv.append(out[0])
        scale.append(out[2] if fp4 else None)
        cands.append(out[-1])
    qh = (msa_fp4.rotate_queries(q) if fp4 else q).transpose(1, 0, 2)  # [2 HL, T, D]
    mesh = Mesh(np.array(jax.devices()[:DCP]), ("dcp",))
    sh, rep = P("dcp"), P()
    extra, extra_specs = (), ()
    if fp4:
        hadamard = jnp.asarray(msa_fp4.hadamard(D), jnp.bfloat16)
        extra, extra_specs = (jnp.concatenate(scale), hadamard), (sh, rep)
    base = (jnp.arange(DCP, dtype=jnp.int32), qh, jnp.concatenate(kv))

    def run(fn, cand, row0=0, selection=None):
        kw = {} if selection is None else {"selection": selection}

        def body(*a):
            if row0:
                a = (*a[:7], msa_fp4.with_row0(a[7], row0), *a[8:])
            return fn(
                *a, axis="dcp", dcp=DCP, sm_scale=SCALE, topk=TOPK, interpret=True,
                **kw,
            )

        two = selection == "return"
        out = jax.shard_map(
            body,
            mesh=mesh,
            in_specs=(sh,) * 4 + (rep,) * 3 + extra_specs,
            out_specs=(sh, sh) if two else sh,
            check_vma=False,
        )(*base, cand, *meta, *extra)
        if two:
            return np.asarray(out[0].astype(jnp.float32)), np.asarray(out[1])
        return np.asarray(out.astype(jnp.float32))

    cand = jnp.concatenate(cands)

    def as_parts(cand):
        """Each rank's candidates as 4 packed lists over disjoint blocks
        (`msa_dcp.split_merge`'s parts, [DCP * 4, T, 2 * topk])."""
        c = np.asarray(cand).reshape(DCP, num_tokens, 2 * TOPK)
        parts = np.empty((DCP, 4, num_tokens, 2 * TOPK), np.float32)
        parts[..., :TOPK], parts[..., TOPK:] = -np.inf, -1
        for p in range(4):
            n = len(range(p, TOPK, 4))
            parts[:, p, :, :n] = c[:, :, p:TOPK:4]
            parts[:, p, :, TOPK : TOPK + n] = c[:, :, TOPK + p :: 4]
        return jnp.asarray(parts.reshape(DCP * 4, num_tokens, 2 * TOPK))

    for m in modes:  # TPU_MINIMAX_M3_DCP_FUSED_DECODE_OPT for the fused calls
        if m.startswith("opt="):
            os.environ[msa_dcp_fused.FUSED_OPT_ENV] = m[4:]
    if "checksems" in modes:  # every DMA semaphore 0 at the fused call's exit
        msa_dcp_fused._CHECK_SEMS = True
    if "reuse" in modes:
        # MSA index reuse (TPU_MINIMAX_M3_DCP_FUSED_DECODE_REUSE): a Full layer
        # returns the merged selection, a Shared layer attends a given one;
        # the fused call matches the unfused one in both, selection included.
        want, want_sel = run(msa_dcp.attend_and_merge, cand, selection="return")
        got, got_sel = run(msa_dcp_fused.fused_attend_and_merge, cand, selection="return")
        assert np.array_equal(want_sel, got_sel), "selection differs"
        assert int((want != got).sum()) == 0, "return: output differs"
        if "parts" in modes:
            # Each rank's candidates as 4 packed lists over disjoint blocks
            # (`msa_dcp.split_merge`'s parts): merged in the fused call.
            got_p, sel_p = run(
                msa_dcp_fused.fused_attend_and_merge, as_parts(cand), selection="return"
            )
            assert np.array_equal(sel_p, got_sel), "parts: selection differs"
            assert int((got_p != got).sum()) == 0, "parts: output differs"
        assert np.isfinite(want).all() and np.abs(want).max() > 0
        sel = jnp.asarray(want_sel)
        # A Shared layer of the next step: other queries over the same selection.
        base = (base[0], base[1][:, ::-1], base[2])
        want_g = run(msa_dcp.attend_and_merge, sel, selection="given")
        got_g = run(msa_dcp_fused.fused_attend_and_merge, sel, selection="given")
        assert int((want_g != got_g).sum()) == 0, "given: output differs"
        assert not np.array_equal(want_g, want), "given: control"
        # Control: a different selection changes the fused given output.
        alt_sel = np.asarray(sel).copy()
        alt_sel[: num_tokens // 2] = -1
        alt = run(msa_dcp_fused.fused_attend_and_merge, jnp.asarray(alt_sel), selection="given")
        assert not np.array_equal(alt, got_g), "given: selection ignored"
        print("OK")
        return
    if "u8" in modes:
        _UNDER_TEST["issue_unroll"] = 8
    if "smem" in modes:
        _UNDER_TEST["table_in_smem"] = True
    if "pm" in modes:
        _UNDER_TEST["pair_match"] = True
    if "unsafe" in modes:  # keep the items pair mode drops (fault repro)
        msa_dcp_fused._ALLOW_UNSAFE_PAIR = True
    want = run(msa_dcp.attend_and_merge, cand)
    for m in modes:  # TPU_MINIMAX_M3_DCP_FUSED_DECODE_OPT for the fused calls
        if m.startswith("opt="):
            os.environ[msa_dcp_fused.FUSED_OPT_ENV] = m[4:]
    if "mutpes" in modes:  # a write hook ahead of its tile's store must show
        msa_attention_lse._MUTATE_PAIR_WRITE = True
        got = run(msa_dcp_fused.fused_attend_and_merge, cand)
        assert int((want != got).sum()) > 0, "mutation not detected"
        print("OK")
        return
    # a wrong half / column / window / pick / tile's key rows must show
    if {"mutes", "mutpk", "mutrp", "mutrk", "mutkr"} & modes:
        msa_dcp_fused._MUTATE_ES = "mutes" in modes
        msa_dcp_fused._MUTATE_PK = "mutpk" in modes
        msa_dcp_fused._MUTATE_RP = "mutrp" in modes
        msa_dcp._MUTATE_RANK = "mutrk" in modes
        msa_dcp_fused._MUTATE_KR = "mutkr" in modes
        got = run(msa_dcp_fused.fused_attend_and_merge, cand, row0=6 if shared else 0)
        if shared:
            got = None  # the shared page is built below; mutate on the plain page only
        else:
            assert int((want != got).sum()) > 0, "mutation not detected"
            print("OK")
            return
    mutate = "mutrows" in modes
    if mutate:  # a wrong page from the table-row ring must show
        from vllm_torchtpu.models.minimax_m3.kernels import page_table as pt

        orig, orig_load = pt.from_word, pt.load
        # `load` (whole-table SMEM path) keeps the right pages; only the
        # row ring's `from_word` calls see the wrong ones.
        pt.load = lambda ref, key: orig(ref, key, ref[pt.word_index(ref, key)])
        pt.from_word = lambda *x: jnp.maximum(orig(*x) - 1, 0)
    if shared:
        own = extra[0]  # [2 * pages, 8, S]: rows 0 / 1 hold this layer's scales
        page = jnp.asarray(rng.uniform(0.5, 3.0, own.shape), jnp.float32)
        page = page.at[:, 6:8].set(own[:, :2])
        extra = (page, extra[1])
        got = run(msa_dcp_fused.fused_attend_and_merge, cand, row0=6)
        if mutate:
            pt.from_word, pt.load = orig, orig_load
        same = np.array_equal(got, run(msa_dcp.attend_and_merge, cand, row0=6))
        if mutate:
            assert not same, "mutation not detected"
            print("OK")
            return
        assert same
    else:
        got = run(_fused_under_test, cand)
    _UNDER_TEST.clear()
    for m in modes:
        if m.startswith("vs="):
            opt = os.environ.get(msa_dcp_fused.FUSED_OPT_ENV, "")
            os.environ[msa_dcp_fused.FUSED_OPT_ENV] = m[3:]
            ref = run(msa_dcp_fused.fused_attend_and_merge, cand, row0=6 if shared else 0)
            os.environ[msa_dcp_fused.FUSED_OPT_ENV] = opt
            assert np.array_equal(ref, got), f"{m}: output differs"
            assert m[3:] != opt or {"u8", "smem", "pm"} & modes, "vs: the same options"
    if "prechange" in modes:
        # The fused call in its earlier order (the first page copies in the
        # attention body, after the query wait): the same bits, with any OPT
        # (pv1 / g32 included).
        # and the LSE merge waiting for every tile's partials at once.
        late = msa_dcp_fused._LATE_TILES
        msa_dcp_fused._EARLY_FIRST_COPIES = False
        msa_dcp_fused._LATE_TILES = 1 << 20
        pre = run(msa_dcp_fused.fused_attend_and_merge, cand, row0=6 if shared else 0)
        msa_dcp_fused._EARLY_FIRST_COPIES = True
        msa_dcp_fused._LATE_TILES = late
        assert np.array_equal(pre, got), "prechange: output differs"
    if "parts" in modes:
        # A non-reuse step's index-split lists merged in the fused call
        # (fused_opt "ip"): the same output as the call over the merged
        # candidates, bit for bit.
        got_p = run(
            msa_dcp_fused.fused_attend_and_merge, as_parts(cand), row0=6 if shared else 0
        )
        assert int((got_p != got).sum()) == 0, "parts: output differs"
        assert msa_dcp_fused.takes_parts(num_tokens, "ip+" + os.environ.get(
            msa_dcp_fused.FUSED_OPT_ENV, ""))
    rows = np.arange(DCP * num_tokens) % num_tokens
    assert np.isfinite(want).all(), "non-finite"
    assert np.abs(want[rows < num_real]).max() > 0, "all-zero output"
    if "close" in modes:  # f32 rounding apart (fused_opt "g32"): within bf16 rounding
        real = rows < num_real
        err = np.abs(want - got)[real].max() / np.abs(want[real]).max()
        assert err < 4e-3, f"relative error {err}"
        assert not got[~real].any(), "padding rows"
        got = want
    differ = int((want != got).sum())
    assert differ == 0, f"differ {differ} of {want.size}"
    assert not got[rows >= num_real].any(), "padding rows"
    if control:
        # Rank 1 drops its candidates: the merged selection (so the output)
        # changes, and the fused call still matches the unfused one.
        c = np.asarray(cand).copy()
        c[num_tokens:, :TOPK] = -np.inf
        c[num_tokens:, TOPK:] = -1
        alt = run(msa_dcp_fused.fused_attend_and_merge, jnp.asarray(c))
        assert not np.array_equal(alt, got), "control"
        assert np.array_equal(alt, run(msa_dcp.attend_and_merge, jnp.asarray(c)))
    print("OK")


if __name__ == "__main__":
    main()
