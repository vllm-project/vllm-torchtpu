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
"""`TPU_MLA_PREFILL_ROW_BODY_LEVERS`: body levers on the uncapped row-widths body.

`sparse_ragged_paged_attention(prefill_row_body_levers=L)` with `topk_cap=None`
and `decode_row_widths` (the served uncapped DCP prefill path: SparseCore
layout, `is_dcp_mode`, split q with in-kernel q rope, packed rope, kernel-masked
empty rows, live-atom gather, owner swizzle) against `L = ()`:

- bitwise lever sets (tr, zu, pv512, noinf [, pair]) must give the same output
  and lse bit for bit on every written row at the served widths (1152,). With
  a 1280 bucket the lse of a row may move by 1 f32 ulp (out still bitwise):
  the 1280-row softmax sum is reduced in a different order once the body
  changes, as TPU_SPARSE_MLA_PREFILL_ROW_WIDTHS' own 1280 note records;
- "pbf16" (P fed to PV as bf16) and "xqk" (transposed scores, a different
  reduction order) are not guaranteed bit-exact: each is measured against a
  float32 reference and must be no worse than twice the `L = ()` error on the
  output (max and mean |err| over live rows) and within 2x + 1e-5 on the lse.

Cells: served-like DCP2 per-rank live counts (~1024 +- 23 of a 2048 top-k) at
512, 1600 and 4096 tokens (the 1600 cell also puts steps in every width bucket
and the full-width fallback), widths (1152,) and (1152, 1280).

Positive control: the `zu_one_short` fault ("zu" zeroes key kv_len - 1 too)
must change every written row with kv_len > 0 and no row with kv_len == 0.
"""

import importlib.util
import json
import os

import jax
import numpy as np
import pytest

from vllm_torchtpu.kernels.mla.sparse import kernel as sparse_mla

pytestmark = pytest.mark.tpu_test


def _load(rel):
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", rel)
    spec = importlib.util.spec_from_file_location(
        "_prbl_" + os.path.basename(rel)[:-3], path
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


R = _load("kernels/test_mla_prefill_row_widths.py")
P = R.P

_base_cell_maxima = R._cell_maxima


def _cell_maxima(name, rng):
    """Adds the 1600 / 4096-token served-like DCP2 cells to R's cells (this
    private copy of R only)."""
    if name == "dcp2_1600":
        # Steps 0..9 hit every bucket of both width sets and the fallback;
        # the rest keep the served counts.
        head = [1000, 1152, 1153, 1200, 1280, 1281, 1500, 2048, 0, 1100]
        return 1600, 1600, (800, 800), head + [None] * 90
    if name == "dcp2_4096":
        return 4096, 4096, (2048, 2048), None
    return _base_cell_maxima(name, rng)


R._cell_maxima = _cell_maxima

WIDTH_SETS = {"w1152": (1152,), "w1152_1280": (1152, 1280)}
SERVED = "w1152"  # TPU_SPARSE_MLA_PREFILL_ROW_WIDTHS
BASE = sparse_mla.PREFILL_ROW_BODY_DEFAULT  # tr, zu, pv512, noinf
LEVER_SETS = {
    "a": (BASE, True),
    "a_pair": (BASE + ("pair",), True),
    "a_pbf16": (BASE + ("pbf16",), False),
    "a_xqk": (BASE + ("xqk",), False),
}
CELLS = ["dcp2", "dcp2_1600", "dcp2_4096"]


def _call(p, widths, levers, fault=None):
    out, lse = sparse_mla.sparse_ragged_paged_attention(
        p["ql_nope"],
        p["nope"],
        p["rope"],
        p["topk"],
        p["page_table"],
        p["cu_q_lens"],
        p["distribution"],
        sm_scale=R.SM_SCALE,
        k_scale=R.K_SCALE,
        return_lse=True,
        is_dcp_mode=True,
        cache_layout=sparse_mla.SPARSECORE_CACHE_LAYOUT,
        topk_cap=None,
        gather_and_attention_chunk_size=R.CHUNK,
        small_chunk_batch_size=R.SMALL_BATCH,
        small_chunk_tokens=R.SMALL_TOKENS,
        lse_lane_dense=True,
        fused_window_prep=True,  # served flag; inert without a cap
        prologue_fault=fault,
        decode_row_widths=widths,
        dcp_live_rows=True,  # TPU_DCP_MLA_ROW_LIVE_ATOMS
        prefill_row_body_levers=levers,
        q_pe=p["q_raw"],
        q_rope_table=P.rope_table(p["positions"], P._cos_sin_cache()),
        lse_in_kernel=p["decode"],
        packed_rope=True,
        lse_mask_empty=True,
    )
    out, lse = jax.block_until_ready((out[..., : R.NOPE_DIM], lse))
    return P._bits16(out), P._bits32(lse)


def _reference(p, rows):
    """float32 attention of `rows` (kv_len > 0): out [n, H, 512], lse [n, H]."""
    pages_of = p["page_table_np"].reshape(-1, R.PAGES)
    nope_f = p["nope_f"].astype(np.float32)
    rope_f = p["rope_f"].astype(np.float32)
    q_nope = np.asarray(p["ql_nope"], np.float32)
    q_pe = np.asarray(p["q_pe_oracle"], np.float32)
    outs, lses = [], []
    for t in rows:
        idx = p["topk_np"][t]
        idx = idx[idx >= 0]
        pages = pages_of[p["seq_of"][t]]
        page, slot = pages[idx // R.PAGE_SIZE], idx % R.PAGE_SIZE
        k_nope = nope_f[page, slot]
        s = (q_nope[t] @ k_nope.T + q_pe[t] @ rope_f[page, slot].T) * np.float32(
            R.SM_SCALE
        )
        m = s.max(-1, keepdims=True)
        e = np.exp(s - m)
        l_sum = e.sum(-1, keepdims=True)
        outs.append((e @ k_nope) / l_sum)
        lses.append(m[:, 0] + np.log(l_sum[:, 0]))
    return np.stack(outs), np.stack(lses)


def _as_f32(res, rows):
    out = R._bf16_bits_to_f32(res[0][rows]).reshape(len(rows), R.HEADS, -1)
    lse = res[1][rows].view(np.float32).reshape(len(rows), R.HEADS)
    return out, lse


def _errors(res, ref, rows):
    out, lse = _as_f32(res, rows)
    d = np.abs(out - ref[0])
    scale = np.abs(ref[0]).max(-1)  # per head
    return dict(
        out_maxabs=float(d.max()),
        out_meanabs=float(d.mean()),
        out_maxrel=float((d.max(-1) / scale).max()),
        lse_maxabs=float(np.abs(lse - ref[1]).max()),
    )


def _vs(a, b, rows):
    oa, la = _as_f32(a, rows)
    ob, lb = _as_f32(b, rows)
    d = np.abs(oa - ob)
    return dict(
        out_maxabs=float(d.max()),
        out_maxrel=float((d.max(-1) / np.maximum(np.abs(ob).max(-1), 1e-30)).max()),
        lse_maxabs=float(np.abs(la - lb).max()),
    )


def _lse_ulps(a, b):
    """Per-row max |lse ulp distance| (finite, same-sign values)."""
    ia = a[1].view(np.int32).astype(np.int64)
    ib = b[1].view(np.int32).astype(np.int64)
    return np.abs(ia - ib).reshape(ia.shape[0], -1).max(-1)


def _report(rec):
    print("PRBL_RESULT " + json.dumps(rec, sort_keys=True), flush=True)
    out_dir = os.environ.get("CDK_OUTPUT_DIR")
    if out_dir:
        with open(os.path.join(out_dir, "prbl_results.jsonl"), "a") as f:
            f.write(json.dumps(rec, sort_keys=True) + "\n")


@pytest.mark.parametrize("cell", CELLS)
def test_levers_match_plain_body(cell, monkeypatch):
    P._require_tpu()
    monkeypatch.setenv("TPU_SC_GATHER_OWNER_SWIZZLE", "1")
    jax.clear_caches()  # the swizzle is read when the gather is traced
    p = R._problem(cell, "served", 7301 + len(cell) * 7)
    p["q_pe_oracle"] = P.rope_reference(p["q_raw"], p["positions"], P._cos_sin_cache())
    step = R._step(p["n"])
    written = -(-p["real"] // step) * step
    kv = np.asarray(p["kv_lens"])[:written]
    live = kv > 0
    live_rows = np.nonzero(live)[0]
    ref = None
    failures = []
    for wname, widths in WIDTH_SETS.items():
        _, steps, classes = R._step_classes(p, widths)
        fault = _call(p, widths, BASE, fault="zu_one_short")
        base = _call(p, widths, ())
        base2 = _call(p, widths, ())
        fdiff = R._row_diff(fault, base)[:written]
        missed = np.nonzero(live & ~fdiff)[0]
        spurious = np.nonzero(~live & fdiff)[0]
        rec = dict(
            kind="fault",
            cell=cell,
            widths=wname,
            tokens=p["n"],
            step_classes={c: classes.count(c) for c in sorted(set(classes))},
            base_repeat_diff_rows=int(R._row_diff(base2, base)[:written].sum()),
            fault_live_rows=int(live.sum()),
            fault_caught_rows=int((live & fdiff).sum()),
            fault_missed=[(int(t), int(kv[t])) for t in missed[:8]],
            fault_spurious=[(int(t), int(kv[t])) for t in spurious[:8]],
        )
        _report(rec)
        if rec["base_repeat_diff_rows"]:
            failures.append(f"{wname}: levers=() not deterministic")
        if missed.size or spurious.size:
            failures.append(
                f"{wname}: fault missed {missed.size} / spurious {spurious.size}"
            )
        if ref is None:
            ref = _reference(p, live_rows)
        base_err = _errors(base, ref, live_rows)
        for lname, (levers, exact) in LEVER_SETS.items():
            cand = _call(p, widths, levers)
            diff = R._row_diff(cand, base)
            identical = not diff[:written].any()
            out_identical = not (cand[0] != base[0])[:written].any()
            ulps = _lse_ulps(cand, base)[:written]
            err = _errors(cand, ref, live_rows)
            rec = dict(
                kind="levers",
                cell=cell,
                widths=wname,
                levers=lname,
                tokens=p["n"],
                bit_exact_expected=exact,
                identical=identical,
                diff_rows=int(diff[:written].sum()),
                out_identical=out_identical,
                lse_max_ulps=int(ulps.max()),
                diff_detail=R._diff_detail(
                    p, "served", cand, base, diff[:written], step, widths, 4
                ),
                pad_rows_identical=not diff[written:].any(),
                vs_plain=_vs(cand, base, live_rows),
                err_vs_f32=err,
                base_err_vs_f32=base_err,
            )
            _report(rec)
            if (
                exact
                and not identical
                and (wname == SERVED or not out_identical or ulps.max() > 1)
            ):
                failures.append(f"{wname} {lname}: {rec['diff_rows']} rows differ")
            if not exact:
                ok = (
                    err["out_maxabs"] <= 2 * base_err["out_maxabs"]
                    and err["out_meanabs"] <= 2 * base_err["out_meanabs"]
                    and err["lse_maxabs"] <= 2 * base_err["lse_maxabs"] + 1e-5
                )
                if not ok:
                    failures.append(f"{wname} {lname}: {err} vs base {base_err}")
    assert not failures, "; ".join(failures)


def test_rejects_bad_levers():
    p = R._problem("decode16", "served", 5)
    p["q_pe_oracle"] = p["q_pe"]
    for bad in (
        ("tr", "zu", "pv512", "pair", "xqk"),  # alternatives
        ("zu",),  # "zu" needs "pv512"
        ("quad",),
        ("fxskip",),
        ("bogus",),
    ):
        with pytest.raises(ValueError, match="prefill_row_body_levers"):
            _call(p, (1152,), bad)


def test_env_parse():
    from vllm_torchtpu.layers.core import attention_interface as ai

    assert ai._prefill_row_body_levers("") == ()
    assert ai._prefill_row_body_levers("0") == ()
    assert ai._prefill_row_body_levers("1") == BASE
    assert ai._prefill_row_body_levers("tr, zu,pv512,noinf,pbf16") == (
        BASE + ("pbf16",)
    )
