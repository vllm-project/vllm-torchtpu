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
"""`TPU_DCP_MLA_ROW_LIVE_ATOMS`: per-token live atoms on the uncapped DCP path.

`sparse_ragged_paged_attention(dcp_live_rows=True)` with `topk_cap=None`
(SparseCore layout, `is_dcp_mode=True`) hands the native gather
ceil(kv_len / 64) live atoms per token, so a 1024-slot window holding a few
live entries gathers only those atoms. It must return the same output and
lse, bit for bit, as `dcp_live_rows=False`: the slots it leaves unwritten are
at or past kv_len, which the kernel zeroes and masks.

Per-token kv_lens are ragged and put many tokens into the second window
(kv_len in (1024, 2048]): every edge of the row-width test (1025, 1088, ...),
served-like DCP2 counts (~1024 +- 23), a ragged 1579-token tail and decode
buckets. Runs with and without TPU_SC_GATHER_OWNER_SWIZZLE.

Positive control: the `row_live_atoms_under` fault gathers one atom fewer
per token, so slot kv_len - 1 (always in the dropped atom) is left unwritten
and read as a live key. It must change every written row with kv_len > 0
(the lse is f32, so one wrong key moves it) and no row with kv_len == 0. It
runs first on each problem, so no earlier call has gathered that problem's
rows into a buffer the fault arm could inherit as correct stale data.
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
        "_rla_" + os.path.basename(rel)[:-3], path
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


R = _load("kernels/test_mla_prefill_row_widths.py")
P = R.P

ATOM = 64
WINDOW = 1024  # dcp_gather_atoms (16) * 64 slots
SERVED_WIDTHS = (1152,)  # TPU_SPARSE_MLA_PREFILL_ROW_WIDTHS


def _call(p, config, live_rows, fault=None, widths=SERVED_WIDTHS):
    if config == "served":
        kw = dict(
            q_pe=p["q_raw"],
            q_rope_table=P.rope_table(p["positions"], P._cos_sin_cache()),
            lse_in_kernel=p["decode"],
            packed_rope=True,
            lse_mask_empty=True,
        )
    else:
        kw = dict(q_pe=p["q_pe"], lse_mask_empty=False)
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
        decode_row_widths=widths if config == "served" else (),
        dcp_live_rows=live_rows,
        **kw,
    )
    out, lse = jax.block_until_ready((out[..., : R.NOPE_DIM], lse))
    return P._bits16(out), P._bits32(lse)


def _modelled_atoms(kv_lens, real):
    """Gather atoms per call without / with live rows (window skip as today)."""
    kv = np.asarray(kv_lens[:real], np.int64)
    windows = -(-kv // WINDOW)  # live 1024-slot windows per token
    return int(windows.sum() * (WINDOW // ATOM)), int((-(-kv // ATOM)).sum())


CELLS = [
    ("served", "mix512"),
    ("served", "dcp2"),
    ("served", "full"),
    ("served", "ragged1579"),
    ("served", "decode16"),
    ("served", "decode32"),
    ("plain", "mix512"),
    ("plain", "le1024"),
]


@pytest.mark.parametrize("swizzle", [False, True], ids=["noswz", "swz"])
@pytest.mark.parametrize("config,cell", CELLS, ids=[f"{c}_{n}" for c, n in CELLS])
def test_live_rows_bit_identical_and_fault_caught(config, cell, swizzle, monkeypatch):
    P._require_tpu()
    monkeypatch.setenv("TPU_SC_GATHER_OWNER_SWIZZLE", "1" if swizzle else "0")
    jax.clear_caches()  # the swizzle is read when the gather is traced
    p = R._problem(cell, config, 4099 + len(cell) * 7 + (config == "plain") + swizzle)
    if "q_pe_oracle" not in p:
        p["q_pe_oracle"] = (
            P.rope_reference(p["q_raw"], p["positions"], P._cos_sin_cache())
            if config == "served"
            else p["q_pe"]
        )
    # Fault first: nothing has gathered this problem's rows yet.
    fault = _call(p, config, True, fault="row_live_atoms_under")
    ref = _call(p, config, False)
    cand = _call(p, config, True)
    ref2 = _call(p, config, False)
    cand2 = _call(p, config, True)

    step = R._step(p["n"])
    written = -(-p["real"] // step) * step
    kv = np.asarray(p["kv_lens"])[:written]
    diff = R._row_diff(cand, ref)[:written]
    fdiff = R._row_diff(fault, ref)[:written]
    live = kv > 0
    missed = np.nonzero(live & ~fdiff)[0]
    spurious = np.nonzero(~live & fdiff)[0]
    atoms_off, atoms_on = _modelled_atoms(p["kv_lens"], p["real"])
    rec = dict(
        config=config,
        cell=cell,
        swizzle=swizzle,
        tokens=p["n"],
        real=p["real"],
        second_window_tokens=int((kv > WINDOW).sum()),
        identical=not diff.any(),
        diff_rows=int(diff.sum()),
        ref_repeat_diff_rows=int(R._row_diff(ref2, ref)[:written].sum()),
        cand_repeat_diff_rows=int(R._row_diff(cand2, cand)[:written].sum()),
        diff_detail=R._diff_detail(p, config, cand, ref, diff, step, SERVED_WIDTHS),
        fault_live_rows=int(live.sum()),
        fault_caught_rows=int((live & fdiff).sum()),
        fault_missed=[(int(t), int(kv[t])) for t in missed[:8]],
        fault_spurious=[(int(t), int(kv[t])) for t in spurious[:8]],
        modelled_atoms_off=atoms_off,
        modelled_atoms_on=atoms_on,
    )
    line = "RLA_RESULT " + json.dumps(rec, sort_keys=True)
    print(line, flush=True)
    out_dir = os.environ.get("CDK_OUTPUT_DIR")
    if out_dir:
        with open(os.path.join(out_dir, "rla_results.jsonl"), "a") as f:
            f.write(json.dumps(rec, sort_keys=True) + "\n")
    # The cells must exercise the case this flag exists for.
    if cell in ("mix512", "dcp2", "full", "ragged1579"):
        assert rec["second_window_tokens"] > 0
    failures = []
    if diff.any():
        failures.append(f"{int(diff.sum())} rows differ with live rows on")
    if missed.size:
        failures.append(f"fault missed {missed.size} live rows {rec['fault_missed']}")
    if spurious.size:
        failures.append(f"fault moved {spurious.size} empty rows")
    assert not failures, "; ".join(failures)
