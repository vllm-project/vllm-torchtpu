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
"""`TPU_DCP_MLA_UNCAPPED_PACKED_GATHER`: packed gathered rope, uncapped DCP.

`sparse_ragged_paged_attention(packed_gather=True, uncapped_packed_gather=True)`
with `topk_cap=None` (SparseCore layout, `is_dcp_mode=True`) has the native
gather write each key's 64 rope bytes without the zero tail, eight keys per
row (`packed_out`), and the attention kernel restores the tail in VMEM. It
must return the same output and lse, bit for bit, as the flag off
(`packed_gather=True` alone, which leaves uncapped chunks padded).

The problems are the row-live-atoms cells (`test_mla_dcp_row_live_atoms.py`),
with TPU_DCP_MLA_ROW_LIVE_ATOMS on as served, with and without
TPU_SC_GATHER_OWNER_SWIZZLE, and on the served config with and without the
prefill row body levers (TPU_MLA_PREFILL_ROW_BODY_LEVERS=1).

Positive control: the `packed_rope_group_shift` fault shifts each token's
packed rope rows by one eight-key group, so key k scores with key k + 8's
rope. It must change every written row with kv_len > 0 and no row with
kv_len == 0. The fault only acts on a packed uncapped buffer, so it also
proves the flag-on arm took the packed path; with the flag off the same
fault must change nothing (the off arm never packs).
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
        "_upg_" + os.path.basename(rel)[:-3], path
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


R = _load("kernels/test_mla_prefill_row_widths.py")
P = R.P

WINDOW = 1024
SERVED_WIDTHS = (1152,)  # TPU_SPARSE_MLA_PREFILL_ROW_WIDTHS
FAULT = "packed_rope_group_shift"


def _call(p, config, packed, levers=(), fault=None):
    if config == "served":
        kw = dict(
            q_pe=p["q_raw"],
            q_rope_table=P.rope_table(p["positions"], P._cos_sin_cache()),
            lse_in_kernel=p["decode"],
            packed_rope=True,
            lse_mask_empty=True,
            prefill_row_body_levers=levers,
        )
    else:
        kw = dict(q_pe=p["q_pe"], lse_mask_empty=False)
    if packed:
        kw["uncapped_packed_gather"] = True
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
        decode_row_widths=SERVED_WIDTHS if config == "served" else (),
        dcp_live_rows=True,  # TPU_DCP_MLA_ROW_LIVE_ATOMS, as served
        packed_gather=True,  # TPU_SPARSE_MLA_GATHER_PACKED_ROPE, as served
        **kw,
    )
    out, lse = jax.block_until_ready((out[..., : R.NOPE_DIM], lse))
    return P._bits16(out), P._bits32(lse)


CELLS = [
    ("served", "mix512", "base"),
    ("served", "mix512", "lev"),
    ("served", "dcp2", "base"),
    ("served", "dcp2", "lev"),
    ("served", "full", "base"),
    ("served", "full", "lev"),
    ("served", "ragged1579", "base"),
    ("served", "ragged1579", "lev"),
    ("served", "decode16", "base"),
    ("served", "decode16", "lev"),
    ("served", "decode32", "base"),
    ("served", "decode32", "lev"),
    ("plain", "mix512", "base"),
    ("plain", "le1024", "base"),
]


@pytest.mark.parametrize("swizzle", [False, True], ids=["noswz", "swz"])
@pytest.mark.parametrize(
    "config,cell,body", CELLS, ids=[f"{c}_{n}_{b}" for c, n, b in CELLS]
)
def test_uncapped_packed_gather_bit_identical_and_fault_caught(
    config, cell, body, swizzle, monkeypatch
):
    P._require_tpu()
    monkeypatch.setenv("TPU_SC_GATHER_OWNER_SWIZZLE", "1" if swizzle else "0")
    jax.clear_caches()  # the swizzle is read when the gather is traced
    p = R._problem(cell, config, 5099 + len(cell) * 7 + (config == "plain") + swizzle)
    levers = sparse_mla.PREFILL_ROW_BODY_DEFAULT if body == "lev" else ()
    fault = _call(p, config, True, levers, fault=FAULT)
    off_fault = _call(p, config, False, levers, fault=FAULT)
    ref = _call(p, config, False, levers)
    cand = _call(p, config, True, levers)
    ref2 = _call(p, config, False, levers)
    cand2 = _call(p, config, True, levers)

    step = R._step(p["n"])
    written = -(-p["real"] // step) * step
    kv = np.asarray(p["kv_lens"])[:written]
    diff = R._row_diff(cand, ref)[:written]
    fdiff = R._row_diff(fault, ref)[:written]
    off_fdiff = R._row_diff(off_fault, ref)[:written]
    live = kv > 0
    missed = np.nonzero(live & ~fdiff)[0]
    spurious = np.nonzero(~live & fdiff)[0]
    rec = dict(
        config=config,
        cell=cell,
        body=body,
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
        off_fault_diff_rows=int(off_fdiff.sum()),
    )
    line = "UPG_RESULT " + json.dumps(rec, sort_keys=True)
    print(line, flush=True)
    out_dir = os.environ.get("CDK_OUTPUT_DIR")
    if out_dir:
        with open(os.path.join(out_dir, "upg_results.jsonl"), "a") as f:
            f.write(json.dumps(rec, sort_keys=True) + "\n")
    if cell in ("mix512", "dcp2", "full", "ragged1579"):
        assert rec["second_window_tokens"] > 0
    failures = []
    if diff.any():
        failures.append(f"{int(diff.sum())} rows differ with the flag on")
    if rec["ref_repeat_diff_rows"] or rec["cand_repeat_diff_rows"]:
        failures.append("repeat calls differ")
    if missed.size:
        failures.append(f"fault missed {missed.size} live rows {rec['fault_missed']}")
    if spurious.size:
        failures.append(f"fault moved {spurious.size} empty rows")
    if off_fdiff.any():
        failures.append(f"fault moved {int(off_fdiff.sum())} rows with the flag off")
    assert not failures, "; ".join(failures)


def test_rejects_packed_gather_off_the_supported_paths():
    """packed_gather on a capped chunk without the live-group table still
    raises (the gate in the per-chunk call keeps such chunks padded; this pins
    the chunk-level check)."""
    q = jax.numpy.zeros((16, 8, 640), jax.numpy.bfloat16)
    with pytest.raises(ValueError, match="packed_gather"):
        sparse_mla.sparse_attention_chunk(
            q,
            jax.numpy.zeros((4, 256, 128), jax.numpy.uint32),
            jax.numpy.zeros((4, 64, 128), jax.numpy.uint32),
            jax.numpy.zeros((16,), jax.numpy.int32),
            jax.numpy.zeros((16, 2048), jax.numpy.int32),
            None,
            start_pos=0,
            end_pos=16,
            token_end=jax.numpy.int32(16),
            sm_scale=1.0,
            k_scale=1.0,
            cache_layout=sparse_mla.SPARSECORE_CACHE_LAYOUT,
            topk_cap=1024,
            is_dcp_mode=True,
            packed_gather=True,
        )
