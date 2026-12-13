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
"""`TPU_SPARSE_MLA_PREFILL_ROW_WIDTHS`: row widths on the uncapped path.

`sparse_ragged_paged_attention(decode_row_widths=...)` with `topk_cap=None`
(the DCP uncapped path, SparseCore layout, `is_dcp_mode=True`) must return
the same output and lse, bit for bit, as `decode_row_widths=()`: rows past a
token's kv_len are zeroed and masked either way. Per-token kv_lens are chosen
so 16-token grid steps land in every width bucket, the full-width fallback,
all-<=1024 and empty batches, plus a 1579-real-token ragged tail.

Two call shapes: "served" (the GLM-5.2 DCP2 env: split q with in-kernel q
rope, packed rope cache, kernel-masked empty rows, 256-token chunks, small
chunks of 4 up to 32 tokens) and "plain" (split q with roped q_pe, banded
rope cache, the unmasked default that hands empty rows one dummy entry).

Positive control: the `row_width_undersize` fault (every bucket above the
first attends the next-narrower width) must change the result on every grid
step whose batch max exceeds the first width, and on no other.
"""

import importlib.util
import json
import os

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.mla.sparse import kernel as sparse_mla
from vllm_torchtpu.kernels.mla.sparse import native_sc_cache_layout

pytestmark = pytest.mark.tpu_test


def _load(rel):
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", rel)
    spec = importlib.util.spec_from_file_location(
        "_prw_" + os.path.basename(rel)[:-3], path
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


P = _load("kernels/test_mla_decode_prologue.py")

HEADS = 64
NOPE_DIM = 512
ROPE_DIM = 64
RAW_HEAD = 256
TOPK = 2048
PAGE_SIZE = 256
CACHE_TOKENS = 8192
PAGES = CACHE_TOKENS // PAGE_SIZE
K_SCALE = 0.75
SM_SCALE = 0.125
CHUNK = 256  # TPU_SPARSE_MLA_CHUNK_TOKENS
SMALL_BATCH = 4  # TPU_DCP_MLA_SMALL_CHUNK_BATCH
SMALL_TOKENS = 32  # TPU_DCP_MLA_SMALL_CHUNK_TOKENS
BATCH = sparse_mla.DEFAULT_ATTENTION_KERNEL_BATCH_SIZE  # 16

# (1152,) is the served TPU_SPARSE_MLA_PREFILL_ROW_WIDTHS; (1152, 1536) adds
# a middle bucket.
WIDTH_SETS = {"w1152": (1152,), "w1152_1536": (1152, 1536)}

# Per-step batch maxima covering every bucket edge of both width sets, and
# the old 256/512/1024/2048 rung edges.
# fmt: off
EDGES = [
    0, 1, 200, 256, 257, 512, 513, 1000, 1024, 1025, 1088, 1089, 1152,
    1153, 1216, 1217, 1280, 1281, 1500, 1536, 1537, 1792, 1793, 2048,
]
# fmt: on


def _served_dcp2(rng, n):
    """Per-rank live counts at DCP2 (~1024 +- 23 of a 2048 top-k)."""
    return np.clip(np.rint(rng.normal(1024, 23, n)), 0, TOPK).astype(int)


def _cell_maxima(name, rng):
    """(padded tokens, real tokens, seq_q, per-step maxima or None, extra)."""
    if name == "mix512":
        return (
            512,
            512,
            (256, 256),
            EDGES + [1100, 1250, 1050, 1300, 600, 0, 1088, 2047],
        )
    if name == "dcp2":
        return 512, 512, (300, 212), None
    if name == "le1024":
        return (
            256,
            256,
            (256,),
            [
                0,
                1,
                64,
                128,
                255,
                256,
                257,
                500,
                512,
                513,
                700,
                900,
                1000,
                1023,
                1024,
                800,
            ],
        )
    if name == "full":
        return (
            256,
            256,
            (256,),
            [
                1281,
                1300,
                1400,
                1500,
                1536,
                1537,
                1600,
                1700,
                1792,
                1793,
                1900,
                2000,
                2047,
                2048,
                1290,
                1999,
            ],
        )
    if name == "empty":
        return 256, 256, (256,), [0] * 16
    if name == "ragged1579":
        # 1579 real tokens in a 1600-token bucket: the last real step is part
        # padding, and the last chunk is 64 tokens.
        return 1600, 1579, (700, 879), (EDGES * 2) + [None] * 52
    if name == "decode16":
        return 16, 16, (4, 4, 4, 4), [1153, 1088, 1281, 600]
    if name == "decode32":
        return 32, 32, (4,) * 8, [0, 1024, 1089, 1217, 1281, 1537, 1793, 2048]
    raise AssertionError(name)


def _step(n):
    return SMALL_BATCH if n <= SMALL_TOKENS else BATCH


def _counts(name, rng):
    n, real, seq_q, maxima = _cell_maxima(name, rng)
    step = _step(n)
    counts = _served_dcp2(rng, n)
    if maxima is not None:
        for s, m in enumerate(maxima):
            if m is None:
                continue  # served-like DCP2 counts
            lo = s * step
            c = rng.integers(0, m + 1, size=step)
            c[rng.random(step) < 0.25] = 0
            c[(s * 5) % step] = m
            counts[lo : lo + step] = c
    # Padding tokens carry live entries: is_dcp_mode must zero their kv_len.
    counts[real:] = rng.integers(0, TOPK + 1, size=n - real)
    return n, real, seq_q, counts


def _problem(name, config, seed):
    rng = np.random.default_rng(seed)
    n, real, seq_q, counts = _counts(name, rng)

    def quantized_bytes(dim):
        values = rng.random((PAGES, PAGE_SIZE, dim), dtype=np.float32) * 2 - 1
        fp8 = jnp.asarray(values / K_SCALE).astype(jnp.float8_e4m3fn)
        return np.asarray(jax.lax.bitcast_convert_type(fp8, jnp.uint8))

    nope_u8 = quantized_bytes(NOPE_DIM)
    nope = nope_u8.reshape(PAGES, PAGE_SIZE, 4, 128)
    rope_u8 = quantized_bytes(ROPE_DIM)
    if config == "served":
        rope = native_sc_cache_layout.pack_rope_packed(rope_u8)
    else:
        rope = np.pad(rope_u8, ((0, 0), (0, 0), (0, ROPE_DIM)))
        rope = native_sc_cache_layout.pack_rope_banded(
            rope.reshape(PAGES, PAGE_SIZE // 4, 4, 128)
        )
    logical = np.argsort(rng.random((n, CACHE_TOKENS)), axis=1)[:, :TOPK]
    live = np.arange(TOPK)[None, :] < counts[:, None]
    topk = np.where(live, logical, -1).astype(np.int32)
    mask_empty = config == "served"
    if not mask_empty:
        # The unmasked default: a row owning nothing gets one dummy entry.
        owns = (topk >= 0).any(-1)
        topk[:, 0] = np.where(owns, topk[:, 0], 0)
    num_seqs = len(seq_q)
    page_table = np.concatenate([rng.permutation(PAGES) for _ in range(num_seqs)])
    decode = n <= SMALL_TOKENS
    num_decode = num_seqs if decode else 0
    q_raw = rng.normal(size=(n, HEADS, RAW_HEAD)).astype(np.float32)
    q_pe = rng.normal(size=(n, HEADS, ROPE_DIM)).astype(np.float32)
    kv_lens = (topk >= 0).sum(-1)
    kv_lens[real:] = 0  # is_dcp_mode's padding-token zeroing
    return dict(
        nope_f=_fp8_f32(nope_u8) * K_SCALE,
        rope_f=_fp8_f32(rope_u8) * K_SCALE,
        seq_of=np.repeat(np.arange(num_seqs), seq_q),
        topk_np=topk,
        page_table_np=page_table,
        n=n,
        real=real,
        mask_empty=mask_empty,
        decode=decode,
        kv_lens=kv_lens,
        nope=jnp.asarray(native_sc_cache_layout.pack_nope(nope)),
        rope=jnp.asarray(rope),
        topk=jnp.asarray(topk),
        page_table=jnp.asarray(page_table.astype(np.int32)),
        cu_q_lens=jnp.asarray(np.concatenate([[0], np.cumsum(seq_q)]), jnp.int32),
        distribution=jnp.array([num_decode, num_decode, num_seqs], jnp.int32),
        ql_nope=jnp.asarray(
            rng.normal(size=(n, HEADS, NOPE_DIM)).astype(np.float32), jnp.bfloat16
        ),
        q_raw=jnp.asarray(q_raw, jnp.bfloat16),
        q_pe=jnp.asarray(q_pe, jnp.bfloat16),
        positions=jnp.asarray(rng.integers(0, P.MAX_POS, size=n), jnp.int32),
    )


def _fp8_f32(u8):
    return np.asarray(
        jax.lax.bitcast_convert_type(jnp.asarray(u8), jnp.float8_e4m3fn).astype(
            jnp.float32
        )
    )


def _oracle_row(p, t):
    """float64 attention of token t: (out [H, 512], lse [H]); served q_pe roped."""
    idx = p["topk_np"][t]
    idx = idx[idx >= 0]
    pages = p["page_table_np"].reshape(-1, PAGES)[p["seq_of"][t]]
    page, slot = pages[idx // PAGE_SIZE], idx % PAGE_SIZE
    k_nope = p["nope_f"][page, slot].astype(np.float64)
    k_rope = p["rope_f"][page, slot].astype(np.float64)
    q_nope = np.asarray(p["ql_nope"][t], np.float64)
    q_pe = np.asarray(p["q_pe_oracle"][t], np.float64)
    s = (q_nope @ k_nope.T + q_pe @ k_rope.T) * SM_SCALE
    m = s.max(-1, keepdims=True)
    e = np.exp(s - m)
    out = (e @ k_nope) / e.sum(-1, keepdims=True)
    return out, (m[:, 0] + np.log(e.sum(-1)))


def _bf16_bits_to_f32(bits):
    return (bits.astype(np.uint32) << 16).view(np.float32)


def _diff_detail(p, config, a, b, diff, step, widths, limit=6):
    """Per differing token: kv_len, step need/bucket, heads, max |a-b|, and
    each side's max error vs a float64 oracle."""
    rows = []
    for t in np.nonzero(diff)[0][:limit]:
        t = int(t)
        s = t // step
        need = int(p["kv_lens"][s * step : (s + 1) * step].max())
        oa = _bf16_bits_to_f32(a[0][t])
        ob = _bf16_bits_to_f32(b[0][t])
        la = a[1][t].view(np.float32)
        lb = b[1][t].view(np.float32)
        heads = int((a[0][t] != b[0][t]).reshape(HEADS, -1).any(-1).sum())
        rec = dict(
            tok=t,
            kv_len=int(p["kv_lens"][t]),
            step_need=need,
            bucket=_bucket(need, widths),
            heads=heads,
            out_maxabs=float(np.nanmax(np.abs(oa - ob))),
            lse_maxabs=float(np.nanmax(np.abs(la - lb))),
            a_finite=bool(np.isfinite(oa).all()),
            b_finite=bool(np.isfinite(ob).all()),
        )
        if p["kv_lens"][t] > 0:
            o, lse = _oracle_row(p, t)
            rec["err_a"] = float(np.abs(oa.reshape(o.shape) - o).max())
            rec["err_b"] = float(np.abs(ob.reshape(o.shape) - o).max())
        rows.append(rec)
    return rows


def _call(p, config, widths, fault=None):
    if config == "served":
        kw = dict(
            q_pe=p["q_raw"],
            q_rope_table=P.rope_table(p["positions"], P._cos_sin_cache()),
            # Kernel-owned lse only on decode buckets, as served.
            lse_in_kernel=p["decode"],
            packed_rope=True,
            lse_mask_empty=True,
        )
    else:
        kw = dict(q_pe=p["q_pe"], lse_mask_empty=False)
    if "q_pe_oracle" not in p:
        p["q_pe_oracle"] = (
            P.rope_reference(p["q_raw"], p["positions"], P._cos_sin_cache())
            if config == "served"
            else p["q_pe"]
        )
    out, lse = sparse_mla.sparse_ragged_paged_attention(
        p["ql_nope"],
        p["nope"],
        p["rope"],
        p["topk"],
        p["page_table"],
        p["cu_q_lens"],
        p["distribution"],
        sm_scale=SM_SCALE,
        k_scale=K_SCALE,
        return_lse=True,
        is_dcp_mode=True,
        cache_layout=sparse_mla.SPARSECORE_CACHE_LAYOUT,
        topk_cap=None,
        gather_and_attention_chunk_size=CHUNK,
        small_chunk_batch_size=SMALL_BATCH,
        small_chunk_tokens=SMALL_TOKENS,
        lse_lane_dense=True,
        fused_window_prep=True,  # served flag; inert without a cap
        prologue_fault=fault,
        decode_row_widths=widths,
        **kw,
    )
    out, lse = jax.block_until_ready((out[..., :NOPE_DIM], lse))
    return P._bits16(out), P._bits32(lse)


def _bucket(need, widths):
    """Index of the width serving a batch max `need`; len(widths) = full."""
    for i, w in enumerate(widths):
        if need <= w:
            return i
    return len(widths)


def _step_classes(p, widths):
    step = _step(p["n"])
    steps = -(-p["real"] // step)
    needs = [int(p["kv_lens"][s * step : (s + 1) * step].max()) for s in range(steps)]
    names = []
    for need in needs:
        b = _bucket(need, widths)
        if need == 0:
            names.append("empty")
        elif b == 0:
            names.append("b0")
        elif b == len(widths):
            names.append("full")
        else:
            names.append(f"b{b}")
    return step, steps, names


def _row_diff(a, b):
    out_a, lse_a = a
    out_b, lse_b = b
    rows = (out_a != out_b).reshape(out_a.shape[0], -1).any(-1)
    return rows | (lse_a != lse_b).reshape(lse_a.shape[0], -1).any(-1)


def _report(rec):
    line = "RW_RESULT " + json.dumps(rec, sort_keys=True)
    print(line, flush=True)
    out_dir = os.environ.get("CDK_OUTPUT_DIR")
    if out_dir:
        with open(os.path.join(out_dir, "rw_results.jsonl"), "a") as f:
            f.write(json.dumps(rec, sort_keys=True) + "\n")


CELLS = [
    ("served", "mix512"),
    ("served", "dcp2"),
    ("served", "le1024"),
    ("served", "full"),
    ("served", "empty"),
    ("served", "ragged1579"),
    ("served", "decode16"),
    ("served", "decode32"),
    ("plain", "mix512"),
    ("plain", "le1024"),
    ("plain", "empty"),
]


@pytest.mark.parametrize("config,cell", CELLS, ids=[f"{c}_{n}" for c, n in CELLS])
def test_bit_identical_and_fault_caught(config, cell):
    P._require_tpu()
    p = _problem(cell, config, 2026 + len(cell) * 7 + (config == "plain"))
    ref = _call(p, config, ())
    ref2 = _call(p, config, ())
    ref_diff = _row_diff(ref2, ref)
    # Rows the grid writes: every real step (incl. a part-padding last step).
    step = _step(p["n"])
    written = -(-p["real"] // step) * step
    failures = []
    for wname, widths in WIDTH_SETS.items():
        cand = _call(p, config, widths)
        cand2 = _call(p, config, widths)
        diff = _row_diff(cand, ref)
        cand_repeat = int(_row_diff(cand2, cand)[:written].sum())
        identical = not diff[:written].any()
        pad_identical = not diff[written:].any()
        fault = _call(p, config, widths, fault="row_width_undersize")
        fdiff = _row_diff(fault, ref)
        _, steps, classes = _step_classes(p, widths)
        per_class = {}
        bad_steps = []
        for s, cls in enumerate(classes):
            caught = bool(fdiff[s * step : (s + 1) * step].any())
            tot, hit = per_class.get(cls, (0, 0))
            per_class[cls] = (tot + 1, hit + int(caught))
            should = cls not in ("b0", "empty")
            if caught != should:
                bad_steps.append((s, cls, caught))
        _report(
            dict(
                config=config,
                cell=cell,
                widths=wname,
                tokens=p["n"],
                real=p["real"],
                step=step,
                identical=identical,
                pad_rows_identical=pad_identical,
                diff_rows=int(diff[:written].sum()),
                ref_repeat_diff_rows=int(ref_diff[:written].sum()),
                cand_repeat_diff_rows=cand_repeat,
                diff_detail=_diff_detail(
                    p, config, cand, ref, diff[:written], step, widths
                ),
                ref_repeat_detail=_diff_detail(
                    p, config, ref2, ref, ref_diff[:written], step, widths, 3
                ),
                fault_caught=bool(fdiff.any()),
                fault_per_class={k: f"{h}/{t}" for k, (t, h) in per_class.items()},
                fault_unexpected_steps=bad_steps[:8],
            )
        )
        if not identical:
            failures.append(f"{wname}: {int(diff[:written].sum())} rows differ")
        if bad_steps:
            failures.append(f"{wname}: fault catch mismatch at {bad_steps[:8]}")
    assert not failures, "; ".join(failures)


def test_rejects_bad_widths():
    p = _problem("decode16", "plain", 5)
    for bad in ((100,), (2048,), (512, 256)):
        with pytest.raises(ValueError):
            _call(p, "plain", bad)
