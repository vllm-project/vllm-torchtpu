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
"""4-bit MSA writes quantized in the write kernel at any decode batch size
(TPU_MINIMAX_M3_ACTQ_FUSE_MAX_TOKENS), interpret mode.

The c4 profile's "act-quant" rows are `msa.write_fp4`'s XLA rotate + quantize
+ pack of K / V / index keys. With the flag, batches that are not a multiple
of 16 tokens (c4 / c16 decode T4, T8, T24, T40) take `write_fp4_runs`, padded
to 16-row tiles with tokens on page -1. Checked against the XLA path:

- the cache bytes, bitwise (both paths compute the same rotate in f32 and the
  same round-to-nearest-even quantize; the kernel's Hadamard dot sums bf16
  +-x products, exact in f32 at these magnitudes);
- a float64 oracle: every written element of the dequantized cache within
  half an int4 step (scale / 2) of ``x @ H``, the rounding bound of
  `msa_fp4.quantize` (scale = amax / 7; values clip at +-7 only at amax);
- fault controls on the c4 decode cell (T8) and its neighbours: padding
  tokens written (page 0 instead of -1), the last real row lost by the pad,
  and a scale off by 1/64 must each fail the check.
"""

import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.models.minimax_m3.kernels import msa, msa_fp4, msa_write

PAGE, D, PAGES = 128, 128, 24
FLAG = "TPU_MINIMAX_M3_ACTQ_FUSE_MAX_TOKENS"
RUNS_ENV = "TPU_MINIMAX_M3_MSA_WRITE_RUNS_IN_KERNEL_MAX_TOKENS"


def _case(seed, heads, q_lens, starts):
    """One decode step: requests with `q_lens` new tokens from slot `starts`
    in two consecutive pages each (a run may cross the page); the first token
    on another DCP rank (page -1); page 0 never written (fault control
    target); one all-zero key vector (scale 0).

    The dropped token is the first, not a middle one: a middle drop splits a
    request's page into two runs of one write, and `write_runs` then keeps
    only the later run's merge on both paths alike (interpret mode; served
    steps never write one page in two runs, as DCP owns whole pages)."""
    rng = np.random.default_rng(seed)
    pages, pos = [], []
    free = list(rng.permutation(np.arange(1, PAGES)))
    for q, s in zip(q_lens, starts):
        first, second = free.pop(), free.pop()
        for i in range(q):
            p = s + i
            pages.append(first if p < PAGE else second)
            pos.append(p)
    pages = np.asarray(pages, np.int32)
    t = len(pos)
    if t > 2:
        pages[0] = -1
    kv = rng.integers(0, 256, (PAGES, PAGE // 8, 4, 2 * heads * D), np.uint8)
    idx = rng.integers(0, 256, (PAGES, PAGE // 8 + 1, 4, D), np.uint8)
    sc = rng.uniform(0.0, 1.0, (PAGES, msa_fp4.SCALE_ROWS, PAGE)).astype(np.float32)
    k = rng.standard_normal((t, heads, D)) * rng.uniform(0.1, 4.0, (t, heads, 1))
    v = rng.standard_normal((t, heads, D)) * rng.uniform(0.1, 2.0, (t, heads, 1))
    ik = rng.standard_normal((t, D)) * rng.uniform(0.1, 8.0, (t, 1))
    k[min(2, t - 1), 0] = 0.0
    bf = lambda x: jnp.asarray(x, jnp.bfloat16)  # noqa: E731
    return (
        tuple(jnp.asarray(x) for x in (kv, idx, sc)),
        (bf(k), bf(v), bf(ik)),
        jnp.asarray(pages),
        jnp.asarray(pos, jnp.int32),
    )


def _write(monkeypatch, flag, caches, kvi, pages, pos, row0, mns):
    monkeypatch.setenv(FLAG, str(flag))
    monkeypatch.setenv(RUNS_ENV, "0")
    caches = (*caches[:2], msa_fp4.with_row0(caches[2], row0))
    out = msa.write_fp4(*caches, *kvi, pages, pos, max_num_seqs=mns, interpret=True)
    return tuple(np.asarray(msa_fp4.pages_of(c)) for c in out)


@pytest.fixture
def spy(monkeypatch):
    """Counts the fused path's calls: a green bitwise check is evidence only
    if the flag-on run actually took the padded kernel."""
    calls = []
    real = msa_write.write_fp4_runs_padded

    def wrapped(*args, **kwargs):
        calls.append(args[4].shape[0])
        return real(*args, **kwargs)

    monkeypatch.setattr(msa_write, "write_fp4_runs_padded", wrapped)
    return calls


def _oracle_errors(out, caches, kvi, pages, pos, row0):
    """Elements of the written slots whose dequantized value is further than
    scale / 2 from float64 ``x @ H`` (K, V and index keys)."""
    kv_c, idx_c, sc_c = out
    k, v, ik = (np.asarray(x.astype(jnp.float32), np.float64) for x in kvi)
    h = msa_fp4.hadamard(D).astype(np.float64)
    kv_nib = np.asarray(msa_fp4.unpack_rows(jnp.asarray(kv_c)))
    idx_nib = np.asarray(msa_fp4.unpack_rows(jnp.asarray(idx_c)))
    idx_sc = np.asarray(msa_fp4.folded_scales(jnp.asarray(idx_c)))

    def deq(nib, scale):
        q = nib.astype(np.int64)
        return np.where(q >= 8, q - 16, q) * np.float64(scale)

    bad = 0
    heads = k.shape[1]
    for t in range(k.shape[0]):
        p, s = int(pages[t]), int(pos[t]) % PAGE
        if p < 0:
            continue
        for g in range(heads):
            for j, x in enumerate((k[t, g], v[t, g])):
                rot = x @ h
                scale = sc_c[p, row0 + 2 * g + j, s]
                got = deq(kv_nib[p, s, (2 * g + j) * D : (2 * g + j + 1) * D], scale)
                bad += int(np.sum(np.abs(got - rot) > scale / 2 * (1 + 1e-6) + 1e-30))
                bad += int(abs(scale - np.abs(rot).max() / 7) > 1e-6 * scale + 1e-30)
        rot = ik[t] @ h
        scale = idx_sc[p, s]
        bad += int(np.sum(np.abs(deq(idx_nib[p, s], scale) - rot) > scale / 2 * (1 + 1e-6) + 1e-30))
    return bad


CELLS = [
    # (heads, q_lens, starts, row0): T = sum(q_lens)
    (1, [8], [100], 0),  # c4 decode T8, R1: one run, k=7 drafts + 1
    (1, [4], [126], 0),  # T4, crossing a page
    (1, [8, 8, 8], [3, 120, 64], 0),  # T24 (c4 / c16), one run crossing a page
    (1, [8] * 5, [8 * i for i in range(5)], 0),  # T40 (c16)
    (1, [8, 8], [0, 125], 0),  # T16: already whole tiles, no pad
    (1, [8] * 6, [8 * i + 1 for i in range(6)], 0),  # T48
    (2, [8], [60], 0),  # two KV heads per rank
    (1, [8, 8, 8], [3, 120, 64], 2),  # shared scale page, row0 2
    (2, [8, 8, 8], [3, 120, 64], 4),
]


@pytest.mark.parametrize("heads,q_lens,starts,row0", CELLS)
def test_fused_write_bitwise_and_oracle(monkeypatch, spy, heads, q_lens, starts, row0):
    t = sum(q_lens)
    caches, kvi, pages, pos = _case(t * 7 + heads + row0, heads, q_lens, starts)
    mns = len(q_lens) + 1
    ref = _write(monkeypatch, 0, caches, kvi, pages, pos, row0, mns)
    assert spy == []  # flag off: the XLA quantize path
    got = _write(monkeypatch, 96, caches, kvi, pages, pos, row0, mns)
    assert spy == [t], "flag on did not take the padded in-kernel write"
    for a, b in zip(ref, got):
        np.testing.assert_array_equal(a.view(np.uint8), b.view(np.uint8))
    assert not np.array_equal(ref[0], np.asarray(caches[0]))  # something written
    for out in (ref, got):
        assert _oracle_errors(out, caches, kvi, pages, pos, row0) == 0


def test_flag_bounds(monkeypatch, spy):
    """Batches above the flag's cap keep the XLA path; the cap is inclusive."""
    caches, kvi, pages, pos = _case(3, 1, [8, 8, 8], [3, 120, 64])
    _write(monkeypatch, 16, caches, kvi, pages, pos, 0, 4)
    assert spy == []
    _write(monkeypatch, 24, caches, kvi, pages, pos, 0, 4)
    assert spy == [24]


def test_existing_in_kernel_gate_unchanged(monkeypatch, spy):
    """With MSA_WRITE_RUNS_IN_KERNEL on, whole-tile batches keep its path
    (the flag only adds the batches that gate does not take)."""
    caches, kvi, pages, pos = _case(4, 1, [8, 8], [0, 125])
    monkeypatch.setenv(FLAG, "96")
    monkeypatch.setenv(RUNS_ENV, "512")
    msa.write_fp4(*caches, *kvi, pages, pos, max_num_seqs=3, interpret=True)
    assert spy == []


# Fault controls. Each returns a monkeypatch that breaks the fused path the
# way a plausible bug would; the bitwise + oracle check must catch it.


def _fault_pad_page(monkeypatch):
    monkeypatch.setattr(msa_write, "_PAD_PAGE", 0)  # padding tokens written to page 0


def _fault_drop_tail(monkeypatch):
    real = msa_write._pad_rows

    def bad(x, rows, value):
        y = real(x, rows, value)
        if x.dtype == jnp.bfloat16:
            y = y.at[x.shape[0] - 1].set(0)  # the last real row lost
        return y

    monkeypatch.setattr(msa_write, "_pad_rows", bad)


def _fault_scale(monkeypatch):
    real = msa_write._quantize

    def bad(x):
        nib, scale = real(x)
        return nib, scale * (1 + 1 / 64)

    monkeypatch.setattr(msa_write, "_quantize", bad)


FAULTS = {"pad_page": _fault_pad_page, "drop_tail": _fault_drop_tail, "scale": _fault_scale}
FAULT_CELLS = {"T8": ([8], [100]), "T4": ([4], [126]), "T24": ([8, 8, 8], [3, 120, 64])}


@pytest.mark.parametrize("cell", list(FAULT_CELLS))
@pytest.mark.parametrize("fault", list(FAULTS))
def test_fault_controls_fail(monkeypatch, spy, fault, cell):
    q_lens, starts = FAULT_CELLS[cell]
    t = sum(q_lens)
    caches, kvi, pages, pos = _case(t * 7 + 1, 1, q_lens, starts)
    mns = len(q_lens) + 1
    ref = _write(monkeypatch, 0, caches, kvi, pages, pos, 0, mns)
    with monkeypatch.context() as m:
        FAULTS[fault](m)
        got = _write(m, 96, caches, kvi, pages, pos, 0, mns)
    assert spy == [t]
    same = all(np.array_equal(a.view(np.uint8), b.view(np.uint8)) for a, b in zip(ref, got))
    oracle_bad = _oracle_errors(got, caches, kvi, pages, pos, 0)
    # Caught: the bytes differ from the XLA path, and (for faults that touch
    # written slots) the oracle flags them too.
    assert not same, f"fault {fault} at {cell} not caught by the bitwise check"
    if fault != "pad_page":
        assert oracle_bad > 0, f"fault {fault} at {cell} blind to the oracle"
