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
"""Odd-T 4-bit MSA writes quantized in the write kernel
(TPU_MINIMAX_M3_FP4_WRITE_ANY8_MAX_TOKENS, interpret mode).

Batches with T % 16 == 8 (c4 / c16 decode T8, T24, T40) take
`write_fp4_runs` with no padded operand: T-row VMEM key staging, or with
TPU_MINIMAX_M3_FP4_WRITE_ANY8_STAGE16 staging rounded up to 16 rows whose
tail no run selects. Checked against the XLA quantize path: cache bytes
bitwise, the float64 oracle of test_msa_actq_fuse, and fault controls.
"""

import numpy as np
import pytest

from vllm_torchtpu.models.minimax_m3.kernels import msa, msa_fp4, msa_write

from test_msa_actq_fuse import _case, _oracle_errors  # same directory (rootdir import)

FLAG = "TPU_MINIMAX_M3_FP4_WRITE_ANY8_MAX_TOKENS"
STAGE = "TPU_MINIMAX_M3_FP4_WRITE_ANY8_STAGE16"
RUNS_ENV = "TPU_MINIMAX_M3_MSA_WRITE_RUNS_IN_KERNEL_MAX_TOKENS"


def _write(monkeypatch, flag, stage16, caches, kvi, pages, pos, row0, mns, runs="512"):
    monkeypatch.setenv(FLAG, str(flag))
    monkeypatch.setenv(STAGE, "1" if stage16 else "0")
    monkeypatch.setenv(RUNS_ENV, runs)  # the c16 recipe's value
    monkeypatch.setenv("TPU_MINIMAX_M3_ACTQ_FUSE_MAX_TOKENS", "0")
    caches = (*caches[:2], msa_fp4.with_row0(caches[2], row0))
    out = msa.write_fp4(*caches, *kvi, pages, pos, max_num_seqs=mns, interpret=True)
    return tuple(np.asarray(msa_fp4.pages_of(c)) for c in out)


@pytest.fixture
def spy(monkeypatch):
    """(T, stage_rows) of every write_fp4_runs call."""
    calls = []
    real = msa_write.write_fp4_runs

    def wrapped(*args, **kwargs):
        calls.append((args[4].shape[0], kwargs.get("stage_rows")))
        return real(*args, **kwargs)

    monkeypatch.setattr(msa_write, "write_fp4_runs", wrapped)
    return calls


CELLS = [
    # (heads, q_lens, starts, row0)
    (1, [8], [100], 2),  # c16 T8, R1, shared scale row0 2
    (1, [8], [124], 0),  # T8 crossing a page
    (1, [8, 8, 8], [3, 120, 64], 2),  # T24
    (1, [8] * 5, [8 * i for i in range(5)], 2),  # T40
    (2, [8, 8, 8], [3, 120, 64], 4),  # two KV heads per rank
]


@pytest.mark.parametrize("stage16", [False, True])
@pytest.mark.parametrize("heads,q_lens,starts,row0", CELLS)
def test_any8_bitwise_and_oracle(monkeypatch, spy, stage16, heads, q_lens, starts, row0):
    t = sum(q_lens)
    caches, kvi, pages, pos = _case(t * 5 + heads + row0, heads, q_lens, starts)
    mns = len(q_lens) + 1
    ref = _write(monkeypatch, 0, stage16, caches, kvi, pages, pos, row0, mns)
    assert spy == []  # flag off: odd T keeps the XLA quantize path
    got = _write(monkeypatch, 48, stage16, caches, kvi, pages, pos, row0, mns)
    assert spy == [(t, 16 if stage16 else None)]
    for a, b in zip(ref, got):
        np.testing.assert_array_equal(a.view(np.uint8), b.view(np.uint8))
    assert not np.array_equal(ref[0], np.asarray(caches[0]))
    for out in (ref, got):
        assert _oracle_errors(out, caches, kvi, pages, pos, row0) == 0


def test_any8_bounds_and_untouched_batches(monkeypatch, spy):
    """Cap inclusive; T4 (not a multiple of 8) and whole-tile T16 keep their
    paths; with the in-kernel gate off T16 is not taken by this flag."""
    caches, kvi, pages, pos = _case(3, 1, [8, 8, 8], [3, 120, 64])
    _write(monkeypatch, 16, False, caches, kvi, pages, pos, 0, 4)
    assert spy == []
    _write(monkeypatch, 24, False, caches, kvi, pages, pos, 0, 4)
    assert spy == [(24, None)]
    spy.clear()
    caches, kvi, pages, pos = _case(4, 1, [4], [10])
    _write(monkeypatch, 48, False, caches, kvi, pages, pos, 0, 2)
    assert spy == []
    caches, kvi, pages, pos = _case(5, 1, [8, 8], [0, 125])
    _write(monkeypatch, 48, False, caches, kvi, pages, pos, 0, 3, runs="0")
    assert spy == []
    _write(monkeypatch, 48, False, caches, kvi, pages, pos, 0, 3, runs="512")
    assert spy == [(16, None)]  # the existing whole-tile gate


def _fault_stage_offset(monkeypatch):
    """Staged copies land one row late: the last real row is lost."""
    real = msa_write.write_fp4_runs

    def bad(*args, **kwargs):
        k, v, ik = args[4], args[5], args[6]
        k = k.at[1:].set(k[:-1])
        return real(*args[:4], k, v, ik, *args[7:], **kwargs)

    monkeypatch.setattr(msa_write, "write_fp4_runs", bad)


def _fault_scale(monkeypatch):
    real = msa_write._quantize

    def bad(x):
        nib, scale = real(x)
        return nib, scale * (1 + 1 / 64)

    monkeypatch.setattr(msa_write, "_quantize", bad)


@pytest.mark.parametrize("stage16", [False, True])
@pytest.mark.parametrize("fault", ["offset", "scale"])
@pytest.mark.parametrize("q_lens,starts", [([8], [100]), ([8, 8, 8], [3, 120, 64])])
def test_any8_fault_controls(monkeypatch, stage16, fault, q_lens, starts):
    t = sum(q_lens)
    caches, kvi, pages, pos = _case(t * 3 + 1, 1, q_lens, starts)
    mns = len(q_lens) + 1
    ref = _write(monkeypatch, 0, stage16, caches, kvi, pages, pos, 0, mns)
    with monkeypatch.context() as m:
        {"offset": _fault_stage_offset, "scale": _fault_scale}[fault](m)
        got = _write(m, 48, stage16, caches, kvi, pages, pos, 0, mns)
    same = all(np.array_equal(a.view(np.uint8), b.view(np.uint8)) for a, b in zip(ref, got))
    assert not same
    assert _oracle_errors(got, caches, kvi, pages, pos, 0) > 0
