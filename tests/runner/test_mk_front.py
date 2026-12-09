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
"""The front piece through the fill kernel (runner/mk_front.py,
runner/mk_fill_kernel.py) equals the torch front piece word for word: the
tables run_step reads (row_req), the table check's counts and every step
table and operand of `mk_program.fill`, on test_mk_fill_forms' random 32-
and 16-row steps at DCP 8. The kernel's body runs here in plain JAX on the
host (`mk_front.core_on_cpu`); its Mosaic lowering is the device's.

The forms the kernel does not lay are refused by name, and the step then
takes the torch fill. CPU only."""

import numpy as np
import pytest
import test_mk_fill_forms as TF  # noqa: E402  (tests/runner on sys.path)
import torch

from vllm_torchtpu.runner import mk_fill_kernel as FK
from vllm_torchtpu.runner import mk_front as FR
from vllm_torchtpu.runner import mk_program as MP
from vllm_torchtpu.runner import mk_tables as MT

CPU = torch.device("cpu")
CASES = [(rows, seed) for rows in (32, 16) for seed in range(8)]


def front_and_torch(rows, seed, member, share0, a2a, check=True):
    rng = np.random.default_rng(31 + 1000 * rows + seed)
    seq, qsl, bt, pos, ids, n_live = TF.step_inputs(rng, rows)
    g = TF.geometry(member)
    mem = MT.member_operand(g, CPU)
    spec = TF.spec_for(rows, member, a2a)
    for d in spec["dsa"].values():
        d["share_pos"] = int(rng.integers(0, 2))
    lens = TF.lens_for(spec)
    stamp = torch.tensor([int(rng.integers(1, 1 << 30))], dtype=torch.int32)
    rank = MP.rank_operand(spec, share0, CPU)
    cos_sin = torch.from_numpy(
        rng.standard_normal((TF.CAP // 2, 128)).astype(np.float32)
    ).to(torch.bfloat16)
    tabs = MT.fill_tables(seq, qsl, bt, rows, g, mem)
    tabs["stamp"] = stamp
    want = {
        "fill": MP.fill(spec, tabs, lens, cos_sin, 2, rank, trig_rows=rows + 16),
        "row_req": tabs["row_req"],
        "check": MT.check_counts(
            tabs, pos, MT.engine_write_rows(seq, qsl, bt, rows, g, mem)
        ),
    }
    assert FK.refusal(spec, g, rows) is None
    op = FR.FrontOp(spec, lens, g, rows, check, True)
    xs, ptab = op.inputs(seq, qsl, bt, pos, mem, rank, stamp)
    got = op.from_outputs(FR.core_on_cpu(op, xs), ptab)
    return want, got, op.dyn(got, cos_sin, 2, rows + 16)


@pytest.mark.parametrize("rows,seed", CASES)
def test_the_kernel_front_lays_the_torch_front_word_for_word(rows, seed):
    for member, share0 in ((0, 0), (3, rows // 2), (7, rows - rows // 8)):
        want, got, dyn = front_and_torch(rows, seed, member, share0, bool(seed % 2))
        TF.same(dyn, want["fill"], f"fill m{member}")
        TF.same({"row_req": got["row_req"]}, {"row_req": want["row_req"]}, "row_req")
        TF.same({"check": got["check"]}, {"check": want["check"]}, "check")


def test_a_planted_word_moves_both_fronts_alike():
    """Control: a block-table page and a sequence length moved; the torch
    front's outputs move and the kernel front's move in the same tables."""
    rows, member = 32, 1
    rng = np.random.default_rng(77)
    seq, qsl, bt, pos, ids, n_live = TF.step_inputs(rng, rows)
    while n_live < 6:
        seq, qsl, bt, pos, ids, n_live = TF.step_inputs(rng, rows)
    g = TF.geometry(member)
    mem = MT.member_operand(g, CPU)
    spec = TF.spec_for(rows, member, False)
    lens = TF.lens_for(spec)
    rank = MP.rank_operand(spec, 0, CPU)
    cos_sin = torch.zeros((TF.CAP // 2, 128), dtype=torch.bfloat16)
    op = FR.FrontOp(spec, lens, g, rows, True, True)
    stamp = torch.tensor([5], dtype=torch.int32)

    def both(s, b):
        t = MT.fill_tables(s, qsl, b, rows, g, mem)
        t["stamp"] = stamp
        ref = MP.fill(spec, t, lens, cos_sin, 2, rank)
        xs, ptab = op.inputs(s, qsl, b, pos, mem, rank, stamp)
        k = op.dyn(op.from_outputs(FR.core_on_cpu(op, xs), ptab), cos_sin, 2, None)
        return ref, k

    r0, k0 = both(seq, bt)
    bt2 = bt.clone()
    first_live = int(torch.nonzero(bt.view(seq.shape[0], -1)[0]).reshape(-1)[0])
    bt2.view(seq.shape[0], -1)[0, first_live] += 1
    seq2 = seq.clone()
    seq2[2] += TF.KG * TF.DCP
    for what, s, b in (("page", seq, bt2), ("length", seq2, bt)):
        r1, k1 = both(s, b)
        moved_r = sorted(
            n
            for n in r1
            if r1[n].dtype != torch.bfloat16 and not torch.equal(r1[n], r0[n])
        )
        moved_k = sorted(
            n
            for n in k1
            if k1[n].dtype != torch.bfloat16 and not torch.equal(k1[n], k0[n])
        )
        assert moved_r, what
        assert moved_k == moved_r, (what, moved_r, moved_k)


@pytest.mark.parametrize(
    "change,why",
    [
        (lambda s: s["dsa"]["t0"].update(spread=True), "spread tile lay"),
        (lambda s: s["dsa"]["t0"].update(kunit={}), "units table"),
        (lambda s: s["s1b"]["t1"].update(shares=2, bound0=1), "run-time shares"),
        (lambda s: s.update(share_rule="group_extent"), "share rule"),
        (lambda s: s["dsa"]["t2"].update(kg=3000), "kg 3000"),
    ],
)
def test_forms_the_kernel_does_not_lay_are_refused_by_name(change, why):
    spec = TF.spec_for(32, 0, False)
    change(spec)
    got = FK.refusal(spec, TF.geometry(0), 32)
    assert got is not None and why in got, got


def test_a_units_table_nothing_reads_is_no_refusal():
    """The kept form's units table refuses the kernel only where the step
    reads it (a step pack member or an operand)."""
    spec = TF.spec_for(32, 0, False)
    spec["dsa"]["t0"]["kunit"] = {}
    g = TF.geometry(0)
    assert "units table" in FK.refusal(spec, g, 32)
    assert FK.refusal(spec, g, 32, frozenset({"dsai_t0_req"})) is None
    assert "units table" in FK.refusal(spec, g, 32, frozenset({"dsai_t0_kunit"}))
