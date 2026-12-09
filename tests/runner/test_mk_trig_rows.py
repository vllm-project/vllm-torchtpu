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
"""Decode megakernel adapter: the kinds' rotary trig operands at the rows the
program declares for them.

A program lays its trig in whole row tiles, so a bucket under the tile (4 or
8 rows) declares more trig rows than the step has; `fill` lays them with
nought rows past the step's, one C and one S for every kind. CPU only.
"""

import pytest
import torch

from tests.runner.test_mk_engine import cap, tables  # noqa: F401
from vllm_torchtpu.runner import mk_program as MP

BF = torch.bfloat16


def _spec(kinds):
    return {
        "slots": {},
        "T": 4,
        "world": 4,
        "il": 4,
        "member": 0,
        "ctx_cap": 131072,
        "nl": [],
        "gscal": [],
        "trig": list(kinds),
        "grid_pt": 128,
        "dsa": {},
    }


def test_the_kinds_trig_takes_the_rows_the_program_declares(cap):  # noqa: F811
    tb = tables(cap, 0, rows=8)
    spec = _spec(["t0", "t1"])
    cs = torch.randn((131072, 64)).to(BF)
    base = MP.fill(spec, tb, {}, cs)
    assert base["mla_t0_trc"].shape == (8, 128)
    out = MP.fill(spec, tb, {}, cs, trig_rows=16)
    for k in ("trc", "trs"):
        a = out[f"mla_t0_{k}"]
        assert a.shape == (16, 128) and a.dtype == BF
        assert torch.equal(a[:8], base[f"mla_t0_{k}"])
        assert not a[8:].float().abs().sum()
        # (one tensor for every kind, as at the step's own rows)
        assert out[f"mla_t1_{k}"] is a
    # At the step's own rows (16 and more rows a bucket) nothing changes.
    same = MP.fill(spec, tb, {}, cs, trig_rows=8)
    for k in ("trc", "trs"):
        assert torch.equal(same[f"mla_t0_{k}"], base[f"mla_t0_{k}"])


def test_the_declared_trig_rows_come_from_the_kinds_operands():
    roles = [
        ("mla_t0_trc", "trig", ("t0", "mla", "c"), (16, 128), BF),
        ("mla_t0_trs", "trig", ("t0", "mla", "s"), (16, 128), BF),
        ("dsai_t0_trc", "trig", ("t0", "dsai", "c"), (32, 128), BF),
        ("w", "weight", None, (4, 128), BF),
    ]
    assert MP.trig_rows_of(roles) == 16
    assert MP.trig_rows_of(roles[3:]) is None
    assert MP.ProgramOp.trig_rows is None
    with pytest.raises(ValueError, match="several row counts"):
        MP.trig_rows_of(
            roles + [("mla_t1_trc", "trig", ("t1", "mla", "c"), (8, 128), BF)]
        )
