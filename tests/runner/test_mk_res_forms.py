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
"""The cut step's residual form read from the serve record (`cut_residual`):
the row-share forms with "res", the whole form with res.wa / res.wc and no
"res", a record before res_form named by its exit, and every other form or a
mismatch refused by name; the whole form's entry (res.wc the step's rows,
res.wa nought) and the carried gather's rows read back from its layout, plain
and short (`_carried_rows`, the inverse of `_carried_lay`)."""

import types

import pytest
import torch

from vllm_torchtpu.runner import mk_program as MP

BF = torch.bfloat16


def roles(*dets):
    return [(d, "rows", d, (16, 256), BF) for d in dets] + [
        ("w", "weight", None, (4,), BF)
    ]


def rec(**kw):
    return types.SimpleNamespace(**kw)


def test_each_served_form_is_taken():
    assert MP.cut_residual(
        rec(exit="normed", res_form="ahead", pair_rows="share"), roles("res", "carried")
    ) == ("ahead", "share", 0)
    assert MP.cut_residual(
        rec(exit="pair", res_form="share", pair_rows="share"), roles("carried", "res")
    ) == ("share", "share", 1)
    assert MP.cut_residual(
        rec(exit=None, res_form=None, pair_rows="share"), roles("res")
    ) == (None, "share", 0)
    assert MP.cut_residual(
        rec(exit="pair", res_form="whole", pair_rows="whole"),
        roles("res.wa", "res.wc", "carried"),
    ) == ("whole", "whole", None)


def test_a_record_before_res_form_is_named_by_its_exit():
    assert MP.cut_residual(rec(exit="normed"), roles("res"))[:2] == ("ahead", "share")
    assert MP.cut_residual(rec(exit="pair"), roles("res"))[:2] == ("share", "share")
    assert MP.cut_residual(rec(exit=None), roles("res"))[:2] == (None, "share")


@pytest.mark.parametrize(
    "sv,dets,match",
    [
        (
            rec(exit=None, res_form="cols", pair_rows="share"),
            ("res",),
            "not one the wrapper serves",
        ),
        (
            rec(exit="pair", res_form="whole", pair_rows="share"),
            ("res.wa", "res.wc"),
            "with pair rows",
        ),
        (
            rec(exit="pair", res_form="share", pair_rows="share"),
            ("res.wa", "res.wc"),
            "without the row-share",
        ),
        (
            rec(exit="pair", res_form="whole", pair_rows="whole"),
            ("res", "res.wa", "res.wc"),
            "with the row-share",
        ),
        (
            rec(exit="pair", res_form="whole", pair_rows="whole"),
            ("res.wa",),
            "without both",
        ),
    ],
)
def test_an_unserved_form_is_refused_by_name(sv, dets, match):
    with pytest.raises(ValueError, match=match):
        MP.cut_residual(sv, roles(*dets))


@pytest.mark.parametrize(
    "short", [None, {"n": 2, "nb": 1, "seg": 8, "members": 8}], ids=["plain", "short"]
)
def test_the_carried_rows_read_back_from_their_layout(short):
    op = rec(carried_short=short)
    rows = torch.randn((16, 256), generator=torch.Generator().manual_seed(1)).to(BF)
    tdt = torch.uint32 if short else BF
    lay = MP.CutOp._carried_lay(op, rows, tdt)
    buf = torch.zeros((max(lay.shape[0], 24),) + tuple(lay.shape[1:]), dtype=lay.dtype)
    buf[: lay.shape[0]] = lay
    got = MP.CutOp._carried_rows(op, buf, 16)
    assert got.dtype == BF and torch.equal(got, rows)
    assert torch.equal(MP.CutOp._carried_rows(op, buf, 10), rows[:10])


def test_the_whole_entry_lays_res_wc_and_leaves_res_wa_nought(monkeypatch):
    monkeypatch.setattr(MP, "tp_ranks", lambda: 8)
    op = rec(
        spec={"rows": 16},
        exit="pair",
        carried_plant=set(),
        xn_pos=None,
        carried_short=None,
        roles=[
            ("res.wa", "rows", "res.wa", (16, 256), BF),
            ("res.wc", "rows", "res.wc", (16, 256), BF),
        ],
    )
    h = torch.randn((12, 256), generator=torch.Generator().manual_seed(2)).to(BF)
    ent = MP.CutOp.entry_rows(op, None, h)
    assert not ent[0].any()
    assert torch.equal(ent[1][:12], h) and not ent[1][12:].any()


def test_the_carried_column_blocks_lay_and_read_back():
    # 12 live rows in column blocks of T = 16 rows: [256 / 128 x 16, 128]
    op = rec(carried_short=None, carried_cols=16, carried_width=256)
    rows = torch.randn((12, 256), generator=torch.Generator().manual_seed(3)).to(BF)
    lay = MP.CutOp._carried_lay(op, rows, BF)
    assert lay.shape == (32, 128)
    assert torch.equal(lay[:12], rows[:, :128]) and torch.equal(
        lay[16:28], rows[:, 128:]
    )
    assert not lay[12:16].any()
    buf = torch.zeros((40, 128), dtype=BF)
    buf[:32] = lay
    got = MP.CutOp._carried_rows(op, buf, 16)
    assert torch.equal(got[:12], rows) and not got[12:].any()
