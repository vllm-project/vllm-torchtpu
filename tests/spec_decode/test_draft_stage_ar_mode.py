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
"""TPU_DSPARK_DRAFT_STAGE: the all-reduce form the draft stage runs per
bucket (draft_stage_op.stage_ar_mode) under the served c32 knobs and the
cases it must refuse."""

import pytest

pytest.importorskip("vllm")

from vllm_torchtpu.spec_decode import draft_stage_op  # noqa: E402

C32 = {
    "TPU_TP_PALLAS_ALL_REDUCE_HIER_MIN_ROWS": "32",
    "TPU_TP_PALLAS_ALL_REDUCE_HIER_ROWS": "64",
    "TPU_TP_PALLAS_ALL_REDUCE_HIER_MODE": "full",
    "TPU_TP_PALLAS_ALL_REDUCE_RH_MIN_ROWS": "64",
    "TPU_TP_PALLAS_ALL_REDUCE_RH_MODE": "i8q1",
}


def _env(monkeypatch, **over):
    for k, v in {**C32, **over}.items():
        monkeypatch.setenv(k, v)


def test_c32_buckets(monkeypatch):
    _env(monkeypatch)
    modes = {t: draft_stage_op.stage_ar_mode(t) for t in (16, 32, 48, 64, 80, 96)}
    assert modes == {16: "flat", **{t: "hier_full" for t in (32, 48, 64, 80, 96)}}
    # The served form is unchanged: RH at 64 rows.
    assert draft_stage_op.ar_mode(64) is None


def test_no_substitute_for_an_f32_rh(monkeypatch):
    _env(monkeypatch, TPU_TP_PALLAS_ALL_REDUCE_RH_MODE="f32")
    assert draft_stage_op.stage_ar_mode(64) is None


def test_no_substitute_without_two_level_full(monkeypatch):
    _env(monkeypatch, TPU_TP_PALLAS_ALL_REDUCE_HIER_MODE="ag")
    assert draft_stage_op.stage_ar_mode(64) is None
    _env(monkeypatch, TPU_TP_PALLAS_ALL_REDUCE_HIER_ROWS="0")
    assert draft_stage_op.stage_ar_mode(64) is None
