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
"""CPU unit tests for the live-row mask (`core/live_rows.py`, X-K-LIVE)."""

from __future__ import annotations

import dataclasses
import logging
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest

from tests.megakernel.core.megakernel_fakes import TINY_TILES, FakeGeometry
from vllm_torchtpu.megakernel.core import live_rows, planner
from vllm_torchtpu.megakernel.core.errors import MegakernelConfigError
from vllm_torchtpu.megakernel.core.exec_spec import ExecSpec
from vllm_torchtpu.megakernel.core.live_rows import (
    LIVE_ROWS,
    live_on,
    live_rows_from_qsl,
    log_moe_live,
    req_live,
    row_live,
)
from vllm_torchtpu.megakernel.core.modules import MoEDebug, MoEModule
from vllm_torchtpu.megakernel.core.modules.moe.params import (
    MoETunables,
    derive_moe_params,
)
from vllm_torchtpu.megakernel.core.ops import I32
from vllm_torchtpu.megakernel.core.spec import ExtraInput, LayerType, ModelSpec, Module


def test_live_rows_from_qsl_marks_rows_of_requests_with_a_query() -> None:
    # Requests 1 and 3 have no query (padded qsl entries repeat the location).
    qsl = jnp.array([0, 4, 4, 8, 8, 8, 8], jnp.int32)
    got = np.asarray(live_rows_from_qsl(qsl, 4, 4))
    np.testing.assert_array_equal(got, [1] * 4 + [0] * 4 + [1] * 4 + [0] * 4)
    # A qsl shorter than NS + 1 is zero-padded: the missing requests are pads.
    got = np.asarray(live_rows_from_qsl(jnp.array([0, 4], jnp.int32), 3, 2))
    np.testing.assert_array_equal(got, [1, 1, 0, 0, 0, 0])


def test_planner_adds_the_live_rows_input_only_in_live_mode(fake_ex: ExecSpec) -> None:
    class ModA(Module):
        name = "mod_a"

        def extra_inputs(self, g: FakeGeometry, ex: ExecSpec) -> list[ExtraInput]:
            return [ExtraInput("in_a", "hbm", (ex.B, 8), I32)]

    ms = ModelSpec(
        "live", config=FakeGeometry(L=2, H=256), layer_type=LayerType("l", (ModA(),))
    )
    assert fake_ex.live_rows == 0
    assert [x.name for x in planner.extra_inputs(ms, fake_ex)] == ["in_a"]
    ex = dataclasses.replace(fake_ex, live_rows=1)
    assert planner.extra_inputs(ms, ex) == [
        ExtraInput("in_a", "hbm", (ex.B, 8), I32),
        ExtraInput(LIVE_ROWS, "smem", (ex.B,), I32),
    ]


def test_live_row_helpers_and_moe_log_dedup(
    fake_ex: ExecSpec,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    mask = jnp.array([1, 1, 0, 0, 1, 1], jnp.int32)
    ex_off = dataclasses.replace(fake_ex, B=6, T=2, R=1, live_rows=0)
    ex_on = dataclasses.replace(ex_off, live_rows=1)

    assert not live_on(SimpleNamespace(ex=ex_off, extra={LIVE_ROWS: mask}))
    assert not live_on(SimpleNamespace(ex=ex_on, extra={}))

    ctx = SimpleNamespace(ex=ex_on, extra={LIVE_ROWS: mask})
    assert live_on(ctx)
    assert [bool(row_live(ctx, b)) for b in range(6)] == [
        True,
        True,
        False,
        False,
        True,
        True,
    ]
    assert [bool(req_live(ctx, s)) for s in range(3)] == [True, False, True]

    monkeypatch.setattr(live_rows, "_MOE_LOGGED", set())
    monkeypatch.setattr(logging.getLogger("vllm"), "propagate", True)
    with caplog.at_level(logging.INFO, logger=live_rows.logger.name):
        log_moe_live(ex_on)
        log_moe_live(ex_on)
        log_moe_live(dataclasses.replace(ex_on, B=12, R=2))

    assert len(caplog.records) == 2
    assert "B=6 R=1" in caplog.records[0].getMessage()
    assert "B=12 R=2" in caplog.records[1].getMessage()


def _moe_params(live_rows: int, *, e_slots: int = 0, **kw):
    g = FakeGeometry(L=1, H=128, E=128, TOPK=2, I=128, IS=128)
    ex = ExecSpec(B=8, T=1, R=1, ctx=128, stack_e=True, tiles=TINY_TILES)
    ms = ModelSpec(
        "moe", config=g, layer_type=LayerType("lt", slots=(MoEModule(moe_tp=False),))
    )
    plan = planner.plan(ms, ex)
    return derive_moe_params(
        g,
        dataclasses.replace(ex, live_rows=live_rows),
        plan,
        kw.pop("tt", MoETunables()),
        kw.pop("dbg", MoEDebug()),
        moe_tp=False,
        e_slots=e_slots,
    )


def test_moe_live_rows_refuses_other_row_masks_and_skips_vector_dedup() -> None:
    with pytest.raises(MegakernelConfigError, match="identity expert placement"):
        _moe_params(1, e_slots=256)
    with pytest.raises(MegakernelConfigError, match="exclusive row masks"):
        _moe_params(1, dbg=MoEDebug(row_mask=True))
    # The vector dedup takes no row mask: live mode keeps the scalar dedup.
    assert _moe_params(0, tt=MoETunables(dedup_vec=True)).dedup_vec
    assert not _moe_params(1, tt=MoETunables(dedup_vec=True)).dedup_vec
