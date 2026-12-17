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

import jax.numpy as jnp
import numpy as np

from tests.megakernel.core.megakernel_fakes import FakeGeometry
from vllm_torchtpu.megakernel.core import planner
from vllm_torchtpu.megakernel.core.exec_spec import ExecSpec
from vllm_torchtpu.megakernel.core.live_rows import (
    LIVE_ROWS,
    live_rows_from_qsl,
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
