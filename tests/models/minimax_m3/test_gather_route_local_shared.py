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
"""`GatherRoute.with_local_shared`: a route without a pending shared expert
passes the gathered rows through; one with it hands the closure the gathered
ids and rows and takes back the residual and the rows the routed experts
read (TPU_MINIMAX_M3_SP_LOCAL_SHARED)."""

import pytest

pytest.importorskip("torch_tpu")

from vllm_torchtpu.models.minimax_m3.moe import GatherRoute  # noqa: E402


def test_without_local_shared_rows_pass_through():
    route = GatherRoute("weights", "ids", None, None)
    out, rows = route.with_local_shared("rows")
    assert out is route
    assert rows == "rows"


def test_local_shared_sets_residual_and_rows():
    calls = []

    def local_shared(ids, rows):
        calls.append((ids, rows))
        return "residual", "fenced rows"

    route = GatherRoute("weights", "ids", None, None, local_shared=local_shared)
    out, rows = route.with_local_shared("rows")
    assert calls == [("ids", "rows")]
    assert rows == "fenced rows"
    assert out.residual == "residual"
    assert out.local_shared is None
    assert (out.weights, out.ids) == ("weights", "ids")
