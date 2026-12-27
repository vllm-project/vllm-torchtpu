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
"""Pins for tests written against the decode (D) tree: the knobs whose D-tree
value (its default, or code it ran unconditionally) differs from the knob
default (`profiles.D_DECODE_DEFAULTS`, `profiles.D_DECODE_ALWAYS`), then the
test's own values. With no recipe values this is the D tree's code path."""

from typing import Any

from vllm_torchtpu.models.minimax_m3.experimental import plan as model_plan
from vllm_torchtpu.models.minimax_m3.experimental import profiles


def d_tree_knobs() -> dict[str, str]:
    """{slot: recipe spelling} of the D tree with no recipe values."""
    return {**profiles.D_DECODE_DEFAULTS, **profiles.D_DECODE_ALWAYS}


def pin_d_tree(monkeypatch: Any = None, **values: Any) -> None:
    """Pin the D tree's knobs, then `values` ({slot: value}). With a pytest
    `monkeypatch` the pins end with the test."""
    for slot, value in {**d_tree_knobs(), **values}.items():
        model_plan.pin_value(slot, value, monkeypatch)
