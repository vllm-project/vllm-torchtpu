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
"""The agentx profiles hold exactly the TPU_MINIMAX_M3_* values their baseline
recipes set (fixtures/recipe_knobs.json, taken from the rendered recipe
environments); every knob a recipe left unset is at its default."""

import json
from pathlib import Path

import pytest

from tests.models.minimax_m3.experimental.test_plan import _config
from vllm_torchtpu.models.minimax_m3.experimental import plan, profiles, variants

_FIXTURE = Path(__file__).parent / "fixtures" / "recipe_knobs.json"
_RECIPES = json.loads(_FIXTURE.read_text())
_PROFILES = sorted(k for k in _RECIPES if not k.startswith("_"))
_PREFIX = plan.LEGACY_ENV_PREFIX


def test_fixture_names_the_agentx_profiles():
    assert _PROFILES == [
        "agentx-disagg-decode",
        "agentx-disagg-prefill",
        "agentx-mixed",
    ]
    assert set(_PROFILES) <= set(profiles.PROFILES)


@pytest.mark.parametrize("name", _PROFILES)
@pytest.mark.parametrize("dcp", [1, 2, 4])
def test_profile_knobs_equal_the_recipe(name, dcp):
    got = plan.knob_values(
        _config(dcp=dcp, additional={"model_plan": {"profile": name}})
    )
    recipe = {env[len(_PREFIX) :].lower(): text for env, text in _RECIPES[name].items()}
    assert set(recipe) <= set(variants.KNOBS), sorted(set(recipe) - set(variants.KNOBS))
    want = {slot: knob.parse(recipe.get(slot)) for slot, knob in variants.KNOBS.items()}
    diff = {s: (got[s], want[s]) for s in want if got[s] != want[s]}
    assert not diff, diff


def test_default_profile_is_every_default():
    got = plan.knob_values(_config())
    assert got == {slot: knob.default for slot, knob in variants.KNOBS.items()}


def test_unread_recipe_variables_are_not_knobs():
    """Variables a recipe sets that no code reads (no-ops before the move)."""
    for env in _RECIPES["_not_read_by_code"]:
        assert env[len(_PREFIX) :].lower() not in variants.KNOBS
