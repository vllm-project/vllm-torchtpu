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
"""Each agentx profile serves exactly what the served reference computed from
that concurrency's environment (`served_reference`)."""

from types import SimpleNamespace as NS

import pytest

# TODO(DRZDONG): drop this guard once #3990 is on main. Until then the shared code this
# module needs is missing there and the module is skipped.
try:
    from vllm_torchtpu import model_features  # noqa: F401
except ImportError:
    pytest.skip(
        "needs #3990 (not on main yet)",
        allow_module_level=True,
    )

from tests.models.qwen4_exp.experimental.served_reference import (
    PARSERS,
    SERVED_ENV,
    reference_value,
)
from vllm_torchtpu.models.qwen4_exp.experimental import plan
from vllm_torchtpu.models.qwen4_exp.experimental.variants import DEFAULTS

# The served --additional-config qwen4_exp.engram_config.cpu_offload per point.
_CPU_OFFLOAD = {"c1": False, "c4": False, "c8": False, "c16": False, "c32": False}


@pytest.fixture(autouse=True)
def _unbind(monkeypatch):
    monkeypatch.setattr(plan, "configure_kernels", lambda **kw: None)
    plan.unbind()
    yield
    plan.unbind()


def test_every_feature_has_a_reference_read():
    assert set(PARSERS) == set(DEFAULTS)


def test_defaults_are_the_reference_with_nothing_set():
    assert {n: reference_value(n, {}) for n in DEFAULTS} == DEFAULTS


@pytest.mark.parametrize("point", sorted(SERVED_ENV, key=lambda c: int(c[1:])))
def test_profile_serves_the_reference_values(point):
    offload = _CPU_OFFLOAD.get(point, True)
    plan.bind(
        NS(
            additional_config={
                "model_plan": {"profile": f"agentx-{point}"},
                "qwen4_exp": {"engram_config": {"cpu_offload": offload}},
            }
        )
    )
    env = SERVED_ENV[point]
    want = {name: reference_value(name, env, point) for name in PARSERS}
    got = {name: plan.value(name) for name in PARSERS}
    diff = {n: (got[n], want[n]) for n in PARSERS if got[n] != want[n]}
    assert not diff, f"{point}: feature (plan, reference): {diff}"
    assert plan.value("PLE_CPU_OFFLOAD") is offload


@pytest.mark.parametrize("point", sorted(SERVED_ENV, key=lambda c: int(c[1:])))
def test_shared_features_are_valid_and_served(point):
    from vllm_torchtpu.model_features import SharedFeatures

    cfg = NS(additional_config={"model_plan": {"profile": f"agentx-{point}"}})
    asked = plan.shared_features(cfg)
    SharedFeatures(**asked)  # known names, right types
    env = SERVED_ENV[point]
    for shared, name in plan.SHARED_FEATURES.items():
        assert asked[shared] == reference_value(name, env, point), (point, shared)
