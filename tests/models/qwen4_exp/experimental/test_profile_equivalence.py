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
def test_shared_features_are_served(point):
    """A profile asks for exactly the mapped shared features, at the served
    values, plus the always-on ones; nothing else."""
    cfg = NS(additional_config={"model_plan": {"profile": f"agentx-{point}"}})
    env = SERVED_ENV[point]
    want = {
        shared: reference_value(name, env, point)
        for shared, name in plan.SHARED_FEATURES.items()
    }
    assert plan.shared_features(cfg) == {**want, **plan.ALWAYS_SHARED_FEATURES}


# Features the agentx points set that nothing on main reads yet, with the pull
# request that brings each one's reader: a SharedFeatures field (whose PR adds
# the `plan.SHARED_FEATURES` entry), or for the in-step substitution the
# adapter hook it needs. Until then they change nothing.
AWAITING_READER = {
    "VLLM_TPU_SAMPLING_PARAMS_REUSE": 2609,
    "VLLM_TPU_SAMPLING_PARAMS_MEMO": 4076,
    "VLLM_TPU_SAMPLING_COPIES_WHOLE": 4639,
    "VLLM_TPU_SPEC_TAIL_COMPILED": 4077,
    "VLLM_TPU_SUBST_FRESH_IDS": 4641,
    "VLLM_TPU_SUBST_EXTRACT_FUSED": 4642,
    "VLLM_TPU_SEED_COPIES_LATE": 4643,
    "VLLM_TPU_EXTRACT_AFTER_FORWARD": 4644,
    "VLLM_TPU_HOST_TOKEN_LISTS": 4645,
    "VLLM_TPU_PINNED_TOKEN_COPY": 4646,
    "VLLM_TPU_STEADY_DECODE_METADATA": 4078,
    "VLLM_TPU_ZERO_PADDED_SEQ_LENS": 4647,
    "VLLM_TPU_WARM_SPEC_LOGITS_LENGTHS": 4079,
    "VLLM_TPU_DIRECT_DISPATCH": 4651,
    "VLLM_TPU_SUBST_IN_STEP_INPUTS": 4183,
    "VLLM_TPU_REASONING_COUNT_SKIP_TOOLS": 3991,
    "VLLM_TPU_SEGMENT_TOKENIZE": 3992,
    "VLLM_TPU_ENVS_FREEZE": 3995,
    "VLLM_TPU_GIL_SWITCH_INTERVAL_US": 3996,
    "VLLM_TPU_KV_BUDGET_PIN_TOLERANCE": 3997,
    "VLLM_TPU_KV_COORD_TAIL_SCAN": 3999,
    "VLLM_TPU_KV_COORD_GROUP_REPLAY": 3999,
    "VLLM_TPU_PAW_SKIP_FULL": 4003,
    "VLLM_TPU_QSA_DCP_FINE_PREFIX": 3998,
    "VLLM_TPU_QSA_DCP_FINE_PREFIX_SEQ_TAIL": 3998,
    "VLLM_TPU_SPLIT_DIRECT_CALL": 4006,
}


def _unread_features() -> set[str]:
    """The plan features no source under `src/vllm_torchtpu` names, apart
    from the feature tables (`variants.py`) and plan.py; plan.py reads the
    features of its kernel options and shared-feature maps."""
    import pathlib
    import re

    import vllm_torchtpu

    root = pathlib.Path(vllm_torchtpu.__file__).parent
    skip = {
        root / "models/qwen4_exp/experimental" / f for f in ("variants.py", "plan.py")
    }
    text = "\n".join(p.read_text() for p in root.rglob("*.py") if p not in skip)
    read = set(re.findall(r"\b[A-Z][A-Z0-9_]+\b", text))
    for options in plan.KERNEL_OPTIONS.values():
        read.update(options.values())
    read.update(plan.SHARED_FEATURES.values())
    return set(DEFAULTS) - read


def test_unread_features_wait_for_a_numbered_reader():
    """Every plan feature has a reader, or is listed in AWAITING_READER; a
    listed feature that gains a reader leaves the list."""
    assert _unread_features() == set(AWAITING_READER)
