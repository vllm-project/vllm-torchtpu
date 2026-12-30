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
"""The model-owned proposer builds the fused MTP draft loop only when the plan
sets VLLM_TPU_FUSED_DRAFT_LOOP (every served agentx profile does)."""

import contextlib
from types import SimpleNamespace

import pytest

import vllm_torchtpu.models.qwen4_exp.experimental.spec_decode.eagle3 as e3
from tests.models.qwen4_exp.experimental.qwen38_test_utils import set_features
from tests.models.qwen4_exp.experimental.spec_decode.eagle3_copy_utils import (
    make_proposer,
)
from vllm_torchtpu.models.qwen4_exp.experimental import plan, profiles
from vllm_torchtpu.models.qwen4_exp.experimental.spec_decode import (
    mtp_fused_loop,
)


def test_every_served_profile_sets_the_fused_draft_loop():
    for name in profiles.PROFILES:
        cfg = SimpleNamespace(additional_config={"model_plan": {"profile": name}})
        assert plan.features(plan.resolve_plan(cfg))["VLLM_TPU_FUSED_DRAFT_LOOP"]


@pytest.mark.parametrize("enabled", [True, False])
def test_fused_loop_follows_the_plan(monkeypatch, enabled):
    proposer = make_proposer(method="mtp")
    proposer.draft_model = SimpleNamespace(
        draft_id_to_target_id=None, _dynamic_arg_dims={"input_ids": 0}
    )
    proposer.speculative_config.num_speculative_tokens = 3
    proposer.runner = SimpleNamespace(mesh=object())
    proposer.draft_vllm_config = object()
    built = []

    def fake_build(**kwargs):
        built.append(kwargs)
        return object()

    monkeypatch.setattr(mtp_fused_loop, "build_mtp_fused_loop", fake_build)
    monkeypatch.setattr(e3, "set_model_tag", lambda _tag: contextlib.nullcontext())
    monkeypatch.setattr(e3, "set_current_vllm_config", contextlib.nullcontext)
    monkeypatch.setattr(
        e3, "set_vllm_model_wrapper_context", lambda **_kw: contextlib.nullcontext()
    )
    set_features(monkeypatch, VLLM_TPU_FUSED_DRAFT_LOOP=enabled)

    proposer._build_mtp_fused_loop()

    if enabled:
        assert proposer._mtp_fused_loop is not None
        assert [b["num_steps"] for b in built] == [2]
        assert built[0]["prefix"] == "mtp_fused_loop_k3"
    else:
        assert proposer._mtp_fused_loop is None and not built
