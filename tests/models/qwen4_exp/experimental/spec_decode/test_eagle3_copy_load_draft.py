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
"""The model-owned proposer copy loads a replicated MoE draft with every expert."""

import contextlib
from types import SimpleNamespace

import pytest
from vllm.config import AuxOutputConfig

import vllm_torchtpu.models.qwen4_exp.experimental.spec_decode.eagle3 as e3
from tests.models.qwen4_exp.experimental.spec_decode.eagle3_copy_utils import (
    make_proposer,
)


@pytest.mark.parametrize(
    "draft_tp, target_tp, draft_filter",
    [(1, 8, False), (8, 8, True), (1, 1, True)],
)
def test_replicated_draft_load_disables_ep_weight_filter(
    monkeypatch, draft_tp, target_tp, draft_filter
):
    """`_force_draft_tp1` collapses only the TP group, so a draft replicated
    below target TP must load with `enable_ep_weight_filter` off on its own
    config copy (else every rank keeps TP rank 0's experts). The target config
    keeps the filter; sharded and target-TP1 drafts keep it too."""
    proposer = make_proposer(draft_tp=draft_tp, target_tp=target_tp, method="mtp")
    proposer.vllm_config.parallel_config.enable_ep_weight_filter = True
    proposer.runner = SimpleNamespace(mesh=object())
    proposer.vllm_config.load_config = object()
    proposer.vllm_config.compilation_config = SimpleNamespace(
        inductor_compile_config={}
    )
    proposer.speculative_config.draft_model_config = SimpleNamespace(runner_type=None)
    active = [None]
    observed = {}

    @contextlib.contextmanager
    def fake_set_current_vllm_config(cfg):
        prev, active[0] = active[0], cfg
        try:
            yield
        finally:
            active[0] = prev

    class Loader:
        def load_model(self, *, vllm_config, model_config):
            observed["current"] = active[0]
            observed["arg"] = vllm_config
            return object()

    monkeypatch.setattr(e3, "get_model_loader", lambda _cfg: Loader())
    monkeypatch.setattr(e3, "set_model_tag", lambda _tag: contextlib.nullcontext())
    monkeypatch.setattr(e3, "set_current_vllm_config", fake_set_current_vllm_config)
    monkeypatch.setattr(
        e3, "set_vllm_model_wrapper_context", lambda **_kw: contextlib.nullcontext()
    )
    monkeypatch.setattr(e3, "_force_draft_tp1", lambda: contextlib.nullcontext())

    proposer._load_draft_model()

    assert observed["current"] is observed["arg"] is proposer.draft_vllm_config
    assert observed["current"].parallel_config.enable_ep_weight_filter is draft_filter
    assert proposer.vllm_config.parallel_config.enable_ep_weight_filter is True


def test_draft_loads_with_routed_experts_off(monkeypatch):
    """The draft loads with routed-experts capture off, so its fused EP layers
    do not compute expert ids that nothing reads. The target keeps it on."""
    proposer = make_proposer(draft_tp=1, target_tp=8, method="mtp")
    proposer.vllm_config.aux_output_config = AuxOutputConfig(
        enable_return_routed_experts=True
    )
    proposer.runner = SimpleNamespace(mesh=object())
    proposer.vllm_config.load_config = object()
    proposer.vllm_config.compilation_config = SimpleNamespace(
        inductor_compile_config={}
    )
    proposer.speculative_config.draft_model_config = SimpleNamespace(runner_type=None)
    active = [None]
    observed = {}

    @contextlib.contextmanager
    def fake_set_current_vllm_config(cfg):
        prev, active[0] = active[0], cfg
        try:
            yield
        finally:
            active[0] = prev

    class Loader:
        def load_model(self, *, vllm_config, model_config):
            # The fused EP op reads the flag from the current config here.
            observed["enabled"] = active[0].aux_output_config.enabled
            return object()

    monkeypatch.setattr(e3, "get_model_loader", lambda _cfg: Loader())
    monkeypatch.setattr(e3, "set_model_tag", lambda _tag: contextlib.nullcontext())
    monkeypatch.setattr(e3, "set_current_vllm_config", fake_set_current_vllm_config)
    monkeypatch.setattr(
        e3, "set_vllm_model_wrapper_context", lambda **_kw: contextlib.nullcontext()
    )
    monkeypatch.setattr(e3, "_force_draft_tp1", lambda: contextlib.nullcontext())

    proposer._load_draft_model()

    assert observed["enabled"] is False
    assert proposer.vllm_config.aux_output_config.enabled
