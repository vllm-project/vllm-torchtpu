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
"""Decode megakernel: the engine's MoE layout follows the key's expert layout.

The key's config states its experts' EP x TP; the platform refuses an engine
whose parallel config and TPU_MOE_EP_TP_SIZE build another layout before the
weights load, and the program op refuses at bind when the expert layers were
built in another layout. CPU only.
"""

import json
import types

import pytest
import torch

from vllm_torchtpu.runner import mk_moe_form as MF

EP_KEY = {"rows": 16, "ranks": 8, "ep": 2, "etp": 4}
TP_KEY = {"rows": 16, "ranks": 8, "ep": 1, "etp": 8}


def _pc(ep: bool, tp: int = 8, dp: int = 1):
    return types.SimpleNamespace(
        enable_expert_parallel=ep, tensor_parallel_size=tp, data_parallel_size=dp
    )


@pytest.fixture
def moe_env(monkeypatch):
    for k in ("TPU_MOE_EP_TP_SIZE", "TPU_MOE_HIERARCHICAL_EP"):
        monkeypatch.delenv(k, raising=False)
    return monkeypatch


def test_the_key_states_its_expert_layout():
    assert MF.key_form(EP_KEY, "k") == (2, 4)
    assert MF.key_form(TP_KEY, "k") == (1, 8)
    with pytest.raises(ValueError, match="states no expert layout"):
        MF.key_form({"rows": 16}, "k")
    with pytest.raises(ValueError, match="EP 2 x TP 8 does not cover its 8 ranks"):
        MF.key_form(dict(EP_KEY, etp=8), "k")


def test_the_buckets_configs_state_one_layout(tmp_path):
    for rows in (8, 16):
        (tmp_path / f"c-r{rows}.json").write_text(json.dumps(dict(EP_KEY, rows=rows)))
    paths = MF.config_paths(str(tmp_path / "c-r{rows}.json"), [8, 16])
    assert paths == [str(tmp_path / "c-r8.json"), str(tmp_path / "c-r16.json")]
    assert MF.keys_form(paths) == ((2, 4), paths[0])
    assert MF.config_paths("/a/c.json", [8, 16]) == ["/a/c.json"]
    assert MF.keys_form([str(tmp_path / "none.json")]) is None
    (tmp_path / "c-r8.json").write_text(json.dumps(dict(TP_KEY, rows=8)))
    with pytest.raises(ValueError, match="different expert layouts"):
        MF.keys_form(paths)


def test_the_engine_layout_its_parallel_config_builds(moe_env):
    assert MF.planned_form(_pc(False)) == ((1, 8), "no --enable-expert-parallel")
    assert MF.planned_form(_pc(True))[0] == (8, 1)
    moe_env.setenv("TPU_MOE_EP_TP_SIZE", "4")
    form, how = MF.planned_form(_pc(True))
    assert form == (2, 4) and "TPU_MOE_EP_TP_SIZE=4" in how
    # (the split needs expert parallelism; without it the experts stay TP)
    assert MF.planned_form(_pc(False))[0] == (1, 8)
    moe_env.setenv("TPU_MOE_EP_TP_SIZE", "3")
    assert MF.planned_form(_pc(True))[0] == (8, 1)
    moe_env.delenv("TPU_MOE_EP_TP_SIZE")
    moe_env.setenv("TPU_MOE_HIERARCHICAL_EP", "1")
    assert MF.planned_form(_pc(True)) is None


def test_a_mismatch_is_refused_naming_both_layouts_and_the_args():
    assert MF.refusal((2, 4), "k.json", (2, 4), "x") is None
    why = MF.refusal((2, 4), "k.json", (1, 8), "no --enable-expert-parallel")
    assert "EP 2 x TP 4 (k.json)" in why and "EP 1 x TP 8" in why
    assert "--enable-expert-parallel and TPU_MOE_EP_TP_SIZE=4" in why
    why = MF.refusal((1, 8), "k.json", (2, 4), "x")
    assert why.endswith("takes no --enable-expert-parallel")


class _Experts(torch.nn.Module):
    def __init__(self, use_ep, ep, tp):
        super().__init__()
        par = types.SimpleNamespace(use_ep=use_ep, ep_size=ep, tp_size=tp)
        self.moe_config = types.SimpleNamespace(moe_parallel_config=par)


def _backbone(*experts):
    bb = torch.nn.Module()
    bb.layers = torch.nn.ModuleList(experts)
    return bb


def test_the_built_layout_comes_from_the_expert_layers():
    assert MF.built_form(_backbone(_Experts(True, 2, 4), _Experts(True, 2, 4))) == (
        2,
        4,
    )
    # (without expert parallelism vLLM keeps ep_size 1 and the TP over all)
    assert MF.built_form(_backbone(_Experts(False, 1, 8))) == (1, 8)
    assert MF.built_form(_backbone(torch.nn.Linear(2, 2))) is None
    assert MF.built_form(None) is None
    with pytest.raises(ValueError, match="different MoE layouts"):
        MF.built_form(_backbone(_Experts(True, 2, 4), _Experts(False, 1, 8)))


def test_the_program_op_refuses_at_bind_on_the_layers_built():
    from vllm_torchtpu.runner import mk_program as MP

    op = MP.ProgramOp()
    op.config_path = "engine-config-r16.json"
    with pytest.raises(ValueError, match=r"the engine's MoE is EP 1 x TP 8"):
        op.moe_form_check(_backbone(_Experts(False, 1, 8)), EP_KEY)
    op.moe_form_check(_backbone(_Experts(True, 2, 4)), EP_KEY)
    assert op.info["moe_form"] == "EP 2 x TP 4"
    op.moe_form_check(_backbone(torch.nn.Linear(2, 2)), EP_KEY)
    assert op.info["moe_form"] == "no expert layer states its MoE layout"


def test_the_platform_refuses_before_the_weights_load(tmp_path, moe_env):
    from vllm_torchtpu.platforms import tpu_platform as TP

    (tmp_path / "c-r16.json").write_text(json.dumps(EP_KEY))
    moe_env.setenv("TPU_MK_PROGRAM_CONFIG", str(tmp_path / "c-r{rows}.json"))
    moe_env.setenv("TPU_MK_ENGINE_ROWS", "16")
    cfg = types.SimpleNamespace(parallel_config=_pc(False))
    # The EP2xTP4 key on an engine whose experts are TP8.
    with pytest.raises(ValueError, match="TPU_MOE_EP_TP_SIZE=4"):
        TP._mk_moe_form_check(cfg)
    moe_env.setenv("TPU_MOE_EP_TP_SIZE", "4")
    cfg = types.SimpleNamespace(parallel_config=_pc(True))
    TP._mk_moe_form_check(cfg)
    # A config not on this host is left to the op's own refusal at bind.
    moe_env.setenv("TPU_MK_PROGRAM_CONFIG", str(tmp_path / "none-r{rows}.json"))
    TP._mk_moe_form_check(types.SimpleNamespace(parallel_config=_pc(False)))
