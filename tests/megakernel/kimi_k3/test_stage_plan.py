# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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
"""The K3 prefill's pipeline stage plans: PP4 pinned, PP8 coverage and
per-stage mix, and the hand-offs each depth needs."""

import pytest
import torch

from vllm_torchtpu.megakernel.kimi_k3.kernels import dspark, prefill_stage
from vllm_torchtpu.megakernel.kimi_k3.kernels.prefill_stage import (
    stage_group_options,
    stage_layers,
    stage_plan,
)
from vllm_torchtpu.megakernel.kimi_k3.layout import KDA, MLA
from vllm_torchtpu.megakernel.kimi_k3.stage import (
    HANDOFF_SNAPSHOTS,
    KimiPrefillStage,
    _StageRequest,
    handoff_snapshots,
    handoff_taps,
)

pytestmark = pytest.mark.cpu_test

PP4 = [
    {
        "first": 0,
        "last": 24,
        "slots": {"layer": (0, 24), "kda": (0, 18), "mla": (0, 6), "moe": (0, 23)},
        "groups": (0, 1, 2, 3, 4, 5),
        "final": False,
        "kda_layers": 18,
        "mla_layers": 6,
    },
    {
        "first": 24,
        "last": 48,
        "slots": {"layer": (24, 48), "kda": (18, 36), "mla": (6, 12), "moe": (23, 47)},
        "groups": (6, 7, 8, 9, 10, 11),
        "final": False,
        "kda_layers": 18,
        "mla_layers": 6,
    },
    {
        "first": 48,
        "last": 72,
        "slots": {"layer": (48, 72), "kda": (36, 54), "mla": (12, 18), "moe": (47, 71)},
        "groups": (12, 13, 14, 15, 16, 17),
        "final": False,
        "kda_layers": 18,
        "mla_layers": 6,
    },
    {
        "first": 72,
        "last": 93,
        "slots": {"layer": (72, 93), "kda": (54, 69), "mla": (18, 24), "moe": (71, 92)},
        "groups": (18, 19, 20, 21, 22),
        "final": True,
        "kda_layers": 15,
        "mla_layers": 6,
    },
]


def test_pp4_plan_is_pinned():
    assert stage_layers() == stage_layers(4) == ((0, 24), (24, 48), (48, 72), (72, 93))
    assert [stage_plan(s) for s in range(4)] == PP4
    assert [stage_plan(s, 4) for s in range(4)] == PP4
    assert handoff_snapshots(stage_plan(3, 4)["first"]) == HANDOFF_SNAPSHOTS == 6
    # The ring lives in the PP4 last stage's KDA layers.
    assert PP4[3]["kda_layers"] == dspark.RING_STATE_LAYERS


@pytest.mark.parametrize("stages", [4, 8])
def test_plan_covers_every_layer_once(stages):
    plans = [stage_plan(s, stages) for s in range(stages)]
    assert plans[0]["first"] == 0 and plans[-1]["last"] == 93
    for a, b in zip(plans, plans[1:]):
        assert a["last"] == b["first"]
        assert a["slots"]["kda"][1] == b["slots"]["kda"][0]
        assert a["slots"]["mla"][1] == b["slots"]["mla"][0]
        assert a["slots"]["moe"][1] == b["slots"]["moe"][0]
    groups = [g for p in plans for g in p["groups"]]
    assert groups == list(range(23))
    assert sum(p["kda_layers"] for p in plans) == len(KDA) == 69
    assert sum(p["mla_layers"] for p in plans) == len(MLA) == 24
    assert [p["final"] for p in plans] == [False] * (stages - 1) + [True]
    for p in plans:
        layers = range(p["first"], p["last"])
        assert p["kda_layers"] == sum(i in KDA for i in layers)
        assert p["mla_layers"] == sum(i in MLA for i in layers)
        # Stages hold whole 4-layer groups (MLA pools with their KDA layers).
        assert p["first"] % 4 == 0


def test_pp8_plan():
    plans = [stage_plan(s, 8) for s in range(8)]
    assert [(p["first"], p["last"]) for p in plans] == [
        (0, 12),
        (12, 24),
        (24, 36),
        (36, 48),
        (48, 60),
        (60, 72),
        (72, 84),
        (84, 93),
    ]
    assert [p["kda_layers"] for p in plans] == [9] * 7 + [6]
    assert [p["mla_layers"] for p in plans] == [3] * 8
    assert [len(p["groups"]) for p in plans] == [3] * 7 + [2]
    last = plans[-1]
    assert last["groups"] == (21, 22) and last["final"]
    assert last["slots"]["mla"] == (21, 24) and last["slots"]["moe"] == (83, 92)
    # The last stage starts at layer 84: it takes snapshot 7 itself.
    assert handoff_snapshots(last["first"]) == 7
    # Six KDA layers cannot hold the DSpark ring (stage.py raises for it).
    assert last["kda_layers"] < dspark.RING_STATE_LAYERS
    assert (
        last["kda_layers"] * dspark.RING_BLOCK_ROWS
        < dspark.ring_rows(dspark.DraftConfig()) // 2 + 1
    )


def test_unsupported_depth():
    with pytest.raises(NotImplementedError, match="4 or 8"):
        stage_layers(6)


@pytest.mark.parametrize(
    "stages,taps,handed",
    [
        # K3's MLA draft: layer 3 (group 0) rides to the last stage, 90 is its own.
        (4, (3, 90), {3}),
        (8, (3, 90), {3}),
        # K3.1's ring taps: on the PP4 last stage; under PP8 76 and 80 are stage 6's.
        (4, (76, 80, 88), set()),
        (8, (76, 80, 88), {76, 80}),
    ],
)
def test_handoff_taps(stages, taps, handed):
    entries = handoff_taps(taps, stage_plan(stages - 1, stages))
    assert set(entries.values()) == handed
    assert all(name == f"draft_tap_{layer}" for name, layer in entries.items())


def test_stacked_states_equal_the_cat_of_slot_views():
    src = (torch.randn(1, 3, 8, 4, 2), torch.randn(1, 3, 8, 2).bfloat16())
    picks = [5, None, 0]
    pick = KimiPrefillStage._slot_state
    states = [
        _StageRequest("r", 0, None if s is None else pick(*src, s)) for s in picks
    ]
    zeros = (torch.zeros_like(x[:, :, :4]) for x in src)
    got = KimiPrefillStage._stack_states(states, *zeros)
    for g, x in zip(got, src, strict=True):
        rows = [x[:, :, s : s + 1] if s is not None else 0 * x[:, :, :1] for s in picks]
        want = torch.cat([*rows, 0 * x[:, :, :1]], dim=2)
        assert g.dtype == want.dtype and torch.equal(g, want)


def test_stage_group_options(monkeypatch):
    for name in ("OPTIMIZATION_LEVEL", "MEMORY_FITTING_LEVEL"):
        monkeypatch.setattr(prefill_stage, f"STAGE_GROUP_{name}", "")
    monkeypatch.setattr(prefill_stage, "STAGE_GROUP_SCOPED_VMEM_KIB", 0)
    monkeypatch.setattr(prefill_stage, "STAGE_GROUP_DISABLED_PASSES", "")
    assert stage_group_options(8192) == {}
    monkeypatch.setattr(prefill_stage, "STAGE_GROUP_OPTIMIZATION_LEVEL", "O2")
    monkeypatch.setattr(prefill_stage, "STAGE_GROUP_SCOPED_VMEM_KIB", 32768)
    assert stage_group_options(8192) == {
        "xla_optimization_level": "O2",
        "xla_tpu_scoped_vmem_limit_kib": "32768",
    }
    assert stage_group_options(4096) == {}
    passes = "bfloat16-propagation"
    monkeypatch.setattr(prefill_stage, "STAGE_GROUP_DISABLED_PASSES", passes)
    assert stage_group_options(8192)["xla_disable_hlo_passes"] == passes
