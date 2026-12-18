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
"""Row gating of sequence-parallel MoE: which steps slice their rows."""

import importlib
from types import SimpleNamespace

import pytest
from vllm.distributed import parallel_state

from vllm_torchtpu import envs
from vllm_torchtpu.layers.adapter import sequence_parallel as sp

pytestmark = pytest.mark.cpu_test


def _parallel(dp, tp):
    return SimpleNamespace(data_parallel_size=dp, tensor_parallel_size=tp)


@pytest.fixture
def groups(monkeypatch):
    """Initialized model-parallel groups of a chosen (dp, tp) layout, in an
    engine without a drafter unless a test says otherwise."""
    monkeypatch.setattr(sp, "_HAS_DRAFTER", False)

    def set_layout(dp, tp):
        monkeypatch.setattr(
            parallel_state, "model_parallel_is_initialized", lambda: True
        )
        monkeypatch.setattr(
            parallel_state, "get_dp_group", lambda: SimpleNamespace(world_size=dp)
        )
        monkeypatch.setattr(
            parallel_state, "get_tp_group", lambda: SimpleNamespace(world_size=tp)
        )

    return set_layout


@pytest.fixture
def threshold_512(monkeypatch):
    """The row threshold a model that follows each step's form would use."""
    monkeypatch.setattr(sp, "DEFAULT_MIN_ROWS", 512)


def test_min_rows_defaults_before_the_groups_exist(monkeypatch):
    monkeypatch.setattr(parallel_state, "model_parallel_is_initialized", lambda: False)
    assert sp.min_rows() == sp.DEFAULT_MIN_ROWS == 0


def test_a_small_step_stays_sliced_until_a_model_follows_the_form(groups, monkeypatch):
    """No model reads a step's form yet, so a 16-row sequence-parallel step
    must stay sliced: the model slices it, and the communicator must not treat
    it as replicated."""
    groups(1, 8)
    monkeypatch.setattr(envs, "TPU_MOE_SEQUENCE_PARALLEL", True)
    monkeypatch.setattr(sp, "_ACTIVE", False)
    assert sp.step_is_sequence_parallel(16) is True
    sp.set_active(sp.step_is_sequence_parallel(16))
    assert sp.rows_are_replicated(True) is False


@pytest.mark.parametrize("layout", [(1, 8), (4, 2), (2, 4)])
def test_every_layout_uses_the_default_until_a_model_follows_the_form(groups, layout):
    groups(*layout)
    assert sp.min_rows() == sp.DEFAULT_MIN_ROWS
    assert sp.min_rows(_parallel(*layout)) == sp.DEFAULT_MIN_ROWS


def test_a_layout_entry_applies_to_that_layout_only(groups, monkeypatch):
    monkeypatch.setattr(sp, "_FOLLOWS_STEP_FORM", True)
    monkeypatch.setitem(sp._MIN_ROWS_BY_LAYOUT, (2, 4), 96)
    groups(2, 4)
    assert sp.min_rows() == 96
    groups(2, 2)
    assert sp.min_rows() == sp.STEP_FORM_MIN_ROWS
    # An explicit parallel config wins over the process's groups.
    assert sp.min_rows(_parallel(2, 4)) == 96


@pytest.mark.parametrize(
    "layout,threshold", [((4, 2), 64), ((1, 8), 512), ((2, 4), 512), ((1, 2), 512)]
)
def test_a_model_that_follows_the_form_raises_the_threshold(
    groups, monkeypatch, layout, threshold
):
    """The Qwen3.5 decode crossovers: 64 rows at DP4 x TP2, 512 at TP8 and on
    unlisted layouts. Before a model follows the form, every layout keeps 0."""
    groups(*layout)
    monkeypatch.setattr(sp, "_FOLLOWS_STEP_FORM", False)
    assert sp.min_rows() == 0
    sp.follow_step_form()
    assert sp.follows_step_form()
    assert sp.min_rows() == threshold
    assert sp.min_rows(_parallel(*layout)) == threshold


@pytest.mark.parametrize("layout,threshold", [((4, 2), 64), ((1, 8), 512)])
def test_with_a_drafter_the_threshold_waits_for_the_draft_form_record(
    groups, monkeypatch, layout, threshold
):
    """A drafter's forward and MoE read the last recorded step form. Until its
    proposer records each draft forward's form (DRAFT_RECORDS_STEP_FORM), an
    engine with a drafter keeps every sequence-parallel step sliced, as on
    main; with the record the layout's threshold applies, and without a
    drafter it applies as before."""
    groups(*layout)
    monkeypatch.setattr(envs, "TPU_MOE_SEQUENCE_PARALLEL", True)
    monkeypatch.setattr(sp, "_FOLLOWS_STEP_FORM", True)
    monkeypatch.setattr(sp, "DRAFT_RECORDS_STEP_FORM", False)
    sp.set_has_drafter(True)
    assert not sp.gates_rows()
    assert sp.min_rows() == sp.min_rows(_parallel(*layout)) == 0
    # A small step stays sliced.
    assert sp.step_is_sequence_parallel(4)
    monkeypatch.setattr(sp, "DRAFT_RECORDS_STEP_FORM", True)
    assert sp.gates_rows()
    assert sp.min_rows() == sp.min_rows(_parallel(*layout)) == threshold
    assert not sp.step_is_sequence_parallel(threshold - 1)
    monkeypatch.setattr(sp, "DRAFT_RECORDS_STEP_FORM", False)
    sp.set_has_drafter(False)
    assert sp.min_rows() == threshold


@pytest.mark.parametrize(
    "chunk_size,fp8_all_gather", [(1024, False), (0, True), (1024, True)]
)
def test_moe_collectives_that_ignore_the_replicated_form_keep_every_step_sliced(
    groups, monkeypatch, chunk_size, fp8_all_gather
):
    """The FP8 MoE's chunk pipeline and FP8 all-gather gather a sequence-
    parallel layer's rows over the whole EP group and size their chunks for a
    sliced step, so with either on no step runs replicated: the threshold
    stays 0, as on main."""
    from vllm_torchtpu.layers.adapter.pipelined_fused_moe import (
        calculate_moe_chunks,
    )

    groups(1, 8)
    monkeypatch.setattr(envs, "TPU_MOE_SEQUENCE_PARALLEL", True)
    monkeypatch.setattr(sp, "_FOLLOWS_STEP_FORM", True)
    monkeypatch.setattr(envs, "TPU_MOE_COLLECTION_CHUNK_SIZE", chunk_size)
    monkeypatch.setattr(envs, "TPU_MOE_FP8_ALL_GATHER", fp8_all_gather)
    assert not sp.moe_dispatch_follows_step_form()
    assert not sp.gates_rows()
    assert sp.min_rows() == sp.min_rows(_parallel(1, 8)) == 0
    assert sp.step_is_sequence_parallel(320)
    # Why: a replicated 320-row step at TP8 has no valid chunk count for a
    # 1024-row chunk; its sliced form (40 rows per rank) is one chunk.
    with pytest.raises(ValueError, match="not divisible"):
        calculate_moe_chunks(320, 8, 1024)
    assert calculate_moe_chunks(320 // 8, 8, 1024) == (1, 40)

    monkeypatch.setattr(envs, "TPU_MOE_COLLECTION_CHUNK_SIZE", 0)
    monkeypatch.setattr(envs, "TPU_MOE_FP8_ALL_GATHER", False)
    assert sp.moe_dispatch_follows_step_form()
    assert sp.gates_rows()
    assert sp.min_rows() == 512
    assert not sp.step_is_sequence_parallel(320)


@pytest.mark.parametrize("fp8_all_gather", [False, True])
@pytest.mark.parametrize("chunk_size", [-1, 0, 1, 512, 1024, 16384])
def test_moe_dispatch_form_is_the_negation_of_the_fp8_moes_collectives_gate(
    monkeypatch, chunk_size, fp8_all_gather
):
    """Over every chunk size and FP8 all-gather setting, the row gating's MoE
    condition is the negation of the FP8 MoE's own gate
    (`fp8.moe_owns_collectives`), which sends its layers to
    pipelined_fused_moe_gmm: no chunk size above 0 and no FP8 all-gather."""
    from vllm_torchtpu.layers.adapter.quantization import fp8

    monkeypatch.setattr(envs, "TPU_MOE_COLLECTION_CHUNK_SIZE", chunk_size)
    monkeypatch.setattr(envs, "TPU_MOE_FP8_ALL_GATHER", fp8_all_gather)
    follows = sp.moe_dispatch_follows_step_form()
    assert follows is (not fp8.moe_owns_collectives())
    assert follows is (chunk_size <= 0 and not fp8_all_gather)


@pytest.mark.parametrize("owns", [False, True])
def test_moe_dispatch_form_asks_the_fp8_moe(monkeypatch, owns):
    """The row gating asks the FP8 MoE's gate instead of repeating its
    conditions, so a condition that gate gains also keeps every
    sequence-parallel step sliced."""
    from vllm_torchtpu.layers.adapter.quantization import fp8

    monkeypatch.setattr(envs, "TPU_MOE_COLLECTION_CHUNK_SIZE", 0)
    monkeypatch.setattr(envs, "TPU_MOE_FP8_ALL_GATHER", False)
    monkeypatch.setattr(fp8, "moe_owns_collectives", lambda: owns)
    assert sp.moe_dispatch_follows_step_form() is (not owns)


@pytest.mark.parametrize(
    "enabled,rows,expected",
    [(True, 511, False), (True, 512, True), (True, 4096, True), (False, 4096, False)],
)
@pytest.mark.usefixtures("threshold_512")
def test_step_is_sequence_parallel_from_the_row_count(
    groups, monkeypatch, enabled, rows, expected
):
    groups(1, 8)
    monkeypatch.setattr(envs, "TPU_MOE_SEQUENCE_PARALLEL", enabled)
    assert sp.step_is_sequence_parallel(rows) is expected


@pytest.mark.parametrize("active", [True, False])
def test_set_active_decides_sliced_versus_replicated(monkeypatch, active):
    monkeypatch.setattr(sp, "_ACTIVE", not active)
    sp.set_active(active)
    assert sp.is_active() is active
    assert sp.rows_are_replicated(True) is not active
    # A layer that is not sequence-parallel never sees replicated rows.
    assert not sp.rows_are_replicated(False)


def test_before_any_step_is_recorded_the_rows_are_sliced():
    """A forward traced before the runner records a step's form (or by a
    caller that records none) takes main's sliced path."""
    fresh = importlib.reload(sp)
    assert fresh.is_active() is True
    assert fresh.rows_are_replicated(True) is False


def test_fp8_gather_is_always_on():
    assert sp.fp8_gather() is True
