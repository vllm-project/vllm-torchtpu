# SPDX-License-Identifier: Apache-2.0
"""VLLM_TPU_QSA_SEL_DUMP: the schedule counts from served verify steps."""

import types

import numpy as np

from vllm_torchtpu.models.vllm.qwen4_exp import selection_dump


def test_schedule_skips_the_spec_decode_warmup(monkeypatch):
    monkeypatch.setenv("VLLM_TPU_QSA_SEL_DUMP", "64")
    monkeypatch.setenv("VLLM_TPU_QSA_SEL_DUMP_AT", "30:5:1")
    monkeypatch.setattr(
        selection_dump, "_state", {"first": None, "due": None, "taken": 0, "busy": False}
    )
    clock = [100.0]
    monkeypatch.setattr(selection_dump.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(selection_dump, "_tp_rank", lambda: 1)
    qsl = np.arange(17, dtype=np.int32) * 4
    runner = types.SimpleNamespace(query_start_loc_np=qsl, in_spec_warmup=True)
    selection_dump.after_forward(runner, 16, 0)
    assert selection_dump._state["first"] is None
    runner.in_spec_warmup = False
    clock[0] = 500.0
    selection_dump.after_forward(runner, 16, 0)
    assert selection_dump._state["first"] == 500.0
    assert selection_dump._state["due"] == 530.0
    clock[0] = 530.0
    selection_dump.after_forward(runner, 16, 0)
    assert selection_dump._state["taken"] == 1
