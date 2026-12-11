# SPDX-License-Identifier: Apache-2.0
"""TPU_MINIMAX_M3_MK_BACKBONE_DEBUG_STEPS: the runner logs the first N small
steps' layout (rows per request, request_distribution, seq_lens) and stops."""
import logging
from types import SimpleNamespace

import numpy as np
import torch

from vllm_torchtpu.compilation import tpu_compiler
from vllm_torchtpu.runner import tpu_runner


def _fake(rows):
    qsl = np.zeros(8, np.int32)
    qsl[1:len(rows) + 1] = np.cumsum(rows)
    qsl[len(rows) + 1:] = qsl[len(rows)]
    bt = torch.arange(32).reshape(8, 4)
    return SimpleNamespace(
        query_start_loc_np=qsl,
        seq_lens_np=np.arange(8, dtype=np.int32) * 100,
        _request_distribution_cpu=torch.tensor([0, 2, 3], dtype=torch.int32),
        input_batch=SimpleNamespace(block_table=[SimpleNamespace(get_cpu_tensor=lambda: bt)]),
    )


def test_logs_first_n_small_steps(monkeypatch, caplog):
    monkeypatch.setenv("TPU_MINIMAX_M3_MK_BACKBONE_DEBUG_STEPS", "2")
    assert "TPU_MINIMAX_M3_MK_BACKBONE_DEBUG_STEPS" in tpu_compiler._TPU_COMPILE_ENV_IGNORED
    r = _fake([8, 8, 1])
    step = tpu_runner.TPUModelRunner._mk_debug_step
    with caplog.at_level(logging.WARNING):
        for _ in range(3):
            step(r, 3)
        big = _fake([64, 8])
        step(big, 2)  # > 64 tokens: never logged
    lines = [m for m in caplog.messages if m.startswith("MKDBG")]
    assert len(lines) == 2
    assert "rows=[8, 8, 1]" in lines[0] and "dist=[0, 2, 3]" in lines[0] and "qsl_pad=17" in lines[0]
    assert "bt0=[0, 4, 8]" in lines[0]
