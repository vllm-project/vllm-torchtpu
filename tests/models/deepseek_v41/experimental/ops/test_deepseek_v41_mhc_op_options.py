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
"""The shifted-mHC op's plan options: the reference defaults, set by `configure`."""

import pytest

from vllm_torchtpu.models.deepseek_v41.experimental.kernels.mhc import (
    shifted_post_pre_rms,
)
from vllm_torchtpu.models.deepseek_v41.experimental.ops import deepseek_v41_mhc_op


def test_defaults_resident_gates_and_early_prep():
    assert deepseek_v41_mhc_op._gate_layout() == {
        "early_prep": True,
        "unpadded_gates": True,
        "gate_input_mode": shifted_post_pre_rms.GateInputMode.COMPILER,
    }


def test_configure_sets_the_gate_layout(monkeypatch):
    monkeypatch.setattr(
        deepseek_v41_mhc_op, "_OPTIONS", dict(deepseek_v41_mhc_op._OPTIONS)
    )
    deepseek_v41_mhc_op.configure(
        TPU_DEEPSEEK_V41_MHC_EARLY_PREP=False,
        TPU_DEEPSEEK_V41_MHC_RESIDENT_GATES=False,
    )
    assert deepseek_v41_mhc_op._gate_layout() == {"early_prep": False}


def test_configure_rejects_unknown_options():
    with pytest.raises(ValueError, match="unknown options"):
        deepseek_v41_mhc_op.configure(TPU_DEEPSEEK_V41_NO_SUCH_OPTION=True)
