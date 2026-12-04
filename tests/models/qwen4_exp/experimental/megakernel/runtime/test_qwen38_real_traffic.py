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
"""`_real_traffic` decides from the runner's host-side counts, never the device tensor."""

import types

import numpy as np
import pytest
import torch

# TODO(DRZDONG): drop this guard once #2608, #2627 are on main. Until then the shared
# code this module needs is missing there and the module is skipped.
try:
    from vllm_torchtpu.compilation.graph_fingerprint import (
        mark_rank_dependent,  # noqa: F401
    )
    from vllm_torchtpu.worker import cpu_pinning  # noqa: F401
except ImportError:
    pytest.skip(
        "needs #2608, #2627 (not on main yet)",
        allow_module_level=True,
    )

from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.runtime import (
    qwen38_driver as drv,
)


def test_host_counts_win_over_the_device_tensor():
    runner = types.SimpleNamespace(
        input_batch=types.SimpleNamespace(
            num_computed_tokens_cpu=np.array([10, 900, 5, 7])
        )
    )
    ctx = torch.tensor([1, 2, 3])  # would say "warmup" if read
    assert drv._real_traffic({"context_lens": ctx}, runner, 2)
    assert not drv._real_traffic({"context_lens": torch.tensor([999])}, runner, 1)


def test_falls_back_to_context_lens_without_a_runner():
    assert drv._real_traffic({"context_lens": torch.tensor([3, 70])})
    assert not drv._real_traffic({"context_lens": torch.tensor([3, 7])})
    assert drv._real_traffic({})
