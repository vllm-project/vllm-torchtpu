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
"""CPU unit tests for RPA v3 TPU version detection and block-size defaults."""

from types import SimpleNamespace
from unittest.mock import patch

import jax.numpy as jnp
import pytest

from vllm_torchtpu.kernels.ragged_paged_attention.v3 import (
    kernel as rpa_kernel,
)
from vllm_torchtpu.kernels.ragged_paged_attention.v3 import (
    tuned_block_sizes_hd64,
)
from vllm_torchtpu.kernels.ragged_paged_attention.v3 import (
    util as rpa_util,
)


@pytest.mark.parametrize(
    ("device_kind", "expected"),
    [
        ("TPU v4", 4),
        ("TPU v5 lite", 5),
        ("TPU v5e", 5),
        ("TPU v5p", 5),
        ("TPU v6e", 6),
        ("TPU7x", 7),
        ("TPU8i", 8),
        ("TPU8t", 8),
        ("cpu", -1),
    ],
)
def test_get_tpu_version(device_kind: str, expected: int) -> None:
    fake_devices = [SimpleNamespace(device_kind=device_kind)]
    with patch.object(rpa_util.jax, "devices", return_value=fake_devices):
        assert rpa_util.get_tpu_version() == expected


def test_tpu8_reuses_tpu7_default_block_sizes() -> None:
    args = (
        jnp.bfloat16,
        jnp.bfloat16,
        16,
        2,
        128,
        16,
        1024,
        128,
        rpa_kernel.RpaCase.MIXED,
    )
    with patch.object(rpa_kernel, "get_tpu_version", return_value=7):
        v7 = rpa_kernel.get_default_block_sizes(*args)
    with patch.object(rpa_kernel, "get_tpu_version", return_value=8):
        v8 = rpa_kernel.get_default_block_sizes(*args)
    assert v8 == v7


def test_tpu8_reuses_tpu7_hd64_default_block_sizes() -> None:
    args = (jnp.bfloat16, jnp.bfloat16, 16, 2, 64, 16, 128, 512)
    with (
        patch.dict(tuned_block_sizes_hd64.TUNED_BLOCK_SIZES, {}, clear=True),
        patch.object(tuned_block_sizes_hd64, "get_device_name", return_value="TPU v8i"),
    ):
        with patch.object(tuned_block_sizes_hd64, "get_tpu_version", return_value=7):
            v7 = tuned_block_sizes_hd64.get_tuned_block_sizes(*args)
        with patch.object(tuned_block_sizes_hd64, "get_tpu_version", return_value=8):
            v8 = tuned_block_sizes_hd64.get_tuned_block_sizes(*args)
    assert v8 == v7 == (4096 // 16, 32)
