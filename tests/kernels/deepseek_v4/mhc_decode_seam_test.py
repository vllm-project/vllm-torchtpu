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
"""``utils.decode_seam_params``: what a gated mHC kernel call declares."""

import pytest

from vllm_torchtpu.kernels.deepseek_v4.mhc import utils

MIB = 1024 * 1024


@pytest.mark.parametrize("num_tokens", [16, 32, utils.DECODE_SEAM_TOKENS])
def test_decode_calls_declare_their_need_and_a_cost(num_tokens: int) -> None:
    declared, cost = utils.decode_seam_params(
        num_tokens, 14 * MIB, utils.DEFAULT_VMEM_LIMIT_BYTES, bytes_accessed=5 * MIB
    )
    assert declared == 14 * MIB + utils.DECODE_SEAM_VMEM_MARGIN_BYTES
    assert cost is not None
    assert cost.flops == utils.DECODE_SEAM_COST_FLOPS
    assert cost.bytes_accessed == 5 * MIB


def test_decode_declaration_never_exceeds_the_limit() -> None:
    declared, _ = utils.decode_seam_params(32, 120 * MIB, 64 * MIB, bytes_accessed=0)
    assert declared == 64 * MIB


def test_larger_calls_keep_the_limit_and_no_cost() -> None:
    declared, cost = utils.decode_seam_params(
        utils.DECODE_SEAM_TOKENS + 16,
        14 * MIB,
        utils.DEFAULT_VMEM_LIMIT_BYTES,
        bytes_accessed=5 * MIB,
    )
    assert declared == utils.DEFAULT_VMEM_LIMIT_BYTES
    assert cost is None
