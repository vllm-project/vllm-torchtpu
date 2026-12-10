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
"""The batched RPA kernels zero their KV buffer exactly when V is not masked.

P @ V multiplies masked scores' zero weights by every V row of a block, and
0 * NaN = NaN. With `mask_invalid_v` (default for SEQ_ALONG_LANE) every step
zeroes the V rows past each lane's KV end as it loads them, so the kernel
skips zeroing its KV buffer. Without it (default for HEAD_ALONG_SUBLANE) the
kernel zeroes the buffer once per call, so rows a step does not fetch never
hold NaN.
"""

import re

import numpy as np
import pytest

from tests.kernels.experimental.batched_rpa.rpa_test_utils import (
    rpa_kernels_of_a_16_token_bucket,
)
from vllm_torchtpu.kernels.experimental.batched_rpa import configs

_HEAD = configs.KVLayout.HEAD_ALONG_SUBLANE
_SEQ = configs.KVLayout.SEQ_ALONG_LANE

_VMEM_BF16 = re.compile(r"Ref<vmem>\{bf16\[([0-9,]+)\]\}")
# A u32 zeros constant, then a store of exactly that constant through the
# window's u32 [rows, 128] view.
_ZERO_STORE = re.compile(
    r"(\w+):u32\[([0-9]+),128\] = broadcast_in_dim 0:u32\[\]\n"
    r"\s*\w+:u32\[\2,128\], \w+\{bitcast\(uint32\)\}\{reshape\(\[\2, 128\]\)\} <- "
    r"\S+\{bitcast\(uint32\)\}\{reshape\(\[\2, 128\]\)\}, \1\n"
)


def _rpa_kernels(kv_layout, **kwargs):
    """{kernel name: kernel jaxpr text} of the RPA kernels (not the schedule
    kernels) the wrapper traces for a 16-token bucket with one new sequence."""
    kernels = {
        eqn.params["name"]: str(eqn.params["jaxpr"])
        for eqn in rpa_kernels_of_a_16_token_bucket(kv_layout, **kwargs)
    }
    assert len(kernels) == 2, kernels.keys()  # DECODE and MIXED
    return kernels


def _zeroes_kv_buffer(kernel_text):
    """Whether the kernel stores zeros over its whole triple-buffered KV window."""
    windows = {s for s in _VMEM_BF16.findall(kernel_text) if len(s.split(",")) == 6}
    assert len(windows) == 1, windows
    rows = int(np.prod([int(d) for d in windows.pop().split(",")])) * 2 // (4 * 128)
    return rows in {int(r) for _, r in _ZERO_STORE.findall(kernel_text)}


@pytest.mark.parametrize(
    ("kv_layout", "mask_invalid_v", "zeroed"),
    [
        (_HEAD, None, True),  # default: V not masked
        (_HEAD, True, False),
        (_SEQ, None, False),  # default: V masked on load
        (_SEQ, False, True),
    ],
)
def test_kv_buffer_zeroed_iff_v_is_not_masked(kv_layout, mask_invalid_v, zeroed):
    kernels = _rpa_kernels(kv_layout, mask_invalid_v=mask_invalid_v)
    for name, text in kernels.items():
        assert _zeroes_kv_buffer(text) == zeroed, name
