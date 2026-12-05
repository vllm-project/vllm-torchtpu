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
"""CPU unit tests for VLLM_TPU_SAMPLING_COPY_FULL (runner/sampling_copy_full.py).

The 1-D / 2-D case is hhb -dev b00bb023e1's test_sampling_copy_full_1d_and_2d_fallback
(tests/runner/test_oxpd_host_opts.py) verbatim; the flag test is that file's
test_all_four_flags_default_off_and_compile_ignored restricted to this key.
"""

from __future__ import annotations

import torch

from vllm_torchtpu import envs
from vllm_torchtpu.compilation import tpu_compiler
from vllm_torchtpu.runner import l6_fskip, sampling_copy_full


def test_flag_default_off_and_compile_ignored(monkeypatch):
    monkeypatch.delenv("VLLM_TPU_SAMPLING_COPY_FULL", raising=False)
    assert "VLLM_TPU_SAMPLING_COPY_FULL" in tpu_compiler._TPU_COMPILE_ENV_IGNORED
    assert envs.VLLM_TPU_SAMPLING_COPY_FULL is False


def test_sampling_copy_full_1d_and_2d_fallback(monkeypatch):
    monkeypatch.delenv("VLLM_TPU_SAMPLING_COPY_FULL", raising=False)
    assert sampling_copy_full.install() is False

    orig_calls = []

    def orig_copy_slice(src: torch.Tensor, dst: torch.Tensor, length: int):
        orig_calls.append((src.shape, dst.shape, length))
        dst[:length].copy_(src[:length])
        return dst[:length]

    wrapped = sampling_copy_full.make_copy_slice(orig_copy_slice, full=True)

    # 1-D same shape/dtype: copies full buffer, returns [:length] view.
    src_1d = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float32)
    dst_1d = torch.zeros(4, dtype=torch.float32)
    l6_fskip.S.n = 0
    out = wrapped(src_1d, dst_1d, 2)
    assert out.tolist() == [1.0, 2.0]
    assert dst_1d.tolist() == [1.0, 2.0, 3.0, 4.0]
    assert orig_calls == []
    assert l6_fskip.S.n == 1

    # 2-D buffer: falls back to original slice copy.
    src_2d = torch.ones((4, 3), dtype=torch.float32)
    dst_2d = torch.zeros((4, 3), dtype=torch.float32)
    out_2d = wrapped(src_2d, dst_2d, 2)
    assert out_2d.shape == (2, 3)
    assert len(orig_calls) == 1
    assert l6_fskip.S.n == 2

