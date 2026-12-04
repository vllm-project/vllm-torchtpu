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
"""TPU_DCP_MLA_MIXED_BATCH: the attention grid step of large DCP sparse MLA buckets."""

import pytest

from vllm_torchtpu.layers.core import attention_interface

ENV = "TPU_DCP_MLA_MIXED_BATCH"
CHUNK = "TPU_DCP_MLA_TOPK_CAP_CHUNK"


@pytest.mark.parametrize("value", [None, "0"])
def test_unset_keeps_the_kernel_default(monkeypatch, value):
    if value is None:
        monkeypatch.delenv(ENV, raising=False)
    else:
        monkeypatch.setenv(ENV, value)

    assert attention_interface.dcp_mixed_batch_kwargs(4096) == {}


@pytest.mark.parametrize("num_tokens", [512, 1024, 4096])
def test_whole_chunk_buckets_take_it(monkeypatch, num_tokens):
    monkeypatch.setenv(ENV, "32")
    monkeypatch.setenv(CHUNK, "512")

    assert attention_interface.dcp_mixed_batch_kwargs(num_tokens) == {
        "attention_kernel_batch_size": 32
    }


@pytest.mark.parametrize("num_tokens", [8, 64, 96, 256])
def test_decode_leg_buckets_keep_the_default(monkeypatch, num_tokens):
    monkeypatch.setenv(ENV, "32")
    monkeypatch.setenv(CHUNK, "512")

    assert attention_interface.dcp_mixed_batch_kwargs(num_tokens) == {}


def test_a_step_that_does_not_divide_the_chunk_is_ignored(monkeypatch):
    monkeypatch.setenv(ENV, "48")
    monkeypatch.setenv(CHUNK, "512")

    assert attention_interface.dcp_mixed_batch_kwargs(1536) == {}


def test_negative_is_rejected(monkeypatch):
    monkeypatch.setenv(ENV, "-16")

    with pytest.raises(ValueError, match="must be >= 0"):
        attention_interface.dcp_mixed_batch_kwargs(4096)
