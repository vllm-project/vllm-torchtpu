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
"""TPU_SPARSE_MLA_CHUNK_TOKENS: the sparse MLA gather + attention chunk size."""

import pytest

from vllm_torchtpu.layers.core import attention_interface

ENV = "TPU_SPARSE_MLA_CHUNK_TOKENS"


@pytest.mark.parametrize("value", [None, ""])
def test_unset_keeps_the_kernel_default(monkeypatch, value):
    if value is None:
        monkeypatch.delenv(ENV, raising=False)
    else:
        monkeypatch.setenv(ENV, value)

    # No kwarg: the kernel keeps its default chunk, exactly as without the flag.
    assert attention_interface.sparse_mla_chunk_kwargs() == {}


@pytest.mark.parametrize("value", [16, 64, 256, 1024])
def test_set_overrides_the_default(monkeypatch, value):
    monkeypatch.setenv(ENV, str(value))

    assert attention_interface.sparse_mla_chunk_kwargs() == {
        "gather_and_attention_chunk_size": value
    }


@pytest.mark.parametrize("value", ["0", "-64"])
def test_non_positive_is_rejected(monkeypatch, value):
    monkeypatch.setenv(ENV, value)

    with pytest.raises(ValueError, match="must be > 0"):
        attention_interface.sparse_mla_chunk_kwargs()


@pytest.mark.parametrize("value", ["8", "100"])
def test_partial_kernel_batch_is_rejected(monkeypatch, value):
    monkeypatch.setenv(ENV, value)

    with pytest.raises(ValueError, match="multiple of"):
        attention_interface.sparse_mla_chunk_kwargs()


@pytest.mark.parametrize("tokens", [17, 32])
def test_two_batch_steps_split_into_batch_chunks(monkeypatch, tokens):
    monkeypatch.delenv(ENV, raising=False)

    assert attention_interface.sparse_mla_nope_chunk_kwargs(tokens) == {
        "gather_and_attention_chunk_size": 16,
        "small_chunk_batch_size": None,
    }


@pytest.mark.parametrize("tokens", [2048, 8192])
def test_large_steps_use_large_chunks(monkeypatch, tokens):
    monkeypatch.delenv(ENV, raising=False)

    assert attention_interface.sparse_mla_nope_chunk_kwargs(tokens) == {
        "gather_and_attention_chunk_size": 256,
        "skip_dead_gather_atoms": True,
        "causal_dense_rows": True,
        "masked_dense_max_keys": 8192,
        "attention_kernel_batch_size": 8,
    }


@pytest.mark.parametrize("tokens", [1, 16, 33, 2047])
def test_other_steps_keep_the_default_chunk(monkeypatch, tokens):
    monkeypatch.delenv(ENV, raising=False)

    # Their small chunks attend two rows a grid step.
    assert attention_interface.sparse_mla_nope_chunk_kwargs(tokens) == {
        "small_chunk_batch_size": 2,
    }


@pytest.mark.parametrize(
    "tokens, kwargs",
    [
        (32, {}),
        (
            8192,
            {
                "skip_dead_gather_atoms": True,
                "causal_dense_rows": True,
                "masked_dense_max_keys": 8192,
                "attention_kernel_batch_size": 8,
            },
        ),
    ],
)
def test_chunk_env_wins(monkeypatch, tokens, kwargs):
    # The env sets the chunk; large steps keep their gather and dense routing.
    monkeypatch.setenv(ENV, "64")

    assert attention_interface.sparse_mla_nope_chunk_kwargs(tokens) == kwargs
