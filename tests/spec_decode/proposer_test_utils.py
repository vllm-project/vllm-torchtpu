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
"""Shared builders for the spec-decode proposer tests."""

from collections.abc import Callable
from types import SimpleNamespace
from unittest import mock

import torch

from vllm_torchtpu.spec_decode.eagle3 import Eagle3Proposer


class FakeHFConfig:
    """Minimal HF config stand-in exposing dict keys as attributes."""

    def __init__(self, d: dict):
        self._d = d
        for k, v in d.items():
            setattr(self, k, v)

    def to_dict(self) -> dict:
        return dict(self._d)


def make_dflash_proposer[T](
    proposer_cls: Callable[..., T],
    hf_dict: dict,
    *,
    num_speculative_tokens: int = 3,
    draft_tp: int = 1,
    target_tp: int = 1,
    target_dtype: torch.dtype = torch.bfloat16,
    head_dtype: torch.dtype = torch.bfloat16,
    **spec_fields,
) -> T:
    """Construct a DFlash-family proposer on a mock CPU runner."""
    speculative_config = SimpleNamespace(
        num_speculative_tokens=num_speculative_tokens,
        draft_tensor_parallel_size=draft_tp,
        draft_model_config=SimpleNamespace(hf_config=FakeHFConfig(hf_dict)),
        **spec_fields,
    )
    vllm_config = SimpleNamespace(
        speculative_config=speculative_config,
        model_config=SimpleNamespace(
            max_model_len=2048,
            dtype=target_dtype,
            head_dtype=head_dtype,
        ),
        compilation_config=SimpleNamespace(
            static_forward_context={},
            fast_moe_cold_start=False,
        ),
        parallel_config=SimpleNamespace(
            data_parallel_size=1,
            tensor_parallel_size=target_tp,
            is_moe_model=False,
            use_sequence_parallel_moe=False,
        ),
    )
    runner = mock.MagicMock()
    runner.device = torch.device("cpu")
    return proposer_cls(runner=runner, vllm_config=vllm_config)


def make_proposer(
    draft_tp: int | None = 1, target_tp: int = 1, method: str = "eagle3"
) -> Eagle3Proposer:
    """An `Eagle3Proposer` on a mock runner, without a loaded draft."""
    speculative_config = SimpleNamespace(
        draft_tensor_parallel_size=draft_tp,
        method=method,
        draft_model_config=None,
        num_speculative_tokens=1,
    )
    parallel_config = SimpleNamespace(
        tensor_parallel_size=target_tp, pipeline_parallel_size=1
    )
    vllm_config = SimpleNamespace(
        speculative_config=speculative_config,
        parallel_config=parallel_config,
        # No target model, so no registered draft-path rule applies.
        model_config=None,
    )
    return Eagle3Proposer(
        runner=mock.MagicMock(
            _pcp_enabled=False, _mtp_enabled=method == "mtp", _mtp_prefill_only=False
        ),
        vllm_config=vllm_config,
    )
