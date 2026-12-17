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

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch

from vllm_torchtpu import envs
from vllm_torchtpu.runner.tpu_runner import (
    TPUModelRunner,
    _substitute_and_extract_draft_token_ids,
    _substitute_placeholder_token,
)


def test_env_flag_parsing(monkeypatch):
    # Unset reads as None: the key is not configured, so a model's draft-path
    # rule decides (spec_decode/utils.fast_token_substitution_enabled).
    monkeypatch.delenv("VLLM_TPU_FAST_TOKEN_SUBSTITUTION", raising=False)
    assert envs.environment_variables["VLLM_TPU_FAST_TOKEN_SUBSTITUTION"]() is None

    monkeypatch.setenv("VLLM_TPU_FAST_TOKEN_SUBSTITUTION", "1")
    assert envs.environment_variables["VLLM_TPU_FAST_TOKEN_SUBSTITUTION"]() is True

    monkeypatch.setenv("VLLM_TPU_FAST_TOKEN_SUBSTITUTION", "true")
    assert envs.environment_variables["VLLM_TPU_FAST_TOKEN_SUBSTITUTION"]() is True

    monkeypatch.setenv("VLLM_TPU_FAST_TOKEN_SUBSTITUTION", "0")
    assert envs.environment_variables["VLLM_TPU_FAST_TOKEN_SUBSTITUTION"]() is False

    monkeypatch.setenv("VLLM_TPU_FAST_TOKEN_SUBSTITUTION", "false")
    assert envs.environment_variables["VLLM_TPU_FAST_TOKEN_SUBSTITUTION"]() is False


def test_substitution_disabled_by_default():
    """When _fast_token_substitution is False, calls _substitute_placeholder_token."""
    runner = SimpleNamespace(
        _fast_token_substitution=False,
        device=torch.device("cpu"),
        _pre_async_results=SimpleNamespace(
            next_tokens_tpu=torch.tensor([101, 102, 103, 104], dtype=torch.int64)
        ),
        _registered_h2d_sources=set(),
        _unfenced_h2d_sources=[],
    )
    input_ids = torch.tensor([-1, -1, -1, -1], dtype=torch.int32)
    cur_indices = np.array([0, 1, 2, 3], dtype=np.int32)
    pre_indices = np.array([0, 1, 2, 3], dtype=np.int32)

    with patch(
        "vllm_torchtpu.runner.tpu_runner._substitute_placeholder_token"
    ) as mock_kernel:
        mock_kernel.return_value = torch.tensor([101, 102, 103, 104], dtype=torch.int32)
        out = TPUModelRunner._apply_async_token_substitution(
            runner, input_ids, cur_indices, pre_indices
        )
        assert mock_kernel.called
        assert torch.equal(out, torch.tensor([101, 102, 103, 104], dtype=torch.int32))


def test_substitution_enabled_fast_path():
    """When _fast_token_substitution is True, direct slicing bypasses kernel."""
    runner = SimpleNamespace(
        _fast_token_substitution=True,
        device=torch.device("cpu"),
        _pre_async_results=SimpleNamespace(
            next_tokens_tpu=torch.tensor([201, 202, 203, 204], dtype=torch.int64)
        ),
    )
    input_ids = torch.tensor([-1, -1, -1, -1], dtype=torch.int32)
    cur_indices = np.array([0, 1, 2, 3], dtype=np.int32)
    pre_indices = np.array([0, 1, 2, 3], dtype=np.int32)

    with patch(
        "vllm_torchtpu.runner.tpu_runner._substitute_placeholder_token"
    ) as mock_kernel:
        out = TPUModelRunner._apply_async_token_substitution(
            runner, input_ids, cur_indices, pre_indices
        )
        # Direct slice returns next_tokens_tpu[:4] without calling kernel
        assert not mock_kernel.called
        assert torch.equal(out, torch.tensor([201, 202, 203, 204], dtype=torch.int32))


def test_substitute_placeholder_token_rejects_mismatched_lengths():
    """The shape check names the index rows' shape and the input length."""
    with (
        torch.compiler.set_stance("force_eager"),
        pytest.raises(
            AssertionError,
            match=r"placeholder substitution indices must be \[2, len\(input_ids\)\]: "
            r"substitution_indices\.shape=\(2, 3\), "
            r"input_ids\.shape\[0\]=4",
        ),
    ):
        _substitute_placeholder_token(
            torch.zeros(4, dtype=torch.int32),
            torch.zeros((2, 3), dtype=torch.int32),
            torch.zeros(2, dtype=torch.int32),
        )


@pytest.mark.parametrize("fused", [False, True])
def test_both_compiled_substitutions_run_the_shared_body(fused):
    """`_substitute_placeholder_token` and the fused substitution plus draft
    extraction both substitute through `_substitute_placeholder_token_impl`:
    the same tokens land in the same slots, padding slots keep their values,
    and a misshaped index tensor fails with the same message."""
    input_ids = torch.tensor([10, 11, 12, 13, 14, 15], dtype=torch.int32)
    # Slots 1, 2 and 4 take tokens 2, 0 and 3; the other slots are padding.
    indices = torch.tensor([[1, 2, 4, 0, 3, 5], [2, 0, 3, -1, -1, -1]])
    next_tokens = torch.tensor([100, 101, 102, 103], dtype=torch.int64)
    expected = [10, 102, 100, 13, 103, 15]
    with torch.compiler.set_stance("force_eager"):
        if fused:
            out, drafts = _substitute_and_extract_draft_token_ids(
                input_ids.clone(),
                indices,
                next_tokens,
                torch.tensor([0, 1, 3, 4]),
                torch.tensor([0, 2]),
            )
            # Drafts read the substituted input at logits_indices[t + 1].
            assert drafts.tolist() == [102, 103]
        else:
            out = _substitute_placeholder_token(input_ids.clone(), indices, next_tokens)
        assert out.tolist() == expected
        with pytest.raises(AssertionError, match=r"must be \[2, len\(input_ids\)\]"):
            args = (input_ids.clone(), indices[:, :5], next_tokens)
            if fused:
                _substitute_and_extract_draft_token_ids(
                    *args, torch.tensor([0]), torch.tensor([0])
                )
            else:
                _substitute_placeholder_token(*args)
