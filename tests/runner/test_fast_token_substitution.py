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
    _PredictedSubstitution,
    _substitute_placeholder_token,
)


def test_env_flag_parsing(monkeypatch):
    monkeypatch.delenv("VLLM_TPU_FAST_TOKEN_SUBSTITUTION", raising=False)
    assert envs.VLLM_TPU_FAST_TOKEN_SUBSTITUTION is False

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
        _subst_index_upload=None,
        _predicted_substitution=None,
        _chunk_substitution=None,
        device=torch.device("cpu"),
        _pre_async_results=SimpleNamespace(
            next_tokens_tpu=torch.tensor([101, 102, 103, 104], dtype=torch.int64)
        ),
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
        _subst_index_upload=None,
        _predicted_substitution=None,
        _chunk_substitution=None,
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
    """The length check names all three lengths."""
    with (
        torch.compiler.set_stance("force_eager"),
        pytest.raises(
            AssertionError,
            match=r"placeholder substitution inputs must share one length: "
            r"input_ids\.shape\[0\]=4, "
            r"token_in_tpu_cur_input_indices\.shape\[0\]=3, "
            r"token_in_tpu_pre_next_tokens_indices\.shape\[0\]=4",
        ),
    ):
        _substitute_placeholder_token(
            torch.zeros(4, dtype=torch.int32),
            torch.zeros(3, dtype=torch.int32),
            torch.zeros(4, dtype=torch.int32),
            torch.zeros(2, dtype=torch.int32),
        )


def test_unchanged_substitution_indices_upload_once():
    """Steady decode repeats the index arrays; only a change uploads again."""
    runner = SimpleNamespace(
        _fast_token_substitution=False,
        _subst_index_upload=None,
        _predicted_substitution=None,
        _chunk_substitution=None,
        device=torch.device("cpu"),
        _pre_async_results=SimpleNamespace(
            next_tokens_tpu=torch.tensor([[11], [12], [13]], dtype=torch.int64)
        ),
    )
    cur = np.array([0, 1], dtype=np.int32)
    pre = np.array([0, 1], dtype=np.int32)

    def substitute(cur_pre):
        input_ids = torch.full((4,), -1, dtype=torch.int32)
        return TPUModelRunner._apply_async_token_substitution(
            runner, input_ids, *cur_pre
        ), runner._subst_index_upload[1]

    with torch.compiler.set_stance("force_eager"):
        out, first = substitute((cur, pre))
        assert out.tolist() == [11, 12, -1, -1]
        out, again = substitute((cur.copy(), pre.copy()))
        assert out.tolist() == [11, 12, -1, -1]
        assert all(a is b for a, b in zip(first, again))
        out, changed = substitute((cur, np.array([2, 0], dtype=np.int32)))
        assert out.tolist() == [13, 11, -1, -1]
        assert not any(a is b for a, b in zip(first, changed))


def _steady_runner(next_tokens):
    return SimpleNamespace(
        _fast_token_substitution=False,
        _subst_index_upload=None,
        _predicted_substitution=None,
        _chunk_substitution=None,
        device=torch.device("cpu"),
        _pre_async_results=SimpleNamespace(next_tokens_tpu=next_tokens),
    )


def test_predicted_substitution_is_taken_only_for_the_same_inputs():
    """The previous step's top-tokens program ran this step's substitution
    when it saw the same index arrays, upload and source tokens; anything
    else substitutes here."""
    tokens = torch.tensor([[11], [12], [13]], dtype=torch.int64)
    runner = _steady_runner(tokens)
    cur = np.array([0, 1], dtype=np.int32)
    pre = np.array([0, 1], dtype=np.int32)
    input_ids = torch.full((4,), -1, dtype=torch.int32)

    with torch.compiler.set_stance("force_eager"):
        out = TPUModelRunner._apply_async_token_substitution(
            runner, input_ids, cur, pre
        )
        assert out.tolist() == [11, 12, -1, -1]
        key, chunk_ids, cur_dev, pre_dev = runner._chunk_substitution
        assert chunk_ids is input_ids

        predicted = torch.tensor([7, 8, -1, -1], dtype=torch.int32)

        def predict(**changes):
            fields = dict(
                key=key, input_ids=input_ids, tokens=tokens, next_input_ids=predicted
            )
            fields.update(changes)
            runner._predicted_substitution = _PredictedSubstitution(**fields)

        predict()
        out = TPUModelRunner._apply_async_token_substitution(
            runner, input_ids, cur, pre
        )
        assert out is predicted
        # Taken once: a later step without a new prediction substitutes.
        assert runner._predicted_substitution is None

        for changes in (
            {"tokens": tokens.clone()},
            {"input_ids": input_ids.clone()},
            {"key": (4, b"", b"")},
        ):
            predict(**changes)
            out = TPUModelRunner._apply_async_token_substitution(
                runner, input_ids, cur, pre
            )
            assert out is not predicted
            assert out.tolist() == [11, 12, -1, -1]


def test_no_substitution_drops_the_prediction():
    runner = _steady_runner(torch.tensor([[11]], dtype=torch.int64))
    runner._predicted_substitution = object()
    runner._chunk_substitution = object()
    empty = np.array([], dtype=np.int32)
    input_ids = torch.zeros(4, dtype=torch.int32)
    out = TPUModelRunner._apply_async_token_substitution(
        runner, input_ids, empty, empty
    )
    assert out is input_ids
    assert runner._predicted_substitution is None
    assert runner._chunk_substitution is None
