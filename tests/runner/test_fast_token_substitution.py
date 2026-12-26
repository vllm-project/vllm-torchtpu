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


def _verify_step(num_reqs, k, rows, dtype):
    """A decode verify step of `num_reqs` requests, each scheduled 1+K
    placeholder tokens, against a parked source of `rows` requests: the
    placeholder ids, the runner's substitution indices, and the verify
    logits indices (`SpecDecodeMetadata`), padded to token buckets."""
    buckets = [16, 32, 64, 128, 256, 512]
    stride = 1 + k
    num_tokens = min(b for b in buckets if b >= num_reqs * stride)
    gen = torch.Generator().manual_seed(num_reqs)
    source = torch.randint(0, 1000, (rows * stride,), generator=gen).to(dtype)
    input_ids = torch.full((num_tokens,), -1, dtype=torch.int32)
    cur = np.arange(num_reqs * stride, dtype=np.int32)
    pre = np.arange(num_reqs * stride, dtype=np.int32)
    final = torch.zeros(num_tokens, dtype=torch.int32)
    final[: num_reqs * stride] = torch.arange(num_reqs * stride)
    target = torch.zeros(num_tokens, dtype=torch.int32)
    target[: num_reqs * k] = torch.tensor(
        [r * stride + j for r in range(num_reqs) for j in range(k)], dtype=torch.int32
    )
    md = SimpleNamespace(
        final_logits_indices=final, target_logits_indices=target, draft_token_ids=None
    )
    return source, input_ids, cur, pre, md


@pytest.mark.parametrize("fast", [False, True])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("num_reqs", [1, 7, 19, 93])
def test_substitution_extracts_verify_drafts_as_separate_programs_did(
    num_reqs, dtype, fast
):
    """With the verify metadata, the substituted ids and the re-sourced drafts
    equal the substitution followed by the separate draft extraction, on the
    kernel path (one program) and the fast slice path."""
    from vllm_torchtpu.runner.tpu_runner_async_output import extract_draft_token_ids

    k, rows = 3, 96
    source, input_ids, cur, pre, md = _verify_step(num_reqs, k, rows, dtype)
    runner = SimpleNamespace(
        _fast_token_substitution=fast,
        device=torch.device("cpu"),
        _pre_async_results=SimpleNamespace(next_tokens_tpu=source),
    )
    with torch.compiler.set_stance("force_eager"):
        expected_ids = TPUModelRunner._apply_async_token_substitution(
            runner, input_ids.clone(), cur, pre
        )
        expected_drafts = extract_draft_token_ids(
            expected_ids, md.final_logits_indices, md.target_logits_indices
        )
        ids = TPUModelRunner._apply_async_token_substitution(
            runner, input_ids.clone(), cur, pre, md
        )
    assert torch.equal(ids, expected_ids)
    assert torch.equal(md.draft_token_ids, expected_drafts)
    # Each request's drafts follow its bonus in the parked source.
    assert torch.equal(
        md.draft_token_ids[: num_reqs * k],
        source.view(rows, 1 + k)[:num_reqs, 1:].reshape(-1).to(torch.int32),
    )


def test_substitution_runs_one_program_for_a_verify_step():
    """The kernel path hands the substitution and the extraction to the one
    combined program, and neither separate one runs."""
    k, rows = 3, 96
    source, input_ids, cur, pre, md = _verify_step(7, k, rows, torch.int32)
    runner = SimpleNamespace(
        _fast_token_substitution=False,
        device=torch.device("cpu"),
        _pre_async_results=SimpleNamespace(next_tokens_tpu=source),
    )
    drafts = torch.zeros(input_ids.shape[0], dtype=torch.int32)
    with (
        patch(
            "vllm_torchtpu.runner.tpu_runner._substitute_placeholder_token"
        ) as substitute,
        patch(
            "vllm_torchtpu.runner.tpu_runner.compiled_extract_draft_token_ids"
        ) as extract,
        patch(
            "vllm_torchtpu.runner.tpu_runner._substitute_placeholder_token_and_extract_drafts",
            return_value=(input_ids, drafts),
        ) as combined,
    ):
        out = TPUModelRunner._apply_async_token_substitution(
            runner, input_ids, cur, pre, md
        )
    assert combined.call_count == 1 and not substitute.called and not extract.called
    assert out is input_ids and md.draft_token_ids is drafts
