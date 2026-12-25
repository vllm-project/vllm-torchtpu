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
"""Raiden manifest admission of a frozen MTP draft (TPU_RAIDEN_FROZEN_MTP_DRAFT)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from tests.weight_sync._fakes import Qwen2ForCausalLM
from vllm_torchtpu.weight_sync.manifest_generator import (
    generate_manifest,
    generate_manifest_dict,
)

_FLAG = "TPU_RAIDEN_FROZEN_MTP_DRAFT"


def _spec_vllm_config(method: str | None) -> SimpleNamespace:
    spec = None if method is None else SimpleNamespace(method=method)
    return SimpleNamespace(speculative_config=spec)


@pytest.mark.parametrize(
    "flag, method, admitted",
    [
        (None, None, True),
        ("1", None, True),
        (None, "mtp", False),
        ("0", "mtp", False),
        ("1", "mtp", True),
        ("true", "mtp", True),
        ("1", "eagle3", False),
        ("1", "dflash", False),
        ("1", "ngram", False),
        (None, "eagle3", False),
    ],
)
def test_frozen_mtp_admission_matrix(monkeypatch, flag, method, admitted) -> None:
    """Only method == "mtp" with the flag set gets past the speculative guard;
    every other speculative method and an unflagged MTP stay fail-closed."""
    if flag is None:
        monkeypatch.delenv(_FLAG, raising=False)
    else:
        monkeypatch.setenv(_FLAG, flag)
    vllm_config = _spec_vllm_config(method)
    if admitted:
        generate_manifest(Qwen2ForCausalLM(), vllm_config=vllm_config)
    else:
        with pytest.raises(NotImplementedError, match="Speculative"):
            generate_manifest(Qwen2ForCausalLM(), vllm_config=vllm_config)


def test_speculative_config_without_method_stays_rejected(monkeypatch) -> None:
    monkeypatch.setenv(_FLAG, "1")
    with pytest.raises(NotImplementedError, match="Speculative"):
        generate_manifest(
            Qwen2ForCausalLM(),
            vllm_config=SimpleNamespace(speculative_config=object()),
        )


def test_invalid_flag_value_raises(monkeypatch) -> None:
    """A misspelled flag is a launch bug, not a silent off."""
    monkeypatch.setenv(_FLAG, "yes-please")
    with pytest.raises(ValueError, match=_FLAG):
        generate_manifest(Qwen2ForCausalLM(), vllm_config=_spec_vllm_config("mtp"))


def test_frozen_mtp_manifest_matches_target_only(monkeypatch) -> None:
    """The draft is never synced: the manifest under a frozen MTP draft is the
    target-only manifest, with no mtp.* entries."""
    monkeypatch.delenv(_FLAG, raising=False)
    baseline = generate_manifest_dict(
        Qwen2ForCausalLM(), vllm_config=_spec_vllm_config(None)
    )
    monkeypatch.setenv(_FLAG, "1")
    frozen = generate_manifest_dict(
        Qwen2ForCausalLM(), vllm_config=_spec_vllm_config("mtp")
    )
    assert frozen == baseline
    assert "mtp." not in repr(frozen)
