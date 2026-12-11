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
"""Parsing of boolean `--additional-config` switches."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import pytest

from vllm_torchtpu.additional_config_flags import (
    ATTN_BATCHED_RPA_KEY,
    additional_config_bool,
)
from vllm_torchtpu.additional_config_sections import (
    DENSE_SEQUENCE_PARALLEL_KEY,
    MOE_REMOTE_SCATTER_KEY,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig


def _config(**additional_config: object) -> VllmConfig:
    return cast("VllmConfig", SimpleNamespace(additional_config=additional_config))


@pytest.mark.parametrize(
    "key", [DENSE_SEQUENCE_PARALLEL_KEY, MOE_REMOTE_SCATTER_KEY, ATTN_BATCHED_RPA_KEY]
)
@pytest.mark.parametrize(
    "vllm_config",
    [
        None,
        cast("VllmConfig", SimpleNamespace(additional_config=None)),
        _config(),
    ],
    ids=["no_vllm_config", "none_additional_config", "unset"],
)
def test_additional_config_bool_defaults_false(
    key: str, vllm_config: VllmConfig | None
) -> None:
    assert additional_config_bool(vllm_config, key) is False


@pytest.mark.parametrize(
    "key", [DENSE_SEQUENCE_PARALLEL_KEY, MOE_REMOTE_SCATTER_KEY, ATTN_BATCHED_RPA_KEY]
)
@pytest.mark.parametrize("value", [False, True])
def test_additional_config_bool_accepts_bool(key: str, value: bool) -> None:
    assert additional_config_bool(_config(**{key: value}), key) is value


@pytest.mark.parametrize(
    "key", [DENSE_SEQUENCE_PARALLEL_KEY, MOE_REMOTE_SCATTER_KEY, ATTN_BATCHED_RPA_KEY]
)
@pytest.mark.parametrize("value", ["true", "false", 1, None])
def test_additional_config_bool_rejects_non_bool(key: str, value: object) -> None:
    with pytest.raises(ValueError, match=key):
        additional_config_bool(_config(**{key: value}), key)
