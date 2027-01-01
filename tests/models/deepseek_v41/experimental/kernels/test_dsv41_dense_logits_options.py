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
"""The dense FP8 scorer's plan option (`configure`) and its default."""

import pytest

from vllm_torchtpu.models.deepseek_v41.experimental.kernels.index_selection.fp8 import (
    dense_logits,
)


@pytest.fixture
def options(monkeypatch):
    monkeypatch.setattr(dense_logits, "_OPTIONS", dict(dense_logits._OPTIONS))
    return dense_logits._OPTIONS


def test_default_issue_depth_is_the_development_branch_default(options):
    assert options == {"TPU_DEEPSEEK_V41_INDEXER_ISSUE_DEPTH": 8}


def test_configure_sets_the_issue_depth(options):
    dense_logits.configure(TPU_DEEPSEEK_V41_INDEXER_ISSUE_DEPTH=4)
    assert options["TPU_DEEPSEEK_V41_INDEXER_ISSUE_DEPTH"] == 4


def test_configure_rejects_unknown_options(options):
    with pytest.raises(ValueError, match="unknown options"):
        dense_logits.configure(TPU_DEEPSEEK_V41_INDEXER_DEPTH=4)
    assert options["TPU_DEEPSEEK_V41_INDEXER_ISSUE_DEPTH"] == 8


def test_plan_default_matches_the_kernel_default(options):
    from vllm_torchtpu.models.deepseek_v41.experimental import variants

    key = "TPU_DEEPSEEK_V41_INDEXER_ISSUE_DEPTH"
    assert variants.DEFAULTS[key] == options[key]
