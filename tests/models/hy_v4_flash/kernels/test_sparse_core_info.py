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

"""Tests of what the kernels' callers learn about the chip's SparseCores."""

import pytest

from vllm_torchtpu.models.hy_v4_flash import kernels


@pytest.mark.parametrize("info", [None, object()])
def test_a_chip_without_sparse_cores_is_named_in_one_warning(monkeypatch, info):
    warnings = []
    monkeypatch.setattr(kernels, "get_sparse_core_info", lambda: info)
    monkeypatch.setattr(
        kernels.logger, "warning_once", lambda msg, *a: warnings.append(msg % a)
    )

    assert kernels.sparse_core_info("the rows move on the TensorCore") is info

    if info is None:
        (warning,) = warnings
        assert "no SparseCore" in warning
        assert "the rows move on the TensorCore" in warning
    else:
        assert warnings == []
