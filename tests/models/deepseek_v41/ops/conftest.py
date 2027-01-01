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
"""Shared pytest fixtures for DeepSeek-V4.1 custom-op bridge tests."""

import pytest
from torch_tpu._internal import pallas


@pytest.fixture
def jax_op_registrations(
    monkeypatch: pytest.MonkeyPatch,
) -> list[dict[str, object]]:
    """Spy on ``pallas.jax_op`` registrations and collect their metadata."""
    recorded: list[dict[str, object]] = []
    real_jax_op = pallas.jax_op

    def _spy_jax_op(*args: object, **kwargs: object):
        recorded.append({"name": args[0], **kwargs})
        return real_jax_op(*args, **kwargs)

    monkeypatch.setattr(pallas, "jax_op", _spy_jax_op)
    return recorded
