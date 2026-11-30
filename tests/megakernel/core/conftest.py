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
"""The core suite's `fake_ex`: overrides the transplanted flat library's fixture of
the same name in tests/megakernel/conftest.py with a core `ExecSpec`."""

from __future__ import annotations

import pytest

from tests.megakernel.core.megakernel_fakes import TINY_TILES
from vllm_torchtpu.megakernel.core.exec_spec import ExecSpec


@pytest.fixture
def fake_ex() -> ExecSpec:
    return ExecSpec(B=4, T=1, R=2, ctx=256, tiles=TINY_TILES, interpret=True)
