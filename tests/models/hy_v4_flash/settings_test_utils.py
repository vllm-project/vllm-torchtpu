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
"""Install Hy4-Flash settings in a test, as the runner does in a worker."""

import dataclasses
from typing import Any

from vllm_torchtpu.models.hy_v4_flash import settings


def install_settings(monkeypatch, **changes: Any) -> settings.Settings:
    """Install the settings a server resolves with no `hy4_flash` section, at
    TP size 1 and without `SPARSE_CORE_OVERLAP_FLAG`, with `changes` applied,
    until the test ends. Returns them."""
    served = dataclasses.replace(
        settings.build(None, tp_size=1, sparse_core_overlap=False), **changes
    )
    monkeypatch.setattr(settings, "_active", served)
    return served
