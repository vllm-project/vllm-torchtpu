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
"""The MiniMax M3 tests run with no tier settings (every setting at its
parser default), as the tier's tests ran with none of the served flags set;
a test sets the ones it needs with ``monkeypatch.setitem(settings.ACTIVE,
...)``. Cleared at import too, so module-level reads at collection see the
same."""

import pytest

from vllm_torchtpu.models.minimax_m3.experimental import settings

settings.ACTIVE.clear()


@pytest.fixture(autouse=True)
def _no_tier_settings():
    saved = dict(settings.ACTIVE)
    settings.ACTIVE.clear()
    yield
    settings.ACTIVE.clear()
    settings.ACTIVE.update(saved)
