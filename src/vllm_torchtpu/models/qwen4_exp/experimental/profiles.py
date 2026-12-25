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
# pyrefly: ignore-errors
"""Named experimental Qwen3.8-Flash recipes: profile -> {slot: variants by preference}.

Every profile pins every slot of `variants.VARIANTS`. ``agentx-c<N>`` is the
served agentx mixed 256K point at client concurrency N, with the feature
values that point serves except for the departures `variants.py` lists: the
Mamba tail fold off at c1-c32, and at c32 the microbatch overlap pinned off,
which keeps the served decision. `DEFAULT_PROFILE` (c32) applies when the
config names none. Pick another with
``--additional-config '{"model_plan": {"profile": "<name>"}}'``.
"""

DEFAULT_PROFILE = "agentx-c32"

PROFILES: dict[str, dict[str, tuple[str, ...]]] = {
    f"agentx-{point}": {"agentx_point": (point,)}
    for point in ("c1", "c4", "c8", "c16", "c32", "c48")
}
