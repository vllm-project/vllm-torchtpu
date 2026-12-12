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
"""Named experimental DeepSeek-V4.1 serving profiles: profile -> {slot: variants}.

Every profile pins every slot of `variants.VARIANTS`. ``reference`` serves
`variants.DEFAULTS` and applies when the config names no profile;
``agentx-dp8-ep-dspark`` is the agentx benchmark server. Pick one with
``--additional-config '{"model_plan": {"profile": "<name>"}}'``.
"""

DEFAULT_PROFILE = "reference"

PROFILES: dict[str, dict[str, tuple[str, ...]]] = {
    "reference": {"serving": ("reference",)},
    "agentx-dp8-ep-dspark": {"serving": ("agentx-dp8-ep-dspark",)},
}
