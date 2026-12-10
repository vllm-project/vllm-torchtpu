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
"""Launch profiles, chosen with
``--additional-config '{"model_plan": {"profile": "<name>"}}'``.

Each profile picks one variant per slot of ``variants.VARIANTS``; the plan
loader resolves the name, so no knob needs its own environment variable."""

DEFAULT_PROFILE = "baseline"

PROFILES = {
    "baseline": {"attention": "xla_reference", "short_conv": "xla_reference"},
}
