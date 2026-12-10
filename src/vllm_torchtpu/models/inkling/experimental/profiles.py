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
"""Launch profiles: each picks one variant per slot of ``variants.VARIANTS``.

Meant to be chosen with
``--additional-config '{"model_plan": {"profile": "<name>"}}'``; nothing
reads them at launch yet, so the baseline is what runs."""

DEFAULT_PROFILE = "baseline"

PROFILES = {
    "baseline": {"attention": "xla", "short_conv": "pallas"},
}
