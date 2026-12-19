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
"""Experimental profiles: profile -> {slot: variants by preference}.

A profile is meant to be chosen at launch with
`--additional-config '{"model_plan": {"profile": "<name>"}}'`, not with a new
environment variable. Nothing reads it yet: `baseline` is the served model.
"""

DEFAULT_PROFILE = "baseline"

PROFILES: dict[str, dict[str, tuple[str, ...]]] = {
    "baseline": {"model": ("default",)},
}
