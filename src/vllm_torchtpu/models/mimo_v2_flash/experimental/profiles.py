# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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
"""Launch profiles for --additional-config '{"model_plan": {"profile": "<name>"}}'.

PROFILES maps a profile to {slot: variant names} over experimental/variants.py
(the contract tests/models/test_experimental_contract.py checks). Nothing reads
`model_plan` yet: a profile becomes selectable when the plan loader lands.
"""

DEFAULT_PROFILE = "baseline"

# The checkpoint as published: no experimental variant.
PROFILES: dict[str, dict[str, tuple[str, ...]]] = {
    "baseline": {},
}
