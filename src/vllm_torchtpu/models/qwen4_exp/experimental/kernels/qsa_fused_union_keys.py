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
"""Environment flags for fused union decode attention (``qsa_fused_union.py``).

- ``VLLM_TPU_QSA_DECODE_FUSED_UNION``: unset, "" or "0" off (default); "1" on;
  anything else raises.
- ``VLLM_TPU_QSA_DECODE_FUSED_UNION_ISSUE``: unset / "" / "serial" (default) or
  "overlap"; anything else raises.
"""

from .. import envs

ENV = "VLLM_TPU_QSA_DECODE_FUSED_UNION"
ISSUE_ENV = "VLLM_TPU_QSA_DECODE_FUSED_UNION_ISSUE"
ISSUES = ("serial", "overlap")


def enabled() -> bool:
    return bool(envs.VLLM_TPU_QSA_DECODE_FUSED_UNION)


def issue() -> str:
    value = envs.VLLM_TPU_QSA_DECODE_FUSED_UNION_ISSUE
    return "serial" if not value else str(value)


def compile_factors() -> dict[str, str]:
    """Compile-key factors: ``{}`` when off; both keys when on."""
    issue_value = issue()  # validate even when off
    if not enabled():
        return {}
    return {ENV: "1", ISSUE_ENV: issue_value}
