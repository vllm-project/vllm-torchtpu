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
- ``VLLM_TPU_QSA_DECODE_FUSED_UNION_THREADS``: unset / "" / "1" (default) or
  "2"; anything else raises. "2" issues the KV group copies of a tile on two
  DMA priorities (group i on priority i % 2) and needs the serial issue. Not
  registered in envs.py: ``tpu_compiler`` keys it only when it is set to a
  value other than "1", so the default leaves every compile key unchanged.
"""

from .. import envs

ENV = "VLLM_TPU_QSA_DECODE_FUSED_UNION"
ISSUE_ENV = "VLLM_TPU_QSA_DECODE_FUSED_UNION_ISSUE"
THREADS_ENV = "VLLM_TPU_QSA_DECODE_FUSED_UNION_THREADS"
BURST_ZERO_ENV = "VLLM_TPU_QSA_UNION_BURST_ZERO"
FAST_ISSUE_ENV = "VLLM_TPU_QSA_UNION_FAST_ISSUE"
ISSUES = ("serial", "overlap")


def enabled() -> bool:
    return bool(envs.VLLM_TPU_QSA_DECODE_FUSED_UNION)


def issue() -> str:
    value = envs.VLLM_TPU_QSA_DECODE_FUSED_UNION_ISSUE
    return "serial" if not value else str(value)


def threads() -> int:
    value = envs.env_with_choices(THREADS_ENV, "1", ["", "1", "2"])()
    if value != "2":
        return 1
    if issue() != "serial":
        raise ValueError(f"{THREADS_ENV}=2 needs {ISSUE_ENV}=serial.")
    return 2


def burst_zero() -> bool:
    return bool(envs.VLLM_TPU_QSA_UNION_BURST_ZERO)


def fast_issue() -> bool:
    return bool(envs.VLLM_TPU_QSA_UNION_FAST_ISSUE)


def compile_factors() -> dict[str, str]:
    """Compile-key factors: ``{}`` when off; active keys when on."""
    issue_value = issue()  # validate even when off
    threads_value = threads()
    if not enabled():
        return {}
    factors = {ENV: "1", ISSUE_ENV: issue_value}
    if threads_value != 1:
        factors[THREADS_ENV] = str(threads_value)
    if burst_zero():
        factors[BURST_ZERO_ENV] = "1"
    if fast_issue():
        factors[FAST_ISSUE_ENV] = "1"
    return factors
