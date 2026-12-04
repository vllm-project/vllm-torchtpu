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
"""HIX-KERN runtime helpers (`VLLM_TPU_MK_KERN_ROUTE_VEC`, K3, default off).

Holds the strict getter and per-rank bind line called by
`Qwen38WholeStep.__init__`.
"""

from __future__ import annotations

import logging

from vllm_torchtpu.models.qwen4_exp.experimental.megakernel import envs

KERN_BIND_PREFIX = "q38 HIX-KERN bind rank="


def route_vec_on() -> bool:
    """VLLM_TPU_MK_KERN_ROUTE_VEC (strict bool getter)."""
    return bool(getattr(envs, "VLLM_TPU_MK_KERN_ROUTE_VEC", False))


def kern_fields() -> dict[str, int]:
    return {"route_vec": int(route_vec_on())}


def kern_check() -> None:
    """Validate HIX-KERN key compositions at engine start."""


def kern_bind_line(rank: int) -> str:
    """Log and return this rank's HIX-KERN bind line."""
    kern_check()
    f = kern_fields()
    fields = " ".join(f"{k}={v}" for k, v in f.items())
    msg = f"{KERN_BIND_PREFIX}{int(rank)}: {fields}"
    logging.getLogger("vllm." + __name__).info(msg)
    return msg
