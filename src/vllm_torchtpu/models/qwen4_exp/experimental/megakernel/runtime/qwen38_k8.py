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
"""HIX-KERN K8 REC-SKIP (`VLLM_TPU_MK_KERN_REC_SKIP`, default off).

Holds the strict getter, bind-time refusals, and per-rank bind line called by
`Qwen38WholeStep.__init__`.
"""

from __future__ import annotations

import logging

from vllm_torchtpu.models.qwen4_exp.experimental.megakernel import envs

K8_BIND_PREFIX = "q38 HIX-KERN K8 bind rank="


def rec_skip_on() -> bool:
    """VLLM_TPU_MK_KERN_REC_SKIP (strict bool getter)."""
    return bool(getattr(envs, "VLLM_TPU_MK_KERN_REC_SKIP", False))


def _live_rows_mode() -> int:
    if not bool(getattr(envs, "VLLM_TPU_MK_LIVE_ROWS", False)):
        return 0
    return 2 if bool(getattr(envs, "VLLM_TPU_MK_LIVE_GDN_COMPUTE", False)) else 1


def k8_fields() -> dict[str, int]:
    return {
        "rec_skip": int(rec_skip_on()),
        "live_rows_mode": _live_rows_mode(),
        "gdn_ink": int(str(getattr(envs, "VLLM_TPU_MK_GDN_INK", "0") or "0")),
    }


def k8_check() -> None:
    """Refuse invalid K8 compositions at engine start."""
    f = k8_fields()
    if f["rec_skip"] and f["live_rows_mode"] != 1:
        raise ValueError(
            "q38 HIX-KERN K8: VLLM_TPU_MK_KERN_REC_SKIP=1 needs X-K-LIVE mode 1 "
            "(VLLM_TPU_MK_LIVE_ROWS=1, LIVE_GDN_COMPUTE unset); "
            f"live_rows_mode={f['live_rows_mode']}"
        )
    if f["rec_skip"] and (f["gdn_ink"] & 1):
        raise ValueError(
            "q38 HIX-KERN K8: VLLM_TPU_MK_KERN_REC_SKIP=1 is not composed with "
            "GDN-REC-WSHM (VLLM_TPU_MK_GDN_INK bit 1)"
        )


def k8_bind_line(rank: int) -> str:
    """Log and return this rank's K8 bind line; refuses invalid compositions first."""
    k8_check()
    f = k8_fields()
    fields = " ".join(f"{k}={v}" for k, v in f.items())
    msg = f"{K8_BIND_PREFIX}{int(rank)}: {fields}"
    logging.getLogger("vllm." + __name__).info(msg)
    return msg
