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
"""X-K-LIVE: the whole step's live-row mask (`VLLM_TPU_MK_LIVE_ROWS`, default off).

With the key, `build_wholestep_call` sets `ExecSpec.live_rows` (`bucket_mode`)
and feeds the kernel's `live_rows` input from the step's query start locations
(`live_rows_inputs`); pad requests then skip their GDN pool-state gather DMAs
and pad rows add no routed experts (`megakernel/core/live_rows.py`). Live rows'
outputs are unchanged. `Qwen38WholeStep` logs `live_rows_construct_line` at
every engine start (a warm compile cache never traces the call).

`VLLM_TPU_MK_LIVE_GDN_COMPUTE` (mode 2: GDN pad requests also skip the
recurrence) builds mode 1 at 16 rows and below, as the reference did; above
that it is refused (not ported).
"""

from __future__ import annotations

import logging
from typing import Any

from vllm_torchtpu.megakernel.core.live_rows import LIVE_ROWS, live_rows_from_qsl
from vllm_torchtpu.models.qwen4_exp.experimental.megakernel import envs

# Mode 2 only from this many rows (the chunked GDN path, `ExecSpec.WIDE`).
LIVE_GDN_COMPUTE_MIN_ROWS = 17
XKL_LINE_PREFIX = "q38 X-K-LIVE whole-step ("

logger = logging.getLogger("vllm." + __name__)
_LOGGED = False
_REFUSED: set[int] = set()


def live_rows_mode() -> int:
    """0 off; 1 `VLLM_TPU_MK_LIVE_ROWS`; 2 also `VLLM_TPU_MK_LIVE_GDN_COMPUTE`."""
    if not envs.VLLM_TPU_MK_LIVE_ROWS:
        return 0
    return 2 if envs.VLLM_TPU_MK_LIVE_GDN_COMPUTE else 1


def bucket_mode(B: int) -> int:
    """`ExecSpec.live_rows` of the whole step at `B` rows (no logging).

    Raises for mode 2 above 16 rows (not ported).
    """
    mode = live_rows_mode()
    if mode >= 2 and 0 < B < LIVE_GDN_COMPUTE_MIN_ROWS:
        return 1
    if mode >= 2:
        raise ValueError(
            f"q38 X-K-LIVE: VLLM_TPU_MK_LIVE_GDN_COMPUTE=1 at bucket {B} (> 16 "
            "rows) is not supported; unset it (VLLM_TPU_MK_LIVE_ROWS=1 alone "
            "skips pad requests' GDN gather DMAs)"
        )
    return mode


def live_rows_for_bucket(B: int) -> int:
    """`bucket_mode(B)` for the call being built; logs the engagement lines."""
    global _LOGGED
    mode = bucket_mode(B)
    if live_rows_mode() >= 2 and B not in _REFUSED:
        _REFUSED.add(B)
        logger.info(
            "q38 X-K-LIVE whole step: VLLM_TPU_MK_LIVE_GDN_COMPUTE refused at %d rows "
            "(whole-state GDN path, VMEM); mode 1 there",
            B,
        )
    if mode and not _LOGGED:
        _LOGGED = True
        logger.info(
            "q38 X-K-LIVE whole step: VLLM_TPU_MK_LIVE_ROWS=1 "
            "VLLM_TPU_MK_LIVE_GDN_COMPUTE=%d (kernel input live_rows; GDN pad "
            "requests: gather DMAs skipped)",
            int(mode >= 2),
        )
    return mode


def live_rows_inputs(ex: Any, qsl: Any, NS: int, T: int) -> dict[str, Any]:
    """`{}` unless `ex.live_rows`; else the kernel's `live_rows` input."""
    if not getattr(ex, "live_rows", 0):
        return {}
    return {LIVE_ROWS: live_rows_from_qsl(qsl, NS, T)}


def live_rows_construct_line(tag: str, buckets: Any) -> str:
    """Log and return the X-K-LIVE line of record ("" when the key is off).

    Raises at bind for a bucket that would build the unported mode 2.
    """
    modes = [(int(b), bucket_mode(int(b))) for b in buckets]
    if not live_rows_mode():
        return ""
    msg = (
        f"{XKL_LINE_PREFIX}{tag}) built: VLLM_TPU_MK_LIVE_ROWS=1 modes "
        + ",".join(f"b{b}:{m}" for b, m in modes)
        + " (kernel input live_rows; the compiled whole step is keyed by the flag)"
    )
    logger.info(msg)
    return msg
