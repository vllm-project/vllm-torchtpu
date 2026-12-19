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
"""Stage-3 connector sub-mark timing hooks (``VLLM_TPU_S3_SUBMARKS``).

Default off: zero timing calls in ``TPURaidenConnectorWorker``. When
``VLLM_TPU_S3_SUBMARKS=1``, Stage-3 submit passes charge per-phase durations
(``s3_adm``, ``s3_res``, ``s3_exp``, ``s3_stage``, ``s3_ag``, ``s3_disp``,
``s3_pass``, ``s3_sync``) via :func:`charge`.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable

from vllm.logger import init_logger

from vllm_torchtpu import envs

logger = init_logger(__name__)

# Read once (envs reads are not free); tests patch this module attribute.
SUBMARKS: bool = bool(envs.VLLM_TPU_S3_SUBMARKS)

_CHARGE_FN: Callable[[str, int], None] | None = None
_CHARGE_RESOLVED: bool = False


def charge(name: str, ns: int) -> None:
    """Record a Stage-3 sub-mark duration in nanoseconds."""
    global _CHARGE_FN, _CHARGE_RESOLVED
    if not _CHARGE_RESOLVED:
        _CHARGE_RESOLVED = True
        try:
            _hp = importlib.import_module("vllm_torchtpu.runner.host_phases")

            _CHARGE_FN = _hp.charge
        except ImportError:
            logger.warning(
                "VLLM_TPU_S3_SUBMARKS=1 is set, but vllm_torchtpu.runner.host_phases "
                "is unavailable; Stage-3 sub-mark timings will not be recorded."
            )
            _CHARGE_FN = None
    if _CHARGE_FN is not None:
        _CHARGE_FN(name, ns)
