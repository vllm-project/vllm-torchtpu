# SPDX-FileCopyrightText: Copyright contributors to the tpu-inference project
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
# pyrefly: ignore-errors
"""Per-setup options of the Qwen3.8 megakernel.

The served reference read these as environment variables; here they are the
model plan's feature values of the same names (`plan.KERNEL_OPTIONS`), pushed
through `configure`. Until then (unit tests) each holds its reference default.
Megakernel modules read ``mk_options.NAME``; they never import the plan.
"""

from typing import Any

_OPTIONS: dict[str, Any] = {
    "VLLM_KV_CACHE_LAYOUT": None,
    "VLLM_TPU_DRAFT_LM_HEAD_FP8": False,
    "VLLM_TPU_FUSED_DRAFT_LOOP": False,
    "VLLM_TPU_MEGAKERNEL": "",
    "VLLM_TPU_MK_AR_HIER_SMALL": False,
    "VLLM_TPU_MK_BUCKET_TUNE": False,
    "VLLM_TPU_MK_BUCKET_TUNE_WIDE": False,
    "VLLM_TPU_MK_COMPRESSED_UNIQUE_WRITE": False,
    "VLLM_TPU_MK_DRAFT": False,
    "VLLM_TPU_MK_DRAFT_LOOP": False,
    "VLLM_TPU_MK_EXPERT_COPIES": 0,
    "VLLM_TPU_MK_HC_FP8": False,
    "VLLM_TPU_MK_QSA_UNION_SPLIT": 0,
    "VLLM_TPU_MK_QSA_THR_FAST": "0",
    "VLLM_TPU_MK_QSA_XMERGE": False,
    "VLLM_TPU_MK_QSA_XREQ_PREFETCH": 0,
    "VLLM_TPU_MK_QSEL_ASYNC": False,
    "VLLM_TPU_MK_SCATTER_DEEP": False,
    "VLLM_TPU_MK_STACKED_QSA_WRITES": False,
    "VLLM_TPU_MK_TRYFWD_LEAN": False,
    "VLLM_TPU_MK_WHOLE_BATCHED_INPUTS": False,
    "VLLM_TPU_MK_WHOLE_L45": False,
    "VLLM_TPU_MK_WHOLE_L47": False,
    "VLLM_TPU_MK_WHOLE_SKIP_IDLE": False,
    "VLLM_TPU_MTP_DRAFT_ROWS": False,
    "VLLM_TPU_MTP_LOOP_MAIN_KV_ONLY": False,
    "VLLM_TPU_PREFLAT_FWD_ARGS": False,
    "VLLM_TPU_QSA_COMPRESSED_DCP": False,
    "VLLM_TPU_QSA_COMPRESSED_RUN_WRITE": True,
    "VLLM_TPU_QSA_MTP_KV_DCP": False,
}


def configure(**options: Any) -> None:
    """Set the per-setup options (keys of ``_OPTIONS``)."""
    unknown = set(options) - set(_OPTIONS)
    if unknown:
        raise ValueError(f"unknown options: {sorted(unknown)}")
    _OPTIONS.update(options)


def __getattr__(name: str) -> Any:
    try:
        return _OPTIONS[name]
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None


def __dir__() -> list[str]:
    return sorted(_OPTIONS)
