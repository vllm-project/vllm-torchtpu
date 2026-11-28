"""The baseline kernels' env knobs, read from os.environ at access (trace) time.

Defaults are the q38mm baseline job's settings (job j-a962ec31), not the baseline repo's defaults.
"""
from __future__ import annotations

import os

_DEFAULTS: dict[str, int] = {
    "VLLM_TPU_QSA_PREFILL_UNION_KV_TILE": 512,
    "VLLM_TPU_QSA_PREFILL_BITSET_RANGE": 1,
    "VLLM_TPU_QSA_PREFILL_BITSET_OWNED": 1,
    "VLLM_TPU_QSA_PREFILL_BITSET_KERNEL": 1,
    "VLLM_TPU_QSA_PREFILL_BF16_MXU": 0,
    "VLLM_TPU_QSA_PREFILL_EXP2": 1,
    "VLLM_TPU_QSA_PREFILL_FP8_MXU": 0,
    "VLLM_TPU_QSA_PREFILL_BF16_SOFTMAX": 1,
    "VLLM_TPU_QSA_PREFILL_FOS": 2,
    "VLLM_TPU_QSA_PREFILL_LEAN_TILE": 1,
    "VLLM_TPU_QSA_PREFILL_MXU_ROWSUM": 0,
    "VLLM_TPU_QSA_PREFILL_LEAN": 1,
    "VLLM_TPU_QSA_PREFILL_ALIGN_GATHER": 1,
    "VLLM_TPU_QSA_PREFILL_ALIGNED_STARTS": 1,
    "VLLM_TPU_QSA_PREFILL_LIVE_MASK_PADDED": 1,
    "VLLM_TPU_QSA_BF16_REDUCE_PRECISION": 0,
}


def __getattr__(name: str) -> int:
    if name not in _DEFAULTS:
        raise AttributeError(name)
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return _DEFAULTS[name]
    if raw.lower() in ("true", "false"):
        return int(raw.lower() == "true")
    return int(raw)
