# SPDX-License-Identifier: Apache-2.0
"""q38 QSAGLUE-1 keys (QSA glue bundle, decode step; all default off).

Not registered in envs.py: raw env reads here, and
``tpu_compiler._tpu_compile_env_factors`` adds each key to the compile factors
only when it is set, so an unset key leaves the factors unchanged (the IDXX
pattern). Values are ``0`` / ``1`` (unset = ``0``); anything else raises.

- ``VLLM_TPU_QSA_STEP_PLAN``: the layer-invariant QSA step metadata built once
  per step and passed to every QSA layer as operands (see qsa_step_plan.py).
- ``VLLM_TPU_QSA_UNION_META_FIRST``: the union route builds ``union_metadata``
  before its ``lax.cond`` (the existing ``qsa_rpa._UNION_META_FIRST`` path), so
  the SparseCore union-metadata call is not inside a conditional branch. The
  union branch reads the same metadata; the per-row branch never reads it.
- ``VLLM_TPU_QSA_SELECTED_SELECTS``: ``qsa_rpa.selected_tokens`` fills each
  row's tail tokens with column selects instead of a scatter (the same
  values; the QSA-only form of VLLM_TPU_DECODE_ROWS_GLUE's QSA site).
"""

import os

ENV_KEYS = (
    "VLLM_TPU_QSA_STEP_PLAN",
    "VLLM_TPU_QSA_UNION_META_FIRST",
    "VLLM_TPU_QSA_SELECTED_SELECTS",
)


def _flag(name: str) -> bool:
    assert name in ENV_KEYS, name
    raw = os.environ.get(name, "").strip()
    if raw in ("", "0"):
        return False
    if raw == "1":
        return True
    raise ValueError(f"{name} must be 0 or 1 (unset = 0), got {raw!r}")


def step_plan() -> bool:
    return _flag("VLLM_TPU_QSA_STEP_PLAN")


def meta_first() -> bool:
    return _flag("VLLM_TPU_QSA_UNION_META_FIRST")


def selected_selects() -> bool:
    return _flag("VLLM_TPU_QSA_SELECTED_SELECTS")


# (key, shape) pairs already logged by engaged() in this process.
_LOGGED: set = set()


def engaged(key: str, fmt: str, *args) -> None:
    """One trace-time INFO line per (key, message) and process: Python at trace
    time only, nothing enters the traced program; a compile-cache hit re-traces
    nothing and prints nothing."""
    msg = fmt % args
    if (key, msg) in _LOGGED:
        return
    _LOGGED.add((key, msg))
    rank = -1
    try:
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():
            rank = dist.get_rank()
    except Exception:  # noqa: BLE001 - log only
        rank = -1
    from vllm_torchtpu.logger import init_logger

    init_logger(__name__).info(
        "q38 QSAGLUE-1 %s ENGAGED: rank=%d pid=%d %s", key, rank, os.getpid(), msg
    )
