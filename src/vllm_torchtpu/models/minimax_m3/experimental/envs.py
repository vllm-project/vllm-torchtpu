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
"""The served reference config's environment variables that experimental
code reads (moved code keeps its env reads: same names, parsers and defaults).

Generated from the reference ``vllm_torchtpu/envs.py``: same names, parsers and
defaults, read lazily on attribute access like the shared ``envs`` module.
"""

import math
import os
import sys
from collections.abc import Callable
from typing import Any

from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)


def env_with_choices(
    env_name: str,
    default: str | None,
    choices: list[str] | Callable[[], list[str]],
    case_sensitive: bool = True,
) -> Callable[[], str | None]:
    """
    Create a lambda that validates environment variable against allowed choices

    Args:
        env_name: Name of the environment variable
        default: Default value if not set (can be None)
        choices: List of valid string options or callable that returns list
        case_sensitive: Whether validation should be case sensitive

    Returns:
        Lambda function for environment_variables dict
    """

    def _get_validated_env() -> str | None:
        value = os.getenv(env_name)  # experimental-env-read: served reference flags
        if value is None:
            return default

        # Resolve choices if it's a callable (for lazy loading)
        actual_choices = choices() if callable(choices) else choices

        if not case_sensitive:
            check_value = value.lower()
            check_choices = [choice.lower() for choice in actual_choices]
        else:
            check_value = value
            check_choices = actual_choices

        if check_value not in check_choices:
            raise ValueError(
                f"Invalid value '{value}' for {env_name}. "
                f"Valid options: {actual_choices}."
            )

        return value

    return _get_validated_env


_TRUE_STRINGS = ("true", "1", "yes", "on")
_FALSE_STRINGS = ("false", "0", "no", "off")
DEFAULT_INDEXER_KV_CACHE_MODE = "sal"


def env_bool(env_name: str, default: bool = False) -> Callable[[], bool]:
    """
    Accepts numeric strings ("0", "1"), boolean strings ("true", "false"),
    and the yes/no and on/off spellings, in any case. Anything else raises:
    a misspelled flag is a launch-script bug, and silently falling back to
    the default hides it until someone wonders why the knob did nothing.
    """

    def _get_bool_env() -> bool:
        value = os.getenv(env_name)  # experimental-env-read: served reference flags
        if value is None or value.strip() == "":
            return default

        value_lower = value.strip().lower()
        if value_lower in _TRUE_STRINGS:
            return True
        if value_lower in _FALSE_STRINGS:
            return False
        raise ValueError(
            f"Invalid boolean value '{value}' for {env_name}. "
            f"Valid options: {_TRUE_STRINGS + _FALSE_STRINGS} "
            f"(any case)."
        )

    return _get_bool_env


def env_int(env_name: str, default: int) -> Callable[[], int]:
    """Integer knob with a default. An unparseable value raises rather than
    falling back, for the same reason as ``env_bool``."""

    def _get_int_env() -> int:
        value = os.getenv(env_name)  # experimental-env-read: served reference flags
        if value is None or value.strip() == "":
            return default
        try:
            return int(value)
        except ValueError as exc:
            raise ValueError(
                f"Invalid value '{value}' for {env_name}: must be an integer."
            ) from exc

    return _get_int_env


def env_nonnegative_int(env_name: str, default: int) -> Callable[[], int]:
    """Integer knob that must not be negative.

    Pool sizes and slot counts use this. A negative value is rejected rather
    than clamped: it reaches ``ThreadPoolExecutor(max_workers=...)`` and
    similar, where silently substituting the default hides the typo and the
    process runs with a pool size nobody asked for.
    """
    return _nonnegative(env_int(env_name, default), env_name)


def _nonnegative(parse: Callable[[], Any], env_name: str) -> Callable[[], Any]:
    """Wrap a number parser so a negative value raises instead of passing."""

    def _get_nonnegative_env() -> Any:
        value = parse()
        if value < 0:
            raise ValueError(f"Invalid value '{value}' for {env_name}: must be >= 0.")
        return value

    return _get_nonnegative_env


def env_float(env_name: str, default: float) -> Callable[[], float]:
    """Float knob with a default. An unparseable value raises."""

    def _get_float_env() -> float:
        value = os.getenv(env_name)  # experimental-env-read: served reference flags
        if value is None or value.strip() == "":
            return default
        try:
            return float(value)
        except ValueError as exc:
            raise ValueError(
                f"Invalid value '{value}' for {env_name}: must be a number."
            ) from exc

    return _get_float_env


def env_nonnegative_float(env_name: str, default: float) -> Callable[[], float]:
    """Float knob that must be finite and not negative.

    `nan` and `inf` parse as floats but are rejected: as a timeout, `nan`
    compares false against everything and `inf` never expires.
    """
    parse = _nonnegative(env_float(env_name, default), env_name)

    def _get_nonnegative_float_env() -> float:
        value = parse()
        if not math.isfinite(value):
            raise ValueError(f"Invalid value '{value}' for {env_name}: must be finite.")
        return value

    return _get_nonnegative_float_env


def env_str(env_name: str, default: str) -> Callable[[], str]:
    """String knob with a default, surrounding whitespace stripped."""

    def _get_str_env() -> str:
        value = os.getenv(env_name)  # experimental-env-read: served reference flags
        if value is None:
            return default
        return value.strip()

    return _get_str_env


def env_optional_bool(env_name: str) -> Callable[[], bool | None]:
    """
    Same parsing as ``env_bool``, but an unset variable reads as ``None`` so
    callers can tell "explicitly disabled" from "not configured".
    """
    parse_bool = env_bool(env_name)

    def _get_optional_bool_env() -> bool | None:
        if not os.getenv(env_name):  # experimental-env-read: served reference flags
            return None
        return parse_bool()

    return _get_optional_bool_env


def env_nonnegative_int_or_auto(env_name: str) -> Callable[[], int | None]:
    """Size knob where unset, empty or ``auto`` (any case) reads as ``None``,
    meaning the caller picks the value itself. Anything else must parse as
    an integer that is not negative."""
    parse_int = env_nonnegative_int(env_name, 0)

    def _get_nonnegative_int_or_auto_env() -> int | None:
        value = os.getenv(env_name)  # experimental-env-read: served reference flags
        if value is None or value.strip().lower() in ("", "auto"):
            return None
        return parse_int()

    return _get_nonnegative_int_or_auto_env


def env_optional_int(env_name: str) -> Callable[[], int | None]:
    """
    Integer parsing where, like ``env_optional_bool``, an unset or empty
    variable reads as ``None`` so callers can tell "explicitly set" from
    "not configured".
    """

    def _get_optional_int_env() -> int | None:
        value = os.getenv(env_name)  # experimental-env-read: served reference flags
        if value is None or value == "":
            return None
        return int(value)

    return _get_optional_int_env


def env_positive_int_or_none(env_name: str) -> Callable[[], int | None]:
    """Optional size knob that must be greater than zero when it is set.

    Unset or empty reads as ``None``, meaning the feature is off.
    """
    parse_int = env_optional_int(env_name)

    def _get_positive_int_or_none_env() -> int | None:
        value = parse_int()
        if value is not None and value <= 0:
            raise ValueError(f"Invalid value '{value}' for {env_name}: must be > 0.")
        return value

    return _get_positive_int_or_none_env


environment_variables: dict[str, Callable[[], Any]] = {
    "MOE_FUSED_EP_ENABLE_W4A8": env_bool("MOE_FUSED_EP_ENABLE_W4A8"),
    "MOE_FUSED_EP_KERNEL_IMPL": env_with_choices(
        "MOE_FUSED_EP_KERNEL_IMPL", None, ["v2", "adaptive"]
    ),
    "MOE_REQUANTIZE_BLOCK_SIZE": lambda: int(block_size)
    if (block_size := os.getenv("MOE_REQUANTIZE_BLOCK_SIZE"))  # experimental-env-read: served reference flags  # noqa: E501
    is not None  # experimental-env-read: served reference flags
    else None,
    "ONEHOT_MOE_PERMUTE_THRESHOLD": env_optional_int("ONEHOT_MOE_PERMUTE_THRESHOLD"),
    "RAGGED_GATHER_REDUCE_VERSION": env_with_choices(
        "RAGGED_GATHER_REDUCE_VERSION", "v2", ["v1", "v2", "v3"]
    ),
    "TPU_DCP_RS_OUT_PRECISION": env_bool("TPU_DCP_RS_OUT_PRECISION", default=True),
    "TPU_DRAFT_DCP_PAIR_MERGE": env_bool("TPU_DRAFT_DCP_PAIR_MERGE", default=False),
    "TPU_DRAFT_DCP_PAIR_MERGE_BLOCK": env_bool(
        "TPU_DRAFT_DCP_PAIR_MERGE_BLOCK", default=False
    ),
    # The DSpark greedy Markov chain as one Pallas call over the vocab-parallel
    # head (DSpark draft markov_chain); self-tested when armed. Same ids.
    "TPU_DSPARK_MARKOV_KERNEL": env_bool("TPU_DSPARK_MARKOV_KERNEL", default=False),
    "TPU_FP8_LM_HEAD": env_bool("TPU_FP8_LM_HEAD", default=False),
    "TPU_GMM_FP8_W8A8": env_bool("TPU_GMM_FP8_W8A8", default=False),
    "TPU_GMM_V2_DECODE_STREAM": env_str("TPU_GMM_V2_DECODE_STREAM", ""),
    "TPU_HOST_SAMPLING_PARAMS_REUSE": env_bool(
        "TPU_HOST_SAMPLING_PARAMS_REUSE", default=False
    ),
    "TPU_HOST_STAGE_TIMING_HOST_ONLY": env_bool(
        "TPU_HOST_STAGE_TIMING_HOST_ONLY", default=False
    ),
    "TPU_MINIMAX_M3_DCP4_FUSED_DECODE_MAX_TOKENS": env_nonnegative_int(
        "TPU_MINIMAX_M3_DCP4_FUSED_DECODE_MAX_TOKENS", 0
    ),
    "TPU_MINIMAX_M3_DCP_EXCHANGE_ASYNC": env_bool(
        "TPU_MINIMAX_M3_DCP_EXCHANGE_ASYNC", default=False
    ),
    "TPU_MINIMAX_M3_DCP_EXCHANGE_DIRECT": env_bool(
        "TPU_MINIMAX_M3_DCP_EXCHANGE_DIRECT", default=False
    ),
    "TPU_MINIMAX_M3_DCP_EXCHANGE_IN_FLIGHT": env_nonnegative_int(
        "TPU_MINIMAX_M3_DCP_EXCHANGE_IN_FLIGHT", 8
    ),
    "TPU_MINIMAX_M3_DCP_EXCHANGE_SCALES": env_bool(
        "TPU_MINIMAX_M3_DCP_EXCHANGE_SCALES", default=False
    ),
    "TPU_MINIMAX_M3_DCP_FUSED_DECODE_MAX_TOKENS": env_nonnegative_int(
        "TPU_MINIMAX_M3_DCP_FUSED_DECODE_MAX_TOKENS", 0
    ),
    "TPU_MINIMAX_M3_DCP_HEADS_MERGE_A2A_MAX_TOKENS": env_nonnegative_int(
        "TPU_MINIMAX_M3_DCP_HEADS_MERGE_A2A_MAX_TOKENS", 0
    ),
    "TPU_MINIMAX_M3_DCP_HP_DECODE_MERGE_A2A": env_bool(
        "TPU_MINIMAX_M3_DCP_HP_DECODE_MERGE_A2A", default=False
    ),
    "TPU_MINIMAX_M3_DCP_HP_PREFILL_CONFIG": env_str(
        "TPU_MINIMAX_M3_DCP_HP_PREFILL_CONFIG", ""
    ),
    "TPU_MINIMAX_M3_DCP_HP_ROUND_FACTOR": env_nonnegative_int(
        "TPU_MINIMAX_M3_DCP_HP_ROUND_FACTOR", 1
    ),
    "TPU_MINIMAX_M3_DCP_HP_ROUND_LADDER": env_str(
        "TPU_MINIMAX_M3_DCP_HP_ROUND_LADDER", ""
    ),
    "TPU_MINIMAX_M3_DCP_HP_ROW_SPLIT": env_bool(
        "TPU_MINIMAX_M3_DCP_HP_ROW_SPLIT", default=False
    ),
    "TPU_MINIMAX_M3_DCP_KV_GATHER_HEAD_MAJOR": env_bool(
        "TPU_MINIMAX_M3_DCP_KV_GATHER_HEAD_MAJOR", default=False
    ),
    "TPU_MINIMAX_M3_DCP_LSE_PLANES": env_bool(
        "TPU_MINIMAX_M3_DCP_LSE_PLANES", default=False
    ),
    "TPU_MINIMAX_M3_DCP_MERGE_A2A_MAX_TOKENS": env_nonnegative_int(
        "TPU_MINIMAX_M3_DCP_MERGE_A2A_MAX_TOKENS", 0
    ),
    "TPU_MINIMAX_M3_DCP_MERGE_KERNEL_MIN_CANDIDATES": env_nonnegative_int(
        "TPU_MINIMAX_M3_DCP_MERGE_KERNEL_MIN_CANDIDATES", 64
    ),
    "TPU_MINIMAX_M3_DCP_MERGE_LANE_SELECT": env_bool(
        "TPU_MINIMAX_M3_DCP_MERGE_LANE_SELECT", default=False
    ),
    "TPU_MINIMAX_M3_DCP_QCAND_GATHER_MAX_TOKENS": env_nonnegative_int(
        "TPU_MINIMAX_M3_DCP_QCAND_GATHER_MAX_TOKENS", 0
    ),
    "TPU_MINIMAX_M3_DSPARK_CONTEXT_KV_CAT": env_bool(
        "TPU_MINIMAX_M3_DSPARK_CONTEXT_KV_CAT", default=False
    ),
    "TPU_MINIMAX_M3_DSPARK_ONE_KV_WRITE": env_bool(
        "TPU_MINIMAX_M3_DSPARK_ONE_KV_WRITE", default=False
    ),
    "TPU_MINIMAX_M3_FP8_CAST_IN_TORCH": env_bool(
        "TPU_MINIMAX_M3_FP8_CAST_IN_TORCH", default=False
    ),
    "TPU_MINIMAX_M3_FP8_CAST_MIN_ROWS": env_nonnegative_int(
        "TPU_MINIMAX_M3_FP8_CAST_MIN_ROWS", 0
    ),
    "TPU_MINIMAX_M3_FP8_CAST_NORM": env_bool(
        "TPU_MINIMAX_M3_FP8_CAST_NORM", default=False
    ),
    "TPU_MINIMAX_M3_FP8_CAST_SKIP": env_str(
        "TPU_MINIMAX_M3_FP8_CAST_SKIP", "shared_experts.gate_up_proj"
    ),
    "TPU_MINIMAX_M3_FP8_DRAFT_LINEARS": env_bool(
        "TPU_MINIMAX_M3_FP8_DRAFT_LINEARS", default=False
    ),
    "TPU_MINIMAX_M3_FP8_LINEARS": env_bool("TPU_MINIMAX_M3_FP8_LINEARS", default=True),
    "TPU_MINIMAX_M3_FP8_SPLIT_MAX_ROWS": env_nonnegative_int(
        "TPU_MINIMAX_M3_FP8_SPLIT_MAX_ROWS", 0
    ),
    "TPU_MINIMAX_M3_FP8_SPLIT_MIN_ROWS": env_nonnegative_int(
        "TPU_MINIMAX_M3_FP8_SPLIT_MIN_ROWS", 0
    ),
    "TPU_MINIMAX_M3_FP8_W8A8_MAX_ROWS": env_nonnegative_int(
        "TPU_MINIMAX_M3_FP8_W8A8_MAX_ROWS", 0
    ),
    "TPU_MINIMAX_M3_FP8_W8A8_MIN_ROWS": env_nonnegative_int(
        "TPU_MINIMAX_M3_FP8_W8A8_MIN_ROWS", 0
    ),
    "TPU_MINIMAX_M3_HP_EXCHANGE_OVERLAP_INDEXER": env_bool(
        "TPU_MINIMAX_M3_HP_EXCHANGE_OVERLAP_INDEXER", default=False
    ),
    "TPU_MINIMAX_M3_INDEXER_DECODE_OPT": env_str(
        "TPU_MINIMAX_M3_INDEXER_DECODE_OPT", ""
    ),
    "TPU_MINIMAX_M3_INDEXER_K20": env_str("TPU_MINIMAX_M3_INDEXER_K20", ""),
    "TPU_MINIMAX_M3_INDEXER_PREFILL_OPT": env_str(
        "TPU_MINIMAX_M3_INDEXER_PREFILL_OPT", ""
    ),
    "TPU_MINIMAX_M3_INDEX_FOLD_OPT": lambda: os.getenv(  # experimental-env-read: served reference flags  # noqa: E501
        "TPU_MINIMAX_M3_INDEX_FOLD_OPT", ""
    ),
    "TPU_MINIMAX_M3_KV4_INDEXER_LARGE_BLOCK_Q": env_nonnegative_int(
        "TPU_MINIMAX_M3_KV4_INDEXER_LARGE_BLOCK_Q", 0
    ),
    "TPU_MINIMAX_M3_KV4_SHARED_SCALES": env_bool(
        "TPU_MINIMAX_M3_KV4_SHARED_SCALES", default=False
    ),
    "TPU_MINIMAX_M3_MSA_DECODE_G24": env_bool(
        "TPU_MINIMAX_M3_MSA_DECODE_G24", default=False
    ),
    "TPU_MINIMAX_M3_MSA_INDEX_REUSE_DECODE": env_str(
        "TPU_MINIMAX_M3_MSA_INDEX_REUSE_DECODE", ""
    ),
    "TPU_MINIMAX_M3_MSA_INDEX_SPLIT_MAX_TOKENS": env_nonnegative_int(
        "TPU_MINIMAX_M3_MSA_INDEX_SPLIT_MAX_TOKENS", 0
    ),
    "TPU_MINIMAX_M3_MSA_INDEX_SPLIT_MIN_TOKENS": env_nonnegative_int(
        "TPU_MINIMAX_M3_MSA_INDEX_SPLIT_MIN_TOKENS", 0
    ),
    "TPU_MINIMAX_M3_MSA_MAX_FREE": env_bool(
        "TPU_MINIMAX_M3_MSA_MAX_FREE", default=False
    ),
    "TPU_MINIMAX_M3_MSA_MXU_MASK": env_bool(
        "TPU_MINIMAX_M3_MSA_MXU_MASK", default=False
    ),
    "TPU_MINIMAX_M3_MSA_MXU_PAGE_HITS": env_bool(
        "TPU_MINIMAX_M3_MSA_MXU_PAGE_HITS", default=False
    ),
    "TPU_MINIMAX_M3_MSA_PAGE_CACHE_SORT": env_str(
        "TPU_MINIMAX_M3_MSA_PAGE_CACHE_SORT", ""
    ),
    "TPU_MINIMAX_M3_MSA_PAGE_CACHE_WIDTHS": env_str(
        "TPU_MINIMAX_M3_MSA_PAGE_CACHE_WIDTHS", ""
    ),
    "TPU_MINIMAX_M3_MSA_PREFILL_ADAPTIVE": env_str(
        "TPU_MINIMAX_M3_MSA_PREFILL_ADAPTIVE", ""
    ),
    "TPU_MINIMAX_M3_MSA_PREFILL_FP8_OPT": env_str(
        "TPU_MINIMAX_M3_MSA_PREFILL_FP8_OPT", ""
    ),
    "TPU_MINIMAX_M3_MSA_PREFILL_PAIRS": env_nonnegative_float(
        "TPU_MINIMAX_M3_MSA_PREFILL_PAIRS", 0.0
    ),
    "TPU_MINIMAX_M3_MSA_PREFILL_PRECISION": env_str(
        "TPU_MINIMAX_M3_MSA_PREFILL_PRECISION", ""
    ),
    "TPU_MINIMAX_M3_MSA_WRITE_RUNS_IN_KERNEL_MAX_TOKENS": env_nonnegative_int(
        "TPU_MINIMAX_M3_MSA_WRITE_RUNS_IN_KERNEL_MAX_TOKENS", 0
    ),
    "TPU_MINIMAX_M3_NORM_WEIGHT_HOIST": env_bool(
        "TPU_MINIMAX_M3_NORM_WEIGHT_HOIST", default=False
    ),
    "TPU_MINIMAX_M3_PT16": env_bool("TPU_MINIMAX_M3_PT16", default=False),
    "TPU_MINIMAX_M3_QK_NORM_ROPE_BLOCK_TOKENS": env_int(
        "TPU_MINIMAX_M3_QK_NORM_ROPE_BLOCK_TOKENS", 0
    ),
    "TPU_MINIMAX_M3_SHARED_IN_COMBINE": env_bool(
        "TPU_MINIMAX_M3_SHARED_IN_COMBINE", default=False
    ),
    "TPU_MINIMAX_M3_SHARED_IN_COMBINE_MIN_TOKENS": env_nonnegative_int(
        "TPU_MINIMAX_M3_SHARED_IN_COMBINE_MIN_TOKENS", 4096
    ),
    "TPU_MINIMAX_M3_SP_A2A_E4M3": env_bool("TPU_MINIMAX_M3_SP_A2A_E4M3", default=False),
    "TPU_MINIMAX_M3_SP_A2A_OPROJ": env_with_choices(
        "TPU_MINIMAX_M3_SP_A2A_OPROJ", "off", ["off", "gather", "replicate"]
    ),
    "TPU_MINIMAX_M3_SP_ATTN_PIECES": env_bool(
        "TPU_MINIMAX_M3_SP_ATTN_PIECES", default=False
    ),
    "TPU_MINIMAX_M3_SP_DENSE_FFN_PER_PIECE": env_bool(
        "TPU_MINIMAX_M3_SP_DENSE_FFN_PER_PIECE", default=False
    ),
    "TPU_MINIMAX_M3_SP_E4M3_QKV": env_bool("TPU_MINIMAX_M3_SP_E4M3_QKV", default=False),
    "TPU_MINIMAX_M3_SP_E4M3_SHARED": env_bool(
        "TPU_MINIMAX_M3_SP_E4M3_SHARED", default=False
    ),
    "TPU_MINIMAX_M3_SP_FFN_GATHER_PIECES": env_bool(
        "TPU_MINIMAX_M3_SP_FFN_GATHER_PIECES", default=True
    ),
    "TPU_MINIMAX_M3_SP_FFN_PIECES": env_nonnegative_int(
        "TPU_MINIMAX_M3_SP_FFN_PIECES", 1
    ),
    "TPU_MINIMAX_M3_SP_FFN_PIECES_MIN_TOKENS": env_nonnegative_int(
        "TPU_MINIMAX_M3_SP_FFN_PIECES_MIN_TOKENS", 4096
    ),
    "TPU_MINIMAX_M3_SP_FP8_ATTN_GATHER": env_bool(
        "TPU_MINIMAX_M3_SP_FP8_ATTN_GATHER", default=False
    ),
    "TPU_MINIMAX_M3_SP_FP8_GATHER": env_bool(
        "TPU_MINIMAX_M3_SP_FP8_GATHER", default=False
    ),
    "TPU_MINIMAX_M3_SP_FUSED_NORM": env_bool(
        "TPU_MINIMAX_M3_SP_FUSED_NORM", default=False
    ),
    "TPU_MINIMAX_M3_SP_HIER_RS": env_bool("TPU_MINIMAX_M3_SP_HIER_RS", default=False),
    "TPU_MINIMAX_M3_SP_HIER_RS_MIN_TOKENS": env_nonnegative_int(
        "TPU_MINIMAX_M3_SP_HIER_RS_MIN_TOKENS", 8192
    ),
    "TPU_MINIMAX_M3_SP_MIN_TOKENS": env_nonnegative_int(
        "TPU_MINIMAX_M3_SP_MIN_TOKENS", 4096
    ),
    "TPU_MINIMAX_M3_SP_MODE": env_with_choices(
        "TPU_MINIMAX_M3_SP_MODE", "off", ["off", "attn", "full"]
    ),
    "TPU_MINIMAX_M3_SP_QRS": env_bool("TPU_MINIMAX_M3_SP_QRS", default=False),
    "TPU_MINIMAX_M3_SP_QRS_MIN_TOKENS": env_nonnegative_int(
        "TPU_MINIMAX_M3_SP_QRS_MIN_TOKENS", 2048
    ),
    "TPU_MOE_BOUNDED_ONEHOT": env_bool("TPU_MOE_BOUNDED_ONEHOT", True),
    "TPU_MOE_COUNTING_SORT": env_bool("TPU_MOE_COUNTING_SORT", True),
    "TPU_MOE_DENSE_EXPERT_THRESHOLD": env_nonnegative_int(
        "TPU_MOE_DENSE_EXPERT_THRESHOLD", 0
    ),
    "TPU_MOE_DENSE_FP4_MAX_TOKENS": env_nonnegative_int(
        "TPU_MOE_DENSE_FP4_MAX_TOKENS", 16
    ),
    "TPU_MOE_DENSE_FP4_SPARSE_MAX_TOKENS": env_nonnegative_int(
        "TPU_MOE_DENSE_FP4_SPARSE_MAX_TOKENS", 0
    ),
    "TPU_MOE_EXPERT_PERMUTATION": env_str("TPU_MOE_EXPERT_PERMUTATION", ""),
    "TPU_MOE_FLAT_ROUTING_MIN_TOKENS": env_nonnegative_int(
        "TPU_MOE_FLAT_ROUTING_MIN_TOKENS", 0
    ),
    "TPU_MOE_NVFP4_SKIP_PADDED": env_bool("TPU_MOE_NVFP4_SKIP_PADDED"),
    "TPU_MOE_ONEHOT_BOUNDED_SUBLANE_TOKENS": env_bool(
        "TPU_MOE_ONEHOT_BOUNDED_SUBLANE_TOKENS", default=False
    ),
    "TPU_MOE_ONEHOT_COMBINE_FLAT": env_bool("TPU_MOE_ONEHOT_COMBINE_FLAT"),
    "TPU_MOE_ONEHOT_COMBINE_FLAT_MAX_ROUTES": env_int(
        "TPU_MOE_ONEHOT_COMBINE_FLAT_MAX_ROUTES", 0
    ),
    "TPU_MOE_OWNER_OUTPUT_MODE": env_with_choices(
        "TPU_MOE_OWNER_OUTPUT_MODE", "off", ["off", "on"], case_sensitive=False
    ),
    "TPU_MOE_REPLICA_ASSIGN_FAST": env_bool("TPU_MOE_REPLICA_ASSIGN_FAST"),
    "TPU_MOE_REPLICA_ASSIGN_MOVES": env_bool("TPU_MOE_REPLICA_ASSIGN_MOVES"),
    "TPU_MOE_REPLICA_ASSIGN_REFINE": env_nonnegative_int(
        "TPU_MOE_REPLICA_ASSIGN_REFINE", 0
    ),
    "TPU_MOE_ROUTER_TOPK": env_with_choices(
        "TPU_MOE_ROUTER_TOPK", "rowmax", ["sort", "rowmax"]
    ),
    "TPU_MOE_ROUTER_TOPK_VALUES": env_bool("TPU_MOE_ROUTER_TOPK_VALUES"),
    "TPU_MOE_ROUTE_TRACE": env_nonnegative_int("TPU_MOE_ROUTE_TRACE", 0),
    "TPU_MOE_ROUTE_TRACE_EVERY": env_nonnegative_int("TPU_MOE_ROUTE_TRACE_EVERY", 8192),
    "TPU_MOE_ROUTE_TRACE_MIN_TOKENS": env_nonnegative_int(
        "TPU_MOE_ROUTE_TRACE_MIN_TOKENS", 0
    ),
    "TPU_MOE_SINGLE_SORT": env_bool("TPU_MOE_SINGLE_SORT", True),
    "TPU_MOE_SKIP_PADDED_MIN_ROUTES": env_nonnegative_int(
        "TPU_MOE_SKIP_PADDED_MIN_ROUTES", 0
    ),
    "TPU_MOE_SKIP_PADDED_TOKENS": env_bool("TPU_MOE_SKIP_PADDED_TOKENS"),
    "TPU_MOE_TC_COMBINE": env_bool("TPU_MOE_TC_COMBINE"),
    "TPU_MOE_TC_COMBINE_MIN_TOKENS": env_nonnegative_int(
        "TPU_MOE_TC_COMBINE_MIN_TOKENS", 0
    ),
    "TPU_MOE_TC_COMBINE_PIECES": env_nonnegative_int("TPU_MOE_TC_COMBINE_PIECES", 1),
    "TPU_MOE_TC_COMBINE_V2": env_bool("TPU_MOE_TC_COMBINE_V2"),
    "TPU_MOE_TP_DENSE_FP4_BD2": env_bool("TPU_MOE_TP_DENSE_FP4_BD2"),
    "TPU_MOE_TP_DENSE_FP4_MAX_TOKENS": env_nonnegative_int(
        "TPU_MOE_TP_DENSE_FP4_MAX_TOKENS", 0
    ),
    "TPU_MOE_V3_PAYLOAD_SORT": env_bool("TPU_MOE_V3_PAYLOAD_SORT"),
    "TPU_MOE_VALID_COUNT_FROM_SORT": env_bool("TPU_MOE_VALID_COUNT_FROM_SORT"),
    # Raiden host-store tuning (the served reference's env flags): the config
    # hook copies them into the Raiden connector's extra config
    # (`hooks._raiden_host_store_defaults`); explicit keys win.
    "TPU_RAIDEN_FLUSH_REAL_REUSE": env_bool(
        "TPU_RAIDEN_FLUSH_REAL_REUSE", default=False
    ),
    "TPU_RAIDEN_LRU_REFRESH": env_int("TPU_RAIDEN_LRU_REFRESH", 0),
    "TPU_RAIDEN_STAGED_RESCUE": env_bool("TPU_RAIDEN_STAGED_RESCUE", default=False),
    "TPU_RAIDEN_STAGED_RESCUE_SPLIT": env_bool(
        "TPU_RAIDEN_STAGED_RESCUE_SPLIT", default=False
    ),
    "TPU_REUSE_UNCHANGED_BLOCK_TABLES": env_bool(
        "TPU_REUSE_UNCHANGED_BLOCK_TABLES", default=False
    ),
    "TPU_ROUTER_TOPK_FUSED_BIAS_MIN_ROWS": env_int(
        "TPU_ROUTER_TOPK_FUSED_BIAS_MIN_ROWS", 0
    ),
    "TPU_ROUTER_TOPK_TRANSPOSED_MIN_ROWS": env_int(
        "TPU_ROUTER_TOPK_TRANSPOSED_MIN_ROWS", 0
    ),
    "TPU_SAMPLER_TOP_P_KERNEL": env_bool("TPU_SAMPLER_TOP_P_KERNEL", default=False),
    "TPU_SAMPLING_METADATA_FIXED_SHAPE_COPIES": env_bool(
        "TPU_SAMPLING_METADATA_FIXED_SHAPE_COPIES", default=False
    ),
    "TPU_SC_RAGGED_GATHER_EVEN_SPLIT": env_bool("TPU_SC_RAGGED_GATHER_EVEN_SPLIT"),
    "TPU_SKIP_DEVICE_SAMPLING_METADATA": env_bool(
        "TPU_SKIP_DEVICE_SAMPLING_METADATA", default=False
    ),
    "TPU_SKIP_UNREAD_CACHED_TOKEN_IDS": env_bool(
        "TPU_SKIP_UNREAD_CACHED_TOKEN_IDS", default=False
    ),
    "TPU_SPEC_GLUE_FUSION": env_bool("TPU_SPEC_GLUE_FUSION", default=False),
    "TPU_SPEC_PRECOMPILE_SAMPLER_VARIANTS": env_str(
        "TPU_SPEC_PRECOMPILE_SAMPLER_VARIANTS", ""
    ),
    "TPU_SPEC_PRECOMPILE_SYNTHETIC_VERIFY_ONLY": env_bool(
        "TPU_SPEC_PRECOMPILE_SYNTHETIC_VERIFY_ONLY", default=False
    ),
    "TPU_SPEC_SUBST_EXTRACT_FUSION": env_bool(
        "TPU_SPEC_SUBST_EXTRACT_FUSION", default=False
    ),
    # Shared features (vllm_torchtpu.model_features) the served reference
    # turns on through these flags; minimax_m3.shared_features maps them.
    "TPU_COMPACT_NEW_REQ_TOKENS": env_bool("TPU_COMPACT_NEW_REQ_TOKENS", default=False),
    "TPU_COMPACT_NEW_REQ_TOKENS_MIN": env_nonnegative_int(
        "TPU_COMPACT_NEW_REQ_TOKENS_MIN", 4096
    ),
    "TPU_RELEASE_JAX_CACHES": env_bool("TPU_RELEASE_JAX_CACHES", default=False),
    "VLLM_TPU_DETOK_PRIME_SUFFIX": env_bool("VLLM_TPU_DETOK_PRIME_SUFFIX"),
    "VLLM_TPU_SEGMENT_TOKENIZE": env_bool("VLLM_TPU_SEGMENT_TOKENIZE"),
    "TPU_HOST_TOKEN_PADDING_REUSE": env_bool(
        "TPU_HOST_TOKEN_PADDING_REUSE", default=False
    ),
    "TPU_SPEC_SYNTHETIC_HEAD_FUSION": env_bool(
        "TPU_SPEC_SYNTHETIC_HEAD_FUSION", default=False
    ),
    "TPU_SPEC_SYNTHETIC_INGRAPH_RNG": env_bool(
        "TPU_SPEC_SYNTHETIC_INGRAPH_RNG", default=False
    ),
    "TPU_SPEC_SYNTHETIC_ONE_ROW_VERIFY": env_bool(
        "TPU_SPEC_SYNTHETIC_ONE_ROW_VERIFY", default=True
    ),
    "TPU_SPEC_SYNTHETIC_ROW_SPLIT": env_bool(
        "TPU_SPEC_SYNTHETIC_ROW_SPLIT", default=True
    ),
    "TPU_TOKEN_BUCKET_DROP": lambda: [
        int(v)
        for v in os.getenv(  # experimental-env-read: served reference flags
            "TPU_TOKEN_BUCKET_DROP", ""
        )
        .replace(":", ",")
        .split(",")
        if v.strip()
    ],
    "TPU_TP_AR_QDQ_MIN_TOKENS": env_int("TPU_TP_AR_QDQ_MIN_TOKENS", 0),
    "TPU_TP_AR_QDQ_ROWS": env_int("TPU_TP_AR_QDQ_ROWS", 0),
    "TPU_TP_PALLAS_ALL_REDUCE_DIRECT_ROWS": env_int(
        "TPU_TP_PALLAS_ALL_REDUCE_DIRECT_ROWS", 0
    ),
    "TPU_TP_PALLAS_ALL_REDUCE_HIER_COST_ESTIMATE": env_bool(
        "TPU_TP_PALLAS_ALL_REDUCE_HIER_COST_ESTIMATE", False
    ),
    "TPU_TP_PALLAS_ALL_REDUCE_HIER_EARLY_D2D": env_bool(
        "TPU_TP_PALLAS_ALL_REDUCE_HIER_EARLY_D2D", False
    ),
    "TPU_TP_PALLAS_ALL_REDUCE_HIER_MIN_ROWS": env_int(
        "TPU_TP_PALLAS_ALL_REDUCE_HIER_MIN_ROWS", 0
    ),
    "TPU_TP_PALLAS_ALL_REDUCE_HIER_MODE": env_with_choices(
        "TPU_TP_PALLAS_ALL_REDUCE_HIER_MODE", "ag", ["ag", "full"]
    ),
    "TPU_TP_PALLAS_ALL_REDUCE_HIER_ROWS": env_int(
        "TPU_TP_PALLAS_ALL_REDUCE_HIER_ROWS", 0
    ),
    "TPU_TP_PALLAS_ALL_REDUCE_MAX_BYTES": env_int(
        "TPU_TP_PALLAS_ALL_REDUCE_MAX_BYTES", 0
    ),
    "TPU_TP_PALLAS_ALL_REDUCE_RH_MIN_ROWS": env_int(
        "TPU_TP_PALLAS_ALL_REDUCE_RH_MIN_ROWS", 0
    ),
    "TPU_TP_PALLAS_ALL_REDUCE_RH_MODE": env_with_choices(
        "TPU_TP_PALLAS_ALL_REDUCE_RH_MODE", "f32", ["f32", "bf16"]
    ),
    "TPU_TP_PALLAS_ALL_REDUCE_RH_PARTS": env_int(
        "TPU_TP_PALLAS_ALL_REDUCE_RH_PARTS", 2
    ),
    "TPU_TP_PALLAS_SMALL_ALL_GATHER": env_bool(
        "TPU_TP_PALLAS_SMALL_ALL_GATHER", default=False
    ),
    "TPU_TP_QAR_MIN_TOKENS": env_int("TPU_TP_QAR_MIN_TOKENS", 0),
    "USE_MOE_FUSED_EP_KERNEL": lambda: (
        environment_variables["MOE_FUSED_EP_KERNEL_IMPL"]() is not None
        or env_bool("USE_MOE_FUSED_EP_KERNEL")()
    ),
    "USE_MOE_SPARSE_CORE": lambda: bool(
        int(os.getenv("USE_MOE_SPARSE_CORE") or "1")  # experimental-env-read: served reference flags  # noqa: E501
    ),  # experimental-env-read: served reference flags
    "VLLM_TPU_EVICT_DECODE_FIRST": env_bool("VLLM_TPU_EVICT_DECODE_FIRST"),
    "VLLM_TPU_EVICT_PROTECTED_FRAC": env_nonnegative_float(
        "VLLM_TPU_EVICT_PROTECTED_FRAC", 0.3
    ),
    "VLLM_TPU_EVICT_PROTECT_HITS": env_nonnegative_int(
        "VLLM_TPU_EVICT_PROTECT_HITS", 0
    ),
    "VLLM_TPU_OFFLOAD_MAX_INFLIGHT_LOAD_MIB": env_int(
        "VLLM_TPU_OFFLOAD_MAX_INFLIGHT_LOAD_MIB", 128
    ),
    "VLLM_TPU_OFFLOAD_MAX_INFLIGHT_LOAD_RUNS": env_int(
        "VLLM_TPU_OFFLOAD_MAX_INFLIGHT_LOAD_RUNS", 0
    ),
    "VLLM_TPU_OFFLOAD_MAX_INFLIGHT_STORE_MIB": env_int(
        "VLLM_TPU_OFFLOAD_MAX_INFLIGHT_STORE_MIB", 64
    ),
    "VLLM_TPU_OFFLOAD_TOUCH_ON_FINISH": env_bool("VLLM_TPU_OFFLOAD_TOUCH_ON_FINISH"),
    "VLLM_TPU_MOE_EXPERT_PERMUTATION": env_str("VLLM_TPU_MOE_EXPERT_PERMUTATION", ""),
    "VLLM_TPU_MOE_REDUNDANT_EXPERTS": env_nonnegative_int(
        "VLLM_TPU_MOE_REDUNDANT_EXPERTS", 0
    ),
    "VLLM_TPU_MOE_REDUNDANT_PLACEMENT": env_str("VLLM_TPU_MOE_REDUNDANT_PLACEMENT", ""),
    "VLLM_TPU_PREFILL_CADENCE_MAX_WAIT_S": env_nonnegative_float(
        "VLLM_TPU_PREFILL_CADENCE_MAX_WAIT_S", 10.0
    ),
    "VLLM_TPU_PREFILL_COALESCE_MAX_WAIT_S": env_nonnegative_float(
        "VLLM_TPU_PREFILL_COALESCE_MAX_WAIT_S", 0.5
    ),
    "VLLM_TPU_PREFILL_COALESCE_TOKENS": env_nonnegative_int(
        "VLLM_TPU_PREFILL_COALESCE_TOKENS", 0
    ),
    "VLLM_TPU_PREFILL_DECODE_CADENCE": env_nonnegative_int(
        "VLLM_TPU_PREFILL_DECODE_CADENCE", 0
    ),
    "VLLM_TPU_PREFILL_SPACING_FRAC": env_nonnegative_float(
        "VLLM_TPU_PREFILL_SPACING_FRAC", 0.5
    ),
    "VLLM_TPU_PREFILL_SPACING_MIN_TOKENS": env_nonnegative_int(
        "VLLM_TPU_PREFILL_SPACING_MIN_TOKENS", 8192
    ),
    "VLLM_TPU_PREFILL_SRPT": env_bool("VLLM_TPU_PREFILL_SRPT"),
    "VLLM_TPU_PREFILL_SRPT_AGING_TOKENS_PER_S": env_nonnegative_float(
        "VLLM_TPU_PREFILL_SRPT_AGING_TOKENS_PER_S", 256.0
    ),
    "VLLM_TPU_PREFILL_TPOT_HOLD_HORIZON": env_nonnegative_float(
        "VLLM_TPU_PREFILL_TPOT_HOLD_HORIZON", 1.0
    ),
    "VLLM_TPU_PREFILL_TPOT_MAX_HOLD_S": env_nonnegative_float(
        "VLLM_TPU_PREFILL_TPOT_MAX_HOLD_S", 10.0
    ),
    "VLLM_TPU_PREFILL_TPOT_MAX_WAIT_S": env_nonnegative_float(
        "VLLM_TPU_PREFILL_TPOT_MAX_WAIT_S", 0.0
    ),
    "VLLM_TPU_PREFILL_TPOT_PRICED": env_bool("VLLM_TPU_PREFILL_TPOT_PRICED"),
    "VLLM_TPU_PREFILL_TPOT_TARGET_MS": env_nonnegative_float(
        "VLLM_TPU_PREFILL_TPOT_TARGET_MS", 0.0
    ),
    "VLLM_TPU_SIBLING_HOLD": env_bool("VLLM_TPU_SIBLING_HOLD"),
    "VLLM_TPU_SIBLING_HOLD_MAX_S": env_nonnegative_float(
        "VLLM_TPU_SIBLING_HOLD_MAX_S", 4.0
    ),
    "VLLM_TPU_SRPT_MAX_CONSECUTIVE_HOLDS": env_nonnegative_int(
        "VLLM_TPU_SRPT_MAX_CONSECUTIVE_HOLDS", 8
    ),
}


def __getattr__(name: str) -> Any:
    if name in environment_variables:
        return environment_variables[name]()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def freeze_reads() -> None:
    """VLLM_TPU_ENVS_FREEZE for this module (a shared envs freeze hook): from
    now on, the first read of a variable stores its value as a module
    attribute, so later reads never reach __getattr__."""
    global __getattr__
    if getattr(__getattr__, "_tpu_frozen", False):
        return
    module = sys.modules[__name__]

    def _getattr_and_keep(name: str) -> Any:
        if name in environment_variables:
            value = environment_variables[name]()
            setattr(module, name, value)
            return value
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    _getattr_and_keep._tpu_frozen = True  # type: ignore[attr-defined]
    __getattr__ = _getattr_and_keep


def __dir__() -> list[str]:
    return list(environment_variables)
