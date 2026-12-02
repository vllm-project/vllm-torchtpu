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
code reads (lead decision 7: moved code keeps its env reads on this branch).

Generated from the reference ``vllm_torchtpu/envs.py``: same names, parsers and
defaults, read lazily on attribute access like the shared ``envs`` module.
"""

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
    parse_int = env_int(env_name, default)

    def _get_nonnegative_int_env() -> int:
        value = parse_int()
        if value < 0:
            raise ValueError(f"Invalid value '{value}' for {env_name}: must be >= 0.")
        return value

    return _get_nonnegative_int_env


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
    "FUSED_MOE_DECODE_EXACT_WIDTH": env_bool("FUSED_MOE_DECODE_EXACT_WIDTH"),
    "FUSED_MOE_DECODE_KERNEL_AR2D_MIN_TOKENS": env_nonnegative_int(
        "FUSED_MOE_DECODE_KERNEL_AR2D_MIN_TOKENS", 0
    ),
    "FUSED_MOE_DECODE_KERNEL_FOLD": env_with_choices(
        "FUSED_MOE_DECODE_KERNEL_FOLD", "off", ["off", "xla", "kernel"]
    ),
    "FUSED_MOE_DECODE_KERNEL_PADDING_MASK": env_bool(
        "FUSED_MOE_DECODE_KERNEL_PADDING_MASK"
    ),
    "FUSED_MOE_DECODE_KERNEL_ROUTED_MIN_TOKENS": env_nonnegative_int(
        "FUSED_MOE_DECODE_KERNEL_ROUTED_MIN_TOKENS", 0
    ),
    "MOE_ADAPTIVE_2D_CHANNEL_SCALES": env_bool("MOE_ADAPTIVE_2D_CHANNEL_SCALES"),
    "MOE_ADAPTIVE_AG_LEAD_AXIS": env_bool("MOE_ADAPTIVE_AG_LEAD_AXIS"),
    "MOE_ADAPTIVE_SC_FUSED_GATHER": env_bool("MOE_ADAPTIVE_SC_FUSED_GATHER"),
    "MOE_ADAPTIVE_SC_SLAB_SCATTER": env_bool("MOE_ADAPTIVE_SC_SLAB_SCATTER"),
    "MOE_ADAPTIVE_SKIP_UNROUTED": env_bool("MOE_ADAPTIVE_SKIP_UNROUTED"),
    "ONEHOT_MOE_PERMUTE_THRESHOLD": env_optional_int("ONEHOT_MOE_PERMUTE_THRESHOLD"),
    "QWEN4_EXP_MAX_POOL_BYTES": env_optional_int("QWEN4_EXP_MAX_POOL_BYTES"),
    "QWEN4_EXP_MAX_STEP_TOKENS": env_int("QWEN4_EXP_MAX_STEP_TOKENS", 8192),
    "QWEN4_EXP_MERGE_COMPRESSED_K": env_bool("QWEN4_EXP_MERGE_COMPRESSED_K"),
    "QWEN4_EXP_PACK_COMPRESSED_K": env_optional_bool("QWEN4_EXP_PACK_COMPRESSED_K"),
    "QWEN4_EXP_PACK_MAIN_KV": env_optional_bool("QWEN4_EXP_PACK_MAIN_KV"),
    "QWEN4_EXP_PCP_INTERLEAVE": env_nonnegative_int("QWEN4_EXP_PCP_INTERLEAVE", 128),
    "QWEN4_EXP_PCP_SPLIT_COMPRESSED_K": env_bool("QWEN4_EXP_PCP_SPLIT_COMPRESSED_K"),
    "QWEN4_EXP_PD_BATCHED_ADMISSION": env_bool("QWEN4_EXP_PD_BATCHED_ADMISSION"),
    "QWEN4_EXP_PD_BATCHED_ADMISSION_AB_PASSES": env_int(
        "QWEN4_EXP_PD_BATCHED_ADMISSION_AB_PASSES", 0
    ),
    "QWEN4_EXP_PD_BATCHED_ADMISSION_CHECK": env_int(
        "QWEN4_EXP_PD_BATCHED_ADMISSION_CHECK", 0
    ),
    "QWEN4_EXP_PD_DEFER_LOAD_SUBMIT": env_bool("QWEN4_EXP_PD_DEFER_LOAD_SUBMIT"),
    "QWEN4_EXP_PD_DRAFT_KV": env_bool("QWEN4_EXP_PD_DRAFT_KV"),
    "QWEN4_EXP_PD_DRAFT_KV_FORCE_GAP": env_float(
        "QWEN4_EXP_PD_DRAFT_KV_FORCE_GAP", 0.0
    ),
    "QWEN4_EXP_PD_DRAFT_KV_SPLIT_KEYS": env_bool("QWEN4_EXP_PD_DRAFT_KV_SPLIT_KEYS"),
    "QWEN4_EXP_PD_FAST_ADMIT": env_bool("QWEN4_EXP_PD_FAST_ADMIT"),
    "QWEN4_EXP_PD_PRODUCER_MERGED": env_bool("QWEN4_EXP_PD_PRODUCER_MERGED"),
    "QWEN4_EXP_PD_PRODUCER_PCP": env_int("QWEN4_EXP_PD_PRODUCER_PCP", 1),
    "QWEN4_EXP_PD_PRODUCER_SPLIT_KEYS": env_bool("QWEN4_EXP_PD_PRODUCER_SPLIT_KEYS"),
    "QWEN4_EXP_PD_REPACK_SHAPE": env_str("QWEN4_EXP_PD_REPACK_SHAPE", ""),
    "QWEN4_EXP_PD_ROUTED_DST": env_str("QWEN4_EXP_PD_ROUTED_DST", ""),
    "QWEN4_EXP_PD_SHARED_COMPRESSED": env_bool("QWEN4_EXP_PD_SHARED_COMPRESSED"),
    "QWEN4_EXP_PD_STAGING_BYTES": env_int("QWEN4_EXP_PD_STAGING_BYTES", 8 << 30),
    "QWEN4_EXP_PD_STAGING_LEASES": env_nonnegative_int(
        "QWEN4_EXP_PD_STAGING_LEASES", 0
    ),
    "QWEN4_EXP_PD_STAGING_QUARANTINE_STEPS": env_nonnegative_int(
        "QWEN4_EXP_PD_STAGING_QUARANTINE_STEPS", 3
    ),
    "QWEN4_EXP_PD_SYNC_REPACK": env_bool("QWEN4_EXP_PD_SYNC_REPACK"),
    "QWEN4_EXP_PD_SYNC_REPACK_AB_S": env_int("QWEN4_EXP_PD_SYNC_REPACK_AB_S", 0),
    "QWEN4_EXP_PD_VERIFY_SPLIT_KEYS": env_bool("QWEN4_EXP_PD_VERIFY_SPLIT_KEYS"),
    "QWEN4_EXP_PD_ZERO_DRAFT_KV": env_bool("QWEN4_EXP_PD_ZERO_DRAFT_KV"),
    "QWEN4_EXP_POOL_GRAPH_COPIES": env_nonnegative_int(
        "QWEN4_EXP_POOL_GRAPH_COPIES", 0
    ),
    "QWEN4_EXP_POOL_HEADROOM_BYTES": env_optional_int("QWEN4_EXP_POOL_HEADROOM_BYTES"),
    "QWEN4_EXP_POOL_SIZING": env_str("QWEN4_EXP_POOL_SIZING", "hbm"),
    "QWEN4_EXP_PP_LOGICAL_BLOCKS_FACTOR": env_int(
        "QWEN4_EXP_PP_LOGICAL_BLOCKS_FACTOR", 1
    ),
    "QWEN4_EXP_STATIC_POOL_FILL": env_int("QWEN4_EXP_STATIC_POOL_FILL", 0),
    "QWEN4_EXP_PREFILL_SP_EXIT_ALL_TO_ALL": env_bool(
        "QWEN4_EXP_PREFILL_SP_EXIT_ALL_TO_ALL"
    ),
    "QWEN4_EXP_PREFILL_SP_GATHER_FP8": env_bool("QWEN4_EXP_PREFILL_SP_GATHER_FP8"),
    "QWEN4_EXP_PREFILL_SP_MIN_TOKENS": env_int("QWEN4_EXP_PREFILL_SP_MIN_TOKENS", 1024),
    "QWEN4_EXP_PREFILL_SP_MOE": env_bool("QWEN4_EXP_PREFILL_SP_MOE"),
    "QWEN4_EXP_PREFILL_SP_PAD_HC": env_bool("QWEN4_EXP_PREFILL_SP_PAD_HC"),
    "TPU_ENABLE_GDN_DYNAMIC_TILING": env_bool(
        "TPU_ENABLE_GDN_DYNAMIC_TILING", default=False
    ),
    "TPU_GDN_CHUNK_PAIR": env_bool("TPU_GDN_CHUNK_PAIR", default=False),
    "TPU_GDN_KERNEL_ZERO_OUT": env_bool("TPU_GDN_KERNEL_ZERO_OUT", default=False),
    "TPU_GDN_RAW_BA": env_bool("TPU_GDN_RAW_BA", default=False),
    "TPU_GDN_RAW_QKV": env_bool("TPU_GDN_RAW_QKV", default=False),
    "TPU_KV_CACHE_GROUP_SIZE_RULE": env_with_choices(
        "TPU_KV_CACHE_GROUP_SIZE_RULE", None, ["gcd", "min"]
    ),
    "TPU_MOE_DENSE_EXPERT_THRESHOLD": env_nonnegative_int(
        "TPU_MOE_DENSE_EXPERT_THRESHOLD", 0
    ),
    "TPU_MOE_FP8_ALL_GATHER": env_bool("TPU_MOE_FP8_ALL_GATHER"),
    "TPU_MOE_NONEP_COMBINE_PACKED": env_bool("TPU_MOE_NONEP_COMBINE_PACKED"),
    "TPU_MOE_NONEP_COMBINE_SPLIT": env_with_choices(
        "TPU_MOE_NONEP_COMBINE_SPLIT", "1", ["1", "2"]
    ),
    "TPU_MOE_NONEP_FUSED_MLP": env_bool("TPU_MOE_NONEP_FUSED_MLP"),
    "TPU_MOE_NONEP_GATHER": env_with_choices(
        "TPU_MOE_NONEP_GATHER",
        "xla",
        ["xla", "xla_colchunk", "xla_chunked", "sc", "sc_padded"],
        case_sensitive=False,
    ),
    "TPU_MOE_NONEP_GATHER_CHUNK": env_int("TPU_MOE_NONEP_GATHER_CHUNK", 16384),
    "TPU_MOE_NONEP_GATHER_COLS": env_nonnegative_int("TPU_MOE_NONEP_GATHER_COLS", 0),
    "TPU_MOE_NONEP_GMM2_EXPERTS_PER_VISIT": env_with_choices(
        "TPU_MOE_NONEP_GMM2_EXPERTS_PER_VISIT", "0", ["0", "1", "2", "4"]
    ),
    "TPU_MOE_NONEP_GMM2_RHS_SPLIT": env_with_choices(
        "TPU_MOE_NONEP_GMM2_RHS_SPLIT", "1", ["1", "2", "5"]
    ),
    "TPU_MOE_NONEP_GMM_BUCKET": env_with_choices(
        "TPU_MOE_NONEP_GMM_BUCKET", "0", ["0", "32", "64"]
    ),
    "TPU_MOE_NONEP_GMM_EXPERTS_PER_VISIT": env_with_choices(
        "TPU_MOE_NONEP_GMM_EXPERTS_PER_VISIT", "1", ["1", "2", "4"]
    ),
    "TPU_MOE_NONEP_GMM_HOIST_QUANT": env_bool("TPU_MOE_NONEP_GMM_HOIST_QUANT"),
    "TPU_MOE_NONEP_GMM_TILE_M": env_with_choices(
        "TPU_MOE_NONEP_GMM_TILE_M", "0", ["0", "256", "512", "1024", "2048"]
    ),
    "TPU_MOE_NONEP_PERMUTE": env_with_choices(
        "TPU_MOE_NONEP_PERMUTE",
        "sorts",
        ["sorts", "two_sorts", "counting"],
        case_sensitive=False,
    ),
    "TPU_MOE_SKIP_PADDED_TOKENS": env_bool("TPU_MOE_SKIP_PADDED_TOKENS"),
    "TPU_QWEN4_HC_DECODE_COMPARE": env_bool("TPU_QWEN4_HC_DECODE_COMPARE"),
    "TPU_QWEN4_HC_DECODE_FOLD": env_bool("TPU_QWEN4_HC_DECODE_FOLD"),
    "TPU_QWEN4_HC_DECODE_FUSED": env_bool("TPU_QWEN4_HC_DECODE_FUSED"),
    "TPU_QWEN4_HC_DECODE_TILE_ROWS": env_int("TPU_QWEN4_HC_DECODE_TILE_ROWS", 0),
    "TPU_QWEN4_HC_PREFILL_COMPARE": env_bool("TPU_QWEN4_HC_PREFILL_COMPARE"),
    "TPU_QWEN4_HC_PREFILL_FUSED_MIX": env_bool("TPU_QWEN4_HC_PREFILL_FUSED_MIX"),
    "TPU_QWEN4_HC_PREFILL_NORM": env_with_choices(
        "TPU_QWEN4_HC_PREFILL_NORM",
        "vpu",
        ["vpu", "rows64", "gram", "gram64", "bf16ep", "bf16ep64"],
        case_sensitive=False,
    ),
    "TPU_QWEN4_HC_PREFILL_ODD_TILES": env_bool("TPU_QWEN4_HC_PREFILL_ODD_TILES"),
    "TPU_QWEN4_HC_PREFILL_PARTIAL_TILE": env_bool("TPU_QWEN4_HC_PREFILL_PARTIAL_TILE"),
    "TPU_SC_COMBINE_BENCH": lambda: os.getenv("TPU_SC_COMBINE_BENCH", "").strip(),
    "TPU_SC_COMBINE_DENSE": lambda: os.getenv("TPU_SC_COMBINE_DENSE", "").strip(),
    "USE_MOE_SPARSE_CORE": lambda: bool(int(os.getenv("USE_MOE_SPARSE_CORE") or "1")),
    "VLLM_TPU_BLOCK_TABLE_PACK_DELTA": env_bool("VLLM_TPU_BLOCK_TABLE_PACK_DELTA"),
    "VLLM_TPU_BLOCK_TABLE_UPLOAD_REUSE": env_bool(
        "VLLM_TPU_BLOCK_TABLE_UPLOAD_REUSE", default=False
    ),
    "VLLM_TPU_CANDIDATE_ONESHOT_GATHER": env_bool("VLLM_TPU_CANDIDATE_ONESHOT_GATHER"),
    "VLLM_TPU_CANDIDATE_SAMPLING": env_bool("VLLM_TPU_CANDIDATE_SAMPLING"),
    "VLLM_TPU_CANDIDATE_VERIFY_LOGITS": env_bool("VLLM_TPU_CANDIDATE_VERIFY_LOGITS"),
    "VLLM_TPU_CANDIDATE_VERIFY_RO": env_bool("VLLM_TPU_CANDIDATE_VERIFY_RO"),
    "VLLM_TPU_CANDIDATE_VERIFY_SEED": env_bool("VLLM_TPU_CANDIDATE_VERIFY_SEED"),
    "VLLM_TPU_DECODE_TP_AR": env_str("VLLM_TPU_DECODE_TP_AR", ""),
    "VLLM_TPU_DECODE_TP_AR_MAX_ROWS": env_str("VLLM_TPU_DECODE_TP_AR_MAX_ROWS", ""),
    "VLLM_TPU_DECODE_TP_AR_PAD16": env_str("VLLM_TPU_DECODE_TP_AR_PAD16", ""),
    "VLLM_TPU_DIRECT_DISPATCH": env_bool("VLLM_TPU_DIRECT_DISPATCH"),
    "VLLM_TPU_DRAFT_CARRY_FUSED": env_bool("VLLM_TPU_DRAFT_CARRY_FUSED"),
    "VLLM_TPU_DRAFT_CARRY_SHARD_ARGMAX": env_bool(
        "VLLM_TPU_DRAFT_CARRY_SHARD_ARGMAX", default=False
    ),
    "VLLM_TPU_DRAFT_LM_HEAD_FP8": env_bool("VLLM_TPU_DRAFT_LM_HEAD_FP8", default=False),
    "VLLM_TPU_DRAFT_SEED_BOOTSTRAP_PAD": env_bool("VLLM_TPU_DRAFT_SEED_BOOTSTRAP_PAD"),
    "VLLM_TPU_DRAFT_SEED_EXTRAS": env_bool("VLLM_TPU_DRAFT_SEED_EXTRAS"),
    "VLLM_TPU_DRAFT_SEED_FUSED": env_bool("VLLM_TPU_DRAFT_SEED_FUSED"),
    "VLLM_TPU_DRAFT_SHARD_ARGMAX": env_bool(
        "VLLM_TPU_DRAFT_SHARD_ARGMAX", default=False
    ),
    "VLLM_TPU_EXTRACT_AFTER_FORWARD": env_bool("VLLM_TPU_EXTRACT_AFTER_FORWARD"),
    "VLLM_TPU_FAST_METADATA_BUILD": env_bool("VLLM_TPU_FAST_METADATA_BUILD"),
    "VLLM_TPU_FUSED_ASYNC_DRAFT_SEED": env_bool(
        "VLLM_TPU_FUSED_ASYNC_DRAFT_SEED", default=True
    ),
    "VLLM_TPU_FUSED_DRAFT_SEED_PARTIAL": env_bool(
        "VLLM_TPU_FUSED_DRAFT_SEED_PARTIAL", default=False
    ),
    "VLLM_TPU_FUSED_READ_OFFSET_UPDATE": env_bool(
        "VLLM_TPU_FUSED_READ_OFFSET_UPDATE", default=True
    ),
    "VLLM_TPU_GDN_DIRECT_SOLVE": env_bool("VLLM_TPU_GDN_DIRECT_SOLVE", default=False),
    "VLLM_TPU_GDN_LEAN_GLUE": env_bool("VLLM_TPU_GDN_LEAN_GLUE"),
    "VLLM_TPU_GDN_MIXED_TILE_POW2": env_bool("VLLM_TPU_GDN_MIXED_TILE_POW2"),
    "VLLM_TPU_GDN_PREFILL_BF16_QKV_2D": env_bool("VLLM_TPU_GDN_PREFILL_BF16_QKV_2D"),
    "VLLM_TPU_GDN_PREFILL_DENSE_CONV": env_bool("VLLM_TPU_GDN_PREFILL_DENSE_CONV"),
    "VLLM_TPU_GDN_PREFILL_NO_ZERO_INIT": env_bool("VLLM_TPU_GDN_PREFILL_NO_ZERO_INIT"),
    "VLLM_TPU_GDN_PREFILL_QKV_FROM_PROJ": env_bool(
        "VLLM_TPU_GDN_PREFILL_QKV_FROM_PROJ"
    ),
    "VLLM_TPU_GDN_PREFILL_RAW_QKV": env_bool("VLLM_TPU_GDN_PREFILL_RAW_QKV"),
    "VLLM_TPU_GDN_STEP_KERNEL_METADATA": env_bool("VLLM_TPU_GDN_STEP_KERNEL_METADATA"),
    "VLLM_TPU_GDN_V3_SINGLE_LAUNCH": env_bool("VLLM_TPU_GDN_V3_SINGLE_LAUNCH"),
    "VLLM_TPU_GDN_V3_WINDOW_VERIFY": env_bool("VLLM_TPU_GDN_V3_WINDOW_VERIFY"),
    "VLLM_TPU_GDN_WINDOW_FACTORED": env_bool("VLLM_TPU_GDN_WINDOW_FACTORED"),
    "VLLM_TPU_GDN_WINDOW_LOG": env_bool("VLLM_TPU_GDN_WINDOW_LOG"),
    "VLLM_TPU_HC_PREFILL_COMBINE_MIX": env_bool("VLLM_TPU_HC_PREFILL_COMBINE_MIX"),
    "VLLM_TPU_HC_PREFILL_INJECT": env_bool("VLLM_TPU_HC_PREFILL_INJECT"),
    "VLLM_TPU_HC_PREFILL_TILE": lambda: (
        None
        if not (
            os.getenv(
                "VLLM_TPU_HC_PREFILL_TILE"
            )  # experimental-env-read: deployment config
            or ""  # experimental-env-read: served reference flags  # noqa: E501
        ).strip()  # experimental-env-read: served reference flags
        else "auto"
        if os.getenv(
            "VLLM_TPU_HC_PREFILL_TILE", ""
        )  # experimental-env-read: deployment config
        .strip()
        .lower()  # experimental-env-read: served reference flags  # noqa: E501
        == "auto"  # experimental-env-read: served reference flags
        else env_nonnegative_int("VLLM_TPU_HC_PREFILL_TILE", 0)()
    ),
    "VLLM_TPU_HC_PREFILL_UP_T": env_bool("VLLM_TPU_HC_PREFILL_UP_T"),
    "VLLM_TPU_HC_PREFILL_WIDE_TILE": env_nonnegative_int(
        "VLLM_TPU_HC_PREFILL_WIDE_TILE", 0
    ),
    "VLLM_TPU_HC_UP_PRETRANSPOSE": lambda: env_bool(
        "VLLM_TPU_HC_UP_PRETRANSPOSE",
        default=env_bool("TPU_QWEN4_HC_DECODE_FUSED")(),
    )(),
    "VLLM_TPU_HOST_TOKEN_LISTS": env_bool("VLLM_TPU_HOST_TOKEN_LISTS"),
    "VLLM_TPU_MAMBA_TAIL_FOLD": env_bool("VLLM_TPU_MAMBA_TAIL_FOLD", default=False),
    "VLLM_TPU_MAMBA_TAIL_FOLD_DCP": env_bool(
        "VLLM_TPU_MAMBA_TAIL_FOLD_DCP", default=False
    ),
    "VLLM_TPU_MAMBA_TAIL_FOLD_UNIT": env_int("VLLM_TPU_MAMBA_TAIL_FOLD_UNIT", 0),
    "VLLM_TPU_MAMBA_TAIL_FOLD_UNIT_CP": env_bool(
        "VLLM_TPU_MAMBA_TAIL_FOLD_UNIT_CP", default=False
    ),
    "VLLM_TPU_MTP_DRAFT_DECODE_ROWS": env_bool("VLLM_TPU_MTP_DRAFT_DECODE_ROWS"),
    "VLLM_TPU_MTP_DRAFT_PADDING_MASK": env_bool("VLLM_TPU_MTP_DRAFT_PADDING_MASK"),
    "VLLM_TPU_MTP_DRAFT_SKIP_INDEXER_WRITES": env_bool(
        "VLLM_TPU_MTP_DRAFT_SKIP_INDEXER_WRITES"
    ),
    "VLLM_TPU_MTP_LOOP_MAIN_KV_ONLY": env_bool("VLLM_TPU_MTP_LOOP_MAIN_KV_ONLY"),
    "VLLM_TPU_PINNED_TOKEN_COPY": env_bool("VLLM_TPU_PINNED_TOKEN_COPY"),
    "VLLM_TPU_PLE_CONV_HISTORY_FAST": env_bool("VLLM_TPU_PLE_CONV_HISTORY_FAST"),
    "VLLM_TPU_PLE_FUSED_GATE": env_bool("VLLM_TPU_PLE_FUSED_GATE"),
    "VLLM_TPU_PLE_HISTORY_ROW_KERNEL": env_bool("VLLM_TPU_PLE_HISTORY_ROW_KERNEL"),
    "VLLM_TPU_PLE_HOST_OVERLAP_CHECK": env_nonnegative_int(
        "VLLM_TPU_PLE_HOST_OVERLAP_CHECK", 0
    ),
    "VLLM_TPU_PLE_HOST_TIMING": env_bool("VLLM_TPU_PLE_HOST_TIMING"),
    "VLLM_TPU_PLE_LOOKUP_CHUNK_TOKENS": env_nonnegative_int(
        "VLLM_TPU_PLE_LOOKUP_CHUNK_TOKENS", 8
    ),
    "VLLM_TPU_PLE_OWNED_GATHER_PCT": env_nonnegative_int(
        "VLLM_TPU_PLE_OWNED_GATHER_PCT", 0
    ),
    "VLLM_TPU_PLE_SKIP_EMPTY_CHUNKS": env_bool("VLLM_TPU_PLE_SKIP_EMPTY_CHUNKS"),
    "VLLM_TPU_PLE_SKIP_IDLE_ROWS": env_bool("VLLM_TPU_PLE_SKIP_IDLE_ROWS"),
    "VLLM_TPU_PREFLAT_FWD_ARGS": env_bool("VLLM_TPU_PREFLAT_FWD_ARGS"),
    "VLLM_TPU_QSA_BF16_REDUCE_PRECISION": env_bool(
        "VLLM_TPU_QSA_BF16_REDUCE_PRECISION", default=False
    ),
    "VLLM_TPU_QSA_COMPRESSED_DCP": env_bool("VLLM_TPU_QSA_COMPRESSED_DCP"),
    "VLLM_TPU_QSA_COMPRESSED_DCP_LOCAL_MERGE": env_bool(
        "VLLM_TPU_QSA_COMPRESSED_DCP_LOCAL_MERGE"
    ),
    "VLLM_TPU_QSA_COMPRESSED_DCP_PACKED_GATHER": env_bool(
        "VLLM_TPU_QSA_COMPRESSED_DCP_PACKED_GATHER"
    ),
    "VLLM_TPU_QSA_COMPRESSED_DCP_ROW_SHARD": env_bool(
        "VLLM_TPU_QSA_COMPRESSED_DCP_ROW_SHARD", default=False
    ),
    "VLLM_TPU_QSA_COMPRESSED_DCP_ROW_SHARD_MIN_ROWS": env_nonnegative_int(
        "VLLM_TPU_QSA_COMPRESSED_DCP_ROW_SHARD_MIN_ROWS", 0
    ),
    "VLLM_TPU_QSA_COMPRESSED_PAIR_SHIFT": env_bool(
        "VLLM_TPU_QSA_COMPRESSED_PAIR_SHIFT"
    ),
    "VLLM_TPU_QSA_COMPRESSED_RUN_WRITE": env_bool(
        "VLLM_TPU_QSA_COMPRESSED_RUN_WRITE", default=True
    ),
    "VLLM_TPU_QSA_COMPRESSED_RUN_WRITE_MIN_TOKENS": env_nonnegative_int(
        "VLLM_TPU_QSA_COMPRESSED_RUN_WRITE_MIN_TOKENS", 512
    ),
    "VLLM_TPU_QSA_COMPRESSED_WRITE": env_str("VLLM_TPU_QSA_COMPRESSED_WRITE", ""),
    "VLLM_TPU_QSA_DCP_LOCAL_QGATE": env_bool("VLLM_TPU_QSA_DCP_LOCAL_QGATE"),
    "VLLM_TPU_QSA_DCP_MERGE": env_with_choices(
        "VLLM_TPU_QSA_DCP_MERGE", "", ["", "rs", "rs_bf16", "proj"]
    ),
    "VLLM_TPU_QSA_DCP_MERGE_SCORES": env_bool("VLLM_TPU_QSA_DCP_MERGE_SCORES"),
    "VLLM_TPU_QSA_DCP_META_PARTITION": env_bool("VLLM_TPU_QSA_DCP_META_PARTITION"),
    "VLLM_TPU_QSA_DCP_PACK_LISTS": env_bool("VLLM_TPU_QSA_DCP_PACK_LISTS"),
    "VLLM_TPU_QSA_DCP_POOL_PAGE_TABLE": env_bool(
        "VLLM_TPU_QSA_DCP_POOL_PAGE_TABLE", default=False
    ),
    "VLLM_TPU_QSA_DCP_PREFILL_QUERY_BLOCK": env_nonnegative_int(
        "VLLM_TPU_QSA_DCP_PREFILL_QUERY_BLOCK", 1024
    ),
    "VLLM_TPU_QSA_DCP_PREFILL_QUERY_TILE": env_nonnegative_int(
        "VLLM_TPU_QSA_DCP_PREFILL_QUERY_TILE", 256
    ),
    "VLLM_TPU_QSA_DCP_SPLIT_LSE": env_bool("VLLM_TPU_QSA_DCP_SPLIT_LSE"),
    "VLLM_TPU_QSA_DECODE_COMPACT_SCHEDULE": env_bool(
        "VLLM_TPU_QSA_DECODE_COMPACT_SCHEDULE", default=False
    ),
    "VLLM_TPU_QSA_DECODE_FAST_FETCH": env_bool(
        "VLLM_TPU_QSA_DECODE_FAST_FETCH", default=False
    ),
    "VLLM_TPU_QSA_DECODE_INDEXER_REQ_SHARD": env_bool(
        "VLLM_TPU_QSA_DECODE_INDEXER_REQ_SHARD", default=False
    ),
    "VLLM_TPU_QSA_DECODE_INDEXER_REQ_SHARD_MIN_ROWS": env_nonnegative_int(
        "VLLM_TPU_QSA_DECODE_INDEXER_REQ_SHARD_MIN_ROWS", 64
    ),
    "VLLM_TPU_QSA_DECODE_KV_BLOCK": env_nonnegative_int(
        "VLLM_TPU_QSA_DECODE_KV_BLOCK", 1024
    ),
    "VLLM_TPU_QSA_DECODE_LEAN_FETCH": env_bool(
        "VLLM_TPU_QSA_DECODE_LEAN_FETCH", default=False
    ),
    "VLLM_TPU_QSA_DECODE_POOL_PAGE_DMA": env_bool(
        "VLLM_TPU_QSA_DECODE_POOL_PAGE_DMA", default=False
    ),
    "VLLM_TPU_QSA_DECODE_POOL_PAGE_TABLE": env_bool(
        "VLLM_TPU_QSA_DECODE_POOL_PAGE_TABLE", default=False
    ),
    "VLLM_TPU_QSA_DECODE_QUERY_BLOCK": env_nonnegative_int(
        "VLLM_TPU_QSA_DECODE_QUERY_BLOCK", 0
    ),
    "VLLM_TPU_QSA_DECODE_RPA_BKV": env_nonnegative_int(
        "VLLM_TPU_QSA_DECODE_RPA_BKV", 256
    ),
    "VLLM_TPU_QSA_DECODE_RPA_LANES": env_nonnegative_int(
        "VLLM_TPU_QSA_DECODE_RPA_LANES", 8
    ),
    "VLLM_TPU_QSA_DECODE_RPA_MAX_QUERIES": env_nonnegative_int(
        "VLLM_TPU_QSA_DECODE_RPA_MAX_QUERIES", 0
    ),
    "VLLM_TPU_QSA_DECODE_RPA_SKIP_EMPTY": env_nonnegative_int(
        "VLLM_TPU_QSA_DECODE_RPA_SKIP_EMPTY", 0
    ),
    "VLLM_TPU_QSA_DECODE_RPA_UNION": env_nonnegative_int(
        "VLLM_TPU_QSA_DECODE_RPA_UNION", 0
    ),
    "VLLM_TPU_QSA_DECODE_SC_OVERLAP": env_nonnegative_int(
        "VLLM_TPU_QSA_DECODE_SC_OVERLAP", 0
    ),
    "VLLM_TPU_QSA_DECODE_SHARED_SCHEDULE": env_bool(
        "VLLM_TPU_QSA_DECODE_SHARED_SCHEDULE", default=False
    ),
    "VLLM_TPU_QSA_DECODE_SINGLE_KV_BLOCK": env_nonnegative_int(
        "VLLM_TPU_QSA_DECODE_SINGLE_KV_BLOCK", 256
    ),
    "VLLM_TPU_QSA_DECODE_SLOT_READ": env_bool(
        "VLLM_TPU_QSA_DECODE_SLOT_READ", default=False
    ),
    "VLLM_TPU_QSA_DMA_BATCH_OPT": env_bool("VLLM_TPU_QSA_DMA_BATCH_OPT", default=False),
    "VLLM_TPU_QSA_DRAFT_SELECTION_SLICE": env_bool(
        "VLLM_TPU_QSA_DRAFT_SELECTION_SLICE"
    ),
    "VLLM_TPU_QSA_FUSED_DCP_BLOCKS": env_bool("VLLM_TPU_QSA_FUSED_DCP_BLOCKS"),
    "VLLM_TPU_QSA_FUSED_KV_WRITE": env_bool(
        "VLLM_TPU_QSA_FUSED_KV_WRITE", default=False
    ),
    "VLLM_TPU_QSA_FUSED_SPARSE_DECODE": env_bool(
        "VLLM_TPU_QSA_FUSED_SPARSE_DECODE", default=False
    ),
    "VLLM_TPU_QSA_INDEXER_BALANCED_SHARD": env_bool(
        "VLLM_TPU_QSA_INDEXER_BALANCED_SHARD", default=False
    ),
    "VLLM_TPU_QSA_INDEXER_DENSE_STEP": env_bool(
        "VLLM_TPU_QSA_INDEXER_DENSE_STEP", default=False
    ),
    "VLLM_TPU_QSA_INDEXER_HOIST_META": env_bool(
        "VLLM_TPU_QSA_INDEXER_HOIST_META", default=False
    ),
    "VLLM_TPU_QSA_INDEXER_MIXED_ONLY": env_bool(
        "VLLM_TPU_QSA_INDEXER_MIXED_ONLY", default=False
    ),
    "VLLM_TPU_QSA_INDEXER_SC_BOUNDED_COPY": env_bool(
        "VLLM_TPU_QSA_INDEXER_SC_BOUNDED_COPY", default=False
    ),
    "VLLM_TPU_QSA_INDEXER_SHARD": env_bool("VLLM_TPU_QSA_INDEXER_SHARD", default=False),
    "VLLM_TPU_QSA_INDEXER_SHARD_A2A_MIN_TOKENS": env_nonnegative_int(
        "VLLM_TPU_QSA_INDEXER_SHARD_A2A_MIN_TOKENS", 0
    ),
    "VLLM_TPU_QSA_INDEXER_SHARD_SKIP_SP": env_bool(
        "VLLM_TPU_QSA_INDEXER_SHARD_SKIP_SP", default=False
    ),
    "VLLM_TPU_QSA_INDEXER_TAIL_SKIP": env_nonnegative_int(
        "VLLM_TPU_QSA_INDEXER_TAIL_SKIP", 0
    ),
    "VLLM_TPU_QSA_INDEXER_TILE_ALIGNED_SCORES": env_bool(
        "VLLM_TPU_QSA_INDEXER_TILE_ALIGNED_SCORES", default=False
    ),
    "VLLM_TPU_QSA_INDEXER_TOKEN_SHARD": env_bool(
        "VLLM_TPU_QSA_INDEXER_TOKEN_SHARD", default=False
    ),
    "VLLM_TPU_QSA_MAIN_RUN_WRITE": env_bool(
        "VLLM_TPU_QSA_MAIN_RUN_WRITE", default=True
    ),
    "VLLM_TPU_QSA_MAIN_RUN_WRITE_MIN_TOKENS": env_nonnegative_int(
        "VLLM_TPU_QSA_MAIN_RUN_WRITE_MIN_TOKENS", 512
    ),
    "VLLM_TPU_QSA_MAIN_RUN_WRITE_TILE": env_nonnegative_int(
        "VLLM_TPU_QSA_MAIN_RUN_WRITE_TILE", 512
    ),
    "VLLM_TPU_QSA_PAIRED_MAIN_PAD_TILE": env_bool(
        "VLLM_TPU_QSA_PAIRED_MAIN_PAD_TILE", default=False
    ),
    "VLLM_TPU_QSA_PREFILL_ACTIVE_PREFIX": env_bool(
        "VLLM_TPU_QSA_PREFILL_ACTIVE_PREFIX", default=False
    ),
    "VLLM_TPU_QSA_PREFILL_ALIGN_DMA": env_bool("VLLM_TPU_QSA_PREFILL_ALIGN_DMA"),
    "VLLM_TPU_QSA_PREFILL_ALIGN_GATHER": env_bool("VLLM_TPU_QSA_PREFILL_ALIGN_GATHER"),
    "VLLM_TPU_QSA_PREFILL_BF16_MXU": env_bool(
        "VLLM_TPU_QSA_PREFILL_BF16_MXU", default=False
    ),
    "VLLM_TPU_QSA_PREFILL_BITSET_KERNEL": env_bool(
        "VLLM_TPU_QSA_PREFILL_BITSET_KERNEL", default=True
    ),
    "VLLM_TPU_QSA_PREFILL_BITSET_OWNED": env_bool("VLLM_TPU_QSA_PREFILL_BITSET_OWNED"),
    "VLLM_TPU_QSA_PREFILL_BITSET_RANGED": env_bool(
        "VLLM_TPU_QSA_PREFILL_BITSET_RANGED", default=False
    ),
    "VLLM_TPU_QSA_PREFILL_BOUND_STAB": env_str("VLLM_TPU_QSA_PREFILL_BOUND_STAB", ""),
    "VLLM_TPU_QSA_PREFILL_COMPARE_CORE": env_bool("VLLM_TPU_QSA_PREFILL_COMPARE_CORE"),
    "VLLM_TPU_QSA_PREFILL_COMPARE_CORE_CAP": env_nonnegative_int(
        "VLLM_TPU_QSA_PREFILL_COMPARE_CORE_CAP", 4096
    ),
    "VLLM_TPU_QSA_PREFILL_COMPARE_CORE_DEPTH": env_nonnegative_int(
        "VLLM_TPU_QSA_PREFILL_COMPARE_CORE_DEPTH", 8
    ),
    "VLLM_TPU_QSA_PREFILL_COMPARE_CORE_HELD": env_nonnegative_int(
        "VLLM_TPU_QSA_PREFILL_COMPARE_CORE_HELD", 0
    ),
    "VLLM_TPU_QSA_PREFILL_COMPARE_CORE_TABLES": env_str(
        "VLLM_TPU_QSA_PREFILL_COMPARE_CORE_TABLES", "sparsecore"
    ),
    "VLLM_TPU_QSA_PREFILL_INDEXER_BKV": env_nonnegative_int(
        "VLLM_TPU_QSA_PREFILL_INDEXER_BKV", 256
    ),
    "VLLM_TPU_QSA_PREFILL_INDEXER_BQ": env_nonnegative_int(
        "VLLM_TPU_QSA_PREFILL_INDEXER_BQ", 128
    ),
    "VLLM_TPU_QSA_PREFILL_INDEXER_CHUNK": env_nonnegative_int(
        "VLLM_TPU_QSA_PREFILL_INDEXER_CHUNK", 0
    ),
    "VLLM_TPU_QSA_PREFILL_INDEXER_SMALL_CHUNK": env_nonnegative_int(
        "VLLM_TPU_QSA_PREFILL_INDEXER_SMALL_CHUNK", 0
    ),
    "VLLM_TPU_QSA_PREFILL_LANE_SUM": env_str("VLLM_TPU_QSA_PREFILL_LANE_SUM", ""),
    "VLLM_TPU_QSA_PREFILL_LAZY_SOFTMAX": env_str(
        "VLLM_TPU_QSA_PREFILL_LAZY_SOFTMAX", ""
    ),
    "VLLM_TPU_QSA_PREFILL_LEAN": env_bool("VLLM_TPU_QSA_PREFILL_LEAN"),
    "VLLM_TPU_QSA_PREFILL_LEAN_WRAPPER": env_bool("VLLM_TPU_QSA_PREFILL_LEAN_WRAPPER"),
    "VLLM_TPU_QSA_PREFILL_LIVE_MASK_PADDED": env_bool(
        "VLLM_TPU_QSA_PREFILL_LIVE_MASK_PADDED"
    ),
    "VLLM_TPU_QSA_PREFILL_PAGE_COPIES": env_bool("VLLM_TPU_QSA_PREFILL_PAGE_COPIES"),
    "VLLM_TPU_QSA_PREFILL_PREFIX_PAGES": env_bool("VLLM_TPU_QSA_PREFILL_PREFIX_PAGES"),
    "VLLM_TPU_QSA_PREFILL_Q128_FALLBACK": env_bool(
        "VLLM_TPU_QSA_PREFILL_Q128_FALLBACK", default=False
    ),
    "VLLM_TPU_QSA_PREFILL_QUERY_TILE": env_nonnegative_int(
        "VLLM_TPU_QSA_PREFILL_QUERY_TILE", 0
    ),
    "VLLM_TPU_QSA_PREFILL_REPLICATED_TOKEN_SHARD": env_bool(
        "VLLM_TPU_QSA_PREFILL_REPLICATED_TOKEN_SHARD", default=False
    ),
    "VLLM_TPU_QSA_PREFILL_REPLICATED_TOKEN_SHARD_MIN_TOKENS": env_nonnegative_int(
        "VLLM_TPU_QSA_PREFILL_REPLICATED_TOKEN_SHARD_MIN_TOKENS", 256
    ),
    "VLLM_TPU_QSA_PREFILL_SC_BOUNDED_COPY": env_bool(
        "VLLM_TPU_QSA_PREFILL_SC_BOUNDED_COPY", default=False
    ),
    "VLLM_TPU_QSA_PREFILL_TAIL_ALIGN": env_bool(
        "VLLM_TPU_QSA_PREFILL_TAIL_ALIGN", default=False
    ),
    "VLLM_TPU_QSA_PREFILL_UNION_ALPHA": env_float(
        "VLLM_TPU_QSA_PREFILL_UNION_ALPHA", 0.0
    ),
    "VLLM_TPU_QSA_PREFILL_UNION_CAP": env_nonnegative_int(
        "VLLM_TPU_QSA_PREFILL_UNION_CAP", 12288
    ),
    "VLLM_TPU_QSA_PREFILL_UNION_COMPACT_COPY": env_str(
        "VLLM_TPU_QSA_PREFILL_UNION_COMPACT_COPY", "vmem"
    ),
    "VLLM_TPU_QSA_PREFILL_UNION_COMPACT_REQS": env_nonnegative_int(
        "VLLM_TPU_QSA_PREFILL_UNION_COMPACT_REQS", 0
    ),
    "VLLM_TPU_QSA_PREFILL_UNION_DCP": env_bool("VLLM_TPU_QSA_PREFILL_UNION_DCP"),
    "VLLM_TPU_QSA_PREFILL_UNION_DCP_ALPHA": env_float(
        "VLLM_TPU_QSA_PREFILL_UNION_DCP_ALPHA", 0.6
    ),
    "VLLM_TPU_QSA_PREFILL_UNION_DCP_COST": env_str(
        "VLLM_TPU_QSA_PREFILL_UNION_DCP_COST", "0.15,2.31e-5,0.17,7.2e-3"
    ),
    "VLLM_TPU_QSA_PREFILL_UNION_DCP_PRECHECK": env_nonnegative_int(
        "VLLM_TPU_QSA_PREFILL_UNION_DCP_PRECHECK", 8
    ),
    "VLLM_TPU_QSA_PREFILL_UNION_GATHERED": env_str(
        "VLLM_TPU_QSA_PREFILL_UNION_GATHERED", ""
    ),
    "VLLM_TPU_QSA_PREFILL_UNION_GATHERED_LEAN": env_bool(
        "VLLM_TPU_QSA_PREFILL_UNION_GATHERED_LEAN"
    ),
    "VLLM_TPU_QSA_PREFILL_UNION_GATHER_CHUNKS": env_int(
        "VLLM_TPU_QSA_PREFILL_UNION_GATHER_CHUNKS", 4
    ),
    "VLLM_TPU_QSA_PREFILL_UNION_GATHER_GROWTH": env_float(
        "VLLM_TPU_QSA_PREFILL_UNION_GATHER_GROWTH", 1.0
    ),
    "VLLM_TPU_QSA_PREFILL_UNION_IN_PLACE": env_bool(
        "VLLM_TPU_QSA_PREFILL_UNION_IN_PLACE"
    ),
    "VLLM_TPU_QSA_PREFILL_UNION_KV_TILE": env_nonnegative_int(
        "VLLM_TPU_QSA_PREFILL_UNION_KV_TILE", 1024
    ),
    "VLLM_TPU_QSA_PREFILL_UNION_LAZY_SHARE": env_bool(
        "VLLM_TPU_QSA_PREFILL_UNION_LAZY_SHARE"
    ),
    "VLLM_TPU_QSA_PREFILL_UNION_LISTED": env_str(
        "VLLM_TPU_QSA_PREFILL_UNION_LISTED", ""
    ),
    "VLLM_TPU_QSA_PREFILL_UNION_MIN_CONTEXT": env_nonnegative_int(
        "VLLM_TPU_QSA_PREFILL_UNION_MIN_CONTEXT", 32768
    ),
    "VLLM_TPU_QSA_PREFILL_UNION_PROBE": env_nonnegative_int(
        "VLLM_TPU_QSA_PREFILL_UNION_PROBE", 0
    ),
    "VLLM_TPU_QSA_PREFILL_UNION_PROBE_LAYERS": env_str(
        "VLLM_TPU_QSA_PREFILL_UNION_PROBE_LAYERS", ""
    ),
    "VLLM_TPU_QSA_PREFILL_UNION_QK16": env_bool("VLLM_TPU_QSA_PREFILL_UNION_QK16"),
    "VLLM_TPU_QSA_PREFILL_UNION_RUN_TABLES": env_bool(
        "VLLM_TPU_QSA_PREFILL_UNION_RUN_TABLES"
    ),
    "VLLM_TPU_QSA_PREFILL_UNION_SC_BITSET": env_bool(
        "VLLM_TPU_QSA_PREFILL_UNION_SC_BITSET"
    ),
    "VLLM_TPU_QSA_PREFILL_UNION_SC_BITS_PLAN": env_bool(
        "VLLM_TPU_QSA_PREFILL_UNION_SC_BITS_PLAN"
    ),
    "VLLM_TPU_QSA_PREFILL_UNION_SHARE_BITS": env_bool(
        "VLLM_TPU_QSA_PREFILL_UNION_SHARE_BITS"
    ),
    "VLLM_TPU_QSA_PREFILL_UNION_WALK": env_nonnegative_int(
        "VLLM_TPU_QSA_PREFILL_UNION_WALK", 0
    ),
    "VLLM_TPU_QSA_PREFILL_VPU": env_str("VLLM_TPU_QSA_PREFILL_VPU", ""),
    "VLLM_TPU_QSA_PREFIX_SLICE": env_bool("VLLM_TPU_QSA_PREFIX_SLICE", default=False),
    "VLLM_TPU_QSA_RING_DMA_BATCH": env_nonnegative_int(
        "VLLM_TPU_QSA_RING_DMA_BATCH", 0
    ),
    "VLLM_TPU_QSA_RING_SELECT": env_bool("VLLM_TPU_QSA_RING_SELECT", default=False),
    "VLLM_TPU_QSA_SORTFREE_COMPACT": env_bool("VLLM_TPU_QSA_SORTFREE_COMPACT"),
    "VLLM_TPU_QSA_STATE_COALESCE": env_bool(
        "VLLM_TPU_QSA_STATE_COALESCE", default=False
    ),
    "VLLM_TPU_QSA_TOPK_STATS": env_nonnegative_int("VLLM_TPU_QSA_TOPK_STATS", 0),
    "VLLM_TPU_QSA_UNION_CHAINED_CALLS": env_bool("VLLM_TPU_QSA_UNION_CHAINED_CALLS"),
    "VLLM_TPU_QSA_UNION_LEAN_GLUE": env_bool("VLLM_TPU_QSA_UNION_LEAN_GLUE"),
    "VLLM_TPU_QSA_VISIBLE_BYPASS": env_bool("VLLM_TPU_QSA_VISIBLE_BYPASS"),
    "VLLM_TPU_QSA_ZERO_PREFIX_FAST": env_bool(
        "VLLM_TPU_QSA_ZERO_PREFIX_FAST", default=False
    ),
    "VLLM_TPU_QWEN4_EXP_SP_EMBED_RS": env_bool("VLLM_TPU_QWEN4_EXP_SP_EMBED_RS"),
    "VLLM_TPU_QWEN4_FUSED_PREP_CHECK": lambda: os.getenv(  # experimental-env-read: served reference flags  # noqa: E501
        "VLLM_TPU_QWEN4_FUSED_PREP_CHECK", ""
    ),
    "VLLM_TPU_RPA_SCHEDULE_HBM": env_bool("VLLM_TPU_RPA_SCHEDULE_HBM"),
    "VLLM_TPU_SAMPLER_CANDIDATES_ONLY": env_bool("VLLM_TPU_SAMPLER_CANDIDATES_ONLY"),
    "VLLM_TPU_SAMPLING_COPIES_WHOLE": env_bool("VLLM_TPU_SAMPLING_COPIES_WHOLE"),
    "VLLM_TPU_SAMPLING_PARAMS_MEMO": env_bool("VLLM_TPU_SAMPLING_PARAMS_MEMO"),
    "VLLM_TPU_SAMPLING_PARAMS_REUSE": env_bool("VLLM_TPU_SAMPLING_PARAMS_REUSE"),
    "VLLM_TPU_SEED_COPIES_LATE": env_bool("VLLM_TPU_SEED_COPIES_LATE"),
    "VLLM_TPU_SHAPE_TUNED": env_bool("VLLM_TPU_SHAPE_TUNED", default=False),
    "VLLM_TPU_SORTED_SEARCH_MASK": env_bool("VLLM_TPU_SORTED_SEARCH_MASK"),
    "VLLM_TPU_SPEC_TAIL_COMPILED": env_bool("VLLM_TPU_SPEC_TAIL_COMPILED"),
    "VLLM_TPU_SP_MICROBATCH_FOLD_ALIGN": env_bool("VLLM_TPU_SP_MICROBATCH_FOLD_ALIGN"),
    "VLLM_TPU_SP_MICROBATCH_OVERLAP": env_bool("VLLM_TPU_SP_MICROBATCH_OVERLAP"),
    "VLLM_TPU_SP_MICROBATCH_OVERLAP_FORCE_OFF": env_bool(
        "VLLM_TPU_SP_MICROBATCH_OVERLAP_FORCE_OFF"
    ),
    "VLLM_TPU_STAGED_WALK_CLASS_GATHER": env_bool(
        "VLLM_TPU_STAGED_WALK_CLASS_GATHER", default=False
    ),
    "VLLM_TPU_STAGE_ENTRIES_CACHE": env_bool("VLLM_TPU_STAGE_ENTRIES_CACHE"),
    "VLLM_TPU_STEADY_DECODE_METADATA": env_bool("VLLM_TPU_STEADY_DECODE_METADATA"),
    "VLLM_TPU_STEADY_METADATA_REUSE": env_bool("VLLM_TPU_STEADY_METADATA_REUSE"),
    "VLLM_TPU_SUBST_EXTRACT_FUSED": env_bool("VLLM_TPU_SUBST_EXTRACT_FUSED"),
    "VLLM_TPU_SUBST_FRESH_IDS": env_bool("VLLM_TPU_SUBST_FRESH_IDS"),
    "VLLM_TPU_SUBST_IN_STEP_INPUTS": env_bool("VLLM_TPU_SUBST_IN_STEP_INPUTS"),
    "VLLM_TPU_TOKEN_PADDING_REUSE": env_bool("VLLM_TPU_TOKEN_PADDING_REUSE"),
    "VLLM_TPU_TP_ONESHOT_AR_MAX_ROWS": env_nonnegative_int(
        "VLLM_TPU_TP_ONESHOT_AR_MAX_ROWS", 0
    ),
    "VLLM_TPU_VERIFY_FUSED": env_bool("VLLM_TPU_VERIFY_FUSED"),
    "VLLM_TPU_VERIFY_FUSED_READ_OFFSETS": env_bool(
        "VLLM_TPU_VERIFY_FUSED_READ_OFFSETS"
    ),
    "VLLM_TPU_VERIFY_ONE_DRAW": env_bool("VLLM_TPU_VERIFY_ONE_DRAW"),
    "VLLM_TPU_WARM_SERVING_THREADS": env_bool("VLLM_TPU_WARM_SERVING_THREADS"),
    "VLLM_TPU_WARM_SPEC_LOGITS_LENGTHS": env_bool(
        "VLLM_TPU_WARM_SPEC_LOGITS_LENGTHS", default=True
    ),
    "VLLM_TPU_ZERO_PADDED_SEQ_LENS": env_bool("VLLM_TPU_ZERO_PADDED_SEQ_LENS"),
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
