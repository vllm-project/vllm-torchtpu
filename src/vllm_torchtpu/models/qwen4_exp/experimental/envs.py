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


def env_strict_bool(env_name: str) -> Callable[[], bool]:
    """Strict default-off boolean knob: unset, ``""``, or ``"0"`` is False;
    ``"1"`` is True; anything else raises ``ValueError``."""

    def _get_strict_bool_env() -> bool:
        value = os.getenv(env_name)  # experimental-env-read: served reference flags
        if value is None:
            return False
        stripped = value.strip()
        if stripped in ("", "0"):
            return False
        if stripped == "1":
            return True
        raise ValueError(f"{env_name} must be 0 or 1, got {value!r}")

    return _get_strict_bool_env


def env_exact_one(env_name: str) -> Callable[[], bool]:
    """True only when the env var is literally ``"1"``; otherwise False."""

    def _get_exact_one_env() -> bool:
        return (
            os.getenv(env_name) == "1"  # experimental-env-read: served reference flags
        )

    return _get_exact_one_env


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


def _env_hc_prefill_tile() -> str | int | None:
    raw = env_str("VLLM_TPU_HC_PREFILL_TILE", "")()
    if not raw:
        return None
    if raw.lower() == "auto":
        return "auto"
    return env_nonnegative_int("VLLM_TPU_HC_PREFILL_TILE", 0)()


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
    "FUSED_MOE_DECODE_COMPACT_PIPE": env_nonnegative_int(
        "FUSED_MOE_DECODE_COMPACT_PIPE", 0
    ),
    "FUSED_MOE_DECODE_COMPACT_PIPE_ROWS": env_nonnegative_int(
        "FUSED_MOE_DECODE_COMPACT_PIPE_ROWS", 32
    ),
    "FUSED_MOE_DECODE_COMPACT_ROWS": env_nonnegative_int(
        "FUSED_MOE_DECODE_COMPACT_ROWS", 0
    ),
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
    "QWEN4_EXP_PD_BATCHED_ADMISSION": env_bool("QWEN4_EXP_PD_BATCHED_ADMISSION"),
    "QWEN4_EXP_PD_DEFER_LOAD_SUBMIT": env_bool("QWEN4_EXP_PD_DEFER_LOAD_SUBMIT"),
    "QWEN4_EXP_PD_DRAFT_CACHE": env_str("QWEN4_EXP_PD_DRAFT_CACHE", ""),
    "QWEN4_EXP_PD_DRAFT_KV": env_bool("QWEN4_EXP_PD_DRAFT_KV"),
    "QWEN4_EXP_PD_DRAFT_KV_SPLIT_KEYS": env_bool("QWEN4_EXP_PD_DRAFT_KV_SPLIT_KEYS"),
    "QWEN4_EXP_PD_EARLY_POLL": env_bool("QWEN4_EXP_PD_EARLY_POLL"),
    "QWEN4_EXP_PD_FAST_ADMIT": env_bool("QWEN4_EXP_PD_FAST_ADMIT"),
    "QWEN4_EXP_PD_LANDX_DEFER_REPACK": env_bool("QWEN4_EXP_PD_LANDX_DEFER_REPACK"),
    "QWEN4_EXP_PD_PRODUCER_MERGED": env_exact_one("QWEN4_EXP_PD_PRODUCER_MERGED"),
    "QWEN4_EXP_PD_REPACK_L2": env_bool("QWEN4_EXP_PD_REPACK_L2"),
    "QWEN4_EXP_PD_REPACK_SHAPE": env_str("QWEN4_EXP_PD_REPACK_SHAPE", ""),
    "QWEN4_EXP_PD_ROUTED_DST": env_str("QWEN4_EXP_PD_ROUTED_DST", ""),
    "QWEN4_EXP_PD_STAGING_BYTES": env_int("QWEN4_EXP_PD_STAGING_BYTES", 8 << 30),
    "QWEN4_EXP_PD_STAGING_LEASES": env_nonnegative_int(
        "QWEN4_EXP_PD_STAGING_LEASES", 0
    ),
    "QWEN4_EXP_PD_STAGING_QUARANTINE_STEPS": env_nonnegative_int(
        "QWEN4_EXP_PD_STAGING_QUARANTINE_STEPS", 3
    ),
    "QWEN4_EXP_PD_SYNC_REPACK": env_bool("QWEN4_EXP_PD_SYNC_REPACK"),
    "QWEN4_EXP_PD_VERIFY_SPLIT_KEYS": env_bool("QWEN4_EXP_PD_VERIFY_SPLIT_KEYS"),
    "QWEN4_EXP_POOL_GRAPH_COPIES": env_nonnegative_int(
        "QWEN4_EXP_POOL_GRAPH_COPIES", 0
    ),
    "QWEN4_EXP_POOL_HEADROOM_BYTES": env_optional_int("QWEN4_EXP_POOL_HEADROOM_BYTES"),
    "QWEN4_EXP_POOL_SIZING": env_str("QWEN4_EXP_POOL_SIZING", "hbm"),
    "QWEN4_EXP_STATIC_POOL_FILL": env_int("QWEN4_EXP_STATIC_POOL_FILL", 0),
    "QWEN4_EXP_PREFILL_SP_EXIT_ALL_TO_ALL": env_bool(
        "QWEN4_EXP_PREFILL_SP_EXIT_ALL_TO_ALL"
    ),
    "QWEN4_EXP_PREFILL_SP_GATHER_FP8": env_bool("QWEN4_EXP_PREFILL_SP_GATHER_FP8"),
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
    "TPU_MOE_COMBINE_PRESORTED": env_bool("TPU_MOE_COMBINE_PRESORTED"),
    "TPU_MOE_DENSE_EXPERT_THRESHOLD": env_nonnegative_int(
        "TPU_MOE_DENSE_EXPERT_THRESHOLD", 0
    ),
    "TPU_MOE_NONEP_COMBINE_PACKED": env_bool("TPU_MOE_NONEP_COMBINE_PACKED"),
    "TPU_MOE_NONEP_COMBINE_PRESORTED": env_bool("TPU_MOE_NONEP_COMBINE_PRESORTED"),
    "TPU_MOE_NONEP_DISPATCH_CHUNKS": env_with_choices(
        "TPU_MOE_NONEP_DISPATCH_CHUNKS", "1", ["1", "2", "4"], case_sensitive=False
    ),
    "TPU_MOE_NONEP_FUSED_MLP": env_bool("TPU_MOE_NONEP_FUSED_MLP"),
    "TPU_MOE_NONEP_GATHER": env_with_choices(
        "TPU_MOE_NONEP_GATHER",
        "xla",
        ["xla", "sc_padded", "sc_fp8"],
        case_sensitive=False,
    ),
    "TPU_MOE_NONEP_GMM_BUCKET": env_with_choices(
        "TPU_MOE_NONEP_GMM_BUCKET", "0", ["0", "32", "64"]
    ),
    "TPU_MOE_NONEP_GMM_CHUNK_EPILOGUE": env_with_choices(
        "TPU_MOE_NONEP_GMM_CHUNK_EPILOGUE", "0", ["0", "1", "2", "3"]
    ),
    "TPU_MOE_NONEP_GMM_EXPERTS_PER_VISIT": env_with_choices(
        "TPU_MOE_NONEP_GMM_EXPERTS_PER_VISIT", "1", ["1", "2"]
    ),
    "TPU_MOE_NONEP_GMM_WINDOW_ROWS": env_with_choices(
        "TPU_MOE_NONEP_GMM_WINDOW_ROWS", "0", ["0", "128", "256"]
    ),
    "TPU_MOE_NONEP_PERMUTE": env_with_choices(
        "TPU_MOE_NONEP_PERMUTE",
        "sorts",
        ["sorts", "packed_onehot"],
        case_sensitive=False,
    ),
    "TPU_MOE_NONEP_RFORM_PORT": env_bool("TPU_MOE_NONEP_RFORM_PORT"),
    "TPU_MOE_SKIP_PADDED_TOKENS": env_bool("TPU_MOE_SKIP_PADDED_TOKENS"),
    "TPU_QWEN4_HC_DECODE_COMPARE": env_bool("TPU_QWEN4_HC_DECODE_COMPARE"),
    "TPU_QWEN4_HC_DECODE_FOLD": env_bool("TPU_QWEN4_HC_DECODE_FOLD"),
    "TPU_QWEN4_HC_DECODE_FUSED": env_bool("TPU_QWEN4_HC_DECODE_FUSED"),
    "TPU_QWEN4_HC_DECODE_INJECT_FOLD": env_bool("TPU_QWEN4_HC_DECODE_INJECT_FOLD"),
    "TPU_QWEN4_HC_DECODE_TILE_ROWS": env_int("TPU_QWEN4_HC_DECODE_TILE_ROWS", 0),
    "TPU_QWEN4_HC_DECODE_UP_T": env_bool("TPU_QWEN4_HC_DECODE_UP_T"),
    "TPU_QWEN4_HC_DECODE_W1_SCHED": env_with_choices(
        "TPU_QWEN4_HC_DECODE_W1_SCHED", "", ["", "0", "1"]
    ),
    "TPU_QWEN4_HC_DECODE_WIDE": env_int("TPU_QWEN4_HC_DECODE_WIDE", 0),
    "TPU_QWEN4_HC_DECODE_WIDE_MIN_ROWS": env_nonnegative_int(
        "TPU_QWEN4_HC_DECODE_WIDE_MIN_ROWS", 0
    ),
    "TPU_QWEN4_HC_PREFILL_COMPARE": env_bool("TPU_QWEN4_HC_PREFILL_COMPARE"),
    "TPU_QWEN4_HC_PREFILL_DOWN_ASM": env_bool("TPU_QWEN4_HC_PREFILL_DOWN_ASM"),
    "TPU_QWEN4_HC_PREFILL_FOLD": env_bool("TPU_QWEN4_HC_PREFILL_FOLD"),
    "TPU_QWEN4_HC_PREFILL_FUSED_MIX": env_bool("TPU_QWEN4_HC_PREFILL_FUSED_MIX"),
    "TPU_QWEN4_HC_PREFILL_NORM": env_with_choices(
        "TPU_QWEN4_HC_PREFILL_NORM",
        "vpu",
        ["vpu", "rows64", "gram", "gram64", "bf16ep", "bf16ep64"],
        case_sensitive=False,
    ),
    "TPU_QWEN4_HC_PREFILL_ODD_TILES": env_bool("TPU_QWEN4_HC_PREFILL_ODD_TILES"),
    "TPU_QWEN4_HC_PREFILL_PARTIAL_TILE": env_bool("TPU_QWEN4_HC_PREFILL_PARTIAL_TILE"),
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
    "VLLM_TPU_DRAFT_CARRY_ROWS_FRESH": env_bool("VLLM_TPU_DRAFT_CARRY_ROWS_FRESH"),
    "VLLM_TPU_DRAFT_CARRY_SHARD_ARGMAX": env_bool(
        "VLLM_TPU_DRAFT_CARRY_SHARD_ARGMAX", default=False
    ),
    "VLLM_TPU_DRAFT_EMBED_H8": env_bool("VLLM_TPU_DRAFT_EMBED_H8", default=False),
    "VLLM_TPU_DRAFT_EMBED_REPL": env_bool("VLLM_TPU_DRAFT_EMBED_REPL", default=False),
    "VLLM_TPU_DRAFT_LM_HEAD_FP8": env_bool("VLLM_TPU_DRAFT_LM_HEAD_FP8", default=False),
    # With VLLM_TPU_MTP_DRAFT_ROWS: draft step 0's first token and hidden carry
    # from one program over the untrimmed [capacity] outputs, instead of eager
    # [:rows] views that torch_tpu copies with an execute_as_strided program
    # before the propose and the fused loop (same values; off with
    # VLLM_TPU_DRAFT_CARRY_FUSED, which takes precedence).
    "VLLM_TPU_DRAFT_ROWS_FRESH": env_bool("VLLM_TPU_DRAFT_ROWS_FRESH"),
    "VLLM_TPU_DRAFT_SEED_BOOTSTRAP_PAD": env_bool("VLLM_TPU_DRAFT_SEED_BOOTSTRAP_PAD"),
    "VLLM_TPU_DRAFT_SEED_EXTRAS": env_bool("VLLM_TPU_DRAFT_SEED_EXTRAS"),
    "VLLM_TPU_DRAFT_SEED_FUSED": env_bool("VLLM_TPU_DRAFT_SEED_FUSED"),
    "VLLM_TPU_DRAFT_SHARD_ARGMAX": env_bool(
        "VLLM_TPU_DRAFT_SHARD_ARGMAX", default=False
    ),
    "VLLM_TPU_DRAFT_TOP_TOKENS": env_bool("VLLM_TPU_DRAFT_TOP_TOKENS", default=False),
    "VLLM_TPU_EXTRACT_AFTER_FORWARD": env_bool("VLLM_TPU_EXTRACT_AFTER_FORWARD"),
    "VLLM_TPU_FAST_METADATA_BUILD": env_bool("VLLM_TPU_FAST_METADATA_BUILD"),
    "VLLM_TPU_FUSED_ASYNC_DRAFT_SEED": env_bool(
        "VLLM_TPU_FUSED_ASYNC_DRAFT_SEED", default=True
    ),
    "VLLM_TPU_FUSED_DRAFT_ALL_STEPS": env_bool(
        "VLLM_TPU_FUSED_DRAFT_ALL_STEPS", default=False
    ),
    "VLLM_TPU_FUSED_DRAFT_SEED_PARTIAL": env_bool(
        "VLLM_TPU_FUSED_DRAFT_SEED_PARTIAL", default=False
    ),
    "VLLM_TPU_FUSED_READ_OFFSET_UPDATE": env_bool(
        "VLLM_TPU_FUSED_READ_OFFSET_UPDATE", default=True
    ),
    "VLLM_TPU_GDN_DIRECT_SOLVE": env_bool("VLLM_TPU_GDN_DIRECT_SOLVE", default=False),
    "VLLM_TPU_GDN_G1_BODY": env_bool("VLLM_TPU_GDN_G1_BODY"),
    "VLLM_TPU_GDN_LEAN_GLUE": env_bool("VLLM_TPU_GDN_LEAN_GLUE"),
    "VLLM_TPU_GDN_LEAN_GLUE3": env_bool("VLLM_TPU_GDN_LEAN_GLUE3"),
    "VLLM_TPU_GDN_MIXED_TILE_POW2": env_bool("VLLM_TPU_GDN_MIXED_TILE_POW2"),
    "VLLM_TPU_GDN_PREFILL_BF16_QKV_2D": env_bool("VLLM_TPU_GDN_PREFILL_BF16_QKV_2D"),
    "VLLM_TPU_GDN_PREFILL_DENSE_GATE_EXP": env_bool(
        "VLLM_TPU_GDN_PREFILL_DENSE_GATE_EXP"
    ),
    "VLLM_TPU_GDN_PREFILL_DOT_PRECISION": env_with_choices(
        "VLLM_TPU_GDN_PREFILL_DOT_PRECISION", "", ["", "bf16"]
    ),
    "VLLM_TPU_GDN_PREFILL_MXU_CONV": env_bool("VLLM_TPU_GDN_PREFILL_MXU_CONV"),
    "VLLM_TPU_GDN_PREFILL_NO_ZERO_INIT": env_bool("VLLM_TPU_GDN_PREFILL_NO_ZERO_INIT"),
    "VLLM_TPU_GDN_PREFILL_QKV_FROM_PROJ": env_bool(
        "VLLM_TPU_GDN_PREFILL_QKV_FROM_PROJ"
    ),
    "VLLM_TPU_GDN_PREFILL_RAW_QKV": env_bool("VLLM_TPU_GDN_PREFILL_RAW_QKV"),
    "VLLM_TPU_GDN_PREFILL_SHARED_KKT": env_bool("VLLM_TPU_GDN_PREFILL_SHARED_KKT"),
    "VLLM_TPU_GDN_PREFILL_TINV_MODE": env_with_choices(
        "VLLM_TPU_GDN_PREFILL_TINV_MODE", "", ["", "recursive"]
    ),
    "VLLM_TPU_GDN_STEP_KERNEL_METADATA": env_bool("VLLM_TPU_GDN_STEP_KERNEL_METADATA"),
    "VLLM_TPU_GDN_V3_SINGLE_LAUNCH": env_bool("VLLM_TPU_GDN_V3_SINGLE_LAUNCH"),
    "VLLM_TPU_GDN_V3_WINDOW_VERIFY": env_bool("VLLM_TPU_GDN_V3_WINDOW_VERIFY"),
    "VLLM_TPU_GDN_WINDOW_FACTORED": env_bool("VLLM_TPU_GDN_WINDOW_FACTORED"),
    "VLLM_TPU_GDN_WINDOW_LOG": env_bool("VLLM_TPU_GDN_WINDOW_LOG"),
    "VLLM_TPU_GDN_WINDOW_TILE": env_bool("VLLM_TPU_GDN_WINDOW_TILE"),
    "VLLM_TPU_HC_DECODE_FUSED_MAX_ROWS": env_str(
        "VLLM_TPU_HC_DECODE_FUSED_MAX_ROWS", ""
    ),
    "VLLM_TPU_HC_PREFILL_COMBINE_MIX": env_bool("VLLM_TPU_HC_PREFILL_COMBINE_MIX"),
    "VLLM_TPU_HC_PREFILL_INJECT": env_bool("VLLM_TPU_HC_PREFILL_INJECT"),
    "VLLM_TPU_HC_PREFILL_TILE": _env_hc_prefill_tile,
    "VLLM_TPU_HC_PREFILL_UP_T": env_bool("VLLM_TPU_HC_PREFILL_UP_T"),
    "VLLM_TPU_HC_PREFILL_WIDE_TILE": env_nonnegative_int(
        "VLLM_TPU_HC_PREFILL_WIDE_TILE", 0
    ),
    "VLLM_TPU_HC_UP_PRETRANSPOSE": lambda: env_bool(
        "VLLM_TPU_HC_UP_PRETRANSPOSE",
        default=(
            env_bool("TPU_QWEN4_HC_DECODE_FUSED")()
            and not env_int("TPU_QWEN4_HC_DECODE_WIDE", 0)()
            and (
                not env_bool("TPU_QWEN4_HC_DECODE_COMPARE")()
                or env_bool("VLLM_TPU_HC_CMP_BLOCK_DMA")()
            )
        ),
    )(),
    "VLLM_TPU_HC_XLA_MAX_ROWS": env_str("VLLM_TPU_HC_XLA_MAX_ROWS", ""),
    "VLLM_TPU_HOST_LEAN": env_bool("VLLM_TPU_HOST_LEAN", default=False),
    "VLLM_TPU_HOST_TOKEN_LISTS": env_bool("VLLM_TPU_HOST_TOKEN_LISTS"),
    "VLLM_TPU_LMH_HIDDEN_MAJOR_DRAFT": env_bool("VLLM_TPU_LMH_HIDDEN_MAJOR_DRAFT"),
    "VLLM_TPU_MAMBA_TAIL_FOLD": env_bool("VLLM_TPU_MAMBA_TAIL_FOLD", default=False),
    "VLLM_TPU_MAMBA_TAIL_FOLD_DCP": env_bool(
        "VLLM_TPU_MAMBA_TAIL_FOLD_DCP", default=False
    ),
    "VLLM_TPU_MAMBA_TAIL_FOLD_UNIT": env_int("VLLM_TPU_MAMBA_TAIL_FOLD_UNIT", 0),
    "VLLM_TPU_MAMBA_TAIL_FOLD_UNIT_CP": env_bool(
        "VLLM_TPU_MAMBA_TAIL_FOLD_UNIT_CP", default=False
    ),
    "VLLM_TPU_MOE_DECODE_AR_H8_MIN_ROWS": env_nonnegative_int(
        "VLLM_TPU_MOE_DECODE_AR_H8_MIN_ROWS", 0
    ),
    "VLLM_TPU_MOE_DECODE_AR_REDUCE": env_with_choices(
        "VLLM_TPU_MOE_DECODE_AR_REDUCE", "", ["", "h8", "xla"]
    ),
    "VLLM_TPU_MTP_DRAFT_DECODE_ROWS": env_bool("VLLM_TPU_MTP_DRAFT_DECODE_ROWS"),
    "VLLM_TPU_HXG_GDN_META": env_with_choices("VLLM_TPU_HXG_GDN_META", "0", ["0", "1"]),
    "VLLM_TPU_HXG_PLE_ONE": env_with_choices("VLLM_TPU_HXG_PLE_ONE", "0", ["0", "1"]),
    "VLLM_TPU_HXG_SINK_LAYOUT": env_with_choices(
        "VLLM_TPU_HXG_SINK_LAYOUT", "0", ["0", "1"]
    ),
    "VLLM_TPU_MTP_DRAFT_PADDING_MASK": env_bool("VLLM_TPU_MTP_DRAFT_PADDING_MASK"),
    "VLLM_TPU_MTP_LOOP_MAIN_KV_ONLY": env_bool("VLLM_TPU_MTP_LOOP_MAIN_KV_ONLY"),
    "VLLM_TPU_PD_GATHER_BULK": env_exact_one("VLLM_TPU_PD_GATHER_BULK"),
    "VLLM_TPU_PD_REPACK_GROUP": env_int("VLLM_TPU_PD_REPACK_GROUP", 1),
    "VLLM_TPU_PD_STAGING_FOLD": env_exact_one("VLLM_TPU_PD_STAGING_FOLD"),
    "VLLM_TPU_PINNED_TOKEN_COPY": env_bool("VLLM_TPU_PINNED_TOKEN_COPY"),
    "VLLM_TPU_PLE_CHANNEL_SHARD": env_with_choices(
        "VLLM_TPU_PLE_CHANNEL_SHARD", "0", ["0", "4"]
    ),
    "VLLM_TPU_PLE_CONV_HISTORY_FAST": env_bool("VLLM_TPU_PLE_CONV_HISTORY_FAST"),
    "VLLM_TPU_PLE_CONV_ONEHOT": env_bool("VLLM_TPU_PLE_CONV_ONEHOT"),
    "VLLM_TPU_PLE_D14_FOLD": env_bool("VLLM_TPU_PLE_D14_FOLD"),
    "VLLM_TPU_PLE_DECODE_BOUNDED": env_with_choices(
        "VLLM_TPU_PLE_DECODE_BOUNDED", "0", ["0", "1", "2"]
    ),
    "VLLM_TPU_PLE_FUSED": env_bool("VLLM_TPU_PLE_FUSED"),
    "VLLM_TPU_PLE_FUSED_GATE": env_bool("VLLM_TPU_PLE_FUSED_GATE"),
    "VLLM_TPU_PLE_FUSED_PRECISION": env_with_choices(
        "VLLM_TPU_PLE_FUSED_PRECISION", "torch", ["torch", "xla"]
    ),
    "VLLM_TPU_PLE_FUSED_TAP_MODE": env_with_choices(
        "VLLM_TPU_PLE_FUSED_TAP_MODE",
        "slice",
        ["slice", "roll", "mxu", "single", "single_mxu"],
    ),
    "VLLM_TPU_PLE_FUSED_TILE": env_int("VLLM_TPU_PLE_FUSED_TILE", 128),
    "VLLM_TPU_PLE_HISTORY_ROW_KERNEL": env_bool("VLLM_TPU_PLE_HISTORY_ROW_KERNEL"),
    "VLLM_TPU_PLE_HOST_IDS": env_bool("VLLM_TPU_PLE_HOST_IDS"),
    "VLLM_TPU_PLE_HOST_IDS_CHECK": env_nonnegative_int(
        "VLLM_TPU_PLE_HOST_IDS_CHECK", 0
    ),
    "VLLM_TPU_PLE_LOOKUP_CHUNK_MIN_ROWS": env_nonnegative_int(
        "VLLM_TPU_PLE_LOOKUP_CHUNK_MIN_ROWS", 0
    ),
    "VLLM_TPU_PLE_LOOKUP_CHUNK_TOKENS": env_nonnegative_int(
        "VLLM_TPU_PLE_LOOKUP_CHUNK_TOKENS", 8
    ),
    "VLLM_TPU_PLE_OWNED_GATHER_PCT": env_nonnegative_int(
        "VLLM_TPU_PLE_OWNED_GATHER_PCT", 0
    ),
    "VLLM_TPU_PLE_PREFILL_CONV": env_bool("VLLM_TPU_PLE_PREFILL_CONV"),
    "VLLM_TPU_PLE_SKIP_EMPTY_CHUNKS": env_bool("VLLM_TPU_PLE_SKIP_EMPTY_CHUNKS"),
    "VLLM_TPU_PLE_UNIFORM_COND": env_bool("VLLM_TPU_PLE_UNIFORM_COND"),
    "VLLM_TPU_PLE_WRDEFER": env_with_choices(
        "VLLM_TPU_PLE_WRDEFER", "0", ["0", "1", "2", "4", "8"]
    ),
    "VLLM_TPU_PREFLAT_FWD_ARGS": env_bool("VLLM_TPU_PREFLAT_FWD_ARGS"),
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
    "VLLM_TPU_QSA_DCP_FUSED_MERGE": env_strict_bool("VLLM_TPU_QSA_DCP_FUSED_MERGE"),
    "VLLM_TPU_QSA_DCP_MERGE": env_with_choices(
        "VLLM_TPU_QSA_DCP_MERGE", "", ["", "rs", "rs_bf16", "proj"]
    ),
    "VLLM_TPU_QSA_DCP_MERGE_SCORES": env_bool("VLLM_TPU_QSA_DCP_MERGE_SCORES"),
    "VLLM_TPU_QSA_DCP_META_PARTITION": env_bool("VLLM_TPU_QSA_DCP_META_PARTITION"),
    "VLLM_TPU_QSA_DCP_ONE_GATHER": env_bool("VLLM_TPU_QSA_DCP_ONE_GATHER"),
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
    "VLLM_TPU_QSA_DCP_SC_BOUNDED_COPY": env_strict_bool(
        "VLLM_TPU_QSA_DCP_SC_BOUNDED_COPY"
    ),
    "VLLM_TPU_QSA_DCP_SPLIT_LSE": env_bool("VLLM_TPU_QSA_DCP_SPLIT_LSE"),
    "VLLM_TPU_QSA_DECODE_COMPACT_SCHEDULE": env_bool(
        "VLLM_TPU_QSA_DECODE_COMPACT_SCHEDULE", default=False
    ),
    "VLLM_TPU_QSA_DECODE_FAST_FETCH": env_bool(
        "VLLM_TPU_QSA_DECODE_FAST_FETCH", default=False
    ),
    "VLLM_TPU_QSA_DECODE_FUSED_UNION": env_strict_bool(
        "VLLM_TPU_QSA_DECODE_FUSED_UNION"
    ),
    "VLLM_TPU_QSA_DECODE_FUSED_UNION_ISSUE": env_with_choices(
        "VLLM_TPU_QSA_DECODE_FUSED_UNION_ISSUE",
        "serial",
        ["", "serial", "overlap"],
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
    "VLLM_TPU_QSA_DECODE_KV_BLOCK_ONE_WINDOW": env_nonnegative_int(
        "VLLM_TPU_QSA_DECODE_KV_BLOCK_ONE_WINDOW", 0
    ),
    "VLLM_TPU_QSA_DECODE_LEAN_FETCH": env_bool(
        "VLLM_TPU_QSA_DECODE_LEAN_FETCH", default=False
    ),
    "VLLM_TPU_QSA_DECODE_NO_EARLY_EXIT": env_bool(
        "VLLM_TPU_QSA_DECODE_NO_EARLY_EXIT", default=False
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
    "VLLM_TPU_QSA_BF16_REDUCE_PRECISION": env_bool(
        "VLLM_TPU_QSA_BF16_REDUCE_PRECISION", default=False
    ),
    "VLLM_TPU_QSA_DECODE_REQUEST_SHARD": env_bool(
        "VLLM_TPU_QSA_DECODE_REQUEST_SHARD", default=False
    ),
    "VLLM_TPU_QSA_DECODE_REQUEST_SHARD_MIN_ROWS": env_nonnegative_int(
        "VLLM_TPU_QSA_DECODE_REQUEST_SHARD_MIN_ROWS", 0
    ),
    "VLLM_TPU_QSA_DECODE_RPA_BKV": env_nonnegative_int(
        "VLLM_TPU_QSA_DECODE_RPA_BKV", 256
    ),
    "VLLM_TPU_QSA_DECODE_RPA_FETCH": env_str("VLLM_TPU_QSA_DECODE_RPA_FETCH", ""),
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
    "VLLM_TPU_QSA_DECODE_RPA_UNION_O1S": env_nonnegative_int(
        "VLLM_TPU_QSA_DECODE_RPA_UNION_O1S", 0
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
    "VLLM_TPU_QSA_DRAFT_NO_INDEX_STATE": env_bool("VLLM_TPU_QSA_DRAFT_NO_INDEX_STATE"),
    "VLLM_TPU_QSA_DRAFT_SELECTION_SLICE": env_bool(
        "VLLM_TPU_QSA_DRAFT_SELECTION_SLICE"
    ),
    "VLLM_TPU_QSA_FUSED_DCP_BLOCKS": env_bool("VLLM_TPU_QSA_FUSED_DCP_BLOCKS"),
    "VLLM_TPU_QSA_FUSED_KV_WRITE": env_bool(
        "VLLM_TPU_QSA_FUSED_KV_WRITE", default=False
    ),
    "VLLM_TPU_QSA_FUSED_KV_WRITE_LEAN": env_strict_bool(
        "VLLM_TPU_QSA_FUSED_KV_WRITE_LEAN"
    ),
    "VLLM_TPU_QSA_INDEXER_DENSE_STEP": env_bool(
        "VLLM_TPU_QSA_INDEXER_DENSE_STEP", default=False
    ),
    "VLLM_TPU_QSA_INDEXER_HOIST_META": env_bool(
        "VLLM_TPU_QSA_INDEXER_HOIST_META", default=False
    ),
    "VLLM_TPU_QSA_INDEXER_KEY_LANES": env_nonnegative_int(
        "VLLM_TPU_QSA_INDEXER_KEY_LANES", 0
    ),
    "VLLM_TPU_QSA_INDEXER_MIXED_ONLY": env_bool(
        "VLLM_TPU_QSA_INDEXER_MIXED_ONLY", default=False
    ),
    "VLLM_TPU_QSA_INDEXER_PADDED_ROWS": env_strict_bool(
        "VLLM_TPU_QSA_INDEXER_PADDED_ROWS"
    ),
    "VLLM_TPU_QSA_INDEXER_SC_BOUNDED_COPY": env_bool(
        "VLLM_TPU_QSA_INDEXER_SC_BOUNDED_COPY", default=False
    ),
    "VLLM_TPU_QSA_INDEXER_SHARD_SKIP_SP": env_bool(
        "VLLM_TPU_QSA_INDEXER_SHARD_SKIP_SP", default=False
    ),
    "VLLM_TPU_QSA_INDEXER_STRIDED_KEYS": env_bool(
        "VLLM_TPU_QSA_INDEXER_STRIDED_KEYS", default=False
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
    "VLLM_TPU_QSA_INDEX_ROPE_DERIVED": env_strict_bool(
        "VLLM_TPU_QSA_INDEX_ROPE_DERIVED"
    ),
    "VLLM_TPU_QSA_MAIN_KV_DMA_BATCH": env_nonnegative_int(
        "VLLM_TPU_QSA_MAIN_KV_DMA_BATCH", 0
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
    "VLLM_TPU_QSA_INDEXER_BALANCED_SHARD": env_bool(
        "VLLM_TPU_QSA_INDEXER_BALANCED_SHARD", default=False
    ),
    "VLLM_TPU_QSA_MAIN_PAD_TILE": env_bool("VLLM_TPU_QSA_MAIN_PAD_TILE", default=False),
    "VLLM_TPU_QSA_PAIRED_MAIN_PAD_TILE": env_bool(
        "VLLM_TPU_QSA_PAIRED_MAIN_PAD_TILE", default=False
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
    "VLLM_TPU_QSA_PREFILL_EPI_FOLD": env_bool(
        "VLLM_TPU_QSA_PREFILL_EPI_FOLD", default=False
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
    "VLLM_TPU_QSA_PREFILL_INDEXER_NO_COND": env_bool(
        "VLLM_TPU_QSA_PREFILL_INDEXER_NO_COND", default=False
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
    "VLLM_TPU_QSA_PREFILL_QPREP_FUSED": env_bool(
        "VLLM_TPU_QSA_PREFILL_QPREP_FUSED", default=False
    ),
    "VLLM_TPU_QSA_PREFILL_QPROJ_FILL": env_bool(
        "VLLM_TPU_QSA_PREFILL_QPROJ_FILL", default=False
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
    "VLLM_TPU_QSA_PREFILL_RING_PRODUCER": env_bool(
        "VLLM_TPU_QSA_PREFILL_RING_PRODUCER", default=False
    ),
    "VLLM_TPU_QSA_PREFILL_SC_BOUNDED_COPY": env_bool(
        "VLLM_TPU_QSA_PREFILL_SC_BOUNDED_COPY", default=False
    ),
    "VLLM_TPU_QSA_PREFILL_ACTIVE_PREFIX": env_bool(
        "VLLM_TPU_QSA_PREFILL_ACTIVE_PREFIX", default=False
    ),
    "VLLM_TPU_QSA_PREFILL_TAIL_ALIGN": env_bool(
        "VLLM_TPU_QSA_PREFILL_TAIL_ALIGN", default=False
    ),
    "VLLM_TPU_QSA_PREFILL_UNION_ALIGN_GATHER": env_bool(
        "VLLM_TPU_QSA_PREFILL_UNION_ALIGN_GATHER"
    ),
    "VLLM_TPU_QSA_PREFILL_UNION_ALPHA": env_float(
        "VLLM_TPU_QSA_PREFILL_UNION_ALPHA", 0.0
    ),
    "VLLM_TPU_QSA_PREFILL_UNION_BF16_SOFTMAX": env_bool(
        "VLLM_TPU_QSA_PREFILL_UNION_BF16_SOFTMAX", default=False
    ),
    "VLLM_TPU_QSA_PREFILL_UNION_CAP": env_nonnegative_int(
        "VLLM_TPU_QSA_PREFILL_UNION_CAP", 12288
    ),
    "VLLM_TPU_QSA_PREFILL_UNION_CLASS_WALK": lambda: int(
        env_with_choices(
            "VLLM_TPU_QSA_PREFILL_UNION_CLASS_WALK", "0", ["0", "16", "32"]
        )()
        or "0"
    ),
    "VLLM_TPU_QSA_PREFILL_UNION_COMPACT_COPY": env_str(
        "VLLM_TPU_QSA_PREFILL_UNION_COMPACT_COPY", "vmem"
    ),
    "VLLM_TPU_QSA_PREFILL_UNION_COMPACT_REQS": env_nonnegative_int(
        "VLLM_TPU_QSA_PREFILL_UNION_COMPACT_REQS", 0
    ),
    "VLLM_TPU_QSA_PREFILL_UNION_COUNT": env_nonnegative_int(
        "VLLM_TPU_QSA_PREFILL_UNION_COUNT", 0
    ),
    "VLLM_TPU_QSA_PREFILL_UNION_FOS": env_int("VLLM_TPU_QSA_PREFILL_UNION_FOS", 0),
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
    "VLLM_TPU_QSA_PREFILL_UNION_LEAN_TILE": env_bool(
        "VLLM_TPU_QSA_PREFILL_UNION_LEAN_TILE", default=False
    ),
    "VLLM_TPU_QSA_PREFILL_UNION_LISTED": env_str(
        "VLLM_TPU_QSA_PREFILL_UNION_LISTED", ""
    ),
    "VLLM_TPU_QSA_PREFILL_UNION_MASK_VIEW": env_bool(
        "VLLM_TPU_QSA_PREFILL_UNION_MASK_VIEW"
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
    "VLLM_TPU_QSA_PREFILL_UNION_TOKEN_PACKED": env_bool(
        "VLLM_TPU_QSA_PREFILL_UNION_TOKEN_PACKED", False
    ),
    "VLLM_TPU_QSA_PREFILL_UNION_VGUARD_LEAN": env_bool(
        "VLLM_TPU_QSA_PREFILL_UNION_VGUARD_LEAN"
    ),
    "VLLM_TPU_QSA_PREFILL_UNION_WALK": env_nonnegative_int(
        "VLLM_TPU_QSA_PREFILL_UNION_WALK", 0
    ),
    "VLLM_TPU_QSA_PREFILL_UNION_WALK_RING": lambda: int(
        env_with_choices("VLLM_TPU_QSA_PREFILL_UNION_WALK_RING", "0", ["0", "3", "4"])()
        or "0"
    ),
    "VLLM_TPU_QSA_PREFILL_VPU": env_str("VLLM_TPU_QSA_PREFILL_VPU", ""),
    "VLLM_TPU_QSA_PREFIX_SLICE": env_bool("VLLM_TPU_QSA_PREFIX_SLICE", default=False),
    "VLLM_TPU_QSA_QCHAIN": env_bool("VLLM_TPU_QSA_QCHAIN", default=False),
    "VLLM_TPU_QSA_QCHAIN_EDITS": env_str("VLLM_TPU_QSA_QCHAIN_EDITS", "1234"),
    "VLLM_TPU_QSA_RING_DMA_BATCH": env_nonnegative_int(
        "VLLM_TPU_QSA_RING_DMA_BATCH", 0
    ),
    "VLLM_TPU_QSA_RING_SELECT": env_bool("VLLM_TPU_QSA_RING_SELECT", default=False),
    "VLLM_TPU_QSA_SHARED_RANK_OPERANDS": env_bool(
        "VLLM_TPU_QSA_SHARED_RANK_OPERANDS", default=False
    ),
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
    "VLLM_TPU_QWEN4_FUSED_PREP_CHECK": lambda: (
        os.getenv(  # experimental-env-read: served reference flags  # noqa: E501
            "VLLM_TPU_QWEN4_FUSED_PREP_CHECK", ""
        )
    ),
    "VLLM_TPU_RPA_SCHEDULE_HBM": env_bool("VLLM_TPU_RPA_SCHEDULE_HBM"),
    "VLLM_TPU_RPA_SCHEDULE_HBM_O1S": env_bool("VLLM_TPU_RPA_SCHEDULE_HBM_O1S"),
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
    "VLLM_TPU_TARGET_EMBED_REPL": env_bool("VLLM_TPU_TARGET_EMBED_REPL", default=False),
    "VLLM_TPU_TOKEN_PADDING_REUSE": env_bool("VLLM_TPU_TOKEN_PADDING_REUSE"),
    "VLLM_TPU_TP_ONESHOT_AR_MAX_ROWS": env_nonnegative_int(
        "VLLM_TPU_TP_ONESHOT_AR_MAX_ROWS", 0
    ),
    "VLLM_TPU_LAND_PACE": env_str("VLLM_TPU_LAND_PACE", ""),
    "VLLM_TPU_VERIFY_ASYNC": env_bool("VLLM_TPU_VERIFY_ASYNC", default=False),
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
    "VLLM_TPU_MK_L47_SINK_OFF": env_bool("VLLM_TPU_MK_L47_SINK_OFF", default=False),
    "FUSED_MOE_DECODE_COMPACT_SMALL_ROWS": env_nonnegative_int(
        "FUSED_MOE_DECODE_COMPACT_SMALL_ROWS", 0
    ),
    "QWEN4_EXP_MOE_FP4": env_bool("QWEN4_EXP_MOE_FP4"),
    "QWEN4_EXP_MOE_FP4_BLOCK": env_int("QWEN4_EXP_MOE_FP4_BLOCK", 128),
    "QWEN4_EXP_PACK_COMPRESSED_K_128": env_bool("QWEN4_EXP_PACK_COMPRESSED_K_128"),
    "TPU_MOE_NONEP_FP4_W4A8": env_bool("TPU_MOE_NONEP_FP4_W4A8"),
    "TPU_MOE_ROUTER_TOPK": env_with_choices(
        "TPU_MOE_ROUTER_TOPK", "rowmax", ["sort", "rowmax"]
    ),
    "TPU_STREAMIDX_SC2_OVERLAP": env_bool("TPU_STREAMIDX_SC2_OVERLAP", default=False),
    "VLLM_TPU_LMH_FP8_DRAFT": env_bool("VLLM_TPU_LMH_FP8_DRAFT", default=False),
    "VLLM_TPU_LMH_FUSED_TOP_TOKENS": env_bool(
        "VLLM_TPU_LMH_FUSED_TOP_TOKENS", default=False
    ),
    "VLLM_TPU_MTP_LOAD_FP8": env_bool("VLLM_TPU_MTP_LOAD_FP8", default=False),
    "VLLM_TPU_FP8_LINEAR_FAST_QUANT": env_bool(
        "VLLM_TPU_FP8_LINEAR_FAST_QUANT", default=False
    ),
    "VLLM_TPU_FP8_LINEAR_PREFILL_HIGH_PREC": env_bool(
        "VLLM_TPU_FP8_LINEAR_PREFILL_HIGH_PREC", default=False
    ),
    "VLLM_TPU_GDN_PACK_KB3_DMA": env_bool("VLLM_TPU_GDN_PACK_KB3_DMA", default=False),
    "VLLM_TPU_GDN_SCATTER_FREE_META": env_bool(
        "VLLM_TPU_GDN_SCATTER_FREE_META", default=False
    ),
    "VLLM_TPU_HC_DECODE_PREFER_FUSED": env_bool(
        "VLLM_TPU_HC_DECODE_PREFER_FUSED", default=False
    ),
    "VLLM_TPU_PLE_WINDOW_WRITE": env_bool("VLLM_TPU_PLE_WINDOW_WRITE", default=False),
    "VLLM_TPU_PREFILL_GDN_SHARED_LOAD_FP8": env_bool(
        "VLLM_TPU_PREFILL_GDN_SHARED_LOAD_FP8", default=False
    ),
    "VLLM_TPU_QSA_LOAD_FP8": env_bool("VLLM_TPU_QSA_LOAD_FP8", default=False),
    "VLLM_TPU_QSA_MAIN_SORTFREE_COMPACT": env_bool(
        "VLLM_TPU_QSA_MAIN_SORTFREE_COMPACT", default=False
    ),
    "VLLM_TPU_QSA_PREFILL_INDEXER_BF16_REDUCE": env_bool(
        "VLLM_TPU_QSA_PREFILL_INDEXER_BF16_REDUCE", default=False
    ),
    "VLLM_TPU_QSA_PREFILL_INDEXER_DMA_OPTS": env_bool(
        "VLLM_TPU_QSA_PREFILL_INDEXER_DMA_OPTS", default=False
    ),
    "VLLM_TPU_QSA_PREFILL_INDEXER_SHORT_BQ": env_nonnegative_int(
        "VLLM_TPU_QSA_PREFILL_INDEXER_SHORT_BQ", 0
    ),
    "VLLM_TPU_QSA_PREFILL_UNION_DOT16": env_bool(
        "VLLM_TPU_QSA_PREFILL_UNION_DOT16", default=False
    ),
    "VLLM_TPU_QSA_PREFILL_UNION_VGUARD_NONE": env_bool(
        "VLLM_TPU_QSA_PREFILL_UNION_VGUARD_NONE", default=False
    ),
    "VLLM_TPU_QSA_PREFILL_UNION_WALK_PIPE": env_nonnegative_int(
        "VLLM_TPU_QSA_PREFILL_UNION_WALK_PIPE", 0
    ),
    "VLLM_TPU_QSA_SC_GATHER_VMEM_FIT": env_bool(
        "VLLM_TPU_QSA_SC_GATHER_VMEM_FIT", default=False
    ),
    "VLLM_TPU_QSA_SCATTER_FREE_META": env_bool(
        "VLLM_TPU_QSA_SCATTER_FREE_META", default=False
    ),
    "VLLM_TPU_QSA_TOKEN_SHARD_IQ_SLICE": env_bool(
        "VLLM_TPU_QSA_TOKEN_SHARD_IQ_SLICE", default=False
    ),
    "VLLM_TPU_QSA_UNION_LOCAL_TAKE": env_bool(
        "VLLM_TPU_QSA_UNION_LOCAL_TAKE", default=False
    ),
    "VLLM_TPU_ROUTER_TOPK_FAST": env_bool("VLLM_TPU_ROUTER_TOPK_FAST", default=False),
    "FUSED_MOE_DECODE_KERNEL_ROUTED_PIPELINE": env_bool(
        "FUSED_MOE_DECODE_KERNEL_ROUTED_PIPELINE", default=False
    ),
    "FUSED_MOE_DECODE_WEIGHT_RING_BUFFERS": env_nonnegative_int(
        "FUSED_MOE_DECODE_WEIGHT_RING_BUFFERS", 0
    ),
    "FUSED_MOE_DECODE_FAST_BLOCK_TABLE": env_bool(
        "FUSED_MOE_DECODE_FAST_BLOCK_TABLE", default=False
    ),
    "FUSED_MOE_DECODE_ROUTED_TILE_ROWS": env_nonnegative_int(
        "FUSED_MOE_DECODE_ROUTED_TILE_ROWS", 0
    ),
    "FUSED_MOE_DECODE_FP8_PACKED_GATHER": env_bool(
        "FUSED_MOE_DECODE_FP8_PACKED_GATHER", default=False
    ),
    "FUSED_MOE_DECODE_COMPACT_PREQUANT": env_bool(
        "FUSED_MOE_DECODE_COMPACT_PREQUANT", default=False
    ),
    "VLLM_TPU_QSA_DCP_FUSED_GLOBAL_SORT": env_bool(
        "VLLM_TPU_QSA_DCP_FUSED_GLOBAL_SORT", default=False
    ),
    "VLLM_TPU_QSA_DCP_MERGE_TC_THRESHOLD": env_bool(
        "VLLM_TPU_QSA_DCP_MERGE_TC_THRESHOLD", default=False
    ),
    "VLLM_TPU_PREFILL_2048_FAST": env_bool("VLLM_TPU_PREFILL_2048_FAST", default=False),
    "VLLM_TPU_GDN_PAIR_VMEM_SAFE": env_bool(
        "VLLM_TPU_GDN_PAIR_VMEM_SAFE", default=False
    ),
    "VLLM_TPU_GDN_PREFILL_VHEAD_TILE": env_nonnegative_int(
        "VLLM_TPU_GDN_PREFILL_VHEAD_TILE", 0
    ),
    "VLLM_TPU_GDN_META_NO_REPEAT": env_bool(
        "VLLM_TPU_GDN_META_NO_REPEAT", default=False
    ),
    "VLLM_TPU_HC_RESPECT_CONFIG_TILE": env_bool(
        "VLLM_TPU_HC_RESPECT_CONFIG_TILE", default=False
    ),
    "TPU_MOE_NONEP_SORTED_COUNTS": env_bool(
        "TPU_MOE_NONEP_SORTED_COUNTS", default=False
    ),
    "TPU_MOE_NONEP_COMPACT_PREFILL": env_bool(
        "TPU_MOE_NONEP_COMPACT_PREFILL", default=False
    ),
    "VLLM_TPU_QSA_PREFILL_PAGE_ALIGN_QB": env_bool(
        "VLLM_TPU_QSA_PREFILL_PAGE_ALIGN_QB", default=False
    ),
    "VLLM_TPU_QSA_PREFILL_INDEXER_AUTO_KEY_LANES": env_bool(
        "VLLM_TPU_QSA_PREFILL_INDEXER_AUTO_KEY_LANES", default=False
    ),
    "VLLM_TPU_QSA_PREFILL_INDEXER_STRIDED_128": env_bool(
        "VLLM_TPU_QSA_PREFILL_INDEXER_STRIDED_128", default=False
    ),
    "VLLM_TPU_MTP_PURE_W8A8_DECODE": env_bool(
        "VLLM_TPU_MTP_PURE_W8A8_DECODE", default=False
    ),
    "FUSED_MOE_DECODE_FP8_PACKED_SCALES": env_bool(
        "FUSED_MOE_DECODE_FP8_PACKED_SCALES", default=False
    ),
    "VLLM_TPU_MK_HC_MIXER_FUSED": env_bool("VLLM_TPU_MK_HC_MIXER_FUSED", default=False),
    "TPU_MOE_NONEP_FAST_FP8_PACK": env_bool(
        "TPU_MOE_NONEP_FAST_FP8_PACK", default=False
    ),
    "VLLM_TPU_MTP_FUSED_INPUT_FP8": env_bool(
        "VLLM_TPU_MTP_FUSED_INPUT_FP8", default=False
    ),
    "VLLM_TPU_PLE_WINDOW_RING": env_bool("VLLM_TPU_PLE_WINDOW_RING", default=False),
    "VLLM_TPU_HC_CMP_BLOCK_DMA": env_bool("VLLM_TPU_HC_CMP_BLOCK_DMA", default=False),
    "FUSED_MOE_DECODE_RING10_FIT": env_bool(
        "FUSED_MOE_DECODE_RING10_FIT", default=False
    ),
    "VLLM_TPU_QSA_UNION_BURST_ZERO": env_bool(
        "VLLM_TPU_QSA_UNION_BURST_ZERO", default=False
    ),
    "VLLM_TPU_GDN_LOG_TILE8_G1": env_bool("VLLM_TPU_GDN_LOG_TILE8_G1", default=False),
    "VLLM_TPU_DECODE_TP_AR_VMEM": env_bool("VLLM_TPU_DECODE_TP_AR_VMEM", default=False),
    "VLLM_TPU_PLE_SPEC_RING_FOLD": env_bool(
        "VLLM_TPU_PLE_SPEC_RING_FOLD", default=False
    ),
    "VLLM_TPU_MTP_DRAFT_FAST_QSA": env_bool(
        "VLLM_TPU_MTP_DRAFT_FAST_QSA", default=False
    ),
    "VLLM_TPU_QSA_UNION_FAST_ISSUE": env_bool(
        "VLLM_TPU_QSA_UNION_FAST_ISSUE", default=False
    ),
    "VLLM_TPU_HC_CMP_SINGLE_PASS_VREG": env_bool(
        "VLLM_TPU_HC_CMP_SINGLE_PASS_VREG", default=False
    ),
    "VLLM_TPU_GDN_G1_FAST_VMEM": env_bool("VLLM_TPU_GDN_G1_FAST_VMEM", default=False),
    "VLLM_TPU_GDN_SKIP_EMPTY_PER_SEQ": env_bool(
        "VLLM_TPU_GDN_SKIP_EMPTY_PER_SEQ", default=False
    ),
    "VLLM_TPU_QSA_DCP_FAST_VMEM": env_bool("VLLM_TPU_QSA_DCP_FAST_VMEM", default=False),
    "VLLM_TPU_QSA_DRAFT_FUSED_DIRECT": env_bool(
        "VLLM_TPU_QSA_DRAFT_FUSED_DIRECT", default=False
    ),
    "VLLM_TPU_MTP_DRAFT_NO_PREPICK": env_bool(
        "VLLM_TPU_MTP_DRAFT_NO_PREPICK", default=False
    ),
    "VLLM_TPU_QSA_FAST_DCP_STEP": env_bool("VLLM_TPU_QSA_FAST_DCP_STEP", default=False),
    "VLLM_TPU_PLE_FAST_DMA_PREFETCH": env_bool(
        "VLLM_TPU_PLE_FAST_DMA_PREFETCH", default=False
    ),
    "VLLM_TPU_MK_SCATTER_BF16_TRIM": env_bool(
        "VLLM_TPU_MK_SCATTER_BF16_TRIM", default=False
    ),
    "VLLM_TPU_MK_WHOLESTEP_BS4_FAST": env_bool(
        "VLLM_TPU_MK_WHOLESTEP_BS4_FAST", default=False
    ),
    "VLLM_TPU_MTP_FAST_STEP": env_bool("VLLM_TPU_MTP_FAST_STEP", default=False),
    "VLLM_TPU_C128_FAST_COLLECTIVES": env_bool(
        "VLLM_TPU_C128_FAST_COLLECTIVES", default=False
    ),
    "VLLM_TPU_MK_WHOLESTEP_ROW52_FAST": env_bool(
        "VLLM_TPU_MK_WHOLESTEP_ROW52_FAST", default=False
    ),
    "VLLM_TPU_C128_STEADY_STEP": env_bool("VLLM_TPU_C128_STEADY_STEP", default=False),
    "VLLM_TPU_MK_WHOLESTEP_ROW52B_FAST": env_bool(
        "VLLM_TPU_MK_WHOLESTEP_ROW52B_FAST", default=False
    ),
    "VLLM_TPU_MK_ROW52_MOE": env_bool("VLLM_TPU_MK_ROW52_MOE", default=False),
    "VLLM_TPU_MK_ROW52_WRITE_ALL": env_bool(
        "VLLM_TPU_MK_ROW52_WRITE_ALL", default=False
    ),
    "VLLM_TPU_MK_ROW52_UNION_ATTN": env_bool(
        "VLLM_TPU_MK_ROW52_UNION_ATTN", default=False
    ),
    "VLLM_TPU_MK_ROW52_HC_SEG_SCATTER": env_bool(
        "VLLM_TPU_MK_ROW52_HC_SEG_SCATTER", default=False
    ),
    "VLLM_TPU_MK_WHOLESTEP_ROW53_FAST": env_bool(
        "VLLM_TPU_MK_WHOLESTEP_ROW53_FAST", default=False
    ),
    "VLLM_TPU_MK_ROW53_BATCHED8": env_bool("VLLM_TPU_MK_ROW53_BATCHED8", default=False),
    "VLLM_TPU_MK_WHOLESTEP_ROW54_FAST": env_bool(
        "VLLM_TPU_MK_WHOLESTEP_ROW54_FAST", default=False
    ),
    "VLLM_TPU_C128_ROW53_FAST": env_bool("VLLM_TPU_C128_ROW53_FAST", default=False),
    "VLLM_TPU_MK_WHOLESTEP_B96_FAST": env_bool(
        "VLLM_TPU_MK_WHOLESTEP_B96_FAST", default=False
    ),
    "VLLM_TPU_B128_HC_DECODE_SAFE": env_bool(
        "VLLM_TPU_B128_HC_DECODE_SAFE", default=False
    ),
}


def raw_env(env_name: str) -> str | None:
    """Raw environment value (or None when unset) for diagnostic bind lines."""
    return os.environ.get(env_name)  # experimental-env-read: served reference flags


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


def ensure_default_kv_group_size_rule(default: str = "gcd") -> None:
    """Set TPU_KV_CACHE_GROUP_SIZE_RULE when unset, honoring explicit values."""
    os.environ.setdefault(  # experimental-env-read: Qwen4Exp PP needs GCD grouping
        "TPU_KV_CACHE_GROUP_SIZE_RULE", default
    )


def __dir__() -> list[str]:
    return list(environment_variables)
