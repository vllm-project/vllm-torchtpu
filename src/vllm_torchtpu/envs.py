# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the tpu-inference project

import functools
import math
import os
import sys
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    TPU_DEEPSEEK_V41_CED: bool = False
    TPU_DEEPSEEK_V41_CED_IDENTITY_REPLAY: bool = True
    TPU_DEEPSEEK_V41_CED_FUSED_DECODE_MAX_TOKENS: int = 64
    TPU_DEEPSEEK_V41_CED_FUSED_TARGET_HEAD: bool = True
    TPU_DEEPSEEK_V41_CED_FUSED_TARGET_HEAD_MAX_BUSY_RANKS: int = 3
    TPU_DEEPSEEK_V41_FUSED_DRAFT_CONTEXT_KV: bool = True
    TPU_DEEPSEEK_V41_ENGRAM_FUSED_HASH: bool = True
    TPU_DEEPSEEK_V41_ENGRAM_MASKS_IN_HASH: bool = True
    TPU_DEEPSEEK_V41_ENGRAM_INT32_SLOT_WRITE: bool = True
    TPU_DEEPSEEK_V41_ENGRAM_TILE_SCATTER: bool = True
    TPU_DEEPSEEK_V41_ENGRAM_FUSED_PREP: bool = True
    TPU_DEEPSEEK_V41_ENGRAM_PREP_EMBEDS: bool = True
    TPU_DEEPSEEK_V41_ENGRAM_PREP_KERNEL: bool = True
    TPU_DEEPSEEK_V41_ENGRAM_PALLAS_GATE: bool = True
    TPU_DEEPSEEK_V41_ENGRAM_ROWS_KERNEL: bool = True
    TPU_DEEPSEEK_V41_ENGRAM_HBM_ROWS_KERNEL: bool = True
    TPU_DEEPSEEK_V41_ENGRAM_HBM_DECODE_KERNEL: bool = True
    TPU_DEEPSEEK_V41_DMA_ROPE_GATHER: bool = True
    TPU_DEEPSEEK_V41_EMBED_ROW_DMA: bool = True
    TPU_DEEPSEEK_V41_IMPL: str = "v2"
    TPU_DEEPSEEK_V41_ENGRAM_CPU_OFFLOAD: bool = False
    TPU_DEEPSEEK_V41_ENGRAM_HBM: str = "auto"
    TPU_DEEPSEEK_V41_ENGRAM_COLUMN_PARALLEL: bool = False
    TPU_DEEPSEEK_V41_OPROJ_CHIP_SPLIT: bool = False
    TPU_DEEPSEEK_V41_QB_CHIP_SPLIT: bool = False
    TPU_DEEPSEEK_V41_DECODE_FUSION: str = "auto"
    TPU_DEEPSEEK_V41_INDEXER_ISSUE_DEPTH: int | None = 8
    TPU_DEEPSEEK_V41_INDEXER_FUSED_PUBLICATION: bool = True
    TPU_DEEPSEEK_V41_INDEXER_LIVE_KEY_PAGES: bool = True
    TPU_DEEPSEEK_V41_REUSE_WINDOW_STARTS: bool = True
    TPU_DEEPSEEK_V41_MHC_RESIDENT_GATES: bool = True
    TPU_DEEPSEEK_V41_MHC_EARLY_PREP: bool = True
    TPU_DEEPSEEK_V41_MHC_FUSED_GATES: bool = True
    TPU_DEEPSEEK_V41_MHC_SHIFTED_T16: bool = True
    TPU_DEEPSEEK_V41_DSPARK_PALLAS_LOGITS: bool = True
    TPU_DEEPSEEK_V41_PALLAS_LOGITS: bool = True
    TPU_DEEPSEEK_V41_VOCAB_PARALLEL_HEADS: bool = False
    TPU_DEEPSEEK_V41_VOCAB_PARALLEL_FP8: bool = False
    TPU_DEEPSEEK_V41_BLOCKED_ROPE_GATHER: bool = True
    TPU_DEEPSEEK_V41_QB_ROPE_EXACT_ROWS: bool = True
    TPU_DEEPSEEK_V41_CSA2_DEEP_GATHER: bool = True
    TPU_K3_SP_PREFILL: bool = False
    TPU_INCREMENTAL_BLOCK_TABLE_UPLOAD: bool = True
    TPU_ONEHOT_TABLE_LOOKUP: bool = True
    TPU_INLINE_DEDUPLICATED_CALLS: bool = True
    TPU_SORT_ON_SPARSECORE: bool = True
    TPU_ASYNC_ALL_TO_ALL: bool = True
    TPU_SPARSECORE_RESIDENT_CODE: bool = True
    TPU_VERIFY_INCREMENTAL_BLOCK_TABLE: bool = False
    TPU_ROPE_PAIRED_ROWS: bool = True
    TPU_BLOCK_TABLE_DELTA_BUCKETS: bool = True
    TPU_FUSED_SPEC_NEXT_INPUTS: bool = True
    TPU_DSPARK_DRAFT_MOE_TUNING: bool = True
    LIBTPU_INIT_ARGS: str = ""
    JAX_PLATFORMS: str = ""
    TPU_ACCELERATOR_TYPE: str | None = None
    TPU_NAME: str | None = None
    TPU_WORKER_ID: str | None = None
    TPU_MULTIHOST_BACKEND: str = ""
    VLLM_XLA_CHECK_RECOMPILATION: bool = False
    PYTHON_TRACER_LEVEL: int = 1
    HOST_TRACER_LEVEL: int = 2
    DEVICE_TRACER_LEVEL: int = 1
    TPU_TRACE_MODE: str = "TRACE_COMPUTE"
    TPU_NUM_SPARSE_CORES_TO_TRACE: int = 1
    TPU_NUM_SPARSE_CORE_TILES_TO_TRACE: int = 1
    RAY_USAGE_STATS_ENABLED: str = "0"
    VLLM_USE_RAY_COMPILED_DAG_CHANNEL_TYPE: str = "shm"
    ENABLE_QUANTIZED_MATMUL_KERNEL: bool = False
    REQUANTIZE_BLOCK_SIZE: int | None = None
    REQUANTIZE_WEIGHT_DTYPE: str = "float8_e4m3fn"
    MOE_REQUANTIZE_WEIGHT_DTYPE: str = "float8_e4m3fn"
    MOE_REQUANTIZE_BLOCK_SIZE: int | None = None
    TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL: bool | None = None
    TPU_USE_RAIDEN_KV_CACHE_MANAGER: bool = False
    TPU_RAIDEN_QWEN35_ADMISSION: bool = False
    TPU_RAIDEN_KIMIK3_ADMISSION: bool = False
    TPU_RAIDEN_GLM_ADMISSION: bool = False
    TPU_RAIDEN_DSV4_ADMISSION: bool = False
    TPU_KV_RESHARD_TRANSPORT: str = "zmq"
    TPU_RAIDEN_CONTROLLER_ADDRESS: str = ""
    TPU_RAIDEN_JOB_NAME: str = ""
    TPU_RAIDEN_ENGINE_ID: str = "0"
    TPU_RAIDEN_TRANSFER_PARALLELISM: int = 8
    TPU_RAIDEN_DST_SHARDS: int | None = None
    TPU_RAIDEN_POOL_TAGS_PER_LAYER: bool = False
    TPU_RAIDEN_MAX_TRANSFER_TOKENS: int | None = None
    TPU_RAIDEN_RESHARD_IMPL: str = "controller"
    TPU_RAIDEN_ADVERTISE_HOST: str = ""
    TPU_RAIDEN_RESHARD_PORT_BASE: int = 27000
    TPU_RAIDEN_STORE_DISPATCH_PORT_BASE: int = 27100
    TPU_RAIDEN_PREFIX_AWARE_LOAD: bool = False
    USE_MOE_SPARSE_CORE: bool = True
    ONEHOT_MOE_PERMUTE_THRESHOLD: int | None = None
    TPU_MOE_OWNER_OUTPUT_MODE: str = "off"
    TPU_MOE_DENSE_EXPERT_THRESHOLD: int = 0
    RAGGED_GATHER_REDUCE_VERSION: str = "v2"
    USE_PHASED_PROFILER: bool = False
    TPU_GREEDY_HEAD_BACKEND: str = "auto"
    TPU_KERNEL_ITER_MODE: bool = False
    TPU_KERNEL_RELOAD_MODULES: str = ""
    DP_SCHED_ENABLED: bool = False
    MLA_XPOSE_N_TILE_SIZE: int = 160
    MIXED_Q_SPLIT: int | None = None
    MIXED_NUM_QUERIES_PER_BLOCK: int | None = None
    MIXED_NUM_KV_PAGES_PER_BLOCK: int | None = None
    TPU_MLA_MASKED_DENSE_ENABLED: bool = False
    TPU_MLA_MASKED_DENSE_ANALYTIC_MAX_KV_LEN: int | None = None
    TPU_MLA_MASKED_DENSE_MAX_KV_LEN: int | None = None
    VLLM_TPU_MOST_MODEL_LEN: int | None = None
    TPU_GDN_CONV_QK_PAIR_LAYOUT: bool = False
    TPU_MOE_SKIP_PADDED_TOKENS: bool = False
    TPU_MOE_HIERARCHICAL_EP: bool = False
    TPU_MOE_ROUTER_TOPK: str = "rowmax"
    USE_MOE_FUSED_EP_KERNEL: bool = False
    MOE_FUSED_EP_KERNEL_IMPL: str | None = None
    MOE_FUSED_EP_ENABLE_W4A8: bool = False
    MOE_FUSED_EP_KERNEL_MIN_TOKENS: int = 1024
    MOE_FUSED_EP_PREPROCESS_BACKEND: str = "native"
    MOE_FUSED_EP_V2_SHARDED_PLAN: bool = False
    MOE_FUSED_EP_V2_PLAN_KERNEL: bool = False
    MOE_FUSED_EP_V2_HEIGHT_RUNGS_OVERRIDE: int = 0
    TPU_MOE_EPLB_DYNAMIC: bool = False
    TPU_MOE_EPLB_MODE: str = "decode_only"
    TPU_MOE_EPLB_WINDOW_STEPS: int = 16
    TPU_MOE_EPLB_MIN_GAIN: float = 0.005
    TPU_MOE_EPLB_MOVER_STEP_BUDGET_MB: int = 256
    MOE_FUSED_EP_PUSH_SC_PREPUSH: int = 2
    MOE_FUSED_EP_PUSH_TC_EXCHANGE: bool = False
    MOE_FUSED_EP_PUSH_TAIL_BARRIER: bool = False
    MOE_FUSED_EP_PUSH_ONEHOT_SLOTS: bool = True
    MOE_FUSED_EP_PUSH_HBM_STAGING: bool = True
    MOE_FUSED_EP_PUSH_DISPATCH_AHEAD: int = 25
    MOE_FUSED_EP_PUSH_MATMUL_SCALE_REPEAT: bool = True
    MOE_FUSED_EP_PUSH_EXCHANGE_ROW_GATHER: bool = True
    MOE_FUSED_EP_PUSH_BF16_SORT_COUNTS: bool = True
    MOE_FUSED_EP_PUSH_SLIM_PREPUSH_BARRIER: bool = True
    MOE_FUSED_EP_PUSH_FUSED_DISPATCH_META: bool = True
    MOE_FUSED_EP_PUSH_TABLE_KERNEL: bool = True
    MOE_FUSED_EP_PUSH_EXCHANGE_TABLES: bool = True
    MOE_FUSED_EP_PUSH_KERNEL_PLAN_TABLES: bool = True
    MOE_FUSED_EP_PUSH_SHARED_EXPERT: bool = True
    MOE_FUSED_EP_PUSH_SHARED_ADD: bool = True
    MOE_FUSED_EP_PUSH_LIGHT_PREPUSH: int = 2
    MOE_FUSED_EP_PUSH_SINGLE_BARRIER: bool = True
    MOE_FUSED_EP_PUSH_SPLIT_EXCHANGE: bool = True
    MOE_FUSED_EP_PUSH_SHARED_CHIP_SPLIT: bool = False
    MOE_FUSED_EP_PUSH_EARLY_SCALE_SCATTER: int = 2
    MOE_FUSED_EP_PUSH_ONEHOT_SCALE_SLAB: bool = True
    MOE_FUSED_EP_PUSH_PAIR_KERNEL: bool = True
    MOE_FUSED_EP_PUSH_WIDE_PAIR_KERNEL: bool = True
    MOE_FUSED_EP_PUSH_DECODE_COMBINE: bool = True
    MOE_FUSED_EP_PUSH_FUSED_PAIR_TABLES: bool = True
    MOE_FUSED_EP_PUSH_EXCHANGE_DONE_IN_SHARED: bool = True
    MOE_FUSED_EP_PUSH_OWN_ROWS_DIRECT: bool = True
    MOE_FUSED_EP_PUSH_ROWQUANT_KERNEL: bool = True
    MOE_FUSED_EP_PUSH_SHARED_PREQUANT: bool = True
    MOE_FUSED_EP_PUSH_PREFILL_LADDER: bool = True
    MOE_FUSED_EP_PUSH_SHARED_DOWN_IN_KERNEL: bool = True
    MOE_FUSED_EP_PUSH_COPY_SPLIT_ROWS: int = 64
    MOE_FUSED_EP_PUSH_COPY_SPLIT_SELF: bool = True
    MOE_FUSED_EP_PUSH_LARGE_COPY_CHOICE: bool = True
    TPU_EXPERT_PLACEMENT: str = ""
    TPU_LATENT_PROJ_INTRA_CHIP_TP: bool = False
    TPU_TOKEN_BUCKET_EXTRA: list[int] = []
    TPU_PP_DYNAMIC_CHUNKS: bool = True
    TPU_PP_CHUNK_SLACK: float = 0.1
    TPU_ROPE_CACHE_TRUNCATE: bool = False
    TPU_ROPE_CACHE_ROW_MAJOR: bool = False
    TPU_MOE_HASH_TABLE_ROW_MAJOR: bool = False
    TPU_PARALLEL_PRECOMPILE: bool = False
    TPU_RECLAIM_COMPILE_MEMORY: bool = False
    TPU_STREAMIDX_CHUNK_TOKENS: int | None = None
    TPU_SPARSE_MLA_DCP_FUSED_Q_GATHER: bool = True
    TPU_MOE_COLLECTION_CHUNK_SIZE: int = 0
    TPU_PCP_TOPOLOGY_AWARE_MESH: bool = True
    USE_RPA_PIPELINED_DMA_STAGING: bool = False
    USE_PIPELINED_DMA_STAGING: bool = False
    VLLM_TPU_BLOCK_MAJOR_KV: bool = False
    TPU_EVICT_WEIGHTS_PAGE_CACHE: bool = False
    TPU_SPARSE_MLA_NOPE_LAYOUT: str = "sparsecore"
    TPU_SPARSE_MLA_ROPE_LAYOUT: str = "sparsecore"
    TPU_KV_TRANSFER_PORT: str = "9100"
    TPU_SIDE_CHANNEL_PORT: str = "9600"
    TPU_NODE_ID: int = 0
    TPU_KV_TRANSFER_CHANNEL_NUMBER: int = 0
    TPU_KV_COORD_EXECUTOR_MAX_WORKERS: int = 0
    TPU_KV_CHANNEL_EXECUTOR_MAX_WORKERS: int = 0
    TPU_KV_STAGE_WAITER_POOL_SIZE: int = 0
    TPU_P2P_WAIT_PULL_TIMEOUT: int = 120
    TPU_RAIDEN_STAGE3_STATUS_PROBE_S: float = 1.0
    TPU_RAIDEN_STAGE3_DEFERRED_SUBMIT: bool = True
    TPU_RAIDEN_STAGE3_REGISTRATION_WAIT_S: float = 30.0
    TPU_RAIDEN_TEST_REGISTRATION_DELAY_S: float = 0.0
    TPU_KV_STAGE_WAIT_TIMEOUT_SECS: float = 30.0
    TPU_KV_SHM_POOL_GB: float = 128.0
    TPU_KV_TRANSFER_NAMESPACE: str = ""
    TPU_IPC_SOCKET_DIR: str = "/tmp"
    TPU_KV_WARMUP_ENABLED: bool = True
    TPU_KV_LATENCY_LOG_INTERVAL: float = 30.0
    TPU_KV_PIN_SHM: bool = False
    TPU_USE_RAIDEN_CONNECTOR: bool = False
    TPU_RAIDEN_TRANSFER_NUM_SLOTS: int = 0
    TPU_RAIDEN_POOL_STAGING_LEASES: int = 8
    TPU_RAIDEN_INLINE_LOAD: bool = False
    QUANTIZE_ON_LOAD_PREFIXES: list[str] = []
    KDA_MANUAL_STATE_DMA: bool | None = None
    KDA_MANUAL_H0_DMA: bool | None = None
    KDA_MANUAL_HT_DMA: bool | None = None
    KDA_OVERLAP_H0_DMA: bool = True
    KDA_OVERLAP_HT_DMA: bool = True
    KDA_PACK_HEAD_INV: bool = True
    KDA_PACKED_METADATA: bool = True
    KDA_FWD_MB: int | None = None
    TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT: str = ""
    SC_ALLREDUCE_ALLGATHER_OFFLOAD_MIN_BYTES: int | None = None
    SPEC_WARMUP: bool = True
    RAIDEN_DISABLE_SINGLETON_WORKER: bool = True
    RAIDEN_SHM_KEY: str = ""
    VLLM_TPU_OFFLOAD_WAIT_TIMEOUT_S: float = 30.0
    VLLM_TPU_OFFLOAD_SAVE_RETRIES: int = 1
    VLLM_TORCHTPU_IPC_KEY: str = ""
    TPU_SHARDED_LOAD_SYNC_EVERY: int = 512
    VLLM_TPU_MXFP4_DEVICE_DEQUANT: bool = True
    VLLM_TPU_DEBUG_PCP_LAYOUT: bool = False
    TPU_LOCAL_RANK_OFFSET: int = 0
    DEBUG_TPU_LOCAL_RANK_OFFSET: int = 0
    TORCH_TPU_BASE_PORT: int = 8070
    TORCH_TPU_MP_RENDEZVOUS_PORT: int | None = None
    VLLM_TPU_FAST_TOKEN_SUBSTITUTION: bool = False
    VLLM_TPU_SEGMENT_TOKENIZE: bool = False
    VLLM_TPU_SEGMENT_TOKENIZE_CACHE_TOKENS: int = 33554432
    VLLM_TPU_SEGMENT_TOKENIZE_PREFIX_PROMPTS: int = 0
    VLLM_TPU_DELTA_PROMPT_IDS: bool = False
    VLLM_TPU_DETOK_PRIME_SUFFIX: bool = False
    VLLM_TPU_RENDERER_NUM_WORKERS: int = 0
    VLLM_TPU_TRIM_RESUMED_TOKEN_IDS: bool = False
    VLLM_TPU_FUSED_DRAFT_LOOP: bool = False
    VLLM_TPU_SPLIT_DIRECT_CALL: bool = False
    VLLM_TPU_MODULE_DIRECT_CALL: bool = False
    VLLM_TPU_STAGE_FAST_CALL: bool = False
    VLLM_TPU_FREEZE_ENV_READS: bool = True
    VLLM_TPU_WORKER_GIL_SWITCH_INTERVAL_US: int = 200
    MM_ENCODER_FRAME_CHUNK_PATCH_SIZE: int = 0
    TPU_GC_POLICY: str = "freeze"
    TPU_GC_COLLECT_EVERY: int = 500
    TPU_GC_TRACE: bool = False
    VLLM_TPU_SRPT_MAX_CONSECUTIVE_HOLDS: int = 8
    VLLM_TPU_SRPT_LOAD_BUDGET: bool = True
    VLLM_TPU_SRPT_PACE_TOKENS: int = 8192
    VLLM_TPU_SRPT_PACE_MIN_LOAD: float = 10.0
    VLLM_TPU_SRPT_PACE_JOIN: bool = True
    VLLM_TPU_DP_PROMPT_BACKLOG: bool = False
    VLLM_TPU_DP_PROMPT_BACKLOG_MARGIN: float = 1.0
    VLLM_TPU_DP_PREFIX_AFFINITY: bool = False
    VLLM_TPU_DP_PREFIX_AFFINITY_CHUNK_TOKENS: int = 4096
    VLLM_TPU_DP_PREFIX_AFFINITY_LOAD_MARGIN: int = 8
    VLLM_TPU_DP_PREFIX_AFFINITY_TABLE_SIZE: int = 65536
    VLLM_TPU_DP_PREFIX_AFFINITY_STICKY_LOAD: float = 32.0
    VLLM_TPU_PREFIX_KEEP_SWA_TAIL: bool = True
    VLLM_TPU_PREFIX_SWA_TAIL_MAX_LOAD: float = 32.0
    VLLM_TPU_EVICT_DECODE_FIRST_MIN_LOAD: float = 32.0
    VLLM_TPU_PREFIX_REFRESH_MIN_LOAD: float = 128.0
    VLLM_TPU_DP_PREFIX_AFFINITY_BACKLOG_GUARD: bool = False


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
        value = os.getenv(env_name)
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


def env_bool(env_name: str, default: bool = False) -> Callable[[], bool]:
    """
    Accepts numeric strings ("0", "1"), boolean strings ("true", "false"),
    and the yes/no and on/off spellings, in any case. Anything else raises:
    a misspelled flag is a launch-script bug, and silently falling back to
    the default hides it until someone wonders why the knob did nothing.
    """

    def _get_bool_env() -> bool:
        value = os.getenv(env_name)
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
        value = os.getenv(env_name)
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
        value = os.getenv(env_name)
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
    """Float knob that must be finite and not negative."""
    parse = env_float(env_name, default)

    def _get_nonnegative_float_env() -> float:
        value = parse()
        if not math.isfinite(value) or value < 0:
            raise ValueError(
                f"Invalid value '{value}' for {env_name}: must be finite and >= 0."
            )
        return value

    return _get_nonnegative_float_env


def env_str(env_name: str, default: str) -> Callable[[], str]:
    """String knob with a default, surrounding whitespace stripped."""

    def _get_str_env() -> str:
        value = os.getenv(env_name)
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
        if not os.getenv(env_name):
            return None
        return parse_bool()

    return _get_optional_bool_env


def env_nonnegative_int_or_auto(env_name: str) -> Callable[[], int | None]:
    """Size knob where unset, empty or ``auto`` (any case) reads as ``None``,
    meaning the caller picks the value itself. Anything else must parse as
    an integer that is not negative."""
    parse_int = env_nonnegative_int(env_name, 0)

    def _get_nonnegative_int_or_auto_env() -> int | None:
        value = os.getenv(env_name)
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
        value = os.getenv(env_name)
        if value is None or value == "":
            return None
        return int(value)

    return _get_optional_int_env


def env_positive_int_or_none(
    env_name: str, default: int | None = None
) -> Callable[[], int | None]:
    """Optional size knob that must be greater than zero when it is set.

    Unset or empty reads as ``default`` (``None`` means the feature is off).
    """
    parse_int = env_optional_int(env_name)

    def _get_positive_int_or_none_env() -> int | None:
        value = parse_int()
        if value is None:
            value = default
        if value is not None and value <= 0:
            raise ValueError(f"Invalid value '{value}' for {env_name}: must be > 0.")
        return value

    return _get_positive_int_or_none_env


environment_variables: dict[str, Callable[[], Any]] = {
    "LIBTPU_INIT_ARGS": env_str("LIBTPU_INIT_ARGS", ""),
    # Decoder SWA bounded replay is approximate. Keep full-forward as the
    # default/reference until matched model-quality and performance validation.
    "TPU_DEEPSEEK_V41_CED": env_bool("TPU_DEEPSEEK_V41_CED"),
    # CED: when the decoder replays every row in place (steady decode), pass
    # the encoder outputs straight to the decoder stage and return its output
    # as is, instead of eager gathers and an index_copy scatter by the
    # identity (v2/model.py). Outputs are unchanged.
    "TPU_DEEPSEEK_V41_CED_IDENTITY_REPLAY": env_bool(
        "TPU_DEEPSEEK_V41_CED_IDENTITY_REPLAY", default=True
    ),
    # CED with an Engram tail split: run a step whose decoder replays every
    # row in place on every DP rank (steady decode) as one encoder-tail +
    # decoder program instead of two, at token buckets up to this size; each
    # such bucket compiles that program once more. 0 keeps two programs. The
    # buckets must share one trace: the decode paths switch above 64 tokens.
    "TPU_DEEPSEEK_V41_CED_FUSED_DECODE_MAX_TOKENS": env_int(
        "TPU_DEEPSEEK_V41_CED_FUSED_DECODE_MAX_TOKENS", 64
    ),
    # With the FP8 vocab-parallel heads, the encoder-tail + decoder program
    # at the smallest token bucket also samples and verifies the target rows
    # on the vocabulary slices, so such a decode step runs no separate
    # target-head and verify programs. Same tokens.
    "TPU_DEEPSEEK_V41_CED_FUSED_TARGET_HEAD": env_bool(
        "TPU_DEEPSEEK_V41_CED_FUSED_TARGET_HEAD", default=True
    ),
    # The fused target head runs on steps with at most this many busy DP
    # ranks. Served in-boot A/B (DP8, decode-only steps): the fold shortened
    # the decode period at 1-3 busy ranks; at 4-8 it bought nothing.
    "TPU_DEEPSEEK_V41_CED_FUSED_TARGET_HEAD_MAX_BUSY_RANKS": env_int(
        "TPU_DEEPSEEK_V41_CED_FUSED_TARGET_HEAD_MAX_BUSY_RANKS", 3
    ),
    # The fused encoder-tail + decoder program also writes the DSpark draft's
    # context KV from its aux hidden states, on every rank, so a steady decode
    # step runs no separate draft context-KV program. Same values written.
    "TPU_DEEPSEEK_V41_FUSED_DRAFT_CONTEXT_KV": env_bool(
        "TPU_DEEPSEEK_V41_FUSED_DRAFT_CONTEXT_KV", default=True
    ),
    # Engram n-gram hash on device as one fused program with exact 64-bit
    # arithmetic on uint32 pairs (kernels/engram_hash.py), instead of the
    # eager int64 torch ops XLA emulates op by op. Hash ids are unchanged.
    "TPU_DEEPSEEK_V41_ENGRAM_FUSED_HASH": env_bool(
        "TPU_DEEPSEEK_V41_ENGRAM_FUSED_HASH", default=True
    ),
    # With the fused Engram hash, derive the image-sentinel dead masks of the
    # input and lookback ids inside the slot-cache write and the hash program
    # instead of in two eager compare programs ahead of them. Same integers
    # (bit-exact). Requires TPU_DEEPSEEK_V41_ENGRAM_FUSED_HASH. Default off.
    "TPU_DEEPSEEK_V41_ENGRAM_MASKS_IN_HASH": env_bool(
        "TPU_DEEPSEEK_V41_ENGRAM_MASKS_IN_HASH", default=True
    ),
    # Engram slot-cache write: derive the slots and map the token ids in int32,
    # one compiled program each (v2/engram.py), instead of eager int64 torch
    # ops. Same slots, same cache contents.
    "TPU_DEEPSEEK_V41_ENGRAM_INT32_SLOT_WRITE": env_bool(
        "TPU_DEEPSEEK_V41_ENGRAM_INT32_SLOT_WRITE", default=True
    ),
    # With the int32 slot write: scatter into the slot cache by 128-entry tile
    # read-modify-writes (kernels/deepseek_v41/tile_scatter.py), costing per
    # touched tile instead of XLA's pass over the whole cache. Same contents.
    "TPU_DEEPSEEK_V41_ENGRAM_TILE_SCATTER": env_bool(
        "TPU_DEEPSEEK_V41_ENGRAM_TILE_SCATTER", default=True
    ),
    # With the fused hash, masks in hash and the int32 slot write: issue the
    # decode Engram slot derivation, slot write, hash and keep mask as one op
    # call (kernels/engram_hash.py engram_prep) instead of five, to cut host
    # dispatch time ahead of the encoder. Same hashes and cache contents.
    "TPU_DEEPSEEK_V41_ENGRAM_FUSED_PREP": env_bool(
        "TPU_DEEPSEEK_V41_ENGRAM_FUSED_PREP", default=True
    ),
    # With the fused prep under DP: gather the step's token embeddings in the
    # fused prep's compiled program instead of a program of their own, one
    # device program fewer per decode step. Same embedding rows.
    "TPU_DEEPSEEK_V41_ENGRAM_PREP_EMBEDS": env_bool(
        "TPU_DEEPSEEK_V41_ENGRAM_PREP_EMBEDS", default=True
    ),
    # With the fused prep and the tile scatter: run a decode step's fused prep
    # (up to 32 tokens) as one Pallas kernel (kernels/deepseek_v41/
    # engram_prep.py) instead of ~70 XLA ops. Same hashes and cache contents.
    "TPU_DEEPSEEK_V41_ENGRAM_PREP_KERNEL": env_bool(
        "TPU_DEEPSEEK_V41_ENGRAM_PREP_KERNEL", default=True
    ),
    # Gate the Engram value into the hc streams with one Pallas pass
    # (kernels/deepseek_v41/engram_gate.py) instead of XLA's FP32 [T, M, D]
    # passes; outputs can differ by one BF16 rounding step.
    "TPU_DEEPSEEK_V41_ENGRAM_PALLAS_GATE": env_bool(
        "TPU_DEEPSEEK_V41_ENGRAM_PALLAS_GATE", default=True
    ),
    # Unpack and dequantize host-staged Engram rows in one Pallas kernel
    # (kernels/deepseek_v41/engram_rows.py) instead of XLA reshapes. Bitwise
    # equal rows.
    "TPU_DEEPSEEK_V41_ENGRAM_ROWS_KERNEL": env_bool(
        "TPU_DEEPSEEK_V41_ENGRAM_ROWS_KERNEL", default=True
    ),
    # Dequantize the Engram HBM lookup's exchanged prefill rows token-major in
    # one Pallas kernel (kernels/deepseek_v41/engram_exchanged_rows.py)
    # instead of XLA ops, which leave the K/V projection a transposed
    # operand. Bitwise equal rows.
    "TPU_DEEPSEEK_V41_ENGRAM_HBM_ROWS_KERNEL": env_bool(
        "TPU_DEEPSEEK_V41_ENGRAM_HBM_ROWS_KERNEL", default=True
    ),
    # Read a decode bucket's Engram HBM lookup rows and scales by DMA, valid
    # rows only (kernels/deepseek_v41/engram_lookup_rows.py), instead of two
    # TensorCore XLA gathers over every row. Bitwise equal dequantized rows.
    "TPU_DEEPSEEK_V41_ENGRAM_HBM_DECODE_KERNEL": env_bool(
        "TPU_DEEPSEEK_V41_ENGRAM_HBM_DECODE_KERNEL", default=True
    ),
    # Fetch the RoPE rows of 1024-token batches from the two-row-packed
    # table by DMA (rope_gather.gather_paired_rows_dma) instead of an XLA
    # gather. Same rows.
    "TPU_DEEPSEEK_V41_DMA_ROPE_GATHER": env_bool(
        "TPU_DEEPSEEK_V41_DMA_ROPE_GATHER", default=True
    ),
    # Gather the step's out-of-graph token embedding rows (in the Engram prep
    # program, or alone on a step that does not take it) by DMA, a BF16 row
    # pair per token (kernels/row_pair_gather.py), instead of an XLA gather,
    # for token counts that are a multiple of its 128-token tile. Same rows.
    "TPU_DEEPSEEK_V41_EMBED_ROW_DMA": env_bool(
        "TPU_DEEPSEEK_V41_EMBED_ROW_DMA", default=True
    ),
    # Deprecated aliases, resolved by the DSV41 serving-policy verifier.
    # v1 was removed; the verifier rejects it with a clear message.
    "TPU_DEEPSEEK_V41_IMPL": env_with_choices(
        "TPU_DEEPSEEK_V41_IMPL", "v2", ["v1", "v2"]
    ),
    # Offload V4.1 Engram embedding tables (23.60 GiB/rank at TP8, 188.83 GiB
    # total) to Host DRAM so TPU HBM remains available for KV cache and decode.
    # Opt-in (default False) to trade a small host-staging overhead for HBM.
    "TPU_DEEPSEEK_V41_ENGRAM_CPU_OFFLOAD": env_bool(
        "TPU_DEEPSEEK_V41_ENGRAM_CPU_OFFLOAD", default=False
    ),
    # With Engram CPU offload over a node-local DP group (head-sharded or
    # DP-shared host tables), serve Engram layers from an HBM copy of each
    # rank's head shard, looked up on device across the group
    # (common/engram_hbm.py), instead of the per-step hash D2H, host gather
    # (and gloo exchange) and H2D. "first": only the first Engram layer
    # (layer 1, which only layer 0 can hide; later layers keep the host path,
    # overlapped with the layers before them); "all": every Engram layer;
    # "off": keep all layers on the host path; "auto" (default): "first" when
    # the EP group has >= 16 ranks and the host tables are head-sharded, else
    # "off". Each HBM layer costs ~11.8 GiB per rank at 8 ranks per node.
    "TPU_DEEPSEEK_V41_ENGRAM_HBM": env_with_choices(
        "TPU_DEEPSEEK_V41_ENGRAM_HBM",
        "auto",
        ["auto", "off", "first", "all"],
        case_sensitive=False,
    ),
    # DP>1 / EP / TP1: in steps of at most 32 tokens per rank, split the
    # Engram K/V projection's columns between the TensorCores of each chip:
    # each multiplies both cores' rows by its slice and an on-chip all-to-all
    # returns the columns, so a chip streams the projection weight once
    # instead of once per core (common/engram_columns.py). Same outputs as the
    # replicated projection on tpu7x (checked on TPU by
    # test_dsv41_engram_columns.py); each rank also holds its half of the
    # weight (~79 MB of HBM per Engram layer for DeepSeek-V4.1-Flash).
    "TPU_DEEPSEEK_V41_ENGRAM_COLUMN_PARALLEL": env_bool(
        "TPU_DEEPSEEK_V41_ENGRAM_COLUMN_PARALLEL", default=False
    ),
    # DP>1 / EP / TP1 / FP8 KV: in steps of up to 64 tokens per rank (target
    # and lockstep DSpark draft layers), each chip's two TensorCores split the
    # attention output projection: each runs half of the wo_a groups and half
    # of wo_b's columns for both cores' rows, so a core streams half of the
    # weights (fused_output_projection_pair). Same outputs as the replicated
    # projection. Each paired layer keeps an 8 MB copy of its half's first two
    # wo_a groups, which the kernel reads from VMEM. Every rank must run the
    # same token bucket.
    "TPU_DEEPSEEK_V41_OPROJ_CHIP_SPLIT": env_bool(
        "TPU_DEEPSEEK_V41_OPROJ_CHIP_SPLIT", default=False
    ),
    # DP>1 / EP / TP1 / FP8 KV: in steps of up to 64 tokens per rank of the
    # target model and of a lockstep draft, each chip's two TensorCores split
    # the fused Q-B projection: each projects half of the heads for both
    # cores' rows, so a core streams half of the q_b weight
    # (fused_qb_rope_pair). Same outputs as the replicated projection; no
    # extra HBM. Every rank must run the same token bucket.
    "TPU_DEEPSEEK_V41_QB_CHIP_SPLIT": env_bool(
        "TPU_DEEPSEEK_V41_QB_CHIP_SPLIT", default=False
    ),
    # DSv4.1 decode preparation region fusions (decode_preparation.admit).
    # "auto" (default): fuse measured decode buckets and log one warning per
    # unsupported decode-sized region; "off": always take the native paths
    # (A/B baseline); "require": raise when a decode-sized region cannot fuse.
    "TPU_DEEPSEEK_V41_DECODE_FUSION": env_with_choices(
        "TPU_DEEPSEEK_V41_DECODE_FUSION",
        "auto",
        ["auto", "off", "require"],
        case_sensitive=False,
    ),
    # Packed FP8 dense indexer scorer: fragments in flight between the QK
    # matmul and the head reduction (unset: the tuned 10). Scheduling only:
    # the head-sum split stays keyed to the tuned depth (bit-exact).
    "TPU_DEEPSEEK_V41_INDEXER_ISSUE_DEPTH": env_positive_int_or_none(
        "TPU_DEEPSEEK_V41_INDEXER_ISSUE_DEPTH", default=8
    ),
    # FP8 indexer, publishing layers: the scorer writes the block maxima and the
    # SparseCore publication keys, and the serial path selects by folded block
    # top-k over them, so no pass reads the score rows back from HBM. Same picks.
    "TPU_DEEPSEEK_V41_INDEXER_FUSED_PUBLICATION": env_bool(
        "TPU_DEEPSEEK_V41_INDEXER_FUSED_PUBLICATION", default=True
    ),
    # FP8 indexer scorer with resident keys: load only the key pages the query
    # group reaches, not whole tiles of null-page copies. Same scores.
    "TPU_DEEPSEEK_V41_INDEXER_LIVE_KEY_PAGES": env_bool(
        "TPU_DEEPSEEK_V41_INDEXER_LIVE_KEY_PAGES", default=True
    ),
    # CED decode: reuse the per-request SWA window-starts device tensor while
    # the replay starts are unchanged, instead of building and uploading it in
    # every step's host path ahead of the encoder. Same values (bit-exact).
    # Default off until measured.
    "TPU_DEEPSEEK_V41_REUSE_WINDOW_STARTS": env_bool(
        "TPU_DEEPSEEK_V41_REUSE_WINDOW_STARTS", default=True
    ),
    # Shifted mHC: emit the next layer's gates T tokens wide (not padded to a
    # multiple of 128) and read them as compiler-managed VMEM inputs, so the
    # gates pass between layers without slice/transpose ops. Layout only;
    # outputs are unchanged.
    "TPU_DEEPSEEK_V41_MHC_RESIDENT_GATES": env_bool(
        "TPU_DEEPSEEK_V41_MHC_RESIDENT_GATES", default=True
    ),
    # Shifted mHC: build the first tile's gate coefficients while the first
    # activation tiles are still in flight (scheduling only; outputs unchanged).
    "TPU_DEEPSEEK_V41_MHC_EARLY_PREP": env_bool(
        "TPU_DEEPSEEK_V41_MHC_EARLY_PREP", default=True
    ),
    # Shifted mHC: compute the next layer's gates inside the seam kernel (no
    # second gate kernel); the next seam reads them from HBM, so they are not
    # copied back into VMEM ahead of it. Takes precedence over RESIDENT_GATES.
    # Outputs are unchanged.
    "TPU_DEEPSEEK_V41_MHC_FUSED_GATES": env_bool(
        "TPU_DEEPSEEK_V41_MHC_FUSED_GATES", default=True
    ),
    # Shifted mHC: also run token counts that are a multiple of 16 but not 32
    # (the DSpark drafter's 240 rows) through the fused kernel, with 16-token
    # mix groups, instead of the unfused post + delayed-pre fallback. Changes
    # only the drafter's rounding.
    "TPU_DEEPSEEK_V41_MHC_SHIFTED_T16": env_bool(
        "TPU_DEEPSEEK_V41_MHC_SHIFTED_T16", default=True
    ),
    # DSpark decode sampler: compute the drafter's BF16 base logits with the
    # Pallas full-K head (kernels/logits_head.py) instead of the XLA dot.
    # Changes only the draft logits' rounding (FP32 accumulation order).
    "TPU_DEEPSEEK_V41_DSPARK_PALLAS_LOGITS": env_bool(
        "TPU_DEEPSEEK_V41_DSPARK_PALLAS_LOGITS", default=True
    ),
    # Target model logits: compute the LM head with the same Pallas full-K head
    # at the row counts in its TUNED_TILES instead of the XLA dot. Changes only
    # the logits' rounding (FP32 accumulation order).
    "TPU_DEEPSEEK_V41_PALLAS_LOGITS": env_bool(
        "TPU_DEEPSEEK_V41_PALLAS_LOGITS", default=True
    ),
    # DP>1 / EP / TP1: shard the LM head (target logits and the DSpark draft
    # head with its Markov head) by vocabulary over the EP ranks, so a lockstep
    # step streams the head once across the ranks instead of once per rank
    # (kernels/vocab_parallel_head.py). Same logits and draft tokens as the
    # replicated Pallas heads (TPU_DEEPSEEK_V41_PALLAS_LOGITS /
    # _DSPARK_PALLAS_LOGITS); costs one 1/8 head slice of HBM per rank.
    "TPU_DEEPSEEK_V41_VOCAB_PARALLEL_HEADS": env_bool(
        "TPU_DEEPSEEK_V41_VOCAB_PARALLEL_HEADS", default=False
    ),
    # With the vocab-parallel heads, hold each rank's LM head slice in FP8
    # (e4m3, one scale per vocabulary row) and exchange and multiply the head
    # rows in FP8 (one scale per row): half the slice and row bytes. Steps
    # that qualify then sample the target's rows on the slices
    # (`TPUModelRunner._shard_samples_eligible`). Changes the target's logits,
    # sampled draws and the DSpark drafts (not bit-exact).
    "TPU_DEEPSEEK_V41_VOCAB_PARALLEL_FP8": env_bool(
        "TPU_DEEPSEEK_V41_VOCAB_PARALLEL_FP8", default=False
    ),
    # Gather RoPE table rows (attention preprocessing, CSA2 inverse RoPE) as
    # 256-row gathers when a step has 257..1024 rows
    # (`rope_gather.by_row_blocks`). Data movement only; outputs unchanged.
    "TPU_DEEPSEEK_V41_BLOCKED_ROPE_GATHER": env_bool(
        "TPU_DEEPSEEK_V41_BLOCKED_ROPE_GATHER", default=True
    ),
    # Fused Q-B/RoPE at token counts that are not a multiple of 32 (the DSpark
    # drafter's 240 rows): write only the real rows instead of slicing a padded
    # [256, 64, 512] result. Same values (bit-exact).
    "TPU_DEEPSEEK_V41_QB_ROPE_EXACT_ROWS": env_bool(
        "TPU_DEEPSEEK_V41_QB_ROPE_EXACT_ROWS", default=True
    ),
    # CSA2 SparseCore word/scale gather: three staging slots in flight and
    # DMA-zeroed invalid rows instead of two slots cleared by vector stores
    # (csa2/cache.py). Gathered rows are unchanged.
    "TPU_DEEPSEEK_V41_CSA2_DEEP_GATHER": env_bool(
        "TPU_DEEPSEEK_V41_CSA2_DEEP_GATHER", default=True
    ),
    # Opt in to K3 TP32/EP32 sequence-parallel prefill.
    "TPU_K3_SP_PREFILL": env_bool("TPU_K3_SP_PREFILL", default=False),
    # Keep the staged block tables on device between steps and upload only
    # the entries that changed (`layers/core/block_table_delta.py`). Off
    # restores one full block-table H2D per metadata walk.
    "TPU_INCREMENTAL_BLOCK_TABLE_UPLOAD": env_bool(
        "TPU_INCREMENTAL_BLOCK_TABLE_UPLOAD", default=True
    ),
    # Look up per-request tables (query starts, sequence lengths, window
    # starts) by token as a one-hot sum instead of a gather or a bucketize
    # (`layers/core/table_lookup.py`). Integer-exact.
    "TPU_ONEHOT_TABLE_LOOKUP": env_bool("TPU_ONEHOT_TABLE_LOOKUP", default=True),
    # Compile without libtpu's deduplicated calls (--xla_tpu_enable_deduplicated_calls=
    # false). With them, a program of many identical layers calls shared functions
    # from every layer; when one layer's functions exceed the instruction region,
    # each layer reloads its code (env_override.py). Code layout only.
    "TPU_INLINE_DEDUPLICATED_CALLS": env_bool(
        "TPU_INLINE_DEDUPLICATED_CALLS", default=True
    ),
    # Let XLA run sorts on SparseCore, asynchronously beside TensorCore work
    # (--xla_tpu_enable_offloading_sort_to_sparsecore; env_override.py). Same
    # results; the DeepSeek-V4.1 indexer's per-step candidate sorts leave the
    # TensorCore's critical path. Measured on DeepSeek-V4.1 (tpu7x) only; set
    # 0 if another model's sorts contend for SparseCore.
    "TPU_SORT_ON_SPARSECORE": env_bool("TPU_SORT_ON_SPARSECORE", default=True),
    # Issue XLA all-to-alls asynchronously, so TensorCore work overlaps them
    # (--xla_tpu_enable_async_all_to_all; env_override.py). Same results; the
    # DeepSeek-V4.1 HBM Engram lookup's exchanges leave the critical path.
    # Measured on DeepSeek-V4.1 (tpu7x) only; buffers stay live across the
    # overlapped work, so set 0 if another model's peak memory or step regresses.
    "TPU_ASYNC_ALL_TO_ALL": env_bool("TPU_ASYNC_ALL_TO_ALL", default=True),
    # Keep each SparseCore program's code resident instead of in instruction
    # overlays (--xla_sc_enable_tile_overlays=false
    # --xla_sc_enable_scs_overlays=false; env_override.py). Same results; a
    # SparseCore call's program then starts ~0.1-0.2 us after its call
    # instead of 1-4 us (the overlay load), which the DeepSeek-V4.1 decode
    # step's per-layer SWA publishes, top-k and KV gathers each paid.
    # Measured on DeepSeek-V4.1 (tpu7x) only; set 0 if a SparseCore program
    # no longer fits its instruction memory.
    "TPU_SPARSECORE_RESIDENT_CODE": env_bool(
        "TPU_SPARSECORE_RESIDENT_CODE", default=True
    ),
    # Debug: on every incremental step, rebuild the full packed table on the
    # host and check it against the device-resident copy (raises on mismatch).
    "TPU_VERIFY_INCREMENTAL_BLOCK_TABLE": env_bool(
        "TPU_VERIFY_INCREMENTAL_BLOCK_TABLE", default=False
    ),
    # Pad each block-table delta upload to 64, 512 or 8192 entries, whichever
    # first holds it, instead of always 8192 (layers/core/block_table_delta.py).
    # Same table contents; the device scatter's cost follows the padded length.
    "TPU_BLOCK_TABLE_DELTA_BUCKETS": env_bool(
        "TPU_BLOCK_TABLE_DELTA_BUCKETS", default=True
    ),
    # Async spec decode: build the next step's substitution source and rejected
    # counts, and correct seq_lens/positions by them, each as one compiled
    # program with vector table lookups instead of a program per eager op
    # (runner/tpu_runner_async_output.py). Integer-exact.
    "TPU_FUSED_SPEC_NEXT_INPUTS": env_bool("TPU_FUSED_SPEC_NEXT_INPUTS", default=True),
    # Also keep each 64-wide FP32 RoPE table packed two rows per 128-lane row
    # (`_tpu_rope_pairs`, runner.utils.relayout_rope_tables) and gather the
    # per-step rows from it: a full-lane gather instead of a half-lane one.
    # Costs one extra copy of the compact table in HBM. Bit-exact.
    "TPU_ROPE_PAIRED_ROWS": env_bool("TPU_ROPE_PAIRED_ROWS", default=True),
    # DSpark draft layers under MOE_FUSED_EP_KERNEL_IMPL=push: build their
    # fused EP op with sc_prepush=1 and two tile-height rungs instead of the
    # process-wide MOE_FUSED_EP_PUSH_SC_PREPUSH / ..._HEIGHT_RUNGS_OVERRIDE,
    # for steps above the decode build (a decode step takes its ladder).
    # Target layers are untouched. EP16 draft shape on 2x v7x hosts
    # (t_local=240, topk=3, 8 local experts): 161.8 -> 135.8 us per layer
    # (kernel + exposed SparseCore wait), output bit-identical.
    "TPU_DSPARK_DRAFT_MOE_TUNING": env_bool(
        "TPU_DSPARK_DRAFT_MOE_TUNING", default=True
    ),
    # QK pair-blocked pooled GDN conv layout: full-width states interleave
    # Q and K row-pairs per tap so a TP-rank shard's first conv token maps
    # to one whole destination pool token (2 contiguous transfer spans per
    # rank per state group).  Identity for head-shard states.  Must match
    # across a disagg pair; the value rides the raiden layout fingerprint.
    # Resolution is layered (see env_override.py): an explicitly set
    # value always wins; otherwise raiden runs derive it from
    # TPU_RAIDEN_TRANSFER_PARALLELISM (enabled iff >= 8, and 8 is that
    # variable's default — so it is on by default under raiden).
    "TPU_GDN_CONV_QK_PAIR_LAYOUT": env_bool(
        "TPU_GDN_CONV_QK_PAIR_LAYOUT", default=False
    ),
    # Register the DeepSeek-V4 tokenizer that honors continue_final_message.
    # Off by default so tokenizer behavior matches stock vLLM; the DSv4
    # eval config turns it on, since a prefilled assistant turn needs it.
    "TPU_DSV4_HONOR_CONTINUE_FINAL_MESSAGE": env_bool(
        "TPU_DSV4_HONOR_CONTINUE_FINAL_MESSAGE", default=False
    ),
    # NoPE and RoPE KV cache layouts allocated for sparse MLA.
    "TPU_SPARSE_MLA_NOPE_LAYOUT": env_with_choices(
        "TPU_SPARSE_MLA_NOPE_LAYOUT", "sparsecore", ["sparsecore", "tensorcore"]
    ),
    "TPU_SPARSE_MLA_ROPE_LAYOUT": env_with_choices(
        "TPU_SPARSE_MLA_ROPE_LAYOUT", "sparsecore", ["sparsecore", "tensorcore"]
    ),
    # JAX platform selection (e.g., "tpu", "cpu", "proxy")
    "JAX_PLATFORMS": lambda: os.getenv("JAX_PLATFORMS", "").lower(),
    # TPU accelerator type (e.g., "v5litepod-16", "v4-8")
    "TPU_ACCELERATOR_TYPE": lambda: os.getenv("TPU_ACCELERATOR_TYPE", None),
    # Name of the TPU resource
    "TPU_NAME": lambda: os.getenv("TPU_NAME", None),
    # Worker ID for multi-host TPU setups
    "TPU_WORKER_ID": lambda: os.getenv("TPU_WORKER_ID", None),
    # Backend for multi-host communication on TPU. "" auto-detects: "mp" is
    # used whenever --nnodes > 1 and this isn't set to "ray"; set explicitly
    # to "mp" to force it (e.g. to silence the auto-detection log line).
    "TPU_MULTIHOST_BACKEND": env_with_choices(
        "TPU_MULTIHOST_BACKEND", "", ["ray", "mp"]
    ),
    # Check for XLA recompilation during execution
    "VLLM_XLA_CHECK_RECOMPILATION": lambda: bool(
        int(os.getenv("VLLM_XLA_CHECK_RECOMPILATION") or "0")
    ),
    # Python tracer level for profiling
    "PYTHON_TRACER_LEVEL": lambda: int(os.getenv("PYTHON_TRACER_LEVEL") or "1"),
    # Host tracer level for profiling
    "HOST_TRACER_LEVEL": lambda: int(os.getenv("HOST_TRACER_LEVEL") or "2"),
    # Device tracer level for profiling
    "DEVICE_TRACER_LEVEL": lambda: int(os.getenv("DEVICE_TRACER_LEVEL") or "1"),
    # TPU trace mode (e.g. TRACE_COMPUTE, TRACE_COMPUTE_AND_SYNC)
    "TPU_TRACE_MODE": lambda: os.getenv("TPU_TRACE_MODE", "TRACE_COMPUTE"),
    # Number of sparse cores to trace
    "TPU_NUM_SPARSE_CORES_TO_TRACE": lambda: int(
        os.getenv("TPU_NUM_SPARSE_CORES_TO_TRACE") or "1"
    ),
    # Number of sparse core tiles to trace
    "TPU_NUM_SPARSE_CORE_TILES_TO_TRACE": lambda: int(
        os.getenv("TPU_NUM_SPARSE_CORE_TILES_TO_TRACE") or "1"
    ),
    # Enable/disable Ray usage statistics collection
    "RAY_USAGE_STATS_ENABLED": lambda: os.getenv("RAY_USAGE_STATS_ENABLED", "0"),
    # Ray compiled DAG channel type for TPU
    "VLLM_USE_RAY_COMPILED_DAG_CHANNEL_TYPE": env_with_choices(
        "VLLM_USE_RAY_COMPILED_DAG_CHANNEL_TYPE", "shm", ["shm"]
    ),
    # Enable the blockwise Pallas quantized matmul kernel for dense linears.
    "ENABLE_QUANTIZED_MATMUL_KERNEL": env_bool("ENABLE_QUANTIZED_MATMUL_KERNEL"),
    # Runtime block size for dense linear weight requantization.
    "REQUANTIZE_BLOCK_SIZE": lambda: int(block_size)
    if (block_size := os.getenv("REQUANTIZE_BLOCK_SIZE")) is not None
    else None,
    # Runtime dtype for dense linear weight requantization.
    "REQUANTIZE_WEIGHT_DTYPE": lambda: os.getenv(
        "REQUANTIZE_WEIGHT_DTYPE", "float8_e4m3fn"
    ),
    # Specify dtype for quantized MoE weights
    "MOE_REQUANTIZE_WEIGHT_DTYPE": lambda: os.getenv(
        "MOE_REQUANTIZE_WEIGHT_DTYPE", "float8_e4m3fn"
    ),
    # Specify requantization block size for MoE weights. When unset, NVFP4
    # expert-parallel layers admitted with USE_MOE_FUSED_EP_KERNEL and
    # MOE_FUSED_EP_ENABLE_W4A8 use the kernel's smallest supported block.
    # Selecting MOE_FUSED_EP_KERNEL_IMPL=adaptive also does this automatically.
    # Other MoE paths retain their default, including explicit requantization.
    "MOE_REQUANTIZE_BLOCK_SIZE": lambda: int(block_size)
    if (block_size := os.getenv("MOE_REQUANTIZE_BLOCK_SIZE")) is not None
    else None,
    # TPU unified block-pool cache layout. Tri-state: an explicit 0/1 always
    # wins; unset defers to
    # platforms.tpu_block_size_utils.unified_kv_layout_enabled, which selects
    # the pool for the hybrid models that ship a pooled state path and keeps
    # everything else on the per-layer KV caches.
    "TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL": env_optional_bool(
        "TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL"
    ),
    # Destination (decode-side) page geometry in tokens, required on the
    # producer: the byte-span lowering splits declarations at destination
    # page boundaries at registration time. 0 means unset.
    # Raiden admission gates: construct a Raiden KVCacheManager and
    # register the pool manifest derived from the live typed KV caches.
    # This does not switch the V2 strided transfer transport.
    "TPU_USE_RAIDEN_KV_CACHE_MANAGER": env_bool("TPU_USE_RAIDEN_KV_CACHE_MANAGER"),
    "TPU_RAIDEN_QWEN35_ADMISSION": env_bool("TPU_RAIDEN_QWEN35_ADMISSION"),
    # Kimi K3 entry point to shared hybrid-pool admission.
    "TPU_RAIDEN_KIMIK3_ADMISSION": env_bool("TPU_RAIDEN_KIMIK3_ADMISSION"),
    # Tag every raiden pool with its layer index so pools pair up by layer
    # across a pipeline-parallel producer and its decode peer. Both peers
    # must set it identically.
    "TPU_RAIDEN_POOL_TAGS_PER_LAYER": env_bool("TPU_RAIDEN_POOL_TAGS_PER_LAYER"),
    "TPU_RAIDEN_GLM_ADMISSION": env_bool("TPU_RAIDEN_GLM_ADMISSION"),
    # DeepSeek-V4 admits several attention KV cache groups at once: CSA,
    # indexer, HCA, SWA and the compressor states. Every other model here has
    # exactly one.
    "TPU_RAIDEN_DSV4_ADMISSION": env_bool("TPU_RAIDEN_DSV4_ADMISSION"),
    # Controller-driven PCP->DP pool resharding. The default preserves
    # the existing v1 connector protocol; selecting ``raiden`` enables
    # the fail-closed controller path.
    "TPU_KV_RESHARD_TRANSPORT": env_with_choices(
        "TPU_KV_RESHARD_TRANSPORT", "zmq", ["zmq", "raiden"], case_sensitive=False
    ),
    "TPU_RAIDEN_CONTROLLER_ADDRESS": lambda: os.getenv(
        "TPU_RAIDEN_CONTROLLER_ADDRESS", ""
    ).strip(),
    "TPU_RAIDEN_JOB_NAME": lambda: os.getenv("TPU_RAIDEN_JOB_NAME", "").strip(),
    "TPU_RAIDEN_ENGINE_ID": lambda: os.getenv("TPU_RAIDEN_ENGINE_ID", "0").strip(),
    "TPU_RAIDEN_TRANSFER_PARALLELISM": lambda: int(
        os.getenv("TPU_RAIDEN_TRANSFER_PARALLELISM") or "8"
    ),
    # TP shards in one decode engine, not its DP replica count. Configure
    # both roles alike; the producer uses this to route head-sharded state.
    "TPU_RAIDEN_DST_SHARDS": env_optional_int("TPU_RAIDEN_DST_SHARDS"),
    "TPU_RAIDEN_MAX_TRANSFER_TOKENS": env_optional_int(
        "TPU_RAIDEN_MAX_TRANSFER_TOKENS"
    ),
    # Reshard control-plane hosting (zero sidecar processes): "store" hosts the
    # reshard service inside each engine's rank-0 worker via an in-process
    # KVCacheStore; "controller" keeps the external (sidecar) controller.
    "TPU_RAIDEN_RESHARD_IMPL": env_with_choices(
        "TPU_RAIDEN_RESHARD_IMPL",
        "controller",
        ["controller", "store"],
        case_sensitive=False,
    ),
    # Host advertised for in-process reshard/dispatch services (store mode).
    "TPU_RAIDEN_ADVERTISE_HOST": lambda: os.getenv(
        "TPU_RAIDEN_ADVERTISE_HOST", ""
    ).strip(),
    # Per-engine deterministic ports (store mode): engine dp_rank i binds
    # reshard service at RESHARD_PORT_BASE+i and its dispatch controller at
    # STORE_DISPATCH_PORT_BASE+i; peers derive the same addresses.
    "TPU_RAIDEN_RESHARD_PORT_BASE": lambda: int(
        os.getenv("TPU_RAIDEN_RESHARD_PORT_BASE") or "27000"
    ),
    "TPU_RAIDEN_STORE_DISPATCH_PORT_BASE": lambda: int(
        os.getenv("TPU_RAIDEN_STORE_DISPATCH_PORT_BASE") or "27100"
    ),
    # Decode-side prefix-cache-aware reshard loads: when true, the consumer
    # subtracts the local prefix-cache hit and transfers only the missing
    # FA suffix (page-aligned dst_skip_bytes clip planned by the source
    # store); GDN state always transfers whole. When false, or when the
    # installed client lacks dst_skip_bytes support, local hits are ignored
    # and the full payload is pulled into every destination page.
    "TPU_RAIDEN_PREFIX_AWARE_LOAD": env_bool("TPU_RAIDEN_PREFIX_AWARE_LOAD", False),
    # Selects the #193 SparseCore MoE token-movement path. When 0, the EP
    # ragged gather + gather-reduce fall back to the pre-#193 plain-JAX
    # path (functionally equivalent; valid-mask gating unchanged). Mirrors
    # upstream vLLM's VLLM_USE_FLASHINFER_MOE_* style of env-gated MoE kernel
    # selection (vLLM 0.19.0 has no --moe-backend; see fused_moe.py TODO).
    "USE_MOE_SPARSE_CORE": lambda: bool(int(os.getenv("USE_MOE_SPARSE_CORE") or "1")),
    # Use one-hot matmuls for MoE permute and unpermute when the routed row
    # count (num_tokens * topk) is <= this threshold. Unset or empty means
    # auto: fused_moe_gmm.resolve_onehot_permute_threshold derives the value
    # from SparseCore geometry (0 on hosts without SparseCore). 0 keeps every
    # size on the SparseCore path; a positive value forces that
    # threshold. The knob and its row-count semantics come from
    # tpu-inference PR #2674.
    "ONEHOT_MOE_PERMUTE_THRESHOLD": env_optional_int("ONEHOT_MOE_PERMUTE_THRESHOLD"),
    # Select the blockwise owner-output kernel after the outer one-hot MoE
    # threshold has selected the TensorCore path. "off" keeps the dense
    # one-hot combine; "on" enables the kernel for every shape that passes
    # its dtype, alignment, and VMEM safety checks.
    "TPU_MOE_OWNER_OUTPUT_MODE": env_with_choices(
        "TPU_MOE_OWNER_OUTPUT_MODE", "off", ["off", "on"], case_sensitive=False
    ),
    # Maximum hidden-state row count (after any EP all-gather) for dense
    # expert MoE. 0 disables it; larger shapes and unsupported layouts use
    # the original GMM path. This counts tokens, not tokens * topk.
    "TPU_MOE_DENSE_EXPERT_THRESHOLD": env_nonnegative_int(
        "TPU_MOE_DENSE_EXPERT_THRESHOLD", 0
    ),
    # SparseCore MoE gather-reduce (combine) kernel version used by
    # fused_moe_gmm. "v2" is the default; "v1" selects the legacy kernel and
    # "v3" selects the destination-major prototype.
    "RAGGED_GATHER_REDUCE_VERSION": env_with_choices(
        "RAGGED_GATHER_REDUCE_VERSION", "v2", ["v1", "v2", "v3"]
    ),
    # Capture one trace per inference phase instead of one continuous trace.
    # The trace directory and iteration limits come from `profiler_config`;
    # this only selects which profiler consumes them.
    "USE_PHASED_PROFILER": env_bool("USE_PHASED_PROFILER"),
    # Migration selector: remove after fused-head E2E/quality qualification.
    # Auto selects the qualified fused head; logits explicitly disables it.
    "TPU_GREEDY_HEAD_BACKEND": env_with_choices(
        "TPU_GREEDY_HEAD_BACKEND", "auto", ["auto", "pallas", "logits"]
    ),
    # Kernel-iteration mode: split the compiled graph at the Pallas custom
    # ops, keep kernel sources out of the compile-cache key, and enable the
    # /reload_kernel endpoint so kernel edits apply to a running server
    # without restarting it. Development aid; off by default.
    "TPU_KERNEL_ITER_MODE": lambda: bool(int(os.getenv("TPU_KERNEL_ITER_MODE") or "0")),
    # Comma-separated module names re-imported by /reload_kernel (and, in
    # kernel-iteration mode, excluded from the compile-cache key). Defaults
    # to the in-tree experimental RPA kernel modules; see
    # compilation/kernel_reload.py.
    "TPU_KERNEL_RELOAD_MODULES": lambda: os.getenv("TPU_KERNEL_RELOAD_MODULES", ""),
    # Enable TpuDpScheduler.
    "DP_SCHED_ENABLED": lambda: bool(int(os.getenv("DP_SCHED_ENABLED") or "0")),
    # Tile size for MLA transpose pipeline.
    "MLA_XPOSE_N_TILE_SIZE": lambda: int(os.getenv("MLA_XPOSE_N_TILE_SIZE", "160")),
    "MIXED_Q_SPLIT": env_optional_int("MIXED_Q_SPLIT"),
    "MIXED_NUM_QUERIES_PER_BLOCK": env_optional_int("MIXED_NUM_QUERIES_PER_BLOCK"),
    "MIXED_NUM_KV_PAGES_PER_BLOCK": env_optional_int("MIXED_NUM_KV_PAGES_PER_BLOCK"),
    # Opt in to GLM-5.2's measured masked-dense sparse-MLA prefill routing.
    # Off by default until the model and hardware scope of the cost model is
    # broadened or selected automatically from an explicit model profile.
    "TPU_MLA_MASKED_DENSE_ENABLED": env_bool(
        "TPU_MLA_MASKED_DENSE_ENABLED", default=False
    ),
    # Longest per-sequence KV length for which an enabled sparse-MLA step runs
    # the masked-dense kernel instead of the gather kernel. ANALYTIC is the
    # cheaper masked-dense tier, which computes the causal mask in registers
    # and needs its limit at or under the indexer's topk; the other is the
    # tier that materializes the CSA bitmap on SparseCore. Unset uses the
    # measured default; 0 disables that tier; any other value must be a
    # multiple of the streamed KV block size. These controls take effect only
    # when TPU_MLA_MASKED_DENSE_ENABLED=1 and only for eligible prefill; a
    # batch containing any decode always uses sparse gather attention.
    "TPU_MLA_MASKED_DENSE_ANALYTIC_MAX_KV_LEN": env_optional_int(
        "TPU_MLA_MASKED_DENSE_ANALYTIC_MAX_KV_LEN"
    ),
    "TPU_MLA_MASKED_DENSE_MAX_KV_LEN": env_optional_int(
        "TPU_MLA_MASKED_DENSE_MAX_KV_LEN"
    ),
    # Most model length cap for TPU compile bucketing
    "VLLM_TPU_MOST_MODEL_LEN": lambda: int(val)
    if (val := os.getenv("VLLM_TPU_MOST_MODEL_LEN")) is not None
    else None,
    # Skip padded tokens from MoE, otherwise they will route like
    # real tokens and activate experts whose output is thrown away.
    "TPU_MOE_SKIP_PADDED_TOKENS": env_bool("TPU_MOE_SKIP_PADDED_TOKENS"),
    # Hierarchical MoE parallelism: expert-parallel between chips,
    # tensor-parallel between the two chiplets of a chip. Off by
    # default; it helps only at low concurrency, where the MoE is
    # weight-bandwidth bound and the per-device expert load is badly
    # imbalanced. See K3_HIERARCHICAL_EP_PLAN.md.
    "TPU_MOE_HIERARCHICAL_EP": env_bool("TPU_MOE_HIERARCHICAL_EP"),
    # A static expert layout for the fused EP MoE kernel (expert_placement.py):
    # a shipped layout's name, a path or a gs:// URI naming, per MoE layer,
    # which global experts each EP rank holds and in what slot order, with
    # spare slots holding replicas. Harness alias of
    # additional_config.deepseek_v41.expert_layout. Set but empty, or
    # "contiguous": the checkpoint's contiguous blocks; unset: the policy's
    # default (deepseek_v41/config.py default_expert_layout).
    "TPU_EXPERT_PLACEMENT": env_str("TPU_EXPERT_PLACEMENT", ""),
    # Dynamic expert re-layout (expert_relayout.py): on every clean window of
    # WINDOW_STEPS coordinated steps, re-solve the layout from the kernel's
    # load counts, re-lay a layer only when its slowest rank's rows drop by at
    # least MIN_GAIN (relative), and copy the moved experts into the staging
    # slots with tpu-sync raw transfers, at most STEP_BUDGET_MB of DMA per
    # step. Initialized automatically with contiguous blocks + 1 redundant
    # slot + 2 staging slots per rank when enabled.
    # NOTE: Enabling this feature requires a tpu-sync-torch build with
    # major_slice_bytes and FP4 (float4_e2m1fn_x2) raw-transfer support;
    # otherwise leave this feature disabled (default off).
    # Deployment-local policy. Off also disables automatic placement and taps;
    # the effective DYNAMIC value below remains part of the compilation hash.
    "TPU_MOE_EPLB_MODE": env_with_choices(
        "TPU_MOE_EPLB_MODE", "decode_only", ["off", "prefill_only", "decode_only"]
    ),
    "TPU_MOE_EPLB_DYNAMIC": lambda: (
        env_bool("TPU_MOE_EPLB_DYNAMIC")()
        and environment_variables["TPU_MOE_EPLB_MODE"]() != "off"
    ),
    # Clean decode steps per load window before triggering a re-layout solve.
    "TPU_MOE_EPLB_WINDOW_STEPS": env_nonnegative_int("TPU_MOE_EPLB_WINDOW_STEPS", 16),
    # Minimum relative reduction in slowest-rank load required to adopt a plan.
    "TPU_MOE_EPLB_MIN_GAIN": env_float("TPU_MOE_EPLB_MIN_GAIN", 0.005),
    # Per-step H2D DMA budget in MiB for staging moved expert slabs (0 = unbounded).
    "TPU_MOE_EPLB_MOVER_STEP_BUDGET_MB": env_nonnegative_int(
        "TPU_MOE_EPLB_MOVER_STEP_BUDGET_MB", 256
    ),
    # MoE router top-k implementation: "rowmax" (default) is the sort-free
    # k-pass selection, "sort" is torch.topk, kept as an escape hatch.
    "TPU_MOE_ROUTER_TOPK": env_with_choices(
        "TPU_MOE_ROUTER_TOPK", "rowmax", ["sort", "rowmax"]
    ),
    # Run the whole expert-parallel MoE layer -- top-k, dispatch, both expert
    # matmuls, combine, and the cross-rank transport -- as one SPMD Pallas
    # program, instead of bracketing the per-rank compute with vLLM's
    # all-gather and reduce-scatter. The transport then overlaps the matmuls;
    # the reduce-scatter it replaces is otherwise fully exposed.
    "USE_MOE_FUSED_EP_KERNEL": lambda: (
        environment_variables["MOE_FUSED_EP_KERNEL_IMPL"]() is not None
        or env_bool("USE_MOE_FUSED_EP_KERNEL")()
    ),
    # Explicit implementation selection also enables fused EP. When unset,
    # preserve the legacy enable flag and v2 behavior. Adaptive owns its
    # admission, automatically supports FP4 and never falls back to GMM.
    # "push" is v2 with the activation all-gather replaced by point-to-point
    # push dispatch (kernels/experimental/push_fused_moe), same admission.
    "MOE_FUSED_EP_KERNEL_IMPL": env_with_choices(
        "MOE_FUSED_EP_KERNEL_IMPL", None, ["v2", "adaptive", "push"]
    ),
    # Opt in to NVFP4 W4A8 in fused EP MoE v2. Requires the fused EP switch
    # above; defaults off so enabling fused EP alone preserves NVFP4 W4A16.
    "MOE_FUSED_EP_ENABLE_W4A8": env_bool("MOE_FUSED_EP_ENABLE_W4A8"),
    # Largest node-wide token count, out of the scheduler's cap, at or above
    # which the fused kernel is armed for the whole deployment. Decided once at
    # weight load, not per step: a per-step choice would need the token count
    # inside the traced graph, and on Qwen3.5-397B it also measured worse than
    # arming everything. Below the threshold the grouped-matmul path serves.
    "MOE_FUSED_EP_KERNEL_MIN_TOKENS": lambda: int(
        os.getenv("MOE_FUSED_EP_KERNEL_MIN_TOKENS", "1024")
    ),
    # Build each rank's two consumed routing-plan slices instead of
    # replicating the full T * topk * experts plan arithmetic on every rank.
    # Migration selector: remove after topology preprocessing is validated
    # across the supported serving shape/topology matrix and becomes default.
    "MOE_FUSED_EP_PREPROCESS_BACKEND": env_with_choices(
        "MOE_FUSED_EP_PREPROCESS_BACKEND", "native", ["native", "topology"]
    ),
    "MOE_FUSED_EP_V2_SHARDED_PLAN": env_bool("MOE_FUSED_EP_V2_SHARDED_PLAN"),
    # Build fused EP MoE v2's routing plan in one Pallas kernel
    # (fused_moe/v2/plan_kernel.py) instead of the XLA plan, where the shape
    # fits it (the decode buckets, with the sharded plan); the expert kernel
    # then reads the plan kernel's packed tables.
    "MOE_FUSED_EP_V2_PLAN_KERNEL": env_bool("MOE_FUSED_EP_V2_PLAN_KERNEL"),
    # How many copies of the FFN body fused EP MoE v2 emits, standing in for
    # kernel.HEIGHT_RUNGS. A tile runs the shortest of them that covers its
    # live rows, so one is the ladder off. Zero leaves the choice to the
    # kernel. The push build's decode steps (up to 64 rows a shard) take
    # their own ladder whatever this says.
    "MOE_FUSED_EP_V2_HEIGHT_RUNGS_OVERRIDE": lambda: int(
        os.getenv("MOE_FUSED_EP_V2_HEIGHT_RUNGS_OVERRIDE", "0") or 0
    ),
    # MOE_FUSED_EP_KERNEL_IMPL=push: how many destination expert-visit
    # positions the SparseCore pushes before the TensorCore MoE kernel starts
    # (clamped to [1, experts per shard]); the kernel pushes the rest.
    "MOE_FUSED_EP_PUSH_SC_PREPUSH": env_int("MOE_FUSED_EP_PUSH_SC_PREPUSH", 2),
    # MOE_FUSED_EP_KERNEL_IMPL=push: run the routing-metadata exchange as a
    # TensorCore remote-DMA kernel instead of XLA's (SparseCore-offloaded)
    # all-gather, keeping it off the SparseCore queue.
    "MOE_FUSED_EP_PUSH_TC_EXCHANGE": env_bool("MOE_FUSED_EP_PUSH_TC_EXCHANGE"),
    # MOE_FUSED_EP_KERNEL_IMPL=push: keep the all-pairs barrier the expert
    # kernel runs after its transport drain. 0 drops it; the drain's exact
    # counts already cover every write a peer makes during the call.
    "MOE_FUSED_EP_PUSH_TAIL_BARRIER": env_bool(
        "MOE_FUSED_EP_PUSH_TAIL_BARRIER", default=False
    ),
    # MOE_FUSED_EP_KERNEL_IMPL=push with an expert layout: map each selected
    # expert to its replica slot with a one-hot matmul instead of two gathers.
    "MOE_FUSED_EP_PUSH_ONEHOT_SLOTS": env_bool(
        "MOE_FUSED_EP_PUSH_ONEHOT_SLOTS", default=True
    ),
    # MOE_FUSED_EP_KERNEL_IMPL=push: ship the expert kernel's result tiles
    # through its HBM contribution slab instead of straight from VMEM, so the
    # remote pushes do not hold a VMEM staging slot while the fabric drains.
    # The decode build ships from VMEM (push kernel DECODE_PUSH_TOKENS).
    "MOE_FUSED_EP_PUSH_HBM_STAGING": env_bool(
        "MOE_FUSED_EP_PUSH_HBM_STAGING", default=True
    ),
    # MOE_FUSED_EP_KERNEL_IMPL=push: how many visit positions the expert
    # kernel's own dispatch pushes run ahead of its compute (>= 1); the experts
    # per shard or more pushes every position right after the head barrier.
    "MOE_FUSED_EP_PUSH_DISPATCH_AHEAD": env_int("MOE_FUSED_EP_PUSH_DISPATCH_AHEAD", 25),
    # MOE_FUSED_EP_KERNEL_IMPL=push: build the scale slab's per-pair row
    # scales with a one-hot matmul instead of jnp.repeat.
    "MOE_FUSED_EP_PUSH_MATMUL_SCALE_REPEAT": env_bool(
        "MOE_FUSED_EP_PUSH_MATMUL_SCALE_REPEAT", default=True
    ),
    # MOE_FUSED_EP_KERNEL_IMPL=push with MOE_FUSED_EP_PUSH_TC_EXCHANGE=1: the
    # routing-exchange kernel also copies the expert-sorted activation rows
    # while it waits on its peers.
    "MOE_FUSED_EP_PUSH_EXCHANGE_ROW_GATHER": env_bool(
        "MOE_FUSED_EP_PUSH_EXCHANGE_ROW_GATHER", default=True
    ),
    # MOE_FUSED_EP_KERNEL_IMPL=push: find the expert-sorted token order with
    # two single-pass bf16 matmuls instead of a cumsum and a HIGHEST matmul.
    "MOE_FUSED_EP_PUSH_BF16_SORT_COUNTS": env_bool(
        "MOE_FUSED_EP_PUSH_BF16_SORT_COUNTS", default=True
    ),
    # MOE_FUSED_EP_KERNEL_IMPL=push: keep the run tables out of the barrier
    # that orders the SparseCore pre-push ahead of the routing plan.
    "MOE_FUSED_EP_PUSH_SLIM_PREPUSH_BARRIER": env_bool(
        "MOE_FUSED_EP_PUSH_SLIM_PREPUSH_BARRIER", default=True
    ),
    # MOE_FUSED_EP_KERNEL_IMPL=push: build the pre-push counts and the
    # kernel's remote-row count with the dispatch segments, in fewer ops.
    "MOE_FUSED_EP_PUSH_FUSED_DISPATCH_META": env_bool(
        "MOE_FUSED_EP_PUSH_FUSED_DISPATCH_META", default=True
    ),
    # MOE_FUSED_EP_KERNEL_IMPL=push: build the dispatch and shard tables in
    # one TensorCore kernel (plan_kernel.py) instead of ~50 XLA ops.
    "MOE_FUSED_EP_PUSH_TABLE_KERNEL": env_bool(
        "MOE_FUSED_EP_PUSH_TABLE_KERNEL", default=True
    ),
    # With TABLE_KERNEL=1 and EXCHANGE_ROW_GATHER=1: build the tables inside
    # the routing-exchange kernel while its row copies finish.
    "MOE_FUSED_EP_PUSH_EXCHANGE_TABLES": env_bool(
        "MOE_FUSED_EP_PUSH_EXCHANGE_TABLES", default=True
    ),
    # With TABLE_KERNEL=1: the routing plan's small tables come from the
    # table kernel too; XLA keeps only the per-pair lookups.
    "MOE_FUSED_EP_PUSH_KERNEL_PLAN_TABLES": env_bool(
        "MOE_FUSED_EP_PUSH_KERNEL_PLAN_TABLES", default=True
    ),
    # MOE_FUSED_EP_KERNEL_IMPL=push with TABLE_KERNEL=1: the SparseCore
    # pre-push carries the lightest experts instead of the heaviest; the rest
    # most rows first (1) or rising to the heaviest and falling back (2).
    # Layers with fewer than 16 local slots keep the default order.
    "MOE_FUSED_EP_PUSH_LIGHT_PREPUSH": env_int("MOE_FUSED_EP_PUSH_LIGHT_PREPUSH", 2),
    # MOE_FUSED_EP_KERNEL_IMPL=push: the expert kernel and the TensorCore
    # routing exchange open with one all-pairs barrier phase instead of two.
    "MOE_FUSED_EP_PUSH_SINGLE_BARRIER": env_bool(
        "MOE_FUSED_EP_PUSH_SINGLE_BARRIER", default=True
    ),
    # MOE_FUSED_EP_KERNEL_IMPL=push with EXCHANGE_TABLES and the in-op shared
    # expert, on layers the model tags (mark_split_exchange_moe): the routing
    # exchange is issued and waited in two calls, with the shared expert's
    # gate_up projection between them.
    "MOE_FUSED_EP_PUSH_SPLIT_EXCHANGE": env_bool(
        "MOE_FUSED_EP_PUSH_SPLIT_EXCHANGE", default=True
    ),
    # MOE_FUSED_EP_KERNEL_IMPL=push with EXCHANGE_TABLES and the in-op shared
    # expert on its fused kernel (the prefill buckets): that kernel issues the
    # routing exchange's expert-sorted row copies between its matmul windows,
    # instead of the exchange kernel after its barrier.
    "MOE_FUSED_EP_PUSH_SHARED_ROW_COPIES": env_bool(
        "MOE_FUSED_EP_PUSH_SHARED_ROW_COPIES", default=True
    ),
    # MOE_FUSED_EP_KERNEL_IMPL=push, decode steps on the split exchange with
    # the pair kernel: the expert kernel builds the per-pair tables and the
    # activation scale slab itself, behind its first weight copies, and pushes
    # every visit position (no SparseCore pre-push), its first window before
    # its head barrier into a slab the exchange start allocates. Same outputs.
    "MOE_FUSED_EP_PUSH_FUSED_PAIR_TABLES": env_bool(
        "MOE_FUSED_EP_PUSH_FUSED_PAIR_TABLES", default=True
    ),
    # MOE_FUSED_EP_PUSH_FUSED_PAIR_TABLES on the steps it serves, with the
    # chip-pair shared gate_up (MOE_FUSED_EP_PUSH_SHARED_CHIP_SPLIT): that
    # kernel runs the routing exchange's done call under its weight windows
    # and leaves the dispatch tables in HBM, which the expert kernel copies
    # into SMEM itself, its visit list first. Same outputs. Not with an expert
    # load accumulator (dynamic EPLB), which sums the exchanged counts in XLA.
    "MOE_FUSED_EP_PUSH_EXCHANGE_DONE_IN_SHARED": env_bool(
        "MOE_FUSED_EP_PUSH_EXCHANGE_DONE_IN_SHARED", default=True
    ),
    # MOE_FUSED_EP_KERNEL_IMPL=push, prefill-sized steps (the HBM-staged
    # expert kernel): a shard's rows for its own experts are read by its tiles
    # straight from the sorted rows, and their results written from VMEM into
    # the arrival buffer, instead of two HBM-to-HBM copies. Same outputs.
    "MOE_FUSED_EP_PUSH_OWN_ROWS_DIRECT": env_bool(
        "MOE_FUSED_EP_PUSH_OWN_ROWS_DIRECT", default=True
    ),
    # MOE_FUSED_EP_KERNEL_IMPL=push, prefill-sized steps: the routed rows'
    # FP8 quantization (row max, scaled convert, row relayout) as one kernel
    # reading the activations once, instead of three XLA passes. Same rows.
    "MOE_FUSED_EP_PUSH_ROWQUANT_KERNEL": env_bool(
        "MOE_FUSED_EP_PUSH_ROWQUANT_KERNEL", default=True
    ),
    # MOE_FUSED_EP_KERNEL_IMPL=push, prefill-sized steps with the rowquant
    # kernel and the fused shared expert: the same kernel also quantizes the
    # activations for the shared expert, which then reads FP8 rows instead of
    # the bf16 ones. Same outputs.
    "MOE_FUSED_EP_PUSH_SHARED_PREQUANT": env_bool(
        "MOE_FUSED_EP_PUSH_SHARED_PREQUANT", default=True
    ),
    # MOE_FUSED_EP_KERNEL_IMPL=push with four-bit expert weights, steps of
    # more than 64 tokens a shard: the expert kernel's tile heights 32/64/128
    # (kernel.PREFILL_HEIGHT_RUNGS) instead of 64/128, so lightly routed
    # experts run the 32-row body. Same outputs.
    "MOE_FUSED_EP_PUSH_PREFILL_LADDER": env_bool(
        "MOE_FUSED_EP_PUSH_PREFILL_LADDER", default=True
    ),
    # MOE_FUSED_EP_KERNEL_IMPL=push, prefill-sized steps whose fused shared
    # expert reads prequantized rows: the expert kernel runs the shared
    # expert's down projection after the shard's own visits, while it waits
    # for its peers' results, and the shared kernel stops after gate/up and
    # the row copies. Same outputs.
    "MOE_FUSED_EP_PUSH_SHARED_DOWN_IN_KERNEL": env_bool(
        "MOE_FUSED_EP_PUSH_SHARED_DOWN_IN_KERNEL", default=True
    ),
    # MOE_FUSED_EP_KERNEL_IMPL=push with the in-op FP8 shared expert, on a host
    # whose chips have two cores in the EP mesh: in steps of 16 tokens a shard
    # or a multiple of 32 up to 128, each chip's two cores split the shared
    # expert's gate_up projection (shared_expert.fp8_swiglu_gate_up_pair), each
    # streaming half of w13. Same outputs; every shard must run the same step
    # size, as the push layer's collectives already require.
    "MOE_FUSED_EP_PUSH_SHARED_CHIP_SPLIT": env_bool(
        "MOE_FUSED_EP_PUSH_SHARED_CHIP_SPLIT", default=False
    ),
    # MOE_FUSED_EP_KERNEL_IMPL=push with the in-op shared expert: the
    # activation scale-slab scatter (a SparseCore offload) is not held behind
    # the shared expert (1), nor behind the SparseCore pre-push (2), so it can
    # run while the TensorCore computes the shared expert.
    "MOE_FUSED_EP_PUSH_EARLY_SCALE_SCATTER": env_int(
        "MOE_FUSED_EP_PUSH_EARLY_SCALE_SCATTER", 2
    ),
    # MOE_FUSED_EP_KERNEL_IMPL=push: a decode-sized step builds the activation
    # scale slab with a one-hot matmul on the TensorCore instead of a
    # SparseCore scatter, which the pre-push otherwise queues behind.
    "MOE_FUSED_EP_PUSH_ONEHOT_SCALE_SLAB": env_bool(
        "MOE_FUSED_EP_PUSH_ONEHOT_SCALE_SLAB", default=True
    ),
    # MOE_FUSED_EP_KERNEL_IMPL=push with EXCHANGE_TABLES and KERNEL_PLAN_TABLES:
    # a decode-sized step's per-pair plan tables and activation scale slab come
    # from one kernel over the exchanged payload instead of ~30 XLA ops.
    "MOE_FUSED_EP_PUSH_PAIR_KERNEL": env_bool(
        "MOE_FUSED_EP_PUSH_PAIR_KERNEL", default=True
    ),
    # MOE_FUSED_EP_KERNEL_IMPL=push with EXCHANGE_TABLES and KERNEL_PLAN_TABLES:
    # a prefill-sized step's per-pair plan tables and local expert sort come
    # from two kernels instead of ~60 XLA ops and an argsort.
    "MOE_FUSED_EP_PUSH_WIDE_PAIR_KERNEL": env_bool(
        "MOE_FUSED_EP_PUSH_WIDE_PAIR_KERNEL", default=True
    ),
    # MOE_FUSED_EP_KERNEL_IMPL=push: a step of at most 64 tokens a shard combines
    # its arrivals with the one-pass decode kernel instead of XLA's epilogue.
    "MOE_FUSED_EP_PUSH_DECODE_COMBINE": env_bool(
        "MOE_FUSED_EP_PUSH_DECODE_COMBINE", default=True
    ),
    # MOE_FUSED_EP_KERNEL_IMPL=push with a replica expert layout: in a step the
    # routing exchange's copy choice does not serve (on the exchange-tables
    # path, more than push_fused_moe.layer.COPY_CHOICE_TOKENS tokens a shard),
    # a hot expert a shard routes at least this many rows to sends its odd
    # rows to the expert's copy, splitting its tiles over two owners. 0 keeps
    # every pair of those steps on its primary.
    "MOE_FUSED_EP_PUSH_COPY_SPLIT_ROWS": env_int(
        "MOE_FUSED_EP_PUSH_COPY_SPLIT_ROWS", 64
    ),
    # With MOE_FUSED_EP_PUSH_COPY_SPLIT_ROWS: a shard sends ALL its rows of a
    # hot expert it owns itself to the expert's copy, not just the odd ones,
    # since its own rows otherwise move by local HBM copies that finish behind
    # its remote pushes. Not applied on steps whose expert kernel reads own
    # rows directly (MOE_FUSED_EP_PUSH_OWN_ROWS_DIRECT): there it only costs
    # ICI bytes, and link-bound steps with several prefilling shards get
    # slower (layer bench: -11..-51 us/layer there without it, +12 on one
    # two-shard layer).
    "MOE_FUSED_EP_PUSH_COPY_SPLIT_SELF": env_bool(
        "MOE_FUSED_EP_PUSH_COPY_SPLIT_SELF", True
    ),
    # MOE_FUSED_EP_KERNEL_IMPL=push with a replica expert layout: in those
    # larger steps the routing exchange's copy choice runs too, after each
    # shard's own split, and moves a hot expert onto a copy no source routes
    # to when that evens out the owners' modelled visit times
    # (push_fused_moe.layer `large_copy_choice`). Layer bench on 1020-row real
    # routed chunks (DSv4.1, EP8): -3.3/-4.1/-3.2 us/layer at the c4/c32/c64
    # chunk mixes.
    "MOE_FUSED_EP_PUSH_LARGE_COPY_CHOICE": env_bool(
        "MOE_FUSED_EP_PUSH_LARGE_COPY_CHOICE", True
    ),
    # MOE_FUSED_EP_KERNEL_IMPL=push: run the layer's FP8 shared expert as one
    # kernel (kernels/quantized_matmul/shared_expert.py) inside the MoE op,
    # issued after the SparseCore pre-push and ahead of the expert kernel, so
    # the TensorCore computes it while the pre-push is in flight.
    "MOE_FUSED_EP_PUSH_SHARED_EXPERT": env_bool(
        "MOE_FUSED_EP_PUSH_SHARED_EXPERT", default=True
    ),
    # With MOE_FUSED_EP_PUSH_SHARED_EXPERT: the op also applies the MoE
    # runner's routed scale and adds the shared expert's output inside the
    # combine kernel, so it returns the layer's one output and the runner's
    # separate scale-and-add pass over it is gone.
    "MOE_FUSED_EP_PUSH_SHARED_ADD": env_bool(
        "MOE_FUSED_EP_PUSH_SHARED_ADD", default=True
    ),
    # Shard Kimi K3's latent-MoE down/up projections across the cores of a
    # chip instead of replicating them. They are unquantized [7168, 3584] and
    # [3584, 7168] matmuls run at full HBM bandwidth, ~22% of decode device
    # time at TP=32; halving the bytes each core reads costs two on-package
    # all-gathers per layer. Independent of TPU_MOE_HIERARCHICAL_EP.
    "TPU_LATENT_PROJ_INTRA_CHIP_TP": env_bool("TPU_LATENT_PROJ_INTRA_CHIP_TP"),
    # Slice the rotary cos_sin caches to max model len at load to
    # minimize xla layout data copy overhead. Text-only.
    "TPU_ROPE_CACHE_TRUNCATE": env_bool("TPU_ROPE_CACHE_TRUNCATE"),
    # Materialize the rotary cos_sin caches with a row-major ({1,0}) device
    # layout at load, May cost more HBM due to padding.
    "TPU_ROPE_CACHE_ROW_MAJOR": env_bool("TPU_ROPE_CACHE_ROW_MAJOR", default=False),
    "TPU_MOE_HASH_TABLE_ROW_MAJOR": env_bool(
        "TPU_MOE_HASH_TABLE_ROW_MAJOR", default=False
    ),
    # Extra token buckets added to the default list of buckets.
    "TPU_TOKEN_BUCKET_EXTRA": lambda: [
        int(v) for v in os.getenv("TPU_TOKEN_BUCKET_EXTRA", "").split(",") if v.strip()
    ],
    # Pipeline parallelism: size prefill chunks by a per-step time budget
    # instead of a token budget (core/pp_chunks.py). 0 keeps token budgets.
    "TPU_PP_DYNAMIC_CHUNKS": env_bool("TPU_PP_DYNAMIC_CHUNKS", default=True),
    # Fraction above the time of a full prefix-free step that a step may
    # take before its chunks are shortened.
    "TPU_PP_CHUNK_SLACK": lambda: float(os.getenv("TPU_PP_CHUNK_SLACK", "0.1")),
    # Enable pre-compile rotation to speed up the startup time.
    "TPU_PARALLEL_PRECOMPILE": env_bool("TPU_PARALLEL_PRECOMPILE", default=False),
    # Trade compile-boundary cleanup time for lower resident host memory.
    "TPU_RECLAIM_COMPILE_MEMORY": env_bool("TPU_RECLAIM_COMPILE_MEMORY", default=False),
    # Token-axis chunk size for the GLM-5.2 / DSv4 StreamIndex top-k kernel.
    # Cutting the flat token axis into `chunk_tokens`-sized pieces lets each
    # chunk's SparseCore top-k overlap the next chunk's TensorCore scoring.
    # Unset means unchunked: one single pass, no pipelining.
    "TPU_STREAMIDX_CHUNK_TOKENS": env_positive_int_or_none(
        "TPU_STREAMIDX_CHUNK_TOKENS"
    ),
    "TPU_SPARSE_MLA_DCP_FUSED_Q_GATHER": env_bool(
        "TPU_SPARSE_MLA_DCP_FUSED_Q_GATHER", True
    ),
    # Post-gather MoE token chunk size for communication-computation pipelining.
    # When set to 0, chunking and communication pipelining are disabled.
    "TPU_MOE_COLLECTION_CHUNK_SIZE": lambda: int(
        os.getenv("TPU_MOE_COLLECTION_CHUNK_SIZE") or "0"
    ),
    # 0 = the arithmetic device-order layout (the one every disaggregated
    # Raiden pair was verified with before #587; also the only option on a
    # torch_tpu older than 2026-08-13, which lacks the API).
    "TPU_PCP_TOPOLOGY_AWARE_MESH": lambda: os.getenv("TPU_PCP_TOPOLOGY_AWARE_MESH", "1")
    .strip()
    .lower()
    not in ("0", "false", "off", "no"),
    # Pipelined double-buffered DMA staging in ragged_kv_cache_update and fused
    # query DMA layout in RPA v3.
    "USE_RPA_PIPELINED_DMA_STAGING": lambda: env_bool("USE_RPA_PIPELINED_DMA_STAGING")()
    or env_bool("USE_PIPELINED_DMA_STAGING")(),
    "USE_PIPELINED_DMA_STAGING": lambda: env_bool("USE_PIPELINED_DMA_STAGING")()
    or env_bool("USE_RPA_PIPELINED_DMA_STAGING")(),
    # Enables the block-major KV cache layout for Raiden offloading. Bundles all
    # attention layer fragments into a single contiguous array in HBM, collapsing
    # per-block transfers from F independent DMAs into a single hardware DMA.
    # Refer to `vllm_torchtpu.offload.block_major_layout` for contract details.
    "VLLM_TPU_BLOCK_MAJOR_KV": env_bool("VLLM_TPU_BLOCK_MAJOR_KV"),
    # Evict host page cache for checkpoint weight files via posix_fadvise
    # after loading into TPU HBM.
    "TPU_EVICT_WEIGHTS_PAGE_CACHE": env_bool(
        "TPU_EVICT_WEIGHTS_PAGE_CACHE", default=False
    ),
    # KV transfer / Raiden knobs. Each getter in distributed/utils.py
    # documents what its knob does; this is the parsing and the default.
    # TCP port the KV wire transfer listens on.
    "TPU_KV_TRANSFER_PORT": env_str("TPU_KV_TRANSFER_PORT", "9100"),
    # TCP port for the out-of-band side channel.
    "TPU_SIDE_CHANNEL_PORT": env_str("TPU_SIDE_CHANNEL_PORT", "9600"),
    # Host ordinal within a multi-host slice.
    "TPU_NODE_ID": env_int("TPU_NODE_ID", 0),
    # 0 means auto; a non-zero override is clamped to tp_size downstream.
    "TPU_KV_TRANSFER_CHANNEL_NUMBER": env_int("TPU_KV_TRANSFER_CHANNEL_NUMBER", 0),
    # Request-level pull executor size; 0 means auto.
    "TPU_KV_COORD_EXECUTOR_MAX_WORKERS": env_nonnegative_int(
        "TPU_KV_COORD_EXECUTOR_MAX_WORKERS", 0
    ),
    # Channel-level pull executor size; 0 means auto.
    "TPU_KV_CHANNEL_EXECUTOR_MAX_WORKERS": env_nonnegative_int(
        "TPU_KV_CHANNEL_EXECUTOR_MAX_WORKERS", 0
    ),
    # Worker count for the stage waiter pool; 0 means auto (4).
    "TPU_KV_STAGE_WAITER_POOL_SIZE": env_nonnegative_int(
        "TPU_KV_STAGE_WAITER_POOL_SIZE", 0
    ),
    # KV-cache transfer timeout, in seconds.
    "TPU_P2P_WAIT_PULL_TIMEOUT": env_int("TPU_P2P_WAIT_PULL_TIMEOUT", 120),
    # Seconds; 0 disables the probe.
    "TPU_RAIDEN_STAGE3_STATUS_PROBE_S": env_float(
        "TPU_RAIDEN_STAGE3_STATUS_PROBE_S", 1.0
    ),
    # On by default; inline-load mode overrides it back to off.
    "TPU_RAIDEN_STAGE3_DEFERRED_SUBMIT": env_bool(
        "TPU_RAIDEN_STAGE3_DEFERRED_SUBMIT", default=True
    ),
    # Seconds, bounded by TPU_P2P_WAIT_PULL_TIMEOUT downstream.
    "TPU_RAIDEN_STAGE3_REGISTRATION_WAIT_S": env_float(
        "TPU_RAIDEN_STAGE3_REGISTRATION_WAIT_S", 30.0
    ),
    # TEST-ONLY fault injection, in seconds; 0 disables it.
    "TPU_RAIDEN_TEST_REGISTRATION_DELAY_S": env_float(
        "TPU_RAIDEN_TEST_REGISTRATION_DELAY_S", 0.0
    ),
    # Seconds; non-positive falls back to 30 downstream.
    "TPU_KV_STAGE_WAIT_TIMEOUT_SECS": env_float("TPU_KV_STAGE_WAIT_TIMEOUT_SECS", 30.0),
    # Total GB budget for the per-host shared-memory KV staging pool.
    "TPU_KV_SHM_POOL_GB": env_float("TPU_KV_SHM_POOL_GB", 128.0),
    # Optional engine namespace; sanitized at the call site.
    "TPU_KV_TRANSFER_NAMESPACE": env_str("TPU_KV_TRANSFER_NAMESPACE", ""),
    # Directory holding the per-host intra-process IPC socket.
    "TPU_IPC_SOCKET_DIR": env_str("TPU_IPC_SOCKET_DIR", "/tmp"),
    # Pre-compile KV gather/scatter executables at startup.
    "TPU_KV_WARMUP_ENABLED": env_bool("TPU_KV_WARMUP_ENABLED", default=True),
    # Seconds; 0 disables the periodic summaries.
    "TPU_KV_LATENCY_LOG_INTERVAL": env_float("TPU_KV_LATENCY_LOG_INTERVAL", 30.0),
    # mlock(2) the KV shm pool at startup.
    "TPU_KV_PIN_SHM": env_bool("TPU_KV_PIN_SHM", default=False),
    # kv_connector_extra_config.use_raiden_connector takes precedence.
    "TPU_USE_RAIDEN_CONNECTOR": env_bool("TPU_USE_RAIDEN_CONNECTOR", default=False),
    # 0 means auto-size from TPU_KV_SHM_POOL_GB, split across TP ranks.
    "TPU_RAIDEN_TRANSFER_NUM_SLOTS": env_nonnegative_int(
        "TPU_RAIDEN_TRANSFER_NUM_SLOTS", 0
    ),
    # Concurrent pool-reshard transfers to provision bounded host staging for.
    "TPU_RAIDEN_POOL_STAGING_LEASES": env_nonnegative_int(
        "TPU_RAIDEN_POOL_STAGING_LEASES", 8
    ),
    # Load remote KV before the first forward, not in a no-forward step.
    "TPU_RAIDEN_INLINE_LOAD": env_bool("TPU_RAIDEN_INLINE_LOAD", default=False),
    # Comma-separated dot-bounded module prefix names to quantize to FP8 on load.
    # Examples: QUANTIZE_ON_LOAD_PREFIXES="self_attn,shared_experts,layers.0.mlp"
    "QUANTIZE_ON_LOAD_PREFIXES": lambda: [
        p.strip()
        for p in os.getenv("QUANTIZE_ON_LOAD_PREFIXES", "").split(",")
        if p.strip()
    ],
    # Kimi K3 KDA kernel DMA and performance tuning knobs.
    "KDA_MANUAL_STATE_DMA": env_optional_bool("KDA_MANUAL_STATE_DMA"),
    "KDA_MANUAL_H0_DMA": env_optional_bool("KDA_MANUAL_H0_DMA"),
    "KDA_MANUAL_HT_DMA": env_optional_bool("KDA_MANUAL_HT_DMA"),
    "KDA_OVERLAP_H0_DMA": env_bool("KDA_OVERLAP_H0_DMA", default=True),
    "KDA_OVERLAP_HT_DMA": env_bool("KDA_OVERLAP_HT_DMA", default=True),
    "KDA_PACK_HEAD_INV": env_bool("KDA_PACK_HEAD_INV", default=True),
    "KDA_PACKED_METADATA": env_bool("KDA_PACKED_METADATA", default=True),
    "KDA_FWD_MB": env_optional_int("KDA_FWD_MB"),
    # Startup and host-side knobs. None of them change what gets compiled;
    # each is also listed in _TPU_COMPILE_ENV_IGNORED so it stays out of the
    # compile-cache key.
    # Run the real spec-decode dispatch once at startup so the first request
    # does not pay for those compiles. Off skips that warmup.
    "SPEC_WARMUP": env_bool("SPEC_WARMUP", default=True),
    # Raiden library switch, on by default. The TPU offloading connector
    # cannot run next to the raiden singleton worker, so it rejects an
    # explicit off and exports the variable as on for the raiden library.
    "RAIDEN_DISABLE_SINGLETON_WORKER": env_bool(
        "RAIDEN_DISABLE_SINGLETON_WORKER", default=True
    ),
    # The raiden library's shared-memory key, a string naming the segment
    # behind its shm-backed host pools. The TPU offloading connector cannot
    # serve those pools, so it refuses to start when the key is set at all.
    # Read raw, not through env_str: the check must see the same bytes the
    # raiden library sees, and a whitespace-only key still counts as set.
    "RAIDEN_SHM_KEY": lambda: os.getenv("RAIDEN_SHM_KEY", ""),
    # Seconds; upper bound on a scheduler-side drain of in-flight offload
    # jobs whose blocks are about to be reused.
    "VLLM_TPU_OFFLOAD_WAIT_TIMEOUT_S": env_float(
        "VLLM_TPU_OFFLOAD_WAIT_TIMEOUT_S", 30.0
    ),
    # How many times an offload save whose transfer failed is retried.
    "VLLM_TPU_OFFLOAD_SAVE_RETRIES": env_int("VLLM_TPU_OFFLOAD_SAVE_RETRIES", 1),
    # Secret for the KV-transfer IPC socket; "" derives one from the host.
    # Read raw, not through env_str: a secret's bytes must not be trimmed.
    "VLLM_TORCHTPU_IPC_KEY": lambda: os.getenv("VLLM_TORCHTPU_IPC_KEY", ""),
    # Sync the device every N tensors during sharded EP weight loading so
    # queued host copies are released; 0 disables the periodic sync.
    "TPU_SHARDED_LOAD_SYNC_EVERY": env_int("TPU_SHARDED_LOAD_SYNC_EVERY", 512),
    # Dequantize and pad MXFP4 expert weights on the TPU, where they already
    # sit after loading, instead of round-tripping them through host memory.
    "VLLM_TPU_MXFP4_DEVICE_DEQUANT": env_bool("VLLM_TPU_MXFP4_DEVICE_DEQUANT", True),
    # Log the PCP sequence layout window on every step.
    "VLLM_TPU_DEBUG_PCP_LAYOUT": env_bool("VLLM_TPU_DEBUG_PCP_LAYOUT"),
    # Added to every worker's local rank when it binds to a physical chip.
    # worker/tpu_rank_binding.py reads it from the env mapping it is given.
    "TPU_LOCAL_RANK_OFFSET": env_int("TPU_LOCAL_RANK_OFFSET", 0),
    # Same offset for the legacy worker init path; debug only.
    "DEBUG_TPU_LOCAL_RANK_OFFSET": env_int("DEBUG_TPU_LOCAL_RANK_OFFSET", 0),
    # First slicebuilder port; each chip on a host takes base + local rank.
    "TORCH_TPU_BASE_PORT": env_int("TORCH_TPU_BASE_PORT", 8070),
    # TCPStore port for the mp multihost rendezvous; unset means the vLLM
    # coordination port plus one.
    "TORCH_TPU_MP_RENDEZVOUS_PORT": env_optional_int("TORCH_TPU_MP_RENDEZVOUS_PORT"),
    # Directory for the on-disk TorchTPU compilation cache; read raw because
    # env_override.py copies it verbatim into the TORCH_TPU_INTERNAL_* vars.
    "TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT": lambda: os.getenv(
        "TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT", ""
    ),
    # SparseCore offload threshold in bytes; None means "auto" and
    # env_override.py resolves it from the chip family. 0 sets no flag.
    "SC_ALLREDUCE_ALLGATHER_OFFLOAD_MIN_BYTES": env_nonnegative_int_or_auto(
        "SC_ALLREDUCE_ALLGATHER_OFFLOAD_MIN_BYTES"
    ),
    # Enables steady-state fast path token substitution (direct device slicing
    # and persistent index caching) in TPUModelRunner._apply_async_token_substitution.
    "VLLM_TPU_FAST_TOKEN_SUBSTITUTION": env_bool("VLLM_TPU_FAST_TOKEN_SUBSTITUTION"),
    # API server: tokenize chat prompts piecewise between added tokens and
    # cache message-body pieces across turns (segment_tokenize.py). Exact;
    # falls back to full tokenization for ineligible tokenizers/requests.
    # The id lists it produces skip vLLM's vocabulary validation.
    "VLLM_TPU_SEGMENT_TOKENIZE": env_bool("VLLM_TPU_SEGMENT_TOKENIZE"),
    # Token budget of that cache (~12 B/token: id pointers plus piece text).
    "VLLM_TPU_SEGMENT_TOKENIZE_CACHE_TOKENS": env_int(
        "VLLM_TPU_SEGMENT_TOKENIZE_CACHE_TOKENS", 33554432
    ),
    # Recent prompts whose ids a new prompt reuses up to the last added token
    # they share (segment_tokenize.py). 0 keeps no prompts: every prompt is
    # split and looked up piece by piece.
    "VLLM_TPU_SEGMENT_TOKENIZE_PREFIX_PROMPTS": env_int(
        "VLLM_TPU_SEGMENT_TOKENIZE_PREFIX_PROMPTS", 0
    ),
    # Send the engine core a prompt that extends one it holds as the ids past
    # it (delta_prompt_ids.py). Same prompt rebuilt. Needs the prefix reuse above.
    "VLLM_TPU_DELTA_PROMPT_IDS": env_bool("VLLM_TPU_DELTA_PROMPT_IDS"),
    # API server: prime each request's decode stream with the shortest prompt
    # suffix of 4 to 23 tokens that decodes to whole characters, instead of
    # the whole prompt (detok_prime_suffix.py). Same text out. A rollout
    # switch: remove it and keep the patch on once serving runs confirm it.
    "VLLM_TPU_DETOK_PRIME_SUFFIX": env_bool("VLLM_TPU_DETOK_PRIME_SUFFIX"),
    # API server: worker threads of the renderer pool that runs chat templates
    # and tokenization (renderer_workers.py). 0 keeps vLLM's value
    # (--renderer-num-workers, default 1).
    "VLLM_TPU_RENDERER_NUM_WORKERS": env_nonnegative_int(
        "VLLM_TPU_RENDERER_NUM_WORKERS", 0
    ),
    # Engine core: send a resumed request's token list to the workers cut to
    # the ids the runner reads (tpu_multiproc_executor.py). Same inputs built.
    "VLLM_TPU_TRIM_RESUMED_TOKEN_IDS": env_bool("VLLM_TPU_TRIM_RESUMED_TOKEN_IDS"),
    # Run an MTP draft's loop steps 1..K-1 as one compiled program
    # (spec_decode/mtp_fused_loop.py). Off by default: one program per step.
    # TODO: support the two cases that still take the per-step loop:
    #   - GLM-5.2 / Gemma-4 MTP: IndexShare's per-chunk top-k restore, and a
    #     KV-sharing draft's fixed positions and seq_lens.
    #   - EP-DP lockstep: run_dp_dummy_draft only replays the per-step
    #     collective trace.
    "VLLM_TPU_FUSED_DRAFT_LOOP": env_bool("VLLM_TPU_FUSED_DRAFT_LOOP"),
    # Every TorchTPU-compiled graph calls its split GraphModule and compiled
    # pieces' forward directly when no nn.Module hook could run
    # (compilation/split_direct_call.py).
    "VLLM_TPU_SPLIT_DIRECT_CALL": env_bool("VLLM_TPU_SPLIT_DIRECT_CALL"),
    # The DeepSeek-V4.1 stages call their compiled code without vLLM's and
    # Dynamo's per-call wrappers (compilation/module_direct_call.py).
    "VLLM_TPU_MODULE_DIRECT_CALL": env_bool("VLLM_TPU_MODULE_DIRECT_CALL"),
    # Workers: call a compiled stage's program with its parameters and buffers read
    # once instead of re-gathering every graph input through Dynamo's bytecode on
    # each call (compilation/stage_fast_call.py), on vLLM's path and on
    # VLLM_TPU_MODULE_DIRECT_CALL's. Same program, same inputs. Needs vLLM's
    # VLLM_USE_BYTECODE_HOOK (on by default), and parameters and buffers that
    # are never rebound after a stage's first call (checked every 4096 calls).
    "VLLM_TPU_STAGE_FAST_CALL": env_bool("VLLM_TPU_STAGE_FAST_CALL"),
    # Workers: once warmup is done, keep each variable of this module as a
    # module attribute from its first read on (`freeze_reads`), so hot host
    # paths stop re-parsing os.environ on every step. Nothing changes the
    # environment after warmup.
    "VLLM_TPU_FREEZE_ENV_READS": env_bool("VLLM_TPU_FREEZE_ENV_READS", True),
    # Workers: sys.setswitchinterval after warmup, in microseconds; 0 keeps
    # Python's 5000. The step thread shares the GIL with helper threads (the
    # async output thread serializing the previous step's output, the Engram
    # gather pool); a shorter interval hands it back sooner when one of them
    # holds it.
    "VLLM_TPU_WORKER_GIL_SWITCH_INTERVAL_US": env_nonnegative_int(
        "VLLM_TPU_WORKER_GIL_SWITCH_INTERVAL_US", 200
    ),
    # Chunk the vision encoder over video frames to bound peak VMEM: encode at
    # most this many patches (t*h*w) per vision forward, then concatenate the
    # per-chunk outputs. 0 disables (encode the whole video in one batch).
    "MM_ENCODER_FRAME_CHUNK_PATCH_SIZE": env_nonnegative_int(
        "MM_ENCODER_FRAME_CHUNK_PATCH_SIZE", 0
    ),
    # How the Python cyclic collector is run while serving (gc_policy.py).
    # 'freeze' takes the post-warmup heap out of its reach and replaces
    # automatic collection with one explicit collection every
    # TPU_GC_COLLECT_EVERY DP-coordinated steps, which every rank reaches
    # together; 0 never collects. 'default' leaves CPython's own cadence.
    "TPU_GC_POLICY": env_with_choices("TPU_GC_POLICY", "freeze", ["default", "freeze"]),
    "TPU_GC_COLLECT_EVERY": env_nonnegative_int("TPU_GC_COLLECT_EVERY", 500),
    # Log every cyclic collection of 2 ms or more in the model runner and the
    # engine core (generation, duration, wall-clock ns), to line stalls up
    # with collections in the step records. Independent of TPU_GC_POLICY.
    "TPU_GC_TRACE": env_bool("TPU_GC_TRACE", default=False),
    # SrptPrefillScheduler: consecutive steps a running prefill chunk may go
    # without getting one KV block of tokens (or all the room the step's
    # decodes leave, when less; a step decodes fill does not count) before it
    # moves ahead of the other prefill chunks and is no longer held (0
    # disables hold-back).
    # Prefixed with VLLM_ so vLLM's Ray worker env propagation
    # copies it automatically to DP/Ray engine-core actors.
    "VLLM_TPU_SRPT_MAX_CONSECUTIVE_HOLDS": env_nonnegative_int(
        "VLLM_TPU_SRPT_MAX_CONSECUTIVE_HOLDS", 8
    ),
    # SrptPrefillScheduler: cap each step's token budget by the smoothed
    # server-wide request load (core/dp_load_budget.py); the TPU platform also
    # lowers a larger max_num_batched_tokens, given or default, to the base
    # budget the levels were calibrated with. 0 keeps max_num_batched_tokens
    # as configured, at every load.
    "VLLM_TPU_SRPT_LOAD_BUDGET": env_bool("VLLM_TPU_SRPT_LOAD_BUDGET", default=True),
    # SrptPrefillScheduler with its step budget by load: while no load level
    # caps the step and the smoothed server-wide load is at least
    # VLLM_TPU_SRPT_PACE_MIN_LOAD, a running prefill chunk of a prompt with
    # more than this many tokens left to compute runs only on the DP group's
    # prefill-cadence steps (every PACE_INTERVAL-th lockstep step, which the
    # TPU platform sets), so its chunks no longer run back to back. 0 turns
    # pacing off. Calibrated on DeepSeek-V4.1 AgentX, DP8 on one 2x2x1 host,
    # where the smoothed load is above 10 half the time at client
    # concurrency 64 and 4 % of the time at 32 (a replay of 32 lost p90
    # interactivity with pacing from load 8). With paced chunks joining steps
    # that carry prefill anyway (VLLM_TPU_SRPT_PACE_JOIN), a replay of 64 (at a
    # 12-step cadence) put p90 interactivity at +2.5 % for 8192 against 16384,
    # and p90 time to first token at +27 % for 4096. A --prefill-schedule-interval
    # given with this scheduler sets the pacing cadence instead of vLLM's
    # deferral of every prefill; it cannot turn pacing off.
    "VLLM_TPU_SRPT_PACE_TOKENS": env_nonnegative_int(
        "VLLM_TPU_SRPT_PACE_TOKENS", 8192
    ),
    "VLLM_TPU_SRPT_PACE_MIN_LOAD": env_nonnegative_float(
        "VLLM_TPU_SRPT_PACE_MIN_LOAD", 10.0
    ),
    # With VLLM_TPU_SRPT_PACE_TOKENS: an off-cadence step that carries another
    # prompt's chunk anyway (on this rank, or on another rank by the load
    # board) runs the paced chunks too, instead of holding them for the next
    # cadence step. 0 holds them on every off-cadence step.
    "VLLM_TPU_SRPT_PACE_JOIN": env_bool("VLLM_TPU_SRPT_PACE_JOIN", default=True),
    # Data-parallel engine choice (core/dp_prompt_backlog.py): engines
    # publish their pending prompt tokens, and the front end moves a request
    # off vLLM's choice when that engine's pending prompt tokens exceed the
    # least backlogged engine's by more than MARGIN times the prompt.
    "VLLM_TPU_DP_PROMPT_BACKLOG": env_bool("VLLM_TPU_DP_PROMPT_BACKLOG", default=False),
    "VLLM_TPU_DP_PROMPT_BACKLOG_MARGIN": env_nonnegative_float(
        "VLLM_TPU_DP_PROMPT_BACKLOG_MARGIN", 1.0
    ),
    # Data-parallel front end: send a request to the least loaded engine that
    # took its longest remembered prompt prefix (core/dp_prefix_affinity.py),
    # so that engine's prefix cache serves it, unless that engine is more than
    # LOAD_MARGIN requests busier than the least loaded one. Leaving the holder
    # recomputes the whole conversation on another engine, while a few more
    # requests in flight cost the holder little, so the default (8) tolerates
    # several requests of imbalance before it gives up the prefix cache.
    "VLLM_TPU_DP_PREFIX_AFFINITY": env_bool(
        "VLLM_TPU_DP_PREFIX_AFFINITY", default=False
    ),
    "VLLM_TPU_DP_PREFIX_AFFINITY_CHUNK_TOKENS": env_int(
        "VLLM_TPU_DP_PREFIX_AFFINITY_CHUNK_TOKENS", 4096
    ),
    "VLLM_TPU_DP_PREFIX_AFFINITY_LOAD_MARGIN": env_int(
        "VLLM_TPU_DP_PREFIX_AFFINITY_LOAD_MARGIN", 8
    ),
    "VLLM_TPU_DP_PREFIX_AFFINITY_TABLE_SIZE": env_int(
        "VLLM_TPU_DP_PREFIX_AFFINITY_TABLE_SIZE", 65536
    ),
    # From this smoothed server-wide request load on (running plus waiting,
    # summed over the DP engines), the prefix holder is kept however far past
    # LOAD_MARGIN it is (core/dp_prefix_affinity.py); 0 applies LOAD_MARGIN at
    # every load. The default is the SRPT step budget's 128-token level
    # (core/dp_load_budget.py LEVELS). On DeepSeek-V4.1 AgentX, DP8 on one
    # 2x2x1 host, that load stays below 29 up to client concurrency 64, where a
    # holder is almost never past the margin, and is above 32 most of the time
    # from 128 on, where up to 40% of held requests are.
    "VLLM_TPU_DP_PREFIX_AFFINITY_STICKY_LOAD": env_nonnegative_float(
        "VLLM_TPU_DP_PREFIX_AFFINITY_STICKY_LOAD", 32.0
    ),
    # Keep the prefix holder past LOAD_MARGIN while its pending prompt tokens
    # exceed the least backlogged engine's by at most the remembered prefix
    # (needs VLLM_TPU_DP_PROMPT_BACKLOG; core/dp_prefix_affinity.py).
    "VLLM_TPU_DP_PREFIX_AFFINITY_BACKLOG_GUARD": env_bool(
        "VLLM_TPU_DP_PREFIX_AFFINITY_BACKLOG_GUARD"
    ),
    # Engine core, SWA bounded replay: keep the sliding-window pages before each
    # prompt's last block boundary, so the next turn's prefix hit there adopts
    # them and skips the replay (core/prefix_swa_tail.py). Inert without
    # replaying KV cache groups.
    "VLLM_TPU_PREFIX_KEEP_SWA_TAIL": env_bool(
        "VLLM_TPU_PREFIX_KEEP_SWA_TAIL", default=True
    ),
    # SrptPrefillScheduler with its step budget by load: from this smoothed
    # server-wide request load on (core/dp_load_budget.py, the load
    # VLLM_TPU_DP_PREFIX_AFFINITY_STICKY_LOAD reads), SWA tails are neither
    # stored nor adopted, until the load falls below 3/4 of it; 0 keeps them
    # at every load. Calibrated on one configuration only, like the load
    # levels: on DeepSeek-V4.1 AgentX, DP8 on one 2x2x1 host, kept tails save
    # the replay up to client concurrency 64 but lower the prefix-cache hit
    # rate of the saturated, prefill-bound server above it.
    "VLLM_TPU_PREFIX_SWA_TAIL_MAX_LOAD": env_nonnegative_float(
        "VLLM_TPU_PREFIX_SWA_TAIL_MAX_LOAD", 32.0
    ),
    # SrptPrefillScheduler with its step budget by load and prefix caching:
    # from this smoothed server-wide request load on (the load
    # VLLM_TPU_PREFIX_SWA_TAIL_MAX_LOAD reads), a finished request's cached
    # blocks from the one holding its first generated token on go to the head
    # of the free queue, evicted before any prompt block, until the load falls
    # below 3/4 of it (core/decode_first_eviction.py); 0 keeps vLLM's order at
    # every load. For clients that never send the output back verbatim (a
    # reasoning model's template drops past thinking), where eviction binds:
    # on DeepSeek-V4.1 AgentX, DP8 on one 2x2x1 host, above client
    # concurrency 64.
    "VLLM_TPU_EVICT_DECODE_FIRST_MIN_LOAD": env_nonnegative_float(
        "VLLM_TPU_EVICT_DECODE_FIRST_MIN_LOAD", 32.0
    ),
    # SrptPrefillScheduler with its step budget by load and prefix caching:
    # from this smoothed server-wide request load on, the cached prefix of
    # every waiting request is moved to the most recently used end of the free
    # queue when it arrives and every 30 s while it waits, so requests admitted
    # ahead of it do not evict it, until the load falls below 3/4 of it
    # (core/waiting_prefix_refresh.py); 0 never moves it. Where requests queue
    # longer than cached blocks survive: on DeepSeek-V4.1 AgentX, DP8 on one
    # 2x2x1 host, from client concurrency 256.
    "VLLM_TPU_PREFIX_REFRESH_MIN_LOAD": env_nonnegative_float(
        "VLLM_TPU_PREFIX_REFRESH_MIN_LOAD", 128.0
    ),
}


def __getattr__(name: str) -> Any:
    """
    Gets environment variables lazily.

    NOTE: After enable_envs_cache() invocation (which triggered after service
    initialization), all environment variables will be cached. Workers call
    freeze_reads() after warmup, which replaces this function with one that
    keeps each first read as a module attribute.
    """
    if name in environment_variables:
        return environment_variables[name]()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def enable_envs_cache() -> None:
    """
    Enables caching of environment variables by wrapping the module's __getattr__
    function with functools.cache(). This improves performance by avoiding
    repeated re-evaluation of environment variables.

    NOTE: This should be called after service initialization. Once enabled,
    environment variable values are cached and will not reflect changes to
    os.environ until the process is restarted.
    """
    # Tag __getattr__ with functools.cache
    global __getattr__
    __getattr__ = functools.cache(__getattr__)

    # Cache all environment variables
    for key in environment_variables:
        __getattr__(key)


def freeze_reads() -> None:
    """From now on keep each variable's first read as a module attribute.

    Later reads are plain attribute lookups that never reach `__getattr__`.
    Values stay lazy: a variable is parsed on its first read after the call,
    as before, so one never read is never parsed and a malformed one raises
    where it did. For a process that has finished setting its environment.
    """
    module = sys.modules[__name__]
    if getattr(module.__dict__.get("__getattr__"), "_keeps_reads", False):
        return

    def _read_and_keep(name: str) -> Any:
        if name in environment_variables:
            value = environment_variables[name]()
            setattr(module, name, value)
            return value
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    _read_and_keep._keeps_reads = True  # type: ignore[attr-defined]
    module.__getattr__ = _read_and_keep  # type: ignore[attr-defined]


def __dir__() -> list[str]:
    return list(environment_variables.keys())
