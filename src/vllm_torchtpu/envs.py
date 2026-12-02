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

import functools
import math
import os
import sys
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    TPU_ATTN_MOE_OVERLAP: bool = False
    TPU_K3_SP_PREFILL: bool = False
    TPU_DCP_MLA_TOPK_CAP: int = 0
    TPU_DCP_MLA_TOPK_CAP_CHUNK: int = 256
    TPU_DCP_LSE_MERGE_A2A: bool = False
    TPU_DCP_LSE_MERGE_A2A_MAX_TOKENS: int = 64
    TPU_DCP_RS_OUT_PRECISION: bool = True
    TPU_MLA_SPARSE_SPLIT_Q: bool = False
    JAX_PLATFORMS: str = ""
    TPU_ACCELERATOR_TYPE: str | None = None
    TPU_NAME: str | None = None
    TPU_LIBRARY_PATH: str | None = None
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
    TPU_FP8_LINEAR_W8A16_MAX_ROWS: int = 0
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
    TPU_MOE_SEQUENCE_PARALLEL: bool = False
    TPU_MOE_OWNER_OUTPUT_MODE: str = "off"
    TPU_MOE_DENSE_EXPERT_THRESHOLD: int = 0
    TPU_MINIMAX_M3_FP8_LINEARS: bool = True
    TPU_MINIMAX_M3_SP_MODE: str = "off"
    TPU_MINIMAX_M3_SP_MIN_TOKENS: int = 4096
    TPU_MINIMAX_M3_SP_FP8_GATHER: bool = False
    TPU_MINIMAX_M3_SP_FP8_ATTN_GATHER: bool = False
    TPU_MINIMAX_M3_SP_FUSED_NORM: bool = False
    TPU_MINIMAX_M3_FUSED_RESIDUAL_AR: int = 0
    TPU_MINIMAX_M3_FUSED_RESIDUAL_AR_E4M3: bool = False
    TPU_MINIMAX_M3_FUSED_RESIDUAL_AR_QKV: bool = False
    TPU_MINIMAX_M3_FUSED_RESIDUAL_AR_FOLD: bool = False
    TPU_MINIMAX_M3_SP_E4M3_QKV: bool = False
    TPU_MINIMAX_M3_SP_A2A_OPROJ: str = "off"
    TPU_MINIMAX_M3_SP_A2A_E4M3: bool = False
    TPU_MINIMAX_M3_SP_A2A_OPROJ_MIN_TOKENS: int = 0
    TPU_MINIMAX_M3_SP_FFN_PIECES: int = 1
    TPU_MOE_TC_COMBINE_PIECES: int = 1
    TPU_MINIMAX_M3_SP_ATTN_PIECES: bool = False
    TPU_MINIMAX_M3_SP_FFN_GATHER_PIECES: bool = True
    TPU_MINIMAX_M3_SP_DENSE_FFN_PER_PIECE: bool = False
    TPU_MINIMAX_M3_SP_SHARD_ROUTER: bool = True
    TPU_TP_PALLAS_SMALL_ALL_GATHER: bool = False
    TPU_MINIMAX_M3_SP_HALVES: bool = False
    TPU_MINIMAX_M3_SP_FFN_PIECES_MIN_TOKENS: int = 4096
    TPU_MINIMAX_M3_MSA_WIDE_TILES: str = "off"
    TPU_MINIMAX_M3_MSA_PAGE_MAJOR: str = "on"
    TPU_MINIMAX_M3_FP8_DRAFT_LINEARS: bool = True
    TPU_MOE_DENSE_FP4_MAX_TOKENS: int = 16
    TPU_MOE_DENSE_FP4_SPARSE_MAX_TOKENS: int = 0
    TPU_MOE_DENSE_FP4_SHARED: bool = False
    TPU_MOE_DENSE_FP4_FUSED_ROUTING: bool = True
    TPU_MOE_DENSE_FP4_SPARSE_FUSED_ROUTING: bool = True
    TPU_MINIMAX_M3_SP_E4M3_SHARED: bool = True
    TPU_MOE_SHARED_MODEL_SIDE_MIN_TOKENS: int = 0
    TPU_MOE_DUAL_LAYOUT_MAX_TOKENS: int = 0
    TPU_GMM_FP8_W8A8: bool = False
    FUSED_MOE_DECODE_KERNEL: bool = False
    FUSED_MOE_DECODE_KERNEL_MAX_TOKENS: int = 256
    TPU_MOE_SINGLE_SORT: bool = True
    TPU_MOE_COUNTING_SORT: bool = True
    TPU_MOE_BOUNDED_ONEHOT: bool = True
    USE_MOE_TP_DECODE_KERNEL: bool = False
    TPU_TP_PALLAS_ALL_REDUCE_MAX_BYTES: int = 0
    TPU_TP_PAIR_ALL_REDUCE_MAX_BYTES: int = 0
    TPU_TP_PAIR_REDUCE_SCATTER_MIN_BYTES: int = 0
    TPU_TP_PAIR_REDUCE_SCATTER_WIRE: str = "bf16"
    TPU_MOE_TC_COMBINE: bool = False
    TPU_MOE_PAIR_COMBINE: bool = False
    RAGGED_GATHER_REDUCE_VERSION: str = "v2"
    USE_PHASED_PROFILER: bool = False
    TPU_KERNEL_ITER_MODE: bool = False
    TPU_KERNEL_RELOAD_MODULES: str = ""
    TPU_GREEDY_TOP_TOKENS: bool = False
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
    TPU_GDN_QKVZ_KERNEL_LAYOUT: bool = False
    TPU_ENABLE_GDN_DYNAMIC_TILING: bool = False
    TPU_MOE_SKIP_PADDED_TOKENS: bool = False
    TPU_MOE_HIERARCHICAL_EP: bool = False
    TPU_MOE_ROUTER_TOPK: str = "rowmax"
    TPU_MOE_TOPK_WEIGHTS_FLOAT32: bool = False
    USE_MOE_FUSED_EP_KERNEL: bool = False
    MOE_FUSED_EP_KERNEL_IMPL: str | None = None
    MOE_FUSED_EP_ENABLE_W4A8: bool = False
    MOE_FUSED_EP_KERNEL_MIN_TOKENS: int = 1024
    MOE_FUSED_EP_V2_SHARDED_PLAN: bool = False
    MOE_FUSED_EP_SORTED_GATHER: bool = False
    MOE_FUSED_EP_V2_HEIGHT_RUNGS_OVERRIDE: int = 0
    TPU_LATENT_PROJ_INTRA_CHIP_TP: bool = False
    TPU_DSV4_ATTN_INTRA_CHIP_TP: bool = False
    TPU_TOKEN_BUCKET_EXTRA: list[int] = []
    TPU_TOKEN_BUCKET_LINEAR: bool = False
    TPU_PP_DYNAMIC_CHUNKS: bool = True
    TPU_PP_CHUNK_SLACK: float = 0.1
    TPU_PP_LAZY_PUSH: bool = False
    TPU_PP_HANDOFF: str = "wave"
    TPU_PP_RING_DEPTH: int = 2
    TPU_ROPE_CACHE_TRUNCATE: bool = False
    TPU_ROPE_CACHE_ROW_MAJOR: bool = False
    TPU_MOE_HASH_TABLE_ROW_MAJOR: bool = False
    TPU_PARALLEL_PRECOMPILE: bool = False
    TPU_PRECOMPILE_BIGGEST_FIRST: bool = False
    TPU_PRECOMPILE_PEER_REPLAY: bool = False
    TPU_PRECOMPILE_PEER_WAIT_S: float = 600.0
    TPU_PRECOMPILE_TRACE_FIRST: bool = False
    TPU_STREAMIDX_CHUNK_TOKENS: int | None = None
    TPU_SPEC_STATIC_VERIFY: bool = True
    TPU_SPEC_SYNTHETIC_ONE_ROW_VERIFY: bool = True
    TPU_DRAFT_BUCKET_STEP: int = 32
    TPU_SPEC_SYNTHETIC_ROW_SPLIT: bool = True
    TPU_SPEC_SYNTHETIC_ROW_SPLIT_MIN_ROWS: int = 1
    TPU_DFLASH_FUSED_KV_INPUTS: bool = False
    TPU_DFLASH_WARM_INPUT_BUCKETS: bool = False
    TPU_ASYNC_FUSED_SUBSTITUTE_DRAFTS: bool = False
    TPU_SPEC_SYNTHETIC_FUSED_VERIFY: bool = False
    TPU_SPEC_SYNTHETIC_KEYED_UNIFORMS: bool = False
    TPU_DSPARK_REPLICATED_EMBED: bool = False
    TPU_DSPARK_MARKOV_KERNEL: bool = True
    TPU_DSPARK_FUSED_MLP: str = "0"
    TPU_DRAFT_DCP_PAIR_MERGE: bool = False
    TPU_DRAFT_DCP_PAIR_MERGE_BLOCK: bool = False
    TPU_SAMPLER_TOP_P_KERNEL: bool = True
    TPU_FP8_LM_HEAD: bool = False
    TPU_DCP_INDEXER_A2A_MERGE: bool = False
    TPU_DCP_INDEXER_A2A_MIN_TOKENS: int = 64
    TPU_STREAMIDX_SMALL_BUCKET_BQ: int | None = None
    TPU_STREAMIDX_SMALL_BUCKET_BKVP: int | None = None
    TPU_STREAMIDX_SMALL_BUCKET_TOKENS: int = 64
    VLLM_TPU_INDEXER_KV_CACHE_MODE: str = "sal"
    TPU_SPARSE_MLA_DCP_FUSED_Q_GATHER: bool = True
    TPU_SPARSE_MLA_CHUNK_TOKENS: int | None = None
    TPU_MOE_COLLECTION_CHUNK_SIZE: int = 0
    TPU_MOE_FP8_ALL_GATHER: bool = False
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
    TPU_RAIDEN_STAGE3_REGISTER_AHEAD: bool = True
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
    RAIDEN_STORAGE_PATH: str = ""
    RAIDEN_STORAGE_TYPE: str = ""
    RAIDEN_STORAGE_CAPACITY_GB: str = ""
    RAIDEN_STORAGE_PROPERTIES: str = ""
    EXPERIMENTAL_RAIDEN_STORAGE_SKIP_PARALLELISM_CHECK: bool = False
    VLLM_TPU_OFFLOAD_WAIT_TIMEOUT_S: float = 30.0
    VLLM_TPU_OFFLOAD_SAVE_RETRIES: int = 1
    VLLM_TPU_OFFLOAD_MAX_INFLIGHT_LOAD_MIB: int = 128
    VLLM_TPU_OFFLOAD_MAX_INFLIGHT_STORE_MIB: int = 64
    VLLM_TPU_OFFLOAD_MAX_INFLIGHT_LOAD_RUNS: int = 0
    VLLM_TPU_OFFLOAD_CONTIGUOUS_ALLOC_SCAN_FACTOR: int = 3
    VLLM_TPU_DISABLE_EAGLE_BLOCK_DROP: bool = False
    VLLM_TORCHTPU_IPC_KEY: str = ""
    TPU_SHARDED_LOAD_SYNC_EVERY: int = 512
    VLLM_TPU_MXFP4_DEVICE_DEQUANT: bool = True
    VLLM_TPU_DEBUG_PCP_LAYOUT: bool = False
    TPU_LOCAL_RANK_OFFSET: int = 0
    VLLM_TPU_DEVICE_ORDER: str = ""
    DEBUG_TPU_LOCAL_RANK_OFFSET: int = 0
    TORCH_TPU_BASE_PORT: int = 8070
    TORCH_TPU_MP_RENDEZVOUS_PORT: int | None = None
    VLLM_TPU_FAST_TOKEN_SUBSTITUTION: bool = False
    VLLM_TPU_SEGMENT_TOKENIZE: bool = False
    VLLM_TPU_SEGMENT_TOKENIZE_CACHE_TOKENS: int = 33554432
    VLLM_TPU_SEGMENT_TOKENIZE_PREFIX_PROMPTS: int = 0
    VLLM_TPU_DETOK_PRIME_SUFFIX: bool = False
    VLLM_TPU_FUSED_DRAFT_LOOP: bool = False
    VLLM_TPU_CPU_PIN: str = "off"
    TPU_SAMPLER_TOPK_CANDIDATES: int = 0
    MM_ENCODER_FRAME_CHUNK_PATCH_SIZE: int = 0
    VLLM_TPU_STATIC_POOLER: bool = True
    VLLM_TPU_POOLING_KV_CACHE_TOKENS: int = -1
    VLLM_TPU_SRPT_MAX_CONSECUTIVE_HOLDS: int = 8
    VLLM_TPU_SRPT_ATTN_WORK_CAP: int = 0
    VLLM_TPU_SRPT_ATTN_TILE_TOKENS: int = 32
    VLLM_TPU_PREFILL_SPACING_FRAC: float = 0.5
    VLLM_TPU_PREFILL_SPACING_MIN_TOKENS: int = 8192
    VLLM_TPU_PREFILL_TPOT_TARGET_MS: float = 0.0
    VLLM_TPU_PREFILL_TPOT_MAX_HOLD_S: float = 10.0
    VLLM_TPU_PREFILL_TPOT_PRICED: bool = False
    VLLM_TPU_PREFILL_TPOT_FIT_HORIZON: float = 1.0
    VLLM_TPU_PREFILL_TPOT_HOLD_HORIZON: float = 1.0
    VLLM_TPU_PREFILL_TPOT_MAX_WAIT_S: float = 0.0
    VLLM_TPU_PREFILL_TPOT_PROJECT_MEAN: bool = False
    VLLM_TPU_PREFILL_SPACING_SLACK_HORIZON: float = 0.0
    VLLM_TPU_OFFLOAD_TOUCH_ON_FINISH: bool = False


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
DEFAULT_INDEXER_KV_CACHE_MODE = "sal"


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
    # Qwen3.5 MoE at TP > 1: reduce-scatter the attention output, run the
    # post-attention norm and router gate on the token shard, and fold the
    # attention partial sum into the MoE all-reduce. Default MoE path only.
    "TPU_ATTN_MOE_OVERLAP": env_bool("TPU_ATTN_MOE_OVERLAP", default=False),
    # Opt in to K3 TP32/EP32 sequence-parallel prefill.
    "TPU_K3_SP_PREFILL": env_bool("TPU_K3_SP_PREFILL", default=False),
    # DCP sparse MLA (SparseCore cache layout): gather and attend this many
    # top-k slots per token instead of all `topk`; tokens owning more are
    # recomputed exactly in-kernel over all their windows
    # (`sparse_ragged_paged_attention(topk_cap=...)`). Opt-in; 0 = off.
    "TPU_DCP_MLA_TOPK_CAP": env_int("TPU_DCP_MLA_TOPK_CAP", 0),
    # Gather/attention chunk (query tokens) of the capped path: fewer, larger
    # chunks amortise the per-chunk calls; each chunk's static gather buffer
    # is chunk * topk rows (~335 MB at 256), of which only the live windows
    # are written.
    "TPU_DCP_MLA_TOPK_CAP_CHUNK": env_int("TPU_DCP_MLA_TOPK_CAP_CHUNK", 256),
    # Opt in to the all-to-all DCP MLA lse merge for decode-sized steps.
    "TPU_DCP_LSE_MERGE_A2A": env_bool("TPU_DCP_LSE_MERGE_A2A", default=False),
    # Largest step (tokens) that uses it; above this, the reduce-scatter is
    # faster. Only the backbone uses the all-to-all; the MTP drafter, traced
    # once for every bucket, always takes the reduce-scatter.
    "TPU_DCP_LSE_MERGE_A2A_MAX_TOKENS": env_int("TPU_DCP_LSE_MERGE_A2A_MAX_TOKENS", 64),
    # Backbone MLA merge: reduce-scatter the weighted outputs in the output's
    # precision (bf16), half f32's bytes. MTP drafter stays f32; 0 = f32.
    "TPU_DCP_RS_OUT_PRECISION": env_bool("TPU_DCP_RS_OUT_PRECISION", default=True),
    # Sparse MLA split q (`sparse_ragged_paged_attention(q_pe=...)`): hand
    # q_nope and q_pe to the kernel as separate operands. The kernel joins
    # them in VMEM and its output aliases q_nope (512 wide), instead of the
    # caller materialising a concat the wrapper pads to [T, H, 640]. Where the
    # caller also needs the log-sum-exp (DCP), it is exported lane-dense as
    # f32[T, H] (`lse_lane_dense=True`) instead of f32[T, H, 1], whose
    # lane-padded tiles cost a broadcast init, a relayout copy and padded
    # copies through the LSE merge. Bit-identical outputs.
    "TPU_MLA_SPARSE_SPLIT_Q": env_bool("TPU_MLA_SPARSE_SPLIT_Q", default=False),
    # QK pair-blocked GDN conv layout for Raiden transfers.  Not supported
    # with the unified GDN state pool: its kernel reads segment-major
    # [Q | K | V] conv rows, so the pool manifest rejects this flag.  Must
    # match across a disagg pair; the value rides the raiden layout
    # fingerprint.
    "TPU_GDN_CONV_QK_PAIR_LAYOUT": env_bool(
        "TPU_GDN_CONV_QK_PAIR_LAYOUT", default=False
    ),
    # Store GDN's in_proj_qkvz in the matmul's (k, n) layout, like every other
    # linear, instead of vLLM's [n_out, n_in]. On the per-block FP8 path (gmm_v2)
    # the kept layout costs a full weight copy every step. Ignored with prefill
    # context parallelism, whose pooled op reads the weight raw as
    # [n_out, n_in]. The experimental AOT export rejects it at TP > 1: its
    # weight mapper assumes the vLLM layout for this weight. Opt-in while the
    # (k, n) layout is verified only on the per-block FP8 path; once the BF16,
    # checkpoint-FP8 and per-channel paths are verified and the export mapper
    # reads the layer's layout marker, make it the default and delete the flag.
    "TPU_GDN_QKVZ_KERNEL_LAYOUT": env_bool("TPU_GDN_QKVZ_KERNEL_LAYOUT", default=False),
    # Size GDN v3 decode tiles and prefill chunks from per-rank heads, active
    # sequences and the VMEM estimate (kernels/gdn/v3/tiling.py) instead of
    # the fixed defaults.
    "TPU_ENABLE_GDN_DYNAMIC_TILING": env_bool(
        "TPU_ENABLE_GDN_DYNAMIC_TILING", default=False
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
    # libtpu.so loaded by the TPU runtime instead of the pip libtpu package
    # (e.g. container images that ship a prebuilt library). A path to a file
    # other than the pip package's own libtpu.so takes precedence over an
    # installed libtpu package, so it is used to identify the loaded library.
    "TPU_LIBRARY_PATH": lambda: os.getenv("TPU_LIBRARY_PATH", None),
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
    # Opt-in W8A16 for small FP8 dense-linear steps. A step whose padded token
    # bucket (from compile_sizes, not the number of live requests) has at most
    # this many rows keeps bf16 activations against the FP8 weights instead of
    # quantizing them per call: small decode steps are weight-bandwidth bound,
    # so the per-call quantization (an abs-max reduction and a cast) costs
    # more than FP8 activations save. Measured on v7x only. Applies only to
    # the per-channel path with FP8 weights; the blockwise kernel path
    # (ENABLE_QUANTIZED_MATMUL_KERNEL=1) and int8 weights always quantize.
    # With compile_sizes [256] and a threshold below 256, no bucket qualifies.
    # 0 (default) keeps W8A8 everywhere.
    "TPU_FP8_LINEAR_W8A16_MAX_ROWS": env_nonnegative_int(
        "TPU_FP8_LINEAR_W8A16_MAX_ROWS", 0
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
    # Shard tokens over TP between attention and MoE: attention reduce-scatters
    # instead of all-reducing, the router, shared expert, and experts run on
    # T/tp tokens, and the next layer all-gathers. Qwen3.5 MoE with
    # EP and TP > 1 only.
    "TPU_MOE_SEQUENCE_PARALLEL": env_bool("TPU_MOE_SEQUENCE_PARALLEL", default=False),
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
    # MiniMax-M3 target-model MXFP8 linears run on e4m3 weights with a
    # per-channel power-of-two scale (models/minimax_m3/quant.py); 0 restores
    # the exact bf16 dequantization.
    "TPU_MINIMAX_M3_FP8_LINEARS": env_bool("TPU_MINIMAX_M3_FP8_LINEARS", default=True),
    # The DSpark draft's MXFP8 layer linears follow TPU_MINIMAX_M3_FP8_LINEARS;
    # 0 keeps them bf16 (the drafter streams them every decode step).
    "TPU_MINIMAX_M3_FP8_DRAFT_LINEARS": env_bool(
        "TPU_MINIMAX_M3_FP8_DRAFT_LINEARS", default=True
    ),
    # MiniMax-M3 sequence parallelism on steps of at least
    # TPU_MINIMAX_M3_SP_MIN_TOKENS tokens (and a multiple of TP; 0 = never)
    # (models/minimax_m3/model.py). "attn": MoE layers reduce-scatter the
    # attention output with the residual, normalize their token shard,
    # all-gather it as the MoE input, and fold the attention partial into the
    # MoE all-reduce. "full": the residual stream stays a token shard through
    # every layer (norms on the shard, all-gather before attention and FFN,
    # reduce-scatter after). "off": two all-reduces per layer on every step.
    "TPU_MINIMAX_M3_SP_MODE": env_with_choices(
        "TPU_MINIMAX_M3_SP_MODE", "off", ["off", "attn", "full"]
    ),
    "TPU_MINIMAX_M3_SP_MIN_TOKENS": env_nonnegative_int(
        "TPU_MINIMAX_M3_SP_MIN_TOKENS", 4096
    ),
    # The FFN-input (and, for "full", the attention-input) all-gather sends the
    # normalized shard as e4m3 with a per-row f32 scale: half the bytes, and a
    # change to that input's precision.
    "TPU_MINIMAX_M3_SP_FP8_GATHER": env_bool(
        "TPU_MINIMAX_M3_SP_FP8_GATHER", default=False
    ),
    "TPU_MINIMAX_M3_SP_FP8_ATTN_GATHER": env_bool(
        "TPU_MINIMAX_M3_SP_FP8_ATTN_GATHER", default=False
    ),
    # "full" SP: the residual add, norm and e4m3 quantization before each
    # e4m3 all-gather run as one Pallas pass over the shard
    # (models/minimax_m3/kernels/sp_norm.py) instead of three XLA fusions.
    "TPU_MINIMAX_M3_SP_FUSED_NORM": env_bool(
        "TPU_MINIMAX_M3_SP_FUSED_NORM", default=False
    ),
    # Decode-sized steps (up to this many rows; 0 off) run each decoder
    # layer's two TP all-reduces fused with their neighbours, one Pallas call
    # each (models/minimax_m3/residual_ar.py): o_proj + all-reduce + residual
    # add + norm, and FFN all-reduce + the next layer's add + norm.
    # Needs the Pallas all-reduce armed (TPU_TP_PALLAS_ALL_REDUCE_MAX_BYTES);
    # refused when a decode MoE kernel that reduces its own output is armed
    # (USE_MOE_TP_DECODE_KERNEL, FUSED_MOE_DECODE_KERNEL on fp8 experts).
    # Sequence-parallel steps keep their own path.
    "TPU_MINIMAX_M3_FUSED_RESIDUAL_AR": env_int("TPU_MINIMAX_M3_FUSED_RESIDUAL_AR", 0),
    # With it, qkv_proj (and o_proj above the fused calls' rows) contract e4m3
    # rows (per-row amax / 448 scales) against the e4m3 weights (e4m3 x e4m3)
    # instead of converting the weight to bf16 inside the dot's fusion.
    "TPU_MINIMAX_M3_FUSED_RESIDUAL_AR_E4M3": env_bool(
        "TPU_MINIMAX_M3_FUSED_RESIDUAL_AR_E4M3", default=False
    ),
    # With it, the FFN-exit call also runs the next layer's qkv_proj, its
    # e4m3 weight streamed into VMEM during the all-reduce
    # (kernels/collectives/residual_ar.py `ar_add_norm_matmul`).
    "TPU_MINIMAX_M3_FUSED_RESIDUAL_AR_QKV": env_bool(
        "TPU_MINIMAX_M3_FUSED_RESIDUAL_AR_QKV", default=False
    ),
    # With it (and bf16 rows), that qkv_proj contracts each all-gathered
    # column block as it lands, the norm's row scale applied to its result:
    # the contraction runs under the all-gather; qkv rounds differently (the
    # rows are rounded before the row scale, not after); the residual is the
    # same bits.
    "TPU_MINIMAX_M3_FUSED_RESIDUAL_AR_FOLD": env_bool(
        "TPU_MINIMAX_M3_FUSED_RESIDUAL_AR_FOLD", default=False
    ),
    # "full" SP with the e4m3 gathers: qkv_proj, a dense layer's MLP gate_up
    # and a model-side shared expert (TPU_MOE_SHARED_MODEL_SIDE_MIN_TOKENS)
    # contract the gathered e4m3 rows against their e4m3 weight (e4m3 x e4m3,
    # f32 accumulation) instead of dequantizing both to bf16.
    "TPU_MINIMAX_M3_SP_E4M3_QKV": env_bool("TPU_MINIMAX_M3_SP_E4M3_QKV", default=False),
    # "full" SP: instead of reduce-scattering o_proj's per-rank partial sums
    # (bf16 [T, hidden]), all-to-all the attention output (bf16 [T, heads/TP x
    # head_dim], 1/6 of the bytes) so each rank holds every head of its token
    # shard, and run o_proj over the full input dim on the shard. The full
    # e4m3 weight is all-gathered per step ("gather") or kept on every rank
    # from load ("replicate": +7/8 of o_proj's weight bytes per rank, held
    # by decode steps too; gathered through the host at load, one layer at a
    # time). Either way the shards are rescaled at load onto
    # one per-channel scale, which every path (decode included) then uses:
    # a small change to o_proj's numerics. Needs the armed Pallas TP
    # all-reduce (TPU_TP_PALLAS_ALL_REDUCE_MAX_BYTES > 0) for its rank index.
    "TPU_MINIMAX_M3_SP_A2A_OPROJ": env_with_choices(
        "TPU_MINIMAX_M3_SP_A2A_OPROJ", "off", ["off", "gather", "replicate"]
    ),
    # With TPU_MINIMAX_M3_SP_A2A_OPROJ: the attention heads cross the
    # all-to-all as e4m3 rows with power-of-two row scales, and o_proj
    # contracts e4m3 x e4m3 (a change to o_proj's input precision).
    "TPU_MINIMAX_M3_SP_A2A_E4M3": env_bool("TPU_MINIMAX_M3_SP_A2A_E4M3", default=False),
    # TPU_MINIMAX_M3_SP_A2A_OPROJ only on SP steps of at least this many
    # tokens; smaller SP steps (decode-sized ones, which read the whole
    # gathered weight for few rows) reduce-scatter o_proj's partial sums.
    "TPU_MINIMAX_M3_SP_A2A_OPROJ_MIN_TOKENS": env_nonnegative_int(
        "TPU_MINIMAX_M3_SP_A2A_OPROJ_MIN_TOKENS", 0
    ),
    # "full" SP steps of at least TPU_MINIMAX_M3_SP_FFN_PIECES_MIN_TOKENS
    # tokens norm and all-gather each layer's FFN input per row piece of the
    # token shard (the FFN's entry work starts on a piece as it lands), run
    # the FFN once on the pieces' rows, and reduce-scatter its output per
    # piece. 1 = one piece (off).
    "TPU_MINIMAX_M3_SP_FFN_PIECES": env_nonnegative_int(
        "TPU_MINIMAX_M3_SP_FFN_PIECES", 1
    ),
    "TPU_MINIMAX_M3_SP_FFN_PIECES_MIN_TOKENS": env_nonnegative_int(
        "TPU_MINIMAX_M3_SP_FFN_PIECES_MIN_TOKENS", 4096
    ),
    # TPU_MOE_TC_COMBINE (or TPU_MOE_PAIR_COMBINE) on steps of at least 4096
    # tokens: combine the tokens in this many consecutive row pieces (one
    # kernel call each), so a consumer of the first piece (an SP piece's
    # reduce-scatter) can start while the next is combined. 1 = one call.
    "TPU_MOE_TC_COMBINE_PIECES": env_nonnegative_int("TPU_MOE_TC_COMBINE_PIECES", 1),
    # With TPU_MINIMAX_M3_SP_FFN_PIECES: the attention input is gathered in the
    # same row pieces and qkv_proj runs on each piece as it lands; o_proj's
    # all-to-all (TPU_MINIMAX_M3_SP_A2A_OPROJ) and projection run per piece.
    "TPU_MINIMAX_M3_SP_ATTN_PIECES": env_bool(
        "TPU_MINIMAX_M3_SP_ATTN_PIECES", default=False
    ),
    # With TPU_MINIMAX_M3_SP_FFN_PIECES: also gather the FFN input in pieces
    # (off: only the attention side, qkv_proj and o_proj, runs per piece).
    "TPU_MINIMAX_M3_SP_FFN_GATHER_PIECES": env_bool(
        "TPU_MINIMAX_M3_SP_FFN_GATHER_PIECES", default=True
    ),
    # With TPU_MINIMAX_M3_SP_FFN_PIECES: run a dense layer's FFN once per
    # gathered piece instead of once over all pieces, so a piece's
    # reduce-scatter overlaps the next piece's FFN. (MoE layers keep one
    # pass: per piece the fp4 experts are re-streamed and re-quantized.)
    "TPU_MINIMAX_M3_SP_DENSE_FFN_PER_PIECE": env_bool(
        "TPU_MINIMAX_M3_SP_DENSE_FFN_PER_PIECE", default=False
    ),
    # SP steps with an e4m3 FFN gather: each rank routes its own rows (per
    # row piece) before the rows' all-gather and the packed routing rides the
    # row scales' small gather, so routing runs under the rows' gather instead
    # of after it.
    "TPU_MINIMAX_M3_SP_SHARD_ROUTER": env_bool(
        "TPU_MINIMAX_M3_SP_SHARD_ROUTER", default=True
    ),
    # With TPU_MINIMAX_M3_SP_FFN_PIECES=2 and TPU_MINIMAX_M3_SP_ATTN_PIECES:
    # the row pieces are the step's two token halves and attention runs per
    # half (first half first), so one half's residual collectives overlap the
    # other half's attention (models/minimax_m3/attention.py StepHalves).
    "TPU_MINIMAX_M3_SP_HALVES": env_bool("TPU_MINIMAX_M3_SP_HALVES", default=False),
    # With the Pallas TP all-reduce armed: all-gather small tensors (an SP
    # step's e4m3 row scales, the DSpark draft's context fc columns, the
    # synthetic sampler's tokens) with one Pallas call
    # (kernels/collectives/tp_all_reduce.py `all_gather_small`) instead of
    # XLA's TensorCore all-gather.
    "TPU_TP_PALLAS_SMALL_ALL_GATHER": env_bool(
        "TPU_TP_PALLAS_SMALL_ALL_GATHER", default=False
    ),
    # MSA prefill-size sparse-attention calls on 64-token tiles
    # (models/minimax_m3/kernels/msa_attention_lse.py `_adaptive_call`):
    # "auto" per step from its selections' locality (the choice is an XLA
    # conditional: ~24 us per layer at 8K tokens to copy its result in the c48
    # twin), "on" always, "off" never.
    "TPU_MINIMAX_M3_MSA_WIDE_TILES": env_with_choices(
        "TPU_MINIMAX_M3_MSA_WIDE_TILES", "off", ["auto", "on", "off"]
    ),
    # MSA prefill-size sparse-attention calls attended page by page
    # (models/minimax_m3/kernels/msa_page_attention.py): "on" always, "auto"
    # per step when its tiles' page unions are wide
    # (`msa_attention_lse._PAGE_MAJOR_MIN_RATIO`), "off" never.
    "TPU_MINIMAX_M3_MSA_PAGE_MAJOR": env_with_choices(
        "TPU_MINIMAX_M3_MSA_PAGE_MAJOR", "on", ["auto", "on", "off"]
    ),
    # MoE steps (EP or TP-MoE) of up to this many tokens with fp4 (NVFP4)
    # experts run the permutation-free dense-expert kernel (kernels/experimental/
    # moe_dense_expert_fp4.py) instead of sort + grouped GEMM + combine.
    # 0 disables it.
    "TPU_MOE_DENSE_FP4_MAX_TOKENS": env_nonnegative_int(
        "TPU_MOE_DENSE_FP4_MAX_TOKENS", 16
    ),
    # Steps above TPU_MOE_DENSE_FP4_MAX_TOKENS and up to this many tokens run
    # the same kernel on each expert's own routes only (rows gathered into
    # 16-row tiles) instead of the routing sort, permute, GMM and combine.
    # 0 (default) disables it.
    "TPU_MOE_DENSE_FP4_SPARSE_MAX_TOKENS": env_nonnegative_int(
        "TPU_MOE_DENSE_FP4_SPARSE_MAX_TOKENS", 0
    ),
    # Eligible MoE layers hand their shared expert to the routed experts' op
    # (layers/adapter/dense_fp4_shared.py): the dense fp4 kernel evaluates it
    # in the same call, other steps add it with XLA inside the op. Armed once
    # after load.
    "TPU_MOE_DENSE_FP4_SHARED": env_bool("TPU_MOE_DENSE_FP4_SHARED", default=False),
    # Decode steps the dense fp4 kernel serves route in that kernel (sigmoid
    # scores + correction bias, rowmax top-k, renormalized and scaled) instead
    # of in a top-k kernel and XLA glue ahead of it.
    "TPU_MOE_DENSE_FP4_FUSED_ROUTING": env_bool(
        "TPU_MOE_DENSE_FP4_FUSED_ROUTING", default=True
    ),
    # Sparse-row steps of the dense fp4 kernel route in the kernel as well
    # (with TPU_MOE_DENSE_FP4_FUSED_ROUTING): their row grouping reads the
    # routed id columns from VMEM, so routing outside only adds XLA ops.
    "TPU_MOE_DENSE_FP4_SPARSE_FUSED_ROUTING": env_bool(
        "TPU_MOE_DENSE_FP4_SPARSE_FUSED_ROUTING", default=True
    ),
    # MiniMax-M3 SP steps evaluate an armed shared expert's gate_up on the
    # gathered e4m3 rows (fp8 x fp8) as each piece lands; the routed op adds
    # its down projection (TPU_MOE_DENSE_FP4_SHARED).
    "TPU_MINIMAX_M3_SP_E4M3_SHARED": env_bool(
        "TPU_MINIMAX_M3_SP_E4M3_SHARED", default=True
    ),
    # Steps of at least this many tokens whose MoE reduction the model owns
    # (MiniMax-M3 SP steps) leave a shared expert armed by
    # TPU_MOE_DENSE_FP4_SHARED to the model (on the e4m3-gathered rows,
    # models/minimax_m3/moe.py) instead of the routed op. 0 keeps it in the
    # routed op at every size.
    "TPU_MOE_SHARED_MODEL_SIDE_MIN_TOKENS": env_nonnegative_int(
        "TPU_MOE_SHARED_MODEL_SIDE_MIN_TOKENS", 0
    ),
    # EP MoE layers with fp4 experts also keep a TP-sliced copy of every
    # routed expert (layers/adapter/dense_fp4_dual.py), built at load by an
    # all-to-all; steps of up to this many tokens run the dense fp4 kernel on
    # it (fused_moe_gmm.fused_moe_func). 0 disables it. Needs
    # TPU_MOE_SHARED_MODEL_SIDE_MIN_TOKENS=0 (arm_dense_fp4_dual refuses both).
    "TPU_MOE_DUAL_LAYOUT_MAX_TOKENS": env_nonnegative_int(
        "TPU_MOE_DUAL_LAYOUT_MAX_TOKENS", 0
    ),
    # Prefill-sized gmm_v2 calls with fp4 experts (per-128-K-block scales) run
    # fp8 x fp8: the rhs tile requantized to e4m3 with per-column scales, the
    # lhs rows to e4m3 with per-row scales (kernels/megablox/gmm_v2.py
    # uses_fp8_w8a8). ~1.6x faster at 8k-token chunks, ~6% output error vs 0.4%.
    # The TensorCore combine then also contracts a fused shared expert's down
    # projection e4m3 x e4m3 (tc_combine's shared_e4m3).
    "TPU_GMM_FP8_W8A8": env_bool("TPU_GMM_FP8_W8A8", default=False),
    # Serve eligible MoE layers (TP experts, or EP with TP attention) with the
    # fused MoE decode kernel: routed experts, shared expert and all-reduce in
    # one Pallas call (layers/adapter/fused_moe_decode.py). Armed once after
    # load. Steps above FUSED_MOE_DECODE_KERNEL_MAX_TOKENS tokens run the GMM
    # MoE path; arming refuses a cap whose buffers do not fit in VMEM.
    "FUSED_MOE_DECODE_KERNEL": env_bool("FUSED_MOE_DECODE_KERNEL"),
    "FUSED_MOE_DECODE_KERNEL_MAX_TOKENS": env_int(
        "FUSED_MOE_DECODE_KERNEL_MAX_TOKENS", 256
    ),
    # Build the MoE permutation, its inverse, and the sorted token ids from
    # one packed sort instead of three (up to 2,048 routed rows on non-ragged
    # paths). Within that cap the counting sort takes precedence unless it
    # declines (fewer routed rows than local experts + 1, or local experts >=
    # 512) or TPU_MOE_COUNTING_SORT is off; above 2,048 rows on non-ragged
    # paths three sorts run.
    "TPU_MOE_SINGLE_SORT": env_bool("TPU_MOE_SINGLE_SORT", True),
    # Derive the MoE routing positions and group sizes on non-ragged paths
    # (EP one-hot permute and non-EP TP, up to 2,048 routed rows) from the MXU
    # counting sort instead of comparison sorts. Off, those paths fall back to
    # the packed single sort (TPU_MOE_SINGLE_SORT) or the three-sort form, as
    # before the counting sort reached them; the ragged permute path keeps the
    # counting sort either way. A stand-down knob in case a libtpu release
    # miscompiles the rank contraction again.
    "TPU_MOE_COUNTING_SORT": env_bool("TPU_MOE_COUNTING_SORT", True),
    # Run the EP one-hot MoE permute and combine as Pallas kernels that visit
    # only the 128-slot blocks of the valid local prefix (about 1/EP of the
    # routed slots) instead of dense one-hot matmuls over every slot, where
    # the shapes allow (kernels/megablox/moe_onehot_bounded.py). A stand-down
    # knob; the owner-output combine (TPU_MOE_OWNER_OUTPUT_MODE) takes
    # precedence over this combine.
    "TPU_MOE_BOUNDED_ONEHOT": env_bool("TPU_MOE_BOUNDED_ONEHOT", True),
    # Serve eligible tensor-parallel MoE layers (sigmoid + correction-bias
    # top-k with renormalization, one shared expert, FP8 per-channel weights)
    # with one op that also covers the shared expert and the TP all-reduce:
    # at 16, 32 and 64 tokens a single Pallas kernel per rank, at other token
    # counts the usual path plus a psum (layers/adapter/moe_tp_decode.py).
    # Armed once after load; needs TPU_MOE_SKIP_PADDED_TOKENS=1 (the op reads
    # the real token count from its padding mask), otherwise every layer keeps
    # the usual path. Arms nothing while FUSED_MOE_DECODE_KERNEL is set. Remove
    # once the path is the default for these layers or is replaced by another
    # fused TP MoE path.
    "USE_MOE_TP_DECODE_KERNEL": env_bool("USE_MOE_TP_DECODE_KERNEL"),
    # All-reduce the TP group's bf16 [tokens, hidden] activations with one
    # Pallas call (reduce-scatter + all-gather, distributed/pallas_all_reduce.py)
    # when the kernel's view of the tensor is at most this many bytes; XLA's
    # all-reduce above it. Needs the EP group to span the TP group and the
    # world. 0 (default) keeps XLA's all-reduce everywhere; capped at 4 MiB
    # (VMEM). At 8 x 6144 bf16 on tpu7x TP8 the kernel takes 8.3 us against
    # 14.6 us; 524288 (the bytes of 42.7 rows of 6144) admits the decode
    # buckets up to 40 rows of 6144, where the two still differ.
    "TPU_TP_PALLAS_ALL_REDUCE_MAX_BYTES": env_int(
        "TPU_TP_PALLAS_ALL_REDUCE_MAX_BYTES", 0
    ),
    # With the Pallas all-reduce armed: bf16 [rows, hidden] tensors above its
    # byte cap and up to this many bytes take the chip-pairs-first all-reduce
    # (kernels/collectives/pair_all_reduce.py) instead of XLA's, on a tpu7x
    # 2x2x1 at TP8 (arming refuses other topologies). 0 (default): off. At
    # hidden 6144 it beats XLA's TensorCore all-reduce from 64 to 256 rows
    # (192 rows: 33.2 vs 41.0 us); 3145728 admits 256 rows.
    "TPU_TP_PAIR_ALL_REDUCE_MAX_BYTES": env_int("TPU_TP_PAIR_ALL_REDUCE_MAX_BYTES", 0),
    # With the Pallas all-reduce armed: TP reduce-scatters (dim 0) of bf16
    # [rows, hidden] tensors of at least this many bytes per rank take the
    # chip-pairs-first reduce-scatter (kernels/collectives/
    # pair_reduce_scatter.py) instead of XLA's, on a tpu7x 2x2x1 at TP8 with a
    # rank-ordered mesh (arming refuses others). 0 (default): off.
    "TPU_TP_PAIR_REDUCE_SCATTER_MIN_BYTES": env_int(
        "TPU_TP_PAIR_REDUCE_SCATTER_MIN_BYTES", 0
    ),
    # How that reduce-scatter's chip sums cross chips: "bf16", or "int8" with
    # an f32 scale per row and 128 columns (half the cross-chip bytes).
    "TPU_TP_PAIR_REDUCE_SCATTER_WIRE": env_with_choices(
        "TPU_TP_PAIR_REDUCE_SCATTER_WIRE", "bf16", ["bf16", "int8"]
    ),
    # Expert-parallel MoE combine of large batches on the TensorCore
    # (kernels/megablox/tc_combine.py) instead of the SparseCore
    # gather-reduce, where its shape admits it.
    "TPU_MOE_TC_COMBINE": env_bool("TPU_MOE_TC_COMBINE"),
    # Non-EP (TP-sliced experts) MoE combine of prefill-sized top-4 batches by
    # routed-row pairs on the TensorCore (kernels/megablox/pair_combine.py)
    # instead of the SparseCore gather-reduce, where its shape admits it.
    "TPU_MOE_PAIR_COMBINE": env_bool("TPU_MOE_PAIR_COMBINE"),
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
    # Greedy steps without logprobs or grammar take the vocabulary-parallel
    # argmax (runner/greedy_top_tokens.py) instead of gathering the logits.
    "TPU_GREEDY_TOP_TOKENS": env_bool("TPU_GREEDY_TOP_TOKENS"),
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
    # MoE router top-k implementation: "rowmax" (default) is the sort-free
    # k-pass selection, "sort" is torch.topk, kept as an escape hatch.
    "TPU_MOE_ROUTER_TOPK": env_with_choices(
        "TPU_MOE_ROUTER_TOPK", "rowmax", ["sort", "rowmax"]
    ),
    # Keep FusedMoE top-k routing weights in float32 precision instead of casting
    # to the activation dtype (e.g. bfloat16) in fused_moe_gmm. Improves numerical
    # parity with training frameworks (e.g. MaxText) in RL and distillation workloads.
    "TPU_MOE_TOPK_WEIGHTS_FLOAT32": env_bool(
        "TPU_MOE_TOPK_WEIGHTS_FLOAT32", default=False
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
    "MOE_FUSED_EP_KERNEL_IMPL": env_with_choices(
        "MOE_FUSED_EP_KERNEL_IMPL", None, ["v2", "adaptive"]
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
    "MOE_FUSED_EP_V2_SHARDED_PLAN": env_bool("MOE_FUSED_EP_V2_SHARDED_PLAN"),
    # Keep the fused EP MoE mesh in EP-rank order and do the activation
    # all-gather outside the kernel's program, over a process group in
    # ascending device-id order, so the SparseCore gather gets its
    # N-dimensional algorithm without moving the program's DeviceAssignment.
    "MOE_FUSED_EP_SORTED_GATHER": env_bool("MOE_FUSED_EP_SORTED_GATHER"),
    # How many copies of the FFN body fused EP MoE v2 emits, standing in for
    # kernel.HEIGHT_RUNGS. A tile runs the shortest of them that covers its
    # live rows, so one is the ladder off. Zero leaves the choice to the
    # kernel.
    "MOE_FUSED_EP_V2_HEIGHT_RUNGS_OVERRIDE": lambda: int(
        os.getenv("MOE_FUSED_EP_V2_HEIGHT_RUNGS_OVERRIDE", "0") or 0
    ),
    # Shard Kimi K3's latent-MoE down/up projections across the cores of a
    # chip instead of replicating them. They are unquantized [7168, 3584] and
    # [3584, 7168] matmuls run at full HBM bandwidth, ~22% of decode device
    # time at TP=32; halving the bytes each core reads costs two on-package
    # all-gathers per layer. Independent of TPU_MOE_HIERARCHICAL_EP.
    "TPU_LATENT_PROJ_INTRA_CHIP_TP": env_bool("TPU_LATENT_PROJ_INTRA_CHIP_TP"),
    # Experimental: shard DSv4 attention wq_b/wo_a/wo_b across a chip's two
    # cores while KV and attention stay DP (deepseek_v4/attn_intra_chip.py).
    "TPU_DSV4_ATTN_INTRA_CHIP_TP": env_bool("TPU_DSV4_ATTN_INTRA_CHIP_TP"),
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
    # Add linear token buckets above a quarter of the token budget, for
    # prompt-sized steps (platforms/tpu_platform.py _get_linear_token_paddings).
    "TPU_TOKEN_BUCKET_LINEAR": env_bool("TPU_TOKEN_BUCKET_LINEAR"),
    # Pipeline parallelism: size prefill chunks by a per-step time budget
    # instead of a token budget (core/pp_chunks.py). 0 keeps token budgets.
    "TPU_PP_DYNAMIC_CHUNKS": env_bool("TPU_PP_DYNAMIC_CHUNKS", default=True),
    # Fraction above the time of a full prefix-free step that a step may
    # take before its chunks are shortened.
    "TPU_PP_CHUNK_SLACK": lambda: float(os.getenv("TPU_PP_CHUNK_SLACK", "0.1")),
    # Pipeline parallelism over more than two stages: the engine core pushes
    # the pipeline only when stage 0 would otherwise idle and drops empty
    # steps, so requests share the pipeline (core/pp_lazy_step.py).
    "TPU_PP_LAZY_PUSH": env_bool("TPU_PP_LAZY_PUSH", default=False),
    # How pipeline stages hand activations on: "wave" runs one collective
    # launch on every stage per forward (distributed/pp_wave.py), "ring"
    # sends each forward's output point to point (distributed/pp_ring.py).
    # Goes once the ring replaces the wave.
    "TPU_PP_HANDOFF": env_with_choices("TPU_PP_HANDOFF", "wave", ["wave", "ring"]),
    # With TPU_PP_HANDOFF=ring: the forwards a stage may queue for sending
    # to the next stage before end_forward waits for room.
    "TPU_PP_RING_DEPTH": env_int("TPU_PP_RING_DEPTH", 2),
    # Enable pre-compile rotation to speed up the startup time.
    "TPU_PARALLEL_PRECOMPILE": env_bool("TPU_PARALLEL_PRECOMPILE", default=False),
    # Under TPU_PARALLEL_PRECOMPILE, take a subgraph's ranges biggest first,
    # so local rank 0 starts on the biggest one. Off keeps vLLM's order.
    "TPU_PRECOMPILE_BIGGEST_FIRST": env_bool(
        "TPU_PRECOMPILE_BIGGEST_FIRST", default=False
    ),
    # Replay a bucket another rank of the host compiled instead of compiling
    # it again: under TPU_PARALLEL_PRECOMPILE each bucket gets one owner rank
    # per host and the others wait for its artifact. Off compiles every bucket
    # on every rank, sharing only through the Tier-2 cache.
    "TPU_PRECOMPILE_PEER_REPLAY": env_bool("TPU_PRECOMPILE_PEER_REPLAY", default=False),
    # Under TPU_PRECOMPILE_PEER_REPLAY, how long a rank waits for a bucket's
    # owner to save it before compiling the bucket itself. The default fits
    # well over a single bucket compile with every rank of the host compiling
    # at once (~165 s for the biggest Qwen3.5-397B bucket at DP8); raise it for
    # a model whose biggest bucket takes longer, since a waiter that times out
    # compiles concurrently with the owner. 0 checks once, then compiles.
    "TPU_PRECOMPILE_PEER_WAIT_S": env_nonnegative_float(
        "TPU_PRECOMPILE_PEER_WAIT_S", 600.0
    ),
    # With shape-specialized backbone traces (one per token-bucket group, see
    # compilation/shape_variants.py), trace every group before compiling any
    # bucket, then compile all buckets at once across the host's ranks
    # (owners compile, peers replay). Without it each group's buckets compile
    # before the next group is even traced, so the groups run one after
    # another and most ranks wait. Needs TPU_PARALLEL_PRECOMPILE.
    "TPU_PRECOMPILE_TRACE_FIRST": env_bool("TPU_PRECOMPILE_TRACE_FIRST", default=False),
    # Token-axis chunk size for the GLM-5.2 / DSv4 StreamIndex top-k kernel.
    # Cutting the flat token axis into `chunk_tokens`-sized pieces lets each
    # chunk's SparseCore top-k overlap the next chunk's TensorCore scoring.
    # Unset means unchunked: one single pass, no pipelining.
    "TPU_STREAMIDX_CHUNK_TOKENS": env_positive_int_or_none(
        "TPU_STREAMIDX_CHUNK_TOKENS"
    ),
    # Score full speculative verify windows (1 + K tokens) in the attention
    # kernels' static query-length pass instead of the mixed pass. Only takes
    # effect for models whose ops implement that pass (DeepSeek-V4); 0 keeps
    # every verify window on the mixed pass.
    "TPU_SPEC_STATIC_VERIFY": env_bool("TPU_SPEC_STATIC_VERIFY", default=True),
    # Under synthetic rejection sampling, decide acceptance before the LM head
    # and compute logits and sample on one row per request (its first
    # rejected slot or its bonus slot) instead of every verify row.
    "TPU_SPEC_SYNTHETIC_ONE_ROW_VERIFY": env_bool(
        "TPU_SPEC_SYNTHETIC_ONE_ROW_VERIFY", default=True
    ),
    # Extra DFlash/DSpark draft-forward buckets above 64 tokens, this many
    # apart (`DFlashProposer._fine_draft_buckets`; 0: the target's token
    # buckets only). A draft is num_reqs * block tokens, which the target's
    # coarse buckets pad by up to ~45 %.
    "TPU_DRAFT_BUCKET_STEP": env_nonnegative_int("TPU_DRAFT_BUCKET_STEP", 32),
    # Under the synthetic one-row verify, split the requests' rows over the TP
    # ranks: an all-to-all of the LM head shards instead of an all-gather of
    # the full logits, each rank samples its block, the tokens are gathered.
    # Needs the model's compute_logits_shard; same tokens.
    "TPU_SPEC_SYNTHETIC_ROW_SPLIT": env_bool(
        "TPU_SPEC_SYNTHETIC_ROW_SPLIT", default=True
    ),
    # Fewest request rows per rank for which the row split applies. It costs
    # an all-to-all and a token all-gather (~5-10 us); it saves the full-logits
    # all-gather, its relayout and the sampler's rows past this rank's own. The
    # dense-row top-p kernel costs per row (kernels/top_p_sample.py), so a
    # single row per rank already wins (the XLA sampler's passes were
    # launch-bound up to ~16 rows, which made 4 the floor then).
    "TPU_SPEC_SYNTHETIC_ROW_SPLIT_MIN_ROWS": env_nonnegative_int(
        "TPU_SPEC_SYNTHETIC_ROW_SPLIT_MIN_ROWS", 1
    ),
    # DFlash/DSpark: run a lone chunk's context-KV update and the draft
    # inputs built from the verified tokens as one compiled program instead of
    # two, at the inputs the real spec-decode warmup compiled it for. Same
    # cache writes and draft inputs.
    "TPU_DFLASH_FUSED_KV_INPUTS": env_bool("TPU_DFLASH_FUSED_KV_INPUTS", default=False),
    # DFlash/DSpark: after the spec-decode warmup, compile the draft input
    # builders at every token bucket for each argument set the warmup met, so a
    # verify + prefill step at a prefill bucket does not compile mid-serving.
    # One small program per (argument set, bucket) at startup.
    "TPU_DFLASH_WARM_INPUT_BUCKETS": env_bool(
        "TPU_DFLASH_WARM_INPUT_BUCKETS", default=False
    ),
    # Async spec decode: run the async token substitution and the extraction
    # of the drafts to verify as one compiled program
    # (`_substitute_and_extract_drafts`) instead of two, at the arguments the
    # warmup compiled it at. Same input ids and drafts.
    "TPU_ASYNC_FUSED_SUBSTITUTE_DRAFTS": env_bool(
        "TPU_ASYNC_FUSED_SUBSTITUTE_DRAFTS", default=False
    ),
    # Under the synthetic one-row verify, run the accept plan, the LM head and
    # the sampler as one compiled program (`synthetic_verify_and_sample`)
    # instead of three, at the shapes the warmup compiled it for. Same
    # uniforms and tokens; the LM head moves from execute_model to
    # sample_tokens, so each chunk's hidden states stay referenced until then.
    "TPU_SPEC_SYNTHETIC_FUSED_VERIFY": env_bool(
        "TPU_SPEC_SYNTHETIC_FUSED_VERIFY", default=False
    ),
    # With the fused verify on row-split rows, make the step's uniforms
    # from counter-keyed hashes where they are used (the top-p kernel makes
    # its rows' own) instead of drawing them into HBM in a separate RNG
    # program (`rejection_sampler.stream_keys`). Other uniforms, same
    # distribution.
    "TPU_SPEC_SYNTHETIC_KEYED_UNIFORMS": env_bool(
        "TPU_SPEC_SYNTHETIC_KEYED_UNIFORMS", default=False
    ),
    # The DSpark draft looks its anchors up in a full replicated copy of its
    # embedding (vocab x hidden per rank, 2.5 GB at MiniMax-M3's 200k x 6144
    # bf16) instead of the vocab-parallel one, whose lookup ends in a TP
    # all-reduce on every draft step. Same rows.
    "TPU_DSPARK_REPLICATED_EMBED": env_bool(
        "TPU_DSPARK_REPLICATED_EMBED", default=False
    ),
    # The DSpark greedy Markov chain over a vocab-parallel LM head runs its K
    # steps as one kernel with remote-DMA exchanges
    # (kernels/collectives/markov_argmax.py) instead of a per-step XLA loop
    # with an all-gather. 0 keeps the loop.
    "TPU_DSPARK_MARKOV_KERNEL": env_bool("TPU_DSPARK_MARKOV_KERNEL", default=True),
    # The MiniMax DSpark draft's dense MLP on e4m3 linears runs as one Pallas
    # call at decode rows (kernels/dspark_mlp.py; XLA above its row cap).
    # "ar" also folds the TP all-reduce after it into that call (needs the
    # Pallas all-reduce armed, TPU_TP_PALLAS_ALL_REDUCE_MAX_BYTES > 0).
    # "pre_ar" instead hands the attention-exit TP all-reduce to the kernel,
    # ahead of its norm prologue and under its weight stream.
    "TPU_DSPARK_FUSED_MLP": env_with_choices(
        "TPU_DSPARK_FUSED_MLP", "0", ["0", "1", "ar", "pre_ar"]
    ),
    # A DCP-sharded draft attention layer whose KV head spans two ranks
    # merges the two partials in one Pallas exchange
    # (kernels/collectives/pair_lse_merge.py) instead of cp_lse_ag_out_rs's
    # all-gather + reduce-scatter. Needs the Pallas all-reduce armed.
    "TPU_DRAFT_DCP_PAIR_MERGE": env_bool("TPU_DRAFT_DCP_PAIR_MERGE", default=False),
    # With the pair merge armed: the draft block's own attention and the final
    # merge run in the pair exchange kernel
    # (kernels/collectives/pair_lse_merge.py `exchange_block`) instead of the
    # XLA block op after it.
    "TPU_DRAFT_DCP_PAIR_MERGE_BLOCK": env_bool(
        "TPU_DRAFT_DCP_PAIR_MERGE_BLOCK", default=False
    ),
    # Token recovery without top-k or draft probabilities (the synthetic
    # verify's sampler) runs on a Pallas kernel holding each row as a dense
    # [vocab / 128, 128] slab (kernels/top_p_sample.py). 0 keeps the XLA path.
    "TPU_SAMPLER_TOP_P_KERNEL": env_bool("TPU_SAMPLER_TOP_P_KERNEL", default=True),
    # MiniMax-M3's LM head (the target's, and the DSpark draft's that shares it)
    # runs on an e4m3 copy of its weight with one scale per vocabulary row
    # (kernels/fp8_lm_head.py): half the bytes per decode step. Changes the
    # logits by the weight's e4m3 rounding, so it is opt-in.
    "TPU_FP8_LM_HEAD": env_bool("TPU_FP8_LM_HEAD", default=False),
    # Merge the DCP indexer candidates with an all-to-all over the token axis
    # instead of an all-gather over the candidate axis. Same result.
    "TPU_DCP_INDEXER_A2A_MERGE": env_bool("TPU_DCP_INDEXER_A2A_MERGE", default=False),
    # Smallest padded token bucket that takes the all-to-all merge when
    # TPU_DCP_INDEXER_A2A_MERGE is on. The bucket is static, so each compiled
    # variant picks one merge with no runtime cost.
    "TPU_DCP_INDEXER_A2A_MIN_TOKENS": env_nonnegative_int(
        "TPU_DCP_INDEXER_A2A_MIN_TOKENS", 64
    ),
    # MIXED-pass query block for StreamIndex top-k token buckets of at most
    # TPU_STREAMIDX_SMALL_BUCKET_TOKENS. Under MTP every decode request has
    # q_len = gamma + 1 and runs in the MIXED pass, whose default 128-row block
    # scores ~124 padding rows per request. 4 is the recommended value. Unset
    # keeps 128 everywhere.
    "TPU_STREAMIDX_SMALL_BUCKET_BQ": env_positive_int_or_none(
        "TPU_STREAMIDX_SMALL_BUCKET_BQ"
    ),
    # MIXED-pass KV pages per block for those buckets; unset takes 8. Read only
    # when TPU_STREAMIDX_SMALL_BUCKET_BQ is set.
    "TPU_STREAMIDX_SMALL_BUCKET_BKVP": env_positive_int_or_none(
        "TPU_STREAMIDX_SMALL_BUCKET_BKVP"
    ),
    # Largest padded token bucket that takes the small-bucket block sizes. A
    # small query block re-reads a sequence's keys once per block, so one long
    # q_len row in the bucket erodes the win: at 64 a lone 60-token tail is at
    # parity with the 128-row block.
    "TPU_STREAMIDX_SMALL_BUCKET_TOKENS": env_int(
        "TPU_STREAMIDX_SMALL_BUCKET_TOKENS", 64
    ),
    # Indexer K-cache writer and layout mode for GLM-5.2 / DSv4 StreamIndex:
    #   "sal" (default): Pallas coalesced_kv_append(_dcp) in SEQ_ALONG_LANE layout
    #     (falls back to "has" when block_size < 128 or when Raiden GLM admission
    #     is active with the default mode; an explicit "sal" with Raiden GLM
    #     admission raises ValueError).
    #   "has": Pallas coalesced_kv_append(_dcp) in HEAD_ALONG_SUBLANE layout.
    #   "xla": XLA .at[].set scatter in HEAD_ALONG_SUBLANE layout.
    "VLLM_TPU_INDEXER_KV_CACHE_MODE": lambda: (
        env_with_choices(
            "VLLM_TPU_INDEXER_KV_CACHE_MODE",
            DEFAULT_INDEXER_KV_CACHE_MODE,
            ["xla", "has", "sal"],
            case_sensitive=False,
        )()
        or DEFAULT_INDEXER_KV_CACHE_MODE
    ).lower(),
    "TPU_SPARSE_MLA_DCP_FUSED_Q_GATHER": env_bool(
        "TPU_SPARSE_MLA_DCP_FUSED_Q_GATHER", True
    ),
    # Query-token chunk size for sparse MLA attention (GLM-5.2 / DSv3.2-style):
    # each chunk gathers its tokens' top-k KV rows into one buffer and then
    # attends over it. The chunk loop is unrolled at trace time, so a graph
    # holds `num_tokens / chunk` gather + attention kernel pairs per layer;
    # bigger chunks compile faster but need a bigger gather buffer
    # (chunk * top-k rows) and pipeline gather with attention more coarsely.
    # Unset keeps the kernel default (64).
    "TPU_SPARSE_MLA_CHUNK_TOKENS": env_positive_int_or_none(
        "TPU_SPARSE_MLA_CHUNK_TOKENS"
    ),
    # Post-gather MoE token chunk size for communication-computation pipelining.
    # When set to 0, chunking and communication pipelining are disabled.
    "TPU_MOE_COLLECTION_CHUNK_SIZE": lambda: int(
        os.getenv("TPU_MOE_COLLECTION_CHUNK_SIZE") or "0"
    ),
    # Row-quantize MoE activations to fp8 before the DP/PCP all-gather and
    # restore them on arrival, so the gather moves one byte per element
    # instead of two while everything downstream of it is unchanged. Costs one
    # rounding of the activations plus a second collective for the row scales;
    # only takes effect on the grouped-matmul MoE path (the fused EP kernel
    # already carries fp8 on its own wire).
    "TPU_MOE_FP8_ALL_GATHER": env_bool("TPU_MOE_FP8_ALL_GATHER"),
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
    # On by default: a PCP, TP or DP Stage-3 producer registers a request's
    # KV blocks in the step that completes its prompt rather than in the step
    # after its finish response (pipeline producers always do).
    "TPU_RAIDEN_STAGE3_REGISTER_AHEAD": env_bool(
        "TPU_RAIDEN_STAGE3_REGISTER_AHEAD", default=True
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
    # Directory for the TPU offloading connector's storage tier, a third
    # tier behind host DRAM. Every block the connector offloads to DRAM is
    # also written under this directory. "" (the default) turns the tier off.
    # The raiden_storage_path key in kv_connector_extra_config wins over it.
    "RAIDEN_STORAGE_PATH": env_str("RAIDEN_STORAGE_PATH", ""),
    # Storage backend type for RAIDEN_STORAGE_PATH; "" means "posix", the
    # only type supported today.
    "RAIDEN_STORAGE_TYPE": env_str("RAIDEN_STORAGE_TYPE", ""),
    # Storage capacity in GiB, reported to the raiden store; "" leaves it
    # unset. Kept as a string here; raiden_store.py parses and validates it.
    "RAIDEN_STORAGE_CAPACITY_GB": env_str("RAIDEN_STORAGE_CAPACITY_GB", ""),
    # Further storage backend properties, passed to raiden unread as
    # comma-separated key=value pairs, e.g.
    # "direct_io=true,metadata_cache_max_entries=4096". The store's metadata
    # cache is tuned this way too: metadata_cache_max_entries (raiden's
    # default, 0, turns it off; -1 removes the limit) and
    # metadata_cache_ttl_secs (60 by default; -1 for no expiry). The
    # raiden_storage_properties key in kv_connector_extra_config wins key by
    # key.
    "RAIDEN_STORAGE_PROPERTIES": env_str("RAIDEN_STORAGE_PROPERTIES", ""),
    # Experimental, for testing only: lets the storage tier start under
    # pipeline parallelism, which is refused by default until end-to-end
    # validation completes. The
    # experimental_raiden_storage_skip_parallelism_check key in
    # kv_connector_extra_config wins over it.
    "EXPERIMENTAL_RAIDEN_STORAGE_SKIP_PARALLELISM_CHECK": env_bool(
        "EXPERIMENTAL_RAIDEN_STORAGE_SKIP_PARALLELISM_CHECK", default=False
    ),
    # Seconds; upper bound on a scheduler-side drain of in-flight offload
    # jobs whose blocks are about to be reused.
    "VLLM_TPU_OFFLOAD_WAIT_TIMEOUT_S": env_float(
        "VLLM_TPU_OFFLOAD_WAIT_TIMEOUT_S", 30.0
    ),
    # How many times an offload save whose transfer failed is retried.
    "VLLM_TPU_OFFLOAD_SAVE_RETRIES": env_int("VLLM_TPU_OFFLOAD_SAVE_RETRIES", 1),
    # MiB of one worker's KV that offload loads may have in flight at once
    # (0: no bound); the step's input uploads queue behind them.
    "VLLM_TPU_OFFLOAD_MAX_INFLIGHT_LOAD_MIB": env_int(
        "VLLM_TPU_OFFLOAD_MAX_INFLIGHT_LOAD_MIB", 128
    ),
    # Raiden copies (runs of host- and HBM-consecutive sub-blocks) offload
    # loads may have in flight at once (0: no bound); each holds the device
    # queue the step's programs wait in. Applies only with the MiB bound on.
    "VLLM_TPU_OFFLOAD_MAX_INFLIGHT_LOAD_RUNS": env_int(
        "VLLM_TPU_OFFLOAD_MAX_INFLIGHT_LOAD_RUNS", 0
    ),
    # Default of kv_connector_extra_config.contiguous_alloc_scan_factor: an
    # allocation of n KV blocks looks for consecutive ids among the oldest
    # min(factor x n, write-back window) free blocks (<= 1: off).
    "VLLM_TPU_OFFLOAD_CONTIGUOUS_ALLOC_SCAN_FACTOR": env_int(
        "VLLM_TPU_OFFLOAD_CONTIGUOUS_ALLOC_SCAN_FACTOR", 3
    ),
    # MiB of one worker's KV that offload saves may have in flight at once
    # (0: no bound); the next forward's KV write waits for them.
    "VLLM_TPU_OFFLOAD_MAX_INFLIGHT_STORE_MIB": env_int(
        "VLLM_TPU_OFFLOAD_MAX_INFLIGHT_STORE_MIB", 64
    ),
    # Scheduler: keep the trailing prefix-cache block that EAGLE/MTP normally
    # drops (controls vLLM's disable_eagle_block_drop). Host-only.
    "VLLM_TPU_DISABLE_EAGLE_BLOCK_DROP": env_bool(
        "VLLM_TPU_DISABLE_EAGLE_BLOCK_DROP", default=False
    ),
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
    # Physical device index per local rank ("0,2,1,3,4,6,5,7"); empty = native.
    "VLLM_TPU_DEVICE_ORDER": lambda: os.getenv("VLLM_TPU_DEVICE_ORDER", ""),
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
    "VLLM_TPU_SEGMENT_TOKENIZE": env_bool("VLLM_TPU_SEGMENT_TOKENIZE"),
    # Token budget of that cache (~12 B/token: id pointers plus piece text).
    "VLLM_TPU_SEGMENT_TOKENIZE_CACHE_TOKENS": env_nonnegative_int(
        "VLLM_TPU_SEGMENT_TOKENIZE_CACHE_TOKENS", 33554432
    ),
    # Recent prompts whose ids a new prompt reuses up to the last added token
    # they share (segment_tokenize.py). 0 keeps no prompts: every prompt is
    # split and looked up piece by piece.
    "VLLM_TPU_SEGMENT_TOKENIZE_PREFIX_PROMPTS": env_nonnegative_int(
        "VLLM_TPU_SEGMENT_TOKENIZE_PREFIX_PROMPTS", 0
    ),
    # API server: prime each request's decode stream with the shortest prompt
    # suffix of 4 to 23 tokens that decodes to whole characters, instead of
    # the whole prompt (detok_prime_suffix.py). Same text out.
    "VLLM_TPU_DETOK_PRIME_SUFFIX": env_bool("VLLM_TPU_DETOK_PRIME_SUFFIX"),
    # Run an MTP draft's loop steps 1..K-1 as one compiled program
    # (spec_decode/mtp_fused_loop.py). Off by default: one program per step.
    # TODO: support the two cases that still take the per-step loop:
    #   - GLM-5.2 / Gemma-4 MTP: IndexShare's per-chunk top-k restore, and a
    #     KV-sharing draft's fixed positions and seq_lens.
    #   - EP-DP lockstep: run_dp_dummy_draft only replays the per-step
    #     collective trace.
    "VLLM_TPU_FUSED_DRAFT_LOOP": env_bool("VLLM_TPU_FUSED_DRAFT_LOOP"),
    # After warmup, pin each worker's threads near its chip: "numa" (its
    # chip's NUMA node) or "slice" (own physical cores on that node).
    # See worker/cpu_pinning.py.
    "VLLM_TPU_CPU_PIN": env_with_choices(
        "VLLM_TPU_CPU_PIN", "off", ["off", "numa", "slice"]
    ),
    # Non-greedy sampling filters the vocab to this many 128-logit blocks,
    # ranked by block max, before running top-k (and any subsequent top-p).
    # 0 searches the full vocab. Used only when every active request has
    # 1 <= top_k <= value // 2 and no grammar mask applies.
    "TPU_SAMPLER_TOPK_CANDIDATES": env_nonnegative_int(
        "TPU_SAMPLER_TOPK_CANDIDATES", 0
    ),
    # Chunk the vision encoder over video frames to bound peak VMEM: encode at
    # most this many patches (t*h*w) per vision forward, then concatenate the
    # per-chunk outputs. 0 disables (encode the whole video in one batch).
    "MM_ENCODER_FRAME_CHUNK_PATCH_SIZE": env_nonnegative_int(
        "MM_ENCODER_FRAME_CHUNK_PATCH_SIZE", 0
    ),
    # Pooling models: run LAST/CLS/MEAN embed pooling through the AOT-compiled
    # static pooler over the (token, request) bucket grid. 0 falls back to the
    # eager vLLM pooler (finished-mask gating still applies).
    "VLLM_TPU_STATIC_POOLER": env_bool("VLLM_TPU_STATIC_POOLER", True),
    # Pooling models: KV cache token budget. -1 (default) derives a
    # deterministic cap from the scheduler config, 0 disables the cap (all
    # post-profile HBM goes to KV), N > 0 caps KV at N tokens.
    "VLLM_TPU_POOLING_KV_CACHE_TOKENS": env_int("VLLM_TPU_POOLING_KV_CACHE_TOKENS", -1),
    # SrptPrefillScheduler: consecutive steps a running prefill chunk may go
    # without getting one KV block of tokens before it moves ahead of the
    # other prefill chunks and is no longer held (0 disables hold-back).
    # Prefixed with VLLM_ so vLLM's Ray worker env propagation
    # copies it automatically to DP/Ray engine-core actors.
    "VLLM_TPU_SRPT_MAX_CONSECUTIVE_HOLDS": env_nonnegative_int(
        "VLLM_TPU_SRPT_MAX_CONSECUTIVE_HOLDS", 8
    ),
    # SrptPrefillScheduler: cap on a step's attention work, sum of
    # n * (context + n / 2) over its scheduled chunks; while some DP rank
    # decodes, prefill chunks are shrunk to stay under it (0 disables).
    "VLLM_TPU_SRPT_ATTN_WORK_CAP": env_nonnegative_int(
        "VLLM_TPU_SRPT_ATTN_WORK_CAP", 0
    ),
    # SrptPrefillScheduler: a chunk shrunk by the attention work cap ends on a
    # multiple of this many tokens, rounded down (the attention kernel's query
    # tile).
    "VLLM_TPU_SRPT_ATTN_TILE_TOKENS": env_nonnegative_int(
        "VLLM_TPU_SRPT_ATTN_TILE_TOKENS", 32
    ),
    # PrefillSpacingScheduler: decode-only time owed after a step that runs a
    # chunk of a long prompt, as a fraction of that step's time (0 disables
    # spacing; prefill chunks are still ordered shortest first).
    "VLLM_TPU_PREFILL_SPACING_FRAC": env_nonnegative_float(
        "VLLM_TPU_PREFILL_SPACING_FRAC", 0.5
    ),
    # PrefillSpacingScheduler: a prompt is long, and its chunks are spaced,
    # while at least this many of its prompt tokens are left to compute.
    "VLLM_TPU_PREFILL_SPACING_MIN_TOKENS": env_nonnegative_int(
        "VLLM_TPU_PREFILL_SPACING_MIN_TOKENS", 8192
    ),
    # PrefillSpacingScheduler: TPOT target in ms. Prefill is deferred while a
    # long-chunk step would push a decoding request that can still meet it past
    # it (TPOT projected from max_tokens: only acts when clients set max_tokens
    # with ignore_eos; 0 disables).
    "VLLM_TPU_PREFILL_TPOT_TARGET_MS": env_nonnegative_float(
        "VLLM_TPU_PREFILL_TPOT_TARGET_MS", 0.0
    ),
    # PrefillSpacingScheduler: longest run of steps, in seconds, that the TPOT
    # target alone may defer prefill for; the next step then runs prefill.
    "VLLM_TPU_PREFILL_TPOT_MAX_HOLD_S": env_nonnegative_float(
        "VLLM_TPU_PREFILL_TPOT_MAX_HOLD_S", 10.0
    ),
    # PrefillSpacingScheduler: while the TPOT target defers prefill, still run
    # whole remaining prefills up to the largest prefill-token bin (512-4096)
    # whose measured step time fits every decoding request's slack.
    "VLLM_TPU_PREFILL_TPOT_PRICED": env_bool("VLLM_TPU_PREFILL_TPOT_PRICED"),
    # PrefillSpacingScheduler, priced hold: a prefill-token bin fits only while
    # every decoding request's slack covers this many times its extra step time.
    "VLLM_TPU_PREFILL_TPOT_FIT_HORIZON": env_nonnegative_float(
        "VLLM_TPU_PREFILL_TPOT_FIT_HORIZON", 1.0
    ),
    # PrefillSpacingScheduler: the TPOT target defers prefill while a decoding
    # request's slack is below this many long-chunk step prices (long minus
    # decode step time). Above 1 it also covers the step async scheduling has
    # already queued when the decision is made.
    "VLLM_TPU_PREFILL_TPOT_HOLD_HORIZON": env_nonnegative_float(
        "VLLM_TPU_PREFILL_TPOT_HOLD_HORIZON", 1.0
    ),
    # PrefillSpacingScheduler: the TPOT target does not defer prefill while a
    # pending prefill (waiting or chunking) arrived more than this many seconds
    # ago, which bounds how long holds starve a prompt's TTFT. 0 turns it off.
    "VLLM_TPU_PREFILL_TPOT_MAX_WAIT_S": env_nonnegative_float(
        "VLLM_TPU_PREFILL_TPOT_MAX_WAIT_S", 0.0
    ),
    # PrefillSpacingScheduler: project a decoding request's steps left at the
    # mean time of a step of any kind (prefill steps included), not at the
    # decode-only step time.
    "VLLM_TPU_PREFILL_TPOT_PROJECT_MEAN": env_bool(
        "VLLM_TPU_PREFILL_TPOT_PROJECT_MEAN"
    ),
    # PrefillSpacingScheduler: decode-only time owed after a long chunk is paid
    # only while a decoding request the TPOT target protects has less slack
    # than this many long-chunk step prices, and forgiven otherwise. 0 always
    # pays it.
    "VLLM_TPU_PREFILL_SPACING_SLACK_HORIZON": env_nonnegative_float(
        "VLLM_TPU_PREFILL_SPACING_SLACK_HORIZON", 0.0
    ),
    # Raiden KV offload: when a request finishes, move the host-resident prefix
    # of its KV chain to the most recently used end of the host pool's LRU
    # (head last), so a live conversation's oldest chunks are not evicted first.
    "VLLM_TPU_OFFLOAD_TOUCH_ON_FINISH": env_bool("VLLM_TPU_OFFLOAD_TOUCH_ON_FINISH"),
}


def __getattr__(name: str) -> Any:
    """
    Gets environment variables lazily.

    NOTE: After enable_envs_cache() invocation (which triggered after service
    initialization), all environment variables will be cached.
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


def __dir__() -> list[str]:
    return list(environment_variables.keys())


def use_raiden_glm_admission() -> bool:
    """True when Raiden KV-cache manager and GLM Stage-3 admission are both enabled."""
    mod = sys.modules[__name__]
    return bool(mod.TPU_USE_RAIDEN_KV_CACHE_MANAGER and mod.TPU_RAIDEN_GLM_ADMISSION)


def is_indexer_kv_cache_mode_explicit() -> bool:
    """True when VLLM_TPU_INDEXER_KV_CACHE_MODE was explicitly set."""
    return "VLLM_TPU_INDEXER_KV_CACHE_MODE" in os.environ
