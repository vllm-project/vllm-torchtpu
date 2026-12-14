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
    TPU_ATTN_MOE_OVERLAP_FP8_ALL_GATHER: bool = False
    TPU_K3_SP_PREFILL: bool = False
    TPU_DCP_MLA_TOPK_CAP: int = 0
    TPU_DCP_MLA_TOPK_CAP_CHUNK: int = 256
    TPU_DCP_LSE_MERGE_A2A: bool = False
    TPU_DCP_LSE_MERGE_A2A_MAX_TOKENS: int = 64
    TPU_DCP_RS_OUT_PRECISION: bool = True
    TPU_MLA_SPARSE_SPLIT_Q: bool = False
    USE_TPU_PCP_MANAGER: bool = False
    TPU_PCP_KV_WORKSPACE_TOKENS: int = 1048576
    TPU_PCP_KV_CHUNK_TOKENS: int = 65536
    JAX_PLATFORMS: str = ""
    TPU_ACCELERATOR_TYPE: str | None = None
    TPU_NAME: str | None = None
    TPU_LIBRARY_PATH: str | None = None
    TPU_WORKER_ID: str | None = None
    TPU_VISIBLE_DEVICE_PATHS: str = ""
    LWS_WORKER_INDEX: int | None = None
    LWS_LEADER_ADDRESS: str = ""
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
    TPU_MOE_REQUANT_CHUNK_BYTES: int = 1 << 30
    TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL: bool | None = None
    TPU_SKIP_MAMBA_SCHEDULER_BLOCKS: bool = True
    TPU_USE_RAIDEN_KV_CACHE_MANAGER: bool = False
    TPU_RAIDEN_QWEN35_ADMISSION: bool = False
    TPU_RAIDEN_KIMIK3_ADMISSION: bool = False
    TPU_RAIDEN_GLM_ADMISSION: bool = False
    TPU_RAIDEN_DSV4_ADMISSION: bool = False
    TPU_KV_RESHARD_TRANSPORT: str = "raiden"
    TPU_RAIDEN_CONTROLLER_ADDRESS: str = ""
    TPU_RAIDEN_JOB_NAME: str = ""
    TPU_RAIDEN_ENGINE_ID: str = "0"
    TPU_RAIDEN_TRANSFER_PARALLELISM: int = 8
    TPU_RAIDEN_TRANSFER_STREAMS: int = 0
    TPU_RAIDEN_DST_SHARDS: int | None = None
    TPU_RAIDEN_POOL_TAGS_PER_LAYER: bool = False
    TPU_RAIDEN_MAX_TRANSFER_TOKENS: int | None = None
    TPU_RAIDEN_RESHARD_IMPL: str = "controller"
    TPU_RAIDEN_ADVERTISE_HOST: str = ""
    TPU_RAIDEN_RESHARD_PORT_BASE: int = 27000
    TPU_RAIDEN_STORE_DISPATCH_PORT_BASE: int = 27100
    TPU_RAIDEN_PREFIX_AWARE_LOAD: bool = False
    TPU_RAIDEN_HANDOFF_ALIGN_TOKENS: int = 0
    USE_MOE_SPARSE_CORE: bool = True
    ONEHOT_MOE_PERMUTE_THRESHOLD: int | None = None
    TPU_MOE_SEQUENCE_PARALLEL: bool = False
    TPU_MOE_OWNER_OUTPUT_MODE: str = "off"
    TPU_MOE_DENSE_EXPERT_THRESHOLD: int = 0
    FUSED_MOE_DECODE_KERNEL: bool = False
    FUSED_MOE_DECODE_KERNEL_MAX_TOKENS: int = 256
    VLLM_TPU_MOE_DECODE_AR_H8_MIN_ROWS: int = 0
    VLLM_TPU_MOE_DECODE_AR_REDUCE: str = ""
    TPU_MOE_SINGLE_SORT: bool = True
    TPU_MOE_COUNTING_SORT: bool = True
    USE_MOE_TP_DECODE_KERNEL: bool = False
    RAGGED_GATHER_REDUCE_VERSION: str = "v2"
    USE_PHASED_PROFILER: bool = False
    TPU_KERNEL_ITER_MODE: bool = False
    TPU_KERNEL_RELOAD_MODULES: str = ""
    TPU_GREEDY_TOP_TOKENS: bool = False
    TPU_DP_VOCAB_PARALLEL: bool = False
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
    TPU_GDN_PREFILL_CHECKPOINT: bool = True
    TPU_MOE_SKIP_PADDED_TOKENS: bool = False
    VLLM_TPU_PADDING_STATE_BEFORE_ARM: bool = False
    TPU_MOE_HIERARCHICAL_EP: bool = False
    TPU_MOE_ROUTER_TOPK: str = "rowmax"
    TPU_MOE_EP_HIER_RS: str = "off"
    TPU_MOE_EP_HIER_RS_FP8_STATIC_SCALE: float | None = None
    USE_MOE_FUSED_EP_KERNEL: bool = False
    MOE_FUSED_EP_KERNEL_IMPL: str | None = None
    MOE_FUSED_EP_ENABLE_W4A8: bool = False
    MOE_ADAPTIVE_COMBINE_LANDED: bool = False
    MOE_ADAPTIVE_PREFILL_RUNGS: bool = False
    MOE_FUSED_EP_KERNEL_MIN_TOKENS: int = 1024
    MOE_FUSED_EP_V2_SHARDED_PLAN: bool = False
    MOE_FUSED_EP_SORTED_GATHER: bool = False
    MOE_FUSED_EP_V2_HEIGHT_RUNGS_OVERRIDE: int = 0
    MOE_FUSED_EP_V2_AGQ_MIN_LOCAL_TOKENS: int = 1024
    TPU_EXPERT_PLACEMENT: str = ""
    TPU_LATENT_PROJ_INTRA_CHIP_TP: bool = False
    TPU_DSV4_ATTN_INTRA_CHIP_TP: bool = False
    TPU_TOKEN_BUCKET_EXTRA: list[int] = []
    TPU_TOKEN_BUCKET_LINEAR: bool = False
    TPU_PP_LONE_PROMPT_CHUNKS: bool = True
    TPU_PP_EQUAL_COST_CHUNKS: bool = True
    TPU_PP_CHUNK_SLACK: float = 0.1
    TPU_PP_HANDOFF_DEPTH: int = 2
    TPU_KV_CACHE_GROUP_SIZE_RULE: str = "min"
    TPU_PP_HANDOFF: str = "buffered"
    TPU_PP_RING_DEPTH: int = 2
    TPU_PP_EXTRA_STEPS_IN_FLIGHT: int = -1
    TPU_PP_WARM_FIRST: bool = False
    TPU_PP_WARM_FIRST_AGING: float = 10000.0
    TPU_PP_WARM_FIRST_TIER: bool = False
    TPU_PP_WARM_FIRST_WINDOW: int = 128
    TPU_PP_WARMUP_BARRIER: bool = False
    TPU_PP_MTP_WARMUP_BARRIER: bool = False
    TPU_ROPE_CACHE_TRUNCATE: bool = False
    TPU_ROPE_CACHE_ROW_MAJOR: bool = False
    TPU_MOE_HASH_TABLE_ROW_MAJOR: bool = False
    TPU_PARALLEL_PRECOMPILE: bool = False
    TPU_PRECOMPILE_BIGGEST_FIRST: bool = False
    TPU_PRECOMPILE_PEER_REPLAY: bool = False
    TPU_PRECOMPILE_PEER_WAIT_S: float = 600.0
    TPU_PRECOMPILE_TRACE_FIRST: bool = False
    VLLM_TPU_RELOAD_COMPILED_EXECUTABLE: bool = False
    TPU_STREAMIDX_CHUNK_TOKENS: int | None = None
    TPU_SPEC_STATIC_VERIFY: bool = True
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
    RUNAI_STREAMER_MEMORY_LIMIT: int | None = None
    TPU_SPARSE_MLA_NOPE_LAYOUT: str = "sparsecore"
    TPU_SPARSE_MLA_ROPE_LAYOUT: str = "sparsecore"
    TPU_KV_TRANSFER_PORT: str = "9100"
    TPU_P2P_WAIT_PULL_TIMEOUT: int = 120
    TPU_RAIDEN_STAGE3_STATUS_PROBE_S: float = 1.0
    TPU_RAIDEN_STAGE3_DEFERRED_SUBMIT: bool = True
    TPU_RAIDEN_STAGE3_REGISTER_AHEAD: bool = True
    TPU_RAIDEN_STAGE3_REGISTRATION_WAIT_S: float = 30.0
    VLLM_TPU_STAGE3_PARK_SEND_REGISTRATION: bool = False
    VLLM_TPU_STAGE3_EARLY_TERMINAL_HOLD_S: float = 60.0
    TPU_RAIDEN_TEST_REGISTRATION_DELAY_S: float = 0.0
    TPU_RAIDEN_POOL_STAGING_LEASES: int = 8
    TPU_RAIDEN_POOL_STAGING_BUDGET_MB: int = 0
    TPU_RAIDEN_POOL_STAGING_WINDOW_BLOCKS: int = 0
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
    TORCH_TPU_TIER2_COMPILATION_CACHE: str = ""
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
    VLLM_TPU_OFFLOAD_TELEMETRY_S: float = 60.0
    VLLM_TPU_PREFIX_LOOKUP_LOG: bool = False
    VLLM_TPU_OFFLOAD_TIER_CLASSES: bool = False
    VLLM_TPU_OFFLOAD_TIER_CLASS_RATIO: float = 4.7
    VLLM_TPU_OFFLOAD_TIER_KEY_ROWS: bool = False
    VLLM_TPU_OFFLOAD_TIER_EVICT_POLICY: str = ""
    VLLM_TPU_OFFLOAD_TIER_SLRU_PROBATION_FRAC: float = 0.25
    VLLM_TPU_OFFLOAD_TIER_SKIP_SUPERSEDED: bool = False
    VLLM_TPU_OFFLOAD_TIER_DEMOTE_SUPERSEDED: bool = False
    VLLM_TPU_OFFLOAD_TIER_FIRST_TURN_PROBATION: bool = False
    VLLM_TPU_OFFLOAD_PROMPT_TAIL_UNIT: str = ""
    VLLM_TPU_OFFLOAD_DIVERGENT_HITS: bool = False
    VLLM_TPU_OFFLOAD_TIER_POLICY: str = "write_through"
    VLLM_TPU_OFFLOAD_VICTIM_ASYNC: int = 0
    VLLM_TPU_OFFLOAD_YOUNG_GUARD: str = "passes"
    VLLM_TPU_OFFLOAD_TIER_EXCLUSIVE: bool = False
    VLLM_TPU_OFFLOAD_LOAD_FENCE: str = "off"
    VLLM_TPU_DISABLE_EAGLE_BLOCK_DROP: bool = False
    VLLM_TPU_MAMBA_CHECKPOINT_RETENTION: bool = False
    VLLM_TPU_MAMBA_PIN_HIT_CHECKPOINT: bool = False
    VLLM_TPU_PP_LAST_ASYNC_OUTPUT: bool = False
    VLLM_TPU_PP_LAST_ASYNC_PREFILL_DRAFTER: bool = False
    VLLM_TPU_KV_LOAD_STARTS_PER_STEP: int = 0
    VLLM_TPU_KV_DECODE_FAST_PATH: bool = False
    VLLM_TPU_ARRIVAL_TOUCH: bool = False
    VLLM_TPU_PIN_WAITING_PREFIX: bool = False
    VLLM_TPU_PIN_WAITING_MAX_FRAC: float = 0.35
    VLLM_TPU_PIN_WAITING_RESERVE_FRAC: float = 0.25
    TPU_SHARDED_LOAD_SYNC_EVERY: int = 512
    VLLM_TPU_MXFP4_DEVICE_DEQUANT: bool = True
    VLLM_TPU_DEBUG_PCP_LAYOUT: bool = False
    TPU_LOCAL_RANK_OFFSET: int = 0
    VLLM_TPU_DEVICE_ORDER: str = ""
    DEBUG_TPU_LOCAL_RANK_OFFSET: int = 0
    TORCH_TPU_BASE_PORT: int = 8070
    TORCH_TPU_MP_RENDEZVOUS_PORT: int | None = None
    VLLM_TPU_FAST_TOKEN_SUBSTITUTION: bool = False
    VLLM_TPU_FUSED_DRAFT_LOOP: bool = False
    TPU_SAMPLER_TOPK_CANDIDATES: int = 0
    MM_ENCODER_FRAME_CHUNK_PATCH_SIZE: int = 0
    VLLM_TPU_STATIC_POOLER: bool = True
    VLLM_TPU_POOLING_KV_CACHE_TOKENS: int = -1
    VLLM_TPU_SRPT_MAX_CONSECUTIVE_HOLDS: int = 8
    VLLM_TPU_SRPT_ATTN_WORK_CAP: int = 0
    VLLM_TPU_SRPT_ATTN_TILE_TOKENS: int = 32
    VLLM_TPU_MEGAKERNEL: str = ""
    VLLM_TPU_EXPERIMENTAL_USE_RUST: bool = False
    VLLM_TPU_EXPERIMENTAL_RVLLM_BINARY: str = ""
    VLLM_TPU_STALL_WATCHDOG_S: float = 0.0
    VLLM_TPU_LOOP_LAG_WATCHDOG_S: float = 30.0
    VLLM_TPU_FREEZE_PYSPY_S: float = 120.0
    VLLM_TPU_REASONING_COUNT_SKIP_TOOLS: bool = False
    VLLM_TPU_REASONING_COUNT_FAST: bool = False
    VLLM_TPU_SEGMENT_TOKENIZE: bool = False
    VLLM_TPU_SEGMENT_TOKENIZE_CACHE_TOKENS: int = 33554432
    VLLM_TPU_SEGMENT_TOKENIZE_VERIFY: bool = False
    VLLM_TPU_ENVS_FREEZE: bool = False
    VLLM_TPU_GIL_SWITCH_INTERVAL_US: int = 0
    VLLM_TPU_LOG_POST_WARMUP_COMPILES: bool = False
    VLLM_TPU_KV_BUDGET_PIN_TOLERANCE: float = 0.0
    VLLM_TPU_QSA_DCP_FINE_PREFIX: bool = False
    VLLM_TPU_QSA_DCP_FINE_PREFIX_SEQ_TAIL: bool = False
    VLLM_TPU_QSA_DCP_FINE_PREFIX_CONNECTOR: bool = False
    VLLM_TPU_KV_COORD_TAIL_SCAN: bool = False
    VLLM_TPU_KV_COORD_GROUP_REPLAY: bool = False
    VLLM_TPU_PAW_SKIP_FULL: bool = False
    VLLM_TPU_SPLIT_DIRECT_CALL: bool = False
    VLLM_TPU_GDN_WINDOW_LOG: bool = False
    VLLM_TPU_GDN_SEED_COPY_PACKED: bool = False
    VLLM_TPU_GDN_SEED_COPY_PACKED_CHECK: int = 0
    VLLM_TPU_INBUILD: bool = False
    VLLM_TPU_INBUILD_CHECK: int = 0
    TPU_QWEN4_HC_UP_ROW_MAJOR: bool = False
    VLLM_TPU_MTP_DRAFT_ROWS: bool = False
    VLLM_TPU_MTP_DRAFT_DECODE_ROWS: bool = False
    VLLM_TPU_MTP_DRAFT_SKIP_INDEXER_WRITES: bool = False
    VLLM_TPU_MTP_DRAFT_PADDING_MASK: bool = False
    VLLM_TPU_HOST_LEAN: bool = False
    VLLM_TPU_DIRECT_DISPATCH: bool = False
    VLLM_TPU_FP4_DECODE_EXPERTS: bool = False
    VLLM_TPU_VPS_GATHER_ONE: bool = False
    VLLM_TPU_VFY_FOLD_STATE: bool = False
    VLLM_TPU_MK_L47_SINK_OFF: bool = False
    VLLM_TPU_OFFLOAD_HOST_HEADROOM_BYTES: int = 0
    QWEN4_EXP_HOST_TIER_POLICY: str = ""
    QWEN4_EXP_PD_DRAFT_CACHE: str = ""
    VLLM_TPU_OFFLOAD_MOONCAKE: str = ""
    VLLM_TPU_OFFLOAD_MOONCAKE_BATCH: str = ""
    VLLM_TPU_OFFLOAD_MOONCAKE_BUFFER_MB: str = ""
    VLLM_TPU_OFFLOAD_MOONCAKE_COPY: str = ""
    VLLM_TPU_OFFLOAD_MOONCAKE_DEVICE: str = ""
    VLLM_TPU_OFFLOAD_MOONCAKE_GET_TIMEOUT_S: str = ""
    VLLM_TPU_OFFLOAD_MOONCAKE_GROUPS: str = ""
    VLLM_TPU_OFFLOAD_MOONCAKE_KEY_PREFIX: str = ""
    VLLM_TPU_OFFLOAD_MOONCAKE_LEAD: str = ""
    VLLM_TPU_OFFLOAD_MOONCAKE_LOCAL_HOST: str = ""
    VLLM_TPU_OFFLOAD_MOONCAKE_LOW: str = ""
    VLLM_TPU_OFFLOAD_MOONCAKE_MASTER: str = ""
    VLLM_TPU_OFFLOAD_MOONCAKE_MAX_OPS: str = ""
    VLLM_TPU_OFFLOAD_MOONCAKE_METADATA: str = ""
    VLLM_TPU_OFFLOAD_MOONCAKE_METADATA_PORT: str = ""
    VLLM_TPU_OFFLOAD_MOONCAKE_PATH: str = ""
    VLLM_TPU_OFFLOAD_MOONCAKE_POOL_GB: str = ""
    VLLM_TPU_OFFLOAD_MOONCAKE_PROTOCOL: str = ""
    VLLM_TPU_OFFLOAD_MOONCAKE_PUT_TIMEOUT_S: str = ""
    VLLM_TPU_OFFLOAD_MOONCAKE_READ: str = ""
    VLLM_TPU_OFFLOAD_MOONCAKE_SEGMENT_MB: str = ""
    VLLM_TPU_OFFLOAD_MOONCAKE_STAGING: str = ""
    VLLM_TPU_OFFLOAD_MOONCAKE_THREADS: str = ""
    VLLM_TPU_OFFLOAD_POOL_DEMOTE: str = ""
    VLLM_TPU_OFFLOAD_POOL_DEMOTE_BATCH: str = ""
    VLLM_TPU_OFFLOAD_POOL_DEMOTE_LOW: str = ""
    VLLM_TPU_OFFLOAD_POOL_DEMOTE_SERIAL: str = ""
    VLLM_TPU_OFFLOAD_POOL_REGISTRY: str = ""
    VLLM_TPU_OFFLOAD_POOL_WAIT_S: str = ""
    VLLM_TPU_VERIFY_SHARD_TOPK: int = 0
    VLLM_TPU_GC_AT_WAITS: bool = False
    VLLM_TPU_GC_FREEZE: bool = False
    VLLM_TPU_GC_UNTRACK_TOKEN_LISTS: bool = False
    VLLM_TPU_GC_GEN2_THRESHOLD: int = 0
    VLLM_TPU_GC_GEN2_PERIOD_S: float = 0.0
    VLLM_TPU_GC_CENSUS: str = ""
    VLLM_TPU_DRAFT_LOAD_INDEXED_SHARDS: bool = False
    VLLM_TPU_DRAFT_TOP_TOKENS: bool = False
    VLLM_TPU_VERIFY_FUSED: bool = False
    VLLM_TPU_DRAFT_SEED_FUSED: bool = False
    VLLM_TPU_DRAFT_SEED_DEVICE_INDICES: bool = False
    VLLM_TPU_PROPOSE_DEVICE_CONSTANTS: bool = False
    VLLM_TPU_VPS_VERIFY: bool = False
    VLLM_TPU_VPS_VFY_ONE: bool = False
    VLLM_TPU_VPS_DRAWS: str = "full"
    VLLM_TPU_VPS_WARM_DRAWS: int = 0
    VLLM_TPU_VPS_FALLBACK_ROWS: int = 0
    VLLM_TPU_VPS_FUSED_READ_OFFSETS: bool = False
    VLLM_TPU_VPS_INGRAPH_RNG: bool = False
    VLLM_TPU_VPS_TOPK_CUTOFF: bool = False
    VLLM_TPU_VPS_TOPK_KEYS: bool = False
    VLLM_TPU_HXS_VERIFY_FUSE: str = "0"
    VLLM_TPU_VPS_STATS_EVERY: int = 1000
    VLLM_TPU_VFY_WARM_ALIAS: bool = False
    VLLM_TPU_L4_SAMP_FB_ORDER: bool = False
    VLLM_TPU_L4_SAMP_SNAP: bool = False
    VLLM_TPU_L4_VPS_STATS_ASYNC: bool = False
    VLLM_TPU_SPEC_VERIFY_PRECOMPILE_SERVED_ONLY: bool = False
    VLLM_TPU_SPEC_VERIFY_PRECOMPILE_MAX_SEQS: int = 0
    VLLM_TPU_SPEC_VERIFY_PRECOMPILE_FULL_DRAFT_MAX_SEQS: int = 0
    VLLM_TPU_SPEC_TAIL_COMPILED: bool = False
    VLLM_TPU_SPEC_TAIL_REJ_PAD: bool = False
    VLLM_TPU_DRAFT_ASM_FOLD: bool = False
    VLLM_TPU_DRAFT_ASM_CHECK_STEPS: int = 0
    VLLM_TPU_DRAFT_ASM_AB: str = ""
    VLLM_TPU_DRAFT_ASM_CARRY_LOOP: bool = False
    VLLM_TPU_DRAFT_ASM_ONE: bool = False
    VLLM_TPU_DRAFT_ASM_CARRY_LOOP_AB: str = ""
    VLLM_TPU_DRAFT_ASM_ONE_AB: str = ""
    VLLM_TPU_DRAFT_ASM_CAP: bool = False
    VLLM_TPU_PD_PROMPT_TAIL: int = 0
    VLLM_TPU_PREFIX_DEMOTE_STALE_CHECKPOINT: bool = False
    VLLM_TPU_ADMIT_OFF: int = 0
    VLLM_TPU_ADMIT_OFF_DEFER: int = 0
    VLLM_TPU_POSTFWD_FUSED: bool = False
    VLLM_TPU_FAST_COMPILED_CALL: bool = False
    VLLM_TPU_FAST_CALL_GUARD_MEMO: str = ""
    VLLM_TPU_FAST_CALL_DROP_GLOBAL_STATE: bool = False
    VLLM_TPU_FAST_CALL_LOG_EVERY: int = 200
    VLLM_TPU_FAST_CALL_HELPERS: bool = False
    VLLM_TPU_DEFER_FIN: bool = False
    VLLM_TPU_FANIN_LATE: bool = False
    VLLM_TPU_PREPROC_IN_WAIT: int = 0
    VLLM_TPU_PROMPT_TOKEN_ARRAY: bool = False
    VLLM_TPU_NEWREQ_BLKARR: bool = False
    VLLM_TPU_NEWREQ_REFRESH_SKIP: bool = False
    VLLM_TPU_LOG_STEP_BUCKETS: int = 0
    VLLM_TPU_PAM_INCR: bool = False
    VLLM_TPU_GC_WORKER: int = 0
    VLLM_TPU_GC_WORKER_LOG: bool = False
    VLLM_TPU_WARMUP_HOST_RELEASE: bool = False
    VLLM_TPU_WARMUP_DROP_FILES: str = ""
    VLLM_TPU_HD_REQVEC: bool = False
    VLLM_TPU_HD_STAGE_CPU: bool = False
    VLLM_TPU_L6_SEED_SPEC: bool = False
    TPU_NO_CODE_FUNCTIONS_MAX_TOKENS: int = 0
    VLLM_TPU_PEER_REPLAY_CLAIMS: bool = False
    VLLM_TPU_PEER_REPLAY_GROUPS: bool = False
    VLLM_TPU_WARM_SPEC_LOGITS_LENGTHS: bool = True
    VLLM_TPU_PINNED_TOKEN_COPY: bool = False
    VLLM_TPU_SAMPLING_PARAMS_REUSE: bool = False
    # Seeded sampling: seeded requests sample from their per-request generators.
    VLLM_TPU_SEEDED_SAMPLING: bool = False
    VLLM_TPU_STAGE_ENTRIES_CACHE: bool = False
    VLLM_TPU_LAND_PACE: str = ""
    VLLM_TPU_VERIFY_ASYNC: bool = False
    VLLM_TPU_DEFER_PREV_RESULTS_WAIT: bool = False
    VLLM_TPU_PD_CONSUMER_DEFER: bool = False
    VLLM_TPU_DRAFT_SEED_WARM_ALL: bool = False
    VLLM_TPU_FUSED_READ_OFFSET_UPDATE: bool = False
    VLLM_TPU_GLUE_FOLD: bool = False
    VLLM_TPU_GLUE_FOLD_CHECK: int = 0
    VLLM_TPU_BLOCK_TABLE_UPLOAD_REUSE: bool = False
    VLLM_TPU_MAMBA_INDICES_REUSE: bool = False
    VLLM_TPU_STAGE_TIMING_ONLY_WITH_SINK: bool = False
    VLLM_TPU_STAGE_TIMING_OFF: bool = False
    VLLM_TPU_CPU_PIN: str = "off"
    VLLM_TPU_CPU_PIN_RESERVE: int = 2
    VLLM_TPU_CPU_PIN_ENGINE: str = "off"
    VLLM_TPU_CPU_PIN_MIGRATE: bool = False
    VLLM_TPU_CPU_PIN_SKIP_CPUS: str = ""
    VLLM_TPU_CPU_IRQ_DUMP_S: float = 0.0
    VLLM_TPU_CPU_PROBE_S: float = 0.0
    VLLM_TPU_AFFINITY_MAIN: str = ""
    VLLM_TPU_AFFINITY_STEP: str = ""
    VLLM_TPU_AFFINITY_RAIDEN: str = ""
    VLLM_TPU_AFFINITY_ENGINE: str = ""
    VLLM_TPU_AFFINITY_API: str = ""
    VLLM_TPU_AFFINITY_TOPOLOGY: str = ""
    VLLM_TPU_AFFINITY_POOL_WIDTH: str = ""
    VLLM_TPU_STAGED_WALK_CLASS_GATHER: bool = False
    VLLM_TPU_WARMED_SUBSTITUTE_SOURCE: bool = False
    VLLM_TPU_QSA_BF16_REDUCE_PRECISION: bool = False
    VLLM_TPU_QSA_MAIN_PAD_TILE: bool = False
    VLLM_TPU_QSA_INDEXER_BALANCED_SHARD: bool = False
    VLLM_TPU_QSA_PREFILL_ACTIVE_PREFIX: bool = False
    VLLM_TPU_QSA_DECODE_REQUEST_SHARD: bool = False
    VLLM_TPU_QSA_DECODE_REQUEST_SHARD_MIN_ROWS: int = 0
    VLLM_TPU_QSA_DECODE_RPA_UNION_O1S: int = 0
    VLLM_TPU_RPA_SCHEDULE_HBM_O1S: bool = False
    VLLM_TPU_QSA_DECODE_RPA_FETCH: str = ""
    TPU_QWEN4_HC_DECODE_UP_T: bool = False
    TPU_QWEN4_HC_DECODE_WIDE_MIN_ROWS: int = 0
    VLLM_TPU_QWEN4_PP_NO_RESIDUAL: bool = False
    VLLM_TPU_PLE_UNIFORM_COND: bool = False
    VLLM_TPU_PLE_HOST_PREFETCH: bool = False
    VLLM_TPU_PLE_HOST_PREFETCH_CHECK: int = 0
    VLLM_TPU_SERIALIZE_COPY_WAIT: bool = False
    VLLM_TPU_KVL_INWAIT: bool = False
    VLLM_TPU_KVL_OFFTHREAD: bool = False
    QWEN4_EXP_PD_LOCAL_ADMISSION: bool = False
    VLLM_TPU_BLOCK_TABLE_STAGE_INC: bool = False
    VLLM_TPU_BLOCK_TABLE_STAGE_INC_CHECK: int = 0
    VLLM_TPU_KV_TWIN_GROUPS: bool = False
    VLLM_TPU_SAMPLING_COPY_FULL: bool = False
    VLLM_TPU_L6_FENCE_SKIP: str = ""
    VLLM_TPU_L6_STEADY_STEP: str = ""
    VLLM_TPU_L6_STEADY_STEP_CHECK: int = 0
    VLLM_TPU_L6_DECODE_CARRY: str = ""
    VLLM_TPU_L6_DECODE_CARRY_CHECK: int = 0
    VLLM_TPU_L6_CARRY_LEAN: str = ""
    VLLM_TPU_L6_CARRY_LEAN_CHECK: int = 0
    VLLM_TPU_L6_PREP_SHORT: str = ""
    VLLM_TPU_L6_PREP_SHORT_CHECK: int = 0
    VLLM_TPU_L6_TOKEN_LISTS: str = ""
    VLLM_TPU_L6_TOKEN_LISTS_CHECK: int = 0
    VLLM_TPU_L6_ADAPT_CARRY: str = ""
    VLLM_TPU_L6_ADAPT_CARRY_CHECK: int = 0
    VLLM_TPU_L6_ENGINE_ALLOC_FAST: str = ""
    VLLM_TPU_L6_ENGINE_ALLOC_FAST_CHECK: int = 0
    VLLM_TPU_L6_MK_CTX: str = ""
    VLLM_TPU_L6_MK_CTX_CHECK: int = 0
    VLLM_TPU_L6_MK_THIN_TT: str = ""
    VLLM_TPU_L6_MK_THIN_TT_CHECK: int = 0
    VLLM_TPU_L6_AOT_SKIP: str = ""
    VLLM_TPU_L6_AOT_SKIP_CHECK: int = 0
    VLLM_TPU_S3_SUBMARKS: bool = False
    VLLM_TPU_S3_REGISTER_AHEAD_CLIP: bool = False
    VLLM_TPU_L6_AB_PERIOD_MS: int = 0
    VLLM_TPU_L6_AB_CLASSES: int = 2
    VLLM_TPU_L6_AB_STEPS: int = 0
    VLLM_TPU_L6_AB_CONFIRM: int = 16
    VLLM_TPU_L6_AB_DIR: str = ""
    VLLM_TPU_L6_CHECK_STEPS: int = 0
    VLLM_TPU_W0: str = ""
    VLLM_TPU_W0_PROGRAM: str = ""
    TPU_MK_PROGRAM_ROOT: str = ""
    VLLM_TPU_W0_DRY_BOUND_MS: float = 1000.0
    VLLM_TPU_W0_PLANT_COMPILE_FAILURE: int = -1
    VLLM_TPU_W0_MARKER_DIR: str = "/tmp/vllm_tpu_w0_markers"
    VLLM_TPU_W0_PLANT_FAULT: str = ""
    VLLM_TPU_W0_MIN_LIVE: int = 33
    VLLM_TPU_W0_SERVE_UNWALKED: bool = False
    VLLM_TPU_W0_PROGRAM_32: str = ""
    VLLM_TPU_W0_MIN_LIVE_32: int = 8
    FUSED_MOE_DECODE_KERNEL_ROUTED_PIPELINE: bool = False
    FUSED_MOE_DECODE_WEIGHT_RING_BUFFERS: int = 0
    FUSED_MOE_DECODE_FAST_BLOCK_TABLE: bool = False
    FUSED_MOE_DECODE_ROUTED_TILE_ROWS: int = 0
    FUSED_MOE_DECODE_FP8_PACKED_GATHER: bool = False
    FUSED_MOE_DECODE_COMPACT_PREQUANT: bool = False
    VLLM_TPU_QSA_DCP_FUSED_GLOBAL_SORT: bool = False
    VLLM_TPU_QSA_DCP_MERGE_TC_THRESHOLD: bool = False
    TPU_PP_PROFILE_ROBUST_SLOPE: bool = False
    VLLM_TPU_LMH_FP8_DRAFT: bool = False
    VLLM_TPU_LMH_FUSED_TOP_TOKENS: bool = False
    VLLM_TPU_MTP_LOAD_FP8: bool = False
    VLLM_TPU_HC_DECODE_PREFER_FUSED: bool = False
    QWEN4_EXP_PACK_COMPRESSED_K_128: bool = False
    VLLM_TPU_GDN_DIRECT_SOLVE: bool = False
    VLLM_TPU_QSA_PREFILL_ALIGN_DMA: bool = False
    VLLM_TPU_GDN_G1_BODY: bool = False
    VLLM_TPU_GDN_PACK_KB3_DMA: bool = False
    VLLM_TPU_GDN_SCATTER_FREE_META: bool = False
    VLLM_TPU_QSA_SCATTER_FREE_META: bool = False
    VLLM_TPU_ROUTER_TOPK_FAST: bool = False
    VLLM_TPU_QSA_LOAD_FP8: bool = False
    VLLM_TPU_PREFILL_GDN_SHARED_LOAD_FP8: bool = False
    VLLM_TPU_FP8_LINEAR_FAST_QUANT: bool = False
    VLLM_TPU_FP8_LINEAR_PREFILL_HIGH_PREC: bool = False
    VLLM_TPU_QSA_SC_GATHER_VMEM_FIT: bool = False
    VLLM_TPU_QSA_PREFILL_INDEXER_BF16_REDUCE: bool = False
    VLLM_TPU_QSA_PREFILL_INDEXER_DMA_OPTS: bool = False
    VLLM_TPU_QSA_PREFILL_INDEXER_SHORT_BQ: int = 0
    VLLM_TPU_QSA_TOKEN_SHARD_IQ_SLICE: bool = False
    TPU_STREAMIDX_SC2_OVERLAP: bool = False
    VLLM_TPU_QSA_MAIN_SORTFREE_COMPACT: bool = False
    VLLM_TPU_QSA_UNION_LOCAL_TAKE: bool = False
    VLLM_TPU_QSA_PREFILL_UNION_WALK_PIPE: int = 0
    VLLM_TPU_QSA_PREFILL_UNION_DOT16: bool = False
    VLLM_TPU_QSA_PREFILL_UNION_VGUARD_NONE: bool = False
    TPU_MOE_NONEP_FP4_W4A8: bool = False
    VLLM_TPU_DECODE_TP_AR: str = ""
    VLLM_TPU_DECODE_TP_AR_MAX_ROWS: str = ""
    VLLM_TPU_DECODE_TP_AR_PAD16: str = ""
    VLLM_TPU_GDN_STEP_KERNEL_METADATA: bool = False
    VLLM_TPU_GDN_V3_SINGLE_LAUNCH: bool = False
    VLLM_TPU_MK_SMALL_AR_ONESHOT_MAX_B: int = 0
    VLLM_TPU_PREFILL_2048_FAST: bool = False
    VLLM_TPU_GDN_PAIR_VMEM_SAFE: bool = False
    VLLM_TPU_GDN_PREFILL_VHEAD_TILE: int = 0
    VLLM_TPU_GDN_META_NO_REPEAT: bool = False
    VLLM_TPU_HC_RESPECT_CONFIG_TILE: bool = False
    TPU_MOE_NONEP_SORTED_COUNTS: bool = False
    VLLM_TPU_QSA_PREFILL_PAGE_ALIGN_QB: bool = False
    TPU_PP_PROFILE_AUTO_ROBUST: bool = False
    VLLM_TPU_QSA_INDEXER_KEY_LANES: int = 0
    VLLM_TPU_QSA_INDEXER_TAIL_SKIP: int = 0
    VLLM_TPU_QSA_PREFILL_INDEXER_AUTO_KEY_LANES: bool = False
    VLLM_TPU_QSA_PREFILL_INDEXER_STRIDED_128: bool = False
    VLLM_TPU_MK_SMALL_BATCH_MB8: bool = False
    VLLM_TPU_MK_GDN_VEC_SMALL: bool = False
    VLLM_TPU_MK_SMALL_BATCH_SPARSE_MOE: bool = False
    FUSED_MOE_DECODE_COMPACT_SMALL_ROWS: int = 0
    TPU_MOE_NONEP_COMPACT_PREFILL: bool = False
    VLLM_TPU_MK_QSA_TWIN_CHUNKS: bool = False
    VLLM_TPU_MTP_PURE_W8A8_DECODE: bool = False
    FUSED_MOE_DECODE_FP8_PACKED_SCALES: bool = False
    VLLM_TPU_MK_HC_MIXER_FUSED: bool = False
    TPU_MOE_NONEP_FAST_FP8_PACK: bool = False
    VLLM_TPU_MTP_FUSED_INPUT_FP8: bool = False
    VLLM_TPU_PLE_WINDOW_RING: bool = False
    VLLM_TPU_HC_CMP_BLOCK_DMA: bool = False
    FUSED_MOE_DECODE_RING10_FIT: bool = False
    VLLM_TPU_QSA_UNION_BURST_ZERO: bool = False
    VLLM_TPU_GDN_LOG_TILE8_G1: bool = False
    VLLM_TPU_DECODE_TP_AR_VMEM: bool = False
    VLLM_TPU_PLE_SPEC_RING_FOLD: bool = False
    VLLM_TPU_MTP_DRAFT_FAST_QSA: bool = False
    VLLM_TPU_QSA_UNION_FAST_ISSUE: bool = False
    VLLM_TPU_HC_CMP_SINGLE_PASS_VREG: bool = False
    VLLM_TPU_GDN_G1_FAST_VMEM: bool = False
    VLLM_TPU_GDN_SKIP_EMPTY_PER_SEQ: bool = False
    VLLM_TPU_QSA_DCP_FAST_VMEM: bool = False
    VLLM_TPU_QSA_DRAFT_FUSED_DIRECT: bool = False
    VLLM_TPU_MTP_DRAFT_NO_PREPICK: bool = False
    VLLM_TPU_L6_ENVS_CACHE: str = ""
    VLLM_TPU_L6_ENVS_CACHE_CHECK: int = 0
    VLLM_TPU_L6_ENVS_CENSUS: int = 0
    VLLM_TPU_L6_PREP_TRIMS: str = ""
    VLLM_TPU_L6_PREP_TRIMS_CHECK: int = 0
    VLLM_TPU_L6_SETUP_FREE: str = ""
    VLLM_TPU_L6_SETUP_FREE_CHECK: int = 0
    VLLM_TPU_Q38_DLF: bool = False
    VLLM_TPU_QSA_FAST_DCP_STEP: bool = False
    VLLM_TPU_PLE_FAST_DMA_PREFETCH: bool = False
    VLLM_TPU_MK_SCATTER_BF16_TRIM: bool = False
    VLLM_TPU_MK_WHOLESTEP_BS4_FAST: bool = False
    VLLM_TPU_MTP_FAST_STEP: bool = False
    VLLM_TPU_C128_FAST_COLLECTIVES: bool = False
    VLLM_TPU_MK_WHOLESTEP_ROW52_FAST: bool = False
    VLLM_TPU_MK_WHOLESTEP_ROW52B_FAST: bool = False
    VLLM_TPU_MK_ROW52_MOE: bool = False
    VLLM_TPU_MK_ROW52_WRITE_ALL: bool = False
    VLLM_TPU_MK_ROW52_UNION_ATTN: bool = False
    VLLM_TPU_MK_ROW52_HC_SEG_SCATTER: bool = False
    VLLM_TPU_MK_WHOLESTEP_ROW53_FAST: bool = False
    VLLM_TPU_MK_ROW53_BATCHED8: bool = False
    VLLM_TPU_MK_WHOLESTEP_ROW54_FAST: bool = False
    VLLM_TPU_C128_ROW53_FAST: bool = False
    VLLM_TPU_MK_WHOLESTEP_B96_FAST: bool = False
    VLLM_TPU_B128_HC_DECODE_SAFE: bool = False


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


def env_optional_nonnegative_int(env_name: str) -> Callable[[], int | None]:
    """Optional integer knob (>= 0 when set; unset or empty reads as ``None``)."""
    parse_int = env_nonnegative_int(env_name, 0)

    def _get_optional_nonnegative_int_env() -> int | None:
        value = os.getenv(env_name)
        if value is None or value.strip() == "":
            return None
        return parse_int()

    return _get_optional_nonnegative_int_env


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


def env_unit_float(env_name: str, default: float) -> Callable[[], float]:
    """Fraction knob in ``[0, 1]``."""
    parse = env_nonnegative_float(env_name, default)

    def _get_unit_float_env() -> float:
        value = parse()
        if value > 1.0:
            raise ValueError(
                f"Invalid value '{value}' for {env_name}: must be in [0, 1]."
            )
        return value

    return _get_unit_float_env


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


def env_strict_bool(env_name: str) -> Callable[[], bool]:
    """Strict default-off boolean knob: unset, ``""``, or ``"0"`` is False;
    ``"1"`` is True; anything else raises ``ValueError``."""

    def _get_strict_bool_env() -> bool:
        value = os.getenv(env_name)
        if value is None:
            return False
        stripped = value.strip()
        if stripped in ("", "0"):
            return False
        if stripped == "1":
            return True
        raise ValueError(f"{env_name} must be 0 or 1, got {value!r}")

    return _get_strict_bool_env


environment_variables: dict[str, Callable[[], Any]] = {
    # Qwen3.5 MoE at TP > 1: reduce-scatter the attention output, run the
    # post-attention norm and router gate on the token shard, and fold the
    # attention partial sum into the MoE all-reduce. Default MoE path only.
    "TPU_ATTN_MOE_OVERLAP": env_bool("TPU_ATTN_MOE_OVERLAP", default=False),
    # Requires TPU_ATTN_MOE_OVERLAP=True and PP=1. Keeps the overlapped
    # residual sharded across layers via post-MoE reduce-scatter and quantizes
    # pre-attention and pre-MoE TP all-gathers to per-row fp8 with float32
    # scales. Off by default pending accuracy validation on non-FP8 bfloat16
    # checkpoints and long-context evaluations.
    "TPU_ATTN_MOE_OVERLAP_FP8_ALL_GATHER": env_bool(
        "TPU_ATTN_MOE_OVERLAP_FP8_ALL_GATHER", default=False
    ),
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
    # Temporary rollout switch to run PCP through `runner/pcp/manager.py`.
    # Removed once `PcpManager` replaces the legacy PCP path (#3733).
    "USE_TPU_PCP_MANAGER": env_bool("USE_TPU_PCP_MANAGER", default=False),
    # PCP manager: max context tokens one forward's prefills may gather.
    "TPU_PCP_KV_WORKSPACE_TOKENS": env_int("TPU_PCP_KV_WORKSPACE_TOKENS", 1048576),
    # PCP manager: context tokens gathered per all-gather chunk.
    "TPU_PCP_KV_CHUNK_TOKENS": env_int("TPU_PCP_KV_CHUNK_TOKENS", 65536),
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
    # Pooled GDN layers declare one prefill checkpoint block, so a prefill
    # chunk runs to the prompt end and the kernel writes the block-boundary
    # state mid-chunk (gdn_pool_layout.prefill_checkpoint_enabled). On by
    # default; 0 goes back to ending each prefill chunk at its last cacheable
    # block boundary. Set it to the same value on every rank and PP stage: the
    # scheduler requires identical MambaSpecs.
    "TPU_GDN_PREFILL_CHECKPOINT": env_bool("TPU_GDN_PREFILL_CHECKPOINT", default=True),
    # Register the DeepSeek-V4 / V4.1 tokenizers that honor continue_final_message.
    # Off by default so tokenizer behavior matches stock vLLM; set it to 1 for
    # evals that use prefilled assistant turns (e.g. the DSv4 benchmark configs).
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
    # Comma-separated /dev/vfio/* paths injected by bare-metal K8s device plugins
    "TPU_VISIBLE_DEVICE_PATHS": env_str("TPU_VISIBLE_DEVICE_PATHS", ""),
    # 0-indexed pod ordinal injected by Kubernetes LeaderWorkerSet (LWS)
    "LWS_WORKER_INDEX": env_optional_nonnegative_int("LWS_WORKER_INDEX"),
    # Leader pod DNS address injected by Kubernetes LeaderWorkerSet (LWS)
    "LWS_LEADER_ADDRESS": env_str("LWS_LEADER_ADDRESS", ""),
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
    "REQUANTIZE_BLOCK_SIZE": lambda: (
        int(block_size)
        if (block_size := os.getenv("REQUANTIZE_BLOCK_SIZE")) is not None
        else None
    ),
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
    "MOE_REQUANTIZE_BLOCK_SIZE": lambda: (
        int(block_size)
        if (block_size := os.getenv("MOE_REQUANTIZE_BLOCK_SIZE")) is not None
        else None
    ),
    # Float32 bytes one load-time MoE requantization chunk materializes on
    # the device. The quantized chunk, its scales and the formatting
    # temporaries come on top. A chunk always holds at least one expert.
    # Unset or empty keeps 1 GiB; a value <= 0 raises.
    "TPU_MOE_REQUANT_CHUNK_BYTES": lambda: (
        env_positive_int_or_none("TPU_MOE_REQUANT_CHUNK_BYTES")() or 1 << 30
    ),
    # TPU unified block-pool cache layout. Tri-state: an explicit 0/1 always
    # wins; unset defers to
    # platforms.tpu_block_size_utils.unified_kv_layout_enabled, which selects
    # the pool for the hybrid models that ship a pooled state path and keeps
    # everything else on the per-layer KV caches.
    "TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL": env_optional_bool(
        "TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL"
    ),
    # Debug escape hatch; 0 opts out. On the compact-mamba layout
    # (TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL=0) with prefix caching off, the
    # scheduler stops charging GDN and KDA layers one block per group per
    # request from the attention pool: the runner keeps their state in its own
    # slot arrays and never reads those blocks. Applies only where that holds
    # (GDN and KDA layers, no speculative decoding, no KV connector);
    # everything else keeps vLLM's stock accounting either way. Read by the
    # model runner; TpuPlatform.additional_env_vars carries it to Ray workers.
    # See core/runner_slot_mamba.py.
    "TPU_SKIP_MAMBA_SCHEDULER_BLOCKS": env_bool(
        "TPU_SKIP_MAMBA_SCHEDULER_BLOCKS", default=True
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
    # Deprecated: retained only for external launch configs that still export
    # TPU_KV_RESHARD_TRANSPORT=raiden; new deployments do not need to set it.
    # Remove once external callers drop the export.
    "TPU_KV_RESHARD_TRANSPORT": env_with_choices(
        "TPU_KV_RESHARD_TRANSPORT", "raiden", ["raiden"], case_sensitive=False
    ),
    "TPU_RAIDEN_CONTROLLER_ADDRESS": lambda: os.getenv(
        "TPU_RAIDEN_CONTROLLER_ADDRESS", ""
    ).strip(),
    "TPU_RAIDEN_JOB_NAME": lambda: os.getenv("TPU_RAIDEN_JOB_NAME", "").strip(),
    "TPU_RAIDEN_ENGINE_ID": lambda: os.getenv("TPU_RAIDEN_ENGINE_ID", "0").strip(),
    "TPU_RAIDEN_TRANSFER_PARALLELISM": lambda: int(
        os.getenv("TPU_RAIDEN_TRANSFER_PARALLELISM") or "8"
    ),
    # TCP streams each producer rank opens per (pool, peer) push. 0 (default)
    # keeps the historical coupling to TPU_RAIDEN_TRANSFER_PARALLELISM (one
    # stream per source rank); a positive value is clamped to that parallelism.
    # The source store applies the same value when it plans a transfer, so
    # export it on the producer role.
    "TPU_RAIDEN_TRANSFER_STREAMS": env_nonnegative_int(
        "TPU_RAIDEN_TRANSFER_STREAMS", 0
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
    # Stage-3 producers of state-bearing (Mamba / request-state) models: end
    # the handoff on a multiple of this many tokens instead of one token short
    # of the prompt, so the published running state sits on a block boundary so
    # the decode can cache it and the next turn can hit there. 0 keeps the
    # one-token handoff. Prompts shorter than one alignment unit also keep it.
    "TPU_RAIDEN_HANDOFF_ALIGN_TOKENS": env_nonnegative_int(
        "TPU_RAIDEN_HANDOFF_ALIGN_TOKENS", 0
    ),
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
    # Serve eligible MoE layers (TP experts, or EP with TP attention) with the
    # fused MoE decode kernel: routed experts, shared expert and all-reduce in
    # one Pallas call (layers/adapter/fused_moe_decode.py). Armed once after
    # load. On dp=1/pcp=1 VllmMoERunner layers compiled during warmup, steps
    # above FUSED_MOE_DECODE_KERNEL_MAX_TOKENS tokens dispatch at trace time to
    # stock MoERunner / fused_moe_gmm (dp>1, pcp>1, and drafter steps compiled
    # outside warmup still use the op's in-op GMM fallback). Arming refuses a
    # cap whose buffers do not fit in VMEM, and stands down on layers a fused
    # EP MoE kernel serves or that take vLLM's collectives
    # (TPU_MOE_COLLECTION_CHUNK_SIZE > 0 or TPU_MOE_FP8_ALL_GATHER).
    "FUSED_MOE_DECODE_KERNEL": env_bool("FUSED_MOE_DECODE_KERNEL"),
    "FUSED_MOE_DECODE_KERNEL_MAX_TOKENS": env_int(
        "FUSED_MOE_DECODE_KERNEL_MAX_TOKENS", 256
    ),
    # MFC-AR: fused MoE decode buckets with at least this many rows (a multiple
    # of 16 in [16, 256]; 0 / unset disables) emit the kernel's bf16 partial
    # and reduce it outside the kernel via H8 or XLA psum (controlled by
    # VLLM_TPU_MOE_DECODE_AR_REDUCE).
    "VLLM_TPU_MOE_DECODE_AR_H8_MIN_ROWS": env_nonnegative_int(
        "VLLM_TPU_MOE_DECODE_AR_H8_MIN_ROWS", 0
    ),
    "VLLM_TPU_MOE_DECODE_AR_REDUCE": env_with_choices(
        "VLLM_TPU_MOE_DECODE_AR_REDUCE", "", ["", "h8", "xla"]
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
    # Shard the input embedding and lm_head over every DP x TP rank (the EP
    # group) instead of the TP group. Needs DP with EP (lockstep DP engines);
    # ignored with PP, context parallelism, speculative decoding, LoRA, pooling
    # or multimodal models, or TPU_GREEDY_TOP_TOKENS. See
    # layers/adapter/dp_vocab_parallel.py.
    "TPU_DP_VOCAB_PARALLEL": env_bool("TPU_DP_VOCAB_PARALLEL"),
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
    "VLLM_TPU_MOST_MODEL_LEN": lambda: (
        int(val) if (val := os.getenv("VLLM_TPU_MOST_MODEL_LEN")) is not None else None
    ),
    # Skip padded tokens from MoE, otherwise they will route like
    # real tokens and activate experts whose output is thrown away.
    "TPU_MOE_SKIP_PADDED_TOKENS": env_bool("TPU_MOE_SKIP_PADDED_TOKENS"),
    # TPUModelRunner.load_model creates the MoE padded-row state
    # (TokenPaddingState) right after the target loads, before the model
    # adapter's bind_model and arm_runner_models arm the fused MoE decode
    # kernel, so FUSED_MOE_DECODE_KERNEL_PADDING_MASK can take over the padded
    # rows' masks (it declines when no state exists at arming). Changes the
    # armed MoE decode programs only with the padding mask on; keyed in
    # _tpu_compile_env_factors() only when set.
    "VLLM_TPU_PADDING_STATE_BEFORE_ARM": env_bool(
        "VLLM_TPU_PADDING_STATE_BEFORE_ARM", default=False
    ),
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
    # Runs the EP MoE combine's reduce-scatter on the hierrs_tc TensorCore
    # kernels instead of the group's, with this wire dtype between chips
    # (accumulation stays bf16). Remove once that is the default or the
    # kernels are retired.
    "TPU_MOE_EP_HIER_RS": env_with_choices(
        "TPU_MOE_EP_HIER_RS", "off", ["off", "bf16", "fp8"]
    ),
    # Required with fp8; see docs/reference/env_vars.md.
    "TPU_MOE_EP_HIER_RS_FP8_STATIC_SCALE": lambda: (
        float(v) if (v := os.getenv("TPU_MOE_EP_HIER_RS_FP8_STATIC_SCALE")) else None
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
    # Fused EP MoE arrival combine (kernels/fused_moe/v2 combine kernel): land
    # the whole arrival buffer in VMEM with a few contiguous DMAs and reduce
    # from there, where it fits, instead of one DMA per arrival row.
    # Bit-identical output. Default off.
    "MOE_ADAPTIVE_COMBINE_LANDED": env_bool("MOE_ADAPTIVE_COMBINE_LANDED"),
    # Adaptive fused EP MoE: emit the tail-tile height rungs on prefill-sized
    # builds too (a routed expert spans several tiles there, but its last tile
    # still rounds up to a full height). Default off.
    "MOE_ADAPTIVE_PREFILL_RUNGS": env_bool("MOE_ADAPTIVE_PREFILL_RUNGS"),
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
    # A static expert placement for expert parallelism: a JSON table naming,
    # per MoE layer, which global experts each EP rank holds and in what slot
    # order -- a permutation, experts / ranks to a rank
    # (layers/adapter/expert_placement.py). Applied at weight load, to the
    # experts and the router alike, so every MoE kernel serves it unchanged. A
    # local path or a gs:// URI. Empty: the checkpoint's contiguous blocks.
    "TPU_EXPERT_PLACEMENT": env_str("TPU_EXPERT_PLACEMENT", ""),
    # How many copies of the FFN body fused EP MoE v2 emits, standing in for
    # kernel.HEIGHT_RUNGS. A tile runs the shortest of them that covers its
    # live rows, so one is the ladder off. Zero leaves the choice to the
    # kernel.
    "MOE_FUSED_EP_V2_HEIGHT_RUNGS_OVERRIDE": lambda: int(
        os.getenv("MOE_FUSED_EP_V2_HEIGHT_RUNGS_OVERRIDE", "0") or 0
    ),
    # Local tokens per EP rank at or above which fused EP MoE v2 enqueues the
    # activation all-gather ahead of the slab scatters (see the comment where
    # kernels/fused_moe/v2/layer.py reads it).
    "MOE_FUSED_EP_V2_AGQ_MIN_LOCAL_TOKENS": env_nonnegative_int(
        "MOE_FUSED_EP_V2_AGQ_MIN_LOCAL_TOKENS", 1024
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
    # Pipeline parallelism: while the pending prefill work cannot fill every
    # stage with a full step, spread it over the stages in smaller steps
    # (core/pp_chunks.py).
    "TPU_PP_LONE_PROMPT_CHUNKS": env_bool("TPU_PP_LONE_PROMPT_CHUNKS", default=True),
    # Pipeline parallelism: size prefill chunks by a per-step time budget
    # fit to forwards each stage times at startup, instead of a token budget
    # (core/pp_chunks.py).
    "TPU_PP_EQUAL_COST_CHUNKS": env_bool("TPU_PP_EQUAL_COST_CHUNKS", default=True),
    # With TPU_PP_EQUAL_COST_CHUNKS: fraction above the time of a full
    # prefix-free step that a step may take before its chunks are shortened.
    "TPU_PP_CHUNK_SLACK": lambda: float(os.getenv("TPU_PP_CHUNK_SLACK", "0.1")),
    # Pipeline parallelism: the forwards a stage may queue for sending to the
    # next stage before end_forward waits for room (distributed/pp_buffered.py).
    "TPU_PP_HANDOFF_DEPTH": env_int("TPU_PP_HANDOFF_DEPTH", 2),
    # KV cache group size for uniform-page hybrid models (patched
    # kv_cache_planning._get_kv_cache_groups_uniform_page_size): "min" (default)
    # keeps upstream vLLM; "gcd" sizes groups by the GCD of multi-layer buckets
    # and pads smaller buckets up to it.
    "TPU_KV_CACHE_GROUP_SIZE_RULE": env_with_choices(
        "TPU_KV_CACHE_GROUP_SIZE_RULE", "min", ["gcd", "min"]
    ),
    # How pipeline stages hand activations on: "buffered" (default) runs the
    # buffered point-to-point hand-off (distributed/pp_buffered.py, depth
    # TPU_PP_HANDOFF_DEPTH), "wave" runs one collective launch on every stage
    # per forward (distributed/pp_wave.py), and "ring" sends each forward's
    # output point to point (distributed/pp_ring.py).
    "TPU_PP_HANDOFF": env_with_choices(
        "TPU_PP_HANDOFF", "buffered", ["buffered", "wave", "ring"]
    ),
    # With TPU_PP_HANDOFF=ring: the forwards a stage may queue for sending
    # to the next stage before end_forward waits for room.
    "TPU_PP_RING_DEPTH": env_int("TPU_PP_RING_DEPTH", 2),
    # Steps the engine keeps in flight beyond the pipeline's stage count, for
    # either hand-off (distributed/pp_push.py extra_steps_in_flight). -1 keeps
    # each hand-off's default: 0 for the wave, stages // 2 for the ring.
    "TPU_PP_EXTRA_STEPS_IN_FLIGHT": env_int("TPU_PP_EXTRA_STEPS_IN_FLIGHT", -1),
    # Pipeline chunk scheduler: the head of the waiting queue is ordered by
    # uncached prompt tokens, fewest first, less TPU_PP_WARM_FIRST_AGING tokens
    # for every second a request has waited, then by arrival (core/
    # pp_chunk_scheduler.py _order_waiting). Off: first come, first served.
    # Host-only.
    "TPU_PP_WARM_FIRST": env_bool("TPU_PP_WARM_FIRST", default=False),
    # Aging rate of TPU_PP_WARM_FIRST in prompt tokens per second waited. A
    # request with U uncached tokens is passed only by requests that arrive
    # less than U / rate seconds after it. 0: no aging. Host-only.
    "TPU_PP_WARM_FIRST_AGING": env_nonnegative_float(
        "TPU_PP_WARM_FIRST_AGING", 10000.0
    ),
    # With TPU_PP_WARM_FIRST: a prompt's tokens that the raiden offload
    # connector's host pool holds count as cached too, as a tier load computes
    # nothing (offload/raiden_connector.py host_tier_hit_tokens). Off: only the
    # local prefix cache counts. Host-only.
    "TPU_PP_WARM_FIRST_TIER": env_bool("TPU_PP_WARM_FIRST_TIER", default=False),
    # Maximum number of waiting requests ordered by TPU_PP_WARM_FIRST each
    # step. Positive values scan up to that many waiting requests (default 128);
    # -1 scans the full waiting queue (unbounded). Host-only.
    "TPU_PP_WARM_FIRST_WINDOW": env_int("TPU_PP_WARM_FIRST_WINDOW", 128),
    # Pipeline parallelism: meet every stage on the world CPU barrier before
    # the hand-off warmup so cross-host compile skew does not time out the
    # first hand-off transfer (runner/tpu_runner.py _pp_warmup_barrier).
    "TPU_PP_WARMUP_BARRIER": env_bool("TPU_PP_WARMUP_BARRIER", default=False),
    # Pipeline parallelism: meet every stage on the world CPU barrier before
    # each prompt length of MTP prefill warmup so stages enter hand-off
    # together (runner/tpu_runner.py _pp_warmup_barrier).
    "TPU_PP_MTP_WARMUP_BARRIER": env_bool("TPU_PP_MTP_WARMUP_BARRIER", default=False),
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
    # Temporary opt-in workaround: reloads each newly compiled PJRT executable
    # from its serialized artifact to free compile-only host DRAM, until
    # torch_tpu / libtpu release that metadata natively. Mechanism:
    # `TpuCompilerAdaptor._reload_compiled` and `compilation/executable_reload.py`.
    "VLLM_TPU_RELOAD_COMPILED_EXECUTABLE": env_bool(
        "VLLM_TPU_RELOAD_COMPILED_EXECUTABLE", default=False
    ),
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
    "TPU_PCP_TOPOLOGY_AWARE_MESH": lambda: (
        os.getenv("TPU_PCP_TOPOLOGY_AWARE_MESH", "1").strip().lower()
        not in ("0", "false", "off", "no")
    ),
    # Pipelined double-buffered DMA staging in ragged_kv_cache_update and fused
    # query DMA layout in RPA v3.
    "USE_RPA_PIPELINED_DMA_STAGING": lambda: (
        env_bool("USE_RPA_PIPELINED_DMA_STAGING")()
        or env_bool("USE_PIPELINED_DMA_STAGING")()
    ),
    "USE_PIPELINED_DMA_STAGING": lambda: (
        env_bool("USE_PIPELINED_DMA_STAGING")()
        or env_bool("USE_RPA_PIPELINED_DMA_STAGING")()
    ),
    # Enables the block-major KV cache layout for Raiden offloading. Bundles all
    # attention layer fragments into a single contiguous array in HBM, collapsing
    # per-block transfers from F independent DMAs into a single hardware DMA.
    # Refer to `vllm_torchtpu.offload.block_major_layout` for contract details.
    "VLLM_TPU_BLOCK_MAJOR_KV": env_bool("VLLM_TPU_BLOCK_MAJOR_KV"),
    # With DefaultModelLoader (dense and MoE models), evict the host page cache
    # of the checkpoint weight files (posix_fadvise DONTNEED) once the runner
    # has loaded every model (target and draft). The ranks of this engine's
    # world group agree on the flag, on or off: if a rank has it off, no rank
    # evicts. The agreement waits for every rank (one engine: separate engines
    # on a host, such as data-parallel replicas run as separate engines, are
    # not coordinated), bounded by the CPU group's timeout
    # (--cpu-distributed-timeout-seconds; 30 min when unset); if a rank never
    # arrives, every rank fails the load. Every prefetch thread is stopped
    # first: the EP range prefetch (either way) and upstream's whole-file
    # prefetch, which this flag replaces with a stoppable copy.
    "TPU_EVICT_WEIGHTS_PAGE_CACHE": env_bool(
        "TPU_EVICT_WEIGHTS_PAGE_CACHE", default=False
    ),
    # Byte cap for Run:AI model streamer CPU buffers per rank (None when unset).
    "RUNAI_STREAMER_MEMORY_LIMIT": env_optional_int("RUNAI_STREAMER_MEMORY_LIMIT"),
    # KV transfer / Raiden knobs. Each getter in distributed/utils.py
    # documents what its knob does; this is the parsing and the default.
    # Base port for the Raiden connector KV transfer control endpoints.
    "TPU_KV_TRANSFER_PORT": env_str("TPU_KV_TRANSFER_PORT", "9100"),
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
    # On a pipeline Stage-3 producer, enqueue the finishing-step KV sync in
    # process_send_load without waiting, record a device event behind it, and
    # park the step's send registration until the next process_send_load drains
    # it (distributed/kv_transfer/stage3_send_park.py). Host-only; default off.
    "VLLM_TPU_STAGE3_PARK_SEND_REGISTRATION": env_bool(
        "VLLM_TPU_STAGE3_PARK_SEND_REGISTRATION", default=False
    ),
    # Stage-3 consumer workers under QWEN4_EXP_PD_LOCAL_ADMISSION
    # (distributed/kv_transfer/tpu_connector.py): how long a rank keeps a native
    # receive terminal whose source request ID it has not bound yet (its own
    # submit pass for that load has not run), replaying it once the binding
    # exists; past that the terminal is dropped. 0 drops such a terminal at
    # once. Host-only.
    "VLLM_TPU_STAGE3_EARLY_TERMINAL_HOLD_S": env_nonnegative_float(
        "VLLM_TPU_STAGE3_EARLY_TERMINAL_HOLD_S", 60.0
    ),
    # TEST-ONLY fault injection, in seconds; 0 disables it.
    "TPU_RAIDEN_TEST_REGISTRATION_DELAY_S": env_float(
        "TPU_RAIDEN_TEST_REGISTRATION_DELAY_S", 0.0
    ),
    # Concurrent pool-reshard transfers to provision bounded host staging for.
    "TPU_RAIDEN_POOL_STAGING_LEASES": env_nonnegative_int(
        "TPU_RAIDEN_POOL_STAGING_LEASES", 8
    ),
    # Consumer-side host staging budget (MiB per rank) for the pool-reshard
    # arena: a request larger than the budget allows is pulled as a chain of
    # sub-transfers. 0 = size the arena for whole max-length requests. Both
    # peers need a tpu-sync with sub-transfer chains (tpu-sync-torch from the
    # 2026-10-26 nightlies on): the source controller slices the request, and
    # a producer without them plans it whole, which the window-sized arena
    # refuses. Not honoured under TPU_RAIDEN_POOL_TAGS_PER_LAYER=1.
    "TPU_RAIDEN_POOL_STAGING_BUDGET_MB": env_nonnegative_int(
        "TPU_RAIDEN_POOL_STAGING_BUDGET_MB", 0
    ),
    # Explicit consumer-side sub-transfer window (full-attention destination
    # pages per sub-transfer); overrides the budget-derived window. 0 = none.
    "TPU_RAIDEN_POOL_STAGING_WINDOW_BLOCKS": env_nonnegative_int(
        "TPU_RAIDEN_POOL_STAGING_WINDOW_BLOCKS", 0
    ),
    # Load remote KV before the first forward, not in a no-forward step.
    "TPU_RAIDEN_INLINE_LOAD": env_bool("TPU_RAIDEN_INLINE_LOAD", default=False),
    # Comma-separated dot-bounded module prefix names for checkpoint-unquantized
    # layers to quantize on load: LinearBase and embeddings/LM head (on
    # unquantized, compressed-tensors, and modelopt_mixed) use fixed per-channel
    # float8_e4m3fn (REQUANTIZE_* does not apply); RoutedExperts use
    # MOE_REQUANTIZE_*. Do not overlap with additional_config["tpu_online_fp8"].
    # See docs/user_guide/quantization.md.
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
    # Offload connector: period in seconds for cumulative host-tier telemetry
    # logs (<= 0 disables). Host-only.
    "VLLM_TPU_OFFLOAD_TELEMETRY_S": env_float("VLLM_TPU_OFFLOAD_TELEMETRY_S", 60.0),
    # Offload connector: one line per request at its first lookup with the HBM
    # and tier hits and what each level held of its blocks
    # (offload/lookup_log.py). Host-only.
    "VLLM_TPU_PREFIX_LOOKUP_LOG": env_bool("VLLM_TPU_PREFIX_LOOKUP_LOG", default=False),
    # Host tier in size classes: one Raiden store for each set of pool regions
    # a group of offloaded caches uses, so an entry moves only the rows its
    # group occupies (offload/tier_classes.py). Local host DRAM tier only.
    # Host-only.
    "VLLM_TPU_OFFLOAD_TIER_CLASSES": env_bool(
        "VLLM_TPU_OFFLOAD_TIER_CLASSES", default=False
    ),
    # Token-blocks held per checkpoint when the tier classes split the byte
    # budget: attention classes hold this many entries per state-class entry.
    # Host-only.
    "VLLM_TPU_OFFLOAD_TIER_CLASS_RATIO": env_float(
        "VLLM_TPU_OFFLOAD_TIER_CLASS_RATIO", 4.7
    ),
    # With the tier classes: the compressed-key class keeps only the keys'
    # leading bytes of each page, registering each region as a view of
    # finer rows. Needs a Raiden build that accepts that view. Host-only.
    "VLLM_TPU_OFFLOAD_TIER_KEY_ROWS": env_bool(
        "VLLM_TPU_OFFLOAD_TIER_KEY_ROWS", default=False
    ),
    # Host-tier eviction policy layered over Raiden's stock KVCacheStore LRU
    # (offload/slru.py). Empty or "lru" (default): untouched C++ LRU. "slru":
    # scan-resistant Segmented LRU on attention (token-block) classes / flat
    # store. "slru_all": SLRU on all classes (with per-class host tiers, state
    # checkpoints require 2 reuse hits to promote; on a flat store, both enable
    # the single SLRU tracker). 100% lossless; requires no custom tpu_sync wheel.
    # Host-only.
    "VLLM_TPU_OFFLOAD_TIER_EVICT_POLICY": env_with_choices(
        "VLLM_TPU_OFFLOAD_TIER_EVICT_POLICY",
        "",
        ["", "lru", "slru", "slru_all"],
        case_sensitive=False,
    ),
    # Fraction of each SLRU-managed host-tier class reserved for probation
    # (strictly in (0, 1); default 0.25 -> 25% probation, 75% protected).
    # Only read when VLLM_TPU_OFFLOAD_TIER_EVICT_POLICY enables SLRU. Host-only.
    "VLLM_TPU_OFFLOAD_TIER_SLRU_PROBATION_FRAC": env_float(
        "VLLM_TPU_OFFLOAD_TIER_SLRU_PROBATION_FRAC", 0.25
    ),
    # With VLLM_TPU_MAMBA_PIN_HIT_CHECKPOINT=1 and
    # VLLM_TPU_OFFLOAD_TIER_POLICY=victim: a state checkpoint a request resumed
    # from and passed with a newer checkpoint of its own is skipped by the
    # victim host tier when HBM evicts it (marked at request free in
    # core/mamba_checkpoint_retention.py; peeked in async victim top-up and
    # consumed in offload/victim.py select_victims as victim_superseded). A
    # checkpoint published by a request strictly below its own newest (a
    # shared-prefix junction) is never marked, and a resumed checkpoint not
    # passed by a newer one is unmarked. Default off. Host-only.
    "VLLM_TPU_OFFLOAD_TIER_SKIP_SUPERSEDED": env_bool(
        "VLLM_TPU_OFFLOAD_TIER_SKIP_SUPERSEDED", default=False
    ),
    # With VLLM_TPU_OFFLOAD_TIER_POLICY=victim and the tier classes:
    # supersede-aware recurrent-state checkpoints (offload/supersede.py). A
    # checkpoint HBM evicts is not stored when a later boundary of the same
    # prefix chain is resident (HBM or tier), and when a request finishes, the
    # older boundaries of its chain that the tier holds are demoted: they still
    # answer lookups, but each class evicts them (KVCacheStore.evict) before any
    # live entry when it needs room. Counters ck_skip_superseded /
    # ck_demote_superseded on the offload-tier telemetry line. Needs a Raiden
    # build with KVCacheStore.evict; refuses VLLM_TPU_OFFLOAD_TIER_SKIP_SUPERSEDED,
    # VLLM_TPU_OFFLOAD_VICTIM_ASYNC and an SLRU evict policy. Host-only.
    "VLLM_TPU_OFFLOAD_TIER_DEMOTE_SUPERSEDED": env_bool(
        "VLLM_TPU_OFFLOAD_TIER_DEMOTE_SUPERSEDED", default=False
    ),
    # Stop a prefill chunk at the prompt's last u-token boundary (128 or 640)
    # and store the recurrent state there in the Raiden host tier as a compact
    # prompt-tail record, so a later prompt with the same prefix resumes past
    # the last full block. Empty disables prompt-tail records. Host-only.
    "VLLM_TPU_OFFLOAD_PROMPT_TAIL_UNIT": lambda: os.getenv(
        "VLLM_TPU_OFFLOAD_PROMPT_TAIL_UNIT", ""
    ).strip(),
    # Prefill with the host tier (TPURaidenOffloadingConnector) on a hybrid model:
    # report "divergent local hybrid hits", so the local prefix hit is the
    # attention groups' cached run even when HBM keeps no recurrent-state
    # checkpoint at its end, and the host tier's load supplies the state at the
    # boundary it restores. A pure PD producer child of the multi connector
    # never loads and does not veto. 100% lossless; host-only.
    "VLLM_TPU_OFFLOAD_DIVERGENT_HITS": env_bool(
        "VLLM_TPU_OFFLOAD_DIVERGENT_HITS", default=False
    ),
    # Host-tier store policy for the Raiden offloading connector ("write_through"
    # or "victim"). Host-only.
    "VLLM_TPU_OFFLOAD_TIER_POLICY": env_with_choices(
        "VLLM_TPU_OFFLOAD_TIER_POLICY",
        "write_through",
        ["write_through", "victim"],
        case_sensitive=False,
    ),
    # With VLLM_TPU_OFFLOAD_TIER_POLICY=victim: N > 0 evicts ahead up to N
    # blocks per pool from the head of the free queue, stores them without
    # waiting, and holds them out of the free queue and prefix cache until each
    # store job is terminal, so allocations take clean blocks instead of
    # evicting and draining a store in the schedule pass. An allocation the free
    # queue cannot hold drains the parked jobs first (synchronous fallback).
    # 0 (default) off. Scheduler-only; device programs unchanged.
    "VLLM_TPU_OFFLOAD_VICTIM_ASYNC": env_nonnegative_int(
        "VLLM_TPU_OFFLOAD_VICTIM_ASYNC", 0
    ),
    # With VLLM_TPU_OFFLOAD_TIER_POLICY=victim: when a freed block is old enough
    # for a victim store (either path) to copy it. "passes" (default):
    # pipeline_parallel_size + 2 connector passes since the free. "written":
    # the engine has taken the model output of the pass the block was freed in
    # (or the next one, for a free between passes); the last stage replies only
    # after the copy gate, so every stage's writes of that pass have run, at any
    # number of passes in flight. A young block is skipped, never waited on.
    # Host-only (offload/victim.py, offload/raiden_connector.py).
    "VLLM_TPU_OFFLOAD_YOUNG_GUARD": env_with_choices(
        "VLLM_TPU_OFFLOAD_YOUNG_GUARD", "passes", ["passes", "written"]
    ),
    # With VLLM_TPU_OFFLOAD_TIER_POLICY=victim: exclusive restore. Once a load
    # from the host tier lands, its local host copy is evicted via
    # KVCacheStore.evict (which erases only unpinned host entries), so the tier
    # does not hold a duplicate of a block HBM now holds; HBM's later eviction
    # stores it again. Needs a Raiden build with KVCacheStore.evict. Host-only.
    "VLLM_TPU_OFFLOAD_TIER_EXCLUSIVE": env_bool(
        "VLLM_TPU_OFFLOAD_TIER_EXCLUSIVE", default=False
    ),
    # Host-tier loads (TPURaidenOffloadingConnector): a load into a block that
    # a request scheduled in a pass not yet taken held (the last pass that
    # scheduled any holder, kept across frees) may land under that pass's
    # last-stage write. "on": such a load waits for the device fence store jobs
    # wait on; every other load is submitted at once. "count": every load is
    # submitted at once and those against the rule are counted
    # (loads_violating on the tier telemetry line). "off" (default): no hooks,
    # no counts. Host-only (offload/load_fence.py).
    "VLLM_TPU_OFFLOAD_LOAD_FENCE": env_with_choices(
        "VLLM_TPU_OFFLOAD_LOAD_FENCE", "off", ["on", "count", "off"]
    ),
    # Keep the trailing prefix-cache block that EAGLE/MTP normally drops
    # (sets SpeculativeConfig.disable_eagle_block_drop). Host-only.
    "VLLM_TPU_DISABLE_EAGLE_BLOCK_DROP": env_bool(
        "VLLM_TPU_DISABLE_EAGLE_BLOCK_DROP", default=False
    ),
    # Scheduler: pin Mamba "align" prefix-cache checkpoints until their
    # request is freed and free them after its KV
    # (core/mamba_checkpoint_retention.py). Default off. Host-only.
    "VLLM_TPU_MAMBA_CHECKPOINT_RETENTION": env_bool(
        "VLLM_TPU_MAMBA_CHECKPOINT_RETENTION", default=False
    ),
    # Scheduler: the Mamba checkpoint a request resumed from stays pinned with
    # its own checkpoints until the request is freed, then leaves after its KV;
    # also enables checkpoint retention on its own
    # (core/mamba_checkpoint_retention.py). Default off. Host-only.
    "VLLM_TPU_MAMBA_PIN_HIT_CHECKPOINT": env_bool(
        "VLLM_TPU_MAMBA_PIN_HIT_CHECKPOINT", default=False
    ),
    # With async scheduling off, the last pipeline stage returns its sampled
    # tokens unwaited and replies from the worker's output thread, so its next
    # step's host work overlaps the forward (runner/pp_last_async_output.py).
    # Host-only.
    "VLLM_TPU_PP_LAST_ASYNC_OUTPUT": env_bool(
        "VLLM_TPU_PP_LAST_ASYNC_OUTPUT", default=False
    ),
    # Under VLLM_TPU_PP_LAST_ASYNC_OUTPUT, also admit a prefill-only MTP
    # producer: its drafts stay on device as bucketed chunks and the copy gate
    # is re-armed behind them (runner/pp_last_async_drafter.py). Host-only.
    "VLLM_TPU_PP_LAST_ASYNC_PREFILL_DRAFTER": env_bool(
        "VLLM_TPU_PP_LAST_ASYNC_PREFILL_DRAFTER", default=False
    ),
    # Scheduler: at most this many remote KV loads start in one schedule
    # pass of a KV-consumer engine; the other waiting requests keep their
    # queue order for the next pass (core/kv_load_pacing.py). 0 = no cap.
    # Host-only.
    "VLLM_TPU_KV_LOAD_STARTS_PER_STEP": env_nonnegative_int(
        "VLLM_TPU_KV_LOAD_STARTS_PER_STEP", 0
    ),
    # Scheduler: a steady decode step skips the per-group KV cache
    # bookkeeping when no group's state can change; the same blocks are
    # allocated, cached and freed (core/kv_decode_fast_path.py). Host-only.
    "VLLM_TPU_KV_DECODE_FAST_PATH": env_bool(
        "VLLM_TPU_KV_DECODE_FAST_PATH", default=False
    ),
    # Scheduler: on request arrival (Scheduler.add_request), rotate any
    # already-cached unreferenced HBM prefix blocks and resident host-tier
    # offload blocks to the MRU end without modifying ref counts or holding
    # pins (core/arrival_touch.py). Default off. Host-only.
    "VLLM_TPU_ARRIVAL_TOUCH": env_bool("VLLM_TPU_ARRIVAL_TOUCH", default=False),
    # Scheduler: pin the cached prefix of waiting requests at the start of
    # Scheduler.schedule() up to VLLM_TPU_PIN_WAITING_MAX_FRAC of the pool
    # while keeping VLLM_TPU_PIN_WAITING_RESERVE_FRAC free
    # (core/pin_waiting_prefix.py). Default off. Host-only.
    "VLLM_TPU_PIN_WAITING_PREFIX": env_bool(
        "VLLM_TPU_PIN_WAITING_PREFIX", default=False
    ),
    # Max fraction of the KV block pool that waiting-prefix pins may hold;
    # must be in [0, 1]. Default 0.35.
    "VLLM_TPU_PIN_WAITING_MAX_FRAC": env_unit_float(
        "VLLM_TPU_PIN_WAITING_MAX_FRAC", 0.35
    ),
    # Minimum fraction of the KV block pool kept free for active scheduling
    # (pins are released latest-queued first to maintain it); must be in [0, 1].
    # Default 0.25.
    "VLLM_TPU_PIN_WAITING_RESERVE_FRAC": env_unit_float(
        "VLLM_TPU_PIN_WAITING_RESERVE_FRAC", 0.25
    ),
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
    # Name for the shared-memory Tier-2 TorchTPU compilation cache, or
    # "disabled" to turn off both Tier-2 and Tier-3; empty defers to torch_tpu's
    # default ("default" when world_size > 1, disabled when world_size == 1).
    "TORCH_TPU_TIER2_COMPILATION_CACHE": lambda: os.getenv(
        "TORCH_TPU_TIER2_COMPILATION_CACHE", ""
    ),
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
    # Run an MTP draft's loop steps 1..K-1 as one compiled program
    # (spec_decode/mtp_fused_loop.py). Off by default: one program per step.
    # TODO: support the two cases that still take the per-step loop:
    #   - GLM-5.2 / Gemma-4 MTP: IndexShare's per-chunk top-k restore, and a
    #     KV-sharing draft's fixed positions and seq_lens.
    #   - EP-DP lockstep: run_dp_dummy_draft only replays the per-step
    #     collective trace.
    "VLLM_TPU_FUSED_DRAFT_LOOP": env_bool("VLLM_TPU_FUSED_DRAFT_LOOP"),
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
    # Enable and configure the fused Pallas megakernel ("1"/"true" for defaults,
    # "ep"/"tp" for mode, or "mode=tp,buckets=8:16:32,verify_buckets=4:8:16,ab=1").
    "VLLM_TPU_MEGAKERNEL": env_str("VLLM_TPU_MEGAKERNEL", ""),
    # Opt in to serving models with the native Rust runtime (rvllm) behind `vllm serve`.
    # Encompasses both HTTP frontend and engine backend.
    # Experimental, off by default until rvllm reaches feature parity.
    "VLLM_TPU_EXPERIMENTAL_USE_RUST": env_bool(
        "VLLM_TPU_EXPERIMENTAL_USE_RUST", default=False
    ),
    # The rvllm binary; takes the same values as the launcher's --rvllm-binary.
    # When unset, rvllm is looked up on PATH.
    "VLLM_TPU_EXPERIMENTAL_RVLLM_BINARY": env_str(
        "VLLM_TPU_EXPERIMENTAL_RVLLM_BINARY", default=""
    ),
    # Dump all processes' stacks when no step starts for N s with live
    # requests (stall_watchdog.py; 0 disables).
    "VLLM_TPU_STALL_WATCHDOG_S": env_float("VLLM_TPU_STALL_WATCHDOG_S", 0.0),
    # With the stall watchdog on: dump the API server's stacks when its event
    # loop blocks for N s (stall_watchdog.py; read directly there).
    "VLLM_TPU_LOOP_LAG_WATCHDOG_S": env_float("VLLM_TPU_LOOP_LAG_WATCHDOG_S", 30.0),
    # With the stall watchdog on: an out-of-process monitor runs py-spy dump
    # --native on the API server and its children when a heartbeat or progress
    # stops for N s (freeze_spy.py; read directly there; 0 disables).
    "VLLM_TPU_FREEZE_PYSPY_S": env_float("VLLM_TPU_FREEZE_PYSPY_S", 120.0),
    # API server: count a streamed response's reasoning tokens without
    # re-parsing its tool calls (core/reasoning_count_patch.py). The full
    # re-parse is quadratic in tool-argument length and freezes the server.
    "VLLM_TPU_REASONING_COUNT_SKIP_TOOLS": env_bool(
        "VLLM_TPU_REASONING_COUNT_SKIP_TOOLS"
    ),
    # API server: count a finished stream's reasoning tokens from the counting
    # engine's feed and finish only, without building its deltas
    # (core/reasoning_count_patch.py). Same count.
    "VLLM_TPU_REASONING_COUNT_FAST": env_bool("VLLM_TPU_REASONING_COUNT_FAST"),
    # API server: tokenize a prompt by its chat-template segments with a cache
    # of segment tokenizations (segment_tokenize.py); multi-turn prompts then
    # re-tokenize only their new segments.
    "VLLM_TPU_SEGMENT_TOKENIZE": env_bool("VLLM_TPU_SEGMENT_TOKENIZE"),
    # Token budget of that cache (~12 B/token: id pointers plus piece text).
    "VLLM_TPU_SEGMENT_TOKENIZE_CACHE_TOKENS": env_int(
        "VLLM_TPU_SEGMENT_TOKENIZE_CACHE_TOKENS", 33554432
    ),
    # Shadow-check segment tokenization against the full path on every
    # request (logs mismatches, serves the full result).
    "VLLM_TPU_SEGMENT_TOKENIZE_VERIFY": env_bool("VLLM_TPU_SEGMENT_TOKENIZE_VERIFY"),
    # After warmup, the first read of each variable in a worker stores its value
    # as a module attribute, so later reads skip the lazy parse
    # (freeze_reads). Default off.
    "VLLM_TPU_ENVS_FREEZE": env_bool("VLLM_TPU_ENVS_FREEZE"),
    # sys.setswitchinterval in every vLLM process, in microseconds (0: keep
    # Python's 5000). A shorter interval lets a thread waiting for the GIL
    # (the step thread behind a host-side helper) take it sooner.
    "VLLM_TPU_GIL_SWITCH_INTERVAL_US": env_nonnegative_int(
        "VLLM_TPU_GIL_SWITCH_INTERVAL_US", 0
    ),
    # Log one WARNING per torch.compile compile after warmup (runner/compile_watch.py).
    "VLLM_TPU_LOG_POST_WARMUP_COMPILES": env_bool(
        "VLLM_TPU_LOG_POST_WARMUP_COMPILES", default=False
    ),
    # Reuse the KV byte budget an earlier start with the same compile hash
    # recorded (under VLLM_CACHE_ROOT) when it fits and is within this
    # fraction of the measured budget, so the KV block count, and with it the
    # backbone compile hash, is stable across restarts and a restored compile
    # cache is actually read. 0 disables. Unset: the additional_config
    # tpu_kv_budget_pin_tolerance value, default 0 (worker/kv_budget_pin.py).
    "VLLM_TPU_KV_BUDGET_PIN_TOLERANCE": env_float(
        "VLLM_TPU_KV_BUDGET_PIN_TOLERANCE", 0.0
    ),
    # With blocks split over ranks inside the model (Qwen3.8's main-KV DCP):
    # prefix-cache hits at the hash unit (B) instead of the D*B scheduler block,
    # with copy-on-write of a partially hit block
    # (vllm_torchtpu/__init__.py _patch_vllm_qsa_dcp_fine_prefix_hits).
    "VLLM_TPU_QSA_DCP_FINE_PREFIX": env_bool("VLLM_TPU_QSA_DCP_FINE_PREFIX"),
    # With it: at request free, also register partial entries at the hash
    # boundaries inside the request's last block (next turns resuming past the
    # previous output), not only at the prompt's last boundary.
    "VLLM_TPU_QSA_DCP_FINE_PREFIX_SEQ_TAIL": env_bool(
        "VLLM_TPU_QSA_DCP_FINE_PREFIX_SEQ_TAIL"
    ),
    # With it: keep VLLM_TPU_QSA_DCP_FINE_PREFIX on when the KV connector is a
    # CPU offloading one. Off: any KV connector turns the fine hits off.
    "VLLM_TPU_QSA_DCP_FINE_PREFIX_CONNECTOR": env_bool(
        "VLLM_TPU_QSA_DCP_FINE_PREFIX_CONNECTOR"
    ),
    # Scheduler: count a Mamba prefix hit's evictable blocks from its tail
    # (the hit is [null] * k + [state]) instead of scanning every entry
    # (core/kv_coord_replay.py). Exact. Host-only.
    "VLLM_TPU_KV_COORD_TAIL_SCAN": env_bool(
        "VLLM_TPU_KV_COORD_TAIL_SCAN", default=False
    ),
    # Scheduler: in the hybrid KV cache coordinator, run one Mamba "align"
    # group of each same-spec set first and skip the others for a request
    # when that call changed nothing and their per-request state is verified
    # identical (core/kv_coord_replay.py). Exact. Host-only.
    "VLLM_TPU_KV_COORD_GROUP_REPLAY": env_bool(
        "VLLM_TPU_KV_COORD_GROUP_REPLAY", default=False
    ),
    # PrefixAwareScheduler: skip the warmth scoring (one prefix-cache lookup
    # per waiting request, every step) when no seat is free and the whole
    # queue fits the window; the admission order is unchanged.
    "VLLM_TPU_PAW_SKIP_FULL": env_bool("VLLM_TPU_PAW_SKIP_FULL"),
    # Every TorchTPU-compiled graph calls its split GraphModule and compiled
    # pieces' forward directly when no nn.Module hook could run
    # (compilation/split_direct_call.py).
    "VLLM_TPU_SPLIT_DIRECT_CALL": env_bool("VLLM_TPU_SPLIT_DIRECT_CALL"),
    # Pooled GDN with MTP: keep the state after verify window position 0 in
    # checkpoint block 0 and log draft positions 1..K in that block's spare
    # rows; the runner copies checkpoint 0 and migrates the read offset on
    # block crossings.
    "VLLM_TPU_GDN_WINDOW_LOG": env_bool("VLLM_TPU_GDN_WINDOW_LOG", default=False),
    # Upload a step's mamba seed-copy index tensors in one H2D per dtype and
    # take device views, instead of one upload per tensor (host-only).
    "VLLM_TPU_GDN_SEED_COPY_PACKED": env_bool(
        "VLLM_TPU_GDN_SEED_COPY_PACKED", default=False
    ),
    # Compare packed device views with per-tensor host arrays for the first N
    # packed crossing steps and raise on any mismatch (0 = off).
    "VLLM_TPU_GDN_SEED_COPY_PACKED_CHECK": env_nonnegative_int(
        "VLLM_TPU_GDN_SEED_COPY_PACKED_CHECK", 0
    ),
    # Qwen3.8 decode (models/qwen4_exp/experimental/runner/inbuild_seed.py): a
    # GDN block-edge crossing step builds its seed-copy plan with numpy over the
    # mamba groups' host block tables; the uploads, shapes and compiled calls
    # are Qwen38Runner._collect_mamba_state_seed_copies' own. Host-only.
    "VLLM_TPU_INBUILD": env_bool("VLLM_TPU_INBUILD", default=False),
    # Every N-th crossing step under VLLM_TPU_INBUILD also runs the collector's
    # loop up to its upload operands and compares the two call lists exactly (a
    # mismatch dispatches the collector's list); 0 is off. Host-only.
    "VLLM_TPU_INBUILD_CHECK": env_nonnegative_int("VLLM_TPU_INBUILD_CHECK", 0),
    # Materialize each hyper-connection's input_mix_weight_up with a row-major
    # ({1,0}) device layout at load (runner/utils.py).
    "TPU_QWEN4_HC_UP_ROW_MAJOR": env_bool("TPU_QWEN4_HC_UP_ROW_MAJOR", default=False),
    # MTP draft step 0 on a draft declaring `supports_draft_rows`: evaluate
    # only at each request's last token.
    "VLLM_TPU_MTP_DRAFT_ROWS": env_bool("VLLM_TPU_MTP_DRAFT_ROWS", default=False),
    # With VLLM_TPU_MTP_DRAFT_ROWS: run a decode-row step-0 program when
    # request count fits within decode_rows_count(T, K + 1).
    "VLLM_TPU_MTP_DRAFT_DECODE_ROWS": env_bool(
        "VLLM_TPU_MTP_DRAFT_DECODE_ROWS", default=False
    ),
    # MTP draft attending shared selection: skip indexer cache writes in draft.
    "VLLM_TPU_MTP_DRAFT_SKIP_INDEXER_WRITES": env_bool(
        "VLLM_TPU_MTP_DRAFT_SKIP_INDEXER_WRITES", default=False
    ),
    # With TPU_MOE_SKIP_PADDED_TOKENS: write the MoE padding mask for draft
    # row-evaluated forwards before launching them.
    "VLLM_TPU_MTP_DRAFT_PADDING_MASK": env_bool(
        "VLLM_TPU_MTP_DRAFT_PADDING_MASK", default=False
    ),
    # Reuse cached device token-padding masks and skip redundant mask writes
    # and CPU tensor indexing in vocab-shard verification.
    "VLLM_TPU_HOST_LEAN": env_bool("VLLM_TPU_HOST_LEAN", default=False),
    "VLLM_TPU_DIRECT_DISPATCH": env_bool("VLLM_TPU_DIRECT_DISPATCH", default=False),
    "VLLM_TPU_FP4_DECODE_EXPERTS": env_bool(
        "VLLM_TPU_FP4_DECODE_EXPERTS", default=False
    ),
    "VLLM_TPU_OFFLOAD_TIER_FIRST_TURN_PROBATION": env_bool(
        "VLLM_TPU_OFFLOAD_TIER_FIRST_TURN_PROBATION", default=False
    ),
    "VLLM_TPU_VPS_GATHER_ONE": env_bool("VLLM_TPU_VPS_GATHER_ONE", default=False),
    "VLLM_TPU_VFY_FOLD_STATE": env_bool("VLLM_TPU_VFY_FOLD_STATE", default=False),
    "VLLM_TPU_MK_L47_SINK_OFF": env_bool("VLLM_TPU_MK_L47_SINK_OFF", default=False),
    "VLLM_TPU_OFFLOAD_HOST_HEADROOM_BYTES": lambda: int(
        os.environ.get("VLLM_TPU_OFFLOAD_HOST_HEADROOM_BYTES", "0") or 0
    ),
    "QWEN4_EXP_HOST_TIER_POLICY": lambda: os.environ.get(
        "QWEN4_EXP_HOST_TIER_POLICY", ""
    ),
    "QWEN4_EXP_PD_DRAFT_CACHE": lambda: os.environ.get("QWEN4_EXP_PD_DRAFT_CACHE", ""),
    "VLLM_TPU_OFFLOAD_MOONCAKE": lambda: os.environ.get(
        "VLLM_TPU_OFFLOAD_MOONCAKE", ""
    ),
    "VLLM_TPU_OFFLOAD_MOONCAKE_BATCH": lambda: os.environ.get(
        "VLLM_TPU_OFFLOAD_MOONCAKE_BATCH", ""
    ),
    "VLLM_TPU_OFFLOAD_MOONCAKE_BUFFER_MB": lambda: os.environ.get(
        "VLLM_TPU_OFFLOAD_MOONCAKE_BUFFER_MB", ""
    ),
    "VLLM_TPU_OFFLOAD_MOONCAKE_COPY": lambda: os.environ.get(
        "VLLM_TPU_OFFLOAD_MOONCAKE_COPY", ""
    ),
    "VLLM_TPU_OFFLOAD_MOONCAKE_DEVICE": lambda: os.environ.get(
        "VLLM_TPU_OFFLOAD_MOONCAKE_DEVICE", ""
    ),
    "VLLM_TPU_OFFLOAD_MOONCAKE_GET_TIMEOUT_S": lambda: os.environ.get(
        "VLLM_TPU_OFFLOAD_MOONCAKE_GET_TIMEOUT_S", ""
    ),
    "VLLM_TPU_OFFLOAD_MOONCAKE_GROUPS": lambda: os.environ.get(
        "VLLM_TPU_OFFLOAD_MOONCAKE_GROUPS", ""
    ),
    "VLLM_TPU_OFFLOAD_MOONCAKE_KEY_PREFIX": lambda: os.environ.get(
        "VLLM_TPU_OFFLOAD_MOONCAKE_KEY_PREFIX", ""
    ),
    "VLLM_TPU_OFFLOAD_MOONCAKE_LEAD": lambda: os.environ.get(
        "VLLM_TPU_OFFLOAD_MOONCAKE_LEAD", ""
    ),
    "VLLM_TPU_OFFLOAD_MOONCAKE_LOCAL_HOST": lambda: os.environ.get(
        "VLLM_TPU_OFFLOAD_MOONCAKE_LOCAL_HOST", ""
    ),
    "VLLM_TPU_OFFLOAD_MOONCAKE_LOW": lambda: os.environ.get(
        "VLLM_TPU_OFFLOAD_MOONCAKE_LOW", ""
    ),
    "VLLM_TPU_OFFLOAD_MOONCAKE_MASTER": lambda: os.environ.get(
        "VLLM_TPU_OFFLOAD_MOONCAKE_MASTER", ""
    ),
    "VLLM_TPU_OFFLOAD_MOONCAKE_MAX_OPS": lambda: os.environ.get(
        "VLLM_TPU_OFFLOAD_MOONCAKE_MAX_OPS", ""
    ),
    "VLLM_TPU_OFFLOAD_MOONCAKE_METADATA": lambda: os.environ.get(
        "VLLM_TPU_OFFLOAD_MOONCAKE_METADATA", ""
    ),
    "VLLM_TPU_OFFLOAD_MOONCAKE_METADATA_PORT": lambda: os.environ.get(
        "VLLM_TPU_OFFLOAD_MOONCAKE_METADATA_PORT", ""
    ),
    "VLLM_TPU_OFFLOAD_MOONCAKE_PATH": lambda: os.environ.get(
        "VLLM_TPU_OFFLOAD_MOONCAKE_PATH", ""
    ),
    "VLLM_TPU_OFFLOAD_MOONCAKE_POOL_GB": lambda: os.environ.get(
        "VLLM_TPU_OFFLOAD_MOONCAKE_POOL_GB", ""
    ),
    "VLLM_TPU_OFFLOAD_MOONCAKE_PROTOCOL": lambda: os.environ.get(
        "VLLM_TPU_OFFLOAD_MOONCAKE_PROTOCOL", ""
    ),
    "VLLM_TPU_OFFLOAD_MOONCAKE_PUT_TIMEOUT_S": lambda: os.environ.get(
        "VLLM_TPU_OFFLOAD_MOONCAKE_PUT_TIMEOUT_S", ""
    ),
    "VLLM_TPU_OFFLOAD_MOONCAKE_READ": lambda: os.environ.get(
        "VLLM_TPU_OFFLOAD_MOONCAKE_READ", ""
    ),
    "VLLM_TPU_OFFLOAD_MOONCAKE_SEGMENT_MB": lambda: os.environ.get(
        "VLLM_TPU_OFFLOAD_MOONCAKE_SEGMENT_MB", ""
    ),
    "VLLM_TPU_OFFLOAD_MOONCAKE_STAGING": lambda: os.environ.get(
        "VLLM_TPU_OFFLOAD_MOONCAKE_STAGING", ""
    ),
    "VLLM_TPU_OFFLOAD_MOONCAKE_THREADS": lambda: os.environ.get(
        "VLLM_TPU_OFFLOAD_MOONCAKE_THREADS", ""
    ),
    "VLLM_TPU_OFFLOAD_POOL_DEMOTE": lambda: os.environ.get(
        "VLLM_TPU_OFFLOAD_POOL_DEMOTE", ""
    ),
    "VLLM_TPU_OFFLOAD_POOL_DEMOTE_BATCH": lambda: os.environ.get(
        "VLLM_TPU_OFFLOAD_POOL_DEMOTE_BATCH", ""
    ),
    "VLLM_TPU_OFFLOAD_POOL_DEMOTE_LOW": lambda: os.environ.get(
        "VLLM_TPU_OFFLOAD_POOL_DEMOTE_LOW", ""
    ),
    "VLLM_TPU_OFFLOAD_POOL_DEMOTE_SERIAL": lambda: os.environ.get(
        "VLLM_TPU_OFFLOAD_POOL_DEMOTE_SERIAL", ""
    ),
    "VLLM_TPU_OFFLOAD_POOL_REGISTRY": lambda: os.environ.get(
        "VLLM_TPU_OFFLOAD_POOL_REGISTRY", ""
    ),
    "VLLM_TPU_OFFLOAD_POOL_WAIT_S": lambda: os.environ.get(
        "VLLM_TPU_OFFLOAD_POOL_WAIT_S", ""
    ),
    # Spec verify on vocabulary-shard candidates (runner/vocab_shard_verify.py).
    # Unit: candidates per TP shard per row. 0 = off; valid active values are
    # >= 2 (up to the per-rank vocab shard size), and steps qualify when every
    # request samples greedily or with 1 <= top_k < width.
    "VLLM_TPU_VERIFY_SHARD_TOPK": env_nonnegative_int("VLLM_TPU_VERIFY_SHARD_TOPK", 0),
    # Engine core and workers: run due garbage collections while the main
    # thread waits on a message queue or a token copy (runner/gc_at_waits.py).
    # Host-only.
    "VLLM_TPU_GC_AT_WAITS": env_bool("VLLM_TPU_GC_AT_WAITS", default=False),
    # Engine core: gc.freeze() once the engine core is built, before the busy
    # loop (runner/gc_at_waits.py). Host-only.
    "VLLM_TPU_GC_FREEZE": env_bool("VLLM_TPU_GC_FREEZE", default=False),
    # Engine core: untrack a request's prompt and all-token lists when the
    # Request is built. Host-only.
    "VLLM_TPU_GC_UNTRACK_TOKEN_LISTS": env_bool(
        "VLLM_TPU_GC_UNTRACK_TOKEN_LISTS", default=False
    ),
    # Engine core: generation-2 threshold set with the freeze; 0 keeps
    # CPython's. Host-only.
    "VLLM_TPU_GC_GEN2_THRESHOLD": env_nonnegative_int("VLLM_TPU_GC_GEN2_THRESHOLD", 0),
    # Engine core: seconds between generation-2 collections run at a
    # message-queue wait; 0 leaves generation 2 to CPython. Host-only.
    "VLLM_TPU_GC_GEN2_PERIOD_S": env_nonnegative_float(
        "VLLM_TPU_GC_GEN2_PERIOD_S", 0.0
    ),
    # Engine core: held-request counts separated by colons or commas
    # ("0:60:90:120"); the first wait at or above each logs a census of the
    # tracked heap and the length of one generation-2 pass. "" is off.
    # Host-only.
    "VLLM_TPU_GC_CENSUS": env_str("VLLM_TPU_GC_CENSUS", ""),
    # Load only safetensors shards whose keys belong to the draft model when an
    # index file is present (model_loader_patches.py).
    "VLLM_TPU_DRAFT_LOAD_INDEXED_SHARDS": env_bool(
        "VLLM_TPU_DRAFT_LOAD_INDEXED_SHARDS", default=False
    ),
    # Greedy draft tokens come from the vocabulary-parallel argmax
    # (runner/greedy_top_tokens.py) without gathering full draft logits.
    "VLLM_TPU_DRAFT_TOP_TOKENS": env_bool("VLLM_TPU_DRAFT_TOP_TOKENS", default=False),
    # Non-greedy spec verify as one program (tpu_runner._verify_fused_impl).
    "VLLM_TPU_VERIFY_FUSED": env_bool("VLLM_TPU_VERIFY_FUSED", default=False),
    # Async draft seed + input shift/scatter + gather pad as one program
    # (eagle3._async_seed_inputs_impl).
    "VLLM_TPU_DRAFT_SEED_FUSED": env_bool("VLLM_TPU_DRAFT_SEED_FUSED", default=False),
    # Build int64 seed/gather index vectors on-device from int32 H2D uploads.
    "VLLM_TPU_DRAFT_SEED_DEVICE_INDICES": env_bool(
        "VLLM_TPU_DRAFT_SEED_DEVICE_INDICES", default=False
    ),
    # MTP propose: upload per-request-count constants once and reuse them.
    "VLLM_TPU_PROPOSE_DEVICE_CONSTANTS": env_bool(
        "VLLM_TPU_PROPOSE_DEVICE_CONSTANTS", default=False
    ),
    # Vocab-parallel speculative-decode verify (VPS): keep per-rank vocab shards
    # of target logits and exchange top-KC candidates across TP ranks instead of
    # all-gathering full logits.
    "VLLM_TPU_VPS_VERIFY": env_bool("VLLM_TPU_VPS_VERIFY", default=False),
    # Fuse local logit selection, local LM head, VPS verify, folded read offsets,
    # and stats accumulation into one compiled program (0=off, 1=verify+RO,
    # 2=also fold drafter seed when supported). Compile cache keys on bool(val).
    "VLLM_TPU_VPS_VFY_ONE": lambda: vfy_one_value() > 0,
    # VPS uniform draw mode: "full"/"vpbx" (full-vocab draws gathered at
    # candidate IDs) or "candidate"/"vpb" (per-candidate draws).
    "VLLM_TPU_VPS_DRAWS": env_with_choices(
        "VLLM_TPU_VPS_DRAWS",
        "full",
        ["full", "vpbx", "candidate", "vpb"],
        case_sensitive=False,
    ),
    # Rounds of scratch uniform draws issued during VPS precompile to warm
    # torch_tpu's eager RNG programs (0 disables). Host-only.
    "VLLM_TPU_VPS_WARM_DRAWS": env_nonnegative_int("VLLM_TPU_VPS_WARM_DRAWS", 0),
    # Maximum per-chunk rows served by the VPS per-row full-vocab fallback
    # (0 disables the fallback).
    "VLLM_TPU_VPS_FALLBACK_ROWS": env_nonnegative_int("VLLM_TPU_VPS_FALLBACK_ROWS", 0),
    # Fold Mamba read-offset scatter operand computation into the VPS verify
    # compiled program.
    "VLLM_TPU_VPS_FUSED_READ_OFFSETS": env_bool(
        "VLLM_TPU_VPS_FUSED_READ_OFFSETS", default=False
    ),
    # Compute VPS uniform draws in-graph from a device int32 counter instead of
    # eager torch.rand programs.
    "VLLM_TPU_VPS_INGRAPH_RNG": env_bool("VLLM_TPU_VPS_INGRAPH_RNG", default=False),
    # Replace the 32-step float32 bisection in VPS candidate top-k masking with
    # a single descending top-k cutoff (bitwise identical).
    "VLLM_TPU_VPS_TOPK_CUTOFF": env_bool("VLLM_TPU_VPS_TOPK_CUTOFF", default=False),
    # Use tie-free int32 key top-k in VPS local candidate preselection for bf16
    # logits (exact match to stable descending sort).
    "VLLM_TPU_VPS_TOPK_KEYS": env_bool("VLLM_TPU_VPS_TOPK_KEYS", default=False),
    # "1": the VPS fallback verify's glue gathers run packed (one candidate-row
    # gather, one parameter gather per index vector, int32 flag math and
    # accept-length sums); bitwise identical.
    "VLLM_TPU_HXS_VERIFY_FUSE": env_with_choices(
        "VLLM_TPU_HXS_VERIFY_FUSE", "0", ["0", "1"]
    ),
    # Log VPS_FALLBACK stats every N fallback chunks (0 disables). Host-only.
    "VLLM_TPU_VPS_STATS_EVERY": env_nonnegative_int("VLLM_TPU_VPS_STATS_EVERY", 1000),
    # Warm VFY-ONE seed programs with serving's draft_lengths tensor aliasing.
    # Host-only.
    "VLLM_TPU_VFY_WARM_ALIAS": env_bool("VLLM_TPU_VFY_WARM_ALIAS", default=False),
    # Skip the redundant top-k candidate check on the VPS fallback path where
    # fallback eligibility decides VPS routing. Host-only.
    "VLLM_TPU_L4_SAMP_FB_ORDER": env_bool("VLLM_TPU_L4_SAMP_FB_ORDER", default=False),
    # Cache per-batch VPS verify host-built inputs across steady decode steps.
    # Host-only.
    "VLLM_TPU_L4_SAMP_SNAP": env_bool("VLLM_TPU_L4_SAMP_SNAP", default=False),
    # Copy VPS_FALLBACK stats counters to host non-blockingly behind an event.
    # Host-only.
    "VLLM_TPU_L4_VPS_STATS_ASYNC": env_bool(
        "VLLM_TPU_L4_VPS_STATS_ASYNC", default=False
    ),
    # Precompile only the served VPS verify path (at its in-range F=0 width)
    # during rejection-sampler warmup; non-VPS or F>0 paths compile lazily if
    # encountered at serving time.
    "VLLM_TPU_SPEC_VERIFY_PRECOMPILE_SERVED_ONLY": env_bool(
        "VLLM_TPU_SPEC_VERIFY_PRECOMPILE_SERVED_ONLY", default=False
    ),
    # Cap request buckets precompiled in _precompile_rejection_sampler (0=no cap);
    # request buckets above the cap compile lazily if encountered at serving time.
    "VLLM_TPU_SPEC_VERIFY_PRECOMPILE_MAX_SEQS": env_nonnegative_int(
        "VLLM_TPU_SPEC_VERIFY_PRECOMPILE_MAX_SEQS", 0
    ),
    # Extend VPS served-only precompile with full-draft (n*(K+1)) buckets up to
    # N requests beyond VLLM_TPU_SPEC_VERIFY_PRECOMPILE_MAX_SEQS (0=off). Host-only.
    "VLLM_TPU_SPEC_VERIFY_PRECOMPILE_FULL_DRAFT_MAX_SEQS": env_nonnegative_int(
        "VLLM_TPU_SPEC_VERIFY_PRECOMPILE_FULL_DRAFT_MAX_SEQS", 0
    ),
    # Compile the async spec-decode substitution tail into one steady-decode
    # program (read by spec_decode/draft_asm.py and Qwen38Runner).
    "VLLM_TPU_SPEC_TAIL_COMPILED": env_bool(
        "VLLM_TPU_SPEC_TAIL_COMPILED", default=False
    ),
    # Pad async spec_num_rejected to max_num_reqs so downstream substitution
    # sees a fixed rejected-count shape across request counts.
    "VLLM_TPU_SPEC_TAIL_REJ_PAD": env_bool("VLLM_TPU_SPEC_TAIL_REJ_PAD", default=False),
    # Draft ASM fold (spec_decode/draft_asm.py): on steady async decode verify
    # steps, fold step-1 seq_lens / tail bonus / rejected into seed, step-1
    # positions into carry, and the stride-(1+K) substitution source into the
    # fused draft loop. Compile-keyed (hashed).
    "VLLM_TPU_DRAFT_ASM_FOLD": env_bool("VLLM_TPU_DRAFT_ASM_FOLD", default=False),
    # Run the folded Draft ASM programs beside the base path for the first N
    # eligible serving steps and compare outputs (0 = off). Host-only.
    "VLLM_TPU_DRAFT_ASM_CHECK_STEPS": env_nonnegative_int(
        "VLLM_TPU_DRAFT_ASM_CHECK_STEPS", 0
    ),
    # Optional Draft ASM window switch ("", "0", "1"). Host-only.
    "VLLM_TPU_DRAFT_ASM_AB": env_with_choices(
        "VLLM_TPU_DRAFT_ASM_AB", "", ["", "0", "1"], case_sensitive=False
    ),
    # Fold draft step 0's carry into the fused draft-loop program
    # (spec_decode/draft_one.py). Requires VLLM_TPU_DRAFT_ASM_FOLD.
    # Compile-keyed.
    "VLLM_TPU_DRAFT_ASM_CARRY_LOOP": env_bool(
        "VLLM_TPU_DRAFT_ASM_CARRY_LOOP", default=False
    ),
    # Run draft step 0, the hidden/position carry, and the K-1 fused loop
    # steps as one compiled program per loop bucket (spec_decode/draft_one.py).
    # Requires VLLM_TPU_DRAFT_ASM_FOLD. Compile-keyed.
    "VLLM_TPU_DRAFT_ASM_ONE": env_bool("VLLM_TPU_DRAFT_ASM_ONE", default=False),
    # Optional Draft ASM stage window switches ("", "0", "1"). Host-only.
    "VLLM_TPU_DRAFT_ASM_CARRY_LOOP_AB": env_with_choices(
        "VLLM_TPU_DRAFT_ASM_CARRY_LOOP_AB", "", ["", "0", "1"], case_sensitive=False
    ),
    "VLLM_TPU_DRAFT_ASM_ONE_AB": env_with_choices(
        "VLLM_TPU_DRAFT_ASM_ONE_AB", "", ["", "0", "1"], case_sensitive=False
    ),
    # Run each combined draft-one program over min(loop_bucket, capacity)
    # request slots instead of full request capacity (spec_decode/draft_cap.py).
    # Requires VLLM_TPU_DRAFT_ASM_ONE. Compile-keyed.
    "VLLM_TPU_DRAFT_ASM_CAP": env_bool("VLLM_TPU_DRAFT_ASM_CAP", default=False),
    # Ship only the trailing W prompt tokens (from num_computed_tokens - W) in
    # NewRequestData on kv_consumer decode engines (0=off, >=16 to engage).
    # Host-only.
    "VLLM_TPU_PD_PROMPT_TAIL": env_nonnegative_int("VLLM_TPU_PD_PROMPT_TAIL", 0),
    # Demote superseded hit-on align-mode Mamba checkpoints to the evict-first
    # end of the cached free-block queue under memory pressure. Host-only.
    "VLLM_TPU_PREFIX_DEMOTE_STALE_CHECKPOINT": env_bool(
        "VLLM_TPU_PREFIX_DEMOTE_STALE_CHECKPOINT", default=False
    ),
    # High-concurrency decode host-cycle, scheduler, and compiler optimizations
    # (all default-OFF):
    # Max remote-KV admissions run during the engine core's token wait between
    # schedule() passes (0 disables).
    "VLLM_TPU_ADMIT_OFF": env_nonnegative_int("VLLM_TPU_ADMIT_OFF", 0),
    # With VLLM_TPU_ADMIT_OFF and the KV load pacing cap on: while a step is in
    # flight and the waiting head is a fresh async remote-KV load, a schedule
    # pass starts no remote load, so the wait that follows admits the head;
    # after this many such passes with no in-wait admission, passes admit as
    # without it (core/admit_off.py). 0 disables. Host-only.
    "VLLM_TPU_ADMIT_OFF_DEFER": env_nonnegative_int("VLLM_TPU_ADMIT_OFF_DEFER", 0),
    # Fuse deferred rejected-draft subtraction, placeholder substitution, and
    # draft-token extraction into one compiled program per chunk.
    "VLLM_TPU_POSTFWD_FUSED": env_bool("VLLM_TPU_POSTFWD_FUSED", default=False),
    # Direct cache-entry dispatch for eligible torch.compile(backend="tpu") helpers.
    "VLLM_TPU_FAST_COMPILED_CALL": env_bool(
        "VLLM_TPU_FAST_COMPILED_CALL", default=False
    ),
    # Memoize fast-call cache entry per argument signature ("", "0", "1", or "check").
    "VLLM_TPU_FAST_CALL_GUARD_MEMO": env_with_choices(
        "VLLM_TPU_FAST_CALL_GUARD_MEMO",
        "",
        ["", "0", "1", "check", "false", "off", "no"],
        case_sensitive=False,
    ),
    # Compile eligible helpers without Dynamo's GLOBAL_STATE guard.
    "VLLM_TPU_FAST_CALL_DROP_GLOBAL_STATE": env_bool(
        "VLLM_TPU_FAST_CALL_DROP_GLOBAL_STATE", default=False
    ),
    # Log fast-call engagement every N runner steps (0 = off).
    "VLLM_TPU_FAST_CALL_LOG_EVERY": env_nonnegative_int(
        "VLLM_TPU_FAST_CALL_LOG_EVERY", 200
    ),
    # The fast-call options also cover helper_compile helpers (their
    # helper-cache backend compiles like "tpu").
    "VLLM_TPU_FAST_CALL_HELPERS": env_bool("VLLM_TPU_FAST_CALL_HELPERS", default=False),
    # Defer finished-request KV block frees and Request deallocation from
    # update_from_output() to the engine core's message-queue waits.
    "VLLM_TPU_DEFER_FIN": env_bool("VLLM_TPU_DEFER_FIN", default=False),
    # Read non-output ranks' step RPC replies one call late in
    # MultiprocExecutor.collective_rpc.
    "VLLM_TPU_FANIN_LATE": env_bool("VLLM_TPU_FANIN_LATE", default=False),
    # Max defer budget (ms) to gate EngineCore.preprocess_add_request block
    # hashing into the engine core's token waits (0 disables).
    "VLLM_TPU_PREPROC_IN_WAIT": env_nonnegative_int("VLLM_TPU_PREPROC_IN_WAIT", 0),
    # Engine core: a new request's prompt reaches the workers as an int32
    # array instead of a list (core/prompt_token_array.py). Host-only.
    "VLLM_TPU_PROMPT_TOKEN_ARRAY": env_bool(
        "VLLM_TPU_PROMPT_TOKEN_ARRAY", default=False
    ),
    # Ship NewRequestData.block_ids across pickle as a single int32 buffer.
    "VLLM_TPU_NEWREQ_BLKARR": env_bool("VLLM_TPU_NEWREQ_BLKARR", default=False),
    # Skip the unread sampling-metadata rebuild in the TPU runner's
    # InputBatch.refresh_metadata (runner/newreq_refresh.py).
    "VLLM_TPU_NEWREQ_REFRESH_SKIP": env_bool(
        "VLLM_TPU_NEWREQ_REFRESH_SKIP", default=False
    ),
    # Log each rank's cumulative model-step counts by padded token bucket
    # every N steps (0 disables; runner/step_buckets.py).
    "VLLM_TPU_LOG_STEP_BUCKETS": env_nonnegative_int("VLLM_TPU_LOG_STEP_BUCKETS", 0),
    # Compatibility alias for VLLM_TPU_BLOCK_TABLE_STAGE_INC (unified
    # row-incremental block-table staging in attention_metadata.py).
    "VLLM_TPU_PAM_INCR": env_bool("VLLM_TPU_PAM_INCR", default=False),
    # Worker lockstep generation-2 GC period in steps (0 disables policy).
    "VLLM_TPU_GC_WORKER": env_nonnegative_int("VLLM_TPU_GC_WORKER", 0),
    # Emit per-rank HOSTRELEASE memory diagnostics around load and warm-up,
    # collect garbage before releasing post-load host heap, and enable
    # VLLM_TPU_WARMUP_DROP_FILES cleanup (worker/host_release.py). Host-only.
    "VLLM_TPU_WARMUP_HOST_RELEASE": env_bool(
        "VLLM_TPU_WARMUP_HOST_RELEASE", default=False
    ),
    # Colon-separated cache directories whose regular non-*.lock files local
    # rank 0 removes after a world barrier at the end of warm-up when
    # VLLM_TPU_WARMUP_HOST_RELEASE=1 (worker/host_release.py). Host-only.
    "VLLM_TPU_WARMUP_DROP_FILES": env_str("VLLM_TPU_WARMUP_DROP_FILES", ""),
    # Install worker GC counters and periodic stats logging without changing GC
    # policy.
    "VLLM_TPU_GC_WORKER_LOG": env_bool("VLLM_TPU_GC_WORKER_LOG", default=False),
    # Vectorize per-request input-preparation, async substitution, and
    # previous-results commit loops when batch size >= 48.
    "VLLM_TPU_HD_REQVEC": env_bool("VLLM_TPU_HD_REQVEC", default=False),
    # Keep CPU samples only in RunnerStageTiming.stage, skipping per-stage
    # TpuEvent pairs.
    "VLLM_TPU_HD_STAGE_CPU": env_bool("VLLM_TPU_HD_STAGE_CPU", default=False),
    # Stage canonical block-edge GDN seed copies speculatively without waiting
    # on the previous step's sampled-token D2H copy.
    "VLLM_TPU_L6_SEED_SPEC": env_bool("VLLM_TPU_L6_SEED_SPEC", default=False),
    # Disable XLA deduplicated call outlining for static token buckets with
    # size <= limit (0 disables).
    "TPU_NO_CODE_FUNCTIONS_MAX_TOKENS": env_nonnegative_int(
        "TPU_NO_CODE_FUNCTIONS_MAX_TOKENS", 0
    ),
    # Enable dynamic claim-based peer replay scheduling during parallel
    # precompile.
    "VLLM_TPU_PEER_REPLAY_CLAIMS": env_bool(
        "VLLM_TPU_PEER_REPLAY_CLAIMS", default=False
    ),
    # Group same-host ranks by graph fingerprint during static snake-deal peer
    # replay so ranks only wait on peers tracing the same subgraph.
    "VLLM_TPU_PEER_REPLAY_GROUPS": env_bool(
        "VLLM_TPU_PEER_REPLAY_GROUPS", default=False
    ),
    # Precompile compute_selected_logits under no_grad and at spec-verify
    # logits lengths (num_tokens_paddings up to max_num_reqs * (K + 1)).
    "VLLM_TPU_WARM_SPEC_LOGITS_LENGTHS": env_bool(
        "VLLM_TPU_WARM_SPEC_LOGITS_LENGTHS", default=True
    ),
    # Copy sampled tokens into reused pinned host buffers instead of a fresh
    # pageable tensor every step (runner/tpu_runner_async_output.py).
    "VLLM_TPU_PINNED_TOKEN_COPY": env_bool("VLLM_TPU_PINNED_TOKEN_COPY", default=False),
    # Reuse padded per-request temperature / top-k / top-p uploads while their
    # values repeat (tpu_runner._build_padded_sampling_params).
    "VLLM_TPU_SAMPLING_PARAMS_REUSE": env_bool(
        "VLLM_TPU_SAMPLING_PARAMS_REUSE", default=False
    ),
    # Seeded sampling (runner/seedfix.py; default off): a request with its own
    # SamplingParams.seed is admitted (tpu_platform.validate_request) and its
    # rows draw their uniforms from its per-request generator
    # (input_batch.generators), overwriting their slices of the shared draws,
    # so its output is reproducible by seed (except under
    # VLLM_TPU_VPS_DRAWS=candidate, where exact-tie fallback rows read the
    # shared uniform and in-range rows depend on verify route); unseeded rows
    # read the same uniforms as without it. Off: seeded requests are rejected
    # at admission, as before. Host-only (eager overlay; no compiled program
    # changes): in _TPU_COMPILE_ENV_IGNORED.
    "VLLM_TPU_SEEDED_SAMPLING": env_bool("VLLM_TPU_SEEDED_SAMPLING", default=False),
    # Cache the per-group (block table, width) list built by the staged
    # metadata walk instead of re-walking every KV cache group each step.
    "VLLM_TPU_STAGE_ENTRIES_CACHE": env_bool(
        "VLLM_TPU_STAGE_ENTRIES_CACHE", default=False
    ),
    # q38 SVGAP-3 LAND-PACE (models/qwen4_exp/experimental/land_pace.py), engine
    # core of a staged PD consumer with QWEN4_EXP_PD_LANDX_DEFER_REPACK:
    # "<budget_tokens>[:<max_hold_steps>]". Empty / unset / "0" is off.
    "VLLM_TPU_LAND_PACE": env_str("VLLM_TPU_LAND_PACE", ""),
    # q38 SVGAP-3 VERIFY-ASYNC (models/qwen4_exp/experimental/verify_async.py):
    # staged decode landing verify (QWEN4_EXP_PD_VERIFY_SPLIT_KEYS) copies its
    # read-back outputs to host non-blocking and compares/logs on a verify thread.
    "VLLM_TPU_VERIFY_ASYNC": env_bool("VLLM_TPU_VERIFY_ASYNC", default=False),
    # Async scheduling: wait for the previous step's sampled-token copy after
    # launching this step's draft rather than before it (sample_tokens).
    "VLLM_TPU_DEFER_PREV_RESULTS_WAIT": env_bool(
        "VLLM_TPU_DEFER_PREV_RESULTS_WAIT", default=False
    ),
    # Qwen38Runner on a pure KV consumer whose Raiden PD connector has no save
    # path (kv_role kv_consumer; TPURaidenConnector's no-op wait_for_save and
    # save_kv_layer): wait for the previous step's sampled tokens after the
    # draft launch, as without a KV connector, instead of before it. A
    # producer, kv_both or a connector with a save path keeps the early wait
    # (logged once). Host order only: the same programs with the same inputs.
    "VLLM_TPU_PD_CONSUMER_DEFER": env_bool("VLLM_TPU_PD_CONSUMER_DEFER", default=False),
    # Qwen3.8 MTP warm-up (experimental spec_decode/eagle3.py
    # _precompile_draft_seed): a prefill-only drafter also warms the draft seed
    # program at every request count 1..max_num_reqs, the index lengths its
    # device_seed bootstrap can take. Warm-up only: the same programs.
    "VLLM_TPU_DRAFT_SEED_WARM_ALL": env_bool(
        "VLLM_TPU_DRAFT_SEED_WARM_ALL", default=False
    ),
    # Spec decode on hybrid models: scatter post-verify mamba read offsets of
    # all groups in one compiled program.
    "VLLM_TPU_FUSED_READ_OFFSET_UPDATE": env_bool(
        "VLLM_TPU_FUSED_READ_OFFSET_UPDATE", default=False
    ),
    # Fold async spec step integer glue (post-verify read offsets + rejected
    # count + bonus; draft source assembly + pad; cross-step subtract;
    # substitution + draft extraction) into four compiled programs
    # (runner/glue_fold.py). Single-chunk async spec steps only.
    "VLLM_TPU_GLUE_FOLD": env_bool("VLLM_TPU_GLUE_FOLD", default=False),
    # With VLLM_TPU_GLUE_FOLD: run the stock ops on copies for the first N
    # folded steps and log mismatch counts once (must be 0).
    "VLLM_TPU_GLUE_FOLD_CHECK": env_nonnegative_int("VLLM_TPU_GLUE_FOLD_CHECK", 0),
    # Metadata walk: reuse the previous step's staged block-table upload when
    # its geometry and contents are unchanged.
    "VLLM_TPU_BLOCK_TABLE_UPLOAD_REUSE": env_bool(
        "VLLM_TPU_BLOCK_TABLE_UPLOAD_REUSE", default=False
    ),
    # Reuse the compact mamba_state_indices upload while the chunk's slot
    # list repeats (target prep and each draft forward rebuild it).
    "VLLM_TPU_MAMBA_INDICES_REUSE": env_bool("VLLM_TPU_MAMBA_INDICES_REUSE"),
    # Record stage-timing device events only when a KV connector consumes them.
    "VLLM_TPU_STAGE_TIMING_ONLY_WITH_SINK": env_bool(
        "VLLM_TPU_STAGE_TIMING_ONLY_WITH_SINK", default=False
    ),
    # Disable runner stage timing completely (no TpuEvent.record() even with a
    # KV connector sink).
    "VLLM_TPU_STAGE_TIMING_OFF": env_bool("VLLM_TPU_STAGE_TIMING_OFF", default=False),
    # Worker CPU pinning mode ("off", "numa", "slice", or "core") + reserve cores
    # + skip CPUs + NUMA page migration + IRQ dump + probe.
    "VLLM_TPU_CPU_PIN": env_with_choices(
        "VLLM_TPU_CPU_PIN", "off", ["off", "numa", "slice", "core"]
    ),
    "VLLM_TPU_CPU_PIN_RESERVE": env_nonnegative_int("VLLM_TPU_CPU_PIN_RESERVE", 2),
    # Pin EngineCore and API-server processes to the cores worker slices leave
    # free under VLLM_TPU_CPU_PIN=slice ("off", "reserved", or "reserved:<node>").
    "VLLM_TPU_CPU_PIN_ENGINE": env_str("VLLM_TPU_CPU_PIN_ENGINE", "off"),
    # Move each pinned worker's private pages to its chip's NUMA node
    # (migrate_pages) and prefer that node for the step thread's new
    # allocations (worker/cpu_pinning.py, default off).
    "VLLM_TPU_CPU_PIN_MIGRATE": env_bool("VLLM_TPU_CPU_PIN_MIGRATE", default=False),
    # CPU list (e.g. "0", "0-23") whose physical cores are omitted from worker
    # slices and the engine reserve while keeping each slice's size.
    "VLLM_TPU_CPU_PIN_SKIP_CPUS": env_str("VLLM_TPU_CPU_PIN_SKIP_CPUS", ""),
    # Rank 0 logs /proc/interrupts and /proc/softirqs (gzip + base64) every N s
    # (0 = off). Read-only, log-only.
    "VLLM_TPU_CPU_IRQ_DUMP_S": env_nonnegative_float("VLLM_TPU_CPU_IRQ_DUMP_S", 0.0),
    "VLLM_TPU_CPU_PROBE_S": env_nonnegative_float("VLLM_TPU_CPU_PROBE_S", 0.0),
    # Placement hook (worker/cpu_pinning.py affinity_config; all unset by
    # default). A CPU set is a cpulist with "+" between ranges
    # ("24-31+136-143"); a per-rank key holds one set per local rank joined by
    # ";", or one set for every rank. MAIN: every worker thread except raiden's
    # socket threads, applied when the worker process is created and at the
    # end of warmup in place of VLLM_TPU_CPU_PIN's plan. STEP: the step thread
    # alone. RAIDEN: raiden's socket threads, found as they appear. ENGINE /
    # API: the EngineCore (at its start) and the API server (at platform
    # activation); both need MAIN. Host affinity only.
    "VLLM_TPU_AFFINITY_MAIN": env_str("VLLM_TPU_AFFINITY_MAIN", ""),
    "VLLM_TPU_AFFINITY_STEP": env_str("VLLM_TPU_AFFINITY_STEP", ""),
    "VLLM_TPU_AFFINITY_RAIDEN": env_str("VLLM_TPU_AFFINITY_RAIDEN", ""),
    "VLLM_TPU_AFFINITY_ENGINE": env_str("VLLM_TPU_AFFINITY_ENGINE", ""),
    "VLLM_TPU_AFFINITY_API": env_str("VLLM_TPU_AFFINITY_API", ""),
    # TOPOLOGY: the host node CPU lists the sets were written for (";" between
    # nodes); required with any set, and on a host that differs the hook stays
    # off with a log line. POOL_WIDTH: the CPUs each worker is created on (its
    # MAIN set's first whole cores), which sizes the libtpu / XLA thread pools;
    # MAIN replaces it at warmup end.
    "VLLM_TPU_AFFINITY_TOPOLOGY": env_str("VLLM_TPU_AFFINITY_TOPOLOGY", ""),
    "VLLM_TPU_AFFINITY_POOL_WIDTH": env_str("VLLM_TPU_AFFINITY_POOL_WIDTH", ""),
    # Staged walk: one gather per mamba geometry class instead of per group.
    "VLLM_TPU_STAGED_WALK_CLASS_GATHER": env_bool(
        "VLLM_TPU_STAGED_WALK_CLASS_GATHER", default=False
    ),
    # Async substitution: pad next_tokens to a precompiled source length.
    "VLLM_TPU_WARMED_SUBSTITUTE_SOURCE": env_bool(
        "VLLM_TPU_WARMED_SUBSTITUTE_SOURCE", default=False
    ),
    # Request-sharded decode indexer selection under main-KV DCP (O1s).
    # Qwen4-exp QSA: round to BF16 with lax.reduce_precision instead of the
    # integer bit trick so XLA fuses the rounding into neighbouring ops.
    "VLLM_TPU_QSA_BF16_REDUCE_PRECISION": env_bool(
        "VLLM_TPU_QSA_BF16_REDUCE_PRECISION", default=False
    ),
    # Pad whole-row main KV writes to 128-row tiles (padded rows invalid, page
    # len(pool)) so non-multiple-of-128 writes (e.g., MTP draft 32/96 rows)
    # take the tiled writer kernels instead of the XLA scatter fallback.
    "VLLM_TPU_QSA_MAIN_PAD_TILE": env_bool("VLLM_TPU_QSA_MAIN_PAD_TILE", default=False),
    # With VLLM_TPU_QSA_INDEXER_TOKEN_SHARD (main-KV layouts, shards wider than
    # request slots): balance shards across TP ranks by round-robining short
    # verify requests from longest context (bitwise exact, default off).
    "VLLM_TPU_QSA_INDEXER_BALANCED_SHARD": env_bool(
        "VLLM_TPU_QSA_INDEXER_BALANCED_SHARD", default=False
    ),
    # QSA prefill: inside run_aligned, dispatch active prefix tiers
    # (0, T//4, T//2, T) guarded by starts[-1] without changing the cache
    # (bit-identical, default off).
    "VLLM_TPU_QSA_PREFILL_ACTIVE_PREFIX": env_bool(
        "VLLM_TPU_QSA_PREFILL_ACTIVE_PREFIX", default=False
    ),
    "VLLM_TPU_QSA_DECODE_REQUEST_SHARD": env_bool(
        "VLLM_TPU_QSA_DECODE_REQUEST_SHARD", default=False
    ),
    # Minimum token rows for O1s request-sharded decode selection (0 = no gate).
    "VLLM_TPU_QSA_DECODE_REQUEST_SHARD_MIN_ROWS": env_nonnegative_int(
        "VLLM_TPU_QSA_DECODE_REQUEST_SHARD_MIN_ROWS", 0
    ),
    # Union KV tile in tokens for O1s target decode RPA (0 = off).
    "VLLM_TPU_QSA_DECODE_RPA_UNION_O1S": env_nonnegative_int(
        "VLLM_TPU_QSA_DECODE_RPA_UNION_O1S", 0
    ),
    # Type RPA schedule arrays as HBM on the O1s target attend path.
    "VLLM_TPU_RPA_SCHEDULE_HBM_O1S": env_bool(
        "VLLM_TPU_RPA_SCHEDULE_HBM_O1S", default=False
    ),
    # Batched RPA KV fetch mode with compact schedule ("" default, "fast").
    "VLLM_TPU_QSA_DECODE_RPA_FETCH": env_str("VLLM_TPU_QSA_DECODE_RPA_FETCH", ""),
    # Transposed up-weight operand in fused HC decode kernel.
    "TPU_QWEN4_HC_DECODE_UP_T": env_bool("TPU_QWEN4_HC_DECODE_UP_T", default=False),
    # Minimum token rows to engage HC wide decode kernel (0 = default MIN_TOKENS).
    "TPU_QWEN4_HC_DECODE_WIDE_MIN_ROWS": env_nonnegative_int(
        "TPU_QWEN4_HC_DECODE_WIDE_MIN_ROWS", 0
    ),
    # qwen4_exp pipeline stages before the last return their hidden states
    # without a residual: the forward writes no [T, hc * hidden] zero residual
    # (zeros_like), and the hand-off (pp_ring / pp_wave end_forward) sends the
    # hidden states as they are instead of adding that zero residual. Default off.
    "VLLM_TPU_QWEN4_PP_NO_RESIDUAL": env_bool(
        "VLLM_TPU_QWEN4_PP_NO_RESIDUAL", default=False
    ),
    # Device-side jax.lax.cond branch to uniform_window_conv in pooled PLE.
    "VLLM_TPU_PLE_UNIFORM_COND": env_bool("VLLM_TPU_PLE_UNIFORM_COND", default=False),
    # Host PLE on the first pipeline stage: a step whose inputs are host tokens
    # hashes its n-gram ids on the host, gathers and uploads the rows before
    # the forward is dispatched, and the PLE layer takes them without the ids
    # copy (models/qwen4_exp/experimental/runner/ple_prefetch.py). Host-only.
    "VLLM_TPU_PLE_HOST_PREFETCH": env_bool("VLLM_TPU_PLE_HOST_PREFETCH", default=False),
    # Compare the first N prefetched id tensors with the device's ids; a
    # mismatch turns the prefetch off.
    "VLLM_TPU_PLE_HOST_PREFETCH_CHECK": env_nonnegative_int(
        "VLLM_TPU_PLE_HOST_PREFETCH_CHECK", 0
    ),
    # Let only one thread synchronize a sampled-token copy at a time (the
    # async-output thread and the deferred previous-results wait share one).
    "VLLM_TPU_SERIALIZE_COPY_WAIT": env_bool(
        "VLLM_TPU_SERIALIZE_COPY_WAIT", default=False
    ),
    # Staged PD consumer: plan landed loads' repacks inside host waits
    # (token copy, message queue, Stage-3 admission collective) and run the
    # step's Stage-3 submit pass before deferred repacks. Host-only.
    "VLLM_TPU_KVL_INWAIT": env_bool("VLLM_TPU_KVL_INWAIT", default=False),
    # With VLLM_TPU_KVL_INWAIT (runner/kvl_offthread.py): each rank plans a
    # load's repack in a planner process from the inputs snapshotted when the
    # load is reserved; the named step's repack takes that plan (inline if it
    # is missing or no longer valid). With QWEN4_EXP_PD_EARLY_POLL a rank whose
    # previous-results copy has landed skips that step's Raiden poll, for at
    # most 4 steps in a row. Every program and its inputs are the same.
    # Host-only.
    "VLLM_TPU_KVL_OFFTHREAD": env_bool("VLLM_TPU_KVL_OFFTHREAD", default=False),
    # A staged Qwen4Exp decode admits Stage-3 loads without the TP CPU
    # collectives of the submit pass (models/qwen4_exp/experimental/
    # admit_local.py): staging pages are released only in an engine-named
    # step, each rank reserves from its own free map with the engine's clock
    # for parked deadlines, followers stage no submit task, and the engine
    # compares a per-pass digest of every rank's admission state. The outcome
    # broadcast stays. Read here rather than in the experimental envs, whose
    # every name enters the qwen4_exp compile key. Host-only.
    "QWEN4_EXP_PD_LOCAL_ADMISSION": env_bool(
        "QWEN4_EXP_PD_LOCAL_ADMISSION", default=False
    ),
    # Incremental block-table staging (layers/core/attention_metadata.py):
    # track dirty rows per BlockTable and pack only mutated rows when geometry
    # is unchanged.
    "VLLM_TPU_BLOCK_TABLE_STAGE_INC": env_bool(
        "VLLM_TPU_BLOCK_TABLE_STAGE_INC", default=False
    ),
    # Compare each of the first N incremental packs with a full pack and raise
    # on any difference (0 = off).
    "VLLM_TPU_BLOCK_TABLE_STAGE_INC_CHECK": env_nonnegative_int(
        "VLLM_TPU_BLOCK_TABLE_STAGE_INC_CHECK", 0
    ),
    # KV cache groups of one class skip per-request coordinator work when the
    # class's representative group did nothing (core/kv_twin_groups.py).
    "VLLM_TPU_KV_TWIN_GROUPS": env_bool("VLLM_TPU_KV_TWIN_GROUPS", default=False),
    # Copy full fixed-length 1-D sampling parameter buffers in InputBatch
    # instead of [:num_reqs] slices (runner/sampling_copy_full.py).
    "VLLM_TPU_SAMPLING_COPY_FULL": env_bool(
        "VLLM_TPU_SAMPLING_COPY_FULL", default=False
    ),
    # Skip recording _record_input_staging_fence when no non-blocking H2D
    # upload occurred since the previous fence site (runner/l6_fskip.py).
    # An L6 lever: 0 / 1 / ab:<classes> (core/l6_ab.py).
    "VLLM_TPU_L6_FENCE_SKIP": env_str("VLLM_TPU_L6_FENCE_SKIP", ""),
    # Steady-step fast path (runner/l6_steady.py): reuses attention metadata,
    # reorder/chunk count, upstream reorder no-op, and adapter block tables on
    # unchanged decode steps. An L6 lever: 0 / 1 / ab:<classes> (core/l6_ab.py).
    "VLLM_TPU_L6_STEADY_STEP": env_str("VLLM_TPU_L6_STEADY_STEP", ""),
    "VLLM_TPU_L6_STEADY_STEP_CHECK": env_nonnegative_int(
        "VLLM_TPU_L6_STEADY_STEP_CHECK", 0
    ),
    # Steady-state decode carry for async speculative decode (runner/decode_carry.py):
    # skips input_ids/positions/seq_lens uploads and reuses steady index uploads.
    # An L6 lever: 0 / 1 / ab:<classes> (core/l6_ab.py).
    "VLLM_TPU_L6_DECODE_CARRY": env_str("VLLM_TPU_L6_DECODE_CARRY", ""),
    "VLLM_TPU_L6_DECODE_CARRY_CHECK": env_nonnegative_int(
        "VLLM_TPU_L6_DECODE_CARRY_CHECK", 0
    ),
    # Lean decode-carry host check and in-place record using STEADY's reorder
    # verdict (runner/l6_carry_lean.py). An L6 lever: 0 / 1 / ab:<classes>.
    "VLLM_TPU_L6_CARRY_LEAN": env_str("VLLM_TPU_L6_CARRY_LEAN", ""),
    "VLLM_TPU_L6_CARRY_LEAN_CHECK": env_nonnegative_int(
        "VLLM_TPU_L6_CARRY_LEAN_CHECK", 0
    ),
    # Short _prepare_inputs path for carried steady steps (runner/l6_prep_short.py).
    # An L6 lever: 0 / 1 / ab:<classes> (core/l6_ab.py).
    "VLLM_TPU_L6_PREP_SHORT": env_str("VLLM_TPU_L6_PREP_SHORT", ""),
    "VLLM_TPU_L6_PREP_SHORT_CHECK": env_nonnegative_int(
        "VLLM_TPU_L6_PREP_SHORT_CHECK", 0
    ),
    # Convert async-copied token rows to Python lists once and share between
    # get_output and _modify_prev_results (runner/tpu_runner_async_output.py).
    # An L6 lever: 0 / 1 / ab:<classes> (core/l6_ab.py).
    "VLLM_TPU_L6_TOKEN_LISTS": env_str("VLLM_TPU_L6_TOKEN_LISTS", ""),
    "VLLM_TPU_L6_TOKEN_LISTS_CHECK": env_nonnegative_int(
        "VLLM_TPU_L6_TOKEN_LISTS_CHECK", 0
    ),
    # Merged post-forward/carry + Qwen4 adapter step-inputs program
    # (runner/adapt_carry.py): runs subtract/substitute/extract and
    # fused_step_inputs as one compiled program and reuses steady-state
    # row-map scalars and n-gram windows. An L6 lever: 0 / 1 / ab:<classes>.
    "VLLM_TPU_L6_ADAPT_CARRY": env_str("VLLM_TPU_L6_ADAPT_CARRY", ""),
    "VLLM_TPU_L6_ADAPT_CARRY_CHECK": env_nonnegative_int(
        "VLLM_TPU_L6_ADAPT_CARRY_CHECK", 0
    ),
    # Lever engalloc (core/l6_engine_alloc.py): quiet decode calls of
    # KVCacheManager.allocate_slots / cache_blocks skip the per-group walk in
    # the engine core (0 / 1 / ab:<classes>, read per schedule).
    "VLLM_TPU_L6_ENGINE_ALLOC_FAST": env_str("VLLM_TPU_L6_ENGINE_ALLOC_FAST", ""),
    "VLLM_TPU_L6_ENGINE_ALLOC_FAST_CHECK": env_nonnegative_int(
        "VLLM_TPU_L6_ENGINE_ALLOC_FAST_CHECK", 0
    ),
    # Levers mkctx / mkthin (runner/l6_mk.py): host trims for MK whole-step
    # driver contexts and single-partition torch_tpu split-executable dispatch
    # (0 / 1 / ab:<classes>).
    "VLLM_TPU_L6_MK_CTX": env_str("VLLM_TPU_L6_MK_CTX", ""),
    "VLLM_TPU_L6_MK_CTX_CHECK": env_nonnegative_int("VLLM_TPU_L6_MK_CTX_CHECK", 0),
    "VLLM_TPU_L6_MK_THIN_TT": env_str("VLLM_TPU_L6_MK_THIN_TT", ""),
    "VLLM_TPU_L6_MK_THIN_TT_CHECK": env_nonnegative_int(
        "VLLM_TPU_L6_MK_THIN_TT_CHECK", 0
    ),
    # Lever aotskip (compilation/l6_aotskip.py): toggle AOT artifact per-call
    # guard checks per l6_ab window (0 / 1 / ab:<classes>; host-only).
    "VLLM_TPU_L6_AOT_SKIP": env_str("VLLM_TPU_L6_AOT_SKIP", ""),
    "VLLM_TPU_L6_AOT_SKIP_CHECK": env_nonnegative_int("VLLM_TPU_L6_AOT_SKIP_CHECK", 0),
    # Diagnostic sub-marks for Stage-3 KV load submit phases
    # (distributed/kv_transfer/stage3_async.py; host-only).
    "VLLM_TPU_S3_SUBMARKS": env_bool("VLLM_TPU_S3_SUBMARKS", default=False),
    # Stage-3 register-ahead (TPU_RAIDEN_STAGE3_REGISTER_AHEAD) clips each
    # token group's block table to the pages the computed tokens cover before
    # it publishes the send, as vLLM's finish clips its tables. Without it, a
    # prompt whose computed prefix ends on a page boundary carries the page the
    # speculative lookahead slot opened, and the send is refused as incomplete.
    # Host-only (scheduler side).
    "VLLM_TPU_S3_REGISTER_AHEAD_CLIP": env_bool(
        "VLLM_TPU_S3_REGISTER_AHEAD_CLIP", default=False
    ),
    # q38 L6-HOST step-time host levers (core/l6_ab.py; resolved once per
    # process, read per step, never at trace time). A lever value is 0 / 1 /
    # ab:<classes>: the A/B window clock (period in ms, or a step count; set
    # one), the class count, the lockstep confirm distance D (steps) and the
    # lockstep fingerprint directory.
    "VLLM_TPU_L6_AB_PERIOD_MS": env_nonnegative_int("VLLM_TPU_L6_AB_PERIOD_MS", 0),
    "VLLM_TPU_L6_AB_CLASSES": env_nonnegative_int("VLLM_TPU_L6_AB_CLASSES", 2),
    "VLLM_TPU_L6_AB_STEPS": env_nonnegative_int("VLLM_TPU_L6_AB_STEPS", 0),
    "VLLM_TPU_L6_AB_CONFIRM": env_nonnegative_int("VLLM_TPU_L6_AB_CONFIRM", 16),
    "VLLM_TPU_L6_AB_DIR": env_str("VLLM_TPU_L6_AB_DIR", ""),
    # Bound every L6 lever's CHECK mode to the first N worker steps (0 =
    # unbounded).
    "VLLM_TPU_L6_CHECK_STEPS": env_nonnegative_int("VLLM_TPU_L6_CHECK_STEPS", 0),
    # q38 W0 (runner/w0_step.py): whole-step decode megakernel ("shadow" or
    # "serve", optional comma-separated key=value pairs). Unset, empty, or 0: off.
    "VLLM_TPU_W0": lambda: os.getenv("VLLM_TPU_W0", "").strip(),
    # q38 W0: JSON manifest describing the external StepServe artifact to bind;
    # unset binds TestDoubleProgram.
    "VLLM_TPU_W0_PROGRAM": lambda: os.getenv("VLLM_TPU_W0_PROGRAM", "").strip(),
    # q38 W0: root directory used to resolve relative paths in VLLM_TPU_W0_PROGRAM.
    "TPU_MK_PROGRAM_ROOT": lambda: os.getenv("TPU_MK_PROGRAM_ROOT", "").strip(),
    # q38 W0: wall-time bound in ms for a serving shadow step's dry run.
    "VLLM_TPU_W0_DRY_BOUND_MS": env_float("VLLM_TPU_W0_DRY_BOUND_MS", 1000.0),
    # q38 W0 test switch: TP rank whose compile raises a planted failure (-1: off).
    "VLLM_TPU_W0_PLANT_COMPILE_FAILURE": env_int(
        "VLLM_TPU_W0_PLANT_COMPILE_FAILURE", -1
    ),
    # q38 W0 serve mode: directory holding per-rank persistent failure markers.
    "VLLM_TPU_W0_MARKER_DIR": lambda: os.getenv(
        "VLLM_TPU_W0_MARKER_DIR", "/tmp/vllm_tpu_w0_markers"
    ).strip(),
    # q38 W0 serve-mode test switch: "<rank>:<class>:<served step>".
    "VLLM_TPU_W0_PLANT_FAULT": lambda: os.getenv("VLLM_TPU_W0_PLANT_FAULT", "").strip(),
    # q38 W0: minimum live request count routed to W0 (1..64; default 33).
    "VLLM_TPU_W0_MIN_LIVE": env_int("VLLM_TPU_W0_MIN_LIVE", 33),
    # q38 W0: allow serving a program whose snapshot has not passed the walk.
    "VLLM_TPU_W0_SERVE_UNWALKED": lambda: (
        os.getenv("VLLM_TPU_W0_SERVE_UNWALKED", "") not in ("", "0")
    ),
    # q38 W0: a second program file, a 32-slot key (128 rows) served beside
    # VLLM_TPU_W0_PROGRAM's 64-slot one: a step of VLLM_TPU_W0_MIN_LIVE_32 to
    # 32 live requests runs the 32-slot program in the 128-row bucket, a step
    # of 33 to 64 the 64-slot program (runner/w0_step.py DualW0,
    # core/w0_core.py programs_of). Unset or empty: one program.
    "VLLM_TPU_W0_PROGRAM_32": lambda: os.getenv("VLLM_TPU_W0_PROGRAM_32", "").strip(),
    # q38 W0: the fewest live requests of a 32-slot program step, 1 to 32;
    # unset: 8.
    "VLLM_TPU_W0_MIN_LIVE_32": env_int("VLLM_TPU_W0_MIN_LIVE_32", 8),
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
    "TPU_PP_PROFILE_ROBUST_SLOPE": env_bool(
        "TPU_PP_PROFILE_ROBUST_SLOPE", default=False
    ),
    "VLLM_TPU_LMH_FP8_DRAFT": env_bool("VLLM_TPU_LMH_FP8_DRAFT", default=False),
    "VLLM_TPU_LMH_FUSED_TOP_TOKENS": env_bool(
        "VLLM_TPU_LMH_FUSED_TOP_TOKENS", default=False
    ),
    "VLLM_TPU_MTP_LOAD_FP8": env_bool("VLLM_TPU_MTP_LOAD_FP8", default=False),
    "VLLM_TPU_HC_DECODE_PREFER_FUSED": env_bool(
        "VLLM_TPU_HC_DECODE_PREFER_FUSED", default=False
    ),
    "QWEN4_EXP_PACK_COMPRESSED_K_128": env_bool(
        "QWEN4_EXP_PACK_COMPRESSED_K_128", default=False
    ),
    "VLLM_TPU_GDN_DIRECT_SOLVE": env_bool("VLLM_TPU_GDN_DIRECT_SOLVE", default=False),
    "VLLM_TPU_QSA_PREFILL_ALIGN_DMA": env_bool(
        "VLLM_TPU_QSA_PREFILL_ALIGN_DMA", default=False
    ),
    "VLLM_TPU_GDN_G1_BODY": env_bool("VLLM_TPU_GDN_G1_BODY", default=False),
    "VLLM_TPU_GDN_PACK_KB3_DMA": env_bool("VLLM_TPU_GDN_PACK_KB3_DMA", default=False),
    "VLLM_TPU_GDN_SCATTER_FREE_META": env_bool(
        "VLLM_TPU_GDN_SCATTER_FREE_META", default=False
    ),
    "VLLM_TPU_QSA_SCATTER_FREE_META": env_bool(
        "VLLM_TPU_QSA_SCATTER_FREE_META", default=False
    ),
    "VLLM_TPU_ROUTER_TOPK_FAST": env_bool("VLLM_TPU_ROUTER_TOPK_FAST", default=False),
    "VLLM_TPU_QSA_LOAD_FP8": env_bool("VLLM_TPU_QSA_LOAD_FP8", default=False),
    "VLLM_TPU_PREFILL_GDN_SHARED_LOAD_FP8": env_bool(
        "VLLM_TPU_PREFILL_GDN_SHARED_LOAD_FP8", default=False
    ),
    "VLLM_TPU_FP8_LINEAR_FAST_QUANT": env_bool(
        "VLLM_TPU_FP8_LINEAR_FAST_QUANT", default=False
    ),
    "VLLM_TPU_FP8_LINEAR_PREFILL_HIGH_PREC": env_bool(
        "VLLM_TPU_FP8_LINEAR_PREFILL_HIGH_PREC", default=False
    ),
    "VLLM_TPU_QSA_SC_GATHER_VMEM_FIT": env_bool(
        "VLLM_TPU_QSA_SC_GATHER_VMEM_FIT", default=False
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
    "VLLM_TPU_QSA_TOKEN_SHARD_IQ_SLICE": env_bool(
        "VLLM_TPU_QSA_TOKEN_SHARD_IQ_SLICE", default=False
    ),
    "TPU_STREAMIDX_SC2_OVERLAP": env_bool("TPU_STREAMIDX_SC2_OVERLAP", default=False),
    "VLLM_TPU_QSA_MAIN_SORTFREE_COMPACT": env_bool(
        "VLLM_TPU_QSA_MAIN_SORTFREE_COMPACT", default=False
    ),
    "VLLM_TPU_QSA_UNION_LOCAL_TAKE": env_bool(
        "VLLM_TPU_QSA_UNION_LOCAL_TAKE", default=False
    ),
    "VLLM_TPU_QSA_PREFILL_UNION_WALK_PIPE": env_nonnegative_int(
        "VLLM_TPU_QSA_PREFILL_UNION_WALK_PIPE", 0
    ),
    "VLLM_TPU_QSA_PREFILL_UNION_DOT16": env_bool(
        "VLLM_TPU_QSA_PREFILL_UNION_DOT16", default=False
    ),
    "VLLM_TPU_QSA_PREFILL_UNION_VGUARD_NONE": env_bool(
        "VLLM_TPU_QSA_PREFILL_UNION_VGUARD_NONE", default=False
    ),
    "QWEN4_EXP_MOE_FP4": env_bool("QWEN4_EXP_MOE_FP4"),
    "QWEN4_EXP_POOL_SIZING": env_str("QWEN4_EXP_POOL_SIZING", "hbm"),
    "QWEN4_EXP_STATIC_POOL_FILL": env_int("QWEN4_EXP_STATIC_POOL_FILL", 0),
    "TPU_MOE_COMBINE_PRESORTED": env_bool("TPU_MOE_COMBINE_PRESORTED"),
    "TPU_MOE_NONEP_COMBINE_PACKED": env_bool("TPU_MOE_NONEP_COMBINE_PACKED"),
    "TPU_MOE_NONEP_DISPATCH_CHUNKS": env_with_choices(
        "TPU_MOE_NONEP_DISPATCH_CHUNKS", "1", ["1", "2", "4"], case_sensitive=False
    ),
    "TPU_MOE_NONEP_FUSED_MLP": env_bool("TPU_MOE_NONEP_FUSED_MLP"),
    "TPU_MOE_NONEP_FP4_W4A8": env_bool("TPU_MOE_NONEP_FP4_W4A8", default=False),
    "TPU_MOE_NONEP_GATHER": env_with_choices(
        "TPU_MOE_NONEP_GATHER",
        "xla",
        ["xla", "sc_padded", "sc_fp8"],
        case_sensitive=False,
    ),
    "TPU_MOE_NONEP_GMM_BUCKET": env_with_choices(
        "TPU_MOE_NONEP_GMM_BUCKET", "0", ["0", "32", "64"]
    ),
    "TPU_MOE_NONEP_GMM_EXPERTS_PER_VISIT": env_with_choices(
        "TPU_MOE_NONEP_GMM_EXPERTS_PER_VISIT", "1", ["1", "2"]
    ),
    "TPU_MOE_NONEP_PERMUTE": env_with_choices(
        "TPU_MOE_NONEP_PERMUTE",
        "sorts",
        ["sorts", "packed_onehot"],
        case_sensitive=False,
    ),
    "TPU_MOE_NONEP_RFORM_PORT": env_bool("TPU_MOE_NONEP_RFORM_PORT"),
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
    "TPU_SC_COMBINE_DENSE": env_str("TPU_SC_COMBINE_DENSE", ""),
    "VLLM_TPU_GDN_PREFILL_BF16_QKV_2D": env_bool("VLLM_TPU_GDN_PREFILL_BF16_QKV_2D"),
    "VLLM_TPU_GDN_PREFILL_NO_ZERO_INIT": env_bool("VLLM_TPU_GDN_PREFILL_NO_ZERO_INIT"),
    "VLLM_TPU_GDN_PREFILL_QKV_FROM_PROJ": env_bool(
        "VLLM_TPU_GDN_PREFILL_QKV_FROM_PROJ"
    ),
    "VLLM_TPU_PLE_FUSED": env_bool("VLLM_TPU_PLE_FUSED"),
    "VLLM_TPU_PLE_FUSED_PRECISION": env_with_choices(
        "VLLM_TPU_PLE_FUSED_PRECISION", "torch", ["torch", "xla"]
    ),
    "VLLM_TPU_PLE_FUSED_TAP_MODE": env_with_choices(
        "VLLM_TPU_PLE_FUSED_TAP_MODE",
        "slice",
        ["slice", "roll", "mxu", "single", "single_mxu"],
    ),
    "VLLM_TPU_PLE_FUSED_TILE": env_int("VLLM_TPU_PLE_FUSED_TILE", 128),
    "VLLM_TPU_QSA_COMPRESSED_RUN_WRITE": env_bool(
        "VLLM_TPU_QSA_COMPRESSED_RUN_WRITE", default=True
    ),
    "VLLM_TPU_QSA_INDEX_ROPE_DERIVED": env_strict_bool(
        "VLLM_TPU_QSA_INDEX_ROPE_DERIVED"
    ),
    "VLLM_TPU_QSA_MAIN_KV_DMA_BATCH": env_nonnegative_int(
        "VLLM_TPU_QSA_MAIN_KV_DMA_BATCH", 0
    ),
    "VLLM_TPU_QSA_PREFILL_EPI_FOLD": env_bool(
        "VLLM_TPU_QSA_PREFILL_EPI_FOLD", default=False
    ),
    "VLLM_TPU_QSA_PREFILL_INDEXER_BKV": env_nonnegative_int(
        "VLLM_TPU_QSA_PREFILL_INDEXER_BKV", 256
    ),
    "VLLM_TPU_QSA_PREFILL_INDEXER_CHUNK": env_nonnegative_int(
        "VLLM_TPU_QSA_PREFILL_INDEXER_CHUNK", 0
    ),
    "VLLM_TPU_QSA_PREFILL_INDEXER_NO_COND": env_bool(
        "VLLM_TPU_QSA_PREFILL_INDEXER_NO_COND", default=False
    ),
    "VLLM_TPU_QSA_PREFILL_LEAN": env_bool("VLLM_TPU_QSA_PREFILL_LEAN"),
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
    "VLLM_TPU_QSA_PREFILL_RING_PRODUCER": env_bool(
        "VLLM_TPU_QSA_PREFILL_RING_PRODUCER", default=False
    ),
    "VLLM_TPU_QSA_PREFILL_SC_BOUNDED_COPY": env_bool(
        "VLLM_TPU_QSA_PREFILL_SC_BOUNDED_COPY", default=False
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
    "VLLM_TPU_QSA_PREFILL_UNION_SC_BITSET": env_bool(
        "VLLM_TPU_QSA_PREFILL_UNION_SC_BITSET"
    ),
    "VLLM_TPU_QSA_PREFILL_UNION_SC_BITS_PLAN": env_bool(
        "VLLM_TPU_QSA_PREFILL_UNION_SC_BITS_PLAN"
    ),
    "VLLM_TPU_QSA_PREFILL_UNION_SHARE_BITS": env_bool(
        "VLLM_TPU_QSA_PREFILL_UNION_SHARE_BITS"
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
    "VLLM_TPU_QSA_QCHAIN": env_bool("VLLM_TPU_QSA_QCHAIN", default=False),
    "VLLM_TPU_QSA_QCHAIN_EDITS": env_str("VLLM_TPU_QSA_QCHAIN_EDITS", "1234"),
    "VLLM_TPU_QSA_ZERO_PREFIX_FAST": env_bool(
        "VLLM_TPU_QSA_ZERO_PREFIX_FAST", default=False
    ),
    "VLLM_TPU_DECODE_TP_AR": env_str("VLLM_TPU_DECODE_TP_AR", ""),
    "VLLM_TPU_DECODE_TP_AR_MAX_ROWS": env_str("VLLM_TPU_DECODE_TP_AR_MAX_ROWS", ""),
    "VLLM_TPU_DECODE_TP_AR_PAD16": env_str("VLLM_TPU_DECODE_TP_AR_PAD16", ""),
    "VLLM_TPU_GDN_STEP_KERNEL_METADATA": env_bool(
        "VLLM_TPU_GDN_STEP_KERNEL_METADATA", default=False
    ),
    "VLLM_TPU_GDN_V3_SINGLE_LAUNCH": env_bool(
        "VLLM_TPU_GDN_V3_SINGLE_LAUNCH", default=False
    ),
    "VLLM_TPU_PLE_OWNED_GATHER_PCT": env_nonnegative_int(
        "VLLM_TPU_PLE_OWNED_GATHER_PCT", 0
    ),
    "VLLM_TPU_PLE_WINDOW_WRITE": env_bool("VLLM_TPU_PLE_WINDOW_WRITE", default=False),
    "VLLM_TPU_MK_MOE_EP_OVERLAP": env_bool("VLLM_TPU_MK_MOE_EP_OVERLAP", default=False),
    "VLLM_TPU_MK_QSA_SELECT_OPT": env_bool("VLLM_TPU_MK_QSA_SELECT_OPT", default=False),
    "VLLM_TPU_MK_XLAYER_PREFETCH": env_bool(
        "VLLM_TPU_MK_XLAYER_PREFETCH", default=False
    ),
    "VLLM_TPU_MK_QSA_SMALL_BATCH": env_bool(
        "VLLM_TPU_MK_QSA_SMALL_BATCH", default=False
    ),
    "VLLM_TPU_MK_SMALL_AR_ONESHOT_MAX_B": env_nonnegative_int(
        "VLLM_TPU_MK_SMALL_AR_ONESHOT_MAX_B", 0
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
    "VLLM_TPU_QSA_PREFILL_PAGE_ALIGN_QB": env_bool(
        "VLLM_TPU_QSA_PREFILL_PAGE_ALIGN_QB", default=False
    ),
    "TPU_PP_PROFILE_AUTO_ROBUST": env_bool("TPU_PP_PROFILE_AUTO_ROBUST", default=False),
    "VLLM_TPU_QSA_INDEXER_KEY_LANES": env_nonnegative_int(
        "VLLM_TPU_QSA_INDEXER_KEY_LANES", 0
    ),
    "VLLM_TPU_QSA_INDEXER_TAIL_SKIP": env_nonnegative_int(
        "VLLM_TPU_QSA_INDEXER_TAIL_SKIP", 0
    ),
    "VLLM_TPU_QSA_PREFILL_INDEXER_AUTO_KEY_LANES": env_bool(
        "VLLM_TPU_QSA_PREFILL_INDEXER_AUTO_KEY_LANES", default=False
    ),
    "VLLM_TPU_QSA_PREFILL_INDEXER_STRIDED_128": env_bool(
        "VLLM_TPU_QSA_PREFILL_INDEXER_STRIDED_128", default=False
    ),
    "VLLM_TPU_MK_SMALL_BATCH_MB8": env_bool(
        "VLLM_TPU_MK_SMALL_BATCH_MB8", default=False
    ),
    "VLLM_TPU_MK_GDN_VEC_SMALL": env_bool("VLLM_TPU_MK_GDN_VEC_SMALL", default=False),
    "VLLM_TPU_MK_SMALL_BATCH_SPARSE_MOE": env_bool(
        "VLLM_TPU_MK_SMALL_BATCH_SPARSE_MOE", default=False
    ),
    "FUSED_MOE_DECODE_COMPACT_SMALL_ROWS": env_nonnegative_int(
        "FUSED_MOE_DECODE_COMPACT_SMALL_ROWS", 0
    ),
    "TPU_MOE_NONEP_COMPACT_PREFILL": env_bool(
        "TPU_MOE_NONEP_COMPACT_PREFILL", default=False
    ),
    "VLLM_TPU_MK_QSA_TWIN_CHUNKS": env_bool(
        "VLLM_TPU_MK_QSA_TWIN_CHUNKS", default=False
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
    "VLLM_TPU_MK_SCATTER_DUAL_CORE": env_bool(
        "VLLM_TPU_MK_SCATTER_DUAL_CORE", default=False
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
    "VLLM_TPU_L6_ENVS_CACHE": env_str("VLLM_TPU_L6_ENVS_CACHE", ""),
    "VLLM_TPU_L6_ENVS_CACHE_CHECK": env_nonnegative_int(
        "VLLM_TPU_L6_ENVS_CACHE_CHECK", 0
    ),
    "VLLM_TPU_L6_ENVS_CENSUS": env_nonnegative_int("VLLM_TPU_L6_ENVS_CENSUS", 0),
    "VLLM_TPU_L6_PREP_TRIMS": env_str("VLLM_TPU_L6_PREP_TRIMS", ""),
    "VLLM_TPU_L6_PREP_TRIMS_CHECK": env_nonnegative_int(
        "VLLM_TPU_L6_PREP_TRIMS_CHECK", 0
    ),
    "VLLM_TPU_L6_SETUP_FREE": env_str("VLLM_TPU_L6_SETUP_FREE", ""),
    "VLLM_TPU_L6_SETUP_FREE_CHECK": env_nonnegative_int(
        "VLLM_TPU_L6_SETUP_FREE_CHECK", 0
    ),
    "VLLM_TPU_Q38_DLF": env_bool("VLLM_TPU_Q38_DLF", default=False),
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


_freeze_hooks: list[Callable[[], None]] = []


def register_freeze_hook(hook: Callable[[], None]) -> None:
    """Run `hook` from freeze_reads (e.g. a model directory's own env module)."""
    if hook not in _freeze_hooks:
        _freeze_hooks.append(hook)


def freeze_reads() -> None:
    """VLLM_TPU_ENVS_FREEZE: from now on, the first read of a variable stores
    its value as a module attribute, so later reads never reach __getattr__.

    Values are computed lazily, on the same read that computed them before:
    a variable that is never read is never parsed, and a malformed value
    raises where it raised before. Call it once the process has finished
    setting its environment (a worker after warmup). Registered freeze hooks
    run too.
    """
    global __getattr__
    for hook in _freeze_hooks:
        hook()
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
    return list(environment_variables.keys())


def use_raiden_glm_admission() -> bool:
    """True when Raiden KV-cache manager and GLM Stage-3 admission are both enabled."""
    mod = sys.modules[__name__]
    return bool(mod.TPU_USE_RAIDEN_KV_CACHE_MANAGER and mod.TPU_RAIDEN_GLM_ADMISSION)


def is_indexer_kv_cache_mode_explicit() -> bool:
    """True when VLLM_TPU_INDEXER_KV_CACHE_MODE was explicitly set."""
    return "VLLM_TPU_INDEXER_KV_CACHE_MODE" in os.environ


def vfy_one_value() -> int:
    """Mode of ``VLLM_TPU_VPS_VFY_ONE``: 0 (off), 1 (verify+RO), or 2 (+seed)."""
    raw = (os.getenv("VLLM_TPU_VPS_VFY_ONE") or "").strip().lower()
    if raw in ("", "0", "false", "no", "off"):
        return 0
    if raw in ("1", "true", "yes", "on"):
        return 1
    if raw == "2":
        return 2
    raise ValueError(
        f"Invalid value '{raw}' for VLLM_TPU_VPS_VFY_ONE. Valid options: 0, 1, 2."
    )
