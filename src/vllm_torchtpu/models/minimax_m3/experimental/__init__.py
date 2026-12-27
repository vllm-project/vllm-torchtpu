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

"""MiniMax M3 on TPU (experimental tier: hill-climbing, not in the support matrix).

`register` runs from the outer package's `register` (lazily, inside that
function), so the model modules load only when this architecture is served.
"""

from vllm_torchtpu.models.minimax_m3 import _ARCHITECTURES

# Keep in sync with variants.VARIANTS["model"] / ["draft"] (test_plan checks).
_MODEL = "vllm_torchtpu.models.minimax_m3.experimental.model:MiniMaxM3SparseForCausalLM"
# The checkpoint's dspark/ draft; keep in sync with dspark.ARCHITECTURE.
_DSPARK_ARCHITECTURE = "DSparkMiniMaxDraftModel"
_DSPARK_MODEL = (
    "vllm_torchtpu.models.minimax_m3.experimental.dspark:MiniMaxM3DSparkForCausalLM"
)
_PP_DSPARK_PRODUCER = (
    "vllm_torchtpu.models.minimax_m3.experimental.pp:admits_dspark_producer"
)
_PP_DRAFT_KV_HEAD_MAJOR = (
    "vllm_torchtpu.models.minimax_m3.experimental.pp:draft_kv_head_major"
)
_PP_STAGE3_REGISTER_AHEAD = (
    "vllm_torchtpu.models.minimax_m3.experimental.pp:stage3_register_ahead"
)
_PP_STAGE3_PACKED_SLOTS = (
    "vllm_torchtpu.models.minimax_m3.experimental.pp:stage3_packed_staging_slots"
)
_PP_DSPARK_HANDOFF_ASYNC = (
    "vllm_torchtpu.models.minimax_m3.experimental.pp:dspark_handoff_async"
)
_PP_STAGE3_REGISTER_ASYNC = (
    "vllm_torchtpu.models.minimax_m3.experimental.pp:stage3_register_async"
)
_PP_STAGE3_PACK_SYNC_DEFERRED = (
    "vllm_torchtpu.models.minimax_m3.experimental.pp:stage3_pack_sync_deferred"
)
_PP_STAGE3_ASYNC_CLEANUP = (
    "vllm_torchtpu.models.minimax_m3.experimental.pp:stage3_async_cleanup"
)
_PP_STAGE3_CHUNK_STAGING = (
    "vllm_torchtpu.models.minimax_m3.experimental.pp:stage3_chunk_staging"
)
_PP_DRAFT_KV_WINDOW = "vllm_torchtpu.models.minimax_m3.experimental.pp:draft_kv_window"
_STAGING_SCHED_FINISH = (
    "vllm_torchtpu.models.minimax_m3.experimental.pp:staging_sched_finish"
)
_PP_STAGE3_REGISTER_WORKERS = (
    "vllm_torchtpu.models.minimax_m3.experimental.pp:stage3_register_workers"
)
_PP_STAGE3_LEASE_BLOCKS = (
    "vllm_torchtpu.models.minimax_m3.experimental.pp:stage3_staging_lease_blocks"
)
_PP_STAGE3_PULL_CHUNK_TOKENS = (
    "vllm_torchtpu.models.minimax_m3.experimental.pp:stage3_pull_chunk_tokens"
)
_PP_RING_EXTRA_STEPS = (
    "vllm_torchtpu.models.minimax_m3.experimental.pp:ring_extra_steps"
)
_PREFILL_LONG_PROMPT_CAP = (
    "vllm_torchtpu.models.minimax_m3.experimental.pp:long_prompt_cap"
)
_STAGE3_PULL_INFLIGHT = (
    "vllm_torchtpu.models.minimax_m3.experimental.pp:stage3_pull_inflight_mib"
)
_PP_STAGE3_SEND_POLICY = (
    "vllm_torchtpu.models.minimax_m3.experimental.pp:stage3_send_policy"
)
_PAGE_TABLE_ENTRY_BYTES = (
    "vllm_torchtpu.models.minimax_m3.experimental.kernels.page_table:entry_bytes"
)
# int32 page-table SMEM budget (`kernels.page_table.INT32_MAX_BYTES`, or
# lower with the plan knob page_table_smem_kib).
_PAGE_TABLE_SMEM_BYTES = (
    "vllm_torchtpu.models.minimax_m3.experimental.kernels.page_table:smem_budget_bytes"
)


def register() -> None:
    from vllm.model_executor.models import ModelRegistry
    from vllm.model_executor.models.config import MODELS_CONFIG_MAP

    from vllm_torchtpu.distributed.dcp import (
        register_kv_head_spanning_dcp_architectures,
    )
    from vllm_torchtpu.layers.adapter.quantization import register_tpu_quant_config
    from vllm_torchtpu.models.minimax_m3.experimental.hooks import TPUMiniMaxM3Config
    from vllm_torchtpu.models.minimax_m3.experimental.quant import (
        QUANT_METHOD,
        MiniMaxM3QuantConfig,
    )
    from vllm_torchtpu.offload.multi_shapes_kv import (
        register_multi_shapes_kv_architectures,
    )
    from vllm_torchtpu.page_table_entries import (
        register_page_table_entry_bytes,
        register_page_table_smem_bytes,
    )
    from vllm_torchtpu.platforms.pp_validation import (
        register_pp_draft_kv_head_major,
        register_pp_draft_kv_window,
        register_pp_dspark_handoff_async,
        register_pp_dspark_producer,
        register_pp_ring_extra_steps,
        register_pp_stage3_async_cleanup,
        register_pp_stage3_chunk_staging,
        register_pp_stage3_pack_sync_deferred,
        register_pp_stage3_packed_slots,
        register_pp_stage3_pull_chunk_tokens,
        register_pp_stage3_register_ahead,
        register_pp_stage3_register_async,
        register_pp_stage3_register_workers,
        register_pp_stage3_send_policy,
        register_pp_stage3_staging_lease_blocks,
        register_prefill_long_prompt_cap,
        register_stage3_pull_inflight_mib,
        register_staging_sched_finish,
    )

    for arch in _ARCHITECTURES:
        ModelRegistry.register_model(arch, _MODEL)
        MODELS_CONFIG_MAP[arch] = TPUMiniMaxM3Config
    ModelRegistry.register_model(_DSPARK_ARCHITECTURE, _DSPARK_MODEL)
    register_tpu_quant_config(QUANT_METHOD, MiniMaxM3QuantConfig)
    # The [K | V] and index caches differ in row width, so KV offload
    # registers them array by array.
    register_multi_shapes_kv_architectures(*_ARCHITECTURES)
    # 16-bit page tables (model plan knob pt16) halve the block-table SMEM.
    register_page_table_entry_bytes(_PAGE_TABLE_ENTRY_BYTES, *_ARCHITECTURES)
    # int32 tables up to 768 KiB (a DDP3 40-request decode step stays one
    # forward).
    register_page_table_smem_bytes(_PAGE_TABLE_SMEM_BYTES, *_ARCHITECTURES)
    # DCP up to the TP size: a wide group stores several KV heads per rank.
    register_kv_head_spanning_dcp_architectures(*_ARCHITECTURES)
    # A producer pipeline runs the DSpark context on its last stage when the
    # plan carries it across the stages (pp_dspark_carry).
    register_pp_dspark_producer(_PP_DSPARK_PRODUCER, *_ARCHITECTURES)
    # Its draft KV, stored head-major (pp_draft_kv_head_major), ships to a
    # decode sharding draft KV heads and tokens over DCP.
    register_pp_draft_kv_head_major(_PP_DRAFT_KV_HEAD_MAJOR, *_ARCHITECTURES)
    # Its Stage-3 sends register in the prompt-completing step
    # (pp_register_ahead) instead of a step after the finish.
    register_pp_stage3_register_ahead(_PP_STAGE3_REGISTER_AHEAD, *_ARCHITECTURES)
    # It packs them into pp_packed_staging_slots separate staging buffers.
    register_pp_stage3_packed_slots(_PP_STAGE3_PACKED_SLOTS, *_ARCHITECTURES)
    # Its stages cap their in-flight sends (pp_stage3_max_inflight_sends) and
    # may pack only after the forward (pp_stage3_pack_after_forward).
    register_pp_stage3_send_policy(_PP_STAGE3_SEND_POLICY, *_ARCHITECTURES)
    # Its last stage may only enqueue the DSpark handoff writes
    # (pp_dspark_handoff_async).
    register_pp_dspark_handoff_async(_PP_DSPARK_HANDOFF_ASYNC, *_ARCHITECTURES)
    # Its Stage-3 packed pool may cap the host staging blocks per lease
    # (pp_stage3_staging_lease_blocks).
    register_pp_stage3_staging_lease_blocks(_PP_STAGE3_LEASE_BLOCKS, *_ARCHITECTURES)
    # Its Stage-3 sends may register as pull chunks
    # (pp_stage3_pull_chunk_tokens).
    register_pp_stage3_pull_chunk_tokens(_PP_STAGE3_PULL_CHUNK_TOKENS, *_ARCHITECTURES)
    # Its pipeline engine may keep a set number of extra steps in flight under
    # the ring (pp_ring_extra_steps).
    register_pp_ring_extra_steps(_PP_RING_EXTRA_STEPS, *_ARCHITECTURES)
    # Its pipeline prefill may cap the long prompts prefilling at once
    # (pp_max_long_running, pp_long_prompt_tokens).
    register_prefill_long_prompt_cap(_PREFILL_LONG_PROMPT_CAP, *_ARCHITECTURES)
    # Its decode engine may take chunked Stage-3 pulls
    # (stage3_pull_inflight_mib).
    register_stage3_pull_inflight_mib(_STAGE3_PULL_INFLIGHT, *_ARCHITECTURES)
    # Its Stage-3 packed registration may run off the step path
    # (pp_stage3_register_async).
    register_pp_stage3_register_async(_PP_STAGE3_REGISTER_ASYNC, *_ARCHITECTURES)
    # ... on that many worker threads (pp_stage3_register_workers).
    register_pp_stage3_register_workers(_PP_STAGE3_REGISTER_WORKERS, *_ARCHITECTURES)
    # ... and sync its packs there (pp_stage3_pack_sync_deferred).
    register_pp_stage3_pack_sync_deferred(
        _PP_STAGE3_PACK_SYNC_DEFERRED, *_ARCHITECTURES
    )
    # ... and run its cleanup and status RPCs there (pp_stage3_async_cleanup).
    register_pp_stage3_async_cleanup(_PP_STAGE3_ASYNC_CLEANUP, *_ARCHITECTURES)
    # ... and take its staging rows per pull chunk (pp_stage3_chunk_staging).
    register_pp_stage3_chunk_staging(_PP_STAGE3_CHUNK_STAGING, *_ARCHITECTURES)
    # Its draft stage may keep only the last-W draft KV window
    # (pp_draft_kv_window).
    register_pp_draft_kv_window(_PP_DRAFT_KV_WINDOW, *_ARCHITECTURES)
    # Its staged KV offload may finish host loads from the scheduler
    # (staging_sched_finish; any pipeline depth).
    register_staging_sched_finish(_STAGING_SCHED_FINISH, *_ARCHITECTURES)
