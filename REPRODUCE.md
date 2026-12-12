# Reproducing the GLM-5.2 PP8 x TP1 prefill stack

This branch is `glm-agentx` plus the commits of a prefill-only serving stack for GLM-5.2 on one TPU v7x host, plus
this file. It is published so that the configuration can be read and rerun. It carries no results.

## The code that ran

The server ran commit `3a4de1fe824a52d412c9f0ac1be8bfc2c573272c`, which is not published.
This branch's code (its tree just before this file was added) differs from that commit only in comments, one
docstring line and one printed report label, in these test files:

- `tests/distributed/test_glm_pp_dcp_sal.py` (1 line)
- `tests/distributed/test_pp_shift.py` (1 line)
- `tests/kernels/test_fused_moe_prefill_nvfp4_one_core.py` (3 lines)
- `tests/offload/test_raiden_lazy_incremental_scan.py` (1 line)

Run ids and internal labels were removed from those lines. No other file differs.

The stack's current server runs commit `9f3bbcd56870fec58114cf2788af8f03e999a3f0`, also not published. It is the
commit above plus the two commits that follow this file on this branch: host-order DMA and contiguous allocation. This
branch's code at its tip (apart from this file) differs from it only in the same test lines. That server changes the
configuration below in three places (see "Host-order DMA" after the stack's server): host-order DMA on, contiguous
allocation present but off, and a larger host KV tier (`cpu_bytes_to_use` 728533827584 bytes, 678.5 GiB, instead of
633507676160 bytes, 590 GiB). The end-to-end prefill/decode (P/D) runs use the same code with a 590 GiB host cache and
additional P/D connector settings, not covered here.

## What the stack is

- **Pipeline parallelism, 8 stages x tensor parallelism 1** on one 4-chip host: each of the host's 8 TPU devices
  runs one pipeline stage (`--pipeline-parallel-size 8 --tensor-parallel-size 1`).
- **Buffered point-to-point hand-off** between stages (`TPU_PP_HANDOFF=buffered`, `TPU_PP_HANDOFF_DEPTH=2`), and
  host-tier loads completed early in the step (`TPU_PP_EARLY_LOAD_COMPLETION=1`, `TPU_RAIDEN_SCHEDULER_COMPLETION=1`).
- **MTP draft KV written during prefill under pipeline parallelism** (`TPU_PP_MTP_PREFILL_KV=1`): only the last
  stage builds the drafter, and it runs only the draft layer's KV-only pass (`TPU_PP_MTP_PASS1_ONLY`, on by default).
- **One-core W4A8 MoE prefill kernel** for the TP1 buckets (`FUSED_MOE_PREFILL_NVFP4_ONE_CORE=1`), with the routed
  experts requantized to FP4 at load (`MOE_REQUANTIZE_WEIGHT_DTYPE=fp4`).
- **Lazy host-tier KV offload**: KV blocks are copied to the host-memory tier on their way out of HBM rather than as
  they are computed (`"lazy_offload": true`, `"lazy_window_blocks": 4524` in the connector config), with the
  incremental window scan (`TPU_OFFLOAD_LAZY_INCREMENTAL_SCAN=1`). The connector's docstring
  (`src/vllm_torchtpu/offload/raiden_connector.py`) describes the mechanism.
- **A bigger HBM KV pool**: `--kv-cache-memory-bytes 36000000000`.
- **Prefix-aware scheduling**: `--scheduler-cls vllm_torchtpu.core.prefix_aware_scheduler.PrefixAwareScheduler`, which
  also ranks waiting requests by their host-tier hits (`TPU_PREFIX_AWARE_RANK_WITH_TIER=1`).
- **The crash fix**: the commit "Lazy offload: keep the incremental-scan period finite after an allocation lull".
  Without it, a long run of steps that allocate no KV blocks can end the engine with a `ValueError`.
- **Host-order DMA** (current server, `TPU_OFFLOAD_HOST_ORDER_DMA=1`): local host-tier loads run in host-block order
  and stores in device-block order, so a run of blocks that is consecutive on both host and device moves as one copy.
  Contiguous allocation (`TPU_OFFLOAD_CONTIGUOUS_ALLOC_SCAN_FACTOR`) is on this branch but off (1, the default).

## Where the commits come from

Every commit keeps its author. Pull requests the stack's commits come from or port:

| Commits on this branch | Source |
|---|---|
| The two base commits (W4A8/NVFP4 baseline and its kernel, collective and scheduler changes) | Open PRs [#4081](https://github.com/vllm-project/vllm-torchtpu/pull/4081) and [#4184](https://github.com/vllm-project/vllm-torchtpu/pull/4184), same commits |
| Pipeline stages with tensor parallelism and KV offload, float8 `fresh_buffer`, MTP prefill KV under pipeline parallelism (author pritha90) | Open PR [#3557](https://github.com/vllm-project/vllm-torchtpu/pull/3557), cherry-picked |
| ShortPromptsFirstScheduler: synchronous bookkeeping without async scheduling | pritha90's commit [414c15890f](https://github.com/vllm-project/vllm-torchtpu/commit/414c15890fe68d04ad9203da82f6e3dadcc01de4) in open PR [#3557](https://github.com/vllm-project/vllm-torchtpu/pull/3557) (the same change for PrefixAwareScheduler), adapted; the commit carries a `Co-authored-by: pritha90` trailer |
| SEQ_ALONG_LANE indexer pages from a pipeline prefill; stage-grouped pool tags; the pipeline producer's indexer cache; bounded host staging | Earlier versions of open PRs [#4243](https://github.com/vllm-project/vllm-torchtpu/pull/4243), [#4245](https://github.com/vllm-project/vllm-torchtpu/pull/4245), [#4255](https://github.com/vllm-project/vllm-torchtpu/pull/4255), [#4265](https://github.com/vllm-project/vllm-torchtpu/pull/4265) (the PRs have later review fixes). The first three include code from Harut's commit [559eae7a5c](https://github.com/vllm-project/vllm-torchtpu/commit/559eae7a5c052c7f2170d7c73618c17058cd31b6) on the public branch `harut/glm-dcp-pd-dcp-sal`; those commits carry a `Co-authored-by: Harut` trailer |
| Sparse MLA `TPU_MLA_SPARSE_SPLIT_Q` on the non-DCP path | Port of merged PR [#2524](https://github.com/vllm-project/vllm-torchtpu/pull/2524) |
| StreamIndex scores without the in-kernel causal mask | Port of the shared-indexer part of merged PR [#2377](https://github.com/vllm-project/vllm-torchtpu/pull/2377) |
| StreamIndex pass schedule in O(segments + steps) | Port of merged PR [#2290](https://github.com/vllm-project/vllm-torchtpu/pull/2290) |
| Host block tables kept alive until their async upload completes | Port of merged PR [#2250](https://github.com/vllm-project/vllm-torchtpu/pull/2250) |
| Raiden addresses and the tier tail flag out of the compile key | Extends merged PR [#3052](https://github.com/vllm-project/vllm-torchtpu/pull/3052) and carries its test |
| PP chunk scheduler: count skipped requests | Follows merged PR [#2341](https://github.com/vllm-project/vllm-torchtpu/pull/2341) |
| Finished Raiden offload loads completed on the scheduler | Carries the completion poll of open PR [#3083](https://github.com/vllm-project/vllm-torchtpu/pull/3083) |
| Host-order DMA: local loads in host-block order, stores in device-block order (`TPU_OFFLOAD_HOST_ORDER_DMA`, default off) | Port of open PR [#4226](https://github.com/vllm-project/vllm-torchtpu/pull/4226) (DRZDONG), also in dongruizi's commit [40797badfb](https://github.com/vllm-project/vllm-torchtpu/commit/40797badfb9d45c9ec71723a5993928f31fb640c) on the public branch `dongruizi/mm31-20261201-structure-new`. Here it is an env flag instead of a host-store tuning key, and it has no staged-load ordering (this branch has no staged loads). The commit carries a `Co-authored-by: dongruizi` trailer |
| Contiguous allocation: fresh blocks handed out as runs of consecutive ids (`TPU_OFFLOAD_CONTIGUOUS_ALLOC_SCAN_FACTOR`, default 1 = off), and load copy-run counters | The allocator is a port of open PR [#4227](https://github.com/vllm-project/vllm-torchtpu/pull/4227) (DRZDONG), also in dongruizi's commits [06cdb5969e](https://github.com/vllm-project/vllm-torchtpu/commit/06cdb5969e3421e093aa5002dc7c2fa5cbaebf0b) (public branch `hhb/offload-host-tier`) and [40797badfb](https://github.com/vllm-project/vllm-torchtpu/commit/40797badfb9d45c9ec71723a5993928f31fb640c). The env flag, the lazy offload window as the scan cap, and the copy-run counters are first published here. #4227's later commit [5b8bc0095b](https://github.com/vllm-project/vllm-torchtpu/commit/5b8bc0095bfa08c6ff6d878874b4f79aa9f35a5d) ("oldest_runs skips a cached block over the budget") is not in this copy. The commit carries a `Co-authored-by: dongruizi` trailer |
| All other commits | First published on this branch |

## Hardware

- One TPU v7x host with a 2x2x1 topology: 4 chips, 8 TPU devices (`TORCH_TPU_TOPOLOGY=2,2,1,2`).
- Host memory: the host KV tier of the current host-order DMA server reserves `cpu_bytes_to_use` = 728533827584 bytes
  (678.5 GiB; 633507676160 bytes in the stack's server below), so the host needs more RAM than that. The serving
  container had 900Gi of memory and 180 CPUs.

## Software

- This branch, installed as described in `README.md`, with the torch, torch-tpu, jax, libtpu and vLLM versions pinned
  in `pyproject.toml`.
- The `zai-org/GLM-5.2-FP8` checkpoint in a local directory.

## The stack's server (PP8 x TP1)

The server uses vLLM's multiprocessing executor on the one host (no Ray). Placeholders: `MODEL_DIR` is the checkpoint
directory; `HOST_ADDR` is this host's address (the host-tier store runs on the same host); `PROFILE_DIR` is where
profiles go. The run's compile-cache directories, log directories and job
names are left out. The profiling settings (`--profiler-config.*`, `USE_PHASED_PROFILER`, `PYTHON_TRACER_LEVEL`)
were part of the run and are listed as they were.

Environment:

```bash
export FUSED_MOE_DECODE_KERNEL=0
export FUSED_MOE_DECODE_KERNEL_MAX_TOKENS=128
export FUSED_MOE_PREFILL_KERNEL=1
export FUSED_MOE_PREFILL_KERNEL_V2=1
export FUSED_MOE_PREFILL_NVFP4_ACT_MODE=w4a8
export FUSED_MOE_PREFILL_NVFP4_KERNEL=1
export FUSED_MOE_PREFILL_NVFP4_ONE_CORE=1
export JAX_PLATFORMS=tpu,cpu
export LIBTPU_INIT_ARGS='--xla_tpu_enable_diagnostic_coordinator=false --xla_tpu_sparse_core_reduce_scatter_offload_min_size_in_bytes=1048576 --xla_tpu_msa_sort_order_overrides=overrides{hlo_position_matcher{instruction_regex:".*parameter.*",size_gte:16121856,size_lte:16121856},override_options{assign_first:true}} --xla_tpu_preferred_prefetch_overrides=overrides{hlo_operand_filter{size_gte:16121856,size_lte:16121856,operand_number:1},override_options{prefetch_eagerness:0.5}},overrides{hlo_operand_filter{size_gte:6291456,size_lte:6291456,operand_number:3},override_options{prefetch_eagerness:0.5}},overrides{hlo_operand_filter{instruction_name_regex:"multiply_reduce_fusion.*",size_gte:196608,size_lte:196608,operand_number:1},override_options{prefetch_eagerness:0.5}},overrides{hlo_operand_filter{instruction_name_regex:"fusion.*x_ref",size_gte:12288,size_lte:12288,operand_number:3},override_options{prefetch_eagerness:0.5}},overrides{hlo_operand_filter{instruction_regex:".*=.f32.4,256.*",size_gte:3145728,size_lte:3145728,operand_number:1},override_options{prefetch_eagerness:0.5}} --xla_tpu_enable_diagnostic_coordinator=false --xla_tpu_enable_sparse_core_hierarchical_all_reduce=true --xla_tpu_sparse_core_all_reduce_offload_min_size_in_bytes=2097152 --xla_tpu_enable_offloading_copy_to_sparsecore=false --xla_tpu_enable_diagnostic_coordinator=false'
export MOE_REQUANTIZE_BLOCK_SIZE=512
export MOE_REQUANTIZE_WEIGHT_DTYPE=fp4
export ONEHOT_MOE_PERMUTE_THRESHOLD=2048
export PJRT_DEVICE=TPU
export PYTHON_TRACER_LEVEL=0
export RAY_memory_monitor_refresh_ms=0
export TORCHINDUCTOR_AUTOGRAD_CACHE=0
export TORCHINDUCTOR_FX_GRAPH_CACHE=1
export TORCH_TPU_TOPOLOGY=2,2,1,2
export TPU_AOT_SKIP_GUARD_CHECK=1
export TPU_DCP_INDEXER_A2A_MERGE=1
export TPU_DCP_INDEXER_A2A_MIN_TOKENS=64
export TPU_DCP_INDEXER_BITMASK_A2A=1
export TPU_DCP_INDEXER_HIST_MERGE=0
export TPU_DCP_INDEXER_SMALL_AG=1
export TPU_DCP_LSE_MERGE_A2A=1
export TPU_DCP_LSE_MERGE_A2A_MAX_TOKENS=32
export TPU_DCP_LSE_MERGE_A2A_PACK=1
export TPU_DCP_LSE_MERGE_A2A_REAL_ROWS=1
export TPU_DCP_MERGE_CHUNKED=8
export TPU_DCP_MERGE_CHUNKED_LSE_AG=1
export TPU_DCP_MERGE_CHUNKED_LSE_AG_MAX_TOKENS=2048
export TPU_DCP_MERGE_CHUNKED_MIN_TOKENS=1024
export TPU_DCP_MERGE_CHUNKED_SMALL=2
export TPU_DCP_MERGE_LSE_ROW_PAIRS=1
export TPU_DCP_MERGE_LSE_RS=1
export TPU_DCP_MERGE_LSE_RS_MAX_TOKENS=2048
export TPU_DCP_MERGE_RS_BF16=1
export TPU_DCP_MERGE_VSPACE_FUSED=1
export TPU_DCP_MERGE_WEIGHTED_HM=1
export TPU_DCP_MERGE_WEIGHTED_HM_MIN_TOKENS=2048
export TPU_DCP_MLA_FUSED_PREP=1
export TPU_DCP_MLA_MASK_IN_KERNEL=1
export TPU_DCP_MLA_MERGE_PIECES=2
export TPU_DCP_MLA_MERGE_PIECES_MIN_TOKENS=2048
export TPU_DCP_MLA_MIXED_BODY=1
export TPU_DCP_MLA_MIXED_FUSED_PREP=1
export TPU_DCP_MLA_MIXED_KERNEL_V2=1
export TPU_DCP_MLA_MIXED_LIVE=1
export TPU_DCP_MLA_MIXED_LIVE_WIDTHS=128,192,256,384
export TPU_DCP_MLA_MIXED_MASK_IN_KERNEL=1
export TPU_DCP_MLA_SEND_GROUP_ROWS=8
export TPU_DCP_MLA_SEND_LAYOUT=1
export TPU_DCP_MLA_SEND_LAYOUT_MIN_TOKENS=0
export TPU_DCP_MLA_SEND_LAYOUT_UNPACK=1
export TPU_DCP_MLA_SEND_SMALL_A2A=1
export TPU_DCP_MLA_SEND_SMALL_A2A_MAX_TOKENS=8
export TPU_DCP_MLA_SMALL_CHUNK_BATCH=4
export TPU_DCP_MLA_SMALL_CHUNK_TOKENS=32
export TPU_DCP_MLA_TOPK_CAP=512
export TPU_DCP_MLA_TOPK_CAP_CHUNK=512
export TPU_DCP_MLA_UV_BEFORE_MERGE=1
export TPU_DCP_MLA_UV_BEFORE_MERGE_MIN_TOKENS=1024
export TPU_DCP_RANK_OPERAND=1
export TPU_DCP_RS_OUT_PRECISION=1
export TPU_DEFER_STEP=1
export TPU_ENGINE_STEP_TIMING_LOG_INTERVAL=10
export TPU_FOREACH_MUTATION_EPILOGUE=1
export TPU_FP8_LINEAR_PALLAS=1
export TPU_FP8_LINEAR_PALLAS_SITES=q_b_proj,self_attn.o_proj,mlp.gate_up_proj
export TPU_FP8_SKINNY_HBM_PIN_SITES=self_attn.o_proj,q_b_proj
export TPU_FP8_SKINNY_SCALE_DMA=1
export TPU_FUSED_ADD_RMSNORM=1
export TPU_FUSED_ADD_RMSNORM_QUANT=1
export TPU_FUSED_ADD_RMSNORM_QUANT_MOE=1
export TPU_FUSED_ADD_RMSNORM_SLICES=2
export TPU_FUSED_OPROJ_AR=1
export TPU_H2D_REUSE_STEADY=1
export TPU_HOST_MEMORY_LOG_S=60
export TPU_IDX_TOPK_SCHED_GROUPS=0
export TPU_INDEXER_K_WRITE_COMPACT=1
export TPU_INDEXER_QB_OVERLAP=1
export TPU_INDEXER_QPREP_FUSED=1
export TPU_INDEXER_ROPE_NEOX_PERMUTE=1
export TPU_INDEXER_TOPK_SHARED_READ=1
export TPU_KV_PIN_SHM=1
export TPU_KV_RESHARD_TRANSPORT=raiden
export TPU_KV_SHM_POOL_GB=8
export TPU_KV_TRANSFER_PORT=9100
export TPU_LM_HEAD_HBM=drafter
export TPU_LSE_RS_NATIVE_FP8_WEIGHT=1
export TPU_MLA_ABSORB_Q_FROM_HEAD=1
export TPU_MLA_DECODE_BODY_LEVERS=1
export TPU_MLA_DECODE_PROLOGUE=1
export TPU_MLA_DECODE_ROW_WIDTHS=128,256,384
export TPU_MLA_FUSED_SMALL_A2A=1
export TPU_MLA_FUSED_SMALL_A2A_BUCKETS=4=kv@16
export TPU_MLA_FUSED_SMALL_A2A_MERGE=1
export TPU_MLA_FUSED_SMALL_A2A_MERGE_MAX_TOKENS=4
export TPU_MLA_KV_WRITE_IN_GATHER=1
export TPU_MLA_ROPE_NEOX_PERMUTE=1
export TPU_MLA_SPARSE_SPLIT_Q=1
export TPU_MLA_TC_KV_WRITER=1
export TPU_MOE_EP_TP_SIZE=4
export TPU_MOE_FUSED_EP_ASYNC_ROW_GATHER=0
export TPU_MOE_GMM_ONE_STREAM=1
export TPU_MOE_ONEHOT_SORTFREE=1
export TPU_MOE_PREFILL_COMBINE_SCATTER=1
export TPU_MOE_PREFILL_GATHER_ONCE=1
export TPU_MOE_PREFILL_ROTATED_COLLECTIVES=1
export TPU_MOE_ROUTER_TOPK_BIAS=1
export TPU_MOE_SC_COMBINE_TILED=1
export TPU_MOE_SC_COMBINE_V5=1
export TPU_MOE_SC_COMBINE_V6=1
export TPU_MOE_SKIP_PADDED_TOKENS=1
export TPU_MOE_TP_DECODE_FAST=1
export TPU_MOE_TP_DECODE_HBM_OPERANDS=all
export TPU_MOE_TP_DECODE_SHARED_META=1
export TPU_MOE_TP_DECODE_SPLIT_META=1
export TPU_MTP_DCP_MERGE_SIZED=1
export TPU_MTP_DCP_MERGE_SMALL_A2A=1
export TPU_MTP_DCP_MERGE_SMALL_A2A_MAX_TOKENS=8
export TPU_MTP_EH_PROJ_TP=1
export TPU_MTP_ONEHOT_AR=1
export TPU_MTP_PREFILL_KV_ONLY_MIN_TOKENS=1024
export TPU_MTP_TOPK_INPLACE=1
export TPU_OFFLOAD_KEEP_EAGLE_TAIL=1
export TPU_OFFLOAD_LAZY_INCREMENTAL_SCAN=1
export TPU_OFFLOAD_REFRESH_RESIDENT_ON_STORE=1
export TPU_OFFLOAD_TIER_COUNTERS_INTERVAL_S=1
export TPU_P2P_WAIT_PULL_TIMEOUT=600
export TPU_PARALLEL_PRECOMPILE=1
export TPU_PP_DYNAMIC_CHUNKS=0
export TPU_PP_EARLY_LOAD_COMPLETION=1
export TPU_PP_HANDOFF=buffered
export TPU_PP_HANDOFF_DEPTH=2
export TPU_PP_MTP_PREFILL_KV=1
export TPU_PRECOMPILE_BIGGEST_FIRST=1
export TPU_PRECOMPILE_PEER_REPLAY=0
export TPU_PRECOMPILE_SPEC_MIXED=1
export TPU_PRECOMPILE_TRACE_FIRST=0
export TPU_PREFILL_FUSED_OPROJ_RS=1
export TPU_PREFILL_FUSED_OPROJ_RS_FAST=1
export TPU_PREFILL_FUSED_OPROJ_RS_MIN_ROWS=512
export TPU_PREFILL_FUSED_QB_ABSORB=1
export TPU_PREFILL_FUSED_QB_ABSORB_FLAT_Q=1
export TPU_PREFILL_GATHER_WINDOW_CACHE=1
export TPU_PREFILL_LATENT_GATHER_FP8=1
export TPU_PREFILL_LATENT_NORMS_LOCAL=1
export TPU_PREFILL_ROTATED_COLLECTIVES=1
export TPU_PREFILL_ROTATED_RS_FAST=1
export TPU_PREFILL_SEQ_PARALLEL_MIN_TOKENS=512
export TPU_PREFIX_AWARE_HOLD_SHARED_PREFIX=1
export TPU_PREFIX_AWARE_LONG_TOKENS=8192
export TPU_PREFIX_AWARE_MAX_LONG_RUNNING=1
export TPU_PREFIX_AWARE_MAX_WAIT_S=0
export TPU_PREFIX_AWARE_RANK_WITH_TIER=1
export TPU_PREFIX_AWARE_SHORT_PROMPTS=first
export TPU_PREFIX_AWARE_SHORT_TOKENS=2048
export TPU_PREFIX_AWARE_STEP_FILL=1
export TPU_PREFIX_AWARE_TIER_WARMTH=0
export TPU_PREMAPPED_BUFFER_SIZE=6979321856
export TPU_PREMAPPED_BUFFER_TRANSFER_THRESHOLD_BYTES=6979321856
export TPU_RAIDEN_DST_SHARDS=8
export TPU_RAIDEN_GLM_ADMISSION=1
export TPU_RAIDEN_GLM_DCP_IDENTITY=1
export TPU_RAIDEN_POOL_STAGING_LEASES=1
export TPU_RAIDEN_POOL_TAGS_PER_LAYER=0
export TPU_RAIDEN_RESHARD_IMPL=store
export TPU_RAIDEN_RESHARD_PORT_BASE=27000
export TPU_RAIDEN_SCHEDULER_COMPLETION=1
export TPU_RAIDEN_STAGE3_REGISTRATION_WAIT_S=120
export TPU_RAIDEN_STORE_DISPATCH_PORT_BASE=27100
export TPU_RAIDEN_TRANSFER_PARALLELISM=8
export TPU_ROPE_CACHE_ROW_MAJOR=1
export TPU_ROPE_CACHE_TRUNCATE=1
export TPU_SAMPLER_FAST_TOP_P=1
export TPU_SAMPLER_FUSED_CHAIN=1
export TPU_SAMPLER_GRAPH_RNG=1
export TPU_SAMPLER_VERIFY_TRIM=1
export TPU_SAMPLER_VOCAB_PARALLEL=1
export TPU_SC_TOPK_COOP_MERGE=1
export TPU_SC_TOPK_COOP_V2=1
export TPU_SC_TOPK_COST_BYTES=0
export TPU_SC_TOPK_DCP_MERGE_FLAT=1
export TPU_SC_TOPK_ONE_SUBCORE_CAPACITY=65536
export TPU_SC_TOPK_RUNTIME_P=1
export TPU_SC_TOPK_SPREAD_PICK=1
export TPU_SIDE_CHANNEL_PORT=9600
export TPU_SMALL_ALL_REDUCE=0
export TPU_SMALL_ALL_REDUCE_DRAFT=1
export TPU_SMALL_ALL_REDUCE_MAX_ROWS=32
export TPU_SMALL_ALL_REDUCE_VALID_ROWS=1
export TPU_SMALL_COLL_HBM_OPERAND=1
export TPU_SPARSE_MLA_CHUNK_TOKENS=256
export TPU_SPARSE_MLA_GATHER_PACKED_ROPE=1
export TPU_SPARSE_MLA_LIVE_GATHER=0
export TPU_SPARSE_MLA_NOPE_LAYOUT=sparsecore
export TPU_SPARSE_MLA_PACKED_ROPE=1
export TPU_SPARSE_MLA_ROPE_LAYOUT=sparsecore
export TPU_STAGE_TIMING_LOG_INTERVAL=10
export TPU_STAGE_TIMING_ONLY_WITH_CONSUMER=1
export TPU_STDERR_LOG_LEVEL=0
export TPU_STREAMIDX_CHUNK_TOKENS=256
export TPU_STREAMIDX_DECODE_PACK=1
export TPU_STREAMIDX_MIXED_KV_PAGES=8
export TPU_STREAMIDX_SHARED_META=1
export TPU_STREAMIDX_SKIP_EMPTY_DECODE=1
export TPU_STREAMIDX_SKIP_EMPTY_DECODE_CHUNKED=1
export TPU_STREAMIDX_SMALL_BUCKET_BQ=4
export TPU_STREAMIDX_SMALL_BUCKET_TOKENS=256
export TPU_TOKEN_BUCKET_EXTRA=4,8
export TPU_TOKEN_PADDING_SKIP_UNCHANGED=1
export TPU_TP_HIERARCHICAL_ALL_REDUCE_MIN_TOKENS=0
export TPU_USE_RAIDEN_KV_CACHE_MANAGER=1
export TPU_VOCAB_EMBED_I32_BOUNDS=1
export TPU_WORKER_CPU_PIN=1
export USE_MOE_FUSED_EP_KERNEL=0
export USE_MOE_SPARSE_CORE=1
export USE_MOE_TP_DECODE_KERNEL=1
export USE_MOE_TP_DECODE_NVFP4_KERNEL=1
export USE_PHASED_PROFILER=1
export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1
export VLLM_DCP_Q_REPLICATE=1
export VLLM_ENGINE_READY_TIMEOUT_S=10800
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1800
export VLLM_LOGGING_LEVEL=INFO
export VLLM_TARGET_DEVICE=tpu
export VLLM_TPU_BLOCK_HASH_REUSE_PROMPTS=128
export VLLM_TPU_DETOK_PRIME_TOKENS=32
export VLLM_TPU_DETOK_SUFFIX_PRIME=1
export VLLM_TPU_DISABLE_EAGLE_BLOCK_DROP=1
export VLLM_TPU_FAST_TOKEN_SUBSTITUTION=1
export VLLM_TPU_FOLLOW_SHARED_PREFIX=0
export VLLM_TPU_FUSED_DRAFT_LOOP=1
export VLLM_TPU_GC_AT_WAITS=1
export VLLM_TPU_INDEXER_KV_CACHE_MODE=sal
export VLLM_TPU_MOE_REQUANT_MTP=0
export VLLM_TPU_MTP_FUSED_INDEXSHARE=1
export VLLM_TPU_OFFLOAD_STORE_PARTIAL_BLOCKS=0
export VLLM_TPU_PROMPT_TOKEN_ARRAY=1
export VLLM_TPU_SEGMENT_TOKENIZE=1
export VLLM_TPU_SEGMENT_TOKENIZE_PREFIX_PROMPTS=64
export VLLM_TPU_SEGMENT_TOKENIZE_SHARED_DIR=/dev/shm/vllm-tpu-pieces
export VLLM_TPU_SEND_NEW_PROMPT_IDS=64
export VLLM_TPU_SKIP_TOKENIZER_ID_RANGE_CHECK=1
export VLLM_USE_AOT_COMPILE=0
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export XCLIMB_RAIDEN_STAGE3_GLM_REGISTER_AHEAD=1
```

Server:

```bash
vllm serve "$MODEL_DIR" \
  --served-model-name zai-org/GLM-5.2-FP8 \
  --kv-cache-dtype fp8 \
  --max-model-len 1048576 \
  --enable-prompt-tokens-details \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm45 \
  --seed 42 \
  --host 0.0.0.0 \
  --port 8000 \
  --tensor-parallel-size 1 \
  --pipeline-parallel-size 8 \
  --no-async-scheduling \
  --max-num-batched-tokens 4096 \
  --max-num-seqs 16 \
  --gpu-memory-utilization 0.90 \
  --enable-prefix-caching \
  --prefix-match-unit 256 \
  --block-size 256 \
  --safetensors-load-strategy prefetch \
  --api-server-count 4 \
  --kv-cache-memory-bytes 36000000000 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":1}' \
  --compilation-config '{"compile_sizes":[512,1024,2048,4096]}' \
  --kv-transfer-config '{"kv_connector":"TPUMultiConnector","kv_connector_extra_config":{"connectors":[{"kv_connector":"TPURaidenOffloadingConnector","kv_connector_extra_config":{"cpu_bytes_to_use":633507676160,"lazy_offload":true,"lazy_window_blocks":4524,"raiden_controller_port":27800,"store_server_ip":"'"${HOST_ADDR}"'"},"kv_connector_module_path":"vllm_torchtpu.offload.raiden_connector","kv_role":"kv_both"}]},"kv_connector_module_path":"vllm_torchtpu.distributed.kv_transfer.tpu_multi_connector","kv_load_failure_policy":"recompute","kv_role":"kv_producer"}' \
  --long-prefill-token-threshold 2048 \
  --scheduler-cls vllm_torchtpu.core.prefix_aware_scheduler.PrefixAwareScheduler \
  --profiler-config.profiler=torch \
  --profiler-config.torch_profiler_dir="$PROFILE_DIR" \
  --profiler-config.ignore_frontend=true \
  --profiler-config.max_iterations=30
```

### Host-order DMA (the current server)

The current server runs commit `9f3bbcd56870fec58114cf2788af8f03e999a3f0` (this branch's tip differs from it only in
the test lines listed at the top) with two changes to the stack's server above. Nothing else changes.

1. These two lines are added to the environment:

   ```bash
   export TPU_OFFLOAD_CONTIGUOUS_ALLOC_SCAN_FACTOR=1
   export TPU_OFFLOAD_HOST_ORDER_DMA=1
   ```

   `TPU_OFFLOAD_CONTIGUOUS_ALLOC_SCAN_FACTOR=1` is the default and keeps contiguous allocation off; the line records the
   value the server ran with.
2. The host KV tier is larger: in `--kv-transfer-config`, `"cpu_bytes_to_use":728533827584` (678.5 GiB) replaces
   `"cpu_bytes_to_use":633507676160`. The host needs more RAM than that; the serving container had 900Gi.

The baseline below uses neither change.

## The baseline's server (TP8 x DCP8, no pipeline stages)

The baseline served the same model on the same hardware without pipeline stages: tensor parallelism 8 with decode
context parallelism 8 and expert parallelism, async scheduling, the same prefix-aware scheduler, and a lazy host tier
with a 1024-block window. It ran vLLM's Ray executor on the same host, after
`ray start --head --port=6379 --resources='{"TPU": 8}'`.

Its code: this branch's history up to the commit "PP chunk scheduler: count skipped requests, not ones still loading
remote KV", plus the commits "TPU worker: log each device's HBM after warm-up" and "Engine core: log host time per
step, aggregated per interval" (both also on this branch), plus one StreamIndex fix for DCP runs ("fix the chunked
pipeline's scheduling group ids per DCP indexer") that is not on this branch.

Environment: the stack's environment above, then these changes:

```bash
export LIBTPU_INIT_ARGS='--xla_tpu_enable_diagnostic_coordinator=false --xla_tpu_sparse_core_reduce_scatter_offload_min_size_in_bytes=1048576 --xla_tpu_msa_sort_order_overrides=overrides{hlo_position_matcher{instruction_regex:".*parameter.*",size_gte:16121856,size_lte:16121856},override_options{assign_first:true}} --xla_tpu_preferred_prefetch_overrides=overrides{hlo_operand_filter{size_gte:16121856,size_lte:16121856,operand_number:1},override_options{prefetch_eagerness:0.5}},overrides{hlo_operand_filter{size_gte:6291456,size_lte:6291456,operand_number:3},override_options{prefetch_eagerness:0.5}},overrides{hlo_operand_filter{instruction_name_regex:"multiply_reduce_fusion.*",size_gte:196608,size_lte:196608,operand_number:1},override_options{prefetch_eagerness:0.5}},overrides{hlo_operand_filter{instruction_name_regex:"fusion.*x_ref",size_gte:12288,size_lte:12288,operand_number:3},override_options{prefetch_eagerness:0.5}},overrides{hlo_operand_filter{instruction_regex:".*=.f32.4,256.*",size_gte:3145728,size_lte:3145728,operand_number:1},override_options{prefetch_eagerness:0.5}} --xla_tpu_enable_diagnostic_coordinator=false --xla_tpu_enable_sparse_core_hierarchical_all_reduce=true --xla_tpu_sparse_core_all_reduce_offload_min_size_in_bytes=2097152 --xla_tpu_enable_offloading_copy_to_sparsecore=false'
export RAY_ADDRESS=127.0.0.1:6379
export RAY_DEDUP_LOGS=0
export RAY_EXPERIMENTAL_NOSET_TPU_VISIBLE_CHIPS=1
export TPU_EVICT_WEIGHTS_PAGE_CACHE=0
export TPU_MULTIHOST_BACKEND=ray
export TPU_PRECOMPILE_PEER_REPLAY=1
export TPU_PREFILL_SEQ_PARALLEL=1
export TPU_PROCESS_ADDRESSES="${HOST_ADDR}:8476"
export TPU_PROCESS_PORT=8476
export TPU_SMALL_ALL_REDUCE=1
export TPU_STREAMIDX_MIXED_KV_PAGES=4
export TPU_STREAMIDX_SMALL_BUCKET_TOKENS=64
export VLLM_TPU_FOLLOW_SHARED_PREFIX=1
export VLLM_USE_RAY_V2_EXECUTOR_BACKEND=1
unset FUSED_MOE_PREFILL_NVFP4_ONE_CORE
unset TPU_OFFLOAD_LAZY_INCREMENTAL_SCAN
unset TPU_OFFLOAD_TIER_COUNTERS_INTERVAL_S
unset TPU_PP_DYNAMIC_CHUNKS
unset TPU_PP_EARLY_LOAD_COMPLETION
unset TPU_PP_HANDOFF
unset TPU_PP_HANDOFF_DEPTH
unset TPU_PP_MTP_PREFILL_KV
unset TPU_RAIDEN_SCHEDULER_COMPLETION
unset TPU_SC_TOPK_RUNTIME_P
unset VLLM_TPU_DETOK_PRIME_TOKENS
```

Server:

```bash
vllm serve "$MODEL_DIR" \
  --served-model-name zai-org/GLM-5.2-FP8 \
  --kv-cache-dtype fp8 \
  --max-model-len 1048576 \
  --enable-prompt-tokens-details \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm45 \
  --seed 42 \
  --host 0.0.0.0 \
  --port 8000 \
  --tensor-parallel-size 8 \
  --decode-context-parallel-size 8 \
  --cp-kv-cache-interleave-size 4 \
  --async-scheduling \
  --max-num-batched-tokens 4096 \
  --max-num-seqs 16 \
  --gpu-memory-utilization 0.9 \
  --enable-prefix-caching \
  --prefix-match-unit 256 \
  --scheduler-cls vllm_torchtpu.core.prefix_aware_scheduler.PrefixAwareScheduler \
  --block-size 256 \
  --enable-expert-parallel \
  --enable-ep-weight-filter \
  --safetensors-load-strategy prefetch \
  --api-server-count 4 \
  --kv-cache-memory-bytes 36000000000 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":1}' \
  --compilation-config '{"compile_sizes":[512,1024,2048,4096]}' \
  --kv-transfer-config '{"kv_connector":"TPURaidenOffloadingConnector","kv_connector_extra_config":{"cpu_bytes_to_use":633507676160,"lazy_offload":true,"lazy_window_blocks":1024,"raiden_controller_port":27800,"store_server_ip":"'"${HOST_ADDR}"'"},"kv_connector_module_path":"vllm_torchtpu.offload.raiden_connector","kv_load_failure_policy":"recompute","kv_role":"kv_both"}' \
  --long-prefill-token-threshold 2048 \
  --profiler-config.profiler=torch \
  --profiler-config.torch_profiler_dir="$PROFILE_DIR" \
  --profiler-config.ignore_frontend=true \
  --profiler-config.max_iterations=30
```

## Benchmark client (the same for both servers)

The client is [aiperf](https://github.com/SemiAnalysisAI/aiperf) 0.12.0, the fork the InferenceX benchmark uses,
at commit `754356e9a39acc6cc6afb242d123bb57c3fb6f75`.

- It replays recorded multi-turn agentic coding sessions from aiperf's `semianalysis_cc_traces_weka_062126` trace
  set (Hugging Face dataset `semianalysisai/cc-traces-weka-062126`). Each turn's prompt is the session's earlier
  context plus the new input, so later turns can reuse cached KV.
- Prefill only: the client sends its requests to a small local proxy on port 18000 that forwards them to the server
  with `max_tokens` (and `max_completion_tokens`, when present) set to 1 and `min_tokens` removed.
- 54 sessions run concurrently for 3,900 seconds. Each session starts at a random point between
  25% and 75% of its recorded turns. Idle gaps between turns follow the recording, capped at
  300 seconds. aiperf runs its warm-up phase first (57 requests in these runs).

Command (the server-metrics URL and the artifact directory are left out; the runs loaded the tokenizer from a local
copy, and `zai-org/GLM-5.2-FP8` is the public equivalent):

```bash
aiperf profile \
  --scenario inferencex-agentx-mvp \
  --url http://127.0.0.1:18000 \
  --endpoint /v1/chat/completions \
  --endpoint-type chat \
  --streaming \
  --model zai-org/GLM-5.2-FP8 \
  --tokenizer zai-org/GLM-5.2-FP8 \
  --concurrency 54 \
  --benchmark-duration 3900 \
  --stats-interval 30 \
  --random-seed 42 \
  --failed-request-threshold 0.10 \
  --trajectory-start-min-ratio 0.25 \
  --trajectory-start-max-ratio 0.75 \
  --trace-idle-gap-cap-seconds 300 \
  --use-server-token-count \
  --no-gpu-telemetry \
  --tokenizer-trust-remote-code \
  --max-context-length 1048576 \
  --num-dataset-entries 393 \
  --slice-duration 1.0 \
  --public-dataset semianalysis_cc_traces_weka_062126
```
