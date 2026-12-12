# Environment Variables Reference

All environment variables read by `vllm-torchtpu` are declared and validated in [`src/vllm_torchtpu/envs.py`](https://github.com/vllm-project/vllm-torchtpu/blob/main/src/vllm_torchtpu/envs.py) (enforced in CI by `tools/check_env_reads.py`). Boolean variables accept `"1"`, `"true"`, `"yes"`, `"on"` or `"0"`, `"false"`, `"no"`, `"off"` (case-insensitive); invalid values raise a `ValueError` at startup.

At startup, `vllm-torchtpu` reports set environment variables that neither vLLM nor this package reads, and suggests the closest name for a likely typo. `--fail-on-environ-validation` turns the report into an error.

---

## 1. Platform, Runtime & Compilation Cache

| Variable | Default | Description |
| :--- | :--- | :--- |
| `VLLM_XLA_CACHE_PATH` | `~/.cache/vllm/xla_cache` | Directory path (or `gs://` URI) for persistent XLA/PJRT compilation cache artifacts. See [Compilation Cache](../user_guide/compilation_cache.md). |
| `TORCH_TPU_TIER2_COMPILATION_CACHE` | `""` (`"default"` when `world_size > 1`; `"tpu_tier2_cache"` when Tier-3 is set) | Shared-memory (`/dev/shm`) PJRT executable cache name across ranks on a host, or `"disabled"` to turn off both Tier-2 and Tier-3. Disabled by default when `world_size == 1` and `TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT` is unset. See [Compilation Cache](../user_guide/compilation_cache.md). |
| `TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT` | `""` | Persistent on-disk directory for native C++ PJRT compiled executables (`.bin`), requiring Tier-2 to stay enabled. See [Compilation Cache](../user_guide/compilation_cache.md). |
| `VLLM_XLA_CHECK_RECOMPILATION` | `False` | Logs or raises when an unexpected XLA graph recompilation occurs after warmup. |
| `TPU_PARALLEL_PRECOMPILE` | `False` | Enables parallel compilation during model warmup. |
| `TPU_PRECOMPILE_PEER_REPLAY` | `False` | With `TPU_PARALLEL_PRECOMPILE`, each compile range is compiled by one rank of the host and replayed by the others from vLLM's compile cache. Requires the compile cache: startup fails with `VLLM_DISABLE_COMPILE_CACHE=1` (point `VLLM_CACHE_ROOT` at a temporary directory for a cold start with nothing kept across runs). A rank waits up to `TPU_PRECOMPILE_PEER_WAIT_S` for a range's owner to save it. An owner that compiles a range but cannot save it (a failed save, nothing serializable) leaves a `<key>.failed` marker in its compile cache dir, and the waiting ranks then compile the range at once, so the wait only runs out for an owner that died. Markers from an earlier run are ignored. A graph with a rooted or point-to-point collective, or a process group that neither `parallel_state` nor `c10d` resolves, gets fingerprint `None`, so every rank compiles it and logs one `Could not fingerprint graph` warning. |
| `TPU_PRECOMPILE_PEER_WAIT_S` | `600` | With `TPU_PRECOMPILE_PEER_REPLAY`, seconds a rank waits for a range's owner to save it before compiling the range itself (`0`: check once, then compile). Must be finite and `>= 0`. The default leaves room over the biggest Qwen3.5-397B range at DP8 (about 165 s with every rank of the host compiling); raise it if your biggest range compiles in longer, since a waiter that times out compiles concurrently with the owner. |
| `TPU_PRECOMPILE_TRACE_FIRST` | `False` | With `TPU_PARALLEL_PRECOMPILE` and shape-specialized backbone traces, traces every token-bucket group before compiling any bucket, then compiles all buckets across all traces in one pass (incompatible with `VLLM_USE_MEGA_AOT_ARTIFACT=1`). |
| `VLLM_TPU_RELOAD_COMPILED_EXECUTABLE` | `False` | Opt-in workaround releasing and reloading each newly compiled `TpuCompilerAdaptor` executable to free compile-only host DRAM (on 8-chip `tpu7x` `Qwen3.5-397B-A17B-FP8` `PCP=8` Prefill with Tier-2 off: `224.8 -> 210.8 GiB` steady-state `Pss_Anon`, `531 -> 540 s` cold compile; `DP=8` Decode with Tier-2 off: `276.6 -> 262.9 GiB`, `421 -> 425 s`; `TP=2, DP=4, EP=8, MTP=3` with Tier-2 on: `55.2 -> 53.2 GiB`, `627 -> 638 s`). Costs `>= 1 s` `EvictAll` wait plus one reload per new bucket; evicted eager programs reload on next use (possibly a serving step) or recompile if Tier-2/Tier-3 are off, and `VLLM_XLA_CHECK_RECOMPILATION` both resets its watermark and reports those reloads (`read_count=1`) as new graphs. See [Compilation Cache](../user_guide/compilation_cache.md). |
| `TPU_MULTIHOST_BACKEND` | `""` (`mp` default, or `"ray"`) | Selects the multi-host execution backend (`"ray"` uses `RayDistributedExecutorV2`; unset uses native multiprocessing `mp`). See [Multi-Host Serving](../user_guide/multihost.md). |
| `TORCH_TPU_BASE_PORT` | `8070` | Base TCP port for `torch_tpu` worker slice-builder communication. |
| `TORCH_TPU_MP_RENDEZVOUS_PORT` | `None` | Optional explicit TCP port for multi-host `mp` `TCPStore` rendezvous. |
| `TPU_ACCELERATOR_TYPE` | `None` | Explicit accelerator type override (e.g., `"tpu7x"`, `"v6e-8"`) when running offline compilation or CPU tests. `run_eval_flow.sh` also reads the chip from it to pick the perf baselines (`baselines/perf/<chip>/`). |
| `TPU_LIBRARY_PATH` | `None` | `libtpu.so` loaded by the TPU runtime. `import libtpu` sets it to the pip package's own library. A custom path (any other file) takes precedence over an installed `libtpu` package: a fingerprint of that file replaces the package version in the compile and Raiden layout cache keys, and the minimum libtpu version check is skipped. |
| `VLLM_TPU_EXPERIMENTAL_USE_RUST` | `False` | Opt-in. Serves models with the native Rust runtime (`rvllm`) directly behind `vllm serve` (covers both HTTP frontend and engine backend). Off by default until feature parity. Cannot be combined with `VLLM_USE_RUST_FRONTEND`. |
| `VLLM_TPU_EXPERIMENTAL_RVLLM_BINARY` | `""` | The `rvllm` binary to run when `VLLM_TPU_EXPERIMENTAL_USE_RUST` is enabled. Takes the same values as the launcher's `--rvllm-binary`: a binary's path, or a location (`gs://`, `https://` or a directory) holding `rvllm` and its `metadata.json`. When unset, `rvllm` is looked up on `PATH`. |
| `TPU_DSV4_HONOR_CONTINUE_FINAL_MESSAGE` | `False` | Registers TPU tokenizer wrappers for `deepseek_v4` and `deepseek_v41` tokenizer modes so `continue_final_message=True` marks a trailing assistant turn with `wo_eos` to omit the trailing EOS token. Off by default to match stock vLLM; set to `1` for workloads/evals with prefilled assistant turns. |
| `RUNAI_STREAMER_MEMORY_LIMIT` | `None` | Host buffer limit in bytes for each rank's Run:AI streamer (`--load-format runai_streamer` or `runai_streamer_sharded`). `--model-loader-extra-config '{"memory_limit": ...}'` takes precedence on `runai_streamer`. When neither is set and one `vllm serve` process loads more than one TPU rank on a host, those `local_ranks` ranks share 40 GiB: each defaults to `40 GiB / local_ranks`, floored at the largest checkpoint tensor. |

---

## 2. Parallelism, Mesh & Scheduling

| Variable | Default | Description |
| :--- | :--- | :--- |
| `DP_SCHED_ENABLED` | `False` | Enables TPU data-parallel request scheduling optimizations. |
| `TPU_DP_SCHED_CADENCE_PREFILL` | `False` | Opt-in. In `TpuDpScheduler`, admits new prefills only on synchronized cadence steps (`throttle_prefills=False`) within the DP decode-bucket admission cap, and splits the step token budget across up to 4 queued/in-flight prefill requests so all DP ranks start prefills on the same step and backlogs admit multiple prompts per window. |
| `TPU_DP_SCHED_PREFILL_BARRIER` | `False` | Opt-in. In `TpuDpScheduler`, coordinates a step-level DP-wide prefill barrier via `_dp_coordinated_step` so ranks hold local prefill chunks and new admissions (keeping decodes running) until every DP rank has admissible prefill work, no DP rank is decoding, or `TPU_DP_SCHED_PREFILL_BARRIER_MAX_WAIT_STEPS` decode steps elapse. |
| `TPU_DP_SCHED_PREFILL_BARRIER_MAX_WAIT_STEPS` | `64` | Anti-starvation cap (in decode-only hold steps) before `TPU_DP_SCHED_PREFILL_BARRIER` releases a rank with pending prefill while peer DP ranks remain decoding without prefill demand. |
| `TPU_DP_LB_LEAST_PREFILL` | `False` | Opt-in. In `DPLBAsyncMPClient`, routes each incoming request to the DP engine with the fewest client-tracked pending prefill prompt tokens before breaking ties on total active/queued request count and KV cache pressure. |
| `TPU_DP_LB_LEAST_PREFILL_MAX_LOAD` | `0` | Soft per-engine load cap (`total_load >= cap`) applied ahead of pending prefill tokens in `TPU_DP_LB_LEAST_PREFILL` whenever at least one engine has `total_load < cap` (`0` disables). |
| `TPU_DP_SCHED_BUCKET_HOLD_MAX_STEPS` | `64` | Maximum consecutive steps `TpuDpScheduler` holds a waiting request at a DP decode bucket boundary while a peer rank has spare slots before releasing anti-starvation admission. |
| `VLLM_TPU_SRPT_MAX_CONSECUTIVE_HOLDS` | `8` | Consecutive `schedule()` steps a running prefill chunk may go without getting at least one KV block of tokens in `SrptPrefillScheduler` (held back or crowded out by shorter prefills) before it moves ahead of the other prefill chunks and is no longer held until it gets a block (`0` disables hold-back). |
| `VLLM_TPU_SRPT_ATTN_WORK_CAP` | `0` | In `SrptPrefillScheduler`, cap on a step's attention work (`sum(n * (c + n / 2))` over scheduled chunks with `n` new tokens after `c` computed ones); while this rank decodes, or another DP rank decodes under EP lockstep (`DP > 1` with expert parallel), prefill chunks are shrunk to stay under it (`0` disables). |
| `VLLM_TPU_SRPT_ATTN_TILE_TOKENS` | `32` | In `SrptPrefillScheduler`, a chunk shrunk by `VLLM_TPU_SRPT_ATTN_WORK_CAP` ends on a multiple of this many tokens, rounded down (the attention kernel's query tile). |
| `VLLM_TPU_DISABLE_EAGLE_BLOCK_DROP` | `False` | Sets `SpeculativeConfig.disable_eagle_block_drop`. With EAGLE or MTP, keeps the trailing prefix-cache block vLLM otherwise drops from each hit and skips the matching one-block Mamba split back-off. This also turns off vLLM's lookahead block hashes, which otherwise keep the block themselves, so hashes stop covering the token after each block. Changes speculative acceptance, not target KV. |
| `TPU_PP_LONE_PROMPT_CHUNKS` | `True` | In Pipeline Parallelism (`--pipeline-parallel-size`), while the pending prefill work cannot fill every stage with a full step (for example, a lone prompt), spreads it over the stages in smaller steps. |
| `TPU_PP_EQUAL_COST_CHUNKS` | `True` | In Pipeline Parallelism, sizes prefill chunks so every step takes about the same time, using step costs each stage times at startup, instead of filling the token budget. |
| `TPU_PP_CHUNK_SLACK` | `0.1` | With `TPU_PP_EQUAL_COST_CHUNKS`, the fraction above the time of a full prefix-free step that a step may take before its chunks are shortened. |
| `TPU_PP_HANDOFF_DEPTH` | `2` | The forwards a pipeline stage may queue for sending to the next stage before it waits for room; each device holds up to this many outgoing buffers and up to 7 landing buffers for receives posted ahead of their forwards, each `--max-num-batched-tokens` x hidden size in the model dtype, and that memory is reserved before the KV cache is sized. |
| `TPU_PCP_TOPOLOGY_AWARE_MESH` | `True` | Orders Prefill Context Parallel (`PCP`) ranks along adjacent ICI torus neighbors to minimize ring hop count. |
| `USE_TPU_PCP_MANAGER` | `False` | Temporary rollout switch (removed once `PcpManager` replaces the legacy PCP path in #3733) that runs context parallelism through `PcpManager`. Selects `HeadTailPcpShardingPlan` on sparse MLA models (see [PCP with PCP manager](../user_guide/parallelism.md#pcp-with-pcp-manager)) or `InterleavedPcpShardingPlan` on non-MLA models (`PCP > 1`, `DCP = 1`, `--cp-kv-cache-interleave-size` dividing `512` and the KV page size, at least one `512`-multiple compile size, `--language-model-only` for multimodal models; rejects speculative decoding, PP, DP, KV connectors, LoRA, and pooling models; leave headroom in `--gpu-memory-utilization` for streaming attention/GDN scratch buffers). |
| `TPU_PCP_KV_WORKSPACE_TOKENS` | `1048576` | With `USE_TPU_PCP_MANAGER=1` on sparse MLA models (`HeadTailPcpShardingPlan`), the context tokens one forward's prefills may gather; a step that needs more runs as several forwards. Must be at least `--max-model-len`. |
| `TPU_PCP_KV_CHUNK_TOKENS` | `65536` | With `USE_TPU_PCP_MANAGER=1` on sparse MLA models (`HeadTailPcpShardingPlan`), the context tokens each all-gather moves. |
| `TPU_DCP_MLA_TOPK_CAP` | `0` | Caps top-k selection per Decode Context Parallel (`DCP`) rank in Sparse MLA (`0` disables cap). |
| `TPU_DP_VOCAB_PARALLEL` | `False` | Opt-in. Shards the input embedding and lm_head over every DP x TP rank (the EP group) instead of each DP engine's TP group, cutting their HBM per device by DP x. Needs DP with expert parallelism; ignored, with a warning, under pipeline or context parallelism, speculative decoding, LoRA, pooling or multimodal models, or `TPU_GREEDY_TOP_TOKENS`. |
| `TPU_DCP_LSE_MERGE_A2A` | `False` | Uses all-to-all LSE merge for Decode Context Parallelism when token count is below `TPU_DCP_LSE_MERGE_A2A_MAX_TOKENS` (`64`). |
| `TPU_TOKEN_BUCKET_EXTRA` | `[]` | Comma-separated list of additional token padding bucket sizes to precompile. |
| `TPU_TOKEN_BUCKET_LINEAR` | `False` | Uses linearly spaced token compilation buckets instead of exponential buckets. |
| `TPU_DFLASH_SHARDED_FC_ARG` | `False` | Opt-in DS-3: passes `_fc_rank_t` as an explicit runtime graph input to the compiled DFlash/DSpark ctx-KV precompute graph to prevent rank-0 constant folding asymmetry before SC-AR. |
| `TPU_DSPARK_BF16_EMBED_AR` | `False` | Opt-in DS-5b: wraps shared FP32 `VocabParallelEmbedding` on the draft model to cast one-hot masked shard rows `f32 -> bf16` before TP `all_reduce` (0-ULP bit-exact, 2x fewer wire bytes). |
| `TPU_DFLASH_DRAFT_TOKEN_PADDINGS` | `""` | Opt-in W16-D6: decouples DFlash/DSpark draft-forward token buckets from target `num_tokens_paddings` (`"auto"` or comma-separated positive multiples of `block_size`). |
| `TPU_DFLASH_CTX_KV_MAX_TOKENS` | `0` | Maximum token width per DFlash/DSpark ctx-KV update call (`0` disables splitting; when `> 0`, larger prefill chunks split into exact sub-chunks with on-device metadata slicing). |
| `TPU_DSPARK_SHARDED_PROB` | `False` | Opt-in vocab-parallel probabilistic Markov drafting (keeps `markov_w2`, softmax, and categorical sampling sharded across draft TP ranks; requires no `d2t` remap). |
| `TPU_DSPARK_SHARDED_PROB_GUMBEL` | `False` | Opt-in 1-collective stateless Gumbel-Max + online softmax for sharded probabilistic DSpark drafting (requires `TPU_DSPARK_SHARDED_PROB=1`). |
| `TPU_DSPARK_DRAFT_PROBS_DTYPE` | `"bfloat16"` | Storage dtype for DSpark probabilistic `draft_probs` tensors (`"bfloat16"`/`"bf16"` or `"float32"`/`"fp32"`). |
| `TPU_SCHED_NO_PAD_SPEC_DECODE` | `False` | Opt-in: installs a constant-`K` `dynamic_sd_lookup` on vLLM's `Scheduler` when `dynamic_sd_lookup is None`, disabling dummy `[-1]` draft padding on 1-token first steps while keeping static `K` spec decode. |
| `TPU_HYBRID_KV_GROUP_SIZE` | `"0"` | Opt-in hybrid KV-cache group-size override (`"0"` = off, `"auto"`, or a positive integer) for pure-attention models with coprime draft/target layer counts. |
| `TPU_HYBRID_KV_DRAFT_GROUP_SIZE` | `0` | Opt-in group-size cap for small/draft pure-attention buckets when `TPU_HYBRID_KV_GROUP_SIZE` is active (`0` = disabled). |

Removed pipeline variables. Startup with pipeline parallelism fails while any of them is set:

- `TPU_PP_HANDOFF`: the buffered point-to-point hand-off is the only one; unset it.
- `TPU_PP_RING_DEPTH`: renamed to `TPU_PP_HANDOFF_DEPTH`.
- `TPU_PP_LAZY_PUSH`: timed the pushes of the removed lockstep hand-off; unset it.
- `TPU_PP_DYNAMIC_CHUNKS`: split into `TPU_PP_LONE_PROMPT_CHUNKS` and `TPU_PP_EQUAL_COST_CHUNKS`.

---

## 3. Mixture-of-Experts (MoE) & Quantization

| Variable | Default | Description |
| :--- | :--- | :--- |
| `USE_MOE_SPARSE_CORE` | `True` | Enables TPU SparseCore offload for MoE token permutation and ragged gather/reduce. The SparseCore kernels are validated on TPU v5p, v6e, 7, and 7x; other chips fall back to TensorCore. |
| `VLLM_TPU_ERGO_EP_FUSE_COMBINE_REDUCE` | `False` | Opt-in. Fuses the Ergo EP all-to-all post-combine unpermute and top-k weighted sum into a column-tiled Pallas TensorCore kernel on native combine buffers, eliminating HBM gather/layout-copy intermediates. |
| `VLLM_TPU_ERGO_EP_COMBINE_T_CHUNK_256` | `False` | Opt-in. Raises the token chunk size in `VLLM_TPU_ERGO_EP_FUSE_COMBINE_REDUCE` from `128` to `256` when `t_shard > 128`, halving combine-buffer HBM reads at `t_shard = 256` under 12 MiB VMEM. |
| `VLLM_TPU_ERGO_EP_COMBINE_FAST` | `False` | Opt-in. Uses larger `(r_tile, c_tile)` VMEM tiles, stacked selectors, and pipelined 2-D/native-3-D stores in `VLLM_TPU_ERGO_EP_FUSE_COMBINE_REDUCE` when VMEM permits. |
| `VLLM_TPU_ERGO_EP_GMM_FUSE_RELU2` | `False` | Opt-in. Fuses unary `relu2` activation into the `gmm1` epilogue inside Ergo EP All-to-All, eliminating `_apply_relu2_prefix` and its `[m, I_moe]` HBM round-trip. |
| `VLLM_TPU_ERGO_EP_GMM_MID_TILING` | `False` | Opt-in. Uses `_mid_m_mx_tiling` (`max_buckets=2`, `tile_m=128`) for `recv_capacity <= 4096` in Ergo EP All-to-All instead of switching to `_small_m_mx_tiling` (`tile_m=64`) when `max(group_sizes) <= 64`. |
| `VLLM_TPU_ERGO_EP_GMM_PACKED_BF16_SCALE` | `False` | Opt-in. Decodes Ergo MXFP4 E8M0 scales at weight load into `int32` pairs of identical `bfloat16` copies (`e8m0_to_packed_bf16_bits`) at identical HBM size so `gmm_v2` loads scales via `pltpu.bitcast` without per-step `f32->bf16` `vpack` VALU casts. |
| `VLLM_TPU_ERGO_EP_GMM_SCALE_BUF3` | `False` | Opt-in. Sets `pipeline_mode=Buffered(buffer_count=3)` on `rhs_scale` inside Ergo EP All-to-All `gmm_v2` calls to match weight triple-buffering. |
| `VLLM_TPU_ERGO_EP_FUSE_DISPATCH_GATHER` | `False` | Opt-in. Replaces the Ergo EP pre-dispatch HBM row gather with a VMEM-resident Pallas TensorCore kernel writing directly to the dispatch input layout. |
| `VLLM_TPU_ERGO_EP_FUSE_OUTPUT_NORM` | `False` | Opt-in. Runs the Ergo EP per-expert output RMSNorm and scale lookup in a single-pass VMEM-resident Pallas kernel writing directly to the combine input layout, eliminating HBM scale gathers and dynamic-update-slice copies. |
| `VLLM_TPU_ERGO_EP_FUSE_RETILE_PREFIX` | `False` | Opt-in. Replaces the Ergo EP post-dispatch ``(m, 2, hidden // 2) -> (m, hidden)`` prefix retile loop with a VMEM-tiled Pallas kernel over active rows. |
| `VLLM_TPU_ERGO_EP_OVERLAP_SHARED_EXPERT` | `False` | Opt-in. Computes the Ergo EP sequence-parallel shared-expert partial projection inside tiered `ergo_ep_all_to_all` branches to overlap with combine, keeping TP all-gather before and reduce-scatter after the EP dispatch/combine switch. |
| `VLLM_TPU_ERGO_EP_INCOND_SHARED_RS` | `False` | Opt-in. When `VLLM_TPU_ERGO_EP_OVERLAP_SHARED_EXPERT` is active on TPU, moves the shared-expert TP `reduce_scatter` (`lax.psum_scatter`) inside the tiered EP all-to-all conditional branches to overlap SparseCore execution with combine/reduce and shrink conditional outputs. |
| `VLLM_TPU_ERGO_EP_EXPERT_SPLIT2` | `False` | Opt-in. Splits Ergo EP All-to-All local expert slots (`e_local >= 2`) into two load-balanced subsets on large buckets (`t_shard >= 64`) inside a single tiered branch so XLA LHS overlaps SparseCore dispatch/combine collectives with TensorCore MoE compute while keeping `1x` weight HBM reads. |
| `VLLM_TPU_ERGO_EP_DYN_REPLICA` | `False` | Opt-in. When a multi-copy `VLLM_TPU_ERGO_EP_PLACEMENT_PATH` is active, uses global per-batch expert counts and multiplicative-weight replica routing on `t_shard >= 128` buckets to balance per-rank/phase SparseCore load while keeping `t_shard < 128` on `copy0`. |
| `VLLM_TPU_ERGO_EP_DYN_REPLICA_MIN_T64` | `False` | Opt-in. When `VLLM_TPU_ERGO_EP_DYN_REPLICA` is active, lowers its minimum bucket threshold from `t_shard >= 128` to `t_shard >= 64` (covering 512-token verify buckets). |
| `VLLM_TPU_ERGO_EP_RECV_TIER_2048` | `False` | Opt-in. Adds `2048` to the Ergo EP All-to-All receive capacity tier table for large buckets (`full_cap > 4096`), halving dispatch/compute/norm buffers when `max_recv` is in `(1024, 2048]`. |
| `ONEHOT_MOE_PERMUTE_THRESHOLD` | `None` | Token threshold for switching between one-hot matmul and SparseCore sort/permute in MoE routing. |
| `USE_MOE_FUSED_EP_KERNEL` | `False` | Enables the fused Expert-Parallel (`EP`) Pallas MoE kernel. |
| `MOE_FUSED_EP_KERNEL_IMPL` | `None` | Selects a specific fused EP MoE kernel implementation (`"v2"` or `"adaptive"`); setting it also enables fused EP. |
| `MOE_FUSED_EP_ENABLE_W4A8` | `False` | Enables 4-bit weight / 8-bit activation (`W4A8`) execution in the fused EP MoE kernel. |
| `MOE_FUSED_EP_SORTED_GATHER` | `False` | Keeps the fused EP MoE mesh in EP-rank order and performs the activation all-gather outside the kernel over a process group in ascending device-id order. |
| `FUSED_MOE_DECODE_KERNEL` | `False` | Serves eligible MoE layers (TP experts, or EP with TP attention) up to `FUSED_MOE_DECODE_KERNEL_MAX_TOKENS` tokens with the fused MoE decode Pallas kernel (routed experts, shared expert, and all-reduce in one call); arming refuses a cap whose buffers do not fit in VMEM, and stands down on layers a fused EP MoE kernel serves (`USE_MOE_FUSED_EP_KERNEL` / `MOE_FUSED_EP_KERNEL_IMPL`) or that take vLLM's collectives (`TPU_MOE_COLLECTION_CHUNK_SIZE` > 0 or `TPU_MOE_FP8_ALL_GATHER`). |
| `FUSED_MOE_DECODE_KERNEL_MAX_TOKENS` | `256` | Maximum token count per step for `FUSED_MOE_DECODE_KERNEL`; larger steps fall back to the grouped-matmul MoE path. |
| `USE_MOE_TP_DECODE_KERNEL` | `False` | Serves eligible tensor-parallel FP8 MoE layers with a fused TP decode MoE Pallas kernel (in-kernel routing, shared expert, and all-reduce; requires `TPU_MOE_SKIP_PADDED_TOKENS=1`, and arms nothing while `FUSED_MOE_DECODE_KERNEL` is set). |
| `TPU_EXPERT_PLACEMENT` | `""` | Static expert placement for `EP`: a JSON table (a local path or a `gs://` URI) that sets, per MoE layer, which experts each EP rank holds, as a permutation. Applied at weight load to the experts and the router, so every MoE kernel serves it unchanged. With Ray DP engines, also list it in `VLLM_RAY_EXTRA_ENV_VARS_TO_COPY`: vLLM copies only `VLLM_` variables and the names listed there to the engine actors. |
| `VLLM_TPU_ERGO_EP_DP_INTERLEAVE` | `False` | Opt-in DP-axis token interleaving (`lax.all_to_all` across matching TP ranks before routing and inverse after combine) inside Ergo EP All-to-All for buckets with `t_shard > VLLM_TPU_ERGO_EP_DP_INTERLEAVE_MIN_T_SHARD` and divisible by `dp_size`. |
| `VLLM_TPU_ERGO_EP_DP_INTERLEAVE_MIN_T_SHARD` | `32` | Strict minimum `t_shard` (`t_shard > threshold`) required to activate `VLLM_TPU_ERGO_EP_DP_INTERLEAVE`; `32` skips `VER_96/128/256` decode while keeping `PRE_512/1024` active. |
| `VLLM_TPU_ERGO_EP_PLACEMENT_PATH` | `""` | Opt-in path or `gs://` URI to a JSON static expert-to-slot placement table (`schema_version: 1` permutation or `schema_version: 2` per-layer replicated slots) for Ergo EP routing and sharded weight loading. |
| `VLLM_TPU_ERGO_AUX_STATES_BF16` | `False` | Opt-in. Casts Ergo target auxiliary hidden states returned for DSpark/DFlash to `model_config.dtype` (`bfloat16`) before sequence-parallel all-gather (with contiguous split outputs) and on non-SP forwards, and aligns DFlash context-KV dummy warmup buffers to the same dtype. |
| `TPU_MOE_ROUTER_FUSED_BIAS_WEIGHTS` | `False` | Opt-in. With `TPU_MOE_ROUTER_TOPK=rowmax` and biased MoE gating (`e_score_correction_bias`), gathers raw routing weights inside the `pallas::moe_router_topk_with_weights` VMEM kernel instead of emitting a separate HBM `gather`. |
| `VLLM_TPU_ERGO_DECODE_SP` | `False` | Opt-in. Lowers Ergo's sequence-parallel token threshold from `128` (`dense_sequence_parallel.MIN_TOKENS_PER_RANK`) to `16` rows per TP rank (`num_tokens >= 128` at `TP=8`) without changing dense models. |
| `VLLM_TPU_ERGO_SP_EMBED_RS` | `False` | Opt-in. On Ergo sequence-parallel buckets, replaces the `VocabParallelEmbedding` FP32 `all_reduce` + `slice_token_shard` with a direct FP32 `tensor_model_parallel_reduce_scatter` (`0`-ULP bit-exact, `2x` fewer wire bytes). |
| `TPU_MOE_SKIP_PADDED_TOKENS` | `False` | Keeps padded token rows out of MoE expert compute, so they do not activate experts whose output is discarded. FP8 MoE zeroes the padded rows' routing weights and drops those routes. BF16 MoE drops rows at or past the step's valid-token count inside the grouped-matmul kernel; with expert parallelism, DP / PP / PCP / DCP > 1, `TPU_MOE_COLLECTION_CHUNK_SIZE`, the fused MoE decode kernels, speculative decoding or LoRA, BF16 MoE keeps the stock path and logs a warning. These fallbacks apply only to BF16 MoE. The two filters were chosen by measurement on TPU v7x (#3350): on BF16, zeroing the padded rows' weights slowed full 16-row decode buckets by 4.5–4.9%, while on FP8 the zero-weight filter already gives the padded-row savings and the row-count filter showed no repeatable gain. |
| `TPU_MOE_HIERARCHICAL_EP` | `False` | Enables two-level intra-chip / inter-chip hierarchical Expert Parallelism on dual-core TPU v7x hosts. |
| `TPU_MOE_EP_HIER_RS` | `"off"` | `"bf16"` or `"fp8"` runs the EP MoE combine's reduce-scatter on the hierrs_tc TensorCore kernels (on-chip first, then between chips) instead of the group's collective, sending that dtype between chips; accumulation stays bf16. `"fp8"` requires `TPU_MOE_EP_HIER_RS_FP8_STATIC_SCALE`, and calls below 16 MiB per device keep the bf16 wire. It only changes that collective, not how tokens are dispatched or where experts run, unlike `TPU_MOE_HIERARCHICAL_EP`. Off by default until it has an end-to-end accuracy and throughput evaluation. Arms only on one tpu7x 2x2x1 host (4 chips x 2 TensorCores) with the EP group equal to the DP group and to the whole world (8 devices), an EP mesh in ascending device id (so not `MOE_FUSED_EP_SORTED_GATHER`), and no MTP draft model; otherwise every rank logs a warning and keeps the group's reduce-scatter. It has no effect on layers that `USE_MOE_FUSED_EP_KERNEL=1` or `MOE_FUSED_EP_KERNEL_IMPL=adaptive` serve (their combine, transport and wire dtype are the fused EP kernel's own), nor on the multi-chunk pipeline (`TPU_MOE_COLLECTION_CHUNK_SIZE`), which keeps the group's collective so it overlaps the next chunk's compute. Per call it also needs a 2-D bf16 input whose rows split evenly over 8 devices (at least 8 rows each) and a hidden size that is a multiple of 512; other calls use the group's reduce-scatter and log the reason once. |
| `TPU_MOE_EP_HIER_RS_FP8_STATIC_SCALE` | `None` | With `TPU_MOE_EP_HIER_RS=fp8`, the multiplier applied before the cast to FP8; must be positive. Partial sums above `448 / scale` are clipped there without any signal. What gets quantized is a partial sum over 2 devices (hypercube step 0) and 4 devices (step 1), not one device's input. `16` was calibrated on Qwen3.5-397B-A17B-FP8: its largest per-device input was `\|x\| = 13.88` over 1.68e9 captured elements, so the bound of 28 leaves 2x headroom for one device. Partial sums can exceed that, so recalibrate before reusing it on another model. |
| `TPU_MOE_SEQUENCE_PARALLEL` | `False` | Enables sequence parallelism around MoE blocks. |
| `TPU_ATTN_MOE_OVERLAP` | `False` | Overlaps Qwen3.5 MoE post-attention norm and router gate with TP collectives on token buckets >= 8 MiB per rank. |
| `TPU_ATTN_MOE_OVERLAP_FP8_ALL_GATHER` | `False` | Requires `TPU_ATTN_MOE_OVERLAP=True` (`PP=1`). TP-overlap path only (separate from DP/PCP `TPU_MOE_FP8_ALL_GATHER`): keeps the overlapped residual sharded across layers via post-MoE `reduce-scatter` and quantizes pre-attention and pre-MoE TP all-gathers to per-row `fp8` with `float32` scales. Off by default pending accuracy validation on non-FP8 `bfloat16` checkpoints and long-context evaluations. Applies only to token buckets at or above the overlap threshold (8 MiB per TP rank; e.g., 8192 tokens at hidden size 4096, `bfloat16`, `TP8`), so a request's output can differ with the batch it shares. |
| `TPU_MOE_ROUTER_TOPK` | `"rowmax"` | MoE router top-k kernel implementation (`"rowmax"` or standard top-k). |
| `TPU_MOE_FP8_ALL_GATHER` | `False` | Performs MoE activation all-gather in `fp8` before expert computation. |
| `ENABLE_QUANTIZED_MATMUL_KERNEL` | `False` | Dispatches quantized linear layers to the custom Pallas quantized matmul kernel. |
| `QUANTIZE_ON_LOAD_PREFIXES` | `[]` | Comma-separated dot-bounded module prefix names for checkpoint-unquantized layers to quantize on load (e.g., `"self_attn,shared_experts,layers.0.mlp"`). Covers `LinearBase` and `VocabParallelEmbedding` / `ParallelLMHead` (`unquantized`, `compressed-tensors`, and `modelopt_mixed` only) using fixed per-channel `float8_e4m3fn` (ignoring `REQUANTIZE_*`), and `RoutedExperts` without expert bias using `MOE_REQUANTIZE_WEIGHT_DTYPE` / `MOE_REQUANTIZE_BLOCK_SIZE` (default per-channel `float8_e4m3fn`). Raises `ValueError` if a `LinearBase` layer is also targeted by `additional_config["tpu_online_fp8"]`. See [Quantization](../user_guide/quantization.md#4-selective-load-time-fp8-quantization). |
| `REQUANTIZE_WEIGHT_DTYPE` | `"float8_e4m3fn"` | Target weight dtype for load-time linear weight requantization. |
| `REQUANTIZE_BLOCK_SIZE` | `None` | Target subchannel block size for load-time linear weight requantization. |
| `TPU_FP8_LINEAR_W8A16_MAX_ROWS` | `0` | Opt-in. FP8 dense-linear steps whose padded token bucket has at most this many rows keep bf16 activations (W8A16) instead of quantizing them to FP8. Per-channel path with FP8 weights only; measured on v7x. |
| `TPU_GDN_QKVZ_KERNEL_LAYOUT` | `False` | Opt-in. Stores the GDN `in_proj_qkvz` weight in the matmul's (k, n) layout instead of vLLM's [n_out, n_in], removing a per-step weight copy on the per-block FP8 path. Ignored with prefill context parallelism; the experimental AOT export rejects it at TP > 1. |
| `MOE_REQUANTIZE_WEIGHT_DTYPE` | `"float8_e4m3fn"` | Target weight dtype for load-time MoE expert weight requantization (e.g., `"fp4"`). |
| `MOE_REQUANTIZE_BLOCK_SIZE` | `None` | Target block size for load-time MoE expert weight requantization. |
| `TPU_MOE_REQUANT_CHUNK_BYTES` | `1073741824` (1 GiB) | Float32 bytes one load-time MoE requantization chunk materializes on the device. Must be > 0. Lower it if requantization runs out of device memory after loading. |
| `VLLM_TPU_MXFP4_DEVICE_DEQUANT` | `True` | Performs MXFP4 weight dequantization on TPU device during load rather than on CPU. |

### Dense sequence parallelism

`--additional-config '{"tpu_dense_sequence_parallel": true}'` (default `false`) enables sequence parallelism for dense tensor-parallel decoder layers (the dense counterpart of `TPU_MOE_SEQUENCE_PARALLEL`), wired for dense Gemma 4 with per-channel or per-tensor FP8 linears. On padded buckets with `>= 128` tokens per TP rank (`>= 1024` at `TP=8`), row-parallel outputs are reduce-scattered along tokens, norms and dynamic FP8 row quantization run on each rank's token shard, and 1-byte FP8 rows plus `float32` row scales are all-gathered into the next linear. A non-bool value fails at startup; startup also rejects `TP=1`, pipeline parallelism, context parallelism (`PCP` / `DCP`), LoRA, and any speculative decoding method other than `ngram`. Non-Gemma 4 models log a warning and ignore the setting. Off by default until KV-shared, MoE, PLE, and unquantized Gemma 4 variants are supported.

### MoE reference parity

RL and distillation workloads that compare TPU rollouts with an unfused `bfloat16` MoE (the GPU vLLM path: `w13` GEMM -> `bfloat16` -> `SiluAndMul` -> `w2` GEMM -> `bfloat16` -> top-k combine) can turn on two independent `--additional-config` settings, each of which changes one rounding point:

- `"tpu_moe_topk_weights_float32": true` keeps the top-k routing weights and the expert combine of the grouped-matmul MoE path (`fused_moe_gmm`) in `float32` instead of the activation dtype. The `FUSED_MOE_DECODE_KERNEL` and `USE_MOE_TP_DECODE_KERNEL` kernels round the weights to `bfloat16`, so they are not used for MoE layers while it is set. It replaces the removed `TPU_MOE_TOPK_WEIGHTS_FLOAT32` environment variable; startup fails if that variable is still set.
- `"tpu_moe_silu_bf16": true` rounds the `gmm_v2`-fused SwiGLU `gate`, `up`, and `silu(gate)` to `bfloat16`, as upstream `SiluAndMul` does. It applies only to the `silu` activation: other activations, and the clamped SiLU of DeepSeek-V4 MXFP4 layers (`silu_and_mul_with_clamp`), keep `float32` intermediates. SiLU layers then run on `gmm_v2`, so the v2 fused EP (`USE_MOE_FUSED_EP_KERNEL`), `FUSED_MOE_DECODE_KERNEL`, `USE_MOE_TP_DECODE_KERNEL`, and `TPU_MOE_DENSE_EXPERT_THRESHOLD` paths are not used for them, and `MOE_FUSED_EP_KERNEL_IMPL=adaptive` fails at startup.

Both are off by default; set both (`--additional-config '{"tpu_moe_topk_weights_float32": true, "tpu_moe_silu_bf16": true}'`) to reproduce the unfused `bfloat16` MoE's rounding.

---

## 4. Attention & KV Cache Layouts

| Variable | Default | Description |
| :--- | :--- | :--- |
| `VLLM_TPU_BLOCK_MAJOR_KV` | `False` | Selects the block-major KV cache memory layout for Ragged Paged Attention. |
| `TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL` | `None` | Enables the unified KV cache block pool across hybrid attention layers (e.g., GDN + Full Attention or MLA). Unset: on for the pooled GDN / KDA architectures, off otherwise. Off on a hybrid model selects the per-layer layout: attention KV blocks plus `max_num_reqs + 1` compact mamba slots (or the uniform layout, which pads every block to the mamba page, when a KV connector other than DecodeBench is configured). On the compact layout `--num-gpu-blocks-override` sets the attention block count and the mamba slots stay compact. |
| `TPU_SKIP_MAMBA_SCHEDULER_BLOCKS` | `True` | On the compact-mamba layout (`TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL=0`) with prefix caching off, GDN and KDA layers take no blocks from the attention pool: the runner keeps their state in its own per-request slots. Applies only to GDN and KDA layers without speculative decoding or a KV connector; elsewhere it has no effect. Set `0` to restore vLLM's stock accounting (one block per GDN or KDA group per request) for debugging. |
| `TPU_LATENT_PROJ_INTRA_CHIP_TP` | `False` | Shards MLA latent projections across the 2 TensorCores of a single TPU v7x chip when `TP=1`. |
| `TPU_MLA_MASKED_DENSE_ENABLED` | `False` | Enables the masked-dense MLA attention path for short KV lengths. |
| `TPU_SPARSE_MLA_NOPE_LAYOUT` | `"sparsecore"` | Memory layout for Sparse MLA non-positional (`nope`) KV cache (`"sparsecore"` or `"tc"`). |
| `TPU_SPARSE_MLA_ROPE_LAYOUT` | `"sparsecore"` | Memory layout for Sparse MLA RoPE KV cache (`"sparsecore"` or `"tc"`). |
| `TPU_SPARSE_MLA_CHUNK_TOKENS` | `None` | Query-token chunk size for Sparse MLA attention (each chunk gathers its tokens' top-k KV rows into one buffer and attends over it; unset keeps the kernel default of `64`). |
| `USE_RPA_PIPELINED_DMA_STAGING` | `False` | Enables pipelined DMA staging in Ragged Paged Attention. |
| `VLLM_TPU_ERGO_RPA_TUNED_BLOCKS` | `False` | Opt-in. Overrides `RPAm` (`m_block_sizes`) for Ergo TPU v7x GQA (`head_dim=128`, `page_size=128`): `(8, 512, 8, 512)` SWA-512 / `(8, 4096, 8, 512)` FP8 global (`(8, 2048, 8, 512)` BF16 global/DSpark) for `<=256` token buckets and `(512, 512, 128, 512)` SWA-512 / `(256, 2048, 128, 512)` global for larger buckets. |
| `VLLM_TPU_ERGO_RPA_SPLIT_SPEC_DECODE` | `False` | Opt-in. Splits contiguous small-query sequences (`q_len <= 8`, e.g., speculative-decode verify windows) at the start of `RpaCase.MIXED` onto `(8, 512, 8, 512)` SWA-512 / `(8, 4096, 8, 512)` FP8 global (`(8, 2048, 8, 512)` BF16) while keeping larger prefill chunks on large `m_block_sizes`. |
| `VLLM_TPU_ERGO_RPA_DECODE_BLOCKS` | `False` | Opt-in. Overrides `RPAd` (`d_block_sizes`) for Ergo TPU v7x GQA (`head_dim=128`, `page_size=128`) SWA-512 layers (`sliding_window <= 512`) to `(1, 1024, 1, 1024)` instead of default `(1, 10240, 1, 10240)`; global and larger sliding-window layers remain untouched. |
| `VLLM_TPU_ERGO_BATCHED_RPA_TUNED` | `False` | Opt-in. Tunes `batched_rpa` (`--attention-backend CUSTOM`) block sizes and draft dispatch for Ergo TPU v7x GQA (`head_dim=128`, `page_size in {128, 512}`): caps SWA (`sliding_window <= 1024`) `decode_block_sizes` at `bkv_sz=512` (`batch_size=8`), caps BF16 draft `decode_block_sizes` at `bkv_sz=1024`, tightens `prefill_block_sizes` to `batch_size=1` tiles sized for SWA/BF16 and FP8 global layers, and routes causal `batched_rpa` DFlash/DSpark draft forwards into `RPAd`. |
| `TPU_BATCHED_RPA_SKIP_EMPTY_INIT` | `False` | Opt-in. Skips the `batched_rpa` VMEM prologue (scratch `-inf`/zero fills and Q/KV buffer zeroing) when a pass has `actual_steps == 0` (empty `MIXED` or `DECODE` pass). |
| `TPU_BATCHED_RPA_TRIM_SCHEDULE_FLUSH` | `False` | Opt-in. Trims `batched_rpa` `flush_to_hbm` schedule DMAs to the aligned number of populated steps (clipped to `[1, max_steps_ub]`) rather than unconditionally writing `max_steps_ub` steps. |
| `TPU_BATCHED_RPA_SWA_DECODE_BKV_SZ` | `0` | Opt-in (`> 0`). Overrides the `batched_rpa` decode `bkv_sz` cap (aligned up to the `bkv_stride`) for TPU v7x sliding-window (`<= 4096`) layers. `0` keeps the default heuristic. |
| `TPU_BATCHED_RPA_SWA_DECODE_BATCH_SIZE` | `0` | Opt-in (`> 0`). Overrides the `batched_rpa` decode `batch_size` (e.g., `16` or `32`) for TPU v7x sliding-window (`<= 4096`) layers. `0` keeps the default (`8`). |
| `TPU_BATCHED_RPA_DECODE_BKV_SZ` | `0` | Opt-in (`> 0`). Overrides the `batched_rpa` decode `bkv_sz` cap (aligned up to `bkv_stride`, allowing `> 4096` up to `max_seq_len`/VMEM) for TPU v7x global (`sliding_window=None`) layers. `0` keeps the default heuristic. |
| `TPU_BATCHED_RPA_DECODE_BATCH_SIZE` | `0` | Opt-in (`> 0`). Overrides the `batched_rpa` decode `batch_size` (e.g., `16`) for TPU v7x global (`sliding_window=None`) layers. `0` keeps the default (`8`). |

### In-graph RoPE

`--additional-config '{"tpu_rope_in_graph": true}'` (default `false`) computes rotary `cos`/`sin` in-graph from positions instead of indexing a precomputed `[max_position, rotary_dim]` HBM table. DeepSeek-V4 Pallas rotary kernels keep the precomputed table until migrated. A non-bool value fails at startup.

The in-graph `cos`/`sin` are not bit-identical to the table, and K is rotated before the KV cache stores it. Instances that exchange KV pages (disaggregated prefill/decode, KV transfer) must therefore all use the same value.

---

## 5. Disaggregated Serving (Raiden & KV Transfer)

| Variable | Default | Description |
| :--- | :--- | :--- |
| `TPU_USE_RAIDEN_KV_CACHE_MANAGER` | `False` | Enables the Raiden KV cache manager for Prefill/Decode disaggregation. |
| `TPU_RAIDEN_QWEN35_ADMISSION` | `False` | Enables the Raiden Stage-3 admission path for Qwen3.5 models. Exactly one `TPU_RAIDEN_*_ADMISSION` flag must be set with `TPU_USE_RAIDEN_KV_CACHE_MANAGER=1` when using `TPURaidenConnector`. |
| `TPU_RAIDEN_KIMIK3_ADMISSION` | `False` | Enables the Raiden Stage-3 hybrid-pool admission path for Kimi-K3 models. |
| `TPU_RAIDEN_GLM_ADMISSION` | `False` | Enables the Raiden Stage-3 admission path for GLM models. |
| `TPU_RAIDEN_DSV4_ADMISSION` | `False` | Enables the Raiden Stage-3 multi-group admission path for DeepSeek-V4 models (CSA, indexer, HCA, SWA, and compressor states). |
| `TPU_RAIDEN_CONTROLLER_ADDRESS` | `""` | Address (`host:port`) of the Raiden P/D coordinator (`run_raiden_controller.py`). |
| `TPU_RAIDEN_JOB_NAME` | `""` | Role name (`"prefill"` or `"decode"`) registered with the Raiden controller. |
| `TPU_RAIDEN_ENGINE_ID` | `"0"` | Engine replica identifier for Raiden KV transfer. |
| `TPU_RAIDEN_TRANSFER_PARALLELISM` | `8` | Number of source ranks that transfer KV blocks in parallel in `TPURaidenConnector` (source rank transfer parallelism). Distinct from `TPU_RAIDEN_TRANSFER_STREAMS`, which sets the TCP stream count of each push. |
| `TPU_RAIDEN_RESHARD_IMPL` | `"controller"` | Selects `"controller"` or `"host"` KV cache resharding when Prefill and Decode topologies differ. |
| `TPU_KV_RESHARD_TRANSPORT` | `"raiden"` | **Deprecated** (new deployments do not need to set it). Transport selector for KV cache resharding, kept only for external launch-config compatibility; defaults to and accepts only `"raiden"` (case-insensitive). Only `TPURaidenConnector` (and its `TPUConnector` alias) reads and validates it, rejecting any other value (for example the removed `"zmq"`) at startup; engines without that connector ignore it. |
| `TPU_KV_TRANSFER_PORT` | `"9100"` | Base port for the Raiden connector KV transfer control endpoints. |

---

## 6. Profiling & Developer Debugging

| Variable | Default | Description |
| :--- | :--- | :--- |
| `USE_PHASED_PROFILER` | `False` | Captures separate XProf traces for prefill and decode phases during a single benchmark run. See [Profiling](../developers_guide/profiling/phased.md). |
| `PYTHON_TRACER_LEVEL` | `1` | Python host call-stack tracing level (`0` = off, `1` = standard, `2` = verbose). |
| `HOST_TRACER_LEVEL` | `2` | XLA runtime host activity tracing level. |
| `DEVICE_TRACER_LEVEL` | `1` | TPU device TensorCore/SparseCore execution tracing level. |
| `TPU_TRACE_MODE` | `"TRACE_COMPUTE"` | SparseCore trace mode (`"TRACE_COMPUTE"`, `"TRACE_COMPUTE_AND_DMA"`, etc.). |
| `TPU_NUM_SPARSE_CORES_TO_TRACE` | `1` | Number of SparseCores to trace when SparseCore tracing is active. |
| `TPU_KERNEL_ITER_MODE` | `False` | Enables fast Pallas kernel hot-reloading without restarting the vLLM server (`TPU_KERNEL_RELOAD_MODULES`). |

---

## 7. Sampling & Logits

| Variable | Default | Description |
| :--- | :--- | :--- |
| `TPU_TOPK_TOPP_RADIX_BITS` | `1` | Radix width (`1..5`) resolved per reduction pass in dense top-k/top-p search. Higher values trade more parallel per-pass comparisons for fewer full-vocab passes while staying bit-exact. |
| `TPU_SHARDED_TOPP_RADIX_BITS` | unset (`>= 4`) | Radix width (`1..5`) for vocab-parallel top-k/top-p radix search (defaults to `max(TPU_TOPK_TOPP_RADIX_BITS, 4)`). |
| `TPU_SHARDED_TOPP_FAST_COLL` | `False` | Opt-in DS-4 fast collectives for `TPU_SHARDED_SPEC_VERIFY`: reuses global max from sharded argmax in `sharded_softmax` when `apply_topk=False` and exchanges `(max_f32, global_id_f32)` via masked `all_reduce_sum`. |
| `TPU_SHARDED_SPEC_VERIFY_FUSED_BONUS` | `False` | Opt-in DS-1 single-graph fused bonus + target sharded speculative verification (`sharded_fused_verify_and_bonus`). |
| `TPU_BLOCK_REJECTION_SAMPLE` | `False` | Opt-in exact joint block verification (Sun et al., ICLR 2025) when probabilistic `draft_probs` are available on rejection verification. |
| `TPU_REJECTION_STATELESS_RECOVER_U` | `False` | Opt-in stateless per-row `[T, 1]` hash expansion for `recover_u` in dense `RejectionSampler`, eliminating full-vocab `torch.rand_like`. |
| `TPU_TOPK_TOPP_SPLIT_MASK` | `False` | Opt-in separate `apply_topk` and `apply_topp` compiled sampler variants so pure top-p batches skip `topk_mask`. |

### Vocab-parallel sampling

`--additional-config '{"tpu_vocab_parallel_sampling": "<mode>"}'` selects
vocabulary-parallel LM-head sampling (off by default, `"off"`):

- `"greedy"` enables vocabulary-parallel argmax on all-greedy steps without
  logprobs, structured outputs, `min_tokens`, or `repetition_penalty`.
- `"all"` enables both `"greedy"` and non-greedy sampling directly from each TP
  rank's LM head shard (`layers/adapter/sample/distributed_sampling.py`),
  avoiding the `[batch, vocab]` logit `all-gather` and full-vocabulary uniform
  RNG draw on eligible chunks:
  - `1 <= top_k <= 100` (with or without `top_p`): each rank extracts its top
    128 candidates via a two-stage block-max filter + `torch.topk`, matching
    full-vocabulary `apply_top_k_top_p` unless more than `128 - top_k + 1`
    tokens tie at the `top_k`-th logit on one shard.
  - Pure temperature (`top_k` unset, `top_p = 1.0`): exact two-level Gumbel-max
    per shard plus cross-shard logsumexp sampling.
  - Mixed chunks combining `top_k` (`1 <= top_k <= 100`), pure-temperature, and
    greedy rows run both paths and select per row.

Chunks with `top_p` without `top_k` or `top_k > 100`, and steps with logprobs,
structured outputs, `min_tokens`, `repetition_penalty`, or
`thinking_token_budget` fall back to full logits. Ineligible model/parallelism
configs (`TP == 1`, speculative decoding, LoRA LM heads,
`TPU_DP_VOCAB_PARALLEL`, EP lockstep, added vocab, or custom `compute_logits`)
log one warning at load and fall back to full logits.
