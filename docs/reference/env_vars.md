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
| `TPU_PRECOMPILE_PEER_REPLAY` | `False` | With `TPU_PARALLEL_PRECOMPILE`, each compile range is compiled by one rank of the host and replayed by the others from vLLM's compile cache. Requires the compile cache: startup fails with `VLLM_DISABLE_COMPILE_CACHE=1` (point `VLLM_CACHE_ROOT` at a temporary directory for a cold start with nothing kept across runs), and with `VLLM_USE_MEGA_AOT_ARTIFACT=1` (a rank warm-started from the mega artifact would skip the rank-dependent compile agreement below). A rank waits up to `TPU_PRECOMPILE_PEER_WAIT_S` for a range's owner to save it. An owner that compiles a range but cannot save it (a failed save, nothing serializable) leaves a `<key>.failed` marker in its compile cache dir, and the waiting ranks then compile the range at once, so the wait only runs out for an owner that died. Markers from an earlier run are ignored. A graph that calls a rank-dependent op (`vllm::sequence_parallel_chunk_impl`, which sequence-parallel MTP and prefill call, or a custom op whose schema name starts with a prefix a model passed to `graph_fingerprint.mark_rank_dependent`) is never replayed across ranks: its fingerprint carries the rank, so every rank compiles every range of it without waiting for an owner, and the ranks then take a MIN all-reduce of their result on a CPU group (the world group, or this stage's TP group under pipeline parallelism), so one rank's failed compile fails every rank. A rank whose ranges are all in vLLM's compile cache takes part too: it loads each range in the same compile pass and joins the same all-reduce. Such a graph always records its rank-salted fingerprint, also with this variable off, and `load` replays its artifact only if that fingerprint matches the rank: an artifact from a cache written before this rule (a peer's artifact hard-linked into this rank's dir, or one without a fingerprint) is compiled once more and overwritten, with peer replay on or off. A rank-dependent graph that gets fingerprint `None` (below) is never shared, so `load` replays its own artifact. A graph with a rooted or point-to-point collective, or a process group that neither `parallel_state` nor `c10d` resolves, gets fingerprint `None`, so every rank compiles it and logs one `Could not fingerprint graph` warning. Set `additional_config={"peer_replay_scheduler": "claims"}` to use atomic `O_EXCL` claim files under `<cache_hash>/peer_claims/<run_id>/<prefix>/<fingerprint[:24]>/<call_id>/` (list scheduling over same-fingerprint peers, with no collective required; stale run directories older than 24 h are pruned on first use of each cache root and current-run claim files remain in the cache dir) instead of the `"static"` snake deal (which will be removed once `"claims"` is validated across PP and DP/TP1 topologies). Note: `<cache_hash>` includes `cache_config.num_gpu_blocks`; on dense DP without EP, each DP engine sizes `num_gpu_blocks` independently, so engines that measure different block counts land in different `<cache_hash>` directories and share neither claims nor artifacts unless `--kv-cache-memory-bytes` is pinned. |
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
| `VLLM_TPU_MEGAKERNEL` | `""` | Turns on a megakernel plugin, which runs the model forward as its own compiled program and falls back to the stock forward for the steps it does not take: a false or true word, `ep` / `tp`, a plugin's shorthand name, a JSON object or `key=value,...` (keys `plugin`, `options`, `enabled`, `ab`, `stats_period_s`). `additional_config["megakernel"]` takes the same values and wins per key. Off when unset. See [Megakernel plugins](../developers_guide/megakernel.md). |
| `TPU_DSV4_HONOR_CONTINUE_FINAL_MESSAGE` | `False` | Registers TPU tokenizer wrappers for `deepseek_v4` and `deepseek_v41` tokenizer modes so `continue_final_message=True` marks a trailing assistant turn with `wo_eos` to omit the trailing EOS token. Off by default to match stock vLLM; set to `1` for workloads/evals with prefilled assistant turns. |
| `RUNAI_STREAMER_MEMORY_LIMIT` | `None` | Host buffer limit in bytes for each rank's Run:AI streamer (`--load-format runai_streamer` or `runai_streamer_sharded`). `--model-loader-extra-config '{"memory_limit": ...}'` takes precedence on `runai_streamer`. When neither is set and one `vllm serve` process loads more than one TPU rank on a host, those `local_ranks` ranks share 40 GiB: each defaults to `40 GiB / local_ranks`, floored at the largest checkpoint tensor. |
| `TPU_VISIBLE_DEVICE_PATHS` | `""` | Orchestrator input injected by bare-metal Kubernetes TPU device plugins (comma-separated `/dev/vfio/*` paths). Cleared inside worker processes when multiple ranks share a host, more than one path is listed, or `VLLM_TPU_DEVICE_ORDER`, `TPU_LOCAL_RANK_OFFSET`, or `DEBUG_TPU_LOCAL_RANK_OFFSET` is set so per-rank `TPU_VISIBLE_CHIPS` binding takes effect. |
| `LWS_LEADER_ADDRESS` | `""` | Orchestrator input injected by Kubernetes LeaderWorkerSet (LWS) giving the leader pod DNS address. Used to derive pod DNS names for colon-free slicebuilder addresses on IPv6 slices; when set, GCE metadata is not queried for the node name or worker ID. |
| `LWS_WORKER_INDEX` | `None` | Orchestrator input injected by Kubernetes LeaderWorkerSet (LWS) giving the 0-indexed pod ordinal within the replica group. Used as the worker ID when `TPU_WORKER_ID` is unset, to order Ray hosts when the `ray.io/tpu-worker-id` label is missing and `LWS_LEADER_ADDRESS` is set, and to derive the local pod's colon-free DNS name on IPv6 LWS slices. |
| `TPU_EVICT_WEIGHTS_PAGE_CACHE` | `False` | With `DefaultModelLoader` (dense and MoE models), drops the host page cache of the checkpoint weight files (`posix_fadvise` `DONTNEED`) once the runner has loaded every model, the draft included, to free host memory (for example for a host KV cache tier). Set it on every rank (every host) of the engine: once each rank has loaded every model, the ranks of this engine's world group agree on the flag, with it on or off, and if a rank has it off, no rank evicts (the ranks that have it on log a warning). The agreement also waits until every rank has finished loading. This covers one engine: it does not coordinate separate engines on a host, such as data-parallel replicas that run as separate engines. The wait is bounded by the CPU group's timeout (`--cpu-distributed-timeout-seconds`; 30 minutes when unset): if a rank never arrives, every rank fails the load within about that time. Every prefetch thread is stopped first: the EP range prefetch (the `prefetch` load strategy with the EP weight filter; stopped with or without this flag) and upstream's whole-file prefetch (the `prefetch` strategy without the filter, or auto-prefetch on NFS and Lustre), which this flag replaces with a stoppable copy. |

### TPU artifact store (`additional_config`)

`--additional-config '{"tpu_artifact_store": true}'` (a bool, off by default) also keeps every compiled bucket in `<VLLM_CACHE_ROOT>/tpu_artifact_store`, keyed by what decides the compiled program: the TPU compilation hash (kernel sources behind custom ops, compiler versions and flags, TPU env vars), vLLM's config hash (model, cache, parallel and compilation configs, including values custom ops bake in), the graph fingerprint, the concrete inputs and vLLM's per-bucket key. vLLM's own cache directory is keyed by a hash that also covers vLLM's compile-relevant env vars and the contents of the files Dynamo traced; when only those change, that directory misses but the store still holds the bucket, which is then replayed (about 1 s) instead of traced, lowered and compiled again. It is a config setting rather than an env var so that it reaches every engine process, including Ray DP engine actors, and it is left out of every cache hash.

- Startup fails if it is on with `VLLM_DISABLE_COMPILE_CACHE=1`, as for `TPU_PRECOMPILE_PEER_REPLAY`: the store keeps and replays vLLM's compile-cache artifacts.
- Entries are hard links to vLLM's artifacts, so they add no disk where hard links work. On a filesystem without hard links (e.g. Cloud Storage FUSE, see [Kubernetes](../deployment/kubernetes.md)) each entry is a full copy. Entries are not evicted.
- A rank can replay a bucket that another rank compiled, through the store, also with `TPU_PRECOMPILE_PEER_REPLAY=0`.
- Only a compile fills the store (including `load`'s recompile of a stale entry): a `torch_compile_cache` that was already warm when the store was turned on adds no entries.
- Not caught: an edit to a traced file that changes a value baked into a custom op without changing the graph. Follow-ups: [#3924](https://github.com/vllm-project/vllm-torchtpu/issues/3924). See also [Compilation Cache](../user_guide/compilation_cache.md).

---

## 2. Parallelism, Mesh & Scheduling

| Variable | Default | Description |
| :--- | :--- | :--- |
| `DP_SCHED_ENABLED` | `False` | Enables TPU data-parallel request scheduling optimizations. |
| `VLLM_TPU_SRPT_MAX_CONSECUTIVE_HOLDS` | `8` | Consecutive `schedule()` steps a running prefill chunk may go without getting at least one KV block of tokens in `SrptPrefillScheduler` (held back or crowded out by shorter prefills) before it moves ahead of the other prefill chunks and is no longer held until it gets a block (`0` disables hold-back). |
| `VLLM_TPU_SRPT_ATTN_WORK_CAP` | `0` | In `SrptPrefillScheduler`, cap on a step's attention work (`sum(n * (c + n / 2))` over scheduled chunks with `n` new tokens after `c` computed ones); while this rank decodes, or another DP rank decodes under EP lockstep (`DP > 1` with expert parallel), prefill chunks are shrunk to stay under it (`0` disables). |
| `VLLM_TPU_SRPT_ATTN_TILE_TOKENS` | `32` | In `SrptPrefillScheduler`, a chunk shrunk by `VLLM_TPU_SRPT_ATTN_WORK_CAP` ends on a multiple of this many tokens, rounded down (the attention kernel's query tile). |
| `VLLM_TPU_DISABLE_EAGLE_BLOCK_DROP` | `False` | Sets `SpeculativeConfig.disable_eagle_block_drop`. With EAGLE or MTP, keeps the trailing prefix-cache block vLLM otherwise drops from each hit and skips the matching one-block Mamba split back-off. This also turns off vLLM's lookahead block hashes, which otherwise keep the block themselves, so hashes stop covering the token after each block. Changes speculative acceptance, not target KV. |
| `TPU_PP_LONE_PROMPT_CHUNKS` | `True` | In Pipeline Parallelism (`--pipeline-parallel-size`), while the pending prefill work cannot fill every stage with a full step (for example, a lone prompt), spreads it over the stages in smaller steps. |
| `TPU_PP_EQUAL_COST_CHUNKS` | `True` | In Pipeline Parallelism, sizes prefill chunks so every step takes about the same time, using step costs each stage times at startup, instead of filling the token budget. |
| `TPU_PP_CHUNK_SLACK` | `0.1` | With `TPU_PP_EQUAL_COST_CHUNKS`, the fraction above the time of a full prefix-free step that a step may take before its chunks are shortened. |
| `TPU_PP_HANDOFF_DEPTH` | `2` | The forwards a pipeline stage may queue for sending to the next stage before it waits for room; each device holds up to this many outgoing buffers and up to 7 landing buffers for receives posted ahead of their forwards, each `--max-num-batched-tokens` x hidden size in the model dtype, and that memory is reserved before the KV cache is sized. |
| `TPU_PP_WARM_FIRST` | `False` | In `TpuPipelineChunkScheduler`, orders the head of the waiting queue before each step by fewest uncached prompt tokens, aged by wait time, instead of pure FCFS. |
| `TPU_PP_WARM_FIRST_AGING` | `10000.0` | Aging rate for `TPU_PP_WARM_FIRST` in prompt tokens per second waited (`0` disables aging). |
| `TPU_PP_WARM_FIRST_TIER` | `False` | With `TPU_PP_WARM_FIRST`, also counts host-tier hits reported by an offload KV connector's `host_tier_hit_tokens` as cached. |
| `TPU_PP_WARM_FIRST_WINDOW` | `128` | Maximum number of waiting requests reordered by `TPU_PP_WARM_FIRST` each step (`-1` scans the full waiting queue). |
| `TPU_PP_HANDOFF` | `"buffered"` | Selects the pipeline activation hand-off transport: `"buffered"` (default, point-to-point with depth `TPU_PP_HANDOFF_DEPTH`), `"wave"` (lockstep collective permute with engine-side `pp_push`/`pp_settle`), or `"ring"` (point-to-point with depth `TPU_PP_RING_DEPTH`). |
| `TPU_PP_RING_DEPTH` | `2` | With `TPU_PP_HANDOFF=ring`, caps the forwards a stage queues for sending to the next stage before `end_forward` waits for room. |
| `TPU_PP_EXTRA_STEPS_IN_FLIGHT` | `-1` | With `TPU_PP_HANDOFF=wave` or `ring`, overrides the extra steps the engine keeps in flight beyond the stage count (`-1` keeps each transport's default: `0` for `wave`, `stages // 2` for `ring`). |
| `VLLM_TPU_PP_LAST_ASYNC_OUTPUT` | `False` | With Pipeline Parallelism and sync scheduling, returns the last stage's `AsyncTPUModelRunnerOutput` unwaited and replies from the worker's output thread, overlapping host work with device execution. |
| `VLLM_TPU_PP_LAST_ASYNC_PREFILL_DRAFTER` | `False` | With `VLLM_TPU_PP_LAST_ASYNC_OUTPUT`, admits a prefill-only MTP pipeline producer, keeps its drafts on device as bucketed per-chunk tensors, and fences deferred drafter/KV writes behind the sampled-token copy gate before returning. |
| `TPU_PP_WARMUP_BARRIER` | `False` | In Pipeline Parallelism, meets every stage on the world CPU barrier before hand-off warmup so cross-host compile skew does not time out the first hand-off transfer. Must match across all hosts. |
| `TPU_PP_MTP_WARMUP_BARRIER` | `False` | In Pipeline Parallelism, meets every stage on the world CPU barrier before each prompt length of MTP prefill warmup. Must match across all hosts. |
| `TPU_PCP_TOPOLOGY_AWARE_MESH` | `True` | Orders Prefill Context Parallel (`PCP`) ranks along adjacent ICI torus neighbors to minimize ring hop count. |
| `USE_TPU_PCP_MANAGER` | `False` | Temporary rollout switch (removed once `PcpManager` replaces the legacy PCP path in #3733) that runs context parallelism through `PcpManager`. Selects `HeadTailPcpShardingPlan` on sparse MLA models (see [PCP with PCP manager](../user_guide/parallelism.md#pcp-with-pcp-manager); rejects KV connectors, PP, DP, and speculative decoding) or `InterleavedPcpShardingPlan` on non-MLA models (`PCP > 1`, `DCP = 1`, `--cp-kv-cache-interleave-size` dividing `512` and the KV page size, at least one `512`-multiple compile size, `--language-model-only` for multimodal models; supports KV connectors and `MTP` with `num_speculative_tokens=1`, accepts PP and DP at validation (PCP with expert-parallel DP fails at startup, and PCP with PP fails at startup until `torch_tpu` builds stage meshes), and rejects other speculative decoding or `num_speculative_tokens > 1`; leave headroom in `--gpu-memory-utilization` for streaming attention/GDN scratch buffers). Both plans reject LoRA and pooling models. |
| `TPU_PCP_KV_WORKSPACE_TOKENS` | `1048576` | With `USE_TPU_PCP_MANAGER=1` on sparse MLA models (`HeadTailPcpShardingPlan`), the context tokens one forward's prefills may gather; a step that needs more runs as several forwards. Must be at least `--max-model-len`. |
| `TPU_PCP_KV_CHUNK_TOKENS` | `65536` | With `USE_TPU_PCP_MANAGER=1` on sparse MLA models (`HeadTailPcpShardingPlan`), the context tokens each all-gather moves. |
| `TPU_DCP_MLA_TOPK_CAP` | `0` | Caps top-k selection per Decode Context Parallel (`DCP`) rank in Sparse MLA (`0` disables cap). |
| `TPU_GREEDY_TOP_TOKENS` | `False` | Opt-in. Steps whose requests are all greedy, with no logprobs, structured outputs, request below `min_tokens`, or `repetition_penalty`, take the vocabulary-parallel argmax (`LogitsProcessor.get_top_tokens`) instead of gathering the full logits. Model load fails with `NotImplementedError` when no module holds an `lm_head` and a `logits_processor` with `get_top_tokens`, when the logit scale is not positive, when `compute_logits` does more than one `logits_processor(lm_head, hidden_states, lm_head.bias)` call returned unchanged (for example `Gemma4ForConditionalGeneration` with `suppress_tokens`), or under expert-parallel data parallelism with a tensor-parallel LM head. |
| `TPU_DP_VOCAB_PARALLEL` | `False` | Opt-in. Shards the input embedding and lm_head over every DP x TP rank (the EP group) instead of each DP engine's TP group, cutting their HBM per device by DP x. Needs DP with expert parallelism; ignored, with a warning, under pipeline or context parallelism, speculative decoding, LoRA, pooling or multimodal models, or `TPU_GREEDY_TOP_TOKENS`. |
| `TPU_DCP_LSE_MERGE_A2A` | `False` | Uses all-to-all LSE merge for Decode Context Parallelism when token count is below `TPU_DCP_LSE_MERGE_A2A_MAX_TOKENS` (`64`). |
| `TPU_TOKEN_BUCKET_EXTRA` | `[]` | Comma-separated list of additional token padding bucket sizes to precompile. |
| `TPU_TOKEN_BUCKET_LINEAR` | `False` | Uses linearly spaced token compilation buckets instead of exponential buckets. |

Removed pipeline variables. Startup with pipeline parallelism fails while any of them is set:

- `TPU_PP_LAZY_PUSH`: timed the pushes of the removed lockstep hand-off; unset it.
- `TPU_PP_DYNAMIC_CHUNKS`: split into `TPU_PP_LONE_PROMPT_CHUNKS` and `TPU_PP_EQUAL_COST_CHUNKS`.

---

### Pipeline over several slices (`additional_config`)

`--additional-config '{"pp_slices": 2}'` (default `1`) spans a pipeline over that many TPU slices of equal size, and a list such as `[4, 2]` gives the stages of each slice in pipeline order (multi-host `mp` backend, `--nnodes`). It is part of the compile cache key, written as the stages of each slice, so `2` and `[4, 4]` share one. See [Multi-Host Serving](../user_guide/multihost.md#pipeline-over-several-slices).

### Worker CPU pinning

`--additional-config '{"tpu_cpu_pinning": true}'` (default `false`) pins each worker's threads to the CPUs of its chip's NUMA node after warmup. A model directory can turn it on by default for its architectures (see [Model directories](../developers_guide/model_directories.md#optional-behaviour)); `false` then turns it off. A non-bool value fails at startup. The setting does not change any compiled graph, so it is not part of the compile cache key. See [Parallelism](../user_guide/parallelism.md#6-worker-cpu-pinning-after-warmup).

### Deferred KV connector initialization

`--additional-config '{"tpu_defer_kv_connector_init": false}'` (default `true`) controls whether KV connector cache and runner registration (`register_kv_caches`, `set_host_xfer_buffer_ops`, `register_runner`) is deferred from `initialize_from_config()` until after warmup compilation, traced-module cleanup, host heap release, and a world CPU-group barrier so connector host staging memory does not overlap with the compilation host DRAM peak. Setting `false` restores eager registration in `initialize_from_config()`; `VLLM_ELASTIC_EP_SCALE_UP_LAUNCH` forces eager registration. A non-bool value fails at startup. The setting does not change any compiled graph, so it is not part of the compile cache key.

## 3. Mixture-of-Experts (MoE) & Quantization

| Variable | Default | Description |
| :--- | :--- | :--- |
| `USE_MOE_SPARSE_CORE` | `True` | Enables TPU SparseCore offload for MoE token permutation and ragged gather/reduce. The SparseCore kernels are validated on TPU v5p, v6e, 7, and 7x; other chips fall back to TensorCore. |
| `ONEHOT_MOE_PERMUTE_THRESHOLD` | `None` | Token threshold for switching between one-hot matmul and SparseCore sort/permute in MoE routing. |
| `USE_MOE_FUSED_EP_KERNEL` | `False` | Enables the fused Expert-Parallel (`EP`) Pallas MoE kernel. |
| `MOE_FUSED_EP_KERNEL_IMPL` | `None` | Selects a specific fused EP MoE kernel implementation (`"v2"` or `"adaptive"`); setting it also enables fused EP. |
| `TPU_USE_ROUTING_MOE` | `False` | Runs expert-parallel FP8 MoE layers with tokamax's routing MoE kernel. Startup fails if a fused EP kernel is also enabled (`USE_MOE_FUSED_EP_KERNEL` / `MOE_FUSED_EP_KERNEL_IMPL`), and weight loading fails for an FP8 MoE layer the integration can't run rather than falling back to another kernel. MoE layers in other formats don't use it. `--additional-config '{"tpu_moe_remote_scatter": true}'` selects the kernel's remote scatter, which needs each device to hold its own tokens (`TPU_MOE_SEQUENCE_PARALLEL` or DP > 1). |
| `MOE_FUSED_EP_ENABLE_W4A8` | `False` | Enables 4-bit weight / 8-bit activation (`W4A8`) execution in the fused EP MoE kernel. |
| `MOE_FUSED_EP_SORTED_GATHER` | `False` | Keeps the fused EP MoE mesh in EP-rank order and performs the activation all-gather outside the kernel over a process group in ascending device-id order. |
| `FUSED_MOE_DECODE_KERNEL` | `False` | Serves eligible MoE layers (TP experts, or EP with TP attention) up to `FUSED_MOE_DECODE_KERNEL_MAX_TOKENS` tokens with the fused MoE decode Pallas kernel (routed experts, shared expert, and all-reduce in one call); arming refuses a cap whose buffers do not fit in VMEM, and stands down on layers a fused EP MoE kernel serves (`USE_MOE_FUSED_EP_KERNEL` / `MOE_FUSED_EP_KERNEL_IMPL`) or that take vLLM's collectives (`TPU_MOE_COLLECTION_CHUNK_SIZE` > 0 or `TPU_MOE_FP8_ALL_GATHER`). |
| `FUSED_MOE_DECODE_KERNEL_MAX_TOKENS` | `256` | Maximum token count per step for `FUSED_MOE_DECODE_KERNEL`; larger steps fall back to the grouped-matmul MoE path. |
| `USE_MOE_TP_DECODE_KERNEL` | `False` | Serves eligible tensor-parallel FP8 MoE layers with a fused TP decode MoE Pallas kernel (in-kernel routing, shared expert, and all-reduce; requires `TPU_MOE_SKIP_PADDED_TOKENS=1`, and arms nothing while `FUSED_MOE_DECODE_KERNEL` is set). |
| `TPU_EXPERT_PLACEMENT` | `""` | Static expert placement for `EP`: a JSON table (a local path or a `gs://` URI) that sets, per MoE layer, which experts each EP rank holds, as a permutation. Applied at weight load to the experts and the router, so every MoE kernel serves it unchanged. With Ray DP engines, also list it in `VLLM_RAY_EXTRA_ENV_VARS_TO_COPY`: vLLM copies only `VLLM_` variables and the names listed there to the engine actors. |
| `TPU_MOE_SKIP_PADDED_TOKENS` | `False` | Keeps padded token rows out of MoE expert compute, so they do not activate experts whose output is discarded. FP8 MoE zeroes the padded rows' routing weights and drops those routes. BF16 MoE passes the boolean padding mask (`row_info`) into the grouped-matmul kernel, supporting TP, TP+EP, DP+EP, and `TPU_MOE_COLLECTION_CHUNK_SIZE` (DP without EP runs like TP per engine); with quantized models, PP / PCP / DCP > 1, sequence-parallel MoE combined with `TPU_MOE_COLLECTION_CHUNK_SIZE`, the fused MoE decode kernels, speculative decoding or LoRA (#3777), BF16 MoE keeps the stock path and logs a warning. These fallbacks apply only to BF16 MoE. The two filters were chosen by measurement on TPU v7x (#3350): on BF16, zeroing the padded rows' weights slowed full 16-row decode buckets by 4.5–4.9%, while on FP8 the zero-weight filter already gives the padded-row savings and the row-mask filter showed no repeatable gain. On TPU v7x (`Qwen/Qwen3.5-35B-A3B` BF16, 16-row decode bucket, off -> on): TP+EP (`TP=2, DP=1, EP`) takes 3.948 -> 3.583 ms/step (-9.2%) padded (1/16 active) and 4.551 -> 4.501 ms/step (-1.1%) full (16/16); DP+EP (`TP=2, DP=2, EP`) takes 4.459 -> 4.177 ms/step (-6.3%) padded (1/16 + idle peer rank) and 4.564 -> 4.739 ms/step (+3.8%, per-layer DP mask all-gather) full (16/16 per rank). |
| `TPU_MOE_HIERARCHICAL_EP` | `False` | Enables two-level intra-chip / inter-chip hierarchical Expert Parallelism on dual-core TPU v7x hosts. |
| `TPU_MOE_EP_HIER_RS` | `"off"` | `"bf16"` or `"fp8"` runs the EP MoE combine's reduce-scatter on the hierrs_tc TensorCore kernels (on-chip first, then between chips) instead of the group's collective, sending that dtype between chips; accumulation stays bf16. `"fp8"` requires `TPU_MOE_EP_HIER_RS_FP8_STATIC_SCALE`, and calls below 16 MiB per device keep the bf16 wire. It only changes that collective, not how tokens are dispatched or where experts run, unlike `TPU_MOE_HIERARCHICAL_EP`. Off by default until it has an end-to-end accuracy and throughput evaluation. Arms only on one tpu7x 2x2x1 host (4 chips x 2 TensorCores) with the EP group equal to the DP group and to the whole world (8 devices), an EP mesh in ascending device id (so not `MOE_FUSED_EP_SORTED_GATHER`), and no MTP draft model; otherwise every rank logs a warning and keeps the group's reduce-scatter. It has no effect on layers that `USE_MOE_FUSED_EP_KERNEL=1` or `MOE_FUSED_EP_KERNEL_IMPL=adaptive` serve (their combine, transport and wire dtype are the fused EP kernel's own), nor on the multi-chunk pipeline (`TPU_MOE_COLLECTION_CHUNK_SIZE`), which keeps the group's collective so it overlaps the next chunk's compute. Per call it also needs a 2-D bf16 input whose rows split evenly over 8 devices (at least 8 rows each) and a hidden size that is a multiple of 512; other calls use the group's reduce-scatter and log the reason once. |
| `TPU_MOE_EP_HIER_RS_FP8_STATIC_SCALE` | `None` | With `TPU_MOE_EP_HIER_RS=fp8`, the multiplier applied before the cast to FP8; must be positive. Partial sums above `448 / scale` are clipped there without any signal. What gets quantized is a partial sum over 2 devices (hypercube step 0) and 4 devices (step 1), not one device's input. `16` was calibrated on Qwen3.5-397B-A17B-FP8: its largest per-device input was `\|x\| = 13.88` over 1.68e9 captured elements, so the bound of 28 leaves 2x headroom for one device. Partial sums can exceed that, so recalibrate before reusing it on another model. |
| `TPU_MOE_SEQUENCE_PARALLEL` | `False` | Enables sequence parallelism around MoE blocks. Takes effect with expert parallelism, `TP > 1` and `DP = 1`, for Qwen3.5 MoE only. Startup fails with pipeline parallelism, prefill context parallelism (PCP), or a speculative method other than MTP. |
| `TPU_ATTN_MOE_OVERLAP` | `False` | Overlaps Qwen3.5 MoE post-attention norm and router gate with TP collectives on token buckets >= 8 MiB per rank. |
| `TPU_ATTN_MOE_OVERLAP_FP8_ALL_GATHER` | `False` | Requires `TPU_ATTN_MOE_OVERLAP=True` (`PP=1`). TP-overlap path only (separate from DP/PCP `TPU_MOE_FP8_ALL_GATHER`): keeps the overlapped residual sharded across layers via post-MoE `reduce-scatter` and quantizes pre-attention and pre-MoE TP all-gathers to per-row `fp8` with `float32` scales. Off by default pending accuracy validation on non-FP8 `bfloat16` checkpoints and long-context evaluations. Applies only to token buckets at or above the overlap threshold (8 MiB per TP rank; e.g., 8192 tokens at hidden size 4096, `bfloat16`, `TP8`), so a request's output can differ with the batch it shares. |
| `TPU_MOE_ROUTER_TOPK` | `"rowmax"` | MoE router top-k kernel implementation (`"rowmax"` or standard top-k). |
| `TPU_MOE_FP8_ALL_GATHER` | `False` | Performs MoE activation all-gather in `fp8` before expert computation. MoE layers whose GMM weight `w1` is native fp4 (`torch.float4_e2m1fn_x2`) run W4A16 and keep a `bfloat16` gather, with a log line, when they reach `pipelined_fused_moe_gmm`: FP4 layers on `VllmFp8MoEMethodTPU` always do with this flag, while NVFP4 (`VllmNvfp4MoEMethod`, including `modelopt_mixed`) and compressed-tensors MXFP4 (`VllmCompressedTensorsW4ANMxfp4MoEMethod`) reach it only with `TPU_MOE_COLLECTION_CHUNK_SIZE` > 0. Methods that pass non-`float4_e2m1fn_x2` tensors to GMM (`VllmCompressedTensorsW4A16MoEMethod`, `VllmMxfp4MoEMethod`, and `VllmDeepseekV4Mxfp4MoEMethod`) still quantize the gather to `fp8`. |
| `ENABLE_QUANTIZED_MATMUL_KERNEL` | `False` | Dispatches quantized linear layers to the custom Pallas quantized matmul kernel. |
| `QUANTIZE_ON_LOAD_PREFIXES` | `[]` | Comma-separated dot-bounded module prefix names for checkpoint-unquantized layers to quantize on load (e.g., `"self_attn,shared_experts,layers.0.mlp"`). Covers `LinearBase` and `VocabParallelEmbedding` / `ParallelLMHead` (`unquantized`, `compressed-tensors`, and `modelopt_mixed` only) using fixed per-channel `float8_e4m3fn` (ignoring `REQUANTIZE_*`), and `RoutedExperts` without expert bias using `MOE_REQUANTIZE_WEIGHT_DTYPE` / `MOE_REQUANTIZE_BLOCK_SIZE` (default per-channel `float8_e4m3fn`). Raises `ValueError` if a `LinearBase` layer is also targeted by `additional_config["tpu_online_fp8"]`. See [Quantization](../user_guide/quantization.md#4-selective-load-time-fp8-quantization). |
| `REQUANTIZE_WEIGHT_DTYPE` | `"float8_e4m3fn"` | Target weight dtype for load-time linear weight requantization. |
| `REQUANTIZE_BLOCK_SIZE` | `None` | Target subchannel block size for load-time linear weight requantization. |
| `TPU_FP8_LINEAR_W8A16_MAX_ROWS` | `0` | Opt-in. FP8 dense-linear steps whose padded token bucket has at most this many rows keep bf16 activations (W8A16) instead of quantizing them to FP8. Per-channel path with FP8 weights only; measured on v7x. |
| `TPU_GDN_QKVZ_KERNEL_LAYOUT` | `False` | Opt-in. Stores the GDN `in_proj_qkvz` weight in the matmul's (k, n) layout instead of vLLM's [n_out, n_in], removing a per-step weight copy on the per-block FP8 path. Ignored with prefill context parallelism; the experimental AOT export rejects it at TP > 1. |
| `MOE_REQUANTIZE_WEIGHT_DTYPE` | `"float8_e4m3fn"` | Target weight dtype for load-time MoE expert weight requantization: `float8_e4m3fn`, `float8_e5m2`, `int8`, or `fp4` (aliases `float4`, `float4_e2m1fn`, `mxfp4`, `nvfp4`; the compressed-tensors W4A16 MoE method takes the same names). On FP8 checkpoints and `QUANTIZE_ON_LOAD_PREFIXES`-selected BF16 experts, `fp4` stores native E2M1 weights with fp32 per-channel (or `MOE_REQUANTIZE_BLOCK_SIZE` K-block) scales and runs the GMM kernel as W4A16 (bf16 activations). These FP4 layers are not served by the fused EP kernel (`USE_MOE_FUSED_EP_KERNEL` or `MOE_FUSED_EP_KERNEL_IMPL`, which then fails at load), the routing MoE kernel (`TPU_USE_ROUTING_MOE`, which then fails at load), the TP decode kernel (`USE_MOE_TP_DECODE_KERNEL`), or the fused MoE decode kernel (`FUSED_MOE_DECODE_KERNEL`); with `TPU_MOE_FP8_ALL_GATHER=1` their DP all-gather stays bf16. |
| `MOE_REQUANTIZE_BLOCK_SIZE` | `None` | Target block size for load-time MoE expert weight requantization. |
| `TPU_MOE_REQUANT_CHUNK_BYTES` | `1073741824` (1 GiB) | Float32 bytes one load-time MoE requantization chunk materializes on the device. Must be > 0. Lower it if requantization runs out of device memory after loading. |
| `VLLM_TPU_MXFP4_DEVICE_DEQUANT` | `True` | Performs MXFP4 weight dequantization on TPU device during load rather than on CPU. |

### Dense sequence parallelism

`--additional-config '{"tpu_dense_sequence_parallel": true}'` (default `false`) enables sequence parallelism for dense tensor-parallel decoder layers (the dense counterpart of `TPU_MOE_SEQUENCE_PARALLEL`), wired for dense Gemma 4 with per-channel or per-tensor FP8 linears. On padded buckets with `>= 128` tokens per TP rank (`>= 1024` at `TP=8`), row-parallel outputs are reduce-scattered along tokens, norms and dynamic FP8 row quantization run on each rank's token shard, and 1-byte FP8 rows plus `float32` row scales are all-gathered into the next linear. A non-bool value fails at startup; startup also rejects `TP=1`, pipeline parallelism, context parallelism (`PCP` / `DCP`), LoRA, and any speculative decoding method other than `ngram`. Non-Gemma 4 models log a warning and ignore the setting. Off by default until KV-shared, MoE, PLE, and unquantized Gemma 4 variants are supported.

### MoE remote scatter

`--additional-config '{"tpu_moe_remote_scatter": true}'` (default `false`) builds Qwen4Exp's routed MoE with tokamax's `RoutingMoEPlan(remote_scatter=True)`, which sends each routed expert output row straight to the rank that owns its token. Whether that is faster depends on the TPU generation, so it is opt-in. It requires pure expert parallelism with sequence parallelism: `--tensor-parallel-size > 1`, `--enable-expert-parallel`, and `--enable-hc-sp`; other Qwen4Exp parallel layouts fail at model load. A non-bool value fails at startup. Other models log a warning and ignore the setting.

Under `TPU_USE_ROUTING_MOE=1`, the routing MoE layers of any model read the setting too, without the warning. There it requires per-device tokens (`TPU_MOE_SEQUENCE_PARALLEL=1` or `DP > 1`); replicated-token layouts fail at model load.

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
| `TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL` | `None` | Enables the unified KV cache block pool across hybrid attention layers (e.g., GDN + Full Attention or MLA). Unset: on for the pooled GDN / KDA architectures, off otherwise. Off on a hybrid model selects the per-layer layout: attention KV blocks plus `max_num_reqs + 1` compact mamba slots (or the uniform layout, which pads every block to the mamba page, when a KV connector other than DecodeBench is configured). On hybrid compact layouts `--num-gpu-blocks-override` sets the attention block count and the mamba slots stay compact. Attention-free Mamba-2 / Mamba-3 models do not support the unified pool and always use the compact per-layer layout, where `--max-num-seqs` sets the number of state slots (and `--num-gpu-blocks-override` does not change the allocated Mamba slot count). |
| `TPU_SKIP_MAMBA_SCHEDULER_BLOCKS` | `True` | On the compact-mamba layout (`TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL=0`) with prefix caching off, GDN, KDA, and Mamba-2/Mamba-3 layers take no scheduler blocks: the runner keeps their recurrent state in its own per-request slots (sized by `--max-num-seqs`). On hybrid models this avoids charging the attention pool; on attention-free models the runner still owns the compact state slots. Applies only to GDN, KDA, and Mamba-2/Mamba-3 layers without speculative decoding or a KV connector; elsewhere it has no effect. Set `0` to restore vLLM's stock accounting (one block per GDN, KDA, or Mamba group per request) for debugging. |
| `TPU_LATENT_PROJ_INTRA_CHIP_TP` | `False` | Shards MLA latent projections across the 2 TensorCores of a single TPU v7x chip when `TP=1`. |
| `TPU_MLA_MASKED_DENSE_ENABLED` | `False` | Enables the masked-dense MLA attention path for short KV lengths. |
| `TPU_SPARSE_MLA_NOPE_LAYOUT` | `"sparsecore"` | Memory layout for Sparse MLA non-positional (`nope`) KV cache (`"sparsecore"` or `"tc"`). |
| `TPU_SPARSE_MLA_ROPE_LAYOUT` | `"sparsecore"` | Memory layout for Sparse MLA RoPE KV cache (`"sparsecore"` or `"tc"`). |
| `TPU_SPARSE_MLA_CHUNK_TOKENS` | `None` | Query-token chunk size for Sparse MLA attention (each chunk gathers its tokens' top-k KV rows into one buffer and attends over it; unset keeps the kernel default of `64`). |
| `USE_RPA_PIPELINED_DMA_STAGING` | `False` | Enables pipelined DMA staging in Ragged Paged Attention. |

### Sparse MLA SparseCore gather ring

`--additional-config '{"tpu_sparse_mla_sc_gather_ring": false}'` (default `true`) serves the Sparse MLA SparseCore KV gather with the nested `emit_pipeline` gather instead of the DMA ring. Both produce the same bytes. It is a debug switch for the ring kernel and applies to every sparse MLA path (unsharded, DCP, and PCP split prefill). A non-bool value raises when the attention op is built.

### In-graph RoPE

`--additional-config '{"tpu_rope_in_graph": true}'` (default `false`) computes rotary `cos`/`sin` in-graph from positions instead of indexing a precomputed `[max_position, rotary_dim]` HBM table. A non-bool value fails at startup.

The in-graph `cos`/`sin` are not bit-identical to the table, and K is rotated before the KV cache stores it. Instances that exchange KV pages (disaggregated prefill/decode, KV transfer) must therefore all use the same value; the Raiden layout fingerprint records it so mixed peers fail closed at plan time. The Raiden offload namespace is salted when it is on, so instances that share a global registry or a storage tier never load pages stored in the other mode.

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
| `VLLM_TPU_STAGE3_PARK_SEND_REGISTRATION` | `False` | On a pipeline Stage-3 KV producer, enqueues the finishing-step KV materialization without waiting, records a device event behind it, and parks send registration until the next `process_send_load` drains it once the event completes. |
| `QWEN4_EXP_PD_DRAFT_CACHE` | `False` | P/D producer: make the producer's draft KV prefix-cacheable (core/producer_draft_cache.py). Unset, "" or "0": off; "1": on; any other value raises. Requires QWEN4_EXP_PD_DRAFT_KV on the same engine. Host-only. |
| `QWEN4_EXP_PD_DRAFT_KV` | `False` | P/D producer: the engine sends its draft KV with the target KV. Checked only with QWEN4_EXP_PD_DRAFT_CACHE=1, which requires it. Host-only. |
| `QWEN4_EXP_PD_LOCAL_ADMISSION` | `False` | A staged Qwen4Exp decode admits Stage-3 loads without the TP CPU collectives of the submit pass (models/qwen4_exp/experimental/ admit_local.py): staging pages are released only in an engine-named step, each rank reserves from its own free map with the engine's clock for parked deadlines, followers stage no submit task, and the engine compares a per-pass digest of every rank's admission state. The outcome broadcast stays. Read here rather than in the experimental envs, whose every name enters the qwen4_exp compile key. Host-only. |
| `TPU_KV_CACHE_GROUP_SIZE_RULE` | `"min"` | KV cache group size for uniform-page hybrid models (patched kv_cache_planning._get_kv_cache_groups_uniform_page_size): "min" (default) keeps upstream vLLM; "gcd" sizes groups by the GCD of multi-layer buckets and pads smaller buckets up to it. |
| `TPU_RAIDEN_HANDOFF_ALIGN_TOKENS` | `0` | Stage-3 producers of state-bearing (Mamba / request-state) models: end the handoff on a multiple of this many tokens instead of one token short of the prompt, so the published running state sits on a block boundary so the decode can cache it and the next turn can hit there. 0 keeps the one-token handoff. Prompts shorter than one alignment unit also keep it. |
| `VLLM_TPU_AFFINITY_RAIDEN` | `""` | See `envs.py`. |
| `VLLM_TPU_KVL_INWAIT` | `False` | Staged PD consumer: plan landed loads' repacks inside host waits (token copy, message queue, Stage-3 admission collective) and run the step's Stage-3 submit pass before deferred repacks. Host-only. |
| `VLLM_TPU_KVL_OFFTHREAD` | `False` | With VLLM_TPU_KVL_INWAIT (runner/kvl_offthread.py): each rank plans a load's repack in a planner process from the inputs snapshotted when the load is reserved; the named step's repack takes that plan (inline if it is missing or no longer valid). With QWEN4_EXP_PD_EARLY_POLL a rank whose previous-results copy has landed skips that step's Raiden poll, for at most 4 steps in a row. Every program and its inputs are the same. Host-only. |
| `VLLM_TPU_KV_BUDGET_PIN_TOLERANCE` | `0.0` | Reuse the KV byte budget an earlier start with the same compile hash recorded (under VLLM_CACHE_ROOT) when it fits and is within this fraction of the measured budget, so the KV block count, and with it the backbone compile hash, is stable across restarts and a restored compile cache is actually read. 0 disables. Unset: the additional_config tpu_kv_budget_pin_tolerance value, default 0 (worker/kv_budget_pin.py). |
| `VLLM_TPU_KV_COORD_GROUP_REPLAY` | `False` | Scheduler: in the hybrid KV cache coordinator, run one Mamba "align" group of each same-spec set first and skip the others for a request when that call changed nothing and their per-request state is verified identical (core/kv_coord_replay.py). Exact. Host-only. |
| `VLLM_TPU_KV_COORD_TAIL_SCAN` | `False` | Scheduler: count a Mamba prefix hit's evictable blocks from its tail (the hit is [null] * k + [state]) instead of scanning every entry (core/kv_coord_replay.py). Exact. Host-only. |
| `VLLM_TPU_KV_DECODE_FAST_PATH` | `False` | Scheduler: a steady decode step skips the per-group KV cache bookkeeping when no group's state can change; the same blocks are allocated, cached and freed (core/kv_decode_fast_path.py). Host-only. |
| `VLLM_TPU_KV_LOAD_STARTS_PER_STEP` | `0` | Scheduler: at most this many remote KV loads start in one schedule pass of a KV-consumer engine; the other waiting requests keep their queue order for the next pass (core/kv_load_pacing.py). 0 = no cap. Host-only. |
| `VLLM_TPU_KV_TWIN_GROUPS` | `False` | KV cache groups of one class skip per-request coordinator work when the class's representative group did nothing (core/kv_twin_groups.py). |
| `VLLM_TPU_OFFLOAD_DIVERGENT_HITS` | `False` | Prefill with the host tier (TPURaidenOffloadingConnector) on a hybrid model: report "divergent local hybrid hits", so the local prefix hit is the attention groups' cached run even when HBM keeps no recurrent-state checkpoint at its end, and the host tier's load supplies the state at the boundary it restores. A pure PD producer child of the multi connector never loads and does not veto. 100% lossless; host-only. |
| `VLLM_TPU_OFFLOAD_LOAD_FENCE` | `"off"` | Host-tier loads (TPURaidenOffloadingConnector): a load into a block that a request scheduled in a pass not yet taken held (the last pass that scheduled any holder, kept across frees) may land under that pass's last-stage write. "on": such a load waits for the device fence store jobs wait on; every other load is submitted at once. "count": every load is submitted at once and those against the rule are counted (loads_violating on the tier telemetry line). "off" (default): no hooks, no counts. Host-only (offload/load_fence.py). |
| `VLLM_TPU_OFFLOAD_PROMPT_TAIL_UNIT` | `""` | Stop a prefill chunk at the prompt's last u-token boundary (128 or 640) and store the recurrent state there in the Raiden host tier as a compact prompt-tail record, so a later prompt with the same prefix resumes past the last full block. Empty disables prompt-tail records. Host-only. |
| `VLLM_TPU_OFFLOAD_TELEMETRY_S` | `60.0` | Offload connector: period in seconds for cumulative host-tier telemetry logs (<= 0 disables). Host-only. |
| `VLLM_TPU_OFFLOAD_TIER_CLASSES` | `False` | Host tier in size classes: one Raiden store for each set of pool regions a group of offloaded caches uses, so an entry moves only the rows its group occupies (offload/tier_classes.py). Local host DRAM tier only. Host-only. |
| `VLLM_TPU_OFFLOAD_TIER_CLASS_RATIO` | `4.7` | Token-blocks held per checkpoint when the tier classes split the byte budget: attention classes hold this many entries per state-class entry. Host-only. |
| `VLLM_TPU_OFFLOAD_TIER_DEMOTE_SUPERSEDED` | `False` | With VLLM_TPU_OFFLOAD_TIER_POLICY=victim and the tier classes: supersede-aware recurrent-state checkpoints (offload/supersede.py). A checkpoint HBM evicts is not stored when a later boundary of the same prefix chain is resident (HBM or tier), and when a request finishes, the older boundaries of its chain that the tier holds are demoted: they still answer lookups, but each class evicts them (KVCacheStore.evict) before any live entry when it needs room. Counters ck_skip_superseded / ck_demote_superseded on the offload-tier telemetry line. Needs a Raiden build with KVCacheStore.evict; refuses VLLM_TPU_OFFLOAD_TIER_SKIP_SUPERSEDED, VLLM_TPU_OFFLOAD_VICTIM_ASYNC and an SLRU evict policy. Host-only. |
| `VLLM_TPU_OFFLOAD_TIER_EVICT_POLICY` | `""` | Host-tier eviction policy layered over Raiden's stock KVCacheStore LRU (offload/slru.py). Empty or "lru" (default): untouched C++ LRU. "slru": scan-resistant Segmented LRU on attention (token-block) classes / flat store. "slru_all": SLRU on all classes (with per-class host tiers, state checkpoints require 2 reuse hits to promote; on a flat store, both enable the single SLRU tracker). 100% lossless; requires no custom tpu_sync wheel. Host-only. |
| `VLLM_TPU_OFFLOAD_TIER_EXCLUSIVE` | `False` | With VLLM_TPU_OFFLOAD_TIER_POLICY=victim: exclusive restore. Once a load from the host tier lands, its local host copy is evicted via KVCacheStore.evict (which erases only unpinned host entries), so the tier does not hold a duplicate of a block HBM now holds; HBM's later eviction stores it again. Needs a Raiden build with KVCacheStore.evict. Host-only. |
| `VLLM_TPU_OFFLOAD_TIER_KEY_ROWS` | `False` | With the tier classes: the compressed-key class keeps only the keys' leading bytes of each page, registering each region as a view of finer rows. Needs a Raiden build that accepts that view. Host-only. |
| `VLLM_TPU_OFFLOAD_TIER_POLICY` | `"write_through"` | Host-tier store policy for the Raiden offloading connector ("write_through" or "victim"). Host-only. |
| `VLLM_TPU_OFFLOAD_TIER_SKIP_SUPERSEDED` | `False` | With VLLM_TPU_MAMBA_PIN_HIT_CHECKPOINT=1 and VLLM_TPU_OFFLOAD_TIER_POLICY=victim: a state checkpoint a request resumed from and passed with a newer checkpoint of its own is skipped by the victim host tier when HBM evicts it (marked at request free in core/mamba_checkpoint_retention.py; peeked in async victim top-up and consumed in offload/victim.py select_victims as victim_superseded). A checkpoint published by a request strictly below its own newest (a shared-prefix junction) is never marked, and a resumed checkpoint not passed by a newer one is unmarked. Default off. Host-only. |
| `VLLM_TPU_OFFLOAD_TIER_SLRU_PROBATION_FRAC` | `0.25` | Fraction of each SLRU-managed host-tier class reserved for probation (strictly in (0, 1); default 0.25 -> 25% probation, 75% protected). Only read when VLLM_TPU_OFFLOAD_TIER_EVICT_POLICY enables SLRU. Host-only. |
| `VLLM_TPU_OFFLOAD_VICTIM_ASYNC` | `0` | With VLLM_TPU_OFFLOAD_TIER_POLICY=victim: N > 0 evicts ahead up to N blocks per pool from the head of the free queue, stores them without waiting, and holds them out of the free queue and prefix cache until each store job is terminal, so allocations take clean blocks instead of evicting and draining a store in the schedule pass. An allocation the free queue cannot hold drains the parked jobs first (synchronous fallback). 0 (default) off. Scheduler-only; device programs unchanged. |
| `VLLM_TPU_OFFLOAD_YOUNG_GUARD` | `"passes"` | With VLLM_TPU_OFFLOAD_TIER_POLICY=victim: when a freed block is old enough for a victim store (either path) to copy it. "passes" (default): pipeline_parallel_size + 2 connector passes since the free. "written": the engine has taken the model output of the pass the block was freed in (or the next one, for a free between passes); the last stage replies only after the copy gate, so every stage's writes of that pass have run, at any number of passes in flight. A young block is skipped, never waited on. Host-only (offload/victim.py, offload/raiden_connector.py). |
| `VLLM_TPU_PD_CONSUMER_DEFER` | `False` | Qwen38Runner on a pure KV consumer whose Raiden PD connector has no save path (kv_role kv_consumer; TPURaidenConnector's no-op wait_for_save and save_kv_layer): wait for the previous step's sampled tokens after the draft launch, as without a KV connector, instead of before it. A producer, kv_both or a connector with a save path keeps the early wait (logged once). Host order only: the same programs with the same inputs. |
| `VLLM_TPU_PD_PROMPT_TAIL` | `0` | Ship only the trailing W prompt tokens (from num_computed_tokens - W) in NewRequestData on kv_consumer decode engines (0=off, >=16 to engage). Host-only. |
| `VLLM_TPU_PIN_WAITING_PREFIX` | `False` | Scheduler: pin the cached prefix of waiting requests at the start of Scheduler.schedule() up to VLLM_TPU_PIN_WAITING_MAX_FRAC of the pool while keeping VLLM_TPU_PIN_WAITING_RESERVE_FRAC free (core/pin_waiting_prefix.py). Default off. Host-only. |
| `VLLM_TPU_PREFIX_DEMOTE_STALE_CHECKPOINT` | `False` | Demote superseded hit-on align-mode Mamba checkpoints to the evict-first end of the cached free-block queue under memory pressure. Host-only. |
| `VLLM_TPU_PREFIX_LOOKUP_LOG` | `False` | Offload connector: one line per request at its first lookup with the HBM and tier hits and what each level held of its blocks (offload/lookup_log.py). Host-only. |
| `VLLM_TPU_QSA_DCP_FINE_PREFIX` | `False` | With blocks split over ranks inside the model (Qwen3.8's main-KV DCP): prefix-cache hits at the hash unit (B) instead of the D*B scheduler block, with copy-on-write of a partially hit block (vllm_torchtpu/__init__.py _patch_vllm_qsa_dcp_fine_prefix_hits). |
| `VLLM_TPU_QSA_DCP_FINE_PREFIX_CONNECTOR` | `False` | With it: keep VLLM_TPU_QSA_DCP_FINE_PREFIX on when the KV connector is a CPU offloading one. Off: any KV connector turns the fine hits off. |
| `VLLM_TPU_QSA_DCP_FINE_PREFIX_SEQ_TAIL` | `False` | With it: at request free, also register partial entries at the hash boundaries inside the request's last block (next turns resuming past the previous output), not only at the prompt's last boundary. |
| `VLLM_TPU_QSA_PREFILL_ACTIVE_PREFIX` | `False` | QSA prefill: inside run_aligned, dispatch active prefix tiers (0, T//4, T//2, T) guarded by starts[-1] without changing the cache (bit-identical, default off). |
| `VLLM_TPU_STAGE3_EARLY_TERMINAL_HOLD_S` | `60.0` | Stage-3 consumer workers under QWEN4_EXP_PD_LOCAL_ADMISSION (distributed/kv_transfer/tpu_connector.py): how long a rank keeps a native receive terminal whose source request ID it has not bound yet (its own submit pass for that load has not run), replaying it once the binding exists; past that the terminal is dropped. 0 drops such a terminal at once. Host-only. |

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

---

## 8. RL Weight Synchronization

See [RL Weight Sync](../user_guide/rl_weight_sync.md) for the full workflow, call order, supported layouts, and prefix-cache invalidation requirements.

| Variable | Default | Description |
| :--- | :--- | :--- |
| `TPU_RAIDEN_DATA_NICS` | `""` | Comma-separated NIC names (e.g. `"eth0"`) forwarded to Ray workers via `TpuPlatform.additional_env_vars`. Read directly inside native `tpu_sync` during NUMA-local NIC discovery because `tpu_sync.WeightSynchronizer` has no Python constructor parameter for a NIC allowlist yet (tracked in [#4341](https://github.com/vllm-project/vllm-torchtpu/issues/4341)). |

### `--additional-config` & `WeightTransferEngine` options

Enable the Raiden backend via `weight_transfer_config=WeightTransferConfig(backend="raiden")`. Runtime defaults for `RaidenWeightTransferEngine` can be set via `--additional-config` (validated at startup in `TpuPlatform.check_and_update_config()` and excluded from the TPU compile cache key) and overridden per call in `init_weight_transfer_engine(init_info)` / `update_weights(update_info)`:

| `--additional-config` key | Type / Default | Description |
| :--- | :--- | :--- |
| `tpu_raiden_rl_auto_h2d` | `bool` (`True`) | When `True`, `tpu_sync` runs H2D automatically on transfer arrival; set `False` for explicit two-phase H2H + H2D (`sync.h2d()` during `update_weights`). |
| `tpu_raiden_rl_parallelism` | `int >= 1` (`4`) | Default parallel stream count per `RaidenWorkerSync` when `init_info` omits `parallelism`. |
| `tpu_raiden_rl_bind_ip` | `str` (`""`) | Explicit bind/advertise IP override when `init_info` omits `bind_ip` (falls back to `get_ip()`). |
| `tpu_raiden_rl_verify_weights` | `bool` (`False`) | Logs bound variable layouts on `init_weight_transfer_engine` and computes per-worker L1 checksums on `update_weights`. |

---

## 9. Prefill/Decode Serving Options (Qwen3.8 configuration)

Host or kernel options of the prefill/decode configuration validated for Qwen3.8. Each defaults to unset or off, which keeps the stock behaviour; a key that changes a compiled program is keyed into the compile cache only when set.

| Variable | Default | Description |
| :--- | :--- | :--- |
| `CMP_TARGET_HARDWARE` | `None` | Process setting the W0 program loader records raw (None when unset) in a stored program's key and compares at load (runner/w0_program.py process_fields). Not set by this package. |
| `MOE_ADAPTIVE_COMBINE_LANDED` | `False` | Fused EP MoE arrival combine (kernels/fused_moe/v2 combine kernel): land the whole arrival buffer in VMEM with a few contiguous DMAs and reduce from there, where it fits, instead of one DMA per arrival row. Bit-identical output. Default off. |
| `MOE_ADAPTIVE_PREFILL_RUNGS` | `False` | Adaptive fused EP MoE: emit the tail-tile height rungs on prefill-sized builds too (a routed expert spans several tiles there, but its last tile still rounds up to a full height). Default off. |
| `TPU_MK_PROGRAM_ROOT` | `""` | q38 W0: root directory used to resolve relative paths in VLLM_TPU_W0_PROGRAM. |
| `TPU_NO_CODE_FUNCTIONS_MAX_TOKENS` | `0` | Disable XLA deduplicated call outlining for static token buckets with size <= limit (0 disables). |
| `TPU_QWEN4_HC_DECODE_UP_T` | `False` | Transposed up-weight operand in fused HC decode kernel. |
| `TPU_QWEN4_HC_DECODE_WIDE_MIN_ROWS` | `0` | Minimum token rows to engage HC wide decode kernel (0 = default MIN_TOKENS). |
| `TPU_QWEN4_HC_UP_ROW_MAJOR` | `False` | Materialize each hyper-connection's input_mix_weight_up with a row-major ({1,0}) device layout at load (runner/utils.py). |
| `VLLM_TPU_ADMIT_OFF` | `0` | High-concurrency decode host-cycle, scheduler, and compiler optimizations (all default-OFF): Max remote-KV admissions run during the engine core's token wait between schedule() passes (0 disables). |
| `VLLM_TPU_ADMIT_OFF_DEFER` | `0` | With VLLM_TPU_ADMIT_OFF and the KV load pacing cap on: while a step is in flight and the waiting head is a fresh async remote-KV load, a schedule pass starts no remote load, so the wait that follows admits the head; after this many such passes with no in-wait admission, passes admit as without it (core/admit_off.py). 0 disables. Host-only. |
| `VLLM_TPU_AFFINITY_API` | `""` | See `envs.py`. |
| `VLLM_TPU_AFFINITY_ENGINE` | `""` | See `envs.py`. |
| `VLLM_TPU_AFFINITY_MAIN` | `""` | Placement hook (worker/cpu_pinning.py affinity_config; all unset by default). A CPU set is a cpulist with "+" between ranges ("24-31+136-143"); a per-rank key holds one set per local rank joined by ";", or one set for every rank. MAIN: every worker thread except raiden's socket threads, applied when the worker process is created and at the end of warmup in place of VLLM_TPU_CPU_PIN's plan. STEP: the step thread alone. RAIDEN: raiden's socket threads, found as they appear. ENGINE / API: the EngineCore (at its start) and the API server (at platform activation); both need MAIN. Host affinity only. |
| `VLLM_TPU_AFFINITY_POOL_WIDTH` | `""` | See `envs.py`. |
| `VLLM_TPU_AFFINITY_STEP` | `""` | See `envs.py`. |
| `VLLM_TPU_AFFINITY_TOPOLOGY` | `""` | TOPOLOGY: the host node CPU lists the sets were written for (";" between nodes); required with any set, and on a host that differs the hook stays off with a log line. POOL_WIDTH: the CPUs each worker is created on (its MAIN set's first whole cores), which sizes the libtpu / XLA thread pools; MAIN replaces it at warmup end. |
| `VLLM_TPU_ARRIVAL_TOUCH` | `False` | Scheduler: on request arrival (Scheduler.add_request), rotate any already-cached unreferenced HBM prefix blocks and resident host-tier offload blocks to the MRU end without modifying ref counts or holding pins (core/arrival_touch.py). Default off. Host-only. |
| `VLLM_TPU_BLOCK_TABLE_STAGE_INC` | `False` | Incremental block-table staging (layers/core/attention_metadata.py): track dirty rows per BlockTable and pack only mutated rows when geometry is unchanged. |
| `VLLM_TPU_BLOCK_TABLE_STAGE_INC_CHECK` | `0` | Compare each of the first N incremental packs with a full pack and raise on any difference (0 = off). |
| `VLLM_TPU_BLOCK_TABLE_UPLOAD_REUSE` | `False` | Metadata walk: reuse the previous step's staged block-table upload when its geometry and contents are unchanged. |
| `VLLM_TPU_CPU_IRQ_DUMP_S` | `0.0` | Rank 0 logs /proc/interrupts and /proc/softirqs (gzip + base64) every N s (0 = off). Read-only, log-only. |
| `VLLM_TPU_CPU_PIN` | `"off"` | Worker CPU pinning mode ("off", "numa", "slice", or "core") + reserve cores + skip CPUs + NUMA page migration + IRQ dump + probe. |
| `VLLM_TPU_CPU_PIN_ENGINE` | `"off"` | Pin EngineCore and API-server processes to the cores worker slices leave free under VLLM_TPU_CPU_PIN=slice ("off", "reserved", or "reserved:<node>"). |
| `VLLM_TPU_CPU_PIN_MIGRATE` | `False` | Move each pinned worker's private pages to its chip's NUMA node (migrate_pages) and prefer that node for the step thread's new allocations (worker/cpu_pinning.py, default off). |
| `VLLM_TPU_CPU_PIN_RESERVE` | `2` | See `envs.py`. |
| `VLLM_TPU_CPU_PIN_SKIP_CPUS` | `""` | CPU list (e.g. "0", "0-23") whose physical cores are omitted from worker slices and the engine reserve while keeping each slice's size. |
| `VLLM_TPU_CPU_PROBE_S` | `0.0` | See `envs.py`. |
| `VLLM_TPU_DEFER_FIN` | `False` | Defer finished-request KV block frees and Request deallocation from update_from_output() to the engine core's message-queue waits. |
| `VLLM_TPU_DEFER_PREV_RESULTS_WAIT` | `False` | Async scheduling: wait for the previous step's sampled-token copy after launching this step's draft rather than before it (sample_tokens). |
| `VLLM_TPU_DRAFT_ASM_AB` | `""` | Optional Draft ASM window switch ("", "0", "1"). Host-only. |
| `VLLM_TPU_DRAFT_ASM_CAP` | `False` | Run each combined draft-one program over min(loop_bucket, capacity) request slots instead of full request capacity (spec_decode/draft_cap.py). Requires VLLM_TPU_DRAFT_ASM_ONE. Compile-keyed. |
| `VLLM_TPU_DRAFT_ASM_CARRY_LOOP` | `False` | Fold draft step 0's carry into the fused draft-loop program (spec_decode/draft_one.py). Requires VLLM_TPU_DRAFT_ASM_FOLD. Compile-keyed. |
| `VLLM_TPU_DRAFT_ASM_CARRY_LOOP_AB` | `""` | Optional Draft ASM stage window switches ("", "0", "1"). Host-only. |
| `VLLM_TPU_DRAFT_ASM_CHECK_STEPS` | `0` | Run the folded Draft ASM programs beside the base path for the first N eligible serving steps and compare outputs (0 = off). Host-only. |
| `VLLM_TPU_DRAFT_ASM_FOLD` | `False` | Draft ASM fold (spec_decode/draft_asm.py): on steady async decode verify steps, fold step-1 seq_lens / tail bonus / rejected into seed, step-1 positions into carry, and the stride-(1+K) substitution source into the fused draft loop. Compile-keyed (hashed). |
| `VLLM_TPU_DRAFT_ASM_ONE` | `False` | Run draft step 0, the hidden/position carry, and the K-1 fused loop steps as one compiled program per loop bucket (spec_decode/draft_one.py). Requires VLLM_TPU_DRAFT_ASM_FOLD. Compile-keyed. |
| `VLLM_TPU_DRAFT_ASM_ONE_AB` | `""` | See `envs.py`. |
| `VLLM_TPU_DRAFT_LOAD_INDEXED_SHARDS` | `False` | Load only safetensors shards whose keys belong to the draft model when an index file is present (model_loader_patches.py). |
| `VLLM_TPU_DRAFT_SEED_DEVICE_INDICES` | `False` | Build int64 seed/gather index vectors on-device from int32 H2D uploads. |
| `VLLM_TPU_DRAFT_SEED_FUSED` | `False` | Async draft seed + input shift/scatter + gather pad as one program (eagle3._async_seed_inputs_impl). |
| `VLLM_TPU_DRAFT_SEED_WARM_ALL` | `False` | Qwen3.8 MTP warm-up (experimental spec_decode/eagle3.py _precompile_draft_seed): a prefill-only drafter also warms the draft seed program at every request count 1..max_num_reqs, the index lengths its device_seed bootstrap can take. Warm-up only: the same programs. |
| `VLLM_TPU_DRAFT_TOP_TOKENS` | `False` | Greedy draft tokens come from the vocabulary-parallel argmax (runner/greedy_top_tokens.py) without gathering full draft logits. |
| `VLLM_TPU_ENVS_FREEZE` | `False` | After warmup, the first read of each variable in a worker stores its value as a module attribute, so later reads skip the lazy parse (freeze_reads). Default off. |
| `VLLM_TPU_FANIN_LATE` | `False` | Read non-output ranks' step RPC replies one call late in MultiprocExecutor.collective_rpc. |
| `VLLM_TPU_FAST_CALL_DROP_GLOBAL_STATE` | `False` | Compile eligible helpers without Dynamo's GLOBAL_STATE guard. |
| `VLLM_TPU_FAST_CALL_GUARD_MEMO` | `""` | Memoize fast-call cache entry per argument signature ("", "0", "1", or "check"). |
| `VLLM_TPU_FAST_CALL_HELPERS` | `False` | The fast-call options also cover helper_compile helpers (their helper-cache backend compiles like "tpu"). |
| `VLLM_TPU_FAST_CALL_LOG_EVERY` | `200` | Log fast-call engagement every N runner steps (0 = off). |
| `VLLM_TPU_FAST_COMPILED_CALL` | `False` | Direct cache-entry dispatch for eligible torch.compile(backend="tpu") helpers. |
| `VLLM_TPU_FUSED_READ_OFFSET_UPDATE` | `False` | Spec decode on hybrid models: scatter post-verify mamba read offsets of all groups in one compiled program. |
| `VLLM_TPU_GC_AT_WAITS` | `False` | Engine core and workers: run due garbage collections while the main thread waits on a message queue or a token copy (runner/gc_at_waits.py). Host-only. |
| `VLLM_TPU_GC_CENSUS` | `""` | Engine core: held-request counts separated by colons or commas ("0:60:90:120"); the first wait at or above each logs a census of the tracked heap and the length of one generation-2 pass. "" is off. Host-only. |
| `VLLM_TPU_GC_FREEZE` | `False` | Engine core: gc.freeze() once the engine core is built, before the busy loop (runner/gc_at_waits.py). Host-only. |
| `VLLM_TPU_GC_GEN2_PERIOD_S` | `0.0` | Engine core: seconds between generation-2 collections run at a message-queue wait; 0 leaves generation 2 to CPython. Host-only. |
| `VLLM_TPU_GC_GEN2_THRESHOLD` | `0` | Engine core: generation-2 threshold set with the freeze; 0 keeps CPython's. Host-only. |
| `VLLM_TPU_GC_UNTRACK_TOKEN_LISTS` | `False` | Engine core: untrack a request's prompt and all-token lists when the Request is built. Host-only. |
| `VLLM_TPU_GC_WORKER` | `0` | Worker lockstep generation-2 GC period in steps (0 disables policy). |
| `VLLM_TPU_GC_WORKER_LOG` | `False` | Install worker GC counters and periodic stats logging without changing GC policy. |
| `VLLM_TPU_GDN_SEED_COPY_PACKED` | `False` | Upload a step's mamba seed-copy index tensors in one H2D per dtype and take device views, instead of one upload per tensor (host-only). |
| `VLLM_TPU_GDN_SEED_COPY_PACKED_CHECK` | `0` | Compare packed device views with per-tensor host arrays for the first N packed crossing steps and raise on any mismatch (0 = off). |
| `VLLM_TPU_GDN_WINDOW_LOG` | `False` | Pooled GDN with MTP: keep the state after verify window position 0 in checkpoint block 0 and log draft positions 1..K in that block's spare rows; the runner copies checkpoint 0 and migrates the read offset on block crossings. |
| `VLLM_TPU_GIL_SWITCH_INTERVAL_US` | `0` | sys.setswitchinterval in every vLLM process, in microseconds (0: keep Python's 5000). A shorter interval lets a thread waiting for the GIL (the step thread behind a host-side helper) take it sooner. |
| `VLLM_TPU_GLUE_FOLD` | `False` | Fold async spec step integer glue (post-verify read offsets + rejected count + bonus; draft source assembly + pad; cross-step subtract; substitution + draft extraction) into four compiled programs (runner/glue_fold.py). Single-chunk async spec steps only. |
| `VLLM_TPU_GLUE_FOLD_CHECK` | `0` | With VLLM_TPU_GLUE_FOLD: run the stock ops on copies for the first N folded steps and log mismatch counts once (must be 0). |
| `VLLM_TPU_HD_REQVEC` | `False` | Vectorize per-request input-preparation, async substitution, and previous-results commit loops when batch size >= 48. |
| `VLLM_TPU_HD_STAGE_CPU` | `False` | Keep CPU samples only in RunnerStageTiming.stage, skipping per-stage TpuEvent pairs. |
| `VLLM_TPU_HOST_LEAN` | `False` | Reuse cached device token-padding masks and skip redundant mask writes and CPU tensor indexing in vocab-shard verification. |
| `VLLM_TPU_HXS_VERIFY_FUSE` | `"0"` | "1": the VPS fallback verify's glue gathers run packed (one candidate-row gather, one parameter gather per index vector, int32 flag math and accept-length sums); bitwise identical. |
| `VLLM_TPU_INBUILD` | `False` | Qwen3.8 decode (models/qwen4_exp/experimental/runner/inbuild_seed.py): a GDN block-edge crossing step builds its seed-copy plan with numpy over the mamba groups' host block tables; the uploads, shapes and compiled calls are Qwen38Runner._collect_mamba_state_seed_copies' own. Host-only. |
| `VLLM_TPU_INBUILD_CHECK` | `0` | Every N-th crossing step under VLLM_TPU_INBUILD also runs the collector's loop up to its upload operands and compares the two call lists exactly (a mismatch dispatches the collector's list); 0 is off. Host-only. |
| `VLLM_TPU_L4_SAMP_FB_ORDER` | `False` | Skip the redundant top-k candidate check on the VPS fallback path where fallback eligibility decides VPS routing. Host-only. |
| `VLLM_TPU_L4_SAMP_SNAP` | `False` | Cache per-batch VPS verify host-built inputs across steady decode steps. Host-only. |
| `VLLM_TPU_L4_VPS_STATS_ASYNC` | `False` | Copy VPS_FALLBACK stats counters to host non-blockingly behind an event. Host-only. |
| `VLLM_TPU_L6_AB_CLASSES` | `2` | See `envs.py`. |
| `VLLM_TPU_L6_AB_CONFIRM` | `16` | See `envs.py`. |
| `VLLM_TPU_L6_AB_DIR` | `""` | See `envs.py`. |
| `VLLM_TPU_L6_AB_PERIOD_MS` | `0` | q38 L6-HOST step-time host levers (core/l6_ab.py; resolved once per process, read per step, never at trace time). A lever value is 0 / 1 / ab:<classes>: the A/B window clock (period in ms, or a step count; set one), the class count, the lockstep confirm distance D (steps) and the lockstep fingerprint directory. |
| `VLLM_TPU_L6_AB_STEPS` | `0` | See `envs.py`. |
| `VLLM_TPU_L6_ADAPT_CARRY` | `""` | Merged post-forward/carry + Qwen4 adapter step-inputs program (runner/adapt_carry.py): runs subtract/substitute/extract and fused_step_inputs as one compiled program and reuses steady-state row-map scalars and n-gram windows. An L6 lever: 0 / 1 / ab:<classes>. |
| `VLLM_TPU_L6_ADAPT_CARRY_CHECK` | `0` | See `envs.py`. |
| `VLLM_TPU_L6_AOT_SKIP` | `""` | Lever aotskip (compilation/l6_aotskip.py): toggle AOT artifact per-call guard checks per l6_ab window (0 / 1 / ab:<classes>; host-only). |
| `VLLM_TPU_L6_AOT_SKIP_CHECK` | `0` | See `envs.py`. |
| `VLLM_TPU_L6_CARRY_LEAN` | `""` | Lean decode-carry host check and in-place record using STEADY's reorder verdict (runner/l6_carry_lean.py). An L6 lever: 0 / 1 / ab:<classes>. |
| `VLLM_TPU_L6_CARRY_LEAN_CHECK` | `0` | See `envs.py`. |
| `VLLM_TPU_L6_CHECK_STEPS` | `0` | Bound every L6 lever's CHECK mode to the first N worker steps (0 = unbounded). |
| `VLLM_TPU_L6_DECODE_CARRY` | `""` | Steady-state decode carry for async speculative decode (runner/decode_carry.py): skips input_ids/positions/seq_lens uploads and reuses steady index uploads. An L6 lever: 0 / 1 / ab:<classes> (core/l6_ab.py). |
| `VLLM_TPU_L6_DECODE_CARRY_CHECK` | `0` | See `envs.py`. |
| `VLLM_TPU_L6_ENGINE_ALLOC_FAST` | `""` | Lever engalloc (core/l6_engine_alloc.py): quiet decode calls of KVCacheManager.allocate_slots / cache_blocks skip the per-group walk in the engine core (0 / 1 / ab:<classes>, read per schedule). |
| `VLLM_TPU_L6_ENGINE_ALLOC_FAST_CHECK` | `0` | See `envs.py`. |
| `VLLM_TPU_L6_FENCE_SKIP` | `""` | Skip recording _record_input_staging_fence when no non-blocking H2D upload occurred since the previous fence site (runner/l6_fskip.py). An L6 lever: 0 / 1 / ab:<classes> (core/l6_ab.py). |
| `VLLM_TPU_L6_MK_CTX` | `""` | Levers mkctx / mkthin (runner/l6_mk.py): host trims for MK whole-step driver contexts and single-partition torch_tpu split-executable dispatch (0 / 1 / ab:<classes>). |
| `VLLM_TPU_L6_MK_CTX_CHECK` | `0` | See `envs.py`. |
| `VLLM_TPU_L6_MK_THIN_TT` | `""` | See `envs.py`. |
| `VLLM_TPU_L6_MK_THIN_TT_CHECK` | `0` | See `envs.py`. |
| `VLLM_TPU_L6_PREP_SHORT` | `""` | Short _prepare_inputs path for carried steady steps (runner/l6_prep_short.py). An L6 lever: 0 / 1 / ab:<classes> (core/l6_ab.py). |
| `VLLM_TPU_L6_PREP_SHORT_CHECK` | `0` | See `envs.py`. |
| `VLLM_TPU_L6_SEED_SPEC` | `False` | Stage canonical block-edge GDN seed copies speculatively without waiting on the previous step's sampled-token D2H copy. |
| `VLLM_TPU_L6_STEADY_STEP` | `""` | Steady-step fast path (runner/l6_steady.py): reuses attention metadata, reorder/chunk count, upstream reorder no-op, and adapter block tables on unchanged decode steps. An L6 lever: 0 / 1 / ab:<classes> (core/l6_ab.py). |
| `VLLM_TPU_L6_STEADY_STEP_CHECK` | `0` | See `envs.py`. |
| `VLLM_TPU_L6_TOKEN_LISTS` | `""` | Convert async-copied token rows to Python lists once and share between get_output and _modify_prev_results (runner/tpu_runner_async_output.py). An L6 lever: 0 / 1 / ab:<classes> (core/l6_ab.py). |
| `VLLM_TPU_L6_TOKEN_LISTS_CHECK` | `0` | See `envs.py`. |
| `VLLM_TPU_LAND_PACE` | `""` | q38 SVGAP-3 LAND-PACE (models/qwen4_exp/experimental/land_pace.py), engine core of a staged PD consumer with QWEN4_EXP_PD_LANDX_DEFER_REPACK: "<budget_tokens>[:<max_hold_steps>]". Empty / unset / "0" is off. |
| `VLLM_TPU_LOG_POST_WARMUP_COMPILES` | `False` | Log one WARNING per torch.compile compile after warmup (runner/compile_watch.py). |
| `VLLM_TPU_LOG_STEP_BUCKETS` | `0` | Log each rank's cumulative model-step counts by padded token bucket every N steps (0 disables; runner/step_buckets.py). |
| `VLLM_TPU_MAMBA_CHECKPOINT_RETENTION` | `False` | Scheduler: pin Mamba "align" prefix-cache checkpoints until their request is freed and free them after its KV (core/mamba_checkpoint_retention.py). Default off. Host-only. |
| `VLLM_TPU_MAMBA_PIN_HIT_CHECKPOINT` | `False` | Scheduler: the Mamba checkpoint a request resumed from stays pinned with its own checkpoints until the request is freed, then leaves after its KV; also enables checkpoint retention on its own (core/mamba_checkpoint_retention.py). Default off. Host-only. |
| `VLLM_TPU_MOE_DECODE_AR_H8_MIN_ROWS` | `0` | MFC-AR: fused MoE decode buckets with at least this many rows (a multiple of 16 in [16, 256]; 0 / unset disables) emit the kernel's bf16 partial and reduce it outside the kernel via H8 or XLA psum (controlled by VLLM_TPU_MOE_DECODE_AR_REDUCE). |
| `VLLM_TPU_MOE_DECODE_AR_REDUCE` | `""` | See `envs.py`. |
| `VLLM_TPU_MTP_DRAFT_DECODE_ROWS` | `False` | With VLLM_TPU_MTP_DRAFT_ROWS: run a decode-row step-0 program when request count fits within decode_rows_count(T, K + 1). |
| `VLLM_TPU_MTP_DRAFT_PADDING_MASK` | `False` | With TPU_MOE_SKIP_PADDED_TOKENS: write the MoE padding mask for draft row-evaluated forwards before launching them. |
| `VLLM_TPU_MTP_DRAFT_ROWS` | `False` | MTP draft step 0 on a draft declaring `supports_draft_rows`: evaluate only at each request's last token. |
| `VLLM_TPU_MTP_DRAFT_SKIP_INDEXER_WRITES` | `False` | MTP draft attending shared selection: skip indexer cache writes in draft. |
| `VLLM_TPU_NEWREQ_BLKARR` | `False` | Ship NewRequestData.block_ids across pickle as a single int32 buffer. |
| `VLLM_TPU_NEWREQ_REFRESH_SKIP` | `False` | Skip the unread sampling-metadata rebuild in the TPU runner's InputBatch.refresh_metadata (runner/newreq_refresh.py). |
| `VLLM_TPU_PADDING_STATE_BEFORE_ARM` | `False` | TPUModelRunner.load_model creates the MoE padded-row state (TokenPaddingState) right after the target loads, before the model adapter's bind_model and arm_runner_models arm the fused MoE decode kernel, so FUSED_MOE_DECODE_KERNEL_PADDING_MASK can take over the padded rows' masks (it declines when no state exists at arming). Changes the armed MoE decode programs only with the padding mask on; keyed in _tpu_compile_env_factors() only when set. |
| `VLLM_TPU_PAM_INCR` | `False` | Compatibility alias for VLLM_TPU_BLOCK_TABLE_STAGE_INC (unified row-incremental block-table staging in attention_metadata.py). |
| `VLLM_TPU_PAW_SKIP_FULL` | `False` | PrefixAwareScheduler: skip the warmth scoring (one prefix-cache lookup per waiting request, every step) when no seat is free and the whole queue fits the window; the admission order is unchanged. |
| `VLLM_TPU_PEER_REPLAY_CLAIMS` | `False` | Enable dynamic claim-based peer replay scheduling during parallel precompile. |
| `VLLM_TPU_PEER_REPLAY_GROUPS` | `False` | Group same-host ranks by graph fingerprint during static snake-deal peer replay so ranks only wait on peers tracing the same subgraph. |
| `VLLM_TPU_PINNED_TOKEN_COPY` | `False` | Copy sampled tokens into reused pinned host buffers instead of a fresh pageable tensor every step (runner/tpu_runner_async_output.py). |
| `VLLM_TPU_PIN_WAITING_MAX_FRAC` | `0.35` | Max fraction of the KV block pool that waiting-prefix pins may hold; must be in [0, 1]. Default 0.35. |
| `VLLM_TPU_PIN_WAITING_RESERVE_FRAC` | `0.25` | Minimum fraction of the KV block pool kept free for active scheduling (pins are released latest-queued first to maintain it); must be in [0, 1]. Default 0.25. |
| `VLLM_TPU_PLE_HOST_PREFETCH` | `False` | Host PLE on the first pipeline stage: a step whose inputs are host tokens hashes its n-gram ids on the host, gathers and uploads the rows before the forward is dispatched, and the PLE layer takes them without the ids copy (models/qwen4_exp/experimental/runner/ple_prefetch.py). Host-only. |
| `VLLM_TPU_PLE_HOST_PREFETCH_CHECK` | `0` | Compare the first N prefetched id tensors with the device's ids; a mismatch turns the prefetch off. |
| `VLLM_TPU_PLE_UNIFORM_COND` | `False` | Device-side jax.lax.cond branch to uniform_window_conv in pooled PLE. |
| `VLLM_TPU_POSTFWD_FUSED` | `False` | Fuse deferred rejected-draft subtraction, placeholder substitution, and draft-token extraction into one compiled program per chunk. |
| `VLLM_TPU_PREPROC_IN_WAIT` | `0` | Max defer budget (ms) to gate EngineCore.preprocess_add_request block hashing into the engine core's token waits (0 disables). |
| `VLLM_TPU_PROMPT_TOKEN_ARRAY` | `False` | Engine core: a new request's prompt reaches the workers as an int32 array instead of a list (core/prompt_token_array.py). Host-only. |
| `VLLM_TPU_PROPOSE_DEVICE_CONSTANTS` | `False` | MTP propose: upload per-request-count constants once and reuse them. |
| `VLLM_TPU_QSA_BF16_REDUCE_PRECISION` | `False` | Request-sharded decode indexer selection under main-KV DCP (O1s). Qwen4-exp QSA: round to BF16 with lax.reduce_precision instead of the integer bit trick so XLA fuses the rounding into neighbouring ops. |
| `VLLM_TPU_QSA_DECODE_REQUEST_SHARD` | `False` | See `envs.py`. |
| `VLLM_TPU_QSA_DECODE_REQUEST_SHARD_MIN_ROWS` | `0` | Minimum token rows for O1s request-sharded decode selection (0 = no gate). |
| `VLLM_TPU_QSA_DECODE_RPA_FETCH` | `""` | Batched RPA KV fetch mode with compact schedule ("" default, "fast"). |
| `VLLM_TPU_QSA_DECODE_RPA_UNION_O1S` | `0` | Union KV tile in tokens for O1s target decode RPA (0 = off). |
| `VLLM_TPU_QSA_INDEXER_BALANCED_SHARD` | `False` | With VLLM_TPU_QSA_INDEXER_TOKEN_SHARD (main-KV layouts, shards wider than request slots): balance shards across TP ranks by round-robining short verify requests from longest context (bitwise exact, default off). |
| `VLLM_TPU_QSA_MAIN_PAD_TILE` | `False` | Pad whole-row main KV writes to 128-row tiles (padded rows invalid, page len(pool)) so non-multiple-of-128 writes (e.g., MTP draft 32/96 rows) take the tiled writer kernels instead of the XLA scatter fallback. |
| `VLLM_TPU_QWEN4_PP_NO_RESIDUAL` | `False` | qwen4_exp pipeline stages before the last return their hidden states without a residual: the forward writes no [T, hc *hidden] zero residual (zeros_like), and the hand-off (pp_ring / pp_wave end_forward) sends the hidden states as they are instead of adding that zero residual. Default off. |
| `VLLM_TPU_REASONING_COUNT_FAST` | `False` | API server: count a finished stream's reasoning tokens from the counting engine's feed and finish only, without building its deltas (core/reasoning_count_patch.py). Same count. |
| `VLLM_TPU_REASONING_COUNT_SKIP_TOOLS` | `False` | API server: count a streamed response's reasoning tokens without re-parsing its tool calls (core/reasoning_count_patch.py). The full re-parse is quadratic in tool-argument length and freezes the server. |
| `VLLM_TPU_RPA_SCHEDULE_HBM_O1S` | `False` | Type RPA schedule arrays as HBM on the O1s target attend path. |
| `VLLM_TPU_S3_REGISTER_AHEAD_CLIP` | `False` | Stage-3 register-ahead (TPU_RAIDEN_STAGE3_REGISTER_AHEAD) clips each token group's block table to the pages the computed tokens cover before it publishes the send, as vLLM's finish clips its tables. Without it, a prompt whose computed prefix ends on a page boundary carries the page the speculative lookahead slot opened, and the send is refused as incomplete. Host-only (scheduler side). |
| `VLLM_TPU_S3_SUBMARKS` | `False` | Diagnostic sub-marks for Stage-3 KV load submit phases (distributed/kv_transfer/stage3_async.py; host-only). |
| `VLLM_TPU_SAMPLING_COPY_FULL` | `False` | Copy full fixed-length 1-D sampling parameter buffers in InputBatch instead of [:num_reqs] slices (runner/sampling_copy_full.py). |
| `VLLM_TPU_SAMPLING_PARAMS_REUSE` | `False` | Reuse padded per-request temperature / top-k / top-p uploads while their values repeat (tpu_runner._build_padded_sampling_params). |
| `VLLM_TPU_SEEDED_SAMPLING` | `False` | Seeded sampling (runner/seedfix.py; default off): a request with its own SamplingParams.seed is admitted (tpu_platform.validate_request) and its rows draw their uniforms from its per-request generator (input_batch.generators), overwriting their slices of the shared draws, so its output is reproducible by seed (except under VLLM_TPU_VPS_DRAWS=candidate, where exact-tie fallback rows read the shared uniform and in-range rows depend on verify route); unseeded rows read the same uniforms as without it. Off: seeded requests are rejected at admission, as before. Host-only (eager overlay; no compiled program changes): in _TPU_COMPILE_ENV_IGNORED. |
| `VLLM_TPU_SEGMENT_TOKENIZE` | `False` | API server: tokenize a prompt by its chat-template segments with a cache of segment tokenizations (segment_tokenize.py); multi-turn prompts then re-tokenize only their new segments. |
| `VLLM_TPU_SEGMENT_TOKENIZE_CACHE_TOKENS` | `33554432` | Token budget of that cache (~12 B/token: id pointers plus piece text). |
| `VLLM_TPU_SEGMENT_TOKENIZE_VERIFY` | `False` | Shadow-check segment tokenization against the full path on every request (logs mismatches, serves the full result). |
| `VLLM_TPU_SERIALIZE_COPY_WAIT` | `False` | Let only one thread synchronize a sampled-token copy at a time (the async-output thread and the deferred previous-results wait share one). |
| `VLLM_TPU_SPEC_TAIL_COMPILED` | `False` | Compile the async spec-decode substitution tail into one steady-decode program (read by spec_decode/draft_asm.py and Qwen38Runner). |
| `VLLM_TPU_SPEC_TAIL_REJ_PAD` | `False` | Pad async spec_num_rejected to max_num_reqs so downstream substitution sees a fixed rejected-count shape across request counts. |
| `VLLM_TPU_SPEC_VERIFY_PRECOMPILE_FULL_DRAFT_MAX_SEQS` | `0` | Extend VPS served-only precompile with full-draft (n*(K+1)) buckets up to N requests beyond VLLM_TPU_SPEC_VERIFY_PRECOMPILE_MAX_SEQS (0=off). Host-only. |
| `VLLM_TPU_SPEC_VERIFY_PRECOMPILE_MAX_SEQS` | `0` | Cap request buckets precompiled in _precompile_rejection_sampler (0=no cap); request buckets above the cap compile lazily if encountered at serving time. |
| `VLLM_TPU_SPEC_VERIFY_PRECOMPILE_SERVED_ONLY` | `False` | Precompile only the served VPS verify path (at its in-range F=0 width) during rejection-sampler warmup; non-VPS or F>0 paths compile lazily if encountered at serving time. |
| `VLLM_TPU_SPLIT_DIRECT_CALL` | `False` | Every TorchTPU-compiled graph calls its split GraphModule and compiled pieces' forward directly when no nn.Module hook could run (compilation/split_direct_call.py). |
| `VLLM_TPU_STAGED_WALK_CLASS_GATHER` | `False` | Staged walk: one gather per mamba geometry class instead of per group. |
| `VLLM_TPU_STAGE_ENTRIES_CACHE` | `False` | Cache the per-group (block table, width) list built by the staged metadata walk instead of re-walking every KV cache group each step. |
| `VLLM_TPU_STAGE_TIMING_OFF` | `False` | Disable runner stage timing completely (no TpuEvent.record() even with a KV connector sink). |
| `VLLM_TPU_STAGE_TIMING_ONLY_WITH_SINK` | `False` | Record stage-timing device events only when a KV connector consumes them. |
| `VLLM_TPU_VERIFY_ASYNC` | `False` | q38 SVGAP-3 VERIFY-ASYNC (models/qwen4_exp/experimental/verify_async.py): staged decode landing verify (QWEN4_EXP_PD_VERIFY_SPLIT_KEYS) copies its read-back outputs to host non-blocking and compares/logs on a verify thread. |
| `VLLM_TPU_VERIFY_FUSED` | `False` | Non-greedy spec verify as one program (tpu_runner._verify_fused_impl). |
| `VLLM_TPU_VERIFY_SHARD_TOPK` | `0` | Spec verify on vocabulary-shard candidates (runner/vocab_shard_verify.py). Unit: candidates per TP shard per row. 0 = off; valid active values are >= 2 (up to the per-rank vocab shard size), and steps qualify when every request samples greedily or with 1 <= top_k < width. |
| `VLLM_TPU_VFY_WARM_ALIAS` | `False` | Warm VFY-ONE seed programs with serving's draft_lengths tensor aliasing. Host-only. |
| `VLLM_TPU_VPS_DRAWS` | `"full"` | VPS uniform draw mode: "full"/"vpbx" (full-vocab draws gathered at candidate IDs) or "candidate"/"vpb" (per-candidate draws). |
| `VLLM_TPU_VPS_FALLBACK_ROWS` | `0` | Maximum per-chunk rows served by the VPS per-row full-vocab fallback (0 disables the fallback). |
| `VLLM_TPU_VPS_FUSED_READ_OFFSETS` | `False` | Fold Mamba read-offset scatter operand computation into the VPS verify compiled program. |
| `VLLM_TPU_VPS_INGRAPH_RNG` | `False` | Compute VPS uniform draws in-graph from a device int32 counter instead of eager torch.rand programs. |
| `VLLM_TPU_VPS_STATS_EVERY` | `1000` | Log VPS_FALLBACK stats every N fallback chunks (0 disables). Host-only. |
| `VLLM_TPU_VPS_TOPK_CUTOFF` | `False` | Replace the 32-step float32 bisection in VPS candidate top-k masking with a single descending top-k cutoff (bitwise identical). |
| `VLLM_TPU_VPS_TOPK_KEYS` | `False` | Use tie-free int32 key top-k in VPS local candidate preselection for bf16 logits (exact match to stable descending sort). |
| `VLLM_TPU_VPS_VERIFY` | `False` | Vocab-parallel speculative-decode verify (VPS): keep per-rank vocab shards of target logits and exchange top-KC candidates across TP ranks instead of all-gathering full logits. |
| `VLLM_TPU_VPS_VFY_ONE` | `False` | Fuse local logit selection, local LM head, VPS verify, folded read offsets, and stats accumulation into one compiled program (0=off, 1=verify+RO, 2=also fold drafter seed when supported). Compile cache keys on bool(val). |
| `VLLM_TPU_VPS_WARM_DRAWS` | `0` | Rounds of scratch uniform draws issued during VPS precompile to warm torch_tpu's eager RNG programs (0 disables). Host-only. |
| `VLLM_TPU_W0` | `""` | q38 W0 (runner/w0_step.py): whole-step decode megakernel ("shadow" or "serve", optional comma-separated key=value pairs). Unset, empty, or 0: off. |
| `VLLM_TPU_W0_DRY_BOUND_MS` | `1000.0` | q38 W0: wall-time bound in ms for a serving shadow step's dry run. |
| `VLLM_TPU_W0_MARKER_DIR` | `"/tmp/vllm_tpu_w0_markers"` | q38 W0 serve mode: directory holding per-rank persistent failure markers. |
| `VLLM_TPU_W0_MIN_LIVE` | `33` | q38 W0: minimum live request count routed to W0 (1..64; default 33). |
| `VLLM_TPU_W0_MIN_LIVE_32` | `8` | q38 W0: the fewest live requests of a 32-slot program step, 1 to 32; unset: 8. |
| `VLLM_TPU_W0_PLANT_COMPILE_FAILURE` | `-1` | q38 W0 test switch: TP rank whose compile raises a planted failure (-1: off). |
| `VLLM_TPU_W0_PLANT_FAULT` | `""` | q38 W0 serve-mode test switch: "<rank>:<class>:<served step>". |
| `VLLM_TPU_W0_PROGRAM` | `""` | q38 W0: JSON manifest describing the external StepServe artifact to bind; unset binds TestDoubleProgram. |
| `VLLM_TPU_W0_PROGRAM_32` | `""` | q38 W0: a second program file, a 32-slot key (128 rows) served beside VLLM_TPU_W0_PROGRAM's 64-slot one: a step of VLLM_TPU_W0_MIN_LIVE_32 to 32 live requests runs the 32-slot program in the 128-row bucket, a step of 33 to 64 the 64-slot program (runner/w0_step.py DualW0, core/w0_core.py programs_of). Unset or empty: one program. |
| `VLLM_TPU_W0_SERVE_UNWALKED` | `False` | q38 W0: allow serving a program whose snapshot has not passed the walk. |
| `VLLM_TPU_WARMED_SUBSTITUTE_SOURCE` | `False` | Async substitution: pad next_tokens to a precompiled source length. |
| `VLLM_TPU_WARMUP_DROP_FILES` | `""` | Colon-separated cache directories whose regular non-*.lock files local rank 0 removes after a world barrier at the end of warm-up when VLLM_TPU_WARMUP_HOST_RELEASE=1 (worker/host_release.py). Host-only. |
| `VLLM_TPU_WARMUP_HOST_RELEASE` | `False` | Emit per-rank HOSTRELEASE memory diagnostics around load and warm-up, collect garbage before releasing post-load host heap, and enable VLLM_TPU_WARMUP_DROP_FILES cleanup (worker/host_release.py). Host-only. |
| `VLLM_TPU_WARM_SPEC_LOGITS_LENGTHS` | `True` | Precompile compute_selected_logits under no_grad and at spec-verify logits lengths (num_tokens_paddings up to max_num_reqs* (K + 1)). |
