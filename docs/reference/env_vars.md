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
| `TPU_PRECOMPILE_PEER_REPLAY` | `False` | With `TPU_PARALLEL_PRECOMPILE`, each compile range is compiled by one rank of the host and replayed by the others from vLLM's compile cache. Requires the compile cache: startup fails with `VLLM_DISABLE_COMPILE_CACHE=1` (point `VLLM_CACHE_ROOT` at a temporary directory for a cold start with nothing kept across runs), and with `VLLM_USE_MEGA_AOT_ARTIFACT=1` (a rank warm-started from the mega artifact would skip the rank-dependent compile agreement below). A rank waits up to `TPU_PRECOMPILE_PEER_WAIT_S` for a range's owner to save it. An owner that compiles a range but cannot save it (a failed save, nothing serializable) leaves a `<key>.failed` marker in its compile cache dir, and the waiting ranks then compile the range at once, so the wait only runs out for an owner that died. Markers from an earlier run are ignored. A graph that calls a rank-dependent op (`vllm::sequence_parallel_chunk_impl`, which sequence-parallel MTP and prefill call, or a custom op whose schema name starts with a prefix a model passed to `graph_fingerprint.mark_rank_dependent`) is never replayed across ranks: its fingerprint carries the rank, so every rank compiles every range of it without waiting for an owner, and the ranks then take a MIN all-reduce of their result on a CPU group (the world group, or this stage's TP group under pipeline parallelism), so one rank's failed compile fails every rank. A rank whose ranges are all in vLLM's compile cache takes part too: it loads each range in the same compile pass and joins the same all-reduce. Such a graph always records its rank-salted fingerprint, also with this variable off, and `load` replays its artifact only if that fingerprint matches the rank: an artifact from a cache written before this rule (a peer's artifact hard-linked into this rank's dir, or one without a fingerprint) is compiled once more and overwritten, with peer replay on or off. A rank-dependent graph that gets fingerprint `None` (below) is never shared, so `load` replays its own artifact. A graph with a rooted or point-to-point collective, or a process group that neither `parallel_state` nor `c10d` resolves, gets fingerprint `None`, so every rank compiles it and logs one `Could not fingerprint graph` warning. Set `additional_config={"peer_replay_scheduler": "claims"}` to use atomic `O_EXCL` claim files under `<cache_hash>/peer_claims/<run_id>/<prefix>/<fingerprint[:24]>/<call_id>/` (list scheduling over same-fingerprint peers, with no collective required; stale run directories older than 24 h are pruned on first use of each cache root and current-run claim files remain in the cache dir) instead of the `"static"` snake deal (which will be removed once `"claims"` is validated across PP and DP/TP1 topologies). Note: `<cache_hash>` includes `cache_config.num_gpu_blocks`; on dense DP without EP, each DP engine sizes `num_gpu_blocks` independently, so engines that measure different block counts land in different `<cache_hash>` directories and share neither claims nor artifacts unless `--kv-cache-memory-bytes` is pinned. A graph whose collectives all use one process group includes that group's ranks in its fingerprint so only ranks in the same subgroup share it; under the `"static"` scheduler, waiting ranks that see only another subgroup's artifact or failed marker elect one owner under `<cache_hash>/peer_claims/<run_id>/static/<prefix>/`. |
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
| `OPENCV_FFMPEG_THREADS` | `""` | OpenCV's own FFmpeg decoder and frame-converter thread count for video inputs. When unset, captures open with `min(16, available CPUs)` threads; a set value wins. |
| `VLLM_TPU_ONE_PASS_VIDEO_DECODE` | `False` | Opt-in. Reads an OpenCV-decoded video once when its sampled frames end at the header's last frame, skipping upstream's seek-to-end frame-count check on honest constant-rate clips. Long variable-rate or over-counting clips are then read again, up to twice the decode time. |
| `TPU_VISIBLE_DEVICE_PATHS` | `""` | Orchestrator input injected by bare-metal Kubernetes TPU device plugins (comma-separated `/dev/vfio/*` paths). Cleared inside worker processes when multiple ranks share a host, more than one path is listed, or `VLLM_TPU_DEVICE_ORDER`, `TPU_LOCAL_RANK_OFFSET`, or `DEBUG_TPU_LOCAL_RANK_OFFSET` is set so per-rank `TPU_VISIBLE_CHIPS` binding takes effect. |
| `LWS_LEADER_ADDRESS` | `""` | Orchestrator input injected by Kubernetes LeaderWorkerSet (LWS) giving the leader pod DNS address. Used to derive pod DNS names for colon-free slicebuilder addresses on IPv6 slices; when set, GCE metadata is not queried for the node name or worker ID. |
| `LWS_WORKER_INDEX` | `None` | Orchestrator input injected by Kubernetes LeaderWorkerSet (LWS) giving the 0-indexed pod ordinal within the replica group. Used as the worker ID when `TPU_WORKER_ID` is unset, to order Ray hosts when the `ray.io/tpu-worker-id` label is missing and `LWS_LEADER_ADDRESS` is set, and to derive the local pod's colon-free DNS name on IPv6 LWS slices. |
| `TPU_WORKER_HOSTNAMES` | `""` | Orchestrator input giving the comma-separated, peer-resolvable hostnames of every host in the slice, in `TPU_WORKER_ID` order. On IPv6 slices, each host publishes its own entry (`TPU_WORKER_HOSTNAMES[TPU_WORKER_ID]`) as its colon-free slicebuilder host when it resolves to a non-loopback address. It is tried after the LWS pod DNS name and before the local FQDN/hostname and reverse DNS. |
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
| `TPU_PCP_TOPOLOGY_AWARE_MESH` | `True` | Orders Prefill Context Parallel (`PCP`) ranks along adjacent ICI torus neighbors to minimize ring hop count. |
| `USE_TPU_PCP_MANAGER` | `False` | Temporary rollout switch (removed once `PcpManager` replaces the legacy PCP path in #3733) that runs context parallelism through `PcpManager`. Selects `HeadTailPcpShardingPlan` on sparse MLA models (see [PCP with PCP manager](../user_guide/parallelism.md#pcp-with-pcp-manager); rejects KV connectors, PP, DP, and speculative decoding) or `InterleavedPcpShardingPlan` on non-MLA models (`PCP > 1`, `DCP = 1`, `--cp-kv-cache-interleave-size` dividing `512` and the KV page size, at least one `512`-multiple compile size, `--language-model-only` for multimodal models; supports KV connectors and `MTP` with `num_speculative_tokens=1`, accepts PP and DP at validation (PCP with expert-parallel DP fails at startup, and PCP with PP fails at startup until a TPU integration test covers multi-device pipeline stages), and rejects other speculative decoding or `num_speculative_tokens > 1`; leave headroom in `--gpu-memory-utilization` for streaming attention/GDN scratch buffers). Both plans reject LoRA and pooling models. |
| `TPU_PCP_KV_WORKSPACE_TOKENS` | `1048576` | With `USE_TPU_PCP_MANAGER=1` on sparse MLA models (`HeadTailPcpShardingPlan`), the context tokens one forward's prefills may gather; a step that needs more runs as several forwards. Must be at least `--max-model-len`. |
| `TPU_PCP_KV_CHUNK_TOKENS` | `65536` | With `USE_TPU_PCP_MANAGER=1` on sparse MLA models (`HeadTailPcpShardingPlan`), the context tokens each all-gather moves. |
| `TPU_DCP_MLA_TOPK_CAP` | `0` | Caps top-k selection per Decode Context Parallel (`DCP`) rank in Sparse MLA (`0` disables cap). |
| `TPU_GREEDY_TOP_TOKENS` | `False` | Opt-in. Steps whose requests are all greedy, with no logprobs, structured outputs, request below `min_tokens`, or `repetition_penalty`, take the vocabulary-parallel argmax (`LogitsProcessor.get_top_tokens`) instead of gathering the full logits. Model load fails with `NotImplementedError` when no module holds an `lm_head` and a `logits_processor` with `get_top_tokens`, when the logit scale is not positive, when `compute_logits` does more than one `logits_processor(lm_head, hidden_states, lm_head.bias)` call returned unchanged (for example `Gemma4ForConditionalGeneration` with `suppress_tokens`), or under expert-parallel data parallelism with a tensor-parallel LM head. |
| `TPU_DP_VOCAB_PARALLEL` | `False` | Opt-in. Shards the input embedding and lm_head over every DP x TP rank (the EP group) instead of each DP engine's TP group, cutting their HBM per device by DP x. Needs DP with expert parallelism. Under speculative decoding it shards only the embedding, and only with an EAGLE or MTP draft sharded over the TP group (TP > 1) and untied embeddings: the lm_head stays on the TP group there, since a verify step's logits batch exceeds the request bucket its collectives are padded to. Ignored, with a warning, under pipeline or context parallelism, other speculative decoding, LoRA, pooling models, multimodal inputs (`--language-model-only` runs qualify), or `TPU_GREEDY_TOP_TOKENS`. With `{"tpu_decode_fast_paths": {"enabled": true}}` in `--additional-config`, the decode path `embed_rows` (`"off": ["embed_rows"]` in that section leaves it off) sends, in token buckets up to the one that holds `max_num_seqs x (1 + speculative tokens)` tokens per engine, only the embedding rows each rank owns to their engines with one ragged all-to-all over DP, instead of reduce-scattering every engine's mostly-zero partial; the same rows, bitwise at TP > 1. Larger buckets reduce-scatter. The path stays off, with a warning, when an EP MoE kernel's mesh orders the devices other than by rank. |
| `TPU_DCP_LSE_MERGE_A2A` | `False` | Uses all-to-all LSE merge for Decode Context Parallelism when token count is below `TPU_DCP_LSE_MERGE_A2A_MAX_TOKENS` (`64`). |
| `TPU_TOKEN_BUCKET_EXTRA` | `[]` | Comma-separated list of additional token padding bucket sizes to precompile. |
| `TPU_TOKEN_BUCKET_LINEAR` | `False` | Uses linearly spaced token compilation buckets instead of exponential buckets. |

Removed pipeline variables. Startup with pipeline parallelism fails while any of them is set:

- `TPU_PP_HANDOFF`: the buffered point-to-point hand-off is the only one; unset it.
- `TPU_PP_RING_DEPTH`: renamed to `TPU_PP_HANDOFF_DEPTH`.
- `TPU_PP_LAZY_PUSH`: timed the pushes of the removed lockstep hand-off; unset it.
- `TPU_PP_DYNAMIC_CHUNKS`: split into `TPU_PP_LONE_PROMPT_CHUNKS` and `TPU_PP_EQUAL_COST_CHUNKS`.

---

### Pipeline over several slices (`additional_config`)

`--additional-config '{"pp_slices": 2}'` (default `1`) spans a pipeline over that many TPU slices of equal size, and a list such as `[4, 2]` gives the stages of each slice in pipeline order (multi-host `mp` backend, `--nnodes`). It is part of the compile cache key, written as the stages of each slice, so `2` and `[4, 4]` share one. See [Multi-Host Serving](../user_guide/multihost.md#pipeline-over-several-slices).

### Worker CPU pinning

`--additional-config '{"tpu_cpu_pinning": true}'` (default `false`) pins each worker's threads to the CPUs of its chip's NUMA node after warmup. A model directory can turn it on by default for its architectures (see [Model directories](../developers_guide/model_directories.md#optional-behaviour)); `false` then turns it off. A non-bool value fails at startup. The setting does not change any compiled graph, so it is not part of the compile cache key. See [Parallelism](../user_guide/parallelism.md#6-worker-cpu-pinning-after-warmup).

### Deferred KV connector initialization

`--additional-config '{"tpu_defer_kv_connector_init": false}'` (default `true`) controls whether KV connector cache and runner registration (`register_kv_caches`, `set_host_xfer_buffer_ops`, `register_runner`) is deferred from `initialize_from_config()` until after warmup compilation, traced-module cleanup, host heap release, and a world CPU-group barrier so connector host staging memory does not overlap with the compilation host DRAM peak. Setting `false` restores eager registration in `initialize_from_config()`; `VLLM_ELASTIC_EP_SCALE_UP_LAUNCH` forces eager registration. A non-bool value fails at startup. The setting does not change any compiled graph, so it is not part of the compile cache key.

### Prefix-aware scheduling: connector warmth

`--additional-config '{"paw_connector_warmth": true}'` (default `false`) makes `PrefixAwareScheduler` (`--scheduler-cls vllm_torchtpu.core.prefix_aware_scheduler.PrefixAwareScheduler`) also count the prompt tokens the KV connector could load from its own tier as warm, not only the tokens resident in HBM. Only a connector that implements `ExternalPrefixProbe` (`core/external_prefix_probe.py`) answers; today that is the Raiden offloading connector (`TPURaidenOffloadingConnector`, host-DRAM KV offload). The scheduler asks the connector for up to `PrefixAwareScheduler.WINDOW` (64) waiting requests per step and caches each answer for 8 scheduler steps; the estimate is clamped to the request's cache hit limit, and a request with a hit limit gets no connector warmth. Only the top-level connector is checked: a probing connector inside `MultiConnector` / `TPUMultiConnector` is not found, and requests then rank by HBM warmth only. If the probe raises, the scheduler logs it once and ranks by HBM warmth from then on. A non-bool value fails at startup. The setting only changes host-side admission order, so it is not part of the compile cache key. Off by default because host tokens still need new HBM blocks when the request is admitted; it becomes the default (and the key goes away) once an on/off A/B at high KV usage on a host-offload config shows a p90 E2EL and TPS gain.

### Decode fast paths (`additional_config`)

`--additional-config '{"tpu_decode_fast_paths": {"enabled": true}}'` (default off) turns on the decode paths listed in `PATHS` (`layers/adapter/decode_switches.py`) whose parent switch it is: changes whose only effect is how fast a decode step runs. `"off": ["<path>", ...]` leaves single paths off although their parent switch is on. An unknown key, a value of another type, or an unknown path name fails startup, listing each valid path and what it does. Each path names its owner and what must be timed before it runs by default (a decode step with the path on against off, on the models and TPU generations it names); it then runs by default and leaves the table. The section is part of the compile cache key.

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
| `TPU_MOE_ROUTING_COUNTS_DIR` | `""` | Counts, on device, the routes of each engine's real tokens to every expert of the target model's MoE layers that a `TPU_EXPERT_PLACEMENT` table can place, and rewrites `<dir>/routing-counts-*.npz` (one file per DP engine and pipeline stage) at most once a minute and at a clean shutdown, holding only each layer's table index and its routes per checkpoint expert. `python -m vllm_torchtpu.tools.build_expert_placement` balances these files into a table. Counting only reads the routing. Not with Qwen4Exp, Muse Spark, PCP, MoE sequence parallelism, `TPU_K3_SP_PREFILL` or a fused kernel that picks the experts itself (`USE_MOE_FUSED_EP_KERNEL`, `MOE_FUSED_EP_KERNEL_IMPL`, `USE_MOE_TP_DECODE_KERNEL`); while it is set, `VLLM_TPU_MEGAKERNEL` declines. With Ray DP engines, also list it in `VLLM_RAY_EXTRA_ENV_VARS_TO_COPY`. |
| `TPU_MOE_SKIP_PADDED_TOKENS` | `False` | Keeps padded token rows out of MoE expert compute, so they do not activate experts whose output is discarded. FP8 MoE zeroes the padded rows' routing weights and drops those routes. BF16 MoE passes the boolean padding mask (`row_info`) into the grouped-matmul kernel, supporting TP, TP+EP, DP+EP, and `TPU_MOE_COLLECTION_CHUNK_SIZE` (DP without EP runs like TP per engine); with quantized models, PP / PCP / DCP > 1, sequence-parallel MoE combined with `TPU_MOE_COLLECTION_CHUNK_SIZE`, the fused MoE decode kernels, speculative decoding or LoRA (#3777), BF16 MoE keeps the stock path and logs a warning. These fallbacks apply only to BF16 MoE. The two filters were chosen by measurement on TPU v7x (#3350): on BF16, zeroing the padded rows' weights slowed full 16-row decode buckets by 4.5–4.9%, while on FP8 the zero-weight filter already gives the padded-row savings and the row-mask filter showed no repeatable gain. On TPU v7x (`Qwen/Qwen3.5-35B-A3B` BF16, 16-row decode bucket, off -> on): TP+EP (`TP=2, DP=1, EP`) takes 3.948 -> 3.583 ms/step (-9.2%) padded (1/16 active) and 4.551 -> 4.501 ms/step (-1.1%) full (16/16); DP+EP (`TP=2, DP=2, EP`) takes 4.459 -> 4.177 ms/step (-6.3%) padded (1/16 + idle peer rank) and 4.564 -> 4.739 ms/step (+3.8%, per-layer DP mask all-gather) full (16/16 per rank). |
| `TPU_MOE_HIERARCHICAL_EP` | `False` | Enables two-level intra-chip / inter-chip hierarchical Expert Parallelism on dual-core TPU v7x hosts. |
| `TPU_MOE_EP_HIER_RS` | `"off"` | `"bf16"` or `"fp8"` runs the EP MoE combine's reduce-scatter on the hierrs_tc TensorCore kernels (on-chip first, then between chips) instead of the group's collective, sending that dtype between chips; accumulation stays bf16. `"fp8"` requires `TPU_MOE_EP_HIER_RS_FP8_STATIC_SCALE`, and calls below 16 MiB per device keep the bf16 wire. It only changes that collective, not how tokens are dispatched or where experts run, unlike `TPU_MOE_HIERARCHICAL_EP`. Off by default until it has an end-to-end accuracy and throughput evaluation. Arms only on one tpu7x 2x2x1 host (4 chips x 2 TensorCores) with the EP group equal to the DP group and to the whole world (8 devices), an EP mesh in ascending device id (so not `MOE_FUSED_EP_SORTED_GATHER`), and no MTP draft model; otherwise every rank logs a warning and keeps the group's reduce-scatter. It has no effect on layers that `USE_MOE_FUSED_EP_KERNEL=1` or `MOE_FUSED_EP_KERNEL_IMPL=adaptive` serve (their combine, transport and wire dtype are the fused EP kernel's own), nor on the multi-chunk pipeline (`TPU_MOE_COLLECTION_CHUNK_SIZE`), which keeps the group's collective so it overlaps the next chunk's compute. Per call it also needs a 2-D bf16 input whose rows split evenly over 8 devices (at least 8 rows each) and a hidden size that is a multiple of 512; other calls use the group's reduce-scatter and log the reason once. |
| `TPU_MOE_EP_HIER_RS_FP8_STATIC_SCALE` | `None` | With `TPU_MOE_EP_HIER_RS=fp8`, the multiplier applied before the cast to FP8; must be positive. Partial sums above `448 / scale` are clipped there without any signal. What gets quantized is a partial sum over 2 devices (hypercube step 0) and 4 devices (step 1), not one device's input. `16` was calibrated on Qwen3.5-397B-A17B-FP8: its largest per-device input was `\|x\| = 13.88` over 1.68e9 captured elements, so the bound of 28 leaves 2x headroom for one device. Partial sums can exceed that, so recalibrate before reusing it on another model. |
| `TPU_TP4_HIER_ALL_REDUCE` | `False` | Opt-in. When the TP group is four cores on two chips (TP rank `2 * chip + core`), every all-reduce on it (row-parallel linears, the MoE output, a TP-sharded draft, the runner) runs in one Pallas kernel that sums the two partials on each chip first, so half of the data crosses between chips. Every rank sums in the fixed order `(P0 + P1) + (P2 + P3)`, rounding each pair sum to bf16, not in XLA's order, hence opt-in. Partials of more than 256 rows, or whose VMEM scratch (1.75 x rows x hidden bf16) takes more than half of the kernel's VMEM limit (90% of the chip's VMEM), use XLA's all-reduce inside the same op; non-bf16 partials and hidden sizes that are not a multiple of 2048 keep vLLM's all-reduce and log the reason once. Layouts it does not take (TP other than 4, pipeline parallelism, a world that is not DP x TP, DP > 1 without expert parallelism, a TP group not on two chips, an EP MoE kernel whose mesh orders the devices other than by rank) log a warning on every rank and keep vLLM's all-reduce. Startup fails when the model supplies its own all-reduce. With Ray DP engines, also list it in `VLLM_RAY_EXTRA_ENV_VARS_TO_COPY`: vLLM copies only `VLLM_` variables and the names listed there to the engine actors. |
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
| `TPU_BATCHED_RPA_VERIFY_BLOCK` | `None` | Opt-in. Decode block of the batched RPA kernel for speculative verify windows: `"window"` keeps the kernel's default KV block and sequences per block but computes the whole window per KV block in one pass (bit-identical outputs). Other values are refused. Set, it is the parent switch of the `draft_one_query` path of `decode_switches.PATHS`: draft passes of one query per sequence run the one-query kernel at the verify window's KV block. Layers under prefill or decode context parallelism keep the kernel default for both. |
| `TPU_BATCHED_RPA_KV_PAGE_RUNS` | `False` | Opt-in. Batched RPA decode steps copy the kernel pages of each manager block with one DMA, into a page-major VMEM window, instead of one DMA per page; outputs are unchanged for kernel pages up to 256 tokens (wider pages pad the window and may get a smaller decode block). Off until decode timing on the current head shows the gain on HND models. Startup refuses unless each attention group's block table and pool (with the block-major remap under `VLLM_TPU_BLOCK_MAJOR_KV`) keep a manager block's kernel pages at consecutive indices, and refuses a backend other than the batched RPA one (`--attention-backend CUSTOM`), NHD pages, context parallelism, the non-unified KV layout, model adapters that own the KV cache, shared packed pools, sliding windows, KV sharing and head size 64. |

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

### Parallel configuration at startup

`--additional-config '{"tpu_emit_placement": true}'` (default `false`) writes the engine's parallel configuration to the server log as one `rank_placement` JSON line at API-server startup. A non-bool value fails at startup. The setting does not change any compiled graph, so it is not part of the compile cache key. See [Parallelism](../user_guide/parallelism.md#7-telemetry-parallel-configuration-at-startup).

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
`TPU_DP_VOCAB_PARALLEL`, EP lockstep, added vocab, an LM head vocabulary
other than the logits', or custom `compute_logits`) log one warning at load and
fall back to full logits.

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
