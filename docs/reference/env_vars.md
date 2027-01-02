# Environment Variables Reference

All environment variables read by `vllm-torchtpu` are declared and validated in [`src/vllm_torchtpu/envs.py`](https://github.com/vllm-project/vllm-torchtpu/blob/main/src/vllm_torchtpu/envs.py) (enforced in CI by `tools/check_env_reads.py`). Boolean variables accept `"1"`, `"true"`, `"yes"`, `"on"` or `"0"`, `"false"`, `"no"`, `"off"` (case-insensitive); invalid values raise a `ValueError` at startup.

At startup, `vllm-torchtpu` reports set environment variables that neither vLLM nor this package reads, and suggests the closest name for a likely typo. `--fail-on-environ-validation` turns the report into an error.

---

## 1. Platform, Runtime & Compilation Cache

| Variable | Default | Description |
| :--- | :--- | :--- |
| `VLLM_XLA_CACHE_PATH` | `~/.cache/vllm/xla_cache` | Directory path (or `gs://` URI) for persistent XLA/PJRT compilation cache artifacts. See [Compilation Cache](../user_guide/compilation_cache.md). |
| `TORCH_TPU_TIER2_COMPILATION_CACHE` | `""` (`"default"` when `world_size > 1` or when the Tier-3 root is set) | Shared-memory (`/dev/shm`) PJRT executable cache name across ranks on a host, or `"disabled"` to turn off both Tier-2 and Tier-3. Disabled by default when `world_size == 1` and `TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT` is unset. See [Compilation Cache](../user_guide/compilation_cache.md). |
| `TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT` | `""` | Persistent on-disk directory for native C++ PJRT compiled executables (`.bin`), requiring Tier-2 to stay enabled. See [Compilation Cache](../user_guide/compilation_cache.md). |
| `VLLM_XLA_CHECK_RECOMPILATION` | `False` | Logs or raises when an unexpected XLA graph recompilation occurs after warmup. |
| `TPU_PARALLEL_PRECOMPILE` | `False` | Enables parallel compilation during model warmup. |
| `TPU_PRECOMPILE_PEER_REPLAY` | `False` | With `TPU_PARALLEL_PRECOMPILE`, each compile range is compiled by one rank of the host and replayed by the others from vLLM's compile cache. Requires the compile cache: startup fails with `VLLM_DISABLE_COMPILE_CACHE=1` (point `VLLM_CACHE_ROOT` at a temporary directory for a cold start with nothing kept across runs), and with `VLLM_USE_MEGA_AOT_ARTIFACT=1` (a rank warm-started from the mega artifact would skip the rank-dependent compile agreement below). A rank waits up to `TPU_PRECOMPILE_PEER_WAIT_S` for a range's owner to save it. An owner that compiles a range but cannot save it (a failed save, nothing serializable) leaves a `<key>.failed` marker in its compile cache dir, and the waiting ranks then compile the range at once, so the wait only runs out for an owner that died. Markers from an earlier run are ignored. A graph that calls a rank-dependent op (`vllm::sequence_parallel_chunk_impl`, which sequence-parallel MTP and prefill call, or a custom op whose schema name starts with a prefix a model passed to `graph_fingerprint.mark_rank_dependent`) is never replayed across ranks: its fingerprint carries the rank, so every rank compiles every range of it without waiting for an owner, and the ranks then take a MIN all-reduce of their result on a CPU group (the world group, or this stage's TP group under pipeline parallelism), so one rank's failed compile fails every rank. A rank whose ranges are all in vLLM's compile cache takes part too: it loads each range in the same compile pass and joins the same all-reduce. Such a graph always records its rank-salted fingerprint, also with this variable off, and `load` replays its artifact only if that fingerprint matches the rank: an artifact from a cache written before this rule (a peer's artifact hard-linked into this rank's dir, or one without a fingerprint) is compiled once more and overwritten, with peer replay on or off. A rank-dependent graph that gets fingerprint `None` (below) is never shared, so `load` replays its own artifact. A graph with a rooted or point-to-point collective, or a process group that neither `parallel_state` nor `c10d` resolves, gets fingerprint `None`, so every rank compiles it and logs one `Could not fingerprint graph` warning. Set `additional_config={"peer_replay_scheduler": "claims"}` to use atomic `O_EXCL` claim files under `<cache_hash>/peer_claims/<run_id>/<prefix>/<fingerprint[:24]>/<call_id>/` (list scheduling over same-fingerprint peers, with no collective required; stale run directories older than 24 h are pruned on first use of each cache root and current-run claim files remain in the cache dir) instead of the `"static"` snake deal (which will be removed once `"claims"` is validated across PP and DP/TP1 topologies). Note: `<cache_hash>` includes `cache_config.num_gpu_blocks`; on dense DP without EP, each DP engine sizes `num_gpu_blocks` independently, so engines that measure different block counts land in different `<cache_hash>` directories and share neither claims nor artifacts unless `--kv-cache-memory-bytes` is pinned. A graph that uses collective groups includes the closed union of layout-tile ranks reachable through those groups in its fingerprint so only ranks in that device set share it (raw `c10d` groups without a `GroupCoordinator` layout contribute only their own ranks); under the `"static"` scheduler, waiting ranks that see only another subgroup's artifact or failed marker elect one owner under `<cache_hash>/peer_claims/<run_id>/static/<prefix>/`. |
| `TPU_PRECOMPILE_PEER_WAIT_S` | `600` | With `TPU_PRECOMPILE_PEER_REPLAY`, seconds a rank waits for a range's owner to save it before compiling the range itself (`0`: check once, then compile). Must be finite and `>= 0`. The default leaves room over the biggest Qwen3.5-397B range at DP8 (about 165 s with every rank of the host compiling); raise it if your biggest range compiles in longer, since a waiter that times out compiles concurrently with the owner. |
| `TPU_PRECOMPILE_TRACE_FIRST` | `False` | With `TPU_PARALLEL_PRECOMPILE` and shape-specialized backbone traces, traces every token-bucket group before compiling any bucket, then compiles all buckets across all traces in one pass (incompatible with `VLLM_USE_MEGA_AOT_ARTIFACT=1`). |
| `VLLM_TPU_RELOAD_COMPILED_EXECUTABLE` | `False` | Opt-in workaround releasing and reloading each newly compiled `TpuCompilerAdaptor` executable to free compile-only host DRAM (on 8-chip `tpu7x` `Qwen3.5-397B-A17B-FP8` `PCP=8` Prefill with Tier-2 off: `224.8 -> 210.8 GiB` steady-state `Pss_Anon`, `531 -> 540 s` cold compile; `DP=8` Decode with Tier-2 off: `276.6 -> 262.9 GiB`, `421 -> 425 s`; `TP=2, DP=4, EP=8, MTP=3` with Tier-2 on: `55.2 -> 53.2 GiB`, `627 -> 638 s`). Costs `>= 1 s` `EvictAll` wait plus one reload per new bucket; evicted eager programs reload on next use (possibly a serving step) or recompile if Tier-2/Tier-3 are off, and `VLLM_XLA_CHECK_RECOMPILATION` both resets its watermark and reports those reloads (`read_count=1`) as new graphs. See [Compilation Cache](../user_guide/compilation_cache.md). |
| `TPU_MULTIHOST_BACKEND` | `""` (`mp` default, or `"ray"`) | Selects the multi-host execution backend (`"ray"` uses `RayDistributedExecutorV2`; unset uses native multiprocessing `mp`). See [Multi-Host Serving](../user_guide/multihost.md). |
| `TORCH_TPU_BASE_PORT` | `8070` | Base TCP port for `torch_tpu` worker slice-builder communication. |
| `TORCH_TPU_SLICEBUILDER_ADDRESSES` | `""` | Normally derived by `vllm-torchtpu` (from slice hosts and `TORCH_TPU_BASE_PORT` on multi-host Ray/`mp`, or picked `localhost:<port>` entries on single-host `mp`). When pre-set on the `RayDistributedExecutorV2` driver, takes precedence over derived slicebuilder addresses, skips IPv6 slicebuilder hostname resolution and DNS validation, and requires one non-empty comma-separated entry per TPU device in the slice. On single-slice multi-host `mp` (`prepare_mp_multihost_env`) and multi-host DP without Ray (`prepare_mp_multihost_dp_env`), a pre-set non-empty `TORCH_TPU_SLICEBUILDER_ADDRESSES` likewise skips IPv6 slicebuilder hostname resolution and DNS validation, is validated for one non-empty entry per TPU device, and is preserved instead of overwritten; every host must export the same value (compared at the `TCPStore` rendezvous, failing startup on any mismatch or if only a subset of hosts set it). |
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
| `VLLM_TPU_DEVICE_ORDER` | `""` | Comma-separated physical device index for each local rank (for example, `0,2,1,3,4,6,5,7`), set as that rank's `TPU_VISIBLE_CHIPS` and `TPU_VISIBLE_DEVICES` when the worker is spawned. When unset, local rank `r` takes device `r`, with one exception: on a v6e host, when a single engine, each replica of a dense (non-EP) data-parallel deployment, or the replicas of an expert-parallel one together, use fewer chips than the host has, their ranks take the chips in PCI address order. Two cases keep their devices there: an engine the Ray executor runs, which counts the Ray node's chips as its own, so the rule does not apply on a node that advertises all of its chips; and a one-rank engine started with `TPU_VISIBLE_CHIPS` or `TPU_VISIBLE_DEVICES` already set, whose chip variables are left as they are. See [Parallelism](../user_guide/parallelism.md). |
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

### Ray rendezvous override (`additional_config`)

`--additional-config '{"tpu_ray_rendezvous": {"master_addr": "<host>", "master_port": <port>}}'` overrides the TorchTPU `MASTER_ADDR` and `MASTER_PORT` forwarded to workers by `RayDistributedExecutorV2` on non-DP Ray runs (`TPU_MULTIHOST_BACKEND=ray`, `data_parallel_size == 1`), taking precedence over the derived defaults (`host_order[0]` and a random open port). Both keys are optional (`master_addr: str = ""`, `master_port: int = 0` to auto-select). Startup validation in `TpuPlatform.check_and_update_config()` rejects unknown keys, non-string or blank `master_addr`, non-integer / boolean / out-of-range `master_port` (`1..65535`), any non-default `tpu_ray_rendezvous` value without `TPU_MULTIHOST_BACKEND=ray`, and any non-default value when `data_parallel_size > 1`; `RayDistributedExecutorV2` also rejects loopback `master_addr` values on multi-host slices. The section does not change any compiled graph and is excluded from the compile cache key.

### Local TPU chip count override (`additional_config`)

`--additional-config '{"tpu_num_chips": <N>}'` (a positive `int`, unset by default; an explicit `null` also counts as unset; normal deployments use `/dev/accel*` and `/dev/vfio*` auto-detection) overrides the host-local TPU chip count used when device node visibility does not match the allocated slice. It sets `TpuPlatform.device_count()` (used by vLLM's same-host rank check and `device_id_to_physical_device_id()` device-index wrapping) and the local usable-device count checked by `RayDistributedExecutorV2` at driver startup. Non-integer, boolean, or non-positive values fail at startup in `TpuPlatform.check_and_update_config()`; the key does not change any compiled graph and is excluded from the compile cache key.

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
| `TPU_PCP_KV_WORKSPACE_TOKENS` | `1048576` | With PCP on sparse MLA models (`HeadTailPcpShardingPlan`), the context tokens one forward's prefills may gather; a step that needs more runs as several forwards. Must be at least `--max-model-len`. |
| `TPU_PCP_KV_CHUNK_TOKENS` | `65536` | With PCP on sparse MLA models (`HeadTailPcpShardingPlan`), the context tokens each all-gather moves. |
| `TPU_DCP_MLA_TOPK_CAP` | `0` | Caps top-k selection per Decode Context Parallel (`DCP`) rank in Sparse MLA (`0` disables cap). |
| `TPU_GREEDY_TOP_TOKENS` | `False` | Opt-in. Steps whose requests are all greedy, with no logprobs, structured outputs, request below `min_tokens`, or `repetition_penalty`, take the vocabulary-parallel argmax (`LogitsProcessor.get_top_tokens`, or shard-local masking for static `_suppress_token_ids` such as `Gemma4ForConditionalGeneration`) instead of gathering the full logits. Model load fails with `NotImplementedError` when no module holds an `lm_head` and a `logits_processor` with `get_top_tokens`, when the logit scale or `soft_cap` is not positive, when `_suppress_token_ids` is invalid, when `compute_logits` performs custom pre- or post-processing beyond `logits_processor(lm_head, hidden_states, lm_head.bias)` and static `_suppress_token_ids` masking, when static `_suppress_token_ids` are paired with a non-LoRA head that has `logits_as_input`, added vocabulary elements, a custom `parallel_group`, or missing shard-bound buffers, or under expert-parallel data parallelism with a tensor-parallel LM head. |
| `TPU_DP_VOCAB_PARALLEL` | `False` | Opt-in. Shards the input embedding and lm_head over every DP x TP rank (the EP group) instead of each DP engine's TP group, cutting their HBM per device by DP x. Needs DP with expert parallelism. Under speculative decoding it shards only the embedding, and only with an EAGLE or MTP draft sharded over the TP group (TP > 1) and untied embeddings: the lm_head stays on the TP group there, since a verify step's logits batch exceeds the request bucket its collectives are padded to. Ignored, with a warning, under pipeline or context parallelism, other speculative decoding, LoRA, pooling models, multimodal inputs (`--language-model-only` runs qualify), or `TPU_GREEDY_TOP_TOKENS`. |
| `TPU_DCP_LSE_MERGE_A2A` | `False` | Uses all-to-all LSE merge for Decode Context Parallelism when token count is below `TPU_DCP_LSE_MERGE_A2A_MAX_TOKENS` (`64`). |
| `TPU_TOKEN_BUCKET_EXTRA` | `[]` | Comma-separated list of additional token padding bucket sizes to precompile. |
| `TPU_TOKEN_BUCKET_LINEAR` | `False` | Uses linearly spaced token compilation buckets instead of exponential buckets. |

Removed pipeline variables. Startup with pipeline parallelism fails while any of them is set:

- `TPU_PP_HANDOFF`: the buffered point-to-point hand-off is the only one; unset it.
- `TPU_PP_RING_DEPTH`: renamed to `TPU_PP_HANDOFF_DEPTH`.
- `TPU_PP_LAZY_PUSH`: timed the pushes of the removed lockstep hand-off; unset it.
- `TPU_PP_DYNAMIC_CHUNKS`: split into `TPU_PP_LONE_PROMPT_CHUNKS` and `TPU_PP_EQUAL_COST_CHUNKS`.

Removed context-parallel variables. Startup fails while any of them is set:

- `USE_TPU_PCP_MANAGER`: `PcpManager` is now always used when `--prefill-context-parallel-size > 1`; unset it. See [Context Parallelism](../user_guide/parallelism.md#5-context-parallelism-pcp-and-dcp).

---

### Pipeline over several slices (`additional_config`)

`--additional-config '{"pp_slices": 2}'` (default `1`) spans a pipeline over that many TPU slices of equal size, and a list such as `[4, 2]` gives the stages of each slice in pipeline order (multi-host `mp` backend, `--nnodes`). It is part of the compile cache key, written as the stages of each slice, so `2` and `[4, 4]` share one. See [Multi-Host Serving](../user_guide/multihost.md#pipeline-over-several-slices).

### Worker CPU pinning

`--additional-config '{"tpu_cpu_pinning": ...}'` (default `false`) pins each worker's threads after warmup. Accepts a `bool` (`true` = `{"mode": "numa"}`, `false` = `{"mode": "off"}`) or a JSON object with keys:

- `mode`: `"off"` (default), `"numa"` (chip NUMA node CPUs), `"slice"` (disjoint per-worker physical core slices), or `"core"` (dedicated physical core per worker step thread, with EngineCore and API servers kept off step cores).
- `reserve` (`int`, default `2`): physical cores per NUMA node left free by worker slices in `"slice"` mode.
- `engine` (`str`, default `"off"`): `"off"`, `"reserved"`, or `"reserved:<node>"`; in `"slice"` mode with a multiprocess executor (unsupported with `uni`), pins EngineCore and API-server processes to the reserved cores.
- `migrate` (`bool`, default `false`): moves each pinned worker's private pages to its chip's NUMA node via `libnuma` (`numa_migrate_pages` + `numa_set_preferred`).
- `skip_cpus` (`str`, default `""`): CPU list (e.g. `"0"` or `"0-23"`) whose physical cores are omitted from worker slices and the engine reserve while keeping each slice's size.

A model directory can turn `tpu_cpu_pinning` on by default for its architectures (see [Model directories](../developers_guide/model_directories.md#optional-behaviour)); `false` or `{"mode": "off"}` then turns it off. Unknown keys or invalid types/values fail at startup. The setting does not change any compiled graph, so it is not part of the compile cache key. See [Parallelism](../user_guide/parallelism.md#6-worker-cpu-pinning-after-warmup).

### Deferred KV connector initialization

`--additional-config '{"tpu_defer_kv_connector_init": false}'` (default `true`) controls whether KV connector cache and runner registration (`register_kv_caches`, `set_host_xfer_buffer_ops`, `register_runner`) is deferred from `initialize_from_config()` until after warmup compilation, traced-module cleanup, host heap release, and a world CPU-group barrier so connector host staging memory does not overlap with the compilation host DRAM peak. Setting `false` restores eager registration in `initialize_from_config()`; `VLLM_ELASTIC_EP_SCALE_UP_LAUNCH` forces eager registration. A non-bool value fails at startup. The setting does not change any compiled graph, so it is not part of the compile cache key.

### Prefix-aware scheduling: connector warmth

`--additional-config '{"paw_connector_warmth": true}'` (default `false`) makes `PrefixAwareScheduler` (`--scheduler-cls vllm_torchtpu.core.prefix_aware_scheduler.PrefixAwareScheduler`) also count the prompt tokens the KV connector could load from its own tier as warm, not only the tokens resident in HBM. Only a connector that implements `ExternalPrefixProbe` (`core/external_prefix_probe.py`) answers; today that is the Raiden offloading connector (`TPURaidenOffloadingConnector`, host-DRAM KV offload). The scheduler asks the connector for up to `PrefixAwareScheduler.WINDOW` (64) waiting requests per step and caches each answer for 8 scheduler steps; the estimate is clamped to the request's cache hit limit, and a request with a hit limit gets no connector warmth. Only the top-level connector is checked: a probing connector inside `MultiConnector` / `TPUMultiConnector` is not found, and requests then rank by HBM warmth only. If the probe raises, the scheduler logs it once and ranks by HBM warmth from then on. A non-bool value fails at startup. The setting only changes host-side admission order, so it is not part of the compile cache key. Off by default because host tokens still need new HBM blocks when the request is admitted; it becomes the default (and the key goes away) once an on/off A/B at high KV usage on a host-offload config shows a p90 E2EL and TPS gain.

### Packed `NewRequestData.block_ids` (`additional_config`)

`--additional-config '{"tpu_newreq_blkarr": true}'` (default `false`) packs `NewRequestData.block_ids` into a single int32 buffer during pickling and unpacks per-group `array.array('i')` on workers. A non-bool value fails at startup. Host-only serialization optimization, so it is excluded from the compile cache key. Off by default as a temporary fallback until the pinned vLLM includes upstream [vllm-project/vllm#75084](https://github.com/vllm-project/vllm/pull/75084) (at which point this key is removed; before then, it becomes default-on once an end-to-end long-context high-concurrency A/B shows a net host-CPU / TTFT win with zero regressions). See [Packed NewRequestData.block_ids](../developers_guide/newreq_blkarr.md).

### Decode fast paths (`additional_config`)

Under the Qwen3.8-2.4T decode profile (`models/qwen3_5/README.md`) only, `--additional-config '{"tpu_decode_fast_paths": {"enabled": true}}'` (default off) turns on the decode paths listed in `PATHS` (the Qwen3.5 MoE folder's `experimental/decode_switches.py`) whose parent switch it is: changes whose only effect is how fast a decode step runs, and the softmax router top-k (`router_softmax_topk`), which can pick other experts where f32 rounding makes softmax scores tie. The `a2a_*` paths have the ragged all-to-all exchange's section (below) as their parent: all of them run while it is given. `"off": ["<path>", ...]` leaves single paths of either parent off. An unknown key, a value of another type, or an unknown path name fails startup under the profile, listing each valid path and what it does, and so does a path left on while a path it needs is off (`draft_one_query` needs `verify_window`, `a2a_row_gather`, `a2a_row_scatter` and `a2a_plan_kernel` need `a2a_sorted_plan`, `a2a_send_rows_minor` needs `a2a_row_scatter`). Each path names its owner and what must be timed before it runs by default (a decode step with the path on against off, on the models and TPU generations it names); it then runs by default and leaves the table. Every engine and worker gets the section in its `VllmConfig`, Ray DP engine actors included. The section is part of the compile cache key.

### Ragged all-to-all MoE exchange (`additional_config`)

Under the Qwen3.8-2.4T decode profile only, `--additional-config '{"tpu_moe_exchange": {"skip_padded_tokens": true}}'` arms the ragged all-to-all exchange of the profile's `moe_exchange_module`: grouped-matmul NVFP4 MoE layers, and unquantized ones without expert biases (path `a2a_unquantized`), under DP + EP exchange tokens with a ragged all-to-all inside each DP group (each token once to each member hosting one of its experts) instead of vLLM's all-gather and reduce-scatter. Without the section the exchange is off. It needs a rank-aligned DP x TP layout with EP over every rank; startup fails, naming the reason, with PP, PCP, sequence-parallel MoE, MoE TP > 1 (`TPU_MOE_HIERARCHICAL_EP`), EPLB, shared experts fused into the expert map, a logical expert count other than the expert count, `TPU_MOE_COLLECTION_CHUNK_SIZE`, a fused EP kernel serving the layer (`USE_MOE_FUSED_EP_KERNEL` / `MOE_FUSED_EP_KERNEL_IMPL`), `tpu_moe_topk_weights_float32`, more than 32,768 experts, a number of experts that does not divide evenly over the EP ranks, or a draft model replicated below the target's TP. Its paths (`a2a_*` in `decode_switches.PATHS`) run while the section is given; the off list of `tpu_decode_fast_paths` turns single ones off. Some change the MoE output, so it is not bitwise the all-gather path's: `a2a_streamed_combine` adds a token's expert outputs in another order, `a2a_owner_combine` sums them over TP in f32 instead of the bf16 all-reduce, the unquantized layers' returned partials (`a2a_unquantized`) can round differently, and `a2a_fp8_dispatch`, `a2a_sc_dispatch` and `a2a_fp8_combine` round the rows they send to fp8 e4m3 with one float32 scale per row. On a TPU whose SparseCore the SC kernels take (`kernels/sparse_core/support.py`), `a2a_sc_dispatch` needs `--xla_mosaic_unsafe_allow_multicore_remote_dma=true` in `LIBTPU_INIT_ARGS`, which vLLM-TorchTPU does not set, and weight load fails without it; on other TPUs it is off (logged once). The fields:

- `skip_padded_tokens` (bool, required): `true` leaves padded tokens unrouted, so they are neither exchanged nor computed (the runner keeps its mask of padded token rows for it), `false` exchanges and routes them. A section without it fails startup.
- `capacity` (float, default `-1.0`): sizes the token rows each rank sends and receives at this many times their uniform-routing mean, in 32-row tiles. A step that does not fit runs the full-size exchange, whose MoE output can differ from the capacity exchange's in rounding (it may add a token's routes in another order or on another path). Steps whose capacity rows times group tokens pass 2^24 (prefill buckets) run it too. `0` always runs the full size. Negative: by the experts per rank, `2.5` from 16 (`2` for a layer `TPU_EXPERT_PLACEMENT` places), `4` from 8 and `7` below, tuned for 512 experts, top-10 and TP 4 (16, 8 and 4 experts per rank at `DP` 8, 16 and 32); a placed layer's defaults assume a table that balances its routes, so set both factors for other tables. Capped at 2 where the full-size exchange stays on the one-hot path.
- `route_capacity` (float, default `-1.0`): sizes the routes each rank's experts see at this many times their uniform-routing mean (`0`: `capacity`'s factor); real routing skews routes more than rows. Negative: by the experts per rank and the layer's placement, `3` from 16, `5` from 8 and `8.5` below, or the rows' factor (an explicit `capacity` included) for a placed layer.
- `use_sparse_core` (bool, default `true`), `onehot_permute_threshold` (int, default `-1`: auto, which on layers taking the exchange rises to a full decode step's routed rows, at most 3,840), `owner_output_mode` (`"off"` or `"on"`, default `"off"`) and `dense_expert_threshold` (int, at least 0, default `0`): what `USE_MOE_SPARSE_CORE`, `ONEHOT_MOE_PERMUTE_THRESHOLD`, `TPU_MOE_OWNER_OUTPUT_MODE` and `TPU_MOE_DENSE_EXPERT_THRESHOLD` set on main's MoE paths, with their defaults, for the exchange's layers only; the exchange reads none of those variables.

A capacity is written as a float (`2.0`, not `2`), and must be finite. An unknown key, a value of another type, an owner output mode other than `"off"` and `"on"` or a negative dense expert threshold fails startup. Every engine and worker gets the section in its `VllmConfig`, Ray DP engine actors included, so every rank builds the same exchange. The section is part of the compile cache key.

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
| `TPU_EXPERT_PLACEMENT` | `""` | Static expert placement for `EP`: a JSON table (a local path or a `gs://` URI) that sets, per MoE layer, which experts each EP rank holds, as a permutation. Applied at weight load to the experts and the router, so every MoE kernel serves it unchanged; the ragged all-to-all exchange of the Qwen3.8-2.4T decode profile sizes a placed layer's capacity buffers by their own defaults (`tpu_moe_exchange`). With Ray DP engines, also list it in `VLLM_RAY_EXTRA_ENV_VARS_TO_COPY`: vLLM copies only `VLLM_` variables and the names listed there to the engine actors. |
| `TPU_MOE_SKIP_PADDED_TOKENS` | `False` | Keeps padded token rows out of MoE expert compute, so they do not activate experts whose output is discarded. FP8 MoE zeroes the padded rows' routing weights and drops those routes. BF16 MoE passes the boolean padding mask (`row_info`) into the grouped-matmul kernel, supporting TP, TP+EP, DP+EP, and `TPU_MOE_COLLECTION_CHUNK_SIZE` (DP without EP runs like TP per engine); with quantized models, PP / PCP / DCP > 1, sequence-parallel MoE combined with `TPU_MOE_COLLECTION_CHUNK_SIZE`, the fused MoE decode kernels, speculative decoding or LoRA (#3777), BF16 MoE keeps the stock path and logs a warning. These fallbacks apply only to BF16 MoE. The two filters were chosen by measurement on TPU v7x (#3350): on BF16, zeroing the padded rows' weights slowed full 16-row decode buckets by 4.5–4.9%, while on FP8 the zero-weight filter already gives the padded-row savings and the row-mask filter showed no repeatable gain. On TPU v7x (`Qwen/Qwen3.5-35B-A3B` BF16, 16-row decode bucket, off -> on): TP+EP (`TP=2, DP=1, EP`) takes 3.948 -> 3.583 ms/step (-9.2%) padded (1/16 active) and 4.551 -> 4.501 ms/step (-1.1%) full (16/16); DP+EP (`TP=2, DP=2, EP`) takes 4.459 -> 4.177 ms/step (-6.3%) padded (1/16 + idle peer rank) and 4.564 -> 4.739 ms/step (+3.8%, per-layer DP mask all-gather) full (16/16 per rank). |
| `TPU_MOE_HIERARCHICAL_EP` | `False` | Enables two-level intra-chip / inter-chip hierarchical Expert Parallelism on dual-core TPU v7x hosts. |
| `RAGGED_GATHER_REDUCE_VERSION` | `"v2"` | EP MoE combine kernel in `fused_moe_gmm` (`"v1"`, `"v2"`, `"v2_bf16"`, `"v3"`; non-EP selects `"v3"` when eligible). `"v2_bf16"` accumulates in FP32 and writes packed BF16 pairs directly from `v2` (skipping the FP32 HBM buffer and TC mask/cast pass); partitions pad to 16 rows automatically, and non-BF16 or empty inputs fall back to FP32 with a once-logged warning. Set `"v2_bf16"` for sparse EP on TPU v7x at hidden size 4096 or more, and keep `"v2"` at 2048. |
| `TPU_MOE_EP_HIER_RS` | `"off"` | `"bf16"` or `"fp8"` runs the EP MoE combine's reduce-scatter on the hierrs_tc TensorCore kernels (on-chip first, then between chips) instead of the group's collective, sending that dtype between chips; accumulation stays bf16. `"fp8"` requires `TPU_MOE_EP_HIER_RS_FP8_STATIC_SCALE`, and calls below 16 MiB per device keep the bf16 wire. It only changes that collective, not how tokens are dispatched or where experts run, unlike `TPU_MOE_HIERARCHICAL_EP`. Off by default until it has an end-to-end accuracy and throughput evaluation. Arms only on one tpu7x 2x2x1 host (4 chips x 2 TensorCores) with the EP group equal to the DP group and to the whole world (8 devices), an EP mesh in ascending device id (so not `MOE_FUSED_EP_SORTED_GATHER`), and no MTP draft model; otherwise every rank logs a warning and keeps the group's reduce-scatter. It has no effect on layers that `USE_MOE_FUSED_EP_KERNEL=1` or `MOE_FUSED_EP_KERNEL_IMPL=adaptive` serve (their combine, transport and wire dtype are the fused EP kernel's own), nor on the multi-chunk pipeline (`TPU_MOE_COLLECTION_CHUNK_SIZE`), which keeps the group's collective so it overlaps the next chunk's compute. Per call it also needs a 2-D bf16 input whose rows split evenly over 8 devices (at least 8 rows each) and a hidden size that is a multiple of 512; other calls use the group's reduce-scatter and log the reason once. |
| `TPU_MOE_EP_HIER_RS_FP8_STATIC_SCALE` | `None` | With `TPU_MOE_EP_HIER_RS=fp8`, the multiplier applied before the cast to FP8; must be positive. Partial sums above `448 / scale` are clipped there without any signal. What gets quantized is a partial sum over 2 devices (hypercube step 0) and 4 devices (step 1), not one device's input. `16` was calibrated on Qwen3.5-397B-A17B-FP8: its largest per-device input was `\|x\| = 13.88` over 1.68e9 captured elements, so the bound of 28 leaves 2x headroom for one device. Partial sums can exceed that, so recalibrate before reusing it on another model. |
| `TPU_MOE_SEQUENCE_PARALLEL` | `False` | Enables sequence parallelism around MoE blocks. Takes effect with expert parallelism and `TP > 1` at any DP size, for Qwen3.5 MoE only. Startup fails with pipeline parallelism, prefill context parallelism (PCP), or a speculative method other than MTP. With `--data-parallel-backend=ray`, also list it in `VLLM_RAY_EXTRA_ENV_VARS_TO_COPY`: vLLM copies only `VLLM_` variables and the names listed there to the engine actors. |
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

### Fused gated-MLP FP8 (`additional_config`)

`--additional-config '{"tpu_fused_gated_mlp_fp8": true}'` (default `false`), Gemma 4 (`model_type="gemma4_text"`) on TPU v7x only, fuses gated-MLP activation (`GeluAndMul(approximate="tanh")` / `SiluAndMul`) with dynamic per-row FP8 activation quantization in one Pallas kernel ahead of per-channel or per-tensor FP8 `down_proj` for padded buckets of at least 128 rows (`> TPU_FP8_LINEAR_W8A16_MAX_ROWS`). A non-bool value fails at startup. Block-scaled FP8 weights, non-FP8 weights, unflipped weights, LoRA (`lora_config` or LoRA-wrapped `down_proj`), `VLLM_BATCH_INVARIANT=1`, non-Gemma 4 models, and non-v7x chips log a warning and stay unfused; speculative drafters stay unfused. With `tpu_dense_sequence_parallel`, `gemma4_patch._mlp_partial_sum` bypasses the patched forward on SP buckets while non-SP buckets still fuse. Output is close to, but not bit-identical with, the unfused path (including across the `M=128` threshold). Off by default pending full TP/DP evals and nightly CI validation (#5221).

### Dense sequence parallelism

`--additional-config '{"tpu_dense_sequence_parallel": true}'` (default `false`) enables sequence parallelism for dense tensor-parallel decoder layers (the dense counterpart of `TPU_MOE_SEQUENCE_PARALLEL`), wired for dense Gemma 4 with per-channel/per-tensor FP8 or unquantized `bf16` linears. On padded buckets with `>= 128` tokens per TP rank (`>= 1024` at `TP=8`), row-parallel outputs are reduce-scattered along tokens and norms run on each rank's token shard; FP8 linears dynamically quantize and all-gather 1-byte FP8 rows plus `float32` row scales, while unquantized `bf16` linears all-gather `bf16` rows directly without FP8 quantization (and do not arm the single-shot decode kernel). With `tpu_dense_sp_hier_rs` enabled (`"bf16"` or `"fp8"`), all decoder layers must use uniform FP8 or unquantized `bf16` quantization; mixing them (for example via FP8 `ignored_layers` or `QUANTIZE_ON_LOAD_PREFIXES`) fails fast at layer init with `NotImplementedError` (with `tpu_dense_sp_hier_rs="off"`, each linear dispatches independently). A non-bool value fails at startup; startup also rejects `TP=1`, pipeline parallelism, context parallelism (`PCP` / `DCP`), LoRA, and any speculative decoding method other than `ngram`. Non-Gemma 4 models log a warning and ignore the setting. Off by default until KV-shared, MoE, and PLE Gemma 4 variants are supported.

### Pre-MLP fused RMSNorm + FP8 quantization

`--additional-config '{"tpu_fused_rmsnorm_fp8": true}'` (default `false`), Gemma 4 on TPU v7x only, runs the pre-MLP `RMSNorm` and dynamic per-row FP8 quantization of `gate_up_proj`'s input in one Pallas kernel for padded token buckets of at least 512 rows. A non-bool value fails at startup. Buckets that `TPU_FP8_LINEAR_W8A16_MAX_ROWS` keeps in bf16, and buckets above 8192 rows on narrow output shards (`N < 6144`), stay unfused. Layers whose `rms_norm` IR priority does not start with `tpu` (for example `--kernel-config` putting `native` first), whose `RMSNorm` does not dispatch to `forward_oot` (for example `compilation_config.custom_ops` containing `none` or `-RMSNorm`), or whose weights are not per-channel/per-tensor `float8_e4m3fn` in `(k, n)` layout (including block-scaled FP8 weights whose scale is not 1-D, non-FP8 / `int8` weights, or unflipped weights), stay unfused with a warning. Non-Gemma 4 models, non-v7x chips, `VLLM_BATCH_INVARIANT=1`, LoRA, and custom decoder forwards (such as `tpu_dense_sequence_parallel`) log a warning and keep the unfused path; speculative drafters stay unfused. Output is close to, but not bit-identical with, the unfused path.

### Sequence-parallel prefill (Qwen3-VL)

`--additional-config '{"tpu_sequence_parallel_prefill": true}'` (default `false`) runs the Qwen3-VL dense text backbone (`Qwen3VLForConditionalGeneration`, `Cosmos3ForConditionalGeneration`) sequence-parallel on padded buckets with `>= 128` tokens per TP rank (`>= 1024` at `TP=8`): each TP rank runs the backbone on its share of the rows, every dense projection with every rank's weight shard, and two all-to-alls around attention replace the per-layer all-reduces (attention and the KV cache are unchanged). Smaller buckets keep the TP projections. On v7x-8 at `TP=8` the warm median time to first token of a 6k-token Cosmos3-Super document goes from 193.9 to 123.8 ms. Each rank holds a replica of the other ranks' dense weight shards, `(TP - 1)` times its own, taken from the KV cache, so it is off by default; it can become the default once the shorter prefill is measured to outweigh the smaller KV cache in serving, and the 128-row crossover is measured beyond v7x-8. The replica is taken at load, so a weight update would leave it stale. A non-bool value fails at startup; startup also rejects other architectures, `TP=1`, pipeline parallelism, context parallelism (`PCP` / `DCP`), LoRA, any speculative decoding method other than `ngram`, quantized checkpoints, `QUANTIZE_ON_LOAD_PREFIXES`, weight transfer (`weight_transfer_config`), and compile sizes where a size that is not such a bucket lies above one that is, or none is.

### Sequence-parallel vision tower (Qwen3-VL)

`--additional-config '{"tpu_sequence_parallel_vision": true}'` (default `false`) runs the Qwen3-VL vision tower (`Qwen3VLForConditionalGeneration`, `Cosmos3ForConditionalGeneration`, `Qwen3VLMoeForConditionalGeneration`) on each TP rank's share of the patch rows: every TP linear of the tower gathers the other ranks' shards at load, two all-to-alls around attention replace each block's two all-reduces, and the merged features are all-gathered once. It serves every tower call, at any number of patches. Each rank holds `TP` times its shard of the tower's linears, `(TP - 1)` more than TP, taken from the KV cache, so it is off by default until the faster encoder is measured to outweigh the smaller KV cache in serving. A non-bool value fails at startup; startup also rejects other architectures, `TP=1`, pipeline parallelism, LoRA, `--mm-encoder-tp-mode data`, no tower to run (`--language-model-only`, or `--limit-mm-per-prompt` 0 for both image and video) and weight transfer (`weight_transfer_config`), whose update would leave the gathered shards stale. Quantized tower linears, and a model loaded without its vision tower, fail at model load.

### MoE remote scatter

`--additional-config '{"tpu_moe_remote_scatter": true}'` (default `false`) builds Qwen4Exp's routed MoE with tokamax's `RoutingMoEPlan(remote_scatter=True)`, which sends each routed expert output row straight to the rank that owns its token. Whether that is faster depends on the TPU generation, so it is opt-in. It requires pure expert parallelism with sequence parallelism: `--tensor-parallel-size > 1`, `--enable-expert-parallel`, and `--enable-hc-sp`; other Qwen4Exp parallel layouts fail at model load. A non-bool value fails at startup. Other models log a warning and ignore the setting.

Under `TPU_USE_ROUTING_MOE=1`, the routing MoE layers of any model read the setting too, without the warning. There it requires per-device tokens (`TPU_MOE_SEQUENCE_PARALLEL=1` or `DP > 1`); replicated-token layouts fail at model load.

### Packed MoE dispatch

`--additional-config '{"tpu_moe_packed_dispatch": true}'` (default `false`) replaces `TPU_MOE_PACKED_DISPATCH` and gathers MoE hidden states and router logits in one all-gather when both are 2-D with the same dtype. Exact: packing only moves bytes. Otherwise it keeps two all-gathers and logs why once (for example, BF16 hidden states with DeepSeek V4's FP32 logits). Every rank receives the setting in `VllmConfig`, including Ray DP engine actors; independent launchers must still pass the same config to every rank. Startup fails on a non-bool value or while `TPU_MOE_PACKED_DISPATCH` is set (including `0` or `""`). The setting changes the collective count in the compiled graph, so it stays part of the compile cache key. Off by default until HLO and a prefill/decode A/B show a gain.

The option has no effect when the MoE method handles dispatch itself: chunk pipelining (`TPU_MOE_COLLECTION_CHUNK_SIZE > 0`), `TPU_MOE_FP8_ALL_GATHER` on FP8 MoE layers (`VllmFp8MoEMethodTPU`), and active fused EP or routing MoE kernels.

### Routing MoE GMM VMEM fraction

`--additional-config '{"tpu_routing_moe_gmm_vmem_fraction": 0.8}'` sets the fraction of the VMEM limit, in (0, 1], that the routing_gmm tile plan of `TPU_USE_ROUTING_MOE=1` layers may use. Unset keeps tokamax's default (0.9). Lower it (0.8, say) when routing_gmm fails to compile with a VMEM out-of-memory error. A value that isn't a number in (0, 1] fails at startup. Startup warns when the setting has no effect: on Qwen4Exp, whose routing MoE layers build their own plan, or without `TPU_USE_ROUTING_MOE=1`.

### MoE reference parity

RL and distillation workloads that compare TPU rollouts with an unfused `bfloat16` MoE (the GPU vLLM path: `w13` GEMM -> `bfloat16` -> `SiluAndMul` -> `w2` GEMM -> `bfloat16` -> top-k combine) can turn on two independent `--additional-config` settings, each of which changes one rounding point:

- `"tpu_moe_topk_weights_float32": true` keeps the top-k routing weights and the expert combine of the grouped-matmul MoE path (`fused_moe_gmm`) in `float32` instead of the activation dtype. The `FUSED_MOE_DECODE_KERNEL` and `USE_MOE_TP_DECODE_KERNEL` kernels round the weights to `bfloat16`, so they are not used for MoE layers while it is set. It replaces the removed `TPU_MOE_TOPK_WEIGHTS_FLOAT32` environment variable; startup fails if that variable is still set.
- `"tpu_moe_silu_bf16": true` rounds the `gmm_v2`-fused SwiGLU `gate`, `up`, and `silu(gate)` to `bfloat16`, as upstream `SiluAndMul` does. It applies only to the `silu` activation: other activations, and the clamped SiLU of DeepSeek-V4 MXFP4 layers (`silu_and_mul_with_clamp`), keep `float32` intermediates. SiLU layers then run on `gmm_v2`, so the v2 fused EP (`USE_MOE_FUSED_EP_KERNEL`), `FUSED_MOE_DECODE_KERNEL`, `USE_MOE_TP_DECODE_KERNEL`, and `TPU_MOE_DENSE_EXPERT_THRESHOLD` paths are not used for them, and `MOE_FUSED_EP_KERNEL_IMPL=adaptive` fails at startup.

Both are off by default; set both (`--additional-config '{"tpu_moe_topk_weights_float32": true, "tpu_moe_silu_bf16": true}'`) to reproduce the unfused `bfloat16` MoE's rounding.

### MoE routing counts (`additional_config`)

`--additional-config '{"tpu_moe_routing_counts_dir": "<dir>"}'` (unset by default) counts, on device, the routes of each engine's real tokens to every expert of the target model's MoE layers that a `TPU_EXPERT_PLACEMENT` table can place, and rewrites `<dir>/routing-counts-*.npz` (one file per DP engine and pipeline stage) at most once a minute and at a clean shutdown, holding only each layer's table index and its routes per checkpoint expert. `<dir>` is a local path; a URI such as `gs://...` or a non-string value fails startup. `python -m vllm_torchtpu.tools.build_expert_placement` balances these files into a table. Counting only reads the routing; the compile cache key records whether routes are counted, not the directory. Not with Qwen4Exp, Muse Spark, PCP, MoE sequence parallelism, `TPU_K3_SP_PREFILL` or a fused kernel that picks the experts itself (`USE_MOE_FUSED_EP_KERNEL`, `MOE_FUSED_EP_KERNEL_IMPL`, `USE_MOE_TP_DECODE_KERNEL`); while it is set, `VLLM_TPU_MEGAKERNEL` declines.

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

With it on, `Phi3LongRoPEScaledRotaryEmbedding` builds a table at load time before the post-load Tier-2 sweep. Non-power-of-two `LinearScalingRotaryEmbedding`, unmapped `mrope_section` M-RoPE configs, and out-of-scope rotary classes (`FourierRotaryEmbedding`, `Llama4VisionRotaryEmbedding`, `DualChunkRotaryEmbedding`) fall back to the precomputed table.

TPU compile cache keys hash the resolved boolean (`rope_in_graph`) in `compute_tpu_compilation_hash`, so an omitted key and an explicit `false` share one cache.

The in-graph `cos`/`sin` are not bit-identical to the table, and K is rotated before the KV cache stores it. Instances that exchange KV pages (disaggregated prefill/decode, KV transfer) must therefore use the same value, and the Raiden layout fingerprint includes the switch so peers with different values fail closed at plan time. The Raiden offload namespace is salted when in-graph RoPE is on, so instances that share a global registry or a storage tier never load pages stored in the other mode. Versions that defaulted to `true` stored in-graph pages: set the key explicitly to keep peers and offload caches matching across an upgrade.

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
| `TPU_RAIDEN_TRANSFER_PARALLELISM` | `8` | Number of source ranks that transfer KV blocks in parallel in `TPURaidenConnector` (source rank transfer parallelism). Must be `1` when `TPU_RAIDEN_DSV4_ADMISSION=1` (validated at startup). Distinct from `TPU_RAIDEN_TRANSFER_STREAMS`, which sets the TCP stream count of each push. |
| `TPU_RAIDEN_RESHARD_IMPL` | `"controller"` | Selects `"controller"` or `"host"` KV cache resharding when Prefill and Decode topologies differ. |
| `TPU_KV_RESHARD_TRANSPORT` | `"raiden"` | **Deprecated** (new deployments do not need to set it). Transport selector for KV cache resharding, kept only for external launch-config compatibility; defaults to and accepts only `"raiden"` (case-insensitive). Only `TPURaidenConnector` (and its `TPUConnector` alias) reads and validates it, rejecting any other value (for example the removed `"zmq"`) at startup; engines without that connector ignore it. |
| `TPU_P2P_WAIT_PULL_TIMEOUT` | `120` | KV transfer timeout in seconds. Also sets the producer registration lease. On decode, a positive value limits how long each Stage-3 load waits for native completion after controller acceptance, excluding registration retries. Expiry triggers cancellation. With native drain support, the worker waits for in-flight copies to settle before reporting failure or recomputation. |
| `TPU_KV_TRANSFER_PORT` | `"9100"` | Base port for the Raiden connector KV transfer control endpoints. |
| `RAIDEN_SHM_KEY` | `""` | Raiden shared-memory host-pool key. `TPURaidenOffloadingConnector` does not support shm-backed host pools and fails startup if this variable is set. |
| `RAIDEN_STORAGE_PATH` | `""` | Directory (for `"posix"`) or optional root path/URI for `TPURaidenOffloadingConnector`'s storage tier behind host DRAM. Setting this variable (or `raiden_storage_path` / `raiden_storage_type` in `kv_connector_extra_config`) enables the storage tier; `raiden_storage_path` in `kv_connector_extra_config` wins over it. |
| `RAIDEN_STORAGE_TYPE` | `""` | Storage backend type for `TPURaidenOffloadingConnector` (e.g., `"posix"` or an out-of-tree plugin type). Defaults to `"posix"` when only a storage path is set. Setting this environment variable alone without a storage path does not turn the tier on; use `raiden_storage_type` in `kv_connector_extra_config` to enable a pathless plugin. `raiden_storage_type` in `kv_connector_extra_config` wins over it. |
| `RAIDEN_STORAGE_CAPACITY_GB` | `""` | Reported storage tier capacity in GiB (`""` leaves it unset; Raiden does not enforce it). `raiden_storage_capacity_gb` in `kv_connector_extra_config` wins over it. |
| `RAIDEN_STORAGE_PROPERTIES` | `""` | Comma-separated `key=value` backend properties forwarded to Raiden (e.g., `"direct_io=true,metadata_cache_max_entries=4096"`). Merges key by key with `raiden_storage_properties` in `kv_connector_extra_config`, where extra config wins. |
| `EXPERIMENTAL_RAIDEN_STORAGE_SKIP_PARALLELISM_CHECK` | `False` | Testing only: turns the storage tier's default refusal of pipeline parallelism (`pp_size > 1`) into a warning. `experimental_raiden_storage_skip_parallelism_check` in `kv_connector_extra_config` wins over it. |

### Storage tier and out-of-tree plugins

`TPURaidenOffloadingConnector` supports an optional storage tier behind the worker host DRAM pool. Set `raiden_storage_path` (or `RAIDEN_STORAGE_PATH`) for the built-in `"posix"` backend, or set `raiden_storage_type` in `kv_connector_extra_config` for a dynamically loaded out-of-tree TPU Raiden storage plugin. All engines sharing the storage tier must set `PYTHONHASHSEED` to the same integer value, and pipeline parallelism (`pp_size > 1`) is rejected by default.

Out-of-tree storage plugins require `tpu-sync-torch>=0.1.1.dev20261130082033` (which includes TPU Raiden's C ABI v1 dynamic plugin loader). Every non-`"posix"` backend must provide an absolute, existing shared-library path in `raiden_storage_properties.dynamically_loaded_backend_path` (or via `RAIDEN_STORAGE_PROPERTIES`); `raiden_storage_path` is optional and is forwarded as `root_dir` only when set:

```bash
export PYTHONHASHSEED=0

vllm serve <MODEL> \
  --kv-transfer-config '{
    "kv_connector": "TPURaidenOffloadingConnector",
    "kv_connector_module_path": "vllm_torchtpu.offload.raiden_connector",
    "kv_role": "kv_both",
    "kv_connector_extra_config": {
      "cpu_bytes_to_use": 17179869184,
      "raiden_storage_type": "custom_plugin",
      "raiden_storage_properties": {
        "dynamically_loaded_backend_path": "/opt/plugins/libcustom_storage_plugin.so",
        "socket_path": "/var/run/storage/daemon.sock"
      }
    }
  }'
```

**Shared-memory arena limitation:** `TPURaidenOffloadingConnector` refuses `RAIDEN_SHM_KEY` and never passes `enable_shm` to `KVCacheManager`, so the worker host DRAM pool has no backing file descriptor. `tpu-sync` therefore skips `register_shm_arena` during plugin initialization and passes `fd = -1` in every `RaidenHostSlice`. A plugin that requires a Raiden-managed shared-memory arena cannot work in this connector; plugins must transfer data using each slice's host `ptr` and `size` (for example, through their own staging buffer).

### Parked Stage-3 send registration

`--additional-config '{"tpu_stage3_park_send_registration": true}'` (default `false`) makes a pipeline Stage-3 KV producer with speculative decoding enqueue the finishing step's KV materialization without waiting, record a device event behind it, and register that step's sends at the next `process_send_load` after the event completes. Other producers ignore it with a warning. A non-bool value fails at startup. The setting does not change any compiled graph, so it is not part of the compile cache key. Off by default because parking delays send registration by one producer step (until the next `process_send_load`, eating into the consumer's registration wait window and relying on a follow-up step to drain the last parked send); it can become the default (and the key be removed) once an on/off A/B benchmark on pipeline-parallel speculative-decoding disaggregated serving confirms a producer step-time / throughput gain without increasing consumer registration timeouts or stranding sends.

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
  - Every other chunk (`top_p < 1.0` without `top_k`, `top_k > 100`, or any
    mixture of row kinds, such as `top_k <= 100` rows next to pure-temperature
    rows) finds the global `top_k` / `top_p` cutoffs by quaternary search
    over the sharded logits and draws via two-level Gumbel-max. Temperature
    scaling and probabilities are `float32` on this path, so on a `bfloat16`
    head the kept set can differ from full-logits sampling, which scales and
    normalizes in `bfloat16`.
  - Speculative decoding verification (`runner/candidate_sampling.py`): with
    speculative decoding, the non-greedy chunks `"all"` serves are the verify
    chunks of steps whose requests are all greedy or keep `1 <= top_k <= 100`
    (with or without `top_p`); other chunks sample the full logits. Each rank
    takes the `k` largest logits of every row of its shard, `k = 64` when the
    step's sampled requests all keep `top_k <= 48`, else `k = 128`, and the
    `k` largest of all ranks' are sampled with one uniform per candidate;
    warmup compiles both widths. With TP alone, or data parallelism without
    EP (each engine its own world), the ranks all-gather those candidates
    instead of the full logits; under EP-lockstep data parallelism they keep
    the full logits' all-gather and each rank takes every shard's candidates
    from it. A step with a row whose candidates may miss a
    kept token (ties at the cutoff) samples the gathered vocabulary inside the
    same program, so the distributions are full-logits sampling's; the random
    draws differ. Steps with logprobs (`logprobs=0` included) or trace replay
    also keep the full logits, and so do steps with `min_tokens` except under
    EP-lockstep data parallelism (the gathered logits take its stop-token
    mask). It stays off (one warning at load names the reason) with
    pipeline, prefill or decode context parallelism, vocab shards narrower
    than 128 chunks of 16 columns or an empty last shard, a logits processor
    whose vocabulary differs from the head's, models with static
    `_suppress_token_ids`, non-`bfloat16` logits,
    `"draft_sample_method": "probabilistic"`, or model hooks that compute or
    sample their verify chunks. Every 200 non-greedy speculative steps the
    runner logs how many sampled 64 candidates, 128 candidates and the full
    logits; at `DEBUG`, also how many verify chunks fell back to the
    vocabulary inside the program.

Without speculative decoding, non-greedy steps that request `logprobs=0` (the
sampled token's logprob and rank) stay on this path: each rank reduces its
shard to the token's logit, a `logsumexp`, and a rank count. All-greedy steps
with `logprobs=0`, and steps with `logprobs > 0`, `logprob_token_ids`,
structured outputs, `min_tokens`, `repetition_penalty`, or
`thinking_token_budget`, fall back to full logits. Ineligible model/parallelism
configs (`TP == 1`, LoRA LM heads, `TPU_DP_VOCAB_PARALLEL`, EP lockstep
outside speculative verification, added vocab, an LM head vocabulary other
than the logits', or custom `compute_logits`) log one warning at load and fall
back to full logits.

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
