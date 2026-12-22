# TorchTPU Compilation Cache

To enable persistent native C++ compilation caching in `vllm-torchtpu`, set `TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT` to a persistent directory path:

```bash
export TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT="/path/to/persistent_cache"
```

## Cache Architecture & Environment Variables

`vllm-torchtpu` layers vLLM's Python-level framework cache on top of `torch_tpu`'s three-tier native C++ PJRT executable cache:

1. **Tier-1 In-Memory Cache** (Process-Local C++ `CompilationCache`):
    - **Purpose**: Holds loaded `PjRtLoadedExecutable` instances inside each worker process (`torch.tpu._get_cache_stats()`).
    - **Eviction**: `torch.tpu._clear_cache()` (`CompilationCache::EvictAll`) clears all Tier-1 entries in the process and waits a minimum of `1 s` whenever the cache is non-empty.

2. **`TORCH_TPU_TIER2_COMPILATION_CACHE`** (Host Shared-Memory PJRT Cache):
    - **Purpose**: Shares serialized PJRT executables across ranks on the same host under `/dev/shm/torch_tpu_cache/<name>`.
    - **Default Behavior**: Enabled automatically (`"default"`) when `world_size > 1`, or set to `"tpu_tier2_cache"` when `TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT` is configured. Disabled by default on single-rank (`world_size == 1`) runs without Tier-3. Setting `"disabled"` turns off **both** Tier-2 and Tier-3.

3. **`TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT`** (Persistent On-Disk PJRT Binaries):
    - **Purpose**: Controls the persistent root directory for native C++ PJRT compiled binary executables (`.bin` files) across restarts (requires Tier-2 to remain enabled).

4. **`VLLM_CACHE_ROOT`** (vLLM Python-Level Framework Artifacts):
    - **Purpose**: Controls the root directory for vLLM Python-level framework tracing artifacts.
    - **Scope**: Stores PyTorch Dynamo FX graph bytecode, Guard expressions, AOTAutograd tracing artifacts (`torch_compile_cache/torch_aot_compile`), `TpuCompilerAdaptor` bundled pickle handles (`artifact_compile_range_*`), and—when `additional_config={"helper_compile_cache": True}` is set (off by default; planned to become the default once the remaining runner helper sites are migrated and CI e2e coverage is established)—the runner's helper graph handles under `tpu_helper_cache/<hash>/rank_<rank>_<dp_index>/<helper>/`. Because helper caching is configured in `TPUWorker.initialize_from_config` (after `profile_run`), startups with an unpinned KV cache compile sampling helpers on the plain `"tpu"` backend during `profile_run` and `capture_model` reuses them without reading or writing `tpu_helper_cache`; pinning `--kv-cache-memory-bytes` or `--num-gpu-blocks-override` skips `profile_run` so `capture_model` caches all helper compiles.
    - **Note**: `VLLM_CACHE_ROOT` manages Python framework artifacts and is independent of the C++ PJRT compiled binary executables managed by Tier-1/Tier-2/Tier-3.

5. **TPU artifact store** (opt-in, `--additional-config '{"tpu_artifact_store": true}'`, under `VLLM_CACHE_ROOT/tpu_artifact_store`):
    - **Purpose**: Replays a compiled bucket when vLLM's `torch_compile_cache/<hash>` directory misses only because a vLLM env var or a traced file changed. Each artifact is keyed by the TPU compilation hash, vLLM's config hash, the graph fingerprint, the concrete inputs and the per-bucket key. Only buckets compiled under `VLLM_CACHE_ROOT/torch_compile_cache` use it, not the profile run's `profile_cache`.
    - **Requires**: vLLM's compile cache; startup fails with `VLLM_DISABLE_COMPILE_CACHE=1`; if vLLM turns the cache off for another reason, a warning is logged and every bucket compiles.
    - **Disk**: Entries are hard links to the artifacts in `torch_compile_cache`, so the run that writes them adds no disk. On a filesystem without hard links, such as a Cloud Storage FUSE mount for `VLLM_CACHE_ROOT`, each entry is a full copy. Entries are not evicted. Clearing `torch_compile_cache` alone does not clear the store: delete `VLLM_CACHE_ROOT/tpu_artifact_store` as well to force a full recompile.
    - **Peer replay**: With the store on, a rank can replay a bucket that another rank compiled, through the store, also with `TPU_PRECOMPILE_PEER_REPLAY=0`.
    - **Filling**: Only a compile fills the store (including the recompile of a stale entry on load). A `torch_compile_cache` that was already warm when the store was turned on adds no entries until its buckets compile again.
    - **Limit**: An edit to a traced file that changes a value baked into a custom op, without changing the graph, is not caught: the store replays the old program. Follow-ups: [#3924](https://github.com/vllm-project/vllm-torchtpu/issues/3924).

### `VLLM_TPU_RELOAD_COMPILED_EXECUTABLE` (Cold-Start Host DRAM Reduction)

- **Default**: `0` (Disabled; opt-in temporary workaround until `torch_tpu` / `libtpu` frees compile-only PJRT host metadata natively).
- **Mechanism**: After `TpuCompilerAdaptor` finishes a fresh `CompileAndLoad` and saves its bundled artifact, it drops the fat `CompileAndLoad` executable references, calls `torch.tpu._clear_cache()` to evict Tier-1, and reloads the slim executable via `LoadSerializedExecutable` before serving (warm-start cache hits are unchanged; standalone `@torch.compile(backend="tpu")` helpers are not covered).
- **Trade-offs & Side Effects**:
    - Each newly compiled bucket pays one `LoadSerializedExecutable` pass plus `CompilationCache::EvictAll`'s minimum `1 s` wait when Tier-1 is non-empty.
    - Clearing Tier-1 evicts all earlier eager (`DEFER_AND_FUSE`) programs in the process. Each evicted eager program reloads from Tier-2 or Tier-3 on its next use — **which can occur on a live serving step** — or recompiles from scratch if both Tier-2 and Tier-3 are disabled.
    - Measured on 8-chip `tpu7x` serving `Qwen/Qwen3.5-397B-A17B-FP8`: steady-state host `Pss_Anon` drops from `224.8 GiB` to `210.8 GiB` (`-14.0 GiB`, `531 s` to `540 s` `KV-ready -> /health`) on `PCP=8` Prefill and from `276.6 GiB` to `262.9 GiB` (`-13.8 GiB`, `421 s` to `425 s`) on `DP=8` Decode with Tier-2 disabled (`-27.8 GiB` combined across 1P1D), and from `55.2 GiB` to `53.2 GiB` (`-2.0 GiB` host, `-1.2 GiB` max worker, `627 s` to `638 s`) at `TP=2, DP=4, EP=8, MTP=3` (`41.5 GiB` to `39.8 GiB`, `-1.7 GiB` host, `-1.6 GiB` max worker without MTP) with Tier-2 enabled.

## Device Placement (Multi-host EP and Single-rank Pallas)

Programs built over an expert-parallel (EP) mesh or single-rank Pallas mesh—such as the fused EP MoE kernel and `fused_moe_decode`—have the TPU device placement compiled in (the mesh's `DeviceAssignment`, plus expert relabelling and token replica groups for multi-rank EP). The compile cache key (`ep_device_placement_key`) includes this placement, so a program compiled for one placement is never reused under another one:

- **Multi-host EP**: on a multi-host slice the placement can change between starts of the same deployment, because the host that runs EP ranks 0-7 does not always hold the lowest device ids.
- **Single-rank Pallas (`TP=1` on TPU v7x)**: independent single-core workers on even TensorCores (`PJRT` device id `0`) and odd TensorCores (`PJRT` device id `1`) embed their local device id in the compiled executable; replaying a device-0 executable on device 1 fails at enqueue (`local device count is 0`).

What this costs an operator:

- **Cold start per new placement**: a start with a placement the cache has not seen compiles from scratch. For DeepSeek-V4-Pro on a 2-host v7x-16 slice, that is about 20 minutes of compilation instead of under 2 minutes.
- **Disk**: each placement gets its own cache directory, so the cache grows with every placement seen. A slice with H hosts can have up to H! placements: 2 on a 2-host slice, 24 on a 4-host slice.
- **Single host**: for multi-rank EP on one host, the placement does not change between starts, so it compiles once. For independent `TP=1` engines sharing `VLLM_CACHE_ROOT` on TPU v7x with `FUSED_MOE_DECODE_KERNEL=1`, even cores (device id `0`) and odd cores (device id `1`) each get their own cache directory and compile once each (2 cache directories per host).

## Compiled helper functions and the `tpu_compile` section

Besides the model forward, the runner calls many small compiled programs every step: logits selection, sampling, rejection sampling, the MTP drafter's helpers, state copies. Each is a plain function compiled with `tpu_compile` (`src/vllm_torchtpu/compilation/decorators.py`), which calls `torch.compile(fn, backend="tpu", fullgraph=True, dynamic=False)` and wraps the result. The runner's logits, sampling, logprobs, placeholder-substitution and rejection-sampling helpers use `helper_compile(name)` (`src/vllm_torchtpu/compilation/helper_cache.py`), which calls `tpu_compile` with the helper cache's backend (`helper_compile_cache`, above) in place of `"tpu"`. The `tpu_compile` section of `--additional-config` changes how those functions are called:

| Option | Default | Effect when `true` |
|---|---|---|
| `fast_compiled_call` | `false` | Once a function has a compiled entry, each call checks the entries' Dynamo guards against its arguments and calls the matching entry's code directly, skipping Dynamo's per-call frame evaluation. A call that no entry accepts goes through Dynamo, which compiles a new entry if needed. The compiled programs and their guards are the same as with the option off. |
| `lean_aot_forward` | `false` (`true` for the Qwen3.5 MoE models) | After `capture_model`, each worker replaces the model's AOT-compiled forward (vLLM's `AOTCompiledFunction.fn`, the forward's bytecode as Dynamo rewrote it) with a copy that resolves the model's module tree once (`src/vllm_torchtpu/compilation/lean_forward.py`). The original walks every parameter's path through the modules' `_modules` dicts on every step; the copy looks each parameter up in its module's `_parameters` dict when it runs, except for the graph call, which keeps the list of parameters and buffers it read and reads it again only after a module registers a parameter or buffer (`register_parameter`, `register_buffer`, or assigning one as an attribute). A value written straight into a module's `_parameters` or `_buffers` dict (`Module._apply` behind `model.to()`, or `delattr`) after warmup is not seen. The graph, its inputs and the values are unchanged. A forward the rewrite does not support keeps the original, with a warning. |
| `direct_split_call` | `false` (`true` for the Qwen3.5 MoE models) | Each compiled program, the model forward included, runs through torch_tpu's `_SplitCompiledExecutable`, its split fx graph and a wrapper module before its runner. For a program whose split graph holds one partition and nothing else, the worker passes the partition's runner the same argument tuple and rebuilds the same outputs (`src/vllm_torchtpu/compilation/direct_split_call.py`). The plan comes from the split graph once per program, and its first direct call is checked, by identity, against torch_tpu's own path; a difference raises. Programs of another shape, calls with module hooks and executables with a recompile function keep torch_tpu's path. |

```bash
vllm serve <model> --additional-config '{"tpu_compile": {"fast_compiled_call": true}}'
```

- **When it applies**: each TPU worker arms the option when it is built, before any compiled function runs. `TpuPlatform.check_and_update_config` refuses a malformed section (an unknown key, or a value that is not a JSON boolean) at startup.
- **Compile-cache key**: the section is part of `VllmConfig.compile_factors()`, whose hash keys vLLM's AOT compile cache, its piecewise cache directory and the helper cache's `tpu_helper_cache/<hash>` directory under `VLLM_CACHE_ROOT`; only the diagnostics keys in `runner.utils.HASH_IGNORED_ADDITIONAL_CONFIG_KEYS` are left out. A start with the option set the other way does not reuse those artifacts.
- **Calls that still go through Dynamo**: every call of a function whose signature takes `*args` or `**kwargs`, and any call under a non-default `torch.compiler.set_stance` or inside another compiled function. With `TORCHDYNAMO_DISABLE=1` the decorator returns the plain function, so nothing is compiled or dispatched.
- **Cache key of `lean_aot_forward`**: like the other options, it is part of the section's hash, so turning it on (the Qwen3.5 MoE default) starts with a cold compile cache once, although it changes no compiled artifact. Each worker logs `Lean AOT forward: replaced <n> module forward(s)` after `capture_model`.
- **`direct_split_call` and torch_tpu versions**: the direct path mirrors four torch_tpu functions; each worker checks their source hashes at startup and logs `direct split call: installed on _SplitCompiledExecutable`; on a torch_tpu whose sources differ it refuses to start, naming the functions, until the option is set to `false` or the mirror is re-checked. Like `lean_aot_forward`, the option is part of the section's hash, so its Qwen3.5 MoE default starts with a cold compile cache once, although it changes no compiled artifact.
- **Logs**: with the option on, each worker logs `tpu_compile: fast_compiled_call=True` at startup, `fast_compiled_call: first direct dispatch of <function>` once per function, and `fast_compiled_call: fast=<n> slow=<n>` (direct calls and calls through Dynamo, over the whole process) every 20,000 calls.

## Compilation Debugging & Telemetry

### `VLLM_XLA_CHECK_RECOMPILATION` (Runtime Recompilation Detector)

- **Default**: `0` (Disabled)
- **Purpose**: Detects unexpected compilation during serving — such as an input shape, dtype, or code path that AOT warmup never precompiled and that stalls the engine loop on a cache miss.
- **How It Works**: Queries `torch.tpu._get_cache_stats()` and advances the cached graph count watermark at each checkpoint (including every AOT precompile bucket and runtime forward step), logging newly compiled graphs whenever a cache miss occurs.
- **Overhead**: `0` (zero runtime overhead) vs `1` (queries cache stats and logs per step).
- **Recommendation**:
    - `1`: Enable in CI and test pipelines to catch compilation leaks and un-warmed code paths.
    - `0`: Keep disabled in production and benchmarking for maximum throughput.
- **Note**: With `VLLM_TPU_RELOAD_COMPILED_EXECUTABLE=1`, each newly compiled bucket clears `torch_tpu`'s Tier-1 compilation cache. This both resets the cached graph count watermark and causes evicted eager programs that execute again on later steps to re-enter Tier-1 with `read_count=1`, so `TPUModelRunner._update_num_xla_graphs` falsely reports those reloads as new graphs (showing `0.000s` compile time when served by Tier-2 or Tier-3). Use the `TpuCompilerAdaptor` reload logs or `torch.tpu._get_cache_stats().num_compilations` to count compilations instead.
