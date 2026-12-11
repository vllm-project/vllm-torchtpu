# Batch-1 Decode Host Settings

When an engine decodes one request at a time, each step runs little device work, and the Python work the worker does between device programs can delay the next program. This page describes the runtime rule that removes some of that work, and two process-wide settings for small-batch decode.

## The batch-1 rule

An engine takes the batch-1 host trims when both of these hold, whatever the model:

- its `max_num_seqs` is 1;
- it decodes, that is, it is not a pure KV producer (`kv_role` `kv_producer` in a disaggregated deployment).

There is no option to set: the rule follows from the engine's configuration. Each worker logs `Batch-1 host trims: on (max_num_seqs=1)` or `Batch-1 host trims: off (...)` when its runner is built. Under the rule:

- **Cached forward context.** vLLM's `set_forward_context` builds a new forward context on every call. The worker builds it once for each combination of engine config, token count and DP token counts, and later calls install a copy that carries that call's attention metadata. The target model's forward and the MTP drafter's two forwards use it. A call with batch-size logging (`VLLM_LOG_BATCHSIZE_INTERVAL`) or with any other argument takes vLLM's path.
- **KV connector statistics.** The worker polls the KV connector's statistics every 16 steps instead of every step, and also on every step that finishes a KV transfer or a request, so an engine that goes idle after its last request has reported that request's statistics. Transfer counts and timings are unchanged. The connector takes one queue-length sample per poll, so there are fewer queue-length samples. A step with pending runner stage timings (`tpu_runner.stage_timing`) polls as before.
- **Cached environment variables.** Once warm-up is done, the worker caches the value of every `vllm_torchtpu.envs` variable (`vllm_torchtpu.envs.enable_envs_cache()`), as vLLM does for its own `vllm.envs` after start-up. A change to such a variable after warm-up has no effect on that worker.

None of these changes what the device computes.

## Process-wide settings

Two settings in the `tpu_runner` section of `--additional-config` change the Python interpreter of each worker process. They do not depend on the batch-1 rule. Both are off by default, and both apply to every thread of the process, so measure them on your deployment before you use them.

| Setting | Default | Effect when set |
|---|---|---|
| `switch_interval_us` | `0` (Python's 5 ms) | Python's thread switch interval (`sys.setswitchinterval`), in microseconds, so that a background thread (the output, KV connector or submit thread) cannot hold the GIL for long while the step loop waits for it. A shorter interval adds switching overhead to busy threads. Must be from 0 to 9223372036854774272 (2^63 - 1536 microseconds, about 292,000 years): `sys.setswitchinterval` makes any larger value a zero interval. |
| `gc_gen0_threshold` | `0` (Python's default) | Python's generation-0 garbage-collection threshold (`gc.set_threshold`), so that the cyclic garbage collector runs rarely in the decode loop. Objects created after warm-up are collected less often. Must be from 0 to 2147483647, the largest value `gc.set_threshold` takes. |

For example:

```bash
vllm serve <model> --max-num-seqs 1 \
  --additional-config '{"tpu_runner": {"switch_interval_us": 200, "gc_gen0_threshold": 50000}}'
```

Each worker applies the two settings once, after warm-up, right after vLLM's `freeze_gc_heap()` has frozen the warmed heap. When at least one of them is not 0, the worker then logs `tpu_runner process settings: switch_interval_us=<n> gc_gen0_threshold=<n> (pid <n>)`. When the workers run in their own processes (tensor parallelism above 1), the engine-core process keeps Python's defaults. The `tpu_runner` section only changes the host, so it is not part of the compile-cache key. A malformed section (an unknown key, a value of the wrong type, a negative value, or a value above a setting's maximum) stops the server at startup.
