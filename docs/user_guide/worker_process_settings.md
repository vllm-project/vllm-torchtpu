# Worker Process Settings

Two settings in the `tpu_runner` section of `--additional-config` change the Python interpreter of each worker process, for small-batch decode. Both are off by default, and both apply to every thread of the process, so measure them on your deployment before you use them.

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
