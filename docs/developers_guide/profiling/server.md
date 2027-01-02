# Server-side capture (`vllm serve`)

Start the server with a trace directory, then bracket the window you care about
with the profile endpoints. `--profiler-config.profiler torch` is required —
vLLM's `ProfilerConfig` validator rejects a trace directory without it.

```bash
vllm serve Qwen/Qwen3.5-35B-A3B-FP8 \
  --tensor-parallel-size 4 --enable-expert-parallel \
  --profiler-config.profiler torch \
  --profiler-config.torch_profiler_dir /tmp/vllm_profile \
  --profiler-config.ignore_frontend true
```

```bash
curl -X POST http://localhost:8000/start_profile
#  ... send the traffic you want to trace ...
curl -X POST http://localhost:8000/stop_profile
```

`vllm bench serve --profile` fires those two endpoints around its main run for
you.

## Dynamic profiling options (`profiler_kwargs` and `profile_prefix`)

With **vLLM v0.33.0 or later**, you can change tracing options for one capture
without restarting the server. Both the standard and [phased](phased.md)
profilers use the same [option resolver](https://github.com/vllm-project/vllm-torchtpu/blob/main/src/vllm_torchtpu/tracing/options.py).
On vLLM v0.32.0, `/start_profile` silently ignores `profiler_kwargs` and
`LLM.start_profile` rejects it. Set the [environment variables](../../reference/env_vars.md#6-profiling-developer-debugging)
before startup instead.

**Online serving.** Send a JSON body to `POST /start_profile`. Put tracing
options inside `profiler_kwargs`: vLLM ignores them at the top level. The
optional top-level `profile_prefix` names a subdirectory under
`torch_profiler_dir`. Use 1–128 ASCII characters, starting with a letter or
digit and followed only by letters, digits, `.`, `_` or `-`.

```bash
curl -X POST http://localhost:8000/start_profile \
  -H "Content-Type: application/json" \
  -d '{
    "profile_prefix": "run1",
    "profiler_kwargs": {
      "host_tracer_level": 3,
      "tpu_trace_mode": "TRACE_COMPUTE_AND_SYNC"
    }
  }'
#  ... send the traffic you want to trace ...
curl -X POST http://localhost:8000/stop_profile
```

With the server above, this writes to `/tmp/vllm_profile/run1/`. TPU workers
reject per-session `delay_iterations` and `max_iterations`. For phased captures,
set [the iteration limits](phased.md#configuration) at server startup.

**Offline Python API.** If you configured profiling when creating `llm`, pass
the same arguments to `LLM.start_profile`:

```python
llm.start_profile(
    profile_prefix="run1",
    profiler_kwargs={
        "host_tracer_level": 3,
        "tpu_trace_mode": "TRACE_COMPUTE_AND_SYNC",
    },
)
# ... run the workload ...
llm.stop_profile()
```

**Tracing options.** Omitted keys inherit the worker's environment settings.
The defaults below are for `vllm-torchtpu`; see the [XProf option reference](https://openxla.org/xprof/jax_profiling#configuring_profiler_options)
for the meaning of each value.

| `profiler_kwargs` key | Environment variable | Default | Values |
|---|---|---|---|
| `host_tracer_level` | `HOST_TRACER_LEVEL` | `2` | `0` (off), `1` (user events), `2` (also high-level XLA), `3` (verbose) |
| `device_tracer_level` | `DEVICE_TRACER_LEVEL` | `1` | `0` (off), `1` (on) |
| `python_tracer_level` | `PYTHON_TRACER_LEVEL` | `1` | `0` (off), `1` (on) |
| `tpu_trace_mode` | `TPU_TRACE_MODE` | `TRACE_COMPUTE` | `TRACE_ONLY_HOST`, `TRACE_ONLY_XLA`, `TRACE_COMPUTE`, `TRACE_COMPUTE_AND_SYNC` |
| `tpu_num_sparse_cores_to_trace` | `TPU_NUM_SPARSE_CORES_TO_TRACE` | `1` | Number of SparseCores to trace |
| `tpu_num_sparse_core_tiles_to_trace` | `TPU_NUM_SPARSE_CORE_TILES_TO_TRACE` | `1` | Number of tiles to trace per SparseCore |

You can also pass [firmware event flags](https://openxla.org/xprof/advanced_profiler_options#power_and_thermal_events)
such as `tpu_e2e_enable_fw_throttle_event`, `tpu_e2e_enable_fw_power_level_event`
and `tpu_e2e_enable_fw_thermal_event` as booleans in `profiler_kwargs`.

## Configuring and arming the profiler

- **Configured** — the server was started with a profiler kind and a trace
  directory, so the profile endpoints will work. Nothing is being recorded yet.
- **Armed** — `/start_profile` has been called, so the profiler is now watching
  and will write a trace. `/stop_profile` disarms it.

A server can be configured but never armed, which is the most common reason a
run finishes having written nothing.

`--profiler-config.ignore_frontend true` skips the AsyncLLM frontend's CPU
profiler; only the TPU XPlane trace is of interest here, and the CPU trace is
pure overhead.

Note that the standard TPU capture always spans the whole window between
`/start_profile` and `/stop_profile`: the `--profiler-config.delay_iterations`
and `--profiler-config.max_iterations` limits are honored only by the
[phased profiler](phased.md), not by this mode.

> [!WARNING]
> Profiling is not free. In benchmark runs, `--profile` costs roughly +11%
> TTFT and −4% throughput, so never compare profile-on numbers against a
> non-profile baseline.

## Through the benchmark harness

[`scripts/vllm/benchmarking/run_benchmarks.sh`](https://github.com/vllm-project/vllm-torchtpu/blob/main/scripts/vllm/benchmarking/run_benchmarks.sh)
wires all of this up. Setting `CAPTURE_PROFILE=1` adds the profiler flags to the
server and, after each cell's measured run, runs that cell once more with
`--profile`, writing traces to `<results-dir>/profile`:

```bash
CAPTURE_PROFILE=1 ./scripts/vllm/benchmarking/run_benchmarks.sh \
  --config qwen3.5-35b-fp8-tp4-ep
```

Neither the warmup passes nor the measured run are profiled, so the numbers the
harness reports stay comparable to a baseline. The extra run's
`<cell>.profile.json` is ignored by the regression check and the results upload,
and `PROFILE_NUM_PROMPTS` sizes it — one full concurrency wave by default.

`CAPTURE_PROFILE=1` is *inferred* whenever `EXTRA_SERVE_ARGS` contains
`--profiler-config.torch_profiler_dir`, which then also chooses the destination.
Without that inference the server would be configured but never armed — the
client would not send `--profile`, so nothing would call `/start_profile` and
the run would silently produce no traces. Set `CAPTURE_PROFILE=0` to opt back
out.

Prefer a single ISL/OSL cell so the trace maps to one workload shape.
