# Disaggregated Serving (Prefill / Decode)

Prefill/Decode (P/D) disaggregation separates compute-bound **Prefill** (`kv_producer`) and memory-bandwidth-bound **Decode** (`kv_consumer`) onto independent TPU engine pools. This prevents long-prompt prefills from stalling ongoing decode steps (eliminating TPOT spikes) and allows each pool to use the parallelism layout (`TP`, `DP`, `PCP`, `EP`) best suited to its phase.

`vllm-torchtpu` transfers KV cache through the **Raiden KV Connector (`TPURaidenConnector`)**: a high-bandwidth PJRT DMA/RDMA engine powered by `tpu-sync-torch` (`tpu_sync`) with a central coordinator (`run_raiden_controller.py`) and support for **heterogeneous P/D resharding** (e.g., Prefill with `PCP=4, TP=2` transferring KV cache into Decode with `DP=8, TP=1`). `TPUConnector` is a compatibility alias of `TPURaidenConnector` and uses the same Raiden Stage-3 backend; the legacy ZMQ transport has been removed.

---

## 1. Architecture Overview (Raiden P/D Disaggregation)

A production Raiden P/D deployment consists of four components:

1. **Raiden Controller (`examples/disagg/run_raiden_controller.py`)**: Coordinates KV transfer metadata and pool registration across Prefill and Decode workers.
2. **Prefill Engine Pool (`kv_role="kv_producer"`)**: Computes prompt prefill, writes KV blocks into the unified/Raiden block pool, and streams KV blocks to the Decode pool.
3. **Decode Engine Pool (`kv_role="kv_consumer"`)**: Receives KV blocks into its local HBM KV cache (resharding on the fly if P and D meshes differ) and generates output tokens.
4. **Disaggregated Proxy Router (`examples/disagg/toy_proxy_server.py`)**: Accepts client OpenAI HTTP requests, routes a `max_tokens=1` prefill request to a Prefill instance, and forwards the request with KV transfer parameters to a Decode instance.

---

## 2. Multi-Host Disaggregated Serving with Raiden (`TPURaidenConnector`)

For large models such as `Qwen/Qwen3.5-397B-A17B`, `Qwen/Qwen3.5-35B-A3B-FP8`, `moonshotai/Kimi-K3`, and `deepseek-ai/DeepSeek-V4`, use `TPURaidenConnector` with `TPU_USE_RAIDEN_KV_CACHE_MANAGER=1`.

> [!IMPORTANT]
> `TPURaidenConnector` (and its `TPUConnector` alias) only supports models with a
> Raiden Stage-3 admission path. Every Prefill and Decode instance must set
> `TPU_USE_RAIDEN_KV_CACHE_MANAGER=1` and exactly one of the model admission flags:
>
> | Model family | Admission flag |
> | :--- | :--- |
> | Qwen3.5 | `TPU_RAIDEN_QWEN35_ADMISSION=1` |
> | Kimi-K3 | `TPU_RAIDEN_KIMIK3_ADMISSION=1` |
> | GLM | `TPU_RAIDEN_GLM_ADMISSION=1` |
> | DeepSeek-V4 | `TPU_RAIDEN_DSV4_ADMISSION=1` |
>
> `TpuPlatform.check_and_update_config` rejects the configuration before model
> load if the cache manager is disabled, no admission flag is set, or more than one
> admission flag is set. Plain attention models without a Stage-3 admission path
> (for example `Qwen/Qwen3-0.6B`) and 1-chip-per-role Qwen3.5 pairs are not
> supported. `kv_connector_extra_config["use_raiden_connector"]` has been removed
> and is rejected at startup.

### Align Mamba handoffs with the decode prefix cache

By default the producer leaves one prompt token for the decoder to compute
its first logits. For a Mamba decoder with prefix caching and
`mamba_cache_mode="align"`, set these **producer** `kv_connector_extra_config`
keys to match the **decoder**. For example:

```json
{
  "destination_hash_block_size": 16,
  "destination_drop_eagle_block": true,
  "destination_num_hash_lookahead_tokens": 0
}
```

The hash block size and hash lookahead are non-negative token counts (both
default to `0`). A zero block size disables alignment. Set the boolean
`destination_drop_eagle_block` (default `false`) to the decoder's EAGLE block
drop setting, not merely whether speculative decoding is enabled.

Also set `TPU_RAIDEN_PREFIX_AWARE_LOAD=1` on the **decoder**. Because aligned
handoffs produce the same prefix for repeated prompts or follow-ups in the same
block, a decode-local prefix cache hit can cover the full handoff and pull
nothing; without `TPU_RAIDEN_PREFIX_AWARE_LOAD=1` (off by default), the
consumer does not release the producer's registration and the producer holds
those blocks until `TPU_P2P_WAIT_PULL_TIMEOUT`.

The producer stops where it publishes the recurrent state so the decoder
can reuse that checkpoint on a later turn. Sliding-window page reclamation
and transfer also use the same prefix. The decoder recomputes the suffix:
for 40 tokens and 16-token blocks with zero lookahead, this costs 8 tokens
without block drop and 24 with it, instead of 1 by default. Measure this
trade-off for your workload. If no positive checkpoint exists (including a
prompt of one block or less), or the cut would remove any multimodal input,
the producer keeps the one-token handoff. Sliding-window-only models do not align.

### Single-Host Disaggregated Serving

To run Prefill and Decode on a single 8-chip TPU host, use
`examples/disagg/launch_qwen35_p4d2_v2_baseline.sh` with the TPU-verified
overrides used in CI (`scripts/vllm/integration/run_qwen35_p4d2_disagg_correctness.sh`):

```bash
PREFILL_TP=1 PREFILL_PCP=4 DECODE_TP=1 DECODE_DP=4 USE_CURRENT_PY_ENV=1 \
  bash examples/disagg/launch_qwen35_p4d2_v2_baseline.sh
```

`PREFILL_TP=1 PREFILL_PCP=4` and `DECODE_TP=1 DECODE_DP=4` override the
launcher's legacy `TP4/PCP1` and `TP2/DP1` defaults to the `PCP=4` / `DP=4`
topology admitted by Qwen3.5 Stage-3 without requiring `VLLM_KV_CACHE_LAYOUT=HND`,
and `USE_CURRENT_PY_ENV=1` runs in the active Python environment instead of
activating a separate conda environment. The script launches a Qwen3.5
Prefill/Decode pair on one host with `TPU_USE_RAIDEN_KV_CACHE_MANAGER=1` and
`TPU_RAIDEN_QWEN35_ADMISSION=1`, combining `TPURaidenConnector` with
`TPURaidenOffloadingConnector` through `TPUMultiConnector`.

### Step 1: Start the Raiden Controller

Run the Raiden controller on a reachable host/port (default `50055`):

```bash
python examples/disagg/run_raiden_controller.py \
  --host 0.0.0.0 \
  --port 50055
```

### Step 2: Launch Prefill Instance (`kv_producer`)

```bash
export TPU_USE_RAIDEN_KV_CACHE_MANAGER=1
export TPU_RAIDEN_CONTROLLER_ADDRESS="<CONTROLLER_IP>:50055"
export TPU_RAIDEN_JOB_NAME="prefill"
export TPU_RAIDEN_ENGINE_ID="0"
export TPU_RAIDEN_QWEN35_ADMISSION=1

vllm serve Qwen/Qwen3.5-35B-A3B-FP8 \
  --port 8400 \
  --tensor-parallel-size 4 \
  --prefill-context-parallel-size 2 \
  --cp-kv-cache-interleave-size 256 \
  --enable-expert-parallel \
  --language-model-only \
  --kv-cache-dtype fp8 \
  --block-size 256 \
  --attention-backend CUSTOM \
  --kv-transfer-config '{
    "kv_connector": "TPURaidenConnector",
    "kv_connector_module_path": "vllm_torchtpu.distributed.kv_transfer.tpu_connector",
    "kv_role": "kv_producer"
  }'
```

### Step 3: Launch Decode Instance (`kv_consumer`)

```bash
export TPU_USE_RAIDEN_KV_CACHE_MANAGER=1
export TPU_RAIDEN_CONTROLLER_ADDRESS="<CONTROLLER_IP>:50055"
export TPU_RAIDEN_JOB_NAME="decode"
export TPU_RAIDEN_ENGINE_ID="0"
export TPU_RAIDEN_QWEN35_ADMISSION=1

vllm serve Qwen/Qwen3.5-35B-A3B-FP8 \
  --port 9400 \
  --tensor-parallel-size 2 \
  --data-parallel-size 4 \
  --enable-expert-parallel \
  --kv-cache-dtype fp8 \
  --block-size 256 \
  --attention-backend CUSTOM \
  --kv-transfer-config '{
    "kv_connector": "TPURaidenConnector",
    "kv_connector_module_path": "vllm_torchtpu.distributed.kv_transfer.tpu_connector",
    "kv_role": "kv_consumer"
  }'
```

To expose each DP rank of the decode instance on its own port (one API server
per rank, for an external load balancer such as llm-d), add
`--data-parallel-multi-port-external-lb --data-parallel-size-local 4` and
`--additional-config '{"tpu_multiport_dp": {"enabled": true}}'`. Rank `r`
then serves on `--port + r`. All ranks must run on one host: the server refuses
the option with `--nnodes > 1` or `TPU_MULTIHOST_BACKEND=ray`, and
`--data-parallel-size-local` must equal `--data-parallel-size`. Each rank sets
up the TPU slice of all `--data-parallel-size` ranks, so with a smaller local
size that slice includes ranks this host never starts; the server cannot check
this, because vLLM starts every rank with a local size of 1. The ranks also
use fixed ports on the host, which must be free (`--data-parallel-rpc-port` is
29550 and `TORCH_TPU_BASE_PORT` 8070 by default):

* `--data-parallel-rpc-port + 1`: the TorchTPU DP master port, unless
  `TORCH_TPU_DP_MASTER_PORT` is set.
* `--data-parallel-rpc-port + 100` to `+ 104`: vLLM's DP group ports.
* `TORCH_TPU_BASE_PORT + i` for each device of the slice, that is
  `--data-parallel-size` × `--tensor-parallel-size` ×
  `--pipeline-parallel-size` × `--prefill-context-parallel-size` devices: the
  slicebuilder addresses, unless `TORCH_TPU_SLICEBUILDER_ADDRESSES` lists one
  address per device.

To spread requests over the ranks with the proxy below, list each rank in it:
`--decoder-hosts` once per rank and `--decoder-ports 9400 9401 9402 9403`.

### Step 4: Launch the Disaggregated Proxy Server

```bash
python examples/disagg/toy_proxy_server.py \
  --host 0.0.0.0 \
  --port 8000 \
  --prefiller-hosts <PREFILL_HOST_IP> \
  --prefiller-ports 8400 \
  --decoder-hosts <DECODE_HOST_IP> \
  --decoder-ports 9400
```

---

## 3. Decode Capacity Preemption & Error Contract

When a Decode instance (`kv_role="kv_consumer"`) runs with `kv_load_failure_policy="fail"` (the upstream vLLM default), `vllm-torchtpu` aborts `RUNNING` requests that are evicted due to KV cache capacity pressure instead of returning them to `waiting` to recompute prompts locally on the decode pool. Administrative prefix cache resets (`reset_prefix_cache`) continue to requeue requests without aborting them.

### Proxy & Router Error Contract

Aborted victims emit a single terminal `EngineCoreOutput` once the preemption step's `finished_req_ids` drains:

* `finish_reason`: `"error"` (`FinishReason.ERROR`)
* `stop_reason`: `"kv_cache_preempted"`
* `kv_transfer_params`:

```json
{
  "kv_transfer_error": {
    "status_code": 500,
    "status_name": "model.KVCachePreempt",
    "status_message": "D-side request was preempted due to KV cache capacity."
  }
}
```

Preemption metrics (`vllm:num_preemptions`, `vllm:request_num_preemptions`, and `EngineCoreEventType.PREEMPTED`) are still recorded alongside `vllm:request_success{finished_reason="error"}` so capacity evictions remain observable in engine logs and dashboards.

### Configuration & Override

Capacity-preemption abort follows `kv_load_failure_policy` by default (`"fail"` enables abort; `"recompute"` keeps local recomputation). To override this behavior independently of `kv_load_failure_policy`, set `additional_config.abort_on_preemption` (`bool`) on the `kv_consumer` instance:

```bash
# Keep preempt-and-recompute on capacity eviction while keeping kv_load_failure_policy="fail"
--additional-config '{"abort_on_preemption": false}'

# Enable capacity-preemption abort even when kv_load_failure_policy="recompute"
--additional-config '{"abort_on_preemption": true}'
```

---

## 4. Decode-Leg Scheduler (`PrefixAwareScheduler`)

`--scheduler-cls vllm_torchtpu.core.prefix_aware_scheduler.PrefixAwareScheduler` admits, among the first 64 waiting requests, the one with the fewest uncached prompt tokens first (preempted requests before all others). On a decode instance (`kv_role="kv_consumer"`) it also:

* **Runs decoding requests before partial prefills.** Each step moves the decoding requests (those vLLM does not mark `is_prefill_chunk`) ahead of the prefilling ones in `running`, keeping their order, so a prefill chunk cannot take the step's token budget first. vLLM's FCFS preemption takes the last running request, so under KV cache pressure a request that is still prefilling is preempted (or, under section 3, aborted) before any decoding one.
* **Promotes in each waiting queue.** Once per step, just before vLLM's waiting scan, the warmest request of `kv_holding_waiting`, of `waiting` and of `async_kv_waiting` (vLLM's `--max-num-inflight-kv-loads`) moves to the head of its queue. vLLM still picks between the heads of `waiting` and `async_kv_waiting` by arrival time, and starts loads from `async_kv_waiting` alone while no running slot is free.
* **Memoises prefix-cache lookups across steps.** A `find_longest_cache_hit` result is reused while none of the block hashes it probed has changed. The patch registry's `prefix_change_log` entry keeps the epoch and the change log on the scheduler's block pool only. The first 64 reuses are checked against a fresh lookup, and a mismatch turns the memo off. The memo stays off when a KV cache manager has a block pool of its own, and when `tpu_scheduler.promote_warmest` is false.
* **Logs telemetry** once a minute (below).

Any other engine (no KV transfer, `kv_producer` or `kv_both`) keeps the warmest-first admission alone, unless `tpu_scheduler.promote_warmest` is false (below).

### Options (`tpu_scheduler`)

The `tpu_scheduler` section of `--additional-config` (`vllm_torchtpu/core/scheduler_options.py`) takes three booleans. Each defaults to the behaviour without it, and an unknown key or a non-boolean value is refused at startup.

| Option | Default | Effect |
| :--- | :--- | :--- |
| `promote_warmest` | `true` | `false` turns the warmest-first promotion off on every engine, so requests are admitted in FCFS order. On a decode instance it also keeps the lookup memo off, since only the promotion reads it. |
| `kv_prefetch` | `false` | On a decode instance with a KV connector (refused elsewhere), starts remote KV loads for the head of `waiting` while the running set is full, holding at most 8 such requests and keeping 512 blocks free for the running set. Refused together with vLLM's `--max-num-inflight-kv-loads`. |
| `decode_inflight_throttle` | `false` | On a decode instance with decode context parallelism > 1 (refused elsewhere), refuses a new remote load while 16 are in flight, and otherwise reserves the largest of vLLM's own async-load reservation, 128 blocks and 8 blocks per running or in-flight request. |

```bash
--additional-config '{"tpu_scheduler": {"kv_prefetch": true, "decode_inflight_throttle": true}}'
```

The promotion runs where vLLM runs its cache-aware reorder (`_reorder_waiting_by_cached_prefix`), which it replaces: after vLLM's `new_step_starts()` and the running requests, so a prefix the previous step computed counts as cached, as it does for the waiting scan's own lookup. It reads vLLM's two options for that reorder the same way: `--cache-aware-admission-window` is how many requests at the head of each waiting queue it scores (64 when unset), and `--cache-aware-admission-threshold` (vLLM's default 0.5) is the KV cache usage below which it does not promote; with the window unset it promotes on every step. vLLM skips that call on a step that preempted a request, while all requests are paused, and on a step that defers prefills (DP prefill balancing or `--prefill-schedule-interval` above 1); no promotion runs on those steps.

Do not set this scheduler on a pipeline-parallel (PP > 1) instance: the platform then keeps the configured class and turns its pipeline chunk sizing off. Leave `--scheduler-cls` unset there, so that the platform installs its pipeline chunk scheduler.

### Telemetry

On a decode instance the scheduler logs one line a minute:

```text
prefix-scheduler telemetry: decoding=<n> prefilling=<n> sched_tokens=<n> stop=<reason> inflight_reserved=<n> min_steps=<n> min_small_steps_waiting=<n> min_stops=<reason>:<count>,...
```

| Field | Meaning |
| :--- | :--- |
| `decoding`, `prefilling` | Running requests that decode, or still prefill, after the sampled step. |
| `sched_tokens` | Tokens scheduled in the sampled step. |
| `stop` | What ended vLLM's waiting scan in the sampled step: `align0` (the head request's Mamba block-aligned chunk came out 0 tokens), `idle` (nothing waited), `preempted`, `max_running`, `budget` (no token budget left), `drained` (every waiting request was admitted or deferred) or `other`. |
| `inflight_reserved` | Blocks a new remote load must leave free: vLLM's own async-load reservation, or the `decode_inflight_throttle` reservation when that option is on (`1 << 30` or more means new loads are refused). |
| `min_steps` | Steps since the previous line. |
| `min_small_steps_waiting` | Steps that started with requests waiting, scheduled at most two KV cache blocks of tokens, and left a request that vLLM has not deferred waiting. |
| `min_stops` | The `stop` of each step that started with requests waiting, counted by reason. |

A second line, `paw-memo telemetry: xstep=<on> xstep_hits=<n> computes=<n> verified=<n>`, reports the memo's counters. With `kv_prefetch` on, a third line once a minute, `kv-prefetch telemetry: started_at_cap=<n> lifted_steps=<n> held_skips=<n> full_refusals=<n> held=<n> running=<n> waiting=<n>`, reports the loads started while the running set was full, the steps that ran with the cap lifted, the KV-holding requests skipped at the cap, the loads refused because 8 requests were held, and the current held, running and waiting counts; the first four are totals since startup. Running and waiting request counts and KV cache usage are in vLLM's own stats log.

---

## 5. Reference Launch Scripts & GKE Manifests

| Script / Manifest | Description |
| :--- | :--- |
| `examples/disagg/launch_qwen35_p4d2_v2_baseline.sh` | Single-host Qwen3.5 P/D launcher (Prefill and Decode on one host, `TPURaidenConnector` + offloading via `TPUMultiConnector`). |
| `examples/disagg/launch_qwen35_disagg_multihost.sh` | Turnkey launcher for Qwen3.5 P/D disaggregation supporting `ROLE=controller\|prefill\|decode\|proxy\|all`. |
| `examples/disagg/launch_dsv4_disagg_multihost.sh` | Turnkey launcher for DeepSeek-V4 multi-host P/D disaggregation. |
| `examples/disagg/run_qwen35_raiden_pcp8_dp8_live_pair.sh` | Live pair script demonstrating heterogeneous resharding from Prefill (`PCP=8`) to Decode (`DP=8`). |
| `.buildkite/kubernetes/manifests/workloads/qwen3.5-397b-1p1d.yaml` | GKE JobSet manifest for `Qwen3.5-397B-A17B` 1P1D disaggregated serving. |
| `.buildkite/kubernetes/manifests/workloads/kimi-k3-1p1d-4dp8tp.yaml` | GKE JobSet manifest for `Kimi-K3` 1P1D disaggregated serving. |

---

## 6. Key Raiden Environment Variables

| Variable | Default | Description |
| :--- | :--- | :--- |
| `TPU_USE_RAIDEN_KV_CACHE_MANAGER` | `0` | Enables the Raiden-compatible KV cache block layout and manager. |
| `TPU_RAIDEN_CONTROLLER_ADDRESS` | `""` | `host:port` of the Raiden coordinator (`run_raiden_controller.py`). |
| `TPU_RAIDEN_JOB_NAME` | `""` | Logical role identifier (`prefill` or `decode`) registered with the Raiden controller. |
| `TPU_RAIDEN_ENGINE_ID` | `"0"` | Unique engine replica ID within the job role. |
| `TPU_RAIDEN_TRANSFER_PARALLELISM` | `8` | Number of source ranks that transfer KV blocks in parallel (source rank transfer parallelism). Must be `1` when `TPU_RAIDEN_DSV4_ADMISSION=1` (validated at startup). Distinct from `TPU_RAIDEN_TRANSFER_STREAMS`, which sets the TCP stream count of each push. |
| `TPU_RAIDEN_RESHARD_IMPL` | `"controller"` | KV resharding implementation (`controller` or `host`) when Prefill and Decode shardings differ. |
| `TPU_KV_RESHARD_TRANSPORT` | `"raiden"` | **Deprecated** (new deployments do not need to set it). Transport selector for KV cache resharding, kept only for external launch-config compatibility; defaults to and accepts only `"raiden"` (case-insensitive). Only `TPURaidenConnector` (and its `TPUConnector` alias) reads and validates it, rejecting any other value (for example the removed `"zmq"`) at startup; engines without that connector ignore it. |
