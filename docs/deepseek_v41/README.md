# DeepSeek V4.1 on TorchTPU

Serving registers `deepseek_v41.v2.model:DeepseekV41ForCausalLM` and the v2
DSpark draft. Model construction, checkpoint names and cache ownership follow
pinned vLLM v0.31.1rc0. The v1 modules remain a standalone test reference;
they are no longer a selectable serving backend.

## Serving configuration

Use `--compilation-config '{"compile_sizes":[288,2048]}'` to precompile those
query-token buckets. CSA2 selects its gather chunk size at compile time from
the padded query shape on each rank. The 288-row bucket uses three 96-row
chunks (48 requests × 6 verify tokens at full load), and the 2048-row bucket
uses one chunk. Other buckets up to 512 rows use one chunk, and larger buckets
use 128-row chunks.

Match buckets to the query rows a rank commonly schedules. For example,
48 requests verifying six tokens each fill 288 rows, while sixteen new
128-token prompts fill 2048 rows. A smaller batch can also enter a larger
bucket when another data-parallel rank needs it.

The following four-chip v7x measurements used synthetic inputs and 64 local
query heads. Times are median gather + attention call latency in microseconds
over 24 interleaved rounds. Each row compares two chunk sizes at the **same
padded bucket**. Bold marks the chunk size selected by the adapter.

| Query rows per rank | Workload (active requests × new query rows) | Prior context per request | Split chunk / µs | Full chunk / µs |
| ---: | --- | ---: | ---: | ---: |
| 288 | 48 × 6 verify | 96K | **96 / 324** | 288 / 325 |
| 768 | 128 × 6 verify | 8K | **128 / 546** | 768 / 466 |
| 2048 | 1 × 2048 prefill | 96K | 128 / 1195 | **2048 / 1107** |
| 2048 | 16 × 128 prefill | 0 | 128 / 1917 | **2048 / 1466** |
| 2048 | 1 × 1 decode, padded to 2048 | 96K | 128 / 1912 | **2048 / 1536** |

Adding 768 to `compile_sizes` selects the 128-row split shown above.
To compare serving bucket lists, replay the same request mix with each list
so that the comparison includes padding and the rest of the model. The 2K
rule applies to every supported local head count. At 128 local heads, a
full chunk increased call latency by 13.2% for one long prefill and 13.7%
for a mixed prefill/verify batch relative to 128-row chunks.

For serving prefill throughput, profile the seven complete encoder middle
chunks of the DP8 cached-extend case (96K cached prefix, 16K new tokens,
one request per rank). Measure the time between consecutive chunk starts
on each logical TPU core in XPlane. Take the slowest of the eight cores
for each chunk, then the median across the seven chunks. Report that device
step time in milliseconds and effective new input tokens per second per
physical chip. Each chip serves two ranks with 2044 valid rows each, so the
rate is `4088 / device_step_seconds`. Report host output cadence separately.

Keep topology, KV dtype, scheduling, compilation buckets and speculation in
vLLM's standard arguments. Engram placement uses the existing typed
`--engram-config`; TPU performs host lookups rather than CUDA UVA accesses.
Two TPU-specific decisions use vLLM's OOT config transport:

```bash
--engram-config '{"cpu_offload":true}' \
--additional-config '{"deepseek_v41":{"execution":"ced","moe":"fused_ep_w4a8"}}'
```

`models/vllm/deepseek_v41/config.py` parses that namespace into a frozen typed
policy, rejects unknown keys and invalid values, validates combinations, and
publishes canonical defaults before workers are created. Consumers use that
policy rather than reading the dictionary themselves. The canonical values
participate in vLLM's existing additional-config hash and worker serialization.
This transport avoids patching upstream's CLI/enums: its pinned `moe_backend`
enum has no TPU fused-EP entry. Leave `--moe-backend=auto` for this model.

| Choice | Values | Default without legacy exports |
| --- | --- | --- |
| `deepseek_v41.execution` | `full`, `ced` | `full` |
| `deepseek_v41.moe` | `gmm`, `fused_ep_w4a8` | `gmm` |
| `deepseek_v41.expert_layout` | a shipped layout name, a path or a `gs://` URI | unset (the checkpoint's contiguous expert blocks) |
| `engram_config.cpu_offload` | `false`, `true` | `false` (legacy TPU default) |

`fused_ep_w4a8` explicitly selects FP4 weights with FP8 activations; selecting
it is a numeric choice, not a layout optimization. It requires EP and supported
FP4 expert layers. It uses row-padded scales, a sharded routing plan and kernel
height tuning. The old enable flags and deployment token threshold cannot
silently move it to GMM. Unsupported weight/mesh/hardware contracts stop loading
with an error; the generic `gmm` choice remains available. Other models retain
their existing MoE admission behavior.

`expert_layout` selects a static expert layout for the fused EP kernel
(`src/vllm_torchtpu/expert_placement.py`): a JSON table naming, per MoE
layer, which global experts each EP rank holds and in what slot order, with
spare slots holding replicas of hot experts so that the slowest device of
the lockstep step carries close to the mean device's rows. Every copy holds
the same bytes and the kernel maps a token's selected experts to slots after
top-k, so each token's output is bit-identical to the unplaced model; only
where the matmuls run moves. It requires `moe=fused_ep_w4a8`, linear expert
placement, no vLLM EPLB and no hierarchical EP; the layout's file digest
enters the compile hash. Shipped layouts live under
`src/vllm_torchtpu/expert_placements/` and are solved from a routing tap with
`scripts/dsv41_bench/expert_layout/solve_layout.py` (DeepInfer's policy with
a one-copy-per-rank constraint) and vetted with `check_layout.py`:
`dsv41_flash_dp32_c768` (32 ranks x 13 slots, DSpark draft 5) for DP32 at
24 requests per rank, `dsv41_flash_dp8_c384_r1` (49 slots) and
`dsv41_flash_dp8_c384_perm` (48, a permutation) for the single-host
qualification, and `dsv41_flash_dp8_prefill_r4` (52 slots, +4 replicas per
rank, no draft group) for DP8 cached-extend prefill. `TPU_EXPERT_PLACEMENT=<name|path>` is the
harness alias for a launcher whose `--additional-config` is fixed; it fills the
field in when the policy left it out and conflicts with a policy that set a
different one.

### Cached-extend prefill overlap

Split CSA2 output-projection / shifted mHC / MoE FP8 `all_gather` overlap arms
automatically on TPU v7 decoder layers for eligible prefill buckets
(`t_loc >= 1536`, `t_loc % 256 == 0`, TP1, `moe=fused_ep_w4a8`, non-push
kernel) when dynamic EPLB is off (`TPU_MOE_EPLB_DYNAMIC=0`, the default).
Decode buckets, smaller prefill buckets, unsupported shapes, and dynamic-EPLB
runs (`TPU_MOE_EPLB_DYNAMIC=1`) skip the split path and use the existing
unsplit ops unchanged.

To run DP8 cached-extend prefill with the shipped prefill expert layout via
`scripts/dsv41_bench/serve_cached_prefill.sh`, select the layout in
`--additional-config`:
`'{"deepseek_v41":{"execution":"ced","moe":"fused_ep_w4a8","expert_layout":"dsv41_flash_dp8_prefill_r4"}}'`
(or pass `TPU_EXPERT_PLACEMENT=dsv41_flash_dp8_prefill_r4` when the launcher
omits `expert_layout`). The benchmarked prefill runs also set
`TPU_DEEPSEEK_V41_MHC_EARLY_PREP=0`.

`ced` deliberately approximates decoder SWA state and is not numerically
equivalent to a full decoder pass for long prompts. It processes all encoder
rows, publishes global KV, and evaluates the decoder prompt tail. Prefix caching
requires upstream SWA bounded replay; PCP must be one. Full forward remains the
quality reference. Existing target compilation buckets are unchanged: a 24-row
bucket is not padded to 48 to obtain a preferred kernel shape.

Sequence parallelism follows upstream's topology policy. Local-Q follows the
actual attention path and its weight/layout contracts. Encoder splitting derives
from the last host-offloaded Engram layer and row ownership; these are not
independent serving switches. The old TP-only SP opt-in has been removed.

## Migration

Remove the selectors listed in [kernel routes](kernel_routes.md). The old
`TPU_DEEPSEEK_V41_CED` and `TPU_DEEPSEEK_V41_ENGRAM_CPU_OFFLOAD` exports are
transitional aliases, resolved before worker creation. Legacy fused-EP enable
exports can initialize an omitted policy. Explicit config conflicting with these
aliases fails; matching aliases warn. Remove the aliases after downstream
launchers have migrated rather than maintaining two permanent interfaces.
`TPU_DEEPSEEK_V41_IMPL=v1` is rejected; remove the implementation selector.
Runtime settings such as `LIBTPU_INIT_ARGS` remain environment variables.

TP1/DP>1 requires EP and CPU Engram placement. The existing
`engram_config.dp_shared_memory` controls whether node-local replicas share a
host table or hold/exchange head shards. Shared tables require a shared IPC
namespace and approximately 190 GiB of `/dev/shm` for Flash, plus runtime space.
The host-placement choice does not change the checkpoint's numeric format.

## Benchmarks and CI

- `scripts/dsv41_bench/serve_cached_prefill.sh`: TP1/DP8, CED, CPU Engram,
  fused EP W4A8 and DSpark K5. Trailing serve arguments can override scheduler
  limits or compilation buckets.
- [server steps](../../scripts/dsv41_bench/server_steps/README.md): frozen-input
  cached extend and steady decode; formal measurements exclude profiling.
- `scripts/vllm/benchmarking/configs/deepseek-v41-flash-dp8-ep.sh`: DP8 full
  forward smoke and GSM8K. The accuracy floor is inherited from the previous
  TP8 quality gate; it is not a newly measured DP8 baseline.
- `.buildkite/pipeline_dsv41.yml`: CPU policy/route checks, TPU scorer/route
  correctness, DP8 quality and the two DP8 performance scenarios.

The six TP8 serving configs and the old `bench_100k_prefill.sh` /
`integrated_prefill_suite.sh` launchers have been retired. Standalone kernel
benchmarks and generic HTTP/decode clients remain useful and are retained.
DSpark loading uses the draft config/context so EP filtering selects the draft's
expert count rather than the target's.

## Validation limits

Tuning measurements in the kernel tables identify the runtime they were measured
on. The epic upgrade to JAX 0.11.2 / libtpu 0.0.50 / TorchTPU 0.2.0rc1 requires
fresh accelerator validation; old measurements are not evidence for these pins.
The configuration convergence is a draft until its current-head CI, quality and
performance results have been reviewed. Kernel correctness at long context does
not substitute for a 512K Agent evaluation.
