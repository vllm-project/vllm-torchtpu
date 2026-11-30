# DeepSeek V4.1 on TorchTPU

Serving registers `deepseek_v41.v2.model:DeepseekV41ForCausalLM` and the v2
DSpark draft. Model construction, checkpoint names and cache ownership follow
pinned vLLM v0.31.1rc0. The v1 modules remain a standalone test reference;
they are no longer a selectable serving backend.

## Serving configuration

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
| `deepseek_v41.dynamic_indexer_groups` | `true`, `false` | `false` |
| `engram_config.cpu_offload` | `false`, `true` | `false` (legacy TPU default) |

On v7x with TP=1 and a 1M context limit, dynamic grouping uses an FP8 indexer
for the 512K compressed and 1M candidate-publishing score widths. Each group
can hold all rows in the runner's current query bucket. The group count allows
a chunk-sized split with spare rows at whole-request boundaries.
Grouped decode uses chunk-aligned buckets and request counts whose maximum
query rows also align to the chunk. Each bucket reuses its graph when the
group boundaries change. The first step targets one chunk's worth of requests
per group. The host computes both plans during the forward pass for use on
the next step. Both layers keep request order and split by request count.
They evaluate tuned cuts and larger first groups with a balanced tail using
the same two-stage score/select model. L14 counts compressed KV keys and L20 counts full KV
keys. Both use the busiest SparseCore lane and one v7x timing coefficient
per 32-row select wave. Layers that consume published candidates use the
prepared sparse indexer. Short batches can be slower than the default static
path. For 48-request batches at the 512K score width, the static path uses
different score tile boundaries and an unordered selector. Enabling dynamic
grouping can change which tokens are selected near the top-512 cutoff.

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
qualification. `TPU_EXPERT_PLACEMENT=<name|path>` is the harness alias for a
launcher whose `--additional-config` is fixed; it fills the field in when the
policy left it out and conflicts with a policy that set a different one.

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
