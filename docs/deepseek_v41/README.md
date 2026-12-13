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
| `deepseek_v41.expert_layout` | a shipped layout name, a path, a `gs://` URI or `contiguous` | `dsv41_flash_ep8_agentx_decode_r2` for `fused_ep_w4a8` at EP8 with 384 experts x 40 layers under `MOE_FUSED_EP_KERNEL_IMPL=push`, `dsv41_flash_ep8_agentx_decode` under v2; otherwise the checkpoint's contiguous expert blocks |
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
qualification. `TPU_EXPERT_PLACEMENT=<name|path>` is the harness alias for a
launcher whose `--additional-config` is fixed; it fills the field in when the
policy left it out and conflicts with a policy that set a different one.

A pure-permutation layout (one copy of every expert, no spare slot) under
`fused_ep_w4a8` is applied router-ordered instead: the router's rows (gate
weight, score biases, hash-table ids) load in slot order, so the router scores
slot ids and no slot table is consulted in the forward. Top-k then picks the
same experts in the same order as the unplaced model except where two scores
tie exactly, and every id the router emits is a slot id: a consumer that reports
routed experts maps them back through `expert_placement.router_order`.
`dsv41_flash_ep8_agentx_decode` is such a layout, fitted per layer on served
AgentX decode routing so the experts one decode step selects together sit on
different ranks (the push MoE layer waits for the rank that visits the most of
them).

A layout whose ranks each lead with such a permutation's slots and hold, in
their spare slots, one more copy of distinct experts of other ranks is applied
router-ordered too: the copies are late-bound replicas. The router still scores
the primaries; in a decode-sized step (the push layer's exchange-tables path) the
routing-exchange kernel binds each replicated expert some rank selected to the
copy whose rank visits fewer experts, from the exchanged counts every rank
holds, so no step pays a slot-table lookup or splits an expert's rows over two
copies. Larger steps use the primaries. `dsv41_flash_ep8_agentx_decode_r2`
adds two replicas per rank and layer to `dsv41_flash_ep8_agentx_decode`
(`scripts/dsv41_bench/expert_layout/late_replicas.py`; about 1.6 GB of HBM per
rank) and is the default of the typed `deepseek_v41` policy at EP8
(`dp * pcp * tp == 8`, 384 experts, 40 layers) under the push kernel
(`MOE_FUSED_EP_KERNEL_IMPL=push`, the only one that binds replicas); under v2
the default is `dsv41_flash_ep8_agentx_decode`. Neither applies with EPLB,
hierarchical EP or non-linear placement (the legacy env aliases keep the
contiguous blocks). A user-supplied layout of the same shape (a permutation's
slots first, one copy each of other ranks' experts after) also takes the
late-bound path, and so needs the push kernel.
`contiguous`, or an exported empty `TPU_EXPERT_PLACEMENT`, keeps the
checkpoint's blocks.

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
