# Qwen3.5 MoE (`qwen3_5`)

TPU model directory for the Qwen3.5 mixture-of-experts checkpoints
(`Qwen3_5MoeForConditionalGeneration` / `Qwen3_5MoeForCausalLM`):

- [`Qwen/Qwen3.5-397B-A17B-FP8`](https://huggingface.co/Qwen/Qwen3.5-397B-A17B-FP8)
- [`Qwen/Qwen3.5-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen3.5-35B-A3B-FP8)

- **Support tier**: `Experimental`
- **Owners**: `@mshrihari3`, `@benliangw`, `@caojx-google`,
  `@kyuyeunk`, `@xuefgu`, `@lxhfirenking`, `@Caslyn`, `@Lumosis`,
  `@patemotter`, `@hmhsu`
- **Tracking issue**:
  [#3210](https://github.com/vllm-project/vllm-torchtpu/issues/3210)

The native model code stays in `models/vllm/` for now (`qwen3_5_patch.py`,
`qwen3_5_mtp.py`, and `qwen3_next_patch.py`, which Qwen3.5 shares with
Qwen3-Next). Moving it is a separate change.

## Directory Layout

The top-level files are the path that works consistently on the production
configs below. Hill-climbing work (new kernels and features still being
measured) goes in `experimental/` and moves to the top level with `git mv` once
its end-to-end results are validated. Each entry is added by the first change
that needs it:

- `kernels/`: Qwen3.5-only kernels and model-owned copies of reference kernels
  (each copy records its source path and commit hash in its header).
- `ops/`: the torch custom-op bridges that run those kernels inside vLLM's
  layers (see [Fused kernels](#fused-kernels)).
- `settings.py`: settings that apply only to Qwen3.5. They are read from
  `--additional-config '{"qwen3_5": {...}}'` for
  `Qwen3_5MoeForConditionalGeneration`, whose config hook parses them at
  engine start, so unknown keys and wrongly typed values fail there; other
  models do not read the section. A setting is added by the change that
  implements it (see [Settings](#settings)).
- `hooks.py`: this model's implementation of the shared-core hooks. Its config
  hook is registered in vLLM's `MODELS_CONFIG_MAP`: it keeps vLLM's own
  Qwen3.5 checks and validates the settings. It sets no serving default; a
  default measured for this model is added there by the change that measured
  it (see its docstring). It also holds the rules that turn the fused kernels
  on, and the patches they need, which `patch_registry.PATCHES` registers.
- `validation/`: serving configs, golden outputs, and accuracy and performance
  baselines for this model's production configs. The first entries are the
  1P1D accuracy gates and the serving configs of the two prefill/decode
  disaggregated decode layouts whose legs they run (see
  `validation/README.md`). The other InferenceX AgentX submission points are
  in `scripts/vllm/benchmark/inferencex/qwen3.5/agentx/`.
- `experimental/`: hill-climbing kernels and features that are not yet part of
  the production configs.

The compile cache key covers the paths in `_RUNTIME_CACHE_KEY_PATHS` plus
every `kernels/`, `ops/` and `adapter/` directory under `vllm_torchtpu/models/`, so keep
custom-op bridges and kernel copies in those directories. Another file the graphs
depend on, or a model setting that changes a graph, enters the key through
`register_compile_cache_key` (`compilation/tpu_compiler.py`), called from
runner-side code that runs before the first compile, such as the runner's
`__init__`, not from `register()`.

## GDN kernel copy

`kernels/gdn` is a copy of the shared fused Conv1D-GDN v3 kernel
(`kernels/gdn/v3`), the home for GDN changes validated only on this model's
configurations. `shared_features()` in `__init__.py` turns it on, through the
shared feature `gdn_kernel_module`, only for a configuration whose architecture
is a Qwen3.5 MoE one and whose text config's hidden size and GDN geometry and
tensor-parallel size match an entry of `GDN_KERNEL_COPY_CONFIGS`:
Qwen3.5-397B-A17B at TP1, TP2 and TP8, and Qwen3.5-35B-A3B at TP4. Every
configuration that matches no entry runs `kernels/gdn/v3`, including
Qwen3.5-122B-A10B (Qwen3.5-397B-A17B's GDN geometry, hidden size 3072) and
Qwen3.8-2.4T (outside its decode profile), and so do every other model and the
PCP prefills.

- **Copy again.** Main's changes to `kernels/gdn/v3` are not picked up
  automatically, and a merge or rebase onto main does not take the copy again:
  the copy stays pinned at the main commit its header records. Once the copy is
  on main, moving it to a newer `kernels/gdn/v3` changes the kernel that the
  configurations in `GDN_KERNEL_COPY_CONFIGS` run, so it is a change of its own,
  with end-to-end TPU results on C1 or C3 first, like any other change to the
  copy. A bug fix to `kernels/gdn/v3` is checked against the copy when it lands
  on main (R-3.2). Each file's header names the main commit it was copied at and
  lists its changes from that source; reviews and fold backs compare the copy
  with `kernels/gdn/v3` at that commit.
- **Fold back.** A Qwen3.5 change moves into `kernels/gdn/v3`, through a
  review by the GDN kernel owners, once it has end-to-end TPU results on one of
  the production configs below (C1 or C3) and either keeps every value (bit for
  bit in Pallas interpret mode) or is gated by shape in the shared kernel.
- **Delete.** When the copy equals `kernels/gdn/v3` again apart from its
  headers, it is deleted, together with the `gdn_kernel_module` shared feature
  and `GDN_KERNEL_COPY_CONFIGS`.
- **Add a configuration.** A checkpoint or tensor-parallel size is added to
  `GDN_KERNEL_COPY_CONFIGS` in the change that validates it on the copy. A
  checkpoint is keyed by its hidden size and GDN geometry, because the GDN
  geometry alone is shared (Qwen3.5-122B-A10B has Qwen3.5-397B-A17B's).

## Experimental kernel copies

`experimental/kernels/` holds the Qwen3.8-2.4T decode profile's kernels:
copies of shared kernels with that profile's changes (`gmm_v2.py` from
`kernels/megablox/gmm_v2.py`, `router_topk.py` from `kernels/router_topk.py`,
`gdn/` from `kernels/gdn/v3`, `batched_rpa/` from
`kernels/experimental/batched_rpa`, `barrier.py` from
`kernels/collectives/util.py`) and the kernels only this folder runs.
The shared originals keep main's code, and only the profile's shared features
reach the copies.

- **Copy again.** Each copy's header names its source path and the main
  commit it was copied at; main's later changes to the source are not picked
  up. Moving a copy to a newer source is a change of its own, with end-to-end
  TPU results on Qwen3.8-2.4T decode.
- **Behind main.** Main changes that landed after a copy's commit, until the
  copy is taken again: `batched_rpa/schedule.py` lacks
  [#4762](https://github.com/vllm-project/vllm-torchtpu/pull/4762) (the
  schedule flush trimmed to filled steps, after f65982e8d), and
  `batched_rpa/wrapper.py` lacks
  [#4793](https://github.com/vllm-project/vllm-torchtpu/pull/4793) (the v7x
  tile cap for sliding windows of 512 and 1024; Qwen3.8 has none).
- **Fold back.** A change moves into the shared kernel, through a review by
  that kernel's owners, once it is gated by shape or keeps every value, and a
  same-rig A/B on a second model shows no slower step (each feature's
  `TODO(yinlin09)` in `model_features.py` names the condition).
- **Delete.** When a copy equals its source again apart from its header, it is
  deleted together with the shared feature that names it.

## Fused MoE copy

`experimental/ops/fused_moe.py` is a copy of the shared grouped-matmul MoE
(`fused_moe_func` and `moe_gmm` of `layers/core/fused_moe_gmm.py`) that the
ragged all-to-all exchange (`experimental/ops/ragged_a2a_core.py`) runs as its
local MoE. Its expert step runs `experimental/ops/gmm.py`: the fused expert MLP
and the expert weight lookahead on `experimental/kernels/gmm_v2.py` (decode
paths `a2a_fused_expert_mlp` and `a2a_weight_lookahead`). The exchange hands
the copy the settings of `USE_MOE_SPARSE_CORE`, `ONEHOT_MOE_PERMUTE_THRESHOLD`,
`TPU_MOE_OWNER_OUTPUT_MODE` and `TPU_MOE_DENSE_EXPERT_THRESHOLD` from its own
section, `tpu_moe_exchange`, not from those environment variables; the
import-time selectors the copy shares with `fused_moe_gmm.py`
(`TPU_MOE_SINGLE_SORT`, `TPU_MOE_COUNTING_SORT` and
`RAGGED_GATHER_REDUCE_VERSION`) still come from the environment. Its
local-routes step runs `experimental/ops/exchange_gmm.onehot_moe_local_routes`.
MoE layers outside the exchange run `layers/core/fused_moe_gmm.py`.

- **Copy again.** The header names the main commit the copy was taken at and
  lists its changes from that source; main's later changes to
  `fused_moe_gmm.py` are not picked up. Moving the copy to a newer source is a
  change of its own, with end-to-end TPU results on Qwen3.8-2.4T decode.
- **Move.** Once Qwen3.5's model code moves into `models/qwen3_5/`, the copy
  and the exchange move with its MoE method: a MoE method this directory owns
  (as `models/qwen4_exp` has) runs the exchange itself, without the shared
  feature `moe_exchange_module`.
- **Fold back.** If core adopts the fused expert MLP
  ([#4111](https://github.com/vllm-project/vllm-torchtpu/pull/4111)), the copy
  folds into `fused_moe_gmm.py` through a review by its owners: the expert
  step and the local-routes step move there, each gated by shape or keeping
  every value.
- **Delete.** When the copy equals `fused_moe_gmm.py` again apart from its
  header, the exchange runs the shared `fused_moe_func` and the copy is
  deleted.

## Qwen3.8-2.4T decode profile

```text
TPU_ROPE_CACHE_TRUNCATE=1 TPU_ROPE_CACHE_ROW_MAJOR=1 \
  LIBTPU_INIT_ARGS=--xla_mosaic_unsafe_allow_multicore_remote_dma=true \
  vllm serve <checkpoint> ... --additional-config '{
    "model_plan": {"profile": "qwen3.8-2.4t-decode"},
    "tpu_decode_fast_paths": {"enabled": true},
    "tpu_moe_exchange": {"skip_padded_tokens": true}}'
```

The command serves with main's rope caches (`tpu_rope_in_graph` off), which
`TPU_ROPE_CACHE_TRUNCATE=1` and `TPU_ROPE_CACHE_ROW_MAJOR=1` cut to the model
length and lay out row-major; in-graph RoPE (`"tpu_rope_in_graph": true`) made
this profile's decode steps 1.5% slower.

Under Ray DP (`TPU_MULTIHOST_BACKEND=ray`), vLLM forwards only `VLLM_*`
variables to the engine actors, so forward the three above too; without
`LIBTPU_INIT_ARGS` weight load refuses the SC dispatch on a TPU with
SparseCore, and without the other two the rope caches keep main's length and
layout:

```bash
export VLLM_RAY_EXTRA_ENV_VARS_TO_COPY="TPU_ROPE_CACHE_TRUNCATE,TPU_ROPE_CACHE_ROW_MAJOR,LIBTPU_INIT_ARGS"
```

The profile turns on the features below for Qwen3.8-2.4T (the text config
`QWEN3_8_2_4T` in `__init__.py`), each served by `experimental/`:
`shared_features()` turns on the shared features, and the model hooks
`register()` registers give `model_all_reduce`. `"off": ["<feature>", ...]` in
`model_plan` leaves the listed features at their defaults. The profile on
another Qwen3.5 MoE checkpoint, another profile name, an unknown feature, or an
`off` list that leaves `gdn_two_slot_ckpts` or `batched_rpa_kv_page_runs` on
without `gdn_kernel_module` or `batched_rpa_kernel_module` fails at startup;
for other architectures the folder asks for nothing. Without `model_plan`,
shared code runs main's paths.

| Feature | Served by | What it turns on |
| --- | --- | --- |
| `moe_exchange_module` | `experimental/ops/exchange.py` (local MoE: `experimental/ops/fused_moe.py`) | The ragged all-to-all MoE exchange under DP + EP, with the `tpu_moe_exchange` section, and its `a2a_*` decode paths, among them the fused expert MLP and the expert weight lookahead of its local MoE |
| `moe_router_topk_module` | `experimental/ops/router_topk.py` (on `experimental/kernels/router_topk.py`) | The softmax top-k router kernel (decode path `router_softmax_topk`) |
| `gdn_kernel_module` | `experimental/kernels/gdn/` | The GDN verify-window paths (`gdn_*` decode paths) |
| `gdn_two_slot_ckpts` | `True` | Two GDN state blocks per request under speculative decoding |
| `batched_rpa_kernel_module` | `experimental/kernels/batched_rpa/` | The batched RPA decode paths: one-pass verify windows (`verify_window`), interior blocks, full-block copies |
| `batched_rpa_kv_page_runs` | `True` | One DMA for each manager block's kernel pages in batched RPA decode steps |
| `model_all_reduce` | `experimental/ops/tp4_all_reduce.py` (`Tp4AllReduceHooks`) | The hierarchical TP4 all-reduce as the TP all-reduce |

Needs, per feature; where they do not hold, add the feature to `off`:

- `moe_exchange_module` (acts only with the `tpu_moe_exchange` section):
  the section's `skip_padded_tokens` set (`true` keeps padded tokens out of the
  exchange and the routing, `false` exchanges and routes them) and the layout
  "Ragged all-to-all MoE exchange" in `docs/reference/env_vars.md` names;
  startup fails otherwise. On a TPU whose SparseCore the SC kernels take
  (`kernels/sparse_core/support.py`), its SC dispatch (`a2a_sc_dispatch`) needs
  `--xla_mosaic_unsafe_allow_multicore_remote_dma=true` in `LIBTPU_INIT_ARGS`,
  and weight load fails otherwise; on other TPUs the SC dispatch is off (logged
  once).
- `batched_rpa_kv_page_runs`: the batched RPA attention backend
  (`--attention-backend CUSTOM`), HND KV cache pages, the unified KV pool and
  no PCP or DCP; startup fails otherwise.
- `gdn_two_slot_ckpts`: the unified KV pool and no megakernel
  (`VLLM_TPU_MEGAKERNEL`); startup fails otherwise. With fewer than 2 draft
  tokens it does nothing (logged once).
- `model_all_reduce`: a TP group of four cores on two chips (TP rank
  `2 * chip + core`), vLLM's EP group over every rank (it builds one for a
  MoE model), `--enable-expert-parallel` at DP > 1 and no multimodal inputs at
  DP > 1; other layouts keep vLLM's all-reduce and log why. Every rank sums in the fixed order
  `(P0 + P1) + (P2 + P3)`, rounding each pair sum to bf16, not in XLA's
  order; `off` keeps XLA's.

Under the profile, every switch of these features comes from
`--additional-config`, which every engine and worker gets in its `VllmConfig`
(Ray DP engine actors included): the decode paths of the
`tpu_decode_fast_paths` section (`experimental/decode_switches.py`), each on
while its parent is (`enabled`, or the `tpu_moe_exchange` section for the
exchange's `a2a_*` paths) unless its `off` list names it, and the exchange's
typed settings in `tpu_moe_exchange` ("Ragged all-to-all MoE exchange" in
`docs/reference/env_vars.md`). On the exchange's layers that section stands
in for main's `TPU_MOE_SKIP_PADDED_TOKENS`, `USE_MOE_SPARSE_CORE`,
`ONEHOT_MOE_PERMUTE_THRESHOLD`, `TPU_MOE_OWNER_OUTPUT_MODE` and
`TPU_MOE_DENSE_EXPERT_THRESHOLD`, with their defaults; main's MoE paths keep
reading those variables. The `gdn_*` paths that `tpu_decode_fast_paths` turns
on reach the GDN copy as the shared features `gdn_kernel_options` and
`gdn_pooled_kernel_options`. `register()` registers
the model hooks of `model_all_reduce` and a runner setup
(`experimental/hooks.py`) that, under the profile, resolves those switches
before the model loads and adds the whole `experimental/` folder, and the
layers an expert placement places under the exchange, to the compile cache key.
The Raiden layout fingerprint of disaggregated serving records
`tpu_rope_in_graph` (`distributed/kv_transfer/raiden/layout_fingerprint.py`),
so a prefill peer must leave `tpu_rope_in_graph` off as well, or admission
refuses the pair.

## Settings

| Setting | Type | Default | What it does |
| --- | --- | --- | --- |
| `fused_gdn_norm_quant` | bool or null | null: on on the validation entries' legs, off elsewhere and with LoRA | `true` computes the GDN layers' gated norm and the out_proj's FP8 quantization in one kernel, and out_proj's FP8 linear contracts its rows, on any Qwen3.5 engine (refused at engine start with LoRA; loading raises on a GDN layer the kernel cannot serve); `false` keeps `RMSNormGated` and the FP8 linear. See [Fused kernels](#fused-kernels). |
| `fused_qk_norm_rope` | bool or null | null: on on the validation entries' legs, off elsewhere | `true` runs the attention layers' gated q split, q/k norms and rope as one kernel on any Qwen3.5 engine; `false` keeps vLLM's eager path. See [Fused kernels](#fused-kernels). |

Each change that adds a setting adds its row here.

## Fused kernels

Each fused kernel in `kernels/` runs through its bridge in `ops/` and has a
setting. Unset, a kernel runs exactly on the validation entries' legs
(`hooks.is_fused_kernel_leg`): Qwen3.5-397B-A17B on TPU7x, as a prefill leg
(`kv_producer`) at TP1 without context parallelism, or as a decode leg
(`kv_consumer`) at TP2 without decode context parallelism or at TP8 with
DCP4. Every other engine, including C1 and both legs of C3 below, keeps
vLLM's path unless the setting is `true`. Each attention layer decides when
it is built and the GDN layers when the model is loaded, so the decisions
enter the compile cache key as `model:qwen3_5`
(`hooks.fused_kernel_cache_factors`), which both kernels' patches register
with `register_compile_cache_key`.

### q/k norm + rope + gate (`fused_qk_norm_rope`)

- **What it fuses:** `Qwen3NextAttention._project_qkv_gate`'s split of the
  `[q | gate]` projection, the per-head q and k RMS norms and the partial NeoX
  rope, in one Pallas call (`kernels/qk_norm_rope_gate/`, bridge
  `ops/fused_qk_norm_rope.py`), in every attention layer including the MTP
  draft's.
- **Numerics:** the normed q and k are rounded to the activation dtype and
  rotated in f32, as main's eager norm and TPU rope do. On the host, v and
  the gate equal the eager path's bit for bit; q and k may differ in at most
  1 element in 2,048 (at least 4), each by at most 4 bf16 steps of the
  tensor's largest magnitude. The kernel's f32 norm (XLA:CPU) and torch's
  differ in the last few bits, so a value next to a bf16 rounding tie can
  round one step apart on the two paths.
- **In-graph RoPE:** with `tpu_rope_in_graph`, and in an export, whose rope
  sweep drops `cos_sin_cache`, the bridge computes the rope rows from the
  rope's in-graph spec, as the rope's own forward does.
- **When a layer keeps the eager path:** the attention has no output gate,
  the rope is not NeoX style, the rope cache is narrower than the rotary
  dims, the rotary width is odd, the head dim is not a multiple of 128, or
  the positions are multimodal (serve with `--language-model-only`). A
  warning names the reason.
- **Log lines:** `[Attention] Fused q/k norm + rope: <n> query and <m> kv
  heads per device run the fused q/k norm + rope + gate kernel.` when it
  runs; `Qwen3.5 fused q/k norm + rope off: ...` on a Qwen3.5 engine where
  the default leaves it off.

### GDN gated norm + FP8 output projection (`fused_gdn_norm_quant`)

- **What it fuses:** each GDN layer's `RMSNormGated` (`rmsnorm(o) * w *
  silu(z)`) and its out_proj's per-token FP8 quantization, in one Pallas call
  (`kernels/gated_norm_quant/`, bridge `ops/gated_norm_quant_op.py`). The
  bridge sets the fused gated norm hook the GDN layer inherits from vLLM
  (`_fused_gdn_gated_rms_norm`) after the weights load; the layer hands the
  kernel's rows to `out_proj`, whose FP8 linear contracts them with its
  weight, and `out_proj` all-reduces as usual.
- **Numerics:** the normed rows are rounded to bf16, as `RMSNormGated`
  returns them, and quantized by `quantize_block`, the fp8 linear's own
  quantization, so on the host the rows, scales and outputs equal the
  unfused path's bit for bit.
- **When the model keeps `RMSNormGated` + the FP8 linear:** an engine with
  LoRA (a LoRA adapter on `out_proj` needs the unquantized rows, not the
  kernel's FP8 rows), a model without GDN layers, or, with the setting unset, a GDN
  layer the kernel cannot serve (a non-silu or gate-first norm, a grouped
  norm, an out_proj that is not per-channel FP8 in the (k, n) layout, has a
  bias, or runs W8A16 under `TPU_FP8_LINEAR_W8A16_MAX_ROWS`). One log line
  names the layer and the reason. Steps of fewer than 16 rows compute the
  same values with the JAX reference inside the op.
- **An explicit `true` does not fall back:** with LoRA it is refused at
  engine start, and a GDN layer the kernel cannot serve raises
  `NotImplementedError` at load, naming the layer and the reason. A model
  without GDN layers is left alone.
- **Log lines:** `[GDN] <n> layers run the gated norm and out_proj fp8
  quantization as one kernel` when it runs; `[GDN] Fused gated norm + FP8
  quantization not used: <layer>: <reason>.` when a layer keeps the unfused
  path; `Qwen3.5 fused GDN gated norm + FP8 output projection off: ...` on a
  Qwen3.5 engine where the default leaves it off.

## Production Configs

| Config | Layout | Current entry |
| --- | --- | --- |
| C1: interleaved | Qwen3.5-397B-A17B-FP8, 1 host (4 TPU v7x chips, 8 devices), TP1 / DP8 + EP | `scripts/vllm/benchmarking/configs/qwen3.5-397b-fp8-tp1-dp8-ep.sh` (nightly perf and eval) |
| C2: long context | Not defined yet | None |
| C3: disaggregated | Qwen3.5-397B-A17B-FP8, 1 prefill + 1 decode | `.buildkite/kubernetes/manifests/workloads/qwen3.5-397b-1p1d.yaml` (nightly perf) |

Optimizations are folded into these configs once their end-to-end results are
validated, rather than kept as separate benchmark profiles.

## Coordination

Check and claim work items on
[#3210](https://github.com/vllm-project/vllm-torchtpu/issues/3210) before
starting bring-up or optimization work. Changes that need hooks in shared core
directories (`runner/`, `platforms/`, `layers/`, `core/`, `distributed/`,
`offload/`) land first as standalone shared PRs; this directory holds only
Qwen3.5-specific code.
