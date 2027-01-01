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
- `settings.py`: settings that apply only to Qwen3.5.
- `hooks.py`: this model's implementation of the shared-core hooks.
- `validation/`: serving configs, golden outputs, and accuracy and performance
  baselines for this model's production configs.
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
Qwen3.8-2.4T, and so do every other model and the PCP prefills.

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
