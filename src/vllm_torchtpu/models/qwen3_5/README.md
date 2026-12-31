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
- **Fold back.** A change moves into the shared kernel, through a review by
  that kernel's owners, once it is gated by shape or keeps every value, and a
  same-rig A/B on a second model shows no slower step (each feature's
  `TODO(yinlin09)` in `model_features.py` names the condition).
- **Delete.** When a copy equals its source again apart from its header, it is
  deleted together with the shared feature that names it.

## Qwen3.8-2.4T decode profile

```text
TPU_MOE_RAGGED_A2A=1 TPU_MOE_SKIP_PADDED_TOKENS=1 vllm serve <checkpoint> ... \
  --additional-config '{"model_plan": {"profile": "qwen3.8-2.4t-decode"}}'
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
| `moe_exchange_module` | `experimental/ops/exchange.py` | The ragged all-to-all MoE exchange under DP + EP (`TPU_MOE_RAGGED_A2A`) |
| `moe_gmm_module` | `experimental/ops/gmm.py` (on `experimental/kernels/gmm_v2.py`) | bf16 activations for every expert weight dtype, the fused expert MLP and the expert weight lookahead (`TPU_MOE_FUSED_EXPERT_MLP`, `TPU_MOE_GMM_WEIGHT_LOOKAHEAD`) |
| `moe_router_topk_module` | `experimental/ops/router_topk.py` (on `experimental/kernels/router_topk.py`) | The softmax top-k router kernel (`TPU_MOE_ROUTER_SOFTMAX_TOPK`) |
| `gdn_kernel_module` | `experimental/kernels/gdn/` | The GDN verify-window paths (`gdn_*` decode paths) |
| `gdn_two_slot_ckpts` | `True` | Two GDN state blocks per request under speculative decoding |
| `batched_rpa_kernel_module` | `experimental/kernels/batched_rpa/` | One-pass verify windows, one-query drafts, interior blocks, full-block copies |
| `batched_rpa_kv_page_runs` | `True` | One DMA for each manager block's kernel pages in batched RPA decode steps |
| `model_all_reduce` | `experimental/ops/tp4_all_reduce.py` (`Tp4AllReduceHooks`) | The hierarchical TP4 all-reduce as the TP all-reduce |

Needs, per feature; where they do not hold, add the feature to `off`:

- `moe_exchange_module` (acts with `TPU_MOE_RAGGED_A2A=1`):
  `TPU_MOE_SKIP_PADDED_TOKENS` set (`1` keeps padded tokens out of the exchange
  and the routing, `0` exchanges and routes them) and the layout the
  `TPU_MOE_RAGGED_A2A` row of `docs/reference/env_vars.md` names; startup fails
  otherwise.
- `batched_rpa_kv_page_runs`: the batched RPA attention backend
  (`--attention-backend CUSTOM`), HND KV cache pages, the unified KV pool and
  no PCP or DCP; startup fails otherwise.
- `gdn_two_slot_ckpts`: the unified KV pool and no megakernel
  (`VLLM_TPU_MEGAKERNEL`); startup fails otherwise. With fewer than 2 draft
  tokens it does nothing (logged once).
- `model_all_reduce`: a TP group of four cores on two chips (TP rank
  `2 * chip + core`); other layouts keep vLLM's all-reduce and log why. Every
  rank sums in the fixed order `(P0 + P1) + (P2 + P3)`, rounding each pair sum
  to bf16, not in XLA's order; `off` keeps XLA's.

Under the profile, the decode switches named in the table keep their knobs:
the `tpu_decode_fast_paths` section (`experimental/decode_switches.py`) and
the environment variables in `docs/reference/env_vars.md`. The `gdn_*` paths
that section turns on reach the GDN copy as the shared features
`gdn_kernel_options` and `gdn_pooled_kernel_options`. `register()` registers
the model hooks of `model_all_reduce` and a runner setup
(`experimental/hooks.py`) that, under the profile, resolves those switches
before the model loads and adds the whole `experimental/` folder, and the
layers an expert placement places under the exchange, to the compile cache key.

### Decode baseline

Throughput of this branch on libtpu 0.0.56.dev20261229 (the `pyproject.toml`
pin), from cdk jobs on Exos: TP4 engines, 26 requests per engine, MTP with 3
draft tokens, sampling at temperature 0.7, top-p 0.8, top-k 20.

| Checkpoint | Chips, layout | Requests | Step (ms) | tok/s/chip, 1 token/step | TPOT (ms), 3.28 tokens/step | tok/s/chip, 3.28 tokens/step | cdk job (arm) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| NVFP4, dummy weights | 16, DP8xTP4 (EP32) | 208 | 56.83 | 228.77 | 17.32 | 750.8 | `j-1b9f633c-5d58-4890-915d` (R208lt) |
| NVFP4, dummy weights | 32, DP16xTP4 (EP64) | 416 | 56.59 | 229.74 | 17.24 | 754.0 | `j-d84f01fa-27cd-442b-8d91` (N26c) |
| FP8, dummy weights | 32, DP16xTP4 (EP64) | 416 | 59.27 | 219.33 | 18.06 | 719.9 | `j-d84f01fa-27cd-442b-8d91` (F26c) |
| FP8, real weights | 32, DP16xTP4 (EP64) | 416 | 69.0 | 188.4 | 21.02 | 618.32 | `j-d84f01fa-27cd-442b-8d91` (R26sc) |

All values cover the benchmark's steady window (every request decoding), as
seen by the client; no device step time was recorded.

- Step: the time between a request's successive outputs, one decode step
  (verify plus 3 drafts) for every request. tok/s/chip, 1 token/step:
  requests / step / chips, one token per request per step.
- 3.28 tokens/step: the mean tokens a real-weight step commits in the window
  (drafts accepted at 0.892 / 0.754 / 0.637 by position). TPOT is the step
  divided by it, amortized over requests (the harness RESULT line's `tpot_ms`
  is the per-request mean, 21.52 ms for the real-weight run).
- Dummy weights: 131,072-token contexts in synthetic KV and 1,024 output
  tokens. Drafts are essentially never accepted (at most 2 of 213K to 426K),
  so their 3.28 tokens/step columns are projections.
- Real weights (Qwen3.8-2.4T-A95B-FP8): 129,025-token MMLU prompts (each
  engine's 26 share a 122,880-token prefix), warmed into the prefix cache
  before the timed pass, and 4,096 output tokens. Step and tokens/step are
  measured from the streamed outputs (785 steps per request in 54.2 s).
  Acceptance grows with output position: 2.96 tokens/step over the first
  1,024 output tokens.
- The 16-chip row runs the owned-row embedding lookup
  (`tpu_dp_vocab_embed_rows`); the 32-chip rows do not.
- FP8 runs on 32 chips: by capacity arithmetic, on 16 its experts take 69 GiB
  per core, which leaves KV room for 5 requests per engine.
- On libtpu 0.0.50, NVFP4 on 16 chips ran a 58.84 ms step, 220.94 tok/s/chip
  at 1 token/step (`j-98629884-6c18-467a-baa8`, R208).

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
