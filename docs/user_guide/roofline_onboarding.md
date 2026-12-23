# Roofline Model and Hardware Onboarding

The `vllm_torchtpu.roofline` package computes physical lower bounds and
uncalibrated serial-phase candidate orderings directly from a Hugging Face
`config.json` (`ModelGeometry` and `Dtypes`) and a TPU hardware profile
(`ChipSpec` and `SliceTopology`).

> **Hardware-Floor Scope (`bound_*` Pruning vs. `est_*` Ordering):**
> All subcommands (`solve`, `ceiling`, `plan`, `explain`, and `inspect`) run on
> CPU with zero TPU allocation. Lower bounds (`bound_ttft_ms`, `bound_tpot_ms`,
> `floor_throughput_per_chip`, `floor_output_throughput_per_chip`,
> `floor_output_throughput_per_slice`, and `floor_request_rate_qps`) depend only
> on hardware specs, HF model dimensions, and traffic inputs. Uncalibrated
> serial-phase estimates (`est_ttft_ms`, `est_tpot_ms`,
> `est_interactivity_tok_s`, `output_throughput_per_chip`,
> `output_throughput_per_slice`, and `request_rate_qps`) order every physically
> legal layout per concurrency (`--sort-by`, optional `--top-k`). Supplying
> `--dcn-gbit-per-s`, `--kv-dtype`, `--draft-kv-dtype`, `--state-dtype`, or
> `--draft-config` always records an entry in `provenance.supplied_values`, and
> `--weight-dtype`, `--expert-weight-dtype`, or `--aux-dtype` records an entry
> whenever the flag overrides the checkpoint's role (or draft) format; supplying non-default
> values for `--hbm-reserve-gb`, `--hbm-utilization`, `--collective-latency-us`,
> `--moe-activation`, `--kv-offload-gb`, `--execution`,
> `--host-table-residency`, or `--prefill-draft` likewise records entries
> without altering uncalibrated defaults when omitted (`--execution` and
> `--prefill-draft` apply only to `solve` and `ceiling`; `explain` and `plan`
> do not accept them). `solve --json` mirrors
> the active solver policy rows and runtime settings in `solver_assumptions`.
>
> **Layer-1 Hardware Facts vs. Layer-2 TPU Serving Bounds:**
> Layer 1 records hardware capabilities (`supports_fp8_matmul`,
> `supports_int8_matmul`, `supports_int4_matmul`) on `ChipSpec`. Layer 2 applies
> TPU theoretical serving-bound cache defaults (`serving_bound=True`): `fp8` KV
> cache on FP8-capable chips when HF `config.json` leaves KV wider or unset,
> `bf16` for GDN recurrent state, and `fp32` for KDA recurrent state, with
> explicit `# HF config diffs:` and `hf_config_diffs` reporting whenever
> effective precisions differ from raw HF defaults. Pass `serving_bound=False`
> in Python to keep raw HF checkpoint defaults (or pass `--kv-dtype bf16` and
> `--state-dtype fp32` on BF16-KV checkpoints; checkpoints whose
> `kv_cache_scheme` declares `fp8`, such as NVFP4 checkpoints, treat
> `--kv-dtype bf16` as a flag override).

## What the output guarantees

| Output Surface | Guarantee | Safe Action |
| :--- | :--- | :--- |
| Physical bounds (`bound_ttft_ms`, `bound_tpot_ms`, `floor_throughput_per_chip`, `floor_output_throughput_per_chip`, `floor_output_throughput_per_slice`, `floor_request_rate_qps`) | Computed strictly from published hardware rates and model geometry; sound lower/upper bounds for any implementation. | Use `ruled_out` verdicts under `--ttft-slo-ms` or `--tpot-slo-ms` to drop layouts that cannot physically meet the target. |
| Candidate admission (`candidates`, `prefill_pools`, `decode_pools`) | Admits every layout that satisfies physical core/head/expert/PP divisibility and per-core HBM fit; nothing is dropped by estimate. | Treat listed layouts as physically legal candidates; Pareto points are marked (`is_pareto`), never filtered out. |
| Serial-phase ordering (`est_ttft_ms`, `est_tpot_ms`, `est_interactivity_tok_s`, `output_throughput_per_chip`, `output_throughput_per_slice`, `request_rate_qps`, `token_throughput_per_chip`) | Uncalibrated serial-phase model estimate ordered per concurrency by `--sort-by`. | Use only as a measurement order; `undecided` is not a rejection. |
| Optional truncation (`--top-k`) | Slices presentation lists (`candidates`, `prefill_pools`, `decode_pools`, `concurrency_top_k`) to at most `N` rows per concurrency while keeping `frontier`, `search`, and `bound_families_by_concurrency` complete. | Omit `--top-k` to inspect every physically legal layout. |

## 1. `solve` User Guide

Run `python -m vllm_torchtpu.roofline solve` to enumerate physically legal
single-pool and disaggregated serving layouts against workload and hardware
constraints:

```bash
python -m vllm_torchtpu.roofline solve \
  --model Qwen/Qwen3.5-397B-A17B-FP8 \
  --example-scenario chat-8k1k \
  --mode auto \
  --pairs \
  --max-chips 16 \
  --max-num-batched-tokens 2048 \
  --reference-layout "TP2 x DP4 x EP8" \
  --html roofline_report.html
```

This writes `roofline_report.html` and prints the text table to stdout (add
`--top-k 10` to trim stdout rows per concurrency, or add `--json > report.json`
to save the full JSON payload to a file). For offline runs without Hugging Face Hub access, replace
`--model ...` with `--config tests/roofline/fixtures/qwen3_5_397b_fp8.json`.

Key `solve` options and defaults:

- **`--mode {auto,mixed,disagg}` and `--pairs`**: `--mode auto` (default)
  evaluates colocated mixed candidates and disaggregated pool tables
  (`prefill_pools` and `decode_pools`), omitting paired prefill+decode
  candidates unless `--pairs` (or `--pd`) is passed. Pass `--pairs` to
  enumerate paired disaggregated candidates alongside the pool tables (`ceiling`
  enables pairs automatically in `auto` and `disagg`). Passing `--pairs` with
  `--mode mixed` exits with code `2`.
- **`--max-chips`, `--max-instances`, and `PAIR_INSTANCES_CAPPED`**:
  `--max-chips` caps total physical TPU chips across all pools.
  `--max-instances` caps total pool instances (`1..N` homogeneous instances in
  `mixed` when `--max-chips` is set, or `2 <= prefill_instances +
  decode_instances <= N` in `disagg` pairs). `solve --mode disagg
  --max-instances` requires `--pairs` or `--pd` (omitting both exits `2`,
  whereas `ceiling --mode disagg` enables pairs automatically), and active-pair
  runs reject `--max-instances < 2` with exit `2`. Leaving `--max-instances`
  (and `--pd`) unset caps disaggregated pair search at default `16` total
  instances and emits `PAIR_INSTANCES_CAPPED` whenever `--max-chips` fits more
  than `16` instances. Omitting `--max-chips` with `--max-instances` is
  permitted when complete pins (`--prefill-topology`, `--decode-topology`, and
  `--pd`) are set, under `solve --mode disagg` with `--pairs` or `--pd` (for
  example `solve --mode disagg --pd 1:1 --max-instances 2`), or under
  `ceiling --mode disagg` when the chip defines only one slice topology (for
  example `ceiling --mode disagg --max-instances 2` on a single-topology
  profile) or both `--prefill-topology` and `--decode-topology` are pinned on a
  multi-topology chip (otherwise pass `--max-chips`, e.g.
  `ceiling --mode disagg --max-instances 2 --max-chips 8`).
- **`--top-k` and `--sort-by`**: `--top-k` is opt-in (default `None`). When
  omitted, `solve` returns every surviving physically legal layout ordered per
  concurrency by `--sort-by` (`throughput` default or `interactivity`) and
  preserves the full Pareto frontier (`is_pareto`). Passing `--top-k N` slices
  presentation lists to at most `N` rows per concurrency and builds `top_k`
  while keeping `frontier`, `search`, and `bound_families_by_concurrency`
  complete.
- **`--no-crossover`**: skips the prefix-hit crossover sensitivity sweep
  (`winner_prefix_hit_range` and `prefix_hit_crossover_rate`) when only
  single-point candidate tables and ceilings are needed (`ceiling` always skips
  crossovers).
- **`--reference-layout` and `--html`**: `--reference-layout "<layout>"`
  (such as `"TP2 x DP4 x EP8"` or
  `"P: 2x2x1 TP4 x PCP2 / D: 2x2x1 TP2 x DP4 x EP8"`) ranks a target
  configuration against surviving candidates (`reference` in JSON and text
  summary) or reports the first physical or SLO check that ruled it out.
  `--html <path>` writes a self-contained offline HTML report.
- **`--max-num-batched-tokens` and `--prefill-draft`**:
  `--max-num-batched-tokens` overrides `TrafficScenario.prefill_chunk`
  (default `2048` tokens) for chunked prefill under mixed concurrency (`--mode
  auto` or `--mode mixed`). Disaggregated prefill auto-sizes pipeline chunks
  (`n = 1` unchunked when `PP = 1`, or when `PP > 1` searching micro-chunk
  counts `n` minimizing `(n + pp - 1) * t_chunk`), so `--mode disagg` rejects
  `--max-num-batched-tokens` with CLI exit code `2`. `--prefill-draft`
  (accepted by `solve` and `ceiling`, not `explain`) includes draft prefill
  cost on the prefill path when a draft spec (`geometry.draft`, from inline
  draft metadata or `--draft-config`) or MTP head (`geometry.mtp_layers > 0`)
  is configured and speculative decoding is active (`--accept-len > 1` or an
  `--example-scenario` with `spec_tokens > 0` such as `coding-agent` or
  `agentic-64k`; otherwise the solver emits a `PREFILL_DRAFT_NO_SPEC` warning
  and skips draft prefill cost).
- **Physical HBM ceiling (`--hbm-reserve-gb` default `0.0`, `--hbm-utilization` default `1.0`)**:
  physical pruning uses full per-core HBM (`chip.hbm_bytes` minus
  `--hbm-reserve-gb`, or scaled by `--hbm-utilization` in `(0.0, 1.0]`; both
  overrides are mutually exclusive when `--hbm-reserve-gb > 0` and
  `--hbm-utilization < 1.0`). Pass
  `--hbm-utilization 0.90` or `--hbm-reserve-gb <GB>` explicitly when reserving
  headroom for runtime workspaces.
- **Calibration, auxiliary precision, and `solver_assumptions`**:
  `--collective-latency-us` adds an optional per-hop ICI calibration latency
  solely to serial-phase estimates (`est_*`), leaving hard bounds (`bound_*`,
  `floor_*`) untouched and marking `provenance.calibrated = true`. `--aux-dtype`
  overrides auxiliary projection weights (`w_aux`, including MTP and
  linear/MLA auxiliary projections without altering router, embedding, or
  LM-head weights). `solve --json` records active solver policy rows and
  runtime settings under `solver_assumptions` (`bound_ttft_envelope_formula`,
  `bound_tpot_residency`, `bound_capacity_ceiling`, `eff_prefill_rounding`,
  `hbm_reserve_gb`, `prefill_chunk_tokens` (omitted in `--mode disagg`),
  `collective_latency_us`, `ep_uniform_routing`, `ici_hop_latency_us`, and
  `hbm_utilization` when `< 1.0`).
- **CLI text output headers**: in text mode, `solve` writes `# Dtypes:`
  (`dense=...`, `expert=...`, `kv=...`, optional `draft_kv=...`, `state=...`,
  and `act=<a4|a8|a16>`), optional `# HF config diffs:`, `# Settings:`
  (`hbm_utilization=..., hbm_reserve_gb=...[, spec_k=...]`), `# Recommended:`
  (`<mode> c=... chips=...`, or `none (<reason>)`: `no candidate met the SLO`,
  `pairs not evaluated; pass --pairs`, `no prefill+decode pair fits the
  budget`, or `no feasible candidate`), optional
  `# Ruled out by SLO:`, and an omitted-pool-rows notice (`# <N> prefill/decode
  pool rows omitted because pairs are shown; pass --json for the pool tables.`)
  when paired disaggregated candidates are printed alongside non-empty pool
  tables.

## 2. Layer-1 Hardware Facts vs. Layer-2 Serving Bounds

Precision resolution separates immutable hardware capabilities from
serving-bound cache assumptions and reports every difference against raw HF
`config.json`:

- **Layer-1 hardware facts (`ChipSpec`)**: `ChipSpec` records matrix-unit
  support flags (`supports_fp8_matmul`, `supports_int8_matmul`,
  `supports_int4_matmul`) alongside compute rates, memory capacities,
  bandwidths, and tiling traits. `CHIPS["tpu7x"]` and `from_jax` query JAX
  (`pltpu.get_tpu_info_for_chip`), while `--chip-spec` profiles derive support
  booleans from `*_flops > 0.0` and force FLOPs to `0.0` when a support flag
  is `false`. `chip_catalog(chip)` and `--assumptions` tag raw hardware
  properties with `kind: "fact"` (16 entries on `tpu7x`, including `hbm_bytes`,
  `hbm_bw`, `bf16_flops`, `fp8_flops`, `vmem_bytes`, `cores_per_chip`, and
  `supports_*_matmul`), while tagging 5 derived rates with `kind: "derived"`
  (`vector_flops`, `ici_link_bw`, `d2d_bw`, `ici_bw`, `dcn_bw`) and 5 assumed
  host or tiling defaults with `kind: "assumed"` (`pcie_bw`, `mxu_m_tile`,
  `ici_hop_latency_s`, `dcn_host_gbit_per_s`, `chips_per_host`).
- **Layer-2 TPU serving bounds (`serving_bound=True`)**: `dtypes_from_hf_config`
  (default `serving_bound=True` across `solve`, `ceiling`, `plan`, `explain`,
  and `inspect`) sets `kv_dtype` to `fp8` on FP8-capable chips when HF
  `config.json` omits `kv_cache_scheme` or uses a wider dtype (`> 1 B`), sets
  GDN recurrent `state_dtype` (`qwen3_5_moe`, `qwen4_exp`) to `bf16` when raw
  config specifies or defaults to `float32`, and leaves KDA recurrent state at
  `fp32` (`float32`). Narrower HF KV schemes (`fp4`, `int4`,
  `int4_per_token_head`) remain intact.
- **Explicit `# HF config diffs:` reporting**: whenever effective dtypes differ
  from raw HF `config.json`, `solve` and `inspect` print `# HF config diffs:`
  (alongside `# Dtypes:`) in stdout text output, `ceiling`/`plan`/`explain` emit
  `# HF config diffs:` to stderr, `solve --json` populates `HfConfigDiff`
  entries under both `provenance.hf_config_diffs` and `dtypes.hf_config_diffs`,
  and `solve --html` displays them in the report header and Assumptions card.
- **Restoring raw HF defaults and overriding draft KV**: pass
  `serving_bound=False` to `dtypes_from_hf_config` or `audit_hf_config` in
  Python. On BF16-KV checkpoints, passing `--kv-dtype bf16` and `--state-dtype
  fp32` on the CLI clears the serving-bound `hf_config_diffs` while recording
  the flags in `provenance.supplied_values`; on NVFP4 checkpoints whose
  `kv_cache_scheme` declares `fp8`, `--kv-dtype bf16` overrides `fp8` and adds
  a flag diff. Pass `--draft-kv-dtype` to override draft/companion KV cache
  precision independently (defaults to draft config `draft_kv_dtype` when
  declared, `fp8` for `DSparkMiniMaxDraftModel` architecture defaults, and
  otherwise inherits main `kv_dtype`; any flag delta is logged under
  `draft_kv_dtype`).

## 3. How to Onboard a New Model and Fail-Closed Contract

### Strict Fail-Closed Policy and Canonical 1:1 HF Identity

`vllm_torchtpu.roofline` rejects unsupported models instead of extrapolating
from partial config fields. Entrypoints separate raising guards from structured
inspectors:

- **Raising entrypoints**: `supports` (returns `None` on supported configs),
  `from_hf_config`, `resolve_model_identity`, `load_hf_config_with_identity`,
  and CLI subcommands `solve`, `ceiling`, `plan`, and `explain` raise
  `UnsupportedArchitectureError` (CLI exit code `2`) whenever a config fails
  validation.
- **Returning entrypoints**: `audit_hf_config` returns a `ConfigAudit`
  (`onboarding_tier != "tier0_ready"` and `geometry = None`) while `inspect`
  exits `0` only for `tier0_ready` and `2` otherwise.

Validation fails closed whenever a config:

- uses an unlisted or omitted `model_type`;
- declares mismatched `architectures` or a non-causal model
  (`is_causal: false`; checked on the main model only, not separately on a
  companion draft);
- activates an unmodeled structural control (for example, `o_lora_rank > 0` on
  non-CSA2 configs, or unmodeled attention or recurrence layer types).

No bypass flag exists. Internally, `audit_hf_config` runs a private dry-run
parse solely to report `unmapped_structural_keys` on blocked configs while
skipping dry-run geometry parsing on unsupported configs that cannot be safely
inspected and keeping `onboarding_tier != "tier0_ready"` and `geometry = None`.

### Currently Supported Canonical Models

The canonical registry (`SUPPORTED_MODELS` in `constants.py`) maps each
supported model ID 1:1 to public Hugging Face repositories, `(model_type,
architectures)` pairs, and allowed layer kinds:

- `qwen3_5_moe`: Hybrid GDN + GQA + MoE + MTP (FP8, ModelOpt NVFP4)
- `glm_moe_dsa`: MLA + DSA + IndexShare + MoE + MTP (FP8, ModelOpt NVFP4)
- `deepseek_v41`: CSA2 sparse MLA + SWA + CED + Engram host tables + MoE +
  DSpark draft (UE8M0 FP8 / MXFP4; uses L1 theoretical `132 B/tok` FP8 indexer
  floor rather than split-BF16 `256 B/tok` runtime keys)
- `minimax_m3_vl`: MSA sparse GQA + MoE + companion DSpark draft (MXFP8 / NVFP4;
  defaults to `fp8` KV under `serving_bound=True`, with optional `--kv-dtype
  int4_per_token_head`)
- `qwen4_exp`: Hybrid GDN + QSA sparse GQA + n-gram PLE host tables + MoE + MTP
  (FP8; uses L1 compact `64 B/tok` QSA index floor)

Shared model-family controls across these architectures:

- `--execution {full,ced}`: selects full or CED prefill schedule on models with
  a CED sparse-attention boundary (such as `deepseek_v41`); accepted only by
  `solve` and `ceiling`, not `explain` (same scope as `--prefill-draft`).
- `--host-table-residency {auto,hbm,host,first}`: controls HBM vs. host DRAM
  placement for Engram (`deepseek_v41`) and PLE (`qwen4_exp`) host tables.
- `--draft-config <path_or_id>`: loads a companion draft `config.json` (such as
  the MiniMax-M3.1-Flash DSpark drafter); passing `--draft-kv-dtype` overrides
  companion or draft KV precision directly, whereas `--kv-dtype` overrides
  main KV precision (and draft KV when neither draft config nor an architecture
  default like `DSparkMiniMaxDraftModel` `fp8` pins draft KV precision).

<!-- BEGIN GENERATED: roofline-doc-tables -->

## Supported Basis Models

| Fixture | Repo | Layers | Hidden | Heads (Q/KV) | Experts (Total/Top-K) | Vocab |
| :--- | :--- | ---: | ---: | :--- | :--- | ---: |
| `deepseek_v4_1_flash.json` | `deepseek-ai/DeepSeek-V4.1-Flash` | 40 | 5120 | 64/1 | 384/6 | 129280 |
| `glm_5_2_fp8.json` | `zai-org/GLM-5.2-FP8` | 78 | 6144 | 64/64 | 256/8 | 154880 |
| `glm_5_2_nvfp4.json` | `nvidia/GLM-5.2-NVFP4` | 78 | 6144 | 64/64 | 256/8 | 154880 |
| `minimax_m3_1_flash.json` | `MiniMaxAI/MiniMax-M3.1-Flash` | 60 | 6144 | 64/4 | 128/4 | 200064 |
| `qwen3_5_397b_fp8.json` | `Qwen/Qwen3.5-397B-A17B-FP8` | 60 | 4096 | 32/2 | 512/10 | 248320 |
| `qwen3_5_397b_nvfp4.json` | `nvidia/Qwen3.5-397B-A17B-NVFP4` | 60 | 4096 | 32/2 | 512/10 | 248320 |
| `qwen3_8_flash_next_fp8.json` | `Qwen/Qwen3.8-Flash-Next-FP8` | 48 | 2560 | 24/2 | 512/10 | 248320 |

## Representative Scenario Summary (`chat-8k1k`, mixed, `--concurrency 1,16,64`)

TPU serving cache policy: `--kv-dtype fp8` for all checkpoints and `--state-dtype bf16` for hybrid linear-attention models.

| Model | Chip Budget | Legal Candidates | Top Layout | TPOT Floor (ms) | Est. Output (tok/s/chip) | Output Ceiling (tok/s/chip) |
| :--- | :--- | ---: | :--- | ---: | ---: | ---: |
| `deepseek_v4_1_flash` | 4 (`2x2x1`) | 249 | `1x 2x2x1 (TP2 x DP4 x EP8)` | 1.60 | 1,020.4 | 9,657.8 |
| `deepseek_v4_1_flash` | 8 (`2x2x2`) | 976 | `1x 2x2x1 (TP2 x DP4 x EP8)` | 1.60 | 1,020.4 | 9,657.8 |
| `deepseek_v4_1_flash` | 16 (`2x2x4`) | 2753 | `1x 2x2x1 (TP2 x DP4 x EP8)` | 1.60 | 1,020.4 | 9,657.8 |
| `glm_5_2_fp8` | 4 (`2x2x1`) | 153 | `1x 2x2x1 (TP8 x EP8 x DCP8)` | 2.43 | 371.7 | 2,729.5 |
| `glm_5_2_fp8` | 8 (`2x2x2`) | 714 | `1x 2x2x2 (TP2 x DP8 x EP16 x DCP2)` | 3.52 | 459.3 | 2,179.4 |
| `glm_5_2_fp8` | 16 (`2x2x4`) | 2187 | `1x 2x2x2 (TP2 x DP8 x EP16 x DCP2)` | 3.52 | 459.3 | 2,179.4 |
| `glm_5_2_nvfp4` | 4 (`2x2x1`) | 169 | `1x 2x2x1 (TP2 x DP4 x EP8 x DCP2)` | 6.36 | 563.0 | 2,434.7 |
| `glm_5_2_nvfp4` | 8 (`2x2x2`) | 762 | `1x 2x2x1 (TP2 x DP4 x EP8 x DCP2)` | 6.36 | 563.0 | 2,434.7 |
| `glm_5_2_nvfp4` | 16 (`2x2x4`) | 2285 | `1x 2x2x1 (TP2 x DP4 x EP8 x DCP2)` | 6.36 | 563.0 | 2,434.7 |
| `minimax_m3_1_flash` | 4 (`2x2x1`) | 245 | `1x 2x2x1 (TP2 x DP4 x EP8 x DCP2)` | 2.80 | 880.5 | 5,539.1 |
| `minimax_m3_1_flash` | 8 (`2x2x2`) | 968 | `1x 2x2x1 (TP2 x DP4 x EP8 x DCP2)` | 2.80 | 880.5 | 5,539.1 |
| `minimax_m3_1_flash` | 16 (`2x2x4`) | 2721 | `1x 2x2x1 (TP2 x DP4 x EP8 x DCP2)` | 2.80 | 880.5 | 5,539.1 |
| `qwen3_5_397b_fp8` | 4 (`2x2x1`) | 148 | `1x 2x2x1 (TP2 x DP4 x EP8)` | 1.93 | 1,145.1 | 8,038.1 |
| `qwen3_5_397b_fp8` | 8 (`2x2x2`) | 621 | `1x 2x2x1 (TP2 x DP4 x EP8)` | 1.93 | 1,145.1 | 8,038.1 |
| `qwen3_5_397b_fp8` | 16 (`2x2x4`) | 1832 | `1x 2x2x1 (TP2 x DP4 x EP8)` | 1.93 | 1,145.1 | 8,038.1 |
| `qwen3_5_397b_nvfp4` | 4 (`2x2x1`) | 169 | `1x 2x2x1 (TP2 x DP4 x EP8)` | 2.89 | 1,255.3 | 5,391.4 |
| `qwen3_5_397b_nvfp4` | 8 (`2x2x2`) | 682 | `1x 2x2x1 (TP2 x DP4 x EP8)` | 2.89 | 1,255.3 | 5,391.4 |
| `qwen3_5_397b_nvfp4` | 16 (`2x2x4`) | 1958 | `1x 2x2x1 (TP2 x DP4 x EP8)` | 2.89 | 1,255.3 | 5,391.4 |
| `qwen3_8_flash_next_fp8` | 4 (`2x2x1`) | 180 | `1x 2x2x1 (TP2 x DP4 x EP8)` | 1.40 | 2,980.8 | 11,191.3 |
| `qwen3_8_flash_next_fp8` | 8 (`2x2x2`) | 595 | `1x 2x2x1 (TP2 x DP4 x EP8)` | 1.40 | 2,980.8 | 11,191.3 |
| `qwen3_8_flash_next_fp8` | 16 (`2x2x4`) | 1467 | `1x 2x2x1 (TP2 x DP4 x EP8)` | 1.40 | 2,980.8 | 11,191.3 |

<!-- END GENERATED -->

### Step-by-Step Onboarding Workflow (`inspect --json`)

Run `inspect` against a public Hugging Face repository or local `config.json`:

```bash
python -m vllm_torchtpu.roofline inspect \
  --model <org/repo_or_local_dir> \
  --json
```

`inspect` emits `vllm_torchtpu.roofline.inspect/v1` JSON (`schema_version`,
`chip`, `onboarding_tier`, `canonical_id`, `hf_repo`, `model_type`,
`model_type_status`, `geometry`, `layer_counts`, `param_counts`, `dtypes`,
`unmapped_structural_keys`, `ignored_non_text_keys`, and `blocking_reasons`),
exiting `0` only for `tier0_ready` and `2` otherwise:

| Tier | `onboarding_tier` | Required Action |
| :--- | :--- | :--- |
| Tier 0 | `tier0_ready` | Canonical identity matched and zero unmapped structural keys; run `solve` / `ceiling` / `plan` / `explain` on CPU directly. |
| Tier 1 | `tier1_config_needed` | Primitives already exist; map config or quantization keys in `geometry.py` / `hf_loader.py` and register `ModelSpec` in `SUPPORTED_MODELS`. |
| Tier 2 | `tier2_primitive_needed` | Unmodeled attention, recurrence, FFN, or table primitive; implement through the 4-file primitive seam below. |

### Tier 2 Four-File Primitive Seam and Supporting Modules

When a new architecture introduces an unmodeled primitive, keep all core math
inside four strictly downward modules while wiring config auditing, step pacing,
and PP partitioning through the three supporting modules:

1. `constants.py`: register canonical `ModelSpec` in `SUPPORTED_MODELS` and
   structural constants.
2. `geometry.py`: parse `config.json` fields, track consumed keys, enforce
   `_validate_family_layer_kinds`, and emit `ModelGeometry`.
3. `modules.py`: implement per-layer HBM, matmul, vector, and collective costs
   (with both strict unpadded lower bounds and estimate terms).
4. `memory.py`: account for weights, KV cache (separating linear KV from fixed
   sliding-window KV), recurrent state, and `param_counts` conservation.
5. `hf_loader.py`, `step.py`, and `partition.py`: handle strict HF config
   auditing and dtype resolution (`hf_loader.py`), single-step and draft/CED
   step-floor evaluation (`step.py`), and uneven PP layer partitioning
   (`partition.py`).

### Mandatory Gate to Promote a Model into `SUPPORTED_MODELS`

Every promoted model must complete four promotion gates:

1. Check in the public HF `config.json` under `tests/roofline/fixtures/` and
   pin its repository, revision, SHA-256, and hand-derived geometry in
   `tests/roofline/fixtures/manifest.json`.
2. Pass `test_model_lockin.py` and `test_roofline_fixtures.py`:
   `resolve_model_identity`, `audit_hf_config` returning `tier0_ready` with
   zero `unmapped_structural_keys`, `param_counts` conservation, and
   spoofed-repo negative controls.
3. Pass independent arithmetic oracles in `test_analytic_oracles.py` and
   physical invariants (`bound <= est`, `DP=1 == DP=2`, zero-think and full-hit
   continuity, batch monotonicity, `pool_capacity_bound` pruning, and zero
   false drops) in `test_physics_invariants.py`,
   `test_serving_physics_contracts.py`, `test_roofline_occupancy.py`,
   `test_roofline_step.py`, `test_roofline_solver.py`, and
   `test_roofline_grid_invariants.py`.
4. Regenerate and verify golden scenarios and rendered tables with
   `tests/roofline/regen_golden.py --check` and
   `tests/roofline/render_docs_tables.py --check`.

## 4. Physics-Only Legality, Transfer, and Offload Floors

All candidate layouts are admitted strictly by physical constraints: core
product equals topology cores, attention heads / KV heads / experts / GDN heads
shard evenly, pipeline stages do not exceed layer count, and logical weights,
recurrent state, and KV cache fit within available per-core HBM (full per-core HBM
minus optional `--hbm-reserve-gb` default `0.0`, or scaled by
`--hbm-utilization` default `1.0`).

- **Uneven PP layer partitioning**: balances per-stage HBM footprints and
  evaluates exact contiguous stage slices (`scale_pp_stage_floor`) when
  embedding and LM-head weights skew stage memory (rendered as `pp[a+b+...]`).
  Uneven partitions are modeled analytically only; runtime
  `VLLM_PP_LAYER_PARTITION` launch env generation is not emitted.
- **Disaggregated DCN KV transfer** (`--dcn-gbit-per-s`): models uncached KV
  and recurrent state migration latency and per-pool DCN capacity bounds across
  prefill and decode slices; disaggregated TTFT bounds include DCN transfer
  lower bounds (`pref.floor_ttft_ms + xfer_floor_ms`), superseding the
  pre-DCN note in RFC #2461, and converge to the local prefill floor under
  infinite DCN bandwidth.
- **Host DRAM KV offload** (`--kv-offload-gb`, `GiB` per slice instance,
  `1024^3` bytes): expands effective prefix cache capacity per instance and
  charges host PCIe read latency for prefix tokens spilled beyond on-chip HBM.

## 5. Zero-Code Hardware Onboarding (`--chip-spec` and `from_jax`)

Hardware profiles describe per-core compute, memory, interconnect, and mesh
capabilities (`cores_per_chip`, `chips_per_host`, `ici_links_per_chip`,
`fp4_flops`, `int8_flops`, `int4_flops`, `vector_flops`,
`supports_fp8_matmul`, `supports_int8_matmul`, `supports_int4_matmul`,
`physical_alignment_elems`, `subchannel_block_k_floor`, `min_torus_dim`,
`has_sparse_core`, and `dma_granule_bytes`).

### Live JAX Hydration (`from_jax`)

When running in a JAX-enabled environment,
`vllm_torchtpu.roofline.chips.from_jax(name, version, overrides=None)` queries
`jax.experimental.pallas.tpu.get_tpu_info_for_chip` for the requested
`pltpu.ChipVersion` to hydrate core count, tiling, memory traits, and matmul
support booleans (`supports_*_matmul`) before applying optional
`ChipOverrides`.

### Declarative JSON Profile (`vllm_torchtpu.roofline.chip_spec/v1`)

To evaluate projected or custom chips without code edits, pass
`--chip-spec <path.json>`. Required fields are `schema_version`, `name`, and
`provenance` (any member of
`vllm_torchtpu.roofline.constants.VALID_CHIP_PROVENANCE`: `"public_spec"`,
`"jax_tpu_info"`, `"measured_microbench"`, or `"projected"`). Unknown keys are
rejected.

- **With `"base"`** (for example `"base": "tpu7x"`): omitted fields inherit
  from the base `ChipSpec`. Changing `bf16_flops` rescales `vector_flops` by
  the base chip's `vector_flops / bf16_flops` ratio unless `vector_flops` or
  `vector_to_bf16_ratio` is also set. Changing `ici_link_bw` recomputes both
  `ici_bw` and `d2d_bw` unless overridden; changing `ici_links_per_chip` or
  `cores_per_chip` recomputes `ici_bw` while leaving `d2d_bw` unchanged.
  Changing `dcn_host_gbit_per_s` or `chips_per_host` recomputes `dcn_bw`.
- **Without `"base"`** (standalone profile): `hbm_bytes`, `hbm_bw`,
  `bf16_flops`, `vmem_bytes`, `cores_per_chip`, and `chips_per_host` are
  required. Omitted `fp8_flops`, `int8_flops`, `int4_flops`, and `fp4_flops`
  default to `0.0` (with `supports_fp8_matmul`, `supports_int8_matmul`, and
  `supports_int4_matmul` defaulting from `*_flops > 0.0`, and `false` forcing
  that precision's FLOPs to `0.0`); omitted `vector_flops` scales from
  `bf16_flops`; omitted ICI and DCN fields use package defaults; omitted
  `"topologies"` defaults to a single-chip `"1x1"` topology
  (`chip_axes: [1, 1, 1]`); and omitted low-level hardware capability fields
  default to the `CHIPS["tpu7x"]` `ChipSpec` traits.

```json
{
  "schema_version": "vllm_torchtpu.roofline.chip_spec/v1",
  "provenance": "projected",
  "name": "example_1core_2d",
  "cores_per_chip": 1,
  "chips_per_host": 4,
  "hbm_bytes": 128000000000,
  "hbm_bw": 4000000000000,
  "bf16_flops": 2000000000000000,
  "fp8_flops": 4000000000000000,
  "vmem_bytes": 134217728,
  "ici_link_bw": 100000000000,
  "ici_links_per_chip": 4,
  "ici_hop_latency_s": 5e-7,
  "dcn_host_gbit_per_s": 800,
  "topologies": [
    {
      "name": "2x2",
      "chip_axes": [2, 2, 1],
      "wrapped_axes": [false, false, false]
    }
  ]
}
```

Save the JSON snippet above to `example_1core_2d.json`, then run `solve` with
the profile on any supported canonical model (replace `--model ...` with
`--config tests/roofline/fixtures/qwen3_5_397b_fp8.json` for offline runs, or
replace `--mode mixed` with `--mode auto --pairs` to include disaggregated
pairs):

```bash
python -m vllm_torchtpu.roofline solve \
  --model Qwen/Qwen3.5-397B-A17B-FP8 \
  --chip-spec example_1core_2d.json \
  --example-scenario coding-agent \
  --mode mixed \
  --max-chips 4 \
  --json
```

## 6. Open-Loop vs. Closed-Loop Scenarios (`think_time_s`), `resident_batch_cap`, and Operating Batch

Omitting `--think-time-s` on custom `solve` CLI invocations keeps
`scenario.think_time_s = None` (open-loop mode) instead of assuming zero pause
(`0.0 s`). By contrast, `--example-scenario` presets set `think_time_s` to
`0.0` (closed loop) unless `--think-time-s` is given:

- **Open-loop (`--think-time-s` omitted, `think_time_s = None`)**: physical
  pruning checks per-request `bound_ttft_ms`, batch-1 `bound_tpot_ms`, and
  physical HBM capacity bounds without enforcing closed-loop saturation capacity
  floors or Little's-law active-client throttling.
- **Closed-loop (`--think-time-s`)**: enables closed-loop Little's-law minimum
  throughput demand and throttles active concurrent residents by request service
  plus think time for saturation benchmarks (`0.0`) or fixed client think pauses.
- **Resident HBM cap (`resident_batch_cap`) vs. operating batch (`[knee_batch, b_hbm]`)**:
  on `PoolMeshPlan`, `resident_batch_cap` records the HBM-clamped resident batch
  limit (`b_hbm`). For mixed serving estimates (`_rate_maximizing_mixed_state`),
  the solver optimizes the operating batch over `[knee_batch, b_hbm]` (where
  `knee_batch` marks the resident count at which other residents' prefill chunks
  fill decode steps) to maximize served request rate instead of saturating all
  `b_hbm` slots when chunked prefill lowers throughput; extra concurrent clients
  wait in the Little's-law queue and raise `est_ttft_ms`.
