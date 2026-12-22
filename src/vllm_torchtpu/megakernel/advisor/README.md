# TPU Megakernel Advisor

Offline CPU specification package for TPU megakernel analysis. Resolves sourced
hardware parameters (`resolve_chip_spec`), HuggingFace model configurations and
locked model presets (`resolve_model_profile`, `model_profile_from_hf_config`),
6-axis deployment layouts (`TP x DP x EP x PP x PCP x DCP`), and measurement
records (`load_measurements`) without requiring TPU hardware or serving imports.

## Supported Models

Six locked basis models are shipped in `data/presets/models.json`, each verified
against a pinned HuggingFace `config.json` snapshot and Hub parameter manifest:

- `qwen3.5-397b` (`Qwen/Qwen3.5-397B-A17B-FP8`)
- `kimi-k3` (`moonshotai/Kimi-K3`)
- `glm-5.2` (`zai-org/GLM-5.2-FP8`)
- `qwen3.8-flash-next` (`Qwen/Qwen3.8-Flash-Next-FP8`)
- `deepseek-v4.1-flash` (`deepseek-ai/DeepSeek-V4.1-Flash`)
- `minimax-m3.1-flash` (`MiniMaxAI/MiniMax-M3.1-Flash`)

Any HuggingFace config whose architecture does not match a validated preset raises
`UnsupportedArchitectureError`.

## CLI Usage

Run single-point estimates, multi-regime sweeps, or layer-group searches from CPU:

```bash
python -m vllm_torchtpu.megakernel.advisor estimate \
  --model qwen3.5-397b --chip tpu7x --phase decode --batch 16 --tp 8 --ep 8 \
  --explain --unresolved

python -m vllm_torchtpu.megakernel.advisor --model qwen3.5-397b --regime-sweep
python -m vllm_torchtpu.megakernel.advisor --model qwen3.5-397b --tp 8 --ep 8 --search-layer-groups
python -m vllm_torchtpu.megakernel.advisor --list-models
python -m vllm_torchtpu.megakernel.advisor calibrate \
  --trace path/to/trace.xplane.pb --out measurements.json \
  --chip tpu7x --model qwen3.5-397b --phase decode
```

## Key CLI Flags

Run `python -m vllm_torchtpu.megakernel.advisor --help` for the full flag list.
Run `python -m vllm_torchtpu.megakernel.advisor calibrate --help` for its flags.
Run `python -m vllm_torchtpu.megakernel.advisor serve --help` for workbench server flags.

| Flag | Description |
| --- | --- |
| `--model` / `--config` / `--hf-repo` | Shipped model preset name, local `config.json` file or model directory, or HF repo ID. |
| `--list-models` | Print validated presets, chip core-budget status, and 6-axis reference layouts. |
| `--chip` | Target TPU (`tpu7x`, `v6e`, `auto`). |
| `--act-dtype` / `--kv-dtype` / `--state-dtype` | Optional activation, KV cache, or recurrent state precision overrides (e.g. `bf16`, `fp8`, `fp32`). |
| `--phase` / `--batch` / `--decoding-seqs` | Serving phase and active sequences per step (default: `1` prefill, `16` decode). |
| `--isl` / `--osl` / `--context` | Input length (`4096` default), output length (`0` prefill, `1024` otherwise), and context length (`>= --isl` when nonzero). |
| `--prefix-hit-rate` / `--chunk-size` | Prefix KV cache hit fraction in `[0, 1)` and chunked prefill token budget per step. |
| `--microbatches` / `--segment-layers` | Pipeline microbatches per step and layers per fused segment (`layer_group`). |
| `--spec-tokens` / `--layer-groups` | Speculative draft token count (`verify` / `mixed`) and comma-separated `layer_group` sizes. |
| `--output-tok-s` / `--mean-tpot-ms` | Derive active decoding sequences `B = output_tok_s * (mean_tpot_ms / 1000)`, where `mean_tpot_ms` is mean time per output token (TPOT) in ms. |
| `--tp` / `--ep` / `--dp` / `--pp` / `--dcp` / `--pcp` | Explicit 6-axis parallelism mesh degrees (`--tp` auto-selected if omitted). |
| `--kv-split` / `--kv-page-size` / `--dma-buffers` / `--moe-mode` | KV head split factor, 4-bit KV cache page size in tokens (`64` default; valid only with `--kv-dtype turboquant_4bit_nc`, allowed: `16`, `64`), DMA staging buffer slots (`2` or `3`), and MoE dispatch mode (`masked_on_chip`, `grouped_on_chip`, `grouped_in_hbm`, `dense_mlp`). |
| `--no-vmem-alias` / `--vmem-fit-headroom` / `--vmem-budget-mib` | Disable VMEM scratchpad aliasing, require core fit headroom, or override VMEM MiB budget. |
| `--hbm-utilization-cap` | Serving HBM pool headroom fraction (`HBM_UTILIZATION_CAP = 0.92` default). Physical OOM (`hbm_fits=False`) triggers only above `1.00x` HBM; exceeding the pool cap sets `hbm_pool_overflow=True`. |
| `--measurements` | Path to an `advisor.measurements.v1` JSON file, or `bundled`/`auto` for `tpu7x` priors. |
| `--op-overhead-us` / `--dispatch-regime` | Explicit per-op launch gap (`us`) and dispatch regime (`auto`, `compiled_xla`, `unfused_eager`, `zero_floor`). |
| `--host-head-us` | Optional per-step host dispatch head `per_op=<us>,fused=<us>` (default: `per_op=0,fused=0`; applies once per E2E step even when `PP > 1`). |
| `--per-op-step-us` / `--step-coverage` | Measured baseline `per_op` E2E pipeline step latency (`us`, full pipeline when `PP > 1`) and fused-eligible step fraction `(0, 1]`. |
| `--max-rows-per-call` | Most decode or verify rows served per multi-layer fused call (`0` applies no per-call row cap; limited by scratchpad capacity, while core legality checks `CORE_LIMITS.max_batch_rows` and default bucket tops). |
| `--objective` | Optimization objective (`step`, `throughput`, or `both`). |
| `--execution` | Step execution mode (`full` or `ced` Chunked Encoder-Decoder split for prefill/mixed on CED models; fails closed when zero CED savings exist). |
| `--host-table-hbm` | Repeatable `<table_name>=hbm\|cpu` override placing host/HBM lookup tables (aliases: `true/1/yes`, `host/false/0/no`). |
| `--regime-sweep` / `--no-deployment-preset` | Evaluate the canonical phase, context, and batch regime table (optionally ignoring presets). |
| `--search-layer-groups` | Compare candidate `layer_group` partitions against `per_op`. |
| `--explain` / `--unresolved` | Print provenance tags and unresolved `ASSUMED` inputs ranked by sensitivity (`--unresolved` is plain-text only; invalid with `--json` or `--bucket-schedule` alone). |
| `--json [out.json]` | Emit machine-readable JSON output to stdout (when omitted) or `out.json`. |
| `--html <out.html>` | Write a self-contained static HTML/SVG audit report (with zero JavaScript) to `out.html` (distinct destination path; invalid with `--search-layer-groups`). |
| `--bucket-schedule <out.json>` | Write an advisory `advisor.bucket_schedule.v1` JSON bucket schedule to `out.json` (or `-` for stdout; distinct destination path). |
| `--workbench-html <out.html>` | Write a static-snapshot 3-pane Fusion Workbench HTML file to `out.html`. |
| `serve --model <m> --port <p>` | Launch the loopback (`127.0.0.1`) Python-backed interactive Fusion Workbench server (`--execution`, `--host-table-hbm`, `--no-browser` supported; standalone `--export-html <out.html>` cannot combine with `--no-browser`, `--host`, `--port`, or `--pp`). |

### `calibrate` Subcommand Flags

| Flag | Description |
| --- | --- |
| `--trace` / `--out` | Input `.xplane.pb`, session directory, or Perfetto `.json`/`.json.gz`, and output `advisor.measurements.v1` JSON path. |
| `--chip` / `--model` | Target TPU chip (`tpu7x`, `v6e`, `auto`) and model preset, local `config.json`, or HF repo (`--model` supplies decoder layers for conserved launch-gap normalization). |
| `--num-layers` | Explicit per-rank decoder layer count for conserved `us_per_sublayer_boundary` launch-gap normalization (`<= model.num_layers` when `--model` is given). |
| `--pp` | Pipeline-parallel stage count (`>= 1`). Sets `source.pp` and `source.step_unit = "per_stage"` whenever `pp > 1` (even when `--num-layers` is passed), and divides `--model` layer count when `--num-layers` is omitted. |
| `--phase` / `--batch` / `--tp` | Serving phase (`decode`, `verify`, `prefill`, `mixed`), active batch size (`>= 1`), and power-of-2 TP degree (fallback collective `group_size`). |
| `--ep` / `--dp` / `--dcp` / `--pcp` | Optional EP (`>= 1`), DP (`>= 1`), and power-of-2 DCP/PCP layout provenance axes recorded in `source` metadata (omitted when unset). |
| `--scope` | Optional execution-scope tag recorded in `source.scope` (`per_op`, `megakernel`, `single_layer`, `layer_group`, `whole_step`; only `per_op` or omitted promotes `validated_end_to_end`). |

## Physics & Drift Gates

- `HBM_UTILIZATION_CAP = 0.92` models serving non-KV runtime headroom without masking physical HBM OOM (`1.00x` HBM capacity).
- `CoreLimits` in `constants.py` reads live execution limits directly from `core/exec_spec.py`, `core/dma/vmem.py`, `core/profiles/default.py`, and `core/runtime/constants.py` (`max_batch_rows`, `chip_kinds`, `dense_ring_slots`, `expert_ring_slots`, `dense_slot_bytes`, `expert_slot_bytes`, `vmem_mib`, `smem_mib`, `wide_rows`, `default_fit_max_rows`, `fit_vmem_headroom_mib`, `default_decode_bucket_top`, `default_verify_bucket_top`), alongside `verified_ranks` and `max_ar_slots_per_layer`.
- `verify_core_limits_sync()` imports `megakernel/core` and runs 9 cross-source and structural drift checks verifying `verified_ranks`, `chip_budgets`, `min_ring_depth`, `core_module_families`, `core_supported_dtypes`, `kv_page_dtype`, `recurrent_state_dtype`, `default_bucket_tops_within_max_bucket_rows`, and `max_ar_slots_per_layer` stay synchronized with the core kernel package.
- Built-in chip geometry and sublane matmul tiles come directly from JAX TPU info queries in `chips.py`.

## Adding a Model

1. Add a pinned HuggingFace `config.json` snapshot under
   `tests/megakernel/data/advisor/hf_configs/`.
2. Add the model geometry and dtype entry to `data/presets/models.json` and
   reference topologies to `data/presets/deployments.json`.
3. Update the reference parameter count entry in
   `tests/megakernel/data/advisor/hub_param_totals.json`.
