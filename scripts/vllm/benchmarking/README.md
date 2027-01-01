# Benchmarking vllm-torchtpu

All configs target TPU v7x-8 (TP=8). KV cache is forced to fp8 in `run_benchmarks.sh`.

## What goes where

A run has three inputs: an engine, a load, and a golden file to compare with. An
eval names all three.

```text
src/vllm_torchtpu/models/<model>/validation/engines/<engine>.yaml   how the server starts (configs/<engine>.sh until migrated, never both)
src/vllm_torchtpu/models/<model>/validation/evals/<engine>[.<what>].yaml   which loads run on which engine, with golden and tolerance
src/vllm_torchtpu/models/<model>/validation/baselines/              co-located model baselines for --eval (legacy --config reads baselines/ only)
scripts/vllm/benchmarking/upstream/<family>/validation/             engines, evals, and baselines for upstream-only models
scripts/vllm/benchmarking/loads/<load>.yaml                         what is sent: accuracy, speed or AgentX
scripts/vllm/benchmarking/baselines/eval/<engine>.<load>.baseline.json
scripts/vllm/benchmarking/baselines/perf/<chip>/<engine>[.<load>].baseline.json
scripts/vllm/benchmarking/schema/                                   JSON Schemas for these files
task_configs/ lm_eval_tasks/ structured_schemas/ datasets/          files a load points to
```

- A load ID names the suite, then what differs: `bench_serve_1k1k_c64` sends
  1024 input and 1024 output tokens at 64 concurrent requests.
- The eval named `<engine>` is the default one. `--config <engine>` takes its
  benchmark traffic, tolerances, and matching suite parameters from this eval
  while keeping its own suite selection (for example `--run-lm-eval` or
  `--eval-suites`). Use `run_eval_flow.sh --eval <engine>` to run the full eval
  manifest and write `gate_result.json`. `run_benchmarks.sh` also accepts
  `--eval <id>` alongside `--config <engine>` to select which eval's
  `bench_serve` traffic to send (no accuracy checks and no `gate_result.json`).
  Other evals add what differs: `<engine>.accuracy`, `<engine>.speed`,
  `<engine>.agentx`, `<engine>.v6e`.
- A golden belongs to an engine and a load, plus the chip for speed. It never
  belongs to an eval, so two evals can name the same one. Co-located goldens
  under `<model>/validation/baselines/` are gated by `--eval` only; legacy
  `--config <engine>` reads fixed paths under `baselines/`
  (`baselines/perf/<chip>/<engine>.baseline.json` for speed and
  `baselines/eval/<engine>.<suite>.baseline.json` for accuracy, or
  `baselines/eval/json_schema.pass_rule.baseline.json`). In the default eval,
  any golden placed under `baselines/` must use that canonical name, and a
  co-located golden cannot shadow an existing legacy baseline in `baselines/`.
  Any other speed load adds its ID.
- `_meta` in a golden records its `engine`, `load`, `accelerator`, a copy of the
  load's `params`, and the number of `runs` when it is known.
  `validate_evals.py` fails when `params` differ from the load file, so a load
  cannot change without calibrating its goldens again.

### Example: add a second speed test to an engine

`qwen3.5-35b-fp8-tp4-ep` has a speed load with 1024 input tokens. To also test
8192 input tokens:

1. Describe the traffic in `loads/bench_serve_8k1k_c16.yaml`:

   ```yaml
   schema_version: 1
   id: bench_serve_8k1k_c16
   kind: perf
   runner: bench_serve
   suite: bench_serve
   params:
     isl_osl: ["8192:1024"]
     concurrency: [16]
     random_range_ratio: 0.8
     temperature: 0
   ```

2. Bind it to the engine in
   `src/vllm_torchtpu/models/qwen3_5/validation/evals/qwen3.5-35b-fp8-tp4-ep.speed-8k1k.yaml`:

   ```yaml
   schema_version: 1
   id: qwen3.5-35b-fp8-tp4-ep.speed-8k1k
   engine: qwen3.5-35b-fp8-tp4-ep
   accelerator: v7x
   checks:
     - load: bench_serve_8k1k_c16
       golden: scripts/vllm/benchmarking/baselines/perf/v7x/qwen3.5-35b-fp8-tp4-ep.bench_serve_8k1k_c16.baseline.json
       gate: required
       tolerance: 0.05
   ```

3. Run it three times. Each run needs its own `--results-dir`, because `--eval`
   deletes earlier results from the directory. These runs fail with
   `MISSING_GOLDEN`, since the golden does not exist yet:

   ```bash
   for i in 1 2 3; do
     ./scripts/vllm/benchmarking/run_eval_flow.sh \
       --eval qwen3.5-35b-fp8-tp4-ep.speed-8k1k --results-dir /tmp/speed-8k1k/$i
   done
   ```

4. Print the candidate golden JSON from the three runs, then copy the
   `bench_serve_8k1k_c16` value (for example via `| jq .bench_serve_8k1k_c16`)
   into the golden file in your PR. `0` leaves TTFT out of the gate (see
   [Goldens of an eval](#goldens-of-an-eval---calibrate---eval)):

   ```bash
   python3 scripts/vllm/benchmarking/check_regression.py \
     --calibrate --eval qwen3.5-35b-fp8-tp4-ep.speed-8k1k \
     --gate-ttft-max-concurrency 0 \
     --results-dir /tmp/speed-8k1k/1 \
     --results-dir /tmp/speed-8k1k/2 \
     --results-dir /tmp/speed-8k1k/3 \
     | jq .bench_serve_8k1k_c16
   ```

5. Check the files:

   ```bash
   python3 scripts/vllm/benchmarking/validate_evals.py
   ```

## Quick Start

```bash
# Guard configs (scheduled perf builds)
./scripts/vllm/benchmarking/run_benchmarks.sh --config qwen3-coder-30b-fp8-tp8-ep

# Nightly sweeps
./scripts/vllm/benchmarking/run_benchmarks.sh --config qwen3-coder-30b-tp8-ep
./scripts/vllm/benchmarking/run_benchmarks.sh --config qwen3.5-35b-fp8-tp4-ep
./scripts/vllm/benchmarking/run_benchmarks.sh --config qwen3.5-35b-fp8-tp8-ep
./scripts/vllm/benchmarking/run_benchmarks.sh --config qwen3.5-35b-fp8-dp4-tp2-ep
./scripts/vllm/benchmarking/run_benchmarks.sh --config qwen3-coder-480b-fp8-tp8-ep

# Manual full 480B sweep, not run in CI
./scripts/vllm/benchmarking/run_benchmarks.sh --config qwen3-coder-480b-fp8-tp8-ep-full

# Pin a deterministic results dir (used by CI)
./scripts/vllm/benchmarking/run_benchmarks.sh --config qwen3-coder-30b-tp8-ep --results-dir /tmp/perf

# Dry run (print commands without executing)
./scripts/vllm/benchmarking/run_benchmarks.sh --config qwen3-coder-480b-fp8-tp8-ep --dry-run
```

## Available Configs

| Config | Model | MoE | EP | Weight quant | CI tier |
|--------|-------|-----|----|----|----|
| `qwen3-coder-30b-fp8-tp8-ep` | Qwen3-Coder-30B-A3B-Instruct-FP8 | yes | on | fp8 | guard (scheduled) |
| `qwen3-coder-30b-tp8-ep` | Qwen3-Coder-30B-A3B-Instruct | yes | on | none | nightly |
| `qwen3-30b-a3b-fp4-moe-tp8-ep` | Qwen3-30B-A3B | yes | on | fp4 routed experts (on load) | nightly (v7x) |
| `qwen3.5-35b-fp8-tp4-ep` | Qwen3.5-35B-A3B-FP8 | yes | on | fp8 | nightly |
| `qwen3.5-35b-fp8-tp8-ep` | Qwen3.5-35B-A3B-FP8 | yes | on | fp8 | nightly |
| `qwen3.5-35b-fp8-dp4-tp2-ep` | Qwen3.5-35B-A3B-FP8 | yes | on | fp8 | nightly |
| `qwen3-coder-480b-fp8-tp8-ep` | Qwen3-Coder-480B-A35B-Instruct-FP8 | yes | on | fp8 | nightly short sweep |
| `qwen3-coder-480b-fp8-tp8-ep-full` | Qwen3-Coder-480B-A35B-Instruct-FP8 | yes | on | fp8 | manual only |
| `cosmos3-super-tp8-multimodal` | Cosmos3-Super (reasoner), image requests | no | off | none | manual only |

Most configs are shell files in `configs/`. Add your own by copying an existing one.

`qwen3.5-35b-fp8-tp4-ep` is a YAML engine in
`src/vllm_torchtpu/models/qwen3_5/validation/engines/`. Use
`run_eval_flow.sh --eval qwen3.5-35b-fp8-tp4-ep` to run its full default eval
manifest and write `gate_result.json`. With `--config qwen3.5-35b-fp8-tp4-ep`,
`run_benchmarks.sh` takes the engine settings, benchmark traffic, and tolerances
from that default eval (and `run_eval_flow.sh --config` keeps its own suite
selection while taking matching suite parameters); pass `--eval <eval_id>`
alongside `--config` in `run_benchmarks.sh` to send another eval's `bench_serve`
traffic only (see [What goes where](#what-goes-where)).

An engine is either a co-located `<model>/validation/engines/<id>.yaml` (or
`upstream/<family>/validation/engines/<id>.yaml`) or `configs/<id>.sh`, never
both: `validate_evals.py` rejects a name that has both or is duplicated across
roots. Several scripts still read `configs/<id>.sh` directly (for example
`mp_multihost_entry.sh`, `k3_1p1d.sh`, `inferencex/agentx_sweep.sh`, and
`generate_roofline_targets.py`), so only migrate a config from
`configs/<id>.sh` to a YAML engine after all of its readers can handle YAML
engines. To see the shell variables an engine sets:

```bash
python3 scripts/vllm/benchmarking/validate_evals.py render-engine --engine qwen3.5-35b-fp8-tp4-ep
```

## What It Does

1. Loads a config (model, TP, ISL/OSL sweep, concurrency levels)
2. Starts a `vllm serve` instance with the right flags
3. Optionally runs discarded full-traffic warmup passes
4. Runs `benchmark_serving.py` (from your vLLM install) for each ISL/OSL x concurrency combo
5. Saves JSON results to `benchmark_runs/<model>_tp<N>_<timestamp>/`

## Regression Checks

CI (`.buildkite/pipeline_perf.yml`) runs `check_regression.py` against the same
live server: once for performance, and once for each accuracy task.

### Performance (`--mode perf`)

Compares the benchmark JSON to `baselines/perf/<chip>/<config>.baseline.json`,
with a 5% tolerance. Baselines are per TPU chip. `run_eval_flow.sh` reads the
chip from `TPU_ACCELERATOR_TYPE`, or when unset from local VFIO sysfs and then
the GCE metadata (`tpu7x-8` is chip `v7x`; `v6e-8` is `v6e`):

- A chip with no baseline for the config reports its numbers without the gate
  and prints a `::warning::` saying so. Check in a calibrated baseline to gate
  it, or pass `--skip-perf-check` to report on purpose.
- A run that cannot read its chip stops before the server starts, unless it
  passes `--skip-perf-check`.

Gated metrics:

- Median TPOT
- Total token throughput
- Output token throughput
- Completed requests, as a floor relative to the baseline
- Median TTFT, only where the baseline entry carries it

Under closed-loop load beyond the prefill-admission capacity
(DP x max-num-batched-tokens / prompt-len), median TTFT is queue-position noise,
so nightly baselines are calibrated with `--gate-ttft-max-concurrency 0` to omit
it.

```bash
python3 scripts/vllm/benchmarking/check_regression.py \
  --mode perf \
  --results-dir <DIR> \
  --baseline scripts/vllm/benchmarking/baselines/perf/<chip>/<config>.baseline.json
```

#### Roofline and AgentX speed gates

`baselines/perf/<chip>/roofline_targets.json` (for example
`baselines/perf/v7x/roofline_targets.json`) holds modeled output throughput per
physical chip, generated from `vllm_torchtpu.roofline` by
`scripts/vllm/benchmarking/generate_roofline_targets.py` (run with `--check` to
verify the checked-in file is up to date). Its `targets` map has one entry per
modeled config: the `num_chips` it was modeled on, and for each cell an
`output_token_throughput_per_chip` and a `status` (`ok`, `unverified` or `oom`;
`ok` when absent). Its `not_modeled` map names the configs that the model does
not cover, each with a `reason` and an optional `detail`. A config cannot
appear in both maps. The other fields describe the model run and are not read.

Pass `--roofline-targets <file>` and `--config-name <config>` in perf check mode
to print each measured cell as a percentage of its target. `--baseline` is then
optional, so one run can check the baseline, check speed targets, or do both.
Speed checks stay advisory (`exit 0`) until a ratio flag is passed.
`run_eval_flow.sh` runs the roofline check as a separate advisory
`check_regression.py` call with `--roofline-targets
baselines/perf/<chip>/roofline_targets.json` and `--config-name <config>`
whenever that chip's targets file exists, writing its report to
`$RESULTS_DIR/roofline_check.md`, and skips it under `--skip-perf-check` or in
runs without `bench_serve`.

- The measured value is the cell's `output_throughput` divided by the physical
  chip count (`--chips <N>`, or else the config's `num_chips`). When an explicit
  chip count differs from the modeled `num_chips`, a `NOTE:` line is printed to
  stderr.
- Add `--min-roofline-ratio <float>` (for example `0.04`) to turn the roofline
  report into a blocking gate on `status == "ok"` cells. Cells with
  `status == "unverified"` stay advisory unless `--enforce-unverified-rooflines`
  is also passed. A gated cell fails the gate when it has no result file, like
  a baseline cell with no result, when its `output_throughput` is missing,
  negative, or non-finite, or when `num_prompts` is missing or non-positive or
  `completed` is missing, invalid, or below 95% (`COMPLETION_FLOOR_RATIO`) of
  `num_prompts` (`FAIL (incomplete)`, or `FAIL (throughput, incomplete)` when
  both throughput and completion fail, with `, unverified` appended when
  `--enforce-unverified-rooflines` gates an unverified cell). If no non-`oom`
  measured cell matches a target cell in blocking mode, the run exits `2`
  before printing any table.
- Checked-in v7x baselines currently reach `5.52%` to `17.67%` of the
  hard-floor roofline targets on `qwen3.5-397b-fp8-tp1-dp8-ep` (`4.78%` to
  `17.67%` across all four modeled v7x baselines). Pick a
  `--min-roofline-ratio` that your config's healthy baseline clears (for
  example `0.04` below).
- A measured cell is listed as `SKIP` when the config has no target for it,
  when its target has `status` `oom`, or (when the cell is not gated) when its
  result has a missing, negative, or non-finite `output_throughput`. A
  target cell that was not measured is listed only when it is gated.
- A config under `not_modeled`, or not listed in either map, prints a
  not-modeled note instead of a table and keeps the baseline exit code. Such a
  run needs no result files unless `--baseline` is also given.

For AgentX runs (discovered via `agentx_points.py`:
`conc_<N>/.../profile_export_aiperf.json` with concurrency taken from the
`conc_<N>/` folder name, top-level `<label>_c<N>.json`, or a `conc_<N>/`
directory with no result file; exports outside `conc_<N>/` are skipped), pass
`--agentx-gpu-reference <json>` with `--chips <N>` to compare each point against
a GPU Pareto curve at its P90 interactivity.

- The GPU reference JSON holds
  `[{"p90_interactivity", "out_tok_s_per_gpu"}, ...]` or `{"points": [...]}`
  extracted from a reference GPU AgentX replay sweep for the same model and
  trace (for example, published InferenceX GPU results or a GPU run collected
  with `scripts/vllm/benchmark/inferencex/agentx_client.sh`). `out_tok_s_per_gpu`
  must not increase as `p90_interactivity` rises.
- `agentx_gate.py` divides total output throughput by `--chips`, which counts
  all physical chips across both prefill and decode pools for a disaggregated
  run (`prefill_chips + decode_chips`). To stay on the same whole-deployment
  basis, `out_tok_s_per_gpu` in the reference file must also divide total GPU
  output throughput by total serving GPUs across both pools (not decode GPUs
  only, unlike `bench_metrics.derived_metrics`).
- Checked-in GPU reference curve files and CI wiring are tracked as follow-up
  work under [#4509](https://github.com/vllm-project/vllm-torchtpu/issues/4509).
- P90 interactivity is read from `request_metrics.latency.intvty.p90`,
  `p90_interactivity`, `1000.0 / p90_tpot_ms`, or `inter_token_latency.p90` via
  `bench_metrics.agentx_derived_metrics` (which accepts only `"unit": "ms"`).
- Linear interpolation applies across the curve. A point whose P90 interactivity
  falls below the curve's lowest point is compared against that
  lowest-interactivity point's GPU throughput (`clamped to min`) so an
  interactivity regression cannot skip the gate. A point above the curve's
  highest interactivity is listed as `SKIP (above range)`.
- Add `--min-gpu-ratio <float>` to require each gated point's output throughput
  per physical chip to reach that fraction of `out_tok_s_per_gpu` and to meet
  the 95% request completion floor (`COMPLETION_FLOOR_RATIO`: `request_count`
  against `error_request_count` and optional `completed_request_count` on
  `profile_export_aiperf.json`, or `num_requests_successful` (or
  `request_accounting.records_profiled`) against
  `request_accounting.records_error_dropped` on `<label>_c<N>.json`).
  Completion is checked before reading throughput and interactivity, so a clean
  point with zero successful requests and no throughput or interactivity
  reports `FAIL (incomplete)` instead of exiting `2`. Missing, invalid, or
  sub-95% completion fails the point in blocking mode (`FAIL (incomplete)`, or
  `FAIL (throughput, incomplete)` when both fail), even if its P90 interactivity
  is above the curve's range.
- Points with a `HARD_TIMEOUT` marker (including truncated JSON or missing or
  non-`ms` latency units after a timeout), points with `was_cancelled=true`
  (including missing or non-`ms` latency units in a readable cancelled file),
  and `conc_<N>/` directories with no export, aggregate, or `HARD_TIMEOUT`
  marker (`no result file`) fail the gate when `--min-gpu-ratio` is set. The
  blocking gate also fails when every clean point is above the curve's range.

The run exits `2` when a targets or GPU reference file is malformed (including a
GPU curve whose `out_tok_s_per_gpu` rises with `p90_interactivity`), when a chip
or ratio flag is invalid, when no chip count is known, or when a modeled
config's results directory has no `isl*_osl*_c*.json` files. With
`--agentx-gpu-reference` it also exits `2`:

- when `--chips` is not given;
- when the results directory has no AgentX result files or `conc_<N>/`
  directories;
- when two `profile_export_aiperf.json` files or two `<label>_c<N>.json`
  aggregates map to the same `(parent_dir, concurrency)` scope;
- when a result file is not a readable JSON object and no `HARD_TIMEOUT`
  marker covers it;
- when a clean result with successful requests (or without completion
  accounting) lacks a non-negative output throughput or a positive P90
  interactivity (including an `inter_token_latency` block whose `unit` is not
  `"ms"`).

`--roofline-targets` needs `--config-name`;
`--min-roofline-ratio` needs `--roofline-targets`;
`--enforce-unverified-rooflines` needs `--min-roofline-ratio`;
`--min-gpu-ratio` needs `--agentx-gpu-reference`; and `--config-name` and
`--chips` need `--roofline-targets` or `--agentx-gpu-reference`. All seven
speed and chip flags are usage errors outside perf check mode.

```bash
python3 scripts/vllm/benchmarking/check_regression.py \
  --mode perf \
  --results-dir <DIR> \
  --roofline-targets scripts/vllm/benchmarking/baselines/perf/v7x/roofline_targets.json \
  --config-name qwen3.5-397b-fp8-tp1-dp8-ep \
  --chips 4 \
  --min-roofline-ratio 0.04
```

### Accuracy (`--mode eval`)

Compares `lm_eval` accuracy to `baselines/eval/<config>.<task>.baseline.json`.
The default tolerance is 1.5pp; a config can override it with `EVAL_TOLERANCE`.
Only keys present in the baseline are gated.

Each task is compared on the accuracy metric of its baseline entry, the first
in the script's `ACC_KEYS` order when the entry has several. A task whose
results lack that metric fails as `(no result)`. No other accuracy metric of
the task stands in for it.

Where the baseline carries a standard error (`exact_match_stderr`), the allowed
drop becomes a one-sided 95% significance test:

```text
max(tolerance, 1.645 * hypot(stderr_baseline, stderr_run))
```

When only one side records a standard error, the two cases differ:

- **Baseline only**: it sets the scale for both sides, `sqrt(2) * stderr_baseline`.
- **Run only**: it covers only its own side, and the baseline is treated as
  exact, `stderr_run`.

The flat tolerance applies only where neither side records one.

> [!NOTE]
> **Why combine both standard errors?** The gate compares two independent runs,
> so the noisy quantity is their *difference*, whose standard error combines
> both sides in quadrature. Using one raw stderr would still fail ~24% of clean
> reruns on small benchmarks like `humaneval_plus_tpu` (N=164).

```bash
python3 scripts/vllm/benchmarking/check_regression.py \
  --mode eval \
  --results-dir <DIR> \
  --baseline scripts/vllm/benchmarking/baselines/eval/<config>.<task>.baseline.json
```

`--calibrate` writes a baseline as the median of the runs, one `--results-dir`
per run:

```bash
python3 scripts/vllm/benchmarking/check_regression.py \
  --mode eval --calibrate --task-filter <task> \
  --results-dir <RUN1> --results-dir <RUN2> --results-dir <RUN3>
```

`--task-filter` selects the tasks that go into the baseline. It takes
comma-separated tasks, or `all` for every task in the runs. Its default is
`mmlu_llama`, `mmlu_llama_humanities`, `mmlu_llama_stem`,
`mmlu_llama_social_sciences`, `mmlu_llama_other`, `mmlu_pro`,
`humaneval_plus_tpu`, and `mbpp_plus_tpu`. Any other task, such as `mmmu_pro`,
needs the flag.

`--calibrate` exits `2` instead of writing a baseline when a run has no
selected task or lacks an accuracy metric that another run has. A run may lack
a standard error. The baseline then takes the median of the standard errors
that the other runs reported.

### Goldens of an eval (`--calibrate --eval`)

`check_regression.py --calibrate --eval <eval>` prints a single JSON object
keyed by `load_id` to stdout (with tables and diagnostics on stderr) as the
median of the runs, without writing any files on disk. `--load <load>` selects
one check. Pass one `--results-dir` per run of `run_eval_flow.sh --eval`. It
exits `2` and prints nothing to stdout when any rule is broken:

- Every run has a `gate_result.json` for the same engine, chip and load without
  an `ERROR` verdict or `SKIP` check status, and its recorded parameters equal
  the load file. A run without a golden (`MISSING_GOLDEN`) counts.
- Every run has every cell or task, with finite values, `max_concurrency`
  matching the load, the same `num_prompts`, at least 95% completed requests,
  and passes the gate against the candidate golden.
- A cell that the existing golden already has keeps its set of gated metrics. A
  new cell needs `--gate-ttft-max-concurrency`, which says up to which
  concurrency TTFT is gated. An accuracy golden keeps its rows.
- `evalscope` checks cannot be calibrated this way yet, because their results
  do not record their parameters. `json_schema` checks and checks with
  `gate: off` are skipped.

Each emitted entry carries `_meta`, preserves any existing `_policy` from disk,
and drops every other `_` key (such as `_source`). Contributors review and copy
each `<load_id>` value from the printed JSON into its golden file in their PR,
then run `validate_evals.py` to check `_meta` and verify that no other eval
shares the same golden for a different engine, load, or chip.
`baseline-freeze.yml` enforces the freeze policy on any edited frozen baseline.

### Baseline freeze policy (`--mode update`)

A baseline file is in one of two states, recorded in a top-level `_policy`
block. A file without the block, or with a block that has no `state`, is in
`development`.

- `development`: the setup is still below its target. Anyone may update the
  baseline.
- `frozen`: the setup met its target. The gated values, `_meta`, the state,
  the owner, and the existing `approval` record change only when the same
  change adds a new `approval` record whose `approver` is the `owner` named in
  the file before the change.

```json
{
  "_policy": {
    "state": "frozen",
    "owner": "<GitHub handle>",
    "approval": {
      "approver": "<GitHub handle>",
      "reference": "<URL of the PR or issue where the owner approved>"
    }
  },
  "mmlu_pro": {"exact_match,custom-extract": 0.7664}
}
```

The rule in detail:

- The gated values are all top-level keys that do not start with `_`, compared
  with JSON type equality (`1` and `true` are distinct). When present, `_meta`
  is also covered by the freeze check so changing load parameters on a frozen
  golden requires owner approval. Other `_` keys, such as `_source`, change
  freely.
- A `frozen` block must name an `owner`. `approval` is optional and needs both
  `approver` and `reference`. Each of the three is a non-empty string with
  leading and trailing whitespace stripped before comparison; `owner` and
  `approver` also strip leading `@` and ignore case, matching GitHub handles
  (a bare `@` or whitespace inside the handle is rejected). Explicit `"_policy": null` and unknown keys inside
  `_policy` or `_policy.approval` are rejected.
- An `approval` record cannot be reused from the previous file. A record that
  the file already carried before the change does not approve the change, and
  removing or mutating it on a `frozen` baseline requires a new approval from
  the owner.
- A new baseline file and a `development` baseline need no approval, also to
  become `frozen`. Deleting a `development` baseline needs no approval, while
  deleting a `frozen` baseline is rejected until it is unfrozen with owner
  approval first.

`--mode update` checks a change to a baseline file against this rule. Pass the
file before the change as `--previous-baseline`, omit `--previous-baseline` for
a new baseline file, or omit `--baseline` for a deleted baseline file. The
check compares the files and does not open `reference`, so a reviewer confirms
the approval there.

GitHub Actions (`.github/workflows/baseline-freeze.yml`) runs
`check_baseline_updates.py` on pull requests and merge groups to check every
added, modified, deleted, or renamed `*.baseline.json` file (both under
`scripts/vllm/benchmarking/baselines/` and co-located under
`validation/baselines/`). Run
it locally against `origin/main` before pushing:

```bash
python3 scripts/vllm/benchmarking/check_baseline_updates.py \
  --base-ref "$(git merge-base origin/main HEAD)"
```

It exits `0` when the change follows the policy and `1` when a frozen baseline
changed or was deleted without owner approval. It exits `2` when a file cannot
be read, is not a standard JSON object (including `NaN` or `Infinity`), or has
a malformed `_policy` block.

`--mode update` accepts only `--baseline` and `--previous-baseline` (requiring
at least one of them), and `--previous-baseline` is only valid in update mode.
Any other combination is a usage error (exit `2`).

```bash
git show origin/main:<baseline path> > /tmp/previous.baseline.json
python3 scripts/vllm/benchmarking/check_regression.py \
  --mode update \
  --previous-baseline /tmp/previous.baseline.json \
  --baseline <baseline path>
```

## Accuracy Evaluation (`lm_eval`)

### Tasks

| Task | Enabled by | Endpoint | Gated metric |
|------|------------|----------|--------------|
| `mmlu_llama`, `mmlu_pro` | `--run-lm-eval` or `--eval-suites` | chat completions | `exact_match` |
| `gsm8k` | `--eval-suites gsm8k` (or `all`) | chat completions | `exact_match` |
| `humaneval_plus_tpu`, `mbpp_plus_tpu` | `--run-code-eval` or `--eval-suites` | chat completions | pass@1 |
| `mmmu_pro` | `--run-mm-eval` or `--eval-suites` (via `evalscope`) | chat completions | `acc` |
| `json_schema` | `--eval-suites json_schema` (or `all`) (via `eval_json_schema.py`) | chat completions | `acc`, which must be 1.0 |

- `--run-lm-eval` walks `LM_EVAL_TASKS` (default `mmlu_llama mmlu_pro`; configs
  may narrow it).
- The code tasks use the full EvalPlus datasets, with evalplus-style instruct
  prompting and code-block extraction (see `lm_eval_tasks/`).
- Each task gates only when its baseline file exists, except `json_schema`,
  which always has its shared pass-rule baseline (like other suites,
  `EVAL_SOFT_FAIL=1` still turns a `json_schema` regression failure into a
  warning via `eval_regression_failed`).
- `json_schema` sends every prompt of a task config with its case's JSON Schema
  as `response_format` (`json_schema`, `strict`). A response is valid when it
  is not truncated (`finish_reason` other than `length`), parses as JSON, and
  satisfies the schema. An HTTP 400 or 422 answer counts as an invalid
  response; any other HTTP error (such as 401, 403, 404, 429, or 5xx) or an
  unreachable endpoint fails the suite without a result.
  The pass rule is the same for every config and is not calibrated: `acc` must
  be 1.0 (`baselines/eval/json_schema.pass_rule.baseline.json`, tolerance 0),
  with `EVAL_SOFT_FAIL=1` still turning a regression failure into a warning via
  `eval_regression_failed`.
  The default task config, `task_configs/json_schema_default.yaml`, has 24
  prompts in 3 cases; a config names another file with
  `JSON_SCHEMA_TASK_CONFIG`. `eval_json_schema.py` checks a fixed set of JSON
  Schema keywords and refuses a task config whose schema uses any other, so
  it never passes a constraint it did not check.

### Tuning the `lm_eval` invocation

Two config vars tune the `lm_eval` invocation, for matching an external
reference run:

- `EXTRA_LM_EVAL_MODEL_ARGS`: `key=value` pairs merged into `--model_args`,
  last-wins per key.
- `LM_EVAL_GEN_KWARGS`: *replaces* the per-task `--gen_kwargs`, which is a
  merging action in lm-eval.

A generation cap goes in `LM_EVAL_GEN_KWARGS` as `max_gen_toks`: the
`--model_args` value is only a fallback for tasks whose yaml omits the key, and
`mmlu_pro` sets 2048 itself.

`LM_EVAL_GEN_KWARGS` takes either form lm-eval accepts, but not a mix:

- **JSON**, with double quotes: `{"chat_template_kwargs": {"thinking": false}}`.
  Any value containing `{` must be valid JSON, since lm-eval raises rather than
  falling back to its `key=value` parser once it sees a brace.
- **`key=value`**: `until=['<|im_end|>']`.

> [!TIP]
> **Suppressing reasoning is per-template, not universal.** The harness default
> sends `chat_template_kwargs: {"enable_thinking": false}`; a template keyed on
> a different flag ignores it silently and the model reasons anyway — Kimi-K2.6
> wants `thinking`. Check the checkpoint's `chat_template.jinja` before assuming
> the default lands.

### `run_eval_flow.sh` flags

- `--base-url URL`: API root URL (not a full route like `/v1/chat/completions`) with optional scheme, port, and path prefix. Bare host defaults to `:8000`; trailing `/` and `/v1` on the path are stripped, and paths beneath `/v1/` are rejected. Cannot be combined with `--host` or `--port`. Connects to the endpoint instead of starting a local server.
- `--served-model-name NAME`: Model name sent in requests to a running server (`--base-url`, `--host`, or `--skip-benchmark` with the server already on `localhost`) when it differs from the config's `MODEL`. Before a run sends a request to a server it did not start (`--base-url`, `--host`, or `--skip-benchmark` with the server on `localhost`), it reads `<server>/v1/models` (sending `OPENAI_API_KEY` as a bearer token when set) and stops unless the name it will send is listed there. That name is `--served-model-name` when given, otherwise the config's `MODEL`. A lookup that fails (connection error, HTTP error, or a response that is not a model list) also stops the run.
- `--eval-suites LIST`: Comma-separated list of accuracy suites (`mmlu_llama`, `mmlu_pro`, `gsm8k`, `humaneval_plus_tpu`, `mbpp_plus_tpu`, `mmmu_pro`, `json_schema`, `all`, or `none`). `all` covers whichever of `mmlu_llama` and `mmlu_pro` the config's `LM_EVAL_TASKS` lists (both by default; a config that narrows the list to `mmlu_pro` gets no `mmlu_llama`), then `gsm8k`, `humaneval_plus_tpu`, and `mbpp_plus_tpu`, then `mmmu_pro` for `*multimodal*` configs, then `json_schema`. Precedence is `--eval-suites` > legacy `--run-*-eval` flags > config `EVAL_SUITES` > none.
- `--perf-suites LIST`: Comma-separated list of performance suites (`bench_serve`, `all`, or `none`; `all` currently runs `bench_serve`). Precedence matches eval suites: `--perf-suites` > legacy `--skip-benchmark` (which removes `bench_serve`) > config `PERF_SUITES` > `bench_serve`. Runs without `bench_serve` skip the perf regression check and the `ci.vllm.ai` dashboard publish. `--skip-benchmark` also decides which server the evals use: unless `--perf-suites` selects `bench_serve`, it never starts a server (even next to `--perf-suites none`) and sends the evals to the one already on `localhost:$PORT`, while `--perf-suites none` without `--skip-benchmark` runs `cleanup_server.sh` and starts a server for the evals. A `spec_bench` config cannot run eval-only on a server the script starts, because its servers exist only inside its `(BS, K)` sweep; the script rejects that before the cleanup, so point it at a running server with `--host`, `--base-url`, or `--skip-benchmark`.

## Speculative Decoding (`run_benchmarks.sh --mode spec_bench`)

`run_benchmarks.sh` supports two runner modes via `--mode serving|spec_bench`
(or `BENCHMARK_MODE=serving|spec_bench`; distinct from `check_regression.py
--mode perf|eval|update` above). In `spec_bench` mode, the runner sweeps batch
size (`SPEC_BS_LIST`) × speculative draft tokens (`SPEC_K_LIST`) on the
[Spec-Bench](https://github.com/hemingkx/Spec-Bench) dataset:

1. Restarts `vllm serve` per `(BS, K)` cell with `--max-num-seqs <BS>` and
   `--speculative-config` (`K=0` starts without `--speculative-config` as the
   no-speculation baseline).
2. Runs `SPEC_WARMUP_PROMPTS` warmup prompts and `SPEC_REPS` measured passes of
   `vllm bench serve --dataset-name spec_bench --max-concurrency <BS>`.
3. Saves per-cell results to `bs<BS>/k<K>_rep<N>.json` and aggregates mean E2E
   time, speedup vs. `K=0`, and acceptance rate via `summarize_spec_bench.py`
   into `spec_benchmark_summary.json` and `spec_benchmark_summary.md`.

```bash
./scripts/vllm/benchmarking/run_benchmarks.sh --config qwen3-0.6b-ngram
```

### Spec-Bench Configs

| Config | Model | Method | Draft | K swept | Topology |
|--------|-------|--------|-------|---------|----------|
| `qwen3-0.6b-ngram` | Qwen3-0.6B | `ngram` | - | `0 1 2 4` | TP=1 (smoke) |
| `llama-3-8b-ngram` | Meta-Llama-3-8B-Instruct | `ngram` | - | `0 1 2 4 8` | TP=1 |
| `llama-3.3-70b-eagle3` | Llama-3.3-70B-Instruct | `eagle3` | `Llama-3.3-70B-Instruct-Eagle3` | `0 1 2 3 4` | TP=8 |
| `gemma-4-31b-it-mtp` | gemma-4-31B-it | `mtp` | `gemma-4-31B-it-assistant` | `0 1 2 3 4 5` | TP=8 |
| `qwen3.5-397b-fp8-mtp` | Qwen3.5-397B-A17B-FP8 | `mtp` | built-in MTP head | `0 1 2 3 4 5` | TP=8, EP |
| `qwen3-4b-dflash` | Qwen3-4B | `dflash` | `Qwen3-4B-DFlash-b16` | `0 15` | TP=1 |
| `qwen3-4b-dspark` | Qwen3-4B | `dspark` | `dspark_qwen3_4b_block7` | `0 7` | TP=1 |
| `qwen3.5-35b-fp8-dflash` | Qwen3.5-35B-A3B-FP8 | `dflash` | `Qwen3.5-35B-A3B-DFlash` | `0 15` | DP=2 × TP=4, EP |

## Prerequisites

- vLLM installed (provides `benchmark_serving.py`)
- `vllm_torchtpu` installed (this repo)
- TPU device available
- Model weights downloaded (or use `--load-format dummy` via config)

## Results

Results are saved to `benchmark_runs/` (gitignored). Each run creates a directory containing:

- `config.json` — benchmark parameters
- `isl<N>_osl<N>_c<N>.json` — per-combo results from benchmark_serving.py (`serving` mode)
- `bs<BS>/k<K>_rep<N>.json`, `spec_benchmark_summary.json`, `spec_benchmark_summary.md` — per-cell results and aggregated speedup/acceptance tables (`spec_bench` mode)
- `server.log` — vLLM server output
- `benchmark.log` — run metadata

`publish_perf_dashboard.py` sends a results directory's
`isl<N>_osl<N>_c<N>.json` files to the Performance tab of
[ci.vllm.ai](https://ci.vllm.ai/perf), next to the GPU runs of the same model.
A perf step opts in with `UPLOAD_TO_VLLM_CI: "1"` in its `env`;
`run_eval_flow.sh` then publishes that step's own results after the database
upload, and skips it on PRs and non-main branches like that upload. `--dry-run`
prints the rows without posting them.

`upload_results.py --results-dir <DIR>` writes one BigQuery row for each
measured point in a results directory. `--skip-db-upload` prints the
statements without running them.

| In the directory | Row |
|------------------|-----|
| `isl<N>_osl<N>_c<N>.json` | One per cell: the `vllm_bench` metrics, with the run's accuracy scores as `lm_eval`. Also written to Spanner unless `--skip-spanner` is set |
| `conc_<N>/.../profile_export_aiperf.json` (discovered via `agentx_points.py`) | One per AgentX replay point, at concurrency N, uploaded strictly from `profile_export_aiperf.json` (preserving all 25 aiperf fields, `end_time`, `workload`, and `model`, plus `"hard_timeout": true` when a `HARD_TIMEOUT` marker covers the point), and interactivity only (`median_intvty`, `p90_intvty`, `p99_intvty`) as `derived` (`inter_token_latency` must report `"unit": "ms"`; `upload_results.py` does not yet take chip-count flags, so per-chip throughput is not computed) |
| `results_*.json` and no cell | One for the run: the accuracy scores as `lm_eval`. Resolves `model_id` from `config.json`, falling back to a consistent `model_name` in `results_*.json` or the run's AgentX exports |

A directory with none of these (and no unreadable `results_*.json`) uploads
nothing and exits `0`.

`agentx_points.py` owns shared AgentX point discovery for benchmark tooling
(`N` is a positive integer with no leading zero):

- Top-level `<label>_c<N>.json` aggregates (excluding `isl*_osl*_c*.json` and
  `results_*.json`), `profile_export_aiperf.json` files under any `conc_<N>/`
  directory (nested `conc_<N>/` paths resolve to the innermost `conc_<N>/`
  scope), and `conc_<N>/HARD_TIMEOUT` markers each identify a point on their
  `(parent_dir, concurrency)` scope.
- When both `<label>_c<N>.json` and `conc_<N>/.../profile_export_aiperf.json`
  exist in the same scope, they pair into one point. `upload_results.py`
  uploads strictly from `profile_export_aiperf.json` (preserving all 25 aiperf
  fields, `end_time`, `workload`, and `model`); it never synthesizes a row from
  a `<label>_c<N>.json` aggregate alone.
- An export outside any `conc_<N>/` directory, such as top-level
  `profile_export_aiperf.json`, `conc_abc/`, or `conc_16_old/`, is not a point.
  It is named on stderr and skipped.
- Two aggregates or two exports in the same `(parent_dir, concurrency)` scope,
  or two discovered points sharing the same concurrency across subtrees (for
  example `run_a/conc_16` and `run_b/conc_16`), stop the upload before any row
  is written because a BigQuery row has no subtree column.

`upload_results.py` exit status:

- Exits `0` when all rows upload (or are printed under `--skip-db-upload`), or
  when `<DIR>` has nothing to upload and no unreadable `results_*.json`.
- Exits `1` before writing any row when `--results-dir` does not exist,
  `config.json` exists but is unreadable or not a JSON object,
  `BUILDKITE_COMMIT` is unset, AgentX point discovery finds duplicate points in
  one scope or duplicate concurrencies across subtrees, or a standalone
  accuracy row cannot resolve a single `model_id`.
- Exits `1` after still uploading the remaining healthy rows when any
  `results_*.json`, speed-grid cell, or AgentX `profile_export_aiperf.json` is
  unreadable, malformed, missing a model name, or missing recognized
  statistics, when an AgentX point hit `HARD_TIMEOUT` with no
  `profile_export_aiperf.json` or has only a `<label>_c<N>.json` aggregate
  without `profile_export_aiperf.json`, or when a Spanner or BigQuery insert
  fails. Readable exports covered by `HARD_TIMEOUT` are uploaded with
  `"hard_timeout": true`.
- `run_eval_flow.sh` runs `upload_results.py ... || echo "Warning: results
  upload failed"`, so a non-zero exit logs a warning and keeps the CI step
  green; callers invoking `upload_results.py` directly receive exit status `1`.

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `PORT` | `8000` | Server port |
| `BENCHMARK_MODE` | `serving` | Runner mode: `serving` or `spec_bench` (also `--mode`) |
| `BENCHMARK_WARMUP_RUNS` | `0` | Full benchmark passes to discard before writing each gated result |
| `TPU_ACCELERATOR_TYPE` | Local VFIO sysfs, then GCE metadata | The TPU's accelerator type (`tpu7x`, `v6e-8`). `run_eval_flow.sh` reads the chip from it to pick the perf baselines. It reads the machine that runs the script, so a `--host` run must set it to the server's type |
| `EVAL_SOFT_FAIL` | `0` | `1` downgrades an eval regression to a `::warning` instead of failing the step. Perf regressions still fail. For a config whose eval baseline is new and whose run-to-run spread is not yet known — prefer it to `soft_fail` on the Buildkite step, which would mask the perf gate too. Forwarded into the pod by `.buildkite/kubernetes/common.sh` |
| `RANGE_RATIO_STYLE` (config var) | `symmetric` | How `RANDOM_RANGE_RATIO` is interpreted: `symmetric` = vllm bench serve native `[(1-r)L, (1+r)L]`; `min` = benchmark_serving.py-style `[rL, L]`, translated for vllm bench serve |
| `SPEC_METHOD` (config var) | (empty) | Speculative decoding method (`ngram`, `eagle3`, `mtp`, `dflash`, `dspark`); required when any `K > 0` |
| `SPEC_DRAFT_MODEL` / `SPEC_DRAFT_TP` (config var) | (empty) / `TENSOR_PARALLELISM` | Draft model and its TP size for methods that use a separate drafter |
| `SPEC_K_LIST` (config var) | `0 1 2 3 4 5` | Space-separated non-negative integer `K` values to sweep (`0` = baseline) |
| `SPEC_BS_LIST` (config var) | `1 4 8` | Space-separated positive integer batch sizes (`--max-num-seqs` and `--max-concurrency`) |
| `SPEC_BENCH_DATASET` / `SPEC_BENCH_CATEGORY` (config var) | auto-download / `summarization` | Path to Spec-Bench `question.jsonl` and category filter |
| `SPEC_NUM_PROMPTS` / `SPEC_WARMUP_PROMPTS` / `SPEC_REPS` (config var) | `100` / `20` / `2` | Prompts per measured pass, warmup prompts per cell, and measured repetitions per cell |
| `SERVED_MODEL_NAME` (config var) | (empty) | Optional `--served-model-name` passed in `spec_bench` mode |
| `EVAL_SUITES` (config var) | (empty) | Default comma-separated accuracy suites when neither `--eval-suites` nor `--run-*-eval` is passed |
| `PERF_SUITES` (config var) | (empty) | Default comma-separated performance suites (`bench_serve`, `all`, or `none`) when `--perf-suites` is omitted; legacy `--skip-benchmark` still removes `bench_serve` |
| `JSON_SCHEMA_TASK_CONFIG` (config var) | `task_configs/json_schema_default.yaml` | Task config of the `json_schema` suite. Read from the config file only, not from the environment. A run that selects `json_schema` stops before it starts a server when the file does not exist |
| `OPENAI_API_KEY` | (empty) | Sent as a bearer token to `/v1/models` and by `eval_json_schema.py`, and as `--api-key` to `evalscope` (in addition to `lm_eval` and `vllm bench serve`). `FORWARD` in `.buildkite/kubernetes/common.sh` does not name it, so a key set on a Buildkite kube step does not reach the pod; a gateway that requires the key then answers the `/v1/models` lookup with 401 and the run stops |

## Manual uBench Evaluation Workflow (`.github/workflows/ubench-eval.yml`)

`.github/workflows/ubench-eval.yml` provides a standalone request-only
`workflow_dispatch` entry point to request an out-of-band uBench evaluation run
on TPU hardware. The workflow declares `permissions: {}`, uses no secrets or
third-party actions, validates its inputs, writes a "Request Recorded" job
summary, and exits within its 5-minute timeout.

### Workflow inputs

| Input | Type | Allowed values |
|-------|------|----------------|
| `config_id` | choice | `qwen3_5_35b_a3b_fp8_eval` |
| `ref_type` | choice | `main` (default) or `nightly` |
| `target_ref` | string | 7 to 40 hex commit SHA for `main`, or a valid `YYYYMMDD` date for `nightly` |

### Repository variable and external poller wire protocol

The workflow stays inert until `vars.UBENCH_EVAL_LIVE` is set to `'true'` on
`vllm-project/vllm-torchtpu`.

An external outbound-only uBench polling service watches completed successful
`workflow_dispatch` runs of `ubench-eval.yml` whose `head_branch` is `main`
(runs dispatched from other branches are rejected fail-closed so branch copies
cannot drop input checks or alter `run-name`). It parses the workflow's
`run-name` wire format:

```text
uBench Eval | config=<config_id> | ref_type=<main|nightly> | target_ref=<target_ref>
```

Each recorded request maps to the deterministic request ID
`gh-run-<github.run_id>-<github.run_attempt>`. Using `Re-run all jobs` in GitHub
Actions increments `github.run_attempt` and creates a new request ID. For each
authorized request, the poller resolves `<ref_type>` and `<target_ref>` to an
immutable `@sha256` container image digest, launches the matching allowlisted
evaluation recipe, and records verdicts and results in internal evaluation
storage rather than posting them back to GitHub.

### External runner contract for `run_eval_flow.sh`

External evaluation runners such as uBench invoke `run_eval_flow.sh` against a
managed vLLM server using either the legacy `--config` interface or the unified
`--eval` manifest interface.

In legacy `--config` mode:

- Inputs: `--config <config_name>`, `--base-url <server_url>` (plus optional
  `--baseline-config <name>` and `--served-model-name <name>`),
  `--eval-suites <list>`, `--perf-suites <list>`, `--results-dir <dir>`,
  `--skip-db-upload`, optional `--skip-perf-check`, and `EVAL_SOFT_FAIL=1`
  when accuracy regressions should be downgraded to `::warning` and kept out
  of the exit code (every selected suite always runs either way).
- Outputs under `--results-dir`: per-cell serving benchmark files
  (`isl<N>_osl<N>_c<N>.json`), accuracy result files (`results_*.json`), and
  regression check reports (`eval_check_<task>.md`, `regression_check.md`, and
  `roofline_check.md`).

In manifest `--eval` mode:

- Inputs: `--eval <eval_id_or_path>` (cannot be combined with `--config`,
  `--skip-perf-check`, `--eval-suites`, `--perf-suites`, `--run-*-eval`,
  `--skip-benchmark`, or `--baseline-config`), `--base-url <server_url>` (or
  local server boot), `--results-dir <dir>` (must be a dedicated per-run
  directory, because `--eval` removes `gate_result.json` and recursively deletes
  all `results_*.json` and `isl*_osl*_c*.json` files under `--results-dir`,
  including subfolders, before running; do not pass a shared parent folder such
  as `$ARTIFACTS_DIR`), `--skip-db-upload`,
  `TPU_ACCELERATOR_TYPE` (required when the manifest has an active perf check
  and local TPU metadata is unavailable), and optional `EVAL_SOFT_FAIL=1`
  (softens exit code `1` only when at least one required accuracy check fails
  with status `FAIL` and no perf check, missing result, missing golden, or
  hardware/configuration error occurred).
- Outputs under `--results-dir`: per-cell serving benchmark files
  (`isl<N>_osl<N>_c<N>.json`), accuracy result files (`results_*.json`),
  `config.json`, `gate_check.md`, and the schema-validated `gate_result.json`
  (`PASS`, `FAIL`, or `ERROR` on unexpected exit, hardware mismatch,
  unreadable chip, or load parameter mismatch). Eval
  manifests live co-located under
  `src/vllm_torchtpu/models/<model>/validation/evals/` (and
  `src/vllm_torchtpu/models/vllm/<model>/validation/evals/` or
  `scripts/vllm/benchmarking/upstream/<family>/validation/evals/`), require at
  least one `required` check, and cap tolerances at `0.03` (accuracy), `0.20`
  (perf), and `0.0` (`json_schema`). Early `--eval` setup, flag-conflict, and
  manifest resolution errors exit `2`. If the manifest itself cannot
  be parsed or has no `required` checks, any stale `gate_result.json` is
  removed, the script exits `2` without writing a file, and external
  runners must treat a missing `gate_result.json` as `ERROR`. Manifest mode
  skips writing legacy per-check Markdown files (`eval_check_<task>.md`,
  `regression_check.md`, and `roofline_check.md`).
