# RL Logprob Parity Harness

Measures how far the RL **sampler** (`vllm-torchtpu`) and **trainer**
(`torchtitan`, `maxtext`, or future trainer backends) disagree on the
log-probabilities and residual streams of the same tokens. Both sides score a
fixed dataset of token-id trajectories, teacher-forced; the harness reports
per-token, per-sequence, routing, and per-layer hidden-state metrics and builds
a run-agnostic interactive HTML report.

```text
dataset.jsonl ─► sampler (vllm-torchtpu) ──► sampler_<mode>.npz ─────────┐
              └─► trainer (torchtitan/maxtext) ─► trainer_teacher_forced.npz ─┼─► analysis ─► metrics.json ─► ui/report.html
```

Each scoring stage runs in its own process (and may use its own Python
environment), so vLLM and the trainer never share the TPU or a dependency set.

## Package layout

```text
tools/rl/parity/
├── cli.py / __main__.py        # Unified CLI: `python -m tools.rl.parity <cmd>`
├── run.py                      # End-to-end stage runner
├── core/
│   ├── schema.py               # Dataset, ScoreFile, HiddenFile dataclasses & IO
│   ├── config.py               # Recipe loading, --set overrides, manifest
│   └── store.py                # Local & gs:// run/reference store (RL_PARITY_STORE)
├── datasets/
│   ├── registry.yaml           # Canonical prompt suites & frozen dataset registry
│   ├── registry.py             # Name/URI resolution & SHA-256 verification
│   ├── suites/                 # Checked-in prompt suites (e.g. aime_hmmt_3turn_v1.jsonl)
│   ├── builder.py              # On-policy multi-turn trajectory sampler
│   └── atif.py                 # ATIF multi-turn rollout converter
├── sampler/
│   ├── score.py                # vLLM-TorchTPU scorer (prefill, decode, replay)
│   └── hidden_capture.py       # Worker extension for residual-stream capture
├── trainers/
│   ├── torchtitan/score.py     # TorchTitan TPU teacher-forced scorer + hidden hooks
│   └── maxtext/score.py        # MaxText JAX teacher-forced scorer
├── analysis/
│   ├── metrics.py              # Single source of truth for all metric definitions
│   └── compare.py              # Run comparison & regression gate evaluation
├── ui/
│   ├── build.py                # Static HTML report bundler
│   └── assets/                 # index.html, styles.css, app.js
└── recipes/
    ├── sampler/
    └── trainer/
```

## Canonical datasets & prompt suites

Checked-in prompt suites live under `datasets/suites/` and are indexed in
`datasets/registry.yaml` with pinned SHA-256 hashes so everyone can reference
the exact same prompts:

```bash
# List available prompt suites, registered datasets, and stored runs
python -m tools.rl.parity list [--store gs://<bucket>/rl_parity]

# Generate an on-policy 3-turn self-correction dataset from the canonical suite
python -m tools.rl.parity dataset \
  --prompts aime_hmmt_3turn_v1 \
  --recipe tools/rl/parity/recipes/sampler/qwen3_5_35b_bf16.yaml \
  --out dataset.jsonl

# Or convert recorded multi-turn ATIF rollouts directly (no retokenization)
python -m tools.rl.parity atif \
  --store /path/to/atif_store --num 32 --max-tokens 61440 \
  --max-policy-version 0 --tokenizer Qwen/Qwen3.5-35B-A3B --out dataset.jsonl
```

Teams can overlay private/shared frozen datasets via `RL_PARITY_REGISTRY=/path/to/registry.yaml`
or `--registry`, referencing `${RL_PARITY_STORE}/datasets/...`, `gs://...`, or `https://...`
without committing internal bucket paths to git.

## Run & compare

```bash
# Score trainer once (reference), then compare any number of sampler recipes against it
python -m tools.rl.parity run \
  --stages trainer \
  --trainer tools/rl/parity/recipes/trainer/qwen3_5_35b_torchtitan_bf16.yaml \
  --dataset dataset.jsonl --out runs/trainer_ref \
  --trainer-python /opt/torchtitan-venv/bin/python

python -m tools.rl.parity run \
  --stages sampler,compare,report \
  --sampler tools/rl/parity/recipes/sampler/qwen3_5_35b_fp8_routed.yaml \
  --reference runs/trainer_ref \
  --dataset dataset.jsonl --out runs/fp8_routed \
  --top-k 20 --control runs/bf16 --gate "prefill.output.abs_p999<=2x"
```

Key flags:
- `--set side.dotted.key=value`: overrides any recipe field (parsed as YAML),
  e.g. `--set sampler.scoring.modes=[prefill,decode,replay]` or
  `--set sampler.env.FUSED_MOE_DECODE_KERNEL=1`.
- `--reference <dir>`: reuses trainer scores (and hidden states if present).
- `--top-k K`: also computes top-k renormalized distributions (`<mode>_top<K>`).
- `--control <dir>` + `--gate mode.section.metric<=value[x]`: CI regression gates.

## Shared run store (local or GCS)

Runs and `.npz` artifacts are never checked into git. Use `RunStore`
(`--store /path/to/store` or `RL_PARITY_STORE=gs://<bucket>/rl_parity`) to
share datasets, trainer references, and sampler runs keyed by `dataset_sha256`:

```text
<store>/
├── datasets/<dataset_sha256>/dataset.jsonl
├── references/<dataset_sha256>/<ref_id>/
└── runs/<dataset_sha256>/<run_id>/
```

Build a multi-run comparison report from local run dirs or directly from a store:

```bash
python -m tools.rl.parity report --dataset dataset.jsonl \
  --run runs/bf16 --run runs/fp8_routed --run runs/fp8_full --out report.html

# Or pull every run for a dataset from a shared store:
python -m tools.rl.parity report --dataset dataset.jsonl \
  --store "$RL_PARITY_STORE" --all-runs --out report.html
```

Reports over 8 MiB write a sidecar `<out>.bin` next to the HTML; serve the
directory over HTTP (`python -m http.server`) to open them.

## Metrics

All metrics are documented and implemented in `analysis/metrics.py` (`METRIC_DEFINITIONS`):
- **Per-token** (`delta = logp_sampler - logp_trainer`): `abs_mean`, `abs_p50`,
  `abs_p99`, `abs_p999`, `mean_signed`, `top1_flip_rate`, `topk_overlap`,
  entropy & relative-position buckets.
- **Sequence-level (seq-mask-TIS)**: `g = exp(mean(logp_trainer - logp_sampler))`
  over OUTPUT tokens; `is_oob_ratio` outside `[0.999, 1.002]`.
- **MoE routing**: per-layer exact expert-set agreement and overlap.
- **Hidden states**: per-layer and per-sublayer residual-stream relative L2,
  cosine similarity, and increment relative L2 (`delta_rel_l2_median`).

## Recipes

| Side / Backend | Key fields |
|---|---|
| `sampler` (`vllm_torchtpu`) | `weights.path`, `engine_args`, `env`, `scoring` (`modes`, `top_k` ≤ 20, `routed_experts`, `batch_size`, `decode_batch_size`, `hidden_states`) |
| `trainers/torchtitan` | `weights.path` (local HF dir), `module`, `config`, `overrides`, `nproc_per_node`, `scoring` (`top_k`, `logits_dtype`, `logits_chunk`, `routed_experts`, `hidden_states`) |
| `trainers/maxtext` | `weights.path` (MaxText ckpt), `config`, `overrides`, `row_length`, `rows_per_step`, `env`, `scoring` (`top_k`, `logits_chunk`, `routed_experts`) |

FP8 sampler recipes quantize on load from the bf16 checkpoint via
`QUANTIZE_ON_LOAD_PREFIXES`:
- `experts` — FP8 routed experts only (shared expert + attention stay bf16)
- `experts,shared_expert` — FP8 MoE (routed + shared)
- `self_attn,in_proj_qkvz,out_proj,experts,shared_expert` — full FP8

## Unit tests

```bash
pytest --noconftest tests/tools/rl/parity -p no:cacheprovider
```
