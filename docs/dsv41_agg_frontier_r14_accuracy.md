# DeepSeek-V4.1-Flash agg frontier (r14): GSM8K accuracy validation

This page records the accuracy validation of the r14 aggregated (agg) frontier
configurations on TPU v7x (4 chips, DP8 / EP8). The code is this branch's
`src/` (Forge r14, `2eec3ff9`), the same code that produced the frontier
points in [dsv41_agg_frontier_r14_reproduce.md](dsv41_agg_frontier_r14_reproduce.md).
It does not include the later DSpark padding fix (#3397).

## Summary

All evaluated configurations pass the InferenceX GSM8K gate (strict-match and
flexible-extract both >= 0.90) with about 7 points of margin. Both eval groups
pass, so every point on the r14 agg frontier is covered.

| Group | Frontier points covered | Gate eval (highest concurrency) | strict-match | flexible-extract | Verdict |
|---|---|---|---|---|---|
| A (`TPU_DEEPSEEK_V41_ENGRAM_HBM=first`) | c40, c48, c56, c64, c96, c128, c192, c256 | c256, chunk 384 | 0.9727 | 0.9719 | PASS |
| B (`TPU_DEEPSEEK_V41_ENGRAM_HBM=all`) | c16, c32 | c32, chunk 1024 | 0.9712 | 0.9689 | PASS |

## Which points need an eval

InferenceX (`infx/evals/EVALS.md`) runs agentic GSM8K as a separate eval-only
job at the highest concurrency of each group that shares model, runner,
framework, precision, spec decoding, image and **engine environment**. CLI
arguments, TP/EP and concurrency do not split groups.

Across the frontier serving configurations the only engine environment
variable that differs is `TPU_DEEPSEEK_V41_ENGRAM_HBM` (`first` vs `all`).
Chunk size (`--max-num-batched-tokens`), KV cache size and max-num-seqs are CLI
arguments. That gives two groups, A and B, as in the table above.

## Method

The eval is InferenceX's own GSM8K path, run against a server started with the
exact frontier serving settings of each point, following the same flow as
`scripts/vllm/benchmark/inferencex/agentx_eval_client.sh` on `main`:

- InferenceX at `d2b7229c9238571453f8109a6060e0055ae6388b`:
  `benchmarks/multi_node/srt_eval.sh` (`python -m infx.bench eval`), task
  `infx/evals/gsm8k.yaml`, scored by `infx.evals.validate_scores`.
- lm-evaluation-harness pinned to InferenceX's commit
  `b315ef3b05176acc9732bb7fdec116abe1ecc476` (installation verified), with
  InferenceX's `lm_eval_sitecustomize.py` patch.
- `local-chat-completions` with the chat template, 5-shot, temperature 0,
  `max_tokens=16384`. No `enable_thinking` override, so DSv4.1 runs in thinking
  mode.
- Model prefix `dsv41flash`. `thresholds.yaml` has no entry for it, so the
  default GSM8K floor 0.90 applies to both metrics.
- Full test split (1319 questions), `num_concurrent` equal to the point's
  concurrency.
- **Real rejection sampling for speculative decoding.** Perf runs use the
  InferenceX-required synthetic acceptance (golden AL 3.51). Evals must use real
  rejection sampling, otherwise generated text is not the target model's output.
- Default runs omit `--reasoning-parser`, so thinking text and the final answer
  both land in `content` (strict-match takes the last `#### N`). We also
  validated `--reasoning-parser deepseek_v41` on the Group A gate point, which
  separates thinking out of `content` cleanly (0 `<think>` tags in `content`, 0
  strict-invalid answers) and matches DSv4.1's spaced tool-call tokens.

## Results

| Config | Group | Concurrency | strict-match | flexible-extract | strict invalid | null responses | Verdict |
|---|---|---|---|---|---|---|---|
| chunk 384, KV 28G | A (gate) | 256 | 0.9727 ± 0.0045 | 0.9719 ± 0.0045 | 4 | 0 | PASS |
| chunk 384, KV 28G, `--reasoning-parser deepseek_v41` | A (gate) | 256 | 0.9719 ± 0.0045 | 0.9712 ± 0.0046 | 0 | 0 | PASS |
| chunk 256, KV 28G | A | 192 | 0.9719 ± 0.0045 | 0.9712 ± 0.0046 | 1 | 0 | PASS |
| chunk 128, KV 26G | A | 96 | 0.9727 ± 0.0045 | 0.9719 ± 0.0045 | 1 | 0 | PASS |
| chunk 1024, KV 12G | B (gate) | 32 | 0.9712 ± 0.0046 | 0.9689 ± 0.0048 | 7 | 0 | PASS |

All runs: 1319/1319 questions scored. Without a reasoning parser, 1311 to 1318
responses closed the thinking block normally; with `--reasoning-parser
deepseek_v41`, 0 `<think>` tags leaked into `content` and 0 responses were
strict-invalid.

Notes:

- Scores are nearly identical across chunk sizes 128 / 256 / 384, concurrency
  96 to 256, and Engram placement (`first` vs `all`). This matches temperature-0
  decoding on the same code and indicates no chunking- or batching-dependent
  numerical issue.
- The scores are in line with other DSv4.1 / DSv4 InferenceX entries (about
  0.97 strict-match).

## Scope

- GSM8K is the only accuracy gate InferenceX applies to DSv4.1-Flash AgentX
  rows. There is no vendor or long-context suite for this model.
- GSM8K prompts are short. Long-context behaviour on AgentX traces is not
  measured by this gate.
- Accuracy and perf are independent: these evals do not change any frontier perf
  number.
