# RL trainer/sampler logprob parity benchmark

In RL, the sampler (vLLM on TPU) generates tokens and reports their logprobs.
The trainer then recomputes logprobs for the same tokens with its own forward
pass, and policy-gradient losses use the ratio `pi_trainer / pi_sampler`. Any
gap between the two biases training. This benchmark measures how large that
gap is for a given model, dtype and sampling setup, and which part of the
serving path it comes from.

## Logprob sources

All sources score the same token ids.

| source | how | stands for |
|---|---|---|
| `sampler` | `LLM.generate` with `logprobs=0`: logprob of each sampled token, from the decode path | what the rollout reports |
| `prefill` | the same engine again, prompt = prompt + completion, `prompt_logprobs=0`, `max_tokens=1` | the same weights teacher-forced in a prefill: no decode path, different kernels and batch shapes. Sequences longer than `--max-num-batched-tokens` are scored as a chunked prefill |
| `reference_float32` | Hugging Face `transformers` forward of the same checkpoint in FP32, `log_softmax` in FP32 | close to exact math: the yardstick |
| `reference_bfloat16` | the same forward with BF16 weights and activations | a stand-in for a BF16 trainer |

Comparing them in pairs separates the causes:

- `reference_bfloat16 vs sampler`: roughly what a BF16 trainer sees against
  the rollout.
- `reference_float32 vs sampler`: how far the rollout is from exact math.
- `reference_float32 vs reference_bfloat16`: the **BF16 floor**, the error
  that comes from running the model in BF16 at all, on any engine.
- `prefill vs sampler`: decode path vs prefill path inside the same engine.

## Running

The three stages run as separate processes, so the TPU engine and the
reference model never share one. `sample` needs a TPU host; `score` runs on
CPU by default (`--reference-device`).

```bash
OUT=results/qwen3-0.6b-t1
python benchmark_rl_parity.py sample --model Qwen/Qwen3-0.6B --out $OUT \
    --num-prompts 64 --temperature 1.0 --max-tokens 1024
python benchmark_rl_parity.py score --model Qwen/Qwen3-0.6B --out $OUT \
    --reference-dtype float32
python benchmark_rl_parity.py score --model Qwen/Qwen3-0.6B --out $OUT \
    --reference-dtype bfloat16
python benchmark_rl_parity.py report --out $OUT
```

Prompts default to GSM8K test questions through the model's chat template
(`datasets` required); pass `--prompts-file` with `{"prompt": ...}` JSONL rows
to use your own. Outputs: `rollouts.jsonl` (token ids and every source's
logprobs), `meta.json`, `report.json` (all metrics) and `report.md`.

`--temperature` accepts only 0 and 1. vLLM TPU reports raw logprobs, which
equal the logprobs the sampler actually sampled from only without temperature
scaling or top-p/top-k filtering.

## Metrics

Per token, `d = lp_a - lp_b` in nats, for a pair `a vs b`. `exp(d)` is the
ratio of the two probabilities and also the token's importance ratio.

Token level:

- **mean abs d**: the typical gap; absolute value, because signed errors
  cancel in a plain mean. This is the mismatch measure of the TPU RL work in
  [1].
- **mean k3**: `exp(d) - 1 - d`, the k3 estimator of [2]. For pairs against
  `sampler` at T=1 it is an unbiased estimate of the per-token
  KL(sampler || a), since the tokens are samples from the sampler;
  train-inference KL is the quantity tracked in [3]. Greedy decoding does not
  sample, so at T=0 it is only a non-negative distance, not a KL.
- **p99 abs d**, **max abs d**, fraction of tokens with abs d > 0.1 and > 1:
  the tail, where RL importance ratios blow up.
- **mean abs d by entropy**: low- vs high-entropy tokens (reference entropy
  above 1 nat), since mismatch concentrates on uncertain tokens. Also broken
  down by completion position in `report.json`.
- **non-finite**: NaN or infinite logprobs; must be 0.

Sequence level (the "sequence-level importance-sampling ratio" of the
roadmap item):

- **raw ratio** `exp(sum d)`: the sequence importance ratio that
  sequence-level truncated or masked importance sampling corrects for [4].
  Reported as p1/p50/p99 and the fraction of sequences outside [0.8, 1.25].
- **length-normalized ratio** `exp(mean d)`: the GSPO sequence ratio [5].
  Reported as p1/p50/p99 and the fraction of sequences outside GSPO's clip
  range [1 - 3e-4, 1 + 4e-4], that is, sequences GSPO would clip on mismatch
  alone, before any policy update.

Attribution (proposed by this benchmark, not an established metric):

- **Engine error over the BF16 floor** (top of `report.md`): mean abs d of
  `reference_float32 vs sampler` divided by that of
  `reference_float32 vs reference_bfloat16`. About 1x means the engine adds no
  error beyond running the model in BF16; well above 1x points at a kernel or
  precision problem in the serving path.

References:

1. Zhang et al., [Unlocking Stable On-Policy RL on TPU with Bitwise-Zero
   Train-Inference Mismatch](https://developers.googleblog.com/unlocking-stable-on-policy-rl-on-tpu-with-bitwise-zero-traininference-mismatch/),
   Google Developers Blog, 2026.
2. J. Schulman, [Approximating KL Divergence](http://joschu.net/blog/kl-approx.html), 2020.
3. Wasti et al., [No More Train-Inference Mismatch: Bitwise Consistent
   On-Policy Reinforcement Learning with vLLM and TorchTitan](https://vllm.ai/blog/2025-11-10-bitwise-consistent-train-inference),
   vLLM Blog, 2025.
4. Yao et al., [Your Efficient RL Framework Secretly Brings You Off-Policy RL
   Training](https://liyuanlucasliu.github.io/publication/feng-off-2025), 2025.
5. Zheng et al., [Group Sequence Policy Optimization](https://arxiv.org/abs/2507.18071),
   2025 (clip ranges in Section 5.1).

## Example results

TPU v7x, TP=1, BF16, 64 GSM8K prompts, up to 1024 tokens, seed 0. Pair:
`reference_float32 vs sampler`; "BF16 floor" is the same metric for
`reference_float32 vs reference_bfloat16`.

| model | T | mean abs d | p99 abs d | mean k3 | seqs outside GSPO clip | BF16 floor (mean abs d) | over floor |
|---|---|---|---|---|---|---|---|
| Qwen3-0.6B | 1 | 1.61e-2 | 0.146 | 6.2e-4 | 78% | 1.36e-2 | 1.18x |
| Qwen3-0.6B | 0 | 9.7e-3 | 0.086 | 2.9e-4 (not a KL) | 77% | 8.3e-3 | 1.17x |
| Qwen3-1.7B | 1 | 1.39e-2 | 0.187 | 8.8e-4 | 83% | 1.18e-2 | 1.17x |
| Qwen3-30B-A3B | 1 | 1.94e-2 | 0.335 | 2.6e-3 | 95% | 1.93e-2 | 1.01x |

No run had a non-finite logprob. The engine adds at most about 18% over the
BF16 floor on the dense models and none on the MoE, whose larger absolute gap
comes from running it in BF16 at all. Mismatch alone already moves most
sequences outside GSPO's clip range; the BF16 floor does too (55-92%), so a
BF16 trainer would see the same. `prefill vs sampler` is about as large as the
gap to the reference, so the decode and prefill paths of one engine differ as
much as two frameworks do.

## Limitations

- Temperature 0 and 1 only, with no top-p/top-k, until the TPU sampler can
  return processed logprobs.
- The reference is Hugging Face `transformers`, not a specific RL trainer; its
  BF16 numerics on CPU differ from a BF16 trainer on accelerators.
- Single host only; speculative decoding is not covered.
