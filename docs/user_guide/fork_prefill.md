# Shared-Prefix Fork Prefill

Shared-prefix fork prefill is an opt-in fast path for zero-decode (`max_tokens=1`) scoring, classification, and decision-model workloads where many prompts share a long common prefix (for example, evaluating 15–20 rubric or policy questions against the same document).

Instead of re-running the shared prefix per request or writing persistent paged KV-cache and Gated DeltaNet (GDN) state blocks, `PrefixForkScheduler` groups eligible waiting `max_tokens=1` requests by longest common prefix (`>= 256` tokens) and `ForkPrefillRunner` evaluates each shared prefix once in a single compiled step:

- Full-attention layers run a rank-local Mosaic Pallas block-sparse fork-attention kernel (`[lo1, hi1) U [lo2, hi2)`) that attends each branch to its shared prefix plus its own causal suffix with strict sibling isolation.
- Hybrid linear-attention (GDN) layers run a rank-local two-pass state-forking wrapper over `gdn/v3` that evaluates prefixes once into a `(P_MAX + 1)`-slot pool and runs branch suffixes reading directly from their parent prefix slot (writing discarded final states to slot `0`) without copying `B_MAX` state tensors or clobbering siblings.
- Loaded backbone weights are shared directly in place with zero HBM weight duplication; `ForkPrefillRunner` invokes each decoder layer's upstream `forward` inside a `ForkAttentionMetadata` forward context so `PallasAttentionBackendImpl` and `VllmGatedDeltaNetAttention` dispatch fork ops directly.
- Generative (`max_tokens > 1`) and ineligible requests continue through the standard `AsyncScheduler` and paged-attention path unchanged, alternating fairly with fork steps.

## Enabling fork prefill

Enable fork prefill via `--additional-config` with `--no-enable-prefix-caching` (fork steps bypass persistent paged KV caches; while prefix caching is enabled, `PrefixForkScheduler` disables fork steps with a warning and `TPUModelRunner` skips fork initialization, HBM reservation, and precompilation):

```bash
vllm serve Qwen/Qwen3.5-27B \
  --tensor-parallel-size 2 \
  --dtype bfloat16 \
  --max-model-len 8192 \
  --max-num-batched-tokens 8192 \
  --max-num-seqs 32 \
  --no-enable-prefix-caching \
  --logprobs-mode raw_logprobs \
  --additional-config '{"tpu_fork_prefill": true, "fork_coalesce_ms": 10.0}'
```

## Sending requests: `/v1/systemone` and `/v1/completions`

Because `PrefixForkScheduler` runs inside `EngineCore`, both vLLM's structured decision endpoint (`POST /v1/systemone`) and standard OpenAI-compatible endpoints (`POST /v1/completions` and `POST /v1/chat/completions` with `max_tokens: 1`) hit the exact same fork-prefill fast path.

### Option A: `POST /v1/systemone` (structured decision bundles)

Upstream vLLM (`>= 0.34.0`, `vllm/entrypoints/generate/structured_decisions/api_router.py`) serves `POST /v1/systemone` natively. Pass a shared `state` context and a map of typed `questions`. vLLM renders the shared prefix + per-question prompts, submits each question with `max_tokens=1` and targeted `logprob_token_ids`, and returns normalized answer probabilities keyed by question ID:

```bash
curl http://localhost:8000/v1/systemone -H "Content-Type: application/json" -d '{
  "model": "Qwen/Qwen3.5-27B",
  "state": "<shared 4k-token document>",
  "questions": {
    "q1": {"type": "noul", "instructions": "Does the report show YoY growth?"},
    "q2": {"type": "noul", "instructions": "Is margin expansion mentioned?"}
  }
}'
```

### Option B: `POST /v1/completions` or `/v1/chat/completions` (`max_tokens: 1`)

Pass either a batched `"prompt": [p0, ..., pK]` list or concurrent individual HTTP requests whose prompts share a common prefix of at least 256 tokens (optionally passing `logprob_token_ids` for targeted class logprobs):

```bash
curl http://localhost:8000/v1/completions -H "Content-Type: application/json" -d '{
  "model": "Qwen/Qwen3.5-27B",
  "prompt": [
    "<shared 4k-token document>\nQuestion 1: Does the report show YoY growth? Answer Yes or No:",
    "<shared 4k-token document>\nQuestion 2: Is margin expansion mentioned? Answer Yes or No:"
  ],
  "max_tokens": 1,
  "temperature": 0.0,
  "logprobs": 5
}'
```

### Nuances between the two endpoints

| Aspect | `/v1/systemone` | `/v1/completions` / `/v1/chat/completions` |
| :--- | :--- | :--- |
| **Prompt construction & prefix guarantee** | Server renders the shared `state` identically across every question in the bundle, guaranteeing an exact token-ID prefix match. | Caller controls raw prompts/templates; any early character, whitespace, or system-prompt difference breaks longest-common-prefix grouping (`>= 256` identical leading tokens required). |
| **Outputs & logprobs** | Automatically attaches `logprob_token_ids` for each question's answer choices and returns normalized per-question probabilities. | Returns standard OpenAI completion objects and raw logprobs (`logprobs` and/or explicit `logprob_token_ids`); caller computes any downstream normalization. |
| **Coalescing (`fork_coalesce_ms`)** | Sub-questions tokenize and cross IPC over a few milliseconds, so `fork_coalesce_ms` of `4.0`–`15.0` is recommended to group the full bundle into one fork step. | Same IPC stagger applies to batched `"prompt": [...]` lists and staggered concurrent HTTP calls (`fork_coalesce_ms` `4.0`–`15.0` coalesces them; keep `0.0` if minimizing isolated single-request latency). |
| **Eligibility** | All generated sub-requests are `max_tokens=1` and enter the fork path automatically (provided no unsupported feature like `prompt_logprobs` or multimodal inputs is requested). | Only `max_tokens=1` requests without `prompt_logprobs`, `prompt_embeds`, multimodal features, LoRA, structured outputs, or pooling enter the fork path; all other requests run on the standard generative path. |

## Tuning `fork_coalesce_ms` and multi-replica scaling

| `fork_coalesce_ms` | Behavior |
| :--- | :--- |
| `0.0` (default) | Zero wait: groups only requests already in the waiting queue on the same scheduler tick. Adds zero latency to isolated single requests. |
| `4.0`–`15.0` | Opt-in sliding idle-tail window (hard-capped at `max(fork_coalesce_ms * 25, 100)` ms) that coalesces staggered HTTP bursts, `/v1/systemone` question bundles, and batched `/v1/completions` `"prompt": [p0, ..., pK]` lists into one fork step. |

The coalescing window is automatically bypassed whenever a generative (`max_tokens > 1`) request is waiting or an earlier fork step is still in flight. Setting `fork_coalesce_ms > 0` while `tpu_fork_prefill` is `false` fails at startup.

Fork prefill supports native `--tensor-parallel-size` and dense `--data-parallel-size` (without EP lockstep) on single-host TPU slices (`nnodes=1`). When running `--data-parallel-size > 1`, route sibling requests sharing a prefix to the same replica (for example, via a prefix-sticky proxy over independent replicas) so vLLM's round-robin DP load balancer does not scatter siblings across ranks.

## Eligibility, supported architectures, and limitations

Requests enter the fork fast path only when `max_tokens == 1`, `num_computed_tokens == 0`, `resumable == False`, prompt length fits in the fork bucket ladder, and none of `prompt_logprobs`, `prompt_embeds`, multimodal features, LoRA, structured outputs, or pooling params are set. All other requests fall through to `AsyncScheduler`. While a generative request is active in `running` (or on alternating generative turns), `AsyncScheduler.schedule()` may also admit waiting eligible requests on the standard paged KV path with KV blocks, so operators serving mixed generative + fork workloads should size the KV-cache pool accordingly.

The initial architecture allowlist covers five live-TPU-validated architectures:

- Hybrid GDN + full attention: `Qwen3_5ForConditionalGeneration` (BF16)
- Dense full-attention causal: `Qwen3ForCausalLM`, `Qwen2ForCausalLM`, `LlamaForCausalLM`
- Sparse MoE: `Qwen3MoeForCausalLM`

Unsupported configurations fail fast at startup or model-bind time rather than falling back silently: multi-host (`nnodes > 1`), `PP > 1`, `PCP/DCP > 1`, EP/DP lockstep, sequence-parallel MoE, `aux_output_config` / routed-experts capture, LoRA, speculative decoding, KV transfer connectors, KV offloading (`--kv-offloading-size`), FP8 KV cache (`--kv-cache-dtype fp8`), pooling models, `--no-async-scheduling`, non-FCFS scheduling policies (`--scheduling-policy priority`), `tpu_dense_sequence_parallel`, `TPU_ATTN_MOE_OVERLAP`, `TPU_MOE_SEQUENCE_PARALLEL`, `TPU_MOE_SKIP_PADDED_TOKENS`, conflicting `scheduler_cls`, MXFP4 MoE, sliding-window attention, logit soft-capping, attention sinks, KV sharing, non-causal masks, and `dual_chunk_attention_config`. See the [Environment Variables Reference](../reference/env_vars.md#fork-prefill) for flag validation details.

## Cost and performance

- **Off by default (`tpu_fork_prefill=false`):** Nothing is compiled, reserved, or changed in scheduling or execution.
- **Startup and HBM reserve:** Derives static 512-aligned fork buckets directly from `compilation_config.compile_sizes` capped at `min(max_model_len, max_num_batched_tokens, 20480)` (on TPU, `TpuPlatform` always populates `compile_sizes`; add custom buckets such as `18432` via `compile_sizes` or `TPU_TOKEN_BUCKET_EXTRA`; raises `ValueError` at startup if `min(max_model_len, max_num_batched_tokens) < 512` or if `compile_sizes` has no 512-multiple in range). `HbmReserves.fork_prefill` is sized from model layer count, hidden dimension, TP degree, bound GDN `(P_MAX + 1)` state scratch, and active buckets (retaining peak single-step scratch under `--enforce-eager`).
- **Scaling behavior:** Shared prefixes execute once per packed fork step rather than once per request, so prefill latency savings grow with shared prefix length and branch fan-out while standalone generative decode (`max_tokens > 1`) stays on the standard paged path.
- **Benchmarking and verification:** Measure Fork OFF against Fork ON on identical hardware with the profiler disabled, `--no-enable-prefix-caching`, and `VLLM_XLA_CHECK_RECOMPILATION=1` to confirm zero post-startup recompilations. Set `fork_coalesce_ms` (for example, `10.0`) when concurrent requests arrive staggered over IPC so siblings coalesce into a single packed fork step.
