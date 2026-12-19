# Speculative Decoding

Speculative decoding accelerates token generation (reducing median TPOT and end-to-end latency) by proposing `K` draft tokens per step and verifying them in parallel in a single target-model forward pass.

`vllm-torchtpu` supports six speculative decoding methods on Cloud TPU (`tests/entrypoints/llm/test_speculative_decoding.py`):

| Method | `--speculative-config` `"method"` | Requires Draft Checkpoint? | Best For |
| :--- | :--- | :--- | :--- |
| **EAGLE-3** | `"eagle3"` | Yes (`yuhuili/EAGLE3-*`) | High acceptance rates across general chat, coding, and reasoning tasks. |
| **Multi-Token Prediction (MTP)** | `"mtp"` (or `"qwen3_next_mtp"`) | Built into checkpoint (`Qwen3.5`, `DeepSeek-V3/R1`, `GLM-5`) | Models trained with native MTP heads; zero external draft model management. |
| **DFlash** | `"dflash"` | Yes (`z-lab/*-DFlash-*`) | Block-diffusion draft heads proposing up to 16 tokens in a single forward pass (`Qwen3`, `Qwen3.5`). |
| **DSpark** | `"dspark"` | Yes (`deepseek-ai/dspark_*`, `Inferact/Kimi-K3-DSpark`), or built into the checkpoint (`DeepSeek-V4`) | Semi-autoregressive parallel block drafting (DFlash-style non-causal block forward conditioned on target auxiliary hidden states, followed by a sequential Markov head) (`Qwen3`, `DeepSeek-V4`, `Kimi-K3`); optional adaptive verification. |
| **N-Gram** | `"ngram"` | No | Prompts with repetitive structure, code edits, citations, or RAG extraction. |
| **Suffix Decoding** | `"suffix"` | No | Speculating from a suffix tree built over prompt and prior responses. |

---

## 1. EAGLE-3 Speculative Decoding

Pass `--speculative-config` with `"method": "eagle3"`, the EAGLE-3 draft model checkpoint, and `num_speculative_tokens`:

```bash
vllm serve Qwen/Qwen3-32B \
  --tensor-parallel-size 8 \
  --max-model-len 8192 \
  --speculative-config '{
    "method": "eagle3",
    "model": "RedHatAI/Qwen3-32B-speculator.eagle3",
    "num_speculative_tokens": 3
  }'
```

---

## 2. Multi-Token Prediction (MTP)

Checkpoints with built-in Multi-Token Prediction heads (such as `Qwen/Qwen3.5-397B-A17B`, `Qwen/Qwen3.5-35B-A3B-FP8`, and `deepseek-ai/DeepSeek-R1`) require only `"method": "mtp"` and `"num_speculative_tokens"`:

```bash
vllm serve Qwen/Qwen3.5-35B-A3B-FP8 \
  --tensor-parallel-size 4 \
  --enable-expert-parallel \
  --kv-cache-dtype fp8 \
  --speculative-config '{
    "method": "mtp",
    "num_speculative_tokens": 1
  }'
```

### Draft-path programs

Five programs of the draft path, all off on main, are chosen per engine in the
`tpu_draft_path` section of `--additional-config`. Each field is a bool:

| Field | Program | Env key that overrides it |
|---|---|---|
| `decode_carry` | With asynchronous scheduling and `--max-num-seqs 1`, a steady decode step feeds the previous step's corrected device tensors to one compiled program instead of uploading input ids, positions and sequence lengths (`runner/decode_carry.py`). No effect on any other engine. | none |
| `greedy_top_tokens` | Greedy steps (and the draft's tokens) take the vocabulary-parallel argmax instead of the full logits. | `TPU_GREEDY_TOP_TOKENS` |
| `fast_token_substitution` | The runner's steady-decode upload fast paths. | `VLLM_TPU_FAST_TOKEN_SUBSTITUTION` |
| `fused_draft_loop` | An MTP draft's loop steps 1..K-1 run as one compiled program. Never under EP-DP lockstep, nor for a draft that shares the target's KV cache. | `VLLM_TPU_FUSED_DRAFT_LOOP` |
| `quantize_target_lm_head` | After the draft loads and binds the target's LM head, the target computes its logits with a W8A8 FP8 copy of the head; the draft keeps the BF16 head. A quality/speed trade-off. | none |

```bash
--additional-config '{"tpu_draft_path": {"greedy_top_tokens": true, "fused_draft_loop": false}}'
```

- **Unset keys.** A key left out of the section takes the target model's
  serving default, written into the section when the engine config is built,
  so every worker reads the same value. Without a model default it is `false`.
  A key set in the section keeps its value.
- **Env keys.** A set env key (`1` or `0`) overrides its field in every
  process; an unset one follows the section.
- **Qwen3.5 default.** For an MTP draft of `Qwen3.5-397B-A17B` on TPU7x (its
  checkpoint shape, read from the text config, and the chip, read from
  `TPU_ACCELERATOR_TYPE`), the Qwen3.5 config hook sets `greedy_top_tokens`,
  `fast_token_substitution` and `fused_draft_loop` to `true`, and also
  `decode_carry` when the engine runs `--max-num-seqs 1`. Any other model,
  checkpoint or device keeps them `false`, and so does a Qwen3.5 engine with
  more sequences for `decode_carry`. The Qwen3.5 setting
  `additional_config["qwen3_5"]["quantize_target_lm_head"]` sets
  `quantize_target_lm_head` when the section leaves it unset; it is refused at
  engine start off that checkpoint and device, and when the section sets the
  key to the other value.
- **Compile cache.** The section changes compiled programs, so it is part of
  the compile-cache key.
- **Log line.** At runner start an engine with a drafter logs
  `Draft-path options for this engine: DraftPathOptions(...)`.

---

## 3. DFlash & DSpark Speculative Decoding

DFlash and DSpark propose multi-token blocks in a single non-causal draft forward pass conditioned on target auxiliary hidden states (DSpark adds a lightweight sequential Markov head over the block logits) and verify them in a single target pass.

### DFlash

```bash
vllm serve Qwen/Qwen3-8B \
  --tensor-parallel-size 2 \
  --max-model-len 4096 \
  --speculative-config '{
    "method": "dflash",
    "model": "z-lab/Qwen3-8B-DFlash-b16",
    "num_speculative_tokens": 15
  }'
```

### DSpark

```bash
vllm serve Qwen/Qwen3-4B \
  --tensor-parallel-size 1 \
  --max-model-len 2048 \
  --speculative-config '{
    "method": "dspark",
    "model": "deepseek-ai/dspark_qwen3_4b_block7",
    "num_speculative_tokens": 7
  }'
```

`DeepSeek-V4` checkpoints that ship a DSpark draft carry it under `mtp.*`, so no separate model is needed. Start from the `DeepSeek-V4-Pro` `v7x-16` recipe in the [TPU v7x serving recipes](../deployment/v7x_recipes.md), with its environment variables, and add the speculative config:

```bash
vllm serve deepseek-ai/DeepSeek-V4-Pro-DSpark \
  --quantization deepseek_v4_fp8 --kv-cache-dtype fp8_e4m3 \
  --tensor-parallel-size 1 --data-parallel-size 16 --enable-expert-parallel \
  --max-model-len 9216 --max-num-batched-tokens 1024 \
  --no-enable-prefix-caching --async-scheduling \
  --speculative-config '{
    "method": "dspark",
    "num_speculative_tokens": 5
  }'
```

#### Adaptive verification

With `"enable_adaptive_verification": true`, each decode step verifies only the drafts worth their cost. The checkpoint's confidence head scores every draft; a draft's survival probability is the running product of the confidences up to it, and the step verifies the globally most likely drafts, as many as maximize expected tokens per millisecond under a step-cost table the server profiles at startup. Outputs are unchanged: unverified drafts are treated as rejected.

The startup profile times decode-shaped verify steps at several request counts, at both ends of every token bucket they reach. A step's cost depends on its bucket and, when the MoE skips padding rows (`TPU_MOE_SKIP_PADDED_TOKENS=1`), on its real token count as well. Expect little difference at low per-engine concurrency, where a full verify step already fits the smallest bucket.

- Requires a checkpoint with a DSpark confidence head (`DeepSeek-V4` DSpark checkpoints have one; the `Kimi-K3` DSpark draft does not load one). Without it the server logs a warning and verifies every draft.
- Applies to decode-only steps; steps that carry prefill chunks or structured-output requests, or more tokens than the startup profile covers, verify every draft.
- The startup profile runs one context length, `VLLM_ADAPTIVE_VERIFICATION_PROFILE_CONTEXT_LEN` (default 8192, capped by `--max-model-len`). Without tensor parallelism, the server corrects the profile online by timing back-to-back decode steps; with it, the profile stands as measured.
- Not supported with LoRA, pipeline parallelism, prefill context parallelism, or `--enforce-eager`.
- vLLM's acceptance-rate metric counts unverified drafts as rejected; the mean acceptance length stays comparable.

### DFlash and DSpark with decode context parallelism

With `--decode-context-parallel-size` (DCP) above 1, each draft attention layer keeps its KV whole on every rank: the draft attends over the full context with its own (non-causal) mask, as without DCP, and reads its KV through the target's block table.

- Requires `--disable-hybrid-kv-cache-manager`. The draft layer must share the target's single KV cache group, so the server rejects at startup: the hybrid KV cache manager (on by default), models with Mamba or linear-attention layers (for example GDN hybrids such as `Qwen3.5`, which cannot turn the hybrid manager off), and the unified KV block pool.
- The draft layer's KV page must match the target's at `--block-size` (same KV heads per rank and head size). Otherwise the attention layers' page sizes differ and the server rejects at startup, for example a `draft_tensor_parallel_size` 1 draft that holds more KV heads on each rank than the target.
- The draft KV takes more HBM: a draft page holds a whole DCP block (`--block-size` × DCP tokens) on every rank, so the draft KV bytes per rank grow by the DCP factor, and fewer KV blocks fit in the same memory.

---

## 4. Draft-Model-Free Speculative Decoding (`ngram` & `suffix`)

When no separate draft model is available, use `"ngram"` or `"suffix"` matching directly on prompt tokens:

### N-Gram Speculative Decoding

```bash
vllm serve meta-llama/Llama-3.1-8B-Instruct \
  --tensor-parallel-size 2 \
  --speculative-config '{
    "method": "ngram",
    "num_speculative_tokens": 5,
    "prompt_lookup_max": 4
  }'
```

### Suffix Speculative Decoding

```bash
vllm serve meta-llama/Llama-3.1-8B-Instruct \
  --tensor-parallel-size 2 \
  --speculative-config '{
    "method": "suffix",
    "num_speculative_tokens": 5
  }'
```

---

## 5. Grammar-as-a-Drafter (GaaD)

Grammar-as-a-Drafter (GaaD) combines speculative decoding with structured outputs (JSON schemas, regex, or EBNF grammars via `xgrammar`). When a request's grammar uniquely forces the next token sequence, the scheduler plans those grammar-forced tokens directly into the request's speculative draft row alongside model-drafted tokens.

Enable GaaD by passing a `"gaad"` entry in `--additional-config` together with `--speculative-config`. For example:

```bash
vllm serve Qwen/Qwen3.5-35B-A3B-FP8 \
  --tensor-parallel-size 4 \
  --enable-expert-parallel \
  --speculative-config '{
    "method": "mtp",
    "num_speculative_tokens": 7
  }' \
  --additional-config '{
    "gaad": {
      "draft_tokens": 3
    }
  }'
```

- **`"gaad"`**: Enables GaaD. Must be a JSON object (empty `{}` is valid) and requires `--speculative-config`.
- **`"draft_tokens"`** (optional integer in `[1, num_speculative_tokens]`, defaults to `num_speculative_tokens`): Maximum number of slots in each draft row filled by the model drafter. Any remaining slots up to `num_speculative_tokens` can still be filled by grammar-forced tokens, letting a wider row amortize longer forced spans without extra draft-model work.
- **Async scheduling**: Because GaaD plans each draft row on the host from the committed grammar state after the previous step, `vllm-torchtpu` automatically disables unrequested async scheduling when GaaD is enabled. Passing `--async-scheduling` explicitly with GaaD raises an error (`NotImplementedError`); pass `--no-async-scheduling` or omit `--async-scheduling`.
