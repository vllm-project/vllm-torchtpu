# Speculative Decoding

Speculative decoding accelerates token generation (reducing median TPOT and end-to-end latency) by proposing `K` draft tokens per step and verifying them in parallel in a single target-model forward pass.

`vllm-torchtpu` supports seven speculative decoding methods on Cloud TPU (`tests/entrypoints/llm/test_speculative_decoding.py`):

| Method | `--speculative-config` `"method"` | Requires Draft Checkpoint? | Best For |
| :--- | :--- | :--- | :--- |
| **EAGLE-3** | `"eagle3"` | Yes (`yuhuili/EAGLE3-*`) | High acceptance rates across general chat, coding, and reasoning tasks. |
| **Multi-Token Prediction (MTP)** | `"mtp"` (or `"qwen3_next_mtp"`) | Built into checkpoint (`Qwen3.5`, `Qwen4Exp`, `DeepSeek-V3/R1`, `GLM-5`) | Models trained with native MTP heads; zero external draft model management. |
| **DFlash** | `"dflash"` | Yes (`z-lab/*-DFlash-*`) | Block-diffusion draft heads proposing up to 16 tokens in a single forward pass (`Qwen3`, `Qwen3.5`). |
| **DSpark** | `"dspark"` | Yes (`deepseek-ai/dspark_*`, `Inferact/Kimi-K3-DSpark`), or built into the checkpoint (`DeepSeek-V4`) | Semi-autoregressive parallel block drafting (DFlash-style non-causal block forward conditioned on target auxiliary hidden states, followed by a sequential Markov head) (`Qwen3`, `DeepSeek-V4`, `Kimi-K3`); optional adaptive verification. |
| **N-Gram** | `"ngram"` | No | Prompts with repetitive structure, code edits, citations, or RAG extraction. |
| **Suffix Decoding** | `"suffix"` | No | Speculating from a suffix tree built over prompt and prior responses. |
| **Grammar-as-a-Drafter (GaaD)** | `"gaad"` | No | Standalone deterministic drafting from structured-output grammars (`xgrammar`) without a model or lookup drafter; requires `--additional-config '{"gaad": {}}'`. |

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

Checkpoints with built-in Multi-Token Prediction heads (such as `Qwen/Qwen3.5-397B-A17B`, `Qwen/Qwen3.5-35B-A3B-FP8`, `Qwen/Qwen3.8-Flash-Next-FP8` (`Qwen4Exp`), and `deepseek-ai/DeepSeek-R1`) require only `"method": "mtp"` and `"num_speculative_tokens"`:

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

For `Qwen4Exp` (`Qwen/Qwen3.8-Flash-Next-FP8`), MTP is opt-in with these current limits:

- Adding the MTP QSA attention caches triggers vLLM's hybrid KV group-size padding at `K=3`, reducing usable KV cache capacity by ~35% compared to `K=0` until cost-based hybrid KV grouping lands.
- Multi-request QSA verify selects blocks per token and scales roughly linearly with `1 + K` at long context until grouped QSA verify lands.
- Only single-layer `Qwen4ExpMTP` heads from the target checkpoint are admitted; `Qwen4-MoE` drafts, `--enable-hc-sp` at `TP > 1`, data parallelism, KV transfer, and mismatched draft TP or quantization are rejected at startup.

### Draft tokens under tensor parallelism

Each EAGLE-3 or MTP draft token is the argmax of the draft's logits. When the draft's LM head is sharded over the tensor-parallel group, every rank takes the `(max, id)` pair of its vocabulary shard and the draft step all-gathers `[n, 2 * TP]` values instead of the `[n, vocab]` logits, picking the same tokens (ties to the lowest id). This is on by default, with no setting, in the per-step draft loop and the fused MTP loop (`VLLM_TPU_FUSED_DRAFT_LOOP=1`), with or without expert-parallel data parallelism, for drafts whose `compute_logits` passes straight through such an LM head with exactly the logits' vocabulary, such as the `Qwen3.5` and `Qwen3-Next` MTP drafts. At load, the server logs which path the draft takes (`Draft tokens: ...`).

Drafts that keep the full logits include:

- EAGLE-3 drafts, whose `compute_logits` checks or remaps the logits.
- DeepSeek-style MTP drafts (`DeepSeek-V3/R1`), whose `compute_logits` applies the MTP layer's `shared_head` norm before the LM head.
- Replicated drafts (`"draft_tensor_parallel_size": 1`), whose LM head is not sharded.
- Drafts with a LoRA logits processor, or an LM head that is sharded over another group (`TPU_DP_VOCAB_PARALLEL`) or holds added vocabulary or a vocabulary other than the logits'.

The TPU runner does not read vLLM's `use_local_argmax_reduction` speculative-config field: the drafts above take the path described here whether it is set or not.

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

#### Probabilistic drafting

DSpark drafts greedily by default. With `"draft_sample_method": "probabilistic"`, each Markov step of a sampled request draws its draft token at the request's temperature, and the drafter keeps the distribution q it drew from. Verification then accepts a draft with probability min(1, p / q) and resamples a rejected one from max(0, p - q), where p is the target distribution. Requests at temperature 0 still draft and verify greedily. Top-k and top-p apply to the target, not to the draft, so q is the exact proposal.

This command was run on one TPU v7x 2x2x1 host, where it reserved 12.46 GiB per rank (see [HBM reserve](#hbm-reserve)):

```bash
vllm serve Qwen/Qwen3-4B \
  --tensor-parallel-size 2 \
  --max-model-len 10240 \
  --max-num-seqs 512 \
  --max-num-batched-tokens 8192 \
  --gpu-memory-utilization 0.85 \
  --async-scheduling \
  --speculative-config '{
    "method": "dspark",
    "model": "deepseek-ai/dspark_qwen3_4b_block7",
    "num_speculative_tokens": 7,
    "draft_tensor_parallel_size": 2,
    "draft_sample_method": "probabilistic"
  }'
```

Limits:

- It needs a full-vocab drafter. A drafter whose `draft_vocab_size` differs from the target's vocabulary drafts greedily, and the server logs a warning.
- Under tensor parallelism, the drafter must be sharded like the target (`draft_tensor_parallel_size` equal to `--tensor-parallel-size`). A replicated drafter (`"draft_tensor_parallel_size": 1`) drafts greedily, and the server logs a warning.
- Adaptive verification turns off, with a warning: the confidence head scores only greedy drafts.
- A draft chunk with more rows than the HBM reserve counted drafts greedily, and the server warns once. This happens when the KV-cache setup raises the per-step request caps after the reserve was sized. Those drafts still verify exactly, with lower acceptance.

##### HBM reserve

The startup memory profile never drafts, so the server sets HBM aside for probabilistic drafting before it sizes the KV cache, and logs it as `draft_probs_hbm_reserve_gb` in the `Memory statistics` line. With vocabulary V, K = `num_speculative_tokens`, R = `--max-num-seqs` (raised to 8 if lower), B the query block (K tokens for a dense checkpoint, K + 1 for a speculators-format one), `rows` the largest draft bucket's tokens divided by B, and L the longest verify chunk's padded logits length, the reserve holds:

| Term | Shape | dtype |
|---|---|---|
| q buffer, kept from precompile on | `[R + rows, K, V]` | float32 |
| one draft chunk's q, before it is written to the buffer | `[rows, K, V]` | float32 |
| one draft chunk's uniform noise | `[K, rows, V]` | float32 |
| the q one verify chunk gathers | `[L, V]` | float32 |
| one draft chunk's draft logits, held until sampling ends | `[rows * B, V]` | model dtype |

For the command above (`Qwen/Qwen3-4B` with `deepseek-ai/dspark_qwen3_4b_block7`, a dense checkpoint: V = 151,936, K = B = 7, R = 512, bfloat16), assuming the default token buckets (powers of two from 16 up to `--max-num-batched-tokens`) and that every chunk holds up to 512 requests at `--max-model-len 10240`:

- A full chunk drafts 512 × 7 = 3,584 tokens, which pads to the 4,096-token bucket, so rows = 4,096 // 7 = 585.
- The longest verify chunk samples 512 × (K + 1) = 4,096 positions, so L = 4,096.

| Term | Rows × V × bytes | GiB |
|---|---|---|
| q buffer | 7 × (512 + 585) = 7,679 × 151,936 × 4 | 4.35 |
| one chunk's q | 7 × 585 = 4,095 × 151,936 × 4 | 2.32 |
| noise | 4,095 × 151,936 × 4 | 2.32 |
| gathered q | 4,096 × 151,936 × 4 | 2.32 |
| draft logits | 585 × 7 = 4,095 × 151,936 × 2 | 1.16 |
| **Total** | | **12.46** |

Every term grows with `--max-num-seqs`. If the reserve does not fit, lower `--max-num-seqs` or draft greedily.

#### Host KV offload without the drafter's K/V (`skip_draft_kv`)

With the Raiden host KV offload connector (`TPURaidenOffloadingConnector`), `"skip_draft_kv": true` in `kv_connector_extra_config` keeps the drafter's K/V arrays out of the host store. The host pool then holds more blocks for the same `cpu_bytes_to_use`, because each host block no longer carries the drafter's pages.

```bash
--kv-transfer-config '{
  "kv_connector": "TPURaidenOffloadingConnector",
  "kv_connector_module_path": "vllm_torchtpu.offload.raiden_connector",
  "kv_role": "kv_both",
  "kv_connector_extra_config": {"cpu_bytes_to_use": 549755813888, "skip_draft_kv": true}
}'
```

- The cost is draft acceptance on requests that load a prefix from host. A host load fills the newest blocks of the prefix, so the drafter's sliding window holds stale K/V until it moves past them. The target's output does not change.
- Only the drafter's sliding-window layers are skipped: the K/V layers whose spec has `is_draft` set (the runner sets it on every drafter layer) and a `sliding_window`.
- Requires `--speculative-config`, `--disable-hybrid-kv-cache-manager` (one KV cache group), and drafter arrays that share no storage with the target's. Otherwise the server raises at startup.
- Engines with and without the option use different store namespaces, so they never share host blocks.
- Off by default.

### DFlash and DSpark with decode context parallelism

With `--decode-context-parallel-size` (DCP) above 1, each draft attention layer keeps its KV whole on every rank: the draft attends over the full context with its own (non-causal) mask, as without DCP, and reads its KV through the target's block table.

- Requires `--disable-hybrid-kv-cache-manager`. The draft layer must share the target's single KV cache group, so the server rejects at startup: the hybrid KV cache manager (on by default), models with Mamba or linear-attention layers (for example GDN hybrids such as `Qwen3.5`, which cannot turn the hybrid manager off), and the unified KV block pool.
- The draft layer's KV page must match the target's at `--block-size` (same KV heads per rank and head size). Otherwise the attention layers' page sizes differ and the server rejects at startup, for example a `draft_tensor_parallel_size` 1 draft that holds more KV heads on each rank than the target.
- The draft KV takes more HBM: a draft page holds a whole DCP block (`--block-size` × DCP tokens) on every rank, so the draft KV bytes per rank grow by the DCP factor, and fewer KV blocks fit in the same memory.
- A draft model may instead keep a layer's KV DCP-sharded like the target's and supply the attention of that layer itself (`DraftDcpAttentionProvider` in `vllm_torchtpu/layers/adapter/draft_dcp_attention.py`). Its page is then `--block-size` tokens of every KV head of the DCP group (`max(1, DCP / kv_head_replicas)` KV heads, where `kv_head_replicas` is the tensor-parallel ranks per draft KV head) on each rank, instead of a whole DCP block (`--block-size` × DCP tokens) of the rank's own KV heads.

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

Grammar-as-a-Drafter (GaaD) accelerates structured outputs (JSON schemas, regex, or EBNF grammars via `xgrammar`) by letting the grammar act as a drafter. When a request's grammar uniquely forces the next token sequence, the scheduler plans those grammar-forced tokens directly into the request's speculative draft row—either paired with another drafter (`"mtp"`, `"eagle3"`, `"dflash"`, `"dspark"`, `"ngram"`, `"suffix"`) or standalone with `"method": "gaad"`.

### Combined with a Drafter

Enable GaaD alongside a drafter by passing a `"gaad"` entry in `--additional-config` together with `--speculative-config`. For example:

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

### Standalone (`"method": "gaad"`)

When no neural or lookup drafter is configured, set `"method": "gaad"` in `--speculative-config` together with `--additional-config '{"gaad": {}}'` so the scheduler fills up to `num_speculative_tokens` slots from the grammar alone. For example:

```bash
vllm serve Qwen/Qwen3-8B \
  --tensor-parallel-size 2 \
  --speculative-config '{
    "method": "gaad",
    "num_speculative_tokens": 7
  }' \
  --additional-config '{"gaad": {}}'
```

- **`"gaad"`**: Enables GaaD. Must be a JSON object (empty `{}` is valid) and requires `--speculative-config`. Standalone `"method": "gaad"` also requires `--additional-config '{"gaad": {}}'`; omitting it raises a validation error.
- **`"draft_tokens"`** (optional integer in `[1, num_speculative_tokens]`, defaults to `num_speculative_tokens`): Maximum number of slots in each draft row filled by the model drafter. Any remaining slots up to `num_speculative_tokens` can still be filled by grammar-forced tokens, letting a wider row amortize longer forced spans without extra draft-model work. Standalone `"method": "gaad"` has no model drafter, so the grammar can fill up to `num_speculative_tokens` slots.
- **Async scheduling**: Because GaaD plans each draft row on the host from the committed grammar state after the previous step, `vllm-torchtpu` automatically disables unrequested async scheduling when GaaD is enabled. Passing `--async-scheduling` explicitly with GaaD raises an error (`NotImplementedError`); pass `--no-async-scheduling` or omit `--async-scheduling`.
