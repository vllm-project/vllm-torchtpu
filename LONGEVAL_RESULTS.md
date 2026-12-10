# Accuracy and reasoning tokens: fp4 (per-token) vs fp8 KV cache

fp4 (per-token) below is the FP4 KV cache with one scale per token and KV head, `--kv-cache-dtype fp4_per_token_head` (it was named `nvfp4` at the commit measured).

PR commit `69ee73cd0`, batched RPA (`--attention-backend CUSTOM`); fp8 also uses `VLLM_KV_CACHE_LAYOUT=HND` so both share the SEQ_ALONG_LANE layout. One v7x 2x2x1 host per run. Better value in **bold**.

## Summary (finished pairs)

**Disclaimer: the AIME 2026 (32K budget) results are capped by the 32,768-token generation limit. Requests that hit it (out of 240 per job: 8 runs × 30 problems):**

| Model | fp4 (per-token) | fp8 |
|---|---|---|
| Qwen3-30B-A3B | 41 / 240 | 20 / 240 |
| Qwen3.5-122B-A10B | 42 / 240 | 36 / 240 |
| Qwen3.5-397B-A17B-FP8 | 25 / 240 | 22 / 240 |

**Almost all were cut off mid-thinking, so they count as 32K reasoning tokens and score as wrong, which understates reasoning length and may distort accuracy. AIME is being rerun with each model's native context (40,448 generated tokens for Qwen3-30B-A3B, 261,632 for Qwen3.5); those results will appear as "AIME 2026 (native context)".**

## Final Data Table

| Model | Benchmark | Accuracy fp4 (per-token) | Accuracy fp8 | Reasoning tok/req fp4 (per-token) | Reasoning tok/req fp8 | Hit max tokens fp4 (per-token) | Hit max tokens fp8 |
|---|---|---|---|---|---|---|---|
| Qwen3-30B-A3B | AIME 2026 (32K budget) | 60.0% | **70.8%** | 17,872 | **14,304** | 41 / 240 | **20** / 240 |
| Qwen3-30B-A3B | AIME 2026 (native context) | 60.4% | **72.1%** | 18,680 | **14,858** | 28 / 240 | **10** / 240 |
| Qwen3-30B-A3B | LongBench v2 | 27.0% | **39.2%** | **3,795** | 4,012 | 215 / 503 | **32** / 503 |
| Qwen3-30B-A3B | RULER NIAH | 55.1% | **94.4%** | ~0 (thinking off) | ~0 (thinking off) | 8709 / 20000 | **408** / 20000 |
| Qwen3.5-122B-A10B | AIME 2026 (32K budget) | 82.1% | **85.0%** | 20,851 | **20,003** | 42 / 240 | **36** / 240 |
| Qwen3.5-122B-A10B | LongBench v2 | 57.1% | **60.2%** | 5,997 | **5,977** | 26 / 503 | **23** / 503 |
| Qwen3.5-122B-A10B | RULER NIAH | 100.0% | 100.0% | ~0 (thinking off) | ~0 (thinking off) | 0 / 1000 | 0 / 1000 |
| Qwen3.5-397B-A17B-FP8 | AIME 2026 (32K budget) | 86.7% | **89.6%** | 18,845 | **18,134** | 25 / 240 | **22** / 240 |
| Qwen3.5-397B-A17B-FP8 | LongBench v2 | **61.8%** | 61.2% | 5,477 | **5,384** | 15 / 503 | **10** / 503 |
| Qwen3.5-397B-A17B-FP8 | RULER NIAH | 100.0% | 100.0% | ~0 (thinking off) | ~0 (thinking off) | 0 / 1000 | 0 / 1000 |

NIAH accuracy here is the mean over all lengths; thinking is off for NIAH, so its reasoning tokens should be about 0.
