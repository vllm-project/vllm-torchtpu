# Roofline Basis Reference Tables

Generated from `tests/roofline/fixtures/manifest.json` and `tests/roofline/golden/scenarios.json`.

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
