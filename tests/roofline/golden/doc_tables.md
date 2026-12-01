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

## Representative Scenario Summary (`chat-8k1k`, mixed)

TPU serving cache policy: `--kv-dtype fp8` for all checkpoints and `--state-dtype bf16` for hybrid linear-attention models.

| Model | Chip Budget | Legal Candidates | Top Layout | TPOT Floor (ms) | Est. Output (tok/s/chip) | Output Ceiling (tok/s/chip) |
| :--- | :--- | ---: | :--- | ---: | ---: | ---: |
| `deepseek_v4_1_flash` | 4 (`2x2x1`) | 174 | `1x2x2x1 (TP2 x DP4 x EP8)` | 1.40 | 1,018.6 | 10,925.0 |
| `deepseek_v4_1_flash` | 8 (`2x2x2`) | 689 | `1x2x2x1 (TP2 x DP4 x EP8)` | 1.40 | 1,018.6 | 10,925.0 |
| `deepseek_v4_1_flash` | 16 (`2x2x4`) | 1964 | `1x2x2x1 (TP2 x DP4 x EP8)` | 1.40 | 1,018.6 | 10,925.0 |
| `glm_5_2_fp8` | 4 (`2x2x1`) | 108 | `1x2x2x1 (TP8 x EP8 x DCP8)` | 1.76 | 371.3 | 2,729.5 |
| `glm_5_2_fp8` | 8 (`2x2x2`) | 513 | `1x2x2x2 (TP2 x DP8 x EP16 x DCP2)` | 3.52 | 459.0 | 2,179.1 |
| `glm_5_2_fp8` | 16 (`2x2x4`) | 1590 | `1x2x2x2 (TP2 x DP8 x EP16 x DCP2)` | 3.52 | 459.0 | 2,179.1 |
| `glm_5_2_nvfp4` | 4 (`2x2x1`) | 120 | `1x2x2x1 (TP2 x DP4 x EP8 x DCP2)` | 5.59 | 562.6 | 2,754.9 |
| `glm_5_2_nvfp4` | 8 (`2x2x2`) | 545 | `1x2x2x1 (TP2 x DP4 x EP8 x DCP2)` | 5.59 | 562.6 | 2,754.9 |
| `glm_5_2_nvfp4` | 16 (`2x2x4`) | 1658 | `1x2x2x1 (TP2 x DP4 x EP8 x DCP2)` | 5.59 | 562.6 | 2,754.9 |
| `minimax_m3_1_flash` | 4 (`2x2x1`) | 174 | `1x2x2x1 (TP2 x DP4 x EP8 x DCP2)` | 2.35 | 880.5 | 6,558.8 |
| `minimax_m3_1_flash` | 8 (`2x2x2`) | 689 | `1x2x2x1 (TP2 x DP4 x EP8 x DCP2)` | 2.35 | 880.5 | 6,558.8 |
| `minimax_m3_1_flash` | 16 (`2x2x4`) | 1964 | `1x2x2x1 (TP2 x DP4 x EP8 x DCP2)` | 2.35 | 880.5 | 6,558.8 |
| `qwen3_5_397b_fp8` | 4 (`2x2x1`) | 102 | `1x2x2x1 (TP2 x DP4 x EP8)` | 1.83 | 1,145.1 | 8,472.0 |
| `qwen3_5_397b_fp8` | 8 (`2x2x2`) | 437 | `1x2x2x1 (TP2 x DP4 x EP8)` | 1.83 | 1,145.1 | 8,472.0 |
| `qwen3_5_397b_fp8` | 16 (`2x2x4`) | 1306 | `1x2x2x1 (TP2 x DP4 x EP8)` | 1.83 | 1,145.1 | 8,472.0 |
| `qwen3_5_397b_nvfp4` | 4 (`2x2x1`) | 120 | `1x2x2x1 (TP2 x DP4 x EP8)` | 2.68 | 1,255.3 | 5,789.1 |
| `qwen3_5_397b_nvfp4` | 8 (`2x2x2`) | 485 | `1x2x2x1 (TP2 x DP4 x EP8)` | 2.68 | 1,255.3 | 5,789.1 |
| `qwen3_5_397b_nvfp4` | 16 (`2x2x4`) | 1408 | `1x2x2x1 (TP2 x DP4 x EP8)` | 2.68 | 1,255.3 | 5,789.1 |
| `qwen3_8_flash_next_fp8` | 4 (`2x2x1`) | 132 | `1x2x2x1 (TP2 x DP4 x EP8)` | 1.24 | 3,048.4 | 12,539.5 |
| `qwen3_8_flash_next_fp8` | 8 (`2x2x2`) | 457 | `1x2x2x1 (TP2 x DP4 x EP8)` | 1.24 | 3,048.4 | 12,539.5 |
| `qwen3_8_flash_next_fp8` | 16 (`2x2x4`) | 1154 | `1x2x2x1 (TP2 x DP4 x EP8)` | 1.24 | 3,048.4 | 12,539.5 |
