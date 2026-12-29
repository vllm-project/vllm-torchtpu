# Roofline Basis Reference Tables

Generated from `tests/roofline/fixtures/manifest.json` and `tests/roofline/golden/scenarios.json`.

## Supported Basis Models

| Fixture | Repo | Layers | Hidden | Heads (Q/KV) | Experts (Total/Top-K) | Vocab |
| :--- | :--- | ---: | ---: | :--- | :--- | ---: |
| `glm_5_2_fp8.json` | `zai-org/GLM-5.2-FP8` | 78 | 6144 | 64/64 | 256/8 | 154880 |
| `glm_5_2_nvfp4.json` | `nvidia/GLM-5.2-NVFP4` | 78 | 6144 | 64/64 | 256/8 | 154880 |
| `qwen3_5_397b_fp8.json` | `Qwen/Qwen3.5-397B-A17B-FP8` | 60 | 4096 | 32/2 | 512/10 | 248320 |
| `qwen3_5_397b_nvfp4.json` | `nvidia/Qwen3.5-397B-A17B-NVFP4` | 60 | 4096 | 32/2 | 512/10 | 248320 |

## Representative Scenario Summary (`chat-8k1k`, mixed)

TPU serving cache policy: `--kv-dtype fp8` for all checkpoints and `--state-dtype bf16` for hybrid linear-attention models.

| Model | Chip Budget | Legal Candidates | Top Layout | TPOT Floor (ms) | Est. Output (tok/s/chip) | Output Ceiling (tok/s/chip) |
| :--- | :--- | ---: | :--- | ---: | ---: | ---: |
| `glm_5_2_fp8` | 4 (`2x2x1`) | 147 | `1x2x2x1 (TP2 x DP2 x EP4 x PP2 x DCP2)` | 4.28 | 380.0 | 3,673.0 |
| `glm_5_2_fp8` | 8 (`2x2x2`) | 600 | `1x2x2x2 (TP2 x DP8 x EP16 x DCP2)` | 3.52 | 459.0 | 2,179.1 |
| `glm_5_2_fp8` | 16 (`2x2x4`) | 1557 | `1x2x2x2 (TP2 x DP8 x EP16 x DCP2)` | 3.52 | 459.0 | 2,179.1 |
| `glm_5_2_nvfp4` | 4 (`2x2x1`) | 169 | `1x2x2x1 (TP2 x DP4 x EP8 x DCP2)` | 6.36 | 562.6 | 2,434.5 |
| `glm_5_2_nvfp4` | 8 (`2x2x2`) | 648 | `1x2x2x1 (TP2 x DP4 x EP8 x DCP2)` | 6.36 | 562.6 | 2,434.5 |
| `glm_5_2_nvfp4` | 16 (`2x2x4`) | 1629 | `1x2x2x1 (TP2 x DP4 x EP8 x DCP2)` | 6.36 | 562.6 | 2,434.5 |
| `qwen3_5_397b_fp8` | 4 (`2x2x1`) | 148 | `1x2x2x1 (TP2 x DP4 x EP8)` | 1.93 | 1,145.1 | 8,038.1 |
| `qwen3_5_397b_fp8` | 8 (`2x2x2`) | 523 | `1x2x2x1 (TP2 x DP4 x EP8)` | 1.93 | 1,145.1 | 8,038.1 |
| `qwen3_5_397b_fp8` | 16 (`2x2x4`) | 1288 | `1x2x2x1 (TP2 x DP4 x EP8)` | 1.93 | 1,145.1 | 8,038.1 |
| `qwen3_5_397b_nvfp4` | 4 (`2x2x1`) | 169 | `1x2x2x1 (TP2 x DP4 x EP8)` | 2.89 | 1,255.3 | 5,391.4 |
| `qwen3_5_397b_nvfp4` | 8 (`2x2x2`) | 568 | `1x2x2x1 (TP2 x DP4 x EP8)` | 2.89 | 1,255.3 | 5,391.4 |
| `qwen3_5_397b_nvfp4` | 16 (`2x2x4`) | 1355 | `1x2x2x1 (TP2 x DP4 x EP8)` | 2.89 | 1,255.3 | 5,391.4 |
