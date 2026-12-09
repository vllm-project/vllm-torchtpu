# Qwen3.8-Flash-Next-FP8 on TPU v7x (Round 10 Best Curve Recipes)

Standalone TPU VM / Docker recipes (no CDK required) for the Round 10 frontier of `Qwen/Qwen3.8-Flash-Next-FP8` on a single Cloud TPU v7x host (`2x2x1` = 4 chips / 8 cores), based on commit `d510473042628cca99d2e36eea402b344e8982a0` (`forge/project_qwen3.8-flash-next/campaign_q38f-1120-best-hillclimb-test`).

## Recipes by Concurrency

| Concurrency | Script | `max_num_seqs` | `gpu_memory_utilization` | Key Differences |
|---|---|---|---|---|
| `c1` | [`serve_c1.sh`](serve_c1.sh) | `16` | `0.92` | `wholerows=32`, `reduce_scatter=false` |
| `c4` | [`serve_c4.sh`](serve_c4.sh) | `16` | `0.92` | `wholerows=32`, `reduce_scatter=true`, fused draft loop (`C4DRAFT`) |
| `c8` | [`serve_c8.sh`](serve_c8.sh) | `16` | `0.92` | `wholerows=32`, `reduce_scatter=true`, `VLLM_TPU_QSA_INDEXER_MIXED_ONLY=1` |
| `c16` | [`serve_c16.sh`](serve_c16.sh) | `16` | `0.92` | `wholerows=64`, QSA decode fast-fetch/ring flags, extra token bucket `6144` |
| `c32` | [`serve_c32.sh`](serve_c32.sh) | `32` | `0.97` | `QWEN4_EXP_MAX_POOL_BYTES=0`, DCP=2 (`VLLM_TPU_QSA_MAIN_KV_DCP=2`), c32 RPA/SP/thread tuning |

## Quickstart (TPU VM / Docker)

1. Clone this branch on your TPU v7x VM:
   ```bash
   git clone -b dongruizi/qwen3.8-flash-next-r10-setup https://github.com/vllm-project/vllm-torchtpu.git
   cd vllm-torchtpu
   ```

2. Run inside your TPU v7x vLLM Docker container (or an environment with `vllm` and `torch_tpu` installed), pointing `PYTHONPATH` to this repo's `src/` (or `pip install -e . --no-deps`):
   ```bash
   export PYTHONPATH="$(pwd)/src:${PYTHONPATH:-}"
   ```
   *(Reference internal base image digests used in the runs are recorded in the header of each `serve_*.sh` script.)*

3. Launch the server for your target concurrency (e.g. `c8`):
   ```bash
   MODEL_DIR=/path/to/Qwen3.8-Flash-Next-FP8 ./examples/qwen38_flash_next_r10/serve_c8.sh
   ```
   - `MODEL_DIR` defaults to `Qwen/Qwen3.8-Flash-Next-FP8` (HuggingFace ID). Point it to a local directory if weights are pre-downloaded.
   - `PORT` defaults to `8000`.
   - Note: These recipes use `--speculative-config '{"method":"mtp","num_speculative_tokens":3,"rejection_sample_method":"synthetic","synthetic_acceptance_length":2.32}'` for reproducible throughput benchmarking. For real MTP acceptance (e.g., accuracy evals), remove `"rejection_sample_method":"synthetic","synthetic_acceptance_length":2.32` from `--speculative-config`.
