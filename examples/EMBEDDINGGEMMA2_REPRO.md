# Reproducing `google/embeddinggemma-2` on TPU v7x (`vllm-torchtpu`)

> **Status**: The commands below have not been executed on this refactored branch.
> Accuracy and throughput numbers in Section 5 were measured on an earlier development
> commit of this work; re-run the steps below on a TPU v7x host to verify parity on
> these commit tips.

This guide covers checking out `chaitanyapk/clean-embeddinggemma2-tpu7x`, running unit
and TPU tests, verifying BF16 accuracy against Hugging Face `google/embeddinggemma-2`,
and reproducing offline embedding throughput and latency benchmarks on TPU v7x.

> **Notes**
> - **Text-only mode**: Pass `limit_mm_per_prompt={"image": 0, "video": 0, "audio": 0}`
>   (as shown below). Multimodal image/audio inputs have not yet been validated on TPU.
> - **Precision**: Use `bfloat16` or `float32` only; `float16` activations exceed FP16
>   dynamic range on EmbeddingGemma-2.
> - **Expected startup log**: Based on upstream vLLM's `EmbeddingGemma2ModelConfig`
>   (which sets a default attention backend), `TpuPlatform.get_attn_backend_cls` is
>   expected to log a one-time cosmetic `Cannot use TRITON_ATTN backend on TPU` message
>   before falling back to the TPU backend.

## 1. Checkout & Install

Follow [docs/getting_started/installation.md](../docs/getting_started/installation.md)
for TPU system prerequisites, then install this branch in editable mode:

```bash
git clone https://github.com/vllm-project/vllm-torchtpu.git
cd vllm-torchtpu
git fetch origin chaitanyapk/clean-embeddinggemma2-tpu7x
git checkout chaitanyapk/clean-embeddinggemma2-tpu7x
uv venv --python 3.12 --seed
source .venv/bin/activate
export UV_TORCH_BACKEND=cpu
VLLM_TARGET_DEVICE=empty uv pip install -e '.[multimodal]' --group vllm --group test
```

If you are already inside a pre-built `vllm-torchtpu` container or environment that has
`vllm`, `torch_tpu`, and `pytest` installed, you can overlay this checkout with
`pip install -e . --no-deps`.

Authenticate with Hugging Face if `google/embeddinggemma-2` requires a token:

```bash
export HF_TOKEN=<your_hf_token>
```

## 2. Run Unit & TPU Tests

CPU unit tests (no TPU required, but requires the full `vllm` + `torch_tpu` environment):

```bash
pytest -m "not tpu_test" \
  tests/kernels/test_flash_attention_vmem.py \
  tests/kernels/test_flash_attention_gqa.py \
  tests/kernels/test_flash_attention_swa.py \
  tests/layers/adapter/test_vision_attention.py \
  tests/layers/adapter/test_encoder_only_attention.py \
  tests/runner/test_encoder_only_runner_path.py \
  tests/runner/test_pooling_precompile.py \
  tests/runner/test_model_adapters.py

pytest tests/runner/test_tpu_runner.py \
  -k test_sample_tokens_skips_sampling_generator_for_pooling_models
```

On-device TPU kernel and adapter tests (requires a TPU host):

```bash
pytest -m tpu_test \
  tests/kernels/test_flash_attention_gqa.py \
  tests/kernels/test_flash_attention_swa.py \
  tests/layers/adapter/test_encoder_only_attention.py
```

## 3. Verify End-to-End BF16 Accuracy

Run the included offline embedding example with `--verify-accuracy` to compare
768-dimensional TPU vLLM embeddings against the Hugging Face Transformers CPU BF16
reference (and print Matryoshka 768/512/256/128-dim cosine scores):

```bash
python examples/embeddinggemma2_vllm_embedding.py \
  --model google/embeddinggemma-2 \
  --dtype bfloat16 \
  --max-model-len 8192 \
  --verify-accuracy
```

The script asserts cosine similarity `>= 0.999` and outputs 768-dimensional embeddings
(the earlier development commit measured `>= 0.999935` on TPU v7x). Default vLLM V1
execution runs with `VLLM_ENABLE_V1_MULTIPROCESSING=1`, which also exercises the
multiprocessing pooling path.

## 4. Reproduce Throughput & Latency Sweep

The snippet below is adapted from the measurement script used on the earlier development
commit (it has not itself been executed on this branch). Run it on a single TPU v7x
TensorCore (`tensor_parallel_size=1`) to measure median (p50) steady-state latency and
throughput:

```python
import random
import statistics
import time

from vllm import LLM
from vllm.inputs import TokensPrompt

llm = LLM(
    model="google/embeddinggemma-2",
    runner="pooling",
    dtype="bfloat16",
    tensor_parallel_size=1,
    max_model_len=8192,
    max_num_batched_tokens=8192,
    limit_mm_per_prompt={"image": 0, "video": 0, "audio": 0},
)

rng = random.Random(0)
configs = [
    (128, 16),
    (512, 16),
    (4096, 1),
    (8192, 4),
    (8192, 16),
]

for seq_len, batch_size in configs:
    prompts = [
        TokensPrompt(
            prompt_token_ids=[rng.randint(100, 10000) for _ in range(seq_len)]
        )
        for _ in range(batch_size)
    ]
    # Warmup compilation and caches (3 calls)
    for _ in range(3):
        llm.embed(prompts, use_tqdm=False)
    times = []
    for _ in range(10):
        t0 = time.perf_counter()
        llm.embed(prompts, use_tqdm=False)
        times.append(time.perf_counter() - t0)
    dt = statistics.median(times)
    tok_s = (seq_len * batch_size) / dt
    req_s = batch_size / dt
    print(
        f"seq={seq_len:4d} bs={batch_size:2d} | "
        f"p50={dt * 1e3:7.2f} ms | {tok_s / 1e3:7.1f}K tok/s | {req_s:7.1f} req/s"
    )
```

**Multi-worker data-parallel outline**: To measure concurrent data-parallel throughput
across 4 TPU v7x chips on one host, launch 4 independent single-worker processes with
`ALLOW_MULTIPLE_LIBTPU_LOAD=1` and per-worker device isolation via
`TPU_VISIBLE_DEVICES=<id>` / `TPU_VISIBLE_CHIPS=<id>`, then sum their steady-state
throughputs.

## 5. TPU v7x Benchmark Results

Measured on TPU v7x with `vllm 0.34.0`, `transformers 5.22.2`, `jax 0.12.0`, and
`libtpu 0.0.50` (`google/embeddinggemma-2`, BF16, `max_model_len=8192`,
`max_num_batched_tokens=8192`, text-only).

> **Measurement & baseline caveat**: These numbers were measured on an earlier
> development commit of this work and have not been re-measured on this branch; re-run
> the steps above to confirm parity. **Baseline** refers to the initial working
> development bring-up (`256x256` Pallas tiles, K/V heads repeated in the adapter, full
> KV grid) — it is neither `main` (which cannot run `ENCODER_ONLY`) nor the bring-up
> commit on this branch (which uses `flash_attention` default tiles), and cannot be
> reproduced directly from this branch.

### Single-Worker (1 TPU v7x TensorCore)

| Workload | Baseline | Optimized | Speedup |
| :--- | ---: | ---: | ---: |
| `seq=8192, bs=16` | 154.9K tok/s | **391.0K tok/s** | **2.52x** |
| `seq=4096, bs=1` (peak single-worker) | 236.0K tok/s | **391.5K tok/s** (10.46 ms p50) | **1.66x** |
| `seq=128, bs=16` | 208.4K tok/s | **265.8K tok/s** (2,077 req/s) | **1.28x** |

### 4 Concurrent Workers (4 TPU v7x Chips, 1 Worker per Chip)

| Workload | Aggregate Throughput | Per-Worker Average |
| :--- | ---: | ---: |
| `seq=8192, bs=4` per worker | **1,556.5K tok/s** | 389.1K tok/s (compare `391.0K tok/s` single-worker at `seq=8192, bs=16`) |

### Accuracy & Multiprocessing Verification

- **HF BF16 vs TPU vLLM cosine similarity**: `0.999973`, `0.999935`, `0.999946`
  (all `>= 0.999935`, 768-dim output).
- **Default V1 multiprocessing (`VLLM_ENABLE_V1_MULTIPROCESSING=1`)**: verified pass
  on the earlier development commit (no first-step generator deadlock; not yet re-run
  on this branch).

## 6. Key Changes & Optimizations Included on This Branch

1. **Zero-KV-cache `ENCODER_ONLY` attention path**: Unblocks `AttentionType.ENCODER_ONLY`
   in `PallasAttentionBackend`, `KVCacheManager`, and `TPUModelRunner` without allocating
   KV cache blocks, dispatching through shared `pallas.jax_op` flash-attention ops keyed
   by `sliding_window`.
2. **Pallas `flash_attention` symmetric SWA + bounded KV grid**: Adds bidirectional
   (`|q - k| < sliding_window`) and causal sliding-window masking with a bounded KV grid
   that iterates only over overlapping KV blocks.
3. **Native GQA/MQA in Pallas `flash_attention`**: Maps KV heads directly in
   `kv_index_map` (`head_index // num_q_heads_per_kv_head`) so GQA and MQA layers run
   without repeating K/V heads.
4. **64 MiB+ VMEM encoder tiling and guarded single-step promotion**: On chips with
   at least 64 MiB VMEM, selects `(1024, 1024, 512)` tiles for full attention and
   `(1024, 512, 256)` tiles for sliding-window attention, promoting to whole-KV
   single-step mode when the window covers the sequence and 2x estimated VMEM fits
   within 85% of VMEM capacity.
5. **Compile-stability and pooling fixes**: Always pads to a multiple of 128 tokens in
   the shared flash-attention dispatch helper (avoiding Dynamo re-tracing across token
   buckets), skips TPU sampling-generator creation in `sample_tokens` for pooling models
   (fixing the `VLLM_ENABLE_V1_MULTIPROCESSING=1` deadlock), and resolves
   `hf_text_config.embedding_dim` (768d) in the static pooler when `projector is None`.
