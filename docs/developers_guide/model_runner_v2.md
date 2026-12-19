# Model Runner V2 runner (experimental)

vLLM v0.34.0 removed Model Runner V1. `TPUModelRunner` still builds on a copy
of it (`src/vllm_torchtpu/runner/vllm_v1/`, see R-3.1 in
[Coding Guidance](coding_guidance.md)). `TPUModelRunnerV2` is the first step of
the move to vLLM's Model Runner V2
([tracking issue](https://github.com/vllm-project/vllm-torchtpu/issues/3723)).
It is opt-in. `TPUModelRunner` stays the default.

## How to enable

Select the worker that builds the V2 runner:

```bash
vllm serve <model> \
    --worker-cls vllm_torchtpu.worker.tpu_worker_v2.TPUWorkerV2
```

In Python, pass `worker_cls="vllm_torchtpu.worker.tpu_worker_v2.TPUWorkerV2"`
to `LLM(...)`. The startup log shows `TPUModelRunnerV2: request state on Model
Runner V2 interfaces`.

## What it changes

`TPUModelRunnerV2` subclasses vLLM's V2 `GPUModelRunner`
(`vllm/v1/worker/gpu/model_runner.py`). Requests are added, updated and removed
by V2's own methods (`TPUV2RunnerBase`). The TPU step code (input preparation, forward, sampling,
async output) does not change.

| Part | `TPUModelRunner` | `TPUModelRunnerV2` |
| :--- | :--- | :--- |
| Request bookkeeping | V1 `_update_states` | V2 `finish_requests`, `add_requests`, `update_requests` |
| Request state | V1 `InputBatch`: dense rows that move when a request finishes | `TPURequestState`: one fixed row per request, on V2's `RequestState` methods |
| Batch order of a step | Row order, reordered in place | V2 `gather_batch_req_state`: a new order and an index mapping each step |
| Per-request record | V1 `CachedRequestState` | `RequestRecord` |
| Block tables | V1 `MultiGroupBlockTable`, `KernelBlockTable` | `TPUBlockTables` |
| Sampling parameters | V1 `InputBatch` fields | `TPUSamplingState` |
| Step code | `TPUModelRunner` | The same code, through `BatchView` |

V2 keeps its request state on the device, with Triton kernels, UVA buffers and
CUDA streams. TPU has none of these, so the classes in
`src/vllm_torchtpu/runner/v2/` keep the same state in host memory, under the
attribute names V2 uses.

### `BatchView`

The step code reads the current batch as V1's `InputBatch`: array `x[i]` is the
value of the request at batch position `i`. `BatchView` serves those fields
from the fixed-row state through the index mapping of the step. For example,
with requests `A`, `C`, `D`, `E` in rows `7`, `5`, `4`, `6`:

- `input_batch.req_ids` is `["A", "C", "D", "E"]`.
- `input_batch.num_computed_tokens_cpu[1]` reads row `5`, the row of `C`.

A field leaves `BatchView` when the step code that reads it is ported to V2's
per-step `InputBatch`.

## Supported features

Text generation with sync and async scheduling, chunked prefill, prefix
caching, preemption, logprobs, prompt logprobs, structured outputs,
`min_tokens`, thinking token budget and repetition penalty (sync scheduling,
as on the default runner).

The runner raises `NotImplementedError` at startup for: speculative decoding,
multimodal inputs, pooling, LoRA, prompt embeddings, pipeline, data and
context parallelism, and KV transfer connectors.

It is validated with a full-attention text model (Qwen3-0.6B) on TPU v6e.
Hybrid (Mamba / GDN) models, MLA models and megakernel models are not
validated yet.

## What still comes from the V1 copy

- The constructor of the V1 `GPUModelRunner` copy sets the shared config
  attributes and input buffers.
- The multimodal helpers, which the V2 runner does not reach yet.

## Tests

- CPU: `tests/runner/test_v2_*.py`. `test_v2_model_runner.py` runs the async
  placeholder step code of `TPUModelRunner` on the V2 state.
- TPU: `tests/entrypoints/llm/test_runner_v2.py` compares greedy token ids with
  the default runner.
