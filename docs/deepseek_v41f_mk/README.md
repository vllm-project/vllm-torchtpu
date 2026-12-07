# DeepSeek-V4.1-Flash megakernel on TPU v7x

This directory describes the megakernel implementation of
[DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash)
in vLLM-TorchTPU. It serves the model on one TPU v7x host (4 chips, 8
TensorCores) through vLLM. Decode and prefill each run as a few JAX/Pallas
SPMD programs ("megakernels") instead of a graph of per-layer operators.

It is separate from vLLM-TorchTPU's own (non-megakernel) DeepSeek-V4.1 model
in [`src/vllm_torchtpu/models/vllm/deepseek_v41/`](../../src/vllm_torchtpu/models/vllm/deepseek_v41),
called *stock* below. The megakernel reuses that model's weights, KV cache
pools and serving numerics, and the stock engine is the reference in every
comparison.

- [benchmarks.md](benchmarks.md): how to reproduce the performance below, and
  the full tables.
- [`scripts/dsv41f_mk_bench/`](../../scripts/dsv41f_mk_bench): the server
  launcher, the benchmark clients and the kernel benches (`micro/`).

## Performance

The stock engine is vLLM-TorchTPU branch
[`epic/dsv41`](https://github.com/vllm-project/vllm-torchtpu/tree/epic/dsv41) at
commit [`9331ce12d8`](https://github.com/vllm-project/vllm-torchtpu/commit/9331ce12d887e648c4712d505ab71b30e9a3e920),
the base of this work. Both engines run on one host;
[benchmarks.md](benchmarks.md) has the settings, the commands and the full
tables.

### Step time

Measured on the served engine, with prompts built from LongBench-v2.

#### Prefill

Time to a one-token completion of one prompt, not served from the prefix
cache. The baseline is the megakernel engine with the prefill megakernel off,
so prompts run through the stock model's TP8 forward.

| Context | Prefill megakernel (s) | Stock TP8 forward (s) |
|---|---:|---:|
| 8K | 0.106 | 0.247 |
| 128K | 1.400 | 3.487 |
| 256K | 2.905 | 6.986 |

#### Decode

Median step time with all B requests decoding at the same context length,
megakernel / stock (TP1 x DP8 with expert parallelism), in ms; a dash means
not measured.

| B | DSpark, 8K | DSpark, 128K | Plain, 8K | Plain, 128K |
|---:|---:|---:|---:|---:|
| 1 | 2.68 / 24.36 | 3.12 / 23.21 | – | – |
| 4 | 5.76 / 22.47 | 6.18 / 22.44 | – | – |
| 8 | 7.90 / 20.83 | 8.29 / 20.83 | – | – |
| 16 | 12.20 / 24.76 | 12.67 / 24.99 | 4.32 / 16.78 | 4.71 / 16.80 |
| 32 | 16.55 / 28.71 | 17.98 / 29.15 | 6.57 / 20.04 | 7.42 / 20.34 |

In the DSpark columns the megakernel accepts drafts at a fixed rate (3.51
tokens per step, as InferenceX AgentX prescribes) while stock uses real
drafts (3.2-4.8 tokens per step on these prompts).

### AgentX

InferenceX AgentX (one hour of agentic coding traces at a fixed concurrency).
Each entry is output tok/s per chip @ p90 interactivity (tok/s per request).
Output tok/s is divided by the 4 chips of each engine; p90 interactivity is
the output rate that 90% of requests reach. GB200 is the
[InferenceX](https://inferencex.semianalysis.com/inference/deepseek-v41-flash)
Dynamo vLLM FP4 result with DSpark on 4 GB200 GPUs
([run](https://github.com/SemiAnalysisAI/InferenceX/actions/runs/43142466340/attempts/2)),
at the concurrencies it reports. A dash means not measured.

| Concurrency | Megakernel | Stock | GB200 |
|---:|---:|---:|---:|
| 4 | 76.8 @ 800 | 42.3 @ 131 | 68.5 @ 637 |
| 8 | 122.1 @ 615 | 86.1 @ 113 | – |
| 10 | – | – | 139.5 @ 543 |
| 12 | 158.7 @ 519 | 118.4 @ 113 | – |
| 16 | 197.6 @ 438 | – | 189.7 @ 450 |

## Running it

```bash
MODEL=/path/to/DeepSeek-V4.1-Flash scripts/dsv41f_mk_bench/serve.sh megakernel
```

The megakernel is selected with vLLM's `--load-format megakernel`. Its
options go in `--model-loader-extra-config`:

| Option | Effect |
|---|---|
| `"load_format": "runai_streamer"` | how the stock model's weights load (default `auto`; the program reads them in place) |
| `"prefill": true` | prompt chunks run as the prefill megakernel; by default (`false`) the stock model's forward runs them |

Decode always runs as the megakernel.

[`serve.sh`](../../scripts/dsv41f_mk_bench/serve.sh) sets these and the rest of
the serving configuration. Requirements:

- `--tensor-parallel-size 8 --enable-expert-parallel` on one v7x host, without
  decode context parallelism.
- `--model` is a local checkpoint directory or a Hugging Face id that
  resolves to one: with `"prefill": true` or DSpark, the program reads some
  weights from the checkpoint files.
- The stock MoE backend `gmm` (`--additional-config
  '{"deepseek_v41":{"execution":"ced","moe":"gmm"}}'`).
- `--engram-config '{"cpu_offload": true}'`: the kernels read the Engram
  tables from pinned host memory.
- No KV transfer config: the engine runs prefill and decode itself.
- DSpark speculative decoding with 5 draft tokens, or none. With DSpark,
  `--max-num-seqs` is at most 32.
- `LIBTPU_INIT_ARGS` includes
  `--xla_mosaic_unsafe_allow_multicore_remote_dma=true`: the kernels issue
  DMAs between the TensorCores of a chip.

## Parallelism layout

The megakernel runs at TP 8: one rank per TensorCore of the host's 4 chips
(2x2x1). Ranks exchange data with DMAs inside the kernels.

**Decode**

| Part | Layout |
|---|---|
| Residual (four mHC copies), mHC boundaries, router, embedding | Replicated on every rank |
| KV caches (SWA pages, compressed records, index keys) | A full copy on every rank, in vLLM's pools |
| Attention, small batches | TP8 over heads, 8 of 64 per rank |
| Attention, from 8 requests (3 with DSpark) | Attention DP: request b's 64 heads on rank b mod 8, with all-to-alls for queries and outputs |
| Whole step, DSpark at 32 requests | Full DP: each rank runs its own requests, except the Engram row gathers, the routed experts and the head |
| Indexer | One request replicated, requests split over the ranks, or at long context each request's key pages split over all ranks with an exact top-k merge |
| Shared expert | TP8 over the intermediate dimension |
| Routed experts | Expert-TP: two groups of 4 ranks, each holding half of the experts, with each expert's intermediate columns split over its group |
| LM head | Vocabulary split over the 8 ranks; an all-gather picks the token |
| Reductions | Each sublayer ends in an in-kernel 8-rank all-reduce |

The attention thresholds are those below 196K context; longer contexts shift
them.

**Prefill**

| Part | Layout |
|---|---|
| Rows | A window of up to 2,048 rows; each rank owns one eighth of them (its stripe) |
| Layers 0-19 | Every row, each rank on its stripe |
| Layers 20-39 | Only the rows of prompts that end in the window, spread evenly over the ranks |
| Routed experts | Expert-TP, the same weights and layout as decode |
| Commit | Each rank writes the window's cache rows into its own copy of the pools |

## How it works

### Engine integration

The megakernel backend ([`megakernel/`](../../src/vllm_torchtpu/megakernel))
is model-independent:

- [`backend.py`](../../src/vllm_torchtpu/megakernel/backend.py) selects a
  model's *program family* by architecture.
- [`runner.py`](../../src/vllm_torchtpu/megakernel/runner.py) keeps vLLM's
  request lifecycle and hands each step to the program as plain host rows.
- [`program.py`](../../src/vllm_torchtpu/megakernel/program.py) is the
  interface between the two.
- [`bridge.py`](../../src/vllm_torchtpu/megakernel/bridge.py) runs JAX/Pallas
  programs as torch ops inside vLLM's workers.

The program chooses tokens on the device: there is no separate sampler or
drafter.

For DeepSeek-V4.1-Flash
([`deepseek_v41/program.py`](../../src/vllm_torchtpu/megakernel/deepseek_v41/program.py)),
the engine still builds and loads the stock model. The program reads the
stock weight arrays in place, and works in place on the KV pools vLLM
allocated for the stock model, so HBM holds one copy of each. With the
prefill megakernel, the routed experts are converted to another layout
instead (see [Routed experts](#routed-experts)).

Each step is split by request: prompt chunks go to the prefill program, and
decoding requests and each prompt's last token go to the decode program.

### Decode

One op per batch bucket
([`decoder.py`](../../src/vllm_torchtpu/megakernel/deepseek_v41/decoder.py))
runs two kernels:

- **The stack**
  ([`kernels/stack.py`](../../src/vllm_torchtpu/megakernel/deepseek_v41/kernels/stack.py)):
  all 40 layers in one `pallas_call` over the host's 8 ranks (one per
  TensorCore). The residual (four mHC copies) stays in VMEM for the whole
  call. Weights stream from HBM through DMA rings that run ahead across
  phases and layers. Each sublayer ends in an in-kernel all-reduce over the
  ranks.
- **The commit**
  ([`kernels/commit.py`](../../src/vllm_torchtpu/megakernel/deepseek_v41/kernels/commit.py)):
  writes the step's cache rows into vLLM's pools.

With DSpark
([`kernels/dspark.py`](../../src/vllm_torchtpu/megakernel/deepseek_v41/kernels/dspark.py)),
a step chains the stack over 6 verify rows per request, the commit, and the
three-layer draft
([`kernels/draft.py`](../../src/vllm_torchtpu/megakernel/deepseek_v41/kernels/draft.py)).
The draft accepts or rejects the previous drafts and proposes the next five.

Inside a layer:

- **mHC boundaries**
  ([`kernels/mhc.py`](../../src/vllm_torchtpu/megakernel/deepseek_v41/kernels/mhc.py)).
- **The attention sublayer**
  ([`kernels/attn_sublayer.py`](../../src/vllm_torchtpu/megakernel/deepseek_v41/kernels/attn_sublayer.py)):
  the query/KV input chain, sparse attention over the sliding window plus the
  selected compressed records
  ([`kernels/attn_core.py`](../../src/vllm_torchtpu/megakernel/deepseek_v41/kernels/attn_core.py)),
  and the grouped output projection.
- **The MoE sublayer**
  ([`kernels/moe.py`](../../src/vllm_torchtpu/megakernel/deepseek_v41/kernels/moe.py)):
  router, shared expert and routed experts. A layer's first expert weights
  start moving as soon as routing picks them.

### Indexer and sparse attention

Compressed layers attend to the 512 compressed records the indexer selects
([`kernels/indexer.py`](../../src/vllm_torchtpu/megakernel/deepseek_v41/kernels/indexer.py)).

- **Which layers score what:**
  - Layers 2, 8 and 14 (ratio 2) and layer 20 (ratio 1) score every visible
    key.
  - Layer 20 also publishes 2,048 candidate blocks per row.
  - Layers 24, 28, 32 and 36 score only inside those blocks.
  - The other compressed layers reuse their group's selection.
- **Format:** keys are FP8 pages of vLLM's index cache, with logits as
  FP8 x FP8 MXU products.
- **Selection:** the top-512 is exact and runs on the TensorCore
  ([`kernels/topk.py`](../../src/vllm_torchtpu/megakernel/deepseek_v41/kernels/topk.py)).
- **Work split:** the indexer divides work by batch and context length. It
  replicates one request, splits requests over ranks, or splits each
  request's key pages over all ranks and merges their top-k exactly (for
  long contexts).

### Routed experts

By default, decode reads the 384 routed experts in place from the stock
expert-parallel arrays: each rank holds 48 whole experts.

With `"prefill": true` they are stored once, in an expert-TP layout
([`expert_tp.py`](../../src/vllm_torchtpu/megakernel/deepseek_v41/expert_tp.py),
[`kernels/tp_weights.py`](../../src/vllm_torchtpu/megakernel/deepseek_v41/kernels/tp_weights.py)):

- **Layout:** the 8 ranks form two groups of 4, and each group holds half of
  the experts. Each expert's intermediate columns are split over the 4 ranks
  of its group.
- **Build:** at load, one layer at a time, each layer's blobs are built from
  the stock expert-parallel arrays, and that layer's stock arrays are then
  released.
- **Use:** decode and prefill both read these blobs.
- **Numerics:** the products follow the stock W4A8 numerics. FP4 weights
  are widened to FP8 in VMEM per 512-row block; activations are quantized to
  FP8 per row
  ([`kernels/experts.py`](../../src/vllm_torchtpu/megakernel/deepseek_v41/kernels/experts.py)).

### Engram

The Engram tables of layers 1 and 14 stay in pinned host memory
([`host_engram.py`](../../src/vllm_torchtpu/megakernel/deepseek_v41/host_engram.py)).
Each rank hashes the step's n-grams in the kernel. It then issues DMAs of
the matching host rows right away, so they arrive while earlier layers run
([`kernels/engram.py`](../../src/vllm_torchtpu/megakernel/deepseek_v41/kernels/engram.py)).

### Prefill

The prefill program
([`prefill_engine.py`](../../src/vllm_torchtpu/megakernel/deepseek_v41/prefill_engine.py),
[`prefill_plan.py`](../../src/vllm_torchtpu/megakernel/deepseek_v41/prefill_plan.py),
[`prefill_stack.py`](../../src/vllm_torchtpu/megakernel/deepseek_v41/prefill_stack.py))
packs a step's prompt chunks into windows of up to 2,048 rows (in serving).
Each rank owns one stripe of the window's rows. A window runs three ops:

1. The encoder: layers 0-19 on every row.
2. The decoder: layers 20-39, only on the rows of prompts that end in the
   window.
3. A commit of the window's cache rows into vLLM's pools.

A request's later window reads what its earlier window committed. The
prefill MoE reads decode's expert-TP blobs
([`kernels/prefill_moe_tp.py`](../../src/vllm_torchtpu/megakernel/deepseek_v41/kernels/prefill_moe_tp.py)).

### Sampling

- **Greedy and temperature:** greedy, or temperature sampling with upstream
  vLLM's seeded Gumbel draws, inside the head
  ([`kernels/sampling.py`](../../src/vllm_torchtpu/megakernel/deepseek_v41/kernels/sampling.py)).
  A seeded request is reproducible.
- **DSpark acceptance:** real, or the synthetic rule with a fixed
  acceptance length that InferenceX AgentX prescribes.

## Numerics

Each kernel follows the stock serving path's arithmetic op by op: formats,
rounding points and, where the stock order is known, summation order. The
known differences:

- **Indexer head sums:** they run in a different order from stock, which
  sums three of four key fragments in packed BF16. About 0.1-0.5% of the
  selected top-512 ids differ from stock; the megakernel's sums are the
  closer of the two to FP64.
- **Down-projection input rounding:** in the routed experts (expert-TP) and
  the shared expert, each rank quantizes the down-projection input with the
  row maximum of its own columns. Stock takes the maximum over the whole row.
- **All-reduces:** the in-kernel all-reduces sum BF16-rounded partials in
  FP32 in one fixed order, so every rank holds the same bits; that order need
  not be stock's.

GSM8K accuracy (100 questions, real DSpark drafts) is 98-99 correct at 1-32
requests in flight; see [benchmarks.md](benchmarks.md).

## Limits

- **Hardware:** one v7x host (2x2x1 slice) at TP 8.
- **Serving role:** aggregate only. The FP8 index cache cannot be
  transferred, so prefill/decode disaggregation is not supported.
- **Speculative decoding:** DSpark with exactly 5 draft tokens, or none.
- **Batch size:** with DSpark, at most 32 requests in flight.
- **Sampling:** greedy and temperature (with seed) only. Requests that ask
  for top-k, top-p, min-p, penalties, logprobs or structured outputs are
  rejected.
- **Context length:** up to the model's 1,048,576 tokens.

## Code map

| Path | Contents |
|---|---|
| [`src/vllm_torchtpu/megakernel/`](../../src/vllm_torchtpu/megakernel) | Model-independent backend: selection, runner, program interface, torch bridge |
| [`deepseek_v41/program.py`](../../src/vllm_torchtpu/megakernel/deepseek_v41/program.py) | The model's program family and loader options |
| [`deepseek_v41/decoder.py`](../../src/vllm_torchtpu/megakernel/deepseek_v41/decoder.py) | Decode program: batch buckets, per-step tables, DSpark chaining |
| [`deepseek_v41/prefill_*.py`](../../src/vllm_torchtpu/megakernel/deepseek_v41) | Prefill program: window plan, ops, weights |
| [`deepseek_v41/kv_binding.py`](../../src/vllm_torchtpu/megakernel/deepseek_v41/kv_binding.py), [`step_bindings.py`](../../src/vllm_torchtpu/megakernel/deepseek_v41/step_bindings.py) | vLLM's KV pools and per-step operands as the kernels read them |
| [`deepseek_v41/stock_weights.py`](../../src/vllm_torchtpu/megakernel/deepseek_v41/stock_weights.py), [`program_weights.py`](../../src/vllm_torchtpu/megakernel/deepseek_v41/program_weights.py), [`expert_tp.py`](../../src/vllm_torchtpu/megakernel/deepseek_v41/expert_tp.py) | Weight operands from the stock arrays |
| [`deepseek_v41/kernels/`](../../src/vllm_torchtpu/megakernel/deepseek_v41/kernels) | The Pallas kernels (JAX only: no torch or vLLM imports); [`config.py`](../../src/vllm_torchtpu/megakernel/deepseek_v41/kernels/config.py) holds the model structure |
| [`deepseek_v41/testing/`](../../src/vllm_torchtpu/megakernel/deepseek_v41/testing) | Synthetic weights and inputs for the kernel tests and benches |
| [`tests/megakernel/deepseek_v41/`](../../tests/megakernel/deepseek_v41) | Kernel tests against references, on a reduced config (CPU interpret and TPU) |
| [`scripts/dsv41f_mk_bench/micro/`](../../scripts/dsv41f_mk_bench/micro) | Benches of the decode step, the DSpark step and a prefill window on synthetic weights, without a vLLM server (`python scripts/dsv41f_mk_bench/micro/decode.py --help`, `dspark.py`, `prefill.py`) |
