# Parallelism & Scaling

`vllm-torchtpu` supports **6D composable parallelism** across single-host and multi-host Cloud TPU slices:

- **Tensor Parallelism (TP)**: `--tensor-parallel-size`
- **Data Parallelism (DP)**: `--data-parallel-size`
- **Pipeline Parallelism (PP)**: `--pipeline-parallel-size`
- **Expert Parallelism (EP)**: `--enable-expert-parallel`
- **Prefill Context Parallelism (PCP)**: `--prefill-context-parallel-size`
- **Decode Context Parallelism (DCP)**: `--decode-context-parallel-size`

---

## 1. Parallelism Dimensions Overview

| Dimension | CLI Flag | Primary Use Case | Mesh / Collective Behavior |
| :--- | :--- | :--- | :--- |
| **Tensor Parallelism (TP)** | `--tensor-parallel-size N` | Shard attention heads and dense MLP projections within a high-bandwidth ICI domain. | All-reduce / Reduce-scatter across `TP` ranks per layer. |
| **Data Parallelism (DP)** | `--data-parallel-size N` | Replicate attention layers across independent engines while sharing a global Expert Parallel MoE mesh (`TP * DP` experts). | Zero attention collective overhead when `TP=1`; All-to-All across `TP * DP` for MoE layers when `--enable-expert-parallel` is enabled. |
| **Expert Parallelism (EP)** | `--enable-expert-parallel` | Shard Mixture-of-Experts (MoE) routed experts across the `TP * DP` device mesh instead of slicing each expert's weights. | Uses Pallas SparseCore / GMM ragged dispatch and combine collectives across the EP mesh (`src/vllm_torchtpu/distributed/ep_mesh.py`). |
| **Pipeline Parallelism (PP)** | `--pipeline-parallel-size N` | Partition transformer layers sequentially across stages (`PP` stages). | Point-to-point activation transfers with dynamic microbatch chunking (`TPU_PP_LONE_PROMPT_CHUNKS`, `TPU_PP_EQUAL_COST_CHUNKS`). |
| **Prefill Context Parallelism (PCP)** | `--prefill-context-parallel-size N` | Split long prefill sequences across `PCP` ranks to parallelize prefill compute and reduce time-to-first-token (TTFT). | Topology-aware ring/mesh assignment (`TPU_PCP_TOPOLOGY_AWARE_MESH=1`) minimizing ICI hop count between consecutive PCP ranks. |
| **Decode Context Parallelism (DCP)** | `--decode-context-parallel-size N` | Shard the KV cache along the sequence dimension across `DCP` ranks for long-context decode. | Online LSE (log-sum-exp) attention merge across `DCP` ranks (`TPU_DCP_LSE_MERGE_A2A`). |

> [!IMPORTANT]
> **Total Device Count**: For an in-process or multi-host deployment, the total number of logical TPU devices consumed by an engine group is `DP * TP * PP * PCP`. On **TPU v7x (Ironwood)**, each physical chip exposes **2 logical TensorCore devices**, so a 4-chip host provides **8 logical devices** (for example, `TP=8`, `DP=8, TP=1`, or `DP=4, TP=2`).

---

## 2. Choosing Between `TP` and `DP + EP` for MoE Models

For large Mixture-of-Experts (MoE) models with GQA or Multi-head Latent Attention (MLA)—such as `Qwen/Qwen3.5-397B-A17B`, `deepseek-ai/DeepSeek-V4`, or `zai-org/GLM-5.2-FP8`—combining **Data Parallelism (`DP`)** with **Expert Parallelism (`--enable-expert-parallel`)** often delivers significantly higher throughput than pure Tensor Parallelism (`TP`):

- **Attention stays chip-local (`TP=1` or `TP=2`)**: Avoiding wide 8-way or 16-way attention all-reduces on every layer.
- **MoE experts shard across the full slice (`EP = TP * DP`)**: Every device holds `num_experts / (TP * DP)` experts, keeping full HBM capacity for weights and KV cache.

### Example: `DP=8, TP=1 + EP` on a Single TPU v7x Host (8 Devices)

```bash
export USE_MOE_SPARSE_CORE=1
export ONEHOT_MOE_PERMUTE_THRESHOLD=32768

vllm serve Qwen/Qwen3.5-397B-A17B-FP8 \
  --tensor-parallel-size 1 \
  --data-parallel-size 8 \
  --enable-expert-parallel \
  --quantization fp8 \
  --kv-cache-dtype fp8 \
  --max-model-len 10240 \
  --max-num-batched-tokens 1024 \
  --max-num-seqs 64 \
  --gpu-memory-utilization 0.92 \
  --block-size 256
```

### Example: `DP=4, TP=2 + EP` Hybrid Layout

When per-device HBM is tighter or higher single-stream concurrency is needed, pair `TP=2` (across the 2 logical cores on the same physical TPU v7x chip) with `DP=4`:

```bash
vllm serve Qwen/Qwen3.5-35B-A3B-FP8 \
  --tensor-parallel-size 2 \
  --data-parallel-size 4 \
  --enable-expert-parallel \
  --kv-cache-dtype fp8 \
  --max-model-len 16384 \
  --max-num-batched-tokens 4096 \
  --async-scheduling
```

---

## 3. Hierarchical Expert Parallelism & MoE Kernel Tuning

### Small ICI collectives (`tpu_collectives.small_all_reduce`)

```bash
--additional-config '{"tpu_collectives": {"small_all_reduce": true}}'
```

Off by default. When on, the engine builds two Pallas kernels over ICI on the expert-parallel mesh and uses them for small bf16 blocks in place of XLA's collectives:

- a TP all-reduce (the row-parallel projections' outputs, the MoE layers' `reduce_results`) of at most 128 rows, when the TP group is the expert-parallel group, that is without data or prefill-context parallelism;
- the reduce-scatter of the DP MoE combine, of at most 40 rows per engine, when the DP group is the expert-parallel group (`TP=1` and no prefill-context parallelism).

Both need a MoE model on more than one rank (the platform refuses the option on a dense model or a single rank at startup), 2-D bf16 blocks whose width is a whole number of 128-lane tiles (on each core, for the all-reduce), and steps compiled inside the token-bucket warmup; a graph compiled outside it (the MTP drafter's) keeps XLA's collectives. On any other layout, for example `DP>1` with `TP>1`, the option changes nothing. The row caps are the largest timed sizes at which the kernels beat XLA on one TPU v7x host: 128 rows for the all-reduce (on its 8 cores, at hidden 4096) and 40 rows per engine for the reduce-scatter.

The all-reduce picks a form from the block's size:

| Form | Blocks | Exchange |
| :--- | :--- | :--- |
| one-shot | up to 32 KiB per core | every core sends its block to every other core and adds the arrivals |
| hier-halves | 8 cores, 8 rows, above 32 KiB | half-width reduce-scatter between a chip's two cores, all-reduce of the halves across the 4 chips, all-gather back within the chip |
| two-shot | above 32 KiB: fewer than 24 rows (not 8) on 8 cores, or any size on other core counts | core `j` sums column slice `j` from every core and sends the sum back to all |
| hier-2stage | 8 cores, 24 rows or more, above 32 KiB | reduce-scatter within the chip, then across the 4 chips, then the two all-gathers |

The reduce-scatter is hierarchical on 8 cores (within the chip, then across the 4 chips) and flat on other core counts.

Rounding: the flat forms add in float32 and round to bf16 once; the hierarchical forms also round each chip's partial sum to bf16 before the inter-chip stage. Every core computes each all-reduce sum from the same terms in the same tree, so all TP ranks get the same bits, but a result can differ from XLA's collective in its last bits.

### MoE environment variables

On multi-chip and multi-host slices, `vllm-torchtpu` provides specialized MoE execution paths controlled via environment variables:

| Environment Variable | Default | Description |
| :--- | :--- | :--- |
| `USE_MOE_SPARSE_CORE` | `1` | Offloads MoE token routing/gather-reduce collectives to TPU SparseCores. |
| `USE_MOE_FUSED_EP_KERNEL` | `0` | Enables the fused Expert-Parallel Pallas kernel (`v1` or `v2` via `MOE_FUSED_EP_KERNEL_IMPL`). |
| `TPU_MOE_HIERARCHICAL_EP` | `0` | Enables two-level (intra-chip / inter-chip) hierarchical EP token dispatch on dual-core TPU v7x topologies. |
| `TPU_MOE_EP_HIER_RS` | `off` | `bf16` or `fp8` runs the EP MoE combine's reduce-scatter on the hierrs_tc TensorCore kernels with that wire dtype between chips (`fp8` needs `TPU_MOE_EP_HIER_RS_FP8_STATIC_SCALE`). Off by default until it has an end-to-end evaluation. Needs one tpu7x 2x2x1 host with `DP=8, TP=1 + EP`, no `MOE_FUSED_EP_SORTED_GATHER` and no MTP; anywhere else it warns and keeps the group's reduce-scatter. No effect on layers the fused EP kernel serves. See [Environment Variables](../reference/env_vars.md). |
| `TPU_EXPERT_PLACEMENT` | `""` | Static expert placement: a JSON table (local path or `gs://` URI) giving, per MoE layer, which experts each EP rank holds, as a permutation that evens out their load. Applied at weight load; works with every MoE kernel. |
| `TPU_MOE_SEQUENCE_PARALLEL` | `0` | Keeps activations sequence-parallel entering MoE layers to replace all-reduce with reduce-scatter + all-gather. |
| `TPU_LATENT_PROJ_INTRA_CHIP_TP` | `0` | Shards MLA latent projections across the 2 cores of each physical TPU v7x chip even when `TP=1`. |

For dense tensor-parallel models, pass `--additional-config '{"tpu_dense_sequence_parallel": true}'` (default `false`) to enable sequence parallelism around dense decoder layers (currently wired for dense Gemma 4 with per-channel/per-tensor FP8 linears). On padded buckets with at least `128` tokens per TP rank (`>= 1024` at `TP=8`), row-parallel outputs are reduce-scattered along tokens, RMSNorms and dynamic FP8 quantization run on each rank's token shard, and 1-byte FP8 rows plus `float32` row scales are all-gathered into the next projection. Requires `TP > 1` and dense Gemma 4 without KV sharing, per-layer embeddings, pipeline parallelism, context parallelism (`PCP` / `DCP`), LoRA, or a draft speculative model (`ngram` is supported).

---

## 4. Pipeline Parallelism (`--pipeline-parallel-size`)

Pipeline Parallelism partitions model layers across `PP` stages and is composable with `TP`:

```bash
vllm serve meta-llama/Llama-3.1-70B-Instruct \
  --tensor-parallel-size 4 \
  --pipeline-parallel-size 2 \
  --max-model-len 8192
```

Two chunking policies, both on by default, keep pipeline bubbles small; each has its own switch. `TPU_PP_LONE_PROMPT_CHUNKS` spreads prefill work that cannot fill every stage (for example, a lone prompt) over the stages in smaller steps. `TPU_PP_EQUAL_COST_CHUNKS` sizes prefill chunks so every step takes about the same time, from step costs each stage times at startup. Shortened steps pad to extra token buckets compiled at startup.

The stages hand activations on point to point: each forward's output goes to the next stage as soon as it is done, which keeps the stages busy when prompts of different lengths are in flight. The engine keeps half as many steps again in flight as the pipeline has stages (twelve for eight stages), so stage 0 has a forward queued while the engine core schedules the next step. The hand-off needs libtpu 0.0.50 or later with torch_tpu 0.2.0 or later; the start-up self-test fails fast otherwise. `TPU_PP_HANDOFF_DEPTH` (default `2`) caps the forwards a stage queues for sending: each device holds up to that many outgoing buffers and up to 7 landing buffers for receives posted ahead of their forwards, each `--max-num-batched-tokens` x hidden size in the model dtype, and that memory is reserved before the KV cache is sized.

A pipeline may also span several TPU slices, which share no ICI. `--additional-config '{"pp_slices": ...}'` splits its stages into runs of consecutive stages, one per slice: a number of equal slices, or the stages of each slice in pipeline order, such as `[4, 2]`. The hand-off from the last stage of one slice to the first of the next goes over TCP; it needs the same libtpu and torch_tpu as the hand-off inside a slice, and stages of several devices need what they need on one slice. Each slice starts as a deployment of its own hosts; see [Multi-Host Serving](multihost.md#pipeline-over-several-slices).

A pipeline stage may also span a prefill context-parallel group (`--prefill-context-parallel-size`), splitting each chunk's attention across the stage's cores (MoE models then require `--enable-expert-parallel`). On dual-core TPU v7x hosts, a two-core stage must not bind the two cores of a single physical chip: set `VLLM_TPU_DEVICE_ORDER` to the device each local rank binds (for example, `0,2,1,3,4,6,5,7` for four two-core stages on one host).

---

## 5. Context Parallelism (`PCP` and `DCP`)

For long-context workloads (32K–256K+ tokens) or Prefill/Decode disaggregated serving:

- **Prefill Context Parallelism (`--prefill-context-parallel-size`)**: Distributes prefill sequence chunks across `PCP` ranks. `TPU_PCP_TOPOLOGY_AWARE_MESH=1` (enabled by default) binds consecutive PCP ranks to adjacent physical chips on the ICI torus to minimize ring-attention hop latency. Pooled Qwen GDN hybrid models require `--cp-kv-cache-interleave-size` to be a multiple of `16` (for example, `128` or `256`; vLLM defaults to `1`).
- **Decode Context Parallelism (`--decode-context-parallel-size`)**: Distributes KV cache pages across `DCP` ranks during decode.

```bash
vllm serve Qwen/Qwen3.5-397B-A17B-FP8 \
  --tensor-parallel-size 2 \
  --prefill-context-parallel-size 4 \
  --cp-kv-cache-interleave-size 128 \
  --enable-expert-parallel \
  --kv-cache-dtype fp8 \
  --max-model-len 65536
```

### PCP with PCP manager

Set `USE_TPU_PCP_MANAGER=1` to combine `PCP` and `DCP` on sparse MLA models. Each prefill in a step is split over the `PCP` ranks: rank `r` holds chunks `r` and `2P-1-r` of the prompt to balance causal attention. For attention, every rank gathers those prefills' KV from the `DCP`-sharded cache into a workspace. Decode requests are replicated on every `PCP` rank and run the regular `DCP` decode path.

```bash
USE_TPU_PCP_MANAGER=1 vllm serve zai-org/GLM-5.2-FP8 \
  --tensor-parallel-size 2 \
  --prefill-context-parallel-size 4 \
  --decode-context-parallel-size 8 \
  --cp-kv-cache-interleave-size 4 \
  --enable-expert-parallel
```

Requirements:

- A sparse MLA model.
- `--decode-context-parallel-size` equal to `--prefill-context-parallel-size` x `--tensor-parallel-size`.
- `--cp-kv-cache-interleave-size` a multiple of `4` (vLLM defaults to `1`).
- Experimental features. Do not support speculative decoding, LoRA, pipeline parallelism, data parallelism, multimodal inputs, pooling models, and KV connectors (`--kv-transfer-config`, including disaggregated serving and KV offloading) right now.
- MoE models also need `--enable-expert-parallel`.

Sizing:

- `TPU_PCP_KV_WORKSPACE_TOKENS` (default `1048576`): if the prefills in a step need more context tokens than this, the runner runs the step as several forwards. Must be at least `--max-model-len`. A prefill forward allocates a temporary workspace of this many tokens, reused across layers: about 0.6 GB for the MLA latents and 0.27 GB for the indexer K at the default. KV cache sizing does not reserve it yet, so leave room for it in `--gpu-memory-utilization`.
- `TPU_PCP_KV_CHUNK_TOKENS` (default `65536`): context tokens moved by each all-gather.
- Indexer K-cache layout: when `--prefill-context-parallel-size > 1`, the default `VLLM_TPU_INDEXER_KV_CACHE_MODE=sal` (`SEQ_ALONG_LANE`, 132 bytes/token at `head_dim=128`) falls back to `HEAD_ALONG_SUBLANE` (256 bytes/token), roughly doubling indexer K-cache memory per token; explicitly setting `VLLM_TPU_INDEXER_KV_CACHE_MODE=sal` raises `ValueError`.

## 6. Worker CPU Pinning After Warmup

A tpu7x host has two NUMA nodes, each with half of the chips. `--additional-config '{"tpu_cpu_pinning": true}'` turns on CPU pinning (default `false`). Some model directories turn it on by default for their architectures; for those, `{"tpu_cpu_pinning": false}` turns it off. A non-bool value fails at startup.

With pinning on, each worker changes the CPU affinity of its threads after warmup, so warmup compiles still use every CPU of the host. Each thread is limited to the CPUs of its chip's NUMA node that it may already use, so a `taskset`, `numactl` or cgroup CPU set is never widened. Memory placement does not change. Each worker logs one line:

```text
CPU pin: rank 0 local_rank 0 node 0 cpus [0, 1, ...] (N threads)
```

When the node cannot be found or does not overlap the allowed CPUs, the worker logs `CPU pin skipped: ...` and stays unpinned.

With vLLM's `--numa-bind`, the worker logs `CPU pin skipped: --numa-bind is set` and keeps the binding that `numactl` gave it at launch. On TPU, `--numa-bind` also needs `--numa-bind-nodes`, because vLLM cannot detect the node of each TPU device.
