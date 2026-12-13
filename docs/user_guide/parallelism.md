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

### Expert placement tables (`TPU_EXPERT_PLACEMENT`)

`TPU_EXPERT_PLACEMENT` names a JSON table, a local path or a `gs://` URI. For each MoE layer it lists, it gives the experts every EP rank holds, in slot order; layers it does not list keep the checkpoint's contiguous blocks.

```json
{"experts": 512, "shards": 8, "copies_per_rank": 4,
 "layers": {"0": [[...64 primaries..., ...4 copies...], ...8 ranks...]},
 "copy_order": {"0": [463, 367, ...the layer's 32 copied experts...]}}
```

- **Primaries.** The first `experts / shards` ids of each rank are a permutation: every expert appears exactly once over the ranks. A table without `copies_per_rank` only moves experts between ranks, keeping every rank's expert count and memory. It is applied at weight load to the experts and the router, so every MoE kernel serves it and no compiled program changes.
- **Copy slots.** `copies_per_rank` (default 0) adds that many slots to each rank after its primaries, each holding a copy of an expert that another rank holds as a primary; a copied expert has exactly one copy. `copy_order` (optional) lists each layer's copied experts, hottest first; without it, the copies are taken in rank order. The router and the slot numbering see only the primaries.
- **HBM cost.** Each copy slot holds one more expert's weights, so a placed layer's expert weights grow by `copies_per_rank / (experts / shards)` on every rank. The Qwen3.5-397B-A17B TP8 table in `src/vllm_torchtpu/models/qwen3_5/validation/` (4 copies on 64 primaries in each of 60 layers, 12 MiB of FP8 weights per expert) adds about 2.8 GiB per device.
- **MoE paths.** A table with copy slots changes the placed layers' weight shapes and compiled programs, and only the FP8 MoE method takes it: its grouped-matmul path serves each rank's primaries and never its copy slots. On those layers the fused EP kernel v2 is not engaged, the adaptive fused MoE kernel refuses them at weight load, and the fused MoE decode kernel does not arm; other MoE methods refuse the table under expert parallelism. A layer gets its copy slots only when vLLM builds it as `RoutedExperts`; a model that passes its own `routed_experts_cls` is refused when it is built.

---

## 3. Hierarchical Expert Parallelism & MoE Kernel Tuning

On multi-chip and multi-host slices, `vllm-torchtpu` provides specialized MoE execution paths controlled via environment variables:

| Environment Variable | Default | Description |
| :--- | :--- | :--- |
| `USE_MOE_SPARSE_CORE` | `1` | Offloads MoE token routing/gather-reduce collectives to TPU SparseCores. |
| `USE_MOE_FUSED_EP_KERNEL` | `0` | Enables the fused Expert-Parallel Pallas kernel, v2 unless `MOE_FUSED_EP_KERNEL_IMPL` selects another. |
| `MOE_FUSED_EP_KERNEL_IMPL` | unset | Selects the fused EP implementation and also enables fused EP: `v2`, `adaptive` (owns its admission, supports FP4, never falls back to the grouped matmul) or `v3` (FP8 MoE layers; other MoE methods that would build the W4A8 fused EP kernel refuse it at weight load). See [Environment Variables](../reference/env_vars.md). |
| `TPU_MOE_HIERARCHICAL_EP` | `0` | Enables two-level (intra-chip / inter-chip) hierarchical EP token dispatch on dual-core TPU v7x topologies. |
| `TPU_MOE_EP_HIER_RS` | `off` | `bf16` runs the EP MoE combine's reduce-scatter on the hierrs_tc TensorCore kernels. Off by default until it has an end-to-end evaluation. Needs one tpu7x 2x2x1 host with `DP=8, TP=1 + EP`, no `MOE_FUSED_EP_SORTED_GATHER` and no MTP; anywhere else it warns and keeps the group's reduce-scatter. No effect on layers the fused EP kernel serves. See [Environment Variables](../reference/env_vars.md). |
| `TPU_EXPERT_PLACEMENT` | `""` | Static expert placement: a JSON table (local path or `gs://` URI) giving, per MoE layer, which experts each EP rank holds, as a permutation that evens out their load, optionally with copy slots (table format in section 2). A permutation is applied at weight load and works with every MoE kernel. |
| `TPU_MOE_SEQUENCE_PARALLEL` | `0` | Keeps activations sequence-parallel entering MoE layers to replace all-reduce with reduce-scatter + all-gather. |
| `TPU_LATENT_PROJ_INTRA_CHIP_TP` | `0` | Shards MLA latent projections across the 2 cores of each physical TPU v7x chip even when `TP=1`. |

### Small collectives (`tpu_collectives.small_all_reduce`)

With `--additional-config '{"tpu_collectives": {"small_all_reduce": true}}'` (off by default), small bf16 blocks inside the compiled warmup buckets take Pallas ICI collectives over the expert-parallel mesh instead of XLA's; larger blocks keep XLA's. It needs an expert-parallel group.

- **Mesh all-reduce.** A TP all-reduce of at most 128 rows when the TP group is the whole mesh.
- **TP-pair all-reduce.** When the TP groups are smaller than the expert-parallel mesh and are one chip's cores (each block of TP consecutive mesh cores is one chip in the chip topology, and every TP group is such a block), a TP all-reduce of at most 128 rows over the `tp` axis of the (dp, tp) view of the mesh. The startup log line `Small collectives armed` says `tp_pair_all_reduce=True` when it is built.
- **DP MoE combine.** The DP combine of the MoE layer's partial sums, at most 40 rows per engine, when the DP group is the mesh.

### Fused few-token MoE step (`MOE_FUSED_EP_KERNEL_IMPL=v3`)

Under fused EP v3 on a DP x TP2 layout (DP of at least 2, each TP pair one chip's two cores, and the TP and DP groups on the mesh blocks), a MoE layer that the few-token kernel's scores entry serves without copy slots, and whose sizes the fused kernel takes, can run each step that v3's kernel does not take and whose rows are replicated over TP as one Pallas call: the DP all-gather of rows and router logits, the few-token expert pass, and the DP reduce-scatter and TP all-reduce. A step above the few-token row cap, or one whose VMEM plan does not fit the chip, runs inside the same op XLA's all-gather, then the few-token scores entry's path on the gathered rows (the unfused few-token kernel up to its row cap, the grouped matmul above it), then XLA's reduce-scatter and all-reduce. So a step under the cap that does not fit, such as 96 rows per engine at DP4 with the Qwen3.5-397B-A17B layer on TPU7x (384 rows under the 448-row cap), still runs the few-token kernel, without the fused collectives. The op logs `moe_lowtok fused collectives armed` when it arms. In this tree no layout arms it yet: under tensor parallelism the few-token kernel stays off while the sequence-parallel row threshold is below fused EP v3's step gate (see below).

### Qwen3.5-397B-A17B on TPU7x

The kernel settings below were measured for Qwen3.5-397B-A17B on TPU7x (the validation entries in `src/vllm_torchtpu/models/qwen3_5/validation/`), so they apply by rule there, with no switch: on an engine of a Qwen3.5 architecture whose text config has that checkpoint's shape (512 experts, hidden size 4096, 60 layers) on a TPU7x device. Every other model, Qwen3.5 checkpoint and device keeps the defaults, because these settings change the last bits of the forward pass.

- **Numerics.** The quantize helpers use the reciprocal scale, and the FP8 MoE grouped matmul (`gmm_v2`) streams whole-expert weight slabs and uses its tuned FP8 MoE tiles.
- **Few-token MoE kernel.** At expert-parallel size 8, an FP8 MoE layer within the kernel's envelope (silu, bf16 activations, FP8 weights with per-channel scales, no bias, at most 128 local experts, a hidden width that is a multiple of 128, a gate|up width that is a multiple of 512, on a chip with an FP8 x FP8 matmul) runs the steps no fused EP kernel takes through the few-token kernel up to 448 rows per MoE call across the node; larger steps take the grouped-matmul path. A layer whose routing is a plain softmax top-k with renormalized weights hands the kernel its router scores and the kernel routes; any other layer routes as before and hands the kernel the routed ids. Under a `TPU_EXPERT_PLACEMENT` table with copy slots (at most 128 copied experts per layer), the kernel also sends each copied expert's rows to its less-loaded holder. Other expert-parallel sizes keep the grouped-matmul path. The kernel stays off, with one warning, where its 448 rows cannot meet fused EP v3's step gate (`MOE_FUSED_EP_KERNEL_IMPL=v3` at DP8 x TP1, or under tensor parallelism while the sequence-parallel row threshold is below the gate). Under adaptive fused MoE it is not armed. With MoE chunk pipelining or `TPU_MOE_FP8_ALL_GATHER` it serves only the routed ids inside the grouped path, because the router input stays rank-local.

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

A pipeline stage may also span a prefill context-parallel group (`--prefill-context-parallel-size`), splitting each chunk's attention across the stage's cores (MoE models then require `--enable-expert-parallel`). On dual-core TPU v7x hosts, a two-core stage must not bind the two cores of a single physical chip: set `VLLM_TPU_DEVICE_ORDER` to the device each local rank binds (for example, `0,2,1,3,4,6,5,7` for four two-core stages on one host).

---

## 5. Context Parallelism (`PCP` and `DCP`)

For long-context workloads (32K–256K+ tokens) or Prefill/Decode disaggregated serving:

- **Prefill Context Parallelism (`--prefill-context-parallel-size`)**: Distributes prefill sequence chunks across `PCP` ranks. `TPU_PCP_TOPOLOGY_AWARE_MESH=1` (enabled by default) binds consecutive PCP ranks to adjacent physical chips on the ICI torus to minimize ring-attention hop latency.
- **Decode Context Parallelism (`--decode-context-parallel-size`)**: Distributes KV cache pages across `DCP` ranks during decode.

```bash
vllm serve Qwen/Qwen3.5-397B-A17B-FP8 \
  --tensor-parallel-size 2 \
  --prefill-context-parallel-size 4 \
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
