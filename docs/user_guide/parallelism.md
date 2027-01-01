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

### Small ICI collectives (`tpu_collectives.small_all_reduce`)

```bash
--additional-config '{"tpu_collectives": {"small_all_reduce": true}}'
```

Off by default. When on, the engine builds two Pallas kernels over ICI on the expert-parallel mesh, and a third on a layout whose TP groups are chips' core pairs, and uses them for small bf16 blocks in place of XLA's collectives:

- a TP all-reduce (the row-parallel projections' outputs, the MoE layers' `reduce_results`) of at most 128 rows, when the TP group is the expert-parallel group, that is without data or prefill-context parallelism;
- a TP all-reduce of at most 128 rows over the `tp` axis of the (dp, tp) view of the mesh, when the TP groups are smaller than the expert-parallel mesh and each is one chip's cores (each block of TP consecutive mesh cores is one chip in the chip topology, and every TP group is such a block), for example `DP>1` with `TP=2` on TPU v7x when each TP pair is one chip; the startup log line `Small collectives armed` says `tp_pair_all_reduce=True` when it is built;
- the reduce-scatter of the DP MoE combine, of at most 40 rows per engine, when the DP group is the expert-parallel group (`TP=1` and no prefill-context parallelism).

All need a MoE model on more than one rank (the platform refuses the option on a dense model or a single rank at startup), 2-D bf16 blocks whose width is a whole number of 128-lane tiles (on each core, for the all-reduces), and steps compiled inside the token-bucket warmup; a graph compiled outside it (the MTP drafter's) keeps XLA's collectives. On any other layout, for example `DP>1` with TP groups that span more than one chip, the option changes nothing. The row caps are the largest timed sizes at which the kernels beat XLA on one TPU v7x host: 128 rows for the all-reduce (on its 8 cores, at hidden 4096) and 40 rows per engine for the reduce-scatter.

The all-reduce over the expert-parallel mesh picks a form from the block's size, as in the table below. The TP-pair all-reduce does not: it always takes the one-shot form, at every block size up to its 128-row cap.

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
| `USE_MOE_FUSED_EP_KERNEL` | `0` | Enables the fused Expert-Parallel Pallas kernel, v2 unless `MOE_FUSED_EP_KERNEL_IMPL` selects another. |
| `MOE_FUSED_EP_KERNEL_IMPL` | unset | Selects the fused EP implementation and also enables fused EP: `v2`, `adaptive` (owns its admission, supports FP4, never falls back to the grouped matmul) or `v3` (FP8 MoE layers; other MoE methods that would build the W4A8 fused EP kernel refuse it at weight load). With `v3` and a speculative drafter, the drafter's MoE layers keep vLLM's dispatch and combine while v3's step gate reads the step's row count (always at `TP=1`, and under tensor parallelism while the sequence-parallel row threshold leaves a sliced step fewer rows per rank than the gate): the drafter is compiled once for every token bucket, so it cannot branch on the row count. The target model keeps v3. See [Environment Variables](../reference/env_vars.md). |
| `TPU_MOE_HIERARCHICAL_EP` | `0` | Enables two-level (intra-chip / inter-chip) hierarchical EP token dispatch on dual-core TPU v7x topologies. |
| `TPU_MOE_EP_HIER_RS` | `off` | `bf16` or `fp8` runs the EP MoE combine's reduce-scatter on the hierrs_tc TensorCore kernels with that wire dtype between chips (`fp8` needs `TPU_MOE_EP_HIER_RS_FP8_STATIC_SCALE`). Off by default until it has an end-to-end evaluation. Needs one tpu7x 2x2x1 host with `DP=8, TP=1 + EP`, no `MOE_FUSED_EP_SORTED_GATHER` and no MTP; anywhere else it warns and keeps the group's reduce-scatter. No effect on layers the fused EP kernel serves. See [Environment Variables](../reference/env_vars.md). |
| `TPU_EXPERT_PLACEMENT` | `""` | Static expert placement: a JSON table (local path or `gs://` URI) giving, per MoE layer, which experts each EP rank holds, as a permutation that evens out their load, optionally with copy slots (table format in section 2). A permutation is applied at weight load and works with every MoE kernel. |
| `TPU_MOE_SEQUENCE_PARALLEL` | `0` | Keeps activations sequence-parallel entering MoE layers to replace all-reduce with reduce-scatter + all-gather. |
| `TPU_LATENT_PROJ_INTRA_CHIP_TP` | `0` | Shards MLA latent projections across the 2 cores of each physical TPU v7x chip even when `TP=1`. |

To build a `TPU_EXPERT_PLACEMENT` table from your own traffic, serve representative requests for a while with `--additional-config '{"tpu_moe_routing_counts_dir": "<dir>"}'`, a local directory: each DP engine and pipeline stage writes its routes per expert to `<dir>/routing-counts-*.npz`. Copy every host's files into one directory per model version and serving role (prefill, decode: each routes its own traffic and may serve its own EP size), then balance them for the EP size that will serve the table:

```bash
python -m vllm_torchtpu.tools.build_expert_placement <dir> -o placement.json --ep-size 32
```

For dense tensor-parallel models, pass `--additional-config '{"tpu_dense_sequence_parallel": true}'` (default `false`) to enable sequence parallelism around dense decoder layers (currently wired for dense Gemma 4 with per-channel/per-tensor FP8 linears). On padded buckets with at least `128` tokens per TP rank (`>= 1024` at `TP=8`), row-parallel outputs are reduce-scattered along tokens, RMSNorms and dynamic FP8 quantization run on each rank's token shard, and 1-byte FP8 rows plus `float32` row scales are all-gathered into the next projection. Requires `TP > 1` and dense Gemma 4 without KV sharing, per-layer embeddings, pipeline parallelism, context parallelism (`PCP` / `DCP`), LoRA, or a draft speculative model (`ngram` is supported).

To also fuse each dense sequence-parallel reduce-scatter with its post-norm, residual add, optional `layer_scalar`, and next-linear RMSNorm + FP8 quantization in VMEM, add `"tpu_dense_sp_hier_rs": "bf16"` or `"fp8"` (default `"off"`) alongside `"tpu_dense_sequence_parallel": true`:

- **How it works**: reduces intra-chip across the two TensorCores of each dual-core TPU v7x chip first and then across chips in 128-row pipelined blocks, running the residual epilogue on each block while it is still in VMEM and carrying each non-final layer's un-reduced `down_proj` tail into the next layer's input RMSNorm. `"fp8"` additionally quantizes inter-chip hops to FP8 with dynamic per-column `bfloat16` scales packed behind each 64-row half-block. At `TP=8`, aligned decode buckets in `256 <= tokens < 1024` (multiples of `128`) run a single-shot VMEM reduce-scatter + gather kernel (always using unquantized `bfloat16` inter-chip hops) that returns rank-ordered FP8 rows and scales directly with no separate XLA all-gather.
- **Limits**: supported on TPU v7x at `TP=4` (two dual-core chips, streaming only) and `TP=8` (four dual-core chips, streaming and single-shot decode), and only for hidden dimensions that fit the VMEM budget and lane alignment; unsupported configurations warn once and keep XLA collectives. Streaming requires `num_tokens % (128 * tp_size) == 0`; single-shot decode requires `TP=8`, `256 <= num_tokens < 1024`, and `num_tokens % 128 == 0`. Smaller or unaligned buckets fall back to XLA collectives. Because `"fp8"` uses lossy inter-chip packets on the streaming path, a request's output under `"fp8"` can differ depending on which padded bucket its batch falls into.

For the Qwen3-VL dense text backbone (Qwen3-VL and Cosmos3), pass `--additional-config '{"tpu_sequence_parallel_prefill": true}'` (default `false`) to run the same buckets sequence-parallel with replicated weights: each TP rank runs the unquantized dense layers on its share of the rows with every rank's weight shard, and two all-to-alls around attention replace the per-layer all-reduces. It costs `(TP - 1)` times each rank's dense weight shard of KV cache; see [Sequence-parallel prefill](../reference/env_vars.md#sequence-parallel-prefill-qwen3-vl) for the measurement and the limits. `--additional-config '{"tpu_sequence_parallel_vision": true}'` does the same for the Qwen3-VL vision tower on every call, for `(TP - 1)` times each rank's shard of the tower's linears ([Sequence-parallel vision tower](../reference/env_vars.md#sequence-parallel-vision-tower-qwen3-vl)).

### Fused few-token MoE step (`MOE_FUSED_EP_KERNEL_IMPL=v3`)

Under fused EP v3 on a DP x TP2 layout (DP of at least 2, each TP pair one chip's two cores, and the TP and DP groups on the mesh blocks), a MoE layer that the few-token kernel's scores entry serves without copy slots, and whose sizes the fused kernel takes, can run each step that v3's kernel does not take and whose rows are replicated over TP as one Pallas call: the DP all-gather of rows and router logits, the few-token expert pass, and the DP reduce-scatter and TP all-reduce. A step above the few-token row cap, or one whose VMEM plan does not fit the chip, runs inside the same op XLA's all-gather, then the few-token scores entry's path on the gathered rows (the unfused few-token kernel up to its row cap, the grouped matmul above it), then XLA's reduce-scatter and all-reduce. So a step under the cap that does not fit, such as 96 rows per engine at DP4 with the Qwen3.5-397B-A17B layer on TPU7x (384 rows under the 448-row cap), still runs the few-token kernel, without the fused collectives. The op logs `moe_lowtok fused collectives armed` when it arms. It arms at DP4 x TP2 with `TPU_MOE_SEQUENCE_PARALLEL=1` on an engine without a speculative drafter, where the Qwen3.5-397B-A17B rule below arms the few-token kernel: the model follows each step's form, so the sequence-parallel row threshold is 64 rows, 32 per rank, which meets fused EP v3's step gate at that layout. With an MTP drafter the threshold stays 0 until the proposer records each draft forward's form, so the few-token kernel and this step stay off (see below).

### Qwen3.5-397B-A17B on TPU7x

The kernel settings below were measured for Qwen3.5-397B-A17B on TPU7x (the validation entries in `src/vllm_torchtpu/models/qwen3_5/validation/`), so they apply by rule there, with no switch: on an engine of a Qwen3.5 architecture whose text config has that checkpoint's shape (512 experts, hidden size 4096, 60 layers) on a TPU7x device. Every other model, Qwen3.5 checkpoint and device keeps the defaults, because these settings change the last bits of the forward pass.

- **Numerics.** The quantize helpers use the reciprocal scale, and the FP8 MoE grouped matmul (`gmm_v2`) streams whole-expert weight slabs and uses its tuned FP8 MoE tiles.
- **Few-token MoE kernel.** At expert-parallel size 8, an FP8 MoE layer within the kernel's envelope (silu, bf16 activations, FP8 weights with per-channel scales, no bias, at most 128 local experts, a hidden width that is a multiple of 128, a gate|up width that is a multiple of 512, on a chip with an FP8 x FP8 matmul) runs the steps no fused EP kernel takes through the few-token kernel up to 448 rows per MoE call across the node; larger steps take the grouped-matmul path. A layer whose routing is a plain softmax top-k with renormalized weights hands the kernel its router scores and the kernel routes; any other layer routes as before and hands the kernel the routed ids. Under a `TPU_EXPERT_PLACEMENT` table with copy slots (at most 128 copied experts per layer), the kernel also sends each copied expert's rows to its less-loaded holder. Other expert-parallel sizes keep the grouped-matmul path. The kernel stays off, with one warning, where its 448 rows cannot meet fused EP v3's step gate (`MOE_FUSED_EP_KERNEL_IMPL=v3` at DP8 x TP1, or under tensor parallelism while the sequence-parallel row threshold is below the gate). Under adaptive fused MoE it is not armed. With MoE chunk pipelining or `TPU_MOE_FP8_ALL_GATHER` it serves only the routed ids inside the grouped path, because the router input stays rank-local. With `--enable-return-routed-experts` or `tpu_moe_routing_counts_dir` set it also serves only the routed ids, because those record the experts that the routing outside the kernel picks.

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

A pipeline stage may also span a prefill context-parallel group (`--prefill-context-parallel-size`), splitting each chunk's attention across the stage's cores (MoE models then require `--enable-expert-parallel`; startup validation currently rejects `PP > 1` with `PCP > 1` until a TPU integration test covers multi-device stages). On dual-core TPU v7x hosts, a two-core stage must not bind the two cores of a single physical chip: set `VLLM_TPU_DEVICE_ORDER` to the device each local rank binds (for example, `0,2,1,3,4,6,5,7` for four two-core stages on one host).

---

## 5. Context Parallelism (`PCP` and `DCP`)

For long-context workloads (32K–256K+ tokens) or Prefill/Decode disaggregated serving:

- **Prefill Context Parallelism (`--prefill-context-parallel-size`)**: Distributes prefill sequence chunks across `PCP` ranks through `PcpManager`, which automatically selects `InterleavedPcpShardingPlan` for non-MLA models and `HeadTailPcpShardingPlan` for sparse MLA models. `TPU_PCP_TOPOLOGY_AWARE_MESH=1` (enabled by default) binds consecutive PCP ranks to adjacent physical chips on the ICI torus to minimize ring-attention hop latency.
- **Decode Context Parallelism (`--decode-context-parallel-size`)**: Distributes KV cache pages across `DCP` ranks during decode.

### Interleaved PCP (Non-MLA Models)

On non-MLA models (GQA/MHA and hybrid GDN models), `--prefill-context-parallel-size > 1` selects `InterleavedPcpShardingPlan`, which deals each step's request-major tokens round-robin across PCP ranks in chunks of `--cp-kv-cache-interleave-size` tokens for streamed PCP attention and GDN.

```bash
vllm serve Qwen/Qwen3.5-397B-A17B-FP8 \
  --tensor-parallel-size 2 \
  --prefill-context-parallel-size 4 \
  --cp-kv-cache-interleave-size 128 \
  --enable-expert-parallel \
  --language-model-only \
  --kv-cache-dtype fp8 \
  --max-model-len 65536
```

Requirements and limitations:

- `--decode-context-parallel-size` must be `1` (interleaved PCP shards KV across PCP ranks without DCP).
- `--cp-kv-cache-interleave-size` must be positive, divide `512` (the streamed attention rank-local compile token multiple), and divide the KV page size (`--block-size`). Pooled Qwen GDN hybrid models require a multiple of `16` (for example, `128` or `256`; vLLM defaults to `1`). `VLLM_KV_CACHE_LAYOUT=HND` requires a multiple of `128`, `--attention-backend CUSTOM`, and FP8 KV cache (`--kv-cache-dtype fp8`).
- Custom `--compilation-config compile_sizes` must include at least one multiple of `512` covering the maximum rank-0 local token count for the step budget (default compile sizes automatically include `512`).
- MoE models require `--enable-expert-parallel`.
- Supports data parallelism (`--data-parallel-size > 1`; multihost Ray `DP > 1` with `PCP > 1` and expert-parallel DP with `PCP > 1` fail at startup), KV connectors (`--kv-transfer-config`, including `TPURaidenConnector`), and prefill-only MTP speculative decoding (`method="mtp"`, `num_speculative_tokens=1`).
- Multimodal models require `--language-model-only` (multimodal encoder inputs are not supported).
- Does not support pipeline parallelism (`--pipeline-parallel-size > 1` is currently rejected at startup with `PCP > 1` until a TPU integration test covers multi-device pipeline stages), LoRA, pooling models, `prompt_logprobs`, the `VLLM_TPU_BLOCK_MAJOR_KV=1` bundled KV path (hybrid unified block-major pools are supported), prompt/decode boundary-crossing schedules, non-MTP or multi-token (`num_speculative_tokens > 1`) speculative decoding, or attention layers using `head_size == 64`, `sliding_window`, attention sinks, logit soft-capping, non-causal attention, or shared KV cache layers.

Memory sizing:

- KV cache sizing subtracts a per-layer peak estimate for streamed attention and GDN kernel scratch buffers (which startup memory profiling skips on an empty KV cache) via `post_profile_hbm_reserves()`. Keep standard headroom in `--gpu-memory-utilization` for compiled executables and remaining runtime transients.

### Sparse MLA (`PCP` and `DCP`)

On sparse MLA models, `--prefill-context-parallel-size > 1` selects `HeadTailPcpShardingPlan` to combine `PCP` and `DCP`. Each prefill in a step is split over the `PCP` ranks: rank `r` holds chunks `r` and `2P-1-r` of the prompt to balance causal attention. For attention, every rank gathers those prefills' KV from the `DCP`-sharded cache into a workspace. Decode requests are replicated on every `PCP` rank and run the regular `DCP` decode path.

```bash
vllm serve zai-org/GLM-5.2-FP8 \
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
- Experimental features on the sparse MLA plan. Do not support speculative decoding, LoRA, pipeline parallelism, data parallelism, multimodal inputs, pooling models, and KV connectors (`--kv-transfer-config`, including disaggregated serving and KV offloading) right now.
- MoE models also need `--enable-expert-parallel`.

Sizing:

- `TPU_PCP_KV_WORKSPACE_TOKENS` (default `1048576`): if the prefills in a step need more context tokens than this, the runner runs the step as several forwards. Must be at least `--max-model-len`. A prefill forward allocates a temporary workspace of this many tokens, reused across layers: about 0.6 GB for the MLA latents and 0.27 GB for the indexer K at the default. KV cache sizing does not reserve it yet, so leave room for it in `--gpu-memory-utilization`.
- `TPU_PCP_KV_CHUNK_TOKENS` (default `65536`): context tokens moved by each all-gather.
- Indexer K-cache layout: when `--prefill-context-parallel-size > 1`, the default `VLLM_TPU_INDEXER_KV_CACHE_MODE=sal` (`SEQ_ALONG_LANE`, 132 bytes/token at `head_dim=128`) falls back to `HEAD_ALONG_SUBLANE` (256 bytes/token), roughly doubling indexer K-cache memory per token; explicitly setting `VLLM_TPU_INDEXER_KV_CACHE_MODE=sal` raises `ValueError`.

## 6. Worker CPU Pinning After Warmup

A tpu7x host has two NUMA nodes, each with half of the chips. CPU pinning is off by default and configured under `--additional-config '{"tpu_cpu_pinning": ...}'`:

- `true` / `false`: shorthand for `{"mode": "numa"}` and `{"mode": "off"}`. Some model directories turn `tpu_cpu_pinning` on by default for their architectures; for those, `{"tpu_cpu_pinning": false}` turns it off.
- Object form: `{"mode": "off"|"numa"|"slice"|"core", "reserve": 2, "engine": "off"|"reserved"|"reserved:<node>", "migrate": false, "skip_cpus": ""}`. Unknown keys, wrong types, or invalid values fail at startup.

Modes:

- `numa`: limits every thread of each worker to the CPUs of its chip's NUMA node within the process's allowed CPU set (`taskset`, `numactl`, or cgroup cpuset is never widened).
- `slice`: partitions each node's usable physical cores (with their SMT siblings) into disjoint per-worker slices, leaving the last `reserve` cores (default `2`) free for EngineCore, the API server, and the kernel. `skip_cpus` (e.g. `"0"` or `"0-23"`) omits physical cores containing any listed CPU after cores-per-slot is fixed, shifting slices past those cores while keeping slice sizes unchanged. On multi-tenant sub-host slices sharing host CPUs without cpuset partitioning, slots are indexed across all host TPU PCI functions on the node so co-located slices choose disjoint slices.
- `core`: isolates each worker's step thread on one physical core (first CPU only, SMT sibling idle), pins other worker threads to the node's remaining CPUs (with a background watcher for newly spawned threads), and keeps EngineCore and API-server processes off all workers' step cores.

Additional options:

- `engine` (`"off"`, `"reserved"`, `"reserved:<node>"`): requires `mode: "slice"` and a multiprocess executor (unsupported with `uni`); pins EngineCore (after worker warmup) and API-server processes (at lifespan startup) to the cores left free by worker slices.
- `migrate` (`bool`, default `false`): moves each pinned worker's private pages to its chip's NUMA node via `libnuma` (`numa_migrate_pages`) and sets `numa_set_preferred` for the step thread's new allocations.

With pinning on, each worker changes thread affinity after warmup so warmup compiles still use every CPU of the host, and logs one line:

```text
CPU pin: rank 0 local_rank 0 node 0 cpus [0, 1, ...] (N threads)
```

When the node cannot be found or does not overlap the allowed CPUs, the worker logs `CPU pin skipped: ...` and stays unpinned.

With vLLM's `--numa-bind`, the worker logs `CPU pin skipped: --numa-bind is set` and keeps the binding that `numactl` gave it at launch. On TPU, `--numa-bind` also needs `--numa-bind-nodes`, because vLLM cannot detect the node of each TPU device.

---

## 7. Telemetry: Parallel Configuration at Startup

Pass `--additional-config '{"tpu_emit_placement": true}'` to record how an engine was parallelized. It is off by default. When set, the Python API server that `vllm serve` starts writes one line to its log at startup, before it accepts requests:

```text
rank_placement {"parallel": {"data_parallel_size": 2, "decode_context_parallel_size": 1, "enable_expert_parallel": false, "nnodes": 1, "pipeline_parallel_size": 1, "prefill_context_parallel_size": 1, "tensor_parallel_size": 4, "world_size": 4}}
```

The values are vLLM's `ParallelConfig` fields. `world_size` is the number of workers in one engine (`PP` x `TP` x `PCP`); data-parallel replicas are separate engines counted by `data_parallel_size` (vLLM multiplies them into `world_size` only under its external launcher), `decode_context_parallel_size` does not change `world_size`, and `nnodes` is the total node count configured for the deployment. With several API server processes, each one writes the line.

The line comes from a hook on vLLM's `build_app`, so an entrypoint that does not build that app around an engine writes nothing: `vllm run-batch`, `vllm launch render`, `vllm serve --grpc`, the Rust frontend (`VLLM_USE_RUST_FRONTEND=1`), and `--headless` hosts.
