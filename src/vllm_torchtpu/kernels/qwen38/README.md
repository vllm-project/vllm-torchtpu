# qwen38 kernels

Model forward: `fast.py` (prefill), with `DESIGN.md` for the layout. The subpackages
below started as copies of other vLLM TPU kernels and have since been changed heavily
for this model (fixed configuration, single code path, new fused paths). They take all
settings as arguments and import no torch or vLLM.

| module | what it does | started from |
|---|---|---|
| `qsa_select/streamindex_topk/` | StreamIndex: indexer scoring over the paged indexer cache, top-k on SparseCore | `deepseek_v4/streamindex_topk/` |
| `qsa_select/sparsecore_topk.py` | exact unsorted top-k of f32 score rows on SparseCore, with prefilter floors | `deepseek_v4/sparsecore_topk.py` |
| `qsa_select/indexer_components.py` | bf16 indexer-key reads and completed-group schedule for StreamIndex | qwen4_exp development kernels (not in main) |
| `qsa_select/dcp_merge.py` | exact global top-k from a DCP pair's two local top-k lists (TensorCore) | qwen4_exp development kernels |
| `qsa_select/sc_bitset.py` | per-query-block selection bitsets on SparseCore | new |
| `qsa_attention/block_sparse_gqa_prefill.py` | gated block-sparse GQA prefill over paired fp8 KV pages | qwen4_exp development kernels |
| `qsa_attention/qsa_compact.py` | attention over the gathered union of selected groups, for scattered selections | new |
| `qsa_attention/packed_kv.py` | strided loads of fp8-in-u32 KV words | `experimental/batched_rpa/utils.py` |
| `moe/` | fused expert-parallel MoE: fp8 row all-gather, grouped expert FFN, results pushed to token owners | `experimental/adaptive_fused_moe/` |
| `tpu_info.py` | TPU device record that also works on CPU compile hosts | new |

`moe/` changes from its origin: layer-stacked weights indexed by a scalar layer; fp8
weights with per-output-channel scales; a dense u32 wire (rows packed `[rows * 5, 128]`,
so a run of rows is one DMA chunk); the shard_map body runs inside the caller's
shard_map; combine is `moe_combine.py`.
