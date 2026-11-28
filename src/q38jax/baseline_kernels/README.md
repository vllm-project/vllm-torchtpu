# Kernels copied from the q38mm baseline tree (job j-a962ec31)

Source: the baseline vllm-torchtpu fork at commit 7e0a5df85413eefa3f9084ed21be240bce41c2fc plus its
uncommitted working-tree changes (the code the job ran), `src/vllm_torchtpu/kernels/`:

| here | source |
|---|---|
| sparsecore_topk.py | deepseek_v4/sparsecore_topk.py |
| streamindex_topk/{streamindex_topk,metadata,bref_override,config,components,topk_backend,dcp_sc_compact}.py | deepseek_v4/streamindex_topk/ |
| indexer_components.py | qwen4_exp/indexer_components.py |
| block_sparse_gqa_prefill.py | qwen4_exp/block_sparse_gqa_prefill.py (PAIRED_PAGE_VMEM_MIB inlined from prefill_tiles.py) |
| fused_dcp_blocks.py, dcp_select.py, rounding.py | qwen4_exp/ |
| rpa_utils.py | experimental/batched_rpa/utils.py |
| envs.py | new: the env knobs these read, defaulting to the job's values (rank_env.json) |

Edits: imports made package-relative (no torch / vllm / vllm_torchtpu), loggers are stdlib logging,
`indexer_kv_layout` uses its no-envs defaults. Kernel code is unchanged.

Not copied: the KV / compressed-key write kernels (kv_write_prefill.py, compressed_write.py). q38jax
chunks start and end on DCP page pairs (c0, T multiples of 1024), so each device's writes are one
dynamic_update_slice (fast.qsa_local).
