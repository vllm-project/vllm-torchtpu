# Hash-unit prefix hits under DCP inside the model

`SharedFeatures.internal_dcp_fine_prefix` (off by default; a model directory turns it on) lets a hybrid model hit the prefix cache at the hash block when one of its KV groups splits tokens over ranks inside the model. Code: `src/vllm_torchtpu/core/internal_dcp_fine_prefix.py`.

## Layout

A model that splits its main-KV group over D ranks inside the model gives that group (and any other token-split group) a block of D*B tokens, while the Mamba "align" group keeps B. vLLM sees a decode context parallel size of 1, so the scheduler block is D*B and the hash block is B. Upstream enables partial hash hits for this layout only under its own DCP (`dcp_world_size > 1`), so without the feature every hit rounds down to D*B tokens.

## What the patch does

- **Alignment, once**: a wrapper of `resolve_cache_hit_alignment_tokens` returns the hash block when upstream's DCP conditions hold with the DCP factor taken from the blocks (`partial_hash_hits_enabled(groups, B, D, managers)`), prefix caching is on, vLLM's DCP and PCP sizes are 1 and there is no KV connector (connectors consume block hashes at block granularity). The engine core writes the result into every `kv_cache_config.cache_hit_alignment_tokens`, so the scheduler's managers and the workers (GDN prefill checkpoints) use the same value.
- **Coordinator**: `HybridKVCacheCoordinator` turns partial hash hits on when the resolved alignment is the hash block. Upstream then probes the hash boundaries inside a D*B block, registers the prompt-tail partial entry and copies a partially hit block on write. The runner applies those copies page-locally on every rank; each rank's page holds that rank's rows of the block.
- **Prefill split**: for such a scheduler the Mamba-aligned prefill split keeps the Mamba block, so a hit at an odd multiple of B does not end the next chunk at the next D*B boundary.
- **Sequence tail** (`internal_dcp_fine_prefix_seq_tail`): at request free, also register partial entries at the hash boundaries inside the request's last D*B block (largest first, because `BlockPool.cache_partial_block` drops a block's hashes when a new entry is larger than its primary one). A later turn that resumes past the previous output can then hit inside that block. On vLLM v0.35+, `MambaManager` retains the latest decode-crossed boundary on free even when `prefix_cache_retention_interval` is `0`, so sequence-tail registration can raise the hit to that latest boundary at `0`; hitting earlier intermediate decode boundaries still requires a non-zero `prefix_cache_retention_interval`.

## Removal

Both fields go once vLLM's DCP hybrid coordinator hits at the hash unit for this layout ([vllm#71725](https://github.com/vllm-project/vllm/issues/71725)).
