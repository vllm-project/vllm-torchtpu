# Hybrid Prefix Caching

A prefix-cache hit on a hybrid model (attention plus Mamba-style recurrent
layers such as GDN or short conv) needs two things at the same token
boundary: the attention KV of the prefix and the recurrent state block saved
exactly at that boundary (Mamba cache mode `"align"`). Two engine-core
patches in `vllm_torchtpu/core/` keep the two halves consistent. Both are
host-only scheduler bookkeeping and change no compiled program.

## Mamba checkpoint retention

`core/mamba_checkpoint_retention.py`, off by default. A model directory turns
it on with the `mamba_checkpoint_retention` shared feature
(`model_features.SharedFeatures`):

| Value | Behaviour |
| --- | --- |
| `"off"` | vLLM's behaviour. |
| `"own"` | A request holds every checkpoint it publishes until it is freed. |
| `"own_and_hit"` | Also holds every hashed state block that leaves its block table, including the checkpoint it resumed from. |

The pinned vLLM release has two problems here
([vllm-project/vllm#61281](https://github.com/vllm-project/vllm/issues/61281)):

1. A request publishes its prompt checkpoint (the replay boundary) while it
   prefills, and `MambaManager.remove_skipped_blocks` frees that block as
   soon as the state column moves past it, at decode start. The checkpoint
   enters the LRU free queue long before the request's attention KV (freed
   when the request finishes). Under memory pressure it is evicted first, and
   all of the session's still-resident KV becomes unusable for the next turn.
2. `KVCacheCoordinator.free` frees the request's blocks group by group, so the
   first group in the config lands at the evict-first end of the queue and
   one group's whole range is evicted before any block of the next. A hit
   needs every group, so evicting the first few blocks strands the rest.

With the feature on:

- The worker emits align-mode `MambaSpec`s as `RetainedCheckpointMambaSpec`,
  which vLLM's `KVCacheSpecRegistry` maps to `RetainedCheckpointMambaManager`.
  The manager pins checkpoints until the request is freed instead of
  releasing them when the state column moves on. It pins only under
  `prefix_cache_retention_interval=0`, where a request publishes only its
  replay boundaries; with dense or interval retention it behaves like
  `MambaManager`.
- `patch_mamba_checkpoint_free_order` frees a request's blocks position by
  position across groups (by block end token, so groups with different block
  sizes interleave correctly), tail first, with the state blocks after all
  attention blocks and the pinned checkpoints last, older boundary first. A
  session is then evicted from its tail (output KV past the last checkpoint)
  toward its head, and a checkpoint never leaves before the KV it needs.

The cost is up to one more state block per retained checkpoint and state
group for the lifetime of each request, and a different eviction order.

Without `"own_and_hit"`, the checkpoint a request resumed from goes to the free
queue as soon as the state column passes it (on a producer, at the latest
when the request finishes), ahead of the KV it serves. A turn that ends in
the previous turn's block publishes no checkpoint of its own, so that early
checkpoint is the chain's only one.

## Divergent hybrid hits

`core/divergent_hybrid_hits.py`, always installed. When a KV connector
restores recurrent state with every load
(`supports_divergent_local_hybrid_hits`), the pinned vLLM release reports the
local hit of one reference full-attention group
(`KVCacheManager.get_computed_blocks_for_connector`) and lets the connector
supply the rest. That is right for a model with one full-attention group. A
model can have several with different specs (per-layer KV with different
block sizes, compressed keys, a draft model's KV). Eviction can stop them at
different depths; a lagging group would then get fresh, never-written blocks
for the gap between its own hit and the reference's, because the connector's
load starts at the reference hit: wrong KV, not a crash
([vllm-project/vllm#66131](https://github.com/vllm-project/vllm/issues/66131)).

For a hybrid model with more than one full-attention group the patch:

- takes the local hit as the shortest per-group hit over every
  full-attention group (each is downward-closed and aligned to the scheduler
  block, so the minimum is a boundary every one of them holds);
- adopts no recurrent-state blocks unless every state group holds a state
  exactly at that boundary (then the hit is convergent); otherwise the
  connector's load supplies the state;
- keeps the hit strictly below the connector's published extent
  (`kv_transfer_params["num_tokens"]`), so a divergent hit leaves the
  connector at least one token to load.

Models with a single full-attention group, and models with a prefix-cacheable
group that is neither full attention nor Mamba (a sliding window or chunked
local attention, whose hits are not downward-closed), keep vLLM's lookup.
