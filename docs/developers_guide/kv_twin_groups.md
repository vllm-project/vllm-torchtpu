# KV Twin Groups (`tpu_kv_twin_groups`)

## Motivation

Hybrid models can plan dozens of identical single-layer KV cache groups. On
every scheduled request, `KVCacheManager.allocate_slots` calls each group's
single-type manager across four `KVCacheCoordinator` loops:

- `remove_skipped_blocks`
- `get_num_blocks_to_allocate`
- `allocate_new_blocks`
- `cache_blocks`

Managers of one twin class (exact same manager class, full `kv_cache_spec`,
scalar settings, and `block_pool`) receive the same arguments and hold the same
per-request state, so they make the same decision. During decode steps, that
decision is almost always "nothing to do" (no block boundary crossed and no
window block expired).

## Design and Invariants

When `--additional-config '{"tpu_kv_twin_groups": true}'` is set:

1. **Allowlisted manager types**: Only exact `FullAttentionManager` and
   `SlidingWindowManager` instances are eligible to be twinned. Subclasses
   (such as `RSWAManager`, `SparseSlidingWindowManager`, or `HiSparseHostManager`)
   and other manager types (`MambaManager`, etc.) stay in singleton classes and
   are never skipped.
2. **Strict equivalence and pool monitoring**: Managers belong to the same
   class only when their exact class, full `kv_cache_spec`, scalar manager
   attributes (excluding `kv_cache_group_id`), and `id(block_pool)` match.
   Every distinct `block_pool` across all managers is instrumented for mutations
   and prefix-cache hash-map updates (`insert`, `pop`, `reset_prefix_cache`).
3. **Zero-overhead bailout**: Classes and contiguity are checked before any
   wrapper is installed. Models with zero KV groups or no class containing at
   least two managers return without wrapping the coordinator or block pools.
4. **Representative-first execution**: In the four coordinator loops, each
   class runs its representative (first group) first. If the representative
   made no state change for the request (same block list length/tail, same
   counting dict/set version, same pool mutation counter, same list lengths,
   and empty `allocate_new_blocks` result), its twins are skipped and
   `get_num_blocks_to_allocate` multiplies the representative's answer by the
   class size. Prefix-hit queries (non-empty `new_computed_blocks`) and all
   other coordinator paths (`free`, hit lookups, etc.) run untouched.

## Upstream Tracking

Tracked upstream in [vllm-project/vllm#77248](https://github.com/vllm-project/vllm/pull/77248).
The local patch in `src/vllm_torchtpu/core/kv_twin_groups.py` will be removed
once the pinned vLLM version includes native twin-group skipping.
