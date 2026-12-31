# KV Twin Groups (`tpu_kv_twin_groups`)

## Background

Hybrid models (e.g., attention + sliding-window attention, or attention + Mamba
via `_get_packed_kv_cache_groups`) can produce multiple `HybridKVCacheCoordinator`
groups with identical `FullAttentionManager` or `SlidingWindowManager`
configuration, `kv_cache_spec`, scalar settings, and `block_pool`. On most
decode steps, `remove_skipped_blocks`, `get_num_blocks_to_allocate`,
`allocate_new_blocks`, and `cache_blocks` are no-ops for a running request, yet
each twin group repeats the same Python manager call. Because the shared replay
dispatcher takes a per-leader state snapshot on every call, host microbenchmarks
on vLLM v0.34.0 (B=128) break even at about 32 twin groups per class and are
slower below that threshold.

## Design

`src/vllm_torchtpu/core/kv_twin_groups.py` is opt-in via
`--additional-config '{"tpu_kv_twin_groups": true}'` (default `false`, excluded
from the compile cache key because it is host-only).

1. **Per-engine lifecycle (`patch_scheduler_for_twins`)**: Registered once in
   `patch_registry.py` (`_ENGINE`). It wraps `Scheduler.__init__`
   unconditionally and, after `orig_init` (so connector pool bindings such as
   `TPUConnector.bind_gpu_block_pool` run first), calls
   `install(self.kv_cache_manager.coordinator)` only when
   `enabled(vllm_config)` is `True`. Disabled and enabled engines in the same
   process or across forks remain completely isolated.
2. **Separate eligibility, shared dispatcher (`core/kv_coord_replay.py`)**:
   `eligible_twin_groups` identifies classes of two or more exact
   `FullAttentionManager` or `SlidingWindowManager` instances matching
   `(type(m), type(spec), spec_fields, id(block_pool), scalar_attrs)` (excluding
   `kv_cache_group_id`), and passes them to
   `kv_coord_replay.install_for_coordinator`. A single `_Plan` owns the four
   coordinator hooks for both Mamba align groups (`#3999`) and
   FullAttention/SlidingWindow twin groups (`#4851`), without shrinking
   `single_type_managers` or mutating `block_pool` attributes.
3. **Exactness**: During the leader's call, `_CountingPool` intercepts any
   non-scalar / non-null-block access to `block_pool` (including `free_blocks`
   under shared prefixes where `ref_cnt > 1` and `cache_partial_block` for
   partial-tail caching), and `_Plan.decide` verifies per-request and global
   state before skipping followers.

## Upstream Tracking

Tracked upstream in [vllm-project/vllm#77248](https://github.com/vllm-project/vllm/pull/77248).
Remove this patch once the pinned vLLM includes native twin-group skipping.
