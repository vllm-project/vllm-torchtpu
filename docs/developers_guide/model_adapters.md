# Model adapters

A model adapter lets one model directory own the per-step model inputs, the
dummy/profile forward and the KV cache of `TPUModelRunner`, without copying
the runner. The interface is in `src/vllm_torchtpu/runner/model_adapters.py`.
It is off by default: with no registration, `select_model_adapter` returns
`None` and every runner, KV cache and worker path is unchanged.

No adapter is in this tree yet; `models/qwen3_vl/hooks.py` registers bare
hooks for its opt-in features. The CPU tests in
`tests/runner/test_model_adapters.py` use stubs to run the runner branches.

## Registration

A model directory calls `register_model_adapter(architectures, factory,
setup=None, *, connector_side_bytes=None)` from its registration hook.
`architectures` is a collection of architecture names (a bare string, an empty
collection, an empty name or a non-callable `factory`, `setup` or
`connector_side_bytes` raises). If a different factory is registered for the
same architecture, it replaces the earlier one with a warning.

- `setup(vllm_config)`, if given, runs first thing in
  `TPUModelRunner.__init__` for that architecture, for what the model needs
  registered before the runner builds (its proposer, compile key or shared
  feature plan).
- `connector_side_bytes(vllm_config, kv_cache_config)`, if given, returns the
  bytes per KV block, on each rank, of the buffers that `connector_kv_caches`
  returns. The host KV store sizes its blocks from it in the scheduler and in
  every worker, before the model allocates the buffers. The runner raises
  `ValueError` when the buffers it registers take other bytes per block. It
  may read only fields that every process sees with the same value, as
  `SharedFeatures` requires. `cache_config.block_size` isn't one: the engine
  core may lower it to the smallest prefix-cacheable group block before it
  builds the scheduler.
- `TPUModelRunner.load_model` calls `factory(runner)` for
  `model_config.architecture`, before weight loading. The factory returns one
  of:
  - a `ModelAdapter` subclass instance: the adapter owns the step inputs and
    the KV cache (the contract below) and its hooks apply;
  - a bare `ModelHooks` instance: `runner.model_adapter` stays `None`, the
    runner keeps its own inputs and cache, and only the hook points below
    apply;
  - `None`: the ordinary path for this configuration.

  A result of another type raises `TypeError`.

`runner.model_hooks` is always set: `ModelHooks()` (every hook a no-op) with
no registration or a `None` result, so the call sites do not branch.

## Contract

| Hook | When the runner calls it | What the adapter does |
| --- | --- | --- |
| `bind_model(model)` | Once, after the target model loads. | Binds the model (for example, builds its cache object). |
| `get_kv_cache_spec()` | From `KVCacheManager.get_kv_cache_spec`. | Returns `dict[str, KVCacheSpec]` mapping each layer name that needs a cache to its vLLM KV cache spec. On vLLM v0.34, the manager forwards this dict directly to vLLM's KV cache planner. |
| `initialize_kv_cache(config)` | From `KVCacheManager.initialize_kv_cache`, in place of the ordinary allocation. | Allocates the cache and sets `runner.kv_cache_config` (to `config`), `runner.attn_groups`, `runner.kv_caches`, the input batch block tables and any mamba slot state. The manager sets `runner.empty_slot_mappings` before the call and checks the first three right after it. Returns the live named buffers; it may return `None` only when no KV connector is configured. The manager stashes the returned buffers for `register_kv_connector_caches()` (called after warmup compilation by default, or right after `initialize_kv_cache` returns when `additional_config["tpu_defer_kv_connector_init"]` is `False` or under `VLLM_ELASTIC_EP_SCALE_UP_LAUNCH`) and precompiles the placeholder-token substitution (`_precompile_substitute_placeholder_token`) unless `enforce_eager` is set. |
| `begin_step()` | Once per `execute_model` step, after request reordering. | Returns the token store that every snapshot of the step carries. |
| `prepare_inputs(snapshot)` | Once per forward chunk, with a `ModelInputSnapshot`. | Returns the model kwargs of the chunk; the runner passes them to the model through `_forward_model_with_kwargs`, not `forward_model`, so a runner that overrides `forward_model` is rejected at load. |
| `dummy_run(num_tokens, num_reqs, profile_prefix, dp_lockstep=..., through_handoff=...)` | From `_dummy_run` (profiling, warmup, DP lockstep chunks, and PP hand-off warmup when `supports_pipeline_parallel` is `True`). | Runs the dummy forward on its own cache layout. Returns the wall time in ms when profiling. When `supports_pipeline_parallel` is `True`, `_dummy_run` returns before the runner's own hand-off code, so the adapter must call `_pp_handoff.start_forward` and `end_forward` on every stage when `through_handoff=True`, and must feed stand-in intermediate tensors on later stages in non-handoff dummy runs. |
| `bind_draft(drafter)` | Optional. After the async drafter loads. | Binds the draft model layers. The default does nothing. |
| `precompile_fused_inputs(paddings, rows_options)` | Optional. In `capture_model`, after the backbone. | Precompiles the adapter input programs. The default does nothing. |
| `build_attention_metadata(ctx, num_reqs_padded)` | Optional. Start of `_build_attention_metadata`, from `_prepare_inputs` (each step chunk) and the EAGLE drafter's `_build_draft_attn_metadata` (draft walks). Not from `_dummy_run` (which calls `dummy_run` first) nor DFlash (`build_attention_metadata_for_layers`). | Returns every layer's metadata, or `None` (the default) for the runner's own group walk. Owned metadata skips `stage_block_table_uploads` and `AttentionMetadataBuilder.build`, so when `ctx.unified_mamba_state_indices` is a list (unified pool with spec decode) the adapter appends each mamba group's per-request state block ids, which the runner reads after the forward. TODO: removed once each piece of the Qwen3.8 adapter's metadata logic (#3567) is ported into the shared walk as a default-off `SharedFeatures` field (one PR per piece, each with an A/B) and no adapter overrides this hook. |
| `kv_cache_memory_budget()` | Optional. In `TPUWorker.determine_available_memory`. | Returns the KV cache bytes if the adapter sizes its cache itself, else `None` (the default). A number replaces the measured budget; the adapter is responsible for leaving room for anything its configuration needs (including `runner.pp_handoff_hbm_reserve_bytes()` under pipeline parallelism). |
| `supports_pipeline_parallel` | Class attribute (default `False`). Checked in `_check_model_adapter_support` and `_dummy_run`. | Opts the adapter into `pipeline_parallel_size > 1` and `dummy_run(..., through_handoff=True)`. |

## Hook points (`ModelHooks`)

`ModelHooks` (`src/vllm_torchtpu/runner/model_adapters.py`) holds the
runner's generic hook points; `ModelAdapter` subclasses it. Each hook is named
for where it runs, never for a model, and its default leaves the runner's own
path unchanged. A model overrides only the hooks it needs, in its
`models/<model>/experimental/` directory.

| Hook | Call site | Default | Limits |
| --- | --- | --- | --- |
| `on_load(runner)` | Last step of `load_model` (target, draft and samplers loaded). | No-op. | Runs on every rank. |
| `profile_in_warmup(runner)` | `profile_run`, around the compile that sizes the KV cache. | `False`: the compile runs outside a `shape_variants.warmup()`, so a token-count branch takes its small-bucket side. | `True` for a model whose largest bucket serves on a branch that needs more HBM. |
| `before_capture(runner)` | Start of `capture_model`, once the token buckets are final, before the stock precompile. | No-op. | Also runs with `enforce_eager`. |
| `after_warmup(runner)` | End of `capture_model`; every later step serves real requests. | No-op. | Also runs with `enforce_eager`. |
| `try_forward(runner, inputs)` | Start of `forward_model`, with its arguments as `ForwardInputs`. | `None`: the stock model forward. | A result `(hidden_states, aux_hidden_states)` replaces the forward, so it must have the stock shapes and layout. |
| `on_kv_cache_config(runner, kv_cache_config)` | `initialize_kv_cache`, after the prefill checkpoint units are set, before the cache is allocated. | No-op. | Must not allocate the cache; a `ModelAdapter` does that in `initialize_kv_cache`. |
| `kv_cache_budget(runner, available)` | `TPUWorker.determine_available_memory`, after the HBM reserves and an adapter's `kv_cache_memory_budget`, before the minimum across EP/DP engines; also `KVCacheManager._available_kv_cache_hbm` for the block-count override paths. | `available`: the whole measured budget. | Returns the bytes the KV cache may take. A model that keeps per-block state outside its KV cache spec (buffers addressed by the block table, which it allocates itself, for example in `on_kv_cache_config`) returns less, so the blocks sized from the budget leave room for that state. The worker logs a budget the hook lowers. |
| `connector_kv_caches(runner)` | `KVCacheManager._register_kv_connector`, when a KV connector is configured; `TPUModelRunner._update_states`, when the scheduler copies KV blocks; `KVCacheManager.initialize_kv_cache`, which checks one row per KV block and, with prefix caching on, warms the copy. | `{}`. | Per-block side buffers (first dimension: the KV block count), keyed by names no KV cache layer uses. The runner copies their rows with the KV blocks that the scheduler copies (copy-on-write of a partial prefix-cache hit). Only `TPURaidenOffloadingConnector` saves and loads them with their blocks, and only for a multi-shape KV layout (MLA caches of two geometries, or `SharedFeatures.sparse_mla_kv_arrays_multi_shape`), which it registers array by array. Any other connector (P/D included), a layout of one array per block, pipeline parallelism and `staging_blocks` raise. A model that returns any registers `connector_side_bytes`, so the host store sizes its blocks with them within `cpu_bytes_to_use`. |
| `sample_verify_chunk(runner, chunk)` | Top of `_sample_spec_verify_chunk`, with its arguments as `VerifyChunk`. | `None`: the stock rejection sampler. | A result is the chunk's `[num_reqs, 1 + K]` selected tokens. When `chunk.mamba_indices` is set (the verify loop of `sample_tokens`), a result may instead be `(tokens, read_offsets)`, when the model's verify program also wrote the chunk's post-verify mamba read offsets: `sample_tokens` then uses these offsets and skips its own read-offset update (`_update_mamba_slot_read_offsets`). A model that samples a non-greedy chunk itself takes the runner's sampling parameters and random draws, in the runner's order, from `runner/spec_verify_inputs.py` (`verify_inputs`; `warm_verify_inputs` for its `precompile`), so its tokens match the stock verify for the same seed. |
| `verify_logits(runner, scheduler_output, hidden_states, logits_indices, md=None, cur_start_idx=0, cur_end_idx=0)` | `execute_model`, for each spec-verify chunk, with the chunk's spec-decode metadata `md` and its input-batch rows `[cur_start_idx, cur_end_idx)`. | `None`: the stock logits. | Not called for top-tokens or distributed-sampling chunks, nor in a step where a request asks for logprobs (`gather_logprobs` reads the stock logits). A result that is not stock logits needs a `sample_verify_chunk` that reads it. Under data-parallel lockstep, an idle engine's `_dummy_run` issues `compute_selected_logits` for the step, so a result must come from the same TP collective as `compute_selected_logits`, or the busy and idle engines wait on different collectives. |
| `precompile(runner)` | `capture_model`, after the stock spec-decode precompiles (after the stock passes without an async drafter), inside `_precompile_timed` (no_grad). | No-op. | Not called with `enforce_eager`. Runs after the KV cache is sized: programs warmed here keep HBM that the KV budget does not subtract, so measure HBM after `capture_model` when a model adds programs here. |
| `warmup_failure_is_fatal(runner, exc, *, will_retry=False)` | The spec-decode real warmup (`_warmup_spec_decode`), when a synthetic step raises: one request (`_warmup_one_spec_request`) or a batched decode/mixed step (`_warmup_spec_batch`). | `False`: the failure is logged and that warmup is skipped. | `True` re-raises after the synthetic requests are torn down. `will_retry` is `True` on a one-request warmup's first attempt, which is retried once. Never called when the spec warmup does not run (`SPEC_WARMUP=0`, `enforce_eager`, no async drafter, a non-empty batch) or for a request size the KV cache has too few blocks for. |
| `skip_verify_precompile(runner)` | `capture_model` with an async drafter, before the stock rejection-sampler verify warm-up. | `False`: the stock verify warm-up runs. | A predicate only: `True` skips the stock verify warm-up, and the model warms the verify programs its steps run in `precompile`. The top-tokens verify warm-up runs whenever `_greedy_head_owner` is set, whatever the hook returns. |
| `get_model_all_reduce(runner)` | `load_model`, once the model and its drafter are loaded (`_install_model_all_reduce`). | `None`: vLLM's all-reduce. | A result is a `tpu_communicator.ModelAllReduce`: every rank's `setup` must accept it, else no rank installs it. The hook must give the same answer on every rank. The TPU compile cache key includes the installed class. |

## Model-owned KV caches (`TpuOwnedKVCache`)

A layer outside vLLM's built-in attention classes can declare its own KV cache
by subclassing `TpuOwnedKVCache`
(`src/vllm_torchtpu/layers/adapter/owned_kv_cache.py`, a subclass of
`AttentionLayerBase`):

- Implement `get_kv_cache_spec(vllm_config) -> KVCacheSpec | None` to declare
  the layer's KV cache spec on vLLM v0.34.
- Leave `kv_cache_shape(num_blocks)` at its default (`None`) to let
  `normalize_kv_cache_specs_for_tpu` normalize the spec and let the attention
  backend derive the allocated tensor shape. An integer `MLAAttentionSpec`
  cannot use this default and must override `kv_cache_shape()`, since
  `get_kv_cache_spec` raises `ValueError` when it is left at `None`.
- Override `kv_cache_shape(num_blocks) -> tuple[int, ...]` to bypass
  normalization and allocate an exact tensor shape. The spec must then be an
  `MLAAttentionSpec`, the unified KV block pool must be off, the leading axis
  must be `num_blocks`, the spec's page size must match `kv_cache_shape(1)`,
  and all layers sharing a KV cache group must return the same shape.
  `TpuOwnedKVCache` is not supported in models with Mamba layers.

## Sparse MLA KV layouts (`SparseMLAKVLayout`)

A sparse MLA layer can declare how its KV cache differs from pages of whole
blocks over the whole context. Its class lists `SparseMLAKVLayout`
(`src/vllm_torchtpu/runner/model_adapters.py`) as a base and sets three
attributes:

- `kv_token_shards`: the TP ranks that split the layer's cache by token. A
  rank's page then holds 1/n of a block. 0 keeps pages of whole blocks.
- `kv_shard_page_tokens`: with `kv_token_shards`, the tokens a rank's page
  holds. A block must be `kv_token_shards x kv_shard_page_tokens` tokens,
  else the spec pass raises.
- `kv_sliding_window`: the tokens the layer keeps. vLLM gives the layer a
  sliding-window group, which needs the hybrid KV cache manager. None keeps
  the whole context.

The runner publishes the page the layer allocates. It raises when it would
pin one page size for every attention layer, because that page would drop
the declared split or window.

## Supported configurations and limits

`TPUModelRunner._check_model_adapter_support` runs in `load_model` and raises
`NotImplementedError` before weight loading for a configuration that is not
supported. An adapter supports:

- one pipeline stage by default, or pipeline parallelism (`pipeline_parallel_size > 1`) when the adapter sets `supports_pipeline_parallel = True`,
- no LoRA,
- text-only inputs (no multimodal inputs),
- no speculative decoding, or speculative decoding through an EAGLE-style
  async hidden-state drafter only (`spec.use_eagle()`, which includes DFlash),
  without adaptive verification.

`_dummy_run` also raises `NotImplementedError` for a decode-shaped profile
(`profile_decode_query_lens`), or for a pipeline hand-off (`through_handoff`)
unless `supports_pipeline_parallel = True`.

## Testing plan

- CPU: `tests/runner/test_model_adapters.py` covers registration, selection in
  `load_model`, the configuration check, the KV cache delegation and its state
  check, the dummy run delegation and the precompile call.
  `tests/runner/test_model_hooks.py` covers the registration checks, `setup`,
  a bare `ModelHooks` result and each hook point at its call site (for
  `warmup_failure_is_fatal`, a registered override at
  `_warmup_one_spec_request`). `tests/distributed/test_tpu_communicator.py`
  covers `get_model_all_reduce` at its call site and the install of its
  result. `tests/runner/test_tpu_runner.py` covers
  `warmup_failure_is_fatal` at its other call sites: the batched step
  (`_warmup_spec_batch`) and the retry in `_warmup_spec_decode`.
  `tests/runner/test_kv_save_nan_check.py` runs `execute_model` through the
  adapter path over two chunks, and `tests/worker/test_tpu_worker.py` covers
  the adapter KV budget and `kv_cache_budget`; `tests/runner/test_kv_cache_manager.py`
  and `tests/runner/test_kv_cache_block_copies.py` cover `connector_kv_caches`.
- TPU CI: the first in-tree adapter lands in its model directory
  (`src/vllm_torchtpu/models/<model>/experimental/`) together with an
  end-to-end TPU CI test of that model, which runs every hook above on a TPU
  device. Until then, only the CPU stubs run these branches.
