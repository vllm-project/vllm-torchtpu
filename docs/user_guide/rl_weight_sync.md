# RL Weight Sync

`vllm-torchtpu` exposes a declarative `weight_mapping` protocol under `vllm_torchtpu.weight_sync` so an external RL trainer or orchestrator can inspect a rollout worker's live post-`process_weights_after_loading()` (post-PWAL) parameter layout and install converted weights directly into existing `nn.Parameter` buffers without re-running `load_weights()` or PWAL.

## Workflow

1. **Query the manifest** from the rollout engine once after initialization:

   ```python
   manifests = llm.collective_rpc("get_weight_mapping_manifest")
   manifest_json = manifests[0]
   ```

2. **Convert weights** on the trainer or orchestrator side from Hugging Face format to the worker's post-PWAL layout using `vllm_torchtpu.weight_sync.from_hf(manifest_json, hf_weights)` (or a trainer-side manifest executor).
3. **Pause generation and clear the prefix cache** (see [Caller Duties](#caller-duties)).
4. **Install weights** into the live worker parameters:
   - **High-bandwidth Raiden (`tpu_sync`) path:** configure `weight_transfer_config=WeightTransferConfig(backend="raiden")` and drive vLLM's `WeightTransferEngine` lifecycle (`init_weight_transfer_engine` → `start_weight_update` → trainer D2H+H2H → `update_weights({"uuid": uuid})` → `finish_weight_update`).
   - **Local / file-based test & debug path:** serialize converted CPU tensors to a `.safetensors` file and invoke `llm.collective_rpc("apply_converted_weights", args=(weights_path, manifest_json))`. Because `from_hf()` / `execute_manifest()` returns non-contiguous `permute` views for transposed weights and shared tensors for `tied_keys` pairs, callers must remove the `tied_keys` alias entries (the second key of each `[primary_key, alias_key]` pair) and call `.contiguous()` on each tensor before calling `safetensors.torch.save_file`.

## Raiden (`tpu_sync`) Weight Transfer Engine

`TpuPlatform.check_and_update_config()` registers `RaidenWeightTransferEngine` under backend name `"raiden"` in `vllm.distributed.weight_transfer.WeightTransferEngineFactory` and validates `tpu_raiden_rl_*` keys in `additional_config` at startup. When `weight_transfer_config=WeightTransferConfig(backend="raiden")` is set, `TPUWorker.load_model()` instantiates the engine automatically.

### Call Order

**Startup (once per rollout engine):**

1. `get_weight_mapping_manifest()` — fetch the JSON layout manifest for trainer-side conversion.
2. Optionally `get_weight_mesh_shapes()` — read-only `{parameter_name: mesh_shape}` for every bindable weight (from the manifest, without binding Raiden), so the trainer can align its sharding before Round 0.
3. `init_weight_transfer_engine(init_info)` — bind live post-PWAL TPU `nn.Parameter` buffers to `tpu_sync.WeightSynchronizer` (`init_info` accepts optional `job_name`, `worker_index`, `parallelism`, `auto_h2d`, `bind_ip`, `verify_weights`, `delta_layers`).
4. `get_weight_transfer_metadata()` — fetch per-worker `WorkUnitMetadata` (NUMA-local NIC endpoints and variable shard specs) for trainer rendezvous. With delta sync on, one extra `<name>#delta_patch` variable per delta-encoded weight is published after the weight variables.

**Per RL weight-update step:**

1. Pause generation on the rollout engine and clear the prefix cache by calling `llm.reset_prefix_cache(reset_connector=True)` and verifying that it returns `True` (see [Caller Duties](#caller-duties)). `start_weight_update()` keeps the TPU KV cache allocated for in-place updates, so prefix-cache blocks from old weights remain valid unless the caller explicitly clears them.
2. `start_weight_update()` — checks that all bound parameter storage pointers are unchanged before opening the session (if pointer drift occurred, this raises before the session opens so the caller can re-run `init_weight_transfer_engine` and retry without restarting the worker).
3. Run trainer-side D2H + H2H transfer with a unique integer `uuid` in `(0, 2**64)`.
4. `update_weights(update_info)` — accepts either a single `{"uuid": uuid}` dict or a per-rank list of dicts indexed by `data_parallel_index * world_size + rank`. Waits for transfer completion, triggers explicit H2D when `auto_h2d=False`, runs whole-device synchronization (`synchronize_device()`), and optionally computes per-worker L1 checksums when `verify_weights=True` (readable via `get_weight_transfer_checksums()`). Receiver-side round timings are exposed via `get_weight_transfer_metrics()`.
5. `finish_weight_update()` — closes the session. Refuses to close after a failed `update_weights()`. Also refuses to close if `update_weights()` never ran while `auto_h2d=True` (since `tpu_sync` may already have written live parameters out of band); pre-H2D aborts without `update_weights()` are permitted only when `auto_h2d=False`.
6. Resume generation.

**Teardown:**

- Call `shutdown_weight_transfer_engine()` to release Raiden communicators without stopping inference (rejected while a weight-update session is active). `TPUWorker.shutdown()` also releases the engine automatically.

### Raiden Configuration & Limits

- **Runtime defaults:** Set `tpu_raiden_rl_auto_h2d`, `tpu_raiden_rl_parallelism`, `tpu_raiden_rl_bind_ip`, and `tpu_raiden_rl_verify_weights` in `--additional-config` (see [Environment Variables — Section 8](../reference/env_vars.md#8-rl-weight-synchronization)); all four are validated at startup and excluded from the TPU compile cache key.
- **NIC allowlist:** `TPU_RAIDEN_DATA_NICS` is forwarded to Ray workers via `TpuPlatform.additional_env_vars` and read directly by native `tpu_sync`.
- **Single-axis sharding:** Raiden supports at most one sharded axis per bound parameter (`tp`, or full-slice `ep` over `dp * tp`, or replicated). Multi-axis sharding or partial-slice EP raises `NotImplementedError`.
- **Delta weight sync (opt-in):** Pass `init_info["delta_layers"] = {name: {"capacity": int, "trainer_shards": [int, ...]}}` to transfer delta patches instead of dense tensors for the named weights. `name` must be the exact bound parameter name (as in `get_weight_mesh_shapes()` / metadata `variables[].name`); `capacity` and `trainer_shards` (one entry per dimension) must match the trainer. Patch buffers live in pinned host memory (not TPU HBM) and hold only this worker's local slice (`sum(segments_per_shard) * segment_words * 4` bytes, i.e., `prod(trainer_shards) / rollout_shards * segment_words * 4` per delta-encoded weight; total host patch bytes are logged at `bind()`). Invalid specs fail before changing any existing binding. On re-init, `delta_layers=None` keeps the current config (including retries after a failed rebind), while a different mapping (including `{}` to disable) recreates the synchronizer and requires a fresh `get_weight_transfer_metadata()`. Requires a `tpu_sync` wheel with PyTorch `delta_layers` support.
- **Bindable tensors:** Bound parameters must be contiguous root TPU views with non-zero `data_ptr()` and supported dtypes (`bfloat16`, `float32`, `float16`). Tied parameters sharing a buffer are deduplicated automatically. Routed experts requantized on load (`MOE_REQUANTIZE_WEIGHT_DTYPE=fp4` or `float8_e4m3fn`) also bind: their `float8_e4m3fn` weights and `float32` scales as stored, and their `float4_e2m1fn_x2` weights through a `uint8` staging buffer with the same `[E, K, N/2]` bytes, because `tpu_sync` cannot bind a `float4_e2m1fn_x2` tensor directly. After each `update_weights()`, and again at `finish_weight_update()`, the staging bytes are copied into the parameters in place and checked byte for byte. The staging buffers take one more copy of the FP4 expert weights in HBM, which the KV cache budget reserves (`weight_sync_staging_hbm_gb` in the `Memory statistics` log). Verify-mode checksums of FP4 experts sum the unscaled FP4 values of the installed parameters and count two values per element.

## Worker RPCs

### `get_weight_mapping_manifest(*, expert_axis_grouped: bool = True) -> str`

Reflects the live post-PWAL `nn.Module` on the worker and returns a serialized JSON manifest string.

- `expert_axis_grouped=True` (default) emits fused MoE expert rules whose HF source keys carry the grouped expert axis; pass `False` when the caller supplies per-expert HF keys (`experts.{e}.*`).
- Every rank in a rollout engine produces an identical global manifest; callers can take `manifests[0]` and optionally assert equality across ranks.

### `apply_converted_weights(weights_path: str, manifest_json: str | None = None) -> None`

Local test/debug RPC that loads converted global CPU tensors from `weights_path` (`.safetensors`), validates them against `manifest_json` (generating a fresh manifest if omitted), slices each tensor to the worker's local `(tp, ep, moe_tp)` shard, copies each shard in place into `param.data`, and calls `synchronize_tensors([param.data], wait=True)` per TPU parameter so HBM does not accumulate a second full copy of the model weights.

## Manifest JSON Schema

The manifest is a JSON object with `schema_version: "weight_mapping"`:

| Field | Type | Description |
| :--- | :--- | :--- |
| `schema_version` | `str` | Protocol schema version (`"weight_mapping"`). |
| `expert_axis_grouped` | `bool` | Whether MoE expert rules expect grouped expert tensors or per-expert keys. |
| `stripes` | `dict[str, int]` | Worker parallelism metadata (`tp_size`, and under EP: `ep_size`, `moe_tp_size`). Verified against worker coordinates at install time. |
| `tied_keys` | `list[list[str]]` | `[primary_key, alias_key]` pairs for parameters sharing a single `nn.Parameter` object (e.g., `embed_tokens.weight` and `lm_head.weight`). |
| `dropped_keys` | `list[str]` | Source keys intentionally omitted from the serving model. |
| `rules` | `list[dict]` | Ordered list of transformation rules. |

Each rule has:

- `source_keys` (`list[str]`): HF checkpoint keys (or `__tmp__:*` intermediate keys chained from earlier rules).
- `target_keys` (`list[str]`): Live post-PWAL `named_parameters()` keys (or `__tmp__:*` intermediates).
- `ops` (`list[dict]`): Ordered sequence of single-key op objects from the 12-op vocabulary (`reshape`, `transpose`, `split`, `concat`, `stack`, `unstack`, `unpad`, `pad`, `repeat`, `unrepeat`, `scale`, `cast`).
- `sharding` (optional `list[str | None]`): Per-dimension sharding axes (`"tp"`, `"ep"`, `"moe_tp"`, or `null` for replicated). Omitted on intermediate rules; `null` for the field itself is rejected.

## Caller Duties

`TPUWorker` does **not** pause scheduling or flush KV caches during in-place parameter writes. Callers must enforce both invariants around every weight update:

1. **Pause generation requests** so no forward step executes concurrently while live `nn.Parameter` buffers are overwritten in place.
2. **Reset the prefix cache** before resuming generation by calling `llm.reset_prefix_cache(reset_connector=True)` and verifying that it returns `True`, so neither the local prefix cache nor any KV connector store serves stale KV blocks computed with the previous weights (calling `llm.reset_prefix_cache()` with the default `reset_connector=False` leaves KV connector stores populated).

## Supported Layouts and Limitations

`get_weight_mapping_manifest()` and `apply_converted_weights()` fail closed on configurations that are not supported for in-place post-PWAL weight sync:

- **Parallelism:** Supports TP, DP, and EP (`ep_size`, `moe_tp_size`). Under EP, DP coordinates are read from `get_dp_group()` so permuted Ray DP labels are handled safely. Raises `NotImplementedError` for:
  - Pipeline parallelism (`PP > 1`), prefill/decode context parallelism (`PCP > 1`, `DCP > 1`),
  - Expert load balancing (`enable_eplb` or `num_redundant_experts > 0`),
  - `TPU_EXPERT_PLACEMENT` or `TPU_MOE_HIERARCHICAL_EP`,
  - DP vocab parallel.
- **Quantization & Adapters:** Unquantized dense and MoE layers, plus routed experts that the FP8 MoE method requantizes on load (`MOE_REQUANTIZE_WEIGHT_DTYPE=fp4` or `float8_e4m3fn`). Those experts get identity rules keyed by the vLLM parameter name and are supported with expert parallelism only (`moe_tp_size > 1` raises `NotImplementedError`); only Raiden syncs them, and `apply_converted_weights()` raises `NotImplementedError` for a model that holds them. Raises `NotImplementedError` for other quantized checkpoints/layers, LoRA modules/configs, speculative decoding, active vision/MTP submodels, or any unclaimed parameter/layer type.
- **Megakernels:** `apply_converted_weights()` calls `guard_weight_update(self.model_runner)` and raises `MegakernelUnsupported("weight_update")` while a megakernel is actively serving, because megakernel-packed weights would become stale.
- **KV Connector / Offload Stores:** The Raiden offload store (`TPURaidenOffloadingConnector`) is not supported, because `TPURaidenOffloadingConnector.reset_cache()` returns `False` and cannot clear cached KV blocks computed under previous weights.
