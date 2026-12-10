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
   - **Local / file-based test & debug path:** serialize converted CPU tensors to a `.safetensors` file and invoke `llm.collective_rpc("apply_converted_weights", args=(weights_path, manifest_json))`. Because `from_hf()` / `execute_manifest()` returns non-contiguous `permute` views for transposed weights and shared tensors for `tied_keys` pairs, callers must remove the `tied_keys` alias entries (the second key of each `[primary_key, alias_key]` pair) and call `.contiguous()` on each tensor before calling `safetensors.torch.save_file`.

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
- **Quantization & Adapters:** Unquantized dense and MoE layers only. Raises `NotImplementedError` for quantized checkpoints/layers, LoRA modules/configs, speculative decoding, active vision/MTP submodels, or any unclaimed parameter/layer type.
- **Megakernels:** `apply_converted_weights()` calls `guard_weight_update(self.model_runner)` and raises `MegakernelUnsupported("weight_update")` while a megakernel is actively serving, because megakernel-packed weights would become stale.
- **KV Connector / Offload Stores:** The Raiden offload store (`TPURaidenOffloadingConnector`) is not supported, because `TPURaidenOffloadingConnector.reset_cache()` returns `False` and cannot clear cached KV blocks computed under previous weights.
