# Megakernel plugins

A megakernel plugin replaces `TPUModelRunner`'s model forward with its own
compiled program, one step at a time, and falls back to the stock forward for
any step it does not take. The runtime is in
`src/vllm_torchtpu/megakernel/adapter/`; the plugin contract (`TpuMonoSpec`,
`MonoProgram`, the capability and decline-code names) is in
`src/vllm_torchtpu/megakernel/core/runtime/contract.py`. It is off by default:
with neither setting below, `runner._megakernel` is `None` and every runner and
worker path is unchanged.

## Turning it on

Two sources, read in this order, the later one winning per key:

1. the `VLLM_TPU_MEGAKERNEL` environment variable;
2. `additional_config["megakernel"]` (e.g.
   `--additional-config '{"megakernel": {"plugin": "my_pkg.mk_plugin"}}'`).

Each source is a bool, a string or a mapping. A string is a false word (`0`,
`false`, `no`, `off`, `none`: off), a true word (`1`, `true`, `yes`, `on`:
on), `ep` or `tp` (on, with that `options.mode`), a plugin's shorthand name
(on, with that plugin), a JSON object, or `key=value,key=value`. An empty
string is no source, the same as leaving the variable unset.

| Key | Meaning |
| --- | --- |
| `plugin` | `"<module>[:<attr>]"` (the attribute defaults to `SPEC`) or a shorthand name. Without it, the runtime matches the checkpoint's HF `architectures` entries and `model_type` (also of its `text_config`) against the built-in shorthands (`SHORTHANDS` in `megakernel/adapter/plugin.py`; none ship yet). Setting `plugin` turns the megakernel on unless `enabled` says otherwise. |
| `options` | A mapping passed to the plugin's `create(view, options)`; merged per key across the two sources. |
| `enabled` | Turns it on or off explicitly. Without it, it is on when any source sets a key. |
| `ab` | Alternates eligible steps between the megakernel and the stock forward and logs both latencies. |
| `stats_period_s` | Seconds between step-mix logs (megakernel vs. stock steps, by reason); `60` by default, `0` logs every step. |

Any other top-level key is a plugin setting: it is forwarded into `options`
if the plugin's `SPEC.top_level_options` lists it, and is an error otherwise.

`additional_config["megakernel"]` and `VLLM_TPU_MEGAKERNEL` are part of the
compile cache key, so the stock graphs of a server with a plugin are not
shared with a server without one.

## Runner and worker hooks

| Where | What the runtime does |
| --- | --- |
| `TPUModelRunner.load_model`, after the model and drafter load | `maybe_create(runner)`: resolves the plugin, runs the startup checks below, calls `create(view, options)`, agrees across the TP group, and loads the program onto the TP-rank mesh. A check that fails leaves `_megakernel` as `None`; a decline after `create` leaves a declined driver that runs the stock forward and logs the reason in its step-mix stats. |
| `TPUWorker.determine_available_memory` | `post_profile_hbm_reserves().megakernel`: the program's optional `hbm_reserve_bytes(view)` (default 0), which the KV-cache budget sets aside. |
| `TPUModelRunner._dummy_run` | Runs under `megakernel.adapter.suppressed(runner)`: profile, warmup and idle data-parallel steps take the stock forward. |
| `TPUModelRunner.capture_model`, before the stock precompile | `bind_and_warmup(runner)`: checks the bind-time `requires` keys, binds the program to the KV cache, compiles one step per bucket, agrees on the bucket set across the TP group, gives the program the drafter (`attach_draft`, if it has one and the runner has a drafter) and runs each bucket over the runner's shapes. A decline here (`detach_draft` is called) leaves a declined driver. |
| `TPUWorker.compile_or_warm_up_model`, after `capture_model` | `on_warmup_done(runner)`: calls the program's optional `on_warmup_done()` once per bind and resets the step-mix stats. |
| `TPUModelRunner.forward_model` | `try_forward(runner, ctx)`: the program's `decide` routes the step; a taken step returns what the stock model would, and both go through the same output handling. Steps with input embeddings, intermediate tensors or model-adapter kwargs take the stock forward. |
| `TPUWorker.apply_converted_weights`, `TPUWorker.init_weight_transfer_engine`, `TPUModelRunner.reload_weights` (`TPUWorker.reload_weights` delegates to it) | `guard_weight_update(runner)`: raises `MegakernelUnsupported("weight_update")` while a megakernel serves, since its packed weights would go stale. |

A runner subclass that overrides `forward_model` never reaches `try_forward`,
so `TPUModelRunner.megakernel_forward` is false for it and the megakernel
declines at startup (`runner_forward_unsupported`).

## Plugin capabilities

A plugin declares the framework features it serves in `SPEC.features`; with
a feature on and not declared, the megakernel declines at startup.

| Capability | Server setting it covers |
| --- | --- |
| `lora` | LoRA adapters (`--enable-lora`). |
| `multimodal` | A model that accepts multimodal inputs (`--language-model-only` turns them off). |
| `aux_hidden_states` | EAGLE-3 target capture (`aux_hidden_state_layers`). |
| `spec_decode` | Speculative decoding (`num_speculative_tokens > 0`). |
| `mrope` | M-RoPE positions. |
| `prefix_caching` | `--enable-prefix-caching`. |
| `kv_offload` | An offloading KV connector. |
| `kv_transfer` | Any other KV connector (disaggregated serving). |
| `eplb_dynamic` | `--enable-eplb`. |
| `sleep_mode` | `--enable-sleep-mode`. |
| `routed_experts` | `--enable-return-routed-experts` (the plugin writes the routed-expert table). |

`SPEC.parallelism` lists the parallelism kinds it serves (`tp` is required;
`ep_in_tp`, `dp`, `dp_lockstep`, `pp`, `dcp`, `pcp`, `ep_wider_than_tp`), and
`SPEC.requires` maps keys of `REQUIRES_KEYS` (`mamba_ssm_cache_dtype`,
`kv_cache_dtype`, `block_size`, `mamba_cache_mode`, `enable_prefix_caching`)
to the value the server must use.

## Decline codes

Before `create` (config only, the same on every rank, no collective):

| Code | Meaning |
| --- | --- |
| `unsupported_tpu_chip` | The TPU is not one of `SPEC.chips`. |
| `unsupported_tp_size` | The TP size is not one of `SPEC.tp_sizes`. |
| `parallelism_unsupported:<kind>` | A parallelism kind is on and not in `SPEC.parallelism`, or `SPEC.collective_domain` is not `tp`. |
| `runner_forward_unsupported` | The runner class overrides `forward_model`. |
| `model_adapter_unsupported` | A model adapter or registered model hooks own the runner path. |
| `multimodal_inputs`, `lora_enabled`, `aux_hidden_states`, `spec_decode_unsupported`, `mrope_unsupported`, `prefix_caching_unsupported`, `kv_offload_unsupported`, `kv_connector_unsupported:<name>`, `eplb_dynamic_unsupported`, `sleep_mode_unsupported`, `routed_experts_unsupported` | The matching capability is on and not declared. |
| `routing_counts_unsupported` | `additional_config["tpu_moe_routing_counts_dir"]` is set: the stock MoE layers count the routes, and megakernel steps do not run them. |
| `requires_unmet:<key>` | A `SPEC.requires` setting differs from the server's (`block_size` is checked at bind instead, once vLLM has settled it). |

At `create` and in the startup agreement:

| Code | Meaning |
| --- | --- |
| `<plugin code>` | `create` returned a `Decline` with one of the plugin's `SPEC.decline_codes`. |
| `create_error` | `create`, the plugin import or the mesh raised on a rank (the error is raised there; the other ranks decline). |
| `plugin_mismatch` | The plugin or runtime source differs across TP ranks. |
| `pallas_mesh_unavailable`, `pallas_mesh_mismatch`, `mesh_size_mismatch` | No usable TP-rank device mesh for the program. |

At bind:

| Code | Meaning |
| --- | --- |
| `requires_unmet:block_size` | The final KV block size differs from `SPEC.requires["block_size"]`. |
| `cache_layout_incompatible`, `pool_layout_unknown`, `pool_layout_mismatch`, `conv_state_dtype_unsupported` | The program can't use the runner's KV cache layout. |
| `bind_error` | `bind` raised on a rank (the error is raised there; the other ranks decline). |
| `bucket_set_mismatch` | The ranks compiled different bucket sets. |
| `peer_declined:<code>` | Another TP rank declined with `<code>`. |

## Tests

- CPU: `tests/megakernel/adapter/` runs the config parsing, the startup
  checks, the agreements and the driver on `testing.fake_runner` with toy
  plugins (`toy_plugin.py`), and the runner hooks on the real
  `TPUModelRunner` methods (`test_runner_hooks.py`, with vLLM installed).
  `tests/worker/test_tpu_worker.py` runs the worker hooks.
- TPU: `tests/entrypoints/llm/test_generate_megakernel.py` serves a small
  model through `vllm.LLM` with a plugin whose steps run the stock model and
  compares the greedy output with the server without it.
