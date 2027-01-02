# Model directories

A model directory is a package directly under `src/vllm_torchtpu/models/`, such
as `models/qwen4_exp/`. It holds one model family's code and registers that
model with vLLM itself through a `register()` function in its `__init__.py`.
`MODEL_DIRECTORIES` in `models/__init__.py` lists the directories whose
`register()` runs, in order. The legacy package
`models/vllm/` is not a model directory: `register_models()` there registers its
models centrally, and new code does not go under it. Its entries move into the
directories' `register()` one model at a time (Muse Spark first); once it is empty
it is removed, leaving one registration API.

## When `register()` runs

`vllm_torchtpu.models.register_model_directories()` is called from
`register_layers()` right after `models/vllm.register_models()`, at plugin load.
For each name in `MODEL_DIRECTORIES`, in list order, it imports the package and
calls `register()`. A package under `models/` that is not listed is not
imported.

- `register()` runs in every process (API server, engine core, workers), before
  vLLM selects a model, whatever model is served.
- It is unconditional and takes no arguments: there is no `vllm_config` yet.
- A listed package without a callable `register()` raises `TypeError` at plugin
  load.

## What `register()` may do

`register()` may:

- register architectures with vLLM's `ModelRegistry`, as lazy `"module:Class"`
  paths, so the model code is imported only when vLLM loads that model;
- register config hooks in `MODELS_CONFIG_MAP` (a `VerifyAndUpdateConfig`
  subclass with `verify_and_update_config(vllm_config)`);
- register a `--kv-cache-dtype` name for its architectures with
  `vllm_torchtpu.kv_cache_dtypes.register_model_kv_cache_dtype(name,
  storage_dtype, *architectures)` (see [KV cache dtypes](#kv-cache-dtypes)).

### What stays in the shared core

`distributed/` (collectives and P/D KV transfer), `offload/`, synchronization
and remote-DMA helpers, and KV-layout definitions required by transfer and
offload stay strictly shared:

- Do not register model-owned KV connectors, offload connectors, or TP
  collectives from a model directory, and do not subclass `KVConnectorBase_V1`
  or `TPURaidenConnector` inside `models/`. Add new capabilities in shared code
  behind a default-off option instead.
- Keep copy-on-write copies in `models/<model>/` (including `experimental/`)
  scoped to model-specific code and kernels (see `R-3.2` in
  [coding guidance](coding_guidance.md)), not shared transport, offload, or
  collective subsystems.
- Keep `ModelAdapter` and `ModelHooks` aligned with upstream vLLM's `ModelState`
  design instead of adding bespoke runner-loop methods.
- Do not add new `SharedFeatures` `*_module` fields outside temporary kernel
  swaps; put shared dispatch, exchange, and connector logic in shared code.
- When splitting a default-off shared-core hook or registry ahead of a model PR,
  link the open caller PR in the description (see `R-7.5`).

```python
def register() -> None:
    from vllm.model_executor.models import ModelRegistry
    from vllm.model_executor.models.config import MODELS_CONFIG_MAP

    from vllm_torchtpu.models.my_model.config import TPUMyModelConfig

    ModelRegistry.register_model(
        "MyModelForCausalLM", "vllm_torchtpu.models.my_model.model:MyModelForCausalLM"
    )
    MODELS_CONFIG_MAP["MyModelForCausalLM"] = TPUMyModelConfig
```

`register()` does not add to the compile cache key. `register_compile_cache_key`
(`compilation/tpu_compiler.py`) imports torch, `torch_tpu` and vLLM, so a model
directory calls it from runner-side code that runs before the first compile,
such as the runner's `__init__`.

A model directory whose custom ops lower to a different program on each rank,
although the traced call is the same on every rank, marks them with
`graph_fingerprint.mark_rank_dependent("<namespace>::<name prefix>")`
(`compilation/graph_fingerprint.py`), so a graph that calls one is never
replayed across ranks. The registry is per process, like
`register_compile_cache_key`: every rank must call it, from the same kind of
runner-side code, before the first compile of such a graph. A rank that has
not called it fingerprints the graph without the rank, so it could replay a
peer's program and would skip the compile agreement its peers enter.

### KV cache dtypes

`vllm_torchtpu.kv_cache_dtypes` is standard-library only, so `register()` can
import and call it. Nothing is registered by default, and a name nobody
registered stays unsupported.

```python
from vllm_torchtpu.kv_cache_dtypes import register_model_kv_cache_dtype

register_model_kv_cache_dtype("my_format", "float8_e4m3fn", "MyModelForCausalLM")
```

- Ownership: the model that registers a name owns the caches it stores in that
  format; its own kernels write and read them. Every other attention cache of
  the model, such as a draft model's plain attention layers, is laid out in the
  storage dtype.
- `storage_dtype` names a `torch.dtype`. Plain attention layers support
  `bfloat16`, `float8_e4m3fn` and `float8_e5m2`; with an fp8 storage dtype they
  quantize K/V as under `--kv-cache-dtype fp8`.
- The name must be non-empty, lowercase and without surrounding whitespace, and
  must not be a built-in TPU name (`auto`, `fp8`, `int8`, ...). Registering the
  same name again with another storage dtype raises.
- `dtype_utils.merge_model_kv_cache_dtypes()` adds the name to
  `TPU_STR_DTYPE_TO_TORCH_DTYPE`, and registers a name that vLLM does not list
  with vLLM's `register_kv_cache_dtype()`, so that vLLM accepts it.
- `TpuPlatform.check_and_update_config` rejects the name for every architecture
  it was not registered for.

## Imports

Because `register()` runs in every process for every model:

- The package `__init__.py` imports only the standard library. It must not
  import JAX, `torch_tpu`, torch, vLLM or model code at module level.
- `register()` imports vLLM's registries inside the function body, and a
  lightweight config module if it registers a config hook. It must not import
  JAX, `torch_tpu` or model code; reference the model class by its
  `"module:Class"` path instead.

`tests/models/test_model_directories.py` imports every listed model directory
with these frameworks blocked, and runs its `register()` with them still blocked
against stand-ins for vLLM's `ModelRegistry` and `MODELS_CONFIG_MAP`. It then
calls the directory's optional `shared_features()` (see below) on a config of
an unrelated model, still blocked, and checks that it returns `{}`.

## Adding a model directory

Before opening a PR that checks in a **new** model directory or scaffold under
`src/vllm_torchtpu/models/` or `tests/models/` (new models belong in their own
directory rather than legacy `models/vllm/`, and this rule also covers anything
added there):

- Open a GitHub issue, or track the work in a private tracking issue or bug. Do
  not post internal links, shortlinks, or bug IDs in the PR (R-7.12 in
  [coding_guidance.md](coding_guidance.md)); when using a private tracker, note
  in the PR description that a private tracking issue exists and covers the
  items below so a reviewer can verify it privately.
- Include all three items in the tracking issue or PR description (and link a
  public issue in the PR description):
    - **Executable plan**: concrete implementation, testing, and rollout steps.
    - **Target date**: the planned date for executing the plan.
    - **DRI**: the directly responsible individual who owns the work.
- In the PR description, ask a `models/` code owner (`@kyuyeunk`, `@qizzzh`, or
  `@Nanfang-Li`) to add the model to the model tracker.
- Obtain approval from a `/src/vllm_torchtpu/models/` code owner (`@kyuyeunk`,
  `@qizzzh`, or `@Nanfang-Li` in `.github/CODEOWNERS`).

PRs that add a new model without an executable plan, target date, DRI, and
PR-description request to update the model tracker will not be merged. Moving an
existing model already under `models/vllm/` into its own model directory does
not require a new onboarding issue.

Once the plan is tracked and shared:

1. Write `register()` in `models/<model>/__init__.py`. A model that is still
   registered in `models/vllm.register_models()` moves its entries here.
2. Add the package name to `MODEL_DIRECTORIES` in `models/__init__.py`. This is
   the one line outside the model directory, and the `models/` code owners
   (`@kyuyeunk`, `@qizzzh`, or `@Nanfang-Li`) review it.

A folder under `models/` that is not listed is never imported at plugin load,
so a model directory can hold code before it registers anything.

## Optional behaviour

`register()` cannot see the served config, so do not switch it with a new
environment variable. Register unconditionally, and put optional behaviour in
the config hook it registers: `verify_and_update_config(vllm_config)` runs for
the selected architecture with the full `vllm_config` (see `_TPUQwen2Config` in
`models/vllm/__init__.py`).

vLLM calls the hook once, in the process that builds `VllmConfig`
(`try_verify_and_update_config` returns once `model_config.config_updated` is
set). The engine core and the workers, started with `spawn` by default, get a
copy of the config and do not call it again. So the hook must write its result
into `vllm_config`, as `_TPUQwen2Config` does, and the model code reads it from
`vllm_config`. A hook that changes process state instead, for example a second
`ModelRegistry.register_model`, has no effect in the process that loads the
model.

To turn on a shared `--additional-config` setting by default for the model,
use `setdefault` in the hook, so an explicit user value still wins. For
example, worker CPU pinning (`vllm_torchtpu/worker/cpu_pinning.py`):

```python
class _MyModelConfig(VerifyAndUpdateConfig):
    @staticmethod
    def verify_and_update_config(vllm_config) -> None:
        from vllm_torchtpu.worker import cpu_pinning

        vllm_config.additional_config.setdefault(cpu_pinning.KEY, True)
```

## Shared features

Some optional behaviour lives in shared code that runs before, or without, the
model directory's own code: the API server's renderer, the engine core's
scheduler, the worker's warmup. Such a feature is a field of
`vllm_torchtpu.model_features.SharedFeatures`, off by default, and a model
directory turns it on for its configs through `shared_features(vllm_config)`, an
optional function next to `register()` in the package `__init__.py`. It keys off
the architectures the directory registers itself, or, for a directory listed
only for its `shared_features()` before it takes over its model's registration,
the architectures `models/vllm.register_models()` registers for that model
(`models/qwen3_5`, whose `register()` registers only a runner setup and model
hooks):

```python
_ARCHITECTURES = frozenset({"MyModelForCausalLM"})


def shared_features(vllm_config) -> dict:
    if _ARCHITECTURES.isdisjoint(vllm_config.model_config.architectures):
        return {}
    return {"some_feature": True}
```

`vllm_torchtpu.model_features.configure(vllm_config)` calls it once per process,
with that process's own `VllmConfig`, before the process's lifecycle patches run
(platform activation, engine core start, worker init), and builds
`SharedFeatures` from the answers: an unknown feature name or a value of the
wrong type raises. Shared code reads `model_features.current().<feature>`.
`shared_features` has the same import rules as `register()`, and returns `{}`
for a config that is not its model.

`shared_features` reads only `vllm_config`: never an environment variable, a
file or other process state. A directory that serves several profiles selects
one from the config every process gets, for example the profile named in
`additional_config["model_plan"]`, so the features follow the served config and
not the environment of one process. `tests/models/test_model_directories.py`
fails a `shared_features()` that reads `os.environ` for an unrelated model.

Within `vllm_config` it reads only fields that every process sees the same,
such as `model_config.architectures`. The process that builds `VllmConfig`
calls it from `TpuPlatform.check_and_update_config` before that method updates
the config; the engine core and the workers call it with the updated copy. So
it must not read `compilation_config`, `model_config.dtype`,
`parallel_config.distributed_executor_backend` or
`scheduler_config.scheduler_cls`, which that method sets, nor
`parallel_config.data_parallel_size`, which is 1 in a non-MoE data-parallel
worker after `reconfigure_for_independent_dp_rank()`. Otherwise the processes
of one server can get different features.

Each field states, in its comment in `model_features.py`, why it is off by
default and, in a `TODO(<owner>)`, what makes it the default for every model
(for example, a TPU run of a second model with no regression). When the field
changes vLLM's own behaviour, the TODO also names the upstream vLLM issue. Once
that condition holds, the shared code keeps one path and the field is removed.
`tests/test_model_features.py` checks that every field has both.

Tuning values are feature values, not new
environment variables or `additional_config` keys.

The features that differ from their defaults and are not marked
`GRAPH_NEUTRAL` (`model_features.compile_key_features()`) are part of the TPU
compile cache key (`compute_tpu_compilation_hash`), so a feature that changes a
graph does not reuse a program compiled without it. With every feature at its
default the key is unchanged.

A field may be graph-neutral only when it changes no compiled program directly,
and another named key factor hashes each downstream change (the same rule as
`HASH_IGNORED_ADDITIONAL_CONFIG_KEYS` in `runner/utils.py`), for example a
field that only the API server or the engine-core scheduler reads. Such a
field is declared with `dataclasses.field(default=..., metadata=model_features.GRAPH_NEUTRAL)`,
and its comment says why no traced program reads it and which factor hashes
its downstream effect. `model_features.graph_neutral_fields()` lists these
fields; every key factor that carries a shared feature leaves them out:
`compile_key_features()`, and the `env_factors` a model directory registers
with `register_compile_cache_key` for its own values that turn on a shared
feature. `model_features.non_default()` still lists every field that differs
from its default, graph-neutral or not.

Two tests guard the marker. A test turns the real field on and checks that
`compile_key_features()` stays empty, so dropping the marker fails.
`test_cache_key_files_read_no_graph_neutral_field` in
`tests/compilation/test_tpu_compiler.py` fails when a file whose bytes are in
the key (`_iter_runtime_cache_key_files()`: kernels, ops, custom-op
boundaries) reads a graph-neutral field, since that file builds a program.

### MoE exchange module

`SharedFeatures.moe_exchange_module` names a module that owns the EP token
exchange of the MoE layers it takes. The shared MoE code and the model runner
call these functions of it:

- `offer_nvfp4(layer, method)` and `offer_unquantized(layer, method)`: whether
  it takes the layer of the NVFP4 or the unquantized MoE method, asked before
  the method installs the layer's weights. The NVFP4 method raises if it also
  prebuilt a fused EP op for a layer the module takes.
- `offers_unquantized(method)`: whether the unquantized method will offer its
  layer, asked when the method is built. Such a layer leaves its padded tokens
  unrouted in the module, so the method does not warn that
  `TPU_MOE_SKIP_PADDED_TOKENS` falls back to the stock path.
- `prebuild(layer, method, *, activation, scaled=True)`: arms a layer it took,
  at weight load (`scaled=False`: unscaled experts).
- `forward(layer, x, topk_weights, topk_ids, *, activation, w1_scale,
  w2_scale)`: the MoE output of an armed layer (`None` scales for unscaled
  experts).
- `bind_runner(runner)`: called when a MoE runner is built.
- `owner_combine_armed(routed_experts)`: whether the layer's op returns its
  tokens summed over TP, shared expert included, so the runner skips its TP
  all-reduce.
- `apply_owner_combine(runner, *args, **kwargs)`: runs such a layer in place
  of `MoERunner._apply_quant_method`, with that method's arguments.
- `padding_mask_needed(*models)`: whether a layer it armed in the loaded
  models (target and draft, `None` skipped) leaves padded tokens unrouted by
  its own setting rather than by `TPU_MOE_SKIP_PADDED_TOKENS`; the model
  runner then keeps its mask of padded token rows
  (`layers/adapter/token_padding`).

## Two-slot GDN checkpoints

With the shared feature `gdn_two_slot_ckpts` and at least two draft tokens, a
pooled GDN layer keeps two state blocks per request instead of one per
verify-window position: the window's start state and the state after its last
token. A model directory's GDN kernel (`gdn_kernel_module`) runs them: it
defines `two_slot_ckpts_fit(n_kq, n_v, d_k, d_v)`, which each layer asks about
its heads at startup, and its `fused_conv1d_gdn` takes `two_slot_ckpts=True`,
which the pooled op passes. The runner, the metadata builders and that kernel
share this contract:

- **Checkpoint rows.** `ckpt_indices` has four columns per request: the pair's
  two blocks, the block that a mamba block boundary strictly inside the window
  completes (0 if none), and the window position whose state the window's
  boundary needs (-1 if the window completes no block). A window completes at
  most one mamba block, so mamba blocks are at least one window long.
- **Read codes.** `mamba_slot_read_offsets` holds a read code
  `start + 2 * pending` per request instead of a checkpoint position. `start`
  (0 or 1) names the block of the pair that holds the next window's start
  state, `pending` how many leading tokens of the last window were accepted but
  are not in that state. The kernel recomputes them from the window's tokens,
  which each state block keeps after its conv state
  (`gdn_pool_layout.pooled_gdn_two_slot_conv_bytes`).
- **After a verify window.** The window read its start state from block
  `start`, wrote its last state to the other block and kept the start one. With
  every draft accepted, the other block starts the next window and nothing is
  pending; otherwise the start block does, with the `accepted + 1` committed
  tokens pending. A window whose last token completes a mamba block wrote its
  last state to block 0, which that block boundary reuses, and its start state
  to block 1. One-token windows and prefill chunks write their final state to
  block 0 and leave nothing pending (`runner/gdn_two_slot.read_codes`).
- **Crossings.** When a request's state column moves to a new block, the seed
  copy moves the start block into block 0 of the new pair, and the new code
  keeps the pending count; a new owner starts at 0 (`gdn_two_slot.seeded_codes`).
- **Boundary states.** A window that completes a mamba block writes that
  block's state itself, so prefix caching and KV connectors need no copy after
  sampling (`runner/spec_boundary_state.py`).

Startup refuses two-slot checkpoints without the unified KV pool, with the
megakernel, with mamba blocks shorter than one verify window, and with a GDN
kernel that has no `two_slot_ckpts_fit` or does not fit the layer's heads.

## Order and overrides

Model directories run after `register_models()`, in `MODEL_DIRECTORIES` order. A
later registration of the same architecture replaces an earlier one, and vLLM
logs that at debug level only. So a model directory overrides
`register_models()` and every directory listed before it. When a directory must
win over another registration, list it after that one.

## `register()` or a `Patch`

- Use `register()` to make vLLM find the model: architectures and config hooks
  that vLLM looks up by architecture name.
- Use a `Patch` (see [TPU patch mechanism](tpu_patch_mechanism.md)) to change
  the behaviour of vLLM or library code at a lifecycle stage, for example a
  model-specific workaround that checks `model_config`. Its callback can live in
  the model directory, for example `models/<model>/patch.py`.
