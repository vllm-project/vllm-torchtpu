# vllm-torchtpu Coding Guidance

Engineering standard for code in `vllm-project/vllm-torchtpu`. It is normative
for two audiences:

- **Human authors** — apply it while writing code; run the author checklist
  (at the end of this doc) before sending a PR.
- **Coding agents** — treat every MUST/NEVER as a hard constraint and every
  SHOULD as the default that requires a stated reason to deviate from.

Reviewers and review bots cite these rule IDs (and the P-x/Q-x IDs from the
optimization doc) in their findings.

Rules are numbered `R-<section>.<n>` so findings and instructions can point at
them precisely. IDs are global across the document set: R-1.x–R-8.x live
here; PR-x (PR discipline), P-x (performance), and Q-x (quantization) live
in the companion
[optimization_best_practices.md](optimization_best_practices.md).

Two meta-principles organize this document set:

1. **Reuse upstream.** vLLM upstream is the first place to look for any
   functionality. This repo exists to add TPU behavior to vLLM, not to
   re-implement vLLM.
2. **Derive, don't declare.** Any value recoverable from tensor shapes, dtypes,
   hardware APIs, sharding specs, or cost models is derived at the point of
   use — never duplicated into a config knob, env var, magic number, or
   redundant member variable. (Rationale: see the
   [Appendix](#appendix-rationale-for-derive-dont-declare).)

---

## 1. Python style

- **R-1.1** Follow the
  [Google Python Style Guide](https://google.github.io/styleguide/pyguide.html)
  for everything the repo tooling does not decide: naming, docstrings
  (Google-style `Args:`/`Returns:`/`Raises:`), comments, exception style,
  default-argument rules, comprehension complexity limits.
- **R-1.2** Formatting is decided by the repo's `pre-commit` config, where
  `ruff` both formats code and sorts imports, and the CI pre-commit check
  gates every PR. If
  `pre-commit install` was run in the clone, the hooks fire automatically on
  each commit — but only on that commit's staged files, and fresh
  clones/worktrees usually lack the install. So before every push, run
  `pre-commit run --all-files` (or at minimum `ruff format` and `ruff check
  --fix` on changed files). Never use `--no-verify` to push code the
  formatters haven't actually been run on; if hooks can't run locally, run
  ruff manually first.
- **R-1.3** `ruff format` wraps code at 88 columns. When a multi-line call or
  literal keeps getting re-wrapped, add a trailing comma after the last
  element so ruff keeps one element per line. `ruff check` fails any line
  longer than 88 (E501), and the formatter does not split comments or
  strings, so wrap those by hand. End a line with `# noqa: E501` only when it
  cannot be split, such as a table row or a long URL.
- **R-1.4** Explicit imports only — no `from x import *`. Import modules or
  names directly; no aliasing to obscure single letters.
- **R-1.5** Use modern typing: PEP 604 unions (`int | None`, not
  `Optional[int]`), builtin generics (`list[int]`), `StrEnum` for string
  enums. Type-annotate public function signatures. The repo runs `pyrefly`
  at the `default` preset in pre-commit and in CI (see
  [Type checking](type_checking.md)); code must pass both
  checks.
- **R-1.6** Every new file carries the Apache 2.0 license header (copy from a
  sibling file, or run `tools/check_license_headers.py --fix <file>`). The
  full header text is required, and no `SPDX-License-Identifier` tag: the
  release scanner reads the tag instead of the header text. A file ported
  from upstream keeps its `SPDX-FileCopyrightText` notice above the license
  text. The pre-commit hook enforces this.
- **R-1.7** No `print` in library code — use `vllm_torchtpu.logger.init_logger`.
  Log lines are self-contained and AI-debuggable: tag the subsystem, include
  the relevant shapes/values, and name the failure mode. A reader with only
  the log (no source) should be able to identify root cause and the file to
  inspect. Use `warning_once`/`info_once` for per-process one-shot messages
  (e.g. unexpected fallback paths; tuned-table misses follow P-16 in the
  optimization doc); log only the branch the user didn't expect.
- **R-1.8** **Minimize comments — prefer self-documenting code.** Eliminate
  comments that restate what the code already says; rename or restructure
  instead. Write a comment only for what the code cannot show: a constraint,
  an invariant, a non-obvious why. Keep docstrings and comments brief and
  direct, and assume the reader is familiar with vLLM and this repo.

## 2. Architecture ground rules

vllm-torchtpu is a **vLLM platform plugin, not a fork**. vLLM installs as a
plain wheel; this repo injects TPU behavior through vLLM's
[plugin entry points](https://docs.vllm.ai/en/latest/design/plugin_system/)
(`vllm.platform_plugins`, `vllm.general_plugins`). Model execution is
**torch** (`TPUModelRunner` subclasses the V1 `GPUModelRunner` kept in
`runner/vllm_v1/`, see R-3.1, running under
`torch.compile(backend="tpu", fullgraph=True)`); kernels are **JAX/Pallas**,
bridged into torch as custom ops via `torch.tpu.pallas.jax_op`.
This is **one example** of the bridge pattern — there are many call sites
(`layers/adapter/custom_ops/*_op.py`, `fused_moe.py`, `linear_common.py`, …),
not a single entry point:

```python
# layers/adapter/linear_common.py — one instance of the kernel-bridge pattern
op = pallas.jax_op("pallas::quantized_matmul_kernel",
                   functools.partial(quantized_matmul_kernel, ...))
```

- **R-2.1** Directory responsibilities (all under `src/vllm_torchtpu/`):

  | Directory | Role | Allowed dependencies |
  |---|---|---|
  | `kernels/` | JAX/Pallas kernels, tuned tables, kernel-eligibility predicates | jax/pallas + small pure helpers (`utils.py`, `logger.py`). **No vLLM imports, no torch** (torch only inside dedicated adapter files, e.g. `vllm_adapter.py`, that bridge a kernel to the torch side), no env reads |
  | `layers/core/` | Shared numeric/layout logic usable from any front-end | jax first; keep torch and vLLM imports at the boundary and minimal |
  | `layers/adapter/` | The vLLM/torch-facing layer: quant methods, fused-MoE wiring, attention backends, `custom_ops/` jax_op bridges | torch, vLLM, layers/core, kernels |
  | `megakernel/core/` | The megakernel library and its framework-free runtime contract (`megakernel/core/runtime/contract.py`) | Use relative imports within core. Limit absolute imports to the standard library, JAX/Pallas and NumPy. Do not import `vllm_torchtpu`, vLLM or torch. |
  | `megakernel/advisor/` | Offline fusion and memory estimates | No torch. Only `chips.py` and `spec_bridge.py` may import JAX. |
  | `roofline/` | Offline serving estimates | No vLLM, torch, `torch_tpu`, NumPy or absolute `vllm_torchtpu` imports. The only parent import is `from ..kernels.gdn.head_geometry import derive_gdn_head_geometry`. |
  | `megakernel/adapter/` | The torch / vLLM bridge for megakernel plugins: config and plugin loading, runner views, startup guards, agreements, the per-step driver | torch, vLLM, jax, `megakernel/core/`; the modules a model folder's `SPEC` imports (`plugin`, `hooks`, `errors`) stay stdlib-only at import |
  | `platforms/`, `runner/`, `worker/`, `executors/` | vLLM integration surface | thin translation only |

- **R-2.2** **Interface files stay thin.** `platforms/`, `runner/`, and the
  `layers/adapter/custom_ops/*_op.py` bridges only translate between vLLM/torch
  and the JAX side. Hardware-specific implementation belongs in
  `layers/core/` or inside the kernel. No model-specific logic in
  model-agnostic files.
- **R-2.3** **Kernels are self-contained modules.** Everything a kernel needs
  arrives via arguments: no `envs`/`os.environ` reads inside a kernel (the
  jitted-code rule R-4.3 applies doubly here), no vLLM config objects in
  kernel signatures. Tile-tuning logic and
  supported-envelope predicates (`is_supported_by_*`) live inside the kernel
  directory, next to the kernel, not at layer or runner level.
- **R-2.4** Name kernels and modules by **functionality, not by model**
  (`ragged_paged_attention/`, `quantized_matmul/`, `kernel_hd64.py`). A
  functional name states what it does, when it is useful, and what can be
  deleted without collateral damage. Under `kernels/` and other shared
  directories, a model-named directory is only acceptable for a genuinely
  model-specific architecture component, and it must not become the home for
  reusable pieces — factor those out. A model directory (`models/<model>/`) may
  hold that model's own code and its copies (R-3.2), even when another model
  could use it later. When a second model needs it, the model's own code moves
  to a shared home; a copy does not move, its changes merge into the shared
  original it came from and the copy is deleted.
- **R-2.5** **Write against the pinned versions.** The JAX / libtpu /
  torch-tpu / vLLM pins in `pyproject.toml` are load-bearing (startup patches
  in `env_override.py` and `__init__.py` depend on them). No `hasattr`/
  `try-import` compat shims for APIs newer than the pin — call the pinned API
  directly. Existing back-compat branches are removed only when the pin
  advances, in a dedicated PR, with before/after perf evidence.
- **R-2.6** Environment/startup mutation belongs in one place:
  `env_override.py` (which runs before libtpu loads). Never scatter
  `os.environ[...] =` or `LIBTPU_INIT_ARGS` edits through layer or runner
  code.
- **R-2.7** **Read the governing section before touching a gated area.** Do
  not modify code in these areas without first reading and following the
  listed rules; if they conflict with the requested change, stop and explain
  rather than proceeding:

  | Area | Read first |
  |---|---|
  | `kernels/` | R-2.3, R-2.4, and §1 (Performance) of [optimization_best_practices.md](optimization_best_practices.md) (perf evidence, tuned tables, envelopes) |
  | `megakernel/` and model-specific megakernel code | R-2.8 (fusion and reuse), R-3.2 (model-owned copies) |
  | `layers/adapter/quantization/`, `layers/core/quantization.py` | §2 (Quantization) of [optimization_best_practices.md](optimization_best_practices.md) (numeric verification, memory validation) |
  | `env_override.py`, `__init__.py` startup patches, version pins in `pyproject.toml` | R-2.5, R-2.6 (pins are load-bearing) |
  | `platforms/`, `runner/`, `custom_ops/*_op.py` bridges | R-2.2 (interface files stay thin) |
  | `models/` (adding a new model) | [model_directories.md](model_directories.md#adding-a-model-directory) (tracking issue or PR description with executable plan, target date, and DRI; PR description note asking a `models/` code owner to add the model to the model tracker; `@kyuyeunk`, `@qizzzh`, or `@Nanfang-Li` approval) |

- **R-2.8** **Megakernel owns how operations run together, not what they mean.**
    - Reuse shared math primitives when the fused schedule and R-2.1 permit.
      Otherwise, explain the constraint in the PR and test both implementations
      against the same reference.
    - Share hardware facts, layout contracts, memory accounting and validation
      across serving, `roofline/` and `megakernel/advisor/`. When core cannot
      import a helper, pass the result through `megakernel/adapter/`. For
      example, derive GDN head splits with `derive_gdn_head_geometry` from
      `kernels/gdn/head_geometry.py` outside core and pass in the local counts.
    - Keep fusion-specific DMA scheduling, VMEM allocation and operation ordering
      in `megakernel/`. In `megakernel/advisor/`, report fusion scratch space
      separately from the standalone operation's memory requirements.
    - For a model-specific copy of shared megakernel code, follow R-3.2 and
      include a consolidation plan in the PR. Name the owner, the shared target
      and the condition for removing the copy.

## 3. Reuse upstream first

- **R-3.1** **Search order for any new functionality: vLLM upstream →
    vllm-torchtpu → JAX/Pallas utilities → write it.** Subclass the deepest
    applicable vLLM base class and override only what differs on TPU.
    Leveraging existing vLLM functions instead of copying them is what keeps
    this plugin maintainable against a fast-moving upstream. Example — a quant
    MoE method should inherit the upstream method and override the TPU-specific
    steps, not duplicate `create_weights`:

    ```python
    from vllm.model_executor.layers.quantization.compressed_tensors import (
        CompressedTensorsW8A8Fp8MoEMethod)

    class TpuW8A8Fp8MoEMethod(CompressedTensorsW8A8Fp8MoEMethod):
        # create_weights inherited from upstream — do not copy it.
        def process_weights_after_loading(self, layer):
            ...  # TPU-specific reshaping only

        def apply(self, layer, x, ...):
            ...  # dispatch to the Pallas kernel
    ```

    **Exception: `src/vllm_torchtpu/runner/vllm_v1/`.** vLLM v0.34.0 removed
    Model Runner V1 ([vllm#63373](https://github.com/vllm-project/vllm/pull/63373)),
    which `TPUModelRunner` is built on. This package keeps copies of the V1
    pieces it still uses, taken from vLLM v0.33.0 with the code TPU never
    reaches removed. Rules for edits there:

    - Change a copy only to keep it working against the pinned vLLM, to
      remove code TPU no longer reaches, or to fix a TPU bug, and say which
      in the PR.
    - Add new TPU behavior to `TPUModelRunner` and its helpers, not to the
      copies.
    - A method vLLM looks up by name (for example, `WorkerBase` calls
      `getattr(self.model_runner, "reset_mm_cache", None)`) counts as
      reached; check before removing one.

    Moving `TPUModelRunner` onto Model Runner V2 retires the package
    ([tracking issue](https://github.com/vllm-project/vllm-torchtpu/issues/3723)).

- **R-3.2** **Shared code is extended, not forked; model directories copy on
  write.** In shared code, extend the common attention/MoE/RoPE layer or kernel
  when it can't express what a model needs; do not add a near-copy next to it.
  A model that needs to specialize a shared layer, op or kernel for itself may
  copy it into its model directory (`models/<model>/`, or
  `models/<model>/experimental/` while it is still being measured) and change
  the copy there. This copy-on-write rule does not cover shared-core
  infrastructure: `distributed/` (collectives and P/D KV transfer), `offload/`,
  synchronization and remote-DMA helpers, and transfer/offload KV-layout
  definitions stay shared without per-model connectors or hooks (see
  [Model directories](model_directories.md#what-stays-in-the-shared-core)). A model directory is defined in [Model
  directories](model_directories.md); the legacy `models/vllm/` package is not
  one and takes no copies. Each copy that runs behind a `jax_op` (a kernel, op
  or layer copy) goes under a `kernels/`, `ops/` or `adapter/` folder there
  (for example `models/<model>/experimental/kernels/`), or the model directory
  registers its path with `register_compile_cache_key`, because the compile
  cache key hashes model-directory files only under those three folders and the
  registered paths. The copy's header records the source path and commit. The
  model owners own the copy from then on, including keeping it working when the
  pinned vLLM changes, and the shared original stays unchanged for other
  models. A change that helps other models goes into the shared original, and
  when a second model needs a copy's changes they merge into the shared
  original instead of the copy moving next to it (a near-copy); a bug fix in a
  shared original or in one copy is checked against every copy made from the
  same source.
- **R-3.3** Shared logic has a designated home (`layers/core/quantization.py`,
  `layers/core/utils.py`, `utils.py`). When flagging duplication, name the
  exact target file, not just "dedupe".
- **R-3.4** **When the defect is upstream, fix it upstream** (vLLM, torch-tpu,
  JAX). An emergency local workaround is acceptable only with an explicit
  upstream fix filed and a TODO referencing it. Sibling plugins (vllm-ascend,
  vllm-spyre) are legitimate precedent for where integration code should live.
- **R-3.5** Use framework extension points, not private APIs: vLLM's plugin
  hooks, `register_oot` registration, `AttentionBackendEnum` registration.
  A private upstream API needs existing precedent from a major framework
  before use. Resolve backend class paths via the registry, never hard-coded
  module strings. Backend names describe functionality (mla/mha), not
  implementation tech.

- **R-3.6** **Compile a plain TPU function with `tpu_compile`.** A new
  compiled helper, that is, a plain function or method compiled with
  `torch.compile(backend="tpu", fullgraph=True, dynamic=False)`, uses
  `@tpu_compile` (or `tpu_compile(fn)`) from `compilation/decorators.py`.
  It passes exactly those arguments and lets the `tpu_compile` options of
  `--additional-config` act on the function
  ([Compilation cache](../user_guide/compilation_cache.md)). A runner helper
  whose graphs the helper cache keeps uses `@helper_compile(name)` from
  `compilation/helper_cache.py`, which calls `tpu_compile` with its caching
  backend. Exceptions:
  `kernels/` (R-2.1 keeps it free of `compilation/`), a compile of a bound
  method or module (the decorator takes plain functions), and a call that
  needs more arguments, such as backend `options=`; name such a call in
  `NAMED_EXCEPTIONS` of `tests/compilation/test_tpu_compile_sites.py`, with
  the reason. A function whose signature takes `*args` or `**kwargs` is never
  dispatched directly; list it in that test's `THROUGH_DYNAMO`. The test
  fails on any other `torch.compile` call that passes those three arguments.

## 4. Derive, don't declare

- **R-4.1** **No string-based or attribute-probing dispatch.** No model-name
    matching, no `hasattr`/`getattr`-with-default on config objects, no
    dtype-by-string. Use `isinstance`, enums, and direct attribute access that
    fails loudly. Key behavior off capabilities, not names:

    ```python
    # Bad: if upstream renames the field, the default is returned forever —
    # no error, just silently wrong parallelism. And name matching breaks on
    # every finetune/renamed checkpoint.
    pp_size = getattr(parallel_config, "pipeline_parallel_size", 1)
    use_mrope = "qwen3" in model_config.model.lower()

    # Good: fails loudly on an upstream rename; keyed on the capability.
    assert isinstance(parallel_config, ParallelConfig)
    pp_size = parallel_config.pipeline_parallel_size
    use_mrope = model_config.uses_mrope
    ```

- **R-4.2** **Derive from argument shapes, not object state.** Logic that
    determines a value purely from the shapes/dtypes of weights and scales is
    robust to upstream changes. Question every argument that can be derived
    from another argument:

    ```python
    # Bad: caller must keep block_size consistent with the scale tensor.
    def dequant(w, scale, block_size): ...

    # Good: derived at the point of use; inconsistency is impossible.
    def dequant(w, scale):
        block_size = w.shape[-1] // scale.shape[-1]
    ```

- **R-4.3** **No env reads inside jitted/compiled functions.** Closed-over
    constants are a JAX footgun. Read envs in a thin wrapper and pass values as
    arguments, so one glance at the wrapper shows every env that affects
    behavior:

    ```python
    # Bad: the env is read at trace time and baked into the compiled graph.
    # Changing it later has no effect, and nothing reveals it was captured.
    @jax.jit
    def attention(q, k, v):
        if os.environ.get("USE_FANCY_PATH", "0") == "1":
            ...

    # Good: the un-jitted wrapper reads the env once and passes it in;
    # the jitted function is pure.
    def attention(q, k, v):
        return _attention_jit(q, k, v, use_fancy_path=envs.USE_FANCY_PATH)

    @functools.partial(jax.jit, static_argnames=("use_fancy_path", ))
    def _attention_jit(q, k, v, *, use_fancy_path):
        ...
    ```

- **R-4.4** **No hard-coded hardware constants.** VMEM/SMEM capacity, head-size
  alignment, cores-per-chip, device kind: use runtime queries
(`pltpu.get_tpu_info()`, `get_device_name()`, `get_dtype_packing()`), never
  `120 * 1024 * 1024` or `if "v6e" in name`. Prefer self-explanatory
  constants: `jnp.iinfo(jnp.int16).max`, not `32767`.
- **R-4.5** **No magic mesh-axis strings.** Define and use a shared
    axis-name constant; a hard-coded string breaks silently everywhere when
    the mesh layout changes. The good example in-repo is
    `distributed/ep_mesh.py`:

    ```python
    EP_AXIS_NAME = "d"
    def build_ep_mesh(axis_name: str = EP_AXIS_NAME): ...
    ```

    The anti-pattern is the literal `P("model")` repeated across
    `layers/core/` (e.g. `gdn_attention.py`, `attention_interface.py`) —
    every copy is a place a mesh-layout change can miss. New code uses a
    constant; touched code migrates.

- **R-4.6** **Config flows through vLLM's typed config**, never
  `additional_config` dict-digging wrapped in try/except. Use
  `ParallelConfig.data_parallel_size`, `load_config.load_format`; infer DP
  from the mesh axis size rather than re-reading a sharding dict. If a
  TPU-only field is unavoidable, extend the type rather than stuffing loose
  attributes onto `VllmConfig`.
- **R-4.7** **Typed containers over dicts/bools/sentinels.** Dataclass or
  NamedTuple over dict returns; one enum selector over N boolean flags;
  `int | None` over magic sentinel values (unless the sentinel genuinely
  unifies cases — then prefer the unification); mutually-exclusive bools
  become an enum; no `*args/**kwargs` pass-through in internal APIs; use
  separate classes for shared vs per-layer metadata so wrong access errors
  out instead of silently reading the wrong field.

## 5. Fail fast — no silent failure

- **R-5.1** **No defensive try/except, no bare excepts, no `except: pass`.**
  Catch a specific exception only where the pass is provably safe.
  `gc.collect()` and `atexit` hacks are band-aids indicating something else
  is broken — find it.
- **R-5.2** **Assert untested assumptions, especially in quantization and
  kernels**, where the failure mode is silently wrong numbers rather than a
  crash. An assert that fires is infinitely cheaper than a model that quietly
  produces garbage.
- **R-5.3** **Raise `NotImplementedError` + TODO for incomplete features —
  do not silently do the wrong thing.** Use `NotImplementedError` for
  unsupported options, not generic `RuntimeError`. The discriminator when
  widening a default (e.g. enabling a kernel for more models): an automatic
  fallback is acceptable only when it preserves correctness at a known perf
  cost and logs `warning_once` (R-1.7); when the result would be wrong or
  the config is unsupported, raise an actionable error instead — never fall
  back.
- **R-5.4** **Write error messages that tell the user the fix**: "unaligned
  dequantization requires an explicit block_size argument", not "invalid
  shape".
- **R-5.5** **Do not hide a dtype mismatch with a cast.** Adding
  `v = v.astype(k.dtype)` to make an error go away hides the real bug —
  find and fix the source of the dtype difference first.
- **R-5.6** **Guard recompilation with official APIs**
  (`jax.no_tracing`-style), wrapped so the raised error is actionable —
  never override private JAX internals. **Don't let a kernel-backend switch
  change a compiled function's traced signature** — the switch must error
  out instead.

## 6. Minimize surface area

- **R-6.1** **Question every new argument, flag, and env var.** If there is no
  case where a bool argument is the other value, remove the argument. Prefer
  implicit enablement from the use case over a user-facing knob. Before
  adding a tunable, ask: can a good default or heuristic be derived that
  works in most cases?
- **R-6.2** **Add a new env var/flag only as** one of: (a) a backend selector
  during a migration window — one enum value, not N bools, with its deletion
  condition stated; (b) a debug escape hatch that doesn't change defaults;
  (c) a documented quality/perf tradeoff dial whose exact mode stays
  available. **Never make tuning values (block sizes, thresholds, buffer
  sizes) knobs** — derive them from a cost model or add a tuned-table entry
  (P-16, optimization doc).
- **R-6.3** **Collapse special cases into existing arguments** when
  semantics allow: fold `zero_point` into `bias`; treat MLA as attention
  with `num_kv_heads=1`; decode and spec-decode must not behave differently.
- **R-6.4** **Unify parallelism paths.** One sharding formulation for DP and
  non-DP rather than `dp_size > 1` branches everywhere; share EP/TP override
  logic and vary only the dim size; don't mix `with_sharding_constraint` and
  `shard_map` idioms in one code path.
- **R-6.5** **Generalize from the mechanism, not the observed failure.** Gate
  a fix on the variable that actually drives the behavior
  (`actual_num_kv_heads == packing`), not on the one model/config where the
  bug was seen.
- **R-6.6** **Design for arbitrary checkpoints.** Branch on declared metadata
  (`quant_method` in `config.json`), never "works for the official checkpoint
  only". Checkpoint formats are standardized; modular loaders scale.

## 7. Diff discipline

- **R-7.1** **Small, single-purpose PRs**
  ([Small CLs](https://google.github.io/eng-practices/review/developer/small-cls.html)).
  Small, focused PRs get faster, more thorough reviews, make bugs easier to
  spot, conflict less, and are safer to revert. Aim for a soft target of ≤ 300
  changed lines (excluding baselines and lockfiles) doing one self-contained
  logical change. Carve-outs: pure deletions, atomic renames/moves with their
  caller updates, tiny dependent follow-ups, and larger cohesive diffs where
  splitting would be artificial may stay in one PR; reviewers may still ask to
  split smaller multi-purpose diffs. Very large designs need an RFC/design doc
  first. Each PR in a stack must pass tests on its own and cite its base PR
  explicitly.
- **R-7.2** **Refactor first, feature second.** Land the enabling refactor or
  cleanup as its own behavior-preserving PR before the feature/optimization PR
  that needs it.
- **R-7.3** **Do not include changes unrelated to the PR's purpose.** If a
  hunk is not needed for what the PR is about — reformatting of lines the
  change didn't touch, a rename done in passing, an unrelated typo fix —
  remove it or move it to its own PR. Good-but-off-topic improvements get
  re-landed separately.
- **R-7.4** **Every line must be justified.** The standard probe — for the
  author to preempt and the reviewer to ask — is: *"what happens if this line
  does not exist?"*
- **R-7.5** **No dead code.** Unused dependencies, skipped tests,
  commented-out debug code: delete. Superseded kernel versions are deprecated
  as soon as the successor reaches feature parity, and deleted once no
  caller remains. Every deliberately-kept
  alternate path documents why it exists and when to use it.
- **R-7.6** Update the PR branch by **rebase, never merge** — a merge commit
  can skip the pre-merge CI. WIP goes up as a Draft.
- **R-7.7** **A human reviews every changed line before the PR goes up.**
  However the code was produced, the human submitter must have read the full
  diff, be able to explain and defend each change end-to-end, and have run
  the relevant tests. Never send a diff containing lines nobody can account
  for.
- **R-7.8** **Check for duplicate work before opening a PR.** Search open
    issues and PRs for the same fix or feature first:

    ```bash
    gh issue view <issue_number> --repo vllm-project/vllm-torchtpu --comments
    gh pr list --repo vllm-project/vllm-torchtpu --state open \
        --search "<short area keywords>"
    ```

    If an open PR already addresses it, don't open another; if your approach
    is materially different, explain the difference on the issue first.

- **R-7.9** **No low-value busywork PRs.** Don't open one-off PRs for a
  single typo, an isolated style fix, or one mutable default. A mechanical
  cleanup lands only when it belongs to the same purpose as substantive work
  in the same PR (R-7.3); a cleanup that is neither same-purpose nor
  substantive enough to stand alone is simply not done — drop it (R-7.10).
  This does not ban standalone refactor PRs: an enabling refactor per R-7.2,
  or a cleanup PR that meaningfully reduces duplication or dead code, is
  substantive work, not busywork.
- **R-7.10** **Fail closed.** If the work turns out to be a duplicate,
  trivial busywork, or blocked by a gated-area conflict (R-2.7), stop and
  report what is missing instead of opening the PR anyway. This applies
  doubly to coding agents: returning a short explanation is the correct
  outcome, not a failure.
- **R-7.11** **PR descriptions name the mechanism, not the trigger.** The
  title states the general capability unlocked ("support fp8
  compressed-tensors MoE"), not the model that prompted it; the body is a
  terse bullet list of mechanisms; fix PRs state the original bug and the
  fix mechanism; perf PRs carry per-mode speedups and every PR carries an
  honest Limitations section when limitations exist (PR-1 and PR-4 in the
  optimization doc). When measurements cover non-public hardware or
  unreleased models (R-7.13), omit raw timings, traces, slice topologies,
  unreleased model names, and repro commands; state that results were
  verified privately by a reviewer and omitted per R-7.13, adding relative
  deltas if publishable.
- **R-7.12** **No internal-only references anywhere that lands in the public
  repo** — code, comments, yml, scripts, commit messages, PR text alike: no
  `go/` links, no `b/` bug numbers in comments (public issue trackers are
  fine), no personal GCS buckets in scripts or CI, no links to private
  notes. When code needs to cite the reasoning behind a design, inline the
  reasoning in the comment or cite a public source (vLLM source path, HF
  model card, published paper).
- **R-7.13** **No non-public TPU hardware, compiler internals, or
  unreleased-model results in code, comments, or PR text.** Do not include
  unreleased or internal TPU codenames, undocumented TPU ISA, low-level
  assembly, or microarchitecture claims with no public source (and no
  `pltpu.get_tpu_info()` or self-measured evidence), or closed-source Mosaic
  TPU or XLA compiler lowering passes or raw internal compiler error strings
  that have no public source. Public upstream sources (such as ops and
  errors in public `openxla/xla` or pinned `jax`, e.g., `tpu.matmul` in
  `jax/_src/pallas/mosaic/lowering.py`, and errors observable from pinned
  public PyPI `libtpu`), executable calls to public OpenXLA ops, and HLO or
  trace evidence from public hardware and released models that another rule
  asks for are allowed. Do not post raw timings, load times, slice
  topologies, traces, HBM logs, evals, unreleased model names, or repro
  commands from non-public hardware or unreleased models in code comments or
  PR text. When another rule asks for benchmark, eval, or memory evidence
  (PR-1, P-1, R-8.10, Q-3, Q-6), state in the PR description which results
  were verified privately by a reviewer and omitted per R-7.13, adding
  relative deltas if publishable. Reviewers trust this statement.

## 8. Tests

- **R-8.1** **Every production change under `src/vllm_torchtpu/` needs a unit
  test that exercises the real behavior** — the forward pass, not just weight
  processing; error paths too; real initialization over `mock.patch` where
  feasible. A test that merely imports the module doesn't count.
- **R-8.2** **A regression test must fail without the fix.** If reverting the
  fix doesn't turn the test red, the test isn't testing the fix.
- **R-8.3** **Parametrize, don't clone.** Factor setup/inference/assertion
  helpers out of giant tests; verify parametrization actually flows into the
  code under test (a decorator param that is silently ignored still passes).
- **R-8.4** **Verify tests are wired into CI.** Green CI ≠ code exercised —
  check the pipeline yml ignore lists and markers (`tpu_test`, `multichip`,
  `nightly`). Unmarked tests run on the CPU agent. Mark tests correctly: a
  test that needs a TPU must carry `tpu_test`, and a mock-only test must not
  require a TPU or multichip agent.
- **R-8.5** **Tests must run on the smallest hardware that exercises the
  behavior.** Coverage that only exists on large/pod configurations doesn't
  count as coverage.
- **R-8.6** Accuracy tests are generic harnesses: model, config, and threshold
  are arguments, not hard-coded per model.
- **R-8.7** For MagicMock-heavy tests: explicitly set every attribute the code
  under test reads. MagicMock auto-creates missing attributes, and
  arithmetic/iteration over a Mock fails silently (empty iterators, more
  Mocks) instead of raising.
- **R-8.8** **Design the test before writing it.** Answer four questions
  first: what is the module for, what is its I/O contract, what failure am I
  guarding against, and what is the cheapest level that catches it (unit
  over integration over e2e)? Then: extend existing test files, fixtures,
  and helpers before creating a new file; assert observable behavior through
  public APIs and state the intent in the test name or docstring; one
  behavior per test with the smallest setup that triggers it. If the test
  diff dwarfs the code change, cut scope. Flaky tests are worse than no
  tests.
- **R-8.9** **No one-off kernel benchmarks in `tests/`.** Correctness belongs
  in pytest; perf measurement belongs in the benchmark harness. A
  timing-based assert in a unit test is a flake generator.
- **R-8.10** **Run evals proactively for model-affecting changes.** Any
  change that can affect output, accuracy, or serving behavior ships with
  eval/benchmark results in the PR description — don't wait for a reviewer
  to ask. (Quantization changes follow the stricter Q-3 standard in the
  optimization doc.) When eval or benchmark results come from non-public
  hardware or unreleased models (R-7.13), verify them privately with a
  reviewer and note in the PR description that they are omitted per R-7.13.

---

## Reference / further reading

Background material for the rules above.

- [vLLM plugin system](https://docs.vllm.ai/en/latest/design/plugin_system/):
  the entry points and registration hooks §2 and R-3.5 build on.
- [Google Python Style Guide](https://google.github.io/styleguide/pyguide.html):
  the style baseline for R-1.1.
- [Small CLs](https://google.github.io/eng-practices/review/developer/small-cls.html):
  how and why to split changes into small, single-purpose PRs (R-7.1, R-7.2).
- [optimization_best_practices.md](optimization_best_practices.md): PR
  discipline (PR-x), performance (P-x), and quantization (Q-x) rules, and its
  own reference list for TPU hardware and kernel material.

## Author checklist (run before sending a PR)

1. **Scope** — duplicate-work check done, not busywork (R-7.8, R-7.9);
   single purpose; refactor pre-landed; stacked base cited; no drive-by
   reformatting. (R-7.x)
2. **Reuse & placement** — nothing reimplements a vLLM / vllm-torchtpu /
   Pallas utility; code sits in the right directory per R-2.1; interface
   files thin; kernels dependency-free; no model-specific logic in shared
   files; dead and superseded code deleted. (R-2.x, R-3.x)
3. **Description** — title names the general capability, not the triggering
   model; mechanism bullet list; fix PRs state the bug and the fix
   mechanism; per-mode speedups for perf PRs; numeric + performance
   validation for quant PRs; honest Limitations section. (R-7.11; Q-3 in
   the optimization doc)
4. **Evidence** — xprof trace for hot-path claims; before/after eval on the
   same rig for numerics; eval results attached for any model-affecting
   change (R-8.10); HLO diff for "no compiler impact" claims; before/after
   HBM logs and load times for weight-loading changes. For non-public
   hardware or unreleased models, any of these is instead noted as verified
   privately by a reviewer and omitted per R-7.13. (Optimization doc:
   P-1–P-4, Q-3, Q-6)
5. **No new knobs** unless one of R-6.2's three cases applies; tuning values
   are tabled or derived, never knobs.
6. **Derived values** — nothing hard-coded that `pltpu.get_tpu_info()`,
   shapes, axis-name constants, or config metadata can provide. (R-4.x)
7. **Fail-fast** — asserts on untested configs; `NotImplementedError` + TODO
   for gaps; actionable errors; no bare excepts. (R-5.x)
8. **Tests** — exercise the forward pass; fail without the fix;
   parameterized; wired into CI with correct markers; runnable on small
   hardware. (R-8.x)
9. **Thresholds** — CI perf thresholds updated in the same PR if performance
   moved. (PR-1, optimization doc)
10. **Hygiene** — `pre-commit run --all-files` clean; 88 columns; license
    headers; explicit imports; no internal links or non-public compiler
    internals. (R-1.x, R-7.12, R-7.13)
11. **Lifecycle** — WIP as Draft; branch updated by rebase, never merge;
    nothing merges until CI is green on the current head; every changed line
    read and defensible by the human submitter (R-7.7).

---

## Appendix — rationale for "Derive, don't declare"

Every **declared** copy of a derivable value — a config knob, env var, magic
number, or cached member variable — creates an invariant that must be
maintained by hand: the declared value has to stay consistent with the
tensor shape, checkpoint layout, hardware, or mesh it mirrors. Nothing
enforces that consistency; humans and agents do, on every future change.
Derived values don't have this failure mode:

- **Upstream churn.** This repo sits on a fast-moving vLLM. When upstream
  changes a shape, a field, or a layout, code that derives the value at the
  point of use keeps working; a declared copy goes stale with no error.
- **Staleness is silent.** In an inference stack, a stale declared value
  usually doesn't crash — it produces silently wrong numerics or a perf
  cliff, the most expensive class of bug to detect (the same failure mode
  R-5.2 guards against).
- **Surface area.** Every knob must be documented, tested across its
  settings, and correctly set by every user; a derived value costs none of
  that (R-6.1).
- **Reviewability.** A derivation shows *why* the value is what it is; a
  literal `128` shows nothing, and the reviewer must reconstruct the
  reasoning to check it.

The practical test, for authors and reviewers alike: for any constant,
argument, or config field, ask *"can this be computed from something already
in scope — a shape, a dtype, `pltpu.get_tpu_info()`, the mesh, the vLLM
config?"* If yes, compute it there (R-4.2–R-4.7). If it genuinely cannot be
derived, prefer a tuned-table entry with a stated derivation over a
user-facing knob (P-15 and P-16 in the optimization doc).
