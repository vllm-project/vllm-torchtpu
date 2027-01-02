# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Optional model-owned runner extension, selected once before weight loading.

A model directory registers an adapter factory for its architectures; the
runner asks for one in `load_model`. With no registration (the default) the
selection returns None and the ordinary runner and cache paths are unchanged.

`ModelHooks` holds the runner's generic hook points, each a no-op by default
and named for where it runs, never for a model: `on_load`,
`profile_in_warmup`, `before_capture`,
`after_warmup`, `try_forward`, `on_kv_cache_config`, `kv_cache_budget`,
`connector_kv_caches`, `warmup_failure_is_fatal`, `sample_verify_chunk`,
`verify_logits`, `skip_verify_precompile`, `precompile` and
`get_model_all_reduce`. A factory may
return a bare `ModelHooks` (the runner keeps its own inputs and cache; only
the hooks apply) or a `ModelAdapter`, which subclasses it. `runner.model_hooks` is
always set (`ModelHooks()` with no registration), so call sites do not branch.
A registration's ``setup(vllm_config)`` runs first thing in the runner's
``__init__``, for what the model needs registered before the runner builds
(its proposer, compile key or feature plan).

An adapter subclasses `ModelAdapter`. It owns the input snapshot of each step,
the dummy/profile forward and its KV cache lifecycle; the model forward then
receives explicit kwargs rather than consulting runner state. The optional
hooks (`bind_draft`, `precompile_fused_inputs`, `kv_cache_memory_budget`,
`build_attention_metadata`) are declared here with no-op defaults, so the
runner calls them directly.

`SparseMLAKVLayout` is a layer-side declaration: a model's sparse MLA layer
class lists it as a base to tell the KV cache manager how its cache is laid
out.

The module imports no framework at load time (torch and vLLM only for type
checking), so a model directory's import-free `register()` can call
`register_model_adapter`.
"""

from __future__ import annotations

import abc
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from vllm_torchtpu.logger import init_logger

if TYPE_CHECKING:
    import torch

    from vllm_torchtpu.distributed.tpu_communicator import ModelAllReduce
    from vllm_torchtpu.kv_cache_materializer import LayerKVCache

logger = init_logger(__name__)


@dataclass(frozen=True, kw_only=True)
class ModelInputSnapshot:
    """What the runner hands an adapter for one forward chunk."""

    token_store: torch.Tensor
    row_start: int
    num_requests: int
    num_tokens_padded: int
    attention_metadata: dict[str, Any]
    input_ids: torch.Tensor


@dataclass(frozen=True, kw_only=True)
class ForwardInputs:
    """`TPUModelRunner.forward_model`'s arguments, for `try_forward`."""

    input_ids: torch.Tensor | None
    positions: torch.Tensor
    inputs_embeds: torch.Tensor | None = None
    intermediate_tensors: Any = None
    model_kwargs: dict[str, Any] | None = None


@dataclass(frozen=True, kw_only=True)
class VerifyChunk:
    """`TPUModelRunner._sample_spec_verify_chunk`'s arguments, for
    `sample_verify_chunk`."""

    logits: Any
    md: Any
    grammar_output: Any
    scheduler_output: Any
    cur_start_idx: int
    cur_end_idx: int
    all_greedy: bool
    sampling_generator: torch.Generator | None
    top_tokens: bool = False
    min_toks: Any = None
    processors: Sequence[Any] = ()
    # Set by sample_tokens' verify loop (None/0 elsewhere, e.g. warmup): the
    # chunk's mamba slot groups and request count (the post-verify read-offset
    # update) and the drafter chunk it verifies (None when the step has no
    # per-chunk drafter inputs).
    mamba_indices: Any = None
    num_reqs: int = 0
    draft_chunk: Any = None


class SparseMLAKVLayout:
    """A sparse MLA layer that declares how its KV cache differs from pages
    of whole blocks over the whole context.

    The layer class lists this as a base and sets the attributes; the KV cache
    manager reads them from layers of this type
    (`kv_cache_manager.sparse_page_tokens`, `sparse_block_tokens`). A sparse
    MLA layer of any other type keeps both defaults.
    """

    # The TP ranks that split the layer's cache by token: a rank's page holds
    # 1/n of a block. 0: every rank keeps pages of whole blocks.
    kv_token_shards: int = 0
    # With `kv_token_shards`, the tokens a rank's page must hold (the layer's
    # kernels keep the keys of a unit, such as one word of a selection mask,
    # on one rank), so a block holds `kv_token_shards` such pages.
    kv_shard_page_tokens: int = 0
    # The tokens the layer's KV group keeps (vLLM gives it a sliding-window
    # group), or None for a cache over the whole context.
    kv_sliding_window: int | None = None


class ModelHooks:
    """Generic runner hook points; every default leaves the runner's own
    path unchanged. Subclass and override the ones a model needs."""

    def on_load(self, runner: Any) -> None:
        """End of `load_model` (target, draft and samplers loaded)."""

    def profile_in_warmup(self, runner: Any) -> bool:
        """`profile_run`: True compiles its one bucket inside a
        `shape_variants.warmup()`, so a token-count branch takes the side that
        bucket serves with and the KV cache leaves room for it. False (the
        default) compiles it outside one, on the branch's other side."""
        return False

    def before_capture(self, runner: Any) -> None:
        """Start of `capture_model`, once the token buckets are final and
        before the stock precompile."""

    def after_warmup(self, runner: Any) -> None:
        """End of `capture_model`: every program is warmed; steps from here
        on serve real requests."""

    def try_forward(self, runner: Any, inputs: ForwardInputs) -> tuple | None:
        """Start of `forward_model`: (hidden_states, aux_hidden_states) when
        the model runs this forward itself, else None (the stock forward)."""
        return None

    def on_kv_cache_config(self, runner: Any, kv_cache_config: Any) -> None:
        """`initialize_kv_cache`, after the runner set its prefill checkpoint
        units and before the cache is allocated."""

    def kv_cache_budget(self, runner: Any, available: int) -> int:
        """The part of the measured KV budget (`available` bytes) the KV
        cache may take.

        A model that keeps per-block state outside its KV cache spec (side
        buffers addressed by the block table) returns less, so the blocks
        vLLM sizes from the budget leave room for that state.
        """
        del runner
        return available

    def connector_kv_caches(self, runner: Any) -> dict[str, torch.Tensor]:
        """Per-block side buffers (first dimension: the KV block count) that
        the host KV offload saves and loads with each block, keyed by a name
        no KV cache layer uses; the runner registers them with the KV caches.
        The runner also copies their rows with the KV blocks that the
        scheduler copies (copy-on-write of a partial prefix-cache hit).

        Only `TPURaidenOffloadingConnector` moves them, and only for a
        multi-shape KV layout, which it registers array by array (MLA caches
        of two geometries, or `SharedFeatures.sparse_mla_kv_arrays_multi_shape`).
        Any other KV connector (P/D included), a layout of one array per
        block, pipeline parallelism and `staging_blocks` raise with a
        non-empty result. A model that returns any registers
        `connector_side_bytes` with its adapter, so the host store sizes each
        host block with them within `cpu_bytes_to_use`.
        """
        del runner
        return {}

    def sample_verify_chunk(self, runner: Any, chunk: VerifyChunk) -> Any | None:
        """Top of `_sample_spec_verify_chunk`: the chunk's
        [num_reqs, 1 + K] selected tokens when the model samples it, else
        None (the stock rejection sampler). When `chunk.mamba_indices` is set
        (sample_tokens' verify loop) the model may return (tokens,
        read_offsets) instead, if its verify program also wrote the chunk's
        post-verify mamba read offsets; the runner then skips its own update
        and uses these offsets."""
        return None

    def verify_logits(
        self,
        runner: Any,
        scheduler_output: Any,
        hidden_states: torch.Tensor,
        logits_indices: torch.Tensor,
        md: Any = None,
        cur_start_idx: int = 0,
        cur_end_idx: int = 0,
    ) -> Any | None:
        """A spec-verify chunk's logits (any object `sample_verify_chunk`
        understands) when the model computes them, else None (the stock
        `compute_logits`). ``md`` is the chunk's spec-decode metadata and
        [cur_start_idx, cur_end_idx) its input-batch rows. Not called for
        top-tokens or distributed-sampling chunks, nor in a step where a
        request asks for logprobs (`gather_logprobs` reads the stock
        logits). Under data-parallel lockstep an idle engine's `_dummy_run`
        issues `compute_selected_logits`, so the result must come from the
        same TP collective."""
        return None

    def skip_verify_precompile(self, runner: Any) -> bool:
        """`capture_model` with an async drafter, before the stock
        rejection-sampler verify warm-up: True skips that warm-up, False (the
        default) runs it. Only a predicate: a model that returns True warms
        the verify programs its steps run in `precompile`. The top-tokens
        verify warm-up runs whenever `_greedy_head_owner` is set, whatever
        this returns."""
        return False

    def warmup_failure_is_fatal(
        self, runner: Any, exc: Exception, *, will_retry: bool = False
    ) -> bool:
        """Whether a synthetic spec-decode warmup failure (one request, or a
        batched decode/mixed step) is re-raised, after its synthetic
        requests are torn down, instead of logged and skipped. False: every
        failure is skipped, as before.

        ``will_retry`` is True on a one-request warmup's first attempt,
        which `_warmup_spec_decode` retries once (the retry absorbs a
        cold-compile failure), so a model can wait for the last attempt.
        Called only when the spec warmup runs: not with `SPEC_WARMUP=0`,
        `enforce_eager`, no async drafter or a non-empty batch, nor for a
        request size the KV cache has too few blocks for (skipped, not
        failed)."""
        return False

    def precompile(self, runner: Any) -> None:
        """`capture_model`, after the stock spec-decode precompiles: warm the
        model's own programs. Runs inside `_precompile_timed` (under
        `torch.no_grad()`, as serving does)."""

    def get_model_all_reduce(self, runner: Any) -> ModelAllReduce | None:
        """`load_model`, once the model and its drafter are loaded: the TP
        all-reduce to install (`tpu_communicator.install_model_all_reduce`),
        or None (the default) for vLLM's all-reduce. Must give the same
        answer on every rank: a rank that gets None skips the install's
        agreement all-gather, which the other ranks then wait in."""
        return None


class ModelAdapter(ModelHooks, abc.ABC):
    """Model-owned runner extension; subclass it to opt in.

    Attributes:
        supports_pipeline_parallel: Set True on subclasses that support
            pipeline parallelism (`pipeline_parallel_size > 1`), including
            handling `through_handoff=True` in `dummy_run` and binding draft
            layers only on the last pipeline stage.
    """

    supports_pipeline_parallel: bool = False

    @abc.abstractmethod
    def bind_model(self, model: torch.nn.Module) -> None:
        """Called once the target model is loaded."""

    @abc.abstractmethod
    def begin_step(self) -> torch.Tensor:
        """Start a step; returns the token store the step's snapshots carry."""

    @abc.abstractmethod
    def prepare_inputs(self, snapshot: ModelInputSnapshot) -> dict[str, Any]:
        """The model kwargs for one forward chunk."""

    @abc.abstractmethod
    def dummy_run(
        self,
        num_tokens: int,
        num_reqs: int,
        profile_prefix: int | None = None,
        *,
        dp_lockstep: bool = False,
        through_handoff: bool = False,
    ) -> float | None:
        """The dummy/profile forward; returns the wall time in ms when profiling.

        The runner passes `through_handoff=True` only when
        `supports_pipeline_parallel` is True, during pipeline hand-off warmup.
        """

    @abc.abstractmethod
    def get_kv_cache_spec(self) -> dict[str, Any]:
        """The KV cache spec of every layer that needs a cache."""

    @abc.abstractmethod
    def initialize_kv_cache(self, config: Any) -> dict[str, LayerKVCache] | None:
        """Allocate the cache for `config`; returns its live named buffers.

        The runner's ordinary cache bookkeeping is skipped on this path, so
        the adapter must set what the runner's step reads: `kv_cache_config`
        (to `config`), `attn_groups` and `kv_caches` are checked right after
        this call; the input batch's block tables and any mamba slot state
        are the adapter's too. Returning None is only valid without a KV
        connector.
        """

    def bind_draft(self, drafter: Any) -> None:  # noqa: B027
        """Called after the draft model loads; binds the draft's own layers."""

    def precompile_fused_inputs(  # noqa: B027
        self,
        num_tokens_paddings: Sequence[int],
        rows_options: Sequence[int | None],
    ) -> None:
        """Precompile the adapter's input programs (a row option may be None)."""

    def build_attention_metadata(
        self, ctx: Any, num_reqs_padded: int
    ) -> dict[str, Any] | None:
        """Per-layer attention metadata for the runner's current walk, if owned.

        Called at the start of `TPUModelRunner._build_attention_metadata`, with
        the walk's `AttentionMetadataBuilderContext` and padded request count,
        from `_prepare_inputs` (each step chunk) and from the EAGLE drafter's
        `_build_draft_attn_metadata` (draft walks). Not called from dummy runs
        (`_dummy_run` hands them to `dummy_run` first) nor from DFlash, which
        uses `build_attention_metadata_for_layers`. Returning None (the
        default) keeps the runner's own group walk.

        Owned metadata skips the walk's `stage_block_table_uploads` and every
        `AttentionMetadataBuilder.build`. So when
        `ctx.unified_mamba_state_indices` is a list (unified pool with spec
        decode), the adapter appends each mamba group's per-request state
        block ids to it, as the builders do: the runner reads the list after
        the forward for the read-offset update.

        TODO: remove this hook once each piece of the Qwen3.8
        adapter's metadata logic (#3567) is ported into
        `layers/core/attention_metadata.py` / `_build_attention_metadata` as a
        default-off `SharedFeatures` field (one PR per piece, each with an
        A/B) and no adapter overrides it.
        """
        return None

    def kv_cache_memory_budget(self) -> int | None:
        """HBM bytes the KV cache takes, if the adapter sizes it itself.

        When not None, the worker uses this number as the KV budget in place
        of the measured one; the adapter is responsible for leaving room for
        anything its configuration needs (including
        `runner.pp_handoff_hbm_reserve_bytes()` under pipeline parallelism).
        """
        return None


ModelAdapterFactory = Callable[[Any], ModelHooks | None]
ModelSetup = Callable[[Any], None]
ConnectorSideBytes = Callable[[Any, Any], int]

_FACTORIES: dict[str, ModelAdapterFactory] = {}
_SETUPS: dict[str, ModelSetup] = {}
_SIDE_BYTES: dict[str, ConnectorSideBytes] = {}


def register_model_adapter(
    architectures: Iterable[str],
    factory: ModelAdapterFactory,
    setup: ModelSetup | None = None,
    *,
    connector_side_bytes: ConnectorSideBytes | None = None,
) -> None:
    """Serve `architectures` with the hooks or adapter `factory(runner)`
    returns; `setup(vllm_config)`, if given, runs at the start of the
    runner's ``__init__``. `connector_side_bytes(vllm_config,
    kv_cache_config)`, if given, gives the bytes per KV block of the side
    buffers the hooks' `connector_kv_caches` returns
    (`connector_side_bytes_per_block`). The scheduler and every worker call
    it, so it may read only fields that every process sees with the same
    value, as `SharedFeatures` requires. `cache_config.block_size` isn't
    one: the engine core may lower it to the smallest prefix-cacheable group
    block before it builds the scheduler.

    Called from a model directory's registration hook. A later registration
    for the same architecture replaces the earlier one. Raises `TypeError`
    for a bare string, a non-string architecture or a non-callable `factory`,
    `setup` or `connector_side_bytes`, and `ValueError` for no architectures
    or an empty name.
    """
    if isinstance(architectures, str):
        raise TypeError(
            f"architectures must be a collection of names, not the string "
            f"{architectures!r}"
        )
    architectures = tuple(architectures)
    if not architectures:
        raise ValueError("register_model_adapter needs at least one architecture")
    for arch in architectures:
        if not isinstance(arch, str):
            raise TypeError(f"architecture names must be str, got {arch!r}")
        if not arch:
            raise ValueError("architecture names must not be empty")
    if not callable(factory):
        raise TypeError(f"model adapter factory {factory!r} is not callable")
    if setup is not None and not callable(setup):
        raise TypeError(f"model setup {setup!r} is not callable")
    if connector_side_bytes is not None and not callable(connector_side_bytes):
        raise TypeError(
            f"connector_side_bytes {connector_side_bytes!r} is not callable"
        )
    for arch in architectures:
        previous = _FACTORIES.get(arch)
        if previous is not None and previous is not factory:
            logger.warning(
                "Model adapter for %s: %r replaces %r", arch, factory, previous
            )
        _FACTORIES[arch] = factory
        if setup is None:
            _SETUPS.pop(arch, None)
        else:
            _SETUPS[arch] = setup
        if connector_side_bytes is None:
            _SIDE_BYTES.pop(arch, None)
        else:
            _SIDE_BYTES[arch] = connector_side_bytes


def run_model_setup(vllm_config: Any) -> None:
    """The registered setup for `vllm_config`'s architecture, if any."""
    model_config = getattr(vllm_config, "model_config", None)
    setup = _SETUPS.get(str(getattr(model_config, "architecture", "")))
    if setup is not None:
        setup(vllm_config)


def connector_side_bytes_per_block(vllm_config: Any, kv_cache_config: Any) -> int:
    """Bytes per KV block, on each rank, of the side buffers that the model's
    `ModelHooks.connector_kv_caches` returns, from the `connector_side_bytes`
    its registration gave; 0 without one.

    The host KV store sizes its blocks from it in the scheduler and in every
    worker, before the model allocates the buffers. The runner checks the
    buffers it registers against it.
    """
    side_bytes = _SIDE_BYTES.get(vllm_config.model_config.architecture)
    if side_bytes is None:
        return 0
    value = int(side_bytes(vllm_config, kv_cache_config))
    if value < 0:
        raise ValueError(f"connector_side_bytes gave {value} bytes per block")
    return value


def select_model_adapter(runner: Any) -> ModelHooks | None:
    """The registered hooks or adapter for the runner's architecture, else
    None."""
    factory = _FACTORIES.get(runner.model_config.architecture)
    if factory is None:
        return None
    hooks = factory(runner)
    if hooks is not None and not isinstance(hooks, ModelHooks):
        raise TypeError(
            f"model adapter factory {factory!r} returned "
            f"{type(hooks).__name__}, which is not a ModelHooks"
        )
    return hooks


NO_HOOKS = ModelHooks()


def model_hooks(runner: Any) -> ModelHooks:
    """`runner.model_hooks`, or the no-op hooks for a runner built without
    `__init__` (tests)."""
    hooks = getattr(runner, "__dict__", {}).get("model_hooks")
    return hooks if isinstance(hooks, ModelHooks) else NO_HOOKS


def hooks_own_verify(hooks: ModelHooks) -> bool:
    """Whether `hooks` override `verify_logits` or `sample_verify_chunk`, so
    the model may compute or sample its spec-verify chunks itself."""
    cls = type(hooks)
    return (
        cls.verify_logits is not ModelHooks.verify_logits
        or cls.sample_verify_chunk is not ModelHooks.sample_verify_chunk
    )
