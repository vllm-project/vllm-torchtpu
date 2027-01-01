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
`after_warmup`, `try_forward`, `on_kv_cache_config`,
`warmup_failure_is_fatal`, `sample_verify_chunk`, `verify_logits`,
`skip_verify_precompile` and `precompile`. A factory may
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


class PipelinePhaseDriver:
    """Optional model-owned multi-phase pipeline driver (e.g. folded PP4).

    Installed via ``ModelHooks.get_pipeline_driver(runner)`` once the model is
    loaded. Every default leaves the runner's stock linear pipeline path
    unchanged.
    """

    handles_outgoing_topk: bool = False

    @property
    def is_active(self) -> bool:
        """Whether this stage runs decoupled multi-phase microbatch scheduling."""
        return False

    def set_next_step_probe(self, probe: Callable[[], bool] | None) -> None:
        """Register an optional non-blocking lookahead probe on worker RPCs."""

    def on_model_loaded(self, runner: Any) -> None:
        """Called in ``load_model`` under PP > 1 to configure stage buffers."""

    def extra_hbm_reserve_bytes(self, runner: Any) -> int:
        """Additional per-stage HBM bytes reserved before KV cache sizing."""
        return 0

    def on_kv_cache_ready(self, runner: Any) -> Any:
        """Build the pipeline hand-off and allocate persistent phase buffers."""
        return None

    def run_chunk(
        self,
        runner: Any,
        *,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None,
        attn_metadata: dict[str, Any],
        num_tokens_padded: int,
        num_reqs: int,
        trace_kwargs: dict[str, Any],
        more_chunks_in_step: bool,
    ) -> None:
        """Run one real forward chunk through the phase driver."""
        raise NotImplementedError

    def run_dummy_chunk(
        self,
        runner: Any,
        bucket: int,
        *,
        more_chunks_in_step: bool,
        dp_lockstep: bool = True,
    ) -> None:
        """Run one DP-lockstep dummy chunk through the phase driver."""
        raise NotImplementedError

    def run_handoff_warmup(
        self,
        runner: Any,
        *,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None,
        attn_metadata: dict[str, Any],
        num_tokens: int,
    ) -> None:
        """Exercise all phases across the ICI hand-off during warmup."""
        raise NotImplementedError

    def drain_pending(self, runner: Any) -> None:
        """Complete any deferred phase state before non-driver or idle steps."""

    def drain_handoff(self) -> None:
        """Wait for queued asynchronous hand-off sends."""

    def augment_forward_kwargs(self, kwargs: dict[str, Any]) -> None:
        """Attach optional synchronous exchange kwargs for non-pipelined runs."""

    def end_last_stage_forward(
        self, num_tokens: int, hidden_states: torch.Tensor
    ) -> None:
        """Complete the last pipeline stage's hand-off with its output tensor."""

    def close(self, runner: Any = None) -> None:
        """Release phase buffers and close underlying hand-off resources."""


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

    def get_pipeline_driver(self, runner: Any) -> PipelinePhaseDriver | None:
        """Optional multi-phase pipeline driver for PP > 1 (`None`: stock)."""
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

_FACTORIES: dict[str, ModelAdapterFactory] = {}
_SETUPS: dict[str, ModelSetup] = {}


def register_model_adapter(
    architectures: Iterable[str],
    factory: ModelAdapterFactory,
    setup: ModelSetup | None = None,
) -> None:
    """Serve `architectures` with the hooks or adapter `factory(runner)`
    returns; `setup(vllm_config)`, if given, runs at the start of the
    runner's ``__init__``.

    Called from a model directory's registration hook. A later registration
    for the same architecture replaces the earlier one. Raises `TypeError`
    for a bare string, a non-string architecture or a non-callable `factory`
    or `setup`, and `ValueError` for no architectures or an empty name.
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


def run_model_setup(vllm_config: Any) -> None:
    """The registered setup for `vllm_config`'s architecture, if any."""
    model_config = getattr(vllm_config, "model_config", None)
    setup = _SETUPS.get(str(getattr(model_config, "architecture", "")))
    if setup is not None:
        setup(vllm_config)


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
