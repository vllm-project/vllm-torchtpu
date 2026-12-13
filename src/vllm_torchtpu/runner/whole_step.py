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
"""TPU_MINIMAX_M3_WHOLE_STEP: the backbone forward and the fused
post-backbone program of a decode step as one compiled program.

The backbone reads the target step's contexts (vLLM forward context, the
model-wrapper context, the KV connector agent, the token padding state); the
drafter reads its own (`DFlashProposer.fold_contexts`). One program holds
both, so the region switches these module globals in the traced body: the
drafter's values are captured on the host before the launch
(`capture_step_globals`) and passed in, and `swap_step_globals` sets them
between the verify and the drafter and restores the target's after it.
Dynamo replays the stores after the graph runs, so the host sees the target
step's globals again once the region returns.
"""

from __future__ import annotations

import contextlib
import functools
from typing import Any, NamedTuple

import torch

from vllm_torchtpu import envs


def mode() -> str:
    """Off ("0"), one program ("post"), two launches ("post_split") or one
    program that also holds the step's input fix-ups ("all")."""
    return envs.TPU_MINIMAX_M3_WHOLE_STEP


def enabled() -> bool:
    return mode() != "0"


@functools.lru_cache(maxsize=8)
def _parse_tokens(setting: str) -> frozenset[int] | None:
    # "/" also separates (EXTRA_SERVER_ENV is itself a comma list).
    values = [v.strip() for v in setting.replace("/", ",").split(",") if v.strip()]
    if not values:
        return None
    try:
        return frozenset(int(v) for v in values)
    except ValueError:
        raise ValueError(
            "TPU_MINIMAX_M3_WHOLE_STEP_TOKENS: expected a comma or / list of token "
            f"buckets, got {setting!r}"
        ) from None


def allowed_tokens() -> frozenset[int] | None:
    """The token buckets TPU_MINIMAX_M3_WHOLE_STEP_TOKENS lets the whole step
    take; None: every bucket."""
    return _parse_tokens(envs.TPU_MINIMAX_M3_WHOLE_STEP_TOKENS)


def tokens_allowed(num_tokens: int) -> bool:
    allowed = allowed_tokens()
    return allowed is None or num_tokens in allowed


# Set while a whole-step region traces or runs, so model code can leave out
# what only the bucket-ladder trace needs (e.g. an MKB anchor op that pins the
# ladder's input order: a static per-key trace has no ladder). Read it with
# `in_region()`; Dynamo guards on its value, so the region's graphs and the
# vLLM-compiled backbone's never mix.
_IN_REGION = False


def in_region() -> bool:
    return _IN_REGION


@contextlib.contextmanager
def region_active():
    global _IN_REGION
    saved = _IN_REGION
    _IN_REGION = True
    try:
        yield
    finally:
        _IN_REGION = saved


# The guard source of what the backbone reads off the target step's vLLM
# forward context (`get_forward_context()` reads its module global).
TARGET_CONTEXT_SOURCE = "G['__import_vllm_dot_forward_context']._forward_context."


_GUARD_VALUE_TYPES = (int, float, bool, str, bytes, type(None))


def _guard_value(value) -> str:
    """A guard's value for the dropped-guards log, never raising: scalars by
    repr, anything else by type name. A guard can hold the metadata object
    itself, and AttentionMetadata's dataclass repr raises on its unset
    init=False fields (query_start_loc_cpu), inside Dynamo's guard build."""
    if isinstance(value, _GUARD_VALUE_TYPES):
        return repr(value)
    if isinstance(value, (tuple, list)) and all(
        isinstance(v, _GUARD_VALUE_TYPES) for v in value
    ):
        return repr(value)
    return f"<{type(value).__name__}>"


def guard_filter(entries) -> list[bool]:
    """Dynamo guard filter of the regions that trace the backbone: drops the
    value guards (Python constants, ids, types) on what the backbone reads
    off the target step's forward context and keeps every other guard, the
    tensor guards on that metadata included.

    vLLM compiles the backbone from one trace with no guards, so those values
    are already constants of today's served program, fixed at its trace; a
    region that kept their guards recompiled whenever one changed (a served
    step's metadata ints differ from the warm-up's and from step to step).
    The drafter's metadata, read after the region swaps the step globals in,
    is guarded through the region's arguments and stays guarded."""
    keep = [
        not (
            e.name.startswith(TARGET_CONTEXT_SOURCE)
            and e.guard_type != "TENSOR_MATCH"
        )
        for e in entries
    ]
    dropped = sorted(
        {
            f"{e.name[len(TARGET_CONTEXT_SOURCE):]} {e.guard_type}"
            + (f"={_guard_value(e.value)}" if getattr(e, "has_value", False) else "")
            for e, k in zip(entries, keep)
            if not k
        }
    )
    if dropped:
        # Once per compile: what the program now holds as trace-time
        # constants of the target metadata (auditable against the A/B).
        from vllm_torchtpu.logger import init_logger

        init_logger(__name__).info(
            "TPU_MINIMAX_M3_WHOLE_STEP: dropped %d value guards on the target "
            "forward context: %s",
            len(dropped),
            "; ".join(d[:160] for d in dropped[:200]),
        )
    return keep


class _DraftPaddingUnset:
    """The token padding state the drafter sees inside a one-program step.

    The padding mask is one device buffer shared by every forward on the
    rank, written from the host before a forward. Inside one program it can
    hold only the target step's rows, so the drafter's `mark_padding` is
    skipped and a drafter that reads the mask (a MoE draft layer) fails the
    trace here instead of reading the target's rows."""

    def _refuse(self, *args: Any, **kwargs: Any):
        raise RuntimeError(
            "TPU_MINIMAX_M3_WHOLE_STEP=post: the drafter read the token "
            "padding mask; use post_split (the drafter keeps its own mask)"
        )

    get_local_padding_mask = _refuse
    update = _refuse

    @property
    def local_padding_mask(self) -> torch.Tensor:
        return self._refuse()


DRAFT_PADDING_UNSET = _DraftPaddingUnset()


class StepGlobals(NamedTuple):
    forward_context: Any
    wrapper_context: Any
    kv_connector_agent: Any
    padding_state: Any


def _modules():
    import vllm.distributed.kv_transfer.kv_transfer_state as kv_transfer_state
    import vllm.forward_context as forward_context

    from vllm_torchtpu.layers.adapter import token_padding
    from vllm_torchtpu.models.vllm import vllm_model_wrapper_context

    return forward_context, vllm_model_wrapper_context, kv_transfer_state, token_padding


def read_step_globals() -> StepGlobals:
    fc, wrapper, kv, padding = _modules()
    return StepGlobals(
        fc._forward_context,
        wrapper._vllm_model_wrapper_context,
        kv._KV_CONNECTOR_AGENT,
        padding._padding_state,
    )


def capture_step_globals(
    contexts: contextlib.AbstractContextManager, padding_state: Any
) -> StepGlobals:
    """The module globals a forward sees inside ``contexts`` (entered and
    left here, on the host), with ``padding_state`` as its token padding
    state."""
    with contexts:
        values = read_step_globals()
    return values._replace(padding_state=padding_state)


def swap_step_globals(values: StepGlobals) -> StepGlobals:
    """Set the step globals to ``values``; returns the previous ones.
    Traceable: inside a compiled region Dynamo records the stores."""
    fc, wrapper, kv, padding = _modules()
    saved = read_step_globals()
    fc._forward_context = values.forward_context
    wrapper._vllm_model_wrapper_context = values.wrapper_context
    kv._KV_CONNECTOR_AGENT = values.kv_connector_agent
    padding._padding_state = values.padding_state
    return saved


def draft_seq_lens_buffer(values: StepGlobals) -> torch.Tensor:
    """The folded draft step's seq_lens buffer, read off the drafter's
    forward-context metadata in ``values`` (`fused_draft_host_prep` builds
    every draft layer's metadata on the one buffer). Traceable: the "post"
    region takes the buffer from here only, not also as an argument."""
    attn_metadata = values.forward_context.attn_metadata
    return next(iter(attn_metadata.values())).seq_lens


class DeferredP1(NamedTuple):
    """TPU_MINIMAX_M3_WHOLE_STEP=all: the inputs of the step's rejected-count
    subtraction (`subtract_num_rejected_tokens`), left to the step's program.
    ``seq_lens`` and ``positions`` are the optimistic uploads the step's
    attention metadata already holds; the program writes the subtracted
    values into them in place. ``num_rejected`` is the previous step's
    parked device count."""

    seq_lens: torch.Tensor
    positions: torch.Tensor
    num_rejected: torch.Tensor
    seq_idx: torch.Tensor
    pos_idx: torch.Tensor


class DeferredSteps(NamedTuple):
    """TPU_MINIMAX_M3_WHOLE_STEP=all: the step's input fix-ups left to its
    program: the subtraction (``p1``), then the async token substitution
    into ``input_ids`` in place (`_substitute_placeholder_token` on the
    padded index pair, from the previous step's parked source ``src``) and
    the draft-id extraction (`extract_draft_token_ids`)."""

    p1: DeferredP1
    input_ids: torch.Tensor
    cur_idx: torch.Tensor
    pre_idx: torch.Tensor
    src: torch.Tensor
    final_logits_indices: torch.Tensor
    target_logits_indices: torch.Tensor


class WholeStepPrep(NamedTuple):
    """What execute_model decided before the forward of a whole-step decode
    step: the chunk's verify metadata, request count and draft inputs, and
    under "all" the input fix-ups the program runs (None: "post")."""

    md: Any  # SpecDecodeMetadata
    num_reqs: int
    chunk: Any  # DraftChunkInputs
    logits_indices: torch.Tensor
    deferred: DeferredSteps | None = None


class WholeStepLaunch(NamedTuple):
    """The device outputs of a whole-step decode step and the started D2H of
    its verified tokens, handed from execute_model to sample_tokens."""

    out: torch.Tensor
    drafts: torch.Tensor
    src: torch.Tensor
    num_rejected: torch.Tensor
    copy_state: Any  # AsyncTPUCopyState
