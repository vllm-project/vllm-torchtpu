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
# Provenance: copied from src/vllm_torchtpu/spec_decode/eagle3.py at
# 77c6c26cbcd6a09a246cbf558d9efe488f55ccdd.
#   Owned by models/qwen4_exp from this copy on.
# TODO(#3937): graduate the changes this copy needs into the shared
#   spec_decode/eagle3.py (one PR each) or delete the copy, before
#   Qwen3.8-Flash leaves the Experimental tier.
from __future__ import annotations

import contextlib
import copy
import dataclasses
import functools
from collections.abc import Callable, Iterable
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import torch
from vllm.compilation.backends import set_model_tag
from vllm.config import VllmConfig, get_layers_from_vllm_config, set_current_vllm_config
from vllm.forward_context import set_forward_context
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.model_executor.model_loader import get_model_loader
from vllm.v1.kv_cache_interface import FullAttentionSpec

from vllm_torchtpu import envs as shared_envs  # experimental-env-read: shared MoE flag
from vllm_torchtpu.compilation import bucket_filter
from vllm_torchtpu.layers.adapter import token_padding
from vllm_torchtpu.layers.adapter.pipelined_fused_moe import (
    fixed_moe_collection_chunks,
)
from vllm_torchtpu.layers.core.attention_metadata import (
    AttentionMetadata,
    AttentionMetadataBuilderContext,
)
from vllm_torchtpu.layers.core.sequence_layout import (
    DEFAULT_SEQUENCE_LAYOUT_DESCRIPTOR,
)
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.megakernel.core.errors import MegakernelConfigError
from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.runtime.driver import (
    MegakernelSetupError,
)
from vllm_torchtpu.models.vllm.vllm_model_wrapper_context import (
    set_vllm_model_wrapper_context,
)
from vllm_torchtpu.platforms.pcp_validation import PcpStaticSupportValidator
from vllm_torchtpu.runner import direct_dispatch
from vllm_torchtpu.spec_decode.eagle3 import (
    Eagle3Proposer as _SharedEagle3Proposer,
)
from vllm_torchtpu.spec_decode.eagle3 import (
    _q38_dlf_draft_filter,
)
from vllm_torchtpu.spec_decode.utils import (
    DraftChunkInputs,
    _force_draft_tp1,
    dp_lockstep_num_reqs,
    iter_mtp_shared_heads,
    maybe_share_embeddings,
    maybe_share_lm_head,
)
from vllm_torchtpu.utils import synchronize_tensors

from .. import envs
from ..compilation.direct_dispatch import tpu_compile
from ..megakernel import envs as mk_envs
from .shard_argmax import attach_fp8_head, greedy_draft_token

# Sentinel for rejected / padding slots in the rejection-sampler output (and the
# async substitution tensors). Matches RejectionSampler.PLACEHOLDER_TOKEN_ID and
# the async runner's INVALID_TOKEN_ID.
INVALID_TOKEN_ID = -1


def _ensure_vllm_configure_post_pass_idempotent() -> None:
    """Ensure ``VllmBackend.configure_post_pass`` is idempotent across retries,
    shared draft ``inductor_config`` dicts, and post-warmup dynamic shape
    recompiles even in cleanroom runs staging only ``mutable_paths``."""
    try:
        from vllm.compilation import backends as _vllm_backends
    except ImportError:
        return
    vllm_backend_cls = getattr(_vllm_backends, "VllmBackend", None)
    if vllm_backend_cls is None:
        return
    original = getattr(vllm_backend_cls, "configure_post_pass", None)
    if original is None or getattr(
        original, "_tpu_configure_post_pass_idempotent_patch", False
    ):
        return

    @functools.wraps(original)
    def configure_post_pass(self, *args, **kwargs):
        inductor_cfg = getattr(self, "inductor_config", None)
        if isinstance(inductor_cfg, dict):
            inductor_cfg.pop("pre_grad_custom_pass", None)
            inductor_cfg.pop("inductor_pre_grad_custom_pass", None)
        return original(self, *args, **kwargs)

    configure_post_pass._tpu_configure_post_pass_idempotent_patch = True  # type: ignore[attr-defined]
    vllm_backend_cls.configure_post_pass = configure_post_pass


def _static_shape_args(fn):
    """Strip dynamo dynamic-dim marks from a compiled region's tensor args.

    vLLM's `@support_torch_compile` marks the model's `input_ids`/`positions`
    dynamic on every forward (`vllm/compilation/decorators.py:585`), and
    `torch._dynamo.mark_dynamic` records that by stamping a
    `_dynamo_dynamic_indices` attribute onto the tensor *object*. The stamp
    outlives the forward that applied it, and it has strictly higher precedence
    than `dynamic=False` -- `mark_static` is documented as the lower-precedence
    of the pair, so it cannot undo it. Hand such a tensor to one of the draft's
    static regions and dynamo lifts a SymInt into the graph, which torch-tpu
    rejects outright (`torch_tpu/_internal/compile/_backend.py:_raise_on_symint`
    -> "TPU backend: does not support dynamic shape").

    That is how `propose` used to die on its first draft step: `_forward_draft`
    runs the draft model on `positions`, marking it, and the very next line
    passed the same object to `_draft_gather_carries`. It presented as flaky and
    rank-dependent only because a warm compile cache short-circuits the backend
    call, so whether it fired depended on cache state rather than on shapes.

    A view is a distinct Python object and carries no stamp, so aliasing is
    enough; it copies nothing. Tensors that were never marked are passed through
    untouched.
    """

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        def unmark(a):
            if isinstance(a, torch.Tensor) and getattr(
                a, "_dynamo_dynamic_indices", None
            ):
                return a[:]
            return a

        return fn(
            *[unmark(a) for a in args], **{k: unmark(v) for k, v in kwargs.items()}
        )

    return wrapper


def _maybe_pad_dim0(t: torch.Tensor, target_len: int) -> torch.Tensor:
    """Right-pad a 1-D or 2-D tensor along dim 0 to `target_len` with zeros.

    If `target_len <= t.shape[0]` the tensor is returned unchanged (no-op).
    All current callers only pad upward; a caller passing a smaller target_len
    gets back the original tensor, not a truncation — callers must not rely on
    truncation behaviour.
    """
    n = t.shape[0]
    if target_len <= n:
        return t
    if t.ndim == 1:
        return torch.nn.functional.pad(t, (0, target_len - n))
    if t.ndim == 2:
        return torch.nn.functional.pad(t, (0, 0, 0, target_len - n))
    raise ValueError(f"_maybe_pad_dim0: unsupported ndim {t.ndim}, expected 1 or 2")


def _maybe_pad_dim1(t: torch.Tensor, target_len: int) -> torch.Tensor:
    """Pad the 2nd dimension (dim=1) of a 2D tensor up to target_len."""
    n = t.shape[1]
    if target_len <= n:
        return t
    return torch.nn.functional.pad(t, (0, target_len - n))


def _async_draft_seed_impl(
    next_tokens: torch.Tensor,
    num_draft: torch.Tensor,
    query_start_loc: torch.Tensor,
    num_reqs: torch.Tensor,
    seed_override: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Async draft seed from the on-device rejection-sampler output, as one
    program per request-padding bucket instead of ~15 eager ones.

    `next_tokens` is `[width, K+1]` (accepted prefix + bonus, padded with
    INVALID_TOKEN_ID); `num_draft` the per-row draft counts (>= width rows);
    `query_start_loc` the chunk's query starts, whose ends may cover fewer
    than `width` rows (the rows past them take the last end); `num_reqs` a
    0-d int64 tensor, so it enters as a value, not a shape. Returns
    `(last_token_indices int64, next_token_ids int32, num_rejected int32)`,
    all `[width]`; padding rows repeat the last real request's seed position
    and token and report no rejections.

    `seed_override` (VLLM_TPU_FUSED_DRAFT_SEED_PARTIAL): `[width]` int32, the
    seed token of each partial-prefill request (its known next prompt token)
    and -1 elsewhere. It replaces the sampled token before the padding rows
    copy the last real request, as the eager path does.
    """
    width = next_tokens.shape[0]
    num_valid = (next_tokens != INVALID_TOKEN_ID).sum(dim=1).clamp(min=1)
    next_token_ids = (
        next_tokens.gather(1, (num_valid - 1).unsqueeze(1)).squeeze(1).to(torch.int32)
    )
    num_draft = num_draft[:width].to(torch.int64)
    accepted_drafts = torch.minimum((num_valid - 1).clamp(min=0), num_draft)
    num_rejected = (num_draft - accepted_drafts).to(torch.int32)
    qsl_end = query_start_loc[1 : width + 1].to(torch.int64)
    if qsl_end.shape[0] < width:
        qsl_end = torch.cat([qsl_end, qsl_end[-1:].expand(width - qsl_end.shape[0])])
    last_token_indices = qsl_end - 1 - num_rejected.to(torch.int64)
    if seed_override is not None:
        seed_override = seed_override[:width].to(torch.int32)
        next_token_ids = torch.where(seed_override >= 0, seed_override, next_token_ids)
    valid = torch.arange(width, device=next_tokens.device) < num_reqs
    last = (num_reqs - 1).view(1)
    last_token_indices = torch.where(
        valid, last_token_indices, last_token_indices.index_select(0, last)
    )
    next_token_ids = torch.where(
        valid, next_token_ids, next_token_ids.index_select(0, last)
    )
    num_rejected = torch.where(valid, num_rejected, torch.zeros_like(num_rejected))
    return last_token_indices, next_token_ids, num_rejected


_async_draft_seed_compiled = _static_shape_args(tpu_compile(_async_draft_seed_impl))


def _async_seed_inputs_impl(
    next_tokens: torch.Tensor,
    num_draft: torch.Tensor,
    query_start_loc: torch.Tensor,
    num_reqs: torch.Tensor,
    input_ids: torch.Tensor,
    p: int,
    num_rows: int = 0,
    seed_override: torch.Tensor | None = None,
):
    """`_async_draft_seed_impl`, the eagle3 input shift + seed scatter
    (`Eagle3Proposer._draft_seed_input_ids`) and the loop-bucket pad of the
    gather index as one program. Returns
    `(draft_input_ids, gather_indices [p], num_rejected)`; with `num_rows`
    (the chunk's request capacity) also step 0's `draft_rows` and the
    loop's padded rejected counts, so neither is padded eagerly."""
    last_token_indices, next_token_ids, num_rejected = _async_draft_seed_impl(
        next_tokens, num_draft, query_start_loc, num_reqs, seed_override
    )
    shifted = input_ids
    if input_ids.shape[0] > 1:
        shifted = torch.cat((input_ids[1:], input_ids[-1:]), dim=0)
    draft_input_ids = shifted.index_put(
        (last_token_indices,), next_token_ids.to(input_ids.dtype)
    )
    gather_indices = _maybe_pad_dim0(last_token_indices[:p], p)
    if not num_rows:
        return draft_input_ids, gather_indices, num_rejected
    # Eagle3Proposer._padded_draft_rows and the loop's rejected-count pad.
    rows = gather_indices[:num_rows]
    if rows.shape[0] < num_rows:
        rows = torch.nn.functional.pad(rows, (0, num_rows - rows.shape[0]), value=-1)
    rejected = _maybe_pad_dim0(num_rejected[:num_rows], num_rows)
    return draft_input_ids, gather_indices, num_rejected, rows, rejected


# The chunk's input_ids carry the draft forward's dynamic-dim marks; see
# _static_shape_args.
_async_seed_inputs_compiled = _static_shape_args(tpu_compile(_async_seed_inputs_impl))


def _async_draft_seed_eager(
    next_tokens: torch.Tensor,
    num_draft: torch.Tensor,
    query_start_loc: torch.Tensor,
    num_reqs: int,
    overrides: dict[int, int],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """`_async_draft_seed_impl` run eagerly, then `overrides` applied: row ->
    seed token for partial-prefill requests, which have no sampled token.
    Padding rows repeat the last real request's token, so they take its
    override too."""
    num_reqs_t = torch.tensor(num_reqs, dtype=torch.int64, device=next_tokens.device)
    last_token_indices, next_token_ids, num_rejected = _async_draft_seed_impl(
        next_tokens, num_draft, query_start_loc, num_reqs_t
    )
    if overrides:
        rows = list(overrides)
        if num_reqs - 1 in overrides:
            rows += range(num_reqs, next_token_ids.shape[0])
        values = [overrides[min(r, num_reqs - 1)] for r in rows]
        next_token_ids[
            torch.tensor(rows, dtype=torch.long, device=next_token_ids.device)
        ] = torch.tensor(
            values, dtype=next_token_ids.dtype, device=next_token_ids.device
        )
    return last_token_indices, next_token_ids, num_rejected


def _use_fused_async_draft_seed(
    next_tokens: torch.Tensor, overrides: dict[int, int]
) -> bool:
    """`_async_draft_seed_compiled` serves chunks on TPU without partial-prefill
    overrides; chunks with overrides take `_async_draft_seed_eager`. Serving
    tensors are always on TPU; the device check only routes the CPU unit tests,
    which the tpu backend cannot trace, to the eager path."""
    return (
        bool(envs.VLLM_TPU_FUSED_ASYNC_DRAFT_SEED and envs.VLLM_TPU_DRAFT_SEED_FUSED)
        and not overrides
        and next_tokens.device.type == "tpu"
    )


if TYPE_CHECKING:
    from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

logger = init_logger(__name__)


def _mk_program(fn, what: str):
    """`fn` with its failures (compile or run) raised as `MegakernelSetupError`:
    an MK draft program that fails must stop the server, not be swallowed by the
    spec-decode warmup and served as dead (exos <job>: partitionId compile
    error in qwen38_mk_draft_t1, warmup "continuing", every request failed).
    VLLM_TPU_MK_ALLOW_FALLBACK=1 keeps the original exception."""
    if mk_envs.VLLM_TPU_MK_ALLOW_FALLBACK:
        return fn

    def call(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except (MegakernelSetupError, MegakernelConfigError):
            raise
        except Exception as exc:
            raise MegakernelSetupError(
                f"Qwen3.8 MK draft: {what} failed ({type(exc).__name__}: {exc}) "
                "(set VLLM_TPU_MK_ALLOW_FALLBACK=1 to fall back to the stock path)"
            ) from exc

    return call


def _collect_topk_indices_buffers(mtp_model) -> list[torch.Tensor]:
    """The distinct `topk_indices_buffer` tensors of a DSA MTP draft.

    Mirrors the traversal in `DeepSeekMultiTokenPredictor.compact_topk_indices`
    (`layer.mtp_block.self_attn.mla_attn`). Layers commonly alias one buffer, so
    de-duplicate by identity to avoid saving and restoring it several times.
    """
    buffers: list[torch.Tensor] = []
    seen: set[int] = set()
    for layer in mtp_model.layers.values():
        mtp_block = getattr(layer, "mtp_block", None)
        self_attn = getattr(mtp_block, "self_attn", None)
        mla_attn = getattr(self_attn, "mla_attn", None)
        buf = getattr(mla_attn, "topk_indices_buffer", None)
        if buf is not None and id(buf) not in seen:
            seen.add(id(buf))
            buffers.append(buf)
    return buffers


def _draft_head_modules(model: torch.nn.Module) -> dict[str, object]:
    """The draft's embedding and head modules, keyed by checkpoint-name fragment."""
    inner = getattr(model, "model", None)
    modules: dict[str, object] = {
        "embed_tokens": getattr(inner, "embed_tokens", None),
        "lm_head": getattr(model, "lm_head", None)
        if hasattr(model, "lm_head")
        else getattr(inner, "lm_head", None),
    }
    # Sharing rebinds every per-layer head together, so the first stands for all.
    for shared_head in iter_mtp_shared_heads(model):
        modules["shared_head.head"] = shared_head.head
        break
    return {key: module for key, module in modules.items() if module is not None}


@dataclasses.dataclass
class _DpDummyDraft:
    """Inputs an EP-DP padding chunk replays the draft trace with."""

    chunk: DraftChunkInputs
    # First-pass token bucket, coordinated across the DP group.
    bucket: int
    loop_bucket: int
    input_ids: torch.Tensor
    positions: torch.Tensor
    target_hidden_states: torch.Tensor
    first_pass_carry: torch.Tensor
    loop_input_ids: torch.Tensor
    loop_positions: torch.Tensor
    loop_hidden: torch.Tensor
    loop_query_start_loc: torch.Tensor
    loop_request_distribution: torch.Tensor
    # Aux-hidden-state eagle3 drafts combine three aux tensors, other eagle3
    # drafts one plain tensor; MTP drafts combine nothing.
    combine_aux: list[torch.Tensor]
    combine_plain: torch.Tensor | None


# Subclasses the shared proposer only so the runner's drafter type checks
# hold; every method the runner calls is defined in this copy.
class Eagle3Proposer(_SharedEagle3Proposer):
    """Eagle3/MTP draft proposer for TPU.

    This class is responsible for loading the draft model and generating draft
    tokens based on the target model's outputs.

    Current limitations:
    - Greedy decoding only (temperature=0). The draft emits argmax tokens, not
      a probability distribution, so the rejection sampler cannot perform
      proper non-greedy rejection sampling. Non-greedy requests are rejected
      at add_request time in tpu_platform.py before reaching this proposer.
    - draft_tensor_parallel_size selects the draft's parallelism: 1 runs the
      eagle3/mtp head fully replicated on every TPU worker; target tp runs it
      sharded across the TP group.
    """

    def __init__(
        self,
        runner: TPUModelRunner,
        vllm_config: VllmConfig,
    ):
        self.runner = runner
        self.vllm_config = vllm_config
        speculative_config = vllm_config.speculative_config
        assert speculative_config is not None
        self.speculative_config = speculative_config
        draft_tp = self.speculative_config.draft_tensor_parallel_size
        target_tp = self.vllm_config.parallel_config.tensor_parallel_size
        # Default to (draft_tp == target tp) when unset. vLLM's
        # _verify_and_get_draft_tp already resolves an unset value to target tp
        # for eagle3/mtp, but set it explicitly here so self-documented.
        if draft_tp is None:
            draft_tp = target_tp
            self.speculative_config.draft_tensor_parallel_size = draft_tp
        # Only two draft parallelisms are supported: fully REPLICATED (tp=1) or
        # SHARDED across the whole TP group (draft_tp == target_tp).
        if draft_tp not in (1, target_tp):
            raise ValueError(
                f"{self.speculative_config.method} "
                f"draft_tensor_parallel_size={draft_tp} is unsupported "
                f"on TPU: it must be 1 (replicated draft) or {target_tp} "
                f"(== target tensor_parallel_size, sharded draft)."
            )
        self._draft_replicated = draft_tp == 1
        # Independent from replication: target TP1 / draft TP1 can alias.
        self._draft_tp_matches_target = draft_tp == target_tp
        # Lazily resolved by _draft_has_moe once the draft model exists.
        self._draft_has_moe_cache: bool | None = None
        logger.info(
            "%s draft parallelism: %s (draft_tp=%s).",
            self.speculative_config.method,
            "REPLICATED (tp=1)" if self._draft_replicated else "SHARDED",
            draft_tp,
        )
        self.draft_model = None
        self.draft_vllm_config: VllmConfig
        # Attention-layer names belonging to the draft model. Populated in
        # load_model by diffing the global attention-layer registry before
        # vs after the draft model loads.
        self._draft_attn_layer_names: set[str] | None = None
        # True once load_model has wired this draft's attention layers to read
        # the target's KV cache (cross-model KV sharing, Gemma-4-style MTP).
        # Resolved from the draft model's own declaration, NOT from
        # speculative_config.method: `mtp` also covers DeepSeek-V4 MTP, whose
        # draft owns its KV cache. Drives `advance_draft_positions`.
        self._draft_kv_shared: bool = False
        # Populated per-step by the runner with the per-chunk draft inputs
        # (token ids, positions, attn ctx, aux hidden states) captured
        # during the target verify forward.
        self.draft_chunks: list[DraftChunkInputs] | None = None
        # Per-propose-call cache of loop-step draft attention metadata, keyed
        # by id(chunk): (metadata, seq_lens, seq_lens_delta) of the chunk's
        # last loop step. Between loop steps everything in the metadata is
        # constant except seq_lens, which moves with seq_lens_delta, so steps
        # >= 2 swap the seq_lens field on the cached objects instead of
        # recomputing it or paying the full upstream builder walk.
        self._draft_md_cache: dict[int, tuple[dict, torch.Tensor, int]] = {}
        self._seed_checks_done = 0
        self._seed_extras: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        # VLLM_TPU_CANDIDATE_VERIFY_SEED: chunk id -> (chunk, verify output,
        # the fused async seed's outputs) computed by the verify program.
        self._verify_seeds: dict[int, tuple] = {}
        self._carry_checks_done = 0
        self._carry_mismatches: torch.Tensor | None = None
        self._seed_mismatches: torch.Tensor | None = None
        # DSA MTP IndexShare (GLM-5.2 / DeepSeek-V3.2). Resolved in load_model.
        self._share_mtp_indices = False
        # The distinct topk_indices_buffer tensors of the draft's MTP layers.
        self._mtp_topk_buffers: list[torch.Tensor] = []
        # IndexShare's second compiled program, for draft steps 1+. Built in
        # load_model, and only when IndexShare is on.
        self._mtp_loop_model: torch.nn.Module | None = None
        # Whether that program has run once (its first run compiles it).
        self._mtp_loop_model_warm = False
        # MTP loop steps 1..K-1 as one compiled program (see
        # mtp_fused_loop.py), and whether it has run once. Built in
        # load_model; None means the per-step loop.
        self._mtp_fused_loop: torch.nn.Module | None = None
        # VLLM_TPU_MK_DRAFT_LOOP: the MK variant of the fused loop, compiled only at the
        # draft kernel's rows and picked per step in Python (never a traced branch).
        self._mtp_fused_loop_mk: torch.nn.Module | None = None
        self._mtp_fused_loop_mk_sizes: frozenset[int] = frozenset()
        self._mtp_fused_loop_mk_warm = False
        # VLLM_TPU_MK_DRAFT: draft step 0 as one MK call (built on first use).
        self._mk_draft_step0: torch.nn.Module | None = None
        self._mk_draft_step0_warm = False
        # VLLM_TPU_MK_DRAFT_FUSED_LOOP: step 0 + loop as one program (first use).
        self._mk_draft_step0_loop: torch.nn.Module | None = None
        self._mk_draft_step0_loop_warm = False
        self._mtp_fused_loop_warm = False
        # VLLM_TPU_FUSED_DRAFT_ALL_STEPS: step 0 (row-selected) + token +
        # loop steps 1..K-1 as one compiled program (decode-rows & capacity).
        self._mtp_fused_all_steps_decode: torch.nn.Module | None = None
        self._mtp_fused_all_steps_capacity: torch.nn.Module | None = None
        self._mtp_fused_all_steps_decode_warm = False
        self._mtp_fused_all_steps_capacity_warm = False
        self._mtp_fused_all_steps_decode_knr: int | None = None
        self._mtp_fused_all_steps_capacity_knr: int | None = None
        # Draft step 0 evaluated at each request's last token only
        # (always, where the draft supports it). Resolved in load_model.
        self._draft_rows = False
        # VLLM_TPU_MTP_DRAFT_DECODE_ROWS: step 0 at decode_rows_count(T) rows
        # as its own program (_build_step0_decode_rows_model), whether it has
        # run once, and whether the capacity-row program (the draft's own) has.
        self._decode_rows_model: torch.nn.Module | None = None
        self._decode_rows_warm = False
        self._draft_step0_warm = False
        self._draft_head_owner: torch.nn.Module | None = None
        self._skip_write_modules: list[torch.nn.Module] | None = None
        self._draft_asm: Any = None
        if shared_envs.VLLM_TPU_DRAFT_ASM_FOLD:  # experimental-env-read: draft_asm
            from vllm_torchtpu.spec_decode import draft_asm

            if (
                shared_envs.VLLM_TPU_DRAFT_ASM_CARRY_LOOP  # experimental-env-read: asm
                or shared_envs.VLLM_TPU_DRAFT_ASM_ONE  # experimental-env-read: asm
            ):
                from vllm_torchtpu.spec_decode import draft_one

                self._draft_asm = draft_one.DraftOne(self)
            else:
                self._draft_asm = draft_asm.DraftAsm(self)

    @property
    def advance_draft_positions(self) -> bool:
        """Whether each propose step advances the draft's positions/seq_lens.

        A draft that owns its KV cache (eagle3, DeepSeek-V4 MTP) appends one
        token per step, so both advance by 1. A cross-model KV-sharing draft
        (Gemma-4 MTP) is Q-only: it writes no KV slots, and every step re-reads
        the same target prefix with only the query changing, so both stay
        fixed. Mirrors `Gemma4Speculator.advance_draft_positions` upstream.
        """
        return not self._draft_kv_shared

    def load_model(self, target_model) -> None:
        """Load the draft model and share embeddings/lm_head with target.

        Also registers the eagle3 aux hidden state layers on the target so
        its forward returns (hidden_states, aux_hidden_states) at runtime.
        """
        # Snapshot the target's attention layer names before the draft model
        # adds its own; diff after load gives us the draft layer names.
        target_attn_layer_names = set(
            get_layers_from_vllm_config(self.vllm_config, AttentionLayerBase).keys()
        )
        self._load_draft_model(target_model)
        all_attn_layers = get_layers_from_vllm_config(
            self.vllm_config, AttentionLayerBase
        )
        draft_attn_layer_names = set(all_attn_layers.keys()) - target_attn_layer_names
        for name in draft_attn_layer_names:
            all_attn_layers[name].is_draft_layer = True
        self._draft_attn_layer_names = draft_attn_layer_names

        if self.runner._mtp_prefill_only:
            self._validate_prefill_only_draft_model(draft_attn_layer_names)
        self._validate_dsa_draft(all_attn_layers, draft_attn_layer_names)

        assert self.draft_model is not None
        maybe_share_embeddings(
            self.draft_model, target_model, self._draft_tp_matches_target
        )
        maybe_share_lm_head(
            self.draft_model,
            target_model,
            self._draft_replicated,
            self._draft_tp_matches_target,
            materialize_if_mismatched=False,
        )
        self._draft_head_owner = self._resolve_draft_head_owner()
        # MOE_FUSED_EP_SORTED_GATHER: the shared EP MoE's device order.
        sg = shared_envs.MOE_FUSED_EP_SORTED_GATHER  # experimental-env-read: MoE
        if mk_envs.VLLM_TPU_MK_DRAFT_FUSED_LOOP and not sg:
            # One program cannot hold the MK draft kernel (rank-ordered mesh) and
            # the draft MoE kernel on an EP mesh in device-id order.
            raise ValueError(
                "VLLM_TPU_MK_DRAFT_FUSED_LOOP needs MOE_FUSED_EP_SORTED_GATHER=1"
            )
        if envs.VLLM_TPU_DRAFT_TOP_TOKENS or envs.VLLM_TPU_DRAFT_SHARD_ARGMAX:
            logger.info(
                "Draft tokens take the vocabulary-parallel argmax "
                "(VLLM_TPU_DRAFT_TOP_TOKENS / VLLM_TPU_DRAFT_SHARD_ARGMAX); "
                "the draft logits are not gathered."
            )
        if envs.VLLM_TPU_DRAFT_LM_HEAD_FP8:
            if not attach_fp8_head(self.draft_model):
                raise ValueError(
                    "VLLM_TPU_DRAFT_LM_HEAD_FP8 needs VLLM_TPU_DRAFT_SHARD_ARGMAX "
                    "and a vocab-parallel draft lm_head over the TP group"
                )
            logger.info("MTP draft greedy token reads an FP8 lm_head shard copy.")
        if self.speculative_config.method == "eagle3":
            # Lazy + guarded: only eagle3 needs this vLLM internal, so a wrong vLLM
            # checkout shouldn't break unrelated TPU runs at import time.
            try:
                from vllm.v1.worker.gpu.spec_decode.eagle.eagle3_utils import (
                    set_eagle3_aux_hidden_state_layers,
                )
            except ImportError as e:
                raise ImportError(
                    "Eagle3 speculative decoding requires a vLLM build with "
                    "vllm.v1.worker.gpu.spec_decode.eagle.eagle3_utils; the "
                    "installed vLLM lacks it — check the vLLM version/checkout."
                ) from e
            set_eagle3_aux_hidden_state_layers(target_model, self.speculative_config)

        if self.speculative_config.method == "mtp":
            self._setup_gemma4_kv_sharing(target_model, target_attn_layer_names)

        self._validate_mtp_layer_count()
        self._init_mtp_index_sharing()
        bind = getattr(self.draft_model, "bind_shared_selection", None)
        if bind is not None and bind(
            target_model, self.vllm_config.scheduler_config.max_num_batched_tokens
        ):
            logger.info("MTP draft attends the target's last QSA selection.")
        if self._share_mtp_indices:
            self._build_mtp_loop_model()
        self._build_mtp_fused_loop()
        self._draft_rows = self._resolve_draft_rows()
        self._build_step0_decode_rows_model()
        self._build_mtp_fused_all_steps()

        # IndexShare assumes the draft owns its KV cache and advances
        # positions once per step; cross-model KV sharing freezes them and
        # makes every step re-read the same target prefix. Nothing today can
        # set both — a DSA draft never takes the Gemma-4 wiring path, and a
        # Gemma-4 draft has no topk_indices_buffer — but the propose loop
        # guards the two independently, so pin the invariant here rather than
        # let a future DSA+KV-sharing draft find it at runtime.
        if self._share_mtp_indices and self._draft_kv_shared:
            raise RuntimeError(
                "IndexShare and cross-model KV sharing are both enabled on "
                "this draft. IndexShare's saved top-k rows assume positions "
                "advance per draft step, which cross-model KV sharing "
                "freezes; the combination is unvalidated."
            )

    def _draft_rows_len(self, chunk: DraftChunkInputs) -> int:
        """Draft step 0's fixed `draft_rows` length: the chunk's request
        capacity, the length of the seq_lens its attention metadata carries.

        Qwen4ExpMTP keeps `draft_rows` static (not in its dynamic_arg_dims),
        so every token bucket's compiled program takes it at this one length.
        Matching the metadata's request rows keeps pooled_qsa_rows on its
        row-wise decode path (len(rows) <= len(context)).
        """
        runner = self.runner
        if chunk.attn_ctx.use_max_model_len:
            capacity = runner.num_reqs_max_model_len
        else:
            capacity = runner.num_reqs_most_model_len
        assert capacity is not None
        return int(capacity)

    def _seed_extras_rows(self, chunk: DraftChunkInputs) -> int:
        """`num_rows` for the fused async seed: the chunk's draft-rows length
        when the seed program also returns step 0's draft rows and padded
        rejected counts (draft rows on, default sequence layout), else 0.
        `_precompile_async_seed_inputs` warms the same values."""
        if (
            self._draft_rows
            and envs.VLLM_TPU_DRAFT_SEED_EXTRAS
            and chunk.sequence_layout_plan.descriptor
            == DEFAULT_SEQUENCE_LAYOUT_DESCRIPTOR
        ):
            return self._draft_rows_len(chunk)
        return 0

    def _padded_draft_rows(
        self, last_token_indices: torch.Tensor, num_rows: int
    ) -> torch.Tensor:
        """Draft step 0's row selection at the fixed length `num_rows`.

        The draft's compiled program is picked by the step's token bucket
        alone, while the padded request count p varies within a bucket, so
        `draft_rows` must not follow p (RuntimeProgramInputMismatch). The
        first chunk.num_reqs <= num_rows entries are real; past them
        last_token_indices holds filler, so truncate or pad with -1 (no row).
        """
        rows = last_token_indices[:num_rows]
        pad = num_rows - rows.shape[0]
        if pad > 0:
            rows = torch.nn.functional.pad(rows, (0, pad), value=-1)
        return rows

    @staticmethod
    def _fit_draft_rows_output(out: torch.Tensor, rows: int) -> torch.Tensor:
        """The draft's [num_rows, ...] row output resized to the p carry rows
        (rows past the chunk's real requests are padding either way)."""
        if out.shape[0] >= rows:
            return out[:rows]
        return torch.nn.functional.pad(out, (0, 0, 0, rows - out.shape[0]))

    def _resolve_draft_rows(self) -> bool:
        """Whether draft step 0 runs at each request's last token only.

        Step 0 consumes every token of the target's step, but only the rows
        at `last_token_indices` feed a draft token and the loop carries; the
        rest exist to write the draft layer's KV and indexer caches, which
        later draft steps read. A draft declaring `supports_draft_rows`
        writes those caches for all tokens and evaluates the layer at the
        given rows. Excluded: IndexShare (its saved top-k rows are per
        token), context parallelism (rows are rank-local) and EP-DP lockstep
        (padding chunks replay full-width step-0 collectives).
        """
        if self.speculative_config.method != "mtp" or not getattr(
            self.draft_model, "supports_draft_rows", False
        ):
            logger.warning_once(
                "This draft does not support row-selected step 0; it runs "
                "draft step 0 at every token."
            )
            return False
        runner = self.runner
        if (
            self._share_mtp_indices
            or getattr(runner, "_pcp_enabled", False)
            or runner._dp_lockstep_enabled()
        ):
            logger.warning_once(
                "Row-selected draft step 0 is unsupported with IndexShare, "
                "context parallelism or EP-DP lockstep; it runs at every token."
            )
            return False
        logger.info("MTP draft step 0 runs at each request's last token only.")
        return True

    def _build_step0_decode_rows_model(self) -> None:
        """Build the decode-rows step-0 program for VLLM_TPU_MTP_DRAFT_DECODE_ROWS."""
        if not envs.VLLM_TPU_MTP_DRAFT_DECODE_ROWS:
            return
        draft_dims = getattr(self.draft_model, "_dynamic_arg_dims", None)
        if not self._draft_rows or draft_dims is None:
            logger.warning(
                "VLLM_TPU_MTP_DRAFT_DECODE_ROWS needs row-selected step 0 on a "
                "compiled MTP draft; ignoring it."
            )
            return
        from vllm_torchtpu.spec_decode.mtp_loop_model import (
            build_mtp_step0_rows_model,
        )

        assert self.draft_model is not None
        K = self.speculative_config.num_speculative_tokens
        with (
            set_model_tag("eagle_head"),
            set_vllm_model_wrapper_context(
                mesh=self.runner.mesh, vllm_config=self.draft_vllm_config
            ),
            set_current_vllm_config(self.draft_vllm_config),
        ):
            self._decode_rows_model = build_mtp_step0_rows_model(
                vllm_config=self.draft_vllm_config,
                prefix=f"mtp_step0_decode_rows_k{K}",
                mtp=self.draft_model,
                dynamic_arg_dims=draft_dims,
                tokens_per_request=K + 1,
            )
            decode_model = self._decode_rows_model
            bucket_filter.assign(
                lambda n: decode_model if self._decode_rows_serves(n) else None,
                [decode_model],
            )
            logger.info(
                "MTP draft step 0 of a step with at most %d * ceil(T / %d) "
                "requests evaluates that many rows.",
                16,
                16 * (K + 1),
            )

    def _min_draft_rows_len(self) -> int:
        """The smaller request capacity a draft chunk can carry."""
        runner = self.runner
        caps = [
            c
            for c in (runner.num_reqs_max_model_len, runner.num_reqs_most_model_len)
            if c is not None
        ]
        assert caps
        return int(min(caps))

    def _decode_rows_serves(self, tokens: int) -> bool:
        """Whether the decode-rows step-0 program has a ``tokens`` bucket:
        those where it evaluates fewer rows than the capacity-row program."""
        from vllm_torchtpu.spec_decode.mtp_loop_model import decode_rows_count

        K = self.speculative_config.num_speculative_tokens
        return decode_rows_count(tokens, K + 1) < self._min_draft_rows_len()

    def _forward_draft_step0(
        self,
        chunk: DraftChunkInputs,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        target_hidden_states: torch.Tensor,
        num_rejected_np: np.ndarray | None,
        last_token_indices: torch.Tensor,
        program: str = "auto",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del program
        """Draft step 0 of one chunk on the program that serves it.

        Row-selected step 0 evaluates the chunk's request capacity of rows on
        the draft's own program. VLLM_TPU_MTP_DRAFT_DECODE_ROWS runs a chunk
        with at most decode_rows_count(T) requests on a second program that
        evaluates that many rows.
        """
        from vllm_torchtpu.spec_decode.mtp_loop_model import decode_rows_count

        tokens = input_ids.shape[0]
        K = self.speculative_config.num_speculative_tokens

        def run(rows_len, step0_model=None, serves=None, prebuilt_rows=None):
            if rows_len:
                evaluated = (
                    decode_rows_count(rows_len, K + 1)
                    if step0_model is self._decode_rows_model
                    and step0_model is not None
                    else rows_len
                )
                self._mark_draft_padding(chunk.num_reqs, evaluated)
            draft_rows = (
                prebuilt_rows
                if prebuilt_rows is not None
                else (
                    self._padded_draft_rows(last_token_indices, rows_len)
                    if rows_len
                    else None
                )
            )
            return self._forward_draft(
                chunk=chunk,
                input_ids=input_ids,
                positions=positions,
                target_hidden_states=target_hidden_states,
                step_idx=0,
                seq_lens_delta=0,
                num_rejected_np=num_rejected_np,
                num_tokens_padded=tokens,
                draft_rows=draft_rows,
                step0_model=step0_model,
                serves=serves,
            )

        if not self._draft_rows:
            return run(0)
        capacity = self._draft_rows_len(chunk)
        seed_capacity_rows = (
            self._seed_extras[id(chunk)][0] if id(chunk) in self._seed_extras else None
        )
        decode = getattr(self, "_decode_rows_model", None)
        if (
            decode is None
            or not self._decode_rows_serves(tokens)
            or chunk.num_reqs > decode_rows_count(tokens, K + 1)
        ):
            if not getattr(self, "_draft_step0_warm", False) and decode is not None:
                run(capacity, prebuilt_rows=seed_capacity_rows)
            self._draft_step0_warm = True
            return run(capacity, prebuilt_rows=seed_capacity_rows)
        if not getattr(self, "_draft_step0_warm", False):
            # Compile the capacity-row program now, inside the warmup, rather
            # than on the first step with more requests than decode rows.
            run(capacity, prebuilt_rows=seed_capacity_rows)
            self._draft_step0_warm = True
        serves = decode
        if not getattr(self, "_decode_rows_warm", False):
            run(tokens, decode, serves)
            self._decode_rows_warm = True
        return run(tokens, decode, serves)

    def _validate_mtp_layer_count(self) -> None:
        """One nextn layer only: the proposer's per-step wiring assumes it.

        A DeepSeek-style MTP checkpoint may ship several nextn layers, and
        `DeepSeekMultiTokenPredictor` then cycles them by
        `spec_step_idx % num_mtp_layers`. Two things here assume a single
        layer, and both go wrong quietly if there is more than one:

        * `_draft_propose_token` calls `compute_logits(hidden)` and takes the
          default `spec_step_idx=0`, so every step's logits come off layer 0's
          `shared_head` -- while the forward that produced `hidden` ran layer
          `step % num_mtp_layers`. Head and body disagree from step 1 on.
        * Each `DeepSeekMultiTokenPredictorLayer` allocates its *own*
          `topk_indices_buffer`, but only the layer that ran at draft step 0
          has one written. `_mtp_compact_and_save` would gather garbage rows
          out of the others, and every later step would read a buffer no
          indexer ever filled.

        Neither raises on its own, so refuse the checkpoint here instead. Every
        released DeepSeek / GLM MTP checkpoint sets this to 1.

        Both problems need a head *per nextn layer*, so that is what gates the
        refusal -- not the layer count alone. Most MTP classes (Qwen3.5 /
        Qwen3-Next, MiMo, ERNIE, Gemma4, ...) also expose `num_mtp_layers`,
        but cycle their nextn layers under one top-level `lm_head` and carry
        no indexer: the logits never depend on which layer ran, and there is
        no top-k buffer to share. They work with any layer count and must not
        be turned away here. Every DSA draft is a `DeepSeekMTP`, which does
        have per-layer heads, so the second problem is covered by the same
        test.
        """
        if self.speculative_config.method != "mtp":
            return
        mtp_model = getattr(self.draft_model, "model", None)
        num_mtp_layers = getattr(mtp_model, "num_mtp_layers", None)
        if num_mtp_layers is None or num_mtp_layers <= 1:
            return
        assert self.draft_model is not None
        if not any(True for _ in iter_mtp_shared_heads(self.draft_model)):
            return
        raise NotImplementedError(
            f"The MTP draft has num_nextn_predict_layers={num_mtp_layers} "
            "with a separate shared_head per layer. This proposer reads "
            "logits off layer 0's shared_head at every draft step, and "
            "IndexShare only ever fills the top-k buffer of the layer that "
            "ran at step 0. Use a single-layer MTP checkpoint."
        )

    def _init_mtp_index_sharing(self) -> None:
        """Enable IndexShare when a DSA MTP checkpoint asks for it.

        GLM-5.2 trains its MTP layer *with* IndexShare: draft step 0 computes
        the sparse top-k and steps 1..K-1 reuse it. That is not merely a
        speedup. Because the reused index set was computed before the draft's
        own token existed, it can never point at that token, so every draft
        step attends only to KV derived from target hidden states -- the
        property GLM calls KVShare. Recomputing the indices per step lets a
        draft step attend to its own draft-derived KV, which is the
        train/inference mismatch IndexShare was introduced to remove and costs
        acceptance rate. So this is on whenever the checkpoint asks for it,
        for any chunk count.
        """
        self._share_mtp_indices = False
        self._mtp_topk_buffers = []
        if self.speculative_config.method != "mtp":
            return
        draft_config = self.speculative_config.draft_model_config
        hf_config = getattr(draft_config, "hf_config", None)
        if not getattr(hf_config, "index_share_for_mtp_iteration", False):
            return

        mtp_model = getattr(self.draft_model, "model", None)
        if mtp_model is None or not hasattr(mtp_model, "set_skip_topk"):
            logger.warning(
                "Draft config sets index_share_for_mtp_iteration but %s "
                "exposes no set_skip_topk; drafting without IndexShare, which "
                "lowers the acceptance rate this checkpoint was trained for.",
                type(self.draft_model).__name__,
            )
            return

        self._mtp_topk_buffers = _collect_topk_indices_buffers(mtp_model)
        if not self._mtp_topk_buffers:
            logger.warning(
                "Draft config sets index_share_for_mtp_iteration but no MTP "
                "layer exposes a topk_indices_buffer; drafting without "
                "IndexShare."
            )
            return

        # The buffer is sized `max_num_batched_tokens` rows -- one per token of
        # a first-pass forward -- but the loop steps index it by *request*:
        # compaction gathers to rows [0 : p] and each loop forward reads that
        # same prefix, where p is the loop bucket for the chunk's request
        # count. p is a token-padding bucket, so it is bounded by the largest
        # bucket the runner will ever pick for `max_num_reqs` requests. Check
        # that against the rows actually allocated rather than trusting
        # max_num_batched_tokens >= max_num_seqs to hold: if it does not, the
        # compaction store and the loop-step read both run off the end of the
        # buffer.
        # Call the padding helper straight: `_loop_bucket`'s DP-lockstep branch
        # needs per-step state and `_draft_has_moe`, neither valid at load time.
        from vllm_torchtpu.runner.tpu_runner import _get_padded_token_len

        required_rows = _get_padded_token_len(
            self.runner.num_tokens_paddings, self.runner.max_num_reqs
        )
        for buf in self._mtp_topk_buffers:
            if buf.shape[0] < required_rows:
                sched = self.vllm_config.scheduler_config
                raise RuntimeError(
                    "The MTP draft's topk_indices_buffer holds "
                    f"{buf.shape[0]} rows but IndexShare compacts and reads "
                    f"up to {required_rows} (the loop bucket for "
                    f"max_num_reqs={self.runner.max_num_reqs}). The buffer is "
                    "allocated from max_num_batched_tokens="
                    f"{sched.max_num_batched_tokens}; raise it to at least "
                    "the loop bucket, or lower max_num_seqs."
                )

        # A loop step reads the buffer without the indexer having written it
        # this step; -1 is the sparse-MLA padding sentinel (kv_len counts
        # `!= -1`), so an unwritten row degrades to an empty attend instead of
        # an out-of-range gather. Matters for the EP-DP dummy draft, which
        # replays loop-step forwards on a rank that never ran a real propose.
        for buf in self._mtp_topk_buffers:
            buf.fill_(-1)

        self._share_mtp_indices = True

    def _build_mtp_loop_model(self) -> None:
        """Give IndexShare's draft steps 1+ a compiled program of their own.

        On TPU the draft forward is compiled once and vLLM drops the guards
        that would recompile it, so the MTP attention's `skip_topk` check is
        baked in by the first trace -- a step-0 pass, with the indexer on --
        and flipping `skip_topk` later changes nothing. `MtpLoopStepModel`
        runs the same draft forward over the same weights, KV caches and top-k
        table as a second program, which `_draft_model_for_step` first runs
        with `skip_topk` True. The target needs nothing like this: each of its
        layers gets a fixed `skip_topk` when it is built.

        Only IndexShare drafts get here, so every other drafter keeps exactly
        one compiled program. If the program can't be built, IndexShare is
        switched off rather than left in place doing nothing.
        """
        assert self.draft_model is not None
        try:
            from vllm_torchtpu.spec_decode.mtp_loop_model import (
                MTP_DYNAMIC_ARG_DIMS,
                MtpLoopStepModel,
            )

            draft_dims = getattr(self.draft_model, "_dynamic_arg_dims", None)
            if draft_dims is not None and dict(draft_dims) != MTP_DYNAMIC_ARG_DIMS:
                raise ValueError(
                    f"the draft compiles with dynamic dims {dict(draft_dims)} "
                    f"but the loop-step program uses {MTP_DYNAMIC_ARG_DIMS}"
                )
            # Built the way _load_draft_model builds the draft: the compile
            # wrapper takes its config from the current one.
            with (
                set_model_tag("eagle_head"),
                set_vllm_model_wrapper_context(
                    mesh=self.runner.mesh, vllm_config=self.draft_vllm_config
                ),
                set_current_vllm_config(self.draft_vllm_config),
            ):
                self._mtp_loop_model = MtpLoopStepModel(
                    vllm_config=self.draft_vllm_config,
                    prefix="mtp_index_share_loop",
                    mtp=self.draft_model,
                )
        except Exception:
            logger.warning(
                "Could not build IndexShare's loop-step program; drafting "
                "without IndexShare, which lowers the acceptance rate this "
                "checkpoint was trained for.",
                exc_info=True,
            )
            self._share_mtp_indices = False
            self._mtp_topk_buffers = []
            self._mtp_loop_model = None
            return
        self._mtp_loop_model_warm = False
        logger.info(
            "MTP IndexShare enabled: draft step 0 computes the sparse top-k, "
            "steps 1+ reuse it in a separately compiled program "
            "(%d buffer(s)).",
            len(self._mtp_topk_buffers),
        )

    def _build_mtp_fused_loop(self) -> None:
        """Compile an MTP draft's loop steps 1..K-1 as one program, so the
        host dispatches once per propose for them instead of twice per step.
        Opt-in with `VLLM_TPU_FUSED_DRAFT_LOOP=1`; off, the per-step loop runs.

        Only for the plain case: IndexShare restores top-k rows between steps
        on the host, a draft->target id map would need its gather in the
        program, and a cross-model KV-sharing draft (Gemma-4 MTP) keeps
        positions and seq_lens fixed across steps where the program advances
        them.
        """
        draft_model = self.draft_model
        if (
            draft_model is None
            or self.speculative_config.method != "mtp"
            or self._share_mtp_indices
            or not self.advance_draft_positions
            or getattr(draft_model, "draft_id_to_target_id", None) is not None
        ):
            return
        draft_dims = getattr(draft_model, "_dynamic_arg_dims", None)
        if draft_dims is None:
            return
        K = self.speculative_config.num_speculative_tokens
        if K < 2:
            return
        try:
            from .mtp_fused_loop import build_mtp_fused_loop

            with (
                set_model_tag("eagle_head"),
                set_vllm_model_wrapper_context(
                    mesh=self.runner.mesh, vllm_config=self.draft_vllm_config
                ),
                set_current_vllm_config(self.draft_vllm_config),
            ):
                self._mtp_fused_loop = build_mtp_fused_loop(
                    vllm_config=self.draft_vllm_config,
                    prefix=f"mtp_fused_loop_k{K}",
                    mtp=draft_model,
                    num_steps=K - 1,
                    dynamic_arg_dims=draft_dims,
                )
        except Exception:
            logger.warning(
                "Could not build the fused MTP loop program; draft loop steps "
                "run one program each.",
                exc_info=True,
            )
            self._mtp_fused_loop = None
            return
        self._mtp_fused_loop_warm = False
        logger.info("MTP draft loop steps 1..%d run as one compiled program.", K - 1)

    def _all_steps_decode_serves(self, tokens: int) -> bool:
        """Whether the decode-rows all-steps program serves ``tokens``."""
        from vllm_torchtpu.spec_decode.mtp_loop_model import decode_rows_count

        K = self.speculative_config.num_speculative_tokens
        return (
            tokens >= 16
            and self._decode_rows_serves(tokens)
            and decode_rows_count(tokens, K + 1) <= tokens
        )

    def _build_mtp_fused_all_steps(self) -> None:
        """Compile MTP draft step 0 (row-selected) + token + loop steps 1..K-1
        as one program when ``VLLM_TPU_FUSED_DRAFT_ALL_STEPS=1`` (default off)."""
        if not envs.VLLM_TPU_FUSED_DRAFT_ALL_STEPS:
            return
        draft_model = self.draft_model
        if (
            draft_model is None
            or self.speculative_config.method != "mtp"
            or self._share_mtp_indices
            or not self.advance_draft_positions
            or getattr(draft_model, "draft_id_to_target_id", None) is not None
        ):
            logger.warning(
                "VLLM_TPU_FUSED_DRAFT_ALL_STEPS: not a plain MTP draft "
                "(IndexShare, KV-sharing or a draft->target id map); ignoring it."
            )
            return
        draft_dims = getattr(draft_model, "_dynamic_arg_dims", None)
        if (
            draft_dims is None
            or not self._draft_rows
            or not getattr(draft_model, "supports_explicit_step_metadata", False)
        ):
            logger.warning(
                "VLLM_TPU_FUSED_DRAFT_ALL_STEPS needs VLLM_TPU_MTP_DRAFT_ROWS "
                "on a compiled MTP draft taking explicit step metadata; ignoring it."
            )
            return
        K = self.speculative_config.num_speculative_tokens
        if K < 2:
            return
        try:
            from .mtp_fused_loop import build_mtp_fused_all_steps

            with (
                set_model_tag("eagle_head"),
                set_vllm_model_wrapper_context(
                    mesh=self.runner.mesh, vllm_config=self.draft_vllm_config
                ),
                set_current_vllm_config(self.draft_vllm_config),
            ):
                if shared_envs.VLLM_TPU_MTP_DRAFT_DECODE_ROWS:
                    decode_prog = build_mtp_fused_all_steps(
                        vllm_config=self.draft_vllm_config,
                        prefix=f"mtp_fused_all_steps_decode_k{K}",
                        mtp=draft_model,
                        num_steps=K,
                        dynamic_arg_dims=draft_dims,
                        tokens_per_request=K + 1,
                    )
                    self._mtp_fused_all_steps_decode = decode_prog
                cap_prog = build_mtp_fused_all_steps(
                    vllm_config=self.draft_vllm_config,
                    prefix=f"mtp_fused_all_steps_cap_k{K}",
                    mtp=draft_model,
                    num_steps=K,
                    dynamic_arg_dims=draft_dims,
                    tokens_per_request=0,
                )
                if self._mtp_fused_all_steps_decode is not None:
                    dprog = self._mtp_fused_all_steps_decode
                    bucket_filter.assign(
                        lambda n: dprog
                        if self._all_steps_decode_serves(n)
                        else cap_prog,
                        [dprog, cap_prog],
                    )
                self._mtp_fused_all_steps_capacity = cap_prog
        except Exception:
            logger.warning(
                "Could not build the fused all-steps MTP draft program; "
                "falling back to stock step 0 + loop.",
                exc_info=True,
            )
            self._mtp_fused_all_steps_decode = None
            self._mtp_fused_all_steps_capacity = None
            return
        self._mtp_fused_all_steps_decode_warm = False
        self._mtp_fused_all_steps_capacity_warm = False
        self._mtp_fused_all_steps_decode_knr = None
        self._mtp_fused_all_steps_capacity_knr = None
        logger.info(
            "FUSED_DRAFT_ALL_STEPS engaged: MTP draft steps 0..%d run as ONE "
            "compiled program (decode_rows=%s).",
            K - 1,
            self._mtp_fused_all_steps_decode is not None,
        )

    def _run_mtp_fused_all_steps(
        self,
        chunk: DraftChunkInputs,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        target_hidden_states: torch.Tensor,
        last_token_indices: torch.Tensor,
        num_rejected: np.ndarray | torch.Tensor | None,
        num_rejected_np: np.ndarray | None,
        is_async: bool,
    ) -> torch.Tensor | None:
        """All K draft steps of one chunk in one dispatch, returning ``[R, K]``
        int32 tokens (R >= chunk.num_reqs), or None if the chunk does not fit."""
        if (
            self._mtp_fused_all_steps_decode is None
            and self._mtp_fused_all_steps_capacity is None
        ):
            return None
        if chunk.sequence_layout_plan.descriptor != DEFAULT_SEQUENCE_LAYOUT_DESCRIPTOR:
            return None
        from vllm_torchtpu.spec_decode.mtp_loop_model import decode_rows_count

        tokens = int(input_ids.shape[0])
        K = self.speculative_config.num_speculative_tokens
        assert K is not None
        capacity = self._draft_rows_len(chunk)
        if (
            self._mtp_fused_all_steps_decode is not None
            and self._all_steps_decode_serves(tokens)
        ):
            evaluated = decode_rows_count(tokens, K + 1)
            if chunk.num_reqs > evaluated:
                return None
            use_decode = True
            program = self._mtp_fused_all_steps_decode
            rows_len = tokens
            warm = self._mtp_fused_all_steps_decode_warm
            traced_knr = self._mtp_fused_all_steps_decode_knr
        else:
            program = self._mtp_fused_all_steps_capacity
            if program is None:
                return None
            use_decode = False
            rows_len = capacity
            evaluated = capacity
            warm = self._mtp_fused_all_steps_capacity_warm
            traced_knr = self._mtp_fused_all_steps_capacity_knr
        if traced_knr is not None and capacity != traced_knr:
            return None
        attn_metadata = self._build_draft_attn_metadata(
            chunk=chunk,
            step_idx=0,
            seq_lens_delta=0,
            num_rejected_np=num_rejected_np,
            num_tokens_padded=tokens,
        )
        seq_lens_set = {id(md.seq_lens): md.seq_lens for md in attn_metadata.values()}
        if len(seq_lens_set) != 1:
            return None
        (step0_seq_lens,) = seq_lens_set.values()
        if step0_seq_lens.shape[0] != capacity:
            return None
        rejected_dev = self._loop_rejected_dev(chunk, num_rejected, is_async)
        loop_qsl, _ = self._loop_qsl_and_reqdist(chunk)
        if rejected_dev is None:
            rejected_dev = self._device_constant(
                ("zero_rejected", capacity),
                lambda: torch.zeros(capacity, dtype=torch.int32),
            )
        if rejected_dev.shape[0] != capacity or loop_qsl.shape[0] != capacity + 1:
            return None
        draft_rows = self._padded_draft_rows(last_token_indices, rows_len)
        self._draft_md_cache.pop(id(chunk), None)
        self._mark_draft_padding(chunk.num_reqs, evaluated)
        args = (
            input_ids,
            positions,
            target_hidden_states,
            draft_rows,
            step0_seq_lens,
            rejected_dev,
            loop_qsl,
        )
        with (
            bucket_filter.serving(program)
            if bucket_filter.is_assigned(program)
            else contextlib.nullcontext(),
            set_model_tag("eagle_head"),
            set_forward_context(
                attn_metadata,
                self.draft_vllm_config,
                num_tokens=tokens,
                num_tokens_across_dp=self.runner._dp_num_tokens_across_dp(tokens),
            ),
            set_vllm_model_wrapper_context(
                mesh=self.runner.mesh, vllm_config=self.draft_vllm_config
            ),
            self._draft_moe_ctx(),
        ):
            if not warm:
                program(*args)
                if use_decode:
                    self._mtp_fused_all_steps_decode_warm = True
                    self._mtp_fused_all_steps_decode_knr = capacity
                else:
                    self._mtp_fused_all_steps_capacity_warm = True
                    self._mtp_fused_all_steps_capacity_knr = capacity
            out = program(*args)
        return out[0] if isinstance(out, (list, tuple)) else out

    def _run_mtp_fused_loop(
        self,
        chunk: DraftChunkInputs,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        num_rejected_np: np.ndarray | None,
        num_rejected_dev: torch.Tensor | None,
        loop_query_start_loc: torch.Tensor,
        loop_request_distribution: torch.Tensor,
    ) -> tuple[torch.Tensor, ...] | None:
        """Draft steps 1..K-1 of one chunk in one dispatch.

        `input_ids` is step 0's token and `positions` step 0's (the program
        advances them). Returns the K-1 tokens, or None when this chunk's
        metadata doesn't fit the program (the caller then runs the per-step
        loop).
        """
        attn_metadata = self._build_draft_attn_metadata(
            chunk=chunk,
            step_idx=1,
            seq_lens_delta=1,
            num_rejected_np=num_rejected_np,
            num_rejected_dev=num_rejected_dev,
            loop_query_start_loc=loop_query_start_loc,
            loop_request_distribution=loop_request_distribution,
        )
        # The program bumps seq_lens in place between steps; every draft
        # layer must read that one tensor. It is fresh from the step-1 build
        # (base + 1 - rejected), so nothing else holds it -- except the
        # loop-step metadata cache, which only steps >= 2 read.
        seq_lens_set = {id(md.seq_lens): md.seq_lens for md in attn_metadata.values()}
        if len(seq_lens_set) != 1:
            return None
        (seq_lens,) = seq_lens_set.values()
        assert self._mtp_fused_loop is not None
        self._draft_md_cache.pop(id(chunk), None)

        num_tokens = input_ids.shape[0]
        self._mark_draft_padding(chunk.num_reqs, num_tokens)
        loop, warm_attr = self._mtp_fused_loop, "_mtp_fused_loop_warm"
        if self._mk_fused_loop_for(num_tokens) is not None:
            loop, warm_attr = self._mtp_fused_loop_mk, "_mtp_fused_loop_mk_warm"
        with (
            set_model_tag("eagle_head"),
            set_forward_context(
                attn_metadata,
                self.draft_vllm_config,
                num_tokens=num_tokens,
                num_tokens_across_dp=self.runner._dp_num_tokens_across_dp(num_tokens),
            ),
            set_vllm_model_wrapper_context(
                mesh=self.runner.mesh, vllm_config=self.draft_vllm_config
            ),
        ):
            if loop is not self._mtp_fused_loop:
                loop = _mk_program(loop, "fused draft loop")
            if not getattr(self, warm_attr):
                # The first call traces and compiles; like the loop-step
                # program's, its outputs can carry symbolic sizes, so run it
                # again compiled. The repeat rewrites the same KV entries;
                # seq_lens is put back first because the program advanced it.
                seq_lens_step1 = seq_lens.clone()
                loop(input_ids, positions, hidden_states, seq_lens)
                seq_lens.copy_(seq_lens_step1)
                setattr(self, warm_attr, True)
            return loop(input_ids, positions, hidden_states, seq_lens)

    def _mk_fused_loop_for(self, num_tokens: int) -> torch.nn.Module | None:
        """The MK fused loop when this step's token count is one of its compile sizes
        (built on first use, after the driver attached the MK draft); else None."""
        inner = getattr(self.draft_model, "model", None)
        if (
            not mk_envs.VLLM_TPU_MK_DRAFT_LOOP
            or getattr(inner, "mk_draft", None) is None
        ):
            return None
        if self._mtp_fused_loop_mk is None and not self._mtp_fused_loop_mk_sizes:
            from .mtp_fused_loop import (
                build_mtp_fused_loop,
                mk_draft_compile_config,
            )

            cfg, sizes = mk_draft_compile_config(self.draft_vllm_config, inner, 1)
            self._mtp_fused_loop_mk_sizes = frozenset(sizes) or frozenset({-1})
            if sizes:
                K = self.speculative_config.num_speculative_tokens
                with (
                    set_model_tag("eagle_head"),
                    set_vllm_model_wrapper_context(
                        mesh=self.runner.mesh, vllm_config=cfg
                    ),
                    set_current_vllm_config(cfg),
                ):
                    self._mtp_fused_loop_mk = build_mtp_fused_loop(
                        vllm_config=cfg,
                        prefix=f"mk_mtp_fused_loop_k{K}",
                        mtp=self.draft_model,
                        num_steps=K - 1,
                        dynamic_arg_dims=getattr(
                            self.draft_model, "_dynamic_arg_dims", {}
                        ),
                        use_mk=True,
                    )
                logger.info(
                    "MK draft loop: fused loop program at token sizes %s", sizes
                )
        if num_tokens not in self._mtp_fused_loop_mk_sizes:
            return None
        return self._mtp_fused_loop_mk

    def _mk_draft_count(self, key: str) -> None:
        """VLLM_TPU_MK_DRAFT: per-path step-0 count, logged with the MK step mix."""
        if not mk_envs.VLLM_TPU_MK_DRAFT:
            return
        count = getattr(
            getattr(getattr(self.draft_model, "model", None), "mk_draft", None),
            "count",
            None,
        )
        if count is not None:
            count(key, 1)

    def _mk_draft_step0_ready(
        self, chunk: DraftChunkInputs, num_chunks: int, num_tokens: int = 0
    ) -> bool:
        """VLLM_TPU_MK_DRAFT step 0: the MK draft is attached and this step's target
        forward ran the whole-step megakernel (a uniform verify step: 4 rows per
        request), one chunk, draft rows, default sequence layout."""
        if not mk_envs.VLLM_TPU_MK_DRAFT or num_chunks != 1 or not self._draft_rows:
            return False
        inner = getattr(self.draft_model, "model", None)
        if getattr(inner, "mk_draft", None) is None:
            return False
        if not getattr(self.runner, "_mk_whole_step", False):
            return False
        # The step-0 MK program is compiled only at the draft kernel's rows.
        if not hasattr(self, "_mk_step0_sizes"):
            from .mtp_fused_loop import mk_draft_compile_config

            self._mk_step0_cfg, sizes = mk_draft_compile_config(
                self.draft_vllm_config, inner, 4
            )
            self._mk_step0_sizes = frozenset(sizes)
        if num_tokens not in self._mk_step0_sizes:
            return False
        # Host-side guard on top of the driver's flag: every request 4 rows.
        qsl = np.asarray(chunk.query_start_loc_np)[: chunk.num_reqs + 1]
        if chunk.num_reqs < 1 or not np.all(np.diff(qsl) == 4):
            return False
        return (
            getattr(chunk.sequence_layout_plan, "descriptor", None)
            == DEFAULT_SEQUENCE_LAYOUT_DESCRIPTOR
        )

    def _run_mk_draft_step0(
        self,
        chunk: DraftChunkInputs,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        target_hidden_states: torch.Tensor,
        last_token_indices: torch.Tensor,
        num_rejected_np: np.ndarray | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """`(hidden carry, token 0, positions carry)` of draft step 0 from one MK call
        (`mtp_fused_loop.build_mk_draft_step0`), at the chunk's request capacity
        (`draft_rows`, >= p rows): the loop runs at that width. Trimming them to p
        here would make the host launch an execute_as_strided program per step to
        re-materialize the three views before the fused loop."""
        if self._mk_draft_step0 is None:
            from .mtp_fused_loop import build_mk_draft_step0

            # The compile wrapper takes its backend (and so its compile sizes) from the
            # current config at construction: it must be the MK config, or the step-0
            # program is built at every stock size up to max_num_batched_tokens
            # (za9j <job>: draft kernel at 3072 rows, VMEM 678 MiB, warmup hang).
            with (
                set_model_tag("eagle_head"),
                set_vllm_model_wrapper_context(
                    mesh=self.runner.mesh, vllm_config=self._mk_step0_cfg
                ),
                set_current_vllm_config(self._mk_step0_cfg),
            ):
                self._mk_draft_step0 = build_mk_draft_step0(
                    vllm_config=self._mk_step0_cfg,
                    prefix="mk_draft_step0",
                    mtp=self.draft_model,
                    rows_per_request=4,
                    dynamic_arg_dims=getattr(self.draft_model, "_dynamic_arg_dims", {}),
                )
            self._mk_draft_step0_warm = False
        attn_metadata = self._build_draft_attn_metadata(
            chunk=chunk,
            step_idx=0,
            seq_lens_delta=0,
            num_rejected_np=num_rejected_np,
            num_tokens_padded=input_ids.shape[0],
        )
        rows = last_token_indices.shape[0]
        # VLLM_TPU_DRAFT_SEED_EXTRAS: the fused seed program already emitted them.
        extras = self._seed_extras.get(id(chunk))
        draft_rows = (
            extras[0]
            if extras is not None
            else self._padded_draft_rows(
                last_token_indices, self._draft_rows_len(chunk)
            )
        )
        num_tokens = input_ids.shape[0]
        with (
            set_model_tag("eagle_head"),
            set_forward_context(
                attn_metadata,
                self.draft_vllm_config,
                num_tokens=num_tokens,
                num_tokens_across_dp=self.runner._dp_num_tokens_across_dp(num_tokens),
            ),
            set_vllm_model_wrapper_context(
                mesh=self.runner.mesh, vllm_config=self.draft_vllm_config
            ),
            self._draft_moe_ctx(),
        ):
            if not self._mk_draft_step0_warm:
                # Trace + compile, then run compiled (as the fused loop's first call);
                # the repeat rewrites the same draft K/V rows.
                self._mk_draft_step0(
                    input_ids, positions, target_hidden_states, draft_rows
                )
                self._mk_draft_step0_warm = True
            carry, token, pos = self._mk_draft_step0(
                input_ids, positions, target_hidden_states, draft_rows
            )
        if self._loop_takes_width(draft_rows.shape[0], rows):
            return carry, token, pos
        return self._fit_draft_rows_output(carry, rows), token[:rows], pos[..., :rows]

    def _loop_takes_width(self, width: int, rows: int) -> bool:
        """Whether the loop can run at `width` (>= the p carry rows) on a warmed
        program: a loop bucket of its own, and the same loop program kind (MK or
        stock) the step would pick at p."""
        if width < rows or self._loop_bucket(width) != width:
            return False
        if not mk_envs.VLLM_TPU_MK_DRAFT_LOOP:
            return True
        return (self._mk_fused_loop_for(rows) is None) == (
            self._mk_fused_loop_for(width) is None
        )

    def _loop_rejected_dev(
        self,
        chunk: DraftChunkInputs,
        nr: np.ndarray | torch.Tensor | None,
        is_async: bool,
    ) -> torch.Tensor | None:
        """The chunk's rejected counts on device, padded to kernel_num_reqs so the
        loop's seq_lens subtraction is full-length (constant): no per-num_reqs
        recompile. Sync pads on the host; async pads the device tensor."""
        runner = self.runner
        knr = (
            runner.num_reqs_max_model_len
            if chunk.attn_ctx.use_max_model_len
            else runner.num_reqs_most_model_len
        )
        assert knr is not None
        if is_async and id(chunk) in self._seed_extras:
            # Padded to knr inside the fused seed program.
            return self._seed_extras[id(chunk)][1]
        if is_async:
            # nr is at the sampler's request-padding width, which can sit above
            # a chunk's kernel_num_reqs; the rows past the chunk's requests are
            # zeros either way.
            return (
                _maybe_pad_dim0(cast(torch.Tensor, nr)[:knr], knr)
                if nr is not None
                else None
            )
        if nr is not None and np.any(nr):
            padded_nr = np.zeros(knr, dtype=np.int32)
            padded_nr[: chunk.num_reqs] = cast(np.ndarray, nr).astype(
                np.int32, copy=False
            )
            return torch.from_numpy(padded_nr).to(runner.device)
        return None

    def _loop_qsl_and_reqdist(
        self, chunk: DraftChunkInputs
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Loop-step query_start_loc and request_distribution: they depend only on
        num_reqs (not the step), so they are device constants per chunk shape
        instead of an H2D on every one of the K-1 steps."""
        runner = self.runner
        knr = (
            runner.num_reqs_max_model_len
            if chunk.attn_ctx.use_max_model_len
            else runner.num_reqs_most_model_len
        )
        assert knr is not None
        n = chunk.num_reqs
        qsl = self._device_constant(
            ("loop_qsl", knr, n),
            lambda: torch.from_numpy(np.minimum(np.arange(knr + 1, dtype=np.int32), n)),
        )
        reqdist = self._device_constant(
            ("loop_reqdist", n), lambda: torch.tensor([n] * 3, dtype=torch.int32)
        )
        return qsl, reqdist

    def _mk_fused_loop_wanted(self, num_steps: int) -> bool:
        """VLLM_TPU_MK_DRAFT_FUSED_LOOP on a step that would run MK step 0 then the
        stock fused loop (not the MK loop, not EP-DP lockstep)."""
        return (
            mk_envs.VLLM_TPU_MK_DRAFT_FUSED_LOOP
            and num_steps > 1
            and self._mtp_fused_loop is not None
            and not mk_envs.VLLM_TPU_MK_DRAFT_LOOP
            and not self.runner._dp_lockstep_enabled()
        )

    def _run_mk_draft_step0_loop(
        self,
        chunk: DraftChunkInputs,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        target_hidden_states: torch.Tensor,
        last_token_indices: torch.Tensor,
        num_rejected_np: np.ndarray | None,
        num_rejected_dev: torch.Tensor | None,
    ) -> list[torch.Tensor] | None:
        """The K draft tokens of one chunk ([request capacity] each) from one
        `_MkDraftStep0Loop` call, or None when the loop cannot take this chunk
        (the caller then runs step 0 and the loop as two programs)."""
        width = self._draft_rows_len(chunk)
        if width < last_token_indices.shape[0] or self._loop_bucket(width) != width:
            return None
        qsl, reqdist = self._loop_qsl_and_reqdist(chunk)
        loop_md = self._build_draft_attn_metadata(
            chunk=chunk,
            step_idx=1,
            seq_lens_delta=1,
            num_rejected_np=num_rejected_np,
            num_rejected_dev=num_rejected_dev,
            loop_query_start_loc=qsl,
            loop_request_distribution=reqdist,
        )
        self._draft_md_cache.pop(id(chunk), None)
        # As in _run_mtp_fused_loop: the program bumps this one seq_lens in place.
        seq_lens_set = {id(md.seq_lens): md.seq_lens for md in loop_md.values()}
        if len(seq_lens_set) != 1:
            return None
        (seq_lens,) = seq_lens_set.values()
        step0_md = self._build_draft_attn_metadata(
            chunk=chunk,
            step_idx=0,
            seq_lens_delta=0,
            num_rejected_np=num_rejected_np,
            num_tokens_padded=input_ids.shape[0],
        )
        mk = cast(Any, self.draft_model).model.mk_draft
        step0_starts = step0_md[mk.attn_prefix].query_start_loc
        step0_seq_lens = step0_md[mk.attn_prefix].seq_lens
        extras = self._seed_extras.get(id(chunk))
        draft_rows = (
            extras[0]
            if extras is not None
            else self._padded_draft_rows(last_token_indices, width)
        )
        K = self.speculative_config.num_speculative_tokens
        if self._mk_draft_step0_loop is None:
            from .mtp_fused_loop import build_mk_draft_step0_loop

            # The MK step-0 compile config (sizes cut to the kernel's rows), as
            # _run_mk_draft_step0.
            with (
                set_model_tag("eagle_head"),
                set_vllm_model_wrapper_context(
                    mesh=self.runner.mesh, vllm_config=self._mk_step0_cfg
                ),
                set_current_vllm_config(self._mk_step0_cfg),
            ):
                self._mk_draft_step0_loop = build_mk_draft_step0_loop(
                    vllm_config=self._mk_step0_cfg,
                    prefix=f"mk_draft_step0_loop_k{K}",
                    mtp=self.draft_model,
                    num_steps=K - 1,
                    rows_per_request=4,
                    dynamic_arg_dims=getattr(self.draft_model, "_dynamic_arg_dims", {}),
                )
            self._mk_draft_step0_loop_warm = False
            logger.info("MK draft step 0 and the draft loop run as one program.")
        self._mark_draft_padding(chunk.num_reqs, width)
        args = (
            input_ids,
            positions,
            target_hidden_states,
            draft_rows,
            step0_starts,
            step0_seq_lens,
            seq_lens,
        )
        # The loop's context, as _run_mtp_fused_loop sets it (the step-0 kernel
        # reads only its arguments and the block tables).
        with (
            set_model_tag("eagle_head"),
            set_forward_context(
                loop_md,
                self.draft_vllm_config,
                num_tokens=width,
                num_tokens_across_dp=self.runner._dp_num_tokens_across_dp(width),
            ),
            set_vllm_model_wrapper_context(
                mesh=self.runner.mesh, vllm_config=self.draft_vllm_config
            ),
        ):
            if not self._mk_draft_step0_loop_warm:
                # Trace + compile, then run compiled (as the fused loop): the
                # repeat rewrites the same draft K/V rows; seq_lens is put back
                # first because the loop advanced it.
                seq_lens_step1 = seq_lens.clone()
                self._mk_draft_step0_loop(*args)
                seq_lens.copy_(seq_lens_step1)
                self._mk_draft_step0_loop_warm = True
            return list(self._mk_draft_step0_loop(*args))

    def _draft_model_for_step(self, step_idx: int) -> torch.nn.Module:
        """The compiled program draft step `step_idx` runs.

        Without IndexShare that is always the draft itself. With it, step 0
        runs the draft (indexer on) and steps 1+ the loop-step program
        (indexer off). `skip_topk` is set before every call, but it only
        matters on each program's first run, when it gets baked in.
        """
        assert self.draft_model is not None
        loop_model = self._mtp_loop_model
        if loop_model is None:
            return self.draft_model
        loop_step = step_idx > 0
        self._mtp_set_skip_topk(loop_step)
        return loop_model if loop_step else self.draft_model

    def _mtp_set_skip_topk(self, skip: bool) -> None:
        if self._share_mtp_indices:
            assert self.draft_model is not None
            self.draft_model.model.set_skip_topk(skip)

    def _mtp_compact_and_save(self, gather_indices: torch.Tensor) -> list[torch.Tensor]:
        """Compact step 0's per-token top-k rows to one row per request, then
        snapshot them.

        Step 0 writes one buffer row per token of the chunk's forward; the loop
        steps read row i for request i, so the rows have to be gathered to the
        front first. The snapshot is what makes this correct for more than one
        chunk: the buffer is a single tensor indexed by
        position-in-the-current-forward, so the *next* chunk's step-0 indexer
        write lands on exactly these rows and destroys them.
        """
        assert self.draft_model is not None
        self.draft_model.model.compact_topk_indices(gather_indices)
        num_rows = gather_indices.shape[0]
        return [buf[:num_rows].clone() for buf in self._mtp_topk_buffers]

    def _mtp_restore_topk(self, saved: list[torch.Tensor]) -> None:
        """Put this chunk's step-0 rows back at the front before its forward."""
        for buf, rows in zip(self._mtp_topk_buffers, saved):
            buf[: rows.shape[0]] = rows

    def _validate_kv_sharing_supported(self) -> None:
        """Fail closed on TPU paths that cannot honour `skip_kv_update`.

        A cross-model KV-sharing draft is only safe when the attention impl
        actually skips the KV write — otherwise its zeroed dummy K/V lands in
        the target's cache. Two TPU paths reject `skip_kv_update` when the
        kernel is built (`PallasAttentionBackendImpl._validate_pcp_streaming_
        support`, and the bundled block-major RPA); surface them here so the
        failure is a startup error instead of silent corruption or a
        mid-serving raise.
        """
        if PcpStaticSupportValidator.from_vllm_config(self.vllm_config).enabled:
            raise NotImplementedError(
                "Cross-model KV-sharing speculative decoding (Gemma-4 MTP) "
                "requires skip_kv_update, which PCP streaming attention does "
                "not support."
            )

    def _setup_gemma4_kv_sharing(
        self,
        target_model,
        target_attn_layer_names: set[str],
    ) -> None:
        """Wire Q-only draft layers to read the target model's KV cache.

        Only draft layers that declare `is_kv_shared_layer` participate, so
        this is a silent no-op for an MTP draft that owns its KV cache
        (DeepSeek-V4). When any layer is wired, `self._draft_kv_shared` is set
        and every declaring layer must resolve to a target — a partially wired
        draft would write dummy K/V into the target's cache through its
        unwired layers, so an unresolvable layer raises rather than warns.
        """
        from collections import defaultdict

        # Decide participation before touching either config: this runs for
        # every `mtp` draft, and one that owns its KV cache must not be
        # required to expose a config shape it never needs.
        if not (
            hasattr(self.draft_model, "model")
            and hasattr(self.draft_model.model, "layers")
        ):
            return

        # The draft model declares whether its attention reads the target's
        # cache; `speculative_config.method` cannot distinguish Gemma-4 MTP
        # from DeepSeek-V4 MTP.
        shared_layers = [
            (idx, layer)
            for idx, layer in enumerate(self.draft_model.model.layers)
            if getattr(getattr(layer, "self_attn", None), "is_kv_shared_layer", False)
        ]
        if not shared_layers:
            return
        self._validate_kv_sharing_supported()

        assert self.draft_model is not None
        draft_text_config = self.draft_model.config.get_text_config()
        target_text_config = target_model.config.get_text_config()
        target_layer_types = getattr(target_text_config, "layer_types", [])
        target_num_kv_shared = getattr(target_text_config, "num_kv_shared_layers", 0)
        num_non_shared = len(target_layer_types) - target_num_kv_shared
        type_to_target_indices: dict[str, list[int]] = defaultdict(list)
        for idx, lt in enumerate(target_layer_types[:num_non_shared]):
            type_to_target_indices[lt].append(idx)

        target_prefix = "model.layers"
        # MUST BE SORTED to prevent hash-seed desyncs across TP workers
        for name in sorted(target_attn_layer_names):
            if ".layers." in name:
                target_prefix = name.split(".layers.")[0] + ".layers"
                break

        draft_layer_types = getattr(draft_text_config, "layer_types", [])
        for draft_idx, layer in shared_layers:
            attn = getattr(layer.self_attn, "attn", None)
            if attn is None:
                raise RuntimeError(
                    f"Draft layer {draft_idx} declares is_kv_shared_layer but "
                    "exposes no self_attn.attn to wire; cannot guarantee it "
                    "will not write into the target's KV cache."
                )

            draft_layer_type = (
                draft_layer_types[draft_idx]
                if draft_idx < len(draft_layer_types)
                else "full_attention"
            )
            candidates = type_to_target_indices.get(draft_layer_type, [])
            if not candidates:
                raise RuntimeError(
                    f"No target layer of type '{draft_layer_type}' to share KV "
                    f"with for draft layer {draft_idx}. Leaving it unwired "
                    "would let it write dummy K/V into the target's cache."
                )

            # MTP layers share the LAST target layer of the matching attention type
            target_idx = candidates[-1]
            target_layer_name = f"{target_prefix}.{target_idx}.self_attn.attn"
            # Set BOTH: the module attribute is what get_kv_cache_spec reads to
            # skip allocating a cache for this layer, while the Pallas impl
            # derives `skip_kv_update` from its OWN copy (see
            # PallasAttentionBackendImpl.initialize_kernel / forward). Setting
            # only the module attr leaves the impl writing zeroed dummy K/V
            # over the target's real entries.
            attn.kv_sharing_target_layer_name = target_layer_name
            impl = getattr(attn, "impl", None)
            if impl is None:
                raise RuntimeError(
                    f"Draft attention layer {draft_idx} has no `impl`; cannot "
                    "enable skip_kv_update for cross-model KV sharing."
                )
            impl.kv_sharing_target_layer_name = target_layer_name

            logger.info(
                "Gemma4 MTP (TPU): draft layer %d (%s) -> %s",
                draft_idx,
                draft_layer_type,
                target_layer_name,
            )

        # Only now that every declaring layer is wired: the propose loop reads
        # this to freeze positions/seq_lens across draft steps.
        self._draft_kv_shared = True

    def _draft_moe_ctx(self):
        """The MoE collection chunking the draft forward runs under.

        The draft's graph is traced once over symbolic token counts, so a
        token-count-dependent chunk count would pin it to one bucket. The
        count is fixed from the token buckets the draft is padded to, which
        keeps the configured chunk size as the bound at the largest bucket.
        """
        return fixed_moe_collection_chunks(
            tuple(int(bucket) for bucket in self.runner.num_tokens_paddings)
        )

    def _load_draft_model(self, target_model: torch.nn.Module | None = None) -> None:
        logger.info("Loading %s draft model...", self.speculative_config.method)
        _ensure_vllm_configure_post_pass_idempotent()
        model_loader = get_model_loader(self.vllm_config.load_config)
        # Tag the draft compile with "eagle_head" so its torch.compile cache
        # lives in a separate prefix from the target's "backbone" prefix.
        draft_tp1_ctx = (
            _force_draft_tp1() if self._draft_replicated else contextlib.nullcontext()
        )
        self.draft_vllm_config = copy.copy(self.vllm_config)
        draft_model_config = copy.copy(self.speculative_config.draft_model_config)
        draft_model_config.runner_type = "draft"
        draft_compilation_config = copy.copy(self.vllm_config.compilation_config)
        draft_compilation_config.inductor_compile_config = {
            k: v
            for k, v in dict(
                self.vllm_config.compilation_config.inductor_compile_config or {}
            ).items()
            if k not in ("pre_grad_custom_pass", "inductor_pre_grad_custom_pass")
        }
        draft_compilation_config.inductor_compile_config["_vllm_model_tag"] = (
            "eagle_head"
        )
        self.draft_vllm_config.compilation_config = draft_compilation_config
        with (
            set_model_tag("eagle_head"),
            set_vllm_model_wrapper_context(
                mesh=self.runner.mesh, vllm_config=self.draft_vllm_config
            ),
            set_current_vllm_config(self.draft_vllm_config),
            draft_tp1_ctx,
            _q38_dlf_draft_filter(self.speculative_config.method),
        ):
            if (
                target_model is not None
                and self.speculative_config.method == "mtp"
                and self._draft_tp_matches_target
            ):
                self.draft_model = self._load_mtp_draft_sharing_head(
                    model_loader, draft_model_config, target_model
                )
            else:
                self.draft_model = model_loader.load_model(
                    # pyrefly: ignore[unexpected-keyword]
                    vllm_config=self.draft_vllm_config,
                    # pyrefly: ignore[unexpected-keyword]
                    model_config=draft_model_config,
                )

    def _load_mtp_draft_sharing_head(
        self,
        model_loader,
        draft_model_config,
        target_model: torch.nn.Module,
    ) -> torch.nn.Module:
        """Loads an MTP draft that borrows the target's embed_tokens and lm_head.

        Mirrors ``BaseModelLoader.load_model`` with the sharing moved between
        construction and weight loading. A replicated draft otherwise holds
        its own full-vocabulary embedding and head (two vocab x hidden bf16
        tables) through the load and the FP8 requantization of its experts,
        and on a pipeline's last stage that HBM is not there.
        """
        from vllm.model_executor.model_loader import base_loader
        from vllm.model_executor.model_loader.utils import initialize_model
        from vllm.utils.torch_utils import set_default_torch_dtype

        vllm_config = self.draft_vllm_config
        load_device = vllm_config.load_config.device
        if load_device is None:
            load_device = vllm_config.device_config.device
        assert load_device is not None
        target_device = torch.device(load_device)
        with set_default_torch_dtype(draft_model_config.dtype):
            with target_device:
                model = cast(
                    torch.nn.Module,
                    initialize_model(
                        # pyrefly: ignore[unexpected-keyword]
                        vllm_config=vllm_config,
                        # pyrefly: ignore[unexpected-keyword]
                        model_config=draft_model_config,
                    ),
                )
            before = _draft_head_modules(model)
            maybe_share_embeddings(model, target_model, True)
            maybe_share_lm_head(
                model,
                target_model,
                self._draft_replicated,
                True,
                materialize_if_mismatched=False,
            )
            # A borrowed module already carries the target's weights; a
            # module the draft kept (`has_own_lm_head`) still loads its own.
            # Keys are the checkpoint-name fragments of each module sharing
            # can replace, including DeepSeek-style per-layer heads.
            after = _draft_head_modules(model)
            shared_keys = tuple(
                key for key in before if after.get(key) is not before[key]
            )
            model_load_weights = cast(Callable[..., Any], model.load_weights)
            model_is_unused = getattr(model, "is_unused_checkpoint_weight", None)

            def load_weights(weights: Iterable[tuple[str, torch.Tensor]]) -> Any:
                return model_load_weights(
                    (name, weight)
                    for name, weight in weights
                    if not any(key in name for key in shared_keys)
                )

            cast(Any, model).load_weights = load_weights
            cast(Any, model).is_unused_checkpoint_weight = lambda name: (
                model_is_unused is not None and model_is_unused(name)
            ) or any(key in name for key in shared_keys)
            try:
                model_loader.load_weights(model, draft_model_config)
            finally:
                del cast(Any, model).load_weights
                del cast(Any, model).is_unused_checkpoint_weight
            if base_loader._has_online_quant(model):
                base_loader.finalize_layerwise_processing(model, draft_model_config)
            base_loader.process_weights_after_loading(
                model, draft_model_config, target_device
            )
        return model.eval()

    def _validate_prefill_only_draft_model(
        self, draft_attn_layer_names: set[str]
    ) -> None:
        """Validate draft KV-cache capabilities known only after model load."""
        allowed = getattr(self.draft_model, "prefill_only_kv_spec_types", None) or (
            FullAttentionSpec,
        )
        kv_cache_specs = self.runner.get_kv_cache_spec()
        for layer_name in sorted(draft_attn_layer_names):
            spec = kv_cache_specs.get(layer_name)
            if not isinstance(spec, allowed):
                names = ", ".join(t.__name__ for t in allowed)
                raise NotImplementedError(
                    f"A prefill-only MTP draft requires ({names}) for layer "
                    f"{layer_name}, got {type(spec).__name__}"
                )

    @staticmethod
    def _split_dsa_draft_layers(
        all_attn_layers: dict[str, AttentionLayerBase],
        draft_attn_layer_names: set[str],
    ) -> tuple[list[str], list[str]]:
        """Split a DSA draft's attention layers into (indexer K caches, MLA).

        Returns two empty lists for any draft with no lightning indexer, which
        is every non-DSA draft: eagle3, Qwen3.5 MTP, DFlash/DSpark, and a
        pre-V3.2 DeepSeek MTP.
        """
        try:
            from vllm.model_executor.layers.attention.mla_attention import MLAAttention
            from vllm.model_executor.models.deepseek_v2 import DeepseekV32IndexerCache
        except ImportError:
            # A vLLM build without DSA cannot have loaded a DSA draft.
            return [], []

        indexer_names = sorted(
            name
            for name in draft_attn_layer_names
            if isinstance(all_attn_layers.get(name), DeepseekV32IndexerCache)
        )
        if not indexer_names:
            return [], []
        mla_names = sorted(
            name
            for name in draft_attn_layer_names
            if isinstance(all_attn_layers.get(name), MLAAttention)
        )
        return indexer_names, mla_names

    def _validate_dsa_draft(
        self,
        all_attn_layers: dict[str, AttentionLayerBase],
        draft_attn_layer_names: set[str],
    ) -> None:
        """Prove a sparse-attention (DSA) draft's KV caches are usable.

        A GLM-5.2 / DeepSeek-V3.2 MTP draft owns two KV caches per MTP layer:
        the MLA latent cache and the lightning indexer's fp8 K cache. Both are
        `AttentionLayerBase`s that register themselves in the *shared*
        `static_forward_context` -- the draft's compilation config is a shallow
        copy of the target's, so the two models write into one registry -- and
        both therefore reach `TPUModelRunner.get_kv_cache_spec` and, via the
        registry diff above, `_draft_attn_layer_names`. Registration needs no
        new code; what it needs is a check that the generic path really covered
        them, because every way it can fail is silent.

        A layer whose module type falls through the spec walk's trailing
        `else: continue` gets no `KVCacheSpec`. The KV cache manager then
        allocates nothing for it, its `kv_cache` stays a 0-element tensor, and
        `VllmTPUSparseAttnIndexer.forward_oot` returns the top-k buffer without
        having written it. The draft attends to whatever that buffer held --
        all -1 once `_init_mtp_index_sharing` seeds it, i.e. nothing at all --
        so every proposal comes out of an empty attend and the acceptance rate
        collapses to roughly what an unconditioned draft would get. No
        exception is raised anywhere along that path, which is exactly why it
        is worth one check at load.
        """
        indexer_names, mla_names = self._split_dsa_draft_layers(
            all_attn_layers, draft_attn_layer_names
        )
        if not indexer_names:
            return

        if not mla_names:
            raise RuntimeError(
                "The draft model registered a DSA lightning indexer "
                f"({indexer_names[0]}) but no MLA attention layer. The "
                "indexer only scores and selects KV positions; sparse MLA "
                "is what reads them. A draft with one and not the other "
                "cannot run."
            )

        # Only a draft replicated *below* the target's TP is a problem. At
        # target_tp == 1 both flags are set and nothing is sharded either way.
        if self._draft_replicated and not self._draft_tp_matches_target:
            target_tp = self.vllm_config.parallel_config.tensor_parallel_size
            raise NotImplementedError(
                "A DSA (sparse-MLA) draft cannot run replicated "
                "(draft_tensor_parallel_size=1). Its sparse-MLA and "
                "lightning-indexer Pallas ops are built against the runner's "
                "full TP mesh, and unlike the dense RPA path -- where "
                "`_initialize_attention_kernels` swaps in a LOCAL "
                "(non-shard_map) kernel for a replicated draft -- there is no "
                "single-device variant to relocate them to, so the kernels "
                "would shard head-parallel work over weights loaded "
                "unsharded. Set draft_tensor_parallel_size to the target's "
                f"tensor_parallel_size ({target_tp})."
            )

        kv_cache_specs = self.runner.get_kv_cache_spec()
        unregistered = [
            name for name in (*mla_names, *indexer_names) if name not in kv_cache_specs
        ]
        if unregistered:
            missing_types = sorted(
                {type(all_attn_layers[name]).__name__ for name in unregistered}
            )
            raise RuntimeError(
                "These DSA draft layers got no KVCacheSpec, so no KV cache "
                "would be allocated for them and the draft would silently "
                f"attend to nothing: {unregistered}. "
                "`TPUModelRunner.get_kv_cache_spec` needs a branch for their "
                f"module types ({missing_types})."
            )

        logger.info(
            "DSA draft KV caches registered: %d sparse-MLA layer(s) %s, "
            "%d lightning-indexer K cache(s) %s.",
            len(mla_names),
            mla_names,
            len(indexer_names),
            indexer_names,
        )

    @_static_shape_args
    @direct_dispatch.site("draft_propose_token")
    @torch.compile(backend="tpu", fullgraph=True, dynamic=False)
    def _draft_propose_token(self, hidden: torch.Tensor) -> torch.Tensor:
        # Draft lm-head + greedy argmax, wrapped in one torch.compile region
        # keyed on input shape only (mirrors the target's compute_selected_logits).
        # Run raw, compute_logits + argmax + the int32 cast are eager ops the
        # torch-tpu DEFER_AND_FUSE path fuses with per-step-varying neighbors in
        # the K-step propose loop -> a fresh fused program per context. Enclosing
        # them makes a fixed, bucketed program per [n, hidden] shape.
        return self._propose_token_body(hidden)

    def _propose_token_body(self, hidden: torch.Tensor) -> torch.Tensor:
        """`_draft_propose_token`'s traced body (also traced by
        `_draft_token_and_rows`)."""
        assert self.draft_model is not None
        d2t = getattr(self.draft_model, "draft_id_to_target_id", None)
        if d2t is None:
            # No draft->target mapping table. Upstream compute_logits then asserts
            # the head is already target-vocab-width, so plain argmax yields
            # target ids.
            return greedy_draft_token(self.draft_model, hidden)
        draft_id = self.draft_model.logits_processor(
            self.draft_model.lm_head, hidden
        ).argmax(dim=-1)
        return (draft_id + d2t[draft_id]).to(torch.int32)

    def _mark_draft_padding(self, num_valid: int, num_rows: int) -> None:
        """VLLM_TPU_MTP_DRAFT_PADDING_MASK: the MoE padding mask for a draft
        forward over ``num_rows`` rows of which the first ``num_valid`` are
        real, so padded draft rows get zero route weight. The next target
        forward writes its own (_token_padding_update)."""
        state = token_padding._padding_state
        if not envs.VLLM_TPU_MTP_DRAFT_PADDING_MASK or state is None:
            return
        if (
            envs.VLLM_TPU_HOST_LEAN
            and not envs.VLLM_TPU_PREFLAT_FWD_ARGS
            and "_preflat_base" not in state.__dict__
        ):
            if "_last_key" in state.__dict__ or hasattr(type(state), "_last_key"):
                state._last_key = (num_valid, num_rows)
            state.write_lean(num_valid, num_rows)
            return
        update_from_device = getattr(state, "update_from_device", None)
        if update_from_device is None:
            state.update(num_valid, num_rows)
            return
        length = state.local_padding_mask.shape[0]

        def build() -> torch.Tensor:
            host = torch.zeros(length, dtype=torch.bool)
            host[num_valid:num_rows] = True
            return host

        update_from_device(
            num_valid,
            num_rows,
            lambda: self._device_constant(
                ("draft_padding", num_valid, num_rows, length), build
            ),
        )

    def _device_constant(self, key, build) -> torch.Tensor:
        """A small read-only device tensor that depends only on `key` (e.g.
        the request count), uploaded once instead of every step."""
        cache = self.__dict__.setdefault("_device_constants", {})
        t = cache.get(key)
        if t is None:
            t = build().to(self.runner.device)
            cache[key] = t
        return t

    @_static_shape_args
    @torch.compile(backend="tpu", fullgraph=True, dynamic=False)
    def _draft_gather_carries(
        self,
        hidden: torch.Tensor,
        positions: torch.Tensor,
        last_hidden: torch.Tensor,
        indices: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # First-pass per-request carries: gather the last-token hidden, position,
        # and pre-lm-head hidden in one compiled region. Run raw (advanced
        # indexing), these three gathers are eager ops the DEFER_AND_FUSE path
        # fuses with the step's seq_lens/positions arithmetic into a per-context
        # program. index_select is value-identical to hidden[indices].
        indices = indices.clamp_min(0)
        pos_carry = (
            torch.index_select(positions, 1, indices)
            if positions.ndim == 2
            else torch.index_select(positions, 0, indices)
        )
        return (
            torch.index_select(hidden, 0, indices),
            pos_carry,
            torch.index_select(last_hidden, 0, indices),
        )

    @_static_shape_args
    @torch.compile(backend="tpu", fullgraph=True, dynamic=False)
    def _draft_token_and_rows(
        self, last_hidden: torch.Tensor, hidden: torch.Tensor, rows: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """VLLM_TPU_DRAFT_ROWS_FRESH: `_draft_propose_token(last_hidden[:rows])`
        plus `hidden[:rows]` as a buffer of its own, from the untrimmed step-0
        outputs (same shapes into the lm-head, same values)."""
        token = self._propose_token_body(last_hidden[:rows])
        return token, hidden[:rows].clone()

    @_static_shape_args
    @direct_dispatch.site("draft_gather_positions")
    @torch.compile(backend="tpu", fullgraph=True, dynamic=False)
    def _draft_gather_positions(
        self, positions: torch.Tensor, indices: torch.Tensor
    ) -> torch.Tensor:
        # The position carry of _draft_gather_carries, for a row-selected
        # step 0 whose hidden outputs are already per request. Clamped here
        # like the other gathers: a PCP-localized index is -1 for a row this
        # rank does not own.
        indices = indices.clamp_min(0)
        return torch.index_select(positions, positions.ndim - 1, indices)

    def _draft_rows_carry_and_token_impl(
        self, positions: torch.Tensor, indices: torch.Tensor, last_hidden: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # `_draft_gather_positions` + `_draft_propose_token` as one program for
        # a row-selected step 0: the position carry and the first draft token,
        # the same ops in one dispatch.
        assert self.draft_model is not None
        indices = indices.clamp_min(0)
        positions_carry = torch.index_select(positions, positions.ndim - 1, indices)
        d2t = getattr(self.draft_model, "draft_id_to_target_id", None)
        if d2t is None and (
            envs.VLLM_TPU_DRAFT_CARRY_SHARD_ARGMAX or envs.VLLM_TPU_DRAFT_TOP_TOKENS
        ):
            token = greedy_draft_token(self.draft_model, last_hidden)
        elif d2t is None:
            token = (
                self.draft_model.compute_logits(last_hidden)
                .argmax(dim=-1)
                .to(torch.int32)
            )
        else:
            draft_id = self.draft_model.logits_processor(
                self.draft_model.lm_head, last_hidden
            ).argmax(dim=-1)
            token = (draft_id + d2t[draft_id]).to(torch.int32)
        return positions_carry, token

    @_static_shape_args
    @direct_dispatch.site("draft_rows_carry_and_token")
    @torch.compile(backend="tpu", fullgraph=True, dynamic=False)
    def _draft_rows_carry_and_token_compiled(
        self, positions: torch.Tensor, indices: torch.Tensor, last_hidden: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self._draft_rows_carry_and_token_impl(positions, indices, last_hidden)

    def _draft_rows_carry_and_token(
        self, positions: torch.Tensor, indices: torch.Tensor, last_hidden: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if positions.device.type == "tpu":
            return self._draft_rows_carry_and_token_compiled(
                positions, indices, last_hidden
            )
        return self._draft_rows_carry_and_token_impl(positions, indices, last_hidden)

    def _draft_rows_carry_token_fresh_impl(
        self,
        positions: torch.Tensor,
        indices: torch.Tensor,
        last_hidden: torch.Tensor,
        hidden: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """``VLLM_TPU_DRAFT_CARRY_ROWS_FRESH``: trim untrimmed ``[capacity, h]``
        step-0 outputs inside the carry program and return the hidden carry as
        a fresh buffer, avoiding eager ``[:rows]`` ``execute_as_strided`` copies."""
        rows = indices.shape[0]
        positions_carry, token = self._draft_rows_carry_and_token_impl(
            positions, indices, last_hidden[:rows]
        )
        return positions_carry, token, hidden[:rows].clone()

    @_static_shape_args
    @direct_dispatch.site("draft_rows_carry_token_fresh")
    @torch.compile(backend="tpu", fullgraph=True, dynamic=False)
    def _draft_rows_carry_token_fresh_compiled(
        self,
        positions: torch.Tensor,
        indices: torch.Tensor,
        last_hidden: torch.Tensor,
        hidden: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self._draft_rows_carry_token_fresh_impl(
            positions, indices, last_hidden, hidden
        )

    def _draft_rows_carry_token_fresh(
        self,
        positions: torch.Tensor,
        indices: torch.Tensor,
        last_hidden: torch.Tensor,
        hidden: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if positions.device.type == "tpu":
            return self._draft_rows_carry_token_fresh_compiled(
                positions, indices, last_hidden, hidden
            )
        return self._draft_rows_carry_token_fresh_impl(
            positions, indices, last_hidden, hidden
        )

    @_static_shape_args
    @torch.compile(backend="tpu", fullgraph=True, dynamic=False)
    def _draft_combine_hidden_states(
        self, aux0: torch.Tensor, aux1: torch.Tensor, aux2: torch.Tensor
    ) -> torch.Tensor:
        # Eagle3 always exposes exactly 3 aux hidden states. Fold the torch.cat
        # and the combine Linear into ONE compiled region keyed on
        # [num_tokens, aux_w] so torch-tpu's eager DEFER_AND_FUSE can't (a) split
        # the cat into a standalone program, (b) emit a distinct cat+mm grouping
        # per live dispatch context, or (c) fuse the combine mm forward into the
        # downstream draft_input_ids seed scatter. Same pattern as
        # _draft_propose_token / _draft_gather_carries.
        assert self.draft_model is not None
        return self.draft_model.combine_hidden_states(
            torch.cat((aux0, aux1, aux2), dim=-1)
        )

    def _draft_seed_input_ids_impl(
        self,
        input_ids: torch.Tensor,
        last_token_indices: torch.Tensor,
        next_token_ids: torch.Tensor,
    ) -> torch.Tensor:
        # Functional (no in-place) eagle3 first-pass input prep so fullgraph
        # holds: (1) left-shift by one (mirrors set_inputs_first_pass), (2)
        # scatter the per-request seed token at last_token_indices. Run raw, the
        # clone+shift and the index assignment are eager ops the DEFER_AND_FUSE
        # path fuses with the combine mm / metadata per context. Wrapping in one
        # compiled region keyed on [len(input_ids), len(indices)] removes them
        # from the per-context re-fusion. torch.cat((ids[1:], ids[-1:])) is
        # value-identical to clone()+[:-1]=ids[1:] (last slot keeps its own
        # value), and index_put is the functional twin of ids[idx] = val.
        shifted = input_ids
        if input_ids.shape[0] > 1:
            shifted = torch.cat((input_ids[1:], input_ids[-1:]), dim=0)
        return shifted.index_put(
            (last_token_indices,), next_token_ids.to(input_ids.dtype)
        )

    @_static_shape_args
    @torch.compile(backend="tpu", fullgraph=True, dynamic=False)
    def _draft_seed_input_ids_compiled(
        self,
        input_ids: torch.Tensor,
        last_token_indices: torch.Tensor,
        next_token_ids: torch.Tensor,
    ) -> torch.Tensor:
        return self._draft_seed_input_ids_impl(
            input_ids, last_token_indices, next_token_ids
        )

    def _draft_seed_input_ids(
        self,
        input_ids: torch.Tensor,
        last_token_indices: torch.Tensor,
        next_token_ids: torch.Tensor,
    ) -> torch.Tensor:
        if input_ids.device.type == "tpu":
            return self._draft_seed_input_ids_compiled(
                input_ids, last_token_indices, next_token_ids
            )
        return self._draft_seed_input_ids_impl(
            input_ids, last_token_indices, next_token_ids
        )

    def propose(
        self,
        sampled_token_ids: list[list[int]] | None,
        discard_sampled_tokens_req_indices: list[int],
        num_rejected_tokens_np: np.ndarray | None,
        scheduler_output,
        return_device: bool = False,
        next_tokens_per_chunk: list[torch.Tensor] | None = None,
        device_seed: torch.Tensor | None = None,
    ) -> list[list[int]] | torch.Tensor:
        """Generate K draft tokens per request via the eagle3 draft model.

        Args:
            sampled_token_ids: post-rejection sampled tokens per request.
            discard_sampled_tokens_req_indices: request indices whose sampled
                tokens should be discarded (partial-prefill case).
            num_rejected_tokens_np: per-request count of draft tokens that
                were rejected this step.
            scheduler_output: vLLM SchedulerOutput; used for partial-prefill
                next-token lookup via scheduler_output.num_scheduled_tokens.
            return_device: when True, return the raw ``[num_reqs, K]`` int32
                device tensor instead of host nested lists. The async path uses
                this to pack drafts into the next-step substitution source
                without a D2H on the critical path; the sync path keeps the
                list return.
            next_tokens_per_chunk: spec verify step (sync and async) —
                per-chunk on-device rejection-sampler output, passed to each
                chunk's ``_prepare_draft_inputs`` so the draft seed is read
                from device instead of the host ``sampled_token_ids``.
            device_seed: prefill / non-spec step (sync and async) —
                ``[total_reqs]`` device tensor of the just-sampled tokens.

        Returns (sync) a list of length num_reqs, each inner list holding K
        draft tokens; or (return_device) the ``[num_reqs, K]`` device tensor.
        """
        runner = self.runner
        self._draft_md_cache.clear()
        self._seed_extras.clear()
        num_reqs = runner.input_batch.num_reqs
        if num_reqs == 0:
            return []

        K = self.speculative_config.num_speculative_tokens

        chunks = self.draft_chunks
        if not chunks:
            raise RuntimeError(
                f"{self.__class__.__name__}.propose() called but no draft chunks were "
                "captured (aux_hidden_states was None for every target chunk "
                "in eagle3, or no hidden_states were captured). "
                "Ensure target verify step correctly recorded state."
            )
        if self._draft_asm is not None:
            self._draft_asm.begin(
                chunks, next_tokens_per_chunk, scheduler_output, return_device
            )
        # First pass, per chunk — mirrors the target's chunked verify forward.
        # _prepare_draft_inputs returns last_token_indices padded to the chunk's
        # loop bucket p, so the per-request gathers/carries below are
        # bucket-shaped (constant) and don't recompile as num_reqs shrinks. Each
        # chunk's drafts stay [p]-shaped through the loop; we slice to the real
        # num_reqs only once at the end.
        hidden_carry_per_chunk = []
        positions_carry_per_chunk = []
        rejected_per_chunk = []
        # The same counts as host arrays for the draft metadata builds; None
        # when async, where they stay on device.
        rejected_np_per_chunk: list[np.ndarray | None] = []
        uses_aux_hidden_state = self._draft_uses_aux_hidden_state()
        draft_tokens_per_chunk = []
        is_async = next_tokens_per_chunk is not None
        # IndexShare: each chunk's step-0 top-k rows, saved right after its
        # compaction (see _mtp_compact_and_save).
        saved_topk_per_chunk: list[list[torch.Tensor]] = []
        # Set when one program produced every draft token (MK_DRAFT_FUSED_LOOP).
        draft_done = False
        all_steps_enabled = (
            self._mtp_fused_all_steps_decode is not None
            or self._mtp_fused_all_steps_capacity is not None
        ) and not runner._dp_lockstep_enabled()
        all_steps_stacked_per_chunk: list[torch.Tensor | None] = [None] * len(chunks)
        for ci, chunk in enumerate(chunks):
            if uses_aux_hidden_state:
                with set_model_tag("eagle_head"):
                    target_hidden_states = self._draft_combine_hidden_states(
                        *chunk.aux_hidden_states
                    )
            else:
                assert chunk.hidden_states is not None, (
                    "DraftChunkInputs.hidden_states is required when the "
                    "draft does not use aux hidden states, but no plain "
                    "hidden state was captured for this chunk."
                )
                if self.speculative_config.method == "eagle3":
                    assert self.draft_model is not None
                    with set_model_tag("eagle_head"):
                        target_hidden_states = self.draft_model.combine_hidden_states(
                            chunk.hidden_states
                        )
                else:
                    # MTP: does not use combine_hidden_states
                    target_hidden_states = self._mtp_target_hidden_states(chunk)

            (input_ids, positions, last_token_indices, num_rejected) = (
                self._prepare_draft_inputs(
                    chunk,
                    sampled_token_ids,
                    discard_sampled_tokens_req_indices,
                    num_rejected_tokens_np,
                    scheduler_output,
                    next_tokens_device=(
                        None
                        if next_tokens_per_chunk is None
                        else next_tokens_per_chunk[ci]
                    ),
                    device_seed=device_seed,
                )
            )
            rejected_per_chunk.append(num_rejected)
            rejected_np_per_chunk.append(
                None if isinstance(num_rejected, torch.Tensor) else num_rejected
            )
            mk0 = self._mk_draft_step0_ready(
                chunk, len(chunks), int(input_ids.shape[0])
            )
            self._mk_draft_count("mk_draft_step0" if mk0 else "stock_step0")
            if mk0 and self._mk_fused_loop_wanted(K):
                # VLLM_TPU_MK_DRAFT_FUSED_LOOP: all K draft tokens from one program.
                all_tokens = _mk_program(
                    self._run_mk_draft_step0_loop, "fused step-0 + loop program"
                )(
                    chunk,
                    input_ids,
                    positions,
                    target_hidden_states,
                    last_token_indices,
                    rejected_np_per_chunk[ci],
                    self._loop_rejected_dev(chunk, num_rejected, is_async),
                )
                if all_tokens is not None:
                    # MK step 0 takes single-chunk steps only (_mk_draft_step0_ready),
                    # so this chunk's tokens are the step's.
                    assert len(chunks) == 1
                    draft_tokens_per_chunk.append(all_tokens)
                    draft_done = True
                    continue
            if mk0:
                # VLLM_TPU_MK_DRAFT: step 0 + carry + token 0 as one kernel call.
                hidden_carry, fused_token0, positions_carry = _mk_program(
                    self._run_mk_draft_step0, "step-0 program"
                )(
                    chunk,
                    input_ids,
                    positions,
                    target_hidden_states,
                    last_token_indices,
                    rejected_np_per_chunk[ci],
                )
                hidden_carry_per_chunk.append(hidden_carry)
                positions_carry_per_chunk.append(positions_carry)
                draft_tokens_per_chunk.append([fused_token0])
                continue
            if all_steps_enabled:
                fused_all = self._run_mtp_fused_all_steps(
                    chunk=chunk,
                    input_ids=input_ids,
                    positions=positions,
                    target_hidden_states=target_hidden_states,
                    last_token_indices=last_token_indices,
                    num_rejected=num_rejected,
                    num_rejected_np=rejected_np_per_chunk[ci],
                    is_async=is_async,
                )
                if fused_all is not None:
                    all_steps_stacked_per_chunk[ci] = fused_all
                    hidden_carry_per_chunk.append(None)  # type: ignore[arg-type]
                    positions_carry_per_chunk.append(None)  # type: ignore[arg-type]
                    draft_tokens_per_chunk.append(None)  # type: ignore[arg-type]
                    continue
            if (
                self._draft_asm is not None
                and getattr(self._draft_asm, "forward0", None) is not None
                and (
                    asm_fwd0 := self._draft_asm.forward0(
                        chunk, input_ids, positions, target_hidden_states
                    )
                )
                is not None
            ):
                last_hidden, hidden = asm_fwd0
            else:
                last_hidden, hidden = self._forward_draft_step0(
                    chunk=chunk,
                    input_ids=input_ids,
                    positions=positions,
                    target_hidden_states=target_hidden_states,
                    num_rejected_np=rejected_np_per_chunk[ci],
                    last_token_indices=last_token_indices,
                )
            # VLLM_TPU_DRAFT_ROWS_FRESH / VLLM_TPU_DRAFT_CARRY_ROWS_FRESH:
            # (untrimmed last_hidden, hidden, rows) when step 0's outputs are
            # trimmed by a view below.
            untrimmed = None
            if self._draft_rows:
                # Back from the fixed draft_rows length to the p carry rows.
                rows = last_token_indices.shape[0]
                if (
                    (
                        envs.VLLM_TPU_DRAFT_ROWS_FRESH
                        or envs.VLLM_TPU_DRAFT_CARRY_ROWS_FRESH
                        or self._draft_asm is not None
                    )
                    and last_hidden.shape[0] > rows
                    and hidden.shape[0] > rows
                ):
                    untrimmed = (last_hidden, hidden, rows)
                if (
                    self._draft_asm is not None
                    and getattr(self._draft_asm, "keep_rows", None) is not None
                    and self._draft_asm.keep_rows(chunk, last_hidden, hidden, rows)
                ):
                    pass
                else:
                    last_hidden = self._fit_draft_rows_output(last_hidden, rows)
                    hidden = self._fit_draft_rows_output(hidden, rows)
            # [p, h] / [p] carries + first-pass draft token, computed in compiled
            # regions (the three gathers, then lm-head+argmax) so torch-tpu's
            # eager DEFER_AND_FUSE path can't fuse them into per-context programs.
            # The gathers clamp their indices themselves: a PCP-localized
            # index is -1 for a row this rank does not own, and -1 would wrap
            # to the buffer's last row. (Kept inside the compiled gathers so
            # the clamp is not its own eager program every step.)
            if self._share_mtp_indices:
                saved_topk_per_chunk.append(
                    self._mtp_compact_and_save(last_token_indices.clamp_min(0))
                )
            has_non_default_layout = (
                chunk.sequence_layout_plan.descriptor
                != DEFAULT_SEQUENCE_LAYOUT_DESCRIPTOR
            )
            fused_token0 = None
            if (
                self._draft_asm is not None
                and (
                    asm_carry := self._draft_asm.carry(
                        chunk,
                        positions,
                        last_token_indices,
                        untrimmed,
                        hidden,
                        last_hidden,
                    )
                )
                is not None
            ):
                positions_carry, fused_token0, hidden_carry, last_hidden_carry = (
                    asm_carry
                )
            elif (
                self._draft_rows
                and envs.VLLM_TPU_DRAFT_CARRY_FUSED
                and not has_non_default_layout
            ):
                # Position carry + first draft token in one program.
                hidden_carry, last_hidden_carry = hidden, last_hidden
                if (
                    envs.VLLM_TPU_DRAFT_CARRY_ROWS_FRESH
                    and untrimmed is not None
                    and untrimmed[2] == last_token_indices.shape[0]
                ):
                    with set_model_tag("eagle_head"):
                        positions_carry, fused_token0, hidden_carry = (
                            self._draft_rows_carry_token_fresh(
                                positions,
                                last_token_indices,
                                untrimmed[0],
                                untrimmed[1],
                            )
                        )
                    if not getattr(self, "_carry_rows_fresh_logged", False):
                        self._carry_rows_fresh_logged = True
                        logger.info(
                            "DRAFT_CARRY_ROWS_FRESH: step 0 carry, token and "
                            "hidden trimmed in one program (%d of %d rows)",
                            untrimmed[2],
                            untrimmed[0].shape[0],
                        )
                else:
                    with set_model_tag("eagle_head"):
                        positions_carry, fused_token0 = (
                            self._draft_rows_carry_and_token(
                                positions, last_token_indices, last_hidden
                            )
                        )
                if self._carry_checks_done < 0:
                    self._check_carry_fused(
                        positions,
                        last_token_indices,
                        last_hidden,
                        positions_carry,
                        fused_token0,
                    )
            elif self._draft_rows:
                # The draft already returned one row per last token.
                hidden_carry, last_hidden_carry = hidden, last_hidden
                if (
                    envs.VLLM_TPU_DRAFT_ROWS_FRESH
                    and untrimmed is not None
                    and not has_non_default_layout
                ):
                    # The [:rows] views would each be re-materialized by an
                    # execute_as_strided program before the propose and the
                    # fused loop: trim inside the propose program instead.
                    with set_model_tag("eagle_head"):
                        fused_token0, hidden_carry = self._draft_token_and_rows(
                            *untrimmed
                        )
                    if not getattr(self, "_draft_rows_fresh_logged", False):
                        self._draft_rows_fresh_logged = True
                        logger.info(
                            "DRAFT_ROWS_FRESH: draft step 0 token and carry "
                            "trimmed in one program (%d of %d rows)",
                            untrimmed[2],
                            untrimmed[0].shape[0],
                        )
                positions_carry = self._draft_gather_positions(
                    positions, last_token_indices
                )
            else:
                hidden_carry, positions_carry, last_hidden_carry = (
                    self._draft_gather_carries(
                        hidden, positions, last_hidden, last_token_indices
                    )
                )
            if (
                chunk.sequence_layout_plan.descriptor
                != DEFAULT_SEQUENCE_LAYOUT_DESCRIPTOR
            ):
                last_hidden_carry = (
                    chunk.sequence_layout_plan.aggregate_request_aligned_tensor(
                        last_hidden_carry, last_token_indices.ge(0)
                    )
                )
            hidden_carry_per_chunk.append(hidden_carry)
            positions_carry_per_chunk.append(positions_carry)
            if fused_token0 is not None:
                draft_tokens_per_chunk.append([fused_token0])
            else:
                with set_model_tag("eagle_head"):
                    draft_tokens_per_chunk.append(
                        [self._draft_propose_token(last_hidden_carry)]
                    )

        # EP-DP lockstep: a rank with fewer chunks than the step's coordinated
        # bound pads with dummy chunks. Collectives pair across ranks in
        # emission order, so each draft step's padding runs right after this
        # rank's real chunks for that step, never all at the end.
        num_dp_pad_chunks = 0
        if self._dp_lockstep_sharded():
            num_dp_pad_chunks = max(0, runner._dp_step_num_chunks - len(chunks))
        dp_dummy = self._build_dp_dummy_draft() if num_dp_pad_chunks else None

        def pad_dp_draft_step(step: int) -> None:
            if dp_dummy is not None:
                for _ in range(num_dp_pad_chunks):
                    self._dp_dummy_draft_step(dp_dummy, step)

        pad_dp_draft_step(0)

        if (
            K > 1
            and not draft_done
            and any(s is None for s in all_steps_stacked_per_chunk)
        ):
            # Loop steps: uniform decode shape, one query per request. The
            # carries are padded to the chunk's bucket p, or wider (MK draft
            # step 0 may return the request capacity, _run_mk_draft_step0), so
            # the loop draft forward hits a precompiled trace with no
            # per-num_reqs recompile. Chunks handled by FUSED_DRAFT_ALL_STEPS
            # hold None here and are skipped.
            padded_nr_per_chunk = [
                0 if h is None else max(self._loop_bucket(c.num_reqs), h.shape[0])
                for c, h in zip(chunks, hidden_carry_per_chunk)
            ]
            loop_hidden = [
                None if h is None else _maybe_pad_dim0(h, p)
                for h, p in zip(hidden_carry_per_chunk, padded_nr_per_chunk)
            ]
            loop_positions = [
                None
                if pos is None
                else (
                    _maybe_pad_dim1(pos, p)
                    if (runner.uses_mrope and pos.ndim == 2)
                    else _maybe_pad_dim0(pos, p)
                )
                for pos, p in zip(positions_carry_per_chunk, padded_nr_per_chunk)
            ]
            # Per-chunk rejected count padded to kernel_num_reqs so the loop's
            # seq_lens subtraction is full-length (constant) — no per-num_reqs
            # recompile. Sync pads on the host (free, reused across the K-1 loop
            # steps); async pads the device tensor.
            rejected_dev_per_chunk = [
                None if s is not None else self._loop_rejected_dev(c, nr, is_async)
                for s, c, nr in zip(
                    all_steps_stacked_per_chunk, chunks, rejected_per_chunk
                )
            ]
            loop_qsl_per_chunk = []
            loop_reqdist_per_chunk = []
            for s, c in zip(all_steps_stacked_per_chunk, chunks):
                if s is not None:
                    loop_qsl_per_chunk.append(None)
                    loop_reqdist_per_chunk.append(None)
                else:
                    qsl, reqdist = self._loop_qsl_and_reqdist(c)
                    loop_qsl_per_chunk.append(qsl)
                    loop_reqdist_per_chunk.append(reqdist)

            def run_draft_step(ci: int, step: int) -> None:
                """One separate draft step for chunk `ci`: a draft forward
                and an lm-head + argmax, each its own dispatch."""
                chunk = chunks[ci]
                pos = loop_positions[ci]
                assert pos is not None
                if self.advance_draft_positions:
                    pos = pos + 1
                    loop_positions[ci] = pos
                # Prev step's [p] tokens feed directly — already bucketed.
                loop_input_ids = draft_tokens_per_chunk[ci][-1]
                last_hidden, hidden = self._forward_draft(
                    chunk=chunk,
                    input_ids=loop_input_ids,
                    positions=pos,
                    target_hidden_states=loop_hidden[ci],
                    step_idx=step,
                    seq_lens_delta=(step if self.advance_draft_positions else 0),
                    num_rejected_np=rejected_np_per_chunk[ci],
                    num_tokens_padded=padded_nr_per_chunk[ci],
                    num_rejected_dev=rejected_dev_per_chunk[ci],
                    loop_query_start_loc=loop_qsl_per_chunk[ci],
                    loop_request_distribution=loop_reqdist_per_chunk[ci],
                )
                with set_model_tag("eagle_head"):
                    draft_tokens_per_chunk[ci].append(
                        self._draft_propose_token(last_hidden)
                    )
                loop_hidden[ci] = hidden

            if self._draft_asm is not None and self._draft_asm.loop(
                chunks,
                draft_tokens_per_chunk,
                loop_hidden,
                loop_qsl_per_chunk,
                loop_reqdist_per_chunk,
            ):
                pass
            elif self._mtp_fused_loop is not None and not runner._dp_lockstep_enabled():
                # Fused: each chunk's steps 1..K-1 in one dispatch. Chunk-major
                # is fine here: the separate path is step-major only for
                # IndexShare's shared top-k buffer, which the fused program
                # never runs with.
                for ci, chunk in enumerate(chunks):
                    if all_steps_stacked_per_chunk[ci] is not None:
                        continue
                    fused = self._run_mtp_fused_loop(
                        chunk=chunk,
                        input_ids=draft_tokens_per_chunk[ci][-1],
                        positions=loop_positions[ci],
                        hidden_states=loop_hidden[ci],
                        num_rejected_np=rejected_np_per_chunk[ci],
                        num_rejected_dev=rejected_dev_per_chunk[ci],
                        loop_query_start_loc=loop_qsl_per_chunk[ci],
                        loop_request_distribution=loop_reqdist_per_chunk[ci],
                    )
                    if fused is not None:
                        draft_tokens_per_chunk[ci].extend(fused)
                        continue
                    # This chunk's metadata doesn't fit the program.
                    for step in range(1, K):
                        run_draft_step(ci, step)
            else:
                # Separate: one draft forward and one lm-head per step.
                for step in range(1, K):
                    for ci in range(len(chunks)):
                        if all_steps_stacked_per_chunk[ci] is not None:
                            continue
                        if self._share_mtp_indices:
                            # The loop is step-major, so chunks interleave and
                            # each one finds the buffer holding its
                            # predecessor's rows, or an EP-DP padding chunk's
                            # first-pass rows. Restore unconditionally: one
                            # rule, no dependence on the chunk count. With a
                            # single chunk this is a self-copy of a few
                            # hundred KiB.
                            self._mtp_restore_topk(saved_topk_per_chunk[ci])
                        run_draft_step(ci, step)
                    pad_dp_draft_step(step)

        # VLLM_TPU_CANDIDATE_VERIFY_SEED: a seed the step's propose did not
        # take must not pin its chunk's buffers past the step.
        self._verify_seeds.clear()
        if (
            self._draft_asm is not None
            and (
                folded := self._draft_asm.result(
                    chunks,
                    draft_tokens_per_chunk,
                    positions_carry_per_chunk,
                    return_device,
                )
            )
            is not None
        ):
            return folded
        # Assemble [total_num_reqs, K]. Each chunk's tokens are padded to p; slice
        # to the real num_reqs at the end. Sync slices on the host (the [p, K] D2H
        # is constant-shape, so no recompile); async keeps the device slice
        # (matches prior behaviour for the substitution source).
        per_chunk_stacked = [
            stacked if stacked is not None else torch.stack(toks, dim=1)
            for stacked, toks in zip(
                all_steps_stacked_per_chunk, draft_tokens_per_chunk
            )
        ]
        if return_device:
            return torch.cat(
                [s[: c.num_reqs] for s, c in zip(per_chunk_stacked, chunks)], dim=0
            )
        result = []
        for s, c in zip(per_chunk_stacked, chunks):
            result.extend(s.cpu().tolist()[: c.num_reqs])
        return result

    def _prepare_draft_inputs(
        self,
        chunk: DraftChunkInputs,
        sampled_token_ids: list[list[int]] | None,
        discard_sampled_tokens_req_indices: list[int],
        num_rejected_tokens_np: np.ndarray | None,
        scheduler_output,
        next_tokens_device: torch.Tensor | None = None,
        device_seed: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, np.ndarray | torch.Tensor]:
        """Build draft first-pass inputs for one chunk.

        All token/request indices are chunk-local; the batch-level inputs
        (sampled_token_ids, num_rejected_tokens_np, discard indices) are
        sliced/offset by chunk.start_index.

        Args:
            next_tokens_device: async path only — the chunk's on-device
                rejection-sampler output ``[>=num_reqs, K+1]`` (accepted prefix +
                bonus, padded with INVALID_TOKEN_ID). When given, each request's
                seed token is gathered from it on-device instead of from the
                host ``sampled_token_ids`` list (which the async path lacks).
            device_seed: prefill / non-spec async bootstrap only —
                ``[total_reqs]`` device tensor of the just-sampled tokens
                (sliced ``[start:start+num_reqs]`` per chunk).

        Returns:
            input_ids: [padded_chunk_tokens] shifted + bonus-patched
            positions: [padded_chunk_tokens] chunk positions
            last_token_indices: [p] padded to the chunk's loop bucket; the
                first num_reqs entries hold the end of each request's accepted
                prefix, the padded tail holds filler indices (sliced off in
                propose()).
            num_rejected_np: [num_reqs] clamped per-request rejection count
        """
        runner = self.runner
        num_reqs = chunk.num_reqs
        start = chunk.start_index

        query_start_loc_np = chunk.query_start_loc_np[: num_reqs + 1]
        orig_num_tokens_per_req = query_start_loc_np[1:] - query_start_loc_np[:-1]

        # Per-request rejection count (chunk's slice of the batch array).
        if num_rejected_tokens_np is None:
            num_rejected_np = np.zeros(num_reqs, dtype=np.int32)
        else:
            num_rejected_np = num_rejected_tokens_np[start : start + num_reqs].astype(
                np.int32, copy=False
            )
            # Clamp to orig-1, not orig: a request always retains at least the
            # bonus token, so at most orig-1 drafts can be rejected. Clamping to
            # orig would let last_token_indices fall to qsl[i]-1 (=-1 for the
            # first request, wrapping to the last padded row).
            num_rejected_np = np.minimum(num_rejected_np, orig_num_tokens_per_req - 1)

        # Eagle3 input shift (mirrors vLLM eagle's set_inputs_first_pass), then
        # patch each request's last accepted slot with next_token below.
        # E.g. [a1, b1, b2, c1, c2, c3] -> [b1, b2, c1, c2, c3, c3]
        # The shift bleeds the next request's first token into the previous
        # request's last slot — those slots are exactly last_token_indices,
        # overwritten immediately below.
        # The eagle3 input shift + seed scatter are folded into the compiled
        # _draft_seed_input_ids helper applied at the scatter sites below (a raw
        # clone/shift here would be a per-context eager program).

        # Last-token index per request = end of the accepted prefix (where
        # the bonus token actually lives), not the original last verify slot.
        last_token_indices_np = (
            query_start_loc_np[1 : num_reqs + 1].astype(np.int64)
            - 1
            - num_rejected_np.astype(np.int64)
        )
        # The async (next_tokens_device) path recomputes last_token_indices
        # fully on-device below, only the sync / device_seed paths consume this H2D.
        if next_tokens_device is None:
            last_token_indices = torch.from_numpy(last_token_indices_np).to(
                runner.device
            )

        discard_set = set(discard_sampled_tokens_req_indices)
        req_ids = runner.input_batch.req_ids[start : start + num_reqs]
        if next_tokens_device is not None:
            # Async path: derive the seed token, the seed *position*
            # (last_token_indices) and the rejected count from the on-device
            # rejection-sampler output instead of the host num_rejected /
            # sampled_token_ids — avoiding a D2H on the critical path.
            # Every tensor keeps the sampler's padded request width, so the
            # fused programs are keyed on the request-padding bucket and not
            # on num_reqs; the rows past num_reqs are masked below.
            width = next_tokens_device.shape[0]
            nt = next_tokens_device
            # Partial-prefill (discard) requests have no sampled token; seed
            # them from the host request state (same value as the sync path).
            overrides: dict[int, int] = {}
            for i in range(num_reqs):
                if start + i in discard_set:
                    req_state = runner.requests[req_ids[i]]
                    seq_len = (
                        req_state.num_computed_tokens
                        + scheduler_output.num_scheduled_tokens[req_ids[i]]
                    )
                    overrides[i] = req_state.get_token_id(seq_len)
            # num_draft is read on-device from the chunk's draft_lengths
            # snapshot; draft_lengths is None for a chunk with no spec metadata.
            if chunk.draft_lengths is not None:
                num_draft = chunk.draft_lengths
            else:
                num_draft_np = np.zeros(width, dtype=np.int64)
                num_draft_np[:num_reqs] = [
                    len(scheduler_output.scheduled_spec_decode_tokens.get(rid, ()))
                    for rid in req_ids
                ]
                num_draft = torch.from_numpy(num_draft_np).to(runner.device)
            ov_i = sorted(overrides)
            if (
                self._draft_asm is not None
                and (
                    asm_seed := self._draft_asm.seed(
                        chunk, nt, num_draft, num_reqs, ov_i
                    )
                )
                is not None
            ):
                return asm_seed
            # qsl_end already lives on-device in the chunk's attn context (the
            # same tensor _build_draft_attn_metadata reads at step_idx=0); it is
            # sized by the chunk's request cap, which can sit below the
            # request-padding bucket. Inputs go in unsliced: slicing inside the
            # compiled program keeps the views from materializing as their own
            # eager programs.
            query_start_loc = chunk.attn_ctx.query_start_loc
            # VLLM_TPU_FUSED_DRAFT_SEED_PARTIAL: the partial-prefill seeds
            # enter the fused program as an override vector, so a mixed step
            # keeps it. Always passed while the flag is on (all -1 without a
            # partial prefill): one program variant per warmed key.
            seed_override = None
            if (
                envs.VLLM_TPU_FUSED_ASYNC_DRAFT_SEED
                and envs.VLLM_TPU_FUSED_DRAFT_SEED_PARTIAL
            ):
                seed_override = self._seed_override(overrides, width)
            vfy_seed_ready = (
                not ov_i
                and seed_override is None
                and nt.device.type == "tpu"
                and self.runner.__dict__.get("_vfy_seed") is not None
            )
            if vfy_seed_ready or _use_fused_async_draft_seed(
                nt, overrides if seed_override is None else {}
            ):
                # Seed, input shift/scatter and gather pad in one program.
                num_rows = self._seed_extras_rows(chunk)
                verified = self._verify_seeds.get(id(chunk))
                if verified is not None and verified[0] is chunk and verified[1] is nt:
                    # VLLM_TPU_CANDIDATE_VERIFY_SEED: the verify program ran
                    # this program on `nt` with the same arguments.
                    del self._verify_seeds[id(chunk)]
                    seed_out = verified[2]
                elif vfy_seed_ready:
                    seed_out = self._vfy_seed_or_run(
                        nt,
                        self._vfy_seed_args(
                            num_draft, query_start_loc, num_reqs, chunk.input_ids
                        ),
                    )
                else:
                    seed_out = _async_seed_inputs_compiled(
                        nt, *self._fused_seed_args(chunk, num_draft, seed_override)
                    )
                draft_input_ids, gather_indices, num_rejected_out = seed_out[:3]
                if num_rows and len(seed_out) >= 5:
                    self._seed_extras[id(chunk)] = (seed_out[3], seed_out[4])
                if self._seed_checks_done < 0:
                    self._check_seed_fused(
                        nt,
                        num_draft,
                        chunk,
                        num_reqs,
                        draft_input_ids,
                        gather_indices,
                        num_rejected_out,
                        self._seed_extras.get(id(chunk)),
                    )
                draft_input_ids, gather_indices = (
                    chunk.sequence_layout_plan.localize_token_tensor_and_gather_indices(
                        draft_input_ids,
                        gather_indices,
                        num_valid_gathers=num_reqs,
                    )
                )
                return (
                    draft_input_ids,
                    chunk.position_ids,
                    gather_indices,
                    num_rejected_out,
                )
            last_token_indices, next_token_ids, num_rejected_out = (
                _async_draft_seed_eager(
                    nt, num_draft, query_start_loc, num_reqs, overrides
                )
            )
        elif device_seed is not None:
            # On-device prefill bootstrap: seed from the device sampled tokens
            # (no D2H). num_rejected stays 0 (num_rejected_tokens_np is None ->
            # num_rejected_np is zeros) and last_token_indices = qsl_end-1 (set
            # above) is the last prompt position -- the correct prefill seed.
            num_rejected_out = num_rejected_np
            next_token_ids = device_seed[start : start + num_reqs].to(torch.int32)
            # Partial-prefill (discard) reqs: override seed from host req_state.
            ov_i = [i for i in range(num_reqs) if (start + i) in discard_set]
            if ov_i:
                next_token_ids = next_token_ids.clone()
                ov_v = [
                    runner.requests[req_ids[i]].get_token_id(
                        runner.requests[req_ids[i]].num_computed_tokens
                        + scheduler_output.num_scheduled_tokens[req_ids[i]]
                    )
                    for i in ov_i
                ]
                next_token_ids[
                    torch.tensor(ov_i, dtype=torch.long, device=runner.device)
                ] = torch.tensor(ov_v, dtype=next_token_ids.dtype, device=runner.device)
        else:
            assert sampled_token_ids is not None
            num_rejected_out = num_rejected_np
            next_token_ids_np = np.zeros(num_reqs, dtype=np.int32)
            for i in range(num_reqs):
                batch_i = start + i  # batch-level request index
                if batch_i in discard_set:
                    req_id = req_ids[i]
                    req_state = runner.requests[req_id]
                    seq_len = (
                        req_state.num_computed_tokens
                        + scheduler_output.num_scheduled_tokens[req_id]
                    )
                    next_token_ids_np[i] = req_state.get_token_id(seq_len)
                else:
                    ids = (
                        sampled_token_ids[batch_i]
                        if batch_i < len(sampled_token_ids)
                        else []
                    )
                    next_token_ids_np[i] = ids[-1] if ids else 0
            next_token_ids = torch.from_numpy(next_token_ids_np).to(runner.device)
        # Bucket the seed scatter + the returned gather index to the chunk's loop
        # bucket p so neither recompiles as num_reqs shrinks (the dominant draft
        # propose recompile). Pad by repeating the last real entry: the padded
        # rows re-write request (num_reqs-1)'s seed to its own slot (idempotent),
        # so draft_input_ids stays correct, and the padded gather tail re-reads a
        # real row that propose() slices off.
        p = self._loop_bucket(num_reqs)
        if next_tokens_device is None and device_seed is None:
            # Pure sync: build the padded index + values on the host (free H2D,
            # no recompile), then scatter at the constant [p] shape.
            lti_p_np = np.full(p, last_token_indices_np[-1], dtype=np.int64)
            lti_p_np[:num_reqs] = last_token_indices_np
            ntids_p_np = np.full(
                # pyrefly: ignore[unbound-name]
                p,
                # pyrefly: ignore[unbound-name]
                next_token_ids_np[-1],
                dtype=next_token_ids_np.dtype,
            )
            ntids_p_np[:num_reqs] = next_token_ids_np
            last_token_indices = torch.from_numpy(lti_p_np).to(runner.device)
            next_token_ids = torch.from_numpy(ntids_p_np).to(runner.device)
            draft_input_ids = self._draft_seed_input_ids(
                chunk.input_ids, last_token_indices, next_token_ids
            )
            gather_indices = last_token_indices
        else:
            # Async: the seed scatter runs at the sampler's padded request
            # width (bucket-shaped, see above). Bootstrap: pad to the loop
            # bucket p so the scatter hits a precompiled (T, p) key.
            if (
                envs.VLLM_TPU_DRAFT_SEED_BOOTSTRAP_PAD
                and next_tokens_device is None
                and 0 < num_reqs < p <= chunk.input_ids.shape[0]
            ):
                # Bootstrap at the loop bucket p instead, so the scatter hits a
                # precompiled (T, p) key (a real [num_reqs] width compiles mid-
                # serve). The pad repeats the last real (index, token) pair, so
                # the duplicate writes are value-identical.
                lti_p_np = np.full(p, last_token_indices_np[-1], dtype=np.int64)
                lti_p_np[:num_reqs] = last_token_indices_np
                last_token_indices = torch.from_numpy(lti_p_np).to(runner.device)
                next_token_ids = next_token_ids.index_select(
                    0,
                    self._device_constant(
                        ("seed_pad", num_reqs, p),
                        lambda: torch.arange(p).clamp(max=num_reqs - 1),
                    ),
                )
            draft_input_ids = self._draft_seed_input_ids(
                # pyrefly: ignore[unbound-name]
                chunk.input_ids,
                # pyrefly: ignore[unbound-name]
                last_token_indices,
                next_token_ids,
            )
            if next_tokens_device is not None:
                gather_indices = _maybe_pad_dim0(last_token_indices[:p], p)
            else:
                padded_lti_np = np.zeros(p, dtype=np.int64)
                padded_lti_np[:num_reqs] = last_token_indices_np
                gather_indices = torch.from_numpy(padded_lti_np).to(runner.device)

        draft_input_ids, gather_indices = (
            chunk.sequence_layout_plan.localize_token_tensor_and_gather_indices(
                draft_input_ids,
                gather_indices,
                num_valid_gathers=num_reqs,
            )
        )

        return (draft_input_ids, chunk.position_ids, gather_indices, num_rejected_out)

    def _fused_seed_args(
        self,
        chunk: DraftChunkInputs,
        num_draft: torch.Tensor,
        seed_override: torch.Tensor | None,
    ) -> tuple:
        """The fused async seed program's arguments after `next_tokens`."""
        num_reqs = chunk.num_reqs
        return (
            num_draft,
            chunk.attn_ctx.query_start_loc,
            self._device_constant(
                ("num_reqs", num_reqs),
                lambda: torch.tensor(num_reqs, dtype=torch.int64),
            ),
            chunk.input_ids,
            self._loop_bucket(num_reqs),
            self._seed_extras_rows(chunk),
            seed_override,
        )

    def verify_seed_args(
        self,
        chunk: DraftChunkInputs,
        width: int,
        discard_sampled_tokens_req_indices: list[int],
        scheduler_output,
    ) -> tuple | None:
        """VLLM_TPU_CANDIDATE_VERIFY_SEED: the fused async seed program's
        arguments after `next_tokens` (a `[width, K+1]` verify output) for
        this chunk, the ones `_prepare_draft_inputs` would pass, or None when
        the chunk takes another seed path. The verify program runs the seed
        on its output and hands the result over with `stash_verify_seed`."""
        if (
            chunk.draft_lengths is None
            or not envs.VLLM_TPU_FUSED_ASYNC_DRAFT_SEED
            or not envs.VLLM_TPU_DRAFT_SEED_FUSED
        ):
            return None
        runner = self.runner
        num_reqs, start = chunk.num_reqs, chunk.start_index
        discard_set = set(discard_sampled_tokens_req_indices)
        req_ids = runner.input_batch.req_ids[start : start + num_reqs]
        overrides: dict[int, int] = {}
        for i in range(num_reqs):
            if start + i in discard_set:
                req_state = runner.requests[req_ids[i]]
                seq_len = (
                    req_state.num_computed_tokens
                    + scheduler_output.num_scheduled_tokens[req_ids[i]]
                )
                overrides[i] = req_state.get_token_id(seq_len)
        seed_override = None
        if envs.VLLM_TPU_FUSED_DRAFT_SEED_PARTIAL:
            seed_override = self._seed_override(overrides, width)
        elif overrides:
            return None
        return self._fused_seed_args(chunk, chunk.draft_lengths, seed_override)

    def stash_verify_seed(
        self, chunk: DraftChunkInputs, next_tokens: torch.Tensor, seed_out: tuple
    ) -> None:
        """Hand `_prepare_draft_inputs` the seed the verify program computed
        for `chunk` from `next_tokens` (VLLM_TPU_CANDIDATE_VERIFY_SEED).
        Entries of earlier steps' chunks are dropped here."""
        current = self.draft_chunks or ()
        self._verify_seeds = {
            key: entry
            for key, entry in self._verify_seeds.items()
            if any(entry[0] is c for c in current)
        }
        self._verify_seeds[id(chunk)] = (chunk, next_tokens, seed_out)

    def async_seed_warm_args(self, num_tokens: int, width: int) -> list[tuple]:
        """The seed arguments `verify_seed_args` can produce for a verify
        chunk of `num_tokens` tokens at request bucket `width`, for the
        verify warmup (the keys `_precompile_async_seed_inputs` warms)."""
        runner = self.runner
        pcp = self.vllm_config.parallel_config.prefill_context_parallel_size > 1
        out = []
        for p, q in self._async_seed_warm_keys(num_tokens, width):
            rows = (
                (q - 1,) if self._draft_rows and envs.VLLM_TPU_DRAFT_SEED_EXTRAS else ()
            )
            # A chunk with a non-default sequence layout takes no extras.
            rows += (0,) if (pcp or not rows) else ()
            for num_rows in rows:
                out.append(
                    (
                        torch.zeros(width, dtype=torch.int32).to(runner.device),
                        torch.zeros(q, dtype=torch.int32).to(runner.device),
                        torch.tensor(1, dtype=torch.int64).to(runner.device),
                        torch.zeros(num_tokens, dtype=torch.int32).to(runner.device),
                        p,
                        num_rows,
                        torch.full((width,), -1, dtype=torch.int32).to(runner.device)
                        if envs.VLLM_TPU_FUSED_DRAFT_SEED_PARTIAL
                        else None,
                    )
                )
        return out

    def _async_seed_warm_keys(self, T: int, width: int) -> list[tuple[int, int]]:
        """(loop bucket p, query-start width) pairs the fused async seed
        reaches at token bucket `T` and request bucket `width`."""
        import bisect

        from vllm_torchtpu.runner.tpu_runner import _get_padded_token_len

        runner = self.runner
        reqs = sorted(runner.num_reqs_paddings)
        qsl_widths = {
            w + 1
            for w in (runner.num_reqs_max_model_len, runner.num_reqs_most_model_len)
            if w
        }
        prev = reqs[bisect.bisect_left(reqs, width) - 1] if width != reqs[0] else 0
        ps = {
            _get_padded_token_len(runner.num_tokens_paddings, n)
            for n in range(prev + 1, width + 1)
        }
        return [
            (p, q) for p in sorted(x for x in ps if x <= T) for q in sorted(qsl_widths)
        ]

    def _seed_override(self, overrides: dict[int, int], width: int) -> torch.Tensor:
        """`[width]` int32 seed override of the fused async seed
        (VLLM_TPU_FUSED_DRAFT_SEED_PARTIAL): each partial-prefill request's
        next prompt token, the value the eager path scatters, and -1 for every
        other row. Without a partial prefill it is a cached all -1 constant."""
        if not overrides:
            return self._device_constant(
                ("seed_override_none", width),
                lambda: torch.full((width,), -1, dtype=torch.int32),
            )
        ov_np = np.full(width, -1, dtype=np.int32)
        for i, token in overrides.items():
            # -1 is the no-override marker; a prompt token is never negative.
            assert int(token) >= 0, (i, token)
            ov_np[i] = int(token)
        return torch.from_numpy(ov_np).to(self.runner.device)

    def _check_seed_fused(
        self,
        nt: torch.Tensor,
        num_draft: torch.Tensor,
        chunk: DraftChunkInputs,
        num_reqs: int,
        draft_input_ids: torch.Tensor,
        gather_indices: torch.Tensor,
        num_rejected: torch.Tensor,
        extras: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> None:
        """VLLM_TPU_VERIFY_FUSED_CHECK for the fused draft seed: rerun the
        separate seed, scatter and pad on the same inputs and count mismatching
        entries on device (first VLLM_TPU_VERIFY_FUSED_CHECK_FAULT checks
        perturbed, as a positive control)."""
        n_dev = self._device_constant(
            ("num_reqs", num_reqs), lambda: torch.tensor(num_reqs, dtype=torch.int64)
        )
        lti, nti, nrej = _async_draft_seed_compiled(
            nt, num_draft, chunk.attn_ctx.query_start_loc, n_dev
        )
        ref_ids = self._draft_seed_input_ids(chunk.input_ids, lti, nti)
        p = self._loop_bucket(num_reqs)
        ref_g = _maybe_pad_dim0(lti[:p], p)
        faulted = self._seed_checks_done < 0
        cmp_ids = draft_input_ids
        if faulted:
            cmp_ids = draft_input_ids.clone()
            cmp_ids[0] = cmp_ids[0] + 1
        mism = (
            (cmp_ids != ref_ids).sum()
            + (gather_indices != ref_g).sum()
            + (num_rejected != nrej).sum()
        ).to(torch.int64)
        if extras is not None:
            num_rows = self._draft_rows_len(chunk)
            ref_rows = self._padded_draft_rows(ref_g, num_rows)
            ref_rej = _maybe_pad_dim0(nrej[:num_rows], num_rows)
            mism = mism + (
                (extras[0] != ref_rows).sum() + (extras[1] != ref_rej).sum()
            ).to(torch.int64)
        delta = torch.stack(
            [
                mism * (0 if faulted else 1),
                (mism > 0).to(torch.int64) * (1 if faulted else 0),
            ]
        )
        self._seed_mismatches = (
            delta if self._seed_mismatches is None else self._seed_mismatches + delta
        )
        self._seed_checks_done += 1
        if self._seed_checks_done % 500 == 0 or self._seed_checks_done == 0:
            clean, caught = self._seed_mismatches.tolist()
            logger.info(
                "DRAFT_SEED_FUSED_CHECK checks=%d clean_mismatched=%d "
                "faulted_checks=%d faulted_caught=%d",
                self._seed_checks_done,
                clean,
                min(self._seed_checks_done, 0),
                caught,
            )

    def _check_carry_fused(
        self,
        positions: torch.Tensor,
        indices: torch.Tensor,
        last_hidden: torch.Tensor,
        positions_carry: torch.Tensor,
        token0: torch.Tensor,
    ) -> None:
        """VLLM_TPU_VERIFY_FUSED_CHECK for the fused carry + first token:
        rerun the separate programs and count mismatches on device (first
        VLLM_TPU_VERIFY_FUSED_CHECK_FAULT checks perturbed as a positive
        control)."""
        ref_pos = self._draft_gather_positions(positions, indices)
        with set_model_tag("eagle_head"):
            ref_tok = self._draft_propose_token(last_hidden)
        faulted = self._carry_checks_done < 0
        cmp_tok = token0
        if faulted:
            cmp_tok = token0.clone()
            cmp_tok[0] = cmp_tok[0] + 1
        mism = ((positions_carry != ref_pos).sum() + (cmp_tok != ref_tok).sum()).to(
            torch.int64
        )
        delta = torch.stack(
            [
                mism * (0 if faulted else 1),
                (mism > 0).to(torch.int64) * (1 if faulted else 0),
            ]
        )
        self._carry_mismatches = (
            delta if self._carry_mismatches is None else self._carry_mismatches + delta
        )
        self._carry_checks_done += 1
        if self._carry_checks_done % 500 == 0 or self._carry_checks_done == 0:
            clean, caught = self._carry_mismatches.tolist()
            logger.info(
                "DRAFT_CARRY_FUSED_CHECK checks=%d clean_mismatched=%d "
                "faulted_checks=%d faulted_caught=%d",
                self._carry_checks_done,
                clean,
                min(self._carry_checks_done, 0),
                caught,
            )

    def _target_draft_attn_metadata(
        self, chunk: DraftChunkInputs
    ) -> dict[str, AttentionMetadata] | None:
        """The draft layers' entries of the target forward's own metadata.

        The target's walk in `_prepare_inputs` builds every KV cache group,
        the draft layers' included, from the chunk's builder context. A step-0
        rebuild would construct that same context and walk every group again
        (one block-table upload plus, on the unified pool, every mamba group's
        state-index gathers) only to keep the draft layers' entries. So these
        entries are the step-0 metadata, and a loop step differs from them
        only in seq_lens, query_start_loc and request_distribution: block
        tables cannot change mid-propose, and draft layers are attention
        layers, so no mamba field applies.

        None when the chunk carries no target metadata (EP-DP dummy chunks,
        standalone callers) or it does not cover every draft layer; the caller
        then rebuilds. Also None for a KV-sharing draft (Gemma-4 MTP): it runs
        inside the target's cache group and gets the group's full dict from
        the rebuild, not just the draft layers' entries.
        """
        if self._draft_kv_shared:
            return None
        target_md = getattr(chunk, "attn_metadata", None)
        if not target_md or chunk.attn_ctx.position_ids_override is not None:
            return None
        names = self._draft_attn_layer_names
        assert names is not None, (
            "draft attn layer names were not captured during load_model"
        )
        result = {name: md for name, md in target_md.items() if name in names}
        if len(result) != len(names) or not all(
            isinstance(md, AttentionMetadata) for md in result.values()
        ):
            return None
        return result

    def _loop_step_attn_inputs(
        self,
        chunk: DraftChunkInputs,
        seq_lens_delta: int,
        num_rejected_np: np.ndarray | None,
        num_rejected_dev: torch.Tensor | None,
        loop_query_start_loc: torch.Tensor | None,
        loop_request_distribution: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """seq_lens, query_start_loc and request_distribution of a loop step
        (one query per request), padded to the chunk's kernel_num_reqs."""
        runner = self.runner
        num_reqs = chunk.num_reqs
        kernel_num_reqs = (
            runner.num_reqs_max_model_len
            if chunk.attn_ctx.use_max_model_len
            else runner.num_reqs_most_model_len
        )
        assert kernel_num_reqs is not None
        # query_start_loc / request_distribution depend only on num_reqs;
        # the loop hoists them across steps. Fall back to building them here
        # when not supplied (keeps this helper usable standalone).
        if loop_query_start_loc is not None:
            query_start_loc = loop_query_start_loc
        else:
            qsl_np = np.arange(kernel_num_reqs + 1, dtype=np.int32)
            qsl_np = np.minimum(qsl_np, num_reqs)
            query_start_loc = torch.from_numpy(qsl_np).to(runner.device)
        # Full-length ops on the padded [kernel_num_reqs] seq_lens: the tail
        # [num_reqs:] gets the same delta / a zero subtraction but is ignored
        # by the kernel (query_start_loc caps queries at num_reqs), so this
        # stays correct while avoiding a per-num_reqs slice-assign that
        # recompiles as the batch shrinks. (`+` returns a fresh tensor, so
        # chunk.attn_ctx.seq_lens is not mutated — no .clone() needed.)
        seq_lens = chunk.attn_ctx.seq_lens + seq_lens_delta
        # ALWAYS subtract a (possibly all-zero) num_rejected so this metadata
        # program is ONE shape — the variant WITH a num_rejected operand —
        # regardless of whether this step actually had rejections. The spec
        # warmup's synthetic request is all-accept (dummy logits ->
        # draft==target -> zero rejections), so it only ever exercised the
        # add-only branch; the sub-with-num_rejected variant then recompiled
        # cold on the first real serving rejection (the residual tt_jit_sub at
        # the first reject step). Subtracting zeros is value-identical to the
        # add-only path, and building num_rejected via from_numpy().to(device)
        # keeps it a runtime PARAMETER (matching the real-rejection program),
        # not a folded constant. num_rejected_dev (async) is already
        # pre-padded; the tail [num_reqs:] is zeros and ignored by the kernel
        # (query_start_loc caps queries at num_reqs).
        if num_rejected_dev is None:
            padded_rej = np.zeros(kernel_num_reqs, dtype=np.int32)
            if num_rejected_np is not None:
                padded_rej[:num_reqs] = num_rejected_np
            num_rejected_dev = torch.from_numpy(padded_rej).to(runner.device)
        seq_lens = seq_lens - num_rejected_dev
        # Pure decode distribution; matches precompile loop-step shape.
        if loop_request_distribution is not None:
            request_distribution = loop_request_distribution
        else:
            request_distribution = torch.tensor(
                [num_reqs, num_reqs, num_reqs],
                dtype=torch.int32,
                device=runner.device,
            )
        return seq_lens, query_start_loc, request_distribution

    def _build_draft_attn_metadata(
        self,
        chunk: DraftChunkInputs,
        step_idx: int,
        seq_lens_delta: int,
        num_rejected_np: np.ndarray | None,
        num_tokens_padded: int | None = None,
        num_rejected_dev: torch.Tensor | None = None,
        loop_query_start_loc: torch.Tensor | None = None,
        loop_request_distribution: torch.Tensor | None = None,
    ) -> dict:
        """Build draft attention metadata for one chunk.

        Uses the chunk's captured ctx (chunk-local seq_lens /
        query_start_loc / request_distribution and the chunk's start_index
        for block-table slicing. num_rejected_np is already the chunk's slice.
        """
        runner = self.runner
        num_reqs = chunk.num_reqs
        chunk_ctx = chunk.attn_ctx

        # Loop steps >= 2 reuse the chunk's previous loop step: qsl and
        # request_distribution are hoisted, block tables can't change
        # mid-propose and shapes are fixed, so only seq_lens differs. Both
        # paths below cache a step only where that holds.
        if step_idx >= 2:
            cached = self._draft_md_cache.get(id(chunk))
            if cached is not None:
                md_dict, prev_seq_lens, prev_delta = cached
                # base + prev_delta - rejected, moved by the delta's change, is
                # base + seq_lens_delta - rejected: value-identical to building
                # it. The change is +1 for a draft that appends a token per
                # step and 0 for one that re-reads the target's prefix.
                if seq_lens_delta == prev_delta:
                    return md_dict
                new_seq_lens = prev_seq_lens + (seq_lens_delta - prev_delta)
                replaced: dict[int, object] = {}
                new_md = {}
                for lname, md in md_dict.items():
                    if id(md) not in replaced:
                        replaced[id(md)] = dataclasses.replace(
                            md, seq_lens=new_seq_lens
                        )
                    new_md[lname] = replaced[id(md)]
                self._draft_md_cache[id(chunk)] = (
                    new_md,
                    new_seq_lens,
                    seq_lens_delta,
                )
                return new_md

        target_md = self._target_draft_attn_metadata(chunk)
        if target_md is not None:
            if step_idx == 0:
                return target_md
            seq_lens, query_start_loc, request_distribution = (
                self._loop_step_attn_inputs(
                    chunk,
                    seq_lens_delta=seq_lens_delta,
                    num_rejected_np=num_rejected_np,
                    num_rejected_dev=num_rejected_dev,
                    loop_query_start_loc=loop_query_start_loc,
                    loop_request_distribution=loop_request_distribution,
                )
            )
            replaced_target: dict[int, AttentionMetadata] = {}
            result = {}
            for name, md in target_md.items():
                if id(md) not in replaced_target:
                    # AttentionMetadata annotates these fields with the
                    # kernels' jax.Array; the runner fills them with torch
                    # tensors, as every builder of it does.
                    replaced_target[id(md)] = dataclasses.replace(
                        md,
                        # pyrefly: ignore[bad-argument-type]
                        seq_lens=seq_lens,
                        # pyrefly: ignore[bad-argument-type]
                        query_start_loc=query_start_loc,
                        # pyrefly: ignore[bad-argument-type]
                        request_distribution=request_distribution,
                    )
                result[name] = replaced_target[id(md)]
            self._draft_md_cache[id(chunk)] = (result, seq_lens, seq_lens_delta)
            return result

        # The rebuilt metadata is cached for the loop steps after it, except
        # on hybrid models and EP-DP dummy chunks (fixed positions).
        cacheable = (
            step_idx >= 1
            and not runner._has_mamba_state
            and not runner._unified_kv_layout
            and chunk_ctx.position_ids_override is None
        )

        use_max_model_len = chunk_ctx.use_max_model_len
        kernel_num_reqs = (
            runner.num_reqs_max_model_len
            if use_max_model_len
            else runner.num_reqs_most_model_len
        )
        assert kernel_num_reqs is not None

        if step_idx == 0:
            seq_lens = chunk_ctx.seq_lens
            query_start_loc = chunk_ctx.query_start_loc
            request_distribution = chunk_ctx.request_distribution
            num_tokens = int(chunk.query_start_loc_np[num_reqs])
            # Placeholder: _build_attention_metadata requires max_query_len but
            # the TPU backend never reads it. Any value is correct here.
            max_query_len = 1
        else:
            num_tokens = num_reqs
            seq_lens, query_start_loc, request_distribution = (
                self._loop_step_attn_inputs(
                    chunk,
                    seq_lens_delta=seq_lens_delta,
                    num_rejected_np=num_rejected_np,
                    num_rejected_dev=num_rejected_dev,
                    loop_query_start_loc=loop_query_start_loc,
                    loop_request_distribution=loop_request_distribution,
                )
            )
            max_query_len = 1

        effective_num_tokens = num_tokens_padded if num_tokens_padded else num_tokens

        mamba_state_indices = (
            runner._build_mamba_state_indices(
                chunk.start_index, num_reqs, kernel_num_reqs
            )
            if runner._has_mamba_state
            else None
        )
        saved_ctx = runner._attn_metadata_builder_ctx
        runner._attn_metadata_builder_ctx = AttentionMetadataBuilderContext(
            num_reqs=num_reqs,
            start_index=chunk.start_index,
            use_max_model_len=use_max_model_len,
            seq_lens=seq_lens,
            query_start_loc=query_start_loc,
            request_distribution=request_distribution,
            mamba_state_indices=mamba_state_indices,
            # None for real chunks; the EP-DP dummy-run pairing sets fixed
            # positions so the block-table build uses the zeroed-table branch
            # instead of slicing the real (idle-rank) block table.
            position_ids_override=chunk.attn_ctx.position_ids_override,
            sequence_layout_descriptor=(chunk.attn_ctx.sequence_layout_descriptor),
        )
        try:
            slot_mappings = runner.empty_slot_mappings
            per_layer_attn_metadata, _ = runner._build_attention_metadata(
                num_tokens=effective_num_tokens,
                num_reqs=kernel_num_reqs,
                max_query_len=max_query_len,
                num_tokens_padded=effective_num_tokens,
                num_reqs_padded=kernel_num_reqs,
                slot_mappings=slot_mappings,
            )
        finally:
            runner._attn_metadata_builder_ctx = saved_ctx

        assert self._draft_attn_layer_names is not None, (
            "draft attn layer names were not captured during load_model"
        )

        # Draft layers sharing the target's KV cache were added to the target's
        # KV cache group by `add_kv_sharing_layers_to_kv_cache_groups`, so
        # `_build_attention_metadata` has already emitted an entry for each of
        # them. Verify rather than re-alias: a missing entry means the layer
        # never joined a group, and aliasing it to an arbitrary entry would hide
        # that behind a plausible-looking forward.
        missing = [
            name
            for name in self._draft_attn_layer_names
            if name not in per_layer_attn_metadata
        ]
        if missing:
            raise RuntimeError(
                f"Draft attention layers {missing} have no attention metadata; "
                "they were not added to a KV cache group. Check that "
                "get_kv_cache_spec registered them in shared_kv_cache_layers."
            )

        # A KV-sharing draft runs inside the target's cache group, so pass the
        # group's entries through untouched. A draft that owns its cache keeps
        # the historical draft-only filter.
        if self._draft_kv_shared:
            result = dict(per_layer_attn_metadata)
        else:
            result = {
                name: md
                for name, md in per_layer_attn_metadata.items()
                if name in self._draft_attn_layer_names
            }

        if cacheable:
            self._draft_md_cache[id(chunk)] = (result, seq_lens, seq_lens_delta)

        return result

    @staticmethod
    def _unwrap_model_out(out) -> tuple[torch.Tensor, torch.Tensor]:
        """Normalise a draft-model forward result to (last_hidden, carry_hidden).

        The draft model may return a bare tensor or a (last_hidden, aux_hidden)
        2-tuple (optionally wrapped in a 1-element list/tuple). A bare tensor is
        used for both outputs.
        """
        if isinstance(out, (list, tuple)) and len(out) == 1:
            out = out[0]
        if isinstance(out, (list, tuple)):
            if len(out) != 2:
                raise RuntimeError(
                    f"Draft model returned a {len(out)}-element tuple; expected "
                    "a tensor or a 2-element (last_hidden, aux_hidden) tuple."
                )
            last_hidden, hidden = out
        else:
            last_hidden = hidden = out
        return last_hidden, hidden

    def _forward_draft(
        self,
        chunk: DraftChunkInputs,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        target_hidden_states: torch.Tensor,
        step_idx: int,
        seq_lens_delta: int,
        num_rejected_np: np.ndarray | None,
        num_tokens_padded: int | None = None,
        num_rejected_dev: torch.Tensor | None = None,
        loop_query_start_loc: torch.Tensor | None = None,
        loop_request_distribution: torch.Tensor | None = None,
        draft_rows: torch.Tensor | None = None,
        step0_model: torch.nn.Module | None = None,
        serves: Callable[[int], bool] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``step0_model``: an ``MtpStep0RowsModel`` program running step 0
        instead of the draft's own, compiled for the ``serves`` buckets."""
        attn_metadata = self._build_draft_attn_metadata(
            chunk=chunk,
            step_idx=step_idx,
            seq_lens_delta=seq_lens_delta,
            num_rejected_np=num_rejected_np,
            num_tokens_padded=num_tokens_padded,
            num_rejected_dev=num_rejected_dev,
            loop_query_start_loc=loop_query_start_loc,
            loop_request_distribution=loop_request_distribution,
        )

        num_tokens = input_ids.shape[0]

        kwargs: dict[str, torch.Tensor | int] = {
            "input_ids": input_ids,
            "positions": positions,
            "hidden_states": target_hidden_states,
        }
        if self.speculative_config.method == "mtp" and step0_model is None:
            kwargs["spec_step_idx"] = step_idx
        if draft_rows is not None:
            kwargs["draft_rows"] = draft_rows

        model = step0_model or self._draft_model_for_step(step_idx)
        with (
            bucket_filter.serving(serves)
            if serves is not None
            else contextlib.nullcontext(),
            set_model_tag("eagle_head"),
            set_forward_context(
                attn_metadata,
                self.draft_vllm_config,
                num_tokens=num_tokens,
                num_tokens_across_dp=self.runner._dp_num_tokens_across_dp(num_tokens),
            ),
            set_vllm_model_wrapper_context(
                mesh=self.runner.mesh, vllm_config=self.draft_vllm_config
            ),
            self._draft_moe_ctx(),
        ):
            if model is self._mtp_loop_model and not self._mtp_loop_model_warm:
                # This call traces and compiles the loop-step program. Like
                # the draft's own first call (see the retry in
                # TPUModelRunner._warmup_spec_decode), its output can carry
                # symbolic sizes that the dynamic=False helpers after it
                # reject, so run the step once more now that it's compiled.
                # The repeat writes the same KV entries again, and a loop step
                # only reads the top-k table.
                model(**kwargs)
                self._mtp_loop_model_warm = True
            out = model(**kwargs)

        return self._unwrap_model_out(out)

    def precompile(self) -> None:
        """Precompile the draft-side @torch.compile wrapper subgraphs.

        Warms the wrappers across their bucket shapes so they don't recompile on
        the first real propose(): combine_hidden_states (token-count buckets),
        seed_input_ids ((token, index) buckets), and the lm-head/argmax
        compute_logits (num_reqs buckets). The draft forward and the per-step
        fused propose/verify programs are warmed by a real-path lifecycle
        warmup, not here (a zeros-precompile of those emits programs that never
        match the runtime eager fusion).
        """
        if self.runner.enforce_eager:
            return
        self._precompile_combine_hidden_states()
        self._precompile_draft_seed()
        if envs.VLLM_TPU_DRAFT_SEED_FUSED and envs.VLLM_TPU_FUSED_ASYNC_DRAFT_SEED:
            self._precompile_async_seed_inputs()
        self._precompile_compute_logits()
        if envs.VLLM_TPU_DRAFT_CARRY_FUSED and self._draft_rows:
            self._precompile_draft_rows_carry_and_token()
        if self._draft_asm is not None:
            self._draft_asm.precompile()

    def _draft_hidden_size(self) -> int:
        """Width of the hidden state the draft's lm_head consumes.

        Prefer the built draft's own config: that is the value every draft
        resolved today already reports, so this stays a no-op for them.

        Some drafts are loaded under a *wrapper* config that keeps the text
        dims on a nested `text_config` and exposes no top-level `hidden_size`
        at all -- Gemma-4 MTP's `Gemma4AssistantConfig` and Qwen3.5 MTP's
        `Qwen3_5MoeConfig` are both like this. Reading `hidden_size` off the
        wrapper raises AttributeError, and the one width it *does* expose
        (`backbone_hidden_size`) is the TARGET's, not the draft's. Fall back
        to vLLM's already-resolved text config for those.
        """
        assert self.draft_model is not None
        hidden_size = getattr(self.draft_model.config, "hidden_size", None)
        if hidden_size is None:
            hidden_size = (
                self.speculative_config.draft_model_config.hf_text_config.hidden_size
            )
        return hidden_size

    def _mtp_target_hidden_states(self, chunk: DraftChunkInputs) -> torch.Tensor:
        """The target hidden state draft step 0 consumes.

        Ordinarily the target's sampled hidden state. A draft declaring
        `uses_target_aux_hidden_states` (Qwen4Exp: the pre-final-mixer
        multi-stream state) reads the target's second output instead, which
        `forward_model` captured as the chunk's aux hidden state.
        """
        if not getattr(self.draft_model, "uses_target_aux_hidden_states", False):
            assert chunk.hidden_states is not None
            return chunk.hidden_states
        aux = chunk.aux_hidden_states
        if not isinstance(aux, torch.Tensor):
            raise RuntimeError(
                "The MTP draft consumes the target's second hidden output, but "
                "the target forward returned none for this chunk."
            )
        return aux

    def _draft_target_hidden_size(self) -> int:
        """Width of draft step 0's target hidden input and of the loop carry."""
        assert self.draft_model is not None
        width = getattr(self.draft_model, "target_hidden_size", None)
        return int(width) if width is not None else self._draft_hidden_size()

    def _draft_uses_aux_hidden_state(self) -> bool:
        """Whether this draft checkpoint feeds combine_hidden_states the
        concatenation of several target aux hidden-state layers.
        """
        if self.speculative_config.method == "mtp":
            return False
        assert self.draft_model is not None
        return bool(getattr(self.draft_model.model, "use_aux_hidden_state", True))

    def _draft_combine_input_size(self) -> int:
        """Width of the per-token tensor that combine_hidden_states consumes.

        When the draft uses aux hidden states, this is the draft's own
        `fc_input_size`. Otherwise combine_hidden_states is an identity over the plain
        hidden_size-wide target hidden state, so the input width is just hidden_size.
        """
        if self._draft_uses_aux_hidden_state():
            assert self.draft_model is not None
            return self.draft_model.model.fc_input_size
        return self._draft_hidden_size()

    def _draft_has_moe(self) -> bool:
        """Whether the draft model carries MoE layers.

        A TP-replicated draft is not rank-local when it carries MoE: under
        `--enable-expert-parallel` the experts are distributed across the DP
        group, so the draft forward emits cross-DP collectives just like a
        TP-sharded draft does. `_force_draft_tp1` only collapses the TP group;
        it does not make the MoE local. (The MTP draft of an MoE target is
        itself a full decoder layer, MoE block included.) Cached after the
        first query; False until the draft model is loaded.
        """
        if self._draft_has_moe_cache is None:
            if self.draft_model is None:
                return False
            from vllm.model_executor.models.interfaces import is_mixture_of_experts

            self._draft_has_moe_cache = bool(is_mixture_of_experts(self.draft_model))
        return self._draft_has_moe_cache

    def _dp_lockstep_sharded(self) -> bool:
        """True when the draft emits cross-DP collectives under EP-DP lockstep.

        Those collectives are part of the cross-rank collective program, so
        every rank must execute the same collective trace. Two ways the draft
        can emit them: it is TP-SHARDED (its TP collectives ride the same
        program), or it carries expert-parallel MoE layers, whose experts span
        the DP group even when the draft is TP-replicated (draft_tp=1). A
        replicated, MoE-free draft is entirely local and needs none of this.
        """
        if not self.runner._dp_lockstep_enabled():
            return False
        return not self._draft_replicated or self._draft_has_moe()

    def _loop_bucket(self, num_reqs: int) -> int:
        """Loop-phase token bucket p (carries, lm-head gathers, loop forwards)."""
        from vllm_torchtpu.runner.tpu_runner import _get_padded_token_len

        runner = self.runner
        if self._dp_lockstep_sharded():
            num_reqs = dp_lockstep_num_reqs(runner._dp_step_max_reqs, num_reqs)
        elif getattr(runner, "_w0_e_step", False):
            num_reqs = runner._w0_e_bucket[1]
        return _get_padded_token_len(runner.num_tokens_paddings, num_reqs)

    def _precompile_combine_hidden_states(self) -> None:
        if self.speculative_config.method == "mtp":
            return  # MTP does not use combine_hidden_states

        runner = self.runner
        if not self._draft_uses_aux_hidden_state():
            # combine_hidden_states is an identity for non-aux drafts.
            return
        # Warm the compiled _draft_combine_hidden_states wrapper with 3 SEPARATE
        # aux dummies (not one pre-cat [N, 3*aux] dummy) so the compiled
        # cat+mm grouping's shape-key matches the real first-pass dispatch.
        aux_w = self._draft_combine_input_size() // 3
        with (
            set_model_tag("eagle_head"),
            runner._precompile_timed("drafter combine_hidden_states"),
        ):
            for num_tokens in runner.num_tokens_paddings:
                aux = [
                    torch.zeros(
                        (num_tokens, aux_w),
                        dtype=runner._hidden_states_dtype,
                    ).to(runner.device)
                    for _ in range(3)
                ]
                out = self._draft_combine_hidden_states(*aux)
                synchronize_tensors(out)
                logger.info("  -- drafter combine num_tokens: %d", num_tokens)

    def _precompile_draft_seed(self) -> None:
        from vllm_torchtpu.runner.tpu_runner import _get_padded_token_len

        runner = self.runner
        # input_ids length = first-pass token bucket; index length = p =
        # pad(num_reqs), bounded by the loop bucket pad(max_num_reqs). Mirror the
        # bucket selection in _precompile_compute_logits so every sync first-pass
        # (T, p) shape-key is a startup cache hit.
        max_loop_bucket = _get_padded_token_len(
            runner.num_tokens_paddings, runner.max_num_reqs
        )
        idx_sizes = set(runner.num_reqs_paddings) | {
            t for t in runner.num_tokens_paddings if t <= max_loop_bucket
        }
        if (
            runner._mtp_prefill_only
            and shared_envs.VLLM_TPU_DRAFT_SEED_WARM_ALL  # experimental-env-read: warm
        ):
            # A prefill-only drafter seeds from device_seed on every step, and
            # that bootstrap scatter takes the real request count as its index
            # length (_prepare_draft_inputs; under
            # VLLM_TPU_DRAFT_SEED_BOOTSTRAP_PAD, when the loop bucket is larger
            # than the token bucket): every count up to max_num_reqs is a key.
            idx_sizes |= set(range(1, runner.max_num_reqs + 1))
        with runner._precompile_timed("drafter seed_input_ids"):
            for T in runner.num_tokens_paddings:
                for p in sorted(idx_sizes):
                    if p > T:
                        continue
                    ids = torch.zeros(T, dtype=torch.int32).to(runner.device)
                    lti = torch.zeros(p, dtype=torch.int64).to(runner.device)
                    nti = torch.zeros(p, dtype=torch.int32).to(runner.device)
                    out = self._draft_seed_input_ids(ids, lti, nti)
                    synchronize_tensors(out)

    def _precompile_async_seed_inputs(self) -> None:
        """`_async_seed_inputs_compiled` at every reachable (token bucket T,
        sampler request bucket width, loop bucket p, query-start width), the
        keys of `async_seed_warm_args`."""
        runner = self.runner
        if runner.device.type != "tpu":
            return
        k = self.speculative_config.num_speculative_tokens
        with runner._precompile_timed("drafter fused async seed"):
            for T in runner.num_tokens_paddings:
                for width in sorted(runner.num_reqs_paddings):
                    # Mixed chunks carry prefill tokens too, so T is not
                    # bounded by the verify width: warm every token bucket.
                    nt = torch.zeros((width, k + 1), dtype=torch.int32).to(
                        runner.device
                    )
                    for args in self.async_seed_warm_args(T, width):
                        synchronize_tensors(_async_seed_inputs_compiled(nt, *args))

    def _precompile_draft_rows_carry_and_token(self) -> None:
        """`_draft_rows_carry_and_token` at every (token bucket T, loop bucket
        p) pair step 0 can produce, mirroring `_precompile_draft_seed`."""
        from vllm_torchtpu.runner.tpu_runner import _get_padded_token_len

        runner = self.runner
        max_loop_bucket = _get_padded_token_len(
            runner.num_tokens_paddings, runner.max_num_reqs
        )
        idx_sizes = sorted(
            set(runner.num_reqs_paddings)
            | {t for t in runner.num_tokens_paddings if t <= max_loop_bucket}
        )
        hidden_size = self._draft_hidden_size()
        with (
            set_model_tag("eagle_head"),
            runner._precompile_timed("drafter rows carry + token"),
        ):
            for T in runner.num_tokens_paddings:
                for p in idx_sizes:
                    if p > T:
                        continue
                    positions = torch.zeros(T, dtype=torch.int32).to(runner.device)
                    idx = torch.zeros(p, dtype=torch.int64).to(runner.device)
                    hid = torch.zeros(
                        (p, hidden_size), dtype=runner._hidden_states_dtype
                    ).to(runner.device)
                    out = self._draft_rows_carry_and_token(positions, idx, hid)
                    synchronize_tensors(out)
            if envs.VLLM_TPU_DRAFT_CARRY_ROWS_FRESH:
                # Step 0's untrimmed outputs are [capacity, hidden_size] and
                # [capacity, carry_hidden_size]; carry rows p are below cap.
                carry_hidden_size = self._draft_target_hidden_size()
                caps = {
                    int(c)
                    for c in (
                        runner.num_reqs_max_model_len,
                        runner.num_reqs_most_model_len,
                    )
                    if c is not None
                }
                for cap in sorted(caps):
                    full_last = torch.zeros(
                        (cap, hidden_size), dtype=runner._hidden_states_dtype
                    ).to(runner.device)
                    # Distinct tensor from full_last so Dynamo does not compile
                    # an aliased-input graph that serving never hits.
                    full_carry = torch.zeros(
                        (cap, carry_hidden_size), dtype=runner._hidden_states_dtype
                    ).to(runner.device)
                    for T in runner.num_tokens_paddings:
                        for p in idx_sizes:
                            if p > T or p >= cap:
                                continue
                            positions = torch.zeros(T, dtype=torch.int32).to(
                                runner.device
                            )
                            idx = torch.zeros(p, dtype=torch.int64).to(runner.device)
                            synchronize_tensors(
                                self._draft_rows_carry_token_fresh(
                                    positions, idx, full_last, full_carry
                                )
                            )

    def _precompile_compute_logits(self) -> None:
        from vllm_torchtpu.runner.tpu_runner import _get_padded_token_len

        runner = self.runner
        hidden_size = self._draft_hidden_size()
        # compute_logits is called on (a) num_reqs buckets in the first pass and
        # (b) the loop's padded carry = _get_padded_token_len(num_tokens_paddings,
        # c.num_reqs), with c.num_reqs <= max_num_reqs. So the loop can only reach
        # token buckets up to the one just past max_num_reqs — precompile those
        # plus the num_reqs buckets. (The full num_tokens_paddings also runs up to
        # max_num_batched_tokens, compiling large [n, vocab] matmuls the loop never
        # hits.) Filtering by <= max_loop_bucket keeps every intermediate bucket
        # the loop can land on, unlike sampling only at num_reqs_paddings points.
        max_loop_bucket = _get_padded_token_len(
            runner.num_tokens_paddings, runner.max_num_reqs
        )
        all_sizes = set(runner.num_reqs_paddings) | {
            t for t in runner.num_tokens_paddings if t <= max_loop_bucket
        }
        with (
            set_model_tag("eagle_head"),
            runner._precompile_timed("drafter compute_logits"),
        ):
            for n in all_sizes:
                dummy_hidden = torch.zeros(
                    (n, hidden_size),
                    dtype=runner._hidden_states_dtype,
                ).to(runner.device)
                out = self._draft_propose_token(dummy_hidden)
                synchronize_tensors(out)
                logger.info("  -- drafter compute_logits n: %d", n)
            if envs.VLLM_TPU_DRAFT_ROWS_FRESH and self._draft_rows:
                # Step 0's untrimmed outputs are [capacity, hidden_size] and
                # [capacity, carry_hidden_size] (see _draft_rows_len); the
                # carry rows are a num_reqs bucket below capacity.
                carry_hidden_size = self._draft_target_hidden_size()
                caps = {
                    int(c)
                    for c in (
                        runner.num_reqs_max_model_len,
                        runner.num_reqs_most_model_len,
                    )
                    if c is not None
                }
                for cap in sorted(caps):
                    full_last = torch.zeros(
                        (cap, hidden_size), dtype=runner._hidden_states_dtype
                    ).to(runner.device)
                    # Distinct tensor from full_last so Dynamo does not compile
                    # an aliased-input graph that serving never hits.
                    full_carry = torch.zeros(
                        (cap, carry_hidden_size), dtype=runner._hidden_states_dtype
                    ).to(runner.device)
                    for rows in runner.num_reqs_paddings:
                        if rows < cap:
                            synchronize_tensors(
                                self._draft_token_and_rows(full_last, full_carry, rows)
                            )

    def run_dp_dummy_draft(self, num_chunks: int) -> None:
        """Replay a busy rank's DRAFT collective trace on an idle/padding rank,
        for `num_chunks` padding chunks (EP-DP lockstep).

        SHARDED draft (draft_tp == target tp): the draft's collectives are matched
        across ranks by graph-structure channel IDs, in emission order, so the
        padding chunks must replay the REAL propose trace in propose()'s order:
        every chunk's first pass, then each loop step across all chunks.

        REPLICATED draft (draft_tp=1): entirely local — it emits no
        collectives, so there is nothing for an idle rank to pair with and the
        forwards would be pure wasted device time.
        """
        K = self.speculative_config.num_speculative_tokens
        if not self._dp_lockstep_sharded() or num_chunks * K == 0:
            return
        self._draft_md_cache.clear()
        dummy = self._build_dp_dummy_draft()
        toks = [
            self._dp_dummy_draft_step(dummy, step)
            for step in range(K)
            for _ in range(num_chunks)
        ]
        # Nothing consumes the drafts; wait so this idle rank's draft
        # collectives have fired before it moves on.
        synchronize_tensors(toks)

    # pyrefly: ignore[bad-override]
    def _build_dp_dummy_draft(self) -> _DpDummyDraft:
        """Inputs for EP-DP padding chunks at the step's coordinated shapes,
        shared by every padding chunk and draft step."""
        runner = self.runner
        bucket = runner._dp_target_bucket
        assert bucket is not None, "_dp_target_bucket unset in lockstep step"
        num_reqs = runner.num_reqs_max_model_len
        input_ids = torch.zeros(bucket, dtype=torch.int32, device=runner.device)
        # Two consumers, two ranks. The draft forward takes mrope-shaped
        # positions [3, N] on models that use them, and its compiled graph
        # is specialized on that rank (dynamic_arg_dims marks positions
        # dim -1), so a 1-D dummy trips the guard with
        # `IndexError: Dimension out of range`. The attn-metadata build
        # always wants the 1-D token positions, matching
        # runner.position_ids.
        token_positions = torch.zeros(bucket, dtype=torch.int32, device=runner.device)
        positions = (
            torch.zeros((3, bucket), dtype=torch.int32, device=runner.device)
            if runner.uses_mrope
            else token_positions
        )
        target_hidden_states = torch.zeros(
            (bucket, self._draft_target_hidden_size()),
            dtype=runner._hidden_states_dtype,
            device=runner.device,
        )

        actual_num_reqs = min(bucket, num_reqs)
        qsl_np = np.arange(num_reqs + 1, dtype=np.int32)
        attn_ctx = AttentionMetadataBuilderContext(
            num_reqs=num_reqs,
            start_index=0,
            use_max_model_len=True,
            seq_lens=torch.ones(num_reqs, dtype=torch.int32, device=runner.device),
            query_start_loc=torch.from_numpy(qsl_np).to(runner.device),
            request_distribution=torch.tensor(
                [actual_num_reqs, actual_num_reqs, actual_num_reqs],
                dtype=torch.int32,
                device=runner.device,
            ),
            # Fixed positions => the attn-metadata build takes the dummy-safe
            # zeroed-block-table branch (attention_metadata.py) instead of
            # slicing the real block table, which on an idle rank is shorter
            # than num_reqs and would fail to broadcast.
            position_ids_override=token_positions,
        )
        chunk = DraftChunkInputs(
            input_ids=input_ids,
            position_ids=positions,
            query_start_loc_np=qsl_np,
            attn_ctx=attn_ctx,
            start_index=0,
            num_reqs=num_reqs,
            aux_hidden_states=[],
        )
        # A padding chunk has no real requests; its loop step must stay within
        # the peers' coordinated bucket p, which can be below num_reqs.
        p = self._loop_bucket(0)
        loop_num_reqs = min(actual_num_reqs, p)
        draft_hidden = self._draft_hidden_size()
        dtype = runner._hidden_states_dtype
        # Mirror propose()'s branch exactly: only eagle3 runs the plain
        # hidden state through combine_hidden_states. An MTP draft feeds the
        # target hidden state straight to the forward and has no
        # combine_hidden_states at all, so replaying one here would both
        # crash and add a step the real trace does not have.
        combine_aux: list[torch.Tensor] = []
        combine_plain: torch.Tensor | None = None
        if self._draft_uses_aux_hidden_state():
            aux_width = self._draft_combine_input_size() // 3
            combine_aux = [
                torch.zeros((bucket, aux_width), dtype=dtype, device=runner.device)
                for _ in range(3)
            ]
        elif self.speculative_config.method == "eagle3":
            combine_plain = torch.zeros(
                (bucket, self._draft_combine_input_size()),
                dtype=dtype,
                device=runner.device,
            )
        return _DpDummyDraft(
            chunk=chunk,
            bucket=bucket,
            loop_bucket=p,
            input_ids=input_ids,
            positions=positions,
            target_hidden_states=target_hidden_states,
            # First-pass lm-head input mirrors the gathered carry [p, hidden].
            first_pass_carry=torch.zeros(
                (p, draft_hidden), dtype=dtype, device=runner.device
            ),
            loop_input_ids=torch.zeros(p, dtype=torch.int32, device=runner.device),
            # Mirrors the real loop carry, which stays mrope-shaped across steps
            # (propose() pads it with _maybe_pad_dim1 when pos.ndim == 2).
            loop_positions=torch.zeros(
                (3, p) if runner.uses_mrope else (p,),
                dtype=torch.int32,
                device=runner.device,
            ),
            loop_hidden=torch.zeros(
                (p, self._draft_target_hidden_size()), dtype=dtype, device=runner.device
            ),
            # Loop-step metadata mirrors propose()'s per-chunk loop tensors.
            loop_query_start_loc=torch.from_numpy(
                np.minimum(np.arange(num_reqs + 1, dtype=np.int32), loop_num_reqs)
            ).to(runner.device),
            loop_request_distribution=torch.tensor(
                [loop_num_reqs] * 3, dtype=torch.int32, device=runner.device
            ),
            combine_aux=combine_aux,
            combine_plain=combine_plain,
        )

    # pyrefly: ignore[bad-override]
    def _dp_dummy_draft_step(self, dummy: _DpDummyDraft, step: int) -> torch.Tensor:
        """Draft step `step` of one EP-DP padding chunk: the programs and
        shapes a real chunk's step `step` runs in propose()."""
        if step == 0:
            # The real first pass: combine -> forward @bucket -> lm head.
            with set_model_tag("eagle_head"):
                if dummy.combine_aux:
                    self._draft_combine_hidden_states(*dummy.combine_aux)
                elif dummy.combine_plain is not None:
                    assert self.draft_model is not None
                    self.draft_model.combine_hidden_states(dummy.combine_plain)
            self._forward_draft(
                chunk=dummy.chunk,
                input_ids=dummy.input_ids,
                positions=dummy.positions,
                target_hidden_states=dummy.target_hidden_states,
                step_idx=0,
                seq_lens_delta=0,
                num_rejected_np=None,
                num_tokens_padded=dummy.bucket,
            )
            lm_head_input = dummy.first_pass_carry
        else:
            # A real loop step: forward @p -> lm head @p. Under IndexShare,
            # _forward_draft routes it to the loop-step program exactly as a
            # real propose does, so this rank runs the same programs, and the
            # same collectives, as its peers. It reads the top-k table
            # without having written it this step; load_model seeds it with
            # -1 so that read stays in range.
            lm_head_input, _ = self._forward_draft(
                chunk=dummy.chunk,
                input_ids=dummy.loop_input_ids,
                positions=dummy.loop_positions,
                target_hidden_states=dummy.loop_hidden,
                step_idx=step,
                # Mirror the real loop so the dummy traces the same
                # metadata program the peer ranks' propose emits.
                seq_lens_delta=(step if self.advance_draft_positions else 0),
                num_rejected_np=None,
                num_tokens_padded=dummy.loop_bucket,
                loop_query_start_loc=dummy.loop_query_start_loc,
                loop_request_distribution=dummy.loop_request_distribution,
            )
        with set_model_tag("eagle_head"):
            tok = self._draft_propose_token(lm_head_input)
        # Nothing consumes the result, so enqueue it here, at this step's
        # place in the collective order, without blocking the host.
        synchronize_tensors(tok, wait=False)
        return tok
