# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import contextlib
import copy
import dataclasses
import functools
from typing import TYPE_CHECKING

import numpy as np
import torch
from vllm.compilation.backends import set_model_tag
from vllm.config import VllmConfig, get_layers_from_vllm_config, set_current_vllm_config
from vllm.distributed.parallel_state import get_tp_group
from vllm.forward_context import set_forward_context
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.model_executor.model_loader import get_model_loader
from vllm.v1.kv_cache_interface import FullAttentionSpec

from vllm_torchtpu import envs
from vllm_torchtpu.layers.adapter import small_all_reduce_op
from vllm_torchtpu.layers.core.attention_metadata import (
    AttentionMetadata,
    AttentionMetadataBuilderContext,
)
from vllm_torchtpu.layers.core.sequence_layout import (
    DEFAULT_SEQUENCE_LAYOUT_DESCRIPTOR,
)
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.models.vllm.vllm_model_wrapper_context import (
    set_vllm_model_wrapper_context,
)
from vllm_torchtpu.platforms.pcp_validation import PcpStaticSupportValidator
from vllm_torchtpu.spec_decode.utils import (
    DraftChunkInputs,
    _force_draft_tp1,
    draft_propose_token_vp,
    install_draft_embed_shard,
    install_vocab_parallel_draft_argmax,
    iter_mtp_shared_heads,
    maybe_share_embeddings,
    maybe_share_lm_head,
    shard_draft_eh_proj,
    target_embed_on_another_stage,
    with_device_vocab_start,
)
from vllm_torchtpu.utils import synchronize_tensors

# Sentinel for rejected / padding slots in the rejection-sampler output (and the
# async substitution tensors). Matches RejectionSampler.PLACEHOLDER_TOKEN_ID and
# the async runner's INVALID_TOKEN_ID.
INVALID_TOKEN_ID = -1


_DYNAMO_MARK_ATTRS = (
    "_dynamo_dynamic_indices",
    "_dynamo_weak_dynamic_indices",
)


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

    Popping the attributes from `tensor.__dict__` for the duration of the call
    hides them from Dynamo without creating a `[:]` lazy view (`as_strided`) on
    TPU, then restores them in `finally` so callers see their marks intact.
    """

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        saved: list[tuple[dict, str, object]] = []

        def prepare(a):
            if isinstance(a, torch.Tensor):
                d = a.__dict__
                for attr in _DYNAMO_MARK_ATTRS:
                    if attr in d:
                        saved.append((d, attr, d.pop(attr)))
                if a.ndim > 0 and getattr(a, "_dynamo_dynamic_indices", None):
                    return a[:]
            return a

        try:
            new_args = [prepare(a) for a in args]
            new_kwargs = (
                {k: prepare(v) for k, v in kwargs.items()} if kwargs else kwargs
            )
            return fn(*new_args, **new_kwargs)
        finally:
            for d, attr, val in saved:
                d[attr] = val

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


if TYPE_CHECKING:
    from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

logger = init_logger(__name__)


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


class Eagle3Proposer:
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
        self._vocab_parallel_argmax = None
        self._mtp_fused_loop_warm = False
        # The token counts that program was compiled for (its loop buckets).
        self._mtp_fused_loop_sizes: frozenset[int] | None = None
        # Whether that program is the IndexShare variant, which takes each
        # chunk's saved step-0 top-k rows and installs them in-graph.
        self._mtp_fused_indexshare = False
        # TPU_MTP_PREFILL_KV_ONLY_MIN_TOKENS: pass 1 of a two-pass draft step 0
        # (see mtp_kv_only.py), a compiled program that only writes the MTP
        # layer's KV and indexer-K caches. Built in load_model; None keeps the
        # single full step-0 pass.
        self._mtp_kv_only_model: torch.nn.Module | None = None
        self._mtp_kv_only_warm = False
        self._mtp_pass2_model: torch.nn.Module | None = None
        self._mtp_pass2_model_warm = False
        # VLLM_TPU_MTP_PASS2_IN_FUSED_LOOP: the fused loop with pass 2 at its
        # head (one program for a two-pass step 0's pass 2 and the loop), and
        # whether it has run once. Built in load_model.
        self._mtp_pass2_fused_loop: torch.nn.Module | None = None
        self._mtp_pass2_fused_loop_warm = False
        # The gate it runs under: the flag, raised above the largest loop
        # bucket (see _build_mtp_kv_only_model). 0 while not built.
        self._mtp_kv_only_min_tokens = 0
        # TPU_PP_MTP_PASS1_ONLY: this worker never reads a draft, so draft
        # step 0 is pass 1 alone (`_pass1_only_requested`,
        # `_propose_pass1_only`). Set in load_model.
        self._pass1_only = False
        # Whether a pass-1-only propose has logged its evidence line yet.
        self._pass1_only_logged = False
        self._int32_scalar_cache: dict[tuple[int, torch.device], torch.Tensor] = {}
        self._loop_attn_inputs_cache: dict[
            tuple[int, int, torch.device], tuple[torch.Tensor, torch.Tensor]
        ] = {}
        self._pass2_mixed_reqdist_cache: dict[
            tuple[int, torch.device], torch.Tensor
        ] = {}
        self._last_pass2_seq_lens: torch.Tensor | None = None
        # _two_pass_step0(defer_pass2=True): the metadata pass 2 runs with in
        # the fused loop program; None when pass 2 ran on its own.
        self._last_pass2_md: dict[str, AttentionMetadata] | None = None
        self._last_padded_drafts_per_chunk: list[torch.Tensor] | None = None
        self._last_returned_drafts: torch.Tensor | None = None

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
        self._load_draft_model()
        if envs.TPU_FUSED_ADD_RMSNORM:
            # The draft model is traced once for every token bucket, so its
            # norms cannot branch on the token count: keep them upstream.
            from vllm_torchtpu.layers.adapter import rmsnorm as _tpu_rmsnorm

            assert self.draft_model is not None
            _tpu_rmsnorm.keep_upstream_path(self.draft_model)
        all_attn_layers = get_layers_from_vllm_config(
            self.vllm_config, AttentionLayerBase
        )
        draft_attn_layer_names = set(all_attn_layers.keys()) - target_attn_layer_names
        self._draft_attn_layer_names = draft_attn_layer_names

        if self.runner._pcp_enabled and self.runner._mtp_enabled:
            self._validate_pcp_draft_model(draft_attn_layer_names)
        self._validate_dsa_draft(all_attn_layers, draft_attn_layer_names)

        assert self.draft_model is not None
        if target_embed_on_another_stage(target_model):
            # Pipeline: the first stage handed its embedding shard over at load.
            shard = getattr(self.runner, "_pp_draft_embed_shard", None)
            if shard is None:
                raise RuntimeError(
                    "The target's embedding is on another pipeline stage and "
                    "no copy of it reached the draft's stage."
                )
            install_draft_embed_shard(self.draft_model, shard)
            self.runner._pp_draft_embed_shard = None
        else:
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
        # TPU_MTP_EH_PROJ_TP: split the replicated MTP eh_proj by output column
        # across TP (+ one all-gather) so a draft pass streams H*2H/tp weight
        # bytes, not H*2H. Needs TP-identical input rows: no PCP.
        if (
            envs.TPU_MTP_EH_PROJ_TP
            and not self._draft_replicated
            and self._draft_tp_matches_target
            and not self.runner._pcp_enabled
        ):
            tp_group = get_tp_group()
            n_eh = shard_draft_eh_proj(
                self.draft_model, tp_group.rank_in_group, tp_group.world_size
            )
            logger.info(
                "Draft eh_proj column-parallel over tp=%d: %d layer(s).",
                tp_group.world_size,
                n_eh,
            )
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
        if self._share_mtp_indices:
            self._build_mtp_loop_model()
        self._build_mtp_fused_loop()
        self._build_mtp_kv_only_model()
        self._build_mtp_pass2_fused_loop()

        # TPU_SAMPLER_VOCAB_PARALLEL: the greedy draft argmax reduces per logit
        # shard and all-gathers (max, id) per row, not [rows, vocab] logits.
        # The plain fused draft loop argmaxes full logits, so it keeps the
        # full-logit path: this is gated on that loop not being built (not on
        # VLLM_TPU_FUSED_DRAFT_LOOP: under IndexShare the flag is on but
        # without VLLM_TPU_MTP_FUSED_INDEXSHARE _build_mtp_fused_loop returns
        # early, and every draft step runs _draft_propose_token). The
        # IndexShare fused loop takes the shard argmax too, so both of its
        # draft paths (step 0 here, steps 1.. in the program) agree.
        self._vocab_parallel_argmax = None
        if (
            envs.TPU_SAMPLER_VOCAB_PARALLEL
            and (self._mtp_fused_loop is None or self._mtp_fused_indexshare)
            and getattr(self.draft_model, "draft_id_to_target_id", None) is None
        ):
            self._vocab_parallel_argmax = install_vocab_parallel_draft_argmax(
                self.draft_model
            )
            logger.info("Draft vocab-parallel argmax: %s", self._vocab_parallel_argmax)
            if (
                self._mtp_fused_loop is not None
                and self._vocab_parallel_argmax is not None
            ):
                # Before its first call: the program traces lazily. The shard
                # offset goes in as a device tensor, not a Python int: an int
                # is baked into the graph, so every rank traced its own
                # program and peer replay (TPU_PRECOMPILE_PEER_REPLAY) refused
                # every other rank's artifact -- each rank compiled every
                # bucket itself.
                # pyrefly: ignore[bad-argument-type]
                self._mtp_fused_loop.vocab_parallel_argmax = with_device_vocab_start(
                    self._vocab_parallel_argmax, self.runner.device
                )
                if self._mtp_pass2_fused_loop is not None:
                    # pyrefly: ignore[bad-argument-type]
                    self._mtp_pass2_fused_loop.vocab_parallel_argmax = (
                        self._mtp_fused_loop.vocab_parallel_argmax
                    )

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
        # `_loop_bucket` is the same function with a DP-lockstep branch that
        # is a no-op at this input (it clamps num_reqs up to max_num_reqs,
        # which is what is already being asked for), so call the padding
        # helper straight and keep load-time out of `_draft_has_moe`.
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

        Not for a draft->target id map, which would need its gather in the
        program, nor for a cross-model KV-sharing draft (Gemma-4 MTP), which
        keeps positions and seq_lens fixed across steps where the program
        advances them.

        IndexShare (GLM-5.2 / DeepSeek-V3.2) gets its own variant with
        `VLLM_TPU_MTP_FUSED_INDEXSHARE=1`. The per-step loop restores each
        chunk's step-0 top-k rows before every step; the fused variant
        restores them once, eagerly, right before the chunk's program, and the
        program only reads the table: with skip_topk set no draft step writes
        it (the MLA layer takes `topk_indices_buffer` as is), so every
        unrolled step reads the rows the per-step loop would have restored.
        Writing the rows into the table in-graph instead made the program
        copy the whole [max_num_tokens, index_topk] table back on every call
        (s32[4096, 2048], ~68 us/step on tpu7x). It needs the one 2-D table a
        single nextn layer owns, and the loop-step program for the per-chunk
        fallback; without either the per-step loop runs, which is
        IndexShare-correct on its own.
        """
        self._mtp_fused_loop = None
        self._mtp_fused_loop_sizes = None
        self._mtp_fused_indexshare = False
        draft_model = self.draft_model
        if (
            draft_model is None
            or not envs.VLLM_TPU_FUSED_DRAFT_LOOP
            or self.speculative_config.method != "mtp"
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
        topk_indices_buffer = None
        if self._share_mtp_indices:
            if not envs.VLLM_TPU_MTP_FUSED_INDEXSHARE:
                logger.info(
                    "VLLM_TPU_MTP_FUSED_INDEXSHARE is off: IndexShare draft "
                    "loop steps run one program each."
                )
                return
            buffers = self._mtp_topk_buffers
            if (
                self._mtp_loop_model is None
                or len(buffers) != 1
                or buffers[0].ndim != 2
            ):
                logger.info(
                    "The fused IndexShare loop needs exactly one 2-D top-k "
                    "buffer and the loop-step program; this draft has %d "
                    "buffer(s) %s and %s loop-step program. Draft loop steps "
                    "run one program each.",
                    len(buffers),
                    [tuple(b.shape) for b in buffers],
                    "a" if self._mtp_loop_model is not None else "no",
                )
                return
            topk_indices_buffer = buffers[0]
        indexshare = topk_indices_buffer is not None
        # The program reads the table but never writes it: the rows are
        # restored eagerly before each call (_run_mtp_fused_loop).
        topk_indices_buffer = None
        # The program only ever runs at a loop bucket p = pad(num_reqs) <=
        # pad(max_num_reqs) (_run_mtp_fused_loop), so compile it at those
        # buckets alone, not at every token bucket up to
        # max_num_batched_tokens: two draft passes plus the LM head at 4096
        # tokens is ~45 s of compile per bucket that no propose dispatches.
        # Its own config copy, so the draft and loop-step programs keep theirs.
        fused_vllm_config = copy.copy(self.draft_vllm_config)
        fused_compilation_config = copy.copy(self.draft_vllm_config.compilation_config)
        loop_sizes = self._loop_bucket_sizes()
        fused_compilation_config.compile_sizes = list(loop_sizes)
        fused_vllm_config.compilation_config = fused_compilation_config
        try:
            from vllm_torchtpu.spec_decode.mtp_fused_loop import build_mtp_fused_loop

            with (
                set_model_tag("eagle_head"),
                set_vllm_model_wrapper_context(
                    mesh=self.runner.mesh, vllm_config=self.draft_vllm_config
                ),
                set_current_vllm_config(fused_vllm_config),
            ):
                allow_fused_uv_oproj = bool(loop_sizes) and max(loop_sizes) <= min(
                    small_all_reduce_op.fused_max_rows(),
                    small_all_reduce_op.fused_limit_m(),
                )
                dp_enabled = getattr(self.runner, "_dp_lockstep_enabled", None)
                include_step0_head = not (
                    dp_enabled() if callable(dp_enabled) else False
                )
                base_prefix = (
                    f"mtp_fused_loop_k{K}_indexshare"
                    if indexshare
                    else f"mtp_fused_loop_k{K}"
                )
                self._mtp_fused_loop = build_mtp_fused_loop(
                    vllm_config=fused_vllm_config,
                    # The variants trace different graphs: keep their compile
                    # caches apart.
                    prefix=(f"{base_prefix}_s0" if include_step0_head else base_prefix),
                    mtp=draft_model,
                    num_steps=K - 1,
                    dynamic_arg_dims=draft_dims,
                    topk_indices_buffer=topk_indices_buffer,
                    allow_fused_uv_oproj=allow_fused_uv_oproj,
                    include_step0_head=include_step0_head,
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
        self._mtp_fused_loop_sizes = frozenset(loop_sizes)
        self._mtp_fused_indexshare = indexshare
        logger.info(
            "Applied TPU patch: %s - MTP draft loop steps 1..%d run as one "
            "compiled program%s.",
            "MtpFusedLoop+IndexShare" if indexshare else "MtpFusedLoop",
            K - 1,
            " (each chunk's step-0 top-k rows restored before the program)"
            if indexshare
            else "",
        )

    def _build_mtp_pass2_fused_loop(self) -> None:
        """Compile a two-pass step 0's pass 2 and the fused loop as one
        program (`VLLM_TPU_MTP_PASS2_IN_FUSED_LOOP=1`), so a single-chunk
        propose dispatches pass 2 and the loop once instead of twice.

        Needs both programs it replaces: the pass-2 eh-reuse program and the
        IndexShare fused loop with step 0's head, at the same loop buckets.
        Without them, or when it cannot be built, the two run separately.
        """
        self._mtp_pass2_fused_loop = None
        self._mtp_pass2_fused_loop_warm = False
        fused = self._mtp_fused_loop
        pass2 = self._mtp_pass2_model
        if (
            not envs.VLLM_TPU_MTP_PASS2_IN_FUSED_LOOP
            or fused is None
            or pass2 is None
            or not self._mtp_fused_indexshare
            or not bool(getattr(fused, "include_step0_head", False))
            or bool(getattr(fused, "allow_fused_uv_oproj", False))
            != bool(getattr(pass2, "allow_fused_uv_oproj", False))
        ):
            return
        draft_model = self.draft_model
        draft_dims = getattr(draft_model, "_dynamic_arg_dims", None)
        if draft_dims is None:
            return
        fused_vllm_config = copy.copy(self.draft_vllm_config)
        fused_compilation_config = copy.copy(self.draft_vllm_config.compilation_config)
        fused_compilation_config.compile_sizes = list(self._loop_bucket_sizes())
        fused_vllm_config.compilation_config = fused_compilation_config
        K = self.speculative_config.num_speculative_tokens
        try:
            from vllm_torchtpu.spec_decode.mtp_fused_loop import build_mtp_fused_loop

            with (
                set_model_tag("eagle_head"),
                set_vllm_model_wrapper_context(
                    mesh=self.runner.mesh, vllm_config=self.draft_vllm_config
                ),
                set_current_vllm_config(fused_vllm_config),
            ):
                self._mtp_pass2_fused_loop = build_mtp_fused_loop(
                    vllm_config=fused_vllm_config,
                    prefix=f"mtp_fused_loop_k{K}_indexshare_pass2",
                    mtp=draft_model,
                    num_steps=K - 1,
                    dynamic_arg_dims=draft_dims,
                    allow_fused_uv_oproj=bool(fused.allow_fused_uv_oproj),
                    include_step0_head=True,
                    pass2_mtp=pass2._pass2_mtp,
                )
        except Exception:
            logger.warning(
                "Could not build the fused MTP loop with pass 2; pass 2 and the "
                "loop run as two programs.",
                exc_info=True,
            )
            self._mtp_pass2_fused_loop = None
            return
        logger.info(
            "Applied TPU patch: MtpFusedLoop+Pass2 - a two-pass draft step 0's "
            "pass 2 runs in the fused loop program."
        )

    def _loop_bucket_sizes(self) -> list[int]:
        """Every loop bucket p a propose can pick: the token buckets up to
        pad(max_num_reqs), which is what `_loop_bucket` returns at most."""
        from vllm_torchtpu.runner.tpu_runner import _get_padded_token_len

        runner = self.runner
        max_loop_bucket = _get_padded_token_len(
            runner.num_tokens_paddings, runner.max_num_reqs
        )
        return sorted(
            {self._loop_bucket(n) for n in runner.num_reqs_paddings}
            | {t for t in runner.num_tokens_paddings if t <= max_loop_bucket}
        )

    def _shared_topk_rows_fit(
        self, rows: torch.Tensor | None, input_ids: torch.Tensor
    ) -> bool:
        """Whether a chunk's saved top-k rows fit the IndexShare program: one
        [index_topk] row per loop-bucket token, in the table's dtype, and no
        more rows than the table holds. Anything else falls back to the
        per-step loop, i.e. exactly the unfused IndexShare path."""
        buf = self._mtp_topk_buffers[0]
        return (
            rows is not None
            and rows.ndim == 2
            and rows.shape[0] == input_ids.shape[0]
            and rows.shape[0] <= buf.shape[0]
            and rows.shape[1] == buf.shape[1]
            and rows.dtype == buf.dtype
        )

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
        shared_topk_indices: torch.Tensor | None = None,
        topk_already_installed: bool = False,
        step0_seq_lens: torch.Tensor | None = None,
        pass2_md: dict[str, AttentionMetadata] | None = None,
    ) -> tuple[torch.Tensor, ...] | torch.Tensor | None:
        """Draft steps 1..K-1 (or 0..K-1 when `include_step0_head` is set) of
        one chunk in one dispatch.

        `input_ids` is step 0's token (or step 0's pre-lm-head hidden state
        when `include_step0_head` is set) and `positions` is step 1's (or
        step 0's when `include_step0_head` is set). Under IndexShare,
        `shared_topk_indices` is the chunk's saved step-0 top-k rows,
        [p, index_topk], restored into the table right before the program
        (which reads but never writes it), or `topk_already_installed` when
        single-chunk two-pass step 0 left those rows in place. Returns the
        K-1 tokens (or stacked `[p, K]` tokens when `include_step0_head` is
        set), or None when this chunk's metadata or rows don't fit the program.

        `pass2_md`: run `_mtp_pass2_fused_loop` instead, with pass 2's
        metadata; `input_ids` and `hidden_states` are then pass 2's input rows
        (`_two_pass_step0(defer_pass2=True)`).
        """
        if self._mtp_fused_indexshare:
            if topk_already_installed:
                if (
                    not self._mtp_topk_buffers
                    or input_ids.shape[0] > self._mtp_topk_buffers[0].shape[0]
                ):
                    return None
            elif not self._shared_topk_rows_fit(shared_topk_indices, input_ids):
                return None
        elif shared_topk_indices is not None or topk_already_installed:
            return None
        sizes = self._mtp_fused_loop_sizes
        if sizes is not None and input_ids.shape[0] not in sizes:
            # Compiled at the loop buckets only (_build_mtp_fused_loop).
            return None
        include_step0 = bool(getattr(self._mtp_fused_loop, "include_step0_head", False))
        program = self._mtp_fused_loop
        attn_metadata = None
        if pass2_md is not None:
            assert self._mtp_pass2_fused_loop is not None and include_step0
            program = self._mtp_pass2_fused_loop
            attn_metadata = pass2_md
        elif include_step0 and step0_seq_lens is not None:
            target_md = self._target_draft_attn_metadata(chunk)
            if target_md is not None:
                attn_metadata = self._replace_target_md(
                    target_md,
                    step0_seq_lens,
                    loop_query_start_loc,
                    loop_request_distribution,
                )
        if attn_metadata is None:
            attn_metadata = self._build_draft_attn_metadata(
                chunk=chunk,
                step_idx=1,
                seq_lens_delta=0 if include_step0 else 1,
                num_rejected_np=num_rejected_np,
                num_rejected_dev=num_rejected_dev,
                loop_query_start_loc=loop_query_start_loc,
                loop_request_distribution=loop_request_distribution,
            )
        # The program bumps seq_lens in place between steps; every draft
        # layer must read that one tensor. It is fresh from the step-1 build
        # (base + 1 - rejected) or step-0 carry build (base - rejected), so
        # nothing else holds it -- except the loop-step metadata cache, which
        # only steps >= 2 read.
        seq_lens_set = {id(md.seq_lens): md.seq_lens for md in attn_metadata.values()}
        if len(seq_lens_set) != 1:
            return None
        (seq_lens,) = seq_lens_set.values()
        attn_ctx = getattr(chunk, "attn_ctx", None)
        if attn_ctx is not None and seq_lens is getattr(attn_ctx, "seq_lens", None):
            seq_lens = seq_lens.clone()
            replaced_sl: dict[int, AttentionMetadata] = {}
            attn_metadata = {
                name: replaced_sl.setdefault(
                    id(md),
                    dataclasses.replace(
                        md,
                        # pyrefly: ignore[bad-argument-type]
                        seq_lens=seq_lens,
                    ),
                )
                for name, md in attn_metadata.items()
            }
        self._draft_md_cache.pop(id(chunk), None)

        num_tokens = input_ids.shape[0]
        # Like the loop-step program, the IndexShare variant must reuse the
        # installed rows rather than run the indexer, and its first trace
        # bakes skip_topk in for good. A no-op without IndexShare.
        # Strict try...finally ensures skip_topk never leaks to step 0.
        self._mtp_set_skip_topk(True)
        try:
            with (
                set_model_tag("eagle_head"),
                set_forward_context(
                    attn_metadata,
                    self.draft_vllm_config,
                    num_tokens=num_tokens,
                    num_tokens_across_dp=self.runner._dp_num_tokens_across_dp(
                        num_tokens
                    ),
                ),
                set_vllm_model_wrapper_context(
                    mesh=self.runner.mesh, vllm_config=self.draft_vllm_config
                ),
                small_all_reduce_op.mtp_fused_loop_scope(
                    bool(getattr(self._mtp_fused_loop, "allow_fused_uv_oproj", False))
                ),
            ):
                # The caller hands in fresh clones (propose) or its own
                # scratch (run_dp_dummy_draft); a second copy here would only
                # add one eager copy program per input per propose.
                input_ids_in = input_ids
                positions_in = positions
                hidden_states_in = hidden_states
                warm_attr = (
                    "_mtp_pass2_fused_loop_warm"
                    if pass2_md is not None
                    else "_mtp_fused_loop_warm"
                )
                if not getattr(self, warm_attr):
                    # The first call traces and compiles; like the loop-step
                    # program's, its outputs can carry symbolic sizes, so run it
                    # again compiled. The repeat rewrites the same KV entries;
                    # seq_lens is put back first because the program advanced it.
                    if shared_topk_indices is not None:
                        self._mtp_restore_topk([shared_topk_indices])
                    seq_lens_step1 = seq_lens.clone()
                    program(
                        input_ids_in.clone(),
                        positions_in.clone(),
                        hidden_states_in.clone(),
                        seq_lens,
                    )
                    seq_lens.copy_(seq_lens_step1)
                    setattr(self, warm_attr, True)
                if shared_topk_indices is not None:
                    # Eager, once per chunk, right before its program: the
                    # unrolled steps all read these rows and none writes the
                    # table.
                    self._mtp_restore_topk([shared_topk_indices])
                return program(
                    input_ids_in,
                    positions_in,
                    hidden_states_in,
                    seq_lens,
                )
        finally:
            self._mtp_set_skip_topk(False)

    def _build_mtp_kv_only_model(self) -> None:
        """Build pass 1 of the two-pass draft step 0, when asked for.

        `TPU_MTP_PREFILL_KV_ONLY_MIN_TOKENS` > 0 splits a large step 0 into a
        KV-only pass over every row (`MtpKvOnlyModel`) and the full layer on
        one row per request (see `_two_pass_step0`). Only a single-layer DSA
        MTP draft that owns its KV cache qualifies; PCP localizes the gather
        indices per rank, which pass 2's row selection does not model. A draft
        that does not qualify, or a program that cannot be built, keeps the
        single full pass.

        On a worker that never reads a draft (`_pass1_only_requested`), pass 1
        is all of draft step 0: it is built whatever
        `TPU_MTP_PREFILL_KV_ONLY_MIN_TOKENS` says, with the same refusals,
        and neither the two-pass gate nor pass 2's program applies.
        """
        self._mtp_kv_only_model = None
        self._mtp_kv_only_warm = False
        self._mtp_pass2_model = None
        self._mtp_pass2_model_warm = False
        self._mtp_kv_only_min_tokens = 0
        self._pass1_only = False
        pass1_only = self._pass1_only_requested()
        if envs.TPU_MTP_PREFILL_KV_ONLY_MIN_TOKENS <= 0 and not pass1_only:
            return
        reason = None
        if self.speculative_config.method != "mtp":
            reason = f"the draft method is {self.speculative_config.method!r}"
        elif self._draft_kv_shared:
            reason = "the draft reads the target's KV cache"
        elif self.runner._pcp_enabled:
            reason = "prefill context parallelism is on"
        elif self._dp_lockstep_sharded():
            # Same rule as _use_kv_only_two_pass: the idle ranks' replay of a
            # peer's draft trace (run_dp_dummy_draft) knows only the single
            # pass, so the program would never run.
            reason = "EP-DP lockstep replays the draft as the single pass"
        else:
            from vllm_torchtpu.spec_decode.mtp_kv_only import (
                kv_only_unsupported_reason,
            )

            reason = kv_only_unsupported_reason(self.draft_model)
        if reason is None:
            # kv_only_unsupported_reason refuses a missing draft.
            assert self.draft_model is not None
            try:
                from vllm_torchtpu.spec_decode.mtp_kv_only import MtpKvOnlyModel

                with (
                    set_model_tag("eagle_head"),
                    set_vllm_model_wrapper_context(
                        mesh=self.runner.mesh, vllm_config=self.draft_vllm_config
                    ),
                    set_current_vllm_config(self.draft_vllm_config),
                ):
                    self._mtp_kv_only_model = MtpKvOnlyModel(
                        vllm_config=self.draft_vllm_config,
                        # Pass 1 alone always traces the variant that returns
                        # k_pe, while the two-pass one may return eh_proj's
                        # output (`_return_hidden`). Its own compile prefix
                        # keeps either from loading the other's artifacts.
                        prefix=(
                            "mtp_pass1_only" if pass1_only else "mtp_prefill_kv_only"
                        ),
                        mtp=self.draft_model,
                        mesh=self.runner.mesh,
                    )
            except Exception as e:
                logger.warning("Could not build the MTP KV-only pass.", exc_info=True)
                reason = f"build failed ({type(e).__name__})"
        if reason is None and self._mtp_kv_only_model is not None:
            # Pass 1 reads the step-0 entries `_target_draft_attn_metadata`
            # keeps, which are the draft's attention layers only.
            names = set(self._mtp_kv_only_model.cache_layer_names())
            missing = names - (self._draft_attn_layer_names or set())
            if missing:
                reason = f"{sorted(missing)} are not draft attention layers"
                self._mtp_kv_only_model = None
        if reason is not None and pass1_only:
            logger.warning(
                "Pipeline-parallel prefill-only producer: the MTP draft cannot "
                "run its KV-only pass alone (%s), so the full draft layer runs "
                "and keeps its weights and programs in HBM.",
                reason,
            )
            return
        if reason is not None:
            logger.warning(
                "TPU_MTP_PREFILL_KV_ONLY_MIN_TOKENS=%d is set, but %s; draft "
                "step 0 keeps the single full pass.",
                envs.TPU_MTP_PREFILL_KV_ONLY_MIN_TOKENS,
                reason,
            )
            return
        if pass1_only:
            # Every token bucket of the draft's config, no gate.
            self._pass1_only = True
            logger.info(
                "MTP draft step 0 runs only its KV-only pass: no draft token is "
                "read on this worker, so the full draft layer never runs."
            )
            return
        min_tokens = envs.TPU_MTP_PREFILL_KV_ONLY_MIN_TOKENS
        max_loop_bucket = self._max_loop_bucket()
        if min_tokens <= max_loop_bucket:
            # A step 0 of at most `max_loop_bucket` tokens is also a loop-step
            # shape: the warmup's single-request specs at those sizes warm the
            # draft at p = T, while the multi-request batch warmup warms Pass 2
            # at every `_loop_bucket(r)` for `r in num_reqs_paddings`. Keep the
            # single pass only up to the largest loop bucket NOT covered by the
            # multi-request warmup (when `num_reqs_paddings` is unavailable,
            # preserve the conservative `max_loop_bucket + 1` floor).
            req_pads = getattr(self.runner, "num_reqs_paddings", None)
            if req_pads:
                warmed_loop_buckets = {
                    self._loop_bucket(1),
                    *(
                        self._loop_bucket(int(r))
                        for r in req_pads
                        if int(r) <= self.runner.max_num_reqs
                    ),
                }
                uncovered = [
                    p for p in self._loop_bucket_sizes() if p not in warmed_loop_buckets
                ]
                clamp_floor = max(uncovered) if uncovered else 0
            else:
                clamp_floor = max_loop_bucket
            if clamp_floor > 0 and min_tokens <= clamp_floor:
                logger.warning(
                    "TPU_MTP_PREFILL_KV_ONLY_MIN_TOKENS=%d is not above the largest "
                    "draft loop bucket (%d); the two-pass step 0 starts at %d tokens.",
                    min_tokens,
                    clamp_floor,
                    clamp_floor + 1,
                )
                min_tokens = clamp_floor + 1
        self._mtp_kv_only_min_tokens = min_tokens
        if (
            self._mtp_kv_only_model is not None
            and hasattr(self._mtp_kv_only_model, "_return_hidden")
            and self.draft_model is not None
            and hasattr(self.draft_vllm_config, "compilation_config")
            and hasattr(self.runner, "num_reqs_paddings")
        ):
            try:
                from vllm_torchtpu.spec_decode.mtp_kv_only import build_mtp_pass2_model

                pass2_vllm_config = copy.copy(self.draft_vllm_config)
                pass2_cc = copy.copy(self.draft_vllm_config.compilation_config)
                loop_sizes = self._loop_bucket_sizes()
                pass2_cc.compile_sizes = list(loop_sizes)
                pass2_vllm_config.compilation_config = pass2_cc
                allow_fused_uv_oproj = bool(loop_sizes) and max(loop_sizes) <= min(
                    small_all_reduce_op.fused_max_rows(),
                    small_all_reduce_op.fused_limit_m(),
                )
                with (
                    set_model_tag("eagle_head"),
                    set_vllm_model_wrapper_context(
                        mesh=self.runner.mesh, vllm_config=self.draft_vllm_config
                    ),
                    set_current_vllm_config(pass2_vllm_config),
                ):
                    self._mtp_pass2_model = build_mtp_pass2_model(
                        vllm_config=pass2_vllm_config,
                        prefix="mtp_pass2_eh_reuse",
                        mtp=self.draft_model,
                        allow_fused_uv_oproj=allow_fused_uv_oproj,
                    )
                self._mtp_kv_only_model._return_hidden = True
            except Exception:
                logger.warning(
                    "Could not build MTP Pass-2 eh-reuse program; Pass 2 keeps "
                    "the full draft step-0 program.",
                    exc_info=True,
                )
                self._mtp_pass2_model = None
                self._mtp_kv_only_model._return_hidden = False
        logger.info(
            "MTP draft step 0 of chunks with >= %d tokens runs a KV-only pass "
            "over every row, then the full layer on one row per request.",
            min_tokens,
        )

    def _max_loop_bucket(self) -> int:
        """The largest loop bucket p `_loop_bucket` can return."""
        from vllm_torchtpu.runner.tpu_runner import _get_padded_token_len

        runner = self.runner
        return _get_padded_token_len(runner.num_tokens_paddings, runner.max_num_reqs)

    def _pass1_only_requested(self) -> bool:
        """Whether this worker's drafter only has to write the MTP layer's
        caches (TPU_PP_MTP_PASS1_ONLY): a pipeline's last stage under
        TPU_PP_MTP_PREFILL_KV on a pure KV producer.

        There the runner hands the scheduler no draft, so no step verifies
        one, and the KV transfer carries the draft layer's KV and indexer-K
        entries for every prompt position, which is what pass 1 writes. The
        conditions pp_validation already enforces under PP (K = 1, a KV
        producer) are checked here too, so a later relaxation there cannot
        hand placeholders to a worker that reads drafts. kv_both is left out:
        it may decode a request itself. So are async scheduling and EP-DP
        lockstep, whose idle ranks replay the full layer.
        """
        # A bool on a real runner (`TPUModelRunner._pp_mtp_kv_only`).
        if getattr(self.runner, "_pp_mtp_kv_only", False) is not True:
            return False
        if not envs.TPU_PP_MTP_PASS1_ONLY:
            return False
        transfer = self.vllm_config.kv_transfer_config
        if not (
            self.speculative_config.num_speculative_tokens == 1
            and transfer is not None
            and transfer.is_kv_producer
            and not transfer.is_kv_consumer
            and not self.vllm_config.scheduler_config.async_scheduling
        ):
            return False
        if self.runner._dp_lockstep_enabled():
            logger.warning(
                "Pipeline-parallel prefill-only producer under EP-DP lockstep: "
                "the MTP draft keeps its full layer (idle ranks replay it)."
            )
            return False
        return True

    def set_draft_compile_sizes(self, sizes: list[int]) -> None:
        """Set the token buckets the draft's programs compile for.

        The runner adds pipeline-chunk buckets after the draft is loaded, but
        the draft compiles under its own copy of the compilation config, taken
        at load. Pass 1 is built on that same config, so it follows; pass 2's
        program keeps its own copy at the loop buckets.
        """
        self.draft_vllm_config.compilation_config.compile_sizes = list(sizes)

    def _use_kv_only_two_pass(
        self, chunk: DraftChunkInputs, num_tokens: int, num_rows: int
    ) -> bool:
        """Whether this chunk's step 0 takes the two-pass path.

        `num_tokens` is the chunk's padded step-0 token count and `num_rows`
        the per-request row bucket p. Host-side only, so every rank of a TP
        group, which sees the same scheduler output, decides the same way.
        """
        if self._mtp_kv_only_model is None:
            return False
        min_tokens = self._mtp_kv_only_min_tokens
        if min_tokens <= 0 or num_tokens < min_tokens or num_tokens <= num_rows:
            return False
        # EP-DP lockstep replays a peer's draft trace on idle ranks
        # (run_dp_dummy_draft), which only knows the single pass.
        if self._dp_lockstep_sharded():
            return False
        # Pass 2 derives its metadata from the target's own step-0 entries;
        # None for dummy chunks and chunks without them.
        return self._target_draft_attn_metadata(chunk) is not None

    def _chunk_loop_inputs(
        self,
        chunk: DraftChunkInputs,
        num_rejected: np.ndarray | torch.Tensor,
        chunk_index: int | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor]:
        """`(rejected_dev, query_start_loc, request_distribution)` of a chunk's
        one-query-per-request steps, built exactly as `propose` builds them for
        the loop steps, which then reuse these for a two-pass chunk.
        `chunk_index` keys the TPU_H2D_REUSE_STEADY uploads as `propose` does."""
        runner = self.runner
        knr = (
            runner.num_reqs_max_model_len
            if chunk.attn_ctx.use_max_model_len
            else runner.num_reqs_most_model_len
        )
        assert knr is not None
        rejected_dev = None
        if isinstance(num_rejected, torch.Tensor):
            rejected_dev = _maybe_pad_dim0(num_rejected, knr)
        elif num_rejected is not None and np.any(num_rejected):
            padded_nr = np.zeros(knr, dtype=np.int32)
            padded_nr[: chunk.num_reqs] = num_rejected.astype(np.int32, copy=False)
            rejected_dev = torch.from_numpy(padded_nr).to(runner.device)
        if (
            chunk_index is not None
            and envs.TPU_H2D_REUSE_STEADY
            and getattr(runner, "_h2d_reuse_on", True)
        ):
            query_start_loc, request_distribution = self._get_loop_attn_inputs(
                knr, chunk.num_reqs, runner.device
            )
            return rejected_dev, query_start_loc, request_distribution
        qsl_np = np.minimum(np.arange(knr + 1, dtype=np.int32), chunk.num_reqs)
        query_start_loc = torch.from_numpy(qsl_np).to(runner.device)
        request_distribution = torch.tensor(
            [chunk.num_reqs] * 3, dtype=torch.int32, device=runner.device
        )
        return rejected_dev, query_start_loc, request_distribution

    @staticmethod
    def _replace_target_md(
        target_md: dict[str, AttentionMetadata],
        seq_lens: torch.Tensor,
        query_start_loc: torch.Tensor,
        request_distribution: torch.Tensor,
    ) -> dict[str, AttentionMetadata]:
        replaced: dict[int, AttentionMetadata] = {}
        result = {}
        for name, md in target_md.items():
            if id(md) not in replaced:
                replaced[id(md)] = dataclasses.replace(
                    md,
                    # pyrefly: ignore[bad-argument-type]
                    seq_lens=seq_lens,
                    # pyrefly: ignore[bad-argument-type]
                    query_start_loc=query_start_loc,
                    # pyrefly: ignore[bad-argument-type]
                    request_distribution=request_distribution,
                )
            result[name] = replaced[id(md)]
        return result

    def _get_pass2_mixed_reqdist(
        self, num_reqs: int, device: torch.device
    ) -> torch.Tensor:
        """Cached `[0, 0, num_reqs]` request_distribution so Pass-2's 1-token
        indexer queries route to packed `StreamIdxTC-m` (`decode_pack=True`,
        `bkvp=16`) instead of slow `StreamIdxTC-d-bq_1-bkvp_2`."""
        cache = getattr(self, "_pass2_mixed_reqdist_cache", None)
        if cache is None:
            cache = {}
            self._pass2_mixed_reqdist_cache = cache
        key = (int(num_reqs), device)
        t = cache.get(key)
        if t is None:
            t = torch.tensor([0, 0, int(num_reqs)], dtype=torch.int32, device=device)
            cache[key] = t
        return t

    def _override_pass2_indexer_mixed(
        self,
        pass2_md: dict[str, AttentionMetadata],
        num_reqs: int,
    ) -> dict[str, AttentionMetadata]:
        """Route only the draft indexer layer in Pass 2 through `MODE_MIXED`
        (`[0, 0, num_reqs]`), matching upstream `verify_share.py:106-111`,
        while leaving the MLA layer on `[num_reqs, num_reqs, num_reqs]`."""
        device = getattr(self.runner, "device", None)
        if (
            not isinstance(device, torch.device)
            or device.type != "tpu"
            or not envs.TPU_STREAMIDX_DECODE_PACK
            or self._mtp_kv_only_model is None
            or not hasattr(self._mtp_kv_only_model, "cache_layer_names")
        ):
            return pass2_md
        _, idx_prefix = self._mtp_kv_only_model.cache_layer_names()
        if idx_prefix not in pass2_md:
            return pass2_md
        result = dict(pass2_md)
        result[idx_prefix] = dataclasses.replace(
            pass2_md[idx_prefix],
            # pyrefly: ignore[bad-argument-type]
            request_distribution=self._get_pass2_mixed_reqdist(num_reqs, device),
        )
        return result

    def _pass2_attn_metadata(
        self,
        chunk: DraftChunkInputs,
        target_md: dict[str, AttentionMetadata],
        num_rejected: np.ndarray | torch.Tensor,
        loop_inputs: tuple[torch.Tensor | None, torch.Tensor, torch.Tensor],
    ) -> dict[str, AttentionMetadata]:
        """Step-0 metadata narrowed to one query per request.

        Request r's query is the end of its accepted prefix, at position
        `seq_lens[r] - num_rejected[r] - 1`, so its seq_len is
        `seq_lens[r] - num_rejected[r]`: the causal window that row has in the
        full pass, rejected verify tail excluded. That is a loop step's
        metadata at `seq_lens_delta=0` (`_loop_step_attn_inputs`); block
        tables are unchanged.
        """
        rejected_dev, loop_qsl, loop_reqdist = loop_inputs
        seq_lens, query_start_loc, request_distribution = self._loop_step_attn_inputs(
            chunk,
            seq_lens_delta=0,
            num_rejected_np=(
                None if isinstance(num_rejected, torch.Tensor) else num_rejected
            ),
            num_rejected_dev=rejected_dev,
            loop_query_start_loc=loop_qsl,
            loop_request_distribution=loop_reqdist,
        )
        return self._replace_target_md(
            target_md, seq_lens, query_start_loc, request_distribution
        )

    @_static_shape_args
    @torch.compile(backend="tpu", fullgraph=True, dynamic=False)
    def _draft_gather_rows(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        hidden: torch.Tensor,
        indices: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Pass 2's inputs, one row per request, in one compiled region keyed
        # on (T, p) (see _draft_gather_carries for why it is compiled).
        pos = (
            torch.index_select(positions, 1, indices)
            if positions.ndim == 2
            else torch.index_select(positions, 0, indices)
        )
        return (
            torch.index_select(input_ids, 0, indices),
            pos,
            torch.index_select(hidden, 0, indices),
        )

    @staticmethod
    def _draft_gather_pass2_rows_impl(
        positions: torch.Tensor,
        eh_hidden: torch.Tensor,
        indices: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        pos = (
            torch.index_select(positions, 1, indices)
            if positions.ndim == 2
            else torch.index_select(positions, 0, indices)
        )
        return pos, torch.index_select(eh_hidden, 0, indices)

    @_static_shape_args
    @torch.compile(backend="tpu", fullgraph=True, dynamic=False)
    def _draft_gather_pass2_rows_tpu(
        self,
        positions: torch.Tensor,
        eh_hidden: torch.Tensor,
        indices: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self._draft_gather_pass2_rows_impl(positions, eh_hidden, indices)

    def _draft_gather_pass2_rows(
        self,
        positions: torch.Tensor,
        eh_hidden: torch.Tensor,
        indices: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if eh_hidden.device.type == "tpu" and not getattr(
            self.runner, "enforce_eager", False
        ):
            return self._draft_gather_pass2_rows_tpu(positions, eh_hidden, indices)
        return self._draft_gather_pass2_rows_impl(positions, eh_hidden, indices)

    @staticmethod
    def _draft_gather_pass2_rows_and_seq_lens_impl(
        positions: torch.Tensor,
        eh_hidden: torch.Tensor,
        indices: torch.Tensor,
        base_seq_lens: torch.Tensor,
        rejected_dev: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        pos = (
            torch.index_select(positions, 1, indices)
            if positions.ndim == 2
            else torch.index_select(positions, 0, indices)
        )
        return (
            pos,
            torch.index_select(eh_hidden, 0, indices),
            base_seq_lens - rejected_dev,
        )

    @_static_shape_args
    @torch.compile(backend="tpu", fullgraph=True, dynamic=False)
    def _draft_gather_pass2_rows_and_seq_lens_tpu(
        self,
        positions: torch.Tensor,
        eh_hidden: torch.Tensor,
        indices: torch.Tensor,
        base_seq_lens: torch.Tensor,
        rejected_dev: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self._draft_gather_pass2_rows_and_seq_lens_impl(
            positions, eh_hidden, indices, base_seq_lens, rejected_dev
        )

    def _draft_gather_pass2_rows_and_seq_lens(
        self,
        positions: torch.Tensor,
        eh_hidden: torch.Tensor,
        indices: torch.Tensor,
        base_seq_lens: torch.Tensor,
        rejected_dev: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if eh_hidden.device.type == "tpu" and not getattr(
            self.runner, "enforce_eager", False
        ):
            return self._draft_gather_pass2_rows_and_seq_lens_tpu(
                positions, eh_hidden, indices, base_seq_lens, rejected_dev
            )
        return self._draft_gather_pass2_rows_and_seq_lens_impl(
            positions, eh_hidden, indices, base_seq_lens, rejected_dev
        )

    def _two_pass_step0(
        self,
        chunk: DraftChunkInputs,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        target_hidden_states: torch.Tensor,
        gather_indices: torch.Tensor,
        num_rejected: np.ndarray | torch.Tensor,
        chunk_index: int | None = None,
        defer_pass2: bool = False,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        tuple[torch.Tensor | None, torch.Tensor, torch.Tensor],
    ]:
        """Draft step 0 of one chunk as KV-only pass + per-request full pass.

        Returns the `[p]` carries `(last_hidden, hidden, positions)` the
        single pass would gather at `gather_indices`, and the chunk's
        one-query-per-request inputs for the loop steps to reuse.

        Pass 1 writes the MTP KV and indexer-K entries of every row with the
        target's step-0 metadata, through the writers the full pass uses.
        Pass 2 runs the draft's own step-0 program (indexer on) on the rows at
        `gather_indices` with `_pass2_attn_metadata`; each of those rows
        attends to exactly the cache window it has in the single pass, which
        pass 1 has just filled, and rewrites its own entries with the same
        values. The other rows' outputs are never read, so they are not
        computed.

        `defer_pass2`: leave pass 2 to the fused loop program built with it
        (`_mtp_pass2_fused_loop`). Then both carries are pass 2's input rows,
        and `_last_pass2_md` holds the metadata pass 2 runs with; it stays
        None when pass 2 ran here.
        """
        assert self._mtp_kv_only_model is not None
        self._last_pass2_seq_lens = None
        self._last_pass2_md = None
        runner = self.runner
        target_md = self._target_draft_attn_metadata(chunk)
        assert target_md is not None
        num_tokens = input_ids.shape[0]
        use_pass2_fast = getattr(self, "_mtp_pass2_model", None) is not None and bool(
            getattr(self._mtp_kv_only_model, "_return_hidden", False)
        )
        with (
            set_model_tag("eagle_head"),
            set_forward_context(
                target_md,
                self.draft_vllm_config,
                num_tokens=num_tokens,
                num_tokens_across_dp=runner._dp_num_tokens_across_dp(num_tokens),
            ),
            set_vllm_model_wrapper_context(
                mesh=runner.mesh, vllm_config=self.draft_vllm_config
            ),
        ):
            if use_pass2_fast:
                if not getattr(self, "_mtp_kv_only_warm", False):
                    self._mtp_kv_only_model(input_ids, positions, target_hidden_states)
                    self._mtp_kv_only_warm = True
                eh_hidden = self._mtp_kv_only_model(
                    input_ids, positions, target_hidden_states
                )
            else:
                self._mtp_kv_only_model(input_ids, positions, target_hidden_states)

        loop_inputs = self._chunk_loop_inputs(chunk, num_rejected, chunk_index)
        if use_pass2_fast:
            rejected_dev, loop_qsl, loop_reqdist = loop_inputs
            if (
                rejected_dev is not None
                and rejected_dev.shape == chunk.attn_ctx.seq_lens.shape
            ):
                rows_positions, rows_eh_hidden, pass2_seq_lens = (
                    self._draft_gather_pass2_rows_and_seq_lens(
                        positions,
                        eh_hidden,
                        gather_indices,
                        chunk.attn_ctx.seq_lens,
                        rejected_dev,
                    )
                )
                self._last_pass2_seq_lens = pass2_seq_lens
                pass2_md = self._replace_target_md(
                    target_md, pass2_seq_lens, loop_qsl, loop_reqdist
                )
            else:
                rows_positions, rows_eh_hidden = self._draft_gather_pass2_rows(
                    positions, eh_hidden, gather_indices
                )
                pass2_md = self._pass2_attn_metadata(
                    chunk, target_md, num_rejected, loop_inputs
                )
                self._last_pass2_seq_lens = next(iter(pass2_md.values())).seq_lens
            pass2_md = self._override_pass2_indexer_mixed(pass2_md, chunk.num_reqs)
            if defer_pass2:
                self._last_pass2_md = pass2_md
                return rows_eh_hidden, rows_eh_hidden, rows_positions, loop_inputs
            num_rows = gather_indices.shape[0]
            self._mtp_set_skip_topk(False)
            assert self._mtp_pass2_model is not None
            with (
                set_model_tag("eagle_head"),
                set_forward_context(
                    pass2_md,
                    self.draft_vllm_config,
                    num_tokens=num_rows,
                    num_tokens_across_dp=runner._dp_num_tokens_across_dp(num_rows),
                ),
                set_vllm_model_wrapper_context(
                    mesh=runner.mesh, vllm_config=self.draft_vllm_config
                ),
                small_all_reduce_op.mtp_fused_loop_scope(
                    bool(getattr(self._mtp_pass2_model, "allow_fused_uv_oproj", False))
                ),
            ):
                if not getattr(self, "_mtp_pass2_model_warm", False):
                    self._mtp_pass2_model(rows_eh_hidden, rows_positions)
                    self._mtp_pass2_model_warm = True
                out = self._mtp_pass2_model(rows_eh_hidden, rows_positions)
            last_hidden, hidden = self._unwrap_model_out(out)
            return last_hidden, hidden, rows_positions, loop_inputs

        rows_ids, rows_positions, rows_hidden = self._draft_gather_rows(
            input_ids, positions, target_hidden_states, gather_indices
        )
        pass2_md = self._pass2_attn_metadata(
            chunk, target_md, num_rejected, loop_inputs
        )
        pass2_md = self._override_pass2_indexer_mixed(pass2_md, chunk.num_reqs)
        last_hidden, hidden = self._forward_draft(
            chunk=chunk,
            input_ids=rows_ids,
            positions=rows_positions,
            target_hidden_states=rows_hidden,
            step_idx=0,
            seq_lens_delta=0,
            num_rejected_np=None,
            num_tokens_padded=gather_indices.shape[0],
            attn_metadata=pass2_md,
        )
        return last_hidden, hidden, rows_positions, loop_inputs

    def _draft_model_for_step(self, step_idx: int) -> torch.nn.Module:
        """The compiled program draft step `step_idx` runs.

        Without IndexShare that is always the draft itself. With it, step 0
        runs the draft (indexer on) and steps 1+ the loop-step program
        (indexer off). `skip_topk` is set before every call, but it only
        matters on each program's first run, when it gets baked in.
        """
        loop_step = step_idx > 0
        self._mtp_set_skip_topk(loop_step)
        if self._mtp_loop_model is None:
            # pyrefly: ignore[bad-return]
            return self.draft_model
        # pyrefly: ignore[bad-return]
        return self._mtp_loop_model if loop_step else self.draft_model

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
        if envs.TPU_MTP_TOPK_INPLACE:
            # The snapshot alone: every loop step restores these rows before
            # it reads the table (separate path, fused program, and the fused
            # path's per-chunk fallback), so the compaction write into the
            # table would only be overwritten -- and on TPU it is a functional
            # whole-table copy. Same rows: buf[:n] = buf[idx] then
            # buf[:n].clone() equals buf[idx] (the right side is read first).
            return [buf[gather_indices] for buf in self._mtp_topk_buffers]
        self.draft_model.model.compact_topk_indices(gather_indices)
        num_rows = gather_indices.shape[0]
        return [buf[:num_rows].clone() for buf in self._mtp_topk_buffers]

    def _topk_row_ids(self, n: int) -> torch.Tensor:
        """Device int32 [0, n): the rows a restore writes (cached per n)."""
        cache = self.__dict__.setdefault("_topk_row_ids_cache", {})
        ids = cache.get(n)
        if ids is None:
            ids = torch.arange(n, dtype=torch.int32).to(self.runner.device)
            cache[n] = ids
        return ids

    def _mtp_save_topk(self, num_rows: int) -> list[torch.Tensor]:
        """Snapshot step 0's top-k rows when they are already one per request
        (the two-pass step 0's pass 2): `_mtp_compact_and_save` without the
        compaction."""
        return [buf[:num_rows].clone() for buf in self._mtp_topk_buffers]

    def _mtp_restore_topk(self, saved: list[torch.Tensor]) -> None:
        """Put this chunk's step-0 rows back at the front before its forward."""
        if envs.TPU_MTP_TOPK_INPLACE:
            from vllm_torchtpu.kernels.partial_kv_update import pallas_index_copy_

            for buf, rows in zip(self._mtp_topk_buffers, saved):
                # In place, O(rows): the eager slice assignment below copies
                # the whole table.
                pallas_index_copy_(buf, self._topk_row_ids(rows.shape[0]), rows)
            return
        for buf, rows in zip(self._mtp_topk_buffers, saved):
            buf[: rows.shape[0]] = rows

    def _precompile_topk_restore(self) -> None:
        """Warm the in-place restore at every loop bucket (TPU_MTP_TOPK_INPLACE),
        so a propose never compiles it. Writes the rows the table already
        holds, so its contents do not change."""
        if not (envs.TPU_MTP_TOPK_INPLACE and self._share_mtp_indices):
            return
        runner = self.runner
        sizes = self._loop_bucket_sizes()
        with runner._precompile_timed("drafter top-k restore"):
            for n in sizes:
                saved = [buf[:n].clone() for buf in self._mtp_topk_buffers]
                self._mtp_restore_topk(saved)
                synchronize_tensors(list(self._mtp_topk_buffers))
                logger.info("  -- drafter top-k restore rows: %d", n)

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
        if envs.VLLM_TPU_BLOCK_MAJOR_KV:
            raise NotImplementedError(
                "Cross-model KV-sharing speculative decoding (Gemma-4 MTP) "
                "requires skip_kv_update, which the block-major KV bundle "
                "does not implement. Unset VLLM_TPU_BLOCK_MAJOR_KV."
            )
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

    def _load_draft_model(self) -> None:
        logger.info("Loading %s draft model...", self.speculative_config.method)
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
        draft_compilation_config.inductor_compile_config = copy.copy(
            self.vllm_config.compilation_config.inductor_compile_config
        )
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
        ):
            self.draft_model = model_loader.load_model(
                vllm_config=self.draft_vllm_config,
                model_config=draft_model_config,
            )

    def _validate_pcp_draft_model(self, draft_attn_layer_names: set[str]) -> None:
        """Validate draft KV-cache capabilities known only after model load."""
        kv_cache_specs = self.runner.get_kv_cache_spec()
        for layer_name in sorted(draft_attn_layer_names):
            spec = kv_cache_specs.get(layer_name)
            if not isinstance(spec, FullAttentionSpec):
                raise NotImplementedError(
                    "PCP MTP draft requires FullAttentionSpec for layer "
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
    @torch.compile(backend="tpu", fullgraph=True, dynamic=False)
    def _draft_propose_token(self, hidden: torch.Tensor) -> torch.Tensor:
        # Draft lm-head + greedy argmax, wrapped in one torch.compile region
        # keyed on input shape only (mirrors the target's compute_selected_logits).
        # Run raw, compute_logits + argmax + the int32 cast are eager ops the
        # torch-tpu DEFER_AND_FUSE path fuses with per-step-varying neighbors in
        # the K-step propose loop -> a fresh fused program per context. Enclosing
        # them makes a fixed, bucketed program per [n, hidden] shape.
        assert self.draft_model is not None
        d2t = getattr(self.draft_model, "draft_id_to_target_id", None)
        if d2t is None:
            # No draft->target mapping table. Upstream compute_logits then asserts
            # the head is already target-vocab-width, so plain argmax yields
            # target ids.
            if self._vocab_parallel_argmax is not None:
                return draft_propose_token_vp(
                    self.draft_model,
                    hidden,
                    self._vocab_parallel_argmax,
                )
            return (
                self.draft_model.compute_logits(hidden).argmax(dim=-1).to(torch.int32)
            )
        draft_id = self.draft_model.logits_processor(
            self.draft_model.lm_head, hidden
        ).argmax(dim=-1)
        return (draft_id + d2t[draft_id]).to(torch.int32)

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

    @staticmethod
    def _draft_gather_carries_and_seq_lens_impl(
        hidden: torch.Tensor,
        positions: torch.Tensor,
        last_hidden: torch.Tensor,
        indices: torch.Tensor,
        base_seq_lens: torch.Tensor,
        rejected_dev: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        pos_carry = (
            torch.index_select(positions, 1, indices)
            if positions.ndim == 2
            else torch.index_select(positions, 0, indices)
        )
        return (
            torch.index_select(hidden, 0, indices),
            pos_carry,
            torch.index_select(last_hidden, 0, indices),
            base_seq_lens - rejected_dev,
        )

    @_static_shape_args
    @torch.compile(backend="tpu", fullgraph=True, dynamic=False)
    def _draft_gather_carries_and_seq_lens_tpu(
        self,
        hidden: torch.Tensor,
        positions: torch.Tensor,
        last_hidden: torch.Tensor,
        indices: torch.Tensor,
        base_seq_lens: torch.Tensor,
        rejected_dev: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return self._draft_gather_carries_and_seq_lens_impl(
            hidden, positions, last_hidden, indices, base_seq_lens, rejected_dev
        )

    def _draft_gather_carries_and_seq_lens(
        self,
        hidden: torch.Tensor,
        positions: torch.Tensor,
        last_hidden: torch.Tensor,
        indices: torch.Tensor,
        base_seq_lens: torch.Tensor,
        rejected_dev: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if hidden.device.type == "tpu" and not getattr(
            self.runner, "enforce_eager", False
        ):
            return self._draft_gather_carries_and_seq_lens_tpu(
                hidden, positions, last_hidden, indices, base_seq_lens, rejected_dev
            )
        return self._draft_gather_carries_and_seq_lens_impl(
            hidden, positions, last_hidden, indices, base_seq_lens, rejected_dev
        )

    def _can_fuse_topk_carry_gather(self) -> bool:
        return (
            bool(self._share_mtp_indices)
            and bool(envs.TPU_MTP_TOPK_INPLACE)
            and len(self._mtp_topk_buffers) == 1
            and self.runner.device.type == "tpu"
            and not getattr(self.runner, "enforce_eager", False)
        )

    @staticmethod
    def _draft_gather_carries_seq_lens_and_topk_impl(
        hidden: torch.Tensor,
        positions: torch.Tensor,
        last_hidden: torch.Tensor,
        indices: torch.Tensor,
        base_seq_lens: torch.Tensor,
        rejected_dev: torch.Tensor,
        topk_buf: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        pos_carry = (
            torch.index_select(positions, 1, indices)
            if positions.ndim == 2
            else torch.index_select(positions, 0, indices)
        )
        return (
            torch.index_select(hidden, 0, indices),
            pos_carry,
            torch.index_select(last_hidden, 0, indices),
            base_seq_lens - rejected_dev,
            torch.index_select(topk_buf, 0, indices),
        )

    @_static_shape_args
    @torch.compile(backend="tpu", fullgraph=True, dynamic=False)
    def _draft_gather_carries_seq_lens_and_topk_tpu(
        self,
        hidden: torch.Tensor,
        positions: torch.Tensor,
        last_hidden: torch.Tensor,
        indices: torch.Tensor,
        base_seq_lens: torch.Tensor,
        rejected_dev: torch.Tensor,
        topk_buf: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return self._draft_gather_carries_seq_lens_and_topk_impl(
            hidden,
            positions,
            last_hidden,
            indices,
            base_seq_lens,
            rejected_dev,
            topk_buf,
        )

    def _draft_gather_carries_seq_lens_and_topk(
        self,
        hidden: torch.Tensor,
        positions: torch.Tensor,
        last_hidden: torch.Tensor,
        indices: torch.Tensor,
        base_seq_lens: torch.Tensor,
        rejected_dev: torch.Tensor,
        topk_buf: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if hidden.device.type == "tpu" and not getattr(
            self.runner, "enforce_eager", False
        ):
            return self._draft_gather_carries_seq_lens_and_topk_tpu(
                hidden,
                positions,
                last_hidden,
                indices,
                base_seq_lens,
                rejected_dev,
                topk_buf,
            )
        return self._draft_gather_carries_seq_lens_and_topk_impl(
            hidden,
            positions,
            last_hidden,
            indices,
            base_seq_lens,
            rejected_dev,
            topk_buf,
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

    @_static_shape_args
    @torch.compile(backend="tpu", fullgraph=True, dynamic=False)
    def _draft_seed_input_ids(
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

    def _get_int32_scalar(self, val: int, device: torch.device) -> torch.Tensor:
        cache = getattr(self, "_int32_scalar_cache", None)
        if cache is None:
            cache = {}
            self._int32_scalar_cache = cache
        key = (int(val), device)
        t = cache.get(key)
        if t is None:
            t = torch.tensor(int(val), dtype=torch.int32, device=device)
            cache[key] = t
        return t

    def _get_loop_attn_inputs(
        self, knr: int, num_reqs: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cache = getattr(self, "_loop_attn_inputs_cache", None)
        if cache is None:
            cache = {}
            self._loop_attn_inputs_cache = cache
        key = (int(knr), int(num_reqs), device)
        hit = cache.get(key)
        if hit is not None:
            return hit
        qsl_np = np.minimum(np.arange(knr + 1, dtype=np.int32), num_reqs)
        qsl = torch.from_numpy(qsl_np).to(device, non_blocking=True)
        reqdist = torch.tensor(
            [num_reqs, num_reqs, num_reqs], dtype=torch.int32, device=device
        )
        out = (qsl, reqdist)
        cache[key] = out
        return out

    @staticmethod
    def _draft_async_prepare_and_seed_impl(
        input_ids: torch.Tensor,
        next_tokens: torch.Tensor,
        draft_lengths: torch.Tensor,
        query_start_loc: torch.Tensor,
        num_reqs_dev: torch.Tensor,
        p: int,
        pad_rejected_to: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        T = input_ids.shape[0]
        R = next_tokens.shape[0]
        req_idx = torch.arange(R, dtype=torch.int32, device=input_ids.device)
        active = req_idx < num_reqs_dev

        num_valid = (next_tokens != INVALID_TOKEN_ID).sum(dim=1).clamp(min=1)
        last_valid_col = (num_valid - 1).to(torch.int64)
        next_token_ids = (
            next_tokens.gather(1, last_valid_col.unsqueeze(1))
            .squeeze(1)
            .to(input_ids.dtype)
        )

        num_draft_i64 = draft_lengths.to(torch.int64)
        accepted_drafts = torch.minimum(
            (num_valid - 1).clamp(min=0).to(torch.int64), num_draft_i64
        )
        raw_rejected = (num_draft_i64 - accepted_drafts).to(torch.int32)
        num_rejected_r = torch.where(active, raw_rejected, 0)

        qsl_end = query_start_loc[1 : R + 1].to(torch.int64)
        raw_lti = (qsl_end - 1 - num_rejected_r.to(torch.int64)).clamp(min=0)
        lti_r = torch.where(active, raw_lti, 0)

        if T > 1:
            shifted_pad = torch.cat(
                (input_ids[1:], input_ids[-1:], input_ids[-1:]), dim=0
            )
        else:
            shifted_pad = torch.cat((input_ids, input_ids), dim=0)
        scatter_idx = torch.where(active, lti_r, torch.full_like(lti_r, T))
        seeded_input_ids = shifted_pad.index_put((scatter_idx,), next_token_ids)[:T]

        if p <= R:
            gather_indices = lti_r[:p]
        else:
            gather_indices = torch.nn.functional.pad(lti_r, (0, p - R))

        if pad_rejected_to <= R:
            num_rejected_out = num_rejected_r[:pad_rejected_to]
        else:
            num_rejected_out = torch.nn.functional.pad(
                num_rejected_r, (0, pad_rejected_to - R)
            )
        return seeded_input_ids, gather_indices, num_rejected_out

    @_static_shape_args
    @torch.compile(backend="tpu", fullgraph=True, dynamic=False)
    def _draft_async_prepare_and_seed_tpu(
        self,
        input_ids: torch.Tensor,
        next_tokens: torch.Tensor,
        draft_lengths: torch.Tensor,
        query_start_loc: torch.Tensor,
        num_reqs_dev: torch.Tensor,
        p: int,
        pad_rejected_to: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self._draft_async_prepare_and_seed_impl(
            input_ids,
            next_tokens,
            draft_lengths,
            query_start_loc,
            num_reqs_dev,
            p,
            pad_rejected_to,
        )

    def _draft_async_prepare_and_seed(
        self,
        input_ids: torch.Tensor,
        next_tokens: torch.Tensor,
        draft_lengths: torch.Tensor,
        query_start_loc: torch.Tensor,
        num_reqs_dev: torch.Tensor,
        p: int,
        pad_rejected_to: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if input_ids.device.type == "tpu" and not getattr(
            self.runner, "enforce_eager", False
        ):
            return self._draft_async_prepare_and_seed_tpu(
                input_ids,
                next_tokens,
                draft_lengths,
                query_start_loc,
                num_reqs_dev,
                p,
                pad_rejected_to,
            )
        return self._draft_async_prepare_and_seed_impl(
            input_ids,
            next_tokens,
            draft_lengths,
            query_start_loc,
            num_reqs_dev,
            p,
            pad_rejected_to,
        )

    @_static_shape_args
    @torch.compile(backend="tpu", fullgraph=True, dynamic=False)
    def _draft_stack_tokens_tpu(self, *toks: torch.Tensor) -> torch.Tensor:
        return torch.stack(toks, dim=1)

    def _draft_stack_tokens(self, toks: list[torch.Tensor]) -> torch.Tensor:
        if (
            toks
            and toks[0].device.type == "tpu"
            and not getattr(self.runner, "enforce_eager", False)
        ):
            return self._draft_stack_tokens_tpu(*toks)
        return torch.stack(toks, dim=1)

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
        self._mtp_set_skip_topk(False)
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
        if getattr(self, "_pass1_only", False):
            return self._propose_pass1_only(
                chunks,
                sampled_token_ids,
                discard_sampled_tokens_req_indices,
                num_rejected_tokens_np,
                scheduler_output,
                next_tokens_per_chunk,
                device_seed,
                return_device,
            )
        # First pass, per chunk — mirrors the target's chunked verify forward.
        # _prepare_draft_inputs returns last_token_indices padded to the chunk's
        # loop bucket p, so the per-request gathers/carries below are
        # bucket-shaped (constant) and don't recompile as num_reqs shrinks. Each
        # chunk's drafts stay [p]-shaped through the loop; we slice to the real
        # num_reqs only once at the end.
        hidden_carry_per_chunk = []
        positions_carry_per_chunk = []
        last_hidden_carry_per_chunk: list[torch.Tensor] = []
        step0_seq_lens_per_chunk: list[torch.Tensor | None] = []
        rejected_per_chunk = []
        # The same counts as host arrays for the draft metadata builds; None
        # when async, where they stay on device.
        rejected_np_per_chunk: list[np.ndarray | None] = []
        uses_aux_hidden_state = self._draft_uses_aux_hidden_state()
        draft_tokens_per_chunk = []
        fused_stacked_per_chunk: dict[int, torch.Tensor] = {}
        is_async = next_tokens_per_chunk is not None
        fused_include_step0 = (
            K > 1
            and self._mtp_fused_loop is not None
            and self._mtp_fused_indexshare == self._share_mtp_indices
            and not runner._dp_lockstep_enabled()
            and bool(getattr(self._mtp_fused_loop, "include_step0_head", False))
        )
        # IndexShare: each chunk's step-0 top-k rows, saved right after its
        # compaction (see _mtp_compact_and_save).
        saved_topk_per_chunk: list[list[torch.Tensor]] = []
        # Two-pass chunks (TPU_MTP_PREFILL_KV_ONLY_MIN_TOKENS): the
        # one-query-per-request inputs pass 2 built, reused by the loop steps.
        pass2_loop_inputs: dict[int, tuple] = {}
        # Chunks whose pass 2 runs in the fused loop program: its metadata.
        deferred_pass2_md: dict[int, dict] = {}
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
                    target_hidden_states = chunk.hidden_states

            chunk_knr = None
            if is_async:
                chunk_knr = (
                    getattr(runner, "num_reqs_max_model_len", None)
                    if chunk.attn_ctx.use_max_model_len
                    else getattr(runner, "num_reqs_most_model_len", None)
                )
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
                    pad_rejected_to=chunk_knr,
                )
            )
            rejected_per_chunk.append(num_rejected)
            rejected_np_per_chunk.append(
                None if isinstance(num_rejected, torch.Tensor) else num_rejected
            )
            is_default_layout = (
                getattr(chunk.sequence_layout_plan, "descriptor", None)
                == DEFAULT_SEQUENCE_LAYOUT_DESCRIPTOR
            )
            if self._use_kv_only_two_pass(
                chunk, input_ids.shape[0], last_token_indices.shape[0]
            ):
                # TPU_MTP_PREFILL_KV_ONLY_MIN_TOKENS: KV-only pass over every
                # row, then the full layer on the per-request rows only; its
                # outputs are already the [p] carries.
                if is_default_layout:
                    owner_mask = last_token_indices
                    safe_gather_indices = last_token_indices
                else:
                    owner_mask = last_token_indices.ge(0)
                    safe_gather_indices = last_token_indices.clamp_min(0)
                num_rows = safe_gather_indices.shape[0]
                (
                    last_hidden_carry,
                    hidden_carry,
                    positions_carry,
                    pass2_loop_inputs[ci],
                ) = self._two_pass_step0(
                    chunk=chunk,
                    input_ids=input_ids,
                    positions=positions,
                    target_hidden_states=target_hidden_states,
                    gather_indices=safe_gather_indices,
                    num_rejected=num_rejected,
                    chunk_index=ci,
                    defer_pass2=(
                        self._mtp_pass2_fused_loop is not None
                        and fused_include_step0
                        and len(chunks) == 1
                        and is_default_layout
                        and bool(self._mtp_topk_buffers)
                        and num_rows <= self._mtp_topk_buffers[0].shape[0]
                        and (
                            self._mtp_fused_loop_sizes is None
                            or num_rows in self._mtp_fused_loop_sizes
                        )
                    ),
                )
                if self._last_pass2_md is not None:
                    deferred_pass2_md[ci] = self._last_pass2_md
                if self._share_mtp_indices:
                    # Single-chunk two-pass step 0 already wrote Pass 2's
                    # [p, index_topk] rows into _mtp_topk_buffers[:p] and no
                    # other chunk or DP pad overwrites them before steps 1..K-1.
                    if (
                        len(chunks) == 1
                        and not runner._dp_lockstep_enabled()
                        and bool(self._mtp_topk_buffers)
                        and all(
                            safe_gather_indices.shape[0] <= b.shape[0]
                            for b in self._mtp_topk_buffers
                        )
                    ):
                        saved_topk_per_chunk.append(None)
                    else:
                        # Pass 2 wrote one top-k row per request, in order.
                        saved_topk_per_chunk.append(
                            self._mtp_save_topk(safe_gather_indices.shape[0])
                        )
                last_hidden_carry = (
                    chunk.sequence_layout_plan.aggregate_request_aligned_tensor(
                        last_hidden_carry, owner_mask
                    )
                )
                hidden_carry_per_chunk.append(hidden_carry)
                positions_carry_per_chunk.append(positions_carry)
                last_hidden_carry_per_chunk.append(last_hidden_carry)
                step0_seq_lens_per_chunk.append(
                    getattr(self, "_last_pass2_seq_lens", None)
                )
                if fused_include_step0:
                    draft_tokens_per_chunk.append([])
                else:
                    with set_model_tag("eagle_head"):
                        draft_tokens_per_chunk.append(
                            [self._draft_propose_token(last_hidden_carry)]
                        )
                continue
            last_hidden, hidden = self._forward_draft(
                chunk=chunk,
                input_ids=input_ids,
                positions=positions,
                target_hidden_states=target_hidden_states,
                step_idx=0,
                seq_lens_delta=0,
                num_rejected_np=rejected_np_per_chunk[ci],
                num_tokens_padded=input_ids.shape[0],
            )
            # [p, h] / [p] carries + first-pass draft token, computed in compiled
            # regions (the three gathers, then lm-head+argmax) so torch-tpu's
            # eager DEFER_AND_FUSE path can't fuse them into per-context programs.
            if is_default_layout:
                owner_mask = last_token_indices
                safe_gather_indices = last_token_indices
            else:
                owner_mask = last_token_indices.ge(0)
                safe_gather_indices = last_token_indices.clamp_min(0)
            fuse_carry_and_seq = (
                fused_include_step0
                and is_async
                and isinstance(num_rejected, torch.Tensor)
                and num_rejected.shape == chunk.attn_ctx.seq_lens.shape
            )
            if fuse_carry_and_seq and self._can_fuse_topk_carry_gather():
                (
                    hidden_carry,
                    positions_carry,
                    last_hidden_carry,
                    step0_sl,
                    saved_topk0,
                ) = self._draft_gather_carries_seq_lens_and_topk(
                    hidden,
                    positions,
                    last_hidden,
                    safe_gather_indices,
                    chunk.attn_ctx.seq_lens,
                    num_rejected,
                    self._mtp_topk_buffers[0],
                )
                saved_topk_per_chunk.append([saved_topk0])
                step0_seq_lens_per_chunk.append(step0_sl)
            else:
                if self._share_mtp_indices:
                    # Clamped, not raw: a PCP-localized index is -1 for a row this
                    # rank does not own, and -1 would wrap to the buffer's last row.
                    saved_topk_per_chunk.append(
                        self._mtp_compact_and_save(safe_gather_indices)
                    )
                if fuse_carry_and_seq:
                    (
                        hidden_carry,
                        positions_carry,
                        last_hidden_carry,
                        step0_sl,
                    ) = self._draft_gather_carries_and_seq_lens(
                        hidden,
                        positions,
                        last_hidden,
                        safe_gather_indices,
                        chunk.attn_ctx.seq_lens,
                        num_rejected,
                    )
                    step0_seq_lens_per_chunk.append(step0_sl)
                else:
                    hidden_carry, positions_carry, last_hidden_carry = (
                        self._draft_gather_carries(
                            hidden, positions, last_hidden, safe_gather_indices
                        )
                    )
                    step0_seq_lens_per_chunk.append(None)
            last_hidden_carry = (
                chunk.sequence_layout_plan.aggregate_request_aligned_tensor(
                    last_hidden_carry, owner_mask
                )
            )
            hidden_carry_per_chunk.append(hidden_carry)
            positions_carry_per_chunk.append(positions_carry)
            last_hidden_carry_per_chunk.append(last_hidden_carry)
            if fused_include_step0:
                draft_tokens_per_chunk.append([])
            else:
                with set_model_tag("eagle_head"):
                    draft_tokens_per_chunk.append(
                        [self._draft_propose_token(last_hidden_carry)]
                    )

        # EP-DP lockstep: a rank with fewer chunks than the step's coordinated
        # bound pads with dummy chunks. Collectives pair across ranks in
        # emission order, so each draft step's padding runs right after this
        # rank's real chunks for that step, never all at the end.
        num_dp_pad_chunks = self._dp_padding_chunks(len(chunks))
        dp_dummy = self._build_dp_dummy_draft() if num_dp_pad_chunks else None

        def pad_dp_draft_step(step: int) -> None:
            if dp_dummy is not None:
                for _ in range(num_dp_pad_chunks):
                    self._dp_dummy_draft_step(dp_dummy, step)

        pad_dp_draft_step(0)

        if K > 1:
            # Loop steps: uniform decode shape, one query per request. The
            # carries are already padded to the chunk's bucket p, so the loop
            # draft forward hits a precompiled trace with no per-num_reqs
            # recompile.
            padded_nr_per_chunk = [self._loop_bucket(c.num_reqs) for c in chunks]
            loop_hidden = [
                _maybe_pad_dim0(h, p)
                for h, p in zip(hidden_carry_per_chunk, padded_nr_per_chunk)
            ]
            loop_positions = [
                _maybe_pad_dim1(pos, p)
                if (runner.uses_mrope and pos.ndim == 2)
                else _maybe_pad_dim0(pos, p)
                for pos, p in zip(positions_carry_per_chunk, padded_nr_per_chunk)
            ]
            # Per-chunk rejected count padded to kernel_num_reqs so the loop's
            # seq_lens subtraction is full-length (constant) — no per-num_reqs
            # recompile. Sync pads on the host (free, reused across the K-1 loop
            # steps); async pads the device tensor.
            rejected_dev_per_chunk = []
            for ci, (c, nr) in enumerate(zip(chunks, rejected_per_chunk)):
                if ci in pass2_loop_inputs:
                    rejected_dev_per_chunk.append(pass2_loop_inputs[ci][0])
                    continue
                knr = (
                    runner.num_reqs_max_model_len
                    if c.attn_ctx.use_max_model_len
                    else runner.num_reqs_most_model_len
                )
                assert knr is not None
                if is_async:
                    rejected_dev_per_chunk.append(
                        _maybe_pad_dim0(nr, knr) if nr is not None else None
                    )
                elif nr is not None and np.any(nr):
                    padded_nr = np.zeros(knr, dtype=np.int32)
                    padded_nr[: c.num_reqs] = nr.astype(np.int32, copy=False)
                    rejected_dev_per_chunk.append(
                        torch.from_numpy(padded_nr).to(runner.device)
                    )
                else:
                    rejected_dev_per_chunk.append(None)
            # Loop-step query_start_loc and request_distribution depend only on
            # num_reqs (not the step), so build them once per chunk instead of
            # rebuilding (with an H2D) on every one of the K-1 steps.
            loop_qsl_per_chunk = []
            loop_reqdist_per_chunk = []
            for ci, c in enumerate(chunks):
                if ci in pass2_loop_inputs:
                    loop_qsl_per_chunk.append(pass2_loop_inputs[ci][1])
                    loop_reqdist_per_chunk.append(pass2_loop_inputs[ci][2])
                    continue
                knr = (
                    runner.num_reqs_max_model_len
                    if c.attn_ctx.use_max_model_len
                    else runner.num_reqs_most_model_len
                )
                assert knr is not None
                if envs.TPU_H2D_REUSE_STEADY and getattr(runner, "_h2d_reuse_on", True):
                    qsl_dev, reqdist_dev = self._get_loop_attn_inputs(
                        knr, c.num_reqs, runner.device
                    )
                    loop_qsl_per_chunk.append(qsl_dev)
                    loop_reqdist_per_chunk.append(reqdist_dev)
                    continue
                qsl_np = np.minimum(np.arange(knr + 1, dtype=np.int32), c.num_reqs)
                loop_qsl_per_chunk.append(torch.from_numpy(qsl_np).to(runner.device))
                loop_reqdist_per_chunk.append(
                    torch.tensor(
                        [c.num_reqs] * 3, dtype=torch.int32, device=runner.device
                    )
                )

            def run_draft_step(ci: int, step: int) -> None:
                """One separate draft step for chunk `ci`: a draft forward
                and an lm-head + argmax, each its own dispatch."""
                chunk = chunks[ci]
                if self.advance_draft_positions:
                    loop_positions[ci] = loop_positions[ci] + 1
                # Prev step's [p] tokens feed directly — already bucketed.
                loop_input_ids = draft_tokens_per_chunk[ci][-1]
                last_hidden, hidden = self._forward_draft(
                    chunk=chunk,
                    input_ids=loop_input_ids,
                    positions=loop_positions[ci],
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

            if (
                self._mtp_fused_loop is not None
                and self._mtp_fused_indexshare == self._share_mtp_indices
                and not runner._dp_lockstep_enabled()
            ):
                # Fused: each chunk's steps 1..K-1 (or 0..K-1 with step-0 head)
                # in one dispatch. Chunk-major is fine here even under
                # IndexShare: the separate path is step-major only because the
                # chunks share one top-k buffer, and _run_mtp_fused_loop
                # restores the chunk's own saved rows right before its program,
                # which only reads them.
                loop_last_hidden = (
                    [
                        _maybe_pad_dim0(lh, p)
                        for lh, p in zip(
                            last_hidden_carry_per_chunk, padded_nr_per_chunk
                        )
                    ]
                    if fused_include_step0
                    else None
                )
                for ci, chunk in enumerate(chunks):
                    chunk_saved_topk = (
                        saved_topk_per_chunk[ci] if self._mtp_fused_indexshare else None
                    )
                    if fused_include_step0:
                        assert loop_last_hidden is not None
                        fused = self._run_mtp_fused_loop(
                            chunk=chunk,
                            input_ids=loop_last_hidden[ci][:],
                            positions=loop_positions[ci][:],
                            hidden_states=loop_hidden[ci][:],
                            num_rejected_np=rejected_np_per_chunk[ci],
                            num_rejected_dev=rejected_dev_per_chunk[ci],
                            loop_query_start_loc=loop_qsl_per_chunk[ci],
                            loop_request_distribution=loop_reqdist_per_chunk[ci],
                            # Restored into the table (copied), not consumed.
                            shared_topk_indices=(
                                chunk_saved_topk[0]
                                if chunk_saved_topk is not None
                                else None
                            ),
                            topk_already_installed=(
                                self._mtp_fused_indexshare and chunk_saved_topk is None
                            ),
                            step0_seq_lens=step0_seq_lens_per_chunk[ci],
                            pass2_md=deferred_pass2_md.get(ci),
                        )
                        # The defer gate (the `defer_pass2=` argument above)
                        # mirrors every refusal of `_run_mtp_fused_loop`: pass 2
                        # has not run, so a refusal here would lose the chunk.
                        assert fused is not None or ci not in deferred_pass2_md
                    else:
                        fused = self._run_mtp_fused_loop(
                            chunk=chunk,
                            input_ids=draft_tokens_per_chunk[ci][-1].clone(),
                            positions=(loop_positions[ci] + 1).clone(),
                            hidden_states=loop_hidden[ci].clone(),
                            num_rejected_np=rejected_np_per_chunk[ci],
                            num_rejected_dev=rejected_dev_per_chunk[ci],
                            loop_query_start_loc=loop_qsl_per_chunk[ci],
                            loop_request_distribution=loop_reqdist_per_chunk[ci],
                            # Restored into the table (copied), not consumed.
                            shared_topk_indices=(
                                chunk_saved_topk[0]
                                if chunk_saved_topk is not None
                                else None
                            ),
                            topk_already_installed=(
                                self._mtp_fused_indexshare and chunk_saved_topk is None
                            ),
                        )
                    if fused is not None:
                        if isinstance(fused, torch.Tensor):
                            fused_stacked_per_chunk[ci] = fused
                        else:
                            draft_tokens_per_chunk[ci].extend(fused)
                        continue
                    # This chunk's metadata (or top-k rows) doesn't fit the
                    # program.
                    if fused_include_step0 and not draft_tokens_per_chunk[ci]:
                        with set_model_tag("eagle_head"):
                            draft_tokens_per_chunk[ci].append(
                                self._draft_propose_token(
                                    last_hidden_carry_per_chunk[ci]
                                )
                            )
                    for step in range(1, K):
                        if (
                            self._share_mtp_indices
                            and saved_topk_per_chunk[ci] is not None
                        ):
                            # Chunk-major: the buffer holds another chunk's
                            # rows (the last step 0's, or the previous
                            # program's install). Same rule as below.
                            self._mtp_restore_topk(saved_topk_per_chunk[ci])
                        run_draft_step(ci, step)
            else:
                # Separate: one draft forward and one lm-head per step.
                for step in range(1, K):
                    for ci in range(len(chunks)):
                        if (
                            self._share_mtp_indices
                            and saved_topk_per_chunk[ci] is not None
                        ):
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

        # Assemble [total_num_reqs, K]. Each chunk's tokens are padded to p; slice
        # to the real num_reqs at the end. Sync slices on the host (the [p, K] D2H
        # is constant-shape, so no recompile); async keeps the device slice
        # (matches prior behaviour for the substitution source).
        per_chunk_stacked = [
            fused_stacked_per_chunk[ci]
            if ci in fused_stacked_per_chunk
            else self._draft_stack_tokens(toks)
            for ci, toks in enumerate(draft_tokens_per_chunk)
        ]
        if return_device:
            self._last_padded_drafts_per_chunk = per_chunk_stacked
            if len(chunks) == 1:
                ret = per_chunk_stacked[0][: chunks[0].num_reqs]
            else:
                ret = torch.cat(
                    [s[: c.num_reqs] for s, c in zip(per_chunk_stacked, chunks)], dim=0
                )
            self._last_returned_drafts = ret
            return ret
        self._last_padded_drafts_per_chunk = None
        self._last_returned_drafts = None
        result = []
        for s, c in zip(per_chunk_stacked, chunks):
            result.extend(s.cpu().tolist()[: c.num_reqs])
        return result

    def _propose_pass1_only(
        self,
        chunks: list[DraftChunkInputs],
        sampled_token_ids: list[list[int]] | None,
        discard_sampled_tokens_req_indices: list[int],
        num_rejected_tokens_np: np.ndarray | None,
        scheduler_output,
        next_tokens_per_chunk: list[torch.Tensor] | None,
        device_seed: torch.Tensor | None,
        return_device: bool,
    ) -> list[list[int]] | torch.Tensor:
        """Draft step 0 as pass 1 alone (`_pass1_only`): write the MTP KV and
        indexer-K entries of every row of every chunk, as the single full pass
        writes them, and return placeholder drafts, which nothing reads."""
        kv_only = self._mtp_kv_only_model
        assert kv_only is not None
        runner = self.runner
        padded_tokens = 0
        for ci, chunk in enumerate(chunks):
            assert chunk.hidden_states is not None, (
                "pass 1 reads the target's plain hidden states, but none were "
                "captured for this chunk."
            )
            input_ids, positions, _, num_rejected = self._prepare_draft_inputs(
                chunk,
                sampled_token_ids,
                discard_sampled_tokens_req_indices,
                num_rejected_tokens_np,
                scheduler_output,
                next_tokens_device=(
                    None if next_tokens_per_chunk is None else next_tokens_per_chunk[ci]
                ),
                device_seed=device_seed,
            )
            num_tokens = input_ids.shape[0]
            # The single pass's own step-0 metadata: the target's entries for
            # the draft layers, or a rebuild for a chunk without them.
            step0_md = self._build_draft_attn_metadata(
                chunk=chunk,
                step_idx=0,
                seq_lens_delta=0,
                num_rejected_np=(
                    None if isinstance(num_rejected, torch.Tensor) else num_rejected
                ),
                num_tokens_padded=num_tokens,
            )
            with (
                set_model_tag("eagle_head"),
                set_forward_context(
                    step0_md,
                    self.draft_vllm_config,
                    num_tokens=num_tokens,
                    num_tokens_across_dp=runner._dp_num_tokens_across_dp(num_tokens),
                ),
                set_vllm_model_wrapper_context(
                    mesh=runner.mesh, vllm_config=self.draft_vllm_config
                ),
            ):
                # One call: its output is never read, so the repeat the draft
                # and the two-pass path make after a first, compiling call
                # (whose output can carry symbolic sizes) is not needed.
                kv_only(input_ids, positions, chunk.hidden_states)
            padded_tokens += num_tokens
        # The writes are side effects of a deferred graph, and no draft read
        # roots it: the runner enqueues only the drafts it gets back, which
        # here are placeholders. Materialize them before the runner's KV
        # connector saves these caches.
        synchronize_tensors()
        if not getattr(self, "_pass1_only_logged", False):
            # Serving evidence that this path runs. The load line comes from
            # load_model, not from a step, so it does not show that.
            self._pass1_only_logged = True
            logger.info(
                "MTP pass-1-only draft step 0 ran: %d chunk(s), %d padded tokens.",
                len(chunks),
                padded_tokens,
            )
        self._last_padded_drafts_per_chunk = None
        self._last_returned_drafts = None
        num_reqs = runner.input_batch.num_reqs
        K = self.speculative_config.num_speculative_tokens
        if return_device:
            # Built on the host and uploaded, like the other per-step host
            # inputs: a device-side fill could compile one small program per
            # request count.
            return torch.zeros((num_reqs, K), dtype=torch.int32).to(runner.device)
        return [[0] * K for _ in range(num_reqs)]

    def _prepare_draft_inputs(
        self,
        chunk: DraftChunkInputs,
        sampled_token_ids: list[list[int]] | None,
        discard_sampled_tokens_req_indices: list[int],
        num_rejected_tokens_np: np.ndarray | None,
        scheduler_output,
        next_tokens_device: torch.Tensor | None = None,
        device_seed: torch.Tensor | None = None,
        pad_rejected_to: int | None = None,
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

        discard_set = (
            set(discard_sampled_tokens_req_indices)
            if discard_sampled_tokens_req_indices
            else ()
        )
        req_ids = runner.input_batch.req_ids[start : start + num_reqs]
        if (
            next_tokens_device is not None
            and chunk.draft_lengths is not None
            and not (
                discard_set and any(start + i in discard_set for i in range(num_reqs))
            )
            and chunk.input_ids.device.type == "tpu"
            and next_tokens_device.shape[0] == chunk.draft_lengths.shape[0]
            and chunk.attn_ctx.query_start_loc.shape[0]
            >= next_tokens_device.shape[0] + 1
        ):
            p = self._loop_bucket(num_reqs)
            rej_len = pad_rejected_to if pad_rejected_to is not None else num_reqs
            num_reqs_dev = self._get_int32_scalar(num_reqs, runner.device)
            draft_input_ids, gather_indices, num_rejected_out = (
                self._draft_async_prepare_and_seed(
                    chunk.input_ids,
                    next_tokens_device,
                    chunk.draft_lengths,
                    chunk.attn_ctx.query_start_loc,
                    num_reqs_dev,
                    p,
                    rej_len,
                )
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
        if next_tokens_device is not None:
            # Async path: derive the seed token, the seed *position*
            # (last_token_indices) and the rejected count from the on-device
            # rejection-sampler output instead of the host num_rejected /
            # sampled_token_ids — avoiding a D2H on the critical path.
            nt = next_tokens_device[:num_reqs]
            num_valid = (nt != INVALID_TOKEN_ID).sum(dim=1).clamp(min=1)
            last_valid_col = num_valid - 1
            next_token_ids = (
                nt.gather(1, last_valid_col.unsqueeze(1)).squeeze(1).to(torch.int32)
            )
            # Anchor the seed position at qsl_end-1 (like the sync path) using
            # the REAL per-request draft count.
            # num_draft is read on-device from the chunk's draft_lengths snapshot
            # draft_lengths is None for a chunk with no spec metadata.
            if chunk.draft_lengths is not None:
                num_draft_dev = chunk.draft_lengths[:num_reqs].to(torch.int64)
            else:
                num_draft_np = np.array(
                    [
                        len(scheduler_output.scheduled_spec_decode_tokens.get(rid, ()))
                        for rid in req_ids
                    ],
                    dtype=np.int64,
                )
                num_draft_dev = torch.from_numpy(num_draft_np).to(runner.device)
            accepted_drafts = torch.minimum((num_valid - 1).clamp(min=0), num_draft_dev)
            num_rejected_out = (num_draft_dev - accepted_drafts).to(torch.int32)
            # qsl_end already lives on-device in the chunk's attn context (the
            # same tensor _build_draft_attn_metadata reads at step_idx=0); slice
            # it instead of a fresh H2D of query_start_loc_np.
            qsl_end = chunk.attn_ctx.query_start_loc[1 : num_reqs + 1].to(torch.int64)
            last_token_indices = qsl_end - 1 - num_rejected_out.to(torch.int64)
            # Partial-prefill (discard) requests have no sampled token; seed
            # them from the host request state (same value as the sync path).
            ov_i = [i for i in range(num_reqs) if start + i in discard_set]
            if ov_i:
                ov_v = []
                for i in ov_i:
                    req_state = runner.requests[req_ids[i]]
                    seq_len = (
                        req_state.num_computed_tokens
                        + scheduler_output.num_scheduled_tokens[req_ids[i]]
                    )
                    ov_v.append(req_state.get_token_id(seq_len))
                next_token_ids[
                    torch.tensor(ov_i, dtype=torch.long, device=runner.device)
                ] = torch.tensor(ov_v, dtype=next_token_ids.dtype, device=runner.device)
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
                p, next_token_ids_np[-1], dtype=next_token_ids_np.dtype
            )
            ntids_p_np[:num_reqs] = next_token_ids_np
            last_token_indices = torch.from_numpy(lti_p_np).to(runner.device)
            next_token_ids = torch.from_numpy(ntids_p_np).to(runner.device)
            draft_input_ids = self._draft_seed_input_ids(
                chunk.input_ids, last_token_indices, next_token_ids
            )
            gather_indices = last_token_indices
        else:
            # Async / bootstrap: the seed scatter stays real [num_reqs] (its
            # recompile is async-only); pad just the returned gather index.
            draft_input_ids = self._draft_seed_input_ids(
                chunk.input_ids, last_token_indices, next_token_ids
            )
            if next_tokens_device is not None:
                gather_indices = _maybe_pad_dim0(last_token_indices, p)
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
        attn_metadata: dict | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if attn_metadata is None:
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
        if self.speculative_config.method == "mtp":
            kwargs["spec_step_idx"] = step_idx

        model = self._draft_model_for_step(step_idx)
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
        if getattr(self, "_pass1_only", False):
            # Pass 1 alone: neither the draft LM head nor the carry and
            # pass-2 gathers run on this worker.
            return
        self._precompile_compute_logits()
        self._precompile_topk_restore()
        self._precompile_draft_gather_rows()
        self._precompile_draft_gather_carries()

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
            num_reqs = runner.max_num_reqs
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
        idx_sizes = sorted(
            set(runner.num_reqs_paddings)
            | {t for t in runner.num_tokens_paddings if t <= max_loop_bucket}
        )
        with runner._precompile_timed("drafter seed_input_ids"):
            for T in runner.num_tokens_paddings:
                for p in idx_sizes:
                    if p > T:
                        continue
                    ids = torch.zeros(T, dtype=torch.int32).to(runner.device)
                    lti = torch.zeros(p, dtype=torch.int64).to(runner.device)
                    nti = torch.zeros(p, dtype=torch.int32).to(runner.device)
                    out = self._draft_seed_input_ids(ids, lti, nti)
                    synchronize_tensors(out)
            K = self.speculative_config.num_speculative_tokens
            if runner.device.type == "tpu":
                for p in idx_sizes:
                    toks = [
                        torch.zeros(p, dtype=torch.int32).to(runner.device)
                        for _ in range(K)
                    ]
                    synchronize_tensors(self._draft_stack_tokens(toks))
            if runner.scheduler_config.async_scheduling and runner.device.type == "tpu":
                knr_vals = sorted(
                    {
                        k
                        for k in (
                            getattr(runner, "num_reqs_most_model_len", None),
                            getattr(runner, "num_reqs_max_model_len", None),
                        )
                        if k is not None
                    }
                )
                req_pads = sorted(runner.num_reqs_paddings)
                num_reqs_zero = self._get_int32_scalar(1, runner.device)
                for r_i, R in enumerate(req_pads):
                    lo_req = 1 if r_i == 0 else (req_pads[r_i - 1] + 1)
                    hi_req = min(R, runner.max_num_reqs)
                    if lo_req > hi_req:
                        continue
                    p_set = sorted(
                        {self._loop_bucket(n) for n in range(lo_req, hi_req + 1)}
                    )
                    t_set = sorted(t for t in runner.num_tokens_paddings if t >= lo_req)
                    nt = torch.full((R, 1 + K), INVALID_TOKEN_ID, dtype=torch.int32).to(
                        runner.device
                    )
                    nt[:, 0] = 0
                    dl = torch.zeros(R, dtype=torch.int32).to(runner.device)
                    for knr in knr_vals:
                        if knr < R:
                            continue
                        qsl = torch.zeros(knr + 1, dtype=torch.int32).to(runner.device)
                        rej_targets = [knr]
                        for T in t_set:
                            ids = torch.zeros(T, dtype=torch.int32).to(runner.device)
                            for p in p_set:
                                for rej_len in rej_targets:
                                    s_ids, g_idx, r_out = (
                                        self._draft_async_prepare_and_seed(
                                            ids,
                                            nt,
                                            dl,
                                            qsl,
                                            num_reqs_zero,
                                            p,
                                            rej_len,
                                        )
                                    )
                                    synchronize_tensors([s_ids, g_idx, r_out])

    def _precompile_draft_gather_rows(self) -> None:
        """Warm the two-pass step 0's pass-2 input gather on every (T, p) it
        can take: T a token bucket at or above the gate, p a loop bucket."""
        if self._mtp_kv_only_model is None:
            return
        runner = self.runner
        min_tokens = self._mtp_kv_only_min_tokens
        max_loop_bucket = self._max_loop_bucket()
        # p is always `_loop_bucket(num_reqs)`, a token padding.
        idx_sizes = [t for t in runner.num_tokens_paddings if t <= max_loop_bucket]
        hidden_size = self._draft_hidden_size()
        use_pass2_fast = getattr(self, "_mtp_pass2_model", None) is not None
        knr_vals = (
            sorted(
                {
                    k
                    for k in (
                        getattr(runner, "num_reqs_most_model_len", None),
                        getattr(runner, "num_reqs_max_model_len", None),
                    )
                    if k is not None
                }
            )
            if use_pass2_fast and runner.device.type == "tpu"
            else []
        )
        with runner._precompile_timed("drafter two-pass gather_rows"):
            for num_tokens in runner.num_tokens_paddings:
                if num_tokens < min_tokens:
                    continue
                ids = (
                    None
                    if use_pass2_fast
                    else torch.zeros(num_tokens, dtype=torch.int32).to(runner.device)
                )
                pos = torch.zeros(
                    (3, num_tokens) if runner.uses_mrope else (num_tokens,),
                    dtype=torch.int32,
                ).to(runner.device)
                hidden = torch.zeros(
                    (num_tokens, hidden_size), dtype=runner._hidden_states_dtype
                ).to(runner.device)
                for p in idx_sizes:
                    if p >= num_tokens:
                        continue
                    idx = torch.zeros(p, dtype=torch.int64).to(runner.device)
                    if use_pass2_fast:
                        synchronize_tensors(
                            self._draft_gather_pass2_rows(pos, hidden, idx)
                        )
                        for knr in knr_vals:
                            sl = torch.zeros(knr, dtype=torch.int32).to(runner.device)
                            rej = torch.zeros(knr, dtype=torch.int32).to(runner.device)
                            synchronize_tensors(
                                self._draft_gather_pass2_rows_and_seq_lens(
                                    pos, hidden, idx, sl, rej
                                )
                            )
                    else:
                        assert ids is not None
                        synchronize_tensors(
                            self._draft_gather_rows(ids, pos, hidden, idx)
                        )

    def _precompile_draft_gather_carries(self) -> None:
        """Warm single-pass step 0's carry gather on every reachable (T, p)
        so serving never cold-compiles _draft_gather_carries."""
        runner = self.runner
        max_loop_bucket = self._max_loop_bucket()
        idx_sizes = [t for t in runner.num_tokens_paddings if t <= max_loop_bucket]
        hidden_size = self._draft_hidden_size()
        two_pass_active = (
            self._mtp_kv_only_model is not None
            and self._mtp_kv_only_min_tokens > 0
            and not self._dp_lockstep_sharded()
        )
        min_tokens = self._mtp_kv_only_min_tokens
        fused_include_step0 = bool(
            getattr(self._mtp_fused_loop, "include_step0_head", False)
        )
        knr_vals = (
            sorted(
                {
                    k
                    for k in (
                        getattr(runner, "num_reqs_most_model_len", None),
                        getattr(runner, "num_reqs_max_model_len", None),
                    )
                    if k is not None
                }
            )
            if (
                fused_include_step0
                and runner.scheduler_config.async_scheduling
                and runner.device.type == "tpu"
            )
            else []
        )
        with runner._precompile_timed("drafter gather_carries"):
            for num_tokens in runner.num_tokens_paddings:
                reachable_p = [
                    p
                    for p in idx_sizes
                    if p <= num_tokens
                    and not (
                        two_pass_active and num_tokens >= min_tokens and num_tokens > p
                    )
                ]
                if not reachable_p:
                    continue
                hidden = torch.zeros(
                    (num_tokens, hidden_size), dtype=runner._hidden_states_dtype
                ).to(runner.device)
                pos = torch.zeros(
                    (3, num_tokens) if runner.uses_mrope else (num_tokens,),
                    dtype=torch.int32,
                ).to(runner.device)
                last_hidden = torch.zeros(
                    (num_tokens, hidden_size), dtype=runner._hidden_states_dtype
                ).to(runner.device)
                for p in reachable_p:
                    idx = torch.zeros(p, dtype=torch.int64).to(runner.device)
                    synchronize_tensors(
                        self._draft_gather_carries(hidden, pos, last_hidden, idx)
                    )
                    for knr in knr_vals:
                        sl = torch.zeros(knr, dtype=torch.int32).to(runner.device)
                        rej = torch.zeros(knr, dtype=torch.int32).to(runner.device)
                        synchronize_tensors(
                            self._draft_gather_carries_and_seq_lens(
                                hidden, pos, last_hidden, idx, sl, rej
                            )
                        )
                        if self._can_fuse_topk_carry_gather():
                            synchronize_tensors(
                                self._draft_gather_carries_seq_lens_and_topk(
                                    hidden,
                                    pos,
                                    last_hidden,
                                    idx,
                                    sl,
                                    rej,
                                    self._mtp_topk_buffers[0],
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
        runner = self.runner
        dummy = self._build_dp_dummy_draft()
        # propose() runs steps 1..K-1 as one fused program when one is built
        # and the step is not DP-lockstepped; mirror that branch (same
        # condition, same call-site copies) so a replay times the program the
        # real propose runs. Chunk-major is that branch's own order. A real
        # lockstep step never takes it (propose() checks the same condition),
        # so lockstep peers are unaffected.
        if (
            self._mtp_fused_loop is not None
            and self._mtp_fused_indexshare == self._share_mtp_indices
            and not runner._dp_lockstep_enabled()
        ):
            toks = []
            include_step0 = bool(
                getattr(self._mtp_fused_loop, "include_step0_head", False)
            )
            for _ in range(num_chunks):
                toks.append(self._dp_dummy_draft_step(dummy, 0))
                fused = self._run_mtp_fused_loop(
                    chunk=dummy.chunk,
                    input_ids=(
                        dummy.first_pass_carry.clone()
                        if include_step0
                        else dummy.loop_input_ids.clone()
                    ),
                    positions=(
                        dummy.loop_positions.clone()
                        if include_step0
                        else (dummy.loop_positions + 1).clone()
                    ),
                    hidden_states=dummy.loop_hidden.clone(),
                    num_rejected_np=None,
                    num_rejected_dev=None,
                    loop_query_start_loc=dummy.loop_query_start_loc,
                    loop_request_distribution=dummy.loop_request_distribution,
                    shared_topk_indices=(
                        self._mtp_topk_buffers[0][: dummy.loop_bucket].clone()
                        if self._mtp_fused_indexshare
                        else None
                    ),
                )
                if fused is not None:
                    toks.append(
                        fused[:, -1] if isinstance(fused, torch.Tensor) else fused[-1]
                    )
                    continue
                toks.extend(
                    self._dp_dummy_draft_step(dummy, step) for step in range(1, K)
                )
            synchronize_tensors(toks)
            return
        toks = [
            self._dp_dummy_draft_step(dummy, step)
            for step in range(K)
            for _ in range(num_chunks)
        ]
        # Nothing consumes the drafts; wait so this idle rank's draft
        # collectives have fired before it moves on.
        synchronize_tensors(toks)

    def _dp_padding_chunks(self, num_real_chunks: int) -> int:
        """Padding chunks this rank owes the step's coordinated chunk bound
        under EP-DP lockstep, or 0 when its draft emits no cross-rank
        collectives (see `_dp_lockstep_sharded`)."""
        if not self._dp_lockstep_sharded():
            return 0
        return max(0, int(self.runner._dp_step_num_chunks) - num_real_chunks)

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
            (bucket, self._draft_hidden_size()),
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
        p = self._loop_bucket(num_reqs)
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
                (p, draft_hidden), dtype=dtype, device=runner.device
            ),
            # Loop-step metadata mirrors propose()'s per-chunk loop tensors.
            loop_query_start_loc=torch.from_numpy(
                np.minimum(np.arange(num_reqs + 1, dtype=np.int32), actual_num_reqs)
            ).to(runner.device),
            loop_request_distribution=torch.tensor(
                [actual_num_reqs] * 3, dtype=torch.int32, device=runner.device
            ),
            combine_aux=combine_aux,
            combine_plain=combine_plain,
        )

    def _dp_dummy_draft_step(self, dummy: _DpDummyDraft, step: int) -> torch.Tensor:
        """Draft step `step` of one EP-DP padding chunk: the programs and
        shapes a real chunk's step `step` runs in propose()."""
        if step == 0:
            # The real first pass: combine -> forward @bucket -> lm head.
            if dummy.combine_aux or dummy.combine_plain is not None:
                with set_model_tag("eagle_head"):
                    if dummy.combine_aux:
                        self._draft_combine_hidden_states(*dummy.combine_aux)
                    else:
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
