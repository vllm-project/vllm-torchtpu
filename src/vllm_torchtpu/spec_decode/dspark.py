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
"""DSpark speculative decoding for TPU.

DSpark is semi-autoregressive parallel drafting: one DFlash-style parallel
block forward (anchor + noise tokens, non-causal within the block, context
KV precomputed from the target's aux hidden states), followed by a
lightweight sequential Markov head that biases each position's draft logits
on the previously sampled token. Upstream implements DSparkSpeculator as a
small DFlashSpeculator subclass; this proposer mirrors that on top of the
TPU DFlashProposer.

Dense-checkpoint layout (``sample_from_anchor`` absent or true, as in
upstream DSparkSpeculator): the query block is K tokens — the anchor is the
FIRST prediction position and every slot predicts the NEXT token — versus
DFlash's 1 + K (anchor is bonus only). Speculators-format checkpoints set
``sample_from_anchor=False`` and keep the DFlash layout.

Draft sampling supports both greedy (argmax + d2t remap, default) and
lossless probabilistic inverse-CDF sampling (``draft_sample_method="probabilistic"``,
feeding per-position ``draft_probs`` into ``RejectionSampler`` for exact
Leviathan speculative sampling at ``temp > 0``). Adaptive verification scores
the drafts with the checkpoint's confidence head (``adaptive_verification.py``).
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
import torch
import torch.nn.functional as F
from vllm.config import VllmConfig
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    tensor_model_parallel_all_gather,
    tensor_model_parallel_all_reduce,
)
from vllm.distributed.parallel_state import get_tp_group
from vllm.forward_context import set_forward_context

from vllm_torchtpu import envs as tpu_envs
from vllm_torchtpu.layers.adapter import token_padding
from vllm_torchtpu.layers.adapter.custom_ops import fp8_linear_op
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.models.vllm.vllm_model_wrapper_context import (
    set_vllm_model_wrapper_context,
)
from vllm_torchtpu.spec_decode import dspark_fused_markov
from vllm_torchtpu.spec_decode.dflash import DFlashProposer
from vllm_torchtpu.spec_decode.utils import DraftChunkInputs
from vllm_torchtpu.utils import synchronize_tensors

logger = init_logger(__name__)

_VALID_MARKOV_COLLECTIVES = frozenset({"all_gather", "all_reduce_max", "all_reduce_sum"})
_VALID_DRAFT_PROBS_DTYPES: dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "float32": torch.float32,
    "fp32": torch.float32,
}
# Match layers/adapter/sample/rejection_sampler.py::TEMPERATURE_EPS.
_TEMPERATURE_EPS = 1e-9


def _parse_draft_probs_dtype() -> torch.dtype:
    raw = os.environ.get("TPU_DSPARK_DRAFT_PROBS_DTYPE", "bfloat16").strip().lower()
    if raw not in _VALID_DRAFT_PROBS_DTYPES:
        raise ValueError(
            f"TPU_DSPARK_DRAFT_PROBS_DTYPE={raw!r}: expected one of "
            f"{sorted(_VALID_DRAFT_PROBS_DTYPES)}."
        )
    return _VALID_DRAFT_PROBS_DTYPES[raw]


def _stateless_gumbel(
    seed_u: torch.Tensor,
    global_tok_ids: torch.Tensor,
    step_idx: int,
) -> torch.Tensor:
    """Stateless i.i.d. ``Gumbel(0, 1)`` noise of shape ``[B, v_local]`` from a
    scalar-per-row ``f32[B, 1]`` uniform seed and each TP shard's global token
    ids ``i32[1, v_local]``.

    Uses a 3-round MurmurHash3 ``fmix32`` avalanche bijection in pure ``int32``
    arithmetic (all constants kept in signed ``int32`` range to prevent silent
    ``int64`` promotion) so every ``(row, step, global_token_id)`` across all
    TP shards receives an independent, reproducible open-interval uniform in
    ``[2^-24, 1 - 2^-24]`` via 23-bit midpoints ``(n + 0.5) * 2^-23`` (exact
    in IEEE-754 ``float32`` without ``(2^24 - 1) + 0.5 -> 2^24 == 1.0``
    round-to-even overflow), with zero ``log(0)``/``log(1)`` NaNs or cross-rank
    RNG correlation.
    """
    b = seed_u.shape[0]
    row_ids = torch.arange(b, dtype=torch.int32, device=seed_u.device).unsqueeze(-1)
    # Signed int32 two's-complement equivalents of standard Murmur3/Knuth
    # constants: 0x27D4EB2D, 0x165667B1, 0x9E3779B9, 0x85EBCA6B, 0xC2B2AE35.
    seed_i32 = seed_u.to(torch.float32).contiguous().view(torch.int32)
    step_mix = ((step_idx + 1) * 374761393) & 0x7FFFFFFF
    h = (seed_i32 ^ (row_ids * 668265261) ^ step_mix) ^ (
        global_tok_ids * (-1640531527)
    )
    h = (h ^ ((h >> 16) & 0xFFFF)) * (-2048144789)
    h = (h ^ ((h >> 13) & 0x7FFFF)) * (-1028477387)
    h = h ^ ((h >> 16) & 0xFFFF)
    u = ((h & 0x007FFFFF).to(torch.float32) + 0.5) * (1.0 / 8388608.0)
    return -torch.log(-torch.log(u))


def _categorical_sample_cdf(probs: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """Inverse-CDF categorical draw from ``probs`` (``float32[B, V] >= 0``).

    Uses a single scalar uniform ``u`` per row (``8 KB`` at ``B=256, K=8`` vs
    ``2.1 GB`` for full-vocab Gumbel noise). Strict inequality ``cdf > u*total``
    skips leading/interior exact-zero probabilities even when ``u == 0.0``; if
    floating-point rounding leaves ``u * total == cdf[:, -1]``, falls back to
    ``probs.argmax(dim=-1)`` (always strictly positive for any nonzero row).
    """
    probs_f32 = probs.to(torch.float32)
    u_col = u.to(torch.float32)
    if u_col.ndim == 1:
        u_col = u_col.unsqueeze(-1)
    cdf = torch.cumsum(probs_f32, dim=-1)
    total = cdf[:, -1:].clamp_min(1e-30)
    thresh = u_col * total
    hit = cdf > thresh
    first_hit = hit.to(torch.int32).argmax(dim=-1)
    fallback = probs_f32.argmax(dim=-1)
    return torch.where(hit.any(dim=-1), first_hit, fallback).to(torch.int64)


def _pack_f32_idx_i64(vals: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    """Bit-pack ``(float32_val, uint32_idx)`` into signed ``int64`` for MAX reduction.

    Order-preserving for all finite and ``±inf`` IEEE-754 float32 values:
    ``-0.0`` is canonicalized to ``+0.0``, positive floats keep their bit order,
    and negative floats have their 31 non-sign bits inverted. The index is
    bitwise-inverted in the low 32 bits so signed ``int64`` ``MAX`` breaks ties
    in favor of the **lowest** token id, matching full-vocab ``torch.argmax``.
    """
    # Canonicalize -0.0 -> +0.0 so -0.0 and +0.0 tie identically to float compare.
    v = vals.to(torch.float32) + 0.0
    bits = v.view(torch.int32)
    ord_val = torch.where(bits < 0, bits ^ 0x7FFFFFFF, bits)
    inv_idx = (~indices.to(torch.int64)) & 0xFFFFFFFF
    return (ord_val.to(torch.int64) << 32) | inv_idx


def _unpack_idx_i64(packed: torch.Tensor) -> torch.Tensor:
    """Recover the winning ``int64`` token index from ``_pack_f32_idx_i64``."""
    return (~packed) & 0xFFFFFFFF


def _tp_all_reduce_max_i64(packed: torch.Tensor) -> torch.Tensor:
    """Out-of-place TP ``all_reduce(MAX)`` traceable by ``torch.compile``."""
    from torch.distributed import _functional_collectives as funcol

    tp_group = get_tp_group()
    out = funcol.all_reduce(packed.contiguous(), "max", tp_group.device_group)
    if isinstance(out, funcol.AsyncCollectiveTensor):
        return funcol.wait_tensor(out)
    return out


class DraftConfidences(NamedTuple):
    """One proposal's per-chunk ``[rows, K]`` acceptance confidences at the
    chunk's bucketed rows, and each chunk's ``(start_index, num_reqs)`` span
    of the input batch."""

    chunks: list[torch.Tensor]
    spans: list[tuple[int, int]]


class DraftProbabilities(NamedTuple):
    """Last probabilistic proposal's per-chunk ``[rows, K, V_target]``
    distributions indexed by ``req_id -> flat row offset`` across chunks."""

    req_to_slot: dict[str, int]
    chunks: list[torch.Tensor]
    k: int
    vocab_size: int


class DSparkProposer(DFlashProposer):
    def __init__(self, runner, vllm_config: VllmConfig):
        speculative_config = vllm_config.speculative_config
        assert speculative_config is not None
        hf_config = speculative_config.draft_model_config.hf_config
        hf_dict = hf_config.to_dict() if hasattr(hf_config, "to_dict") else {}

        super().__init__(runner, vllm_config)

        # Same key/default as upstream DSparkSpeculator: dense checkpoints
        # omit it (-> True); the speculators converter writes it explicitly.
        self.sample_from_anchor = bool(hf_dict.get("sample_from_anchor", True))
        K = self.speculative_config.num_speculative_tokens
        default_block = self._query_block_size(K)
        override_block = tpu_envs.VLLM_TPU_DSPARK_DRAFT_BLOCK_SIZE
        if override_block is not None:
            if override_block < default_block:
                raise ValueError(
                    f"VLLM_TPU_DSPARK_DRAFT_BLOCK_SIZE={override_block} must be "
                    f">= query block size {default_block} required for "
                    f"num_speculative_tokens={K} "
                    f"(sample_from_anchor={self.sample_from_anchor})."
                )
            self._draft_block_size = int(override_block)
        else:
            self._draft_block_size = default_block
        spec = self.speculative_config
        draft_sample_method = getattr(spec, "draft_sample_method", "greedy") or "greedy"
        self.probabilistic_drafting = draft_sample_method == "probabilistic"
        self._draft_probs_dtype = _parse_draft_probs_dtype()
        self._last_draft_probs: DraftProbabilities | None = None
        self._unmatched_draft_probs_warned = False
        if (
            draft_sample_method not in ("greedy", "probabilistic")
            or spec.dspark_draft_topk is not None
        ):
            logger.warning(
                "DSpark on TPU does not support draft_sample_method=%r, "
                "dspark_draft_topk=%s; falling back to %s drafting of a fixed "
                "block.",
                spec.draft_sample_method,
                spec.dspark_draft_topk,
                "probabilistic" if self.probabilistic_drafting else "greedy",
            )
        # Whether the compiled draft step scores its drafts; it traces against
        # this. Set by load_model once the checkpoint's heads are known.
        self.use_confidence_head = False
        self._draft_confidences: DraftConfidences | None = None
        # Vocab-parallel sharded Markov argmax state (set in load_model when
        # draft_tp > 1 with a TP-sharded lm_head and replicated unquantized
        # markov_w2). Avoids gathering [B*K, V] full logits across TP and cuts
        # sequential markov_w2 HBM reads by draft_tp while staying bit-exact.
        self._use_sharded_markov_argmax = False
        self._markov_vocab_start = 0
        self._markov_vocab_valid_len = 0
        self._markov_tp_size = 1
        self._markov_tp_rank = 0
        self._use_sharded_markov_prob = False
        self._use_sharded_markov_prob_gumbel = False
        self._keep_draft_probs_sharded = False
        self._markov_global_tok_ids: torch.Tensor | None = None
        self._markov_logit_scale = 1.0
        self._markov_head_dtype: torch.dtype | None = None
        self._markov_bf16_w2 = False
        self._local_markov_w2_weight_t: torch.Tensor | None = None
        self._markov_collective = "all_gather"
        self._markov_packed_ar = False
        self._use_fused_markov_step = False
        self._use_fused_markov_step_v2 = False
        self._use_markov_small_ag_16 = False
        self._markov_rank_mask: torch.Tensor | None = None
        self._markov_rank_mask_f32: torch.Tensor | None = None
        self._markov_vocab_start_t: torch.Tensor | None = None
        self._markov_vocab_start_i32: torch.Tensor | None = None
        self._markov_step_ids: tuple[torch.Tensor, ...] = ()
        self._markov_tp_rank_t: torch.Tensor | None = None
        # The query block follows K, not the block length the checkpoint was
        # trained at; upstream vLLM likewise only enforces K == block for
        # Qwen3-Omni DSpark. The checkpoint's block is a query-block length in
        # both layouts (K for dense, 1 + K for speculators-format), so compare
        # it to block_size rather than K. In-block attention is non-causal, so
        # a mismatch shifts every slot's hidden state, not just the slots past
        # the trained length: outputs stay exact (the target verifies), but
        # acceptance can drop at every position.
        trained_block = hf_dict.get("dspark_block_size") or hf_dict.get("block_size")
        if trained_block is not None and int(trained_block) != self.block_size:
            logger.warning(
                "DSpark: num_speculative_tokens=%d gives a %d-token query "
                "block, but the checkpoint was trained with block size %s; "
                "every draft slot is out of the training distribution, so "
                "check the acceptance rate.",
                K,
                self.block_size,
                trained_block,
            )
        logger.info(
            "DSpark: sample_from_anchor=%s, K=%d, draft_sample_method=%s, "
            "draft_probs_dtype=%s.",
            self.sample_from_anchor,
            K,
            "probabilistic" if self.probabilistic_drafting else "greedy",
            self._draft_probs_dtype,
        )

    # A reduced-vocab DSpark checkpoint carries its own lm_head
    # ([draft_vocab, hidden] plus a d2t remap) and possibly its own
    # embed_tokens; force-sharing the target's would clobber them. Honor the
    # has_own_embed_tokens / has_own_lm_head flags the loader sets (upstream
    # load_dspark_model does the same via _should_share).
    _force_share_target_embeddings = False

    @property
    def block_size(self) -> int:
        """Query tokens per request in a draft forward (may exceed K when
        ``VLLM_TPU_DSPARK_DRAFT_BLOCK_SIZE`` runs a larger trained block and
        slices the first K drafted tokens/probs/confidences)."""
        override = getattr(self, "_draft_block_size", None)
        if override is not None:
            return override
        return self._query_block_size(self.speculative_config.num_speculative_tokens)

    def _query_block_size(self, K: int) -> int:
        # Dense layout: K query tokens (anchor + K-1 noise), every slot
        # predicts the next token. Speculators-format checkpoints keep the
        # DFlash 1 + K layout.
        return K if self.sample_from_anchor else K + 1

    def load_model(self, target_model) -> None:
        super().load_model(target_model)
        for attr in (
            "compute_draft_logits",
            "markov_embed",
            "markov_bias",
            "map_draft_to_target",
            "has_own_lm_head",
            "has_own_embed_tokens",
        ):
            if not hasattr(self.draft_model, attr):
                raise RuntimeError(
                    f"DSpark draft model lacks {attr}(); expected a "
                    "Qwen3DSpark/Gemma4DSpark-family model."
                )
        if self.speculative_config.enable_adaptive_verification:
            assert self.draft_model is not None
            # Every DSpark backbone declares confidence_head, None when the
            # checkpoint has none; upstream DSparkSpeculator reads it alike.
            self.use_confidence_head = (
                self.draft_model.model.confidence_head is not None
            )
            if not self.use_confidence_head:
                # TODO: estimate confidences from the draft logits, as
                # upstream's OnlineAcceptanceEstimator does without a head.
                logger.warning(
                    "Adaptive verification needs the DSpark checkpoint's "
                    "confidence head, which %s does not provide; verifying "
                    "every draft.",
                    type(self.draft_model).__name__,
                )
        self._init_sharded_markov_argmax()

    def _init_sharded_markov_argmax(self) -> None:
        """Enable vocab-parallel greedy Markov sampling when eligible.

        When the draft LM head is TP-sharded (`draft_tp > 1`) and `markov_w2`
        is an unquantized replicated projection, each TP rank can slice
        `markov_w2.weight` to its local vocab shard, add the local Markov bias
        to its local LM-head logits, and TP-all-gather only the `(max_val,
        global_idx)` pair per request instead of gathering `[B*K, V]` logits
        and running full-vocab `markov_w2` redundantly on every rank. Ties
        resolve identically to full-vocab `torch.argmax` (lowest token id).
        """
        self._use_sharded_markov_argmax = False
        self._use_sharded_markov_prob = False
        self._use_sharded_markov_prob_gumbel = False
        self._use_fused_markov_step = False
        self._use_fused_markov_step_v2 = False
        self._markov_bf16_w2 = False
        self._use_markov_small_ag_16 = False
        self._markov_vocab_start_i32 = None
        self._markov_step_ids = ()
        self._keep_draft_probs_sharded = False
        self._markov_global_tok_ids = None
        self._local_markov_w2_weight_t = None
        self._draft_lm_head_w_fp8_t: torch.Tensor | None = None
        self._draft_lm_head_w_scale: torch.Tensor | None = None
        self._use_draft_lm_head_fp8 = False
        if os.environ.get("TPU_DSPARK_SHARDED_MARKOV", "1").lower() in (
            "0",
            "false",
            "no",
        ):
            return
        if self._draft_replicated or self.draft_model is None:
            return
        if self.probabilistic_drafting and self._dp_lockstep_sharded():
            # Preserve exact collective parity between probabilistic proposals
            # (which use full-vocab compute_draft_logits) and idle EP-DP dummy
            # forwards (which call the greedy graph).
            return
        if not hasattr(self.draft_model, "compute_draft_logits_local"):
            return
        lm_head = getattr(self.draft_model, "lm_head", None)
        lp = getattr(self.draft_model, "logits_processor", None)
        markov_head = getattr(self.draft_model.model, "markov_head", None)
        markov_w2 = getattr(markov_head, "markov_w2", None)
        if lm_head is None or lp is None or markov_w2 is None:
            return
        tp_size = getattr(lm_head, "tp_size", 1)
        si = getattr(lm_head, "shard_indices", None)
        if tp_size <= 1 or si is None or si.num_added_elements > 0:
            return
        if getattr(lp, "soft_cap", None) is not None or getattr(lp, "scale", 1.0) <= 0.0:
            return
        if getattr(lp, "logits_as_input", False):
            return
        if getattr(markov_w2, "tp_size", 1) != 1 or getattr(markov_w2, "bias", None) is not None:
            return
        qm = getattr(markov_w2, "quant_method", None)
        if qm is not None and type(qm).__name__ not in (
            "UnquantizedEmbeddingMethod",
            "UnquantizedLinearMethod",
        ):
            return
        w2_weight = getattr(markov_w2, "weight", None)
        if (
            not isinstance(w2_weight, torch.Tensor)
            or w2_weight.ndim != 2
            or not w2_weight.is_floating_point()
        ):
            return
        collective = (
            os.environ.get("TPU_DSPARK_MARKOV_COLLECTIVE", "all_gather").strip().lower()
            or "all_gather"
        )
        if collective not in _VALID_MARKOV_COLLECTIVES:
            raise ValueError(
                f"TPU_DSPARK_MARKOV_COLLECTIVE={collective!r}: expected one of "
                f"{sorted(_VALID_MARKOV_COLLECTIVES)}."
            )
        start = int(si.org_vocab_start_index)
        org_vocab_size = int(getattr(lp, "org_vocab_size", si.org_vocab_end_index))
        eff_end = min(int(si.org_vocab_end_index), org_vocab_size)
        # int64 bit-packing holds exact uint32 ids up to 2^32; float32 pair
        # collectives represent integers exactly only up to 2^24.
        max_exact_vocab = (1 << 32) if collective == "all_reduce_max" else (1 << 24)
        if eff_end <= start or eff_end > w2_weight.shape[0] or eff_end > max_exact_vocab:
            return

        self._use_sharded_markov_argmax = True
        self._markov_vocab_start = start
        self._markov_vocab_valid_len = eff_end - start
        self._markov_tp_size = int(tp_size)
        tp_rank = getattr(lm_head, "tp_rank", None)
        if tp_rank is None:
            tp_rank = get_tensor_model_parallel_rank()
        self._markov_tp_rank = int(tp_rank)
        self._markov_collective = collective
        self._markov_packed_ar = (
            os.environ.get("TPU_DSPARK_MARKOV_PACKED_AR", "0").strip().lower()
            in ("1", "true", "yes", "on")
        )
        # Always materialize rank/start as device buffers so compiled XLA HLOs
        # contain zero rank-specific Python literals (required for SparseCore
        # collective offload determinism across ranks and shared TIER3 reuse).
        mask = torch.zeros(
            (1, self._markov_tp_size, 1), dtype=torch.bool, device=w2_weight.device
        )
        mask[0, self._markov_tp_rank, 0] = True
        self._markov_rank_mask = mask
        mask_f32 = torch.zeros(
            (1, self._markov_tp_size), dtype=torch.float32, device=w2_weight.device
        )
        mask_f32[0, self._markov_tp_rank] = 1.0
        self._markov_rank_mask_f32 = mask_f32
        self._markov_vocab_start_t = torch.tensor(
            start, dtype=torch.int64, device=w2_weight.device
        )
        self._markov_vocab_start_i32 = torch.tensor(
            [start], dtype=torch.int32, device=w2_weight.device
        )
        self._markov_tp_rank_t = torch.tensor(
            self._markov_tp_rank, dtype=torch.int64, device=w2_weight.device
        )
        # Opt-in vocab-parallel probabilistic Markov drafting: keeps markov_w2,
        # softmax, and inverse-CDF cumsum sharded by TP, then runs ONE batched
        # all_gather of [B, K, V/TP] in _draft_probs_dtype (2x smaller than FP32
        # logit AG, TPx smaller markov_w2 HBM reads -> cuts ~2.5-3.0 ms at c=1).
        d2t = getattr(self.draft_model, "draft_id_to_target_id", None)
        self._use_sharded_markov_prob = (
            os.environ.get("TPU_DSPARK_SHARDED_PROB", "0").strip().lower()
            in ("1", "true", "yes")
            and d2t is None
            and eff_end <= (1 << 24)
            and org_vocab_size % self._markov_tp_size == 0
            and self._markov_vocab_valid_len == org_vocab_size // self._markov_tp_size
        )
        # Opt-in 1-collective Gumbel-Max + online-softmax sharded probabilistic
        # Markov loop: cuts 3 TP collectives + serial cumsum per token down to
        # 1 TP collective (all_reduce_sum or all_gather) and 0 cumsums.
        self._use_sharded_markov_prob_gumbel = (
            self._use_sharded_markov_prob
            and eff_end <= (1 << 24)
            and os.environ.get("TPU_DSPARK_SHARDED_PROB_GUMBEL", "0").strip().lower()
            in ("1", "true", "yes")
        )
        if self._use_sharded_markov_prob_gumbel:
            self._markov_global_tok_ids = torch.arange(
                start, eff_end, dtype=torch.int32, device=w2_weight.device
            ).unsqueeze(0)
        self._keep_draft_probs_sharded = (
            self._use_sharded_markov_prob
            and os.environ.get("TPU_SHARDED_SPEC_VERIFY", "0").strip().lower()
            in ("1", "true", "yes")
            and getattr(self.runner, "_sharded_spec_verify_owner", None) is not None
        )
        self._markov_logit_scale = float(getattr(lp, "scale", 1.0))
        self._markov_head_dtype: torch.dtype | None = getattr(lp, "head_dtype", None)
        # Companion flag for fused Markov step (default off):
        # Override _markov_head_dtype BEFORE w2_local_t casting so both w2_local_t
        # and me stay BF16 (halving w2_t 16 -> 8 MiB without silent Pallas fallback).
        self._markov_bf16_w2 = (
            os.environ.get("TPU_DSPARK_MARKOV_BF16_W2", "0").strip().lower()
            in ("1", "true", "yes", "on")
        )
        if self._markov_bf16_w2:
            self._markov_head_dtype = torch.bfloat16
        # Transpose once to canonical (k, n) = [markov_rank, local_vocab] so
        # the K-step sequential Markov loop runs plain (m, k) @ (k, n) matmuls
        # with zero per-step transpose or weight dtype cast.
        w2_local_t = w2_weight[start:eff_end].transpose(0, 1).contiguous()
        if (
            self._markov_head_dtype is not None
            and self._markov_head_dtype != w2_local_t.dtype
        ):
            w2_local_t = w2_local_t.to(self._markov_head_dtype)
        self._local_markov_w2_weight_t = w2_local_t
        if (
            self._use_sharded_markov_prob_gumbel
            and dspark_fused_markov.fused_markov_step_enabled()
            and w2_local_t.device.type == "tpu"
            and w2_local_t.ndim == 2
            and w2_local_t.shape[0] >= 128
            and w2_local_t.shape[0] % 128 == 0
            and w2_local_t.shape[1] >= 128
            and w2_local_t.shape[1] % 128 == 0
        ):
            want_v2 = dspark_fused_markov.fused_markov_step_v2_enabled()
            self._use_fused_markov_step = (
                dspark_fused_markov.register_fused_markov_step_op(
                    self._markov_logit_scale,
                    use_v2=want_v2,
                )
            )
            self._use_fused_markov_step_v2 = bool(
                self._use_fused_markov_step and want_v2
            )
            if self._use_fused_markov_step:
                self._markov_step_ids = tuple(
                    torch.tensor([s], dtype=torch.int32, device=w2_weight.device)
                    for s in range(32)
                )
        if (
            self._markov_tp_size == 16
            and dspark_fused_markov.markov_small_ag_16_enabled()
            and w2_local_t.device.type == "tpu"
        ):
            self._use_markov_small_ag_16 = (
                dspark_fused_markov.prebuild_markov_small_ag_16(w2_weight.device)
            )
        # Opt-in draft-only FP8 lm_head (default off; 0.13 GiB/device at V_shard=16384):
        # quantizes a separate [H, V_shard] f8e4m3fn copy of lm_head for DSpark
        # draft logits while leaving target verification's BF16 lm_head untouched.
        want_lm_head_fp8 = (
            os.environ.get("TPU_DSPARK_LM_HEAD_FP8", "0").strip().lower()
            in ("1", "true", "yes", "on")
        )
        lm_weight = getattr(lm_head, "weight", None)
        lm_qm = getattr(lm_head, "quant_method", None)
        if (
            want_lm_head_fp8
            and isinstance(lm_weight, torch.Tensor)
            and lm_weight.ndim == 2
            and lm_weight.dtype == torch.bfloat16
            and lm_weight.shape[0] >= self._markov_vocab_valid_len
            and lm_weight.shape[1] >= 128
            and lm_weight.shape[1] % 128 == 0
            and self._markov_vocab_valid_len >= 128
            and self._markov_vocab_valid_len % 128 == 0
            and not getattr(lm_head, "weight_flipped", False)
            and getattr(lm_head, "bias", None) is None
            and getattr(lp, "soft_cap", None) is None
            and (
                lm_qm is None
                or type(lm_qm).__name__
                in ("UnquantizedEmbeddingMethod", "UnquantizedLinearMethod")
            )
            and lm_weight.device.type == "tpu"
        ):
            fp8_linear_op.register_fp8_linear_ops()
            with torch.no_grad():
                w_lm_f32 = lm_weight.detach()[: self._markov_vocab_valid_len].to(
                    torch.float32
                )
                amax = w_lm_f32.abs().amax(dim=-1)
                w_scale = torch.where(
                    amax > 0.0, amax * (1.0 / 448.0), torch.ones_like(amax)
                )
                w_inv = torch.where(
                    amax > 0.0, 448.0 / amax, torch.zeros_like(amax)
                )
                w_q = torch.clamp(
                    w_lm_f32 * w_inv.unsqueeze(-1), -448.0, 448.0
                ).to(torch.float8_e4m3fn)
                self._draft_lm_head_w_fp8_t = w_q.t().contiguous()
                self._draft_lm_head_w_scale = (
                    w_scale * self._markov_logit_scale
                ).contiguous()
                self._use_draft_lm_head_fp8 = True
        logger.info(
            "DSpark: enabled vocab-parallel sharded Markov argmax "
            "(tp=%d, local_vocab=[%d, %d), canonical_kn=%s, scale=%g, "
            "collective=%s, packed_ar=%s, small_ag_16=%s, fused_step=%s, "
            "fused_step_v2=%s, bf16_w2=%s, "
            "lm_head_fp8=%s, sharded_prob=%s, sharded_prob_gumbel=%s, "
            "keep_draft_probs_sharded=%s).",
            self._markov_tp_size,
            start,
            eff_end,
            list(self._local_markov_w2_weight_t.shape),
            self._markov_logit_scale,
            self._markov_collective,
            self._markov_packed_ar,
            self._use_markov_small_ag_16,
            self._use_fused_markov_step,
            self._use_fused_markov_step_v2,
            self._markov_bf16_w2,
            self._use_draft_lm_head_fp8,
            self._use_sharded_markov_prob,
            self._use_sharded_markov_prob_gumbel,
            self._keep_draft_probs_sharded,
        )

    def _compute_draft_logits_local_sharded(
        self, hidden: torch.Tensor
    ) -> torch.Tensor:
        """Compute local-vocab draft logits ``f32[N, V_shard]`` via either the
        opt-in draft-only FP8 lm_head copy or the shared BF16 lm_head."""
        assert self.draft_model is not None
        if (
            getattr(self, "_use_draft_lm_head_fp8", False)
            and self._draft_lm_head_w_fp8_t is not None
            and self._draft_lm_head_w_scale is not None
        ):
            x_bf16 = (
                hidden
                if hidden.dtype == torch.bfloat16
                else hidden.to(torch.bfloat16)
            )
            x_q, x_scale = fp8_linear_op.quantize_fp8_activations(x_bf16.contiguous())
            return fp8_linear_op.prequantized_fp8_matmul_f32(
                x_q,
                x_scale,
                self._draft_lm_head_w_fp8_t,
                self._draft_lm_head_w_scale,
            )
        logits_local = self.draft_model.compute_draft_logits_local(hidden)
        if logits_local.shape[-1] > self._markov_vocab_valid_len:
            logits_local = logits_local[..., : self._markov_vocab_valid_len]
        return logits_local

    @staticmethod
    def _tp_all_reduce_packed_stats(
        local_stats: torch.Tensor,
        rank_mask: torch.Tensor,
        tp_size: int,
    ) -> torch.Tensor:
        """0-ULP bit-exact packed ``[B, K] -> [B, TP, K]`` all-reduce via
        ``f32[K, TP * B]``.

        Eliminates 16x-64x TPU ``T(8,128)`` minor-dim padding bloat on tiny
        ``K in {2, 3, 5}`` Markov stats (e.g. ``f32[48, 16, 5]`` = 393 KB ->
        ``f32[5, 768]`` = 24 KB, 100% VMEM-resident).
        """
        b, k = local_stats.shape[0], local_stats.shape[1]
        local_t = local_stats.transpose(0, 1)  # [K, B]
        local_buf = (
            torch.where(rank_mask, local_t.unsqueeze(1), 0.0)
            .reshape(k, tp_size * b)
            .contiguous()
        )
        gathered_2d = tensor_model_parallel_all_reduce(local_buf)
        return gathered_2d.view(k, tp_size, b).permute(2, 1, 0)

    def _gather_markov_stats(
        self,
        local_stats: torch.Tensor,
        rank_mask_dev: torch.Tensor | None,
        tp_size: int,
    ) -> torch.Tensor:
        """All-gather ``f32[B, F] -> f32[B, TP, F]`` across TP in logical rank order."""
        if getattr(
            self, "_use_markov_small_ag_16", False
        ) and dspark_fused_markov.can_use_markov_small_ag_16(local_stats):
            return dspark_fused_markov.run_markov_small_ag_16(local_stats)
        if (
            getattr(self, "_markov_collective", "all_gather") == "all_reduce_sum"
            and rank_mask_dev is not None
        ):
            if getattr(self, "_markov_packed_ar", False):
                return self._tp_all_reduce_packed_stats(
                    local_stats, rank_mask_dev, tp_size
                )
            local_buf = torch.where(rank_mask_dev, local_stats.unsqueeze(1), 0.0)
            return tensor_model_parallel_all_reduce(local_buf)
        return tensor_model_parallel_all_gather(local_stats, dim=-1).view(
            local_stats.shape[0], tp_size, local_stats.shape[1]
        )

    def _gather_tp_argmax(
        self, local_max_vals: torch.Tensor, global_indices: torch.Tensor
    ) -> torch.Tensor:
        """Reduce ``(max_val, global_idx)`` across TP and pick the global argmax.

        Mirrors ``LogitsProcessor.get_top_tokens``: lowest token id wins ties,
        matching full-vocab ``torch.argmax`` under all three collective modes:

        - ``all_gather`` (default): ``all_gather`` ``f32[B, 2]``.
        - ``all_reduce_max``: bit-pack ``(ord_f32, ~global_idx)`` into signed
          ``int64[B]`` (8 B/req) and run ``all_reduce(MAX)``.
        - ``all_reduce_sum``: scatter ``f32[B, 2]`` into a bool-masked
          ``f32[B, TP, 2]`` slot (no ``0 * -inf`` NaN) and call
          ``tensor_model_parallel_all_reduce`` (uses SparseCore SUM AR fast path).
        """
        mode = getattr(self, "_markov_collective", "all_gather")
        if mode == "all_reduce_max" and not getattr(
            self, "_use_markov_small_ag_16", False
        ):
            packed = _pack_f32_idx_i64(local_max_vals, global_indices)
            return _unpack_idx_i64(_tp_all_reduce_max_i64(packed))
        local_pair = torch.stack(
            [local_max_vals.float(), global_indices.float()], dim=-1
        )
        gathered = self._gather_markov_stats(
            local_pair, self._markov_rank_mask, self._markov_tp_size
        )
        max_rank_idx = gathered[:, :, 0].argmax(dim=-1, keepdim=True)
        top_tokens = gathered[:, :, 1].gather(dim=-1, index=max_rank_idx)
        return top_tokens.squeeze(-1).to(torch.int64)

    def _observe_draft_aux(
        self, aux: torch.Tensor, chunk_index: int, chunk: DraftChunkInputs
    ) -> None:
        if not self.use_confidence_head:
            return
        if chunk_index == 0:
            self._draft_confidences = DraftConfidences([], [])
        confidences = self._draft_confidences
        assert confidences is not None
        confidences.chunks.append(aux)
        confidences.spans.append((chunk.start_index, chunk.num_reqs))

    def take_draft_confidences(self) -> DraftConfidences | None:
        """The last proposal's confidences; None once taken."""
        confidences, self._draft_confidences = self._draft_confidences, None
        return confidences

    @torch.compile(backend="tpu", fullgraph=True, dynamic=False)
    def _dflash_forward_and_sample(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        block_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Backbone forward + sequential greedy Markov sampling, in-graph.

        Dense layout: every query slot predicts the token at its position + 1,
        so all block_size slots are sampled (DFlash samples only the mask
        slots). Bonus-anchor layout: the anchor is a pure bonus token, so only
        the K mask slots (1..block_size-1) are sampled. Either way the Markov
        chain seeds from the anchor input id and runs a static K-iteration
        loop: embedding gather + rank-r bias + argmax.

        With ``use_confidence_head`` the second output is each sampled slot's
        acceptance confidence ``[padded_num_reqs, K]`` instead of the hidden
        states. A slot's confidence reads its hidden state and the previous
        token, never the token it drafts.
        """
        return DSparkProposer._forward_and_sample_impl(
            self, input_ids, positions, block_size
        )

    def _forward_and_sample_impl(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        block_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Unwrapped body shared by ``_dflash_forward_and_sample`` and the fused
        context-KV + draft graph."""
        assert self.draft_model is not None
        hidden = self.draft_model.model(
            input_ids=input_ids,
            positions=positions,
        )

        padded_num_reqs = hidden.shape[0] // block_size
        valid_hidden = hidden[: padded_num_reqs * block_size]

        ids_3d = input_ids[: padded_num_reqs * block_size].view(
            padded_num_reqs, block_size
        )
        prev = ids_3d[:, 0]
        draft_tokens = []
        markov_embeds = []
        sample_start = 0 if self.sample_from_anchor else 1
        spec_cfg = getattr(self, "speculative_config", None)
        num_k = (
            int(spec_cfg.num_speculative_tokens)
            if spec_cfg is not None
            else (block_size - sample_start)
        )
        sample_end = min(block_size, sample_start + num_k)

        if self._use_sharded_markov_argmax:
            assert self._local_markov_w2_weight_t is not None
            # Keep logits vocab-sharded across TP; add this rank's slice of
            # markov_w2 and gather only (max_val, global_idx) per step.
            logits_local = self._compute_draft_logits_local_sharded(valid_hidden)
            logits_3d = logits_local.view(
                padded_num_reqs, block_size, self._markov_vocab_valid_len
            )
            w2_local_t = self._local_markov_w2_weight_t
            head_dtype = self._markov_head_dtype
            start_dev = getattr(self, "_markov_vocab_start_t", None)
            if start_dev is None:
                start_dev = torch.tensor(
                    self._markov_vocab_start,
                    dtype=torch.int64,
                    device=valid_hidden.device,
                )
            for i in range(sample_start, sample_end):
                markov_embed = self.draft_model.markov_embed(prev)
                me = (
                    markov_embed.to(head_dtype)
                    if head_dtype is not None and head_dtype != markov_embed.dtype
                    else markov_embed
                )
                local_bias = torch.matmul(me, w2_local_t)
                if self._markov_logit_scale != 1.0:
                    local_bias = local_bias * self._markov_logit_scale
                local_vals, local_idx = (logits_3d[:, i] + local_bias).max(dim=-1)
                global_idx = local_idx.to(torch.int64) + start_dev
                draft_id = self._gather_tp_argmax(local_vals, global_idx)
                step = self.draft_model.map_draft_to_target(draft_id)
                draft_tokens.append(step)
                markov_embeds.append(markov_embed)
                prev = step
        else:
            # Draft-vocab logits for every slot; the Markov bias is added in
            # draft space and ids are remapped to target vocab after argmax.
            logits = self.draft_model.compute_draft_logits(valid_hidden)
            logits_3d = logits.view(padded_num_reqs, block_size, logits.shape[-1])
            for i in range(sample_start, sample_end):
                markov_embed = self.draft_model.markov_embed(prev)
                bias = self.draft_model.markov_bias(markov_embed)
                step = self.draft_model.map_draft_to_target(
                    (logits_3d[:, i] + bias).argmax(dim=-1)
                )
                draft_tokens.append(step)
                markov_embeds.append(markov_embed)
                prev = step
        draft_tokens_chunk = torch.stack(draft_tokens, dim=1)

        if not self.use_confidence_head:
            return draft_tokens_chunk, hidden
        sampled_hidden = valid_hidden.view(padded_num_reqs, block_size, -1)[
            :, sample_start:sample_end
        ]
        confidence = self.draft_model.compute_confidence(
            sampled_hidden.flatten(0, 1),
            torch.stack(markov_embeds, dim=1).flatten(0, 1),
        )
        return draft_tokens_chunk, confidence.view(padded_num_reqs, -1)

    def _call_fused_ctx_and_draft_prob(
        self,
        hidden_states: tuple[torch.Tensor, ...] | list[torch.Tensor] | torch.Tensor,
        ctx_positions: torch.Tensor,
        draft_md_tuple: tuple,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        block_size: int,
        sw1_layer_mask: tuple[bool, ...],
        temperatures: torch.Tensor,
        uniform_u: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Dispatch fused ctx-KV+probabilistic draft."""
        return self._tpu_fused_ctx_and_draft_prob(
            hidden_states,
            ctx_positions,
            draft_md_tuple,
            input_ids,
            positions,
            block_size,
            sw1_layer_mask,
            temperatures,
            uniform_u,
        )

    @torch.compile(backend="tpu", fullgraph=True, dynamic=False)
    def _tpu_fused_ctx_and_draft_prob(
        self,
        hidden_states: tuple[torch.Tensor, ...] | list[torch.Tensor] | torch.Tensor,
        ctx_positions: torch.Tensor,
        draft_md_tuple: tuple,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        block_size: int,
        sw1_layer_mask: tuple[bool, ...],
        temperatures: torch.Tensor,
        uniform_u: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single XLA graph fusing context-KV precompute+write and probabilistic
        Markov draft forward+sample (opt-in via ``TPU_DFLASH_FUSE_CTX_KV=1``).
        """
        self._precompute_and_update_kv_cache_impl(
            hidden_states,
            ctx_positions,
            draft_md_tuple,
            sw1_layer_mask=sw1_layer_mask,
        )
        return self._forward_and_sample_prob_impl(
            input_ids, positions, block_size, temperatures, uniform_u
        )

    @torch.compile(backend="tpu", fullgraph=True, dynamic=False)
    def _dflash_forward_and_sample_prob(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        block_size: int,
        temperatures: torch.Tensor,
        uniform_u: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Backbone forward + sequential probabilistic Markov sampling, in-graph.

        Returns ``(draft_tokens [B, K], aux, draft_probs [B, K, V_target])``.
        """
        return DSparkProposer._forward_and_sample_prob_impl(
            self, input_ids, positions, block_size, temperatures, uniform_u
        )

    def _forward_and_sample_prob_impl(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        block_size: int,
        temperatures: torch.Tensor,
        uniform_u: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Unwrapped body for probabilistic inverse-CDF Markov drafting.

        Samples each slot from the exact distribution ``q`` written to
        ``draft_probs`` (including after casting to ``_draft_probs_dtype`` so
        ``RejectionSampler`` never sees ``q(x) == 0`` on a sampled token).
        Rows with ``temperature <= 0`` (greedy rows in a mixed batch, plus
        padding rows) use ``argmax`` and exact one-hot ``q``.
        """
        assert self.draft_model is not None
        hidden = self.draft_model.model(
            input_ids=input_ids,
            positions=positions,
        )

        padded_num_reqs = hidden.shape[0] // block_size
        valid_hidden = hidden[: padded_num_reqs * block_size]
        ids_3d = input_ids[: padded_num_reqs * block_size].view(
            padded_num_reqs, block_size
        )
        prev = ids_3d[:, 0]
        sample_start = 0 if self.sample_from_anchor else 1
        spec_cfg = getattr(self, "speculative_config", None)
        num_k = (
            int(spec_cfg.num_speculative_tokens)
            if spec_cfg is not None
            else (block_size - sample_start)
        )
        sample_end = min(block_size, sample_start + num_k)

        probs_dtype = self._draft_probs_dtype
        temps_col = temperatures.to(torch.float32)
        if temps_col.ndim == 1:
            temps_col = temps_col.unsqueeze(-1)
        is_greedy = temps_col.squeeze(-1) <= 0.0
        safe_temps = torch.where(temps_col > 0.0, temps_col, torch.ones_like(temps_col))
        denom = safe_temps + _TEMPERATURE_EPS

        draft_tokens: list[torch.Tensor] = []
        draft_probs_steps: list[torch.Tensor] = []
        markov_embeds: list[torch.Tensor] = []

        if getattr(self, "_use_sharded_markov_prob", False):
            assert self._local_markov_w2_weight_t is not None
            v_local = self._markov_vocab_valid_len
            start = self._markov_vocab_start
            tp_size = self._markov_tp_size
            tp_rank = self._markov_tp_rank
            dev = valid_hidden.device
            start_dev = getattr(self, "_markov_vocab_start_t", None)
            if start_dev is None:
                start_dev = torch.tensor(start, dtype=torch.int64, device=dev)
            tp_rank_dev = getattr(self, "_markov_tp_rank_t", None)
            if tp_rank_dev is None:
                tp_rank_dev = torch.tensor(tp_rank, dtype=torch.int64, device=dev)
            rank_mask_dev = getattr(self, "_markov_rank_mask", None)
            if rank_mask_dev is None:
                rank_mask_dev = torch.zeros((1, tp_size, 1), dtype=torch.bool, device=dev)
                rank_mask_dev[0, tp_rank, 0] = True
            rank_mask_f32 = getattr(self, "_markov_rank_mask_f32", None)
            if rank_mask_f32 is None:
                rank_mask_f32 = torch.zeros((1, tp_size), dtype=torch.float32, device=dev)
                rank_mask_f32[0, tp_rank] = 1.0
            w2_local_t = self._local_markov_w2_weight_t
            head_dtype = self._markov_head_dtype
            use_gumbel = getattr(self, "_use_sharded_markov_prob_gumbel", False)
            global_tok_ids = self._markov_global_tok_ids
            if use_gumbel and global_tok_ids is None:
                global_tok_ids = torch.arange(
                    start,
                    start + v_local,
                    dtype=torch.int32,
                    device=dev,
                ).unsqueeze(0)
            use_fused_step = bool(
                use_gumbel
                and getattr(self, "_use_fused_markov_step", False)
                and self._markov_vocab_start_i32 is not None
                and len(getattr(self, "_markov_step_ids", ())) >= block_size
            )
            if use_fused_step:
                # Transpose valid_hidden [B, K, H] -> [K, B, H] BEFORE lm_head
                # (6.3 MB vs 25.2 MB as_strided on f32 logits) so each step's
                # slice logits_kbv[i] is contiguous [B, V_shard] for Pallas!
                hidden_kbh = (
                    valid_hidden.view(padded_num_reqs, block_size, -1)
                    .transpose(0, 1)
                    .contiguous()
                )
                logits_local = self._compute_draft_logits_local_sharded(
                    hidden_kbh.flatten(0, 1)
                )
                logits_kbv = logits_local.view(block_size, padded_num_reqs, v_local)
                logits_3d = None
            else:
                logits_local = self._compute_draft_logits_local_sharded(valid_hidden)
                logits_3d = logits_local.view(padded_num_reqs, block_size, v_local)
                logits_kbv = None

            local_exp_steps: list[torch.Tensor] = []
            my_scale_steps: list[torch.Tensor] = []
            greedy_id_steps: list[torch.Tensor] = []

            for step_idx, i in enumerate(range(sample_start, sample_end)):
                markov_embed = self.draft_model.markov_embed(prev)
                me = (
                    markov_embed.to(head_dtype)
                    if head_dtype is not None and head_dtype != markov_embed.dtype
                    else markov_embed
                )
                if use_fused_step:
                    assert (
                        logits_kbv is not None
                        and self._markov_vocab_start_i32 is not None
                        and global_tok_ids is not None
                    )
                    logits_step = logits_kbv[i]
                    if dspark_fused_markov.can_use_fused_markov_step(
                        logits_step,
                        me,
                        w2_local_t,
                        self._markov_logit_scale,
                        use_v2=self._use_fused_markov_step_v2,
                    ):
                        local_stats, local_exp = (
                            dspark_fused_markov.run_fused_markov_step(
                                logits_step,
                                me,
                                w2_local_t,
                                denom,
                                uniform_u[:, step_idx : step_idx + 1],
                                self._markov_vocab_start_i32,
                                self._markov_step_ids[step_idx],
                                logit_scale=self._markov_logit_scale,
                                use_v2=self._use_fused_markov_step_v2,
                            )
                        )
                        local_max_s = local_stats[:, 0:1] / denom
                    else:
                        local_bias = torch.matmul(me, w2_local_t)
                        if self._markov_logit_scale != 1.0:
                            local_bias = local_bias * self._markov_logit_scale
                        local_logits = logits_step + local_bias
                        local_max_raw, local_idx = local_logits.max(dim=-1)
                        global_greedy_idx = local_idx.to(torch.int64) + start_dev
                        local_scaled = local_logits.to(torch.float32) / denom
                        local_max_s = (
                            local_max_raw.to(torch.float32).unsqueeze(-1) / denom
                        )
                        local_exp = torch.exp(local_scaled - local_max_s)
                        local_sum = local_exp.sum(dim=-1)
                        g_local = _stateless_gumbel(
                            uniform_u[:, step_idx : step_idx + 1],
                            global_tok_ids,
                            step_idx,
                        )
                        local_g_max, local_g_rel = (local_scaled + g_local).max(dim=-1)
                        global_g_idx = local_g_rel.to(torch.int64) + start_dev
                        local_stats = torch.stack(
                            [
                                local_max_raw.float(),
                                global_greedy_idx.float(),
                                local_sum,
                                local_g_max,
                                global_g_idx.float(),
                            ],
                            dim=-1,
                        )
                    gathered = self._gather_markov_stats(
                        local_stats, rank_mask_dev, tp_size
                    )
                    max_rank_idx = gathered[:, :, 0].argmax(dim=-1, keepdim=True)
                    global_max_raw = gathered[:, :, 0].gather(
                        dim=-1, index=max_rank_idx
                    )
                    greedy_draft_id = (
                        gathered[:, :, 1]
                        .gather(dim=-1, index=max_rank_idx)
                        .squeeze(-1)
                        .to(torch.int64)
                    )
                    all_max_s = gathered[:, :, 0] / denom
                    global_max_s = global_max_raw / denom
                    global_sum = (
                        (gathered[:, :, 2] * torch.exp(all_max_s - global_max_s))
                        .sum(dim=-1, keepdim=True)
                        .clamp_min(1e-30)
                    )
                    my_scale = torch.exp(local_max_s - global_max_s) / global_sum
                    g_rank_idx = gathered[:, :, 3].argmax(dim=-1, keepdim=True)
                    sampled_draft_id = (
                        gathered[:, :, 4]
                        .gather(dim=-1, index=g_rank_idx)
                        .squeeze(-1)
                        .to(torch.int64)
                    )
                    draft_id = torch.where(
                        is_greedy, greedy_draft_id, sampled_draft_id
                    )
                    step = self.draft_model.map_draft_to_target(draft_id)
                    draft_tokens.append(step)
                    local_exp_steps.append(local_exp)
                    my_scale_steps.append(my_scale)
                    greedy_id_steps.append(greedy_draft_id)
                    markov_embeds.append(markov_embed)
                    prev = step
                    continue

                assert logits_3d is not None
                local_bias = torch.matmul(me, w2_local_t)
                if self._markov_logit_scale != 1.0:
                    local_bias = local_bias * self._markov_logit_scale
                local_logits = logits_3d[:, i] + local_bias

                if use_gumbel:
                    # 1-collective exact sharded categorical + online softmax:
                    # each TP rank computes local max, shifted exp/sum, and
                    # local Gumbel-Max winner, then shares 5 floats/req in ONE
                    # TP collective (4-hop VMEM AG, packed AR, or AG) with ZERO
                    # vocab-length cumsum and rank-identical HLO.
                    assert global_tok_ids is not None
                    local_max_raw, local_idx = local_logits.max(dim=-1)
                    global_greedy_idx = local_idx.to(torch.int64) + start_dev
                    local_scaled = local_logits.to(torch.float32) / denom
                    local_max_s = local_max_raw.to(torch.float32).unsqueeze(-1) / denom
                    local_exp = torch.exp(local_scaled - local_max_s)
                    local_sum = local_exp.sum(dim=-1)
                    g_local = _stateless_gumbel(
                        uniform_u[:, step_idx : step_idx + 1],
                        global_tok_ids,
                        step_idx,
                    )
                    local_g_max, local_g_rel = (local_scaled + g_local).max(dim=-1)
                    global_g_idx = local_g_rel.to(torch.int64) + start_dev
                    local_stats = torch.stack(
                        [
                            local_max_raw.float(),
                            global_greedy_idx.float(),
                            local_sum,
                            local_g_max,
                            global_g_idx.float(),
                        ],
                        dim=-1,
                    )
                    gathered = self._gather_markov_stats(
                        local_stats, rank_mask_dev, tp_size
                    )

                    max_rank_idx = gathered[:, :, 0].argmax(dim=-1, keepdim=True)
                    global_max_raw = gathered[:, :, 0].gather(
                        dim=-1, index=max_rank_idx
                    )
                    greedy_draft_id = (
                        gathered[:, :, 1]
                        .gather(dim=-1, index=max_rank_idx)
                        .squeeze(-1)
                        .to(torch.int64)
                    )
                    all_max_s = gathered[:, :, 0] / denom
                    global_max_s = global_max_raw / denom
                    global_sum = (
                        (gathered[:, :, 2] * torch.exp(all_max_s - global_max_s))
                        .sum(dim=-1, keepdim=True)
                        .clamp_min(1e-30)
                    )
                    my_scale = torch.exp(local_max_s - global_max_s) / global_sum
                    local_probs_stored = (local_exp * my_scale).to(probs_dtype)

                    g_rank_idx = gathered[:, :, 3].argmax(dim=-1, keepdim=True)
                    sampled_draft_id = (
                        gathered[:, :, 4]
                        .gather(dim=-1, index=g_rank_idx)
                        .squeeze(-1)
                        .to(torch.int64)
                    )
                else:
                    # Rank-invariant online-softmax + inverse-CDF sampling:
                    # 1) Avoid small (B, 1)/(B, 2) all_gather(dim=-1) and Python
                    #    rank/start constants in XLA HLO (under --xla_tpu_enable_
                    #    sparse_core_collective_offload_all_gather=true, rank-
                    #    specialized HLOs corrupt the trailing all_gather(dim=-1)).
                    # 2) One bool-masked f32[B, TP, 3] collective exchanges
                    #    (local_max_raw, global_idx, local_sum) together.
                    local_max_raw, local_idx = local_logits.max(dim=-1)
                    global_idx = local_idx.to(torch.int64) + start_dev
                    local_scaled = local_logits.to(torch.float32) / denom
                    local_max_s = local_max_raw.to(torch.float32).unsqueeze(-1) / denom
                    local_exp = torch.exp(local_scaled - local_max_s)
                    local_sum = local_exp.sum(dim=-1)

                    stats_in = torch.stack(
                        [local_max_raw.float(), global_idx.float(), local_sum],
                        dim=-1,
                    )
                    stats = self._gather_markov_stats(
                        stats_in, rank_mask_dev, tp_size
                    )

                    max_rank_idx = stats[:, :, 0].argmax(dim=-1, keepdim=True)
                    global_max_raw = stats[:, :, 0].gather(
                        dim=-1, index=max_rank_idx
                    )
                    greedy_draft_id = (
                        stats[:, :, 1]
                        .gather(dim=-1, index=max_rank_idx)
                        .squeeze(-1)
                        .to(torch.int64)
                    )
                    all_max_s = stats[:, :, 0] / denom
                    global_max_s = global_max_raw / denom
                    all_sums = stats[:, :, 2] * torch.exp(all_max_s - global_max_s)
                    rank_cum_hi = torch.cumsum(all_sums, dim=-1)
                    global_sum = rank_cum_hi[:, -1:].clamp_min(1e-30)

                    exp_ratio = torch.exp(local_max_s - global_max_s)
                    local_probs_stored = (local_exp * (exp_ratio / global_sum)).to(
                        probs_dtype
                    )

                    # Exact sharded inverse-CDF aligned with global_max_s scale.
                    thresh = uniform_u[:, step_idx : step_idx + 1] * global_sum
                    rank_hit = rank_cum_hi > thresh
                    win_rank = torch.where(
                        rank_hit.any(dim=-1),
                        rank_hit.to(torch.int32).argmax(dim=-1),
                        all_sums.argmax(dim=-1),
                    )
                    rank_lo = (rank_cum_hi * rank_mask_f32).sum(
                        dim=-1, keepdim=True
                    ) - (all_sums * rank_mask_f32).sum(dim=-1, keepdim=True)
                    local_cdf = torch.cumsum(local_exp * exp_ratio, dim=-1)
                    local_hit = local_cdf > (thresh - rank_lo)
                    local_tok_rel = torch.where(
                        local_hit.any(dim=-1),
                        local_hit.to(torch.int32).argmax(dim=-1),
                        local_exp.argmax(dim=-1),
                    )
                    # Guard subnormal underflow in probs_dtype (only possible <1e-38).
                    chosen_p = local_probs_stored.gather(
                        -1, local_tok_rel.unsqueeze(-1)
                    ).squeeze(-1)
                    local_tok_rel = torch.where(
                        chosen_p > 0, local_tok_rel, local_exp.argmax(dim=-1)
                    )
                    local_tok_global = (local_tok_rel.to(torch.int64) + start_dev).to(
                        torch.float32
                    )
                    is_winner = win_rank.to(torch.int64) == tp_rank_dev
                    sampled_draft_id = tensor_model_parallel_all_reduce(
                        torch.where(
                            is_winner,
                            local_tok_global,
                            torch.zeros_like(local_tok_global),
                        )
                    ).to(torch.int64)

                draft_id = torch.where(is_greedy, greedy_draft_id, sampled_draft_id)
                in_shard = (greedy_draft_id >= start_dev) & (
                    greedy_draft_id < start_dev + v_local
                )
                local_oh = F.one_hot(
                    (greedy_draft_id - start_dev).clamp(0, v_local - 1),
                    num_classes=v_local,
                ).to(probs_dtype)
                local_oh = torch.where(
                    in_shard.unsqueeze(-1), local_oh, torch.zeros_like(local_oh)
                )
                local_probs_out = torch.where(
                    is_greedy.unsqueeze(-1), local_oh, local_probs_stored
                )

                step = self.draft_model.map_draft_to_target(draft_id)
                draft_tokens.append(step)
                draft_probs_steps.append(local_probs_out)
                markov_embeds.append(markov_embed)
                prev = step

            draft_tokens_chunk = torch.stack(draft_tokens, dim=1)
            if use_fused_step:
                assert global_tok_ids is not None
                local_exp_all = torch.stack(local_exp_steps, dim=1)
                my_scale_all = torch.stack(my_scale_steps, dim=1)
                greedy_id_all = torch.stack(greedy_id_steps, dim=1)
                local_probs_stored_all = (local_exp_all * my_scale_all).to(probs_dtype)
                is_greedy_col = (
                    global_tok_ids.unsqueeze(0)
                    == greedy_id_all.to(torch.int32).unsqueeze(-1)
                )
                local_probs_stack = torch.where(
                    is_greedy.view(padded_num_reqs, 1, 1),
                    is_greedy_col.to(probs_dtype),
                    local_probs_stored_all,
                )
            else:
                local_probs_stack = torch.stack(draft_probs_steps, dim=1)
            if self._keep_draft_probs_sharded:
                draft_probs_chunk = local_probs_stack
            else:
                draft_probs_chunk = tensor_model_parallel_all_gather(
                    local_probs_stack, dim=-1
                )
        else:
            logits = self.draft_model.compute_draft_logits(valid_hidden)
            draft_vocab = logits.shape[-1]
            logits_3d = logits.view(padded_num_reqs, block_size, draft_vocab)

            d2t = getattr(self.draft_model, "draft_id_to_target_id", None)
            target_ids_expanded: torch.Tensor | None = None
            target_vocab_size = draft_vocab
            if d2t is not None:
                target_vocab_size = int(self.vllm_config.model_config.get_vocab_size())
                target_ids = torch.arange(
                    draft_vocab, device=logits.device, dtype=torch.int64
                ) + d2t.to(torch.int64)
                target_ids_expanded = target_ids.unsqueeze(0).expand(
                    padded_num_reqs, -1
                )

            for step_idx, i in enumerate(range(sample_start, sample_end)):
                markov_embed = self.draft_model.markov_embed(prev)
                bias = self.draft_model.markov_bias(markov_embed)
                step_logits = logits_3d[:, i] + bias

                greedy_draft_id = step_logits.argmax(dim=-1)
                probs_f32 = torch.softmax(step_logits.to(torch.float32) / denom, dim=-1)
                probs_stored = probs_f32.to(probs_dtype)
                sampled_draft_id = _categorical_sample_cdf(
                    probs_stored.to(torch.float32),
                    uniform_u[:, step_idx : step_idx + 1],
                )
                draft_id = torch.where(is_greedy, greedy_draft_id, sampled_draft_id)
                greedy_one_hot = F.one_hot(greedy_draft_id, num_classes=draft_vocab).to(
                    probs_dtype
                )
                probs_out = torch.where(
                    is_greedy.unsqueeze(-1), greedy_one_hot, probs_stored
                )
                if target_ids_expanded is not None:
                    target_probs = torch.zeros(
                        (padded_num_reqs, target_vocab_size),
                        dtype=probs_dtype,
                        device=probs_out.device,
                    ).scatter(1, target_ids_expanded, probs_out)
                else:
                    target_probs = probs_out

                step = self.draft_model.map_draft_to_target(draft_id)
                draft_tokens.append(step)
                draft_probs_steps.append(target_probs)
                markov_embeds.append(markov_embed)
                prev = step

            draft_tokens_chunk = torch.stack(draft_tokens, dim=1)
            draft_probs_chunk = torch.stack(draft_probs_steps, dim=1)

        if not self.use_confidence_head:
            return draft_tokens_chunk, hidden, draft_probs_chunk
        sampled_hidden = valid_hidden.view(padded_num_reqs, block_size, -1)[
            :, sample_start:sample_end
        ]
        confidence = self.draft_model.compute_confidence(
            sampled_hidden.flatten(0, 1),
            torch.stack(markov_embeds, dim=1).flatten(0, 1),
        )
        return draft_tokens_chunk, confidence.view(padded_num_reqs, -1), draft_probs_chunk

    @torch.no_grad()
    def propose(
        self,
        sampled_token_ids: list[list[int]] | None,
        discard_sampled_tokens_req_indices: list[int],
        num_rejected_tokens_np: np.ndarray | None,
        scheduler_output,
        return_device: bool = False,
        next_tokens_per_chunk: list[torch.Tensor] | None = None,
        device_seed: list[torch.Tensor] | None = None,
    ) -> list[list[int]] | list[torch.Tensor]:
        # Release prior step's [B, K, V] draft probabilities BEFORE allocating
        # the next step's buffers (verify for the prior step has already run).
        self._last_draft_probs = None

        runner = self.runner
        if (
            not self.probabilistic_drafting
            or runner.input_batch.num_reqs == 0
            or runner.input_batch.all_greedy
        ):
            return super().propose(
                sampled_token_ids,
                discard_sampled_tokens_req_indices,
                num_rejected_tokens_np,
                scheduler_output,
                return_device=return_device,
                next_tokens_per_chunk=next_tokens_per_chunk,
                device_seed=device_seed,
            )

        chunks = self.draft_chunks
        if not chunks:
            raise RuntimeError("DSpark propose called but no draft chunks captured.")

        block_size = self.block_size
        k = self.speculative_config.num_speculative_tokens
        device = runner.device
        sampling_generator = runner._get_sampling_generator()
        req_ids = runner.input_batch.req_ids
        temps_all_cpu = runner.input_batch.temperature_cpu_tensor

        # Single-chunk fused decode fast path (`TPU_DFLASH_FUSE_CTX_KV=1`):
        # combine context-KV precompute+write and probabilistic draft
        # forward+sample into one compiled XLA graph, skipping the inter-module
        # `barrier-cores` stall (~385 us on TPU v7x).
        if len(chunks) == 1 and self._fuse_ctx_kv_enabled():
            chunk = chunks[0]
            self._require_aux_hidden_states(chunk)
            target_hidden = chunk.aux_hidden_states
            is_sp_aux, num_ctx = self._is_sp_sharded_aux(
                target_hidden, chunk.position_ids, chunk.hidden_states
            )
            next_tokens_device = (
                next_tokens_per_chunk[0] if next_tokens_per_chunk else None
            )
            chunk_seed = device_seed[0] if device_seed is not None else None
            input_ids, positions, seq_lens = self._prepare_dflash_inputs(
                chunk, next_tokens_device=next_tokens_device, device_seed=chunk_seed
            )
            padded_len = input_ids.shape[0]
            padded_num_reqs = padded_len // block_size
            fused_pairs = getattr(self, "_fused_pairs_set", None)
            if fused_pairs is None:
                fused_pairs = set(self._fused_ctx_draft_pairs())
                self._fused_pairs_set = fused_pairs
            use_fused = (not is_sp_aux) and ((num_ctx, padded_len) in fused_pairs)
            draft_attn_metadata = self._build_draft_attn_metadata(
                chunk, padded_len, seq_lens
            )
            token_padding.mark_padding(chunk.num_reqs * block_size, padded_len)

            temps_cpu = torch.zeros((padded_num_reqs, 1), dtype=torch.float32)
            start = chunk.start_index
            end = start + chunk.num_reqs
            temps_cpu[: chunk.num_reqs, 0].copy_(temps_all_cpu[start:end])
            temps_dev = temps_cpu.to(device, non_blocking=True)
            uniform_u = torch.rand(
                (padded_num_reqs, k),
                dtype=torch.float32,
                device=device,
                generator=sampling_generator,
            )

            if use_fused:
                ctx_positions = chunk.position_ids
                if ctx_positions.dim() > 1:
                    ctx_positions = ctx_positions[0]
                ctx_positions = ctx_positions[:num_ctx]
                ctx_md_tuple = self._build_draft_layer_metadata(chunk.attn_metadata)
                sw1_mask = self._prepare_sw1_layer_mask()
                with (
                    set_forward_context(
                        draft_attn_metadata,
                        self.vllm_config,
                        num_tokens=padded_len,
                        num_tokens_across_dp=runner._dp_num_tokens_across_dp(
                            padded_len
                        ),
                    ),
                    set_vllm_model_wrapper_context(
                        mesh=self.runner.mesh, vllm_config=self.vllm_config
                    ),
                    self._draft_small_all_reduce_ctx(),
                ):
                    draft_tokens_chunk, draft_aux, draft_probs_chunk = (
                        self._call_fused_ctx_and_draft_prob(
                            target_hidden,
                            ctx_positions,
                            ctx_md_tuple,
                            input_ids,
                            positions,
                            block_size,
                            sw1_mask,
                            temps_dev,
                            uniform_u,
                        )
                    )
            else:
                self._update_context_kv(chunks)
                with (
                    set_forward_context(
                        draft_attn_metadata,
                        self.vllm_config,
                        num_tokens=padded_len,
                        num_tokens_across_dp=runner._dp_num_tokens_across_dp(
                            padded_len
                        ),
                    ),
                    set_vllm_model_wrapper_context(
                        mesh=self.runner.mesh, vllm_config=self.vllm_config
                    ),
                    self._draft_small_all_reduce_ctx(),
                ):
                    draft_tokens_chunk, draft_aux, draft_probs_chunk = (
                        self._dflash_forward_and_sample_prob(
                            input_ids, positions, block_size, temps_dev, uniform_u
                        )
                    )

            self._maybe_debug_dump(
                chunk,
                next_tokens_device,
                chunk_seed,
                input_ids,
                positions,
                seq_lens,
                draft_tokens_chunk,
                draft_attn_metadata,
            )
            req_to_slot = {req_ids[start + r]: r for r in range(chunk.num_reqs)}
            self._observe_draft_aux(draft_aux, 0, chunk)
            self._last_draft_probs = DraftProbabilities(
                req_to_slot=req_to_slot,
                chunks=[draft_probs_chunk],
                k=k,
                vocab_size=int(draft_probs_chunk.shape[-1]),
            )
            if return_device:
                return [draft_tokens_chunk]
            return draft_tokens_chunk.cpu().tolist()[: chunk.num_reqs]

        extra_chunks = self._update_context_kv(chunks)

        draft_tokens_per_chunk: list[torch.Tensor] = []
        draft_probs_per_chunk: list[torch.Tensor] = []
        req_to_slot: dict[str, int] = {}
        row_offset = 0
        vocab_size = 0

        for i, chunk in enumerate(chunks):
            next_tokens_device = (
                next_tokens_per_chunk[i] if next_tokens_per_chunk else None
            )
            chunk_seed = device_seed[i] if device_seed is not None else None
            input_ids, positions, seq_lens = self._prepare_dflash_inputs(
                chunk, next_tokens_device=next_tokens_device, device_seed=chunk_seed
            )
            padded_len = input_ids.shape[0]
            padded_num_reqs = padded_len // block_size
            draft_attn_metadata = self._build_draft_attn_metadata(
                chunk, padded_len, seq_lens
            )
            token_padding.mark_padding(chunk.num_reqs * block_size, padded_len)

            temps_cpu = torch.zeros((padded_num_reqs, 1), dtype=torch.float32)
            start = chunk.start_index
            end = start + chunk.num_reqs
            temps_cpu[: chunk.num_reqs, 0].copy_(temps_all_cpu[start:end])
            temps_dev = temps_cpu.to(device, non_blocking=True)
            uniform_u = torch.rand(
                (padded_num_reqs, k),
                dtype=torch.float32,
                device=device,
                generator=sampling_generator,
            )

            with (
                set_forward_context(
                    draft_attn_metadata,
                    self.vllm_config,
                    num_tokens=padded_len,
                    num_tokens_across_dp=runner._dp_num_tokens_across_dp(padded_len),
                ),
                set_vllm_model_wrapper_context(
                    mesh=self.runner.mesh, vllm_config=self.vllm_config
                ),
                self._draft_small_all_reduce_ctx(),
            ):
                draft_tokens_chunk, draft_aux, draft_probs_chunk = (
                    self._dflash_forward_and_sample_prob(
                        input_ids, positions, block_size, temps_dev, uniform_u
                    )
                )

            if i == 0:
                self._maybe_debug_dump(
                    chunk,
                    next_tokens_device,
                    chunk_seed,
                    input_ids,
                    positions,
                    seq_lens,
                    draft_tokens_chunk,
                    draft_attn_metadata,
                )
            draft_tokens_per_chunk.append(draft_tokens_chunk)
            draft_probs_per_chunk.append(draft_probs_chunk)
            vocab_size = int(draft_probs_chunk.shape[-1])
            for r in range(chunk.num_reqs):
                req_to_slot[req_ids[start + r]] = row_offset + r
            row_offset += padded_num_reqs
            self._observe_draft_aux(draft_aux, i, chunk)

        for _ in range(extra_chunks):
            self._dp_dummy_forward()

        self._last_draft_probs = DraftProbabilities(
            req_to_slot=req_to_slot,
            chunks=draft_probs_per_chunk,
            k=k,
            vocab_size=vocab_size,
        )

        if return_device:
            return draft_tokens_per_chunk

        draft_tokens_list: list[list[int]] = []
        for tokens, chunk in zip(draft_tokens_per_chunk, chunks):
            draft_tokens_list.extend(tokens.cpu().tolist()[: chunk.num_reqs])
        return draft_tokens_list

    def gather_draft_probs_for_chunk(
        self,
        req_ids: Sequence[str],
        cur_start_idx: int,
        cur_end_idx: int,
        draft_lengths_cpu: np.ndarray,
        padded_logits_length: int,
        draft_token_ids: torch.Tensor,
        device: torch.device,
        *,
        target_vocab_size: int | None = None,
        vocab_start: torch.Tensor | None = None,
        all_gather_fn=None,
    ) -> torch.Tensor | None:
        """Gather stored ``[padded_logits_length, V]`` draft distributions for a
        spec-verify chunk, aligned with ``SpeculativeDecodingManager``'s
        contiguous ``(req, 0..n_d-1)`` row layout.

        Returns ``None`` if no probabilistic proposal is active or the chunk has
        zero draft tokens. Any unmatched live row (e.g. mixed transition) falls
        back to an exact one-hot distribution at ``draft_token_ids[row]``.

        Supports seamless width adaptation between sharded (``V_shard``) and
        full-vocab (``V_full``) verify steps when ``target_vocab_size`` is
        passed: if draft probs were kept sharded but this verify step falls back
        to full logits (e.g. ``logprobs`` or grammar), gathers on the fly; if
        draft probs are full-vocab and verify is sharded, narrows to this
        rank's shard.
        """
        stored = self._last_draft_probs
        if stored is None or padded_logits_length == 0:
            return None

        num_chunk_reqs = cur_end_idx - cur_start_idx
        gather_idx = np.zeros(padded_logits_length, dtype=np.int64)
        unmatched_rows: list[int] = []
        req_to_slot = stored.req_to_slot
        stored_k = stored.k
        cursor = 0

        for local_r in range(num_chunk_reqs):
            n_d = int(draft_lengths_cpu[local_r])
            if n_d <= 0:
                continue
            slot = req_to_slot.get(req_ids[cur_start_idx + local_r])
            if slot is not None and n_d <= stored_k:
                base = slot * stored_k
                gather_idx[cursor : cursor + n_d] = np.arange(
                    base, base + n_d, dtype=np.int64
                )
            else:
                for p in range(n_d):
                    if slot is not None and p < stored_k:
                        gather_idx[cursor + p] = slot * stored_k + p
                    else:
                        unmatched_rows.append(cursor + p)
            cursor += n_d

        if cursor == 0:
            return None

        need_gather = (
            target_vocab_size is not None and stored.vocab_size < target_vocab_size
        )
        need_narrow = (
            target_vocab_size is not None and stored.vocab_size > target_vocab_size
        )
        ag = (
            tensor_model_parallel_all_gather
            if all_gather_fn is None
            else all_gather_fn
        )

        def _adapt_width(t: torch.Tensor) -> torch.Tensor:
            if need_gather:
                assert target_vocab_size is not None
                gathered = ag(t, dim=-1)
                if gathered.shape[-1] > target_vocab_size:
                    gathered = gathered[..., :target_vocab_size]
                return gathered
            if need_narrow:
                assert target_vocab_size is not None
                if self._markov_vocab_valid_len == target_vocab_size:
                    shard_start = self._markov_vocab_start
                else:
                    shard_start = self._markov_tp_rank * target_vocab_size
                return t.narrow(-1, shard_start, target_vocab_size)
            return t

        if len(stored.chunks) == 1:
            flat_probs = stored.chunks[0].view(-1, stored.vocab_size)
            # Zero-copy identity fast path (common steady-state decode case):
            # when verify rows map 1:1 to flat_probs[0:cursor] with matching
            # padded length and zero unmatched rows, skip eager H2D + gather.
            if (
                not unmatched_rows
                and flat_probs.shape[0] == padded_logits_length
                and np.array_equal(
                    gather_idx[:cursor], np.arange(cursor, dtype=np.int64)
                )
            ):
                return _adapt_width(flat_probs)
        else:
            flat_probs = torch.cat(
                [c.view(-1, stored.vocab_size) for c in stored.chunks], dim=0
            )
        idx_dev = torch.from_numpy(gather_idx).to(device, non_blocking=True)
        out = _adapt_width(flat_probs.index_select(0, idx_dev))

        if unmatched_rows:
            if not self._unmatched_draft_probs_warned:
                self._unmatched_draft_probs_warned = True
                logger.warning(
                    "DSpark probabilistic drafting: %d verify row(s) missing "
                    "stored draft_probs; falling back to exact one-hot rows.",
                    len(unmatched_rows),
                )
            row_t = torch.tensor(unmatched_rows, dtype=torch.int64, device=device)
            raw_tok = draft_token_ids.index_select(0, row_t).to(torch.int64)
            out_v = out.shape[-1]
            out = out.clone()
            out[row_t] = 0.0
            if vocab_start is not None and not need_gather:
                v_start = vocab_start.to(torch.int64)
                in_shard = (raw_tok >= v_start) & (raw_tok < v_start + out_v)
                local_tok = (raw_tok - v_start).clamp(0, max(out_v - 1, 0))
                out[row_t, local_tok] = in_shard.to(out.dtype)
            else:
                tok_t = raw_tok.clamp(min=0, max=max(out_v - 1, 0))
                out[row_t, tok_t] = 1.0
        return out

    def _dummy_draft_forward_prob(
        self,
        num_tokens: int,
        use_max_model_len: bool,
        sync: bool,
    ) -> None:
        """One probabilistic draft forward on constant dummies for precompile."""
        runner = self.runner
        block_size = self.block_size
        k = self.speculative_config.num_speculative_tokens
        if num_tokens < block_size:
            raise ValueError(
                f"DSpark draft-forward bucket {num_tokens} is smaller than "
                f"its query block size {block_size}"
            )
        actual_num_reqs = num_tokens // block_size
        num_tokens_per_req = num_tokens // actual_num_reqs
        input_ids = torch.zeros((num_tokens,), dtype=torch.int32, device=runner.device)
        positions = torch.zeros((num_tokens,), dtype=torch.int32, device=runner.device)
        query_lens = [num_tokens_per_req] * actual_num_reqs
        query_start_loc = torch.cumsum(
            torch.tensor([0] + query_lens, dtype=torch.int32), dim=0, dtype=torch.int32
        ).to(runner.device)
        seq_lens = (
            torch.ones((actual_num_reqs,), dtype=torch.int32, device=runner.device)
            * num_tokens_per_req
        )
        request_distribution = torch.tensor(
            self._draft_request_distribution(actual_num_reqs),
            dtype=torch.int32,
            device=runner.device,
        )
        per_layer_attn_metadata = self._build_attn_metadata_for_draft(
            num_reqs=actual_num_reqs,
            start_index=0,
            use_max_model_len=use_max_model_len,
            seq_lens=seq_lens,
            query_start_loc=query_start_loc,
            request_distribution=request_distribution,
            position_ids_override=positions,
            padded_num_reqs=actual_num_reqs,
        )
        temps = torch.ones(
            (actual_num_reqs, 1), dtype=torch.float32, device=runner.device
        )
        uniform_u = torch.full(
            (actual_num_reqs, k), 0.5, dtype=torch.float32, device=runner.device
        )
        token_padding.mark_padding(0, num_tokens)
        with (
            set_forward_context(
                per_layer_attn_metadata,
                self.vllm_config,
                num_tokens=num_tokens,
                num_tokens_across_dp=runner._dp_num_tokens_across_dp(num_tokens),
            ),
            set_vllm_model_wrapper_context(
                mesh=self.runner.mesh, vllm_config=self.vllm_config
            ),
            self._draft_small_all_reduce_ctx(),
        ):
            draft_tokens_chunk, _, draft_probs_chunk = (
                self._dflash_forward_and_sample_prob(
                    input_ids, positions, block_size, temps, uniform_u
                )
            )
            synchronize_tensors(draft_tokens_chunk, wait=sync)
            del draft_probs_chunk

    def _dummy_fused_ctx_and_draft_prob(
        self,
        ctx_tokens: int,
        draft_tokens: int,
        use_max_model_len: bool,
        sync: bool,
    ) -> None:
        """One fused context-KV update + probabilistic draft forward on dummies."""
        runner = self.runner
        block_size = self.block_size
        k = self.speculative_config.num_speculative_tokens
        if draft_tokens < block_size:
            raise ValueError(
                f"DSpark draft-forward bucket {draft_tokens} is smaller than "
                f"its query block size {block_size}"
            )
        if use_max_model_len:
            ctx_num_reqs = runner.num_reqs_max_model_len
            ctx_num_blocks = runner.max_num_blocks_per_req
        else:
            assert runner.num_reqs_most_model_len is not None
            assert runner.num_blocks_per_most_len_req is not None
            ctx_num_reqs = runner.num_reqs_most_model_len
            ctx_num_blocks = runner.num_blocks_per_most_len_req
        dummy_hidden, dummy_ctx_md = self._dummy_kv_update_inputs(
            ctx_tokens, ctx_num_reqs, ctx_num_blocks
        )
        dummy_ctx_positions = dummy_ctx_md.input_positions
        assert dummy_ctx_positions is not None
        assert self.draft_model is not None
        ctx_md_tuple = tuple([dummy_ctx_md] * len(self.draft_model.model.layers))

        input_ids = torch.zeros((draft_tokens,), dtype=torch.int32, device=runner.device)
        positions = torch.zeros((draft_tokens,), dtype=torch.int32, device=runner.device)
        actual_num_reqs = draft_tokens // block_size
        num_tokens_per_req = draft_tokens // actual_num_reqs
        query_lens = [num_tokens_per_req] * actual_num_reqs
        query_start_loc = torch.cumsum(
            torch.tensor([0] + query_lens, dtype=torch.int32), dim=0, dtype=torch.int32
        ).to(runner.device)
        seq_lens = (
            torch.ones((actual_num_reqs,), dtype=torch.int32, device=runner.device)
            * num_tokens_per_req
        )
        request_distribution = torch.tensor(
            self._draft_request_distribution(actual_num_reqs),
            dtype=torch.int32,
            device=runner.device,
        )
        per_layer_attn_metadata = self._build_attn_metadata_for_draft(
            num_reqs=actual_num_reqs,
            start_index=0,
            use_max_model_len=use_max_model_len,
            seq_lens=seq_lens,
            query_start_loc=query_start_loc,
            request_distribution=request_distribution,
            position_ids_override=positions,
            padded_num_reqs=actual_num_reqs,
        )
        temps = torch.ones(
            (actual_num_reqs, 1), dtype=torch.float32, device=runner.device
        )
        uniform_u = torch.full(
            (actual_num_reqs, k), 0.5, dtype=torch.float32, device=runner.device
        )
        token_padding.mark_padding(0, draft_tokens)
        sw1_mask = self._prepare_sw1_layer_mask()
        with (
            set_forward_context(
                per_layer_attn_metadata,
                self.vllm_config,
                num_tokens=draft_tokens,
                num_tokens_across_dp=runner._dp_num_tokens_across_dp(draft_tokens),
            ),
            set_vllm_model_wrapper_context(
                mesh=self.runner.mesh, vllm_config=self.vllm_config
            ),
            self._draft_small_all_reduce_ctx(),
        ):
            draft_tokens_chunk, _, draft_probs_chunk = (
                self._call_fused_ctx_and_draft_prob(
                    dummy_hidden,
                    dummy_ctx_positions,
                    ctx_md_tuple,
                    input_ids,
                    positions,
                    block_size,
                    sw1_mask,
                    temps,
                    uniform_u,
                )
            )
            synchronize_tensors(draft_tokens_chunk, wait=sync)
            del draft_probs_chunk

    @torch.no_grad()
    def precompile(self) -> None:
        super().precompile()
        if not self.probabilistic_drafting or self.draft_model is None:
            return
        runner = self.runner
        draft_buckets = self.draft_forward_buckets()
        logger.info(
            "Precompiling DSpark probabilistic draft buckets (%s, dtype=%s)...",
            draft_buckets,
            self._draft_probs_dtype,
        )
        with runner._precompile_timed("dspark probabilistic pass"):
            for num_tokens in draft_buckets:
                self._dummy_draft_forward_prob(
                    num_tokens=num_tokens, use_max_model_len=True, sync=True
                )
                if runner.most_model_len is not None:
                    self._dummy_draft_forward_prob(
                        num_tokens=num_tokens, use_max_model_len=False, sync=True
                    )
            if self._fuse_ctx_kv_enabled():
                fused_pairs = self._fused_ctx_draft_pairs()
                self._fused_pairs_set = set(fused_pairs)
                logger.info(
                    "DSpark: TPU_DFLASH_FUSE_CTX_KV enabled; precompiling %d "
                    "fused probabilistic (ctx, draft) pairs: %s",
                    len(fused_pairs),
                    fused_pairs,
                )
                for ctx_tokens, draft_tokens in fused_pairs:
                    self._dummy_fused_ctx_and_draft_prob(
                        ctx_tokens=ctx_tokens,
                        draft_tokens=draft_tokens,
                        use_max_model_len=True,
                        sync=True,
                    )
                    if runner.most_model_len is not None:
                        self._dummy_fused_ctx_and_draft_prob(
                            ctx_tokens=ctx_tokens,
                            draft_tokens=draft_tokens,
                            use_max_model_len=False,
                            sync=True,
                        )
