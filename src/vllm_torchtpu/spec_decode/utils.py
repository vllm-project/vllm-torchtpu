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
from __future__ import annotations

import contextlib
import copy
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn import Parameter
from vllm.distributed.parallel_state import get_tp_group
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.models.utils import PPMissingLayer

from vllm_torchtpu.layers.adapter.sample.top_k_top_p import gumbel_noise_from_uniform
from vllm_torchtpu.layers.core.attention_metadata import stage_h2d_upload
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.utils import synchronize_tensors

logger = init_logger(__name__)


if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.model_executor.models.interfaces import SupportsMultiModal

    from vllm_torchtpu.layers.core.attention_metadata import (
        AttentionMetadataBuilderContext,
    )
    from vllm_torchtpu.runner.pcp.sharding_plan import PcpDraftLayout


def sample_draft_tokens(
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    uniform: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Samples a token per row of `logits` `[rows, vocab]` at `temperatures`
    (`[rows]` or `[rows, 1]`; 0 takes the argmax) and returns it with q,
    softmax(logits / T) float32: no top-k/top-p, so q is the exact proposal."""
    temps = temperatures.reshape(-1, 1).to(torch.float32)
    is_greedy = temps <= 0
    scaled = logits.to(torch.float32) / torch.where(is_greedy, 1.0, temps)
    probs = torch.softmax(scaled, dim=-1)
    # Gumbel-max in logit space: argmax(scaled - log(-log u)) ~ softmax(scaled).
    sampled = torch.argmax(scaled + gumbel_noise_from_uniform(uniform), dim=-1)
    greedy = torch.argmax(logits, dim=-1)
    token_ids = torch.where(is_greedy.squeeze(-1), greedy, sampled)
    return token_ids, probs


def verify_window_len(spec_config: Any) -> int:
    """Query length of a full speculative verify window: the last accepted
    token plus K drafts."""
    return spec_config.num_speculative_tokens + 1


def fit_rows(t: torch.Tensor, rows: int, value: int = 0) -> torch.Tensor:
    """`t` with its leading dim sliced or padded (with `value`) to `rows`.

    `rows` is always a bucket, never the live request count: torch-tpu compiles
    a program per shape, so an exact-count slice costs a program per count.
    """
    n = t.shape[0]
    if n == rows:
        return t
    if n > rows:
        return t[:rows]
    pad = [0] * (2 * (t.dim() - 1)) + [0, rows - n]
    return F.pad(t, pad, value=value)


def dp_lockstep_num_reqs(dp_step_max_reqs: int, local_num_reqs: int) -> int:
    """Per-chunk request count all EP-DP lockstep ranks size the draft to: the
    step's all-reduced max (_dp_coordinated_step), not the static max_num_reqs."""
    num_reqs = max(1, dp_step_max_reqs)
    assert local_num_reqs <= num_reqs, (
        f"chunk has {local_num_reqs} requests but the DP-coordinated per-chunk "
        f"bound is {num_reqs}"
    )
    return num_reqs


@dataclass
class DraftChunkInputs:
    # Full padded request-major token ids for this draft chunk, captured before a
    # partial sequence layout packs or slices the target input.
    input_ids: torch.Tensor
    # Device tensor, [padded_chunk_tokens].
    position_ids: torch.Tensor
    # Host copy of the chunk-local cumsum of scheduled tokens. [num_reqs + 1]
    query_start_loc_np: np.ndarray
    # The chunk's attention-metadata builder context (chunk-local seq_lens /
    # query_start_loc / request_distribution device tensors, plus the
    # chunk's start_index for block-table slicing).
    attn_ctx: AttentionMetadataBuilderContext
    # First request of the chunk in batch order.
    start_index: int
    # Real (unpadded) request count in the chunk.
    num_reqs: int
    # Per-layer aux hidden states from the target forward; each is
    # [padded_chunk_tokens, aux_hidden]. Consumed when the draft declares aux
    # hidden-state input; EP-DP lockstep replay does not populate them.
    aux_hidden_states: list[torch.Tensor]
    # Immutable per-chunk PCP draft layout; None when PCP is disabled.
    pcp_draft_layout: PcpDraftLayout | None = None
    # Chunk-local per-request draft count (device tensor, padded), a snapshot
    # of the chunk's spec_decode_metadata.draft_lengths. Lets the async draft
    # path read num_draft on-device instead of re-scanning the scheduler dict
    # + H2D every step. None when the chunk has no spec metadata.
    draft_lengths: torch.Tensor | None = None
    # Plain target hidden state for the chunk,[padded_chunk_tokens, hidden_size].
    # Used directly -- bypassing the aux-hidden-state concatenation.
    hidden_states: torch.Tensor | None = None
    # Optional pre-built attention metadata from the target model's forward pass
    attn_metadata: Any = None
    # DFlash on an M-RoPE target: the chunk's 1-D sequence positions
    # ([padded_chunk_tokens], int32), computed on first use and reused by the
    # context-KV update and the query-block build of the same step.
    sequence_positions: torch.Tensor | None = None


@contextlib.contextmanager
def _force_draft_tp1():
    """Collapse the TP group to world_size=1 / rank=0 for the duration of draft
    construction + weight load, so the eagle3/mtp draft loads fully replicated
    (tp=1) on every worker instead of TP-sharded.

    NOTE: mutates the singleton GroupCoordinator returned by get_tp_group() in
    place. This is safe only because model loading is single-threaded — no
    other code reads tp.world_size or tp.rank_in_group concurrently. Do not
    widen this context manager to cover parallel operations.

    Currently acceptable given the single-threaded load. The cleaner long-term
    fix is to construct/pass a dedicated tp=1 GroupCoordinator to the draft
    load path instead of mutating the shared singleton; deferred to future work.
    """
    from vllm.distributed.parallel_state import get_tp_group

    tp = get_tp_group()
    saved_ws, saved_rank = tp.world_size, tp.rank_in_group
    tp.world_size = 1
    tp.rank_in_group = 0
    try:
        yield
    finally:
        tp.world_size = saved_ws
        tp.rank_in_group = saved_rank


def disable_ep_weight_filter_for_replicated_draft(
    draft_vllm_config: VllmConfig,
) -> None:
    """Disable EP weight filtering on a replicated draft's VllmConfig copy.

    When a draft is replicated below the target's TP (``draft_tp == 1`` with
    ``target_tp > 1``), ``_force_draft_tp1()`` collapses the TP group to
    world_size=1 / rank=0 while ``parallel_config.tensor_parallel_size`` stays
    at the target's width; leaving ``enable_ep_weight_filter=True`` causes both
    model loaders to slice a replicated MoE draft down to TP-rank-0's experts
    only.
    """
    draft_parallel_config = copy.copy(draft_vllm_config.parallel_config)
    draft_parallel_config.enable_ep_weight_filter = False
    draft_vllm_config.parallel_config = draft_parallel_config


def handoff_seed_tokens(
    runner: Any, device_seed: torch.Tensor, req_ids: list[str], metadata: Any
) -> torch.Tensor:
    """Seeds a prefill-only draft's boundary row with the consumer's token.

    A Stage-3 producer drops the last prompt token for the decode peer to
    compute and samples a throwaway token in its place. The draft layer's KV
    row at the prompt boundary has to be built from the real continuation,
    which the send published in this step carries as
    ``SendMeta.next_prompt_token_id``. Requests without such a send keep the
    sampled seed. The rows and tokens reach ``runner``'s device through
    ``stage_h2d_upload``.
    """
    reqs_to_send = getattr(metadata, "reqs_to_send", None)
    if not reqs_to_send:
        return device_seed
    indices: list[int] = []
    tokens: list[int] = []
    for index, req_id in enumerate(req_ids):
        send = reqs_to_send.get(req_id)
        token = None if send is None else getattr(send, "next_prompt_token_id", None)
        if token is not None:
            indices.append(index)
            tokens.append(int(token))
    if not indices:
        return device_seed
    seed = device_seed.clone()
    seed[stage_h2d_upload(runner, torch.tensor(indices, dtype=torch.long))] = (
        stage_h2d_upload(runner, torch.tensor(tokens, dtype=seed.dtype))
    )
    return seed


def gather_sharded_weight(
    sharded_module: VocabParallelEmbedding,
) -> tuple[torch.Tensor, int, int, torch.device]:
    """Gathers a sharded weight tensor across TP into a full replicated tensor."""
    tp_group = get_tp_group().cpu_group
    org_vocab = sharded_module.org_vocab_size
    dim = sharded_module.embedding_dim
    weight = cast(torch.Tensor, sharded_module.weight)

    si = sharded_module.shard_indices
    num_added = si.added_vocab_end_index - si.added_vocab_start_index
    if num_added > 0:
        raise NotImplementedError(
            "Draft models on TPU do not support LoRA with vocabulary expansion."
        )

    num_org = si.org_vocab_end_index - si.org_vocab_start_index
    full = torch.zeros(org_vocab, dim, dtype=torch.float32)
    my_rows = weight.data[:num_org].to(torch.float32).cpu()
    full[si.org_vocab_start_index : si.org_vocab_end_index] = my_rows
    dist.all_reduce(full, group=tp_group)

    draft_dtype = weight.dtype
    draft_device = weight.device
    full_dev = full.to(draft_dtype).to(draft_device)
    return full_dev, org_vocab, dim, draft_device


def populate_draft_embed_from_target(
    draft_model: torch.nn.Module, target_embed: VocabParallelEmbedding
) -> None:
    """Fill the draft's own (tp=1, full-vocab) embed_tokens with the
    target's embedding, assembled on the host.
    """
    draft_embed = draft_model.model.embed_tokens
    assert draft_embed.org_vocab_size == target_embed.org_vocab_size, (
        f"draft embed org_vocab {draft_embed.org_vocab_size} != target "
        f"{target_embed.org_vocab_size}; cannot populate"
    )

    full_dev, org_vocab, dim, draft_device = gather_sharded_weight(target_embed)

    new_embed = torch.nn.Embedding(org_vocab, dim, _weight=full_dev)
    new_embed.weight.requires_grad_(False)
    del draft_model.model.embed_tokens
    draft_model.model.embed_tokens = new_embed

    if draft_device.type == "tpu":
        synchronize_tensors(new_embed.weight)
    logger.info(
        "Draft embed_tokens replaced with full replicated nn.Embedding: "
        "%d x %d per worker.",
        org_vocab,
        dim,
    )


def maybe_share_embeddings(
    draft_model: torch.nn.Module,
    target_model: torch.nn.Module,
    tp_layout_matches: bool,
    force_share: bool = False,
) -> None:
    target_lm = (
        cast("SupportsMultiModal", target_model).get_language_model()
        if hasattr(target_model, "get_language_model")
        else target_model
    )
    target_lm_model = getattr(target_lm, "model", None)
    target_embed = getattr(target_lm_model, "embed_tokens", None)
    if target_embed is None:
        # gpt-oss names its input embedding `model.embedding`.
        target_embed = getattr(target_lm_model, "embedding", None)

    if isinstance(target_embed, PPMissingLayer):
        # DeepseekV2-style targets build embed_tokens only on the first PP stage, so
        # the draft on the last stage keeps its own checkpoint-loaded embedding.
        draft_embed = getattr(getattr(draft_model, "model", None), "embed_tokens", None)
        needs_target = force_share or not getattr(
            draft_model, "has_own_embed_tokens", True
        )
        if draft_embed is None or needs_target:
            raise RuntimeError(
                "The target's embed_tokens is not on this pipeline stage and the "
                "draft has no loaded embed_tokens of its own"
            )
        logger.info(
            "Target embed_tokens is not on this pipeline stage; the draft "
            "keeps its own embed_tokens."
        )
        return

    if force_share:
        share_embed = True
    elif hasattr(draft_model, "has_own_embed_tokens"):
        share_embed = not draft_model.has_own_embed_tokens
    else:
        logger.info(
            "Draft model does not declare `has_own_embed_tokens`; "
            "defaulting to share embed_tokens with the target."
        )
        share_embed = True

    if share_embed:
        if target_embed is None:
            raise RuntimeError(
                "Draft embedding sharing requires target_lm.model.embed_tokens "
                "(or target_lm.model.embedding)"
            )
        if tp_layout_matches:
            logger.info(
                "Sharing the target's embed_tokens with the draft using the "
                "same TP layout."
            )
            draft_model.model.embed_tokens = target_embed
        else:
            logger.info(
                "Populating draft's own embed_tokens with a host-gathered copy of "
                "target embedding."
            )
            populate_draft_embed_from_target(draft_model, target_embed)


def iter_mtp_shared_heads(draft_model: torch.nn.Module):
    """Yield the per-layer ``shared_head`` modules of a DeepSeek-style MTP draft.

    DeepSeek / GLM-5.2 MTP (`DeepSeekMTP`) has no top-level `lm_head`: each MTP
    layer owns the head at `model.layers.<N>.shared_head.head`, and
    `compute_logits` reaches it through there. Drafts that do carry a top-level
    head (eagle3, Qwen3.5 MTP) have no `shared_head` and yield nothing, so
    callers can walk this unconditionally.
    """
    inner = getattr(draft_model, "model", None)
    layers = getattr(inner, "layers", None)
    if layers is None:
        return
    items = layers.values() if isinstance(layers, torch.nn.ModuleDict) else layers
    for layer in items:
        shared_head = getattr(layer, "shared_head", None)
        if shared_head is not None and hasattr(shared_head, "head"):
            yield shared_head


def resolve_draft_logits_processor(draft_model: torch.nn.Module):
    """The draft's `LogitsProcessor`, wherever the draft class keeps it.

    Eagle3 / DFlash / Qwen3.5-MTP drafts expose it at the top level; a
    DeepSeek-style MTP draft keeps it on the inner `DeepSeekMultiTokenPredictor`
    (`draft_model.model.logits_processor`) and has none at the top level.
    """
    lp = getattr(draft_model, "logits_processor", None)
    if lp is None:
        inner = getattr(draft_model, "model", None)
        lp = getattr(inner, "logits_processor", None)
    return lp


def populate_draft_lm_head_from_target(
    draft_model: torch.nn.Module, target_lm_head: VocabParallelEmbedding
) -> None:
    shared_heads = list(iter_mtp_shared_heads(draft_model))
    if shared_heads:
        full_dev, org_vocab, dim, draft_device = gather_sharded_weight(target_lm_head)
        for shared_head in shared_heads:
            shared_head.head.weight = Parameter(full_dev, requires_grad=False)
            if draft_device.type == "tpu":
                synchronize_tensors(shared_head.head.weight)
        logger.info(
            "Populated %d MTP shared_head.head module(s) with a full "
            "replicated copy of the target lm_head: %d x %d per worker.",
            len(shared_heads),
            org_vocab,
            dim,
        )
        return

    draft_lm_head = (
        draft_model.model.lm_head
        if hasattr(draft_model, "model") and hasattr(draft_model.model, "lm_head")
        else getattr(draft_model, "lm_head", None)
    )
    if draft_lm_head is None:
        draft_lm_head = ParallelLMHead(
            target_lm_head.org_vocab_size, target_lm_head.embedding_dim
        )
        draft_model.lm_head = draft_lm_head

    full_dev, org_vocab, dim, draft_device = gather_sharded_weight(target_lm_head)

    draft_lm_head.weight = Parameter(full_dev, requires_grad=False)

    if draft_device.type == "tpu":
        synchronize_tensors(draft_lm_head.weight)
    logger.info(
        "Draft lm_head replaced with full replicated nn.Linear: %d x %d per worker.",
        org_vocab,
        dim,
    )


def maybe_share_lm_head(
    draft_model: torch.nn.Module,
    target_model: torch.nn.Module,
    draft_replicated: bool,
    tp_layout_matches: bool,
    force_share: bool = False,
    materialize_if_mismatched: bool = True,
) -> None:
    target_lm = (
        cast("SupportsMultiModal", target_model).get_language_model()
        if hasattr(target_model, "get_language_model")
        else target_model
    )
    target_lm_head = getattr(target_lm, "lm_head", None)

    if target_lm_head is None:
        raise RuntimeError("Draft expects the target model to have an lm_head.")

    if force_share:
        share_lm_head = True
    elif hasattr(draft_model, "has_own_lm_head"):
        share_lm_head = not draft_model.has_own_lm_head
    else:
        logger.info(
            "Draft model does not declare `has_own_lm_head`; "
            "defaulting to share lm_head with the target."
        )
        share_lm_head = True

    if share_lm_head:
        if tp_layout_matches:
            logger.info(
                "Sharing the target's lm_head with the draft using the same TP layout."
            )
            # A DeepSeek-style MTP draft (DeepSeek / GLM-5.2) keeps its head at
            # model.layers.<N>.shared_head.head and has no top-level lm_head, so
            # the attribute walk below would bind a dead attribute and leave the
            # real head as loaded -- NaN logits when the checkpoint omits a copy
            # of the head at the MTP path. Bind the shared heads explicitly.
            shared_heads = list(iter_mtp_shared_heads(draft_model))
            for shared_head in shared_heads:
                del shared_head.head
                shared_head.head = target_lm_head
            if shared_heads:
                logger.info(
                    "Shared the target's lm_head with %d MTP "
                    "shared_head.head module(s).",
                    len(shared_heads),
                )

            if hasattr(draft_model, "lm_head"):
                draft_model.lm_head = target_lm_head
            elif hasattr(draft_model, "model") and hasattr(
                draft_model.model, "lm_head"
            ):
                draft_model.model.lm_head = target_lm_head
            elif not shared_heads:
                draft_model.lm_head = target_lm_head
        elif materialize_if_mismatched:
            logger.info(
                "Populating draft's own lm_head with a host-gathered, "
                "per-worker replicated copy of the target lm_head."
            )
            populate_draft_lm_head_from_target(draft_model, target_lm_head)

    # We must override _gather_logits for replicated draft models even if we don't share
    # the lm_head, because the draft model's logits_processor will still try to gather
    # logits across TP=1.
    if draft_replicated:
        lp = resolve_draft_logits_processor(draft_model)
        if lp is None:
            raise RuntimeError(
                "A replicated (draft_tp=1) draft needs its LogitsProcessor to "
                "skip the TP all-gather, but "
                f"{type(draft_model).__name__} exposes none at "
                "`logits_processor` or `model.logits_processor`. Without the "
                "override the draft would gather over a TP group it is not "
                "sharded across."
            )
        assert hasattr(lp, "_gather_logits"), (
            "draft logits_processor has no _gather_logits to override; "
            "vLLM may have renamed it."
        )
        lp._gather_logits = lambda logits: logits


def maybe_shard_mtp_eh_proj(
    draft_model: torch.nn.Module,
    *,
    draft_replicated: bool,
) -> int:
    """Replace replicated ``nn.Linear`` MTP ``eh_proj`` layers with
    ``ColumnParallelLinear(gather_output=True, return_bias=False)`` across TP.

    Upstream ``DeepSeekMultiTokenPredictorLayer`` builds ``eh_proj`` as a plain
    replicated ``nn.Linear(2 * H, H, bias=False)`` in BF16 (151 MB on GLM-5.2),
    causing every TP rank to read the full weight 5x per MTP5 decode step.
    Sharding along the output dimension halves per-rank weight reads while
    staying bit-exact to the unsharded BF16 matmul (TP all-gather of ``H / TP``
    columns) and preserving the checkpoint parameter name ``*.eh_proj.weight``.
    """
    if draft_replicated:
        return 0
    from vllm.distributed import (
        get_tensor_model_parallel_world_size,
        model_parallel_is_initialized,
    )
    from vllm.model_executor.layers.linear import ColumnParallelLinear

    if not model_parallel_is_initialized():
        return 0
    tp_size = get_tensor_model_parallel_world_size()
    if tp_size <= 1:
        return 0
    inner = getattr(draft_model, "model", None)
    layers = getattr(inner, "layers", None)
    if layers is None:
        return 0
    items = layers.values() if isinstance(layers, torch.nn.ModuleDict) else layers
    sharded = 0
    for layer in items:
        old = getattr(layer, "eh_proj", None)
        if (
            old is None
            or type(old) is not torch.nn.Linear
            or old.bias is not None
            or old.out_features % tp_size != 0
        ):
            continue
        with torch.device(old.weight.device):
            new = ColumnParallelLinear(
                input_size=old.in_features,
                output_size=old.out_features,
                bias=False,
                gather_output=True,
                params_dtype=old.weight.dtype,
                quant_config=None,
                return_bias=False,
            )
        del layer.eh_proj
        layer.eh_proj = new
        sharded += 1
    if sharded:
        logger.info(
            "Sharded %d MTP eh_proj layer(s) across TP=%d via "
            "ColumnParallelLinear(gather_output=True).",
            sharded,
            tp_size,
        )
    return sharded


# Noise-token id resolution order, mirroring upstream
# vllm/v1/worker/gpu/spec_decode/utils.py.
_NOISE_TOKEN_KEYS = (
    "mask_token_id",
    "dspark_noise_token_id",
    "pard_token",
    "ptd_token_id",
)


def _resolve_target_layer_ids(hf_dict: dict) -> list[int] | None:
    """Target layer indices whose hidden states feed the drafter.

    Mirrors upstream eagle3_utils.get_eagle3_aux_layers_from_config:
    ``eagle_aux_hidden_state_layer_ids`` stores aux ids (target + 1);
    ``dspark_target_layer_ids`` / ``target_layer_ids`` store target ids.
    """
    aux_ids = hf_dict.get("eagle_aux_hidden_state_layer_ids")
    if aux_ids:
        return [idx - 1 for idx in aux_ids]
    for key in ("dspark_target_layer_ids", "target_layer_ids"):
        ids = hf_dict.get(key)
        if ids:
            return list(ids)
    return None


def normalize_draft_config(hf_config) -> dict:
    """Resolve parallel draft config spellings into ``dflash_config``. Idempotent.

    DFlashProposer and DSparkProposer read dflash_config.mask_token_id and
    load_model reads dflash_config.target_layer_ids; feed both the
    resolved values so the whole base machinery applies unchanged.
    """
    hf_dict = hf_config.to_dict() if hasattr(hf_config, "to_dict") else {}

    noise_id = hf_dict.get("dflash_config", {}).get("mask_token_id")
    for key in _NOISE_TOKEN_KEYS:
        if noise_id is not None:
            break
        noise_id = hf_dict.get(key)
    if noise_id is None:
        raise ValueError(
            "Parallel drafter requires a noise/mask token id in the draft config "
            f"(one of dflash_config.mask_token_id, {_NOISE_TOKEN_KEYS})."
        )
    dflash_config = dict(hf_dict.get("dflash_config", {}))
    dflash_config["mask_token_id"] = noise_id
    if not dflash_config.get("target_layer_ids"):
        resolved = _resolve_target_layer_ids(hf_dict)
        if resolved is not None:
            dflash_config["target_layer_ids"] = resolved
    hf_config.dflash_config = dflash_config
    return dflash_config
