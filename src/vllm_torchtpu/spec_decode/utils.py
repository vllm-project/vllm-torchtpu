import contextlib
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import torch
import torch.distributed as dist
from torch.nn import Parameter
from vllm.distributed.parallel_state import get_tp_group
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)

from vllm_torchtpu import envs
from vllm_torchtpu.layers.core.sequence_layout import (
    AllSequenceLayoutPlanner,
    SequenceLayoutPlan,
)
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.utils import synchronize_tensors

logger = init_logger(__name__)

if TYPE_CHECKING:
    from vllm_torchtpu.layers.core.attention_metadata import (
        AttentionMetadataBuilderContext,
    )

_DEFAULT_DRAFT_SEQUENCE_LAYOUT_PLAN = AllSequenceLayoutPlanner().prepare_dummy(
    num_tokens=0,
    num_reqs=0,
    kv_cache_initialized=False,
)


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
    attn_ctx: "AttentionMetadataBuilderContext"
    # First request of the chunk in batch order.
    start_index: int
    # Real (unpadded) request count in the chunk.
    num_reqs: int
    # Per-layer aux hidden states from the target forward; each is
    # [padded_chunk_tokens, aux_hidden]. Only consumed when the draft
    # checkpoint wants them.
    aux_hidden_states: list[torch.Tensor]
    # Production supplies the exact chunk-local plan. Dummy/default consumers
    # share this immutable ALL-layout no-op plan and PCP callers override it.
    sequence_layout_plan: SequenceLayoutPlan = _DEFAULT_DRAFT_SEQUENCE_LAYOUT_PLAN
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


def _target_embed_tokens(target_model: torch.nn.Module) -> Any:
    target_lm = (
        target_model.get_language_model()
        if hasattr(target_model, "get_language_model")
        else target_model
    )
    return getattr(getattr(target_lm, "model", None), "embed_tokens", None)


def target_embed_on_another_stage(target_model: torch.nn.Module) -> bool:
    """Whether a pipeline placed the target's embedding on another stage."""
    from vllm.model_executor.models.utils import PPMissingLayer

    return isinstance(_target_embed_tokens(target_model), PPMissingLayer)


# Wire codes for the embedding hand-off; gloo carries 16-bit floats as int16.
_EMBED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


def hand_embedding_to_last_stage(
    target_model: torch.nn.Module, is_first: bool, is_last: bool
) -> torch.Tensor | None:
    """Send the first stage's embedding shard to the last stage's same TP rank.

    An MTP draft embeds its input tokens with the target's embedding, which a
    pipeline keeps on the first stage while the draft runs on the last. Each
    TP rank of the first stage sends its vocab shard over the pipeline group's
    CPU group; the last stage's rank of the same TP index returns it (host
    tensor), every other stage returns None. Call it on every stage.
    """
    from vllm.distributed.parallel_state import get_pp_group

    group = get_pp_group()
    if is_first == is_last:
        return None
    src, dst = group.ranks[0], group.ranks[-1]
    if is_first:
        embed = _target_embed_tokens(target_model)
        weight = cast(torch.Tensor, embed.weight).data.cpu().contiguous()
        code = _EMBED_DTYPES.index(weight.dtype)
        meta = torch.tensor([weight.shape[0], weight.shape[1], code])
        dist.send(meta, dst=dst, group=group.cpu_group)
        wire = weight.view(torch.int16) if weight.element_size() == 2 else weight
        dist.send(wire, dst=dst, group=group.cpu_group)
        return None
    if not is_last:
        return None
    meta = torch.empty(3, dtype=torch.int64)
    dist.recv(meta, src=src, group=group.cpu_group)
    rows, dim, code = (int(x) for x in meta)
    dtype = _EMBED_DTYPES[code]
    wire_dtype = torch.int16 if dtype.itemsize == 2 else dtype
    wire = torch.empty(rows, dim, dtype=wire_dtype)
    dist.recv(wire, src=src, group=group.cpu_group)
    logger.info(
        "Received the first stage's embedding shard (%d x %d) for the draft.",
        rows,
        dim,
    )
    return wire.view(dtype)


def install_draft_embed_shard(
    draft_model: torch.nn.Module, shard: torch.Tensor
) -> None:
    """Give the draft's own embed_tokens the target's shard for this TP rank."""
    embed = draft_model.model.embed_tokens
    weight = cast(torch.Tensor, embed.weight)
    if tuple(weight.shape) != tuple(shard.shape):
        raise RuntimeError(
            f"The draft's embedding shard is {tuple(weight.shape)} but the "
            f"first stage sent {tuple(shard.shape)}; under pipeline "
            "parallelism the draft must use the target's tensor parallel size."
        )
    embed.weight = Parameter(
        shard.to(dtype=weight.dtype, device=weight.device), requires_grad=False
    )
    if weight.device.type == "tpu":
        synchronize_tensors(embed.weight)


def maybe_share_embeddings(
    draft_model: torch.nn.Module,
    target_model: torch.nn.Module,
    tp_layout_matches: bool,
    force_share: bool = False,
) -> None:
    target_lm = (
        target_model.get_language_model()
        if hasattr(target_model, "get_language_model")
        else target_model
    )
    target_lm_model = getattr(target_lm, "model", None)
    target_embed = (
        getattr(target_lm_model, "embed_tokens", None)
        if target_lm_model is not None
        else None
    )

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
                "Draft embedding sharing requires target_lm.model.embed_tokens"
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
        target_model.get_language_model()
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


@dataclass(frozen=True)
class VocabParallelArgmax:
    """This rank's slice of a vocab-parallel lm_head, for an argmax that
    all-gathers one (max, index) pair per row instead of the full logits."""

    # Global id of local column 0. An int, or (with_device_vocab_start) the
    # same value as a device int32 scalar.
    org_vocab_start: int | torch.Tensor
    num_org_local: int  # local columns that are real (not padding / added)
    tp_size: int
    # TPU_MTP_ONEHOT_AR: bool [tp], True at this rank (data, not a constant).
    slot: torch.Tensor | None = field(default=None, compare=False)
    # Device int32 [2]: [num_org_local, org_vocab_start] for fused HBM local argmax.
    local_argmax_meta: torch.Tensor | None = field(default=None, compare=False)


def install_vocab_parallel_draft_argmax(
    draft_model: torch.nn.Module,
) -> VocabParallelArgmax | None:
    """Make the draft's compute_logits return this rank's logit shard.

    For a draft whose head is a TP-sharded VocabParallelEmbedding (the target's
    lm_head, shared), replaces its LogitsProcessor._gather_logits with the
    identity -- the full-logit all-gather -- so `vocab_parallel_argmax` can
    reduce per shard. Only a draft whose logits feed nothing but an argmax may
    take this. Returns None (and changes nothing) when it does not apply.
    """
    lp = resolve_draft_logits_processor(draft_model)
    heads = [sh.head for sh in iter_mtp_shared_heads(draft_model)]
    if not heads:
        head = getattr(draft_model, "lm_head", None) or getattr(
            getattr(draft_model, "model", None), "lm_head", None
        )
        heads = [head] if head is not None else []
    if (
        lp is None
        or not hasattr(lp, "_gather_logits")
        or len({id(h) for h in heads}) != 1
        or getattr(heads[0], "shard_indices", None) is None
        or getattr(heads[0], "tp_size", 1) <= 1
        or getattr(lp, "logits_as_input", False)
        or not getattr(lp, "scale", 1.0) > 0.0
    ):
        return None
    shard = heads[0].shard_indices
    lp._gather_logits = lambda logits: logits
    tp_size = int(heads[0].tp_size)
    org_vocab_start = int(shard.org_vocab_start_index)
    num_org_local = int(shard.org_vocab_end_index - shard.org_vocab_start_index)
    head_weight = getattr(heads[0], "weight", None)
    head_device = (
        head_weight.device if isinstance(head_weight, torch.Tensor) else torch.device("cpu")
    )
    slot = None
    if envs.TPU_MTP_ONEHOT_AR:
        slot = rank_slot(int(heads[0].tp_rank), tp_size, head_device)
    local_argmax_meta = (
        torch.tensor([num_org_local, org_vocab_start], dtype=torch.int32).to(
            head_device
        )
        if isinstance(head_weight, torch.Tensor) and head_device.type != "cpu"
        else None
    )
    return VocabParallelArgmax(
        org_vocab_start=org_vocab_start,
        num_org_local=num_org_local,
        tp_size=tp_size,
        slot=slot,
        local_argmax_meta=local_argmax_meta,
    )


def with_device_vocab_start(info: VocabParallelArgmax, device) -> VocabParallelArgmax:
    """`info` with its shard offset as a device int32 scalar.

    For a program compiled once and shared across ranks (peer replay): an int
    offset is a constant of the traced graph, different on every rank, so no
    rank can replay another's artifact; a tensor is an input of it, like
    `slot`. Same ids either way.
    """
    if isinstance(info.org_vocab_start, torch.Tensor):
        if info.local_argmax_meta is not None:
            return info
        start_val = int(info.org_vocab_start.item())
        meta = torch.tensor(
            [info.num_org_local, start_val], dtype=torch.int32
        ).to(device)
        return replace(info, local_argmax_meta=meta)
    start_val = int(info.org_vocab_start)
    start = torch.tensor(start_val, dtype=torch.int32).to(device)
    meta = (
        info.local_argmax_meta
        if info.local_argmax_meta is not None
        else torch.tensor([info.num_org_local, start_val], dtype=torch.int32).to(
            device
        )
    )
    return replace(info, org_vocab_start=start, local_argmax_meta=meta)


def rank_slot(tp_rank: int, tp_size: int, device) -> torch.Tensor:
    """bool [tp_size], True only at ``tp_rank``: a device tensor, so the
    program that reads it is the same on every rank."""
    return (torch.arange(tp_size) == tp_rank).to(device)


def onehot_all_gather(local: torch.Tensor, slot: torch.Tensor) -> torch.Tensor:
    """[rows, n] per rank -> [rows, tp * n], rank r's block at columns
    [r * n, (r + 1) * n): the TP all-gather, done as the TP all-reduce of a
    zero buffer holding ``local`` in this rank's slot. Each element is one
    rank's value plus tp - 1 zeros, so the sum is that value exactly (a -0
    comes back +0). The all-reduce takes the small Pallas kernel where the
    all-gather would take XLA's collective (TPU_SMALL_ALL_REDUCE_DRAFT, bf16,
    tp * n a multiple of tp * 128)."""
    from vllm.distributed import tensor_model_parallel_all_reduce

    rows, n = local.shape
    tp = slot.shape[0]
    buf = torch.where(
        slot.view(1, tp, 1), local.unsqueeze(1), torch.zeros_like(local).unsqueeze(1)
    )
    return tensor_model_parallel_all_reduce(buf.reshape(rows, tp * n))


# Per-rank slot width of the one-hot argmax exchange: (max, id bytes 2/1/0),
# padded to one lane group so tp * width meets the small all-reduce's width.
_ONEHOT_ARGMAX_W = 128


def _exchange_pair_tensor(
    pair: torch.Tensor, info: VocabParallelArgmax
) -> tuple[torch.Tensor, torch.Tensor]:
    """All-gather per-rank `[rows, 2]` f32 `(local_max, global_id)` pairs and
    pick the first maximal rank (lowest global id on ties)."""
    from vllm.distributed import tensor_model_parallel_all_gather

    from vllm_torchtpu.layers.adapter import small_all_reduce_op

    rows = pair.shape[0]

    def _fallback(x: torch.Tensor) -> torch.Tensor:
        return tensor_model_parallel_all_gather(x, dim=0).view(info.tp_size, rows, 2)

    gathered = small_all_reduce_op.small_all_gather_pair_f32_or(
        pair, info.tp_size, _fallback
    )
    best_rank = torch.argmax(gathered[..., 0], dim=0, keepdim=True)
    best = torch.gather(gathered, 0, best_rank.unsqueeze(-1).expand(1, rows, 2))
    return best[0, :, 0], best[0, :, 1].to(torch.int32)


def _resolve_draft_hbm_local_argmax_target(
    draft_model: torch.nn.Module,
) -> tuple[torch.nn.Module | None, torch.nn.Module] | None:
    """Resolve `(shared_head_or_none, head)` when `draft_model.compute_logits`
    applies at most a single-layer MTP `shared_head` normalization followed by a
    bias-free bf16 `HbmLmHeadMethod` with `scale == 1.0` and no `soft_cap`."""
    from vllm_torchtpu.layers.adapter import lm_head_hbm

    lp = resolve_draft_logits_processor(draft_model)
    if (
        lp is None
        or getattr(lp, "soft_cap", None) is not None
        or getattr(lp, "logits_as_input", False)
        or getattr(lp, "scale", 1.0) != 1.0
        or getattr(lp, "head_dtype", None) not in (None, torch.bfloat16)
    ):
        return None
    shared_heads = list(iter_mtp_shared_heads(draft_model))
    if shared_heads:
        if len(shared_heads) != 1:
            return None
        shared_head: torch.nn.Module | None = shared_heads[0]
        head = shared_head.head
    elif getattr(draft_model, "allow_hbm_local_argmax", False):
        shared_head = None
        head = getattr(draft_model, "lm_head", None) or getattr(
            getattr(draft_model, "model", None), "lm_head", None
        )
    else:
        return None
    if head is None:
        return None
    qm = getattr(head, "quant_method", None)
    w = getattr(head, "weight", None)
    if (
        getattr(head, "bias", None) is not None
        or not isinstance(qm, lm_head_hbm.HbmLmHeadMethod)
        or getattr(qm, "_local_argmax_op", None) is None
        or not isinstance(w, torch.Tensor)
        or w.dtype != torch.bfloat16
    ):
        return None
    return shared_head, head


def draft_propose_token_vp(
    draft_model: torch.nn.Module,
    hidden: torch.Tensor,
    info: Any,
) -> torch.Tensor:
    """Compute draft greedy token IDs over a vocab-parallel head.

    When `lm_head_hbm` is armed on `draft_model`, runs the fused HBM-streaming
    LM head + per-shard argmax kernel (`[rows, 2]` f32 output, skipping the
    `[rows, V/tp]` logit materialization) and exchanges only the 2 f32 values
    per row through one-shot VMEM `small_all_gather_vmem`. Falls back to
    `vocab_parallel_argmax(draft_model.compute_logits(hidden), info)` otherwise.
    """
    if (
        isinstance(info, VocabParallelArgmax)
        and info.local_argmax_meta is not None
        and hidden.dtype == torch.bfloat16
        and hidden.device.type != "cpu"
        and torch.compiler.is_compiling()
    ):
        resolved = _resolve_draft_hbm_local_argmax_target(draft_model)
        if resolved is not None:
            shared_head, head = resolved
            if shared_head is None:
                normed = hidden
            elif type(shared_head).forward is not torch.nn.Module.forward:
                normed = shared_head(hidden)
            elif getattr(shared_head, "norm", None) is not None:
                normed = shared_head.norm(hidden)
            else:
                normed = hidden
            if isinstance(normed, tuple):
                normed = normed[0]
            if normed.dtype == torch.bfloat16:
                pair = head.quant_method.apply_local_argmax(
                    head, normed, info.local_argmax_meta
                )
                return _exchange_pair_tensor(pair, info)[1]
    return vocab_parallel_argmax(draft_model.compute_logits(hidden), info)


def vocab_parallel_argmax(
    local_logits: torch.Tensor, info: VocabParallelArgmax
) -> torch.Tensor:
    """argmax over the full vocab from this rank's [rows, V/tp] logit shard.

    Equal to torch.argmax over the all-gathered logits, ties included: the
    local argmax is the first maximum within the shard, and the cross-rank
    argmax is the first maximal rank, i.e. the lowest global id.
    """
    from vllm_torchtpu.layers.adapter import small_all_reduce_op

    rows = local_logits.shape[0]
    local_max, local_idx = _local_max(local_logits, info)
    if (
        small_all_reduce_op.small_all_gather_pair_f32_armed(info.tp_size)
        and torch.compiler.is_compiling()
        and local_logits.device.type != "cpu"
    ):
        return _exchange_max_pairs(local_max, local_idx, info)[1]
    if info.slot is not None and local_logits.dtype == torch.bfloat16:
        # bf16 holds every bf16 logit and every integer up to 256, so the id
        # rides as three base-256 digits (vocab < 2**24).
        gid = (local_idx + info.org_vocab_start).to(torch.int32)
        digits = torch.cat([gid // 65536, (gid // 256) % 256, gid % 256], dim=-1).to(
            torch.bfloat16
        )
        payload = torch.cat(
            [
                local_max,
                digits,
                local_max.new_zeros((rows, _ONEHOT_ARGMAX_W - 4)),
            ],
            dim=-1,
        )
        g = onehot_all_gather(payload, info.slot).view(
            rows, info.tp_size, _ONEHOT_ARGMAX_W
        )
        best_rank = torch.argmax(g[..., 0], dim=1, keepdim=True)
        d = (
            torch.gather(g[..., 1:4], 1, best_rank.unsqueeze(-1).expand(rows, 1, 3))
            .view(rows, 3)
            .to(torch.int32)
        )
        return d[:, 0] * 65536 + d[:, 1] * 256 + d[:, 2]
    return _exchange_max_pairs(local_max, local_idx, info)[1]


def vocab_parallel_max_argmax(
    local_values: torch.Tensor, info: VocabParallelArgmax
) -> tuple[torch.Tensor, torch.Tensor]:
    """The full-vocab max (f32 [rows]) and its id (int32 [rows]) from this
    rank's [rows, V/tp] f32 shard, by the f32 pair exchange of
    `vocab_parallel_argmax`: ties go to the lowest global id."""
    local_max, local_idx = _local_max(local_values, info)
    return _exchange_max_pairs(local_max, local_idx, info)


def _local_max(
    local: torch.Tensor, info: VocabParallelArgmax
) -> tuple[torch.Tensor, torch.Tensor]:
    """The first maximum of each row of a shard and its local index ([rows,
    1] each); padding columns never win."""
    width = local.shape[-1]
    if info.num_org_local < width:
        pos = torch.arange(width, device=local.device)
        local = torch.where(
            pos < info.num_org_local,
            local,
            torch.tensor(float("-inf"), dtype=local.dtype, device=local.device),
        )
    local_idx = torch.argmax(local, dim=-1, keepdim=True)
    return torch.gather(local, -1, local_idx), local_idx


def _exchange_max_pairs(
    local_max: torch.Tensor, local_idx: torch.Tensor, info: VocabParallelArgmax
) -> tuple[torch.Tensor, torch.Tensor]:
    """All-gathers each rank's (max, global id) of every row ([rows, 1] each)
    and keeps the first maximal rank, which owns the lowest ids."""
    # f32 holds every vocab id exactly (< 2**24) and every bf16 logit.
    pair = torch.cat(
        [local_max.float(), (local_idx + info.org_vocab_start).float()], dim=-1
    )
    return _exchange_pair_tensor(pair, info)


class ColumnParallelEhProj(torch.nn.Module):
    """A replicated bias-free MTP ``eh_proj`` (2H -> H) split by output column.

    Upstream DeepSeek / GLM MTP builds ``eh_proj`` as a plain ``nn.Linear``,
    so every TP rank holds and streams the whole [H, 2H] weight once per draft
    pass (GLM-5.2: 151 MB bf16, ~60 us/pass on tpu7x). This rank keeps rows
    [r*H/tp, (r+1)*H/tp) of the weight, computes its H/tp output columns, and
    all-gathers them. Each output element is the same K=2H dot product as the
    replicated layer; only which rank computes it changes. Requires the input
    rows to be identical on every TP rank (true for the MTP layer: its inputs
    are the replicated embedding and target hidden state).
    """

    def __init__(self, weight: torch.Tensor, tp_rank: int, tp_size: int):
        super().__init__()
        out_features, in_features = weight.shape
        assert out_features % tp_size == 0, (out_features, tp_size)
        n = out_features // tp_size
        self.in_features = in_features
        self.out_features = out_features
        self.tp_size = tp_size
        self.tp_rank = tp_rank
        self.weight = Parameter(
            weight.detach()[tp_rank * n : (tp_rank + 1) * n].clone(),
            requires_grad=False,
        )
        # TPU_MTP_ONEHOT_AR: gather through a one-hot all-reduce.
        self.register_buffer(
            "slot",
            rank_slot(tp_rank, tp_size, weight.device)
            if envs.TPU_MTP_ONEHOT_AR
            else None,
            persistent=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        from vllm.distributed import tensor_model_parallel_all_gather

        from vllm_torchtpu.layers.adapter import small_all_reduce_op

        n = self.out_features // self.tp_size
        lead = x.shape[:-1]
        local = torch.nn.functional.linear(x, self.weight).reshape(-1, n)
        rows = local.shape[0]

        def _fallback(block: torch.Tensor) -> torch.Tensor:
            if self.slot is not None:
                return onehot_all_gather(block, self.slot)
            gathered = tensor_model_parallel_all_gather(block, dim=0)
            return (
                gathered.view(self.tp_size, rows, n)
                .permute(1, 0, 2)
                .reshape(rows, self.out_features)
            )

        out = small_all_reduce_op.small_all_gather_bf16_cols_or(
            local, self.tp_size, _fallback
        )
        return out.reshape(*lead, self.out_features)


def shard_draft_eh_proj(
    draft_model: torch.nn.Module, tp_rank: int, tp_size: int
) -> int:
    """Swap each MTP layer's replicated ``eh_proj`` for `ColumnParallelEhProj`.

    Applies only to a bias-free ``nn.Linear`` whose output width divides by
    ``tp_size`` (> 1). Returns the number of layers changed (0 = untouched).
    """
    if tp_size <= 1:
        return 0
    inner = getattr(draft_model, "model", None)
    layers = getattr(inner, "layers", None)
    if layers is None:
        return 0
    items = layers.values() if isinstance(layers, torch.nn.ModuleDict) else layers
    changed = 0
    for layer in items:
        eh = getattr(layer, "eh_proj", None)
        if (
            eh is None
            or type(eh) is not torch.nn.Linear
            or eh.bias is not None
            or eh.out_features % tp_size != 0
        ):
            continue
        layer.eh_proj = ColumnParallelEhProj(eh.weight, tp_rank, tp_size)
        del eh
        changed += 1
    return changed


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

    This must also run BEFORE GPUModelRunner.__init__: the upstream V1
    runner transiently constructs its own EagleProposer for any
    use_eagle() method (the TPU runner replaces it afterwards), and its
    _init_parallel_drafting_params only knows pard_token / ptd_token_id /
    dflash_config.mask_token_id — not dspark_noise_token_id.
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
