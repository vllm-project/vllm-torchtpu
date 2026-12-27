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
"""Input embedding and lm_head sharded over every DP x TP rank.

vLLM-native data parallelism keeps each DP engine a full model replica outside
its MoE layers, so the input embedding and the lm_head are sharded only over
the engine's TP group. With a large vocabulary that replication is the largest
dense cost on the device: Qwen3.8-2.4T's untied 248,320 x 8,192 bf16 embedding
and lm_head take 3.79 GiB per device at DP16 x TP2, against 0.24 GiB sharded
over all 32 devices.

With TPU_DP_VOCAB_PARALLEL, both are built as vLLM VocabParallelEmbeddings over
the EP group, i.e. every DP x TP rank (EP rank = dp_rank * tp_size + tp_rank),
so each device holds 1 / (DP * TP) of each. Only the stock
VocabParallelEmbedding and ParallelLMHead over the model's text vocabulary are
re-sharded: this module replaces their forward and logits path, which a
subclass may override with its own reduction over the TP group, and other
tables (positions, per-layer or multimodal embedders) may run outside the
decoder's forward, where the engines are not in lockstep. Their collectives
span DP engines, which is sound only because EP + DP runs the engines in
lockstep. Every step, each engine:
- runs the same number of forward chunks at the same DP-wide token bucket
  (TPUModelRunner._dp_coordinated_step; idle engines run dummy chunks), each
  computing logits once;
- on a step that scores prompt logprobs, makes the same number of extra logits
  calls after its chunks. _dp_coordinated_step all-reduces the step's
  prompt-row count, every engine derives the same bound from it, and engines
  that need fewer calls pad with dummy calls
  (TPUModelRunner._score_prompt_logprobs).

Embedding: all-gather the token ids over the DP group (an engine's TP ranks hold
the same ids), look up this rank's vocab shard, reduce-scatter over the DP group
(each engine gets its own tokens, summed over the shards of this TP index), then
all-reduce over the TP group (the other TP indices' shards). The lookup's
partial sums span every engine's tokens, DP x tokens x hidden per device; on a
v7x-8 at DP4 x TP2 that temporary stayed under the forward's other temporaries,
adding at most 0.15 GiB to peak HBM at 8,192 to 16,384 tokens per engine.

lm_head: every rank passes the same number of rows (TPUModelRunner pads each
logits batch to the step's DP-wide request bucket before the call and slices
the result back). All-gather the rows over the DP group (an engine's TP ranks
hold the same rows, so each row is projected once per TP index), project them
onto this rank's vocab shard, then all-to-all over the EP group: every TP rank
of an engine receives every shard's logits for that engine's rows, which
concatenate into its full-vocab logits.

Why the padding happens outside: TorchTPU pairs a collective across ranks by
program, so every rank must run the identical program around it. A row count
that differs between ranks, or a rank-dependent pad inside the program, hangs
(eager) or mismatches (compiled) the collectives.
"""

import functools
from typing import TYPE_CHECKING, Any, NamedTuple, cast

import torch
from vllm.model_executor.layers.logits_processor import LogitsProcessor

from vllm_torchtpu import envs, utils
from vllm_torchtpu.distributed.collectives import all_to_all
from vllm_torchtpu.logger import init_logger

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.distributed.parallel_state import GroupCoordinator
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        VocabParallelEmbedding,
    )

logger = init_logger(__name__)

# Set on every VocabParallelEmbedding (and ParallelLMHead) built over the EP
# group, and read by its forward and by TpuLogitsProcessor._get_logits.
DP_VOCAB_ATTR = "_tpu_dp_vocab"
# The shard bounds the TPU vocab patch registers as buffers on every
# VocabParallelEmbedding, so the compiled graph carries no rank-specific
# constants.
_SHARD_BOUND_BUFFERS = (
    "org_vocab_start_index",
    "org_vocab_end_index",
    "num_org_vocab_padding",
    "added_vocab_start_index",
    "added_vocab_end_index",
)


def _ineligible_reason(vllm_config: "VllmConfig") -> str | None:
    pc = vllm_config.parallel_config
    if not utils.dp_engines_in_lockstep(pc):
        return (
            "it needs data parallelism with expert parallelism, which steps the "
            "DP engines in lockstep"
        )
    if pc.pipeline_parallel_size > 1:
        return "pipeline parallelism is on"
    if pc.prefill_context_parallel_size > 1:
        return "prefill context parallelism is on"
    if vllm_config.lora_config is not None:
        return "LoRA is on"
    if vllm_config.model_config.runner_type == "pooling":
        return (
            "pooling models compute no logits, so busy engines would skip the "
            "lm_head collectives that idle engines run"
        )
    if vllm_config.model_config.is_multimodal_model:
        # TODO: multimodal models embed outside the compiled forward, around
        # rank-local merges; enable once a multimodal DP + EP test covers it.
        return "multimodal models are not covered yet"
    return None


def group_for_new_layer(
    num_embeddings: int, org_num_embeddings: int | None, padding_size: int
) -> "GroupCoordinator | None":
    """The EP group when a VocabParallelEmbedding being built with these
    arguments should shard over every DP x TP rank, else None (keep vLLM's
    TP-group sharding)."""
    if not envs.TPU_DP_VOCAB_PARALLEL:
        return None
    from vllm.config import get_current_vllm_config
    from vllm.distributed.parallel_state import get_dp_group, get_ep_group, get_tp_group
    from vllm.model_executor.layers.vocab_parallel_embedding import pad_vocab_size

    vllm_config = get_current_vllm_config()
    reason = _ineligible_reason(vllm_config)
    if reason is not None:
        logger.warning_once(
            "Ignoring TPU_DP_VOCAB_PARALLEL: %s. The embedding and lm_head stay "
            "sharded over the TP group.",
            reason,
        )
        return None
    if num_embeddings != vllm_config.model_config.get_vocab_size():
        return None  # Not a table over the text vocabulary.
    ep, dp, tp = get_ep_group(), get_dp_group(), get_tp_group()
    if ep.world_size != dp.world_size * tp.world_size or ep.rank_in_group != (
        utils.ep_rank(
            dp_rank=dp.rank_in_group, tp_rank=tp.rank_in_group, tp_size=tp.world_size
        )
    ):
        raise RuntimeError(
            "TPU_DP_VOCAB_PARALLEL expects the EP group to be every DP x TP rank "
            "with ep_rank = dp_rank * tp_size + tp_rank; got "
            f"ep={ep.rank_in_group}/{ep.world_size}, "
            f"dp={dp.rank_in_group}/{dp.world_size}, "
            f"tp={tp.rank_in_group}/{tp.world_size}."
        )
    # Padded as in VocabParallelEmbedding.__init__, which splits the original
    # and the added vocab evenly over the group.
    org_vocab_size = org_num_embeddings or num_embeddings
    org_padded = pad_vocab_size(org_vocab_size, padding_size)
    padded = pad_vocab_size(org_padded + num_embeddings - org_vocab_size, padding_size)
    if org_padded % ep.world_size or padded % ep.world_size:
        logger.warning_once(
            "Ignoring TPU_DP_VOCAB_PARALLEL for a %d-row vocab: padded to %d rows "
            "(padding_size %d), it does not split over the %d DP x TP ranks. "
            "This layer stays sharded over the TP group.",
            num_embeddings,
            padded,
            padding_size,
            ep.world_size,
        )
        return None
    logger.info_once(
        "TPU_DP_VOCAB_PARALLEL: the embedding and lm_head are sharded over all "
        "%d DP x TP ranks (DP %d x TP %d).",
        ep.world_size,
        dp.world_size,
        tp.world_size,
    )
    return ep


def _groups() -> "tuple[GroupCoordinator, GroupCoordinator]":
    from vllm.distributed.parallel_state import get_dp_group, get_tp_group

    return get_dp_group(), get_tp_group()


def embedding_forward(
    layer: "VocabParallelEmbedding", input_: torch.Tensor
) -> torch.Tensor:
    """The embedding of this engine's `input_` from a vocab sharded over every
    DP x TP rank. Every engine passes the same number of ids."""
    import vllm.model_executor.layers.vocab_parallel_embedding as vpe

    dp, tp = _groups()
    ids = input_.reshape(-1)
    if dp.world_size > 1:
        ids = dp.all_gather(ids, dim=0)
    masked, mask = vpe.get_masked_input_and_mask(
        ids, *(getattr(layer, name) for name in _SHARD_BOUND_BUFFERS)
    )
    out = layer.quant_method.embedding(layer, masked.long())
    out = out.masked_fill(mask.unsqueeze(-1), 0)
    if dp.world_size > 1:
        out = dp.reduce_scatter(out, dim=0)
    if tp.world_size > 1:
        out = tp.all_reduce(out)
    return out.view(*input_.shape, out.shape[-1])


def get_logits(
    processor: "LogitsProcessor",
    hidden_states: torch.Tensor,
    lm_head: "VocabParallelEmbedding",
    embedding_bias: torch.Tensor | None,
) -> torch.Tensor:
    """Full-vocab logits for this rank's rows from an lm_head sharded over every
    DP x TP rank (the lm_head's parallel_group). Every rank passes the same
    number of rows."""
    group = lm_head.parallel_group
    assert group is not None
    dp, tp = _groups()
    rows = hidden_states.shape[0]
    gathered = dp.all_gather(hidden_states, dim=0)  # [dp * rows, hidden]
    local = processor._apply_head(lm_head, gathered, embedding_bias)
    # Block d * tp + t goes to EP rank d * tp + t: engine d's rows, the same
    # for every TP index t.
    send = local.view(dp.world_size, 1, rows, -1).expand(-1, tp.world_size, -1, -1)
    received = all_to_all(send.reshape(group.world_size, rows, -1), group)
    logits = received.transpose(0, 1).reshape(rows, -1)
    return logits[:, : processor.org_vocab_size]


def _packed_bf16_max(local: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # Monotone signed BF16 key in the high half and inverted column in the low
    # half. Signed zeros tie, NaNs win, and equal keys pick the first column.
    # A single int32 max replaces the variadic value/index reduction.
    shard_size = local.shape[-1]
    s = local.to(torch.float32).view(torch.int32)
    abs_bits = s & 0x7FFF0000
    key = torch.where(s < 0, -abs_bits, abs_bits)
    key = torch.where(abs_bits > 0x7F800000, 0x7FFF0000, key)
    inv_cols = 65535 - torch.arange(shard_size, device=local.device, dtype=torch.int32)
    best = (key | inv_cols).amax(dim=-1)
    local_idx = 65535 - (best & 0xFFFF)
    best_key = best & (-65536)
    raw_mag = best_key.abs()
    vals_bits = torch.where(
        best_key < 0,
        raw_mag | (-2147483648),
        raw_mag,
    )
    vals_bits = torch.where(best_key == 0x7FFF0000, 0x7FC00000, vals_bits)
    return vals_bits, local_idx


def get_top_tokens(
    processor: "LogitsProcessor",
    hidden_states: torch.Tensor,
    lm_head: "VocabParallelEmbedding",
    embedding_bias: torch.Tensor | None,
) -> torch.Tensor:
    """Greedy token id per row from an lm_head sharded over every DP x TP rank,
    without all-to-all of full-vocab logits.

    Each EP rank projects all DP engines' rows onto its 1 / (DP * TP) vocab
    shard, takes the local (max_val, global_idx) pair, and exchanges only the
    2-int32 pairs over the EP group (O(EP * rows) vs O(rows * vocab_size)).
    Ties resolve to the lowest EP rank (lowest token id), matching
    ``torch.argmax`` over the full logits.
    """
    if processor.scale <= 0.0 and processor.scale != 1.0:
        raise ValueError(
            "TPU_DP_VOCAB_PARALLEL local argmax does not support non-positive "
            f"logit scale {processor.scale}."
        )
    group = lm_head.parallel_group
    assert group is not None
    dp, tp = _groups()
    rows = hidden_states.shape[0]
    gathered = dp.all_gather(hidden_states, dim=0)  # [dp * rows, hidden]
    local = processor._apply_head(lm_head, gathered, embedding_bias)
    if processor.soft_cap is not None:
        local = torch.tanh(local / processor.soft_cap) * processor.soft_cap
    if processor.scale != 1.0:
        local = local * processor.scale

    # Mask any padding columns beyond org_vocab_end_index using the registered
    # shard-bound buffers so every rank compiles the identical XLA program.
    shard_size = local.shape[-1]
    vocab_start = getattr(
        lm_head, "org_vocab_start_index", lm_head.shard_indices.org_vocab_start_index
    )
    vocab_end = getattr(
        lm_head, "org_vocab_end_index", lm_head.shard_indices.org_vocab_end_index
    )
    col_ids = (
        torch.arange(shard_size, device=local.device, dtype=torch.int64) + vocab_start
    )
    local = local.masked_fill(col_ids >= vocab_end, float("-inf"))

    # The MTP fused loop traces once for all token buckets. Comparing its
    # symbolic row count to 16 would specialize the entire draft graph.
    # Use the configured draft role for every row count, keeping the
    # selected target head restricted to its fixed 48-row verify bucket.
    packed_rows = getattr(processor, "_glm_loop_packed_rows", None)
    if (
        (packed_rows == 16 or (packed_rows == 48 and rows == 48))
        and getattr(lm_head, DP_VOCAB_ATTR, False)
        and dp.world_size in (4, 16)
        and tp.world_size == 2
        and group.world_size == dp.world_size * tp.world_size
        and hidden_states.shape[-1] == 6144
        and hidden_states.dtype == local.dtype == torch.bfloat16
        and processor.org_vocab_size == shard_size * group.world_size == 154880
        and processor.scale == 1.0
        and processor.soft_cap is None
        and embedding_bias is None
    ):
        vals_bits, local_idx = _packed_bf16_max(local)
    else:
        local_vals, local_idx = local.max(dim=-1)  # [dp * rows]
        vals_bits = local_vals.to(torch.float32).contiguous().view(torch.int32)
    global_idx = (local_idx + vocab_start).to(torch.int32)
    # Pack (f32_bits, i32_idx) into one [EP, 2, rows] int32 all-to-all so each
    # slice along dim=1 is contiguous for bitcasting back to float32.
    pair = torch.stack(
        [vals_bits.view(dp.world_size, rows), global_idx.view(dp.world_size, rows)],
        dim=1,
    )  # [dp, 2, rows]
    send = (
        pair.unsqueeze(1)
        .expand(-1, tp.world_size, -1, -1)
        .reshape(group.world_size, 2, rows)
    )
    recv = all_to_all(send, group)  # [EP, 2, rows]
    recv_vals = recv[:, 0, :].contiguous().view(torch.float32)  # [EP, rows]
    recv_idx = recv[:, 1, :]  # [EP, rows]
    best_shard = recv_vals.argmax(dim=0, keepdim=True)  # [1, rows]
    return recv_idx.gather(0, best_shard).squeeze(0)


def draft_top_tokens(
    draft_model: torch.nn.Module,
    hidden_states: torch.Tensor,
    spec_step_idx: int = 0,
) -> torch.Tensor | None:
    """Return greedy ``[rows]`` int32 draft token ids via EP-sharded local
    argmax when the draft's lm_head uses ``TPU_DP_VOCAB_PARALLEL``, else None."""
    if getattr(draft_model, "draft_id_to_target_id", None) is not None:
        return None
    inner = getattr(draft_model, "model", None)
    # DeepSeek / GLM-5.2 MTP: per-layer shared_head (RMSNorm + shared ParallelLMHead)
    # and inner model.logits_processor.
    layers = getattr(inner, "layers", None)
    inner_lp = getattr(inner, "logits_processor", None)
    if layers is not None and inner_lp is not None:
        num_mtp = getattr(inner, "num_mtp_layers", None)
        start_idx = getattr(inner, "mtp_start_layer_idx", None)
        if num_mtp is not None and start_idx is not None:
            layer_key = str(start_idx + (spec_step_idx % num_mtp))
            mtp_layer = (
                layers[layer_key]
                if isinstance(layers, torch.nn.ModuleDict)
                else layers[spec_step_idx % num_mtp]
            )
            shared_head = getattr(mtp_layer, "shared_head", None)
            head = getattr(shared_head, "head", None)
            if (
                shared_head is not None
                and head is not None
                and getattr(head, DP_VOCAB_ATTR, False)
            ):
                normed = shared_head(hidden_states)
                return get_top_tokens(
                    inner_lp, normed, head, getattr(head, "bias", None)
                )
    # Generic top-level lm_head + logits_processor.
    lp = getattr(draft_model, "logits_processor", None)
    head = getattr(draft_model, "lm_head", None)
    if lp is not None and head is not None and getattr(head, DP_VOCAB_ATTR, False):
        return get_top_tokens(lp, hidden_states, head, getattr(head, "bias", None))
    return None


class TpuLogitsProcessor(LogitsProcessor):
    """LogitsProcessor whose lm_head may be sharded over every DP x TP rank.

    register_logits_processor makes it the class every model's LogitsProcessor
    is built as, through vLLM's out-of-tree PluggableLayer replacement.
    """

    _glm_loop_packed_rows: int | None = None

    def _get_logits(
        self,
        hidden_states: torch.Tensor,
        lm_head: "VocabParallelEmbedding",
        embedding_bias: torch.Tensor | None,
        skip_gather: bool = False,
    ) -> torch.Tensor | None:
        if not getattr(lm_head, DP_VOCAB_ATTR, False):
            return super()._get_logits(
                hidden_states, lm_head, embedding_bias, skip_gather
            )
        if skip_gather:
            raise NotImplementedError(
                "TPU_DP_VOCAB_PARALLEL: an lm_head sharded over DP has no "
                "TP-local logits to return (skip_gather)."
            )
        return get_logits(self, hidden_states, lm_head, embedding_bias)

    def get_top_tokens(
        self,
        lm_head: "VocabParallelEmbedding",
        hidden_states: torch.Tensor,
        embedding_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if not getattr(lm_head, DP_VOCAB_ATTR, False):
            return super().get_top_tokens(lm_head, hidden_states, embedding_bias)
        return get_top_tokens(self, hidden_states, lm_head, embedding_bias).to(
            torch.int64
        )


def configure_glm_loop_top_tokens(
    processor: "LogitsProcessor | None", config: "VllmConfig", *, draft: bool
) -> None:
    """Select the GLM Loop MTP5 head by its nominal verify or draft bucket.

    Draft proposals always run greedy local argmax regardless of whether
    ``TPU_GREEDY_TOP_TOKENS`` is enabled for the target model, so ``draft=True``
    only requires ``TPU_DP_VOCAB_PARALLEL``.
    """
    if not isinstance(processor, TpuLogitsProcessor):
        return
    pc = config.parallel_config
    spec = config.speculative_config
    if (
        envs.TPU_DP_VOCAB_PARALLEL
        and (draft or envs.TPU_GREEDY_TOP_TOKENS)
        and pc.pipeline_parallel_size == pc.prefill_context_parallel_size == 1
        and pc.decode_context_parallel_size == pc.tensor_parallel_size == 2
        and pc.data_parallel_size in (4, 16)
        and pc.enable_expert_parallel
        and spec is not None
        and spec.method == "mtp"
        and spec.num_speculative_tokens == 5
    ):
        processor._glm_loop_packed_rows = 16 if draft else 48


def register_logits_processor() -> None:
    """Under TPU_DP_VOCAB_PARALLEL, build every LogitsProcessor as a
    TpuLogitsProcessor."""
    from vllm.model_executor import custom_op

    if not envs.TPU_DP_VOCAB_PARALLEL:
        return
    if custom_op.op_registry_oot.get(LogitsProcessor.__name__) is TpuLogitsProcessor:
        return
    LogitsProcessor.register_oot(TpuLogitsProcessor)


def check_layers_sharded_over_dp(model: torch.nn.Module) -> bool:
    """Whether the model has an embedding or lm_head sharded over DP.

    Raises if the model cannot run them:
    - a layer sharded over DP shares a parameter with one sharded over the TP
      group: an lm_head tied to an input embedding that took the other sharding
      (a subclass, or a table TPU_DP_VOCAB_PARALLEL leaves alone);
    - a layer is sharded over DP but a LogitsProcessor of the model is not a
      TpuLogitsProcessor (a subclass, which the out-of-tree replacement does
      not reach; the model may pass its input embedding to it as the lm_head),
      or an lm_head is sharded over DP and the model has no LogitsProcessor.
    """
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        ParallelLMHead,
        VocabParallelEmbedding,
    )

    owners: dict[int, tuple[str, bool]] = {}
    processors: dict[str, LogitsProcessor] = {}
    found = dp_lm_head = False
    for name, module in model.named_modules():
        if isinstance(module, LogitsProcessor):
            processors[name] = module
            continue
        if not isinstance(module, VocabParallelEmbedding):
            continue
        over_dp = bool(getattr(module, DP_VOCAB_ATTR, False))
        found |= over_dp
        dp_lm_head |= over_dp and isinstance(module, ParallelLMHead)
        for param in module.parameters(recurse=False):
            owner, owner_over_dp = owners.setdefault(id(param), (name, over_dp))
            if owner_over_dp != over_dp:
                dp_name, tp_name = (name, owner) if over_dp else (owner, name)
                raise NotImplementedError(
                    f"TPU_DP_VOCAB_PARALLEL: {dp_name} is sharded over all DP x "
                    f"TP ranks but shares a weight with {tp_name}, which stays "
                    "sharded over the TP group (tied embeddings). Unset "
                    "TPU_DP_VOCAB_PARALLEL for this model."
                )
    bypass = [
        f"{name} ({type(processor).__name__})"
        for name, processor in processors.items()
        if not isinstance(processor, TpuLogitsProcessor)
    ]
    if (found and bypass) or (dp_lm_head and not processors):
        raise NotImplementedError(
            "TPU_DP_VOCAB_PARALLEL: a layer is sharded over all DP x TP ranks, "
            "but the model computes logits without TpuLogitsProcessor "
            f"({', '.join(bypass) or 'no LogitsProcessor'}). Unset "
            "TPU_DP_VOCAB_PARALLEL for this model."
        )
    return found


_DP_VOCAB_SAMPLE_OP_ATTR = "_tpu_dp_vocab_sample_op"


class DpVocabSampleOutput(NamedTuple):
    """Per-row sampling & verification outputs from EP-sharded LM head."""

    sampled_tokens: torch.Tensor
    draft_probs: torch.Tensor
    recovered_tokens: torch.Tensor
    greedy_tokens: torch.Tensor
    used_fast_path: torch.Tensor


def resolve_dp_vocab_sample_owner(
    model: torch.nn.Module,
) -> torch.nn.Module | None:
    """Resolves the passthrough LM-head owner eligible for EP-sharded
    non-greedy candidate sampling, or ``None`` if ineligible.

    Called once during ``load_model()`` so ``build_ep_mesh()`` records the EP
    device placement before compilation cache keys are computed. Every check
    uses global model/head attributes so all EP ranks make the identical
    admission decision.
    """
    from vllm.lora.layers import LogitsProcessorWithLoRA

    from vllm_torchtpu.runner.greedy_top_tokens import find_passthrough_head_owner

    owner, reason = find_passthrough_head_owner(model)
    if owner is None:
        logger.info_once(
            "EP-sharded non-greedy sampling disabled: %s.",
            reason,
        )
        return None
    processor = getattr(owner, "logits_processor", None)
    head = getattr(owner, "lm_head", None)
    if (
        not isinstance(processor, TpuLogitsProcessor)
        or isinstance(processor, LogitsProcessorWithLoRA)
        or head is None
        or not getattr(head, DP_VOCAB_ATTR, False)
        or getattr(head, "parallel_group", None) is None
    ):
        return None
    if processor.logits_as_input or processor.scale <= 0.0:
        return None
    if processor.soft_cap is not None and processor.soft_cap <= 0.0:
        return None
    # Check global vocab sizes (not rank-local shard_indices.num_added_elements)
    # so every EP rank agrees uniformly when a model has small added_vocab.
    head_num_emb = getattr(head, "num_embeddings", None)
    head_org_vocab = getattr(head, "org_vocab_size", None)
    if (
        head_num_emb is None
        or head_org_vocab is None
        or head_num_emb != head_org_vocab
        or processor.vocab_size != processor.org_vocab_size
        or getattr(head, "num_embeddings_padded", None)
        != getattr(head, "org_vocab_size_padded", None)
    ):
        return None
    if not isinstance(getattr(head, "org_vocab_start_index", None), torch.Tensor):
        return None
    if not isinstance(getattr(head, "org_vocab_end_index", None), torch.Tensor):
        return None

    # Arm the EP mesh and register the jax_op at load time (outside Dynamo) so
    # ep_device_placement_key() covers this op and tracing sees a registered op.
    weight = getattr(head, "weight", None)
    if (
        weight is not None
        and isinstance(weight, torch.Tensor)
        and weight.device.type == "tpu"
    ):
        from vllm_torchtpu.distributed.ep_mesh import (
            EP_AXIS_NAME,
            build_ep_mesh,
            ep_rank_order,
        )
        from vllm_torchtpu.layers.core.dp_vocab_sampling import (
            default_candidates_per_shard,
        )

        mesh = build_ep_mesh(axis_name=EP_AXIS_NAME)
        if mesh is None or ep_rank_order() is None:
            return None
        dp, tp = _groups()
        shard_vocab = int(head.num_embeddings_per_partition)
        ep_size = int(head.parallel_group.world_size)
        kc = default_candidates_per_shard(ep_size, shard_vocab)
        sig = (
            dp.world_size,
            tp.world_size,
            processor.org_vocab_size,
            shard_vocab,
            kc,
        )
        op = _dp_vocab_sample_jax_op(*sig)
        setattr(head, _DP_VOCAB_SAMPLE_OP_ATTR, (sig, op))
    return owner


@functools.cache
def _dp_vocab_sample_jax_op(
    dp_size: int,
    tp_size: int,
    vocab_size: int,
    shard_vocab: int,
    kc: int,
) -> Any:
    """Builds and caches the ``pallas.jax_op`` for EP candidate sampling."""
    import jax
    from jax.sharding import PartitionSpec as P
    from torch.tpu import pallas

    from vllm_torchtpu.distributed.ep_mesh import (
        EP_AXIS_NAME,
        build_ep_mesh,
        ep_rank_order,
    )
    from vllm_torchtpu.layers.core.dp_vocab_sampling import ep_candidate_sample

    mesh = build_ep_mesh(axis_name=EP_AXIS_NAME)
    order = ep_rank_order()
    assert mesh is not None, "EP-sharded candidate sampling requires an EP mesh"
    run = functools.partial(
        ep_candidate_sample,
        mesh=mesh,
        axis_name=EP_AXIS_NAME,
        dp_size=dp_size,
        tp_size=tp_size,
        vocab_size=vocab_size,
        kc=kc,
        ep_order=order,
    )

    # torch_tpu infers static argnums from annotations: every operand is jax.Array.
    def fn(
        local_logits: jax.Array,
        all_temps: jax.Array,
        vocab_start: jax.Array,
        vocab_end: jax.Array,
        temperatures: jax.Array,
        top_k: jax.Array,
        top_p: jax.Array,
        row_draft_ids: jax.Array,
        rng_seed: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
        return run(
            local_logits,
            all_temps,
            vocab_start,
            vocab_end,
            temperatures,
            top_k,
            top_p,
            row_draft_ids,
            rng_seed,
        )

    spec = P(EP_AXIS_NAME)
    op_name = (
        f"pallas::dp_vocab_sample_dp{dp_size}_tp{tp_size}"
        f"_v{vocab_size}_vs{shard_vocab}_k{kc}"
    )
    op = pallas.jax_op(
        op_name,
        fn,
        mesh=mesh,
        input_partition_specs=(spec,) * 9,
        output_partition_specs=(spec,) * 5,
    )

    def _fake(
        local_logits: torch.Tensor,
        all_temps: torch.Tensor,
        vocab_start: torch.Tensor,
        vocab_end: torch.Tensor,
        temperatures: torch.Tensor,
        top_k: torch.Tensor,
        top_p: torch.Tensor,
        row_draft_ids: torch.Tensor,
        rng_seed: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        rows = temperatures.shape[1]
        i32_rows = temperatures.new_empty((1, rows), dtype=torch.int32)
        f32_rows = temperatures.new_empty((1, rows), dtype=torch.float32)
        i32_scalar = temperatures.new_empty((1,), dtype=torch.int32)
        return (
            i32_rows,
            f32_rows,
            i32_rows.new_empty((1, rows)),
            i32_rows.new_empty((1, rows)),
            i32_scalar,
        )

    op.register_fake(_fake)
    logger.info_once(
        "EP-sharded non-greedy sampling armed | dp=%d tp=%d ep=%d vocab=%d "
        "shard_vocab=%d kc=%d merged_width=%d",
        dp_size,
        tp_size,
        dp_size * tp_size,
        vocab_size,
        shard_vocab,
        kc,
        dp_size * tp_size * kc,
    )
    return op


def _dp_vocab_sample_cpu(
    local: torch.Tensor,
    group: "GroupCoordinator",
    dp_size: int,
    tp_size: int,
    vocab_size: int,
    temperatures: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    row_draft_ids: torch.Tensor,
    rng_seed: torch.Tensor,
) -> DpVocabSampleOutput:
    """CPU reference path exercising the exact same EP-group all_to_all protocol
    for threaded CPU unit tests."""
    from vllm_torchtpu.layers.adapter.sample.top_k_top_p import (
        SAMPLING_EPS,
        apply_top_k_top_p_probs_and_mask,
        gumbel_noise_from_uniform,
    )

    rows = temperatures.shape[0]
    send = local.view(dp_size, 1, rows, -1).expand(-1, tp_size, -1, -1)
    received = all_to_all(send.reshape(group.world_size, rows, -1), group)
    full_logits = received.transpose(0, 1).reshape(rows, -1)[:, :vocab_size]

    greedy = torch.argmax(full_logits, dim=-1).to(torch.int32)
    is_greedy = temperatures <= SAMPLING_EPS
    safe_t = torch.where(is_greedy, torch.ones_like(temperatures), temperatures)
    scaled = full_logits.to(torch.float32) / safe_t.unsqueeze(-1)
    probs, kept = apply_top_k_top_p_probs_and_mask(
        scaled, top_k.unsqueeze(-1), top_p.unsqueeze(-1)
    )
    gen = torch.Generator(device=local.device)
    seed_val = (int(rng_seed[0].item()) & 0x7FFFFFFF) ^ (
        (int(rng_seed[1].item()) & 0x7FFFFFFF) << 16
    )
    gen.manual_seed(seed_val)
    neg_inf = torch.tensor(float("-inf"), dtype=torch.float32, device=local.device)

    u_s = torch.rand(probs.shape, dtype=torch.float32, generator=gen)
    s_scores = torch.where(kept, scaled + gumbel_noise_from_uniform(u_s), neg_inf)
    any_kept = torch.any(kept, dim=-1)
    sampled = torch.argmax(s_scores, dim=-1).to(torch.int32)
    sampled = torch.where(is_greedy | ~any_kept, greedy, sampled)

    valid_draft = row_draft_ids >= 0
    safe_draft = row_draft_ids.clamp(min=0).to(torch.int64)
    draft_probs = torch.where(
        valid_draft,
        probs.gather(-1, safe_draft.unsqueeze(-1)).squeeze(-1),
        torch.zeros(rows, dtype=torch.float32, device=local.device),
    )
    cols = torch.arange(vocab_size, device=local.device, dtype=torch.int64).unsqueeze(0)
    is_draft = (cols == safe_draft.unsqueeze(-1)) & valid_draft.unsqueeze(-1)
    rec_kept = kept & ~is_draft
    u_r = torch.rand(probs.shape, dtype=torch.float32, generator=gen)
    r_scores = torch.where(rec_kept, scaled + gumbel_noise_from_uniform(u_r), neg_inf)
    recovered = torch.argmax(r_scores, dim=-1).to(torch.int32)
    has_mass = torch.any(rec_kept, dim=-1)
    recovered = torch.where(is_greedy | ~has_mass, greedy, recovered)
    return DpVocabSampleOutput(
        sampled_tokens=sampled,
        draft_probs=draft_probs,
        recovered_tokens=recovered,
        greedy_tokens=greedy,
        used_fast_path=torch.zeros((), dtype=torch.int32, device=local.device),
    )


def dp_vocab_sample(
    owner: torch.nn.Module,
    hidden_states: torch.Tensor,
    temperatures: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    row_draft_ids: torch.Tensor,
    rng_seed: torch.Tensor,
) -> DpVocabSampleOutput:
    """Samples tokens and spec-verify probabilities directly from an EP-sharded
    LM head without gathering full-vocab logits on the fast path."""
    processor = cast(TpuLogitsProcessor, owner.logits_processor)
    lm_head = cast("VocabParallelEmbedding", owner.lm_head)
    embedding_bias = getattr(lm_head, "bias", None)
    group = lm_head.parallel_group
    assert group is not None
    dp, tp = _groups()

    gathered = (
        dp.all_gather(hidden_states, dim=0) if dp.world_size > 1 else hidden_states
    )
    temps_f32 = temperatures.to(torch.float32)
    all_temps = dp.all_gather(temps_f32, dim=0) if dp.world_size > 1 else temps_f32
    local = processor._apply_head(lm_head, gathered, embedding_bias)
    if processor.soft_cap is not None:
        local = torch.tanh(local / processor.soft_cap) * processor.soft_cap
    if processor.scale != 1.0:
        local = local * processor.scale

    seed_i32 = (
        rng_seed.view(torch.int32)
        if rng_seed.dtype == torch.float32
        else rng_seed.to(torch.int32)
    )
    if local.device.type != "tpu":
        return _dp_vocab_sample_cpu(
            local,
            group,
            dp.world_size,
            tp.world_size,
            processor.org_vocab_size,
            temps_f32,
            top_k.to(torch.int32),
            top_p.to(torch.float32),
            row_draft_ids.to(torch.int32),
            seed_i32,
        )

    from vllm_torchtpu.layers.core.dp_vocab_sampling import (
        default_candidates_per_shard,
    )

    shard_vocab = int(local.shape[-1])
    kc = default_candidates_per_shard(group.world_size, shard_vocab)
    sig = (
        dp.world_size,
        tp.world_size,
        processor.org_vocab_size,
        shard_vocab,
        kc,
    )
    armed = getattr(lm_head, _DP_VOCAB_SAMPLE_OP_ATTR, None)
    if armed is not None and armed[0] == sig:
        op = armed[1]
    else:
        op = _dp_vocab_sample_jax_op(*sig)
    vocab_start = lm_head.org_vocab_start_index.to(torch.int32)
    vocab_end = lm_head.org_vocab_end_index.to(torch.int32)
    operands = (
        local,
        all_temps,
        vocab_start,
        vocab_end,
        temps_f32,
        top_k.to(torch.int32),
        top_p.to(torch.float32),
        row_draft_ids.to(torch.int32),
        seed_i32,
    )
    outs = op(*(t.reshape(1, *t.shape) for t in operands))
    return DpVocabSampleOutput(
        sampled_tokens=outs[0][0],
        draft_probs=outs[1][0],
        recovered_tokens=outs[2][0],
        greedy_tokens=outs[3][0],
        used_fast_path=outs[4][0],
    )
