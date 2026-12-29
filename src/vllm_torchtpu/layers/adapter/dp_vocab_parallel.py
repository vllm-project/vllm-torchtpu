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
adding at most 0.15 GiB to peak HBM at 8,192 to 16,384 tokens per engine. With
additional_config tpu_dp_vocab_embed_rows (DP_VOCAB_EMBED_ROWS_KEY), each rank
instead sends only the rows it owns to their engines in token buckets up to
the one that holds max(max_num_seqs, 8) x (1 + speculative tokens) tokens per
engine, at most the largest (TPUModelRunner._max_decode_tokens), and larger
buckets reduce-scatter inside the same op (layers/core/dp_vocab_embedding.py).

Under speculative decoding only the embedding is sharded over DP, and only with
an EAGLE or MTP draft sharded over the TP group: idle engines replay its
forwards, so every engine runs each draft lookup too. The lm_head stays on the
TP group there, since a verify step's logits batch exceeds the request bucket
the runner pads it to.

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
from typing import TYPE_CHECKING, Any, cast

import torch
from vllm.model_executor.layers.logits_processor import LogitsProcessor

from vllm_torchtpu import envs, utils
from vllm_torchtpu.additional_config_flags import (
    DP_VOCAB_EMBED_ROWS_KEY,
    additional_config_bool,
)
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
# The owned-row lookup op and the vocabulary size it serves, when
# DP_VOCAB_EMBED_ROWS_KEY is on; set by prebuild_embed_rows.
_EMBED_ROWS: tuple[Any, int] | None = None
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
    if pc.prefill_context_parallel_size > 1 or pc.decode_context_parallel_size > 1:
        return "context parallelism is on"
    spec = vllm_config.speculative_config
    if spec is not None and not _draft_runs_on_every_engine(vllm_config):
        return (
            "speculative decoding is on with a draft other than an EAGLE or MTP "
            "draft sharded over the TP group (TP > 1)"
        )
    if spec is not None and getattr(
        vllm_config.model_config.hf_text_config, "tie_word_embeddings", False
    ):
        return (
            "speculative decoding is on and the lm_head is tied to the embedding, "
            "which then has to stay on the TP group with it"
        )
    if vllm_config.lora_config is not None:
        return "LoRA is on"
    if vllm_config.model_config.runner_type == "pooling":
        return (
            "pooling models compute no logits, so busy engines would skip the "
            "lm_head collectives that idle engines run"
        )
    if vllm_config.model_config.supports_multimodal_inputs:
        # TODO: multimodal inputs embed outside the compiled forward, around
        # rank-local merges; enable once a multimodal DP + EP test covers it.
        # Text-only runs (--language-model-only) embed in the forward.
        return "multimodal inputs are not covered yet (--language-model-only runs are)"
    if envs.TPU_GREEDY_TOP_TOKENS:
        return "TPU_GREEDY_TOP_TOKENS reads TP-sharded logits"
    return None


def _draft_runs_on_every_engine(vllm_config: "VllmConfig") -> bool:
    """Whether every DP engine runs each draft forward at the same shapes, as
    the embedding's collectives need: an EAGLE or MTP draft sharded over the
    TP group, whose forwards idle engines replay
    (`Eagle3Proposer.run_dp_dummy_draft`). Read from the config before the
    model loads; TPUModelRunner.load_model checks that the loaded drafter's
    `_dp_lockstep_sharded` agrees."""
    spec = vllm_config.speculative_config
    assert spec is not None
    tp_size = vllm_config.parallel_config.tensor_parallel_size
    return (
        spec.method in ("eagle", "eagle3", "mtp")
        and tp_size > 1
        and spec.draft_tensor_parallel_size in (None, tp_size)
    )


def _lm_head_ineligible_reason(vllm_config: "VllmConfig") -> str | None:
    """Why the lm_head stays on the TP group while the embedding shards over
    every DP x TP rank, or None."""
    if vllm_config.speculative_config is not None:
        return "speculative decoding is on (its logits batches exceed max_num_reqs)"
    return None


def shards_lm_head(vllm_config: "VllmConfig") -> bool:
    """Whether TPU_DP_VOCAB_PARALLEL may shard the lm_head too under
    `vllm_config`, not only the embedding."""
    return _lm_head_ineligible_reason(vllm_config) is None


def group_for_new_layer(
    num_embeddings: int,
    org_num_embeddings: int | None,
    padding_size: int,
    *,
    lm_head: bool = False,
) -> "GroupCoordinator | None":
    """The EP group when a VocabParallelEmbedding being built with these
    arguments (a ParallelLMHead when `lm_head`) should shard over every DP x TP
    rank, else None (keep vLLM's TP-group sharding)."""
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
    lm_head_reason = _lm_head_ineligible_reason(vllm_config) if lm_head else None
    if lm_head_reason is not None:
        logger.warning_once(
            "TPU_DP_VOCAB_PARALLEL shards only the embedding: %s. The lm_head "
            "stays sharded over the TP group.",
            lm_head_reason,
        )
        return None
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
        "TPU_DP_VOCAB_PARALLEL: the %s is sharded over all %d DP x TP ranks "
        "(DP %d x TP %d).",
        "lm_head" if lm_head else "embedding",
        ep.world_size,
        dp.world_size,
        tp.world_size,
    )
    return ep


def _groups() -> "tuple[GroupCoordinator, GroupCoordinator]":
    from vllm.distributed.parallel_state import get_dp_group, get_tp_group

    return get_dp_group(), get_tp_group()


# Cached: prebuild_embed_rows runs on every load_model, and each build would
# register the op name again. The DP and TP groups are fixed per process. Each
# cache key gets its own op name: a torch custom op registered under a taken
# name replaces the earlier one, which would then run this build's body.
@functools.cache
def _build_embed_rows_op(vocab_size: int, max_tokens: int) -> Any:
    import jax
    from jax.sharding import PartitionSpec
    from torch.tpu import pallas

    from vllm_torchtpu.layers.core.dp_vocab_embedding import (
        DP_AXIS,
        TP_AXIS,
        owned_rows_lookup,
    )

    dp, tp = _groups()
    # No device array: get_pallas_mesh numbers mesh positions by PyTorch rank,
    # rank dp_rank * tp_size + tp_rank at (dp_rank, tp_rank).
    mesh = pallas.get_pallas_mesh(
        axis_names=(DP_AXIS, TP_AXIS),
        mesh_shape=(int(dp.world_size), int(tp.world_size)),
    )

    # torch_tpu reads the operand types from these annotations.
    def fn(ids: jax.Array, table: jax.Array, start: jax.Array) -> jax.Array:
        return owned_rows_lookup(
            ids, table, start, mesh=mesh, vocab_size=vocab_size, max_tokens=max_tokens
        )

    spec = PartitionSpec(DP_AXIS, TP_AXIS)
    op = pallas.jax_op(
        f"pallas::dp_vocab_embed_rows_v{vocab_size}_t{max_tokens}",
        fn,
        mesh=mesh,
        input_partition_specs=(spec,) * 3,
        output_partition_specs=(spec,),
    )
    op.register_fake(
        lambda ids, table, start: table.new_empty((*ids.shape, table.shape[-1]))
    )
    return op


def prebuild_embed_rows(
    model: torch.nn.Module, max_tokens: int, vllm_config: "VllmConfig"
) -> None:
    """Builds the owned-row lookup when `vllm_config` turns DP_VOCAB_EMBED_ROWS_KEY
    on and `model` has an embedding sharded over DP that it takes
    (`_takes_embed_rows`; the others keep the reduce-scatter lookup); it sends
    owned rows in buckets of up to `max_tokens` ids per engine (the decode
    bucket at max_num_reqs) and reduce-scatters larger ones. Call once on
    every rank after the model loads, outside Dynamo: it builds a mesh, whose
    device placement the compile cache key must see before anything compiles."""
    global _EMBED_ROWS
    from vllm.distributed.parallel_state import get_world_group
    from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead

    from vllm_torchtpu.distributed.ep_mesh import ep_mesh_order_reason
    from vllm_torchtpu.distributed.mesh_utils import get_cp_group_layout

    _EMBED_ROWS = None
    if not additional_config_bool(vllm_config, DP_VOCAB_EMBED_ROWS_KEY):
        return
    embeddings = [
        cast("VocabParallelEmbedding", module)
        for module in model.modules()
        if getattr(module, DP_VOCAB_ATTR, False)
        and not isinstance(module, ParallelLMHead)
    ]
    if not embeddings:
        logger.warning_once(
            "%s has no effect: no embedding is sharded over DP "
            "(TPU_DP_VOCAB_PARALLEL=%d).",
            DP_VOCAB_EMBED_ROWS_KEY,
            envs.TPU_DP_VOCAB_PARALLEL,
        )
        return
    vocab_size = int(embeddings[0].org_vocab_size)
    served: list[VocabParallelEmbedding] = []
    for module in embeddings:
        skip = _embed_rows_skip_reason(module, vocab_size)
        if skip is None:
            served.append(module)
        else:
            # Logged here, outside the compiled forward, which skips it silently.
            logger.warning_once(
                "TPU_DP_VOCAB_PARALLEL: %s skips an embedding with %s; it "
                "reduce-scatters over DP.",
                DP_VOCAB_EMBED_ROWS_KEY,
                skip,
            )
    if not served:
        return
    # The op's mesh (get_pallas_mesh) orders the devices by rank, as the world
    # group lists them; the EP group is the world, since TPU_DP_VOCAB_PARALLEL
    # turns off under pipeline parallelism.
    reason = ep_mesh_order_reason(get_cp_group_layout(get_world_group()).device_ids)
    if reason is not None:
        logger.warning_once(
            "TPU_DP_VOCAB_PARALLEL: %s stays off: %s, the rank order the "
            "owned-row lookup needs. The lookup reduce-scatters over DP. "
            "MOE_FUSED_EP_SORTED_GATHER=1 keeps EP meshes in rank order, which "
            "keeps TPU_MOE_EP_HIER_RS off.",
            DP_VOCAB_EMBED_ROWS_KEY,
            reason,
        )
        return
    _EMBED_ROWS = (_build_embed_rows_op(vocab_size, max_tokens), vocab_size)
    logger.info(
        "TPU_DP_VOCAB_PARALLEL: %s on: each rank sends the embedding rows "
        "it owns to their engines in buckets of up to %d tokens per engine; "
        "larger buckets reduce-scatter over DP.",
        DP_VOCAB_EMBED_ROWS_KEY,
        max_tokens,
    )


def _embed_rows_skip_reason(
    layer: "VocabParallelEmbedding", vocab_size: int
) -> str | None:
    """What keeps the owned-row lookup, which reads the weight as the table,
    from serving `layer`, or None: it needs an unquantized table over
    `vocab_size` rows with no added vocab."""
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        UnquantizedEmbeddingMethod,
    )

    if not isinstance(layer.quant_method, UnquantizedEmbeddingMethod):
        return f"quant_method {type(layer.quant_method).__name__}"
    if layer.num_added_embeddings != 0:
        return f"{layer.num_added_embeddings} added rows"
    if layer.org_vocab_size != vocab_size:
        return f"{layer.org_vocab_size} rows, not the {vocab_size}-row text vocabulary"
    return None


def _takes_embed_rows(layer: "VocabParallelEmbedding", vocab_size: int) -> bool:
    return _embed_rows_skip_reason(layer, vocab_size) is None


def _embed_rows_forward(
    op: Any, layer: "VocabParallelEmbedding", input_: torch.Tensor
) -> torch.Tensor:
    weight = cast(torch.Tensor, layer.weight)
    ids = input_.reshape(-1).to(torch.int32)
    # The shard's first row in the padded vocabulary, rank * rows as the op
    # needs, also on a shard of padding rows only.
    start = cast(torch.Tensor, layer.padded_org_vocab_start_index).to(torch.int32)
    out = op(
        ids.reshape(1, 1, -1),
        weight.reshape(1, 1, *weight.shape),
        start.reshape(1, 1, 1),
    )
    return out.reshape(*input_.shape, weight.shape[-1])


def embedding_forward(
    layer: "VocabParallelEmbedding", input_: torch.Tensor
) -> torch.Tensor:
    """The embedding of this engine's `input_` from a vocab sharded over every
    DP x TP rank. Every engine passes the same number of ids."""
    import vllm.model_executor.layers.vocab_parallel_embedding as vpe

    if _EMBED_ROWS is not None:
        op, vocab_size = _EMBED_ROWS
        # prebuild_embed_rows logged the target model's tables this skips.
        if _takes_embed_rows(layer, vocab_size):
            return _embed_rows_forward(op, layer, input_)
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


class TpuLogitsProcessor(LogitsProcessor):
    """LogitsProcessor whose lm_head may be sharded over every DP x TP rank.

    register_logits_processor makes it the class every model's LogitsProcessor
    is built as, through vLLM's out-of-tree PluggableLayer replacement.
    """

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
