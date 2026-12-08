# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Vocab-parallel LM head over the EP ranks.

Adapted from vllm-torchtpu #3522 (row exchange) and #3742 (Markov picks).
Rows are padded identically across participating ranks. Only completed logits
or (value, local ID) candidates cross ranks; the contraction is never split.
"""

from functools import cache

import torch
from jax.sharding import PartitionSpec as P

from vllm_torchtpu import envs
from vllm_torchtpu.distributed.ep_mesh import EP_AXIS_NAME
from vllm_torchtpu.kernels.vocab_parallel_head import make_head, make_picks
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.utils import synchronize_tensors

logger = init_logger(__name__)


@cache
def build_head_op(
    world: int, vocab: int, width: int, valid: int, fp32: bool, greedy: bool
):
    from torch_tpu._internal.pallas import jax_op

    from vllm_torchtpu.distributed.ep_mesh import build_ep_mesh

    mesh = build_ep_mesh()
    assert mesh is not None
    rows = P(EP_AXIS_NAME, None)
    op = jax_op(
        f"pallas::dsv41_ep_head_w{world}_v{vocab}_n{valid}_d{width}_f{int(fp32)}_g{int(greedy)}",
        make_head(mesh, world, vocab, fp32=fp32, greedy=greedy, valid_vocab=valid),
        mesh=mesh,
        input_partition_specs=(rows, rows),
        output_partition_specs=P(EP_AXIS_NAME) if greedy else rows,
    )

    def fake(x, w):
        if greedy:
            return x.new_empty((x.shape[0],), dtype=torch.int32)
        return x.new_empty(
            (x.shape[0], valid), dtype=torch.float32 if fp32 else torch.bfloat16
        )

    op.register_fake(fake)
    return op


def _logits_processor_reason(lm_head, logits_processor) -> str | None:
    """Why the logits processor does more than return the head's matmul."""
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        UnquantizedEmbeddingMethod,
    )

    weight = lm_head.weight
    if logits_processor.logits_as_input:
        return "the logits processor takes logits as input"
    if logits_processor.soft_cap is not None:
        return f"the logits are soft-capped at {logits_processor.soft_cap}"
    if logits_processor.scale != 1.0:
        return f"the logits are scaled by {logits_processor.scale}"
    if lm_head.bias is not None:
        return "the head has a bias"
    if not isinstance(
        lm_head.quant_method, (UnquantizedEmbeddingMethod, UnquantizedLinearMethod)
    ):
        return "the head is quantized"
    if logits_processor.head_dtype not in (None, weight.dtype, torch.float32):
        return f"the head computes in {logits_processor.head_dtype}"
    return None


def whole_head_reason(lm_head, logits_processor, vllm_config) -> str | None:
    """Why ``lm_head`` must stay whole on this deployment, or None to split it."""
    from vllm_torchtpu.distributed.ep_mesh import ep_device_ids, ep_mesh_index

    if not envs.TPU_DEEPSEEK_V41_EP_VOCAB:
        return "EP vocabulary sharding is disabled"
    parallel_config = vllm_config.parallel_config
    if (
        parallel_config.tensor_parallel_size != 1
        or parallel_config.pipeline_parallel_size != 1
        or vllm_config.lora_config is not None
    ):
        return "requires TP1, PP1 and no LoRA"
    if (
        vllm_config.speculative_config is not None
        and vllm_config.speculative_config.method != "dspark"
    ):
        return "only DSpark coordinates draft rows across EP"
    if not (
        parallel_config.data_parallel_size > 1
        and parallel_config.enable_expert_parallel
    ):
        return "its collectives need DP lockstep (DP > 1 with expert parallelism)"
    if envs.TPU_GREEDY_HEAD_BACKEND == "pallas":
        return "TPU_GREEDY_HEAD_BACKEND=pallas needs the whole vocab on every rank"
    # Epic's existing auto verify kernel rounds to BF16 even with an FP32
    # processor. Don't silently replace it with FP32 first-index argmax.
    spec = vllm_config.speculative_config
    if (
        envs.TPU_GREEDY_HEAD_BACKEND == "auto"
        and logits_processor.head_dtype == torch.float32
        and spec is not None
    ):
        from vllm_torchtpu.kernels.fused_greedy_head import is_supported_shape
        from vllm_torchtpu.runner.utils import MIN_NUM_SEQS

        requests = max(MIN_NUM_SEQS, vllm_config.scheduler_config.max_num_seqs)
        if is_supported_shape(
            requests * (1 + spec.num_speculative_tokens), tuple(lm_head.weight.shape)
        ):
            return "auto uses BF16 verify; set TPU_GREEDY_HEAD_BACKEND=logits for FP32"
    reason = _logits_processor_reason(lm_head, logits_processor)
    if reason is not None:
        return reason
    ids, rank = ep_device_ids(), ep_mesh_index()
    if ids is None or rank is None or len(ids) < 2:
        return "it needs EP over 2 or more ranks"
    weight = lm_head.weight
    if weight.shape[0] % len(ids) or weight.dtype != torch.bfloat16:
        return (
            f"it needs a BF16 vocab divisible by {len(ids)}; got "
            f"{tuple(weight.shape)} {weight.dtype}"
        )
    world = torch.distributed.get_world_size()
    if len(ids) != world:
        return (
            f"its mesh spans the whole world of {world} ranks, and the EP "
            f"group has {len(ids)}"
        )
    return None


def shard_lm_head(
    lm_head: torch.nn.Module,
    logits_processor,
    vllm_config,
    *,
    markov_w1: torch.Tensor | None = None,
) -> bool:
    """Keep only this rank's vocab slice of ``lm_head.weight`` and attach the
    head op where the head can be split; returns whether it was split."""
    from vllm_torchtpu.distributed.ep_mesh import ep_device_ids, ep_mesh_index

    reason = whole_head_reason(lm_head, logits_processor, vllm_config)
    if reason is not None:
        logger.info("LM head kept whole (not vocab-parallel): %s", reason)
        return False
    if markov_w1 is not None:
        from vllm_torchtpu.distributed.ep_mesh import get_ep_group

        group = get_ep_group()
        assert group is not None
        finite = markov_w1.dtype == torch.bfloat16 and bool(
            torch.isfinite(markov_w1).all()
        )
        eligible = torch.tensor(int(finite), device="cpu")
        torch.distributed.all_reduce(
            eligible, op=torch.distributed.ReduceOp.MIN, group=group.cpu_group
        )
        if not bool(eligible):
            logger.info(
                "LM head kept whole: Markov w1 must be finite BF16 on every EP rank"
            )
            return False
    ids, rank = ep_device_ids(), ep_mesh_index()
    assert ids is not None and rank is not None
    world = len(ids)
    weight = lm_head.weight
    vocab, width = weight.shape
    shard = vocab // world
    valid = logits_processor.org_vocab_size
    fp32 = logits_processor.head_dtype == torch.float32
    op = build_head_op(world, vocab, width, valid, fp32, False)
    lm_head.vocab_greedy_op = build_head_op(world, vocab, width, valid, fp32, True)
    piece = weight.data[rank * shard : (rank + 1) * shard].clone()
    synchronize_tensors(piece)
    lm_head.weight = torch.nn.Parameter(piece, requires_grad=False)
    lm_head.vocab_parallel_op = op
    lm_head.vocab_parallel_vocab = vocab
    logger.info(
        "Vocab-parallel LM head: mesh=%s rank %d holds vocab rows [%d, %d) of %d",
        ids,
        rank,
        rank * shard,
        (rank + 1) * shard,
        vocab,
    )
    return True


def is_vocab_parallel(lm_head: torch.nn.Module | None) -> bool:
    return getattr(lm_head, "vocab_parallel_op", None) is not None


def logits(lm_head: torch.nn.Module, hidden: torch.Tensor) -> torch.Tensor:
    """[T, D] rows of this rank -> [T, V] BF16 logits over the whole vocab."""
    return lm_head.vocab_parallel_op(hidden, lm_head.weight)


@cache
def build_picks_op(
    world: int, vocab: int, width: int, block: int, fp32: bool, pallas_logits: bool
):
    """Torch op for ``make_picks`` over the EP mesh; built at load time, like
    ``build_head_op``."""
    from torch_tpu._internal.pallas import jax_op

    from vllm_torchtpu.distributed.ep_mesh import build_ep_mesh

    mesh = build_ep_mesh()
    if mesh is None:
        raise RuntimeError(
            "The vocab-parallel draft picks need an expert-parallel mesh"
        )
    rows = P(EP_AXIS_NAME, None)
    op = jax_op(
        f"pallas::dsv41_vocab_parallel_picks_w{world}_v{vocab}_d{width}_k{block}_f{int(fp32)}_p{int(pallas_logits)}",
        make_picks(mesh, world, vocab, block, fp32=fp32, pallas_logits=pallas_logits),
        mesh=mesh,
        input_partition_specs=(
            rows,
            rows,
            rows,
            rows,
            P(EP_AXIS_NAME),
            P(EP_AXIS_NAME),
        ),
        output_partition_specs=rows,
    )

    def fake(x, w, w1, w2, anchors, ranks):
        return anchors.new_empty((anchors.shape[0], block), dtype=torch.int32)

    op.register_fake(fake)
    return op
