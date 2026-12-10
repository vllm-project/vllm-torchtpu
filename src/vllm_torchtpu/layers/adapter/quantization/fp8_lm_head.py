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
"""An LM head method on the e4m3 head kernel (``kernels/fp8_lm_head.py``):
the weight is quantized after loading, in place of the bf16 copy."""

import torch
from torch.nn import Parameter
from torch_tpu._internal import pallas
from vllm.model_executor.layers.vocab_parallel_embedding import (
    UnquantizedEmbeddingMethod,
)

from vllm_torchtpu.kernels import fp8_lm_head as kernel
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.utils import synchronize_tensors

logger = init_logger(__name__)


def _fake(x, weight, scale):
    return torch.empty((x.shape[0], weight.shape[0]), dtype=x.dtype, device=x.device)


# Registered at import: Dynamo cannot trace a registration inside a forward.
_op = pallas.jax_op("pallas::fp8_lm_head", kernel.fp8_lm_head)
_op.register_fake(_fake)


def quantize(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``[vocab, hidden]`` -> (e4m3 ``[vocab, hidden]``, f32 ``[1, vocab]``
    per-row scale): each row's amax maps to e4m3's largest finite value."""
    w = weight.float()
    amax = w.abs().amax(dim=1, keepdim=True)
    scale = torch.clamp(amax / kernel.E4M3_MAX, min=torch.finfo(torch.float32).tiny)
    return (w / scale).to(torch.float8_e4m3fn), scale.view(1, -1)


class Fp8LMHeadMethod(UnquantizedEmbeddingMethod):
    """`UnquantizedEmbeddingMethod` for a ParallelLMHead whose weight becomes
    e4m3 ``[vocab, hidden]`` with an f32 ``weight_scale [1, vocab]`` after
    loading. The head is only ever applied, never looked up."""

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        super().process_weights_after_loading(layer)
        weight = layer.weight
        if weight.dtype == torch.float8_e4m3fn:
            return  # reload paths re-enter this hook
        q, scale = quantize(weight.data)
        layer.weight = Parameter(q, requires_grad=False)
        layer.weight_scale = Parameter(scale, requires_grad=False)
        if q.device.type == "tpu":
            synchronize_tensors([layer.weight, layer.weight_scale])
        logger.info_once(
            "LM head on an e4m3 weight with per-vocabulary-row scales %s.",
            tuple(q.shape),
        )

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if bias is not None:
            raise NotImplementedError("The e4m3 LM head takes no bias.")
        rows = x.reshape(-1, x.shape[-1])
        logits = _op(rows, layer.weight, layer.weight_scale)
        return logits.view(*x.shape[:-1], logits.shape[-1])

    def embedding(self, layer: torch.nn.Module, input_: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("The e4m3 LM head is not an embedding table.")


# Rows per destination block of the fused head + all-to-all are padded to
# this (the bf16 sublane tile, so each block is whole tiles).
A2A_BLOCK_ROWS = 16
# The fused kernel holds every row in VMEM (~38 KB a row at hidden 6144 next
# to ~22 MB of weight tiles): verify chunks of more padded rows keep the head
# and the all-to-all apart.
A2A_MAX_ROWS = 512


def _make_all_to_all_op(mesh):
    import jax
    from jax.sharding import NamedSharding
    from jax.sharding import PartitionSpec as P

    axis = mesh.axis_names[0]
    n = int(mesh.size)
    specs = (P(axis),) * 4
    sharded = jax.shard_map(
        lambda x, w, s, rank: kernel.fp8_lm_head_all_to_all(
            x, w, s, rank.reshape(1), axis=axis, n=n
        ),
        mesh=mesh,
        in_specs=specs,
        out_specs=P(axis),
        check_vma=False,
    )

    def fn(x: jax.Array, w: jax.Array, s: jax.Array, rank: jax.Array) -> jax.Array:
        args = (x, w, s, rank)
        return sharded(
            *(jax.device_put(a, NamedSharding(mesh, p)) for a, p in zip(args, specs))
        )

    # pyrefly: ignore[no-matching-overload]
    op = pallas.jax_op(
        "pallas::fp8_lm_head_all_to_all",
        fn,
        mesh=mesh,
        input_partition_specs=specs,
        output_partition_specs=P(axis),
    )

    def fake(x, w, s, rank):
        bv = min(kernel.BLOCK_V, -(-w.shape[0] // 128) * 128)
        return x.new_empty((n, x.shape[0] // n, -(-w.shape[0] // bv) * bv))

    op.register_fake(fake)
    return op


def head_all_to_all(head: torch.nn.Module, x: torch.Tensor, k: int) -> torch.Tensor:
    """The armed fused op (`arm_all_to_all`) on ``x [tp * kp, hidden]``,
    rows ``[d * kp, d * kp + k)`` of block ``d`` real and the rest padding:
    ``[tp, k, vocab_shard]``, block ``s`` rank ``s``'s logits of this rank's
    rows, as `compute_logits_shard` and an all-to-all of the row blocks give
    them."""
    out = head.fp8_a2a_op(x, head.weight, head.weight_scale, head.fp8_a2a_rank)
    return out[:, :k, : head.weight.shape[0]]


def _a2a_selftest(model, head, tp, device) -> bool:
    """The fused op against `compute_logits_shard` on the real rows and the
    all-to-all, bitwise."""
    from torch.distributed import _functional_collectives as funcol

    n = tp.world_size
    hidden = head.weight.shape[1]
    vocab = head.weight.shape[0]
    gen = torch.Generator().manual_seed(1234 + tp.rank_in_group)
    ok = True
    # Blocks of 14 / 12 rows (one 16-row tile) and 28 (two), as the b96 / b64
    # / b192 verify chunks send.
    for k in (14, 12, 28):
        kp = -(-k // A2A_BLOCK_ROWS) * A2A_BLOCK_ROWS
        x = (torch.randn(n, kp, hidden, generator=gen) * 2).to(torch.bfloat16)
        x = x.to(device)
        got = head_all_to_all(head, x.reshape(n * kp, hidden), k)
        shard = model.compute_logits_shard(x[:, :k].reshape(n * k, hidden))
        if shard.shape[-1] != vocab:
            return False
        ref = funcol.all_to_all_single(
            shard.reshape(n, k, vocab).contiguous(), None, None, tp.device_group
        )
        if isinstance(ref, funcol.AsyncCollectiveTensor):
            ref = funcol.wait_tensor(ref)
        ok = ok and bool(
            torch.equal(got.cpu().view(torch.int16), ref.cpu().view(torch.int16))
        )
    return ok


def arm_all_to_all(model: torch.nn.Module, device: torch.device) -> None:
    """TPU_LM_HEAD_TARGET_FP8_A2A: give the target's e4m3 head the fused LM
    head + all-to-all op over the Pallas all-reduce's mesh. Collective over
    the TP group; raises when it cannot arm or its self-test fails."""
    from vllm.distributed import get_tp_group

    from vllm_torchtpu.distributed import pallas_all_reduce

    head = getattr(model, "lm_head", None)
    tp = get_tp_group()
    armed = pallas_all_reduce.armed_for(tp.ranks)
    if head is None or not isinstance(
        getattr(head, "quant_method", None), Fp8LMHeadMethod
    ):
        raise RuntimeError("TPU_LM_HEAD_TARGET_FP8_A2A needs TPU_LM_HEAD_TARGET_FP8=1")
    if armed is None or armed.mesh is None or not armed.rank_ordered:
        # The blocks go to mesh indices; the verify reads them by TP rank.
        raise RuntimeError(
            "TPU_LM_HEAD_TARGET_FP8_A2A needs the Pallas all-reduce armed in rank order"
        )
    head.fp8_a2a_op = _make_all_to_all_op(armed.mesh)
    head.register_buffer("fp8_a2a_rank", armed.rank, persistent=False)
    ok = [None] * tp.world_size
    torch.distributed.all_gather_object(
        ok, _a2a_selftest(model, head, tp, device), group=tp.cpu_group
    )
    if not all(ok):
        raise RuntimeError(f"fp8_lm_head_all_to_all: self-test failed {ok}")
    logger.info(
        "TPU_LM_HEAD_TARGET_FP8_A2A: split verify head's LM head and all-to-all "
        "fused (fp8_lm_head_all_to_all); self-test passed."
    )
