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
"""Trace-stable sequence-parallel forwards for Qwen3.5 MoE.

vLLM's Qwen3.5 decoder layer and model inherit these forwards from the
Qwen3Next classes, so the patch replaces them there.

Copies of the upstream vLLM forwards with three changes, so torch.compile
serves every bucket under TPU_MOE_SEQUENCE_PARALLEL=1:
- torch._check(num_tokens % tp == 0) states that buckets divide by TP.
- narrow(0, 0, num_tokens) replaces [:num_tokens] after each all-gather to
  preserve exact symbolic output dimensions across TorchDynamo traces.
- The pad before the reduce-scatter is eliminated, removing redundant padding
  computations across layers.
- Buckets below TPU_MOE_SEQUENCE_PARALLEL_MIN_TOKENS keep every token on every
  rank (`shards_tokens`).
"""

from itertools import islice

import torch
from vllm.distributed import (
    get_pp_group,
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_gather,
    tensor_model_parallel_all_reduce,
    tensor_model_parallel_reduce_scatter,
)
from vllm.model_executor.models import qwen3_next
from vllm.sequence import IntermediateTensors

import vllm_torchtpu.envs as envs
from vllm_torchtpu.compilation import shape_variants
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

UPSTREAM_DECODER_LAYER_FORWARD = qwen3_next.Qwen3NextDecoderLayer.forward
UPSTREAM_MODEL_FORWARD = qwen3_next.Qwen3NextModel.forward


def _check_tokens_divide_by_tp(num_tokens: int) -> None:
    tp_size = get_tensor_model_parallel_world_size()
    if tp_size > 1:
        torch._check(num_tokens % tp_size == 0)


def shards_tokens(num_tokens: int | torch.SymInt) -> bool:
    """Whether a sequence-parallel model shards this bucket's tokens over TP.

    Below TPU_MOE_SEQUENCE_PARALLEL_MIN_TOKENS every rank keeps every token:
    a layer then costs one attention all-reduce plus the routing MoE's output
    all-gather, where sharded tokens cost the input, token and top-k
    all-gathers plus the attention reduce-scatter. A trace that cannot branch
    on the token count (`can_branch_on_token_count`) shards every bucket.
    """
    min_tokens = envs.TPU_MOE_SEQUENCE_PARALLEL_MIN_TOKENS
    return not (
        min_tokens
        and shape_variants.can_branch_on_token_count()
        and num_tokens < min_tokens
    )


def _tail_runner(layer, hidden_states: torch.Tensor, num_tokens):
    """The MoE runner that runs this replicated-token bucket's post-attention
    tail in the attention all-reduce (VllmMoERunner.
    forward_post_attention_tail), or None."""
    if not layer.use_attn_reduce_scatter_for_moe or shards_tokens(num_tokens):
        return None
    # Deferred like fp8's: routing_moe imports torch.tpu's Pallas bridge.
    from vllm_torchtpu.layers.adapter import routing_moe

    runner = getattr(layer.mlp, "experts", None)
    with routing_moe.replicated_tokens():
        if getattr(runner, "post_attention_tail_in_op", lambda _: False)(hidden_states):
            return runner
    return None


def fuses_next_input_norm(layer, hidden_states: torch.Tensor, num_tokens) -> bool:
    """Whether the layer's MoE output gather also runs the next layer's input
    norm in this bucket (the model forward then hands that norm to this
    layer and skips it in the next: `next_input_layernorm`)."""
    runner = _tail_runner(layer, hidden_states, num_tokens)
    if runner is None:
        return False
    from vllm_torchtpu.layers.adapter import routing_moe

    with routing_moe.replicated_tokens():
        return runner.post_attention_tail_takes_next_norm(hidden_states)


# Fewest gathered bytes that go as packed FP8 rows (`_gathers_packed_input`):
# the tpu7x serve config's --xla_tpu_sparse_core_all_gather_offload_min_size_in_bytes,
# so the packed gather stays on the SparseCore, where it was measured.
PACKED_GATHER_MIN_BYTES = 4 * 1024 * 1024


def _gathers_packed_input(layer, hidden_states: torch.Tensor, num_tokens) -> bool:
    """Whether this sharded bucket all-gathers the token mixer's input as
    `linear_common.PACKED_BLOCK_FP8` rows: its input projections are blockwise
    FP8 linears that quantize their input per row, which is then done once
    per rank before the gather instead of after it."""
    # Deferred like routing_moe's: these import torch.tpu's Pallas bridge.
    from vllm_torchtpu.layers.adapter.linear_common import PACKED_LHS_SCALE_COLS
    from vllm_torchtpu.layers.adapter.quantization.fp8 import VllmFp8LinearMethodTPU

    row_bytes = hidden_states.shape[-1] + PACKED_LHS_SCALE_COLS
    if hidden_states.dtype != torch.bfloat16 or not (
        shape_variants.can_branch_on_token_count()
        and num_tokens * row_bytes >= PACKED_GATHER_MIN_BYTES
    ):
        return False
    if layer.layer_type == "linear_attention":
        return getattr(layer.linear_attn, "takes_packed_block_fp8_input", bool)()
    qkv_proj = layer.self_attn.qkv_proj
    method = qkv_proj.quant_method
    return isinstance(method, VllmFp8LinearMethodTPU) and method.takes_packed_block_fp8(
        qkv_proj
    )


def patched_decoder_layer_forward(
    self,
    hidden_states: torch.Tensor,
    residual: torch.Tensor | None,
    positions: torch.Tensor,
    next_input_layernorm: torch.nn.Module | None = None,
    input_normed: bool = False,
    **kwargs: object,
):
    """With `next_input_layernorm` (a bucket `fuses_next_input_norm` admits)
    the layer returns the next layer's input, its normalized rows and the
    residual, and that layer runs with `input_normed`."""
    full_num_tokens = positions.shape[-1]
    replicated = self.use_attn_reduce_scatter_for_moe and not shards_tokens(
        full_num_tokens
    )
    sharded = self.use_attn_reduce_scatter_for_moe and not replicated

    if input_normed:
        pass  # the previous layer's MoE output gather ran this norm
    elif residual is None:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
    else:
        hidden_states, residual = self.input_layernorm(hidden_states, residual)

    if sharded and _gathers_packed_input(self, hidden_states, full_num_tokens):
        # Deferred like routing_moe's: it imports torch.tpu's Pallas bridge.
        from vllm_torchtpu.layers.adapter import dense_sequence_parallel

        hidden_states = dense_sequence_parallel.all_gather_packed_block_fp8(
            hidden_states, full_num_tokens
        )
    elif sharded:
        hidden_states = tensor_model_parallel_all_gather(hidden_states, 0)
        hidden_states = hidden_states.narrow(0, 0, full_num_tokens)

    if self.layer_type == "linear_attention":
        hidden_states = self.linear_attn(hidden_states=hidden_states)
    elif self.layer_type == "full_attention":
        hidden_states = self.self_attn(
            hidden_states=hidden_states,
            positions=positions,
        )
    else:
        raise ValueError("Invalid layer_type")

    if self.layer_scale:
        if len(hidden_states.shape) == 2:
            hidden_states = hidden_states * (
                self.attn_layer_scale.to(hidden_states.dtype)[0] + 1
            )
        else:
            hidden_states = hidden_states * (
                self.attn_layer_scale.to(hidden_states.dtype) + 1
            )

    tail = _tail_runner(self, hidden_states, full_num_tokens)
    if next_input_layernorm is not None and tail is None:
        raise RuntimeError("the next layer's input norm needs the post-attention tail")

    if sharded:
        _check_tokens_divide_by_tp(full_num_tokens)
        hidden_states = tensor_model_parallel_reduce_scatter(hidden_states, 0)
    elif replicated and tail is None:
        hidden_states = tensor_model_parallel_all_reduce(hidden_states)

    # Fully Connected
    if tail is not None:
        from vllm_torchtpu.layers.adapter import routing_moe

        with routing_moe.replicated_tokens():
            hidden_states, residual = tail.forward_post_attention_tail(
                hidden_states,
                residual,
                self.post_attention_layernorm.weight,
                None if next_input_layernorm is None else next_input_layernorm.weight,
            )
        # The next layer's input: no layer scale between (arm_post_attention_tails).
        if next_input_layernorm is not None:
            return hidden_states, residual
    else:
        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        if sharded:
            hidden_states = self.mlp(
                hidden_states,
                already_sequence_parallel=True,
            )
        elif replicated:
            # Deferred like fp8's: routing_moe imports torch.tpu's Pallas bridge.
            from vllm_torchtpu.layers.adapter import routing_moe

            with routing_moe.replicated_tokens():
                hidden_states = self.mlp(hidden_states, already_sequence_parallel=True)
        else:
            hidden_states = self.mlp(hidden_states)

    if self.layer_scale:
        if len(hidden_states.shape) == 2:
            hidden_states = hidden_states * (
                self.ffn_layer_scale.to(hidden_states.dtype)[0] + 1
            )
        else:
            if len(hidden_states.shape) != len(self.ffn_layer_scale.shape):
                raise RuntimeError(
                    f"shape must be the same {len(hidden_states.shape)}, "
                    f"{len(self.ffn_layer_scale.shape)}"
                )
            hidden_states = hidden_states * (
                self.ffn_layer_scale.to(hidden_states.dtype) + 1
            )

    return hidden_states, residual


def all_gather_sharded_stream(
    hidden_states: torch.Tensor,
    aux_hidden_states: list[torch.Tensor],
    num_tokens: int,
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """All-gather a TP-sharded output and its sharded aux captures together."""
    if not aux_hidden_states:
        hidden_states = tensor_model_parallel_all_gather(hidden_states, 0)
        return hidden_states.narrow(0, 0, num_tokens), []
    hidden_size = hidden_states.shape[-1]
    stacked = torch.cat([hidden_states, *aux_hidden_states], dim=-1)
    stacked = tensor_model_parallel_all_gather(stacked, 0)
    hidden_states, *aux = stacked.narrow(0, 0, num_tokens).split(hidden_size, dim=-1)
    return hidden_states, list(aux)


def patched_model_forward(
    self,
    input_ids: torch.Tensor | None,
    positions: torch.Tensor,
    intermediate_tensors: IntermediateTensors | None = None,
    inputs_embeds: torch.Tensor | None = None,
) -> torch.Tensor | IntermediateTensors | tuple[torch.Tensor, list[torch.Tensor]]:
    if get_pp_group().is_first_rank:
        if inputs_embeds is not None:
            hidden_states = inputs_embeds
        else:
            hidden_states = self.embed_input_ids(input_ids)
        residual = None
    else:
        if intermediate_tensors is None:
            raise RuntimeError(
                "intermediate_tensors must not be None when "
                "pipeline parallelism is active"
            )
        hidden_states = intermediate_tensors["hidden_states"]
        residual = intermediate_tensors["residual"]

    assert isinstance(hidden_states, torch.Tensor)
    full_num_tokens = positions.shape[-1]
    sharded = self.use_sequence_parallel and shards_tokens(full_num_tokens)
    if sharded:
        _check_tokens_divide_by_tp(full_num_tokens)
        hidden_states = qwen3_next.sequence_parallel_chunk(hidden_states)
    elif self.use_sequence_parallel:
        # Sized by the positions' token count, as the sharded trace's layers
        # are after their all-gather: both traces then lift the same symbolic
        # inputs, so shape_variants can hand buckets between them.
        hidden_states = hidden_states.narrow(0, 0, full_num_tokens)

    aux_hidden_states = self._maybe_add_hidden_state([], 0, hidden_states, residual)
    layers = list(islice(self.layers, self.start_layer, self.end_layer))
    # A layer whose MoE output gather runs the next input norm hands the next
    # layer (or the final norm) normalized rows; captured hidden states and
    # intermediate tensors need the MoE output itself.
    can_fuse = not self.aux_hidden_state_layers and get_pp_group().is_last_rank
    normed = False
    for i, layer in enumerate(layers):
        nxt = layers[i + 1].input_layernorm if i + 1 < len(layers) else self.norm
        fuse = can_fuse and fuses_next_input_norm(layer, hidden_states, full_num_tokens)
        hidden_states, residual = layer(
            positions=positions,
            hidden_states=hidden_states,
            residual=residual,
            next_input_layernorm=nxt if fuse else None,
            input_normed=normed,
        )
        normed = fuse
        self._maybe_add_hidden_state(
            aux_hidden_states, self.start_layer + i + 1, hidden_states, residual
        )

    if not get_pp_group().is_last_rank:
        assert isinstance(residual, torch.Tensor)
        return IntermediateTensors(
            {"hidden_states": hidden_states, "residual": residual}
        )
    if not normed:
        hidden_states, _ = self.norm(hidden_states, residual)
    if sharded:
        hidden_states, aux_hidden_states = all_gather_sharded_stream(
            hidden_states, aux_hidden_states, full_num_tokens
        )
    if aux_hidden_states:
        return hidden_states, aux_hidden_states
    return hidden_states


def maybe_patch_qwen3_next(*args: object, **kwargs: object) -> None:
    """Install trace-stable forwards when TPU_MOE_SEQUENCE_PARALLEL=1."""
    if not envs.TPU_MOE_SEQUENCE_PARALLEL:
        return None
    qwen3_next.Qwen3NextDecoderLayer.forward = patched_decoder_layer_forward
    qwen3_next.Qwen3NextModel.forward = patched_model_forward
    logger.info(
        "Applied TPU patch: Qwen3.5 MoE trace-stable sequence-parallel forward."
    )
    return None
