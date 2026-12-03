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
"""Plain-torch transcription of the Ergo reference forward pass.

Transcribed by hand from transformers v5.25.0, which the pinned vLLM cannot
install (it requires transformers < 5.23); upstream itself is NOT executed by
these tests. ``L<n>`` comments are line numbers in
``src/transformers/models/ergo/modeling_ergo.py`` at tag v5.25.0, so each
block can be audited against the source:
https://github.com/huggingface/transformers/blob/v5.25.0/src/transformers/models/ergo/modeling_ergo.py

It reads a checkpoint in the released layout and names (the keys of
``Amazon-FMR/Ergo-bf16``), applying the renames and transposes of the ``ergo``
entry of ``conversion_mapping.py`` at the same tag (L174-215 there).

Deliberately unlike the serving model: batched ``[1, tokens]`` tensors, a dense
additive attention mask, one loop iteration per expert, ``F.rms_norm`` and the
reference's own residual-gate formula.
"""

from types import SimpleNamespace

import torch
from torch.nn import functional as F


def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    # ErgoRMSNorm.forward, L51-54.
    output = F.rms_norm(x.float(), weight.shape, weight.float(), eps)
    return output.to(x.dtype)


def _relu2(x: torch.Tensor) -> torch.Tensor:
    # ACT2FN["relu2"] (L282, L295, L325) is activations.ReLUSquaredActivation.
    return torch.square(F.relu(x))


def _linear_fp32_output(
    x: torch.Tensor, weight: torch.Tensor, *, cast_input_to_weight_dtype: bool = False
) -> torch.Tensor:
    # ErgoLinearWithFP32Output.forward, L373-387 (the non-CUDA branch).
    if cast_input_to_weight_dtype:
        x = x.to(weight.dtype)
    weight = weight.to(x.dtype)
    return F.linear(x.float(), weight.float())


def _rotary(config: SimpleNamespace, x: torch.Tensor, position_ids: torch.Tensor):
    # compute_default_rope_parameters, L100-106.
    dim = config.hidden_size // config.num_attention_heads
    inv_freq = 1.0 / (
        config.rope_theta ** (torch.arange(0, dim, 2, dtype=torch.float) / dim)
    )
    # ErgoRotaryEmbedding.forward, L110-118: FP64 angles.
    freqs = position_ids[..., None].double() * inv_freq.to(dtype=torch.double)
    emb = torch.repeat_interleave(freqs, 2, dim=-1)
    return emb.cos().to(dtype=x.dtype), emb.sin().to(dtype=x.dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    # L121-126.
    x1 = x[..., ::2]
    x2 = x[..., 1::2]
    return torch.stack([-x2, x1], dim=-1).flatten(-2)


def _apply_rotary(q, k, cos, sin):
    # apply_rotary_pos_emb, L147-154.
    dtype = q.dtype
    q, k = q.float(), k.float()
    cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
    q_embed = (q * cos) + (_rotate_half(q) * sin)
    k_embed = (k * cos) + (_rotate_half(k) * sin)
    return q_embed.to(dtype=dtype), k_embed.to(dtype=dtype)


def _attention_mask(tokens: int, sliding_window: int | None) -> torch.Tensor:
    """Additive mask ``[1, 1, q, kv]``: causal, and for sliding layers
    ``kv_idx > q_idx - sliding_window`` (masking_utils.py L96-97, v5.25.0)."""
    q_idx = torch.arange(tokens)[:, None]
    kv_idx = torch.arange(tokens)[None, :]
    allowed = kv_idx <= q_idx
    if sliding_window is not None:
        allowed &= kv_idx > q_idx - sliding_window
    mask = torch.zeros(tokens, tokens).masked_fill(~allowed, float("-inf"))
    return mask[None, None]


def _attention(config, ckpt, prefix, layer_idx, hidden_states, position_ids, rope):
    # ErgoAttention.__init__, L201-210.
    head_dim = config.hidden_size // config.num_attention_heads
    num_kv_heads = config.num_key_value_heads
    is_sliding = (layer_idx + 1) % config.global_attention_every_n_layers != 0
    sliding_window = config.local_attention_window if is_sliding else None
    scaling = head_dim**-0.5
    # ErgoAttention.forward, L229-239.
    batch, tokens = hidden_states.shape[:-1]
    qkv = F.linear(hidden_states, ckpt[f"{prefix}.attention.wqkv.weight"])
    qkv = qkv.view(batch, tokens, -1, head_dim)
    q, k, v = qkv.split((config.num_attention_heads, num_kv_heads, num_kv_heads), -2)
    eps = config.rms_norm_eps
    q = _rms_norm(q, ckpt[f"{prefix}.attention.q_norm.weight"], eps).transpose(1, 2)
    k = _rms_norm(k, ckpt[f"{prefix}.attention.k_norm.weight"], eps).transpose(1, 2)
    v = v.transpose(1, 2)
    # L241-243: only sliding layers have position embeddings (L599-602 and
    # configuration_ergo.py convert_rope_params_to_dict).
    if is_sliding:
        q, k = _apply_rotary(q, k, *rope)
    # L245-249.
    if not is_sliding and config.global_attention_scale is not None:
        qk_scale = torch.tensor(config.global_attention_scale**0.5).to(q.dtype)
        q, k = q * qk_scale, k * qk_scale
    # eager_attention_forward, L179-189.
    groups = config.num_attention_heads // num_kv_heads
    k = (
        k[:, :, None]
        .expand(-1, -1, groups, -1, -1)
        .reshape(batch, -1, tokens, head_dim)
    )
    v = (
        v[:, :, None]
        .expand(-1, -1, groups, -1, -1)
        .reshape(batch, -1, tokens, head_dim)
    )
    attn_weights = torch.matmul(q, k.transpose(2, 3)) * scaling
    attn_weights = attn_weights + _attention_mask(tokens, sliding_window)
    attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(q.dtype)
    attn_output = torch.matmul(attn_weights, v).transpose(1, 2).contiguous()
    # L270-271.
    attn_output = attn_output.reshape(batch, tokens, -1)
    return F.linear(attn_output, ckpt[f"{prefix}.attention.wo.weight"])


def _moe(config, ckpt, prefix, hidden_states):
    ff = f"{prefix}.feed_forward"
    eps = config.rms_norm_eps
    orig_shape = hidden_states.shape
    # ErgoTopkRouter.forward, L399-405. gate_kernel is stored [hidden, experts].
    flat = hidden_states.reshape(-1, orig_shape[-1])
    router_logits = _linear_fp32_output(flat, ckpt[f"{ff}.gate_kernel"].t())
    scores = router_logits.sigmoid()
    top_k = config.num_experts_per_tok
    topk_indices = (
        (scores + ckpt[f"{ff}.router_bias"]).topk(top_k, sorted=False).indices
    )
    topk_weights = scores.gather(1, topk_indices)
    topk_weights = (
        topk_weights
        / (topk_weights.sum(dim=-1, keepdim=True) + 1e-20)
        * config.moe_routed_scaling_factor
    )
    topk_weights = topk_weights.to(flat.dtype).float()
    # ErgoExperts.forward, L353-365: one row per route.
    rows = flat.repeat_interleave(top_k, dim=0)
    flat_index = topk_indices.reshape(-1)
    # ErgoExpertProjections.forward, L332-339. up_proj/down_proj are stored
    # [experts, in, out] and used as such (is_transposed=True, L316).
    up_proj, down_proj = ckpt[f"{ff}.up_proj"], ckpt[f"{ff}.down_proj"]
    out = torch.zeros_like(rows)
    for expert_idx in flat_index.unique():
        expert_mask = flat_index == expert_idx
        current = _relu2(rows[expert_mask] @ up_proj[expert_idx])
        out[expert_mask] = current @ down_proj[expert_idx]
    # ErgoExpertNorm.forward, L311-313.
    normalized = F.rms_norm(out.float(), (out.shape[-1],), eps=eps)
    scale = ckpt[f"{ff}.expert_output_norm.scale"]
    out = (normalized * scale[flat_index]).to(out.dtype)
    out = out.view(*topk_indices.shape, orig_shape[-1])
    routed = (out * topk_weights.unsqueeze(-1)).sum(1).to(flat.dtype)
    # ErgoSharedExpert.forward, L298-300. Both weights are stored [in, out].
    shared = F.linear(hidden_states, ckpt[f"{ff}.shared_up_proj"].t())
    shared = F.linear(_relu2(shared), ckpt[f"{ff}.shared_down_proj"].t())
    shared = _rms_norm(shared, ckpt[f"{ff}.shared_expert_output_norm.scale"], eps)
    # ErgoMoE.forward, L425-427.
    return routed.view(*orig_shape) + shared


def _dense_mlp(ckpt, prefix, hidden_states):
    # ErgoMLP.forward, L284-285.
    hidden = F.linear(hidden_states, ckpt[f"{prefix}.feed_forward.up.weight"])
    return F.linear(_relu2(hidden), ckpt[f"{prefix}.feed_forward.down.weight"])


def _residual_gate(weight, hidden_states, residual):
    # ErgoResidualGate.forward, L438-441.
    weight = weight.float()
    branch_gate = weight.sigmoid()
    residual_gate = torch.sqrt(1.0 + branch_gate) * torch.exp(-0.5 * F.softplus(weight))
    return branch_gate * hidden_states + residual_gate * residual


def reference_hidden_states(
    config: SimpleNamespace, ckpt: dict[str, torch.Tensor], input_ids: torch.Tensor
) -> list[torch.Tensor]:
    """The FP32 residual stream ``[tokens, hidden]`` after the embedding and
    after each decoder layer."""
    eps = config.rms_norm_eps
    # ErgoModel.forward, L577-602.
    hidden_states = F.embedding(input_ids[None], ckpt["tok_embeddings.weight"])
    position_ids = torch.arange(input_ids.shape[0])[None]
    rope = _rotary(config, hidden_states, position_ids)
    streams = [hidden_states[0]]
    for layer_idx in range(config.num_hidden_layers):
        prefix = f"layers.{layer_idx}"
        # ErgoDecoderLayer.forward, L464-483.
        branch_dtype = ckpt[f"{prefix}.attention.wo.weight"].dtype
        residual = hidden_states
        hidden_states = _rms_norm(
            hidden_states, ckpt[f"{prefix}.attention_norm.weight"], eps
        ).to(branch_dtype)
        hidden_states = _attention(
            config, ckpt, prefix, layer_idx, hidden_states, position_ids, rope
        )
        hidden_states = _rms_norm(
            hidden_states.float(), ckpt[f"{prefix}.post_attention_norm.weight"], eps
        )
        hidden_states = _residual_gate(
            ckpt[f"{prefix}.post_attention_residual.scale"], hidden_states, residual
        )
        residual = hidden_states
        hidden_states = _rms_norm(
            hidden_states, ckpt[f"{prefix}.ffn_norm.weight"], eps
        ).to(branch_dtype)
        # L448 with configuration_ergo.py mlp_layer_types.
        if layer_idx < config.num_dense_blocks:
            hidden_states = _dense_mlp(ckpt, prefix, hidden_states)
        else:
            hidden_states = _moe(config, ckpt, prefix, hidden_states)
        hidden_states = _rms_norm(
            hidden_states.float(), ckpt[f"{prefix}.post_ffn_norm.weight"], eps
        )
        hidden_states = _residual_gate(
            ckpt[f"{prefix}.post_ffn_residual.scale"], hidden_states, residual
        )
        streams.append(hidden_states[0])
    return streams


def reference_logits(
    config: SimpleNamespace, ckpt: dict[str, torch.Tensor], input_ids: torch.Tensor
) -> torch.Tensor:
    """FP32 logits ``[tokens, vocab]`` of a single unbatched sequence."""
    stream = reference_hidden_states(config, ckpt, input_ids)[-1]
    # ErgoModel.forward L610, then ErgoForCausalLM L616 and L664.
    hidden_states = _rms_norm(stream, ckpt["norm.weight"], config.rms_norm_eps)
    return _linear_fp32_output(
        hidden_states, ckpt["output.weight"], cast_input_to_weight_dtype=True
    )
