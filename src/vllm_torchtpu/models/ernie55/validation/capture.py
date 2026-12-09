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
"""Boundary-tensor capture for float64 parity replay (opt-in).

Enabled with ``--additional-config '{"ernie55_capture": {"dir": "/tmp/cap",
"layers": [0, 1, 7], "max_captures": 2}}'``, which also forces eager mode
(``config.py``). The first ``max_captures`` forwards with more than one token
are written, each as ``<dir>/cap_<n>.pt`` on TP rank 0: a ``{name: tensor}``
dict in the served dtype with TP-sharded tensors gathered. Names, per captured
layer ``i``::

    L{i}.in.residual  L{i}.attn.in  L{i}.attn.qr  L{i}.attn.kv  L{i}.attn.o
    L{i}.attn.q       L{i}.attn.out     L{i}.ffn.residual  L{i}.ffn.in  L{i}.ffn.out
    L{i}.out.residual
    DSA:  L{i}.attn.k_pe  L{i}.idx.topk
    MoE:  L{i}.moe.scores  L{i}.moe.topk_ids  L{i}.moe.topk_weights
          L{i}.moe.latent_in  L{i}.moe.routed_latent  L{i}.moe.routed_out
          L{i}.moe.shared_out
    input_ids  positions  final.residual  final.hc_head  final.norm

Rows are the runner's (possibly padded) token rows; ``positions`` tells them
apart. Layer 0's ``in.residual`` is the embedding ``[T, H]``.
"""

from __future__ import annotations

import functools
import os
from typing import Any

import torch
from torch import nn
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    tensor_model_parallel_all_gather,
    tensor_model_parallel_all_reduce,
)

from vllm_torchtpu.logger import init_logger

from ..dsa import Ernie55DSAAttention
from ..moe import Ernie55MoE, split_feature_routing

logger = init_logger(__name__)


class _Recorder:
    def __init__(self, directory: str, layers: set[int], max_captures: int) -> None:
        self.directory = directory
        self.layers = layers
        self.max_captures = max_captures
        self.count = 0
        self.tensors: dict[str, torch.Tensor] | None = None

    def put(self, name: str, tensor: torch.Tensor, shard_dim: int | None = None):
        if self.tensors is None:
            return
        tensor = tensor.detach()
        if shard_dim is not None:
            tensor = tensor_model_parallel_all_gather(tensor.contiguous(), shard_dim)
        self.tensors[name] = tensor.cpu()

    def begin(self, input_ids: torch.Tensor | None, positions: torch.Tensor) -> None:
        self.tensors = None
        if self.count >= self.max_captures:
            return
        if positions.shape[0] <= 1:
            logger.info("ERNIE 5.5 capture: skipping a 1-token forward")
            return
        if input_ids is not None and not bool((input_ids != 0).any()):
            # Dummy and profiling runs feed zero ids.
            logger.info("ERNIE 5.5 capture: skipping an all-zero-ids forward")
            return
        self.tensors = {}
        if input_ids is not None:
            self.put("input_ids", input_ids)
        self.put("positions", positions)

    def finish(self) -> None:
        if self.tensors is None:
            return
        if get_tensor_model_parallel_rank() == 0:
            os.makedirs(self.directory, exist_ok=True)
            path = os.path.join(self.directory, f"cap_{self.count}.pt")
            torch.save(self.tensors, path)
            logger.info(
                "ERNIE 5.5 capture: wrote %d tensors to %s", len(self.tensors), path
            )
        self.count += 1
        self.tensors = None


def install(model: nn.Module, settings: dict[str, Any]) -> None:
    """Register the capture hooks on an ``Ernie5_5_MoeForCausalLM``."""
    unknown = set(settings) - {"dir", "layers", "max_captures"}
    if unknown or "dir" not in settings:
        raise ValueError(
            f"ernie55_capture takes 'dir' (required), 'layers', 'max_captures'; "
            f"got {sorted(settings)}"
        )
    rec = _Recorder(
        settings["dir"],
        set(settings.get("layers", [0, 1, 7])),
        int(settings.get("max_captures", 1)),
    )
    backbone = model.model
    # The compiled-model wrapper calls the backbone's forward directly, so its
    # own hooks never fire: the capture opens at the embedding and layer 0.
    last_ids: list[torch.Tensor] = []
    backbone.embed_tokens.register_forward_pre_hook(
        lambda m, args: last_ids.__setitem__(slice(None), [args[0]])
    )
    backbone.layers[0].register_forward_pre_hook(
        lambda m, args: rec.begin(last_ids.pop() if last_ids else None, args[1])
    )
    backbone.norm.register_forward_pre_hook(
        lambda m, args: rec.put("final.hc_head", args[0])
    )
    last = len(backbone.layers) - 1
    for i, layer in enumerate(backbone.layers):
        _hook_layer(rec, layer, i, captured=i in rec.layers, last=i == last)

    def final_norm(m, args, out):
        rec.put("final.norm", out)
        # The last eager point of a forward: the runner computes logits in a
        # compiled helper, even under enforce_eager.
        rec.finish()

    backbone.norm.register_forward_hook(final_norm)
    logger.info(
        "ERNIE 5.5 capture: hooks installed (dir=%s, layers=%s, max_captures=%d)",
        rec.directory,
        sorted(rec.layers),
        rec.max_captures,
    )


def _hook_layer(
    rec: _Recorder, layer: nn.Module, i: int, *, captured: bool, last: bool
) -> None:
    p = f"L{i}"

    def post(x, residual, post_mix, res_mix):
        return layer.mhc_ops.post(x, residual, post_mix, res_mix)

    def layer_out(m, args, out):
        x, residual, post_mix, res_mix = out
        if rec.tensors is None:
            return
        streams = post(x, residual, post_mix, res_mix)
        if captured:
            rec.put(f"{p}.ffn.residual", residual)
            rec.put(f"{p}.ffn.out", x)
            rec.put(f"{p}.out.residual", streams)
        if last:
            rec.put("final.residual", streams)

    layer.register_forward_hook(layer_out)
    if not captured:
        return

    def layer_in(m, args):
        x, _, post_mix, res_mix, residual = args
        if rec.tensors is None:
            return
        if residual is None:
            rec.put(f"{p}.in.residual", x[:, 0])
        else:
            rec.put(f"{p}.in.residual", post(x, residual, post_mix, res_mix))

    def put_out(name, shard_dim=None):
        return lambda m, args, out: rec.put(
            name, out[0] if isinstance(out, tuple) else out, shard_dim
        )

    layer.register_forward_pre_hook(layer_in)
    attn, ffn = layer.attn, layer.ffn
    attn.register_forward_pre_hook(lambda m, args: rec.put(f"{p}.attn.in", args[1]))
    attn.register_forward_hook(put_out(f"{p}.attn.out"))
    ffn.register_forward_pre_hook(lambda m, args: rec.put(f"{p}.ffn.in", args[0]))
    attn.vha.register_forward_pre_hook(
        lambda m, args: rec.put(f"{p}.attn.o", args[0], 1)
    )
    if isinstance(attn, Ernie55DSAAttention):
        _hook_dsa(rec, attn, p)
    else:
        attn.q_norm.register_forward_hook(put_out(f"{p}.attn.qr"))
        attn.kv_norm.register_forward_hook(put_out(f"{p}.attn.kv"))
        _wrap_hca_q(rec, attn, p)
    if isinstance(ffn, Ernie55MoE):
        _hook_moe(rec, ffn, p)


def _wrap_hca_q(rec: _Recorder, attn: nn.Module, p: str) -> None:
    """Record the HCA query after its per-head norm and RoPE (a method, not a
    module, so the instance attribute is wrapped)."""
    qnorm_rope = attn.qnorm_rope

    @functools.wraps(qnorm_rope)
    def _qnorm_rope(q: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        out = qnorm_rope(q, positions)
        rec.put(f"{p}.attn.q", out, 1)
        return out

    attn.qnorm_rope = _qnorm_rope


def _hook_dsa(rec: _Recorder, attn: Ernie55DSAAttention, p: str) -> None:
    q_nope: list[torch.Tensor] = []

    def q_b(m, args, out):
        if rec.tensors is None:
            return
        q = out[0].view(-1, attn.num_local_heads, attn.qk_head_dim)
        q_nope[:] = [q[..., : attn.qk_nope_head_dim]]

    def rope(m, args, out):
        if rec.tensors is None:
            return
        q_pe, k_pe = out
        rec.put(f"{p}.attn.k_pe", k_pe.reshape(-1, attn.qk_rope_head_dim))
        if q_nope:
            q_pe = q_pe.reshape(-1, attn.num_local_heads, attn.qk_rope_head_dim)
            rec.put(f"{p}.attn.q", torch.cat([q_nope[0], q_pe], dim=-1), 1)

    def indexer(m, args, rows):
        if rec.tensors is None:
            return
        positions = args[2].to(torch.int32)[:, None]
        num_older = torch.clamp(positions + 1 - attn.indexer.window, 0, m.topk)
        cols = torch.arange(m.topk, device=rows.device)[None, :]
        rec.put(f"{p}.idx.topk", torch.where(cols < num_older, rows[:, : m.topk], -1))

    attn.q_a_layernorm.register_forward_hook(
        lambda m, args, out: rec.put(f"{p}.attn.qr", out)
    )
    attn.kv_a_layernorm.register_forward_hook(
        lambda m, args, out: rec.put(f"{p}.attn.kv", out)
    )
    attn.q_b_proj.register_forward_hook(q_b)
    attn.rotary_emb.register_forward_hook(rope)
    attn.indexer.register_forward_hook(indexer)


def _hook_moe(rec: _Recorder, moe: Ernie55MoE, p: str) -> None:
    def gate(m, args, out):
        if rec.tensors is None:
            return
        logits = out[0].float()
        l0, l1 = logits.split(moe.num_experts, dim=-1)
        scores = torch.sigmoid(l0) + torch.sigmoid(l1)
        weights, ids = split_feature_routing(
            args[0],
            scores,
            moe.top_k,
            moe.renormalize,
            bias=moe.e_score_correction_bias,
            scale=moe.gate.routed_scaling_factor_param,
        )
        rec.put(f"{p}.moe.scores", scores)
        rec.put(f"{p}.moe.topk_ids", ids)
        rec.put(f"{p}.moe.topk_weights", weights)

    def shared(m, args, out):
        if rec.tensors is not None:
            # vLLM's all-reduce is in place: reduce a copy, or the runner's own
            # reduction of this partial output would count it tp_size times.
            reduced = tensor_model_parallel_all_reduce(out.clone())
            rec.put(f"{p}.moe.shared_out", reduced)

    moe.gate.register_forward_hook(gate)
    moe.fc1_latent_proj.register_forward_hook(
        lambda m, args, out: rec.put(f"{p}.moe.latent_in", out[0])
    )
    moe.latent_norm.register_forward_pre_hook(
        lambda m, args: rec.put(f"{p}.moe.routed_latent", args[0])
    )
    moe.fc2_latent_proj.register_forward_hook(
        lambda m, args, out: rec.put(f"{p}.moe.routed_out", out[0])
    )
    moe.shared_experts.register_forward_hook(shared)
