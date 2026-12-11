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
"""TPU_MINIMAX_M3_NORM_WEIGHT_HOIST: the Gemma RMSNorms' ``1 + w`` weights in
FP32, computed once after loading instead of in every forward.

`GemmaRMSNorm.forward_native` computes ``self.weight.float() + 1.0`` per
call, and `attention.norm_rope_heads` builds its per-head ``[heads, D]``
FP32 table of the four q/k norms per call. Each is a separate small XLA
fusion per layer in the decode step (0.6-1.0 us each at c48 T=96, ~150 us per
step, j-224a8aae). Both depend only on the weights, so they are computed here
once into non-persistent buffers (the same FP32 values: the same expression
on the same weights) and the forwards read the buffers.

TPU_MINIMAX_M3_NORM_STACK (with the hoist): the hoisted ``[H]`` weights and
the ``[heads, D]`` q/k tables are also stacked, one tensor per (hoist call,
shape, dtype), held in the module global `_STACKS`; each module keeps its row
index and the forwards read ``_STACKS[key][row]``. Dynamo lifts the global as
one graph input, where per-module buffers are one input each (~120 + 60 of
the c16 backbone's 1325, each a per-launch host cost and a device-side
operand). The rows hold the same values as the buffers (bitwise). The same
tensor registered on every module would not help: each module is its own
Dynamo source (exos j-5d871c70 / j-0e1b47c5).
"""

import types

import torch
import vllm_torchtpu.envs as envs
from torch import nn
from vllm import ir
from vllm.model_executor.layers.layernorm import GemmaRMSNorm

from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

_WEIGHT = "_hoisted_weight_f32"
QK_TABLE = "_hoisted_qk_norm_table"
_ROW = "_norm_stack_row"  # (stack key, row) on a module whose buffer is stacked
_STACKS: dict[str, torch.Tensor] = {}


def _stacked(module: nn.Module, name: str) -> torch.Tensor | None:
    """The module's hoisted buffer ``name``: its row of the stack when stacked."""
    rows = module.__dict__.get(_ROW)
    if rows is not None and name in rows:
        key, row = rows[name]
        return _STACKS[key][row]
    return getattr(module, name, None)


def hoisted_weight(norm: nn.Module) -> torch.Tensor | None:
    """The hoisted f32 ``1 + w`` of a Gemma RMSNorm, else None."""
    return _stacked(norm, _WEIGHT)


def qk_table(attn: nn.Module) -> torch.Tensor | None:
    """The hoisted q/k norm table of an attention module, else None."""
    return _stacked(attn, QK_TABLE)


def gemma_weight(norm: GemmaRMSNorm) -> torch.Tensor:
    """``norm.weight.float() + 1.0``, from the hoisted buffer when present."""
    hoisted = hoisted_weight(norm)
    if hoisted is not None:
        return hoisted
    return norm.weight.float() + 1.0


def _forward_hoisted(self, x, residual=None):
    """`GemmaRMSNorm.forward_native` with the hoisted weight."""
    weight = hoisted_weight(self)
    if residual is None:
        return ir.ops.rms_norm(x, weight, self.variance_epsilon)
    return ir.ops.fused_add_rms_norm(x, residual, weight, self.variance_epsilon)


def qk_norm_table(
    norms: tuple[GemmaRMSNorm, GemmaRMSNorm, GemmaRMSNorm, GemmaRMSNorm],
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
) -> torch.Tensor:
    """`attention.norm_rope_heads`' per-head ``1 + w`` table, FP32
    ``[num_heads + 2 * num_kv_heads + 1, head_dim]``."""
    q_norm, k_norm, index_q_norm, index_k_norm = norms
    return (
        torch.cat(
            [
                q_norm.weight.expand(num_heads, head_dim),
                k_norm.weight.expand(num_kv_heads, head_dim),
                index_q_norm.weight.expand(num_kv_heads, head_dim),
                index_k_norm.weight.expand(1, head_dim),
            ]
        ).float()
        + 1.0
    )


@torch.no_grad()
def hoist(root: nn.Module) -> int:
    """Hoist every GemmaRMSNorm weight and every MiniMax M3 attention's q/k
    norm table under `root`; returns the number of norms hoisted."""
    from vllm_torchtpu.models.minimax_m3.attention import MiniMaxM3SparseAttention

    count = 0
    for module in root.modules():
        if isinstance(module, GemmaRMSNorm) and type(module).forward_native is (
            GemmaRMSNorm.forward_native
        ):
            module.register_buffer(
                _WEIGHT, module.weight.detach().float() + 1.0, persistent=False
            )
            module._forward_method = types.MethodType(_forward_hoisted, module)
            count += 1
        elif isinstance(module, MiniMaxM3SparseAttention):
            norms = (module.q_norm, module.k_norm, module.index_q_norm, module.index_k_norm)
            module.register_buffer(
                QK_TABLE,
                qk_norm_table(
                    norms, module.num_heads, module.num_kv_heads, module.head_dim
                ).detach(),
                persistent=False,
            )
    logger.warning(
        "TPU_MINIMAX_M3_NORM_WEIGHT_HOIST=1 on: %d Gemma RMSNorm weights and "
        "the q/k norm tables computed once after loading.",
        count,
    )
    if envs.TPU_MINIMAX_M3_NORM_STACK:
        stack(root)
    return count


@torch.no_grad()
def stack(root: nn.Module) -> int:
    """TPU_MINIMAX_M3_NORM_STACK: stack the hoisted buffers under `root` by
    (name, shape, dtype, device), in module order, into `_STACKS`; returns
    the number of buffers stacked. The buffers stay registered (and are no
    longer read by a forward, so Dynamo does not lift them)."""
    groups: dict[tuple, list[tuple[nn.Module, str]]] = {}
    for module in root.modules():
        for name in (_WEIGHT, QK_TABLE):
            buf = module._buffers.get(name)
            if buf is not None:
                key = (name, tuple(buf.shape), buf.dtype, str(buf.device))
                groups.setdefault(key, []).append((module, name))
    count = 0
    for (name, shape, dtype, device), members in groups.items():
        if len(members) < 2:
            continue
        key = f"{len(_STACKS)}:{name}:{'x'.join(map(str, shape))}:{dtype}"
        _STACKS[key] = torch.stack([m._buffers[n] for m, n in members]).contiguous()
        for row, (module, n) in enumerate(members):
            module.__dict__.setdefault(_ROW, {})[n] = (key, row)
        count += len(members)
        logger.info("TPU_MINIMAX_M3_NORM_STACK: %s = %d x %s %s", key, len(members), list(shape), dtype)
    logger.warning("TPU_MINIMAX_M3_NORM_STACK=1 on: %d hoisted norm buffers in %d stacks.", count, len(_STACKS))
    return count
