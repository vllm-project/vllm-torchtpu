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
"""Hy4-Flash's DFly draft model on TPU.

DFly drafts `K = dfly_block_size - 1` tokens per request in one forward of
`K + 1` queries: the bonus token the target sampled last, then `K` mask
tokens. Slot 0's embedding is fused with the target's final hidden state at
the bonus (`DFlyFusion`). The decoder layers follow, with the plain pre-norm
residual: Hy4-Flash's MLA with a learnable sink and a post-projection norm,
then a dense SwiGLU. Draft layer `i` keeps no cache and no IndexPool: it
writes its block's latent KV into the cache of the target's sparse layer
`dfly_target_kv_layers[i]` and attends to the groups the target's IndexPool
selected for the last accepted token plus its own block, both handed over by
the proposer (`dfly_proposer.py`).

`HYV4FlashDFlyForCausalLM.draft_tokens` then reads the drafts one at a time:
draft `k` is the greedy token of the target's LM head at slot `k + 1`'s
hidden state, corrected with the embedding of the token before it (the
bonus, then draft `k - 1`; `DFlyHiddenCorrection`). Each rank takes the
argmax of its vocabulary shard and only those are gathered
(`LogitsProcessor.get_top_tokens`), not the logits. With
`Settings.dfly_int8_head`, those passes read an int8 copy of the lm_head shard
instead (`kernels/int8_top_tokens.py`): half the bytes of a pass that was
HBM-bound when measured on a v6e.

The weights are the checkpoint's `model.dfly_layers.*`; dense FP8 ones load
dequantized to bf16. The embedding and the LM head are the target's.
"""

from __future__ import annotations

import functools
from collections.abc import Iterable, Iterator
from typing import TYPE_CHECKING, Any, cast

import torch
from safetensors.torch import load_file  # pyrefly: ignore[missing-import]
from torch import nn
from vllm.compilation.decorators import support_torch_compile
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.distributed import tensor_model_parallel_all_gather
from vllm.model_executor.layers.activation import SiluAndMul
from vllm.model_executor.layers.attention.attention import get_attention_context
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.models.utils import maybe_prefix
from vllm.utils.torch_utils import set_default_torch_dtype

from vllm_torchtpu.models.hy_v4_flash import settings
from vllm_torchtpu.models.hy_v4_flash.attention import HyFlashAttention, quant_or_none
from vllm_torchtpu.models.hy_v4_flash.config import HYV4FlashTextConfig
from vllm_torchtpu.models.hy_v4_flash.dfly_config import DFlySettings
from vllm_torchtpu.models.hy_v4_flash.model import (
    FlashGatedMLP,
    _fp8_config,
    _text_config,
    dequantize_block_fp8,
)
from vllm_torchtpu.models.hy_v4_flash.ops.top_tokens import int8_top_tokens_op
from vllm_torchtpu.models.hy_v4_flash.tree import copy_tree_pages

if TYPE_CHECKING:
    from vllm_torchtpu.models.hy_v4_flash.model import HYV4FlashForCausalLM

CHECKPOINT_PREFIX = "model.dfly_layers."
# The checkpoint's confidence head scores drafts for adaptive verification,
# which this port does not run.
_UNUSED_PREFIXES = (f"{CHECKPOINT_PREFIX}confidence_head.",)
# (stacked parameter, checkpoint projection, shard): the SwiGLU MLPs' and the
# hidden correction's gate and up projections.
_STACKED = ((".gate_up_proj.", ".gate_proj.", 0), (".gate_up_proj.", ".up_proj.", 1))
_unquantized = functools.partial(quant_or_none, None, frozenset())


class DFlyFusion(nn.Module):
    """Mixes the target's final hidden state into the bonus token's
    embedding: `anchor + gate * eh_proj([enorm(anchor), hnorm(hidden)])`."""

    def __init__(self, config: HYV4FlashTextConfig, prefix: str) -> None:
        super().__init__()
        d = config.hidden_size
        self.enorm = RMSNorm(d, config.rms_norm_eps)
        self.hnorm = RMSNorm(d, config.rms_norm_eps)
        self.eh_proj = ReplicatedLinear(
            2 * d, d, bias=False, prefix=f"{prefix}.eh_proj"
        )
        self.gate = nn.Parameter(torch.empty(d), requires_grad=False)

    def forward(
        self, anchors: torch.Tensor, target_hidden: torch.Tensor
    ) -> torch.Tensor:
        mixed = torch.cat((self.enorm(anchors), self.hnorm(target_hidden)), -1)
        return anchors + self.gate * self.eh_proj(mixed)[0]


class DFlyHiddenCorrection(nn.Module):
    """`hidden + down(silu(gate(c)) * up(c))` with `c` the normalized hidden
    state and previous token's embedding, side by side."""

    def __init__(self, config: HYV4FlashTextConfig, width: int, prefix: str) -> None:
        super().__init__()
        d = config.hidden_size
        self.hidden_norm = RMSNorm(d, config.rms_norm_eps)
        self.embed_norm = RMSNorm(d, config.rms_norm_eps)
        self.gate_up_proj = MergedColumnParallelLinear(
            2 * d, [width, width], bias=False, prefix=f"{prefix}.gate_up_proj"
        )
        self.down_proj = RowParallelLinear(
            width, d, bias=False, prefix=f"{prefix}.down_proj"
        )
        self.act = SiluAndMul()

    def forward(
        self, hidden: torch.Tensor, previous_embed: torch.Tensor
    ) -> torch.Tensor:
        mixed = torch.cat(
            (self.hidden_norm(hidden), self.embed_norm(previous_embed)), -1
        )
        return hidden + self.down_proj(self.act(self.gate_up_proj(mixed)[0]))[0]


class DFlyDecoderLayer(nn.Module):
    def __init__(
        self,
        vllm_config: VllmConfig,
        config: HYV4FlashTextConfig,
        target_layer: int,
        settings: DFlySettings,
        prefix: str,
    ) -> None:
        super().__init__()
        d, eps = config.hidden_size, config.rms_norm_eps
        self.hidden_size = d
        self.hidden_act = config.hidden_act
        self.prefix = prefix
        self.normalize = settings.post_proj_norm
        self.input_layernorm = RMSNorm(d, eps)
        self.post_attention_layernorm = RMSNorm(d, eps)
        # The target layer's head count, RoPE and window, without its IndexPool.
        self.self_attn = HyFlashAttention(
            vllm_config,
            config,
            target_layer,
            _unquantized,
            f"{prefix}.self_attn",
            indexer=False,
            draft=True,
        )
        self.mlp: FlashGatedMLP | None = None

    def build_mlp(self, width: int) -> None:
        self.mlp = FlashGatedMLP(
            self.hidden_size,
            width,
            self.hidden_act,
            quant_config=None,
            prefix=f"{self.prefix}.mlp",
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden: torch.Tensor,
        residual: torch.Tensor | None,
        words: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            residual = hidden
            hidden = self.input_layernorm(hidden)
        else:
            hidden, residual = self.input_layernorm(hidden, residual)
        hidden = self.self_attn(positions, hidden, self.normalize, words)
        hidden, residual = self.post_attention_layernorm(hidden, residual)
        assert self.mlp is not None, "the DFly FFN width is set at load"
        return self.mlp(hidden), residual


@support_torch_compile(
    dynamic_arg_dims={
        "inputs_embeds": 0,
        "positions": 0,
        "target_hidden": 0,
        "words": 1,
    }
)
class HYV4FlashDFlyModel(nn.Module):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config = _text_config(vllm_config)
        settings = DFlySettings.from_config(vllm_config.model_config.hf_config)
        self.config = config
        self.settings = settings
        # Queries per request in a draft forward: the trained block, or the
        # proposer's longer one (`num_speculative_tokens + 1`).
        self.block_size = settings.block_size
        self.layers = nn.ModuleList(
            DFlyDecoderLayer(
                vllm_config, config, target, settings, f"{prefix}.layers.{i}"
            )
            for i, target in enumerate(settings.kv_layers)
        )
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.mtp_fusion = DFlyFusion(config, f"{prefix}.mtp_fusion")
        self.hidden_correction = DFlyHiddenCorrection(
            config, settings.hidden_correction_width, f"{prefix}.hidden_correction"
        )
        # The target backbone's `tree_pages`, with `Settings.dfly_tree`.
        self.tree_pages: torch.Tensor | None = None
        width = settings.ffn_width
        if width is None and vllm_config.load_config.load_format == "dummy":
            # Random weights come with no tensors to read the width from.
            width = config.intermediate_size
        self.ffn_width: int | None = None
        if width is not None:
            self.build_mlps(width)

    def build_mlps(self, width: int) -> None:
        """Build every layer's FFN `width` wide, once."""
        if self.ffn_width is not None:
            if width != self.ffn_width:
                raise ValueError(f"DFly FFN widths {self.ffn_width} and {width}")
            return
        for layer in self.layers:
            cast(DFlyDecoderLayer, layer).build_mlp(width)
        self.ffn_width = width

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        positions: torch.Tensor,
        target_hidden: torch.Tensor,
        words: torch.Tensor,
    ) -> torch.Tensor:
        """`[N, d]` final hidden states of the blocks.

        Args:
            inputs_embeds: `[N, d]` embeddings of each request's block
                (`[bonus, mask x K]`), then of padding rows.
            positions: `[N]` positions.
            target_hidden: `[N, d]`; row `k * (K + 1)` holds the target's
                final hidden state at request `k`'s bonus. Per token, not per
                request: every size is then the token count's, which is all
                one trace can serve every token bucket with.
            words: `[layers, N, 1, W]` int32 bits of the groups each layer's
                queries attend to.
        """
        if self.tree_pages is not None:
            # A won second-path step's copy back of the shared caches, before
            # the layers read them and the padding rows write the null block
            # (`tree.py`).
            caches: list[torch.Tensor] = []
            for layer in self.layers:
                attn = cast(DFlyDecoderLayer, layer).self_attn
                _, _, kv_cache, _ = get_attention_context(attn.mla_attn.layer_name)
                if isinstance(kv_cache, torch.Tensor):  # not bound yet
                    caches = []
                    break
                caches.extend(kv_cache)
            copy_tree_pages(self.tree_pages[4:6], caches)
            self.tree_pages[4:6].zero_()
        block = self.block_size
        # Also fuses the padding rows' first slots, whose outputs go unread.
        hidden = inputs_embeds.clone()
        hidden[::block] = self.mtp_fusion(
            inputs_embeds[::block], target_hidden[::block]
        )
        residual = None
        for i, layer in enumerate(self.layers):
            hidden, residual = layer(positions, hidden, residual, words[i])
        hidden, _ = self.norm(hidden, residual)
        return hidden


def _int8_top(
    head: Any,
    kernel: Any,
    hidden: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The argmax token, as `get_top_tokens` finds it (each rank's (value,
    index) pair, then the first rank with the largest value), and every
    rank's `[rows, ranks, columns]` int8 `kernel` output, its values (the
    maximum, and the runner-up of a 5-column kernel) less the largest and its
    indices counted in the whole vocabulary. `head` is the target's lm_head,
    whose vocabulary shards the kernel's indices count from."""
    out = kernel(hidden, weight, scale)
    start = head.shard_indices.org_vocab_start_index
    parts = [out[:, :1], out[:, 1:2] + start, out[:, 2:3]]
    if out.shape[1] == 5:
        parts += [out[:, 3:4], out[:, 4:5] + start]
    out = torch.cat(parts, dim=-1)
    width = out.shape[1]
    if head.tp_size > 1:
        out = tensor_model_parallel_all_gather(out, dim=-1)
    out = out.view(hidden.shape[0], head.tp_size, width)
    rank = out[:, :, 0].argmax(dim=-1, keepdim=True)
    tokens = out[:, :, 1].gather(dim=-1, index=rank).squeeze(-1).to(torch.int64)
    top = out[:, :, 0].gather(dim=-1, index=rank).unsqueeze(-1)
    if width == 5:
        return tokens, torch.cat(
            [out[..., :1] - top, out[..., 1:3], out[..., 3:4] - top, out[..., 4:]], -1
        )
    return tokens, torch.cat([out[..., :1] - top, out[..., 1:]], -1)


class HYV4FlashDFlyForCausalLM(nn.Module):
    """The DFly draft on TPU; `bind_target` gives it the target's embedding
    and LM head."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        self.vllm_config = vllm_config
        # Registered under its own names (the target holds `model.layers`).
        self.model = HYV4FlashDFlyModel(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "dfly")
        )
        self._target: HYV4FlashForCausalLM | None = None
        self._int8_head: Any = None
        self._int8_head_sum: Any = None
        self._int8_head_second: Any = None

    def bind_target(self, target: HYV4FlashForCausalLM) -> None:
        # Not a submodule: the target's weights stay out of the draft's.
        object.__setattr__(self, "_target", target)
        if settings.from_config(self.vllm_config).dfly_int8_head:
            self._quantize_head(target)

    def _quantize_head(self, target: HYV4FlashForCausalLM) -> None:
        """An int8 copy of the target's lm_head shard for the greedy drafts,
        as `int8_top_tokens.quantize_rows` makes it."""
        head, processor = target.lm_head, target.logits_processor
        if (
            getattr(head, "bias", None) is not None
            or processor.soft_cap is not None
            or processor.scale <= 0.0
        ):
            raise NotImplementedError(
                "Hy4-Flash: dfly_int8_head needs a bias-free lm_head without a "
                "soft cap and a positive logit scale; set "
                f"{settings.SECTION}.debug.dfly_int8_head to false"
            )
        shard = head.shard_indices
        rows = head.weight.shape[0]
        valid = min(
            rows - shard.num_org_vocab_padding,
            processor.org_vocab_size - shard.org_vocab_start_index,
        )
        w = head.weight.detach().float()
        amax = w.abs().amax(dim=1)
        scale = torch.where(amax > 0, amax / 127.0, torch.ones_like(amax))
        wq = torch.round(w / scale[:, None]).clamp(-127, 127).to(torch.int8)
        del w
        # Buffers, not parameters: graph inputs that no checkpoint loads.
        self.register_buffer("head_int8", wq, persistent=False)
        self.register_buffer("head_scale", scale[None, :], persistent=False)
        self._int8_head = int8_top_tokens_op(valid)
        self._int8_head_sum = int8_top_tokens_op(valid, with_sum=True)
        self._int8_head_second = int8_top_tokens_op(
            valid, with_sum=True, with_second=True
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        assert self._target is not None, "bind_target first"
        return self._target.embed_input_ids(input_ids)

    def compute_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        assert self._target is not None, "bind_target first"
        logits = self._target.compute_logits(hidden)
        assert logits is not None
        return logits

    def top_tokens(self, hidden: torch.Tensor) -> torch.Tensor:
        """The argmax of `compute_logits(hidden)`, from each rank's best
        token of its vocabulary shard."""
        target = self._target
        assert target is not None, "bind_target first"
        if self._int8_head is None:
            return target.logits_processor.get_top_tokens(target.lm_head, hidden)
        kernel = self._int8_head
        return _int8_top(
            target.lm_head, kernel, hidden, self.head_int8, self.head_scale
        )[0]

    def top_tokens_and_probs(
        self, hidden: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """`top_tokens` and each token's softmax probability, both from the
        int8 head."""
        assert self._int8_head_sum is not None, "needs Settings.dfly_int8_head"
        head = cast(Any, self._target).lm_head
        kernel = self._int8_head_sum
        tokens, best = _int8_top(head, kernel, hidden, self.head_int8, self.head_scale)
        # Each rank's denominator, rescaled to the best rank's logit: the
        # best token's exp is 1 of the sum.
        return tokens, 1.0 / (best[..., 2] * torch.exp(best[..., 0])).sum(dim=-1)

    def top2_tokens_and_probs(
        self, hidden: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """`top_tokens_and_probs`, then the runner-up token and its softmax
        probability, all from the int8 head: the runner-up is the best of the
        other ranks' maxima and the best rank's own runner-up."""
        assert self._int8_head_second is not None, "needs Settings.dfly_int8_head"
        head = cast(Any, self._target).lm_head
        kernel = self._int8_head_second
        tokens, best = _int8_top(head, kernel, hidden, self.head_int8, self.head_scale)
        denominator = (best[..., 2] * torch.exp(best[..., 0])).sum(dim=-1)
        # The best rank's maximum (0 after `_int8_top`) gives way to its own
        # runner-up; every other rank offers its maximum.
        is_best = best[..., 0] == best[..., 0].amax(dim=-1, keepdim=True)
        first = is_best.int().argmax(dim=-1, keepdim=True)
        own = torch.zeros_like(is_best).scatter(-1, first, True)
        value = torch.where(own, best[..., 3], best[..., 0])
        index = torch.where(own, best[..., 4], best[..., 1])
        second = value.argmax(dim=-1, keepdim=True)
        tokens2 = index.gather(-1, second).squeeze(-1).to(torch.int64)
        probs2 = torch.exp(value.gather(-1, second).squeeze(-1)) / denominator
        return tokens, 1.0 / denominator, tokens2, probs2

    def draft_best_branch(
        self, hidden: torch.Tensor, bonus: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
        """`draft_tokens_and_probs` and the branch at the depth where the
        chain's runner-up is likeliest to take over, by the drafter's own
        estimate `prod_{i < j} p_i * q_j` (`q_j` the runner-up's
        probability; the first such depth on a tie): `(drafts, probs,
        branch, branch_probs, best)`, the chain's `[R, K]`, the branch's
        `[R, K]` (the runner-up at its depth, then its greedy drafts; zeros
        before), and its depth less one `[R]`.

        The branch runs in the chain's passes as one extra row. A depth that
        loses to an earlier one never wins later, and a new best's first
        token is the chain row's runner-up, so each pass needs only the
        current best's continuation."""
        block = self.model.block_size
        count = block - 1
        rows = bonus.shape[0]
        slots = hidden[: rows * block].unflatten(0, (-1, block))
        column = torch.arange(count, device=bonus.device)
        previous = branch_previous = bonus
        reach = torch.ones(rows, device=bonus.device)
        best_take = torch.full((rows,), -1.0, device=bonus.device)
        best = torch.zeros(rows, dtype=torch.int64, device=bonus.device)
        branch = torch.zeros((rows, count), dtype=bonus.dtype, device=bonus.device)
        branch_probs = torch.zeros((rows, count), device=bonus.device)
        drafts, probs = [], []
        for k in range(1, count + 1):
            inputs = torch.stack([previous, branch_previous], dim=1)
            states = slots[:, k].unsqueeze(1).expand(-1, 2, -1)
            corrected = self.model.hidden_correction(
                states.flatten(0, 1), self.embed_input_ids(inputs.flatten())
            )
            tokens, prob, tokens2, prob2 = (
                x.view(rows, 2) for x in self.top2_tokens_and_probs(corrected)
            )
            take = reach * prob2[:, 0].float()
            new = take > best_take
            # The branch so far goes on, or a new one starts here.
            token = torch.where(new, tokens2[:, 0], tokens[:, 1]).to(branch.dtype)
            chance = torch.where(new, prob2[:, 0], prob[:, 1]).float()
            here, before = column == k - 1, column < k - 1
            branch = torch.where(
                here,
                token.unsqueeze(1),
                torch.where(before & new.unsqueeze(1), 0, branch),
            )
            branch_probs = torch.where(
                here,
                chance.unsqueeze(1),
                torch.where(before & new.unsqueeze(1), 0.0, branch_probs),
            )
            best = torch.where(new, k - 1, best)
            best_take = torch.where(new, take, best_take)
            branch_previous = token.to(bonus.dtype)
            reach = reach * prob[:, 0].float()
            previous = tokens[:, 0]
            drafts.append(previous)
            probs.append(prob[:, 0])
        return (
            torch.stack(drafts, dim=1),
            torch.stack(probs, dim=1),
            branch,
            branch_probs,
            best,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        target_hidden: torch.Tensor,
        words: torch.Tensor,
    ) -> torch.Tensor:
        embeds = self.embed_input_ids(input_ids)
        return self.model(embeds, positions, target_hidden, words)

    def draft_tokens(self, hidden: torch.Tensor, bonus: torch.Tensor) -> torch.Tensor:
        """`[R, K]` greedy drafts from `forward`'s `[N, d]` hidden states and
        the `[R]` bonus tokens, one draft after another."""
        block = self.model.block_size
        slots = hidden[: bonus.shape[0] * block].unflatten(0, (-1, block))
        previous = bonus
        drafts = []
        for k in range(1, block):
            corrected = self.model.hidden_correction(
                slots[:, k], self.embed_input_ids(previous)
            )
            previous = self.top_tokens(corrected)
            drafts.append(previous)
        return torch.stack(drafts, dim=1)

    def draft_tokens_and_probs(
        self, hidden: torch.Tensor, bonus: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """`draft_tokens`' drafts and their softmax probabilities, both
        `[R, K]`."""
        block = self.model.block_size
        slots = hidden[: bonus.shape[0] * block].unflatten(0, (-1, block))
        previous = bonus
        drafts, probs = [], []
        for k in range(1, block):
            corrected = self.model.hidden_correction(
                slots[:, k], self.embed_input_ids(previous)
            )
            previous, prob = self.top_tokens_and_probs(corrected)
            drafts.append(previous)
            probs.append(prob)
        return torch.stack(drafts, dim=1), torch.stack(probs, dim=1)

    @staticmethod
    def is_unused_checkpoint_weight(name: str) -> bool:
        return not name.startswith(CHECKPOINT_PREFIX) or name.startswith(
            _UNUSED_PREFIXES
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loaded: set[str] = set()
        params = dict(self.named_parameters())
        for name, value in self._dequantized(self._draft_weights(weights)):
            target, shard = name, None
            for stacked, projection, index in _STACKED:
                if projection in name:
                    target, shard = name.replace(projection, stacked), index
                    break
            if target not in params:
                # An FFN that `_draft_weights` built since.
                params = dict(self.named_parameters())
            param = params.get(target)
            if param is None:
                raise ValueError(f"Unknown Hy4-Flash DFly weight {name}")
            if shard is None:
                getattr(param, "weight_loader", default_weight_loader)(param, value)
            else:
                cast(Any, param).weight_loader(param, value, shard)
            loaded.add(target)
        missing = set(dict(self.named_parameters())) - loaded
        if missing:
            raise ValueError(f"The checkpoint has no DFly weights {sorted(missing)}")
        return loaded

    def _draft_weights(
        self, weights: Iterable[tuple[str, torch.Tensor]]
    ) -> Iterator[tuple[str, torch.Tensor]]:
        """The DFly tensors, in this module's names; builds the FFNs at the
        width of the first one it meets. A tensor of the
        `Settings.dfly_weights` file loads in place of the checkpoint's of its
        name."""
        path = settings.active().dfly_weights
        replaced = load_file(path) if path else {}
        for name, value in weights:
            if self.is_unused_checkpoint_weight(name):
                continue
            if name in replaced:
                new = replaced.pop(name)
                if new.shape != value.shape or new.dtype != value.dtype:
                    raise ValueError(
                        f"{path}: {name} is {new.dtype} {list(new.shape)}, "
                        f"the checkpoint's {value.dtype} {list(value.shape)}"
                    )
                value = new
            rest = name.removeprefix(CHECKPOINT_PREFIX)
            if rest == "final_norm.weight":
                name = "model.norm.weight"
            elif rest.partition(".")[0].isdigit():
                name = f"model.layers.{rest}"
            else:
                name = f"model.{rest}"
            if ".mlp." in name and name.endswith(".weight"):
                down = ".down_proj." in name
                self._build_mlps(value.shape[1] if down else value.shape[0])
            yield name, value
        if replaced:
            raise ValueError(
                f"{path} has tensors the drafter doesn't load: {sorted(replaced)}"
            )

    def _build_mlps(self, width: int) -> None:
        anchor = self.model.norm.weight
        with (
            torch.device(anchor.device),
            set_default_torch_dtype(anchor.dtype),
            set_current_vllm_config(self.vllm_config),
        ):
            self.model.build_mlps(width)

    def _dequantized(
        self, weights: Iterable[tuple[str, torch.Tensor]]
    ) -> Iterator[tuple[str, torch.Tensor]]:
        """Each block-FP8 weight paired with its `weight_scale_inv` and
        dequantized to bf16; the other tensors as they are."""
        pending: dict[str, dict[str, torch.Tensor]] = {}
        for name, value in weights:
            base, _, leaf = name.rpartition(".")
            fp8 = leaf == "weight" and value.dtype == torch.float8_e4m3fn
            if not (fp8 or leaf == "weight_scale_inv"):
                yield name, value
                continue
            parts = pending.setdefault(base, {})
            parts[leaf] = value
            if len(parts) == 2:
                del pending[base]
                yield (
                    f"{base}.weight",
                    dequantize_block_fp8(
                        parts["weight"], parts["weight_scale_inv"], self._block()
                    ),
                )
        if pending:
            raise ValueError(f"DFly FP8 weights without scales: {sorted(pending)}")

    def _block(self) -> tuple[int, int]:
        quant = _fp8_config(self.vllm_config)
        if quant is None or quant.weight_block_size is None:
            raise NotImplementedError("DFly's FP8 weights need block scales")
        block_out, block_in = quant.weight_block_size
        return block_out, block_in
