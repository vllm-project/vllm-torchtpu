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
"""Qwen3.8-Flash runner steps as generic runner hooks (`ModelHooks`).

`RunnerSteps` is mixed into the model adapter (`inputs.Qwen4ExpAdapter`); the
runner is the stock `TPUModelRunner`. The generic runner optimizations the
served reference uses are default-off `SharedFeatures` fields this directory
turns on (`plan.shared_features`); what stays here is model-owned:

- the token padding mask switch (`SkipUnchangedTokenPaddingState`, `on_load`);
- the GDN tail-fold prefill checkpoint units (`on_kv_cache_config`).
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
from vllm.distributed import get_pcp_group
from vllm.utils.torch_utils import PIN_MEMORY
from vllm.v1.kv_cache_interface import MambaSpec

from vllm_torchtpu.gdn_pool_layout import PrefillCheckpointUnits
from vllm_torchtpu.layers.adapter import token_padding
from vllm_torchtpu.layers.adapter.token_padding import TokenPaddingState
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.models.qwen4_exp.experimental import envs
from vllm_torchtpu.runner.model_adapters import ModelHooks

if TYPE_CHECKING:
    from vllm.v1.kv_cache_interface import KVCacheConfig

logger = init_logger(__name__)


@dataclass
class SkipUnchangedTokenPaddingState(TokenPaddingState):
    """`TokenPaddingState` whose `update` skips the H2D for unchanged rows
    (#2651, VLLM_TPU_TOKEN_PADDING_REUSE).

    A state that also tracks the valid-token count (main's MoE skip policy)
    keeps the shared write, which updates both."""

    _last_key: tuple[int, int] | None = None

    def update(self, local_valid_tokens: int, local_padded_tokens: int) -> None:
        """Write this rank's token padding mask."""
        if self.local_valid_tokens is not None:
            super().update(local_valid_tokens, local_padded_tokens)
            return
        key = (local_valid_tokens, local_padded_tokens)
        # The mask only ever changes here, so the same rows as the last write
        # leave it exact: skip the synchronous H2D.
        if self._last_key == key:
            return
        host = torch.zeros(self.local_padding_mask.shape[0], dtype=torch.bool)
        host[local_valid_tokens:local_padded_tokens] = True
        # Synchronous copy since the host tensor is temporary.
        self.local_padding_mask.copy_(host)
        self._last_key = key


class RunnerSteps(ModelHooks):
    """The model's runner steps as `ModelHooks` (mixed into the model
    adapter, `inputs.Qwen4ExpAdapter`): what `TPUModelRunner` does not own for
    this model. The generic runner optimizations the served reference uses
    are `SharedFeatures` fields this directory turns on
    (`plan.shared_features`)."""

    runner: Any

    def _init_runner_steps(self) -> None:
        """Runner-step state; none yet beyond what the hooks set on the
        runner."""

    # --- ModelHooks -----------------------------------------------------------

    def on_load(self, runner) -> None:
        # #2651: the padding mask skips its upload when its rows are unchanged
        # (same mask tensor, so whatever captured it still reads it).
        state = runner._token_padding_state
        if state is not None and envs.VLLM_TPU_TOKEN_PADDING_REUSE:
            runner._token_padding_state = SkipUnchangedTokenPaddingState(
                local_padding_mask=state.local_padding_mask,
                local_valid_tokens=state.local_valid_tokens,
            )
            token_padding.set_padding_state(runner._token_padding_state)

    def on_kv_cache_config(self, runner, kv_cache_config) -> None:
        self._tail_fold_prefill_units(kv_cache_config)

    # --- Tail-fold prefill checkpoints -----------------------------------------

    def _tail_fold_prefill_units(self, kv_cache_config: "KVCacheConfig") -> None:
        """VLLM_TPU_MAMBA_TAIL_FOLD: the pooled Mamba specs request the internal
        prefill checkpoint (`mamba_tail_fold.with_prefill_checkpoint`) also
        where the shared gate (`prefill_checkpoint_enabled`) keeps it off, e.g.
        with a fold unit finer than the Mamba block; the engine core then
        reserves the checkpoint blocks, so place the checkpoints with its units
        (the shared method's body past that gate)."""
        if (
            self.runner._prefill_ckpt_units is not None
            or not envs.VLLM_TPU_MAMBA_TAIL_FOLD
        ):
            return
        specs = [
            group.kv_cache_spec
            for group in kv_cache_config.kv_cache_groups
            if isinstance(group.kv_cache_spec, MambaSpec)
            and group.kv_cache_spec.num_prefill_checkpoint_blocks > 0
        ]
        if not specs:
            return
        alignments = {spec.prefill_checkpoint_alignment for spec in specs}
        block_sizes = {spec.block_size for spec in specs}
        if len(alignments) != 1 or len(block_sizes) != 1:
            raise ValueError(
                "Mamba groups with prefill checkpoint blocks must share one "
                f"alignment and block size: alignments={alignments}, "
                f"block sizes={block_sizes}."
            )
        (alignment,) = alignments
        assert alignment is not None
        hash_block_size = kv_cache_config.hash_block_size
        cache_hit_alignment_tokens = kv_cache_config.cache_hit_alignment_tokens
        if hash_block_size is None or cache_hit_alignment_tokens is None:
            # MambaManager reserves a checkpoint block either way; a worker
            # that skipped the export would leave it hashed but unwritten.
            raise ValueError(
                "GDN prefill checkpoints need the hash_block_size and "
                "cache_hit_alignment_tokens the engine core resolves into "
                f"kv_cache_config; got {hash_block_size=} "
                f"{cache_hit_alignment_tokens=}."
            )
        speculative_config = self.runner.vllm_config.speculative_config
        num_hash_lookahead_tokens = self.runner.vllm_config.num_hash_lookahead_tokens
        units = PrefillCheckpointUnits(
            hash_block_size=hash_block_size,
            cache_hit_alignment_tokens=cache_hit_alignment_tokens,
            mamba_block_size=specs[0].block_size * get_pcp_group().world_size,
            alignment=alignment,
            drop_eagle_block=(
                speculative_config is not None
                and speculative_config.use_eagle_block_drop()
                and not num_hash_lookahead_tokens
            ),
            num_hash_lookahead_tokens=num_hash_lookahead_tokens,
        )
        self.runner._prefill_ckpt_units = units
        self.runner._prefill_ckpt_offsets_cpu = torch.zeros(
            self.runner.max_num_reqs,
            dtype=torch.int32,
            device="cpu",
            pin_memory=PIN_MEMORY,
        )
        logger.info(
            "GDN internal prefill checkpoints enabled: hash_block_size=%d "
            "cache_hit_alignment_tokens=%d mamba_block_size=%d alignment=%d "
            "drop_eagle_block=%s num_hash_lookahead_tokens=%d",
            units.hash_block_size,
            units.cache_hit_alignment_tokens,
            units.mamba_block_size,
            units.alignment,
            units.drop_eagle_block,
            units.num_hash_lookahead_tokens,
        )
