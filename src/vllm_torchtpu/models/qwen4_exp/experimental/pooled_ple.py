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

# Provenance: copied from src/vllm_torchtpu/models/vllm/qwen4_exp/pooled_ple.py at
# 5e8bbc8ff07b16beb8b08920ebe5a5a29a294d65.
#   Owned by models/qwen4_exp from this copy on.
"""Native history and encoded-table transport around the common PLE layer."""

from collections.abc import Callable, Iterable
from functools import partial

import torch
from vllm.distributed import GroupCoordinator
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig
from vllm.model_executor.models.utils import AutoWeightsLoader

try:
    from transformers import Qwen4ExpTextConfig
except ImportError:
    from vllm.transformers_utils.configs.qwen4_exp import Qwen4ExpTextConfig

from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.models.qwen4_exp.experimental import envs, plan
from vllm_torchtpu.models.qwen4_exp.experimental.ops.ple_op import (
    build_pooled_fused_ple_op,
    build_pooled_prefill_checkpoint_op,
    build_pooled_short_conv_cs_op,
    build_pooled_short_conv_op,
    build_pooled_speculative_short_conv_cs_op,
    build_pooled_speculative_short_conv_op,
    build_short_conv_op,
)

from .parallel import PLEParallel
from .ple import PLEInputs, Qwen4ExpPLELayer, ngram_ids, request_rows, token_requests
from .ple_offload import host_lookup, host_lookup_finish, host_lookup_start
from .ple_storage import HostPLETable, ResidentPLETable

logger = init_logger(__name__)
_FOLD_NOTED: list[str] = []
_WRDEFER_NOTED: list[str] = []


def _note_fold(prefix: str, bounded: int) -> None:
    if _FOLD_NOTED:
        return
    _FOLD_NOTED.append(prefix)
    if bounded:
        logger.info(
            "PLE-D14-FOLD on: %s bounded conv op (VLLM_TPU_PLE_DECODE_BOUNDED=%d) "
            "built with fused conv + checkpoint program",
            prefix,
            bounded,
        )
    else:
        logger.warning(
            "PLE-D14-FOLD inert: %s has no bounded conv op "
            "(VLLM_TPU_PLE_DECODE_BOUNDED=0)",
            prefix,
        )


def _note_wrdefer(prefix: str, depth: str) -> None:
    if _WRDEFER_NOTED:
        return
    _WRDEFER_NOTED.append(prefix)
    logger.info(
        "PLE-WRDEFER on: %s PLE checkpoint writer keeps %s DMAs in flight",
        prefix,
        depth,
    )


def channel_shard_spec(
    tp_rank: int, tp_size: int, hc_count: int, hidden_size: int, cfg=None
) -> tuple[int, int, int] | None:
    """Return ``(streams, split, tp_rank)`` for ``VLLM_TPU_PLE_CHANNEL_SHARD``, or
    None."""
    from .kernels.pool import channel_shard_streams

    streams = channel_shard_streams()
    if not streams:
        return None
    if cfg is None:
        from vllm.config import get_current_vllm_config

        cfg = get_current_vllm_config()
    reasons = []
    if streams != hc_count:
        reasons.append(f"it splits the {hc_count} HC streams, not {streams}")
    transfer = getattr(cfg, "kv_transfer_config", None)
    # mbhc bench admission (as the b1 form's VLLM_TPU_PLE_CHANNEL_SHARD_BENCH_ADMIT): an engine with
    # NO KV connector at all (the STEP bench's decode engine, which prefills its own requests) is
    # admitted like the PD decode consumer. A no-op on every engine with a kv_transfer_config.
    import os as _os

    consumer = getattr(transfer, "kv_role", None) == "kv_consumer" or (
        transfer is None and _os.environ.get("VLLM_TPU_PLE_CHANNEL_SHARD_BENCH_ADMIT") == "1"
    )
    if not consumer:
        reasons.append("it runs only on a PD decode engine (kv_role kv_consumer)")
    if (
        int(
            getattr(
                getattr(cfg, "parallel_config", None),
                "prefill_context_parallel_size",
                1,
            )
            or 1
        )
        > 1
    ):
        reasons.append("prefill context parallelism is on")
    if plan.value("QWEN4_EXP_PREFILL_SP") and not consumer:
        reasons.append("QWEN4_EXP_PREFILL_SP is set")
    if envs.VLLM_TPU_PLE_UNIFORM_COND:
        reasons.append("VLLM_TPU_PLE_UNIFORM_COND is set")
    if getattr(getattr(cfg, "cache_config", None), "kv_cache_layout", None) == "HND":
        reasons.append("the HND pool layout is not supported")
    split = tp_size // streams if streams and tp_size % streams == 0 else 0
    if not split:
        reasons.append(f"TP {tp_size} is not a multiple of {streams} streams")
    elif hidden_size % split or (hidden_size // split) % 128:
        reasons.append(
            f"a stream of {hidden_size} channels does not split {split} ways in lanes"
        )
    if reasons:
        raise ValueError(
            f"VLLM_TPU_PLE_CHANNEL_SHARD={streams} refused: " + "; ".join(reasons)
        )
    return streams, split, tp_rank


class Qwen4ExpPooledPLE(Qwen4ExpPLELayer):
    """Reuse common parameters, hash, loader and gate math with native history.

    ``forward`` retains the common dense-window interface. Model integration
    explicitly calls ``forward_with_history`` after binding its owned cache.
    """

    def __init__(
        self,
        config: Qwen4ExpTextConfig,
        ple_layer_index: int,
        quant_config: QuantizationConfig | None,
        prefix: str,
        *,
        parallel: PLEParallel,
        table_group: GroupCoordinator,
        cpu_offload: bool = False,
    ) -> None:
        if (table_group.rank_in_group, table_group.world_size) != (
            parallel.rank,
            parallel.world_size,
        ):
            raise ValueError("PLE table group must match its TP/DP row ownership")
        factory = (
            partial(HostPLETable, parallel_group=table_group)
            if cpu_offload
            else partial(ResidentPLETable, parallel_group=table_group)
        )
        super().__init__(
            config, ple_layer_index, quant_config, prefix, table_factory=factory
        )
        self.parallel = parallel
        self.cpu_offload = cpu_offload
        self.prefix = prefix
        self.cache_owners: tuple[torch.Tensor, ...] = ()
        self._loaded: set[str] = set()
        self._finalized = False
        self._conv: Callable[..., torch.Tensor] | None = None
        self._speculative_conv: Callable[..., torch.Tensor] | None = None
        self._speculative_conv_bounded: Callable[..., torch.Tensor] | None = None
        self._prefill_checkpoint: Callable[..., None] | None = None
        self._fused: Callable[..., torch.Tensor] | None = None
        self._fused_tile = 0
        self._cs_conv: Callable[..., torch.Tensor] | None = None
        self._cs_speculative_conv: Callable[..., torch.Tensor] | None = None
        self._cs = channel_shard_spec(
            parallel.group.rank_in_group,
            parallel.group.world_size,
            self.hc_count,
            self.hidden_size,
        )

    @property
    def storage(self) -> ResidentPLETable:
        table = self.ple_embedding.ngram_embedding
        assert isinstance(table, ResidentPLETable)
        return table

    @property
    def state_shape(self) -> tuple[int, int]:
        return self.conv_state_len, self.hidden_size * self.hc_count

    def load_checkpoint(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        if self._finalized:
            raise ValueError("PLE weights are already finalized")
        loaded = AutoWeightsLoader(self).load_weights(weights)
        self._loaded.update(loaded)
        return loaded

    def finalize_weights(self) -> None:
        if self._finalized:
            return
        required = set(dict(self.named_parameters())) | {
            "ple_embedding.layer_multipliers",
            "ple_embedding.ngram_heads_offsets",
            "ple_embedding.ngram_heads_vocab_sizes",
        }
        missing = required - self._loaded
        if missing:
            raise ValueError(f"Missing PLE checkpoint tensors: {sorted(missing)}")
        self.storage.finalize_weights()
        self._finalized = True

    def lookup_partial(
        self, inputs: PLEInputs, valid_tokens: torch.Tensor
    ) -> torch.Tensor:
        """This rank's raw n-gram rows before `parallel.combine` (resident table)."""
        assert not self.cpu_offload
        return self.storage.lookup_raw(self._lookup_ids(inputs, valid_tokens))

    def bind_history(self, history: torch.Tensor) -> None:
        if history.ndim != 3 or history.shape[1:] != self.state_shape:
            raise ValueError(f"PLE history must have shape [slots,{self.state_shape}]")
        if history.dtype != torch.bfloat16:
            raise ValueError("PLE history must use BF16")
        if self._cs is not None:
            raise ValueError("VLLM_TPU_PLE_CHANNEL_SHARD needs the unified pool")
        self.cache_owners = (history,)
        self._conv = build_short_conv_op(self.conv_dilation)

    def bind_pool(self, pool: torch.Tensor) -> None:
        self.cache_owners = (pool,)
        past_matmul = bool(envs.VLLM_TPU_PLE_CONV_ONEHOT)
        self._conv = (
            build_pooled_short_conv_op(
                self.conv_dilation, self.conv_state_len, past_matmul
            )
            if past_matmul
            else build_pooled_short_conv_op(self.conv_dilation, self.conv_state_len)
        )
        # Registered before Dynamo traces forward, like the ordinary op.
        self._speculative_conv = build_pooled_speculative_short_conv_op(
            self.conv_dilation, self.conv_state_len
        )
        bounded = int(envs.VLLM_TPU_PLE_DECODE_BOUNDED or "0")
        fold = bool(envs.VLLM_TPU_PLE_D14_FOLD) and bounded > 0
        if envs.VLLM_TPU_PLE_D14_FOLD:
            _note_fold(self.prefix, bounded)
        if (envs.VLLM_TPU_PLE_WRDEFER or "0") != "0":
            _note_wrdefer(self.prefix, envs.VLLM_TPU_PLE_WRDEFER)
        self._speculative_conv_bounded = (
            build_pooled_speculative_short_conv_op(
                self.conv_dilation,
                self.conv_state_len,
                bounded,
                fold=fold,
            )
            if bounded
            else None
        )
        self._fused = None
        from vllm_torchtpu.layers.adapter.linear_common import WEIGHT_FLIPPED_ATTR

        key_kn = bool(getattr(self.key_proj, WEIGHT_FLIPPED_ATTR, False))
        value_kn = bool(getattr(self.value_proj, WEIGHT_FLIPPED_ATTR, False))
        if envs.VLLM_TPU_PLE_FUSED and key_kn == value_kn:
            self._fused_tile = envs.VLLM_TPU_PLE_FUSED_TILE
            self._fused = build_pooled_fused_ple_op(
                self.hc_count,
                self.hidden_size,
                float(self.norm_conv.variance_epsilon),
                self.conv_dilation,
                self.conv_state_len,
                self._fused_tile,
                envs.VLLM_TPU_PLE_FUSED_TAP_MODE,
                "sum",
                envs.VLLM_TPU_PLE_FUSED_PRECISION,
                key_kn,
            )
        if envs.VLLM_TPU_MAMBA_TAIL_FOLD:
            self._prefill_checkpoint = build_pooled_prefill_checkpoint_op(
                self.conv_state_len
            )
        if self._cs is not None:
            self._bind_channel_shard(pool)

    def _fused_applies(
        self, num_tokens: int, speculative, sequence_parallel: bool, states: int
    ) -> bool:
        """Fused prefill PLE: whole token tiles, no speculation, no SP, bf16."""
        return (
            self._fused is not None
            and speculative is None
            and not sequence_parallel
            and states > 0
            and self._fused_tile > 0
            and num_tokens >= self._fused_tile
            and num_tokens % self._fused_tile == 0
            and self.key_proj.weight.dtype == torch.bfloat16
            and self.value_proj.weight.dtype == torch.bfloat16
        )

    def _bind_channel_shard(self, pool: torch.Tensor) -> None:
        assert self._cs is not None
        streams, split, rank = self._cs
        self.register_buffer(
            "cs_rank",
            torch.tensor([rank], dtype=torch.int32, device=pool.device),
            persistent=False,
        )
        args = (self.conv_dilation, self.conv_state_len, streams, split)
        self._cs_conv = build_pooled_short_conv_cs_op(*args)
        self._cs_speculative_conv = build_pooled_speculative_short_conv_cs_op(*args)
        channels = self.hidden_size * self.hc_count
        width = channels // streams
        stream, part = divmod(rank, split)
        logger.info(
            "PLE-CS bound: %s TP rank %d computes HC stream %d (channels %d-%d of %d), "
            "all-gathers part %d of %d (%d channels) over TP %d",
            self.prefix,
            rank,
            stream,
            stream * width,
            (stream + 1) * width - 1,
            channels,
            part,
            split,
            width // split,
            streams * split,
        )

    def _channel_shard_conv(
        self,
        values: torch.Tensor,
        starts: torch.Tensor,
        state_indices: torch.Tensor,
        has_initial_states: torch.Tensor,
        speculative: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None,
        sequence_parallel: bool,
    ) -> torch.Tensor:
        if sequence_parallel:
            raise ValueError(
                "VLLM_TPU_PLE_CHANNEL_SHARD does not run sequence-parallel steps"
            )
        weight = self.conv1d.weight[:, 0]
        if speculative is None:
            assert self._cs_conv is not None
            piece = self._cs_conv(
                values,
                weight,
                self.cache_owners[0],
                starts,
                state_indices,
                has_initial_states,
                self.cs_rank,
            )
        else:
            assert self._cs_speculative_conv is not None
            read_ids, ckpt_ids, windowed = speculative
            piece = self._cs_speculative_conv(
                values,
                weight,
                self.cache_owners[0],
                starts,
                state_indices,
                has_initial_states,
                read_ids,
                ckpt_ids,
                windowed,
                self.cs_rank,
            )
        return self.parallel.group.all_gather(piece, dim=-1)

    def host_ids(
        self,
        input_ids: torch.Tensor,
        query_start_loc: torch.Tensor,
        ngram_context: torch.Tensor,
        valid_tokens: torch.Tensor,
    ) -> torch.Tensor | None:
        """``_lookup_ids`` on host (CPU) copies of the step's inputs."""
        if getattr(self.parallel, "across_dp", False):
            return None
        e = self.ple_embedding
        buffers = self.__dict__.get("_host_hash_buffers")
        if buffers is None:
            buffers = (
                e.layer_multipliers.cpu(),
                e.ngram_heads_vocab_sizes.cpu(),
                e.ngram_heads_offsets.cpu(),
            )
            self._host_hash_buffers = buffers
        if ngram_context.shape[-1] != e.ngram_size - 1:
            raise ValueError(
                f"ngram_context has {ngram_context.shape[-1]} tokens per request; "
                f"ngram_size={e.ngram_size} needs {e.ngram_size - 1}."
            )
        request, chunk_pos = token_requests(query_start_loc, input_ids.shape[0])
        ids = ngram_ids(
            input_ids,
            ngram_context,
            request,
            chunk_pos,
            *buffers,
            eos_token_id=e.eos_token_id,
            heads_per_ngram=e.heads_per_ngram,
        ).to(torch.int32)
        valid = torch.arange(ids.shape[0]) < valid_tokens
        return torch.where(valid[:, None], ids, -1)

    def _lookup_ids(
        self, inputs: PLEInputs, valid_tokens: torch.Tensor
    ) -> torch.Tensor:
        request, chunk_pos = token_requests(
            inputs.query_start_loc, inputs.input_ids.shape[0]
        )
        ids = self.ple_embedding.compute_ids(
            inputs.input_ids, inputs.ngram_context, request, chunk_pos
        )
        # Hash products use int64. The bounded row ids cross an int32 Pallas ABI.
        ids = ids.to(torch.int32)
        valid = torch.arange(ids.shape[0], device=ids.device) < valid_tokens
        return torch.where(valid[:, None], ids, -1)

    def lookup_for_model(
        self, inputs: PLEInputs, valid_tokens: torch.Tensor
    ) -> torch.Tensor:
        """Compute ids on device, then cross the eager host lookup boundary."""
        assert self.cpu_offload
        ids = self._lookup_ids(inputs, valid_tokens)
        return host_lookup(
            ids,
            inputs.input_ids.shape[0],
            self.ple_embedding.ngram_embedding.embedding_dim * ids.shape[-1],
            self.storage.storage_dtype == torch.float8_e4m3fn,
            self.prefix,
        )

    def lookup_start(
        self, inputs: PLEInputs, valid_tokens: torch.Tensor
    ) -> torch.Tensor:
        """Device ids, then start their copy to the host (see ple_offload)."""
        assert self.cpu_offload
        return host_lookup_start(self._lookup_ids(inputs, valid_tokens), self.prefix)

    def lookup_finish(
        self, token: torch.Tensor, inputs: PLEInputs, after: torch.Tensor
    ) -> torch.Tensor:
        e = self.ple_embedding
        parts = (e.ngram_size - 1) * e.heads_per_ngram
        return host_lookup_finish(
            token,
            after,
            inputs.input_ids.shape[0],
            e.ngram_embedding.embedding_dim * parts,
            self.storage.storage_dtype == torch.float8_e4m3fn,
            self.prefix,
        )

    def forward_with_history(
        self,
        hidden_states: torch.Tensor,
        inputs: PLEInputs,
        state_indices: torch.Tensor,
        has_initial_states: torch.Tensor,
        valid_tokens: torch.Tensor,
        raw_embeddings: torch.Tensor | None = None,
        speculative: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        sequence_parallel: bool = False,
        prefill_ckpt: tuple[torch.Tensor, torch.Tensor] | None = None,
        combined_raw: torch.Tensor | None = None,
        uniform_windows: bool = False,
    ) -> torch.Tensor:
        """``speculative`` is (read_ids, ckpt_ids, windowed) on the unified pool
        with speculative decoding; see ``pooled_short_conv_speculative``.

        ``prefill_ckpt`` is (offsets, block ids) per request on the unified
        pool (VLLM_TPU_MAMBA_TAIL_FOLD): the history at each nonzero offset
        is also written to its block; see ``write_prefill_checkpoint``.

        ``uniform_windows``: caller guarantees uniform verify windows; enables
        ``VLLM_TPU_PLE_DECODE_BOUNDED`` / ``VLLM_TPU_PLE_D14_FOLD``.

        With ``sequence_parallel`` the hidden states and the returned rows are
        this TP rank's token shard (see ``sequence_parallel``); the lookup,
        values and the convolution still cover every token of the step.
        """
        num_tokens = (
            inputs.input_ids.shape[0] if sequence_parallel else hidden_states.shape[0]
        )
        assert self._finalized and self._conv is not None
        assert len(self.cache_owners) == 1
        if combined_raw is not None:
            # `lookup_partial` rows already combined (merged_embed_all_reduce).
            raw = combined_raw
        elif self.cpu_offload:
            assert raw_embeddings is not None, "Host PLE requires prepared raw rows"
            # Own narrow-type inputs before in-place collective dtype views.
            raw = raw_embeddings.reshape(
                -1,
                self.ple_embedding.ngram_embedding.embedding_dim
                * (self.ple_embedding.ngram_size - 1)
                * self.ple_embedding.heads_per_ngram,
            ).clone()
        else:
            raw = self.storage.lookup_raw(self._lookup_ids(inputs, valid_tokens))
        if combined_raw is None:
            raw = self.parallel.combine(raw)
        if prefill_ckpt is None and self._fused_applies(
            num_tokens, speculative, sequence_parallel, state_indices.shape[0]
        ):
            assert self._fused is not None
            return self._fused(
                hidden_states,
                self.storage.decode(raw),
                self.key_proj.weight,
                self.value_proj.weight,
                self.norm_key.weight,
                self.norm_query.weight,
                self.norm_conv.weight,
                self.conv1d.weight,
                self.cache_owners[0],
                inputs.query_start_loc,
                state_indices,
                has_initial_states,
                valid_tokens,
            )
        gated = self.gated_values(
            hidden_states,
            self.storage.decode(raw),
            num_tokens if sequence_parallel else None,
        )
        normed = self.norm_conv(gated)
        if self._cs is not None:
            conv = self._channel_shard_conv(
                normed,
                inputs.query_start_loc,
                state_indices,
                has_initial_states,
                speculative,
                sequence_parallel,
            )
        elif speculative is None:
            conv = self._conv(
                normed,
                self.conv1d.weight[:, 0],
                self.cache_owners[0],
                inputs.query_start_loc,
                state_indices,
                has_initial_states,
            )
        else:
            assert self._speculative_conv is not None, "bind the pool first"
            read_ids, ckpt_ids, windowed = speculative
            spec_conv = (
                self._speculative_conv_bounded
                if uniform_windows and self._speculative_conv_bounded is not None
                else self._speculative_conv
            )
            conv = spec_conv(
                normed,
                self.conv1d.weight[:, 0],
                self.cache_owners[0],
                inputs.query_start_loc,
                state_indices,
                has_initial_states,
                read_ids,
                ckpt_ids,
                windowed,
            )
        if prefill_ckpt is not None:
            assert self._prefill_checkpoint is not None, "bind the pool first"
            self._prefill_checkpoint(
                self.cache_owners[0], normed, inputs.query_start_loc, *prefill_ckpt
            )
        if state_indices.shape[0] == 0:
            return torch.zeros_like(hidden_states)
        request, _ = token_requests(inputs.query_start_loc, num_tokens)
        valid = (
            torch.arange(num_tokens, device=hidden_states.device) < valid_tokens
        ) & (request_rows(state_indices, request) >= 0)
        output = torch.where(valid[:, None], gated + conv, 0)
        if sequence_parallel:
            from . import sequence_parallel as sp

            output = sp.shard(output)
        return output
