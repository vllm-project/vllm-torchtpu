# SPDX-License-Identifier: Apache-2.0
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

from vllm_torchtpu import envs
from vllm_torchtpu.layers.adapter.custom_ops.ple_op import (
    build_pooled_ple_uniform_op,
    build_pooled_prefill_checkpoint_op,
    build_pooled_short_conv_op,
    build_pooled_speculative_short_conv_op,
    build_pooled_uniform_short_conv_op,
    build_short_conv_op,
    inverse_rms,
)
from vllm_torchtpu.layers.adapter.linear_common import WEIGHT_FLIPPED_ATTR

from .parallel import PLEParallel
from .ple import PLEInputs, Qwen4ExpPLELayer, request_rows, token_requests
from .ple_offload import host_lookup, host_lookup_finish, host_lookup_start
from .ple_storage import HostPLETable, ResidentPLETable, SharedPLEOptions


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
        shared: SharedPLEOptions | None = None,
    ) -> None:
        if (table_group.rank_in_group, table_group.world_size) != (
            parallel.rank,
            parallel.world_size,
        ):
            raise ValueError("PLE table group must match its TP/DP row ownership")
        if shared is not None and not cpu_offload:
            raise ValueError("Shared PLE storage requires host offload")
        factory = (
            partial(HostPLETable, parallel_group=table_group, shared=shared)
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
        self._uniform_conv: Callable[..., torch.Tensor] | None = None
        self._uniform_layer: Callable[..., torch.Tensor] | None = None
        self._prefill_checkpoint: Callable[..., None] | None = None
        # VLLM_TPU_PLE_SHARDED_PROJ: this TP rank's key | value projection columns.
        self._proj_columns: torch.Tensor | None
        self.register_buffer("_proj_columns", None, persistent=False)
        self._proj_split = (0, 0)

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
        _, sizes, offsets = self.ple_embedding.hash_constants
        head_rows = tuple((o, o + s) for o, s in zip(offsets, sizes, strict=True))
        # The head-window lookup needs ascending, disjoint head ranges, which
        # the cumulative offsets of upstream's layout are.
        ascending = all(e <= f for (_, e), (f, _) in zip(head_rows, head_rows[1:]))
        self.storage.finalize_weights(head_rows if ascending else None)
        if envs.VLLM_TPU_MK_PLE_KERNELS and not self.cpu_offload:
            multipliers, sizes, offsets = self.ple_embedding.hash_constants
            self.storage.bind_hashed_lookup(
                (
                    ("eos_token_id", self.ple_embedding.eos_token_id),
                    ("heads_per_ngram", self.ple_embedding.heads_per_ngram),
                    ("multipliers", tuple(multipliers)),
                    ("offsets", tuple(offsets)),
                    ("vocab_sizes", tuple(sizes)),
                )
            )
        if (
            envs.VLLM_TPU_PLE_SHARDED_PROJ
            and self.parallel.tp_group.world_size > 1
            and not self.cpu_offload
        ):
            self.register_buffer(
                "_proj_columns",
                self._rank_columns(
                    self.parallel.tp_group.rank_in_group,
                    self.parallel.tp_group.world_size,
                ),
                persistent=False,
            )
        self._finalized = True

    def _rank_columns(self, rank: int, size: int) -> torch.Tensor:
        """TP rank ``rank``'s key and value projection columns as one ``[in, out]``
        weight, zero columns appended to a multiple of 128 (the gathered block
        keeps its lane layout). Sets ``_proj_split`` to the two column counts."""
        parts = []
        for proj in (self.key_proj, self.value_proj):
            weight = proj.weight.data
            floats = (torch.bfloat16, torch.float16, torch.float32)
            scaled = any(
                n.startswith("weight_scale") for n, _ in proj.named_parameters()
            )
            if scaled or weight.dtype not in floats:
                raise ValueError("VLLM_TPU_PLE_SHARDED_PROJ needs unquantized weights")
            # vLLM's [out, in] until the TPU linear method flips it after loading.
            if not getattr(proj, WEIGHT_FLIPPED_ATTR, False):
                weight = weight.t()
            if weight.shape[1] % size:
                raise ValueError(
                    f"VLLM_TPU_PLE_SHARDED_PROJ: {weight.shape[1]} projection outputs "
                    f"do not split over {size} TP ranks"
                )
            cols = weight.shape[1] // size
            parts.append(weight[:, rank * cols : (rank + 1) * cols])
        self._proj_split = (parts[0].shape[1], parts[1].shape[1])
        width = sum(self._proj_split)
        parts.append(parts[0].new_zeros((parts[0].shape[0], -width % 128)))
        return torch.cat(parts, dim=1).contiguous()

    def _sharded_projections(
        self, embeddings: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``(key_proj(embeddings), value_proj(embeddings))`` from every TP rank's
        columns (``_proj_columns``), gathered in one remote-DMA round."""
        from vllm_torchtpu.layers.adapter.custom_ops import tp_oneshot_all_gather_op

        assert self._proj_columns is not None
        num_tokens = embeddings.shape[0]
        key_cols, value_cols = self._proj_split
        local = torch.matmul(embeddings, self._proj_columns)
        gathered = tp_oneshot_all_gather_op.tp_oneshot_all_gather(local)
        key = gathered[..., :key_cols].transpose(0, 1).reshape(num_tokens, -1)
        value = gathered[..., key_cols : key_cols + value_cols]
        value = value.transpose(0, 1).reshape(num_tokens, -1)
        return key, value

    def lookup_partial(
        self, inputs: PLEInputs, valid_tokens: torch.Tensor
    ) -> torch.Tensor:
        """This rank's raw n-gram rows before `parallel.combine` (resident table)."""
        assert not self.cpu_offload and not self.parallel.across_dp
        return self.storage.lookup_raw(self._lookup_ids(inputs, valid_tokens))

    def lookup_partial_hashed(self, inputs: PLEInputs) -> torch.Tensor | None:
        """``lookup_partial(inputs, inputs.query_start_loc[-1:])`` with the ids
        hashed inside the lookup op (``ngram_ids_kernel``; the megakernel programs
        under VLLM_TPU_MK_PLE_KERNELS); None without that op or across DP ranks."""
        assert not self.cpu_offload
        if self.parallel.across_dp or not self.storage.has_hashed_lookup:
            return None
        return self.storage.lookup_raw_hashed(
            inputs.input_ids, inputs.query_start_loc, inputs.ngram_context
        )

    def bind_history(self, history: torch.Tensor) -> None:
        if history.ndim != 3 or history.shape[1:] != self.state_shape:
            raise ValueError(f"PLE history must have shape [slots,{self.state_shape}]")
        if history.dtype != torch.bfloat16:
            raise ValueError("PLE history must use BF16")
        self.cache_owners = (history,)
        self._conv = build_short_conv_op(self.conv_dilation)

    def bind_pool(self, pool: torch.Tensor) -> None:
        self.cache_owners = (pool,)
        self._conv = build_pooled_short_conv_op(self.conv_dilation, self.conv_state_len)
        # Registered before Dynamo traces forward, like the ordinary op.
        self._speculative_conv = build_pooled_speculative_short_conv_op(
            self.conv_dilation, self.conv_state_len
        )
        if envs.VLLM_TPU_MK_PLE_KERNELS:
            self._uniform_conv = build_pooled_uniform_short_conv_op(
                self.conv_dilation, self.conv_state_len
            )
            # VLLM_TPU_MK_PLE_FUSED_LAYER: the gate (VLLM_TPU_PLE_FUSED_GATE's
            # dot), conv norm, conv and residual add in the conv's call.
            # One epsilon serves the query and conv norms in that call.
            eps = {n.variance_epsilon for n in (self.norm_query, self.norm_conv)}
            if (
                envs.VLLM_TPU_MK_PLE_FUSED_LAYER
                and self.gate_dot is not None
                and len(eps) == 1
            ):
                self._uniform_layer = build_pooled_ple_uniform_op(
                    self.conv_dilation,
                    self.conv_state_len,
                    float(self.norm_conv.variance_epsilon),
                )
        if envs.VLLM_TPU_MAMBA_TAIL_FOLD:
            self._prefill_checkpoint = build_pooled_prefill_checkpoint_op(
                self.conv_state_len
            )

    def _lookup_ids(
        self, inputs: PLEInputs, valid_tokens: torch.Tensor
    ) -> torch.Tensor:
        request, chunk_pos = token_requests(
            inputs.query_start_loc, inputs.input_ids.shape[0]
        )
        ids = self.ple_embedding.compute_ids(
            inputs.input_ids, inputs.ngram_context, request, chunk_pos
        )
        positions = torch.arange(ids.shape[0], dtype=torch.int32, device=ids.device)
        valid = positions < valid_tokens
        return self.parallel.gather_ids(torch.where(valid[:, None], ids, -1))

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
            self.parallel.dp_group.world_size if self.parallel.across_dp else 1,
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
            self.parallel.dp_group.world_size if self.parallel.across_dp else 1,
            self.storage.storage_dtype == torch.float8_e4m3fn,
            self.prefix,
        )

    @property
    def has_uniform_layer(self) -> bool:
        return self._uniform_layer is not None and not self.cpu_offload

    def forward_uniform(
        self,
        hidden_states: torch.Tensor,
        inputs: PLEInputs,
        state_indices: torch.Tensor,
        has_initial_states: torch.Tensor,
        speculative: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        combined_raw: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """``hidden_states`` plus ``forward_with_history(..., uniform_verify=True)``
        (same bits; the layer after its projections is one call, see
        ``pooled_ple_uniform``)."""
        assert self._finalized and self.has_uniform_layer
        num_tokens = hidden_states.shape[0]
        raw = combined_raw
        if raw is None:
            raw = self.lookup_partial_hashed(inputs)
            if raw is None:
                raw = self.storage.lookup_raw(
                    self._lookup_ids(inputs, inputs.query_start_loc[-1:])
                )
            raw = self.parallel.combine(raw, num_tokens)
        embeddings = self.storage.decode(raw)
        if self._proj_columns is not None:
            key, value = self._sharded_projections(embeddings)
        else:
            key, _ = self.key_proj(embeddings)
            value, _ = self.value_proj(embeddings)
        key_inv = inverse_rms(key, self.norm_key, self.hc_count, self.hidden_size)
        assert self._uniform_layer is not None
        return self._uniform_layer(
            hidden_states,
            key,
            key_inv,
            value,
            self.norm_key.weight,
            self.norm_query.weight,
            self.norm_conv.weight,
            self.conv1d.weight[:, 0],
            self.cache_owners[0],
            inputs.query_start_loc,
            state_indices,
            has_initial_states,
            *speculative,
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
        uniform_verify: bool = False,
    ) -> torch.Tensor:
        """``speculative`` is (read_ids, ckpt_ids, windowed) on the unified pool
        with speculative decoding; see ``pooled_short_conv_speculative``.

        ``uniform_verify``: a megakernel program's uniform verify step
        (``pooled_short_conv_uniform``), traced with the uniform ops under
        VLLM_TPU_MK_PLE_KERNELS.

        ``prefill_ckpt`` is (offsets, block ids) per request on the unified
        pool (VLLM_TPU_MAMBA_TAIL_FOLD): the history at each nonzero offset
        is also written to its block; see ``write_prefill_checkpoint``.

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
            raw = self.lookup_partial_hashed(inputs) if uniform_verify else None
            if raw is None:
                raw = self.storage.lookup_raw(self._lookup_ids(inputs, valid_tokens))
        if combined_raw is None:
            raw = self.parallel.combine(raw, num_tokens)
        gated = self.gated_values(
            hidden_states,
            self.storage.decode(raw),
            num_tokens if sequence_parallel else None,
        )
        normed = self.norm_conv(gated)
        kept = None
        if speculative is None:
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
            args = (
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
            if uniform_verify and self._uniform_conv is not None:
                conv, kept = self._uniform_conv(*args)
            else:
                conv = self._speculative_conv(*args)
        if prefill_ckpt is not None:
            assert self._prefill_checkpoint is not None, "bind the pool first"
            self._prefill_checkpoint(
                self.cache_owners[0], normed, inputs.query_start_loc, *prefill_ckpt
            )
        if state_indices.shape[0] == 0:
            return torch.zeros_like(hidden_states)
        if kept is not None:
            # The same mask from the uniform op (valid_tokens is query_start_loc[-1]).
            valid = kept != 0
        else:
            request, _ = token_requests(inputs.query_start_loc, num_tokens)
            positions = torch.arange(
                num_tokens, dtype=torch.int32, device=hidden_states.device
            )
            valid = (positions < valid_tokens) & (
                request_rows(state_indices, request) >= 0
            )
        output = torch.where(valid[:, None], gated + conv, 0)
        if sequence_parallel:
            from . import sequence_parallel as sp

            output = sp.shard(output)
        return output
