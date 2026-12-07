# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Upstream V4.1 model assembly with TPU device operations."""

from dataclasses import replace
from functools import cached_property, partial
from itertools import islice
from typing import cast

import torch
from vllm.compilation.backends import set_model_tag
from vllm.compilation.decorators import support_torch_compile
from vllm.distributed import get_engram_dp_group
from vllm.forward_context import override_forward_context
from vllm.model_executor.models.utils import AutoWeightsLoader
from vllm.models.deepseek_v41.nvidia import model as upstream
from vllm.models.deepseek_v41.nvidia import vl_model as upstream_vl
from vllm.v1.worker.encoder_cudagraph_defs import EncoderCudaGraphConfig

from vllm_torchtpu import envs
from vllm_torchtpu.kernels.experimental import decode_preparation
from vllm_torchtpu.layers.adapter.custom_ops.deepseek_v41.deepseek_v41_mhc_op import (
    initialize_shifted_mhc,
)
from vllm_torchtpu.layers.adapter.custom_ops.host_row_channel_op import (
    _host_world_barrier,
)
from vllm_torchtpu.layers.adapter.quantization.deepseek_v41 import DeepseekV41MoE
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.utils import synchronize_tensors

from ..common.engram import gather_dp_engram_hashes
from ..common.mhc import (
    collapse,
    flat_collapse,
    initialize_delayed_mhc,
    initialize_flat_collapse,
    initialize_mhc_post,
    pack_mix_weights,
    post,
    pre,
    shifted_post_pre,
)
from ..config import (
    DeepseekV41Config,
    ExecutionMode,
    engram_cpu_offload,
)
from .attention import (
    DeepseekV41Attention,
    _block_table,
    _cache_slots,
    stage_attention_cache_scope,
)
from .attention_kernels import initialize_paged_attention
from .cache import initialize_cache_ops
from .ced import (
    coordinate_decoder_replay,
    plan_decoder_replay,
    prefix_replay_enabled,
)
from .engram import Engram, NgramHashState, engram_cache_slots
from .ops import bind_device_ops, compact_rope_caches, device_hooks

logger = init_logger(__name__)


def _ced_config(
    vllm_config, *, warn_prefix_caching: bool = False, fallback_config=None
) -> tuple[bool, int]:
    cache_config = getattr(vllm_config, "cache_config", None)
    enable_prefix_caching = bool(getattr(cache_config, "enable_prefix_caching", False))
    ced_enabled = (
        DeepseekV41Config.from_vllm_config(vllm_config).execution == ExecutionMode.CED
    )
    if ced_enabled and enable_prefix_caching and not prefix_replay_enabled(vllm_config):
        if warn_prefix_caching:
            logger.warning(
                "CED with prefix caching needs SWA bounded replay "
                "(cache_config.swa_bounded_replay, no PCP); using full forward "
                "to retain cached SWA state semantics"
            )
        ced_enabled = False
    hf_config = getattr(
        getattr(vllm_config, "model_config", None), "hf_config", fallback_config
    )
    assert hf_config is not None
    ced_boundary = hf_config.num_hidden_layers // 2
    return ced_enabled, ced_boundary


def _with_window_starts(context, first, positions, reuse=None):
    """Publish each request's SWA bounded replay start to the attention layers.

    ``reuse`` (a dict owned by the caller) keeps the last upload, so a step
    whose replay starts did not change skips the host tensor and its H2D copy.
    """
    requests = first.seq_lens.shape[0] if first is not None else 1
    hits = tuple(getattr(first, "replay_starts_cpu", None) or ())[:requests]
    values = hits + (0,) * (requests - len(hits))
    key = (values, positions.dtype, positions.device)
    if reuse is not None and reuse.get("key") == key:
        window_starts = reuse["tensor"]
    else:
        window_starts = torch.tensor(
            values, dtype=positions.dtype, device=positions.device
        )
        if reuse is not None:
            reuse.update(key=key, tensor=window_starts)
    return replace(
        context,
        additional_kwargs={
            **context.additional_kwargs,
            "deepseek_v41_window_starts": window_starts,
        },
    )


def _scatter_decoder_rows(
    tensor: torch.Tensor, indices: torch.Tensor, total_rows: int
) -> torch.Tensor:
    result = tensor.new_zeros((total_rows + 1, tensor.shape[-1]))
    return result.index_copy_(0, indices, tensor)[:-1]


def _mean_hc_streams(hidden_states: torch.Tensor) -> torch.Tensor:
    # Unroll the small static HC stream axis (hc_mult=4) instead of emitting a
    # second HLO reduce over dim=1 alongside collapse(hidden_states, pre_mix).
    # XLA MultiOutputFusion otherwise fuses the bf16 mean reduce and f32
    # collapse reduce into a mixed-type tuple reduce fusion that aborts in
    # libtpu FusionEmitter::ComputeWindowConfigInternal at N=2048.
    streams = hidden_states.float().unbind(dim=1)
    acc = streams[0]
    for s in streams[1:]:
        acc = acc + s
    return (acc * (1.0 / len(streams))).to(hidden_states.dtype)


class DeepseekV41DecoderLayer(upstream.DeepseekV4DecoderLayer):
    def __init__(self, vllm_config, prefix: str = "", **kwargs) -> None:
        layer_idx = upstream.extract_layer_index(prefix)
        ced_enabled, ced_boundary = _ced_config(vllm_config)
        if ced_enabled and layer_idx >= ced_boundary:
            with device_hooks(upstream, _use_sequence_parallel=lambda _: False):
                super().__init__(vllm_config, prefix=prefix, **kwargs)
        else:
            super().__init__(vllm_config, prefix=prefix, **kwargs)
        if hasattr(self, "attn"):
            self.attn._sp_sharded_input = bool(
                getattr(self, "use_sequence_parallel", False)
            )

    forward = bind_device_ops(
        upstream.DeepseekV4DecoderLayer.forward,
        mhc_pre_delayed_tilelang=pre,
        mhc_post_tilelang=post,
        mhc_shifted_post_pre=partial(shifted_post_pre, fuse_rms=True),
        sp_all_gather=lambda x: x,
    )


_upstream_use_sequence_parallel = upstream._use_sequence_parallel


def _use_sequence_parallel(vllm_config) -> bool:
    """Use upstream's topology-derived sequence parallelism."""
    return _upstream_use_sequence_parallel(vllm_config)


class _StageBase(torch.nn.Module):
    def __init__(self, *, owner, vllm_config, prefix="", compile_tag=None):
        super().__init__()
        # Parameters retain their upstream model.layers checkpoint paths. A
        # registered parent reference would create a module-ownership cycle.
        object.__setattr__(self, "owner", owner)
        if compile_tag is not None:
            # The TPU compile-prefix patch keys the first trace's cache_dir off
            # self.prefix; a bucket-warmup retrace re-inits with
            # _compile_prefix. Both must name the same directory, or the
            # retrace cannot hand over buckets the first trace compiled.
            self.prefix = compile_tag


@support_torch_compile(
    dynamic_arg_dims={
        "input_ids": 0,
        "positions": 0,
        "inputs_embeds": 0,
    }
)
class DeepseekV41FullStage(_StageBase):
    def forward(
        self,
        input_ids,
        positions,
        intermediate_tensors=None,
        inputs_embeds=None,
        lookback_token_ids=None,
    ):
        return self.owner._forward_stage(
            input_ids,
            positions,
            intermediate_tensors,
            inputs_embeds,
            lookback_token_ids,
            stage="full",
        )


@support_torch_compile(
    dynamic_arg_dims={
        "input_ids": 0,
        "positions": 0,
        "inputs_embeds": 0,
    }
)
class DeepseekV41EncoderStage(_StageBase):
    def forward(
        self,
        input_ids,
        positions,
        intermediate_tensors=None,
        inputs_embeds=None,
        lookback_token_ids=None,
    ):
        return self.owner._forward_stage(
            input_ids,
            positions,
            intermediate_tensors,
            inputs_embeds,
            lookback_token_ids,
            stage="encoder",
        )


@support_torch_compile(
    dynamic_arg_dims={
        "input_ids": 0,
        "positions": 0,
        "inputs_embeds": 0,
        "encoder_pre_mix": 0,
    }
)
class DeepseekV41DecoderStage(_StageBase):
    def forward(self, input_ids, positions, inputs_embeds, encoder_pre_mix):
        return self.owner._forward_stage(
            input_ids,
            positions,
            None,
            inputs_embeds,
            encoder_pre_mix=encoder_pre_mix,
            stage="decoder",
        )


class DeepseekV41Model(upstream.DeepseekV4Model):
    _engram_tables_published = False
    _host_engrams: dict[int, Engram] | None = None
    _engram_dp_size: int = 1

    @cached_property
    def _window_starts_upload(self) -> dict:
        """Last window-starts upload (TPU_DEEPSEEK_V41_REUSE_WINDOW_STARTS)."""
        return {}

    def _engrams(self, end_layer: int | None = None) -> list[Engram]:
        return [
            layer.engram
            for layer in islice(
                self.layers, self.start_layer, end_layer or self.end_layer
            )
            if isinstance(getattr(layer, "engram", None), Engram)
        ]

    def _has_cpu_offloaded_engram(self) -> bool:
        for layer in islice(self.layers, self.start_layer, self.end_layer):
            engram = getattr(layer, "engram", None)
            if engram is not None and getattr(
                engram.embed_tokens, "host_offload", False
            ):
                return True
        return False

    def publish_engram_tables(self) -> dict[int, Engram]:
        """Upload HBM Engram tables and initialize ``HostRowChannel`` layers."""
        if self._engram_tables_published:
            return self._host_engrams or {}
        self._engram_tables_published = True
        layers = getattr(self, "layers", None)
        if not layers:
            self._host_engrams = {}
            return {}
        engram_layers = [
            (idx, layer.engram)
            for idx, layer in enumerate(
                islice(layers, self.start_layer, self.end_layer),
                start=self.start_layer,
            )
            if isinstance(getattr(layer, "engram", None), Engram)
        ]
        if not engram_layers:
            self._host_engrams = {}
            return {}
        _host_world_barrier()
        engram_group = get_engram_dp_group()
        local_rank = int(engram_group.rank_in_group) if engram_group is not None else 0
        host_engrams: dict[int, Engram] = {}
        dp_sizes: set[int] = set()
        for idx, engram in engram_layers:
            if engram.publish_host_table(rank=local_rank):
                host_engrams[idx] = engram
                dp_sizes.add(int(engram.embed_tokens.dp_size))
            _host_world_barrier()
        if not host_engrams:
            self._host_engrams = {}
            return {}
        if len(dp_sizes) != 1:
            raise ValueError(f"Inconsistent Engram DP sizes across layers: {dp_sizes}")
        self._engram_dp_size = next(iter(dp_sizes))
        self._host_engrams = host_engrams
        early = host_engrams.get(self.start_layer + 1)
        if early is not None:

            def _advance_h2d(_mod, _inp, output):
                if early.has_issued_host_prefetch and isinstance(output, torch.Tensor):
                    return early.prefetch_h2d(after=output)
                return output

            cast(torch.nn.Module, layers[self.start_layer].attn).register_forward_hook(
                _advance_h2d
            )
        return host_engrams

    def _fuses_engram_prep(self, input_ids, swa_metadata) -> bool:
        """TPU_DEEPSEEK_V41_ENGRAM_FUSED_PREP: slot write and hash in one op."""
        engram_hash = self.engram_hash
        return (
            envs.TPU_DEEPSEEK_V41_ENGRAM_FUSED_PREP
            and envs.TPU_DEEPSEEK_V41_ENGRAM_INT32_SLOT_WRITE
            and engram_hash.use_slot_cache
            and engram_hash.fuses_dead_masks(input_ids)
            and swa_metadata.seq_lens.shape[0] > 0
            # The op derives the slots from the SWA block tables and the bound
            # SWA cache's page size; without them the step takes the eager path.
            and swa_metadata.block_tables is not None
            and engram_hash.swa_cache_module.kv_cache is not None
        )

    def _prepare_engram(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        lookback_token_ids: torch.Tensor | None,
        *,
        stage: str = "full",
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        engram_hashes: torch.Tensor | None = None
        engram_mask: torch.Tensor | None = None
        if (
            stage != "decoder"
            and self.engram_hash is not None
            and input_ids is not None
            and upstream.is_forward_context_available()
        ):
            attn_metadata = upstream.get_forward_context().attn_metadata
            if isinstance(attn_metadata, list):
                attn_metadata = attn_metadata[upstream.dbo_current_ubatch_id()]
            if isinstance(attn_metadata, dict) and self.engram_hash.ensure_cache():
                assert self.engram_swa_prefix is not None
                swa_metadata = attn_metadata[self.engram_swa_prefix]
                if lookback_token_ids is None:
                    if not self.engram_hash.use_slot_cache:
                        raise NotImplementedError(
                            "engram needs `lookback_token_ids` from the model "
                            "runner (the DBO/ubatch wrapper drops model kwargs)"
                        )
                    num_reqs = swa_metadata.seq_lens.shape[0]
                    lookback_token_ids = input_ids.new_full(
                        (num_reqs, self.engram_hash.lookback_depth), -1
                    )
                if self._fuses_engram_prep(input_ids, swa_metadata):
                    engram_hashes, engram_mask = self.engram_hash.fused_prep(
                        input_ids,
                        positions,
                        swa_metadata.query_start_loc,
                        lookback_token_ids,
                        swa_metadata.block_tables,
                        swa_metadata.seq_lens.shape[0],
                        self.engram_hash.swa_cache_module.kv_cache.shape[1],
                    )
                else:
                    image_mask = upstream.image_sentinel_mask(input_ids)
                    engram_mask = ~image_mask
                    # The fused hash derives the dead masks from the ids
                    # itself, so the mask programs do not run ahead of it.
                    fuse_masks = self.engram_hash.fuses_dead_masks(input_ids)
                    engram_hashes = self.engram_hash(
                        input_ids,
                        positions,
                        swa_metadata.query_start_loc,
                        None if fuse_masks else image_mask,
                        lookback_token_ids,
                        None
                        if fuse_masks
                        else upstream.image_sentinel_mask(lookback_token_ids),
                        (
                            engram_cache_slots
                            if envs.TPU_DEEPSEEK_V41_ENGRAM_INT32_SLOT_WRITE
                            and positions.device.type != "cpu"
                            else _cache_slots
                        )(
                            self.engram_hash.swa_cache_module.kv_cache,
                            swa_metadata,
                            positions,
                        ),
                        _block_table(swa_metadata),
                    )
            elif not self.engram_dp_shared_memory and upstream.get_engram_dp_size() > 1:
                # DP-sharded lookups are collective, so a replica skipping the
                # hash still has to reach them.
                engram_hashes, engram_mask = self.engram_hash.dummy_hashes(input_ids)
            if engram_hashes is not None:
                end_layer = (
                    getattr(self, "_ced_boundary", self.end_layer)
                    if stage == "encoder"
                    else self.end_layer
                )
                device_engrams = [
                    layer.engram
                    for layer in islice(self.layers, self.start_layer, end_layer)
                    if getattr(layer, "engram", None) is not None
                    and not getattr(
                        getattr(layer.engram, "embed_tokens", None),
                        "host_offload",
                        False,
                    )
                ]
                if device_engrams:
                    gathered = upstream.gather_engram_hashes(
                        engram_hashes,
                        dp_shared_memory=self.engram_dp_shared_memory,
                    )
                    for engram in device_engrams:
                        engram.prepare_embeddings(gathered[:, engram.layer_hash_index])
        return engram_hashes, engram_mask

    def forward(
        self,
        input_ids,
        positions,
        intermediate_tensors=None,
        inputs_embeds=None,
        lookback_token_ids=None,
    ):
        if isinstance(self, DeepseekV41Model):
            engram_hash = getattr(self, "engram_hash", None)
            if engram_hash is not None:
                engram_hash.ensure_cache()
            if not self._engram_tables_published and not torch.compiler.is_compiling():
                self.publish_engram_tables()
        if (
            inputs_embeds is None
            and input_ids is not None
            and input_ids.device.type == "tpu"
            and self.parallel_config.data_parallel_size > 1
        ):
            # TP1/DP8 full-graph compilation can misinterpret the BF16 tiles
            # of the unsharded embedding lookup. The same lookup is exact
            # outside the graph. Materialize it before either compiled stage;
            # retain input_ids for Engram hashing and token-based MoE routing.
            inputs_embeds = self.embed_input_ids(input_ids)
            synchronize_tensors((inputs_embeds,), wait=False)
        if self._ced_enabled or getattr(self, "_prefix_replay", False):
            context = upstream.get_forward_context()
            metadata = context.attn_metadata
            first = (
                next(iter(metadata.values())) if isinstance(metadata, dict) else None
            )
            encoder_context = _with_window_starts(
                context,
                first,
                positions,
                getattr(self, "_window_starts_upload", None)
                if envs.TPU_DEEPSEEK_V41_REUSE_WINDOW_STARTS
                else None,
            )
        if not self._ced_enabled and not getattr(self, "_prefix_replay", False):
            return self.full_stage(
                input_ids,
                positions,
                intermediate_tensors,
                inputs_embeds,
                lookback_token_ids,
            )
        if not self._ced_enabled:
            # Full forward uses the same bounded-replay window upload.
            # pyrefly: ignore[unbound-name]
            with override_forward_context(encoder_context):
                return self.full_stage(
                    input_ids,
                    positions,
                    intermediate_tensors,
                    inputs_embeds,
                    lookback_token_ids,
                )
        # pyrefly: ignore[unbound-name]
        with override_forward_context(encoder_context):
            encoded = self.encoder_stage(
                input_ids,
                positions,
                intermediate_tensors,
                inputs_embeds,
                lookback_token_ids,
            )
        # Match the runner's convention for compiled backends that wrap the
        # model result in a single-element output list.
        if isinstance(encoded, (list, tuple)) and len(encoded) == 1:
            encoded = encoded[0]
        if len(encoded) == 3:
            hidden, pre_mix, encoder_aux = encoded
        else:
            hidden, pre_mix = encoded
            encoder_aux = []
        # pyrefly: ignore[unbound-name]
        if context.dp_metadata is not None and hidden.device.type == "tpu":
            # Host bucket coordination depends only on scheduling metadata.
            # Enqueue the encoder before Gloo waits for other DP replicas.
            synchronize_tensors((hidden, pre_mix, *encoder_aux), wait=False)
        plan = (
            plan_decoder_replay(
                first,
                self._ced_window,
                positions.shape[0],
                self._ced_compile_sizes,
            )
            # pyrefly: ignore[unbound-name]
            if first is not None
            else None
        )
        if context.dp_metadata is not None:
            plan = coordinate_decoder_replay(plan, positions.shape[0])
        if plan is not None and plan.padded_num_tokens == 0:
            # The scheduler ignores logits for incomplete prefills. The
            # encoder has still published every global KV row for this chunk;
            # skip the inter-stage SP all-gather when no decoder replay runs.
            zero_hidden = hidden.new_zeros(
                (positions.shape[0], self.config.hidden_size)
            )
            aux_layers = getattr(self, "aux_hidden_state_layers", ())
            if aux_layers:
                return zero_hidden, [zero_hidden for _ in aux_layers]
            return zero_hidden
        if self._stage_uses_sequence_parallel("encoder"):
            # Outside the compiled stages: the replay plan indexes full rows.
            hidden = upstream.sp_all_gather(hidden)[: positions.shape[0]]
            pre_mix = upstream.sp_all_gather(pre_mix)[: positions.shape[0]]
            if hidden.device.type == "tpu":
                # Materialize the eager inter-stage SP all-gather before
                # slicing and launching the compiled decoder stage so
                # DEFER_AND_FUSE does not fuse both stages across the boundary.
                synchronize_tensors((hidden, pre_mix))

        if plan is None:
            # pyrefly: ignore[unbound-name]
            decoder_metadata = metadata
            decoder_positions, decoder_ids = positions, input_ids
            decoder_hidden, decoder_mix = hidden, pre_mix
            requests = first.seq_lens.shape[0] if first is not None else 1
            replay_starts = positions.new_zeros(requests)
            indices = None
        else:
            num_tokens = positions.shape[0]
            if (
                envs.TPU_DEEPSEEK_V41_CED_IDENTITY_REPLAY
                and plan.padded_num_tokens == num_tokens
                and plan.indices == tuple(range(num_tokens))
            ):
                # Every row replays in place (steady decode): gathering and
                # scattering by the identity only copies rows.
                indices = None
                decoder_positions, decoder_ids = positions, input_ids
                decoder_hidden, decoder_mix = hidden, pre_mix
            else:
                # The extra output row absorbs padded scatter writes. Reusing
                # row zero for padding would overwrite a real request's first
                # result.
                indices = torch.tensor(
                    plan.indices
                    + (num_tokens,) * (plan.padded_num_tokens - len(plan.indices)),
                    dtype=torch.int64,
                    device=positions.device,
                )
                gather = indices.clamp(max=num_tokens - 1)
                decoder_positions = positions[gather]
                decoder_ids = input_ids[gather] if input_ids is not None else None
                decoder_hidden, decoder_mix = hidden[gather], pre_mix[gather]
            bounds = torch.tensor(
                plan.query_start_loc, dtype=torch.int32, device=positions.device
            )
            replay_starts = torch.tensor(
                plan.replay_starts, dtype=positions.dtype, device=positions.device
            )
            decoder_metadata = {
                key: replace(
                    value, input_positions=decoder_positions, query_start_loc=bounds
                )
                # pyrefly: ignore[unbound-name]
                for key, value in metadata.items()
            }
        decoder_context = replace(
            context,
            dp_metadata=(
                replace(
                    context.dp_metadata,
                    num_tokens_across_dp_cpu=torch.full_like(
                        context.dp_metadata.num_tokens_across_dp_cpu,
                        decoder_positions.shape[0],
                    ),
                    local_sizes=None,
                )
                if context.dp_metadata is not None
                else None
            ),
            attn_metadata=decoder_metadata,
            # The decoder stage derives its own padding mask in-graph from
            # `query_start_loc[-1]` (token_padding.local_padding_rows), so this
            # context carries neither an eager mask tensor nor a persistent
            # one: no host allocation and no H2D copy per step. With
            # TPU_MOE_SKIP_PADDED_TOKENS=0 the consumers see no mask either.
            is_padding=None,
            additional_kwargs={
                key: value
                for key, value in context.additional_kwargs.items()
                if key != "token_padding_mask"
            }
            | {"deepseek_v41_replay_starts": replay_starts},
        )
        with override_forward_context(decoder_context):
            output = self.decoder_stage(
                decoder_ids,
                decoder_positions,
                inputs_embeds=decoder_hidden,
                encoder_pre_mix=decoder_mix,
            )
        if isinstance(output, (list, tuple)) and len(output) == 1:
            output = output[0]
        total_rows = positions.shape[0]
        # An identity plan (every row kept, in order, no padding row) leaves
        # the decoder output in original row order: skip the scatter back.
        # The plan itself still fed the decoder its query bounds and replay
        # starts above.
        identity = (
            plan is not None
            and plan.padded_num_tokens == total_rows
            and plan.indices == tuple(range(total_rows))
        )
        if identity:
            # Serving evidence that steady decode takes the scatter-free path.
            logger.info_once("CED decoder replay is identity; skip scatter")
        if indices is None or identity:
            if isinstance(output, (list, tuple)) and len(output) == 2:
                dec_hidden, dec_aux = output
                return dec_hidden, [*encoder_aux, *dec_aux]
            if encoder_aux:
                return output, list(encoder_aux)
            return output
        if isinstance(output, (list, tuple)) and len(output) == 2:
            dec_hidden, dec_aux = output
            return (
                _scatter_decoder_rows(dec_hidden, indices, total_rows),
                [
                    *encoder_aux,
                    *[
                        _scatter_decoder_rows(aux, indices, total_rows)
                        for aux in dec_aux
                    ],
                ],
            )
        if encoder_aux:
            return (
                _scatter_decoder_rows(output, indices, total_rows),
                list(encoder_aux),
            )
        return _scatter_decoder_rows(output, indices, total_rows)

    def _stage_uses_sequence_parallel(self, stage: str) -> bool:
        # Under CED=1, encoder_stage (L0..L19) runs SP while decoder_stage
        # (L20..L39) runs TP on the bounded replay / decode rows.
        return bool(self.use_sequence_parallel and stage != "decoder")

    # Keep the upstream forward order; adapt its Engram metadata access here,
    # alongside attention/compressor adapters, so the runner stays model-neutral.
    def _forward_stage(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: upstream.IntermediateTensors | None,
        inputs_embeds: torch.Tensor | None = None,
        lookback_token_ids: torch.Tensor | None = None,
        *,
        encoder_pre_mix: torch.Tensor | None = None,
        stage: str = "full",
    ) -> torch.Tensor | upstream.IntermediateTensors | tuple[torch.Tensor, ...]:
        start_layer: int = self.start_layer
        end_layer: int = self.end_layer
        if stage == "decoder":
            start_layer = self._ced_boundary
        elif stage == "encoder":
            end_layer = self._ced_boundary
        stage_sp = self._stage_uses_sequence_parallel(stage)
        if stage == "decoder":
            hidden_states = inputs_embeds
        elif upstream.get_pp_group().is_first_rank:
            if inputs_embeds is not None:
                hidden_states = inputs_embeds
            else:
                hidden_states = self.embed_input_ids(input_ids)
        else:
            assert intermediate_tensors is not None
            hidden_states = intermediate_tensors["hidden_states"]

        if self.use_native_mega_moe:
            input_ids = input_ids.to(torch.int64)

        engram_hashes, engram_mask = self._prepare_engram(
            input_ids,
            positions,
            lookback_token_ids,
            stage=stage,
        )
        host_engrams = (
            (self._host_engrams or {})
            if isinstance(self, DeepseekV41Model) and stage != "decoder"
            else {}
        )
        gathered_hashes = (
            gather_dp_engram_hashes(engram_hashes, self._engram_dp_size)
            if host_engrams and engram_hashes is not None
            else None
        )

        full_num_tokens = positions.shape[0]
        if stage_sp:
            # sp_padding_mask slices by the SP chunk under a size-oblivious
            # guard, which lets Dynamo assume chunk >= 2 and then refuse the
            # smallest token bucket at warmup. Guard chunk == 1 explicitly so
            # every bucket specializes consistently.
            tp_size = upstream.get_tensor_model_parallel_world_size()
            sp_chunk = -(-hidden_states.shape[0] // tp_size)
            _ = bool(sp_chunk == 1)
            if (
                upstream.envs.VLLM_MOE_SKIP_PADDING
                and upstream.is_forward_context_available()
                and upstream.get_forward_context().is_padding is not None
            ):
                # A None mask means "no padding"; materializing one in-graph
                # (new_zeros of a symbolic size) fails torch_tpu lowering.
                forward_context = upstream.get_forward_context()
                forward_context.is_padding = upstream.sp_padding_mask(
                    forward_context.is_padding, hidden_states
                )
            hidden_states = upstream.sp_shard(hidden_states)
            input_ids = upstream.sp_shard(input_ids)

        residual, post_mix, res_mix = (None, None, None)
        pre_mix: torch.Tensor | None = encoder_pre_mix
        if stage_sp and pre_mix is not None:
            # CED decoder replay: encoder rows arrive unsharded.
            pre_mix = upstream.sp_shard(pre_mix)
        if not upstream.get_pp_group().is_first_rank:
            assert intermediate_tensors is not None
            pre_mix = intermediate_tensors["pre_mix"]
        # Every layer's post runs inside the next layer's fused pre, so aux
        # hidden states are read back from there instead of recomputed.
        aux_hidden_by_layer: dict[int, torch.Tensor] = {}
        if stage == "decoder" and start_layer in self.aux_hidden_state_layers:
            assert hidden_states is not None
            aux_hidden = _mean_hc_streams(hidden_states)
            if stage_sp:
                aux_hidden = upstream.sp_all_gather(aux_hidden)[:full_num_tokens]
            aux_hidden_by_layer[start_layer] = aux_hidden
        h2d_at: dict[int, list[Engram]] = {}
        if gathered_hashes is not None and isinstance(hidden_states, torch.Tensor):
            for target_idx in sorted(host_engrams):
                eng = host_engrams[target_idx]
                hidden_states = eng.prefetch_host(
                    gathered_hashes[:, eng.layer_hash_index],
                    before=hidden_states,
                )
                if target_idx >= start_layer + 2:
                    h2d_layer = min(target_idx - 1, start_layer + 2)
                    h2d_at.setdefault(h2d_layer, []).append(eng)

        with stage_attention_cache_scope():
            for idx, layer in enumerate(
                islice(self.layers, start_layer, end_layer),
                start=start_layer,
            ):
                if gathered_hashes is not None and isinstance(
                    hidden_states, torch.Tensor
                ):
                    for eng in h2d_at.get(idx, ()):
                        if eng.has_issued_host_prefetch:
                            hidden_states = eng.prefetch_h2d(after=hidden_states)
                    # Fallback if the L0.attn hook was skipped on L0 -> L1.
                    early = host_engrams.get(idx)
                    if (
                        early is not None
                        and idx == start_layer + 1
                        and early.has_issued_host_prefetch
                    ):
                        hidden_states = early.prefetch_h2d(after=hidden_states)
                (
                    hidden_states,
                    residual,
                    post_mix,
                    res_mix,
                    pre_mix,
                    previous_aux,
                ) = layer(
                    hidden_states,
                    positions,
                    input_ids,
                    pre_mix,
                    post_mix,
                    res_mix,
                    residual,
                    engram_hashes,
                    engram_mask,
                    capture_previous_aux=(
                        idx in self.aux_hidden_state_layers and residual is not None
                    ),
                )
                if previous_aux is not None:
                    # idx is the one-based id of the layer whose post this is.
                    if stage_sp:
                        previous_aux = upstream.sp_all_gather(previous_aux)[
                            :full_num_tokens
                        ]
                    aux_hidden_by_layer[idx] = previous_aux
            dangling = [
                idx
                for idx, eng in host_engrams.items()
                if eng.has_pending_host_prefetch
            ]
            if dangling:
                raise RuntimeError(
                    f"Unconsumed Host Engram prefetch states for layers {dangling}"
                )
            if layer is not None:
                # The last layer has no successor to fold its post into.
                hidden_states = post(hidden_states, residual, post_mix, res_mix)
                if (
                    stage != "encoder"
                    and self.end_layer in self.aux_hidden_state_layers
                ):
                    final_aux = _mean_hc_streams(hidden_states)
                    if stage_sp:
                        final_aux = upstream.sp_all_gather(final_aux)[:full_num_tokens]
                    aux_hidden_by_layer[self.end_layer] = final_aux

            if stage == "encoder":
                # Decoder Full-mode global KV depends only on the complete encoder
                # output. Publish it before the host selects the SWA replay rows.
                decoder = self.layers[self._ced_boundary]
                assert pre_mix is not None
                normalized = decoder.attn_norm(collapse(hidden_states, pre_mix))
                decoder.attn.write_encoder_global_kv(
                    normalized, positions, sp_sharded=stage_sp
                )
                encoder_aux = [
                    aux_hidden_by_layer[layer_id]
                    for layer_id in self.aux_hidden_state_layers
                    if layer_id in aux_hidden_by_layer
                ]
                if encoder_aux:
                    return hidden_states, pre_mix, encoder_aux
                return hidden_states, pre_mix

        aux_hidden_states = [
            aux_hidden_by_layer[layer_id]
            for layer_id in self.aux_hidden_state_layers
            if layer_id in aux_hidden_by_layer
        ]

        if not upstream.get_pp_group().is_last_rank:
            return upstream.IntermediateTensors(
                {"hidden_states": hidden_states, "pre_mix": pre_mix}
            )

        # MTP needs full HC states; otherwise collapse and normalize locally
        # before gathering to reduce communication.
        if self._mtp_hidden_buffer is not None:
            if stage_sp:
                hidden_states = upstream.sp_all_gather(hidden_states)[:full_num_tokens]
                pre_mix = upstream.sp_all_gather(pre_mix)[:full_num_tokens]
            num_tokens = hidden_states.shape[0]
            self._mtp_hidden_buffer[:num_tokens].copy_(hidden_states.flatten(1))

        # Collapse the hc copies with the pre-mix from the last layer's FFN
        # mixes — the mix the reference applies via
        # ``last_layer.hc_pre(h, pre_mix)`` (v4.1 has no learned hc_head).
        assert pre_mix is not None
        hidden_states = flat_collapse(hidden_states, pre_mix)
        hidden_states = self.norm(hidden_states)
        if stage_sp and self._mtp_hidden_buffer is None:
            # Without MTP, gather only the collapsed and normalized hidden states.
            hidden_states = upstream.sp_all_gather(hidden_states)[:full_num_tokens]
        if len(aux_hidden_states) > 0:
            return hidden_states, aux_hidden_states
        return hidden_states

    def finalize_mhc_broadcast_weights(self) -> None:
        layers = list(islice(self.layers, self.start_layer, self.end_layer))
        if layers and layers[0].hc_attn_fn.dtype != torch.float32:
            return  # Already packed.
        super().finalize_mhc_broadcast_weights()
        pack_mix_weights(layers)

    def __init__(self, *, vllm_config, prefix=""):
        self.prefix = prefix
        # Read once outside traced code; regions consult it at trace time.
        decode_preparation.configure(envs.TPU_DEEPSEEK_V41_DECODE_FUSION)
        initialize_cache_ops()
        initialize_delayed_mhc()
        initialize_shifted_mhc()
        initialize_mhc_post()
        initialize_flat_collapse()
        initialize_paged_attention()
        with (
            device_hooks(
                upstream,
                _select_dsv4_attn_cls=lambda _: DeepseekV41Attention,
                Engram=Engram,
                NgramHashState=NgramHashState,
                DeepseekV4DecoderLayer=DeepseekV41DecoderLayer,
                DeepseekV4MoE=DeepseekV41MoE,
                _use_sequence_parallel=_use_sequence_parallel,
            ),
            device_hooks(torch.cuda, Stream=lambda: None),
        ):
            super().__init__(vllm_config=vllm_config, prefix=prefix)
        spec_cfg = getattr(vllm_config, "speculative_config", None)
        if spec_cfg is None or getattr(spec_cfg, "method", None) != "mtp":
            # Upstream allocates _mtp_hidden_buffer whenever use_eagle() is
            # True (including dspark). Only deepseek_mtp consumes it.
            self._mtp_hidden_buffer = None
        if self.use_sequence_parallel:
            tp_size = vllm_config.parallel_config.tensor_parallel_size
            sizes = vllm_config.compilation_config.compile_sizes or []
            too_small = sorted(int(s) for s in sizes if 0 < int(s) < 2 * tp_size)
            if too_small:
                # With real weights a 1-token-per-rank bucket halts the TPU
                # core at warmup ([USER] fatal error); >= 2 tokens per rank
                # serves correctly. Root cause not yet isolated.
                raise ValueError(
                    "Sequence parallelism needs every token bucket >= 2 * TP "
                    f"({2 * tp_size}); got {too_small}. Set "
                    "--compilation-config '{\"compile_sizes\": [...]}' accordingly."
                )
            logger.info("DeepSeek V4.1 sequence parallel enabled (TP-sharded tokens)")
        compact_rope_caches(
            (layer.attn for layer in self.layers),
            vllm_config.model_config.max_model_len,
        )
        self._ced_enabled, self._ced_boundary = _ced_config(
            vllm_config, warn_prefix_caching=True, fallback_config=self.config
        )
        self._prefix_replay = prefix_replay_enabled(vllm_config)
        self._ced_window = self.layers[self._ced_boundary].attn.window_size
        self._ced_compile_sizes = tuple(
            n
            for n in (vllm_config.compilation_config.compile_sizes or [])
            if isinstance(n, int)
        )
        if self._ced_enabled:
            if (
                getattr(vllm_config.parallel_config, "prefill_context_parallel_size", 1)
                != 1
            ):
                raise NotImplementedError(
                    "CED bounded replay requires unsharded token rows"
                )
            sources = [
                i
                for i in range(self._ced_boundary, self.end_layer)
                if self.layers[i].attn.compressor is not None
            ]
            if sources != [self._ced_boundary]:
                raise NotImplementedError(
                    "CED requires one decoder KV source at the encoder boundary"
                )
            if any(
                layer.engram is not None for layer in self.layers[self._ced_boundary :]
            ):
                raise NotImplementedError("CED requires Engram layers in the encoder")
            for layer in self.layers[self._ced_boundary :]:
                layer.attn._ced_decoder = True
            self.layers[self._ced_boundary].attn._ced_global_from_encoder = True
            # Separate tags prevent the two backends from sharing a cache
            # namespace. Preserve them when bucket warmup rebuilds wrappers.
            with set_model_tag("v41_encoder"):
                self.encoder_stage = DeepseekV41EncoderStage(
                    owner=self,
                    vllm_config=vllm_config,
                    prefix=f"{prefix}.encoder_stage",
                    compile_tag="v41_encoder",
                )
            self.encoder_stage._compile_prefix = "v41_encoder"
            with set_model_tag("v41_decoder"):
                self.decoder_stage = DeepseekV41DecoderStage(
                    owner=self,
                    vllm_config=vllm_config,
                    prefix=f"{prefix}.decoder_stage",
                    compile_tag="v41_decoder",
                )
            self.decoder_stage._compile_prefix = "v41_decoder"
            logger.info(
                "CED bounded replay enabled: encoder layers=%d, "
                "decoder layers=%d, window=%d",
                self._ced_boundary,
                self.end_layer - self._ced_boundary,
                self._ced_window,
            )
        else:
            self.full_stage = DeepseekV41FullStage(
                owner=self,
                vllm_config=vllm_config,
                prefix=f"{prefix}.full_stage",
            )


class DeepseekV41ForCausalLM(upstream.DeepseekV41LLMForCausalLM):
    model_cls = DeepseekV41Model

    def load_weights(self, weights):
        import gc

        from vllm_torchtpu.worker.tpu_worker import _release_free_host_heap

        loaded = super().load_weights(weights)
        # Reclaim transient Run:AI streamer host staging buffers across all 8
        # local workers before allocating/binding HostRowChannel resources.
        gc.collect()
        _release_free_host_heap()
        # Place HBM Engram copies / scale buffers on device and bind
        # HostRowChannel pinned pages before the KV cache is sized.
        cast(DeepseekV41Model, self.model).publish_engram_tables()
        gc.collect()
        _release_free_host_heap()
        return loaded

    def forward(self, *args, **kwargs):
        # Materialize upstream's persistent history outside the compiled model.
        # Its lazy first-use zeros allocation must not become an operation that
        # vLLM's guard-free graph replays at every decode step.
        if self.model.engram_hash is not None:
            self.model.engram_hash.ensure_cache()
        return super().forward(*args, **kwargs)

    def __init__(self, *, vllm_config, prefix=""):
        # Each node-local Engram DP group owns a complete host table. EP
        # still spans the global DP group when the deployment uses more hosts.
        parallel = vllm_config.parallel_config
        if parallel.pipeline_parallel_size != 1:
            raise NotImplementedError("V4.1 TPU currently requires PP1")
        if parallel.data_parallel_size > 1:
            if (
                parallel.tensor_parallel_size != 1
                or not parallel.enable_expert_parallel
                or not engram_cpu_offload(vllm_config)
            ):
                raise NotImplementedError(
                    "V4.1 TPU DP requires TP1, EP and Engram CPU offload"
                )
            engram_dp_size = upstream.get_engram_dp_size()
            if engram_dp_size <= 1 or parallel.data_parallel_size % engram_dp_size != 0:
                raise NotImplementedError(
                    "V4.1 TPU DP requires node-local Engram groups with size > 1 "
                    "dividing the global DP size; refusing per-rank host tables"
                )
            logger.info_once(
                "V4.1 TPU Engram: node-local DP size=%d, global DP size=%d",
                engram_dp_size,
                parallel.data_parallel_size,
            )
        spec_cfg = getattr(vllm_config, "speculative_config", None)
        if spec_cfg is not None and getattr(spec_cfg, "method", None) not in (
            "dspark",
            "ngram",
            "suffix",
        ):
            raise NotImplementedError(
                f"V4.1 TPU does not support speculative method "
                f"{getattr(spec_cfg, 'method', None)!r}"
            )
        if vllm_config.scheduler_config.async_scheduling:
            from .async_fence import install_lookback_fence

            install_lookback_fence()
        if engram_cpu_offload(vllm_config):
            if getattr(parallel, "tensor_parallel_size", 1) != 1:
                raise NotImplementedError(
                    "V4.1 TPU Engram CPU offload requires TP1: Host channels "
                    "exchange rows over the DP ICI mesh"
                )
            if vllm_config.engram_config is not None:
                vllm_config.engram_config.dp_shared_memory = False
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        # TPU's existing FP8 linear adapter registers weight_scale_inv; the
        # NVIDIA MXFP8 adapter selected by upstream uses weight_scale instead.
        self.hf_to_vllm_mapper = upstream._make_deepseek_v4_weights_mapper(
            getattr(self.config, "expert_dtype", "fp4"), "weight_scale_inv"
        )


class DeepseekV41VLForCausalLM(upstream_vl.DeepseekV41ForCausalLM):
    """Upstream V4.1 vision tower and preprocessing around the TPU text model."""

    def __init__(self, *, vllm_config, prefix=""):
        # TPU's FP8 linear adapter registers weight_scale_inv, as in the text model.
        with device_hooks(
            upstream_vl,
            DeepseekV41LLMForCausalLM=DeepseekV41ForCausalLM,
            _linear_scale_param_name=lambda *_: "weight_scale_inv",
        ):
            super().__init__(vllm_config=vllm_config, prefix=prefix)

    def load_weights(self, weights):
        # Upstream sorts every weight so the language model, which finalizes
        # inside its load_weights, gets one contiguous delegation. Sorting
        # holds the whole checkpoint shard in host memory and defeats the
        # EP-sharded loader's streaming window. Hand the language model its
        # weights as one stream instead, and load the few tower weights after.
        prefix = "language_model."
        rest = []

        def language_weights():
            for name, tensor in self.hf_to_vllm_mapper.apply(weights):
                if name.startswith(prefix):
                    yield name.removeprefix(prefix), tensor
                else:
                    rest.append((name, tensor))

        loaded = {
            prefix + name
            for name in self.language_model.load_weights(language_weights())
        }
        loaded |= AutoWeightsLoader(self).load_weights(rest)
        self._weights_finalized = True
        return loaded

    def get_encoder_cudagraph_config(self) -> EncoderCudaGraphConfig:
        # Upstream rejects the TORCH_SDPA ViT backend it resolves on TPU, but
        # TPU runs MMEncoderAttention through the Pallas forward_oot. Default
        # zero padding of cu_seqlens is safe for its segment ids: trailing
        # zeros shift every id equally and padding rows keep their own id.
        return EncoderCudaGraphConfig(
            modalities=["image"],
            buffer_keys=[
                "patches",
                "vit_cos",
                "vit_sin",
                "cu_seqlens",
                "max_seqlen",
                "merge_idx",
                "merge_mask",
            ],
            out_hidden_size=self.config.hidden_size,
        )
