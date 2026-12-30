# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DSpark draft model for DeepSeek-V4.1 on TPU."""

import re
from collections.abc import Iterable
from typing import cast

import torch
import torch.nn as nn
import torch.nn.functional as F
from vllm.config import VllmConfig, get_current_vllm_config
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
)
from vllm.model_executor.layers.fused_moe import (
    fused_moe_make_expert_params_mapping,
)
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.models.qwen3_dspark import (
    DSparkConfidenceHead,
    DSparkMarkovHead,
)
from vllm.model_executor.models.utils import maybe_prefix
from vllm.models.deepseek_v41.nvidia import model as upstream

from vllm_torchtpu import envs
from vllm_torchtpu.layers.adapter.fused_moe_ep import mark_dspark_draft_moe
from vllm_torchtpu.layers.adapter.quantization.deepseek_v41 import DeepseekV41MoE
from vllm_torchtpu.layers.core import table_lookup
from vllm_torchtpu.logger import init_logger

from ..common import fp8_head, vocab_parallel_head
from ..common.mhc import (
    collapse,
    initialize_delayed_mhc,
    initialize_mhc_post,
    pack_mix_weights,
    post,
)
from . import csa2_adapter
from .attention import (
    DeepseekV41Attention,
    _cache_slots,
    _insert,
    _token_requests,
    stage_attention_cache_scope,
)
from .attention_kernels import initialize_paged_attention
from .cache import initialize_cache_ops
from .engram import Engram, NgramHashState
from .model import DeepseekV41DecoderLayer
from .ops import compact_rope_caches, device_hooks

logger = init_logger(__name__)

_EXPERT_SCALE_RE = re.compile(r"\.experts\.\d+\.w[123]\.scale$")


def get_dspark_swa_index_width(window_size: int, dspark_block_size: int) -> int:
    """Padded 64-aligned SWA key width covering window_size + dspark_block_size."""
    return -(-(window_size + dspark_block_size) // 64) * 64


def _remap_dspark_name(name: str, *, enable_confidence_head: bool = True) -> str | None:
    """Map a checkpoint ``mtp.{i}.*`` name to this model's parameter path.

    Returns None for non-mtp weights (owned by the target model).
    """
    m = re.match(r"mtp\.(\d+)\.(.*)", name)
    if m is None:
        return None
    stage = int(m.group(1))
    rest = m.group(2)
    if rest.startswith("confidence_head.") and not enable_confidence_head:
        return None
    if rest.startswith("markov_head.embed."):
        return "model.markov_head.markov_w1." + rest.removeprefix("markov_head.embed.")
    if rest.startswith("markov_head.head."):
        return "model.markov_head.markov_w2." + rest.removeprefix("markov_head.head.")
    head_prefixes = (
        "norm.",
        "markov_head.",
        "confidence_head.",
    )
    if rest.startswith(("main_proj.", "main_norm.")) or rest.startswith(head_prefixes):
        return f"model.{rest}"
    if rest.endswith("ffn.gate.bias_vl"):
        rest = rest.removesuffix("ffn.gate.bias_vl") + "ffn.gate.bias"
    return f"model.layers.{stage}.{rest}"


def _context_kv(
    attn: DeepseekV41Attention, x: torch.Tensor, positions: torch.Tensor
) -> torch.Tensor:
    """One draft layer's normalized, rotated context KV rows."""
    if attn._fused_preprocess:
        # KV only: skips the qr columns, their norm and projection.
        return attn._qa_kv_norm_rope(x, positions, emit_qr=False)
    _, _, kv = attn._split_qkv_and_norm(attn._fused_wqa_wkv_gemm(x))
    return attn._rotate(kv, positions)


def _insert_context_kv(
    attn: DeepseekV41Attention,
    kv: torch.Tensor,
    positions: torch.Tensor,
    metadata,
) -> None:
    """Write rotated context KV rows into one draft layer's SWA cache."""
    swa_cache = attn.swa_cache_layer.kv_cache
    if metadata is None or not swa_cache.numel():
        return
    if isinstance(metadata, torch.Tensor):
        swa_slots = metadata
        swa_valid = swa_slots >= 0
    else:
        swa_slots = _cache_slots(swa_cache, metadata, positions)
        if metadata.seq_lens.numel() > 0:
            requests = _token_requests(metadata, positions).clamp(
                max=metadata.seq_lens.shape[0] - 1
            )
            offsets = (
                positions
                - table_lookup.take(metadata.seq_lens, requests)
                + attn.window_size
            )
            swa_valid = (swa_slots >= 0) & (offsets >= 0) & (offsets < attn.window_size)
        else:
            swa_valid = swa_slots >= 0
    _insert(swa_cache, swa_slots, kv, swa_valid)


class DSparkDeepseekV41Model(nn.Module):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        initialize_cache_ops()
        initialize_delayed_mhc()
        initialize_mhc_post()
        from .dspark_sampling import initialize_collapse

        self._boundary_collapse = initialize_collapse()

        initialize_paged_attention()

        assert vllm_config.speculative_config is not None
        config = vllm_config.speculative_config.draft_model_config.hf_config
        self.config = config
        self.hidden_size = config.hidden_size
        self.hc_mult = config.hc_mult
        self.hc_eps = config.hc_eps
        self.rms_norm_eps = config.rms_norm_eps
        self.num_hidden_layers = config.num_hidden_layers
        # Resolved from the checkpoint's spelling by `normalize_draft_config`.
        self.mask_token_id = getattr(config, "dflash_config", {}).get("mask_token_id")
        self.target_layer_ids = tuple(config.dspark_target_layer_ids)
        self.num_dspark_layers = (
            getattr(config, "n_mtp_layers", None)
            or getattr(config, "num_nextn_predict_layers", None)
            or 3
        )

        # Aliased to the target's embedding by the proposer's sharing utility
        # after load (has_own_embed_tokens=False).
        self.embed_tokens: nn.Module | None = None

        self.main_proj = ReplicatedLinear(
            config.hidden_size * len(self.target_layer_ids),
            config.hidden_size,
            bias=False,
            return_bias=False,
            quant_config=vllm_config.quant_config,
            prefix=maybe_prefix(prefix, "main_proj"),
        )
        self.main_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        self.topk_indices_buffer = torch.empty(
            vllm_config.scheduler_config.max_num_batched_tokens,
            config.index_topk,
            dtype=torch.int32,
        )

        current_vllm_config = get_current_vllm_config()
        with (
            device_hooks(
                upstream,
                _select_dsv4_attn_cls=lambda _: DeepseekV41Attention,
                Engram=Engram,
                NgramHashState=NgramHashState,
                DeepseekV4DecoderLayer=DeepseekV41DecoderLayer,
                DeepseekV4MoE=DeepseekV41MoE,
                _use_sequence_parallel=lambda _: False,
            ),
            device_hooks(torch.cuda, Stream=lambda: None),
        ):
            self.layers = nn.ModuleList(
                [
                    DeepseekV41DecoderLayer(
                        current_vllm_config,
                        prefix=maybe_prefix(
                            prefix, f"layers.{self.num_hidden_layers + i}"
                        ),
                        topk_indices_buffer=self.topk_indices_buffer,
                    )
                    for i in range(self.num_dspark_layers)
                ]
            )

        dspark_block_size = (
            getattr(config, "dspark_block_size", None)
            or getattr(config, "block_size", None)
            or vllm_config.speculative_config.num_speculative_tokens
        )
        max_block_rows = vllm_config.speculative_config.num_speculative_tokens + 1
        for layer in cast(Iterable[DeepseekV41DecoderLayer], self.layers):
            if max_block_rows > layer.attn.window_size:
                raise ValueError(
                    f"DSpark draft block of up to {max_block_rows} rows "
                    f"exceeds the DSV4.1 sliding window ({layer.attn.window_size})."
                )
            if layer.attn._csa2 and max_block_rows > 64:
                raise ValueError("CSA2 supports DSpark blocks of at most 64 queries")
            layer.attn.non_causal_multi_token_decode = True
            layer.attn.dspark_block_size = int(dspark_block_size)
            # Large draft batches have TensorCore work to hide the SparseCore
            # row fetch behind (`ROPE_ROWS_SPARSE_CORE_MIN`).
            layer.attn.rope_rows_on_sparse_core = True
            # The draft program's only SparseCore work at decode buckets is
            # its three SWA publishes: on the TensorCore it pays no SparseCore
            # program start and drain.
            layer.attn.small_swa_publish_on_tensorcore = True
            mark_dspark_draft_moe(layer.ffn.experts)

        compact_rope_caches(
            (layer.attn for layer in self.layers),
            vllm_config.model_config.max_model_len,
        )

        # V4.1 collapses hyper-connections with the last layer's FFN pre-mix
        # instead of a learned hc_head.
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        draft_vocab_size = (
            getattr(config, "draft_vocab_size", None) or config.vocab_size
        )
        self.markov_head = DSparkMarkovHead(
            config.vocab_size,
            draft_vocab_size,
            config.dspark_markov_rank,
            prefix=maybe_prefix(prefix, "markov_head"),
        )
        self.confidence_head: DSparkConfidenceHead | None = None
        if getattr(config, "enable_confidence_head", True):
            self.confidence_head = DSparkConfidenceHead(
                config.hidden_size + config.dspark_markov_rank,
                prefix=maybe_prefix(prefix, "confidence_head"),
            )

    def finalize_mhc_broadcast_weights(self) -> None:
        layers = list(self.layers)
        if layers and layers[0].hc_attn_fn.dtype != torch.float32:
            return
        pack_mix_weights(layers)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        assert self.embed_tokens is not None
        return self.embed_tokens(input_ids)

    def _embed_draft_rows(self, input_ids: torch.Tensor) -> torch.Tensor:
        """``embed_input_ids`` of draft blocks, all but one row of each the
        mask token.

        A gather that reads one HBM row 128 times queues on that row's
        channels (160 rows: 18.3 us, where 128 distinct rows take 5.4), so the
        mask row is read once and the masked rows fetch distinct ids.
        """
        if self.mask_token_id is None:
            return self.embed_input_ids(input_ids)
        masked = input_ids == self.mask_token_id
        distinct = torch.arange(
            input_ids.shape[0], dtype=input_ids.dtype, device=input_ids.device
        )
        rows = self.embed_input_ids(torch.where(masked, distinct, input_ids))
        mask_row = self.embed_input_ids(
            torch.full_like(input_ids[:1], self.mask_token_id)
        )
        return torch.where(masked.unsqueeze(1), mask_row, rows)

    def combine_hidden_states(self, aux_hidden_states: torch.Tensor) -> torch.Tensor:
        """main_x = main_norm(main_proj(concat of target aux hidden states))."""
        return self.main_norm(self.main_proj(aux_hidden_states))

    def get_draft_attn_causal(self) -> list[bool]:
        return [False] * len(self.layers)

    def get_draft_kv_cache_layer_names(self) -> list[str]:
        return [
            layer.attn.swa_cache_layer.prefix
            for layer in cast(Iterable[DeepseekV41DecoderLayer], self.layers)
        ]

    def precompute_and_store_context_kv(
        self,
        target_hidden_states: torch.Tensor,
        positions: torch.Tensor,
        metadata: tuple | list | None = None,
    ) -> torch.Tensor:
        """Insert the sliding-window context KV for every draft layer."""
        if target_hidden_states.shape[-1] != self.config.hidden_size:
            main_x = self.combine_hidden_states(target_hidden_states)
        else:
            main_x = target_hidden_states
        # Draft layers share positions and block tables: compute their RoPE
        # rows and cache slots once, as a target stage does.
        with stage_attention_cache_scope():
            for i, layer in enumerate(
                cast(Iterable[DeepseekV41DecoderLayer], self.layers)
            ):
                attn = layer.attn
                layer_md = None if metadata is None else metadata[i]
                _insert_context_kv(
                    attn, _context_kv(attn, main_x, positions), positions, layer_md
                )
        return main_x

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if inputs_embeds is None:
            inputs_embeds = self._embed_draft_rows(input_ids)
        hidden_states = inputs_embeds.unsqueeze(-2).repeat(1, self.hc_mult, 1)

        residual = post_mix = res_mix = pre_mix = None
        with stage_attention_cache_scope():
            for layer in self.layers:
                hidden_states, residual, post_mix, res_mix, pre_mix, _ = layer(
                    hidden_states,
                    positions,
                    input_ids,
                    pre_mix,
                    post_mix,
                    res_mix,
                    residual,
                )
        hidden_states = post(hidden_states, residual, post_mix, res_mix)
        assert pre_mix is not None
        if (
            hidden_states.device.type == "tpu"
            and hidden_states.shape[1] == 4
            and hidden_states.dtype == torch.bfloat16
            and pre_mix.dtype == torch.float32
        ):
            return self._boundary_collapse(hidden_states.flatten(1), pre_mix)
        return collapse(hidden_states, pre_mix)


class DSparkDeepseekV41ForCausalLM(nn.Module):
    """Registry entry for ``architectures=["DSparkV41DraftModel"]`` on TPU."""

    # Its MoE layers use EP even when the draft itself has TP=1.
    requires_dp_collective_pairing = True
    has_own_embed_tokens = False
    has_own_lm_head = False
    owns_context_kv = True
    draft_id_to_target_id = None

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        assert vllm_config.speculative_config is not None
        self.draft_model_config = vllm_config.speculative_config.draft_model_config
        self.config = self.draft_model_config.hf_config
        self.quant_config = vllm_config.quant_config
        # TPU FP8 linear adapters register weight_scale_inv.
        self.linear_scale_name = "weight_scale_inv"
        self.pad_shared_expert = (
            getattr(self.quant_config, "weight_block_size", None) is not None
        )
        self.model = DSparkDeepseekV41Model(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )
        # Aliased to the target's lm_head by the proposer's sharing utility.
        self.lm_head: nn.Module | None = None
        self.logits_processor = LogitsProcessor(self.config.vocab_size)
        # The target's vocab-parallel heads (`prepare_tpu_draft_sampler`).
        self._vocab_parallel = None
        self._gumbel_drafts = None
        self._logits_head_paired = False

    # --- Hooks consumed by DFlashProposer / DSparkProposer -----------------

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def combine_hidden_states(self, aux_hidden_states: torch.Tensor) -> torch.Tensor:
        return self.model.combine_hidden_states(aux_hidden_states)

    def get_draft_attn_causal(self) -> list[bool]:
        return self.model.get_draft_attn_causal()

    def get_draft_kv_cache_layer_names(self) -> list[str]:
        return self.model.get_draft_kv_cache_layer_names()

    @property
    def context_window(self) -> int:
        """Trailing context rows a draft forward reads: all its KV is SWA."""
        return max(layer.attn.window_size for layer in self.model.layers)

    def precompute_and_store_context_kv(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        metadata: tuple | list | None = None,
    ) -> torch.Tensor:
        return self.model.precompute_and_store_context_kv(
            hidden_states, positions, metadata
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.model(input_ids, positions, inputs_embeds)

    def prepare_tpu_draft_sampler(
        self, *, tp_size: int, block_size: int, sample_from_anchor: bool
    ):
        """Prepare fused sampling after the target LM weight is shared.

        None means the proposer retains its ordinary logits/Markov path.
        The returned sampler may also return None for an unsupported bucket.
        """
        from vllm_torchtpu.kernels.logits_head import is_supported_shape
        from vllm_torchtpu.kernels.markov_sampling import slot_rows

        from . import vocab_parallel
        from .dspark_sampling import (
            initialize_gumbel_drafts,
            initialize_logits_head,
            initialize_samples,
        )

        self._decode_samples = None
        self._decode_logits = None
        self._gumbel_drafts = None
        self._vocab_parallel = None
        self._slot_rows = slot_rows
        self._pallas_logits_shape = is_supported_shape
        if not (tp_size == 1 and sample_from_anchor and block_size == 5):
            return None
        assert self.lm_head is not None
        markov = self.model.markov_head
        markov_fits = all(
            head.weight.shape == (129280, 256) and head.weight.dtype == torch.bfloat16
            for head in (markov.markov_w1, markov.markov_w2)
        )
        if markov_fits:
            self._gumbel_drafts = initialize_gumbel_drafts()
        if vocab_parallel_head.is_vocab_parallel(self.lm_head):
            if envs.TPU_DEEPSEEK_V41_DRAFT_VP_PICKS:
                return self._prepare_vocab_parallel_picks(block_size)
            # The shared head holds only this rank's vocab rows: the fused
            # sampler's full-vocab Pallas head cannot read it. Draft logits go
            # through compute_logits, which runs the vocab-parallel head.
            logger.info(
                "DSpark draft head: vocab-parallel, weight %s of vocab %d; "
                "fused draft sampler off",
                tuple(self.lm_head.weight.shape),
                self.lm_head.vocab_parallel_vocab,
            )
            return None
        weight = cast(torch.Tensor, self.lm_head.weight)
        if not (
            markov_fits
            and weight.shape == (129280, 5120)
            and weight.dtype == torch.bfloat16
        ):
            return None
        self._decode_samples = initialize_samples()
        if envs.TPU_DEEPSEEK_V41_DSPARK_PALLAS_LOGITS:
            self._decode_logits = initialize_logits_head()
        # The target built them on its LM head, which this draft shares.
        self._vocab_parallel = vocab_parallel.heads()
        if self._vocab_parallel is not None:
            self._vocab_parallel.enable_dspark(markov.markov_w2.weight)
        return self._sample_decode

    def _prepare_vocab_parallel_picks(self, block_size: int):
        """Greedy picks on this rank's vocab slice; no full-vocab logits."""
        from vllm_torchtpu.distributed.ep_mesh import ep_device_ids, ep_mesh_index

        assert self.lm_head is not None
        markov = self.model.markov_head
        ids = ep_device_ids()
        # The vocab-parallel head exists only with EP over 2 or more ranks.
        assert ids is not None
        world = len(ids)
        vocab = self.lm_head.vocab_parallel_vocab
        shard = vocab // world
        rank = ep_mesh_index()
        # This rank's rows of markov_w2, the slice its picks score.
        self._vp_markov_w2 = markov.markov_w2.weight.data[
            rank * shard : (rank + 1) * shard
        ].clone()
        # The rank as a per-device input of the op, which cannot use axis_index.
        self._vp_rank = torch.full(
            (1,), rank, dtype=torch.int32, device=self._vp_markov_w2.device
        )
        self._vp_picks = vocab_parallel_head.build_picks_op(
            world, vocab, self.lm_head.weight.shape[1], block_size
        )
        logger.info(
            "DSpark draft picks: on the vocab slice, rank %d of %d, markov_w2 rows %s",
            rank,
            world,
            tuple(self._vp_markov_w2.shape),
        )
        return self._sample_vocab_parallel

    def _sample_vocab_parallel(
        self, hidden: torch.Tensor, input_ids: torch.Tensor, block_size: int
    ) -> torch.Tensor | None:
        rows = hidden.shape[0]
        assert self.lm_head is not None
        anchors = input_ids[:rows].view(rows // block_size, block_size)[:, 0]
        tokens = self._vp_picks(
            self.model.norm(hidden).to(torch.bfloat16),
            self.lm_head.weight,
            self.model.markov_head.markov_w1.weight,
            self._vp_markov_w2,
            anchors.to(torch.int32),
            self._vp_rank,
        )
        return tokens.to(torch.int64)

    def _sample_decode(
        self, hidden: torch.Tensor, input_ids: torch.Tensor, block_size: int
    ) -> torch.Tensor | None:
        rows, width = hidden.shape
        if (
            width != 5120
            or rows % block_size
            or hidden.dtype != torch.bfloat16
            or block_size != 5
        ):
            return None
        num_reqs = rows // block_size
        # Slot-major rows.
        slot_hidden = hidden.view(num_reqs, block_size, width).transpose(0, 1)
        anchors = input_ids[:rows].view(num_reqs, block_size)[:, 0]
        markov = self.model.markov_head
        heads = self._vocab_parallel
        # The proposer pads draft rows to the step's DP-wide request count, so
        # every rank takes this branch together, as the heads' collectives need.
        if heads is not None and heads.supports_dspark(num_reqs, block_size):
            return heads.dspark_samples(
                self.model.norm(slot_hidden.reshape(rows, width)),
                anchors,
                markov.markov_w1.weight,
            ).to(torch.int64)
        slot_reqs = self._slot_rows(num_reqs)
        if slot_reqs is None:
            return None
        # Each slot zero-padded to the kernel's request rows.
        if slot_reqs != num_reqs:
            slot_hidden = F.pad(slot_hidden, (0, 0, 0, slot_reqs - num_reqs))
            anchors = F.pad(anchors, (0, slot_reqs - num_reqs))
        padded_rows = block_size * slot_reqs
        slot_hidden = slot_hidden.reshape(padded_rows, width)
        assert self.lm_head is not None
        if self._decode_logits is not None and self._pallas_logits_shape(
            padded_rows, tuple(self.lm_head.weight.shape)
        ):
            logits = self._decode_logits(
                self.model.norm(slot_hidden), self.lm_head.weight
            )
        else:
            logits = self.compute_logits(slot_hidden)
        if logits.shape != (padded_rows, 129280) or logits.dtype != torch.bfloat16:
            return None
        assert self._decode_samples is not None
        tokens = self._decode_samples(
            logits,
            markov.markov_w1.weight,
            markov.markov_w2.weight,
            anchors,
        )
        return tokens if slot_reqs == num_reqs else tokens[:num_reqs]

    def gumbel_drafts(
        self,
        logits: torch.Tensor,
        anchors: torch.Tensor,
        temperatures: torch.Tensor,
        q_temperatures: torch.Tensor,
        state: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
        """The proposer's sampled drafts of slot-major base ``logits`` in one
        kernel (`dspark_sampling.gumbel_drafts`): the int32 drafts, their bf16
        q rows, their log q and the next Gumbel state; None for a shape it
        does not take."""
        from vllm_torchtpu.kernels.markov_sampling import GUMBEL_ROWS

        if (
            self._gumbel_drafts is None
            or anchors.shape[0] not in GUMBEL_ROWS
            or logits.dtype != torch.bfloat16
        ):
            return None
        markov = self.model.markov_head
        return self._gumbel_drafts(
            logits,
            markov.markov_w1.weight,
            markov.markov_w2.weight,
            anchors.to(torch.int32),
            temperatures,
            q_temperatures,
            state,
        )

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Base logits U_k = lm_head(norm(head_hidden))."""
        assert self.lm_head is not None
        if vocab_parallel_head.is_vocab_parallel(self.lm_head):
            return vocab_parallel_head.logits(
                self.lm_head, self.model.norm(hidden_states)
            )
        if fp8_head.is_fp8(self.lm_head):
            return fp8_head.logits(
                self.lm_head,
                self.model.norm(hidden_states),
                paired=self._logits_head_paired,
            )
        return self.logits_processor(self.lm_head, self.model.norm(hidden_states))

    def pair_logits_head(self) -> None:
        """TPU_DEEPSEEK_V41_DSPARK_LOGITS_CHIP_SPLIT: split the draft logits'
        LM head with the chip-mate, which runs every draft forward at the same
        shape (the draft's MoE collectives already need that)."""
        fp8_head.pair(self.lm_head, csa2_adapter.chip_pair_ids())
        self._logits_head_paired = True

    def compute_draft_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.compute_logits(hidden_states)

    def map_draft_to_target(self, draft_ids: torch.Tensor) -> torch.Tensor:
        return draft_ids

    def markov_embed(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.model.markov_head.embed(token_ids)

    def markov_bias(self, markov_embed: torch.Tensor) -> torch.Tensor:
        return self.model.markov_head.bias(markov_embed, self.logits_processor)

    def compute_confidence(
        self, head_hidden: torch.Tensor, markov_embed: torch.Tensor
    ) -> torch.Tensor:
        assert self.model.confidence_head is not None
        return torch.sigmoid(self.model.confidence_head(head_hidden, markov_embed))

    # --- Weight loading -----------------------------------------------------

    def should_load_weight(self, name: str) -> bool:
        """Let the streaming loader reject unused tensors before reading them."""
        return self._remap_dspark_name(name) is not None

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """Load the ``mtp.{0,1,2}.*`` draft weights from the target checkpoint."""
        first_layer = self.model.layers[0]
        use_native_mega_moe = first_layer.ffn.use_native_mega_moe
        n_draft_experts = (
            getattr(self.config, "dspark_n_routed_experts", 0)
            or self.config.n_routed_experts
        )
        if use_native_mega_moe:
            expert_mapping = upstream.make_deepseek_v4_expert_params_mapping(
                n_draft_experts
            )
        else:
            expert_mapping = fused_moe_make_expert_params_mapping(
                self,
                ckpt_gate_proj_name="w1",
                ckpt_down_proj_name="w2",
                ckpt_up_proj_name="w3",
                num_experts=n_draft_experts,
            )
        expert_scale_suffix = (
            ".weight_scale"
            if getattr(self.config, "expert_dtype", "fp4") == "fp4"
            else ".weight_scale_inv"
        )

        stacked_params_mapping = [
            ("gate_up_proj", "w1", 0),
            ("gate_up_proj", "w3", 1),
            ("attn.fused_wqa_wkv", "attn.wq_a", 0),
            ("attn.fused_wqa_wkv", "attn.wkv", 1),
        ]

        params_dict = dict(self.named_parameters())
        loaded_params: set[str] = set()
        loaded_confidence_head = False

        tp_size = get_tensor_model_parallel_world_size()
        tp_rank = get_tensor_model_parallel_rank()
        n_local_head = self.config.num_attention_heads // tp_size
        head_start = n_local_head * tp_rank
        head_end = n_local_head * (tp_rank + 1)

        for name, loaded_weight in weights:
            mapped = self._remap_dspark_name(name)
            if mapped is None:
                continue
            name = mapped
            if "confidence_head." in name:
                loaded_confidence_head = True

            if name.endswith(".scale"):
                suffix = (
                    expert_scale_suffix
                    if _EXPERT_SCALE_RE.search(name)
                    else f".{self.linear_scale_name}"
                )
                name = name.removesuffix(".scale") + suffix
            if ".shared_experts.w2" in name:
                name = name.replace(".shared_experts.w2", ".shared_experts.down_proj")
            if self.pad_shared_expert and ".shared_experts." in name:
                loaded_weight = upstream.DeepseekV4Model._pad_shared_expert_weight(
                    self.quant_config, name, loaded_weight
                )

            if ".experts." in name:
                if (
                    "weight_scale" in name
                    and loaded_weight.dtype == torch.float8_e8m0fnu
                ):
                    loaded_weight = loaded_weight.view(torch.uint8)
                for param_name, weight_name, expert_id, shard_id in expert_mapping:
                    if weight_name not in name:
                        continue
                    name_mapped = name.replace(weight_name, param_name)
                    param = params_dict[name_mapped]
                    success = param.weight_loader(
                        param,
                        loaded_weight,
                        name_mapped,
                        shard_id=shard_id,
                        expert_id=expert_id,
                        return_success=True,
                    )
                    if success:
                        loaded_params.add(name_mapped)
                        break
                continue

            is_layer_param = name.startswith("model.layers.")
            for param_name, weight_name, stacked_shard_id in stacked_params_mapping:
                if not is_layer_param or weight_name not in name:
                    continue
                name = name.replace(weight_name, param_name)
                param = params_dict[name]
                param.weight_loader(param, loaded_weight, stacked_shard_id)
                loaded_params.add(name)
                break
            else:
                if "attn_sink" in name:
                    narrow = loaded_weight[head_start:head_end]
                    params_dict[name].data[: narrow.shape[0]].copy_(narrow)
                    loaded_params.add(name)
                    continue
                if name.endswith(".ffn.gate.bias"):
                    name = name.replace(
                        ".ffn.gate.bias", ".ffn.gate.e_score_correction_bias"
                    )
                param = params_dict[name]
                weight_loader = getattr(param, "weight_loader", default_weight_loader)
                weight_loader(param, loaded_weight)
                loaded_params.add(name)

        if self.model.confidence_head is not None and not loaded_confidence_head:
            self.model.confidence_head = None
        self.process_weights_after_loading()
        logger.info_once(
            "DSpark V4.1 draft model loaded: %d params", len(loaded_params)
        )
        return loaded_params

    def process_weights_after_loading(self) -> None:
        for layer in self.model.layers:
            layer.ffn.finalize_mega_moe_weights()
        self.model.finalize_mhc_broadcast_weights()
        if self._vocab_parallel is not None:  # A reload: the slice is a copy.
            self._vocab_parallel.enable_dspark(self.model.markov_head.markov_w2.weight)

    def _remap_dspark_name(self, name: str) -> str | None:
        return _remap_dspark_name(
            name, enable_confidence_head=self.model.confidence_head is not None
        )
