# SPDX-License-Identifier: Apache-2.0
"""Model-local QSA, BF16 checkpoint loading and explicit typed cache binding."""

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from functools import partial
from typing import cast

import torch
from torch import nn
from vllm.distributed import tensor_model_parallel_all_reduce
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.attention.attention import set_default_quant_scales
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.model_executor.layers.layernorm import GemmaRMSNorm
from vllm.model_executor.layers.linear import ColumnParallelLinear, ReplicatedLinear
from vllm.model_executor.layers.rotary_embedding import RotaryEmbedding
from vllm.model_executor.parameter import BasevLLMParameter
from vllm.utils.torch_utils import set_default_torch_dtype
from vllm.v1.attention.backend import AttentionBackend, MultipleOf
from vllm.v1.kv_cache_interface import (
    CircularBufferSpec,
    FullAttentionSpec,
    KVCacheSpec,
    MLAAttentionSpec,
    get_kv_quant_mode,
)

from vllm_torchtpu import envs
from vllm_torchtpu import envs as vllm_torchtpu_envs
from vllm_torchtpu.layers.adapter.attention import PallasAttentionBackend
from vllm_torchtpu.layers.adapter.custom_ops.qsa_op import build_qsa_op
from vllm_torchtpu.layers.adapter.custom_ops.rows_update_op import update_rows_
from vllm_torchtpu.layers.core.attention_metadata import AttentionMetadata
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

# q38 BLSTACK-IDX: one row-shard bind line per process (every TP rank logs its own).
_Q38_ROWSHARD_LOGGED = False

# VLLM_TPU_QSA_SHARED_RANK_OPERAND: the rank operands of this process's QSA
# layers by (kind, value, device). Every layer of a kind holds the same value on
# a device, so one tensor serves them all: the traced graph takes it as one
# parameter, and XLA can merge the per-layer metadata computed from it.
_RANK_OPERANDS: dict[tuple[str, int, str], torch.Tensor] = {}


def rank_operand(kind: str, value: int, device) -> torch.Tensor:
    """Makes the s32[1] rank operand a QSA layer registers as a buffer."""
    t = torch.full((1,), value, dtype=torch.int32, device=device)
    if not envs.VLLM_TPU_QSA_SHARED_RANK_OPERAND:
        return t
    return _RANK_OPERANDS.setdefault((kind, int(value), str(t.device)), t)


def _log_row_shard_bind(tp_rank: int, tp_size: int, dcp: int, min_rows: int) -> None:
    global _Q38_ROWSHARD_LOGGED
    if _Q38_ROWSHARD_LOGGED:
        return
    _Q38_ROWSHARD_LOGGED = True
    logger.info(
        "q38 BLSTACK-IDX compressed-DCP row shard: on (TP rank %d of %d, DCP %d, row shard "
        "%d of %d, min rows %d; VLLM_TPU_QSA_COMPRESSED_DCP_ROW_SHARD)",
        tp_rank,
        tp_size,
        dcp,
        tp_rank // dcp,
        tp_size // dcp,
        min_rows,
    )


def compressed_row_shard_applies(
    tokens: int, slots: int, shards: int, max_query_len: int, min_rows: int = 0
) -> bool:
    """q38 BLSTACK-IDX: whether a graph of ``tokens`` rows over ``slots``
    request slots takes the row-sharded owned-group indexer
    (VLLM_TPU_QSA_COMPRESSED_DCP_ROW_SHARD): decode / verify-shaped (at most
    ``max_query_len`` rows per slot, the decode indexer's own routing in
    ``select_blocks``), ``tokens`` divisible by the ``shards`` (TP / DCP), and
    at least ``min_rows`` (0 = no gate). Static per graph."""
    return (
        shards > 1
        and tokens % shards == 0
        and tokens <= slots * max_query_len
        and tokens >= min_rows
    )


@dataclass(frozen=True)
class QSAMetadata:
    """The model adapter supplies one shared ragged geometry and group-native pages.

    ``context_lens`` is the logical length BEFORE this chunk, independent of
    the RoPE ``positions`` argument.
    Padded requests use state_slots=-1 and
    repeated query offsets. Stable slots are neither batch rows nor page IDs.
    Admission establishes <=8192 tokens/step and context within the model
    position capacity. RoPE covers [0, max_model_len). All real/scratch cache
    owners must be bound before forward.
    """

    query_start_loc: torch.Tensor
    context_lens: torch.Tensor
    state_slots: torch.Tensor
    main_block_table: torch.Tensor
    compressed_block_table: torch.Tensor


def make_rope_cache(max_positions: int, *, rotary_dim: int, theta: float):
    """BF16 cos/sin rows, padded to TPU's 128-column gather alignment."""
    # Match upstream RoPE frequencies on CPU before moving the BF16 cache.
    with torch.device("cpu"):
        rotary = RotaryEmbedding(
            head_size=rotary_dim,
            rotary_dim=rotary_dim,
            max_position_embeddings=max_positions,
            base=theta,
            is_neox_style=True,
            dtype=torch.bfloat16,
        )
        cache = rotary.cos_sin_cache
        return torch.nn.functional.pad(cache, (0, (-rotary_dim) % 128))


QSA_BLOCK_SIZE = 128


def get_qsa_cache_specs(config, tp_size, cache_dtype):
    """Pure planner contract; model admission validates this geometry once."""
    fp8 = cache_dtype in ("fp8", "fp8_e4m3")
    head_dim = int(config.head_dim)
    index_dim = int(config.indexer_head_dim)
    ratio = int(config.indexer_compress_ratio)
    ring_rows = (ratio + 7) // 8 * 8
    # 8192 B/slot covers the observed T(2,128)/T(8,128) tag layouts for
    # 2..65 slots. Retain that placement allowance and budget larger raw
    # payloads explicitly; actual TPU allocation remains independently checked.
    ring_bytes = max(8192, ring_rows * (((index_dim + 127) // 128 * 128) * 2 + 8))
    main = FullAttentionSpec(
        block_size=QSA_BLOCK_SIZE,
        num_kv_heads=max(int(config.num_key_value_heads) // tp_size, 1),
        head_size=head_dim,
        dtype=torch.float8_e4m3fn if fp8 else torch.bfloat16,
        kv_quant_mode=get_kv_quant_mode(cache_dtype),
    )
    auxiliary = {
        "compressed_k": MLAAttentionSpec(
            block_size=QSA_BLOCK_SIZE,
            num_kv_heads=1,
            head_size=index_dim,
            state_content_bytes=((index_dim + 127) // 128 * 128) * 2,
            dtype=torch.bfloat16,
            tokens_per_state=ratio,
        ),
        "raw_ring": CircularBufferSpec(
            block_size=ratio,
            num_kv_heads=1,
            head_size=index_dim + 8 // 2,
            head_size_v=0,
            dtype=torch.bfloat16,
            page_size_padded=ring_bytes,
        ),
    }
    packing = 4 if fp8 else 2
    main = replace(
        main,
        num_head_slots=(2 * main.num_kv_heads + packing - 1) // packing,
        state_content_bytes=4 * ((head_dim + 127) // 128 * 128),
    )
    return main, auxiliary


class Qwen4ExpQSABackend(AttentionBackend):
    supported_dtypes = [torch.bfloat16]
    supported_kv_cache_dtypes = ["auto", "bfloat16", "fp8", "fp8_e4m3"]

    @staticmethod
    def get_name():
        return "QWEN4_EXP_TPU_QSA"

    @staticmethod
    def get_impl_cls():
        raise NotImplementedError("QSA is constructed by its model-owned layer")

    @staticmethod
    def get_builder_cls():
        # The model adapter enriches common group metadata with stable slots
        # and the *other group's* block table before constructing QSAMetadata.
        from vllm_torchtpu.layers.core.attention_metadata import (
            AttentionMetadataBuilder,
        )

        return AttentionMetadataBuilder

    @staticmethod
    def get_supported_kernel_block_sizes(
        kv_cache_spec: KVCacheSpec | None = None,
    ) -> list[MultipleOf | int]:
        return [QSA_BLOCK_SIZE]

    @staticmethod
    def get_min_page_size(vllm_config):
        return QSA_BLOCK_SIZE

    @classmethod
    def is_sparse(cls):
        return True

    @staticmethod
    def get_kv_cache_shape(
        num_blocks, block_size, num_kv_heads, head_size, cache_dtype_str="auto"
    ):
        return (2, num_blocks, block_size, num_kv_heads, head_size)


class Qwen4ExpPooledQSABackend(PallasAttentionBackend):
    """Native pool geometry; QSA maps manager pages to 4-token RPA pages."""

    @staticmethod
    def get_name():
        return "QWEN4_EXP_TPU_POOLED_QSA"

    @staticmethod
    def get_supported_kernel_block_sizes(
        kv_cache_spec: KVCacheSpec | None = None,
    ) -> list[MultipleOf | int]:
        return [MultipleOf(QSA_BLOCK_SIZE)]

    @staticmethod
    def get_min_page_size(vllm_config):
        from .pool_layout import pooled_cache_specs

        return pooled_cache_specs(vllm_config)[0].block_size

    @classmethod
    def supported_kv_cache_layouts(cls):
        from vllm.v1.kv_cache_interface import KVCacheLayout

        return (KVCacheLayout.BLHNC,)


class _Indexer(nn.Module):
    def __init__(self, config, prefix):
        super().__init__()
        self.index_qk_proj = ReplicatedLinear(
            config.hidden_size,
            (config.indexer_n_heads + config.indexer_kv_heads)
            * config.indexer_head_dim,
            bias=False,
            params_dtype=torch.bfloat16,
            quant_config=None,
            prefix=prefix + ".index_qk_proj",
            return_bias=False,
            disable_tp=True,
        )
        self.q_layernorm = GemmaRMSNorm(
            config.indexer_head_dim, eps=config.rms_norm_eps
        )
        self.k_layernorm = GemmaRMSNorm(
            config.indexer_head_dim, eps=config.rms_norm_eps
        )


_KV_SCALE_NAMES = {
    "k_proj.k_scale": "_k_scale",
    "k_proj.output_scale": "_k_scale",
    "attn.k_scale": "_k_scale",
    "attn._k_scale": "_k_scale",
    "k_scale": "_k_scale",
    "_k_scale": "_k_scale",
    "v_proj.v_scale": "_v_scale",
    "v_proj.output_scale": "_v_scale",
    "attn.v_scale": "_v_scale",
    "attn._v_scale": "_v_scale",
    "v_scale": "_v_scale",
    "_v_scale": "_v_scale",
}


_MAIN_KV_DCP_GROUPS: dict[int, object] = {}


def main_kv_dcp_group(size: int):
    """The TP rank groups (0, 1), (2, 3), ... that share a KV head, for the
    main-KV DCP pair combine (VLLM_TPU_QSA_MAIN_KV_DCP). Built once, by every
    rank, the first time a layer binds the pool."""
    if size not in _MAIN_KV_DCP_GROUPS:
        import torch.distributed as dist
        from vllm.distributed import get_tp_group
        from vllm.distributed.parallel_state import (
            get_world_group,
            init_model_parallel_group,
        )

        tp = get_tp_group()
        ranks = list(tp.ranks)
        groups = [ranks[i : i + size] for i in range(0, len(ranks), size)]
        world = int(dist.get_world_size())
        if world > len(ranks):
            # Every TP group of the world creates its pairs (collective call).
            groups = [list(range(i, i + size)) for i in range(0, world, size)]
        _MAIN_KV_DCP_GROUPS[size] = init_model_parallel_group(
            groups,
            get_world_group().local_rank,
            dist.get_backend(tp.device_group),
            group_name=f"qsa_main_kv_dcp{size}",
        )
    return _MAIN_KV_DCP_GROUPS[size]


class Qwen4ExpQSA(nn.Module, AttentionLayerBase):
    """Config-derived gated attention with a replicated MQA indexer.

    With VLLM_TPU_QSA_INDEXER_SHARD (pooled only) each TP rank scores 1/TP of
    the compressed keys and the ranks merge their candidates.

    Checkpoint names are relative to ``...self_attn.``. No quant_config enters
    these BF16 projections. Typed cache tensors stay owned by Task4's manager;
    the custom op donates state then copy_ makes writes visible to that owner.
    Profiling/capture uses explicitly bound scratch owners and shared metadata.
    """

    supports_dcp = False
    k_proj: ColumnParallelLinear
    v_proj: ColumnParallelLinear

    def __init__(
        self,
        *,
        config,
        tp_rank: int,
        tp_size: int,
        max_model_len: int,
        device=None,
        cache_dtype: str = "auto",
        prefix: str = "",
        pooled: bool = False,
        max_query_len: int = 1,
        max_num_seqs: int = 0,
    ):
        super().__init__()
        if not 0 <= tp_rank < tp_size:
            raise ValueError("QSA requires an in-range TP rank")
        self.tp_rank, self.tp_size, self.prefix = tp_rank, tp_size, prefix
        self.pooled = pooled
        # Tokens a decoding request carries per step (num_speculative_tokens
        # + 1): the pooled op routes steps within it to the decode kernels.
        self.max_query_len = max_query_len
        self.fp8_kv = cache_dtype in ("fp8", "fp8_e4m3")
        self.cache_dtype = cache_dtype
        self.config = config
        self.hidden_size = int(config.hidden_size)
        self.head_dim = int(config.head_dim)
        self.total_num_heads = int(config.num_attention_heads)
        self.total_num_kv_heads = int(config.num_key_value_heads)
        self.num_heads = self.total_num_heads // tp_size
        self.num_kv_heads = max(self.total_num_kv_heads // tp_size, 1)
        self.index_head_dim = int(config.indexer_head_dim)
        self.index_n_heads = int(config.indexer_n_heads)
        self.compress_ratio = int(config.indexer_compress_ratio)
        self.token_topk = int(config.indexer_budget)
        self.max_selected_tokens = self.token_topk + self.compress_ratio - 1
        self.block_size = QSA_BLOCK_SIZE
        # Eight-row alignment is the current TPU allocation policy, not the
        # logical compression ratio. Every row holds history (position p in
        # lane p % ring_size), which keeps speculative rejections from
        # evicting accepted members of the partial compression group.
        self.ring_size = (self.compress_ratio + 7) // 8 * 8
        # Set by a module whose graph is traced once for every token bucket (the
        # MTP draft): ops must not choose their structure by the token count.
        self.single_graph = False
        kv_size = min(tp_size, self.total_num_kv_heads)
        kv_rank = tp_rank // max(tp_size // self.total_num_kv_heads, 1)
        with torch.device(device or "cpu"), set_default_torch_dtype(torch.bfloat16):
            self.q_proj = ColumnParallelLinear(
                self.hidden_size,
                2 * self.total_num_heads * self.head_dim,
                bias=False,
                params_dtype=torch.bfloat16,
                quant_config=None,
                prefix=prefix + ".q_proj",
                return_bias=False,
                tp_rank=tp_rank,
                tp_size=tp_size,
            )
            for name in ("k_proj", "v_proj"):
                setattr(
                    self,
                    name,
                    ColumnParallelLinear(
                        self.hidden_size,
                        self.total_num_kv_heads * self.head_dim,
                        bias=False,
                        params_dtype=torch.bfloat16,
                        quant_config=None,
                        prefix=prefix + "." + name,
                        return_bias=False,
                        tp_rank=kv_rank,
                        tp_size=kv_size,
                    ),
                )
            # Upstream RowParallelLinear cannot take explicit TP geometry.
            # Reuse its constituent mechanisms: local unquantized linear and
            # the same TP reduction; loader slices columns exactly once.
            self.o_proj = ReplicatedLinear(
                self.num_heads * self.head_dim,
                self.hidden_size,
                bias=False,
                params_dtype=torch.bfloat16,
                quant_config=None,
                prefix=prefix + ".o_proj",
                return_bias=False,
                disable_tp=True,
            )
            self.q_norm = GemmaRMSNorm(self.head_dim, eps=config.rms_norm_eps)
            self.k_norm = GemmaRMSNorm(self.head_dim, eps=config.rms_norm_eps)
            self.indexer = _Indexer(config, prefix + ".indexer")
        self.register_buffer(
            "rope_cache",
            make_rope_cache(
                max_model_len,
                rotary_dim=int(self.head_dim * config.partial_rotary_factor),
                theta=float(config.rope_parameters["rope_theta"]),
            ).to(device=device),
            persistent=False,
        )
        self.token_shard = self._token_shard_mode(tp_size, pooled, max_num_seqs)
        # VLLM_TPU_QSA_MAIN_KV_DCP: target layers split their main KV over TP
        # rank pairs sharing a KV head; the MTP draft keeps whole pages unless
        # VLLM_TPU_QSA_MTP_KV_DCP splits it the same way.
        self.main_kv_dcp = 1
        # VLLM_TPU_QSA_DCP_MERGE: the proj merge (with VLLM_TPU_QSA_DCP_MERGE_CHECK
        # a `_merge_check` buffer instead), and whether the MTP draft's ops are
        # the DCP ones.
        self._proj_merge = False
        # VLLM_TPU_QSA_DCP_LOCAL_QGATE: the group's q/gate projected locally
        # (``q_proj_group_weight``) on the DCP merge paths.
        self._group_qgate = False
        self._draft_dcp = False
        # Prefill context parallelism: every rank of a PCP group runs the
        # step's tokens and heads, and the group splits main KV by token like
        # main-KV DCP, in units of pcp_interleave() tokens (pool_layout).
        from vllm_torchtpu.distributed.pcp import get_pcp_rank, get_pcp_world_size

        self.pcp = get_pcp_world_size() if pooled and "mtp" not in prefix else 1
        self.dcp_interleave = 0
        dcp = int(envs.VLLM_TPU_QSA_MAIN_KV_DCP or 0)
        if self.pcp > 1:
            from .pool_layout import pcp_interleave

            assert dcp <= 1 and tp_size == 1, "PCP replaces main-KV DCP and runs TP1"
            self.main_kv_dcp = self.pcp
            self.dcp_interleave = pcp_interleave()
            self.register_buffer(
                "dcp_rank",
                rank_operand("pcp_rank", get_pcp_rank(), device),
                persistent=False,
            )
        elif dcp > 1 and pooled and ("mtp" not in prefix or envs.VLLM_TPU_QSA_MTP_KV_DCP):
            assert dcp in (2, 4) and tp_size % dcp == 0, "main-KV DCP groups of 2 or 4"
            self.main_kv_dcp = dcp
            self.register_buffer(
                "dcp_rank",
                rank_operand("dcp_rank", tp_rank % dcp, device),
                persistent=False,
            )
            if envs.VLLM_TPU_QSA_DCP_LOCAL_QGATE:
                # The q_proj rows of the DCP group's TP ranks (dcp * (tp_rank //
                # dcp) onward, heads in group-rank order), filled by load_weights.
                self._group_qgate = True
                self.register_buffer(
                    "q_proj_group_weight",
                    torch.empty(
                        (dcp * 2 * self.num_heads * self.head_dim, self.hidden_size),
                        dtype=torch.bfloat16,
                        device=device,
                    ),
                    persistent=False,
                )
            if envs.VLLM_TPU_QSA_DCP_MERGE_CHECK:
                from .dcp_merge_check import register

                register(self, device)
            elif envs.VLLM_TPU_QSA_DCP_MERGE == "proj":
                # The o_proj columns of the DCP group's heads (TP ranks
                # dcp * (tp_rank // dcp) onward), filled by load_weights.
                self._proj_merge = True
                self.register_buffer(
                    "o_proj_group_weight",
                    torch.empty(
                        (self.hidden_size, dcp * self.num_heads * self.head_dim),
                        dtype=torch.bfloat16,
                        device=device,
                    ),
                    persistent=False,
                )
        if self.token_shard:
            # The rank as an operand of the token-sharded indexer, so every
            # rank traces the same program.
            self.register_buffer(
                "token_shard_index",
                rank_operand("tp_rank", tp_rank, device),
                persistent=False,
            )
        # q38 BLSTACK-IDX (VLLM_TPU_QSA_COMPRESSED_DCP_ROW_SHARD): target layers
        # split the owned-group decode indexer's rows over the TP / DCP groups.
        self.compressed_row_shard = self._compressed_row_shard_mode(
            self.main_kv_dcp, tp_size, self.pcp, prefix
        )
        if self.compressed_row_shard:
            # The TP rank as an operand (the shard is rank // DCP), so every
            # rank traces the same program; read once here, never in forward.
            self.register_buffer(
                "row_shard_index",
                rank_operand("tp_rank", tp_rank, device),
                persistent=False,
            )
            self.row_shard_min_rows = int(
                envs.VLLM_TPU_QSA_COMPRESSED_DCP_ROW_SHARD_MIN_ROWS
            )
            # q38 QSAGLUE-2 (VLLM_TPU_QSA_STEP_PLAN, default off): the backbone
            # builds one step plan for the row-shard graphs (qsa_step_plan);
            # read once here, never in forward.
            from vllm_torchtpu.kernels.qwen4_exp import qsa_glue_keys

            self.step_plan_enabled = qsa_glue_keys.step_plan()
        with torch.device(device or "cpu"):
            set_default_quant_scales(self, register_buffer=True)
        self.cache_owners: tuple[torch.Tensor, ...] = ()
        self.compressed_cache_name = prefix + ".compressed_k"
        self.main_cache_name = prefix
        self._loaded = set()
        self._op = partial(
            build_qsa_op(),
            compress_ratio=self.compress_ratio,
            token_topk=self.token_topk,
            norm_eps=float(self.q_norm.variance_epsilon),
            rotary_dim=int(self.head_dim * config.partial_rotary_factor),
        )

    @staticmethod
    def _compressed_row_shard_mode(main_kv_dcp, tp_size, pcp, prefix):
        """q38 BLSTACK-IDX: whether this layer splits its owned-group decode
        indexer's rows over the TP / DCP groups. Target QSA layers under
        VLLM_TPU_QSA_COMPRESSED_DCP with more TP ranks than the DCP group only:
        ranks ``r`` and ``r + DCP`` own the same compressed groups, so each
        group scores one token shard. The MTP draft never does (it attends the
        target's selection, and its single graph is traced once for every
        bucket)."""
        return bool(
            envs.VLLM_TPU_QSA_COMPRESSED_DCP_ROW_SHARD
            and envs.VLLM_TPU_QSA_COMPRESSED_DCP
            and pcp == 1
            and main_kv_dcp > 1
            and tp_size > main_kv_dcp
            and tp_size % main_kv_dcp == 0
            and "mtp" not in prefix
        )

    @staticmethod
    def _token_shard_mode(tp_size, pooled, max_num_seqs):
        """Whether the SP graph uses the token-sharded indexer, for all of
        its buckets: one bucket without the all-gather would move the graph's
        collective split points, and the buckets share traced artifacts. Its
        smallest bucket's shard must keep the ragged prefill indexer (more
        rows than request slots)."""
        if not (envs.VLLM_TPU_QSA_INDEXER_TOKEN_SHARD and tp_size > 1):
            return False
        from vllm_torchtpu.models.vllm.qwen4_exp import sequence_parallel as sp

        shard = sp.min_tokens(tp_size) // tp_size
        active = pooled and sp.enabled(tp_size) and shard > max_num_seqs
        logger.info_once(
            "QSA token-sharded prefill indexer: %s (pooled=%s, prefill SP=%s, "
            "smallest SP shard %d rows, max_num_seqs %d)",
            "on" if active else "OFF",
            pooled,
            sp.enabled(tp_size),
            shard,
            max_num_seqs,
        )
        return active

    def get_attn_backend(self):
        return Qwen4ExpPooledQSABackend if self.pooled else Qwen4ExpQSABackend

    def bind_pool(
        self,
        pool,
        compressed_owner: tuple[str, int] | None = None,
        main_owner: tuple[str, int] | None = None,
    ):
        """Bind the unified pool.

        ``compressed_owner`` names the cache group whose block table addresses
        this layer's compressed keys and the layer's slot in that group's
        pages (``Qwen4ExpPoolLayout.compressed_owner``); by default the layer
        owns ``<prefix>.compressed_k`` alone. ``main_owner`` likewise names
        the group of paired main KV pages and the layer's head-pair slot
        (``Qwen4ExpPoolLayout.main_owner``); by default the layer owns whole
        rows of ``<prefix>`` pages.
        """
        from vllm_torchtpu.layers.adapter.custom_ops.qsa_op import (
            build_pooled_qsa_op,
            build_pooled_qsa_rows_op,
        )

        name, slot = compressed_owner or (self.prefix + ".compressed_k", 0)
        main_name, main_slot = main_owner or (self.prefix, -1)
        # q38 DGLUE-3: runtime LEAN engagement line (log only; silent unless
        # VLLM_TPU_QSA_FUSED_KV_WRITE_LEAN=1; prints on a warm compile cache).
        from vllm_torchtpu.kernels.qwen4_exp.fused_kv_write import log_lean_bind

        log_lean_bind(self, pool, main_slot)
        # q38 GLUEPKG ROPE-DERIVE: bind-time engagement line (log only).
        from vllm_torchtpu.kernels.qwen4_exp.qsa import log_rope_derived_bind

        log_rope_derived_bind(self.prefix)
        # q38 GLUEPKG IXSEL-ALIAS: bind-time engagement line (log only; silent
        # unless VLLM_TPU_QSA_INDEXER_PADDED_ROWS=1; prints on a warm cache).
        from vllm_torchtpu.kernels.deepseek_v4.streamindex_topk.streamindex_topk import (
            log_padded_rows_bind,
        )

        log_padded_rows_bind(self.prefix)
        self.cache_owners = (pool,)
        self.compressed_cache_name = name
        self.main_cache_name = main_name
        keywords = dict(self._op.keywords)
        keywords.pop("compressed_slot", None)
        keywords.pop("main_slot", None)
        keywords.pop("max_query_len", None)
        keywords.pop("indexer_group_base", None)
        if self.max_query_len > 1:
            keywords["max_query_len"] = self.max_query_len
        if slot:
            keywords["compressed_slot"] = slot
        if main_slot >= 0:
            keywords["main_slot"] = main_slot
        if vllm_torchtpu_envs.VLLM_TPU_QSA_PREFILL_INDEXER_NO_COND:
            # q38 PSTEP-IDX: the no-cond op with this layer's own scheduling-group
            # range for the ragged prefill indexer (T70g j-e61e85e4).
            from vllm_torchtpu.kernels.deepseek_v4.streamindex_topk import (
                config as streamindex_config,
            )
            from vllm_torchtpu.layers.adapter.custom_ops.qsa_op import (
                build_pooled_qsa_nocond_op,
            )

            self._indexer_group_base = streamindex_config.layer_scheduling_group_base(
                self.prefix
            )
            self._op = partial(
                build_pooled_qsa_nocond_op(),
                indexer_group_base=self._indexer_group_base,
                **keywords,
            )
            if vllm_torchtpu_envs.VLLM_TPU_QSA_PREFILL_QPROJ_FILL:
                # q38 PSTEP-IDXFILL: the walk q_proj as row slices inside this
                # layer's indexer windows (built here, not in the traced forward).
                from vllm_torchtpu.layers.adapter.custom_ops import qsa_qproj_fill_op

                self._qproj_fill = partial(
                    qsa_qproj_fill_op.qproj_fill,
                    group_base=self._indexer_group_base,
                    chunk_override=vllm_torchtpu_envs.VLLM_TPU_QSA_PREFILL_INDEXER_CHUNK,
                    precision=qsa_qproj_fill_op.matmul_precision(),
                )
        else:
            self._op = partial(build_pooled_qsa_op(), **keywords)
        self._rows_op = partial(build_pooled_qsa_rows_op(), **keywords)
        self._shared_ops = None
        if vllm_torchtpu_envs.VLLM_TPU_QSA_DRAFT_SHARED_SELECTION:
            from vllm_torchtpu.layers.adapter.custom_ops.qsa_op import (
                build_pooled_qsa_shared_op,
            )

            # (all-token, rows) ops attending another layer's selection.
            self._shared_ops = (
                partial(build_pooled_qsa_shared_op(False), **keywords),
                partial(build_pooled_qsa_shared_op(True), **keywords),
            )
        # VLLM_TPU_MTP_DRAFT_SKIP_INDEXER_WRITES: the shared ops without this
        # layer's compressed-key, ring and tag writes (only its own indexer
        # reads them). Built for the DCP draft ops below.
        self._shared_skip_ops = None
        # The select op (`select_for_kernel`) is built here, outside the traced
        # forward (jax_op inspects the step signature, which Dynamo cannot trace),
        # and only when the megakernel is enabled: default serving never
        # registers it.
        self._select_keywords = keywords
        self._select_op = None
        raw_mk = str(vllm_torchtpu_envs.VLLM_TPU_MEGAKERNEL or "").strip().lower()
        if raw_mk and raw_mk not in ("0", "false", "off"):
            from vllm_torchtpu.layers.adapter.custom_ops.qsa_op import (
                build_pooled_qsa_select_op,
            )

            self._select_op = partial(build_pooled_qsa_select_op(), **keywords)
        self.main_slot = max(main_slot, 0)
        self._shard_op = None
        self._shard_select_op = None
        self._token_shard_op = None
        if getattr(self, "token_shard", False):
            from vllm.distributed import get_tp_group

            from vllm_torchtpu.layers.adapter.custom_ops.qsa_op import (
                build_pooled_qsa_token_shard_op,
            )

            group = get_tp_group()
            assert int(group.world_size) == self.tp_size
            assert int(group.rank_in_group) == self.tp_rank
            self._token_shard_op = partial(
                build_pooled_qsa_token_shard_op(group),
                kv_heads=self.num_kv_heads,
                **keywords,
            )
        self._dcp_op = None
        self._token_shard_dcp_op = None
        # q38 BLSTACK-IDX (VLLM_TPU_QSA_COMPRESSED_DCP_ROW_SHARD).
        self._row_shard_dcp_op = None
        self._row_plain_dcp_op = None
        # The pair-merge ops (not the PCP one) take `global_selection`.
        self._compressed_dcp = False
        if self.pcp > 1:
            from vllm_torchtpu.distributed.pcp import get_pcp_group
            from vllm_torchtpu.layers.adapter.custom_ops.qsa_op import (
                build_pooled_qsa_pcp_op,
            )

            from .pool_layout import pcp_split_compressed_k_enabled

            if pcp_split_compressed_k_enabled():
                from vllm_torchtpu.layers.adapter.custom_ops.qsa_op import (
                    build_pooled_qsa_pcp_compressed_dcp_op,
                )

                # QWEN4_EXP_PCP_SPLIT_COMPRESSED_K: owned-key scoring, pair merge.
                self._dcp_op = partial(
                    build_pooled_qsa_pcp_compressed_dcp_op(
                        get_pcp_group(), self.pcp, self.dcp_interleave
                    ),
                    kv_heads=self.num_kv_heads,
                    **keywords,
                )
            else:
                self._dcp_op = partial(
                    build_pooled_qsa_pcp_op(get_pcp_group(), self.pcp, self.dcp_interleave),
                    **keywords,
                )
        elif self.main_kv_dcp > 1:
            from vllm.distributed import get_tp_group

            from vllm_torchtpu.layers.adapter.custom_ops.qsa_op import (
                build_pooled_qsa_dcp_op,
                build_pooled_qsa_token_shard_dcp_op,
            )

            pair = main_kv_dcp_group(self.main_kv_dcp)
            self._dcp_op = partial(
                build_pooled_qsa_dcp_op(pair, self.main_kv_dcp), **keywords
            )
            compressed = bool(envs.VLLM_TPU_QSA_COMPRESSED_DCP)
            if compressed:
                from vllm_torchtpu.layers.adapter.custom_ops.qsa_op import (
                    build_pooled_qsa_compressed_dcp_op,
                )

                # VLLM_TPU_QSA_COMPRESSED_DCP: owned-group scoring, pair merge.
                # The megakernel's whole-step writer still writes whole rows.
                assert self._select_op is None, (
                    "VLLM_TPU_QSA_COMPRESSED_DCP and VLLM_TPU_MEGAKERNEL are exclusive"
                )
                self._dcp_op = partial(
                    build_pooled_qsa_compressed_dcp_op(pair, self.main_kv_dcp),
                    kv_heads=self.num_kv_heads,
                    **keywords,
                )
                self._compressed_dcp = True
            if "mtp" in self.prefix:
                from vllm_torchtpu.layers.adapter.custom_ops.qsa_op import (
                    build_pooled_qsa_draft_dcp_op,
                )

                # VLLM_TPU_QSA_MTP_KV_DCP: the draft's rows and shared-selection
                # ops over its DCP main KV.
                def draft(shared, with_rows):
                    return partial(
                        build_pooled_qsa_draft_dcp_op(
                            pair, self.main_kv_dcp, shared=shared, with_rows=with_rows
                        ),
                        dcp_rank=self.dcp_rank,
                        **({"compressed_dcp": True} if compressed and shared else {}),
                        **keywords,
                    )

                # Under compressed DCP the draft attends the target's selection
                # only: its own rows indexer would need the pair merge.
                assert not compressed or self._shared_ops is not None, (
                    "VLLM_TPU_QSA_COMPRESSED_DCP needs VLLM_TPU_QSA_DRAFT_SHARED_SELECTION"
                )
                self._rows_op = draft(False, True)
                if self._shared_ops is not None:
                    self._shared_ops = (draft(True, False), draft(True, True))
                    if envs.VLLM_TPU_MTP_DRAFT_SKIP_INDEXER_WRITES:
                        self._shared_skip_ops = tuple(
                            partial(op, indexer_writes=False)
                            for op in self._shared_ops
                        )
                self._draft_dcp = True
            if getattr(self, "token_shard", False):
                build = build_pooled_qsa_token_shard_dcp_op
                if compressed:
                    from vllm_torchtpu.layers.adapter.custom_ops.qsa_op import (
                        build_pooled_qsa_token_shard_compressed_dcp_op as build,
                    )
                self._token_shard_dcp_op = partial(
                    build(get_tp_group(), pair, self.main_kv_dcp),
                    kv_heads=self.num_kv_heads,
                    **keywords,
                )
            if compressed and getattr(self, "compressed_row_shard", False):
                from vllm_torchtpu.layers.adapter.custom_ops.qsa_op import (
                    build_pooled_qsa_row_plain_compressed_dcp_op,
                    build_pooled_qsa_token_shard_compressed_dcp_op,
                )

                # q38 BLSTACK-IDX: decode-shaped graphs at or above the min rows
                # take the token-sharded owned-group op with the decode indexer;
                # the module's other graphs take the plain op with the same
                # shard operand (one input list for every compile range).
                group = get_tp_group()
                assert int(group.world_size) == self.tp_size
                assert int(group.rank_in_group) == self.tp_rank
                self._row_shard_dcp_op = partial(
                    build_pooled_qsa_token_shard_compressed_dcp_op(
                        group, pair, self.main_kv_dcp, decode_rows=True
                    ),
                    kv_heads=self.num_kv_heads,
                    **keywords,
                )
                self._row_plain_dcp_op = partial(
                    build_pooled_qsa_row_plain_compressed_dcp_op(pair, self.main_kv_dcp),
                    kv_heads=self.num_kv_heads,
                    **keywords,
                )
                if getattr(self, "step_plan_enabled", False):
                    from vllm_torchtpu.layers.adapter.custom_ops.qsa_op import (
                        build_qsa_step_plan_op,
                        build_qsa_step_plan_select_op,
                    )

                    # q38 QSAGLUE-2: the plan op (used by the backbone through
                    # qsa_step_plan on one layer per step).
                    self._step_plan_op = build_qsa_step_plan_op()
                    # q38 QSAGLUE-8 (U3): the row-shard op again, holding the
                    # plan's select op built here (bind, eager), so its run never
                    # builds an op inside the compiled forward. Same group, pair,
                    # DCP size and keywords as above (step_plan_key unchanged).
                    self._row_shard_dcp_op = partial(
                        build_pooled_qsa_token_shard_compressed_dcp_op(
                            group, pair, self.main_kv_dcp, decode_rows=True,
                            plan_select=build_qsa_step_plan_select_op(),
                        ),
                        kv_heads=self.num_kv_heads,
                        **keywords,
                    )
                _log_row_shard_bind(
                    self.tp_rank,
                    self.tp_size,
                    self.main_kv_dcp,
                    int(getattr(self, "row_shard_min_rows", 0)),
                )
        # With VLLM_TPU_QSA_INDEXER_SHARD_SKIP_SP a single-graph module (the
        # MTP draft, traced once for every bucket including prefill chunks)
        # keeps the replicated indexer: it cannot pick per bucket.
        if (
            envs.VLLM_TPU_QSA_INDEXER_SHARD
            and self.tp_size > 1
            and not (self.single_graph and envs.VLLM_TPU_QSA_INDEXER_SHARD_SKIP_SP)
            # The key-sharded ops attend whole main-KV pages; under DCP they
            # would take a DCP draft's rows path.
            and self.main_kv_dcp == 1
        ):
            from vllm.distributed import get_tp_group

            from vllm_torchtpu.layers.adapter.custom_ops.qsa_op import (
                build_pooled_qsa_shard_op,
            )

            group = get_tp_group()
            assert int(group.world_size) == self.tp_size
            assert int(group.rank_in_group) == self.tp_rank
            # The all-to-all merge is chosen by the token count while tracing;
            # a single-graph module (the MTP draft) always all-gathers.
            a2a_min_tokens = envs.VLLM_TPU_QSA_INDEXER_SHARD_A2A_MIN_TOKENS
            if self.single_graph:
                a2a_min_tokens = 0
            self._shard_op = partial(
                build_pooled_qsa_shard_op(group, a2a_min_tokens),
                kv_heads=self.num_kv_heads,
                **keywords,
            )
            if self._select_op is not None:
                # The megakernel's select op, with the indexer sharded too.
                from vllm_torchtpu.layers.adapter.custom_ops.qsa_op import (
                    build_pooled_qsa_shard_select_op,
                )

                self._shard_select_op = partial(
                    build_pooled_qsa_shard_select_op(group, a2a_min_tokens),
                    **keywords,
                )

    def get_kv_cache_spec(self, vllm_config):
        return get_qsa_cache_specs(self.config, self.tp_size, self.cache_dtype)[0]

    def get_auxiliary_cache_specs(self):
        return get_qsa_cache_specs(self.config, self.tp_size, self.cache_dtype)[1]

    def get_cache_owner_layouts(self, pages, slots):
        """Typed owner order shared by allocation, binding and the custom op."""
        auxiliary = (
            (
                "compressed_k",
                (
                    pages,
                    self.block_size // self.compress_ratio,
                    1,
                    (self.index_head_dim + 127) // 128 * 128,
                ),
                torch.bfloat16,
                0,
            ),
            (
                "raw_ring",
                (slots, self.ring_size, self.index_head_dim),
                torch.bfloat16,
                0,
            ),
            ("rope_tags", (slots, self.ring_size), torch.int64, -1),
        )
        packing = 4 if self.fp8_kv else 2
        return (
            (
                "head_packed_kv",
                (
                    pages,
                    self.block_size,
                    (2 * self.num_kv_heads + packing - 1) // packing,
                    packing,
                    (self.head_dim + 127) // 128 * 128,
                ),
                torch.float8_e4m3fn if self.fp8_kv else torch.bfloat16,
                0,
            ),
            *auxiliary,
        )

    def bind_cache_owners(self, kv_cache: Sequence[torch.Tensor]) -> None:
        if len(kv_cache) != 4:
            raise ValueError("QSA requires main KV, compressed K, ring and tags")
        layouts = self.get_cache_owner_layouts(
            kv_cache[0].shape[0], kv_cache[2].shape[0]
        )
        for owner, (role, shape, dtype, _) in zip(kv_cache, layouts):
            if owner.shape != shape or owner.dtype != dtype:
                raise ValueError(f"QSA {role} requires shape={shape}, dtype={dtype}")
        self.cache_owners = tuple(kv_cache)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        parameters = dict(self.named_parameters())
        global_shapes = {
            "q_proj.weight": (
                2 * self.total_num_heads * self.head_dim,
                self.hidden_size,
            ),
            "k_proj.weight": (
                self.total_num_kv_heads * self.head_dim,
                self.hidden_size,
            ),
            "v_proj.weight": (
                self.total_num_kv_heads * self.head_dim,
                self.hidden_size,
            ),
            "o_proj.weight": (self.hidden_size, self.total_num_heads * self.head_dim),
            "q_norm.weight": (self.head_dim,),
            "k_norm.weight": (self.head_dim,),
            "indexer.index_qk_proj.weight": (
                (self.index_n_heads + 1) * self.index_head_dim,
                self.hidden_size,
            ),
            "indexer.q_layernorm.weight": (self.index_head_dim,),
            "indexer.k_layernorm.weight": (self.index_head_dim,),
        }
        loaded = set()
        for name, weight in weights:
            if name in _KV_SCALE_NAMES:
                target = _KV_SCALE_NAMES[name]
                if weight.numel() != 1:
                    raise ValueError(f"QSA {name} requires one per-tensor scale")
                value = float(weight.detach().float().cpu().item())
                if not math.isfinite(value) or value <= 0:
                    raise ValueError(f"QSA {name} requires a finite positive scale")
                if target in self._loaded or target in loaded:
                    raise ValueError(f"Duplicate QSA checkpoint scale: {target}")
                # Keep the serialized buffer and host scalar consistent. The
                # compiled kernel specializes on this immutable layer scale.
                getattr(self, target).fill_(value)
                getattr(self, target + "_cpu").fill_(value)
                setattr(self, target + "_float", value)
                loaded.add(target)
                continue
            if (
                name not in global_shapes
                or weight.shape != global_shapes[name]
                or weight.dtype != torch.bfloat16
            ):
                raise ValueError(f"Invalid BF16 QSA checkpoint tensor: {name}")
            parameter = parameters[name]
            with torch.no_grad():
                if name in ("q_proj.weight", "k_proj.weight", "v_proj.weight"):
                    cast(BasevLLMParameter, parameter).weight_loader(parameter, weight)
                    if name == "q_proj.weight" and self._group_qgate:
                        span = self.main_kv_dcp * 2 * self.num_heads * self.head_dim
                        first = self.tp_rank // self.main_kv_dcp * span
                        self.q_proj_group_weight.copy_(weight[first : first + span])
                elif name == "o_proj.weight":
                    width = self.num_heads * self.head_dim
                    self.o_proj.weight_loader(
                        parameter,
                        weight[:, self.tp_rank * width : (self.tp_rank + 1) * width],
                    )
                    if self._proj_merge:
                        span = self.main_kv_dcp * width
                        first = self.tp_rank // self.main_kv_dcp * span
                        self.o_proj_group_weight.copy_(weight[:, first : first + span])
                else:
                    parameter.copy_(weight)
            loaded.add(name)
        self._loaded.update(loaded)
        return loaded

    def finalize_weights(self):
        missing = set(dict(self.named_parameters())) - self._loaded
        if missing:
            raise ValueError(f"Missing QSA checkpoint tensors: {sorted(missing)}")

    def forward_with_indices(
        self,
        hidden,
        positions,
        metadata: QSAMetadata,
        rows=None,
        reduce=True,
        replicated_indexer=False,
        token_shard=False,
        shared=None,
        qsa_plan=None,
    ):
        """Attention output and selected tokens.

        ``qsa_plan`` (q38 QSAGLUE-2, VLLM_TPU_QSA_STEP_PLAN): the backbone's
        ``qsa_step_plan`` result; the row-shard op consumes it when the keys
        match.

        ``reduce=False`` returns this TP rank's partial output projection;
        the caller sums it across TP.

        ``rows`` (int, -1 for none) limits both to those token rows; the
        caches are still written for every token. Pooled QSA attends only
        the rows; the dedicated-cache path attends all tokens and picks.

        ``replicated_indexer`` (static per graph): keep the replicated indexer
        even when the TP-sharded one is built. ``token_shard`` (static per
        graph, the prefill sequence-parallel backbone): index this rank's
        token shard of the step and all-gather the selections, when built.
        """
        output, selected = self.attend_with_indices(
            hidden,
            positions,
            metadata,
            rows,
            replicated_indexer,
            token_shard,
            shared,
            project_shares=getattr(self, "_proj_merge", False),
            **({"qsa_plan": qsa_plan} if qsa_plan is not None else {}),
        )
        if getattr(self, "_proj_merge", False):
            # This rank's share of every group head; the TP sum below (or the
            # caller's) adds the group's shares.
            output = torch.nn.functional.linear(output, self.o_proj_group_weight)
        else:
            output = self.o_proj(output)
        if reduce and self.tp_size > 1:
            # q38 AR-FIX (VLLM_TPU_DECODE_TP_AR, default off): the same kernel as sequence_parallel.reduce.
            from vllm_torchtpu.layers.adapter import tp_ar_decode

            if tp_ar_decode.use_kernel(output):
                output = tp_ar_decode.kernel_all_reduce(output)
            else:
                output = tensor_model_parallel_all_reduce(output)
        return output, selected

    def attend(self, hidden, positions, metadata: QSAMetadata):
        """Gated attention output before ``o_proj`` (this rank's heads)."""
        return self.attend_with_indices(hidden, positions, metadata)[0]

    def attend_with_indices(
        self,
        hidden,
        positions,
        metadata: QSAMetadata,
        rows=None,
        replicated_indexer=False,
        token_shard=False,
        shared=None,
        project_shares=False,
        qsa_plan=None,
    ):
        """``forward_with_indices`` without the output projection and all-reduce.

        ``shared`` (pooled, VLLM_TPU_QSA_DRAFT_SHARED_SELECTION): another QSA
        layer's ``selected`` for the attended rows (one per ``rows`` entry);
        it replaces this layer's indexer selection.

        ``project_shares`` (VLLM_TPU_QSA_DCP_MERGE=proj, from
        ``forward_with_indices`` only): the output is this rank's share of all
        the DCP group's heads, for ``o_proj_group_weight``.
        """
        proj_merge = getattr(self, "_proj_merge", False)
        draft_dcp = getattr(self, "_draft_dcp", False)
        if proj_merge and not project_shares:
            raise NotImplementedError(
                "VLLM_TPU_QSA_DCP_MERGE=proj returns per-rank shares of the group's "
                "heads; only forward_with_indices projects them"
            )
        assert len(self.cache_owners) == (1 if self.pooled else 4), (
            "Task4 must bind real or profiling scratch QSA owners"
        )
        if self.pooled:
            per_layer = cast(
                dict[str, AttentionMetadata], get_forward_context().attn_metadata
            )
            metadata = replace(
                metadata,
                state_slots=cast(
                    torch.Tensor, per_layer[self.prefix + ".raw_ring"].block_tables
                ),
                main_block_table=cast(
                    torch.Tensor, per_layer[self.main_cache_name].block_tables
                ),
                compressed_block_table=cast(
                    torch.Tensor, per_layer[self.compressed_cache_name].block_tables
                ),
            )
        pick_rows = rows is not None and not self.pooled
        op = self._op if rows is None or pick_rows else self._rows_op
        # Whether `op` merges over the DCP group (_dcp_finish).
        dcp_merge = not (rows is None or pick_rows) and draft_dcp
        if (
            self.pooled
            and getattr(self, "_shard_op", None) is not None
            and not replicated_indexer
        ):
            # The TP-sharded indexer; it also takes an optional rows operand.
            op = self._shard_op
            dcp_merge = False
        token_shard_op = getattr(self, "_token_shard_op", None)
        if token_shard and rows is None and token_shard_op is not None:
            # Takes precedence over the key-sharded indexer in this graph.
            op = partial(token_shard_op, shard_index=self.token_shard_index)
            dcp_merge = False
        if getattr(self, "_dcp_op", None) is not None and rows is None:
            # VLLM_TPU_QSA_MAIN_KV_DCP: this rank's main-KV rows, pair-combined.
            if token_shard and self._token_shard_dcp_op is not None:
                op = partial(
                    self._token_shard_dcp_op,
                    shard_index=self.token_shard_index,
                    dcp_rank=self.dcp_rank,
                )
            elif getattr(self, "_row_shard_dcp_op", None) is not None:
                # q38 BLSTACK-IDX: the row-sharded owned-group indexer on
                # decode-shaped graphs, else the plain op with the same operand.
                op = partial(
                    self._row_shard_dcp_op
                    if self._row_shard_applies(hidden, metadata)
                    else self._row_plain_dcp_op,
                    shard_index=self.row_shard_index,
                    dcp_rank=self.dcp_rank,
                )
                if (
                    qsa_plan is not None
                    and self._row_shard_applies(hidden, metadata)
                    and qsa_plan[0] == self.step_plan_key()
                ):
                    # q38 QSAGLUE-2 (VLLM_TPU_QSA_STEP_PLAN): the step plan.
                    op = partial(op, qsa_plan=qsa_plan[1])
            else:
                op = partial(self._dcp_op, dcp_rank=self.dcp_rank)
            if getattr(self, "_compressed_dcp", False) and (
                getattr(self, "_selection_sink", None) is not None
            ):
                # The MTP draft attends this layer's selection
                # (bind_shared_selection): keep it whole under
                # VLLM_TPU_QSA_COMPRESSED_DCP_LOCAL_MERGE.
                op = partial(op, global_selection=True)
            dcp_merge = True
        shared_ops = getattr(self, "_shared_ops", None)
        source = getattr(self, "_selection_source", None)
        if shared is None and source is not None and shared_ops is not None:
            # An MTP draft bound to the target (bind_shared_selection): step 0
            # attends each request's last verified row, which is that row of
            # the target's step; later steps (one row per request, in the same
            # order) reuse what step 0 took.
            carried = cast(torch.Tensor, getattr(self, "_selection_rows"))
            if rows is not None:
                shared = source[rows.clamp_min(0)]
                update_rows_(carried, shared)
            else:
                shared = carried[: hidden.shape[0]]
        use_shared = shared is not None and shared_ops is not None and not pick_rows
        if use_shared:
            op = shared_ops[rows is not None]
            dcp_merge = draft_dcp
            skip_ops = getattr(self, "_shared_skip_ops", None)
            # Read while tracing: the MTP proposer's reference programs
            # (VLLM_TPU_MTP_DRAFT_CHECK) are traced with it False.
            if skip_ops is not None and getattr(self, "skip_indexer_writes", True):
                op = skip_ops[rows is not None]
        merge_check = getattr(self, "_merge_check", None)
        group_qgate = dcp_merge and getattr(self, "_group_qgate", False)
        # Under VLLM_TPU_QSA_DCP_MERGE_CHECK the op all-gathers as usual and
        # compares the locally projected group q/gate with it.
        qgate_check = group_qgate and merge_check is not None
        group_qgate = group_qgate and not qgate_check
        if project_shares and not dcp_merge:
            raise NotImplementedError("VLLM_TPU_QSA_DCP_MERGE=proj on a path without the DCP merge")
        # q38 PSTEP-IDXFILL (VLLM_TPU_QSA_PREFILL_QPROJ_FILL): on the plain no-cond
        # op's ragged prefill steps with >= 3 indexer chunks, q_proj as tagged row
        # slices (None otherwise: q_proj as before).
        qgate = None
        qproj_fill = getattr(self, "_qproj_fill", None)
        if (
            qproj_fill is not None
            and op is self._op
            and not group_qgate
            and not use_shared
            and not self.single_graph
        ):
            qgate = qproj_fill(
                hidden,
                self.q_proj.weight,
                int(metadata.context_lens.shape[0]),
                self.max_query_len,
            )
        output, selected = op(
            (
                torch.nn.functional.linear(hidden, self.q_proj_group_weight)
                if group_qgate
                else self.q_proj(hidden)
                if qgate is None
                else qgate
            ),
            self.k_proj(hidden),
            self.v_proj(hidden),
            self.indexer.index_qk_proj(hidden),
            self.q_norm.weight,
            self.k_norm.weight,
            self.indexer.q_layernorm.weight,
            self.indexer.k_layernorm.weight,
            positions,
            self.rope_cache,
            *self.cache_owners,
            metadata.query_start_loc,
            metadata.context_lens,
            metadata.state_slots,
            metadata.main_block_table,
            metadata.compressed_block_table,
            *(() if rows is None or pick_rows else (rows,)),
            *((shared,) if use_shared else ()),
            **(
                {"k_scale": self._k_scale_float, "v_scale": self._v_scale_float}
                if self.fp8_kv
                else {}
            ),
            **(
                {"merge_check": merge_check}
                if dcp_merge and merge_check is not None
                else {}
            ),
            **({"group_qgate": True} if group_qgate else {}),
            **(
                {"qgate_check": torch.nn.functional.linear(hidden, self.q_proj_group_weight)}
                if qgate_check
                else {}
            ),
        )
        if pick_rows:
            keep = (rows >= 0)[:, None]
            picked = rows.clamp_min(0)
            output = torch.where(keep, output[picked], 0)
            selected = torch.where(keep, selected[picked], -1)
        sink = getattr(self, "_selection_sink", None)
        if sink is not None and rows is None:
            # The target's selection for the MTP draft (bind_shared_selection).
            # Both writes go through the donating row update: a slice copy_
            # into the buffer copied all of it every step (~42 us at 8192 rows).
            update_rows_(sink, selected)
        dump = getattr(self, "_selection_dump", None)
        if dump is not None and rows is None:
            # VLLM_TPU_QSA_SEL_DUMP (debug): this layer's selection for the
            # runner to save on sampled steps (selection_dump.py).
            update_rows_(dump, selected[: dump.shape[0]])
        return output, selected

    def step_plan_key(self) -> tuple:
        """q38 QSAGLUE-2: the statics a step plan depends on. A layer consumes
        a plan only when its key equals the building layer's (compressed /
        main slots differ between layers and are not in it: the plan's fields
        do not depend on them, which the CPU proof checks per slot)."""
        kw = self._row_shard_dcp_op.keywords
        return (
            int(kw["compress_ratio"]),
            int(kw["token_topk"]),
            int(kw.get("max_query_len", 1)),
            int(self.tp_size),
            int(self.main_kv_dcp),
            int(self.index_n_heads),
            int(self.index_head_dim),
        )

    def step_plan_touch(self, positions, metadata: "QSAMetadata") -> None:
        """q38 QSAGLUE-6 (U2, VLLM_TPU_QSA_STEP_PLAN): read the plan op's tensor
        operands in its operand order before ``qsa_step_plan`` decides whether
        this graph takes the plan. Dynamo lifts a tensor to a graph input when it
        first reads it, so the row-shard traces (the plan op reads these before
        the layers) and the row-plain traces (the layer reads them after its
        projections) would otherwise number their placeholders differently and
        shape_variants could not hand a bucket between them. Shapes only: no
        graph op, no value read, no import, no logging."""
        per_layer = cast(dict[str, AttentionMetadata], get_forward_context().attn_metadata)
        for tensor in (
            metadata.query_start_loc,
            metadata.context_lens,
            positions,
            self.cache_owners[0],
            per_layer[self.compressed_cache_name].block_tables,
            self.row_shard_index,
            self.dcp_rank,
        ):
            tensor.shape  # noqa: B018 - the read is the point (see above)

    def qsa_step_plan(self, tokens: int, positions, metadata: "QSAMetadata"):
        """q38 QSAGLUE-2 (VLLM_TPU_QSA_STEP_PLAN): ``(key, plan tensors)`` for a
        graph of ``tokens`` rows that takes the row-sharded owned-group indexer,
        else None. One ``qwen4_exp::qsa_step_plan`` op; the backbone passes the
        result to every QSA layer (``qsa_plan``). No import and no logging here
        (inside the fullgraph Dynamo capture)."""
        op = getattr(self, "_step_plan_op", None)
        row_op = getattr(self, "_row_shard_dcp_op", None)
        if op is None or row_op is None or not compressed_row_shard_applies(
            int(tokens),
            int(metadata.context_lens.shape[0]),
            self.tp_size // self.main_kv_dcp,
            self.max_query_len,
            int(getattr(self, "row_shard_min_rows", 0)),
        ):
            return None
        per_layer = cast(dict[str, AttentionMetadata], get_forward_context().attn_metadata)
        table = cast(torch.Tensor, per_layer[self.compressed_cache_name].block_tables)
        kw = row_op.keywords
        tensors = op(
            metadata.query_start_loc,
            metadata.context_lens,
            positions,
            self.cache_owners[0],
            table,
            torch.div(self.row_shard_index, self.main_kv_dcp, rounding_mode="floor"),
            self.dcp_rank,
            compress_ratio=int(kw["compress_ratio"]),
            token_topk=int(kw["token_topk"]),
            shard_size=self.tp_size // self.main_kv_dcp,
            dcp_size=int(self.main_kv_dcp),
            compressed_slot=int(kw.get("compressed_slot", 0)),
            main_slot=int(kw.get("main_slot", -1)),
            max_query_len=int(kw.get("max_query_len", 1)),
            index_heads=int(self.index_n_heads),
            index_dim=int(self.index_head_dim),
        )
        return self.step_plan_key(), tuple(tensors)

    def _row_shard_applies(self, hidden, metadata: QSAMetadata) -> bool:
        """q38 BLSTACK-IDX: whether this graph takes the row-sharded owned-group
        indexer (static per graph). No import and no logging here (inside the
        fullgraph Dynamo capture); the select step logs each traced shape."""
        return compressed_row_shard_applies(
            int(hidden.shape[0]),
            int(metadata.context_lens.shape[0]),
            self.tp_size // self.main_kv_dcp,
            self.max_query_len,
            int(getattr(self, "row_shard_min_rows", 0)),
        )

    def select_for_kernel(self, hidden, positions, metadata: QSAMetadata):
        """Cache writes and the indexer only; the attention runs in the Qwen3.8
        segment megakernel (``QSASparseAttnBlock``). Returns its extra inputs:
        ``[pool, q, gate, pages, kv_lens, head-pair offset, (k, v) scales]``."""
        if getattr(self, "_selection_sink", None) is not None:
            # The select op returns no `selected`, so the MTP draft's shared selection
            # (bind_shared_selection) would go stale on in-kernel steps. The served MK paths
            # keep this layer on `attend` (segment_call.attention_rows unset); enabling
            # in-kernel attention on the sink layer needs the select op to return `selected`.
            raise NotImplementedError(
                "select_for_kernel on the shared-selection sink layer: the draft's selection "
                "would not be written (VLLM_TPU_QSA_DRAFT_SHARED_SELECTION)"
            )
        assert self.pooled, "in-kernel QSA attention reads the unified pool"
        per_layer = cast(dict[str, AttentionMetadata], get_forward_context().attn_metadata)
        metadata = replace(
            metadata,
            state_slots=cast(torch.Tensor, per_layer[self.prefix + ".raw_ring"].block_tables),
            main_block_table=cast(torch.Tensor, per_layer[self.main_cache_name].block_tables),
            compressed_block_table=cast(
                torch.Tensor, per_layer[self.compressed_cache_name].block_tables
            ),
        )
        scales = (
            {"k_scale": self._k_scale_float, "v_scale": self._v_scale_float}
            if self.fp8_kv
            else {}
        )
        if self._select_op is None:
            raise RuntimeError(
                "select_for_kernel needs VLLM_TPU_MEGAKERNEL set at construction "
                "(the select op is not built lazily inside forward)"
            )
        select = self._select_op
        if getattr(self, "_shard_select_op", None) is not None:
            select = self._shard_select_op
        q, gate, pages, kv_lens = select(
            self.q_proj(hidden),
            self.k_proj(hidden),
            self.v_proj(hidden),
            self.indexer.index_qk_proj(hidden),
            self.q_norm.weight,
            self.k_norm.weight,
            self.indexer.q_layernorm.weight,
            self.indexer.k_layernorm.weight,
            positions,
            self.rope_cache,
            *self.cache_owners,
            metadata.query_start_loc,
            metadata.context_lens,
            metadata.state_slots,
            metadata.main_block_table,
            metadata.compressed_block_table,
            **scales,
        )
        dev = hidden.device
        offset = torch.full((1,), self.main_slot, dtype=torch.int32, device=dev)
        kv_scales = torch.tensor(
            [scales.get("k_scale", 1.0), scales.get("v_scale", 1.0)],
            dtype=torch.float32,
            device=dev,
        )
        return [self.cache_owners[0], q, gate, pages, kv_lens, offset, kv_scales]

    def forward(self, hidden, positions, metadata: QSAMetadata):
        return self.forward_with_indices(hidden, positions, metadata)[0]
