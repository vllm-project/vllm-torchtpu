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

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from vllm_torchtpu.logger import init_logger

if TYPE_CHECKING:
    from vllm.config import VllmConfig

logger = init_logger(__name__)

# Architectures whose recurrent layers read and write their state through the
# attention-shaped pool. The Qwen3 and Qwen4Exp families build on
# QwenGatedDeltaNetAttention, which the TPU backend replaces with
# VllmGatedDeltaNetAttention; that subclass
# accepts a single pooled buffer instead of a separate conv/ssm pair.
# KimiLinearForCausalLM runs its KDA layers through the gather/scatter pooled
# op (build_kimi_pooled_kda_op, around the fused conv1d + GDN v3 kernel)
# instead. Other hybrid architectures unpack two state tensors unconditionally,
# so they stay on the per-layer KV caches until they grow a pooled path.
# Extend this set in the same change that adds one.
QWEN_GDN_ARCHITECTURES = frozenset(
    {
        "Qwen3NextForCausalLM",
        "Qwen3_5ForCausalLM",
        "Qwen3_5ForConditionalGeneration",
        "Qwen3_5MoeForCausalLM",
        "Qwen3_5MoeForConditionalGeneration",
        "Qwen4ExpForCausalLM",
        "Qwen4ExpForConditionalGeneration",
        "Qwen4MoeForCausalLM",
        "Qwen4MoeForConditionalGeneration",
    }
)
POOLED_GDN_ARCHITECTURES = QWEN_GDN_ARCHITECTURES | frozenset(
    {
        # Bailing V3 runs its KDA layers through build_kimi_pooled_kda_op.
        "BailingMoeV3ForCausalLM",
        "BailingMoeV3VLForConditionalGeneration",
        # Kimi-Linear and Kimi-K3 run their KDA layers through the gather/scatter
        # pooled op (build_kimi_pooled_kda_op, around the fused conv1d + GDN v3
        # kernel). Kimi-K3's TP32 geometry is validated: prefix-cache hits are
        # byte-identical to misses and GSM8K scores 100/100 with and without the
        # pool.
        "KimiLinearForCausalLM",
        "KimiK3ForConditionalGeneration",
    }
)

# The pooled GDN kernel's state dtypes inside the unified pool are fixed for
# Conv, while SSM follows the layer's declared MambaSpec dtype. Everything
# that describes pool bytes — the kernel's state plan and the Raiden reshard
# manifest — must take its dtypes and sizes from here, so no two consumers can
# disagree about the physical layout.
#
# These are torch dtype *names*, not torch.dtype objects: this module is
# imported by the JAX kernel path and by deviceless tests, so it must stay
# importable without torch.
DEFAULT_POOLED_GDN_CONV_STATE_DTYPE = "torch.float32"
DEFAULT_POOLED_GDN_SSM_STATE_DTYPE = "torch.float32"
_ITEMSIZE_BY_DTYPE = {"torch.bfloat16": 2, "torch.float32": 4}

GRANULE_BYTES = 512
GRANULE_FP32_WORDS = GRANULE_BYTES // 4


def pooled_gdn_ssm_is_wide(head_v_dim: int) -> bool:
    """Whether a value head is wider than one granule of fp32 words.

    The pool stores such a state row-major, `(heads, d_k, d_v)`, like any
    other; GDN v3 always holds pool states in a compact VMEM layout
    (`memory_ref.create_allocs`).
    """
    return head_v_dim > GRANULE_FP32_WORDS


def pooled_gdn_state_dtypes(
    dtypes: tuple[object, ...],
) -> tuple[object, object]:
    """Resolve declared Conv/SSM dtypes to their pooled physical dtypes."""
    return DEFAULT_POOLED_GDN_CONV_STATE_DTYPE, dtypes[1]


def pooled_gdn_state_itemsize(dtype: object) -> int:
    name = str(dtype)
    if not name.startswith("torch."):
        name = f"torch.{name}"
    try:
        return _ITEMSIZE_BY_DTYPE[name]
    except KeyError as exc:
        raise ValueError(f"unsupported pooled GDN state dtype: {dtype}") from exc


def unified_kv_layout_enabled_for_architecture(architecture: str | None) -> bool:
    """Whether `architecture` runs on the attention-shaped unified KV pool.

    Split out of `platforms.tpu_block_size_utils.unified_kv_layout_enabled`
    (which delegates here) so the GDN layer can ask the same question without
    importing `vllm_torchtpu.platforms` -- that package's __init__ pulls in
    TpuPlatform, which imports the layers back.
    """
    from vllm_torchtpu import envs as tpu_envs

    override = tpu_envs.TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL
    if override is not None:
        return override
    return architecture in POOLED_GDN_ARCHITECTURES


def pooled_gdn_conv_state_bytes(*, kernel_size: int, conv_dim: int) -> int:
    """Live bytes of one slot's conv region: (kernel_size - 1) dense bf16
    rows of conv_dim channels. The kernel keeps no spec-decode widening in
    the pool (verify windows roll back via per-slot checkpoints instead);
    two-slot checkpoints store their window's tokens after it
    (`pooled_gdn_two_slot_conv_bytes`)."""
    return (
        (kernel_size - 1)
        * conv_dim
        * pooled_gdn_state_itemsize(DEFAULT_POOLED_GDN_CONV_STATE_DTYPE)
    )


def pooled_gdn_two_slot_conv_bytes(
    *, kernel_size: int, conv_dim: int, num_speculative_tokens: int
) -> int:
    """Bytes of one state block's conv region under two-slot checkpoints: the
    conv state, then each of the verify window's first `num_speculative_tokens`
    tokens' conv inputs and one granule row each of its b and a values."""
    itemsize = pooled_gdn_state_itemsize(DEFAULT_POOLED_GDN_CONV_STATE_DTYPE)
    window_tokens = num_speculative_tokens * (conv_dim + 2 * GRANULE_FP32_WORDS)
    return (
        pooled_gdn_conv_state_bytes(kernel_size=kernel_size, conv_dim=conv_dim)
        + window_tokens * itemsize
    )


def pooled_gdn_ssm_state_bytes(
    *,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    dtype: object = DEFAULT_POOLED_GDN_SSM_STATE_DTYPE,
) -> int:
    """Live bytes of one slot's head-major, dense SSM region in ``dtype``."""
    return num_v_heads * head_k_dim * head_v_dim * pooled_gdn_state_itemsize(dtype)


@dataclass(frozen=True)
class PooledGDNStateLayout:
    ssm_bytes: int
    conv_bytes: int
    token_bytes: int
    ssm_tokens: int
    conv_tokens: int

    @property
    def required_tokens(self) -> int:
        return self.ssm_tokens + self.conv_tokens

    @property
    def required_bytes(self) -> int:
        return self.required_tokens * self.token_bytes

    @property
    def granules_per_token(self) -> int:
        return self.token_bytes // GRANULE_BYTES

    @property
    def ssm_granules(self) -> int:
        return self.ssm_tokens * self.granules_per_token

    @property
    def conv_granules(self) -> int:
        return self.conv_tokens * self.granules_per_token


def derive_pooled_gdn_state_layout(
    *,
    ssm_bytes: int,
    conv_bytes: int,
    token_bytes: int,
) -> PooledGDNStateLayout:
    """Derive the physical token extent of pooled GDN state regions.

    If ssm_bytes cannot be evenly divided into FA token rows, its last row
    is padded.
    """
    if min(ssm_bytes, conv_bytes, token_bytes) <= 0:
        raise ValueError("pooled GDN byte sizes must be positive")
    if token_bytes % GRANULE_BYTES != 0:
        raise ValueError(
            "pooled GDN token rows must be a whole number of "
            f"{GRANULE_BYTES}-byte granules, got {token_bytes}"
        )

    ssm_tokens = (ssm_bytes + token_bytes - 1) // token_bytes
    conv_tokens = 1
    while conv_tokens * token_bytes < conv_bytes:
        conv_tokens *= 2

    return PooledGDNStateLayout(
        ssm_bytes=ssm_bytes,
        conv_bytes=conv_bytes,
        token_bytes=token_bytes,
        ssm_tokens=ssm_tokens,
        conv_tokens=conv_tokens,
    )


def gdn_two_slot_ckpts(num_speculative_tokens: int) -> bool:
    """Whether pooled GDN layers keep two state blocks per request (shared
    feature `gdn_two_slot_ckpts`); only from two drafts up, where it saves
    blocks."""
    from vllm_torchtpu import model_features

    return model_features.current().gdn_two_slot_ckpts and num_speculative_tokens >= 2


def prefill_checkpoint_enabled(vllm_config: VllmConfig) -> bool:
    """Enables checkpoints for pooled GDN with block-aligned prefix hits."""
    from vllm_torchtpu import envs as tpu_envs

    if not tpu_envs.TPU_GDN_PREFILL_CHECKPOINT:
        return False
    cache = vllm_config.cache_config
    parallel = vllm_config.parallel_config
    if cache.mamba_cache_mode != "align":
        return False
    dcp = parallel.decode_context_parallel_size
    dcp_ok = dcp == 1 or (dcp == 2 and tpu_envs.VLLM_TPU_GDN_PREFILL_CKPT_DCP2)
    if not dcp_ok or not unified_kv_layout_enabled_for_architecture(
        vllm_config.model_config.architecture
    ):
        return False
    assert cache.mamba_block_size is not None
    if (
        tpu_envs.VLLM_TPU_USE_TOKAMAX_GDN
        and vllm_config.model_config.architecture in QWEN_GDN_ARCHITECTURES
    ):
        # TODO: Remove this gate once tokamax's fused_conv1d_gdn supports
        # internal prefill checkpoints.
        logger.info_once(
            "GDN internal prefill checkpoints are off: VLLM_TPU_USE_TOKAMAX_GDN=1 "
            "uses tokamax's fused_conv1d_gdn kernel, which does not yet "
            "support internal prefill checkpoints."
        )
        return False
    # vLLM 0.32.0 can hash a partial-hit state copy at the next block boundary
    # without writing it when an internal checkpoint skips that boundary.
    # TODO(https://github.com/vllm-project/vllm/issues/65264): remove this
    # check once the pin has the fix.
    logical_block = cache.mamba_block_size * parallel.prefill_context_parallel_size
    unit = cache.prefix_match_unit
    if unit is None or unit >= logical_block:
        return True
    logger.info_once(
        "GDN internal prefill checkpoints are off: prefix_match_unit=%d is finer "
        "than the logical Mamba block size %d.",
        unit,
        logical_block,
    )
    return False


@dataclass(frozen=True)
class PrefillCheckpointUnits:
    """Units of the prefill checkpoint rule, as the engine core applies it.

    All token sizes are global across PCP ranks: mamba_block_size is
    MambaSpec.block_size * pcp_world_size, the column stride of the Mamba
    block table. cache_hit_alignment_tokens is the prefix-cache hit
    granularity, which places the checkpoint below a chunk's end.
    """

    hash_block_size: int
    cache_hit_alignment_tokens: int
    mamba_block_size: int
    alignment: int
    drop_eagle_block: bool
    num_hash_lookahead_tokens: int = 0

    def fill_offsets(
        self, out: np.ndarray, seq_lens: np.ndarray, query_lens: np.ndarray
    ) -> None:
        """Populates per-request logical query checkpoint offsets into out (0 if none).

        seq_lens (chunk ends) and query_lens (scheduled tokens) cover active
        requests; any padded tail in out is zeroed.
        """
        # Lazy import to avoid a circular import while vllm.platforms initializes.
        from vllm.model_executor.layers.mamba.checkpoint import (
            compute_mamba_prefill_checkpoints,
        )

        out[:] = 0
        # A checkpoint lies at least one hash block past the query start.
        rows = np.flatnonzero(query_lens > self.hash_block_size)
        if rows.size:
            offsets, _ = compute_mamba_prefill_checkpoints(
                [int(n) for n in seq_lens[rows]],
                [int(n) for n in query_lens[rows]],
                hash_block_size=self.hash_block_size,
                mamba_block_size=self.mamba_block_size,
                checkpoint_alignment=self.alignment,
                drop_eagle_block=self.drop_eagle_block,
                cache_hit_alignment_tokens=self.cache_hit_alignment_tokens,
                num_hash_lookahead_tokens=self.num_hash_lookahead_tokens,
            )
            out[rows] = np.asarray(offsets, dtype=np.int32)
