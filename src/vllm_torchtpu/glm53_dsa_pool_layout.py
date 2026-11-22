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
"""Page geometry of the GLM-5.3-Flash ``dsa`` unified KV + KDA pool.

Under ``VLLM_TPU_GLM53_MLA_IMPL=dsa`` the sparse MLA layers and the KDA layers
share the unified block pool. vLLM sees one page of ``page_bytes`` per block
and region; the TPU runtime backs every region with two owners, each
``num_blocks`` pages deep, whose page sizes add up to exactly ``page_bytes``:

========  ==========================  =========================================
owner     MLA block                   KDA block
========  ==========================  =========================================
``main``  fp8 latent ("nope"),        recurrent (SSM) state, fp32
          one 512-byte row per token
``aux``   packed FP8 Index-K records  short-conv state, fp32
          (one per 4-token pool),
          then the kpool tail ring
========  ==========================  =========================================

GLM-5.3 attention is NoPE (``qk_rope_head_dim = 0``), so there is no RoPE
cache. A block belongs to one cache group at a time, so the MLA and KDA
meanings of a page never overlap. Each owner is exactly the shape its reader
takes, so no kernel reads a strided view of another array: the NoPE-only
sparse MLA kernel donates ``main`` as its latent cache, the Index-K writer and scorer
address ``aux`` through a ``PackedFP8Layout`` with ``page_stride = aux_rows``,
and the KDA op reads its SSM state from ``main`` and its conv state from
``aux``.

Every consumer of these bytes (block-size derivation, the spec normalizer, the
KV-cache manager, the materializer, the KDA op and the pool manifest) takes its
sizes from :func:`glm53_dsa_pool_layout`. This module stays importable without
torch or JAX.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from vllm_torchtpu.gdn_pool_layout import GRANULE_BYTES

if TYPE_CHECKING:
    from vllm.config import VllmConfig

ROW_BYTES = GRANULE_BYTES  # one 128-lane int32 row
ROW_WORDS = ROW_BYTES // 4

GLM53_ARCHITECTURES = frozenset(
    {"Glm5NextForCausalLM", "Glm5NextForConditionalGeneration"}
)
MLA_IMPL_DSA = "dsa"

# Sparse MLA latent: kv_lora_rank fp8 bytes per token (NoPE, no rope part).
_NOPE_BYTES_PER_TOKEN = 512
# Packed FP8 Index-K: 128 fp8 bytes plus one fp32 scale per pool record.
_INDEX_K_RECORD_BYTES = 132
# One tail-ring entry is a 128-wide bf16 key and a 128-wide bf16 gate.
_RING_ENTRY_BYTES = 2 * 128 * 2


def _cdiv(a: int, b: int) -> int:
    return -(-a // b)


def tail_ring_size(kpool: int, num_speculative_tokens: int) -> int:
    """Ring entries per block: ``kpool * next_pow2(ceil((kpool + K) / kpool))``.

    Draft tokens are stashed before acceptance; the ring must hold a whole
    pool plus the speculative window so that a rejected pool-completing draft
    never overwrites the earlier tokens its re-run reads.
    """
    if kpool < 2 or num_speculative_tokens < 0:
        raise ValueError("kpool must be >= 2 and num_speculative_tokens >= 0")
    pools = _cdiv(kpool + num_speculative_tokens, kpool)
    ring = kpool * (1 << (pools - 1).bit_length())
    assert ring >= kpool + num_speculative_tokens
    return ring


@dataclass(frozen=True)
class Glm53DsaPoolLayout:
    """Per-block rows of the two owners of one ``dsa`` pool region.

    All row counts are 512-byte rows; ``*_bytes`` are per block.
    """

    block_size: int
    kpool: int
    num_speculative_tokens: int
    main_rows: int
    aux_rows: int
    # MLA block contents.
    nope_rows: int
    index_k_records: int
    index_k_rows: int
    ring_row0: int
    ring_size: int
    # KDA block contents.
    kda_ssm_bytes: int
    kda_conv_bytes: int
    kda_ssm_rows: int
    kda_conv_rows: int

    @property
    def page_rows(self) -> int:
        return self.main_rows + self.aux_rows

    @property
    def page_bytes(self) -> int:
        """The page vLLM budgets per block and region (both owners)."""
        return self.page_rows * ROW_BYTES

    @property
    def main_bytes(self) -> int:
        return self.main_rows * ROW_BYTES

    @property
    def aux_bytes(self) -> int:
        return self.aux_rows * ROW_BYTES

    @property
    def ring_rows(self) -> int:
        return self.ring_size

    def owner_shapes(self, num_blocks: int) -> dict[str, tuple[int, int, int]]:
        """``uint32`` owner shapes ``[num_blocks, rows, 128]`` of one region."""
        return {
            "main": (num_blocks, self.main_rows, ROW_WORDS),
            "aux": (num_blocks, self.aux_rows, ROW_WORDS),
        }

    def region_bytes(self, num_blocks: int) -> int:
        return num_blocks * self.page_bytes

    def validate(self) -> None:
        if self.main_bytes + self.aux_bytes != self.page_bytes:
            raise AssertionError("GLM dsa owners do not add up to the page")
        if self.nope_rows > self.main_rows or self.kda_ssm_rows > self.main_rows:
            raise AssertionError("GLM dsa main owner is too small")
        if self.ring_row0 < self.index_k_rows:
            raise AssertionError("GLM dsa tail ring overlaps the Index-K records")
        if self.ring_row0 + self.ring_size > self.aux_rows:
            raise AssertionError("GLM dsa tail ring exceeds the aux owner")
        if self.kda_conv_rows > self.aux_rows:
            raise AssertionError("GLM dsa KDA conv state exceeds the aux owner")
        if self.block_size % self.ring_size:
            raise AssertionError("GLM dsa ring must divide the block")


def glm53_dsa_pool_layout(
    *,
    block_size: int,
    kda_local_heads: int,
    kda_head_dim: int,
    kda_conv_kernel_size: int,
    kpool: int = 4,
    num_speculative_tokens: int = 0,
    kv_lora_rank: int = 512,
    index_head_dim: int = 128,
) -> Glm53DsaPoolLayout:
    """Derive the ``dsa`` pool page for one TP rank.

    Args:
        block_size: Manager block size in tokens (see
            :func:`glm53_dsa_block_size`).
        kda_local_heads: KDA heads on this rank (``linear_num_heads / tp``).
        kda_head_dim: KDA head dim.
        kda_conv_kernel_size: KDA short-conv taps.
        kpool: Tokens per Index-K pool.
        num_speculative_tokens: MTP draft tokens (sizes the tail ring).
    """
    if kv_lora_rank != _NOPE_BYTES_PER_TOKEN or index_head_dim != 128:
        raise ValueError("GLM dsa expects kv_lora_rank=512 and index_head_dim=128")
    if block_size % kpool:
        raise ValueError(f"block_size {block_size} must be a multiple of {kpool}")
    records = block_size // kpool
    if records & (records - 1):
        raise ValueError("Index-K records per block must be a power of two")
    ring = tail_ring_size(kpool, num_speculative_tokens)
    if block_size % ring:
        raise ValueError(f"block_size {block_size} must be a multiple of ring {ring}")

    nope_rows = block_size * _NOPE_BYTES_PER_TOKEN // ROW_BYTES
    index_k_rows = _cdiv(records * _INDEX_K_RECORD_BYTES, ROW_BYTES)
    ring_row0 = index_k_rows
    assert _RING_ENTRY_BYTES == ROW_BYTES
    ssm_bytes = kda_local_heads * kda_head_dim * kda_head_dim * 4
    conv_bytes = (kda_conv_kernel_size - 1) * 3 * kda_local_heads * kda_head_dim * 4
    ssm_rows = _cdiv(ssm_bytes, ROW_BYTES)
    conv_rows = _cdiv(conv_bytes, ROW_BYTES)
    main_rows = max(nope_rows, ssm_rows)
    aux_rows = max(ring_row0 + ring, conv_rows)
    layout = Glm53DsaPoolLayout(
        block_size=block_size,
        kpool=kpool,
        num_speculative_tokens=num_speculative_tokens,
        main_rows=main_rows,
        aux_rows=aux_rows,
        nope_rows=nope_rows,
        index_k_records=records,
        index_k_rows=index_k_rows,
        ring_row0=ring_row0,
        ring_size=ring,
        kda_ssm_bytes=ssm_bytes,
        kda_conv_bytes=conv_bytes,
        kda_ssm_rows=ssm_rows,
        kda_conv_rows=conv_rows,
    )
    layout.validate()
    return layout


def glm53_dsa_block_size(kda_local_heads: int, kda_head_dim: int) -> int:
    """Smallest power-of-two block (>= 1024) whose latent rows hold the SSM.

    ``main`` holds one 512-byte latent row per token, so the block must have at
    least as many tokens as the KDA SSM state has rows: 1024 at TP8 (8 heads of
    128 x 128 fp32), 2048 at TP4.
    """
    ssm_rows = _cdiv(kda_local_heads * kda_head_dim * kda_head_dim * 4, ROW_BYTES)
    block = 1024
    while block < ssm_rows:
        block *= 2
    return block


def glm53_dsa_enabled(vllm_config: VllmConfig | Any) -> bool:
    """Whether this config serves GLM-5.3-Flash with sparse (dsa) attention."""
    from vllm_torchtpu import envs as tpu_envs

    model_config = getattr(vllm_config, "model_config", None)
    architecture = getattr(model_config, "architecture", None)
    if architecture not in GLM53_ARCHITECTURES:
        return False
    raw = (tpu_envs.VLLM_TPU_GLM53_MLA_IMPL or "auto").strip().lower()
    if raw == "auto":
        text_config = getattr(model_config, "hf_text_config", None)
        return getattr(text_config, "index_topk", None) is not None
    return raw == MLA_IMPL_DSA


def glm53_dsa_layout_for_config(
    vllm_config: VllmConfig | Any, text_config: Any | None = None
) -> Glm53DsaPoolLayout:
    """The ``dsa`` pool layout of this config's TP rank and MTP setting.

    ``text_config`` overrides the model's text config (the MTP draft passes the
    target text config its layers are built from).
    """
    config: Any = (
        text_config
        if text_config is not None
        else vllm_config.model_config.hf_text_config
    )
    tp_size = int(vllm_config.parallel_config.tensor_parallel_size)
    heads = int(config.linear_num_heads)
    if heads % tp_size:
        raise ValueError(f"linear_num_heads={heads} is not divisible by tp={tp_size}")
    local_heads = heads // tp_size
    head_dim = int(config.linear_head_dim)
    spec_config = getattr(vllm_config, "speculative_config", None)
    num_spec = int(getattr(spec_config, "num_speculative_tokens", 0) or 0)
    return glm53_dsa_pool_layout(
        block_size=glm53_dsa_block_size(local_heads, head_dim),
        kda_local_heads=local_heads,
        kda_head_dim=head_dim,
        kda_conv_kernel_size=int(config.linear_conv_kernel_dim),
        kpool=int(getattr(config, "index_kpool", 4) or 4),
        num_speculative_tokens=num_spec,
        kv_lora_rank=int(config.kv_lora_rank),
        index_head_dim=int(getattr(config, "index_head_dim", 128) or 128),
    )
