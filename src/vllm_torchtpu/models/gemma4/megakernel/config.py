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
"""Geometry, KV-pool layout, and tiling configuration for Gemma 4 decode MK."""

from __future__ import annotations

import dataclasses
from enum import StrEnum
from typing import Any

LANE = 128
FP8_PACKING = 4
TP_AXIS_NAME = "tp"
# Sequences per HBM->SMEM global block-table DMA chunk (matches 8-row TPU tile).
BT_G_BG = 8
# Keep the global block table inline in 1D SMEM when at most this many bytes;
# otherwise stream (BT_G_BG, mp_pad) int32 chunks from HBM per global layer.
BT_G_SMEM_INLINE_LIMIT = 256 * 1024


def _align_up(n: int, a: int) -> int:
    return ((n + a - 1) // a) * a


class ActMode(StrEnum):
    """Activation precision for FP8-weight linear projections."""

    W8A8 = "w8a8"
    W8A16 = "w8a16"
    # Quantize activations to FP8 E4M3 (matching W8A8 numerics) then hold as
    # BF16 for the MXU dot when B is smaller than the 32-row FP8 sublane tile.
    W8A8_BF16_LHS = "w8a8_bf16_lhs"


class KVWriteMode(StrEnum):
    """How newly computed decode-token KV entries are written into HBM pools."""

    # Direct in-kernel async DMA write with pallas_call input_output_aliases.
    FUSED_ALIAS = "fused_alias"
    # Direct in-kernel async DMA write to read-only-declared HBM ref paired
    # with outer buffer donation (avoids Mosaic copy on communicating calls).
    FUSED_INPLACE = "fused_inplace"
    # Emit new KV buffers from the megakernel and scatter in a second
    # non-communicating aliased Pallas call.
    SPLIT = "split"


class KVLayout(StrEnum):
    """4D shared FP8 KV-pool memory layout."""

    # LBNHC / HEAD_ALONG_SUBLANE: (num_blocks, page_size, 4, words_per_row).
    NHD = "nhd"
    # LBHNC / SEQ_ALONG_LANE: (num_blocks, words_per_row, 4, page_size=128).
    HND = "hnd"


class ARMode(StrEnum):
    """In-kernel TP remote-DMA all-reduce algorithm."""

    # One-shot all-to-all to all tp-1 peers (canonical XOR binary-tree sum).
    DIRECT = "direct"
    # Hierarchical D2D reduce-scatter (H/2) + ICI XOR + D2D all-gather (TP=4/8).
    HIER = "hier"


class AttnDotMode(StrEnum):
    """QK contraction orientation inside the paged GQA decode loop."""

    Q_KT = "q_kt"
    K_QT_BF16 = "k_qt_bf16"
    K_QT_FP8 = "k_qt_fp8"


@dataclasses.dataclass(frozen=True)
class SmallsLayout:
    """128-lane-aligned float32 offsets of one layer's packed 1D parameters."""

    in_norm: int
    post_attn_norm: int
    pre_ff_norm: int
    post_ff_norm: int
    qkv_s: int
    o_s: int
    gu_s: int
    dn_s: int
    q_norm: int
    k_norm: int
    scalars: int  # lane 0..127 holds layer_scalar (broadcast)
    width: int


@dataclasses.dataclass(frozen=True)
class Gemma4MKGeometry:
    """Per-rank and global geometry for a dense Gemma 4 decoder stack.

    Supports any repeating `(swa_per_cycle * sliding + 1 * full)` layer pattern
    (Gemma 4 31B is `num_cycles=10, swa_per_cycle=5`, i.e. 60 layers), as well
    as single-layer test configs (`swa_per_cycle=1, has_global=False` or
    `swa_per_cycle=0, has_global=True`).
    """

    hidden_size: int
    intermediate_size: int
    num_attention_heads: int
    num_kv_heads_sliding: int
    head_dim_sliding: int
    sliding_window: int
    num_kv_heads_global: int
    head_dim_global: int
    attention_k_eq_v: bool
    rms_norm_eps: float
    rope_theta_sliding: float
    rope_theta_global: float
    partial_rotary_factor_global: float
    tp_size: int
    num_cycles: int = 10
    swa_per_cycle: int = 5
    has_global: bool = True
    sm_scale: float = 1.0

    def __post_init__(self) -> None:
        if self.tp_size <= 0:
            raise ValueError(f"tp_size must be positive, got {self.tp_size}")
        if self.num_attention_heads % self.tp_size != 0:
            raise ValueError(
                f"num_attention_heads={self.num_attention_heads} not divisible "
                f"by tp_size={self.tp_size}"
            )
        if self.intermediate_size % self.tp_size != 0:
            raise ValueError(
                f"intermediate_size={self.intermediate_size} not divisible "
                f"by tp_size={self.tp_size}"
            )
        if self.hidden_size % LANE != 0 or self.inter_tp % LANE != 0:
            raise ValueError(
                f"hidden_size={self.hidden_size} and inter_tp={self.inter_tp} "
                f"must be multiples of {LANE}"
            )
        if self.head_dim_sliding % LANE != 0 or self.head_dim_global % LANE != 0:
            raise ValueError("head dimensions must be multiples of 128")
        if self.num_cycles <= 0 or (self.swa_per_cycle == 0 and not self.has_global):
            raise ValueError("geometry must contain at least one layer")
        if self.num_kv_heads_sliding >= self.tp_size:
            if self.num_kv_heads_sliding % self.tp_size != 0:
                raise ValueError("sliding KV heads must divide or be divided by TP")
        elif self.tp_size % self.num_kv_heads_sliding != 0:
            raise ValueError("sliding KV heads must divide or be divided by TP")
        if self.num_kv_heads_global >= self.tp_size:
            if self.num_kv_heads_global % self.tp_size != 0:
                raise ValueError("global KV heads must divide or be divided by TP")
        elif self.tp_size % self.num_kv_heads_global != 0:
            raise ValueError("global KV heads must divide or be divided by TP")
        if self.nh_tp % 2 != 0:
            raise ValueError(f"local num_heads={self.nh_tp} must be even")

    @property
    def cycle_len(self) -> int:
        return self.swa_per_cycle + (1 if self.has_global else 0)

    @property
    def num_layers(self) -> int:
        return self.num_cycles * self.cycle_len

    @property
    def num_sliding_layers(self) -> int:
        return self.num_cycles * self.swa_per_cycle

    @property
    def num_global_layers(self) -> int:
        return self.num_cycles if self.has_global else 0

    @property
    def layer_is_global(self) -> tuple[bool, ...]:
        return tuple(
            self.has_global and (i % self.cycle_len == self.swa_per_cycle)
            for i in range(self.num_layers)
        )

    @property
    def nh_tp(self) -> int:
        return self.num_attention_heads // self.tp_size

    @property
    def nkv_s_tp(self) -> int:
        return max(1, self.num_kv_heads_sliding // self.tp_size)

    @property
    def nkv_g_tp(self) -> int:
        return max(1, self.num_kv_heads_global // self.tp_size)

    @property
    def g_s(self) -> int:
        return self.nh_tp // self.nkv_s_tp

    @property
    def g_g(self) -> int:
        return self.nh_tp // self.nkv_g_tp

    @property
    def inter_tp(self) -> int:
        return self.intermediate_size // self.tp_size

    @property
    def q_s(self) -> int:
        return self.nh_tp * self.head_dim_sliding

    @property
    def kv_s(self) -> int:
        return self.nkv_s_tp * self.head_dim_sliding

    @property
    def qkv_s_n(self) -> int:
        return self.q_s + 2 * self.kv_s

    @property
    def q_g(self) -> int:
        return self.nh_tp * self.head_dim_global

    @property
    def kv_g(self) -> int:
        return self.nkv_g_tp * self.head_dim_global

    @property
    def qkv_g_active_n(self) -> int:
        """Columns actually read/computed for global `qkv_proj`."""
        return self.q_g + (self.kv_g if self.attention_k_eq_v else 2 * self.kv_g)

    @property
    def qkv_g_stored_n(self) -> int:
        """Columns stored in vLLM's global `QKVParallelLinear`."""
        return self.q_g + 2 * self.kv_g

    @property
    def s_kv_packs(self) -> int:
        """Number of 4-byte-packed (K, V) u32 groups per sliding token."""
        return _align_up(2 * self.nkv_s_tp, FP8_PACKING) // FP8_PACKING

    @property
    def g_kv_packs(self) -> int:
        """Number of 4-byte-packed (K, V) u32 groups per global token."""
        return _align_up(2 * self.nkv_g_tp, FP8_PACKING) // FP8_PACKING

    @property
    def s_words_per_tok(self) -> int:
        return self.s_kv_packs * self.head_dim_sliding

    @property
    def g_words_per_tok(self) -> int:
        return self.g_kv_packs * self.head_dim_global

    @property
    def s_words_per_tok_hnd(self) -> int:
        """Unpadded u32 words per sliding token under SEQ_ALONG_LANE (HND)."""
        return 2 * self.nkv_s_tp * (self.head_dim_sliding // FP8_PACKING)

    @property
    def g_words_per_tok_hnd(self) -> int:
        """Unpadded u32 words per global token under SEQ_ALONG_LANE (HND)."""
        return 2 * self.nkv_g_tp * (self.head_dim_global // FP8_PACKING)

    def words_per_tok(self, is_global: bool, layout: KVLayout) -> int:
        if layout == KVLayout.HND:
            return self.g_words_per_tok_hnd if is_global else self.s_words_per_tok_hnd
        return self.g_words_per_tok if is_global else self.s_words_per_tok

    @property
    def can_split_kv_g(self) -> bool:
        """Whether global KV is 2x-replicated across adjacent (2k, 2k+1) ranks."""
        return (
            self.has_global
            and self.tp_size >= 2
            and self.tp_size == 2 * self.num_kv_heads_global
            and self.nkv_g_tp == 1
            and self.nh_tp <= 4
        )

    @property
    def rope_angles_sliding(self) -> int:
        return self.head_dim_sliding // 2

    @property
    def rope_angles_global(self) -> int:
        return int(self.head_dim_global * self.partial_rotary_factor_global) // 2

    @property
    def smalls_layout(self) -> SmallsLayout:
        h = self.hidden_size
        qkv_max = _align_up(max(self.qkv_s_n, self.qkv_g_active_n), LANE)
        hd_max = _align_up(max(self.head_dim_sliding, self.head_dim_global), LANE)
        gu = 2 * self.inter_tp
        cur = 0

        def take(n: int) -> int:
            nonlocal cur
            off = cur
            cur += _align_up(n, LANE)
            return off

        return SmallsLayout(
            in_norm=take(h),
            post_attn_norm=take(h),
            pre_ff_norm=take(h),
            post_ff_norm=take(h),
            qkv_s=take(qkv_max),
            o_s=take(h),
            gu_s=take(gu),
            dn_s=take(h),
            q_norm=take(hd_max),
            k_norm=take(hd_max),
            scalars=take(LANE),
            width=cur,
        )

    @classmethod
    def gemma4_31b(
        cls,
        tp_size: int = 2,
        *,
        num_cycles: int = 10,
        swa_per_cycle: int = 5,
        has_global: bool = True,
    ) -> Gemma4MKGeometry:
        return cls(
            hidden_size=5376,
            intermediate_size=21504,
            num_attention_heads=32,
            num_kv_heads_sliding=16,
            head_dim_sliding=256,
            sliding_window=1024,
            num_kv_heads_global=4,
            head_dim_global=512,
            attention_k_eq_v=True,
            rms_norm_eps=1e-6,
            rope_theta_sliding=10000.0,
            rope_theta_global=1000000.0,
            partial_rotary_factor_global=0.25,
            tp_size=tp_size,
            num_cycles=num_cycles,
            swa_per_cycle=swa_per_cycle,
            has_global=has_global,
            sm_scale=1.0,
        )

    @classmethod
    def from_hf_config(cls, hf_config: Any, tp_size: int) -> Gemma4MKGeometry:
        tc = getattr(hf_config, "text_config", hf_config)
        layer_types = list(tc.layer_types)
        if not layer_types:
            raise ValueError("Gemma 4 layer_types is empty")
        if "full_attention" in layer_types:
            first_full = layer_types.index("full_attention")
            period = first_full + 1
            if len(layer_types) % period != 0:
                raise ValueError(
                    f"Non-periodic layer_types (len={len(layer_types)}, "
                    f"first_full={first_full})"
                )
            expected = (["sliding_attention"] * first_full + ["full_attention"]) * (
                len(layer_types) // period
            )
            if layer_types != expected:
                raise ValueError(
                    "Gemma 4 megakernel requires repeating (k*sliding + 1*full) "
                    f"layer_types; got {layer_types[:12]}..."
                )
            swa_per_cycle = first_full
            num_cycles = len(layer_types) // period
            has_global = True
        else:
            if any(t != "sliding_attention" for t in layer_types):
                raise ValueError(f"Unsupported layer_types: {set(layer_types)}")
            swa_per_cycle = 1
            num_cycles = len(layer_types)
            has_global = False

        rope_params = tc.rope_parameters
        s_rope = rope_params["sliding_attention"]
        g_rope = rope_params["full_attention"]
        if s_rope.get("rope_type", "default") != "default":
            raise ValueError(f"Unsupported sliding rope_type: {s_rope}")
        if g_rope.get("rope_type") != "proportional":
            raise ValueError(f"Unsupported global rope_type: {g_rope}")

        plc = getattr(tc, "per_layer_config", None)
        if plc is not None:
            # transformers 5.x guards heterogeneous per-layer attrs (head_dim,
            # num_key_value_heads) on the top-level config; read via
            # per_layer_config and verify uniformity within each layer type.
            s_idxs = [i for i, t in enumerate(layer_types) if t == "sliding_attention"]
            g_idxs = [i for i, t in enumerate(layer_types) if t == "full_attention"]
            s_nkv_set = {int(plc[i].num_key_value_heads) for i in s_idxs}
            s_hd_set = {int(plc[i].head_dim) for i in s_idxs}
            g_nkv_set = {int(plc[i].num_key_value_heads) for i in g_idxs}
            g_hd_set = {int(plc[i].head_dim) for i in g_idxs}
            if any(len(s) > 1 for s in (s_nkv_set, s_hd_set, g_nkv_set, g_hd_set)):
                raise ValueError(
                    "Non-uniform per-layer Gemma 4 attention geometry: "
                    f"swa=({s_nkv_set}, {s_hd_set}), global=({g_nkv_set}, {g_hd_set})"
                )
            nkv_s = next(iter(s_nkv_set)) if s_nkv_set else next(iter(g_nkv_set))
            hd_s = next(iter(s_hd_set)) if s_hd_set else next(iter(g_hd_set))
            nkv_g = next(iter(g_nkv_set)) if g_nkv_set else nkv_s
            hd_g = next(iter(g_hd_set)) if g_hd_set else hd_s
        else:
            nkv_s = int(tc.num_key_value_heads)
            hd_s = int(tc.head_dim)
            nkv_g = int(tc.num_global_key_value_heads)
            hd_g = int(tc.global_head_dim)

        return cls(
            hidden_size=int(tc.hidden_size),
            intermediate_size=int(tc.intermediate_size),
            num_attention_heads=int(tc.num_attention_heads),
            num_kv_heads_sliding=nkv_s,
            head_dim_sliding=hd_s,
            sliding_window=int(tc.sliding_window),
            num_kv_heads_global=nkv_g,
            head_dim_global=hd_g,
            attention_k_eq_v=bool(tc.attention_k_eq_v),
            rms_norm_eps=float(tc.rms_norm_eps),
            rope_theta_sliding=float(s_rope["rope_theta"]),
            rope_theta_global=float(g_rope["rope_theta"]),
            partial_rotary_factor_global=float(
                g_rope.get("partial_rotary_factor", 1.0)
            ),
            tp_size=int(tp_size),
            num_cycles=num_cycles,
            swa_per_cycle=swa_per_cycle,
            has_global=has_global,
            sm_scale=1.0,
        )


@dataclasses.dataclass(frozen=True)
class KVPoolSpec:
    """Static description of the shared 4D FP8 KV pools (`NHD` or `HND`).

    - `NHD` (`LBNHC` / `HEAD_ALONG_SUBLANE`): shape
      `(num_blocks, page_size, 4, words_per_row)`. Native kernel page
      `kp = bt[b, lp] * table_scale` maps to `pool_blk = kp // ppp`, row offset
      `(kp % ppp) * (page_size // ppp)`, where `ppp = words_per_row // wpt`.
    - `HND` (`LBHNC` / `SEQ_ALONG_LANE`): shape
      `(num_blocks, words_per_row, 4, page_size)` with `page_size == 128`.
      Native kernel page `kp` maps to `pool_blk = kp // ppp`, row slice
      `[(kp % ppp) * wpt : (kp % ppp + 1) * wpt]`, with zero KV-head padding.
    """

    num_pools: int
    num_blocks: int
    page_size: int
    words_per_row: int
    num_groups: int
    max_pages_per_seq: int
    layer_to_pool: tuple[int, ...]
    layer_to_group: tuple[int, ...]
    swa_table_scale: int = 1
    global_table_scale: int = 1
    # Whether any layer has non-unit static KV scale (k_scale/v_scale != 1.0).
    has_kv_scales: bool = False
    layout: KVLayout = KVLayout.NHD

    @property
    def is_hnd(self) -> bool:
        return self.layout == KVLayout.HND

    def s_wpt(self, geom: Gemma4MKGeometry) -> int:
        return geom.words_per_tok(False, self.layout)

    def g_wpt(self, geom: Gemma4MKGeometry) -> int:
        return geom.words_per_tok(True, self.layout)

    def validate(self, geom: Gemma4MKGeometry) -> None:
        if len(self.layer_to_pool) != geom.num_layers:
            raise ValueError("layer_to_pool length mismatch")
        if len(self.layer_to_group) != geom.num_layers:
            raise ValueError("layer_to_group length mismatch")
        if self.is_hnd:
            if self.page_size != LANE:
                raise ValueError(
                    f"HND (SEQ_ALONG_LANE) requires page_size={LANE}, "
                    f"got {self.page_size}"
                )
            for label, hd, wpt in (
                ("sliding", geom.head_dim_sliding, self.s_wpt(geom)),
                ("global", geom.head_dim_global, self.g_wpt(geom)),
            ):
                if hd % (8 * FP8_PACKING) != 0:
                    raise ValueError(f"HND {label} head_dim={hd} not 32-aligned")
                if wpt % 8 != 0 or self.words_per_row % wpt != 0:
                    raise ValueError(
                        f"HND {label} words_per_tok={wpt} incompatible with "
                        f"pool words_per_row={self.words_per_row}"
                    )
            return
        if self.words_per_row % LANE != 0:
            raise ValueError(f"words_per_row={self.words_per_row} not 128-aligned")
        for label, wpt in (
            ("sliding", geom.s_words_per_tok),
            ("global", geom.g_words_per_tok),
        ):
            if self.words_per_row % wpt != 0:
                raise ValueError(
                    f"{label} words_per_tok={wpt} does not divide "
                    f"words_per_row={self.words_per_row}"
                )
            tpr = self.words_per_row // wpt
            if self.page_size % tpr != 0:
                raise ValueError(
                    f"page_size={self.page_size} not divisible by {label} "
                    f"toks_per_row={tpr}"
                )
            if (self.page_size // tpr) % 8 != 0:
                raise ValueError(
                    f"{label} rows_per_native_page={self.page_size // tpr} "
                    "must be a multiple of 8"
                )

    @property
    def pool_shape(self) -> tuple[int, int, int, int]:
        if self.is_hnd:
            return (self.num_blocks, self.words_per_row, FP8_PACKING, self.page_size)
        return (self.num_blocks, self.page_size, FP8_PACKING, self.words_per_row)

    def s_toks_per_row(self, geom: Gemma4MKGeometry) -> int:
        return self.words_per_row // self.s_wpt(geom)

    def g_toks_per_row(self, geom: Gemma4MKGeometry) -> int:
        return self.words_per_row // self.g_wpt(geom)


@dataclasses.dataclass(frozen=True)
class TileConfig:
    """Static tiling and scheduling parameters for one `(tp_size, B)` bucket.

    All four linear projections (`qkv`, `o`, `gate_up`, `down`) are N-tiled
    (`W[:, c0:c0+tn]`): each tile contracts over the full `K` in one
    `dot_general`, avoiding a large float32 VMEM accumulator while matching
    contiguous K-slice HBM DMA bandwidth on TPU7x.
    """

    act_mode: ActMode = ActMode.W8A8
    act_quant_bf16: bool = False
    qkv_s_tn: int = 1024
    qkv_g_tn: int = 1024
    o_s_tn: int = 1792
    o_g_tn: int = 768
    gu_tn: int = 1536  # column tile within each of gate (I_tp) and up (I_tp)
    dn_tn: int = 768
    w_nbuf: int = 3
    kv_nbuf: int = 12
    kv_nbuf_g: int | None = None  # defaults to kv_nbuf when None
    # Extra VMEM lanes appended to each KV slot row to avoid 32-bank conflicts
    # on strided 128-lane loads (1024 + 128 = 1152 = 9 * 128, gcd(9, 32) == 1).
    kv_pad_lanes: int = 128
    # Number of KV-page worklist items batched into one dot_general per step.
    attn_btile_s: int = 4
    attn_btile_g: int = 8
    # Logical KV tile size in tokens (must divide pool page_size=256).
    # Smaller tiles (e.g. 128) halve partial-page compute waste at mid context.
    swa_tile_sz: int = 256
    glb_tile_sz: int = 256
    # Stitch each sequence's new decode KV token directly into its last VMEM
    # KV tile slot instead of running a separate fold_new_token epilogue.
    stitch_new_kv: bool = True
    # Where to issue FUSED_INPLACE new-KV HBM writebacks:
    # "in_attn" (on is_last), "before_attn", or "after_attn".
    kv_write_pos: str = "in_attn"
    # Coalesce the two partial SWA boundary tiles (sz0 + sz1 <= swa_tile_sz)
    # into one VMEM slot so ctx >= sliding_window never adds an extra tile.
    coalesce_swa_boundary: bool = True
    # Zero-mask invalid KV rows before unpacking (True), or zero scoped kv_buf
    # once per layer and avoid fetching the invalid odd-tail half-row (False).
    mask_invalid_kv: bool = False
    # Fuse layer l+1's input RMSNorm + FP8 quant into layer l's ar_mlp pass.
    fuse_next_in_norm: bool = False
    # Use lax.fori_loop in start_o_prefetch to shrink attn_step LLO DMA count.
    fori_o_prefetch: bool = True
    # Split attn loop around o_trig_step so start_o_prefetch sits outside it.
    split_attn_o_loop: bool = False
    # Pipeline TP remote-DMA sends per N-tile inside o_proj and down_proj.
    pipe_ar: bool = True
    # Use lax.fori_loop over Q tiles in qkv (reduces LLO bundles/IMEM).
    fori_qkv: bool = True
    # Allocate kv_buf, q_u32, ao_q, mid, mid_q with disjoint pl.run_scoped.
    scoped_vmem: bool = True
    kv_write_mode: KVWriteMode = KVWriteMode.FUSED_INPLACE
    attn_dot_mode: AttnDotMode = AttnDotMode.Q_KT
    # Keep a single continuous weight DMA ring across o -> gu -> dn -> next qkv.
    cross_prefetch: bool = True
    # Batch all KV heads in one dot_general (kept for config compatibility).
    attn_batch_all_heads: bool = True
    # Use exp2 with pre-scaled Q (q * log2(e)) in attention softmax.
    use_exp2: bool = True
    # Double global KV ring slots when toks_per_row > 1 (same VMEM footprint).
    split_global_kv_slots: bool = True
    # Single-sequence full-interior fast-path for global attention (single Q
    # load, unmasked btile*ts dot_general, single bswitch DMA refill, chunk sem).
    fast_glb_attn: bool = True
    # Optional sub-chunk size (pages) for QK/PV inside fast_glb_attn (0 = btile).
    fast_g_sub: int = 0
    # Coalesce paired (2*blk, 2*blk+1) subpage_split=2 pages into one DMA in
    # fast_glb_attn refill (256 KiB on TP=4 HND, 1 MiB on TP=2 NHD).
    coalesce_sp2_dma: bool = False
    # In-kernel TP all-reduce algorithm (HIER uses D2D-RS + ICI-XOR + D2D-AG).
    ar_mode: ARMode = ARMode.DIRECT
    # Pair of 1-hop inter-chip XOR masks for TP=8 HIER AR: (2, 4) for row-major
    # 2x2 chip order, (2, 6) for Gray-code 2x2 ring order.
    ar_ici_xors: tuple[int, int] = (2, 4)
    # Intra-pair (me ^ 1) D2D split-KV (FlashDecoding) for 2x-replicated global
    # KV heads (e.g. TP=8, n_kv_global=4). Halves global KV read BW per TC.
    split_kv_g: bool = False
    # Ring-buffer slots for async HND full-page tail writebacks (FUSED_*).
    hnd_wb_nbuf: int = 4
    # In HND fast_glb_attn, defer loading V until after QK + softmax.
    hnd_split_kv_load: bool = True
    # Uniform query tokens per request (1 = pure decode, k+1 = MTP verify).
    tokens_per_req: int = 1
    # Global block-table placement: None = auto (inline SMEM if <= 256 KiB,
    # else HBM->SMEM streaming in BT_G_BG=8 sequence chunks).
    stream_bt_g: bool | None = None
    bt_g_nbuf: int | None = None
    # Row chunk for RMSNorm / FP8 quantization to cap VREG pressure.
    vpu_row_chunk: int = 32
    vmem_mib: int = 62
    disable_bounds_checks: bool = True
    scopes: int = 0
    # Optional diagnostic: skip subsets ("kv", "attn", "comm", "dense").
    skip: frozenset[str] = frozenset()


def _pick_divisor(total: int, candidates: tuple[int, ...]) -> int:
    for c in candidates:
        if total >= c and total % c == 0:
            return c
    return total


def swa_window_pages(geom: Gemma4MKGeometry, page_size: int) -> int:
    """Maximum distinct pool pages spanned by one sliding window."""
    return (geom.sliding_window + page_size - 1) // page_size + 1


def max_reqs_for_bucket(batch_size: int, tokens_per_req: int = 1) -> int:
    """Padded request-slot capacity (multiple of BT_G_BG=8) for `(B_rows, T)`."""
    if tokens_per_req <= 1:
        return batch_size
    return _align_up(max(1, batch_size // tokens_per_req), BT_G_BG)


def resolve_bt_g_plan(
    geom: Gemma4MKGeometry,
    pool_spec: KVPoolSpec,
    batch_size: int,
    tiles: TileConfig,
) -> tuple[bool, int, int, tuple[int, ...]]:
    """Return `(stream, mp_pad, nbuf, glb_groups)` for the global block table."""
    max_r = max_reqs_for_bucket(batch_size, tiles.tokens_per_req)
    glb_groups = tuple(
        sorted(
            {
                pool_spec.layer_to_group[i]
                for i in range(geom.num_layers)
                if geom.layer_is_global[i]
            }
        )
    )
    n_gg = len(glb_groups)
    if n_gg == 0:
        return False, 0, 0, ()
    inline_bytes = n_gg * max_r * pool_spec.max_pages_per_seq * 4
    stream = (
        inline_bytes > BT_G_SMEM_INLINE_LIMIT
        if tiles.stream_bt_g is None
        else bool(tiles.stream_bt_g)
    )
    if not stream:
        return False, pool_spec.max_pages_per_seq, 0, glb_groups
    mp_pad = _align_up(max(1, pool_spec.max_pages_per_seq), LANE)
    max_bg = max_r // BT_G_BG
    slot_bytes = BT_G_BG * mp_pad * 4
    want_nb = (
        tiles.bt_g_nbuf
        if tiles.bt_g_nbuf is not None
        else (4 if slot_bytes <= 32 * 1024 else 2)
    )
    nb = min(max_bg, max(2, want_nb)) if max_bg >= 2 else 1
    return True, mp_pad, nb, glb_groups


def estimate_smem_bytes(
    geom: Gemma4MKGeometry,
    pool_spec: KVPoolSpec,
    batch_size: int,
    tiles: TileConfig,
) -> int:
    """Estimate total SMEM bytes (inputs + scratch) for `(geom, pool_spec, B)`."""
    p_sz = pool_spec.page_size
    max_r = max_reqs_for_bucket(batch_size, tiles.tokens_per_req)
    n_tail = 2 if tiles.tokens_per_req > 1 else 1
    sw_pages = swa_window_pages(geom, p_sz)
    bt_swa_b = pool_spec.num_groups * max_r * sw_pages * 4
    bt_tail_b = pool_spec.num_groups * max_r * n_tail * 4
    stream, mp_pad, nb, glb_groups = resolve_bt_g_plan(
        geom, pool_spec, batch_size, tiles
    )
    if stream:
        bt_g_b = nb * BT_G_BG * mp_pad * 4
    else:
        bt_g_b = max(1, len(glb_groups) * max_r * pool_spec.max_pages_per_seq) * 4
    max_swa_tiles = (geom.sliding_window + tiles.swa_tile_sz - 1) // (
        tiles.swa_tile_sz
    ) + 1
    wl_s_b = 4 * (max(1, max_r * max_swa_tiles) + tiles.attn_btile_s) * 4
    if pool_spec.is_hnd:
        g_spb = 1
    else:
        g_tpr = pool_spec.g_toks_per_row(geom)
        g_rpt = tiles.glb_tile_sz // g_tpr
        g_spb = (
            p_sz // g_rpt
            if (tiles.split_global_kv_slots or tiles.glb_tile_sz < p_sz)
            else 1
        )
    kv_nb_g = tiles.kv_nbuf if tiles.kv_nbuf_g is None else tiles.kv_nbuf_g
    g_slots = kv_nb_g * g_spb
    g_chunks = max(1, g_slots // max(1, tiles.attn_btile_g))
    n_b_vecs = 5 if (tiles.split_kv_g and geom.can_split_kv_g) else 4
    meta_b = (n_b_vecs * max_r + 2 * g_slots + g_chunks + 5 * geom.num_layers + 12) * 4
    return bt_swa_b + bt_tail_b + bt_g_b + wl_s_b + meta_b


def _tiled_bytes(rows: int, cols: int, itemsize: int, lead: int = 1) -> int:
    """Approximate TPU VMEM byte footprint with (8*pack, 128) 2D tiling."""
    pack = max(1, 4 // itemsize)
    return lead * _align_up(rows, 8 * pack) * _align_up(cols, LANE) * itemsize


def estimate_vmem_bytes(
    geom: Gemma4MKGeometry,
    pool_spec: KVPoolSpec,
    batch_size: int,
    tiles: TileConfig,
) -> int:
    """Pure-Python VMEM estimate (persistent + peak scoped) for bucket gating."""
    h, i_tp, tp = geom.hidden_size, geom.inter_tp, geom.tp_size
    b = batch_size
    p_sz, wpr = pool_spec.page_size, pool_spec.words_per_row
    w_shapes = [(h, tiles.gu_tn), (i_tp, tiles.dn_tn)]
    if geom.num_sliding_layers > 0:
        w_shapes += [(h, tiles.qkv_s_tn), (geom.q_s, tiles.o_s_tn)]
    if geom.num_global_layers > 0:
        w_shapes += [(h, tiles.qkv_g_tn), (geom.q_g, tiles.o_g_tn)]
    bank_b = max(_tiled_bytes(r, c, 1) for r, c in w_shapes)
    lhs_sz = 1 if tiles.act_mode == ActMode.W8A8 else 2
    do_aq = tiles.act_mode in (ActMode.W8A8, ActMode.W8A8_BF16_LHS)
    persist = (
        tiles.w_nbuf * bank_b
        + 2 * geom.smalls_layout.width * 4
        + h * 4
        + 2 * _tiled_bytes(b, h, 2)  # res, send
        + _tiled_bytes(b, h, lhs_sz)  # xq
        + _tiled_bytes(b, LANE, 4)  # xs
    )
    q_len = tiles.tokens_per_req
    max_r = max_reqs_for_bucket(b, q_len)
    if pool_spec.is_hnd:
        n_bcol = (b + LANE - 1) // LANE
        persist += n_bcol * wpr * FP8_PACKING * LANE
        if q_len > 1:
            persist += b * FP8_PACKING * max(geom.s_words_per_tok, geom.g_words_per_tok)
        if tiles.kv_write_mode != KVWriteMode.SPLIT:
            persist += tiles.hnd_wb_nbuf * wpr * FP8_PACKING * LANE
    else:
        persist += b * FP8_PACKING * wpr
    if tp > 1:
        if tiles.ar_mode == ARMode.HIER and tp in (4, 8):
            n_st = 3 if tp == 4 else 4
            persist += _tiled_bytes(b, h // 2, 2, lead=2 * n_st + 1)
        else:
            persist += _tiled_bytes(b, h, 2, lead=2 * (tp - 1))
    q_sr = _align_up(geom.nh_tp // 2, 8)
    if tiles.split_kv_g and geom.can_split_kv_g:
        sk_rows = _align_up(2 * q_len * geom.nh_tp, 8)
        persist += _tiled_bytes(q_sr, LANE, 4, lead=(geom.head_dim_global // LANE) * b)
        persist += _tiled_bytes(sk_rows, geom.head_dim_global + LANE, 4, lead=2 * max_r)
    kv_nb_g = tiles.kv_nbuf if tiles.kv_nbuf_g is None else tiles.kv_nbuf_g
    if pool_spec.is_hnd:
        s_kv_b = tiles.kv_nbuf * pool_spec.s_wpt(geom) * FP8_PACKING * LANE
        g_kv_b = kv_nb_g * pool_spec.g_wpt(geom) * FP8_PACKING * LANE
    else:
        wpr_v = wpr + tiles.kv_pad_lanes
        s_kv_b = tiles.kv_nbuf * p_sz * FP8_PACKING * wpr_v
        g_kv_b = kv_nb_g * p_sz * FP8_PACKING * wpr_v
    need_row_kv = (not pool_spec.is_hnd) or (q_len > 1)
    swa_b = (
        s_kv_b
        + _tiled_bytes(q_sr, LANE, 4, lead=(geom.head_dim_sliding // LANE) * b)
        + (_tiled_bytes(b, tiles.qkv_s_tn, 1) if need_row_kv else 0)
        if geom.num_sliding_layers > 0
        else 0
    )
    glb_b = (
        g_kv_b
        + _tiled_bytes(q_sr, LANE, 4, lead=(geom.head_dim_global // LANE) * b)
        + (
            0
            if (geom.attention_k_eq_v or not need_row_kv)
            else _tiled_bytes(b, tiles.qkv_g_tn, 1)
        )
        if geom.num_global_layers > 0
        else 0
    )
    mlp_b = _tiled_bytes(b, i_tp, 2) + (_tiled_bytes(b, i_tp, lhs_sz) if do_aq else 0)
    return persist + max(swa_b, glb_b, mlp_b)


def default_tile_config(
    geom: Gemma4MKGeometry,
    batch_size: int,
    *,
    act_mode: ActMode | None = None,
    act_quant_bf16: bool = False,
    kv_write_mode: KVWriteMode = KVWriteMode.FUSED_INPLACE,
    mask_invalid_kv: bool | None = None,
    page_size: int = 256,
    kv_layout: KVLayout = KVLayout.NHD,
    ar_mode: ARMode | None = None,
    ar_ici_xors: tuple[int, int] = (2, 4),
    fast_glb_attn: bool | None = None,
    split_kv_g: bool | None = None,
    attn_btile_g: int | None = None,
    kv_nbuf_g: int | None = None,
    tokens_per_req: int = 1,
    scopes: int = 0,
) -> TileConfig:
    """Select a valid tile configuration for `(geom, batch_size, kv_layout)`."""
    resolved_act = ActMode.W8A8 if act_mode is None else act_mode
    h = geom.hidden_size
    tp = geom.tp_size
    is_hnd = kv_layout == KVLayout.HND
    # qkv_s_tn must divide q_s and kv_s (and be a multiple of 2*hd_s for pairing).
    qkv_s_tn = _pick_divisor(min(geom.q_s, geom.kv_s), (1024, 512, 256))
    # qkv_g_tn must divide q_g and kv_g.
    qkv_g_tn = _pick_divisor(min(geom.q_g, geom.kv_g), (1024, 512))
    # Prefer multiples of 256 (TPU7x MXU column size) that fit a <=7.875 MiB bank;
    # all candidates must be multiples of LANE=128 (896 divides 2688 & 5376).
    # At TP=8, 896 divides H/2=2688 so HIER AR pipelines Stage-0 D2D-RS per tile.
    if tp == 8:
        o_s_tn = _pick_divisor(h, (896, 1792, 768, 256))
        o_g_tn = _pick_divisor(h, (896, 768, 384, 256))
        dn_tn = _pick_divisor(h, (896, 768, 384, 256))
    else:
        o_s_tn = _pick_divisor(h, (1792, 768, 896, 256))
        o_g_tn = _pick_divisor(h, (768, 896, 384, 256))
        dn_tn = _pick_divisor(h, (768, 384, 256))
    gu_tn = _pick_divisor(geom.inter_tp, (1536, 768, 896, 512, 384, 256))
    w_nbuf = 3
    if is_hnd:
        # 128-tok pages: 4 chunks of bt_g=32 (16 MiB) for B<=128; trim at B>128
        # (MTP verify) so TP=8 split_kv_g retains >=6 MiB VMEM headroom.
        bt_s = 8
        if tp == 8 and batch_size > 128:
            w_nbuf = 2
            kv_nbuf = 32
            kv_nb_g = 48
            bt_g = 16
        else:
            if tp == 8 and batch_size <= 64:
                # 4-deep weight ring (<=46.5 MiB est) hides HBM prefetch behind
                # TP=8 HIER AR latency (~-155 us / -6.7% at T=1 B=8 c=96K).
                w_nbuf = 4
            kv_nbuf = 24 if tp <= 2 else (32 if tp == 4 else 48)
            kv_nb_g = 48 if tp <= 2 else (128 if batch_size <= 128 else 96)
            bt_g = 16 if tp <= 2 else 32
        kv_pad = 0
    else:
        if tp <= 2:
            if batch_size > 128 and tokens_per_req > 4:
                # T=5..8 at B=256 exceed 62 MiB scoped VMEM with w_nbuf=3
                # (62.09-64.20 MiB); w_nbuf=2 saves 7.88 MiB and keeps kv=12/12.
                w_nbuf = 2
            kv_nbuf = 12
            kv_nb_g = 16 if batch_size <= 128 else 12
        else:
            # TP=4/8 NHD has wpr=512 (0.5 MiB/slot, g_spb=1): 24 slots = 12 MiB.
            kv_nbuf = 24 if batch_size <= 128 else 16
            kv_nb_g = 24
        bt_s = 2 if batch_size <= 8 else 4
        bt_g = 8
        kv_pad = 128
    mask_kv = False if mask_invalid_kv is None else mask_invalid_kv
    if attn_btile_g is not None:
        bt_g = attn_btile_g
    if kv_nbuf_g is not None:
        kv_nb_g = kv_nbuf_g
    resolved_ar = (
        (
            ARMode.HIER
            if (tp == 8 or (tp == 4 and batch_size >= 32)) and h % (2 * LANE) == 0
            else ARMode.DIRECT
        )
        if ar_mode is None
        else ar_mode
    )
    resolved_fast_g = True if fast_glb_attn is None else fast_glb_attn
    resolved_sk = False if split_kv_g is None else (split_kv_g and geom.can_split_kv_g)
    tile_sz = LANE if is_hnd else min(256, page_size)
    # Keep w_nbuf <= smallest tile count across projections so cross-prefetch
    # stays strictly within one adjacent projection.
    min_nt = min(
        geom.qkv_s_n // qkv_s_tn,
        geom.qkv_g_active_n // qkv_g_tn,
        h // o_s_tn,
        h // o_g_tn,
        2 * (geom.inter_tp // gu_tn),
        h // dn_tn,
    )
    w_nbuf = max(2, min(w_nbuf, min_nt))
    # Cap vpu_row_chunk at a divisor of batch_size (and >= 32 for FP8 when B>=32).
    vpu_rc = 32 if (batch_size >= 32 and batch_size % 32 == 0) else batch_size
    return TileConfig(
        act_mode=resolved_act,
        act_quant_bf16=act_quant_bf16,
        qkv_s_tn=qkv_s_tn,
        qkv_g_tn=qkv_g_tn,
        o_s_tn=o_s_tn,
        o_g_tn=o_g_tn,
        gu_tn=gu_tn,
        dn_tn=dn_tn,
        w_nbuf=w_nbuf,
        kv_nbuf=kv_nbuf,
        kv_nbuf_g=kv_nb_g,
        kv_pad_lanes=kv_pad,
        attn_btile_s=bt_s,
        attn_btile_g=bt_g,
        swa_tile_sz=tile_sz,
        glb_tile_sz=tile_sz,
        mask_invalid_kv=mask_kv,
        fuse_next_in_norm=geom.num_layers >= 2,
        kv_write_mode=kv_write_mode,
        fast_glb_attn=resolved_fast_g,
        ar_mode=resolved_ar,
        ar_ici_xors=ar_ici_xors,
        split_kv_g=resolved_sk,
        tokens_per_req=tokens_per_req,
        vpu_row_chunk=vpu_rc,
        scopes=scopes,
    )
