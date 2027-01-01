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
"""MiniMax M3's switchable pieces (slots) and their variants.

``VARIANTS[slot][name]`` is a `Variant`: an implementation (a
``"module:attr"`` import path, or a plain value the model reads) and an
``eligible(vllm_config)`` rule. `profiles.py` lists, per profile, the
variants each slot may use in order of preference; `plan.py` picks the first
eligible one. Nothing here reads the environment or --additional-config.

Most slots are knobs (`KNOBS`): value slots that replaced the model's former
``TPU_MINIMAX_M3_<NAME>`` environment variables, one slot ``<name>`` each.
Their variants are named values (``"on"`` / ``"off"`` for flags, ``"none"``
for an empty string, else the value's spelling), the default first; a new
value is a new entry in ``values`` plus a profile entry, not a new variable.
"""

import dataclasses
import importlib
import math
from collections.abc import Callable
from typing import Any

_PKG = "vllm_torchtpu.models.minimax_m3.experimental"


def _always(vllm_config: Any) -> bool:
    return True


@dataclasses.dataclass(frozen=True)
class Variant:
    #: ``"module:attr"`` (imported by `load`) or a plain value.
    impl: Any
    eligible: Callable[[Any], bool] = _always

    def load(self) -> Any:
        if isinstance(self.impl, str) and _is_target(self.impl):
            module, _, attr = self.impl.partition(":")
            return getattr(importlib.import_module(module), attr)
        return self.impl


def _is_target(value: str) -> bool:
    """A ``"vllm_torchtpu.<module>:<attr>"`` import path (not a plain string
    value such as a lever spec)."""
    module, sep, attr = value.partition(":")
    return bool(sep) and module.startswith("vllm_torchtpu.") and attr.isidentifier()


# Knob kinds: how a recipe value (text, as the environment variable held it)
# parses, with the parsing the variable had.
BOOL = "bool"  # 1 / true / yes / on, 0 / false / no / off (any case)
INT = "int"
NONNEG_INT = "nonneg_int"
NONNEG_FLOAT = "nonneg_float"
FLOAT = "float"
STR = "str"  # surrounding whitespace stripped
TEXT = "text"  # as given; the reader parses it
CHOICE = "choice"  # one of `choices`, as given

_TRUE = ("true", "1", "yes", "on")
_FALSE = ("false", "0", "no", "off")


def value_name(value: Any) -> str:
    """A knob value's variant name."""
    if isinstance(value, bool):
        return "on" if value else "off"
    if value == "":
        return "none"
    return str(value)


@dataclasses.dataclass(frozen=True)
class Knob:
    """A value slot: its kind, its default (what plain `vllm serve` runs) and
    the other values profiles may pick."""

    kind: str
    default: Any
    values: tuple[Any, ...] = ()
    choices: tuple[str, ...] = ()

    def parse(self, text: str | None) -> Any:
        """The value a recipe spelling stands for (None: the default)."""
        if text is None:
            return self.default
        kind = self.kind
        if kind == TEXT:
            return text
        if kind == STR:
            return text.strip()
        if kind == CHOICE:
            if text not in self.choices:
                raise ValueError(f"{text!r} is not one of {self.choices}")
            return text
        if text.strip() == "":
            return self.default
        if kind == BOOL:
            lowered = text.strip().lower()
            if lowered in _TRUE:
                return True
            if lowered in _FALSE:
                return False
            raise ValueError(f"{text!r} is not a boolean")
        if kind in (INT, NONNEG_INT):
            value = int(text)
        elif kind in (FLOAT, NONNEG_FLOAT):
            value = float(text)
            if not math.isfinite(value):
                raise ValueError(f"{text!r} is not finite")
        else:
            raise ValueError(f"unknown knob kind {kind!r}")
        if kind in (NONNEG_INT, NONNEG_FLOAT) and value < 0:
            raise ValueError(f"{text!r} is negative")
        return value

    def variants(self) -> dict[str, Variant]:
        values = (self.default, *self.values)
        if self.kind == BOOL:
            values = (self.default, not self.default)
        return {value_name(v): Variant(v) for v in values}


KNOBS: dict[str, Knob] = {
    # MiniMax-M3 target-model MXFP8 linears run on e4m3 weights with a
    # per-channel power-of-two scale (models/minimax_m3/experimental/quant.py); 0
    # restores
    # the exact bf16 dequantization.
    "fp8_linears": Knob(BOOL, True),
    # MiniMax-M3 e4m3 linears (fp8_linears): token buckets of at
    # most this many rows quantize the activations to e4m3 per token (dynamic
    # abs-max scale) and run the matmul fp8 x fp8 on the MXU instead of
    # upcasting the weights to bf16 (decode buckets: faster on v7x); larger
    # buckets keep bf16 activations, where XLA's fp8 dot plus the quantization
    # measured slower. Changes numerics. 0 (default) keeps bf16 activations.
    # 16384: the PP 8 prefill stage (TP 1), where W8A8 measured faster at
    # every bucket from 1024 to 16384 rows (o_proj K 8192, shared down K 3072).
    "fp8_w8a8_max_rows": Knob(NONNEG_INT, 0, values=(16384, 512)),
    # Smallest token bucket fp8_w8a8_max_rows applies to.
    "fp8_w8a8_min_rows": Knob(NONNEG_INT, 0, values=(1, 256)),
    # MiniMax-M3 DSpark under DCP: write every draft layer's context K/V into
    # its sharded (head-split) cache with one op instead of one op per layer,
    # so the shared token layout, slots and runs are computed once
    # (`cp_draft_attention.write_layers_op`). Applies only when all draft
    # layers are DCP-sharded with one sharding and share one attention
    # metadata; otherwise the per-layer writes run. Default off.
    "dspark_one_kv_write": Knob(BOOL, False),
    # With dspark_one_kv_write armed: compute every draft
    # layer's context K/V with one matmul against their qkv_proj K/V columns
    # concatenated at load (instead of one matmul per layer). Same products.
    "dspark_context_kv_cat": Knob(BOOL, False),
    # MiniMax-M3 DSpark probabilistic drafting when the verifier reads q
    # (real verify, or synthetic acceptance on the full verify): draw on each
    # rank's vocab shard and keep q's logits there; each verify row's q
    # reaches the rank that verifies it by one all-to-all under
    # TPU_SPEC_VERIFY_ROW_SPLIT (else an all-gather of the selected rows).
    # Same draws and same q as the gathered path; no full-vocab gather of the
    # draft logits. Default off (gathered logits).
    "dspark_vp_q": Knob(BOOL, False),
    # Raiden staging (TPU_RAIDEN_STAGING_DMA): give the 1-byte KV pages wider
    # than 512 lanes (MiniMax M3's [16, 4, 1024] main cache) a DMA form, one
    # 512-lane window each, instead of falling back to the XLA gather/scatter
    # pack and unpack for every array. Same bytes in the KV arrays. Default
    # off.
    "raiden_wide_page_dma": Knob(BOOL, False),
    # Spec verify under TPU_SPEC_VERIFY_ROW_SPLIT (non-greedy, standard
    # verify): the LM head's vocab shards of the target rows go out in one
    # all-to-all, each rank receiving its row block (full vocabulary), and
    # only the bonus rows are all-gathered. Same logits values and draws as
    # the gathered path; 1/tp of the target rows' gather bytes and no
    # full-logits row gather. Default off.
    "spec_verify_logit_rows": Knob(BOOL, False),
    # With spec_verify_logit_rows: each rank also takes its block of the
    # bonus rows (the target split's row partition) in the same all-to-all
    # instead of all-gathering every bonus row, and samples them inside the
    # rejection-sampler program (same params and bonus uniforms); the tokens
    # join the sampler's per-row all-gather. Same tokens; greedy steps keep
    # the gathered path. Default off.
    "spec_verify_bonus_rows": Knob(BOOL, False),
    # Spec verify on the keyed row-split path (TPU_SAMPLER_KEYED_RNG +
    # TPU_SAMPLER_KEYED_ROW_SPLIT, where spec_verify_logit_rows does not act):
    # the LM head sends each rank only its block of the verify rows and of
    # the bonus rows in one all-to-all of the vocab shards, instead of
    # all-gathering every row and gathering the target and bonus rows; the
    # keyed verify samples its bonus block and the tokens join its per-row
    # all-gather. Same values, same tokens. Default off.
    "spec_verify_row_scoped_logits": Knob(BOOL, False),
    # layers/adapter/sample/top_k_top_p.py `apply_top_k_top_p`: sampler row
    # matrices of more than this many rows run the top-k / top-p masks (31-step
    # bisections over the vocabulary) in equal row pieces of at most this many
    # rows, one after the other, so a piece's f32 [rows, vocab] probabilities
    # stay in VMEM (64 verify rows a rank at B64: f32 [64, 200064] = 51 MB
    # spills to HBM; 48 rows did not). Each row's mask depends only on that
    # row: same values. 0 (default): whole.
    "sampler_mask_row_chunk": Knob(NONNEG_INT, 0, values=(48,)),
    # Pallas TP all-reduce in mode bf16: the recursive-halving kernel up to
    # this many rows (a multiple of 8) instead of the psum fallback above 384
    # rows (the 448-512-row verify buckets of a 64-request decode batch).
    # Still bf16; VMEM-bounded by the kernel's 48 MiB. 0: off (384).
    "tp_ar_rh_bf16_rows": Knob(NONNEG_INT, 0, values=(512,)),
    # Wire of the target's RH TP all-reduce when the recipe runs it in mode
    # bf16: "e4m3" sends the chip-to-chip reduce-scatter and all-gather legs
    # as float8_e4m3fn with f32 scales absmax / 448 per (rows / 8, lane)
    # (~0.53x the ICI bytes at 512 rows), "e4m3rs" the reduce-scatter legs
    # only. Partial sums stay f32, output bf16; rows not a multiple of 64 stay
    # bf16; the draft's all-reduce stays bf16. Lossy (not integer): needs the
    # GSM8K gates. Default bf16 (off).
    "tp_ar_rh_wire": Knob(
        CHOICE, "bf16", values=("e4m3", "e4m3rs"), choices=("bf16", "e4m3", "e4m3rs")
    ),
    # Pallas TP all-reduce: "hier" runs the latency-bound buckets of at most 64
    # rows on the two-level kernel (tp_all_reduce_hier, mode full) once the
    # base op passed its self-tests (`pallas_all_reduce.set_small_ar_path`).
    # Default off.
    "tp_ar_small_path": Knob(CHOICE, "off", values=("hier",), choices=("off", "hier")),
    # Raiden Stage-3 staging on D: unpack the XLA-layout packed rows with one
    # Pallas kernel (kernels.staging_unpack) instead of the XLA gather/scatter
    # (`raiden_staging.set_staging_fused_unpack`). Byte-identical KV; layouts
    # with no fused form keep the XLA unpack. Default off.
    "staging_fused_unpack": Knob(BOOL, False),
    # Raiden Stage-3 staging on P: pack the XLA-layout rows with one Pallas
    # kernel (kernels.staging_pack) instead of the XLA gather/concatenate/
    # scatter (`raiden_staging.set_staging_fused_pack`). Byte-identical rows;
    # layouts with no fused form keep the XLA pack. Default off.
    "staging_fused_pack": Knob(BOOL, False),
    # Pallas TP all-reduce: all-reduces whose row count is in "lo-hi" run the
    # one-shot kernel (`tp_all_reduce.all_reduce_oneshot`: every rank pushes
    # its whole activation to every peer and sums the n copies in rank
    # order; one exchange round, n - 1 times the bytes), ahead of every other
    # path (`pallas_all_reduce.set_oneshot_rows`). "" = off, which leaves
    # TPU_TP_PALLAS_ALL_REDUCE_ONESHOT_ROWS=N (rows 1-N) as the fallback.
    "tp_ar_oneshot_rows": Knob(STR, "", values=("40-64", "8-32", "8-64")),
    # Pallas TP all-reduce: flat and RH calls state their duration to XLA
    # (`pallas_all_reduce.set_cost_estimate`; as
    # TPU_TP_PALLAS_ALL_REDUCE_COST_ESTIMATE=1, which stays the fallback).
    "tp_ar_cost_estimate": Knob(BOOL, False),
    # Measured cost estimates of decode Pallas calls (kernels/cost_hint.py
    # `set_spec`): the armed sites ("+"-joined) and their row range "lo-hi".
    # "" leaves TPU_PALLAS_COST_HINT / TPU_PALLAS_COST_HINT_ROWS in effect.
    "pallas_cost_hint": Knob(
        STR,
        "",
        values=("attend+scores+exchange+cands+send_words+qk_rope+split_dot+dense_moe",),
    ),
    "pallas_cost_hint_rows": Knob(STR, "", values=("128-256",)),
    # Per-bucket XLA options of the compiled programs (compilation/
    # tpu_compiler.py `set_bucket_options`, same syntax as
    # TPU_XLA_DEDUP_MIN_BUNDLES / TPU_XLA_BUCKET_OPTIONS, which stay the
    # fallback when ""): the deduplicated-HLO bundle threshold and extra
    # options per token bucket.
    "xla_dedup_min_bundles": Knob(
        STR,
        "",
        values=(
            "16:100000000;32:100000000;48:100000000;64:100000000;96-128:100000000;160:3072;256:4096;512:1024",
            "16:100000000;32:100000000;48:100000000;64:100000000;96-128:100000000;160:3072;256:4096;512:1024;192-224:8192;288-448:8192",
            "16:100000000;32:100000000;48:100000000;64:100000000;96-128:100000000;160:3072;256:4096;512:1024"
            ";192:4096;224:8192;288-320:8192;352-384:6144;416-448:8192",
        ),
    ),
    "xla_bucket_options": Knob(
        STR,
        "",
        values=(
            (
                "32:xla_tpu_flatten_conditional_in_emitter=true;"
                "48:xla_tpu_flatten_conditional_in_emitter=true+"
                "xla_tpu_preferred_prefetch_overrides=overrides{hlo_operand_filter{size_lte:3145728}"
                "override_options{prefetch_eagerness:0.5}};"
                "64:xla_tpu_flatten_conditional_in_emitter=true+"
                "xla_tpu_preferred_prefetch_overrides=overrides{hlo_operand_filter{size_lte:3145728}"
                "override_options{prefetch_eagerness:0.5}};"
                "96:xla_tpu_preferred_prefetch_overrides=overrides{hlo_operand_filter{size_lte:262144}"
                "override_options{prefetch_eagerness:0.5}};"
                "128:xla_tpu_flatten_conditional_in_emitter=true;"
                "160:xla_tpu_flatten_conditional_in_emitter=true;"
                "192:xla_tpu_flatten_conditional_in_emitter=true;"
                "256:xla_tpu_preferred_prefetch_overrides=overrides{hlo_operand_filter{size_lte:3145728}"
                "override_options{prefetch_eagerness:0.5}}"
            ),
            # ... with conditionals flattened at 256-448 tokens too.
            (
                "32:xla_tpu_flatten_conditional_in_emitter=true;"
                "48:xla_tpu_flatten_conditional_in_emitter=true+"
                "xla_tpu_preferred_prefetch_overrides=overrides{hlo_operand_filter{size_lte:3145728}"
                "override_options{prefetch_eagerness:0.5}};"
                "64:xla_tpu_flatten_conditional_in_emitter=true+"
                "xla_tpu_preferred_prefetch_overrides=overrides{hlo_operand_filter{size_lte:3145728}"
                "override_options{prefetch_eagerness:0.5}};"
                "96:xla_tpu_preferred_prefetch_overrides=overrides{hlo_operand_filter{size_lte:262144}"
                "override_options{prefetch_eagerness:0.5}};"
                "128:xla_tpu_flatten_conditional_in_emitter=true;"
                "160:xla_tpu_flatten_conditional_in_emitter=true;"
                "192:xla_tpu_flatten_conditional_in_emitter=true;"
                "256:xla_tpu_flatten_conditional_in_emitter=true+"
                "xla_tpu_preferred_prefetch_overrides=overrides{hlo_operand_filter{size_lte:3145728}"
                "override_options{prefetch_eagerness:0.5}};"
                "288-448:xla_tpu_flatten_conditional_in_emitter=true"
            ),
        ),
    ),
    # gmm_decode_stream_fold compact levels per bucket
    # (`fused_moe_gmm.set_fold_compact`, as TPU_MOE_DECODE_STREAM_FOLD_COMPACT,
    # the fallback when ""): "<lo>-<hi>[:<level 1|2|3>]" entries.
    "moe_fold_compact": Knob(
        STR,
        "",
        values=("48-128:3;192-192:1;512-512", "48-128:3;192-192:1;352-448;512-512"),
    ),
    # Redundant-expert replica moves weigh each expert by its routed rows
    # (`moe_redundant.set_assign_cost`; as TPU_MOE_REPLICA_ASSIGN_COST=1, the
    # fallback). Needs TPU_MOE_REPLICA_ASSIGN_MOVES.
    "moe_replica_assign_cost": Knob(BOOL, False),
    # Top-p threshold search (`top_k_top_p.set_topp_search`): row chunk and
    # search probes; 0 leaves TPU_SAMPLER_TOPP_ROW_CHUNK /
    # TPU_SAMPLER_TOPP_SEARCH_PROBES in effect.
    "sampler_topp_row_chunk": Knob(NONNEG_INT, 0, values=(32,)),
    "sampler_topp_search_probes": Knob(NONNEG_INT, 0, values=(3,)),
    # MiniMax-M3 e4m3 linears: token buckets of at most this many rows split
    # the bf16 activations into two e4m3 terms (x ~ s * (hi + lo / 16), one
    # power-of-two scale s per row) and run one fp8 x fp8 MXU matmul over the
    # stacked [hi; lo] rows, instead of upcasting the whole e4m3 weight to bf16
    # inside the dot fusion. The two terms keep ~8 mantissa bits, about bf16's
    # rounding of the activations. 0 (default) keeps the upcast path.
    "fp8_split_max_rows": Knob(NONNEG_INT, 0, values=(96,)),
    # Smallest token bucket fp8_split_max_rows applies to.
    "fp8_split_min_rows": Knob(NONNEG_INT, 0),
    # fp8_split_max_rows' activation split computed on the bf16
    # activations instead of an f32 copy: x / s, the e4m3 high term, the
    # residual and its x16 are all exact in bf16, so the e4m3 terms (and the
    # matmul) are bitwise the same with half the vector work.
    "fp8_split_bf16": Knob(BOOL, False),
    # Decode-sized steps (up to this many rows; 0 off) run each decoder
    # layer's two TP all-reduces fused with their neighbours, one Pallas call
    # each (models/minimax_m3/experimental/residual_ar.py): o_proj + all-reduce +
    # residual
    # add + norm, and FFN all-reduce + the next layer's add + norm.
    # Needs the Pallas all-reduce armed (TPU_TP_PALLAS_ALL_REDUCE_MAX_BYTES);
    # refused when a decode MoE kernel that reduces its own output is armed
    # (USE_MOE_TP_DECODE_KERNEL, FUSED_MOE_DECODE_KERNEL on fp8 experts) or
    # mega_moe_max_tokens is armed.
    # Sequence-parallel steps keep their own path.
    "fused_residual_ar": Knob(INT, 0, values=(32,)),
    # With it, qkv_proj (and o_proj above the fused calls' rows) contract e4m3
    # rows (per-row amax / 448 scales) against the e4m3 weights (e4m3 x e4m3)
    # instead of converting the weight to bf16 inside the dot's fusion.
    "fused_residual_ar_e4m3": Knob(BOOL, False),
    # With it, the FFN-exit call also runs the next layer's qkv_proj, its
    # e4m3 weight streamed into VMEM during the all-reduce
    # (kernels/collectives/residual_ar.py `ar_add_norm_matmul`).
    "fused_residual_ar_qkv": Knob(BOOL, False),
    # With it (and bf16 rows), that qkv_proj contracts each all-gathered
    # column block as it lands, the norm's row scale applied to its result:
    # the contraction runs under the all-gather; qkv rounds differently (the
    # rows are rounded before the row scale, not after); the residual is the
    # same bits.
    "fused_residual_ar_fold": Knob(BOOL, False),
    # The fused_residual_ar self-test asks the residual add's
    # output to match the armed all-reduce bit for bit only at rows that op
    # sums with the flat kernel's order; at rows it gives the two-level
    # kernel in mode "full", RH, qar or qdq (other sum orders) it compares
    # within the self-test's tolerance, as above the byte cap. Off (default),
    # e.g. TPU_TP_PALLAS_ALL_REDUCE_HIER_MIN_ROWS=32 with HIER_MODE=full makes
    # fused_residual_ar=48 fail its self-test at 48 rows and not arm.
    "fused_residual_ar_selftest_nonflat_tol": Knob(BOOL, False),
    # The split-e4m3 qkv projection's dot as a Pallas kernel that reads the
    # weight from VMEM (models/minimax_m3/experimental/kernels/e4m3_dot.py) when
    # operands
    # and weight fit a 32 MiB VMEM limit (the TP8 weight is 9 MiB). XLA then
    # stages the weight with an async copy issued under earlier ops, instead
    # of a dot fusion that copies the whole weight into VMEM before its
    # matmul. Its row scale is the default (f32) split's; on qkv_proj it takes
    # precedence over fp8_split_bf16. Default off.
    "fp8_split_qkv_vmem": Knob(BOOL, False),
    # fp8_split_qkv_vmem's VMEM-weight dot for more split-e4m3
    # linears: comma- or ";"-separated module-name suffixes, each optionally
    # limited to token buckets of lo..hi rows with "@lo-hi" (e.g.
    # "qkv_proj@48-96;o_proj@32-48"; a bare suffix also matches the dense and
    # draft MLPs, "shared_experts.down_proj" only the shared expert), each
    # taken where its call fits the same 32 MiB limit; same values. "name@lo"
    # means lo rows and up; under fp8_split_bf16 a listed linear's XLA-split
    # buckets keep the bf16 split. A listed qkv_proj keeps fp8_split_qkv_vmem
    # in its other buckets. "" (default) leaves only the QKV flag.
    "fp8_split_vmem_linears": Knob(
        STR,
        "",
        values=("qkv_proj@48-96;o_proj@48-48;gate_up_proj@48-48;down_proj@48-48",),
    ),
    # nvfp4_dense (`nvfp4_dense.py`): the target model's MXFP8 dense linears
    # listed in nvfp4_dense_linears are requantized at load to native fp4
    # with one f32 scale per 128 rows (e4m3 copy freed) and run the fp4
    # decode kernels (kernels/experimental/moe_tp_dense_fp4/dense.py) up to
    # msa_wide_decode_max_tokens rows, a dequantized bf16 dot above. Never
    # the DSpark draft, the router or lm_head. Lossy. Default off.
    "nvfp4_dense": Knob(BOOL, False),
    # Module-name suffixes (comma-separated) nvfp4_dense requantizes:
    # "gate_up_proj,down_proj" (default) = the shared experts and the dense
    # layers' FFN; the second value adds attention's o_proj and qkv_proj
    # (q | k | v columns; index_q / index_k stay e4m3).
    "nvfp4_dense_linears": Knob(
        TEXT,
        "gate_up_proj,down_proj",
        values=(
            "gate_up_proj,down_proj,o_proj,qkv_proj",
            "qkv_proj,o_proj,mlp.gate_up_proj,mlp.down_proj",
            "qkv_proj,o_proj",
        ),
    ),
    # nvfp4_dense row gate: 0 = the fp4 weights replace the e4m3 ones and run
    # every bucket; N > 0 = keep the e4m3 weights too (more HBM) and run fp4
    # only for buckets of <= N padded rows, today's e4m3 path above.
    "nvfp4_dense_max_rows": Knob(NONNEG_INT, 0, values=(32, 48, 64, 256)),
    # nvfp4_dense attention shard layout (qkv_proj / o_proj; `nvfp4_dense.split`):
    # 0 = no check (each linear's own TP sharding); 1 = replicated attention
    # dense (DDP3 disable_tp: full qkv + indexer, full o_proj); 2 = TP2 inside
    # a TC pair (qkv column-split by KV-head halves, o_proj row-split). With
    # 1 / 2 the load refuses a linear sharded otherwise or whose shard would
    # cut a 128-row scale block / 128-lane tile. MLPs, lm_head and the draft
    # do not depend on it.
    "nvfp4_dense_split": Knob(NONNEG_INT, 0, values=(1, 2)),
    # MSA indexer decode steps: compose the folded rows' score columns
    # (small_col[row_order]) by a one-hot lookup before the large/small
    # conditional, instead of a SparseCore-offloaded gather inside it
    # (3-6 us per scoring layer at c48/c64). Same indices.
    "indexer_col_lookup": Knob(BOOL, False),
    # MiniMax-M3 sequence parallelism on steps of at least
    # sp_min_tokens tokens (and a multiple of TP; 0 = never)
    # (models/minimax_m3/experimental/model.py). "attn": MoE layers reduce-scatter the
    # attention output with the residual, normalize their token shard,
    # all-gather it as the MoE input, and fold the attention partial into the
    # MoE all-reduce. "full": the residual stream stays a token shard through
    # every layer (norms on the shard, all-gather before attention and FFN,
    # reduce-scatter after). "off": two all-reduces per layer on every step.
    "sp_mode": Knob(CHOICE, "off", values=("full",), choices=("off", "attn", "full")),
    "sp_min_tokens": Knob(NONNEG_INT, 4096, values=(1024,)),
    # The FFN-input (and, for "full", the attention-input) all-gather sends the
    # normalized shard as e4m3 with a per-row f32 scale: half the bytes, and a
    # change to that input's precision.
    "sp_fp8_gather": Knob(BOOL, False),
    "sp_fp8_attn_gather": Knob(BOOL, False),
    # "full" SP: the residual add, norm and e4m3 quantization before each
    # e4m3 all-gather run as one Pallas pass over the shard
    # (models/minimax_m3/experimental/kernels/sp_norm.py) instead of three XLA fusions.
    "sp_fused_norm": Knob(BOOL, False),
    # "full" SP with the e4m3 gathers: qkv_proj and a dense layer's MLP gate_up
    # contract the gathered e4m3 rows against their e4m3 weight (e4m3 x e4m3,
    # f32 accumulation) instead of dequantizing both to bf16.
    "sp_e4m3_qkv": Knob(BOOL, False),
    # With the e4m3 gathers: the MoE layers' shared expert gate_up contracts
    # the gathered e4m3 rows (e4m3 x e4m3, f32 accumulation) as qkv does,
    # instead of the bf16 rows dequantized from them (bf16 x bf16).
    "sp_e4m3_shared": Knob(BOOL, False),
    # Shared-in-combine SP steps with the e4m3 gathers: each rank routes its
    # own T/TP rows (router gate + biased top-k, row-local) before the FFN
    # all-gather and sends the picks as int32 words beside the row scales;
    # the experts take the gathered picks in place of routing all T rows
    # (r5 e14ffbfcdb). Same row-local ops on the same rows; the gate's M
    # drops from T to T/TP, so XLA may tile it differently.
    "sp_route_before_gather": Knob(BOOL, False),
    # A TP 1 engine (a pipeline stage, no SP) quantizes the normed rows of
    # steps to e4m3 with per-row f32 scales
    # (the SP gathers' `_quantize_rows`) before each layer's attention and
    # FFN: qkv_proj, a dense MLP's gate_up and the shared expert's gate_up
    # contract them e4m3 x e4m3, the router and routed experts take them
    # dequantized, the numerics of sp_e4m3_qkv + sp_e4m3_shared on SP steps.
    # Every step, whatever its token count: a branch on the count would give
    # the shape-variant traces different subgraph input lists (the e4m3
    # weight read first on one side only), which the warmup cannot hand over.
    "local_e4m3_rows": Knob(BOOL, False),
    # r5 ports (exact; each the same bits as off). k25_fold_max_rows: the K25
    # "fold" one-hot matmul of decode_glue_k25 takes folds of up to this many
    # index rows (512 = before; 2048 covers T <= 512 at 4 heads, r5 60ed746a33).
    "k25_fold_max_rows": Knob(NONNEG_INT, 512, values=(2048,)),
    # msa_dcp.merge_head_candidates: steps of 128..512 tokens merge as one
    # block of whole 128-row transposed tiles (r5 da64038af3). Same selection.
    "dcp_merge_whole_tiles": Knob(BOOL, False),
    # kernels/msa_attention_lse.py: the decode work-list Pallas kernel
    # (msa_decode_work_list_kernel) serves calls of up to this many tiles
    # (128 = before; 256: a 512-token DCP 8 step in one call, r5 748ba9a07e).
    "msa_work_list_max_tiles": Knob(NONNEG_INT, 128, values=(256,)),
    # kernels/msa_attention_lse.py: page copies take whole cache rows when
    # the rows hold one KV head (no strided run-time slice; r5 88791ae750).
    "msa_whole_page_copy": Knob(BOOL, False),
    # msa_dcp_heads.attend_and_merge: a head-parallel step with no decode
    # rows skips the smallest decode bucket's collectives and returns the
    # zeros the merge would keep (r5 4ca039e547).
    "hp_skip_empty_decode_rows": Knob(BOOL, False),
    # ops/qk_norm_rope.py: calls of more than 6144 tokens run the fused qk
    # norm + rope in 1024-token blocks (r5 668ab7b14d); qk_norm_rope_block_tokens
    # still wins when set. Rows are independent: same bits.
    "qk_norm_rope_large_block": Knob(BOOL, False),
    # kernels/msa_attention_lse.py, with msa_decode_opt "pair": decode calls of
    # at most 512 tokens run their one-group tiles four a body (the last 2 of
    # an even step as one more set), up to 24 tiles a grid step, the whole
    # table from 128 tokens, and with the work-list kernel each step's tiles
    # sorted by page count (r5 820f69a890, 748ba9a07e, 76b102bed2). The
    # unpaired call's bits.
    "msa_decode_pair4": Knob(BOOL, False),
    # kernels/msa_dcp.py: paired decode calls (msa_decode_opt "pair", at most
    # 512 tokens) at step widths 4/8/12/16 instead of 8/16 (r5 748ba9a07e).
    # Same outputs; the lse may differ in its last bit.
    "msa_decode_pair_widths": Knob(BOOL, False),
    # kernels/msa_dcp.py `_tile_candidates`: decode steps of 128..512 tokens
    # (slot candidates on) pick their candidates in the indexer's tile rows
    # and gather only the [4T, 32] picks, not every [4T, P] f32 score row
    # (r5 065e0ed279, 2903027440, b0ea4c4005). Same bits.
    "dcp_tile_picks": Knob(BOOL, False),
    # attention.py / kernels/qk_norm_rope.py: on a 4-bit DCP group over
    # several KV heads, steps of at most 512 rows take q and index_q rotated
    # (x @ H / D) by the qk norm + rope kernel, q written head-major, instead
    # of XLA rotations in the MSA op (r5 dd0b44f5bf, fad930b207). Same bits.
    "decode_q_prerotate": Knob(BOOL, False),
    # attention.py / kernels/msa_local_heads.py: on a 4-bit rank that holds
    # every KV head (DCP 1, e.g. a PP x TP 1 prefill stage,
    # `get_msa_local_heads_op`), every step takes q and index_q rotated
    # (x @ H / D) by the qk norm + rope kernel, q kept token-major, instead
    # of the MSA op's XLA / K23 rotations (and their relayout copies) at any
    # row count. Same bits.
    "pp_prefill_q_prerotate": Knob(BOOL, False),
    # kernels/msa_attention_lse.py: decode attention calls of 128..512 rows
    # stream their q blocks from HBM instead of a whole-q VMEM copy ahead of
    # the call (r5 f56084b4e4). Same bits.
    "msa_decode_q_in_hbm": Knob(BOOL, False),
    # kernels/msa_dcp.py `_class_candidates_v2` (r5 copy): prefill indexer
    # picks with the index heads folded token-major (no 4T-row gather),
    # 32-column scan steps past whole chunks with only those columns streamed
    # in, picks gathered one row per token, whole-tile (1024-row) pick blocks
    # past 6144 tokens, small-class scores kept in HBM, transposed picks
    # packed in one Pallas pass and an empty small class skipped. Same bits.
    "idx_prefill_picks_v2": Knob(BOOL, False),
    # ops/msa.py `prepare_layer`, kernels/msa_dcp_heads.py: under the
    # SparseCore page exchange (dcp_exchange_sc) with the indexer overlapped
    # (hp_exchange_overlap_indexer), each layer builds its own indexer op whose
    # exchange call and large-class scoring and picks form one XLA scheduling
    # group, so the page copies start ahead of the scoring (r5 1cc334c832,
    # 21473b8c94, 856aae7af4). Scheduling only: the same bits.
    "sc_exchange_sched_group": Knob(BOOL, False),
    # kernels/msa.py `write_fp4`, kernels/msa_write.py `write_fp4_window_runs`:
    # prefill 4-bit KV writes rotate and quantize each run's window in the
    # write kernel (VMEM), reading the head-major group gather in place under
    # k29_glue "kvhm" (r5 c40443ea6c, 15a333624b, ff42e905e4, 16d41b62aa).
    # Where it fits it takes precedence over msa_fp4_write_rot_min_tokens.
    # Same cache bytes.
    "msa_fp4_window_write": Knob(BOOL, False),
    # kernels/msa_prefill_pairs_v2.py (r5 copy): the page-major prefill
    # kernel (msa_prefill_pairs) with one-step blocks and slot-lane sums,
    # 48-block turns, XLU K^T, f32 query rows and each page copied once when
    # pages hold many blocks (r5 c8a376ec9b, ae4a21ebac, f6377d1a52,
    # 6f8a542748, 1b2580bec1); calls still split past 8192 rows.
    "msa_prefill_pairs_v2": Knob(BOOL, False),
    # kernels/msa_prefill_pairs_v2.py `wait_page`, with msa_prefill_pairs_v2:
    # chunks that copy each page once (by_pages) unpack its 4-bit K (to K^T,
    # on the XLU) and V to bf16 once, into 64 bf16 page slots (+2.5 MiB VMEM),
    # when its copy is waited for; the blocks read them instead of unpacking
    # per block. Per-block copies (by_blocks) unchanged. Same bits.
    "msa_prefill_pairs_unpack_hoist": Knob(BOOL, False),
    # attention.py `_kv_first_heads`, ops/msa.py: SP steps of at least this
    # many tokens on a DCP path with e4m3 rows into an e4m3 qkv_proj project
    # qkv's KV columns (and their norm + rope) first, the query columns after,
    # an optimization barrier holding the queries ahead of the group KV
    # all-gather's consumers, so the gather runs under the query product
    # (r5 1c0f03f749). Same bits. 0 = off.
    "sp_kv_first_min_tokens": Knob(NONNEG_INT, 0, values=(8192,)),
    # layers/core/fused_moe_gmm.py (shared hook, set from moe.py at load):
    # EP one-hot decode steps build their routing metadata (group sizes,
    # dispatch / combine matrices, computed-row mask; under
    # TPU_MOE_DECODE_STREAM_FOLD_COMBINE the folded kernel's revert rows and
    # valid count) in one Pallas call, kernels/megablox/moe_route_plan.py
    # (r5 7a37a97648, b367656fef, 822f9ce66f, 9b3ccf2a1c, 28ff7df106). Takes
    # those steps ahead of TPU_MOE_ROUTE_PREP. Same bits.
    "moe_route_plan": Knob(BOOL, False),
    # Under TPU_MOE_DECODE_STREAM_FOLD_COMBINE: the folded decode MoE kernel
    # also serves buckets off whole stream tiles (T=192..352; buckets from
    # 128 tokens up), the last hidden block shorter and the combine built on
    # lane-padded tokens (r5 cdd835e439). Same bits as the unfolded path.
    "moe_fold_partial_tiles": Knob(BOOL, False),
    # Under TPU_MOE_DECODE_STREAM_FOLD_COMBINE: routed rows past the folded
    # kernel's VMEM cap run in further in-kernel windows instead of a
    # lax.cond to the unfolded path (r5 be2c5d81ed). Steps within the cap:
    # same bits; overflow steps round the output once per window.
    "moe_fold_windows": Knob(BOOL, False),
    # Under TPU_MOE_DECODE_STREAM_FOLD_COMBINE with moe_fold_partial_tiles:
    # off-tile buckets past T=384 (T=448/480, when
    # TPU_MOE_DECODE_STREAM_FOLD_MAX_TOKENS admits them) fold too; with
    # moe_fold_windows they beat the unfolded path (r5 f8676d523e). Same bits.
    "moe_fold_untiled_all": Knob(BOOL, False),
    # Under TPU_MOE_DECODE_STREAM_FOLD_COMBINE with moe_route_plan and
    # moe_fold_partial_tiles: the route-plan fold also takes decode buckets of
    # at most TPU_MOE_DECODE_STREAM_FOLD_SMALL_MAX_TOKENS tokens, routed rows
    # rounded up to one 128-row block (r5 68386b4894). Same bits.
    "moe_fold_small_buckets": Knob(BOOL, False),
    # Under TPU_MOE_DECODE_STREAM_FOLD_COMBINE with moe_fold_partial_tiles:
    # the fold also takes the steps the bounded one-hot kernels refuse,
    # deferring the dense permute, from 96 tokens up (r5 4a2fe0c168; was
    # TPU_MINIMAX_M3_MOE_FOLD_DENSE_PERMUTE). Same bits.
    "moe_fold_dense_permute": Knob(BOOL, False),
    # "full" SP steps whose MoE combine runs on the TensorCore
    # (TPU_MOE_TC_COMBINE): the shared expert's down_proj runs inside the
    # combine's output pass (kernels/megablox/tc_combine.tc_combine_shared),
    # so its [T, hidden] partial never round-trips HBM. Same roundings as the
    # unfused graph; only the K=384 dot's accumulation order may differ.
    "shared_in_combine": Knob(BOOL, False),
    # Smallest step it applies to (exos microbench: -69 us/layer at 8192,
    # -30 at 4096, +6..+15 at 1024-2048).
    "shared_in_combine_min_tokens": Knob(NONNEG_INT, 4096),
    # "full" SP steps of at least sp_ffn_pieces_min_tokens
    # tokens norm and all-gather each layer's FFN input per row piece of the
    # token shard (the FFN's entry work, e.g. the router, starts on a piece as
    # it lands), run the FFN once on the pieces' rows, and reduce-scatter its
    # output per piece (through the SP row reduce-scatter, so QRS / HIER_RS
    # still apply). Row-local math only: same bits as one piece. 1 = off.
    "sp_ffn_pieces": Knob(NONNEG_INT, 1),
    "sp_ffn_pieces_min_tokens": Knob(NONNEG_INT, 4096),
    # With sp_ffn_pieces: gather the FFN input in pieces (off:
    # only the attention side, sp_attn_pieces, runs per piece).
    "sp_ffn_gather_pieces": Knob(BOOL, True),
    # With sp_ffn_pieces: run a dense layer's FFN once per
    # gathered piece instead of once over all pieces, so a piece's
    # reduce-scatter overlaps the next piece's FFN. MoE layers keep one pass.
    "sp_dense_ffn_per_piece": Knob(BOOL, False),
    # With sp_ffn_pieces: the attention input is gathered in the
    # same row pieces and qkv_proj runs on each piece as it lands; o_proj's
    # e4m3 all-to-all (sp_a2a_oproj + _A2A_E4M3) and
    # projection run per piece. Row-local math only: same bits.
    "sp_attn_pieces": Knob(BOOL, False),
    # SP steps of at least ffn_ag_pieces_min_tokens tokens (8192:
    # smaller steps would reduce-scatter pieces below
    # sp_qrs_min_tokens, i.e. through XLA's reduce-scatter): gather
    # both the attention and the FFN input in this many row pieces and run
    # every FFN, MoE included, once per gathered piece with its own
    # reduce-scatter. A piece's routed experts then run while the next
    # piece's all-gather (SparseCore) is in flight, and the next layer's
    # attention gather of piece 0 runs under the last piece's experts.
    # Router logits and the combine are computed per piece: near-exact, not
    # the same bits as one pass. Overrides sp_ffn_pieces. 1 = off.
    "ffn_ag_pieces": Knob(NONNEG_INT, 1),
    "ffn_ag_pieces_min_tokens": Knob(NONNEG_INT, 8192),
    # "full" SP: instead of reduce-scattering o_proj's per-rank partial sums
    # (bf16 [T, hidden]), all-to-all the attention output (bf16 [T, heads/TP x
    # head_dim], 1/6 of the bytes) so each rank holds every head of its token
    # shard, and run o_proj over the full input dim on the shard. The full
    # e4m3 weight is all-gathered per step ("gather") or kept on every rank
    # from load ("replicate": +7/8 of o_proj's weight bytes per rank, held
    # by decode steps too; gathered through the host at load, one layer at a
    # time). Either way the shards are rescaled at load onto
    # one per-channel scale, which every path (decode included) then uses:
    # a small change to o_proj's numerics. Needs the armed Pallas TP
    # all-reduce (TPU_TP_PALLAS_ALL_REDUCE_MAX_BYTES > 0) for its rank index.
    "sp_a2a_oproj": Knob(
        CHOICE,
        "off",
        values=("gather", "replicate"),
        choices=("off", "gather", "replicate"),
    ),
    # With sp_a2a_oproj: the attention heads cross the
    # all-to-all as e4m3 rows with power-of-two row scales, and o_proj
    # contracts e4m3 x e4m3 (a change to o_proj's input precision).
    "sp_a2a_e4m3": Knob(BOOL, False),
    # With sp_a2a_e4m3: the e4m3 row quantization of the heads
    # runs as Pallas (kernels/sp_quant_rows.py):
    # "2k" (two passes, amax then quantize, scales by XLA's expression: same
    # bits) / "jnp" (one pass, the expression in the kernel) / "exact" (one
    # pass, exact power-of-two scale from amax's bits: differs from XLA's
    # where XLA's log2(amax / 448) is off at amax = 448 * 2^k).
    "sp_quant_pallas": Knob(
        CHOICE,
        "off",
        values=("2k",),
        choices=("off", "2k", "2ki", "jnp", "exact"),
    ),
    # Sequence-parallel row reduce-scatters (sp_mode) of at
    # least sp_qrs_min_tokens rows run qar_reduce_scatter (int8
    # payload on the ICI links, kernels/collectives/qar_reduce_scatter.py)
    # instead of XLA's reduce-scatter; smaller ones keep XLA's. Needs the
    # Pallas all-reduce armed (TPU_TP_PALLAS_ALL_REDUCE_MAX_BYTES > 0) on a
    # rank-ordered tpu7x 2x2x1 TP8 group. Changes numerics (~0.7% rel L2 per
    # reduce-scatter). Off: the reduce-scatters are unchanged. exos
    # microbench (hidden 6144): 0.34 vs 0.90 ms at 8192 rows, 0.15 vs 0.28 at
    # 2048, slower than XLA at 1024: hence the 2048 default minimum.
    "sp_qrs": Knob(BOOL, False),
    "sp_qrs_min_tokens": Knob(NONNEG_INT, 2048, values=(4096,)),
    # Row parts qar_reduce_scatter interleaves per rank chunk (1, 2 or 4;
    # falls back to fewer when the padded chunk does not split into whole
    # 256-row tiles). 4 halves the bf16 sibling transfer that precedes the
    # first int8 ring step. Same bits for every value.
    "sp_qrs_parts": Knob(NONNEG_INT, 2, values=(4,)),
    # The wire format of sp_qrs's ring steps: "int8" (absmax / 127 per
    # (32 rows, lane)) or "e4m3" (float8_e4m3fn, absmax / 448 per (32 rows,
    # lane): a floating-point payload, same bytes; ~2.9% rel L2 per
    # reduce-scatter vs int8 ~0.8%, bf16 ~0.2%). Only acts with sp_qrs on.
    "sp_qrs_payload": Knob(CHOICE, "int8", values=("e4m3",), choices=("int8", "e4m3")),
    # MiniMax-M3 e4m3 linears: token buckets of at least this many rows cast
    # the bf16 activations to e4m3 unscaled (clamped to +-448; no abs-max
    # pass) and run the matmul fp8 x fp8 on the MXU with f32 accumulation.
    # The cast fuses into the activation's producer (input RMSNorm for
    # qkv), so it costs no extra pass; the per-token abs-max of
    # TPU_MINIMAX_M3_FP8_W8A8_* costs as much as the fp8 MXU saves at
    # prefill sizes. Changes numerics. 0 (default) keeps bf16 activations.
    "fp8_cast_min_rows": Knob(NONNEG_INT, 0),
    # Comma-separated linear-name suffixes fp8_cast_min_rows
    # leaves on bf16 activations: the shared expert's gate_up input also
    # feeds the bf16 routed experts, so its cast is an extra pass.
    "fp8_cast_skip": Knob(STR, "shared_experts.gate_up_proj"),
    # fp8_cast_min_rows: cast the activations in torch before
    # the fp8 matmul op instead of inside it.
    "fp8_cast_in_torch": Knob(BOOL, False),
    # fp8_cast_min_rows: the input RMSNorm of a layer whose
    # qkv projection casts emits the e4m3 activation itself (one write
    # instead of a bf16 copy and a separate cast pass).
    "fp8_cast_norm": Knob(BOOL, False),
    # Sequence-parallel row reduce-scatters (sp_mode) of at
    # least sp_hier_rs_min_tokens rows run the hierarchical
    # TensorCore reduce-scatter (kernels/collectives/hierrs_tc: on-chip d2d
    # leg, then a 2-step chip hypercube with both ICI links busy) instead of
    # XLA's SparseCore one; bf16 on the wire, bf16 sums in another order (not
    # bitwise, ~0.31% vs 0.37% rel L2 against an f32 sum). Needs the Pallas
    # all-reduce armed (TPU_TP_PALLAS_ALL_REDUCE_MAX_BYTES > 0) on a
    # rank-ordered tpu7x 2x2x1 TP8 group; exclusive with sp_qrs.
    # exos microbench (hidden 6144): standalone 0.442 vs 0.489 ms at 8192
    # rows, 0.061 vs 0.069 at 1024; inside an SP layer composition only 8192
    # rows gain (-0.01..-0.066 ms per layer; 6144 rows +0.05..+0.085, 2048-4096
    # flat), hence the 8192 default minimum. Off: the reduce-scatters are
    # unchanged.
    "sp_hier_rs": Knob(BOOL, False),
    "sp_hier_rs_min_tokens": Knob(NONNEG_INT, 8192),
    # MSA indexer decode (transposed block_q class, folded 4-bit pages)
    # options, comma-separated: "issue" = a full page group starts its page
    # copies without a per-page live check or block-table clamp; "slots<N>" =
    # N page groups in the DMA ring (default 3); "quad" = fp8 queries and four
    # pages per MXU row (contraction 4 x 128) instead of two. "issue" and
    # "slots" are bit-identical; "quad" rounds the queries to fp8 (scores keep
    # their order up to that rounding). Empty = off.
    "indexer_decode_opt": Knob(
        STR,
        "",
        values=(
            "noclamp+defer+lanes",
            "noclamp+defer+lanes+ds+spread+pages256+even",
            # D decode recipes (agentx-disagg-decode-s18c2 / -ddp3).
            "noclamp+defer+lanes+ds+spread+pages256+even+oneclass+vout+half+unpair"
            "+pp3+pmin384+nb+cs34568+pair345+pairt768",
            # The 12-22 decode kernel set (agentx-disagg-decode-s18c2-v12).
            "noclamp+defer+lanes+ds+spread+pages256+even+oneclass+vout+half+flat8"
            "+flatmin64+flat4max192",
            # -s18c2-v12-w8: 16 chunks per flat step from 512 rows.
            "noclamp+defer+lanes+ds+spread+pages256+even+oneclass+vout+half+flat8"
            "+flatmin64+flat4max192+flat16min512",
            # ... with the candidates picked in the flat stream.
            "noclamp+defer+lanes+ds+spread+pages256+even+oneclass+vout+half+flat8"
            "+flatmin64+flat4max192+flat16min512+picks1024+nopicks1280",
        ),
    ),
    # MSA indexer prefill (token-major-reduced kernel v3 tiles, e.g. the
    # large class of 4-bit folded pages) options: "unpair" = one page per MXU
    # row against the plain query tile (contraction D) instead of two pages
    # against the zero-padded paired query (2 D): half the matmul pushes per
    # page, same products and f32 sums; "chunk<N>" = N pages per dot instead
    # of the default (fewer query weight loads per page). Empty = off.
    "indexer_prefill_opt": Knob(STR, "", values=("unpair+chunk16", "unpair+chunk8")),
    # MSA decode indexer K21 levers, "+"-separated. "cw": decode batches in
    # transposed row blocks over a wide table pick their candidates' scan
    # width (`msa_dcp.local_candidates`). Empty = off.
    "indexer_decode_k21": Knob(STR, "", values=("cw",)),
    # MSA indexer prefill page-copy options for the unpaired prefill tiles
    # (needs indexer_prefill_opt "unpair"), "+"-separated, all
    # bitwise: "ds" = one kernel body for all DMA ring slots (traced slot
    # index) instead of one per slot; "fb" = bodies specialised on a full
    # ahead group start its page copies unpredicated. Use "ds+fb" ("fb"
    # alone multiplies the bodies and measured ~5x slower). Empty = off.
    # "ds" alone: the PP 8 TP 1 stages' 2048-row tiles (with "fb" they fell
    # off the overlay cliff).
    "indexer_k20": Knob(STR, "", values=("ds+fb", "ds")),
    # MSA indexer prefill score levers (the large class's unpaired tiles of
    # folded 4-bit pages, kernel v3; `msa_dcp._score_levers`), each the same
    # picks bit for bit, default off:
    # indexer_tile_clip: a tile scores only the pages its last row sees
    # (its request's pages before; the picks mask every later block to -inf
    # before reading it).
    "indexer_tile_clip": Knob(BOOL, False),
    # indexer_prescaled_keys N: the class's requests' index pages are scaled
    # to bf16 keys once per call (`msa_indexer._prescale_kernel`, the
    # scoring kernel's own expression), in an HBM buffer of N block-table
    # rows; each tile then copies a page group as one DMA and scores it
    # without the per-tile int4 unpack and scale. Steps whose large requests
    # need more rows fall back. 0 = off.
    "indexer_prescaled_keys": Knob(NONNEG_INT, 0, values=(1, 2)),
    # indexer_fp8_scores M (with indexer_prescaled_keys; NOT bitwise, the
    # picks follow e4m3-rounded scores): the prescale pass writes e4m3 keys
    # plus one f32 scale row per page (half the bf16 bytes) and the unfused
    # scoring kernel takes e4m3 x e4m3 dots with f32 sums (2x the bf16 MXU
    # rate), the tile's queries rounded to e4m3 once per tile in the kernel
    # with an exact power-of-two scale per row (`msa_indexer._kernel_v3`).
    # 1 = exact int4 keys, the f32 slot scales on the products before the
    # page max; 2 = e4m3(int4 key x slot scale) over a power-of-two page
    # scale applied to the page maxima. indexer_fused_picks calls keep bf16
    # keys. 0 = off.
    "indexer_fp8_scores": Knob(NONNEG_INT, 0, values=(1, 2)),
    # indexer_fused_picks: the scoring kernel keeps a tile's scores in VMEM
    # and picks its candidates at the tile's last page group
    # (`msa_dcp.pick_rows_t`, the transposed picks' code); the scores are not
    # written to HBM. Tables of up to 8 MiB of tile scores (1024 pages at
    # 2048 rows); steps with longer requests pick unfused.
    "indexer_fused_picks": Knob(BOOL, False),
    # MiniMax-M3 MoE layers with the TP-dense copy (TPU_MOE_TP_DENSE_FP4_MAX_TOKENS):
    # steps of up to this many tokens (<= 32) run the post-attention block
    # (o_proj all-reduce, residual add + RMSNorm, router, shared expert, routed
    # experts, all-reduce) as one Pallas call per rank
    # (kernels/experimental/mega_moe, models/minimax_m3/experimental/mega_moe.py). 0 =
    # off.
    "mega_moe_max_tokens": Knob(NONNEG_INT, 0),
    # With mega_moe_max_tokens: "," or "+" separated Kernel A options,
    # all the same bits as the default ("" = none): gate_pre (router weight cast
    # under the first all-reduce), shot1 / shot2 (first / second all-reduce as
    # one round), wdma (router / shared weights fetched in-kernel at entry).
    "mega_moe_opts": Knob(TEXT, ""),
    # MoE router top-k implementation: "rowmax" (default) is the sort-free
    # k-pass selection, "sort" is torch.topk, kept as an escape hatch.
    # Router top-k kernel (`kernels/router_topk.select`): calls of at least
    # this many rows (a multiple of 128) run the transposed kernel (experts
    # on sublanes, rows on lanes: VPU reductions instead of cross-lane XLU
    # ones). 0 (default) keeps the row kernel. Same picks bit for bit.
    # MiniMax M3 fused qk norm + rope kernel: token block of calls with at
    # least this many tokens (0, default: one block for calls of up to
    # ops/qk_norm_rope.py _WHOLE_CALL_BYTES, else the kernel's 256). Fewer
    # grid steps on large prefill chunks; same bits.
    "qk_norm_rope_block_tokens": Knob(INT, 0),
    # The DSpark draft's MXFP8 MLP linears (gate_up/down; its qkv/o_proj stay
    # bf16) follow fp8_linears and stay e4m3 with per-channel
    # power-of-two scales, halving the bytes the drafter streams every draft
    # step. 0 (default) dequantizes every draft linear to bf16.
    "fp8_draft_linears": Knob(BOOL, False),
    # MiniMax M3 DCP steps of at most this many tokens merge the attention
    # partials with one packed all-to-all instead of an LSE all-gather plus an
    # output reduce-scatter (`models.minimax_m3.experimental.dcp_pack`). 0 keeps the
    # reduce-scatter. Exact on a DCP 2 pair.
    "dcp_merge_a2a_max_tokens": Knob(NONNEG_INT, 0),
    # MiniMax M3 DCP steps of at most this many tokens gather the query heads
    # and the top-k candidates in one all-gather, after the scoring op,
    # instead of two (`models.minimax_m3.experimental.dcp_pack`). 0 keeps two gathers.
    "dcp_qcand_gather_max_tokens": Knob(NONNEG_INT, 0),
    # MiniMax M3 decode steps of at most this many tokens (DCP 2, one KV head
    # per pair: c4 / c16 with fp8 caches, or 4-bit caches) run the attention
    # half of the DCP op (query and candidate exchange, candidate merge, work
    # list, sparse attention, partial exchange, LSE merge) as one Pallas call
    # with remote DMAs between the pair
    # (`models.minimax_m3.experimental.kernels.msa_dcp_fused`; bitwise equal). At most
    # 256;
    # 0 (default) keeps the unfused program.
    "dcp_fused_decode_max_tokens": Knob(NONNEG_INT, 0, values=(256,)),
    # With MSA index reuse (msa_index_reuse_decode) on 4-bit
    # caches, Full and Shared layers' decode steps of at most
    # dcp_fused_decode_max_tokens rows also take the fused DCP
    # attention call (selection "return" / "given"); otherwise reuse keeps
    # the unfused attend+merge op whatever the fused cap. Bitwise (the fused
    # call repeats the unfused arithmetic). Default off.
    "dcp_fused_decode_reuse": Knob(BOOL, False),
    # MiniMax M3 MSA cache writes of at most this many tokens find their token
    # runs inside the write kernel (a scalar pass over the tokens' pages and
    # slots, `kernels.msa_write._runs_kernel`) instead of XLA's compare /
    # cumsum / gather glue (`token_runs`); the same cache bytes. 4-bit writes
    # (decode-sized batches) instead rotate and quantize the keys in the write
    # kernel, from run tables XLA computes once per step for every layer
    # (`kernels.msa_write.write_fp4_runs`). 0 (default) = off.
    "msa_write_runs_in_kernel_max_tokens": Knob(NONNEG_INT, 0, values=(512, 1024)),
    # MiniMax M3 decode steps past 64 requests (D mns > 64, mbt 1024): the 4-bit
    # in-kernel write (`kernels.msa_write.write_fp4_runs`) and the decode
    # attention configuration (`kernels.msa_attention_lse`, decode carry and
    # pair loop) take batches of up to this many tokens instead of 512.
    # 0 (default) = 512.
    "msa_wide_decode_max_tokens": Knob(NONNEG_INT, 0, values=(1024,)),
    # MiniMax M3 4-bit DCP decode steps of at most this many tokens score the
    # index keys split over the DCP groups (`kernels.msa_dcp.split_candidates`):
    # the groups hold the same index keys, so member r of each of the
    # TP / DCP groups scores 1 / (TP / DCP) of member r's pages for every
    # index head, and the parts' local top-k lists meet by a TP all-gather.
    # The candidates are bitwise those of the default scoring. 0 (default) =
    # off.
    "msa_index_split_max_tokens": Knob(NONNEG_INT, 0, values=(224,)),
    # With msa_index_split_max_tokens: split only steps of at
    # least this many tokens (the split pays two TP all-gathers per layer, a
    # loss on small steps); smaller steps keep the default scoring. 0
    # (default) = no lower bound.
    "msa_index_split_min_tokens": Knob(NONNEG_INT, 0, values=(65,)),
    # MiniMax M3 4-bit MSA prefill attention with a page cache:
    # "<threshold>:<block_q>:<tile_pages>" runs a call whose selections hold
    # more than <threshold> distinct pages per query tile on average with
    # <block_q>-token tiles and <tile_pages> cached union pages, other calls
    # with the configured tiles (`msa_attention_lse.adaptive_prefill`). Empty
    # keeps one configuration. More tiers, ";" between them, each with its
    # own threshold (prefix "x": the widest sampled tile's distinct pages
    # instead of the mean) and tiles (`msa_attention_lse.adaptive_tiers`).
    "msa_prefill_adaptive": Knob(
        STR,
        "",
        values=("28:8:64:64:16.24.32.40.48.56.64;x94:8:96:64:8.16.24.32.40.48.56.64",),
    ),
    # MiniMax M3 MSA prefill attention over 4-bit caches page-major
    # (`msa_prefill_pairs`: each selected (page, token) pair scored once, not
    # every token of a query tile over its tile's page union) in prefill-sized
    # `msa_dcp.msa_attend_dcp` steps and head-parallel calls whose 16-token
    # tiles hold more than this many times the pages their tokens select
    # (`msa_attention_lse.union_inflation`); the others keep the tiles
    # (TPU_MINIMAX_M3_MSA_PREFILL_* / dcp_hp_prefill_config).
    # Needs msa_max_free. 0: off.
    "msa_prefill_pairs": Knob(NONNEG_FLOAT, 0.0, values=(3.5, 2.1)),
    # With msa_prefill_pairs: every prefill-sized MSA attention step runs the
    # page-major kernel, without the run-time `union_inflation` test (PP 8 x
    # TP 1: the tiles cost ~8.3 vs ~5.5 ms a layer for pairs at ctx 90112,
    # and a stage whose layers fall under the ratio stalls the pipeline).
    "msa_prefill_pairs_always": Knob(BOOL, False),
    # MiniMax M3 DCP candidate merge (`msa_dcp.merge_candidates`, the dense
    # ranking used below 64 candidates per token, i.e. DCP 2) picks each
    # output slot with a max over the candidate (lane) axis instead of over
    # a middle axis. Same values; avoids a slow XLA layout at some row counts.
    "dcp_merge_lane_select": Knob(BOOL, False),
    # MiniMax M3 DCP 2 decode partial exchange (`msa_dcp._exchange_partials`):
    # each f32 LSE rides as a low-half lane plane and a high-half lane plane
    # instead of interleaved uint16 pairs, so the receiver rebuilds it from
    # two contiguous lane slices instead of a stride-2 lane slice (~5 us per
    # layer at c48 T=96). Same bits.
    "dcp_lse_planes": Knob(BOOL, False),
    # MiniMax M3: the Gemma RMSNorm ``1 + w`` FP32 weights and the q/k norm
    # tables are computed once after loading (`norm_hoist`), not per forward.
    # Same values.
    "norm_weight_hoist": Knob(BOOL, False),
    # MiniMax M3 DCP candidate merges of at least this many candidates per
    # token (DCP * top-k) run as the Pallas merge kernel, smaller ones as the
    # dense XLA ranking (`msa_dcp.merge_head_candidates`). 32 moves DCP 2
    # onto the kernel too. Same selection either way.
    "dcp_merge_kernel_min_candidates": Knob(NONNEG_INT, 64),
    # MiniMax M3 DCP decode candidates (`msa_dcp.msa_write_and_candidates_dcp`
    # on a decode step): N > 0 picks each rank's top-k with
    # `msa_dcp.decode_candidates_packed` (one pass keeps the N best of 32
    # column slots per row, further passes only where a slot ran out; each
    # row block scans and copies only the columns its rows see, and the
    # kernel writes the packed candidates). Same candidates bit for bit.
    # 0 (default): `local_candidates` (16 passes over the full width). 6 was
    # fastest at c48/c64 decode shapes (j-c7551a68: -17..-34% per call).
    "dcp_candidates_slots": Knob(NONNEG_INT, 0, values=(6,)),
    # MiniMax M3 head-parallel DCP prefill attention (`msa_dcp_heads`, steps of
    # at least 2,048 tokens at DCP 8) kernel config, "<block_q>:<pages per
    # step>:<step widths, '/'-separated>:<page cache slots>", e.g.
    # "16:16:2/4/6/8/12:512". Empty keeps msa_dcp_heads' defaults (block_q
    # 8, 64 pages per step, the kernel's widths, no page cache); the
    # TPU_MINIMAX_M3_MSA_PREFILL_* flags apply only to `msa_attend_dcp`.
    "dcp_hp_prefill_config": Knob(STR, "", values=("8:64::1024", "8:64::1024:192")),
    # MiniMax M3 head-parallel MSA prefill: page buffer of each attention
    # round as this many max-length requests' blocks (default 1). A long
    # step whose prefill requests' blocks exceed one buffer attends them in
    # several rounds (an exchange, sorts and kernel calls each); 2 holds two
    # (c64 8k chunks of ~140K-token contexts) in one round.
    "dcp_hp_round_factor": Knob(NONNEG_INT, 1, values=(2,)),
    # MiniMax M3 head-parallel MSA prefill: smaller round buffers, as
    # "<tokens>/<tokens>/..." of summed prefill-request context. A step whose
    # prefill requests fit the smallest such rung attends them in one round
    # of that buffer instead of the max_model_len-sized one (a lax.switch in
    # the same program, so no extra compiled programs); the scales' static
    # gather / all-to-all / all-gather / padding shrink with the buffer.
    # Same outputs bit for bit. Empty = off. Not with EXCHANGE_ASYNC.
    "dcp_hp_round_ladder": Knob(STR, ""),
    # MiniMax M3 head-parallel MSA prefill: the replicas of a KV head split
    # each kernel call's rows (alternate query tiles) instead of its query
    # heads, so each kernel tile carries all the KV head's query heads over
    # the same selected-page union (twice the rows per page at 2 replicas).
    # The query heads and outputs move by an all-to-all inside the replica
    # group (one chip's cores). Same outputs bit for bit.
    "dcp_hp_row_split": Knob(BOOL, False),
    # MiniMax M3 MSA DCP over several KV heads: gather the group's K/V/index
    # queries lane-dense ([T, 3 * D] rows) and hand the scoring op the
    # gathered rows head-major (a free view) instead of three token-major
    # [T, G, D] copies; the op splits them. Same values bit for bit; drops
    # the relayout copies at the op boundary (export.py copy_/reshape,
    # ~0.18 ms per layer at c64 DCP8 8K steps). Default off.
    "dcp_kv_gather_head_major": Knob(BOOL, False),
    # MiniMax M3 DCP attention over several KV heads (`msa_dcp_heads`): steps
    # of at most this many rows merge the ranks' partials by one all-to-all
    # of the head blocks and their LSEs plus the f32 merge kernel
    # (`msa_dcp.merge_partials`) instead of an LSE all-gather and a bf16
    # reduce-scatter of the weighted partials. 0 = off.
    # MiniMax M3 DCP attention over several KV heads (`msa_dcp_heads`), decode-only
    # steps (`uses_dcp_attention`) of at most this many rows: no heads-merge
    # collective. Each rank returns the weighted, unrotated partials of all its
    # group's query heads, and o_proj contracts them with the group's o_proj
    # blocks (`sp_o_proj.fold_o_proj`; needs sp_a2a_oproj on), so
    # the TP all-reduce after o_proj also sums over the DCP ranks. Not bitwise
    # (the DCP sum moves after o_proj). 0 = off.
    "dcp_heads_fold_max_tokens": Knob(NONNEG_INT, 0),
    # With dcp_heads_fold_max_tokens: the folded o_proj takes
    # each rank's bf16 partials as they are (bf16 x e4m3 weights, f32
    # accumulate) instead of quantizing them to e4m3 rows, so the DCP ranks'
    # activation rounding does not add up in the sum. Default off.
    "dcp_heads_fold_bf16": Knob(BOOL, False),
    "dcp_heads_merge_a2a_max_tokens": Knob(NONNEG_INT, 0, values=(96,)),
    # MiniMax M3 decode-only steps of at most this many rows at DCP 4 (several
    # KV heads per group, `msa_dcp_heads`, 4-bit caches) run the DCP attention
    # (query and candidate exchange, per-head candidate merge, work lists and
    # sparse attention, partial exchange, LSE merge) as one Pallas call with
    # remote DMAs between the four ranks
    # (`models.minimax_m3.experimental.kernels.msa_dcp_fused4`) instead of ~6 XLA
    # collectives per layer. Bitwise equal to the all-to-all + f32 merge of
    # dcp_heads_merge_a2a_max_tokens, not to the default bf16
    # reduce-scatter merge. Whole 8-row tiles, at most 256; 0 (default) = off.
    "dcp4_fused_decode_max_tokens": Knob(NONNEG_INT, 0, values=(256,)),
    # MiniMax M3 head-parallel prefill steps: merge the decode rows' DCP
    # partials (static max_num_seqs * decode_rows rows) by the all-to-all +
    # f32 merge kernel of dcp_heads_merge_a2a_max_tokens, on
    # those steps only (decode-only steps keep their merge). At c64 DCP4 the
    # SparseCore reduce-scatter of the bf16[dcp * Hl, 512, 128] partials
    # shares the SparseCores with the output projection's weight all-gather
    # and waits behind it (~187 us per layer served, ~45 us alone); the
    # all-to-all stays off the SparseCores. f32 merge: more precise than the
    # bf16 reduce-scatter, not bit-identical to it.
    "dcp_hp_decode_merge_a2a": Knob(BOOL, False),
    # MiniMax M3 head-parallel prefill steps: their decode rows' DCP attention
    # (query/candidate gathers, sparse attention, partial merge) runs over the
    # static max_num_seqs * decode_rows rows, padded whatever the step's
    # decode requests (c64 mixed steps: 512 rows for 22-30 requests). With
    # "<rows>/<rows>/..." the step uses the smallest such row count that
    # holds its decode rows (a lax.switch in the same program, so no extra
    # compiled programs). Rows are independent: same outputs bit for bit.
    # Multiples of 8 below the static count; empty (default) = off.
    "dcp_hp_decode_buckets": Knob(STR, "", values=("8",)),
    # MiniMax M3 MSA kernels read the block table from SMEM as 16-bit page
    # ids, two per 32-bit word (`models/minimax_m3/experimental/kernels/page_table.py`):
    # half the SMEM per request, so max_num_seqs at a 1M max_model_len
    # doubles (DCP2 32 -> 64, DCP4 64 -> 128). Tables up to 768 KiB (DCP2 48,
    # DCP4 96 at 1M) stay int32, the kernels unchanged; larger ones need at
    # most 65536 KV pages per rank (else they stay int32).
    "pt16": Knob(BOOL, False),
    # MiniMax M3 sharded index scores (`msa.partial_block_scores`): "gather"
    # folds the index heads into query rows by a gather instead of a
    # scatter; "compose" unfolds the scores inside `block_scores`' layout
    # gather instead of a second row gather; "+"-joined. Bit-identical.
    "index_fold_opt": Knob(
        TEXT,
        "",
        values=("gather+compose+lookup", "heads", "gather+compose+lookup+heads"),
    ),
    # K25 decode glue, "+"-joined, read at trace time, bit-identical:
    # "merge" weights the DCP partials for the reduce-scatter merge in one
    # Pallas pass (`msa_dcp_heads.weight_partials`, 64..1024 rows); "fold"
    # folds decode index heads by a one-hot matmul instead of a gather
    # (`msa.fold_index_heads`, <= 512 folded rows).
    "decode_glue_k25": Knob(TEXT, "", values=("fold", "merge+fold", "fold+merge")),
    # MiniMax M3 head-parallel MSA prefill page exchange
    # (`msa_dcp_heads.exchange_head_pages`): pages whose copies a rank keeps
    # in flight (default 8), and DIRECT=1 copies every page straight to every
    # replica of its KV head instead of forwarding inside the replica group.
    "dcp_exchange_in_flight": Knob(NONNEG_INT, 8),
    "dcp_exchange_direct": Knob(BOOL, False),
    # ASYNC=1: the first round's page copies start ahead of the decode rows'
    # DCP attention and the selection merge and are retired after them
    # (a start / wait pair of kernels), so the exchange overlaps that work.
    "dcp_exchange_async": Knob(BOOL, False),
    # OVERLAP_INDEXER=1: on a head-parallel step the scoring op only writes
    # and the attention op runs the indexer, with the first round's page
    # copies started ahead of it and retired right before the attention (the
    # ASYNC start / wait pair, scale rows riding along with SCALES=1). Same
    # candidates and output bits.
    "hp_exchange_overlap_indexer": Knob(BOOL, False),
    # SCALES=1: the (synchronous) page exchange also copies each live page's
    # K/V scale rows of the destination's KV head by remote DMA, in place of
    # the XLA gather + all-to-all + all-gather + pad of the whole page
    # buffer's scales. Same values (bit-exact); with ASYNC=1 the rows ride
    # the asynchronous copies.
    # Asynchronous head-parallel MSA page exchange (DCP_EXCHANGE_ASYNC or
    # HP_EXCHANGE_OVERLAP_INDEXER, with DCP_EXCHANGE_SCALES, not _DIRECT, two
    # replicas per KV head): this many SparseCore scalar subcores (1 or 2)
    # issue the page copies (kernels/msa_exchange_sc.py) instead of the
    # TensorCore start / wait pair, so the TensorCore runs the work in between
    # while the pages move. Same bytes in the same slots. A trailing "e"
    # ("2e"): the kernel builds the round's page list from the block table
    # itself, so it needs no block-table gather and can start with the step.
    # "" / "0" (default) = unchanged program.
    "dcp_exchange_sc": Knob(STR, "", values=("2",)),
    "dcp_exchange_scales": Knob(BOOL, False),
    # MiniMax M3 MSA prefill page cache table (`msa_attention_lse._page_cache`):
    # how its sorts run. Empty keeps three stable sorts (two of two operands);
    # "unstable" drops the stability; "packed" sorts one packed int32 operand
    # per sort, unstable; "packed_search" also finds the distinct keys by a
    # binary search instead of the second sort; "packed_batched" runs the
    # second and third packed sorts as one two-row sort (they are
    # independent). Same table bit for bit.
    "msa_page_cache_sort": Knob(STR, "", values=("packed",)),
    # MiniMax M3 MSA prefill page cache: narrower table widths below
    # msa_prefill_page_cache_tile_pages, '/'-separated (e.g.
    # "64/128"). Each layer's calls sort the narrowest width that holds their
    # widest tile union (one branch of the same program). Same table bit for
    # bit. Empty always sorts TILE_PAGES entries per tile.
    "msa_page_cache_widths": Knob(STR, ""),
    # MiniMax M3 MSA prefill attention on 4-bit caches (calls with the page
    # cache): ','-separated precision levers, empty = exact incumbent.
    # "qk8": fp8 queries x fp8 keys (int4 keys are exact in fp8) on the MXU;
    # "pv8": fp8 probabilities (carrying the V scales) x fp8 int4 values.
    # Not bit-identical.
    # MiniMax M3 MSA prefill attention on fp8 KV caches: "exp16" runs the
    # softmax exp in bf16 (p enters p @ v in bf16 anyway; not bitwise); "bias"
    # masks whole pages by a lane-row add instead of a per-score select
    # (bitwise); "lanemask" compares the mask once per 128 lanes (bitwise);
    # "vt" transposes V pages as they unpack for an untransposed p @ v dot;
    # "lmxu" takes the softmax row sums from the p @ v dot (not bitwise).
    # Comma-separated; empty
    # (default) = off.
    "msa_prefill_fp8_opt": Knob(STR, ""),
    "msa_prefill_precision": Knob(STR, "", values=("qk8",)),
    # MiniMax M3 MSA sparse attention softmax with no running max: at load the
    # model bounds |q . k| * head_dim**-0.5 from its q / k RMS-norm weights
    # (times the KV cache's key rounding); when every layer's bound is <= 75,
    # every MSA attention kernel (prefill and decode, DCP or not, all cache
    # dtypes) exponentiates scores against 0 instead of a running max, with
    # no max reduction or rescale. Not bitwise. Default off.
    "msa_max_free": Knob(BOOL, False),
    # With msa_max_free in effect: the 8/16-bit transposed
    # (prefill) MSA attention path takes each token's key mask from the QK
    # matmul (an extra head_dim-wide key column block of 0 / -1e30, a one-hot
    # of the token beside the queries) instead of a select per score.
    # Ignored without max-free. Default off.
    "msa_mxu_mask": Knob(BOOL, False),
    # MiniMax M3 MSA cross-layer block-selection reuse (IndexCache) on
    # decode-sized steps under DCP (`models.minimax_m3.experimental.index_reuse`): the
    # pattern of Full layers, which run the indexer; the other (Shared) layers
    # attend over the nearest preceding Full layer's selection. "N" or
    # "stride:N" (Full layers 0, N, 2N, ...), "full:0,a,b,..." (explicit Full
    # list, must hold 0) or one F/S letter per layer. Empty (or "1") = off.
    # Lossy. Prefill steps are unchanged.
    "msa_index_reuse_decode": Knob(STR, "", values=("2",)),
    # Several KV heads per rank (--tensor-parallel-size below the 4 KV
    # heads, e.g. a TP 1 pipeline stage): every head's K/V rows share one
    # cache row, as a wide DCP rank's do, and MSA runs the DCP kernels as a
    # group of one rank (`kernels.msa_local_heads`). Off: such a TP size is
    # refused, as before.
    "msa_local_kv_heads": Knob(BOOL, False),
    # kernels/msa_local_heads.py, with msa_local_kv_heads (a TP 1 stage's
    # 64 query heads over 4 KV heads): the page-major prefill kernel (v2)
    # reads each KV head's queries from the whole q and writes one head-major
    # out (no per-head q slices, no concatenate), and on 4-bit caches the lse
    # mask, transpose and unrotation run as one Pallas pass to o_proj's
    # [T, 64 * 128] rows (at least 4096 tokens in whole 1024s). Same bits.
    "msa_local_heads_glue": Knob(BOOL, False),
    # kernels/msa_local_heads.py: one page-major prefill call (v2) for all
    # KV heads of the rank instead of one per KV head (each still split at
    # 8192 rows), their plans in one sort; implies the in-place q / out
    # layout of msa_local_heads_glue. Same bits.
    "msa_local_heads_pairs_merge": Knob(BOOL, False),
    # kernels/msa_local_heads.py, with msa_local_heads_pairs_merge on 4-bit
    # caches: steps on the page-major kernel (msa_prefill_pairs_always) zero
    # the rows with lse -inf, unrotate (out @ H^T / 128 per 16-token tile on
    # the MXU) and write o_proj's token-major [T, 64 * 128] rows in the
    # kernel's finish, instead of XLA's mask, transpose and unrotation after
    # it. Same products and roundings as that glue.
    "msa_pairs_fused_epilogue": Knob(BOOL, False),
    # kernels/msa_prefill_pairs_v2.py `values`: how local blocks (each
    # token sees only its page's slots below its limit) mask the scores.
    # "off": a select per token slice of s, concatenated; "p": the select on
    # p after exp2; "vsel": one [16 H, S] limit tile and one select; "min":
    # no vector masks, s min a per-token +-inf bound row. Same bits (read
    # when the kernel is traced).
    "msa_pairs_mask": Knob(
        CHOICE, "off", values=("p", "vsel", "min"), choices=("off", "p", "vsel", "min")
    ),
    # Pipeline parallelism (--pipeline-parallel-size > 1, `pp.py`): the
    # stage layer split. "" (default) refuses a pipeline; "vllm" keeps
    # vLLM's split (VLLM_PP_LAYER_PARTITION or its even default); "cost"
    # balances `pp.layer_costs` over the stages (the last stage's head and
    # DSpark context counted); "a,b,..." gives each stage that many layers.
    "pp_layer_partition": Knob(STR, "", values=("cost", "vllm", "8,8,8,7,7,7,7,8")),
    # What a pipeline hands on for the DSpark context of a KV producer
    # (`pp.py`): "off" (no DSpark on a pipeline), "aux" (each target layer's
    # residual stream, one [T, hidden] slot per target layer before the last
    # stage), "fc_partial" (the running sum of the context projection's
    # products, sum_i fc_i(h_i), one [T, hidden] f32 slot: fc is linear and
    # bias-free).
    "pp_dspark_carry": Knob(
        CHOICE,
        "off",
        values=("fc_partial", "aux"),
        choices=("off", "aux", "fc_partial"),
    ),
    # A pipeline producer's DSpark draft KV, stored head-major per page in
    # the slot order of the TP 8 / DCP 8 decode page that owns it
    # (`kernels.draft_kv_head_major`): each (page, head) chunk then ships to
    # the decode as one contiguous span. The producer never reads its draft
    # KV, so only the transfer sees the layout. Off: RPA order, which a
    # pipeline producer cannot send (refused).
    "pp_draft_kv_head_major": Knob(BOOL, False),
    # A pipeline producer registers each request's Stage-3 send on every
    # stage in the step that completes its prompt
    # (`pp_validation.register_pp_stage3_register_ahead`), before the finish
    # reaches the consumer. Off: finish-time registration, which rides a
    # later step on each stage, so a stage that stalls past the consumer's
    # registration wait fails every request that finished meanwhile.
    "pp_register_ahead": Knob(BOOL, False),
    # A pipeline producer's packed Stage-3 staging rows split into this many
    # separate HBM buffers (`pp_validation.register_pp_stage3_packed_slots`),
    # each request's send assigned one by the scheduler. A pack donates its
    # whole buffer, and so waits for every send still streaming out of it;
    # a slot is packed only once its sends are done, so the forward never
    # waits on a transfer. 1: one buffer (packs wait on in-flight sends).
    "pp_packed_staging_slots": Knob(NONNEG_INT, 1, values=(2, 3, 4)),
    # At most this many Stage-3 sends in flight per pipeline stage
    # (`pp_validation.register_pp_stage3_send_policy`): queued sends pack and
    # register only once an earlier send of the stage reaches its terminal,
    # so a stage computes with a bounded number of transfers outstanding.
    # 0: no cap.
    "pp_stage3_max_inflight_sends": Knob(NONNEG_INT, 0, values=(1, 2, 4)),
    # Pack and register a pipeline stage's Stage-3 sends only after the
    # step's forward (and drafter) is enqueued (wait_for_save), never in
    # start_load_kv ahead of it, so the transfer's device reads queue behind
    # the step's compute instead of in front of it.
    "pp_stage3_pack_after_forward": Knob(BOOL, False),
    # The last pipeline stage only enqueues the DSpark PD handoff's draft
    # context writes (no host wait) when it registers ahead with packed
    # staging: Raiden reads the staging rows, which the pack fills after
    # those writes in device order and syncs before the send registers.
    "pp_dspark_handoff_async": Knob(BOOL, False),
    # Cap on the Raiden bounded host staging blocks one lease holds for the
    # Stage-3 packed pool of a pipeline producer
    # (`pp_validation.register_pp_stage3_staging_lease_blocks`); 0 keeps the
    # default, pages per max-length request. The native arena is
    # leases x this; a transfer takes all its slots at once and is refused
    # when it needs more than the arena, so the cap must keep
    # leases x cap >= pages per max-length request (checked at registration).
    "pp_stage3_staging_lease_blocks": Knob(NONNEG_INT, 0, values=(1024, 2048)),
    # Chunked Stage-3 pull (`pp_validation.register_pp_stage3_pull_chunk_tokens`):
    # a pipeline producer registers a request longer than this many tokens
    # as ceil(tokens / this) chunk registrations (`f"{req_id}.c{k}"`, uuid
    # + k) and publishes stage3_chunk_tokens / stage3_chunk_count, so the
    # consumer pulls it chunk by chunk instead of in one multi-GB transfer
    # that holds the last stage's in-order device queue. A multiple of
    # 128 x destination DCP; 0 keeps one registration per request. The
    # Stage-3 packed pool's host staging hint drops to one chunk's pages.
    "pp_stage3_pull_chunk_tokens": Knob(NONNEG_INT, 0, values=(2048, 4096, 8192)),
    # Steps the pipeline engine keeps in flight beyond its stage count under
    # the ring hand-off (`pp_validation.register_pp_ring_extra_steps`, read
    # by `pp_push.ring_extra_steps`). Each extra step queues one more forward
    # on stage 0, hiding the engine core's turnaround, but every step also
    # waits behind all the others in flight. 0 keeps half the stage count
    # (4 at PP 8).
    "pp_ring_extra_steps": Knob(NONNEG_INT, 0, values=(1, 2, 6, 8)),
    # Pipeline prefill admission cap (`pp_validation.
    # register_prefill_long_prompt_cap`, read by the prefix-aware
    # scheduler): a fresh prompt with more than pp_long_prompt_tokens
    # uncached tokens (HBM and connector-tier hits count as cached) waits
    # while this many long prompts are still prefilling, so shorter and warm
    # prompts fill the other microbatches. A prompt holding KV blocks is
    # never held. 0: no cap.
    "pp_max_long_running": Knob(NONNEG_INT, 0, values=(1, 2)),
    "pp_long_prompt_tokens": Knob(NONNEG_INT, 8192, values=(16384, 32768)),
    # SMEM KiB the runner lets an int32 per-step page table take
    # (`kernels.page_table.smem_budget_bytes`); 0 keeps INT32_MAX_BYTES
    # (768 KiB). Lower leaves the kernels more SMEM and splits a step into
    # more forwards (640: 20 requests at 1M per forward, vs 24).
    "page_table_smem_kib": Knob(NONNEG_INT, 0, values=(512, 640)),
    # Destination of a chunked Stage-3 pull (the producer publishes
    # stage3_chunk_tokens/stage3_chunk_count): MiB of chunk transfers in
    # flight per source controller, at most 4 chunks, at least one
    # (`pp_validation.register_stage3_pull_inflight_mib`). 0 = this engine
    # does not take chunked pulls and rejects their params at admission.
    "stage3_pull_inflight_mib": Knob(NONNEG_INT, 0, values=(32, 64, 128)),
    # A pipeline producer's Stage-3 packed registration (span lowering plus
    # the native register_request_blocks RPC, seconds for a long prompt on
    # the last stage) runs on a worker thread instead of the step path
    # (`pp_validation.register_pp_stage3_register_async`); the bookkeeping
    # is applied on the step thread when it completes.
    "pp_stage3_register_async": Knob(BOOL, False),
    # With pp_stage3_register_async: this many register worker threads
    # instead of one (`pp_validation.register_pp_stage3_register_workers`).
    # A request's registration (all its pull chunks, in order) stays one
    # job on one worker; different requests register concurrently, the
    # native RPC releasing the GIL. The bookkeeping is still applied on the
    # step thread in submit order. One worker fell behind the last stage's
    # registrations at c500 (consumers then miss the producer registration).
    # 0 (default) = one worker.
    "pp_stage3_register_workers": Knob(NONNEG_INT, 0, values=(2, 4, 8)),
    # With pp_stage3_register_async: the Stage-3 pack's host sync leaves the
    # step thread (`pp_validation.register_pp_stage3_pack_sync_deferred`).
    # The pack is queued behind the step's forward, so syncing it in
    # wait_for_save held the step thread for the whole forward and the next
    # step's host work (~11 ms per step on every PP 8 stage) ran with the
    # device idle. On: the step thread enqueues the pack and records a device
    # fence; the register worker waits on that fence before it lowers and
    # registers, so a consumer still sees only packed rows. Same bytes.
    "pp_stage3_pack_sync_deferred": Knob(BOOL, False),
    # With pp_stage3_register_async: the producer's Stage-3 cleanup
    # (complete_request_blocks) and registry status probe RPCs run on the
    # register workers (`pp_validation.register_pp_stage3_async_cleanup`).
    # Under load every stage's step thread sat in recv() inside these RPCs
    # to the one source controller. On: the cleanup is fire-and-forget
    # (idempotent; registry TTL is the backstop) and the step thread
    # applies a finished probe's statuses on a later poll. Same bytes.
    "pp_stage3_async_cleanup": Knob(BOOL, False),
    # With pp_stage3_register_async and pp_stage3_pull_chunk_tokens: Stage-3
    # staging rows are taken, packed and registered per pull chunk instead
    # of per request (`pp_validation.register_pp_stage3_chunk_staging`).
    # Whole-request rows behind a strict FIFO let one huge prompt (562k
    # tokens = 4.4k of 8192 rows) block every send queued behind it until
    # rows freed; decode gave up on the missing registration after 30 s.
    # Value W = at most W chunks of a request packed but not yet terminal; a
    # request at W (or out of rows for its next chunk) keeps its progress
    # and the drain moves on to the next queued send. 0 (default) = off.
    "pp_stage3_chunk_staging": Knob(NONNEG_INT, 0, values=(4, 8, 16)),
    # Staged KV offload (TPURaidenOffloadingConnector with staging_blocks):
    # the scheduler reports a finished host load to vLLM at the first step
    # output after the step that shipped its last unpack (with
    # staging_side_channel: once every rank acked), instead of waiting one
    # pipeline traversal for the workers' echo, which it then drops
    # (`pp_validation.register_staging_sched_finish`; the connector extra
    # config key `staging_sched_finish` also turns it on). Failed loads keep
    # the echo. Same bytes; the ordering argument is in the connector.
    "staging_sched_finish": Knob(BOOL, False),
    # A pipeline producer keeps only the last-W window of its DSpark draft KV
    # (`core.draft_window`, `pp_validation.register_pp_draft_kv_window`):
    # the draft-owning stage stores the draft pages of each request's blocks
    # from align_down(n - W, decode page) on in a side pool of slots, not one
    # page per KV pool block, so the stage's KV pool stops paying 5120 B per
    # token for draft layers it never reads. Decode reads only that window
    # (whole decode pages from align_down(len - W + 1, decode page)), so it
    # gets every byte it reads; blocks outside the window ship zero draft
    # pages. A prefix hit (local or host) is capped where a window block's
    # draft is missing. Value N = the side pool also keeps N finished
    # requests' windows (LRU) for later prefix hits; 0 (default) = off.
    "pp_draft_kv_window": Knob(NONNEG_INT, 0, values=(64, 128, 256, 512, 1024)),
    # MiniMax M3 4-bit MSA caches (--kv-cache-dtype int4_per_token_head)
    # under DCP: consecutive layers share one f32 scale page (`msa_fp4.
    # layers_per_scale_page`: 8 // (2 * KV heads per rank), so 4 layers at
    # DCP 2 and 2 at DCP 4), each layer's K/V scale rows at its own offset.
    # A page of 8 f32 rows padded every layer's 2 or 4 scale rows; sharing
    # cuts 24 (DCP 2) or 16 (DCP 4) bytes per token per layer from the KV
    # pool (+9.7% / +4.2% tokens). Same stored values and kernel reads (the
    # same page DMA, other rows): bitwise. Default off.
    "kv4_shared_scales": Knob(BOOL, False),
    # MiniMax M3 4-bit index caches (--kv-cache-dtype int4_per_token_head):
    # query rows per tile of the MSA indexer's large (prefill) class, instead
    # of its default 512, on steps of at least twice that many query rows.
    # A 4-bit page's keys are unpacked and scaled to bf16 once per tile that
    # scores it, so wider tiles unpack each page fewer times (the fp8 cache
    # converts its keys cheaper). Each page maximum is still one dot of the
    # same keys and query: bitwise. 0 (default) = off. 2048 (the PP 8 TP 1
    # stages' 4 folded index heads, pair with indexer_prefill_opt
    # "unpair+chunk8"): the prefill picks follow with 2048-row blocks
    # (`msa_dcp._pick_rows`), 1024 where those do not fit VMEM. 4096: steps
    # of fewer than 8192 rows take 2048.
    "kv4_indexer_large_block_q": Knob(NONNEG_INT, 0, values=(1024, 2048, 4096)),
    # Former direct os.environ reads in the kernels (raw string values, parsed
    # where they are read).
    # kernels/msa_dcp_heads.py: "1" all-gathers q before the DCP heads attend
    # (EARLY_Q_GATHER_SLOT).
    "dcp_early_q_gather": Knob(TEXT, "0", values=("1",)),
    # kernels/msa_dcp_fused.py: '+'-joined options of the fused DCP-2 decode
    # (FUSED_OPT_SLOT).
    "dcp_fused_decode_opt": Knob(TEXT, "", values=("rows+mt+rls+one+pv1+g32",)),
    # kernels/msa_fp4.py: writes of at least this many tokens rotate their K/V
    # rows and index keys with a Pallas row kernel instead of the XLA dot
    # (same bits; WRITE_ROT_SLOT). 0 (default) = off.
    "msa_fp4_write_rot_min_tokens": Knob(NONNEG_INT, 0, values=(2048,)),
    # kernels/msa_indexer.py: pages per grid step of the large-batch indexer (a positive
    # multiple of 32).
    "indexer_large_pages_per_step": Knob(TEXT, "32", values=("64",)),
    # kernels/msa_indexer.py: "1" runs the v2 indexer kernel (INDEXER_V2_SLOT).
    "indexer_v2": Knob(TEXT, "0", values=("1",)),
    # kernels/msa_fp4.py: K29 glue levers ('+'-joined; "qsend" rotates queries into the
    # row-split send layout, "iqrot" rotates head-major index queries into folded rows).
    "k29_glue": Knob(
        TEXT, "", values=("kvhm+unrot2d+rs8", "kvhm+unrot2d+rs8+qsend+iqrot", "iqrot")
    ),
    # kernels/msa_attention_lse.py: a true spelling runs every KV head of an MSA decode
    # in one call.
    "msa_decode_one_call": Knob(TEXT, "0", values=("1",)),
    # kernels/msa_attention_lse.py: '+'-joined MSA decode tile options
    # (DECODE_OPT_SLOT).
    "msa_decode_opt": Knob(TEXT, "", values=("pair+rows",)),
    # kernels/msa_attention_lse.py: a true spelling builds the MSA decode work list with
    # one Pallas kernel.
    "msa_decode_work_list_kernel": Knob(TEXT, "0", values=("1",)),
    # kernels/msa_attention_lse.py: largest MSA score bound msa_max_free accepts
    # (default _MAX_FREE_SCORE_BOUND).
    "msa_max_free_bound": Knob(FLOAT, 75.0, values=(77.0,)),
    # kernels/msa_attention_lse.py: MSA prefill query block rows; 0 keeps the built-in
    # choice.
    "msa_prefill_block_q": Knob(TEXT, "0", values=("32", "16")),
    # kernels/msa_attention_lse.py: K1 prefill levers (K1_SLOT).
    "msa_prefill_k1": Knob(TEXT, "0", values=("split16+w56",)),
    # kernels/msa_attention_lse.py: K16 prefill levers (K16_SLOT).
    "msa_prefill_k16": Knob(TEXT, "0", values=("1",)),
    # kernels/msa_attention_lse.py: K19 prefill levers (K19_SLOT).
    "msa_prefill_k19": Knob(TEXT, "0", values=("1",)),
    # kernels/msa_attention_lse.py, kernels/msa_fp4.py: K23 prefill levers (K23_SLOT).
    "msa_prefill_k23": Knob(TEXT, "0", values=("srt64+rot",)),
    # kernels/msa_attention_k27.py: K27 prefill levers (SLOT).
    "msa_prefill_k27": Knob(
        TEXT,
        "0",
        values=("w512+i4+u32+b1+g1+q3+h1+r1+t0+c2+s2+f8+k2048",),
    ),
    # kernels/msa_attention_lse.py: MSA prefill pages per grid step; 0 keeps the
    # built-in choice.
    "msa_prefill_pages_per_step": Knob(TEXT, "0", values=("16", "32")),
    # kernels/msa_attention_lse.py: MSA prefill page cache size; 0 = off.
    "msa_prefill_page_cache": Knob(TEXT, "0", values=("512",)),
    # kernels/msa_attention_lse.py: "1" keeps the MSA prefill page cache in bf16.
    "msa_prefill_page_cache_bf16": Knob(TEXT, "0"),
    # kernels/msa_attention_lse.py: pages per MSA prefill page-cache tile.
    "msa_prefill_page_cache_tile_pages": Knob(TEXT, "32", values=("192", "64")),
    # kernels/msa_attention_lse.py: MSA prefill row split factor.
    "msa_prefill_row_split": Knob(TEXT, "1"),
    # kernels/msa_attention_lse.py: "1" adds the 12-wide MSA prefill tile width.
    "msa_prefill_width12": Knob(TEXT, "0"),
    # kernels/msa_attention_lse.py: '/'-separated MSA prefill tile widths; empty keeps
    # the built-in set.
    "msa_prefill_widths": Knob(TEXT, "", values=("2/4/6/8/12", "2/4/6/8/12/16/20/24")),
    # D-lineage knobs (pd-main merge). Default off; the D decode profiles pin
    # the D default noted on each.
    # kernels/msa_attention_lse.py: D paired decode schedule (8 tiles a body, 64 a
    # step, sorted sets, lean sets, manual q copies, head-major lse); needs
    # msa_decode_opt pair. D default: True.
    "msa_decode_pair8": Knob(BOOL, False, values=(True,)),
    # kernels/msa_attention_lse.py: decode calls add k16 "pv1" (p @ v chained in the
    # MXU result buffer, DECODE_PRECISION). D default: True.
    "msa_decode_pv1": Knob(BOOL, False, values=(True,)),
    # kernels/msa_attention_lse.py: decode work-list kernel v2 (one sort + compaction,
    # owner group words); same words. D default: True.
    "msa_work_list_v2": Knob(BOOL, False, values=(True,)),
    # kernels/msa_attention_lse.py (read by msa_dcp): decode work list carries page
    # ids, no table in the call. D default: True.
    "msa_decode_packed_ids": Knob(BOOL, False, values=(True,)),
    # kernels/msa_attention_lse.py: 4-bit decode calls of at least this many tokens
    # take fp8 q/k into the QK dot; 0 = off
    "msa_decode_qk8_min_tokens": Knob(NONNEG_INT, 0, values=(16,)),
    # kernels/msa_dcp.py: "+"-separated prefill glue levers f32fold/peel/rowmax/lanes
    # (prefill_glue), bitwise; D env default ""
    "indexer_prefill_glue": Knob(TEXT, "", values=("rowmax+lanes",)),
    # kernels/msa_dcp.py: decode slot picks by _stream_candidates_kernel (power-of-2
    # topk) and tile picks' straight-line rows capped at _SLOT_STATIC_MAX_ROWS D
    # default: True.
    "dcp_stream_candidates": Knob(BOOL, False, values=(True,)),
    # kernels/msa_dcp.py: prefill-sized steps pick by _class_candidates_keys (causal
    # scoring, dense picks, keys / ClassPicks exchange); wins over
    # idx_prefill_picks_v2. D default: True.
    "dcp_prefill_keys": Knob(BOOL, False, values=(True,)),
    # kernels/msa_dcp.py: candidate merges of up to 512 tokens (also under 128) as one
    # block of whole 128-row tiles. D default: True.
    "dcp_merge_small_tiles": Knob(BOOL, False, values=(True,)),
    # kernels/msa_dcp.py: msa_attend_dcp merges pick-ordered lists by bitonic merges
    # (_merge_kernel_net) at decode sizes. D default: True.
    "dcp_merge_net": Knob(BOOL, False, values=(True,)),
    # kernels/msa_dcp.py: paired decode calls add the 6-page width from
    # _LEAN_MIN_TOKENS and 16-page groups at DCP >= 8 (needs msa_decode_pair_widths) D
    # default: True.
    "msa_decode_pair_lean": Knob(BOOL, False, values=(True,)),
    # kernels/msa_dcp_heads.py: DCP heads merge by msa_dcp_merge_rh up to this many
    # rows (2x2x1 DCP 8); 0 off. D default: 512.
    "dcp_heads_merge_rh_max_tokens": Knob(NONNEG_INT, 0, values=(512, 640, 1024)),
    # kernels/msa_dcp_heads.py: msa_dcp_merge_rh i8 wire from this many rows; 0 off D
    # default: 0.
    "dcp_heads_merge_rh_i8_min_tokens": Knob(NONNEG_INT, 0),
    # kernels/msa_dcp_heads.py: state the msa_dcp_merge_rh call's duration to XLA D
    # default: True.
    "dcp_heads_merge_rh_cost_estimate": Knob(BOOL, False, values=(True,)),
    # kernels/msa_dcp_heads.py: token intervals (lo-hi,...) whose DCP decode steps run
    # two collective calls a layer; "" / "none" off. D default: "".
    "dcp_fused_comms": Knob(STR, "", values=("1-512", "1-48")),
    # kernels/msa_dcp_heads.py: token intervals whose DCP-attention steps merge
    # candidates by exchange_selection; "" off. D default: "128-512".
    "dcp_cand_exchange": Knob(STR, "", values=("128-512", "128-640", "128-1024")),
    # kernels/msa_dcp_heads.py: token intervals whose DCP query heads gather as e4m3
    # (decode_qk8 steps); "" off. D default: "1-48,128-512".
    "dcp_q_gather_fp8": Knob(
        STR, "", values=("1-48,128-512", "1-48,128-640", "1-48,128-1024")
    ),
    # kernels/msa_dcp_heads.py (_dcp_attend): a DCP-attention step whose candidates
    # and query heads both take the Pallas gather (dcp_pallas_gather cand / q, no
    # dcp_cand_exchange) gathers them in one call: one entry barrier instead of
    # two (~5 us fixed each at B1/B2). Same bits. Default off.
    "dcp_cand_q_one_gather": Knob(BOOL, False),
    # kernels/msa_dcp_send_merge.py: token intervals ("lo-hi" joined by ";" or
    # ",") of DCP-attention decode steps whose attention call sends each KV
    # head's partials to the merging rank itself (`DcpSend`); "" off.
    "dcp_send_merge": Knob(STR, "", values=("16-16;32-32;192-512", "16-16;32-512")),
    # Of those, the steps whose two cores of a chip merge their partials on
    # the chip before sending (`DcpSend.pairs`); "" none.
    "dcp_send_merge_pairs": Knob(
        STR, "", values=("32-32;192-512", "32-32;48-48;64-512")
    ),
    # Of those, the steps whose sending call takes TPU_TIGHT_VMEM's limit.
    "dcp_send_merge_tight_vmem": Knob(
        STR,
        "1-512",
        values=("16-16;32-32;192-192;256-512", "16-16;32-512"),
    ),
    # Of the pairs steps, those that merge a non-own grid step's blocks at
    # the next step's end, when the sibling core's block has landed under it
    # (`DcpSend.defer`; same bits); "" none.
    "dcp_send_merge_pair_defer": Knob(
        STR, "", values=("32-32;192-512", "32-32;48-48;64-512")
    ),
    # Of the deferring steps, those whose first grid step (the diagonal
    # chip's head) still merges and sends at its own end (`DcpSend.send_first`).
    "dcp_send_merge_pair_send_first": Knob(STR, "", values=("288-512",)),
    # Of the deferring steps, those whose last non-own grid step starts its
    # sibling copies before the kept merge, each merged block in a buffer of
    # its own (`DcpSend.early`; same bits).
    "dcp_send_merge_pair_early": Knob(
        STR, "", values=("32-32;192-512", "32-32;48-48;64-512")
    ),
    # Token intervals of sending steps that put their selections in the call's
    # head order by a one-hot select instead of a gather (same values).
    "dcp_send_merge_order_select": Knob(
        STR, "", values=("16-16;32-32;192-224;288-512",)
    ),
    # Head chunks of a pairs step's exchange with the sibling core by token
    # count ("<lo>-<hi>:<n>" items joined by ";"); "" the kernel's 4.
    "dcp_send_merge_pair_chunks": Knob(STR, ""),
    # kernels/msa_attention_lse.py: token intervals of paired decode calls
    # that run the 32-token call's code (`decode_small_sets`: 4-tile sets,
    # narrow widths; same bits); "" off.
    "msa_decode_small_sets": Knob(STR, "", values=("48-128",)),
    # Of those, the intervals that keep lean sets (`decode_small_sets_lean`).
    "msa_decode_small_sets_lean": Knob(STR, "", values=("64-128",)),
    # kernels/msa_attention_lse.py: sending paired decode calls of at least
    # this many tokens run their rows padded to whole tile sets
    # (`decode_whole_set_tokens`; same bits).
    "msa_decode_whole_sets_min_tokens": Knob(INT, 256, values=(224, 160)),
    # kernels/msa_attention_lse.py: token intervals of paired one-call decode
    # calls that build their work list inside the attention call
    # (`decode_work_list_in_call`); "" off.
    "msa_decode_work_list_in_call": Knob(
        STR, "", values=("32-32;64-64;160-160;256-512",)
    ),
    # kernels/msa_dcp_heads.py: Full layers issue the e4m3 DCP query gather after the
    # K/V gather lands. D default: True.
    "dcp_q_after_kv": Knob(BOOL, False, values=(True,)),
    # kernels/msa_dcp_heads.py: DCP heads merge without the LSE all-gather under a
    # score bound (<= 512 rows). D default: True.
    "dcp_lse_free_merge": Knob(BOOL, False, values=(True,)),
    # kernels/msa_dcp_heads.py: head-parallel _own_selection moves candidate words,
    # pick-order merge. D default: True.
    "dcp_hp_cand_words": Knob(BOOL, False, values=(True,)),
    # kernels/msa_dcp_heads.py: row split first round merges each replica's own runs /
    # indexer keys (candidates_dcp with_keys, keys_to). D default: True.
    "dcp_hp_run_split_keys": Knob(BOOL, False, values=(True,)),
    # kernels/msa_dcp_heads.py: k29_glue qsend queries rotated and exchanged in one
    # kernel (rotate_queries_exchange), not the send layout. D default: True.
    "dcp_q_send_exchange": Knob(BOOL, False, values=(True,)),
    # kernels/msa_dcp_heads.py: with k29_glue unrot2d, row split outputs unrotated
    # where their all-to-all landed. D default: True.
    "dcp_hp_landed": Knob(BOOL, False, values=(True,)),
    # kernels/msa_dcp_heads.py: pairs_or_tiles plans the page-major call ahead of its
    # branch, no branch under threshold < 1. D default: True.
    "dcp_hp_pairs_plan_ahead": Knob(BOOL, False, values=(True,)),
    # kernels/msa_prefill_pairs.py: v3 page-major prefill kernel (decode-tree
    # lineage), v2 wins if both on. D default: True.
    "msa_prefill_pairs_v3": Knob(BOOL, False),
    # kernels/msa_dcp_gather.py: "<gather>=<lo>-<hi>" token intervals whose DCP
    # gathers take the one-shot Pallas all-gather; "" off. D default:
    # rows=1-512,shared=1-512,cand=1-512,q=1-48,kvq=1-48,skvq=1-96.
    "dcp_pallas_gather": Knob(
        STR,
        "",
        values=(
            "rows=1-512,shared=1-512,cand=1-512,q=1-48,kvq=1-48,skvq=1-96",
            "rows=1-640,shared=1-640,cand=1-640,q=1-48,kvq=1-48,skvq=1-96",
            "rows=1-1024,shared=1-1024,cand=1-1024,q=1-48,kvq=1-48,skvq=1-96",
        ),
    ),
    # kernels/msa_dcp_owner_write.py: token intervals whose decode steps send K/V rows
    # only to their owner rank (decode_qk8 steps); "" off. D default: 64-512.
    "dcp_kv_owner_write": Knob(STR, "", values=("64-512", "64-640", "64-1024")),
    # attention.py (MinimaxM3GroupKVQKVParallelLinear): with a DCP group over
    # several KV heads (TP8 / DCP8: 4), every rank's qkv_proj projects the
    # K/V/index-query rows of all of its group's KV heads, not only its own
    # (+3 * (G - 1) * head_dim columns: 1536 -> 2688 a rank at TP8 / DCP8,
    # +7.1 MB e4m3 a layer), so those rows cross no all-gather over the group
    # before the cache writes and the scoring (`ops.msa._projected_group_rows`);
    # such steps also skip the owner write and the query heads riding the K/V
    # gather. Refuses msa_index_split_max_tokens and an fp4 qkv_proj; inert
    # at DCP 1 and under decode DP attention. Default off.
    "dcp_group_kv_proj": Knob(BOOL, False),
    # Model-level D-lineage knobs (pd-main merge, G2). Default off (or the
    # inert D value for thresholds); the D decode profiles pin the D values.
    # ar_norm.py (arm_after_load): decode TP all-reduces of ar_norm_min_rows..
    # this many rows run the RH kernel with the next residual add + norm in its epilogue. 0 off.
    # D default: 512.
    "ar_norm_max_rows": Knob(NONNEG_INT, 0, values=(512, 640, 1024)),
    # With ar_norm_max_rows (and fused_residual_ar_rh_epilogue): fewest rows.
    # D default: 64.
    "ar_norm_min_rows": Knob(INT, 64, values=(96,)),
    # ar_norm / RH epilogue calls state their duration to XLA. D default: True.
    "ar_norm_cost_estimate": Knob(BOOL, False),
    # ar_norm / RH epilogue: the attention-exit call also runs o_proj. D default: True.
    "ar_norm_o_proj": Knob(BOOL, False),
    # ar_norm: the stats epilogue call also runs the next qkv_proj. D default: True.
    "ar_norm_qkv": Knob(BOOL, False),
    # With ar_norm_qkv: fewest rows. D default: 256.
    "ar_norm_qkv_min_rows": Knob(INT, 256),
    # With ar_norm_qkv: most rows. D default: 448.
    "ar_norm_qkv_max_rows": Knob(INT, 320, values=(448,)),
    # moe.arm_combine_rs (arm_after_load, needs sp_qrs): routed SP MoE combine fused
    # with the TP row reduce-scatter. D default: False.
    "combine_rs": Knob(BOOL, False),
    # With combine_rs: row parts per rank chunk. D default: 4.
    "combine_rs_parts": Knob(NONNEG_INT, 4),
    # ops/msa.py: DCP 8 gathers of at least this many bytes per rank go through chip
    # partners on a 2x2x1. 0 off. D default: 524288.
    "dcp_gather_partners_min_bytes": Knob(NONNEG_INT, 0, values=(524288,)),
    # quant.py: '<linear>@<lo>-<hi>;...' row ranges whose e4m3 linears run the
    # VMEM-widening matmul. "" off. D default: qkv_proj@97-448;o_proj@97-448.
    "fp8_widen_linears": Knob(
        STR,
        "",
        values=(
            "qkv_proj@97-448;o_proj@97-448",
            "qkv_proj@97-448;o_proj@97-448;shared_experts.gate_up_proj@64-512;"
            "mlp.gate_up_proj@97-192;mlp.down_proj@97-448",
            "qkv_proj@97-448;o_proj@97-448;shared_experts.gate_up_proj@64-640;"
            "mlp.gate_up_proj@97-192;mlp.down_proj@97-448",
            "qkv_proj@97-448;o_proj@97-448;shared_experts.gate_up_proj@64-1024;"
            "mlp.gate_up_proj@97-192;mlp.down_proj@97-1024",
            "qkv_proj@97-512;o_proj@97-512;shared_experts.gate_up_proj@64-512;"
            "mlp.gate_up_proj@97-192;mlp.down_proj@97-448",
            "qkv_proj@97-512;o_proj@97-512;shared_experts.gate_up_proj@64-512;"
            "mlp.gate_up_proj@97-192;mlp.down_proj@97-512",
        ),
    ),
    # quant.py `widen_planned_matmul`: a fp8_widen_linears bucket whose
    # VMEM-widening matmul does not fit MAX_VMEM_LIMIT whole runs it as 2..4
    # equal row pieces (kernels/e4m3_dot.py `widen_row_pieces`) instead of the
    # XLA dot: the TP8 / DCP8 group-KV qkv_proj [6144, 2688] at 448-512 rows.
    # Same bits. Default off.
    "fp8_widen_row_split": Knob(BOOL, False),
    # residual_ar.py: above fused_residual_ar's rows, the e4m3-wire RH all-reduce
    # makes the residual in its epilogue. D default: False.
    "fused_residual_ar_rh_epilogue": Knob(BOOL, False),
    # ops/msa.py: head-parallel group KV all-gathers of at least this many tokens send
    # 4-bit K/V. 0 off. D default: 1024.
    "kv4_gather_min_tokens": Knob(NONNEG_INT, 0, values=(1024,)),
    # model.py: routed SP MoE output combined and reduce-scattered in this many row
    # pieces. 1 off. D default: 1.
    "moe_rs_pieces": Knob(NONNEG_INT, 1, values=(2, 4)),
    # With moe_rs_pieces: fewest step tokens. D default: 8192.
    "moe_rs_pieces_min_tokens": Knob(NONNEG_INT, 8192),
    # moe.py / model.py: SP MoE steps route before the FFN all-gather and the routed
    # experts take the e4m3 rows (D form; sp_route_before_gather is the bf16
    # form). D default: True.
    "route_before_gather": Knob(BOOL, False),
    # model.py: MoE gate weight kept in bf16 after load. D default: True.
    "router_weight_bf16": Knob(BOOL, False),
    # sp_ag_qkv.py (arm_after_load): SP steps of at least this many tokens all-gather
    # inside qkv_proj / dense gate_up. 0 off. D default: 3072.
    "sp_ag_qkv_min_tokens": Knob(NONNEG_INT, 0, values=(3072,)),
    # model.py: routed SP word gathers travel as 4-bit rows. D default: False.
    "sp_fp4_gather": Knob(BOOL, False),
    # moe.py: routed SP steps gather e4m3 rows as int32 words (with
    # route_before_gather). D default: True.
    "sp_gather_words": Knob(BOOL, False),
    # sp_o_proj.py (arm_after_load, sp_a2a_oproj replicate): SP o_proj all-to-all
    # by the exchange kernel from this many tokens. 0 off. D default: 4096.
    "sp_oproj_exchange_min_tokens": Knob(NONNEG_INT, 0, values=(4096,)),
    # With sp_oproj_exchange_min_tokens: the kernel quantizes the heads itself.
    # D default: True.
    "sp_oproj_exchange_quant": Knob(BOOL, False),
    # model.py: full-SP steps run as this many microbatches. 1 off. D default: 1.
    "sp_pingpong": Knob(NONNEG_INT, 1, values=(2,)),
    # With sp_pingpong: fewest step tokens. D default: 8192.
    "sp_pingpong_min_tokens": Knob(NONNEG_INT, 8192),
}

VARIANTS: dict[str, dict[str, Variant]] = {
    # The target model and the checkpoint's dspark/ draft.
    "model": {"msa_sparse": Variant(f"{_PKG}.model:MiniMaxM3SparseForCausalLM")},
    "draft": {"dspark": Variant(f"{_PKG}.dspark:MiniMaxM3DSparkForCausalLM")},
    **{slot: knob.variants() for slot, knob in KNOBS.items()},
}
