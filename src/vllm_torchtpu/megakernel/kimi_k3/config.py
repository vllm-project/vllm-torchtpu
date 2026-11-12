# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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
"""Kernel settings for the Kimi-K3 megakernels.

Kernel modules read their settings from :func:`active` when they are
imported (most settings are module constants), so a non-default config must
be installed with :func:`install` before the first kernel import. Serving and
the standalone tools install overrides before building the program.
"""

import dataclasses
import hashlib
import json
from typing import Any

from vllm_torchtpu.megakernel.config import set_active_kernel_config

LOAD_FIELDS = ("read_streams", "load_inflight_gb")


@dataclasses.dataclass(frozen=True)
class KernelConfig:
    # Decode context parallel attention.
    dcp_group: int = 32
    # Attention data parallelism of the decoder (TP32 / dp heads per DP group
    # of 32 / dp ranks, each with its own rows); needs dcp_group = 32 / dp.
    attention_dp: int = 1
    # Block tables: "local" (vLLM's rank-local DCP tables) or "global" (global
    # page ids).
    dcp_tables: str = "local"
    # MLA decode key tile (tokens per page fold). 2048 applies only to FP8 plain
    # decode at attention_dp=2, dcp_group=16 with 32 rows per DP group (B64);
    # everything else uses 1024.
    mla_decode_ktile: int = 1024
    # Kimi-K3.1 at DCP32, at these shapes (requests, rows per sequence): the target's
    # chunked DCP attention combines in two stages (each host merges its partials,
    # BF16, before one exchange across hosts).
    dcp_host_combine_shapes: tuple[tuple[int, int], ...] = (
        (4, 4),
        (8, 4),
        (4, 8),
        (16, 4),
        (32, 1),
    )
    # The compile sizes (requests: rows / rows per sequence) whose decode layer's
    # attention cond has the delta-attention (KDA) branch as its first region and
    # the latent-attention (MLA) branch second: the same computation, another code
    # order in the rolled layer loop.
    kda_branch_first_batches: tuple[int, ...] = (1, 2, 4, 32)
    # The attention output's reduce-scatter and host all-reduce in one hop at
    # attention DP2 with four row owners, at these rows of a DP group (0: none): each
    # rank pair's BF16 partial of a row goes straight to the row's owners, which sum
    # host by host as the two hops do. The same values; only BF16 partials on the wire.
    attention_output_one_hop_rows: tuple[int, ...] = (16, 32)
    # Attention DP2's verify at these rows of a DP group runs its KDA as one body for
    # both held shards (traced index), not two unrolled ones: half the KDA code in the
    # layer loop. The same values. 0: none.
    kda_rolled_shard_rows: tuple[int, ...] = (16, 32, 48, 64)
    # Attention DP2's verify at these rows of a DP group runs one KDA body for the
    # state stream's row chunks (traced chunk index, projections staged by chunk).
    # The same values. 0: none.
    kda_rolled_chunk_rows: tuple[int, ...] = (16, 32, 48, 64)
    # The decoder's rolled layers at these compile sizes (requests: rows / rows per
    # sequence) in two loops, the KDA layers of each group nested before its MLA layer,
    # each kind with its own copy of the layer code: a KDA layer's code runs without
    # jumping over the MLA attention. The same values. 0: none.
    layer_kind_loops_batches: tuple[int, ...] = (2, 8, 16, 24, 64, 96, 128)
    # With layer_kind_loops_batches, at these compile sizes each of a group's three KDA
    # layers has its own copy of the code (no nested loop), so every overlay in a group
    # follows the one before it. The same values; more code. 0: none.
    layer_kda_copies_batches: tuple[int, ...] = (2, 8, 16, 24, 64, 96, 128)
    # At DCP32, at these compile sizes: layer_kind_loops_batches and
    # layer_kda_copies_batches together. The same values; more code.
    layer_copies_dcp32_batches: tuple[int, ...] = (1, 2, 4, 8)
    # Plain attention DP2 at B96 with the BF16 query wire: the query and partial-output
    # ring slots (2, 3 or 4; 4 sends a chunk's queries ahead). The same values.
    dcp_ring_slots_b96: int = 3
    # At DCP32, in verifies at these compile sizes: the latent all-gather starts before
    # the route's scores. Kimi-K3.1's B8x4 verify, whose router overlaps the latent
    # gather, starts it after the score send.
    dcp32_latent_gather_first_verify_batches: tuple[int, ...] = (8,)
    # Attention DP2 in four-row verifies, at these compile sizes (requests: rows / rows
    # per sequence): the row all-gathers before attention and before the MoE send every
    # two rows as they are mixed and normalized, not all rows after. The same values.
    dp_rows_sent_as_ready_batches: tuple[int, ...] = (8, 16, 24, 32)
    # At DCP32, at these compile sizes (0: none): the same row sends in four-row
    # verifies with four row owners.
    dcp32_rows_sent_as_ready_batches: tuple[int, ...] = (4,)
    # The DCP query all-gathers' wire (target and MLA DSpark draft): "bf16"
    # sends the BF16-rounded queries and Kimi-K3.1's index fields (FP8 values,
    # exact in BF16) and each receiver quantizes the queries to FP8 exactly as
    # the sender would; "fp8" sends FP8 query/scale packets and FP8 field codes.
    dcp_query_wire: str = "bf16"
    # Kimi-K3.1 attention DP2 in DSpark verifies, at these compile sizes: the expert
    # order comes once per layer from the used experts and each pair computes only its
    # own masks, not the next experts over every pending route. The same values.
    expert_order_once_batches: tuple[int, ...] = (2, 4, 8, 16, 24, 32)
    # Attention DP2 at these shapes (requests, rows per sequence), with eight-row
    # compact overflow passes: an expert of more than eight rows runs sixteen rows a
    # pass, its two eight-row halves sharing each converted gate/up tile. The
    # same values. Off at 128 rows, where the larger expert loop takes
    # instruction-overlay waits.
    expert_sixteen_row_pass_shapes: tuple[tuple[int, int], ...] = (
        (16, 4),
        (24, 4),
        (64, 1),
        (96, 1),
    )
    # Routed experts (MXFP4, the pre-shard format).
    mxfp4_block: int = 2048
    mxfp4_pair_tile: int = 512
    mxfp4_static_tile: int = 0
    # None: 1024 at B96, 512 at power-of-two B1-B128, else unsplit (0).
    mxfp4_dot_tile: int | None = None
    pooled_weights: bool = True
    shared_shards: bool | None = None  # None: at B128
    compact_only: bool = False
    singleton_block: bool | None = None  # None: at B16-B128
    stage_blocks: bool | None = None  # None: at B16-B128
    b16_compact_experts: bool = True
    shared_expert_finishers: bool = True
    compact_overflow: bool = True
    b4_attention_gather: bool = True
    fused_cache_commit: bool = True
    # Kimi-K3.1: the fused cache commit also writes the index keys (key row
    # and exponent byte); off: two XLA scatters after it.
    fused_index_commit: bool = True
    decode_no_hlo_calls: bool = True  # no deduplicated HLO calls at B8..B128, DP B2/B4
    shard_routing: bool = False
    kda_staged: bool = False
    # DP1/DP2 plain decode above B16: the stack writes KDA post-states into
    # their slots (no separate commit); null-slot rows are skipped.
    kda_inplace_writes: bool = True
    # The KDA state commits skip rows whose target is a null slot (padding).
    kda_skip_null_commits: bool = True
    weight_streams: tuple[tuple[str, tuple], ...] = ()  # (weight, (axis, streams))
    # VMEM and compiler settings.
    vmem_limit_mb: int = 64
    vmem_spill_reserve_mb: float = 5.0
    internal_scratch_kb: int = 0
    bounds_checks: bool = False
    # The MLA DSpark draft's DCP32 BF16 query all-gather at these (requests, rows a
    # request): only the block's rows, in whole [16, 128] tiles, not every row in a
    # slice of padded tiles. The same values.
    draft_query_wire_tiles_shapes: tuple[tuple[int, int], ...] = (
        (2, 4),
        (4, 4),
        (8, 4),
        (16, 4),
    )
    # The MLA DSpark draft's DCP attention over an FP8 cache: "fp8" quantizes
    # the queries per head row and the probabilities as the target's verify
    # does; "bf16" keeps both BF16 against the FP8 pages (converted exactly).
    draft_attention_operands: str = "fp8"
    # The prefill's routed experts: 16 is EP16/TP2 (56 experts a rank, its
    # own regrouped copy); 8 is EP8/TP4 (112 experts a rank), the decoder's
    # tensors, as the aggregate engine's prefill runs them.
    prefill_expert_parallel: int = 16
    # Prefill attention.
    # Prefill MLA flash tiles (queries x keys per step).
    mla_flash_qtile: int = 1024
    mla_flash_ktile: int = 2048
    # The most row-tokens (rows x local tokens) one decode score-and-select
    # pass holds scores for; a call of dsa_select_split_rows or more rows above
    # it scores and selects its rows in two halves. 64 rows at 688K tokens of
    # context fit the attention allocation's free VMEM. 32 rows fit at every
    # table width. Kimi-K3.1's DCP32 B16x4 verify runs one pass at every table width.
    dsa_select_row_tokens: int = 64 * 22528
    dsa_select_split_rows: int = 48
    # Kimi-K3.1 under attention DP, at calls that split in halves: (DP group rows,
    # local tokens a row) of a one-pass form the stack also compiles for plain
    # decode, (DP group rows, local tokens a row, rows a sequence) for verifies,
    # and a step whose rows all fit it runs it (a device-side choice between the
    # two kernels); the same selection. Its views hold the scores, a byte mask and
    # the index ring, so its width is set per row count here, not by
    # dsa_select_row_tokens. Empty: halves only.
    dsa_select_capped_tokens: tuple[tuple[int, ...], ...] = (
        (48, 43520),
        (64, 22528),
        (48, 43520, 4),
    )
    # Kimi-K3.1's select at 16 rows and more: virtual rows in descending
    # order of their sequences' positions (one permutation a step), so each
    # 8-row block's passes run to bounds of similar rows.
    dsa_select_sort: bool = True
    # Kimi-K3.1's select at eight rows: each round's digit counts go out as
    # 16-bit halves of int32 lanes (half the bytes) in a flat exchange, the
    # receiver unpacking every member's packet before the sum; while a row's
    # local tokens (and so every count) stay below 2^16, else int32 counts in
    # the host exchange.
    dsa_select_pack16: bool = True
    # Kimi-K3.1's select: stop the rounds once every row is decided (the count
    # at or above the lower edge of its current bin is exactly k, so every key
    # in the bin is selected), checked from the round that has resolved 20 bits.
    dsa_select_stop: bool = True
    # Kimi-K3.1's select at eight rows and below (packed counts): key planes a
    # loop trip. 2 or 4 also make the targets and shift once a block, count an
    # odd plane in a tail, and fold the 8-bit fields into 16-bit lane pairs
    # before the row sums.
    dsa_select_count_unroll: int = 2
    # Kimi-K3.1's select at 16 and 32 rows: 0 is a compare per threshold; 2 or
    # 4 count the digits in packed 8-bit counters (four a lane), that many key
    # planes a loop trip (as dsa_select_count_unroll at 2 or 4).
    dsa_select_packed_unroll: int = 4
    # Kimi-K3.1's select in 16-rank DCP groups (attention DP2) at this many rows
    # and more, plain decode and verifies (0: off): a first round over the
    # 64-bin window of the scores' exponents, the keys in each row's bin
    # compacted, then 4-bit digits over the candidates (dsa_select module
    # docstring); one pass or halves.
    dsa_select_window_rows: int = 16
    # Candidate planes a row keeps per lane in that form (a lane with more
    # counts every plane): two passes' select state over half of the index
    # weights holds 8 at B96 and B128 with 1M-token tables.
    dsa_select_window_slots: int = 8
    # Kimi-K3.1's gathered sparse fold (kernels/dsa_gather.py): a sparse row of at
    # least dsa_gather_min_pages local pages whose selection lists at most
    # dsa_gather_capacity sublane rows folds only those rows; other rows fold
    # their pages masked. Attention DP plain decode of four group rows and up,
    # FP8. Another fold partition: not bit-identical to the masked fold.
    dsa_gather: bool = True
    dsa_gather_min_pages: int = 8
    dsa_gather_capacity: int = 256
    # Also verify sequences (four rows, cached FP8 verify): one list a sequence,
    # the union of its rows' selections, of at most dsa_gather_verify_capacity rows.
    dsa_gather_verify: bool = True
    dsa_gather_verify_capacity: int = 512
    # Kimi-K3.1's indexer at calls of eight rows, at these compile sizes (requests:
    # rows / rows per sequence; B1x8, B2x4 at DCP32, B4x4 at attention DP2): the index fields on
    # their own all-gather (as chunked calls), not on the query packets, so the score
    # and the select overlap the query all-gather. The same values.
    dsa_fields_own_gather_batches: tuple[int, ...] = (1, 2, 4)
    # The decode scorer's new tokens: in groups of 8 rows in the scoring order
    # (a call of a multiple of 8 rows whose verify sequences divide 8), one MXU
    # dot of the group's queries against its 8 new keys scores every row's own
    # and earlier rows' tokens; off, each row scores them with one dot per
    # token. The scores are the same bits either way.
    dsa_group_new_tokens: bool = True
    # The decode scorer's cached pages, block-major (calls of 8 rows and up
    # with grouped new tokens): a loop step scores one page of each of up to 8
    # verify sequences (or two pages of a call's only sequence), every read
    # before any store, so the MXU feed of one page overlaps the drain of
    # another; one store per 8-row tile. The scores are the same bits.
    dsa_score_block_major: bool = True
    # The decode scorer at calls of four rows of one verify sequence, at these compile
    # sizes (attention DP2 B2x4, two parts a row): block-major cached pages and one MXU
    # dot for the four new keys, as dsa_score_block_major at eight rows. The same bits.
    dsa_score_four_rows_batches: tuple[int, ...] = (2,)
    # Kimi-K3.1's prefill attention: "off" expands the arena per head and
    # masks the flash kernel by the selection; "rows" attends a rank's own rows
    # at all 96 heads over their selected tokens (stages and the TP32 slice,
    # which then hold every head's query and KV up-projections).
    mla_sparse_prefill: str = "off"
    # "rows": windows whose longest context (cached + new tokens) is at most
    # this many tokens take the masked flash instead (0: never); windows of
    # up to 2048 tokens, then wider ones.
    mla_sparse_dense_below: int = 57344
    mla_sparse_dense_below_wide: int = 32768
    # Kimi-K3.1's decoder stack and draft ops' XLA optimization and memory fitting effort
    # ("O0".."O3"; empty: the eager default).
    decode_compile_effort: str = "O2"
    # Weight loading.
    read_streams: int = 4
    load_inflight_gb: float = 16.0
    # Diagnostics (off in serving): dcp_skip and debug_skip skip named work, so
    # results are invalid (timing or hang bisection only); the rest add trace
    # scopes, VMEM reports or VMEM padding.
    dcp_skip: tuple[str, ...] = ()
    debug_skip: tuple[str, ...] = ()
    phase_scopes: bool = False
    pool_report: bool = False
    vmem_report: bool = False
    vmem_pad_kb: int = 0

    def __post_init__(self) -> None:
        if self.dsa_select_count_unroll not in (1, 2, 4):
            raise ValueError("dsa_select_count_unroll is 1, 2 or 4")
        if self.dsa_select_packed_unroll not in (0, 2, 4):
            raise ValueError("dsa_select_packed_unroll is 0, 2 or 4")
        if self.prefill_expert_parallel not in (8, 16):
            raise ValueError("prefill_expert_parallel is 8 or 16")
        if self.mla_sparse_prefill not in ("off", "rows"):
            raise ValueError("mla_sparse_prefill is off or rows")
        if self.draft_attention_operands not in ("fp8", "bf16"):
            raise ValueError("draft_attention_operands is fp8 or bf16")
        if self.mla_decode_ktile not in (1024, 2048):
            raise ValueError("mla_decode_ktile supports 1024 or experimental 2048")
        if self.mla_decode_ktile == 2048 and (
            self.attention_dp != 2 or self.dcp_group != 16
        ):
            raise ValueError(
                "mla_decode_ktile=2048 requires attention_dp=2 and dcp_group=16"
            )

    def key(self) -> str:
        """A stable digest of every field that shapes a kernel, for caches of
        compiled kernels (the weight-loading settings change none)."""
        fields = {
            name: value
            for name, value in dataclasses.asdict(self).items()
            if name not in LOAD_FIELDS
        }
        if fields["prefill_expert_parallel"] == 16:
            # The P/D digests from before the field existed.
            del fields["prefill_expert_parallel"]
        blob = json.dumps(fields, sort_keys=True, default=list)
        return hashlib.sha256(blob.encode()).hexdigest()[:16]

    def replace(self, **fields: Any) -> "KernelConfig":
        return dataclasses.replace(
            self, **{name: _coerce(self, name, value) for name, value in fields.items()}
        )


def _coerce(config: KernelConfig, name: str, value: Any) -> Any:
    """Parse a command-line string into the field's type."""
    current = getattr(config, name)
    if not isinstance(value, str):
        return value
    if current is None:  # an optional override: parse by the declared type
        if value.lower() in ("", "none"):
            return None
        kind = str(KernelConfig.__dataclass_fields__[name].type)
        if kind.startswith("bool"):
            return value.lower() in ("1", "true", "yes", "on")
        if kind.startswith("int"):
            return int(value)
    if isinstance(current, bool):
        return value.lower() in ("1", "true", "yes", "on")
    if isinstance(current, int):
        return int(value)
    if isinstance(current, float):
        return float(value)
    if name == "weight_streams":
        return tuple(sorted((k, tuple(v)) for k, v in json.loads(value).items()))
    if str(KernelConfig.__dataclass_fields__[name].type).startswith(
        "tuple[tuple[int, int]"
    ):
        # Shapes as "requests x rows,...", e.g. "32x4,64x1".
        return tuple(
            tuple(int(n) for n in item.split("x"))
            for item in filter(None, value.split(","))
        )
    if isinstance(current, tuple):
        items = tuple(filter(None, value.split(",")))
        return (
            tuple(int(item) for item in items)
            if current and isinstance(current[0], int)
            else items
        )
    return value


_ACTIVE: KernelConfig | None = None


def install(config: KernelConfig) -> KernelConfig:
    """Fix the process's kernel config. Kernel modules read it at import, so
    installing a different config after the first import is an error."""
    global _ACTIVE
    if _ACTIVE is not None and config != _ACTIVE:
        raise RuntimeError(
            f"K3 kernel config is already fixed ({_ACTIVE}); install {config} before "
            "the first kernel import"
        )
    _ACTIVE = config
    set_active_kernel_config(config)
    return config


def active() -> KernelConfig:
    """The installed config, or the defaults (installed on first use)."""
    return _ACTIVE if _ACTIVE is not None else install(KernelConfig())
