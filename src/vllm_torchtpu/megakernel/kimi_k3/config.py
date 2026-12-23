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

LOAD_FIELDS = ("read_streams", "load_inflight_gb", "load_sync_joins")
ROUTED_EXPERT_FIELDS = (
    "routed_expert_slots",
    "routed_expert_fp8_activations",
    "latent_gather_staged",
    "routed_tail_forward",
    "routed_tail_chunks",
    "routed_tail_async",
    "latent_stage_two_selection",
    "shared_reduction_chunks",
    "shared_reduction_poll",
    "vmem_profile",
)
# Listed rows a trip of a gathered step's DMA issue at attention DP2's plain shapes
# (dsa_gather_issue_unroll_shapes).
PLAIN_GATHER_ISSUE_UNROLL = 16
# The same at the B4 x 4 to B64 x 4 verifies ((4, 4), (8, 4), (16, 4), (24, 4), (32, 4),
# (48, 4) and (64, 4)).
VERIFY_GATHER_ISSUE_UNROLL = 16
# DCP peers a merge loop trip at the B8 x 4, B16 x 4 and B24 x 4 verifies
# (dcp_merge_unroll_verify_shapes).
VERIFY_DCP_MERGE_UNROLL = 4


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
        (2, 8),
        (4, 8),
        (8, 8),
        (16, 4),
        (32, 1),
        (64, 1),
    )
    # The compile sizes (requests: rows / rows per sequence) whose decode layer's
    # attention cond has the delta-attention (KDA) branch as its first region and
    # the latent-attention (MLA) branch second: the same computation, another code
    # order in the rolled layer loop.
    kda_branch_first_batches: tuple[int, ...] = (1, 2, 4, 8, 16, 24, 32)
    # The attention output's reduce-scatter and host all-reduce in one hop at
    # attention DP2 with four row owners, at these rows of a DP group (0: none): each
    # rank pair's BF16 partial of a row goes straight to the row's owners, which sum
    # host by host as the two hops do (at attention_output_bf16_host_rows each host sum
    # rounded to BF16 as the two-hop wire rounds it). The same values; only BF16
    # partials on the wire.
    attention_output_one_hop_rows: tuple[int, ...] = (8, 16, 24)
    # The two-hop form's host all-reduce at these rows of a DP group (0: none): each
    # host's FP32 partial sum crosses to the group's other host in BF16, and both
    # hosts add the two rounded sums in FP32. One more BF16 rounding a host; the
    # wire at BF16, as the one-hop partials.
    attention_output_bf16_host_rows: tuple[int, ...] = (8, 24, 32, 40, 48, 64)
    # Attention DP2's verify at these rows of a DP group runs its KDA as one body for
    # both held shards (traced index), not two unrolled ones: half the KDA code in the
    # layer loop. The same values. 0: none.
    kda_rolled_shard_rows: tuple[int, ...] = (16, 32, 48, 64, 96, 128)
    # Attention DP2's verify at these rows of a DP group runs one KDA body for the
    # state stream's row chunks (traced chunk index, projections staged by chunk).
    # The same values. 0: none.
    kda_rolled_chunk_rows: tuple[int, ...] = (16, 32, 48, 64, 96, 128)
    # Attention DP2 at these shapes (requests, rows per sequence; plain B48 counts as
    # 64 requests, B80 as 96): the second held shard's KDA input projection runs
    # inside the first shard's recurrence chunks, so its weight stream overlaps that
    # recurrence instead of following it (verifies: in the rolled shard body,
    # kda_rolled_shard_rows; the unstreamed B2x8 and B4x4 verifies: the second's first
    # leading chunks in its recurrence's region, both output gates in the second's).
    # The same values.
    kda_projection_ahead_shapes: tuple[tuple[int, int], ...] = (
        (32, 1),
        (64, 1),
        (96, 1),
        (128, 1),
        (8, 4),
        (16, 4),
        (24, 4),
        (32, 4),
        (48, 4),
        (64, 4),
        (4, 8),
        (2, 8),
        (4, 4),
    )
    # Attention DP2 at these shapes (as kda_projection_ahead_shapes): the KDA output
    # projection's ring slots lie over the input projection ring's last slots and load
    # once the input's last chunk is consumed, so the input ring is deeper by their
    # slot count at the same VMEM and more of it loads during the previous layer's MoE
    # tail. The same values. Not the B32x4 verify: its rolled shard body reads the
    # output projection soon after the input's last chunk, and waits on the late load.
    kda_output_over_input_ring_shapes: tuple[tuple[int, int], ...] = (
        (32, 1),
        (64, 1),
        (96, 1),
        (128, 1),
    )
    # Attention DP2 at these shapes (requests, rows per sequence; plain B48 and B80 are
    # (48, 1) and (80, 1), not B64's and B96's): a KDA layer's state stream is
    # allocated before its pre-attention row gather and fills every chunk buffer then,
    # so those reads land while the gather waits on the interconnect instead of
    # sharing HBM with the projections and recurrence. The same values. Not B32: no gain
    # there over the attention changes. At the B48x4 and B64x4 verifies
    # (KDA_PROJECT_AFTER_STATE_SHAPES) the output projection follows the stream's scope.
    kda_state_early_prime_shapes: tuple[tuple[int, int], ...] = (
        (64, 1),
        (80, 1),
        (96, 1),
        (128, 1),
        (4, 8),
        (8, 4),
        (16, 4),
        (24, 4),
        (48, 4),
        (64, 4),
        (32, 4),
    )
    # Attention DP2 at these shapes (as kda_state_early_prime_shapes): the KDA input
    # projection's ring gains slots in pool region B, which a KDA layer leaves free from
    # the previous layer's MoE tail until its own MoE prepare weights load after
    # attention. Their first chunks load at the layer's start, under its pre-attention
    # mix and row gather (at decode_megakernel.KDA_REGION_B_IN_TAIL_SHAPES from the
    # previous layer's MoE tail), so less of the projection streams inside KDA. The
    # same values. Not B32: flat there.
    kda_input_region_b_shapes: tuple[tuple[int, int], ...] = (
        (64, 1),
        (80, 1),
        (96, 1),
        (128, 1),
        (48, 4),
        (64, 4),
        (4, 8),
        (2, 8),
        (4, 4),
        (8, 4),
        (16, 4),
        (24, 4),
        (32, 4),
    )
    # The decoder's rolled layers at these compile sizes (requests: rows / rows per
    # sequence) in two loops, the KDA layers of each group nested before its MLA layer,
    # each kind with its own copy of the layer code: a KDA layer's code runs without
    # jumping over the MLA attention. The same values. 0: none.
    layer_kind_loops_batches: tuple[int, ...] = (2, 4, 8, 16, 24, 32, 48, 64, 96, 128)
    # With layer_kind_loops_batches, at these compile sizes each of a group's three KDA
    # layers has its own copy of the code (no nested loop), so every overlay in a group
    # follows the one before it. The same values; more code. 0: none.
    layer_kda_copies_batches: tuple[int, ...] = (2, 4, 8, 16, 24, 32, 48, 64, 96, 128)
    # Attention DP2 with layer_kda_copies_batches, at these shapes (requests, rows per
    # sequence; plain B48 counts as 64 requests, B80 as 96): layers 1, 2 and M 3 run
    # before the group loop and M 92 after it (as Kimi-K3.1's B1x8 does), so no
    # iteration skips a KDA copy and the code that runs next is the overlay that
    # loads next. The same values; more code.
    layer_peeled_groups_shapes: tuple[tuple[int, int], ...] = (
        (32, 1),
        (64, 1),
        (96, 1),
        (128, 1),
        (4, 4),
        (2, 8),
        (8, 4),
        (16, 4),
        (24, 4),
        (32, 4),
        (48, 4),
        (64, 4),
        (4, 8),
    )
    # At DCP32, at these compile sizes: layer_kind_loops_batches and
    # layer_kda_copies_batches together. The same values; more code.
    layer_copies_dcp32_batches: tuple[int, ...] = (1, 2, 4, 8, 64)
    # Plain attention DP2 at B96 with the BF16 query wire (only with (96, 1) out of
    # dcp_fp8_query_shapes): the query and partial-output ring slots (2, 3 or 4; 4 sends
    # a chunk's queries ahead). The same values.
    dcp_ring_slots_b96: int = 3
    # At DCP32, in verifies at these compile sizes: the latent all-gather starts before
    # the route's scores. Kimi-K3.1's B8x4 verify and the aggregate engine's B4x4
    # verify, whose routers overlap the latent gather, start it after the score send.
    dcp32_latent_gather_first_verify_batches: tuple[int, ...] = (4, 8)
    # Attention DP2 in four-row verifies, at these compile sizes (requests: rows / rows
    # per sequence): the row all-gathers before attention and before the MoE send every
    # two rows as they are mixed and normalized, not all rows after. The same values.
    dp_rows_sent_as_ready_batches: tuple[int, ...] = (8, 16, 24, 32)
    # At these attention-DP2 verify shapes (requests, rows per sequence), whose rank
    # pair's two cores hold the same rows: each core mixes and normalizes only the
    # half of the rows it sends and gets the other half from the other core. The same
    # values. (32, 4) and (24, 4) send rows as ready, their pieces split over the pair
    # at the second eight-row mix tile (B24x4: eight rows and four);
    # (64, 4), under the B256 VMEM profile, sends both mixtures' halves whole through
    # the HBM wires; (4, 8), whose rows are not sent as ready, only holds the semaphore.
    dp_rows_mixed_by_core_shapes: tuple[tuple[int, int], ...] = (
        (32, 4),
        (64, 4),
        (4, 8),
        (24, 4),
    )
    # At DCP32, at these compile sizes (0: none): the same row sends in four-row
    # verifies with four row owners.
    dcp32_rows_sent_as_ready_batches: tuple[int, ...] = (4, 8)
    # The DCP query all-gathers' wire (target and MLA DSpark draft): "bf16"
    # sends the BF16-rounded queries and Kimi-K3.1's index fields (FP8 values,
    # exact in BF16) and each receiver quantizes the queries to FP8 exactly as
    # the sender would; "fp8" sends FP8 query/scale packets and FP8 field codes.
    dcp_query_wire: str = "bf16"
    # Attention DP2 at these shapes (requests, rows per sequence): FP8 query packets
    # whatever dcp_query_wire says, half the BF16 packet's bytes on the chunked query
    # all-gather, and with them four ring slots (queries two chunks ahead). The same
    # values.
    dcp_fp8_query_shapes: tuple[tuple[int, int], ...] = (
        (32, 1),
        (48, 1),
        (64, 1),
        (80, 1),
        (96, 1),
        (128, 1),
        (32, 4),
        (8, 4),
        (16, 4),
        (24, 4),
        (2, 8),
        (4, 4),
        (48, 4),
    )
    # Of dcp_fp8_query_shapes, at these: five ring slots, queries three chunks ahead,
    # so the relay forwards a chunk's packets a chunk time after they left (with
    # four, the 4-row chunks of plain B96 waited on them). The same values. Their
    # BF16 wire's depth is dcp_ring_slots_b96's. Not plain B128: with it and
    # dcp_double_send_shapes it does not fit VMEM at serving table pages.
    dcp_five_ring_slots_shapes: tuple[tuple[int, int], ...] = ((96, 1),)
    # Kimi-K3.1 attention DP2 in DSpark verifies, at these compile sizes: the expert
    # order comes once per layer from the used experts and each pair computes only its
    # own masks, not the next experts over every pending route. The same values.
    expert_order_once_batches: tuple[int, ...] = (2, 4, 8, 16, 24, 32, 48, 64)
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
    # Kimi-K3.1 attention DP2 verifies at these shapes (requests, rows per sequence):
    # the DSpark aux hidden capture after a layer is one body for every aux layer (its
    # slot from the layer index), and the layer copies of one attention kind
    # (layer_kind_loops_batches) capture only after layers of that kind. The same
    # values.
    aux_capture_one_body_shapes: tuple[tuple[int, int], ...] = (
        (2, 8),
        (4, 4),
        (8, 4),
        (16, 4),
        (24, 4),
        (32, 4),
        (48, 4),
        (64, 4),
        (4, 8),
    )
    # Batched DSpark verifies at these shapes (requests, rows per sequence), at
    # attention DP1 or DP2: the step's verify operand is built with one op per field
    # for all requests, not a few small ops per request. The same values.
    dspark_enter_one_pass_shapes: tuple[tuple[int, int], ...] = (
        (2, 8),
        (4, 4),
        (8, 4),
        (16, 4),
        (24, 4),
        (32, 4),
        (48, 4),
        (64, 4),
    )
    # The same verifies at these shapes (one pass, attention DP2): the enter op also
    # returns the verify's packet (operand, plan rows, modes), not a separate op
    # building it from the operand: one device program fewer a step. The same values.
    dspark_enter_packet_shapes: tuple[tuple[int, int], ...] = (
        (2, 8),
        (4, 4),
        (8, 4),
        (16, 4),
        (24, 4),
        (32, 4),
        (48, 4),
        (64, 4),
    )
    # The same verifies at these shapes (one pass too): the enter op's fields are one
    # scalar kernel (dspark_dp2.make_enter_operand), not ~30 small XLA ops of a
    # microsecond or more each. The same values.
    dspark_enter_kernel_shapes: tuple[tuple[int, int], ...] = (
        (2, 8),
        (4, 4),
        (8, 4),
        (16, 4),
        (24, 4),
        (32, 4),
        (48, 4),
        (64, 4),
    )
    # The scalar enter code (the enter kernel's, or the draft control kernel's at
    # draft_chained_enter_shapes) at these shapes copies a request's block-table row
    # with its page loop unrolled: ~3 bundles a page, not ~13 (at 64 requests and
    # serving's 128 table pages ~13 us, not ~50). The same values.
    dspark_enter_unrolled_table_shapes: tuple[tuple[int, int], ...] = ((48, 4), (64, 4))
    # Routed experts (MXFP4, the pre-shard format).
    mxfp4_block: int = 2048
    mxfp4_pair_tile: int = 512
    mxfp4_static_tile: int = 0
    # None: 1024 at B96, 512 at power-of-two B1-B128 and attention DP2's B48 and
    # B80, else unsplit (0).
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
    # Attention DP2 verifies at these shapes (requests, rows per sequence): the fused
    # commit writes each latent tile's owned rows and their index keys together, one
    # read and one write of each tile, not a row at a time. The same bytes.
    commit_tile_rows_shapes: tuple[tuple[int, int], ...] = (
        (2, 8),
        (4, 4),
        (8, 4),
        (16, 4),
        (24, 4),
        (32, 4),
        (48, 4),
    )
    # Attention DP2 at these shapes (requests, rows per sequence): the fused commit
    # writes a sequence's rows together, one read and write of each tile they share,
    # with several sequences' tiles in flight, instead of a row at a time. The same
    # bytes. Plain decode's rows are one-row sequences. Takes precedence over
    # commit_tile_rows_shapes.
    cache_commit_sequence_shapes: tuple[tuple[int, int], ...] = (
        (2, 8),
        (4, 4),
        (8, 4),
        (16, 4),
        (24, 4),
        (32, 4),
        (48, 4),
        (64, 4),
        (96, 1),
        (128, 1),
    )
    # Of cache_commit_sequence_shapes: a sequence piece's index-key tiles and scale
    # tiles move in one copy each over the MLA layers (the index cache holds a block's
    # layers together), not one copy a layer: 2 copies a direction, not 48. The same
    # bytes.
    cache_commit_layer_run_shapes: tuple[tuple[int, int], ...] = ((48, 4), (64, 4))
    # Of cache_commit_sequence_shapes: the sequence passes merge a sequence's latent,
    # key and exponent bytes into their tiles as 32-bit words (four token rows of the
    # 8-bit tiles), a shift and a byte mask a word, not a select a row over each tile.
    # The same bytes.
    cache_commit_word_merge_shapes: tuple[tuple[int, int], ...] = ((48, 4), (64, 4))
    # Attention DP2 verifies with Kimi-K3.1's fused index commit at these shapes: the
    # stack hands the MLA layers' new rows out layer-major, only the DP group's rows and
    # the latents as whole 640-lane rows (decode_megakernel.layer_major_handoff), the
    # layout the word merges read, so only their FP8 convert runs between the stack and
    # the commit, not a transpose, slices and a concat of them.
    cache_handoff_layer_major_shapes: tuple[tuple[int, int], ...] = ((48, 4), (64, 4))
    # Attention DP2 verifies at these shapes (requests, rows per sequence): the
    # embedding rows' TP sum runs in BF16, not FP32 (half the bytes). Every row is
    # nonzero on its owner rank only, so the sum is exact and the bits are the same.
    # (32, 4), (48, 4) and (64, 4) take decode_megakernel.EMBEDDING_HOLDER_SHAPES' owner
    # sends instead.
    embedding_bf16_sum_shapes: tuple[tuple[int, int], ...] = (
        (2, 8),
        (4, 4),
        (8, 4),
        (16, 4),
        (24, 4),
        (32, 4),
        (48, 4),
        (64, 4),
    )
    # Attention DP2 verifies at these shapes: the greedy acceptance gathers each
    # rank's [maxima | ids] packet with the direct 32-peer copy kernel the single
    # verify uses (sampling._flat_gather32), not an XLA all-gather. The same values.
    verify_flat_gather_shapes: tuple[tuple[int, int], ...] = (
        (2, 8),
        (4, 4),
        (8, 4),
        (16, 4),
        (24, 4),
        (32, 4),
        (48, 4),
        (64, 4),
    )
    # Attention DP2 verifies at these shapes: the greedy acceptance takes each argmax
    # with the value or id it selects from one reduction, and the bonus token by a
    # masked sum, not take_along_axis gathers (five or six small XLA ops of a
    # microsecond or more each, three of them a step). The same tokens.
    verify_greedy_reduce_shapes: tuple[tuple[int, int], ...] = (
        (2, 8),
        (4, 4),
        (8, 4),
        (16, 4),
        (24, 4),
        (32, 4),
        (48, 4),
        (64, 4),
    )
    # Attention DP2 verifies at these shapes: the aux hidden rows return to request
    # order by one transpose (decode_ops.from_dp_group_rows), not a row gather that
    # XLA lowers to two relayout copies around it. The same values.
    verify_aux_transpose_shapes: tuple[tuple[int, int], ...] = (
        (2, 8),
        (4, 4),
        (8, 4),
        (16, 4),
        (24, 4),
        (32, 4),
        (48, 4),
        (64, 4),
    )
    # Of those, with the DP2 draft's aux reads: the stack's aux copies land the rows in
    # request order (decode_megakernel's aux_group_rows), so the verify returns them as
    # they are, with no transpose. The same values.
    verify_aux_group_rows_shapes: tuple[tuple[int, int], ...] = ((48, 4), (64, 4))
    # The same for the verify's logits rows (this rank's vocabulary shard of each
    # row, FP32), which XLA otherwise gathers as above. The same values.
    verify_logits_transpose_shapes: tuple[tuple[int, int], ...] = ((48, 4), (64, 4))
    # Greedy attention DP2 verifies at these shapes (carried commits), with the DP2
    # draft: the verify returns its final rows, not their logits, and the draft kernel
    # projects them through the target's LM head shard itself, summed as the verify's
    # XLA dot sums them, and takes the greedy decisions from its own 32-rank argmax
    # (decode_ops.PendingCarry): no LM head, argmax gather or logits transpose after
    # the verify stack. A step with sampled rows still projects them in the verify for
    # its decisions. The same logits and decisions while the kernel keeps the XLA dot's
    # summation (dspark_dp2.VERIFY_LM_PART: re-read that dot's LLO on a new compiler).
    verify_lm_head_draft_shapes: tuple[tuple[int, int], ...] = ((48, 4), (64, 4))
    # Attention DP2 verifies at these shapes: the step's tokens go to the runner's row
    # order in one op on a device index kept while the rows repeat, not a concatenate
    # and an index_select (two eager programs) on a -1 row and an index uploaded every
    # step (KimiDecoder._row_map). The same values.
    verify_row_take_shapes: tuple[tuple[int, int], ...] = (
        (2, 8),
        (4, 4),
        (8, 4),
        (16, 4),
        (24, 4),
        (32, 4),
        (48, 4),
        (64, 4),
    )
    decode_no_hlo_calls: bool = True  # no deduplicated HLO calls at B8..B128, DP B2/B4
    shard_routing: bool = False
    kda_staged: bool = False
    # DP1/DP2 plain decode above B16: the stack writes KDA post-states into
    # their slots (no separate commit); null-slot rows are skipped.
    kda_inplace_writes: bool = True
    # The KDA state commits skip rows whose target is a null slot (padding).
    kda_skip_null_commits: bool = True
    # Attention DP2 verifies at these shapes (requests, rows per sequence): the commit
    # of the accepted rows' KDA states pipelines the rows in layer pieces, one row's
    # writes under the next row's reads (paged._commit_selected_rows_pipelined). The
    # same bytes.
    kda_commit_pipelined_shapes: tuple[tuple[int, int], ...] = (
        (2, 8),
        (4, 4),
        (8, 4),
        (16, 4),
        (24, 4),
        (32, 4),
    )
    # Attention DP2 greedy verifies at these shapes, where the draft does not commit
    # the states (draft_state_commit_shapes): no recurrent KDA commit after
    # acceptance. The accepted post-states stay in a held buffer, and the next
    # verify of the shape reads a request that continues on the same row from there
    # (DecodeOps.flush_kda commits them before any other op, paged.carry_kda_states
    # the entries that moved first). The same bytes. Holds a recurrent buffer of the
    # largest shape's rows (256: 3.5 GB a rank) while these verifies run.
    kda_carried_commit_shapes: tuple[tuple[int, int], ...] = ((48, 4), (64, 4))
    # Of kda_carried_commit_shapes: the convolution commit is carried too, not a commit
    # kernel after acceptance. The stack writes the convolution post-states into a held
    # buffer and the next verify reads a continuing request's history there (the
    # recurrent states' rows). The same bytes. Holds 256 rows (155 MiB a rank).
    kda_carried_conv_shapes: tuple[tuple[int, int], ...] = ((48, 4), (64, 4))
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
    # The attention DP2 DSpark draft at these shapes (requests, rows per sequence): the
    # kernel returns each request's new ring rows as slabs, and a separate kernel
    # without collectives writes them into the ring cache in place. The same values.
    # None by default: draft_ring_in_place_shapes writes them inside the draft.
    draft_slab_commit_shapes: tuple[tuple[int, int], ...] = ()
    # The same draft at these shapes (also draft_slab_commit_shapes): a new-row slab is
    # the dspark_dp2.SLAB_TILE_ROWS-row tile holding the rows, not 128 rows. The other
    # rows are the cache's own, so the cache takes the same values.
    draft_slab_tile_shapes: tuple[tuple[int, int], ...] = ()
    # The same draft at these shapes: the o and down projections' VMEM buffers hold a
    # layer's whole weight, fetched while the previous layer runs, not one 896-column
    # chunk refilled from HBM between the chunks' matmuls. The same values.
    draft_whole_projection_shapes: tuple[tuple[int, int], ...] = (
        (2, 8),
        (4, 4),
        (8, 4),
        (16, 4),
        (24, 4),
        (32, 4),
    )
    # The same draft at these shapes: each MLP gate quarter's buffer takes the next
    # quarter as soon as its matmul is done, so the copy streams under the up quarter's
    # wait and matmul instead of starting with the next up quarter. The same values.
    draft_eager_mlp_refill_shapes: tuple[tuple[int, int], ...] = (
        (2, 8),
        (4, 4),
        (8, 4),
        (16, 4),
        (24, 4),
        (32, 4),
        (48, 4),
        (64, 4),
    )
    # The same draft at these shapes: the fc stream holds two pieces of weight rows and
    # their aux columns, each piece's copies started before the previous piece's
    # matmul, not one piece copied only after the last one's. The same values. Not at
    # (24, 4)/(32, 4): with the whole projections the second piece exceeds VMEM there.
    # At draft_lent_projection_shapes the second piece uses the down chunk slots, filled
    # only after the fc stream, and its aux columns the idle logits buffer.
    draft_double_fc_shapes: tuple[tuple[int, int], ...] = (
        (2, 8),
        (4, 4),
        (8, 4),
        (16, 4),
        (48, 4),
        (64, 4),
    )
    # The same draft at these shapes: each reduction's BF16 partials travel as FP32
    # words pairing rows, the BF16 tiling reinterpreted, not rows reshaped into 128-lane
    # rows (a relayout before every send and after every receive). The same values.
    draft_row_pair_wire_shapes: tuple[tuple[int, int], ...] = (
        (2, 8),
        (4, 4),
        (8, 4),
        (16, 4),
        (24, 4),
        (32, 4),
        (48, 4),
        (64, 4),
    )
    # The same draft at these shapes: each layer's per-head query selections and output
    # placements (the exact one-hot head_select / head_place products) run as one dot
    # per head over the group's rows, outside the per-request ring attention loop, not
    # twelve 4-row dots inside every request's visit. The same values. Not (16, 4) or
    # (24, 4): there the batched form's draft tokens differed from the per-visit dots'
    # on device (cause not found).
    draft_batched_head_dot_shapes: tuple[tuple[int, int], ...] = (
        (4, 4),
        (8, 4),
        (32, 4),
        (48, 4),
        (64, 4),
    )
    # The same draft at these shapes: each request's visit writes its new ring rows into
    # the 16-row tiles that hold them and returns only those tiles (the rows the ring
    # needs written), not two whole 128-row slabs rewritten by masks. The same values.
    draft_new_row_tile_shapes: tuple[tuple[int, int], ...] = (
        (2, 8),
        (4, 4),
        (8, 4),
        (16, 4),
        (24, 4),
        (32, 4),
        (48, 4),
        (64, 4),
    )
    # The same draft at these shapes (new-row tile shapes only): each visit copies its
    # new-row tiles straight into their rows of the ring cache operand, in place (as
    # the draft's state commit writes the KDA bank), not into slabs that a separate
    # kernel writes after the draft. The same bytes to the same rows, one call fewer.
    draft_ring_in_place_shapes: tuple[tuple[int, int], ...] = (
        (2, 8),
        (4, 4),
        (8, 4),
        (16, 4),
        (24, 4),
        (32, 4),
        (48, 4),
        (64, 4),
    )
    # The same draft at these shapes streams DEEP_RING_BUFFERS requests' ring slices
    # ahead of the attention, not two: each 512 KiB slice copy has that many visits to
    # land, and that many copies are in flight. The same values.
    draft_deep_ring_shapes: tuple[tuple[int, int], ...] = (
        (8, 4),
        (16, 4),
        (24, 4),
        (32, 4),
        (48, 4),
        (64, 4),
    )
    # The same draft at these shapes (deep ring shapes only): a pair of requests' ring
    # attentions wait for both slices first, then compute both, then send both, so the
    # two latency-bound chains (score, cross-lane max and sum, value product) overlap.
    # The same values.
    draft_paired_visit_shapes: tuple[tuple[int, int], ...] = (
        (8, 4),
        (16, 4),
        (24, 4),
        (32, 4),
        (48, 4),
        (64, 4),
    )
    # The same draft at these shapes (paired visit shapes only): a visit pair runs both
    # attentions' score products before either's softmax. The MXU runs its products in
    # program order, so with each visit's scores, softmax and value products in turn the
    # second visit's score products waited for the first's softmax and value products
    # (post-RA LLO at (8, 4): half the pair loop's bundles empty). The same products.
    draft_scores_first_shapes: tuple[tuple[int, int], ...] = (
        (8, 4),
        (16, 4),
        (24, 4),
        (32, 4),
    )
    # The same draft at these shapes (row-pair wire shapes only) sums the fc stream's
    # partial in the reduction stage buffer, idle until the first o projection, not in
    # a [rows, 896] FP32 buffer of its own: 224 KiB less VMEM at (32, 4). The same sums.
    draft_fc_partial_in_stage_shapes: tuple[tuple[int, int], ...] = ((32, 4),)
    # The same draft at these shapes (row-pair wire shapes only): each reduction's
    # cross-host exchange and host gather run by row halves (at (24, 4), whose halves
    # are not whole row-pair word tiles, 32 rows then 16), so the gather of one part
    # goes out over the host's links while the other part crosses hosts. The same
    # values.
    draft_split_reduction_shapes: tuple[tuple[int, int], ...] = (
        (16, 4),
        (24, 4),
        (32, 4),
        (48, 4),
        (64, 4),
    )
    # The same draft at these shapes (split reduction shapes only): a layer attends the
    # first half of its requests, projects their rows through o and sends that row
    # half's reduce-scatter partials, then attends the second half, so the first half's
    # wires fly under the second half's visits. The same values (row halves of the same
    # dots).
    draft_split_attention_shapes: tuple[tuple[int, int], ...] = (
        (32, 4),
        (48, 4),
        (64, 4),
    )
    # The same draft at these shapes (split reduction shapes only): each reduction's
    # host gather sends a rank's chunk to one core of each other chip of its host
    # (dspark_dp2.CHIP_GATHER_PEERS), which relays it to its sibling core as it lands,
    # and to its own sibling, not to all seven host peers: each chunk crosses a
    # chip-to-chip link once, not twice. The same chunks in the same slots.
    draft_chip_gather_shapes: tuple[tuple[int, int], ...] = ((48, 4), (64, 4))
    # The same draft at these shapes: the LM head keeps three weight chunks in flight,
    # the third in the query weight buffer (idle after the last layer), not two. Each
    # chunk is 7168 strided 512-byte rows, and with two buffers a chunk's copy starts
    # only once the chunk before it is multiplied. The same values.
    draft_lm_q_buffer_shapes: tuple[tuple[int, int], ...] = ((48, 4), (64, 4))
    # The same draft at these shapes (eager MLP refill shapes only): the LM head's first
    # chunks start in the last layer as their buffers' last reads finish (the q, gate
    # and up products), streaming under the down projection and its reduction, not
    # after the reduction. The same values.
    draft_early_lm_chunk_shapes: tuple[tuple[int, int], ...] = ((48, 4), (64, 4))
    # The same draft at these shapes (lent projection shapes only): the LM head keeps a
    # fourth weight chunk in flight, in the down buffer (its two lent slots are one
    # chunk's bytes, idle after the last layer's down chunks are read), started before
    # the last down reduction. The same values.
    draft_lm_down_buffer_shapes: tuple[tuple[int, int], ...] = ((48, 4), (64, 4))
    # The same draft at these shapes: each LM head chunk is copied as
    # dspark_dp2.LM_CHUNK_PIECES row pieces on its semaphore, not one copy, so twice the
    # copies are in flight in the same buffers. The same values.
    draft_lm_chunk_piece_shapes: tuple[tuple[int, int], ...] = ((48, 4), (64, 4))
    # The same draft at these shapes (not split reduction shapes): the fc reduction's
    # two hops (each host lane's chunk partial crossing to the other host, then the
    # host gather of the sums) are one: each lane's BF16 partial goes straight to the
    # 15 group peers, and every rank adds each chunk's two host partials as the
    # exchange did. The same sums; each lane sends its partial across hosts eight
    # times, not once.
    draft_one_hop_fc_shapes: tuple[tuple[int, int], ...] = ((2, 8), (4, 4), (8, 4))
    # The same draft at these shapes (not split reduction shapes): the o and down
    # reductions' three hops (the host reduce-scatter, the cross-host exchange of the
    # host sums, the host gather) are two: each rank's BF16 chunk partial goes straight
    # to the chunk's owner lane on both hosts, which sums each host's eight partials in
    # lane order, rounds both sums to BF16 as the exchange's wire does and adds them,
    # then the host gather. The same sums; each rank sends its whole partial across
    # hosts, not one chunk's host sum. o and down receive into their own slots: a far
    # peer's partials of a reduction wait for this rank's of the one before.
    draft_two_hop_reduction_shapes: tuple[tuple[int, int], ...] = (
        (2, 8),
        (4, 4),
        (8, 4),
    )
    # The same draft at these shapes (lent projection, early LM head chunk and LM q
    # buffer shapes only): each MLP weight streams its quarters through two slots, the
    # second lent by the q weight's buffer or the logits buffer, so a layer's first two
    # quarters land while its attention runs and each later quarter's copy starts two
    # products ahead, not one quarter copied after the previous quarter's product. The
    # same values.
    draft_lent_mlp_quarter_shapes: tuple[tuple[int, int], ...] = ((48, 4), (64, 4))
    # The same draft at these shapes: the group rank owning a request's anchor embedding
    # row waits for the row's 15 sends at the end of the kernel, not before it fetches
    # its next owned row (and before its fc and layer weights start streaming): one rank
    # can own many of the requests' anchors. The same values.
    draft_late_anchor_send_shapes: tuple[tuple[int, int], ...] = (
        (2, 8),
        (4, 4),
        (8, 4),
        (16, 4),
        (24, 4),
        (32, 4),
        (48, 4),
        (64, 4),
    )
    # The same draft at these shapes: an anchor row's owner fetches its next owned row's
    # embedding block into a second buffer before it sends the current row, not after.
    # The same values.
    draft_double_embed_fetch_shapes: tuple[tuple[int, int], ...] = ((48, 4), (64, 4))
    # The same draft at these shapes (late anchor send shapes without the double fetch):
    # an anchor row's owner sends it from inside the fc stream, while an fc piece's copy
    # flies, and fetches its next owned row's block once the row is read, not all its
    # rows before the fc stream starts. The owner of the low token ids holds most
    # anchors, and every rank waited for its rows' fetches at the fc reduction. The
    # same values.
    draft_fc_anchor_send_shapes: tuple[tuple[int, int], ...] = (
        (2, 8),
        (4, 4),
        (8, 4),
        (16, 4),
        (24, 4),
        (32, 4),
    )
    # The same draft at these shapes starts its prologue's local copies (the small
    # weights, the verify logits, the first ring slices, the state commit) before its
    # entry barrier, not after it: they land while the barrier waits for the last rank
    # to enter. The same copies.
    draft_copies_before_barrier_shapes: tuple[tuple[int, int], ...] = (
        (2, 8),
        (4, 4),
        (8, 4),
        (16, 4),
        (24, 4),
        (32, 4),
    )
    # The same draft at these shapes holds each layer's whole o and down weights,
    # fetched while the previous layer runs, in 896-column chunk slots lent by buffers
    # idle during the layers (the w2t buffer, which takes the w2t weight only after the
    # last layer, the logits buffer and the fc buffer), not one chunk refilled from HBM
    # between the chunks' matmuls: whole buffers do not fit in VMEM here. The same
    # values.
    draft_lent_projection_shapes: tuple[tuple[int, int], ...] = ((48, 4), (64, 4))
    # The same draft at these shapes sends each verify argmax packet (a row's best
    # value, its id and the runner-up) as field rows with the group's rows on lanes, one
    # int32 tile, not a 128-lane row a verify row of which three lanes are used: 8-16x
    # fewer bytes in the 31-peer exchange. The same values.
    draft_field_row_argmax_shapes: tuple[tuple[int, int], ...] = (
        (8, 4),
        (16, 4),
        (24, 4),
        (32, 4),
        (48, 4),
        (64, 4),
    )
    # The same draft at these shapes compiles without the runtime bounds checks on its
    # DMAs and ref indices, as the decoder stack does unless bounds_checks is set: every
    # DMA start drops a scalar compare-and-halt sequence. The same values.
    draft_unchecked_shapes: tuple[tuple[int, int], ...] = (
        (2, 8),
        (4, 4),
        (8, 4),
        (16, 4),
        (24, 4),
        (32, 4),
        (48, 4),
        (64, 4),
    )
    # Of those, the shapes whose draft also drops Mosaic's semaphore checks at kernel
    # exit (a serial read, compare and halt for each of ~440-560 semaphores). The same
    # values. The stack's list is decode_megakernel.SEMAPHORE_UNCHECKED_SHAPES.
    draft_semaphore_unchecked_shapes: tuple[tuple[int, int], ...] = (
        (2, 8),
        (4, 4),
        (8, 4),
        (16, 4),
        (24, 4),
        (32, 4),
    )
    # The same draft at these shapes: the op's control updates after the kernel (emitted
    # tokens, slot banks, reset flags) run as one scalar kernel, not ~30 small XLA ops
    # of about a microsecond each (dspark_dp2.make_control_update). The same values.
    draft_control_kernel_shapes: tuple[tuple[int, int], ...] = (
        (2, 8),
        (4, 4),
        (8, 4),
        (16, 4),
        (24, 4),
        (32, 4),
        (48, 4),
        (64, 4),
    )
    # The same draft at these shapes (with the control kernel and stacked vectors): the
    # control kernel also builds the next step's verify operand and packet from the
    # updated control, the call's draft vectors and the verify's modes, and the next
    # step takes them while its plan, modes and vectors stay the same: no enter op, one
    # device program fewer a step (KimiDecoder._enter_states). The same values.
    draft_chained_enter_shapes: tuple[tuple[int, int], ...] = (
        (2, 8),
        (4, 4),
        (8, 4),
        (16, 4),
        (24, 4),
        (32, 4),
        (48, 4),
        (64, 4),
    )
    # The same draft at these shapes (with the control kernel): the op takes the runner
    # rows' index (KimiDecoder._row_index_of) and returns the step's tokens in those
    # rows, the gather KimiDecoder._row_take runs as its own op: one device program
    # fewer a step. The same values.
    draft_row_take_shapes: tuple[tuple[int, int], ...] = (
        (2, 8),
        (4, 4),
        (8, 4),
        (16, 4),
        (24, 4),
        (32, 4),
        (48, 4),
        (64, 4),
    )
    # The greedy DP2 draft after a chained verify (kda_post_state_chain_shapes) at
    # these shapes runs in the verify's op, after the verify: one device program for
    # both, without the launch gap between them (DsparkDraft.follows_verify). The
    # same kernels and ops on the same values.
    verify_draft_one_program_shapes: tuple[tuple[int, int], ...] = (
        (2, 8),
        (4, 4),
        (8, 4),
        (16, 4),
        (24, 4),
        (32, 4),
    )
    # The same draft at these shapes takes the verify logits as rows, not padded to 8
    # rows a request and sliced back in the kernel's shard: at 4 rows a request that
    # round trip is four relayouts of every logit (the TP32 shard of each row's
    # vocabulary, 20 KiB a row). The same values.
    draft_row_logits_shapes: tuple[tuple[int, int], ...] = (
        (2, 8),
        (4, 4),
        (8, 4),
        (16, 4),
        (24, 4),
        (32, 4),
        (48, 4),
        (64, 4),
    )
    # The same draft after a batched verify at these shapes, greedy: the draft kernel
    # copies the accepted rows' recurrent KDA states into their slots as its DMAs find
    # time (staged in its w2t buffer before the Markov sampling needs it), not a commit
    # kernel between the verify and the draft; the verify commits the convolution
    # states. The same bytes. Not at (2, 8)/(4, 4): their commit is too short to
    # pay for the w2t load moving under the LM head. These and
    # kda_post_state_chain_shapes are the deferred-states verifies; where both list a
    # shape, the chain replaces the draft's copy and the verify's convolution commit.
    draft_state_commit_shapes: tuple[tuple[int, int], ...] = (
        (8, 4),
        (16, 4),
        (24, 4),
        (32, 4),
    )
    # A verify at these shapes defers its KDA states and leaves
    # its accepted rows' recurrent and convolution KDA states in the post-state
    # buffers, committed by neither the draft nor the verify: the next verify of the
    # same shape and rows reads each request's input states from the row acceptance
    # selected, where the last verify wrote them, and the banks take them only when
    # another op needs them (DecodeOps.settle_states). The same bytes, without the
    # copies into the slots.
    kda_post_state_chain_shapes: tuple[tuple[int, int], ...] = (
        (2, 8),
        (4, 4),
        (8, 4),
        (16, 4),
        (24, 4),
        (32, 4),
    )
    # The same draft at these shapes computes the Markov slot-0 bias ([requests / 2,
    # 10240] FP32) in the Markov sampling, as the state commit and the lent projections
    # do, not after layer 0's o projection, live through the layers and the LM head:
    # without the state commit, the (32, 4) draft holding it needs 64.49M of 63.94M
    # VMEM. The same dot of the same operands.
    draft_late_slot0_bias_shapes: tuple[tuple[int, int], ...] = ((32, 4),)
    # The same draft at these shapes issues each MLP gate/up quarter copy, each fc
    # piece copy and each LM head chunk copy as dspark_dp2.COPY_PARTS row-range DMAs on
    # its semaphore, waited together, not one DMA: these stream while their matmuls
    # wait, with only one or two copies in flight, too few to keep HBM busy. The same
    # bytes.
    draft_split_copy_shapes: tuple[tuple[int, int], ...] = (
        (2, 8),
        (4, 4),
        (8, 4),
        (16, 4),
        (24, 4),
        (32, 4),
    )
    # The same draft at these shapes starts layer 0's first MLP quarters and the Markov
    # w2t once the fc stream's pieces are read, not with them: the fc reduction, first
    # on the critical path, waits for the last piece, and these copies are needed only
    # after it. The same copies, later.
    draft_fc_first_shapes: tuple[tuple[int, int], ...] = (
        (2, 8),
        (4, 4),
        (8, 4),
        (16, 4),
        (24, 4),
        (32, 4),
    )
    # The same draft at these shapes (whole projection shapes) streams each MLP
    # gate/up weight's quarters through dspark_dp2.MLP_RING_SLOTS slots, the slots
    # past the first lent by the fc buffer, idle during the layers: the next layer's
    # first quarters load under the reductions between two MLPs, not inside the MLP
    # while its matmuls wait. The same values. Not at (24, 4)/(32, 4): their single
    # fc buffer would grow by ~4 MiB, past their VMEM.
    draft_mlp_ring_shapes: tuple[tuple[int, int], ...] = (
        (2, 8),
        (4, 4),
        (8, 4),
        (16, 4),
    )
    # The same draft at these shapes streams them through dspark_dp2.MLP_DEEP_RING_SLOTS
    # slots: three of a layer's four quarters load under the reductions before its MLP.
    # The same values. The fc buffer grows by two quarter slots (7 MiB), which only the
    # 16-row drafts have room for.
    draft_mlp_deep_ring_shapes: tuple[tuple[int, int], ...] = ((2, 8), (4, 4))
    # The same draft at these shapes (whole projection shapes) loads each layer's first
    # gate and up quarters into the q and o buffers once the layer's q and o matmuls
    # are done, under its attention and o reduction, and the next layer's q and o
    # weights after the MLP: a second slot of each MLP weight for the shapes with no
    # VMEM for one (draft_mlp_ring_shapes). The same values.
    draft_mlp_lead_shapes: tuple[tuple[int, int], ...] = ((24, 4), (32, 4))
    # The same draft at these shapes (whole projection shapes) streams its LM head
    # chunks through a slot in every buffer the last layer is done with (q, o, the MLP
    # quarter slots, down as four chunks), not two: each slot's first chunk loads under
    # the last layer's reductions, as it frees the slot, and the head keeps that many
    # chunks in flight. The same dots of the same chunks.
    draft_lm_ring_shapes: tuple[tuple[int, int], ...] = (
        (2, 8),
        (4, 4),
        (8, 4),
        (16, 4),
        (24, 4),
        (32, 4),
    )
    # The same draft at these shapes starts layer 0's q, kv and o copies and its first
    # fc piece's copy once the verify logits have landed, so they load under the
    # acceptance's 31-peer exchange, while HBM idles, not beside the fc stream. The
    # same copies, earlier.
    draft_early_weight_shapes: tuple[tuple[int, int], ...] = (
        (2, 8),
        (4, 4),
        (8, 4),
        (16, 4),
        (24, 4),
        (32, 4),
    )
    # The same draft at these shapes waits each MLP quarter's gate and up copies
    # together, then runs both 256-column dots: a DMA wait ends the scheduling region,
    # and a 256-column dot alone pushes its weights through one of the two MXUs (post-RA
    # LLO at (2, 8): 8 x ~2010 bundles a layer, one MXU each). The same dots.
    draft_paired_mlp_dot_shapes: tuple[tuple[int, int], ...] = (
        (2, 8),
        (4, 4),
        (8, 4),
        (16, 4),
        (24, 4),
        (32, 4),
    )
    # The same draft at these shapes waits dspark_dp2.LM_DOT_GROUP LM head chunks before
    # their dots, for the same reason: each 256-column chunk dot alone after its wait
    # uses one MXU (post-RA LLO at (2, 8): 40 x ~2010 bundles). The same dots.
    draft_grouped_lm_dot_shapes: tuple[tuple[int, int], ...] = (
        (2, 8),
        (4, 4),
        (8, 4),
        (16, 4),
        (24, 4),
        (32, 4),
    )
    # The same draft at these shapes splits its LM head across the DP pair: rank r and
    # its twin r ^ 16 hold the same 10240 vocabulary rows, so each streams half of them
    # (its group's TP32 shard) for both groups' rows, the twin's normed rows arriving
    # once, and returns the twin its rows' logits of that half. Half the head's weight
    # bytes and MXU weight pushes a rank, for one row and logit exchange over the pair,
    # whose bytes grow with the rows: hence the small shapes. Every logit is the same
    # full-K dot of the same row and column.
    draft_pair_lm_split_shapes: tuple[tuple[int, int], ...] = ((2, 8), (4, 4), (8, 4))
    # The same draft at these shapes (whole projection shapes) runs all eight chunk dots
    # of an o or down projection, staging each partial, before it starts the chunks'
    # reduction sends: a DMA start ends the scheduling region, so each chunk dot drained
    # alone (post-RA LLO at (2, 8): ~230 idle bundles after each of the 16 a layer). The
    # same dots and partials; the last chunk's sends leave earlier.
    draft_projection_dots_first_shapes: tuple[tuple[int, int], ...] = (
        (2, 8),
        (4, 4),
        (8, 4),
        (16, 4),
        (24, 4),
        (32, 4),
    )
    # The same draft at these shapes: a step whose requests hold the last draft call's
    # rings in the same rows passes its stacked rings, positions and vectors to the
    # next call (the vectors to the verify operand too, DsparkDraft.batch_vectors) as
    # they are, not split per request and stacked again (DsparkDraft._step_dp2).
    # The same values.
    draft_stacked_ring_shapes: tuple[tuple[int, int], ...] = (
        (2, 8),
        (4, 4),
        (8, 4),
        (16, 4),
        (24, 4),
        (32, 4),
        (48, 4),
        (64, 4),
    )
    # The MLA DSpark draft's DCP attention over an FP8 cache: "fp8" quantizes
    # the queries per head row and the probabilities as the target's verify
    # does; "bf16" keeps both BF16 against the FP8 pages (converted exactly).
    draft_attention_operands: str = "fp8"
    # The prefill's routed experts: 16 is EP16/TP2 (56 experts a rank, its
    # own regrouped copy); 8 is EP8/TP4 (112 experts a rank), the decoder's
    # tensors, as the aggregate engine's prefill runs them.
    prefill_expert_parallel: int = 16
    # The stage prefill's routed experts through the v2 prefill MoE (explicit-MXU GU and
    # down passes, the in-kernel ring reduce-scatter; ``kernels/prefill_moe/v2``)
    # instead of ``fused.routed_experts_ring``. Experimental. The expert weights are
    # loaded in the v2 layout (GU gate/up chunks interleaved; with
    # ``prefill_moe_v2_preexpand_scales`` the block scales pre-expanded to u32: +4x the scale bytes, about +0.35 GB a MoE layer a core),
    # which the fused path and the reference path cannot read: windows above 8192
    # tokens (the SparseCore path) and the slice program are not supported with it.
    prefill_moe_v2: bool = False
    # With ``prefill_moe_v2``: load the block scales as the checkpoint's u8 exponents,
    # expanded in the kernel (False, the default), or pre-expanded to u32 words (True: 4x the
    # scale bytes, about +8 GiB a stage, and about 4-10% faster layers).
    prefill_moe_v2_preexpand_scales: bool = False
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
        (48, 45568),
        (64, 22528),
        (128, 11264),
        (48, 65536, 4),
        (64, 57344, 4),
        (96, 31744, 4),
        (128, 11264, 4),
    )
    # Kimi-K3.1's select at 16 rows and more: virtual rows in descending
    # order of their sequences' positions (one permutation a step), so each
    # 8-row block's passes run to bounds of similar rows.
    dsa_select_sort: bool = True
    # Kimi-K3.1's select at eight rows: each round's digit counts go out as
    # 16-bit halves of int32 lanes (half the bytes) in a flat exchange, the
    # receiver unpacking every member's packet before the sum; while a row's
    # local tokens (and so every count) stay below 2^16, else int32 counts in
    # the host exchange. Also the 16-rank window form's counts (dsa_select_window_rows):
    # the window round's bins two to a lane, under the same bound.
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
    # and more, plain decode and verifies, and at the DCP32 verifies of
    # mla_dcp.SEEDED_SELECT_SHAPES (0: off): a first round over the 64-bin
    # window of the scores' exponents, the keys in each row's bin compacted,
    # then 4-bit digits over the candidates (dsa_select module docstring); one
    # pass or halves.
    dsa_select_window_rows: int = 16
    # Candidate planes a row keeps per lane in that form (a lane with more
    # counts every plane): two passes' select state over half of the index
    # weights holds 8 at B96 and B128 with 1M-token tables.
    dsa_select_window_slots: int = 8
    # That form at this many rows and more (0: none) counts 6-bit digits over
    # the candidates instead of 4-bit: the window round's 64 counts a row, so
    # the same packets, and fewer rounds.
    dsa_select_window_wide_rows: int = 16
    # Attention DP2 at these shapes (requests, rows per sequence) below
    # dsa_select_window_rows: that form, with 6-bit digits while
    # dsa_select_window_wide_rows is set, as at 16 rows. The same selection.
    dsa_select_window_shapes: tuple[tuple[int, int], ...] = ((2, 8), (4, 4))
    # Kimi-K3.1's select marking bit words (attention DP's two passes): key
    # planes and word tiles a loop trip (1: rolled), so the tiles' summaries
    # overlap.
    dsa_select_words_unroll: int = 4
    # That form's in-bin keys a member sends a row (0: off), with the counts of the
    # first round whose bin has at most 16 bits unresolved: when no member holds
    # more in a row's bin, every member finds the row's threshold from them and
    # the later digit rounds have nothing left to resolve. The same selection.
    dsa_select_window_gather: int = 0
    # Attention DP2's plain and verify steps and the DCP32 verifies of
    # mla_dcp.SEEDED_SELECT_SHAPES:
    # that form's first round around each row's threshold key from the step
    # before (dsa_select.SelectForm.seeded, kept in the index cache's null block,
    # dsa_cache.select_seeds); when every row's threshold lands in a fine bin, the
    # gathered keys go a round earlier. Needs dsa_select_window_gather. The same
    # selection.
    dsa_select_seeds: bool = False
    # Kimi-K3.1's window-form select at these attention DP2 shapes (requests, rows
    # per sequence): the marking bounds each row by its local tokens before the new
    # token's (its owner marks one token fewer) instead of clearing the new token's
    # bit after in a scalar loop over the rows. The same selection.
    dsa_select_mark_bound_shapes: tuple[tuple[int, int], ...] = (
        (32, 1),
        (48, 1),
        (64, 1),
        (80, 1),
        (96, 1),
        (128, 1),
        (2, 8),
        (4, 4),
        (8, 4),
        (16, 4),
        (24, 4),
        (32, 4),
        (48, 4),
        (64, 4),
        (4, 8),
    )
    # Kimi-K3.1's window-form select at these attention DP2 shapes (requests, rows
    # per sequence), whose DP group rows select in passes (dsa_decode.select_rows): a
    # pass's rounds continue the exchange parity the pass before it ended on, so each
    # pass stops after any round, not only after an even number. The same selection.
    dsa_select_carry_parity_shapes: tuple[tuple[int, int], ...] = ((64, 4),)
    # Kimi-K3.1's seeded window-form select at these attention DP2 shapes (requests,
    # rows per sequence), in one pass with 16-bit counts: the first round's counts and
    # the gathered keys after it leave in runs of whole packet tiles
    # (dsa_select.SelectForm.tile_parts), so a later run counts and decides while an
    # earlier run's packets cross the group. The same selection.
    dsa_select_tile_parts_shapes: tuple[tuple[int, int], ...] = ((48, 4), (64, 4))
    # Kimi-K3.1's window-form select with gathered keys at these attention DP2 shapes
    # (requests, rows per sequence): the gathered keys' packet build takes every
    # candidate plane's lane prefix of a loop trip's blocks in one dot, not one dot a
    # plane (dsa_select.SelectForm.gather_prefix). 0/1 counts, exact: the same
    # selection.
    dsa_select_gather_prefix_shapes: tuple[tuple[int, int], ...] = ((48, 4), (64, 4))
    # Kimi-K3.1's select at these attention DP2 shapes (requests, rows per sequence), in
    # one pass of one virtual row a row: each row's bound, early flags and the blocks'
    # plane bounds come from a persistent SMEM table the step's first MLA layer builds
    # from the positions (dsa_select.bounds_table), not from a vector pass and
    # plane-bound reductions in every layer. The same integers: the same selection.
    dsa_select_bounds_table_shapes: tuple[tuple[int, int], ...] = ((48, 4), (64, 4))
    # Kimi-K3.1's gathered sparse fold (kernels/dsa_gather.py): a sparse row of at
    # least dsa_gather_min_pages local pages whose selection lists at most
    # dsa_gather_capacity sublane rows folds only those rows; other rows fold
    # their pages masked. Attention DP plain decode of four group rows and up,
    # FP8. Another fold partition: not bit-identical to the masked fold.
    dsa_gather: bool = True
    dsa_gather_min_pages: int = 8
    dsa_gather_capacity: int = 256
    # Also verify sequences (four rows, cached FP8 verify), under attention DP and
    # at DCP32's B4x4-B16x4 verifies: one list a sequence, the union of its rows'
    # selections, of at most dsa_gather_verify_capacity rows.
    dsa_gather_verify: bool = True
    dsa_gather_verify_capacity: int = 512
    # The gathered fold under attention DP2 at these shapes (requests, rows per
    # sequence, unroll): a step's listed-row DMAs issued `unroll` a loop
    # iteration, each row looking its page up afresh. The same DMAs.
    dsa_gather_issue_unroll_shapes: tuple[tuple[int, int, int], ...] = (
        (32, 1, PLAIN_GATHER_ISSUE_UNROLL),
        (48, 1, PLAIN_GATHER_ISSUE_UNROLL),
        (64, 1, PLAIN_GATHER_ISSUE_UNROLL),
        (80, 1, PLAIN_GATHER_ISSUE_UNROLL),
        (96, 1, PLAIN_GATHER_ISSUE_UNROLL),
        (128, 1, PLAIN_GATHER_ISSUE_UNROLL),
        (8, 4, VERIFY_GATHER_ISSUE_UNROLL),
        (16, 4, VERIFY_GATHER_ISSUE_UNROLL),
        (4, 4, VERIFY_GATHER_ISSUE_UNROLL),
        (24, 4, VERIFY_GATHER_ISSUE_UNROLL),
        (32, 4, VERIFY_GATHER_ISSUE_UNROLL),
        (48, 4, VERIFY_GATHER_ISSUE_UNROLL),
        (64, 4, VERIFY_GATHER_ISSUE_UNROLL),
    )
    # At these shapes (requests, rows per sequence) of the above, a resolved step's rows
    # past its last whole group of `unroll` issue as one more such group, each row under
    # its own guard, rather than in a loop of one row a trip. The same DMAs.
    dsa_gather_guarded_tail_shapes: tuple[tuple[int, int], ...] = ((64, 1),)
    # Attention DP2 at these shapes (requests, rows per sequence): a DCP chunk whose rows
    # each fold a gathered list of one or two virtual pages folds each as one 1024-token
    # part (staged B48-B96) or step (plain B32, B128) and issues the next row's QK
    # before this row's softmax and P V, instead of a row-by-row tail of one or two
    # pages (plain B128: instead of whole steps cleaned in place). The same values.
    dcp_short_tail_shapes: tuple[tuple[int, int], ...] = (
        (32, 1),
        (48, 1),
        (64, 1),
        (80, 1),
        (96, 1),
        (128, 1),
    )
    # At these shapes (requests, rows per sequence; staged dcp_short_tail_shapes from masked
    # operands), a chunk of short rows keeps two rows a page buffer, one in each 1024-token
    # part, so its rows' DMAs start twice as many rows ahead. The same DMAs and values.
    dcp_short_tail_ring_shapes: tuple[tuple[int, int], ...] = (
        (48, 1),
        (64, 1),
        (80, 1),
        (96, 1),
    )
    # At these shapes (requests, rows per sequence; resolved lists built by pages, whose
    # words past a list's end are zero), a gathered step's last DMA issue trip takes its
    # whole unroll: the words past the list copy pool row 0 into slot rows the step
    # waits for and zeroes, instead of a one-row-a-trip remainder loop. Not with the
    # guarded tail above. The same values.
    dsa_gather_padded_issue_shapes: tuple[tuple[int, int], ...] = (
        (32, 1),
        (48, 1),
        (80, 1),
        (96, 1),
        (128, 1),
        (32, 4),
        (8, 4),
        (16, 4),
        (24, 4),
        (4, 4),
        (48, 4),
        (64, 4),
    )
    # At these shapes (requests, rows per sequence), native page buffers' gathered
    # steps wait once per set bit of their row count, on untiled pool slices of
    # those rows' bytes, not once a row. The same waits.
    dsa_gather_wait_bytes_shapes: tuple[tuple[int, int], ...] = (
        (32, 1),
        (48, 1),
        (64, 1),
        (80, 1),
        (96, 1),
        (128, 1),
        (4, 4),
        (8, 4),
        (16, 4),
        (24, 4),
        (32, 4),
        (48, 4),
        (64, 4),
    )
    # At these shapes, gather list words name pool rows (block << 7 | sublane row),
    # resolved from the block table when the lists are compacted, so a listed
    # row's DMA needs no table read (an unrolled group reads its words and slot
    # rows at static offsets). The same DMAs.
    dsa_gather_resolved_shapes: tuple[tuple[int, int], ...] = (
        (32, 1),
        (48, 1),
        (64, 1),
        (80, 1),
        (96, 1),
        (128, 1),
        (8, 4),
        (16, 4),
        (24, 4),
        (4, 4),
        (32, 4),
        (48, 4),
        (64, 4),
    )
    # At these shapes (requests, rows per sequence; resolved lists), the SMEM copy of
    # the lists that a gathered step's DMA issue reads holds each word's pool row alone
    # (no token bits), slot after slot: a listed row's DMA masks nothing off its word,
    # and a trip's words sit at one flat offset. The same DMAs.
    dsa_gather_flat_rows_shapes: tuple[tuple[int, int], ...] = (
        (32, 1),
        (48, 1),
        (64, 1),
        (80, 1),
        (96, 1),
        (128, 1),
        (32, 4),
        (48, 4),
        (64, 4),
        (16, 4),
        (24, 4),
        (8, 4),
        (4, 4),
    )
    # At these attention DP2 verify shapes (requests, rows per sequence; resolved lists
    # built by pages), the gather lists' row counts are taken from the selection's mask
    # words right after the select, so the attention plans its steps then, and each
    # group of lists is built inside the DCP chunk loop just before its first step is
    # issued, where it runs while earlier chunks' partials cross the group. The same
    # lists and steps.
    dsa_gather_deferred_shapes: tuple[tuple[int, int], ...] = (
        (8, 4),
        (16, 4),
        (24, 4),
        (32, 4),
        (48, 4),
        (64, 4),
    )
    # Of dsa_gather_deferred_shapes, those whose chunk 0 lists and first steps start
    # before the DCP chunk loop rather than in its first trip, so the loop body fits one
    # instruction overlay. Not B32x4: its loop body stays past one overlay either way,
    # and it read slower with the hoist. The same lists and steps.
    dcp_first_lists_before_loop_shapes: tuple[tuple[int, int], ...] = (
        (48, 4),
        (64, 4),
    )
    # Of dcp_first_lists_before_loop_shapes, those whose chunk loop leaves each group
    # of lists' SMEM copy in flight from the list build until just before the chunk's
    # attention (which prefetches the next chunk's first steps, the copy's first
    # reader), under the combine wait, merge and query gather between (chunk 0's
    # lists built in the loop would be read by its first steps before that wait).
    # The same lists.
    dsa_gather_late_copy_wait_shapes: tuple[tuple[int, int], ...] = (
        (48, 4),
        (64, 4),
    )
    # At these shapes, a staged row's partial last step takes one of two branches by
    # whether the row folds its list: a listed row's tail computes its list's token
    # mask beside its QK and no page mask. The same values.
    dsa_gather_listed_tail_shapes: tuple[tuple[int, int], ...] = (
        (48, 1),
        (64, 1),
        (80, 1),
        (96, 1),
    )
    # At these shapes, a staged row's partial last gathered step zeroes its unlisted
    # rows only in the virtual pages it folds. The same values.
    dsa_gather_folded_clean_shapes: tuple[tuple[int, int], ...] = (
        (48, 1),
        (64, 1),
        (80, 1),
        (96, 1),
    )
    # At these shapes (requests, rows per sequence), a staged chunk of short listed rows
    # (dcp_short_tail_shapes), an unstaged one (plain B32, B128), a listed row's one
    # step, partial or whole (plain B32), and a cached verify's listed steps (B32 x 4,
    # B48 x 4, B64 x 4) are not cleaned in place: the QK and P V operands take each
    # step's bytes masked as they load, so the fold needs no stores, loop or stale-row
    # branches before it. The same values.
    dsa_gather_masked_operand_shapes: tuple[tuple[int, int], ...] = (
        (32, 1),
        (48, 1),
        (64, 1),
        (80, 1),
        (96, 1),
        (128, 1),
        (4, 4),
        (8, 4),
        (16, 4),
        (24, 4),
        (32, 4),
        (48, 4),
        (64, 4),
    )
    # At these shapes (requests, rows per sequence), a cached verify's gathered step
    # reads each virtual page's list words of its sequence's four rows as one tile and
    # spreads every row's and page's token bits to lanes with lane gathers, instead of a
    # tile read and an MXU spread a row and page. The same masks. A sequence's rows must
    # fill the tile with their step's pages: (24, 4) needs dcp_two_page_verify_shapes.
    dsa_gather_verify_lane_spread_shapes: tuple[tuple[int, int], ...] = (
        (4, 4),
        (8, 4),
        (16, 4),
        (32, 4),
        (48, 4),
        (64, 4),
        (24, 4),
    )
    # Attention DP2 at these shapes (requests, rows per sequence): the chunked query
    # all-gather crosses to each other chip once and the chip's other rank forwards it
    # (DcpAttention.query_relay). The same values.
    dcp_query_relay_shapes: tuple[tuple[int, int], ...] = (
        (8, 4),
        (16, 4),
        (24, 4),
        (32, 4),
        (48, 4),
        (64, 4),
        (48, 1),
        (64, 1),
        (80, 1),
        (96, 1),
        (128, 1),
        (4, 8),
    )
    # Attention DP2 at these shapes (requests, rows per sequence): the combine's packet
    # by columns (DcpAttention.combine_columns), the 512 latent lanes and one row of
    # log-sum-exps instead of 640 lanes a row; the B2x8 and B4x4 verifies' unchunked
    # 8-row calls as the DCP32 B1x8 and B2x4 verifies send them. The same values.
    dcp_combine_columns_shapes: tuple[tuple[int, int], ...] = (
        (2, 8),
        (4, 4),
        (8, 4),
        (16, 4),
        (24, 4),
        (32, 4),
        (48, 4),
        (64, 4),
        (32, 1),
        (48, 1),
        (64, 1),
        (80, 1),
        (96, 1),
        (128, 1),
        (4, 8),
    )
    # Attention DP2 verifies at these shapes (requests, rows per sequence; unchunked
    # calls of two sequences with column packets): the local attention and the combine
    # run in two halves, a sequence each, so the first half's partials cross the group
    # while the second half attends, as at the DCP32 B2x4 verify. The same values.
    dcp_verify_halves_shapes: tuple[tuple[int, int], ...] = ((4, 4),)
    # Attention DP2 verifies at these shapes (requests, rows per sequence; unchunked
    # calls of one sequence of eight with column packets): rows 0-3 attend every page
    # step and their partials leave while rows 4-7 attend the steps again, two steps a
    # loop trip, as at the DCP32 B1x8 verify. Each row folds the same steps in order:
    # the same values.
    dcp_verify_rows_split_shapes: tuple[tuple[int, int], ...] = ((2, 8),)
    # Of dcp_verify_rows_split_shapes, these: each row half's partials carry their own
    # log-sum-exp row and semaphores, so rows 0-3 merge while rows 4-7's partials are
    # still crossing the group. Each row merges the same values: the same outputs.
    dcp_rows_split_merge_halves_shapes: tuple[tuple[int, int], ...] = ((2, 8),)
    # Of dcp_verify_halves_shapes, these: each half's partials carry their own
    # log-sum-exp row and semaphores, as dcp_rows_split_merge_halves_shapes' do, so the
    # first sequence merges while the second's partials are still crossing the group.
    # Each row merges the same values: the same outputs.
    dcp_halves_merge_halves_shapes: tuple[tuple[int, int], ...] = ((4, 4),)
    # Attention DP2 verifies of 4-row sequences at these shapes (requests, rows per
    # sequence): a page step's QK runs in two 2-row groups, both issued before either
    # group's fold, as at the DCP32 B2x4 verify, so the second QK's matrix work overlaps
    # the first group's softmax and P V. Each row's QK and fold are unchanged: the same
    # values.
    dcp_verify_scores_first_shapes: tuple[tuple[int, int], ...] = ((4, 4),)
    # Attention DP2 verifies at these shapes (requests, rows per sequence): the merge
    # of a chunk's peer partials folds VERIFY_DCP_MERGE_UNROLL peers a loop trip, in
    # the same order.
    dcp_merge_unroll_verify_shapes: tuple[tuple[int, int], ...] = (
        (8, 4),
        (16, 4),
        (24, 4),
    )
    # Attention DP2 at these shapes (requests, rows per sequence): a chunked call waits
    # for its last chunk's partials to leave after its last merges, which then run while
    # they cross. The same values.
    dcp_send_wait_last_shapes: tuple[tuple[int, int], ...] = (
        (32, 1),
        (80, 1),
        (96, 1),
        (128, 1),
        (32, 4),
        (48, 4),
        (64, 4),
        (4, 8),
        (24, 4),
        (8, 4),
    )
    # Attention DP2 at these shapes (requests, rows per sequence): a chunked call merges
    # in its chunk loop only the chunks whose ring slots a later query of the call
    # reuses; the last ring-slots chunks merge after the loop, under the last chunk's
    # partials' transport (not at dcp_queries_ahead_shapes, which merge in the loop).
    # The same values.
    dcp_tail_merge_shapes: tuple[tuple[int, int], ...] = (
        (48, 1),
        (64, 1),
        (80, 1),
        (96, 1),
        (128, 1),
        (8, 4),
        (16, 4),
        (24, 4),
        (4, 8),
    )
    # Attention DP2 at these shapes (requests, rows per sequence; FP8 query packets, not
    # dcp_query_wire_shapes): a chunked call's query ring holds one slot a chunk and
    # every chunk's query packets leave before the score, so the chunk loop's transport
    # carries only the partials and the relay's forwards. The partials take
    # mla_dcp.QUERIES_AHEAD_COMBINE_SLOTS ring slots, each chunk merged half that many
    # chunks later in the loop (not dcp_tail_merge_shapes' schedule). The same values.
    dcp_queries_ahead_shapes: tuple[tuple[int, int], ...] = ((8, 4), (16, 4), (24, 4))
    # Kimi-K3.1 attention DP2 verifies at these shapes (requests, rows per sequence;
    # chunked calls without dcp_query_wire_shapes, whose DCP buffers are all scoped):
    # the partials' send and receive buffers live in the MLA layer's scope, sharing VMEM
    # with the KDA layers' scope, not in persistent VMEM. A peer sends a chunk's
    # partials only once this rank's query packets of it, sent in the scope, have
    # landed, and this rank leaves the scope only after every peer's partials have
    # merged and its own have left. The same values.
    dcp_scoped_partials_shapes: tuple[tuple[int, int], ...] = ((16, 4), (24, 4))
    # Attention DP2 verifies at these shapes (requests, rows per sequence), whose
    # chunked DCP call would take 8-row chunks (mla_dcp.chunk_layout): 4-row chunks, a
    # sequence each, as the B24x4 and B32x4 verifies run, so a chunk's partials are half
    # the bytes and less of the combine is left after the last chunk attends. Each row
    # folds the same page steps and merges the same peers in order: the same values.
    dcp_four_row_chunk_shapes: tuple[tuple[int, int], ...] = ((8, 4), (16, 4))
    # Kimi-K3.1 attention DP2 at these shapes (requests, rows per sequence), whose FP8
    # query packets relay: a chunked call sends every chunk's query packets before the
    # indexer scores, into per-chunk slots of an HBM wire, so the query all-gather
    # crosses the group under the score and select instead of sharing the chunk loop's
    # links with the combine. Its loop merges every chunk but the last half of its ring
    # slots (not dcp_tail_merge_shapes). The same values.
    dcp_query_wire_shapes: tuple[tuple[int, int], ...] = (
        (32, 4),
        (48, 4),
        (64, 4),
    )
    # Of dcp_query_wire_shapes, these: the partials take
    # mla_dcp.QUERIES_AHEAD_COMBINE_SLOTS ring slots, not four, each chunk merged half
    # that many chunks later in the loop, as at dcp_queries_ahead_shapes. The same
    # values.
    dcp_query_wire_deep_ring_shapes: tuple[tuple[int, int], ...] = (
        (32, 4),
        (48, 4),
        (64, 4),
    )
    # Attention DP2 verifies at these shapes (requests, rows per sequence): a chunked
    # call holds each row's new-token latent once ([chunks, 8, 640] f32, as the B16x4
    # and B32x4 verifies do), not once a head slot, and broadcasts it to the head slots
    # when a chunk merges. Frees 1.25 MiB of the MLA scope at 256x4. The same values.
    dcp_compact_new_rows_shapes: tuple[tuple[int, int], ...] = ((64, 4),)
    # Of dcp_query_wire_shapes, these: the chunk loop starts staging chunk c + 1's
    # packets from the wire into the query slot as soon as chunk c's queries are built
    # from it, so the copy crosses under chunk c's attention, not only under the next
    # merge. The same values.
    dcp_query_wire_early_stage_shapes: tuple[tuple[int, int], ...] = (
        (32, 4),
        (48, 4),
        (64, 4),
    )
    # Plain attention DP2 at these shapes (requests, 1): the chunked combine's last
    # chunk sends its partials in two blocks, the first (the whole BF16 tiles of packet
    # rows that leave some rows behind) as soon as the rows that fill it have attended,
    # so it crosses the group while the chunk's last rows attend; column packets hold
    # every chunk's columns block by block. The same values. Row packets only: B48-B96's
    # column packets measured ~2% slower split.
    dcp_split_last_send_shapes: tuple[tuple[int, int], ...] = ((32, 1),)
    # Attention DP2 at these shapes (requests, rows per sequence): a chunked call sends
    # each chunk's partials to its peers in descending offset, peer ``member ^ offset``
    # (the farthest first, every member to a different peer at each offset), not every
    # member to peer 0, then 1, ...; an unchunked call's column packets (the B2x8 and
    # B4x4 verifies) go in descending offset, not ascending. The same packets.
    dcp_combine_far_first_shapes: tuple[tuple[int, int], ...] = (
        (32, 4),
        (48, 4),
        (64, 4),
        (4, 8),
        (16, 4),
        (24, 4),
        (96, 1),
        (128, 1),
        (8, 4),
        (2, 8),
        (4, 4),
    )
    # Attention DP2 at these shapes (requests, rows per sequence): a chunked call packs
    # its partials into two send buffers in turn, so a chunk packs and sends while the
    # chunk before it still leaves the other one, waiting only for the sends of two
    # chunks back. The same packets. Not plain B128 (VMEM at serving table pages).
    dcp_double_send_shapes: tuple[tuple[int, int], ...] = (
        (32, 4),
        (48, 4),
        (64, 4),
        (4, 8),
        (16, 4),
        (24, 4),
        (96, 1),
        (8, 4),
    )
    # Attention DP2 at these shapes (requests, rows per sequence): a chunked call runs
    # the caller's independent work (DcpAttention.attend's ``between``: the output
    # gates) once its last chunk's partials have left, while they cross the group,
    # instead of before the score, where nothing waits on the query all-gather until the
    # select is done; a call merged by halves (dcp_rows_split_merge_halves_shapes,
    # dcp_halves_merge_halves_shapes) once rows 4-7's partials have left. The same
    # values.
    dcp_between_under_last_combine_shapes: tuple[tuple[int, int], ...] = (
        (32, 1),
        (96, 1),
        (128, 1),
        (32, 4),
        (48, 4),
        (64, 4),
        (4, 8),
        (16, 4),
        (24, 4),
        (2, 8),
        (4, 4),
        (8, 4),
    )
    # Kimi-K3.1 attention DP2 at these shapes (requests, rows per sequence): the MLA
    # layer's value up-projection and output gate of the rows the chunk loop merged run
    # in groups of mla_dcp.FINISH_GROUP_ROWS rows while the last chunks' partials cross
    # the group (DcpAttention.attend's ``finish``), only the last chunks' groups after
    # their merges; where every chunk merges after the loop, each chunk's rows as it
    # merges, while the later chunks' partials cross (a batch short of a group: the
    # loop-merged chunks' rows before the tail, the others' likewise). At
    # dcp_rows_split_merge_halves_shapes and dcp_halves_merge_halves_shapes, rows 0-3's
    # run while rows 4-7's partials cross. The same dots a row.
    dcp_finish_under_tail_shapes: tuple[tuple[int, int], ...] = (
        (32, 4),
        (48, 4),
        (64, 4),
        (2, 8),
        (4, 4),
        (8, 4),
    )
    # Kimi-K3.1 attention DP2 verifies at these shapes (requests, rows per sequence): a
    # chunked call keeps its merged rows in four 128-lane column blocks of every chunk's
    # rows ([4, chunks x rows, 128] f32, the same bytes), so the value up-projection
    # reads a head's rows with one strided load a block instead of regathering each
    # chunk's six-row head slots. The same values.
    dcp_merged_column_blocks_shapes: tuple[tuple[int, int], ...] = ((64, 4),)
    # Kimi-K3.1 at attention DP2 at these shapes (requests, rows per sequence): a chunked
    # call's first chunk takes its steps before the attention (the next query's send, the
    # relay's forwards, the wait for and the build of its queries) while the select's first
    # exchange is in flight, and the second chunk sends its next query during the
    # second; an unchunked call's wait for and build of its queries under the first.
    # The same values. Plain decode at B64 only (B32 and B96 measured flat, B48 ~25 us
    # slower), and the B4x8 and B2x8-B64x4 verifies; at the query-wire or queries-ahead
    # verifies (every query sent before the score) only chunk 0's wait, staging and
    # build move (and the relay's later forwards at dcp_forwards_under_select_shapes).
    dcp_select_overlap_shapes: tuple[tuple[int, int], ...] = (
        (64, 1),
        (4, 8),
        (2, 8),
        (4, 4),
        (8, 4),
        (16, 4),
        (24, 4),
        (32, 4),
        (48, 4),
        (64, 4),
    )
    # Of dcp_select_overlap_shapes, query-wire or queries-ahead verifies
    # (dcp_forward_all_after_select_shapes) whose relay forwards chunks 1 .. C-1 while
    # the select's first exchange is in flight instead of after the select, chunk 0's
    # steps moving to the second exchange. The same values.
    dcp_forwards_under_select_shapes: tuple[tuple[int, int], ...] = (
        (8, 4),
        (16, 4),
        (24, 4),
        (32, 4),
        (48, 4),
        (64, 4),
    )
    # Attention DP2 at these shapes (requests, rows per sequence): the residual mixture
    # sums each row's weighted snapshots one row at a time instead of eight 128-lane
    # blocks a tile (the same additions). Plain B64 (~200 us slower packed there, while
    # B32/B48/B96 gain 46-170 us packed) and the B4x8 verify.
    residual_mixture_row_sum_shapes: tuple[tuple[int, int], ...] = ((64, 1), (4, 8))
    # Kimi-K3.1 at attention DP2 at these shapes (requests, rows per sequence), whose relay
    # forwards chunk 0's query packets before its attention: the forwards (and their wait
    # for the direct packets) run after the score instead of before it, so the score starts
    # without waiting for chunk 0's packets and the forwards cross under the select. The
    # same values.
    dcp_forward_after_score_shapes: tuple[tuple[int, int], ...] = (
        (48, 1),
        (64, 1),
        (96, 1),
        (128, 1),
        (8, 4),
        (16, 4),
        (24, 4),
        (32, 4),
        (48, 4),
        (64, 4),
    )
    # Attention DP2 at these shapes (requests, rows per sequence;
    # dcp_queries_ahead_shapes or dcp_query_wire_shapes, and
    # dcp_forward_after_score_shapes): the relay forwards every later chunk's query
    # packets once the select is done, not each a chunk ahead in the chunk loop, so a
    # chunk's packets never wait on the chip's other rank's loop. The same values.
    dcp_forward_all_after_select_shapes: tuple[tuple[int, int], ...] = (
        (8, 4),
        (16, 4),
        (24, 4),
        (32, 4),
        (48, 4),
        (64, 4),
    )
    # Attention DP2 verifies at these shapes (requests, rows per sequence): a sequence's
    # rows share one QK and one PV dot a page step, each row keeping its own softmax and
    # FP8 conversion (mla_dcp._grouped_spec). The same values.
    dcp_grouped_verify_shapes: tuple[tuple[int, int], ...] = ((24, 4), (48, 4), (64, 4))
    # Attention DP2's FP8 verifies at these shapes (requests, rows per sequence; the
    # dense B2x8 and the gathered others): page steps staged in the MXU's native
    # [tokens, 640] tile, retiled by the DMA, as plain B32-B128 and DCP32's B2x8 stage
    # them (mla_dcp.native_pages), not as the pool's [rows, packing, 640] blocks, whose
    # loads relayout every tile. The same bytes in the same order.
    dcp_native_verify_shapes: tuple[tuple[int, int], ...] = (
        (2, 8),
        (4, 4),
        (8, 4),
        (16, 4),
        (24, 4),
        (32, 4),
        (48, 4),
        (64, 4),
    )
    # Attention DP2's gathered FP8 verifies at these shapes (requests, rows per
    # sequence), whose page steps would otherwise hold one 512-token page: a step
    # stages two pages, as B16x4 and B32x4 stage them, and folds each page into its
    # rows' softmax on its own, as two one-page steps fold them
    # (mla_dcp.two_page_verify). The same values in half the steps.
    dcp_two_page_verify_shapes: tuple[tuple[int, int], ...] = (
        (24, 4),
        (48, 4),
        (64, 4),
    )
    # Attention DP2 verifies at these shapes (requests, rows per sequence): a page step
    # finds its prefetched step's row by following each sequence's next sequence with
    # steps (mla_dcp.DcpAttention._locate_after), not by the binary search over every
    # row, a chain of seven dependent SMEM reads a step. The same row.
    dcp_locate_after_shapes: tuple[tuple[int, int], ...] = ((48, 4), (64, 4))
    # Attention DP2 verifies at these shapes (requests, rows per sequence): a page
    # step's buffer slot is an unsigned remainder (steps are never negative) and its
    # gathered rows' trip and tile counts shifts (mla_dcp.div_mod), not int32 floor
    # divisions, whose sign corrections chain a dozen scalar ops each at the head of
    # every step. The same values.
    dcp_unsigned_step_shapes: tuple[tuple[int, int], ...] = ((48, 4), (64, 4))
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
    # At these attention DP2 shapes (requests, rows per sequence) whose calls hold
    # eight rows of 4-row sequences: block-major steps of BLOCK_UNITS items, as calls
    # of 16 rows take, not half of it, so twice the sequences' pages share a step's
    # MXU result latency. Each item's arithmetic is the same: the same bits.
    dsa_score_full_steps_shapes: tuple[tuple[int, int], ...] = ((4, 4),)
    # At these attention DP2 shapes (requests, rows per sequence), the block-major
    # scorer's page fetches keep the fetch cursor in loop carries: a fetch reads one
    # packed next-row word instead of the SMEM cursor and row tables, takes its ring
    # slot by increment and records its page's row and page, which the scoring step
    # reads instead of walking the rows again. The same DMAs in the same order and
    # the same pages scored: the same bits.
    dsa_fetch_carry_shapes: tuple[tuple[int, int], ...] = (
        (2, 8),
        (4, 4),
        (8, 4),
        (16, 4),
        (24, 4),
        (32, 1),
        (32, 4),
        (48, 4),
        (64, 4),
        (48, 1),
        (64, 1),
        (64, 4),
        (80, 1),
        (96, 1),
        (128, 1),
        (4, 8),
    )
    # At these attention DP2 verify shapes (requests, rows per sequence), the carried
    # one-pass scorer decodes the index fields from the field inbox in its loop instead
    # of every row before it: its first sequence's rows as its first step needs them,
    # then the next sequence's under each step's dots. The same values into the queries
    # and weights before any read: the same bits.
    dsa_fields_in_score_shapes: tuple[tuple[int, int], ...] = (
        (32, 4),
        (48, 4),
        (64, 4),
        (2, 8),
        (4, 4),
        (8, 4),
        (16, 4),
        (24, 4),
    )
    # At these attention DP2 verify shapes (requests, rows per sequence), the index
    # fields' own all-gather carries each row's FP8 query values as bytes, four rows a
    # 32-bit lane row, and v and the exponent in one word a row
    # (dsa_decode.byte_field_packet): 29-31% of the BF16-pair packet's bytes. The same
    # values and weights come back: the same bits. (B16x4-B32x4:
    # dsa_decode.FIELD_BYTE_SHAPES.)
    dsa_byte_fields_shapes: tuple[tuple[int, int], ...] = (
        (48, 4),
        (64, 4),
    )
    # At these attention DP2 verify shapes (requests, rows per sequence), the carried
    # one-pass scorer takes each item's pool block, sequence, page and its rows' clamped
    # bounds from a persistent SMEM table the step's first MLA layer builds
    # (dsa_decode.item_table), not from a walk and length reads in every layer's loop.
    # The same DMAs into the same slots and the same masks: the same bits.
    dsa_score_item_table_shapes: tuple[tuple[int, int], ...] = (
        (16, 4),
        (24, 4),
        (32, 4),
        (48, 4),
        (64, 4),
    )
    # At these attention DP2 verify shapes (requests, rows per sequence), the gathered
    # fold's lists take each row's pool blocks from a persistent VMEM tile (table
    # entries on lanes) that the step's first MLA layer fills from the block table:
    # one lane gather a page and block, not eight block-table reads
    # (dsa_gather.fill_block_tile). The same blocks in the same words: the same bits.
    dsa_gather_block_tile_shapes: tuple[tuple[int, int], ...] = ((64, 4),)
    # At these attention DP2 verify shapes (requests, rows per sequence), the grouped
    # new-token scores store each new token's scores for its own and its sequence's
    # later rows as one masked store into the group's tile of virtual rows (one store
    # a token, not one a row; dsa_decode.IndexScorer.new_token_tiles). The same values
    # on the same lanes in the same order: the same bits.
    dsa_new_token_tile_shapes: tuple[tuple[int, int], ...] = ((64, 4),)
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
    # "rows" at sparse windows: each rank receives only the cached latents its
    # rows selected (kernels/dsa_prefix_exchange.py), not every rank's prefix
    # pages. "auto" where the window's cached tokens are at least
    # dsa_prefill_exchange_ratio times a rank's real rows times index_topk
    # (decided at run time; on at long prefixes), "on" at every sparse window.
    # The pipeline stage's MLA layer (prefill_stage) at "auto" instead pushes
    # every cached latent to every rank while the selection runs. The same
    # values.
    dsa_prefill_exchange: str = "auto"
    dsa_prefill_exchange_ratio: float = 3.0
    # The prefill MoE's routed experts at EP16 (B3): the chip's two cores split
    # the down projection by its output columns (1792 each, over the whole
    # K = 3072, from the loader's join of the chip's two prefill expert files)
    # instead of by K, and each 16-core parity ring reduces the FP32 sums
    # unrounded. moe_b3_columns (windows below 8192 tokens) and
    # moe_b3_columns_8k: the column blocks whose rings overlap the next block's
    # products. Each route's product rounds to BF16 once: official_equivalent.
    moe_b3: bool = True
    moe_b3_columns: str = "896,896"
    moe_b3_columns_8k: str = "512,512,512,256"
    # The prefill MoE's latent_down and latent_up split over the chip's two
    # cores by output columns (5.0 GiB less HBM a core). The same whole-K
    # products, but up to 2048-token windows accumulate other FP32 partial sums
    # in the MXU result buffer: official_equivalent.
    moe_latent_tp2: bool = True
    # C3, on B3 at windows up to moe_c3_window tokens (at most 4096): no
    # combine ring; each route's BF16 down product goes to its token's owner,
    # which adds the token's 16 routes times their weights in FP32 in top-16
    # order. official_equivalent.
    moe_c3: bool = True
    moe_c3_window: int = 1024
    # The prefill KDA output projection. 0: each rank projects its 3 heads at
    # every window row (K = 384) and BF16 partial sums meet on half rings. G (2,
    # 4, 8 or 16 physical cores; 2: a chip): each rank sends its o rows to the
    # group member holding its heads' o_proj rows (12288 / G of them, in
    # kda_output_columns chunks), which projects the group's rows at
    # K = 12288 / G; the FP32 partials add within the group and round once:
    # official_equivalent. G = 2 holds 5.3 GiB more HBM a core.
    kda_output_group: int = 2
    kda_output_columns: int = 512
    # kda_output_group's weight chunks in flight or held (at least 2).
    kda_output_depth: int = 3
    # The KDA layer's weight copies start under block 0's all-gather, not
    # before the first tile. The same values.
    kda_weight_prefetch: bool = True
    # kda_output_group: each KDA tile sends its o rows from TC VMEM once they
    # are computed, not from HBM after the block. The same values.
    kda_output_early: bool = True
    # The KDA tiles forward the window all-gather's arrived hops at this many
    # points of a tile (1: after the projections and short convolution, 2: also
    # after the state-independent chunk work; 0: only between tiles). The same
    # values.
    kda_ring_poll: int = 1
    # The slice prefill's MLA output projection. 0: each rank projects its
    # three heads at every window row and a BF16 reduce-scatter ring sums the
    # partials. 1 or 2: the gated attention output goes to rows (a rank's rows
    # at all 96 heads), projected at K = 12288 in one FP32-accumulated dot
    # rounded once (official), then to the rows' sequence-parallel owners. 1
    # holds the whole o_proj, 2 a core's half of its output columns, projecting
    # both cores' rows (1.8 GiB more HBM a core).
    mla_output_group: int = 2
    # mla_output_group with "rows": the rows a rank selects for and attends
    # follow the sequence-parallel stripe ("always"), ROW_STRIPE ("never"), or
    # the former where its busiest rank holds no more real rows ("balanced", a
    # switch on the window's length).
    mla_output_sp_rows: str = "balanced"
    # Kimi-K3.1's decoder stack and draft ops' XLA optimization and memory fitting effort
    # ("O0".."O3"; empty: the eager default).
    decode_compile_effort: str = "O2"
    # The decoder's routed experts run over the repacked layout and the new
    # routed expert stream (kernels/routed_expert_layout.py and
    # kernels/routed_expert_stream.py) when routed_expert_fp8_activations is on
    # and the prefill holds its own experts (prefill_expert_parallel 16).
    # Otherwise Kimi's expert loop runs over the native layout. The new stream
    # quantizes the expert dots' activations to FP8 per row, which changes the
    # arithmetic: turn the flag off to fall back to the old path if that, or
    # anything else in the new stream, is in question. The aggregate engine
    # (prefill_expert_parallel 8) shares the decoder's native experts with its
    # prefill and always keeps Kimi's loop.
    # routed_expert_slots: experts in the new stream's VMEM ring (3 fits every
    # batch; 4 is 0.1-0.3% faster at B32 and below), except at the shapes of
    # decode_megakernel.STREAM_RING_SLOTS, which set their own.
    routed_expert_fp8_activations: bool = True
    routed_expert_slots: int = 3
    # latent_gather_staged: the MoE's latent all-gather (one 128-lane shard a rank into every rank's copy of the batch's latent rows) is
    # forwarded in three stages (the same shard on the other hosts, then the host's chips, then the sibling core) instead of 31 direct
    # copies, from 64 rows up (below that the direct copies are faster); only with the new routed expert stream, which runs the stages'
    # progress points. At 128 rows a gather takes 14.4 us against 25.0 us direct (one-kernel benchmark, 32 cores).
    latent_gather_staged: bool = True
    # routed_tail_forward: the routed output's reduction (the MoE's tail) exchanges through the sibling core first. Reduce-scatter: the
    # sibling swaps the four shards that belong to the other core's lanes (die-to-die), each core sums its four pairs and sends three
    # single shards to the same-parity cores of the host's other chips; then the cross-host exchange as before; all-gather: the three
    # same-parity cores of the other chips, then four shards to the sibling. Each shard crosses a chip-to-chip link once, not twice.
    # The pairs are summed and rounded to BF16 an extra time (the flat path rounds each core's whole partial once). Needs the new
    # routed expert stream, overlapped shared reduction and a batch above 32 that fills all eight lanes (B128: 16 tokens a lane).
    routed_tail_forward: bool = True
    # Attention DP2 at these shapes (requests, rows per sequence; plain B48 counts
    # as 64 requests, B80 as 96): the routed output's reduction sends each lane's
    # host sum only to the hosts of the DP group whose rows it holds, and its host
    # all-gather sends only the host's own group's rows (with routed_tail_forward,
    # straight from the four cores that hold them: one exchange, not two; its
    # chunked pipeline still gathers every row). The same values.
    moe_group_output_shapes: tuple[tuple[int, int], ...] = (
        (32, 1),
        (64, 1),
        (96, 1),
        (128, 1),
        (8, 4),
        (16, 4),
        (24, 4),
        (32, 4),
        (48, 4),
        (64, 4),
        (4, 8),
    )
    # Attention DP2 at these shapes: the MoE output transport sends each row owner
    # only its DP group's rows. The same values.
    moe_group_transport_shapes: tuple[tuple[int, int], ...] = (
        (32, 1),
        (64, 1),
        (96, 1),
        (128, 1),
        (8, 4),
        (16, 4),
        (24, 4),
        (32, 4),
        (48, 4),
        (64, 4),
        (4, 8),
    )
    # routed_tail_chunks: the forwarding tail's five exchanges run as a software pipeline over this many row chunks of every shard (chunk k
    # takes stage s at step k + s; each step starts its stages' copies, waits for all of them, then does the sums), so the stages of
    # different chunks overlap on their different links. The sums are elementwise, so the result is bit-identical for any count. 1: the
    # unchunked exchange. 0: by payload: 4 chunks from 448 rows of 128 lanes a shard (B256), else 1 (a count that does not give whole
    # 8-row tiles falls back to 1). Whole MoE layer, 32 cores, the decoder's flags: B256 (224 KiB shards) 257.2 / 249.7 / 241.8 us for
    # 1 / 2 / 4 chunks; B128 (112 KiB) 181.6 / 186.2 / 189.9 us, so B128 stays unchunked. In the one-kernel tail benchmark each chunk
    # beyond the best count costs about 3 us (one wait for all copies per step). 0 at moe_group_output_shapes: 1, the only count whose
    # tail runs the grouped exchange.
    routed_tail_chunks: int = 0
    # routed_tail_async: with chunks > 1, schedule the chunks per chunk instead of in lockstep: every (stage, chunk) has its own receive
    # semaphore, a chunk waits only for its own stage's receives before summing and starting its next stage, and all sends are waited at the
    # end. Same arithmetic, so the result is bit-identical. Standalone tail benchmark (32 cores, B128 shards): 24.2 us with 2 chunks against
    # 27.7 us unchunked.
    routed_tail_async: bool = False
    # latent_stage_two_selection: the staged latent gather's second stage (forwarding my z column to the host's other chips) starts after
    # the router's top-k iteration of this index (0..15) instead of when the router has returned (-1). Stage one's data must have landed
    # by then or the router waits for it (the wait is the same as before, only earlier).
    latent_stage_two_selection: int = -1
    # shared_reduction_chunks: the shared-expert reduce-scatter (reduce_scatter_shared_output, B above 32, with the staged gather, the polled
    # overlap and the forwarding tail) runs as this many row chunks, one after the other, instead of one transfer of all rows. Every chunk
    # runs its in-host exchange, its host sum, its cross-host exchange and its final sum; the send slots (the host buffer of the routed tail
    # shares them), the host sums and the receive lanes then hold one chunk. The chunks advance from the expert stream's progress hook
    # (an event every shared_reduction_poll visits) and the rest drains after the stream. 0 or 1: one transfer.
    shared_reduction_chunks: int = 0
    shared_reduction_poll: int = 2
    # vmem_profile: the B256 VMEM profile of the decoder (decode_megakernel._vmem_profile): the residual snapshots kept in HBM
    # (not at decode_megakernel.RESIDENT_SNAPSHOT_TILE_SHAPES), both row gathers landing in HBM wires, the shared-local buffer split in two, aliases of buffers whose lifetimes do not overlap (the group input over the MoE input, the routed
    # tail's receive slots over the latent gather, the shared outputs inside the output transport, the routed send over the projection staging), scoped
    # attention buffers, and loops and ref loads that keep the register allocator's spill area small. -1: on at batch 256 with attention DP2, off elsewhere.
    vmem_profile: int = -1
    # B256 VMEM profile: the residual snapshots' HBM load streams by row pair (overlapping the mix) instead of one blocking copy.
    blocks_stream: bool = True
    # Weight loading.
    read_streams: int = 4
    load_inflight_gb: float = 16.0
    # Run each split family's device join before the next upload is queued: a fast
    # (page-cache) read can otherwise land the other families first, and the deferred
    # join's output then no longer fits in HBM.
    load_sync_joins: bool = False
    # Diagnostics (off in serving): dcp_skip and debug_skip skip named work, so
    # results are invalid (timing or hang bisection only); the rest add trace
    # scopes, VMEM reports or VMEM padding.
    dcp_skip: tuple[str, ...] = ()
    debug_skip: tuple[str, ...] = ()
    phase_scopes: bool = False
    pool_report: bool = False
    vmem_report: bool = False
    vmem_pad_kb: int = 0
    # Hot-expert replicas at these DP2 verify shapes (kernels/expert_replicas.py; empty:
    # off). On, every shape's program reads routed expert arrays with 16 more experts.
    routed_expert_replica_shapes: tuple[tuple[int, int], ...] = ()
    # Narrow passes at these DP2 verify shapes (empty: off): the routed expert stream
    # runs a visit of one or two rows as one pass of its rows (_narrow_block_dot); its
    # f32 block sums are reassociated, so it is not bit-exact with the eight-row pass.
    routed_expert_narrow_shapes: tuple[tuple[int, int], ...] = ()
    # The DSpark ring (the draft's KV cache) as FP8 with per-token K and V
    # scales (kernels.dspark: RING_FP8_SCALE_ROWS); off: BF16.
    draft_ring_fp8: bool = False

    def __post_init__(self) -> None:
        if self.dsa_select_count_unroll not in (1, 2, 4):
            raise ValueError("dsa_select_count_unroll is 1, 2 or 4")
        if self.dsa_select_packed_unroll not in (0, 2, 4):
            raise ValueError("dsa_select_packed_unroll is 0, 2 or 4")
        if self.dsa_select_words_unroll not in (1, 2, 4):
            raise ValueError("dsa_select_words_unroll is 1, 2 or 4")
        gather = self.dsa_select_window_gather
        if gather and not (
            self.dsa_select_window_slots and gather % 2 == 0 and gather <= 254
        ):
            raise ValueError(
                "dsa_select_window_gather is an even count of at most "
                "254 keys, with dsa_select_window_slots"
            )
        if self.prefill_expert_parallel not in (8, 16):
            raise ValueError("prefill_expert_parallel is 8 or 16")
        if self.routed_expert_slots not in (3, 4):
            raise ValueError("routed_expert_slots is 3 or 4")
        if self.routed_expert_replica_shapes and not self.routed_expert_repacked:
            raise ValueError("routed_expert_replica_shapes needs the repacked stream")
        if self.routed_expert_narrow_shapes and not self.routed_expert_stream:
            raise ValueError("routed_expert_narrow_shapes needs the routed stream")
        if self.mla_sparse_prefill not in ("off", "rows"):
            raise ValueError("mla_sparse_prefill is off or rows")
        if self.dsa_prefill_exchange not in ("off", "on", "auto"):
            raise ValueError("dsa_prefill_exchange is off, on or auto")
        if self.moe_b3 and self.prefill_expert_parallel != 16:
            raise ValueError("moe_b3 is the EP16/TP2 layout's (EP8: AGGREGATE_PREFILL)")
        if self.moe_c3 and not self.moe_b3:
            raise ValueError("moe_c3 runs on moe_b3's column split")
        if self.kda_output_depth < 2:
            raise ValueError("kda_output_depth is at least 2")
        if self.kda_ring_poll not in (0, 1, 2):
            raise ValueError("kda_ring_poll is 0, 1 or 2")
        if self.kda_output_group not in (0, 2, 4, 8, 16):
            raise ValueError("kda_output_group is 0, 2, 4, 8 or 16")
        if self.kda_output_columns % 128 or 3584 % self.kda_output_columns:
            raise ValueError("kda_output_columns is a multiple of 128 dividing 3584")
        if self.mla_output_group not in (0, 1, 2):
            raise ValueError("mla_output_group is 0, 1 or 2")
        if self.mla_output_sp_rows not in ("never", "always", "balanced"):
            raise ValueError("mla_output_sp_rows is never, always or balanced")
        if self.draft_attention_operands not in ("fp8", "bf16"):
            raise ValueError("draft_attention_operands is fp8 or bf16")
        projected = set(self.verify_lm_head_draft_shapes)
        if not projected <= (
            set(self.kda_carried_conv_shapes)
            & set(self.kda_carried_commit_shapes)
            & set(self.draft_row_logits_shapes)
            & set(self.draft_lent_projection_shapes)
            & set(self.draft_control_kernel_shapes)
        ):
            raise ValueError(
                "verify_lm_head_draft_shapes are carried-commit verifies whose draft "
                "takes row logits, lends its projections and runs the control kernel"
            )
        if self.mla_decode_ktile not in (1024, 2048):
            raise ValueError("mla_decode_ktile supports 1024 or experimental 2048")
        if self.mla_decode_ktile == 2048 and (
            self.attention_dp != 2 or self.dcp_group != 16
        ):
            raise ValueError(
                "mla_decode_ktile=2048 requires attention_dp=2 and dcp_group=16"
            )

    @property
    def routed_expert_stream(self) -> bool:
        """Whether the decoder runs the new routed expert stream: unless
        ``routed_expert_fp8_activations`` is off (the fallback to Kimi's loop)."""
        return self.routed_expert_fp8_activations

    @property
    def routed_expert_repacked(self) -> bool:
        """Whether the stream reads the repacked layout: unless the prefill
        shares the decoder's native experts (``prefill_expert_parallel`` 8, the
        aggregate engine), which the repack would change; there the stream
        reads Kimi's native arrays and scale families."""
        return self.routed_expert_stream and self.prefill_expert_parallel == 16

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
        prefill_only = (
            "prefill_moe_v2",
            "prefill_moe_v2_preexpand_scales",
            "moe_b3",
            "moe_b3_columns",
            "moe_b3_columns_8k",
            "moe_latent_tp2",
            "moe_c3",
            "moe_c3_window",
            "kda_output_group",
            "kda_output_columns",
            "kda_ring_poll",
            "kda_output_depth",
            "kda_weight_prefetch",
            "kda_output_early",
            "mla_output_group",
            "mla_output_sp_rows",
            "dsa_prefill_exchange",
            "dsa_prefill_exchange_ratio",
        )
        for name in prefill_only:
            if fields[name] == KernelConfig.__dataclass_fields__[name].default:
                # Decode kernels do not read these: keep their digests.
                del fields[name]
        if not self.routed_expert_stream:
            # The aggregate engine's digests from before the routed expert
            # fields existed (they change no kernel there).
            for name in ROUTED_EXPERT_FIELDS:
                del fields[name]
        if not fields["routed_expert_replica_shapes"]:
            del fields["routed_expert_replica_shapes"]  # the digests from before it
        if not fields["routed_expert_narrow_shapes"]:
            del fields["routed_expert_narrow_shapes"]  # the digests from before it
        if not fields["draft_ring_fp8"]:
            del fields["draft_ring_fp8"]  # the digests from before it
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
        "tuple[tuple[int, int"
    ):
        # Shapes as "requests x rows,...", e.g. "32x4,64x1" (or "64x1x8" triples).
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


# The aggregate engine's prefill (prefill_expert_parallel 8, beside the
# decoder): B3 and C3 are EP16's, and the DSA prefill exchange gains nothing
# there. The other prefill switches keep their defaults: moe_latent_tp2's
# 5.0 GiB less HBM a core holds the KDA and MLA output groups' 7.1 GiB more.
AGGREGATE_PREFILL: dict[str, Any] = dict(
    moe_b3=False,
    moe_c3=False,
    dsa_prefill_exchange="off",
)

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
