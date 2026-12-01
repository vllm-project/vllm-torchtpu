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
"""Kimi K3 decode megakernel components."""

from __future__ import annotations

import threading
import dataclasses
import functools
import math
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any, Literal

import jax
import jax.numpy as jnp
from jax import typing as jax_typing
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu

from vllm_torchtpu.megakernel.common import collectives32, pool_alias
from vllm_torchtpu.megakernel.common.vmem_pool import VmemPool
from vllm_torchtpu.megakernel.kimi_k3 import dsa
from vllm_torchtpu.megakernel.kimi_k3 import kernels as kimi
from vllm_torchtpu.megakernel.kimi_k3.config import active as _config
from vllm_torchtpu.megakernel.kimi_k3.kernels import (
    dsa_cache,
    dsa_decode,
    dsa_gather,
    dsa_select,
    expert_replicas,
    mla_dcp,
    routed_expert_layout,
    routed_expert_stream,
)
from vllm_torchtpu.megakernel.kimi_k3.layout import CONV_HEAD_ROWS


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True, slots=True)
class _PaddedBf16Rows(pool_alias.Reinterpret):
    """Expose active rows while preserving the full native row capacity (a
    multiple of 16 rows)."""

    def _validate_shape(self, shape):
        rows, width = self.shape
        backing_rows = math.prod(shape) // width
        assert len(self.shape) == 2 and width % 128 == 0 and 1 <= rows <= backing_rows
        assert backing_rows * width == math.prod(shape) and backing_rows % 16 == 0, (shape, self.shape)


# Named phase scopes for XProf custom-call tracing (KernelConfig.phase_scopes=True).
PHASE_SCOPES = _config().phase_scopes
LATENT_STAGED_MIN_ROWS = 64  # rows from which the staged latent all-gather beats the direct one (14.2 -> 9.7 us at 64, 25.0 -> 14.4 at 128)
# Attention DP2 shapes (requests, rows per sequence; plain B48 takes B64's, B80 B96's) of the routed expert stream's paired passes and early setup
# (the B2x8, B4x4 and B8x4 verifies: early setup only, B8x4's paired passes are slower), and by shape the route selection after which
# the staged latent gather's host stage runs.
STREAM_EXPERT_LOOP_SHAPES = ((32, 1), (64, 1), (96, 1), (128, 1), (16, 4), (24, 4), (32, 4), (48, 4), (64, 4), (4, 8))
STREAM_EARLY_SETUP_SHAPES = (*STREAM_EXPERT_LOOP_SHAPES, (2, 8), (4, 4), (8, 4))
# Of those, the shapes whose stream runs a hot expert's odd last pass with the pair before it (the stream's triple_passes): its 24-row
# scratch does not fit plain B128's (the same M as B32x4) or the B48x4 verify's VMEM.
STREAM_TRIPLE_PASS_SHAPES = ((32, 4), (64, 4))
# Of those, the 256-row shapes whose stream quantizes the latent in unrolled chunks (the stream's unrolled_quantize), not the loop
# plain B256 needs for its VMEM.
STREAM_UNROLLED_QUANTIZE_SHAPES = ((64, 4),)
LATENT_STAGED_SELECTIONS = {(96, 1): 6, (16, 4): 4, (24, 4): 4, (32, 4): 4, (48, 4): 6, (64, 1): 10, (128, 1): 6, (64, 4): 6}
# Of those, the shapes whose host stage starts its seven die-to-die copies to the sibling after its nine chip-to-chip forwards, not
# between them: a core's copies leave one after another, the forwards feed the other chips' stage 3 and the sibling's copies are only
# read at the end of the gather.
LATENT_SIBLING_LAST_SHAPES = ((48, 4), (64, 4))
# Of those, by shape, the earlier route selection after which the host stage already forwards the host-mates' shards (one chip hop away,
# issued first in stage 1) to my z neighbours; the z shards (the opposite host's two ring hops away, the last to land) still wait for the
# LATENT_STAGED_SELECTIONS selection.
LATENT_HOST_FORWARD_SELECTIONS = {(48, 4): 0, (64, 4): 0}
# Attention DP2 plain batches whose residual rows have one owner a rank (half its pair's rows) instead of both ranks of a pair:
# the output projection reduce-scatters to the owning rank, and each rank mixes, adds and holds only its own rows.
SINGLE_OWNER_RESIDUAL_BATCHES = (32, 48, 64, 80, 96)
# Attention DP2 shapes whose KDA chunks run by row and head, or the verifies' by sequence and head (kda's chunk_by_head).
KDA_HEAD_RECURRENCE_SHAPES = ((32, 1), (64, 1), (96, 1), (128, 1), (8, 4), (16, 4), (24, 4), (32, 4), (48, 4), (64, 4))
# Sequences of a verify's KDA state chunk whose by-head recurrences (kda's chunk_by_head) advance side by side, a row
# of each in turn, so their independent chains fill each other's latency (static LLO, B32x4 sixteen-row trip: 3647
# recurrence bundles one sequence at a time, 2930 four side by side).
KDA_SIDE_BY_SIDE_SEQUENCES = 4
# Attention DP2 verifies (with KernelConfig.kda_projection_ahead_shapes) whose rolled recurrence trips run the next held
# shard's input-projection dots in the trip's own region (kda's fused_chunk_work), not in a loop after it.
KDA_FUSED_AHEAD_SHAPES = ((48, 4), (64, 4), (4, 8), (16, 4), (24, 4))
# Attention DP2 shapes whose KDA output projection runs after the state stream drains, outside the state chunk buffers'
# scope: the projection's reduction scratch and those buffers then never share VMEM.
KDA_PROJECT_AFTER_STATE_SHAPES = ((48, 4), (64, 4))
# Attention DP2 verifies (under the B256 VMEM profile, with snapshot tiles) whose post-attention mixture starts its tiles'
# loads before the attention weights' release and the MoE prepare weights, as the rows-mixed-by-core verifies do.
POST_TILES_FIRST_SHAPES = ((48, 4),)
# Attention DP2 verifies (with KernelConfig.kda_input_region_b_shapes, snapshot tiles from HBM) whose KDA layers start
# the input ring's region-B loads once the pre-attention mixture's tile loads have started, as the rows-mixed-by-core
# verifies do, so the tiles it waits for are not queued behind them.
KDA_REGION_B_AFTER_TILES_SHAPES = ((48, 4),)
# Attention DP2 verifies (with KernelConfig.kda_projection_ahead_shapes) whose held shards stream their KDA input
# projection with the output gate's chunks last: a shard's recurrence needs only the others, so the gate's chunks
# project inside the shard's own recurrence trips, after the next shard's others (the last shard's in its own trips).
KDA_GATE_LAST_SHAPES = ((8, 4), (16, 4), (24, 4), (32, 4), (48, 4), (64, 4))
# KDA_GATE_LAST_SHAPES verifies not in KDA_FUSED_AHEAD_SHAPES whose last held shard's trips still run its output gate's
# dots in their own region (kda's fused_chunk_work): its chunks loaded during the shard before, so no trip waits.
KDA_FUSED_GATE_SHAPES = ((8, 4), (32, 4))
# KDA_GATE_LAST_SHAPES verifies whose first held shard projects its leading input-projection chunks (and the gate
# features) before its recurrence in groups of up to the shape's size here: the group's ring waits first, then its dots
# back to back, then its refills. A DMA wait ends the scheduler's region, so a wait before every dot keeps each dot alone
# (static LLO at B16x4, gate features and ten 128-column chunks: 7643 bundles a wait per dot, 5416 in groups of five).
KDA_LEADING_DOT_GROUPS = {(8, 4): 5, (16, 4): 3, (24, 4): 3, (32, 4): 5}
# Rows per KDA state chunk of attention DP2's verifies with three DCP ring slots (mla_dcp.gathered_ring: the B32x4
# verify), whole four-row sequences: 16 interleaves four independent sequences (KDA scope 11.97 MiB, peak
# 57.87 + 5 of 64 MiB at 128x4p18; 8 is _kda_row_chunk's value).
KDA_GATHERED_VERIFY_ROW_CHUNK = 16
# Rows per KDA state chunk of attention DP2's B64x4 verify (256 rows, four-row sequences): 16 interleaves four
# independent sequences a rolled trip (8 is _kda_row_chunk's value).
KDA_VERIFY256_ROW_CHUNK = 16
# Attention DP2 verifies (compile shapes) whose KDA state chunks of padding requests only (null slots) move no state
# and run no recurrence: B48x4 runs the B64x4 program with 16 padding requests, 64 of its 256 rows.
KDA_NULL_CHUNK_SKIP_SHAPES = ((64, 4),)
# Attention DP2 verify shapes (dp2_shape) whose KDA state streams in chunks of KDA_VERIFY_ROW_CHUNK rows (B32x4 and
# B64x4: KDA_GATHERED_VERIFY_ROW_CHUNK, KDA_VERIFY256_ROW_CHUNK);
# B8x4 keeps eight-row chunks: one sixteen-row trip a held shard leaves the state stream nothing to overlap there.
KDA_VERIFY_ROW_CHUNK_SHAPES = ((16, 4), (24, 4), (48, 4))
KDA_VERIFY_ROW_CHUNK = 16
# Attention DP2 verify shapes (dp2_shape) whose first held shard's last KDA state-chunk writes (count by shape) start
# when the next held shard begins, after the projection weights streamed under the first shard's recurrence, instead
# of as each chunk releases. A deferred chunk's buffer is reused buffers - 2 chunks later, so a count needs that many
# buffers more than two (KdaStateStream).
KDA_DEFERRED_STATE_WRITES = {(8, 4): 2, (16, 4): 1, (24, 4): 2, (32, 4): 1}
# The staged latent gather's host-mate stage sends to the other-parity core of each other chip (rank ^ 3, 5, 7, not rank ^ 2, 4, 6), and
# the sibling stage then sends the four columns a core holds: every chip-to-chip hop of the stage joins two cores of different parity.
LATENT_STAGE_TWO_CROSSED = True
# Its z-line stage sends my shard to the other-parity core of my chip on each other host (rank ^ 8k ^ 1): a core's column then holds the
# other parity's shards of the other hosts, and the next stages forward them unchanged.
LATENT_STAGE_ONE_CROSSED = True
# The order in which the staged latent gather's host stage waits for and forwards its z shards (host (rank // 8) ^ j): the opposite host
# of the z ring, two hops away, last.
LATENT_Z_FORWARD_ORDER = (1, 3, 2)
# The unchunked forwarding routed tail's chip stage sends each pair sum to the other-parity core of the other chip (rank ^ 2k ^ 1): each
# core sums its own lane and the other parity's lanes of the other chips, so the die-to-die stage before it sends the sibling's set.
ROUTED_TAIL_CROSSED_CHIP_STAGE = True
# Attention DP2 shapes (requests, rows per sequence) whose unchunked crossed forwarding tail sends the sibling each of its four shards
# as soon as it is encoded (those of this core's parity first), each on its own receive semaphore, and sums each pair and starts its
# chip-stage send as its shard lands (its own pair last), instead of after all eight encodes and all four shards. The same sums.
ROUTED_TAIL_SHARD_PIPELINE_SHAPES = ((96, 1), (128, 1))
# Their receive semaphores by the chip of the shard's lane (13-15 are free in the grouped tail: its other paths alone use them).
# At (48, 4) the attention output's second column part (ATTENTION_OUTPUT_PART_SEMAPHORES) also takes 13-15: the tail must wait
# for all four shards before it sends a peer anything that peer needs to reach its next attention output.
ROUTED_TAIL_SHARD_SEMAPHORES = (10, 13, 14, 15)
# Attention DP2 verifies (requests, rows per sequence) whose rows-as-ready gathers (pre-attention and MoE input) split their pieces over
# each rank pair's two cores, which hold the same rows: each core sends half and the pair swaps halves, half the gathers' ICI bytes.
# The B4x8 verify, whose rows are not sent as ready, only holds the pair's semaphores.
DP_ROWS_PAIR_SPLIT_SHAPES = ((16, 4), (24, 4), (32, 4), (4, 8))
# Attention DP2 verifies (as above, pair split) whose rows-as-ready MoE-input gather lands every piece in its rows of the MoE input
# (_dp_moe_row_pieces_in_out) instead of flat wires reassembled after the last swap.
MOE_ROWS_IN_OUT_SHAPES = ((32, 4),)
# The HBM-wire MoE-input gather (B256 VMEM profile) sends each core's half to the other DP group in this many column chunks, and
# the receiver forwards each to its chip neighbours as soon as it lands, so the forwards overlap the inter-group transfer.
MOE_GATHER_CROSS_CHUNKS = 2
# The attention DP2 MoE-input gathers send to the other DP group's core at rank ^ this: 24, on host (rank // 8) ^ 3, one hop
# away on the z ring (16, host ^ 2, is two). Both hold the same rows: each host's sum of the group's attention projection adds
# the two host partials in host order (_project_attention_dp).
MOE_ROWS_CROSS_PEER = 24
# Plain DP2 B128's MoE-input gather (_gather_sp8_dp_moe_rows' relay) sends each wire to these ranks of the host's other chips
# (rank ^ offset; 7, 5, 3: the other-parity cores, as LATENT_STAGE_TWO_CROSSED) and to the chip's other rank, which takes them on.
SP8_MOE_GATHER_RELAY_OFFSETS = (7, 5, 3)
# DP_ROWS_PAIR_SPLIT_SHAPES verifies whose cores mix their own halves (KernelConfig.dp_rows_mixed_by_core_shapes) gather
# the rows before attention in the rows' own layout (_pair_halves_in_place): each core stores its normalized half once into the group's
# rows and sends it there whole, with no packing into pieces or unpacking after.
PRE_ATTENTION_HALVES_IN_PLACE_SHAPES = ((32, 4),)
# Attention DP2 verifies whose pre-attention gather of rows not on whole 16-row tiles (the B48x4 verify's 24) swaps each
# slot's column half on its own pair receive semaphore (moe_gather_swap_receives, idle there: its MoE-input gather swaps
# on the shared one), so each slot is fetched into the group rows as soon as both its halves have landed, not after all.
PRE_ATTENTION_FETCH_AS_LANDED_SHAPES = ((48, 4),)
# Of those, the verifies whose pre-attention mixture starts each 16-row tile's column-half sends (and the last, partial
# tile's) as soon as it has mixed and normalized that tile's rows (_pair_column_copies), so the later rows mix while the
# earlier rows cross; the gather then waits for each slot's bytes as before. The same rows, normalized row by row.
PRE_ATTENTION_TILES_AS_MIXED_SHAPES = ((48, 4),)
# The same for the MoE-input gather of those rows (_moe_column_copies): the post-attention mixture starts each tile's
# sends as soon as it has mixed and normalized that tile's rows.
MOE_INPUT_TILES_AS_MIXED_SHAPES = ((48, 4),)
# Attention DP2 verifies (as above) whose pair's cores mix only their own halves of the held rows (by core): the
# attention output's reduction gives each core its half's rows whole (_project_attention_dp's single-owner form, no
# pair half swap after the host sum), and each core sends its rows of the residual, once it has added them, to the
# other core, which waits for them only where it adds the MoE output (q0). The same sums. Takes precedence over
# ATTENTION_OUTPUT_PARTS_SHAPES. Not B32x4: with it, its stack exceeds VMEM, so it keeps the column-parts form.
ATTENTION_OUTPUT_BY_CORE_SHAPES = ((64, 4),)
# At ATTENTION_OUTPUT_BY_CORE_SHAPES and the plain SINGLE_OWNER_RESIDUAL_BATCHES of its two-hop form, the single-owner
# reduction's local reduce-scatter and host exchange run in this many chunks, by shape: a chunk's host sum crosses to
# the other host while the next chunk's partials arrive. At ATTENTION_OUTPUT_BY_CORE_SHAPES the chunks are column
# chunks of whole 256-column blocks of the 3584-column half (larger first; a chunk's wire is whole 16-row BF16 tiles),
# and the next chunk's columns of the last peer shard's product are projected meanwhile; plain chunks are whole 16-row
# BF16 tiles of each owner's rows (larger first). The same sums.
ATTENTION_OUTPUT_ROW_CHUNKS = {(32, 4): 4, (64, 4): 4, (96, 1): 2}
# Attention DP2 verifies whose DSpark aux capture sends the held rows straight into every rank's aux output
# (_aux_rows_copies) once the next layer's pre-attention gather is done, waited for before those rows change (that layer's
# q9b) and at the end, rather than gathering every row into `normalized` after the MoE.
AUX_DIRECT_CAPTURE_SHAPES = ((32, 4), (64, 4))
# Attention DP2 verifies whose aux capture takes those direct copies without the by-core attention output: both cores of
# a pair keep every held row current from q0 to the next layer's q9b, so each sends all of them to the ranks of its lane,
# or with ATTENTION_OUTPUT_OWN_ROWS_SHAPES each keeps its own rows current and sends those to all 16 ranks
# (_aux_own_rows_copies); the other group's copies go through MOE_ROWS_CROSS_PEER (one hop).
AUX_ASYNC_CAPTURE_SHAPES = ((2, 8), (4, 4), (8, 4), (16, 4), (24, 4))
# Attention DP2 shapes (as above) whose grouped routed-output gather (group_routed_output) sends each shard to the other chips' cores
# in two parts, one a core, which the chip's two cores swap die-to-die: half the gather's chip-to-chip bytes.
ROUTED_GATHER_PAIR_SPLIT_SHAPES = ((32, 1), (64, 1), (96, 1), (128, 1), (16, 4), (24, 4), (32, 4), (48, 4), (64, 4), (4, 8))
# Attention DP2 shapes (as above) of pair row owners whose grouped MoE output transport sends each core of another chip only its half of
# the pair's rows (both cores of a pair hold the same rows), which the pair swaps die-to-die: half the transport's chip-to-chip bytes.
OUTPUT_TRANSPORT_PAIR_SPLIT_SHAPES = ((128, 1), (48, 4), (64, 4), (4, 8))
# Attention DP2 shapes (as above) whose shared-expert reduce-scatter sends each other host only the rows of that host's DP group, the only
# rows its output transport (group_transport) passes on: half the cross-host bytes. The same sums.
SHARED_GROUP_HOST_PLAIN = True  # plain B32-B128
SHARED_GROUP_HOST_VERIFY = True  # the B16x4, B24x4, B32x4, B48x4 and B64x4 verifies
SHARED_GROUP_HOST_SHAPES = (((32, 1), (64, 1), (96, 1), (128, 1)) if SHARED_GROUP_HOST_PLAIN else ()) + (
    ((16, 4), (24, 4), (32, 4), (48, 4), (64, 4)) if SHARED_GROUP_HOST_VERIFY else ())
# Attention DP2 shapes (as above) without the overlapped shared reduction whose shared-expert reduce-scatter still finishes its in-host
# sum and starts its cross-host exchange from the expert stream's polls, off the routed tail (moe's poll_shared_reduction).
SHARED_POLLED_PLAIN = False  # plain B32
SHARED_POLLED_VERIFY = True  # the B16x4, B24x4 and B32x4 verifies
SHARED_POLLED_SHAPES = (((32, 1),) if SHARED_POLLED_PLAIN else ()) + (((16, 4), (24, 4), (32, 4)) if SHARED_POLLED_VERIFY else ())
# Attention DP2 shapes (as above) whose MoE runs the expert stream, the latent-up copy start and the routed reduction's first sends
# in one region (moe's routed_send_in_expert_region).
ROUTED_SEND_IN_EXPERT_REGION = True
ROUTED_SEND_REGION_SHAPES = ((32, 1), (64, 1), (96, 1), (128, 1), (32, 4)) if ROUTED_SEND_IN_EXPERT_REGION else ()
# Plain DP2 B48 too (it forms by the B64 shape, stack's compile_size); off: the region made its step slower.
ROUTED_SEND_REGION_PLAIN48 = False
# Attention DP2 shapes (as above) whose routed reduce-scatter sends each group of ROUTED_SEND_GROUP_TOKENS tokens to its lane from inside
# the expert stream, once the group's last local expert has been accumulated (moe's early_routed_sends), instead of every shard after it.
EARLY_ROUTED_SEND_SHAPES = ((8, 4), (16, 4), (24, 4), (32, 4))
# 4 tokens are 7 whole BF16 transport tiles (4 x 28 rows of 128): a group's encode is the same bits as at its place in the whole shard.
ROUTED_SEND_GROUP_TOKENS = 4
# Early-send shapes (as above) whose routed tail runs by those token groups (moe's routed_tail_by_groups): each group's in-host sum,
# cross-host exchange, final sum and gather sends start once its own partials have landed, not once the lane's whole shard has.
ROUTED_TAIL_BY_GROUPS_SHAPES = ((16, 4), (24, 4), (32, 4))
ROUTED_TAIL_MAX_GROUPS = 4  # groups a lane holds at most (B32x4: 16 tokens a lane); one semaphore each per stage
# Grouped-tail shapes (as above) whose gathered rows are stored by word strides (_store_wire_rows_f32) instead of the reshape decode:
# the same bits, no row-to-lane relayout between the last group's landing and the latent-up.
ROUTED_TAIL_WORD_STORE_SHAPES = ((16, 4), (24, 4))
assert set(ROUTED_TAIL_WORD_STORE_SHAPES) <= set(ROUTED_TAIL_BY_GROUPS_SHAPES), "the word store acts only in the grouped tail"
# Attention DP2 verifies (as above) whose expert stream runs the staged latent gather's stage 3 at the first setup checkpoint where all
# its sources' receives have landed, not only after the visit order (moe's poll_latent_stage_three; routed_expert_stream's advance_latent_ready).
LATENT_STAGE_THREE_POLLED_SHAPES = ((16, 4), (24, 4), (32, 4), (48, 4), (64, 4))
# Attention DP2 verifies (as above) whose two-hop attention-output reduction runs as _reduce_attention_output_in_parts: wires
# staged tile-major (a column tile's rows are adjacent: no row-to-lane relayout) in ATTENTION_OUTPUT_COLUMN_PARTS column parts. The same sums.
# A shape added here must leave the second part's semaphores to it while it reduces (ATTENTION_OUTPUT_PART_SEMAPHORES).
# ATTENTION_OUTPUT_OWN_ROWS_SHAPES takes precedence.
ATTENTION_OUTPUT_PARTS_SHAPES = ((24, 4), (32, 4), (48, 4))
ATTENTION_OUTPUT_COLUMN_PARTS = 2
# Of those, the verifies whose reduction runs in more column parts, by shape, the parts past
# ATTENTION_OUTPUT_PART_SEMAPHORES' on semaphores of their own (AttentionCommunicationWorkspace.output_part_semaphores):
# less of the host and pair exchanges is left after the reduce-scatter's last part lands. The same sums.
ATTENTION_OUTPUT_DEEP_PARTS = {(32, 4): 4, (48, 4): 7}
# Of those, the verifies of MOE_INPUT_TILES_AS_MIXED_SHAPES whose reduction finishes each pair's first 16 held rows (one
# BF16 row tile) in those parts before its other rows, which follow in this many column parts, by shape; the
# post-attention mixture mixes, normalizes and sends the first rows while the others are reduced. The same sums.
ATTENTION_OUTPUT_TAIL_PARTS = {(48, 4): 2}
# Of those and of ATTENTION_OUTPUT_BY_CORE_SHAPES' column chunks, the verifies whose products with the peer lane's
# shards are taken part by part (chunk by chunk), each part's columns projected shortly before its wires leave, so a
# part's reduce-scatter crosses while later parts are projected. Products of whole 256-column blocks keep the whole
# product's MXU passes: the same sums.
ATTENTION_OUTPUT_PEER_BY_PART_SHAPES = ((32, 4), (48, 4), (64, 4))
# Of those and of ATTENTION_OUTPUT_BY_CORE_SHAPES' column chunks, the verifies whose sums wait only for each hop's
# receives, and for this rank's sends once the reduction is done: a rank whose peers' bytes have landed sums and sends
# the next hop without its own sends' flight.
ATTENTION_OUTPUT_DEFERRED_SEND_SHAPES = ((32, 4), (48, 4), (64, 4))
# Attention DP2 verifies (as above, pair split) whose attention-output reduction delivers each core of a pair only the held rows it
# sends (core 0 rows 0 .. pair_split_row - 1, core 1 the rest), both column halves, as plain DP2's single owners get theirs: no pair
# exchange after the host hop. A core keeps only its own rows' residual current; the aux capture and the final gather take the other
# core's rows from it (_gather_dp_moe_rows' own_split). The same sums in the same order. Instead of ATTENTION_OUTPUT_PARTS_SHAPES.
ATTENTION_OUTPUT_OWN_ROWS_SHAPES = ((16, 4), (24, 4))
# Own-row shapes (as above) whose reduction runs in this many row parts a core (_OwnRowPartsReduction): every part's
# reduce-scatter leaves at once and its host exchange as it lands, and the post-attention mixture adds, mixes and sends
# each part's rows (its whole eight-row tile mixed again, only its rows kept) once that part's host exchange lands,
# under the later parts' exchanges. The same sums in the same order; a part is whole two-row MoE-input pieces.
ATTENTION_OUTPUT_ROW_PARTS = {(16, 4): 2, (24, 4): 2}
# Attention DP2 verifies whose attention output projection, once its last dot has read its weights, releases the
# attention weights' arena range (which starts the router's 7 MiB copy) and starts the MoE prepare copies, before its
# reduction's exchanges instead of after the attention phase: those loads run under the exchanges, not between them and
# the held rows' router scores. The same copies, earlier.
ATTENTION_RELEASE_IN_PROJECTION_SHAPES = ((2, 8), (4, 4), (8, 4), (16, 4), (24, 4), (32, 4))
# Attention DP2 shapes (as above) whose unchunked forwarding routed tail runs its first stages block by block from the expert stream's
# visits (moe's in_stream_routed_tail; the stream's region still ends at the stream, unlike ROUTED_SEND_REGION_SHAPES): once a block's
# rows have no local expert left to visit, its encode and die-to-die send; once the sibling's block has landed, its pair sum and
# chip-to-chip send.
IN_STREAM_ROUTED_TAIL_SHAPES = ((48, 4), (64, 4))
IN_STREAM_TAIL_TOKENS = 16  # rows of one block: a multiple of 16, whole BF16 tiles of the column-tile-major shard
# Rows of one block of a lane whose tokens are not whole IN_STREAM_TAIL_TOKENS blocks (B48x4: 24): a block's rows of two column tiles
# share one BF16 tile, so its shard rows are whole FP32 tiles (moe's paired_tail_units).
IN_STREAM_TAIL_PAIRED_TOKENS = 8
IN_STREAM_TAIL_SEMAPHORE = 16  # receive_semaphores[16 + ...]: one per die-to-die block from the sibling (moe's tail_unit_receive)
# In-stream tail shapes (as above) whose tail after the stream also runs by blocks, in arrival order (moe's tail_by_units): a block's host
# sum and cross-host sends once its pair sums have landed, its final sum and gather sends once the four host sums have, not once the
# lane's whole shard has. Their blocks take 2 receive semaphores more each, and the gather one a sending offset (communication_scratch).
IN_STREAM_TAIL_BY_UNITS_SHAPES = ((48, 4), (64, 4))
# Attention DP2 shapes (as above) whose router picks its routes by sorted lane lists (moe's sorted_route_picks); plain B256 and B128
# lack the VMEM for the sort's spills (13 KiB and 179 KiB over at AOT).
SORTED_ROUTE_PICK_SHAPES = ((96, 1),)
# Plain attention DP2 batch sizes whose MoE projects and starts the latent gather while the router's score halves cross the chip (moe's
# overlap_router_latent), not before the router's dot: the latent dot fills the score exchange's wait.
# Not B48: its direct (unstaged) latent gather then starts a router dot later and its wait surfaced (+72 us/step);
# not B96: its staged gather's host stage runs after selection 6 and the overlap cost its step ~20-50 us.
OVERLAP_ROUTER_LATENT_PLAIN_DP2 = (32, 64)
# Plain attention DP2 batch sizes whose MoE runs the shared expert's projections inside the router's top-k loop (moe's
# shared_during_routing): its MXU work fills the picks' vector-bound chain instead of running between the routing and the expert stream.
# Not B64: there the router's latent overlap fills the same window, and the two together cost ~100 us/step against the overlap alone.
SHARED_DURING_ROUTING_PLAIN_DP2 = (32, 48)
# The same at these attention DP2 verifies (requests, rows per sequence); B2x8-B8x4 also overlap the router's latent, as B64 would.
SHARED_DURING_ROUTING_VERIFY_DP2 = ((2, 8), (4, 4), (8, 4), (16, 4), (24, 4), (32, 4))
# Of those, the verifies whose shared expert starts after this route selection instead of the seventh (moe's shared_selection): the
# 16-row picks wait on their lane reductions and leave the vector units idle from the first pick.
SHARED_EARLY_SELECTION_SHAPES = ((2, 8), (4, 4))
SHARED_EARLY_SELECTION = 3
# Of those, the verifies (whole, unsharded shared outputs) whose shared down projection runs after the routing (moe's
# shared_down_after_routing): its copy's wait inside the top-k loop kept the scheduler from placing the gate/up dot among the picks.
SHARED_DOWN_AFTER_ROUTING_SHAPES = ((2, 8), (4, 4), (8, 4), (16, 4), (24, 4))
# Attention DP2 verifies (requests, rows per sequence) whose router picks from each lane's seven scores ordered once
# (moe's lane_order_picks, _pick_routes_by_lane_order) instead of recomputing every lane's maximum each pick.
# Without hot-expert replicas B32x4's router takes the lane vectors below.
LANE_ORDER_PICK_SHAPES = ((24, 4), (32, 4), (48, 4))
# Attention DP2 verifies whose router picks its routes as lane vectors (moe's lane_vector_picks, _pick_routes_as_lanes) and takes
# its local routes from them all at once, transposed (_local_routes_from_lanes); before the two forms above.
LANE_VECTOR_PICK_SHAPES = ((32, 4), (64, 4))
# Attention DP2 verifies (requests, rows per sequence) whose rank pairs route their own held rows inside the MoE-input gather's
# window and gather the routes (_HeldRowRoutes), instead of routing every row after the gather's last piece.
# Not B32x4: it leaves less than 1 MiB of VMEM at serving table pages.
ROUTE_IN_GATHER_SHAPES = ((8, 4), (16, 4), (24, 4))
# ROUTE_IN_GATHER_SHAPES whose local routes are derived with the tokens on lanes, in the rows moe stores
# (_HeldRowRoutes.local_route_rows), instead of selection by selection with a column per token.
TOKENS_ON_LANES_ROUTE_SHAPES: tuple[tuple[int, int], ...] = ()
# 1: their held rows' router projection runs before the gather forwards the other DP group's pieces (its MXU time under the
# pieces' first hop, the forwards later by up to that); 0: after the forwards, with the picks.
HELD_ROUTE_SCORES_BEFORE_FORWARDS = 1
# Attention DP2 shapes (requests, rows per sequence) whose KDA state stream rolls four row-chunk buffers, reading three chunks ahead
# instead of two (KdaStateStream's deep_ring): at plain B96 the second held shard's shorter recurrence chunks outrun the two-ahead reads;
# plain B128 takes the same ring.
KDA_STATE_DEEP_RING_SHAPES = ((96, 1), (128, 1), (4, 8))


# The new routed expert stream (KernelConfig.routed_expert_stream) replaces Kimi's expert loop. Over the repacked weight layout
# (KernelConfig.routed_expert_repacked; not in the aggregate engine, whose prefill shares the native arrays): expert_gu (E, 2, 480, 768) and expert_down (E, 104, 3584)
# carry their own scales and expert_gus / expert_ds are placeholders; the stream of routed_expert_stream.py replaces Kimi's expert loop.
ROUTED_EXPERT_STREAM = _config().routed_expert_stream
ROUTED_EXPERT_REPACKED = _config().routed_expert_repacked
ROUTED_EXPERT_SLOTS = _config().routed_expert_slots  # expert ring slots (VMEM) of the repacked layout
# The routed expert arrays' replica slots a core (KernelConfig.routed_expert_replica_shapes; 0: off).
EXPERT_REPLICA_SLOTS = expert_replicas.slots()
# The aggregate engine's stream over the native layout runs from this many rows; at 8 rows (B1x8, B2x4) Kimi's loop with its
# one-sequence forms is as fast or faster (B1x8 7.64 against 7.93 ms, B2x4 8.44 against 8.45).
NATIVE_STREAM_MIN_ROWS = 16
# The aggregate engine's B4x4 and B2x8 verifies with the native-layout stream: the stream's early setup and the router's
# latent overlap (B3 10.41 -> 10.29 ms, B4 11.15 -> 11.02, B2x8 10.21 -> 10.09, tokens unchanged; at B8x4 early setup costs
# 0.12 ms).
NATIVE_STREAM_EARLY_SHAPES = ((4, 4), (2, 8))


def _routed_stream(rows):
    """Whether a program of ``rows`` rows runs the new routed expert stream (Kimi's loop otherwise)."""
    return ROUTED_EXPERT_STREAM and (ROUTED_EXPERT_REPACKED or rows >= NATIVE_STREAM_MIN_ROWS)


def _loop_shape(rows, cols, stream):
    """Shape of a Kimi expert-loop scratch buffer (accumulators, compact sources); the new routed expert stream does not use them."""
    return (8, 128) if stream else (rows, cols)


def _expert_dims(gate_up_shape, down_shape):
    """(expert_input_size, expert_width) of an expert weight family's per-layer shapes."""
    if ROUTED_EXPERT_REPACKED:
        return routed_expert_layout.K, routed_expert_layout.NSL * routed_expert_layout.WS
    return gate_up_shape[1] * 8, down_shape[1] * 8


def _phase(name):
    import contextlib

    return jax.named_scope(name) if PHASE_SCOPES else contextlib.nullcontext()


def _phase_start(name):
    scope = _phase(name)
    scope.__enter__()
    return scope


def _phase_end(scope):
    scope.__exit__(None, None, None)


def _scoped(name):
    """Decorator form of _phase for pl.when bodies."""
    def wrap(function):
        @functools.wraps(function)
        def scoped(*args, **kwargs):
            with _phase(name):
                return function(*args, **kwargs)
        return scoped
    return wrap


# Largest supported decode batch; SCATTER_BATCHES lists the token-scatter batches.
MAX_BATCH = 256
# DCP32 verify shapes (rows, rows per sequence) whose stack takes each embedding row from its owner (exchanged under the
# first weight loads) instead of an XLA TP sum of the gathered rows; B1x8 always does (one_sequence_of_eight).
EMBEDDING_OWNER_SHAPES = ((16, 4), (16, 8))
# Kimi-K3.1's attention DP2 plain decode also compiles B48 and B80
# (decode_ops.DSA_DP2_BATCH_SIZES), with the forms of B64 and B96 where
# their rows allow them, and its B48x4 verify 192 rows.
DP2_PLAIN_BATCHES = (48, 80, 192, 256) if _config().attention_dp == 2 else ()
SCATTER_BATCHES = tuple(sorted({8, 12, 16, 20, 24, 28, 32, 64, 96, 128, 256, *DP2_PLAIN_BATCHES}))


def _bf16_rows_view(ref, rows, width):
    ref = ref.bitcast(jnp.bfloat16)
    return pool_alias.types.TransformedRef(
        ref.ref,
        (*ref.transforms, _PaddedBf16Rows((rows, width))),
    )


def _dot(x, w):
    batch_size = x.shape[0]
    if not 1 <= batch_size <= MAX_BATCH:
        raise ValueError(f"_dot supports 1 to {MAX_BATCH} rows")
    if batch_size == 1:
        # B1 broadcasts into one 16-row tile instead of zero-padding.
        tiled_x = jnp.broadcast_to(x, (16, x.shape[-1]))
    elif batch_size % 16:
        # Whole native 16-row MXU tiles.
        tiled_x = jnp.pad(x, ((0, -batch_size % 16), (0, 0)))
    else:
        tiled_x = x
    return jax.lax.dot_general(
        tiled_x,
        w,
        (((1,), (0,)), ((), ())),
        preferred_element_type=jnp.float32,
    )[:batch_size]


def _attention_scores(queries, keys):
    """Multiply partial query rows by a transposed key tile in FP32."""
    row_count = queries.shape[0]
    padded_queries = jnp.pad(queries, ((0, -row_count % 16), (0, 0)))
    return jax.lax.dot_general(
        padded_queries,
        keys,
        (((1,), (1,)), ((), ())),
        preferred_element_type=jnp.float32,
    )[:row_count]


def _gated_activation(gate, value):
    """Kimi K3 shared/routed expert activation, rounded to BF16."""
    return (
        4
        * jnp.tanh(gate / 4)
        * jax.nn.sigmoid(gate)
        * 25
        * jnp.tanh(value / 25)
    ).astype(jnp.bfloat16)


# Lane picks whose winning parts share one lane sum: 3 bits a pick keep 8 picks under
# FP32's 2**24 exact-integer bound.
LANE_PICKS_PER_PART_SUM = 8
# Largest routed batch whose router takes lane picks; past it the argmax over the VMEM scores
# measured faster on tpu7x (plain B96 and the B32x4 verify's 128 rows), and the sorted lane
# picks (_pick_routes_by_sorted_lanes, SORTED_ROUTE_PICK_SHAPES) take fewer static bundles.
LANE_PICK_MAX_ROWS = 64


def _pick_routes_by_lane(scores_vmem, probabilities, selected_expert_count, after_selection, final_parts=None):
    """``_route_hidden_states``'s top-k with the 896 scores in registers, one 128-lane vreg
    per part: a list of (expert ids, probabilities), one entry a pick.

    Each pick's mask comes from the winning lane and part, so no lane permute or score
    store sits between two picks. The parts meet in the tree Mosaic lowers ``jnp.argmax``
    over seven parts to, ties to the first operand, then one argmax over the lanes, so the
    picks and their ties are the same (that lowering's ties, on tpu7x: a tie of parts 3 and
    1 keeps part 3; the jnp.argmax path is the reference). A pick takes two lane
    reductions, its argmax and its probability; its part (3 bits at the pick's offset in a
    group of LANE_PICKS_PER_PART_SUM) shares one exact FP32 lane sum with the rest of its
    group. The probability is read through the pick's part masks rather than carried
    through the tree: a third value in every tree node spills at 64 rows and more.
    ``final_parts`` (a list): receives the seven parts after the picks (-inf where picked).
    """
    part_count = 7
    parts = [scores_vmem[:, pl.ds(k * 128, 128)] for k in range(part_count)]
    probability_parts = [probabilities[:, k * 128:(k + 1) * 128] for k in range(part_count)]
    lane = jax.lax.broadcasted_iota(jnp.int32, parts[0].shape, 1)

    def pick(x, y):  # (score, part code) of the higher score, x on a tie
        take = x[0] >= y[0]
        return tuple(jnp.where(take, a, b) for a, b in zip(x, y, strict=True))

    routes, group_lanes, group_probabilities = [], [], []
    part_codes = jnp.zeros(lane.shape, jnp.float32)
    for selection in range(selected_expert_count):
        scale = float(8 ** len(group_lanes))
        candidates = [(parts[k], jnp.full(lane.shape, k * scale, jnp.float32)) for k in range(part_count)]
        first = pick(candidates[0], candidates[3])
        second = pick(candidates[1], candidates[4])
        third = pick(candidates[2], candidates[5])
        first = pick(first, candidates[6])
        first = pick(first, second)
        best, best_code = pick(first, third)
        winning_lane = jnp.argmax(best, axis=1).astype(jnp.int32)
        hit = lane == winning_lane[:, None]
        masks = [hit & (best_code == k * scale) for k in range(part_count)]
        parts = [jnp.where(mask, -jnp.inf, part) for mask, part in zip(masks, parts, strict=True)]
        group_probabilities.append(
            jnp.sum(
                functools.reduce(
                    jnp.add,
                    [jnp.where(mask, part, 0.0) for mask, part in zip(masks, probability_parts, strict=True)],
                ),
                axis=1,
            )
        )
        part_codes += jnp.where(hit, best_code, 0.0)
        group_lanes.append(winning_lane)
        if len(group_lanes) == LANE_PICKS_PER_PART_SUM or selection == selected_expert_count - 1:
            codes = jnp.sum(part_codes, axis=1).astype(jnp.int32)
            routes += [
                (((codes >> 3 * offset) & 7) * 128 + pick_lane, probability)
                for offset, (pick_lane, probability) in enumerate(zip(group_lanes, group_probabilities))
            ]
            group_lanes, group_probabilities = [], []
            part_codes = jnp.zeros(lane.shape, jnp.float32)
        after_selection(selection)
    if final_parts is not None:
        final_parts.extend(parts)
    return routes


# The order in which _route_hidden_states's argmax tree breaks ties between its seven
# 128-expert parts: the first part listed wins.
PART_TIE_ORDER = (0, 3, 6, 1, 4, 2, 5)


def _sorted_lane_lists(scores_vmem):
    """Each lane's seven (score, part) pairs, ordered by a stable odd-even transposition sort:
    descending score, ties in PART_TIE_ORDER. Returns the seven score levels, head first, and
    one int32 of the parts' 3-bit codes, the head's in bits 29..31 and each next one 3 bits lower."""
    part_count = len(PART_TIE_ORDER)
    rows = scores_vmem.shape[0]
    levels = [(scores_vmem[:, pl.ds(k * 128, 128)], jnp.full((rows, 128), k, jnp.int32)) for k in PART_TIE_ORDER]
    for sort_round in range(part_count):
        for upper in range(sort_round % 2, part_count - 1, 2):
            high, low = levels[upper], levels[upper + 1]
            swap = low[0] > high[0]  # strict: equal scores keep their order
            levels[upper] = tuple(jnp.where(swap, b, a) for a, b in zip(high, low, strict=True))
            levels[upper + 1] = tuple(jnp.where(swap, a, b) for a, b in zip(high, low, strict=True))
    scores = [score for score, _ in levels]
    parts = functools.reduce(jnp.bitwise_or, [part << 29 - 3 * depth for depth, (_, part) in enumerate(levels)])
    return scores, parts


def _pick_routes_by_sorted_lanes(scores_vmem, probabilities, selected_expert_count, after_selection):
    """``_route_hidden_states``'s top-k with each lane's seven scores sorted once: a list of
    (expert ids, probabilities), one entry a pick.

    A stable odd-even transposition sort orders each lane's (score, part) pairs by
    descending score, ties in PART_TIE_ORDER, so a lane's head is the argmax tree's per-lane
    best. A pick is the argmax over the heads, after which the winning lane's list moves up
    one place; the picks and their ties are the argmax path's. The parts ride in one word of
    3-bit codes, head in the top bits. A pick's probability is its head part's, read by a
    select over the seven probability parts; as in ``_pick_routes_by_lane``, the parts of
    LANE_PICKS_PER_PART_SUM picks share one exact FP32 lane sum. A pick no longer rereads,
    masks and stores all seven score parts. Equal to the argmax path on rows with at least
    selected_expert_count finite scores, which a sigmoid plus a finite bias always gives.
    """
    part_count = len(PART_TIE_ORDER)
    lane = jax.lax.broadcasted_iota(jnp.int32, (scores_vmem.shape[0], 128), 1)
    scores, parts = _sorted_lane_lists(scores_vmem)

    def head_probabilities():
        candidates = [probabilities[:, k * 128:(k + 1) * 128] for k in range(part_count)]
        for bit in (2, 1, 0):
            take_high = (parts << 2 - bit) < 0  # the head code's bit, moved to the sign bit
            half = (len(candidates) + 1) // 2
            candidates = [
                jnp.where(take_high, candidates[i + half], candidates[i]) if i + half < len(candidates) else candidates[i]
                for i in range(half)
            ]
        return candidates[0]

    routes, group_lanes, group_probabilities = [], [], []
    group_parts = jnp.zeros(lane.shape, jnp.int32)
    for selection in range(selected_expert_count):
        winning_lane = jnp.argmax(scores[0], axis=1).astype(jnp.int32)
        hit = lane == winning_lane[:, None]
        head_parts = jax.lax.shift_right_logical(parts, 29)
        group_parts |= jnp.where(hit, head_parts << 3 * len(group_lanes), 0)
        group_probabilities.append(jnp.sum(jnp.where(hit, head_probabilities(), 0.0), axis=1))
        group_lanes.append(winning_lane)
        if len(group_lanes) == LANE_PICKS_PER_PART_SUM or selection == selected_expert_count - 1:
            codes = jnp.sum(group_parts.astype(jnp.float32), axis=1).astype(jnp.int32)
            routes += [
                (((codes >> 3 * offset) & 7) * 128 + pick_lane, probability)
                for offset, (pick_lane, probability) in enumerate(zip(group_lanes, group_probabilities))
            ]
            group_lanes, group_probabilities = [], []
            group_parts = jnp.zeros(lane.shape, jnp.int32)
        # The picks after this one read at most the first selected_expert_count - 1 - selection places.
        live_places = min(part_count, selected_expert_count - 1 - selection)
        for depth in range(live_places):
            scores[depth] = jnp.where(hit, scores[depth + 1] if depth + 1 < part_count else -jnp.inf, scores[depth])
        if live_places:
            parts = jnp.where(hit, parts << 3, parts)
        after_selection(selection)
    return routes


# The order in which the pick tree of _route_hidden_states keeps one of two equal scores of one lane: parts 0, 3 and 6, then
# 1 and 4, then 2 and 5 (the tree's first operands first).
PICK_TIE_PART_ORDER = (0, 3, 6, 1, 4, 2, 5)


def _pick_routes_by_lane_order(scores_vmem, probabilities, selected_expert_count, after_selection, picked=None):
    """``_pick_routes_by_lane``'s picks from each lane's seven scores ordered once.

    Every lane ranks its seven parts once (higher score first, ties in
    PICK_TIE_PART_ORDER: the order the pick tree keeps them in) and packs the
    parts in that order, three bits each, into one int32. A pick selects every
    lane's next part by its low three bits, so the lane maxima are the pick
    tree's values exactly and feed the same 128-lane argmax; the winning lane
    drops its part by a 3-bit shift. No pick recomputes a lane's maximum, masks
    a score or stores one, as the row-major picks do for all seven parts of
    every lane. ``picked`` (a list): receives the seven parts' masks of the
    picked experts.
    """
    part_count = len(PICK_TIE_PART_ORDER)
    scores = [scores_vmem[:, pl.ds(part * 128, 128)] for part in range(part_count)]
    probability_parts = [probabilities[:, part * 128:(part + 1) * 128] for part in range(part_count)]
    lane = jax.lax.broadcasted_iota(jnp.int32, scores[0].shape, 1)
    # A part comes before every part after it in PICK_TIE_PART_ORDER whose score is not higher.
    ranks = [jnp.full(lane.shape, part_count - 1 - i, jnp.int32) for i in range(part_count)]
    for i, first_part in enumerate(PICK_TIE_PART_ORDER):
        for j in range(i + 1, part_count):
            first = (scores[first_part] >= scores[PICK_TIE_PART_ORDER[j]]).astype(jnp.int32)
            ranks[i] -= first
            ranks[j] += first
    # Bits 3r..3r+2: the part of rank r; the 7 above the seventh selects no part (-inf).
    order = functools.reduce(
        jnp.bitwise_or,
        [jnp.left_shift(jnp.int32(part), 3 * rank) for part, rank in zip(PICK_TIE_PART_ORDER, ranks, strict=True)],
        jnp.full(lane.shape, part_count << 3 * part_count, jnp.int32),
    )

    def choose(values, bits, unused):  # values[part] of every lane's next part
        level = [*values, unused]
        for bit in bits:
            level = [jnp.where(bit, level[k + 1], level[k]) for k in range(0, len(level), 2)]
        return level[0]

    routes, group_lanes, group_probabilities = [], [], []
    part_codes = jnp.zeros(lane.shape, jnp.float32)
    for selection in range(selected_expert_count):
        scale = float(8 ** len(group_lanes))
        bits = [(order & (1 << b)) != 0 for b in range(3)]
        winning_lane = jnp.argmax(choose(scores, bits, -jnp.inf), axis=1).astype(jnp.int32)
        hit = lane == winning_lane[:, None]
        group_probabilities.append(jnp.sum(jnp.where(hit, choose(probability_parts, bits, 0.0), 0.0), axis=1))
        part_codes += jnp.where(hit, (order & 7).astype(jnp.float32) * scale, 0.0)
        order = jnp.where(hit, order >> 3, order)
        group_lanes.append(winning_lane)
        if len(group_lanes) == LANE_PICKS_PER_PART_SUM or selection == selected_expert_count - 1:
            codes = jnp.sum(part_codes, axis=1).astype(jnp.int32)
            routes += [
                (((codes >> 3 * offset) & 7) * 128 + pick_lane, probability)
                for offset, (pick_lane, probability) in enumerate(zip(group_lanes, group_probabilities))
            ]
            group_lanes, group_probabilities = [], []
            part_codes = jnp.zeros(lane.shape, jnp.float32)
        after_selection(selection)
    if picked is not None:
        # After c picks a lane's order lies in [7, 8) << 3 (7 - c), so its part of rank r was picked iff r < c.
        rank_of = dict(zip(PICK_TIE_PART_ORDER, ranks, strict=True))
        picked.extend(
            order < jnp.left_shift(jnp.int32(7), 3 * (part_count - rank_of[part])) for part in range(part_count)
        )
    return routes


def _pick_routes_as_lanes(scores_vmem, probabilities, selected_expert_count, after_selection):
    """``_pick_routes_by_sorted_lanes``'s picks as lane vectors: (expert ids int32, probabilities
    FP32), each [batch, 128] with pick j in lane j and zeros past the last pick.

    The picks are made as there, but a pick only writes its winning lane into its own lane of
    one vector (and its head part into the group's exact FP32 lane sum); it selects no
    probability. After the picks, each part's probabilities are gathered once at every pick's
    lane and the pick's part selects among the seven, so no pick rereads the probability parts.
    """
    lane = jax.lax.broadcasted_iota(jnp.int32, (scores_vmem.shape[0], 128), 1)
    scores, parts = _sorted_lane_lists(scores_vmem)
    part_count = len(scores)
    pick_lanes = jnp.zeros(lane.shape, jnp.int32)
    pick_parts = jnp.zeros(lane.shape, jnp.int32)
    group_parts = jnp.zeros(lane.shape, jnp.int32)
    group_first = 0
    for selection in range(selected_expert_count):
        winning_lane = jnp.argmax(scores[0], axis=1).astype(jnp.int32)
        hit = lane == winning_lane[:, None]
        pick_lanes = jnp.where(lane == selection, winning_lane[:, None], pick_lanes)
        head_parts = jax.lax.shift_right_logical(parts, 29)
        group_parts |= jnp.where(hit, head_parts << 3 * (selection - group_first), 0)
        if selection - group_first + 1 == LANE_PICKS_PER_PART_SUM or selection == selected_expert_count - 1:
            codes = jnp.sum(group_parts.astype(jnp.float32), axis=1).astype(jnp.int32)
            in_group = (lane >= group_first) & (lane <= selection)
            offset = 3 * ((lane - group_first) & (LANE_PICKS_PER_PART_SUM - 1))
            pick_parts = jnp.where(in_group, (codes[:, None] >> offset) & 7, pick_parts)
            group_parts = jnp.zeros(lane.shape, jnp.int32)
            group_first = selection + 1
        # The picks after this one read at most the first selected_expert_count - 1 - selection places.
        live_places = min(part_count, selected_expert_count - 1 - selection)
        for depth in range(live_places):
            scores[depth] = jnp.where(hit, scores[depth + 1] if depth + 1 < part_count else -jnp.inf, scores[depth])
        if live_places:
            parts = jnp.where(hit, parts << 3, parts)
        after_selection(selection)

    candidates = [
        jnp.take_along_axis(
            probabilities[:, k * 128:(k + 1) * 128], pick_lanes, axis=1,
            mode="promise_in_bounds", wrap_negative_indices=False,
        )
        for k in range(part_count)
    ]
    for bit in (2, 1, 0):  # the part's bits, high first, halve the candidates
        take_high = (pick_parts & (1 << bit)) != 0
        half = (len(candidates) + 1) // 2
        candidates = [
            jnp.where(take_high, candidates[i + half], candidates[i]) if i + half < len(candidates) else candidates[i]
            for i in range(half)
        ]
    picked = lane < selected_expert_count
    return jnp.where(picked, pick_parts * 128 + pick_lanes, 0), jnp.where(picked, candidates[0], 0.0)


def _local_routes_from_lanes(experts, probabilities, selected_expert_count, first_local_expert, local_expert_count,
                             live_rows):
    """``_route_hidden_states``'s outputs from lane vectors of picks (``_pick_routes_as_lanes``).

    The picks are transposed to one sublane each with the rows along the lanes, and the per-pick
    loop of the other pickers runs there: a row's local picks fill its slots in pick order, and
    the probability total adds every pick in pick order. Its [picks, rows] vectors hold an
    eighth of the vregs of the row-major [rows, picks] ones.
    """
    rows = experts.shape[0]
    local_experts = experts.T[:selected_expert_count] - first_local_expert
    picked = probabilities.T[:selected_expert_count]
    owned = (local_experts >= 0) & (local_experts < local_expert_count)
    if live_rows is not None:
        owned &= live_rows[None, :]
    owned = owned.astype(jnp.int32)
    slots = jax.lax.broadcasted_iota(jnp.int32, local_experts.shape, 0)
    route_counts = jnp.zeros((1, rows), jnp.int32)
    probability_totals = jnp.zeros((1, rows), jnp.float32)
    selected_experts = jnp.zeros(local_experts.shape, jnp.int32)
    selected_probabilities = jnp.zeros(local_experts.shape, jnp.float32)
    for selection in range(selected_expert_count):
        destination = (owned[selection:selection + 1] != 0) & (slots == route_counts)
        selected_experts = jnp.where(destination, local_experts[selection:selection + 1], selected_experts)
        selected_probabilities = jnp.where(destination, picked[selection:selection + 1], selected_probabilities)
        route_counts = route_counts + owned[selection:selection + 1]
        probability_totals = probability_totals + picked[selection:selection + 1]

    if live_rows is not None:
        probability_totals = jnp.where(live_rows[None, :], probability_totals, 1.0)

    def by_row(values):  # [1, rows] -> [rows]
        return jnp.broadcast_to(values, (8, rows)).T[:, 0]

    return selected_experts.T, selected_probabilities.T, by_row(route_counts), by_row(probability_totals)


def _route_hidden_states(
    hidden_states,
    routing_projection_vmem,
    routing_bias_ref,
    routing_scores_vmem,
    send_semaphore,
    receive_semaphore,
    *,
    selected_expert_count,
    local_expert_count,
    expert_tensor_parallel,
    on_local_selection,
    after_selection,
    after_scores=None,
    after_score_send=None,
    live_rows=None,
    lane_picks=False,
    sorted_lane_picks=False,
    lane_order_picks=False,
    replicas=0,
    lane_vector_picks=False,
):
    """Project and select local expert routes through one shared B1/B2 path.

    ``routing_scores_vmem`` is [batch_size, 1024]. Paired ranks exchange their
    512-score halves directly in that padded workspace, then every top-k
    iteration advances all batch rows together. Selected local routes are
    returned as [batch_size, top_k] values for scalar SMEM materialization by
    the caller. ``lane_picks``: the picks of ``_pick_routes_by_lane``, all made
    before the first ``on_local_selection``; ``sorted_lane_picks``: the same with
    ``_pick_routes_by_sorted_lanes``; ``lane_order_picks``: those of
    ``_pick_routes_by_lane_order``, likewise (before both); ``lane_vector_picks``:
    those of ``_pick_routes_as_lanes``, the routes taken from them all at once, with
    no ``on_local_selection`` (before all; not with ``replicas``). ``replicas``
    (expert_replicas, 0: off): the routes cover only the non-hot local experts, and a
    fifth result holds this core's hot routes (``expert_replicas.hot_routes``).
    """
    rank = jax.lax.axis_index("tp")
    batch_size = hidden_states.shape[0]
    expert_count = routing_bias_ref.shape[-1]
    if expert_count != 896 or hidden_states.shape[-1] > 7168:
        raise ValueError("Host-shared router requires 896 expert scores")
    if routing_scores_vmem.shape[-1] != 1024:
        raise ValueError("Routing score workspace must have padded width 1024")

    router_lane = rank % 2
    local_scores = _dot(hidden_states, routing_projection_vmem[0]).reshape(
        batch_size, 512
    )
    # Lane 1's last 128 router columns are padding; in the shared arena they
    # hold stale bytes, so zero their scores.
    column = jax.lax.broadcasted_iota(jnp.int32, local_scores.shape, 1)
    local_scores = jnp.where((router_lane == 0) | (column < 384), local_scores, 0.0)
    score_half = routing_scores_vmem.at[
        :, pl.ds(router_lane * 512, 512)
    ]
    score_half[...] = local_scores
    if after_scores is not None:
        after_scores()  # the router projection is consumed
    copy = tpu.make_async_remote_copy(
        score_half,
        score_half,
        send_semaphore,
        receive_semaphore,
        device_id=(rank ^ 1,),
        device_id_type=pl.DeviceIdType.MESH,
    )
    copy.start()
    if after_score_send is not None:
        after_score_send()
    copy.wait()

    raw_scores = routing_scores_vmem[:, :expert_count]
    uncorrected_probabilities = jax.nn.sigmoid(raw_scores)
    routing_scores_vmem[:, :expert_count] = (
        uncorrected_probabilities + routing_bias_ref[...]
    )
    # Winners are non-negative, so a range check and a subtraction give the
    # same ownership and local id as // and %, without a vector division.
    first_local_expert = rank // expert_tensor_parallel * local_expert_count
    if lane_vector_picks:
        assert not replicas, "lane vector picks take no hot-expert replicas"
        experts, probabilities = _pick_routes_as_lanes(
            routing_scores_vmem, uncorrected_probabilities, selected_expert_count, after_selection
        )
        return _local_routes_from_lanes(
            experts, probabilities, selected_expert_count, first_local_expert, local_expert_count, live_rows
        )
    selected_experts = jnp.zeros(
        (batch_size, selected_expert_count), jnp.int32
    )
    selected_probabilities = jnp.zeros(
        (batch_size, selected_expert_count), jnp.float32
    )
    local_route_counts = jnp.zeros((batch_size,), jnp.int32)
    probability_totals = jnp.zeros((batch_size,), jnp.float32)
    route_slots = jnp.arange(selected_expert_count)[None, :]
    final_parts = [] if replicas else None
    lane_order_masks = [] if replicas else None
    if lane_order_picks:
        lane_routes = _pick_routes_by_lane_order(
            routing_scores_vmem, uncorrected_probabilities, selected_expert_count, after_selection, lane_order_masks
        )
    elif lane_picks:
        lane_routes = _pick_routes_by_lane(
            routing_scores_vmem, uncorrected_probabilities, selected_expert_count, after_selection,
            final_parts,
        )
    elif sorted_lane_picks:
        lane_routes = _pick_routes_by_sorted_lanes(
            routing_scores_vmem, uncorrected_probabilities, selected_expert_count, after_selection
        )
    else:
        lane_routes = None
    owned_expert_count = local_expert_count - replicas  # the hot experts go through the copy choice
    probability_parts = [uncorrected_probabilities[:, k * 128:(k + 1) * 128] for k in range(7)]
    lane = jax.lax.broadcasted_iota(jnp.int32, (batch_size, 128), 1)
    # Only top-k rank is sequential. Every score reduction and ownership
    # operation carries the leading batch dimension with no per-row control.
    for selection in range(selected_expert_count):
        if lane_routes is not None:
            winners, probabilities = lane_routes[selection]
        else:
            parts = [routing_scores_vmem[:, pl.ds(k * 128, 128)] for k in range(len(probability_parts))]

            def pick(x, x_part, y, y_part):
                take = x >= y
                return jnp.where(take, x, y), jnp.where(take, x_part, y_part)

            def part(k):
                return jnp.full(lane.shape, k, jnp.int32)

            # Ties go to the parts in PART_TIE_ORDER; keep the two in step.
            first, first_part = pick(parts[0], part(0), parts[3], part(3))
            second, second_part = pick(parts[1], part(1), parts[4], part(4))
            third, third_part = pick(parts[2], part(2), parts[5], part(5))
            first, first_part = pick(first, first_part, parts[6], part(6))
            first, first_part = pick(first, first_part, second, second_part)
            best, best_part = pick(first, first_part, third, third_part)
            hit = lane == jnp.argmax(best, axis=1).astype(jnp.int32)[:, None]
            masks = [hit & (best_part == k) for k in range(len(parts))]
            parts = [jnp.where(mask, -jnp.inf, part) for mask, part in zip(masks, parts)]
            for k, scores in enumerate(parts):
                routing_scores_vmem[:, pl.ds(k * 128, 128)] = scores
            winners = jnp.sum(jnp.where(hit, best_part * 128 + lane, 0), axis=1)
            probabilities = jnp.sum(
                functools.reduce(jnp.add, [jnp.where(mask, part, 0.0) for mask, part in zip(masks, probability_parts)]),
                axis=1,
            )
        probability_totals += probabilities

        counts_before_selection = local_route_counts
        local_winners = winners - first_local_expert
        owned_locally = (local_winners >= 0) & (local_winners < owned_expert_count)
        if live_rows is not None:
            owned_locally &= live_rows
        destination_mask = (
            owned_locally[:, None]
            & (route_slots == counts_before_selection[:, None])
        )
        selected_experts = jnp.where(
            destination_mask,
            local_winners[:, None],
            selected_experts,
        )
        selected_probabilities = jnp.where(
            destination_mask,
            probabilities[:, None],
            selected_probabilities,
        )
        local_route_counts = (
            counts_before_selection + owned_locally.astype(jnp.int32)
        )
        on_local_selection(
            winners, owned_locally, counts_before_selection, selected_experts
        )
        if lane_routes is None:
            after_selection(selection)

    routes = (
        selected_experts,
        selected_probabilities,
        local_route_counts,
        probability_totals if live_rows is None else jnp.where(live_rows, probability_totals, 1.0),
    )
    if not replicas:
        return routes
    picked = []  # the picks are the -inf scores
    for k in range(7):
        if lane_order_masks:
            picked.append(lane_order_masks[k])
        elif final_parts:
            picked.append(final_parts[k] == -jnp.inf)
        elif lane_routes is not None:  # these picks leave the scores as they were: match the winners
            picked.append(functools.reduce(jnp.logical_or, [winners[:, None] == lane + k * 128 for winners, _ in lane_routes]))
        else:
            picked.append(routing_scores_vmem[:, pl.ds(k * 128, 128)] == -jnp.inf)
    return (*routes, expert_replicas.hot_routes(picked, probability_parts, live_rows, rank // expert_tensor_parallel, replicas))


def _route_owned_rows(
    owned_hidden_ref,
    batch_size,
    routing_projection_vmem,
    routing_bias_ref,
    routing_scores_vmem,
    selection_source_vmem,
    selections_vmem,
    send_semaphores,
    receive_semaphores,
    *,
    selected_expert_count,
    local_expert_count,
    expert_tensor_parallel,
    on_local_selection,
    after_selection,
    after_scores=None,
    live_rows=None,
):
    """``_route_hidden_states`` with the top-k sharded over the local rank pairs.

    Each rank pair scores and selects only the rows it owns
    (``owned_hidden_ref`` [batch / 4, hidden]); the pairs exchange their
    selections (global expert ids and probabilities, one FP32 row per token)
    and every rank derives its local routes from all of them. The per-row
    arithmetic and order are those of the replicated router, so the results
    are identical; only the top-k loop shrinks with the owned rows.
    Uses send/receive semaphores 1..4.
    """
    rank = jax.lax.axis_index("tp")
    rows = owned_hidden_ref.shape[0]
    pair = (rank % 8) // 2
    expert_count = routing_bias_ref.shape[-1]
    if rows * 4 != batch_size or expert_count != 896:
        raise ValueError("Sharded routing needs one row block per local rank pair")

    router_lane = rank % 2
    local_scores = _dot(owned_hidden_ref[...], routing_projection_vmem[0]).reshape(rows, 512)
    # Lane 1's last 128 router columns are padding; in the shared arena they
    # hold stale bytes, so zero their scores.
    column = jax.lax.broadcasted_iota(jnp.int32, local_scores.shape, 1)
    local_scores = jnp.where((router_lane == 0) | (column < 384), local_scores, 0.0)
    score_half = routing_scores_vmem.at[pl.ds(0, rows), pl.ds(router_lane * 512, 512)]
    score_half[...] = local_scores
    if after_scores is not None:
        after_scores()  # the router projection is consumed
    copy = tpu.make_async_remote_copy(
        score_half, score_half, send_semaphores.at[1], receive_semaphores.at[1],
        device_id=(rank ^ 1,), device_id_type=pl.DeviceIdType.MESH,
    )
    copy.start()
    copy.wait()

    scores = routing_scores_vmem.at[pl.ds(0, rows), pl.ds(0, expert_count)]
    uncorrected_probabilities = jax.nn.sigmoid(scores[...])
    scores[...] = uncorrected_probabilities + routing_bias_ref[...]
    expert_ids = jnp.arange(expert_count)[None, :]
    winners_by_slot, probabilities_by_slot = [], []
    probability_totals = jnp.zeros((rows,), jnp.float32)
    for selection in range(selected_expert_count):
        winners = jnp.argmax(scores[...], axis=1).astype(jnp.int32)
        winner_mask = expert_ids == winners[:, None]
        probabilities = jnp.sum(jnp.where(winner_mask, uncorrected_probabilities, 0), axis=1)
        probability_totals += probabilities
        scores[...] = jnp.where(winner_mask, -jnp.inf, scores[...])
        winners_by_slot.append(winners)
        probabilities_by_slot.append(probabilities)
        after_selection(selection)

    # One FP32 row per token: winners (exact small integers), probabilities,
    # the probability total.
    k = selected_expert_count
    selection_source_vmem[...] = jnp.concatenate(
        (
            jnp.stack(winners_by_slot, axis=1).astype(jnp.float32),
            jnp.stack(probabilities_by_slot, axis=1),
            probability_totals[:, None],
            jnp.zeros((rows, 128 - 2 * k - 1), jnp.float32),
        ),
        axis=1,
    )
    for owner in range(4):
        @pl.when(pair == owner)
        def gather_selections(owner=owner):
            destination = selections_vmem.at[pl.ds(owner * rows, rows)]
            destination[...] = selection_source_vmem[...]
            copies = []
            for offset in range(3, 0, -1):
                copy = tpu.make_async_remote_copy(
                    selection_source_vmem, destination,
                    send_semaphores.at[1 + offset], receive_semaphores.at[1 + offset],
                    device_id=(rank ^ (2 * offset),), device_id_type=pl.DeviceIdType.MESH,
                )
                copy.start()
                copies.append(copy)
            for copy in copies:
                copy.wait()

    gathered = selections_vmem[...]
    all_winners = gathered[:, :k].astype(jnp.int32)
    all_probabilities = gathered[:, k : 2 * k]
    selected_experts = jnp.zeros((batch_size, k), jnp.int32)
    selected_probabilities = jnp.zeros((batch_size, k), jnp.float32)
    local_route_counts = jnp.zeros((batch_size,), jnp.int32)
    route_slots = jnp.arange(k)[None, :]
    for selection in range(k):
        winners = all_winners[:, selection]
        probabilities = all_probabilities[:, selection]
        counts_before_selection = local_route_counts
        owned_locally = winners // local_expert_count == rank // expert_tensor_parallel
        if live_rows is not None:
            owned_locally &= live_rows
        destination_mask = owned_locally[:, None] & (
            route_slots == counts_before_selection[:, None]
        )
        selected_experts = jnp.where(
            destination_mask, (winners % local_expert_count)[:, None], selected_experts
        )
        selected_probabilities = jnp.where(
            destination_mask, probabilities[:, None], selected_probabilities
        )
        local_route_counts = counts_before_selection + owned_locally.astype(jnp.int32)
        on_local_selection(winners, owned_locally, counts_before_selection, selected_experts)
    return (
        selected_experts,
        selected_probabilities,
        local_route_counts,
        gathered[:, 2 * k] if live_rows is None else jnp.where(live_rows, gathered[:, 2 * k], 1.0),
    )


# _HeldRowRoutes' peers (rank ^ offset): this core parity's ranks of the other three pairs of the host and, on the other DP group's
# host one z hop away, of all four pairs.
HELD_ROUTE_PEERS = (2, 4, 6, MOE_ROWS_CROSS_PEER, MOE_ROWS_CROSS_PEER ^ 2, MOE_ROWS_CROSS_PEER ^ 4, MOE_ROWS_CROSS_PEER ^ 6)


class _HeldRowRoutes:
    """The attention DP2 router of ROUTE_IN_GATHER_SHAPES: each rank pair routes the rows it holds while the MoE-input gather
    is in flight, and the routes travel instead of the router waiting for every row.

    ``score`` projects the held rows on this core's 512 router columns and sends the scores to the pair's other core, which
    holds the same rows and the other columns. ``select``, once those have landed, picks the top-k with the replicated router's
    ops (``_route_hidden_states`` with ``lane_picks``, or with ``lane_order_picks`` where the router takes those) and sends
    the held rows' routes (one FP32 row a token: expert ids, probabilities, their total) to HELD_ROUTE_PEERS, which with
    this rank pair hold every block of rows. ``local_routes`` (or ``local_route_rows``) waits for them and derives
    this rank's local routes as ``_route_hidden_states`` does. A row's dot, top-k and totals read only that row, so the
    routes are the replicated router's. Peers of the other DP group may send while this rank is still in its
    attention, so the buffers and semaphores are persistent and used by nothing else.
    """

    def __init__(
        self, scores_vmem, routes_vmem, semaphores, selected_expert_count, lane_order_picks, tokens_on_lanes=False
    ):
        """``scores_vmem`` [held rows, 1024] FP32; ``routes_vmem`` [blocks, held rows, 128] FP32, block ``pair * 2 + group``
        holding that pair's rows of that DP group, the MoE input's row order; ``semaphores`` DMA [4]: the score exchange's
        send and receive, the routes' send and receive. ``tokens_on_lanes``: moe takes ``local_route_rows``."""
        rank = jax.lax.axis_index("tp")
        self.scores_vmem, self.routes_vmem, self.semaphores = scores_vmem, routes_vmem, semaphores
        self.selected_expert_count = selected_expert_count
        self.lane_order_picks = lane_order_picks
        self.tokens_on_lanes = tokens_on_lanes
        self.rows = scores_vmem.shape[0]
        self.block = (rank % 8) // 2 * 2 + rank // 16
        self.router_lane = rank % 2
        score_half = scores_vmem.at[:, pl.ds(self.router_lane * 512, 512)]
        self.score_copy = tpu.make_async_remote_copy(
            score_half, score_half, semaphores.at[0], semaphores.at[1],
            device_id=(rank ^ 1,), device_id_type=pl.DeviceIdType.MESH,
        )
        own_routes = routes_vmem.at[self.block]
        self.route_copies = [
            tpu.make_async_remote_copy(
                own_routes, own_routes, semaphores.at[2], semaphores.at[3],
                device_id=(rank ^ offset,), device_id_type=pl.DeviceIdType.MESH,
            )
            for offset in HELD_ROUTE_PEERS
        ]

    def score(self, held_rows, routing_projection_vmem):
        """Project ``held_rows`` [held rows, hidden] and send this core's score half."""
        local_scores = _dot(held_rows, routing_projection_vmem[0]).reshape(self.rows, 512)
        # Lane 1's last 128 router columns are padding (stale arena bytes): zero their scores.
        column = jax.lax.broadcasted_iota(jnp.int32, local_scores.shape, 1)
        local_scores = jnp.where((self.router_lane == 0) | (column < 384), local_scores, 0.0)
        self.scores_vmem[:, pl.ds(self.router_lane * 512, 512)] = local_scores
        self.score_copy.start()

    def select(self, routing_bias_ref):
        """Pick the held rows' routes and send them."""
        selected_expert_count = self.selected_expert_count
        self.score_copy.wait()
        expert_count = routing_bias_ref.shape[-1]
        uncorrected_probabilities = jax.nn.sigmoid(self.scores_vmem[:, :expert_count])
        self.scores_vmem[:, :expert_count] = uncorrected_probabilities + routing_bias_ref[...]
        pick_routes = _pick_routes_by_lane_order if self.lane_order_picks else _pick_routes_by_lane
        routes = pick_routes(self.scores_vmem, uncorrected_probabilities, selected_expert_count, lambda selection: None)
        probability_totals = jnp.zeros((self.rows,), jnp.float32)
        for _, probabilities in routes:
            probability_totals += probabilities
        self.routes_vmem[self.block] = jnp.concatenate(
            (
                jnp.stack([winners for winners, _ in routes], axis=1).astype(jnp.float32),
                jnp.stack([probabilities for _, probabilities in routes], axis=1),
                probability_totals[:, None],
                jnp.zeros((self.rows, 128 - 2 * selected_expert_count - 1), jnp.float32),
            ),
            axis=1,
        )
        for copy in self.route_copies:
            copy.start()

    def _gathered_routes(self, local_expert_count, expert_tensor_parallel):
        """Every block's routes [rows, 128] once all have landed, and this rank's first local expert."""
        landed = self.routes_vmem.at[pl.ds(0, len(HELD_ROUTE_PEERS))]  # by size: all peers' routes
        tpu.make_async_copy(landed, landed, self.semaphores.at[3]).wait()
        tpu.make_async_copy(landed, landed, self.semaphores.at[2]).wait()
        gathered = jnp.concatenate([self.routes_vmem[block] for block in range(self.routes_vmem.shape[0])], axis=0)
        return gathered, jax.lax.axis_index("tp") // expert_tensor_parallel * local_expert_count

    def local_routes(self, *, local_expert_count, expert_tensor_parallel, on_local_selection, live_rows=None):
        """``_route_hidden_states``' results from every block's routes."""
        gathered, first_local_expert = self._gathered_routes(local_expert_count, expert_tensor_parallel)
        return _local_routes_of_gathered(
            gathered, self.selected_expert_count, first_local_expert, local_expert_count, on_local_selection, live_rows
        )

    def local_route_rows(self, *, local_expert_count, expert_tensor_parallel, live_rows=None):
        """``_route_hidden_states``' results from every block's routes, in the rows moe stores
        (:func:`_local_route_rows`)."""
        gathered, first_local_expert = self._gathered_routes(local_expert_count, expert_tensor_parallel)
        return _local_route_rows(
            gathered, self.selected_expert_count, first_local_expert, local_expert_count, live_rows
        )


def _local_route_rows(gathered, k, first_local_expert, local_expert_count, live_rows=None):
    """``_route_hidden_states``' local routes as moe stores them, each [rows, 128]: the local expert ids and their
    probabilities in slots 0..k-1 (zero past the count), the count and the total in every lane. The selections run with
    the tokens on lanes (row s of the transposed routes holds every token's selection s), so each one is a row broadcast
    over two vregs instead of a column per token, and four transposes give the stored rows."""
    rows = gathered.shape[0]
    assert rows <= 128 and 2 * k < 128
    fields = jnp.pad(gathered, ((0, 128 - rows), (0, 0))).T  # [field, token]
    totals = fields[2 * k : 2 * k + 1]
    live = None
    if live_rows is not None:
        live = jnp.pad(live_rows.astype(jnp.int32).reshape(1, rows), ((0, 0), (0, 128 - rows))) != 0
        totals = jnp.where(live, totals, 1.0)
    slot = jax.lax.broadcasted_iota(jnp.int32, (-(-k // 8) * 8, 128), 0)
    experts = jnp.zeros(slot.shape, jnp.int32)
    probabilities = jnp.zeros(slot.shape, jnp.float32)
    counts = jnp.zeros((1, 128), jnp.int32)
    for selection in range(k):
        local_winners = fields[selection : selection + 1].astype(jnp.int32) - first_local_expert
        owned_locally = (local_winners >= 0) & (local_winners < local_expert_count)
        if live is not None:
            owned_locally &= live
        destination_mask = owned_locally & (slot == counts)
        experts = jnp.where(destination_mask, local_winners, experts)
        probabilities = jnp.where(destination_mask, fields[k + selection : k + selection + 1], probabilities)
        counts = counts + owned_locally.astype(jnp.int32)

    def token_rows(by_token):  # [n, token] -> [rows, 128]: lane j of row t holds by_token[j, t], zero past n
        return jnp.pad(by_token, ((0, 128 - by_token.shape[0]), (0, 0))).T[:rows]

    return (
        token_rows(experts),
        token_rows(probabilities),
        token_rows(jnp.broadcast_to(counts, (128, 128))),
        token_rows(jnp.broadcast_to(totals, (128, 128))),
    )


def _local_routes_of_gathered(gathered, k, first_local_expert, local_expert_count, on_local_selection, live_rows=None):
    """``_route_hidden_states``' results from each row's routes ``gathered`` [rows, 128] FP32 (k expert ids, their k
    probabilities, the probabilities' total): the same ownership and slot placement, selection by selection."""
    batch_size = gathered.shape[0]
    selected_experts = jnp.zeros((batch_size, k), jnp.int32)
    selected_probabilities = jnp.zeros((batch_size, k), jnp.float32)
    local_route_counts = jnp.zeros((batch_size,), jnp.int32)
    route_slots = jnp.arange(k)[None, :]
    for selection in range(k):
        winners = gathered[:, selection].astype(jnp.int32)
        probabilities = gathered[:, k + selection]
        counts_before_selection = local_route_counts
        local_winners = winners - first_local_expert
        owned_locally = (local_winners >= 0) & (local_winners < local_expert_count)
        if live_rows is not None:
            owned_locally &= live_rows
        destination_mask = owned_locally[:, None] & (route_slots == counts_before_selection[:, None])
        selected_experts = jnp.where(destination_mask, local_winners[:, None], selected_experts)
        selected_probabilities = jnp.where(destination_mask, probabilities[:, None], selected_probabilities)
        local_route_counts = counts_before_selection + owned_locally.astype(jnp.int32)
        on_local_selection(winners, owned_locally, counts_before_selection, selected_experts)
    probability_totals = gathered[:, 2 * k]
    return (
        selected_experts,
        selected_probabilities,
        local_route_counts,
        probability_totals if live_rows is None else jnp.where(live_rows, probability_totals, 1.0),
    )


def _start_initial_expert_weight_copies(
    selected_experts,
    local_route_counts,
    copy_expert,
    *,
    slot_count,
    already_started,
    group_pending_routes,
):
    """Prefetch the first routed experts in their execution order.

    This uses the same cross-row ordering as the expert stream, so it works for
    both shared and divergent routes without specializing on batch size.
    """
    selected_expert_count = selected_experts.shape[1]
    route_slots = jnp.arange(selected_expert_count)[None, :]
    processed = jnp.zeros(selected_experts.shape, jnp.bool_)

    def next_expert(completed):
        pending = (route_slots < local_route_counts[:, None]) & ~completed
        if group_pending_routes:
            minimum_expert = jnp.min(
                jnp.where(
                    pending,
                    selected_experts.astype(jnp.float32),
                    jnp.inf,
                )
            )
            has_expert = jnp.any(pending)
            expert = jnp.where(has_expert, minimum_expert, 0).astype(jnp.int32)
            consumed = pending & (selected_experts == expert)
        else:
            rows_with_routes = jnp.any(pending, axis=1)
            current_slots = jnp.sum(completed.astype(jnp.int32), axis=1)
            current_slot_mask = route_slots == current_slots[:, None]
            current_experts = jnp.sum(
                jnp.where(current_slot_mask, selected_experts, 0), axis=1
            )
            minimum_expert = jnp.min(
                jnp.where(
                    rows_with_routes,
                    current_experts.astype(jnp.float32),
                    jnp.inf,
                )
            )
            has_expert = jnp.any(rows_with_routes)
            expert = jnp.where(has_expert, minimum_expert, 0).astype(jnp.int32)
            consumed = (
                rows_with_routes & (current_experts == expert)
            )[:, None] & current_slot_mask
        return expert, consumed, has_expert

    for slot in range(slot_count):
        expert, consumed, has_expert = next_expert(processed)

        @pl.when(has_expert & (slot >= already_started))
        def start_copy(expert=expert, slot=slot):
            _start_async_copies(copy_expert(expert, slot))

        processed |= consumed
def _quantized_expert_dot(
    source,
    packed,
    scales,
    accumulator,
    contraction_size,
    output_size,
    *,
    block_major=False,
    dot_pieces=False,
    dot_tile=None,
    active=None,
):
    """Multiply by one resident packed MXFP4 matrix (``active``: only that many leading rows, 768 channels)."""
    dot_tile = (MXFP4_DOT_TILE or 0) if dot_tile is None else dot_tile
    accumulator[...] = jnp.zeros(accumulator.shape, jnp.float32)

    if packed.dtype != jnp.uint32:
        raise ValueError("Expert weights must use packed MXFP4")

    split_small_contraction = contraction_size == 768 and block_major
    block_size = 256 if split_small_contraction else min(MXFP4_BLOCK, contraction_size)

    static_tiles = MXFP4_STATIC_TILE > 0 and not split_small_contraction

    def tile(start, size):
        if static_tiles:
            values = tpu.bitcast(
                packed[start // 8 : (start + size) // 8, :], jnp.float4_e2m1fn
            ).astype(jnp.float8_e4m3fn)
        else:
            values = tpu.bitcast(
                packed[
                    pl.ds(pl.multiple_of(start // 8, 8), size // 8), :
                ],
                jnp.float4_e2m1fn,
            ).astype(jnp.float8_e4m3fn)
        if static_tiles:
            exponents = scales[...][
                start // 32 : (start + size) // 32, :
            ].astype(jnp.uint32)
        elif split_small_contraction:
            # The full 24-row view is aligned even though the second static
            # 512-wide tile begins halfway through a 32-row VMEM tile.
            exponents = scales[...][
                start // 32 : (start + size) // 32, :
            ].astype(jnp.uint32)
        else:
            exponents = scales[
                pl.ds(pl.multiple_of(start // 32, 32), size // 32), :
            ].astype(jnp.uint32)
        scale = jax.lax.bitcast_convert_type(exponents << 23, jnp.float32)
        activation_alignment = 128 if split_small_contraction else 512
        if static_tiles:
            activation = source[:, start : start + size].astype(jnp.bfloat16)
        else:
            activation = source[
                :, pl.ds(pl.multiple_of(start, activation_alignment), size)
            ].astype(jnp.bfloat16)
        if active is not None:
            activation = activation[:active]
        if dot_tile and not split_small_contraction and size > dot_tile:
            # Split only the masked MXU products. Keep all scale-block partials
            # in block order and perform the same FP32 reduction as
            # the unsplit tile; reducing each subtile separately changes that
            # association and can perturb routing over many decode steps.
            partials = []
            for offset in range(0, size, dot_tile):
                width = min(dot_tile, size - offset)
                mask = (
                    jnp.arange(width // 32)[:, None]
                    == jnp.arange(width)[None, :] // 32
                )
                left = jnp.where(
                    mask[None],
                    activation[:, None, offset : offset + width],
                    jnp.bfloat16(0),
                )
                partials.append(
                    jax.lax.dot_general(
                        left,
                        values[offset : offset + width],
                        (((2,), (0,)), ((), ())),
                        preferred_element_type=jnp.float32,
                    )
                )
            partial = jnp.concatenate(partials, axis=1)
            accumulator[...] += jnp.sum(partial * scale[None], axis=1)
            return
        scale_block_mask = (
            jnp.arange(size // 32)[:, None]
            == jnp.arange(size)[None, :] // 32
        )
        if split_small_contraction and activation.shape[0] == 1:
            # One row: keep the scale blocks in sublanes instead of padding a
            # [blocks, 1, N] partial. Add them sequentially, the order of the
            # major-axis sum below, so both shapes round identically.
            left = jnp.where(scale_block_mask, activation, jnp.bfloat16(0))
            scaled = jax.lax.dot_general(
                left,
                values,
                (((1,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
            ) * scale
            total = scaled[0:1]
            for block in range(1, size // 32):
                total = total + scaled[block : block + 1]
            accumulator[...] += total
        elif split_small_contraction:
            if dot_pieces:
                # Each 128-lane piece its own matrix product: a block's rows are zero on the other. The partials
                # add in the major-axis sum's order as they are produced.
                piece_mask = jnp.arange(4)[:, None, None] == jnp.arange(128)[None, None, :] // 32
                result = None
                for piece in range(2):
                    partial = jax.lax.dot_general(
                        jnp.where(piece_mask, activation[None, :, piece * 128:(piece + 1) * 128], jnp.bfloat16(0)),
                        values[piece * 128:(piece + 1) * 128],
                        (((2,), (0,)), ((), ())),
                        preferred_element_type=jnp.float32,
                    )
                    for block in range(4):
                        term = partial[block] * scale[4 * piece + block : 4 * piece + block + 1]
                        result = term if result is None else result + term
            else:
                left = jnp.where(
                    scale_block_mask[:, None, :],
                    activation[None, :, :],
                    jnp.bfloat16(0),
                )
                partial = jax.lax.dot_general(
                    left,
                    values,
                    (((2,), (0,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )
                result = jnp.sum(partial * scale[:, None, :], axis=0)
            accumulator[...] += (
                result if active is None
                else jnp.pad(result, ((0, accumulator.shape[0] - active), (0, 0)))
            )
        else:
            left = jnp.where(
                scale_block_mask[None], activation[:, None, :], jnp.bfloat16(0)
            )
            partial = jax.lax.dot_general(
                left,
                values,
                (((2,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
            )
            accumulator[...] += jnp.sum(partial * scale[None], axis=1)

    if static_tiles:
        for start in range(0, contraction_size, MXFP4_STATIC_TILE):
            tile(start, min(MXFP4_STATIC_TILE, contraction_size - start))
    elif split_small_contraction:
        for start in range(0, contraction_size, block_size):
            tile(start, block_size)
    else:
        @pl.loop(0, contraction_size // block_size)
        def full_tile(index):
            tile(index * block_size, block_size)

        if contraction_size % block_size:
            tile(
                contraction_size // block_size * block_size,
                contraction_size % block_size,
            )


def _pair_pieces_sum(activation, values, scale):
    """FP32 sum of one 512 or 256-wide tile's scale blocks at 8 rows (a tuple of 8-row activations: one sum
    each, every piece's values and scales read once for all of them).

    A partial vector's sublanes hold the rows, so the sum adds whole vectors, pairing the same
    blocks as the sum over sublanes, so both forms round identically. Each matrix product takes
    the 128 lanes of the blocks whose sums come first, its row tiles holding the two blocks of
    a sum: a block's rows are zero on the others, and the partials add as they are produced.
    ``values(u)``: the tile's FP8 rows ``[64 u, 64 u + 64)``; ``scale(block)``: the block's scale
    row on all 8 sublanes.
    """
    activations = activation if isinstance(activation, tuple) else (activation,)
    major = jnp.arange(2)[:, None, None]
    minor = (jnp.arange(16)[None, :, None] // 8) * 2
    lane_block = jnp.arange(128)[None, None, :] // 32
    pieces = ((0, 4), (2, 6), (1, 5), (3, 7)) if activations[0].shape[1] == 512 else ((0, 2), (1, 3))
    sums = [[] for _ in activations]
    for first, second in pieces:
        piece_values, scales = None, {}

        def piece_scale(block, scales=scales):
            if block not in scales:
                scales[block] = scale(block)
            return scales[block]

        for rows, rows_sums in zip(activations, sums):
            lanes = jnp.concatenate(
                (rows[:, 64 * first:64 * first + 64], rows[:, 64 * second:64 * second + 64]), axis=1)
            if piece_values is None:
                piece_values = jnp.concatenate((values(first), values(second)), axis=0)
            left = jnp.where(major + minor == lane_block, jnp.tile(lanes, (2, 1))[None], jnp.bfloat16(0))
            partial = jax.lax.dot_general(
                left, piece_values, (((2,), (0,)), ((), ())), preferred_element_type=jnp.float32,
            )
            rows_sums.append([
                partial[half, :8] * piece_scale(2 * first + half) + partial[half, 8:] * piece_scale(2 * second + half)
                for half in range(2)
            ])
    results = []
    for rows_sums in sums:
        while len(rows_sums) > 1:
            rows_sums = [[rows_sums[index][half] + rows_sums[index + 1][half] for half in range(2)]
                         for index in range(0, len(rows_sums), 2)]
        results.append(rows_sums[0][0] + rows_sums[0][1])
    return tuple(results) if isinstance(activation, tuple) else results[0]


PAIR_PIECES_CHUNK = 256


def _pair_pieces_columns(activation, parts, start, size, add, staged):
    """:func:`_pair_pieces_sum` of one tile, ``PAIR_PIECES_CHUNK`` output columns at a time.

    ``parts``: ``(packed, scales)`` refs of the column groups in output order; the tile's
    weights are rows ``[start, start + size)``. A chunk's values are converted a 64-row unit
    at a time from the packed words, so values, partials and sums stay in registers; every
    output column's products and sums are unchanged. ``add(column, width, result)``
    accumulates each chunk. ``staged``: per part, the tile's FP32 scales [chunks, blocks, width]
    (:func:`_stage_tile_scales`), read a row on all 8 sublanes by one stride-0 load. Fewer than 8
    activation rows run as 8, the others zero, and ``add`` takes the live rows' sums. A tuple of 8-row
    activations and of ``add`` functions shares each chunk's values (:func:`_pair_pieces_sum`).
    """
    if isinstance(activation, tuple):
        def add_each(column, width, results, adds=add):
            for each, result in zip(adds, results):
                each(column, width, result)

        rows, add = 8, add_each
    else:
        rows = activation.shape[0]
    if rows < 8:
        activation = jnp.pad(activation, ((0, 8 - rows), (0, 0)))
    column = 0
    for (packed, _), scale_ref in zip(parts, staged):
        columns = packed.shape[-1]
        width = _pieces_chunk_width(columns)
        for offset in range(0, columns, width):
            def unit(u, packed=packed, offset=offset, width=width):
                return tpu.bitcast(
                    packed[pl.ds(start // 8 + 8 * u, 8), pl.ds(offset, width)], jnp.float4_e2m1fn
                ).astype(jnp.float8_e4m3fn)

            def scale(block, scale_ref=scale_ref, chunk=offset // width):
                return scale_ref[chunk, pl.ds(block, 8, stride=0), :]

            result = _pair_pieces_sum(activation, unit, scale)
            add(column + offset, width, result if rows == 8 else result[:rows])
        column += columns


def _pieces_chunk_width(columns):
    return PAIR_PIECES_CHUNK if columns % PAIR_PIECES_CHUNK == 0 else columns


def _stage_tile_scales(parts, staged, start, size):
    """Write each part's FP32 scales of tile rows ``[start, start + size)`` into ``staged[part]``, a chunk each."""
    for index, (_, scales) in enumerate(parts):
        width = _pieces_chunk_width(scales.shape[-1])
        for chunk in range(scales.shape[-1] // width):
            exponents = scales[pl.ds(start // 32, size // 32), pl.ds(chunk * width, width)].astype(jnp.uint32)
            staged[index, chunk, pl.ds(0, size // 32), :] = jax.lax.bitcast_convert_type(exponents << 23, jnp.float32)


def _pieces_tiles(parts, contraction_size, tile_size, pieces_tile):
    """Run ``pieces_tile(start, size, staged)`` over the tiles; tile scales alternate between two VMEM buffers."""
    def run(staged):
        for index, start in enumerate(range(0, contraction_size, tile_size)):
            size = min(tile_size, contraction_size - start)
            buffer = staged.at[index % 2]
            _stage_tile_scales(parts, buffer, start, size)
            pieces_tile(start, size, [buffer.at[part] for part in range(len(parts))])

    columns = parts[0][0].shape[-1]
    width = _pieces_chunk_width(columns)
    pl.run_scoped(run, tpu.VMEM((2, len(parts), columns // width, tile_size // 32, width), jnp.float32))


def _paired_expert_gate_up(
    source,
    gate_up_vmem,
    gate_up_scale_vmem,
    accumulator,
    first_slot,
    second_slot,
    contraction_size,
    *,
    second_source=None,
    active_capacity=None,
    pair_pieces=False,
    short_pieces=False,
):
    """Run two resident expert gate/up projections (``pair_pieces``: per 128 lanes at 8 rows;
    with ``short_pieces`` also below 8, padded to 8).

    With separate compact MXFP4 sources, only the matching row/weight
    products are consumed. Keep cross-expert entries zero while preserving
    each diagonal's scale reduction and tile accumulation order.
    """
    accumulator[...] = jnp.zeros(accumulator.shape, jnp.float32)
    parts = [(gate_up_vmem.at[slot], gate_up_scale_vmem.at[slot]) for slot in (first_slot, second_slot)]

    def pieces_tile(start, size, staged):
        if second_source is None:
            def add(column, width, result):
                accumulator[:, pl.ds(column, width)] += result

            _pair_pieces_columns(source[:, pl.ds(start, size)].astype(jnp.bfloat16), parts, start, size, add, staged)
            return
        rows = source.shape[0]
        active = rows if active_capacity is None else active_capacity
        columns = gate_up_vmem.shape[-1]
        for half, rows_source in enumerate((source, second_source)):
            def add(column, width, result, half=half):
                accumulator[half * rows:(half + 1) * rows, pl.ds(half * columns + column, width)] += (
                    result if active_capacity is None else jnp.pad(result, ((0, rows - active), (0, 0))))

            activation = rows_source[:, pl.ds(start, size)].astype(jnp.bfloat16)[:active]
            _pair_pieces_columns(activation, parts[half:half + 1], start, size, add, staged[half:half + 1])

    def tile(start, size):
        packed = jnp.concatenate(
            (
                gate_up_vmem[
                    first_slot, pl.ds(start // 8, size // 8), :
                ],
                gate_up_vmem[
                    second_slot, pl.ds(start // 8, size // 8), :
                ],
            ),
            axis=1,
        )
        values = tpu.bitcast(packed, jnp.float4_e2m1fn).astype(
            jnp.float8_e4m3fn
        )
        exponents = jnp.concatenate(
            (
                gate_up_scale_vmem[
                    first_slot, pl.ds(start // 32, size // 32), :
                ],
                gate_up_scale_vmem[
                    second_slot, pl.ds(start // 32, size // 32), :
                ],
            ),
            axis=1,
        ).astype(jnp.uint32)
        scale = jax.lax.bitcast_convert_type(exponents << 23, jnp.float32)
        activation = source[:, pl.ds(start, size)].astype(jnp.bfloat16)
        if second_source is not None:
            activation = jnp.concatenate(
                (
                    activation,
                    second_source[:, pl.ds(start, size)].astype(jnp.bfloat16),
                ),
                axis=0,
            )
        scale_block_mask = (
            jnp.arange(size // 32)[:, None]
            == jnp.arange(size)[None, :] // 32
        )
        left = jnp.where(
            scale_block_mask[None], activation[:, None, :], jnp.bfloat16(0)
        )
        if second_source is not None:
            rows = source.shape[0]
            active = rows if active_capacity is None else active_capacity
            columns = values.shape[1] // 2
            for half in range(2):
                partial = jax.lax.dot_general(
                    left[half * rows:half * rows + active],
                    values[:, half * columns:(half + 1) * columns],
                    (((2,), (0,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )
                result = jnp.sum(
                    partial * scale[None, :, half * columns:(half + 1) * columns], axis=1
                )
                accumulator[
                    half * rows:(half + 1) * rows,
                    half * columns:(half + 1) * columns,
                ] += (result if active_capacity is None else
                      jnp.pad(result, ((0, rows - active), (0, 0))))
        else:
            partial = jax.lax.dot_general(
                left,
                values,
                (((2,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
            )
            accumulator[...] += jnp.sum(partial * scale[None], axis=1)

    # Narrow scaled partials (MXFP4_PAIR_TILE) shorten register live ranges.
    tile_size = MXFP4_PAIR_TILE
    if pair_pieces and all(min(tile_size, contraction_size - start) in (256, 512)
                           for start in range(0, contraction_size, tile_size)) and (
            source.shape[0] if second_source is None or active_capacity is None else active_capacity) in (
                (1, 2, 3, 4, 5, 6, 7, 8) if short_pieces else (8,)):
        _pieces_tiles(parts, contraction_size, tile_size, pieces_tile)
        return
    for start in range(0, contraction_size, tile_size):
        tile(start, min(tile_size, contraction_size - start))


def _paired_order_expert_gate_up(source, packed, scales, accumulator, contraction_size, tile_size, active=None,
                                 pair_pieces=False, short_pieces=False, second_source=None, second_accumulator=None):
    """Project one expert in the paired gate/up's FP32 accumulation order.

    Pair membership changes when null routes disappear. Tail and overflow
    projections must retain the paired tile's scale reduction and accumulation
    order so an unrelated row cannot change a live expert's rounded result.
    ``second_source``: eight more rows into ``second_accumulator``, each tile's weights converted once for both;
    every row's products and sums are those of its own eight-row projection.
    """
    accumulator[...] = jnp.zeros(accumulator.shape, jnp.float32)
    if second_source is not None:
        assert second_accumulator is not None, "a second source needs its accumulator"
        second_accumulator[...] = jnp.zeros(second_accumulator.shape, jnp.float32)
    if pair_pieces and (source.shape[0] if active is None else active) in (
            (1, 2, 3, 4, 5, 6, 7, 8) if short_pieces else (8,)) and all(
            min(tile_size, contraction_size - start) in (256, 512) for start in range(0, contraction_size, tile_size)):
        def pieces_tile(start, size, staged):
            def add(column, width, result):
                accumulator[:, pl.ds(column, width)] += (
                    result if active is None else jnp.pad(result, ((0, accumulator.shape[0] - active), (0, 0))))

            activation = source[:, pl.ds(start, size)].astype(jnp.bfloat16)
            if second_source is not None:
                def add_second(column, width, result, second=second_accumulator):
                    assert second is not None
                    second[:, pl.ds(column, width)] += result

                _pair_pieces_columns((activation, second_source[:, pl.ds(start, size)].astype(jnp.bfloat16)),
                                     [(packed, scales)], start, size, (add, add_second), staged)
                return
            _pair_pieces_columns(activation if active is None else activation[:active], [(packed, scales)], start,
                                 size, add, staged)

        _pieces_tiles([(packed, scales)], contraction_size, tile_size, pieces_tile)
        return
    if second_source is not None:
        raise ValueError("A second eight-row source needs the pieces form")
    for start in range(0, contraction_size, tile_size):
        size = min(tile_size, contraction_size - start)
        values = tpu.bitcast(packed[pl.ds(start // 8, size // 8), :],
                             jnp.float4_e2m1fn).astype(jnp.float8_e4m3fn)
        exponents = scales[pl.ds(start // 32, size // 32), :].astype(jnp.uint32)
        scale = jax.lax.bitcast_convert_type(exponents << 23, jnp.float32)
        activation = source[:, pl.ds(start, size)].astype(jnp.bfloat16)
        mask = jnp.arange(size // 32)[:, None] == jnp.arange(size)[None, :] // 32
        left = jnp.where(mask[None], activation[:, None, :], jnp.bfloat16(0))
        partial = jax.lax.dot_general(left if active is None else left[:active], values, (((2,), (0,)), ((), ())),
                                      preferred_element_type=jnp.float32)
        result = jnp.sum(partial * scale[None], axis=1)
        accumulator[...] += (result if active is None
                             else jnp.pad(result, ((0, accumulator.shape[0] - active), (0, 0))))


def _dot_scoped(function, name_of):
    """Profiling: trace each routed-expert product as its own e_dot_* phase."""
    @functools.wraps(function)
    def scoped(*args, **kwargs):
        with _phase(name_of(*args, **kwargs)):
            return function(*args, **kwargs)
    return scoped


if PHASE_SCOPES:
    _quantized_expert_dot = _dot_scoped(
        _quantized_expert_dot, lambda *args, **kwargs: "e_dot_mxfp4"
    )
    _paired_expert_gate_up = _dot_scoped(_paired_expert_gate_up, lambda *args, **kwargs: "e_dot_pair")


def _run_routed_expert_stream(
    source,
    selected_experts,
    selected_probabilities,
    local_route_counts,
    probability_totals,
    expert_gate_up_vmem,
    expert_gate_up_scale_vmem,
    expert_down_vmem,
    expert_down_scale_vmem,
    expert_output,
    gate_up_accumulator,
    down_accumulator,
    processed_routes_vmem,
    first_compact_source_vmem,
    second_compact_source_vmem,
    copy_expert,
    *,
    expert_input_size,
    expert_width,
    expert_output_size,
    group_pending_routes,
    progress=None,
    expert_order_once=False,
    one_sequence=False,
    expert_order_scalar=False,
    expert_pieces=False,
    expert_pieces_short_rows=False,
    output_gather=False,
    paired_staging=False,
    plan_sixteen_rows=False,
    sixteen_row_passes=False,
):
    """Execute the next route shared by any ready batch rows.

    Rows retain their own routing order. When several rows have the same next
    expert, its weights are loaded once and its projections carry the batch
    dimension. The loop is bounded by the distinct experts (grouped routes)
    or the route count, never by batch size.
    """
    batch_size, selected_expert_count = selected_experts.shape
    # Narrow masked products avoid zero MACs and register spills while keeping
    # the unsplit scale reduction tree. KernelConfig.mxfp4_dot_tile overrides
    # the per-batch default (0: unsplit dots).
    dot_tile = (
        MXFP4_DOT_TILE if MXFP4_DOT_TILE is not None
        else 1024 if batch_size == 96
        else 512 if batch_size in (1, 2, 4, 8, 16, 32, 64, 128, *DP2_PLAIN_BATCHES) else 0
    )
    # Aligned block staging avoids a separate source-slice branch for every
    # batch row. On by default at B16-B128; KernelConfig.singleton_block
    # and stage_blocks override it.
    singleton_block = (
        SINGLETON_BLOCK if SINGLETON_BLOCK is not None
        else batch_size in (16, 32, 64, 96, 128, *DP2_PLAIN_BATCHES)
    )
    stage_blocks = (
        STAGE_BLOCKS if STAGE_BLOCKS is not None
        else batch_size in (16, 32, 64, 96, 128, *DP2_PLAIN_BATCHES)
    )
    def expert_dot(source, packed, scales, accumulator, contraction_size, output_size, **options):
        if batch_size > 1 and contraction_size == expert_input_size:
            # A live expert may switch between a pair and the unpaired tail
            # as other rows enter or leave. Match the paired gate's scale
            # reduction tree, including its final partial tile.
            return _paired_order_expert_gate_up(
                source, packed, scales, accumulator, contraction_size, MXFP4_PAIR_TILE,
                pair_pieces=expert_pieces, short_pieces=expert_pieces_short_rows,
            )
        return _quantized_expert_dot(
            source, packed, scales, accumulator, contraction_size, output_size,
            dot_tile=dot_tile, dot_pieces=expert_pieces, **options,
        )
    if PHASE_SCOPES:
        # Profiling: time spent waiting for expert weights (e_wait).
        unscoped_copy_expert = copy_expert

        def copy_expert(expert, slot, **options):
            copies = unscoped_copy_expert(expert, slot, **options)
            return SimpleNamespace(**{
                name: None if copy is None else _ScopedWait(copy)
                for name, copy in vars(copies).items()
            })
    route_slots = jnp.arange(selected_expert_count)[None, :]
    processed_routes_vmem[...] = jnp.zeros(
        processed_routes_vmem.shape, jnp.int32
    )
    expert_output[...] = jnp.zeros(expert_output.shape, jnp.float32)

    def next_expert(processed):
        pending = (
            route_slots < local_route_counts[:, None]
        ) & ~processed
        if group_pending_routes:
            minimum_expert = jnp.min(
                jnp.where(
                    pending,
                    selected_experts.astype(jnp.float32),
                    jnp.inf,
                )
            )
            has_expert = jnp.any(pending)
            expert = jnp.where(has_expert, minimum_expert, 0).astype(jnp.int32)
            selected_slot_mask = pending & (selected_experts == expert)
            active_rows = jnp.any(selected_slot_mask, axis=1)
            return (
                expert,
                active_rows,
                selected_slot_mask,
                selected_slot_mask,
                has_expert,
            )
        rows_with_routes = jnp.any(pending, axis=1)
        current_slots = jnp.sum(processed.astype(jnp.int32), axis=1)
        current_slot_mask = route_slots == current_slots[:, None]
        current_experts = jnp.sum(
            jnp.where(current_slot_mask, selected_experts, 0), axis=1
        )
        minimum_expert = jnp.min(
            jnp.where(
                rows_with_routes,
                current_experts.astype(jnp.float32),
                jnp.inf,
            )
        )
        has_expert = jnp.any(rows_with_routes)
        expert = jnp.where(has_expert, minimum_expert, 0).astype(jnp.int32)
        active_rows = rows_with_routes & (current_experts == expert)
        consumed = active_rows[:, None] & current_slot_mask
        return expert, active_rows, current_slot_mask, consumed, has_expert

    def finish_expert(active_rows, current_slot_mask, copies, column, slot, output_weights=None):
        gate_up = gate_up_accumulator[
            :, (pl.ds(pl.multiple_of(column, 128), 2 * expert_width)
                if share_full_finish else slice(column, column + 2 * expert_width))
        ].astype(jnp.bfloat16).astype(jnp.float32)
        middle = _gated_activation(
            gate_up[:, :expert_width], gate_up[:, expert_width:]
        )
        gate_up_accumulator[:, :expert_width] = middle.astype(jnp.float32)
        copies.down.wait()
        copies.down_scales.wait()
        expert_dot(
            gate_up_accumulator.at[:, :expert_width],
            expert_down_vmem.at[slot],
            expert_down_scale_vmem.at[slot],
            down_accumulator,
            expert_width,
            expert_output_size,
            # Keep the down projection's scale reductions independent of
            # how many rows happen to route to this expert.
            block_major=batch_size >= 8,
        )
        if output_weights is None:
            route_probabilities = jnp.sum(
                jnp.where(
                    current_slot_mask,
                    selected_probabilities,
                    jnp.float32(0),
                ),
                axis=1,
            ) / probability_totals
            output_weights = jnp.where(active_rows, route_probabilities, jnp.float32(0))
        expert_output[:, :expert_output_size] += (
            down_accumulator[...]
            .astype(jnp.bfloat16)
            .astype(jnp.float32)
            * output_weights[:, None]
        )

    def finish_expert_pair(first, second):
        gate_up = gate_up_accumulator[:, : 4 * expert_width].astype(jnp.bfloat16).astype(jnp.float32)
        for k in range(2):
            middle = _gated_activation(
                gate_up[:, 2 * k * expert_width : (2 * k + 1) * expert_width],
                gate_up[:, (2 * k + 1) * expert_width : (2 * k + 2) * expert_width],
            )
            gate_up_accumulator[:, k * expert_width : (k + 1) * expert_width] = middle.astype(jnp.float32)
        for _, _, copies, _ in (first, second):
            copies.down.wait()
            copies.down_scales.wait()

        def run(second_accumulator):
            accumulators = (down_accumulator, second_accumulator)
            for k, (_, _, _, slot) in enumerate((first, second)):
                expert_dot(
                    gate_up_accumulator.at[:, k * expert_width : (k + 1) * expert_width],
                    expert_down_vmem.at[slot],
                    expert_down_scale_vmem.at[slot],
                    accumulators[k],
                    expert_width,
                    expert_output_size,
                    block_major=batch_size >= 8,
                )
            for k, (active_rows, current_slot_mask, _, _) in enumerate((first, second)):
                route_probabilities = jnp.sum(
                    jnp.where(
                        current_slot_mask,
                        selected_probabilities,
                        jnp.float32(0),
                    ),
                    axis=1,
                ) / probability_totals
                output_weights = jnp.where(active_rows, route_probabilities, jnp.float32(0))
                expert_output[:, :expert_output_size] += (
                    accumulators[k][...]
                    .astype(jnp.bfloat16)
                    .astype(jnp.float32)
                    * output_weights[:, None]
                )

        pl.run_scoped(run, tpu.VMEM(down_accumulator.shape, jnp.float32))

    def finish_singleton_expert(
        active_rows,
        current_slot_mask,
        copies,
        compact_row,
        column,
        slot,
        known_index=None,
    ):
        """Finish one expert whose route is active for exactly one batch row."""
        gate_up = gate_up_accumulator[
            compact_row : compact_row + 1,
            column : column + 2 * expert_width,
        ].astype(jnp.bfloat16).astype(jnp.float32)
        middle = _gated_activation(
            gate_up[:, :expert_width], gate_up[:, expert_width:]
        )
        gate_up_accumulator[
            compact_row : compact_row + 1, :expert_width
        ] = middle.astype(jnp.float32)
        copies.down.wait()
        copies.down_scales.wait()
        expert_dot(
            gate_up_accumulator.at[
                compact_row : compact_row + 1, :expert_width
            ],
            expert_down_vmem.at[slot],
            expert_down_scale_vmem.at[slot],
            down_accumulator.at[:1],
            expert_width,
            expert_output_size,
            # Use the 256-wide block-major accumulation of the compact/full
            # paths so a singleton row rounds the same as in a group.
            block_major=True,
        )
        route_probabilities = jnp.sum(
            jnp.where(
                current_slot_mask,
                selected_probabilities,
                jnp.float32(0),
            ),
            axis=1,
        ) / probability_totals
        singleton_output = (
            down_accumulator[:1]
            .astype(jnp.bfloat16)
            .astype(jnp.float32)
        )
        row = jnp.sum(jnp.where(active_rows, jnp.arange(batch_size), 0)) if known_index is None else known_index
        probability = jnp.sum(
            jnp.where(active_rows, route_probabilities, jnp.float32(0))
        )
        output_row = expert_output.at[pl.ds(row, 1), :expert_output_size]
        output_row[...] += singleton_output * probability

    compact_capacity = first_compact_source_vmem.shape[0]
    if compact_capacity > 1:
        first_single_source = first_compact_source_vmem.at[:1]
        second_single_source = second_compact_source_vmem.at[:1]
    else:
        first_single_source = first_compact_source_vmem
        second_single_source = second_compact_source_vmem

    def stage_singleton_source(active_rows, destination, known_index=None):
        if singleton_block and batch_size % 16 == 0:
            active_index = jnp.sum(jnp.where(active_rows, jnp.arange(batch_size), 0))
            block = source[
                pl.ds(pl.multiple_of(active_index // 16 * 16, 16), 16), :expert_input_size
            ].astype(jnp.float32)
            within = jax.lax.broadcasted_iota(jnp.int32, block.shape, 0) == active_index % 16
            destination[...] = jnp.sum(
                jnp.where(within, block, 0.0), axis=0, keepdims=True
            ).astype(destination.dtype)
            return
        active_index = (jnp.sum(jnp.where(active_rows, jnp.arange(batch_size), 0))
                        if known_index is None else known_index)
        for row in range(batch_size):
            @pl.when(active_index == row)
            def copy_indexed_row(row=row):
                destination[...] = source[
                    row : row + 1, :expert_input_size
                ].astype(destination.dtype)

    def row_bitmask_words(active_rows):
        """The active rows as scalar bit words (32 rows per word)."""
        index = jnp.arange(batch_size)
        bits = active_rows.astype(jnp.int32) << (index % 32)
        return [
            jnp.sum(jnp.where(index // 32 == word, bits, 0))
            for word in range(-(-batch_size // 32))
        ]

    # B16's row plan is opt-in (``plan_sixteen_rows``): Kimi-K3's B16 program
    # takes more instruction-overlay waits with it.
    reuse_row_plan = stage_blocks and (batch_size in (32, 64, 96, 128, *DP2_PLAIN_BATCHES)
                                       or batch_size == 16 and plan_sixteen_rows)
    # 128 rows with the gathered output update: a compact group updates only the 8-row output tiles that hold its
    # rows (add_live_tiles).
    live_tiles = reuse_row_plan and batch_size == 128 and compact_capacity == 8 and output_gather

    def compact_row_positions(active_rows):
        # Counts and row indices are < 128, hence exact in FP32. This avoids
        # the split reductions used for unrestricted int32.
        count_dtype = jnp.float32 if reuse_row_plan else jnp.int32
        index = jnp.arange(batch_size)
        return jnp.sum(
            jnp.where(index[None, :] < index[:, None],
                      active_rows[None, :].astype(count_dtype), 0),
            axis=1,
        ).astype(jnp.int32)

    def compact_row_plan(active_rows, offset=0, before=None):
        if before is None:
            before = compact_row_positions(active_rows)
        # One ordered index list serves both input staging and output
        # selection. Invalid trailing entries must not select source row 0.
        selected = active_rows[None, :] & (
            before[None, :] == offset + jnp.arange(compact_capacity)[:, None]
        )
        indices = jnp.sum(
            jnp.where(selected, jnp.arange(batch_size).astype(jnp.float32)[None, :], 0.0), axis=1
        ).astype(jnp.int32)
        return indices, jnp.any(selected, axis=1)

    def stage_planned_rows(row_plan, destination):
        # A one-hot product selects the planned rows (exact: one BF16 term per
        # entry, zero rows past the plan) without a scalar read and a gather
        # per row.
        indices, valid = row_plan
        one_hot = (
            (indices[:, None] == jnp.arange(batch_size)[None, :]) & valid[:, None]
        ).astype(jnp.bfloat16)
        destination[...] = _dot(one_hot, source[:, :expert_input_size])

    def stage_planned_pair(first_plan, second_plan):
        # One one-hot product stages both experts: an eight-row operand pads to a 16-row tile anyway.
        one_hot = jnp.concatenate([
            ((indices[:, None] == jnp.arange(batch_size)[None, :]) & valid[:, None]).astype(jnp.float32)
            for indices, valid in (first_plan, second_plan)
        ]).astype(jnp.bfloat16)
        staged = _dot(one_hot, source[:, :expert_input_size])
        first_compact_source_vmem[...] = staged[:compact_capacity]
        second_compact_source_vmem[...] = staged[compact_capacity:]

    def stage_compact_rows(active_rows, destination, offset=0, row_plan=None):
        """Copy active rows offset .. offset + C - 1 (in row order) into
        ``destination`` [C, K] FP32 (the rest zero)."""
        if reuse_row_plan:
            if row_plan is None:
                row_plan = compact_row_plan(active_rows, offset)
            stage_planned_rows(row_plan, destination)
            return
        destination[...] = jnp.zeros(destination.shape, destination.dtype)
        if stage_blocks and batch_size == 16:
            # B16 stages rows with a scalar scan over the row bitmask.
            word, = row_bitmask_words(active_rows)

            def stage_block(block, position):
                first = pl.multiple_of(block * 16, 16)
                bits = (word >> (block * 16)) & 65535
                def stage_nonempty(position):
                    for row in range(16):
                        bit = (bits >> row) & 1
                        take = (bit != 0) & (position >= offset) & (position < offset + compact_capacity)

                        @pl.when(take)
                        def copy_block_row(row=row, position=position):
                            rows = source[pl.ds(first, 16), :expert_input_size]
                            destination[pl.ds(position - offset, 1), :] = (
                                rows[row : row + 1].astype(jnp.float32)
                            )

                        position = position + bit
                    return position

                return stage_nonempty(position)

            jax.lax.fori_loop(0, batch_size // 16, stage_block, jnp.int32(0))
            return
        if stage_blocks and batch_size % 16 == 0:
            index = jnp.arange(batch_size)
            active = active_rows.astype(jnp.int32)

            @pl.loop(0, batch_size // 16)
            def stage_block(block):
                first = pl.multiple_of(block * 16, 16)
                bits = jnp.sum(jnp.where(index // 16 == block, active << (index % 16), 0))
                position = jnp.sum(jnp.where(index < block * 16, active, 0))
                for row in range(16):
                    bit = (bits >> row) & 1
                    take = (bit != 0) & (position >= offset) & (position < offset + compact_capacity)

                    @pl.when(take)
                    def copy_block_row(row=row, position=position):
                        rows = source[pl.ds(first, 16), :expert_input_size]
                        destination[pl.ds(position - offset, 1), :] = (
                            rows[row : row + 1].astype(jnp.float32)
                        )

                    position = position + bit
            return
        words = row_bitmask_words(active_rows)
        position = jnp.int32(0)
        for row in range(batch_size):
            bit = (words[row // 32] >> (row % 32)) & 1
            if isinstance(offset, int) and offset == 0:  # static first pass
                take = bit != 0
            else:
                take = (bit != 0) & (position >= offset) & (position < offset + compact_capacity)

            @pl.when(take)
            def copy_active_row(row=row, position=position):
                destination[pl.ds(position - offset, 1), :] = source[
                    row : row + 1, :expert_input_size
                ].astype(jnp.float32)

            position = position + bit

    def compact_route_data(active_rows, current_slot_mask, offset=0, row_plan=None) -> tuple[Any, ...]:
        route_probabilities = jnp.sum(
            jnp.where(current_slot_mask, selected_probabilities, jnp.float32(0)),
            axis=1,
        ) / probability_totals
        if reuse_row_plan:
            if row_plan is None:
                row_plan = compact_row_plan(active_rows, offset)
            indices, valid = row_plan
            selected = (jnp.arange(batch_size)[:, None] == indices[None, :]) & valid[None, :]
            selector = selected.astype(jnp.bfloat16)
            in_pass = jnp.any(selected, axis=1)
            if live_tiles:
                # Each slot's route weight (one nonzero term, exact) for the live-tile update.
                slot_weights = jnp.sum(jnp.where(selected, route_probabilities[:, None], jnp.float32(0)), axis=0)
                return selector, jnp.where(in_pass, route_probabilities, jnp.float32(0)), (
                    indices, valid.astype(jnp.int32), slot_weights)
        else:
            before = compact_row_positions(active_rows)
            selector = (
                (before[:, None] - offset == jnp.arange(compact_capacity)[None, :])
                & active_rows[:, None]
            ).astype(jnp.bfloat16)
            in_pass = active_rows & (before >= offset) & (before < offset + compact_capacity)
        return selector, jnp.where(in_pass, route_probabilities, jnp.float32(0))

    def add_live_tiles(down_rows, indices, valid, slot_weights):
        """A compact group's output update at 128 rows over only the 8-row output tiles that hold its rows,
        from its row plan: one scalar word of the live tiles, then per set bit the tile rows' compact
        positions and route weights. Each updated row's gather, product and sum are those of the whole-batch
        update; the other rows would add their row times zero. ``valid``: int32 (a bool vector does not cross
        the callers' loop regions)."""
        valid = valid != 0
        tile_of = indices // 8
        slots = jnp.arange(compact_capacity)
        repeated = jnp.any(
            (slots[None, :] < slots[:, None]) & (tile_of[None, :] == tile_of[:, None]) & valid[None, :], axis=1)
        word = jnp.sum(jnp.where(valid & ~repeated, jnp.left_shift(1, tile_of), 0))
        down = down_rows.astype(jnp.float32)

        def update(remaining):
            tile = 31 - jax.lax.clz(remaining & -remaining)
            first = pl.multiple_of(tile * 8, 8)
            hit = (indices[None, :] == first + jnp.arange(8)[:, None]) & valid[None, :]
            position = jnp.sum(jnp.where(hit, slots[None, :], 0), axis=1)
            selected = jnp.take_along_axis(
                down, jnp.broadcast_to(position[:, None], (8, expert_output_size)),
                axis=0, mode="promise_in_bounds", wrap_negative_indices=False,
            )
            weights = jnp.sum(jnp.where(hit, slot_weights[None, :], jnp.float32(0)), axis=1)
            expert_output[pl.ds(first, 8), :expert_output_size] += selected * weights[:, None]
            return remaining & (remaining - 1)

        jax.lax.while_loop(lambda remaining: remaining != 0, update, word)

    def finish_compact_expert(
        active_rows, current_slot_mask, copies, first_row, column, slot,
        offset=0, wait_down=True, route_data=None, capacity=None,
    ):
        """Finish one expert whose active rows offset .. offset + C - 1 sit
        compacted in accumulator rows [first_row, first_row + C)."""
        rows = (pl.ds(pl.multiple_of(first_row, 8), compact_capacity) if share_compact_finish
                else slice(first_row, first_row + compact_capacity))
        gate_up = gate_up_accumulator[
            rows, (pl.ds(pl.multiple_of(column, 128), 2 * expert_width)
                   if share_compact_finish else slice(column, column + 2 * expert_width))
        ].astype(jnp.bfloat16).astype(jnp.float32)
        if capacity is not None:
            gate_up = gate_up[:capacity]
        middle = _gated_activation(
            gate_up[:, :expert_width], gate_up[:, expert_width:]
        )
        if capacity is not None:
            middle = jnp.pad(middle, ((0, compact_capacity - capacity), (0, 0)))
        gate_up_accumulator[rows, :expert_width] = middle.astype(jnp.float32)
        if wait_down:
            copies.down.wait()
            copies.down_scales.wait()
        expert_dot(
            gate_up_accumulator.at[rows, :expert_width],
            expert_down_vmem.at[slot],
            expert_down_scale_vmem.at[slot],
            down_accumulator.at[:compact_capacity],
            expert_width,
            expert_output_size,
            block_major=True,
            active=capacity,
        )
        if route_data is None:
            route_data = compact_route_data(active_rows, current_slot_mask, offset)
        if live_tiles and capacity is None:
            add_live_tiles(down_accumulator[:compact_capacity].astype(jnp.bfloat16), *route_data[2])
            return
        selector, output_weights = route_data[:2]
        down_rows = down_accumulator[:compact_capacity].astype(jnp.bfloat16)
        if output_gather:
            # Each output row gathers its compact row: a row out of this pass takes row 0 at weight zero.
            position = jnp.sum(
                jnp.where(selector != 0, jnp.arange(compact_capacity, dtype=jnp.int32)[None, :], 0), axis=1
            )
            selected = jnp.take_along_axis(
                down_rows.astype(jnp.float32),
                jnp.broadcast_to(position[:, None], (batch_size, expert_output_size)),
                axis=0, mode="promise_in_bounds", wrap_negative_indices=False,
            )
        else:
            selected = _dot(selector, down_rows) if capacity is None else _dot(selector[:, :capacity], down_rows[:capacity])
        expert_output[:, :expert_output_size] += selected * output_weights[:, None]


    compact_overflow = _use_compact_overflow(
        batch_size, group_pending_routes=group_pending_routes
    )
    # At B16, two compact gate tiles fill 16 rows but the down tile has 8.
    # Only compact overflow tests the down tile (not KernelConfig.compact_only
    # or b16_compact_experts=False).
    compact_only = gate_up_accumulator.shape[0] < batch_size or (
        compact_overflow and down_accumulator.shape[0] < batch_size
    )
    share_compact_finish = (
        SHARED_EXPERT_FINISHERS and batch_size in (16, 32, 64, 96, 128, *DP2_PLAIN_BATCHES) and compact_capacity == 8
        and (not compact_only or compact_overflow)
    )
    share_full_finish = share_compact_finish and not compact_only

    def run_expert_in_passes(active_rows, current_slot_mask, copies, row_count, slot, paired_gate=False):
        """One expert with more than C rows, C rows per pass (``sixteen_row_passes``: 2 C, two C-row halves
        sharing each converted gate/up tile, each half's products and finish those of its own C-row pass)."""
        copies.gate_up.wait()
        copies.gate_up_scales.wait()
        copies.down.wait()
        copies.down_scales.wait()

        before = compact_row_positions(active_rows) if reuse_row_plan else None
        def run_pass(index):
            offset = index * compact_capacity
            row_plan = compact_row_plan(active_rows, offset, before) if reuse_row_plan else None
            stage_compact_rows(active_rows, first_compact_source_vmem, offset, row_plan)
            if paired_gate:
                _paired_order_expert_gate_up(
                    first_compact_source_vmem,
                    expert_gate_up_vmem.at[slot],
                    expert_gate_up_scale_vmem.at[slot],
                    gate_up_accumulator.at[:compact_capacity, : 2 * expert_width],
                    expert_input_size, MXFP4_PAIR_TILE, pair_pieces=expert_pieces, short_pieces=expert_pieces_short_rows,
                )
            else:
                expert_dot(
                    first_compact_source_vmem,
                    expert_gate_up_vmem.at[slot],
                    expert_gate_up_scale_vmem.at[slot],
                    gate_up_accumulator.at[:compact_capacity, : 2 * expert_width],
                    expert_input_size,
                    2 * expert_width,
                )
            # Every pass owns its rows; finish it before reusing the compact
            # accumulator. Weight completions are consumed once, above.
            finish_compact_expert(
                active_rows, current_slot_mask, copies, 0, 0, slot,
                offset=offset, wait_down=False,
                route_data=compact_route_data(active_rows, current_slot_mask, offset, row_plan),
            )

        def run_pass_halves(index):
            offset = index * 2 * compact_capacity
            plans = [compact_row_plan(active_rows, offset + half * compact_capacity, before) for half in range(2)]
            stage_planned_pair(*plans)
            _paired_order_expert_gate_up(
                first_compact_source_vmem,
                expert_gate_up_vmem.at[slot],
                expert_gate_up_scale_vmem.at[slot],
                gate_up_accumulator.at[:compact_capacity, : 2 * expert_width],
                expert_input_size, MXFP4_PAIR_TILE, pair_pieces=True,
                second_source=second_compact_source_vmem,
                second_accumulator=gate_up_accumulator.at[compact_capacity:2 * compact_capacity, : 2 * expert_width],
            )
            for half in range(2):
                def finish_half(half=half):
                    finish_compact_expert(
                        active_rows, current_slot_mask, copies, half * compact_capacity, 0, slot,
                        offset=offset + half * compact_capacity, wait_down=False,
                        route_data=compact_route_data(
                            active_rows, current_slot_mask, offset + half * compact_capacity, plans[half]),
                    )

                if half:
                    pl.when(row_count > offset + compact_capacity)(finish_half)
                else:
                    finish_half()

        if sixteen_row_passes and paired_gate and expert_pieces and reuse_row_plan and compact_capacity == 8:
            # An expert of at most C rows (a pass pair's partner) keeps its one C-row pass.
            pl.when(row_count <= compact_capacity)(lambda: run_pass(0))
            pl.when(row_count > compact_capacity)(
                lambda: pl.loop(0, (row_count + 2 * compact_capacity - 1) // (2 * compact_capacity))(run_pass_halves))
            return
        pl.loop(0, (row_count + compact_capacity - 1) // compact_capacity)(run_pass)

    valid_routes = route_slots < local_route_counts[:, None]
    routes_are_shared = (not group_pending_routes) & jnp.all(
        local_route_counts == local_route_counts[0]
    ) & jnp.all(
        ~valid_routes
        | (selected_experts == selected_experts[0:1])
    )

    @pl.when(routes_are_shared & (not compact_only))
    def run_shared_routes():
        if compact_only:
            return
        def shared_expert_at(index):
            return jnp.sum(
                jnp.where(
                    route_slots[0] == index,
                    selected_experts[0],
                    jnp.int32(0),
                )
            ).astype(jnp.int32)

        def shared_probabilities_at(index):
            return jnp.sum(
                jnp.where(
                    route_slots == index,
                    selected_probabilities,
                    jnp.float32(0),
                ),
                axis=1,
            )

        def wait_for_gate_up(index, slot):
            copies = copy_expert(
                shared_expert_at(index), slot, down=False
            )
            copies.gate_up.wait()
            copies.gate_up_scales.wait()

        def wait_for_down(index, slot):
            copies = copy_expert(
                shared_expert_at(index), slot, gate_up=False
            )
            copies.down.wait()
            copies.down_scales.wait()

        def finish_shared_expert(index, slot, column):
            gate_up = gate_up_accumulator[
                :, column : column + 2 * expert_width
            ].astype(jnp.bfloat16).astype(jnp.float32)
            middle = _gated_activation(
                gate_up[:, :expert_width], gate_up[:, expert_width:]
            )
            gate_up_accumulator[:, :expert_width] = middle.astype(
                jnp.float32
            )
            wait_for_down(index, slot)
            expert_dot(
                gate_up_accumulator.at[:, :expert_width],
                expert_down_vmem.at[slot],
                expert_down_scale_vmem.at[slot],
                down_accumulator,
                expert_width,
                expert_output_size,
                block_major=batch_size >= 8,
            )
            route_weights = (
                shared_probabilities_at(index) / probability_totals
            )[:, None]
            expert_output[:, :expert_output_size] += (
                down_accumulator[...]
                .astype(jnp.bfloat16)
                .astype(jnp.float32)
                * route_weights
            )

            @pl.when(index + 4 < local_route_counts[0])
            def refill_expert():
                _start_async_copies(
                    copy_expert(shared_expert_at(index + 4), slot)
                )

        @pl.loop(0, local_route_counts[0] // 2)
        def run_shared_pair(pair):
            first = 2 * pair
            first_slot = first % 4
            second_slot = (first + 1) % 4
            wait_for_gate_up(first, first_slot)
            wait_for_gate_up(first + 1, second_slot)
            _paired_expert_gate_up(
                source,
                expert_gate_up_vmem,
                expert_gate_up_scale_vmem,
                gate_up_accumulator,
                first_slot,
                second_slot,
                expert_input_size,
                pair_pieces=expert_pieces, short_pieces=expert_pieces_short_rows,
            )
            finish_shared_expert(first, first_slot, 0)
            finish_shared_expert(
                first + 1, second_slot, 2 * expert_width
            )

        @pl.when(local_route_counts[0] % 2 == 1)
        def run_shared_tail():
            index = local_route_counts[0] - 1
            slot = index % 4
            wait_for_gate_up(index, slot)
            expert_dot(
                source,
                expert_gate_up_vmem.at[slot],
                expert_gate_up_scale_vmem.at[slot],
                gate_up_accumulator.at[:, : 2 * expert_width],
                expert_input_size,
                2 * expert_width,
            )
            finish_shared_expert(index, slot, 0)

    if group_pending_routes:
        # Each iteration serves every pending route of its two experts, so the
        # loop needs one iteration per two distinct experts, not per two
        # routes (local expert ids are < 128).
        if one_sequence:
            # Each expert's rows as bits: an iteration reads them as one scalar.
            expert_row_bits = jnp.zeros((1, 128), jnp.int32)
            row_bit = jax.lax.broadcasted_iota(jnp.int32, (batch_size, 128), 0)
            for route_slot in range(selected_expert_count):
                route_match = (
                    valid_routes[:, route_slot : route_slot + 1]
                    & (selected_experts[:, route_slot : route_slot + 1] == jnp.arange(128)[None, :])
                )
                expert_row_bits |= jnp.sum(jnp.where(route_match, jnp.left_shift(1, row_bit), 0), axis=0, keepdims=True)
            used = expert_row_bits != 0
        else:
            used = jnp.zeros((1, 128), jnp.bool_)
            for route_slot in range(selected_expert_count):
                used |= jnp.any(
                    valid_routes[:, route_slot : route_slot + 1]
                    & (selected_experts[:, route_slot : route_slot + 1] == jnp.arange(128)[None, :]),
                    axis=0,
                    keepdims=True,
                )
        pair_count = (jnp.sum(used.astype(jnp.int32)) + 1) // 2
    else:
        # Rows advance through their own route order, so one expert can be
        # visited more than once: bound the loop by the route count.
        pair_count = (jnp.sum(local_route_counts) + 1) // 2

    @pl.when(~routes_are_shared)
    def run_divergent_routes():
        # Reuse the choices already made for the next four-slot prefetch.
        # Other batch/routing combinations use the selector loop.
        carry_routes = (
            (batch_size in (2, 4) and not group_pending_routes)
            or (batch_size in (8, 16, 32, 64, 96, 128, *DP2_PLAIN_BATCHES) and group_pending_routes)
        )
        def pack(choice):
            return tuple(value.astype(jnp.int32) for value in choice)

        def unpack(choice):
            return (choice[0], *(value != 0 for value in choice[1:]))

        order_once = carry_routes and group_pending_routes and expert_order_once
        if order_once:
            expert_lanes = jnp.arange(128)[None, :]

        def next_used_scalar(words):
            """The lowest expert in the bit ``words`` (four scalars, 32 experts each), and the rest."""
            w0, w1, w2, w3 = words
            at_first = w0 != 0
            at_second = jnp.logical_not(at_first) & (w1 != 0)
            at_third = jnp.logical_not(at_first | at_second) & (w2 != 0)
            word = jnp.where(at_first, w0, jnp.where(at_second, w1, jnp.where(at_third, w2, w3)))
            base = jnp.where(at_first, 0, jnp.where(at_second, 32, jnp.where(at_third, 64, 96)))
            low = word & -word
            has_lowest = word != 0
            lowest = jnp.where(has_lowest, base + 31 - jax.lax.clz(low), 0)
            w0 = jnp.where(at_first, w0 ^ low, w0)
            w1 = jnp.where(at_second, w1 ^ low, w1)
            w2 = jnp.where(at_third, w2 ^ low, w2)
            w3 = jnp.where(at_first | at_second | at_third, w3, w3 ^ low)
            return lowest, has_lowest.astype(jnp.int32), (w0, w1, w2, w3)

        def next_used(remaining):
            """The lowest expert in ``remaining`` [1, 128], and the rest."""
            lowest = jnp.min(jnp.where(remaining != 0, expert_lanes.astype(jnp.float32), jnp.inf))
            has_lowest = lowest < 128
            return (
                jnp.where(has_lowest, lowest, 0).astype(jnp.int32),
                has_lowest.astype(jnp.int32),
                jnp.where(expert_lanes.astype(jnp.float32) == lowest, 0, remaining),
            )

        def expert_masks(expert, has_expert):
            mask = valid_routes & (selected_experts == expert) & has_expert
            return jnp.any(mask, axis=1), mask

        if order_once and expert_order_scalar:
            next_used = next_used_scalar
            # pyrefly: ignore[unbound-name]
            lane_word = expert_lanes // 32
            lane_bit = jnp.left_shift(1, expert_lanes % 32)
            used_words = tuple(
                jnp.sum(jnp.where(used & (lane_word == k), lane_bit, 0)) for k in range(4))
            first_used, has_first_used, remaining_used = next_used(used_words)
            second_used, has_second_used, remaining_used = next_used(remaining_used)
        elif order_once:
            first_used, has_first_used, remaining_used = next_used(used.astype(jnp.int32))
            second_used, has_second_used, remaining_used = next_used(remaining_used)
        elif carry_routes:
            initial_processed = jnp.zeros(selected_experts.shape, jnp.bool_)
            initial_first = next_expert(initial_processed)
            initial_second = next_expert(initial_processed | initial_first[3])

        def run_next_expert_pair(iteration, carry=None):
          if progress is not None:
            progress(iteration)
          with _phase("e_iteration"):
            select_scope = _phase_start("e_select")
            if order_once:
                first_expert, has_first, second_expert, has_second, remaining = carry
                third_expert, has_third, remaining = next_used(remaining)
                fourth_expert, has_fourth, remaining = next_used(remaining)
                has_first, has_second, has_third, has_fourth = (
                    value != 0 for value in (has_first, has_second, has_third, has_fourth)
                )
                if one_sequence:
                    # An expert's rows as a scalar bit word: its masks, count and row need no cross-lane work.
                    row_index = jnp.arange(batch_size)

                    def rows_of_expert(expert, has_expert):
                        bits = jnp.sum(jnp.where(expert_lanes == expert, expert_row_bits, 0))
                        bits = jnp.where(has_expert, bits, 0)
                        rows = (jnp.right_shift(bits, row_index) & 1) != 0
                        mask = valid_routes & (selected_experts == expert) & has_expert
                        return bits, rows, mask

                    first_bits, first_rows, first_slot_mask = rows_of_expert(first_expert, has_first)
                    second_bits, second_rows, second_slot_mask = rows_of_expert(second_expert, has_second)
                else:
                    first_rows, first_slot_mask = expert_masks(first_expert, has_first)
                    second_rows, second_slot_mask = expert_masks(second_expert, has_second)
            else:
                processed = processed_routes_vmem[:, :selected_expert_count] != 0
                (
                    first_expert,
                    first_rows,
                    first_slot_mask,
                    first_consumed,
                    has_first,
                ) = unpack(carry[0]) if carry_routes else next_expert(processed)
                (
                    second_expert,
                    second_rows,
                    second_slot_mask,
                    second_consumed,
                    has_second,
                ) = unpack(carry[1]) if carry_routes else next_expert(processed | first_consumed)
                processed_after_pair = processed | first_consumed | second_consumed
                (
                    third_expert,
                    third_rows,
                    third_slot_mask,
                    third_consumed,
                    has_third,
                ) = next_expert(processed_after_pair)
                (
                    fourth_expert,
                    fourth_rows,
                    fourth_slot_mask,
                    fourth_consumed,
                    has_fourth,
                ) = next_expert(processed_after_pair | third_consumed)

            current_base_slot = (iteration % 2) * 2
            next_base_slot = ((iteration + 1) % 2) * 2
            first_copies = copy_expert(first_expert, current_base_slot)
            second_copies = copy_expert(second_expert, current_base_slot + 1)
            third_copies = copy_expert(third_expert, next_base_slot)
            fourth_copies = copy_expert(fourth_expert, next_base_slot + 1)

            should_prefetch_third = has_third & (iteration != 0)
            should_prefetch_fourth = has_fourth & (iteration != 0)

            @pl.when(should_prefetch_third)
            def prefetch_third():
                _start_async_copies(third_copies)

            @pl.when(should_prefetch_fourth)
            def prefetch_fourth():
                _start_async_copies(fourth_copies)

            _phase_end(select_scope)

            def execute_full_pair():
                first_copies.gate_up.wait()
                first_copies.gate_up_scales.wait()
                second_copies.gate_up.wait()
                second_copies.gate_up_scales.wait()
                _paired_expert_gate_up(
                    source,
                    expert_gate_up_vmem,
                    expert_gate_up_scale_vmem,
                    gate_up_accumulator,
                    current_base_slot,
                    current_base_slot + 1,
                    expert_input_size,
                    pair_pieces=expert_pieces, short_pieces=expert_pieces_short_rows,
                )
                if not share_full_finish and one_sequence:
                    finish_expert_pair(
                        (first_rows, first_slot_mask, first_copies, current_base_slot),
                        (second_rows, second_slot_mask, second_copies, current_base_slot + 1),
                    )
                elif not share_full_finish:
                    finish_expert(
                        first_rows,
                        first_slot_mask,
                        first_copies,
                        0,
                        current_base_slot,
                    )
                    finish_expert(
                        second_rows,
                        second_slot_mask,
                        second_copies,
                        2 * expert_width,
                        current_base_slot + 1,
                    )

            def execute_full_tail():
                first_copies.gate_up.wait()
                first_copies.gate_up_scales.wait()
                expert_dot(
                    source,
                    expert_gate_up_vmem.at[current_base_slot],
                    expert_gate_up_scale_vmem.at[current_base_slot],
                    gate_up_accumulator.at[:, : 2 * expert_width],
                    expert_input_size,
                    2 * expert_width,
                )
                if not share_full_finish:
                    finish_expert(
                        first_rows,
                        first_slot_mask,
                        first_copies,
                        0,
                        current_base_slot,
                    )

            # From B8, staging a singleton route's one active row is cheaper
            # than a full padded MXU tile. At B2/B4 the selection overhead
            # offsets the saved padded work.
            if batch_size >= 8:
                if order_once and one_sequence:
                    def eight_bit_count(bits):
                        bits = bits - (jnp.right_shift(bits, 1) & 0x55)
                        bits = (bits & 0x33) + (jnp.right_shift(bits, 2) & 0x33)
                        return (bits + jnp.right_shift(bits, 4)) & 0x0f

                    # pyrefly: ignore[unbound-name]
                    first_row_count = eight_bit_count(first_bits)
                    # pyrefly: ignore[unbound-name]
                    second_row_count = eight_bit_count(second_bits)
                    first_index = 31 - jax.lax.clz(first_bits & -first_bits)
                    second_index = 31 - jax.lax.clz(second_bits & -second_bits)
                elif order_once:
                    first_row_count, second_row_count = (
                        jnp.sum(rows.astype(jnp.float32)).astype(jnp.int32) for rows in (first_rows, second_rows)
                    )
                else:
                    first_row_count = jnp.sum(first_rows.astype(jnp.int32))
                    second_row_count = jnp.sum(second_rows.astype(jnp.int32))
                compact_pair = (
                    has_first
                    & has_second
                    & (first_row_count == 1)
                    & (second_row_count == 1)
                )

                first_plan = compact_row_plan(first_rows) if reuse_row_plan else None
                second_plan = compact_row_plan(second_rows) if reuse_row_plan else None

                @pl.when(compact_pair)
                @_scoped("e_single_pair")
                def execute_compact_pair():
                    first_copies.gate_up.wait()
                    first_copies.gate_up_scales.wait()
                    second_copies.gate_up.wait()
                    second_copies.gate_up_scales.wait()
                    stage_singleton_source(
                        first_rows, first_single_source,
                        first_index if one_sequence and order_once else None,
                    )
                    stage_singleton_source(
                        second_rows, second_single_source,
                        second_index if one_sequence and order_once else None,
                    )
                    _paired_expert_gate_up(
                        first_single_source,
                        expert_gate_up_vmem,
                        expert_gate_up_scale_vmem,
                        gate_up_accumulator.at[:2],
                        current_base_slot,
                        current_base_slot + 1,
                        expert_input_size,
                        second_source=second_single_source,
                        pair_pieces=expert_pieces, short_pieces=expert_pieces_short_rows,
                    )
                    finish_singleton_expert(
                        first_rows,
                        first_slot_mask,
                        first_copies,
                        0,
                        0,
                        current_base_slot,
                        first_index if one_sequence and order_once else None,
                    )
                    finish_singleton_expert(
                        second_rows,
                        second_slot_mask,
                        second_copies,
                        1,
                        2 * expert_width,
                        current_base_slot + 1,
                        second_index if one_sequence and order_once else None,
                    )

                if compact_capacity > 1:
                    multi_pair = (
                        has_first & has_second & ~compact_pair
                        & (first_row_count <= compact_capacity)
                        & (second_row_count <= compact_capacity)
                    )

                    @pl.when(multi_pair)
                    @_scoped("e_multi_pair")
                    def execute_compact_multi_pair():
                        first_copies.gate_up.wait()
                        first_copies.gate_up_scales.wait()
                        second_copies.gate_up.wait()
                        second_copies.gate_up_scales.wait()
                        if (output_gather or paired_staging) and reuse_row_plan:
                            stage_planned_pair(first_plan, second_plan)
                        else:
                            stage_compact_rows(first_rows, first_compact_source_vmem, row_plan=first_plan)
                            stage_compact_rows(second_rows, second_compact_source_vmem, row_plan=second_plan)
                        def project_pair(capacity=None):
                            _paired_expert_gate_up(
                                first_compact_source_vmem,
                                expert_gate_up_vmem,
                                expert_gate_up_scale_vmem,
                                gate_up_accumulator.at[:2 * compact_capacity],
                                current_base_slot,
                                current_base_slot + 1,
                                expert_input_size,
                                second_source=second_compact_source_vmem,
                                active_capacity=capacity,
                                pair_pieces=expert_pieces, short_pieces=expert_pieces_short_rows,
                            )

                        if share_compact_finish:
                            # Keep native eight-row staging and finishers. Narrow only the register
                            # operands of gate/up, preserving its scale and FP32 reduction order.
                            largest = jnp.maximum(first_row_count, second_row_count)
                            previous = 1
                            for capacity in (2, 4, 8):
                                @pl.when((largest > previous) & (largest <= capacity))
                                @_scoped(f"e_capacity_{capacity}")
                                def execute_capacity(capacity=capacity):
                                    project_pair(capacity)
                                previous = capacity
                        else:
                            project_pair()
                            finish_compact_expert(
                                first_rows, first_slot_mask, first_copies,
                                0, 0, current_base_slot,
                            )
                            finish_compact_expert(
                                second_rows, second_slot_mask, second_copies,
                                compact_capacity, 2 * expert_width, current_base_slot + 1,
                            )
                else:
                    multi_pair = jnp.bool_(False)

                @pl.when(has_first & has_second & ~compact_pair & ~multi_pair)
                @_scoped("e_pass_pair")
                def execute_noncompact_pair():
                    if compact_only:
                        run_expert_in_passes(
                            first_rows, first_slot_mask, first_copies,
                            first_row_count, current_base_slot,
                            paired_gate=compact_overflow,
                        )
                        run_expert_in_passes(
                            second_rows, second_slot_mask, second_copies,
                            second_row_count, current_base_slot + 1,
                            paired_gate=compact_overflow,
                        )
                    else:
                        execute_full_pair()

                compact_tail = (
                    has_first & ~has_second & (first_row_count == 1)
                )

                @pl.when(compact_tail)
                @_scoped("e_single_tail")
                def execute_compact_tail():
                    first_copies.gate_up.wait()
                    first_copies.gate_up_scales.wait()
                    stage_singleton_source(
                        first_rows, first_single_source
                    )
                    expert_dot(
                        first_single_source,
                        expert_gate_up_vmem.at[current_base_slot],
                        expert_gate_up_scale_vmem.at[current_base_slot],
                        gate_up_accumulator.at[:1, : 2 * expert_width],
                        expert_input_size,
                        2 * expert_width,
                    )
                    finish_singleton_expert(
                        first_rows,
                        first_slot_mask,
                        first_copies,
                        0,
                        0,
                        current_base_slot,
                    )

                if compact_capacity > 1:
                    multi_tail = (
                        has_first & ~has_second & (first_row_count != 1)
                        & (first_row_count <= compact_capacity)
                    )

                    @pl.when(multi_tail)
                    def execute_compact_multi_tail():
                        first_copies.gate_up.wait()
                        first_copies.gate_up_scales.wait()
                        stage_compact_rows(first_rows, first_compact_source_vmem, row_plan=first_plan)
                        expert_dot(
                            first_compact_source_vmem,
                            expert_gate_up_vmem.at[current_base_slot],
                            expert_gate_up_scale_vmem.at[current_base_slot],
                            gate_up_accumulator.at[:compact_capacity, : 2 * expert_width],
                            expert_input_size,
                            2 * expert_width,
                        )
                        if not share_compact_finish:
                            finish_compact_expert(
                                first_rows, first_slot_mask, first_copies,
                                0, 0, current_base_slot,
                            )
                else:
                    multi_tail = jnp.bool_(False)

                @pl.when(
                    has_first
                    & ~has_second
                    & (first_row_count != 1)
                    & ~multi_tail
                )
                def execute_noncompact_tail():
                    if compact_only:
                        run_expert_in_passes(
                            first_rows, first_slot_mask, first_copies,
                            first_row_count, current_base_slot,
                        )
                    else:
                        execute_full_tail()
                if share_full_finish:
                    @pl.when(has_first & ~compact_pair & ~multi_pair & ~compact_tail & ~multi_tail)
                    @_scoped("e_pass_finish")
                    def execute_full_finish():
                        def route_weights(rows, mask):
                            probability = jnp.sum(jnp.where(mask, selected_probabilities, jnp.float32(0)), axis=1) / probability_totals
                            return jnp.where(rows, probability, jnp.float32(0))
                        first_weights = route_weights(first_rows, first_slot_mask)
                        second_weights = route_weights(second_rows, second_slot_mask)
                        @pl.loop(0, jnp.where(has_second, 2, 1))
                        def selected_expert(index):
                            first = index == 0
                            output_weights = jnp.where(first, first_weights, second_weights)
                            expert = jnp.where(first, first_expert, second_expert)
                            slot = current_base_slot + index
                            copies = copy_expert(expert, slot)
                            finish_expert(None, None, copies, index * 2 * expert_width, slot, output_weights)
                if share_compact_finish:
                    @pl.when(multi_pair | multi_tail)
                    @_scoped("e_multi_finish")
                    def execute_compact_finish():
                        first_route = compact_route_data(first_rows, first_slot_mask, row_plan=first_plan)
                        second_route = compact_route_data(second_rows, second_slot_mask, row_plan=second_plan)
                        def finish_selected():
                            @pl.loop(0, jnp.where(has_second, 2, 1))
                            def selected_expert(index):
                                first = index == 0
                                route_data = jax.tree.map(
                                    lambda one, other: jnp.where(first, one, other), first_route, second_route)
                                expert = jnp.where(first, first_expert, second_expert)
                                slot = current_base_slot + index
                                copies = copy_expert(expert, slot)

                                def finish_at(capacity):
                                    finish_compact_expert(None, None, copies, index * compact_capacity,
                                                          index * 2 * expert_width, slot,
                                                          route_data=route_data,
                                                          capacity=capacity)

                                finish_at(None)
                        finish_selected()
            else:
                @pl.when(has_first & has_second)
                def execute_pair():
                    execute_full_pair()

                @pl.when(has_first & ~has_second)
                def execute_tail():
                    execute_full_tail()

            if order_once:
                return (
                    third_expert,
                    has_third.astype(jnp.int32),
                    fourth_expert,
                    has_fourth.astype(jnp.int32),
                    remaining,
                )
            processed_routes_vmem[:, :selected_expert_count] = jnp.where(
                first_consumed | second_consumed,
                jnp.int32(1),
                processed_routes_vmem[:, :selected_expert_count],
            )
            if carry_routes:
                return (
                    pack((third_expert, third_rows, third_slot_mask, third_consumed, has_third)),
                    pack((fourth_expert, fourth_rows, fourth_slot_mask, fourth_consumed, has_fourth)),
                )

        if order_once:
            jax.lax.fori_loop(
                0, pair_count, run_next_expert_pair,
                (first_used, has_first_used, second_used, has_second_used, remaining_used),
            )
        elif carry_routes:
            jax.lax.fori_loop(0, pair_count, run_next_expert_pair, (pack(initial_first), pack(initial_second)))
        else:
            @pl.loop(0, pair_count)
            def run_original_expert_pair(iteration):
                run_next_expert_pair(iteration)


def _staging_slot_rows(payload_rows: int) -> int:
    """A staged per-pair payload's slot: whole 16-row BF16 tiles."""
    return -(-payload_rows // 16) * 16


def projection_staging_scratch(
    batch_size: int, attention_dp: int = 1, single_owner: bool = False, own_rows: int = 0, row_parts: int = 1,
) -> tuple[Any, ...]:
    """Above B32: send/receive staging of the attention projection's four
    per-pair payloads ([2, 4 * slot, 128] BF16), or with single row owners its
    eight per-rank payloads. ``own_rows``: the most rows a core owns under an
    uneven own-row split (ATTENTION_OUTPUT_OWN_ROWS_SHAPES), whose eight receive
    slots are that core's, each in ``row_parts`` slots of whole tiles (_OwnRowPartsReduction)."""
    if batch_size <= 32:
        return ()
    payload_rows = (batch_size // attention_dp // 4) * 3584 // 128
    if single_owner:
        return (tpu.VMEM((2, 8 * _staging_slot_rows(payload_rows // 2), 128), jnp.bfloat16),)
    slots = max(4 * _staging_slot_rows(payload_rows),
                8 * row_parts * _staging_slot_rows(own_rows // row_parts * 3584 // 128))
    return (tpu.VMEM((2, slots, 128), jnp.bfloat16),)


def routed_send_scratch(batch_size: int) -> tuple[Any, ...]:
    """Above B32: the routed reduce-scatter's send side (eight lanes' tokens)."""
    if batch_size <= 32:
        return ()
    return (tpu.VMEM((8 * 14 * -(-batch_size // 8), 128), jnp.float32),)



# The B256 VMEM profile (config.vmem_profile): a set of layout choices that fit the batch-256 decoder in VMEM. ``stack`` sets it for the batch it
# compiles; the helpers below read it while tracing. Off at every batch the decoder compiled before B256.
_VMEM_PROFILE = threading.local()  # per thread: the decoder's batch sizes compile in worker threads


def _vmem_profile() -> bool:
    return getattr(_VMEM_PROFILE, "on", False)


def _set_vmem_profile(batch_size: int) -> None:
    profile = _config().vmem_profile
    _VMEM_PROFILE.on = profile > 0 or (profile < 0 and batch_size >= 192 and _config().attention_dp == 2)

def _shared_reduction_chunks(batch_size: int) -> int:
    """``config.shared_reduction_chunks`` (four with the B256 VMEM profile) where it applies (a batch above 32 whose chunks are whole 8-row tiles), else 1."""
    count = _config().shared_reduction_chunks or (4 if _vmem_profile() else 0)
    if count > 1 and batch_size > 32 and batch_size % (8 * count) == 0:
        return count
    return 1


def _in_stream_tail_unit_tokens(tokens_per_lane: int) -> int:
    """Rows of one block of the in-stream routed tail (IN_STREAM_ROUTED_TAIL_SHAPES) for lanes of ``tokens_per_lane`` tokens."""
    return IN_STREAM_TAIL_TOKENS if tokens_per_lane % IN_STREAM_TAIL_TOKENS == 0 else IN_STREAM_TAIL_PAIRED_TOKENS


def _pair_lane_rows(batch_size: int) -> int:
    """FP32 rows of one pair-assembly lane: (batch / 4) * 3584 / 128 BF16 rows, two to a word."""
    return -(-(7 * batch_size // 2) // 8) * 8


def communication_scratch(
    batch_size: int = 1, attention_dp: int = 1, single_owner: bool = False, in_stream_tail: bool = False,
    tail_by_units: bool = False,
) -> tuple[Any, ...]:
    """Shared for the entire fused stack, including the reduction sequence. ``in_stream_tail``: IN_STREAM_ROUTED_TAIL_SHAPES, whose
    tail units take 4 more receive semaphores a block of a lane; ``tail_by_units`` (IN_STREAM_TAIL_BY_UNITS_SHAPES) 2 more a block
    and 7 more for the gather."""
    # FP32 transport rows per token: 28 for shared outputs and attention
    # projections, 14 for routed outputs, in separate buffers. Above B8 only
    # layer 0's dense all-reduce carries the whole batch; it runs in 8-row
    # halves, so B16 keeps the B8 capacity.
    wide_reduction_rows = max(64, 28 * (min(batch_size, 8) if batch_size <= 16 else 16))
    # Above B32 the host exchange grows with the attention projection's
    # per-pair payloads (staged in projection_staging_scratch).
    host_reduction_rows = max(
        wide_reduction_rows, 7 * batch_size // attention_dp if batch_size > 32 else 0
    )
    # The shared-expert reduce-scatter receives 4 rows per token in each lane
    # and host stage.
    wide_reduction_rows = max(wide_reduction_rows, 4 * batch_size // _shared_reduction_chunks(batch_size))
    host_reduction_rows = max(host_reduction_rows, 4 * batch_size // _shared_reduction_chunks(batch_size))
    if attention_dp > 1:
        # The DP MoE-input gather's 4 * DP row wires use lanes 4..7, each lane
        # whole wire slots of a rank's rows (_gather_dp_moe_rows; none at DP2's
        # B2 and B4, whose one row owner holds every row).
        if _vmem_profile():
            # The gathers' wires are in HBM: lanes 2 and 3 only carry the attention projection's pair payload, (B / 4) * 3584 / 128 BF16 rows
            # (3.5 B FP32 rows), and the shared reduction's receive rows are 4 B / chunks (above).
            wide_reduction_rows = max(wide_reduction_rows, -(-7 * batch_size // 2))
        elif (not _vmem_profile()):  # experiment: what needs the 7 rows a token?
            wide_reduction_rows = max(wide_reduction_rows, 7 * batch_size)
            payload = batch_size // (4 * attention_dp) * 7168 // 128
            stride = -(-payload // 16) * 16
            if stride:
                unit = math.lcm(8, stride // math.gcd(stride, 16))
                wide_reduction_rows = -(-wide_reduction_rows // unit) * unit
            if single_owner and payload % 32:
                # Single owners' halves on whole tiles of their own (_gather_dp_moe_rows' padded slots).
                wide_reduction_rows = max(wide_reduction_rows, 2 * _staging_slot_rows(payload // 2))
    # The eight-lane routed reduce-scatter pads the batch to whole tokens per lane.
    if _vmem_profile():
        # Scratch-tree experiment: the pair lanes move to their own buffer (pair_lanes), so these eight lanes only carry the shared
        # reduction's receive rows (4 B / chunks) and layer 0's dense scatter (8 rows x 7168 / 128 / 2 = 224 packed rows).
        assert _vmem_profile()
        wide_reduction_rows = max(64, 4 * batch_size // _shared_reduction_chunks(batch_size), 224)
    padded_tokens = 8 * -(-batch_size // 8) if batch_size in (6, *SCATTER_BATCHES) else batch_size
    expert_reduction_rows = max(32, 14 * padded_tokens)
    expert_host_rows = expert_reduction_rows
    if batch_size > 32:
        # One lane's tokens per source lane (send side: routed_send_scratch);
        # the host buffer also carries the shared-expert shard sends.
        expert_reduction_rows = 14 * -(-batch_size // 8)
        expert_host_rows = max(expert_reduction_rows, 8 * batch_size // _shared_reduction_chunks(batch_size))
    tokens_per_lane = -(-batch_size // 8)
    tail_parts = tokens_per_lane // _in_stream_tail_unit_tokens(tokens_per_lane)
    # Whole 8-row FP32 tiles: padded strides make the reductions' ref reshapes
    # fail to compile ("reshape on a non-contiguous memref").
    wide_reduction_rows, expert_reduction_rows, host_reduction_rows, expert_host_rows = (
        -(-rows // 8) * 8
        for rows in (wide_reduction_rows, expert_reduction_rows, host_reduction_rows, expert_host_rows))
    return (
        tpu.VMEM((8, wide_reduction_rows, 128), jnp.float32),
        # scratch-tree experiment (VAR_EXPERT_LOCAL_ALIAS): the routed tail's in-host receive slots are a view of latent_gather
        tpu.VMEM((8, 8, 128) if _vmem_profile() else (8, expert_reduction_rows, 128), jnp.float32),
        tpu.VMEM((4, host_reduction_rows, 128), jnp.float32),
        tpu.VMEM((4, expert_host_rows, 128), jnp.float32),
        # Attention's group-gather features of every held shard, in native
        # 16-row backing (active rows via _bf16_rows_view).
        tpu.VMEM((max(16, -(-batch_size // 16) * 16), 1024 * attention_dp), jnp.bfloat16),
        # Above B32 (always token-scattered) attention writes only each
        # pair's batch / 4 rows here.
        tpu.VMEM(
            (max(16, -(-(batch_size // 4 if batch_size >= 64 else batch_size) // 16) * 16), 7168),
            jnp.bfloat16,
        ),
        tpu.SemaphoreType.DMA((16,)),
        tpu.SemaphoreType.DMA((
            max(16, IN_STREAM_TAIL_SEMAPHORE + 4 * tail_parts + (2 * tail_parts + 7 if tail_by_units else 0)) if in_stream_tail else 16,
        )),
        tpu.SMEM((1,), jnp.int32),
        tpu.VMEM((batch_size, 4096), jnp.bfloat16),
    )


TensorLike = jax_typing.ArrayLike | jax.ShapeDtypeStruct


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True, slots=True)
class AttentionCommunicationWorkspace:
    """Collective transport storage shared by attention and MoE layers."""

    shared_local_reduction_vmem: Any  # [8, rows, 128] FP32; rows: see communication_scratch
    expert_local_reduction_vmem: Any  # [8, rows, 128] FP32
    shared_host_reduction_vmem: Any  # [4, rows, 128] FP32
    expert_host_reduction_vmem: Any  # [4, rows, 128] FP32
    attention_features_vmem: Any  # [16 * n, 1024 * attention_dp] BF16
    attention_output_vmem: Any  # [16 * n, 7168] BF16
    send_semaphores: Any  # [16]
    receive_semaphores: Any  # [16]; more with in_stream_routed_tail (communication_scratch)
    reduction_phase: Any  # [1]
    latent_gather_vmem: Any  # [batch_size, 4096]
    projection_staging_vmem: Any = None  # above B32: [2, slots, 128] BF16 (projection_staging_scratch)
    routed_send_vmem: Any = None  # above B32: [8 * lane payload, 128] FP32
    attention_gather_vmem: Any = None  # B4: private final-gather packets
    routed_consumed: Any = None  # routed reduce-scatter: host-mates done reading their slots (by groups: routed_group_consumed)
    shared_consumed: Any = None  # chunked shared reduction: [2] peers done reading a chunk's lanes / host slots
    pair_semaphores: Any = None  # the rank pair's half-wire swap: DP MoE-input gather, pair-split routed gather
    pair_ready: Any = None  # rows mixed by core or own attention rows: the other core's own wire takes this core's part
    # moe's routed_tail_by_groups: [2, ROUTED_TAIL_MAX_GROUPS] DMA, a group's in-host partials / host sums landed; [ROUTED_TAIL_MAX_GROUPS
    # + 1] REGULAR, host-mates done reading a group's receive rows, then (last) cross-host peers' host slots free
    routed_group_receives: Any = None
    routed_group_consumed: Any = None
    output_pair_semaphores: Any = None  # ATTENTION_OUTPUT_BY_CORE_SHAPES: (send, receive) of the own residual rows' copy
    output_chunk_semaphores: Any = ()  # ... and of each later row chunk of the attention output's reduce-scatter
    output_part_semaphores: Any = None  # ATTENTION_OUTPUT_DEEP_PARTS: (send, receive) of the column parts' own hops
    moe_gather_hbm: Any = None  # scratch-tree experiment (VAR_GATHER_HBM): the MoE-input gather's wires in HBM
    moe_gather_swap_receives: Any = None  # ... and its pair swap's receive semaphores, one per wire slot, then one per forwarded slot and the cross chunks'
    attn_gather_hbm: Any = None  # ... and the pre-attention gather's
    pair_lanes_vmem: Any = None  # scratch-tree experiment (VAR_SPLIT_LOCAL): the attention projection's pair send / receive, [2, rows, 128] FP32


class _ScopedWait:
    """An async copy whose wait is traced as the e_wait phase."""

    def __init__(self, copy):
        self.copy = copy

    def start(self):
        self.copy.start()

    def wait(self):
        with _phase("e_wait"):
            self.copy.wait()


def _start_async_copies(copies: SimpleNamespace) -> None:
    for copy in vars(copies).values():
        if copy is not None:
            copy.start()


def _gather_output_shards(
    output_vmem,
    send_semaphores,
    receive_semaphores,
    semaphore_slot,
) -> None:
    rank = jax.lax.axis_index("tp")
    local_shard = output_vmem.at[:, pl.ds((rank % 8) * 1024, 1024)]
    for offset in (7, 6, 5, 3, 4, 2, 1):
        tpu.make_async_remote_copy(
            local_shard,
            local_shard,
            send_semaphores.at[semaphore_slot],
            receive_semaphores.at[semaphore_slot],
            device_id=(rank ^ offset,),
            device_id_type=pl.DeviceIdType.MESH,
        ).start()
    received_shards = output_vmem.at[:, : 7 * 1024]
    tpu.make_async_copy(
        received_shards,
        received_shards,
        send_semaphores.at[semaphore_slot],
    ).wait()
    tpu.make_async_copy(
        received_shards,
        received_shards,
        receive_semaphores.at[semaphore_slot],
    ).wait()


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True, slots=True)
class MixtureOfExpertsWeights:
    """MoE parameters and persistent resources for asynchronous weight copies."""

    routing_projection: TensorLike  # [hidden_size, 896]
    routing_projection_vmem: Any  # [1, hidden_size, 512]
    routing_copy_semaphores: Any  # [2]
    routing_bias: TensorLike  # [1, 896]
    latent_input_projection: TensorLike  # [hidden_size, 128]
    latent_output_projection: TensorLike  # [expert_output_size, 1024]
    latent_output_projection_vmem: Any  # [expert_output_size, 1024]
    latent_output_copy_semaphore: Any  # scalar DMA semaphore
    latent_normalization: TensorLike  # [1, padded_latent_size]
    shared_gate_up_projection: TensorLike  # [hidden_size, 2 * shared_width]
    shared_down_projection: TensorLike  # [shared_width, hidden_size]
    # Packed MXFP4: [local_experts, expert_input_size / 8, 2 * expert_width].
    expert_gate_up_projection: TensorLike
    expert_gate_up_projection_vmem: Any  # [4, ...]
    expert_gate_up_scales: TensorLike
    expert_gate_up_scales_vmem: Any  # [4, ...]
    # Packed MXFP4: [local_experts, expert_width / 8, expert_output_size].
    expert_down_projection: TensorLike
    expert_down_projection_vmem: Any  # [4, ...]
    expert_down_scales: TensorLike
    expert_down_scales_vmem: Any  # [4, ...]
    expert_copy_semaphores: Any  # [4, 4]

    def _copy_routing_projection(
        self,
        *,
        wait: bool,
        initialize_padding: bool = True,
    ) -> None:
        lane = jax.lax.axis_index("tp") % 2

        @pl.when(lane == 0)
        def copy_full_half():
            copy = tpu.make_async_copy(
                self.routing_projection.at[:, :512],
                self.routing_projection_vmem.at[0],
                self.routing_copy_semaphores.at[0],
            )
            copy.wait() if wait else copy.start()

        @pl.when(lane == 1)
        def copy_tail():
            if not wait and initialize_padding:
                self.routing_projection_vmem[0, :, 384:] = jnp.zeros(
                    (self.routing_projection.shape[0], 128),
                    jnp.bfloat16,
                )
            copy = tpu.make_async_copy(
                self.routing_projection.at[:, pl.ds(512, 384)],
                self.routing_projection_vmem.at[0, :, :384],
                self.routing_copy_semaphores.at[0],
            )
            copy.wait() if wait else copy.start()

    def start_routing_projection_copy(
        self, *, initialize_padding: bool = True
    ) -> None:
        self._copy_routing_projection(
            wait=False,
            initialize_padding=initialize_padding,
        )

    def wait_for_routing_projection_copy(self) -> None:
        self._copy_routing_projection(wait=True)

    def make_latent_output_copy(self):
        return tpu.make_async_copy(
            self.latent_output_projection,
            self.latent_output_projection_vmem,
            self.latent_output_copy_semaphore,
        )

    def make_expert_copies(
        self,
        expert,
        slot,
        *,
        gate_up: bool = True,
        down: bool = True,
    ) -> SimpleNamespace:
        return SimpleNamespace(
            gate_up=(
                tpu.make_async_copy(
                    self.expert_gate_up_projection.at[expert],
                    self.expert_gate_up_projection_vmem.at[slot],
                    self.expert_copy_semaphores.at[slot, 0],
                )
                if gate_up
                else None
            ),
            gate_up_scales=(
                tpu.make_async_copy(
                    self.expert_gate_up_scales.at[expert],
                    self.expert_gate_up_scales_vmem.at[slot],
                    self.expert_copy_semaphores.at[slot, 1],
                )
                if gate_up
                else None
            ),
            down=(
                tpu.make_async_copy(
                    self.expert_down_projection.at[expert],
                    self.expert_down_projection_vmem.at[slot],
                    self.expert_copy_semaphores.at[slot, 2],
                )
                if down
                else None
            ),
            down_scales=(
                tpu.make_async_copy(
                    self.expert_down_scales.at[expert],
                    self.expert_down_scales_vmem.at[slot],
                    self.expert_copy_semaphores.at[slot, 3],
                )
                if down
                else None
            ),
        )


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True, slots=True)
class MixtureOfExpertsWorkspace:
    """Persistent VMEM and semaphores used by one MoE invocation."""

    selected_experts_vmem: Any  # [batch_size, 128]
    selected_probabilities_vmem: Any  # [batch_size, 128]
    local_route_counts_vmem: Any  # [batch_size, 128]
    probability_totals_vmem: Any  # [batch_size, 128]
    routing_scores_vmem: Any  # [batch_size, 1024]
    shared_outputs_vmem: Any  # [batch_size, hidden_size]
    routed_outputs_vmem: Any  # [batch_size, padded_latent_size]
    gate_up_accumulator_vmem: Any  # [rows, 4 * expert_width]; rows: _expert_accumulator_rows
    down_accumulator_vmem: Any  # [rows, expert_output_size]
    processed_routes_vmem: Any  # [batch_size, 128]
    first_compact_source_vmem: Any  # [max(1, _compact_rows), expert_input_size]
    second_compact_source_vmem: Any  # [max(1, _compact_rows), expert_input_size]
    shared_send_semaphores: Any  # [10]
    shared_receive_semaphores: Any  # [10]
    output_vmem: Any  # [batch_size, 8192] or token-scatter transport shape
    output_send_semaphores: Any  # [2] or [8]: the token-scatter transport's seven peers, then its pair swap
    output_receive_semaphores: Any  # [2] or [8]
    latent_send_semaphores: Any  # [2]
    latent_receive_semaphores: Any  # [24]: source kind * 2 + parity (moe's latent_shard_copy; the direct gather uses [parity])
    # Sharded routing only: this pair's selection rows and everyone's.
    selection_source_vmem: Any = None  # [batch_size / 4, 128] FP32
    selections_vmem: Any = None  # [batch_size, 128] FP32


def latent_gather_selection_of(index_keys: bool, attention_dp: int, batch_size: int, sequence_rows: int) -> int:
    """The route selection at which the MoE's latent all-gather starts; negative: before the route's scores, as at
    Kimi-K3.1's DCP32 B16x4 verify."""
    if not index_keys:
        return 3
    if attention_dp > 1:
        return -1
    compile_size = batch_size // sequence_rows
    if sequence_rows > 1 and compile_size in _config().dcp32_latent_gather_first_verify_batches:
        return -1
    if mla_dcp.verify_shape(batch_size, sequence_rows) == (16, 4):
        return -1
    return 0 if compile_size == 1 else 3


def moe(
    hidden_ref: TensorLike,  # [batch_size, hidden_size]
    output_ref: TensorLike,  # [batch_size, hidden_size] or owned token rows
    *,
    weights: MixtureOfExpertsWeights,
    workspace: MixtureOfExpertsWorkspace,
    communication_workspace: AttentionCommunicationWorkspace,
    selected_expert_count: int = 16,
    epsilon: float = 1e-5,
    latent_feature_count: int = 3584,
    synchronize_devices: bool = True,
    routing_projection_is_prefetched: bool = False,
    group_pending_expert_routes: bool = False,
    routed_stream: bool | None = None,
    one_sequence: bool = False,
    expert_order_scalar: bool = False,
    parity_routed_gather: bool = False,
    expert_order_once: bool = False,
    expert_pieces: bool = False,
    expert_pieces_short_rows: bool = False,
    output_gather: bool = False,
    paired_staging: bool = False,
    plan_sixteen_rows: bool = False,
    sixteen_row_passes: bool = False,
    token_scatter_output: bool = False,
    routed_reduce_scatter: bool = False,
    after_experts=None,
    after_routing_scores=None,
    after_latent_up=None,
    overlap_router_latent: bool = False,
    prepare_started=None,
    overlap_shared_reduction: bool = False,
    poll_shared_reduction: bool = False,
    prepare_weights_vmem=None,
    shared_gate_up_stream=None,
    token_scatter_owners: int = 4,
    owned_hidden_ref=None,
    live_rows=None,
    latent_gather_selection: int = 3,
    group_routed_output: bool = False,
    group_transport: bool = False,
    pair_split_routed_gather: bool = False,
    pair_split_transport: bool = False,
    group_shared_output: bool = False,
    staged_latent_selection: int | None = None,
    latent_sibling_copies_last: bool = False,
    host_forward_selection: int | None = None,
    expert_early_setup: bool = False,
    expert_triple_passes: bool = False,
    expert_unrolled_quantize: bool = False,
    single_owner_transport: bool = False,
    routed_send_in_expert_region: bool = False,
    in_stream_routed_tail: bool = False,
    in_stream_tail_by_units: bool = False,
    sorted_route_picks: bool = False,
    shared_during_routing: bool = False,
    shared_down_after_routing: bool = False,
    shared_selection: int = 7,
    lane_order_picks: bool = False,
    lane_vector_picks: bool = False,
    pipelined_sibling_tail: bool = False,
    early_routed_sends: bool = False,
    routed_tail_by_groups: bool = False,
    routed_tail_word_store: bool = False,
    poll_latent_stage_three: bool = False,
    hot_expert_replicas: bool = False,
    narrow_visits: bool = False,
    held_routes=None,
) -> None:
    """Execute one mixture-of-experts layer inside a Pallas program.

    ``token_scatter_output`` leaves each of the ``token_scatter_owners`` local
    row owners (4: rank pairs; 8: ranks) with its batch // owners rows.
    ``owned_hidden_ref`` (this rank pair's rows of ``hidden_ref``) shards the
    router's top-k over the rank pairs (_route_owned_rows).

    ``live_rows`` masks null serving slots before route prefetch/compaction;
    the router scores and shared expert still use the compiled batch shape.

    ``prepare_weights_vmem`` optionally supplies caller-owned VMEM for the
    latent-down, shared gate/up and shared down projections instead of a
    scoped allocation. ``prepare_started`` (latent-down semaphore, shared
    gate/up and down semaphores) says the caller has already started those
    copies into it, and the shared gate/up stream if there is one.

    ``group_routed_output`` (attention DP2, four row owners): lane l's routed
    tokens are row block l, rank pair l // 2's rows of DP group l % 2, and a host
    uses only its own group's rows; the routed reduction delivers each block
    only to its group's two hosts. ``group_transport``: the output transport
    sends each owner only its group's rows; with ``single_owner_transport``
    each rank only its own half of its pair's rows (repeated over the output's
    row halves, so a rank's rows sit at their pair positions).
    ``pair_split_routed_gather`` (with ``group_routed_output``): see
    :func:`_pair_split_group_gather`.
    ``pair_split_transport`` (with ``group_transport``, pair owners): each
    core of another chip gets only its half of its pair's rows from a peer and
    forwards it to its sibling, which holds the same rows.
    ``group_shared_output`` (with ``group_transport``): the shared-expert
    reduce-scatter's cross-host exchange sends each host only its group's
    rows (per chunk, each chunk holding whole owners' rows); the other
    group's rows of the shared outputs are left unreduced.

    ``poll_shared_reduction``: the shared reduction of
    ``overlap_shared_reduction`` (finished from the expert stream's polls, its
    host sums decoded during the routed gather) without the forwarding tail
    that flag also selects.

    ``staged_latent_selection`` (not None): the staged latent gather
    (config.latent_gather_staged) also when the router does not overlap the
    gather, its host stage after this route selection (-1: after the routing).
    ``latent_sibling_copies_last``: see LATENT_SIBLING_LAST_SHAPES.
    ``host_forward_selection`` (not None, before the host stage's selection):
    the host stage forwards the host-mates' shards after this route selection.
    ``expert_early_setup``: the routed expert stream's ``early_setup``.
    ``expert_triple_passes``: the routed expert stream's ``triple_passes``.
    ``expert_unrolled_quantize``: the routed expert stream's ``unrolled_quantize``.
    ``routed_send_in_expert_region``: the expert stream, the latent-up copy
    start and the routed reduction's first sends run in a loop of one trip,
    which the instruction overlays place as one region.
    ``pipelined_sibling_tail``: see ROUTED_TAIL_SHARD_PIPELINE_SHAPES.
    ``in_stream_routed_tail`` (the unchunked forwarding tail with the chunked
    shared reduction): the tail's encode, die-to-die sends, pair sums and
    chip-to-chip sends run per block of IN_STREAM_TAIL_TOKENS rows, from the
    expert stream's visits once the block is final, the rest after the stream.
    ``in_stream_tail_by_units``: see IN_STREAM_TAIL_BY_UNITS_SHAPES.
    ``sorted_route_picks``: a replicated router past LANE_PICK_MAX_ROWS rows
    picks its routes with ``_pick_routes_by_sorted_lanes``.
    ``shared_during_routing``: the shared expert's projections run inside the
    router's top-k loop, after selection ``shared_selection``, as with
    ``overlap_router_latent`` and sharded shared outputs, not after the routing.
    ``shared_down_after_routing`` (the shared expert in the routing, whole
    shared outputs): only the gate/up projection runs in the top-k loop; its
    BF16 activation is held in the shared outputs and projected down after
    the routing.
    ``lane_order_picks`` (the replicated router): the top-k takes
    ``_pick_routes_by_lane_order``'s picks; the same routes.
    ``lane_vector_picks`` (the replicated router): the top-k takes
    ``_pick_routes_as_lanes``' picks and ``_local_routes_from_lanes``' routes; the same routes.
    ``early_routed_sends`` (the routed reduce-scatter without the forwarding
    tail, over the gathered or compact stream): each group of
    ROUTED_SEND_GROUP_TOKENS tokens is encoded and sent to its lane as soon as
    the stream has accumulated the group's last local expert, so the in-host
    exchange runs under the later experts; the bits sent and the sums are
    unchanged.
    ``routed_tail_by_groups`` (with ``early_routed_sends``, the grouped and
    pair-split gather): the routed tail runs by those groups, each with its own
    receive semaphores, so a group's in-host sum, cross-host exchange, final
    sum and gather sends run as soon as its partials have landed, under the
    later groups' waits; the same rows are summed in the same order.
    ``routed_tail_word_store`` (with ``routed_tail_by_groups``): the gathered
    rows are stored by :func:`_store_wire_rows_f32`, the same bits.
    ``poll_latent_stage_three`` (the staged latent gather): the expert stream
    starts stage 3 as soon as all its sources' receives have landed.

    ``hot_expert_replicas`` (KernelConfig.routed_expert_replica_shapes): the
    hot experts' visits go to the copy each step's choice picks; the router
    leaves this core's hot routes in the score workspace for the stream.
    ``narrow_visits`` (KernelConfig.routed_expert_narrow_shapes): the stream's
    visits of at most routed_expert_stream.NARROW_ROWS rows run its narrow pass.
    ``after_latent_up`` runs once the latent-up projection has read its
    pooled weight, before the output transport.
    ``held_routes`` (a :class:`_HeldRowRoutes` whose rows have been routed
    and the router consumed): the routing derives the
    local routes from its gathered routes instead of scoring every row.
    """
    batch_size, hidden_size = hidden_ref.shape
    if routed_stream is None:
        routed_stream = _routed_stream(batch_size)
    expert_count = weights.routing_projection.shape[1]
    latent_size = weights.latent_normalization.shape[-1]
    expert_output_size = weights.expert_down_projection.shape[-1]
    local_expert_count = weights.expert_gate_up_projection.shape[0] - EXPERT_REPLICA_SLOTS
    expert_tensor_parallel = 32 * local_expert_count // expert_count
    expert_input_size, expert_width = _expert_dims(
        weights.expert_gate_up_projection.shape, weights.expert_down_projection.shape
    )
    shared_width = weights.shared_down_projection.shape[0]
    expert_prefetch_slot_count = 4

    if not 1 <= batch_size <= MAX_BATCH:
        raise ValueError(f"MoE supports 1 to {MAX_BATCH} rows")
    if hot_expert_replicas and not (
        EXPERT_REPLICA_SLOTS and routed_stream and ROUTED_EXPERT_REPACKED and owned_hidden_ref is None
        and batch_size > routed_expert_stream.DENSE_MAX
        and (expert_count, local_expert_count) == (expert_replicas.EXPERTS, expert_replicas.HOME)
    ):
        raise ValueError("Expert replicas need the repacked stream above DENSE_MAX rows, the replicated router and 112 of 896 experts a core")
    if token_scatter_output and batch_size not in SCATTER_BATCHES and not (
        batch_size in (2, 4) and token_scatter_owners == 1
    ):
        raise ValueError("MoE token-scattered output requires batch size 8 or 16, or B2/B4 to one owner")
    if routed_reduce_scatter and batch_size not in (6, *SCATTER_BATCHES):
        raise ValueError("MoE routed reduce-scatter requires batch size 6, 8 or 16")
    if (
        weights.expert_gate_up_projection.dtype != jnp.uint32
        or weights.expert_down_projection.dtype != jnp.uint32
    ):
        raise ValueError("Routed-expert weights must be packed MXFP4")
    if expert_tensor_parallel not in (1, 2, 4):
        raise ValueError("Expert tensor parallelism must be 1, 2, or 4")
    if (
        hidden_size % 128
        or expert_count % 128
        or latent_size % 256
        or expert_width % 256
        or hidden_size > 8192
        or latent_size > 8192
    ):
        raise ValueError("Unsupported MoE tile dimensions")
    if (
        weights.latent_input_projection.shape != (hidden_size, 128)
        or weights.latent_output_projection.shape
        != (expert_output_size, 1024)
    ):
        raise ValueError("Latent projections require padded TP32 shards")
    if (
        expert_count * expert_tensor_parallel != 32 * local_expert_count
        or expert_output_size > latent_size
        or expert_input_size > latent_size
    ):
        raise ValueError("Expert ownership or latent padding is inconsistent")
    if expert_input_size % 512 or expert_output_size % 128:
        raise ValueError("Expert dimensions must satisfy MXFP4 alignment")

    if not ROUTED_EXPERT_REPACKED and (
        weights.expert_gate_up_projection.shape[1:]
        != (expert_input_size // 8, 2 * expert_width)
        or weights.expert_gate_up_scales.shape[1:]
        != (expert_input_size // 32, 2 * expert_width)
        or weights.expert_gate_up_scales.dtype != jnp.uint8
    ):
        raise ValueError("MXFP4 gate/up weights have inconsistent shapes")
    if not ROUTED_EXPERT_REPACKED and (
        weights.expert_down_projection.shape[1] * 8 != expert_width
        or weights.expert_down_scales.dtype != jnp.uint8
    ):
        raise ValueError("MXFP4 down weights or scales have inconsistent shapes")

    expected_output_shape = (
        (batch_size // token_scatter_owners, hidden_size)
        if token_scatter_output
        else hidden_ref.shape
    )
    if output_ref.shape != expected_output_shape:
        raise ValueError("MoE output has the wrong shape for its communication mode")

    accumulator_rows = _expert_accumulator_rows(
        batch_size, group_pending_routes=group_pending_expert_routes,
    )
    expected_workspace_shapes = (
        (workspace.selected_experts_vmem.shape, (batch_size, 128)),
        (workspace.selected_probabilities_vmem.shape, (batch_size, 128)),
        (workspace.local_route_counts_vmem.shape, (batch_size, 128)),
        (workspace.probability_totals_vmem.shape, (batch_size, 128)),
        (workspace.routing_scores_vmem.shape, (batch_size, 1024)),
        *(() if _vmem_profile() else ((
            workspace.shared_outputs_vmem.shape,
            (batch_size, 1024 if _shared_shards(batch_size) else hidden_size),
        ),)),
        (workspace.routed_outputs_vmem.shape, (batch_size, latent_size)),
        (
            workspace.gate_up_accumulator_vmem.shape,
            _loop_shape(accumulator_rows[0], 4 * expert_width, routed_stream),
        ),
        (
            workspace.down_accumulator_vmem.shape,
            _loop_shape(accumulator_rows[1], expert_output_size, routed_stream),
        ),
        (workspace.processed_routes_vmem.shape, (batch_size, 128)),
        (
            workspace.first_compact_source_vmem.shape,
            _loop_shape(max(1, _compact_rows(batch_size)), expert_input_size, routed_stream),
        ),
        (
            workspace.second_compact_source_vmem.shape,
            _loop_shape(max(1, _compact_rows(batch_size)), expert_input_size, routed_stream),
        ),
    )
    if any(actual != expected for actual, expected in expected_workspace_shapes):
        raise ValueError("MoE workspace has an invalid shape")

    expected_output_vmem_shape = (
        (
            token_scatter_owners + 8 + (4 if _vmem_profile() else 0),
            batch_size // token_scatter_owners * 1024 // 128,
            128,
        )
        if token_scatter_output
        else (batch_size, 8192)
    )
    if workspace.output_vmem.shape != expected_output_vmem_shape:
        raise ValueError("MoE output communication workspace has the wrong shape")
    if communication_workspace.latent_gather_vmem.shape != (batch_size, 4096):
        raise ValueError("MoE latent-gather workspace must match the batch size")
    if weights.routing_projection_vmem.shape != (1, hidden_size, 512):
        raise ValueError("MoE routing projection workspace has the wrong shape")
    expert_workspace_shapes = (
        (
            weights.expert_gate_up_projection_vmem.shape,
            _expert_slot_shape(weights.expert_gate_up_projection.shape, routed_stream),
        ),
        (
            weights.expert_gate_up_scales_vmem.shape,
            _expert_slot_shape(weights.expert_gate_up_scales.shape, routed_stream),
        ),
        (
            weights.expert_down_projection_vmem.shape,
            _expert_slot_shape(weights.expert_down_projection.shape, routed_stream),
        ),
        (
            weights.expert_down_scales_vmem.shape,
            _expert_slot_shape(weights.expert_down_scales.shape, routed_stream),
        ),
    )
    if any(actual != expected for actual, expected in expert_workspace_shapes):
        raise ValueError("MoE expert weight workspace has an invalid shape")

    expert_gate_up_vmem = weights.expert_gate_up_projection_vmem
    expert_gate_up_scale_vmem = weights.expert_gate_up_scales_vmem
    expert_down_vmem = weights.expert_down_projection_vmem
    expert_down_scale_vmem = weights.expert_down_scales_vmem
    selected_experts_vmem = workspace.selected_experts_vmem
    selected_probabilities_vmem = workspace.selected_probabilities_vmem
    local_route_counts_vmem = workspace.local_route_counts_vmem
    probability_totals_vmem = workspace.probability_totals_vmem
    shared_outputs_vmem = workspace.shared_outputs_vmem
    if _vmem_profile():
        # The shared outputs (read at t7) live in the first eight slots of the output transport: four extra slots and the four send slots.
        # Only slots 8.. are the landing slots of peers' t8 sends, so no peer writes these bytes; the send slots are first written at t8,
        # after t7 has read the shared outputs.
        _shared_cols = 1024 if _shared_shards(batch_size) else hidden_size
        shared_outputs_vmem = pool_alias.view(
            workspace.output_vmem.at[pl.ds(0, batch_size * _shared_cols * 4 // (workspace.output_vmem.shape[1] * 128 * 2))],
            (batch_size, _shared_cols), jnp.float32,
        )
    routed_outputs_vmem = workspace.routed_outputs_vmem
    shared_sharded = shared_outputs_vmem.shape[1] < hidden_size
    shared_chunks = _shared_reduction_chunks(batch_size)  # config.shared_reduction_chunks
    # The pooled shared-down weight stays resident in region B until the
    # MoE tail, so the shards are projected when the reduce-scatter starts.
    shared_down_weights = prepare_weights_vmem[2] if prepare_weights_vmem is not None else None
    assert not shared_sharded or shared_down_weights is not None, "shared shards need pooled weights"
    gate_up_accumulator_vmem = workspace.gate_up_accumulator_vmem
    down_accumulator_vmem = workspace.down_accumulator_vmem
    processed_routes_vmem = workspace.processed_routes_vmem
    first_compact_source_vmem = workspace.first_compact_source_vmem
    second_compact_source_vmem = workspace.second_compact_source_vmem
    shared_send_semaphores = workspace.shared_send_semaphores
    shared_receive_semaphores = workspace.shared_receive_semaphores
    output_vmem = workspace.output_vmem
    if _vmem_profile():
        output_vmem = output_vmem.at[pl.ds(4, token_scatter_owners + 8)]  # send slots, then the eight landing slots, as before
    output_send_semaphores = workspace.output_send_semaphores
    output_receive_semaphores = workspace.output_receive_semaphores
    latent_send_semaphores = workspace.latent_send_semaphores
    latent_receive_semaphores = workspace.latent_receive_semaphores
    shared_local_reduction_vmem = (
        communication_workspace.shared_local_reduction_vmem
    )
    expert_local_reduction_vmem = (
        communication_workspace.expert_local_reduction_vmem
    )
    shared_host_reduction_vmem = (
        communication_workspace.shared_host_reduction_vmem
    )
    expert_host_reduction_vmem = (
        communication_workspace.expert_host_reduction_vmem
    )
    routed_send_vmem = communication_workspace.routed_send_vmem
    routed_consumed = communication_workspace.routed_consumed
    shared_consumed = communication_workspace.shared_consumed
    routed_group_receives = communication_workspace.routed_group_receives
    routed_group_consumed = communication_workspace.routed_group_consumed
    send_semaphores = communication_workspace.send_semaphores
    receive_semaphores = communication_workspace.receive_semaphores
    reduction_phase = communication_workspace.reduction_phase
    latent_vmem = communication_workspace.latent_gather_vmem
    rank = jax.lax.axis_index("tp")
    if synchronize_devices:
        collectives32.barrier()
        reduction_phase[0] = 0
    lazy_hidden = _vmem_profile()
    # Loaded once and used by three dots far apart, the whole [batch, hidden] value is held (and spilled) across the router's top-k loop: a
    # second copy of the input in the spill area. With VAR_LAZY_HIDDEN each dot loads its operand from the ref where it uses it.
    hidden = None if lazy_hidden else hidden_ref[...]

    def hidden_value():
        return hidden_ref[...] if lazy_hidden else hidden

    def copy_expert(expert, slot, *, gate_up=True, down=True):
        return weights.make_expert_copies(
            expert,
            slot,
            gate_up=gate_up,
            down=down,
        )

    if held_routes is not None and not routing_projection_is_prefetched:
        raise ValueError("held_routes consumed the prefetched router projection")
    if not routing_projection_is_prefetched:
        weights.start_routing_projection_copy()
    latent_output_copy = weights.make_latent_output_copy()
    overlap_latent_gather = selected_expert_count >= 12
    overlap_router_latent = (
        overlap_router_latent and overlap_latent_gather and owned_hidden_ref is None
    )
    overlap_shared_routing = (overlap_router_latent and shared_sharded) or shared_during_routing
    if overlap_shared_routing and selected_expert_count <= shared_selection:
        raise ValueError(f"the shared expert runs in the routing after route selection {shared_selection}")
    if shared_down_after_routing and not (overlap_shared_routing and not shared_sharded):
        raise ValueError("shared_down_after_routing needs the shared expert in the routing with whole shared outputs")
    latent_slot = reduction_phase[0] % 2

    def latent_copy(offset):
        view = latent_vmem.at[:, pl.ds(rank * 128, 128)]
        return tpu.make_async_remote_copy(
            view,
            view,
            latent_send_semaphores.at[latent_slot],
            latent_receive_semaphores.at[latent_slot],
            device_id=(rank ^ offset,),
            device_id_type=pl.DeviceIdType.MESH,
        )

    def wait_for_latent_gather():
        view = latent_vmem.at[:, : 31 * 128]
        tpu.make_async_copy(
            view, view, latent_send_semaphores.at[latent_slot]
        ).wait()
        tpu.make_async_copy(
            view, view, latent_receive_semaphores.at[latent_slot]
        ).wait()

    # The staged latent gather (config.latent_gather_staged; ranks are 8 * host + 2 * chip + core): the 31 shards reach every rank in three
    # forwarding stages, each one shard-wide DMA straight into its natural lane slot. Stage 1 sends my shard to the other three chips of
    # my host and along the z line (the same chip on the other three hosts); LATENT_STAGE_TWO_CROSSED and LATENT_STAGE_ONE_CROSSED pick
    # the core. Stage 2 forwards each host-mate's shard to my two z-ring neighbours and the opposite host's shard to my host-mates, so a
    # shard crosses at most one ring hop after stage 1 except to the opposite host's diagonal chip. Stage 3 sends the 16 shards I then
    # hold to the sibling core, which holds the other 16. Every shard moves on as soon as it is here, its source's receives on their own
    # semaphore: stage 2 in the routing, stage 3 inside the expert stream (routed_expert_stream's ``advance_latent``). Forwarding every z
    # shard to the host-mates instead loads each chip-to-chip link of a host with 16 shards and each z link with 4; this split, 10-12 each.
    staged_gather = (
        routed_stream and _config().latent_gather_staged
        and (overlap_router_latent or staged_latent_selection is not None) and overlap_latent_gather
        and batch_size >= LATENT_STAGED_MIN_ROWS
    )
    stage_two_selection = (
        _config().latent_stage_two_selection if staged_latent_selection is None else staged_latent_selection
    )
    if staged_gather and host_forward_selection is not None and not (
        0 <= host_forward_selection < stage_two_selection
        and (overlap_router_latent or latent_gather_selection < host_forward_selection)
    ):  # its waits need every rank's stage 1 started
        raise ValueError("host_forward_selection must come after the latent gather's start and before its host stage")

    # latent_receive_semaphores[2 * kind + latent_slot]: kind j - 1 counts stage 1's shard from host (rank // 8) ^ j, kind 3 + k stage
    # 1's shard from chip rank ^ stage_two_offsets[k], kind 6 stage 3's 16 shards, kind 7 + n stage 2's three shards from z neighbour
    # z_neighbours[n], kind 9 + k stage 2's shard from chip rank ^ stage_two_offsets[k] (the direct gather uses kind 0).
    def latent_shard_copy(shard, peer, kind):
        view = latent_vmem.at[:, pl.ds(shard * 128, 128)]
        return tpu.make_async_remote_copy(
            view,
            view,
            latent_send_semaphores.at[latent_slot],
            latent_receive_semaphores.at[2 * kind + latent_slot],
            device_id=(peer,),
            device_id_type=pl.DeviceIdType.MESH,
        )

    def wait_latent_shards(count, semaphore):
        view = latent_vmem.at[:, : count * 128]
        tpu.make_async_copy(view, view, semaphore).wait()

    # The host-mates (LATENT_STAGE_TWO_CROSSED: the other parity's cores) and the z hosts (rank // 8) ^ j one ring hop and two away.
    stage_two_offsets = tuple(offset ^ int(LATENT_STAGE_TWO_CROSSED) for offset in (2, 4, 6))
    sibling_kind = 6
    z_neighbours, z_opposite = (1, 3), 2

    def column_shard(j):  # my column's shard from host (rank // 8) ^ j: with LATENT_STAGE_ONE_CROSSED, my chip's other core's there
        return rank ^ (8 * j) ^ int(LATENT_STAGE_ONE_CROSSED and j > 0)

    sibling_copies = []  # latent_sibling_copies_last: stage 2's copies to the sibling, started after its chip-to-chip forwards

    def sibling_copy(shard):
        copy = latent_shard_copy(shard, rank ^ 1, sibling_kind)
        if latent_sibling_copies_last:
            sibling_copies.append(copy)
        else:
            copy.start()

    def latent_gather_host_forwards():
        sibling_copy(rank)
        for k, offset in enumerate(stage_two_offsets):  # a host-mate's shard: to my z neighbours and the sibling
            wait_latent_shards(1, latent_receive_semaphores.at[2 * (3 + k) + latent_slot])
            for n, j in enumerate(z_neighbours):
                latent_shard_copy(rank ^ offset, column_shard(j), 7 + n).start()
            sibling_copy(rank ^ offset)

    host_forwards_issued = [False]

    def latent_gather_stage_two():  # forward each stage-1 shard on once it has landed
        if not host_forwards_issued[0]:
            latent_gather_host_forwards()
        for j in LATENT_Z_FORWARD_ORDER:  # a z shard: the opposite host's to my host-mates too
            wait_latent_shards(1, latent_receive_semaphores.at[2 * (j - 1) + latent_slot])
            if j == z_opposite:
                for k, offset in enumerate(stage_two_offsets):
                    latent_shard_copy(column_shard(j), rank ^ offset, 9 + k).start()
            sibling_copy(column_shard(j))
        for copy in sibling_copies:
            copy.start()

    def latent_gather_stage_three():  # forward stage 2's shards to the sibling core once each source's copies have landed
        for n, j in enumerate(z_neighbours):  # z neighbour column_shard(j)'s host-mates' shards
            wait_latent_shards(3, latent_receive_semaphores.at[2 * (7 + n) + latent_slot])
            for offset in stage_two_offsets:
                latent_shard_copy(column_shard(j) ^ offset, rank ^ 1, sibling_kind).start()
        for k, offset in enumerate(stage_two_offsets):  # host-mate rank ^ offset's shard from the opposite host
            wait_latent_shards(1, latent_receive_semaphores.at[2 * (9 + k) + latent_slot])
            latent_shard_copy(column_shard(z_opposite) ^ offset, rank ^ 1, sibling_kind).start()

    def latent_stage_three_ready():  # every source of stage 3 has landed (as its waits count); DMA counters count 32-byte units
        shard_units = latent_vmem.shape[0] * 128 * latent_vmem.dtype.itemsize // 32
        ready = jnp.bool_(True)
        for kind, count in [(7 + n, 3) for n in range(len(z_neighbours))] + [(9 + k, 1) for k in range(len(stage_two_offsets))]:
            ready = ready & (pl.semaphore_read(latent_receive_semaphores.at[2 * kind + latent_slot]) >= count * shard_units)
        return ready

    def wait_for_latent_gather_staged():
        wait_latent_shards(16, latent_receive_semaphores.at[2 * sibling_kind + latent_slot])
        wait_latent_shards(31, latent_send_semaphores.at[latent_slot])

    def start_latent_gather(latent_input_projection_vmem, latent_input_copy):
        latent_input_copy.wait()
        latent_vmem[:, pl.ds(rank * 128, 128)] = _dot(
            hidden_value(), latent_input_projection_vmem[...]
        ).astype(jnp.bfloat16)
        if staged_gather:  # the host-mates first: stage 2 forwards their copies first
            for k, offset in enumerate(stage_two_offsets):
                latent_shard_copy(rank, rank ^ offset, 3 + k).start()
            for j in (1, 2, 3):
                latent_shard_copy(rank, rank ^ (8 * j) ^ int(LATENT_STAGE_ONE_CROSSED), j - 1).start()
            return
        for offset in (
            31, 30, 29, 27, 23, 15, 28, 26, 25, 22, 21, 19,
            14, 13, 11, 7, 24, 20, 18, 17, 12, 10, 9, 6, 5, 3,
            16, 8, 4, 2, 1,
        ):
            latent_copy(offset).start()

    def prepare_batch(
        latent_input_projection_vmem,
        latent_input_copy_semaphore,
        shared_gate_up_projection_vmem,
        shared_down_projection_vmem,
        dense_copy_semaphores,
        started=False,
    ):
        latent_input_copy = tpu.make_async_copy(
            weights.latent_input_projection,
            latent_input_projection_vmem,
            latent_input_copy_semaphore,
        )
        dense_copies = SimpleNamespace(
            gate_up=None
            if shared_gate_up_stream is not None
            else tpu.make_async_copy(
                weights.shared_gate_up_projection,
                shared_gate_up_projection_vmem,
                dense_copy_semaphores.at[0],
            ),
            down=tpu.make_async_copy(
                weights.shared_down_projection,
                shared_down_projection_vmem,
                dense_copy_semaphores.at[1],
            ),
        )
        if not started:
            latent_input_copy.start()
            _start_async_copies(dense_copies)
            if shared_gate_up_stream is not None:
                shared_gate_up_stream.start()

        if held_routes is None:
            weights.wait_for_routing_projection_copy()
        shared_route_prefix = jnp.int32(1)
        prefetched_expert_count = jnp.int32(0)
        # The new routed expert stream owns the ring slots and their semaphores; at its one-row batch size it relies on
        # prefetch_shared_route_prefix to start the first loads (routed_expert_stream._stream_single), at every other
        # size it starts its own.
        starts_experts_while_routing = not group_pending_expert_routes and not (
            routed_stream and batch_size != routed_expert_stream.EARLY_START_ROWS
        )

        def prefetch_shared_route_prefix(
            winners,
            owned_locally,
            route_counts,
            unused_selected_experts,
        ):
            # Router selection order is not the sorted expert-id order of
            # grouped execution. Its weight slots can only be populated once
            # all routes are known; otherwise a wait can consume another
            # expert's correctly sized DMA without detecting the mismatch.
            if not starts_experts_while_routing:
                return
            del unused_selected_experts
            nonlocal shared_route_prefix, prefetched_expert_count
            shared_route_prefix *= jnp.all(winners == winners[0]).astype(
                jnp.int32
            )
            slot_limit = (
                ROUTED_EXPERT_SLOTS if routed_stream else expert_prefetch_slot_count
            )
            should_prefetch = (
                shared_route_prefix
                * owned_locally.astype(jnp.int32)[0]
                * (route_counts[0] < slot_limit).astype(jnp.int32)
            )

            @pl.when(should_prefetch != 0)
            def start_expert_copy():
                copies = copy_expert(
                    winners[0] % local_expert_count,
                    route_counts[0],
                )
                if ROUTED_EXPERT_REPACKED:  # the scales ride in the weights' DMAs
                    copies = SimpleNamespace(gate_up=copies.gate_up, down=copies.down)
                _start_async_copies(copies)

            prefetched_expert_count += should_prefetch

        def overlap_router_score_exchange():
            # Latent projection reads hidden states, not router scores. Its
            # MXU work can run while the score halves move between chip cores.
            start_latent_gather(latent_input_projection_vmem, latent_input_copy)

        def prepare_shared_compute():
            if shared_gate_up_stream is not None:
                shared_gate_up = shared_gate_up_stream.dot(
                    hidden_value(), communication_workspace.reduction_phase[0] >= 0
                ).astype(jnp.bfloat16).astype(jnp.float32)
            else:
                dense_copies.gate_up.wait()
                shared_gate_up = _dot(
                    hidden_value(), shared_gate_up_projection_vmem[...]
                ).astype(jnp.bfloat16).astype(jnp.float32)
            middle = _gated_activation(
                shared_gate_up[:, :shared_width],
                shared_gate_up[:, shared_width:],
            )
            if shared_down_after_routing:  # BF16, exact in FP32
                shared_outputs_vmem[:, :shared_width] = middle.astype(jnp.float32)
                return
            if not (overlap_shared_routing and shared_sharded):  # sharded outputs project the down shards later
                dense_copies.down.wait()
            if shared_sharded:
                # The routed outputs are zeroed by the expert stream; until then
                # they hold the BF16 activation (exact in FP32).
                if shared_chunks > 1:
                    shared_outputs_vmem[:, :shared_width] = middle.astype(jnp.float32)
                else:
                    routed_outputs_vmem[:, :shared_width] = middle.astype(jnp.float32)
            else:
                shared_outputs_vmem[...] = _dot(
                    middle, shared_down_projection_vmem[...]
                )

        stage_two_issued = [False]

        def overlap_routing_with_latent_gather(selection):
            if overlap_shared_routing and selection == shared_selection:
                prepare_shared_compute()
            if staged_gather and selection == host_forward_selection:
                with _phase("f4_latent_host_forwards"):
                    latent_gather_host_forwards()
                host_forwards_issued[0] = True
            if staged_gather and selection == stage_two_selection:
                with _phase("f4_latent_stage_two_early"):
                    latent_gather_stage_two()
                stage_two_issued[0] = True
            if (selection == latent_gather_selection
                    and overlap_latent_gather and not overlap_router_latent):
                start_latent_gather(
                    latent_input_projection_vmem,
                    latent_input_copy,
                )

        if (latent_gather_selection < 0
                and overlap_latent_gather and not overlap_router_latent):
            start_latent_gather(latent_input_projection_vmem, latent_input_copy)
        def route_from_held_rows():
            # The replicated router below would take these routes with its lane (or lane-order) picks, whose hooks start
            # nothing here but the shared expert (stage two then runs after the routing).
            if not (owned_hidden_ref is None and not starts_experts_while_routing
                    and (lane_order_picks or batch_size <= LANE_PICK_MAX_ROWS)
                    and held_routes.lane_order_picks == lane_order_picks and latent_gather_selection < 0
                    and held_routes.selected_expert_count == selected_expert_count):
                raise ValueError("held_routes stand for the replicated router's lane picks")
            if after_routing_scores is not None:
                after_routing_scores()  # the router was consumed in the MoE-input gather
            if overlap_router_latent:
                overlap_router_score_exchange()
            if overlap_shared_routing:
                prepare_shared_compute()
            if held_routes.tokens_on_lanes:
                if not routed_stream:
                    raise ValueError("local_route_rows gives the stored route rows, which only the expert stream reads")
                # prefetch_shared_route_prefix starts nothing without starts_experts_while_routing (checked above).
                return held_routes.local_route_rows(
                    local_expert_count=local_expert_count,
                    expert_tensor_parallel=expert_tensor_parallel,
                    live_rows=live_rows,
                )
            return held_routes.local_routes(
                local_expert_count=local_expert_count,
                expert_tensor_parallel=expert_tensor_parallel,
                on_local_selection=prefetch_shared_route_prefix,
                live_rows=live_rows,
            )

        with _phase("p3_route"):
          routes = (
            route_from_held_rows()
            if held_routes is not None
            else _route_owned_rows(
                owned_hidden_ref,
                batch_size,
                weights.routing_projection_vmem,
                weights.routing_bias,
                workspace.routing_scores_vmem,
                workspace.selection_source_vmem,
                workspace.selections_vmem,
                send_semaphores,
                receive_semaphores,
                selected_expert_count=selected_expert_count,
                local_expert_count=local_expert_count,
                expert_tensor_parallel=expert_tensor_parallel,
                on_local_selection=prefetch_shared_route_prefix,
                after_selection=overlap_routing_with_latent_gather,
                after_scores=after_routing_scores,
                live_rows=live_rows,
            )
            if owned_hidden_ref is not None
            else _route_hidden_states(
                hidden_value(),
                weights.routing_projection_vmem,
                weights.routing_bias,
                workspace.routing_scores_vmem,
                send_semaphores.at[0],
                receive_semaphores.at[0],
                selected_expert_count=selected_expert_count,
                local_expert_count=local_expert_count,
                expert_tensor_parallel=expert_tensor_parallel,
                on_local_selection=prefetch_shared_route_prefix,
                after_selection=overlap_routing_with_latent_gather,
                after_scores=after_routing_scores,
                after_score_send=(
                    overlap_router_score_exchange if overlap_router_latent else None
                ),
                live_rows=live_rows,
                # No pick waits for an earlier one's expert id.
                lane_picks=not starts_experts_while_routing and batch_size <= LANE_PICK_MAX_ROWS,
                sorted_lane_picks=(
                    sorted_route_picks and not starts_experts_while_routing and batch_size > LANE_PICK_MAX_ROWS
                    and not lane_order_picks
                ),
                lane_order_picks=not starts_experts_while_routing and lane_order_picks,
                replicas=EXPERT_REPLICA_SLOTS if hot_expert_replicas else 0,
                lane_vector_picks=not starts_experts_while_routing and lane_vector_picks and not hot_expert_replicas,
            )
        )
        if hot_expert_replicas:  # (no held routes with replicas)
            *routes, hot_routes = routes
            workspace.routing_scores_vmem[:, pl.ds(expert_replicas.ROUTES_LANE, 128)] = hot_routes
        if held_routes is not None and held_routes.tokens_on_lanes:  # already the stored rows
            route_vmems = (
                selected_experts_vmem, selected_probabilities_vmem, local_route_counts_vmem, probability_totals_vmem
            )
            for route_vmem, rows in zip(route_vmems, routes):
                route_vmem[...] = rows
        else:
            selected_experts, selected_probabilities, local_route_counts, selected_probability_totals = routes
            selected_experts_vmem[...] = jnp.pad(
                selected_experts,
                ((0, 0), (0, 128 - selected_expert_count)),
            )
            selected_probabilities_vmem[...] = jnp.pad(
                selected_probabilities,
                ((0, 0), (0, 128 - selected_expert_count)),
            )
            local_route_counts_vmem[...] = jnp.broadcast_to(
                local_route_counts[:, None], local_route_counts_vmem.shape
            )
            probability_totals_vmem[...] = jnp.broadcast_to(
                selected_probability_totals[:, None],
                probability_totals_vmem.shape,
            )
        if staged_gather and not stage_two_issued[0]:
            with _phase("f4_latent_stage_two"):
                latent_gather_stage_two()
        if not routed_stream:  # the new routed expert stream issues its own first copies
            _start_initial_expert_weight_copies(
                selected_experts,
                local_route_counts,
                copy_expert,
                slot_count=expert_prefetch_slot_count,
                already_started=prefetched_expert_count,
                group_pending_routes=group_pending_expert_routes,
            )

        if not overlap_latent_gather:
            start_latent_gather(
                latent_input_projection_vmem,
                latent_input_copy,
            )
            wait_for_latent_gather()

        if not overlap_shared_routing:
            prepare_shared_compute()
        elif shared_sharded:
            dense_copies.down.wait()
        elif shared_down_after_routing:
            dense_copies.down.wait()
            shared_outputs_vmem[...] = _dot(
                shared_outputs_vmem[:, :shared_width].astype(jnp.bfloat16), shared_down_projection_vmem[...]
            )

    assert prepare_started is None or prepare_weights_vmem is not None, "started copies need pooled weights"
    if prepare_weights_vmem is not None:
        latent_down_vmem, shared_gate_up_vmem, shared_down_vmem = prepare_weights_vmem

        def prepare_pooled(latent_semaphore, dense_semaphores, started=False):
            prepare_batch(
                latent_down_vmem,
                latent_semaphore,
                shared_gate_up_vmem,
                shared_down_vmem,
                dense_semaphores,
                started=started,
            )

        if prepare_started is not None:
            # Still a scoped region: its temporaries' VMEM is freed at its end.
            pl.run_scoped(lambda: prepare_pooled(*prepare_started, started=True))
        else:
            pl.run_scoped(
                prepare_pooled,
                tpu.SemaphoreType.DMA,
                tpu.SemaphoreType.DMA((2,)),
            )
    else:
        pl.run_scoped(
            prepare_batch,
            tpu.VMEM(
                weights.latent_input_projection.shape,
                weights.latent_input_projection.dtype,
            ),
            tpu.SemaphoreType.DMA,
            tpu.VMEM(
                weights.shared_gate_up_projection.shape,
                weights.shared_gate_up_projection.dtype,
            ),
            tpu.VMEM(
                weights.shared_down_projection.shape,
                weights.shared_down_projection.dtype,
            ),
            tpu.SemaphoreType.DMA((2,)),
        )

    shared_rows = ((hidden_size + 1023) // 1024) * 8
    shared_payload = shared_rows // 2
    expert_rows = expert_output_size // 128
    expert_payload = expert_rows // 2
    # The routed reduce-scatter gives each local lane ceil(batch / 8) tokens
    # (B6 pads to eight).
    tokens_per_lane = -(-batch_size // 8)
    lane_payload = tokens_per_lane * expert_payload
    # Each lane consumes only its 1024-column shared-expert output shard;
    # reduce-scattering it avoids replicating all 7168 columns, with the same
    # BF16 rounding points.
    reduce_scatter_shared_output = (
        batch_size in (6, *SCATTER_BATCHES) and group_pending_expert_routes
    )
    # The routed payload is eight contiguous token shards: each local lane
    # reduces one, then a local all-gather restores the batch for latent-up.
    reduce_scatter_routed_output = routed_reduce_scatter
    # The routed tail's forwarding exchange (config.routed_tail_forward): see the field's comment.
    forward_tail = (
        routed_stream and _config().routed_tail_forward and routed_reduce_scatter and not parity_routed_gather
        and overlap_shared_reduction and routed_send_vmem is not None and batch_size == 8 * tokens_per_lane
    )
    # The pipelined tail needs the crossed forwarding tail with the grouped routed output; without them the old tail runs.
    pipelined_sibling_tail = pipelined_sibling_tail and forward_tail and ROUTED_TAIL_CROSSED_CHIP_STAGE and group_routed_output
    # Early sends need the unforwarded routed reduce-scatter over the gathered or compact stream; without it the sends run after the stream.
    early_routed_sends = early_routed_sends and (
        routed_stream and reduce_scatter_routed_output and not forward_tail and not parity_routed_gather
        and batch_size == 8 * tokens_per_lane
        and tokens_per_lane % ROUTED_SEND_GROUP_TOKENS == 0 and routed_expert_stream.DENSE_MAX < batch_size <= 128
        and not _vmem_profile()  # whose receive slots alias the latent gather, which peers' early sends could overwrite
    )
    routed_tail_groups = tokens_per_lane // ROUTED_SEND_GROUP_TOKENS
    # The grouped tail needs the early sends, the pair-split grouped gather and its semaphores; without them the whole tail runs.
    routed_tail_by_groups = routed_tail_by_groups and (
        early_routed_sends and group_routed_output and pair_split_routed_gather and routed_send_vmem is not None
        and 2 <= routed_tail_groups <= ROUTED_TAIL_MAX_GROUPS and shared_chunks == 1
        and communication_workspace.routed_group_receives is not None
    )
    shared_shard_width = 1024
    shared_shard_rows = shared_shard_width // 128
    shared_shard_payload = shared_shard_rows // 2
    # config.shared_reduction_chunks: the reduce-scattered shared output moves as row chunks (see the field); one chunk's rows per transfer.
    shared_polled = overlap_shared_reduction or poll_shared_reduction
    shared_chunk_tokens = batch_size // shared_chunks
    shared_chunk_payload = shared_chunk_tokens * shared_shard_payload
    # group_shared_output: the shared rows form 2 * owners blocks of the output transport's tokens_per_pair rows, group g's every other one.
    # A chunk of the chunked reduction holds whole owners' pairs of blocks.
    shared_group_rows = batch_size // (2 * token_scatter_owners) * (
        shared_shard_payload if reduce_scatter_shared_output else shared_payload
    )
    if group_shared_output and not (
        group_transport and token_scatter_output and token_scatter_owners % shared_chunks == 0
        and batch_size % (2 * token_scatter_owners) == 0 and shared_group_rows % 8 == 0
    ):
        raise ValueError(
            "group_shared_output needs the grouped output transport, whole-tile row blocks of the shared outputs and chunks of whole owners"
        )

    def encode_shared(value, destination):
        transport_batch_size = value.shape[0]
        packed = tpu.bitcast(
            value.reshape(transport_batch_size * shared_rows, 128).astype(
                jnp.bfloat16
            ),
            jnp.uint32,
        )
        destination[: transport_batch_size * shared_payload, :] = (
            jax.lax.bitcast_convert_type(packed, jnp.float32)
        )

    def decode_shared(value):
        transport_batch_size = value.shape[1] // shared_payload
        decoded = tpu.bitcast(
            jax.lax.bitcast_convert_type(value, jnp.uint32), jnp.bfloat16
        ).astype(jnp.float32)
        return jnp.sum(decoded, axis=0).reshape(
            transport_batch_size, shared_rows * 128
        )

    def encode_shared_shard(value, destination):
        transport_batch_size = value.shape[0]
        packed = tpu.bitcast(
            value.reshape(
                transport_batch_size * shared_shard_rows, 128
            ).astype(jnp.bfloat16),
            jnp.uint32,
        )
        destination[: transport_batch_size * shared_shard_payload, :] = (
            jax.lax.bitcast_convert_type(packed, jnp.float32)
        )

    def decode_shared_shard(value):
        transport_batch_size = value.shape[1] // shared_shard_payload
        decoded = tpu.bitcast(
            jax.lax.bitcast_convert_type(value, jnp.uint32), jnp.bfloat16
        ).astype(jnp.float32)
        return jnp.sum(decoded, axis=0).reshape(
            transport_batch_size, shared_shard_width
        )

    def encode_expert(value, destination):
        transport_batch_size = value.shape[0]
        bits = tpu.bitcast(
            value[:, :expert_output_size]
            .reshape(transport_batch_size * expert_rows, 128)
            .astype(jnp.bfloat16),
            jnp.uint32,
        )
        destination[: transport_batch_size * expert_payload, :] = (
            jax.lax.bitcast_convert_type(bits, jnp.float32)
        )

    def decode_expert(value):
        transport_batch_size = value.shape[1] // expert_payload
        values = tpu.bitcast(
            jax.lax.bitcast_convert_type(value, jnp.uint32), jnp.bfloat16
        ).astype(jnp.float32)
        return jnp.sum(values, axis=0).reshape(
            transport_batch_size, expert_output_size
        )

    def decode_gathered_experts(value):
        values = tpu.bitcast(
            jax.lax.bitcast_convert_type(value, jnp.uint32), jnp.bfloat16
        ).astype(jnp.float32)
        return values.reshape(value.shape[0] * tokens_per_lane, expert_output_size)[:batch_size]

    def encode_tail_shard(value, destination):
        """A lane's routed outputs [tokens_per_lane, K] into the forwarding tail's shard, column tile major: its rows from
        c * tokens_per_lane / 2 hold 128-lane column tile c, the BF16 values of two of its tokens a word, packed as tpu.bitcast packs
        them. Every tail stage is elementwise on the shard, so only this and store_tail_shard see the order; encode_expert's token-major
        rows need a lane-to-row relayout."""
        half = value.shape[0] // 2
        for c in range(expert_rows):
            bits = tpu.bitcast(value[:, c * 128 : (c + 1) * 128].astype(jnp.bfloat16), jnp.uint32)
            destination[c * half : (c + 1) * half, :] = jax.lax.bitcast_convert_type(bits, jnp.float32)

    def store_tail_shard(shard, destination, lane_index):
        """encode_tail_shard's inverse: the shard ref's FP32 values into the first K columns of lane_index's rows of destination."""
        half = shard.shape[0] // expert_rows
        rows = slice(lane_index * tokens_per_lane, (lane_index + 1) * tokens_per_lane)
        for c in range(expert_rows):
            destination[rows, c * 128 : (c + 1) * 128] = tpu.bitcast(
                jax.lax.bitcast_convert_type(shard[c * half : (c + 1) * half, :], jnp.uint32), jnp.bfloat16
            ).astype(jnp.float32)

    def shared_copy(payload, offset, across_hosts=False):
        lane, host = rank % 8, rank // 8
        view = (
            shared_host_reduction_vmem.at[host, :payload, :]
            if across_hosts
            else shared_local_reduction_vmem.at[lane, :payload, :]
        )
        if across_hosts and group_shared_output:
            # Only the rows of the receiving host's group: offsets 2 and 3 cross to the other group's hosts.
            assert payload % (2 * shared_group_rows) == 0
            target_group = (rank // 16) ^ (offset // 2)
            view = view.reshape(payload // (2 * shared_group_rows), 2 * shared_group_rows, 128).at[
                :, pl.ds(pl.multiple_of(target_group * shared_group_rows, 8), shared_group_rows), :
            ]
        semaphore = 6 + offset if across_hosts else offset - 1
        peer = rank ^ (8 * offset if across_hosts else offset)
        return tpu.make_async_remote_copy(
            view,
            view,
            shared_send_semaphores.at[semaphore],
            shared_receive_semaphores.at[semaphore],
            device_id=(peer,),
            device_id_type=pl.DeviceIdType.MESH,
        )

    def shared_shard_send_view(target_lane):
        # Reuse the expert host buffer until the routed local reduction
        # finishes and needs it for its normal role.
        send_rows = (
            expert_host_reduction_vmem.shape[0]
            * expert_host_reduction_vmem.shape[1]
            // 8
        )
        return pool_alias.view(
            expert_host_reduction_vmem,
            (8, send_rows, 128),
            jnp.float32,
        ).at[target_lane, :shared_chunk_payload, :]

    def shared_shard_receive_view(source_lane):
        return shared_local_reduction_vmem.at[
            source_lane, :shared_chunk_payload, :
        ]

    def shared_shard_copy(offset):
        source_lane = rank % 8
        target_lane = source_lane ^ offset
        return tpu.make_async_remote_copy(
            shared_shard_send_view(target_lane),
            shared_shard_receive_view(source_lane),
            shared_send_semaphores.at[offset - 1],
            shared_receive_semaphores.at[offset - 1],
            device_id=(rank ^ offset,),
            device_id_type=pl.DeviceIdType.MESH,
        )

    def expert_copy(payload, offset, across_hosts=False):
        view = (
            expert_host_reduction_vmem.at[rank // 8, :payload, :]
            if across_hosts
            else expert_local_reduction_vmem.at[rank % 8, :payload, :]
        )
        semaphore = 6 + offset if across_hosts else offset - 1
        peer = rank ^ (8 * offset if across_hosts else offset)
        return tpu.make_async_remote_copy(
            view,
            view,
            send_semaphores.at[semaphore],
            receive_semaphores.at[semaphore],
            device_id=(peer,),
            device_id_type=pl.DeviceIdType.MESH,
        )

    def exchange_group_host_sums(own_tokens):
        # group_routed_output's cross-host exchange of this lane's host sum
        # (expert_host_reduction_vmem[rank // 8]): lanes of this host's group
        # (own_tokens) sum all four hosts' partials and send theirs to the
        # group's other host; the other lanes send theirs to the other group's
        # two hosts. Same sums, same order. Returns the wait for the sends,
        # which the gather only reads (called before the routed tail returns).
        def host_slot(offset):
            # The slot the host rank ^ (8 * offset) sends its sum into.
            view = expert_host_reduction_vmem.at[(rank // 8) ^ offset, :lane_payload, :]
            return tpu.make_async_copy(view, view, receive_semaphores.at[6 + offset])

        def sent_offsets(own):
            return (1,) if own else (3, 2)

        @pl.when(own_tokens)
        def reduce_own_group_tokens():
            expert_copy(lane_payload, 1, True).start()
            for offset in range(3, 0, -1):
                host_slot(offset).wait()

        @pl.when(jnp.logical_not(own_tokens))
        def send_other_group_tokens():
            for offset in sent_offsets(False):
                expert_copy(lane_payload, offset, True).start()

        def wait_sends():
            for own in (True, False):
                @pl.when(own_tokens == own)
                def wait_group_sends(own=own):
                    for offset in sent_offsets(own):
                        expert_copy(lane_payload, offset, True).wait_send()

        return wait_sends

    def routed_send_storage():
        if routed_send_vmem is not None:
            return routed_send_vmem.at[: 8 * lane_payload, :]
        return expert_local_reduction_vmem.at[rank % 8, : 8 * lane_payload, :]

    def expert_shard_send_view(target_lane):
        return routed_send_storage().reshape(8, lane_payload, 128).at[target_lane]

    def expert_shard_receive_view(source_lane):
        return expert_local_reduction_vmem.at[
            source_lane, :lane_payload, :
        ]

    def send_routed_group(group, rows):
        """early_routed_sends: encode the final routed rows of token group ``group`` at their place in the send buffer and start their copy
        to the lane that reduces them (expert_shard_copy's semaphores, whose waits count the whole shard's bytes); this lane's own groups
        stay in the buffer for the local reduction. Without routed_send_vmem (B32 and below) the buffer is this lane's own
        expert_local_reduction slot, which nothing else may write during the stream."""
        lane = rank % 8
        payload = ROUTED_SEND_GROUP_TOKENS * expert_payload
        start = pl.multiple_of(group * payload, 8)
        encode_expert(rows, routed_send_storage().at[pl.ds(start, payload)])
        target_lane = group // (tokens_per_lane // ROUTED_SEND_GROUP_TOKENS)
        offset = target_lane ^ lane

        @pl.when(offset != 0)
        def send_group():
            tpu.make_async_remote_copy(
                routed_send_storage().at[pl.ds(start, payload)],
                expert_local_reduction_vmem.at[lane, pl.ds(pl.multiple_of(start - target_lane * lane_payload, 8), payload), :],
                send_semaphores.at[offset - 1],
                # By groups: the receiver waits for each of its groups from all seven host-mates.
                routed_group_receives.at[0, group % routed_tail_groups] if routed_tail_by_groups else receive_semaphores.at[offset - 1],
                device_id=(rank ^ offset,),
                device_id_type=pl.DeviceIdType.MESH,
            ).start()

    def expert_shard_copy(offset):
        source_lane = rank % 8
        target_lane = source_lane ^ offset
        return tpu.make_async_remote_copy(
            expert_shard_send_view(target_lane),
            expert_shard_receive_view(source_lane),
            send_semaphores.at[offset - 1],
            receive_semaphores.at[offset - 1],
            device_id=(rank ^ offset,),
            device_id_type=pl.DeviceIdType.MESH,
        )

    def encode_shared_reduction(local_shared_outputs):
        """The shared reduction's in-host payload: the projected (sharded) or sliced lane shards, encoded into the send slots."""
        if reduce_scatter_shared_output:
            lane = rank % 8
            for target_lane in range(7):
                columns = slice(
                    target_lane * shared_shard_width,
                    (target_lane + 1) * shared_shard_width,
                )
                encode_shared_shard(
                    _dot(local_shared_outputs, shared_down_weights[:, columns])
                    if shared_sharded
                    else local_shared_outputs[:, columns],
                    shared_shard_send_view(target_lane),
                )
            shared_shard_send_view(7)[...] = jnp.zeros(
                (shared_chunk_payload, 128),
                jnp.float32,
            )
            shared_shard_receive_view(lane)[...] = (
                shared_shard_send_view(lane)[...]
            )
        else:
            payload = local_shared_outputs.shape[0] * shared_payload
            assert payload <= shared_local_reduction_vmem.shape[1]
            encode_shared(
                local_shared_outputs,
                shared_local_reduction_vmem.at[rank % 8],
            )

    def send_shared_reduction(transport_batch_size):
        for offset in range(7, 0, -1):
            if reduce_scatter_shared_output:
                shared_shard_copy(offset).start()
            else:
                shared_copy(transport_batch_size * shared_payload, offset).start()

    def begin_shared_reduction(local_shared_outputs):
        encode_shared_reduction(local_shared_outputs)
        send_shared_reduction(local_shared_outputs.shape[0])

    def finish_shared_reduction(payload):
        if reduce_scatter_shared_output:
            for offset in range(7, 0, -1):
                shared_shard_copy(offset).wait()
            encode_shared_shard(
                decode_shared_shard(
                    shared_local_reduction_vmem[:, :payload, :]
                ),
                shared_host_reduction_vmem.at[rank // 8],
            )
        else:
            for offset in range(7, 0, -1):
                shared_copy(payload, offset).wait()
            encode_shared(
                decode_shared(
                    shared_local_reduction_vmem[:, :payload, :]
                ),
                shared_host_reduction_vmem.at[rank // 8],
            )
        for offset in range(3, 0, -1):
            shared_copy(payload, offset, True).start()
        if routed_tail_by_groups:
            # The shared shards have left this core's routed host buffer, whose slots take its cross-host peers' group host sums.
            @pl.when(rank % 8 % 2 == rank // 16)
            def free_host_slots():
                for offset in (1, 2, 3):
                    pl.semaphore_signal(routed_group_consumed.at[ROUTED_TAIL_MAX_GROUPS], 1, device_id=(rank ^ (8 * offset),),
                                        device_id_type=pl.DeviceIdType.MESH)

    def finish_shared_host_reduction(payload, reduced_shared_outputs):
        for offset in range(3, 0, -1):
            shared_copy(payload, offset, True).wait()
        if reduce_scatter_shared_output:
            lane = rank % 8

            @pl.when(lane < 7)
            def store_shared_shard():
                (
                    reduced_shared_outputs
                    if shared_sharded
                    else reduced_shared_outputs.at[
                        :, pl.ds(lane * shared_shard_width, shared_shard_width)
                    ]
                )[...] = decode_shared_shard(
                    shared_host_reduction_vmem[:, :payload, :]
                )
        else:
            reduced_shared_outputs[...] = decode_shared(
                shared_host_reduction_vmem[:, :payload, :]
            )

    finish_shared_host_chunk = finish_shared_host_reduction
    if shared_chunks > 1:
        def finish_shared_host_reduction(payload, reduced_shared_outputs):
            # Every chunk has summed its host payloads into the shared outputs inside the stream (the rest drains after it).
            return

    def routed_tail_chunk_count():
        count = _config().routed_tail_chunks
        if count == 0:
            count = 4 if lane_payload >= 448 and not group_routed_output else 1
            if lane_payload % count or (lane_payload // count) % 8:
                count = 1
        if lane_payload % count or (lane_payload // count) % 8:
            count = 1  # other batch sizes (warmup shapes) whose shards do not split into whole 8-row tiles stay unchunked
        return count

    def forward_pair_slots(core_rank):
        """The slots whose pair sums core_rank makes in the unchunked forwarding tail (slot (l & 1) * 4 + l // 2 holds lane l's shard)."""
        chip, parity = core_rank % 8 // 2, core_rank % 2
        if not ROUTED_TAIL_CROSSED_CHIP_STAGE:
            return [parity * 4 + q for q in range(4)]
        return [parity * 4 + chip] + [(1 - parity) * 4 + (chip ^ k) for k in (1, 2, 3)]

    def forward_sibling_copies():
        """The unchunked forwarding tail's first exchange: the four shards of the sibling's pair sums, die-to-die."""
        # Uncrossed, the sibling's slots are its parity's block: one copy.
        slots = forward_pair_slots(rank ^ 1) if ROUTED_TAIL_CROSSED_CHIP_STAGE else [pl.ds((1 - rank % 2) * 4, 4)]
        return [
            tpu.make_async_remote_copy(
                routed_send_storage().reshape(8, lane_payload, 128).at[slot],
                expert_local_reduction_vmem.at[slot, :lane_payload, :],
                send_semaphores.at[10],
                receive_semaphores.at[10],
                device_id=(rank ^ 1,),
                device_id_type=pl.DeviceIdType.MESH,
            )
            for slot in slots
        ]

    def sibling_shard_copy(slot, lane_chip):
        """pipelined_sibling_tail: the shard in ``slot`` (of a lane of chip ``lane_chip``, static or traced) to the sibling,
        die-to-die, on that chip's receive semaphore."""
        if isinstance(lane_chip, int):
            semaphore = ROUTED_TAIL_SHARD_SEMAPHORES[lane_chip]
        else:
            semaphore = ROUTED_TAIL_SHARD_SEMAPHORES[0]
            for c in range(1, 4):
                semaphore = jnp.where(lane_chip == c, ROUTED_TAIL_SHARD_SEMAPHORES[c], semaphore)
        return tpu.make_async_remote_copy(
            routed_send_storage().reshape(8, lane_payload, 128).at[slot],
            expert_local_reduction_vmem.at[slot, :lane_payload, :],
            send_semaphores.at[10],
            receive_semaphores.at[semaphore],
            device_id=(rank ^ 1,),
            device_id_type=pl.DeviceIdType.MESH,
        )

    # in_stream_routed_tail: the unchunked forwarding tail per unit, tail_unit_tokens rows of one lane's shard (unit u: part
    # u % tail_parts of lane u // tail_parts). The shards are column tile major (encode_tail_shard), so a unit is the same rows of every
    # column tile, and every stage up to the host sum is elementwise on it: the same sums of the same values as the whole-shard tail.
    # paired_tail_units (units of IN_STREAM_TAIL_PAIRED_TOKENS): a lane's shard is unit major instead, each unit's column tiles in
    # pairs, the BF16 values of one pair's two tiles one BF16 tile (encode_tail_unit), so a unit is whole FP32 tiles in a row.
    tail_unit_tokens = _in_stream_tail_unit_tokens(tokens_per_lane)
    in_stream_tail = (
        in_stream_routed_tail and forward_tail and ROUTED_TAIL_CROSSED_CHIP_STAGE and routed_tail_chunk_count() == 1
        and shared_chunks > 1 and IN_STREAM_TAIL_TOKENS % 16 == 0 and tokens_per_lane % IN_STREAM_TAIL_PAIRED_TOKENS == 0
    )
    paired_tail_units = in_stream_tail and tail_unit_tokens % 16 != 0
    tail_parts = tokens_per_lane // tail_unit_tokens
    tail_unit_count = 8 * tail_parts
    tail_unit_rows = tail_unit_tokens // 2  # FP32 rows of a unit in one column tile (two BF16 values a word)
    tail_unit_payload = tail_unit_tokens * expert_payload  # FP32 rows of a unit
    # The units' state, SMEM [3, 128] int32 (set by the scope around the stream and the tail): row 0, the unit's last local expert (-1:
    # none); row 1, its stage (0: to encode; 1: encoded, its pair sum waits for the sibling's unit; 2: done until the host sum); row 2,
    # [the smallest last expert of the units still to encode, the units in stage 1].
    tail_units = []
    # tail_by_units: the receive semaphores after the units' die-to-die ones: a part's chip stage (three units), its host sums (three),
    # then the gather's by sending offset.
    tail_by_units = (
        in_stream_tail and in_stream_tail_by_units and group_routed_output and pair_split_routed_gather
        and communication_workspace.pair_semaphores is not None
    )
    tail_chip_semaphore = IN_STREAM_TAIL_SEMAPHORE + 4 * tail_parts
    tail_host_semaphore = tail_chip_semaphore + tail_parts
    tail_gather_semaphore = tail_host_semaphore + tail_parts
    if in_stream_tail:
        assert tail_unit_count <= 128 and expert_rows % 2 == 0
        assert (tail_gather_semaphore + 7 if tail_by_units else tail_chip_semaphore) <= receive_semaphores.shape[0]
        assert expert_local_reduction_vmem.shape[1] == lane_payload

    def tail_shards(ref):
        """A [8, lane_payload, 128] shard buffer as [slot, column tile, row, 128]."""
        return ref.reshape(8, expert_rows, tokens_per_lane // 2, 128)

    def tail_unit_rows_of(part):
        return pl.ds(pl.multiple_of(part * tail_unit_rows, 8), tail_unit_rows)

    def tail_unit_view(ref, slot, part):
        """Unit ``part`` of the shard in ``slot`` of a [8, lane_payload, 128] shard buffer: its rows of every column tile, or (paired)
        its rows in a row."""
        if paired_tail_units:
            return ref.reshape(8, lane_payload, 128).at[slot, pl.ds(pl.multiple_of(part * tail_unit_payload, 8), tail_unit_payload)]
        return tail_shards(ref).at[slot, :, tail_unit_rows_of(part), :]

    def for_each_tail_unit(visit, carry, own_lanes=False):
        """carry = visit(u, lane, slot, part, carry) for every unit, a lane's parts unrolled: the per-visit scans pay no division by
        tail_parts (slot (l & 1) * 4 + l // 2 holds lane l's shard). own_lanes: only the four lanes whose pair sums this core makes
        (forward_pair_slots(rank)): the other parity's lanes of the other chips, then its own lane, which sends no pair sum on."""
        chip, parity = rank % 8 // 2, rank % 2

        def visit_lane(index, carry):
            lane = index
            if own_lanes:
                lane = 2 * ((chip + index + 1) % 4) + jnp.where(index == 3, parity, 1 - parity)
            slot = (lane & 1) * 4 + (lane >> 1)
            for part in range(tail_parts):
                carry = visit(lane * tail_parts + part, lane, slot, part, carry)
            return carry

        return jax.lax.fori_loop(0, 4 if own_lanes else 8, visit_lane, carry)

    if paired_tail_units:
        def store_tail_shard(shard, destination, lane_index):
            """encode_tail_unit's inverse (paired units): the shard ref's FP32 values into the first K columns of lane_index's rows."""
            for part in range(tail_parts):
                first = lane_index * tokens_per_lane + part * tail_unit_tokens
                rows = slice(first, first + tail_unit_tokens)
                for c in range(0, expert_rows, 2):
                    word = part * tail_unit_payload + c * tail_unit_rows
                    words = shard[word : word + 2 * tail_unit_rows, :]
                    values = tpu.bitcast(jax.lax.bitcast_convert_type(words, jnp.uint32), jnp.bfloat16).astype(jnp.float32)
                    destination[rows, c * 128 : (c + 1) * 128] = values[:tail_unit_tokens]
                    destination[rows, (c + 1) * 128 : (c + 2) * 128] = values[tail_unit_tokens:]

    def tail_unit_receive(lane, part):
        # Crossed, the slots whose pair sums a core makes hold one lane of each chip, so the lane's chip and the part name the unit.
        return receive_semaphores.at[IN_STREAM_TAIL_SEMAPHORE + (lane >> 1) * tail_parts + part]

    def tail_unit_copy(source_slot, target_slot, part, peer, semaphore, receive):
        return tpu.make_async_remote_copy(
            tail_unit_view(routed_send_storage(), source_slot, part),
            tail_unit_view(expert_local_reduction_vmem, target_slot, part),
            send_semaphores.at[semaphore], receive, device_id=(peer,), device_id_type=pl.DeviceIdType.MESH,
        )

    def tail_sibling_copy(lane, slot, part):
        """forward_sibling_copies' copy of one unit, into its own receive semaphore."""
        return tail_unit_copy(slot, slot, part, rank ^ 1, 10, tail_unit_receive(lane, part))

    def tail_chip_copy(lane, slot, part):
        """The crossed chip stage's copy of one unit of a pair sum: to the core of the sum's lane, into the slot by this chip."""
        chip = rank % 8 // 2
        target = rank ^ (2 * ((lane >> 1) ^ chip)) ^ 1
        return tail_unit_copy(slot, (1 - rank % 2) * 4 + chip, part, target, 11, tail_chip_receive(part))

    def tail_chip_receive(part):
        return receive_semaphores.at[tail_chip_semaphore + part if tail_by_units else 11]

    def encode_tail_unit(lane, slot, part):
        """encode_tail_shard's rows of one unit, from the routed outputs (paired: two column tiles' rows a BF16 tile)."""
        if paired_tail_units:
            row = pl.multiple_of(lane * tokens_per_lane + part * tail_unit_tokens, 8)
            unit = tail_unit_view(routed_send_storage(), slot, part)
            for c in range(0, expert_rows, 2):
                value = jnp.concatenate([
                    routed_outputs_vmem[pl.ds(row, tail_unit_tokens), c * 128 : (c + 1) * 128],
                    routed_outputs_vmem[pl.ds(row, tail_unit_tokens), (c + 1) * 128 : (c + 2) * 128],
                ])
                bits = tpu.bitcast(value.astype(jnp.bfloat16), jnp.uint32)
                unit[c * tail_unit_rows : (c + 2) * tail_unit_rows, :] = jax.lax.bitcast_convert_type(bits, jnp.float32)
            return
        row = pl.multiple_of(lane * tokens_per_lane + part * IN_STREAM_TAIL_TOKENS, 16)
        shards = tail_shards(routed_send_storage())
        for c in range(expert_rows):
            value = routed_outputs_vmem[pl.ds(row, IN_STREAM_TAIL_TOKENS), c * 128 : (c + 1) * 128]
            bits = tpu.bitcast(value.astype(jnp.bfloat16), jnp.uint32)
            shards[slot, c, tail_unit_rows_of(part), :] = jax.lax.bitcast_convert_type(bits, jnp.float32)

    def sum_tail_unit(lane, slot, part):
        """The pair sum of one unit once the sibling's has landed (the forwarding tail's, rows of it), then its chip-to-chip send."""
        tail_sibling_copy(lane, slot, part).wait_recv()

        def decode(value):
            return tpu.bitcast(jax.lax.bitcast_convert_type(value, jnp.uint32), jnp.bfloat16).astype(jnp.float32)

        def encode(value):
            return jax.lax.bitcast_convert_type(tpu.bitcast(value.astype(jnp.bfloat16), jnp.uint32), jnp.float32)

        if paired_tail_units:
            mine = tail_unit_view(routed_send_storage(), slot, part)
            mine[...] = encode(decode(mine[...]) + decode(tail_unit_view(expert_local_reduction_vmem, slot, part)[...]))
        else:
            shards, received = tail_shards(routed_send_storage()), tail_shards(expert_local_reduction_vmem)
            rows = tail_unit_rows_of(part)
            for c in range(expert_rows):
                pair_sum = decode(shards[slot, c, rows, :]) + decode(received[slot, c, rows, :])
                shards[slot, c, rows, :] = encode(pair_sum)

        @pl.when((lane >> 1) != rank % 8 // 2)  # this core's own lane stays for its host sum
        def send_to_chip():
            tail_chip_copy(lane, slot, part).start()

    def advance_tail_units(encode_below=None, sum_landed=False, sum_all=False):
        """One pass over the units: pair-sum those in stage 1 (sum_landed: whose sibling's unit has landed; sum_all: waiting for it),
        then encode those whose last local expert is below encode_below (None: none), the sibling's units started die-to-die."""
        state = tail_units[0]
        expected = expert_rows * tail_unit_rows * 128 * 4 // 32  # DMA counters count 32-byte units
        if sum_landed or sum_all:

            @pl.when(state[2, 1] > 0)
            def pair_stage():
                def visit(u, lane, slot, part, carry):
                    ready = state[1, u] == 1
                    if not sum_all:
                        ready = ready & (pl.semaphore_read(tail_unit_receive(lane, part)) >= expected)

                    @pl.when(ready)
                    def _():
                        sum_tail_unit(lane, slot, part)
                        state[1, u] = 2
                        state[2, 1] = state[2, 1] - 1

                    return carry

                for_each_tail_unit(visit, 0, own_lanes=True)  # only units of these lanes wait in stage 1

        if encode_below is not None:

            @pl.when(state[2, 0] < encode_below)
            def encode_stage():
                lane_index, parity = rank % 8 // 2, rank % 2

                def visit(u, lane, slot, part, smallest):
                    last = state[0, u]
                    pending = state[1, u] == 0
                    final = pending & (last < encode_below)

                    @pl.when(final)
                    def _():
                        encode_tail_unit(lane, slot, part)
                        own = ((lane & 1) == parity) == ((lane >> 1) == lane_index)  # a slot of forward_pair_slots(rank)

                        @pl.when(own)
                        def wait_for_sibling():
                            state[1, u] = 1
                            state[2, 1] = state[2, 1] + 1

                        @pl.when(jnp.logical_not(own))
                        def send_to_sibling():
                            tail_sibling_copy(lane, slot, part).start()
                            state[1, u] = 2

                    return jnp.where(pending & jnp.logical_not(final), jnp.minimum(smallest, last), smallest)

                state[2, 0] = for_each_tail_unit(visit, jnp.int32(1 << 20))

    def init_tail_units():
        """Each unit's last local expert (the stream visits the experts in ascending id), every unit in stage 0."""
        state = tail_units[0]
        selections = selected_experts_vmem[:, :selected_expert_count]
        valid = jax.lax.broadcasted_iota(jnp.int32, selections.shape, 1) < local_route_counts_vmem[:, 0:1]
        last = jnp.max(jnp.where(valid, selections, -1), axis=1, keepdims=True)
        smallest = jnp.int32(1 << 20)
        for u in range(tail_unit_count):
            unit_last = jnp.max(last[u * tail_unit_tokens : (u + 1) * tail_unit_tokens])
            state[0, u] = unit_last
            state[1, u] = 0
            smallest = jnp.minimum(smallest, unit_last)
        state[2, 0] = smallest
        state[2, 1] = 0

    def start_routed_reduction(local_expert_outputs):
        """The latent-up copy and the routed reduction's first sends (forwarding: the shards' encode and the die-to-die start)."""
        expert_transport_payload = local_expert_outputs.shape[0] * expert_payload
        assert reduce_scatter_routed_output or expert_transport_payload <= expert_local_reduction_vmem.shape[1]
        assert routed_send_vmem is None or reduce_scatter_routed_output
        assert routed_consumed is not None or not reduce_scatter_routed_output

        latent_output_copy.start()
        if reduce_scatter_routed_output:
            t1 = _phase_start("t1_routed_send")
            routed_scatter_storage = routed_send_storage()
            if forward_tail and pipelined_sibling_tail:
                assert routed_tail_chunk_count() == 1
                chip = rank % 8 // 2
                for parity in range(2):
                    @pl.when(rank % 2 == parity)
                    def encode_and_send(parity=parity):
                        # The sibling sums this parity's shards of the other chips and its own lane's (2 * chip + 1 - parity).
                        for t in [*range(parity, 8, 2), *range(1 - parity, 8, 2)]:
                            encode_tail_shard(
                                local_expert_outputs[t * tokens_per_lane : (t + 1) * tokens_per_lane],
                                routed_scatter_storage.reshape(8, lane_payload, 128).at[(t & 1) * 4 + t // 2],
                            )
                            copy = sibling_shard_copy((t & 1) * 4 + t // 2, t // 2)
                            pl.when((t // 2 != chip) == (t % 2 == parity))(copy.start)
            elif in_stream_tail:  # the units the stream left, all final now
                advance_tail_units(encode_below=local_expert_count)
            elif forward_tail:
                # Shard t (the tokens of lane t) in slot (t & 1) * 4 + t // 2: each core's shards are contiguous by lane parity.
                for t in range(8):
                    encode_tail_shard(
                        local_expert_outputs[t * tokens_per_lane : (t + 1) * tokens_per_lane],
                        routed_scatter_storage.reshape(8, lane_payload, 128).at[(t & 1) * 4 + t // 2],
                    )
                if routed_tail_chunk_count() == 1:
                    # Started before after_experts, whose next-layer requests then run while it is in flight.
                    for copy in forward_sibling_copies():
                        copy.start()
            elif not early_routed_sends:  # otherwise the stream has encoded and sent every token group
                if batch_size < 8 * tokens_per_lane:
                    # Zero the padding tokens of the last lanes.
                    routed_scatter_storage[...] = jnp.zeros(
                        routed_scatter_storage.shape, jnp.float32
                    )
                encode_expert(local_expert_outputs, routed_scatter_storage)
                for offset in range(7, 0, -1):
                    expert_shard_copy(offset).start()
            _phase_end(t1)
        else:
            encode_expert(
                local_expert_outputs,
                expert_local_reduction_vmem.at[rank % 8],
            )
            for offset in range(7, 0, -1):
                expert_copy(expert_transport_payload, offset).start()

    def store_group_tokens(reduced_expert_outputs, group, by_words=False):
        """group_routed_output: the gathered shards of DP group ``group`` (this host's) into their rows (``by_words``: by
        :func:`_store_wire_rows_f32`, the same bits)."""
        for source_group in range(2):
            @pl.when(group == source_group)
            def store_source_group(source_group=source_group):
                # Each of the group's blocks at its own rows (the other
                # group's rows keep this rank's partials, unused).
                for pair in range(4):
                    block = 2 * pair + source_group
                    if by_words:
                        _store_wire_rows_f32(
                            expert_local_reduction_vmem.bitcast(jnp.uint32).at[block, :lane_payload],
                            reduced_expert_outputs.bitcast(jnp.uint32),
                            block * tokens_per_lane, tokens_per_lane, expert_output_size,
                        )
                        continue
                    reduced_expert_outputs[
                        block * tokens_per_lane : (block + 1) * tokens_per_lane, :expert_output_size
                    ] = decode_gathered_experts(
                        expert_local_reduction_vmem[pl.ds(block, 1), :lane_payload, :]
                    )

    def finish_routed_tail_by_groups(shared_transport_payload, reduced_expert_outputs, reduced_shared_outputs):
        """routed_tail_by_groups: the grouped, pair-split routed tail, run group by group. Each group's rows are summed by the same ops in
        the same order as the whole shard's: the in-host sum once the group's seven partials have landed (its own receive semaphore,
        whatever order the senders finished their groups in), then its host sum to the other hosts and, on the group's cores, the four
        host sums' final sum and its gather sends."""
        lane, host = rank % 8, rank // 8
        own_tokens = lane % 2 == rank // 16
        payload = ROUTED_SEND_GROUP_TOKENS * expert_payload
        host_slots_free = routed_group_consumed.at[ROUTED_TAIL_MAX_GROUPS]

        def rows(g):
            return pl.ds(pl.multiple_of(g * payload, 8), payload)

        def wait_landed(view, semaphore, count):
            for _ in range(count):
                tpu.make_async_copy(view, view, semaphore).wait()

        def host_sum_offsets(own):
            return (1,) if own else (3, 2)  # exchange_group_host_sums' hosts

        def direct_copy(view, offset):
            return tpu.make_async_remote_copy(
                view, view, send_semaphores.at[offset - 1], receive_semaphores.at[offset - 1],
                device_id=(rank ^ offset,), device_id_type=pl.DeviceIdType.MESH,
            )

        def landed(semaphore, count):
            # DMA counters count 32-byte units.
            return pl.semaphore_read(semaphore) >= count * (payload * 128 * 4 // 32)

        t3 = _phase_start("t3_routed_local")
        for own in (True, False):
            @pl.when(own_tokens == own)
            def wait_host_slots(own=own):
                pl.semaphore_wait(host_slots_free, len(host_sum_offsets(own)))

        def sum_group_in_host(g):
            wait_landed(expert_local_reduction_vmem.at[lane, rows(g), :], routed_group_receives.at[0, g], 7)
            expert_local_reduction_vmem.at[lane, rows(g), :][...] = routed_send_storage()[
                pl.ds(pl.multiple_of(lane * lane_payload + g * payload, 8), payload), :
            ]
            encode_expert(
                decode_expert(expert_local_reduction_vmem[:, rows(g), :]),
                expert_host_reduction_vmem.at[host, rows(g), :],
            )
            # The group's receive rows are read: host-mates' gathers may write them.
            for offset in range(1, 8):
                pl.semaphore_signal(routed_group_consumed.at[g], 1, device_id=(rank ^ offset,),
                                    device_id_type=pl.DeviceIdType.MESH)
            for own in (True, False):
                @pl.when(own_tokens == own)
                def send_host_sum(own=own):
                    for offset in host_sum_offsets(own):
                        view = expert_host_reduction_vmem.at[host, rows(g), :]
                        tpu.make_async_remote_copy(
                            view, view, send_semaphores.at[6 + offset], routed_group_receives.at[1, g],
                            device_id=(rank ^ (8 * offset),), device_id_type=pl.DeviceIdType.MESH,
                        ).start()

        _in_arrival_order(routed_tail_groups, lambda g: landed(routed_group_receives.at[0, g], 7), sum_group_in_host)

        # The early sends' sources, before the gather reuses their semaphores.
        for offset in range(7, 0, -1):
            expert_shard_copy(offset).wait_send()
        _phase_end(t3)
        t5 = _phase_start("t5_routed_gather")
        send_group, finish_gather = _pair_split_gather_by_groups(
            own_tokens,
            lambda source_lane: expert_local_reduction_vmem.at[source_lane, :lane_payload, :],
            routed_tail_groups,
            payload,
            direct_copy,
            lambda view, offset: tpu.make_async_copy(view, view, receive_semaphores.at[offset - 1]),
            communication_workspace.pair_semaphores,
        )

        @pl.when(own_tokens)
        def finish_own_groups():
            def sum_group_hosts(g):
                wait_landed(expert_host_reduction_vmem.at[host, rows(g), :], routed_group_receives.at[1, g], 3)
                encode_expert(
                    decode_expert(expert_host_reduction_vmem[:, rows(g), :]),
                    expert_local_reduction_vmem.at[lane, rows(g), :],
                )
                pl.semaphore_wait(routed_group_consumed.at[g], 7)
                send_group(g)

            _in_arrival_order(routed_tail_groups, lambda g: landed(routed_group_receives.at[1, g], 3), sum_group_hosts)

        @pl.when(jnp.logical_not(own_tokens))
        def drain_consumed():
            @pl.loop(0, routed_tail_groups)
            def drain_group(g):
                pl.semaphore_wait(routed_group_consumed.at[g], 7)

        if shared_polled:
            with _phase("t6_shared_during_routed_gather"):
                finish_shared_host_reduction(shared_transport_payload, reduced_shared_outputs)
        finish_gather()
        store_group_tokens(reduced_expert_outputs, rank // 16, by_words=routed_tail_word_store)
        for own in (True, False):
            @pl.when(own_tokens == own)
            def wait_host_sums(own=own):
                for offset in host_sum_offsets(own):
                    expert_copy(lane_payload, offset, True).wait_send()
        _phase_end(t5)
        if not shared_polled:
            t6 = _phase_start("t6_shared_host")
            finish_shared_host_reduction(shared_transport_payload, reduced_shared_outputs)
            _phase_end(t6)

    def finish_tail_by_units(shared_transport_payload, reduced_expert_outputs, reduced_shared_outputs):
        """tail_by_units: the in-stream forwarding tail after the stream, part by part in arrival order: the pair sums still to make
        (as their sibling's units land); a part of this lane once its three chip-stage units and its own pair sum are in, its host sum
        and cross-host sends (exchange_group_host_sums'); on the group's cores, a part once the other hosts' sums of it have landed,
        the four hosts' sum and its gather sends (_pair_split_gather_by_groups). Each part's rows get the whole-shard tail's sums in
        its order: elementwise, the same values."""
        lane, host = rank % 8, rank // 8
        chip, parity = lane // 2, lane % 2
        block = parity * 4
        own_slot = block + chip
        own_tokens = parity == host // 2
        send_slots = routed_send_storage().reshape(8, lane_payload, 128)
        state = tail_units[0]
        unit_units = tail_unit_payload * 128 * 4 // 32  # DMA counters count 32-byte units

        def part_view(shard, part):
            """Part ``part`` of a [>= lane_payload, 128] shard ref, for its DMAs: its rows in a row (paired) or of every column tile."""
            if paired_tail_units:
                return shard.at[pl.ds(pl.multiple_of(part * tail_unit_payload, 8), tail_unit_payload)]
            return shard.at[:lane_payload].reshape(expert_rows, tokens_per_lane // 2, 128).at[:, tail_unit_rows_of(part), :]

        def for_part_rows(part, body):
            """body(rows) over the row ranges of part ``part`` in a shard: the part (paired), or its rows of each column tile."""
            if paired_tail_units:
                body(pl.ds(pl.multiple_of(part * tail_unit_payload, 8), tail_unit_payload))
                return

            @pl.loop(0, expert_rows)
            def column_tile(c):
                body(pl.ds(pl.multiple_of(c * (tokens_per_lane // 2) + part * tail_unit_rows, 8), tail_unit_rows))

        def host_view(part):
            return part_view(expert_host_reduction_vmem.at[host], part)

        def decode(value):
            return tpu.bitcast(jax.lax.bitcast_convert_type(value, jnp.uint32), jnp.bfloat16).astype(jnp.float32)

        def encode(value):
            return jax.lax.bitcast_convert_type(tpu.bitcast(value.astype(jnp.bfloat16), jnp.uint32), jnp.float32)

        def wait_units(view, semaphore, count):
            for _ in range(count):
                tpu.make_async_copy(view, view, semaphore).wait()

        def host_sum_offsets(own):
            return (1,) if own else (3, 2)  # exchange_group_host_sums' hosts

        def host_receive(part):
            return receive_semaphores.at[tail_host_semaphore + part]

        def sum_host(part):
            wait_units(tail_unit_view(expert_local_reduction_vmem, block, part), tail_chip_receive(part), 3)

            def host_sum_rows(rows):
                host_sum = decode(send_slots[own_slot, rows, :])
                for offset in (2, 4, 6):  # crossed chip stage: the pair sums land in this core's block, by sending chip
                    host_sum = host_sum + decode(expert_local_reduction_vmem[block + (chip ^ (offset // 2)), rows, :])
                expert_host_reduction_vmem[host, rows, :] = encode(host_sum)

            for_part_rows(part, host_sum_rows)
            for own in (True, False):
                @pl.when(own_tokens == own)
                def send_host_sum(own=own):
                    for offset in host_sum_offsets(own):
                        tpu.make_async_remote_copy(
                            host_view(part), host_view(part), send_semaphores.at[6 + offset], host_receive(part),
                            device_id=(rank ^ (8 * offset),), device_id_type=pl.DeviceIdType.MESH,
                        ).start()

        send_gather, finish_gather = _pair_split_gather_by_groups(
            own_tokens,
            lambda source_lane: send_slots.at[(source_lane & 1) * 4 + source_lane // 2],
            tail_parts,
            tail_unit_payload,
            lambda view, offset: tpu.make_async_remote_copy(
                view, view, send_semaphores.at[12], receive_semaphores.at[tail_gather_semaphore + offset - 1],
                device_id=(rank ^ offset,), device_id_type=pl.DeviceIdType.MESH,
            ),
            lambda view, offset: tpu.make_async_copy(view, view, receive_semaphores.at[tail_gather_semaphore + offset - 1]),
            communication_workspace.pair_semaphores,
            group_view=part_view,
        )

        def sum_hosts(part):
            wait_units(host_view(part), host_receive(part), 3)

            def hosts_sum_rows(rows):
                send_slots[own_slot, rows, :] = encode(jnp.sum(decode(expert_host_reduction_vmem[:, rows, :]), axis=0))

            for_part_rows(part, hosts_sum_rows)
            send_gather(part)

        # done: bit p, part p's host sum sent; bit tail_parts + p, its final sum and gather sends (the group's cores); bit
        # 2 * tail_parts, every pair sum made.
        pairs_done = 1 << (2 * tail_parts)
        target = jnp.where(own_tokens, (pairs_done << 1) - 1, pairs_done | ((1 << tail_parts) - 1))

        def step(done):
            advance_tail_units(sum_landed=True)
            for part in range(tail_parts):
                ready = (
                    ((done >> part) & 1 == 0) & (state[1, lane * tail_parts + part] == 2)
                    & (pl.semaphore_read(tail_chip_receive(part)) >= 3 * unit_units)
                )
                pl.when(ready)(functools.partial(sum_host, part))
                done = jnp.where(ready, done | (1 << part), done)
            for part in range(tail_parts):
                ready = (
                    own_tokens & ((done >> part) & 1 == 1) & ((done >> (tail_parts + part)) & 1 == 0)
                    & (pl.semaphore_read(host_receive(part)) >= 3 * unit_units)
                )
                pl.when(ready)(functools.partial(sum_hosts, part))
                done = jnp.where(ready, done | (1 << (tail_parts + part)), done)
            return jnp.where(state[2, 1] == 0, done | pairs_done, done)

        t3 = _phase_start("t3_routed_local")
        jax.lax.while_loop(lambda done: done != target, step, jnp.int32(0))
        _phase_end(t3)
        t5 = _phase_start("t5_routed_gather")
        with _phase("t6_shared_during_routed_gather"):
            finish_shared_host_reduction(shared_transport_payload, reduced_shared_outputs)
        finish_gather()
        for source_group in range(2):
            @pl.when(host // 2 == source_group)
            def store_group_rows(source_group=source_group):
                # The other group's rows keep this rank's partials, unused.
                for lane_index in range(source_group, 8, 2):
                    store_tail_shard(send_slots.at[source_group * 4 + lane_index // 2], reduced_expert_outputs, lane_index)
        for own in (True, False):
            @pl.when(own_tokens == own)
            def wait_host_sends(own=own):
                for offset in host_sum_offsets(own):
                    expert_copy(lane_payload, offset, True).wait_send()
        # The units this core sent (by size): die-to-die and chip to chip.
        for semaphore in (10,) * (4 * tail_parts) + (11,) * (3 * tail_parts):
            tail_unit_copy(0, 0, 0, rank ^ 1, semaphore, receive_semaphores.at[11]).wait_send()
        _phase_end(t5)

    def finish_reductions(
        local_expert_outputs,
        reduced_expert_outputs,
        reduced_shared_outputs,
    ):
        transport_batch_size = local_expert_outputs.shape[0]
        shared_transport_payload = transport_batch_size * (
            shared_shard_payload if reduce_scatter_shared_output else shared_payload
        )
        expert_transport_payload = transport_batch_size * expert_payload
        assert (shared_chunk_payload if shared_chunks > 1 else shared_transport_payload) <= shared_local_reduction_vmem.shape[1]

        if after_experts is not None:
            after_experts()

        # The polled path completes this during or immediately after experts.
        t2 = _phase_start("t2_shared_local")
        if not shared_polled:
            finish_shared_reduction(shared_transport_payload)
        _phase_end(t2)

        if reduce_scatter_routed_output and parity_routed_gather:
            # Each lane's host sums go to the 15 peers of its lane parity; every
            # rank adds the four host sums of its parity's tokens and swaps them
            # with its partner lane.
            t3 = _phase_start("t3_routed_local")
            lane = rank % 8
            for offset in range(7, 0, -1):
                expert_shard_copy(offset).wait()
            owned_shard = expert_shard_send_view(lane)[...]
            expert_shard_receive_view(lane)[...] = owned_shard
            staging = expert_local_reduction_vmem.at[lane, :lane_payload, :]
            encode_expert(
                decode_expert(
                    expert_local_reduction_vmem[:, :lane_payload, :]
                ),
                staging,
            )
            slot = expert_host_reduction_vmem.at[
                rank // 8, : 4 * lane_payload, :
            ].reshape(4, lane_payload, 128).at[lane // 2]
            _phase_end(t3)
            t4 = _phase_start("t4_routed_host")
            own_copy = tpu.make_async_copy(staging, slot, send_semaphores.at[8])
            own_copy.start()
            copies = [
                tpu.make_async_remote_copy(
                    staging,
                    slot,
                    send_semaphores.at[7],
                    receive_semaphores.at[7],
                    device_id=(rank ^ offset,),
                    device_id_type=pl.DeviceIdType.MESH,
                )
                for offset in range(30, 0, -2)
            ]
            for copy in copies:
                copy.start()
            own_copy.wait()
            for copy in copies:
                copy.wait_recv()
            for copy in copies:
                copy.wait_send()
            _phase_end(t4)
            t5 = _phase_start("t5_routed_gather")
            parity_tokens = (
                decode_expert(
                    expert_host_reduction_vmem[:, : 4 * lane_payload, :]
                )
                .astype(jnp.bfloat16)
                .astype(jnp.float32)
            )
            # The partner rows start after the staging rows, on a whole tile.
            partner_row = max(16, -(-lane_payload // 8) * 8)
            assert partner_row + 4 * lane_payload <= expert_local_reduction_vmem.shape[1]
            assert 4 * lane_payload <= expert_host_reduction_vmem.shape[1]
            assert batch_size == 8 * tokens_per_lane
            partner_view = expert_local_reduction_vmem.at[
                lane, pl.ds(partner_row, 4 * lane_payload), :
            ]
            encode_expert(parity_tokens, partner_view)
            partner_copy = tpu.make_async_remote_copy(
                partner_view,
                partner_view,
                send_semaphores.at[9],
                receive_semaphores.at[9],
                device_id=(rank ^ 1,),
                device_id_type=pl.DeviceIdType.MESH,
            )
            partner_copy.start()
            partner_copy.wait_recv()
            partner_copy.wait_send()
            partner_tokens = tpu.bitcast(
                jax.lax.bitcast_convert_type(
                    expert_local_reduction_vmem[
                        lane ^ 1, pl.ds(partner_row, 4 * lane_payload), :
                    ],
                    jnp.uint32,
                ),
                jnp.bfloat16,
            ).astype(jnp.float32).reshape(4 * tokens_per_lane, expert_output_size)
            even = lane % 2 == 0
            # Lane l holds tokens l * tokens_per_lane + t; parity block k is lane 2k + parity.
            for k in range(4):
                for t in range(tokens_per_lane):
                    held = k * tokens_per_lane + t
                    reduced_expert_outputs[2 * k * tokens_per_lane + t, :expert_output_size] = jnp.where(
                        even, parity_tokens[held], partner_tokens[held]
                    )
                    reduced_expert_outputs[(2 * k + 1) * tokens_per_lane + t, :expert_output_size] = jnp.where(
                        even, partner_tokens[held], parity_tokens[held]
                    )
            _phase_end(t5)
            t6 = _phase_start("t6_shared_host")
            finish_shared_host_reduction(
                shared_transport_payload, reduced_shared_outputs
            )
            _phase_end(t6)
            reduction_phase[0] += 2
            return
        if forward_tail:
            # Slots are by lane parity: the shard of lane l is slot (l & 1) * 4 + l // 2. Receive slots of expert_local_reduction_vmem: the
            # sibling's four shards land in the slots of forward_pair_slots(rank), the chip stage's three in the others (by sending chip).
            lane = rank % 8
            chip, parity = lane // 2, lane % 2
            block, other = parity * 4, (1 - parity) * 4
            send_slots = routed_send_storage().reshape(8, lane_payload, 128)
            receive_slots = expert_local_reduction_vmem

            def encode_shard_value(value):
                return jax.lax.bitcast_convert_type(tpu.bitcast(value.astype(jnp.bfloat16), jnp.uint32), jnp.float32)

            def decode_shard(value):
                return tpu.bitcast(jax.lax.bitcast_convert_type(value, jnp.uint32), jnp.bfloat16).astype(jnp.float32)

            def tail_copy(source, target, peer, semaphore, receive_slot=None):
                return tpu.make_async_remote_copy(
                    source, target, send_semaphores.at[semaphore],
                    receive_semaphores.at[semaphore if receive_slot is None else receive_slot],
                    device_id=(peer,), device_id_type=pl.DeviceIdType.MESH,
                )

            def finish_copies(copies):
                for copy in copies:
                    copy.start()
                for copy in copies:
                    copy.wait_recv()
                for copy in copies:
                    copy.wait_send()

            chunks = routed_tail_chunk_count()
            if chunks > 1:
                # The five exchanges as a pipeline over row chunks of every shard (config.routed_tail_chunks): chunk k takes stage s at
                # step k + s. Stage 0: die-to-die (sem 10); 1: chip to chip (11); 2: cross-host (7, 8, 9); 3: all-gather to the other
                # chips (12); 4: all-gather to the sibling (13). Each step starts its stages' copies, waits for all of them, then sums the
                # chunks that finished a reduction stage; a chunk's rows are written only by its own stages, so the steps do not collide.
                rows_per_chunk = lane_payload // chunks
                own_slot = block + chip

                def chunk_rows(ch):
                    return pl.ds(ch * rows_per_chunk, rows_per_chunk)

                def host_rows(ch):
                    return expert_host_reduction_vmem.at[rank // 8, chunk_rows(ch), :]

                def stage_copies(stage, ch, asynchronous=False):
                    r = chunk_rows(ch)
                    rv = (lambda: 16 + 4 * stage + ch) if asynchronous else (lambda: None)
                    if stage == 0:
                        return [tail_copy(
                            send_slots.at[pl.ds(other, 4), r, :], receive_slots.at[pl.ds(other, 4), r, :], rank ^ 1, 10, rv(),
                        )]
                    if stage == 1:
                        return [
                            tail_copy(
                                send_slots.at[block + (chip ^ (offset // 2)), r, :], receive_slots.at[other + chip, r, :],
                                rank ^ offset, 11, rv(),
                            )
                            for offset in (2, 4, 6)
                        ]
                    if stage == 2:
                        return [tail_copy(host_rows(ch), host_rows(ch), rank ^ (8 * offset), 6 + offset, rv()) for offset in (1, 2, 3)]
                    if stage == 3:
                        return [
                            tail_copy(send_slots.at[own_slot, r, :], send_slots.at[own_slot, r, :], rank ^ offset, 12, rv())
                            for offset in (2, 4, 6)
                        ]
                    return [tail_copy(
                        send_slots.at[pl.ds(block, 4), r, :], send_slots.at[pl.ds(block, 4), r, :], rank ^ 1, 13, rv(),
                    )]

                def sum_stage(stage, ch):
                    r = chunk_rows(ch)
                    if stage == 0:  # my four pairs
                        for q in range(4):
                            send_slots.at[block + q, r, :][...] = encode_shard_value(
                                decode_shard(send_slots[block + q, r, :]) + decode_shard(receive_slots[block + q, r, :])
                            )
                    elif stage == 1:  # my host's sum of this lane parity's shard
                        host_sum = decode_shard(send_slots[block + chip, r, :])
                        for offset in (2, 4, 6):
                            host_sum = host_sum + decode_shard(receive_slots[other + (chip ^ (offset // 2)), r, :])
                        host_rows(ch)[...] = encode_shard_value(host_sum)
                    else:  # the four hosts' sums
                        send_slots.at[own_slot, r, :][...] = encode_shard_value(
                            jnp.sum(decode_shard(expert_host_reduction_vmem[:, r, :]), axis=0)
                        )

                tp = _phase_start("t3_routed_pipeline")
                if _config().routed_tail_async:
                    # Per-chunk schedule (config.routed_tail_async): each (stage, chunk) has its own receive semaphore; a chunk waits only for
                    # its own stage's receives, sums, then starts its next stage; the sends are all waited at the end.
                    sent = []
                    stage_copy_lists = {}
                    for step in range(chunks + 5):
                        for ch in range(chunks):
                            stage = step - ch
                            if stage < 0 or stage > 5:
                                continue
                            if stage > 0:
                                for copy in stage_copy_lists[(stage - 1, ch)]:
                                    copy.wait_recv()
                                if stage - 1 < 3:
                                    sum_stage(stage - 1, ch)
                            if stage < 5:
                                copies = stage_copies(stage, ch, True)
                                stage_copy_lists[(stage, ch)] = copies
                                for copy in copies:
                                    copy.start()
                                sent += copies
                        if step == 3:  # the first all-gather copies are in flight
                            with _phase("t6_shared_during_routed_gather"):
                                finish_shared_host_reduction(shared_transport_payload, reduced_shared_outputs)
                    for copy in sent:
                        copy.wait_send()
                    chunk_steps = 0
                else:
                    chunk_steps = chunks + 4
                for step in range(chunk_steps):
                    copies = []
                    for stage in range(5):
                        if 0 <= step - stage < chunks:
                            copies += stage_copies(stage, step - stage)
                    for copy in copies:
                        copy.start()
                    if step == 3:  # the first all-gather copies are in flight
                        with _phase("t6_shared_during_routed_gather"):
                            finish_shared_host_reduction(shared_transport_payload, reduced_shared_outputs)
                    for copy in copies:
                        copy.wait_recv()
                    for copy in copies:
                        copy.wait_send()
                    for stage in range(3):
                        if 0 <= step - stage < chunks:
                            sum_stage(stage, step - stage)
                _phase_end(tp)
                t5 = _phase_start("t5_routed_gather")
                for lane_index in range(8):
                    store_tail_shard(send_slots.at[(lane_index & 1) * 4 + lane_index // 2], reduced_expert_outputs, lane_index)
                _phase_end(t5)
                reduction_phase[0] += 2
                return

            t3 = _phase_start("t3_routed_local")
            # Each stage waits for its receives only; its sends' slots are next written by the gather, so their waits follow the
            # cross-host exchange.
            def start_and_receive(copies):
                for copy in copies:
                    copy.start()
                for copy in copies:
                    copy.wait_recv()
                return copies

            if tail_by_units:
                finish_tail_by_units(shared_transport_payload, reduced_expert_outputs, reduced_shared_outputs)
                reduction_phase[0] += 2
                return

            crossed = int(ROUTED_TAIL_CROSSED_CHIP_STAGE)
            sent_block, received_block = (other, block) if crossed else (block, other)
            if in_stream_tail:
                # The pair sums and chip sends of the units the stream left, then the other chips' units of this core's lane.
                advance_tail_units(sum_all=True)
                local_sends = [  # waited for by size: the units this core sent, die-to-die and chip to chip
                    tail_unit_copy(0, 0, 0, rank ^ 1, semaphore, receive_semaphores.at[11])
                    for semaphore in (10,) * (4 * tail_parts) + (11,) * (3 * tail_parts)
                ]
                for copy in local_sends[4 * tail_parts:]:
                    copy.wait_recv()
            else:
                # Die-to-die: the four shards whose pair sums the sibling makes, started with their encode (t1).
                local_sends = forward_sibling_copies()

                def pair_sum(slot):
                    # Each pair sum adds the pair's two partials (on either core: a + b == b + a).
                    send_slots.at[slot][...] = encode_shard_value(
                        decode_shard(send_slots[slot]) + decode_shard(receive_slots[slot, :lane_payload, :])
                    )

                # Chip to chip: each pair sum I made for another chip's lane, to that lane's core (ROUTED_TAIL_CROSSED_CHIP_STAGE: the
                # other parity), into the slot by my chip of my other parity block (crossed: the receiver's own block, which its sibling
                # leaves free).
                def chip_copy(offset):
                    return tail_copy(
                        send_slots.at[sent_block + (chip ^ (offset // 2))], receive_slots.at[other + chip, :lane_payload, :],
                        rank ^ offset ^ crossed, 11,
                    )

                if pipelined_sibling_tail:
                    # The sibling's shards of the other chips' lanes of my other parity, each summed and sent on as it lands, then my own.
                    for source_chip in range(4):
                        @pl.when(source_chip != chip)
                        def sum_and_send(source_chip=source_chip):
                            sibling_shard_copy(other + source_chip, source_chip).wait_recv()
                            pair_sum(other + source_chip)
                            chip_copy(2 * (source_chip ^ chip)).start()

                    sibling_shard_copy(block + chip, chip).wait_recv()
                    pair_sum(block + chip)
                    chip_copies = [chip_copy(offset) for offset in (2, 4, 6)]
                    for copy in chip_copies:
                        copy.wait_recv()
                    local_sends += chip_copies
                else:
                    for copy in local_sends:
                        copy.wait_recv()
                    for slot in forward_pair_slots(rank):
                        pair_sum(slot)
                    local_sends += start_and_receive([chip_copy(offset) for offset in (2, 4, 6)])
            host_sum = decode_shard(send_slots[block + chip])
            for offset in (2, 4, 6):
                host_sum = host_sum + decode_shard(receive_slots[received_block + (chip ^ (offset // 2)), :lane_payload, :])
            expert_host_reduction_vmem.at[rank // 8, :lane_payload, :][...] = encode_shard_value(host_sum)
            _phase_end(t3)
            t4 = _phase_start("t4_routed_host")
            group = rank // 16
            own_tokens = parity == group
            if group_routed_output:
                wait_host_sends = exchange_group_host_sums(own_tokens)
            else:
                for offset in range(3, 0, -1):
                    expert_copy(lane_payload, offset, True).start()
                for offset in range(3, 0, -1):
                    expert_copy(lane_payload, offset, True).wait()
            for copy in local_sends:
                copy.wait_send()
            _phase_end(t4)
            t5 = _phase_start("t5_routed_gather")
            own_slot = block + chip
            if group_routed_output:
                # The host keeps only its group's rows, the shards of the lanes of parity `group`: those four cores send their
                # sum straight to the host's seven other cores (into the slots the full gather fills), one exchange instead of two.
                def group_copy(offset):
                    return tail_copy(send_slots.at[own_slot], send_slots.at[own_slot], rank ^ offset, 12)

                group_receive = tpu.make_async_copy(send_slots.at[own_slot], send_slots.at[own_slot], receive_semaphores.at[12])

                @pl.when(own_tokens)
                def send_group_shard():
                    encode_expert(
                        decode_expert(expert_host_reduction_vmem[:, :lane_payload, :]),
                        send_slots.at[own_slot],
                    )
                    if not pair_split_routed_gather:
                        for offset in range(7, 0, -1):
                            group_copy(offset).start()

                if pair_split_routed_gather:
                    # One receive semaphore for every shard: the parts are swapped once all have landed.
                    finish_split_gather = _pair_split_group_gather(
                        own_tokens,
                        lambda source_lane: send_slots.at[(source_lane & 1) * 4 + source_lane // 2],
                        lambda view, offset: tail_copy(view, view, rank ^ offset, 12),
                        lambda view, offset: tpu.make_async_copy(view, view, receive_semaphores.at[12]),
                        communication_workspace.pair_semaphores,
                        per_slot_receives=False,
                    )

                with _phase("t6_shared_during_routed_gather"):
                    finish_shared_host_reduction(shared_transport_payload, reduced_shared_outputs)

                if pair_split_routed_gather:
                    finish_split_gather()  # pyrefly: ignore[unbound-name]
                else:
                    @pl.when(own_tokens)
                    def finish_group_shards():
                        for _ in (2, 4, 6):  # from this parity's cores on the other chips
                            group_receive.wait()
                        for offset in range(7, 0, -1):
                            group_copy(offset).wait_send()

                    @pl.when(jnp.logical_not(own_tokens))
                    def receive_group_shards():
                        for _ in (1, 3, 5, 7):  # from the four cores of the other parity
                            group_receive.wait()

                for source_group in range(2):
                    @pl.when(group == source_group)
                    def store_group_rows(source_group=source_group):
                        # The other group's rows keep this rank's partials, unused.
                        for lane_index in range(source_group, 8, 2):
                            store_tail_shard(send_slots.at[source_group * 4 + lane_index // 2], reduced_expert_outputs, lane_index)
                wait_host_sends()  # pyrefly: ignore[unbound-name]
                _phase_end(t5)
                reduction_phase[0] += 2
                return
            encode_expert(
                decode_expert(expert_host_reduction_vmem[:, :lane_payload, :]),
                send_slots.at[own_slot],
            )
            chip_copies = [
                tail_copy(send_slots.at[own_slot], send_slots.at[own_slot], rank ^ offset, 12) for offset in (2, 4, 6)
            ]
            for copy in chip_copies:
                copy.start()
            with _phase("t6_shared_during_routed_gather"):
                finish_shared_host_reduction(shared_transport_payload, reduced_shared_outputs)
            for copy in chip_copies:
                copy.wait_recv()
            for copy in chip_copies:
                copy.wait_send()
            finish_copies([tail_copy(
                send_slots.at[pl.ds(block, 4)], send_slots.at[pl.ds(block, 4)], rank ^ 1, 13,
            )])
            for lane_index in range(8):
                store_tail_shard(send_slots.at[(lane_index & 1) * 4 + lane_index // 2], reduced_expert_outputs, lane_index)
            _phase_end(t5)
            reduction_phase[0] += 2
            return
        if reduce_scatter_routed_output and routed_tail_by_groups:
            finish_routed_tail_by_groups(shared_transport_payload, reduced_expert_outputs, reduced_shared_outputs)
            reduction_phase[0] += 2
            return
        if reduce_scatter_routed_output:
            t3 = _phase_start("t3_routed_local")
            lane = rank % 8
            # With their own send buffer (routed_send_vmem), the shard sends are waited for once the gather reuses their
            # semaphores; otherwise the buffer is this lane's receive slot, written next.
            defer_shard_sends = routed_send_vmem is not None
            for offset in range(7, 0, -1):
                if defer_shard_sends:
                    expert_shard_copy(offset).wait_recv()
                else:
                    expert_shard_copy(offset).wait()
            owned_shard = expert_shard_send_view(lane)[...]
            expert_shard_receive_view(lane)[...] = owned_shard
            encode_expert(
                decode_expert(
                    expert_local_reduction_vmem[:, :lane_payload, :]
                ),
                expert_host_reduction_vmem.at[rank // 8],
            )
            # The receive slots are read: host-mates' all-gathers may reuse them.
            for offset in range(1, 8):
                pl.semaphore_signal(routed_consumed, 1, device_id=(rank ^ offset,),
                                    device_id_type=pl.DeviceIdType.MESH)
            _phase_end(t3)
            t4 = _phase_start("t4_routed_host")
            if group_routed_output:
                group = rank // 16
                own_tokens = lane % 2 == group
                wait_host_sends = exchange_group_host_sums(own_tokens)
            else:
                for offset in range(3, 0, -1):
                    expert_copy(lane_payload, offset, True).start()
                for offset in range(3, 0, -1):
                    expert_copy(lane_payload, offset, True).wait()
            _phase_end(t4)
            t5 = _phase_start("t5_routed_gather")

            reduced_token = decode_expert(
                expert_host_reduction_vmem[:, :lane_payload, :]
            )
            encode_expert(
                reduced_token,
                expert_local_reduction_vmem.at[lane],
            )
            pl.semaphore_wait(routed_consumed, 7)
            if defer_shard_sends:
                for offset in range(7, 0, -1):
                    expert_shard_copy(offset).wait_send()
            if group_routed_output and pair_split_routed_gather:
                def direct_copy(view, offset):
                    return tpu.make_async_remote_copy(
                        view, view, send_semaphores.at[offset - 1], receive_semaphores.at[offset - 1],
                        device_id=(rank ^ offset,), device_id_type=pl.DeviceIdType.MESH,
                    )

                # pyrefly: ignore[unbound-name]
                finish_split_gather = _pair_split_group_gather(
                    own_tokens,
                    lambda source_lane: expert_local_reduction_vmem.at[source_lane, :lane_payload, :],
                    direct_copy,
                    lambda view, offset: tpu.make_async_copy(view, view, receive_semaphores.at[offset - 1]),
                    communication_workspace.pair_semaphores,
                    per_slot_receives=True,
                )
            elif group_routed_output:
                # pyrefly: ignore[unbound-name]
                @pl.when(own_tokens)
                def send_group_tokens():
                    for offset in range(7, 0, -1):
                        expert_copy(lane_payload, offset).start()
            else:
                for offset in range(7, 0, -1):
                    expert_copy(lane_payload, offset).start()
            if shared_polled:
                # Shared-output conversion/reduction is independent of the
                # routed gather and uses a separate transport buffer.
                with _phase("t6_shared_during_routed_gather"):
                    finish_shared_host_reduction(
                        shared_transport_payload, reduced_shared_outputs
                    )
            if group_routed_output:
                # The group's tokens come from the host-mates whose lane parity
                # is the group: even offsets for those lanes, odd for the rest.
                def lane_slot(offset):
                    # The slot the host-mate rank ^ offset gathers its tokens into.
                    view = expert_local_reduction_vmem.at[lane ^ offset, :lane_payload, :]
                    return tpu.make_async_copy(view, view, receive_semaphores.at[offset - 1])

                if pair_split_routed_gather:
                    finish_split_gather()  # pyrefly: ignore[unbound-name]
                else:
                    for parity in range(2):
                        @pl.when(own_tokens == (parity == 0))
                        def receive_group_tokens(parity=parity):
                            if parity == 0:
                                for offset in range(7, 0, -1):
                                    expert_copy(lane_payload, offset).wait_send()
                            for offset in range(7, 0, -1):
                                if offset % 2 == parity:
                                    lane_slot(offset).wait()

                store_group_tokens(reduced_expert_outputs, group)  # pyrefly: ignore[unbound-name]
            else:
                for offset in range(7, 0, -1):
                    expert_copy(lane_payload, offset).wait()
                reduced_expert_outputs[:, :expert_output_size] = (
                    decode_gathered_experts(
                        expert_local_reduction_vmem[:, :lane_payload, :]
                    )
                )
            if group_routed_output:
                wait_host_sends()  # pyrefly: ignore[unbound-name]
            _phase_end(t5)
            if not shared_polled:
                t6 = _phase_start("t6_shared_host")
                finish_shared_host_reduction(
                    shared_transport_payload, reduced_shared_outputs
                )
                _phase_end(t6)
            reduction_phase[0] += 2
            return
        for offset in range(7, 0, -1):
            expert_copy(expert_transport_payload, offset).wait()
        encode_expert(
            decode_expert(
                expert_local_reduction_vmem[:, :expert_transport_payload, :]
            ),
            expert_host_reduction_vmem.at[rank // 8],
        )
        for offset in range(3, 0, -1):
            expert_copy(
                expert_transport_payload, offset, True
            ).start()
        for offset in range(3, 0, -1):
            expert_copy(expert_transport_payload, offset, True).wait()
        reduced_expert_outputs[...] = jnp.zeros(
            reduced_expert_outputs.shape, jnp.float32
        )
        reduced_expert_outputs[:, :expert_output_size] = decode_expert(
            expert_host_reduction_vmem[:, :expert_transport_payload, :]
        )

        finish_shared_host_reduction(
            shared_transport_payload, reduced_shared_outputs
        )
        reduction_phase[0] += 2


    shared_event = []  # chunk mode: the SMEM event counter, bound where the stream runs
    shared_events = 3 * shared_chunks  # per chunk: issue the in-host exchange, sum it and start the host exchange, sum the host payloads

    def shared_chunk_rows(chunk):
        return shared_outputs_vmem.at[
            pl.ds(pl.multiple_of(chunk * shared_chunk_tokens, shared_chunk_tokens), shared_chunk_tokens)
        ]

    def signal_shared_consumed(index, offsets):
        for offset in offsets:
            pl.semaphore_signal(shared_consumed.at[index], 1, device_id=(rank ^ offset,),
                                device_id_type=pl.DeviceIdType.MESH)

    def finish_shared_chunk_in_host(chunk):
        """finish_shared_reduction for one chunk: the lanes' sum, then the host sends, each slot reused only once its
        reader has read the previous chunk's."""
        payload = shared_chunk_payload
        for offset in range(7, 0, -1):
            shared_shard_copy(offset).wait()
        encode_shared_shard(
            decode_shared_shard(shared_local_reduction_vmem[:, :payload, :]),
            shared_host_reduction_vmem.at[rank // 8],
        )
        signal_shared_consumed(0, range(1, 8))  # this rank's receive lanes are read

        @pl.when(chunk > 0)
        def _():
            pl.semaphore_wait(shared_consumed.at[1], 3)

        for offset in range(3, 0, -1):
            shared_copy(payload, offset, True).start()

    def shared_event_step(state, check_ready):
        """Advance the chunked shared reduction by one event, if its transfers have completed (``check_ready``) or after waiting for them."""
        event = state[0]
        chunk = event // 3
        kind = event - 3 * chunk
        expected = shared_chunk_payload * 128 * 4 // 32  # DMA counters count 32-byte units

        def when_ready(ready, body):
            if check_ready:
                pl.when(ready)(body)
            else:
                body()

        @pl.when(kind == 0)
        def issue_chunk():
            # The chunk's sends land in the host-mates' receive lanes: only once each has read the previous chunk's.
            def body():
                pl.semaphore_wait(shared_consumed.at[0], 7)
                begin_shared_reduction(shared_chunk_rows(chunk)[:, :shared_width].astype(jnp.bfloat16))
                state[0] = event + 1

            when_ready(pl.semaphore_read(shared_consumed.at[0]) >= 7, body)

        @pl.when(kind == 1)
        def sum_in_host():
            ready = pl.semaphore_read(shared_consumed.at[1]) >= jnp.where(chunk > 0, 3, 0)
            for peer in range(7):
                ready = ready & (pl.semaphore_read(shared_send_semaphores.at[peer]) >= expected)
                ready = ready & (pl.semaphore_read(shared_receive_semaphores.at[peer]) >= expected)

            def body():
                finish_shared_chunk_in_host(chunk)
                state[0] = event + 1

            when_ready(ready, body)

        @pl.when(kind == 2)
        def sum_hosts():
            # Grouped: the half of every block pair that shared_copy's grouped view sends.
            host_expected = expected // 2 if group_shared_output else expected
            ready = jnp.bool_(True)
            for offset in (1, 2, 3):
                ready = ready & (pl.semaphore_read(shared_send_semaphores.at[6 + offset]) >= host_expected)
                ready = ready & (pl.semaphore_read(shared_receive_semaphores.at[6 + offset]) >= host_expected)

            def body():
                finish_shared_host_chunk(shared_chunk_payload, shared_chunk_rows(chunk))
                signal_shared_consumed(1, [8 * offset for offset in (1, 2, 3)])
                state[0] = event + 1

            when_ready(ready, body)

    def encode_first_shared():  # the shared reduction's first (chunk's) payload, rows 0..shared_chunk_tokens of the batch
        if shared_chunks > 1:
            encode_shared_reduction(shared_outputs_vmem[pl.ds(0, shared_chunk_tokens), :shared_width].astype(jnp.bfloat16))
        elif shared_sharded:
            assert reduce_scatter_shared_output
            encode_shared_reduction(
                routed_outputs_vmem[:, :shared_width].astype(jnp.bfloat16)
            )
        else:
            encode_shared_reduction(shared_outputs_vmem[...])

    def send_first_shared():
        send_shared_reduction(shared_chunk_tokens)
        if shared_chunks > 1:
            shared_event[0][0] = 1

    def start_shared_reduction():
        encode_first_shared()
        send_first_shared()

    # With the staged latent gather the shared reduction's sends start after the gather: they (about 1.8 MB a core to the host's other
    # cores) would otherwise share the host's links with the gather's host stage and slow it by 3-4x; the reduction has the whole expert
    # loop. Its encode reads no latent, so it runs under the gather's sibling stage, before the stream's wait for it.
    if shared_chunks > 1:
        assert shared_consumed is not None, "shared_reduction_chunks needs the routed reduce-scatter's consumed semaphores"
        assert (
            reduce_scatter_shared_output and shared_sharded and overlap_shared_reduction and staged_gather and forward_tail
            and routed_stream
        ), "shared_reduction_chunks needs the sharded shared reduction, the polled overlap, the staged gather and the forwarding tail"
    if not staged_gather:
        start_shared_reduction()
    if overlap_latent_gather and not routed_stream:  # Kimi's loop reads the latent from its first step
        wait_for_latent_gather()
    def encode_first_and_init_tail():
        encode_first_shared()
        init_tail_units()

    # The new stream waits for the gather itself, right before its first read of the latent (after its routing-only setup).
    stream_options = (
        {
            "before_latent": wait_for_latent_gather_staged if staged_gather else wait_for_latent_gather if overlap_latent_gather else None,
            "advance_latent": latent_gather_stage_three if staged_gather else None,
            "under_latent": encode_first_and_init_tail if in_stream_tail else encode_first_shared if staged_gather else None,
            "after_latent": send_first_shared if staged_gather else None,
            "advance_latent_ready": latent_stage_three_ready if staged_gather and poll_latent_stage_three else None,
            "router_scores": workspace.routing_scores_vmem,  # free once the routes are selected
            "early_setup": expert_early_setup,
            "triple_passes": expert_triple_passes,
            "unrolled_quantize": expert_unrolled_quantize,
            "final_groups": (ROUTED_SEND_GROUP_TOKENS, send_routed_group) if early_routed_sends else None,
            "hot_routes": EXPERT_REPLICA_SLOTS if hot_expert_replicas else 0,
            **({"narrow_rows": routed_expert_stream.NARROW_ROWS} if narrow_visits else {}),
        }
        if routed_stream
        else {}
    )

    def run_expert_stream(progress, before_visit=None):
        (routed_expert_stream.run_routed_expert_stream if routed_stream else _run_routed_expert_stream)(
            latent_vmem,
            selected_experts_vmem[:, :selected_expert_count],
            selected_probabilities_vmem[:, :selected_expert_count],
            local_route_counts_vmem[:, 0],
            probability_totals_vmem[:, 0],
            expert_gate_up_vmem,
            expert_gate_up_scale_vmem,
            expert_down_vmem,
            expert_down_scale_vmem,
            routed_outputs_vmem,
            gate_up_accumulator_vmem,
            down_accumulator_vmem,
            processed_routes_vmem,
            first_compact_source_vmem,
            second_compact_source_vmem,
            copy_expert,
            expert_input_size=expert_input_size,
            expert_width=expert_width,
            expert_output_size=expert_output_size,
            group_pending_routes=group_pending_expert_routes,
            progress=progress,
            expert_order_once=expert_order_once,
            one_sequence=one_sequence,
            expert_order_scalar=expert_order_scalar,
            expert_pieces=expert_pieces,
            expert_pieces_short_rows=expert_pieces_short_rows,
            output_gather=output_gather,
            paired_staging=paired_staging,
            plan_sixteen_rows=plan_sixteen_rows,
            sixteen_row_passes=sixteen_row_passes,
            **stream_options,
            **({"before_visit": before_visit} if before_visit is not None else {}),
        )

    def run_with_shared_progress(progress_state):
        progress_state[0] = shared_events if shared_chunks > 1 else 0  # chunked: idle until the first chunk is issued
        shared_event.append(progress_state)
        payload = batch_size * (shared_shard_payload if reduce_scatter_shared_output else shared_payload)
        # Seven copies, each with its own send/receive semaphore. DMA counters
        # count 32-byte units; both ends must be complete before reusing sources.
        expected = payload * 128 * 4 // 32

        def poll_chunks(iteration):
            @pl.when((progress_state[0] < shared_events) & (iteration % _config().shared_reduction_poll == 0))
            def advance_chunks():
                with _phase("t2_shared_local_polled"):
                    shared_event_step(progress_state, True)

        def poll_shared(iteration):
            @pl.when((progress_state[0] == 0) & (iteration % 4 == 0))
            def try_progress():
                ready = jnp.bool_(True)
                for peer in range(7):
                    ready = ready & (pl.semaphore_read(shared_send_semaphores.at[peer]) >= expected)
                    ready = ready & (pl.semaphore_read(shared_receive_semaphores.at[peer]) >= expected)
                @pl.when(ready)
                def advance():
                    with _phase("t2_shared_local_polled"):
                        finish_shared_reduction(payload)
                    progress_state[0] = 1

        def advance_tail(j, expert):
            # Once chunk 1's in-host sum is done (event 3 + 1), every host-mate has issued that chunk from its visit loop, past the
            # quantize that last reads latent_gather, which the units' receive slots alias with the VMEM profile.
            state = tail_units[0]

            @pl.when((progress_state[0] > 3 + 1) & ((state[2, 1] > 0) | (state[2, 0] < expert)))
            def _():
                with _phase("t1_routed_send_in_stream"):
                    advance_tail_units(encode_below=expert, sum_landed=True)

        with _phase("p4_experts"):
            run_expert_stream(poll_chunks if shared_chunks > 1 else poll_shared, advance_tail if in_stream_tail else None)
        if shared_chunks > 1:
            @pl.when(progress_state[0] < shared_events)
            def drain_chunks():
                def one(_, carry):
                    @pl.when(progress_state[0] < shared_events)
                    def next_event():
                        with _phase("t2_shared_local_drain"):
                            shared_event_step(progress_state, False)
                    return carry

                jax.lax.fori_loop(0, shared_events, one, 0)
            # The last chunk's reads, so the next layer's chunk 0 may reuse the lanes and host slots.
            pl.semaphore_wait(shared_consumed.at[0], 7)
            pl.semaphore_wait(shared_consumed.at[1], 3)
            return

        @pl.when(progress_state[0] == 0)
        def drain_shared():
            with _phase("t2_shared_local_drain"):
                finish_shared_reduction(payload)
            progress_state[0] = 1

    def expert_region():
        if shared_polled:
            pl.run_scoped(run_with_shared_progress, progress_state=tpu.SMEM((1,), jnp.int32))
        else:
            with _phase("p4_experts"):
                run_expert_stream(None)
        start_routed_reduction(routed_outputs_vmem[...])

    def experts_and_reductions():
        if routed_send_in_expert_region:
            # A loop of one trip whose count is read at run time: the instruction overlays keep it as one region, so the routed sends
            # end the expert stream's overlay and the switch to the next overlay runs while they are in flight.
            pl.loop(0, (reduction_phase[0] >= 0).astype(jnp.int32))(lambda _: expert_region())
        else:
            expert_region()
        finish_reductions(
            routed_outputs_vmem[...],
            routed_outputs_vmem,
            shared_outputs_vmem,
        )

    if in_stream_tail:
        assert not routed_send_in_expert_region

        def with_tail_units(state):
            tail_units.append(state)
            experts_and_reductions()

        pl.run_scoped(with_tail_units, tpu.SMEM((3, 128), jnp.int32))
    else:
        experts_and_reductions()
    t7 = _phase_start("t7_latent_up")
    # group_transport sends on only this host's DP group's rows (block 2 q + group of each pair q), so only they are normalized
    # and projected, as one block of whole tiles (every row's sums are its own).
    group_block_tokens = batch_size // token_scatter_owners // 2
    group_rows_only = token_scatter_output and group_transport and group_block_tokens % 8 == 0

    def held_rows(ref):
        if not group_rows_only:
            return ref[...]
        start = (rank // 16) * group_block_tokens
        return jnp.concatenate([
            ref[pl.ds(pl.multiple_of(start + 2 * q * group_block_tokens, 8), group_block_tokens)]
            for q in range(token_scatter_owners)
        ], axis=0)

    routed = held_rows(routed_outputs_vmem).astype(jnp.bfloat16).astype(jnp.float32)
    normalized = (
        routed
        * jax.lax.rsqrt(
            jnp.sum(routed * routed, axis=1, keepdims=True)
            / latent_feature_count
            + epsilon
        )
        * weights.latent_normalization[...]
    ).astype(jnp.bfloat16)
    latent_output_copy.wait()
    # The contraction is independent across batch rows. Let Mosaic lower
    # it as one native row tile so the resident weight is consumed once.
    up = _dot(
        normalized[:, :expert_output_size],
        weights.latent_output_projection_vmem[...],
    )

    local_sum = up + held_rows(
        shared_outputs_vmem
        if shared_sharded
        else shared_outputs_vmem.at[:, pl.ds((rank % 8) * 1024, 1024)]
    )
    local_output = local_sum.astype(jnp.bfloat16)
    if after_latent_up is not None:
        after_latent_up()
    _phase_end(t7)
    t8 = _phase_start("t8_output_transport")
    if token_scatter_output:
        # Each lane owns 1024 hidden columns for all tokens. Send each peer
        # only the rows owned by its local row owner (rank pair or rank).
        # All seven transfers are independent messages, so the token /
        # feature transpose completes in one communication phase.
        owners = token_scatter_owners
        tokens_per_pair = batch_size // owners // (2 if group_transport else 1)
        payload_rows = tokens_per_pair * 1024 // 128
        lane = rank % 8
        pair = lane // (8 // owners)
        if group_transport:
            # This host's group's rows: the first half of each slot (single owners: send slot 2 q + t, target lane
            # 2 q + t's rows, in quarter t of slot q).
            split = 2 if single_owner_transport else 1
            assert split == 1 or owners == 4
            owner_tokens = tokens_per_pair // split
            owner_payload = owner_tokens * 1024 // 128
            owner_stride = _staging_slot_rows(owner_payload)

            def send_slot(index):
                if split == 1:
                    return output_vmem.at[index, pl.ds(0, payload_rows)]
                return output_vmem.at[index // 2, pl.ds((index % 2) * owner_stride, owner_payload)]

            def receive_slot(index):
                return output_vmem.at[owners + index, pl.ds(0, owner_payload)]

            group = rank // 16
            for target in range(owners * split):
                target_pair, target_half = divmod(target, split)
                # The target pair's rows of this host's group: block 2 * pair + group. The other group's rows of local_sum are left
                # unreduced by the routed and shared reductions and may hold any bits.
                # Sliced from the FP32 sum, then rounded: a BF16 slice starting
                # half-way into a packed row tile gave wrong rows.
                if group_rows_only:
                    row_start = target_pair * tokens_per_pair + target_half * owner_tokens
                    rows = local_sum[row_start : row_start + owner_tokens]
                else:
                    row_start = 2 * target_pair * tokens_per_pair + target_half * owner_tokens
                    rows = jnp.where(
                        group == 0,
                        local_sum[row_start : row_start + owner_tokens],
                        local_sum[row_start + tokens_per_pair : row_start + tokens_per_pair + owner_tokens],
                    )
                send_slot(target)[...] = rows.astype(jnp.bfloat16).reshape(owner_payload, 128)
            for own_pair in range(owners):
                @pl.when(pair == own_pair)
                def keep_own_rows(own_pair=own_pair):
                    for own_lane in (2 * own_pair, 2 * own_pair + 1):
                        @pl.when(lane == own_lane)
                        def store(own_lane=own_lane):
                            receive_slot(own_lane)[...] = send_slot(own_lane if split == 2 else own_pair)[...]
            # pair_split_transport: offsets 2.. reach another chip, whose core of parity t gets half t of the slot (the pair's first or
            # second half of rows) and forwards it to its sibling (semaphore 7).
            assert not pair_split_transport or (split == 1 and owners == 4 and owner_payload % 32 == 0)
            half_payload = owner_payload // 2

            def half_slot(view, half):
                return view.at[pl.ds(pl.multiple_of(half * half_payload, 16), half_payload)]

            def split_offset(offset):
                return pair_split_transport and offset > 1

            copies = []
            for offset in range(7, 0, -1):
                target_lane = lane ^ offset
                source = send_slot(target_lane if split == 2 else target_lane // (8 // owners))
                target = receive_slot(lane)
                if split_offset(offset):
                    source, target = half_slot(source, target_lane % 2), half_slot(target, target_lane % 2)
                copy = tpu.make_async_remote_copy(
                    source,
                    target,
                    output_send_semaphores.at[offset - 1],
                    output_receive_semaphores.at[offset - 1],
                    device_id=(rank ^ offset,),
                    device_id_type=pl.DeviceIdType.MESH,
                )
                copy.start()
                copies.append(copy)
            for offset in range(7, 0, -1):
                # The data lands in the sender's slot.
                landed = receive_slot(lane ^ offset)
                if split_offset(offset):
                    landed = half_slot(landed, lane % 2)
                tpu.make_async_copy(landed, landed, output_receive_semaphores.at[offset - 1]).wait()
                if split_offset(offset):
                    copies.append(tpu.make_async_remote_copy(
                        landed, landed, output_send_semaphores.at[7], output_receive_semaphores.at[7],
                        device_id=(rank ^ 1,), device_id_type=pl.DeviceIdType.MESH,
                    ))
                    copies[-1].start()
            for offset in range(7, 1, -1) if pair_split_transport else ():
                # The sibling's halves of the same slots.
                forwarded = half_slot(receive_slot(lane ^ offset), 1 - lane % 2)
                tpu.make_async_copy(forwarded, forwarded, output_receive_semaphores.at[7]).wait()
            for source_lane in range(7):
                block = receive_slot(source_lane)[...].reshape(owner_tokens, 1024)
                # The group's rows in both halves (whole tiles) for the caller's
                # group pick: reading the first half directly gave group 1 wrong rows.
                if owner_tokens % 2:
                    # Odd row blocks join in FP32.
                    rows = jnp.concatenate((block.astype(jnp.float32),) * (2 * split), axis=0).astype(jnp.bfloat16)
                else:
                    rows = jnp.concatenate((block,) * (2 * split), axis=0)
                output_ref[:, pl.ds(source_lane * 1024, 1024)] = rows
            # The send slots are not written again in this layer: their sends are waited for after the stores.
            for copy in copies:
                copy.wait_send()
        else:
            send = output_vmem.at[pl.ds(0, owners)]
            receive = output_vmem.at[pl.ds(owners, 8)]
            for target_pair in range(owners):
                row_start = target_pair * tokens_per_pair
                send[target_pair] = local_output[
                    row_start : row_start + tokens_per_pair
                ].reshape(
                    payload_rows, 128
                )
            receive[lane] = send[pair]
            copies = []
            for offset in range(7, 0, -1):
                target_lane = lane ^ offset
                target_pair = target_lane // (8 // owners)
                copy = tpu.make_async_remote_copy(
                    send.at[target_pair],
                    receive.at[lane],
                    output_send_semaphores.at[offset - 1],
                    output_receive_semaphores.at[offset - 1],
                    device_id=(rank ^ offset,),
                    device_id_type=pl.DeviceIdType.MESH,
                )
                copy.start()
                copies.append(copy)
            for copy in copies:
                copy.wait()

            for source_lane in range(7):
                block = receive[source_lane].reshape(
                    tokens_per_pair, 1024
                )
                output_ref[:, pl.ds(source_lane * 1024, 1024)] = block
    else:
        output_vmem[:, pl.ds((rank % 8) * 1024, 1024)] = local_output
        _gather_output_shards(
            output_vmem,
            output_send_semaphores,
            output_receive_semaphores,
            reduction_phase[0] % 2,
        )
        output_ref[...] = output_vmem[
            :batch_size, :hidden_size
        ].astype(hidden_ref.dtype)
    _phase_end(t8)
    reduction_phase[0] += 1


# Weight streaming. Every large head-sharded attention weight is copied
# through a ChunkedWeightStream; KernelConfig.weight_streams (JSON {name: [chunks,
# depth]}) splits one into chunks through a ring of ``depth`` slots. The
# default, one chunk, is exactly the whole-weight copy and product.
STREAMED_WEIGHTS = {
    # name: (axis, semaphore base in the stream semaphores when chunked)
    "k_projection": ("columns", 0),
    "k_o": ("rows", 4),
    "m_qb": ("columns", 0),
    "m_kb": ("columns", 4),
    "m_gate": ("columns", 8),
    "m_o": ("rows", 12),
    "m_qa": ("columns", 16),
    "shared_gu": ("columns", 20),
}
WEIGHT_STREAMS = {
    name: tuple(value)
    for name, value in _config().weight_streams
}
if set(WEIGHT_STREAMS) - set(STREAMED_WEIGHTS):
    raise ValueError(f"KernelConfig.weight_streams names unknown weights {sorted(set(WEIGHT_STREAMS) - set(STREAMED_WEIGHTS))}")


# Rings deeper than four slots (attention DP's small batches) signal from
# here, past every weight's own four: a KDA and an MLA layer's streams never
# overlap in time.
DEEP_STREAM_BASE = 24

# KDA input-projection ring slots in pool region B (KernelConfig.kda_input_region_b_shapes).
KDA_REGION_B_SLOTS = 5
# Attention DP2 verifies (with KernelConfig.kda_input_region_b_shapes) whose KDA layers' region-B ring positions load
# from the previous layer's MoE tail, once its latent-up projection has read region B, under the output transport
# instead of beside the layer's pre-attention mix, row gather and state prime. Layer 0 and layer 1 (after the dense
# layer 0's MLP) still issue their own.
KDA_REGION_B_IN_TAIL_SHAPES = ((8, 4), (16, 4), (24, 4), (32, 4))


def _stream_base(name, depth):
    return STREAMED_WEIGHTS[name][1] if depth <= 4 else DEEP_STREAM_BASE


def _stream_semaphore_count(streams) -> int:
    """Stream semaphores for a configuration (each weight owns 4 from its
    base). A minimum of 8 keeps the scalar schedule stable."""
    return max(
        [8]
        + [
            _stream_base(name, depth) + depth
            for name, (chunks, depth) in streams.items()
            if chunks > 1
        ]
    )

# B32/B64 paged DCP needs these chunks to leave room for communication scratch.
# These do not alter arithmetic or the resident weight representation.
DCP_B32_WEIGHT_STREAMS = {
    "m_qa": (12, 4),
    "k_projection": (13, 4),
    "shared_gu": (3, 3),
    "m_gate": (3, 2),
}
# Plain decode's input-projection rings fill the arena that layer 0's dense
# slabs size.
DCP_B32_DECODE_RINGS = {"m_qa": (12, 7), "k_projection": (13, 7)}


# Attention data parallelism: with DP groups of 32 / dp ranks, every rank holds
# the logical TP32 shards t, t + 32 / dp, ... (t = rank % (32 / dp)) of each
# head-sharded attention weight, concatenated along the axis it streams on
# ("concat", per-layer axis) or stacked on a new leading axis ("stack").
# Replicated weights (k_gate, m_qa, m_ka, norms) are unchanged.
ATTENTION_DP_WEIGHTS = {
    "k_projection": ("concat", 1),
    "k_o": ("concat", 0),
    "k_fb": ("concat", 1),
    "k_conv": ("stack", None),
    "k_a_log": ("stack", None),
    "k_dt": ("stack", None),
    "m_qb": ("concat", 1),
    "m_kb": ("concat", 1),
    "m_gate": ("concat", 1),
    "m_o": ("concat", 0),
}
# Stream defaults per attention-DP degree: shard-sized chunks through one slot,
# output projections as rank-pair halves (own halves first) through two slots.
DP_WEIGHT_STREAMS = {
    2: {
        # Whole shards through one slot; half-shard chunks through two slots
        # would need a wider slot.
        "k_projection": (2, 1),
        "k_o": (4, 2),
        # Shard chunks through one slot keep MLA's region-B share (q/kv-up
        # and gate) under the MoE shared-expert weights it alternates with.
        "m_qb": (2, 1),
        "m_kb": (2, 1),
        "m_gate": (2, 1),
        "m_o": (4, 2),
    },
    4: {
        # A TP8 KDA input projection is 91 MiB. Keep only one TP32
        # head-shard (22.75 MiB) resident and refill after each shard.
        "k_projection": (4, 1),
        "k_o": (8, 2),
        "m_qb": (4, 1),
        "m_kb": (4, 1),
        "m_gate": (4, 1),
        "m_o": (8, 2),
    },
}


# Plain attention DP2 B96 (48 group rows): KDA input ring depth. With the output
# ring's three slots over the input ring (kda_output_over_input_ring_shapes), 8
# slots load 11 of a layer's first held shard's 13 chunks during the previous
# layer's MoE tail. 9 exceeds VMEM by 0.4 MiB. The indexer's and attention's
# buffers grow with the block table's width, so above KDA_RING_DP2_B96_MAX_PAGES
# local pages a row 8 slots no longer fit and the ring keeps one fewer.
KDA_RING_DEPTH_DP2_B96 = 8
KDA_RING_DP2_B96_MAX_PAGES = 88
# Attention DP2 verifies at these shapes (requests, rows per sequence): KDA input ring depth. With
# KernelConfig.kda_input_region_b_shapes' five slots the ring then holds all 13 of the first held shard's chunks at
# B16x4, loaded under the previous layer's MoE tail rather than refilled inside the layer (+0.19 MiB arena).
KDA_RING_DEPTHS_DP2_VERIFY = {(16, 4): 8}


def _dp_dcp_weight_streams(dp: int, group_rows: int, sequence_rows: int, pages: int) -> dict[str, tuple[int, int]]:
    """Attention DP under DCP: the KDA input projection (13 chunks per held
    shard) and MLA q-down (12) stream so the DCP pages and packets fit, while
    key-value-up stays resident. Ring depths shrink as the group rows grow
    (and at plain DP2 B96 with the block table's ``pages`` a row); with one
    group row (DP2 B2) MLA query-up and gate are also copied whole."""
    if dp != 2:
        depths = {8: (13, 12), 16: (7, 7)}.get(group_rows, (6, 4))
    elif group_rows <= 8:
        depths = (13, 12)
    else:
        depths = {16: (10, 9), 24: (7, 7), 32: (7, 7)}.get(group_rows, (4, 4))
        if sequence_rows == 1 and group_rows == 48:
            depth = KDA_RING_DEPTH_DP2_B96 if pages <= KDA_RING_DP2_B96_MAX_PAGES else KDA_RING_DEPTH_DP2_B96 - 1
            depths = (depth, depths[1])
        elif (2 * group_rows // sequence_rows, sequence_rows) in KDA_RING_DEPTHS_DP2_VERIFY:
            depths = (KDA_RING_DEPTHS_DP2_VERIFY[2 * group_rows // sequence_rows, sequence_rows], depths[1])
    streams = {"k_projection": (13 * dp, depths[0]), "m_qa": (12, depths[1]), "m_kb": (dp, dp)}
    if dp == 2 and group_rows == 1:
        streams.update(m_qb=(dp, dp), m_gate=(dp, dp))
    return streams


def _attention_projection_streams(dp: int, schedule: str) -> dict[str, tuple[int, int]]:
    """Static stream overrides for the opt-in attention-DP projection schedule.

    ``mla_up_double`` double-buffers MLA query-up and KV-up without changing
    the projection dot shapes; the gate projection stays single-buffered.
    """
    choices = ("default", "mla_up_double")
    if schedule not in choices:
        raise ValueError(f"attention_projection_schedule must be one of {choices}")
    if schedule == "default":
        return {}
    if dp not in (2, 4):
        raise ValueError("Projection schedule experiments require attention DP2/DP4")
    return {name: (dp, 2) for name in ("m_qb", "m_kb")}


def _chunk_sizes(extent: int, chunks: int, unit: int) -> tuple[int, ...]:
    """Split ``extent`` into ``chunks`` whole ``unit`` blocks, larger first."""
    blocks, remainder = divmod(extent // unit, chunks)
    if extent % unit or not 1 <= chunks <= extent // unit:
        raise ValueError(f"Cannot split {extent} into {chunks} chunks of whole {unit}-blocks")
    return tuple(unit * (blocks + (index < remainder)) for index in range(chunks))


class ChunkedWeightStream:
    """A weight copied from HBM in chunks, through a ring of VMEM slots.

    ``source`` [K, N] is split along ``axis`` ("columns": output columns;
    "rows": the contraction) into ``sizes``. Position i of the stream holds
    chunk ``order(i)`` (default i; may be a traced value when all chunks have
    one size), in slot i % depth, signalling semaphore ``base + i % depth``.
    With ``depth`` equal to the chunk count the slots are the chunks' own
    parts of ``full`` (the weight's whole VMEM view); a smaller depth reuses
    slots inside ``full``'s pool range (``pool`` from byte ``offset``).
    ``overflow`` (byte offset, slot count) appends ring slots outside that
    range, in pool memory another weight holds until a later phase: they
    deepen the ring, and their first positions wait for ``start_overflow``.

    ``start`` issues the first ``depth`` positions. Consumers ``wait`` for a
    position, read ``view``, then ``release`` it, which issues the position
    ``depth`` ahead into the freed slot; ``dot`` does this for column streams.
    A ``successor`` stream whose slots lie over this ring's starts when the
    last position is released.
    Chunked products are not bit-identical to the whole-weight product (the
    compiler's MXU accumulation split depends on the shape).
    """

    def __init__(self, source, full, semaphores, *, axis, sizes, depth, base=0,
                 pool=None, offset=None, order=None, overflow=None):
        if axis not in ("columns", "rows"):
            raise ValueError("Stream axis must be 'columns' or 'rows'")
        overflow_offset, self.overflow = overflow or (None, 0)
        self.axis, self.sizes, self.chunks = axis, tuple(sizes), len(sizes)
        self.depth = depth + self.overflow
        extent = source.shape[1 if axis == "columns" else 0]
        if sum(self.sizes) != extent:
            raise ValueError("Chunk sizes must cover the streamed axis")
        if not 1 <= self.depth <= self.chunks or base + self.depth > semaphores.shape[0]:
            raise ValueError("Stream depth must fit the chunks and the semaphores")
        if self.overflow and not depth < self.depth < self.chunks:
            raise ValueError("Overflow slots must deepen a ring")
        if order is not None and len(set(self.sizes)) != 1:
            raise ValueError("A reordered stream needs equal chunk sizes")
        self.source, self.full, self.semaphores, self.base, self.order = (
            source, full, semaphores, base, order,
        )
        self.slots = None
        self.successor: ChunkedWeightStream | None = None
        self.pool, self.slot_offsets, self.slot_bytes = pool, (), 0
        if depth < self.chunks:
            if pool is None:
                raise ValueError("A ring stream needs its weight's pool range")
            size = max(self.sizes)
            shape = (full.shape[0], size) if axis == "columns" else (size, full.shape[1])
            slot_bytes = pool_alias.storage_size(shape, full.dtype)
            if depth * slot_bytes > pool_alias.storage_size(full.shape, full.dtype):
                raise ValueError("Ring slots exceed the weight's pool range")
            self.slot_bytes = slot_bytes
            self.slot_offsets = (
                *(offset + slot * slot_bytes for slot in range(depth)),
                *(overflow_offset + slot * slot_bytes for slot in range(self.overflow)),
            )
            self.slots = tuple(
                pool_alias.view(
                    pool.at[pl.ds(start // 128, slot_bytes // 128), :],
                    shape,
                    full.dtype,
                )
                for start in self.slot_offsets
            )

    def _chunk(self, position):
        return position if self.order is None else self.order(position)

    def _extent(self, position):
        chunk = self._chunk(position)
        if self.order is None:
            return sum(self.sizes[:chunk]), self.sizes[chunk]
        return chunk * self.sizes[0], self.sizes[0]

    def _part(self, ref, start, size):
        if self.axis == "columns":
            return ref.at[:, pl.ds(start, size)]
        return ref.at[pl.ds(start, size)]

    def view(self, position):
        start, size = self._extent(position)
        if self.chunks == 1:
            return self.full
        if self.slots is None:
            return self._part(self.full, start, size)
        return self._part(self.slots[position % self.depth], 0, size)

    def _copy(self, position):
        start, size = self._extent(position)
        source = self.source if self.chunks == 1 else self._part(self.source, start, size)
        return tpu.make_async_copy(
            source, self.view(position), self.semaphores.at[self.base + position % self.depth]
        )

    def start(self):
        for position in range(self.depth - self.overflow):
            self._copy(position).start()

    def start_overflow(self):
        for position in range(self.depth - self.overflow, self.depth):
            self._copy(position).start()

    def wait(self, position):
        self._copy(position).wait()

    def wait_all(self):
        if self.slots is not None:
            raise ValueError("Only a stream with a slot per chunk can wait for all chunks")
        for position in range(self.chunks):
            self.wait(position)

    def release(self, position, guard):
        """Refill the slot freed by ``position``. ``guard`` is a runtime-true
        condition that keeps the refill in its own region, after the loads of
        the chunk it overwrites."""
        if position + self.depth < self.chunks:
            @pl.when(guard)
            def refill():
                self._copy(position + self.depth).start()
        elif position == self.chunks - 1 and self.successor is not None:
            pl.when(guard)(self.successor.start)

    def dot_position(self, x, position, guard):
        """``x`` times one column chunk (FP32): wait, multiply, release."""
        if self.axis != "columns":
            raise ValueError("dot_position is for column streams")
        self.wait(position)
        result = _dot(x, self.view(position)[...])
        self.release(position, guard)
        return result

    def dot(self, x, guard):
        """``x @ source`` in FP32 for a column stream."""
        if self.axis != "columns":
            raise ValueError("dot is for column streams")
        if self.slots is None:
            # A DMA wait is a scheduling boundary: with a slot per chunk,
            # resolve every transfer before the products so they overlap.
            self.wait_all()
        parts = []
        for position in range(self.chunks):
            if self.slots is not None:
                self.wait(position)
            parts.append(_dot(x, self.view(position)[...]))
            self.release(position, guard)
        return parts[0] if self.chunks == 1 else jnp.concatenate(parts, axis=1)


class _ConditionalCopy:
    """A DMA started and waited only where ``condition`` holds."""

    def __init__(self, copy, condition):
        self.copy, self.condition = copy, condition

    def start(self):
        pl.when(self.condition)(self.copy.start)

    def wait(self):
        pl.when(self.condition)(self.copy.wait)


class _EitherCopy:
    """``second``'s copy where ``use_second`` holds, else ``first``'s, waited as ``first``: both must
    move the same number of bytes into the same destination on the same semaphore."""

    def __init__(self, first, second, use_second):
        self.first, self.second, self.use_second = first, second, use_second

    def start(self):
        pl.when(self.use_second)(self.second.start)
        pl.when(jnp.logical_not(self.use_second))(self.first.start)

    def wait(self):
        self.first.wait()


class KdaStateStream:
    """KDA state streamed through three (deep_ring: four; rolled with deferred writes: more) rolling or four private VMEM buffers.

    Normally buffer c % buffers is reused only after its write has landed. B32's
    unrolled path uses four buffers: prime chunks 0/1 before projection,
    then start chunks 2/3 at recurrence entry. Final writes drain on exit.
    With slots, read each sequence's initial state directly from the bank;
    subsequent verifier rows are produced by the recurrence before use.
    ``deep_ring``: every buffer rolls, chunk c + buffers - 1 read ahead (four
    rolling buffers: three chunks ahead, not two).
    ``null_period`` (verifies with slots): a chunk whose sequences all start
    from a null slot (slot % null_period == 0: padding requests) moves no state
    and ``chunk_live`` is False for it; the commit skips null slots, so nothing
    reads its post-states.
    ``deferred_writes`` (period, count), rolled streams only: in every period of
    chunks but the last, the last count chunks' writes wait for
    start_deferred_writes. Chunk c's write is waited at chunk c + buffers - 2's
    release, so count is at most buffers - 2.
    ``carried`` (verifies with slots): ``(sources, post_states_hbm)``; a sequence whose
    ``sources`` entry is a row (not -1) reads its input recurrent state from that row of the
    previous verify's post-states instead of its slot (see ``stack``'s ``carried_sources``).
    ``post_sources`` (with slots; SMEM, one entry a stream row): a sequence whose
    first row's entry ``r >= 0`` reads its initial recurrent state from row ``r`` of
    ``state_output_hbm``, not from its slot. ``r`` must lie in the sequence's own
    chunk, so its read lands before the chunk's writes start. ``post_history``: such a
    sequence reads its initial history from row ``r`` of ``history_output_hbm`` too.
    """

    def __init__(self, history_hbm, state_hbm, history_output_hbm, state_output_hbm,
                 history_buffers, state_buffers, read_semaphores, write_semaphores, *, chunk, chunks, slots=None, sequence_rows=1,
                 inplace_period=None, deep_ring=False, null_period=None, deferred_writes=None, carried=None,
                 post_sources=None, post_history=False):
        self.history_hbm, self.state_hbm = history_hbm, state_hbm
        self.history_output_hbm, self.state_output_hbm = history_output_hbm, state_output_hbm
        self.history_buffers, self.state_buffers = history_buffers, state_buffers
        self.read_semaphores, self.write_semaphores = read_semaphores, write_semaphores
        self.chunk, self.chunks = chunk, chunks
        self.slots = slots
        self.post_sources = post_sources
        assert post_sources is None or (slots is not None and inplace_period is None)
        self.post_history = post_history
        self.sequence_rows = sequence_rows
        # In place: each row's post-states go to its own slot of the input
        # banks; null-slot rows (slot % inplace_period == 0) are not written.
        self.inplace_period = inplace_period
        assert inplace_period is None or (slots is not None and sequence_rows == 1)
        self.null_period = null_period
        assert null_period is None or (slots is not None and sequence_rows > 1 and inplace_period is None)
        self.carried = carried
        assert carried is None or (slots is not None and sequence_rows > 1 and inplace_period is None)
        assert carried is None or post_sources is None
        self.pending_writes = []
        self.buffer_count = history_buffers.shape[0]
        self.deferred_writes = deferred_writes
        if deferred_writes is not None and (
                chunks % deferred_writes[0] or not 0 < deferred_writes[1] <= min(deferred_writes[0], self.buffer_count - 2)):
            raise ValueError("Deferred writes need whole periods and must start before their buffers drain")
        assert not (deep_ring and deferred_writes is not None), "deferred writes assume the two-ahead ring"
        self.four_buffers = self.buffer_count == 4 and not deep_ring and deferred_writes is None
        assert not self.four_buffers or (self.chunks == 4 and self.chunk == 8 and not KDA_STAGED)
        # Rolling buffers: chunk c + lookahead is read once chunk c - 1's write has left its buffer.
        self.lookahead = self.buffer_count - 1 if deep_ring else 2
        # Buffers in the rolled ring: lookahead + 1, every buffer with deferred writes (as their period needs).
        self.ring = self.buffer_count if deferred_writes is not None else self.lookahead + 1

    def chunk_live(self, index):
        """Whether chunk ``index`` holds a sequence of a request (traced), or None without ``null_period``."""
        if self.null_period is None:
            return None
        return functools.reduce(jnp.logical_or, [
            self.slots[index * self.chunk + row] % self.null_period != 0
            for row in range(0, self.chunk, self.sequence_rows)])

    def _if_live(self, index, copies):
        if self.null_period is None:
            return copies
        live = self.chunk_live(index)
        return tuple(_ConditionalCopy(copy, live) for copy in copies)

    def _row_read(self, index, row, kind, source, buffer, slot):
        """Chunk ``index``'s sequence row ``row``: the copy of its input state of ``kind`` into ``buffer``'s
        ``slot``."""
        copy = tpu.make_async_copy(source.at[pl.ds(self.slots[index * self.chunk + row], 1)],
                                   buffer.at[slot, pl.ds(row, 1)],
                                   self.read_semaphores.at[slot, kind])
        if self.carried is None or kind == 0:
            return copy
        sources, post_states = self.carried
        at = index * self.chunk + row
        carried = tpu.make_async_copy(post_states.at[pl.ds(jnp.maximum(sources[at], 0), 1)],
                                      buffer.at[slot, pl.ds(row, 1)], self.read_semaphores.at[slot, kind])
        return _EitherCopy(copy, carried, sources[at] >= 0)

    def _reads(self, index):
        rows, slot = pl.ds(index * self.chunk, self.chunk), index % self.buffer_count
        if self.slots is not None:
            return self._if_live(index, tuple(
                copy
                for kind, (source, buffer) in enumerate((
                    (self.history_hbm, self.history_buffers),
                    (self.state_hbm, self.state_buffers),
                ))
                for row in range(0, self.chunk, self.sequence_rows)
                for copy in ((self._row_read(index, row, kind, source, buffer, slot),) if self.carried is not None
                             else self._slot_reads(kind, source, buffer.at[slot, pl.ds(row, 1)],
                                                   self.read_semaphores.at[slot, kind], index * self.chunk + row))
            ))
        return (
            tpu.make_async_copy(self.history_hbm.at[rows], self.history_buffers.at[slot],
                                self.read_semaphores.at[slot, 0]),
            tpu.make_async_copy(self.state_hbm.at[rows], self.state_buffers.at[slot],
                                self.read_semaphores.at[slot, 1]),
        )

    def _slot_reads(self, kind, source, destination, semaphore, row):
        """The copies of stream row ``row``'s input ``kind`` (0 history, 1 recurrent state) into ``destination``."""
        read = tpu.make_async_copy(source.at[pl.ds(self.slots[row], 1)], destination, semaphore)
        if self.post_sources is None or (kind == 0 and not self.post_history):
            return (read,)
        post_row = self.post_sources[row]
        posts = self.history_output_hbm if kind == 0 else self.state_output_hbm
        posted = tpu.make_async_copy(posts.at[pl.ds(jnp.maximum(post_row, 0), 1)], destination, semaphore)
        return _ConditionalCopy(read, post_row < 0), _ConditionalCopy(posted, post_row >= 0)

    def _writes(self, index):
        rows, slot = pl.ds(index * self.chunk, self.chunk), index % self.buffer_count
        if self.inplace_period is not None:
            copies = []
            for row in range(self.chunk):
                target = self.slots[index * self.chunk + row]
                for kind, (buffer, destination) in enumerate((
                    (self.history_buffers, self.history_hbm),
                    (self.state_buffers, self.state_hbm),
                )):
                    copies.append(_ConditionalCopy(
                        tpu.make_async_copy(buffer.at[slot, pl.ds(row, 1)],
                                            destination.at[pl.ds(target, 1)],
                                            self.write_semaphores.at[slot, kind]),
                        target % self.inplace_period != 0))
            return tuple(copies)
        return self._if_live(index, (
            tpu.make_async_copy(self.history_buffers.at[slot], self.history_output_hbm.at[rows],
                                self.write_semaphores.at[slot, 0]),
            tpu.make_async_copy(self.state_buffers.at[slot], self.state_output_hbm.at[rows],
                                self.write_semaphores.at[slot, 1]),
        ))

    def prime(self, count=None):
        """Start the first ``count`` chunks' reads (default: the lookahead); releases refill from there."""
        count = self.lookahead if count is None else count
        assert count <= self.buffer_count
        self.primed = min(count, self.chunks)
        for index in range(self.primed):
            for copy in self._reads(index):
                copy.start()

    def acquire(self, index):
        if self.four_buffers and index == 0:
            for tail in range(2, self.chunks):
                for copy in self._reads(tail):
                    copy.start()
        for copy in self._reads(index):
            copy.wait()
        slot = index % self.buffer_count
        return self.history_buffers.at[slot], self.state_buffers.at[slot]

    def release(self, index):
        for copy in self._writes(index):
            copy.start()
        self.pending_writes.append(index)
        if self.four_buffers:
            return
        ahead, ring = index + self.lookahead, self.lookahead + 1
        if self.primed <= ahead < self.chunks:
            if ahead >= ring:
                # Buffer ahead % ring last held chunk ahead - ring.
                for copy in self._writes(ahead - ring):
                    copy.wait()
                self.pending_writes.remove(ahead - ring)
            for copy in self._reads(ahead):
                copy.start()

    def finish(self):
        for index in list(self.pending_writes):
            for copy in self._writes(index):
                copy.wait()
        self.pending_writes.clear()

    # Traced-index variants for a rolled chunk loop of a ring of self.ring buffers
    # (lookahead + 1; with deferred writes every buffer): chunk c's writes are drained when chunk c + ring is read into
    # its buffer, the last ring in finish_rolled.
    def acquire_rolled(self, index):
        for copy in self._reads(index):
            copy.wait()
        slot = index % self.ring
        return self.history_buffers.at[slot], self.state_buffers.at[slot]

    def _start_writes(self, index):
        for copy in self._writes(index):
            copy.start()

    def release_rolled(self, index):
        if self.deferred_writes is None:
            self._start_writes(index)
        else:
            period, count = self.deferred_writes
            deferred = (index % period >= period - count) & (index < self.chunks - period)
            pl.when(jnp.logical_not(deferred))(functools.partial(self._start_writes, index))
        ahead, ring = index + self.lookahead, self.ring
        # ahead >= lookahead always: a deeper prime alone needs the lower bound.
        refill_condition = ahead < self.chunks
        if self.primed > self.lookahead:
            refill_condition &= ahead >= self.primed

        @pl.when(refill_condition)
        def refill():
            @pl.when(ahead >= ring)
            def drain():
                for copy in self._writes(ahead - ring):
                    copy.wait()

            for copy in self._reads(ahead):
                copy.start()

    def start_deferred_writes(self, first_chunk):
        """Start the deferred writes of the period before ``first_chunk`` (traced, a period boundary > 0)."""
        count = self.deferred_writes[1]
        for offset in range(count):
            self._start_writes(first_chunk - count + offset)

    def finish_rolled(self):
        for index in range(max(0, self.chunks - self.ring), self.chunks):
            for copy in self._writes(index):
                copy.wait()


class KdaStateStreamSlice:
    """One head shard's rows in a shared, flattened KDA state stream.

    The caller primes the parent once and drains it after all head shards. Local
    KDA calls use shard-local chunk indices and finish calls, while the
    parent keeps its lookahead and buffer ownership across shard boundaries.
    """

    def __init__(self, parent, *, first_chunk: int, chunks: int):
        if isinstance(first_chunk, int) and (
                first_chunk < 0 or chunks < 1 or first_chunk + chunks > parent.chunks):
            raise ValueError("A state-stream slice must fit within its parent")
        self.parent = parent
        self.first_chunk, self.chunks = first_chunk, chunks
        self.chunk, self.slots, self.null_period = parent.chunk, parent.slots, parent.null_period

    def chunk_live(self, index):
        return self.parent.chunk_live(self.first_chunk + index)

    def acquire(self, index):
        with _phase("t1_kda_state_read_wait"):
            return self.parent.acquire(self.first_chunk + index)

    def release(self, index):
        self.parent.release(self.first_chunk + index)

    def acquire_rolled(self, index):
        with _phase("t1_kda_state_read_wait"):
            return self.parent.acquire_rolled(self.first_chunk + index)

    def release_rolled(self, index):
        self.parent.release_rolled(self.first_chunk + index)

    def finish(self):
        # The next shard can already have reads in flight in these buffers.
        # Only the owner of the flattened stream can drain its final writes.
        pass

    def finish_rolled(self):
        pass


def _shard_dot(stream, x, shard, guard):
    """``x`` times one held shard's columns of a column stream (FP32): the
    shard's chunks in order, concatenated."""
    per_shard = stream.chunks // stream.shards
    parts = [
        stream.dot_position(x, shard * per_shard + index, guard)
        for index in range(per_shard)
    ]
    return parts[0] if per_shard == 1 else jnp.concatenate(parts, axis=1)


def _traced_dot_position(stream, x_ref, position, guard, out_ref):
    """``dot_position`` at a traced ``position`` of a ring column stream with
    equal chunks: wait, multiply ``x_ref`` by the chunk into ``out_ref``
    (BF16), refill the slot ``depth`` positions ahead."""
    if stream.slots is None or len(set(stream.sizes)) != 1:
        raise ValueError("A traced stream position needs a ring of equal chunks")
    size = stream.sizes[0]
    slot = position % stream.depth

    def copy(at, destination, semaphore):
        source = stream.source.at[:, pl.ds(pl.multiple_of(stream._chunk(at) * size, 128), size)]
        return tpu.make_async_copy(source, destination, semaphore)

    for index, destination in enumerate(stream.slots):
        @pl.when(slot == index)
        def consume(destination=destination, semaphore=stream.semaphores.at[stream.base + index], index=index):
            copy(position, destination, semaphore).wait()
            out_ref[...] = _dot(x_ref[...], destination[...]).astype(jnp.bfloat16)

            @pl.when(guard & (position + stream.depth < stream.chunks))
            def refill():
                copy(position + stream.depth, destination, semaphore).start()

            if stream.successor is not None and index == (stream.chunks - 1) % stream.depth:
                pl.when(guard & (position == stream.chunks - 1))(stream.successor.start)


def _kda_gate_chunks(chunk_columns):
    """The 128-column-multiple chunks of a held shard's KDA input projection that hold its output gate (columns
    1152:1536, after the queries, keys and values)."""
    if 384 % chunk_columns:
        raise ValueError(f"{chunk_columns}-column chunks split the KDA output gate's columns")
    return range(3 * 384 // chunk_columns, 4 * 384 // chunk_columns)


def _leading_groups(count, depth, size):
    """Stream positions ``range(count)`` of a ``depth``-slot ring as consecutive groups of at most ``size``, also cut
    where a later position needs a slot back (``count - depth``), so its refill starts a group before its wait."""
    cuts = sorted({0, count, *range(size, count, size), *([count - depth] if count > depth else [])})
    groups = tuple(range(start, stop) for start, stop in zip(cuts, cuts[1:]))
    group_of = {position: index for index, group in enumerate(groups) for position in group}
    if any(group_of[position - depth] >= group_of[position] for position in range(depth, count)):
        raise ValueError(f"{count} positions through {depth} slots cannot be waited a group at a time")
    return groups


def _gate_last_order(per_shard, chunk_columns):
    """``ChunkedWeightStream`` order of the held shards' KDA input projections (KDA_GATE_LAST_SHAPES): each shard's
    ``per_shard`` chunks in order, but its output gate's (``_kda_gate_chunks``) last."""
    gate = _kda_gate_chunks(chunk_columns)
    leading = per_shard - len(gate)

    def order(position):
        shard, local = position // per_shard, position % per_shard
        if isinstance(position, int):
            chunk = (local if local < gate.start else local + len(gate) if local < leading
                     else local - leading + gate.start)
        else:
            chunk = jnp.where(local < gate.start, local,
                              jnp.where(local < leading, local + len(gate), local - leading + gate.start))
        return shard * per_shard + chunk

    return order


def _traced_slot(stream, position):
    """Position ``position``'s (traced) ring slot of a column stream of 128-column BF16 chunks and its semaphore:
    the slot is a row range of one view of the stream's pool at a computed offset, so the caller needs no branch
    per slot."""
    if (stream.slots is None or set(stream.sizes) != {128}
            or stream.full.dtype != jnp.bfloat16 or stream.successor is not None):
        raise ValueError("A traced ring slot needs a ring of 128-column BF16 chunks and no successor")
    slot = position % stream.depth
    base_depth = stream.depth - stream.overflow
    offsets, stride = stream.slot_offsets, stream.slot_bytes
    if any(offset % 4096 for offset in offsets):
        raise ValueError("A traced ring slot needs slots on whole (16, 128) BF16 tiles")
    start = offsets[0] + slot * stride
    if stream.overflow:
        start = jnp.where(slot < base_depth, start, offsets[base_depth] + (slot - base_depth) * stride)
    # A BF16 row of the pool view is 256 bytes; slots start on whole (16, 128) tiles.
    pool_rows = pool_alias.view(stream.pool, (stream.pool.shape[0] // 2, 128), jnp.bfloat16)
    view = pool_rows.at[pl.ds(pl.multiple_of(start // 256, 16), stream.full.shape[0])]
    return view, stream.semaphores.at[stream.base + slot]


def _traced_slot_copy(stream, position):
    """The copy of position ``position``'s chunk into its ring slot (``_traced_slot``)."""
    destination, semaphore = _traced_slot(stream, position)
    chunk = stream._chunk(position)
    source = stream.source.at[:, pl.ds(pl.multiple_of(chunk * 128, 128), 128)]
    return tpu.make_async_copy(source, destination, semaphore)


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True, slots=True)
class KimiDeltaAttentionWeights:
    """KDA parameters and their persistent projection-copy resources."""

    gate_projection: TensorLike  # [hidden_size, 128]
    gate_projection_vmem: Any  # [hidden_size, 128]
    input_projection: TensorLike  # [hidden_size, 1664]
    input_projection_vmem: Any  # [hidden_size, 1664]
    feature_gate_projection: TensorLike  # [128, 384]
    feature_gate_projection_vmem: Any  # [128, 384]
    # [384, hidden_size], or [768, hidden_size / 2] after paired-rank repartitioning.
    output_projection: TensorLike
    output_projection_vmem: Any  # [384, hidden_size] or [768, hidden_size / 2]
    convolution_filter: TensorLike  # [4, 3, 3, 128]
    exp_log_decay_rate: TensorLike  # [3, 1]
    time_step_bias: TensorLike  # [3, 128]
    output_normalization: TensorLike  # [128] or [8, 128]
    projection_copy_semaphores: Any  # [4]

    def make_projection_copies(self) -> SimpleNamespace:
        """Create the asynchronous projection-weight copies."""
        return SimpleNamespace(
            gate=tpu.make_async_copy(
                self.gate_projection,
                self.gate_projection_vmem,
                self.projection_copy_semaphores.at[0],
            ),
            feature_gate=tpu.make_async_copy(
                self.feature_gate_projection,
                self.feature_gate_projection_vmem,
                self.projection_copy_semaphores.at[1],
            ),
            input=tpu.make_async_copy(
                self.input_projection,
                self.input_projection_vmem,
                self.projection_copy_semaphores.at[2],
            ),
            output=tpu.make_async_copy(
                self.output_projection,
                self.output_projection_vmem,
                self.projection_copy_semaphores.at[3],
            ),
        )


def _sublane_broadcasts(vectors):
    """``vector[:, None]`` broadcast to [n, n] for each finite FP32 [n] vector, on the MXU.

    The XLU's lane broadcasts (one per output vreg) otherwise bound the KDA verify recurrence.
    Each vector splits by truncation into three BF16 parts (8 + 8 + 8 significand bits) of one
    sign and disjoint bits, so every partial sum is exact in any accumulation order. The parts
    are transposed n // 3 vectors at a time, and a BF16 matmul with FP32 accumulation selects
    and sums one vector's parts into every lane of its output rows. Bit for bit except that a
    negative zero comes back positive and an element below about 2**-103 in magnitude loses
    the bits of its subnormal parts; an Inf or NaN reaches every broadcast of its group.
    """
    return [broadcast() for group in _sublane_broadcast_groups(vectors) for broadcast in group]


def _sublane_broadcast_groups(vectors):
    """``_sublane_broadcasts`` by transposed group of vectors: yields each group's broadcasts as functions,
    each running its matmul where it is called."""
    def truncated(x):  # x's top eight significand bits, exact in BF16
        bits = jax.lax.bitcast_convert_type(x, jnp.int32) & jnp.int32(-65536)
        return jax.lax.bitcast_convert_type(bits, jnp.float32)

    def broadcast(transposed, index):
        selector = ((rows >= 3 * index) & (rows < 3 * index + 3)).astype(jnp.bfloat16)
        return jax.lax.dot_general(
            transposed, selector, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32)

    width = vectors[0].shape[-1]
    rows = jax.lax.broadcasted_iota(jnp.int32, (width, width), 0)
    for first in range(0, len(vectors), width // 3):
        group = vectors[first : first + width // 3]
        parts = []
        for vector in group:
            high = truncated(vector)
            middle = truncated(vector - high)
            parts += [high, middle, vector - high - middle]
        parts += [jnp.zeros_like(parts[0])] * (width - len(parts))
        transposed = jnp.stack(parts).T.astype(jnp.bfloat16)
        yield [functools.partial(broadcast, transposed, index) for index in range(len(group))]


def _kda_row_chunk(batch_size: int, attention_dp: int = 1) -> int:
    """Rows per KDA recurrence chunk above B8 (smaller batches run whole; stack() overrides it for the DP2
    verifies: KDA_GATHERED_VERIFY_ROW_CHUNK, KDA_VERIFY256_ROW_CHUNK, KDA_VERIFY_ROW_CHUNK).
    TP32 B128 and above use four: eight-row chunks exceed the compiler's VMEM
    although _vmem_budget accepts them. Attention DP's B128 and B256 peak outside KDA
    (the state chunks are scoped, below the attention region) and fit eight: at B256 four-row
    chunks quadruple the chunk count and cost 36% more per row."""
    return 8 if batch_size < 128 or attention_dp > 1 and batch_size in (128, 192, 256) else 4


def kda(
    hidden_ref: TensorLike,  # [batch_size, hidden_size]
    output_ref: TensorLike,  # [batch_size, hidden_size]
    updated_convolution_history_ref: TensorLike,  # [batch_size, 3, 3, 4, 128]
    updated_recurrent_state_ref: TensorLike,  # [batch_size, 3, 128, 128]
    *,
    weights: KimiDeltaAttentionWeights,
    convolution_history_ref: TensorLike,  # [batch_size, 3, 3, 4, 128]
    recurrent_state_ref: TensorLike,  # [batch_size, 3, 128, 128]
    communication_workspace: AttentionCommunicationWorkspace,
    epsilon: float = 1e-5,
    decay_lower_bound: float = -5.0,
    synchronize_devices: bool = True,
    weights_are_prefetched: bool = False,
    token_scatter_output: bool = False,
    host_scatter: bool = False,
    bf16_host: bool = False,
    sequence_rows: int = 1,
    recurrence_by_head: bool = False,
    wait_for_state=None,
    on_state_updated=None,
    streams: dict | None = None,
    shard_index: int | None = None,
    attended_out=None,
    gate_features_vmem=None,
    state_stream=None,
    stage_projections: bool = False,
    rolled_chunk_rows: tuple[int, ...] = (),
    projected_rows=None,
    output_gate_rows=None,
    first_call: bool | None = None,
    after_output_weights=None,
    chunk_by_head: bool = False,
    after_recurrence_chunk=None,
    fused_chunk_work=None,
) -> None:
    """Execute one Kimi Delta Attention layer inside a Pallas program.

    ``state_stream`` (above eight rows; see KdaStateStream) supplies each
    recurrence chunk's state from HBM instead of whole-batch state refs.

    ``streams`` optionally maps "input" and "output" to ChunkedWeightStreams
    that own the copies of those projections.

    Attention DP runs one call per held TP32 shard (``shard_index``);
    ``attended_out`` ([batch, 384]) receives its gated features for the
    caller's output projection, and ``gate_features_vmem`` (at least
    [batch, 128] BF16) shares the gate features between shards.
    ``stage_projections`` stages a DP shard's projections above eight rows
    (rolled over a state stream's tiles). ``projected_rows`` ([batch, 1664]
    BF16) is the caller's input projection for the DP2 B2/B4 shard swap, which
    passes a traced ``shard_index`` and ``first_call``, or for a held shard the
    caller projected ahead. ``output_gate_rows()`` ([batch, 384] BF16), read after a rolled
    recurrence, replaces ``projected_rows``' output gate columns. ``chunk_by_head``: a rolled single-row chunk's
    recurrence by row and head (``recurrence_by_row_head``), a rolled
    sequence chunk's by head, its sequences side by side (``run_sequences_by_head_broadcasts``).
    ``after_recurrence_chunk(index)`` runs in a rolled recurrence's chunk loop
    after chunk ``index`` releases its state. ``fused_chunk_work`` (a rolled verify recurrence) adds work to
    chunk ``index``'s own region: ``count(index)`` items, one of the static ``counts``; each item's ``wait(index,
    item)`` runs before the recurrence and ``work(index, item)`` beside it.
    """
    streams = streams or {}
    first_shard = shard_index in (None, 0) if first_call is None else first_call
    traced_shard = shard_index is not None and not isinstance(shard_index, int)
    if (shard_index is None) != (attended_out is None):
        raise ValueError("Per-shard KDA calls must take attended_out")
    batch_size, hidden_size = hidden_ref.shape
    head_count, channels_per_head = 3, 128
    state_batch = (convolution_history_ref.shape[0]
                   if state_stream is not None and state_stream.slots is not None
                   else batch_size)
    state_shape = (
        state_batch,
        head_count,
        channels_per_head,
        channels_per_head,
    )
    history_shape = (state_batch, 3, 3, CONV_HEAD_ROWS, channels_per_head)
    if (
        output_ref.shape != hidden_ref.shape
        or weights.gate_projection.shape != (hidden_size, 128)
        or weights.input_projection.shape[0] != hidden_size
        or weights.input_projection.shape[1] % 1664
        or (shard_index is None and weights.input_projection.shape[1] != 1664)
        or weights.exp_log_decay_rate.shape != (3, 1)
        or convolution_history_ref.shape != history_shape
        or recurrent_state_ref.shape != state_shape
    ):
        raise ValueError(
            "Kimi Delta Attention inputs and state must match the input batch"
        )
    if batch_size % sequence_rows:
        raise ValueError("sequence_rows must divide the KDA batch")
    if synchronize_devices:
        collectives32.barrier()
        communication_workspace.reduction_phase[0] = 0

    # Large DP batches keep each shard's projections in VMEM and reload only
    # a recurrence tile, instead of keeping projected/decay vectors live across
    # every state-stream region. DP1 stages only with KernelConfig.kda_staged.
    traced_verify_stream = traced_shard and sequence_rows > 1 and state_stream is not None
    staged = (
        (stage_projections or (KDA_STAGED and shard_index is None))
        and batch_size > 8
        and (sequence_rows == 1 or (state_stream is not None and batch_size in rolled_chunk_rows))
    )
    projection_width = 1664 if shard_index is not None else weights.input_projection.shape[1]
    rolled = staged and state_stream is not None
    if after_recurrence_chunk is not None and not rolled:
        raise ValueError("after_recurrence_chunk needs a rolled recurrence")
    if fused_chunk_work is not None and not (rolled and sequence_rows > 1):
        raise ValueError("fused_chunk_work needs a rolled verify recurrence")
    if output_gate_rows is not None and not (rolled and projected_rows is not None):
        raise ValueError("output_gate_rows needs a rolled recurrence of projected rows")
    row_chunk = state_stream.chunk if state_stream is not None else _kda_row_chunk(batch_size)
    chunk_count = batch_size // row_chunk

    def run(reduction_vmem, attended_vmem=None, projected_vmem=None, gate_vmem=None,
            output_gate_vmem=None):
        kda_scope = [_phase_start("q3_kda_projections")]
        weight_copies = weights.make_projection_copies()
        if not weights_are_prefetched:
            weight_copies.gate.start()
            weight_copies.feature_gate.start()
            for name in ("input", "output"):
                if name in streams:
                    streams[name].start()
                else:
                    getattr(weight_copies, name).start()

        attention_width = head_count * channels_per_head
        if first_shard:
            weight_copies.gate.wait()
        if first_shard or gate_features_vmem is None:
            gate_features = _dot(
                hidden_ref[...], weights.gate_projection_vmem[...]
            ).astype(jnp.bfloat16)
            if gate_features_vmem is not None:
                gate_features_vmem[:, :128] = gate_features
        else:
            gate_features = gate_features_vmem[:, :128]

        if first_shard:
            weight_copies.feature_gate.wait()
        feature_gate_vmem = weights.feature_gate_projection_vmem
        if shard_index is not None and (not traced_shard or traced_verify_stream):
            feature_gate_vmem = feature_gate_vmem.at[
                :, pl.ds(pl.multiple_of(shard_index * attention_width, 128), attention_width)
            ]
        if rolled and traced_shard and feature_gate_vmem.shape[1] > 2 * attention_width:
            raw_gate = _dot(gate_features, feature_gate_vmem[...])
            selected = raw_gate[:, :attention_width]
            for held in range(1, feature_gate_vmem.shape[1] // attention_width):
                selected = jnp.where(
                    shard_index == held,
                    raw_gate[:, held * attention_width : (held + 1) * attention_width],
                    selected,
                )
            gate_vmem[...] = selected.astype(jnp.bfloat16).reshape(chunk_count, row_chunk, -1)
        elif rolled:
            gate_vmem[...] = (
                _dot(gate_features, feature_gate_vmem[...])
                .astype(jnp.bfloat16)
                .reshape(chunk_count, row_chunk, -1)
            )
        elif staged:
            gate_vmem[...] = _dot(gate_features, feature_gate_vmem[...]).astype(jnp.bfloat16)
        else:
            raw_recurrent_gate = _dot(gate_features, feature_gate_vmem[...])
            if traced_shard and not traced_verify_stream:
                raw_recurrent_gate = jnp.where(
                    shard_index == 0,
                    raw_recurrent_gate[:, :attention_width],
                    raw_recurrent_gate[:, attention_width:],
                )
            raw_recurrent_gate = (
                raw_recurrent_gate
                .astype(jnp.bfloat16)
                .reshape(batch_size, head_count, channels_per_head)
                .astype(jnp.float32)
            )

        if projected_rows is not None:
            projected = projected_rows
        elif shard_index is not None:
            projected = _shard_dot(
                streams["input"],
                hidden_ref[...],
                shard_index,
                communication_workspace.reduction_phase[0] >= 0,
            ).astype(jnp.bfloat16)
        elif "input" in streams:
            projected = streams["input"].dot(
                hidden_ref[...],
                communication_workspace.reduction_phase[0] >= 0,
            ).astype(jnp.bfloat16)
        else:
            weight_copies.input.wait()
            projected = _dot(
                hidden_ref[...], weights.input_projection_vmem[...]
            ).astype(jnp.bfloat16)
        if rolled:
            projected_vmem[...] = projected.reshape(chunk_count, row_chunk, -1)
            if output_gate_rows is None:
                output_gate_vmem[...] = projected[:, 3 * attention_width : 4 * attention_width]
            del projected

            queries_keys_values = _RowFunction(
                lambda index: projected_vmem[index][:, : 3 * attention_width].reshape(
                    row_chunk, 3, head_count, channels_per_head
                )
            )
            update_rate = _RowFunction(
                lambda index: projected_vmem[index][
                    :, 4 * attention_width : 4 * attention_width + head_count
                ].reshape(row_chunk, head_count, 1).astype(jnp.float32)
            )
            decay = _RowFunction(
                lambda index: decay_lower_bound * jax.nn.sigmoid(
                    jnp.exp(weights.exp_log_decay_rate[...])[None]
                    * (
                        gate_vmem[index]
                        .reshape(row_chunk, head_count, channels_per_head)
                        .astype(jnp.float32)
                        + weights.time_step_bias[...][None]
                    )
                )
            )
            if wait_for_state is not None:
                wait_for_state()
        elif staged:
            projected_vmem[...] = projected
            del projected

            def chunk_rows(rows):
                return rows.stop - rows.start

            queries_keys_values = _RowFunction(
                lambda rows: projected_vmem[rows, : 3 * attention_width].reshape(
                    chunk_rows(rows), 3, head_count, channels_per_head
                )
            )
            update_rate = _RowFunction(
                lambda rows: projected_vmem[
                    rows, 4 * attention_width : 4 * attention_width + head_count
                ].reshape(chunk_rows(rows), head_count, 1).astype(jnp.float32)
            )
            decay = _RowFunction(
                lambda rows: decay_lower_bound * jax.nn.sigmoid(
                    jnp.exp(weights.exp_log_decay_rate[...])[None]
                    * (
                        gate_vmem[rows]
                        .reshape(chunk_rows(rows), head_count, channels_per_head)
                        .astype(jnp.float32)
                        + weights.time_step_bias[...][None]
                    )
                )
            )
            if wait_for_state is not None:
                wait_for_state()
        else:
            queries_keys_values = projected[:, : 3 * attention_width].reshape(
                batch_size, 3, head_count, channels_per_head
            )
            projected_tail = projected[:, 3 * attention_width :]
            output_gate = projected_tail[:, :attention_width].reshape(
                batch_size, head_count, channels_per_head
            )
            update_rate = (
                projected_tail[:, attention_width : attention_width + head_count]
                .reshape(batch_size, head_count, 1)
                .astype(jnp.float32)
            )
            if wait_for_state is not None:
                wait_for_state()
            decay = decay_lower_bound * jax.nn.sigmoid(
                jnp.exp(weights.exp_log_decay_rate[...])[None]
                * (raw_recurrent_gate + weights.time_step_bias[...][None])
            )
        if sequence_rows == 1:
            def filtered_rows(rows, convolution_history):
                """The rows' conv window and normalized FP32 queries, keys and values."""
                convolution_window = jnp.concatenate(
                    (convolution_history, queries_keys_values[rows][:, None]), axis=1
                )
                filtered_queries_keys_values = jax.nn.silu(
                    jnp.sum(
                        convolution_window.astype(jnp.float32)
                        * weights.convolution_filter[...].astype(jnp.float32)[None],
                        axis=1,
                    )
                ).astype(jnp.bfloat16)
                query, key, value = (
                    filtered_queries_keys_values[:, 0].astype(jnp.float32),
                    filtered_queries_keys_values[:, 1].astype(jnp.float32),
                    filtered_queries_keys_values[:, 2].astype(jnp.float32),
                )
                query *= (
                    jax.lax.rsqrt(jnp.sum(query * query, axis=-1, keepdims=True) + 1e-6)
                    * channels_per_head**-0.5
                )
                key *= jax.lax.rsqrt(jnp.sum(key * key, axis=-1, keepdims=True) + 1e-6)
                return convolution_window, query, key, value

            def recurrence(rows, history_ref=None, state_ref=None):
                # ``history_ref``/``state_ref``: a streamed chunk's buffers
                # (updated in place), else the whole-batch state refs.
                convolution_history = (
                    convolution_history_ref[rows, :, :, :head_count]
                    if history_ref is None
                    else history_ref[:, :, :, :head_count]
                )
                recurrent_state = (
                    recurrent_state_ref[rows] if state_ref is None else state_ref[...]
                ).astype(jnp.float32)
                convolution_window, query, key, value = filtered_rows(rows, convolution_history)
                next_recurrent_state = recurrent_state * jnp.exp(decay[rows])[..., None]
                predicted_value = jnp.sum(key[..., None] * next_recurrent_state, axis=2)
                state_update = jax.nn.sigmoid(update_rate[rows]) * (value - predicted_value)
                next_recurrent_state += key[..., None] * state_update[..., None, :]
                attended_rows = jnp.sum(query[..., None] * next_recurrent_state, axis=2)
                if history_ref is None:
                    updated_convolution_history_ref[rows, :, :, :head_count] = convolution_window[:, 1:]
                    updated_recurrent_state_ref[rows] = next_recurrent_state.astype(updated_recurrent_state_ref.dtype)
                else:
                    history_ref[:, :, :, :head_count] = convolution_window[:, 1:]
                    state_ref[...] = next_recurrent_state.astype(state_ref.dtype)
                return attended_rows

            def recurrence_by_row_head(rows, history_ref, state_ref, attended_ref):
                """``recurrence`` of a streamed chunk one row and head at a time, with each row's keys and
                queries broadcast down the state's key axis on the MXU (``_sublane_broadcasts``) instead of by
                XLU lane broadcasts, which bound the whole-chunk form. The same operations in the same order
                on every element; the attended rows go to ``attended_ref``."""
                convolution_window, query, key, value = filtered_rows(rows, history_ref[:, :, :, :head_count])
                decays, rates = jnp.exp(decay[rows]), jax.nn.sigmoid(update_rate[rows])
                for row in range(row_chunk):
                    columns = _sublane_broadcasts(
                        [vector[row, head] for vector in (key, query) for head in range(head_count)])
                    for head in range(head_count):
                        key_columns, query_columns = columns[head], columns[head_count + head]
                        state = state_ref[row, head].astype(jnp.float32) * decays[row, head][:, None]
                        predicted_value = jnp.sum(key_columns * state, axis=0)
                        state_update = rates[row, head] * (value[row, head] - predicted_value)
                        state += key_columns * state_update[None, :]
                        attended_ref[row, head] = jnp.sum(query_columns * state, axis=0)
                        state_ref[row, head] = state.astype(state_ref.dtype)
                history_ref[:, :, :, :head_count] = convolution_window[:, 1:]

            _phase_end(kda_scope.pop())
            kda_scope.append(_phase_start("q4_kda_recurrence"))
            if batch_size <= 8:
                if state_stream is None:
                    attended = recurrence(slice(None))
                else:
                    # DP4 B32 has one eight-row state chunk per head shard.
                    # Its refs are HBM refs, so consume the prefetched stream
                    # even though the recurrence itself needs no row tiling.
                    assert state_stream.chunks == 1 and state_stream.chunk == batch_size
                    history_chunk, state_chunk = state_stream.acquire(0)
                    attended = recurrence(slice(None), history_chunk, state_chunk)
                    state_stream.release(0)
                    state_stream.finish()
            else:
                # Above eight rows the whole-batch state value (3 MB at B16)
                # spills; run row chunks in separate regions so only one
                # chunk's state is live.
                chunk = row_chunk
                if rolled:
                    @pl.loop(0, chunk_count)
                    def run_rolled_chunk(index):
                        history_chunk, state_chunk = state_stream.acquire_rolled(index)
                        if chunk_by_head:
                            assert attended_vmem is not None
                            recurrence_by_row_head(index, history_chunk, state_chunk, attended_vmem.at[
                                pl.ds(pl.multiple_of(index * chunk, chunk), chunk)])
                        else:
                            attended_vmem[pl.ds(pl.multiple_of(index * chunk, chunk), chunk)] = (
                                recurrence(index, history_chunk, state_chunk)
                            )
                        state_stream.release_rolled(index)
                        if after_recurrence_chunk is not None:
                            after_recurrence_chunk(index)

                    state_stream.finish_rolled()
                for index, first in (() if rolled else enumerate(range(0, batch_size, chunk))):
                    # A runtime condition (never false) so the chunk is its own region.
                    @pl.when(communication_workspace.reduction_phase[0] >= 0)
                    def run_chunk(index=index, first=first):
                        if state_stream is None:
                            attended_vmem[first : first + chunk] = recurrence(
                                slice(first, first + chunk)
                            )
                        else:
                            history_chunk, state_chunk = state_stream.acquire(index)
                            attended_vmem[first : first + chunk] = recurrence(
                                slice(first, first + chunk), history_chunk, state_chunk
                            )
                            state_stream.release(index)
                if state_stream is not None and not rolled and batch_size != 32:
                    state_stream.finish()
                attended = attended_vmem[...]
        else:
            convolution_filter = weights.convolution_filter[...].astype(jnp.float32)

            def run_sequence_by_head(first, history, state, store_history, store_state):
                """``run_sequence`` with each head's recurrence on its own: the same operations on each
                element, and what a head holds fits the registers."""
                window = jnp.concatenate((history, queries_keys_values[first : first + sequence_rows]), axis=0)
                prepared = []
                for offset in range(sequence_rows):
                    row = first + offset
                    filtered = jax.nn.silu(
                        jnp.sum(
                            window[offset : offset + 4].astype(jnp.float32) * convolution_filter,
                            axis=0,
                        )
                    ).astype(jnp.bfloat16)
                    query = filtered[0].astype(jnp.float32)
                    key = filtered[1].astype(jnp.float32)
                    value = filtered[2].astype(jnp.float32)
                    query *= (
                        jax.lax.rsqrt(jnp.sum(query * query, axis=-1, keepdims=True) + 1e-6)
                        * channels_per_head**-0.5
                    )
                    key *= jax.lax.rsqrt(jnp.sum(key * key, axis=-1, keepdims=True) + 1e-6)
                    prepared.append((query, key, value, jnp.exp(decay[row]), jax.nn.sigmoid(update_rate[row])))
                    store_history(offset, window[offset + 1 : offset + 4])
                outputs = [[] for _ in range(sequence_rows)]
                for head in range(head_count):
                    head_state = state[head].astype(jnp.float32)
                    for offset, (query, key, value, row_decay, rate) in enumerate(prepared):
                        head_state = head_state * row_decay[head][:, None]
                        predicted_value = jnp.sum(key[head][:, None] * head_state, axis=0)
                        head_update = rate[head] * (value[head] - predicted_value)
                        head_state = head_state + key[head][:, None] * head_update[None, :]
                        outputs[offset].append(jnp.sum(query[head][:, None] * head_state, axis=0))
                        saved_state = head_state.astype(recurrent_state_ref.dtype)
                        store_state(offset, head, saved_state)
                        head_state = saved_state.astype(jnp.float32)
                return [jnp.stack(row_outputs)[None] for row_outputs in outputs]

            def prepare_sequence(window):
                """Each row's FP32 (key, query, value) of a sequence's conv ``window``: filtered and normalized."""
                prepared = []
                for offset in range(sequence_rows):
                    filtered = jax.nn.silu(
                        jnp.sum(
                            window[offset : offset + 4].astype(jnp.float32)
                            * convolution_filter,
                            axis=0,
                        )
                    ).astype(jnp.bfloat16)
                    query = filtered[0].astype(jnp.float32)
                    key = filtered[1].astype(jnp.float32)
                    value = filtered[2].astype(jnp.float32)
                    query *= (
                        jax.lax.rsqrt(
                            jnp.sum(query * query, axis=-1, keepdims=True) + 1e-6
                        )
                        * channels_per_head**-0.5
                    )
                    key *= jax.lax.rsqrt(
                        jnp.sum(key * key, axis=-1, keepdims=True) + 1e-6
                    )
                    prepared.append((key, query, value))
                return prepared

            def run_sequence(first, history, state, store, rows_values=None):
                """The rows of the sequence at ``first`` from its input conv
                ``history`` and recurrent ``state``; ``store(offset, history,
                state)`` writes row ``first + offset``'s post-states.
                ``rows_values``: a rolled chunk's (projections, update rates,
                decays), ``first`` within it."""
                row_values, row_rates, row_decays = (
                    (queries_keys_values, update_rate, decay) if rows_values is None else rows_values
                )
                window = jnp.concatenate(
                    (history, row_values[first : first + sequence_rows]), axis=0
                )
                state = state.astype(jnp.float32)
                rows = []
                prepared = prepare_sequence(window)
                # Each row's key and query down the state's key axis, from the MXU. The decay
                # stays a lane broadcast: CPU interpret then still matches the plain recurrence.
                broadcasts = _sublane_broadcasts([
                    vector[head] for row_vectors in prepared for vector in row_vectors[:2] for head in range(head_count)
                ])
                for offset, (*_, value) in enumerate(prepared):
                    row = first + offset
                    decays, rates = jnp.exp(row_decays[row]), jax.nn.sigmoid(row_rates[row])
                    # One head's [128, 128] state at a time: the same operations on each element as
                    # the three heads together, with fewer of the broadcasts and products live at once.
                    head_states, outputs = [], []
                    for head in range(head_count):
                        key_columns = broadcasts[2 * offset * head_count + head]
                        query_columns = broadcasts[(2 * offset + 1) * head_count + head]
                        head_state = state[head] * decays[head][:, None]
                        predicted_value = jnp.sum(key_columns * head_state, axis=0)
                        head_update = rates[head] * (value[head] - predicted_value)
                        head_state = head_state + key_columns * head_update[None, :]
                        outputs.append(jnp.sum(query_columns * head_state, axis=0))
                        head_states.append(head_state)
                    state = jnp.stack(head_states)
                    rows.append(jnp.stack(outputs)[None])
                    # Match separate decode steps: the current output uses
                    # FP32 updated state, but the next token sees stored state.
                    saved_state = state.astype(recurrent_state_ref.dtype)
                    store(offset, window[offset + 1 : offset + 4], saved_state)
                    state = saved_state.astype(jnp.float32)
                return rows

            def run_sequences_by_head_broadcasts(history_chunk, state_chunk, firsts, rows_values):
                """``run_sequence`` for the sequences at rows ``firsts`` of a rolled chunk's buffers, one head at
                a time and side by side: each step advances every sequence's recurrence by one row, so their
                independent chains interleave. Each row's key and query broadcast runs its matmul
                (``_sublane_broadcast_groups``) where the head's recurrence reaches the row. The same operations
                in the same order on every element; the post-states go to the buffers in place."""
                row_values, row_rates, row_decays = rows_values
                sequences = []
                for first in firsts:
                    window = jnp.concatenate(
                        (history_chunk[first, :, :, :head_count], row_values[first : first + sequence_rows]), axis=0)
                    prepared = prepare_sequence(window)
                    broadcasts = [broadcast for group in _sublane_broadcast_groups([
                        vector[head] for row_vectors in prepared for vector in row_vectors[:2] for head in range(head_count)
                    ]) for broadcast in group]
                    decays, rates = [], []
                    for offset in range(sequence_rows):
                        history_chunk[first + offset, :, :, :head_count] = window[offset + 1 : offset + 4]
                        decays.append(jnp.exp(row_decays[first + offset]))
                        rates.append(jax.nn.sigmoid(row_rates[first + offset]))
                    sequences.append((first, prepared, broadcasts, decays, rates))
                outputs = [[[] for _ in range(sequence_rows)] for _ in firsts]
                for head in range(head_count):
                    head_states = [state_chunk[first, head].astype(jnp.float32) for first in firsts]
                    for offset in range(sequence_rows):
                        for index, (first, prepared, broadcasts, decays, rates) in enumerate(sequences):
                            value = prepared[offset][2]
                            key_columns = broadcasts[2 * offset * head_count + head]()
                            query_columns = broadcasts[(2 * offset + 1) * head_count + head]()
                            head_state = head_states[index] * decays[offset][head][:, None]
                            predicted_value = jnp.sum(key_columns * head_state, axis=0)
                            head_update = rates[offset][head] * (value[head] - predicted_value)
                            head_state = head_state + key_columns * head_update[None, :]
                            outputs[index][offset].append(jnp.sum(query_columns * head_state, axis=0))
                            saved_state = head_state.astype(recurrent_state_ref.dtype)
                            state_chunk[first + offset, head] = saved_state
                            head_states[index] = saved_state.astype(jnp.float32)
                return [jnp.stack(row_outputs)[None] for sequence in outputs for row_outputs in sequence]

            if state_stream is None and recurrence_by_head:
                def store_history(offset, history):
                    updated_convolution_history_ref[offset, :, :, :head_count] = history

                def store_state(offset, head, state):
                    updated_recurrent_state_ref[offset, head] = state

                attended_rows = run_sequence_by_head(
                    0,
                    convolution_history_ref[0, :, :, :head_count],
                    recurrent_state_ref[0],
                    store_history,
                    store_state,
                )
                attended = jnp.concatenate(attended_rows, axis=0)
            elif state_stream is None:
                attended_rows = []
                for first in range(0, batch_size, sequence_rows):
                    def store(offset, history, state, first=first):
                        updated_convolution_history_ref[first + offset, :, :, :head_count] = history
                        updated_recurrent_state_ref[first + offset] = state

                    attended_rows += run_sequence(
                        first,
                        convolution_history_ref[first, :, :, :head_count],
                        recurrent_state_ref[first],
                        store,
                    )
                attended = jnp.concatenate(attended_rows, axis=0)
            else:
                # Streamed states (above 16 rows): each row chunk holds whole
                # sequences, each starting from its first row's state; every
                # row's post-states go into the chunk buffers, written back in
                # place on release.
                chunk = state_stream.chunk
                if chunk % sequence_rows:
                    raise ValueError("Streamed KDA chunks must hold whole sequences")
                if rolled:
                    @pl.loop(0, chunk_count)
                    def run_rolled_sequences(index):
                        history_chunk, state_chunk = state_stream.acquire_rolled(index)
                        # A chunk of padding requests only (the state stream's null_period) runs no recurrence;
                        # its attended rows are zero.
                        live = state_stream.chunk_live(index)

                        def run_chunk(fused_items=0, recur=True):
                            # Every DMA wait first: a wait is a scheduling boundary.
                            for item in range(fused_items):
                                fused_chunk_work.wait(index, item)
                            for item in range(fused_items):
                                fused_chunk_work.work(index, item)
                            if not recur:
                                attended_vmem[pl.ds(pl.multiple_of(index * chunk, chunk), chunk)] = jnp.zeros(
                                    (chunk, head_count, channels_per_head), jnp.float32)
                                return
                            chunk_values = (queries_keys_values[index], update_rate[index], decay[index])
                            rows = []
                            if chunk_by_head:
                                step = KDA_SIDE_BY_SIDE_SEQUENCES * sequence_rows
                                for group in range(0, chunk, step):
                                    rows += run_sequences_by_head_broadcasts(
                                        history_chunk, state_chunk,
                                        range(group, min(group + step, chunk), sequence_rows), chunk_values)
                            else:
                                for local in range(0, chunk, sequence_rows):
                                    def store(offset, history, state, local=local):
                                        history_chunk[local + offset, :, :, :head_count] = history
                                        state_chunk[local + offset] = state

                                    rows += run_sequence(
                                        local,
                                        history_chunk[local, :, :, :head_count],
                                        state_chunk[local],
                                        store,
                                        chunk_values,
                                    )
                            attended_vmem[pl.ds(pl.multiple_of(index * chunk, chunk), chunk)] = (
                                jnp.concatenate(rows, axis=0))

                        def run_chunks(items=0, condition=None):
                            if live is None:
                                if condition is None:
                                    run_chunk(items)
                                else:
                                    pl.when(condition)(functools.partial(run_chunk, items))
                                return
                            for recur, holds in ((True, live), (False, jnp.logical_not(live))):
                                pl.when(holds if condition is None else condition & holds)(
                                    functools.partial(run_chunk, items, recur))

                        if fused_chunk_work is None:
                            run_chunks()
                        else:
                            fused_count = fused_chunk_work.count(index)
                            for items in fused_chunk_work.counts:
                                run_chunks(items, fused_count == items)
                        state_stream.release_rolled(index)
                        if after_recurrence_chunk is not None:
                            after_recurrence_chunk(index)

                if not rolled and state_stream.null_period is not None:
                    raise ValueError("Skipping padding chunks' states needs a rolled recurrence")
                for index, base in enumerate(() if rolled else range(0, batch_size, chunk)):
                    # A runtime condition (never false) so the chunk is its own region.
                    @pl.when(communication_workspace.reduction_phase[0] >= 0)
                    def run_sequence_chunk(index=index, base=base):
                        history_chunk, state_chunk = (state_stream.acquire_rolled(index) if traced_shard
                                                      else state_stream.acquire(index))
                        rows = []
                        for local in range(0, chunk, sequence_rows):
                            def store(offset, history, state, local=local):
                                history_chunk[local + offset, :, :, :head_count] = history
                                state_chunk[local + offset] = state

                            rows += run_sequence(
                                base + local,
                                history_chunk[local, :, :, :head_count],
                                state_chunk[local],
                                store,
                            )
                        attended_vmem[base : base + chunk] = jnp.concatenate(rows, axis=0)
                        if traced_shard:
                            state_stream.release_rolled(index)
                        else:
                            state_stream.release(index)
                if batch_size != 32 and not rolled:  # B32 drains after the output work (below)
                    state_stream.finish()
                attended = attended_vmem[...]
        _phase_end(kda_scope.pop())
        kda_scope.append(_phase_start("q5_kda_output_gate"))
        attended = attended.astype(jnp.bfloat16).astype(jnp.float32)
        attended *= jax.lax.rsqrt(
            jnp.mean(attended * attended, axis=-1, keepdims=True) + epsilon
        )
        normalization = (
            weights.output_normalization[...]
            if len(weights.output_normalization.shape) == 1
            else weights.output_normalization[0]
        )
        if rolled:
            output_gate = (output_gate_vmem[...] if output_gate_rows is None else output_gate_rows()).reshape(
                batch_size, head_count, channels_per_head)
        elif staged:
            output_gate = projected_vmem[
                :, 3 * attention_width : 4 * attention_width
            ].reshape(batch_size, head_count, channels_per_head)
        attended = (
            (attended * normalization).astype(jnp.bfloat16)
            * jax.nn.sigmoid(output_gate.astype(jnp.float32)).astype(jnp.bfloat16)
        )
        if on_state_updated is not None:
            on_state_updated()
        _phase_end(kda_scope.pop())

        if attended_out is not None:
            attended_out[...] = attended.reshape(batch_size, attention_width)
            return
        output_stream = streams.get("output")
        if output_stream is None:
            weight_copies.output.wait()
        elif output_stream.chunks == 1:
            output_stream.wait_all()
            output_stream = None
        with _phase("p2_attn_project_reduce"):
          _project_attention_2d(
            attended.reshape(batch_size, attention_width),
            weights.output_projection_vmem,
            output_ref,
            reduction_vmem,
            communication_workspace.shared_local_reduction_vmem,
            communication_workspace.shared_host_reduction_vmem,
            communication_workspace.attention_features_vmem,
            communication_workspace.attention_output_vmem,
            communication_workspace.send_semaphores,
            communication_workspace.receive_semaphores,
            communication_workspace.reduction_phase,
            _dot,
            token_scatter_output=token_scatter_output,
            weight_stream=output_stream,
            staging=communication_workspace.projection_staging_vmem,
            gather_wire=communication_workspace.attention_gather_vmem,
            host_scatter=host_scatter,
            bf16_host=bf16_host,
            after_weights=after_output_weights,
        )

    pl.run_scoped(
        run,
        # A held shard's call (attended_out) leaves the projection to the caller: no reduction scratch.
        tpu.VMEM((8, 128) if attended_out is not None else (batch_size, 3584 if batch_size > 32 else 8192),
                 jnp.float32),
        *(
            (tpu.VMEM((batch_size, head_count, channels_per_head), jnp.float32),)
            if batch_size > 8 and (sequence_rows == 1 or state_stream is not None)
            else ()
        ),
        *(
            (
                tpu.VMEM((chunk_count, row_chunk, projection_width), jnp.bfloat16),
                tpu.VMEM((chunk_count, row_chunk, head_count * channels_per_head), jnp.bfloat16),
                *((tpu.VMEM((batch_size, head_count * channels_per_head), jnp.bfloat16),)
                  if output_gate_rows is None else ()),
            )
            if rolled
            else (
                tpu.VMEM((batch_size, projection_width), jnp.bfloat16),
                tpu.VMEM((batch_size, head_count * channels_per_head), jnp.bfloat16),
            )
            if staged
            else ()
        ),
    )
    if state_stream is not None and not rolled and batch_size == 32:
        state_stream.finish()


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True, slots=True)
class MultiHeadLatentAttentionWeights:
    """MLA parameters and their persistent projection-copy resources."""

    query_down_projection: TensorLike  # [hidden_size, 1536]
    query_down_projection_vmem: Any  # [hidden_size, 1536]
    key_value_down_projection: TensorLike  # [hidden_size, 640]
    key_value_down_projection_vmem: Any  # [hidden_size, 640]
    query_up_projection: TensorLike  # [1536, 768]
    query_up_projection_vmem: Any  # [1536, 768]
    key_value_up_projection: TensorLike  # [512, 768]
    key_value_up_projection_vmem: Any  # [512, 768]
    output_gate_projection: TensorLike  # [hidden_size, 384]
    output_gate_projection_vmem: Any  # [hidden_size, 384]
    # [384, hidden_size], or [768, hidden_size / 2] after paired-rank repartitioning.
    output_projection: TensorLike
    output_projection_vmem: Any  # [384, hidden_size] or [768, hidden_size / 2]
    query_normalization: TensorLike  # [1, 1536]
    key_value_normalization: TensorLike  # [1, 512]; K3.1: 768 + hidden (the index-key LayerNorm, then the index head's weights_proj row; attention DP: every held shard's row)
    projection_copy_semaphores: Any  # [6]
    # Kimi-K3.1's index-key projection [hidden_size, 128] (the kv-down
    # columns 640:768) and its VMEM view over the consumed q-down projection.
    index_key_projection: TensorLike = None
    index_key_projection_vmem: Any = None
    # Kimi-K3.1's index-query head [1536, 128] (this rank's wq_b rows, the
    # m_qb columns 768:896); it loads into the indexer's region-B view.
    index_query_projection: TensorLike = None

    def make_projection_copies(self) -> SimpleNamespace:
        """Create the asynchronous projection-weight copies."""
        return SimpleNamespace(
            query_down=tpu.make_async_copy(
                self.query_down_projection,
                self.query_down_projection_vmem,
                self.projection_copy_semaphores.at[0],
            ),
            key_value_down=tpu.make_async_copy(
                self.key_value_down_projection,
                self.key_value_down_projection_vmem,
                self.projection_copy_semaphores.at[1],
            ),
            query_up=tpu.make_async_copy(
                self.query_up_projection,
                self.query_up_projection_vmem,
                self.projection_copy_semaphores.at[2],
            ),
            key_value_up=tpu.make_async_copy(
                self.key_value_up_projection,
                self.key_value_up_projection_vmem,
                self.projection_copy_semaphores.at[3],
            ),
            output_gate=tpu.make_async_copy(
                self.output_gate_projection,
                self.output_gate_projection_vmem,
                self.projection_copy_semaphores.at[4],
            ),
            output=tpu.make_async_copy(
                self.output_projection,
                self.output_projection_vmem,
                self.projection_copy_semaphores.at[5],
            ),
            # On the q-down copy's semaphore: it loads once q-down is consumed.
            index_key=None if self.index_key_projection is None else tpu.make_async_copy(
                self.index_key_projection,
                self.index_key_projection_vmem,
                self.projection_copy_semaphores.at[0],
            ),
        )


PAGE_TOKENS = 256  # tokens per paged MLA cache page (two 128-token read tiles)
MLA_LAYERS = 24


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True, slots=True)
class MultiHeadLatentAttentionWorkspace:
    """Persistent VMEM and semaphores used by one MLA invocation."""

    # Unused placeholders ([8, 128] and one DMA semaphore): the DCP attention
    # keeps its pages in mla_dcp's workspace.
    key_cache_vmem: Any
    value_cache_vmem: Any
    cache_copy_semaphores: Any
    query_vmem: Any  # [batch_size, 3, 256]
    output_gate_values_vmem: Any  # [batch_size, 384]
    new_key_vmem: Any  # [batch_size, 3, 256]
    new_value_vmem: Any  # [batch_size, 3, 128]
    maximum_vmem: Any  # [batch_size, 3, 1]
    denominator_vmem: Any  # [batch_size, 3, 1]
    accumulator_vmem: Any  # [batch_size, 3, 128]


class _VmemPick:
    """A value read on demand from VMEM, for consumers that read ``ref[...]`` and check ``shape``."""

    def __init__(self, shape, read):
        self.shape, self.read = shape, read

    def __getitem__(self, index):
        return self.read()


def _is_one_sequence(index_keys, rows, sequence_rows) -> bool:
    """Kimi-K3.1 at :func:`mla_dcp.one_sequence_of_eight`."""
    return bool(index_keys and mla_dcp.one_sequence_of_eight(rows, sequence_rows))


def _dp2_chunked_shape(rows, sequence_rows):
    """Attention DP2: a chunked call's (requests, rows per sequence) for ``rows`` group rows (else None)."""
    if _config().attention_dp != 2 or not mla_dcp.chunked(rows):
        return None
    return (rows * 2 // sequence_rows, sequence_rows)


def _query_relay(index_keys, rows, sequence_rows) -> bool:
    """Kimi-K3.1 at DCP32: whether a verify, or plain B32, relays its query all-gather
    (``DcpAttention.query_relay``); attention DP2 at ``KernelConfig.dcp_query_relay_shapes``."""
    return bool(index_keys) and (mla_dcp.verify_shape(rows, sequence_rows) in mla_dcp.VERIFY_SHAPES
                                 or (rows, sequence_rows) == (32, 1) and _config().attention_dp == 1
                                 or _dp2_chunked_shape(rows, sequence_rows) in _config().dcp_query_relay_shapes)


def _combine_columns(index_keys, rows, sequence_rows, cache_dtype) -> bool:
    """Kimi-K3.1 at DCP32: the combine's packet by columns (``DcpAttention.combine_columns``). Plain B16's
    one-stage merge reads columns for its plain rows. Attention DP2 at ``KernelConfig.dcp_combine_columns_shapes``."""
    shape = mla_dcp.verify_shape(rows, sequence_rows)
    return bool(index_keys) and (shape in ((1, 8), (2, 4))
                                 or (rows, sequence_rows) == (16, 1) and _config().attention_dp == 1
                                 or _dp2_chunked_shape(rows, sequence_rows) in _config().dcp_combine_columns_shapes)


def _early_fields(group, rows, sequence_rows) -> bool:
    """Kimi-K3.1 at DCP32, B8x4 and B16x4 verify and plain B32: the index fields go out right after the
    q-down dot, ahead of the kv-down and q-up dots (their all-gather inbox is persistent scratch)."""
    return group == 32 and (mla_dcp.verify_shape(rows, sequence_rows) in ((8, 4), (16, 4))
                            or (rows, sequence_rows) == (32, 1) and _config().attention_dp == 1)


def _four_ring_slots(index_keys, rows, sequence_rows) -> bool:
    """Kimi-K3.1's DCP32 B16x4 verify: the compact new latents (``mla_dcp.scoped_scratch``'s ``compact_new_rows``);
    outside ``KernelConfig.dcp_host_combine_shapes`` also four ring slots, queries two chunks ahead
    (``mla_dcp.persistent_scratch``)."""
    return bool(index_keys) and mla_dcp.verify_shape(rows, sequence_rows) == (16, 4)


def _bind_host_combine(attention, host_combine, rows, cache_dtype, sequence_rows, index_keys) -> None:
    """The decoder attention's two-stage combine buffers. The stack allocates them by
    ``mla_dcp.host_combine_scratch``; refused if this attention was not handed what it asks for, which would run the
    one-stage combine at a shape that takes the other."""
    wanted = mla_dcp.host_combine_scratch(rows, mla_dcp.HEADS_PER_RANK, index_keys=index_keys, cache_dtype=cache_dtype,
                                          sequence_rows=sequence_rows)
    if bool(host_combine) != bool(wanted):
        raise ValueError(f"host combine: {len(host_combine or ())} buffers for an attention that takes {len(wanted)}")
    if host_combine:
        attention.host_combine = tuple(host_combine)
        attention.lse_row = mla_dcp.verify_shape(rows, sequence_rows) in ((4, 4), (8, 4), (16, 4))


def mla(
    position_ref: TensorLike,  # [batch_size]
    hidden_ref: TensorLike,  # [batch_size, hidden_size]
    output_ref: TensorLike,  # [batch_size, hidden_size]
    new_key_ref: TensorLike,  # [batch_size, padded_head_count, 256]
    new_value_ref: TensorLike,  # [batch_size, padded_head_count, 128]
    *,
    weights: MultiHeadLatentAttentionWeights,
    workspace: MultiHeadLatentAttentionWorkspace,
    communication_workspace: AttentionCommunicationWorkspace,
    dcp,
    epsilon: float = 1e-5,
    synchronize_devices: bool = True,
    weights_are_prefetched: bool = False,
    token_scatter_output: bool = False,
    host_scatter: bool = False,
    bf16_host: bool = False,
    sequence_rows: int = 1,
    output_projection_after_query_down: bool = False,
    streams: dict | None = None,
    index: dsa_decode.IndexScratch | None = None,
    host_combine: tuple | None = None,
    live_ref: TensorLike | None = None,
    hand_out: Callable[[], None] | None = None,
) -> None:
    """Execute one multi-head latent-attention layer inside a Pallas program.

    ``dcp`` (``(mla_dcp.DcpCache, mla_dcp.DcpWorkspace)``) is the cache: decode
    context parallel attention (see ``mla_dcp``) over this rank's token shard
    of the latent pages in vLLM's unified pools, attended in latent space for
    the whole DCP group's heads. The new token's latent row ``[512 normalized
    | 64 rope | 64 zero]`` is handed out through ``new_key_ref`` rows 0..2
    (lanes 0:256, 256:512, then 512:640 and 128 zero lanes) for the commit;
    with ``weights``' index-key projection, ``new_value_ref`` rows 0 and 1
    carry Kimi-K3.1's index key encoded for the cache
    (``dsa_cache.index_key_rows``), else zero. That projection loads into the
    consumed q-down projection's VMEM: its copy is issued right after the
    q-down dot, before the output projection's, and its own dot runs after
    the attention (before it in a step that scores), waiting for that copy
    before the output projection waits for its own.

    ``index`` (:class:`dsa_decode.IndexScratch`, Kimi-K3.1, required with
    the index-key projection): the indexer's buffers. In a step that scores
    (``dsa_decode.scores_needed``) the layer loads this rank's index-query
    head at its start, computes the head's FP8 query values and weight from
    the q-down latent and the layer input, sends them on the DCP query
    packets (chunked batches: on their own all-gather), primes its index-page
    ring at the start, scores every row once the fields land
    (``dsa_decode.IndexScorer``) and selects each row's top-k across the group
    (``dsa_select.TopkSelect``) before the first rows attend, and computes the
    index key before the attention; otherwise the key follows the attention.
    With ``index_debug`` it copies the check outputs.

    ``streams`` optionally maps "query_up", "key_value_up", "output_gate" and
    "output" to ChunkedWeightStreams that own those projections' copies.

    Attention DP runs :func:`mla_dcp_shards` instead.

    Consecutive groups of ``sequence_rows`` rows belong to one sequence and
    share one cache entry. Within a group, rows represent consecutive tokens
    and attend causally to earlier rows from the same invocation.
    """
    batch_size, hidden_size = hidden_ref.shape
    context_length = dcp[0].page_tokens * dcp[0].pages * (1 if dcp[0].global_pages else dcp[0].group)
    if not 1 <= batch_size <= MAX_BATCH:
        raise ValueError(f"MLA supports 1 to {MAX_BATCH} batch rows")
    if output_ref.shape != hidden_ref.shape:
        raise ValueError("MLA output must match the hidden-state shape")
    if not 1 <= sequence_rows <= batch_size or batch_size % sequence_rows:
        raise ValueError("sequence_rows must divide the MLA batch")
    if index is not None and sequence_rows > 1 and dcp[0].dtype != jnp.float8_e4m3fn:
        raise ValueError("K3.1's verify rows attend cached FP8 sequences only")
    if position_ref.shape != (batch_size,):
        raise ValueError("Positions must match the MLA batch size")
    index_keys = weights.index_key_projection is not None
    if (
        weights.query_down_projection.shape != (hidden_size, 1536)
        or weights.key_value_down_projection.shape != (hidden_size, 640)
        or weights.query_up_projection.shape != (1536, 768)
        or weights.key_value_up_projection.shape != (512, 768)
        or weights.output_gate_projection.shape != (hidden_size, 384)
        or weights.query_normalization.shape != (1, 1536)
        or weights.key_value_normalization.shape != (1, 768 + hidden_size if index_keys else 512)
        or context_length < 384
        or context_length % 128
    ):
        raise ValueError("MLA projection and normalization shapes are invalid")
    if index_keys and (
        weights.index_key_projection.shape != (hidden_size, 128)
        or weights.index_key_projection_vmem.shape != (hidden_size, 128)
        or not output_projection_after_query_down
    ):
        raise ValueError("K3.1's index-key projection is [hidden_size, 128], over the consumed q-down projection")
    if index_keys != (index is not None) or (index is not None and weights.index_query_projection is None):
        raise ValueError("K3.1's MLA layer takes its indexer buffers, Kimi-K3's none")
    expected_workspace_shapes = (
        (workspace.query_vmem.shape, (batch_size, 3, 256)),
        (workspace.output_gate_values_vmem.shape, (batch_size, 384)),
        (workspace.new_key_vmem.shape, (batch_size, 3, 256)),
        (workspace.new_value_vmem.shape, (batch_size, 3, 128)),
        (workspace.maximum_vmem.shape, (batch_size, 3, 1)),
        (workspace.denominator_vmem.shape, (batch_size, 3, 1)),
        (workspace.accumulator_vmem.shape, (batch_size, 3, 128)),
    )
    if any(actual != expected for actual, expected in expected_workspace_shapes):
        raise ValueError("MLA workspace has an invalid shape")
    if (
        new_key_ref.shape[0] != batch_size
        or new_key_ref.shape[1] < 3
        or new_key_ref.shape[2:] != (256,)
        or new_value_ref.shape[0] != batch_size
        or new_value_ref.shape[1] < 3
        or new_value_ref.shape[2:] != (128,)
    ):
        raise ValueError("MLA key/value outputs have invalid shapes")
    if synchronize_devices:
        collectives32.barrier()
        communication_workspace.reduction_phase[0] = 0

    streams = streams or {}
    weight_copies = weights.make_projection_copies()
    mla_scope = [_phase_start("q6_mla_projections")]

    def start_copy(name):
        if name in streams:
            streams[name].start()
        else:
            getattr(weight_copies, name).start()

    def projection(name, x):
        """``x`` times a projection in FP32, through its stream if it has one."""
        guard = communication_workspace.reduction_phase[0] >= 0
        if name in streams:
            return streams[name].dot(x, guard)
        getattr(weight_copies, name).wait()
        return _dot(x, getattr(weights, f"{name}_projection_vmem")[...])

    if not weights_are_prefetched:
        weight_copies.query_down.start()
        weight_copies.key_value_down.start()
    start_copy("query_up")
    start_copy("key_value_up")
    start_copy("output_gate")
    if not output_projection_after_query_down:
        start_copy("output")

    # Diagnostic (KernelConfig.dcp_skip): skip the DCP query gather, local
    # attention and/or partial combine, e.g. "gather,combine", or the indexer's
    # work (dsa_decode.INDEX_SKIPS). Results are invalid; timing only.
    dcp_skip = _config().dcp_skip
    dcp_attention = mla_dcp.DcpAttention(*dcp, position_ref, batch_size, sequence_rows=sequence_rows,
                                         skip=dcp_skip,
                                         gather=index is not None and index.gather is not None,
                                         cache_verify_rows=sequence_rows > 1 and dcp[0].dtype == jnp.float8_e4m3fn,
                                         live_ref=live_ref if index_keys and (
                                             mla_dcp.verify_shape(batch_size, sequence_rows) in ((8, 4), (16, 4))
                                             or (batch_size, sequence_rows) == (32, 1) and _config().attention_dp == 1
                                         ) else None)
    _bind_host_combine(dcp_attention, host_combine, batch_size, dcp[0].dtype, sequence_rows, index_keys)
    dcp_attention.query_relay = _query_relay(index_keys, batch_size, sequence_rows)
    dcp_attention.combine_columns = _combine_columns(index_keys, batch_size, sequence_rows, dcp[0].dtype)
    dcp_attention.rope_rows = bool(index_keys) and mla_dcp.verify_shape(batch_size, sequence_rows) == (16, 4)
    dcp_attention.prime()
    scorer, ring_in_attention = None, False
    if index is not None:
        passes = index.select if isinstance(index.select, tuple) else (index.select,)
        # Sorted rows (dsa_select.sort_rows): the select sees positions in slot order.
        order = passes[0].order
        scorer = dsa_decode.IndexScorer(
            index, position_ref=position_ref, batch=batch_size,
            active=dsa_decode.scores_needed(position_ref, batch_size), table_ref=dcp[0].table_ref,
            pages=dcp[0].pages, layer=dcp[0].layer, page_tokens=dcp[0].page_tokens, group=dcp[0].group,
            global_pages=dcp[0].global_pages, owner=dcp_attention.owner, slots=dcp_attention.slots,
            uint8_packets=dcp[1].gathered.dtype == jnp.uint8, new_value_ref=new_value_ref,
            # A verify sequence's first row streams its pages for all its rows (dsa_decode._score_row).
            counts=[dcp_attention.counts[b] if b % sequence_rows == 0 else 0 for b in range(batch_size)],
            member=dcp_attention.member, base=dcp_attention.base, skip=dcp_skip, scope=_phase,
            sequence_rows=sequence_rows, order=order)
        local_tokens = index.tokens
        # One select per score-and-select pass (dsa_decode.select_rows): all rows, or each half.
        rows = batch_size // len(passes)
        positions = position_ref if order is None else order.at[2]
        form = dsa_select.select_form(rows, local_tokens, len(passes), sequence_rows, seeded=index.seeds is not None)
        seeds = tuple(ref.at[pl.ds(dcp[0].layer, 1)] for ref in index.seeds) if form.seeded else None
        selections = [dsa_select.TopkSelect(
            scratch, batch=rows, local_tokens=local_tokens,
            position_ref=positions if len(passes) == 1 else positions.at[pl.ds(g * rows, rows)],
            owner=dcp_attention.owner, member=dcp_attention.member, base=dcp_attention.base, group=dcp[0].group,
            page_tokens=dcp[0].page_tokens, skip=dcp_skip, scope=_phase,
            form=form, seeds=seeds)
            for g, scratch in enumerate(passes)]
        scorer.selection = selections[0] if len(selections) == 1 else selections
        dcp_attention.index = scorer
        query_head_copy = tpu.make_async_copy(
            weights.index_query_projection, index.query_head, index.semaphores.at[index.ring.shape[0]])
        pl.when(scorer.active)(query_head_copy.start)
        ring_in_attention = dsa_decode.ring_in_attention(batch_size, local_tokens, sequence_rows)
        if not ring_in_attention:
            scorer.prime()  # index pages early: the ring is in region B

    if "query_down" in streams:
        query_latent = streams["query_down"].dot(
            hidden_ref[...], communication_workspace.reduction_phase[0] >= 0
        ).astype(jnp.bfloat16).astype(jnp.float32)
    else:
        weight_copies.query_down.wait()
        query_latent = _dot(
            hidden_ref[...], weights.query_down_projection_vmem[...]
        ).astype(jnp.bfloat16).astype(jnp.float32)
    if output_projection_after_query_down:
        # The pool views are reinterpret casts, so the compiler need not see
        # that this copy aliases the q-down loads above; a region (on a runtime
        # condition that is never false) keeps it from being hoisted over them.
        @pl.when(communication_workspace.reduction_phase[0] >= 0)
        def start_output_projection_copy():
            if index_keys:  # needed first: the key is computed before the output projection
                weight_copies.index_key.start()
            start_copy("output")
    query_latent = (
        query_latent
        * jax.lax.rsqrt(
            jnp.mean(query_latent * query_latent, axis=1, keepdims=True)
            + epsilon
        )
        * weights.query_normalization[...]
    ).astype(jnp.bfloat16)

    def fields():
        query_head_copy.wait()
        q_projection = _dot(query_latent, scorer.s.query_head[...]).astype(jnp.bfloat16)
        _loop = _vmem_profile()
        v_projection = dsa_decode.row_dot(
            hidden_ref if _loop else hidden_ref[...],
            weights.key_value_normalization.at[:, pl.ds(768, hidden_ref.shape[1])] if _loop else weights.key_value_normalization[:, 768:],
            loop=_loop)
        scorer.set_fields(*dsa_decode.query_fields(q_projection, v_projection))
        if not scorer.packet_fields:
            scorer.send_fields()

    early_fields = scorer is not None and not scorer.packet_fields and _early_fields(
        dcp[0].group, batch_size, sequence_rows)
    if early_fields:
        pl.when(scorer.active)(fields)

    weight_copies.key_value_down.wait()
    compressed = _dot(
        hidden_ref[...], weights.key_value_down_projection_vmem[...]
    ).astype(jnp.bfloat16)
    fields_after_down = (scorer is not None and not scorer.packet_fields and not early_fields
                         and mla_dcp.verify_shape(batch_size, sequence_rows) == (4, 4))
    if scorer is not None and fields_after_down:
        pl.when(scorer.active)(fields)
    if scorer is not None and ring_in_attention:
        scorer.prime()  # the ring overlays the attention allocation, writable once both down dots are done
    key_value_latent = compressed[:, :512].astype(jnp.float32)
    key_value_latent = (
        key_value_latent
        * jax.lax.rsqrt(
            jnp.mean(
                key_value_latent * key_value_latent,
                axis=1,
                keepdims=True,
            )
            + epsilon
        )
        * weights.key_value_normalization[:, :512]
    ).astype(jnp.bfloat16)
    workspace.query_vmem[...] = projection("query_up", query_latent).astype(
        jnp.bfloat16
    ).reshape(batch_size, 3, 256)

    # The new token's latent row, handed out for the owner's commit.
    new_latent = jnp.concatenate(
        (key_value_latent, compressed[:, 512:576], jnp.zeros((batch_size, 64), jnp.bfloat16)),
        axis=1,
    )
    new_key_ref[:, 0] = new_latent[:, :256]
    new_key_ref[:, 1] = new_latent[:, 256:512]
    new_key_ref[:, 2] = jnp.concatenate(
        (new_latent[:, 512:], jnp.zeros((batch_size, 128), jnp.bfloat16)), axis=1
    )
    new_value_ref[:, :3] = jnp.zeros((batch_size, 3, 128), jnp.bfloat16)

    def index_key():
        weight_copies.index_key.wait()
        projected = _dot(hidden_ref[...], weights.index_key_projection_vmem[...]).astype(jnp.bfloat16)
        codes, exponents = dsa_cache.index_key_rows(
            _index_key(projected, weights.key_value_normalization, epsilon))
        new_value_ref[:, 0] = codes
        new_value_ref[:, 1] = exponents

    if scorer is not None:
        @pl.when(scorer.active)
        def indexer():  # over the consumed down projections: both dots are done
            if not early_fields and not fields_after_down:
                fields()
            index_key()  # the scorer reads the new token's key before the attention
            if scorer.s.debug is not None:
                scorer.s.debug[1]["query_latent"][pl.ds(0, batch_size)] = query_latent

    if hand_out is not None:
        hand_out()
    _phase_end(mla_scope.pop())
    mla_scope.append(_phase_start("q7_mla_attend"))
    workspace.maximum_vmem[...] = jnp.full(
        (batch_size, 3, 1), -jnp.inf, jnp.float32
    )
    workspace.denominator_vmem[...] = jnp.zeros(
        (batch_size, 3, 1), jnp.float32
    )
    workspace.accumulator_vmem[...] = jnp.zeros(
        (batch_size, 3, 128), jnp.float32
    )

    def attend_dcp():
        """DCP attention: W_UK absorbed into this rank's queries (score scale
        folded in), latent-space attention over the group's token shards
        (``mla_dcp.DcpAttention``, the output gate projected while the query
        gather is in flight), then W_UV per head. The heads' outputs land in
        the accumulator with a unit denominator."""
        if "key_value_up" in streams:
            streams["key_value_up"].wait_all()
        else:
            weight_copies.key_value_up.wait()
        # m_kb [512, 768]: head h's key columns h*256 : +128, value columns +128 : +256.
        up = weights.key_value_up_projection_vmem
        query = workspace.query_vmem[...]  # [B, 3, 256]: nope 128 | rope 64 | 64
        scale = 192**-0.5
        absorbed = []
        for head in range(3):
            latent_query = jax.lax.dot_general(
                query[:, head, :128], up[:, head * 256 : head * 256 + 128],
                (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32,
            )
            absorbed.append(jnp.concatenate(
                (latent_query, query[:, head, 128:192].astype(jnp.float32),
                 jnp.zeros((batch_size, 64), jnp.float32)),
                axis=1,
            ) * scale)

        def output_gate():
            workspace.output_gate_values_vmem[...] = projection(
                "output_gate", hidden_ref[...]
            ).astype(jnp.bfloat16)

        debug_views = None if scorer is None or scorer.s.debug is None else scorer.s.debug[1]
        if scorer is not None and debug_views is not None:  # copied out by scorer.write_debug
            @pl.when(scorer.active)
            def stage_absorbed():
                for head in range(3):
                    debug_views["absorbed"][head, pl.ds(0, batch_size)] = absorbed[head]

        merged = dcp_attention.attend(
            jnp.stack(absorbed, axis=1), new_latent.astype(jnp.float32), dcp[0].layer % 2,
            between=output_gate,
        )
        if scorer is not None and debug_views is not None:
            @pl.when(scorer.active)
            def stage_merged():
                for head in range(3):
                    debug_views["merged"][head, pl.ds(0, batch_size)] = merged[:, head]

        outputs = []
        for head in range(3):
            value_up = up[:, head * 256 + 128 : head * 256 + 256]
            latent = merged[:, head]
            high = latent.astype(jnp.bfloat16)
            low = (latent - high.astype(jnp.float32)).astype(jnp.bfloat16)
            outputs.append(sum(
                jax.lax.dot_general(part, value_up, (((1,), (0,)), ((), ())),
                                    preferred_element_type=jnp.float32)
                for part in (high, low)
            ))
        workspace.accumulator_vmem[...] = jnp.stack(outputs, axis=1)
        workspace.denominator_vmem[...] = jnp.ones((batch_size, 3, 1), jnp.float32)

    # sequence_rows > 1: DcpAttention folds each sequence's rows in causally.
    attend_dcp()
    if scorer is not None:
        pl.when(jnp.logical_not(scorer.active))(index_key)  # a step that does not score keeps it here
        scorer.write_debug(hidden_ref, new_key_ref)

    attention = (
        (workspace.accumulator_vmem[...] / workspace.denominator_vmem[...])
        .reshape(batch_size, 384)
        .astype(jnp.bfloat16)
        * jax.nn.sigmoid(
            workspace.output_gate_values_vmem[...].astype(jnp.float32)
        ).astype(jnp.bfloat16)
    )
    _phase_end(mla_scope.pop())
    output_stream = streams.get("output")
    if output_stream is None:
        weight_copies.output.wait()
    elif output_stream.chunks == 1:
        output_stream.wait_all()
        output_stream = None

    def project_output(reduction_vmem):
        with _phase("p2_attn_project_reduce"):
          _project_attention_2d(
            attention,
            weights.output_projection_vmem,
            output_ref,
            reduction_vmem,
            communication_workspace.shared_local_reduction_vmem,
            communication_workspace.shared_host_reduction_vmem,
            communication_workspace.attention_features_vmem,
            communication_workspace.attention_output_vmem,
            communication_workspace.send_semaphores,
            communication_workspace.receive_semaphores,
            communication_workspace.reduction_phase,
            _dot,
            token_scatter_output=token_scatter_output,
            weight_stream=output_stream,
            staging=communication_workspace.projection_staging_vmem,
            gather_wire=communication_workspace.attention_gather_vmem,
            host_scatter=host_scatter,
            bf16_host=bf16_host,
        )

    pl.run_scoped(
        project_output,
        tpu.VMEM((batch_size, 3584 if batch_size > 32 else 8192), jnp.float32),
    )


def _index_key(projected, normalization, epsilon):
    """Kimi-K3.1's index key: the LayerNorm (weight lanes 512:640 and bias
    640:768 of the key-value normalization row) of the key projection, in
    FP32, rounded to BF16."""
    key = projected.astype(jnp.float32)
    mean = jnp.mean(key, axis=1, keepdims=True)
    centered = key - mean
    variance = jnp.mean(centered * centered, axis=1, keepdims=True)
    return (centered * jax.lax.rsqrt(variance + epsilon) * normalization[:, 512:640]
            + normalization[:, 640:768]).astype(jnp.bfloat16)


def mla_dcp_shards(
    position_ref: TensorLike,  # [rows]
    hidden_ref: TensorLike,  # [rows, hidden_size]
    new_key_ref: TensorLike,  # [rows, padded_head_count, 256]
    new_value_ref: TensorLike,  # [rows, padded_head_count, 128]
    attended_out: TensorLike,  # [shards, rows, 384]
    *,
    weights: MultiHeadLatentAttentionWeights,
    streams: dict,
    communication_workspace: AttentionCommunicationWorkspace,
    dcp,
    epsilon: float = 1e-5,
    sequence_rows: int = 1,
    index: dsa_decode.IndexScratch | None = None,
    early_fields: bool = False,
    live_ref: TensorLike | None = None,
    output_after_select: bool = False,
    hand_out: Callable[[], None] | None = None,
) -> None:
    """One MLA layer of attention DP under DCP: the rank's held TP32 shards
    (3 heads each) attend in one ``mla_dcp.DcpAttention`` call over the DP
    group's latent pages, so a page is read once for every held head.
    ``sequence_rows`` as in :func:`mla`, over the group's rows.

    The q/kv latents are computed once; each shard's queries come from its
    chunk of the query-up stream and are absorbed with its W_UK columns (the
    key-value-up stream holds every shard); the output gates are projected
    in the attention's ``between`` (``mla_dcp.DcpAttention.attend``). W_UV and the gate leave each shard's
    gated attention in ``attended_out[shard]`` for the caller's output
    projection. The new latent row is handed out through ``new_key_ref``
    rows 0..2 as in :func:`mla`.

    Kimi-K3.1 (``index``): each held shard's query-up block carries its
    index-query head (columns 768:896), and the key-value normalization row
    the shards' ``weights_proj`` rows after its norms (shard ``k`` from lane
    ``768 + k * hidden``), so the rank sends both heads' fields
    (``dsa_decode.IndexScorer`` with ``heads`` = shards) and the indexer
    scores and selects the group's rows over the DP group's DCP group. The
    new token's encoded index key is handed out in ``new_value_ref`` rows 0
    and 1 as in :func:`mla`. ``early_fields`` (fields on their own all-gather):
    the shards' query-up dots run before the kv-down dot and the fields leave
    after them. ``live_ref`` (the batch's serving slots, nonzero for a request):
    the group's padding rows read no pages and chunks after its last live row are
    skipped (``mla_dcp.DcpAttention.live_ref``). ``output_after_select``: the
    output projection's copy starts after the select, whose scores overlay it
    (``_dsa_layout``'s ``scores_over_output``). ``hand_out`` starts the new rows'
    copies out once ``new_key_ref`` and ``new_value_ref`` are final, so they
    cross under the attention."""
    index_keys = weights.index_key_projection is not None
    if index_keys != (index is not None):
        raise ValueError("K3.1's DP layer takes its index scratch")
    if output_after_select and not index_keys:
        raise ValueError("output_after_select defers the output projection's copy past K3.1's select")
    rows = hidden_ref.shape[0]
    shards = attended_out.shape[0]
    up_stream = streams["key_value_up"]
    if up_stream.slots is not None or up_stream.chunks != shards:
        raise ValueError("DCP attention DP needs every shard's key-value-up columns resident")
    weight_copies = weights.make_projection_copies()
    guard = communication_workspace.reduction_phase[0] >= 0

    def start_copy(name):
        if name in streams:
            streams[name].start()
        else:
            getattr(weight_copies, name).start()

    for name in ("query_up", "key_value_up", "output_gate"):
        start_copy(name)
    dcp_skip = _config().dcp_skip
    if index is not None and sequence_rows > 1 and dcp[0].dtype != jnp.float8_e4m3fn:
        raise ValueError("K3.1's verify rows attend cached FP8 sequences only")
    # Kimi-K3.1's verify rows each attend their own selection, earlier verify tokens included (as at DP1).
    dcp_attention = mla_dcp.DcpAttention(*dcp, position_ref, rows, skip=dcp_skip, heads=3 * shards,
                                         gather=index is not None and index.gather is not None,
                                         sequence_rows=sequence_rows,
                                         cache_verify_rows=index is not None and sequence_rows > 1,
                                         live_ref=None if live_ref is None else
                                         [live_ref[dcp[0].table_row(row)] for row in range(rows)])
    dcp_attention.query_relay = _query_relay(index is not None, rows, sequence_rows)
    dcp_attention.combine_columns = _combine_columns(index is not None, rows, sequence_rows, dcp[0].dtype)
    dcp_attention.prime()
    scorer, ring_in_attention = None, False
    if index is not None:
        scorer = dsa_decode.IndexScorer(
            index, position_ref=position_ref, batch=rows,
            active=dsa_decode.scores_needed(position_ref, rows), table_ref=dcp[0].table_ref,
            pages=dcp[0].pages, layer=dcp[0].layer, page_tokens=dcp[0].page_tokens, group=dcp[0].group,
            global_pages=dcp[0].global_pages, owner=dcp_attention.owner, slots=dcp_attention.slots,
            uint8_packets=dcp[1].gathered.dtype == jnp.uint8, new_value_ref=new_value_ref,
            counts=[dcp_attention.counts[b] if b % sequence_rows == 0 else 0 for b in range(rows)],
            member=dcp_attention.member, base=dcp_attention.base, skip=dcp_skip, scope=_phase,
            sequence_rows=sequence_rows, heads=shards, table_row=dcp[0].table_row)
        local_tokens = index.tokens
        # One select per score-and-select pass (dsa_decode.select_rows): the group's rows, or each half.
        passes = index.select if isinstance(index.select, tuple) else (index.select,)
        pass_rows = rows // len(passes)
        form = dsa_select.select_form(pass_rows, local_tokens, len(passes), sequence_rows,
                                      seeded=index.seeds is not None)
        # This MLA layer's row of the seeds (dsa_select.SelectForm.seeded).
        seeds = tuple(ref.at[pl.ds(dcp[0].layer, 1)] for ref in index.seeds) if form.seeded else None
        selections = [dsa_select.TopkSelect(
            scratch, batch=pass_rows, local_tokens=local_tokens,
            position_ref=position_ref if len(passes) == 1 else position_ref.at[pl.ds(g * pass_rows, pass_rows)],
            owner=dcp_attention.owner, member=dcp_attention.member, base=dcp_attention.base, group=dcp[0].group,
            page_tokens=dcp[0].page_tokens, form=form, skip=dcp_skip, scope=_phase, seeds=seeds, pass_index=g)
            for g, scratch in enumerate(passes)]
        scorer.selection = selections[0] if len(selections) == 1 else selections
        dcp_attention.index = scorer
        if output_after_select:
            scorer.after_select = lambda: pl.when(guard)(lambda: start_copy("output"))
        ring_in_attention = dsa_decode.ring_in_attention(rows, local_tokens, sequence_rows)
        if not ring_in_attention:
            scorer.prime()

    def set_fields(scorer, index_queries):
        hidden = hidden_ref.shape[1]
        v_projections = [
            dsa_decode.row_dot(
                hidden_ref if _vmem_profile() else hidden_ref[...],
                weights.key_value_normalization.at[:, pl.ds(dsa.INDEX_ROW_LANE + k * hidden, hidden)]
                if _vmem_profile() else weights.key_value_normalization[
                    :, dsa.INDEX_ROW_LANE + k * hidden:dsa.INDEX_ROW_LANE + (k + 1) * hidden],
                loop=_vmem_profile())
            for k in range(shards)]
        fields = [dsa_decode.query_fields(q, v) for q, v in zip(index_queries, v_projections, strict=True)]
        scorer.set_fields(*(list(part) for part in zip(*fields, strict=True)))

    scope = _phase_start("q6_mla_projections")
    if "query_down" in streams:
        query_latent = streams["query_down"].dot(hidden_ref[...], guard)
    else:
        weight_copies.query_down.wait()
        query_latent = _dot(hidden_ref[...], weights.query_down_projection_vmem[...])
    query_latent = query_latent.astype(jnp.bfloat16).astype(jnp.float32)

    # The pooled output projection (and K3.1's index-key projection) overwrite the q-down projection.
    @pl.when(guard)
    def start_output_projection_copy():
        if index_keys:
            weight_copies.index_key.start()
        if not output_after_select:
            start_copy("output")

    query_latent = (
        query_latent
        * jax.lax.rsqrt(jnp.mean(query_latent * query_latent, axis=1, keepdims=True) + epsilon)
        * weights.query_normalization[...]
    ).astype(jnp.bfloat16)
    shard_queries = None
    if early_fields and scorer is not None and not scorer.packet_fields:
        # The held shards' query-up dots first, so the index fields leave ahead of the kv-down dot.
        queries = [_shard_dot(streams["query_up"], query_latent, shard, guard).astype(jnp.bfloat16)
                   for shard in range(shards)]
        shard_queries = queries

        @pl.when(scorer.active)
        def send_fields_early(scorer=scorer, queries=queries):
            set_fields(scorer, [query[:, 768:896] for query in queries])
            scorer.send_fields()
    weight_copies.key_value_down.wait()
    compressed = _dot(hidden_ref[...], weights.key_value_down_projection_vmem[...]).astype(jnp.bfloat16)
    if scorer is not None and ring_in_attention:
        scorer.prime()  # the ring overlays the attention allocation, writable once both down dots are done
    key_value_latent = compressed[:, :512].astype(jnp.float32)
    key_value_latent = (
        key_value_latent
        * jax.lax.rsqrt(jnp.mean(key_value_latent * key_value_latent, axis=1, keepdims=True) + epsilon)
        * weights.key_value_normalization[:, :512]
    ).astype(jnp.bfloat16)
    new_latent = jnp.concatenate(
        (key_value_latent, compressed[:, 512:576], jnp.zeros((rows, 64), jnp.bfloat16)), axis=1
    )
    new_key_ref[:, 0] = new_latent[:, :256]
    new_key_ref[:, 1] = new_latent[:, 256:512]
    new_key_ref[:, 2] = jnp.concatenate((new_latent[:, 512:], jnp.zeros((rows, 128), jnp.bfloat16)), axis=1)
    new_value_ref[:, :3] = jnp.zeros((rows, 3, 128), jnp.bfloat16)
    if hand_out is not None and index is None:
        hand_out()
    up_stream.wait_all()
    scale = 192**-0.5
    absorbed = []
    index_queries = []
    for shard in range(shards):
        query = (shard_queries[shard] if shard_queries is not None
                 else _shard_dot(streams["query_up"], query_latent, shard, guard).astype(jnp.bfloat16))
        if index_keys:  # the shard's index-query head after its three heads' 768 columns
            query, index_query = query[:, :768], query[:, 768:896]
            index_queries.append(index_query)
        query = query.reshape(rows, 3, 256)
        up = up_stream.view(shard)  # [512, 768]: head h's key columns h*256 : +128, value +128 : +256
        for head in range(3):
            latent_query = jax.lax.dot_general(
                query[:, head, :128], up[:, head * 256 : head * 256 + 128],
                (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32,
            )
            absorbed.append(jnp.concatenate(
                (latent_query, query[:, head, 128:192].astype(jnp.float32), jnp.zeros((rows, 64), jnp.float32)),
                axis=1,
            ) * scale)

    def index_key():
        weight_copies.index_key.wait()
        projected = _dot(hidden_ref[...], weights.index_key_projection_vmem[...]).astype(jnp.bfloat16)
        codes, exponents = dsa_cache.index_key_rows(
            _index_key(projected, weights.key_value_normalization, epsilon))
        new_value_ref[:, 0] = codes
        new_value_ref[:, 1] = exponents

    if scorer is not None:
        @pl.when(scorer.active)
        def indexer():
            if shard_queries is None:
                set_fields(scorer, index_queries)
                if not scorer.packet_fields:
                    scorer.send_fields()
            index_key()  # the scorer reads the new token's key before the attention
            if hand_out is not None:
                hand_out()
            if scorer.s.debug is not None:
                scorer.s.debug[1]["query_latent"][pl.ds(0, rows)] = query_latent

    _phase_end(scope)
    scope = _phase_start("q7_mla_attend")
    debug_views = None if scorer is None or scorer.s.debug is None else scorer.s.debug[1]
    if debug_views is not None:  # copied out by scorer.write_debug; head 3 k + h is shard k's head h
        @pl.when(scorer.active)
        def stage_absorbed():
            for head, value in enumerate(absorbed):
                debug_views["absorbed"][head, pl.ds(0, rows)] = value

    def output_gates():
        for shard in range(shards):
            attended_out[shard] = _shard_dot(streams["output_gate"], hidden_ref[...], shard, guard).astype(
                jnp.bfloat16
            )

    def finish(merged, first):  # W_UV and the gate of merged rows first ..
        held = pl.ds(first, merged.shape[0])
        for shard in range(shards):
            up = up_stream.view(shard)
            outputs = []
            for head in range(3):
                latent = merged[:, 3 * shard + head]
                high = latent.astype(jnp.bfloat16)
                low = (latent - high.astype(jnp.float32)).astype(jnp.bfloat16)
                outputs.append(sum(
                    jax.lax.dot_general(part, up[:, head * 256 + 128 : head * 256 + 256],
                                        (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32)
                    for part in (high, low)
                ))
            attended_out[shard, held] = jnp.stack(outputs, axis=1).reshape(-1, 384).astype(
                jnp.bfloat16) * jax.nn.sigmoid(attended_out[shard, held].astype(jnp.float32)).astype(jnp.bfloat16)

    # The rows merged in the chunk loop finish while the last chunks' partials cross.
    finish_under_tail = debug_views is None and dcp_attention.finishes_under_tail()
    merged = dcp_attention.attend(
        jnp.stack(absorbed, axis=1), new_latent.astype(jnp.float32), dcp[0].layer % 2, between=output_gates,
        finish=finish if finish_under_tail else None,
    )
    if debug_views is not None:
        @pl.when(scorer.active)
        def stage_merged():
            for head in range(3 * shards):
                debug_views["merged"][head, pl.ds(0, rows)] = merged[:, head]

    if scorer is not None:
        @pl.when(jnp.logical_not(scorer.active))
        def late_index_key():  # a step that does not score keeps it here
            index_key()
            if hand_out is not None:
                hand_out()

        scorer.write_debug(hidden_ref, new_key_ref)
    if not finish_under_tail:
        finish(merged, 0)
    _phase_end(scope)


# At B4, scatter the projection rows and gather the completed output once.
# Keep all 16 BF16 rank-pair partials until the final FP32 sum: intermediate
# host sums can change long-context logits. The final gather has private
# persistent storage so adjacent phases cannot overwrite unread packets.
B4_ATTENTION_GATHER = _config().b4_attention_gather
ATTENTION_OUTPUT_ONE_HOP_ROWS = _config().attention_output_one_hop_rows
ATTENTION_OUTPUT_BF16_HOST_ROWS = _config().attention_output_bf16_host_rows
KDA_ROLLED_SHARD_ROWS = _config().kda_rolled_shard_rows
KDA_ROLLED_CHUNK_ROWS = _config().kda_rolled_chunk_rows


def _project_attention_2d(
    attended, weight, out, comm, local, host_reduction, feature_backing,
    output_backing,
    sends, recvs, phase, dot, *, token_scatter_output=False, weight_stream=None,
    staging=None, gather_wire=None, host_scatter=False, after_weights=None, bf16_host=False,
):
    """``weight_stream`` (optional) is a row ChunkedWeightStream of ``weight``
    whose positions 0 and 1 are this rank's and its pair peer's feature rows.
    ``host_scatter``: the cross-host stage reduce-scatters the pair's rows in
    FP32 and all-gathers the BF16 sums, the same sums as the all-reduce.
    ``bf16_host``: the cross-host all-reduce sends each host's FP32 sum in BF16
    and adds the four rounded sums in FP32."""
    rank=jax.lax.axis_index('tp');slot=phase[0]%2
    batch_size=attended.shape[0]
    ordered_full_output = (
        B4_ATTENTION_GATHER and batch_size == 4 and not token_scatter_output
    )
    width=attended.shape[-1];g=weight.shape[0]//width
    assert g==2
    assert 1 <= batch_size <= MAX_BATCH and out.shape[0]==batch_size and comm.shape[0]==batch_size
    h=out.shape[-1];half=h//g;nr=32//g
    def compute(features,output):
        view=features.at[:,pl.ds((rank%g)*width,width)]
        view[...] = attended
        for offset in range(g-1,0,-1):
            tpu.make_async_remote_copy(view,view,sends.at[10+slot],recvs.at[10+slot],device_id=(rank^offset,),device_id_type=pl.DeviceIdType.MESH).start()
        comm[...] = jnp.zeros(comm.shape,jnp.float32)
        if weight_stream is None:
            own_weight = weight[pl.ds((rank%2)*width,width),:]
        else:
            weight_stream.wait(0)
            own_weight = weight_stream.view(0)[...]
        comm[:,:half] = dot(attended,own_weight)
        if weight_stream is not None:
            weight_stream.release(0, phase[0] >= 0)
        count=features.at[:,: (g-1)*width]
        tpu.make_async_copy(count,count,sends.at[10+slot]).wait()
        tpu.make_async_copy(count,count,recvs.at[10+slot]).wait()
        peer_lane=(rank%2)^1
        if weight_stream is None:
            peer_weight = weight[pl.ds(peer_lane*width,width),:]
        else:
            weight_stream.wait(1)
            peer_weight = weight_stream.view(1)[...]
        comm[:,:half] += dot(features[:,pl.ds(peer_lane*width,width)],peer_weight)
        if after_weights is not None:
            after_weights()
        if token_scatter_output or ordered_full_output:
            assert batch_size in (4, *SCATTER_BATCHES)
            tokens_per_pair = batch_size // 4
            payload_rows = tokens_per_pair * half // 128
            host = rank // 8
            pair = (rank % 8) // 2
            parity = rank % 2

            # Reuse attention/MoE communication storage after the input gather.
            # Keep each asynchronous role in a distinct physical lane. This
            # prevents the compiler from reusing aliased transformed refs
            # before every remote send has retired.
            assert staging is not None or 2 * local.shape[1] >= 4 * payload_rows, "wide reduction rows too small for the payloads"
            local_send = (local.at[0].bitcast(jnp.bfloat16) if staging is None else staging.at[0]).at[
                pl.ds(0, 4 * payload_rows), :
            ].reshape(4, payload_rows, 128)
            local_receive = (local.at[1].bitcast(jnp.bfloat16) if staging is None else staging.at[1]).at[
                pl.ds(0, 4 * payload_rows), :
            ].reshape(
                4, payload_rows, 128
            )
            # ``output`` is backed by a native 16-row allocation; only the
            # rows owned by this local pair are live during the reduction.
            owned_output = _bf16_rows_view(
                output_backing, tokens_per_pair, h
            )
            for target_pair in range(4):
                if tokens_per_pair == 1:
                    partial = comm[target_pair, :half][None, :]
                else:
                    partial = comm[
                        pl.ds(target_pair * tokens_per_pair, tokens_per_pair),
                        :half,
                    ]
                local_send[target_pair] = partial.astype(
                    jnp.bfloat16
                ).reshape(payload_rows, 128)
            local_receive[pair] = local_send[pair]
            local_copies = []
            for offset in range(3, 0, -1):
                target_pair = pair ^ offset
                copy = tpu.make_async_remote_copy(
                    local_send.at[target_pair],
                    local_receive.at[pair],
                    sends.at[offset - 1],
                    recvs.at[offset - 1],
                    device_id=(rank ^ (2 * offset),),
                    device_id_type=pl.DeviceIdType.MESH,
                )
                copy.start()
                local_copies.append(copy)
            for copy in local_copies:
                copy.wait()

            if ordered_full_output:
                # Host h owns rank-pair lanes 4*h .. 4*h+3. Transport those
                # unreduced partials without changing their reduction order.
                host_wire_rows = 4 * payload_rows
                assert host_wire_rows <= 2 * host_reduction.shape[1]
                host_receive = host_reduction.bitcast(jnp.bfloat16).at[
                    :, pl.ds(0, host_wire_rows), :
                ]
                host_receive[host] = local_receive[...].reshape(host_wire_rows, 128)
            else:
                local_sum = jnp.sum(
                    local_receive[...].astype(jnp.float32), axis=0
                )
                # The caller supplies the four-lane FP32 host workspace
                # used by MoE after attention.
                host_receive = (host_reduction.bitcast(jnp.bfloat16) if bf16_host else host_reduction).at[
                    :, pl.ds(0, payload_rows), :
                ]
                host_receive[host] = local_sum.astype(host_receive.dtype)
            quarter = payload_rows // 4
            host_copies = []
            for offset in range(3, 0, -1):
                if host_scatter:
                    host_view = host_receive.at[host, pl.ds((host ^ offset) * quarter, quarter)]
                else:
                    host_view = host_receive.at[host]
                copy = tpu.make_async_remote_copy(
                    host_view,
                    host_view,
                    sends.at[3 + offset - 1],
                    recvs.at[3 + offset - 1],
                    device_id=(rank ^ (8 * offset),),
                    device_id_type=pl.DeviceIdType.MESH,
                )
                copy.start()
                host_copies.append(copy)
            for copy in host_copies:
                copy.wait()

            if ordered_full_output:
                rank_partials = host_receive[...].reshape(
                    16, payload_rows, 128
                ).astype(jnp.float32)
                reduced_half = jnp.sum(rank_partials, axis=0).astype(jnp.bfloat16)
            elif not host_scatter:
                reduced_half = jnp.sum(host_receive[...].astype(jnp.float32), axis=0).astype(
                    jnp.bfloat16
                )
            pair_send = local.at[2].bitcast(jnp.bfloat16).at[
                pl.ds(0, payload_rows), :
            ]
            pair_receive = local.at[3].bitcast(jnp.bfloat16).at[
                pl.ds(0, payload_rows), :
            ]
            if host_scatter:
                assert not ordered_full_output and quarter % 8 == 0
                own_rows = pl.ds(host * quarter, quarter)
                own_sum = jnp.sum(host_receive[:, own_rows, :], axis=0)
                if quarter % 16 == 0:
                    pair_send[own_rows, :] = own_sum.astype(jnp.bfloat16)
                    gather_view = pair_send.at[own_rows]
                else:
                    host_receive[host, own_rows, :] = own_sum
                    gather_view = host_receive.at[host, own_rows]
                gather_copies = []
                for offset in range(3, 0, -1):
                    copy = tpu.make_async_remote_copy(
                        gather_view,
                        gather_view,
                        sends.at[12],
                        recvs.at[12],
                        device_id=(rank ^ (8 * offset),),
                        device_id_type=pl.DeviceIdType.MESH,
                    )
                    copy.start()
                    gather_copies.append(copy)
                for copy in gather_copies:
                    copy.wait()
                if quarter % 16:
                    pair_send[...] = jnp.concatenate(
                        [host_receive[q, pl.ds(q * quarter, quarter), :] for q in range(4)],
                        axis=0,
                    ).astype(jnp.bfloat16)
            else:
                pair_send[...] = reduced_half
            pair_copy = tpu.make_async_remote_copy(
                pair_send,
                pair_receive,
                sends.at[6],
                recvs.at[6],
                device_id=(rank ^ 1,),
                device_id_type=pl.DeviceIdType.MESH,
            )
            pair_copy.start()
            pair_copy.wait()
            sent_half = pair_send[...].reshape(tokens_per_pair, half)
            received_half = pair_receive[...].reshape(tokens_per_pair, half)
            owned_output[:, :half] = jnp.where(
                parity == 0, sent_half, received_half
            )
            owned_output[:, half:] = jnp.where(
                parity == 0, received_half, sent_half
            )
            if ordered_full_output:
                # Full-batch rows for residual mixing and MoE; the packets are
                # private since peers may be a phase apart.
                assert gather_wire is not None
                _gather_local_pair_rows(
                    owned_output, out, sends, recvs, gather_wire, owners=4
                )
        else:
            rows=((half+255)//256)*2;payload=rows//2
            batched_payload=batch_size*payload
            receive=local.reshape(nr,local.shape[1]*8//nr,128)
            assert batched_payload<=receive.shape[1]
            bits=tpu.bitcast(comm[:,:rows*128].reshape(batch_size*rows,128).astype(jnp.bfloat16),jnp.uint32)
            receive[rank//g,:batched_payload,:] = jax.lax.bitcast_convert_type(bits,jnp.float32)
            view=receive.at[rank//g,:batched_payload,:]
            for offset in range(nr-1,0,-1):
                tpu.make_async_remote_copy(view,view,sends.at[14+slot],recvs.at[14+slot],device_id=(rank^(g*offset),),device_id_type=pl.DeviceIdType.MESH).start()
            count=receive.at[:nr-1,:batched_payload,:]
            tpu.make_async_copy(count,count,sends.at[14+slot]).wait()
            tpu.make_async_copy(count,count,recvs.at[14+slot]).wait()
            values=tpu.bitcast(jax.lax.bitcast_convert_type(receive[:,:batched_payload,:],jnp.uint32),jnp.bfloat16).astype(jnp.float32)
            comm[:,:rows*128] = jnp.sum(values,axis=0).reshape(batch_size,rows*128)
            view=output.at[:,pl.ds((rank%g)*half,half)]
            view[...] = comm[:,:half].astype(jnp.bfloat16)
            for offset in range(g-1,0,-1):
                tpu.make_async_remote_copy(view,view,sends.at[12+slot],recvs.at[12+slot],device_id=(rank^offset,),device_id_type=pl.DeviceIdType.MESH).start()
            count=output.at[:,: (g-1)*half]
            tpu.make_async_copy(count,count,sends.at[12+slot]).wait()
            tpu.make_async_copy(count,count,recvs.at[12+slot]).wait()
            out[...] = output[...]
        phase[0]+=1
    # Persistent addresses cannot alias preceding MoE temporaries on a slow peer.
    # Reserve 16x1024 BF16 for features and 16x7168 for outputs, including
    # native row padding. Total physical storage is exactly 256 KiB.
    assert g*width<=1024 and h==7168
    feature_store=_bf16_rows_view(feature_backing,batch_size,1024)
    output_store=_bf16_rows_view(output_backing,batch_size,7168)
    compute(feature_store.at[:,:g*width],output_store)


def _aux_rows_copies(rows, aux, own_rows, semaphores, cross_peer=16):
    """The DSpark aux capture's copies of this rank's held rows (``rows`` [held, hidden], the DP2 attention's residual)
    into ``aux`` [batch, hidden] on every rank of its host's half of both DP groups, at the rows the MoE-input gather
    puts them (``_gather_dp_moe_rows``' ``out``): (remote copies, own copy). Whole-tile own rows (``own_rows`` of a lane,
    a multiple of 16) go from their own core to all 16 ranks; else each core sends every held row to the 8 ranks of its
    lane. As many copies arrive at each rank as it sends. ``semaphores``: (send, receive, own). The other group's copies
    go to rank ^ ``cross_peer`` ^ (2 k) (16 or MOE_ROWS_CROSS_PEER: both hold the same rows)."""
    rank = jax.lax.axis_index("tp")
    group, pair, lane = rank // 16, (rank % 8) // 2, rank % 2
    held = rows.shape[0]
    first = (pair * 2 + group) * held
    lanes = 2 if own_rows % 16 == 0 else 1
    if lanes == 2:
        rows = rows.at[pl.ds(pl.multiple_of(lane * own_rows, 16), own_rows)]
        first += lane * own_rows
    # Two- and four-row owners (B2x8..B8x4) start on whole BF16 sublane rows of the aux output, not on whole tiles.
    destination = aux.at[pl.ds(pl.multiple_of(first, math.gcd(held, 16)), rows.shape[0])]
    send, receive, own = semaphores
    remote = [
        tpu.make_async_remote_copy(rows, destination, send, receive, device_id=(rank ^ (cross_peer * o) ^ (2 * k) ^ m,),
                                   device_id_type=pl.DeviceIdType.MESH)
        for o in range(2) for k in range(4) for m in range(lanes) if o or k or m
    ]
    return remote, tpu.make_async_copy(rows, destination, own)


def _aux_own_rows_pieces(rows, aux, own_split, core):
    """The (source, destination) pieces of core ``core``'s own held rows (lane 0 the first ``own_split``, lane 1 the
    rest: ATTENTION_OUTPUT_OWN_ROWS_SHAPES) at this rank's place in ``aux`` (as ``_aux_rows_copies``): whole BF16 sublane
    rows that start on a multiple of the piece at every owner's rows."""
    rank = jax.lax.axis_index("tp")
    held = rows.shape[0]
    first = ((rank % 8) // 2 * 2 + rank // 16) * held
    piece = math.gcd(held, own_split, 8)
    spans = ((0, own_split), (own_split, held))
    return [(rows.at[pl.ds(start, piece)], aux.at[pl.ds(pl.multiple_of(first + start, piece), piece)])
            for start in range(*spans[core], piece)]


def _aux_own_rows_copies(rows, aux, own_split, lane, semaphores, cross_peer=16, arrivals=False):
    """``_aux_rows_copies`` where each core keeps only its own held rows current: on core ``lane`` (static), the copies
    of its own pieces (``_aux_own_rows_pieces``) to all 16 ranks: (remote copies, own copies). ``arrivals``: instead,
    the copies that arrive at this rank (the two lanes' rows can differ in count)."""
    rank = jax.lax.axis_index("tp")
    send, receive, own = semaphores
    pieces = [_aux_own_rows_pieces(rows, aux, own_split, core) if arrivals or core == lane else None
              for core in range(2)]

    def copies(core, offset):
        return [tpu.make_async_remote_copy(source, destination, send, receive, device_id=(rank ^ offset,),
                                           device_id_type=pl.DeviceIdType.MESH)
                for source, destination in pieces[core]]

    peers = [(cross_peer * o) ^ (2 * k) ^ m for o in range(2) for k in range(4) for m in range(2) if o or k or m]
    if arrivals:
        # Rank ^ offset (lane ^ (offset % 2)) sends this rank its own pieces.
        return [copy for offset in peers for copy in copies(lane ^ (offset % 2), offset)]
    return ([copy for offset in peers for copy in copies(lane, offset)],
            [tpu.make_async_copy(source, destination, own) for source, destination in pieces[lane]])


def _own_residual_rows_copy(residual, spare, held_rows, own_lane, own_rows, semaphores):
    """The copy of own lane ``own_lane``'s residual rows (the whole 16-row BF16 tiles of ``residual`` that hold them)
    to the other core: into its ``residual`` when they are whole tiles, else into the same tiles of its ``spare``
    rows after its ``held_rows``, where it takes its other lane's rows; ``semaphores``: (send, receive)."""
    first = own_lane * own_rows // 16 * 16
    count = -(-(own_lane + 1) * own_rows // 16) * 16 - first
    if own_rows % 16 == 0:
        destination = residual.at[pl.ds(first, count)]
    else:
        assert spare.shape[0] >= 2 * held_rows and held_rows % 16 == 0
        destination = spare.at[pl.ds(held_rows + first, count)]
    return tpu.make_async_remote_copy(
        residual.at[pl.ds(first, count)], destination, *semaphores,
        device_id=(jax.lax.axis_index("tp") ^ 1,), device_id_type=pl.DeviceIdType.MESH,
    )


def _project_attention_dp(
    attended, weight, out, comm, local, host_reduction, feature_backing,
    sends, recvs, phase, dot, *, weight_stream=None, staging=None, owners=4, one_hop_rows=(),
    bf16_host_rows=(), pair_lanes=None, single_owner=False, column_parts=False, chunk_semaphores=(),
    column_chunks=False, column_part_count=ATTENTION_OUTPUT_COLUMN_PARTS, part_semaphores=None,
    defer_send_waits=False, tail_parts=0, after_first_rows=None, peer_by_part=False, own_split=None,
    after_weights=None, row_parts=None,
):
    """Project DP2/TP16 or DP4/TP8 attention back to DP row ownership.

    ``attended`` [dp, 4r, 384] holds each logical TP32 head shard for the
    DP group's rows. The projection first reduces over four local rank
    pairs; DP2 also reduces over its second host. Rank pairs assemble the
    hidden dimension, so ``out`` [r, 7168] holds this rank pair's r rows of
    its DP group.
    With one row owner (DP2 B2/B4, ``attended`` [2, r, 384]) each pair's
    partial of its group's r rows goes to the 15 same-lane ranks of both
    groups in one hop, so ``out`` [2r, 7168] is the whole batch on every rank.
    Output weight chunks are all own-lane shard halves, then peer halves.
    ``single_owner`` (DP2, staged): each rank owns half of its pair's r rows,
    lane l rows l * r / 2 .. (l + 1) * r / 2 - 1, and gets them whole: the
    local reduce-scatter sends every rank its rows of this rank's column half,
    so no pair exchange follows. Only ``out``'s own rows are written.
    ``own_split`` (single_owner, two hops): lane 0 owns the pair's first
    ``own_split`` rows and lane 1 the rest (default: half each), see
    :func:`_reduce_attention_output_to_uneven_own_rows`.
    ``column_parts`` (DP2, four owners, staged; BF16 host wire at ``bf16_host_rows``, else FP32): the reduction after the products is
    :func:`_reduce_attention_output_in_parts` in ``column_part_count`` parts (``part_semaphores``: its own parts'),
    with ``tail_parts`` and ``after_first_rows`` as there; ``peer_by_part``: the peer shards' products are taken there,
    part by part (its ``project_tiles``), or with ``column_chunks`` chunk by chunk.
    ``chunk_semaphores`` (single_owner, two hops): (send, receive) of each chunk after the first; the
    reduce-scatter and host exchange then run chunk by chunk, each chunk's host exchange under the next's arrival.
    ``column_chunks`` (with ``chunk_semaphores``): the chunks are column chunks, the wires hold the own rows'
    128-column blocks block by block, and the last peer shard's product (with ``peer_by_part`` both's) is taken
    chunk by chunk, each chunk's columns projected while the chunk before it crosses. ``defer_send_waits`` (column parts, or ``chunk_semaphores``):
    each hop's sum waits only for its receives, and this rank's sends are waited for once ``out`` is stored.
    ``after_weights`` (optional) runs once the last product has read the weights: before the reduction's exchanges, or
    with ``peer_by_part`` after the last part's products.
    ``row_parts`` (single_owner, two hops, an :class:`_OwnRowPartsReduction`): only start its reduction; the caller
    finishes each part.
    """
    rank = jax.lax.axis_index("tp")
    slot = phase[0] % 2
    shards, rows, width = attended.shape
    hidden = out.shape[-1]
    half = hidden // 2
    assert shards in (2, 4) and owners in (1, 4) and rows % owners == 0
    assert owners == 4 or shards == 2
    lane, pair, host = rank % 2, (rank % 8) // 2, rank // 8
    rows_per_pair = rows // owners
    assert weight_stream is not None or weight.shape == (shards * 2 * width, half)
    assert not defer_send_waits or column_parts or (single_owner and chunk_semaphores and rows not in one_hop_rows)
    assert not tail_parts or column_parts
    # The chunked single-owner form projects the last peer shard (``peer_by_part``: both) chunk by chunk.
    last_by_chunks = single_owner and column_chunks and rows not in one_hop_rows
    assert not peer_by_part or column_parts or last_by_chunks
    guard = phase[0] >= 0

    def weight_rows(position):
        shard, peer = position % shards, position // shards
        if weight_stream is not None:
            weight_stream.wait(position)
            return weight_stream.view(position)[...]
        return weight[pl.ds((shard * 2 + (lane ^ peer)) * width, width), :]

    def weight_columns(position, columns):
        """Columns of an already waited position."""
        shard, peer = position % shards, position // shards
        if weight_stream is not None:
            return weight_stream.view(position)[:, columns]
        return weight[pl.ds((shard * 2 + (lane ^ peer)) * width, width), columns]

    features = _bf16_rows_view(feature_backing, rows, feature_backing.shape[-1])
    assert features.shape[-1] >= 2 * width * shards
    for shard in range(shards):
        view = features.at[:, pl.ds(shard * 2 * width + lane * width, width)]
        view[...] = attended[shard]
        tpu.make_async_remote_copy(
            view, view, sends.at[10 + slot], recvs.at[10 + slot],
            device_id=(rank ^ 1,), device_id_type=pl.DeviceIdType.MESH,
        ).start()
    comm[...] = jnp.zeros(comm.shape, jnp.float32)
    for shard in range(shards):
        comm[:, :half] += dot(attended[shard], weight_rows(shard))
        if weight_stream is not None:
            weight_stream.release(shard, guard)
    received = features.at[:, pl.ds(0, shards * width)]
    tpu.make_async_copy(received, received, sends.at[10 + slot]).wait()
    tpu.make_async_copy(received, received, recvs.at[10 + slot]).wait()
    peer_lane = lane ^ 1
    chunked_shards = shards if peer_by_part else 1 if last_by_chunks else 0
    for shard in range(shards - chunked_shards):
        peer_features = features[:, pl.ds(shard * 2 * width + peer_lane * width, width)]
        comm[:, :half] += dot(peer_features, weight_rows(shards + shard))
        if weight_stream is not None:
            weight_stream.release(shards + shard, guard)
    project_tiles = None
    if peer_by_part and column_parts:
        if weight_stream is not None:
            # Both peer positions are waited for before either is released.
            assert weight_stream.depth >= shards
            for shard in range(shards):
                weight_stream.wait(shards + shard)

        def project_tiles(tiles):
            """Add the peer shards' products to column tiles ``tiles`` (whole 256-column blocks), shard by shard."""
            # Only whole 256-column blocks keep the whole product's MXU passes.
            assert tiles.start % 2 == 0 and tiles.stop % 2 == 0
            columns = pl.ds(128 * tiles.start, 128 * len(tiles))
            for shard in range(shards):
                peer_features = features[:, pl.ds(shard * 2 * width + peer_lane * width, width)]
                comm[:, columns] += dot(peer_features, weight_columns(shards + shard, columns))
            if tiles.stop == half // 128:  # the last tiles: the weights are read
                if weight_stream is not None:
                    for shard in range(shards):
                        weight_stream.release(shards + shard, guard)
                if after_weights is not None:
                    after_weights()
    if after_weights is not None and project_tiles is None:
        assert not last_by_chunks, "after_weights: the chunked form reads the last weights under its reduction"
        after_weights()
    if row_parts is not None:
        assert single_owner and owners == 4 and shards == 2 and rows not in one_hop_rows and not last_by_chunks
        assert own_split in (None, row_parts.own_split) and rows_per_pair == row_parts.rows_per_pair
        assert (rows in bf16_host_rows) == row_parts.bf16_host
        row_parts.start(comm)
        phase[0] += 1
        return

    payload_rows = rows_per_pair * half // 128

    def store_own_rows(reduced, own, own_payload, column_blocks=False):
        # ``reduced``: the two column halves of the own rows, each on whole FP32 tiles; with ``column_blocks`` each
        # half's wire row own * b + i holds own row i's columns 128 b .. 128 b + 127 (else the rows in turn).
        half_stride = reduced.shape[0] // 2
        if column_blocks:
            row = jnp.concatenate([
                reduced[start + own * block : start + own * (block + 1)].astype(jnp.bfloat16)
                for start in (0, half_stride) for block in range(half // 128)
            ], axis=1)
        else:
            row = jnp.concatenate(
                (reduced[:own_payload].astype(jnp.bfloat16).reshape(own, half),
                 reduced[half_stride : half_stride + own_payload].astype(jnp.bfloat16).reshape(own, half)), axis=1,
            )
        assert out.shape == (rows_per_pair, hidden)
        for own_lane in range(2):
            @pl.when(lane == own_lane)
            def store_own(own_lane=own_lane):
                out[pl.ds(own_lane * own, own)] = row
        phase[0] += 1

    if column_parts:
        assert owners == 4 and shards == 2 and not single_owner and staging is not None
        _reduce_attention_output_in_parts(
            comm, out, local, host_reduction, staging, pair_lanes, sends, recvs, rows_per_pair,
            bf16_host=rows in bf16_host_rows, parts=column_part_count, part_semaphores=part_semaphores,
            defer_send_waits=defer_send_waits, tail_parts=tail_parts, after_first_rows=after_first_rows,
            project_tiles=project_tiles)
        phase[0] += 1
        return
    if single_owner and own_split not in (None, rows_per_pair // 2):
        assert owners == 4 and shards == 2 and staging is not None and rows not in one_hop_rows
        _reduce_attention_output_to_uneven_own_rows(
            comm, out, host_reduction, staging, sends, recvs, rows_per_pair, own_split, rows in bf16_host_rows)
        phase[0] += 1
        return
    if single_owner and rows in one_hop_rows:
        # One hop: every rank of the group gets its rows of each rank's column half; slot (source host in the group,
        # source lane = column half, source pair) on every owner, summed in the two-hop form's order.
        assert owners == 4 and shards == 2
        own = rows_per_pair // 2
        own_payload = own * half // 128
        slot_rows = _staging_slot_rows(own_payload)
        local_send = (local.at[0].bitcast(jnp.bfloat16) if staging is None else staging.at[0]).at[
            pl.ds(0, 8 * slot_rows), :
        ].reshape(8, slot_rows, 128)
        for target in range(8):
            target_pair, target_lane = divmod(target, 2)
            wire = comm[
                pl.ds(target_pair * rows_per_pair + target_lane * own, own), :half
            ].astype(jnp.bfloat16).reshape(own_payload, 128)
            if slot_rows != own_payload:
                wire = jnp.concatenate([wire, jnp.zeros((slot_rows - own_payload, 128), jnp.bfloat16)])
            local_send[target] = wire
        assert 8 * slot_rows <= 2 * host_reduction.shape[1]
        host_slots = host_reduction.bitcast(jnp.bfloat16)

        def partials(source_host, column_half):
            return host_slots.at[source_host].at[pl.ds(4 * column_half * slot_rows, 4 * slot_rows), :].reshape(
                4, slot_rows, 128)

        partials(host % 2, lane).at[pair][...] = local_send[2 * pair + lane]
        copies = []
        for offset in range(15, 0, -1):
            across, pair_offset, lane_offset = offset >> 3, (offset >> 1) & 3, offset & 1
            copy = tpu.make_async_remote_copy(
                local_send.at[2 * (pair ^ pair_offset) + (lane ^ lane_offset)], partials(host % 2, lane).at[pair],
                sends.at[0], recvs.at[0],
                device_id=(rank ^ offset,), device_id_type=pl.DeviceIdType.MESH,
            )
            copy.start()
            copies.append(copy)
        for copy in copies:
            copy.wait()
        bf16_host = rows in bf16_host_rows

        def host_sum(source_host, column_half):
            total = jnp.sum(partials(source_host, column_half)[...].astype(jnp.float32), axis=0)
            # At bf16_host_rows each host's sum is rounded to BF16 as the two-hop host wire rounds it.
            return total.astype(jnp.bfloat16).astype(jnp.float32) if bf16_host else total

        reduced = jnp.concatenate([
            (host_sum(0, column_half) + host_sum(1, column_half))[:own_payload]
            for column_half in range(2)
        ], axis=0)
        store_own_rows(reduced, own, own_payload)
        return
    if single_owner:
        assert owners == 4 and shards == 2 and staging is not None
        own = rows_per_pair // 2
        own_payload = own * half // 128
        slot_rows = _staging_slot_rows(own_payload)
        # Send slot 2 q + t: target rank (pair q, lane t)'s rows of this rank's column half. Receive slot 4 l + p:
        # source (pair p, lane l), i.e. column half l from pair p.
        send = staging.at[0].at[pl.ds(0, 8 * slot_rows), :].reshape(8, slot_rows, 128)
        receive = staging.at[1].at[pl.ds(0, 8 * slot_rows), :].reshape(8, slot_rows, 128)
        # column_chunks: the wires go in column blocks (store_own_rows): block stores (whole tiles at 16 own rows,
        # half tiles at 8), no row relayout.
        column_blocks = column_chunks
        assert not column_blocks or chunk_semaphores

        def stage_blocks(target, blocks):
            target_pair, target_lane = divmod(target, 2)
            for block in blocks:
                send.at[target][pl.ds(block * own, own)] = comm[
                    pl.ds(target_pair * rows_per_pair + target_lane * own, own), pl.ds(block * 128, 128)
                ].astype(jnp.bfloat16)

        assert column_blocks == last_by_chunks
        if not column_blocks:
            for target in range(8):
                target_pair, target_lane = divmod(target, 2)
                wire = comm[
                    pl.ds(target_pair * rows_per_pair + target_lane * own, own), :half
                ].astype(jnp.bfloat16).reshape(own_payload, 128)
                if slot_rows != own_payload:
                    wire = jnp.concatenate([wire, jnp.zeros((slot_rows - own_payload, 128), jnp.bfloat16)])
                send[target] = wire
            receive[4 * lane + pair] = send[2 * pair + lane]
        # Column halves on whole FP32 tiles of the host message; chunked, on whole slots (BF16 tiles).
        half_stride = slot_rows if chunk_semaphores else -(-own_payload // 8) * 8
        bf16_host = rows in bf16_host_rows
        host_receive = (host_reduction.bitcast(jnp.bfloat16) if bf16_host else host_reduction).at[
            :2, pl.ds(0, 2 * half_stride), :
        ]

        def reduce_scatter(payload=None, chunk_index=0):
            """Start the copies of rows ``payload`` (default: whole slots) of this rank's partials to the seven
            other local ranks."""
            copies = []
            for offset in range(7, 0, -1):
                pair_offset, lane_offset = offset >> 1, offset & 1
                if chunk_index:
                    semaphores = chunk_semaphores[chunk_index - 1]
                else:
                    # Both ranks of another chip share that chip's local reduce-scatter semaphore; the chip's other
                    # rank takes the pair exchange's.
                    semaphore = pair_offset - 1 if pair_offset else 6
                    semaphores = (sends.at[semaphore], recvs.at[semaphore])
                source = send.at[2 * (pair ^ pair_offset) + (lane ^ lane_offset)]
                destination = receive.at[4 * lane + pair]
                if payload is not None:
                    source, destination = source.at[payload], destination.at[payload]
                copy = tpu.make_async_remote_copy(
                    source, destination, *semaphores,
                    device_id=(rank ^ offset,), device_id_type=pl.DeviceIdType.MESH,
                )
                copy.start()
                copies.append(copy)
            return copies

        def exchange_host_rows(host_rows):
            copy = tpu.make_async_remote_copy(
                host_rows, host_rows, sends.at[3], recvs.at[3],
                device_id=(rank ^ 8,), device_id_type=pl.DeviceIdType.MESH,
            )
            copy.start()
            return copy

        if chunk_semaphores:
            chunks = 1 + len(chunk_semaphores)
            if column_chunks:
                # Chunks of whole 256-column blocks: a chunk's product with the last peer shard keeps the whole
                # product's MXU passes (tpu7x LLO: the same pops and adds per output tile; 896 columns split them).
                chunk_columns = _chunk_sizes(half, chunks, 256)
                first_blocks = [sum(chunk_columns[:index]) // 128 for index in range(chunks)]
                wire_chunks = [pl.ds(own * first, own * columns // 128)
                               for first, columns in zip(first_blocks, chunk_columns, strict=True)]
                assert half_stride == own_payload and all(own * columns // 128 % 16 == 0 for columns in chunk_columns)
                chunked = range(shards - chunked_shards, shards)
                if weight_stream is not None:
                    # Every chunked position is waited for before any is released.
                    assert weight_stream.depth >= chunked_shards
                    for shard in chunked:
                        weight_stream.wait(shards + shard)

                def project_chunk(index):
                    """Add the chunked peer shards' products to chunk ``index``'s columns and stage their wires."""
                    columns = pl.ds(first_blocks[index] * 128, chunk_columns[index])
                    for shard in chunked:
                        peer_features = features.at[:, pl.ds(shard * 2 * width + peer_lane * width, width)]
                        comm[:, columns] += dot(peer_features[...], weight_columns(shards + shard, columns))
                    blocks = range(first_blocks[index], first_blocks[index] + chunk_columns[index] // 128)
                    for target in range(8):
                        stage_blocks(target, blocks)
                    receive.at[4 * lane + pair][wire_chunks[index]] = send.at[2 * pair + lane][wire_chunks[index]]
            else:
                # Whole 16-row BF16 tiles of the wire, larger chunks first: elementwise sums, so any split is exact.
                sizes = _chunk_sizes(half_stride, chunks, 16)
                wire_chunks = [pl.ds(sum(sizes[:index]), size) for index, size in enumerate(sizes)]

                def project_chunk(index):
                    del index  # the wires are staged whole above

            host_copies = []
            deferred_sends = []
            project_chunk(0)
            pending = reduce_scatter(wire_chunks[0])
            for index in range(chunks):
                copies = pending
                if index + 1 < chunks:
                    # The next chunk is projected while this one's wires cross. It leaves once this one's sends are
                    # done, so this one gets the links first, or with ``defer_send_waits`` as soon as it is projected
                    # (project_chunk writes only its own chunk's wire rows); the waits stay exact because each chunk
                    # has its own semaphores.
                    project_chunk(index + 1)
                    if column_chunks and index + 2 == chunks and weight_stream is not None:
                        for shard in chunked:
                            weight_stream.release(shards + shard, guard)
                    if not defer_send_waits:
                        for copy in copies:
                            copy.wait_send()
                    pending = reduce_scatter(wire_chunks[index + 1], index + 1)
                for copy in copies:
                    copy.wait_recv()
                    if defer_send_waits:
                        deferred_sends.append(copy)
                    elif index + 1 == chunks:
                        copy.wait_send()
                wire = wire_chunks[index]
                for column_half in range(2):
                    host_rows = host_receive.at[host % 2].at[pl.ds(column_half * half_stride + wire.start, wire.size)]
                    host_rows[...] = jnp.sum(
                        receive[4 * column_half : 4 * column_half + 4, wire].astype(
                            jnp.float32), axis=0,
                    ).astype(host_receive.dtype)
                    host_copies.append(exchange_host_rows(host_rows))
            for copy in host_copies:
                if defer_send_waits:
                    copy.wait_recv()
                    deferred_sends.append(copy)
                else:
                    copy.wait()
        else:
            for copy in reduce_scatter():
                copy.wait()
            local_sum = jnp.concatenate(
                [jnp.sum(receive[4 * column_half : 4 * column_half + 4].astype(jnp.float32), axis=0)[:half_stride]
                 for column_half in range(2)],
                axis=0,
            )
            host_receive[host % 2] = local_sum.astype(host_receive.dtype)
            exchange_host_rows(host_receive.at[host % 2]).wait()
        host_sums = host_receive[...]
        reduced = jnp.sum(host_sums.astype(jnp.float32) if bf16_host else host_sums, axis=0)
        store_own_rows(reduced, own, own_payload, column_blocks)
        if chunk_semaphores and defer_send_waits:
            # No source of these sends (the staged wires, the own host sums) is rewritten above.
            for copy in deferred_sends:
                copy.wait_send()
        return
    column_blocks = False
    if owners == 1:
        # Every rank needs both groups' sums: this pair's partial goes to the
        # 15 same-lane ranks in one hop; each rank adds the pairs host by
        # host, then each group's two hosts.
        host_slots = host_reduction.bitcast(jnp.bfloat16)

        def pair_partials(source_host):
            return host_slots.at[source_host].at[pl.ds(0, 4 * payload_rows), :].reshape(
                4, payload_rows, 128
            )

        own_partial = pair_partials(host).at[pair]
        own_partial[...] = comm[:, :half].astype(jnp.bfloat16).reshape(payload_rows, 128)
        copies = []
        for offset in range(15, 0, -1):
            copy = tpu.make_async_remote_copy(
                own_partial, own_partial, sends.at[12], recvs.at[12],
                device_id=(rank ^ (2 * offset),), device_id_type=pl.DeviceIdType.MESH,
            )
            copy.start()
            copies.append(copy)
        for copy in copies:
            copy.wait()
        host_sums = [
            jnp.sum(pair_partials(source_host)[...].astype(jnp.float32), axis=0)
            for source_host in range(4)
        ]
        reduced_half = jnp.concatenate(
            [host_sums[2 * group] + host_sums[2 * group + 1] for group in range(2)], axis=0,
        ).astype(jnp.bfloat16)
        payload_rows *= 2
        rows_per_pair *= 2
    else:
        # Reduce-scatter the group's rows: pair q of each local host owns rows
        # q * r .. q * r + r - 1. Staged slots are whole 16-row BF16 tiles
        # (DP4 B96's six rows per pair are 168 payload rows).
        slot_rows = payload_rows if staging is None else _staging_slot_rows(payload_rows)
        one_hop = shards == 2 and rows in one_hop_rows
        local_send = (local.at[0].bitcast(jnp.bfloat16) if staging is None else staging.at[0]).at[
            pl.ds(0, 4 * slot_rows), :
        ].reshape(4, slot_rows, 128)
        local_receive = (local.at[1].bitcast(jnp.bfloat16) if staging is None else staging.at[1]).at[
            pl.ds(0, 4 * slot_rows), :
        ].reshape(4, slot_rows, 128)
        # Whole-tile pair rows go in 128-column blocks (wire row r * b + i holds row i's block b), staged and read
        # back by tile copies rather than the row-major flatten's sublane relayout. The sums are elementwise.
        column_blocks = rows_per_pair % 16 == 0
        for target_pair in range(4):
            if column_blocks:
                for block in range(half // 128):
                    local_send.at[target_pair][pl.ds(block * rows_per_pair, rows_per_pair)] = comm[
                        pl.ds(target_pair * rows_per_pair, rows_per_pair), pl.ds(block * 128, 128)
                    ].astype(jnp.bfloat16)
                continue
            wire = comm[
                pl.ds(target_pair * rows_per_pair if owners == 4 else 0, rows_per_pair), :half
            ].astype(jnp.bfloat16).reshape(payload_rows, 128)
            if slot_rows != payload_rows:
                wire = jnp.concatenate(
                    [wire, jnp.zeros((slot_rows - payload_rows, 128), jnp.bfloat16)])
            local_send[target_pair] = wire
        if one_hop:
            # Slot (the source's host in the group, source pair) on every owner: the two hops' sums in their order.
            assert 4 * slot_rows <= 2 * host_reduction.shape[1]
            host_slots = host_reduction.bitcast(jnp.bfloat16)

            def pair_partials(source_host):
                return host_slots.at[source_host].at[pl.ds(0, 4 * slot_rows), :].reshape(4, slot_rows, 128)

            own_partial = pair_partials(host % 2).at[pair]
            own_partial[...] = local_send[pair]
            copies = []
            for peer_offset in range(7, 0, -1):
                pair_offset, across = peer_offset & 3, peer_offset >> 2
                copy = tpu.make_async_remote_copy(
                    local_send.at[pair ^ pair_offset], own_partial, sends.at[0], recvs.at[0],
                    device_id=(rank ^ (2 * pair_offset) ^ (8 * across),), device_id_type=pl.DeviceIdType.MESH,
                )
                copy.start()
                copies.append(copy)
            for copy in copies:
                copy.wait()
            # At bf16_host_rows each host's sum is rounded to BF16 as the two-hop form's wire rounds it.
            bf16_host = rows in bf16_host_rows
            host_sum_slots = (host_reduction.bitcast(jnp.bfloat16) if bf16_host else host_reduction).at[
                :2, pl.ds(0, payload_rows), :
            ]
            for source_host in range(2):
                host_sum = jnp.sum(pair_partials(source_host)[...].astype(jnp.float32), axis=0)
                if slot_rows != payload_rows:
                    host_sum = host_sum[:payload_rows]
                host_sum_slots[source_host] = host_sum.astype(host_sum_slots.dtype)
            host_sums = host_sum_slots[...]
            reduced_half = jnp.sum(host_sums.astype(jnp.float32) if bf16_host else host_sums, axis=0).astype(jnp.bfloat16)
        else:
            local_receive[pair] = local_send[pair]
            copies = []
            for offset in range(3, 0, -1):
                copy = tpu.make_async_remote_copy(
                    local_send.at[pair ^ offset], local_receive.at[pair],
                    sends.at[offset - 1], recvs.at[offset - 1],
                    device_id=(rank ^ (2 * offset),), device_id_type=pl.DeviceIdType.MESH,
                )
                copy.start()
                copies.append(copy)
            for copy in copies:
                copy.wait()
            local_sum = jnp.sum(local_receive[...].astype(jnp.float32), axis=0)
            if slot_rows != payload_rows:
                local_sum = local_sum[:payload_rows]

        if one_hop:
            pass
        elif shards == 2:
            # TP16 spans two hosts; TP8 finishes its reduction on one host.
            # At bf16_host_rows each host's sum crosses in BF16 (both hosts add
            # the same two rounded sums).
            bf16_host = rows in bf16_host_rows
            host_receive = (host_reduction.bitcast(jnp.bfloat16) if bf16_host else host_reduction).at[
                :2, pl.ds(0, payload_rows), :
            ]
            host_receive[host % 2] = local_sum.astype(host_receive.dtype)
            host_view = host_receive.at[host % 2]
            copy = tpu.make_async_remote_copy(
                host_view, host_view, sends.at[3], recvs.at[3],
                device_id=(rank ^ 8,), device_id_type=pl.DeviceIdType.MESH,
            )
            copy.start()
            copy.wait()
            host_sums = host_receive[...]
            reduced_half = jnp.sum(host_sums.astype(jnp.float32) if bf16_host else host_sums, axis=0).astype(jnp.bfloat16)
        else:
            reduced_half = local_sum.astype(jnp.bfloat16)

    # Assemble the full row across the rank pair.
    pair_send = (local.at[2] if pair_lanes is None else pair_lanes.at[0]).bitcast(jnp.bfloat16).at[pl.ds(0, payload_rows), :]
    pair_receive = (local.at[3] if pair_lanes is None else pair_lanes.at[1]).bitcast(jnp.bfloat16).at[pl.ds(0, payload_rows), :]
    pair_send[...] = reduced_half
    copy = tpu.make_async_remote_copy(
        pair_send, pair_receive, sends.at[6], recvs.at[6],
        device_id=(rank ^ 1,), device_id_type=pl.DeviceIdType.MESH,
    )
    copy.start()
    copy.wait()

    def unpack(wire):
        if column_blocks:
            return jnp.concatenate(
                [wire[pl.ds(block * rows_per_pair, rows_per_pair), :] for block in range(half // 128)], axis=1)
        return wire[...].reshape(rows_per_pair, half)

    sent = unpack(pair_send)
    received_half = unpack(pair_receive)
    row = jnp.concatenate(
        (jnp.where(lane == 0, sent, received_half), jnp.where(lane == 0, received_half, sent)),
        axis=1,
    )

    assert out.shape == (rows_per_pair, hidden)
    out[...] = row
    phase[0] += 1


def _reduce_attention_output_to_uneven_own_rows(comm, out, host_reduction, staging, sends, recvs, rows_per_pair, own_split,
                                                bf16_host):
    """:func:`_project_attention_dp`'s single-owner two-hop reduction when lane 0 of each pair owns the pair's first
    ``own_split`` rows and lane 1 the other ``rows_per_pair - own_split``. ``comm[:, :half]`` holds this rank's FP32 column
    half of the group's rows. Send slot (pair q, lane t): target (q, t)'s rows of this column half; receive slot 4 l + p:
    this rank's rows from source (pair p, lane l), column half l. The payloads differ by lane, so each core runs its own
    branch, and a receive is waited by its own size: both cores of another chip send on that chip's semaphore. The same
    sums, order and roundings as the even split."""
    rank = jax.lax.axis_index("tp")
    lane, pair, host = rank % 2, (rank % 8) // 2, rank // 8
    half = out.shape[-1] // 2
    starts, counts = (0, own_split), (own_split, rows_per_pair - own_split)
    payloads = tuple(count * half // 128 for count in counts)
    slots = tuple(_staging_slot_rows(payload) for payload in payloads)

    def send_slot(target_pair, target_lane):
        start = target_pair * (slots[0] + slots[1]) + target_lane * slots[0]
        return staging.at[0].at[pl.ds(pl.multiple_of(start, 16), slots[target_lane]), :]

    def receive_slots(own_lane):
        return staging.at[1].at[pl.ds(0, 8 * slots[own_lane]), :].reshape(8, slots[own_lane], 128)

    for target_pair in range(4):
        for target_lane in range(2):
            wire = comm[
                pl.ds(target_pair * rows_per_pair + starts[target_lane], counts[target_lane]), :half
            ].astype(jnp.bfloat16).reshape(payloads[target_lane], 128)
            if slots[target_lane] != payloads[target_lane]:
                wire = jnp.concatenate([wire, jnp.zeros((slots[target_lane] - payloads[target_lane], 128), jnp.bfloat16)])
            send_slot(target_pair, target_lane)[...] = wire

    def reduce_own_rows(own_lane):
        own, own_payload = counts[own_lane], payloads[own_lane]
        receive = receive_slots(own_lane)
        receive[4 * own_lane + pair] = send_slot(pair, own_lane)[...]
        copies, landings = [], []
        for offset in range(7, 0, -1):
            pair_offset, lane_offset = offset >> 1, offset & 1
            # As the even split: the chip's local reduce-scatter semaphore, the pair exchange's for the sibling.
            semaphore = pair_offset - 1 if pair_offset else 6
            copy = tpu.make_async_remote_copy(
                send_slot(pair ^ pair_offset, own_lane ^ lane_offset), receive_slots(own_lane ^ lane_offset).at[4 * own_lane + pair],
                sends.at[semaphore], recvs.at[semaphore],
                device_id=(rank ^ offset,), device_id_type=pl.DeviceIdType.MESH,
            )
            copy.start()
            copies.append(copy)
            landing = receive.at[4 * (own_lane ^ lane_offset) + (pair ^ pair_offset)]
            landings.append(tpu.make_async_copy(landing, landing, recvs.at[semaphore]))
        for copy in copies:
            copy.wait_send()
        for landing in landings:
            landing.wait()
        # Column halves on whole FP32 tiles of the host message.
        half_stride = -(-own_payload // 8) * 8
        local_sum = jnp.concatenate(
            [jnp.sum(receive[4 * column_half : 4 * column_half + 4].astype(jnp.float32), axis=0)[:half_stride]
             for column_half in range(2)],
            axis=0,
        )
        host_slots = host_reduction.bitcast(jnp.bfloat16) if bf16_host else host_reduction
        assert 2 * half_stride <= host_slots.shape[1]
        host_receive = host_slots.at[:2, pl.ds(0, 2 * half_stride), :]
        host_receive[host % 2] = local_sum.astype(host_receive.dtype)
        host_view = host_receive.at[host % 2]
        copy = tpu.make_async_remote_copy(
            host_view, host_view, sends.at[3], recvs.at[3],
            device_id=(rank ^ 8,), device_id_type=pl.DeviceIdType.MESH,
        )
        copy.start()
        copy.wait()
        host_sums = host_receive[...]
        reduced = jnp.sum(host_sums.astype(jnp.float32) if bf16_host else host_sums, axis=0)
        out[pl.ds(starts[own_lane], own)] = jnp.concatenate(
            (reduced[:own_payload].astype(jnp.bfloat16).reshape(own, half),
             reduced[half_stride : half_stride + own_payload].astype(jnp.bfloat16).reshape(own, half)), axis=1,
        )

    for own_lane in range(2):
        pl.when(lane == own_lane)(functools.partial(reduce_own_rows, own_lane))


@dataclasses.dataclass(frozen=True)
class _OwnRowPartsReduction:
    """The own-row two-hop reduction (``_project_attention_dp``'s single owners, lane 0 owning the pair's first
    ``own_split`` rows) in ``parts`` row parts a core, of whole two-row pieces: ``start(comm)``, once the products are
    in ``comm``, sends every part's reduce-scatter, then sums each part as it lands and starts its host exchange;
    ``finish(part, own_lane, out)`` on core ``own_lane`` waits for that part's host exchange and stores its rows into
    ``out``. Each part has its own slots and semaphores (part 0 the whole form's, part p > 0 ``part_semaphores[4p -
    4 ..]``: reduce-scatter send, receive, host send, receive), so a part's waits count only its own bytes. Per element
    the same sums, order and roundings as the forms it replaces: :func:`_reduce_attention_output_to_uneven_own_rows`
    and, at an even split, ``_project_attention_dp``'s single-owner two-hop branch."""

    staging: Any
    host_slots: Any  # the host exchange's [2+, rows, 128] slots in its wire's dtype (BF16 at bf16_host_rows)
    sends: Any
    recvs: Any
    part_semaphores: Any
    rows_per_pair: int
    own_split: int
    parts: int
    half: int

    def __post_init__(self):
        for count in self._counts:
            assert count % (2 * self.parts) == 0, (count, self.parts)

    @property
    def bf16_host(self):
        return self.host_slots.dtype == jnp.bfloat16

    @property
    def _counts(self):
        return self.own_split, self.rows_per_pair - self.own_split

    def part_rows(self, own_lane):
        return self._counts[own_lane] // self.parts

    def first_row(self, own_lane, part):
        return (0, self.own_split)[own_lane] + part * self.part_rows(own_lane)

    def _payload(self, own_lane):
        return self.part_rows(own_lane) * self.half // 128

    def _slot(self, own_lane):
        return _staging_slot_rows(self._payload(own_lane))

    def _stride(self, own_lane):
        # Column halves on whole FP32 tiles of the host message, as the whole form.
        return -(-self._payload(own_lane) // 8) * 8

    def _send_slot(self, target_pair, target_lane, part):
        pair_rows = self._slot(0) + self._slot(1)
        start = (part * 4 + target_pair) * pair_rows + target_lane * self._slot(0)
        return self.staging.at[0].at[pl.ds(start, self._slot(target_lane)), :]

    def _receive_slot(self, own_lane, part, index):
        """Core ``own_lane``'s receive slot ``index`` of part ``part``: 4 l + p from source (pair p, lane l)."""
        slot = self._slot(own_lane)
        return self.staging.at[1].at[pl.ds((part * 8 + index) * slot, slot), :]

    def _host_receive(self, own_lane, part):
        stride = self._stride(own_lane)
        region = _staging_slot_rows(2 * stride)
        assert self.parts * region <= self.host_slots.shape[1]
        return self.host_slots.at[:2, pl.ds(part * region, 2 * stride), :]

    def _reduce_scatter_semaphores(self, part, pair_offset):
        if part:
            return self.part_semaphores.at[4 * part - 4], self.part_semaphores.at[4 * part - 3]
        # As the whole form: the chip's local reduce-scatter semaphore, the pair exchange's for the sibling.
        semaphore = pair_offset - 1 if pair_offset else 6
        return self.sends.at[semaphore], self.recvs.at[semaphore]

    def _reduce_scatter(self, own_lane, part, landings=False):
        """Part ``part``'s copies to the seven other local ranks, or with ``landings`` theirs here."""
        rank = jax.lax.axis_index("tp")
        pair = (rank % 8) // 2
        copies = []
        for offset in range(7, 0, -1):
            pair_offset, lane_offset = offset >> 1, offset & 1
            send, recv = self._reduce_scatter_semaphores(part, pair_offset)
            if landings:
                landing = self._receive_slot(own_lane, part, 4 * (own_lane ^ lane_offset) + (pair ^ pair_offset))
                copies.append(tpu.make_async_copy(landing, landing, recv))
                continue
            copies.append(tpu.make_async_remote_copy(
                self._send_slot(pair ^ pair_offset, own_lane ^ lane_offset, part),
                self._receive_slot(own_lane ^ lane_offset, part, 4 * own_lane + pair), send, recv,
                device_id=(rank ^ offset,), device_id_type=pl.DeviceIdType.MESH,
            ))
        return copies

    def _host_exchange(self, own_lane, part):
        rank = jax.lax.axis_index("tp")
        host_view = self._host_receive(own_lane, part).at[(rank // 8) % 2]
        semaphores = ((self.sends.at[3], self.recvs.at[3]) if part == 0 else
                      (self.part_semaphores.at[4 * part - 2], self.part_semaphores.at[4 * part - 1]))
        return tpu.make_async_remote_copy(
            host_view, host_view, *semaphores, device_id=(rank ^ 8,), device_id_type=pl.DeviceIdType.MESH,
        )

    def start(self, comm):
        rank = jax.lax.axis_index("tp")
        lane, pair = rank % 2, (rank % 8) // 2
        for part in range(self.parts):
            for target_pair in range(4):
                for target_lane in range(2):
                    count, payload = self.part_rows(target_lane), self._payload(target_lane)
                    wire = comm[
                        pl.ds(target_pair * self.rows_per_pair + self.first_row(target_lane, part), count), :self.half
                    ].astype(jnp.bfloat16).reshape(payload, 128)
                    if self._slot(target_lane) != payload:
                        wire = jnp.concatenate(
                            [wire, jnp.zeros((self._slot(target_lane) - payload, 128), jnp.bfloat16)])
                    self._send_slot(target_pair, target_lane, part)[...] = wire

            def send_part(own_lane, part=part):
                self._receive_slot(own_lane, part, 4 * own_lane + pair)[...] = self._send_slot(pair, own_lane, part)[...]
                for copy in self._reduce_scatter(own_lane, part):
                    copy.start()

            for own_lane in range(2):
                pl.when(lane == own_lane)(functools.partial(send_part, own_lane))

        def sum_parts(own_lane):
            for part in range(self.parts):
                for copy in self._reduce_scatter(own_lane, part):
                    copy.wait_send()
                for landing in self._reduce_scatter(own_lane, part, landings=True):
                    landing.wait()
                stride = self._stride(own_lane)

                def column_half_sum(column_half, part=part, stride=stride):
                    sources = [self._receive_slot(own_lane, part, 4 * column_half + source)[...] for source in range(4)]
                    return jnp.sum(jnp.stack(sources).astype(jnp.float32), axis=0)[:stride]

                local_sum = jnp.concatenate([column_half_sum(column_half) for column_half in range(2)], axis=0)
                host_receive = self._host_receive(own_lane, part)
                host_receive[(rank // 8) % 2] = local_sum.astype(host_receive.dtype)
                self._host_exchange(own_lane, part).start()

        for own_lane in range(2):
            pl.when(lane == own_lane)(functools.partial(sum_parts, own_lane))

    def finish(self, part, own_lane, out):
        self._host_exchange(own_lane, part).wait()
        host_sums = self._host_receive(own_lane, part)[...]
        reduced = jnp.sum(host_sums.astype(jnp.float32) if self.bf16_host else host_sums, axis=0)
        count, payload, stride = self.part_rows(own_lane), self._payload(own_lane), self._stride(own_lane)
        out[pl.ds(self.first_row(own_lane, part), count)] = jnp.concatenate(
            (reduced[:payload].astype(jnp.bfloat16).reshape(count, self.half),
             reduced[stride : stride + payload].astype(jnp.bfloat16).reshape(count, self.half)), axis=1,
        )


def _hbm_moe_gather_block(out, rows, shards, o=0, k=0):
    """The HBM-wire MoE-input gather's block of ``out`` holding the rows from relative position (o, k): block (pair ^ k, group ^ o)."""
    rank = jax.lax.axis_index("tp")
    group, pair = rank // (32 // shards), (rank % 8) // 2
    return out.at[pl.ds(pl.multiple_of(((pair ^ k) * shards + (group ^ o)) * rows, 16), rows)]


def _hbm_moe_cross_columns(ref, chunk):
    """Column chunk ``chunk`` (of MOE_GATHER_CROSS_CHUNKS) of a [rows, hidden] view of the HBM-wire MoE-input gather."""
    columns = ref.shape[1] // MOE_GATHER_CROSS_CHUNKS
    assert columns * MOE_GATHER_CROSS_CHUNKS == ref.shape[1] and columns % 128 == 0
    return ref.at[:, pl.ds(chunk * columns, columns)]


def _hbm_moe_gather_sends(out, hbm_wires, rows, sends, recvs, shards, cross_receives):
    """The HBM-wire MoE-input gather's sends of this core's half of its own block of ``out`` (not started): the local pairs'
    and, for each other group, its column chunks. Core c sends rows c * (rows - half) .. + half; peer (o, k) sees this rank at
    the same position. A local pair's copy lands in its block of ``out`` (at the same rows on every rank, see
    :func:`_gather_dp_moe_rows`), another group's in HBM wire 4 o, chunk j on ``cross_receives`` 4 * shards + 3 + (o - 1) *
    MOE_GATHER_CROSS_CHUNKS + j."""
    assert shards == 2  # one other group, at rank ^ MOE_ROWS_CROSS_PEER
    rank = jax.lax.axis_index("tp")
    half = -(-rows // 32) * 16
    start = pl.multiple_of((rank % 2) * (rows - half), 16)
    source = _hbm_moe_gather_block(out, rows, shards).at[pl.ds(start, half)]

    def send(k):
        return tpu.make_async_remote_copy(
            source, source, sends.at[7], recvs.at[7], device_id=(rank ^ (2 * k),), device_id_type=pl.DeviceIdType.MESH,
        )

    def cross(o, chunk):
        return tpu.make_async_remote_copy(
            _hbm_moe_cross_columns(source, chunk),
            _hbm_moe_cross_columns(hbm_wires.at[4 * o].at[pl.ds(start, half)], chunk),
            sends.at[(8, 10, 11)[o - 1]], cross_receives.at[4 * shards + 3 + (o - 1) * MOE_GATHER_CROSS_CHUNKS + chunk],
            device_id=(rank ^ (MOE_ROWS_CROSS_PEER * o),), device_id_type=pl.DeviceIdType.MESH,
        )

    return [send(k) for k in range(1, 4)], [
        [cross(o, chunk) for chunk in range(MOE_GATHER_CROSS_CHUNKS)] for o in range(1, shards)]


# Semaphores of each column part of _reduce_attention_output_in_parts: the in-host reduce-scatter's from the rank pairs at offsets
# 1, 2, 3, then the host exchange's. Part 0 takes the two-hop form's; part 1 12..15, which no other exchange in flight
# during the reduction signals, so a part's wait never counts another part's bytes (B48x4's routed tail receives
# its sibling's shards on 13..15, ROUTED_TAIL_SHARD_SEMAPHORES, and waits for them before it sends anything a peer
# needs to reach its next attention output).
ATTENTION_OUTPUT_PART_SEMAPHORES = ((0, 1, 2, 3), (12, 13, 14, 15))
# How many parts ahead of the part whose wires are staged _reduce_attention_output_in_parts' project_tiles runs. At
# 192x4 one ahead stages the last first-rows part ~340 bundles sooner than none (each projection ends in an MXU drain).
ATTENTION_OUTPUT_PROJECT_AHEAD = 1


def _reduce_attention_output_in_parts(comm, out, local, host_reduction, staging, pair_lanes, sends, recvs, rows_per_pair,
                                      *, bf16_host=True, parts=ATTENTION_OUTPUT_COLUMN_PARTS, part_semaphores=None,
                                      defer_send_waits=False, tail_parts=0, after_first_rows=None, project_tiles=None):
    """:func:`_project_attention_dp`'s two-hop reduce-scatter, host all-reduce and pair exchange of DP2's four row
    owners over ``parts`` column parts, each part's next hop started as soon as its previous one
    lands. ``comm[:, :half]`` holds this rank's FP32 column half of the group's rows. The wires are tile-major (row
    ``t * rows_per_pair + r`` holds row r's lanes of column tile t), so a part is a row range of each wire; every
    sum is elementwise, in the two-hop form's order and roundings (each host's sum crosses in BF16 if ``bf16_host``,
    else in FP32). The pair exchange's parts share semaphore 6 and are waited together. Parts past
    ATTENTION_OUTPUT_PART_SEMAPHORES' take ``part_semaphores`` (send, receive), four a part. ``defer_send_waits``:
    each hop waits only for its receives, and this rank's sends (whose sources nothing here rewrites) are waited for
    once ``out`` is stored. ``tail_parts`` (with ``after_first_rows``): each pair's first 16 rows (one BF16 row tile)
    are reduced first, in ``parts`` parts of a wire section of their own, and its other rows after them, in
    ``tail_parts`` parts of a second section (tile-major within each), whose pair exchange takes ``part_semaphores``'
    last; ``after_first_rows()`` runs once ``out``'s first 16 rows are stored, while the others are in flight.
    ``project_tiles(tiles)``, if given, finishes ``comm``'s column tiles ``tiles`` (a range of whole 256-column blocks):
    each part's tiles are finished just before its wires are staged, the parts before it in flight."""
    rank = jax.lax.axis_index("tp")
    lane, pair, host = rank % 2, (rank % 8) // 2, rank // 8
    half = out.shape[-1] // 2
    tiles = half // 128
    payload_rows = rows_per_pair * tiles
    slot_rows = _staging_slot_rows(payload_rows)
    assert slot_rows == payload_rows and out.shape == (rows_per_pair, 2 * half)
    assert (after_first_rows is not None) == bool(tail_parts) and (not tail_parts or rows_per_pair > 16)
    # Wire sections (first row, rows, parts): a section holds its rows of column tile t at its offset + t * rows.
    sections = [(0, rows_per_pair, parts)] if not tail_parts else [(0, 16, parts), (16, rows_per_pair - 16, tail_parts)]
    # Parts (section, column tiles, wire rows) of whole 16-row BF16 tiles of every wire.
    part_list = []
    for section, (_, rows, count) in enumerate(sections):
        offset = 16 * tiles * section
        part_tiles = _chunk_sizes(tiles, count, 16 // math.gcd(rows, 16))
        for part in range(count):
            first = sum(part_tiles[:part])
            part_list.append((section, range(first, first + part_tiles[part]),
                              pl.ds(offset + first * rows, part_tiles[part] * rows)))
    shared_parts = len(ATTENTION_OUTPUT_PART_SEMAPHORES)
    own_semaphores = 4 * max(len(part_list) - shared_parts, 0) + (1 if tail_parts else 0)
    assert not own_semaphores or part_semaphores[0].shape == (own_semaphores,)
    send = staging.at[0].at[pl.ds(0, 4 * slot_rows), :].reshape(4, slot_rows, 128)
    receive = staging.at[1].at[pl.ds(0, 4 * slot_rows), :].reshape(4, slot_rows, 128)
    host_receive = (host_reduction.bitcast(jnp.bfloat16) if bf16_host else host_reduction).at[:2, pl.ds(0, payload_rows), :]
    pair_send = (local.at[2] if pair_lanes is None else pair_lanes.at[0]).bitcast(jnp.bfloat16).at[pl.ds(0, payload_rows), :]
    pair_receive = (local.at[3] if pair_lanes is None else pair_lanes.at[1]).bitcast(jnp.bfloat16).at[pl.ds(0, payload_rows), :]

    def remote(view, target, semaphore, peer):
        return tpu.make_async_remote_copy(
            view, target, sends.at[semaphore], recvs.at[semaphore],
            device_id=(peer,), device_id_type=pl.DeviceIdType.MESH,
        )

    def remote_own(view, target, index, peer):
        return tpu.make_async_remote_copy(
            view, target, part_semaphores[0].at[index], part_semaphores[1].at[index],
            device_id=(peer,), device_id_type=pl.DeviceIdType.MESH,
        )

    def remote_part(view, target, part, hop, peer):
        """``remote`` on part ``part``'s semaphore of hop ``hop`` (the reduce-scatter's offset - 1, then 3: host)."""
        if part < shared_parts:
            return remote(view, target, ATTENTION_OUTPUT_PART_SEMAPHORES[part][hop], peer)
        return remote_own(view, target, 4 * (part - shared_parts) + hop, peer)

    def hop_wait(copy):
        if defer_send_waits:
            copy.wait_recv()
        else:
            copy.wait()

    local_copies = []
    # project_tiles' products, one a part: the whole 256-column blocks its tiles end in that no earlier part's took.
    projections, projected = [], 0
    for _, part_tile_range, _ in part_list:
        stop = max(-(-part_tile_range.stop // 2) * 2, projected)
        projections.append(range(projected, stop))
        projected = stop
    assert project_tiles is None or projected == tiles
    projections_done = 0 if project_tiles is not None else len(part_list)
    for part, (section, part_tile_range, part_rows) in enumerate(part_list):
        first_row, rows, _ = sections[section]
        while projections_done <= min(part + ATTENTION_OUTPUT_PROJECT_AHEAD, len(part_list) - 1):
            if projections[projections_done]:
                project_tiles(projections[projections_done])
            projections_done += 1
        for target_pair in range(4):
            send.at[target_pair, part_rows][...] = jnp.concatenate([
                comm[pl.ds(target_pair * rows_per_pair + first_row, rows), pl.ds(128 * tile, 128)].astype(jnp.bfloat16)
                for tile in part_tile_range
            ], axis=0)
        receive.at[pair, part_rows][...] = send[pair, part_rows]
        copies = []
        for offset in range(3, 0, -1):
            copies.append(remote_part(send.at[pair ^ offset, part_rows], receive.at[pair, part_rows],
                                      part, offset - 1, rank ^ (2 * offset)))
            copies[-1].start()
        local_copies.append(copies)
    host_copies = {}
    pair_copies = {}

    def section_parts(section):
        return [part for part, (part_section, _, _) in enumerate(part_list) if part_section == section]

    def host_hop(section):
        for part in section_parts(section):
            part_rows = part_list[part][2]
            for copy in local_copies[part]:
                hop_wait(copy)
            local_sum = jnp.sum(receive[:, part_rows].astype(jnp.float32), axis=0)
            host_receive.at[host % 2, part_rows][...] = local_sum.astype(host_receive.dtype)
            host_view = host_receive.at[host % 2, part_rows]
            host_copies[part] = remote_part(host_view, host_view, part, 3, rank ^ 8)
            host_copies[part].start()

    def pair_hop(section):
        for part in section_parts(section):
            part_rows = part_list[part][2]
            hop_wait(host_copies[part])
            pair_send.at[part_rows][...] = jnp.sum(host_receive[:, part_rows].astype(jnp.float32), axis=0).astype(
                jnp.bfloat16)
            if section:
                pair_copies[part] = remote_own(pair_send.at[part_rows], pair_receive.at[part_rows], own_semaphores - 1,
                                               rank ^ 1)
            else:
                pair_copies[part] = remote(pair_send.at[part_rows], pair_receive.at[part_rows], 6, rank ^ 1)
            pair_copies[part].start()

    def store_rows(section):
        for part in section_parts(section):
            hop_wait(pair_copies[part])
        first_row, rows, _ = sections[section]
        offset = 16 * tiles * section

        def rows_of(wire):
            return jnp.concatenate([wire[pl.ds(offset + tile * rows, rows), :] for tile in range(tiles)], axis=1)

        sent, received_half = rows_of(pair_send), rows_of(pair_receive)
        out[pl.ds(first_row, rows)] = jnp.concatenate(
            (jnp.where(lane == 0, sent, received_half), jnp.where(lane == 0, received_half, sent)), axis=1,
        )

    host_hop(0)
    pair_hop(0)
    if tail_parts:
        # The other rows' host sums cross while the first rows' pair halves land and after_first_rows runs.
        host_hop(1)
    store_rows(0)
    if tail_parts:
        after_first_rows()
        pair_hop(1)
        store_rows(1)
    if defer_send_waits:
        for copy in ([copy for copies in local_copies for copy in copies]
                     + [host_copies[part] for part in range(len(part_list))]
                     + [pair_copies[part] for part in range(len(part_list))]):
            copy.wait_send()


def _moe_column_copies(source, sends, recvs, hbm_wires, rows=None, shards=2):
    """The sends of :func:`_gather_dp_moe_rows`' rows not on whole 16-row tiles: this rank's column half of
    ``source``'s rows ``rows`` into the slot of every other group's (``group_copies``) and local pair's
    (``local_copies``) peer, ``(group_copies, local_copies)``. A gather started a piece of rows at a time waits for
    each slot by its bytes (``rows_sent``)."""
    rows = slice(None) if rows is None else rows
    rank = jax.lax.axis_index("tp")
    cols = _pair_column_half(source)

    def send(o, k, semaphore):
        return tpu.make_async_remote_copy(
            source.at[rows, cols], hbm_wires.at[4 * o + k].at[rows, cols], sends.at[semaphore], recvs.at[semaphore],
            device_id=(rank ^ (MOE_ROWS_CROSS_PEER * o) ^ (2 * k),), device_id_type=pl.DeviceIdType.MESH,
        )

    return [send(o, 0, (8, 10, 11)[o - 1]) for o in range(1, shards)], [send(0, k, 7) for k in range(1, 4)]


def _gather_dp_moe_rows(row, owned_out, out, local, sends, recvs, shards, pair_semaphores=None, hbm_wires=None,
                        single_owner=False, swap_receives=None, halves_by_core=False, in_flight=None,
                        rows_sent=False, own_split=None, pair_ready=None):
    """Gather the DP groups' rows and the local pairs' rows, overlapped.

    Each rank holds [batch / (4 * DP), hidden] for its (DP group, local pair)
    and ends with the whole batch in ``out`` and its pair's rows of all groups
    in ``owned_out``. Own rows go to the local pairs and the other groups
    together, so the inter-group exchange does not delay the local one; each
    group's wire is forwarded as soon as it lands. Flat wires use lanes 4..7
    of ``local``: the wire from relative position (group ^ o, pair ^ k) lands
    in slot (o, k) on every rank. With ``pair_semaphores`` the pair's two
    ranks (one chip) each carry half of every wire and then swap halves.
    ``single_owner`` (with ``pair_semaphores``): each rank's ``row`` holds only
    its own half of the pair's rows, so the own wire's halves are swapped too.
    ``swap_receives`` (with ``hbm_wires``): a receive semaphore per wire slot
    for the pair swap, so each slot is complete as soon as both halves landed,
    then one per forwarded slot (DP2 only: one other group), so each is
    swapped as soon as it landed, then one per column chunk of the other
    group's half, so each is forwarded as soon as it landed.
    ``halves_by_core`` (with ``hbm_wires``): only the half this core sends is
    valid in ``row``; the own slot's other half lands by the pair swap, like
    the other slots'. ``in_flight`` (``hbm_wires``), if given, runs once this
    rank's sends have started, before any wait. ``rows_sent`` (``hbm_wires``,
    rows not on whole 16-row tiles): this rank's sends were already started, a
    piece of rows at a time (:func:`_moe_column_copies`), and only the waits
    for their bytes remain.
    ``own_split`` (with ``pair_ready``, flat wires without ``pair_semaphores``):
    each core's ``row`` is valid only in its own rows (lane 0 the first
    ``own_split``, lane 1 the rest), so the pair's cores complete the own wire
    from each other's parts before it is sent.
    """
    rank = jax.lax.axis_index("tp")
    group_size = 32 // shards
    group, pair = rank // group_size, (rank % 8) // 2
    rows, hidden = row.shape
    payload = rows * hidden // 128
    assert in_flight is None or hbm_wires is not None
    assert not rows_sent or (hbm_wires is not None and rows % 16)
    if hbm_wires is not None and rows % 16:
        # Rows that are not whole 16-row tiles (the B48x4 verify's 24): every wire lands in its HBM slot in the rows'
        # layout, each core of the pair carrying one column half, and the blocks of ``out``, not on whole tiles, come
        # through a double-buffered VMEM stage.
        assert pair_semaphores is not None and shards == 2 and not halves_by_core
        cols = _pair_column_half(row)

        def run_columns(mine, stage, semaphores):
            def wire(o, k):
                return hbm_wires.at[4 * o + k].at[:, cols]

            mine[...] = row
            own = tpu.make_async_copy(mine, hbm_wires.at[0], semaphores.at[2])
            own.start()
            group_copies, local_copies = _moe_column_copies(mine, sends, recvs, hbm_wires, shards=shards)
            if not rows_sent:
                for copy in (*group_copies, *local_copies):
                    copy.start()
            if in_flight is not None:
                in_flight()
            forwarded = []
            for o, copy in enumerate(group_copies, 1):
                copy.wait_recv()
                for k in range(1, 4):
                    forwarded.append(tpu.make_async_remote_copy(
                        wire(o, 0), wire(o, k), sends.at[9], recvs.at[9],
                        device_id=(rank ^ (2 * k),), device_id_type=pl.DeviceIdType.MESH,
                    ))
                    forwarded[-1].start()
            for copy in group_copies:
                copy.wait_send()
            for copy in (*local_copies, *forwarded):
                copy.wait()
            swaps = []
            for slot in range(1, 4 * shards):
                o, k = divmod(slot, 4)
                swaps.append(tpu.make_async_remote_copy(
                    wire(o, k), wire(o, k), *pair_semaphores,
                    device_id=(rank ^ 1,), device_id_type=pl.DeviceIdType.MESH,
                ))
                swaps[-1].start()
            for copy in swaps:
                copy.wait()
            own.wait()
            blocks = [(d, p) for d in range(shards) for p in range(4)]

            def fetch(n):
                d, p = blocks[n]
                copy = tpu.make_async_copy(hbm_wires.at[4 * (group ^ d) + (pair ^ p)], stage.at[n % 2], semaphores.at[n % 2])
                copy.start()
                return copy

            fetches = [fetch(0)]
            for n, (d, p) in enumerate(blocks):
                if n + 1 < len(blocks):
                    fetches.append(fetch(n + 1))
                fetches[n].wait()
                value = stage[n % 2]
                first = (p * shards + d) * rows
                out[first : first + rows, :] = value

                @pl.when(pair == p)
                def owned(d=d, value=value):
                    owned_out[d * rows : (d + 1) * rows, :] = value

        pl.run_scoped(
            run_columns,
            tpu.VMEM((rows, hidden), jnp.bfloat16),
            tpu.VMEM((2, rows, hidden), jnp.bfloat16),
            tpu.SemaphoreType.DMA((3,)),
        )
        return
    if hbm_wires is not None:
        # Scratch-tree experiment: another group's wire lands in an HBM operand (slot 4 o of [rows, hidden] slots; the others are unused),
        # since that peer is not ordered after this rank's attention, which reads out's group rows (group_input_vmem); each core
        # reads its half back by DMA (and swaps it). The local pairs' wires (sent, forwarded and swapped) land in their blocks of out:
        # a peer of this group sends after its attention projection, which waits for this rank's partial, so after its attention.
        assert pair_semaphores is not None and swap_receives is not None and shards == 2 and rows % 16 == 0
        half = -(-rows // 32) * 16
        assert not halves_by_core or 2 * half == rows

        def run_hbm(semaphores):
            start = pl.multiple_of((rank % 2) * (rows - half), 16)

            def block(o, k):
                return _hbm_moe_gather_block(out, rows, shards, o, k)

            def landing(o, k):
                # This core's half of slot (o, k) in out, at the same rows on the pair's other core.
                return block(o, k).at[pl.ds(start, half)]

            def wire(o, k):
                return hbm_wires.at[4 * o].at[pl.ds(start, half)] if o and k == 0 else landing(o, k)

            def owned_block(o):
                return owned_out.at[pl.ds(pl.multiple_of((group ^ o) * rows, 16), rows)]

            # The own rows go straight into their blocks of out and owned_out; the sends read them from out.
            mine = block(0, 0)
            if halves_by_core:
                # Only this core's half: the other core's half of the own slot lands by its pair swap.
                mine.at[pl.ds(start, half)][...] = jnp.where(rank % 2 == 0, row[:half], row[half:])
                own = tpu.make_async_copy(landing(0, 0), owned_block(0).at[pl.ds(start, half)], semaphores.at[1])
            else:
                mine[...] = row
                own = tpu.make_async_copy(mine, owned_block(0), semaphores.at[1])
            own.start()
            local_copies, group_copies = _hbm_moe_gather_sends(out, hbm_wires, rows, sends, recvs, shards, swap_receives)
            cross_copies = [copy for chunks in group_copies for copy in chunks]
            for copy in cross_copies + local_copies:  # the longest chain's first hop first
                copy.start()
            swaps = {}

            def swap(o, k, chunk=None):
                # This core's half of slot (o, k), or its column chunk, to the pair's other core, once it has landed.
                views = (wire(o, k), landing(o, k))
                if chunk is not None:
                    views = tuple(_hbm_moe_cross_columns(view, chunk) for view in views)
                copy = tpu.make_async_remote_copy(
                    *views, pair_semaphores[0], swap_receives.at[4 * o + k],
                    device_id=(rank ^ 1,), device_id_type=pl.DeviceIdType.MESH,
                )
                copy.start()
                swaps.setdefault((o, k), []).append(copy)

            fetches = []

            def fetch(o, chunk):
                # Column chunk ``chunk`` of this core's half of wire 4 o (landed) into out and owned_out.
                copies = [tpu.make_async_copy(*(_hbm_moe_cross_columns(view, chunk) for view in (wire(o, 0), destination)),
                                              semaphores.at[0])
                          for destination in (landing(o, 0), owned_block(o).at[pl.ds(start, half)])]
                for copy in copies:
                    copy.start()
                fetches.extend(copies)

            def own_swapped(o):
                # The other core's half of slot (o, 0), swapped into out, into owned_out.
                for copy in swaps[o, 0]:
                    copy.wait_recv()
                other = pl.ds(pl.multiple_of((1 - rank % 2) * (rows - half), 16), half)
                fetches.append(tpu.make_async_copy(block(o, 0).at[other], owned_block(o).at[other], semaphores.at[0]))
                fetches[-1].start()

            if halves_by_core:
                swap(0, 0)
            if in_flight is not None:
                in_flight()
            forwarded = {}
            for o, chunks in enumerate(group_copies, 1):
                for chunk, copy in enumerate(chunks):
                    copy.wait_recv()
                    for k in range(1, 4):
                        # Peer rank ^ 2k's slot (o, k) of out, on a receive of its own: each slot is swapped as soon as it lands.
                        forward = tpu.make_async_remote_copy(
                            _hbm_moe_cross_columns(wire(o, 0), chunk), _hbm_moe_cross_columns(landing(o, 0), chunk), sends.at[9],
                            swap_receives.at[4 * shards + k - 1], device_id=(rank ^ (2 * k),), device_id_type=pl.DeviceIdType.MESH,
                        )
                        forward.start()
                        forwarded.setdefault((o, k), []).append(forward)
                    swap(o, 0, chunk)
                    fetch(o, chunk)
            for copy in local_copies:
                copy.wait_recv()
            for k in range(1, 4):
                swap(0, k)
            for o in range(0 if halves_by_core else 1, shards):
                own_swapped(o)
            for (o, k), copies in forwarded.items():
                for copy in copies:
                    copy.wait_recv()
                swap(o, k)
            own.wait()
            for copy in cross_copies + local_copies + [copy for copies in forwarded.values() for copy in copies]:
                copy.wait_send()
            for (o, k), copies in swaps.items():
                for copy in copies:
                    copy.wait_send()
                    if k:  # the local pairs' slots are complete in out once the other core's half has landed
                        copy.wait_recv()
            for copy in fetches:
                copy.wait()

        pl.run_scoped(
            run_hbm,
            tpu.SemaphoreType.DMA((2,)),
        )
        return
    # A one-row wire (B8 DP2: 56 BF16 rows) starts its slot on a whole tile.
    stride = -(-payload // 16) * 16
    # Single owners of a payload that is an odd number of tiles: each lane's half on whole tiles of its own.
    padded = single_owner and payload % 32 != 0
    if padded:
        # Slots from the start of lanes 4..7 (BF16 rows of the flat view).
        stride = 2 * _staging_slot_rows(payload // 2)
        flat_wires = pool_alias.view(local, (2 * local.shape[0] * local.shape[1], 128), jnp.bfloat16)
        upper = local.shape[0] * local.shape[1]
        assert upper % 16 == 0 and upper + 4 * shards * stride <= 2 * upper
        base = 0

        def padded_slot(index):
            return flat_wires.at[pl.ds(upper + index * stride, stride)]
    else:
        slot_count = 2 * local.shape[0] * local.shape[1] // stride
        base = slot_count // 2
        assert base >= 4 * shards
        wires = pool_alias.view(local, (slot_count, stride, 128), jnp.bfloat16)
    # Halves are whole 16-row tiles; for a payload that is an odd number
    # of tiles, they share one.
    half = stride // 2 if padded else -(-payload // 32) * 16
    if pair_semaphores is not None:
        start = pl.multiple_of((rank % 2) * (half if padded else payload - half), 16)

    def wire(o, k, *, whole=False):
        if padded:
            return padded_slot(4 * o + k).at[pl.ds(start, half)]
        if pair_semaphores is None or whole:
            return wires.at[base + 4 * o + k, pl.ds(0, payload)]
        return wires.at[base + 4 * o + k, pl.ds(start, half)]

    def send(source, o, k, semaphore):
        # Peer (o, k) sees this rank at the same relative position.
        copy = tpu.make_async_remote_copy(
            source, wire(o, k), sends.at[semaphore], recvs.at[semaphore],
            device_id=(rank ^ ((MOE_ROWS_CROSS_PEER if shards == 2 else group_size) * o) ^ (2 * k),),
            device_id_type=pl.DeviceIdType.MESH,
        )
        copy.start()
        return copy

    swaps = []

    def swap(o, k):
        # With pair_semaphores: this core's half of slot (o, k) to the pair's other core, once it has landed.
        if pair_semaphores is not None:
            swaps.append(tpu.make_async_remote_copy(
                wire(o, k), wire(o, k), *pair_semaphores,
                device_id=(rank ^ 1,), device_id_type=pl.DeviceIdType.MESH,
            ))
            swaps[-1].start()

    own_swap = None
    if single_owner:
        assert pair_semaphores is not None and hbm_wires is None and (padded or 2 * half == payload)
        if padded:
            wire(0, 0).at[pl.ds(0, payload // 2)][...] = _own_half_wire(row, rank % 2)
        else:
            flat = row.reshape(payload, 128)
            wire(0, 0)[...] = jnp.where(rank % 2 == 0, flat[:half], flat[half:])
        own_swap = tpu.make_async_remote_copy(
            wire(0, 0), wire(0, 0), *pair_semaphores,
            device_id=(rank ^ 1,), device_id_type=pl.DeviceIdType.MESH,
        )
        own_swap.start()
    elif own_split is not None:
        assert pair_semaphores is None and pair_ready is not None
        # The other core writes its part into this core's wire once this core is past every earlier use of it.
        _signal_own_wire_free(pair_ready)
        flat = row.reshape(payload, 128)
        split = own_split * hidden // 128
        parts = ((0, split), (split, payload - split))

        def part(first, size):
            return wire(0, 0, whole=True).at[pl.ds(first, size)]

        def part_copy(first, size):
            # Semaphore 6 (the attention projection's pair exchange, a MoE gather's): both cores are past those (pair_ready).
            return tpu.make_async_remote_copy(
                part(first, size), part(first, size), sends.at[6], recvs.at[6],
                device_id=(rank ^ 1,), device_id_type=pl.DeviceIdType.MESH,
            )

        for core in range(2):
            @pl.when(rank % 2 == core)
            def complete_own_wire(core=core):
                first, size = parts[core]
                part(first, size)[...] = flat[first : first + size]
                pl.semaphore_wait(pair_ready, 1)
                copy = part_copy(first, size)
                copy.start()
                copy.wait_send()
                part_copy(*parts[1 - core]).wait_recv()
    else:
        wire(0, 0, whole=True)[...] = row.reshape(payload, 128)
    if rows <= 2 and shards == 2:
        # Short wires (DP2 B8/B16) go to every peer directly: one hop.
        direct = [send(wire(0, 0), o, k, 7 if o == 0 else 8)
                  for o in range(shards) for k in range(4) if o or k]
        for copy in direct:
            copy.wait()
        for slot in range(1, 4 * shards):
            swap(*divmod(slot, 4))
    else:
        local_copies = [send(wire(0, 0), 0, k, 7) for k in range(1, 4)]
        group_copies = [send(wire(0, 0), o, 0, (8, 10, 11)[o - 1]) for o in range(1, shards)]
        forwarded = []
        for o, copy in enumerate(group_copies, 1):
            copy.wait_recv()
            for k in range(1, 4):
                forwarded.append(tpu.make_async_remote_copy(
                    wire(o, 0), wire(o, k), sends.at[9], recvs.at[9],
                    device_id=(rank ^ (2 * k),), device_id_type=pl.DeviceIdType.MESH,
                ))
                forwarded[-1].start()
            swap(o, 0)
        for copy in group_copies:
            copy.wait_send()
        for copy in local_copies:
            copy.wait()
        for k in range(1, 4):
            swap(0, k)
        for copy in forwarded:
            copy.wait()
        for o in range(1, shards):
            for k in range(1, 4):
                swap(o, k)
    if own_swap is not None:
        swaps.append(own_swap)
    for copy in swaps:
        copy.wait()
    def slot_rows(slot):
        if padded:
            return _padded_halves(padded_slot(slot), payload // 2, half, rows, hidden)
        return wires[slot, pl.ds(0, payload)].reshape(rows, hidden)

    for d in range(shards):
        for p in range(4):
            slot = base + 4 * (group ^ d) + (pair ^ p)
            first = (p * shards + d) * rows
            out[first : first + rows, :] = slot_rows(slot)
        owned_out[d * rows : (d + 1) * rows, :] = slot_rows(base + 4 * (group ^ d))


def _pair_split_group_gather(own_tokens, slot, direct_copy, direct_receive, pair_semaphores, *, per_slot_receives):
    """The grouped routed-output gather (``group_routed_output``) with each
    shard split over the receiving chip's two cores. The host's four group
    cores (``own_tokens``) send their shard whole to the sibling core and one
    part to each core of the other chips (the first part to the core of their
    parity); each chip's two cores swap their parts die-to-die, so a shard
    crosses into each chip once, not twice. Starts the sends and returns
    ``finish``, which returns once every core holds every group shard.
    ``slot(lane)``: lane's shard [rows, 128], at the same place on every core;
    ``direct_copy(view, offset)``: this core's ``view`` to rank ^ offset;
    ``direct_receive(view, offset)``: a wait for ``view``'s bytes from
    rank ^ offset. ``per_slot_receives``: each offset has its own receive
    semaphore, so a part is swapped as soon as it lands, not once all have."""
    rank = jax.lax.axis_index("tp")
    pair_send, pair_receive = pair_semaphores
    lane = rank % 8
    rows = slot(lane).shape[0]
    first = -(-rows // 16) * 8
    parts = (pl.ds(0, first), pl.ds(first, rows - first))

    def sends():
        return [direct_copy(slot(lane), 1)] + [
            direct_copy(slot(lane).at[parts[offset % 2]], offset) for offset in range(7, 1, -1)
        ]

    @pl.when(own_tokens)
    def send_shard():
        for copy in sends():
            copy.start()

    def finish():
        for parity in range(2):  # 0: the group's cores
            @pl.when(own_tokens == (parity == 0))
            def receive_parts(parity=parity):
                # The parts are swapped as they land; this core's own sends and, with a receive semaphore an offset, the sibling's
                # whole shard are waited for after the swaps.
                if parity == 1 and not per_slot_receives:
                    direct_receive(slot(lane ^ 1), 1).wait()
                landed = [(lane ^ offset, offset) for offset in range(2 + parity, 8, 2)]
                swaps = []

                def swap(source_lane):
                    view = slot(source_lane).at[parts[parity]]
                    swaps.append(tpu.make_async_remote_copy(
                        view, view, pair_send, pair_receive, device_id=(rank ^ 1,), device_id_type=pl.DeviceIdType.MESH,
                    ))
                    swaps[-1].start()

                for source_lane, offset in landed:
                    direct_receive(slot(source_lane).at[parts[parity]], offset).wait()
                    if per_slot_receives:
                        swap(source_lane)
                if not per_slot_receives:
                    for source_lane, _ in landed:
                        swap(source_lane)
                for source_lane, _ in landed:
                    view = slot(source_lane).at[parts[1 - parity]]
                    tpu.make_async_copy(view, view, pair_receive).wait()
                if parity == 0:
                    for copy in sends():
                        copy.wait_send()
                elif per_slot_receives:
                    direct_receive(slot(lane ^ 1), 1).wait()
                for copy in swaps:
                    copy.wait_send()

    return finish


def _dp_moe_row_pieces_in_out(rows, out, owned_out, sends, pieces, pair_semaphores, receives, pair_ready=None,
                              own_rows_semaphores=None):
    """:func:`_dp_moe_row_pieces` with the pair's two cores, which hold the same
    rows, each sending and forwarding only their half of the pieces (core c:
    pieces c * pieces / 2 ..) and swapping the halves of every peer's rows, all
    landing straight in their row blocks of ``out``: block (pair ^ k) * 2 +
    (group ^ o) holds the rows from relative position (o, k), so a core's own
    rows sit at the same place on every core and need no reassembly.
    ``(send_piece, finish, own_rows)``: ``send_piece(position, value)`` stores that piece
    in this core's block and sends it; ``finish(wait_scope, after_forwards=None)``, after the last
    one, forwards the other group's pieces (then calls ``after_forwards``, before the waits for the rest) and copies the
    pair's rows of both groups into ``owned_out``; ``own_rows()``, after the last piece, returns this rank's block of
    ``out``. With ``pair_ready`` (a REGULAR semaphore) each
    core calls ``send_piece`` for its own half only, which it also sends to the
    other core; with ``own_rows_semaphores`` (DMA send and receive) those halves travel on them, ``own_rows`` first waits
    for the other core's half and must run before ``finish``'s waits. Peers write ``out`` during this rank's layer:
    the previous layer's MoE reads it before this rank's reduction sends, which
    every peer waits for, and the attention reads its own group input buffer
    (not the VMEM profile's view of ``out``). An aux capture's gather into
    ``out`` at the end of the previous layer is ordered before a peer of the
    other group only by its own sends: that peer runs a whole attention before
    its pieces leave, while the capture's reassembly and copy follow its last
    receive at once. ``receives``: a receive semaphore per source, so each
    peer's half is swapped as soon as it lands: 4 o + k for the rows sent from
    (o, k), 8 + k - 1 for those forwarded from (0, k)."""
    assert not _vmem_profile()  # its group input buffer is rows of ``out``, which the other group's pieces may overwrite
    assert MOE_ROWS_CROSS_PEER in (16, 24)  # the other group's core of this pair and parity
    rank = jax.lax.axis_index("tp")
    halves_by_core = pair_ready is not None
    assert halves_by_core or own_rows_semaphores is None
    own_rows_waited = []
    group, pair = rank // 16, (rank % 8) // 2
    size = rows // pieces
    sent_pieces = pieces // 2
    # BF16 rows pack in pairs, so a piece is whole packed rows of its block's tiles.
    assert rows % 16 == 0 and pieces % 2 == 0 and size * pieces == rows and size % 2 == 0
    if halves_by_core:
        _signal_own_wire_free(pair_ready)
    blocks = out.reshape(out.shape[0] // rows, rows, out.shape[1])
    first_row = (rank % 2) * (sent_pieces * size)

    def block(o, k):
        return blocks.at[(pair ^ k) * 2 + (group ^ o)]

    def mine(o, k, index=None):
        # This core's half of block (o, k), or its piece ``index`` of that half.
        if index is None:
            return block(o, k).at[pl.ds(pl.multiple_of(first_row, sent_pieces * size), sent_pieces * size)]
        return block(o, k).at[pl.ds(pl.multiple_of(first_row + index * size, size), size)]

    def copy_to(position, peer, semaphore, receive):
        view = block(0, 0).at[pl.ds(position * size, size)]
        return tpu.make_async_remote_copy(
            view, view, sends.at[semaphore], receives.at[receive], device_id=(peer,), device_id_type=pl.DeviceIdType.MESH,
        )

    local_copies = [[copy_to(p, rank ^ (2 * k), 7, k) for k in range(1, 4)] for p in range(pieces)]
    group_copies = [copy_to(p, rank ^ MOE_ROWS_CROSS_PEER, 8, 4) for p in range(pieces)]

    def send_piece(position, value):
        block(0, 0)[position * size : (position + 1) * size] = value

        @pl.when(rank % 2 == position // sent_pieces)
        def start():
            group_copies[position].start()  # the longest chain's first hop first
            for copy in local_copies[position]:
                copy.start()
            if halves_by_core:  # only the core that owns the piece calls send_piece
                if position % sent_pieces == 0:
                    pl.semaphore_wait(pair_ready, 1)
                view = block(0, 0).at[pl.ds(position * size, size)]
                tpu.make_async_remote_copy(
                    view, view, *(own_rows_semaphores or pair_semaphores), device_id=(rank ^ 1,),
                    device_id_type=pl.DeviceIdType.MESH,
                ).start()

    def own_half_copy():
        # Both halves are sent_pieces pieces, so this core's descriptor also waits for the other core's.
        return tpu.make_async_remote_copy(
            mine(0, 0), mine(0, 0), *own_rows_semaphores, device_id=(rank ^ 1,), device_id_type=pl.DeviceIdType.MESH,
        )

    swaps = []

    def swap(o, k):
        # This core's half of peer (o, k)'s rows to the pair's other core.
        swaps.append(tpu.make_async_remote_copy(
            mine(o, k), mine(o, k), *pair_semaphores, device_id=(rank ^ 1,), device_id_type=pl.DeviceIdType.MESH,
        ))
        swaps[-1].start()

    def finish(wait_scope, after_forwards=None):
        if halves_by_core and own_rows_semaphores is None:
            # The own block's halves, sent to and received from the other core (never started here).
            swaps.append(tpu.make_async_remote_copy(
                mine(0, 0), mine(0, 0), *pair_semaphores, device_id=(rank ^ 1,), device_id_type=pl.DeviceIdType.MESH,
            ))
        forwarded = {k: [] for k in range(1, 4)}
        for index in range(sent_pieces):
            group_copies[index].wait_recv()
            for k in range(1, 4):
                forwarded[k].append(tpu.make_async_remote_copy(
                    mine(1, 0, index), mine(1, 0, index), sends.at[9], receives.at[8 + k - 1],
                    device_id=(rank ^ (2 * k),), device_id_type=pl.DeviceIdType.MESH,
                ))
                forwarded[k][-1].start()
        swap(1, 0)
        if after_forwards is not None:
            after_forwards()
        if own_rows_semaphores is not None and not own_rows_waited:
            raise ValueError("own_rows_semaphores: own_rows waits for the other core's half before finish's waits")
        with _phase(wait_scope):
            for k in range(1, 4):
                for copies in local_copies[:sent_pieces]:
                    copies[k - 1].wait_recv()
                swap(0, k)
            for k in range(1, 4):
                for copy in forwarded[k]:
                    copy.wait_recv()
                swap(1, k)
            for copy in group_copies[:sent_pieces] + [copy for copies in local_copies[:sent_pieces] for copy in copies]:
                copy.wait_send()
            for copies in forwarded.values():
                for copy in copies:
                    copy.wait_send()
            for copy in swaps:
                copy.wait()
            if own_rows_semaphores is not None:
                own_half_copy().wait_send()
        for d in range(2):
            owned_out[d * rows : (d + 1) * rows, :] = block(group ^ d, 0)[...]

    def own_rows():
        if own_rows_semaphores is not None:
            own_half_copy().wait_recv()
            own_rows_waited.append(True)
        return block(0, 0)

    return send_piece, finish, own_rows


def _in_arrival_order(count, ready, body):
    """Run ``body(i)`` once for each ``i`` in ``range(count)`` (static): repeatedly the lowest-index unprocessed ``i`` whose ``ready(i)``
    (a scalar predicate) holds, polling while none does."""
    assert count <= 31, count  # the done bits fit an int32

    def step(done):
        pick = jnp.int32(count)
        for i in range(count - 1, -1, -1):
            pick = jnp.where((((done >> i) & 1) == 0) & ready(i), i, pick)

        @pl.when(pick < count)
        def run():
            body(pick)

        return jnp.where(pick < count, done | (jnp.int32(1) << pick), done)

    jax.lax.while_loop(lambda done: done != (1 << count) - 1, step, jnp.int32(0))


def _pair_split_gather_by_groups(
    own_tokens, slot, groups, group_rows, direct_copy, direct_receive, pair_semaphores, *, group_view=None,
):
    """:func:`_pair_split_group_gather` (per-slot receives) sent group by group: ``(send, finish)``. ``send(g)`` (a group core, once
    row group ``g`` of its shard, ``group_rows`` rows, is final) sends it whole to the sibling and to the other chips' cores of
    parity ``g % 2`` (the own_tokens cores take the even groups), so each group still crosses into each chip once; ``finish()``
    swaps every group that landed here to the sibling and returns once every core holds every group shard. ``group_view(shard,
    g)``: group ``g`` of a shard ref, for groups that are not ``group_rows`` rows in a row."""
    rank = jax.lax.axis_index("tp")
    pair_send, pair_receive = pair_semaphores
    lane = rank % 8

    def group_of(shard, g):
        if group_view is not None:
            return group_view(shard, g)
        return shard.at[pl.ds(pl.multiple_of(g * group_rows, 8), group_rows)]

    def sends(g):
        view = group_of(slot(lane), g)
        return [direct_copy(view, 1)] + [direct_copy(view, 2 * k + g % 2) for k in (3, 2, 1)]

    def send(g):
        for copy in sends(g):
            copy.start()

    def finish():
        for parity in range(2):  # 0: the group's cores
            @pl.when(own_tokens == (parity == 0))
            def receive_groups(parity=parity):
                landed = [(lane ^ offset, offset) for offset in range(2 + parity, 8, 2)]
                swaps = []
                for source_lane, offset in landed:
                    for g in range(parity, groups, 2):
                        direct_receive(group_of(slot(source_lane), g), offset).wait()
                    for g in range(parity, groups, 2):
                        view = group_of(slot(source_lane), g)
                        swaps.append(tpu.make_async_remote_copy(
                            view, view, pair_send, pair_receive, device_id=(rank ^ 1,), device_id_type=pl.DeviceIdType.MESH,
                        ))
                        swaps[-1].start()
                for source_lane, _ in landed:
                    for g in range(1 - parity, groups, 2):
                        view = group_of(slot(source_lane), g)
                        tpu.make_async_copy(view, view, pair_receive).wait()
                if parity == 0:
                    for g in range(groups):
                        for copy in sends(g):
                            copy.wait_send()
                else:
                    direct_receive(slot(lane ^ 1), 1).wait()
                for copy in swaps:
                    copy.wait_send()

    return send, finish


def _store_wire_rows(words, out, first, rows):
    """``out[first : first + rows] = wire[: rows * hidden // 128].reshape(rows, hidden)`` for the BF16 wire whose 32-bit
    view is ``words``: word row ``w`` holds wire row 2w in its low 16 bits and 2w + 1 in its high 16 (the packed BF16
    layout). An out row spans ``hidden // 128`` wire rows, so two strided word loads give a column tile pair of the
    even and of the odd out rows, and masks and shifts repack them: bit moves only, cheaper than the reshape."""
    tiles = out.shape[-1] // 128
    assert rows % 2 == 0 and first % 2 == 0 and tiles % 2 == 0
    out_words = out.bitcast(jnp.uint32)
    rows_at = pl.ds(first // 2, rows // 2)
    low = jnp.uint32(0xFFFF)
    for tile in range(0, tiles, 2):
        even = words[pl.ds(tile // 2, rows // 2, stride=tiles), :]
        odd = words[pl.ds(tiles // 2 + tile // 2, rows // 2, stride=tiles), :]
        out_words[rows_at, pl.ds(tile * 128, 128)] = (even & low) | (odd << 16)
        out_words[rows_at, pl.ds((tile + 1) * 128, 128)] = (even >> 16) | (odd & ~low)


def _store_wire_rows_f32(words, out_words, first, rows, hidden):
    """``out[first : first + rows, :hidden] = wire.astype(float32).reshape(rows, hidden)`` for the BF16 wire whose 32-bit view is
    ``words`` (packed as :func:`_store_wire_rows` reads it) and the FP32 ``out`` whose 32-bit view is ``out_words``. Wire word row
    ``r * tiles / 2 + j`` holds column tiles 2j (low 16 bits) and 2j + 1 (high) of out row ``r``, so one strided word load gives a
    column tile pair of every row, widened by a shift and a mask (the exact BF16 to FP32 conversion): no row-to-lane relayout."""
    pairs = hidden // 256
    assert hidden % 256 == 0 and words.shape[0] == rows * pairs
    rows_at = pl.ds(first, rows)
    for j in range(pairs):
        word = words[pl.ds(j, rows, stride=pairs), :]
        out_words[rows_at, pl.ds(2 * j * 128, 128)] = word << 16
        out_words[rows_at, pl.ds((2 * j + 1) * 128, 128)] = word & jnp.uint32(0xFFFF0000)


def _store_wire_pieces(words, first, count, wire_words):
    """The inverse of :func:`_store_wire_rows`: ``wire = rows[2 * first : 2 * (first + count)].reshape(-1, 128)`` for the
    BF16 rows whose 32-bit view is ``words`` (word row i: rows 2i and 2i + 1, a two-row piece; loaded whole, as a row
    slice of the view does not lower) and the BF16 wire whose 32-bit view is ``wire_words``. A piece spans
    ``hidden // 128`` word rows of the wire, so each column tile pair of the word rows repacks by masks and shifts into
    one wire word row of every piece, stored strided: bit moves only, cheaper than the reshape."""
    tiles = words.shape[1] // 128
    assert tiles % 2 == 0 and wire_words.shape[0] == count * tiles
    low = jnp.uint32(0xFFFF)
    for tile in range(0, tiles, 2):
        even = words[:, pl.ds(tile * 128, 128)][first : first + count]
        odd = words[:, pl.ds((tile + 1) * 128, 128)][first : first + count]
        wire_words[pl.ds(tile // 2, count, stride=tiles), :] = (even & low) | (odd << 16)
        wire_words[pl.ds(tiles // 2 + tile // 2, count, stride=tiles), :] = (even >> 16) | (odd & ~low)


def _dp_moe_row_pieces(rows, hidden, local, sends, recvs, pieces, pair_semaphores=None, pair_ready=None,
                       split_piece=None, own_rows_semaphores=None):
    """:func:`_gather_dp_moe_rows` of whole wires at attention DP2, sent in
    ``pieces``: ``(send_piece, finish, store_pieces, store_own_rows)``. ``send_piece(position, value)``
    stores and sends that piece (``value`` None: the piece was already written by
    ``store_pieces(first, count, words, words_first)``, which stores pieces
    ``first .. first + count - 1`` from word rows ``words_first ..`` by
    :func:`_store_wire_pieces`); ``finish(owned_out,
    out, wait_scope, after_forwards=None)``, after the last one, forwards the other group's pieces (then calls
    ``after_forwards``, before the waits for the rest) and assembles the rows; ``store_own_rows(out)``, after the last
    piece, stores this rank's rows into ``out`` [rows, hidden]. With
    ``pair_semaphores`` the pair's two cores, which hold the same rows, each
    send and forward only their half of the pieces (core 0: pieces
    0 .. split_piece - 1, core 1: the rest; split_piece defaults to pieces / 2)
    and swap the halves of every peer's wire as each lands. With ``pair_ready``
    (a REGULAR semaphore) as well, each core calls ``send_piece`` for its own
    half only, which it also sends to the other core; with ``own_rows_semaphores``
    (DMA send and receive) those halves travel on them, ``store_own_rows`` first
    waits for the other core's half and must run before ``finish``'s waits."""
    rank = jax.lax.axis_index("tp")
    halves_by_core = pair_ready is not None
    assert halves_by_core or own_rows_semaphores is None
    own_rows_stored = []
    group, pair = rank // 16, (rank % 8) // 2
    payload = rows * hidden // 128
    stride = -(-payload // 16) * 16
    slot_count = 2 * local.shape[0] * local.shape[1] // stride
    base = slot_count // 2
    wires = pool_alias.view(local, (slot_count, stride, 128), jnp.bfloat16)
    words = pool_alias.view(local, (slot_count, stride // 2, 128), jnp.uint32)
    size = payload // pieces
    split = pair_semaphores is not None
    split_piece = pieces // 2 if split_piece is None else split_piece
    assert not split or (0 < split_piece < pieces and size % 16 == 0)
    assert split or not halves_by_core
    if halves_by_core:
        _signal_own_wire_free(pair_ready)

    def piece(o, k, position):
        return wires.at[base + 4 * o + k, pl.ds(position * size, size)]

    def copy_to(position, o, k, peer, semaphore):
        return tpu.make_async_remote_copy(
            piece(o, 0, position) if o and k else piece(0, 0, position),
            piece(o, k, position), sends.at[semaphore], recvs.at[semaphore],
            device_id=(peer,), device_id_type=pl.DeviceIdType.MESH,
        )

    local_copies = [[copy_to(p, 0, k, rank ^ (2 * k), 7) for k in range(1, 4)] for p in range(pieces)]
    group_copies = [copy_to(p, 1, 0, rank ^ MOE_ROWS_CROSS_PEER, 8) for p in range(pieces)]

    def store_pieces(first, count, rows_words, words_first):
        _store_wire_pieces(rows_words, words_first, count, words.at[base, pl.ds(first * size // 2, count * size // 2)])

    def send_piece(position, value):
        if value is not None:
            piece(0, 0, position)[...] = value.reshape(size, 128)

        def start():
            for copy in local_copies[position]:
                copy.start()
            group_copies[position].start()
            if halves_by_core:  # only the core that owns the piece calls send_piece
                if position in (0, split_piece):
                    pl.semaphore_wait(pair_ready, 1)
                tpu.make_async_remote_copy(
                    piece(0, 0, position), piece(0, 0, position), *(own_rows_semaphores or pair_semaphores),
                    device_id=(rank ^ 1,), device_id_type=pl.DeviceIdType.MESH,
                ).start()

        if split:
            pl.when(rank % 2 == int(position >= split_piece))(start)
        else:
            start()

    def own_rows_copy(first, count):
        view = wires.at[base, pl.ds(first, count * size)]
        return tpu.make_async_remote_copy(
            view, view, *own_rows_semaphores, device_id=(rank ^ 1,), device_id_type=pl.DeviceIdType.MESH,
        )

    def exchange(sent_pieces, first_row, other, wait_scope, after_forwards=None):
        # This core's pieces: sent_pieces from wire row first_row; by count, every core waits sent_pieces pieces a peer.
        def forward_copy(index, k):
            rows_at = pl.ds(pl.multiple_of(first_row + index * size, 16), size) if split else pl.ds(index * size, size)
            view = wires.at[base + 4, rows_at]
            return tpu.make_async_remote_copy(
                view, wires.at[base + 4 + k, rows_at], sends.at[9], recvs.at[9],
                device_id=(rank ^ (2 * k),), device_id_type=pl.DeviceIdType.MESH,
            )

        def pair_copy(slot, first, count):
            view = wires.at[slot, pl.ds(first, count * size)]
            return tpu.make_async_remote_copy(
                view, view, *pair_semaphores, device_id=(rank ^ 1,), device_id_type=pl.DeviceIdType.MESH,
            )

        swaps = []

        def add_swap(slot):
            swaps.append((pair_copy(slot, first_row, sent_pieces), None if other is None else pair_copy(slot, *other)))

        def swap(o, k):
            # This core's half of peer (o, k)'s wire to the pair's other core.
            add_swap(base + 4 * o + k)
            swaps[-1][0].start()

        if halves_by_core and own_rows_semaphores is None:
            # This wire's halves, sent to and received from the other core (never started here).
            add_swap(base)
        forwarded = []
        for index in range(sent_pieces):
            group_copies[index].wait_recv()
            for k in range(1, 4):
                forwarded.append(forward_copy(index, k))
                forwarded[-1].start()
        if split:
            swap(1, 0)
        if after_forwards is not None:
            after_forwards()
        if own_rows_semaphores is not None and not own_rows_stored:
            raise ValueError("own_rows_semaphores: store_own_rows waits for the other core's half before finish's waits")
        for copy in group_copies[:sent_pieces]:
            copy.wait_send()
        with _phase(wait_scope):
            for copies in local_copies[:sent_pieces]:
                for copy in copies:
                    copy.wait()
            if split:
                for k in range(1, 4):
                    swap(0, k)
            for copy in forwarded:
                copy.wait()
            if split:
                for k in range(1, 4):
                    swap(1, k)
                for copy, received in swaps:
                    _wait_pair_swap(copy, received)
                if own_rows_semaphores is not None:
                    own_rows_copy(first_row, sent_pieces).wait_send()

    def finish(owned_out, out, wait_scope, after_forwards=None):
        if split:
            _for_pair_half(pieces, split_piece, size,
                           functools.partial(exchange, wait_scope=wait_scope, after_forwards=after_forwards))
        else:
            exchange(pieces, 0, None, wait_scope, after_forwards)
        for d in range(2):
            for p in range(4):
                slot = base + 4 * (group ^ d) + (pair ^ p)
                _store_wire_rows(words.at[slot], out, (p * 2 + d) * rows, rows)
            _store_wire_rows(words.at[base + 4 * (group ^ d)], owned_out, d * rows, rows)

    def store_own_rows(out):
        if own_rows_semaphores is not None:
            def wait_other_half(count, first, other):
                own_rows_copy(*(other or (first, count))).wait_recv()

            _for_pair_half(pieces, split_piece, size, wait_other_half)
            own_rows_stored.append(True)
        _store_wire_rows(words.at[base], out, 0, rows)

    return send_piece, finish, store_pieces, store_own_rows


def _router_copy(weight, buffer, sems, wait, *, initialize_padding=True):
    lane = jax.lax.axis_index("tp") % 2

    @pl.when(lane < 1)
    def full():
        copy = tpu.make_async_copy(
            weight.at[:, pl.ds(lane * 512, 512)], buffer.at[0], sems.at[0]
        )
        copy.wait() if wait else copy.start()

    @pl.when(lane == 1)
    def tail():
        if not wait and initialize_padding:
            buffer[0, :, 384:] = jnp.zeros((weight.shape[0], 128), jnp.bfloat16)
        copy = tpu.make_async_copy(
            weight.at[:, pl.ds(512, 384)], buffer.at[0, :, :384], sems.at[0]
        )
        copy.wait() if wait else copy.start()


# Attention DP2 verifies below 32 rows (as above) whose layer-0 dense sum also reduces to the row owners (_dense_scatter_rows): one
# 4-row round of each owner's rows instead of two barriered 8-row all-reduce rounds. The same sums.
DENSE_SCATTER_SMALL_SHAPES = ((2, 8), (4, 4))
# Attention DP2 verifies whose dense scatter sends each owner this many of its rows a round instead of 8, as many as the wide reduction
# buffers hold in balanced rounds (B16x4: one round of 16, B24x4: two of 12, B32x4: two of 16): fewer rounds, each a fixed latency.
DENSE_SCATTER_ROUND_ROWS = {(16, 4): 16, (24, 4): 12, (32, 4): 16}
# Attention DP2 verifies whose dense scatter rounds hand their slots over by consumed signals instead of a barrier, the next round's
# lane exchange under this round's host exchange (_dense_scatter_rows' pipelined). A one-round scatter (B16x4 at 16 rows) keeps its program.
# B48x4 and B64x4 run six and eight 8-row rounds.
DENSE_SCATTER_PIPELINED_SHAPES = ((16, 4), (24, 4), (32, 4), (48, 4), (64, 4))
# Of those, the verifies whose rounds alternate between two host slots (_dense_scatter_rows' two_host_slots).
DENSE_SCATTER_TWO_HOST_SLOT_SHAPES = ((48, 4), (64, 4))


def _dense_scatter_rows(partial, output, local, hosts, sends, recvs, owners, round_rows=8, pipelined=False,
                        two_host_slots=False):
    """Reduce the dense layer directly to its token owners.

    Preserve the original BF16 wire format, local eight-rank sum and four-host
    sum, including their rounding points. Each owner consumes up to ``round_rows``
    rows per round instead of every rank reducing the entire batch and discarding
    most rows. Pack each owner's source once; the two ranks in each owner pair send
    and receive identical logical row ranges.

    ``pipelined``: no barrier between rounds. A rank tells its host-mates once it
    has summed a round's lanes and its other hosts once it has summed their host
    slots, and each slot is rewritten only once its reader has said so, so the next
    round's encode and lane exchange run under this round's host exchange. With
    ``two_host_slots``, where ``hosts`` holds two rounds, the rounds alternate between its two row slots and
    a host slot waits only for the signals of the round before last. The second
    slot receives on its own scoped DMA semaphores: a sender may start its next
    round before this rank has waited for the previous one, and a shared byte
    count could then complete early.
    """
    rank = jax.lax.axis_index("tp")
    lane, host = rank % 8, rank // 8
    owned_rows = partial.shape[0] // owners
    hidden = partial.shape[1]
    # Rounds of up to round_rows rows an owner: the round's payload is what the reduction buffers hold.
    full_payload = min(round_rows, owned_rows) * hidden // 128 // 2
    assert partial.shape[0] % owners == 0 and 8 % owners == 0 and round_rows * hidden % 256 == 0
    assert full_payload <= local.shape[1] and full_payload <= hosts.shape[1]
    rounds = [(first, min(round_rows, owned_rows - first)) for first in range(0, owned_rows, round_rows)]
    host_slots = min(2, hosts.shape[1] // full_payload) if pipelined and two_host_slots else 1

    def reduce_owned(wires, consumed=None, slot_receives=None):
        def encode(value):
            packed = tpu.bitcast(
                value.reshape(value.shape[0] * hidden // 128, 128).astype(jnp.bfloat16), jnp.uint32
            )
            return jax.lax.bitcast_convert_type(packed, jnp.float32)

        def decode(value, rows):
            unpacked = tpu.bitcast(
                jax.lax.bitcast_convert_type(value, jnp.uint32), jnp.bfloat16
            ).astype(jnp.float32)
            return jnp.sum(unpacked, axis=0).reshape(rows, hidden)

        def start_lanes(first, rows, before_sends=None):
            payload = rows * hidden // 128 // 2
            for owner in range(owners):
                start = owner * owned_rows + first
                wires[owner, :payload] = encode(partial[start : start + rows])
            if before_sends is not None:
                before_sends()
            local[lane, :payload] = wires[lane // (8 // owners), :payload]
            copies = []
            for offset in range(7, 0, -1):
                copy = tpu.make_async_remote_copy(
                    wires.at[(lane ^ offset) // (8 // owners), :payload],
                    local.at[lane, :payload],
                    sends.at[offset - 1],
                    recvs.at[offset - 1],
                    device_id=(rank ^ offset,),
                    device_id_type=pl.DeviceIdType.MESH,
                )
                copy.start()
                copies.append(copy)
            return copies

        def sum_lanes(copies, rows, slot=0):
            payload = rows * hidden // 128 // 2
            for copy in copies:
                copy.wait()
            hosts[host, slot * full_payload : slot * full_payload + payload] = encode(decode(local[:, :payload], rows))

        def start_hosts(rows, slot=0):
            payload = rows * hidden // 128 // 2
            copies = []
            for offset in range(3, 0, -1):
                view = hosts.at[host, slot * full_payload : slot * full_payload + payload]
                copy = tpu.make_async_remote_copy(
                    view,
                    view,
                    sends.at[6 + offset],
                    slot_receives.at[offset - 1] if slot else recvs.at[6 + offset],
                    device_id=(rank ^ (8 * offset),),
                    device_id_type=pl.DeviceIdType.MESH,
                )
                copy.start()
                copies.append(copy)
            return copies

        def sum_hosts(copies, first, rows, slot=0):
            payload = rows * hidden // 128 // 2
            for copy in copies:
                copy.wait()
            output[first : first + rows] = decode(
                hosts[:, slot * full_payload : slot * full_payload + payload], rows
            ).astype(jnp.bfloat16)

        if consumed is None:
            for first, rows in rounds:
                if first:
                    collectives32.barrier()
                sum_lanes(start_lanes(first, rows), rows)
                sum_hosts(start_hosts(rows), first, rows)
            return

        def signal_consumed(index, stride, peers):
            for offset in range(1, peers + 1):
                pl.semaphore_signal(consumed.at[index], 1, device_id=(rank ^ (stride * offset),),
                                    device_id_type=pl.DeviceIdType.MESH)

        lane_copies = start_lanes(*rounds[0])
        for index, (first, rows) in enumerate(rounds):
            last = index == len(rounds) - 1
            slot = index % host_slots
            sum_lanes(lane_copies, rows, slot)
            if not last:
                signal_consumed(0, 1, 7)  # this rank's receive lanes are read
            if index >= host_slots:
                pl.semaphore_wait(consumed.at[1 + slot], 3)  # the other hosts have read this slot's last round
            host_copies = start_hosts(rows, slot)
            if not last:
                lane_copies = start_lanes(*rounds[index + 1], lambda: pl.semaphore_wait(consumed.at[0], 7))
            sum_hosts(host_copies, first, rows, slot)
            if index + host_slots < len(rounds):
                signal_consumed(1 + slot, 8, 3)  # the other hosts' slots are read

    if pipelined and len(rounds) > 1:
        handshake = [tpu.SemaphoreType.REGULAR((1 + host_slots,))]
        if host_slots > 1:
            handshake.append(tpu.SemaphoreType.DMA((3,)))
        pl.run_scoped(reduce_owned, tpu.VMEM((owners, full_payload, 128), jnp.float32), *handshake)
    else:
        pl.run_scoped(reduce_owned, tpu.VMEM((owners, full_payload, 128), jnp.float32))


def _all_reduce_rows(partial, local, hosts, sends, recvs):
    """TP32 sum of an FP32 ``[batch, hidden]`` partial on every rank.

    The shared-expert transport of the mixture-of-experts operation: the
    partial is rounded to BF16 and packed in pairs into 32-bit words, each
    lane sends its packet to the seven other local lanes, the local sum is
    packed again and exchanged among the four hosts. ``local`` and ``hosts``
    are the wide reduction buffers of the communication workspace
    (``[8, rows, 128]`` and ``[4, rows, 128]`` FP32); semaphores 0..6 and
    7..9 are used and left idle.
    """
    rank = jax.lax.axis_index("tp")
    lane, host = rank % 8, rank // 8
    batch_size, hidden = partial.shape
    rows = batch_size * hidden // 128
    payload = rows // 2
    assert rows % 2 == 0 and payload <= local.shape[1] and payload <= hosts.shape[1]

    def encode(value, destination):
        packed = tpu.bitcast(value.reshape(rows, 128).astype(jnp.bfloat16), jnp.uint32)
        destination[:payload, :] = jax.lax.bitcast_convert_type(packed, jnp.float32)

    def decode(buffer):
        decoded = tpu.bitcast(
            jax.lax.bitcast_convert_type(buffer, jnp.uint32), jnp.bfloat16
        ).astype(jnp.float32)
        return jnp.sum(decoded, axis=0).reshape(batch_size, hidden)

    def exchange(buffer, index, offsets, stride, semaphore_base):
        view = buffer.at[index, :payload, :]
        copies = []
        for offset in offsets:
            copy = tpu.make_async_remote_copy(
                view,
                view,
                sends.at[semaphore_base + offset],
                recvs.at[semaphore_base + offset],
                device_id=(rank ^ (stride * offset),),
                device_id_type=pl.DeviceIdType.MESH,
            )
            copy.start()
            copies.append(copy)
        for copy in copies:
            copy.wait()

    encode(partial, local.at[lane])
    exchange(local, lane, range(7, 0, -1), 1, -1)
    encode(decode(local[:, :payload, :]), hosts.at[host])
    exchange(hosts, host, range(3, 0, -1), 8, 6)
    return decode(hosts[:, :payload, :])


def _reduce_owned_rows(partial, local, hosts, sends, recvs):
    """:func:`_all_reduce_rows` for the rows of this rank's owner pair only: lanes 2q and 2q + 1 hold rows
    ``q * owned`` to ``(q + 1) * owned``. Each lane sends every other local lane the packet of that lane's rows,
    then the host sum of its own rows to the same lane of the other hosts. The BF16 roundings and the order of
    every sum are those of the whole-batch reduction."""
    rank = jax.lax.axis_index("tp")
    lane, host = rank % 8, rank // 8
    batch_size, hidden = partial.shape
    owned = batch_size // 4
    rows = owned * hidden // 128
    payload = rows // 2
    assert rows % 2 == 0 and 2 * payload <= local.shape[1] and payload <= hosts.shape[1]

    def encode(value, destination):
        packed = tpu.bitcast(value.reshape(rows, 128).astype(jnp.bfloat16), jnp.uint32)
        destination[...] = jax.lax.bitcast_convert_type(packed, jnp.float32)

    def decode(buffer):
        decoded = tpu.bitcast(
            jax.lax.bitcast_convert_type(buffer, jnp.uint32), jnp.bfloat16
        ).astype(jnp.float32)
        return jnp.sum(decoded, axis=0).reshape(owned, hidden)

    for owner in range(4):
        encode(partial[owner * owned : (owner + 1) * owned], local.at[owner, pl.ds(payload, payload), :])
    local[lane, pl.ds(0, payload), :] = local[lane // 2, pl.ds(payload, payload), :]
    copies = []
    for offset in range(7, 0, -1):
        copy = tpu.make_async_remote_copy(
            local.at[(lane ^ offset) // 2, pl.ds(payload, payload), :],
            local.at[lane, pl.ds(0, payload), :],
            sends.at[offset - 1],
            recvs.at[offset - 1],
            device_id=(rank ^ offset,),
            device_id_type=pl.DeviceIdType.MESH,
        )
        copy.start()
        copies.append(copy)
    for copy in copies:
        copy.wait()
    encode(decode(local[:, pl.ds(0, payload), :]), hosts.at[host, pl.ds(0, payload), :])
    view = hosts.at[host, pl.ds(0, payload), :]
    copies = []
    for offset in range(3, 0, -1):
        copy = tpu.make_async_remote_copy(
            view, view, sends.at[6 + offset], recvs.at[6 + offset],
            device_id=(rank ^ (8 * offset),), device_id_type=pl.DeviceIdType.MESH,
        )
        copy.start()
        copies.append(copy)
    for copy in copies:
        copy.wait()
    return decode(hosts[:, pl.ds(0, payload), :])


def _gather_sp8_local_rows(row, out, local, sends, recvs, relay=False):
    """Eight owners directly feed the existing pre-attention all-gather.
    ``relay``: each rank sends its rows to the three ranks of its parity on the
    host's other chips and to the chip's other rank, and passes what those three
    send it on to the chip's other rank, so each chip receives every row once."""
    rank = jax.lax.axis_index("tp")
    owner = rank % 8
    rows, hidden = row.shape
    payload = rows * hidden // 128
    assert rows == 8 and payload % 16 == 0
    slots = 2 * local.shape[0] * local.shape[1] // payload
    assert slots >= 32
    wires = pool_alias.view(local, (slots, payload, 128), jnp.bfloat16)
    source = wires.at[owner]
    source[...] = row.reshape(payload, 128)
    copies = []
    for offset in (6, 4, 2, 1) if relay else range(7, 0, -1):
        copy = tpu.make_async_remote_copy(
            source, source, sends.at[offset - 1], recvs.at[offset - 1],
            device_id=(rank ^ offset,), device_id_type=pl.DeviceIdType.MESH,
        )
        copy.start()
        copies.append((copy, offset))
    if relay:
        forwards = []
        for copy, offset in copies[:-1]:
            copy.wait_recv()
            forward = tpu.make_async_remote_copy(
                wires.at[owner ^ offset], wires.at[owner ^ offset], sends.at[13], recvs.at[13],
                device_id=(rank ^ 1,), device_id_type=pl.DeviceIdType.MESH,
            )
            forward.start()
            forwards.append(forward)
        for copy, _ in copies[:-1]:
            copy.wait_send()
        copies = [*copies[-1:], *((forward, None) for forward in forwards)]
    for copy, _ in copies:
        copy.wait()
    for pair in range(4):
        out[pair * 16:(pair + 1) * 16] = jnp.concatenate(
            (wires[2 * pair].reshape(rows, hidden),
             wires[2 * pair + 1].reshape(rows, hidden)), axis=0)


def _gather_sp8_rows_in_place(rows, destination, sends, recvs):
    """:func:`_gather_sp8_local_rows` (``relay``) kept in the rows' own layout. Owner o = rank % 8 holds its eight rows
    at rows 8 (o % 2) .. of its pair's ``rows`` [16, hidden]; they go by DMA (whole BF16 row pairs, no repacking) to
    rows 8 o .. of ``destination`` [64, hidden] here, on the three same-parity ranks of the host's other chips and on
    the chip's other rank, which relays each other chip's rows to the same rows here as they land. A peer writes
    this rank's ``destination`` only once it has passed the previous layer's attention output reduction, which takes
    this rank's partials (other chips) or pair half (the other rank), i.e. after this rank's attention has read it."""
    rank = jax.lax.axis_index("tp")
    owner = rank % 8
    assert rows.shape[0] == 16 and destination.shape[0] == 64

    def rows_of(source_owner):
        return pl.ds(pl.multiple_of(source_owner * 8, 8), 8)

    def run(semaphores):
        mine = rows.at[pl.ds(pl.multiple_of((owner % 2) * 8, 8), 8)]
        own = tpu.make_async_copy(mine, destination.at[rows_of(owner)], semaphores.at[0])
        own.start()
        copies = []
        for offset in (6, 4, 2, 1):
            copy = tpu.make_async_remote_copy(
                mine, destination.at[rows_of(owner)], sends.at[offset - 1], recvs.at[offset - 1],
                device_id=(rank ^ offset,), device_id_type=pl.DeviceIdType.MESH,
            )
            copy.start()
            copies.append((copy, offset))
        forwards = []
        for copy, offset in copies[:-1]:
            copy.wait_recv()
            landed = destination.at[rows_of(owner ^ offset)]
            forward = tpu.make_async_remote_copy(
                landed, landed, sends.at[13], recvs.at[13], device_id=(rank ^ 1,), device_id_type=pl.DeviceIdType.MESH,
            )
            forward.start()
            forwards.append(forward)
        for copy, _ in copies[:-1]:
            copy.wait_send()
        for copy in (copies[-1][0], *forwards, own):
            copy.wait()

    pl.run_scoped(run, tpu.SemaphoreType.DMA((1,)))


def _gather_sp8_dp_moe_rows(row, owned_out, out, local, sends, recvs, relay=False):
    """DP2 MoE-input all-gather, eight owners, existing pair-major ABI out.

    Payload slots are relative (DP group XOR, local core XOR). The upper
    half of the existing transport allocation is disjoint from pre gather.
    No separate pair reconstruction collective is needed.
    ``relay``: each rank sends its rows, and the other group's rows once they
    land, to the chip's other rank and to one rank of each of the host's other
    chips (SP8_MOE_GATHER_RELAY_OFFSETS), which passes them on to its chip's
    other rank, so each chip receives every row once, not twice.
    """
    rank = jax.lax.axis_index("tp")
    group, owner = rank // 16, rank % 8
    rows, hidden = row.shape
    payload = rows * hidden // 128
    assert rows == 8 and payload % 16 == 0
    slots = 2 * local.shape[0] * local.shape[1] // payload
    base = slots // 2
    assert base >= 16
    wires = pool_alias.view(local, (slots, payload, 128), jnp.bfloat16)

    def wire(o, k):
        return wires.at[base + 8 * o + k]

    def send(source, o, k, semaphore, *, local_only=False):
        copy = tpu.make_async_remote_copy(
            source, wire(o, k), sends.at[semaphore], recvs.at[semaphore],
            device_id=(rank ^ (0 if local_only else MOE_ROWS_CROSS_PEER * o) ^ k,), device_id_type=pl.DeviceIdType.MESH,
        )
        copy.start()
        return copy

    def to_sibling(o, k):
        # Wire (o, k) here holds rank ^ 16 o ^ k's rows: slot (o, k ^ 1) relative to rank ^ 1.
        copy = tpu.make_async_remote_copy(
            wire(o, k), wire(o, k ^ 1), sends.at[9], recvs.at[9],
            device_id=(rank ^ 1,), device_id_type=pl.DeviceIdType.MESH,
        )
        copy.start()
        return copy

    wire(0, 0)[...] = row.reshape(payload, 128)
    if relay:
        # The other group's rows take three hops (across, to the other chips, to the sibling): they go first.
        group_copy = send(wire(0, 0), 1, 0, 8)
        chip_copies = [send(wire(0, 0), 0, k, 7) for k in SP8_MOE_GATHER_RELAY_OFFSETS]
        sibling_copies = [to_sibling(0, 0)]
        group_copy.wait_recv()
        # Semaphore 4 is free here: a peer sends on it only once it holds its group wire, while this rank is in t9 (which
        # does not use it at B128) or here, and keep it so.
        group_chip_copies = [send(wire(1, 0), 1, k, 4, local_only=True) for k in SP8_MOE_GATHER_RELAY_OFFSETS]
        sibling_copies.append(to_sibling(1, 0))
        for copy in chip_copies:
            copy.wait_recv()
        sibling_copies += [to_sibling(0, k) for k in SP8_MOE_GATHER_RELAY_OFFSETS]
        for copy in group_chip_copies:
            copy.wait_recv()
        sibling_copies += [to_sibling(1, k) for k in SP8_MOE_GATHER_RELAY_OFFSETS]
        group_copy.wait_send()
        for copy in (*chip_copies, *group_chip_copies):
            copy.wait_send()
        for copy in sibling_copies:
            copy.wait()
    else:
        local_copies = [send(wire(0, 0), 0, k, 7) for k in range(1, 8)]
        group_copy = send(wire(0, 0), 1, 0, 8)
        group_copy.wait_recv()
        forwarded = [send(wire(1, 0), 1, k, 9, local_only=True) for k in range(1, 8)]
        group_copy.wait_send()
        for copy in (*local_copies, *forwarded):
            copy.wait()
    for d in range(2):
        for p in range(4):
            even = wire(group ^ d, owner ^ (2 * p))[...].reshape(rows, hidden)
            odd = wire(group ^ d, owner ^ (2 * p + 1))[...].reshape(rows, hidden)
            first = (2 * p + d) * 16
            out[first:first + 16] = jnp.concatenate((even, odd), axis=0)
        own = wire(group ^ d, 0)[...].reshape(rows, hidden)
        peer = wire(group ^ d, 1)[...].reshape(rows, hidden)
        owned_out[d * 16:(d + 1) * 16] = jnp.where(
            owner % 2 == 0, jnp.concatenate((own, peer), axis=0),
            jnp.concatenate((peer, own), axis=0))


def _own_half_wire(rows, lane):
    """Lane ``lane``'s half of a pair's [r, hidden] BF16 rows as a flat [r * hidden / 256, 128] wire, split in FP32 (an odd
    half is not a whole BF16 row pair)."""
    count = rows.shape[0] // 2
    value = rows.astype(jnp.float32)
    half = jnp.where(lane == 0, value[:count], value[count:]).astype(jnp.bfloat16)
    return half.reshape(count * rows.shape[1] // 128, 128)


def _padded_halves(slot, half_rows, stride, rows, hidden):
    """A pair wire held as two lane halves of ``half_rows`` flat rows at ``stride`` apart in ``slot``: the [rows, hidden]
    BF16 rows (joined in FP32)."""
    return jnp.concatenate(
        [slot[pl.ds(lane * stride, half_rows), :].reshape(rows // 2, hidden).astype(jnp.float32) for lane in range(2)],
        axis=0,
    ).astype(jnp.bfloat16)


def _gather_local_pair_rows(source, destination, sends, recvs, scratch=None, owners=4,
                            *, packed=False, pair_relay=False, packed_relay=False, hbm_wires=None,
                            single_owner=False, pair_semaphores=None, swap_receives=None, in_flight=None,
                            rows_sent=False):
    """All-gather the token shards of the ``owners`` local row owners.

    Owner o (4: the local rank pairs; 8: the local ranks) holds rows
    o * r .. o * r + r - 1 in ``source`` [r, hidden]; every rank ends with all
    of them in ``destination``. Each rank sends to its counterpart in every
    other owner (rank ^ k * 8 / owners). ``packed`` stages through flat
    transport wires when a source row slice crosses a native BF16 tile.
    ``pair_relay`` (owners 4): each rank of a chip receives one column half of every
    other owner's rows and passes it to the chip's other rank, so each chip
    receives every row once. ``packed_relay`` (``packed``, owners 4) does the same
    with halves of the flat wire. ``single_owner`` (``packed``, owners 4): each
    rank's ``source`` holds only its own half of the pair's rows; with
    ``packed_relay`` it also sends it to the chip's other rank, else to all
    seven other local ranks. ``pair_semaphores`` (``hbm_wires``, rows that are not whole 16-row tiles): the
    chip's two ranks, which hold the same rows, each send one column half and swap them; with ``swap_receives``
    the swap of the slot of owner ``owner ^ k`` lands on ``swap_receives.at[k]``, and each slot is fetched as soon
    as both its halves have landed; with ``rows_sent`` those column halves were already sent, a piece at a time
    (:func:`_pair_column_copies`), and only the waits for their bytes remain. ``in_flight``, if given, runs once
    those sends have started, before any wait.
    """
    rank = jax.lax.axis_index("tp")
    stride = 8 // owners
    owner = (rank % 8) // stride
    rows_per_owner = source.shape[0]
    assert in_flight is None or (hbm_wires is not None and rows_per_owner % 16)
    assert not rows_sent or (hbm_wires is not None and rows_per_owner % 16)
    if pair_relay:
        assert owners == 4 and not packed and source.shape[1] % 256 == 0
        half = source.shape[1] // 2
        for owner_index in range(owners):
            for lane in range(2):
                @pl.when((owner == owner_index) & (rank % 2 == lane))
                def relay_owner(owner_index=owner_index, lane=lane):
                    destination[pl.ds(owner_index * rows_per_owner, rows_per_owner)] = source[...]
                    own_half = (pl.ds(owner_index * rows_per_owner, rows_per_owner), pl.ds(lane * half, half))
                    copies = []
                    for offset in range(owners - 1, 0, -1):
                        copy = tpu.make_async_remote_copy(
                            source.at[:, pl.ds(lane * half, half)],
                            destination.at[own_half],
                            sends.at[offset - 1],
                            recvs.at[offset - 1],
                            device_id=(rank ^ (stride * offset),),
                            device_id_type=pl.DeviceIdType.MESH,
                        )
                        copy.start()
                        copies.append((copy, (owner_index ^ offset) * rows_per_owner))
                    forwards = []
                    for copy, row in copies:
                        copy.wait_recv()
                        received = destination.at[pl.ds(row, rows_per_owner), pl.ds(lane * half, half)]
                        forward = tpu.make_async_remote_copy(
                            received,
                            received,
                            sends.at[13],
                            recvs.at[13],
                            device_id=(rank ^ 1,),
                            device_id_type=pl.DeviceIdType.MESH,
                        )
                        forward.start()
                        forwards.append(forward)
                    for copy, _ in copies:
                        copy.wait_send()
                    for forward in forwards:
                        forward.wait()
        return
    if hbm_wires is not None and rows_per_owner % 16:
        # The B48x4 verify's 24 rows: a slot per owner in the rows' layout, each rank of the chip sending its column half;
        # the owner blocks of ``destination``, not on whole tiles, come through a double-buffered VMEM stage.
        assert packed and not packed_relay and not single_owner and pair_semaphores is not None and owners == 4
        assert swap_receives is None or swap_receives.shape[0] >= owners
        send_semaphore, swap_semaphore = pair_semaphores
        cols = _pair_column_half(source)

        def run_columns(stage, semaphores):
            own = tpu.make_async_copy(source, hbm_wires.at[owner], semaphores.at[2])
            own.start()
            copies = []
            for copy, offset in _pair_column_copies(source, sends, recvs, hbm_wires):
                if not rows_sent:
                    copy.start()
                copies.append((copy, owner ^ offset))
            if in_flight is not None:
                in_flight()
            swaps = []
            for (copy, slot), offset in zip(copies, range(owners - 1, 0, -1), strict=True):
                copy.wait_recv()
                swap_receive = swap_semaphore if swap_receives is None else swap_receives.at[offset]
                swaps.append(tpu.make_async_remote_copy(
                    hbm_wires.at[slot].at[:, cols], hbm_wires.at[slot].at[:, cols], send_semaphore, swap_receive,
                    device_id=(rank ^ 1,), device_id_type=pl.DeviceIdType.MESH,
                ))
                swaps[-1].start()
            if swap_receives is None:
                for copy, _ in copies:
                    copy.wait_send()
                for copy in swaps:
                    copy.wait()
                own.wait()
            rows = rows_per_owner

            def landed(o):
                """With ``swap_receives``, wait until slot ``o`` holds both column halves."""
                if swap_receives is None:
                    return
                relative = o ^ owner
                pl.when(relative == 0)(own.wait)
                slot_half = hbm_wires.at[o].at[:, cols]
                pl.when(relative != 0)(
                    tpu.make_async_copy(slot_half, slot_half, swap_receives.at[relative]).wait)

            def fetch(o):
                landed(o)
                copy = tpu.make_async_copy(hbm_wires.at[o], stage.at[o % 2], semaphores.at[o % 2])
                copy.start()
                return copy

            fetches = [fetch(0)]
            for o in range(owners):
                if o + 1 < owners:
                    fetches.append(fetch(o + 1))
                fetches[o].wait()
                destination[o * rows : (o + 1) * rows] = stage[o % 2]
            if swap_receives is not None:
                for copy, _ in copies:
                    copy.wait_send()
                for copy in swaps:
                    copy.wait_send()

        pl.run_scoped(
            run_columns,
            tpu.VMEM((2, rows_per_owner, source.shape[1]), jnp.bfloat16),
            tpu.SemaphoreType.DMA((3,)),
        )
        return
    if hbm_wires is not None:
        # Scratch-tree experiment: the wires (one slot per row owner) live in an HBM operand; the destination is assembled from them
        # through a double-buffered VMEM stage.
        assert packed and not packed_relay and rows_per_owner > 1
        payload_rows = rows_per_owner * source.shape[1] // 128

        def run_hbm(mine, stage, semaphores):
            mine[...] = source[...].reshape(payload_rows, 128)
            own = tpu.make_async_copy(mine, hbm_wires.at[owner], semaphores.at[2])
            own.start()
            copies = []
            for offset in range(owners - 1, 0, -1):
                copy = tpu.make_async_remote_copy(
                    mine, hbm_wires.at[owner], sends.at[offset - 1], recvs.at[offset - 1],
                    device_id=(rank ^ (stride * offset),), device_id_type=pl.DeviceIdType.MESH,
                )
                copy.start()
                copies.append(copy)
            for copy in copies:
                copy.wait()
            own.wait()

            def fetch(o):
                copy = tpu.make_async_copy(hbm_wires.at[o, pl.ds(0, payload_rows)], stage.at[o % 2], semaphores.at[o % 2])
                copy.start()
                return copy

            pending = fetch(0)
            for o in range(owners):
                following = fetch(o + 1) if o + 1 < owners else None
                pending.wait()
                destination[o * rows_per_owner : (o + 1) * rows_per_owner] = stage[o % 2].reshape(rows_per_owner, source.shape[1])
                pending = following

        pl.run_scoped(
            run_hbm,
            tpu.VMEM((payload_rows, 128), jnp.bfloat16),
            tpu.VMEM((2, payload_rows, 128), jnp.bfloat16),
            tpu.SemaphoreType.DMA((3,)),
        )
        return
    # One row, or a row count whose slice is not tile-aligned for a DMA
    # (3, 5, 6, 7 rows at B12..B28): send a flattened wire through the
    # transport scratch and assemble the destination from values.
    if packed or rows_per_owner == 1 or rows_per_owner & (rows_per_owner - 1):
        assert scratch is not None
        payload_rows = rows_per_owner * source.shape[1] // 128
        source_wire = scratch.at[owner].bitcast(jnp.bfloat16).at[
            pl.ds(0, payload_rows), :
        ]
        if not single_owner:
            source_wire[...] = source[...].reshape(payload_rows, 128)
        padded_stride = None
        if single_owner and not packed_relay:
            # The own half to every other local rank, in place in the owner's wire (halves on whole 16-row tiles).
            assert owners == 4 and payload_rows % 2 == 0
            half_rows = payload_rows // 2
            stride_rows = _staging_slot_rows(half_rows)
            own_half = scratch.at[owner].bitcast(jnp.bfloat16).at[
                pl.ds(pl.multiple_of((rank % 2) * stride_rows, 16), half_rows), :]
            if stride_rows == half_rows:
                flat = source[...].reshape(payload_rows, 128)
                own_half[...] = jnp.where(rank % 2 == 0, flat[:half_rows], flat[half_rows:])
            else:
                padded_stride = stride_rows
                own_half[...] = _own_half_wire(source[...], rank % 2)
            copies = []
            for offset in range(7, 0, -1):
                # Both ranks of another chip share its pair's semaphore.
                semaphore = (offset >> 1) - 1 if offset >> 1 else 13
                copy = tpu.make_async_remote_copy(
                    own_half, own_half, sends.at[semaphore], recvs.at[semaphore],
                    device_id=(rank ^ offset,), device_id_type=pl.DeviceIdType.MESH,
                )
                copy.start()
                copies.append(copy)
            for copy in copies:
                copy.wait()
        elif packed_relay:
            # Halves on whole 16-row tiles (as the single owner's own half above).
            assert owners == 4 and (payload_rows % 32 == 0 or single_owner and payload_rows % 2 == 0)
            half_rows = payload_rows // 2
            stride_rows = _staging_slot_rows(half_rows)
            first = pl.multiple_of((rank % 2) * stride_rows, 16)

            def half_wire(source_owner):
                return scratch.at[source_owner].bitcast(jnp.bfloat16).at[pl.ds(first, half_rows), :]

            own_forward = None
            if single_owner:
                if stride_rows == half_rows:
                    flat = source[...].reshape(payload_rows, 128)
                    half_wire(owner)[...] = jnp.where(rank % 2 == 0, flat[:half_rows], flat[half_rows:])
                else:
                    padded_stride = stride_rows
                    half_wire(owner)[...] = _own_half_wire(source[...], rank % 2)
                own_forward = tpu.make_async_remote_copy(
                    half_wire(owner), half_wire(owner), sends.at[13], recvs.at[13],
                    device_id=(rank ^ 1,), device_id_type=pl.DeviceIdType.MESH,
                )
                own_forward.start()
            relayed = []
            for offset in range(owners - 1, 0, -1):
                copy = tpu.make_async_remote_copy(
                    half_wire(owner), half_wire(owner), sends.at[offset - 1], recvs.at[offset - 1],
                    device_id=(rank ^ (stride * offset),), device_id_type=pl.DeviceIdType.MESH,
                )
                copy.start()
                relayed.append((copy, owner ^ offset))
            forwards = []
            for copy, source_owner in relayed:
                copy.wait_recv()
                forward = tpu.make_async_remote_copy(
                    half_wire(source_owner), half_wire(source_owner), sends.at[13], recvs.at[13],
                    device_id=(rank ^ 1,), device_id_type=pl.DeviceIdType.MESH,
                )
                forward.start()
                forwards.append(forward)
            for copy, _ in relayed:
                copy.wait_send()
            if own_forward is not None:
                forwards.append(own_forward)
            for forward in forwards:
                forward.wait()
        else:
            copies = []
            for offset in range(owners - 1, 0, -1):
                copy = tpu.make_async_remote_copy(
                    source_wire,
                    source_wire,
                    sends.at[offset - 1],
                    recvs.at[offset - 1],
                    device_id=(rank ^ (stride * offset),),
                    device_id_type=pl.DeviceIdType.MESH,
                )
                copy.start()
                copies.append(copy)
            for copy in copies:
                copy.wait()
        if padded_stride is not None:
            destination[...] = jnp.concatenate(tuple(
                _padded_halves(scratch.at[source_owner].bitcast(jnp.bfloat16), payload_rows // 2, padded_stride,
                               rows_per_owner, source.shape[1]).astype(jnp.float32)
                for source_owner in range(owners)), axis=0).astype(jnp.bfloat16)
            return
        wires = tuple(
            scratch.at[source_owner].bitcast(jnp.bfloat16)[:payload_rows]
            for source_owner in range(owners)
        )
        if rows_per_owner == 1:
            destination[...] = jnp.stack(tuple(wire.reshape(source.shape[1]) for wire in wires))
        else:
            destination[...] = jnp.concatenate(
                tuple(wire.reshape(rows_per_owner, source.shape[1]) for wire in wires), axis=0
            )
        return
    for owner_index in range(owners):
        @pl.when(owner == owner_index)
        def gather_owner(owner_index=owner_index):
            row_slice = pl.ds(
                owner_index * rows_per_owner, rows_per_owner
            )
            destination[row_slice] = source[...]
            copies = []
            for offset in range(owners - 1, 0, -1):
                copy = tpu.make_async_remote_copy(
                    source,
                    destination.at[row_slice],
                    sends.at[offset - 1],
                    recvs.at[offset - 1],
                    device_id=(rank ^ (stride * offset),),
                    device_id_type=pl.DeviceIdType.MESH,
                )
                copy.start()
                copies.append(copy)
            for copy in copies:
                copy.wait()


def _pair_column_half(source):
    """This rank's column half of ``source``'s rows (:func:`_gather_local_pair_rows`' ``pair_semaphores``)."""
    columns = source.shape[1] // 2
    return pl.ds(pl.multiple_of((jax.lax.axis_index("tp") % 2) * columns, 128), columns)


def _pair_column_copies(source, sends, recvs, hbm_wires, rows=None, owners=4):
    """The remote copies of :func:`_gather_local_pair_rows`' ``pair_semaphores`` form, ``[(copy, offset)]``: this rank's
    column half of ``source``'s rows ``rows`` into its owner's slot of the same-parity rank of owner ``owner ^ offset``.
    A gather started a piece of rows at a time waits for each slot by its bytes (``rows_sent``)."""
    rows = slice(None) if rows is None else rows
    rank = jax.lax.axis_index("tp")
    stride = 8 // owners
    owner = (rank % 8) // stride
    cols = _pair_column_half(source)
    return [
        (tpu.make_async_remote_copy(
            source.at[rows, cols], hbm_wires.at[owner].at[rows, cols], sends.at[offset - 1], recvs.at[offset - 1],
            device_id=(rank ^ (stride * offset),), device_id_type=pl.DeviceIdType.MESH,
        ), offset)
        for offset in range(owners - 1, 0, -1)
    ]


def _gather_pair_halves_hbm(source, destination, sends, recvs, hbm_wires, in_flight=None):
    """:func:`_gather_local_pair_rows` (``packed``, ``hbm_wires``) of rows whose
    pair's two cores each hold one half: core c of each rank pair holds rows
    c * r / 2 .. (c + 1) * r / 2 - 1 of the pair's ``source`` [r, hidden]. It
    sends them to the other core and to the other-parity core of each other
    local chip, which passes them to its own other core (die-to-die) as they
    land: every half crosses to each other chip once, and every rank's wires
    then hold every owner's rows. The wires ``[owners, r, hidden]`` keep the
    rows' own layout (halves of whole BF16 tiles), so the rows go by DMA alone:
    from ``source`` to the slots, and from ``source`` and the slots into
    ``destination``. ``in_flight``, if given, runs once this rank's sends have started, before any wait."""
    rank = jax.lax.axis_index("tp")
    owner, lane = (rank % 8) // 2, rank % 2
    owners, rows_per_owner = hbm_wires.shape[:2]
    assert hbm_wires.shape[1:] == source.shape and rows_per_owner % 32 == 0
    half = rows_per_owner // 2

    def rows_of(core):
        return pl.ds(pl.multiple_of(core * half, 16), half)

    def run(semaphores):
        mine = source.at[rows_of(lane)]

        def to_other_core(view, slot):
            # The other core is the only sender to this rank's semaphore 13: its own half, then its relays.
            copy = tpu.make_async_remote_copy(
                view, slot, sends.at[13], recvs.at[13], device_id=(rank ^ 1,), device_id_type=pl.DeviceIdType.MESH,
            )
            copy.start()
            return copy

        def fetch(source_owner, core, view):
            """Start the copy of ``view``, owner ``source_owner``'s core ``core`` half, into ``destination``."""
            rows = pl.ds(pl.multiple_of(source_owner * rows_per_owner + core * half, 16), half)
            copy = tpu.make_async_copy(view, destination.at[rows], semaphores.at[0])
            copy.start()
            return copy

        pair_copies = [to_other_core(mine, hbm_wires.at[owner, rows_of(lane)])]
        chip_copies = []
        for chip in range(1, owners):
            # Chip owner ^ chip's other-parity core: this rank is the only sender to its semaphore chip - 1.
            copy = tpu.make_async_remote_copy(
                mine, hbm_wires.at[owner, rows_of(lane)], sends.at[chip - 1], recvs.at[chip - 1],
                device_id=(rank ^ (2 * chip) ^ 1,), device_id_type=pl.DeviceIdType.MESH,
            )
            copy.start()
            chip_copies.append(copy)
        fetches = [fetch(owner, lane, mine)]
        if in_flight is not None:
            in_flight()
        for chip, copy in enumerate(chip_copies, 1):
            # Chip owner ^ chip's other-parity half has landed: relay it to the other core and fetch it.
            copy.wait_recv()
            landed = hbm_wires.at[owner ^ chip, rows_of(lane ^ 1)]
            pair_copies.append(to_other_core(landed, landed))
            fetches.append(fetch(owner ^ chip, lane ^ 1, landed))
        # The other core's half and its three relays: this core's lane's halves of the other chips.
        for copy in pair_copies:
            copy.wait_recv()
        fetches.append(fetch(owner, lane ^ 1, hbm_wires.at[owner, rows_of(lane ^ 1)]))
        for chip in range(1, owners):
            fetches.append(fetch(owner ^ chip, lane, hbm_wires.at[owner ^ chip, rows_of(lane)]))
        for copy in (*chip_copies, *pair_copies):
            copy.wait_send()
        for pending in fetches:
            pending.wait()

    pl.run_scoped(run, tpu.SemaphoreType.DMA((1,)))


def _signal_own_wire_free(pair_ready):
    """Before the pair's two cores mix their halves of the rows, tell the other
    core that this core's own wire is free: until this core reaches its mixture,
    earlier phases may still use that scratch, and only this core writes it."""
    rank = jax.lax.axis_index("tp")
    pl.semaphore_signal(pair_ready, 1, device_id=(rank ^ 1,), device_id_type=pl.DeviceIdType.MESH)


def _for_pair_half(pieces, split_piece, size, body):
    """``body(count, first, other)`` for this core's half of a pair split's ``pieces`` of ``size`` wire rows (core 0: pieces
    0 .. split_piece - 1, core 1: the rest): ``count`` pieces from wire row ``first``. ``other``, the sibling's half as
    ``(first, count)``, is None when the halves are equal: one body then serves both cores with a runtime ``first``;
    otherwise each core runs its own branch, whose swap receives wait for the sibling's half by its size."""
    rank = jax.lax.axis_index("tp")
    if 2 * split_piece == pieces:
        body(split_piece, pl.multiple_of((rank % 2) * (split_piece * size), 16), None)
        return
    halves = ((0, split_piece), (split_piece * size, pieces - split_piece))
    for core in range(2):
        pl.when(rank % 2 == core)(functools.partial(body, halves[core][1], halves[core][0], halves[1 - core]))


def _wait_pair_swap(copy, received):
    """Wait for a pair swap ``copy`` and for the sibling's swap into this core: ``received``, a descriptor of the sibling's
    half (:func:`_for_pair_half`'s ``other``), or None when the halves are equal and ``copy`` describes both."""
    if received is None:
        copy.wait()
    else:
        copy.wait_send()
        received.wait_recv()


def _local_pair_row_pieces(rows, hidden, scratch, sends, recvs, pieces, owners=4, pair_semaphores=None,
                           pair_ready=None, split_piece=None):
    """:func:`_gather_local_pair_rows` (``packed``) sent in ``pieces``:
    ``(send_piece, finish, store_pieces)``. ``send_piece(position, value)`` stores
    and sends that piece (``value`` None: the piece was already written by
    ``store_pieces(first, count, words, words_first)``, which stores pieces
    ``first .. first + count - 1`` from word rows ``words_first ..`` by
    :func:`_store_wire_pieces`);
    ``finish(destination, wait_scope)``, after the last one, waits and assembles the rows. With ``pair_semaphores`` (owners 4) the pair's two
    cores, which hold the same rows, each send only their half of the pieces
    (core 0: pieces 0 .. split_piece - 1, core 1: the rest; split_piece
    defaults to pieces / 2) and swap the halves of every other owner's wire as
    each lands. With ``pair_ready`` (a REGULAR semaphore) as well, each core
    calls ``send_piece`` for its own half only, which it also sends to the
    other core."""
    rank = jax.lax.axis_index("tp")
    halves_by_core = pair_ready is not None
    stride = 8 // owners
    owner = (rank % 8) // stride
    payload_rows = rows * hidden // 128
    size = payload_rows // pieces
    split = pair_semaphores is not None
    split_piece = pieces // 2 if split_piece is None else split_piece
    assert not split or (owners == 4 and 0 < split_piece < pieces and size % 16 == 0)
    assert split or not halves_by_core
    if halves_by_core:
        _signal_own_wire_free(pair_ready)
    wire = scratch.at[owner].bitcast(jnp.bfloat16)
    views = [wire.at[pl.ds(position * size, size), :] for position in range(pieces)]
    copies = [
        [
            tpu.make_async_remote_copy(
                view, view, sends.at[offset - 1], recvs.at[offset - 1],
                device_id=(rank ^ (stride * offset),), device_id_type=pl.DeviceIdType.MESH,
            )
            for offset in range(owners - 1, 0, -1)
        ]
        for view in views
    ]

    def store_pieces(first, count, rows_words, words_first):
        _store_wire_pieces(rows_words, words_first, count, scratch.at[owner].bitcast(jnp.uint32).at[
            pl.ds(first * size // 2, count * size // 2)])

    def send_piece(position, value):
        if value is not None:
            views[position][...] = value.reshape(size, 128)

        def start():
            for copy in copies[position]:
                copy.start()
            if halves_by_core:  # only the core that owns the piece calls send_piece
                if position in (0, split_piece):
                    pl.semaphore_wait(pair_ready, 1)
                tpu.make_async_remote_copy(
                    views[position], views[position], *pair_semaphores,
                    device_id=(rank ^ 1,), device_id_type=pl.DeviceIdType.MESH,
                ).start()

        if split:
            pl.when(rank % 2 == int(position >= split_piece))(start)
        else:
            start()

    def pair_copy(source, rows_at):
        view = source.at[rows_at, :]
        return tpu.make_async_remote_copy(
            view, view, *pair_semaphores, device_id=(rank ^ 1,), device_id_type=pl.DeviceIdType.MESH,
        )

    def wait_and_swap(count, first, other):
        # By count: every core waits count pieces from each owner, then swaps that owner's half.
        half = pl.ds(first, count * size)
        received = None if other is None else pl.ds(other[0], other[1] * size)
        swaps = []
        if halves_by_core:
            # This wire's halves, sent to and received from the other core (never started here).
            swaps.append((pair_copy(wire, half), None if received is None else pair_copy(wire, received)))
        for index, offset in enumerate(range(owners - 1, 0, -1)):
            for piece_copies in copies[:count]:
                piece_copies[index].wait()
            source = scratch.at[owner ^ offset].bitcast(jnp.bfloat16)
            swaps.append((pair_copy(source, half), None if received is None else pair_copy(source, received)))
            swaps[-1][0].start()
        for copy, received_copy in swaps:
            _wait_pair_swap(copy, received_copy)

    def finish(destination, wait_scope, owned_out=None):
        with _phase(wait_scope):
            if split:
                _for_pair_half(pieces, split_piece, size, wait_and_swap)
            else:
                for piece_copies in copies:
                    for copy in piece_copies:
                        copy.wait()
        if owned_out is not None:
            _store_wire_rows(scratch.at[owner].bitcast(jnp.uint32), owned_out, 0, rows)
        for source_owner in range(owners):
            _store_wire_rows(scratch.at[source_owner].bitcast(jnp.uint32), destination, source_owner * rows, rows)

    return send_piece, finish, store_pieces


def _pair_halves_in_place(destination, sends, recvs, pair_semaphores, pair_ready, owners=4):
    """The pre-attention gather of rows whose pair's two cores each hold one
    half, kept in the rows' own layout: ``(send_half, finish)``. Core c of
    local chip o holds rows c * r / 2 .. (c + 1) * r / 2 - 1 of the chip's r
    rows; ``send_half(core, value)`` (on core ``core``, ``value`` its rows)
    stores them at rows o * r + c * r / 2 .. of ``destination`` [owners * r,
    hidden] and copies them to the same rows on the same-parity core of each
    other local chip and on the other core, which ``finish(destination,
    wait_scope)`` relays each other chip's half to as it lands. The copies
    move whole row pairs of the BF16 tiles (no repacking). Another rank writes
    this rank's ``destination`` only once it has passed the previous layer's
    attention output reduction, which takes partials from every local rank,
    i.e. after this rank's attention has read it; the other core also waits
    for ``pair_ready`` first, as the pieces' gather does."""
    rank = jax.lax.axis_index("tp")
    owner, lane = (rank % 8) // 2, rank % 2
    rows_per_owner = destination.shape[0] // owners
    half = rows_per_owner // 2
    assert destination.shape[0] == owners * rows_per_owner and rows_per_owner % 16 == 0

    def rows_of(source_owner, core):
        return pl.ds(pl.multiple_of(source_owner * rows_per_owner + core * half, half), half)

    def to_pair(rows):
        return tpu.make_async_remote_copy(
            destination.at[rows], destination.at[rows], *pair_semaphores,
            device_id=(rank ^ 1,), device_id_type=pl.DeviceIdType.MESH,
        )

    _signal_own_wire_free(pair_ready)
    own = rows_of(owner, lane)
    # The same-parity core of chip owner ^ k is this rank's only sender to its semaphore k - 1.
    chip_copies = {
        k: tpu.make_async_remote_copy(
            destination.at[own], destination.at[own], sends.at[k - 1], recvs.at[k - 1],
            device_id=(rank ^ (2 * k),), device_id_type=pl.DeviceIdType.MESH,
        )
        for k in range(owners - 1, 0, -1)
    }

    def send_half(core, value):
        tile = destination.at[pl.ds(pl.multiple_of(owner * rows_per_owner, 16), rows_per_owner)]
        tile[core * half : (core + 1) * half] = value
        for copy in chip_copies.values():
            copy.start()
        pl.semaphore_wait(pair_ready, 1)
        to_pair(own).start()

    def finish(gathered, wait_scope):
        assert gathered is destination
        with _phase(wait_scope):
            pair_copies = [to_pair(own)]
            for k, copy in chip_copies.items():
                copy.wait_recv()
                pair_copies.append(to_pair(rows_of(owner ^ k, lane)))
                pair_copies[-1].start()
            # By count: the other core's half and its relays.
            for copy in pair_copies:
                copy.wait_recv()
            for copy in (*chip_copies.values(), *pair_copies):
                copy.wait_send()

    return send_half, finish


# Repeating-stack composition.

MOE = (
    "router",
    "router_bias",
    "latent_down",
    "latent_up",
    "latent_norm",
    "shared_gu",
    "shared_down",
    "expert_gu",
    "expert_gus",
    "expert_down",
    "expert_ds",
)
KDA = (
    "k_gate",
    "k_projection",
    "k_fb",
    "k_o",
    "k_conv",
    "k_a_log",
    "k_dt",
    "k_norm",
)
MLA = ("m_qa", "m_ka", "m_qb", "m_kb", "m_gate", "m_o", "m_qnorm", "m_knorm")
NORMS = ("attn_res", "mlp_res", "attn_norm", "ffn_norm")
EPILOGUE = ("output_res", "final_norm")
DENSE = ("dense_gu", "dense_down")  # layer 0's MLP, used when the stack includes layer 0
NAMES = MOE + KDA + MLA + NORMS


def _reciprocal_rms(values, epsilon):
    """``rsqrt(mean(values**2) + epsilon)`` of each row of an FP32 value, ``[rows, 1]``."""
    return jax.lax.rsqrt(jnp.mean(values * values, axis=1, keepdims=True) + epsilon)


def _residual_mixture_row(
    block_values,
    prefix_value,
    folded,
    active_block_count,
    *,
    epsilon,
    relaxed_reduction_order=False,
    block_rms=None,
):
    """Compute one row of the learned residual mixture.

    ``block_rms`` (relaxed order only): the snapshots' ``_reciprocal_rms``,
    ``[8, 1]``, cached since they last changed rather than reduced again.
    """
    if block_rms is not None and not relaxed_reduction_order:
        raise ValueError("a cached block RMS needs the relaxed reduction order")

    def normalized_scores(values, reciprocal_rms=None):
        scores = jnp.sum(values * folded[...], axis=1, keepdims=True)
        if reciprocal_rms is None:
            reciprocal_rms = _reciprocal_rms(values, epsilon)
        return scores * reciprocal_rms

    if relaxed_reduction_order:
        block_values = block_values.astype(jnp.float32)
        prefix_value = prefix_value.astype(jnp.float32)

        # Keeping the hidden-sized prefix separate avoids materializing and
        # reducing a nine-row tensor. This changes FP32 association and is
        # therefore intentionally restricted to the relaxed mode.
        scores = jnp.concatenate(
            (
                normalized_scores(block_values, block_rms),
                normalized_scores(prefix_value),
            ),
            axis=0,
        )
        values = None
    else:
        values = jnp.concatenate(
            (
                block_values,
                prefix_value,
            ),
            axis=0,
        ).astype(jnp.float32)
        scores = jnp.sum(values * folded[...], axis=1, keepdims=True)
        scores *= jax.lax.rsqrt(
            jnp.mean(values * values, axis=1, keepdims=True) + epsilon
        )

    residual_indices = jax.lax.broadcasted_iota(jnp.int32, (9, 1), 0)
    active = (residual_indices < active_block_count) | (
        residual_indices == 8
    )
    probabilities = jax.nn.softmax(
        jnp.where(active, scores, -jnp.inf), axis=0
    )
    if relaxed_reduction_order:
        mixed = jnp.sum(
            block_values * probabilities[:8], axis=0, keepdims=True
        ) + prefix_value * probabilities[8:9]
    else:
        mixed = jnp.sum(values * probabilities, axis=0, keepdims=True)
    return mixed.astype(jnp.bfloat16)


# Rows of one pass of _relaxed_residual_mixture_rows (one FP32 tile).
RESIDUAL_MIXTURE_ROWS = 8


def _sublane_merge(low, high, distance):
    """One butterfly level of two [8, 128] tiles: a sublane whose ``distance``
    bit is clear sums ``low`` with the sublane ``distance`` above it, a sublane
    whose bit is set sums ``high`` with the one ``distance`` below it."""
    clear = (jax.lax.broadcasted_iota(jnp.int32, low.shape, 0) & distance) == 0
    if distance == 4:
        mate = tpu.roll(jnp.where(clear, high, low), 4, 0)
    else:
        mate = jnp.where(clear, tpu.roll(low, 8 - distance, 0), tpu.roll(high, distance, 0))
    return jnp.where(clear, low, high) + mate


def _block_sublane_sums(values):
    """``jnp.sum(values, axis=0)`` of an [8, hidden] FP32 value, eight 128-lane
    blocks a tile: tile g's sublane k is block 8g + k's sum.

    Each sum adds the same pairs as the sublane reduction Mosaic lowers that
    sum to (rows k and k + 4, then 2 apart, then 1 apart), so it is bitwise
    the same, but each butterfly level runs on half as many tiles and the
    sums come out packed for one strided store per eight blocks.
    """
    if values.shape[1] % 128:
        raise ValueError(f"residual mixture: hidden {values.shape[1]} is not whole 128-lane blocks")
    blocks = [values[:, lane : lane + 128] for lane in range(0, values.shape[1], 128)]
    blocks += [jnp.zeros_like(blocks[0])] * (-len(blocks) % 8)
    tiles = []
    for g in range(0, len(blocks), 8):
        v = blocks[g : g + 8]
        even = _sublane_merge(_sublane_merge(v[0], v[4], 4), _sublane_merge(v[2], v[6], 4), 2)
        odd = _sublane_merge(_sublane_merge(v[1], v[5], 4), _sublane_merge(v[3], v[7], 4), 2)
        tiles.append(_sublane_merge(even, odd, 1))
    return tiles


def _residual_mixture_sums_shape(hidden, packed_sums):
    """The FP32 ``sums`` scratch of ``_relaxed_residual_mixture_rows``."""
    if packed_sums:
        return (hidden // 128 * RESIDUAL_MIXTURE_ROWS, 128)
    return (RESIDUAL_MIXTURE_ROWS, hidden)


def _relaxed_residual_mixture_rows(
    block_rows,
    prefix_rows,
    folded,
    active_block_count,
    sums,
    *,
    epsilon,
    packed_sums=True,
    block_rms=None,
):
    """The relaxed-order mixture of up to RESIDUAL_MIXTURE_ROWS rows, each row
    computed with the FP32 operations of ``_residual_mixture_row``.

    Per row only the [8, hidden] block terms run (their weighted sum lands in
    ``sums``); the prefix rows' score and weighted add run once over all rows'
    tiles rather than per row on one sublane of each vreg. ``block_rows(i)``
    is row i's snapshots, ``prefix_rows`` a [rows, hidden] ref, ``sums`` a
    ``_residual_mixture_sums_shape(hidden, packed_sums)`` FP32 ref: packed,
    row i's block j at row RESIDUAL_MIXTURE_ROWS * j + i, else row i at row i.
    ``block_rms(i)``, if given, is row i's cached ``block_rms`` of
    ``_residual_mixture_row``.
    """
    def normalized_scores(values, reciprocal_rms=None):
        scores = jnp.sum(values * folded[...], axis=1, keepdims=True)
        if reciprocal_rms is None:
            reciprocal_rms = _reciprocal_rms(values, epsilon)
        return scores * reciprocal_rms

    rows = prefix_rows.shape[0]
    blocks = prefix_rows.shape[1] // 128
    prefix_scores = normalized_scores(prefix_rows[...].astype(jnp.float32))
    residual_indices = jax.lax.broadcasted_iota(jnp.int32, (9, 1), 0)
    active = (residual_indices < active_block_count) | (residual_indices == 8)
    prefix_weights = []
    for row in range(rows):
        block_values = block_rows(row).astype(jnp.float32)
        reciprocal_rms = None if block_rms is None else block_rms(row)
        scores = jnp.concatenate(
            (normalized_scores(block_values, reciprocal_rms), prefix_scores[row : row + 1]),
            axis=0,
        )
        probabilities = jax.nn.softmax(
            jnp.where(active, scores, -jnp.inf), axis=0
        )
        weighted = block_values * probabilities[:8]
        if packed_sums:
            for g, tile in enumerate(_block_sublane_sums(weighted)):
                count = min(8, blocks - 8 * g)
                sums[pl.ds(RESIDUAL_MIXTURE_ROWS * 8 * g + row, count, stride=RESIDUAL_MIXTURE_ROWS)] = tile[:count]
        else:
            sums[pl.ds(row, 1)] = jnp.sum(weighted, axis=0, keepdims=True)
        prefix_weights.append(probabilities[8:9])
    if packed_sums:
        block_sums = jnp.concatenate(
            [sums[pl.ds(RESIDUAL_MIXTURE_ROWS * block, rows)] for block in range(blocks)], axis=1
        )
    else:
        block_sums = sums[:rows]
    mixed = block_sums + prefix_rows[...].astype(jnp.float32) * jnp.concatenate(
        prefix_weights, axis=0
    )
    return mixed.astype(jnp.bfloat16)


# DP held row counts whose snapshots are stored block by block, a block's rows
# on sublanes (_relaxed_residual_mixture_tile); others keep two rows a tile.
# At 24 (B48x4) and 32 (batch 256) each 16 held rows' eight blocks take eight tiles of their own.
RESIDUAL_SNAPSHOT_TILE_ROWS = (16, 24, 32)
# Rows a group of the B256 VMEM profile's normalization (one loop trip of ``normalize``). Its per-core
# mixtures (KernelConfig.dp_rows_mixed_by_core_shapes) give each core one group of the held rows.
NORMALIZE_GROUP_ROWS = 16
# Attention DP2 verify shapes (requests, rows per sequence) whose held rows'
# snapshots are stored block by block as well.
RESIDUAL_SNAPSHOT_TILE_SHAPES = ((8, 4), (16, 4), (24, 4), (32, 4))
# Of those, the shapes (sending rows as ready) whose post-attention mixture scores its snapshot blocks while the
# pre-attention gather's last pieces are in flight (store_block_scores), leaving the prefix row's score, the softmax and
# the weighted sum on the chain into the MoE-input gather. The B48x4 and B64x4 verifies score them while their
# pre-attention gather's wires are in flight (score_snapshot_tiles; B64x4: each core its rows').
RESIDUAL_BLOCK_SCORE_SHAPES = ((8, 4), (16, 4), (24, 4), (32, 4), (48, 4), (64, 4))
# Of those, the shapes whose pre-attention mixture's block scores are taken under the layer before's MoE-input gather
# (B48x4 and B64x4: while that gather's wires are in flight).
RESIDUAL_NEXT_SCORE_SHAPES = ((8, 4), (16, 4), (24, 4), (32, 4), (48, 4), (64, 4))
# Shapes under the B256 VMEM profile whose snapshot tiles stay in VMEM for the whole step, as below the profile, instead
# of streaming from their HBM home into every mixture and block score (the native B48x4 verify's tiles take 3.5 MiB,
# which its one-pass select's cap in KernelConfig.dsa_select_capped_tokens leaves free).
RESIDENT_SNAPSHOT_TILE_SHAPES = ((48, 4),)


def _sublane_tree_sum(values):
    """The sum of eight arrays associated as the reduction of one 8-sublane
    vreg (rotate by 4, 2 and 1, each followed by an add)."""
    return ((values[0] + values[4]) + (values[2] + values[6])) + (
        (values[1] + values[5]) + (values[3] + values[7])
    )


def _mixture_row_scores(values, folded, epsilon):
    """The mixture score of each row of an FP32 ``[rows, hidden]`` value (a snapshot block's rows or the prefix rows)."""
    scores = jnp.sum(values * folded[...], axis=1, keepdims=True)
    return scores * jax.lax.rsqrt(
        jnp.mean(values * values, axis=1, keepdims=True) + epsilon
    )


def _snapshot_block_scores(block_tile, folded, active_block_count, epsilon, rows=8):
    """The masked scores of the first ``rows`` of eight rows' snapshot blocks (-inf for a block not yet written),
    ``[rows, 1]`` each."""
    return [
        jnp.where(
            index < active_block_count,
            _mixture_row_scores(block_tile(index).astype(jnp.float32), folded, epsilon)[:rows],
            -jnp.inf,
        )
        for index in range(8)
    ]


def _relaxed_residual_mixture_tile(
    block_tile,
    prefix_rows,
    folded,
    active_block_count,
    store,
    never_false,
    *,
    epsilon,
    block_scores=None,
):
    """``store`` ``_relaxed_residual_mixture_rows`` of up to eight rows whose
    snapshots are stored block by block: ``block_tile(i)`` is block i of the
    eight rows, ``[8, hidden]`` with a row on each sublane. ``block_scores``,
    if given, holds ``_snapshot_block_scores`` already computed (block i's
    in lane i of an ``[8, 128]`` FP32 ref).

    Every row keeps the FP32 operations and order of ``_residual_mixture_row``:
    its block scores reduce one sublane of an ``[8, hidden]`` operand as
    there, and the sums over the softmax entries and over the weighted blocks,
    which reduce sublanes there, add whole arrays in that reduction's order
    instead of rotating each row's vregs. The weighted sum reloads the blocks
    in a region of its own (``never_false``), which spills less than keeping
    them live across the softmax.
    """
    rows = prefix_rows.shape[0]
    if block_scores is None:
        scores = _snapshot_block_scores(block_tile, folded, active_block_count, epsilon, rows)
    else:
        # Lane i's value back as an [8, 1] reduction result: the other lanes are -inf, so the maximum is that value.
        lane = jax.lax.broadcasted_iota(jnp.int32, block_scores.shape, 1)
        scores = [jnp.max(jnp.where(lane == index, block_scores[...], -jnp.inf), axis=1, keepdims=True)[:rows]
                  for index in range(8)]
    scores.append(_mixture_row_scores(prefix_rows[...].astype(jnp.float32), folded, epsilon))
    maximum = functools.reduce(jnp.maximum, scores)
    exponentials = [jnp.exp(score - maximum) for score in scores]
    # The nine-entry softmax sum adds entry 8 (a second vreg) to sublane 0 first.
    total = _sublane_tree_sum([exponentials[0] + exponentials[8], *exponentials[1:8]])
    probabilities = [value / total for value in exponentials]

    @pl.when(never_false)
    def weighted_sum():
        blocks = _sublane_tree_sum([
            block_tile(index).astype(jnp.float32)[:rows] * probabilities[index]
            for index in range(8)
        ])
        store((blocks + prefix_rows[...].astype(jnp.float32) * probabilities[8]).astype(jnp.bfloat16))


def _residual_mixture_by_row(
    blocks,
    prefix,
    destination,
    folded,
    active_block_count,
    *,
    batch_size,
    epsilon,
    relaxed_reduction_order=False,
):
    """Compute a residual mixture for a batch-leading input."""
    for batch_index in range(batch_size):
        destination[batch_index : batch_index + 1] = _residual_mixture_row(
            blocks[batch_index],
            prefix[batch_index : batch_index + 1],
            folded,
            active_block_count,
            epsilon=epsilon,
            relaxed_reduction_order=relaxed_reduction_order,
        )


# Stage fixed-size layer weights in the persistent projection/expert pool
# (KernelConfig.pooled_weights=False: scoped VMEM buffers).
POOLED_WEIGHTS = _config().pooled_weights
# From B32 a routed expert used by 2..COMPACT_ROWS rows runs gate/up and down on
# a compact tile of those rows, not the whole batch (the FP8 path's
# per-scale-block accumulation scales with it). C=4 does not compile.
COMPACT_ROWS = 8
# A routed expert used by one row (from B8) stages it via scalar compares and
# updates only that output row. KernelConfig.singleton_block (batch a multiple
# of 16) selects it from its aligned 16-row block instead of one branch per row;
# it and stage_blocks default to on at B16-B128.
SINGLETON_BLOCK = _config().singleton_block
STAGE_BLOCKS = _config().stage_blocks
# MXFP4 tiles: single-expert contraction block (multiple of 1024: scale rows
# stay 32-aligned), paired gate/up tile, and split MXU dot tile (multiple of
# 128; 0 = unsplit); split tiles keep the scale-reduction order.
MXFP4_DOT_TILE = _config().mxfp4_dot_tile
if MXFP4_DOT_TILE is not None and (MXFP4_DOT_TILE < 0 or MXFP4_DOT_TILE % 128):
    raise ValueError("KernelConfig.mxfp4_dot_tile must be zero or a positive multiple of 128")
MXFP4_BLOCK = _config().mxfp4_block
MXFP4_PAIR_TILE = _config().mxfp4_pair_tile
# KernelConfig.mxfp4_static_tile=T: unroll the single-expert MXFP4 product over
# static T-row tiles instead of a dynamic loop, keeping the unpacked tile small.
MXFP4_STATIC_TILE = _config().mxfp4_static_tile


# B16 runs routed experts on compact 8-row tiles.
B16_COMPACT_EXPERTS = _config().b16_compact_experts


def _compact_rows(batch_size):
    if batch_size == 16 and B16_COMPACT_EXPERTS and not COMPACT_ONLY:
        return 8
    return COMPACT_ROWS if batch_size >= 32 or batch_size in DP2_PLAIN_BATCHES else 0


COMPACT_ONLY = _config().compact_only

# Shared finishers keep the B16-B128 expert loop and its successor within
# IMEM (decode runs these batches without deduplicated HLO calls).
SHARED_EXPERT_FINISHERS = _config().shared_expert_finishers
# Grouped MXFP4 routes at B16-B128 keep the 2/4/8-row gate/up pairs but
# finish overflowing experts in eight-row passes; without the full-batch
# fallback the expert loop fits in IMEM next to its predecessor.
COMPACT_OVERFLOW = _config().compact_overflow
SHARED_SHARDS = _config().shared_shards
# KernelConfig.kda_staged=True (above B8, no attention DP): stage the KDA input
# and feature-gate projections in VMEM; with a state stream (above B16) the
# chunk loop is rolled into one pl.loop.
# TODO: derive separate staging/rolling rules for B32/B64 with 8-row chunks.
KDA_STAGED = _config().kda_staged
# Diagnostic: skip named parts of each layer; results are invalid (timing/hang
# bisection only). Every rank skips the same parts, so collectives stay paired.
DEBUG_SKIP = set(_config().debug_skip)


class _RowFunction:
    """``f[rows]`` evaluates ``f(rows)``: a per-chunk value computed from refs."""

    def __init__(self, function):
        self.function = function

    def __getitem__(self, rows):
        return self.function(rows)


def _shared_shards(batch_size):
    # B128 keeps only each lane's shared-expert output shard (VMEM).
    if SHARED_SHARDS is None:
        return batch_size in (128, 192, 256)
    return SHARED_SHARDS and batch_size > 32


def _use_compact_overflow(batch_size, *, group_pending_routes):
    return (
        COMPACT_OVERFLOW and not COMPACT_ONLY and SHARED_EXPERT_FINISHERS
        and (batch_size in (32, 64, 96, 128, *DP2_PLAIN_BATCHES) or (batch_size == 16 and B16_COMPACT_EXPERTS))
        and COMPACT_ROWS == 8
        and group_pending_routes
    )


def _expert_accumulator_rows(batch_size, *, group_pending_routes=False):
    """(gate/up, down) accumulator rows: the batch, or only the compact tiles."""
    capacity = _compact_rows(batch_size)
    if capacity and (COMPACT_ONLY or _use_compact_overflow(
        batch_size, group_pending_routes=group_pending_routes
    )):
        return 2 * capacity, capacity
    return batch_size, batch_size
MOE_PREPARE_WEIGHTS = ("latent_down", "shared_gu", "shared_down")
MLA_EXTRA_WEIGHTS = ("m_qb", "m_kb", "m_gate")


def _expert_slot_shape(value_shape, stream):
    """VMEM shape of an expert family's weight slots: four experts."""
    return (ROUTED_EXPERT_SLOTS if stream else 4, *value_shape[1:])


def _pool_layout(
    local_weights, *, alias_expert_scales: bool, pooled: bool,
    managed: bool = False, dense_bytes: int = 0, arena_extra: int = 0, attention_extra: int = 0,
    index_key_weight_bytes: int = 0,
    index_region_b_bytes: int = 0,
    kda_weights: tuple[str, ...] = KDA[:4],
    routed_stream: bool = False,
):
    """Byte offsets of every view in the projection/expert pool.

    Region A (from 0) holds, one phase at a time: the next layer's attention
    projections (KDA k_gate..k_o, or MLA q/kv-down), prefetched after the
    experts finish; the MLA output projection over the consumed q-down
    projection; the four routed-expert slots during the MoE. Region B (after
    A) holds the MLA q/kv-up and gate projections during attention, the
    latent-down and shared-expert weights during routing, and latent-up in the
    MoE tail (which overlaps the next layer's attention prefetch into A).
    ``index_key_weight_bytes``: Kimi-K3.1's index-key projection, placed after the
    output projection over the consumed q-down projection.
    ``index_region_b_bytes``: Kimi-K3.1's indexer views that follow the MLA
    projections in region B (``_dsa_layout``), part of the MLA lifetime.
    ``kda_weights``: the KDA projections with their own range (without k_o when
    its ring lies over the input ring's).
    """
    def storage(name, experts=False):
        value = local_weights[name]
        shape = _expert_slot_shape(value.shape, routed_stream) if experts else value.shape
        return pool_alias.storage_size(shape, value.dtype)

    expert_names = (
        ("expert_gu", "expert_gus", "expert_down", "expert_ds")
        if alias_expert_scales
        else ("expert_gu", "expert_down")
    )
    expert_bytes = sum(storage(name, experts=True) for name in expert_names)
    attention_bytes = max(
        sum(
            math.prod(local_weights[name].shape) * local_weights[name].dtype.itemsize
            for name in names
        )
        for names in (kda_weights, MLA[:2])
    )
    layout = {"pool_bytes": max(expert_bytes, attention_bytes)}
    if not pooled:
        return layout
    region_b = -(-layout["pool_bytes"] // 4096) * 4096
    # One layer's attention input projections, as laid out by pool_views.
    layout["attention_bytes"] = attention_extra + max(
        sum(storage(name) for name in names) for names in (kda_weights, MLA[:2])
    )
    if managed:
        # Region A is the arena the manager places the router, attention
        # projections, expert slots and dense slabs in.
        region_b = -(-max(expert_bytes, layout["attention_bytes"], dense_bytes) // 4096) * 4096
        region_b += arena_extra
        layout["arena_bytes"] = region_b
    end = region_b
    # Three disjoint lifetimes share region B: MLA attention, MoE routing and
    # shared expert, MoE tail.
    for names in (MLA_EXTRA_WEIGHTS, MOE_PREPARE_WEIGHTS, ("latent_up",)):
        offset = region_b
        for name in names:
            layout[name] = offset
            offset += storage(name)
        if names is MLA_EXTRA_WEIGHTS:
            offset += index_region_b_bytes
        end = max(end, offset)
    layout["m_o"] = 0
    if storage("m_o") > storage("m_qa"):
        raise ValueError("The MLA output projection must fit over the q-down projection")
    if index_key_weight_bytes:
        layout["index_key"] = storage("m_o")
        if storage("m_o") + index_key_weight_bytes > storage("m_qa"):
            raise ValueError("K3.1's index-key projection must fit over the q-down projection")
    layout["pool_bytes"] = end
    return layout


def _table_tokens(block_tables, pool) -> tuple[int, int]:
    """``(page_tokens, local_tokens)`` of ``[batch, pages]`` tables over a unified ``pool``: a row's local tokens
    are the most local pages any rank holds (local tables: every entry; global tables: rank 0's ceil(entries /
    GROUP))."""
    pages, page_tokens = int(block_tables.shape[1]), pool.shape[-3] * pool.shape[-2]
    return page_tokens, (-(-pages // mla_dcp.GROUP) if mla_dcp.GLOBAL_PAGES else pages) * page_tokens


def _dsa_view_shapes(batch_size, local_tokens, page_tokens, index_debug, sequence_rows=1, attention_dp=1):
    """Kimi-K3.1's indexer and select views by name (``dsa_decode.scratch_shapes``, ``dsa_select.scratch_shapes``
    for one pass of ``dsa_decode.select_rows`` rows of a DP group's ``batch_size``); with two passes (DP1 at 1M,
    DP2's 64 group rows at DCP16's local tokens) the second's selection and ``state`` with suffix ``_b``, with four
    (DP2's 128 group rows at wide tables) the later passes' with ``PASS_SUFFIXES``. DP2's passes mark their
    selections as bit words: two byte masks do not fit its attention allocation."""
    rows = dsa_decode.select_rows(batch_size, local_tokens, sequence_rows)
    words = attention_dp > 1 and rows < batch_size
    form = dsa_select.select_form(rows, local_tokens, batch_size // rows, sequence_rows)
    select = dsa_select.scratch_shapes(rows, local_tokens, form, words=words)
    shapes = {**dsa_decode.scratch_shapes(batch_size, local_tokens, page_tokens, index_debug, sequence_rows,
                                          query_head=attention_dp == 1, attention_heads=3 * attention_dp), **select}
    for suffix in PASS_SUFFIXES[1:batch_size // rows]:
        shapes.update({f"{name}{suffix}": select[name] for name in (*SELECTION_VIEWS, "state") if name in select})
    return shapes


SELECTION_VIEWS = ("mask", "words", "summary", "count")  # the select's marked selection (dsa_select.scratch_shapes)
PASS_SUFFIXES = ("", "_b", "_c", "_d")  # each score-and-select pass's selection and state views, by pass
SCORER_INPUT_VIEWS = ("queries", "weights", "fields")  # the indexer views only the scorer reads (dsa_decode.scratch_shapes)


def _dsa_region_b_names(attention_dp: int) -> tuple[str, ...]:
    """The indexer views ``_dsa_layout`` places in region B (attention DP
    forms its index queries with its query-up shards: no ``query_head``)."""
    return ("query_head", "ring") if attention_dp == 1 else ("ring",)


def _dsa_region_b_bytes(group_rows: int, local_tokens: int, page_tokens: int, sequence_rows: int, attention_dp: int) -> int:
    """Bytes attention DP reserves for its region-B indexer views (``_dsa_region_b_names``; the ring unless it overlays
    the attention allocation, ``dsa_decode.ring_in_attention``)."""
    shapes = dsa_decode.scratch_shapes(group_rows, local_tokens, page_tokens, False, sequence_rows,
                                       query_head=attention_dp == 1)
    in_attention = dsa_decode.ring_in_attention(group_rows, local_tokens, sequence_rows)
    return sum(pool_alias.storage_size(shapes[name][0], jnp.dtype(shapes[name][1]))
               for name in _dsa_region_b_names(attention_dp) if not (in_attention and name == "ring"))


def _dsa_layout(pool_layout, pool_weights, *, batch_size, local_tokens, page_tokens, index_debug,
                index_key_weight_bytes, sequence_rows=1, attention_dp=1, allow_overflow=False,
                scores_over_output=False):
    """Byte offsets of Kimi-K3.1's indexer views (``dsa_decode.scratch_shapes``) in the projection/expert pool,
    and the two ranges they stay in (``region_b``, ``region_a``) with where each ends (``region_*_end``):

    - region B's tail after the MLA up/gate projections, free for the whole MLA layer (MoE prepare and latent-up
      load after the attention): ``query_head`` and ``ring``, absolute offsets, DMA'd at the layer start;
    - an MLA layer's attention allocation after the output and index-key projections over the consumed q-down
      projection: ``queries``, ``weights``, ``fields``, ``scores``, ``new_scores``, the select's ``mask``,
      ``bounds``, ``state`` and ``histogram`` (``dsa_select.scratch_shapes``) and with ``index_debug``
      ``dsa_decode.DEBUG_VIEWS``, offsets from the allocation, written only once the q- and kv-down dots are done;
      block-major in one pass (``dsa_decode.ring_in_attention``) also ``ring``, over the select's views, which the
      select first writes after the scorer's last read of the ring;
    - bit words in two or four passes (``_dsa_view_shapes``): each pass's selection and ``state`` over its rows'
      half (quarter) of ``weights``, which the pass's select first writes after the pass's scorer's last read of
      those rows;
    - with ``scores_over_output`` ``SCORER_INPUT_VIEWS`` over the output projection, whose copy then starts after
      the select, and ``scores`` after them, also over the index-key projection, which is projected before the
      scorer stores; the other allocation views after both projections and ``scores``. In passes only ``scores``
      (dead after the last pass's select) goes there: each pass's selection stays over its rows of ``weights``."""
    shapes = _dsa_view_shapes(batch_size, local_tokens, page_tokens, index_debug, sequence_rows, attention_dp)
    size = {name: pool_alias.storage_size(shape, jnp.dtype(dtype)) for name, (shape, dtype) in shapes.items()}
    gate = pool_weights["m_gate"]
    region_a = pool_layout["index_key"] + index_key_weight_bytes
    layout = {}
    if scores_over_output:
        offset = pool_layout["m_o"]
        for name in (*SCORER_INPUT_VIEWS, "scores") if "state_b" not in shapes else ("scores",):
            layout[name], offset = offset, offset + size[name]
        if layout["scores"] > pool_layout["index_key"]:
            raise ValueError("K3.1's scorer inputs must fit over the output projection")
        region_a = max(region_a, offset)
    layout.update({
        "region_b": (pool_layout["m_gate"] + pool_alias.storage_size(gate.shape, gate.dtype), pool_layout["pool_bytes"]),
        "region_a": (region_a, pool_layout["attention_bytes"]),
    })
    suffixes = tuple(suffix for suffix in PASS_SUFFIXES if "state" + suffix in shapes)
    over_weights = ()
    if "words_b" in shapes:
        over_weights = tuple(name + suffix for suffix in suffixes for name in (*SELECTION_VIEWS, "state")
                             if name + suffix in shapes)
    a_names = tuple(name for name in (
        "queries", "weights", "fields", "scores", "new_scores",
        *(name for name in SELECTION_VIEWS if name in shapes), "bounds", "state", "histogram",
        *(f"{name}{suffix}" for suffix in suffixes[1:] for name in (*SELECTION_VIEWS, "state")
          if f"{name}{suffix}" in shapes),
        *(dsa_decode.DEBUG_VIEWS if index_debug else ())) if name not in over_weights and name not in layout)
    in_attention, ring_end = dsa_decode.ring_in_attention(batch_size, local_tokens, sequence_rows), 0
    b_names = tuple(name for name in _dsa_region_b_names(attention_dp) if not (in_attention and name == "ring"))
    for region, names in (("region_b", b_names), ("region_a", a_names)):
        start, end = layout[region]
        offset = start
        for name in names:
            if in_attention and name == "mask":
                layout["ring"], ring_end = offset, offset + size["ring"]
            layout[name], offset = offset, offset + size[name]
            if in_attention and name == "histogram":
                offset = max(offset, ring_end)
        if offset > end and not (allow_overflow and region == "region_a"):
            raise ValueError(f"K3.1's indexer views need {offset - start} bytes in {region}, {end - start} are free")
        layout[f"{region}_end"] = offset
    if len(suffixes) > 2:  # quarters: pass g's views over its rows' quarter of weights
        part = size["weights"] // len(suffixes)
        for g, suffix in enumerate(suffixes):
            start = offset = layout["weights"] + g * part
            for name in (*SELECTION_VIEWS, "state"):
                if name + suffix in over_weights:
                    layout[name + suffix], offset = offset, offset + size[name + suffix]
            if offset > start + part:
                raise ValueError(f"K3.1's select views need {offset - start} bytes over {part} of weights")
        return layout
    half = size["weights"] // 2
    for start, suffix in ((layout["weights"], ""), (layout["weights"] + half, "_b")):
        offset = start
        for name in over_weights:
            if name.endswith("_b") == bool(suffix):
                layout[name], offset = offset, offset + size[name]
        if offset > start + half:
            raise ValueError(f"K3.1's select views need {offset - start} bytes over {half} of weights")
    return layout


def _vmem_bytes(spec) -> int:
    """Tiled VMEM bytes of a scratch spec (0 for semaphores and SMEM)."""
    if str(getattr(spec, "memory_space", "")) != "vmem":
        return 0
    shape, itemsize = tuple(spec.shape), jnp.dtype(spec.dtype).itemsize
    if len(shape) < 2:
        return -(-math.prod(shape) * itemsize // 512) * 512
    packing = max(1, 4 // itemsize)
    rows, tile_rows = shape[-2], 8 * packing
    if rows < tile_rows:
        # Short second-minor dimensions use smaller native tiles (1 row for
        # 32-bit types, 2 or 4 for BF16), as in the compiler's reports.
        padded = max(packing, 1 << (rows - 1).bit_length())
    else:
        padded = -(-rows // tile_rows) * tile_rows
    return math.prod(shape[:-2]) * padded * (-(-shape[-1] // 128) * 128) * itemsize


VMEM_LIMIT_BYTES = _config().vmem_limit_mb * 1024**2
# Register-allocator spill slots are one program-wide VMEM area the compiler
# sizes; the budget only warns against this reserve.
VMEM_SPILL_RESERVE_BYTES = int(_config().vmem_spill_reserve_mb * 1024**2)


def _vmem_budget(persistent, regions, *, limit=None, spill_reserve=None):
    """Check a static VMEM plan and render it as a table.

    ``persistent`` is [(name, spec)], live for the whole kernel. ``regions`` is
    {region: ([(name, spec)] held for the region, [[(name, spec)], ...] nested
    alternatives)}; regions never overlap each other, and a region's nested
    alternatives never overlap each other. Returns (report, peak bytes).
    """
    limit = VMEM_LIMIT_BYTES if limit is None else limit
    spill_reserve = VMEM_SPILL_RESERVE_BYTES if spill_reserve is None else spill_reserve
    mib = lambda value: f"{value / 2**20:8.2f}"  # noqa: E731
    lines = ["persistent VMEM (MiB):"]
    persistent_bytes = 0
    for name, spec in persistent:
        size = _vmem_bytes(spec)
        persistent_bytes += size
        if size >= 64 * 1024:
            lines.append(f"  {mib(size)}  {name} {tuple(spec.shape)} {jnp.dtype(spec.dtype).name}")
    lines.append(f"  {mib(persistent_bytes)}  total (entries under 64 KiB included)")
    peaks = {}
    for region, (held, nested) in regions.items():
        held_bytes = sum(_vmem_bytes(spec) for _, spec in held)
        nested_bytes = [sum(_vmem_bytes(spec) for _, spec in alternative) for alternative in nested]
        peaks[region] = held_bytes + max(nested_bytes, default=0)
        lines.append(f"scoped region {region}: peak {mib(peaks[region]).strip()} MiB")
        for name, spec in held:
            if _vmem_bytes(spec) >= 64 * 1024:
                lines.append(f"  {mib(_vmem_bytes(spec))}  {name}")
        for alternative, size in zip(nested, nested_bytes):
            if size:
                lines.append(f"  {mib(size)}  nested: {', '.join(name for name, _ in alternative)}")
    worst = max(peaks, key=peaks.get) if peaks else None
    peak = persistent_bytes + (peaks[worst] if worst else 0)
    lines.append(
        f"peak {mib(peak).strip()} MiB (persistent + {worst}) + spill reserve "
        f"{mib(spill_reserve).strip()} of {mib(limit).strip()} MiB"
    )
    return "\n".join(lines), peak


def _mla_scoped_scratch(
    local_weights,
    *,
    batch_size: int,
    sequence_rows: int,
    dcp_heads: int = 3,
    dcp_dtype=jnp.bfloat16,
    dcp_page_tokens=256,
    index_scores: bool = False,
    index_debug: bool = False,
    index_gather: bool = False,
):
    """Transient MLA resources allocated once around each layer invocation
    (placeholders for the workspace's cache fields, ``mla_dcp.scoped_scratch``
    last; ``dcp_heads`` per rank); Kimi-K3.1's indexer SMEM and semaphores after them."""
    cache = (
        tpu.VMEM((8, 128), jnp.bfloat16),
        tpu.VMEM((8, 128), jnp.bfloat16),
        tpu.SemaphoreType.DMA((1,)),
    )
    return (
        *(
            ()
            if POOLED_WEIGHTS
            else (tpu.VMEM(local_weights[name].shape, local_weights[name].dtype) for name in MLA[2:6])
        ),
        *cache,
        tpu.VMEM((batch_size, 3, 256), jnp.bfloat16),
        tpu.VMEM((batch_size, 384), jnp.bfloat16),
        tpu.VMEM((batch_size, 3, 256), jnp.bfloat16),
        tpu.VMEM((batch_size, 3, 128), jnp.bfloat16),
        tpu.VMEM((batch_size, 3, 1), jnp.float32),
        tpu.VMEM((batch_size, 3, 1), jnp.float32),
        tpu.VMEM((batch_size, 3, 128), jnp.float32),
        # The DCP page buffers by batch (mla_dcp.target_page_plan; DcpAttention
        # reads the span and the buffers from the shape).
        *mla_dcp.scoped_scratch(batch_size, heads=dcp_heads,
                                cache_dtype=dcp_dtype, page_tokens=dcp_page_tokens, sequence_rows=sequence_rows,
                                native=(index_scores and dcp_dtype == jnp.float8_e4m3fn
                                        and (dcp_heads == mla_dcp.HEADS_PER_RANK
                                             and mla_dcp.verify_shape(batch_size, sequence_rows)
                                             in ((1, 8), (2, 4), (2, 8), (8, 4), (16, 4))
                                             or index_gather and mla_dcp.native_dp2_verify(
                                                 batch_size, dcp_heads, sequence_rows, dcp_dtype))),
                                compact_new_rows=(_four_ring_slots(index_scores, batch_size, sequence_rows)
                                                  or mla_dcp.gathered_ring(batch_size, dcp_heads, sequence_rows,
                                                                           index_gather)),
                                gathered=index_gather,
                                **mla_dcp.target_page_plan(batch_size, dcp_heads, sequence_rows, dcp_dtype,
                                                           index_keys=index_scores, gathered=index_gather)),
        *(dsa_decode.scoped_scratch(batch_size, index_debug, dsa_decode.semaphore_ring(batch_size, sequence_rows),
                                    sequence_rows)
          if index_scores else ()),
        *(dsa_select.scoped_scratch() if index_scores else ()),
        *(dsa_gather.scoped_scratch(batch_size, sequence_rows) if index_gather else ()),
        # The two-stage combine's buffers, last.
        *mla_dcp.host_combine_scratch(batch_size, dcp_heads, index_keys=index_scores, cache_dtype=dcp_dtype,
                                      sequence_rows=sequence_rows),
    )


def _moe_scoped_scratch(
    local_weights,
    *,
    batch_size: int,
    alias_expert_scales: bool,
    token_scatter_output: bool,
    token_scatter_owners: int = 4,
    shard_routing: bool = False,
    group_pending_routes: bool = False,
):
    """Transient MoE resources not held in the shared projection/expert pool."""
    routed_stream = _routed_stream(batch_size)
    gate_up = local_weights["expert_gu"]
    down = local_weights["expert_down"]
    latent_size = local_weights["latent_norm"].shape[-1]
    expert_input_size, expert_width = _expert_dims(gate_up.shape, down.shape)
    expert_output_size = down.shape[-1]
    accumulator_rows = _expert_accumulator_rows(
        batch_size, group_pending_routes=group_pending_routes
    )
    scale_scratch = () if alias_expert_scales else (
        tpu.VMEM(_expert_slot_shape(local_weights["expert_gus"].shape, routed_stream), local_weights["expert_gus"].dtype),
        tpu.VMEM(_expert_slot_shape(local_weights["expert_ds"].shape, routed_stream), local_weights["expert_ds"].dtype),
    )
    owners = token_scatter_owners
    output_shape = (
        # scratch-tree experiment (VAR_SHARED_OUT_ALIAS): four extra slots in front hold, with the four send slots, the shared outputs
        (owners + 8 + (4 if _vmem_profile() else 0), batch_size // owners * 1024 // 128, 128)
        if token_scatter_output
        else (batch_size, 8192)
    )
    return (
        *(
            ()
            if POOLED_WEIGHTS
            else (tpu.VMEM(local_weights["latent_up"].shape, local_weights["latent_up"].dtype),)
        ),
        tpu.SemaphoreType.DMA,
        tpu.SemaphoreType.DMA((4, 4)),
        *scale_scratch,
        tpu.VMEM((batch_size, 128), jnp.int32),
        tpu.VMEM((batch_size, 128), jnp.float32),
        tpu.VMEM((batch_size, 128), jnp.int32),
        tpu.VMEM((batch_size, 128), jnp.float32),
        tpu.VMEM((batch_size, 1024), jnp.float32),
        (tpu.VMEM((8, 128), jnp.float32) if _vmem_profile()  # scratch-tree experiment: a view of output transport
         else tpu.VMEM((batch_size, 1024 if _shared_shards(batch_size) else 7168), jnp.float32)),
        tpu.VMEM((batch_size, latent_size), jnp.float32),
        tpu.VMEM(_loop_shape(accumulator_rows[0], 4 * expert_width, routed_stream), jnp.float32),
        tpu.VMEM(_loop_shape(accumulator_rows[1], expert_output_size, routed_stream), jnp.float32),
        tpu.VMEM((batch_size, 128), jnp.int32),
        *(
            (tpu.VMEM(_loop_shape(_compact_rows(batch_size), expert_input_size, routed_stream), jnp.float32),) * 2
            if _compact_rows(batch_size)
            else (tpu.VMEM(_loop_shape(1, expert_input_size, routed_stream), jnp.bfloat16),) * 2
        ),
        tpu.SemaphoreType.DMA((10,)),
        tpu.SemaphoreType.DMA((10,)),
        tpu.VMEM(output_shape, jnp.bfloat16),
        tpu.SemaphoreType.DMA((8,) if token_scatter_output else (2,)),
        tpu.SemaphoreType.DMA((8,) if token_scatter_output else (2,)),
        tpu.SemaphoreType.DMA((2,)),
        tpu.SemaphoreType.DMA((24,)),  # the latent gather's receives: 12 source kinds (moe's latent_shard_copy) x 2 parities
        *(
            (
                tpu.VMEM((batch_size // 4, 128), jnp.float32),
                tpu.VMEM((batch_size, 128), jnp.float32),
            )
            if shard_routing
            else ()
        ),
    )


# Shard the MoE router's top-k over the local rank pairs in the four-owner
# token-scatter layout (KernelConfig.shard_routing=True).
SHARD_ROUTING = _config().shard_routing


def streams_kda_state(batch_size):
    """Whether the stack streams KDA state through row-chunk buffers."""
    return batch_size > 16


def kda_inplace_writes(*, batch_size, attention_dp, sequence_rows, slot_reads, state_row):
    """Whether the stack writes KDA post-states into their bank slots itself
    (KernelConfig.kda_inplace_writes: DP1 or DP2 plain decode with streamed
    state and slot reads). Verify steps keep the deferred commit."""
    return (_config().kda_inplace_writes and slot_reads and attention_dp in (1, 2)
            and streams_kda_state(batch_size) and sequence_rows == 1 and state_row is None)


def stack(
    prefix,
    embedding,
    weights,
    states,
    positions,
    *,
    batch_size,
    layers=93,
    eps=1e-5,
    residual_reduction_order: Literal["reference", "row", "relaxed"] = "reference",
    mla_cache_batch_tile_size: int | None = None,
    alias_expert_scales: bool = False,
    attention_token_scatter: bool = False,
    moe_token_scatter_output: bool = False,
    moe_routed_reduce_scatter: bool = False,
    sequence_parallel_pre_attention: bool = False,
    gate_first_kda_projection: bool = True,
    sequence_rows: int = 1,
    aux_hidden_layers: tuple[int, ...] = (),
    aux_capture: Literal["layer", "attention", "mixture_input"] = "layer",
    include_layer_zero: bool = False,
    state_row=None,
    attention_dp: int = 1,
    attention_projection_schedule: Literal["default", "mla_up_double"] = "default",
    mla_commit_tile_size: int | None = None,
    sequence_parallel_size: int = 4,
    shard_routing: bool | None = None,
    block_tables=None,
    dcp_pool_map: tuple[int, ...] | None = None,
    dcp_owner_table: tuple[int, ...] | None = None,
    state_slots=None,
    live_rows=None,
    index_cache=None,
    index_debug: bool = False,
    embedding_owners=None,
    index_tokens: int = 0,
    select_seeds=None,
    recurrent_post_states=None,
    carried_sources=None,
    recurrent_post_sources=None,
    convolution_post_states=None,
    stacked_norms: tuple[tuple[str, ...], ...] = (),
):
    """Fuse the decoder layers while keeping a native batch tile in VMEM.

    The MLA cache is vLLM's unified pools, read in place with decode context
    parallelism (``mla_dcp``): ``states`` is ``(conv, recurrent, *pools)``,
    MLA layer ``m`` in ``pools[dcp_pool_map[m]]``, ``block_tables`` (int32
    ``[batch_size, pages]``) the rows' tables. The pools stay read-only: in
    place of an updated cache the kernel returns each row's new latent for
    every MLA layer, ``[batch, 24, H, 256]`` / ``[batch, 24, H, 128]`` (``H >=
    3`` padded heads; ``paged.commit_latent_rows`` commits them). Nothing is
    aliased: XLA copies every operand a communicating kernel updates in
    place, so the KDA states come back as fresh outputs too.

    With the token-scatter / sequence-parallel layout, ``sequence_parallel_size``
    local row owners (4: rank pairs; 8: single ranks; 1: every rank, at
    attention DP2's B2 and B4), replicated across the hosts, each own batch_size /
    size rows for the per-token work.

    Layers 1..L-1 by default; with ``include_layer_zero`` the loop starts at
    layer 0 (``prefix`` is then the embedding; its KDA runs on the common
    attention path and a dense MLP streamed through the weight pool replaces
    the mixture of experts), which needs ``weights["dense_gu"]`` and
    ``weights["dense_down"]``. ``state_row`` (a traced int32 scalar, one
    sequence per tile only) selects the row of the KDA input states to read
    for the sequence's first row instead of a pre-selected state copy.

    ``state_slots`` (int32 ``[batch_size]``): ``states[:2]`` are the
    whole KDA slot arrays ``[slots, 69, ...]`` and row ``b`` reads its input
    state from slot ``state_slots[b]`` (DP2 indices include the head-shard
    bank offset and follow shard-major group rows; with ``state_row``, slot
    ``state_slots[state_row]``), instead of the caller gathering the rows
    first. The updated states are still returned per row. Needs
    ``state_row`` or ``batch_size`` > 4 with DP1, B2..B128 with DP2 or
    B32..B128 with DP4.

    ``index_cache`` (Kimi-K3.1, required with its index-key projection): the
    index-key cache ``[blocks, 24, tokens + 32, 128]`` uint8, a read-only
    operand after the states (the op commits the new keys after the stack).
    ``index_debug`` adds the indexer's check outputs after the seven
    (``dsa_decode.DEBUG_OUTPUTS``, per MLA layer). ``index_tokens``: the
    local tokens a row the indexer's views hold, ``dsa_decode.capped_tokens``
    (one pass where the table's width would split the select in halves),
    valid only for steps whose rows all fit them (``dsa_decode.fits_capped``;
    :func:`decode_local` chooses); default the table's. ``select_seeds`` (Kimi-K3.1 under
    attention DP or at the DCP32 verifies of ``mla_dcp.SEEDED_SELECT_SHAPES``): int32 ``[24, 128]``, MLA layer ``m``'s seed
    key of group row (at DP1 select slot) ``r`` at ``[m, r]``
    (``dsa_select.SelectForm.seeded``, the same on every member of the DCP group); the stack
    returns the seeds its selects leave after every other output.

    ``recurrent_post_states`` (verifies): an f32 ``[rows >= batch_size, 69, 3, 128, 128]``
    operand that receives the rows' recurrent post-states in place (rows ``0 .. batch_size``),
    not aliased, so a caller that hands them to a later op can keep them in a buffer it
    donates through; the recurrent post-state output is then a one-row placeholder.
    A communicating kernel's live-out output is copied whole, as an aliased operand is.
    ``carried_sources`` (attention DP verifies streaming their KDA state from ``state_slots``,
    with ``recurrent_post_states``): int32 ``[batch_size]``; row ``b``'s sequence starts from
    the recurrent state in row ``carried_sources[b]`` of ``recurrent_post_states`` (the
    previous verify's, whose commit was carried) where that is not -1, else from its slot.
    That row lies among the sequence's own rows, which it reads before it writes them.
    ``recurrent_post_sources`` (with it, attention DP; int32 ``[batch_size]``, one entry per
    KDA state row): a sequence whose first row's entry ``r >= 0`` reads its input recurrent
    state from row ``r`` of ``recurrent_post_states`` (where the last verify left it), not
    from its slot; ``r`` must be one of the sequence's own rows.
    ``convolution_post_states`` (with ``recurrent_post_states``): a bf16 ``[rows >= batch_size,
    69, 3, 3, 4, 128]`` operand that receives the convolution post-states the same way (the
    output a one-row placeholder); with ``recurrent_post_sources`` such a sequence also reads
    its input convolution history from row ``r`` of it.
    ``stacked_norms``: groups of :data:`NORMS` families passed as one operand, concatenated on
    the layer axis in group order, under every name of the group (not a slice a family, which
    the caller would copy each step): a family reads layer ``l`` at row ``position * layers + l``.
    ``m_qnorm`` and ``m_knorm`` may both be the MLA norm rows as one ``[MLA layers, query + key
    lanes]`` operand (``dsa.pack_mla_norms``' lanes, FP32 so a layer's row reads in place).
    ``k_conv`` and ``k_dt`` may have their 3-row axis padded to 4 rows (the padding is never read).
    """
    _set_vmem_profile(batch_size)
    norm_offsets = {}
    for group in stacked_norms:
        for position, name in enumerate(group):
            if name not in NORMS or weights[name].shape[0] != len(group) * layers:
                raise ValueError(f"stacked_norms {group}: {len(group)} x {layers} rows of NORMS families")
            norm_offsets[name] = position * layers
    if not 1 <= batch_size <= MAX_BATCH:
        raise ValueError(f"The fused decoder stack supports batch sizes from 1 to {MAX_BATCH}")
    if include_layer_zero and any(name not in weights for name in DENSE):
        raise ValueError("include_layer_zero needs the dense MLP weights")
    select_state_row = state_row is not None
    embedding_send = embedding_owners is not None
    if embedding_send:
        # ``embedding``: this rank's rows as BF16 column halves in 32-bit words; ``embedding_owners``: each row's rank.
        prefix = jax.ShapeDtypeStruct((batch_size, 2 * embedding.shape[1]), jnp.bfloat16)
    if block_tables is None or dcp_pool_map is None:
        raise ValueError("The stack takes block_tables and dcp_pool_map (vLLM's unified pools)")
    pool_map = tuple(dcp_pool_map)
    if len(dcp_pool_map) != MLA_LAYERS or len(states) != 2 + 1 + max(dcp_pool_map):
        raise ValueError("The stack takes (conv, recurrent, *pools) and a pool per MLA layer")
    from vllm_torchtpu.megakernel.kimi_k3.layout import cache_layout
    layout = cache_layout(str(states[2].dtype))
    if any(pool.shape[1:] != layout.block_shape or pool.dtype != states[2].dtype for pool in states[2:]):
        raise ValueError(f"unified pools must match {layout.block_shape} {layout.dtype}")
    if block_tables.shape[0] != batch_size or block_tables.ndim != 2:
        raise ValueError("block_tables must be [batch_size, pages]")
    if attention_dp != 1 and mla_dcp.GROUP * attention_dp != 32:
        raise ValueError(
            "Attention DP needs DCP over each DP group (KernelConfig.dcp_group = 32 / dp)"
        )
    # Attention DP always runs with DP row ownership: a rank's residual stream
    # holds only its own rows of its DP group.
    attention_dp_ownership = attention_dp > 1
    paged_pages = int(block_tables.shape[1])
    page_tokens, local_tokens = _table_tokens(block_tables, states[2])
    if select_state_row and sequence_rows != batch_size:
        raise ValueError("state_row selection needs one sequence per tile")
    first_layer = 0 if include_layer_zero else 1
    dense_names = DENSE if include_layer_zero else ()
    if not 1 <= sequence_rows <= batch_size or batch_size % sequence_rows:
        raise ValueError("sequence_rows must divide the batch")
    if sequence_rows > 1:
        # Rows of one sequence share one MLA cache entry, so the cache is never
        # tiled by rows; the other batch options act on rows and stay valid.
        mla_cache_batch_tile_size = batch_size
    aux_hidden_layers = tuple(aux_hidden_layers)
    if any(not 1 <= index <= layers - 1 for index in aux_hidden_layers) or len(
        set(aux_hidden_layers)
    ) != len(aux_hidden_layers):
        raise ValueError(
            "aux_hidden_layers are distinct layer ids in 1..layers-1; id L "
            "captures the residual stream entering layer L"
        )
    if aux_capture not in ("layer", "attention", "mixture_input"):
        raise ValueError("aux_capture must be 'layer', 'attention' or 'mixture_input'")
    if aux_capture != "layer" and attention_token_scatter:
        raise ValueError("Attention-point aux capture needs complete prefix rows")
    b4_attention_gather = (
        B4_ATTENTION_GATHER and batch_size == 4 and not attention_token_scatter
    )
    if residual_reduction_order not in ("reference", "row", "relaxed"):
        raise ValueError(
            "residual_reduction_order must be 'reference', 'row', or 'relaxed'"
        )
    mla_cache_batch_tile_size = mla_cache_batch_tile_size or batch_size
    if not 1 <= mla_cache_batch_tile_size <= batch_size:
        raise ValueError("MLA cache batch tile size must be within the batch")
    if batch_size % mla_cache_batch_tile_size:
        raise ValueError("MLA cache batch tile size must divide the batch")
    if attention_token_scatter and batch_size not in (4, *SCATTER_BATCHES) and not (
        attention_dp > 1 and batch_size == 2
    ):
        raise ValueError("Attention token scatter requires batch size 4, 8 or 16, or attention DP's B2")
    if moe_token_scatter_output and not (
        attention_token_scatter and (batch_size in SCATTER_BATCHES or sequence_parallel_size < 4)
    ):
        raise ValueError(
            "MoE token-scattered output requires B8 attention token scatter"
        )
    if moe_routed_reduce_scatter and batch_size not in (6, *SCATTER_BATCHES):
        raise ValueError("MoE routed reduce-scatter requires batch size 6, 8 or 16")
    if sequence_parallel_pre_attention and not moe_token_scatter_output:
        raise ValueError(
            "Sequence-parallel pre-attention requires B8 MoE token scatter"
        )
    sp_owners = sequence_parallel_size
    # Rows of each local row owner of attention DP's layout (a rank pair, or
    # at DP2 B2/B4 every rank: all rows).
    tokens_per_pair = (
        batch_size // (sp_owners if attention_dp > 1 else 4) if attention_token_scatter else 0
    )
    if sp_owners not in (1, 4, 8):
        raise ValueError("sequence_parallel_size must be 1 (attention DP2 B2/B4), 4 (rank pairs) or 8 (ranks)")
    if sp_owners == 1 and not (attention_dp == 2 and batch_size in (2, 4)):
        raise ValueError("One row owner is attention DP2's B2/B4 layout")
    if sp_owners == 8 and not (
        attention_token_scatter and batch_size % 8 == 0 and attention_dp == 1
    ):
        raise ValueError(
            "Eight row owners need the token-scatter layout, a multiple of 8 rows "
            "and no attention DP"
        )
    owned_rows = batch_size // sp_owners if attention_token_scatter else 0
    shard_routing = SHARD_ROUTING if shard_routing is None else shard_routing
    # The router splits its columns over each rank pair, so the top-k shards
    # over pairs: four row owners.
    shard_routing = shard_routing and moe_token_scatter_output and sp_owners == 4
    if attention_dp not in (1, 2, 4):
        raise ValueError("Attention DP supports dp=1, dp=2 or dp=4")
    if attention_dp > 1 and not (
        batch_size in (2, 4, 8, 16, 32, 64, 96, 128, *DP2_PLAIN_BATCHES)
        and batch_size % (sp_owners * attention_dp) == 0
        and sequence_parallel_pre_attention
        and (batch_size // attention_dp) % sequence_rows == 0
        and not select_state_row
        and POOLED_WEIGHTS
    ):
        raise ValueError(
            "Attention DP needs a supported batch divisible by 4*DP, the "
            "sequence-parallel token-scatter layout, whole sequences in each "
            "group's rows and pooled weights"
        )
    if attention_dp > 1 and (
        batch_size not in (32, 64, 96, 128)
        and not (attention_dp == 2 and batch_size in (2, 4, 8, 16, *DP2_PLAIN_BATCHES))
    ):
        raise ValueError("Attention DP supports DP2 at B2..B128 or DP4 at B32..B128")
    # The new-row hand-out's padded head count (cache_handoff_head_count)
    # follows these tile sizes.
    commit_rows = mla_commit_tile_size or mla_cache_batch_tile_size
    if batch_size % commit_rows:
        raise ValueError("mla_commit_tile_size must divide the batch")
    group_rows = batch_size // attention_dp
    if index_tokens and index_tokens != dsa_decode.capped_tokens(group_rows, local_tokens, page_tokens, sequence_rows):
        raise ValueError(f"index_tokens {index_tokens} is not the capped one-pass form's (dsa_decode.capped_tokens)")
    # The local tokens a row the indexer's views hold.
    index_tokens = index_tokens or local_tokens
    # Each local row owner holds tokens_per_pair rows; group d attends r of them.
    group_rows_per_pair = group_rows // sp_owners
    # The residual-stream rows a rank holds under DP row ownership: its own r,
    # or with one owner every row.
    dp_held_rows = batch_size if sp_owners == 1 else group_rows_per_pair
    sp8_residual = (attention_dp_ownership and attention_dp == 2
                    and batch_size == 128 and sequence_rows == 1)
    # Plain decode above two rows per rank pair: its two ranks split the
    # MoE-input gather (DP2 B128's eight residual owners gather their own).
    pair_split_gather = (attention_dp_ownership and not sp8_residual
                         and sp_owners != 1 and dp_held_rows > 2 and (sequence_rows == 1 or batch_size >= 192))  # (B48x4 and B256 verifies: the VMEM profile's HBM wires)
    default_streams = (
        {**DCP_B32_WEIGHT_STREAMS, **(DCP_B32_DECODE_RINGS if sequence_rows == 1 else {})}
        if (batch_size in (32, 64) and attention_dp == 1
            and not _config().weight_streams)
        else {}
    )
    projection_streams = _attention_projection_streams(
        attention_dp, attention_projection_schedule,
    )
    conflicts = projection_streams.keys() & WEIGHT_STREAMS.keys()
    if conflicts:
        raise ValueError(
            "Projection schedule conflicts with KernelConfig.weight_streams: "
            f"{sorted(conflicts)}"
        )
    # DP2 B2/B4 (one row owner): each rank projects only its own group's held
    # shard of the KDA input projection, for every row (``swap_kda_projections``).
    kda_shard_swap = attention_dp_ownership and sp_owners == 1
    stream_config = {
        **DP_WEIGHT_STREAMS.get(attention_dp, {}),
        **(_dp_dcp_weight_streams(attention_dp, group_rows, sequence_rows, paged_pages) if attention_dp > 1 else {}),
        **({"k_projection": (attention_dp, 1)} if kda_shard_swap else {}),
        **default_streams,
        **WEIGHT_STREAMS,
        **projection_streams,
    }
    cache_handoff_head_count = max(
        3, 8 // math.gcd(mla_cache_batch_tile_size, commit_rows, 8)
    )
    hidden_size = prefix.shape[-1]
    # DP row ownership keeps its rows' snapshots block-major at every batch.
    blocks_block_major = batch_size > 8 or attention_dp_ownership
    # Above B16 each row owner keeps only its own rows' snapshots.
    blocks_owned = batch_size > 16
    # Above B16 with token-scattered attention and MoE outputs, the
    # whole-batch attention and mixture outputs are never written.
    compact_outputs = batch_size > 16 and attention_token_scatter and moe_token_scatter_output
    # DP row ownership: a rank's residual stream (prefix and snapshots) is
    # only its own group_rows_per_pair rows, held from row 0.
    block_rows_held = (
        dp_held_rows if attention_dp_ownership
        else owned_rows if blocks_owned else batch_size
    )
    # Rows of each snapshot block when the held rows' snapshots are stored
    # block by block (_relaxed_residual_mixture_tile), else 0.
    snapshot_tile_rows = (
        (8 if dp_held_rows <= 8 else -(-dp_held_rows // 16) * 16)
        if (attention_dp_ownership and residual_reduction_order == "relaxed"
            and not sp8_residual and not kda_shard_swap
            and (dp_held_rows in RESIDUAL_SNAPSHOT_TILE_ROWS
                 or (attention_dp == 2 and not _vmem_profile()
                     and (batch_size // sequence_rows, sequence_rows) in RESIDUAL_SNAPSHOT_TILE_SHAPES)))
        else 0
    )
    # One copy of each per-owner row region with a traced owner index (program
    # size O(1) in the owner count). BF16 row slices at a traced offset must be
    # provably 16-aligned, so owners need a multiple of 16 rows (B64 at sp=4,
    # B128 at sp=8); smaller owners use unrolled copies.
    owner_generic = blocks_owned and owned_rows % 16 == 0
    # DP row ownership's relaxed mixtures read their snapshots' reciprocal RMS
    # from a cache refreshed when the snapshots change (every 12 layers); not
    # in the VMEM profile, whose snapshots live in HBM to free VMEM.
    # Not with snapshot tiles (snapshot_tile_rows), whose mixture reads the tiles.
    cached_block_rms = (attention_dp_ownership and residual_reduction_order == "relaxed"
                        and not _vmem_profile() and not snapshot_tile_rows)
    # The trace-time arena manager (``VmemPool``) places the router, attention
    # input projections, routed-expert slots and layer 0's dense slabs; under
    # DP the router reuses the drained stream slots.
    pool_managed = POOLED_WEIGHTS
    if blocks_block_major and not sequence_parallel_pre_attention:
        raise ValueError("Above eight rows the decoder needs sequence-parallel pre-attention")
    persist_kda_state = batch_size <= 4 and attention_dp == 1
    # Above B16 the KDA state streams through row-chunk buffers.
    stream_kda_state = streams_kda_state(batch_size)
    kda_row_chunk = _kda_row_chunk(batch_size, attention_dp)
    slot_reads = state_slots is not None
    if slot_reads and not (
            attention_dp == 1 and (select_state_row or not persist_kda_state)
            or attention_dp == 2 and batch_size in (2, 4, 8, 16, 32, 64, 96, 128, *DP2_PLAIN_BATCHES)
            or attention_dp == 4 and batch_size in (32, 64, 96, 128)):
        raise ValueError(
            "state_slots needs DP1 with state_row or batch > 4, DP2 at B2..B128 or DP4 at B32..B128")
    kda_inplace = kda_inplace_writes(batch_size=batch_size, attention_dp=attention_dp,
                                     sequence_rows=sequence_rows, slot_reads=slot_reads,
                                     state_row=state_row)
    kda_inplace_period = states[0].shape[0] // attention_dp if kda_inplace else None
    overlap_kda_state_reads = batch_size in (6, *SCATTER_BATCHES) or attention_dp > 1
    overlap_kda_state_writes = batch_size in (6, *SCATTER_BATCHES) or attention_dp > 1

    def shape(value):
        return jax.ShapeDtypeStruct(value.shape, value.dtype)

    local_weights = {
        name: jax.ShapeDtypeStruct(value.shape[1:], value.dtype)
        for name, value in weights.items()
    }
    if weights["m_qnorm"].ndim == 2:  # the MLA norm rows as one [MLA layers, query + key lanes] operand
        query = dsa.QUERY_NORM_LANES
        lanes = {"m_qnorm": query, "m_knorm": weights["m_knorm"].shape[-1] - query}
        local_weights.update(
            (name, jax.ShapeDtypeStruct((1, width), weights[name].dtype)) for name, width in lanes.items())
    # k_conv and k_dt with their 3-row axis padded to the FP32 tile's 4 rows: a layer's rows read in place.
    kda_padded_rows = {name for name in ("k_conv", "k_dt") if weights[name].shape[-2] == 4}
    for name in kda_padded_rows:
        *leading, _, minor = local_weights[name].shape
        local_weights[name] = jax.ShapeDtypeStruct((*leading, 3, minor), weights[name].dtype)
    # Kimi-K3.1 appends its index-key projection to m_ka (columns 640:768): the
    # pool holds K3's 640 columns, the 128 load over the consumed q-down
    # projection (see mla). m_qb's index-query head (columns 768:896) stays out
    # of the pool too, and m_knorm widens by the key LayerNorm and weights_proj row.
    index_keys = local_weights["m_ka"].shape[-1] == 640 + 128
    # Plain DP2 rows owned by one rank of the pair (SINGLE_OWNER_RESIDUAL_BATCHES): rank lane l of a pair owns the pair's
    # rows l * own_rows .. l * own_rows + own_rows - 1, at their pair positions in the pair-row buffers.
    single_owner = (attention_dp_ownership and attention_dp == 2 and sequence_rows == 1 and bool(index_keys)
                    and batch_size in SINGLE_OWNER_RESIDUAL_BATCHES and not embedding_send and aux_capture == "layer")
    own_rows = dp_held_rows // 2 if single_owner else dp_held_rows
    if single_owner:
        # Only the own rows' snapshots are held (``block_rows`` takes a pair row modulo the held rows).
        block_rows_held = own_rows
    # Kimi-K3.1's gathered fold (KernelConfig.dsa_gather): FP8 attention DP of 8 group rows and up, plain
    # or (dsa_gather_verify) four-row verify sequences, and plain calls of four group rows; DCP32's B4x4-B16x4 verifies.
    dcp32_gather = mla_dcp.verify_shape(batch_size, sequence_rows) in ((4, 4), (8, 4), (16, 4))
    # The DCP query packets' HBM wire (mla_dcp.query_wire_shape): an extra output of the call.
    dcp_query_wires = bool(index_keys and states[2].dtype == jnp.float8_e4m3fn
                           and _dp2_chunked_shape(group_rows, sequence_rows) in _config().dcp_query_wire_shapes)
    index_gather = bool(index_keys and _config().dsa_gather and (attention_dp > 1 or dcp32_gather)
                        and (sequence_rows == 1 or (sequence_rows == 4 and _config().dsa_gather_verify))
                        and states[2].dtype == jnp.float8_e4m3fn
                        and (group_rows >= 8 or group_rows == 4 and sequence_rows == 1))
    if sequence_rows > 1 and mla_dcp.gathered_ring(group_rows, 3 * attention_dp, sequence_rows, index_gather):
        kda_row_chunk = KDA_GATHERED_VERIFY_ROW_CHUNK
    elif index_keys and attention_dp == 2 and sequence_rows == 4 and batch_size == 256:
        kda_row_chunk = KDA_VERIFY256_ROW_CHUNK
    elif index_keys and attention_dp == 2 and (batch_size // sequence_rows, sequence_rows) in KDA_VERIFY_ROW_CHUNK_SHAPES:
        kda_row_chunk = KDA_VERIFY_ROW_CHUNK
    # Kimi-K3.1's B32x4 at attention DP2: the BF16 query wire leaves 0.64 MiB too little VMEM.
    # The routed send side shares the attention projection's staging: every peer's staging
    # writes of a layer land before this rank's routed send starts, and a peer's next ones
    # need this rank's routed all-gather, after that send is done.
    routed_send_on_staging = index_keys and attention_dp == 2 and (
        (batch_size == 128 and sequence_rows > 1) or (batch_size in (192, 256) and _vmem_profile()))
    index_key_weight_bytes = (
        pool_alias.storage_size((hidden_size, 128), jnp.dtype(jnp.bfloat16)) if index_keys else 0
    )
    if index_keys and not POOLED_WEIGHTS:
        raise NotImplementedError("K3.1 index keys need pooled weights")
    index_region_b_bytes = (_dsa_region_b_bytes(group_rows, index_tokens, page_tokens, sequence_rows, attention_dp)
                            if index_keys and attention_dp > 1 else 0)
    if index_keys and (local_weights["m_qb"].shape[-1] != (768 + 128) * attention_dp
                       or local_weights["m_knorm"].shape[-1] != 768 + hidden_size * attention_dp):
        raise ValueError("K3.1's m_qb carries each held shard's index-query head (896 columns a shard) and "
                         "m_knorm the held shards' weights_proj rows (768 + hidden lanes a shard)")
    if index_keys and attention_dp == 1 and "m_qb" in stream_config:
        raise NotImplementedError("K3.1's index-query head needs an unstreamed m_qb")
    if index_keys and (index_cache is None or index_cache.dtype != jnp.uint8
                       or tuple(index_cache.shape[1:]) != (MLA_LAYERS, *dsa_cache.index_block_shape(page_tokens))):
        raise ValueError("K3.1's decode stack reads the index-key cache [blocks, 24, tokens + 32, 128] uint8")
    if index_debug and not index_keys:
        raise ValueError("index_debug is Kimi-K3.1's")
    if index_cache is not None and not index_keys:
        raise ValueError("index_cache is Kimi-K3.1's: Kimi-K3's weights have no index-key projection")
    if select_seeds is not None and (not index_keys
                                     or (attention_dp == 1 and mla_dcp.verify_shape(batch_size, sequence_rows)
                                         not in mla_dcp.SEEDED_SELECT_SHAPES)
                                     or tuple(select_seeds.shape) != (
            MLA_LAYERS, dsa_select.LANES) or select_seeds.dtype != jnp.int32):
        raise ValueError(f"select_seeds are attention DP's or the DCP32 SEEDED_SELECT_SHAPES verifies' int32 [{MLA_LAYERS}, "
                         f"{dsa_select.LANES}] with index keys")
    debug_count = len(dsa_decode.DEBUG_OUTPUTS) if index_debug else 0
    seeded = int(select_seeds is not None)
    post_inplace = int(recurrent_post_states is not None)
    if post_inplace and (sequence_rows == 1 or recurrent_post_states.dtype != states[1].dtype
                         or recurrent_post_states.shape[0] < batch_size
                         or tuple(recurrent_post_states.shape[1:]) != tuple(states[1].shape[1:])):
        raise ValueError("recurrent_post_states: a verify's [rows >= batch, ...] buffer of the recurrent states")
    carried = int(carried_sources is not None)
    if carried and not (post_inplace and attention_dp > 1 and state_slots is not None
                        and streams_kda_state(batch_size)):
        raise ValueError("carried_sources: an attention DP verify streaming its KDA state from slots into "
                         "recurrent_post_states")
    post_sourced = recurrent_post_sources is not None
    if post_sourced and not (post_inplace and slot_reads and attention_dp == 2 and stream_kda_state
                             and tuple(recurrent_post_sources.shape) == (batch_size,)):
        raise ValueError("recurrent_post_sources: a DP2 verify's [batch] post-state rows, with recurrent_post_states")
    if carried and post_sourced:
        raise ValueError("carried_sources and recurrent_post_sources are exclusive")
    conv_inplace = int(convolution_post_states is not None)
    if conv_inplace and (not post_inplace or convolution_post_states.dtype != states[0].dtype
                         or convolution_post_states.shape[0] < batch_size
                         or tuple(convolution_post_states.shape[1:]) != tuple(states[0].shape[1:])):
        raise ValueError("convolution_post_states: a verify's [rows >= batch, ...] buffer of the convolution "
                         "states, with recurrent_post_states")
    if index_keys and local_tokens // page_tokens > dsa_select.MAX_PAGES:
        raise ValueError(f"K3.1 decode supports tables of at most {dsa_select.MAX_PAGES} local pages a row")
    # The indexer scores and selects a DP group's rows over its DCP group, in passes (dsa_decode.select_rows).
    select_rows = dsa_decode.select_rows(group_rows, index_tokens, sequence_rows)  # one score-and-select pass's rows
    # The select's row order (dsa_select.sort_rows), off with the check outputs (they keep row order) and under DP.
    order_rows = batch_size if index_keys and not index_debug and attention_dp == 1 else 0
    select_form = dsa_select.select_form(select_rows, index_tokens, group_rows // select_rows, sequence_rows,
                                         seeded=select_seeds is not None)
    if select_form.window and not (mla_dcp.verify_shape(group_rows, sequence_rows) in ((2, 4), (4, 4), (8, 4), (16, 4))
                                   or (group_rows, sequence_rows) == (32, 1)):
        # The window form holds one sequence per 8-row block, so sorting cannot tighten a block's planes.
        order_rows = 0
    select_names = dsa_select.persistent_names(select_form,
                                               order_rows=order_rows) if index_keys else ()
    own_field_gather = index_keys and not dsa_decode.fields_on_packets(group_rows, sequence_rows)
    dsa_names = (*select_names, *(dsa_decode.FIELD_NAMES if own_field_gather else ()))
    dsa_persistent = (
        *(dsa_select.persistent_scratch(select_rows, index_tokens, page_tokens, mla_dcp.GROUP,
                                        select_form, order_rows=order_rows)
          if index_keys else ()),
        *(dsa_decode.field_persistent_scratch(
            group_rows, mla_dcp.GROUP, attention_dp,
            relay=dsa_decode.field_relay(group_rows, sequence_rows, mla_dcp.GROUP, attention_dp),
            packed=dsa_decode.field_packed(group_rows, sequence_rows, mla_dcp.GROUP, attention_dp))
          if own_field_gather else ()),
    )

    def pooled_shape(name):
        """Pool footprint of a layer weight: a ring stream's slot region
        (depth x its largest chunk along the streamed axis), else the weight."""
        shape = local_weights[name].shape
        # Attention DP streams m_qb by shard, each with its index-query head.
        if index_keys and (name == "m_ka" or name == "m_qb" and attention_dp == 1):
            return (shape[0], 640 if name == "m_ka" else 768)
        if name not in STREAMED_WEIGHTS or name not in stream_config:
            return shape
        chunks, depth = stream_config[name]
        if chunks == depth:
            return shape
        axis = 1 if STREAMED_WEIGHTS[name][0] == "columns" else 0
        largest = _chunk_sizes(shape[axis], chunks, 128 if axis == 1 else 16)[0]
        return tuple(depth * largest if index == axis else size for index, size in enumerate(shape))

    host_combine_count = len(mla_dcp.host_combine_scratch(
        batch_size // attention_dp, 3 * attention_dp, index_keys=index_keys, cache_dtype=states[2].dtype,
        sequence_rows=sequence_rows))
    mla_scoped_scratch = _mla_scoped_scratch(
        local_weights,
        # Attention DP runs MLA on the group's rows, one shard at a time.
        batch_size=batch_size // attention_dp,
        sequence_rows=sequence_rows,
        dcp_dtype=states[2].dtype,
        dcp_page_tokens=states[2].shape[-3] * states[2].shape[-2],
        dcp_heads=3 * attention_dp,
        index_scores=index_keys,
        index_debug=index_debug,
        index_gather=index_gather,
    )
    routed_stream = _routed_stream(batch_size)
    moe_scoped_scratch = _moe_scoped_scratch(
        local_weights,
        batch_size=batch_size,
        alias_expert_scales=alias_expert_scales,
        token_scatter_output=moe_token_scatter_output,
        token_scatter_owners=sp_owners,
        shard_routing=shard_routing,
        group_pending_routes=(
            batch_size in (6, *SCATTER_BATCHES)
            and residual_reduction_order == "relaxed"
        ),
    )
    one_sequence = _is_one_sequence(index_keys, batch_size, sequence_rows)
    verify_shape = mla_dcp.verify_shape(batch_size, sequence_rows) if index_keys else None
    plain32 = bool(index_keys) and (batch_size, sequence_rows) == (32, 1) and attention_dp == 1
    plain16 = bool(index_keys) and (batch_size, sequence_rows) == (16, 1) and attention_dp == 1
    # Kimi-K3.1's plain decode under attention DP2 at 32 to 128 rows.
    plain_dp2 = (bool(index_keys) and attention_dp == 2 and sequence_rows == 1
                 and batch_size in (32, 64, 96, 128, *DP2_PLAIN_BATCHES))
    # The compile size (requests) whose KernelConfig forms by compile size a call takes: plain B48 those of B64 and
    # B80 those of B96, the programs they replace.
    compile_size = {48: 64, 80: 96}.get(batch_size, batch_size) if plain_dp2 else batch_size // sequence_rows
    # Attention DP2's MoE output exchanges by DP group (moe's group_routed_output and group_transport).
    dp2_shape = (compile_size, sequence_rows) if attention_dp == 2 and index_keys else None
    # The same keyed by the real request count, for forms B48 does not take from B64.
    dp2_request_shape = (batch_size // sequence_rows, sequence_rows) if dp2_shape else None
    group_routed_output = dp2_shape in _config().moe_group_output_shapes
    packed_mixture_sums = dp2_request_shape not in _config().residual_mixture_row_sum_shapes
    group_transport = dp2_shape in _config().moe_group_transport_shapes
    pair_split_pieces = dp2_shape in DP_ROWS_PAIR_SPLIT_SHAPES
    # RESIDUAL_BLOCK_SCORE_SHAPES: each eight held rows' snapshot block scores, block i in lane i (store_block_scores).
    block_score_tiles = -(-dp_held_rows // 8) if snapshot_tile_rows and dp2_shape in RESIDUAL_BLOCK_SCORE_SHAPES else 0
    # The same for each layer's pre-attention mixture, scored under the layer before's MoE-input gather from a copy of
    # its attn_res (every layer but layer 0, which is first only when it is included).
    next_mixture_scores = bool(block_score_tiles) and include_layer_zero and dp2_shape in RESIDUAL_NEXT_SCORE_SHAPES
    # The B256 VMEM profile keeps the snapshots in an HBM home (the blocks output), but not RESIDENT_SNAPSHOT_TILE_SHAPES.
    snapshots_in_hbm = _vmem_profile() and not (snapshot_tile_rows and dp2_shape in RESIDENT_SNAPSHOT_TILE_SHAPES)
    pair_mixed_by_core = pair_split_pieces and dp2_shape in _config().dp_rows_mixed_by_core_shapes
    # ATTENTION_OUTPUT_OWN_ROWS_SHAPES: the first held row of core 1's own rows (the kernel's pair_split_row), else None.
    own_attention_split = None
    if pair_split_pieces and dp2_shape in ATTENTION_OUTPUT_OWN_ROWS_SHAPES:
        own_attention_split = 8 if pair_mixed_by_core else dp_held_rows // 2
    # The pair's cores signal each other that their own wires are free (communication_workspace.pair_ready).
    pair_ready_held = pair_mixed_by_core or own_attention_split is not None
    # ROUTE_IN_GATHER_SHAPES: the held rows' routes in the rows-as-ready MoE-input gather (checked there).
    # Not with hot-expert replicas (routed_expert_replica_shapes): the held routes carry no hot routes. Only with the
    # routed expert stream, which reads the stored route rows.
    route_in_gather = (dp2_shape in ROUTE_IN_GATHER_SHAPES and pool_managed and routed_stream
                       and dp2_shape not in _config().routed_expert_replica_shapes)
    # The same under the B256 VMEM profile (the B64x4 verify): each core mixes and normalizes one normalization group,
    # half its pair's held rows, and sends it whole through the HBM wires (_gather_pair_halves_hbm).
    hbm_mixed_by_core = (
        dp2_shape in _config().dp_rows_mixed_by_core_shapes and not pair_split_pieces and _vmem_profile()
        and attention_dp_ownership and sp_owners == 4 and not sp8_residual and not single_owner
        and residual_reduction_order == "relaxed" and dp_held_rows == 2 * NORMALIZE_GROUP_ROWS
    )
    # ATTENTION_OUTPUT_BY_CORE_SHAPES (the held rows mixed by core: checked where they mix).
    output_by_core = (dp2_shape in ATTENTION_OUTPUT_BY_CORE_SHAPES and (pair_mixed_by_core or hbm_mixed_by_core)
                      and "project" not in DEBUG_SKIP)
    output_row_chunks = ATTENTION_OUTPUT_ROW_CHUNKS.get(dp2_shape, 1) if output_by_core or single_owner else 1
    output_column_parts = (dp2_shape in ATTENTION_OUTPUT_PARTS_SHAPES and not single_owner and not output_by_core
                           and own_attention_split is None)
    output_part_count = ATTENTION_OUTPUT_DEEP_PARTS.get(dp2_shape, ATTENTION_OUTPUT_COLUMN_PARTS)
    output_tail_parts = (ATTENTION_OUTPUT_TAIL_PARTS.get(dp2_shape, 0)
                         if output_column_parts and "project" not in DEBUG_SKIP else 0)
    # The column parts' own semaphores (_reduce_attention_output_in_parts' part_semaphores), four a part, and one for
    # the tail rows' pair exchange.
    output_part_semaphore_count = (
        4 * max(output_part_count + output_tail_parts - len(ATTENTION_OUTPUT_PART_SEMAPHORES), 0)
        + (1 if output_tail_parts else 0) if output_column_parts else 0)
    output_row_parts = (ATTENTION_OUTPUT_ROW_PARTS.get(dp2_shape, 1)
                        if own_attention_split is not None and "project" not in DEBUG_SKIP else 1)
    # Column parts (by shape) and own-row parts (ATTENTION_OUTPUT_OWN_ROWS_SHAPES) share output_part_semaphores.
    assert not (output_part_semaphore_count and output_row_parts > 1)
    aux_async_capture = dp2_shape in AUX_ASYNC_CAPTURE_SHAPES and not single_owner
    # Each core holds the held rows it sends from q0 to the next layer's q9b: AUX_DIRECT_CAPTURE_SHAPES by
    # output_by_core, AUX_ASYNC_CAPTURE_SHAPES as their attention output's reduction leaves them (all, or its own).
    aux_direct_capture = (
        (dp2_shape in AUX_DIRECT_CAPTURE_SHAPES or aux_async_capture) and aux_capture == "layer" and sp_owners == 4
        and sequence_parallel_pre_attention and bool(aux_hidden_layers)
        and (include_layer_zero or min(aux_hidden_layers) > 1)
    )
    aux_cross_peer = MOE_ROWS_CROSS_PEER if aux_async_capture else 16  # _aux_rows_copies' cross_peer
    pair_split_routed_gather = dp2_shape in ROUTED_GATHER_PAIR_SPLIT_SHAPES
    pair_split_transport = group_transport and not single_owner and dp2_shape in OUTPUT_TRANSPORT_PAIR_SPLIT_SHAPES
    # The rank pair's swap semaphores (communication_workspace.pair_semaphores).
    pair_semaphores_held = pair_split_gather or pair_split_pieces or pair_split_routed_gather
    routed_tail_by_groups = moe_routed_reduce_scatter and dp2_shape in ROUTED_TAIL_BY_GROUPS_SHAPES
    # KernelConfig.kda_output_over_input_ring_shapes: the KDA input ring gains the output ring's slot count.
    kda_input_ring, kda_output_ring = (stream_config.get(name, (1, 1)) for name in ("k_projection", "k_o"))
    kda_output_overlay = (
        dp2_shape in _config().kda_output_over_input_ring_shapes and stream_kda_state and not kda_shard_swap
        and kda_input_ring[1] < kda_input_ring[0] and kda_output_ring[1] < kda_output_ring[0]
        and "kda" not in DEBUG_SKIP
    )
    kda_pool_weights, kda_output_offset = (KDA[:3] if kda_output_overlay else KDA[:4]), 0
    if kda_output_overlay:
        def pooled_bytes(name):
            return pool_alias.storage_size(pooled_shape(name), local_weights[name].dtype)

        input_slot_bytes = pooled_bytes("k_projection") // kda_input_ring[1]
        output_slots = -(-pooled_bytes("k_o") // input_slot_bytes)
        if kda_input_ring[1] + output_slots >= kda_input_ring[0]:
            raise ValueError("kda_output_over_input_ring_shapes: the input ring would hold every chunk")
        stream_config["k_projection"] = (kda_input_ring[0], kda_input_ring[1] + output_slots)
        # The output ring lies over the input ring's last output_slots slots (attention_views).
        kda_output_offset = kda_input_ring[1] * input_slot_bytes
    # KernelConfig.kda_input_region_b_shapes: the KDA input ring's overflow slots in pool region B.
    kda_region_b_slots = 0
    if dp2_request_shape in _config().kda_input_region_b_shapes and not kda_shard_swap and "kda" not in DEBUG_SKIP:
        ring_chunks, ring_depth = stream_config.get("k_projection", (1, 1))
        if one_sequence or ring_depth + KDA_REGION_B_SLOTS >= ring_chunks:
            raise ValueError("kda_input_region_b_shapes: needs a free region B and a ring short of every chunk")
        kda_region_b_slots = KDA_REGION_B_SLOTS
        kda_overflow_ring = (ring_chunks, ring_depth + kda_region_b_slots)  # for the stream semaphores
        kda_input_slot_bytes = pool_alias.storage_size(
            pooled_shape("k_projection"), local_weights["k_projection"].dtype) // ring_depth
    kda_region_b_in_tail = (bool(kda_region_b_slots) and dp2_shape in KDA_REGION_B_IN_TAIL_SHAPES
                            and not hbm_mixed_by_core and "moe" not in DEBUG_SKIP)
    pool_weights = {
        name: jax.ShapeDtypeStruct(pooled_shape(name), value.dtype)
        for name, value in local_weights.items()
    }
    # KernelConfig.kda_projection_ahead_shapes: the second held shard's KDA input projection, by stream chunk.
    kda_ahead_chunks = stream_config.get("k_projection", (1, 1))[0] // attention_dp
    kda_ahead_scratch = (
        (tpu.VMEM((kda_ahead_chunks, group_rows, 1664 // kda_ahead_chunks), jnp.bfloat16),)
        if dp2_shape in _config().kda_projection_ahead_shapes and stream_kda_state and sequence_rows == 1 else ()
    )
    kda_deferred_writes = KDA_DEFERRED_STATE_WRITES.get(dp2_shape, 0) if "kda" not in DEBUG_SKIP else 0
    # With narrow passes, two deferred KDA state writes overflow VMEM at the B24x4 verify (64.76M of 63.94M).
    if dp2_shape in _config().routed_expert_narrow_shapes:
        kda_deferred_writes = min(kda_deferred_writes, 1)
    # A streamed KDA state's row-chunk buffers and their read and write semaphores (KdaStateStream).
    kda_state_deep_ring = dp2_request_shape in KDA_STATE_DEEP_RING_SHAPES
    # KDA_NULL_CHUNK_SKIP_SHAPES: the null slot's entry period in the held shards' banks (pools.group_slots); only
    # with the verify commit skipping null slots, the sole readers of the skipped chunks' post-states.
    kda_null_period = (states[0].shape[0] // attention_dp
                       if dp2_shape in KDA_NULL_CHUNK_SKIP_SHAPES and slot_reads and sequence_rows > 1
                       and _config().kda_skip_null_commits else None)
    kda_stream_buffers = 4 if kda_state_deep_ring else max(3, 2 + kda_deferred_writes)
    kda_state_buffer_count = 4 if batch_size == 32 and attention_dp == 1 and not KDA_STAGED else kda_stream_buffers
    kda_state_scratch = (
        tpu.VMEM((kda_state_buffer_count, kda_row_chunk, *states[0].shape[2:]), states[0].dtype),
        tpu.VMEM((kda_state_buffer_count, kda_row_chunk, *states[1].shape[2:]), states[1].dtype),
        tpu.SemaphoreType.DMA((kda_state_buffer_count, 2)),
        tpu.SemaphoreType.DMA((kda_state_buffer_count, 2)),
    )
    # KernelConfig.kda_state_early_prime_shapes (static-kind KDA layers only, below).
    kda_state_early_prime = (
        dp2_request_shape in _config().kda_state_early_prime_shapes and stream_kda_state and attention_dp > 1
    )
    # KDA_PROJECT_AFTER_STATE_SHAPES (with a primed stream: after the stream's scope, around the gather and attention).
    project_after_state = dp2_shape in KDA_PROJECT_AFTER_STATE_SHAPES and stream_kda_state and attention_dp > 1
    # KDA_GATE_LAST_SHAPES (rolled held shards only; checked where they run).
    kda_gate_last = (dp2_shape in KDA_GATE_LAST_SHAPES and dp2_shape in _config().kda_projection_ahead_shapes
                     and stream_kda_state and sequence_rows > 1 and not kda_shard_swap)
    if (group_routed_output or group_transport) and not (
        sp_owners == 4 and moe_token_scatter_output and moe_routed_reduce_scatter
        and batch_size >= 32 and batch_size % 8 == 0
    ):
        raise ValueError("moe group shapes need attention DP2's four-owner token-scattered MoE from 32 rows")
    # Kimi-K3.1's DSpark verifies under attention DP2: 3 drafts (2 to 32 requests), 7 drafts (2 to 8).
    verify4_dp2 = bool(index_keys) and attention_dp == 2 and sequence_rows == 4
    verify8_dp2 = bool(index_keys) and attention_dp == 2 and sequence_rows == 8
    verify256_dp2 = bool(index_keys) and attention_dp == 2 and sequence_rows in (2, 4) and batch_size in (192, 256)  # B128x2, B48x4, B64x4
    # Kimi-K3.1's plain decode under attention DP2 below 32 rows.
    small_plain_dp2 = bool(index_keys) and attention_dp == 2 and sequence_rows == 1 and batch_size in (2, 4, 8, 16)
    # Kimi-K3.1's DCP32 B4x4 verify: one copy of the owner pair's mixture rows (snapshot rows at a traced
    # leading index, the prefix row picked from the four owners'), not four. The KDA layers' first rows then
    # share the KDA body's code overlay, which loads during the previous layer's MoE.
    owner_selected = verify_shape == (4, 4) and attention_dp == 1 and sp_owners == 4 and owned_rows == 4
    if one_sequence:
        # The MLA norm rows as one FP32 [MLA layers, query + key lanes] operand under both names: an exact convert of
        # the packed parameter, whose two BF16 slices took a relayout copy each.
        mla_norms = jnp.concatenate([weights[name] for name in ("m_qnorm", "m_knorm")], axis=-1)
        mla_norms = mla_norms.reshape(mla_norms.shape[0], mla_norms.shape[-1]).astype(jnp.float32)
        weights = {**weights, "m_qnorm": mla_norms, "m_knorm": mla_norms}
        local_weights = {**local_weights, **{name: jax.ShapeDtypeStruct(local_weights[name].shape, jnp.float32)
                                             for name in ("m_qnorm", "m_knorm")}}
        # KDA's decay rates and time-step biases as views in their parameters' own layouts, [3, 1, KDA layers] and
        # [3, KDA layers, 128]: the per-layer operands took a relayout copy each.
        weights = {**weights, "k_a_log": jnp.transpose(weights["k_a_log"], (1, 2, 0)),
                   "k_dt": jnp.transpose(weights["k_dt"], (1, 0, 2))}
        local_weights = {**local_weights,
                         "k_a_log": jax.ShapeDtypeStruct(weights["k_a_log"].shape, jnp.float32),
                         "k_dt": jax.ShapeDtypeStruct((3, 1, weights["k_dt"].shape[-1]), jnp.float32)}

    def body(position_ref, state_row_ref, *refs):
        table_ref, *refs = refs
        slots_ref = None
        if slot_reads:
            slots_ref, *refs = refs
        carried_ref = None
        if carried:
            carried_ref, *refs = refs
        active_rows = live_ref = None
        if live_rows is not None:
            live_ref, *refs = refs
            # Stack scalar integers before comparison: Mosaic cannot concatenate
            # scalar predicates into a vector through bitcast_vreg.
            active_rows = jnp.stack([live_ref[b] for b in range(batch_size)]) != 0
        post_sources_ref = None
        if post_sourced:
            post_sources_ref, *refs = refs
        prefix_ref, embedding_ref, *refs = refs
        layer_weights = dict(zip(NAMES, refs[: len(NAMES)], strict=True))
        output_residual_ref, final_normalization_ref = refs[
            len(NAMES) : len(NAMES) + len(EPILOGUE)
        ]
        dense_start = len(NAMES) + len(EPILOGUE)
        dense_refs = dict(
            zip(dense_names, refs[dense_start : dense_start + len(dense_names)], strict=True)
        )
        state_start = dense_start + len(dense_names)
        state_count = len(states)
        convolution_ref, recurrent_ref = refs[state_start : state_start + 2]
        raw_pool_refs = refs[state_start + 2 : state_start + state_count]
        pool_ref = tuple(raw_pool_refs[index] for index in pool_map)
        index_ref = refs[state_start + state_count] if index_keys else None
        post_states_ref = refs[state_start + state_count + int(index_keys)] if post_inplace else None
        conv_post_ref = refs[state_start + state_count + int(index_keys) + post_inplace] if conv_inplace else None
        seeds_ref = refs[state_start + state_count + int(index_keys) + post_inplace + conv_inplace] if seeded else None
        output_start = state_start + state_count + int(index_keys) + post_inplace + conv_inplace + seeded
        output_refs = refs[output_start : output_start + 7]
        debug_refs = refs[output_start + 7 : output_start + 7 + debug_count]
        seeds_output_ref = refs[output_start + 7 + debug_count] if seeded else None
        later_outputs = output_start + 7 + debug_count + seeded
        if seeded:
            seeds_output_ref[...] = seeds_ref[...]  # MLA layers that do not score keep their seeds
        (
            output_ref,
            blocks_output_ref,
            convolution_output_ref,
            recurrent_output_ref,
            key_output_ref,
            value_output_ref,
            aux_output_ref,
        ) = output_refs
        if post_inplace:
            recurrent_output_ref = post_states_ref.at[pl.ds(0, batch_size)]
        if conv_inplace:
            convolution_output_ref = conv_post_ref.at[pl.ds(0, batch_size)]
        (
            prefix_vmem,
            blocks_vmem,
            normalized_vmem,
            attention_vmem,
            mixture_vmem,
            attention_residual_vmem,
            mlp_residual_vmem,
            attention_norm_vmem,
            ffn_norm_vmem,
            router_vmem,
            router_semaphores,
            projection_expert_pool_vmem,
            pool_semaphores,
            norm_semaphores,
            convolution_filter_vmem,
            exp_log_decay_rate_vmem,
            time_step_bias_vmem,
            output_normalization_vmem,
            convolution_history_vmem,
            recurrent_state_vmem,
            auxiliary_semaphores,
            query_norms_vmem,
            key_value_norms_vmem,
            routing_biases_vmem,
            latent_norms_vmem,
            metadata_semaphores,
            owned_rows_vmem,
            aux_semaphore,
            dense_semaphores,
            stream_semaphores,
            *common,
        ) = refs[later_outputs + (2 if _vmem_profile() else 0) + int(dcp_query_wires) :]
        gather_hbm_refs = (
            refs[later_outputs : later_outputs + 2]
            if _vmem_profile() else (None, None)
        )
        query_wires_ref = refs[later_outputs + (2 if _vmem_profile() else 0)] if dcp_query_wires else None
        # Scratch-tree experiment: the blocks' HBM home is the (otherwise unused) second output.
        blocks_hbm = blocks_output_ref if snapshots_in_hbm else None
        if attention_dp > 1:
            (
                group_input_vmem,
                dp_attended_vmem,
                group_positions_smem,
                dp_query_latent_vmem,
                dp_compressed_vmem,
            ) = common[:5]
            common = common[5:]
            if _vmem_profile():
                # Attention reads the group rows only until its dots finish; the MoE input gather (its local peers too, see
                # _gather_dp_moe_rows) writes `normalized` after attention and the next layer's pre-attention gather rewrites
                # these rows after the MoE has read it.
                group_input_vmem = normalized_vmem.at[pl.ds(0, group_rows)]
        dcp_persistent = common[: len(mla_dcp.PERSISTENT_NAMES)]
        common = common[len(mla_dcp.PERSISTENT_NAMES) :]
        select_wires, field_wires = common[:len(select_names)], common[len(select_names):len(dsa_names)]
        common = common[len(dsa_names):]
        if _config().vmem_pad_kb:
            headroom_pad = common[-1]
            headroom_pad[...] = jnp.zeros(headroom_pad.shape, jnp.float32)
            common = common[:-1]
        else:
            headroom_pad = None
        held_route_scratch = None
        if route_in_gather:
            common, held_route_scratch = common[:-3], common[-3:]
        next_attn_res_vmem = next_attn_res_semaphore = None
        if next_mixture_scores:
            *common, next_attn_res_vmem, next_attn_res_semaphore = common
        block_scores_vmem = None
        if block_score_tiles:
            *common, block_scores_vmem = common
        block_rms_vmem = None
        if cached_block_rms:
            *common, block_rms_vmem = common
        pair_lanes = None
        if (_vmem_profile() and (not _vmem_profile())):
            *common, pair_lanes = common
        gather_wire = None
        if b4_attention_gather:
            *common, gather_wire = common
        output_part_semaphores = None
        if output_part_semaphore_count:
            *common, output_parts = common
            output_part_semaphores = (output_parts.at[0], output_parts.at[1])
        elif output_row_parts > 1:
            *common, output_part_semaphores = common
        output_pair_semaphores = None
        output_chunk_semaphores = ()
        if output_by_core or output_row_chunks > 1:
            *common, output_pair = common
            if output_by_core:
                output_pair_semaphores = (output_pair.at[0], output_pair.at[1])
            output_chunk_semaphores = tuple((output_pair.at[2 * index], output_pair.at[2 * index + 1])
                                            for index in range(1, output_row_chunks))
        pair_ready = None
        if pair_ready_held:
            *common, pair_ready = common
        pair_semaphores = swap_receives = None
        if pair_semaphores_held:
            *common, pair_send, pair_receive = common
            pair_semaphores = (pair_send.at[0], pair_receive.at[0])
            if _vmem_profile() or pair_split_pieces:
                swap_receives = pair_receive
        routed_group_receives = routed_group_consumed = None
        if routed_tail_by_groups:
            *common, routed_group_receives, routed_group_consumed = common
        routed_consumed = shared_consumed = None
        if moe_routed_reduce_scatter:
            *common, consumed = common
            routed_consumed, shared_consumed = consumed.at[0], consumed.at[1:3]
        communication_workspace = AttentionCommunicationWorkspace(
            *common, attention_gather_vmem=gather_wire, routed_consumed=routed_consumed,
            shared_consumed=shared_consumed,
            pair_semaphores=pair_semaphores, moe_gather_swap_receives=swap_receives, pair_ready=pair_ready,
            routed_group_receives=routed_group_receives, routed_group_consumed=routed_group_consumed,
            output_pair_semaphores=output_pair_semaphores,
            output_chunk_semaphores=output_chunk_semaphores,
            output_part_semaphores=output_part_semaphores,
            moe_gather_hbm=gather_hbm_refs[0], attn_gather_hbm=gather_hbm_refs[1], pair_lanes_vmem=pair_lanes,
        )
        if routed_send_on_staging:
            communication_workspace = dataclasses.replace(
                communication_workspace,
                routed_send_vmem=pool_alias.view(
                    communication_workspace.projection_staging_vmem,
                    routed_send_scratch(batch_size)[0].shape, jnp.float32,
                ),
            )
        if _vmem_profile():
            # latent_gather is dead once the stream has quantized it and is rewritten by peers only after they have finished the layer's
            # tail (which needs this core's tail sends); a peer's first tail write comes after its in-host sum of the shared reduction's
            # chunk 1 (moe's advance_tail gate with in_stream_routed_tail, else its drain), a chunk this core issues from the visit loop,
            # after the quantize.
            assert _shared_reduction_chunks(batch_size) > 1, "the expert_local alias relies on the chunked shared reduction's ordering"
            communication_workspace = dataclasses.replace(
                communication_workspace,
                expert_local_reduction_vmem=pool_alias.view(
                    communication_workspace.latent_gather_vmem.at[
                        pl.ds(0, 8 * 14 * -(-batch_size // 8) * 128 * 4 // (communication_workspace.latent_gather_vmem.shape[1] * 2))
                    ],
                    (8, 14 * -(-batch_size // 8), 128), jnp.float32,
                ),
            )
        if compact_outputs:
            # Attention's whole-batch output argument is shape-checked but
            # unused with token scatter; the normalized input has its shape.
            attention_vmem = normalized_vmem

        # In sequence-row mode the chained recurrence reads only the first
        # row's input state; with a state row the accepted row of the
        # previous step is read directly into that slot.
        selected_state_row = state_row_ref[0] if select_state_row else None

        def kda_state_source(ref, state_index):
            if select_state_row:
                row = slots_ref[selected_state_row] if slot_reads else selected_state_row
                return ref.at[pl.ds(row, 1), state_index]
            return ref.at[:, state_index]

        def kda_state_reads(ref, vmem, semaphore, state_index):
            """The copies of a layer's input KDA states into ``vmem``: one,
            or one per row from its slot (``state_slots``)."""
            if not slot_reads or select_state_row:
                return (tpu.make_async_copy(kda_state_source(ref, state_index),
                                            kda_state_destination(vmem), semaphore), )
            return tuple(tpu.make_async_copy(ref.at[pl.ds(slots_ref[b], 1), state_index],
                                             vmem.at[pl.ds(b, 1)], semaphore)
                         for b in range(batch_size))

        def kda_state_destination(vmem):
            return vmem.at[pl.ds(0, 1)] if select_state_row else vmem

        def dp_kda_state_stream(state_index, history_buffers, state_buffers, read_semaphores, write_semaphores):
            """Attention DP's state stream of one KDA layer, unprimed. State rows are
            head-shard-major, then the group's sequences (shard k of group row p at
            k * G + p). One flattened stream keeps its lookahead across
            those shards without allocating another state buffer."""
            return KdaStateStream(
                convolution_ref.at[:, state_index],
                recurrent_ref.at[:, state_index],
                convolution_output_ref.at[:, state_index],
                recurrent_output_ref.at[:, state_index],
                history_buffers,
                state_buffers,
                read_semaphores,
                write_semaphores,
                chunk=kda_row_chunk,
                chunks=attention_dp * (group_rows // kda_row_chunk),
                slots=slots_ref if slot_reads else None,
                sequence_rows=sequence_rows,
                inplace_period=kda_inplace_period,
                deep_ring=kda_state_deep_ring,
                null_period=kda_null_period,
                deferred_writes=(group_rows // kda_row_chunk, kda_deferred_writes) if kda_deferred_writes else None,
                carried=(carried_ref, post_states_ref.at[:, state_index]) if carried else None,
                post_sources=post_sources_ref,
                post_history=bool(conv_inplace),
            )

        def pool_view(name, base=0):
            """The pooled view of one layer weight at its _pool_layout offset
            (from ``base``: the MLA output projection is placed relative to its
            layer's attention weights)."""
            value = pool_weights[name]
            size = math.prod(value.shape) * value.dtype.itemsize
            return pool_alias.view(
                projection_expert_pool_vmem.at[
                    pl.ds((base + pool_layout[name]) // 128, size // 128), :
                ],
                value.shape,
                value.dtype,
            )

        def pool_views(names, *, experts=False, base=0):
            views = []
            offset = base
            for name in names:
                value = pool_weights[name]
                view_shape = _expert_slot_shape(value.shape, routed_stream) if experts else value.shape
                size = math.prod(view_shape) * value.dtype.itemsize
                storage_size = pool_alias.storage_size(view_shape, value.dtype)
                views.append(
                    pool_alias.view(
                        projection_expert_pool_vmem.at[
                            pl.ds(offset // 128, size // 128), :
                        ],
                        view_shape,
                        value.dtype,
                    )
                )
                offset += storage_size
            return views

        def attention_views(base=0):
            """The KDA and MLA input projections of one layer from ``base``."""
            kda_views = pool_views(KDA[:4], base=base)
            if kda_output_overlay:
                gate_bytes = pool_alias.storage_size(pool_weights["k_gate"].shape, pool_weights["k_gate"].dtype)
                kda_views[3] = pool_views(KDA[3:4], base=base + gate_bytes + kda_output_offset)[0]
            return kda_views, pool_views(MLA[:2], base=base)

        def layer_weight(name, state_index):
            """Layer ``state_index`` of a weight family, as the pool holds it
            (K3.1's m_ka: K3's 640 columns; m_qb: K3's 768 at attention DP1,
            whose index-query head has its own copy; attention DP streams each
            held shard's 896)."""
            weight = layer_weights[name].at[state_index]
            if index_keys and (name == "m_ka" or name == "m_qb" and attention_dp == 1):
                return weight.at[:, pl.ds(0, 640 if name == "m_ka" else 768)]
            return weight

        def index_key_views(state_index, base):
            """K3.1's index-key projection of an MLA layer and its view after
            the output projection over the layer's consumed q-down projection
            (attention weights at ``base``); None for Kimi-K3."""
            if not index_keys:
                return None, None
            view = pool_alias.view(
                projection_expert_pool_vmem.at[
                    pl.ds((base + pool_layout["index_key"]) // 128, index_key_weight_bytes // 128), :
                ],
                (hidden_size, 128),
                jnp.dtype(jnp.bfloat16),
            )
            return layer_weights["m_ka"].at[state_index].at[:, pl.ds(640, 128)], view

        field_inbox, field_semaphores = field_wires if field_wires else (None, None)

        def index_scratch(base, scoped):
            """K3.1's indexer buffers of an MLA layer whose attention weights are at ``base`` (``_dsa_layout``)."""
            shapes = _dsa_view_shapes(group_rows, index_tokens, page_tokens, index_debug, sequence_rows, attention_dp)
            uint8_packets = dcp_persistent[0].dtype == jnp.uint8

            def view(name, offset, dtype=None):
                shape, kind = shapes[name]
                dtype = jnp.dtype(kind if dtype is None else dtype)
                size = pool_alias.storage_size(shape, dtype)
                return pool_alias.view(
                    projection_expert_pool_vmem.at[pl.ds((offset + dsa_layout[name]) // 128, size // 128), :],
                    shape, dtype)

            debug = None
            if index_debug:
                debug = (dict(zip(dsa_decode.DEBUG_OUTPUTS, debug_refs, strict=True)),
                         {name: view(name, base) for name in dsa_decode.DEBUG_VIEWS})
            gather = None
            if index_gather:
                count = len(dsa_gather.SCOPED_NAMES)
                scoped, gather = scoped[:-count], dsa_gather.GatherScratch.of(scoped[-count:])
            scoped, select_smem = scoped[:-len(dsa_select.SCOPED_NAMES)], scoped[-len(dsa_select.SCOPED_NAMES):]
            order = (select_wires[select_names.index("dsa select order")]
                     if "dsa select order" in select_names else None)

            def selection(suffix):
                views = {name: view(name + suffix, base) for name in SELECTION_VIEWS if name + suffix in shapes}
                return dsa_select.SelectScratch(views.get("mask"), view("bounds", base), view("state" + suffix, base),
                                                view("histogram", base), *select_smem, wires=tuple(select_wires),
                                                order=order, words=views.get("words"), summary=views.get("summary"),
                                                count=views.get("count"))

            select = [selection(suffix) for suffix in PASS_SUFFIXES if "state" + suffix in shapes]
            select = select[0] if len(select) == 1 else tuple(select)
            return dsa_decode.IndexScratch(
                index_ref, view("query_head", 0) if attention_dp == 1 else None,
                view("ring", base if dsa_decode.ring_in_attention(group_rows, index_tokens, sequence_rows) else 0),
                view("queries", base), view("weights", base),
                view("fields", base, jnp.int32 if uint8_packets else None), view("scores", base), *scoped,
                debug=debug, new_scores=view("new_scores", base), select=select, field_inbox=field_inbox,
                field_semaphores=field_semaphores, gather=gather, tokens=index_tokens,
                seeds=(seeds_ref, seeds_output_ref) if seeded else None)

        def expert_views(base=0):
            if alias_expert_scales:
                views = pool_views(
                    ("expert_gu", "expert_down", "expert_gus", "expert_ds"),
                    experts=True,
                    base=base,
                )
                return views[0], views[2], views[1], views[3]
            return pool_views(("expert_gu", "expert_down"), experts=True, base=base)

        # With the arena manager, where each layer's weights land (and when
        # their copies start) follows from the order of requests and releases.
        pool = (
            VmemPool(projection_expert_pool_vmem, pool_layout["arena_bytes"], report=_config().pool_report)
            if pool_managed
            else None
        )

        def arena_router(offset):
            return pool.view(offset, (1, hidden_size, 512), jnp.dtype(jnp.bfloat16))

        def request_router(index, predicate=None):
            """Queue layer ``index``'s router copy into the arena."""
            pool.request(
                "router",
                pool_alias.storage_size((1, hidden_size, 512), jnp.dtype(jnp.bfloat16)),
                lambda offset, index: _router_copy(
                    layer_weights["router"].at[index - 1],
                    arena_router(offset),
                    router_semaphores,
                    False,
                    initialize_padding=False,
                ),
                index=index,
                predicate=predicate,
            )

        def request_attention(index, predicate=None):
            """Queue layer ``index``'s attention input projections."""
            pool.request(
                "attention",
                pool_layout["attention_bytes"],
                lambda offset, index: prefetch_attention(index, base=offset),
                index=index,
                predicate=predicate,
            )
        auxiliary_vmem = (
            convolution_filter_vmem,
            exp_log_decay_rate_vmem,
            time_step_bias_vmem,
            output_normalization_vmem,
            convolution_history_vmem,
            recurrent_state_vmem,
        )
        def kda_auxiliary_source(name, state_index):
            if one_sequence and name == "k_a_log":
                return layer_weights[name]
            if one_sequence and name == "k_dt":
                return layer_weights[name].at[:, pl.ds(state_index, 1)]
            if name in kda_padded_rows:
                ref = layer_weights[name]
                return ref.at[(state_index, *(slice(None),) * (len(ref.shape) - 3), pl.ds(0, 3))]
            return layer_weights[name].at[state_index]

        def kda_auxiliary_weights(state_index):
            if not one_sequence:
                return auxiliary_vmem[:4]

            def decay_rate():
                rates = auxiliary_vmem[1][...]
                lanes = jax.lax.broadcasted_iota(jnp.int32, rates.shape, 2)
                return jnp.sum(jnp.where(lanes == state_index, rates, 0.0), axis=2)

            def time_step_bias():
                return jnp.concatenate([auxiliary_vmem[2][head] for head in range(3)], axis=0)

            return (
                auxiliary_vmem[0],
                _VmemPick((3, 1), decay_rate),
                _VmemPick((3, auxiliary_vmem[2].shape[-1]), time_step_bias),
                auxiliary_vmem[3],
            )

        metadata_vmem = (
            query_norms_vmem,
            key_value_norms_vmem,
            routing_biases_vmem,
            latent_norms_vmem,
        )

        collectives32.barrier()
        communication_workspace.reduction_phase[0] = 0
        if "dsa select order" in select_names:  # the select's row order, once a step (positions are the step's)
            dsa_select.sort_rows(select_wires[select_names.index("dsa select order")], position_ref, batch_size,
                                 sequence_rows)
        if attention_dp > 1:
            # DP group d attends, of the rows owner p holds, the r rows
            # tokens_per_pair * p + d * r + j (group row p * r + j).
            data_group = jax.lax.axis_index("tp") // (32 // attention_dp)
            for row in range(group_rows):
                pair_index, within = divmod(row, group_rows_per_pair)
                group_positions_smem[row] = position_ref[
                    tokens_per_pair * pair_index + data_group * group_rows_per_pair + within
                ]
        def for_dp_owned_rows(run):
            """``run(first)`` with this rank's first batch row (static per
            row owner and DP group)."""
            if sp_owners == 1:
                run(0)
                return
            rank = jax.lax.axis_index("tp")
            pair, group = (rank % 8) // (8 // sp_owners), rank // (32 // attention_dp)
            for owner in range(sp_owners):
                for data_group in range(attention_dp):
                    @pl.when((pair == owner) & (group == data_group))
                    def owned_region(owner=owner, data_group=data_group):
                        run(owner * tokens_per_pair + data_group * group_rows_per_pair)

        def for_own_rows(run):
            """``run(first)`` with the first of this rank's own rows among its pair's held rows (static per lane)."""
            if not single_owner:
                run(0)
                return
            lane = jax.lax.axis_index("tp") % 2
            for own_lane in range(2):
                pl.when(lane == own_lane)(functools.partial(run, own_lane * own_rows))

        # The prefix and embedding inputs and the hidden output stay in HBM:
        # one DMA each at entry/exit instead of whole-batch VMEM windows live
        # for the entire kernel.
        def load_prefix(staged, semaphore):
            copy = tpu.make_async_copy(prefix_ref, staged, semaphore)
            copy.start()
            copy.wait()
            if attention_dp_ownership:
                def take_owned_rows(first):
                    prefix_vmem[:dp_held_rows] = staged[first : first + dp_held_rows]

                for_dp_owned_rows(take_owned_rows)

        if attention_dp_ownership:
            pl.run_scoped(load_prefix, tpu.VMEM(prefix_ref.shape, prefix_ref.dtype),
                          tpu.SemaphoreType.DMA)
        elif not embedding_send:
            pl.run_scoped(functools.partial(load_prefix, prefix_vmem), tpu.SemaphoreType.DMA)
        if blocks_hbm is not None:
            blocks_shape = blocks_hbm.shape

            class _BlocksProxy:
                ref = None
                shape = blocks_shape
                dtype = jnp.bfloat16
                # (HBM ref, semaphores, waited units, other half, loaded) while a streamed load is in flight; other half:
                # None when every unit loads, else the condition under which the half of the units another core mixes
                # loads; loaded(unit): None, or the traced condition under which the unit loads (else it was zero-filled).
                streaming = None
                core = None  # the core whose branch of when_each(by_core=True) is being traced

                def wait_unit(self, unit):
                    """Wait for unit ``unit``'s streamed load, a row pair or a snapshot tile (trace-time once; the callers' rows always run)."""
                    if self.streaming is None or unit in self.streaming[2]:
                        return
                    self.streaming[2].add(unit)

                    def wait():
                        copy = tpu.make_async_copy(blocks_hbm.at[unit], self.ref.at[unit], self.streaming[1].at[unit])
                        loaded = self.streaming[4](unit)
                        if loaded is None:
                            copy.wait()
                        else:
                            pl.when(loaded)(copy.wait)

                    other_half = self.streaming[3]
                    if other_half is None:
                        wait()
                        return
                    if self.core is None:
                        raise ValueError("a load by core waits for its units in when_each(by_core=True)")
                    if unit // (blocks_shape[0] // 2) == self.core:
                        wait()
                    elif other_half is not False:
                        pl.when(other_half)(wait)

                def wait_remaining(self):
                    if self.streaming is not None:
                        for unit in range(blocks_shape[0]):
                            self.wait_unit(unit)

                def when_each(self, branches, *, by_core=False):
                    """``pl.when(condition)(fn)`` for exclusive ``(condition, fn)`` branches: each waits for the units it
                    reads as it reads them and for the rest after it, so every unit is waited for once on every path.
                    ``by_core``: branch c runs on core c (``with_blocks(by_core=True)``)."""
                    waited = None if self.streaming is None else set(self.streaming[2])
                    for index, (condition, fn) in enumerate(branches):
                        def branch(fn=fn, index=index):
                            self.core = index if by_core else None
                            fn()
                            self.wait_remaining()
                            self.core = None

                        pl.when(condition)(branch)
                        if waited is not None:
                            self.streaming[2].intersection_update(waited)
                    if waited is not None:
                        self.streaming[2].update(range(blocks_shape[0]))

                def __getitem__(self, index):
                    return self.ref[index]

                def __setitem__(self, index, value):
                    self.ref[index] = value

                @property
                def at(self):
                    return self.ref.at

            blocks_vmem = _BlocksProxy()

            def with_blocks(fn, *, load=True, store=None, stream=False, by_core=False, after_load=None,
                            read_blocks=None):
                """Run ``fn`` with the residual snapshots in a scoped VMEM buffer loaded from (and optionally stored
                to) their HBM home. ``store``: None, True, or a traced condition. ``by_core`` (streamed): each core
                mixes the rows of one half of the units (``when_each(by_core=True)``), so it loads the other core's
                half only when ``store`` writes every unit back. ``after_load``: run once the load has started.
                ``read_blocks`` (streamed snapshot tiles): only the tiles of blocks below this count load. A later
                block weighs exactly zero in the mixture and is not yet written this step: its tile holds the step's
                zeros (block 0 at layer 0: the embedding, which that layer's snapshot overwrites), so it is
                zero-filled in VMEM instead; the mixture and any write-back are the same bits."""
                def tile_loaded(unit):
                    # snapshot_tile: tile 8g + i holds block i.
                    return None if read_blocks is None else unit % 8 < read_blocks

                def run(buf, semaphore, unit_semaphores):
                    blocks_vmem.ref = buf
                    if load and stream:
                        # Every row pair's load starts now; each row waits for its own pair (``block_rows``), so the HBM
                        # read overlaps the mixing of the earlier rows.
                        def start(units):
                            for unit in units:
                                copy = tpu.make_async_copy(blocks_hbm.at[unit], buf.at[unit], unit_semaphores.at[unit])
                                loaded = tile_loaded(unit)
                                if loaded is None:
                                    copy.start()
                                    continue
                                pl.when(loaded)(copy.start)

                                @pl.when(jnp.logical_not(loaded))
                                def zero_fill(unit=unit):
                                    buf[unit] = jnp.zeros(blocks_shape[1:], jnp.bfloat16)

                        other_half = None
                        if by_core and store is not True:
                            other_half = False if store is None else store
                            half = blocks_shape[0] // 2
                            lane = jax.lax.axis_index("tp") % 2
                            for core in range(2):
                                loads = lane == core if other_half is False else (lane == core) | other_half
                                pl.when(loads)(functools.partial(start, range(core * half, (core + 1) * half)))
                        else:
                            start(range(blocks_shape[0]))
                        blocks_vmem.streaming = (blocks_hbm, unit_semaphores, set(), other_half, tile_loaded)
                    elif load:
                        copy = tpu.make_async_copy(blocks_hbm, buf, semaphore)
                        copy.start()
                        copy.wait()
                    if after_load is not None:
                        after_load()
                    fn()
                    blocks_vmem.wait_remaining()
                    blocks_vmem.streaming = None
                    if store is not None:
                        def write_back():
                            copy = tpu.make_async_copy(buf, blocks_hbm, semaphore)
                            copy.start()
                            copy.wait()
                        if store is True:
                            write_back()
                        else:
                            pl.when(store)(write_back)
                    blocks_vmem.ref = None
                pl.run_scoped(run, tpu.VMEM(blocks_shape, jnp.bfloat16), tpu.SemaphoreType.DMA,
                              tpu.SemaphoreType.DMA((blocks_shape[0],)))

            with_blocks(lambda: blocks_vmem.__setitem__(Ellipsis, jnp.zeros(blocks_shape, jnp.bfloat16)),
                        load=False, store=True)
        else:
            blocks_vmem[...] = jnp.zeros(blocks_vmem.shape, blocks_vmem.dtype)
        def snapshot_place(index, row):
            """Tile and sublane of block ``index`` of held row ``row`` (``snapshot_tile_rows``): held rows
            16g..16g + 15 keep their eight blocks in tiles 8g..8g + 7, a row on each sublane; with eight
            tile rows two blocks share a tile."""
            if snapshot_tile_rows < 16:
                flat = index * snapshot_tile_rows + row
                return flat // 16, flat % 16
            return row // 16 * 8 + index, row % 16

        def snapshot_tile(index, row):
            """The tile holding block ``index`` of held row ``row`` (:func:`snapshot_place`)."""
            tile = snapshot_place(index, row)[0]
            if blocks_hbm is not None:
                blocks_vmem.wait_unit(tile)
            return blocks_vmem.at[tile]

        def block_tile(index, start):
            """Snapshot block ``index`` of held rows start..start + 8 (``snapshot_tile_rows``)."""
            return snapshot_tile(index, start).at[pl.ds(snapshot_place(index, start)[1], 8)]

        def block_rows(row, count=8):
            """The residual snapshots of one batch row, ``[count, hidden]``."""
            if snapshot_tile_rows:
                return jnp.concatenate([
                    snapshot_tile(index, row)[pl.ds(snapshot_place(index, row)[1], 1)].astype(jnp.float32)
                    for index in range(count)
                ])
            if blocks_block_major:
                row = row % block_rows_held  # owned rows are held locally
                if blocks_hbm is not None:
                    blocks_vmem.wait_unit(row // 2)
                return blocks_vmem[row // 2, pl.ds((row % 2) * 8, count)]
            return blocks_vmem[row] if count == 8 else blocks_vmem[row, :count]

        def refresh_block_rms(row):
            """Cache held row ``row``'s snapshots' reciprocal RMS after they change
            (the same reduction the mixture would run on them)."""
            block_rms_vmem[row] = jnp.broadcast_to(
                _reciprocal_rms(block_rows(row).astype(jnp.float32), eps), block_rms_vmem.shape[1:])

        def cached_rms(row):
            return block_rms_vmem[row % block_rows_held][:, :1] if cached_block_rms else None

        def initialize_blocks(embedding_ref):
            if blocks_hbm is not None:  # the B256 VMEM profile: the snapshots are in HBM, so bring them in for the row inserts
                with_blocks(lambda: insert_embedding_rows(embedding_ref), store=True)
            else:
                insert_embedding_rows(embedding_ref)

        def insert_embedding_rows(embedding_ref):
            if snapshot_tile_rows:
                def initialize_owned_blocks(first):
                    # Block 0's held rows open the first tile of each 16 held rows.
                    for start in range(0, dp_held_rows, 16):
                        size = min(16, dp_held_rows - start)
                        snapshot_tile(0, start)[pl.ds(0, size)] = embedding_ref[
                            pl.ds(first + start, size)
                        ].astype(jnp.bfloat16)

                for_dp_owned_rows(initialize_owned_blocks)
            elif attention_dp_ownership:
                def initialize_owned_blocks(first):
                    def initialize_own(own_first):
                        for local in range(own_rows):
                            blocks_vmem[local // 2, pl.ds((local % 2) * 8, 1)] = embedding_ref[
                                pl.ds(first + own_first + local, 1)
                            ].astype(jnp.bfloat16)

                    for_own_rows(initialize_own)

                for_dp_owned_rows(initialize_owned_blocks)
                if cached_block_rms:
                    for local in range(block_rows_held):
                        refresh_block_rms(local)
            elif blocks_owned:
                owner_of_rank = (jax.lax.axis_index("tp") % 8) // (8 // sp_owners)
                for owner_index in range(sp_owners):
                    @pl.when(owner_of_rank == owner_index)
                    def initialize_owned_blocks(owner_index=owner_index):
                        for local in range(owned_rows):
                            blocks_vmem[local // 2, pl.ds((local % 2) * 8, 1)] = embedding_ref[
                                pl.ds(owner_index * owned_rows + local, 1)
                            ].astype(jnp.bfloat16)
            elif blocks_block_major:
                for row in range(batch_size):
                    blocks_vmem[row // 2, pl.ds((row % 2) * 8, 1)] = embedding_ref[
                        pl.ds(row, 1)
                    ].astype(jnp.bfloat16)
            else:
                blocks_vmem[:, 0] = embedding_ref[...].astype(jnp.float32)

        def staged_blocks(embedding_vmem, semaphore):
            copy = tpu.make_async_copy(embedding_ref, embedding_vmem, semaphore)
            copy.start()
            copy.wait()
            initialize_blocks(embedding_vmem)

        # With layer zero included, its pre-mixture has no active snapshots.
        # That layer seeds snapshot zero from prefix before any later read.
        # Keep all snapshot slots zero-initialized so masked arithmetic stays
        # finite; only omit the redundant embedding DMA and row insertion.
        if not embedding_send and not (include_layer_zero and attention_dp == 2
                                       and batch_size in (64, 128, 256) and sequence_rows == 1):
            pl.run_scoped(
                staged_blocks,
                tpu.VMEM(embedding_ref.shape, embedding_ref.dtype),
                tpu.SemaphoreType.DMA,
            )

        def owner_indices(pair):
            return (pair,) if owner_generic else range(sp_owners)

        def owner_when(pair, owner):
            if owner_generic:
                return lambda function: function()
            return pl.when(pair == owner)

        def owner_start(start):
            return pl.multiple_of(start, 16) if owner_generic else start

        def owner_block_row(global_row, local_row):
            # Above B16 each owner holds only its own rows' snapshots.
            return local_row if owner_generic else global_row

        def owner_prefix_row(global_row, row_slice, local_row):
            if owner_generic:
                return prefix_vmem[row_slice][local_row : local_row + 1]
            return prefix_vmem[pl.ds(global_row, 1)]

        def residual(destination, folded, active_block_count):
            _residual_mixture_by_row(
                blocks_vmem[...],
                prefix_vmem[...],
                destination,
                folded,
                active_block_count,
                batch_size=batch_size,
                epsilon=eps,
                relaxed_reduction_order=(
                    residual_reduction_order == "relaxed"
                ),
            )

        def store_mixed_rows(compute_row, destination, after_row=None):
            """Write the destination's owned rows. Above two rows per pair
            (B16) each row runs in its own region: unrolled rows would keep
            every row's 8 x hidden FP32 blocks live and spill. DP2 B4's four
            rows (one owner) stay unrolled."""
            rows = destination.shape[0]
            if rows <= 2 or sp_owners == 1:
                destination[...] = jnp.concatenate(
                    [compute_row(local_row) for local_row in range(rows)],
                    axis=0,
                )
                return
            for local_row in range(rows):
                # A runtime condition (never false) so the row is its own region.
                @pl.when(communication_workspace.reduction_phase[0] >= 0)
                def store_row(local_row=local_row):
                    destination[pl.ds(local_row, 1)] = compute_row(local_row)
                    if after_row is not None:
                        after_row(local_row)

        def normalize_group_rows(destination, scale, index, group):
            """Normalize rows index * group .. index * group + group - 1 of ``destination`` in place."""
            rows = pl.ds(pl.multiple_of(index * group, group), group)
            value = destination[rows].astype(jnp.float32)
            destination[rows] = (
                value * jax.lax.rsqrt(jnp.mean(value * value, axis=1, keepdims=True) + eps) * scale[...]
            ).astype(jnp.bfloat16)

        def normalize_core_rows(scale):
            """This core's normalization group of its held rows (``hbm_mixed_by_core``), in a loop of one trip as
            :func:`normalize` runs its groups (whose spills a loop keeps small)."""
            lane = jax.lax.axis_index("tp") % 2

            def normalize_group(index, carry):
                normalize_group_rows(dp_owned_vmem, scale, index, NORMALIZE_GROUP_ROWS)
                return carry

            # Traced bounds: a static one-trip loop is inlined.
            jax.lax.fori_loop(lane, lane + 1, normalize_group, 0)

        def normalize(destination, scale):
            group = NORMALIZE_GROUP_ROWS if _vmem_profile() else 0
            held = destination.shape[0]
            if group and held > group and held % group == 0:
                # experiment: row groups in a real loop bound the live FP32 rows (the whole block is held x hidden FP32)
                def normalize_group(index, carry):
                    normalize_group_rows(destination, scale, index, group)
                    return carry

                jax.lax.fori_loop(0, held // group, normalize_group, 0)
                return
            value = destination[...].astype(jnp.float32)
            destination[...] = (
                value
                * jax.lax.rsqrt(
                    jnp.mean(value * value, axis=1, keepdims=True) + eps
                )
                * scale[...]
            ).astype(jnp.bfloat16)

        dp_owned_vmem = _bf16_rows_view(
            communication_workspace.attention_output_vmem,
            dp_held_rows,
            hidden_size,
        ) if attention_dp_ownership else None
        # ATTENTION_OUTPUT_ROW_PARTS: started by the output projection, finished part by part by the mixture.
        attention_output_parts = _OwnRowPartsReduction(
            communication_workspace.projection_staging_vmem,
            (communication_workspace.shared_host_reduction_vmem.bitcast(jnp.bfloat16)
             if group_rows in ATTENTION_OUTPUT_BF16_HOST_ROWS else communication_workspace.shared_host_reduction_vmem),
            communication_workspace.send_semaphores, communication_workspace.receive_semaphores,
            output_part_semaphores, dp_held_rows, own_attention_split, output_row_parts, hidden_size // 2,
        ) if output_row_parts > 1 else None

        # Expert/projection ABIs retain their existing pair ownership. Only
        # mixture rows and the following gathers use eight independent owners.
        sp8_rows_vmem = dp_owned_vmem if sp8_residual else None

        def sp8_owned_value():
            value = sp8_rows_vmem[...]
            return jnp.where(jax.lax.axis_index("tp") % 2 == 0,
                             value[:8], value[8:16])

        def store_relaxed_mixed_rows(folded, active_blocks, destination, first, count):
            """Rows first..first + count of the relaxed mixture into the same
            rows of ``destination`` (``_relaxed_residual_mixture_rows``)."""
            def run(sums):
                for start in range(first, first + count, RESIDUAL_MIXTURE_ROWS):
                    size = min(RESIDUAL_MIXTURE_ROWS, first + count - start)
                    destination[pl.ds(start, size)] = _relaxed_residual_mixture_rows(
                        lambda row, start=start: block_rows(start + row),
                        prefix_vmem.at[pl.ds(start, size)],
                        folded,
                        active_blocks,
                        sums,
                        epsilon=eps,
                        packed_sums=packed_mixture_sums,
                        block_rms=lambda row, start=start: cached_rms(start + row),
                    )

            pl.run_scoped(run, tpu.VMEM(_residual_mixture_sums_shape(hidden_size, packed_mixture_sums), jnp.float32))

        def store_block_scores(folded, active_blocks, starts, by_block=False):
            """``_snapshot_block_scores`` of the eight held rows from each of ``starts`` into ``block_scores_vmem``
            (block i in lane i), for a later mixture of the same snapshots (``store_tile_mixed_rows``' scores_ready).
            ``by_block``: each block scored and stored in a region of its own, so one block's FP32 tile is live at a
            time rather than all eight (the same scores in the same lanes)."""
            never_false = communication_workspace.reduction_phase[0] >= 0
            lane = jax.lax.broadcasted_iota(jnp.int32, block_scores_vmem.shape[1:], 1)
            for start in starts:
                if by_block:
                    block_scores_vmem[start // 8] = jnp.full(lane.shape, -jnp.inf, jnp.float32)
                    for index in range(8):
                        @pl.when(never_false)
                        def store_block_score(start=start, index=index):
                            score = jnp.where(
                                index < active_blocks,
                                _mixture_row_scores(block_tile(index, start)[...].astype(jnp.float32), folded, eps),
                                -jnp.inf)
                            block_scores_vmem[start // 8] = jnp.where(lane == index, score, block_scores_vmem[start // 8])
                    continue

                @pl.when(never_false)
                def store_scores(start=start):
                    scores = _snapshot_block_scores(lambda block: block_tile(block, start)[...], folded, active_blocks,
                                                    eps)
                    block_scores_vmem[start // 8] = functools.reduce(
                        lambda packed, block: jnp.where(lane == block, scores[block], packed), range(8),
                        jnp.full(lane.shape, -jnp.inf, jnp.float32))

        def score_snapshot_tiles(folded, active_blocks, by_block=False):
            """``store_block_scores`` of the held rows this core mixes (``for_core_starts``), from a load of the active
            blocks' tiles when the snapshots are in HBM (``hbm_mixed_by_core``: each core loads and scores its own
            rows' tiles, as ``mix_dp_rows`` mixes them). ``by_block``: resident snapshots only (store_block_scores)."""
            score = functools.partial(for_core_starts, functools.partial(store_block_scores, folded, active_blocks,
                                                                         by_block=by_block))
            if by_block and blocks_hbm is not None:
                raise ValueError("by-block snapshot scores need resident snapshot tiles")
            if blocks_hbm is None:
                score()
                return
            if not hbm_mixed_by_core:
                with_blocks(score, stream=_config().blocks_stream, read_blocks=active_blocks)
                return

            def score_core_rows():
                blocks_vmem.when_each([
                    (jax.lax.axis_index("tp") % 2 == core,
                     functools.partial(store_block_scores, folded, active_blocks,
                                       range(core * pair_split_row, (core + 1) * pair_split_row, 8)))
                    for core in range(2)
                ], by_core=True)

            with_blocks(score_core_rows, stream=_config().blocks_stream, by_core=True, read_blocks=active_blocks)

        def for_core_starts(body):
            """``body(starts)`` for the eight-row starts of the held rows this core mixes (``mix_dp_rows``' by_core)."""
            if not rows_mixed_by_core:
                body(range(0, dp_held_rows, 8))
                return
            for core, (first, end) in enumerate(((0, pair_split_row), (pair_split_row, dp_held_rows))):
                pl.when(jax.lax.axis_index("tp") % 2 == core)(functools.partial(body, range(first, end, 8)))

        def store_tile_mixed_rows(folded, active_blocks, destination, after_rows=None, starts=None, scores_ready=False):
            """The held rows' relaxed mixture from block-by-block snapshots
            (``_relaxed_residual_mixture_tile``), eight rows a region (only the
            regions from ``starts``); ``after_rows(start, size)`` once each region's rows are stored.
            ``scores_ready``: ``store_block_scores`` has scored these snapshots for this mixture."""
            never_false = communication_workspace.reduction_phase[0] >= 0
            for start in range(0, dp_held_rows, 8) if starts is None else starts:
                size = min(8, dp_held_rows - start)

                @pl.when(never_false)
                def store_rows(start=start, size=size):
                    _relaxed_residual_mixture_tile(
                        lambda index: block_tile(index, start)[...],
                        prefix_vmem.at[pl.ds(start, size)],
                        folded,
                        active_blocks,
                        lambda value: destination.__setitem__(pl.ds(start, size), value),
                        never_false,
                        epsilon=eps,
                        block_scores=block_scores_vmem.at[start // 8] if scores_ready else None,
                    )
                    if after_rows is not None:
                        after_rows(start, size)

        def store_output_part_mixed_rows(folded, active_blocks, layer_index, after_rows, scores_ready):
            """The post-attention mixture of this core's own rows by the attention output's row parts
            (``attention_output_parts``): as each part's reduction lands, add its rows to ``prefix`` and run
            ``store_tile_mixed_rows``' region for its eight-row tile, keeping only the part's rows, then
            ``after_rows`` for them. A tile's rows do not mix with each other, so the kept rows are the same bits."""
            never_false = communication_workspace.reduction_phase[0] >= 0
            parts = attention_output_parts

            def mix_core_parts(own_lane):
                count = parts.part_rows(own_lane)
                for part in range(parts.parts):
                    first = parts.first_row(own_lane, part)
                    start = first // 8 * 8
                    size = min(8, dp_held_rows - start)
                    parts.finish(part, own_lane, dp_owned_vmem)
                    own = pl.ds(first, count)
                    prefix_vmem[own] = jnp.where(
                        layer_index % 12 == 0,
                        dp_owned_vmem[own],
                        prefix_vmem[own] + dp_owned_vmem[own],
                    ).astype(jnp.bfloat16)

                    @pl.when(never_false)
                    def store_rows(first=first, start=start, size=size):
                        _relaxed_residual_mixture_tile(
                            lambda index: block_tile(index, start)[...],
                            prefix_vmem.at[pl.ds(start, size)],
                            folded,
                            active_blocks,
                            lambda value: dp_owned_vmem.__setitem__(
                                pl.ds(first, count), value[first - start : first - start + count]),
                            never_false,
                            epsilon=eps,
                            block_scores=block_scores_vmem.at[start // 8] if scores_ready else None,
                        )
                        after_rows(first, count)

            for own_lane in range(2):
                pl.when(jax.lax.axis_index("tp") % 2 == own_lane)(functools.partial(mix_core_parts, own_lane))

        def store_snapshot_tiles(block):
            """Snapshot block ``block`` of the held rows from ``prefix`` straight into its HBM tiles
            (``snapshot_tile``: held rows 16g..16g + 15 keep their blocks in tiles 8g..8g + 7), the only tiles
            a snapshot layer changes. Each core writes its own HBM home whole."""
            assert blocks_hbm is not None and snapshot_tile_rows and blocks_shape[1] == 16

            def run(semaphores):
                copies = [
                    tpu.make_async_copy(prefix_vmem.at[pl.ds(16 * group, 16)], blocks_hbm.at[8 * group + block],
                                        semaphores.at[group])
                    for group in range(dp_held_rows // 16)
                ]
                for copy in copies:
                    copy.start()
                for copy in copies:
                    copy.wait()

            pl.run_scoped(run, tpu.SemaphoreType.DMA((dp_held_rows // 16,)))

        # ATTENTION_OUTPUT_BY_CORE_SHAPES: each core's half of the held rows, run(core) on that core.
        by_core_rows = dp_held_rows // 2

        def for_core(run):
            lane = jax.lax.axis_index("tp") % 2
            for core in range(2):
                pl.when(lane == core)(functools.partial(run, core))

        def residual_rows_copy(core):
            # In flight from q9b to q0: until then a core touches only its own half of prefix, and nothing else
            # writes the attention output's spare rows, where the other core's rows land below whole tiles.
            return _own_residual_rows_copy(prefix_vmem, communication_workspace.attention_output_vmem, dp_held_rows,
                                           core, by_core_rows, communication_workspace.output_pair_semaphores)

        def take_other_residual_rows(core):
            """Wait for the other core's residual rows (residual_rows_copy) and for this core's copy to have read its own."""
            residual_rows_copy(core).wait_send()
            residual_rows_copy(core ^ 1).wait_recv()
            if by_core_rows % 16:
                other = (core ^ 1) * by_core_rows
                prefix_vmem[pl.ds(other, by_core_rows)] = communication_workspace.attention_output_vmem[
                    pl.ds(dp_held_rows + other, by_core_rows)]

        def aux_copies(aux, lane=None, arrivals=False):
            """aux_direct_capture: this core's copies of its held rows into ``aux`` (_aux_rows_copies; with own attention
            rows, _aux_own_rows_copies on core ``lane``): (remote copies, own copies), or the copies that arrive here."""
            rows = prefix_vmem.at[pl.ds(0, dp_held_rows)]
            semaphores = tuple(aux_semaphore.at[index] for index in (1, 2, 3))
            if own_attention_split is not None:
                return _aux_own_rows_copies(rows, aux, own_attention_split, lane, semaphores, cross_peer=aux_cross_peer,
                                            arrivals=arrivals)
            remote, own = _aux_rows_copies(rows, aux, dp_held_rows // 2, semaphores, cross_peer=aux_cross_peer)
            return remote if arrivals else (remote, (own,))  # as many copies of the same size arrive as it sends

        def for_aux_lane(run):
            """``run(lane)`` on each core where its aux copies are of its own rows (aux_copies' lane), else ``run()``."""
            if own_attention_split is None:
                run()
            else:
                for_core(run)

        def mix_dp_rows(folded, active_blocks, *, layer_index,
                        attention_output=False, start_block=False, after_rows=None, by_core=False, after_load=None,
                        scores_ready=False, starts=None):
            """The held rows' residual mixture; ``after_load`` runs once their snapshots' load has started.
            ``scores_ready``: as in ``store_tile_mixed_rows``. ``starts`` (the attention output's mixture from resident
            snapshot tiles, not by core): only the rows of the eight-row regions from ``starts`` take the attention
            output and mix."""
            assert not scores_ready or snapshot_tile_rows
            assert starts is None or (attention_output and snapshot_tile_rows and blocks_hbm is None and not (
                by_core or single_owner or output_by_core or sp8_residual or kda_shard_swap))
            if attention_output and attention_output_parts is not None:
                assert own_attention_rows and snapshot_tile_rows and after_rows is not None
                assert blocks_hbm is None and not start_block
                if after_load is not None:
                    after_load()
                store_output_part_mixed_rows(folded, active_blocks, layer_index, after_rows, scores_ready)
                return
            # Rows mixed by core under the B256 profile: a snapshot layer's mixture loads only the core's own tiles
            # and writes back none; the new block's tiles are stored from prefix after it (store_snapshot_tiles).
            snapshot_by_core = start_block and by_core and hbm_mixed_by_core
            rows = slice(0, dp_held_rows) if starts is None else slice(starts[0], min(starts[-1] + 8, dp_held_rows))
            if attention_output and single_owner:
                def add_own_output(first):
                    assert dp_owned_vmem is not None
                    own = pl.ds(first, own_rows)
                    prefix_vmem[own] = jnp.where(
                        layer_index % 12 == 0,
                        dp_owned_vmem[own],
                        prefix_vmem[own] + dp_owned_vmem[own],
                    ).astype(jnp.bfloat16)

                for_own_rows(add_own_output)
            elif attention_output and output_by_core:
                def add_own_output(core):
                    own = pl.ds(core * by_core_rows, by_core_rows)
                    prefix_vmem[own] = jnp.where(
                        layer_index % 12 == 0,
                        dp_owned_vmem[own],
                        prefix_vmem[own] + dp_owned_vmem[own],
                    ).astype(jnp.bfloat16)
                    # Waited for where the MoE output is added (take_other_residual_rows): the residual changes there.
                    residual_rows_copy(core).start()

                for_core(add_own_output)
            elif attention_output and own_attention_rows:
                def add_core_output(first, count):
                    # Only this core's rows of the attention output are current (ATTENTION_OUTPUT_OWN_ROWS_SHAPES).
                    own = pl.ds(first, count)
                    prefix_vmem[own] = jnp.where(
                        layer_index % 12 == 0,
                        dp_owned_vmem[own],
                        prefix_vmem[own] + dp_owned_vmem[own],
                    ).astype(jnp.bfloat16)

                for_core_rows(add_core_output)
            elif attention_output:
                prefix_vmem[rows] = jnp.where(
                    layer_index % 12 == 0,
                    dp_owned_vmem[rows],
                    prefix_vmem[rows] + dp_owned_vmem[rows],
                ).astype(jnp.bfloat16)

            def _mix_and_snapshot():
                def mix_row(row):
                    return _residual_mixture_row(
                        block_rows(row),
                        prefix_vmem[row : row + 1],
                        folded,
                        active_blocks,
                        epsilon=eps,
                        relaxed_reduction_order=residual_reduction_order == "relaxed",
                        block_rms=cached_rms(row),
                    )

                mix_relaxed_rows = residual_reduction_order == "relaxed"
                if sp8_residual:
                    # RMS keeps a native 16-row geometry; initialize unused rows
                    # rather than reading undefined scratch on the first layer.
                    sp8_rows_vmem[...] = jnp.zeros((16, hidden_size), jnp.bfloat16)
                    for lane in range(2):
                        @pl.when(jax.lax.axis_index("tp") % 2 == lane)
                        def mix_half(lane=lane):
                            if mix_relaxed_rows:
                                store_relaxed_mixed_rows(folded, active_blocks, sp8_rows_vmem, lane * 8, 8)
                                return
                            for local_row in range(8):
                                @pl.when(communication_workspace.reduction_phase[0] >= 0)
                                def store_row(local_row=local_row):
                                    row = lane * 8 + local_row
                                    # Index the full transformed view directly,
                                    # avoiding an unsupported nested half-row view.
                                    sp8_rows_vmem[pl.ds(row, 1)] = mix_row(row)
                elif single_owner:
                    def mix_own(first):
                        assert dp_owned_vmem is not None
                        if mix_relaxed_rows:
                            store_relaxed_mixed_rows(folded, active_blocks, dp_owned_vmem, first, own_rows)
                            return
                        for local_row in range(own_rows):
                            @pl.when(communication_workspace.reduction_phase[0] >= 0)
                            def store_row(local_row=local_row):
                                dp_owned_vmem[pl.ds(first + local_row, 1)] = mix_row(first + local_row)

                    for_own_rows(mix_own)
                else:
                    destination = normalized_vmem if start_block and kda_shard_swap else dp_owned_vmem
                    if by_core:
                        # Each core of the pair mixes only the rows it sends (pair_split_row).
                        core_rows = ((0, pair_split_row), (pair_split_row, dp_held_rows))

                        def mix_core_rows(core):
                            first, end = core_rows[core]
                            if snapshot_tile_rows:
                                store_tile_mixed_rows(folded, active_blocks, destination, after_rows,
                                                      starts=range(first, end, 8), scores_ready=scores_ready)
                            else:
                                assert mix_relaxed_rows and after_rows is None
                                store_relaxed_mixed_rows(folded, active_blocks, destination, first, end - first)

                        branches = [(jax.lax.axis_index("tp") % 2 == core, functools.partial(mix_core_rows, core))
                                    for core in range(2)]
                        if blocks_hbm is not None:
                            blocks_vmem.when_each(branches, by_core=True)
                        else:
                            for condition, mix_core in branches:
                                pl.when(condition)(mix_core)
                    elif snapshot_tile_rows:
                        store_tile_mixed_rows(folded, active_blocks, destination, after_rows, starts=starts,
                                              scores_ready=scores_ready)
                    # Rows sent as they are ready without snapshot tiles keep one
                    # region per row, which measured faster than two-row passes.
                    elif mix_relaxed_rows and after_rows is None:
                        store_relaxed_mixed_rows(folded, active_blocks, destination, 0, dp_held_rows)
                    else:
                        store_mixed_rows(
                            mix_row, destination,
                            after_row=None if after_rows is None else lambda row: after_rows(row, 1),
                        )
                if blocks_hbm is not None:
                    blocks_vmem.wait_remaining()  # the snapshot below reads every pair (and runs under a condition)
                if start_block and snapshot_tile_rows and not snapshot_by_core:
                    @pl.when(layer_index % 12 == 0)
                    def snapshot_tiles():
                        for start in range(0, dp_held_rows, 8):
                            rows = prefix_vmem[start : start + 8]
                            for index in range(8):
                                tile = block_tile(index, start)
                                tile[...] = jnp.where(layer_index // 12 == index, rows, tile[...])
                elif start_block:
                    @pl.when(layer_index % 12 == 0)
                    def snapshot():
                        def snapshot_own(first):
                            for row in range(own_rows):
                                half = blocks_vmem.at[row // 2, pl.ds((row % 2) * 8, 8)]
                                mask = jax.lax.broadcasted_iota(jnp.int32, half.shape, 0)
                                half[...] = jnp.where(
                                    mask == layer_index // 12, prefix_vmem[first + row : first + row + 1], half[...],
                                )
                                if cached_block_rms:
                                    refresh_block_rms(row)

                        for_own_rows(snapshot_own)

            if blocks_hbm is not None:
                with_blocks(_mix_and_snapshot,
                            store=(layer_index % 12 == 0) if start_block and not snapshot_by_core else None,
                            # Only at 32 held rows does each core's half of the rows own half of the tiles.
                            stream=_config().blocks_stream, by_core=by_core and hbm_mixed_by_core,
                            after_load=after_load, read_blocks=active_blocks if snapshot_tile_rows else None)
                if snapshot_by_core:
                    pl.when(layer_index % 12 == 0)(functools.partial(store_snapshot_tiles, layer_index // 12))
            else:
                if after_load is not None:
                    after_load()
                _mix_and_snapshot()

        def normalize_dp_rows(scale, *, split=False):
            if split:
                # Preserve the 16-row normalization geometry. Unowned rows
                # are not communicated or consumed by any later computation.
                normalize(sp8_rows_vmem, scale)
                return
            if batch_size in (48, 80):
                # The operand of the program it replaces (B64's native 16 rows, B96's 12), padded in registers
                # (owned_rows_vmem holds 12 rows at B48).
                padded = 16 if batch_size == 48 else 12
                rows = jnp.concatenate(
                    (dp_owned_vmem[...], jnp.zeros((padded - group_rows_per_pair, hidden_size), jnp.bfloat16)))
                value = rows.astype(jnp.float32)
                normalized = value * jax.lax.rsqrt(jnp.mean(value * value, axis=1, keepdims=True) + eps) * scale[...]
                dp_owned_vmem[...] = normalized.astype(jnp.bfloat16)[:group_rows_per_pair]
                return
            if batch_size != 64:
                normalize(dp_owned_vmem, scale)
                return
            # Normalize in a native 16-row tile at the group's row lanes
            # (owned_rows_vmem is free until the following gather).
            group = jax.lax.axis_index("tp") // (32 // attention_dp)
            for data_group in range(attention_dp):
                @pl.when(group == data_group)
                def stage_native_rows(data_group=data_group):
                    first = data_group * group_rows_per_pair
                    parts = []
                    if first:
                        parts.append(jnp.zeros((first, hidden_size), jnp.bfloat16))
                    parts.append(dp_owned_vmem[...])
                    tail = 16 - first - group_rows_per_pair
                    if tail:
                        parts.append(jnp.zeros((tail, hidden_size), jnp.bfloat16))
                    owned_rows_vmem[...] = jnp.concatenate(tuple(parts), axis=0)
            normalize(owned_rows_vmem, scale)
            native_rows = owned_rows_vmem[...]
            for data_group in range(attention_dp):
                @pl.when(group == data_group)
                def select_normalized_rows(data_group=data_group):
                    first = data_group * group_rows_per_pair
                    dp_owned_vmem[...] = native_rows[first:first + group_rows_per_pair]

        rows_as_ready = (
            index_keys and attention_dp == 2 and attention_dp_ownership
            and not sp8_residual and not kda_shard_swap and dp_held_rows in (4, 8, 12, 16) and sequence_rows == 4
            and batch_size // sequence_rows in _config().dp_rows_sent_as_ready_batches
        )
        rows_as_ready_pieces = dp_held_rows // 2
        if route_in_gather and not rows_as_ready:
            raise ValueError("ROUTE_IN_GATHER_SHAPES routes the held rows in the rows-as-ready MoE-input gather")
        # The pair's cores split the mixture as they split the sends (KernelConfig.dp_rows_mixed_by_core_shapes).
        rows_mixed_by_core = rows_as_ready and pair_mixed_by_core and bool(snapshot_tile_rows)
        if output_by_core and not (rows_mixed_by_core or hbm_mixed_by_core):
            raise ValueError("ATTENTION_OUTPUT_BY_CORE_SHAPES needs the held rows mixed by core")
        # (The B256 profile's group rows share `normalized`, which _pair_halves_in_place's argument does not cover.)
        halves_in_place = (rows_mixed_by_core and dp2_shape in PRE_ATTENTION_HALVES_IN_PLACE_SHAPES
                           and not _vmem_profile())
        if halves_in_place and batch_size == 64:
            raise ValueError("PRE_ATTENTION_HALVES_IN_PLACE_SHAPES: batch 64 normalizes in a native 16-row stage")
        # The first held row that core 1 of a pair mixes or sends. Rows sent as ready and mixed by core split at the
        # second eight-row mix tile, so each core mixes whole tiles of its own rows (B24x4: eight rows and four).
        pair_split_row = 8 if rows_mixed_by_core else dp_held_rows // 2
        if rows_mixed_by_core and dp_held_rows <= 8:
            raise ValueError("dp_rows_mixed_by_core_shapes with rows sent as ready needs a second eight-row mix tile")
        # Without rows sent as ready, the post-attention mixture's block scores run while the pre-attention gather's HBM
        # wires are in flight (rows not on whole 16-row tiles: _gather_local_pair_rows' in_flight; rows mixed by core:
        # _gather_pair_halves_hbm's), from the snapshot tiles (score_snapshot_tiles).
        scores_under_wires = bool(block_score_tiles) and not rows_as_ready
        # PRE_ATTENTION_TILES_AS_MIXED_SHAPES: the gather's column halves leave as the mixture finishes each tile.
        tiles_as_mixed = dp2_shape in PRE_ATTENTION_TILES_AS_MIXED_SHAPES
        if tiles_as_mixed and not (
                dp2_shape in PRE_ATTENTION_FETCH_AS_LANDED_SHAPES and _vmem_profile() and pair_split_gather
                and dp_held_rows % 16 and snapshot_tile_rows and not (rows_as_ready or hbm_mixed_by_core
                                                                      or sp8_residual or single_owner)):
            raise ValueError("PRE_ATTENTION_TILES_AS_MIXED_SHAPES needs the HBM-wire gather of rows not on whole "
                             "16-row tiles, fetched as landed, from a mixture by snapshot tiles")
        # MOE_INPUT_TILES_AS_MIXED_SHAPES: the MoE-input gather's column halves leave as the mixture finishes each tile.
        moe_tiles_as_mixed = dp2_shape in MOE_INPUT_TILES_AS_MIXED_SHAPES
        if moe_tiles_as_mixed and not (
                _vmem_profile() and pair_split_gather and dp_held_rows % 16 and snapshot_tile_rows
                and not (rows_as_ready or hbm_mixed_by_core or sp8_residual or single_owner)):
            raise ValueError("MOE_INPUT_TILES_AS_MIXED_SHAPES needs the HBM-wire MoE-input gather of rows not on whole "
                             "16-row tiles from a mixture by snapshot tiles")
        # first_output_rows relies on block_score_tiles' wait for the mixture's folded query (norm_copies[1]).
        if output_tail_parts and not (moe_tiles_as_mixed and sp_owners == 4 and dp_held_rows > 16 and blocks_hbm is None
                                      and block_score_tiles
                                      and not (rows_mixed_by_core or kda_shard_swap or aux_direct_capture)):
            raise ValueError("ATTENTION_OUTPUT_TAIL_PARTS needs MOE_INPUT_TILES_AS_MIXED_SHAPES' mixture of the pair's "
                             "rows, from resident snapshot tiles scored ahead, not by core")
        if scores_under_wires and not (_vmem_profile() and (hbm_mixed_by_core or (
                pair_split_gather and dp_held_rows % 16 != 0 and not (sp8_residual or single_owner)))):
            raise ValueError("RESIDUAL_BLOCK_SCORE_SHAPES scores under the rows-as-ready pre-attention gather or the "
                             "HBM wires of rows not on whole 16-row tiles or mixed by core")
        # Each core holds only its own rows' attention output (ATTENTION_OUTPUT_OWN_ROWS_SHAPES): it sends only its own pieces,
        # which it also sends to the other core, as rows mixed by core do.
        own_attention_rows = own_attention_split is not None
        if own_attention_rows and not (rows_as_ready and snapshot_tile_rows and pair_split_row == own_attention_split):
            raise ValueError("ATTENTION_OUTPUT_OWN_ROWS_SHAPES needs rows sent as ready from snapshot tiles, split at pair_split_row")
        pieces_by_core = rows_mixed_by_core or own_attention_rows

        def for_core_rows(run):
            """``run(first, count)`` with the held rows this core mixes or sends (core 0: rows 0 .. pair_split_row - 1)."""
            for core, (first, end) in enumerate(((0, pair_split_row), (pair_split_row, dp_held_rows))):
                pl.when(jax.lax.axis_index("tp") % 2 == core)(functools.partial(run, first, end - first))

        def store_core_pieces(store_pieces, first, count, words, words_first):
            """``store_pieces`` of only this core's pieces among ``first .. first + count - 1``: every core mixes every
            held row, but only its own rows are current (own_attention_rows); the other core's pieces land by its swap."""
            split = pair_split_row // 2
            for core, (low, high) in enumerate(((0, split), (split, rows_as_ready_pieces))):
                start, end = max(first, low), min(first + count, high)
                if start < end:
                    pl.when(jax.lax.axis_index("tp") % 2 == core)(
                        functools.partial(store_pieces, start, end - start, words, words_first + start - first))

        def send_rows_when_ready(scale, send_piece, store_pieces=None):
            """``after_rows`` of :func:`mix_dp_rows`: once held rows ``first ..
            first + count - 1`` are stored, normalize as :func:`normalize_dp_rows`
            does, once for all of them, and send every two-row piece ending
            among them. With ``store_pieces`` (the row pieces' third function) the
            normalized rows pass through ``owned_rows_vmem`` (free until the
            following gather) into the wire by word moves; only with snapshot
            tiles, whose regions are whole pieces (the per-row path sends a row at a time)."""
            store_pieces = store_pieces if snapshot_tile_rows else None
            if store_pieces is not None and own_attention_rows and not rows_mixed_by_core:
                store_pieces = functools.partial(store_core_pieces, store_pieces)

            def store_normalized_pieces(first, count):
                first_piece = first // 2
                words = owned_rows_vmem.bitcast(jnp.uint32)
                if batch_size != 64:
                    value = dp_owned_vmem[...].astype(jnp.float32)
                    owned_rows_vmem[first : first + count] = (
                        value
                        * jax.lax.rsqrt(jnp.mean(value * value, axis=1, keepdims=True) + eps)
                        * scale[...]
                    ).astype(jnp.bfloat16)[first : first + count]
                    store_pieces(first_piece, count // 2, words, first_piece)
                    return
                stage_and_normalize_native_rows()
                group = jax.lax.axis_index("tp") // (32 // attention_dp)
                for data_group in range(attention_dp):
                    offset = data_group * group_rows_per_pair // 2
                    pl.when(group == data_group)(functools.partial(
                        store_pieces, first_piece, count // 2, words, offset + first_piece))

            def stage_and_normalize_native_rows():
                group = jax.lax.axis_index("tp") // (32 // attention_dp)
                for data_group in range(attention_dp):
                    @pl.when(group == data_group)
                    def stage_native_rows(data_group=data_group):
                        first = data_group * group_rows_per_pair
                        parts = []
                        if first:
                            parts.append(jnp.zeros((first, hidden_size), jnp.bfloat16))
                        parts.append(dp_owned_vmem[...])
                        tail = 16 - first - group_rows_per_pair
                        if tail:
                            parts.append(jnp.zeros((tail, hidden_size), jnp.bfloat16))
                        owned_rows_vmem[...] = jnp.concatenate(tuple(parts), axis=0)
                normalize(owned_rows_vmem, scale)

            def normalized_pieces():
                if batch_size != 64:
                    value = dp_owned_vmem[...].astype(jnp.float32)
                    normalized = (
                        value
                        * jax.lax.rsqrt(jnp.mean(value * value, axis=1, keepdims=True) + eps)
                        * scale[...]
                    ).astype(jnp.bfloat16)
                    return lambda row: normalized[row - 1 : row + 1]
                group = jax.lax.axis_index("tp") // (32 // attention_dp)
                stage_and_normalize_native_rows()
                native_rows = owned_rows_vmem[...]
                return lambda row: jnp.where(
                    group == 0,
                    native_rows[row - 1 : row + 1],
                    native_rows[group_rows_per_pair + row - 1 : group_rows_per_pair + row + 1],
                )

            def after_rows(first, count):
                last_rows = [row for row in range(first, first + count) if row % 2]
                if not last_rows:
                    return
                if store_pieces is not None:
                    assert first % 2 == 0 and count % 2 == 0
                    store_normalized_pieces(first, count)
                    for row in last_rows:
                        send_piece(row // 2, None)
                    return
                piece = normalized_pieces()
                for row in last_rows:
                    send_piece(row // 2, piece(row))

            return after_rows

        def send_tiles_when_mixed(scale, tile_copies):
            """``after_rows`` of :func:`store_tile_mixed_rows`: once the mixture has stored a 16-row tile of the held
            rows, or the last rows, normalize them in place as :func:`normalize_dp_rows` does row by row and start
            ``tile_copies(rows)``, their sends."""
            def after_rows(first, count):
                end = first + count
                if end % 16 and end != dp_held_rows:
                    return
                start = (end - 1) // 16 * 16
                size = end - start
                # Rows start .. end - 1 are group start // size of groups of size rows.
                assert start % size == 0, (start, size)
                normalize_group_rows(dp_owned_vmem, scale, start // size, size)
                for copy in tile_copies(pl.ds(start, end - start)):
                    copy.start()

            return after_rows

        def attention_tile_copies(rows):
            """``tile_copies`` of the pre-attention gather (``tiles_as_mixed``)."""
            return [copy for copy, _ in _pair_column_copies(
                dp_owned_vmem, communication_workspace.send_semaphores, communication_workspace.receive_semaphores,
                communication_workspace.attn_gather_hbm, rows=rows)]

        def moe_tile_copies(rows):
            """``tile_copies`` of the MoE-input gather (``moe_tiles_as_mixed``)."""
            group_copies, local_copies = _moe_column_copies(
                dp_owned_vmem, communication_workspace.send_semaphores, communication_workspace.receive_semaphores,
                communication_workspace.moe_gather_hbm, rows=rows, shards=attention_dp)
            return [*group_copies, *local_copies]

        def send_half_when_mixed(scale, send_half):
            """``after_rows`` of :func:`store_tile_mixed_rows` by core: after a core's last row, normalize as
            :func:`send_rows_when_ready` does and send the core's half (:func:`_pair_halves_in_place`)."""
            def after_rows(first, count):
                for row in range(first, first + count):
                    if (row + 1) % by_core_rows:
                        continue
                    core = row // by_core_rows
                    value = dp_owned_vmem[...].astype(jnp.float32)
                    send_half(core, (
                        value
                        * jax.lax.rsqrt(jnp.mean(value * value, axis=1, keepdims=True) + eps)
                        * scale[...]
                    ).astype(jnp.bfloat16)[core * by_core_rows : (core + 1) * by_core_rows])

            return after_rows

        rows_as_ready_dcp32 = (
            index_keys and attention_dp == 1 and sequence_parallel_pre_attention and attention_token_scatter
            and sp_owners == 4 and sequence_rows == 4 and owned_rows in (4, 8) and not owner_generic
            and batch_size // sequence_rows in _config().dcp32_rows_sent_as_ready_batches
        )

        def send_owned_rows_when_ready(scale, send_piece):
            """``after_row`` of :func:`store_mixed_rows`: after every second row,
            normalize the owned rows as ``normalize`` does and send those two."""
            def after_row(row):
                if row % 2 == 0:
                    return
                value = owned_rows_vmem[...].astype(jnp.float32)
                send_piece(row // 2, (
                    value
                    * jax.lax.rsqrt(jnp.mean(value * value, axis=1, keepdims=True) + eps)
                    * scale[...]
                ).astype(jnp.bfloat16)[row - 1 : row + 1])

            return after_row

        def owned_row_pieces():
            return _local_pair_row_pieces(
                owned_rows, hidden_size,
                communication_workspace.shared_local_reduction_vmem,
                communication_workspace.send_semaphores,
                communication_workspace.receive_semaphores,
                owned_rows // 2,
            )[:2]

        def swap_kda_projections(stream):
            """DP2 B2/B4's shard swap: this rank projects its own group's held
            shard for every row, sends the other group's rows to its
            counterpart there (which projects the other shard) and gets this
            group's rows of that shard back. Returns ``rows(order)``: the
            group's rows of the own shard's input projection (order 0), then,
            after the exchange, of the other shard's (order 1)."""
            rank = jax.lax.axis_index("tp")
            group = rank // (32 // attention_dp)
            projected = stream.dot(normalized_vmem[...], communication_workspace.reduction_phase[0] >= 0)
            projected = projected.astype(jnp.bfloat16)
            own = jnp.where(group == 0, projected[:group_rows], projected[group_rows:])
            other = jnp.where(group == 0, projected[group_rows:], projected[:group_rows])
            used = group_rows * projected.shape[1] // 128
            # The BF16 view of the FP32 lanes slices in row pairs: pad B2's
            # 13-row payload.
            payload = used + used % 2
            local = communication_workspace.shared_local_reduction_vmem
            send = local.at[4].bitcast(jnp.bfloat16).at[pl.ds(0, payload), :]
            receive = local.at[5].bitcast(jnp.bfloat16).at[pl.ds(0, payload), :]
            wire = other.reshape(used, 128)
            if payload != used:
                wire = jnp.concatenate([wire, jnp.zeros((payload - used, 128), jnp.bfloat16)])
            send[...] = wire
            copy = tpu.make_async_remote_copy(
                send, receive,
                communication_workspace.send_semaphores.at[14],
                communication_workspace.receive_semaphores.at[14],
                device_id=(rank ^ (32 // attention_dp),), device_id_type=pl.DeviceIdType.MESH,
            )
            copy.start()

            def rows(order):
                if order == 0:
                    return own
                copy.wait()
                return receive[...][:used].reshape(own.shape)

            return rows

        def gather_dp_rows(destination, *, split=False, halves_by_core=False, in_flight=None, rows_sent=False):
            if split:
                _gather_sp8_dp_moe_rows(
                    sp8_owned_value(), owned_rows_vmem, destination,
                    communication_workspace.shared_local_reduction_vmem,
                    communication_workspace.send_semaphores,
                    communication_workspace.receive_semaphores,
                    relay=plain_dp2)
                return
            # Restore the router's owned input as well as the complete MoE
            # input. No arithmetic occurs after normalization. Scratch lanes
            # 4..7 for DP transport are disjoint from local-gather lanes 0..3.
            if sp_owners == 1:
                destination[...] = dp_owned_vmem[...]
                return
            _gather_dp_moe_rows(
                dp_owned_vmem[...], owned_rows_vmem, destination,
                communication_workspace.shared_local_reduction_vmem,
                communication_workspace.send_semaphores,
                communication_workspace.receive_semaphores,
                attention_dp,
                pair_semaphores=communication_workspace.pair_semaphores if pair_split_gather else None,
                hbm_wires=communication_workspace.moe_gather_hbm,
                single_owner=single_owner,
                swap_receives=communication_workspace.moe_gather_swap_receives,
                halves_by_core=halves_by_core,
                in_flight=in_flight,
                rows_sent=rows_sent,
                own_split=own_attention_split,
                pair_ready=communication_workspace.pair_ready,
            )

        def mla_norm_row(name, index):
            ref = layer_weights[name]
            if len(ref.shape) == 3:
                return ref.at[index]
            query = dsa.QUERY_NORM_LANES
            lanes = pl.ds(0, query) if name == "m_qnorm" else pl.ds(query, ref.shape[-1] - query)
            return ref.at[pl.ds(index, 1), lanes]

        def norm_row(name, index):
            offset = norm_offsets.get(name, 0)
            return layer_weights[name].at[index + offset] if offset else layer_weights[name].at[index]

        def prefetch_norms(index):
            destinations = (
                attention_residual_vmem,
                mlp_residual_vmem,
                attention_norm_vmem,
                ffn_norm_vmem,
            )
            for slot, (name, destination) in enumerate(
                zip(NORMS, destinations, strict=True)
            ):
                tpu.make_async_copy(
                    norm_row(name, index),
                    destination,
                    norm_semaphores.at[slot],
                ).start()

        def storage(name):
            value = pool_weights[name]
            return pool_alias.storage_size(value.shape, value.dtype)

        def weight_stream(name, source, full, *, offset=None):
            """The stream that owns ``name``'s copy, or None when the weight is
            one chunk (plain whole-weight copy)."""
            axis = STREAMED_WEIGHTS[name][0]
            chunks, depth = stream_config.get(name, (1, 1))
            if chunks == 1:
                return None
            overflow = None
            if name == "k_projection" and kda_region_b_slots:
                # From region B's start (_pool_layout): a KDA layer holds nothing there before its MoE prepare.
                overflow = (pool_layout["latent_up"], kda_region_b_slots)
            base = _stream_base(name, depth + (overflow[1] if overflow else 0))
            order = None
            if axis == "rows":
                # Output projections stream in rank-pair feature-row halves,
                # own rows first: per shard, all own halves before the peer's.
                if chunks != 2 * attention_dp:
                    raise ValueError(f"{name} streams as its {2 * attention_dp} pair halves")
                lane = jax.lax.axis_index("tp") % 2
                order = lambda position: (  # noqa: E731
                    (position % attention_dp) * 2 + (lane ^ (position // attention_dp))
                )
            extent = source.shape[1 if axis == "columns" else 0]
            unit = 128 if axis == "columns" else 16
            if axis == "columns" and attention_dp > 1:
                # Chunks never straddle two held shards.
                if chunks % attention_dp:
                    raise ValueError(f"{name}: chunks must be a multiple of the attention DP degree")
                sizes = _chunk_sizes(extent // attention_dp, chunks // attention_dp, unit) * attention_dp
            else:
                sizes = _chunk_sizes(extent, chunks, unit)
            if name == "k_projection" and kda_gate_last:
                order = _gate_last_order(chunks // attention_dp, sizes[0])
            stream = ChunkedWeightStream(
                source, full, stream_semaphores, axis=axis, sizes=sizes,
                depth=depth, base=base, order=order,
                pool=None if offset is None else projection_expert_pool_vmem, offset=offset,
                overflow=overflow,
            )
            stream.shards = attention_dp
            return stream

        @_scoped("t9_dp_project")
        def project_attention_dp(weight_view, stream, after_first_rows=None, after_weights=None):
            """Attention DP: project every shard's gated features into this
            rank's owned rows (the token-scatter attention output).
            ``after_first_rows``: ATTENTION_OUTPUT_TAIL_PARTS' (_reduce_attention_output_in_parts)."""
            assert (after_first_rows is not None) == bool(output_tail_parts)
            owned = _bf16_rows_view(
                communication_workspace.attention_output_vmem,
                dp_held_rows,
                hidden_size,
            )
            # scratch-tree experiment: the pair lanes live in this scope only (none without the pair half swap)
            pair_scoped = _vmem_profile() and not output_by_core
            pl.run_scoped(
                lambda comm, pair=None: _project_attention_dp(
                    dp_attended_vmem,
                    weight_view,
                    owned,
                    comm,
                    communication_workspace.shared_local_reduction_vmem,
                    communication_workspace.shared_host_reduction_vmem,
                    communication_workspace.attention_features_vmem,
                    communication_workspace.send_semaphores,
                    communication_workspace.receive_semaphores,
                    communication_workspace.reduction_phase,
                    _dot,
                    weight_stream=stream,
                    staging=communication_workspace.projection_staging_vmem,
                    owners=sp_owners,
                    one_hop_rows=ATTENTION_OUTPUT_ONE_HOP_ROWS if index_keys else (),
                    bf16_host_rows=ATTENTION_OUTPUT_BF16_HOST_ROWS if index_keys else (),
                    pair_lanes=pair if pair_scoped else communication_workspace.pair_lanes_vmem,
                    single_owner=single_owner or output_by_core or own_attention_rows,
                    chunk_semaphores=communication_workspace.output_chunk_semaphores,
                    column_parts=output_column_parts,
                    column_chunks=output_by_core and output_row_chunks > 1,
                    column_part_count=output_part_count,
                    part_semaphores=communication_workspace.output_part_semaphores,
                    defer_send_waits=dp2_shape in ATTENTION_OUTPUT_DEFERRED_SEND_SHAPES and (
                        output_column_parts or output_by_core and output_row_chunks > 1),
                    tail_parts=output_tail_parts,
                    after_first_rows=after_first_rows,
                    peer_by_part=dp2_shape in ATTENTION_OUTPUT_PEER_BY_PART_SHAPES and (
                        output_column_parts or output_by_core and output_row_chunks > 1),
                    own_split=own_attention_split,
                    after_weights=after_weights,
                    row_parts=attention_output_parts,
                ),
                tpu.VMEM((group_rows, 8192), jnp.float32),
                *((tpu.VMEM((2, _pair_lane_rows(batch_size), 128), jnp.float32),) if pair_scoped else ()),
            )

        def query_down_weight_stream(state_index, base=0):
            """MLA's q-down projection (at the attention weights' ``base``) as a
            column stream, if configured."""
            return weight_stream(
                "m_qa", layer_weights["m_qa"].at[state_index], attention_views(base)[1][0],
                offset=base if POOLED_WEIGHTS else None,
            )

        def kda_streams(state_index, base=0):
            kda_views = attention_views(base)[0]
            source = layer_weights["k_projection"].at[state_index]
            if kda_shard_swap:
                # One copy of this rank's own group's held shard.
                width = source.shape[1] // attention_dp
                group = jax.lax.axis_index("tp") // (32 // attention_dp)
                input_stream = ChunkedWeightStream(
                    source.at[:, pl.ds(pl.multiple_of(group * width, 128), width)], kda_views[1],
                    stream_semaphores, axis="columns", sizes=(width,), depth=1,
                )
            else:
                input_stream = weight_stream(
                    "k_projection", source, kda_views[1], offset=base + storage("k_gate"),
                )
            output_offset = kda_output_offset if kda_output_overlay else storage("k_projection") + storage("k_fb")
            streams = {
                "input": input_stream,
                "output": weight_stream(
                    "k_o", layer_weights["k_o"].at[state_index], kda_views[3],
                    offset=base + storage("k_gate") + output_offset,
                ),
            }
            if kda_output_overlay:
                assert input_stream is not None
                input_stream.successor = streams["output"]
            return {key: stream for key, stream in streams.items() if stream is not None}

        def start_kda_region_b(index, base):
            """Issue KDA layer ``index``'s input-ring positions in pool region B (its other slots load with the
            layer's attention prefetch)."""
            if kda_region_b_slots:
                guard = communication_workspace.reduction_phase[0] >= 0
                pl.when(guard)(kda_streams(index - index // 4, base)["input"].start_overflow)

        def prefetch_attention(index, base=0):
            kda_projection_vmem, mla_projection_vmem = attention_views(base)

            def prefetch_kda():
                state_index = index - index // 4
                # Semaphore slots follow execution dependency order; the VMEM
                # tuple follows schema order, so permute both together.
                projection_indices = (0, 2, 1, 3)
                streams = kda_streams(state_index, base)
                streamed = {
                    name: streams[key]
                    for key, name in (("input", "k_projection"), ("output", "k_o"))
                    if key in streams
                }
                for slot, projection_index in enumerate(projection_indices):
                    if KDA[projection_index] == "k_o" and kda_output_overlay:
                        continue  # the input stream starts it (ChunkedWeightStream.successor)
                    if KDA[projection_index] in streamed:
                        streamed[KDA[projection_index]].start()
                        continue
                    tpu.make_async_copy(
                        layer_weights[KDA[projection_index]].at[state_index],
                        kda_projection_vmem[projection_index],
                        pool_semaphores.at[slot],
                    ).start()

            def prefetch_mla():
                state_index = index // 4
                query_down_stream = query_down_weight_stream(state_index, base)
                for slot, (name, destination) in enumerate(
                    zip(MLA[:2], mla_projection_vmem, strict=True)
                ):
                    if name == "m_qa" and query_down_stream is not None:
                        query_down_stream.start()
                        continue
                    tpu.make_async_copy(
                        layer_weight(name, state_index),
                        destination,
                        pool_semaphores.at[slot],
                    ).start()

            jax.lax.cond(
                (index % 4 == 3) | (index == 92),
                prefetch_mla,
                prefetch_kda,
            )

        def prefetch_auxiliary(index):
            @pl.when((index % 4 != 3) & (index != 92))
            def prefetch_kda_auxiliary():
                state_index = index - index // 4
                sources = tuple(
                    kda_auxiliary_source(name, state_index) for name in KDA[4:]
                )
                destinations = list(auxiliary_vmem[: len(sources)])
                if persist_kda_state:
                    sources += (
                        kda_state_source(convolution_ref, state_index),
                        kda_state_source(recurrent_ref, state_index),
                    )
                    destinations += [
                        kda_state_destination(auxiliary_vmem[4]),
                        kda_state_destination(auxiliary_vmem[5]),
                    ]
                for slot, (source, destination) in enumerate(
                    zip(sources, destinations, strict=True)
                ):
                    tpu.make_async_copy(
                        source,
                        destination,
                        auxiliary_semaphores.at[slot],
                    ).start()

        def prefetch_metadata(index, *, mixture_metadata=True):
            buffer_slot = index % 2

            @pl.when((index % 4 == 3) | (index == 92))
            def prefetch_mla_norms():
                for slot, name in enumerate(("m_qnorm", "m_knorm")):
                    tpu.make_async_copy(
                        mla_norm_row(name, index // 4),
                        metadata_vmem[slot].at[buffer_slot],
                        metadata_semaphores.at[buffer_slot, slot],
                    ).start()

            if not mixture_metadata:
                return  # layer 0 has no mixture of experts (dense MLP instead)
            for slot, name in enumerate(("router_bias", "latent_norm"), 2):
                tpu.make_async_copy(
                    layer_weights[name].at[index - 1],
                    metadata_vmem[slot].at[buffer_slot],
                    metadata_semaphores.at[buffer_slot, slot],
                ).start()

        def prefetch_router(index, *, initialize_padding=False):
            if pool_managed:
                return  # queued in the arena
            _router_copy(
                layer_weights["router"].at[index - 1],
                router_vmem,
                router_semaphores,
                False,
                initialize_padding=initialize_padding,
            )

        # The lane-1 projection uses 384 of its 512 MXU columns. This persistent
        # tail is never written elsewhere, so initialize it once rather than on
        # every layer prefetch.
        if include_layer_zero:
            # Layer 0 has no router; layer 1's is prefetched after the dense
            # MLP.
            if not pool_managed:
                @pl.when(jax.lax.axis_index("tp") % 2 == 1)
                def initialize_router_padding():
                    router_vmem[0, :, 384:] = jnp.zeros(
                        (router_vmem.shape[1], 128), jnp.bfloat16
                    )
        else:
            prefetch_router(jnp.int32(1), initialize_padding=True)
        def first_copies():
            prefetch_norms(jnp.int32(first_layer))
            if pool is not None:
                request_attention(jnp.int32(first_layer))
            else:
                prefetch_attention(jnp.int32(first_layer))
            prefetch_auxiliary(jnp.int32(first_layer))
            prefetch_metadata(jnp.int32(first_layer), mixture_metadata=not include_layer_zero)

        def exchange_embedding(staged, slots, piece, inbox, semaphores):
            """Each row's owner scatters its column pieces, and each piece's rank sends it to the others, while the
            first weights load."""
            copy = tpu.make_async_copy(embedding_ref, staged, semaphores.at[0])
            copy.start()
            copy.wait()
            rank = jax.lax.axis_index("tp")
            width = slots.shape[2]
            pieces = inbox.shape[0]
            owners = [state_row_ref[1 + row] for row in range(batch_size)]
            owner = functools.reduce(jnp.logical_or, [row_owner == rank for row_owner in owners])

            def scatter_copy(index):
                return tpu.make_async_remote_copy(
                    staged.at[:, pl.ds(index * width, width)], slots.at[rank], semaphores.at[1], semaphores.at[2],
                    device_id=(index,), device_id_type=pl.DeviceIdType.MESH)

            def gather_copy(offset):
                return tpu.make_async_remote_copy(
                    piece, inbox.at[rank], semaphores.at[3], semaphores.at[4],
                    device_id=(rank ^ offset,), device_id_type=pl.DeviceIdType.MESH)

            @pl.when(owner)
            def scatter():
                for index in range(pieces):
                    @pl.when(index != rank)
                    def send(index=index):
                        scatter_copy(index).start()

                    @pl.when(index == rank)
                    def keep(index=index):
                        slots[index] = staged[:, index * width : (index + 1) * width]

            first_copies()
            holder = rank < pieces

            for row in range(batch_size):
                new = functools.reduce(
                    jnp.logical_and, [owners[row] != rank, *(owners[row] != owners[earlier] for earlier in range(row))])

                @pl.when(holder & new)
                def receive_piece():
                    scatter_copy(0).wait_recv()

            @pl.when(holder)
            def assemble_and_send():
                for row in range(batch_size):
                    piece[pl.ds(row, 1)] = slots[owners[row], pl.ds(row, 1)]
                inbox[rank] = piece[...]

                def start(index, carry):
                    gather_copy(31 - index).start()
                    return carry

                jax.lax.fori_loop(0, 31, start, 0)

            @pl.when(owner)
            def scattered():
                for index in range(pieces):
                    @pl.when(index != rank)
                    def done(index=index):
                        scatter_copy(index).wait_send()

            def receive(index, carry):
                gather_copy(1).wait_recv()
                return carry

            jax.lax.fori_loop(0, jnp.where(holder, pieces - 1, pieces), receive, 0)

            @pl.when(holder)
            def gathered():
                def finish(index, carry):
                    gather_copy(31 - index).wait_send()
                    return carry

                jax.lax.fori_loop(0, 31, finish, 0)

            half = pieces * width
            for index in range(pieces):
                words = inbox[index]
                columns = pl.ds(index * width, width)
                prefix_vmem[:, columns] = jax.lax.bitcast_convert_type(words << 16, jnp.float32).astype(jnp.bfloat16)
                prefix_vmem[:, pl.ds(half + index * width, width)] = jax.lax.bitcast_convert_type(
                    words & jnp.uint32(0xFFFF0000), jnp.float32).astype(jnp.bfloat16)
            initialize_blocks(prefix_vmem)

        if embedding_send:
            pl.run_scoped(exchange_embedding, tpu.VMEM(embedding_ref.shape, jnp.uint32),
                          tpu.VMEM((32, batch_size, 128), jnp.uint32), tpu.VMEM((batch_size, 128), jnp.uint32),
                          tpu.VMEM((embedding_ref.shape[1] // 128, batch_size, 128), jnp.uint32),
                          tpu.SemaphoreType.DMA((5,)))
        else:
            first_copies()
        if pool is not None and not include_layer_zero:
            request_router(jnp.int32(1))

        def moe_prepare_weights(layer_index):
            """Layer ``layer_index``'s MoE prepare weights (latent-down, unless one sequence started it with the
            layer, and the shared expert's), to start once its attention is done and region B is free (at
            ATTENTION_RELEASE_IN_PROJECTION_SHAPES by the output projection, after its last dot): moe() waits
            for the latent-down a few bundles into the layer's MoE, so its copy would otherwise be exposed. Returns
            the shared gate/up stream (None: a whole copy), moe()'s ``prepare_started`` and the function that
            starts the copies."""
            shared_gate_up_stream = weight_stream(
                "shared_gu", layer_weights["shared_gu"].at[layer_index - 1], pool_view("shared_gu"),
                offset=pool_layout["shared_gu"],
            )

            def start():
                for slot, name in enumerate(MOE_PREPARE_WEIGHTS):
                    if name == "latent_down" and one_sequence or name == "shared_gu" and shared_gate_up_stream is not None:
                        continue
                    tpu.make_async_copy(layer_weights[name].at[layer_index - 1], pool_view(name),
                                        norm_semaphores.at[4 + slot]).start()
                if shared_gate_up_stream is not None:
                    shared_gate_up_stream.start()

            return shared_gate_up_stream, (norm_semaphores.at[4], norm_semaphores.at[pl.ds(5, 2)]), start

        # Layer 0 (dense MLP) is peeled out of the loop as straight-line code
        # so the loop body stays the routed-expert body without a conditional
        # around the mixture (a control-flow region there costs the scheduler
        # the overlap of the mixture's start and tail with attention work).
        def layer(layer_index, *, dense_layer=False, attention_kind=None):
            def start_latent_down_early():
                if one_sequence:
                    tpu.make_async_copy(layer_weights["latent_down"].at[layer_index - 1], pool_view("latent_down"),
                                        norm_semaphores.at[4]).start()

            # A KDA layer leaves this weight's pool region free from its start, an MLA layer from its attention's end.
            if attention_kind == "kda":
                start_latent_down_early()
            # This layer's attention projections: placed by the arena manager
            # when its copy was issued, else at the start of the pool.
            attention_base = pool.offset("attention") if pool is not None else 0
            kda_projection_vmem, mla_projection_vmem = attention_views(attention_base)
            # A mixture whose snapshot tiles stream from HBM starts the region-B ring after the tiles (q1's after_load).
            start_region_b = functools.partial(start_kda_region_b, layer_index, attention_base)
            region_b_after_tiles = hbm_mixed_by_core or dp2_request_shape in KDA_REGION_B_AFTER_TILES_SHAPES
            if kda_region_b_in_tail:
                issue_region_b = start_region_b

                def start_region_b():
                    # Layers 0 and 1 have no MoE before them; the others: the previous layer's next_kda_region_b.
                    pl.when(layer_index <= 1)(issue_region_b)

            if attention_kind == "kda" and not region_b_after_tiles:
                start_region_b()

            def next_kda_region_b():
                """KDA_REGION_B_IN_TAIL_SHAPES: the next layer's region-B input-ring positions, if it is a KDA layer
                (overflow slots only: the attention base is unused)."""
                index = layer_index + 1
                pl.when((index < layers) & (index % 4 != 3) & (index != 92))(lambda: start_kda_region_b(index, 0))

            def capture_aux_hidden(source=None, gather_owned_rows=False):
                source = prefix_vmem if source is None else source
                if gather_owned_rows and attention_dp_ownership:
                    # DP ranks hold only their own prefix rows.
                    source = normalized_vmem
                # Layer id L names the residual stream entering layer L,
                # which is the prefix after layer L - 1 completes (or, with
                # aux_capture="attention", after its attention).
                captures = [(slot, aux_layer - 1) for slot, aux_layer in enumerate(aux_hidden_layers)]
                one_body = (index_keys and attention_dp == 2
                            and (compile_size, sequence_rows) in _config().aux_capture_one_body_shapes)
                if one_body and attention_kind is not None:
                    # A layer copy of one attention kind captures only after layers of that kind.
                    captures = [(slot, index) for slot, index in captures
                                if (index % 4 == 3 or index == 92) == (attention_kind == "mla")]
                if one_body and len(captures) > 1:
                    hits = [(slot, layer_index == index) for slot, index in captures]
                    slot = functools.reduce(lambda value, hit: jnp.where(hit[1], hit[0], value), hits, jnp.int32(0))
                    captures = [(slot, functools.reduce(jnp.logical_or, [hit for _, hit in hits]))]
                for aux_slot, index in captures:
                    # The rows go to HBM so the capture costs no VMEM.
                    @pl.when(layer_index == index if isinstance(index, int) else index)
                    def capture(aux_slot=aux_slot):
                        if gather_owned_rows:
                            # Sequence-parallel layers keep only this pair's
                            # prefix rows; complete them for the capture.
                            if attention_dp_ownership:
                                gather_dp_rows(normalized_vmem)
                            else:
                                _gather_local_pair_rows(
                                    owned_rows_vmem,
                                    prefix_vmem,
                                    communication_workspace.send_semaphores,
                                    communication_workspace.receive_semaphores,
                                    communication_workspace.shared_local_reduction_vmem,
                                    owners=sp_owners,
                                )
                        aux_copy = tpu.make_async_copy(
                            source, aux_output_ref.at[aux_slot], aux_semaphore.at[0]
                        )
                        aux_copy.start()
                        aux_copy.wait()

            def aux_rows_copies(lane=None):
                """aux_direct_capture: aux_copies of the rows the previous layer finished (a capture's, when this layer
                is an aux layer)."""
                hits = [(slot, layer_index == aux_layer) for slot, aux_layer in enumerate(aux_hidden_layers)]
                slot = functools.reduce(lambda value, hit: jnp.where(hit[1], hit[0], value), hits, jnp.int32(0))
                copies = aux_copies(aux_output_ref.at[slot], lane)
                return functools.reduce(jnp.logical_or, [hit for _, hit in hits]), copies

            norm_copies = [
                tpu.make_async_copy(
                    norm_row(name, layer_index),
                    destination,
                    norm_semaphores.at[index],
                )
                for index, (name, destination) in enumerate((
                    ("attn_res", attention_residual_vmem),
                    ("mlp_res", mlp_residual_vmem),
                    ("attn_norm", attention_norm_vmem),
                    ("ffn_norm", ffn_norm_vmem),
                ))
            ]
            norm_copies[0].wait()
            norm_copies[2].wait()

            first_output_rows = None
            if output_tail_parts:
                @_scoped("q9b_post_rows")
                def first_output_rows():
                    """ATTENTION_OUTPUT_TAIL_PARTS: q9's work on the first 16 held rows, from inside the attention
                    output's reduction (_reduce_attention_output_in_parts' after_first_rows)."""
                    norm_copies[3].wait()
                    mix_dp_rows(
                        mlp_residual_vmem, layer_index // 12 + 1,
                        layer_index=layer_index, attention_output=True,
                        after_rows=send_tiles_when_mixed(ffn_norm_vmem, moe_tile_copies),
                        scores_ready=bool(block_score_tiles), starts=range(0, 16, 8),
                    )

            def next_attn_res_copy():
                return tpu.make_async_copy(norm_row("attn_res", layer_index + 1), next_attn_res_vmem,
                                           next_attn_res_semaphore.at[0])

            layer_scope = [_phase_start("q1_pre_mix")]
            if attention_dp_ownership:
                send_q2_piece = finish_q2_rows = store_q2_pieces = q1_after_rows = None
                if halves_in_place:
                    send_q2_half, finish_q2_rows = _pair_halves_in_place(
                        group_input_vmem,
                        communication_workspace.send_semaphores,
                        communication_workspace.receive_semaphores,
                        communication_workspace.pair_semaphores,
                        communication_workspace.pair_ready,
                    )
                    q1_after_rows = send_half_when_mixed(attention_norm_vmem, send_q2_half)
                elif rows_as_ready:
                    send_q2_piece, finish_q2_rows, store_q2_pieces = _local_pair_row_pieces(
                        dp_held_rows, hidden_size,
                        communication_workspace.shared_local_reduction_vmem,
                        communication_workspace.send_semaphores,
                        communication_workspace.receive_semaphores,
                        rows_as_ready_pieces,
                        pair_semaphores=communication_workspace.pair_semaphores if pair_split_pieces else None,
                        pair_ready=communication_workspace.pair_ready if pieces_by_core else None,
                        split_piece=pair_split_row // 2,
                    )
                    q1_after_rows = send_rows_when_ready(attention_norm_vmem, send_q2_piece, store_q2_pieces)
                elif tiles_as_mixed:
                    q1_after_rows = send_tiles_when_mixed(attention_norm_vmem, attention_tile_copies)
                mix_dp_rows(
                    attention_residual_vmem, (layer_index - 1) // 12 + 1,
                    layer_index=layer_index, start_block=True,
                    after_rows=q1_after_rows,
                    by_core=rows_mixed_by_core or hbm_mixed_by_core,
                    after_load=start_region_b if attention_kind == "kda" and region_b_after_tiles else None,
                    scores_ready=next_mixture_scores and not dense_layer,
                )
            elif sequence_parallel_pre_attention:
                rank = jax.lax.axis_index("tp")
                pair = (rank % 8) // (8 // sp_owners)
                send_q2_owned = finish_q2_owned = None
                if rows_as_ready_dcp32:
                    send_q2_owned, finish_q2_owned = owned_row_pieces()
                if owner_selected:
                    def selected_prefix_row(local_row):
                        value = prefix_vmem[pl.ds((sp_owners - 1) * owned_rows + local_row, 1)]
                        for other in range(sp_owners - 2, -1, -1):
                            value = jnp.where(pair == other, prefix_vmem[pl.ds(other * owned_rows + local_row, 1)], value)
                        return value

                    def selected_block_rows(local_row):
                        return blocks_vmem.at[pair * (owned_rows // 2) + local_row // 2, pl.ds((local_row % 2) * 8, 8)]

                    def mix_selected_row(local_row):
                        return _residual_mixture_row(
                            selected_block_rows(local_row)[...],
                            selected_prefix_row(local_row),
                            attention_residual_vmem,
                            (layer_index - 1) // 12 + 1,
                            epsilon=eps,
                            relaxed_reduction_order=(residual_reduction_order == "relaxed"),
                        )

                    store_mixed_rows(
                        mix_selected_row, owned_rows_vmem,
                        after_row=send_owned_rows_when_ready(attention_norm_vmem, send_q2_owned)
                        if rows_as_ready_dcp32 else None,
                    )

                    @pl.when(layer_index % 12 == 0)
                    def start_selected_residual_block_major():
                        for local_row in range(owned_rows):
                            half = selected_block_rows(local_row)
                            block_mask = jax.lax.broadcasted_iota(jnp.int32, half.shape, 0) == layer_index // 12
                            half[...] = jnp.where(block_mask, selected_prefix_row(local_row), half[...])
                for owner_pair in () if owner_selected else owner_indices(pair):
                    @owner_when(pair, owner_pair)
                    def prepare_owned_attention_rows():
                        row_offset = owner_pair * owned_rows
                        row_slice = pl.ds(owner_start(row_offset), owned_rows)

                        def mix_row(local_row):
                            global_row = row_offset + local_row
                            return _residual_mixture_row(
                                block_rows(owner_block_row(global_row, local_row)),
                                owner_prefix_row(global_row, row_slice, local_row),
                                attention_residual_vmem,
                                (layer_index - 1) // 12 + 1,
                                epsilon=eps,
                                relaxed_reduction_order=(
                                    residual_reduction_order == "relaxed"
                                ),
                            )

                        store_mixed_rows(
                            mix_row, owned_rows_vmem,
                            after_row=send_owned_rows_when_ready(attention_norm_vmem, send_q2_owned)
                            if rows_as_ready_dcp32 else None,
                        )

                        @pl.when((layer_index % 12 == 0) if blocks_block_major else False)
                        def start_owned_residual_block_major():
                            for local_row in range(owned_rows):
                                global_row = row_offset + local_row
                                row = owner_block_row(global_row, local_row) % block_rows_held
                                half = blocks_vmem.at[row // 2, pl.ds((row % 2) * 8, 8)]
                                block_mask = (
                                    jax.lax.broadcasted_iota(jnp.int32, half.shape, 0)
                                    == layer_index // 12
                                )
                                half[...] = jnp.where(
                                    block_mask, owner_prefix_row(global_row, row_slice, local_row), half[...]
                                )

                        @pl.when(False if blocks_block_major else (layer_index % 12 == 0))
                        def start_owned_residual_block():
                            block_mask = (
                                jax.lax.broadcasted_iota(
                                    jnp.int32,
                                    blocks_vmem[row_slice].shape,
                                    1,
                                )
                                == layer_index // 12
                            )
                            blocks_vmem[row_slice] = jnp.where(
                                block_mask,
                                prefix_vmem[row_slice][
                                    :, None, :
                                ].astype(jnp.float32),
                                blocks_vmem[row_slice],
                            )
            else:
                residual(
                    normalized_vmem,
                    attention_residual_vmem,
                    (layer_index - 1) // 12 + 1,
                )

                @pl.when(layer_index % 12 == 0)
                def start_residual_block():
                    block_mask = (
                        jax.lax.broadcasted_iota(
                            jnp.int32, blocks_vmem.shape, 1
                        )
                        == layer_index // 12
                    )
                    blocks_vmem[...] = jnp.where(
                        block_mask,
                        prefix_vmem[...][:, None, :].astype(jnp.float32),
                        blocks_vmem[...],
                    )

            _phase_end(layer_scope.pop())

            def gather_attention_input():
                """The pre-attention norm and DP row gather (q2)."""
                layer_scope.append(_phase_start("q2_pre_norm_gather"))
                if kda_shard_swap:
                    # Every row is the swapped projection's input; attention reads
                    # the group's.
                    normalize(normalized_vmem, attention_norm_vmem)
                    data_group = jax.lax.axis_index("tp") // (32 // attention_dp)
                    rows = normalized_vmem[...]
                    group_input_vmem[...] = jnp.where(
                        data_group == 0, rows[:group_rows], rows[group_rows:]
                    )
                elif rows_as_ready:
                    if next_mixture_scores:
                        pl.when(layer_index + 1 < layers)(next_attn_res_copy().start)
                    if block_score_tiles:
                        # The post-attention mixture's snapshot scores while this gather's last pieces are in flight.
                        norm_copies[1].wait()
                        for_core_starts(functools.partial(store_block_scores, mlp_residual_vmem, layer_index // 12 + 1))
                    with _phase("t0_dp_group_gather"):
                        finish_q2_rows(group_input_vmem, "q2_gather_wait")
                elif hbm_mixed_by_core:
                    normalize_core_rows(attention_norm_vmem)
                    if next_mixture_scores:
                        pl.when(layer_index + 1 < layers)(next_attn_res_copy().start)
                    score_post_snapshots = None
                    if scores_under_wires:
                        def score_post_snapshots():
                            # Final once this layer's pre-attention mixture has stored its block (store_snapshot_tiles).
                            norm_copies[1].wait()
                            score_snapshot_tiles(mlp_residual_vmem, layer_index // 12 + 1)
                    with _phase("t0_dp_group_gather"):
                        _gather_pair_halves_hbm(
                            dp_owned_vmem, group_input_vmem,
                            communication_workspace.send_semaphores,
                            communication_workspace.receive_semaphores,
                            communication_workspace.attn_gather_hbm,
                            in_flight=score_post_snapshots)
                elif attention_dp_ownership:
                    if not tiles_as_mixed:
                        normalize_dp_rows(attention_norm_vmem, split=sp8_residual)
                    if next_mixture_scores:
                        pl.when(layer_index + 1 < layers)(next_attn_res_copy().start)
                    score_post_snapshots = None
                    if scores_under_wires:
                        def score_post_snapshots():
                            # The post-attention mixture's snapshots are final once this layer's pre-attention mixture
                            # has stored its block. Block by block under a primed KDA state stream, whose chunk buffers
                            # leave no VMEM for every block's FP32 tile at once.
                            norm_copies[1].wait()
                            score_snapshot_tiles(mlp_residual_vmem, layer_index // 12 + 1,
                                                 by_block=attention_kind == "kda" and kda_state_early_prime)
                    with _phase("t0_dp_group_gather"):
                        if sp8_residual and plain_dp2 and not _vmem_profile():
                            _gather_sp8_rows_in_place(
                                sp8_rows_vmem, group_input_vmem,
                                communication_workspace.send_semaphores,
                                communication_workspace.receive_semaphores)
                        elif sp8_residual:
                            _gather_sp8_local_rows(
                                sp8_owned_value(), group_input_vmem,
                                communication_workspace.shared_local_reduction_vmem,
                                communication_workspace.send_semaphores,
                                communication_workspace.receive_semaphores,
                                relay=plain_dp2)
                        else:
                            _gather_local_pair_rows(
                                dp_owned_vmem, group_input_vmem,
                                communication_workspace.send_semaphores,
                                communication_workspace.receive_semaphores,
                                communication_workspace.shared_local_reduction_vmem,
                                packed=True, packed_relay=plain_dp2 and batch_size in (48, 64, 80, 96),
                                hbm_wires=communication_workspace.attn_gather_hbm, single_owner=single_owner,
                                pair_semaphores=communication_workspace.pair_semaphores if pair_split_gather else None,
                                swap_receives=(communication_workspace.moe_gather_swap_receives
                                               if dp2_shape in PRE_ATTENTION_FETCH_AS_LANDED_SHAPES else None),
                                in_flight=score_post_snapshots, rows_sent=tiles_as_mixed)
                elif rows_as_ready_dcp32:
                    finish_q2_owned(normalized_vmem, "q2_gather_wait")
                elif sequence_parallel_pre_attention:
                    normalize(owned_rows_vmem, attention_norm_vmem)
                    _gather_local_pair_rows(
                        owned_rows_vmem,
                        normalized_vmem,
                        communication_workspace.send_semaphores,
                        communication_workspace.receive_semaphores,
                        communication_workspace.shared_local_reduction_vmem,
                        owners=sp_owners,
                        pair_relay=attention_token_scatter and (verify_shape in ((16, 4), (8, 4)) or plain32),
                    )
                else:
                    normalize(normalized_vmem, attention_norm_vmem)

                _phase_end(layer_scope.pop())

            dense_plan = []

            def dense_stream():
                """Layer 0's dense MLP weights as row blocks through ``dense_slabs`` pool slabs: claims the slabs and
                starts the first copies on the first call."""
                if dense_plan:
                    return dense_plan[0]
                gu_ref, down_ref = dense_refs["dense_gu"], dense_refs["dense_down"]
                k_block, down_block = 1024, 384
                gu_width = gu_ref.shape[1]
                gu_blocks = hidden_size // k_block
                down_blocks = down_ref.shape[0] // down_block
                assert gu_ref.shape == (gu_blocks * k_block, gu_width)
                assert down_ref.shape == (down_blocks * down_block, hidden_size)
                assert gu_width == 2 * down_blocks * down_block
                slab_rows = max(
                    pool_alias.storage_size((k_block, gu_width), gu_ref.dtype),
                    pool_alias.storage_size((down_block, hidden_size), down_ref.dtype),
                ) // 128
                slabs = dense_slabs
                assert slabs * slab_rows <= projection_expert_pool_vmem.shape[0]
                total = gu_blocks + down_blocks
                slab_base = 0
                if pool is not None:
                    slab_base = pool.allocate("dense", slabs * slab_rows * 128) // 128
                    pool.acquire("dense")

                def slab(index, shape, dtype):
                    return pool_alias.view(
                        projection_expert_pool_vmem.at[
                            pl.ds(slab_base + index * slab_rows, pool_alias.storage_size(shape, dtype) // 128), :
                        ],
                        shape,
                        dtype,
                    )

                def block_copy(k):
                    s = k % slabs
                    if k < gu_blocks:
                        return tpu.make_async_copy(
                            gu_ref.at[pl.ds(k * k_block, k_block), :],
                            slab(s, (k_block, gu_width), gu_ref.dtype),
                            dense_semaphores.at[s],
                        )
                    r = k - gu_blocks
                    return tpu.make_async_copy(
                        down_ref.at[pl.ds(r * down_block, down_block), :],
                        slab(s, (down_block, hidden_size), down_ref.dtype),
                        dense_semaphores.at[s],
                    )

                for k in range(min(slabs, total)):
                    block_copy(k).start()
                dense_plan.append(SimpleNamespace(
                    gu_ref=gu_ref, down_ref=down_ref, k_block=k_block, down_block=down_block, gu_width=gu_width,
                    gu_blocks=gu_blocks, slabs=slabs, total=total, slab=slab, block_copy=block_copy))
                return dense_plan[0]

            attention_released = []
            # This layer's KDA state stream when gather_and_attend primed it (kda_state_early_prime).
            primed_kda_state = []

            def release_attention_for_dense():
                """One sequence of eight: the attention weights are consumed, so the dense slabs start loading."""
                assert not attention_released and pool is not None
                pool.release("attention")
                attention_released.append(True)
                dense_stream()

            output_weights_hook = (
                release_attention_for_dense if dense_layer and one_sequence and pool is not None else None
            )
            post_tiles_first = hbm_mixed_by_core or dp2_request_shape in POST_TILES_FIRST_SHAPES
            # ATTENTION_RELEASE_IN_PROJECTION_SHAPES: this layer's MoE prepare copies, started by the output projection.
            early_moe_prepare = None
            if (dp2_shape in ATTENTION_RELEASE_IN_PROJECTION_SHAPES and attention_kind is not None and pool is not None
                    and POOLED_WEIGHTS and not dense_layer and not post_tiles_first
                    and "moe" not in DEBUG_SKIP and "project" not in DEBUG_SKIP):
                early_moe_prepare = moe_prepare_weights(layer_index)

            def release_attention_in_projection():
                """The output projection's weights are read: the router's and the MoE prepare copies start."""
                assert not attention_released
                pool.release("attention")
                attention_released.append(True)
                *_, start_moe_prepare_copies = early_moe_prepare
                start_moe_prepare_copies()

            projection_weights_hook = None if early_moe_prepare is None else release_attention_in_projection

            def run_delta_attention():
                if attention_kind != "kda":
                    start_region_b()
                state_index = layer_index - layer_index // 4
                auxiliary_sources = tuple(
                    kda_auxiliary_source(name, state_index) for name in KDA[4:]
                )
                pending = tuple(
                    tpu.make_async_copy(
                        source,
                        destination,
                        auxiliary_semaphores.at[index],
                    )
                    for index, (source, destination) in enumerate(
                        zip(auxiliary_sources, auxiliary_vmem[:4], strict=True)
                    )
                )
                for copy in pending:
                    copy.wait()

                def execute(
                    history_vmem, state_vmem, state_semaphores, state_reads=()
                ):
                    state_writes = (
                        tpu.make_async_copy(
                            history_vmem,
                            convolution_output_ref.at[:, state_index],
                            state_semaphores.at[0],
                        ),
                        tpu.make_async_copy(
                            state_vmem,
                            recurrent_output_ref.at[:, state_index],
                            state_semaphores.at[1],
                        ),
                    )

                    def wait_for_state():
                        for copy in state_reads:
                            copy.wait()

                    def start_state_writes():
                        for copy in state_writes:
                            copy.start()

                    if attention_dp > 1:
                        streams = kda_streams(state_index, attention_base)
                        swapped = swap_kda_projections(streams["input"]) if kda_shard_swap else None
                        for order in range(attention_dp):
                            shard = order
                            if kda_shard_swap:
                                # The swap runs this rank's own shard first.
                                own_shard = jax.lax.axis_index("tp") // (32 // attention_dp)
                                shard = (own_shard + order) % attention_dp
                            rows = pl.ds(shard * group_rows, group_rows)
                            kda(
                                group_input_vmem,
                                group_input_vmem,
                                history_vmem.at[rows],
                                state_vmem.at[rows],
                                weights=KimiDeltaAttentionWeights(
                                    layer_weights["k_gate"].at[state_index],
                                    kda_projection_vmem[0],
                                    layer_weights["k_projection"].at[state_index],
                                    kda_projection_vmem[1],
                                    layer_weights["k_fb"].at[state_index],
                                    kda_projection_vmem[2],
                                    layer_weights["k_o"].at[state_index],
                                    kda_projection_vmem[3],
                                    # Per-shard filter, decay and time-step bias; shared norm.
                                    *(auxiliary_vmem[index].at[shard] for index in range(3)),
                                    auxiliary_vmem[3],
                                    pool_semaphores,
                                ),
                                convolution_history_ref=history_vmem.at[rows],
                                recurrent_state_ref=state_vmem.at[rows],
                                communication_workspace=communication_workspace,
                                epsilon=eps,
                                synchronize_devices=False,
                                weights_are_prefetched=True,
                                wait_for_state=(
                                    wait_for_state
                                    if overlap_kda_state_reads and order == 0
                                    else None
                                ),
                                on_state_updated=(
                                    start_state_writes
                                    if overlap_kda_state_writes and order == attention_dp - 1
                                    else None
                                ),
                                sequence_rows=sequence_rows,
                                recurrence_by_head=one_sequence,
                                after_output_weights=output_weights_hook,
                                streams=streams,
                                shard_index=shard,
                                attended_out=dp_attended_vmem.at[shard],
                                gate_features_vmem=dp_compressed_vmem,
                                stage_projections=True,
                                rolled_chunk_rows=KDA_ROLLED_CHUNK_ROWS if index_keys else (),
                                projected_rows=None if swapped is None else swapped(order),
                                first_call=order == 0,
                            )
                        project_attention_dp(kda_projection_vmem[3], streams.get("output"),
                            first_output_rows, projection_weights_hook)
                    else:
                        kda(
                            normalized_vmem,
                            attention_vmem,
                            history_vmem,
                            state_vmem,
                            weights=KimiDeltaAttentionWeights(
                                layer_weights["k_gate"].at[state_index],
                                kda_projection_vmem[0],
                                layer_weights["k_projection"].at[state_index],
                                kda_projection_vmem[1],
                                layer_weights["k_fb"].at[state_index],
                                kda_projection_vmem[2],
                                layer_weights["k_o"].at[state_index],
                                kda_projection_vmem[3],
                                *kda_auxiliary_weights(state_index),
                                pool_semaphores,
                            ),
                            convolution_history_ref=history_vmem,
                            recurrent_state_ref=state_vmem,
                            communication_workspace=communication_workspace,
                            epsilon=eps,
                            synchronize_devices=False,
                            weights_are_prefetched=True,
                            token_scatter_output=attention_token_scatter,
                            host_scatter=attention_token_scatter and (verify_shape in ((16, 4), (8, 4)) or plain32),
                            bf16_host=attention_token_scatter and verify_shape in ((4, 4), (2, 8)),
                            sequence_rows=sequence_rows,
                            recurrence_by_head=one_sequence,
                            after_output_weights=output_weights_hook,
                            wait_for_state=(
                                wait_for_state if overlap_kda_state_reads else None
                            ),
                            on_state_updated=(
                                start_state_writes if overlap_kda_state_writes else None
                            ),
                            streams=kda_streams(state_index, attention_base),
                        )
                    if not overlap_kda_state_writes:
                        start_state_writes()
                    if not persist_kda_state:
                        for copy in state_writes:
                            copy.wait()

                if persist_kda_state:
                    state_sources = (
                        kda_state_source(convolution_ref, state_index),
                        kda_state_source(recurrent_ref, state_index),
                    )
                    state_pending = tuple(
                        tpu.make_async_copy(
                            source,
                            destination,
                            auxiliary_semaphores.at[index + 4],
                        )
                        for index, (source, destination) in enumerate(
                            zip(
                                state_sources,
                                (
                                    kda_state_destination(convolution_history_vmem),
                                    kda_state_destination(recurrent_state_vmem),
                                ),
                                strict=True,
                            )
                        )
                    )
                    for copy in state_pending:
                        copy.wait()
                    execute(
                        convolution_history_vmem,
                        recurrent_state_vmem,
                        auxiliary_semaphores,
                    )
                elif stream_kda_state:
                    def execute_streamed_dp(shared_state_stream, ahead_projection=None):
                        streams = kda_streams(state_index, attention_base)
                        chunks_per_shard = group_rows // kda_row_chunk
                        input_stream = streams.get("input")
                        # DP4 runs its 24- and 32-row groups through one traced-shard
                        # body: four unrolled copies stall on instruction overlays.
                        rolled_shards = (
                            ((attention_dp == 4 and group_rows in (24, 32))
                             or (index_keys and attention_dp == 2 and sequence_rows > 1
                                 and group_rows in KDA_ROLLED_SHARD_ROWS))
                            and input_stream is not None and input_stream.slots is not None
                            and slot_reads
                            and "kda" not in DEBUG_SKIP
                        )
                        if shared_state_stream.deferred_writes is not None and not rolled_shards:
                            raise ValueError("KDA_DEFERRED_STATE_WRITES needs the rolled held-shard body")
                        per_shard = chunk_columns = 0
                        # Rolled shards stage the next shard's projection in their own projection scratch.
                        projection_ahead = dp2_shape in _config().kda_projection_ahead_shapes
                        fused_ahead = rolled_shards and projection_ahead and dp2_shape in KDA_FUSED_AHEAD_SHAPES
                        fused_gate = (rolled_shards and kda_gate_last and not fused_ahead
                                      and dp2_shape in KDA_FUSED_GATE_SHAPES)
                        if input_stream is not None:
                            # The unrolled held shards' projection ahead (plain shapes) uses per_shard too.
                            per_shard = input_stream.chunks // attention_dp
                        if rolled_shards:
                            assert input_stream is not None
                            chunk_columns = input_stream.sizes[0]
                        if kda_gate_last and not (rolled_shards and projection_ahead) and "kda" not in DEBUG_SKIP:
                            raise ValueError("KDA_GATE_LAST_SHAPES needs rolled held shards that project ahead")
                        # A held shard's input-projection positions before its recurrence (the rest are its output
                        # gate's, with KDA_GATE_LAST_SHAPES).
                        leading = per_shard - len(_kda_gate_chunks(chunk_columns)) if kda_gate_last and rolled_shards else per_shard

                        def chunk_index(position):
                            """Stream position ``position``'s chunk within its held shard (``projection``'s index)."""
                            return input_stream._chunk(position) % per_shard

                        def trip_totals(last):
                            """The possible ``trip_positions`` counts of every held shard (``last`` None), the last
                            only (True) or the others (False)."""
                            return {None: {per_shard, per_shard - leading}, True: {per_shard - leading},
                                    False: {per_shard}}[last]

                        def trip_positions(shard, last=None):
                            """The first input-projection position held shard ``shard``'s recurrence trips project
                            and their count: its output gate's, then the next shard's leading positions. With
                            ``last`` (True or False), none unless ``shard`` is (is not) the last held shard."""
                            start = shard * per_shard + leading
                            count = jnp.where(shard + 1 < attention_dp, per_shard, per_shard - leading)
                            if last is not None:
                                count = jnp.where((shard + 1 == attention_dp) == last, count, 0)
                            return start, count

                        def project_ahead(projection, shard, last=None):
                            """``after_recurrence_chunk`` for held shard ``shard``: its ``trip_positions`` into
                            ``projection``, spread over this shard's recurrence chunks, so each consumed chunk refills
                            its ring slot while the recurrence runs."""
                            start, count = trip_positions(shard, last)

                            def project_next(index):
                                guard = communication_workspace.reduction_phase[0] >= 0

                                @pl.when(count > 0)
                                def project_chunks():
                                    @pl.loop(start + index * count // chunks_per_shard,
                                             start + (index + 1) * count // chunks_per_shard)
                                    def project(position):
                                        _traced_dot_position(input_stream, group_input_vmem, position, guard,
                                                             projection.at[chunk_index(position)])

                            return project_next

                        def fused_project_ahead(projection, shard, last=None):
                            """``project_ahead`` as kda's ``fused_chunk_work`` and an ``after_recurrence_chunk``: each
                            of this shard's recurrence chunks runs its share of its ``trip_positions`` dots in its own
                            region, beside the recurrence, then refills the slots they freed."""
                            start, count = trip_positions(shard, last)
                            counts = {0}
                            for total in trip_totals(last):
                                starts = [index * total // chunks_per_shard for index in range(chunks_per_shard + 1)]
                                counts |= {b - a for a, b in zip(starts, starts[1:])}
                            counts = tuple(sorted(counts))

                            def first(index):
                                return start + index * count // chunks_per_shard

                            def trip_count(index):
                                return first(index + 1) - first(index)

                            def position(index, item):
                                return first(index) + item

                            def wait(index, item):
                                _traced_slot_copy(input_stream, position(index, item)).wait()

                            def work(index, item):
                                slot, _ = _traced_slot(input_stream, position(index, item))
                                projection[chunk_index(position(index, item))] = _dot(
                                    group_input_vmem[...], slot[...]).astype(jnp.bfloat16)

                            def refill(index):
                                guard = communication_workspace.reduction_phase[0] >= 0
                                for item in range(max(counts)):
                                    at = position(index, item)

                                    @pl.when(guard & (item < trip_count(index))
                                             & (at + input_stream.depth < input_stream.chunks))
                                    def start(at=at):
                                        _traced_slot_copy(input_stream, at + input_stream.depth).start()

                            return SimpleNamespace(counts=counts, count=trip_count, wait=wait, work=work), refill

                        def run_rolled_shards(projection):
                            """One KDA body for every held shard (traced index): the
                            shared gate features first, then per shard its input
                            projection chunks and the recurrence."""
                            def shard_weights(shard):
                                return KimiDeltaAttentionWeights(
                                    layer_weights["k_gate"].at[state_index],
                                    kda_projection_vmem[0],
                                    layer_weights["k_projection"].at[state_index],
                                    kda_projection_vmem[1],
                                    layer_weights["k_fb"].at[state_index],
                                    kda_projection_vmem[2],
                                    layer_weights["k_o"].at[state_index],
                                    kda_projection_vmem[3],
                                    *(auxiliary_vmem[index].at[shard] for index in range(3)),
                                    auxiliary_vmem[3],
                                    pool_semaphores,
                                )

                            def rolled_ahead(projection, shard):
                                if fused_ahead:
                                    fused, refill = fused_project_ahead(projection, shard)
                                    return {"fused_chunk_work": fused, "after_recurrence_chunk": refill}
                                if fused_gate:
                                    fused, refill = fused_project_ahead(projection, shard, last=True)
                                    unfused = project_ahead(projection, shard, last=False)

                                    def after_chunk(index):
                                        unfused(index)
                                        refill(index)

                                    return {"fused_chunk_work": fused, "after_recurrence_chunk": after_chunk}
                                return {"after_recurrence_chunk": (project_ahead(projection, shard)
                                                                   if projection_ahead else None)}

                            copies = shard_weights(0).make_projection_copies()
                            copies.gate.wait()
                            copies.feature_gate.wait()
                            grouped = projection_ahead and dp2_shape in KDA_LEADING_DOT_GROUPS

                            def project_gate_features():
                                dp_compressed_vmem[:, :128] = _dot(
                                    group_input_vmem[...], kda_projection_vmem[0][...]
                                ).astype(jnp.bfloat16)

                            if not grouped:
                                project_gate_features()
                            guard = communication_workspace.reduction_phase[0] >= 0

                            def project_shard(shard):
                                @pl.loop(shard * per_shard, shard * per_shard + leading)
                                def project(position):
                                    _traced_dot_position(
                                        input_stream, group_input_vmem, position,
                                        guard, projection.at[chunk_index(position)],
                                    )

                            def project_first_shard_grouped():
                                """KDA_LEADING_DOT_GROUPS: ``project_shard(0)`` a ``_leading_groups`` group at a
                                time, the gate features with the first group's dots."""
                                groups = _leading_groups(
                                    leading, input_stream.depth, KDA_LEADING_DOT_GROUPS[dp2_shape]
                                )
                                for index, group in enumerate(groups):
                                    for position in group:
                                        input_stream.wait(position)
                                    if index == 0:
                                        project_gate_features()
                                    for position in group:
                                        projection[chunk_index(position)] = _dot(
                                            group_input_vmem[...], input_stream.view(position)[...]
                                        ).astype(jnp.bfloat16)
                                    for position in group:
                                        input_stream.release(position, guard)

                            if grouped:
                                project_first_shard_grouped()
                            elif projection_ahead:
                                # The previous shard's recurrence projects every later one: shard 0's projection runs
                                # before the loop, which then fits one instruction overlay.
                                project_shard(0)

                            @pl.loop(0, attention_dp)
                            def shard_loop(shard):
                                if shared_state_stream.deferred_writes is not None:
                                    @pl.when(shard > 0)
                                    def start_deferred_writes():
                                        shared_state_stream.start_deferred_writes(shard * chunks_per_shard)

                                if not projection_ahead:
                                    project_shard(shard)
                                rows = pl.ds(pl.multiple_of(shard * group_rows, 8), group_rows)
                                kda(
                                    group_input_vmem,
                                    group_input_vmem,
                                    convolution_output_ref.at[:, state_index].at[rows],
                                    recurrent_output_ref.at[:, state_index].at[rows],
                                    weights=shard_weights(shard),
                                    convolution_history_ref=convolution_ref.at[:, state_index],
                                    recurrent_state_ref=recurrent_ref.at[:, state_index],
                                    communication_workspace=communication_workspace,
                                    epsilon=eps,
                                    synchronize_devices=False,
                                    weights_are_prefetched=True,
                                    sequence_rows=sequence_rows,
                                    recurrence_by_head=one_sequence,
                                    after_output_weights=output_weights_hook,
                                    streams=streams,
                                    shard_index=shard,
                                    attended_out=dp_attended_vmem.at[shard],
                                    gate_features_vmem=dp_compressed_vmem,
                                    stage_projections=True,
                                    rolled_chunk_rows=KDA_ROLLED_CHUNK_ROWS if index_keys else (),
                                    state_stream=KdaStateStreamSlice(
                                        shared_state_stream,
                                        first_chunk=shard * chunks_per_shard,
                                        chunks=chunks_per_shard,
                                    ),
                                    projected_rows=jnp.concatenate(
                                        [projection[c] for c in range(per_shard)], axis=1),
                                    output_gate_rows=(lambda: jnp.concatenate(
                                        [projection[c] for c in _kda_gate_chunks(chunk_columns)], axis=1)
                                    ) if kda_gate_last else None,
                                    first_call=False,
                                    chunk_by_head=dp2_shape in KDA_HEAD_RECURRENCE_SHAPES,
                                    **rolled_ahead(projection, shard),
                                )

                        if (projection_ahead and not rolled_shards and ahead_projection is None
                                and "kda" not in DEBUG_SKIP):
                            raise ValueError("kda_projection_ahead_shapes: unrolled held shards need their scratch")
                        if rolled_shards:
                            pl.run_scoped(
                                run_rolled_shards,
                                tpu.VMEM((per_shard, group_rows, chunk_columns), jnp.bfloat16),
                            )
                        for shard in range(0 if rolled_shards else attention_dp):
                            rows = pl.ds(shard * group_rows, group_rows)
                            history_rows = convolution_ref.at[:, state_index]
                            state_rows = recurrent_ref.at[:, state_index]
                            if not slot_reads:
                                history_rows = history_rows.at[rows]
                                state_rows = state_rows.at[rows]
                            state_stream = KdaStateStreamSlice(
                                shared_state_stream,
                                first_chunk=shard * chunks_per_shard,
                                chunks=chunks_per_shard,
                            )
                            if "kda" in DEBUG_SKIP:
                                for index in range(state_stream.chunks):
                                    state_stream.acquire(index)
                                    state_stream.release(index)
                                state_stream.finish()
                                continue
                            ahead: dict[str, Any] = {}
                            if ahead_projection is not None and shard == 0:
                                ahead = {"after_recurrence_chunk": project_ahead(ahead_projection, shard)}
                            elif ahead_projection is not None:
                                ahead = {"projected_rows": jnp.concatenate(
                                    [ahead_projection[c] for c in range(ahead_projection.shape[0])], axis=1)}
                            kda(
                                group_input_vmem,
                                group_input_vmem,
                                convolution_output_ref.at[:, state_index].at[rows],
                                recurrent_output_ref.at[:, state_index].at[rows],
                                weights=KimiDeltaAttentionWeights(
                                    layer_weights["k_gate"].at[state_index],
                                    kda_projection_vmem[0],
                                    layer_weights["k_projection"].at[state_index],
                                    kda_projection_vmem[1],
                                    layer_weights["k_fb"].at[state_index],
                                    kda_projection_vmem[2],
                                    layer_weights["k_o"].at[state_index],
                                    kda_projection_vmem[3],
                                    *(auxiliary_vmem[index].at[shard] for index in range(3)),
                                    auxiliary_vmem[3],
                                    pool_semaphores,
                                ),
                                convolution_history_ref=history_rows,
                                recurrent_state_ref=state_rows,
                                communication_workspace=communication_workspace,
                                epsilon=eps,
                                synchronize_devices=False,
                                weights_are_prefetched=True,
                                sequence_rows=sequence_rows,
                                recurrence_by_head=one_sequence,
                                after_output_weights=output_weights_hook,
                                streams=streams,
                                shard_index=shard,
                                attended_out=dp_attended_vmem.at[shard],
                                gate_features_vmem=dp_compressed_vmem,
                                stage_projections=True,
                                rolled_chunk_rows=KDA_ROLLED_CHUNK_ROWS if index_keys else (),
                                state_stream=state_stream,
                                chunk_by_head=dp2_shape in KDA_HEAD_RECURRENCE_SHAPES,
                                **ahead,
                            )
                        if "project" not in DEBUG_SKIP and not project_after_state:
                            project_attention_dp(kda_projection_vmem[3], streams.get("output"),
                                first_output_rows, projection_weights_hook)
                        # The final three writes drained under the projection, which reads no state buffer (before
                        # it with project_after_state); they are the only outstanding DMAs: every read was acquired
                        # and earlier writes drained at reuse.
                        if group_rows > 8 and "kda" not in DEBUG_SKIP:
                            shared_state_stream.finish_rolled()
                        else:
                            shared_state_stream.finish()

                    def execute_streamed(history_buffers, state_buffers, read_semaphores, write_semaphores):
                        state_stream = KdaStateStream(
                            convolution_ref.at[:, state_index],
                            recurrent_ref.at[:, state_index],
                            convolution_output_ref.at[:, state_index],
                            recurrent_output_ref.at[:, state_index],
                            history_buffers,
                            state_buffers,
                            read_semaphores,
                            write_semaphores,
                            chunk=kda_row_chunk,
                            chunks=batch_size // kda_row_chunk,
                            slots=slots_ref if slot_reads else None,
                            sequence_rows=sequence_rows,
                            inplace_period=kda_inplace_period,
                        )
                        state_stream.prime()
                        kda(
                            normalized_vmem,
                            attention_vmem,
                            convolution_output_ref.at[:, state_index],
                            recurrent_output_ref.at[:, state_index],
                            weights=KimiDeltaAttentionWeights(
                                layer_weights["k_gate"].at[state_index],
                                kda_projection_vmem[0],
                                layer_weights["k_projection"].at[state_index],
                                kda_projection_vmem[1],
                                layer_weights["k_fb"].at[state_index],
                                kda_projection_vmem[2],
                                layer_weights["k_o"].at[state_index],
                                kda_projection_vmem[3],
                                *kda_auxiliary_weights(state_index),
                                pool_semaphores,
                            ),
                            convolution_history_ref=convolution_ref.at[:, state_index],
                            recurrent_state_ref=recurrent_ref.at[:, state_index],
                            communication_workspace=communication_workspace,
                            epsilon=eps,
                            synchronize_devices=False,
                            weights_are_prefetched=True,
                            token_scatter_output=attention_token_scatter,
                            host_scatter=attention_token_scatter and (verify_shape in ((16, 4), (8, 4)) or plain32),
                            bf16_host=attention_token_scatter and verify_shape in ((4, 4), (2, 8)),
                            sequence_rows=sequence_rows,
                            recurrence_by_head=one_sequence,
                            after_output_weights=output_weights_hook,
                            streams=kda_streams(state_index, attention_base),
                            state_stream=state_stream,
                        )

                    def stream_and_execute_dp(*scratch):
                        state_stream = dp_kda_state_stream(state_index, *scratch[:4])
                        state_stream.prime()
                        execute_streamed_dp(state_stream, *scratch[4:])

                    if primed_kda_state:
                        # The stream was allocated and primed before the pre-attention gather (with project_after_state
                        # attend_primed_then_project projects after its scope).
                        if kda_ahead_scratch:
                            pl.run_scoped(functools.partial(execute_streamed_dp, primed_kda_state[0]),
                                          *kda_ahead_scratch)
                        else:
                            execute_streamed_dp(primed_kda_state[0])
                    else:
                        pl.run_scoped(
                            stream_and_execute_dp if attention_dp > 1 else execute_streamed,
                            *kda_state_scratch,
                            *kda_ahead_scratch,
                        )
                        if project_after_state and "project" not in DEBUG_SKIP:
                            project_attention_dp(kda_projection_vmem[3],
                                                 kda_streams(state_index, attention_base).get("output"),
                                                 first_output_rows, projection_weights_hook)
                else:
                    def execute_scoped(history_vmem, state_vmem, state_semaphores):
                        state_copies = (
                            *kda_state_reads(convolution_ref, history_vmem, state_semaphores.at[0], state_index),
                            *kda_state_reads(recurrent_ref, state_vmem, state_semaphores.at[1], state_index),
                        )
                        for copy in state_copies:
                            copy.start()
                        if not overlap_kda_state_reads:
                            for copy in state_copies:
                                copy.wait()
                        execute(
                            history_vmem, state_vmem, state_semaphores, state_copies
                        )

                    pl.run_scoped(
                        execute_scoped,
                        tpu.VMEM(
                            (batch_size, *states[0].shape[2:]), states[0].dtype
                        ),
                        tpu.VMEM(
                            (batch_size, *states[1].shape[2:]), states[1].dtype
                        ),
                        tpu.SemaphoreType.DMA((2,)),
                    )

            def run_latent_attention():
                state_index = layer_index // 4
                buffer_slot = layer_index % 2
                query_norm_vmem = query_norms_vmem.at[buffer_slot]
                key_value_norm_vmem = key_value_norms_vmem.at[buffer_slot]
                layer_metadata_semaphores = metadata_semaphores.at[buffer_slot]
                # Attention DP projects the output once the MLA workspace is
                # released, so its reduction buffer does not add to the
                # workspace's peak (pooled weights: the projection persists).
                dp_output = None
                if attention_dp > 1:
                    output_view = pool_view("m_o", base=attention_base)
                    dp_output = (output_view, weight_stream(
                        "m_o", layer_weights["m_o"].at[state_index], output_view,
                        offset=pool_layout["m_o"] + attention_base,
                    ))

                def compute(new_key_vmem, new_value_vmem, *workspace):
                    host_combine = None
                    if host_combine_count:
                        workspace, host_combine = workspace[:-host_combine_count], workspace[-host_combine_count:]
                    dsa_scoped = ()
                    if index_keys:
                        dsa_count = (len(dsa_decode.SCOPED_NAMES) + len(dsa_select.SCOPED_NAMES)
                                     + (len(dsa_gather.SCOPED_NAMES) if index_gather else 0))
                        workspace, dsa_scoped = workspace[:-dsa_count], workspace[-dsa_count:]
                    count = len(mla_dcp.SCOPED_NAMES)
                    workspace, dcp_scoped = workspace[:-count], workspace[-count:]
                    metadata_copies = (
                        tpu.make_async_copy(
                            mla_norm_row("m_qnorm", state_index),
                            query_norm_vmem,
                            layer_metadata_semaphores.at[0],
                        ),
                        tpu.make_async_copy(
                            mla_norm_row("m_knorm", state_index),
                            key_value_norm_vmem,
                            layer_metadata_semaphores.at[1],
                        ),
                    )
                    for copy in metadata_copies:
                        copy.wait()
                    if POOLED_WEIGHTS:
                        projection_vmem = tuple(
                            pool_view(name, base=attention_base if name == "m_o" else 0)
                            for name in MLA[2:6]
                        )
                    else:
                        projection_vmem, workspace = workspace[:4], workspace[4:]
                    mla_streams = {
                        key: stream
                        for key, name, view in zip(
                            ("query_up", "key_value_up", "output_gate", "output"),
                            MLA[2:6],
                            projection_vmem,
                            strict=True,
                        )
                        if (
                            stream := dp_output[1] if dp_output and name == "m_o" else weight_stream(
                                name,
                                layer_weight(name, state_index),
                                view,
                                offset=(
                                    pool_layout[name] + (attention_base if name == "m_o" else 0)
                                    if POOLED_WEIGHTS
                                    else None
                                ),
                            )
                        )
                        is not None
                    }
                    query_down_stream = query_down_weight_stream(state_index, attention_base)
                    if query_down_stream is not None:
                        mla_streams["query_down"] = query_down_stream
                    mla_options = dict(
                        weights=MultiHeadLatentAttentionWeights(
                            layer_weights["m_qa"].at[state_index],
                            mla_projection_vmem[0],
                            layer_weight("m_ka", state_index),
                            mla_projection_vmem[1],
                            layer_weight("m_qb", state_index),
                            projection_vmem[0],
                            layer_weights["m_kb"].at[state_index],
                            projection_vmem[1],
                            layer_weights["m_gate"].at[state_index],
                            projection_vmem[2],
                            layer_weights["m_o"].at[state_index],
                            projection_vmem[3],
                            query_norm_vmem,
                            key_value_norm_vmem,
                            pool_semaphores,
                            *index_key_views(state_index, attention_base),
                            index_query_projection=(
                                layer_weights["m_qb"].at[state_index].at[:, pl.ds(768, 128)]
                                if index_keys else None),
                        ),
                        workspace=MultiHeadLatentAttentionWorkspace(*workspace),
                        # The pooled output projection overwrites the q-down
                        # projection, so it may only load once that is consumed.
                        output_projection_after_query_down=POOLED_WEIGHTS,
                        streams=mla_streams,
                        index=index_scratch(attention_base, dsa_scoped) if index_keys else None,
                        communication_workspace=communication_workspace,
                        epsilon=eps,
                        synchronize_devices=False,
                        weights_are_prefetched=True,
                        token_scatter_output=attention_token_scatter,
                        host_scatter=attention_token_scatter and (verify_shape in ((16, 4), (8, 4)) or plain32),
                        bf16_host=attention_token_scatter and verify_shape in ((4, 4), (2, 8)),
                        sequence_rows=sequence_rows,
                    )
                    def hand_out_copies(semaphores):
                        return (
                            tpu.make_async_copy(
                                new_key_vmem, key_output_ref.at[:, state_index], semaphores.at[0]
                            ),
                            tpu.make_async_copy(
                                new_value_vmem, value_output_ref.at[:, state_index], semaphores.at[1]
                            ),
                        )

                    if attention_dp > 1:
                        data_group = jax.lax.axis_index("tp") // (32 // attention_dp)

                        def group_table_row(row):
                            # Group row p is the batch row its positions came from.
                            return (row // group_rows_per_pair * tokens_per_pair
                                    + data_group * group_rows_per_pair + row % group_rows_per_pair)

                        group_handoff = pl.ds(0, group_rows)

                        def attend_shards_and_hand_out(semaphores):
                            copies = hand_out_copies(semaphores)
                            mla_dcp_shards(
                                group_positions_smem,
                                group_input_vmem,
                                new_key_vmem.at[group_handoff],
                                new_value_vmem.at[group_handoff],
                                dp_attended_vmem,
                                weights=mla_options["weights"],
                                streams=mla_streams,
                                communication_workspace=communication_workspace,
                                dcp=(
                                    mla_dcp.DcpCache(pool_ref, table_ref, paged_pages, state_index,
                                                     owner=(None if dcp_owner_table is None
                                                            else mla_dcp.owner_index(dcp_owner_table) % mla_dcp.GROUP),
                                                     table_row=group_table_row),
                                    mla_dcp.DcpWorkspace(*dcp_persistent, *dcp_scoped, query_wires=query_wires_ref),
                                ),
                                epsilon=eps,
                                sequence_rows=sequence_rows,
                                index=mla_options["index"],
                                early_fields=(plain_dp2 and batch_size in (32, 48, 64, 80, 96, 128)
                                              or verify4_dp2 and batch_size in (16, 32, 192, 256)
                                              or verify8_dp2 and batch_size == 16),
                                live_ref=live_ref if plain_dp2 and batch_size > 32 or verify4_dp2 and batch_size >= 64 else None,
                                output_after_select=scores_over_output,
                                hand_out=lambda: [copy.start() for copy in copies],
                            )
                            commit_scope = _phase_start("q8_mla_commit")
                            for copy in copies:
                                copy.wait()
                            _phase_end(commit_scope)

                        pl.run_scoped(attend_shards_and_hand_out, tpu.SemaphoreType.DMA((2,)))

                    def attend_mla(hand_out=None):
                        mla(
                            position_ref,
                            normalized_vmem,
                            attention_vmem,
                            new_key_vmem,
                            new_value_vmem,
                            dcp=(
                                mla_dcp.DcpCache(pool_ref, table_ref, paged_pages, state_index,
                                                 owner=(None if dcp_owner_table is None
                                                        else mla_dcp.owner_index(dcp_owner_table))),
                                mla_dcp.DcpWorkspace(*dcp_persistent, *dcp_scoped, query_wires=query_wires_ref),
                            ),
                            host_combine=host_combine,
                            live_ref=live_ref,
                            hand_out=hand_out,
                            **mla_options,
                        )

                    if attention_dp == 1 and one_sequence:
                        # The new rows are final once the indexer has read them: they leave during the attention.
                        def attend_and_hand_out(semaphores):
                            copies = hand_out_copies(semaphores)
                            attend_mla(lambda: [copy.start() for copy in copies])
                            commit_scope = _phase_start("q8_mla_commit")
                            for copy in copies:
                                copy.wait()
                            _phase_end(commit_scope)

                        pl.run_scoped(attend_and_hand_out, tpu.SemaphoreType.DMA((2,)))
                    elif attention_dp == 1:
                        attend_mla()

                        commit_scope = _phase_start("q8_mla_commit")
                        # The pool stays read-only: hand this layer's new rows out.
                        def hand_out_rows(semaphores):
                            copies = hand_out_copies(semaphores)
                            for copy in copies:
                                copy.start()
                            for copy in copies:
                                copy.wait()

                        pl.run_scoped(hand_out_rows, tpu.SemaphoreType.DMA((2,)))
                        _phase_end(commit_scope)

                pl.run_scoped(
                    compute,
                    # Pad the transient handoff so each runtime tile advances
                    # by a multiple of eight vector rows.
                    tpu.VMEM(
                        (batch_size, cache_handoff_head_count, 256),
                        jnp.bfloat16,
                    ),
                    tpu.VMEM(
                        (batch_size, cache_handoff_head_count, 128),
                        jnp.bfloat16,
                    ),
                    *mla_scoped_scratch,
                )
                if dp_output is not None:
                    project_attention_dp(*dp_output, first_output_rows, projection_weights_hook)

            def run_attention_phase():
                if attention_kind == "kda":
                    run_delta_attention()
                elif attention_kind == "mla":
                    run_latent_attention()
                    start_latent_down_early()
                elif index_keys and compile_size in _config().kda_branch_first_batches:
                    # The delta-attention branch as the cond's first region: its own predicate, since a negated
                    # one canonicalizes back to the original order.
                    jax.lax.cond((layer_index % 4 != 3) & (layer_index != 92), run_delta_attention, run_latent_attention)
                else:
                    jax.lax.cond((layer_index % 4 == 3) | (layer_index == 92), run_latent_attention, run_delta_attention)

            def run_attention_scoped(attended_scoped, compressed_scoped):
                nonlocal dp_attended_vmem, dp_compressed_vmem
                saved = dp_attended_vmem, dp_compressed_vmem
                dp_attended_vmem, dp_compressed_vmem = attended_scoped, compressed_scoped
                run_attention_phase()
                dp_attended_vmem, dp_compressed_vmem = saved

            def attention_scratch():
                # The attention's shard outputs and gate features are read only inside the attention phase (the
                # projection that consumes them runs at its end).
                return (tpu.VMEM((attention_dp, group_rows, 384), jnp.bfloat16),
                        tpu.VMEM((group_rows, 640), jnp.bfloat16))

            def gather_and_attend(*state_scratch, scope_attention=True):
                if state_scratch:
                    state_stream = dp_kda_state_stream(layer_index - layer_index // 4, *state_scratch)
                    state_stream.prime(state_stream.buffer_count)
                    primed_kda_state.append(state_stream)
                gather_attention_input()
                if aux_direct_capture:
                    # Under the attention, past the gather's interconnect traffic.
                    def start_lane_aux_capture(lane=None):
                        aux_hit, (aux_remote, aux_own) = aux_rows_copies(lane)

                        @pl.when(aux_hit)
                        def start_aux_capture():
                            for copy in (*aux_remote, *aux_own):
                                copy.start()

                    for_aux_lane(start_lane_aux_capture)
                if pool is not None:
                    pool.acquire("attention")  # the attention code waits for its copies
                with _phase("p1_attention"):
                    if scope_attention and _vmem_profile():
                        pl.run_scoped(run_attention_scoped, *attention_scratch())
                    else:
                        run_attention_phase()

            def attend_primed_then_project(*attention_scoped):
                """The primed stream's scope inside the attention outputs' (opened before the gather), so the output
                projection runs after the state chunk buffers are freed, inside the outputs' scope."""
                nonlocal dp_attended_vmem, dp_compressed_vmem
                saved = dp_attended_vmem, dp_compressed_vmem
                if attention_scoped:
                    dp_attended_vmem, dp_compressed_vmem = attention_scoped
                pl.run_scoped(functools.partial(gather_and_attend, scope_attention=False),
                              *kda_state_scratch)
                if "project" not in DEBUG_SKIP:
                    with _phase("p1_attention"):
                        project_attention_dp(kda_projection_vmem[3],
                                             kda_streams(layer_index - layer_index // 4, attention_base).get("output"),
                                             first_output_rows)
                dp_attended_vmem, dp_compressed_vmem = saved

            if attention_kind == "kda" and kda_state_early_prime and project_after_state:
                if _vmem_profile():
                    pl.run_scoped(attend_primed_then_project, *attention_scratch())
                else:
                    attend_primed_then_project()
            elif attention_kind == "kda" and kda_state_early_prime:
                # The state reads land during the gather, which waits on the interconnect.
                pl.run_scoped(gather_and_attend, *kda_state_scratch)
            else:
                gather_and_attend()
            # Releasing the attention weights' arena range starts the router's copy: a mixture whose snapshot tiles
            # stream from HBM releases it after the tiles (with the MoE prepare weights, below).
            release_attention = pool is not None and not attention_released
            if release_attention and not post_tiles_first:
                pool.release("attention")
            shared_gate_up_stream = prepare_started = start_moe_prepare = None
            if early_moe_prepare is not None:
                if not attention_released:
                    raise ValueError(
                        "ATTENTION_RELEASE_IN_PROJECTION_SHAPES: the output projection did not release the weights")
                shared_gate_up_stream, prepare_started, _ = early_moe_prepare
            elif POOLED_WEIGHTS and not dense_layer and "moe" not in DEBUG_SKIP:
                shared_gate_up_stream, prepare_started, start_moe_prepare = moe_prepare_weights(layer_index)
                # A mixture whose snapshot tiles stream from HBM starts these after the tiles (mix_dp_rows' after_load),
                # so the tiles it waits for are not queued behind the MoE weights, which the MoE reads only later.
                if not post_tiles_first:
                    start_moe_prepare()

            def after_post_tiles():
                if release_attention:
                    pool.release("attention")
                if start_moe_prepare is not None:
                    start_moe_prepare()

            held_routes = None
            if route_in_gather and not dense_layer and "moe" not in DEBUG_SKIP:
                held_routes = _HeldRowRoutes(
                    *held_route_scratch,
                    selected_expert_count=16,  # moe's default
                    lane_order_picks=dp2_shape in LANE_ORDER_PICK_SHAPES,
                    tokens_on_lanes=dp2_shape in TOKENS_ON_LANES_ROUTE_SHAPES,
                )

            def router_bias_copy(buffer_slot, bias_vmem):
                return tpu.make_async_copy(
                    layer_weights["router_bias"].at[layer_index - 1],
                    bias_vmem,
                    metadata_semaphores.at[buffer_slot, 2],
                )

            post_scope = _phase_start("q9_post_mix")
            with _phase("q9a_post_norm_wait"):
                if not block_score_tiles:  # else waited before the post-attention mixture's snapshot scores
                    norm_copies[1].wait()
                if not output_tail_parts:  # else waited in first_output_rows
                    norm_copies[3].wait()
            if attention_dp_ownership:
                send_moe_piece = finish_moe_rows = store_moe_pieces = own_moe_rows = None
                moe_rows_in_out = rows_as_ready and dp2_shape in MOE_ROWS_IN_OUT_SHAPES and pair_split_pieces
                held_rows_semaphores = (
                    (held_route_scratch[2].at[4], held_route_scratch[2].at[5])
                    if held_routes is not None and pieces_by_core else None
                )
                if moe_rows_in_out:
                    assert 2 * pair_split_row == dp_held_rows  # its pieces split half and half
                    send_moe_piece, finish_moe_rows, own_moe_rows = _dp_moe_row_pieces_in_out(
                        dp_held_rows, normalized_vmem, owned_rows_vmem,
                        communication_workspace.send_semaphores,
                        rows_as_ready_pieces,
                        communication_workspace.pair_semaphores,
                        communication_workspace.moe_gather_swap_receives,
                        pair_ready=communication_workspace.pair_ready if pieces_by_core else None,
                        own_rows_semaphores=held_rows_semaphores,
                    )
                elif rows_as_ready:
                    send_moe_piece, finish_wires, store_moe_pieces, store_own_moe_rows = _dp_moe_row_pieces(
                        dp_held_rows, hidden_size,
                        communication_workspace.shared_local_reduction_vmem,
                        communication_workspace.send_semaphores,
                        communication_workspace.receive_semaphores,
                        rows_as_ready_pieces,
                        pair_semaphores=communication_workspace.pair_semaphores if pair_split_pieces else None,
                        pair_ready=communication_workspace.pair_ready if pieces_by_core else None,
                        split_piece=pair_split_row // 2,
                        own_rows_semaphores=held_rows_semaphores,
                    )
                    finish_moe_rows = functools.partial(finish_wires, owned_rows_vmem, normalized_vmem)
                if aux_direct_capture:
                    # The mixture below changes the rows the aux capture's copies read.
                    def finish_lane_aux_sends(lane=None):
                        aux_hit, (aux_remote, aux_own) = aux_rows_copies(lane)

                        @pl.when(aux_hit)
                        def finish_aux_sends():
                            for copy in aux_remote:
                                copy.wait_send()
                            for copy in aux_own:
                                copy.wait()

                    for_aux_lane(finish_lane_aux_sends)
                with _phase("q9b_post_rows"):
                    mix_dp_rows(
                        mlp_residual_vmem, layer_index // 12 + 1,
                        layer_index=layer_index, attention_output=True,
                        after_rows=(send_rows_when_ready(ffn_norm_vmem, send_moe_piece, store_moe_pieces)
                                    if rows_as_ready else
                                    send_tiles_when_mixed(ffn_norm_vmem, moe_tile_copies) if moe_tiles_as_mixed
                                    else None),
                        by_core=rows_mixed_by_core or hbm_mixed_by_core,
                        after_load=after_post_tiles if post_tiles_first else None,
                        scores_ready=bool(block_score_tiles),
                        starts=range(16, dp_held_rows, 8) if output_tail_parts else None,
                    )
                if hbm_mixed_by_core:
                    normalize_core_rows(ffn_norm_vmem)
                elif not (rows_as_ready or moe_tiles_as_mixed):
                    normalize_dp_rows(ffn_norm_vmem, split=sp8_residual)
                _phase_end(post_scope)
                def route_held_rows(held_rows):
                    """The held rows' scores (``held_rows()``: their VMEM ref), then their picks once the scores have landed,
                    as two functions (_HeldRowRoutes); the gather sent the rows already."""

                    def score_held_rows():
                        with _phase("p3_held_scores"):
                            own_rows_vmem = held_rows()
                            router_vmem = arena_router(pool.acquire("router"))  # run_mixture's acquire is then a no-op
                            _router_copy(layer_weights["router"].at[layer_index - 1], router_vmem, router_semaphores, True)
                            held_routes.score(own_rows_vmem[...], router_vmem)

                    def select_held_routes():
                        with _phase("p3_held_picks"):
                            buffer_slot = layer_index % 2
                            # run_mixture does not wait for it again
                            router_bias_copy(buffer_slot, routing_biases_vmem.at[buffer_slot]).wait()
                            held_routes.select(routing_biases_vmem.at[layer_index % 2])

                    return score_held_rows, select_held_routes

                def gather_moe_rows(*held_scratch):
                    after_forwards = None
                    if held_routes is not None:
                        if moe_rows_in_out:  # the rows land in the MoE input's row layout
                            held_rows = own_moe_rows
                        else:
                            own_rows_vmem, *held_scratch = held_scratch

                            def held_rows():
                                store_own_moe_rows(own_rows_vmem)
                                return own_rows_vmem
                        score_held_rows, select_held_routes = route_held_rows(held_rows, *held_scratch)
                        if HELD_ROUTE_SCORES_BEFORE_FORWARDS:
                            score_held_rows()
                            after_forwards = select_held_routes
                        else:
                            def after_forwards():
                                score_held_rows()
                                select_held_routes()
                    if next_mixture_scores:
                        @pl.when(layer_index + 1 < layers)
                        def score_next_mixture():
                            # The next layer's pre-attention mixture's snapshot scores (its active blocks are this
                            # layer's) while this gather's last pieces are in flight.
                            next_attn_res_copy().wait()
                            for_core_starts(functools.partial(
                                store_block_scores, next_attn_res_vmem, layer_index // 12 + 1))
                    if after_forwards is None:
                        finish_moe_rows("t10_gather_wait")
                    else:
                        finish_moe_rows("t10_gather_wait", after_forwards=after_forwards)

                with _phase("t10_moe_input_gather"):
                    held_scratch = () if held_routes is None else (
                        *(() if moe_rows_in_out else (tpu.VMEM((dp_held_rows, hidden_size), jnp.bfloat16),)),
                    )
                    if rows_as_ready and held_scratch:
                        pl.run_scoped(gather_moe_rows, *held_scratch)
                    elif rows_as_ready:
                        gather_moe_rows()
                    else:
                        score_next_snapshots = None
                        if next_mixture_scores:
                            def score_next_snapshots():
                                @pl.when(layer_index + 1 < layers)
                                def score_next_mixture():
                                    # The next layer's pre-attention mixture's snapshot scores while this gather's wires
                                    # are in flight.
                                    next_attn_res_copy().wait()
                                    score_snapshot_tiles(next_attn_res_vmem, layer_index // 12 + 1)
                        gather_dp_rows(normalized_vmem, split=sp8_residual, halves_by_core=hbm_mixed_by_core,
                                       in_flight=score_next_snapshots, rows_sent=moe_tiles_as_mixed)
            elif attention_token_scatter:
                rank = jax.lax.axis_index("tp")
                pair = (rank % 8) // (8 // sp_owners)
                owned_attention_vmem = _bf16_rows_view(
                    communication_workspace.attention_output_vmem,
                    tokens_per_pair,
                    hidden_size,
                )
                owned_normalized_vmem = owned_rows_vmem
                # With one owner per rank each rank keeps its half of the
                # pair's attention rows.
                pair_split = sp_owners // 4

                # Each row owner holds ``owned_rows`` rows. Static branches keep
                # source slices aligned while calculations use a purpose-sized
                # workspace.
                if owned_rows == 1:
                    prefix_values = prefix_vmem[...]
                send_t10_owned = finish_t10_owned = None
                if rows_as_ready_dcp32:
                    send_t10_owned, finish_t10_owned = owned_row_pieces()
                for owner_pair in owner_indices(pair):
                    @owner_when(pair, owner_pair)
                    def prepare_owned_rows(owner_pair=owner_pair):
                        attention_rows = (
                            owned_attention_vmem
                            if pair_split == 1
                            else owned_attention_vmem.at[
                                pl.ds(owner_start((owner_pair % pair_split) * owned_rows), owned_rows)
                            ]
                        )
                        row_offset = owner_pair * owned_rows
                        if owned_rows == 1:
                            prefix_rows = prefix_values[
                                owner_pair : owner_pair + 1
                            ]
                        else:
                            row_slice = pl.ds(owner_start(row_offset), owned_rows)
                            prefix_rows = prefix_vmem[row_slice]
                        updated_prefix = jnp.where(
                            layer_index % 12 == 0,
                            attention_rows[...],
                            prefix_rows + attention_rows[...],
                        ).astype(jnp.bfloat16)
                        if owned_rows == 1:
                            row_indices = jax.lax.broadcasted_iota(
                                jnp.int32, prefix_vmem.shape, 0
                            )
                            prefix_vmem[...] = jnp.where(
                                row_indices == owner_pair,
                                updated_prefix,
                                prefix_values,
                            )
                        else:
                            prefix_vmem[row_slice] = updated_prefix
                        def mix_row(local_row):
                            global_row = row_offset + local_row
                            return _residual_mixture_row(
                                block_rows(owner_block_row(global_row, local_row)),
                                (
                                    updated_prefix[local_row : local_row + 1]
                                    if owned_rows <= 2
                                    # stored above; re-read inside the row region
                                    else owner_prefix_row(global_row, row_slice, local_row)
                                ),
                                mlp_residual_vmem,
                                layer_index // 12 + 1,
                                epsilon=eps,
                                relaxed_reduction_order=(
                                    residual_reduction_order == "relaxed"
                                ),
                            )

                        with _phase("q9b_post_rows"):
                            store_mixed_rows(
                                mix_row, owned_normalized_vmem,
                                after_row=send_owned_rows_when_ready(ffn_norm_vmem, send_t10_owned)
                                if rows_as_ready_dcp32 else None,
                            )
                if not rows_as_ready_dcp32:
                    normalize(owned_normalized_vmem, ffn_norm_vmem)
                _phase_end(post_scope)
                t10 = _phase_start("t10_moe_input_gather")
                if rows_as_ready_dcp32:
                    finish_t10_owned(normalized_vmem, "t10_gather_wait", owned_out=owned_normalized_vmem)
                else:
                    _gather_local_pair_rows(
                        owned_normalized_vmem,
                        normalized_vmem,
                        communication_workspace.send_semaphores,
                        communication_workspace.receive_semaphores,
                        communication_workspace.shared_local_reduction_vmem,
                        owners=sp_owners,
                        pair_relay=verify_shape in ((16, 4), (8, 4)) or plain32,
                    )
                _phase_end(t10)
            else:
                prefix_vmem[...] = jnp.where(
                    layer_index % 12 == 0,
                    attention_vmem[...],
                    prefix_vmem[...] + attention_vmem[...],
                )
                if aux_capture == "attention":
                    capture_aux_hidden()
                residual(
                    normalized_vmem,
                    mlp_residual_vmem,
                    layer_index // 12 + 1,
                )
                normalize(normalized_vmem, ffn_norm_vmem)
                _phase_end(post_scope)

            def after_experts():
                if persist_kda_state:
                    @pl.when((layer_index % 4 != 3) & (layer_index != 92))
                    def drain_state_writes():
                        state_index = layer_index - layer_index // 4
                        state_writes = (
                            tpu.make_async_copy(
                                convolution_history_vmem,
                                convolution_output_ref.at[:, state_index],
                                auxiliary_semaphores.at[0],
                            ),
                            tpu.make_async_copy(
                                recurrent_state_vmem,
                                recurrent_output_ref.at[:, state_index],
                                auxiliary_semaphores.at[1],
                            ),
                        )
                        for copy in state_writes:
                            copy.wait()

                if pool is not None:
                    # The expert slots are free: queue the next layer's weights
                    # (issued now if the arena has room, else by the release
                    # that makes it).
                    if not dense_layer:
                        pool.release("experts")
                    has_next = layer_index + 1 < layers
                    pl.when(has_next)(lambda: prefetch_norms(layer_index + 1))
                    request_attention(layer_index + 1, predicate=has_next)

                    @pl.when(has_next)
                    def prefetch_next_layer_metadata():
                        prefetch_auxiliary(layer_index + 1)
                        prefetch_metadata(layer_index + 1)

                    request_router(layer_index + 1, predicate=has_next)
                    return

                @pl.when(layer_index + 1 < layers)
                def prefetch_next_layer():
                    prefetch_norms(layer_index + 1)
                    prefetch_attention(layer_index + 1)
                    prefetch_auxiliary(layer_index + 1)
                    prefetch_metadata(layer_index + 1)
                    prefetch_router(layer_index + 1)

            def run_mixture(*resources):
                buffer_slot = layer_index % 2
                bias_vmem = routing_biases_vmem.at[buffer_slot]
                latent_norm_vmem = latent_norms_vmem.at[buffer_slot]
                metadata_copies = (
                    *((router_bias_copy(buffer_slot, bias_vmem),) if held_routes is None else ()),  # else route_held_rows's
                    tpu.make_async_copy(
                        layer_weights["latent_norm"].at[layer_index - 1],
                        latent_norm_vmem,
                        metadata_semaphores.at[buffer_slot, 3],
                    ),
                )
                for copy in metadata_copies:
                    copy.wait()

                if POOLED_WEIGHTS:
                    latent_output_vmem = pool_view("latent_up")
                    resources = (latent_output_vmem, *resources)
                latent_output_vmem, latent_output_semaphore, expert_semaphores = (
                    resources[:3]
                )
                layer_router_vmem, layer_expert_vmem = router_vmem, expert_views()
                after_routing_scores = None
                if pool is not None:
                    layer_router_vmem = arena_router(pool.acquire("router"))  # moe waits
                    # The expert slots may overlap the router: its scores are
                    # computed before the first expert copy starts.
                    layer_expert_vmem = expert_views(
                        pool.allocate("experts", expert_pool_bytes, replaces=("router",))
                    )

                    def after_routing_scores():
                        pool.release("router")
                        pool.acquire("experts")

                if alias_expert_scales:
                    gate_up_vmem, gate_up_scales_vmem, down_vmem, down_scales_vmem = layer_expert_vmem
                    workspace_resources = resources[3:]
                else:
                    gate_up_vmem, down_vmem = layer_expert_vmem
                    gate_up_scales_vmem, down_scales_vmem = resources[3:5]
                    workspace_resources = resources[5:]
                mixture_output_vmem = (
                    owned_rows_vmem if moe_token_scatter_output else mixture_vmem
                )
                moe(
                    normalized_vmem,
                    mixture_output_vmem,
                    latent_gather_selection=latent_gather_selection_of(
                        index_keys, attention_dp, batch_size, sequence_rows
                    ),
                    group_routed_output=group_routed_output,
                    pair_split_routed_gather=pair_split_routed_gather,
                    pair_split_transport=pair_split_transport,
                    group_shared_output=(
                        dp2_shape in SHARED_GROUP_HOST_SHAPES and group_transport and moe_token_scatter_output
                        and sp_owners % _shared_reduction_chunks(batch_size) == 0
                    ),
                    group_transport=group_transport,
                    single_owner_transport=single_owner,
                    staged_latent_selection=None if dp2_shape is None else LATENT_STAGED_SELECTIONS.get(dp2_shape),
                    latent_sibling_copies_last=dp2_shape in LATENT_SIBLING_LAST_SHAPES,
                    host_forward_selection=LATENT_HOST_FORWARD_SELECTIONS.get(dp2_shape),
                    expert_early_setup=dp2_shape in STREAM_EARLY_SETUP_SHAPES or (
                        routed_stream and not ROUTED_EXPERT_REPACKED and verify_shape in NATIVE_STREAM_EARLY_SHAPES),
                    expert_triple_passes=dp2_shape in STREAM_TRIPLE_PASS_SHAPES,
                    expert_unrolled_quantize=dp2_shape in STREAM_UNROLLED_QUANTIZE_SHAPES,
                    routed_send_in_expert_region=(dp2_shape in ROUTED_SEND_REGION_SHAPES
                                                  and (batch_size != 48 or ROUTED_SEND_REGION_PLAIN48)),
                    pipelined_sibling_tail=dp2_request_shape in ROUTED_TAIL_SHARD_PIPELINE_SHAPES,
                    early_routed_sends=dp2_shape in EARLY_ROUTED_SEND_SHAPES,
                    routed_tail_by_groups=routed_tail_by_groups,
                    routed_tail_word_store=dp2_shape in ROUTED_TAIL_WORD_STORE_SHAPES,
                    in_stream_routed_tail=dp2_shape in IN_STREAM_ROUTED_TAIL_SHAPES,
                    in_stream_tail_by_units=dp2_shape in IN_STREAM_TAIL_BY_UNITS_SHAPES,
                    sorted_route_picks=dp2_shape in SORTED_ROUTE_PICK_SHAPES,
                    poll_latent_stage_three=dp2_shape in LATENT_STAGE_THREE_POLLED_SHAPES,
                    held_routes=held_routes,
                    weights=MixtureOfExpertsWeights(
                        layer_weights["router"].at[layer_index - 1],
                        layer_router_vmem,
                        router_semaphores,
                        bias_vmem,
                        layer_weights["latent_down"].at[layer_index - 1],
                        layer_weights["latent_up"].at[layer_index - 1],
                        latent_output_vmem,
                        latent_output_semaphore,
                        latent_norm_vmem,
                        layer_weights["shared_gu"].at[layer_index - 1],
                        layer_weights["shared_down"].at[layer_index - 1],
                        layer_weights["expert_gu"].at[layer_index - 1],
                        gate_up_vmem,
                        layer_weights["expert_gus"].at[layer_index - 1],
                        gate_up_scales_vmem,
                        layer_weights["expert_down"].at[layer_index - 1],
                        down_vmem,
                        layer_weights["expert_ds"].at[layer_index - 1],
                        down_scales_vmem,
                        expert_semaphores,
                    ),
                    workspace=MixtureOfExpertsWorkspace(*workspace_resources),
                    communication_workspace=communication_workspace,
                    epsilon=eps,
                    synchronize_devices=False,
                    routing_projection_is_prefetched=True,
                    group_pending_expert_routes=(
                        batch_size in (6, *SCATTER_BATCHES)
                        and residual_reduction_order == "relaxed"
                    ),
                    expert_order_once=index_keys and (
                        (verify4_dp2 or verify8_dp2)
                        and batch_size // sequence_rows in _config().expert_order_once_batches
                        or verify_shape in mla_dcp.VERIFY_SHAPES or plain32 or plain_dp2
                        or small_plain_dp2 and batch_size >= 8
                    ),
                    plan_sixteen_rows=index_keys,
                    one_sequence=one_sequence,
                    parity_routed_gather=one_sequence or verify_shape in ((2, 8), (4, 4))
                    or (small_plain_dp2 or verify4_dp2 or verify8_dp2) and batch_size in (8, 16),
                    expert_order_scalar=attention_dp == 1 or plain_dp2 or verify4_dp2 or verify8_dp2
                    or small_plain_dp2 and batch_size >= 8,
                    expert_pieces=verify_shape in ((1, 8), (2, 4), (4, 4), (8, 4), (16, 4)) or plain32
                    or plain_dp2 or verify4_dp2 or verify8_dp2 or small_plain_dp2 and batch_size >= 4,
                    expert_pieces_short_rows=small_plain_dp2 and batch_size == 4,
                    output_gather=verify_shape in ((4, 4), (8, 4), (16, 4)) or plain32
                    or plain_dp2 and batch_size in (32, 48, 64)
                    or verify4_dp2 and batch_size >= 16 or verify8_dp2 or small_plain_dp2 and batch_size == 16,
                    paired_staging=plain_dp2,
                    sixteen_row_passes=attention_dp == 2 and (compile_size, sequence_rows) in (
                        STREAM_EXPERT_LOOP_SHAPES if routed_stream else _config().expert_sixteen_row_pass_shapes),
                    after_experts=after_experts,
                    after_routing_scores=after_routing_scores,
                    after_latent_up=next_kda_region_b if kda_region_b_in_tail else None,
                    prepare_started=prepare_started,
                    overlap_router_latent=((attention_dp == 2 and batch_size in (128, 256) and sequence_rows == 1)
                                           or verify256_dp2
                                           or verify_shape in ((1, 8), (2, 4), (8, 4)) or plain32
                                           or routed_stream and not ROUTED_EXPERT_REPACKED and verify_shape in NATIVE_STREAM_EARLY_SHAPES
                                           or plain_dp2 and batch_size in OVERLAP_ROUTER_LATENT_PLAIN_DP2
                                           or verify4_dp2 and batch_size <= 32 or verify8_dp2 and batch_size <= 32
                                           or small_plain_dp2),
                    overlap_shared_reduction=((attention_dp == 2 and batch_size in (48, 64, 128, 256) and sequence_rows == 1)
                                              or verify256_dp2
                                              or verify_shape == (16, 4) or plain_dp2 and batch_size in (80, 96)),
                    poll_shared_reduction=dp2_shape in SHARED_POLLED_SHAPES,
                    shared_during_routing=(plain_dp2 and batch_size in SHARED_DURING_ROUTING_PLAIN_DP2
                                           or dp2_shape in SHARED_DURING_ROUTING_VERIFY_DP2),
                    shared_down_after_routing=dp2_shape in SHARED_DOWN_AFTER_ROUTING_SHAPES,
                    shared_selection=SHARED_EARLY_SELECTION if dp2_shape in SHARED_EARLY_SELECTION_SHAPES else 7,
                    lane_order_picks=dp2_shape in LANE_ORDER_PICK_SHAPES,
                    lane_vector_picks=dp2_shape in LANE_VECTOR_PICK_SHAPES,
                    token_scatter_output=moe_token_scatter_output,
                    routed_reduce_scatter=moe_routed_reduce_scatter,
                    prepare_weights_vmem=(
                        tuple(pool_view(name) for name in MOE_PREPARE_WEIGHTS)
                        if POOLED_WEIGHTS
                        else None
                    ),
                    shared_gate_up_stream=shared_gate_up_stream,
                    token_scatter_owners=sp_owners,
                    owned_hidden_ref=owned_rows_vmem if shard_routing else None,
                    live_rows=active_rows,
                    routed_stream=routed_stream,
                    hot_expert_replicas=dp2_shape in _config().routed_expert_replica_shapes,
                    narrow_visits=routed_stream and dp2_shape in _config().routed_expert_narrow_shapes,
                )

            def run_dense_mlp():
                """Layer 0's dense MLP with the weights streamed through the
                pool as contiguous row blocks (``dense_slabs`` in flight): the
                gate/up projection accumulates over 1024-row K blocks of
                ``dense_gu`` (a column block would be 7168 short DMA
                segments), the down projection over 384-row blocks of
                ``dense_down``; TP32 sum with the shared-expert transport;
                output in the mixture's layout."""
                stream = dense_stream()
                gu_ref, down_ref, k_block, down_block = stream.gu_ref, stream.down_ref, stream.k_block, stream.down_block
                gu_width, gu_blocks, slabs, total = stream.gu_width, stream.gu_blocks, stream.slabs, stream.total
                slab, block_copy = stream.slab, stream.block_copy

                def stream_blocks(projection_vmem=None, accumulator_vmem=None):
                    # Above B8 the unrolled partial sums spill; accumulate
                    # them in VMEM instead.
                    hidden_in = normalized_vmem[...]
                    projection, activation, accumulator = None, None, None
                    for k in range(total):
                        s = k % slabs
                        block_copy(k).wait()
                        if k < gu_blocks:
                            part = _dot(
                                hidden_in[:, k * k_block : (k + 1) * k_block],
                                slab(s, (k_block, gu_width), gu_ref.dtype)[...],
                            )
                            if projection_vmem is not None:
                                if k == 0:
                                    projection_vmem[...] = part
                                else:
                                    projection_vmem[...] += part
                            else:
                                projection = part if projection is None else projection + part
                            if k == gu_blocks - 1:
                                if projection_vmem is not None:
                                    projection = projection_vmem[...]
                                # The mathematical reference rounds the projections to BF16.
                                half = gu_width // 2
                                activation = _gated_activation(
                                    projection[:, :half].astype(jnp.bfloat16),
                                    projection[:, half:].astype(jnp.bfloat16),
                                )
                                if projection_vmem is not None:
                                    projection_vmem[:, :half] = activation.astype(jnp.float32)
                        else:
                            r = k - gu_blocks
                            if projection_vmem is not None:
                                activation_block = projection_vmem[
                                    :, r * down_block : (r + 1) * down_block
                                ].astype(activation.dtype)
                            else:
                                activation_block = activation[:, r * down_block : (r + 1) * down_block]
                            part = _dot(
                                activation_block,
                                slab(s, (down_block, hidden_size), down_ref.dtype)[...],
                            )
                            if accumulator_vmem is not None:
                                if r == 0:
                                    accumulator_vmem[...] = part
                                else:
                                    accumulator_vmem[...] += part
                            else:
                                accumulator = part if accumulator is None else accumulator + part
                        if k + slabs < total:
                            block_copy(k + slabs).start()
                    return accumulator

                def finish(accumulator):
                    # The pool is free again: stage layer 1 while the sum travels.
                    if pool is not None:
                        pool.release("dense")
                    after_experts()
                    def reduce_half(first):
                        if first:
                            # Both halves reuse the transport buffers; a peer may
                            # still be decoding the first half.
                            collectives32.barrier()
                        return _all_reduce_rows(
                            accumulator[first : first + 8],
                            communication_workspace.shared_local_reduction_vmem,
                            communication_workspace.shared_host_reduction_vmem,
                            communication_workspace.send_semaphores,
                            communication_workspace.receive_semaphores,
                        )

                    if moe_token_scatter_output and attention_dp == 2 and sp_owners == 4 and (
                            batch_size >= 32 or dp2_shape in DENSE_SCATTER_SMALL_SHAPES):
                        _dense_scatter_rows(accumulator,owned_rows_vmem,
                            communication_workspace.shared_local_reduction_vmem,
                            communication_workspace.shared_host_reduction_vmem,
                            communication_workspace.send_semaphores,
                            communication_workspace.receive_semaphores,sp_owners,
                            DENSE_SCATTER_ROUND_ROWS.get(dp2_shape, 8), dp2_shape in DENSE_SCATTER_PIPELINED_SHAPES,
                            dp2_shape in DENSE_SCATTER_TWO_HOST_SLOT_SHAPES)
                    elif one_sequence:
                        assert moe_token_scatter_output and sp_owners == 4 and owned_rows == 2
                        owned_rows_vmem[...] = _reduce_owned_rows(
                            accumulator,
                            communication_workspace.shared_local_reduction_vmem,
                            communication_workspace.shared_host_reduction_vmem,
                            communication_workspace.send_semaphores,
                            communication_workspace.receive_semaphores,
                        ).astype(jnp.bfloat16)
                    else:
                        reduced = jnp.concatenate(
                            [reduce_half(first) for first in range(0, batch_size, 8)],
                            axis=0,
                        ) if batch_size > 8 else _all_reduce_rows(
                            accumulator,
                            communication_workspace.shared_local_reduction_vmem,
                            communication_workspace.shared_host_reduction_vmem,
                            communication_workspace.send_semaphores,
                            communication_workspace.receive_semaphores,
                        )
                        if moe_token_scatter_output:
                            rank = jax.lax.axis_index("tp")
                            pair = (rank % 8) // (8 // sp_owners)
                            for owner_pair in range(sp_owners):
                                @pl.when(pair == owner_pair)
                                def store_owned_dense_rows():
                                    owned_rows_vmem[...] = reduced[
                                        owner_pair * owned_rows : (owner_pair + 1) * owned_rows
                                    ].astype(jnp.bfloat16)
                        else:
                            mixture_vmem[...] = reduced.astype(jnp.bfloat16)

                if batch_size <= 8:
                    finish(stream_blocks())
                else:
                    # The sum stays in its scoped VMEM buffer while the reduction reads its rows: returned as a value, the
                    # whole [batch, hidden] FP32 array (7 MiB at B256, 3.5 at B128) passes through registers, and its spill
                    # slots set the kernel's spill area (8.79 -> 6.32 MiB at B128, 16.7 -> 11.4 at B256).
                    pl.run_scoped(
                        lambda projection_vmem, accumulator_vmem: (
                            stream_blocks(projection_vmem, accumulator_vmem),
                            finish(accumulator_vmem),
                        ),
                        tpu.VMEM((batch_size, gu_width), jnp.float32),
                        tpu.VMEM((batch_size, hidden_size), jnp.float32),
                    )

            if aux_capture == "mixture_input":
                capture_aux_hidden(normalized_vmem)
            if dense_layer:
                if "dense" not in DEBUG_SKIP:
                    run_dense_mlp()
            else:
                with _phase("p0_moe"):
                    if "moe" not in DEBUG_SKIP:
                        pl.run_scoped(run_mixture, *moe_scoped_scratch)
            finish_scope = _phase_start("q0_finish_rows")
            if attention_dp_ownership:
                # The MoE delivered the pair's rows of every DP group (with
                # one owner, every row).
                group = jax.lax.axis_index("tp") // (32 // attention_dp)
                if single_owner:
                    def finish_own(first):
                        assert dp_owned_vmem is not None
                        own = pl.ds(first, own_rows)
                        mixture = jnp.where(
                            group == 1, owned_rows_vmem[pl.ds(group_rows_per_pair + first, own_rows)],
                            owned_rows_vmem[own],
                        )
                        finished = (prefix_vmem[own] + mixture).astype(jnp.bfloat16)
                        prefix_vmem[own] = finished
                        dp_owned_vmem[own] = finished

                    for_own_rows(finish_own)
                else:
                    if output_by_core:
                        for_core(take_other_residual_rows)
                    mixture = owned_rows_vmem[:dp_held_rows]
                    for data_group in range(1, attention_dp if sp_owners > 1 else 1):
                        first = data_group * group_rows_per_pair
                        mixture = jnp.where(
                            group == data_group, owned_rows_vmem[first : first + group_rows_per_pair], mixture
                        )
                    finished = (prefix_vmem[:dp_held_rows] + mixture).astype(jnp.bfloat16)
                    prefix_vmem[:dp_held_rows] = finished
                    dp_owned_vmem[...] = finished
            elif attention_token_scatter:
                rank = jax.lax.axis_index("tp")
                pair = (rank % 8) // (8 // sp_owners)
                owned_prefix_vmem = owned_rows_vmem
                scattered_mixture = (
                    owned_rows_vmem[...] if moe_token_scatter_output else None
                )
                if owned_rows == 1:
                    prefix_values = prefix_vmem[...]
                    if not moe_token_scatter_output:
                        mixture_values = mixture_vmem[...]
                for owner_pair in owner_indices(pair):
                    @owner_when(pair, owner_pair)
                    def finish_owned_rows():
                        row_offset = owner_pair * owned_rows
                        if owned_rows == 1:
                            finished_prefix = (
                                prefix_values[
                                    owner_pair : owner_pair + 1
                                ]
                                + (
                                    # The MoE delivered this owner's row.
                                    scattered_mixture
                                    if moe_token_scatter_output
                                    else mixture_values[
                                        owner_pair : owner_pair + 1
                                    ]
                                )
                            ).astype(jnp.bfloat16)
                        else:
                            row_slice = pl.ds(owner_start(row_offset), owned_rows)
                            finished_prefix = (
                                prefix_vmem[row_slice]
                                + (
                                    scattered_mixture
                                    if moe_token_scatter_output
                                    else mixture_vmem[row_slice]
                                )
                            ).astype(jnp.bfloat16)
                        owned_prefix_vmem[:, : hidden_size // 2] = (
                            finished_prefix[:, : hidden_size // 2]
                        )
                        owned_prefix_vmem[:, hidden_size // 2 :] = (
                            finished_prefix[:, hidden_size // 2 :]
                        )
                if sequence_parallel_pre_attention:
                    for owner_pair in owner_indices(pair):
                        @owner_when(pair, owner_pair)
                        def store_owned_prefix_rows():
                            row_offset = owner_pair * owned_rows
                            row_slice = pl.ds(owner_start(row_offset), owned_rows)
                            prefix_vmem[row_slice] = owned_prefix_vmem[...]
                else:
                    _gather_local_pair_rows(
                        owned_prefix_vmem,
                        prefix_vmem,
                        communication_workspace.send_semaphores,
                        communication_workspace.receive_semaphores,
                        communication_workspace.shared_local_reduction_vmem,
                        owners=sp_owners,
                    )
            else:
                prefix_vmem[...] += mixture_vmem[...]
            _phase_end(finish_scope)
            if aux_capture == "layer" and not aux_direct_capture:
                capture_aux_hidden(gather_owned_rows=sequence_parallel_pre_attention)

        if include_layer_zero:
            layer(jnp.int32(0), dense_layer=True)
        kda_copies = (compile_size in _config().layer_kda_copies_batches if attention_dp > 1
                      else compile_size in _config().layer_copies_dcp32_batches or verify_shape == (16, 4) or plain32
                      or plain16)
        if (index_keys and pool is not None and layers == 93
                and (compile_size in _config().layer_kind_loops_batches if attention_dp > 1 else kda_copies)):
            # Layers 1 2, M 3, 4 5 6, M 7, ... 88 89 90, M 91, M 92: the KDA layers of each group, then its MLA layer.
            # One sequence of eight and KernelConfig.layer_peeled_groups_shapes: layers 1 2, M 3 run before the loop
            # and M 92 after it, so no iteration skips a layer's code. Each KDA layer keeps a region of its own (a
            # runtime-true test), so each MLA layer starts a block as in the loop: in one block with the KDA layer
            # before it, its q-down dot gets other MXU contraction splits, another FP32 sum order.
            peeled = kda_copies and (one_sequence or dp2_shape in _config().layer_peeled_groups_shapes)

            def own_region(index, kind):
                @pl.when(communication_workspace.reduction_phase[0] >= 0)
                def run_layer():
                    pool.enter_iteration(index)
                    layer(index, attention_kind=kind)

            if peeled:
                for index in (1, 2):
                    own_region(jnp.int32(index), "kda")
                pool.enter_iteration(jnp.int32(3))
                layer(jnp.int32(3), attention_kind="mla")

            @pool.loop(1 if peeled else 0, 23 if peeled else 24, final=not peeled)
            def layer_group(group):
                first, mla_index = jnp.maximum(1, 4 * group), jnp.minimum(4 * group + 3, 92)

                if peeled:
                    for copy_index in range(3):
                        own_region(4 * group + copy_index, "kda")
                elif kda_copies and verify_shape == (2, 4):
                    @pl.when(group < 23)
                    def kda_copies_of_group():
                        for copy_index in range(3):
                            index = 4 * group + copy_index

                            @pl.when(index >= 1)
                            def kda_copy(index=index):
                                pool.enter_iteration(index)
                                layer(index, attention_kind="kda")
                elif kda_copies:
                    for copy_index in range(3):
                        index = 4 * group + copy_index

                        @pl.when((index >= 1) & (index < mla_index))
                        def kda_copy(index=index):
                            pool.enter_iteration(index)
                            layer(index, attention_kind="kda")
                else:
                    @pool.loop(first, mla_index, final=False)
                    def kda_layer(layer_index):
                        layer(layer_index, attention_kind="kda")

                pool.enter_iteration(mla_index)
                layer(mla_index, attention_kind="mla")
            if peeled:
                pool.enter_iteration(jnp.int32(92))
                layer(jnp.int32(92), attention_kind="mla")
                pool.finished = True
            if pool.report:
                print(pool.timeline(), flush=True)
        elif pool is not None:
            pool.loop(1, layers)(layer)
            if pool.report:
                print(pool.timeline(), flush=True)
        else:
            pl.loop(1, layers)(layer)
        if headroom_pad is not None:
            # Keep the pad live through the whole program (it holds zeros).
            prefix_vmem[0:8, 0:128] += jnp.sum(
                headroom_pad[...].reshape(-1, 8, 128), axis=0
            ).astype(jnp.bfloat16)

        if sequence_parallel_pre_attention:
            final_weight_copies = (
                tpu.make_async_copy(
                    output_residual_ref,
                    attention_residual_vmem,
                    norm_semaphores.at[0],
                ),
                tpu.make_async_copy(
                    final_normalization_ref,
                    attention_norm_vmem,
                    norm_semaphores.at[2],
                ),
            )
            for copy in final_weight_copies:
                copy.start()
            for copy in final_weight_copies:
                copy.wait()

            if attention_dp_ownership:
                final_block_count = (layers - 1) // 12 + 1
                def mix_row(row):
                    values = jnp.concatenate(
                        (block_rows(row, final_block_count), prefix_vmem[row : row + 1]),
                        axis=0,
                    ).astype(jnp.float32)
                    scores = jnp.sum(values * attention_residual_vmem[0], axis=1)
                    scores *= jax.lax.rsqrt(jnp.mean(values * values, axis=1) + eps)
                    return jnp.sum(
                        jax.nn.softmax(scores)[:, None] * values,
                        axis=0, keepdims=True,
                    ).astype(jnp.bfloat16)
                if single_owner:
                    def finish_own_rows(first):
                        assert dp_owned_vmem is not None
                        for local_row in range(own_rows):
                            @pl.when(communication_workspace.reduction_phase[0] >= 0)
                            def store_row(local_row=local_row):
                                dp_owned_vmem[pl.ds(first + local_row, 1)] = mix_row(first + local_row)

                    for_own_rows(finish_own_rows)
                elif blocks_hbm is not None:
                    with_blocks(lambda: store_mixed_rows(mix_row, dp_owned_vmem), stream=_config().blocks_stream)
                else:
                    store_mixed_rows(mix_row, dp_owned_vmem)
                normalize_dp_rows(attention_norm_vmem)
                gather_dp_rows(normalized_vmem)
            else:
                rank = jax.lax.axis_index("tp")
                pair = (rank % 8) // (8 // sp_owners)
                final_block_count = (layers - 1) // 12 + 1
                for owner_pair in owner_indices(pair):
                    @owner_when(pair, owner_pair)
                    def finish_owned_decoder_rows():
                        row_offset = owner_pair * owned_rows
                        row_slice = pl.ds(owner_start(row_offset), owned_rows)

                        def mix_row(local_row):
                            global_row = row_offset + local_row
                            values = jnp.concatenate(
                                (
                                    block_rows(owner_block_row(global_row, local_row), final_block_count),
                                    owner_prefix_row(global_row, row_slice, local_row),
                                ),
                                axis=0,
                            ).astype(jnp.float32)
                            scores = jnp.sum(
                                values * attention_residual_vmem[0], axis=1
                            )
                            scores *= jax.lax.rsqrt(
                                jnp.mean(values * values, axis=1) + eps
                            )
                            return jnp.sum(
                                jax.nn.softmax(scores)[:, None] * values,
                                axis=0,
                                keepdims=True,
                            ).astype(jnp.bfloat16)

                        store_mixed_rows(mix_row, owned_rows_vmem)
                normalize(owned_rows_vmem, attention_norm_vmem)
                _gather_local_pair_rows(
                    owned_rows_vmem,
                    normalized_vmem,
                    communication_workspace.send_semaphores,
                    communication_workspace.receive_semaphores,
                    communication_workspace.shared_local_reduction_vmem,
                    owners=sp_owners,
                )
            def store_output(semaphore):
                copy = tpu.make_async_copy(normalized_vmem, output_ref, semaphore)
                copy.start()
                copy.wait()

            pl.run_scoped(store_output, tpu.SemaphoreType.DMA)
            if not snapshots_in_hbm:
                blocks_output_ref[...] = jnp.zeros(
                    blocks_output_ref.shape, jnp.uint8
                )
            if aux_direct_capture:
                # Every aux layer's rows from each rank that sends this rank its copies.
                def receive_lane_aux_rows(lane=None):
                    aux_receives = aux_copies(aux_output_ref.at[0], lane, arrivals=True)

                    @pl.loop(0, len(aux_hidden_layers))
                    def receive_aux_rows(_):
                        for copy in aux_receives:
                            copy.wait_recv()

                for_aux_lane(receive_lane_aux_rows)
        else:
            def store_output(semaphore):
                copy = tpu.make_async_copy(prefix_vmem, output_ref, semaphore)
                copy.start()
                copy.wait()

            pl.run_scoped(store_output, tpu.SemaphoreType.DMA)
            blocks_output_ref[...] = blocks_vmem[...].astype(jnp.bfloat16)

    args = (
        embedding if embedding_send else prefix,
        embedding,
        *(weights[name] for name in NAMES + EPILOGUE + dense_names),
        *states,
        *((index_cache,) if index_keys else ()),
        *((recurrent_post_states,) if post_inplace else ()),
        *((convolution_post_states,) if conv_inplace else ()),
        *((select_seeds,) if seeded else ()),
    )
    state_row_scalar = (
        jnp.asarray(state_row, jnp.int32).reshape(1)
        if select_state_row
        else jnp.zeros((1,), jnp.int32)
    )
    if embedding_send:
        state_row_scalar = jnp.concatenate(
            (state_row_scalar, jnp.asarray(embedding_owners, jnp.int32).reshape(batch_size)))
    # (With state_slots the inputs are the whole slot arrays; the updated
    # states are per row.)
    state_output_shapes = (
        jax.ShapeDtypeStruct((1 if conv_inplace else batch_size, *states[0].shape[1:]), states[0].dtype),
        jax.ShapeDtypeStruct((1 if post_inplace else batch_size, *states[1].shape[1:]), states[1].dtype),
        jax.ShapeDtypeStruct((batch_size, MLA_LAYERS, cache_handoff_head_count, 256), jnp.bfloat16),
        jax.ShapeDtypeStruct((batch_size, MLA_LAYERS, cache_handoff_head_count, 128), jnp.bfloat16),
    )
    output_shapes = (
        shape(prefix),
        (
            jax.ShapeDtypeStruct((snapshot_tile_rows // 2 or -(-block_rows_held // 2), 16, hidden_size), jnp.bfloat16)
            if snapshots_in_hbm
            else jax.ShapeDtypeStruct((8, 128), jnp.uint8)
            if sequence_parallel_pre_attention
            else jax.ShapeDtypeStruct(
                (batch_size, 8, hidden_size), jnp.bfloat16
            )
        ),
        *state_output_shapes,
        jax.ShapeDtypeStruct(
            (max(1, len(aux_hidden_layers)), batch_size, hidden_size), jnp.bfloat16
        ),
        *(dsa_decode.debug_shapes(group_rows, hidden_size, index_tokens, MLA_LAYERS,
                                  cache_handoff_head_count, 3 * attention_dp) if index_debug else ()),
        *((jax.ShapeDtypeStruct(select_seeds.shape, jnp.int32),) if seeded else ()),
    )
    if _vmem_profile():
        # scratch-tree experiment: HBM wires of the MoE-input and pre-attention gathers (slot payload = a row owner's rows)
        _wire_rows = group_rows_per_pair * hidden_size // 128
        # The halves' pre-attention gather (_gather_pair_halves_hbm) and the column halves' of rows that are not
        # whole 16-row tiles keep the rows' layout.
        attention_wire = ((sp_owners, group_rows_per_pair, hidden_size) if hbm_mixed_by_core or group_rows_per_pair % 16
                          else (sp_owners, _wire_rows, 128))
        output_shapes = (
            *output_shapes,
            jax.ShapeDtypeStruct((4 * attention_dp, group_rows_per_pair, hidden_size), jnp.bfloat16),
            jax.ShapeDtypeStruct(attention_wire, jnp.bfloat16),
        )
    if dcp_query_wires:
        output_shapes = (*output_shapes, jax.ShapeDtypeStruct(
            mla_dcp.query_wire_shape(group_rows, mla_dcp.GROUP, 3 * attention_dp), jnp.uint8))
    pooled_expert_names = (
        ("expert_gu", "expert_gus", "expert_down", "expert_ds")
        if alias_expert_scales
        else ("expert_gu", "expert_down")
    )
    expert_pool_bytes = sum(
        pool_alias.storage_size(
            _expert_slot_shape(local_weights[name].shape, routed_stream), local_weights[name].dtype
        )
        for name in pooled_expert_names
    )
    # Above B64 three slabs keep the arena at the expert slots' size (VMEM).
    dense_slabs = 5 if one_sequence else 4 if batch_size <= 64 else 3
    dense_slab_bytes = (
        max(
            pool_alias.storage_size((1024, weights["dense_gu"].shape[1]), weights["dense_gu"].dtype),
            pool_alias.storage_size((384, hidden_size), weights["dense_down"].dtype),
        )
        if include_layer_zero
        else 0
    )
    pool_layout = _pool_layout(
        pool_weights, routed_stream=routed_stream, alias_expert_scales=alias_expert_scales, pooled=POOLED_WEIGHTS,
        managed=pool_managed, dense_bytes=dense_slabs * dense_slab_bytes,
        index_key_weight_bytes=index_key_weight_bytes, index_region_b_bytes=index_region_b_bytes,
        kda_weights=kda_pool_weights,
    )
    attention_extra, scores_over_output = 0, False
    if index_keys and POOLED_WEIGHTS:
        # An attention allocation at least as long as the indexer views past the MLA output weights.
        def place_views(**options):
            return _dsa_layout(pool_layout, pool_weights, batch_size=group_rows, local_tokens=index_tokens,
                               page_tokens=page_tokens, index_debug=index_debug,
                               index_key_weight_bytes=index_key_weight_bytes, sequence_rows=sequence_rows,
                               attention_dp=attention_dp, allow_overflow=True, **options)

        views = place_views()
        # Attention DP's one-pass views that overflow it put the scorer's over the output projection, whose copy
        # mla_dcp_shards then starts after the select; not with index_debug, whose copy-out reads them after it.
        # Its 128 group rows in passes put their scores there (each pass's selection stays over the weights).
        scores_over_output = (attention_dp > 1 and (select_rows == group_rows or group_rows > 64) and not index_debug
                              and views["region_a_end"] > pool_layout["attention_bytes"])
        if scores_over_output:
            views = place_views(scores_over_output=True)
        attention_extra = max(0, -(-(views["region_a_end"] - pool_layout["attention_bytes"]) // 4096) * 4096)
    if attention_extra:
        pool_layout = _pool_layout(
            pool_weights, routed_stream=routed_stream, alias_expert_scales=alias_expert_scales, pooled=POOLED_WEIGHTS,
            managed=pool_managed, dense_bytes=dense_slabs * dense_slab_bytes, attention_extra=attention_extra,
            index_key_weight_bytes=index_key_weight_bytes, index_region_b_bytes=index_region_b_bytes,
            kda_weights=kda_pool_weights,
        )
    pool_bytes = pool_layout["pool_bytes"]
    if _config().vmem_report:
        def _mib(name, experts=False):
            value = pool_weights[name]
            shape = (4, *value.shape[1:]) if experts else value.shape
            return pool_alias.storage_size(shape, value.dtype) / 2**20
        region_a = {
            "kda": sum(_mib(n) for n in kda_pool_weights),
            "mla": sum(_mib(n) for n in MLA[:2]),
            "experts": sum(_mib(n, True) for n in pooled_expert_names),
        }
        region_b = {
            "mla_extra": sum(_mib(n) for n in MLA_EXTRA_WEIGHTS),
            "moe_prepare": sum(_mib(n) for n in MOE_PREPARE_WEIGHTS),
            "latent_up": _mib("latent_up"),
        }
        print("pool region A (MiB):", {k: round(v, 2) for k, v in region_a.items()}, flush=True)
        if pool_managed:
            print(f"arena (managed region A): {pool_layout['arena_bytes'] / 2**20:.2f} MiB, "
                  f"attention {pool_layout['attention_bytes'] / 2**20:.2f}, dense slabs "
                  f"{dense_slabs * dense_slab_bytes / 2**20:.2f}", flush=True)
        print("pool region B (MiB):", {k: round(v, 2) for k, v in region_b.items()},
              {n: round(_mib(n), 2) for n in (*MLA_EXTRA_WEIGHTS, *MOE_PREPARE_WEIGHTS, "latent_up")}, flush=True)
    assert pool_bytes >= expert_pool_bytes and pool_bytes % 128 == 0
    scratch = (
        tpu.VMEM(
            (-(-block_rows_held // 16) * 16, hidden_size) if attention_dp_ownership else prefix.shape,
            jnp.bfloat16,
        ),
        # Residual snapshots are exact BF16 values. Up to B8: FP32
        # [batch, 8, hidden], no unpack per mix (a two-row allocation for the
        # owned rows miscompiles across loop iterations). Above B8 or with DP
        # row ownership: BF16, two rows per native (16, 128) tile.
        (tpu.VMEM((16, 128), jnp.bfloat16) if snapshots_in_hbm else tpu.VMEM(
            (snapshot_tile_rows // 2, 16, hidden_size) if snapshot_tile_rows
            else (-(-block_rows_held // 2), 16, hidden_size) if blocks_block_major else (batch_size, 8, hidden_size),
            jnp.bfloat16 if blocks_block_major else jnp.float32,
        )),
        tpu.VMEM(prefix.shape, jnp.bfloat16),
        *(
            (tpu.VMEM((16, 128), jnp.bfloat16), tpu.VMEM((16, 128), jnp.bfloat16))
            if compact_outputs
            else (tpu.VMEM(prefix.shape, jnp.bfloat16), tpu.VMEM(prefix.shape, jnp.bfloat16))
        ),
        *(tpu.VMEM((1, hidden_size), weights[name].dtype) for name in NORMS),
        # With the router in the arena this persistent slot is a stub.
        tpu.VMEM((8, 128) if pool_managed else (1, hidden_size, 512), jnp.bfloat16),
        tpu.SemaphoreType.DMA((2,)),
        tpu.VMEM((pool_bytes // 128, 128), jnp.uint8),
        tpu.SemaphoreType.DMA((6,)),
        # The norms, then the MoE prepare weights (moe_prepare_weights).
        tpu.SemaphoreType.DMA((4 + len(MOE_PREPARE_WEIGHTS),) if POOLED_WEIGHTS else (4,)),
        *(tpu.VMEM(local_weights[name].shape, local_weights[name].dtype) for name in KDA[4:]),
        *(
            (
                tpu.VMEM((batch_size, *states[0].shape[2:]), states[0].dtype),
                tpu.VMEM((batch_size, *states[1].shape[2:]), states[1].dtype),
            )
            if persist_kda_state
            else (
                tpu.VMEM((1,), jnp.uint8),
                tpu.VMEM((1,), jnp.uint8),
            )
        ),
        tpu.SemaphoreType.DMA((6,)),
        *(
            tpu.VMEM((2, *local_weights[name].shape), local_weights[name].dtype)
            for name in ("m_qnorm", "m_knorm", "router_bias", "latent_norm")
        ),
        tpu.SemaphoreType.DMA((2, 4)),
        tpu.VMEM(
            (owned_rows, hidden_size)
            if attention_token_scatter
            else (1,),
            jnp.bfloat16,
        ),
        # The aux capture's copy; with aux_direct_capture also _aux_rows_copies' (send, receive, own).
        tpu.SemaphoreType.DMA((4 if aux_direct_capture else 1,)),
        tpu.SemaphoreType.DMA((dense_slabs,)),
        tpu.SemaphoreType.DMA((_stream_semaphore_count(
            {**stream_config, "k_projection": kda_overflow_ring} if kda_region_b_slots else stream_config),)),
        *(
            (
                # Attention DP: the group's attention input rows, each shard's
                # gated attention output, the group rows' positions, and the
                # MLA latents shared by the shards.
                # scratch-tree experiment (VAR_GROUP_ALIAS): the group's attention input lives in the first rows of `normalized`
                tpu.VMEM((8, 128), jnp.bfloat16) if _vmem_profile()
                else tpu.VMEM((group_rows, hidden_size), jnp.bfloat16),
                # scratch-tree experiment (VAR_ATTN_SCOPED): dp_attended and dp_compressed live in a scope around the attention phase
                (tpu.VMEM((8, 128), jnp.bfloat16) if _vmem_profile() else tpu.VMEM((attention_dp, group_rows, 384), jnp.bfloat16)),
                tpu.SMEM((group_rows,), jnp.int32),
                tpu.VMEM((group_rows, 1536), jnp.bfloat16),
                (tpu.VMEM((8, 128), jnp.bfloat16) if _vmem_profile() else tpu.VMEM((group_rows, 640), jnp.bfloat16)),
            )
            if attention_dp > 1
            else ()
        ),
        # DCP: buffers group peers' remote copies land in.
        *mla_dcp.persistent_scratch(group_rows, heads=3 * attention_dp,
                                    cache_dtype=states[2].dtype, sequence_rows=sequence_rows,
                                    query_relay=_query_relay(index_keys, group_rows, sequence_rows),
                                    combine_columns=_combine_columns(index_keys, group_rows, sequence_rows,
                                                                     states[2].dtype),
                                    four_slots=(_four_ring_slots(index_keys, group_rows, sequence_rows)
                                                and (group_rows // sequence_rows, sequence_rows)
                                                not in _config().dcp_host_combine_shapes),
                                    gathered=index_gather, query_wires=dcp_query_wires,
                                    double_send=bool(index_keys) and _dp2_chunked_shape(group_rows, sequence_rows)
                                    in _config().dcp_double_send_shapes),
        # Kimi-K3.1: the select's inboxes and at chunked batches the index fields', which peers write.
        *dsa_persistent,
        *communication_scratch(
            batch_size, attention_dp, single_owner, dp2_shape in IN_STREAM_ROUTED_TAIL_SHAPES,
            dp2_shape in IN_STREAM_TAIL_BY_UNITS_SHAPES,
        )[:-1],
        tpu.VMEM((batch_size, 4096), jnp.bfloat16),
        *projection_staging_scratch(
            batch_size, attention_dp, single_owner,
            own_rows=0 if own_attention_split is None else max(own_attention_split, dp_held_rows - own_attention_split),
            row_parts=output_row_parts),
        *(() if routed_send_on_staging else routed_send_scratch(batch_size)),
        *((tpu.SemaphoreType.REGULAR((3,)),) if moe_routed_reduce_scatter else ()),
        *((tpu.SemaphoreType.DMA((2, ROUTED_TAIL_MAX_GROUPS)), tpu.SemaphoreType.REGULAR((ROUTED_TAIL_MAX_GROUPS + 1,)))
          if routed_tail_by_groups else ()),
        # The HBM-wire MoE-input gather swaps wire slot s on pair receive s (s = 0, the own rows' slot, is the shared receive);
        # its forwards from peer rank ^ 2k land on pair receive 4 * DP + k - 1, then come the other groups' column chunks.
        # The pair-split rows-as-ready gather (_dp_moe_row_pieces_in_out) lands its sends and forwards on the same slots.
        *((tpu.SemaphoreType.DMA((1,)), tpu.SemaphoreType.DMA((
            4 * attention_dp + 3 + (attention_dp - 1) * MOE_GATHER_CROSS_CHUNKS if _vmem_profile()
            else 4 * attention_dp + 3 if pair_split_pieces else 1,)))
          if pair_semaphores_held else ()),
        *((tpu.SemaphoreType.REGULAR,) if pair_ready_held else ()),
        # (Plain single-owner batches use only the chunks' pairs.)
        *((tpu.SemaphoreType.DMA((2 * output_row_chunks,)),) if output_by_core or output_row_chunks > 1 else ()),
        *((tpu.SemaphoreType.DMA((2, output_part_semaphore_count)),) if output_part_semaphore_count else ()),
        # The own-row reduction's later row parts: reduce-scatter send, receive, host send, receive (_OwnRowPartsReduction).
        *((tpu.SemaphoreType.DMA((4 * (output_row_parts - 1),)),) if output_row_parts > 1 else ()),
        # Four 7168-element BF16 wires, padded to 64 BF16 transport rows.
        # Private storage (see B4_ATTENTION_GATHER).
        *((tpu.VMEM((4, 32, 128), jnp.float32),)
          if b4_attention_gather else ()),
        *((tpu.VMEM((2, _pair_lane_rows(batch_size), 128), jnp.float32),) if (_vmem_profile() and (not _vmem_profile())) else ()),
        # Each held row's snapshots' reciprocal RMS, broadcast across lanes.
        *((tpu.VMEM((block_rows_held, 8, 128), jnp.float32),) if cached_block_rms else ()),
        # Each eight held rows' snapshot block scores, block i in lane i (store_block_scores).
        *((tpu.VMEM((block_score_tiles, 8, 128), jnp.float32),) if block_score_tiles else ()),
        # The next layer's attn_res and its copy's semaphore (next_mixture_scores).
        *((tpu.VMEM((1, hidden_size), weights["attn_res"].dtype), tpu.SemaphoreType.DMA((1,)))
          if next_mixture_scores else ()),
        # The held rows' router scores, every block's routes and their semaphores (route_in_gather, _HeldRowRoutes; with
        # pair_ready_held two more for the MoE-input gather's own-row halves: own_rows_semaphores of _dp_moe_row_pieces and
        # _dp_moe_row_pieces_in_out).
        *((tpu.VMEM((group_rows_per_pair, 1024), jnp.float32),
           tpu.VMEM((batch_size // group_rows_per_pair, group_rows_per_pair, 128), jnp.float32),
           tpu.SemaphoreType.DMA((6 if pair_ready_held else 4,)))
          if route_in_gather else ()),
        # Diagnostic: vmem_pad_kb reserves unused VMEM to probe headroom.
        *(
            (tpu.VMEM((_config().vmem_pad_kb * 2, 128), jnp.float32),)
            if _config().vmem_pad_kb
            else ()
        ),
    )
    scratch_names = (
        "prefix", "blocks", "normalized", "attention", "mixture", *NORMS,
        "router", "router_semaphores", "projection_expert_pool", "pool_semaphores",
        "norm_semaphores", *KDA[4:], "kda_history", "kda_state", "auxiliary_semaphores",
        "m_qnorm", "m_knorm", "router_bias", "latent_norm", "metadata_semaphores",
        "owned_rows", "aux_semaphore", "dense_semaphores", "stream_semaphores",
        *(
            ("dp_group_input", "dp_attended", "dp_group_positions", "dp_query_latent", "dp_compressed")
            if attention_dp > 1
            else ()
        ),
        *mla_dcp.PERSISTENT_NAMES,
        *dsa_names,
        "shared_local_reduction",
        "expert_local_reduction", "shared_host_reduction", "expert_host_reduction",
        "attention_features", "attention_output", "send_semaphores",
        "receive_semaphores", "reduction_phase", "latent_gather",
        *(("projection_staging", *(() if routed_send_on_staging else ("routed_send",))) if batch_size > 32 else ()),
        *(("routed_consumed",) if moe_routed_reduce_scatter else ()),
        *(("routed_group_receives", "routed_group_consumed") if routed_tail_by_groups else ()),
        *(("pair_send_semaphore", "pair_receive_semaphore") if pair_semaphores_held else ()),
        *(("pair_ready",) if pair_ready_held else ()),
        *(("output_pair_semaphores",) if output_by_core or output_row_chunks > 1 else ()),
        *(("output_part_semaphores",) if output_part_semaphore_count or output_row_parts > 1 else ()),
        *(("attention_gather",) if b4_attention_gather else ()),
        *(("pair_lanes",) if (_vmem_profile() and (not _vmem_profile())) else ()),
        *(("block_rms",) if cached_block_rms else ()),
        *(("block_scores",) if block_score_tiles else ()),
        *(("next_attn_res", "next_attn_res_semaphore") if next_mixture_scores else ()),
        *(("held_route_scores", "held_routes", "held_route_semaphores") if route_in_gather else ()),
        "headroom_pad",
    )
    persistent = [
        *(() if snapshots_in_hbm else (("output window 1", tpu.VMEM(output_shapes[1].shape, output_shapes[1].dtype)),)),  # the snapshots' HBM home
        *zip(scratch_names, scratch),
    ]
    # Attention DP projects the group's rows (after the MLA workspace).
    projection_reduction = (
        "output-projection reduction",
        tpu.VMEM((group_rows, 8192), jnp.float32) if attention_dp > 1
        else tpu.VMEM((batch_size, 3584 if batch_size > 32 else 8192), jnp.float32),
    )
    regions = {
        "MLA": (
            [
                ("new-key handoff", tpu.VMEM((batch_size, cache_handoff_head_count, 256), jnp.bfloat16)),
                ("new-value handoff", tpu.VMEM((batch_size, cache_handoff_head_count, 128), jnp.bfloat16)),
                *zip(
                    (
                        *(() if POOLED_WEIGHTS else MLA[2:6]),
                        "key cache tiles", "value cache tiles", "cache semaphores",
                        "query", "output gate values", "new key", "new value",
                        "softmax maximum", "softmax denominator", "accumulator",
                        *mla_dcp.SCOPED_NAMES,
                        *(dsa_decode.SCOPED_NAMES + dsa_select.SCOPED_NAMES if index_keys else ()),
                        *(dsa_gather.SCOPED_NAMES if index_gather else ()),
                        *(mla_dcp.HOST_COMBINE_NAMES if host_combine_count else ()),
                    ),
                    mla_scoped_scratch,
                    strict=True,
                ),
            ],
            [
                *([] if attention_dp > 1 else [[projection_reduction]]),
                [("new-row hand-out semaphores", tpu.SemaphoreType.DMA((2,)))],
            ],
        ),
        **({"DP projection": ([projection_reduction], [])} if attention_dp > 1 else {}),
        "KDA": (
            []
            if persist_kda_state
            else [
                ("kda history chunks", tpu.VMEM((kda_state_buffer_count, kda_row_chunk, *states[0].shape[2:]), states[0].dtype)),
                ("kda state chunks", tpu.VMEM((kda_state_buffer_count, kda_row_chunk, *states[1].shape[2:]), states[1].dtype)),
                *(("kda projection ahead", scratch) for scratch in kda_ahead_scratch),
            ]
            if stream_kda_state
            else [
                ("kda history", tpu.VMEM((batch_size, *states[0].shape[2:]), states[0].dtype)),
                ("kda state", tpu.VMEM((batch_size, *states[1].shape[2:]), states[1].dtype)),
            ],
            [[
                projection_reduction,
                *(
                    (
                        ("DP staged projection", tpu.VMEM((group_rows // kda_row_chunk, kda_row_chunk, 1664), jnp.bfloat16)),
                        ("DP staged recurrence gate", tpu.VMEM((group_rows // kda_row_chunk, kda_row_chunk, 384), jnp.bfloat16)),
                        ("DP staged output gate", tpu.VMEM((group_rows, 384), jnp.bfloat16)),
                    )
                    if attention_dp > 1 and group_rows > 8
                    else ()
                ),
                *(
                    (("chunked attended", tpu.VMEM((batch_size, 3, 128), jnp.float32)),)
                    if batch_size > 8
                    else ()
                ),
            ]],
        ),
        "MoE": (
            list(
                zip(
                    (
                        *(() if POOLED_WEIGHTS else ("latent_up",)),
                        "latent-up semaphore", "expert semaphores",
                        *(() if alias_expert_scales else ("gate/up scale slots", "down scale slots")),
                        "selected experts", "selected probabilities", "local route counts",
                        "probability totals", "routing scores", "shared outputs",
                        "routed outputs", "gate/up accumulator", "down accumulator",
                        "processed routes", "compact source 1", "compact source 2",
                        "shared send semaphores", "shared receive semaphores",
                        "output transport", "output send semaphores",
                        "output receive semaphores", "latent send semaphores",
                        "latent receive semaphores",
                        *(("routing selection source", "routing selections") if shard_routing else ()),
                    ),
                    moe_scoped_scratch,
                    strict=True,
                )
            ),
            []
            if POOLED_WEIGHTS
            else [[
                (name, tpu.VMEM(local_weights[name].shape, local_weights[name].dtype))
                for name in MOE_PREPARE_WEIGHTS
            ]],
        ),
    }
    if include_layer_zero and batch_size > 8:
        regions["dense layer 0"] = (
            [
                ("gate/up accumulator", tpu.VMEM((batch_size, weights["dense_gu"].shape[1]), jnp.float32)),
                ("down accumulator", tpu.VMEM((batch_size, hidden_size), jnp.float32)),
            ],
            [],
        )
    vmem_report, vmem_peak = _vmem_budget(persistent, regions)
    if pool_managed:
        # Grow the arena, all or nothing, into VMEM above the spill reserve so
        # the next layer's attention projections and router (queued together
        # once the experts finish) fit without waiting for a release.
        # TODO: derive the demand from a dry-run trace of the requests.
        demand = pool_layout["attention_bytes"] + pool_alias.storage_size(
            (1, hidden_size, 512), jnp.dtype(jnp.bfloat16)
        )
        shortfall = max(0, -(-(demand - pool_layout["arena_bytes"]) // 4096) * 4096)
        available = (VMEM_LIMIT_BYTES - VMEM_SPILL_RESERVE_BYTES - vmem_peak) // 4096 * 4096
        # B128's and the 96-row verify's register spills exceed the reserve, as
        # do plain B96's with the column-form combine: their arenas do not grow.
        grows = batch_size < 128 and not (sequence_rows > 1 and batch_size > 64) and not (
            batch_size in (80, 96) and _combine_columns(index_keys, group_rows, sequence_rows, states[2].dtype)
        )
        spare = shortfall if shortfall <= available and grows else 0
        if spare > 0:
            pool_layout = _pool_layout(
                pool_weights, routed_stream=routed_stream, alias_expert_scales=alias_expert_scales, pooled=POOLED_WEIGHTS,
                managed=True, dense_bytes=dense_slabs * dense_slab_bytes, arena_extra=spare,
                attention_extra=attention_extra,
                index_key_weight_bytes=index_key_weight_bytes, index_region_b_bytes=index_region_b_bytes,
                kda_weights=kda_pool_weights,
            )
            pool_bytes = pool_layout["pool_bytes"]
            pool_spec = tpu.VMEM((pool_bytes // 128, 128), jnp.uint8)
            index = scratch_names.index("projection_expert_pool")
            scratch = (*scratch[:index], pool_spec, *scratch[index + 1 :])
            persistent = [
                (name, pool_spec if name == "projection_expert_pool" else spec)
                for name, spec in persistent
            ]
            vmem_report, vmem_peak = _vmem_budget(persistent, regions)
        if _config().vmem_report:
            print(f"arena with spare VMEM: {pool_layout['arena_bytes'] / 2**20:.2f} MiB", flush=True)
    if kda_region_b_slots and (
            kda_region_b_slots * kda_input_slot_bytes > pool_layout["pool_bytes"] - pool_layout["latent_up"]):
        raise ValueError(f"KDA_REGION_B_SLOTS: {kda_region_b_slots} input-projection slots exceed pool region B")
    dsa_layout = None
    if index_keys:  # after the arena's last growth: region B moves with it
        dsa_layout = _dsa_layout(pool_layout, pool_weights, batch_size=group_rows, local_tokens=index_tokens,
                                 page_tokens=page_tokens, index_debug=index_debug,
                                 index_key_weight_bytes=index_key_weight_bytes, sequence_rows=sequence_rows,
                                 attention_dp=attention_dp, scores_over_output=scores_over_output)
    if _config().vmem_report:
        print(f"VMEM plan, batch {batch_size}:\n{vmem_report}", flush=True)
    if vmem_peak > VMEM_LIMIT_BYTES:
        raise ValueError(f"The decoder's static VMEM plan exceeds the limit:\n{vmem_report}")
    if vmem_peak + VMEM_SPILL_RESERVE_BYTES > VMEM_LIMIT_BYTES:
        import warnings

        warnings.warn(
            f"The decoder's VMEM plan leaves less than the spill reserve:\n{vmem_report}",
            stacklevel=2,
        )
    _outputs = pl.pallas_call(
        body,
        name="kimi_decoder_stack",
        out_shape=output_shapes,
        input_output_aliases={},
        grid_spec=tpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=3 + int(slot_reads) + carried + int(live_rows is not None) + post_sourced,
            in_specs=[
                pl.BlockSpec(memory_space=tpu.HBM) for _ in range(len(args) - seeded)
            ] + [pl.BlockSpec(memory_space=tpu.VMEM)] * seeded,
            out_specs=[
                pl.BlockSpec(memory_space=tpu.HBM),
                pl.BlockSpec(memory_space=tpu.HBM if snapshots_in_hbm else tpu.VMEM),
                *(pl.BlockSpec(memory_space=tpu.HBM) for _ in range(5 + debug_count)),
                *((pl.BlockSpec(memory_space=tpu.VMEM),) * seeded),
                *((pl.BlockSpec(memory_space=tpu.HBM),) * 2 if _vmem_profile() else ()),
                *((pl.BlockSpec(memory_space=tpu.HBM),) if dcp_query_wires else ()),
            ],
            scratch_shapes=scratch,
        ),
        compiler_params=tpu.CompilerParams(
            collective_id=21,
            vmem_limit_bytes=_config().vmem_limit_mb * 1024**2,
            disable_bounds_checks=not _config().bounds_checks,
            shape_invariant_numerics=True,
            **({"internal_scratch_in_bytes": _config().internal_scratch_kb * 1024} if _config().internal_scratch_kb else {}),
        ),
    )(
        positions,
        state_row_scalar,
        jnp.asarray(block_tables, jnp.int32).reshape(-1),
        *((jnp.asarray(state_slots, jnp.int32).reshape(batch_size),) if slot_reads else ()),
        *((jnp.asarray(carried_sources, jnp.int32).reshape(batch_size),) if carried else ()),
        *((jnp.asarray(live_rows, jnp.int32).reshape(batch_size),) if live_rows is not None else ()),
        *((jnp.asarray(recurrent_post_sources, jnp.int32),) if post_sourced else ()),
        *args,
    )
    hbm_scratch_outputs = (2 if _vmem_profile() else 0) + int(dcp_query_wires)
    return _outputs[:len(_outputs) - hbm_scratch_outputs]




def decode_local(
    weights,
    states,
    tokens: TensorLike,  # [batch_size]
    positions: TensorLike,  # [batch_size]
    *,
    batch_size: int,
    layers: int = 93,
    eps: float = 1e-5,
    residual_reduction_order: Literal["reference", "row", "relaxed"] = "reference",
    mla_cache_batch_tile_size: int | None = None,
    alias_expert_scales: bool = False,
    attention_token_scatter: bool = False,
    moe_routed_reduce_scatter: bool = False,
    moe_token_scatter_output: bool = False,
    sequence_parallel_pre_attention: bool = False,
    gate_first_kda_projection: bool | None = None,
    batched_decoder_boundaries: bool | None = None,
    sequence_rows: int = 1,
    aux_hidden_layers: tuple[int, ...] = (),
    aux_capture: Literal["layer", "attention", "mixture_input"] = "layer",
    state_row=None,
    attention_dp: int = 1,
    attention_projection_schedule: Literal["default", "mla_up_double"] = "default",
    mla_commit_tile_size: int | None = None,
    sequence_parallel_size: int = 4,
    block_tables=None,
    dcp_pool_map: tuple[int, ...] | None = None,
    dcp_owner_table: tuple[int, ...] | None = None,
    state_slots=None,
    live_rows=None,
    index_cache=None,
    index_debug: bool = False,
    select_seeds=None,
    recurrent_post_states=None,
    carried_sources=None,
    recurrent_post_sources=None,
    convolution_post_states=None,
    stacked_norms: tuple[tuple[str, ...], ...] = (),
):
    """Decode one native batch tile with local TP32 weights and caches.

    ``states`` is ``(conv, recurrent, *pools)`` over vLLM's unified-pool
    tensors ``[blocks, 128, 2, 640]`` (read in place, never written here),
    MLA layer ``m`` in ``pools[dcp_pool_map[m]]``, ``block_tables`` (``[batch_size,
    pages]`` int32) the rows' tables, ``dcp_owner_table`` (mesh position ->
    page owner index, e.g. vLLM TP rank) which pages each rank holds. The
    returned states are ``(conv, recurrent, new_keys, new_values)``: each
    row's new latent for every MLA layer (``[batch, 24, H, 256]`` / ``[batch,
    24, H, 128]``), for ``paged.commit_latent_rows`` to commit.
    ``index_cache`` / ``index_debug`` / ``select_seeds``: Kimi-K3.1's, see :func:`stack`; the
    check outputs follow ``new_values`` in the states, then the seeds the selects leave.
    ``recurrent_post_states``, ``convolution_post_states``: see :func:`stack`; the returned
    states are then those buffers. ``carried_sources``, ``recurrent_post_sources``,
    ``stacked_norms``: see :func:`stack`.

    Layer zero (its KDA and dense MLP) runs inside the fused stack after the
    XLA embedding gather. ``state_row`` (int32 scalar, requires
    ``sequence_rows == batch_size``) names the row of the KDA input states
    to start the sequence from, replacing a pre-selected state copy.

    ``sequence_rows`` groups consecutive rows into one sequence of consecutive
    tokens (speculative verification): KDA and MLA states lead with rows and
    sequences respectively, every row's KDA post-state is returned, and MLA
    pools receive all rows. ``aux_hidden_layers`` additionally returns the
    residual stream entering those layers as ``[len, batch, hidden]``.
    """
    if gate_first_kda_projection is False:
        raise ValueError("The clean decoder always uses the split KDA gate projection")
    gate_first_kda_projection = True
    if batched_decoder_boundaries is None:
        # The embedding gather, the dense MLP and (sequence-parallel) lm_head
        # run on the whole tile instead of row by row; the collectives then
        # carry batch-sized payloads, so the results differ from the per-row
        # path at the ULP level.
        batched_decoder_boundaries = batch_size in SCATTER_BATCHES or attention_dp > 1
    if not 1 <= batch_size <= MAX_BATCH:
        raise ValueError(f"The native decoder supports batch sizes from 1 to {MAX_BATCH}")
    aux_hidden_layers = tuple(aux_hidden_layers)

    rank = jax.lax.axis_index("tp")
    vocabulary = weights["embedding"].shape[0]

    embedding_owners = None
    if index_cache is not None and (mla_dcp.one_sequence_of_eight(batch_size, sequence_rows) or (
            (batch_size, sequence_rows) in EMBEDDING_OWNER_SHAPES and _config().attention_dp == 1)):
        # The stack takes each row from its owner: zero rows elsewhere (signed zeros cleared, as the TP sum clears
        # them), BF16 column halves packed in 32-bit words.
        local_ids = tokens - rank * vocabulary
        local_embeddings = weights["embedding"][jnp.clip(local_ids, 0, vocabulary - 1)]
        local_embeddings = jnp.where(
            ((local_ids >= 0) & (local_ids < vocabulary))[:, None] & (local_embeddings != 0),
            local_embeddings,
            jnp.zeros((), local_embeddings.dtype),
        )
        bits = jax.lax.bitcast_convert_type(local_embeddings, jnp.uint16).astype(jnp.uint32)
        half = bits.shape[1] // 2
        embedding = (bits[:, half:] << 16) | bits[:, :half]
        embedding_owners = jnp.clip(tokens // vocabulary, 0, 31)
    elif batched_decoder_boundaries:
        # Each row is nonzero on one rank only, so a BF16 sum is exact and gives the FP32 sum's bits (-0 too).
        sum_dtype = (jnp.bfloat16 if attention_dp == 2 and sequence_rows > 1
                     and (batch_size // sequence_rows, sequence_rows) in _config().embedding_bf16_sum_shapes
                     else jnp.float32)
        local_ids = tokens - rank * vocabulary
        local_embeddings = weights["embedding"][
            jnp.clip(local_ids, 0, vocabulary - 1)
        ]
        embedding = kimi.tp_sum(
            jnp.where(
                ((local_ids >= 0) & (local_ids < vocabulary))[:, None],
                local_embeddings.astype(sum_dtype),
                0,
            )
        ).astype(jnp.bfloat16)

    else:
        # Per-row embedding gather and TP sum (see batched_decoder_boundaries).
        def prepare_first_layer_row(_, token):
            local_id = token - rank * vocabulary
            embedding_row = weights["embedding"][
                jnp.clip(local_id, 0, vocabulary - 1)
            ][None]
            embedding_row = kimi.tp_sum(
                jnp.where(
                    (local_id >= 0) & (local_id < vocabulary),
                    embedding_row.astype(jnp.float32),
                    0,
                )
            ).astype(jnp.bfloat16)
            return (), embedding_row[0]

        _, embedding = jax.lax.scan(
            prepare_first_layer_row, (), tokens
        )
    if state_row is not None and sequence_rows != batch_size:
        raise ValueError("state_row needs one sequence per tile")
    # Layer zero runs inside the fused stack and starts from the embedding.
    prefix = embedding
    convolution_states, recurrent_states = states[:2]
    cache_states = tuple(states[2:])
    call = functools.partial(
        stack,
        prefix,
        embedding,
        weights,
        (
            convolution_states,
            recurrent_states,
            *cache_states,
        ),
        positions,
        batch_size=batch_size,
        layers=layers,
        eps=eps,
        residual_reduction_order=residual_reduction_order,
        mla_cache_batch_tile_size=mla_cache_batch_tile_size,
        alias_expert_scales=alias_expert_scales,
        attention_token_scatter=attention_token_scatter,
        moe_token_scatter_output=moe_token_scatter_output,
        moe_routed_reduce_scatter=moe_routed_reduce_scatter,
        sequence_parallel_pre_attention=sequence_parallel_pre_attention,
        gate_first_kda_projection=gate_first_kda_projection,
        sequence_rows=sequence_rows,
        aux_hidden_layers=aux_hidden_layers,
        aux_capture=aux_capture,
        include_layer_zero=True,
        state_row=state_row,
        attention_dp=attention_dp,
        attention_projection_schedule=attention_projection_schedule,
        mla_commit_tile_size=mla_commit_tile_size,
        sequence_parallel_size=sequence_parallel_size,
        block_tables=block_tables,
        dcp_pool_map=dcp_pool_map,
        dcp_owner_table=dcp_owner_table,
        state_slots=state_slots,
        live_rows=live_rows,
        index_cache=index_cache,
        index_debug=index_debug,
        embedding_owners=embedding_owners,
        select_seeds=select_seeds,
        recurrent_post_states=recurrent_post_states,
        carried_sources=carried_sources,
        recurrent_post_sources=recurrent_post_sources,
        convolution_post_states=convolution_post_states,
        stacked_norms=stacked_norms,
    )
    capped = page_tokens = 0
    if index_cache is not None and not index_debug:
        page_tokens, local_tokens = _table_tokens(block_tables, cache_states[0])
        capped = dsa_decode.capped_tokens(batch_size // attention_dp, local_tokens, page_tokens, sequence_rows)
    if capped:
        # The predicate reads every row's position, so every rank runs the same kernel.
        fits = dsa_decode.fits_capped(positions, capped, page_tokens, mla_dcp.GROUP)
        outputs = jax.lax.cond(fits, lambda: call(index_tokens=capped), call)
    else:
        outputs = call()
    (
        prefix,
        blocks,
        convolution_states,
        recurrent_states,
        new_keys,
        new_values,
        aux_hidden,
        *index_debug_outputs,
    ) = outputs
    if recurrent_post_states is not None:  # the stack wrote them there
        recurrent_states = recurrent_post_states
    if convolution_post_states is not None:
        convolution_states = convolution_post_states

    if sequence_parallel_pre_attention and batched_decoder_boundaries:
        logits = jnp.dot(
            prefix, weights["lm_head"], preferred_element_type=jnp.float32
        )
    elif sequence_parallel_pre_attention:
        def project_decoder_row(_, hidden_row):
            logits_row = jnp.dot(
                hidden_row[None],
                weights["lm_head"],
                preferred_element_type=jnp.float32,
            )
            return (), logits_row[0]

        _, logits = jax.lax.scan(project_decoder_row, (), prefix)
    else:
        active_block_count = (layers - 1) // 12 + 1

        def finish_decoder(_, inputs):
            prefix_row, block_rows = inputs
            hidden_row = kimi.attention_residual(
                prefix_row,
                block_rows[:active_block_count],
                weights["output_res"][0],
                eps,
            )[None]
            hidden_row = kimi.rms(hidden_row, weights["final_norm"], eps)
            logits_row = jnp.dot(
                hidden_row,
                weights["lm_head"],
                preferred_element_type=jnp.float32,
            )
            return (), logits_row[0]

        _, logits = jax.lax.scan(finish_decoder, (), (prefix, blocks))
    new_states = (
        convolution_states,
        recurrent_states,
        new_keys,
        new_values,
        *index_debug_outputs,
    )
    if aux_hidden_layers:
        return logits[None], aux_hidden, new_states
    return logits[None], new_states
