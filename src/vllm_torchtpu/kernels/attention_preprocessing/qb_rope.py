# SPDX-License-Identifier: Apache-2.0
"""Q-B projection and interleaved RoPE for integration into the model.

RoPE input is the per-step
``[tokens, rotary_dim]`` row block from ``rope_gather.gather_rows`` (packed
``[cos | sin]``), shared by every layer of the forward step.

Each token tile's rows are read and lane-expanded once, in the first head
window, alongside the qr quantization; later windows reuse the expanded
coefficients from VMEM.

Every block size comes from a ``QBRopeConfig`` (tuning table or
``default_config``). The FP8 qr encoding and RoPE coefficients of a whole
token segment stay resident in VMEM, so long inputs run as several segments,
each writing its rows of one aliased output. Small single-tile calls can read
their first head pairs from an XLA-staged VMEM copy (``head``) instead of
streaming them. ``fused_qb_rope_pair`` splits a decode call's heads between
the two TensorCores of a chip.
"""

import dataclasses
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.attention_preprocessing import rope_gather
from vllm_torchtpu.kernels.attention_preprocessing.rope_gather import (
    _LANE,
    _lane_gather,
    _quantize_rows,
)
from vllm_torchtpu.kernels.attention_preprocessing.tuned_block_sizes import (
    QB_RESIDENT_HEAD_PAIRS,
    QB_ROPE_TUNING,
    RESIDENT_WEIGHT_MAX_TOKENS,
    QBRopeConfig,
)
from vllm_torchtpu.kernels.collectives.util import chip_mate

# The resident FP8 qr encoding has (32, 128) tiles: every dynamic row offset
# stored into it (token tiles, quantization fragments) must be a multiple of 32.
_ROW_ALIGN = 32
_BF16_ROW_TILE = 16  # rows of one BF16 (16, 128) tile
# Rows of one matmul. Two dots per 512-row tile schedule slightly tighter than
# one; each row's products do not depend on the split.
_DOT_ROWS = 256
# Headroom over the ``vmem_bytes`` estimate when the call asks only for what it
# needs (as in qa_rope).
_VMEM_MARGIN = 8 * 1024 * 1024
# Register spill area of the unrolled pair pipeline, outside the estimate's
# buffers (the compiler asked for 2.2 MiB more than them at 6144 tokens).
_SPILL_BYTES = 7 * 512 * 1024


def _qb_rope_kernel(
    *refs,
    head_dim,
    tb,
    pairs,
    windows,
    tiles,
    quant_fragment,
    post_fragment,
    token_offset,
    aliased,
    last_rows,
    real_rows,
    resident_head,
):
    qr_ref, weight_hbm, scale_ref, rope_rows_ref, *refs = refs
    head_ref = None
    if resident_head:
        head_ref, *refs = refs
    if aliased:
        refs = refs[1:]  # the aliased input is read and written as the output
    (
        out_hbm,
        encoded_ref,
        row_scale_ref,
        coeff_ref,
        even_ref,
        odd_ref,
        obuf_ref,
        sems,
        weight_ref,
        weight_sems,
        *row_pads,
    ) = refs
    window, tile = pl.program_id(0), pl.program_id(1)
    slots = obuf_ref.shape[0]
    step = window * tiles + tile
    last = windows * tiles * pairs - 1
    tail_start = head_dim - _LANE
    out_words = out_hbm.bitcast(jnp.uint32)  # [tokens, heads/2, head_dim]
    token_start = pl.multiple_of(tile * tb, tb)  # within this segment
    products = (even_ref, odd_ref)
    dot_rows = _DOT_ROWS if tb % _DOT_ROWS == 0 else tb

    def weight_copy(w, pair):
        """Head pair ``pair`` of window ``w`` into half ``w % 2`` of the buffer."""
        columns = pl.ds(
            pl.multiple_of((w * pairs + pair) * 2 * head_dim, 2 * head_dim),
            2 * head_dim,
        )
        return pltpu.make_async_copy(
            weight_hbm.at[:, columns],
            weight_ref.at[w % 2, pair],
            weight_sems.at[w % 2, pair],
        )

    # Weights stream per head pair on their own DMA priority, so row loads and
    # output copies (priority 0) never queue behind them. Window 0 is issued
    # up front (past the pairs the resident head holds); window w+1 is issued
    # during window w's first tile.
    head_pairs = 0 if head_ref is None else head_ref.shape[1] // (2 * head_dim)
    assert head_ref is None or tiles == 1  # only a one-tile call reads a head

    @pl.when(step == 0)
    def prologue():
        def issue(pair, _):
            weight_copy(0, pair).start(priority=1)

        jax.lax.fori_loop(head_pairs, pairs, issue, None)

    @pl.when(window == 0)
    def prepare_rows():
        qr_rows, rope_rows = qr_ref, rope_rows_ref
        if real_rows is not None:
            # The tile's rows past the real tokens are zero, as the wrapper's
            # pad would make them.
            qr_rows, rope_rows = row_pads
            for pad_ref, src_ref in ((qr_rows, qr_ref), (rope_rows, rope_rows_ref)):
                pad_ref[:real_rows, :] = src_ref[...]
                pad_ref[real_rows:, :] = jnp.zeros(
                    (tb - real_rows, pad_ref.shape[1]), pad_ref.dtype
                )

        def quantize_fragment(fragment, _):
            start = pl.multiple_of(fragment * quant_fragment, quant_fragment)
            rows = pl.ds(start, quant_fragment)
            cached = pl.ds(token_start + start, quant_fragment)
            encoded, scale = _quantize_rows(qr_rows[rows, :])
            encoded_ref[cached, :] = encoded
            row_scale_ref[cached, :] = scale

        jax.lax.fori_loop(0, tb // quant_fragment, quantize_fragment, None)
        cos_lanes, sin_lanes = rope_gather.coefficients(rope_rows[...])
        coeff_ref[0, pl.ds(token_start, tb), :] = cos_lanes
        coeff_ref[1, pl.ds(token_start, tb), :] = sin_lanes

    def copy(g, size=tb):
        """Output DMA of global pair g's first ``size`` rows (dst matters for start)."""
        t, q = g // pairs, g % pairs
        start = pl.multiple_of(token_offset + (t % tiles) * tb, _ROW_ALIGN)
        return pltpu.make_async_copy(
            obuf_ref.at[g % slots, pl.ds(0, size)],
            out_words.at[pl.ds(start, size), (t // tiles) * pairs + q, :],
            sems.at[g % slots],
        )

    def dma(g, action):
        """Start or wait pair g's output DMA (a ragged last tile copies fewer rows)."""
        if last_rows == tb or tiles == 1:
            getattr(copy(g, last_rows), action)()
            return
        last = (g // pairs) % tiles == tiles - 1

        @pl.when(last)
        def _():
            getattr(copy(g, last_rows), action)()

        @pl.when(jnp.logical_not(last))
        def _():
            getattr(copy(g), action)()

    # The pair pipeline is straight-line code: a branch ends an LLO basic
    # block, so every decision that is static for the first step or for the
    # later ones is made here. A DMA start or wait between two matmuls also
    # drains the MXU, so a multi-tile (MXU-bound) call waits for the output
    # DMAs whose slots a step reuses at the step start and starts the step's
    # own at its end. With 2*pairs - 1 slots each slot is reused a step after
    # its DMA started; with fewer, or in a one-tile call (bound by its weight
    # and output streams), each pair's output DMA starts as soon as it can.
    defer = tiles > 1 and slots >= 2 * pairs - 1

    def pipeline(first_step):
        first = step * pairs  # global index of this step's pair 0
        posted = range(0 if first_step else -1, pairs - 1)  # pairs first + j

        def reclaim(js):
            """Wait for the output DMAs whose slots pairs ``first + js`` reuse."""
            # Pair first + j - slots exists from step ceil((slots - j) / pairs).
            later = {}
            for j in js:
                since = -(-(slots - j) // pairs)
                if since <= (0 if first_step else 1):
                    dma(first + j - slots, "wait")
                elif not first_step:
                    later.setdefault(since, []).append(j)
            for since, group in sorted(later.items()):

                @pl.when(step >= since)
                def _(group=group):
                    for j in group:
                        dma(first + j - slots, "wait")

        if not first_step:

            @pl.when(tile == 0)
            def _():
                @pl.when(window + 1 < windows)
                def _():
                    for pair in range(pairs):
                        weight_copy(window + 1, pair).start(priority=1)

                if tiles > 1:  # later tiles of a window find its weights resident
                    for pair in range(pairs):
                        weight_copy(window, pair).wait()

            if defer:
                reclaim(posted)

        def matmul(pair):
            """FP32 products of this step's head pair into its parity buffer."""
            if first_step:  # window 0, tile 0
                if windows > 1:
                    weight_copy(1, pair).start(priority=1)
                if pair >= head_pairs:
                    weight_copy(0, pair).wait()
            elif tiles == 1:  # every step is its window's first tile
                weight_copy(window, pair).wait()
            if first_step and pair < head_pairs:
                weights = head_ref.at[:, pl.ds(pair * 2 * head_dim, 2 * head_dim)]
            else:
                weights = weight_ref.at[window % 2, pair]
            for half in range(2):
                for rows in range(0, tb, dot_rows):
                    products[pair % 2][half, pl.ds(rows, dot_rows), :] = jnp.dot(
                        encoded_ref[pl.ds(token_start + rows, dot_rows), :],
                        weights[:, pl.ds(half * head_dim, head_dim)],
                        preferred_element_type=jnp.float32,
                    )

        for pair in range(pairs):
            if not defer and pair - 1 in posted:
                reclaim([pair - 1])
            matmul(pair)  # beside the previous pair's epilogue
            if pair - 1 in posted:
                post(first + pair - 1, (pair - 1) % 2)
                if not defer:
                    dma(first + pair - 1, "start")
        if defer:
            for j in posted:
                dma(first + j, "start")

    def post(g, parity):
        """Scale, round, rotate and pack global pair g into its output slot."""
        t, q = g // pairs, g % pairs
        rows0 = pl.multiple_of((t % tiles) * tb, _ROW_ALIGN)
        head0 = ((t // tiles) * pairs + q) * 2
        slot = g % slots
        source = products[parity]
        for f in range(tb // post_fragment):
            local = pl.ds(f * post_fragment, post_fragment)
            tokens = pl.ds(rows0 + f * post_fragment, post_fragment)
            halves = []
            for half in range(2):
                columns = pl.ds(
                    pl.multiple_of((head0 + half) * head_dim, head_dim), head_dim
                )
                projected = source[half, local, :] * row_scale_ref[tokens, :]
                projected = (projected * scale_ref[columns][None, :]).astype(
                    jnp.bfloat16
                )
                tail = projected[:, -_LANE:].astype(jnp.float32)
                partner = _lane_gather(tail, jnp.arange(_LANE) ^ 1)
                rotated = (
                    tail * coeff_ref[0, tokens, :] + partner * coeff_ref[1, tokens, :]
                ).astype(jnp.bfloat16)
                halves.append(
                    (
                        projected[:, :-_LANE].astype(jnp.float32),
                        rotated.astype(jnp.float32),
                    )
                )
            (low_plain, low_tail), (high_plain, high_tail) = halves
            # Values are already BF16-rounded, so the FP32->BF16 pack is exact.
            obuf_ref[slot, local, pl.ds(0, tail_start)] = pltpu.pack_elementwise(
                [low_plain, high_plain], packed_dtype=jnp.bfloat16
            )
            obuf_ref[slot, local, pl.ds(tail_start, _LANE)] = pltpu.pack_elementwise(
                [low_tail, high_tail], packed_dtype=jnp.bfloat16
            )

    # Two copies of the pipeline, 1.5 MB of code. A third for the last step,
    # with its output DMAs not deferred, made it 2.2 MB: behind another large
    # kernel the call then waited 12 us at its start for its own instructions
    # (v7, 2,048 rows: 119.8 us with it, 112.7 us without).
    pl.when(step == 0)(lambda: pipeline(first_step=True))
    pl.when(step > 0)(lambda: pipeline(first_step=False))

    @pl.when(step == windows * tiles - 1)
    def finish():
        if last >= slots:  # reclaim(last)
            dma(jnp.int32(last - slots), "wait")
        post(jnp.int32(last), (pairs - 1) % 2)
        dma(jnp.int32(last), "start")
        for back in range(slots):
            dma(jnp.int32(last - back), "wait")


def vmem_bytes(
    config: QBRopeConfig, segment, rank, heads, head_dim=512, row_pads=False
):
    """Upper estimate of one segment call's VMEM (lane/sublane padding included);
    ``row_pads``: the call zero-pads its rows in VMEM scratch."""
    tb, hb = config.token_block, config.head_block
    resident = segment * (rank + 4 * _LANE + 2 * 4 * _LANE)  # FP8 qr, row scale, coeff
    weights = 2 * rank * hb * head_dim  # FP8 window, double-buffered
    qr_tiles = 2 * tb * rank * 2
    products = 2 * 2 * tb * head_dim * 4
    out_slots = config.output_slots * tb * head_dim * 4
    rope_rows = 2 * tb * _LANE * 4  # double-buffered input tile
    scales = heads * head_dim * 4
    pads = tb * (rank * 2 + _LANE * 4) if row_pads else 0
    return (
        resident
        + weights
        + qr_tiles
        + products
        + out_slots
        + rope_rows
        + scales
        + pads
        + _SPILL_BYTES
    )


def _largest_divisor(n, cap, multiple):
    for d in range(min(n, cap) // multiple * multiple, 0, -multiple):
        if n % d == 0:
            return d
    return None


def default_config(tokens: int, rank: int, heads: int) -> QBRopeConfig:
    """Shape-derived block sizes; ``tokens`` must already be a multiple of 32."""
    tb = tokens if tokens <= 512 else _largest_divisor(tokens, 512, _ROW_ALIGN)
    quant_fragment = _largest_divisor(tb or 0, 128, _ROW_ALIGN)
    assert tb is not None and quant_fragment is not None  # 32 always divides
    hb = next(h for h in (16, 8, 4) if heads % h == 0)
    while hb > 4 and heads // hb * (tokens // tb) < 2:
        hb //= 2
    pairs_total = heads // 2 * (tokens // tb)
    config = QBRopeConfig(
        token_block=tb,
        head_block=hb,
        output_slots=min(8, pairs_total),
        quant_fragment=quant_fragment,
        post_fragment=32,
    )
    if tokens == tb:
        return config
    # 2*pairs - 1 slots let a multi-tile call defer its output DMAs, unless
    # they cost a segment split (each segment streams the whole weight).
    deferred = dataclasses.replace(config, output_slots=min(hb - 1, pairs_total))
    segments = [
        _segment_tokens(c, tokens, rank, heads, 512) for c in (config, deferred)
    ]
    return deferred if segments[0] == segments[1] else config


def select_config(tokens: int, rank: int, width: int, heads: int) -> QBRopeConfig:
    from vllm_torchtpu.kernels.quantized_matmul.tuned_block_sizes import (
        get_tpu_version,
    )

    tuned = QB_ROPE_TUNING.get((get_tpu_version(), tokens, rank, width))
    return tuned or default_config(tokens, rank, heads)


def check_config(config: QBRopeConfig, segment: int, heads: int) -> None:
    tb, hb = config.token_block, config.head_block
    problems = []
    if tb <= 0 or tb % _ROW_ALIGN or segment % tb:
        problems.append(f"token_block {tb} must be a multiple of 32 dividing {segment}")
    if config.post_fragment % 8 or tb % config.post_fragment:
        problems.append("post_fragment must be a multiple of 8 dividing token_block")
    if config.quant_fragment % _ROW_ALIGN or tb % config.quant_fragment:
        problems.append("quant_fragment must be a multiple of 32 dividing token_block")
    if hb <= 0 or heads % hb or hb % 4:
        problems.append(f"head_block {hb} must be a multiple of 4 dividing {heads}")
    steps = heads // max(hb, 1) * (segment // max(tb, 1))
    if steps < 2:
        problems.append("the grid needs at least two steps")
    if not 2 <= config.output_slots <= steps * hb // 2:
        problems.append("output_slots must cover 2..total head pairs")
    if problems:
        raise ValueError("Invalid QBRopeConfig: " + "; ".join(problems))


def _segment_tokens(config, tokens, rank, heads, head_dim):
    if config.segment_tokens is not None:
        if tokens % config.segment_tokens or config.segment_tokens % config.token_block:
            raise ValueError(
                "segment_tokens must divide tokens and be tiled by token_block"
            )
        return config.segment_tokens
    segment = tokens
    while vmem_bytes(config, segment, rank, heads, head_dim) > config.vmem_limit_bytes:
        smaller = _largest_divisor(
            tokens, segment - config.token_block, config.token_block
        )
        if smaller is None:
            raise ValueError("No token segment fits the VMEM limit; lower token_block")
        segment = smaller
    return segment


def _segment_call(
    qr,
    weight,
    weight_scale,
    rope_rows,
    out,
    *,
    config,
    offset,
    segment,
    head_dim,
    out_tokens,
    real_rows=None,
    head=None,
):
    """``real_rows``: ``qr``/``rope_rows`` hold that many rows of one tile,
    zero-padded to it in VMEM. ``head``: window 0's weight columns, read from
    VMEM instead of streamed."""
    tokens, rank = qr.shape
    heads = weight.shape[1] // head_dim
    tb, hb = config.token_block, config.head_block
    tiles, first_tile = segment // tb, offset // tb
    last_tile = first_tile + tiles - 1
    rotary_dim = rope_rows.shape[1]

    # Row inputs are only read in the first window; keep their block index
    # fixed afterwards so the pipeline does not fetch them again.
    def rows(h, t, *_):
        return (jnp.where(h == 0, first_tile + t, last_tile), 0)

    once = pl.Buffered(buffer_count=1)
    row_block = tb if real_rows is None else real_rows
    in_specs = [
        pl.BlockSpec((row_block, rank), rows),
        pl.BlockSpec(memory_space=pltpu.HBM),  # streamed per head pair
        # The previous step's last pair may belong to the previous window.
        pl.BlockSpec(weight_scale.shape, lambda h, t, *_: (0,), once),
        pl.BlockSpec((row_block, rotary_dim), rows),
    ]
    row_pads = (
        ()
        if real_rows is None
        else (
            pltpu.VMEM((tb, rank), qr.dtype),
            pltpu.VMEM((tb, rotary_dim), rope_rows.dtype),
        )
    )
    operands = [qr, weight, weight_scale, rope_rows]
    vmem_limit = config.vmem_limit_bytes
    if head is not None:
        in_specs.append(pl.BlockSpec(head.shape, lambda h, t, *_: (0, 0), once))
        operands.append(head)
        # XLA stages the head into VMEM ahead of the call only if it fits
        # beside the call's scoped VMEM, so ask for what the call needs: a
        # one-tile call has no multi-tile pipeline to spill.
        vmem_limit = min(
            vmem_limit - head.size * head.dtype.itemsize,
            vmem_bytes(config, segment, rank, heads, head_dim, real_rows is not None)
            - _SPILL_BYTES
            + _VMEM_MARGIN,
        )
    aliases = {}
    if out is not None:
        in_specs.append(pl.BlockSpec(memory_space=pltpu.HBM))
        operands.append(out)
        aliases = {len(operands) - 1: 0}
    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=0,
        grid=(heads // hb, tiles),
        in_specs=in_specs,
        out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
        scratch_shapes=(
            pltpu.VMEM((segment, rank), jnp.float8_e4m3fn),
            pltpu.VMEM((segment, 1), jnp.float32),
            pltpu.VMEM((2, segment, _LANE), jnp.float32),
            pltpu.VMEM((2, tb, head_dim), jnp.float32),
            pltpu.VMEM((2, tb, head_dim), jnp.float32),
            pltpu.VMEM((config.output_slots, tb, head_dim), jnp.uint32),
            pltpu.SemaphoreType.DMA((config.output_slots,)),
            pltpu.VMEM((2, hb // 2, rank, 2 * head_dim), weight.dtype),
            pltpu.SemaphoreType.DMA((2, hb // 2)),
            *row_pads,
        ),
    )
    last_rows = min(tb, out_tokens - (offset + segment - tb))
    kernel = functools.partial(
        _qb_rope_kernel,
        head_dim=head_dim,
        tb=tb,
        pairs=hb // 2,
        windows=heads // hb,
        tiles=tiles,
        quant_fragment=config.quant_fragment,
        post_fragment=config.post_fragment,
        token_offset=offset,
        aliased=out is not None,
        last_rows=last_rows,
        real_rows=real_rows,
        resident_head=head is not None,
    )
    return pl.pallas_call(
        kernel,
        grid_spec=grid_spec,
        # The output DMAs address a u32 head-pair view of an HBM buffer, so
        # XLA must not place the output in VMEM (it will when the call's
        # scoped VMEM leaves room).
        out_shape=pltpu.HBM((out_tokens, heads, head_dim), jnp.bfloat16),
        input_output_aliases=aliases,
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary", "arbitrary"),
            vmem_limit_bytes=vmem_limit,
        ),
        name=f"qb_rope_t{tb}_h{hb}_s{config.output_slots}",
    )(*operands)


def fused_qb_rope(
    qr: jax.Array,
    weight: jax.Array,
    weight_scale: jax.Array,
    rope_rows: jax.Array,
    *,
    head_dim: int = 512,
    config: QBRopeConfig | None = None,
    exact_rows: bool = False,
    head: jax.Array | None = None,
) -> jax.Array:
    """Return BF16 Q[tokens, heads, head_dim] for normalized BF16 ``qr``.

    ``weight`` is FP8 ``[rank, heads*head_dim]`` in the canonical (k, n)
    layout with one FP32 scale per column. ``rope_rows`` is the per-step
    ``[tokens, rotary_dim]`` FP32 ``rope_gather.gather_rows`` of the model's
    packed cos/sin cache. Token counts that are not a multiple of 32 are
    zero-padded internally; ``exact_rows`` writes only the real rows instead of
    slicing a padded result (same values, one copy fewer).

    ``head`` is an optional copy of the first head pairs' columns of
    ``weight`` (``head_columns(...)`` wide). A call of one token tile of at
    most ``RESIDENT_WEIGHT_MAX_TOKENS`` rows whose first head window covers
    them reads those pairs as a VMEM input, which XLA can stage while earlier
    ops run, instead of starting with their weight DMAs; other calls stream
    ``weight`` alone.
    """
    _check_projection_shapes(qr, weight, weight_scale)
    if head_dim <= 0 or weight.shape[1] % head_dim or head_dim % _LANE:
        raise ValueError("Q-B output width must be a multiple of a 128-lane head")
    tokens, rank = qr.shape
    rope_gather.check_rope_rows(rope_rows, tokens, head_dim)
    heads = weight.shape[1] // head_dim
    padded = -(-tokens // _ROW_ALIGN) * _ROW_ALIGN
    if config is None:
        config = select_config(padded, rank, weight.shape[1], heads)
    segment = _segment_tokens(config, padded, rank, heads, head_dim)
    check_config(config, segment, heads)
    one_tile = config.token_block == segment == padded
    # One token tile pads its rows in VMEM, where qr rows store in BF16 tiles.
    real_rows = None
    if padded != tokens:
        if tokens % _BF16_ROW_TILE == 0 and one_tile:
            real_rows = tokens
        else:
            qr = jnp.pad(qr, ((0, padded - tokens), (0, 0)))
            rope_rows = jnp.pad(rope_rows, ((0, padded - tokens), (0, 0)))
    weight_scale = weight_scale.reshape(-1)
    # Output DMAs move whole (8, 128) tiles of rows.
    out_tokens = tokens if exact_rows and tokens % 8 == 0 else padded
    if head is not None:
        columns = head.shape[1]
        if (
            head.shape[0] != rank
            or head.dtype != weight.dtype
            or not 0 < columns <= weight.shape[1]
            or columns % (2 * head_dim)
        ):
            raise ValueError(
                f"head must be a {weight.dtype} [{rank}, k * {2 * head_dim}] prefix"
            )
        if not (
            one_tile
            and padded <= RESIDENT_WEIGHT_MAX_TOKENS
            and config.head_block * head_dim >= columns
        ):
            head = None
    out = None
    for offset in range(0, padded, segment):
        out = _segment_call(
            qr,
            weight,
            weight_scale,
            rope_rows,
            out,
            config=config,
            offset=offset,
            segment=segment,
            head_dim=head_dim,
            out_tokens=out_tokens,
            real_rows=real_rows,
            head=head,
        )
    assert out is not None
    return out if out_tokens == tokens else out[:tokens]


# Chip-pair split (``fused_qb_rope_pair``): the two TensorCores of a chip each
# project half of the heads for both cores' rows, so each streams half of the
# weight. Rows per core: up to PAIR_MAX_ROWS, each core's in a slot of BF16
# row tiles; at 16, both cores' rows fill the 32-row tile a single core's rows
# pad to.
PAIR_MAX_ROWS = 128
# Barrier semaphore id; distinct from the MoE kernels' (0-2) and the paired
# output projection's (3).
PAIR_COLLECTIVE_ID = 4


def is_pair_supported(qr: jax.Array, weight: jax.Array, head_dim: int = 512) -> bool:
    """Whether ``fused_qb_rope_pair`` takes these per-core inputs."""
    tokens, rank = qr.shape
    heads = weight.shape[1] // head_dim
    if not 0 < tokens <= PAIR_MAX_ROWS:
        return False
    # Each core takes at least two of the single-core call's head windows,
    # which also bounds fused_qb_rope_pair's loops: pairs = heads / 4 >= 16 >
    # output slots >= staged head pairs.
    hb = default_config(2 * _pair_span(tokens), rank, heads).head_block
    return (
        heads % (2 * hb) == 0
        and heads // (2 * hb) >= 2
        and qr.dtype == jnp.bfloat16
        and weight.dtype == jnp.float8_e4m3fn
    )


def _pair_span(tokens: int) -> int:
    """Rows of each core's slot in the paired kernel's row tile."""
    return -(-tokens // _BF16_ROW_TILE) * _BF16_ROW_TILE


def _qb_rope_pair_kernel(
    rank_ref,  # SMEM [1] i32: this core's mesh index (one word, by value)
    qr_ref,  # VMEM [S, rank] bf16: this core's rows, zero past T
    weight_hbm,  # HBM [rank, heads * head_dim] fp8
    scale_ref,  # VMEM [heads * head_dim] f32
    rope_ref,  # VMEM [S, rotary_dim] f32
    head_ref,  # VMEM [rank, staged * 2 * head_dim] fp8: this half's first pairs
    out_hbm,  # HBM [R, heads, head_dim] bf16: this core's rows, R = T rounded up to 8
    # VMEM scratch. Rows are both cores' slots of S (2S), half h's at h * S.
    encoded_ref,  # [2S, rank] fp8
    row_scale_ref,  # [2S, 1] f32
    coeff_ref,  # [2, 2S, 128] f32: RoPE cos and sign-folded sin lanes
    products_ref,  # [2, 2, 2S, head_dim] f32: [parity, head of the pair]
    obuf_ref,  # [slots, 2S, head_dim] u32: packed head pairs
    weight_ref,  # [pairs - staged, rank, 2 * head_dim] fp8: the streamed pairs
    qr_pad,  # [2S, rank] bf16
    rope_pad,  # [2S, rotary_dim] f32
    weight_sems,  # DMA [pairs - staged]
    out_sems,  # DMA [slots]: output copies to this core's output
    row_sems,  # DMA [2]: local row copies
    send_sem,  # DMA: every row copy to the mate
    row_recv,  # DMA [2]: the mate's rows
    out_send,  # DMA [slots]: output copies to the mate
    out_recv,  # DMA: the mate's output copies
    *,
    head_dim,
    quant_fragment,
    post_fragment,
    chip_pairs,
):
    """``_qb_rope_kernel``'s arithmetic for one token tile of both cores' rows
    and this core's half of the head pairs. Every pair's dots and the previous
    pair's epilogue share one branch-free loop body; the loops split where
    the weights' source and the output-slot reuse change."""
    span = qr_ref.shape[0]
    out_rows = out_hbm.shape[0]  # rows each core copies out
    rows = 2 * span
    pairs = weight_ref.shape[0] + head_ref.shape[1] // (2 * head_dim)
    staged = pairs - weight_ref.shape[0]
    slots = obuf_ref.shape[0]
    tail_start = head_dim - _LANE
    mate, half = chip_mate(rank_ref[0], chip_pairs)
    peer = dict(device_id=(mate,), device_id_type=pl.DeviceIdType.MESH)
    mine = pl.multiple_of(half * span, _BF16_ROW_TILE)
    theirs = pl.multiple_of(span - mine, _BF16_ROW_TILE)
    first_pair = half * pairs  # this half's first head pair
    out_words = out_hbm.bitcast(jnp.uint32)  # [R, heads / 2, head_dim]

    def weight_copy(p):
        columns = pl.ds(
            pl.multiple_of((first_pair + p) * 2 * head_dim, 2 * head_dim), 2 * head_dim
        )
        return pltpu.make_async_copy(
            weight_hbm.at[:, columns],
            weight_ref.at[p - staged],
            weight_sems.at[p - staged],
        )

    def pair_copies(p):
        """Pair p's output rows: this core's to its output, the mate's to the
        mate's output."""
        dst = out_words.at[:, first_pair + p, :]
        slot = p % slots
        return (
            pltpu.make_async_copy(
                obuf_ref.at[slot, pl.ds(mine, out_rows)], dst, out_sems.at[slot]
            ),
            pltpu.make_async_remote_copy(
                obuf_ref.at[slot, pl.ds(theirs, out_rows)],
                dst,
                out_send.at[slot],
                out_recv,
                **peer,
            ),
        )

    # Weights stream on their own DMA priority, so row loads and output
    # copies (priority 0) never queue behind them.
    for p in range(staged, pairs):
        weight_copy(p).start(priority=1)

    # Both cores' rows into both cores' row tiles, at each half's rows. The
    # mate must be inside this call before anything lands in its scratch or
    # output; signal first, wait once the local copies run.
    sources = (qr_ref, rope_ref)
    local = [
        pltpu.make_async_copy(src, pad.at[pl.ds(mine, span)], row_sems.at[i])
        for i, (src, pad) in enumerate(zip(sources, (qr_pad, rope_pad)))
    ]
    remote = [
        pltpu.make_async_remote_copy(
            src, pad.at[pl.ds(mine, span)], send_sem, row_recv.at[i], **peer
        )
        for i, (src, pad) in enumerate(zip(sources, (qr_pad, rope_pad)))
    ]
    barrier = pltpu.get_barrier_semaphore()
    pl.semaphore_signal(barrier, 1, **peer)
    for c in local:
        c.start()
    pl.semaphore_wait(barrier, 1)
    for c in remote:
        c.start()
    for c in local:
        c.wait()
    for c in remote:
        c.wait_recv()  # the mate's rows, same size, same semaphore
        c.wait_send()

    for start in range(0, rows, quant_fragment):
        fragment = pl.ds(start, quant_fragment)
        encoded, scale = _quantize_rows(qr_pad[fragment, :])
        encoded_ref[fragment, :] = encoded
        row_scale_ref[fragment, :] = scale
    cos_lanes, sin_lanes = rope_gather.coefficients(rope_pad[...])
    coeff_ref[0] = cos_lanes
    coeff_ref[1] = sin_lanes

    def matmul(p, parity, streamed):
        if streamed:
            weight_copy(p).wait()
            weights = weight_ref.at[p - staged]
        else:
            columns = pl.multiple_of(p * 2 * head_dim, 2 * head_dim)
            weights = head_ref.at[:, pl.ds(columns, 2 * head_dim)]
        for h in range(2):
            products_ref[parity, h] = jnp.dot(
                encoded_ref[...],
                weights[:, pl.ds(h * head_dim, head_dim)],
                preferred_element_type=jnp.float32,
            )

    def post(p, parity):
        """Scale, round, rotate and pack pair p, then start its copies."""
        head0 = (first_pair + p) * 2
        slot = p % slots
        for start in range(0, rows, post_fragment):
            local = pl.ds(start, post_fragment)
            halves = []
            for h in range(2):
                columns = pl.ds(
                    pl.multiple_of((head0 + h) * head_dim, head_dim), head_dim
                )
                projected = products_ref[parity, h, local] * row_scale_ref[local]
                projected = (projected * scale_ref[columns][None, :]).astype(
                    jnp.bfloat16
                )
                tail = projected[:, -_LANE:].astype(jnp.float32)
                partner = _lane_gather(tail, jnp.arange(_LANE) ^ 1)
                rotated = (
                    tail * coeff_ref[0, local] + partner * coeff_ref[1, local]
                ).astype(jnp.bfloat16)
                halves.append(
                    (
                        projected[:, :-_LANE].astype(jnp.float32),
                        rotated.astype(jnp.float32),
                    )
                )
            (low_plain, low_tail), (high_plain, high_tail) = halves
            # Values are already BF16-rounded, so the FP32->BF16 pack is exact.
            obuf_ref[slot, local, pl.ds(0, tail_start)] = pltpu.pack_elementwise(
                [low_plain, high_plain], packed_dtype=jnp.bfloat16
            )
            obuf_ref[slot, local, pl.ds(tail_start, _LANE)] = pltpu.pack_elementwise(
                [low_tail, high_tail], packed_dtype=jnp.bfloat16
            )
        for c in pair_copies(p):
            c.start()

    def reclaim(p):
        """Wait for the copies that last used pair p's output slot."""
        local_copy, remote_copy = pair_copies(p - slots)
        local_copy.wait()
        remote_copy.wait_send()

    def step(p, parity, streamed, reuse):
        if reuse:
            reclaim(p - 1)
        matmul(p, parity, streamed)
        post(p - 1, 1 - parity)

    def steps(first, last, streamed, reuse):
        """Pairs [first, last): each one's dots beside the previous pair's
        epilogue; ``reuse``: the previous pair's slot was used before. A loop
        body takes two pairs, so the products buffer each one writes and the
        one its epilogue reads have static indices: with ``p % 2`` the
        compiler cannot tell them apart and keeps the dots after the
        epilogue's loads."""
        if last <= first:
            return
        parity = first % 2

        def two(k, _):
            p = first + 2 * k
            step(p, parity, streamed, reuse)
            step(p + 1, 1 - parity, streamed, reuse)

        jax.lax.fori_loop(0, (last - first) // 2, two, None)
        if (last - first) % 2:
            step(last - 1, (last - 1) % 2, streamed, reuse)

    matmul(0, 0, staged == 0)
    steps(1, staged, False, False)
    steps(max(staged, 1), slots + 1, True, False)
    steps(slots + 1, pairs, True, True)
    reclaim(pairs - 1)
    post(pairs - 1, (pairs - 1) % 2)
    for p in range(max(pairs - slots, 0), pairs):
        local_copy, remote_copy = pair_copies(p)
        local_copy.wait()
        remote_copy.wait_send()
    for p in range(pairs):
        pair_copies(p)[1].wait_recv()  # the mate's copies into this output


def fused_qb_rope_pair(
    qr: jax.Array,
    weight: jax.Array,
    weight_scale: jax.Array,
    rope_rows: jax.Array,
    mesh_rank: jax.Array,
    *,
    head: jax.Array,
    chip_pairs: tuple[tuple[int, int], ...],
    head_dim: int = 512,
) -> jax.Array:
    """``fused_qb_rope(qr, ..., exact_rows=True)``, bit for bit, with the
    work split between this core and its chip-mate, which runs the same call
    on its own rows: each projects half of the heads for both cores' rows
    and sends the mate its rows of them. Call inside ``shard_map`` over the
    mesh axis ``mesh_rank`` (one i32) indexes; ``chip_pairs[r]`` is (mesh
    index r's chip-mate, r's half), and the two cores of a pair hold the same
    weights. ``head``, read
    from VMEM, holds the first head pairs of this core's half
    (``pair_head_columns``)."""
    _check_projection_shapes(qr, weight, weight_scale)
    if not is_pair_supported(qr, weight, head_dim):
        raise ValueError("Paired Q-B projection requires qualified inputs")
    tokens, rank = qr.shape
    rope_gather.check_rope_rows(rope_rows, tokens, head_dim)
    heads = weight.shape[1] // head_dim
    # Each core's rows fill a slot of BF16 row tiles (the DSpark draft's 40
    # rows, 48), zero past its rows as the single-core call's pad makes them.
    span = _pair_span(tokens)
    # Output rows are copied as whole (8, 128) u32 tiles: a row count that is
    # not a multiple of 8 (the DSpark draft's 10) writes padded rows that the
    # caller does not see.
    out_rows = -(-tokens // 8) * 8
    qr = jnp.pad(qr, ((0, span - tokens), (0, 0)))
    rope_rows = jnp.pad(rope_rows, ((0, span - tokens), (0, 0)))
    rows = 2 * span  # one token tile of both cores' rows
    # The single-core call's configuration at the same tile, so every dot and
    # epilogue runs on the same shapes.
    config = default_config(rows, rank, heads)
    pairs = heads // 4
    staged = head.shape[1] // (2 * head_dim)
    if (
        head.shape[0] != rank
        or head.dtype != weight.dtype
        or head.shape[1] % (2 * head_dim)
        or not 0 < staged < pairs
    ):
        raise ValueError("head must be the first pairs of a core's half")
    # The kernel's loops: head pairs, then streamed pairs before and after the
    # output slots wrap.
    assert staged <= config.output_slots < pairs
    rotary_dim = rope_rows.shape[1]
    slots = config.output_slots
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    dma = pltpu.SemaphoreType.DMA
    # The scratch below (lane/sublane padding included) plus a margin: what
    # VMEM the call leaves is where XLA keeps its staged inputs and the
    # layer's small live values across the call.
    scratch = (
        (pairs - staged) * rank * 2 * head_dim  # FP8 streamed pairs
        + rows * (rank + 4 * _LANE + 2 * 4 * _LANE)  # FP8 rows, row scale, coeff
        + (4 + slots) * rows * head_dim * 4  # products, output slots
        + rows * (rank * 2 + _LANE * 4)  # row pads
    )
    vmem_limit = scratch + _VMEM_MARGIN
    return pl.pallas_call(
        functools.partial(
            _qb_rope_pair_kernel,
            head_dim=head_dim,
            quant_fragment=config.quant_fragment,
            post_fragment=config.post_fragment,
            chip_pairs=chip_pairs,
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(),
            in_specs=[vmem, pl.BlockSpec(memory_space=pltpu.HBM), vmem, vmem, vmem],
            out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
            scratch_shapes=(
                pltpu.VMEM((rows, rank), jnp.float8_e4m3fn),
                pltpu.VMEM((rows, 1), jnp.float32),
                pltpu.VMEM((2, rows, _LANE), jnp.float32),
                pltpu.VMEM((2, 2, rows, head_dim), jnp.float32),
                pltpu.VMEM((slots, rows, head_dim), jnp.uint32),
                pltpu.VMEM((pairs - staged, rank, 2 * head_dim), weight.dtype),
                pltpu.VMEM((rows, rank), qr.dtype),
                pltpu.VMEM((rows, rotary_dim), rope_rows.dtype),
                dma((pairs - staged,)),
                dma((slots,)),
                dma((2,)),
                dma,
                dma((2,)),
                dma((slots,)),
                dma,
            ),
        ),
        out_shape=pltpu.HBM((out_rows, heads, head_dim), jnp.bfloat16),
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=vmem_limit,
            collective_id=PAIR_COLLECTIVE_ID,
            # Every semaphore wait is matched; Mosaic's exit checks of the
            # ~34 semaphores cost 0.3 us a call (v7 T16).
            disable_semaphore_checks=True,
        ),
        name=f"qb_rope_pair_t{rows}_p{pairs}_s{slots}",
    )(
        jnp.asarray(mesh_rank, jnp.int32).reshape(1),
        qr,
        weight,
        weight_scale.reshape(-1),
        rope_rows,
        head,
    )[:tokens]


def pair_head_columns(
    rank: int, heads: int, half: int, head_dim: int = 512
) -> tuple[int, int]:
    """(first, last) weight columns of ``fused_qb_rope_pair``'s ``head`` for
    the core of ``half``: the first head pairs of its half (at most
    QB_RESIDENT_HEAD_PAIRS), the same for every row count."""
    window = default_config(2 * _BF16_ROW_TILE, rank, heads).head_block * head_dim
    first = half * heads * head_dim // 2
    return first, first + min(window, QB_RESIDENT_HEAD_PAIRS * 2 * head_dim)


def head_columns(rank: int, heads: int, head_dim: int = 512) -> int:
    """Width of ``fused_qb_rope``'s ``head``: the first head pairs of the
    single-tile (decode) configuration's first window."""
    window = default_config(_ROW_ALIGN, rank, heads).head_block * head_dim
    return min(window, QB_RESIDENT_HEAD_PAIRS * 2 * head_dim)


def _check_projection_shapes(qr, weight, scale):
    """Validate nonempty activations and canonical per-channel FP8 weights."""
    if qr.ndim != 2 or weight.ndim != 2 or qr.shape[0] == 0:
        raise ValueError("Use non-empty rank-2 activations and weights")
    if qr.dtype != jnp.bfloat16 or weight.dtype != jnp.float8_e4m3fn:
        raise ValueError("Use BF16 activations and FP8 E4M3FN weights")
    if qr.shape[1] != weight.shape[0]:
        raise ValueError("Weight input dimension must match the activation width")
    if scale.shape not in ((weight.shape[1],), (1, weight.shape[1])):
        raise ValueError("Use one weight scale per output column")
    if scale.dtype != jnp.float32:
        raise ValueError("Weight scales must be FP32")
