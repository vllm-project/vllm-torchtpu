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
"""Top-p token recovery of up to 8 rows, each row a dense ``[vocab / 128, 128]``
slab in VMEM (or a vocab-parallel head's shards side by side, ``[tp,
padded shard]``).

XLA runs `rejection_sampler._recover_tokens` (softmax, the 31-step top-p
bisection, the Gumbel argmax) as ~37 passes over ``[rows, vocab]``, where a
row fills one of a vreg's 8 sublanes: every pass touches 8x the row's data,
~89 us at c4 b1 whatever the row count up to 8 (twin j-2e5da13f). Here each
row is a dense slab and every pass is a whole-slab vector op with the
threshold kept in a vreg: 18.5 us for one row, 43 us for 8 (kernel bench
j-87640300).

Same steps as the XLA path; the per-row sums run in another order.

`top_p_rows_shards` (TPU_SAMPLER_SHARD_LAYOUT) reads a vocab-parallel head's
all-gathered logits as they arrive, ``[tp, rows, padded shard]``, with the
rows on sublanes: each pass sweeps the shards' ``[rows, shard]`` blocks, so
up to 8 rows cost one row's passes and no ``[rows, vocab]`` relayout runs.
"""

import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

ROWS = 8
TEMPERATURE_EPS = 1e-9
_TINY = float(jnp.finfo(jnp.float32).tiny)
_EPS = float(jnp.finfo(jnp.float32).eps)
_BIG = 2**31 - 1
# Probabilities are below 2.0: bits 31 and 30 of the threshold are 0.
_THRESHOLD_BITS = 30
# A padding request's top_p under TPU_SAMPLER_TOP_P_SKIP_PAD (real top_p is
# at most 1.0; any top_p >= 1 means no top-p, so the value is also harmless
# to every other sampler path).
PAD_TOP_P = 2.0
_PAD_TEST = 1.5


# Counter-based uniforms (`uniform_from_key`): a row's stream key mixed with
# each vocab id by the lowbias32 integer hash; `rejection_sampler.stream_keys`
# makes the keys and the same uniforms in torch.
ID_MULT = -2048144789  # 0x85ebca6b as int32
HASH_MULTS = (0x7FEB352D, -2073254261)  # 0x846ca68b as int32


def hash32(x: jax.Array) -> jax.Array:
    """lowbias32 on int32 (wrapping multiplies, logical shifts)."""
    x = x ^ lax.shift_right_logical(x, 16)
    x = x * jnp.int32(HASH_MULTS[0])
    x = x ^ lax.shift_right_logical(x, 15)
    x = x * jnp.int32(HASH_MULTS[1])
    return x ^ lax.shift_right_logical(x, 16)


def uniform_from_key(ids: jax.Array, key) -> jax.Array:
    """f32 uniforms in [0, 1) on 24-bit steps, one per id of a row's stream."""
    bits = hash32(ids * jnp.int32(ID_MULT) + key)
    return lax.shift_right_logical(bits, 8).astype(jnp.float32) * (1.0 / (1 << 24))


def _full(x: jax.Array, op) -> jax.Array:
    """Reduce a ``[G, W]`` slab to ``[1, 1]``, the long axis first: it spans
    vregs, which combine elementwise; the short one then reduces one vreg's
    sublanes or lanes (reducing 8 sublanes first rotated every vreg)."""
    first = 0 if x.shape[0] >= x.shape[1] else 1
    return op(op(x, axis=first, keepdims=True), axis=1 - first, keepdims=True)


# bf16 logits in order as 16-bit keys: key(b) = b + 0x8000 for b >= 0,
# 0xFFFF - b for b < 0 (bit patterns b); -inf and +inf are keys 0x7F and
# 0xFF80, the NaN codes beyond them are clamped onto them.
_KEY_NEG_INF, _KEY_POS_INF, _KEY_BITS = 0x7F, 0xFF80, 16
_DRAFT_BLOCK = 16


def _logit_of_key(key: jax.Array) -> jax.Array:
    """f32 value of the bf16 logit with ordered key ``key`` (int32)."""
    key = jnp.clip(key, _KEY_NEG_INF, _KEY_POS_INF)
    bits = jnp.where(key >= 0x8000, key - 0x8000, 0xFFFF - key)
    return lax.bitcast_convert_type(lax.shift_left(bits, 16), jnp.float32)


def _run_steps(rows: list) -> list:
    """Advance `_slab_token_steps` generators in lockstep, one stage of every
    row at a time (each row's ops are unchanged; only their program order
    interleaves the rows' independent reduction chains), and return their
    results in order."""
    results = [None] * len(rows)
    live = list(enumerate(rows))
    while live:
        nxt = []
        for i, gen in live:
            try:
                next(gen)
                nxt.append((i, gen))
            except StopIteration as stop:
                results[i] = stop.value
        live = nxt
    return results


def _slab_token_steps(
    r,
    params_ref,
    draft_ref,
    logits_ref,
    u_ref,
    *,
    ids,
    valid,
    keyed,
    full=False,
    logit_search=False,
    gather_draft=False,
):
    """Row ``r``'s token ``[1, 1]``: the row is a dense ``[G, W]`` slab. A
    generator that yields after each full-slab reduction (`_run_steps`).

    With ``full`` (TPU_SPEC_FULL_VERIFY_KERNEL) also the row's argmax and the
    accept test's p(draft) under the top-p distribution (draft -1 reads id 0,
    as the XLA path's clamped gather does): ``(token, argmax, p_draft)``.

    ``logit_search`` (bf16 logits): search the top-p threshold among the 2^16
    bf16 logit values instead of the 2^30 float32 probabilities. p = f(x) is one
    elementwise function of the logit, non-decreasing as compiled on tpu7x (the
    exactness rests on that; checked on device), so each candidate f(tau)
    selects a set {p >= f(tau)} the float search also tests (the same sums),
    and the search ends on a threshold that keeps the same elements: 16 passes
    instead of 30. ``gather_draft``: p(draft) from
    the draft's own slab row instead of a masked pass (a sum of one nonzero)."""
    temperature, top_p, draft = params_ref[0, r], params_ref[1, r], draft_ref[r]
    x = logits_ref[r].astype(jnp.float32)
    if valid is not None:
        x = jnp.where(valid, x, -jnp.inf)
    x_max = _full(x, jnp.max)
    argmax = _full(jnp.where(x == x_max, ids, _BIG), jnp.min)
    yield
    denom = temperature + TEMPERATURE_EPS

    def prob(logit):
        return jnp.exp(logit / denom - x_max / denom)

    e = prob(x)
    e_sum = _full(e, jnp.sum)
    yield
    p = e / e_sum
    if logit_search:

        def threshold_of(key):
            tau = _logit_of_key(jnp.broadcast_to(key, (8, 128)))
            return (prob(tau) / e_sum)[0:1, 0:1]

        # The largest logit key whose threshold's mass stays >= top_p.
        key = jnp.zeros((1, 1), jnp.int32)
        for bit in reversed(range(_KEY_BITS)):
            mid = key | (1 << bit)
            mass = _full(jnp.where(p >= threshold_of(mid), p, 0.0), jnp.sum)
            key = jnp.where(mass < top_p, key, mid)
            yield
        threshold = jnp.where(top_p < 1.0, threshold_of(key), -1.0)
    else:
        # The largest float32 threshold whose mass at or above stays >= top_p.
        bits = jnp.zeros((1, 1), jnp.int32)
        for bit in reversed(range(_THRESHOLD_BITS)):
            mid = bits | (1 << bit)
            t = lax.bitcast_convert_type(mid, jnp.float32)
            mass = _full(jnp.where(p >= t, p, 0.0), jnp.sum)
            bits = jnp.where(mass < top_p, bits, mid)
            yield
        threshold = jnp.where(
            top_p < 1.0, lax.bitcast_convert_type(bits, jnp.float32), -1.0
        )
    kept = jnp.where(p >= threshold, e, 0.0)
    kept_sum = _full(kept, jnp.sum)
    yield
    q = jnp.where(ids == draft, 0.0, kept / kept_sum)
    u = uniform_from_key(ids, u_ref[r]) if keyed else u_ref[r]
    u = jnp.clip(u, _TINY, 1.0 - _EPS)
    score = q / (-jnp.log(u) + _TINY)
    if valid is not None:
        score = jnp.where(valid, score, 0.0)  # whatever the padding's u
    token = _full(jnp.where(score == _full(score, jnp.max), ids, _BIG), jnp.min)
    sampled = (temperature != 0.0) & (_full(q, jnp.max) > 0.0)
    result = jnp.where(sampled, token, argmax)
    yield
    if not full:
        return result
    safe = jnp.maximum(draft, 0)
    if gather_draft:  # dense rows (`top_p_rows` checks)
        width = ids.shape[1]
        g, lane = safe // width, safe % width
        # The block of rows holding the draft: an aligned block, or past the
        # last whole one the slab's (static) last _DRAFT_BLOCK rows.
        groups = ids.shape[0]
        n = min(_DRAFT_BLOCK, groups)
        whole = groups // n * n
        lo = pl.multiple_of(jnp.minimum(g, whole - 1) // n * n, n)
        block = logits_ref[r, pl.ds(lo, n), :]
        if whole < groups:
            tail = logits_ref[r, pl.ds(groups - n, n), :]
            lo = jnp.where(g < whole, lo, groups - n)
            block = jnp.where(g < whole, block, tail)
        e_d = prob(block.astype(jnp.float32))
        kept_d = jnp.where(e_d / e_sum >= threshold, e_d, 0.0)
        shape = (n, width)
        hit = (lax.broadcasted_iota(jnp.int32, shape, 0) == g - lo) & (
            lax.broadcasted_iota(jnp.int32, shape, 1) == lane
        )
        kept_draft = _full(jnp.where(hit, kept_d, 0.0), jnp.max)
        p_draft = kept_draft / kept_sum
    else:
        p_draft = _full(jnp.where(ids == safe, kept, 0.0), jnp.sum) / kept_sum
    return result, argmax, p_draft


def _full_lanes(result) -> jax.Array:
    """``[1, 128]`` int32 of a ``full`` row result: lane 0 the token, lane 1
    the argmax, lane 2 p(draft)'s float32 bits."""
    token, argmax, p_draft = result
    lane = lax.broadcasted_iota(jnp.int32, (1, 128), 1)
    p_bits = lax.bitcast_convert_type(p_draft, jnp.int32)
    return jnp.where(lane == 0, token, jnp.where(lane == 1, argmax, p_bits))


def _kernel(
    params_ref,
    draft_ref,
    logits_ref,
    u_ref,
    out_ref,
    *,
    rows,
    shape,
    width,
    vocab,
    keyed,
    skip_pad=False,
    full=False,
    row0=0,
    logit_search=False,
    gather_draft=False,
):
    """``u_ref``: the uniforms ``[rows, G, W]`` in VMEM, or with ``keyed``
    each row's stream key in SMEM (`uniform_from_key` of the vocab ids).
    ``row0`` (static): the first input row read (params / draft / logits /
    u row ``row0 + r`` goes to out sublane ``r``); 0 in the served call.

    With ``skip_pad`` (TPU_SAMPLER_TOP_P_SKIP_PAD) a row whose top_p is
    `PAD_TOP_P` keeps token 0 (a call of such rows only runs nothing); the
    other rows run the very ops of the default path and store their token to
    their own sublane."""
    sub = lax.broadcasted_iota(jnp.int32, shape, 0)
    col = lax.broadcasted_iota(jnp.int32, shape, 1)
    ids = sub * width + col
    # Columns past `width` (a shard's padding; their `ids` alias the next
    # shard's, harmless only because they are masked here) and ids past the
    # vocabulary.
    valid = None
    if width != shape[1] or vocab != shape[0] * width:
        valid = (col < width) & (ids < vocab)
    steps = functools.partial(
        _slab_token_steps,
        params_ref=params_ref,
        draft_ref=draft_ref,
        logits_ref=logits_ref,
        u_ref=u_ref,
        ids=ids,
        valid=valid,
        keyed=keyed,
        full=full,
        logit_search=logit_search,
        gather_draft=gather_draft,
    )

    def lanes(result):
        return _full_lanes(result) if full else jnp.broadcast_to(result, (1, 128))

    def run():
        # Every row's ops are its own; running the rows in lockstep (one
        # program region, their stages interleaved) overlaps their serial
        # full-slab reductions.
        results = _run_steps([steps(row0 + r) for r in range(rows)])
        sublane = lax.broadcasted_iota(jnp.int32, (ROWS, 128), 0)
        out = jnp.zeros((ROWS, 128), jnp.int32)
        for r, result in enumerate(results):
            keep = sublane == r
            if skip_pad:
                keep = keep & (params_ref[1, row0 + r] < _PAD_TEST)
            out = jnp.where(keep, jnp.broadcast_to(lanes(result), (ROWS, 128)), out)
        out_ref[...] = out

    if not skip_pad:
        run()
        return
    # A call of padding rows only runs nothing; a padding row in a live call
    # runs with the others and keeps token 0.
    out_ref[...] = jnp.zeros((ROWS, 128), jnp.int32)
    live = [params_ref[1, row0 + r] < _PAD_TEST for r in range(rows)]
    pl.when(functools.reduce(jnp.logical_or, live))(run)


def supports(rows: int, vocab: int) -> bool:
    return 0 < rows <= ROWS and vocab % 128 == 0


# ---------------------------------------------------------------------------
# In-parent parts: `top_p_rows`' body for a parent Pallas kernel.
# ---------------------------------------------------------------------------


def rows_scratch() -> list:
    """`rows_body`'s scratch: none (every value lives in vregs / the operands)."""
    return []


def rows_operand_spaces(keyed: bool) -> tuple:
    """Memory spaces of `rows_body`'s operands (params, draft, logits, u, out):
    params f32 [2, >= row0 + rows] SMEM, draft int32 [>= row0 + rows] SMEM,
    logits [>= row0 + rows, G, W] VMEM, u int32 keys SMEM (``keyed``) or f32
    uniforms [>= row0 + rows, G, W] VMEM, out int32 [8, 128] VMEM."""
    return (
        pltpu.SMEM,
        pltpu.SMEM,
        pltpu.VMEM,
        pltpu.SMEM if keyed else pltpu.VMEM,
        pltpu.VMEM,
    )


def rows_body(
    params_ref,
    draft_ref,
    logits_ref,
    u_ref,
    out_ref,
    *scratch,
    rows: int,
    groups: int,
    lanes: int,
    keyed: bool,
    row_width: int | None = None,
    vocab: int | None = None,
    skip_pad: bool = False,
    full: bool = False,
    row0: int = 0,
):
    """`top_p_rows`' kernel inside a parent kernel (same ops, same bits):
    rows ``row0 .. row0 + rows - 1`` (rows <= 8, all static) of the operands
    (`rows_operand_spaces`) into ``out_ref`` [8, 128] int32 (row r's word in
    sublane r: the token, or with ``full`` token / argmax / p(draft) bits in
    lanes 0 / 1 / 2; sublanes past ``rows`` 0). ``groups`` x ``lanes`` = G x W,
    each logits row's slab; ``row_width`` / ``vocab`` / ``skip_pad`` / ``full``
    as `top_p_rows`. ``scratch``: `rows_scratch()` (empty). A parent with T > 8
    rows calls it per 8 rows, out_ref.at[pl.ds(lo, 8)] and row0=lo (or uses
    `rows_in_parent`)."""
    assert not scratch, "top_p_rows takes no scratch"
    if lanes % 128 or not supports(rows, groups * lanes):
        raise ValueError(f"top_p_rows does not take logits {(rows, groups, lanes)}")
    width = lanes if row_width is None else row_width
    _kernel(
        params_ref,
        draft_ref,
        logits_ref,
        u_ref,
        out_ref,
        rows=rows,
        shape=(groups, lanes),
        width=width,
        vocab=groups * width if vocab is None else vocab,
        keyed=keyed,
        skip_pad=skip_pad,
        full=full,
        row0=row0,
    )


def rows_in_parent(
    params_ref,
    draft_ref,
    logits_ref,
    u_ref,
    out_ref,
    *,
    rows: int,
    groups: int,
    lanes: int,
    keyed: bool,
    row_width: int | None = None,
    vocab: int | None = None,
    skip_pad: bool = False,
    full: bool = False,
):
    """`rows_body` over any row count, 8 rows per call (the served
    ``verify_rows`` split): out_ref int32 [round_up(rows, 8), 128]."""
    for lo in range(0, rows, ROWS):
        rows_body(
            params_ref,
            draft_ref,
            logits_ref,
            u_ref,
            out_ref.at[pl.ds(lo, ROWS)],
            rows=min(ROWS, rows - lo),
            groups=groups,
            lanes=lanes,
            keyed=keyed,
            row_width=row_width,
            vocab=vocab,
            skip_pad=skip_pad,
            full=full,
            row0=lo,
        )


def top_p_rows(
    logits: jax.Array,
    recover_u: jax.Array,
    params: jax.Array,
    draft: jax.Array,
    interpret: bool = False,
    row_width: int | None = None,
    vocab: int | None = None,
    skip_pad: bool = False,
    full: bool = False,
    logit_search: bool = False,
    gather_draft: bool = False,
) -> jax.Array:
    """Token per row of ``logits`` ``[rows, G, W]`` (rows <= 8, W a multiple
    of 128), sampling with uniforms ``recover_u`` f32 ``[rows, G, W]``, or
    int32 ``[rows]`` stream keys whose uniforms the kernel makes
    (`uniform_from_key`; no draw read from HBM). Vocab
    id ``g * row_width + w`` sits at ``[g, w]``: ``row_width`` W (default) for
    a dense ``[vocab / 128, 128]`` slab, or a vocab-parallel shard's width
    for the shards side by side, columns past it padding; ids at or past
    ``vocab`` (default ``G * row_width``) are padding too. ``params`` f32
    ``[2, rows]``: temperature (0: greedy) and top_p (>= 1: no top-p;
    `PAD_TOP_P` with ``skip_pad``: a padding row, token 0; a call of such
    rows only computes nothing);
    ``draft`` int32 ``[rows]``: the rejected draft to exclude (-1: none).
    Returns int32 ``[8, 128]``, row r's token in sublane r. With ``full``
    (TPU_SPEC_FULL_VERIFY_KERNEL) row r's sublane holds the token in lane 0,
    the argmax in lane 1 and p(draft)'s float32 bits in lane 2.
    ``logit_search`` (bf16 logits) and ``gather_draft`` (``full``, dense rows):
    the same outputs bit for bit, fewer passes (`_slab_token_steps`)
    (TPU_SAMPLER_TOPP_LOGIT_SEARCH)."""
    rows, groups, lanes = logits.shape
    if lanes % 128 or not supports(rows, groups * lanes):
        raise ValueError(f"top_p_rows does not take logits {logits.shape}")
    width = lanes if row_width is None else row_width
    if logit_search and logits.dtype != jnp.bfloat16:
        raise ValueError(f"logit_search searches bf16 logits, not {logits.dtype}")
    dense = width == lanes and (vocab is None or vocab == groups * lanes)
    if gather_draft and not (full and dense):
        raise ValueError("gather_draft reads p(draft) of a full, dense-row call")
    keyed = recover_u.ndim == 1
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    smem = pl.BlockSpec(memory_space=pltpu.SMEM)
    # The kernel is `rows_body`'s `_kernel` itself (rows_body only validates
    # and forwards), so the served Mosaic module keeps its name.
    return pl.pallas_call(
        functools.partial(
            _kernel,
            rows=rows,
            shape=(groups, lanes),
            width=width,
            vocab=groups * width if vocab is None else vocab,
            keyed=keyed,
            skip_pad=skip_pad,
            full=full,
            logit_search=logit_search,
            gather_draft=gather_draft,
        ),
        in_specs=[smem, smem, vmem, smem if keyed else vmem],
        out_specs=vmem,
        out_shape=jax.ShapeDtypeStruct((ROWS, 128), jnp.int32),
        scratch_shapes=rows_scratch(),
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=48 << 20),
        interpret=interpret,
    )(params, draft, logits, recover_u)


# ---------------------------------------------------------------------------
# Shard layout (TPU_SAMPLER_SHARD_LAYOUT)
# ---------------------------------------------------------------------------


def _row_vector(ref, index, lo, n, dtype):
    """``[n, 1]`` of ``ref[index, lo + i]`` (or ``ref[lo + i]``) from SMEM."""
    sub = lax.broadcasted_iota(jnp.int32, (n, 1), 0)
    out = jnp.zeros((n, 1), dtype)
    for i in range(n):
        value = ref[lo + i] if index is None else ref[index, lo + i]
        out = jnp.where(sub == i, value.astype(dtype), out)
    return out


def _first_max(best, best_id, value, value_id):
    """Fold a later block's (max, first id) into the running one: a block's
    ids all exceed the earlier blocks', so a tie keeps the running id."""
    take = value > best
    return jnp.where(take, value, best), jnp.where(take, value_id, best_id)


def _shard_kernel(
    params_ref,
    draft_ref,
    logits_ref,
    u_ref,
    out_ref,
    p_ref,
    *,
    rows,
    tp,
    lanes,
    width,
    vocab,
    keyed,
):
    """`_kernel` on ``logits_ref [tp, rows, lanes]``: up to 8 rows at a time
    on sublanes, each pass a sweep over the ``tp`` shard blocks with the
    per-row values (max, sums, threshold) in ``[n, 1]`` vectors. ``p_ref``:
    VMEM scratch ``[tp, 8, lanes]`` f32 holding the group's probabilities.
    ``u_ref``: stream keys ``[rows]`` in SMEM (``keyed``) or uniforms
    ``[tp, rows, lanes]`` in VMEM."""
    for lo in range(0, rows, ROWS):
        n = min(ROWS, rows - lo)
        shape = (n, lanes)
        col = lax.broadcasted_iota(jnp.int32, shape, 1)
        temperature = _row_vector(params_ref, 0, lo, n, jnp.float32)
        top_p = _row_vector(params_ref, 1, lo, n, jnp.float32)
        draft = _row_vector(draft_ref, None, lo, n, jnp.int32)
        key = _row_vector(u_ref, None, lo, n, jnp.int32) if keyed else None
        denom = temperature + TEMPERATURE_EPS

        def ids_of(g, col=col):
            return g * width + col

        def valid_of(g, col=col):
            return (col < width) & (ids_of(g) < vocab)

        def logits_of(g, lo=lo, n=n):
            x = logits_ref[g, pl.ds(lo, n), :].astype(jnp.float32)
            return jnp.where(valid_of(g), x, -jnp.inf)

        def row_max(x):
            return jnp.max(x, axis=1, keepdims=True)

        def row_min(x):
            return jnp.min(x, axis=1, keepdims=True)

        def row_sum(x):
            return jnp.sum(x, axis=1, keepdims=True)

        neg = jnp.full((n, 1), -jnp.inf, jnp.float32)
        big = jnp.full((n, 1), _BIG, jnp.int32)
        zero = jnp.zeros((n, 1), jnp.float32)

        def max_pass(g, carry):
            best, best_id = carry
            x = logits_of(g)
            m = row_max(x)
            first = row_min(jnp.where(x == m, ids_of(g), _BIG))
            return _first_max(best, best_id, m, first)

        x_max, argmax = lax.fori_loop(0, tp, max_pass, (neg, big))

        def exp_pass(g, total, n=n):
            e = jnp.exp(logits_of(g) / denom - x_max / denom)
            p_ref[g, pl.ds(0, n), :] = e
            return total + row_sum(e)

        e_sum = lax.fori_loop(0, tp, exp_pass, zero)

        def norm_pass(g, carry, n=n):
            p_ref[g, pl.ds(0, n), :] = p_ref[g, pl.ds(0, n), :] / e_sum
            return carry

        lax.fori_loop(0, tp, norm_pass, 0)

        def probs(g, n=n):
            return p_ref[g, pl.ds(0, n), :]

        bits = jnp.zeros((n, 1), jnp.int32)
        for bit in reversed(range(_THRESHOLD_BITS)):
            mid = bits | (1 << bit)
            t = lax.bitcast_convert_type(mid, jnp.float32)

            def mass_pass(g, total, t=t):
                p = probs(g)
                return total + row_sum(jnp.where(p >= t, p, 0.0))

            mass = lax.fori_loop(0, tp, mass_pass, zero)
            bits = jnp.where(mass < top_p, bits, mid)
        threshold = jnp.where(
            top_p < 1.0, lax.bitcast_convert_type(bits, jnp.float32), -1.0
        )

        def kept_pass(g, total):
            p = probs(g)
            return total + row_sum(jnp.where(p >= threshold, p, 0.0))

        kept_sum = lax.fori_loop(0, tp, kept_pass, zero)

        def score_pass(g, carry, lo=lo, n=n):
            best, best_id, q_max = carry
            p = probs(g)
            ids = ids_of(g)
            kept = jnp.where(p >= threshold, p, 0.0)
            q = jnp.where(ids == draft, 0.0, kept / kept_sum)
            if keyed:
                u = uniform_from_key(ids, key)
            else:
                u = u_ref[g, pl.ds(lo, n), :]
            u = jnp.clip(u, _TINY, 1.0 - _EPS)
            score = jnp.where(valid_of(g), q / (-jnp.log(u) + _TINY), 0.0)
            s = row_max(score)
            first = row_min(jnp.where(score == s, ids, _BIG))
            best, best_id = _first_max(best, best_id, s, first)
            return best, best_id, jnp.maximum(q_max, row_max(q))

        _, token, q_max = lax.fori_loop(
            0, tp, score_pass, (neg, big, jnp.zeros((n, 1), jnp.float32))
        )
        sampled = (temperature != 0.0) & (q_max > 0.0)
        result = jnp.where(sampled, token, argmax)
        out_ref[pl.ds(lo, n), :] = jnp.broadcast_to(result, (n, 128))


def supports_shards(logits_shape: tuple[int, ...]) -> bool:
    _, rows, lanes = logits_shape
    return rows > 0 and lanes % 128 == 0


def top_p_rows_shards(
    logits: jax.Array,
    recover_u: jax.Array,
    params: jax.Array,
    draft: jax.Array,
    row_width: int,
    vocab: int,
    interpret: bool = False,
) -> jax.Array:
    """`top_p_rows` on a vocab-parallel head's gathered logits ``[tp, rows,
    lanes]`` (shard g, row r: vocab ids ``g * row_width + w`` for ``w <
    row_width``, columns past it and ids at or past ``vocab`` padding; lanes
    a multiple of 128), any row count. ``recover_u``: int32 ``[rows]`` stream
    keys, or f32 uniforms laid out like ``logits``. Returns int32
    ``[round_up(rows, 8), 128]``, row r's token in sublane r."""
    tp, rows, lanes = logits.shape
    if not supports_shards(logits.shape):
        raise ValueError(f"top_p_rows_shards does not take logits {logits.shape}")
    keyed = recover_u.ndim == 1
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    smem = pl.BlockSpec(memory_space=pltpu.SMEM)
    out_rows = -(-rows // ROWS) * ROWS
    return pl.pallas_call(
        functools.partial(
            _shard_kernel,
            rows=rows,
            tp=tp,
            lanes=lanes,
            width=row_width,
            vocab=vocab,
            keyed=keyed,
        ),
        in_specs=[smem, smem, vmem, smem if keyed else vmem],
        out_specs=vmem,
        out_shape=jax.ShapeDtypeStruct((out_rows, 128), jnp.int32),
        scratch_shapes=[pltpu.VMEM((tp, min(rows, ROWS), lanes), jnp.float32)],
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=48 << 20),
        interpret=interpret,
    )(params, draft, logits, recover_u)
