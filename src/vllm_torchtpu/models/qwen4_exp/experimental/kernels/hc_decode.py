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

# Provenance: copied from src/vllm_torchtpu/kernels/qwen4_exp/hc_decode.py at
# 5e8bbc8ff07b16beb8b08920ebe5a5a29a294d65.
#   Owned by models/qwen4_exp from this copy on.
"""Decode-sized HyperConnection mix as one Pallas call per call site.

At decode token counts the HC math (per-branch RMS norm, the low-rank
down/SiLU/up gate, the sigmoid-weighted branch mean and the combine's
injection gate) is a chain of ~15 tiny XLA fusions per call that are
dominated by launch and HBM round trips. This kernel streams the layer's
HC weights into VMEM once per call (one DMA per branch slice, overlapped
with the normalization) and keeps every intermediate on chip.

It reproduces the TorchTPU eager path's rounding boundaries (see
``GatedResidual.mix``/``combine`` in models/vllm/qwen4_exp/hyperconnection.py):

* norm = bf16(f32(x) * rsqrt(mean(x^2) + eps) * (1 + f32(w))) per branch
* gate = bf16(silu(f32(bf16(norm @ down^T) / hc)))
* mixed = bf16(sum_b(sigmoid(f32(bf16(gate @ up_b^T))) * f32(norm_b)) / hc)
* injection = 2 * sigmoid(f32(bf16(norm @ inject^T)) / hc), kept in f32

so it only differs from XLA by the matmul accumulation order and the
transcendental implementations (ulp level).

With ``prologue=True`` the kernel first applies the previous HC's combine,
h = bf16(f32(residual) + f32(block) * injection[:, b]), writes h (the next
residual) and mixes it; this fuses attn-combine with mlp-mix.
"""

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from .. import envs

MAX_TOKENS = 512
_SINGLE_TILE_MAX = 128
_ROW_CHUNK = 32
_TILE_ROWS_MULTIPLE = 16


def decode_tile_rows(value: int) -> int:
    """Validated ``TPU_QWEN4_HC_DECODE_TILE_ROWS``: 0 (off) or a multiple of 16
    in [128, MAX_TOKENS]."""
    rows = int(value)
    if rows == 0:
        return 0
    if rows < _SINGLE_TILE_MAX or rows > MAX_TOKENS or rows % _TILE_ROWS_MULTIPLE:
        raise ValueError(
            f"TPU_QWEN4_HC_DECODE_TILE_ROWS={rows}: must be 0 (off) or a multiple of "
            f"{_TILE_ROWS_MULTIPLE} in [{_SINGLE_TILE_MAX}, {MAX_TOKENS}]"
        )
    return rows


def decode_token_tile(tokens: int) -> int | None:
    """Token tile for ``tokens`` rows, or None when the kernel does not apply."""
    if tokens < 1 or tokens > MAX_TOKENS:
        return None
    # Exclusive: 128 rows take the 128-row tile below, the same tile. Called
    # with the traced token count, this keeps the 128 bucket a lower bound of
    # the trace (see compilation/shape_variants.py on half-open token gates).
    if tokens < _SINGLE_TILE_MAX:
        return tokens
    for tile in (128, 64, 32, 16):
        if tokens % tile == 0:
            return tile
    return None


def decode_kernel_tile(tokens: int, max_tile: int = 0) -> int | None:
    """Row tile the kernel runs for a concrete ``tokens``, or None.

    ``max_tile`` 0 takes ``decode_token_tile``. Otherwise ``tokens`` of at
    least 128 split into the fewest equal tiles of at most ``max_tile`` rows
    that are a multiple of 16 (192 rows: one tile, 448: two of 224).
    """
    tile = decode_token_tile(tokens)
    if tile is None or not max_tile or tokens < _SINGLE_TILE_MAX:
        return tile
    for count in range(-(-tokens // max_tile), tokens // tile):
        if tokens % count == 0 and (tokens // count) % _TILE_ROWS_MULTIPLE == 0:
            return tokens // count
    return tile


DECODE_XLA_MAX_ROWS_ENV = "VLLM_TPU_HC_XLA_MAX_ROWS"
_HCX_LIMITS = (128, 256, 512)


def decode_xla_max_rows() -> int:
    """The HCX row limit: 0 (off) when unset, else 128, 256 or 512."""
    value = str(envs.VLLM_TPU_HC_XLA_MAX_ROWS or "").strip()
    if not value:
        return 0
    try:
        rows = int(value)
    except ValueError as exc:
        raise ValueError(
            f"Invalid value '{value}' for {DECODE_XLA_MAX_ROWS_ENV}: "
            "must be an integer."
        ) from exc
    if rows < 1:
        raise ValueError(f"{DECODE_XLA_MAX_ROWS_ENV} must be >= 1, got {rows}")
    if rows not in _HCX_LIMITS:
        raise ValueError(
            f"{DECODE_XLA_MAX_ROWS_ENV}={rows}: only 128, 256 and 512 are accepted"
        )
    return rows


def decode_xla_applies(tokens: int, limit: int | None = None) -> bool:
    """True when an HC mix of ``tokens`` rows takes the XLA path under HCX."""
    if limit is None:
        limit = decode_xla_max_rows()
    return limit > 0 and tokens % (2 * limit) != 0


DECODE_FUSED_MAX_ROWS_ENV = "VLLM_TPU_HC_DECODE_FUSED_MAX_ROWS"
DECODE_FUSED_FLOOR_ROWS = 128
_BAND_MIN_GAP = 16
_GUARD_NEUTRAL_LO = _SINGLE_TILE_MAX
_GUARD_NEUTRAL_HI = (0, 2 * _SINGLE_TILE_MAX)


def _rows_int(value: str, part: str) -> int:
    try:
        return int(part)
    except ValueError as exc:
        raise ValueError(
            f"Invalid value '{value}' for {DECODE_FUSED_MAX_ROWS_ENV}: "
            "must be N or N:M with integers N and M."
        ) from exc


def decode_fused_max_rows() -> tuple[int, int]:
    """The HCGATE limits ``(N, M)``: ``(0, 0)`` (off) when unset, ``(128, 0)``
    for ``128``, or ``(128, 256)`` for ``128:256``."""
    value = str(envs.VLLM_TPU_HC_DECODE_FUSED_MAX_ROWS or "").strip()
    if not value:
        return 0, 0
    parts = value.split(":")
    if len(parts) > 2:
        raise ValueError(
            f"Invalid value '{value}' for {DECODE_FUSED_MAX_ROWS_ENV}: at most one ':'."
        )
    lo = _rows_int(value, parts[0])
    hi = _rows_int(value, parts[1]) if len(parts) == 2 else 0
    if lo < 1:
        raise ValueError(f"{DECODE_FUSED_MAX_ROWS_ENV} must be >= 1, got {lo}")
    if len(parts) == 2 and not (lo + _BAND_MIN_GAP <= hi <= MAX_TOKENS):
        raise ValueError(
            f"{DECODE_FUSED_MAX_ROWS_ENV}={value}: M must satisfy "
            f"N + {_BAND_MIN_GAP} <= M <= {MAX_TOKENS}"
        )
    if lo < DECODE_FUSED_FLOOR_ROWS and decode_xla_max_rows() < DECODE_FUSED_FLOOR_ROWS:
        raise ValueError(
            f"{DECODE_FUSED_MAX_ROWS_ENV}={value}: N < {DECODE_FUSED_FLOOR_ROWS} needs "
            f"{DECODE_XLA_MAX_ROWS_ENV} >= {DECODE_FUSED_FLOOR_ROWS}"
        )
    if lo != _GUARD_NEUTRAL_LO or hi not in _GUARD_NEUTRAL_HI:
        raise ValueError(
            f"{DECODE_FUSED_MAX_ROWS_ENV}={value}: only 128 and 128:256 are accepted"
        )
    return lo, hi


def decode_fused_allows(tokens: int, limit) -> bool:
    """Whether HCGATE allows an HC of ``tokens`` rows to take the fused decode
    kernel.

    Uses half-open bounds to stay guard-neutral with ``decode_token_tile``'s
    ``tokens < _SINGLE_TILE_MAX`` (128); a literal ``tokens <= 128`` combined
    with ``tokens >= 128`` specializes ``tokens`` to the constant 128 under
    Dynamo. When ``VLLM_TPU_MK_WHOLESTEP_B96_FAST`` is enabled with ``hi == 0``
    and ``lo == _SINGLE_TILE_MAX``, ``tokens < 2 * lo and tokens %
    _SINGLE_TILE_MAX == 0`` extends the fused decode boundary inclusively
    through 128 without pinning ``SymInt`` to constant 128.
    """
    lo, hi = (limit, 0) if isinstance(limit, int) else limit
    if lo <= 0:
        return True
    if bool(envs.VLLM_TPU_MK_WHOLESTEP_B96_FAST) and hi == 0:
        if lo == _SINGLE_TILE_MAX:
            return tokens < lo or (
                tokens < 2 * lo and tokens % _SINGLE_TILE_MAX == 0
            )
        return tokens <= lo
    return tokens < lo or (hi > 0 and tokens % _SINGLE_TILE_MAX == 0)


def _kernel(
    *refs,
    branches: int,
    hidden: int,
    eps: float,
    prologue: bool,
    inject: bool,
    chunk_tail: bool = False,
    up_transposed: bool = False,
    chunk_up_t: bool = False,
):
    refs_list: list = list(refs)
    prev_ref = block_ref = prev_inj_ref = x_ref = None
    if prologue:
        prev_ref, block_ref, prev_inj_ref = refs_list[:3]
        refs_list = refs_list[3:]
    else:
        x_ref = refs_list.pop(0)
    w_hbm, down_hbm, up_hbm = refs_list[:3]
    refs_list = refs_list[3:]
    injw_hbm = refs_list.pop(0) if inject else None
    mixed_ref = refs_list.pop(0)
    inj_ref = refs_list.pop(0) if inject else None
    h_ref = refs_list.pop(0) if prologue else None
    w_vm, down_vm, up_vm = refs_list[:3]
    refs_list = refs_list[3:]
    injw_vm = refs_list.pop(0) if inject else None
    norm_vm = refs_list.pop(0)
    gate_vm = refs_list.pop(0) if chunk_up_t else None
    (sems,) = refs_list

    first = pl.program_id(0) == 0
    w_copy = pltpu.make_async_copy(w_hbm, w_vm, sems.at[0])
    down_copy = pltpu.make_async_copy(down_hbm, down_vm, sems.at[1])
    if up_transposed:
        up_copy = pltpu.make_async_copy(up_hbm, up_vm, sems.at[2])
        up_copies = None
        inj_sem_idx = 3
    else:
        up_copy = None
        up_copies = [
            pltpu.make_async_copy(
                up_hbm.at[pl.ds(b * hidden, hidden)],
                up_vm.at[pl.ds(b * hidden, hidden)],
                sems.at[2 + b],
            )
            for b in range(branches)
        ]
        inj_sem_idx = 2 + branches
    inj_copy = (
        pltpu.make_async_copy(injw_hbm, injw_vm, sems.at[inj_sem_idx])
        if inject
        else None
    )

    # Weights stay resident in scratch across token tiles: fetch them once.
    @pl.when(first)
    def _start_weights():
        w_copy.start()
        if inj_copy is not None:
            inj_copy.start()
        down_copy.start()
        if up_transposed:
            assert up_copy is not None
            up_copy.start()
        else:
            assert up_copies is not None
            for copy in up_copies:
                copy.start()

    def wait_first(copy):
        @pl.when(first)
        def _wait():
            copy.wait()

    def lane_column(values, column):
        # values[:, column:column + 1] as a masked lane reduction (exact:
        # one non-zero term), avoiding an unaligned lane slice.
        lanes = jax.lax.broadcasted_iota(jnp.int32, values.shape, 1)
        return jnp.sum(jnp.where(lanes == column, values, 0.0), axis=1, keepdims=True)

    nt = (((1,), (1,)), ((), ()))
    nn_dim = (((1,), (0,)), ((), ()))
    wait_first(w_copy)
    if inj_copy is not None:
        wait_first(inj_copy)

    def normalize_rows(offset, rows):
        """Norm (and combine prologue, injection gate) for ``rows`` rows."""
        weight = w_vm[...].astype(jnp.float32)
        block = prev_inj = None
        if prologue:
            assert block_ref is not None and prev_inj_ref is not None
            block = block_ref[pl.ds(offset, rows), :].astype(jnp.float32)
            prev_inj = prev_inj_ref[pl.ds(offset, rows), :]
        inj_terms: list[jax.Array | None] = [None] * branches
        for b in range(branches):
            start = b * hidden
            if prologue:
                assert (
                    prev_ref is not None
                    and h_ref is not None
                    and block is not None
                    and prev_inj is not None
                )
                h = (
                    prev_ref[pl.ds(offset, rows), pl.ds(start, hidden)].astype(
                        jnp.float32
                    )
                    + block * lane_column(prev_inj, b)
                ).astype(jnp.bfloat16)
                h_ref[pl.ds(offset, rows), pl.ds(start, hidden)] = h
                values = h.astype(jnp.float32)
            else:
                assert x_ref is not None
                values = x_ref[pl.ds(offset, rows), pl.ds(start, hidden)].astype(
                    jnp.float32
                )
            variance = jnp.sum(values * values, axis=-1, keepdims=True) / hidden
            normalized = values * jax.lax.rsqrt(variance + eps)
            norm = normalized * (1.0 + weight[None, start : start + hidden])
            norm = norm.astype(jnp.bfloat16)
            norm_vm[pl.ds(offset, rows), pl.ds(start, hidden)] = norm
            if inject:
                # The [T, hc] injection logits on the VPU: BF16 x BF16
                # products are exact in FP32; only the summation order
                # differs from the MXU.
                assert injw_vm is not None
                norm32 = norm.astype(jnp.float32)
                for j in range(branches):
                    row = injw_vm[pl.ds(j, 1), pl.ds(start, hidden)]
                    term = norm32 * row.astype(jnp.float32)
                    prev_term = inj_terms[j]
                    inj_terms[j] = term if prev_term is None else prev_term + term
        if inject:
            assert inj_ref is not None
            shape = (rows, branches)
            lanes = jax.lax.broadcasted_iota(jnp.int32, shape, 1)
            logits = jnp.zeros(shape, jnp.float32)
            for j in range(branches):
                term_j = inj_terms[j]
                assert term_j is not None
                column = jnp.sum(term_j, axis=1, keepdims=True)
                logits = jnp.where(lanes == j, column, logits)
            logits = logits.astype(jnp.bfloat16).astype(jnp.float32)
            inj_ref[pl.ds(offset, rows), :] = 2.0 * jax.nn.sigmoid(logits / branches)

    tile = norm_vm.shape[0]
    chunks, tail = divmod(tile, _ROW_CHUNK)
    if chunks >= 2 and (tail == 0 or (chunk_tail and tail % 16 == 0)):
        # Bound the live FP32 row working set like hc_full's 32-row loop; a
        # 16-row tail (tiles of 16 * odd rows) runs after the loop.
        def chunk(index, carry):
            normalize_rows(pl.multiple_of(index * _ROW_CHUNK, _ROW_CHUNK), _ROW_CHUNK)
            return carry

        jax.lax.fori_loop(0, chunks, chunk, jnp.int32(0))
        if tail:
            normalize_rows(chunks * _ROW_CHUNK, tail)
    else:
        normalize_rows(0, tile)

    wait_first(down_copy)
    down_acc = jax.lax.dot_general(
        norm_vm[...],
        down_vm[...],
        dimension_numbers=nt,
        preferred_element_type=jnp.float32,
    )

    gate = (down_acc.astype(jnp.bfloat16) / branches).astype(jnp.bfloat16)
    gate = jax.nn.silu(gate.astype(jnp.float32)).astype(jnp.bfloat16)
    if up_transposed:
        assert up_copy is not None
        wait_first(up_copy)
        if chunk_up_t:
            assert gate_vm is not None
            gate_vm[...] = gate

            def mix_up_rows(offset, rows):
                logits = (
                    jax.lax.dot_general(
                        gate_vm[pl.ds(offset, rows), :],
                        up_vm[...],
                        dimension_numbers=nn_dim,
                        preferred_element_type=jnp.float32,
                    )
                    .astype(jnp.bfloat16)
                    .astype(jnp.float32)
                )
                sig = jax.nn.sigmoid(logits)
                mixed_chunk = None
                for b in range(branches):
                    start = b * hidden
                    norm_b = norm_vm[
                        pl.ds(offset, rows), pl.ds(start, hidden)
                    ].astype(jnp.float32)
                    term = sig[:, start : start + hidden] * norm_b
                    mixed_chunk = term if mixed_chunk is None else mixed_chunk + term
                assert mixed_chunk is not None
                mixed_ref[pl.ds(offset, rows), :] = (
                    mixed_chunk / branches
                ).astype(jnp.bfloat16)

            def up_chunk(index, carry):
                mix_up_rows(
                    pl.multiple_of(index * _ROW_CHUNK, _ROW_CHUNK), _ROW_CHUNK
                )
                return carry

            jax.lax.fori_loop(0, chunks, up_chunk, jnp.int32(0))
            if tail:
                mix_up_rows(chunks * _ROW_CHUNK, tail)
            return
        logits = (
            jax.lax.dot_general(
                gate,
                up_vm[...],
                dimension_numbers=nn_dim,
                preferred_element_type=jnp.float32,
            )
            .astype(jnp.bfloat16)
            .astype(jnp.float32)
        )
        weighted = jax.nn.sigmoid(logits) * norm_vm[...].astype(jnp.float32)
        mixed = weighted[:, :hidden]
        for b in range(1, branches):
            start = b * hidden
            mixed = mixed + weighted[:, start : start + hidden]
    else:
        assert up_copies is not None
        mixed = None
        for b in range(branches):
            start = b * hidden
            wait_first(up_copies[b])
            logits = (
                jax.lax.dot_general(
                    gate,
                    up_vm[pl.ds(start, hidden), :],
                    dimension_numbers=nt,
                    preferred_element_type=jnp.float32,
                )
                .astype(jnp.bfloat16)
                .astype(jnp.float32)
            )
            weighted = jax.nn.sigmoid(logits) * norm_vm[:, pl.ds(start, hidden)].astype(
                jnp.float32
            )
            mixed = weighted if mixed is None else mixed + weighted
    assert mixed is not None
    mixed_ref[...] = (mixed / branches).astype(jnp.bfloat16)


def hc_decode_mix(
    x,
    weight,
    down,
    up,
    inject_weight=None,
    *,
    branches: int,
    hidden: int,
    eps: float,
    block=None,
    prev_injection=None,
    max_tile: int = 0,
    interpret=False,
    up_transposed: bool = False,
):
    """Fused HC mix for at most ``MAX_TOKENS`` rows.

    ``x`` is the [T, hc*H] hyper input, or with ``block``/``prev_injection``
    the previous HC's residual that is combined first. Returns
    ``(mixed, injection)`` (``injection`` is None without ``inject_weight``),
    plus the combined hyper input when ``block`` is given. ``max_tile``: see
    ``decode_kernel_tile`` (TPU_QWEN4_HC_DECODE_TILE_ROWS).
    """
    safe_chunk = bool(envs.VLLM_TPU_B128_HC_DECODE_SAFE)
    return _hc_decode_mix(
        x,
        weight,
        down,
        up,
        inject_weight,
        block,
        prev_injection,
        branches=branches,
        hidden=hidden,
        eps=eps,
        max_tile=max_tile,
        interpret=interpret,
        up_transposed=up_transposed,
        safe_chunk=safe_chunk,
    )


@functools.partial(
    jax.jit,
    static_argnames=(
        "branches",
        "hidden",
        "eps",
        "max_tile",
        "interpret",
        "up_transposed",
        "safe_chunk",
    ),
)
def _hc_decode_mix(
    x,
    weight,
    down,
    up,
    inject_weight,
    block,
    prev_injection,
    *,
    branches,
    hidden,
    eps,
    max_tile=0,
    interpret=False,
    up_transposed=False,
    safe_chunk=False,
):
    tokens, width = x.shape
    lowrank = down.shape[0]
    if (block is None) != (prev_injection is None):
        raise ValueError(
            "HC decode combine prologue requires both block and prev_injection"
        )
    prologue = block is not None
    inject = inject_weight is not None
    tile = decode_kernel_tile(tokens, max_tile)
    expected_up_shape = (lowrank, width) if up_transposed else (width, lowrank)
    if (
        tile is None
        or width != branches * hidden
        or hidden % 128
        or weight.shape != (width,)
        or down.shape != (lowrank, width)
        or up.shape != expected_up_shape
        or (inject and inject_weight.shape != (branches, width))
        or (prologue and block.shape != (tokens, hidden))
        or (prologue and prev_injection.shape != (tokens, branches))
        or (prologue and prev_injection.dtype != jnp.float32)
        or any(
            a.dtype != jnp.bfloat16
            for a in (x, weight, down, up)
            + (() if inject_weight is None else (inject_weight,))
            + (() if block is None else (block,))
        )
    ):
        raise ValueError("HC decode mix requires BF16 decode-sized token tiles")

    def rows(cols):
        return pl.BlockSpec((tile, cols), lambda i: (i, 0))

    hbm = pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM)
    in_specs = (
        [rows(width), rows(hidden), rows(branches)] if prologue else [rows(width)]
    )
    in_specs += [hbm] * (4 if inject else 3)
    out_specs = [rows(hidden)]
    out_shape = [jax.ShapeDtypeStruct((tokens, hidden), jnp.bfloat16)]
    if inject:
        out_specs.append(rows(branches))
        out_shape.append(jax.ShapeDtypeStruct((tokens, branches), jnp.float32))
    if prologue:
        out_specs.append(rows(width))
        out_shape.append(jax.ShapeDtypeStruct((tokens, width), jnp.bfloat16))
    scratch = [
        pltpu.VMEM((width,), jnp.bfloat16),
        pltpu.VMEM((lowrank, width), jnp.bfloat16),
        pltpu.VMEM(expected_up_shape, jnp.bfloat16),
    ]
    if inject:
        scratch.append(pltpu.VMEM((branches, width), jnp.bfloat16))
    num_sems = 4 if up_transposed else (3 + branches)
    up_chunks, up_tail = divmod(tile, _ROW_CHUNK)
    chunk_up_t = bool(
        safe_chunk
        and up_transposed
        and tile > _SINGLE_TILE_MAX
        and up_chunks >= 2
        and (up_tail == 0 or up_tail % _TILE_ROWS_MULTIPLE == 0)
    )
    scratch.append(pltpu.VMEM((tile, width), jnp.bfloat16))
    if chunk_up_t:
        scratch.append(pltpu.VMEM((tile, lowrank), jnp.bfloat16))
    scratch.append(pltpu.SemaphoreType.DMA((num_sems,)))
    args = [x, block, prev_injection] if prologue else [x]
    args += [weight, down, up] + ([inject_weight] if inject else [])
    out_bytes = tokens * hidden * 2
    if inject:
        out_bytes += tokens * branches * 4
    if prologue:
        out_bytes += tokens * width * 2
    outs = pl.pallas_call(
        functools.partial(
            _kernel,
            branches=branches,
            hidden=hidden,
            eps=eps,
            prologue=prologue,
            inject=inject,
            chunk_tail=bool(max_tile),
            up_transposed=up_transposed,
            chunk_up_t=chunk_up_t,
        ),
        grid=(tokens // tile,),
        in_specs=in_specs,
        out_specs=out_specs,
        out_shape=out_shape,
        scratch_shapes=scratch,
        compiler_params=pltpu.CompilerParams(
            # Weights are fetched on the first tile only: keep tiles in order.
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=56 << 20,
        ),
        cost_estimate=pl.CostEstimate(
            flops=4 * tokens * width * lowrank
            + tokens * (7 * width + branches + 2 * lowrank)
            + (2 * tokens * width * branches if inject else 0)
            + (2 * tokens * width if prologue else 0),
            transcendentals=tokens
            * (branches + lowrank + width + (branches if inject else 0)),
            bytes_accessed=sum(a.size * a.dtype.itemsize for a in args if a is not None)
            + out_bytes,
        ),
        interpret=interpret,
        name=(
            f"qwen4exp_hc_decode{'_combine' if prologue else ''}"
            f"{'_ut' if up_transposed else ''}"
        ),
    )(*args)
    mixed = outs[0]
    injection = outs[1] if inject else None
    if prologue:
        return mixed, injection, outs[-1]
    return mixed, injection
