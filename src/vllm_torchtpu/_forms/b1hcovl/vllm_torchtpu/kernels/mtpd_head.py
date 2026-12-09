# SPDX-License-Identifier: Apache-2.0
"""q38 MTPD (ROOF-DEC R7): the MTP draft head of one tensor-parallel rank as one Pallas weight-streaming kernel.

With VLLM_TPU_DRAFT_TOP_TOKENS the draft's token is the vocabulary-parallel argmax (runner/greedy_top_tokens.py): each rank
takes ``hidden @ W_shard.T`` over its LM-head slice and keeps the largest logit and its first index; only (value, id) pairs
are gathered. XLA runs that matmul and reduce as one fusion (``convolution_reduce_fusion``, vLLM layers/utils.py:90) at
62.9 us per call at 32 rows for a 158.9 MB shard (31,040 x 2,560 bf16), 68 % of the HBM rate (picrd3, b3 decode, b128).

This kernel streams the shard in vocab tiles of ``tile`` rows (double-buffered by the Pallas pipeline) against the
VMEM-resident hidden rows and keeps a running (maximum, first index) per hidden row in VMEM scratch:

* each tile: ``acc = W_tile @ hidden.T`` with the whole K = hidden width in one MXU contraction per output element
  (``kstrat='full'``), or in explicit K chunks of 256 / 512 summed in f32 in K order (``'k256'`` / ``'k512'``);
* ``mode='r16'`` rounds the f32 accumulators to bf16 before the compare (the dot's HLO output type), ``mode='f32'``
  compares the f32 accumulators (what an XLA fusion may do under excess precision);
* inside a tile the first row attaining the maximum wins; across tiles only a strictly larger maximum replaces the running
  one; so ties resolve to the lowest vocab id, as ``torch.argmax`` over the full logits does;
* rows at or past ``valid`` (LM-head vocab padding, a ragged last tile) never win.

Exactness: the draft must keep its shipped numerics (IX). bf16 x bf16 products are exact in f32; the per-element result is
bitwise equal to XLA's dot when the K accumulation order matches. Which (mode, kstrat) equals the served XLA fusion on device
is measured, never assumed (scratch/roofdec/mtpd kit, numerics block); a mode that is not bitwise must not be served.

The hidden rows are padded to a multiple of 128 (they sit on the lanes of the [tile, rows] accumulator); every output column
depends on its own hidden row only, so padding cannot change a real row. Default off: nothing imports this module unless
VLLM_TPU_MTPD_HEAD is set (spec_decode/mtpd_head.py).
"""

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

MODES = ("r16", "f32")
KSTRATS = ("full", "k256", "k512")
# Vocab rows per grid step. 1552 = 16 * 97 divides the 31,040-row shard of a 248,320-token vocabulary at TP 8 exactly
# (20 steps, no ragged tile) and keeps two weight buffers (2 x 7.9 MB) under the default scoped VMEM limit.
DEFAULT_TILE = 1552
TILES = (1552, 3104)
LANE = 128
NO_INDEX = 2**31 - 1
_NT = (((1,), (1,)), ((), ()))


def kernel_name(mode: str, kstrat: str, tile: int) -> str:
    return f"q38_mtpd_head_{mode}_{kstrat}_t{tile}"


def check_config(mode: str, kstrat: str, tile: int) -> None:
    if mode not in MODES:
        raise ValueError(f"MTPD head mode {mode!r}: must be one of {MODES}")
    if kstrat not in KSTRATS:
        raise ValueError(f"MTPD head K strategy {kstrat!r}: must be one of {KSTRATS}")
    if tile not in TILES:
        raise ValueError(f"MTPD head tile {tile!r}: must be one of {TILES}")


def padded_rows(rows: int) -> int:
    return max(LANE, -(-rows // LANE) * LANE)


def _accumulate(w, x, kstrat: str, hidden: int):
    """f32 [tile, rows] = w [tile, H] @ x [rows, H].T, K in increasing order."""
    if kstrat == "full":
        return jax.lax.dot_general(w, x, _NT, preferred_element_type=jnp.float32)
    step = 256 if kstrat == "k256" else 512
    acc = None
    for k0 in range(0, hidden, step):
        part = jax.lax.dot_general(
            w[:, k0 : k0 + step], x[:, k0 : k0 + step], _NT, preferred_element_type=jnp.float32
        )
        acc = part if acc is None else acc + part
    return acc


def _kernel(w_ref, x_ref, val_ref, idx_ref, best_v, best_i, *, tile, valid, mode, kstrat, hidden, mask):
    j = pl.program_id(0)

    @pl.when(j == 0)
    def _init():
        best_v[...] = jnp.full(best_v.shape, -jnp.inf, jnp.float32)
        best_i[...] = jnp.zeros(best_i.shape, jnp.int32)

    acc = _accumulate(w_ref[...], x_ref[...], kstrat, hidden)
    s = acc.astype(jnp.bfloat16).astype(jnp.float32) if mode == "r16" else acc
    row = j * tile + jax.lax.broadcasted_iota(jnp.int32, s.shape, 0)
    if mask:
        s = jnp.where(row < valid, s, -jnp.inf)
    m = jnp.max(s, axis=0, keepdims=True)
    first = jnp.min(jnp.where(s == m, row, NO_INDEX), axis=0, keepdims=True)
    better = m > best_v[...]
    best_i[...] = jnp.where(better, first, best_i[...])
    best_v[...] = jnp.where(better, m, best_v[...])
    val_ref[...] = best_v[...]
    idx_ref[...] = best_i[...]


def draft_head(hidden, weight, valid: int, *, mode: str = "r16", kstrat: str = "full", tile: int = DEFAULT_TILE,
               interpret: bool = False):
    """(value f32 [rows], index int32 [rows]): per hidden row the largest of ``hidden @ weight[:valid].T`` (rounded as
    ``mode`` says) and its first index in [0, valid). ``hidden`` [rows, H] and ``weight`` [vocab_rows, H] are bf16."""
    check_config(mode, kstrat, tile)
    rows, hdim = hidden.shape
    vrows, wdim = weight.shape
    if hdim != wdim or hidden.dtype != jnp.bfloat16 or weight.dtype != jnp.bfloat16:
        raise ValueError(f"MTPD head wants bf16 [rows, H] x bf16 [V, H], got {hidden.dtype}{hidden.shape} x "
                         f"{weight.dtype}{weight.shape}")
    if not 0 < valid <= vrows:
        raise ValueError(f"MTPD head valid rows {valid} outside (0, {vrows}]")
    rp = padded_rows(rows)
    x = jnp.pad(hidden, ((0, rp - rows), (0, 0))) if rp != rows else hidden
    steps = pl.cdiv(valid, tile)
    kern = functools.partial(_kernel, tile=tile, valid=valid, mode=mode, kstrat=kstrat, hidden=hdim,
                             mask=bool(valid % tile))
    # two weight buffers + the (double-buffered) hidden block + headroom for the [tile, rows] f32 temporaries; set for every
    # tile (a TensorCore's default scoped VMEM limit may be below two 7.9 MB buffers); v7x has 64 MiB per TensorCore.
    vmem = min(56 * 2**20, 2 * tile * hdim * 2 + 4 * rp * hdim + 16 * 2**20)
    val, idx = pl.pallas_call(
        kern,
        grid=(steps,),
        in_specs=[pl.BlockSpec((tile, hdim), lambda j: (j, 0)), pl.BlockSpec((rp, hdim), lambda j: (0, 0))],
        out_specs=[pl.BlockSpec((1, rp), lambda j: (0, 0)), pl.BlockSpec((1, rp), lambda j: (0, 0))],
        out_shape=[jax.ShapeDtypeStruct((1, rp), jnp.float32), jax.ShapeDtypeStruct((1, rp), jnp.int32)],
        scratch_shapes=[pltpu.VMEM((1, rp), jnp.float32), pltpu.VMEM((1, rp), jnp.int32)],
        compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",), vmem_limit_bytes=vmem),
        name=kernel_name(mode, kstrat, tile),
        interpret=interpret,
    )(weight, x)
    return val[0, :rows], idx[0, :rows]


def reference_head(hidden, weight, valid: int, *, mode: str = "r16"):
    """The plain-XLA statement of the same contract (the kit's and the CPU check's reference)."""
    acc = jax.lax.dot_general(weight[:valid], hidden, _NT, preferred_element_type=jnp.float32)
    s = acc.astype(jnp.bfloat16).astype(jnp.float32) if mode == "r16" else acc
    m = jnp.max(s, axis=0)
    row = jax.lax.broadcasted_iota(jnp.int32, s.shape, 0)
    first = jnp.min(jnp.where(s == m[None, :], row, NO_INDEX), axis=0)
    return m, first
