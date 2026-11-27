# SPDX-License-Identifier: Apache-2.0
"""q38 HCFLOOR: floor-class decode HC body with K-major weights (microbench only; nothing wires it).

The decode HC combine + mix of ``hc_decode.py`` / ``hc_decode_wide.py`` (mode 1 + the INJ-MXU fold),
with the weights stored K-major so the MXU takes plain (not transposed) pushes:

* ``hdn`` [hc*H, D] = [down^T | inject^T | 0], D = round_up(lowrank + hc, 128) (the ox megakernel's
  ``<name>_hdn`` layout, megakernel_runtime/qwen38_weights.py ``_hc_mix_operands``);
* ``hup`` [lowrank, hc*H] = up^T (branch b = lanes [b*H, (b+1)*H)).

Rounding boundaries are the fold kernel's (hc_decode_wide.py mode 1, fold):

* h = bf16(f32(prev) + f32(block) * injection_prev[:, b])            (combine prologue)
* norm = bf16(f32(h) * rsqrt(mean(h^2) + eps) * (1 + f32(w)))         per branch
* y = norm @ hdn (f32); gate = bf16(silu(f32(bf16(bf16(y[:, :lr]) / hc))))
* injection = 2 * sigmoid(f32(bf16(y[:, lr + j])) / hc)               (folded columns)
* mixed = bf16(sum_b sigmoid(f32(bf16(gate @ hup_b))) * f32(norm_b) / hc)

Only the MXU operand orientation differs from the fold kernel (and the f32 accumulation order inside
the MXU may differ with it), so the class versus the served kernel is NB until a device check says
otherwise.

Entry points (all take ``prev`` [T, hc*H] bf16, ``block`` [T, H] bf16, ``prev_injection`` [T, hc] f32):

* ``hc_floor_loop``: ONE pallas_call that runs the combine + mix ``layers`` times in a rolled
  ``fori_loop`` on VMEM-resident rows and ONE VMEM-resident weight set; iteration i's (h, mixed,
  injection) feed iteration i + 1 (the chain of the COLLHC bench, inside one call). The per-iteration
  cost is the fused-equivalent body cost: no call boundary, no row I/O, no weight stream.
* ``hc_floor_loop_stream``: as ``hc_floor_loop`` but every iteration has its OWN weight set, streamed HBM -> VMEM
  in the loop with a 2-deep prefetch (iteration i + 1's copies start before iteration i computes). The
  per-iteration cost shows whether the weight stream hides under the body (bench descriptive arm F-LOOP-S).
* ``hc_floor_call``: one call per site; rows through the Pallas pipeline. ``weights="dma"`` copies the
  weights HBM -> VMEM in the call (the streamed form); ``weights="none"`` never copies them (values not
  judged; the analogue of the COLLHC PR probe).
* ``kmajor_weights``: the host-side packing from the served [out, in] tensors.
"""

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

LANES = 128
NN = (((1,), (0,)), ((), ()))


def down_cols(lowrank: int, branches: int) -> int:
    return -(-(lowrank + branches) // LANES) * LANES


def kmajor_weights(weight, down, up, inject):
    """(w [1, W], hdn [W, D], hup [lowrank, W]) from the served w [W], down [lr, W], up [W, lr],
    inject [hc, W] (bf16; exact copies, zero pad)."""
    lowrank, width = down.shape
    branches = inject.shape[0]
    d = down_cols(lowrank, branches)
    hdn = jnp.concatenate([down.T, inject.T], axis=1)
    hdn = jnp.pad(hdn, ((0, 0), (0, d - lowrank - branches)))
    return weight.reshape(1, width), hdn.astype(jnp.bfloat16), up.T.astype(jnp.bfloat16)


def _lane_column(values, column):
    """values[:, column:column + 1] as a masked lane reduction (exact: one non-zero term)."""
    lanes = jax.lax.broadcasted_iota(jnp.int32, values.shape, 1)
    return jnp.sum(jnp.where(lanes == column, values, 0.0), axis=1, keepdims=True)


def _mix_step(h_ref, mx_ref, inj_ref, w_ref, hdn_ref, hup_ref, norm_vm, *, branches, hidden, lowrank, eps, neg):
    """One combine + mix on VMEM refs, in place: h_ref (prev -> h), mx_ref (block -> mixed),
    inj_ref (prev injection -> injection)."""
    rows = h_ref.shape[0]
    weight = w_ref[...].astype(jnp.float32)
    block = mx_ref[...].astype(jnp.float32)
    pinj = inj_ref[...]
    for b in range(branches):
        sl = pl.ds(b * hidden, hidden)
        h = (h_ref[:, sl].astype(jnp.float32) + block * _lane_column(pinj, b)).astype(jnp.bfloat16)
        h_ref[:, sl] = h
        x = h.astype(jnp.float32)
        var = jnp.sum(x * x, axis=-1, keepdims=True) / hidden
        norm = (x * jax.lax.rsqrt(var + eps) * (1.0 + weight[:, b * hidden:(b + 1) * hidden])).astype(jnp.bfloat16)
        norm_vm[:, sl] = norm
    y = jax.lax.dot_general(norm_vm[...], hdn_ref[...], dimension_numbers=NN, preferred_element_type=jnp.float32)
    gate = (y[:, :lowrank].astype(jnp.bfloat16) / branches).astype(jnp.bfloat16)
    gate = jax.nn.silu(gate.astype(jnp.float32)).astype(jnp.bfloat16)
    tile0 = lowrank // LANES * LANES
    lane0 = lowrank - tile0
    inj_tile = y[:, tile0:tile0 + LANES]
    lanes = jax.lax.broadcasted_iota(jnp.int32, (rows, branches), 1)
    logits = jnp.zeros((rows, branches), jnp.float32)
    for j in range(branches):
        logits = jnp.where(lanes == j, _lane_column(inj_tile, lane0 + j), logits)
    logits = logits.astype(jnp.bfloat16).astype(jnp.float32)
    mixed = None
    for b in range(branches):
        sl = pl.ds(b * hidden, hidden)
        u = jax.lax.dot_general(gate, hup_ref[:, sl], dimension_numbers=NN, preferred_element_type=jnp.float32)
        term = jax.nn.sigmoid(u.astype(jnp.bfloat16).astype(jnp.float32)) * norm_vm[:, sl].astype(jnp.float32)
        mixed = term if mixed is None else mixed + term
    scale = (1.0 + 2.0 ** -8) if neg else 1.0  # neg: the live negative control (bench health only)
    mx_ref[...] = (mixed / branches * scale).astype(jnp.bfloat16)
    inj_ref[...] = 2.0 * jax.nn.sigmoid(logits / branches)


def _loop_kernel(prev_ref, blk_ref, pinj_ref, w_ref, hdn_ref, hup_ref, h_ref, mx_ref, inj_ref, norm_vm, *, layers, **kw):
    h_ref[...] = prev_ref[...]
    mx_ref[...] = blk_ref[...]
    inj_ref[...] = pinj_ref[...]

    def body(i, carry):
        _mix_step(h_ref, mx_ref, inj_ref, w_ref, hdn_ref, hup_ref, norm_vm, **kw)
        return carry

    jax.lax.fori_loop(0, layers, body, jnp.int32(0))


def _loop_stream_kernel(prev_ref, blk_ref, pinj_ref, w_hbm, hdn_hbm, hup_hbm, h_ref, mx_ref, inj_ref, w_vm, hdn_vm, hup_vm, norm_vm, sems, *,
                        layers, **kw):
    """w_hbm [L, 1, W], hdn_hbm [L, W, D], hup_hbm [L, lr, W] in HBM; *_vm [2, ...] VMEM slots; sems 6 DMA semaphores (slot * 3 + k)."""
    pairs = ((w_hbm, w_vm), (hdn_hbm, hdn_vm), (hup_hbm, hup_vm))

    def copies(i, slot):
        return [pltpu.make_async_copy(src.at[i], dst.at[slot], sems.at[slot * 3 + k]) for k, (src, dst) in enumerate(pairs)]

    for c in copies(0, 0):
        c.start()
    h_ref[...] = prev_ref[...]
    mx_ref[...] = blk_ref[...]
    inj_ref[...] = pinj_ref[...]

    def body(i, carry):
        slot = i % 2

        @pl.when(i + 1 < layers)
        def _prefetch():
            for c in copies(i + 1, 1 - slot):
                c.start()

        for c in copies(i, slot):
            c.wait()
        _mix_step(h_ref, mx_ref, inj_ref, w_vm.at[slot], hdn_vm.at[slot], hup_vm.at[slot], norm_vm, **kw)
        return carry

    jax.lax.fori_loop(0, layers, body, jnp.int32(0))


def _call_kernel(prev_ref, blk_ref, pinj_ref, w_hbm, hdn_hbm, hup_hbm, h_ref, mx_ref, inj_ref, w_vm, hdn_vm, hup_vm, norm_vm, sems, *,
                 copy_weights, **kw):
    if copy_weights:
        copies = [pltpu.make_async_copy(src, dst, sems.at[k]) for k, (src, dst) in
                  enumerate(((w_hbm, w_vm), (hdn_hbm, hdn_vm), (hup_hbm, hup_vm)))]
        for c in copies:
            c.start()
    h_ref[...] = prev_ref[...]
    mx_ref[...] = blk_ref[...]
    inj_ref[...] = pinj_ref[...]
    if copy_weights:
        for c in copies:
            c.wait()
    _mix_step(h_ref, mx_ref, inj_ref, w_vm, hdn_vm, hup_vm, norm_vm, **kw)


def _check(prev, block, pinj, w, hdn, hup, branches, hidden):
    rows, width = prev.shape
    lowrank = hup.shape[0]
    ok = (width == branches * hidden and hidden % LANES == 0 and block.shape == (rows, hidden) and pinj.shape == (rows, branches)
          and pinj.dtype == jnp.float32 and w.shape == (1, width) and hdn.shape == (width, down_cols(lowrank, branches))
          and hup.shape == (lowrank, width) and all(a.dtype == jnp.bfloat16 for a in (prev, block, w, hdn, hup)))
    if not ok:
        raise ValueError("HC floor kernel: bad shapes / dtypes")
    return rows, width, lowrank


@functools.partial(jax.jit, static_argnames=("layers", "branches", "hidden", "eps", "neg", "interpret"))
def hc_floor_loop(prev, block, pinj, w, hdn, hup, *, layers, branches, hidden, eps, neg=False, interpret=False):
    """(h, mixed, injection) after ``layers`` chained combine + mix iterations in one call."""
    rows, width, lowrank = _check(prev, block, pinj, w, hdn, hup, branches, hidden)

    def full(shape):
        return pl.BlockSpec(shape, lambda i: (0,) * len(shape))

    kw = dict(branches=branches, hidden=hidden, lowrank=lowrank, eps=eps, neg=neg)
    return pl.pallas_call(
        functools.partial(_loop_kernel, layers=layers, **kw),
        grid=(1,),
        in_specs=[full(prev.shape), full(block.shape), full(pinj.shape), full(w.shape), full(hdn.shape), full(hup.shape)],
        out_specs=[full((rows, width)), full((rows, hidden)), full((rows, branches))],
        out_shape=[jax.ShapeDtypeStruct((rows, width), jnp.bfloat16), jax.ShapeDtypeStruct((rows, hidden), jnp.bfloat16),
                   jax.ShapeDtypeStruct((rows, branches), jnp.float32)],
        scratch_shapes=[pltpu.VMEM((rows, width), jnp.bfloat16)],
        compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",), vmem_limit_bytes=56 << 20),
        interpret=interpret,
        name=f"q38_hcfloor_loop{'_neg' if neg else ''}",
    )(prev, block, pinj, w, hdn, hup)


@functools.partial(jax.jit, static_argnames=("branches", "hidden", "eps", "interpret"))
def hc_floor_loop_stream(prev, block, pinj, ws, hdns, hups, *, branches, hidden, eps, interpret=False):
    """(h, mixed, injection) after L chained iterations in one call, iteration i using its own streamed weights
    ws[i] [1, W], hdns[i] [W, D], hups[i] [lr, W] (L = ws.shape[0])."""
    layers = ws.shape[0]
    rows, width, lowrank = _check(prev, block, pinj, ws[0], hdns[0], hups[0], branches, hidden)
    if hdns.shape[0] != layers or hups.shape[0] != layers:
        raise ValueError("HC floor stream: weight stacks differ in length")

    def full(shape):
        return pl.BlockSpec(shape, lambda i: (0,) * len(shape))

    hbm = pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM)
    kw = dict(branches=branches, hidden=hidden, lowrank=lowrank, eps=eps, neg=False)
    return pl.pallas_call(
        functools.partial(_loop_stream_kernel, layers=layers, **kw),
        grid=(1,),
        in_specs=[full(prev.shape), full(block.shape), full(pinj.shape), hbm, hbm, hbm],
        out_specs=[full((rows, width)), full((rows, hidden)), full((rows, branches))],
        out_shape=[jax.ShapeDtypeStruct((rows, width), jnp.bfloat16), jax.ShapeDtypeStruct((rows, hidden), jnp.bfloat16),
                   jax.ShapeDtypeStruct((rows, branches), jnp.float32)],
        scratch_shapes=[pltpu.VMEM((2,) + ws.shape[1:], jnp.bfloat16), pltpu.VMEM((2,) + hdns.shape[1:], jnp.bfloat16),
                        pltpu.VMEM((2,) + hups.shape[1:], jnp.bfloat16), pltpu.VMEM((rows, width), jnp.bfloat16),
                        pltpu.SemaphoreType.DMA((6,))],
        compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",), vmem_limit_bytes=56 << 20),
        interpret=interpret,
        name="q38_hcfloor_loop_stream",
    )(prev, block, pinj, ws, hdns, hups)


@functools.partial(jax.jit, static_argnames=("weights", "branches", "hidden", "eps", "neg", "interpret"))
def hc_floor_call(prev, block, pinj, w, hdn, hup, *, weights, branches, hidden, eps, neg=False, interpret=False):
    """(h, mixed, injection) of one combine + mix call; ``weights`` "dma" (copied in the call) or "none"
    (never copied: VMEM weight scratch uninitialised, values not judged)."""
    if weights not in ("dma", "none"):
        raise ValueError(weights)
    rows, width, lowrank = _check(prev, block, pinj, w, hdn, hup, branches, hidden)

    def full(shape):
        return pl.BlockSpec(shape, lambda i: (0,) * len(shape))

    hbm = pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM)
    kw = dict(branches=branches, hidden=hidden, lowrank=lowrank, eps=eps, neg=neg)
    return pl.pallas_call(
        functools.partial(_call_kernel, copy_weights=weights == "dma", **kw),
        grid=(1,),
        in_specs=[full(prev.shape), full(block.shape), full(pinj.shape), hbm, hbm, hbm],
        out_specs=[full((rows, width)), full((rows, hidden)), full((rows, branches))],
        out_shape=[jax.ShapeDtypeStruct((rows, width), jnp.bfloat16), jax.ShapeDtypeStruct((rows, hidden), jnp.bfloat16),
                   jax.ShapeDtypeStruct((rows, branches), jnp.float32)],
        scratch_shapes=[pltpu.VMEM(w.shape, jnp.bfloat16), pltpu.VMEM(hdn.shape, jnp.bfloat16), pltpu.VMEM(hup.shape, jnp.bfloat16),
                        pltpu.VMEM((rows, width), jnp.bfloat16), pltpu.SemaphoreType.DMA((3,))],
        compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",), vmem_limit_bytes=56 << 20),
        interpret=interpret,
        name=f"q38_hcfloor_call_{weights}{'_neg' if neg else ''}",
    )(prev, block, pinj, w, hdn, hup)
