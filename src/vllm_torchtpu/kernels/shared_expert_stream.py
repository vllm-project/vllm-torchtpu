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
"""A replicated shared expert (Qwen2MoeMLP: FP8 block-scaled gate_up, SiLU*up,
bf16 down) on decode-sized rows, as one stream of both weights.

At a few dozen rows the expert is two weight streams: gate_up in gmm_v2 (its
N grid has two steps, so one tile's DMA and one tile's compute are exposed)
and down in an XLA convolution fusion. Here the intermediate dim is cut into
chunks; each chunk's gate and up columns and its down rows are DMA'd into a
ring of VMEM slots several chunks ahead of the compute, so the weights stream
back to back. gate_up runs gmm_v2's quantized arithmetic exactly (activations
quantized to FP8 per 512-column block, bf16 accumulation over the K blocks,
the same op order), so its values are gmm_v2's bit for bit; down accumulates
the chunks in f32 and rounds once.

The expert is written as a program (`Program`) of DMA starts and per-chunk
steps, so a kernel can run the chunks between its own work: `shared_expert`
runs them back to back.
"""

import dataclasses
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

# gmm_v2's activation quantization block (make_gmm_configs) and MXU width.
QUANT_BLOCK = 512
_MXU = 256
_FP8 = jnp.float8_e4m3fn
_FP8_MAX = float(jnp.finfo(_FP8).max)
# Column strip of the down projection's f32 accumulator per dot.
_DOWN_STRIP = 2048
# DMA priority of the weight stream: its own queue, so the DMAs of a kernel it
# runs beside (a gather's exchanges) do not wait behind megabytes of weights
# (as kernels/fused_moe/v2's weight refills).
WEIGHT_DMA_PRIORITY = 1


def _aligned(x, k: int):
    """x (an int or a traced index), promised a multiple of k."""
    return x if isinstance(x, int) else pl.multiple_of(x, k)


@dataclasses.dataclass(frozen=True)
class Spec:
    """Static shapes: `rows` tokens of width `hidden`, an intermediate of
    `intermediate` cut in chunks of `chunk` columns, `slots` chunks in VMEM."""

    rows: int
    hidden: int
    intermediate: int
    chunk: int = 256
    slots: int = 3

    def __post_init__(self):
        if self.hidden % QUANT_BLOCK or self.hidden % _DOWN_STRIP:
            raise ValueError(f"hidden {self.hidden} is not whole blocks")
        if self.chunk % _MXU or self.intermediate % self.chunk:
            raise ValueError(
                f"chunk {self.chunk} must be whole MXU widths dividing "
                f"{self.intermediate}"
            )
        if self.slots < 1:
            raise ValueError(f"slots {self.slots}")

    @property
    def chunks(self) -> int:
        return self.intermediate // self.chunk

    @property
    def k_blocks(self) -> int:
        return self.hidden // QUANT_BLOCK


def scratch_shapes(spec: Spec) -> list:
    """The program's VMEM and semaphore scratch, in `Program`'s order."""
    s, c, h, m = spec.slots, spec.chunk, spec.hidden, spec.rows
    return [
        pltpu.VMEM((s, 2, h, c), _FP8),  # gate | up columns of a chunk
        pltpu.VMEM((s, c, h), jnp.bfloat16),  # down rows of a chunk
        pltpu.VMEM((m, h), _FP8),  # quantized activations
        pltpu.VMEM((spec.k_blocks, m, _MXU), jnp.bfloat16),  # their block scales
        pltpu.VMEM((m, h), jnp.float32),  # down accumulator
        pltpu.VMEM((s, 2, spec.k_blocks, 1, c), jnp.float32),  # their scales
        pltpu.SemaphoreType.DMA((s, 5)),
    ]


def vmem_bytes(spec: Spec) -> int:
    """VMEM bytes of `scratch_shapes`."""
    s, c, h, m = spec.slots, spec.chunk, spec.hidden, spec.rows
    # The scales' [1, chunk] rows take whole 8-sublane tiles.
    scales = s * 2 * spec.k_blocks * 8 * c * 4
    return (
        s * 2 * h * c
        + s * c * h * 2
        + m * h
        + spec.k_blocks * m * _MXU * 2
        + m * h * 4
        + scales
    )


@dataclasses.dataclass(frozen=True)
class Program:
    """The expert's steps over its refs: x [rows, hidden] bf16 in VMEM; the
    gate_up weight [hidden, 2 * intermediate] FP8 (gate | up columns), its
    gmm_v2 block scales [1, k_blocks, 1, 2 * intermediate] f32 and the down
    weight [intermediate, hidden] bf16 in HBM; then `scratch_shapes`.

    Order: `start` (first DMAs), `prepare`, `steps(lo, hi)` over every chunk,
    `output`. Every DMA is waited by `prepare` or a chunk's step."""

    spec: Spec
    x: object
    w13: object
    w13_scale: object
    w2: object
    w13_buf: object
    w2_buf: object
    xq: object
    xs: object
    acc: object
    scale_buf: object
    sems: object

    def _copies(self, j, slot):
        c, f = self.spec.chunk, self.spec.intermediate
        lo = _aligned(j * c, c)
        cols = [pl.ds(lo, c), pl.ds(_aligned(f + j * c, c), c)]
        sems = self.sems.at[slot]
        return (
            [
                pltpu.make_async_copy(
                    self.w13.at[:, cols[i]], self.w13_buf.at[slot, i], sems.at[i]
                )
                for i in range(2)
            ]
            + [
                pltpu.make_async_copy(
                    self.w13_scale.at[0, :, :, cols[i]],
                    self.scale_buf.at[slot, i],
                    sems.at[3 + i],
                )
                for i in range(2)
            ]
            + [
                pltpu.make_async_copy(
                    self.w2.at[pl.ds(lo, c)], self.w2_buf.at[slot], sems.at[2]
                )
            ]
        )

    def start(self):
        """Starts the DMAs of the first `slots` chunks."""
        for j in range(min(self.spec.slots, self.spec.chunks)):
            for copy in self._copies(j, j):
                copy.start(priority=WEIGHT_DMA_PRIORITY)

    def prepare(self):
        """Quantizes x per block as gmm_v2 does and zeroes the accumulator."""
        for b in range(self.spec.k_blocks):
            cols = pl.ds(b * QUANT_BLOCK, QUANT_BLOCK)
            block = self.x[:, cols]
            scale = jnp.max(jnp.abs(block), axis=1, keepdims=True) / _FP8_MAX
            inv = jnp.where(scale == 0, 0, 1 / scale)
            self.xq[:, cols] = (block * inv).astype(_FP8)
            self.xs[b] = jnp.broadcast_to(scale, (self.spec.rows, _MXU))
        self.acc[...] = jnp.zeros(self.acc.shape, self.acc.dtype)

    def _gate_up(self, slot, i):
        """gmm_v2's quantized product of x with the chunk's gate (i = 0) or up
        (i = 1) columns: [rows, chunk] bf16."""
        m = self.spec.rows
        # The column scales on every row (gmm_v2 loads them with a zero stride).
        scales = [
            jnp.broadcast_to(self.scale_buf[slot, i, b], (m, self.spec.chunk))
            for b in range(self.spec.k_blocks)
        ]
        out = []
        for g in range(self.spec.chunk // _MXU):
            acc = jnp.zeros((m, _MXU), jnp.bfloat16)
            for b in range(self.spec.k_blocks):
                rows = pl.ds(b * QUANT_BLOCK, QUANT_BLOCK)
                block = jnp.matmul(
                    self.xq[:, rows],
                    self.w13_buf[slot, i, rows, pl.ds(g * _MXU, _MXU)],
                    preferred_element_type=jnp.float32,
                ).astype(jnp.bfloat16)
                block *= self.xs[b]
                rhs_scale = scales[b][:, g * _MXU : (g + 1) * _MXU]
                block *= rhs_scale.astype(jnp.bfloat16)
                acc += block
            out.append(acc)
        return out[0] if len(out) == 1 else jnp.concatenate(out, axis=1)

    def _step(self, j):
        spec = self.spec
        slot = j % spec.slots
        copies = self._copies(j, slot)
        for copy in copies[:4]:
            copy.wait()
        gate = self._gate_up(slot, 0).astype(jnp.float32)
        up = self._gate_up(slot, 1)
        # upstream's SiluAndMul as XLA lowers it: SiLU in f32, rounded to bf16.
        h = (gate / (1.0 + jnp.exp(-gate))).astype(jnp.bfloat16) * up
        copies[4].wait()
        for n in range(0, spec.hidden, _DOWN_STRIP):
            cols = pl.ds(n, _DOWN_STRIP)
            self.acc[:, cols] += jnp.dot(
                h, self.w2_buf[slot, :, cols], preferred_element_type=jnp.float32
            )

        def prefetch():
            for copy in self._copies(j + spec.slots, slot):
                copy.start(priority=WEIGHT_DMA_PRIORITY)

        if isinstance(j, int):
            if j + spec.slots < spec.chunks:
                prefetch()
        else:
            pl.when(j + spec.slots < spec.chunks)(prefetch)

    def steps(self, lo: int, hi: int):
        """Runs chunks [lo, hi)."""
        if hi - lo == 1:
            self._step(lo)
        elif hi > lo:
            jax.lax.fori_loop(lo, hi, lambda j, c: (self._step(j), c)[1], 0)

    def output(self, gate, rows=None, cols=None):
        """bf16(gate [rows, 1] * the expert) at those rows and columns (slices;
        None: all), as upstream's gated shared expert rounds it."""
        rows, cols = rows or slice(None), cols or slice(None)
        shared = self.acc[rows, cols].astype(jnp.bfloat16)
        return (gate * shared).astype(jnp.bfloat16)


def operands(x, gate, w13, w13_scale, w2):
    """`Program`'s operands with their specs (x and gate in VMEM, the weights
    and scales in HBM), gate last: [(array, spec)]."""
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    hbm = pl.BlockSpec(memory_space=pl.ANY)
    scale = w13_scale.astype(jnp.float32)
    return [(x, vmem), (w13, hbm), (scale, hbm), (w2, hbm), (gate, vmem)]


def spec_for(x: jax.Array, w2: jax.Array, **kw) -> Spec:
    return Spec(x.shape[0], x.shape[1], w2.shape[0], **kw)


def _kernel(x_ref, w13_hbm, scale_hbm, w2_hbm, gate_ref, o_ref, *scratch, spec):
    prog = Program(spec, x_ref, w13_hbm, scale_hbm, w2_hbm, *scratch)
    prog.start()
    prog.prepare()
    prog.steps(0, spec.chunks)
    o_ref[...] = prog.output(gate_ref[...])


def shared_expert(
    x: jax.Array,
    gate: jax.Array,
    w13: jax.Array,
    w13_scale: jax.Array,
    w2: jax.Array,
    *,
    chunk: int = 256,
    slots: int = 3,
) -> jax.Array:
    """gate * down(SiLU(x @ gate) * (x @ up)) on [rows, hidden] bf16, rounded
    as upstream's gated shared expert.

    w13 [hidden, 2I] FP8 (gate | up columns) with gmm_v2's block scales
    w13_scale [1, hidden / 512, 1, 2I]; w2 [I, hidden] bf16; gate [rows, 1]
    bf16 (the sigmoid already applied)."""
    spec = spec_for(x, w2, chunk=chunk, slots=slots)
    args, in_specs = zip(*operands(x, gate, w13, w13_scale, w2))
    return pl.pallas_call(
        functools.partial(_kernel, spec=spec),
        out_shape=jax.ShapeDtypeStruct(x.shape, jnp.bfloat16),
        in_specs=list(in_specs),
        out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
        scratch_shapes=scratch_shapes(spec),
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=vmem_bytes(spec) + (16 << 20)
        ),
        name=f"shared_expert_stream-m_{spec.rows}-k_{spec.hidden}-i_{spec.intermediate}",
    )(*args)
