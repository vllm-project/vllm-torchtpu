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
and down in an XLA convolution fusion. Here both weights stream through VMEM
slots back to back, a bounded window of units in flight: first gate_up in
chunks of the intermediate dim (each chunk's gate and up columns), then down
in strips of output columns. gate_up runs gmm_v2's quantized arithmetic
exactly (activations quantized to FP8 per 512-column block, bf16 accumulation
over the K blocks, the same op order), so its values are gmm_v2's bit for bit.
A down strip is one dot over the whole intermediate dim, accumulated in f32
and rounded once: its output columns are final as soon as its weights land,
no f32 accumulator round-trips VMEM, and they equal the sum of the
intermediate chunks' f32 products bit for bit. A program can run one part
(`Spec.parts`): that part of the intermediate dim's gate_up and that part of
the output columns' down, the other parts' SiLU*up columns supplied by the
caller.

The expert is written as a program (`Program`) of DMA starts and per-unit
steps, so a kernel can run them between its own work: `shared_expert` runs
them back to back.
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
# DMA priority of the weight stream: its own queue, so the DMAs of a kernel it
# runs beside (a gather's exchanges) do not wait behind megabytes of weights
# (as kernels/fused_moe/v2's weight refills).
WEIGHT_DMA_PRIORITY = 1


def _aligned(x, k: int):
    """x (an int or a traced index), promised a multiple of k."""
    return x if isinstance(x, int) else pl.multiple_of(x, k)


@dataclasses.dataclass(frozen=True)
class Spec:
    """Static shapes: `rows` tokens of width `hidden`; gate_up streams in
    chunks of `chunk` intermediate columns through `gate_up_slots` VMEM slots,
    then down in strips of `strip` output columns through `down_slots`, with
    at most `window` units (chunks or strips) in flight: outstanding DMAs share
    the engine's bandwidth, so each unit issued beside the next one needed
    delays it. With `parts` > 1 a program runs one of that many equal parts:
    gate_up for that part of the intermediate dim, down for that part of the
    output columns (over the whole intermediate dim)."""

    rows: int
    hidden: int
    intermediate: int
    chunk: int = 256
    strip: int = 2048
    gate_up_slots: int = 4
    down_slots: int = 2
    window: int = 4
    parts: int = 1

    def __post_init__(self):
        if self.parts < 1 or self.intermediate % self.parts:
            raise ValueError(f"{self.parts} parts of {self.intermediate}")
        if self.hidden % QUANT_BLOCK or self.hidden % (self.parts * self.strip):
            raise ValueError(f"hidden {self.hidden} is not whole blocks and strips")
        if self.chunk % _MXU or self.part_width % self.chunk:
            raise ValueError(
                f"chunk {self.chunk} must be whole MXU widths dividing "
                f"{self.part_width}"
            )
        if self.strip % _MXU:
            raise ValueError(f"strip {self.strip} is not whole MXU widths")
        if min(self.gate_up_slots, self.down_slots, self.window) < 1:
            raise ValueError(
                f"slots {self.gate_up_slots}, {self.down_slots}, window {self.window}"
            )

    @property
    def part_width(self) -> int:
        """Intermediate columns of one part."""
        return self.intermediate // self.parts

    @property
    def part_cols(self) -> int:
        """Output columns of one part."""
        return self.hidden // self.parts

    @property
    def chunks(self) -> int:
        return self.part_width // self.chunk

    @property
    def strips(self) -> int:
        return self.part_cols // self.strip

    @property
    def k_blocks(self) -> int:
        return self.hidden // QUANT_BLOCK

    def issue_after(self, unit: int) -> int:
        """The unit (in stream order: gate_up chunks, then down strips) whose
        step starts `unit`'s DMAs, -1 for none (at start): the window's and the
        slot's previous occupant's, whichever is later."""
        ring = self.gate_up_slots if unit < self.chunks else self.down_slots
        first = 0 if unit < self.chunks else self.chunks
        slot_free = unit - ring if unit - ring >= first else -1
        return max(unit - self.window, slot_free)


def scratch_shapes(spec: Spec) -> list:
    """The program's VMEM and semaphore scratch, in `Program`'s order."""
    gs, ds, c, h, m = (
        spec.gate_up_slots,
        spec.down_slots,
        spec.chunk,
        spec.hidden,
        spec.rows,
    )
    return [
        pltpu.VMEM((gs, 2, h, c), _FP8),  # gate | up columns of a chunk
        pltpu.VMEM((gs, 2, spec.k_blocks, 1, c), jnp.float32),  # their scales
        pltpu.VMEM((ds, spec.intermediate, spec.strip), jnp.bfloat16),  # down
        pltpu.VMEM((m, h), _FP8),  # quantized activations
        pltpu.VMEM((spec.k_blocks, m, _MXU), jnp.bfloat16),  # their block scales
        pltpu.VMEM((m, spec.intermediate), jnp.bfloat16),  # SiLU(gate) * up
        pltpu.VMEM((m, h), jnp.bfloat16),  # the expert's output
        pltpu.SemaphoreType.DMA((gs, 4)),
        pltpu.SemaphoreType.DMA((ds,)),
    ]


def vmem_bytes(spec: Spec) -> int:
    """VMEM bytes of `scratch_shapes`."""
    gs, ds, c, h, m = (
        spec.gate_up_slots,
        spec.down_slots,
        spec.chunk,
        spec.hidden,
        spec.rows,
    )
    # The scales' [1, chunk] rows take whole 8-sublane tiles.
    scales = gs * 2 * spec.k_blocks * 8 * c * 4
    return (
        gs * 2 * h * c
        + scales
        + ds * spec.intermediate * spec.strip * 2
        + m * h
        + spec.k_blocks * m * _MXU * 2
        + m * spec.intermediate * 2
        + m * h * 2
    )


@dataclasses.dataclass(frozen=True)
class Program:
    """The expert's steps over its refs: x [rows, hidden] bf16 in VMEM; the
    gate_up weight [hidden, 2 * intermediate] FP8 (gate | up columns), its
    gmm_v2 block scales [1, k_blocks, 1, 2 * intermediate] f32 and the down
    weight [intermediate, hidden] bf16 in HBM; then `scratch_shapes`.

    Order: `start` (first DMAs), `prepare`, `gate_up_steps(lo, hi)` over every
    chunk, then `down_step(k)` for every strip; `output` reads a strip once
    its step ran. Every DMA is waited by a step. The weights land in stream
    order (gate_up chunks, then down strips), at most `Spec.window` units in
    flight (`Spec.issue_after`). `part` (an int or a traced scalar) picks the
    part the program runs (`Spec.parts`): its gate_up steps fill that part's
    columns of `act`, and its down steps need all of `act`."""

    spec: Spec
    x: object
    w13: object
    w13_scale: object
    w2: object
    w13_buf: object
    scale_buf: object
    w2_buf: object
    xq: object
    xs: object
    act: object
    out: object
    gate_up_sems: object
    down_sems: object
    part: object = 0

    def _gate_up_copies(self, j, slot):
        c, f = self.spec.chunk, self.spec.intermediate
        lo = self.part * self.spec.part_width + j * c
        cols = [pl.ds(_aligned(lo, c), c), pl.ds(_aligned(f + lo, c), c)]
        sems = self.gate_up_sems.at[slot]
        return [
            pltpu.make_async_copy(
                self.w13.at[:, cols[i]], self.w13_buf.at[slot, i], sems.at[i]
            )
            for i in range(2)
        ] + [
            pltpu.make_async_copy(
                self.w13_scale.at[0, :, :, cols[i]],
                self.scale_buf.at[slot, i],
                sems.at[2 + i],
            )
            for i in range(2)
        ]

    def strip_cols(self, k: int):
        """The output columns of this part's down strip k."""
        s, w = self.spec.strip, self.spec.part_cols
        return pl.ds(_aligned(self.part * w + k * s, s), s)

    def part_act_cols(self):
        """The columns of `act` this part's gate_up steps fill."""
        w = self.spec.part_width
        return pl.ds(_aligned(self.part * w, w), w)

    def _down_copy(self, k: int):
        slot = k % self.spec.down_slots
        return pltpu.make_async_copy(
            self.w2.at[:, self.strip_cols(k)],
            self.w2_buf.at[slot],
            self.down_sems.at[slot],
        )

    def _start_gate_up(self, j, slot):
        for copy in self._gate_up_copies(j, slot):
            copy.start(priority=WEIGHT_DMA_PRIORITY)

    def _start_units_after(self, step: int):
        """Starts the down strips' DMAs that `step` (a static unit) releases."""
        spec = self.spec
        for k in range(spec.strips):
            if spec.issue_after(spec.chunks + k) == step:
                self._down_copy(k).start(priority=WEIGHT_DMA_PRIORITY)

    def start(self):
        """Starts the DMAs of the units no step releases."""
        spec = self.spec
        for j in range(spec.chunks):
            if spec.issue_after(j) < 0:
                self._start_gate_up(j, j % spec.gate_up_slots)
        self._start_units_after(-1)

    def prepare(self):
        """Quantizes x per block as gmm_v2 does."""
        for b in range(self.spec.k_blocks):
            cols = pl.ds(b * QUANT_BLOCK, QUANT_BLOCK)
            block = self.x[:, cols]
            scale = jnp.max(jnp.abs(block), axis=1, keepdims=True) / _FP8_MAX
            inv = jnp.where(scale == 0, 0, 1 / scale)
            self.xq[:, cols] = (block * inv).astype(_FP8)
            self.xs[b] = jnp.broadcast_to(scale, (self.spec.rows, _MXU))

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

    def _gate_up_step(self, j):
        spec = self.spec
        slot = j % spec.gate_up_slots
        for copy in self._gate_up_copies(j, slot):
            copy.wait()
        gate = self._gate_up(slot, 0).astype(jnp.float32)
        up = self._gate_up(slot, 1)
        # upstream's SiluAndMul as XLA lowers it: SiLU in f32, rounded to bf16.
        h = (gate / (1.0 + jnp.exp(-gate))).astype(jnp.bfloat16) * up
        col = self.part * spec.part_width + j * spec.chunk
        self.act[:, pl.ds(_aligned(col, spec.chunk), spec.chunk)] = h

        # The chunk this step releases is a fixed distance ahead (`issue_after`).
        ahead = min(spec.window, spec.gate_up_slots)

        def refill():
            self._start_gate_up(j + ahead, (j + ahead) % spec.gate_up_slots)

        if isinstance(j, int):
            if j + ahead < spec.chunks:
                refill()
            self._start_units_after(j)
        else:
            pl.when(j + ahead < spec.chunks)(refill)
            for step in sorted(
                {spec.issue_after(spec.chunks + k) for k in range(spec.strips)}
            ):
                if 0 <= step < spec.chunks:
                    pl.when(j == step)(functools.partial(self._start_units_after, step))

    def gate_up_steps(self, lo: int, hi: int):
        """Runs gate_up chunks [lo, hi)."""
        if hi - lo == 1:
            self._gate_up_step(lo)
        elif hi > lo:
            jax.lax.fori_loop(lo, hi, lambda j, c: (self._gate_up_step(j), c)[1], 0)

    def down_step(self, k: int):
        """Waits strip k's down weights and computes its output columns
        (`strip_cols(k)` of `out`), once all of `act` is in."""
        spec = self.spec
        self._down_copy(k).wait()
        self.out[:, self.strip_cols(k)] = jnp.dot(
            self.act[...],
            self.w2_buf[k % spec.down_slots],
            preferred_element_type=jnp.float32,
        ).astype(jnp.bfloat16)
        self._start_units_after(spec.chunks + k)

    def output(self, gate, rows=None, cols=None):
        """bf16(gate [rows, 1] * the expert) at those rows and columns (slices;
        None: all), as upstream's gated shared expert rounds it."""
        rows = slice(None) if rows is None else rows
        cols = slice(None) if cols is None else cols
        return (gate * self.out[rows, cols]).astype(jnp.bfloat16)


def operands(x, gate, w13, w13_scale, w2):
    """`Program`'s operands with their specs (x and gate in VMEM, the weights
    and scales in HBM), gate last: [(array, spec)]. A caller may place x and
    gate in HBM and copy them into VMEM itself (routing MoE's side does)."""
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
    prog.gate_up_steps(0, spec.chunks)
    for k in range(spec.strips):
        prog.down_step(k)
        cols = slice(k * spec.strip, (k + 1) * spec.strip)
        o_ref[:, cols] = prog.output(gate_ref[...], cols=cols)


def shared_expert(
    x: jax.Array,
    gate: jax.Array,
    w13: jax.Array,
    w13_scale: jax.Array,
    w2: jax.Array,
    *,
    chunk: int = 256,
    strip: int = 2048,
    gate_up_slots: int = 4,
    down_slots: int = 2,
    window: int = 4,
) -> jax.Array:
    """gate * down(SiLU(x @ gate) * (x @ up)) on [rows, hidden] bf16, rounded
    as upstream's gated shared expert.

    w13 [hidden, 2I] FP8 (gate | up columns) with gmm_v2's block scales
    w13_scale [1, hidden / 512, 1, 2I]; w2 [I, hidden] bf16; gate [rows, 1]
    bf16 (the sigmoid already applied). The keywords are `Spec`'s."""
    spec = spec_for(
        x,
        w2,
        chunk=chunk,
        strip=strip,
        gate_up_slots=gate_up_slots,
        down_slots=down_slots,
        window=window,
    )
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
