# SPDX-License-Identifier: Apache-2.0
"""MKB drafter stage (S6b): the DSpark draft layers' TP all-reduce as a stage of a parent kernel.

Each of the 5 draft layers all-reduces its o_proj and down-projection partials (bf16 [T, 6144] over the 8 TP
ranks): 10 calls of distributed/pallas_all_reduce's draft op per draft forward. With the served c16 env
(TPU_TP_PALLAS_ALL_REDUCE_MAX_BYTES=589824, DIRECT_ROWS=16, HIER_ROWS=64, HIER_MIN_ROWS=24, HIER_MODE=full,
RH_MIN_ROWS=64, RH_MODE=bf16, COST_MIN_ROWS=8, QAR_MIN_TOKENS=1024) the op takes (`served_variant`):

- T8:  the flat kernel (tp_all_reduce) on the [16, 3072] view (8 rows is not a multiple of DIRECT_ROWS);
- T16: the flat kernel on x's own [16, 6144] layout (direct);
- T24: the two-level kernel (tp_all_reduce_hier) in mode full on the [16, 9216] view (24 >= HIER_MIN_ROWS);
- T32, T48: the same kernel on x's own layout (direct);
- T >= 64: the recursive-halving kernel (not a stage here).

The stage runs the same body (tp_all_reduce.parts / tp_all_reduce_hier.parts) on the parent's own [mp, H] rows (mp:
T rounded up to 8). Both kernels sum each element in an order that does not depend on the layout (flat: f32 in rank
order; full: the f32 pair sum of the two cores of a chip, commutative, rounded to bf16, then f32 in chip order), so
the stage is bitwise to the served call on any view. Its barrier round runs on a REGULAR semaphore of the parent
(tp_all_reduce.BARRIER_OVERRIDE), not the call's barrier semaphore, so the parent needs no collective id for it and
no other stage can consume its signals. One semaphore serves every round of the stage (counts return to 0 after each
round, and a rank enters round k + 1 only after every peer has passed round k's barrier: it needs their round k
data, which they send after that barrier).
"""

import dataclasses

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.collectives import tp_all_reduce as flat
from vllm_torchtpu.kernels.collectives import tp_all_reduce_hier as hier
from vllm_torchtpu.kernels.experimental.mkb import stage

BF16 = jnp.bfloat16
# The served c16 env of the draft op (pallas_all_reduce._make_draft_op: no qar / qdq; RH bf16 stays bf16).
SERVED = dict(max_bytes=589824, direct_rows=16, hier_rows=64, hier_min_rows=24, hier_mode="full", rh_min_rows=64,
              rh_mode="bf16", cost_min_rows=8)
_ROW_QUANTUM = 8  # the stage's own layout: rows a multiple of 8 (flat.direct_ok)


def served_variant(rows: int, hidden: int = 6144, n: int = 8, *, max_bytes: int, direct_rows: int, hier_rows: int,
                   hier_min_rows: int, hier_mode: str, rh_min_rows: int, rh_mode: str = "bf16",
                   cost_min_rows: int = 0, hier_armed: bool = True, rh_armed: bool = True) -> str:
    """Which kernel the draft op (pallas_all_reduce._body without qar / qdq, RH_MAX_ROWS 0) runs for bf16
    [rows, hidden] over n ranks: "rh", "hier_full", "hier_ag", "flat" or "psum". `*_armed`: whether arm built the
    hier / RH layout tables (8 ranks of a 4 x 2 tpu7x)."""
    del rh_mode, cost_min_rows  # RH bf16 / f32 and the cost hint do not change the route below the byte cap
    from vllm_torchtpu.kernels.collectives import tp_all_reduce_rh as rh

    if (rh_armed and 0 < rh_min_rows <= rows and n == 8 and rh.supported(rows, hidden)
            and rows * hidden * 2 <= flat.MAX_VIEW_BYTES):
        return "rh"
    if not 0 < flat.view_bytes(rows, hidden, n) <= max_bytes:
        return "psum"
    if hier_armed and rows >= hier_min_rows and 0 < rows <= hier_rows and n == 8:
        if flat.direct_ok(rows, hidden, n, direct_rows):
            ok = hier.supported(rows, hidden)
        else:
            _, m, w = flat.view_shape(rows, hidden, n)
            ok = hier.supported(m, w)
        if ok:
            return f"hier_{hier_mode}"
    return "flat"


@dataclasses.dataclass(frozen=True)
class ArStage:
    """One all-reduce stage: the served body (`parts`: tp_all_reduce.Parts), its variant, rows (T) and the stage's
    padded rows mp. lead: the body's scalar refs, (rank,) for flat, (rank, hier layout table) for hier."""
    parts: flat.Parts
    variant: str
    rows: int
    mp: int
    hidden: int

    @property
    def hier(self) -> bool:
        return self.variant.startswith("hier")


def ar_parts(rows: int, hidden: int = 6144, n: int = 8, variant: str | None = None, **env) -> ArStage:
    """The stage for bf16 [rows, hidden] over n ranks: the served variant (`served_variant` of env, default the
    served c16 env SERVED) or the given one ("flat", "hier_full", "hier_ag")."""
    env = {**SERVED, **env}
    variant = variant or served_variant(rows, hidden, n, **env)
    mp = -(-rows // _ROW_QUANTUM) * _ROW_QUANTUM
    if variant == "flat":
        if hidden % (n * 128):
            raise ValueError(f"flat AR stage needs {n} lane-aligned column chunks: hidden {hidden}")
        p = flat.parts(n, mp, hidden)
    elif variant in ("hier_full", "hier_ag"):
        if n != 8 or not hier.supported(mp, hidden):
            raise ValueError(f"hier AR stage needs 8 ranks and a [{mp}, {hidden}] layout of 8 lane chunks")
        p = hier.parts(mp, hidden, variant == "hier_full")
    else:
        raise NotImplementedError(f"draft AR variant {variant!r} at {rows} rows is not an MKB stage")
    return ArStage(p, variant, rows, mp, hidden)


def ar_run(st: ArStage, lead_refs, x_ref, o_ref, barrier):
    """Inside a parent: o_ref = sum over ranks of x_ref ([mp, H] bf16; a VMEM ref, the same address on every rank,
    or stage.ToVmem(ref)), with the barrier round on `barrier` (a REGULAR semaphore ref of the parent, owned by this
    stage). lead_refs: (rank,) or (rank, tab) SMEM refs as `ArStage`."""
    flat.BARRIER_OVERRIDE[0] = barrier
    try:
        stage.run(st.parts.kern, [x_ref], [o_ref], st.parts.scratch, lead=tuple(lead_refs))
    finally:
        flat.BARRIER_OVERRIDE[0] = None


def ar_standalone(st: ArStage, x: jax.Array, rank: jax.Array, tab=None, *, interpret=False):
    """A gridless parent around the stage (tests, AOT, mb): x [L, rows, H] bf16 all-reduced as L back-to-back rounds
    on one barrier semaphore (a draft forward's 10 ARs), VMEM in / out, no collective id. rank i32[1] mesh index;
    tab the tp_all_reduce_hier layout table (hier variants). Returns [L, rows, H]."""
    nl, rows, h = x.shape
    if (rows, h) != (st.rows, st.hidden):
        raise ValueError(f"x {x.shape} vs stage rows {st.rows}, hidden {st.hidden}")
    if st.mp != rows:
        x = jnp.pad(x, ((0, 0), (0, st.mp - rows), (0, 0)))
    scalars = [rank.reshape(1).astype(jnp.int32)]
    if st.hier:
        if tab is None:
            raise ValueError("hier AR stage needs the layout table")
        scalars.append(jnp.asarray(tab, jnp.int32))
    ns = len(scalars)
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)

    def parent(*refs):
        lead, x_ref, o_ref, barrier = refs[:ns], refs[ns], refs[ns + 1], refs[ns + 2]
        for layer in range(nl):
            ar_run(st, lead, x_ref.at[layer], o_ref.at[layer], barrier)

    view = st.mp * h * jnp.dtype(BF16).itemsize
    out = pl.pallas_call(
        parent,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=ns, in_specs=[vmem], out_specs=vmem,
            scratch_shapes=[pltpu.SemaphoreType.REGULAR(())]),
        out_shape=jax.ShapeDtypeStruct((nl, st.mp, h), BF16),
        compiler_params=pltpu.CompilerParams(collective_id=None,
                                             vmem_limit_bytes=2 * nl * view + st.parts.vmem_bytes),
        interpret=interpret,
        name=f"mkb_draft_ar-{st.variant}-l{nl}-m{st.mp}",
    )(*scalars, x)
    return out[:, :rows]
