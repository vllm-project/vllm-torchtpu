# SPDX-License-Identifier: Apache-2.0
"""MKB drafter (S6b) TP all-reduce cases for the MKB harness (aot_sweep.py / mb.py plug-ins, "pkg.mod:attr").

- draft_ar_served: a draft forward's 10 all-reduces (5 layers x o_proj, down) as the served draft op runs them at
  T rows with the served c16 env (draft_stage_ar.served_variant: flat at T8 / T16, two-level full at T24 / T32):
  10 separate pallas_calls.
- draft_ar_stage: the same 10 all-reduces as one MKB parent (draft_stage_ar.ar_standalone), one barrier semaphore.
Both compare the [10, T, H] sums. The hier layout table is the tpu7x id layout (id = 2 * chip + core, chips x-major);
a run on a mesh in another order passes its own table in operand "tab".
"""

import contextlib
import functools

import jax.numpy as jnp
import numpy as np
from jax import lax

from vllm_torchtpu.kernels.experimental.mkb.tools import cases as cs
from vllm_torchtpu.kernels.experimental.mkb.tools.cases import BF16, I32, Case, Operand

ROUNDS = 10  # 5 draft layers x (o_proj, down)


@functools.cache
def id_layout_table(n: int = 8) -> np.ndarray:
    import dataclasses

    from vllm_torchtpu.kernels.collectives import tp_all_reduce_hier as hier

    @dataclasses.dataclass(frozen=True)
    class _Dev:
        id: int
        coords: tuple
        core_on_chip: int

    return hier.layout_table([_Dev(i, ((i // 2) % 2, (i // 2) // 2, 0), i % 2) for i in range(n)])


def _operands(t, cfg):
    tab = id_layout_table(cfg.n)
    return [Operand("x", (ROUNDS, t, cfg.h), BF16, True, cs.normal()),
            Operand("tab", tab.shape, I32, False, lambda key, shape, dtype: jnp.asarray(tab, dtype))]


@contextlib.contextmanager
def _interpret(cfg):
    """cfg.interpret: the served kernels' pallas_calls (cached per shape) and the parent in the TPU interpreter."""
    if not cfg.interpret:
        yield False
        return
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    from vllm_torchtpu.kernels.collectives import tp_all_reduce as flat
    from vllm_torchtpu.kernels.collectives import tp_all_reduce_hier as hier

    real = pl.pallas_call
    pl.pallas_call = functools.partial(real, interpret=pltpu.InterpretParams())
    flat._call.cache_clear()
    hier._call.cache_clear()
    try:
        yield pltpu.InterpretParams()
    finally:
        pl.pallas_call = real
        flat._call.cache_clear()
        hier._call.cache_clear()


def _rank():
    return lax.axis_index("x").astype(I32).reshape(1)


def served_all_reduce(x, rank, tab, variant, env):
    """The draft op's call for one [T, H] all-reduce (pallas_all_reduce._body's flat / hier branch)."""
    from vllm_torchtpu.kernels.collectives import tp_all_reduce as flat
    from vllm_torchtpu.kernels.collectives import tp_all_reduce_hier as hier

    if variant == "flat":
        return flat.all_reduce(x, rank, 8, env["direct_rows"], env["cost_min_rows"])
    return hier.all_reduce(x, rank, tab, env["direct_rows"], variant.split("_")[1])


def draft_ar_served(t, cfg):
    def fn(o):
        from vllm_torchtpu.kernels.experimental.mkb import draft_stage_ar as dar
        variant = dar.served_variant(t, cfg.h, cfg.n, **dar.SERVED)
        with _interpret(cfg):
            out = jnp.stack([served_all_reduce(o["x"][l], _rank(), o["tab"], variant, dar.SERVED)
                             for l in range(ROUNDS)])
        return {"ar": out}
    return Case("draft_ar_served", t, cfg, _operands(t, cfg), fn, ("ar",), {}, compare=("ar",), family="draft_ar")


def draft_ar_stage(t, cfg):
    def fn(o):
        from vllm_torchtpu.kernels.experimental.mkb import draft_stage_ar as dar
        st = dar.ar_parts(t, cfg.h, cfg.n)
        with _interpret(cfg) as ip:
            out = dar.ar_standalone(st, o["x"], _rank(), o["tab"], **({"interpret": ip} if ip else {}))
        return {"ar": out}
    return Case("draft_ar_stage", t, cfg, _operands(t, cfg), fn, ("ar",), {}, compare=("ar",), family="draft_ar")
