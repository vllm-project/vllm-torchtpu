# SPDX-License-Identifier: Apache-2.0
"""MKB drafter (S6b) all-gather cases for the MKB harness (aot_sweep.py / mb.py plug-ins, "pkg.mod:attr").

- draft_ag_served: the drafter fc's column join as served under TPU_TP_PALLAS_SMALL_ALL_GATHER
  (dspark._column_parallel -> pallas_all_reduce.tp_all_gather(part, dim=-1)): one
  tp_all_reduce.all_gather_small pallas_call of this rank's [T, h / n] block, then the column concatenation.
- draft_ag_stage: the same gather as one MKB parent (draft_stage_ag.ag_standalone: the served body under stage.run,
  its barrier on the parent's REGULAR semaphore, no collective id), then the same concatenation.
Both compare "context" [T, h] per rank. Rank = the TP mesh index (lax.axis_index("x")), as the armed op's rank.
"""

from jax import lax

from vllm_torchtpu.kernels.experimental.mkb.tools import cases as cs
from vllm_torchtpu.kernels.experimental.mkb.tools.cases import BF16, I32, Case, Operand


def _operands(t, cfg):
    return [Operand("part", (t, cfg.h // cfg.n), BF16, True, cs.normal())]


def _rank():
    return lax.axis_index("x").astype(I32).reshape(1)


def _interpret(cfg):
    if not cfg.interpret:
        return False
    from jax.experimental.pallas import tpu as pltpu
    return pltpu.InterpretParams()  # remote DMA needs the TPU interpreter


def draft_ag_served(t, cfg):
    def fn(o):
        from vllm_torchtpu.kernels.collectives import tp_all_reduce as tar
        from vllm_torchtpu.kernels.experimental.mkb import draft_stage_ag as dsa
        part = o["part"]
        gathered = tar.all_gather_small(part, _rank(), cfg.n, interpret=_interpret(cfg))
        return {"context": dsa.column_join(gathered, part.shape, cfg.n)}
    return Case("draft_ag_served", t, cfg, _operands(t, cfg), fn, ("context",), {}, compare=("context",),
                family="draft_ag")


def draft_ag_stage(t, cfg):
    def fn(o):
        from vllm_torchtpu.kernels.experimental.mkb import draft_stage_ag as dsa
        part = o["part"]
        gathered = dsa.gather_rows(part, _rank(), cfg.n, interpret=_interpret(cfg))
        return {"context": dsa.column_join(gathered, part.shape, cfg.n)}
    return Case("draft_ag_stage", t, cfg, _operands(t, cfg), fn, ("context",), {}, compare=("context",),
                family="draft_ag")
