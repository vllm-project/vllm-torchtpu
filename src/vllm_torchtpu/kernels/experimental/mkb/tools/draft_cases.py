# SPDX-License-Identifier: Apache-2.0
"""MKB drafter (S6b) cases for the MKB harness (aot_sweep.py / mb.py plug-ins, "pkg.mod:attr").

- draft_kv_served: the served context-KV write of the 5 DSpark draft layers (5 cp_draft_attention.write_kv calls,
  each an aliased write_runs_batched pallas_call), caches carried.
- draft_kv_stage: the same write as one MKB parent (draft_stage.kv_write_standalone, write-through, no aliasing),
  the caches returned after an optimization barrier with the call's token.
Both compare the 5 caches. Step metadata: cases.step_meta (T = 8 R verify rows, DCP 2); the draft KV group reuses
its tables (the bytes written depend only on pages / slots). DCP rank = TP rank % 2, head group of 2 ranks.
"""

import jax
import jax.numpy as jnp
from jax import lax

from vllm_torchtpu.kernels.experimental.mkb.tools import cases as cs
from vllm_torchtpu.kernels.experimental.mkb.tools.cases import BF16, Case, Operand

LAYERS = 5
FP8 = jnp.float8_e4m3fn
HEAD_RANKS = 2
K_SCALE, V_SCALE = 0.7, 0.3


def _fp8_bytes(key, shape, dtype):
    del dtype
    return lax.bitcast_convert_type(jax.random.randint(key, shape, 0, 120, jnp.int32).astype(jnp.uint8), FP8)


def _operands(t, cfg):
    meta, pages = cs._meta_operands(t, cfg)
    meta = [o for o in meta if o.name in ("seq_lens", "block_tables", "cu_q_lens")]
    words = -(-2 * (cs.DCP // HEAD_RANKS) // 4)
    shape = (pages, cs.PAGE, words, 4, cs.D)
    ops = meta + [Operand("keys", (LAYERS, t, 1, cs.D), BF16, True, cs.normal()),
                  Operand("values", (LAYERS, t, 1, cs.D), BF16, True, cs.normal())]
    ops += [Operand(f"dkv_{l}", shape, FP8, True, _fp8_bytes, donate=True) for l in range(LAYERS)]
    return ops


def _kw():
    return dict(dcp=cs.DCP, head_ranks=HEAD_RANKS, rank=cs._dcp_rank()[0], k_scale=K_SCALE, v_scale=V_SCALE)


def _names():
    return tuple(f"dkv_{l}" for l in range(LAYERS))


def draft_kv_served(t, cfg):
    def fn(o):
        from vllm_torchtpu.layers.adapter import cp_draft_attention as cpd
        return {f"dkv_{l}": cpd.write_kv(o[f"dkv_{l}"], o["keys"][l], o["values"][l], o["seq_lens"],
                                         o["block_tables"], o["cu_q_lens"], interpret=cfg.interpret, **_kw())
                for l in range(LAYERS)}
    names = _names()
    return Case("draft_kv_served", t, cfg, _operands(t, cfg), fn, names, {n: n for n in names}, compare=names,
                family="draft_kv")


def draft_kv_stage(t, cfg):
    def fn(o):
        from vllm_torchtpu.kernels.experimental.mkb import draft_stage as ds
        caches = [o[f"dkv_{l}"] for l in range(LAYERS)]
        rows, pages, slots, max_runs = ds.kv_write_inputs(caches[0].shape, FP8, o["keys"], o["values"],
                                                          o["seq_lens"], o["block_tables"], o["cu_q_lens"], **_kw())
        views = [ds.word_rows_view(c) for c in caches]
        parts = ds.kv_write_parts(views[0], rows[0], pages, slots, max_runs=max_runs)
        if cfg.interpret:  # the CPU interpreter shows only aliased writes
            views = ds.kv_write_standalone(parts, rows, views, alias=True, interpret=True)
        else:
            token = ds.kv_write_standalone(parts, rows, views, alias=False)
            views = lax.optimization_barrier((token, views))[1]
        return {f"dkv_{l}": v.reshape(c.shape) for l, (v, c) in enumerate(zip(views, caches))}
    names = _names()
    return Case("draft_kv_stage", t, cfg, _operands(t, cfg), fn, names, {n: n for n in names}, compare=names,
                family="draft_kv")
