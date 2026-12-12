# SPDX-License-Identifier: Apache-2.0
"""Bench cases (mkb/tools/mb.py plug-ins, "pkg.mod:factory") for the MKB head stage (mkb/head_stage.py, WS10 D4).

- served_head: the served decode head per rank under the c16 dash env (TPU_LM_HEAD_TARGET_FP8=1, NORM_WEIGHT_HOIST):
  ir_ops fused_add_rms_norm (jnp) -> index_select -> the served kernels/fp8_lm_head Pallas kernel (the jax_op body of
  Fp8LMHeadMethod) -> XLA all-gather over the TP axis -> [:, :org_vocab]. The norm is the jnp twin of the torch op
  (the TPU job compares it with the torch_tpu op itself, d4/headtorch.py).
- mkb_head: head_stage.head_standalone (one gridless call: norm, row gather, streamed e4m3 head, in-kernel vocab AG).
  mkb_head_mul / mkb_head_recip: the other in-kernel norm forms. cfg.probe (--set probe=noag|nodma|nodot, "+"-joined)
  passes the stage's timing arms.
Rows: R = T (decode verify rows), logits_indices a fixed permutation of T (rows in index order).
"""

import numpy as np

from vllm_torchtpu.kernels.experimental.mkb.tools import cases as C
from vllm_torchtpu.kernels.experimental.mkb.tools.cases import BF16, E4M3, F32, I32, Case, Operand

VS, ORG = 25008, 200064


def _vs(cfg):
    """Per-rank vocab shard rows (smoke: 512 = one whole 512-row weight tile on both sides; XLA:CPU's dot bits
    depend on the tile shape)."""
    return 512 if cfg.interpret else VS


def _org(cfg):
    return cfg.n * _vs(cfg) - 37 if cfg.interpret else ORG


def _e4m3_rows(key, shape, dtype):
    """Per-row quantized head rows (fp8_lm_head.quantize: amax maps to 448), from a normal weight."""
    import jax
    import jax.numpy as jnp
    w = jax.random.normal(key, shape, F32)
    return (w * (448.0 / jnp.max(jnp.abs(w), axis=-1, keepdims=True))).astype(dtype)


def operands(t, cfg):
    rng = np.random.default_rng(cfg.seed + 77 * t)
    nw = (1.0 + rng.standard_normal((1, cfg.h)).astype(np.float32) * 0.05).astype(np.float32)
    idx = rng.permutation(t).astype(np.int32)
    return [Operand("hid", (t, cfg.h), BF16, True, C.normal(1.0)),
            Operand("res", (t, cfg.h), BF16, True, C.normal(4.0)),
            Operand("nw", (1, cfg.h), F32, False, nw),
            Operand("head_w", (_vs(cfg), cfg.h), E4M3, True, _e4m3_rows, weight=True),
            Operand("head_s", (1, _vs(cfg)), F32, True, C.uniform(1e-4, 3e-4)),
            Operand("idx", (t,), I32, False, idx)]


def served_head(t, cfg, gather=True, name="served_head"):
    def fn(o):
        from vllm_torchtpu.kernels.experimental.mkb import head_stage as HS
        return {"logits": HS.served_head(o["idx"], o["hid"], o["res"], o["nw"], o["head_w"], o["head_s"],
                                         org_vocab=_org(cfg), interpret=cfg.interpret, gather=gather)}
    return Case(name, t, cfg, operands(t, cfg), fn, ("logits",), {}, compare=("logits",), family="head")


def served_head_noag(t, cfg):
    """Timing probe: served_head with the local shard broadcast in place of the all-gather."""
    return served_head(t, cfg, gather=False, name="served_head_noag")


def _mkb(t, cfg, name, **kw):
    def fn(o):
        from jax import lax

        from vllm_torchtpu.kernels.experimental.mkb import head_stage as HS
        if cfg.interpret:
            kw.setdefault("bv", 512)
        parts = HS.head_parts(t, t, h=cfg.h, vs=_vs(cfg), tp=cfg.n, org_vocab=_org(cfg), probe=cfg.probe, **kw)
        rank = lax.axis_index("x").reshape(1).astype(I32)
        return {"logits": HS.head_standalone(parts, rank, o["idx"], o["hid"], o["res"], o["nw"], o["head_w"],
                                             o["head_s"], interpret=cfg.interpret)}
    return Case(name, t, cfg, operands(t, cfg), fn, ("logits",), {}, compare=("logits",), family="head")


def mkb_head(t, cfg):
    return _mkb(t, cfg, "mkb_head")


def mkb_head_mul(t, cfg):
    return _mkb(t, cfg, "mkb_head_mul", norm="mul")


def mkb_head_recip(t, cfg):
    return _mkb(t, cfg, "mkb_head_recip", norm="recip")


def mkb_head_nb3(t, cfg):
    return _mkb(t, cfg, "mkb_head_nb3", nbuf=3)


def mkb_head_layer(t, cfg):
    """The in-layer configuration (layers_call head=, fits the EP layer's VMEM at T8-32): 896-row tiles, two
    buffers, the partial tile in a round-robin buffer."""
    return _mkb(t, cfg, "mkb_head_layer", bv=896, nbuf=2, last_buf=False)


def mkb_head_tile(t, cfg):
    return _mkb(t, cfg, "mkb_head_tile", ag="tile")


def mkb_head_body(t, cfg):
    return _mkb(t, cfg, "mkb_head_body", dot="body")


def mkb_head_body_tile(t, cfg):
    return _mkb(t, cfg, "mkb_head_body_tile", dot="body", ag="tile")


def mkb_head_layer_tile(t, cfg):
    return _mkb(t, cfg, "mkb_head_layer_tile", bv=896, nbuf=2, last_buf=False, ag="tile")


def mkb_head_loop(t, cfg):
    """The rolled-loop form (one served grid step's body per vocab tile, per-tile AG): the TPU-bitwise candidate."""
    return _mkb(t, cfg, "mkb_head_loop", loop=True)


def mkb_head_loop_nb3(t, cfg):
    return _mkb(t, cfg, "mkb_head_loop_nb3", loop=True, nbuf=3)
