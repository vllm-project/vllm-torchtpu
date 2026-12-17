# SPDX-License-Identifier: Apache-2.0
"""TPU_MINIMAX_M3_MK_WS_PAD mb / bitwise cases: a src-T decode step (T24) on the dst-T program (T32) over zero-padded
rows, as model.forward runs it (mkb_ws.pad_rows_body before, unpad_rows_body after). Every case takes the SAME
src-T operands as the served src-T cases (cases.Pool shares them by name / shape): qkv, residual, cos_sin [src, ...]
and the src step's metadata (cu_q_lens ends at src, so rows src..dst-1 of the padded step are padding rows).

  mkb_c32_split_pad      c32_attn.mkb_attn_split on the padded rows, xa sliced back: pairs with served_c32 at src
                         on xa AND the caches (kv_00 / idx_00 / scale): the padded MKB attention writes exactly the
                         served src step's KV
  mkb_c32_split_stk_pad  the same on the KV_STACK stacks: pairs with served_c32_stk on xa
  ws_pad / ws_pad_tp     ws_mb.ws_period (EP tail / TP tail) on the padded rows (WS_NL layers), qkv / residual sliced
  ws_padg / ws_padg_tp   the same with rows src..dst-1 filled with real data (the first rows repeated) instead of
                         zeros: "the dst program's first src rows". Pair ws_pad:ws_padg on (qkv, residual, kv_stk,
                         idx_stk, scale): padding rows change no real row and write no cache entry
  ws_pad_vm              ws_pad with TPU_MKB_WS_VALID_MASK=1 traced in (Kernel A masks the padding rows; the EP tail
                         skips them): pair ws_pad:ws_pad_vm (same bits, fewer routed rows)
Run with --tokens <src> (24). WS_PAD_DST (default 32) is the program's T.

  mb --tokens 24 --arms ...c32_attn:served_c32,...ws_pad_mb:mkb_c32_split_pad --pairs served_c32:mkb_c32_split_pad
"""

import os

import jax.numpy as jnp

from vllm_torchtpu.kernels.experimental.mkb import c32_attn as M  # noqa: I001  (applies the c32 env first)
from vllm_torchtpu.kernels.experimental.mkb import ws_mb
from vllm_torchtpu.kernels.experimental.mkb.tools import cases as C

DST = int(os.environ.get("WS_PAD_DST", "32"))
ROW_OPS = ("qkv", "residual", "cos_sin")  # the [T, ...] operands model.forward pads (cos_sin: from padded positions)


def _pad(x, fill: bool):
    from vllm_torchtpu.models.minimax_m3 import mkb_ws
    if not fill:
        return mkb_ws.pad_rows_body(x, DST)
    k = DST - x.shape[0]
    reps = -(-k // x.shape[0])
    return jnp.concatenate([x] + [x] * reps, axis=0)[:DST]


def padded(o: dict, fill: bool = False) -> dict:
    """The src-T operands with ROW_OPS padded to DST rows (zeros: the served pad op; fill: real-looking rows)."""
    return {**o, **{k: _pad(o[k], fill) for k in ROW_OPS if k in o}}


def _cut(r: dict, t: int, keys) -> dict:
    from vllm_torchtpu.models.minimax_m3 import mkb_ws
    like = jnp.zeros((t, 1), jnp.bfloat16)
    return {k: (mkb_ws.unpad_rows_body(v, like) if k in keys else v) for k, v in r.items()}


def _check(t):
    if t >= DST or t % 8:
        raise ValueError(f"ws_pad_mb: --tokens {t} must be a multiple of 8 below WS_PAD_DST={DST}")


def mkb_c32_split_pad(t, cfg):
    """served_c32's operands at src T; the MKB split attention at DST on the padded rows."""
    _check(t)
    base = M.served_c32(t, cfg)

    def fn(o):
        r = M.mkb_attn_split(padded(o), cfg)
        return _cut(r, t, ("xa", "residual"))
    return C.Case("mkb_c32_split_pad", t, base.cfg, base.operands, fn, base.outputs, base.carry,
                  compare=base.compare, family=base.family, meta=base.meta)


def mkb_c32_split_stk_pad(t, cfg):
    _check(t)
    base = M.mkb_c32_split_stk(t, cfg)

    def fn(o):
        return _cut(M.mkb_attn_split_stk(padded(o), cfg), t, ("xa", "residual"))
    return C.Case("mkb_c32_split_stk_pad", t, base.cfg, base.operands, fn, base.outputs, base.carry,
                  compare=base.compare, family=base.family, meta=base.meta)


def _ws(t, cfg, name, moe, fill, vm=False):
    _check(t)
    base = ws_mb.ws_period(t, cfg, moe=moe, bskip=True, pre=True)  # src-T operands, the served period options
    inner = base.fn

    def fn(o):
        if vm:
            os.environ["TPU_MKB_WS_VALID_MASK"] = "1"  # read at trace time (ws_period.valid_mask_on)
        try:
            # the mb EP tail is built with skip_padded=True (ws_mb._ep_stage), as mkb_ws does under VALID_MASK
            r = inner(padded(o, fill))
        finally:
            if vm:
                os.environ.pop("TPU_MKB_WS_VALID_MASK", None)
        return _cut(r, t, ("qkv", "residual"))
    return C.Case(name, t, base.cfg, base.operands, fn, base.outputs, base.carry, compare=base.compare,
                  family=base.family, meta=base.meta)


def ws_pad(t, cfg):
    return _ws(t, cfg, "ws_pad", "ep", False)


def ws_padg(t, cfg):
    return _ws(t, cfg, "ws_padg", "ep", True)


def ws_pad_vm(t, cfg):
    return _ws(t, cfg, "ws_pad_vm", "ep", False, vm=True)


def ws_pad_tp(t, cfg):
    return _ws(t, cfg, "ws_pad_tp", "tp", False)


def ws_padg_tp(t, cfg):
    return _ws(t, cfg, "ws_padg_tp", "tp", True)


def ws_period_ep_opt_dst(t, cfg):
    """ws_mb.ws_period_ep_opt at DST with its own DST operands (a full DST step: the time of the program itself)."""
    return ws_mb.ws_period(DST, cfg, moe="ep", bskip=True, pre=True, name="ws_period_ep_opt_dst")
