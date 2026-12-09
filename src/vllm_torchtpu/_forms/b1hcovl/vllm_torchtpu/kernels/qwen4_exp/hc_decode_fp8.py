# SPDX-License-Identifier: Apache-2.0
"""q38 K5 (ROOF-DEC-13 lever K5): FP8 HC weights on the W1 decode HC kernel (``TPU_QWEN4_HC_DECODE_FP8``, default off).

q38 K5B1 (K5B1-BUILD-1 for B1-CLIMB-49, 2026-12-05): this file is K5's b3 file (refs/roofdec/k5step-v1 62733d333a, blob
9c84262b) ported into _forms/b1. The kernel body, the packer arithmetic, the op builders and the op / kernel names are K5's.
Changed for b1 only: (1) b1's hc_decode_wide has no HCK floor key (TPU_QWEN4_HC_DECODE_WIDE_MIN_ROWS) and b1 has no
hc_decode_pipe (TPU_QWEN4_HC_DECODE_W1_PIPE), so ``served_choice`` checks neither and the floor is always None
(``_wide_applies``: MIN_TOKENS..MAX_TOKENS rows, the served b1 W1 kernel's own range); (2) IX evidence: ``pack_hc_fp8_weights``
names the converted target modules, never converts a module under an MTP / draft subtree, and prints the count converted
there (0); ``report_draft_hc`` (called once after the MTP draft loads) prints one line naming the draft's HC modules and
showing that none holds FP8 packs, and raises if one does.

A port of the X form's ``VLLM_TPU_MK_HC_FP8`` (``_forms/q38fxp``: megakernel/blocks/hc/block.py ``fp8_weights``;
megakernel_runtime/qwen38_wholestep_weights.py ``_fp8_columns`` / ``_hc_fp8``; qwen38_weights.py ``_hc_mix_operands``) onto the
b3 stock-path fused decode HC call: hc_decode_wide.py mode 1 with the INJ-MXU fold and the HCK schedule v2 (served kernel
``qwen4exp_hc_decode_combine_w1fs``).

* Weights: the X form's K-major packs, FP8 E4M3 with one f32 scale per output column (amax over K / 448; 1 where a column is
  all zero): ``hdn [hc*H, 384] = [down^T | inject^T | 0]`` (inject columns only with an injection gate) and
  ``hup [lowrank, hc*H] = up^T``. Scales are kept 2-D, ``[1, N]``.
* Numerics: bf16 activations, f32 accumulation, the column scale applied to the f32 dot result before the first bf16 rounding
  (block.py ``y * hdn_s`` / ``u * hup_s``); every other expression and rounding of the served mode-1 fold kernel is copied
  unchanged (phase A, the gate, the folded injection gate, the branch mean). The dots become NN (K-major weights). This is a
  precision change: DEV only; exact-form accuracy gates and the IX ruling before any served use. Never the MTP draft.
* Scope: the TARGET model only. ``pack_hc_fp8_weights`` runs once after the target loads (runner/tpu_runner.py) and registers
  four non-persistent buffers on every target GatedResidual whose fused decode op and FP8 twins are built. The draft never
  takes the fused decode op (mtp.py ``disable_decode_fused``) and is never packed.
* Rows: only the counts the wide kernel takes (``wide_applies``; b1 has no floor key); every other count keeps the served bf16
  ``hc_decode_mix`` (as fold and the HCK schedule do).
* Prerequisites: TPU_QWEN4_HC_DECODE_WIDE=1, TPU_QWEN4_HC_DECODE_INJECT_FOLD=1, TPU_QWEN4_HC_DECODE_W1_SCHED=1 (b1 has no
  W1_PIPE key); refused otherwise. Op names gain ``_f8``; kernel names gain ``f8``
  (``qwen4exp_hc_decode_combine_w1fsf8``), so classifiers on the served ``qwen4exp_hc`` prefix keep the rows.
"""

import functools
import hashlib
import os

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.qwen4_exp import hc_decode_wide as hcw
from vllm_torchtpu.kernels.qwen4_exp.hc_decode import hc_decode_mix

ENV = "TPU_QWEN4_HC_DECODE_FP8"
LANES = 128
FP8_MAX = 448.0
BUFFERS = ("_q38_hcf8_hdn", "_q38_hcf8_hup", "_q38_hcf8_hdn_s", "_q38_hcf8_hup_s")


def _wide_applies(tokens: int, min_rows) -> bool:
    """q38 K5B1: b1's ``hc_decode_wide.wide_applies(tokens)`` has no floor argument (no HCK floor key in _forms/b1), so the
    floor must be None here; the rows taken are then exactly the served b1 W1 kernel's (MIN_TOKENS..MAX_TOKENS, x16)."""
    if min_rows is not None:
        raise ValueError(f"{ENV}: _forms/b1 has no HC decode floor key (got min_rows {min_rows!r})")
    return hcw.wide_applies(tokens)


def fp8_enabled() -> bool:
    """The key, strictly: unset / "" / "0" off, "1" on, anything else refused (fail closed)."""
    value = os.environ.get(ENV, "").strip()
    if value in ("", "0"):
        return False
    if value == "1":
        return True
    raise ValueError(f"{ENV}={value!r}: expected unset, 0 or 1")


# ---------------------------------------------------------------- packing (torch, once after load)
def fp8_columns(w):
    """``w [K, N]`` as FP8 E4M3 with per-column (``N``) f32 scales ``[1, N]``: the X form's ``_fp8_columns``
    (qwen38_wholestep_weights.py l.96-101), same arithmetic; the result is a fresh contiguous base tensor."""
    import torch

    wf = w.float()
    amax = wf.abs().amax(dim=-2)
    scale = torch.where(amax > 0, amax / FP8_MAX, torch.ones_like(amax))
    q = (wf / scale.unsqueeze(-2)).to(torch.float8_e4m3fn).contiguous()
    return q, scale.reshape(1, -1).contiguous()


def hc_fp8_packs(module):
    """``(hdn, hup, hdn_s, hup_s)`` of one mixing hyper-connection (the X form's ``_hc_mix_operands`` + ``_hc_fp8``)."""
    import torch
    import torch.nn.functional as F

    down = module.input_mix_weight_down.weight.data  # [lowrank, hc*H]
    up = module.input_mix_weight_up.weight.data  # [hc*H, lowrank]
    cols = [down.t()]
    if hasattr(module, "block_inject_weight"):
        cols.append(module.block_inject_weight.weight.data.t())  # [hc*H, hc]
    hdn = torch.cat(cols, dim=1)
    hdn = F.pad(hdn, (0, -(-hdn.shape[1] // LANES) * LANES - hdn.shape[1]))
    hdn_q, hdn_s = fp8_columns(hdn)
    hup_q, hup_s = fp8_columns(up.t())
    return hdn_q, hup_q, hdn_s, hup_s


def _draft_named(name: str) -> bool:
    """q38 K5B1 IX guard: a module path inside an MTP / draft subtree (a path component 'mtp', 'mtp_*', 'draft',
    'draft_model' or 'drafter')."""
    return any(p == "mtp" or p.startswith("mtp_") or p in ("draft", "draft_model", "drafter") for p in name.split("."))


def _draft_ids(model) -> set:
    """ids of every module inside an MTP / draft subtree of ``model``: a draft-named path or a module whose class is a
    multi-token predictor / draft model (the target holds none: its loader skips every 'mtp.' tensor)."""
    ids = set()
    for name, sub in model.named_modules():
        cls = type(sub).__name__
        if _draft_named(name) or "MultiTokenPredictor" in cls or cls.endswith(("DraftModel", "Drafter")):
            ids.update(id(m) for m in sub.modules())
    return ids


def _names(names) -> str:
    """Module paths with each integer component collapsed to <i>: '<pattern> x<count> (<min>-<max>)', sorted."""
    ids, counts = {}, {}
    for n in names:
        parts = n.split(".")
        key = ".".join("<i>" if p.isdigit() else p for p in parts)
        ids.setdefault(key, []).extend(int(p) for p in parts if p.isdigit())
        counts[key] = counts.get(key, 0) + 1
    out = []
    for key in sorted(counts):
        out.append(f"{key or '<root>'} x{counts[key]}" + (f" ({min(ids[key])}-{max(ids[key])})" if ids[key] else ""))
    return ", ".join(out) if out else "none"


def pack_hc_fp8_weights(model) -> int:
    """Register the FP8 packs on every target GatedResidual whose fused decode op and FP8 twins exist (key set)."""
    if not fp8_enabled():
        return 0
    n_inj = n_noinj = skipped = 0
    shapes = set()
    draft_ids = _draft_ids(model)  # q38 K5B1: never converted (IX: the MTP draft stays at shipped precision)
    converted, excluded = [], []
    for qname, module in model.named_modules():
        if getattr(module, "_q38_hcf8_ops", None) is None:
            continue
        if id(module) in draft_ids:
            excluded.append(qname)
            continue
        if getattr(module, "_decode_mix_op", None) is None:
            skipped += 1  # fused decode off for this module (e.g. a draft-style disable_decode_fused): never packed
            continue
        converted.append(qname)
        packs = hc_fp8_packs(module)
        for name, tensor in zip(BUFFERS, packs):
            module.register_buffer(name, tensor, persistent=False)
        shapes.add((tuple(packs[0].shape), tuple(packs[1].shape)))
        if hasattr(module, "block_inject_weight"):
            n_inj += 1
        else:
            n_noinj += 1
    msg = (
        f"q38 K5 HCF8-PACK: {ENV}=1 packed {n_inj + n_noinj} target HC modules ({n_inj} with an injection gate, "
        f"{n_noinj} without; hdn/hup shapes {sorted(shapes)}, fp8 e4m3 per-column f32 scales); "
        f"fused-decode-off modules skipped {skipped};"
        f" K5B1 converted [{_names(converted)}]; converted under mtp/draft {sum(map(_draft_named, converted))};"
        f" excluded mtp/draft HC modules {len(excluded)} [{_names(excluded)}];"
    )
    hcw.logger.info(msg + hcw.rank_fields())
    print(msg + hcw.rank_fields(), flush=True)
    return n_inj + n_noinj


def report_draft_hc(draft) -> int:
    """q38 K5B1 IX evidence (key set; runner/tpu_runner.py, once after the MTP draft loads): one line per rank naming the
    draft's mixing HC modules, the number holding FP8 packs (0: the draft is never packed) and their weight dtypes.
    Raises if any draft HC module holds an FP8 pack. Returns the number of draft HC modules."""
    if not fp8_enabled():
        return 0
    if draft is None:
        msg = f"q38 K5 HCF8-DRAFT: {ENV}=1: no separate draft model found (nothing to report);"
        hcw.logger.info(msg + hcw.rank_fields())
        print(msg + hcw.rank_fields(), flush=True)
        return 0
    names, packed, fused, dtypes = [], [], [], set()
    for qname, module in draft.named_modules():
        if not hasattr(module, "input_mix_weight_down"):
            continue
        names.append(qname)
        if any(hasattr(module, b) for b in BUFFERS):
            packed.append(qname)
        if getattr(module, "_decode_mix_op", None) is not None:
            fused.append(qname)
        for attr in ("input_mix_weight_down", "input_mix_weight_up", "block_inject_weight"):
            w = getattr(getattr(module, attr, None), "weight", None)
            if w is not None:
                dtypes.add(str(w.dtype).replace("torch.", ""))
    msg = (
        f"q38 K5 HCF8-DRAFT: {ENV}=1: MTP draft HC modules at shipped precision: converted {len(packed)} of {len(names)} "
        f"[{_names(names)}]; draft HC weight dtypes {sorted(dtypes)}; draft modules with a fused decode op {len(fused)};"
    )
    hcw.logger.info(msg + hcw.rank_fields())
    print(msg + hcw.rank_fields(), flush=True)
    if packed:
        raise RuntimeError(f"{ENV}=1: FP8 HC packs on MTP draft modules {packed[:4]} (IX: the draft stays at shipped precision)")
    return len(names)


# ---------------------------------------------------------------- the kernel
def kernel_name(prologue: bool, inject: bool) -> str:
    """The served schedule-v2 name (``..._w1fs`` with an injection gate, ``..._w1s`` without) plus ``f8``."""
    return hcw.kernel_name(prologue, 1, "full", inject, True) + "f8"


def sem_count(tokens: int, prologue: bool, inject: bool) -> int:
    """DMA semaphores: one per copy."""
    blocks = len(hcw.row_blocks(tokens))
    count = 5 + blocks + len(hcw.row_blocks(tokens, hcw.ONEPASS_ROWS))  # w, hdn, hdn_s, hup, hup_s; rows in; mixed out
    if inject:
        count += 1  # injection out (the inject columns are inside hdn: no inject copy)
    if prologue:
        count += 1 + 2 * blocks  # prev injection; block rows in and h out per block
    return count


def _kernel(*refs, tokens, branches, hidden, lowrank, eps, prologue, inject):
    refs = list(refs)
    if prologue:
        res_hbm, blk_hbm, pinj_hbm = refs[:3]
        refs = refs[3:]
    else:
        res_hbm = refs.pop(0)
        blk_hbm = pinj_hbm = None
    w_hbm, dn_hbm, up_hbm, dns_hbm, ups_hbm = refs[:5]
    refs = refs[5:]
    mixed_hbm = refs.pop(0)
    injo_hbm = refs.pop(0) if inject else None
    h_hbm = refs.pop(0) if prologue else None
    res_vm, w_vm, dn_vm, up_vm, dns_vm, ups_vm, xn_vm, gate_vm, mixed_vm = refs[:9]
    refs = refs[9:]
    if prologue:
        blk_vm, pinj_vm = refs[:2]
        refs = refs[2:]
    else:
        blk_vm = pinj_vm = None
    injo_vm = refs.pop(0) if inject else None
    (sems,) = refs

    blocks = hcw.row_blocks(tokens)
    b2_blocks = hcw.row_blocks(tokens, hcw.ONEPASS_ROWS)  # HCK one-pass B2
    nn = (((1,), (0,)), ((), ()))  # K-major weights: plain pushes
    sem_ids = iter(range(sems.shape[0]))

    def copy(src, dst):
        return pltpu.make_async_copy(src, dst, sems.at[next(sem_ids)])

    # HCK schedule v2 (sched_dma): every copy started at kernel entry, in the served queue order (the whole working set is
    # under the served 64 MiB look-ahead at every row count the wide kernel takes).
    w_in = copy(w_hbm, w_vm)
    pinj_in = copy(pinj_hbm, pinj_vm) if prologue else None
    rows_in, blk_in = [], []
    for r0, rb in blocks:
        rows = pl.ds(r0, rb)
        rows_in.append(copy(res_hbm.at[rows, :], res_vm.at[rows, :]))
        blk_in.append(copy(blk_hbm.at[rows, :], blk_vm.at[rows, :]) if prologue else None)
    dn_in = copy(dn_hbm, dn_vm)
    dns_in = copy(dns_hbm, dns_vm)
    up_in = copy(up_hbm, up_vm)
    ups_in = copy(ups_hbm, ups_vm)
    started = [w_in, pinj_in]
    for pair in zip(rows_in, blk_in):
        started += list(pair)
    started += [dn_in, dns_in, up_in, ups_in]
    for c in started:
        if c is not None:
            c.start()
    w_in.wait()
    if prologue:
        pinj_in.wait()

    # ---------------------------------------------------------------- phase A (hc_decode_wide.py served_rows, mode 1 + fold)
    def served_rows(offset, rows):
        weight = w_vm[...].astype(jnp.float32)
        if prologue:
            block = blk_vm[pl.ds(offset, rows), :].astype(jnp.float32)
            prev_inj = pinj_vm[pl.ds(offset, rows), :]
        for b in range(branches):
            start = b * hidden
            if prologue:
                h = (
                    res_vm[pl.ds(offset, rows), pl.ds(start, hidden)].astype(jnp.float32)
                    + block * hcw._lane_column(prev_inj, b)
                ).astype(jnp.bfloat16)
                res_vm[pl.ds(offset, rows), pl.ds(start, hidden)] = h
                values = h.astype(jnp.float32)
            else:
                values = res_vm[pl.ds(offset, rows), pl.ds(start, hidden)].astype(jnp.float32)
            variance = jnp.sum(values * values, axis=-1, keepdims=True) / hidden
            normalized = values * jax.lax.rsqrt(variance + eps)
            norm = normalized * (1.0 + weight[None, start : start + hidden])
            norm = norm.astype(jnp.bfloat16)
            xn_vm[pl.ds(offset, rows), pl.ds(start, hidden)] = norm

    h_out = []
    for i, (r0, rb) in enumerate(blocks):
        rows_in[i].wait()
        if prologue:
            blk_in[i].wait()
        pieces, tail = divmod(rb, hcw.SERVED_PIECE)
        assert pieces >= 2 and tail in (0, 16), (rb, pieces, tail)

        def served_piece(index, carry, r0=r0):
            served_rows(pl.multiple_of(r0 + index * hcw.SERVED_PIECE, hcw.SERVED_PIECE), hcw.SERVED_PIECE)
            return carry

        jax.lax.fori_loop(0, pieces, served_piece, jnp.int32(0))
        if tail:
            served_rows(r0 + pieces * hcw.SERVED_PIECE, tail)
        if prologue:
            out = copy(res_vm.at[pl.ds(r0, rb), :], h_hbm.at[pl.ds(r0, rb), :])
            out.start()
            h_out.append(out)

    # ---------------------------------------------------------------- phase B1 (one NN dot over all rows)
    dn_in.wait()
    dns_in.wait()
    down_acc = jax.lax.dot_general(
        xn_vm[...], dn_vm[...], dimension_numbers=nn, preferred_element_type=jnp.float32
    )
    down_acc = down_acc * dns_vm[...]  # the X form's y * hdn_s (block.py l.234-235), before the first bf16 rounding
    if inject:
        # The inject columns sit in the last 128-lane tile (as the served fold).
        tile0 = lowrank // LANES * LANES
        lane0 = lowrank - tile0
        inj_tile = down_acc[:, tile0 : tile0 + LANES]
    down_acc = down_acc[:, :lowrank]
    gate = (down_acc.astype(jnp.bfloat16) / branches).astype(jnp.bfloat16)
    gate_vm[...] = jax.nn.silu(gate.astype(jnp.float32)).astype(jnp.bfloat16)
    if inject:
        # The served injection gate on the folded logits (hc_decode_wide.py l.484-494), unchanged.
        shape = (tokens, branches)
        lanes = jax.lax.broadcasted_iota(jnp.int32, shape, 1)
        logits = jnp.zeros(shape, jnp.float32)
        for j in range(branches):
            column = hcw._lane_column(inj_tile, lane0 + j)
            logits = jnp.where(lanes == j, column, logits)
        logits = logits.astype(jnp.bfloat16).astype(jnp.float32)
        injo_vm[...] = 2.0 * jax.nn.sigmoid(logits / branches)
        injo_out = copy(injo_vm, injo_hbm)
        injo_out.start()

    # ---------------------------------------------------------------- phase B2 (NN up dots, the served branch mean)
    up_in.wait()
    ups_in.wait()
    mixed_out = []
    for c0, rc in b2_blocks:
        rows = pl.ds(c0, rc)
        mixed = None
        for b in range(branches):
            start = b * hidden
            u = jax.lax.dot_general(
                gate_vm[rows, :],
                up_vm[:, pl.ds(start, hidden)],
                dimension_numbers=nn,
                preferred_element_type=jnp.float32,
            )
            u = u * ups_vm[:, pl.ds(start, hidden)]  # the X form's u * hup_s[b] (block.py l.275-276, l.292-293)
            logits = u.astype(jnp.bfloat16).astype(jnp.float32)
            weighted = jax.nn.sigmoid(logits) * xn_vm[rows, pl.ds(start, hidden)].astype(jnp.float32)
            mixed = weighted if mixed is None else mixed + weighted
        mixed_vm[rows, :] = (mixed / branches).astype(jnp.bfloat16)
        out = copy(mixed_vm.at[rows, :], mixed_hbm.at[rows, :])
        out.start()
        mixed_out.append(out)

    for out in h_out:
        out.wait()
    if inject:
        injo_out.wait()
    for out in mixed_out:
        out.wait()


@functools.partial(jax.jit, static_argnames=("branches", "hidden", "eps", "inject", "min_rows", "interpret"))
def _hc_decode_mix_fp8(
    x, weight, hdn, hup, hdn_s, hup_s, block, prev_injection, *, branches, hidden, eps, inject, min_rows, interpret
):
    tokens, width = x.shape
    lowrank = hup.shape[0]
    n_down = hdn.shape[1]
    prologue = block is not None
    fp8, f32, bf16 = jnp.dtype(jnp.float8_e4m3fn), jnp.dtype(jnp.float32), jnp.dtype(jnp.bfloat16)
    if (
        not _wide_applies(tokens, min_rows)
        or width != branches * hidden
        or hidden % hcw.CHUNK
        or weight.shape != (width,)
        or hdn.shape != (width, n_down)
        or n_down % LANES
        or n_down < lowrank + (branches if inject else 0)
        or (inject and lowrank // LANES != (lowrank + branches - 1) // LANES)
        or hup.shape != (lowrank, width)
        or hdn_s.shape != (1, n_down)
        or hup_s.shape != (1, width)
        or jnp.dtype(hdn.dtype) != fp8
        or jnp.dtype(hup.dtype) != fp8
        or jnp.dtype(hdn_s.dtype) != f32
        or jnp.dtype(hup_s.dtype) != f32
        or jnp.dtype(x.dtype) != bf16
        or jnp.dtype(weight.dtype) != bf16
        or (prologue and (block.shape != (tokens, hidden) or jnp.dtype(block.dtype) != bf16))
        or (prologue and (prev_injection.shape != (tokens, branches) or jnp.dtype(prev_injection.dtype) != f32))
    ):
        raise ValueError(
            "HC decode mix (K5 fp8) requires bf16 rows the wide kernel takes, fp8 K-major hdn [hc*H, 128k] / hup "
            "[lowrank, hc*H] and f32 [1, N] column scales"
        )
    name = kernel_name(prologue, inject)
    # q38 K5 trace-time engagement line (prints when this shape is traced, i.e. on a cold compile).
    hcw.logger.info(
        f"q38 K5 HCF8 traced: rows {tokens}, kernel {name}, hdn {n_down}x{width} hup {lowrank}x{width} fp8 e4m3,"
        + hcw.rank_fields()
    )
    any_space = pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM)
    out_shape = [jax.ShapeDtypeStruct((tokens, hidden), jnp.bfloat16)]
    if inject:
        out_shape.append(jax.ShapeDtypeStruct((tokens, branches), jnp.float32))
    if prologue:
        out_shape.append(jax.ShapeDtypeStruct((tokens, width), jnp.bfloat16))
    scratch = [
        pltpu.VMEM((tokens, width), jnp.bfloat16),  # res_vm (rows in, then h)
        pltpu.VMEM((width,), jnp.bfloat16),  # w_vm
        pltpu.VMEM((width, n_down), jnp.float8_e4m3fn),  # dn_vm (K-major hdn)
        pltpu.VMEM((lowrank, width), jnp.float8_e4m3fn),  # up_vm (K-major hup)
        pltpu.VMEM((1, n_down), jnp.float32),  # dns_vm
        pltpu.VMEM((1, width), jnp.float32),  # ups_vm
        pltpu.VMEM((tokens, width), jnp.bfloat16),  # xn_vm
        pltpu.VMEM((tokens, lowrank), jnp.bfloat16),  # gate_vm
        pltpu.VMEM((tokens, hidden), jnp.bfloat16),  # mixed_vm
    ]
    if prologue:
        scratch += [
            pltpu.VMEM((tokens, hidden), jnp.bfloat16),  # blk_vm
            pltpu.VMEM((tokens, branches), jnp.float32),  # pinj_vm
        ]
    if inject:
        scratch.append(pltpu.VMEM((tokens, branches), jnp.float32))  # injo_vm
    scratch.append(pltpu.SemaphoreType.DMA((sem_count(tokens, prologue, inject),)))
    args = ([x, block, prev_injection] if prologue else [x]) + [weight, hdn, hup, hdn_s, hup_s]
    outs = pl.pallas_call(
        functools.partial(
            _kernel,
            tokens=tokens,
            branches=branches,
            hidden=hidden,
            lowrank=lowrank,
            eps=eps,
            prologue=prologue,
            inject=inject,
        ),
        in_specs=[any_space] * len(args),
        out_specs=[any_space] * len(out_shape),
        out_shape=out_shape,
        scratch_shapes=scratch,
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=hcw.VMEM_LIMIT),
        interpret=interpret,
        name=name,
    )(*args)
    mixed = outs[0]
    injection = outs[1] if inject else None
    if prologue:
        return mixed, injection, outs[-1]
    return mixed, injection


def hc_decode_mix_fp8_auto(
    x,
    weight,
    down,
    up,
    inject_weight,
    hdn,
    hup,
    hdn_s,
    hup_s,
    *,
    branches: int,
    hidden: int,
    eps: float,
    block=None,
    prev_injection=None,
    max_tile=0,
    min_rows=None,
    interpret=False,
):
    """The FP8 W1 kernel where ``wide_applies`` (the served floor ``min_rows``), else the served bf16 ``hc_decode_mix``.

    Same returns as ``hc_decode_mix_wide_auto``. The choice is made on the concrete row count of the traced bucket, so the
    torch-side gate is unchanged; the bf16 ``down`` / ``up`` / ``inject_weight`` are read only by the fallback and the fp8
    packs only by the FP8 kernel."""
    if _wide_applies(x.shape[0], min_rows):
        return _hc_decode_mix_fp8(
            x,
            weight,
            hdn,
            hup,
            hdn_s,
            hup_s,
            block,
            prev_injection,
            branches=branches,
            hidden=hidden,
            eps=eps,
            inject=inject_weight is not None,
            min_rows=min_rows if x.shape[0] < hcw.MIN_TOKENS else None,
            interpret=interpret,
        )
    return hc_decode_mix(
        x,
        weight,
        down,
        up,
        inject_weight,
        branches=branches,
        hidden=hidden,
        eps=eps,
        block=block,
        prev_injection=prev_injection,
        max_tile=max_tile,
        interpret=interpret,
    )


# ---------------------------------------------------------------- op builders (key set only)
def served_choice():
    """Validate the served W1 configuration through vllm_adapter's own choice and return ``(impl_tag, min_rows)``."""
    from vllm_torchtpu import envs
    from vllm_torchtpu.kernels.qwen4_exp import vllm_adapter

    if not fp8_enabled():
        raise ValueError(f"{ENV} is not set")
    _, tag = vllm_adapter._decode_mix_choice()
    # q38 K5B1: _forms/b1 has neither TPU_QWEN4_HC_DECODE_W1_PIPE nor TPU_QWEN4_HC_DECODE_WIDE_MIN_ROWS; the served W1
    # schedule-v2 fold op is tagged exactly '_w1fs' there.
    if (
        envs.TPU_QWEN4_HC_DECODE_WIDE != 1
        or not envs.TPU_QWEN4_HC_DECODE_INJECT_FOLD
        or envs.TPU_QWEN4_HC_DECODE_W1_SCHED != "1"
        or tag != "_w1fs"
    ):
        raise ValueError(
            f"{ENV}=1 needs TPU_QWEN4_HC_DECODE_WIDE=1, TPU_QWEN4_HC_DECODE_INJECT_FOLD=1 and TPU_QWEN4_HC_DECODE_W1_SCHED=1 "
            f"(got WIDE {envs.TPU_QWEN4_HC_DECODE_WIDE}, tag {tag!r})"
        )
    return tag, None


@functools.cache
def _log_engaged(tag: str) -> None:
    msg = f"q38 K5 HCF8: {ENV}=1 engaged: FP8 HC weights (e4m3, per-column f32 scales) on the W1 kernel, op tag {tag},"
    hcw.logger.info(msg + hcw.rank_fields())
    print(msg + hcw.rank_fields(), flush=True)


@functools.cache
def build_fp8_ops(branches: int, hidden: int, eps: float, inject: bool):
    """``(mix_op, combine_mix_op)``: the FP8 twins of vllm_adapter.build_decode_mix_op / build_decode_combine_mix_op. Each
    takes the served op's arguments followed by ``(hdn, hup, hdn_s, hup_s)``. ``combine_mix_op`` is None where the served
    builder is not called (no injection gate and TPU_QWEN4_HC_DECODE_FOLD unset)."""
    import torch
    from torch_tpu._internal import pallas

    from vllm_torchtpu import envs

    tag, min_rows = served_choice()
    tag += "_f8"
    _log_engaged(tag)
    eps_tag = hashlib.sha1(repr(eps).encode()).hexdigest()[:8]
    max_tile = envs.TPU_QWEN4_HC_DECODE_TILE_ROWS
    tile_tag = f"_t{max_tile}" if max_tile else ""
    static = dict(branches=branches, hidden=hidden, eps=eps, max_tile=max_tile, min_rows=min_rows)

    if inject:

        def mix_core(  # q38 K5STEP R1: argument / return annotations as vllm_adapter's served cores carry them; torch_tpu's
            # pallas.jax_op refuses a core without them (K5CPU p3 j-40bd69f2 I1: 'Missing argument type annotation for JAX function')
            x: jax.Array, weight: jax.Array, down: jax.Array, up: jax.Array, inject_weight: jax.Array,
            hdn: jax.Array, hup: jax.Array, hdn_s: jax.Array, hup_s: jax.Array,
        ) -> tuple[jax.Array, jax.Array]:
            return hc_decode_mix_fp8_auto(x, weight, down, up, inject_weight, hdn, hup, hdn_s, hup_s, **static)

    else:

        def mix_core(  # q38 K5STEP R1 (annotations, as above)
            x: jax.Array, weight: jax.Array, down: jax.Array, up: jax.Array,
            hdn: jax.Array, hup: jax.Array, hdn_s: jax.Array, hup_s: jax.Array,
        ) -> jax.Array:
            return hc_decode_mix_fp8_auto(x, weight, down, up, None, hdn, hup, hdn_s, hup_s, **static)[0]

    mix_op = pallas.jax_op(
        f"qwen4_exp::hc_decode_c{branches}_h{hidden}_e{eps_tag}{'_inj' if inject else ''}{tile_tag}{tag}_v1", mix_core
    )

    def mixed_like(x):
        return x.new_empty((x.shape[0], hidden), dtype=torch.bfloat16)

    if inject:

        @mix_op.register_fake
        def mix_fake(x, weight, down, up, inject_weight, hdn, hup, hdn_s, hup_s):
            return mixed_like(x), x.new_empty((x.shape[0], branches), dtype=torch.float32)

    else:

        @mix_op.register_fake
        def mix_fake(x, weight, down, up, hdn, hup, hdn_s, hup_s):
            return mixed_like(x)

    if not (inject or envs.TPU_QWEN4_HC_DECODE_FOLD):
        return mix_op, None

    if inject:

        def comb_core(  # q38 K5STEP R1 (annotations, as above)
            residual: jax.Array, block: jax.Array, prev_injection: jax.Array, weight: jax.Array, down: jax.Array,
            up: jax.Array, inject_weight: jax.Array, hdn: jax.Array, hup: jax.Array, hdn_s: jax.Array, hup_s: jax.Array,
        ) -> tuple[jax.Array, jax.Array, jax.Array]:
            return hc_decode_mix_fp8_auto(
                residual, weight, down, up, inject_weight, hdn, hup, hdn_s, hup_s,
                block=block, prev_injection=prev_injection, **static,
            )

        name = f"qwen4_exp::hc_decode_combine_c{branches}_h{hidden}_e{eps_tag}{tile_tag}{tag}_v1"
    else:

        def comb_core(  # q38 K5STEP R1 (annotations, as above)
            residual: jax.Array, block: jax.Array, prev_injection: jax.Array, weight: jax.Array, down: jax.Array,
            up: jax.Array, hdn: jax.Array, hup: jax.Array, hdn_s: jax.Array, hup_s: jax.Array,
        ) -> tuple[jax.Array, jax.Array]:
            mixed, _, combined = hc_decode_mix_fp8_auto(
                residual, weight, down, up, None, hdn, hup, hdn_s, hup_s,
                block=block, prev_injection=prev_injection, **static,
            )
            return mixed, combined

        name = f"qwen4_exp::hc_decode_combine_c{branches}_h{hidden}_e{eps_tag}_noinj{tile_tag}{tag}_v1"

    comb_op = pallas.jax_op(name, comb_core)

    def combined_like(residual):
        return residual.new_empty(residual.shape, dtype=torch.bfloat16)

    if inject:

        @comb_op.register_fake
        def comb_fake(residual, block, prev_injection, weight, down, up, inject_weight, hdn, hup, hdn_s, hup_s):
            gate = residual.new_empty((residual.shape[0], branches), dtype=torch.float32)
            return mixed_like(residual), gate, combined_like(residual)

    else:

        @comb_op.register_fake
        def comb_fake(residual, block, prev_injection, weight, down, up, hdn, hup, hdn_s, hup_s):
            return mixed_like(residual), combined_like(residual)

    return mix_op, comb_op
