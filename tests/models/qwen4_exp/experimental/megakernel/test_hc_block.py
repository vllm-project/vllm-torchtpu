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
"""`HCSublayer`: reference vs the PyTorch definition, and kernel vs reference."""

from __future__ import annotations

import dataclasses
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh

from vllm_torchtpu.megakernel.core import kernel
from vllm_torchtpu.megakernel.core.exec_spec import ExecSpec, Tiles
from vllm_torchtpu.megakernel.core.modules.hc import (
    RESIDUAL_OUT,
    HCSublayer,
    hc_combine,
    hc_mix,
)
from vllm_torchtpu.megakernel.core.modules.moe import MoEModule as MoEBlock
from vllm_torchtpu.megakernel.core.ops import BF16, F32
from vllm_torchtpu.megakernel.core.spec import LayerType, ModelSpec
from vllm_torchtpu.megakernel.core.weights.spec_inputs import random_spec_inputs
from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.models import qwen38
from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.models.qwen38_pack import (
    pack_weights,
    shard_step_inputs,
)

NHC, H_SUB, LOWRANK = 4, 256, 64

_TILES = Tiles(bank=1 << 20, nbd=10, nbe=8, ebank=512 << 10, vmem_mib=64)


@dataclasses.dataclass(frozen=True)
class _ResidualGeometry:
    """Core geometry of an HC model: the residual is all `NHC` streams."""

    L: int = 1
    H: int = NHC * H_SUB
    eps: float = 1e-6
    zero_centered_norm: bool = True

    def check(self, ex: ExecSpec) -> None:
        assert self.L >= 1 and self.H > 0 and self.H % 128 == 0
        assert ex.R >= 1 and 1 <= ex.B <= ex.M <= 128


def _hc_params(key: jax.Array, L: int) -> dict[str, jax.Array]:
    k = jax.random.split(key, 4)
    W = NHC * H_SUB
    return {
        "norm": jax.random.normal(k[0], (L, W), F32) * 0.05,
        "down": (jax.random.normal(k[1], (L, W, LOWRANK), F32) * 0.03).astype(BF16),
        "up": (jax.random.normal(k[2], (L, LOWRANK, W), F32) * 0.1).astype(BF16),
        "inj": (jax.random.normal(k[3], (L, W, NHC), F32) * 0.3).astype(BF16),
    }


def _hc_weight_arrays(name: str, hc: dict[str, jax.Array], R: int) -> dict[str, Any]:
    blk = HCSublayer(
        MoEBlock(),
        inner_geometry=dataclasses.replace(qwen38.TINY.inner(R, 1), H=H_SUB),
        nhc=NHC,
        lowrank=LOWRANK,
    )
    L, W = hc["down"].shape[0], NHC * H_SUB
    hdn = jnp.zeros((L, W, blk.n_down), BF16)
    hdn = (
        hdn.at[:, :, :LOWRANK]
        .set(hc["down"])
        .at[:, :, LOWRANK : LOWRANK + NHC]
        .set(hc["inj"])
    )
    hup = jnp.zeros((L, blk.k_up, W), BF16).at[:, :LOWRANK].set(hc["up"])

    def rep(x):
        return jnp.broadcast_to(x[None], (R, *x.shape))

    out = {f"{name}_hdn": rep(hdn)}
    for b in range(NHC):
        out[f"{name}_hup{b}"] = rep(hup[..., b * H_SUB : (b + 1) * H_SUB])
    return out


def _torch_gated_residual(x, norm_w, down, up, inj, block, nhc, eps):
    """The checkpoint's decode-path GatedResidual mix + combine, verbatim in torch."""
    torch = pytest.importorskip("torch")
    F = torch.nn.functional
    h = x.shape[-1] // nhc
    flat = x.float()
    parts = []
    for b in range(nhc):
        v = flat[..., b * h : (b + 1) * h]
        var = v.square().mean(dim=-1, keepdim=True)
        parts.append(v * torch.rsqrt(var + eps))
    norm = (torch.cat(parts, dim=-1) * (1.0 + norm_w.float())).to(x.dtype)
    gate = F.linear(norm, down) / nhc
    gate = F.silu(gate.float()).to(gate.dtype)
    gate = F.linear(gate, up)
    gate = torch.sigmoid(gate.float())
    weighted = gate * norm.float()
    mixed = weighted[..., :h]
    for b in range(1, nhc):
        mixed = mixed + weighted[..., b * h : (b + 1) * h]
    mixed = (mixed / nhc).to(x.dtype)
    injection = 2.0 * torch.sigmoid(F.linear(norm, inj).float() / nhc)
    out = torch.cat(
        [
            x.float()[..., b * h : (b + 1) * h]
            + block.float() * injection[..., b : b + 1]
            for b in range(nhc)
        ],
        dim=-1,
    ).to(x.dtype)
    return mixed, out


def test_hc_reference_matches_torch_definition():
    torch = pytest.importorskip("torch")
    T, W = 8, NHC * H_SUB
    key = jax.random.PRNGKey(0)
    hc = {k: v[0] for k, v in _hc_params(key, 1).items()}
    x = jax.random.normal(jax.random.PRNGKey(1), (T, W), F32).astype(BF16)
    block = jax.random.normal(jax.random.PRNGKey(2), (T, H_SUB), F32).astype(BF16)

    def tt(a, dt=torch.bfloat16):
        return torch.from_numpy(np.asarray(a, np.float32)).to(dt)

    mixed_t, out_t = _torch_gated_residual(
        tt(x),
        tt(hc["norm"], torch.float32),
        tt(hc["down"]).T.contiguous(),
        tt(hc["up"]).T.contiguous(),
        tt(hc["inj"]).T.contiguous(),
        tt(block),
        NHC,
        1e-6,
    )
    mixed, xn = hc_mix(x, hc, nhc=NHC, eps=1e-6)
    out = hc_combine(block, x, xn, hc, nhc=NHC)
    np.testing.assert_allclose(
        np.asarray(mixed), mixed_t.float().numpy(), atol=1e-2, rtol=1e-2
    )
    np.testing.assert_allclose(
        np.asarray(out), out_t.float().numpy(), atol=1e-2, rtol=1e-2
    )
    assert float(np.mean(np.asarray(mixed) == mixed_t.float().numpy())) > 0.98


def _run_hc_moe(
    T: int,
    hc_cls: type = HCSublayer,
    tiles: Tiles = _TILES,
    R: int = 2,
    e_slots: int = 0,
    split: bool | str = False,
) -> tuple[np.ndarray, np.ndarray]:
    """`e_slots` > E / R: redundant expert copies (`ecopy`); `split`: the copy slots
    in their own operands (`MoEModule(split_copies=True)`, VLLM_TPU_MK_EXPERT_COPIES),
    `"zero_copies"` with zeroed copy scales (a positive control)."""
    B = 2 * T
    ex = ExecSpec(R=R, B=B, T=T, ctx=128, interpret=True, tiles=tiles)
    gi = dataclasses.replace(
        qwen38.TINY.inner(R, 1),
        L=1,
        att_every=1,
        H=H_SUB,
        NH=max(8, R),
        IS=max(256, 128 * R),  # a 128-lane shared-expert slice per rank
        moe_tp=False,
        e_slots=e_slots,
    )
    g = _ResidualGeometry()
    pos, _, w_l, _ = random_spec_inputs(
        jax.random.PRNGKey(31), qwen38.inner_spec(gi), ex
    )
    # Library test scales give a ~5e-5 MoE delta; scale the output projections so
    # the sublayer is visible next to the residual.
    w_l = {**w_l, "e2_s": w_l["e2_s"] * 2000.0, "sh2_s": w_l["sh2_s"] * 2000.0}
    hc = _hc_params(jax.random.PRNGKey(31), 1)
    x = jax.random.normal(jax.random.PRNGKey(32), (B, g.H), F32).astype(BF16)

    moe = MoEBlock(geometry=gi, moe_tp=False, split_copies=bool(split))
    hc_l0 = {k: v[0] for k, v in hc.items()}
    mixed, xn = hc_mix(x, hc_l0, nhc=NHC, eps=g.eps)
    delta, _ = moe.reference(w_l, mixed, None, g=gi, ex=ex, layer_idx=0)
    ref = hc_combine(delta, x, xn, hc_l0, nhc=NHC)
    # The positive control needs distinct per-stream gates and a visible delta.
    inj = 2.0 * jax.nn.sigmoid(jnp.dot(xn, hc_l0["inj"].astype(F32)) / NHC)
    assert float(jnp.std(inj[:, 0] - inj[:, -1])) > 0.05
    assert float(jnp.std(delta)) > 0.05

    blk = hc_cls(moe, inner_geometry=gi, nhc=NHC, lowrank=LOWRANK, emit_residual=True)
    spec = ModelSpec(
        name="hc_moe", config=g, layer_type=LayerType("hc_moe", slots=(blk,))
    )
    es = jnp.concatenate([w_l["e13_s"], w_l["e2_s"]], axis=-1)[:, :, :, None, :]
    # split: the copy slots in their own operands
    n_own = gi.E // R if split else es.shape[2]
    weights = {
        "router": jnp.broadcast_to(w_l["router"][None], (R, *w_l["router"].shape)),
        "sh13": w_l["sh13"],
        "sh2": w_l["sh2"],
        "e13": tuple(w_l["e13"][:, ln, :n_own] for ln in range(gi.L)),
        "e2": tuple(w_l["e2"][:, ln, :n_own] for ln in range(gi.L)),
        "es": es[:, :, :n_own],
        **_hc_weight_arrays(blk.name, hc, R),
    }
    if split:
        zero = split == "zero_copies"  # positive control: copies with zero scales
        weights.update(
            e13x=w_l["e13"][:, :, n_own:],
            e2x=w_l["e2"][:, :, n_own:],
            esx=es[:, :, n_own:] * (0.0 if zero else 1.0),
        )
    smalls = {
        k: w_l[k]
        for k in ("post_norm", "sh_gate", "sh13_s", "sh2_s", "ecopy")
        if k in w_l
    }
    smalls[f"{blk.name}_hcn"] = hc["norm"]
    mesh = Mesh(np.array(jax.devices()[:R]), ("tp",))
    w_mk = pack_weights(spec, ex, weights, smalls)
    pos_mk, hid_mk, w_mk, st_mk = shard_step_inputs(mesh, ex, pos, x, w_mk, {})
    step, _ = kernel.make_step(mesh, spec, ex)
    _, outs = step(pos_mk, hid_mk, w_mk, st_mk)
    res = np.asarray(outs[RESIDUAL_OUT].reshape(R, ex.M, g.H)[:, :B], np.float32)
    return res, np.asarray(ref, np.float32)


@pytest.mark.parametrize("T", [1, 2])
def test_hc_moe_kernel_matches_reference(T: int):
    res, ref = _run_hc_moe(T)
    for r in range(res.shape[0]):
        np.testing.assert_allclose(res[r], ref, atol=2e-2, rtol=2e-2)


class _SwappedInjection(HCSublayer):
    """Fault: injection gates applied to the streams in reverse order."""

    def _set_injection(self, ctx, y):
        super()._set_injection(ctx, y[:, : self.nhc][:, ::-1])


def test_hc_moe_fault_is_caught():
    res, ref = _run_hc_moe(1, _SwappedInjection)
    assert float(np.max(np.abs(res[0] - ref))) > 2e-2


@pytest.mark.parametrize("R,hier", [(2, 0), (8, 1), (8, 2)])
def test_hc_allreduce_folded_payload_bit_identical(R: int, hier: int):
    """B = 4 valid rows under MR = 8 payload rows (`hc_fold`): the ring sends the valid
    rows folded into MR rows of h / 2 lanes, and the unfolded sum equals the `[MR, h]`
    payload's."""
    from jax import lax
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import PartitionSpec as P

    from vllm_torchtpu.megakernel.core.collectives import AllReduceRing
    from vllm_torchtpu.megakernel.core.modules.hc import comm as hc_comm
    from vllm_torchtpu.megakernel.core.ops import I32

    devs = jax.devices("cpu")
    assert len(devs) >= R, f"Expected >= {R} CPU devices, found {len(devs)}"
    h = 512  # h / 2 / 2 = 128 lanes: the pair halves of hier = 2 stay lane-aligned
    ex = ExecSpec(
        R=R,
        B=4,
        T=1,
        ctx=128,
        interpret=True,
        tiles=dataclasses.replace(_TILES, hier=hier),
    )
    assert hc_comm.hc_fold(ex, h) == 2

    def run(ex_p):
        """All-reduce of 4 valid rows with the ring (and buffers) planned for `ex_p`."""
        cp = dataclasses.replace(hc_comm.hc_comm_params(ex_p, h), B=4)
        reqs = {q.name: q.spec for q in hc_comm.hc_comm_scratch(ex_p, h)}
        names = list(reqs)

        def body(x_ref, out_ref, *scr_refs):
            scr = {n[3:]: r for n, r in zip(names, scr_refs, strict=False)}
            me = lax.axis_index("tp").astype(I32)
            if R > 1:
                bar = pltpu.get_barrier_semaphore()
                for off in range(1, R):
                    pl.semaphore_signal(
                        bar,
                        1,
                        device_id=(me ^ off,),
                        device_id_type=pl.DeviceIdType.MESH,
                    )
                pl.semaphore_wait(bar, R - 1)
            ring = AllReduceRing(cp, scr, me)
            for i, slot in enumerate((0, 1, 0)):
                out_ref[...] = ring.unfold(ring.allreduce(slot, x_ref[...], i < 2))[0:4]
            ring.drain_sends()

        call = pl.pallas_call(
            body,
            out_shape=jax.ShapeDtypeStruct((4, h), F32),
            in_specs=[pl.BlockSpec(memory_space=pltpu.VMEM)],
            out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
            scratch_shapes=[reqs[n] for n in names],
            compiler_params=pltpu.CompilerParams(collective_id=0),
            interpret=pltpu.InterpretParams(),
        )
        step = jax.jit(
            jax.shard_map(
                lambda x: call(x[0])[None],
                mesh=Mesh(devs[:R], ("tp",)),
                in_specs=(P("tp"),),
                out_specs=P("tp"),
                check_vma=False,
            )
        )
        x = jax.random.normal(jax.random.PRNGKey(7), (R, ex.MB, h), F32)
        return np.asarray(step(x))

    ex8 = dataclasses.replace(ex, B=8)  # same MR, all rows valid: the unfolded payload
    assert hc_comm.hc_fold(ex8, h) == 1
    np.testing.assert_array_equal(run(ex), run(ex8))


@pytest.mark.parametrize("T", [1, 2])
def test_hc_moe_split_copy_operands_bit_identical(T: int):
    """Redundant expert copies (`e_slots` > E / R) read from their own operands
    (`split_copies`, VLLM_TPU_MK_EXPERT_COPIES) give the same residual as one
    `[EW, ...]` operand per layer."""
    full, ref = _run_hc_moe(T, e_slots=72)
    split, _ = _run_hc_moe(T, e_slots=72, split=True)
    np.testing.assert_array_equal(split, full)
    # Positive control: the placement picks copies (zeroed copy scales change the sum).
    zeroed, _ = _run_hc_moe(T, e_slots=72, split="zero_copies")
    assert not np.array_equal(zeroed, full)
    for r in range(full.shape[0]):
        np.testing.assert_allclose(full[r], ref, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("T,R,e_slots", [(1, 2, 72), (2, 2, 72), (2, 8, 30)])
def test_hc_moe_copy_rounds_matches_reference(T: int, R: int, e_slots: int):
    """`copy_rounds` places the redundant copies in vector code: the residual matches
    the reference, and the placement does stream copies (zeroed copy scales change
    it)."""
    tiles = _TILES.with_modules({"moe": {"copy_rounds": True}})
    kw = dict(e_slots=e_slots, tiles=tiles, R=R)
    out, ref = _run_hc_moe(T, split=True, **kw)
    for r in range(out.shape[0]):
        np.testing.assert_allclose(out[r], ref, atol=2e-2, rtol=2e-2)
    zeroed, _ = _run_hc_moe(T, split="zero_copies", **kw)
    assert not np.array_equal(zeroed, out)
