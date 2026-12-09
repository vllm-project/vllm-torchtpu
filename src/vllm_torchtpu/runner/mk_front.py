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
"""The cut step's front piece through the fill kernel (mk_fill_kernel): the
torch side. `FrontOp.tables` lays what `mk_tables.fill_tables`, the table
check and `mk_program.fill` lay, from the step's attention metadata, with
the kernel for the tables and XLA for the page table's mask, the tiles'
pages (`mk_program.tile_pages`), the rotary rows and the S1b page table.
`run_step` takes it for an op whose bind built one (`op.front`); the op's
call then takes the step's operands from tables["front"] in place of its
fill."""

from __future__ import annotations

import hashlib
import json
from typing import Any

import torch

from vllm_torchtpu.runner import mk_fill_kernel as FK
from vllm_torchtpu.runner import mk_tables as MT

# The kernel's inputs, always passed (a check or stamp the form does not take
# reads a nought).
INPUTS = ("seq_c", "qsl_c", "ptab", "member", "rank", "local", "positions", "stamp")


def _jax_fn(form: FK.FrontForm):
    """The kernel as a JAX function of the eight inputs, its annotations
    laid as types (jax_op builds the op's schema from them)."""
    import jax

    call, names_in, names_out = FK.pallas_front(form)

    def fn(seq_c, qsl_c, ptab, member, rank, local, positions, stamp):
        given = dict(
            zip(INPUTS, (seq_c, qsl_c, ptab, member, rank, local, positions, stamp))
        )
        return tuple(call(*[given[n] for n in names_in]))

    fn.__annotations__ = {n: jax.Array for n in INPUTS}
    fn.__annotations__["return"] = tuple[jax.Array, ...]
    return fn, names_out


class FrontOp:
    """One bucket's front piece through the kernel, built at bind where
    `mk_fill_kernel.refusal` is None."""

    def __init__(
        self,
        spec: dict,
        lens: dict[str, int],
        geometry: MT.TableGeometry,
        rows: int,
        check: bool,
        stamp: bool,
    ) -> None:
        self.spec = spec
        self.geometry = geometry
        self.rows = int(rows)
        self.form = FK.front_form(spec, lens, geometry, rows, check, stamp)
        self.shapes = FK.outputs(self.form)
        self.names_out = sorted(self.shapes)
        self.op = None

    def digest(self) -> str:
        return hashlib.sha256(repr(self.form).encode()).hexdigest()[:16]

    def register(self) -> None:
        """Registers the kernel's op (before the step's graph is traced:
        dynamo does not trace a registration)."""
        from torch_tpu._internal import pallas

        from vllm_torchtpu.utils import get_shared_jax_op

        fn, names_out = _jax_fn(self.form)
        assert names_out == self.names_out
        shapes = [self.shapes[n] for n in names_out]

        def build(name: str):
            op = pallas.jax_op(name, fn)

            def fake(seq_c, *rest):
                return tuple(seq_c.new_empty(s, dtype=torch.int32) for s in shapes)

            op.register_fake(fake)
            return op

        self.op = get_shared_jax_op("mk_front", (self.digest(),), build)

    def inputs(
        self,
        seq_lens: torch.Tensor,
        qsl: torch.Tensor,
        block_tables: torch.Tensor,
        positions: torch.Tensor,
        member: torch.Tensor,
        rank: torch.Tensor,
        stamp: torch.Tensor | None,
    ) -> tuple[list[torch.Tensor], torch.Tensor]:
        """(the kernel's eight inputs, the page table)."""
        i32 = torch.int32
        g = self.geometry
        R = self.rows // g.rows_per_req
        S = seq_lens.shape[0]
        qlen = (qsl[1 : R + 1] - qsl[:R]).to(i32)
        seq = seq_lens[:R].to(i32)
        ptab = MT.page_table(seq, qlen > 0, block_tables, S, R, g, member)
        dev = seq_lens.device
        if self.form.check:
            local = torch.remainder(block_tables.to(i32), g.num_pages).reshape(S, -1)
            pos = positions[: self.rows].to(i32).reshape(1, self.rows)
        else:
            local = torch.zeros((S, 1), dtype=i32, device=dev)
            pos = torch.zeros((1, self.rows), dtype=i32, device=dev)
        st = (
            stamp.to(i32).reshape(1, 1)
            if stamp is not None
            else torch.zeros((1, 1), dtype=i32, device=dev)
        )
        xs = [
            seq_lens.to(i32).reshape(S, 1),
            qsl.to(i32).reshape(-1, 1),
            ptab,
            member.to(i32).reshape(1, 1),
            rank.to(i32).reshape(1, -1),
            local,
            pos,
            st,
        ]
        return xs, ptab

    def tables(
        self,
        seq_lens: torch.Tensor,
        qsl: torch.Tensor,
        block_tables: torch.Tensor,
        positions: torch.Tensor,
        member: torch.Tensor,
        rank: torch.Tensor,
        stamp: torch.Tensor | None,
    ) -> dict[str, Any]:
        """The step's tables for run_step and the op: "front" (the kernel's
        outputs by name and the page table), "row_req" and, with the check,
        "check" (the table check's counts, int32 [8])."""
        xs, ptab = self.inputs(
            seq_lens, qsl, block_tables, positions, member, rank, stamp
        )
        assert self.op is not None, "the front op registers at bind"
        outs = dict(zip(self.names_out, self.op(*xs)))
        return self.from_outputs(outs, ptab)

    def from_outputs(self, outs: dict[str, torch.Tensor], ptab: torch.Tensor) -> dict:
        tabs: dict[str, Any] = {
            "front": dict(outs, ptab=ptab),
            "row_req": outs["row_req"].reshape(-1),
        }
        if self.form.check:
            tabs["check"] = outs["check"].reshape(-1)
        return tabs

    def dyn(
        self,
        tables: dict[str, Any],
        cos_sin: torch.Tensor,
        pack: int,
        trig_rows: int | None,
    ) -> dict[str, torch.Tensor]:
        """The fill's step tables and operands (`mk_program.fill`'s outputs,
        word for word) from the kernel's outputs."""
        from vllm_torchtpu.runner import mk_program as MP

        o = tables["front"]
        spec = self.spec
        f = self.form
        i32 = torch.int32
        ptab = o["ptab"]
        dev = ptab.device
        out: dict[str, torch.Tensor] = {}
        derived = {"row_req", "check", "pos", "ptab"}
        lens = dict(f.lens)
        for name, v in o.items():
            if name in derived or "." in name:
                continue
            v = v.reshape(-1)
            if name in lens and v.shape[0] < lens[name]:
                v = torch.cat(
                    [v, torch.zeros(lens[name] - v.shape[0], dtype=i32, device=dev)]
                )
            out[name] = v
        # rotary trig of the step's rows and of each DSA kind's share
        rows = self.rows
        poss = [o["pos"].reshape(-1)] + [
            o[f"pos.{k}"].reshape(-1) for k in range(len(f.dsa))
        ]
        cs = MP.rotary_rows(cos_sin, torch.cat(poss).long(), pack).float()
        h = cs.shape[1] // 2
        cos, sin = cs[:, :h], cs[:, h:]
        one = torch.ones((cs.shape[0], 128 - 2 * h), dtype=torch.float32, device=dev)
        C_all = torch.cat([cos, cos, one], dim=1).to(torch.bfloat16)
        S_all = torch.cat([-sin, sin, torch.zeros_like(one)], dim=1).to(torch.bfloat16)
        C, S = C_all[:rows], S_all[:rows]
        Ck, Sk = C, S
        if trig_rows is not None and trig_rows > rows:
            z = torch.zeros((trig_rows - rows, 128), dtype=torch.bfloat16, device=dev)
            Ck, Sk = torch.cat([C, z]), torch.cat([S, z])
        for c in spec["trig"]:
            out[f"mla_{c}_trc"], out[f"mla_{c}_trs"] = Ck, Sk
        gpt = spec["grid_pt"]
        R = ptab.shape[0]
        if ptab.shape[1] < gpt:
            gptab = torch.cat(
                [ptab, torch.zeros((R, gpt - ptab.shape[1]), dtype=i32, device=dev)], 1
            )
        else:
            gptab = ptab[:, :gpt].clone()
        for c in spec["trig"]:
            out[f"mla_{c}_gptab"] = gptab
        first = rows
        for k, d in enumerate(f.dsa):
            pieces = d.kg // d.cpage
            rowq = o[f"tile_rowq.{k}"].reshape(-1)
            tk = o[f"tile_tk.{k}"].reshape(-1)
            live = o[f"tile_live.{k}"].reshape(-1) > 0
            col = (
                tk[:, None] * pieces
                + torch.arange(pieces, device=dev, dtype=i32)[None, :]
            )
            pg = MP.tile_pages(ptab, rowq, tk, pieces)
            pg = torch.where(live[:, None] & (col < d.ct_cap), pg, torch.zeros_like(pg))
            name = f"{d.prefix_i}_pgt"
            n = f.length(name)
            pg = pg.reshape(-1)
            out[name] = (
                torch.cat([pg, torch.zeros(n - pg.shape[0], dtype=i32, device=dev)])
                if pg.shape[0] < n
                else pg
            )
            inb = o[f"inb.{k}"].reshape(-1)[:, None] > 0
            n_sh = d.ireq * f.T
            Cp, Sp = C_all[first : first + n_sh], S_all[first : first + n_sh]
            first += n_sh
            out[f"{d.prefix_i}_trc"] = torch.where(inb, Cp, torch.zeros_like(Cp))
            out[f"{d.prefix_i}_trs"] = torch.where(inb, Sp, torch.zeros_like(Sp))
        for d in f.s1b:
            pt = torch.zeros((d.req_cap * d.pt_cap,), dtype=i32, device=dev)
            r_, c_ = min(d.req_cap, ptab.shape[0]), min(d.pt_cap, ptab.shape[1])
            pt.view(d.req_cap, d.pt_cap)[:r_, :c_] = ptab[:r_, :c_]
            out[d.pt] = pt
        return out


def core_on_cpu(op: FrontOp, xs: list[torch.Tensor]) -> dict[str, torch.Tensor]:
    """The kernel's outputs by `mk_fill_kernel.core` in plain JAX on the
    host (the tests' path: no TPU, no Mosaic)."""
    import jax.numpy as jnp
    import numpy as np

    given = {
        n: jnp.asarray(x.cpu().numpy().astype(np.int32)) for n, x in zip(INPUTS, xs)
    }
    got = FK.core(op.form, {n: given[n] for n in FK.input_names(op.form)})
    return {
        n: torch.from_numpy(np.asarray(got[n]).astype(np.int32)) for n in op.names_out
    }


def describe(op: FrontOp | None, why: str | None) -> str:
    return json.dumps(
        {
            "form": "kernel" if op is not None else "torch",
            "why": why,
            "outputs": len(op.names_out) if op is not None else 0,
        },
        sort_keys=True,
    )
