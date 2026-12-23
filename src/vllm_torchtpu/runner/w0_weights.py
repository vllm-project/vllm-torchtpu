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
"""q38 W0: the engine's tensors by checkpoint name, for the program's weight
packer (Compare's ``step_weights.Packer``: ``get(name, rank)``).

``EngineTensors.get(name, rank)`` returns the tensor the checkpoint names
``name`` (``model.layers.<l>.<module>.<param>``) as TP rank ``rank`` holds
it, float32 on the host, in the checkpoint's orientation:

- a parameter of that name is read as it is;
- a member of a fused parameter is its rows of the rank's shard
  (``in_proj_qkvz`` -> ``in_proj_qkv`` (shards q, k, v) and ``in_proj_z``,
  ``in_proj_ba`` -> ``in_proj_b`` and ``in_proj_a``, ``gate_up_proj`` ->
  ``gate_proj`` and ``up_proj``), by the module's output partition sizes;
- a dense weight the engine flipped to [n_in, n_out] after load is read back
  as [n_out, n_in];
- an FP8 dense weight is dequantized by its scale over the module's
  ``weight_block_size`` (checkpoint terms).

Another rank's tensor is all-gathered over the TP group's CPU group the first
time any rank asks for that name; every rank runs the packer through the same
names in the same order, so the gathers line up.

``check_members`` is the engine side of the QSA fold's member order: the DCP
group's q rows gathered rank by rank, in member order, against the engine's
own ``q_proj_group_weight`` (the group's rows its loader took from the
checkpoint), bitwise. ``check_raw_columns`` checks where the packed
in-projection, read back to its raw columns, holds each source (Compare's
``qsa_win_columns``: the rank's queries, gates, k, v and index columns, then
each other member's gates at the column the fold reads them from) against
the engine's own rows; ``untile`` reads N-blocks in column order,
``raw_columns`` N-blocks laid as column runs in another order.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

# Fused engine parameters: checkpoint member suffix -> (fused module suffix,
# its output shards in the member).
FUSED = {
    "linear_attn.in_proj_qkv.weight": ("linear_attn.in_proj_qkvz", (0, 1, 2)),
    "linear_attn.in_proj_z.weight": ("linear_attn.in_proj_qkvz", (3,)),
    "linear_attn.in_proj_b.weight": ("linear_attn.in_proj_ba", (0,)),
    "linear_attn.in_proj_a.weight": ("linear_attn.in_proj_ba", (1,)),
    "shared_expert.gate_proj.weight": ("shared_expert.gate_up_proj", (0,)),
    "shared_expert.up_proj.weight": ("shared_expert.gate_up_proj", (1,)),
}
_FP8 = (torch.float8_e4m3fn, torch.float8_e5m2)


class W0WeightError(RuntimeError):
    pass


def dequant(w: torch.Tensor, scale: torch.Tensor, block) -> torch.Tensor:
    """``w`` [n_out, n_in] (float32) times its scale expanded over blocks of
    ``block`` = (rows, cols); the scale laid [n_out / rows, n_in / cols]
    (rounded up), or transposed, or flat."""
    o, i = w.shape
    bo, bi = (int(b) for b in block)
    so, si = -(-o // bo), -(-i // bi)
    s = scale.detach().to("cpu", torch.float32)
    if s.numel() != so * si:
        raise W0WeightError(
            f"scale {tuple(s.shape)} does not cover [{o}, {i}] in blocks of {block}"
        )
    if s.ndim == 2 and tuple(s.shape) == (si, so) and so != si:
        s = s.T
    s = s.reshape(so, si)
    full = s.repeat_interleave(bo, 0)[:o].repeat_interleave(bi, 1)[:, :i]
    return w * full


def dense_weight(module: Any) -> torch.Tensor:
    """A linear module's weight as float32 [n_out, n_in] on the host:
    flipped back where the engine flipped it, dequantized where it is FP8."""
    from vllm_torchtpu.layers.adapter.linear_common import WEIGHT_FLIPPED_ATTR

    w = module.weight.detach().to("cpu")
    flipped = bool(getattr(module, WEIGHT_FLIPPED_ATTR, False))
    fp8 = w.dtype in _FP8
    w = w.to(torch.float32)
    if flipped:
        w = w.T
    if fp8:
        scale = getattr(module, "weight_scale", None)
        if scale is None:
            scale = getattr(module, "weight_scale_inv", None)
        block = getattr(module, "weight_block_size", None)
        if scale is None or block is None:
            raise W0WeightError(
                f"{getattr(module, 'prefix', module)}: FP8 weight without a scale "
                "or weight_block_size"
            )
        w = dequant(w, scale, block)
    return w.contiguous()


class EngineTensors:
    """``get(name, rank)`` over the engine's model (module docstring);
    ``tp`` the TP group (``rank_in_group``, ``world_size``, ``cpu_group``),
    None for one rank."""

    def __init__(self, model: Any, tp: Any = None, gather: Any = None) -> None:
        self.model = model
        self.params = dict(model.named_parameters())
        self.modules = dict(model.named_modules())
        self.rank = int(tp.rank_in_group) if tp is not None else 0
        self.world = int(tp.world_size) if tp is not None else 1
        self._group = tp.cpu_group if tp is not None else None
        self._gather_fn = gather or self._all_gather
        self.gathered: dict[str, list[np.ndarray]] = {}
        self.counts = {"local": 0, "fused": 0, "flipped": 0, "dequant": 0}

    def get(self, name: str, rank: int) -> np.ndarray:
        rank = int(rank)
        if rank == self.rank:
            return self.local(name)
        if not 0 <= rank < self.world:
            raise W0WeightError(
                f"{name}: rank {rank} outside the TP group of {self.world}"
            )
        if name not in self.gathered:
            self.gathered[name] = self._gather_fn(self.local(name))
        return self.gathered[name][rank]

    def local(self, name: str) -> np.ndarray:
        """This rank's tensor of checkpoint name ``name``."""
        self.counts["local"] += 1
        for suffix, (fused, shards) in FUSED.items():
            if name.endswith("." + suffix):
                head = name[: -len(suffix)]
                module = self.modules.get(head + fused)
                if module is None:
                    raise W0WeightError(f"{name}: no fused module {head + fused}")
                self.counts["fused"] += 1
                return self._rows(module, shards, name)
        module_name, _, leaf = name.rpartition(".")
        module = self.modules.get(module_name)
        if leaf == "weight" and module is not None and _is_linear(module):
            return self._dense(module).numpy()
        t = self.params.get(name)
        if t is None:
            raise W0WeightError(f"{name}: no engine parameter of that name")
        return t.detach().to("cpu", torch.float32).numpy()

    def _dense(self, module: Any) -> torch.Tensor:
        from vllm_torchtpu.layers.adapter.linear_common import WEIGHT_FLIPPED_ATTR

        self.counts["flipped"] += bool(getattr(module, WEIGHT_FLIPPED_ATTR, False))
        self.counts["dequant"] += module.weight.dtype in _FP8
        return dense_weight(module)

    def _rows(self, module: Any, shards, name: str) -> np.ndarray:
        sizes = [int(s) for s in module.output_partition_sizes]
        w = self._dense(module)
        if sum(sizes) != w.shape[0]:
            raise W0WeightError(
                f"{name}: output partition sizes {sizes} against {w.shape[0]} rows"
            )
        starts = np.cumsum([0, *sizes])
        return torch.cat([w[starts[s] : starts[s + 1]] for s in shards]).numpy()

    def _all_gather(self, a: np.ndarray) -> list[np.ndarray]:
        import torch.distributed as dist

        t = torch.from_numpy(np.ascontiguousarray(a, np.float32))
        out = [torch.empty_like(t) for _ in range(self.world)]
        dist.all_gather(out, t, group=self._group)
        return [o.numpy() for o in out]

    def members(self, dcp: int) -> tuple[int, list[int]]:
        """(this rank's place in its DCP group, the group's ranks in member
        order): ranks ``g * dcp .. g * dcp + dcp - 1`` of group ``g``."""
        g, p = divmod(self.rank, dcp)
        return p, [g * dcp + s for s in range(dcp)]

    def info(self) -> dict[str, Any]:
        return {
            **self.counts,
            "gathered_names": len(self.gathered),
            "gathered_mib": round(
                sum(sum(a.nbytes for a in v) for v in self.gathered.values()) / 2**20, 1
            ),
        }


def _is_linear(module: Any) -> bool:
    if not (hasattr(module, "quant_method") and hasattr(module, "weight")):
        return False
    return isinstance(module.weight, torch.Tensor) and module.weight.ndim == 2


def check_members(tensors: EngineTensors, attention: dict[int, Any], dcp: int) -> int:
    """The QSA fold's member order on the engine's side: for each layer whose
    attention holds ``q_proj_group_weight`` (the DCP group's q rows in member
    order, from the checkpoint), those rows against the group's ranks' q
    rows gathered in member order (``get``), bitwise. Returns the layers
    checked; raises on a mismatch."""
    _, group = tensors.members(dcp)
    checked = 0
    for li, attn in sorted(attention.items()):
        own = getattr(attn, "q_proj_group_weight", None)
        if own is None:
            continue
        name = f"model.layers.{li}.self_attn.q_proj.weight"
        got = np.concatenate([tensors.get(name, r) for r in group], axis=0)
        want = own.detach().to("cpu", torch.float32).numpy()
        if got.shape != want.shape or not np.array_equal(got, want):
            raise W0WeightError(
                f"layer {li}: the DCP group {group}'s q rows gathered in member "
                "order differ from the engine's q_proj_group_weight"
            )
        checked += 1
    return checked


def untile(t: np.ndarray, k: int) -> np.ndarray:
    """A dense operand's slabs ``[T, tk, tn]`` (N-block outer, K-block inner,
    Compare's ``rowstream.tile_operand``) back to the raw ``[K, N]``."""
    tiles, tk, tn = t.shape
    kb = k // tk
    nb = tiles // kb
    return t.reshape(nb, kb, tk, tn).transpose(1, 2, 0, 3).reshape(kb * tk, nb * tn)


def win_sources(
    tensors: EngineTensors, attn: Any, layer: int, group: list[int], heads: int, hd: int
):
    """``source -> rows [width, H]`` of a QSA layer's in-projection columns
    from the engine's own tensors, for Compare's ``qsa_win_columns``
    sources: the rank's q_proj queries and gates, k_proj, v_proj,
    index_qk_proj, and member ``s``'s gates from the engine's
    ``q_proj_group_weight`` (the group's rows in member order), else from
    member ``s``'s rank."""
    base = f"model.layers.{layer}.self_attn."
    hw = heads * hd
    group_rows = getattr(attn, "q_proj_group_weight", None)

    def heads_part(q: np.ndarray, part: int) -> np.ndarray:
        return q.reshape(heads, 2, hd, -1)[:, part].reshape(hw, -1)

    def rows(source) -> np.ndarray:
        tensor, who, part = source
        if who == "own":
            w = tensors.local(base + tensor + ".weight")
            if tensor == "q_proj":
                return heads_part(w, 0 if part == "query" else 1)
            return w
        s = int(who)
        if group_rows is not None:
            g = group_rows.detach().to("cpu", torch.float32).numpy()
            span = 2 * hw
            return heads_part(g[s * span : (s + 1) * span], 1)
        return heads_part(tensors.get(base + "q_proj.weight", group[s]), 1)

    return rows


def raw_columns(t: np.ndarray, k: int, runs) -> np.ndarray:
    """A dense operand's slabs ``[T, tk, tn]`` laid as column runs back to
    the raw ``[K, N]``: N-block ``g`` (``T / len(runs)`` K-slabs, K-block
    inner) holds raw columns ``[runs[g][0], runs[g][0] + runs[g][1])`` in its
    first ``runs[g][1]`` columns (Compare's ``DenseC.col_slabs``,
    ``DenseC.slab_columns``: the runs in the operand's order)."""
    t = np.asarray(t)
    tiles, tk, tn = t.shape
    runs = [(int(c), int(w)) for c, w in runs]
    kb, rest = divmod(tiles, len(runs))
    if rest or kb * tk < k or not all(0 < w <= tn for _, w in runs):
        raise W0WeightError(
            f"an operand of {tuple(t.shape)} does not hold the column runs "
            f"{runs} at K {k}"
        )
    out = np.zeros((k, max(c + w for c, w in runs)), t.dtype)
    for g, (c, w) in enumerate(runs):
        out[:, c : c + w] = t[g * kb : (g + 1) * kb].reshape(kb * tk, tn)[:k, :w]
    return out


def check_win_columns(win: np.ndarray, blocks, rows_of, hidden: int, layer: int) -> int:
    """``check_raw_columns`` over a packed in-projection whose N-blocks are
    in column order (``win`` slabs, ``untile``)."""
    return check_raw_columns(untile(np.asarray(win), hidden), blocks, rows_of, layer)


def check_raw_columns(raw: np.ndarray, blocks, rows_of, layer: int) -> int:
    """One QSA layer's in-projection as raw columns ``[hidden, N]`` (bf16)
    against the engine's rows of each column block (Compare's
    ``qsa_win_columns``: (block, first column, width, source)), bitwise as
    bf16; the gate blocks are where the fold reads each DCP member's gates.
    Returns the blocks checked; raises on a mismatch."""
    import ml_dtypes

    raw = np.asarray(raw).astype(np.float32)
    for name, col, width, source in blocks:
        want = rows_of(source)
        want = want[:width].T.astype(ml_dtypes.bfloat16).astype(np.float32)
        got = raw[:, col : col + width]
        if got.shape != want.shape or not np.array_equal(got, want):
            raise W0WeightError(
                f"layer {layer}: win columns [{col}, {col + width}) ({name}, from "
                f"{source}) differ from the engine's rows"
            )
    return len(blocks)
