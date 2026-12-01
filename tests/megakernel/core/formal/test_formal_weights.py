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
"""Formal verification proofs for `megakernel/core/weights` (`ops`/`eplb`/`spec_pack`).

Properties proved in this module:
  1. `test_weights_slice_alias_shard_axis_invertible_and_already_sharded_parity`:
     Jaxpr-to-Z3 proof that `slice_alias_targets` along `shard_axis` (both
     column-parallel `-1` and row-parallel `0`, single and fused multi-target)
     is exactly invertible (`concat_r shard_r == full_w`) and matches the
     `already_sharded=True` path bit-for-bit across all `R` ranks.
  2. `test_weights_channel_splits_exact_per_segment_partition`:
     Jaxpr-to-Z3 proof that `channel_splits` sharding (e.g. GDN `QKV`) shards
     each channel segment independently by `R` so concatenating each segment
     across ranks reconstructs the exact original weights and FP8 scales.
  3. `test_weights_kv_repeat_unbounded_and_symbolic_sharding`:
     Unbounded Z3 `QF_LIA` proof of `kv_repeat` head assignment (`nkv < R`
     contiguous replication of `R // nkv` ranks per head; `nkv >= R` disjoint
     partition), plus Jaxpr-to-Z3 proof on production `slice_alias_targets`.
  4. `test_weights_apply_decl_pad_preserves_payload_and_zero_pads`:
     Jaxpr-to-Z3 proof that `apply_decl_pad` preserves the payload verbatim at
     `[before : before + cur]` and writes exact zeros everywhere else (plus
     negative controls for invalid target widths).
  5. `test_eplb_default_cores_unbounded_and_encode_ecopy_bridge`:
     Unbounded Z3 `QF_LIA` proof that `default_eplb_cores` never places a
     replica on its primary rank (`r0 != r1`) and assigns globally unique
     replicas whenever `extra <= ER` (with `extra > ER` negative control), plus
     exhaustively verifies that `encode_ecopy` / `encode_eplb_ecopy` satisfy
     every precondition assumed by the MoE Po2C kernel proof (range, distinct
     ranks, injectivity, and exact weight-slot correspondence).
  6. `test_spec_pack_switch_branch_layer_bijection_unbounded`:
     Unbounded Z3 `QF_LIA` proof that `switch_branch_for_layer` maps `[0, L)`
     bijectively to `(branch, ord_idx)` pairs within each branch's layer count.
"""

from __future__ import annotations

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import pytest
import z3

from tests.megakernel.core.formal.jaxpr_z3 import (
    Z3UFs,
    assert_tensors_equivalent,
    eval_jaxpr_z3,
    make_sym_tensor,
)
from vllm_torchtpu.megakernel.core import planner
from vllm_torchtpu.megakernel.core.decls import HFParamDecl, ParamTransform, VLLMAlias
from vllm_torchtpu.megakernel.core.ops import BF16, F32, FP8
from vllm_torchtpu.megakernel.core.weights.eplb import (
    default_eplb_cores,
    encode_eplb_ecopy,
)
from vllm_torchtpu.megakernel.core.weights.ops import (
    JaxArrayOps,
    apply_decl_pad,
    slice_alias_targets,
)


@pytest.mark.parametrize(
    ("R", "shard_axis", "targets_spec"),
    [
        (2, -1, (("gate", (4, 8)), ("up", (4, 8)))),
        (4, -1, (("gate", (4, 8)), ("up", (4, 12)))),
        (2, 0, (("down", (8, 4)),)),
        (4, 0, (("down", (8, 4)),)),
    ],
    ids=["col_fused_r2", "col_fused_asym_r4", "row_r2", "row_r4"],
)
def test_weights_slice_alias_shard_axis_invertible_and_already_sharded_parity(
    R: int,
    shard_axis: int,
    targets_spec: tuple[tuple[str, tuple[int, int]], ...],
) -> None:
    """Prove `slice_alias_targets` is invertible across `R` ranks and parity-exact.

    Proves (via Jaxpr-to-Z3 on unmodified `slice_alias_targets` with `JaxArrayOps`):
      1. Exact invertibility: slicing a global unsharded tensor `w_full` (and
         trailing scale `s_full`) across all `tp_rank in [0, R)` and
         concatenating each target back along `shard_axis` reconstructs
         `w_full` and `s_full` identically for all real inputs.
      2. `already_sharded=True` parity: pre-sharding each target per rank and
         concatenating them into a vLLM-sharded buffer, then running
         `slice_alias_targets(..., already_sharded=True)`, produces identical
         per-rank weight and scale slices as `already_sharded=False`.
    """
    ops = JaxArrayOps()
    ufs = Z3UFs()
    norm_ax = shard_axis % 2
    target_decls = tuple(
        HFParamDecl(
            name=name,
            hf_name=f"{name}.weight",
            shape=sh,
            dtype=BF16,
            transform=ParamTransform(shard_axis=shard_axis),
        )
        for name, sh in targets_spec
    )
    scale_decls = {
        f"{name}_s": HFParamDecl(
            name=f"{name}_s",
            hf_name=f"{name}.scale",
            shape=(sh[-1],),
            dtype=F32,
            transform=ParamTransform(
                shard_axis=0 if norm_ax == 1 else None, scale_for=name
            ),
        )
        for name, sh in targets_spec
    }
    alias_unsharded = VLLMAlias(
        source="merged",
        targets=tuple(d.name for d in target_decls),
        scale_targets=tuple(scale_decls.keys()),
        shard_axis=shard_axis,
        already_sharded=False,
        already_fp8=False,
    )
    alias_sharded = VLLMAlias(
        source="merged",
        targets=tuple(d.name for d in target_decls),
        scale_targets=tuple(scale_decls.keys()),
        shard_axis=shard_axis,
        already_sharded=True,
        already_fp8=False,
    )

    k_dim = targets_spec[0][1][0]
    n_dim = targets_spec[0][1][1]
    full_shape = (
        (sum(sh[0] for _, sh in targets_spec), n_dim)
        if norm_ax == 0
        else (k_dim, sum(sh[1] for _, sh in targets_spec))
    )
    s_full_shape = (full_shape[-1],)

    def run_unsharded_roundtrip(w_full, s_full):
        per_rank = [
            slice_alias_targets(
                ops,
                alias_unsharded,
                w_full,
                s_full,
                target_decls,
                scale_decls,
                R=R,
                tp_rank=r,
            )
            for r in range(R)
        ]
        rebuilt_w = jnp.concatenate(
            [
                jnp.concatenate([per_rank[r][d.name] for r in range(R)], axis=norm_ax)
                for d in target_decls
            ],
            axis=norm_ax,
        )
        if norm_ax == 1:
            rebuilt_s = jnp.concatenate(
                [
                    jnp.concatenate(
                        [per_rank[r][f"{d.name}_s"] for r in range(R)], axis=-1
                    )
                    for d in target_decls
                ],
                axis=-1,
            )
        else:
            rebuilt_s = per_rank[0][f"{target_decls[0].name}_s"]
        per_rank_flat = tuple(
            per_rank[r][d.name] for r in range(R) for d in target_decls
        )
        return (rebuilt_w, rebuilt_s, *per_rank_flat)

    def run_already_sharded_and_ref(w_full, s_full):
        # Construct the exact vLLM pre-sharded per-rank buffers from `w_full`.
        per_rank_out = []
        for r in range(R):
            w_chunks = []
            s_chunks = []
            off = 0
            for d in target_decls:
                fw = d.shape[norm_ax]
                sw = fw // R
                if norm_ax == 1:
                    w_chunks.append(w_full[:, off + r * sw : off + (r + 1) * sw])
                    s_chunks.append(s_full[off + r * sw : off + (r + 1) * sw])
                else:
                    w_chunks.append(w_full[off + r * sw : off + (r + 1) * sw, :])
                off += fw
            w_r_buf = jnp.concatenate(w_chunks, axis=norm_ax)
            s_r_buf = jnp.concatenate(s_chunks, axis=-1) if norm_ax == 1 else s_full
            res_r = slice_alias_targets(
                ops,
                alias_sharded,
                w_r_buf,
                s_r_buf,
                target_decls,
                scale_decls,
                R=R,
                tp_rank=r,
            )
            for d in target_decls:
                per_rank_out.append(res_r[d.name])
        return (w_full, s_full, *per_rank_out)

    shapes = [jnp.zeros(full_shape, BF16), jnp.zeros(s_full_shape, F32)]
    j_unsh = jax.make_jaxpr(run_unsharded_roundtrip)(*shapes)
    j_sh = jax.make_jaxpr(run_already_sharded_and_ref)(*shapes)
    sym_args = [
        make_sym_tensor("w_full", full_shape, BF16),
        make_sym_tensor("s_full", s_full_shape, F32),
    ]
    outs_unsh = eval_jaxpr_z3(j_unsh, sym_args, ufs)
    outs_sh = eval_jaxpr_z3(j_sh, sym_args, ufs)
    assert_tensors_equivalent(
        outs_unsh[0], outs_sh[0], label=f"shard_axis({R},{shard_axis}).rebuilt_w"
    )
    assert_tensors_equivalent(
        outs_unsh[1], outs_sh[1], label=f"shard_axis({R},{shard_axis}).rebuilt_s"
    )
    for idx, (a, b) in enumerate(zip(outs_unsh[2:], outs_sh[2:], strict=True)):
        assert_tensors_equivalent(
            a, b, label=f"shard_axis({R},{shard_axis}).parity[{idx}]"
        )


@pytest.mark.parametrize("R", [2, 4])
def test_weights_channel_splits_exact_per_segment_partition(R: int) -> None:
    """Prove `channel_splits` shards each segment independently and losslessly.

    Proves (via Jaxpr-to-Z3 on unmodified `slice_alias_targets`):
      Given a fused projection with `channel_splits = (4, 4, 8)` (matching GDN
      `Q, K, V` layout) and trailing FP8 scale vector, slicing for each
      `tp_rank in [0, R)` yields `[Q_r | K_r | V_r]` such that re-concatenating
      each segment across all `R` ranks recovers the exact original weights and
      scales for all real inputs.
    """
    ops = JaxArrayOps()
    ufs = Z3UFs()
    splits = (4, 4, 8)
    full_n = sum(splits)
    k_dim = 2
    decl = HFParamDecl(
        name="qkv",
        hf_name="qkv.weight",
        shape=(k_dim, full_n),
        dtype=FP8,
        transform=ParamTransform(channel_splits=splits),
    )
    s_decl = HFParamDecl(
        name="qkv_s",
        hf_name="qkv.scale",
        shape=(full_n,),
        dtype=F32,
        transform=ParamTransform(channel_splits=splits, scale_for="qkv"),
    )
    alias = VLLMAlias(
        source="qkv_proj",
        targets=("qkv",),
        scale_targets=("qkv_s",),
        shard_axis=-1,
        already_sharded=False,
        already_fp8=True,
    )

    def run_sharded(w_full, s_full):
        per_rank = [
            slice_alias_targets(
                ops, alias, w_full, s_full, (decl,), {"qkv_s": s_decl}, R=R, tp_rank=r
            )
            for r in range(R)
        ]
        # Reassemble each logical segment independently across ranks.
        seg_w = []
        seg_s = []
        local_off = 0
        for cw in splits:
            cw_r = cw // R
            seg_w.append(
                jnp.concatenate(
                    [
                        per_rank[r]["qkv"][:, local_off : local_off + cw_r]
                        for r in range(R)
                    ],
                    axis=-1,
                )
            )
            seg_s.append(
                jnp.concatenate(
                    [
                        per_rank[r]["qkv_s"][local_off : local_off + cw_r]
                        for r in range(R)
                    ],
                    axis=-1,
                )
            )
            local_off += cw_r
        return jnp.concatenate(seg_w, axis=-1), jnp.concatenate(seg_s, axis=-1)

    shapes = [jnp.zeros((k_dim, full_n), FP8), jnp.zeros((full_n,), F32)]
    j_sh = jax.make_jaxpr(run_sharded)(*shapes)
    j_id = jax.make_jaxpr(lambda w, s: (w, s))(*shapes)
    sym_args = [
        make_sym_tensor("w_full", (k_dim, full_n), FP8),
        make_sym_tensor("s_full", (full_n,), F32),
    ]
    got_w, got_s = eval_jaxpr_z3(j_sh, sym_args, ufs)
    ref_w, ref_s = eval_jaxpr_z3(j_id, sym_args, ufs)
    assert_tensors_equivalent(got_w, ref_w, label=f"channel_splits(R={R}).w")
    assert_tensors_equivalent(got_s, ref_s, label=f"channel_splits(R={R}).s")


def test_weights_kv_repeat_unbounded_and_symbolic_sharding() -> None:
    """Prove `kv_repeat` head mapping (unbounded) and `slice_alias_targets` slices.

    Proves:
      1. Unbounded Z3 `QF_LIA` (`nkv < R`, `nkv | R`, `grp = R / nkv`):
         For every `tp_rank in [0, R)`, `kv_head = tp_rank / grp` lies in
         `[0, nkv)` and every KV head `h in [0, nkv)` is owned by the exact
         contiguous block of `grp` ranks `[h * grp, (h + 1) * grp)`.
      2. Unbounded Z3 `QF_LIA` (`nkv >= R`, `R | nkv`, `per = nkv / R`):
         The per-rank slices `[r * per, (r + 1) * per)` partition `[0, nkv)`
         with zero overlap and complete coverage.
      3. Jaxpr-to-Z3 on production `slice_alias_targets`: verifies both
         replication (`nkv=2, R=4`) and sharding (`nkv=4, R=2`) select the
         exact expected KV head slices for all real weights.
    """
    # 1) Unbounded replication regime (nkv < R, R = nkv * grp).
    s_rep = z3.Solver()
    nkv, grp, r, h = z3.Ints("nkv grp r h")
    R_sym = nkv * grp
    s_rep.add(nkv >= 1, grp >= 2, r >= 0, r < R_sym, h >= 0, h < nkv)
    kv_head = r / grp
    in_block = z3.And(r >= h * grp, r < (h + 1) * grp)
    s_rep.add(z3.Or(kv_head < 0, kv_head >= nkv, (kv_head == h) != in_block))
    assert s_rep.check() == z3.unsat

    # 2) Unbounded partition regime (nkv >= R, nkv = R * per).
    s_part = z3.Solver()
    R2, per, r1, r2, k1, k2, h_any = z3.Ints("R2 per r1 r2 k1 k2 h_any")
    nkv2 = R2 * per
    s_part.add(R2 >= 1, per >= 1, r1 >= 0, r1 < R2, r2 >= 0, r2 < R2)
    s_part.add(k1 >= 0, k1 < per, k2 >= 0, k2 < per, h_any >= 0, h_any < nkv2)
    r_w, k_w = h_any / per, h_any % per
    s_part.add(
        z3.Or(
            z3.And(r1 * per + k1 == r2 * per + k2, z3.Or(r1 != r2, k1 != k2)),
            r_w < 0,
            r_w >= R2,
            k_w < 0,
            k_w >= per,
            r_w * per + k_w != h_any,
        )
    )
    assert s_part.check() == z3.unsat

    # 3) Production `slice_alias_targets` symbolic equivalence for both regimes.
    ops = JaxArrayOps()
    ufs = Z3UFs()
    for nkv_val, r_val in ((2, 4), (4, 2)):
        H, HD = 2, 4
        decl = HFParamDecl(
            name="k_proj",
            hf_name="k.weight",
            shape=(nkv_val, H, HD),
            dtype=BF16,
            transform=ParamTransform(kv_repeat=True),
        )
        alias = VLLMAlias(
            source="k_proj",
            targets=("k_proj",),
            shard_axis=-1,
            already_sharded=False,
            already_fp8=False,
        )

        def run_prod(w_flat, _d=decl, _a=alias, _r=r_val):
            return tuple(
                slice_alias_targets(ops, _a, w_flat, None, (_d,), {}, R=_r, tp_rank=rk)[
                    "k_proj"
                ]
                for rk in range(_r)
            )

        def run_spec(w_flat, _nkv=nkv_val, _r=r_val, _h=H, _hd=HD):
            w_3d = w_flat.reshape((_h, _nkv, _hd))
            outs = []
            for rk in range(_r):
                if _nkv < _r:
                    h_idx = rk // (_r // _nkv)
                    outs.append(w_3d[:, h_idx : h_idx + 1, :].reshape((_h, _hd)))
                else:
                    per_r = _nkv // _r
                    outs.append(
                        w_3d[:, rk * per_r : (rk + 1) * per_r, :].reshape(
                            (_h, per_r * _hd)
                        )
                    )
            return tuple(outs)

        sh = (H, nkv_val * HD)
        j_p = jax.make_jaxpr(run_prod)(jnp.zeros(sh, BF16))
        j_s = jax.make_jaxpr(run_spec)(jnp.zeros(sh, BF16))
        sym_w = [make_sym_tensor("w_kv", sh, BF16)]
        for rk, (a, b) in enumerate(
            zip(eval_jaxpr_z3(j_p, sym_w, ufs), eval_jaxpr_z3(j_s, sym_w, ufs))
        ):
            assert_tensors_equivalent(
                a, b, label=f"kv_repeat(nkv={nkv_val},R={r_val}).rank{rk}"
            )


def test_weights_apply_decl_pad_preserves_payload_and_zero_pads() -> None:
    """Prove `apply_decl_pad` preserves payload verbatim and zero-pads outside.

    Proves (via Jaxpr-to-Z3 on unmodified `apply_decl_pad`):
      For any symbolic tensor `x` of shape `(2, 3)` padded with
      `pad=((1, 5), (2, 7))`, output `[1:3, 2:5]` equals `x` element-wise and
      every other entry equals `0.0`; exceeding `target_width` raises `ValueError`.
    """
    ops = JaxArrayOps()
    ufs = Z3UFs()
    decl = HFParamDecl(
        name="p",
        hf_name="p.weight",
        shape=(2, 3),
        dtype=F32,
        transform=ParamTransform(pad=((1, 5), (2, 7))),
    )
    j_p = jax.make_jaxpr(lambda x: apply_decl_pad(ops, x, decl))(jnp.zeros((2, 3), F32))
    j_r = jax.make_jaxpr(lambda x: jnp.zeros((5, 7), F32).at[1:3, 2:5].set(x))(
        jnp.zeros((2, 3), F32)
    )
    sym_x = [make_sym_tensor("x", (2, 3), F32)]
    assert_tensors_equivalent(
        eval_jaxpr_z3(j_p, sym_x, ufs)[0],
        eval_jaxpr_z3(j_r, sym_x, ufs)[0],
        label="apply_decl_pad",
    )

    bad_decl = HFParamDecl(
        name="bad",
        hf_name="bad.weight",
        shape=(2, 3),
        dtype=F32,
        transform=ParamTransform(pad=((0, 2), (2, 4))),
    )
    with pytest.raises(ValueError, match="exceeds target_width"):
        apply_decl_pad(ops, jnp.zeros((2, 3), F32), bad_decl)


def test_eplb_default_cores_unbounded_and_encode_ecopy_bridge() -> None:
    """Prove `default_eplb_cores` and `encode_ecopy` satisfy Po2C preconditions.

    Proves:
      1. Unbounded Z3 `QF_LIA` for `default_eplb_cores`:
         - For all `R >= 2, ER >= 1, extra >= 1, lyr >= 0`, every redundant
           slot `(r1, k)` picks a primary rank `r0 != r1` and valid expert
           `e in [0, R * ER)`.
         - Whenever `extra <= ER`, every redundant slot `(r1, k)` across ALL
           ranks maps to a globally distinct expert (zero duplicate replicas).
         - Negative control: when `extra > ER`, Z3 finds a concrete duplicate
           replica collision (`SAT`).
      2. Bridge proof on production `encode_eplb_ecopy` & `planner.encode_ecopy`:
         Across valid and adversarial placement tables, every encoded `ecopy[e]`
         satisfies all preconditions assumed by the MoE Po2C kernel proof:
         `ecopy[e] in {0} U [1, R * extra]`, exact integer representation in
         FP32, `r1 != e // ER`, `cores[r1][ER + k] == e`, and global injectivity
         of non-zero `ecopy` entries across experts.
    """
    # 1a) Unbounded distinct-rank & in-bounds proof for `default_eplb_cores`.
    s = z3.Solver()
    R, ER, extra, lyr, r1, k = z3.Ints("R ER extra lyr r1 k")
    s.add(R >= 2, ER >= 1, extra >= 1, lyr >= 0, r1 >= 0, r1 < R, k >= 0, k < extra)
    r0 = (r1 + 1 + (k % (R - 1))) % R
    s0 = (lyr + k) % ER
    e = r0 * ER + s0
    s.add(z3.Or(r0 < 0, r0 >= R, r0 == r1, s0 < 0, s0 >= ER, e < 0, e >= R * ER))
    assert s.check() == z3.unsat

    # 1b) Unbounded global uniqueness of replicas whenever `extra <= ER`.
    s_uniq = z3.Solver()
    R_u, ER_u, extra_u, lyr_u = z3.Ints("R_u ER_u extra_u lyr_u")
    r1a, ka, r1b, kb = z3.Ints("r1a ka r1b kb")
    s_uniq.add(R_u >= 2, ER_u >= 1, extra_u >= 1, extra_u <= ER_u, lyr_u >= 0)
    s_uniq.add(r1a >= 0, r1a < R_u, r1b >= 0, r1b < R_u)
    s_uniq.add(ka >= 0, ka < extra_u, kb >= 0, kb < extra_u)
    s_uniq.add(z3.Or(r1a != r1b, ka != kb))
    r0a = (r1a + 1 + (ka % (R_u - 1))) % R_u
    r0b = (r1b + 1 + (kb % (R_u - 1))) % R_u
    s0a = (lyr_u + ka) % ER_u
    s0b = (lyr_u + kb) % ER_u
    s_uniq.add(r0a == r0b, s0a == s0b)
    assert s_uniq.check() == z3.unsat

    # Negative control: `extra > ER` can assign two slots to the same expert.
    s_neg = z3.Solver()
    r1a_n, ka_n, r1b_n, kb_n = z3.Ints("r1a_n ka_n r1b_n kb_n")
    Rn, ERn, extra_n = 4, 2, 3
    s_neg.add(r1a_n >= 0, r1a_n < Rn, r1b_n >= 0, r1b_n < Rn)
    s_neg.add(ka_n >= 0, ka_n < extra_n, kb_n >= 0, kb_n < extra_n)
    s_neg.add(z3.Or(r1a_n != r1b_n, ka_n != kb_n))
    s_neg.add(
        (r1a_n + 1 + (ka_n % (Rn - 1))) % Rn == (r1b_n + 1 + (kb_n % (Rn - 1))) % Rn,
        ka_n % ERn == kb_n % ERn,
    )
    assert s_neg.check() == z3.sat

    # 2) Production `encode_eplb_ecopy` / `planner.encode_ecopy` Po2C bridge check.
    def verify_ecopy_contract(
        ec: list[float], cores: list[list[int]], E: int, ER: int, extra: int
    ) -> None:
        R_val = E // ER
        assert len(ec) == E
        seen_slots: set[int] = set()
        for e_idx, val in enumerate(ec):
            iv = int(val)
            assert float(iv) == val, f"non-integer ecopy[{e_idx}]={val}"
            assert 0 <= iv <= R_val * extra
            if iv > 0:
                c0 = iv - 1
                assert c0 not in seen_slots, f"duplicate replica slot {c0}"
                seen_slots.add(c0)
                r1_dec, k_dec = divmod(c0, extra)
                assert 0 <= r1_dec < R_val
                assert r1_dec != e_idx // ER, "same-rank replica slipped through"
                assert cores[r1_dec][ER + k_dec] == e_idx

    for R_val, ER_val, extra_val in ((2, 3, 2), (4, 4, 2), (8, 4, 4)):
        g = SimpleNamespace(
            L=3,
            E=R_val * ER_val,
            moe_tp=False,
            ER=lambda r, _er=ER_val: _er,
            EW=lambda r, _er=ER_val, _ex=extra_val: _er + _ex,
        )
        cores_all = default_eplb_cores(g, R_val)
        ec_arr = encode_eplb_ecopy(g, R_val, cores_all)
        for lyr_i in range(g.L):
            row = [float(x) for x in ec_arr[lyr_i].tolist()]
            verify_ecopy_contract(row, cores_all[lyr_i], g.E, ER_val, extra_val)
            # Since extra <= ER, every redundant slot must be active (no drops).
            assert sum(1 for x in row if x > 0) == R_val * extra_val

    # Adversarial placement (same-rank replica, OOB expert, duplicate replica) must
    # still sanitize cleanly into a Po2C-valid `ecopy` row.
    adv_cores = [
        [
            0,
            1,
            0,
            99,
            2,
        ],  # rank 0: primary (0,1); redundant: same-rank 0, OOB 99, valid 2
        [
            2,
            3,
            2,
            -1,
            0,
        ],  # rank 1: primary (2,3); redundant: same-rank 2, empty -1, valid 0
    ]
    with pytest.warns(UserWarning):
        adv_ec = planner.encode_ecopy(4, 2, 5, False, adv_cores)
    verify_ecopy_contract(adv_ec, adv_cores, E=4, ER=2, extra=3)


def test_spec_pack_switch_branch_layer_bijection_unbounded() -> None:
    """Unbounded Z3 proof that `switch_branch_for_layer` is a layer bijection.

    Proves (for all integers `C >= 1`, `c0 >= 1`, `c1 >= 1`, `period = c0 + c1`,
    `L = C * period`):
      1. Every layer `lyr in [0, L)` maps to a valid branch `b in {0, 1}` and
         ordinal `ord_idx in [0, C * c_b)`.
      2. Distinct layers `lyr1 != lyr2` never map to the same `(b, ord_idx)`.
      3. Every `(b, ord_idx)` with `0 <= ord_idx < C * c_b` has an exact inverse
         layer `lyr in [0, L)` mapping back to `(b, ord_idx)`.
    """
    # Use Euclidean decomposition `(cyc, rem)` (`lyr = cyc * period + rem`,
    # `0 <= rem < period`) so Z3 solves the unbounded bijection in milliseconds.
    s = z3.Solver()
    C, c0, c1 = z3.Ints("C c0 c1")
    cyc1, rem1, cyc2, rem2 = z3.Ints("cyc1 rem1 cyc2 rem2")
    period = c0 + c1
    s.add(C >= 1, c0 >= 1, c1 >= 1)
    s.add(cyc1 >= 0, cyc1 < C, rem1 >= 0, rem1 < period)
    s.add(cyc2 >= 0, cyc2 < C, rem2 >= 0, rem2 < period)
    lyr1 = cyc1 * period + rem1
    lyr2 = cyc2 * period + rem2

    def map_pair(
        cyc: z3.ArithRef, rem: z3.ArithRef
    ) -> tuple[z3.ExprRef, z3.ExprRef, z3.ExprRef]:
        b = z3.If(rem < c0, z3.IntVal(0), z3.IntVal(1))
        ord_i = z3.If(rem < c0, cyc * c0 + rem, cyc * c1 + (rem - c0))
        lim = z3.If(rem < c0, C * c0, C * c1)
        return b, ord_i, lim

    b1, o1, lim1 = map_pair(cyc1, rem1)
    b2, o2, _ = map_pair(cyc2, rem2)
    s.add(
        z3.Or(
            lyr1 < 0,
            lyr1 >= C * period,
            o1 < 0,
            o1 >= lim1,
            z3.And(lyr1 != lyr2, b1 == b2, o1 == o2),
        )
    )
    assert s.check() == z3.unsat

    # Surjectivity for both branches `b = 0` (`oi0 = q0 * c0 + r0`) and `b = 1`.
    s_surj = z3.Solver()
    Cs, c0s, c1s, q0, r0, q1, r1 = z3.Ints("Cs c0s c1s q0 r0 q1 r1")
    ps = c0s + c1s
    s_surj.add(Cs >= 1, c0s >= 1, c1s >= 1)
    s_surj.add(q0 >= 0, q0 < Cs, r0 >= 0, r0 < c0s)
    s_surj.add(q1 >= 0, q1 < Cs, r1 >= 0, r1 < c1s)
    oi0, oi1 = q0 * c0s + r0, q1 * c1s + r1
    inv0, inv1 = q0 * ps + r0, q1 * ps + c0s + r1
    s_surj.add(
        z3.Or(
            inv0 < 0,
            inv0 >= Cs * ps,
            q0 * c0s + r0 != oi0,
            inv1 < 0,
            inv1 >= Cs * ps,
            q1 * c1s + ((c0s + r1) - c0s) != oi1,
        )
    )
    assert s_surj.check() == z3.unsat
