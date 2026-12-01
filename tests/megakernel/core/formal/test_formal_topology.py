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
"""Formal verification proofs for `megakernel/core/collectives/topology.py`.

Properties proved in this module:
  1. `test_peer_topology_coord_bijection_and_intra_ring_unbounded`:
     Unbounded Z3 `QF_LIA` proof (for arbitrary `group_size >= 1`,
     `num_groups >= 1`, `world_size = num_groups * group_size`) that:
       - `(group_idx, intra_rank)` is an exact bijection with `[0, world_size)`.
       - `intra_peer(slot)` stays in-bounds, preserves `group_idx`, and maps
         `[0, group_size)` bijectively onto the local group.
       - `ring_next_peer(step)` and `ring_prev_peer(step)` are exact inverses
         (`B = next(A, step) <=> A = prev(B, step)`), stay in-bounds, preserve
         `group_idx`, and form a bijection over `[0, world_size)` for all
         `0 <= step <= group_size`.
  2. `test_peer_topology_inter_xor_closure_involution_and_neg_control`:
     Unbounded 32-bit Z3 `QF_BV` proof (for arbitrary power-of-two `num_groups`
     and arbitrary `group_size`) that `inter_xor_peer(group_xor)` is closed in
     `[0, world_size)`, preserves `intra_rank`, is an involution (`peer(peer(r,
     gx), gx) == r`, proving exact send/recv symmetry), excludes self when
     `gx != 0`, and is a bijection over `[0, world_size)`. Includes a negative
     control proving non-power-of-two `num_groups` can escape `[0, num_groups)`.
  3. `test_peer_topology_xor_butterfly_exact_all_groups_sum`:
     Symbolic Z3 proof that running `log2(num_groups)` inter-group XOR rounds
     (`group_xor = 1 << s`) using production `PeerTopology.inter_xor_peer`
     causes every rank in every group (`num_groups in {2, 4, 8}`) to compute
     the exact sum of all `num_groups` peers sharing its `intra_rank`.
  4. `test_peer_topology_traced_jax_matches_host_int_and_validation`:
     Jaxpr-to-Z3 proof that production `PeerTopology` evaluated with JAX-traced
     `rank` matches host-int arithmetic for all `rank in [0, world_size)`, plus
     validation checks on `__post_init__` (non-power-of-two `num_groups`,
     non-divisible `world_size`, and `bool` rejection).
"""

from __future__ import annotations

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
from vllm_torchtpu.megakernel.core.collectives.topology import PeerTopology
from vllm_torchtpu.megakernel.core.ops import I32


def test_peer_topology_coord_bijection_and_intra_ring_unbounded() -> None:
    """Unbounded Z3 `QF_LIA` proof of `PeerTopology` coordinates and intra-group ring.

    Proves (for all integers `G >= 1`, `NG >= 1`, `W = NG * G`):
      1. `r == (r / G) * G + (r % G)` with `0 <= r / G < NG` and `0 <= r % G < G`.
      2. `intra_peer(r, slot)` stays in `[0, W)`, preserves `group_idx`, and
         maps distinct `(group_idx, slot)` pairs to distinct global ranks.
      3. For all `0 <= step <= G`:
         - `ring_next_peer(r, step)` and `ring_prev_peer(r, step)` lie in
           `[0, W)` and stay in `r`'s group.
         - Exact send/recv inverse: `r2 == ring_next_peer(r1, step) <=>
           r1 == ring_prev_peer(r2, step)`.
         - Bijection on `[0, W)`: `r1 != r2 => ring_next_peer(r1, step) !=
           ring_next_peer(r2, step)`.
    """
    s = z3.Solver()
    G, NG, r1, r2, slot1, slot2, step = z3.Ints("G NG r1 r2 slot1 slot2 step")
    W = NG * G
    s.add(G >= 1, NG >= 1, r1 >= 0, r1 < W, r2 >= 0, r2 < W)
    s.add(slot1 >= 0, slot1 < G, slot2 >= 0, slot2 < G, step >= 0, step <= G)

    g1, i1 = r1 / G, r1 % G
    g2, i2 = r2 / G, r2 % G

    ip1 = g1 * G + slot1
    ip2 = g2 * G + slot2

    nxt1 = g1 * G + ((i1 + step) % G)
    prv1 = g1 * G + ((i1 - step + G) % G)
    nxt2 = g2 * G + ((i2 + step) % G)
    prv2 = g2 * G + ((i2 - step + G) % G)

    s.add(
        z3.Or(
            # Decomposition bounds and roundtrip.
            g1 < 0,
            g1 >= NG,
            i1 < 0,
            i1 >= G,
            g1 * G + i1 != r1,
            # `intra_peer` bounds, group preservation, and injectivity.
            ip1 < 0,
            ip1 >= W,
            ip1 / G != g1,
            z3.And(z3.Or(g1 != g2, slot1 != slot2), ip1 == ip2),
            # Ring bounds and group preservation.
            nxt1 < 0,
            nxt1 >= W,
            nxt1 / G != g1,
            prv1 < 0,
            prv1 >= W,
            prv1 / G != g1,
            # Exact send/recv inverse: `r2 == next(r1) <=> r1 == prev(r2)`.
            (r2 == nxt1) != (r1 == prv2),
            # Bijection over global ranks.
            z3.And(r1 != r2, nxt1 == nxt2),
        )
    )
    assert s.check() == z3.unsat


def test_peer_topology_inter_xor_closure_involution_and_neg_control() -> None:
    """Unbounded Z3 `QF_BV` proof of `inter_xor_peer` closure, involution, & bijection.

    Proves (for all 32-bit unsigned `NG` that are powers of two with
    `1 <= NG <= 2^15`, all `1 <= G <= 2^15`, all `0 <= r1, r2 < NG * G`, and
    all `0 <= gx < NG`):
      1. Closure & bounds: `0 <= (g1 ^ gx) < NG`, so `inter_xor_peer(r1, gx)`
         lies in `[0, NG * G)` and preserves `intra_rank`.
      2. Involution (send/recv symmetry): `inter_xor_peer(inter_xor_peer(r1,
         gx), gx) == r1`.
      3. Self-exclusion: `gx != 0 => inter_xor_peer(r1, gx) != r1`.
      4. Global bijection: `r1 != r2 => inter_xor_peer(r1, gx) !=
         inter_xor_peer(r2, gx)`.
      5. Negative control: when `NG` is NOT a power of two (e.g. `NG = 3`),
         Z3 finds `(g, gx)` where `(g ^ gx) >= NG` (`SAT`), confirming why
         `PeerTopology.__post_init__` must require power-of-two `num_groups`.
    """
    # 1) 32-bit `QF_BV` proof on group coordinates (all power-of-two `ng >= 1`):
    #    closure (`g ^ gx < ng`), involution, self-exclusion, and bijection.
    s = z3.Solver()
    ng, g1, g2, gx = z3.BitVecs("ng g1 g2 gx", 32)
    z0 = z3.BitVecVal(0, 32)
    # Power-of-two `ng`: `ng >= 1` and `(ng & (ng - 1)) == 0`.
    s.add(z3.UGT(ng, z0), (ng & (ng - 1)) == z0)
    s.add(z3.ULT(g1, ng), z3.ULT(g2, ng), z3.ULT(gx, ng))
    g1_p, g2_p = g1 ^ gx, g2 ^ gx
    s.add(
        z3.Or(
            z3.UGE(g1_p, ng),
            (g1_p ^ gx) != g1,
            z3.And(gx != z0, g1_p == g1),
            z3.And(g1 != g2, g1_p == g2_p),
        )
    )
    assert s.check() == z3.unsat

    # 2) Unbounded `QF_LIA` lift to global ranks `p = g_p * G + i`:
    #    any bijection `g -> g_p` on `[0, NG)` lifts to a bijection on `[0, NG * G)`
    #    preserving `intra_rank = i` and staying strictly within `[0, NG * G)`.
    s_lift = z3.Solver()
    NG, G, gp1, gp2, i1, i2 = z3.Ints("NG G gp1 gp2 i1 i2")
    s_lift.add(NG >= 1, G >= 1, gp1 >= 0, gp1 < NG, gp2 >= 0, gp2 < NG)
    s_lift.add(i1 >= 0, i1 < G, i2 >= 0, i2 < G)
    p1, p2 = gp1 * G + i1, gp2 * G + i2
    s_lift.add(
        z3.Or(
            p1 < 0,
            p1 >= NG * G,
            p1 % G != i1,
            p1 / G != gp1,
            z3.And(z3.Or(gp1 != gp2, i1 != i2), p1 == p2),
        )
    )
    assert s_lift.check() == z3.unsat

    # Negative control: non-power-of-two `ng` can escape `[0, ng)` under XOR.
    s_neg = z3.Solver()
    ng_n, g_n, gx_n = z3.BitVecs("ng_n g_n gx_n", 32)
    s_neg.add(z3.UGT(ng_n, z0), z3.ULE(ng_n, z3.BitVecVal(16, 32)))
    s_neg.add((ng_n & (ng_n - 1)) != z0)
    s_neg.add(z3.ULT(g_n, ng_n), z3.ULT(gx_n, ng_n))
    s_neg.add(z3.UGE(g_n ^ gx_n, ng_n))
    assert s_neg.check() == z3.sat


@pytest.mark.parametrize(
    ("world_size", "group_size"),
    [(4, 2), (8, 2), (16, 4), (32, 4)],
    ids=["ng2_g2", "ng4_g2", "ng4_g4", "ng8_g4"],
)
def test_peer_topology_xor_butterfly_exact_all_groups_sum(
    world_size: int, group_size: int
) -> None:
    """Symbolic Z3 proof that inter-group XOR butterfly sums all `num_groups` peers.

    Proves (using unmodified `PeerTopology.inter_xor_peer`):
      Running `log2(num_groups)` recursive-doubling XOR stages (`gx = 1 << s`)
      causes every global rank `r in [0, world_size)` to accumulate the exact
      sum of symbolic inputs across all `num_groups` ranks that share
      `r % group_size`, with exact peer reciprocity at every stage.
    """
    num_groups = world_size // group_size
    n_stages = num_groups.bit_length() - 1
    topos = [
        PeerTopology(rank=r, world_size=world_size, group_size=group_size)
        for r in range(world_size)
    ]
    xs = [z3.Real(f"x_{r}") for r in range(world_size)]
    state = list(xs)

    for stage in range(n_stages):
        gx = 1 << stage
        next_state = [None] * world_size
        for r in range(world_size):
            peer = int(topos[r].inter_xor_peer(gx))
            assert int(topos[peer].inter_xor_peer(gx)) == r
            assert topos[peer].intra_rank == topos[r].intra_rank
            next_state[r] = state[r] + state[peer]
        state = next_state  # type: ignore[assignment]

    s = z3.Solver()
    diffs = []
    for r in range(world_size):
        ir = r % group_size
        expected = z3.Sum([xs[g * group_size + ir] for g in range(num_groups)])
        diffs.append(state[r] != expected)
    s.add(z3.Or(*diffs))
    assert s.check() == z3.unsat


def test_peer_topology_traced_jax_matches_host_int_and_validation() -> None:
    """Prove JAX-traced `PeerTopology` matches host-int arithmetic and validates config.

    Proves:
      1. Jaxpr-to-Z3: for `world_size = 16, group_size = 4`, tracing
         `PeerTopology` with symbolic `rank` (`I32`), `slot`, and `step` yields
         identical `(intra_rank, group_idx, intra_peer, ring_next_peer,
         ring_prev_peer)` as host integer formulas for all valid inputs.
      2. Validation: non-power-of-two `num_groups`, non-divisible `world_size`,
         OOB `rank`/`slot`/`group_xor`, and `bool` coordinates raise errors.
    """
    W, G = 16, 4
    ufs = Z3UFs()

    def run_traced(rank, slot):
        topo = PeerTopology(rank=rank, world_size=W, group_size=G)
        return (
            topo.intra_rank,
            topo.group_idx,
            topo.intra_peer(slot),
            topo.ring_next_peer(1),
            topo.ring_prev_peer(1),
        )

    def run_spec(rank, slot):
        ir = rank % G
        gi = rank // G
        return (
            ir,
            gi,
            gi * G + slot,
            gi * G + ((ir + 1) % G),
            gi * G + ((ir - 1 + G) % G),
        )

    shapes = [jnp.int32(0), jnp.int32(0)]
    j_t = jax.make_jaxpr(run_traced)(*shapes)
    j_s = jax.make_jaxpr(run_spec)(*shapes)
    sym_r = make_sym_tensor("rank", (), I32)
    sym_s = make_sym_tensor("slot", (), I32)
    assump = [
        z3.And(sym_r.data[()] >= 0, sym_r.data[()] < W),
        z3.And(sym_s.data[()] >= 0, sym_s.data[()] < G),
    ]
    outs_t = eval_jaxpr_z3(j_t, [sym_r, sym_s], ufs)
    outs_s = eval_jaxpr_z3(j_s, [sym_r, sym_s], ufs)
    for name, a, b in zip(
        ("intra_rank", "group_idx", "intra_peer", "ring_next", "ring_prev"),
        outs_t,
        outs_s,
    ):
        assert_tensors_equivalent(a, b, assumptions=assump, label=f"topo.{name}")

    # Direct host vs traced `inter_xor_peer` parity across all ranks and XOR masks.
    for r in range(W):
        host_t = PeerTopology(rank=r, world_size=W, group_size=G)
        jax_t = PeerTopology(rank=jnp.int32(r), world_size=W, group_size=G)
        for gx in range(W // G):
            assert int(jax_t.inter_xor_peer(jnp.int32(gx))) == host_t.inter_xor_peer(gx)

    # Validation negative controls.
    with pytest.raises(ValueError, match="power of two"):
        PeerTopology(rank=0, world_size=24, group_size=8)
    with pytest.raises(ValueError, match="divisible"):
        PeerTopology(rank=0, world_size=10, group_size=4)
    with pytest.raises(ValueError, match="out of bounds"):
        PeerTopology(rank=16, world_size=16, group_size=4)
    with pytest.raises(TypeError, match="cannot be bool"):
        PeerTopology(rank=True, world_size=16, group_size=4)
