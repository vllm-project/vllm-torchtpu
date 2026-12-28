# SPDX-License-Identifier: Apache-2.0
"""Worker of `test_mkb_dcp4_stage.py`'s lanes cases on 8 host devices (two
DCP groups of 4, one per lane, on a 1-D mesh): `mkb.dcp4_stage.attend_merged`
with ``lanes=2`` (each rank's lists of every lane's heads exchanged over both
lanes in the call) against ``lanes=1`` on each lane's merged lists, bit for
bit. Each DCP rank's lists of a lane are split in two disjoint halves (even /
odd picks), one scored by that lane's rank and one by the other lane's, as
the split index scoring parts them.

    mkb_dcp4_lanes_spmd.py <ctx,ctx,...> <padding rows> [mode,mode,...]

modes: ``control`` (a lanes call whose other-lane halves are dropped must
differ: the exchange carries them), ``route`` (`msa_dcp_heads.attend_and_merge`
with the lane parts takes the stage: `stage_takes_lane_parts`, same bits)."""

import os
import sys

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh
from jax.sharding import PartitionSpec as P

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dcp4_fused_spmd import DCP, HL, ROWS, SCALE, TOPK, D, G, caches, step  # noqa: E402

from vllm_torchtpu.kernels.experimental.mkb import dcp4_stage  # noqa: E402
from vllm_torchtpu.models.minimax_m3.kernels import (  # noqa: E402
    msa_dcp,
    msa_dcp_heads,
    msa_fp4,
)

LANES = 2


def halves(c):
    """Packed lists ``c [..., G * 2 * topk]`` -> two disjoint packed lists
    (even / odd picks, each padded with (-inf, -1)) whose union is ``c``."""
    pad_s = np.full(c.shape[:-1] + (TOPK // 2,), -np.inf, c.dtype)
    pad_b = np.full(c.shape[:-1] + (TOPK // 2,), -1.0, c.dtype)
    out = ([], [])
    for h in range(G):
        s = c[..., h * 2 * TOPK : h * 2 * TOPK + TOPK]
        b = c[..., h * 2 * TOPK + TOPK : (h + 1) * 2 * TOPK]
        for i in range(2):
            out[i].extend([s[..., i::2], pad_s, b[..., i::2], pad_b])
    return tuple(np.concatenate(x, axis=-1) for x in out)


def lane_inputs(num_tokens, meta, pages, ctx, rng):
    def bf16(*shape):
        return jnp.asarray(rng.standard_normal(shape)).astype(jnp.bfloat16)

    q = bf16(num_tokens, DCP * HL, D)
    k, v, iq = (bf16(num_tokens, G, D) for _ in range(3))
    ik = bf16(num_tokens, D)
    dist = jnp.asarray([0, 0, len(ctx)], jnp.int32)
    kv, scale, cands = [], [], []
    for r, (kv_r, index_r, scale_r) in enumerate(caches(pages, rng)):
        out = msa_dcp.msa_write_and_candidates_dcp(
            k, v, iq, ik, kv_r, index_r, *meta, dist,
            topk=TOPK, init_blocks=1, local_blocks=1, rank=r, dcp=DCP,
            scale_cache=scale_r, interpret=True,
        )  # fmt: skip
        kv.append(out[0])
        scale.append(out[2])
        cands.append(np.asarray(out[-1]))
    q = msa_fp4.rotate_queries(q)
    return q, jnp.concatenate(kv), jnp.concatenate(scale), np.stack(cands)


def main():
    ctx = [int(x) for x in sys.argv[1].split(",")]
    pad = int(sys.argv[2])
    modes = set(sys.argv[3].split(",")) if len(sys.argv) > 3 else set()
    rng = np.random.default_rng(len(ctx) * 11 + pad)
    num_tokens, _, meta, pages = step(ctx, pad, rng)
    lanes = [lane_inputs(num_tokens, meta, pages, ctx, rng) for _ in range(LANES)]
    sh, rep = P("x"), P()

    def run(devices, rank, lane, q, kv, sc, cand, routed=False, **kw):
        mesh = Mesh(np.array(devices), ("x",))

        def body(rank_, lane_, q_, kv_, sc_, c, sl, bt, cu):
            lanes_kw = dict(lane=lane_, **kw) if kw else {}
            if routed:
                dist = jnp.asarray([0, 0, len(ctx)], jnp.int32)
                return msa_dcp_heads.attend_and_merge(
                    rank_, q_, kv_, sc_, c, sl, bt, cu, dist, axis="x", dcp=DCP,
                    kv_head_replicas=1, sm_scale=SCALE, topk=TOPK, decode_rows=ROWS,
                    rs_out_precision=True, interpret=True, **lanes_kw,
                )  # fmt: skip
            return dcp4_stage.attend_merged(
                rank_, q_, kv_, sc_, c, sl, bt, cu, axis="x", dcp=DCP, sm_scale=SCALE,
                topk=TOPK, interpret=True, **lanes_kw,
            )  # fmt: skip

        res = jax.jit(
            jax.shard_map(
                body,
                mesh=mesh,
                in_specs=(sh, sh, P(None, "x"), sh, sh, sh, rep, rep, rep),
                out_specs=P(None, "x"),
                check_vma=False,
            )
        )(rank, lane, q, kv, sc, cand, *meta)
        return np.asarray(res.astype(jnp.float32))

    devs = jax.devices()
    ranks4 = jnp.arange(DCP, dtype=jnp.int32)
    want = [
        run(
            devs[:DCP],
            ranks4,
            ranks4,
            q,
            kv,
            sc,
            jnp.asarray(c.reshape(-1, c.shape[-1])),
        )
        for q, kv, sc, c in lanes
    ]
    assert all(np.isfinite(w).all() and np.abs(w).max() > 0 for w in want)
    # Rank (l, d) scored the even picks of lane l's lists of DCP rank d and
    # the odd picks of the other lane's: the columns of lane l' hold its
    # part for lane l'.
    split = [halves(c) for *_, c in lanes]  # [lane] -> (even, odd) [DCP, T, W]

    def lanes_cand(drop_other=False):
        rows = []
        for lane in range(LANES):
            parts = []
            for l2 in range(LANES):
                part = split[l2][0] if l2 == lane else split[l2][1]
                if drop_other and l2 != lane:  # empty lists: (-inf, -1)
                    empty = np.arange(part.shape[-1]) % (2 * TOPK) < TOPK
                    part = np.broadcast_to(
                        np.where(empty, -np.inf, -1.0).astype(part.dtype), part.shape
                    )
                parts.append(part)
            rows.append(np.concatenate(parts, axis=-1))  # [DCP, T, LANES * W]
        return jnp.asarray(np.concatenate(rows).reshape(LANES * DCP * num_tokens, -1))

    ranks8 = jnp.arange(LANES * DCP, dtype=jnp.int32)
    q8 = jnp.concatenate([x[0] for x in lanes], axis=1)
    kv8 = jnp.concatenate([x[1] for x in lanes])
    sc8 = jnp.concatenate([x[2] for x in lanes])

    def lane_axis(lane, d, interpret):
        return lane * DCP + d

    kw = dict(lanes=LANES, lane_axis=lane_axis)
    devs8, rank8, lane8 = devs[: LANES * DCP], ranks8 % DCP, ranks8 // DCP
    got = run(devs8, rank8, lane8, q8, kv8, sc8, lanes_cand(), **kw)
    w = DCP * HL
    for lane in range(LANES):
        blk = got[:, lane * w : (lane + 1) * w]
        same = (blk == want[lane]) | (np.isnan(blk) & np.isnan(want[lane]))
        assert same.all(), f"lane {lane} differs {int((~same).sum())} of {blk.size}"
    if "route" in modes:
        assert msa_dcp_heads.stage_takes_lane_parts(
            num_tokens, meta[0].shape[0], ROWS, dcp=DCP, num_kv=G, num_heads=HL
        ), "lane parts not taken"
        routed = run(devs8, rank8, lane8, q8, kv8, sc8, lanes_cand(), routed=True, **kw)
        assert np.array_equal(routed, got), "routed lanes differ"
    if "control" in modes:
        alt = run(devs8, rank8, lane8, q8, kv8, sc8, lanes_cand(drop_other=True), **kw)
        assert not np.array_equal(alt, got), "lanes control"
    print("OK lanes", num_tokens)


if __name__ == "__main__":
    main()
