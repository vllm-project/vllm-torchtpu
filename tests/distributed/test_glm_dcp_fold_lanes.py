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
"""GLM DCP fold with one copy a page on the wire (glm_dcp_fold_lanes).

Each lane of a DCP shard lands only its own slot of every group, in the
group's one landing block land[0] (the same block id on every lane); the fold
exchanges the slots over the lane axis of the (lane, DCP) mesh and writes all
pages of each group on every lane. The device fold runs in TPU interpret mode
under shard_map over host CPU devices in a subprocess (the CPU device count is
fixed when JAX first starts), and every lane's pool must equal the numpy fold
of the full four-slot landing. Mutants that misorder the exchanged slots must
be caught.
"""

import functools
import json
import os
import subprocess
import sys

import numpy as np
import pytest

from vllm_torchtpu.distributed.kv_transfer.raiden import glm_dcp_fold as gf
from vllm_torchtpu.distributed.kv_transfer.raiden import glm_dcp_fold_lanes as gl

PAGE = 256
INTERLEAVE = 4
DEVICES = 16

FORMS = {
    "nope": ((256, 128), "uint32", gf.TOKEN_MAJOR),
    "rope": ((32, 128), "uint32", gf.TOKEN_MAJOR),
    "idx": ((33, 4, 256), "uint8", gf.TOKEN_MINOR),
}

# (fold, dcp, mutant). Meshes of at most 8 of the 16 host devices: a mesh over
# every host device hangs in its collectives when the process runs on 4 cores.
CASES = [(4, 2, None), (2, 2, None), (2, 4, None), (8, 1, None)]
MUTANTS = [(4, 2, "roll"), (2, 2, "roll")]


def _groups(fold: int, blocks: int) -> list[gf.FoldGroup]:
    """A whole group folding in place, a head group whose first page is a
    prefix hit (it lands in scratch), and a tail group whose last two pages
    are past the prompt (as plan_fold_load plans them under the lane wire)."""
    g0 = list(range(2, 2 + fold))
    g1 = list(range(2 + fold, 2 + 2 * fold))
    g2 = list(range(2 + 2 * fold, 2 + 3 * fold))
    rest = (gf.NO_TARGET,) * (fold - 1)
    return [
        gf.FoldGroup(land=(g0[0], *rest), out=tuple(g0)),
        gf.FoldGroup(land=(blocks - 1, *rest), out=(gf.NO_TARGET, *g1[1:])),
        gf.FoldGroup(land=(g2[0], *rest), out=(*g2[:-2], gf.NO_TARGET, gf.NO_TARGET)),
    ]


def test_lane_batch_lands_one_block_a_group_and_writes_every_page():
    groups = _groups(4, 18)
    batch = gl.build_lane_fold_batch(4, groups, bucket=4)
    assert batch.groups == 4 and batch.num_land == 3
    assert list(batch.land) == [2, 17, 10, 0]
    assert batch.land.shape == (4,) and batch.src.shape == (16,)
    assert batch.num_writes == 9
    np.testing.assert_array_equal(batch.src[:9], [0, 1, 2, 3, 5, 6, 7, 8, 9])
    np.testing.assert_array_equal(batch.dst[:9], [2, 3, 4, 5, 7, 8, 9, 10, 11])
    with pytest.raises(ValueError):
        gl.build_lane_fold_batch(4, groups, bucket=2)
    with pytest.raises(ValueError, match="no landing block"):
        gl.build_lane_fold_batch(4, [gf.FoldGroup((-1,) * 4, (2, 3, 4, 5))], 1)
    # Today's fold refuses a lane plan's groups: they land one block a group.
    with pytest.raises(ValueError, match="no landing block for a slot"):
        gf.build_fold_batches(4, groups)


# ---------------------------------------------------------------------------
# The device fold over host CPU devices (subprocess).
# ---------------------------------------------------------------------------


def _check_case(fold, dcp, mutant) -> dict:
    import jax
    import jax.numpy as jnp
    from jax.sharding import Mesh
    from jax.sharding import PartitionSpec as P

    geom = gf.FoldGeometry(fold=fold, page_tokens=PAGE, interleave=INTERLEAVE)
    world = fold * dcp
    mesh = Mesh(
        np.asarray(jax.devices()[:world]).reshape(fold, dcp),
        (gl.LANE_AXIS, gl.DCP_AXIS),
    )
    blocks = 3 * fold + 6
    groups = _groups(fold, blocks)
    bucket = 4
    rng = np.random.default_rng(1000 * fold + 10 * dcp)
    names = list(FORMS)
    pools, expect = {n: [] for n in names}, {n: [] for n in names}
    for name in names:
        shape, dtype, kind = FORMS[name]
        dtype = np.dtype(dtype)
        info = np.iinfo(dtype)

        def page(_shape=shape, _dtype=dtype, _info=info):
            raw = rng.integers(0, int(_info.max) + 1, _shape, dtype=np.uint64)
            return raw.astype(_dtype)

        # landing[d][i][q]: shard d, group i, slot q (source rank d + dcp*q).
        landing = [[[page() for _ in range(fold)] for _ in groups] for _ in range(dcp)]
        for rank in range(world):
            lane, d = divmod(rank, dcp)
            pool = np.stack([page() for _ in range(blocks)])
            want = pool.copy()
            for i, group in enumerate(groups):
                pool[group.land[0]] = landing[d][i][lane]
                want[group.land[0]] = landing[d][i][lane]
            for i, group in enumerate(groups):
                folded = gf.fold_pages_reference(np.stack(landing[d][i]), kind, geom)
                for h, block in enumerate(group.out):
                    if block != gf.NO_TARGET:
                        want[block] = folded[h]
            pools[name].append(pool)
            expect[name].append(want)

    operands = [[] for _ in gl.LANE_OPERANDS]
    batch = gl.build_lane_fold_batch(fold, groups, bucket)
    for _ in range(world):
        per_rank = (
            [batch.num_land],
            batch.land,
            np.arange(bucket),
            [batch.num_writes],
            batch.src,
            batch.dst,
        )
        for out, value in zip(operands, per_rank):
            out.append(np.asarray(value, dtype=np.int32))
    kinds = [FORMS[n][2] for n in names]
    spec = P((gl.LANE_AXIS, gl.DCP_AXIS))
    count = len(names)

    exchange_slots = gl.exchange_slots
    if mutant == "roll":
        gl.exchange_slots = lambda own: jnp.roll(exchange_slots(own), 1, 0)
    try:

        def body(*args):
            return tuple(
                gl.lane_fold_pool_jax(
                    pool,
                    *args[count:],
                    kind=kind,
                    geom=geom,
                    interpret=True,
                )
                for pool, kind in zip(args[:count], kinds)
            )

        fn = jax.jit(
            jax.shard_map(
                body,
                mesh=mesh,
                in_specs=(spec,) * (count + len(gl.LANE_OPERANDS)),
                out_specs=(spec,) * count,
                check_vma=False,
            )
        )
        args = [jnp.asarray(np.concatenate(pools[n])) for n in names] + [
            jnp.asarray(np.concatenate(o)) for o in operands
        ]
        outs = [np.asarray(o) for o in fn(*args)]
    finally:
        gl.exchange_slots = exchange_slots
    bad = []
    for name, out in zip(names, outs):
        got = out.reshape(world, blocks, *out.shape[1:])
        for rank in range(world):
            if not np.array_equal(got[rank], expect[name][rank]):
                bad.append([name, rank])
    return {"ok": not bad, "mismatched": bad[:8], "count": len(bad)}


def _main() -> None:
    cases = json.loads(sys.argv[1])
    out = {}
    for case in cases:
        key = json.dumps(case)
        try:
            out[key] = _check_case(*case)
        except Exception as exc:  # pylint: disable=broad-except
            out[key] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    print("RESULT " + json.dumps(out))


@functools.cache
def _results() -> dict:
    env = dict(os.environ)
    env["XLA_FLAGS"] = (
        env.get("XLA_FLAGS", "") + f" --xla_force_host_platform_device_count={DEVICES}"
    ).strip()
    env["JAX_PLATFORMS"] = "cpu"
    cases = [list(c) for c in CASES + MUTANTS]
    proc = subprocess.run(
        [sys.executable, os.path.abspath(__file__), json.dumps(cases)],
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
        check=False,
    )
    lines = [line for line in proc.stdout.splitlines() if line.startswith("RESULT ")]
    if proc.returncode or not lines:
        tail = f"{proc.stdout[-2000:]} {proc.stderr[-2000:]}"
        error = f"checker exited {proc.returncode}: {tail}"
        return {json.dumps(list(c)): {"ok": False, "error": error} for c in cases}
    return json.loads(lines[-1][len("RESULT ") :])


@pytest.mark.parametrize("case", CASES, ids=lambda c: f"g{c[0]}d{c[1]}")
def test_lane_fold_equals_the_full_landing_fold_on_every_lane(case):
    result = _results()[json.dumps(list(case))]
    assert result["ok"], result


@pytest.mark.parametrize("case", MUTANTS, ids=lambda c: f"g{c[0]}d{c[1]}-{c[2]}")
def test_lane_fold_catches_misordered_slots(case):
    result = _results()[json.dumps(list(case))]
    assert "error" not in result, result
    assert not result["ok"] and result["count"] > 0, result


if __name__ == "__main__":
    _main()
