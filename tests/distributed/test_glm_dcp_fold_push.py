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
"""GLM DCP fold under the lane wire with the lanes exchanged by remote DMA
(glm_dcp_fold_push).

The plans come from plan_fold_load under the lane wire: a load with no prefix,
whose every group lands in its first target page (the landed slot sits in the
block the fold writes first), and a load whose prefix ends inside a group, so
its head group lands in a scratch block and its first target page holds live
prefix content. Every rank's pool after the fold must equal the numpy fold of
the four slots in every target page and be unchanged everywhere else, for the
nope, packed rope and SAL indexer pool forms and every placement. The device
fold runs in TPU interpret mode under shard_map over host CPU devices in a
subprocess (the CPU device count is fixed when JAX first starts). A mutant
that pushes into the wrong peer's slot must be caught.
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
from vllm_torchtpu.distributed.kv_transfer.raiden import glm_dcp_fold_push as gp

PAGE = 256
INTERLEAVE = 4
FOLD = 4
DEVICES = 16
# The DCP4 scheduler block: page * DCP tokens.
BLOCK_TOKENS = PAGE * 4

FORMS = {
    "nope": ((256, 128), "uint32", gf.TOKEN_MAJOR),
    "rope": ((32, 128), "uint32", gf.TOKEN_MAJOR),
    "idx": ((33, 4, 256), "uint8", gf.TOKEN_MINOR),
}

# (dcp, form, placement, chunks, mutant). Meshes of 8 of the 16 host devices
# (fold 4 lanes x DCP 2): a mesh over every host device hangs in its
# collectives when the process runs on 4 cores.
CASES = [
    (2, "nope", "xla", 1, None),
    (2, "nope", "xla", 4, None),
    (2, "rope", "xla", 1, None),
    (2, "rope", "rows", 1, None),
    (2, "idx", "xla", 1, None),
    (2, "idx", "mxu", 1, None),
]
MUTANTS = [(2, "nope", "xla", 1, "peer")]


def plans() -> tuple[list[gf.FoldGroup], int, dict[int, int]]:
    """The groups of two lane-wire loads, the pool's block count, and the
    prefix blocks (block -> load) the fold must leave as they were.

    Load A, 9 pages, no prefix: groups 0..2, each landing in its first
    target page; group 2 has one page. Load B, 13 pages, a 6-page prefix:
    group 1 is a head group (pages 4, 5 prefix, 6, 7 targets) landing in a
    scratch block; groups 2 and 3 land in their first target page.
    """
    table_a = list(range(2, 11))
    table_b = list(range(12, 25))
    scratch = 30
    a = gf.plan_fold_load(
        fold=FOLD,
        num_tokens=8 * BLOCK_TOKENS + 5,
        dst_page_tokens=BLOCK_TOKENS,
        request_block_ids=table_a,
        prefix_pages=0,
        scratch_block_ids=[],
        lane_wire=True,
    )
    b = gf.plan_fold_load(
        fold=FOLD,
        num_tokens=12 * BLOCK_TOKENS + 7,
        dst_page_tokens=BLOCK_TOKENS,
        request_block_ids=table_b,
        prefix_pages=6,
        scratch_block_ids=[scratch],
        lane_wire=True,
    )
    groups = [*a.groups, *b.groups]
    prefix = dict.fromkeys(table_b[:6], 1)
    return groups, scratch + 2, prefix


def test_plans_cover_the_in_place_and_head_group_cases():
    groups, _, prefix = plans()
    # The landed slot sits in the first target page's block (src == tgt[4g]).
    in_place = [g for g in groups if g.land[0] == g.out[0]]
    assert len(in_place) == 5
    # The head group lands in scratch; its first two pages are prefix pages.
    (head,) = [g for g in groups if g.out[0] == gf.NO_TARGET]
    assert head.land[0] == 30 and head.out == (gf.NO_TARGET, gf.NO_TARGET, 18, 19)
    assert set(prefix) == {12, 13, 14, 15, 16, 17}
    assert not set(prefix) & {b for g in groups for b in g.out}


def test_placement_choices():
    geom = gf.FoldGeometry(fold=FOLD, page_tokens=PAGE, interleave=INTERLEAVE)
    nope, rope, idx = (
        gf.PoolForm(kind, shape, dtype) for shape, dtype, kind in FORMS.values()
    )
    assert [gp.default_placement(f, geom) for f in (nope, rope, idx)] == [
        "xla",
        "rows",
        "mxu",
    ]
    assert gp.placement_of({gf.TOKEN_MINOR: "xla"}, idx, geom) == "xla"
    assert gp.placement_of({gf.TOKEN_MAJOR: "xla"}, rope, geom) == "xla"
    with pytest.raises(ValueError, match="byte pages"):
        gp.placement_of({gf.TOKEN_MAJOR: "mxu"}, nope, geom)
    with pytest.raises(ValueError, match="two interleave runs"):
        gp.placement_of({gf.TOKEN_MAJOR: "rows"}, nope, geom)
    with pytest.raises(ValueError, match="not one of"):
        gp.placement_of({gf.TOKEN_MAJOR: "dma"}, nope, geom)


def test_rows_fold_equals_the_reference_fold():
    geom = gf.FoldGeometry(fold=FOLD, page_tokens=PAGE, interleave=INTERLEAVE)
    rng = np.random.default_rng(11)
    pages = rng.integers(0, 2**32, (3 * FOLD, 32, 128), dtype=np.uint64).astype(
        np.uint32
    )
    got = np.asarray(gp.fold_two_runs_a_row(pages, geom))
    np.testing.assert_array_equal(
        got, gf.fold_pages_reference(pages, gf.TOKEN_MAJOR, geom)
    )


def test_mxu_fold_equals_the_reference_fold():
    geom = gf.FoldGeometry(fold=FOLD, page_tokens=PAGE, interleave=INTERLEAVE)
    rng = np.random.default_rng(7)
    pages = rng.integers(0, 256, (2 * FOLD, 33, 4, PAGE), dtype=np.uint64).astype(
        np.uint8
    )
    got = np.asarray(gp.fold_token_minor_mxu(pages, geom))
    np.testing.assert_array_equal(
        got, gf.fold_pages_reference(pages, gf.TOKEN_MINOR, geom)
    )


# ---------------------------------------------------------------------------
# The device fold over host CPU devices (subprocess).
# ---------------------------------------------------------------------------


def _check_case(dcp, form, placement, chunks, mutant) -> dict:
    import jax
    import jax.numpy as jnp
    from jax.sharding import Mesh
    from jax.sharding import PartitionSpec as P

    geom = gf.FoldGeometry(fold=FOLD, page_tokens=PAGE, interleave=INTERLEAVE)
    world = FOLD * dcp
    mesh = Mesh(
        np.asarray(jax.devices()[:world]).reshape(FOLD, dcp),
        (gl.LANE_AXIS, gl.DCP_AXIS),
    )
    groups, blocks, _ = plans()
    bucket = 16
    shape, dtype, kind = FORMS[form]
    dtype = np.dtype(dtype)
    rng = np.random.default_rng(97 * dcp + len(form))

    def page():
        raw = rng.integers(0, int(np.iinfo(dtype).max) + 1, shape, dtype=np.uint64)
        return raw.astype(dtype)

    # landing[d][i][q]: shard d, group i, slot q (source rank d + dcp * q).
    landing = [[[page() for _ in range(FOLD)] for _ in groups] for _ in range(dcp)]
    pools, expect = [], []
    for rank in range(world):
        lane, d = divmod(rank, dcp)
        pool = np.stack([page() for _ in range(blocks)])
        for i, group in enumerate(groups):
            pool[group.land[0]] = landing[d][i][lane]
        want = pool.copy()
        for i, group in enumerate(groups):
            folded = gf.fold_pages_reference(np.stack(landing[d][i]), kind, geom)
            for h, block in enumerate(group.out):
                if block != gf.NO_TARGET:
                    want[block] = folded[h]
        pools.append(pool)
        expect.append(want)

    batch = gl.build_lane_fold_batch(FOLD, groups, bucket)
    operands = [[] for _ in gp.PUSH_OPERANDS]
    for rank in range(world):
        per_rank = (
            [batch.num_land],
            batch.land,
            np.arange(bucket),
            [batch.num_writes],
            batch.src,
            batch.dst,
            list(divmod(rank, dcp)),
        )
        for out, value in zip(operands, per_rank):
            out.append(np.asarray(value, dtype=np.int32))
    spec = P((gl.LANE_AXIS, gl.DCP_AXIS))

    exchange = gp.exchange_push
    if mutant == "peer":
        # Each lane lands its pages in the slot of the lane after it.
        def shifted(own, num_land, coords, **kwargs):
            coords = jnp.stack([(coords[0] + 1) % FOLD, coords[1]])
            return exchange(own, num_land, coords, **kwargs)

        gp.exchange_push = shifted
    try:

        def body(pool, *args):
            return gp.push_fold_pool_jax(
                pool,
                *args,
                kind=kind,
                geom=geom,
                dcp_size=dcp,
                placement=placement,
                chunks=chunks,
                interpret=True,
            )

        fn = jax.jit(
            jax.shard_map(
                body,
                mesh=mesh,
                in_specs=(spec,) * (1 + len(gp.PUSH_OPERANDS)),
                out_specs=spec,
                check_vma=False,
            )
        )
        out = fn(
            jnp.asarray(np.concatenate(pools)),
            *[jnp.asarray(np.concatenate(o)) for o in operands],
        )
        got = np.asarray(out).reshape(world, blocks, *shape)
    finally:
        gp.exchange_push = exchange
    bad = []
    for rank in range(world):
        for block in range(blocks):
            if not np.array_equal(got[rank][block], expect[rank][block]):
                bad.append([rank, block])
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
        timeout=1800,
        check=False,
    )
    lines = [line for line in proc.stdout.splitlines() if line.startswith("RESULT ")]
    if proc.returncode or not lines:
        tail = f"{proc.stdout[-2000:]} {proc.stderr[-2000:]}"
        error = f"checker exited {proc.returncode}: {tail}"
        return {json.dumps(list(c)): {"ok": False, "error": error} for c in cases}
    return json.loads(lines[-1][len("RESULT ") :])


@pytest.mark.parametrize("case", CASES, ids=lambda c: f"d{c[0]}-{c[1]}-{c[2]}-c{c[3]}")
def test_push_fold_equals_the_full_landing_fold_on_every_lane(case):
    result = _results()[json.dumps(list(case))]
    assert result["ok"], result


@pytest.mark.parametrize("case", MUTANTS, ids=lambda c: f"d{c[0]}-{c[1]}-{c[4]}")
def test_push_fold_catches_a_wrong_peer(case):
    result = _results()[json.dumps(list(case))]
    assert "error" not in result, result
    assert not result["ok"] and result["count"] > 0, result


if __name__ == "__main__":
    _main()
