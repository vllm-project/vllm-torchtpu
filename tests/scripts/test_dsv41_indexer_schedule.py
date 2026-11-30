# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check the standalone scheduler against the request and pipeline model."""

import itertools
import random
import subprocess
import sys
from functools import cache
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from scripts.dsv41_bench.indexer_schedule import (  # noqa: E402
    BlockTopKGeometry,
    KernelGeometry,
    StageSample,
    fit_calibration,
    solve,
    solve_by_length,
    solve_workload,
)

_DEFAULT_GEOMETRY = KernelGeometry()


@pytest.fixture(scope="module")
def executable():
    source = _ROOT / "scripts/dsv41_bench/indexer_schedule.py"
    subprocess.run(
        [
            sys.executable,
            "-c",
            "from scripts.dsv41_bench.indexer_schedule import warmup; warmup()",
        ],
        cwd=_ROOT,
        check=True,
        timeout=30,
    )
    return (sys.executable, str(source))


def _group_work(lengths, geometry):
    tile, block, subcores, compression = geometry
    loads = [0] * subcores
    for row, (length, h) in enumerate(itertools.product(lengths, range(6))):
        visible = max(0, length - 5 + h) // compression
        loads[row % subcores] += (visible + block - 1) // block
    units = sum((length // compression + tile - 1) // tile for length in lengths)
    return units, max(loads)


def _cost_function(lengths, calibration, switches, geometry=_DEFAULT_GEOMETRY):
    @cache
    def stage(group):
        units, peak = _group_work([lengths[request] for request in group], geometry)
        a, c, d, e, f, _, _, _ = calibration[len(group) - 1]
        return (a + c * units + 500) // 1000, (d + e * units + f * peak + 500) // 1000

    def makespan(groups):
        stages = [stage(group) for group in groups]
        if len(groups) == 1:
            return sum(stages[0]) + calibration[len(groups[0]) - 1][7]
        sizes = [len(group) - 1 for group in groups]
        producer = calibration[sizes[0]][5]
        # The consumer can be delayed by any score completion in the chain.
        critical = []
        for i, (score, _) in enumerate(stages):
            producer += score
            if i and switches is not None:
                producer += switches[sizes[i - 1]][sizes[i]]
            critical.append(producer + sum(topk for _, topk in stages[i:]))
        return max(critical) + calibration[sizes[-1]][6]

    return makespan


def _solve(executable, tmp_path, lengths, max_groups, calibration, switches, exact):
    path = tmp_path / "calibration.txt"
    rows = calibration if switches is None else [*calibration, *switches]
    path.write_text("\n".join(" ".join(map(str, row)) for row in rows))
    result = subprocess.run(
        [*executable, str(path), *(["--exact"] if exact else [])],
        input=f"{len(lengths)} {max_groups} {len(calibration)}\n"
        + " ".join(map(str, lengths)),
        capture_output=True,
        text=True,
        check=True,
        cwd=tmp_path,
        timeout=30,
    )
    time, count, *rows = result.stdout.splitlines()
    assert 1 <= int(count) == len(rows) <= max_groups
    parsed = [list(map(int, row.split())) for row in rows]
    assert all(1 <= size == len(ids) <= len(calibration) for size, *ids in parsed)
    order = [tuple(request - 1 for request in ids) for _, *ids in parsed]
    assert sorted(itertools.chain.from_iterable(order)) == list(range(len(lengths)))
    assert int(time) == _cost_function(lengths, calibration, switches)(order)
    return int(time), result.stderr.strip()


def _exhaustive_minimum(makespan, n, max_groups, max_size):
    best = float("inf")
    for count in range(1, max_groups + 1):
        for cuts in itertools.combinations(range(1, n), count - 1):
            bounds = tuple(itertools.pairwise((0, *cuts, n)))
            if any(b - a > max_size for a, b in bounds):
                continue
            for order in itertools.permutations(range(n)):
                best = min(best, makespan([order[a:b] for a, b in bounds]))
    return best


@pytest.mark.parametrize("max_groups,max_size", [(1, 7), (3, 3), (3, 7), (7, 1)])
def test_exact_matches_exhaustive_search(executable, tmp_path, max_groups, max_size):
    lengths = (1, 17, 17, 32768, 32769, 80000, 1 << 20)
    rng = random.Random(2026)
    calibration = [
        (
            12000,
            rng.randrange(-1500, 1500),
            8000,
            632,
            rng.randrange(-1100, 1500),
            103 * size,
            33 * size,
            83 * size,
        )
        for size in range(1, max_size + 1)
    ]
    switches = [[rng.randrange(0, 100) for _ in calibration] for _ in calibration]
    makespan = _cost_function(lengths, calibration, switches)
    expected = _exhaustive_minimum(makespan, len(lengths), max_groups, max_size)
    assert _solve(
        executable, tmp_path, lengths, max_groups, calibration, switches, exact=True
    ) == (expected, "optimal")


def test_online_handles_a_full_batch_without_a_switch_table(executable, tmp_path):
    lengths = (1, 17, 32768, 100_000, 500_000, 1 << 20) * 8
    calibration = [(12000, 2100, 9000, 632, 1100, 0, 0, 0)] * 17
    time, status = _solve(
        executable, tmp_path, lengths, 4, calibration, None, exact=False
    )
    if status != "optimal":
        assert status.startswith("best found, optimality unproven (lower bound ")
        assert int(status.split()[-2]) < time


def test_search_can_exchange_requests_between_groups(executable, tmp_path):
    lengths = (32768,) * 3 + (9 * 32768,) * 3
    calibration = [(0, 1000, 0, 1000, 0, 0, 0, 0)] * 3
    assert _solve(executable, tmp_path, lengths, 2, calibration, None, exact=False) == (
        49,
        "optimal",
    )


@pytest.mark.parametrize("subcores,max_size", [(4, 1), (4, 4), (32, 4), (8, 7)])
def test_fit_shared_calibration_and_recalibrate_scores(subcores, max_size):
    geometry = KernelGeometry(
        score_tile=32, select_block=4, subcores=subcores, compression=2
    )
    rng = random.Random(9)
    samples = []
    for size in range(1, max_size + 1):
        waves = (size * 6 + subcores - 1) // subcores
        for _ in range(10):
            lengths = [rng.randint(1, 513) for _ in range(size)]
            units, peak = _group_work(lengths, geometry)
            samples.append(
                StageSample(
                    lengths,
                    100 + 20 * size + 11 * units,
                    200 + 30 * waves + 7 * units + 3 * peak,
                )
            )
    coefficients = fit_calibration(samples, max_size, geometry=geometry)
    for size, (a, c, d, e, f, *overheads) in enumerate(coefficients, 1):
        waves = (size * 6 + subcores - 1) // subcores
        assert (a, c, d, e, f) == (
            100_000 + 20_000 * size,
            11_000,
            200_000 + 30_000 * waves,
            7_000,
            3_000,
        )
        assert overheads == [0, 0, 0]

    coefficients[:, 5:] = [5, 6, 9]
    updated = fit_calibration(
        [StageSample(sample.lengths, sample.scores_ns * 0.5) for sample in samples],
        max_size,
        geometry=geometry,
        base=coefficients,
    )
    assert (updated[:, :2] * 2 == coefficients[:, :2]).all()
    assert (updated[:, 2:] == coefficients[:, 2:]).all()

    lengths = (1, 17, 64, 65, 72, 320, 500)
    max_groups = len(lengths) if max_size == 1 else 3
    result = solve(lengths, max_groups, updated, geometry=geometry, exact=True)
    cost = _cost_function(lengths, updated.tolist(), None, geometry)
    assert result.optimal
    assert result.makespan_ns == cost(result.groups)
    assert result.makespan_ns == _exhaustive_minimum(
        cost, len(lengths), max_groups, max_size
    )


def test_fit_rejects_underidentified_data():
    samples = [StageSample((32768, 65536), 100, 200)]
    with pytest.raises(ValueError, match="Scores needs samples with more varied"):
        fit_calibration(samples, 2)


def test_fitted_work_cannot_reward_a_busier_subcore():
    geometry = KernelGeometry(score_tile=32, select_block=4)
    samples = []
    for length in (12, 29, 51, 66, 75):
        group = (length,)
        units, peak = _group_work(group, geometry)
        samples.append(StageSample(group, 100 + units, 200 + 30 * units - peak))
    coefficients = fit_calibration(samples, 1, geometry=geometry)
    assert coefficients[0, 4] == 0
    assert coefficients[0, 3] > 0


@pytest.mark.parametrize("layer,expected", [("L20", 318976), ("L14", 158208)])
def test_workload_cli_needs_no_calibration(executable, tmp_path, layer, expected):
    result = subprocess.run(
        [*executable, "--layer", layer, "--exact"],
        input="1 1 1\n1048576\n",
        capture_output=True,
        text=True,
        check=True,
        cwd=tmp_path,
        timeout=30,
    )
    assert result.stdout.splitlines() == [str(expected), "1", "1 1"]
    assert result.stderr.strip() == "optimal (cost in work units)"


def test_folded_publication_counts_work_for_each_maxima_slice():
    lengths = (1 << 20,)
    two_slices = solve_workload(lengths, 1, 1).makespan_work
    one_slice = solve_workload(
        lengths, 1, 1, topk=BlockTopKGeometry(publish_slice_blocks=131072)
    ).makespan_work
    # The additional slice visits 2048 parents with two children each for
    # the ID lookup, fine-maxima gather and staging write.
    assert two_slices - one_slice == 3 * 2048 * 2


def test_workload_uses_the_actual_busiest_subcore_in_the_pipeline():
    geometry = KernelGeometry(score_tile=64, select_block=8, subcores=4, compression=2)
    topk = BlockTopKGeometry(maxima_block=8, lanes=8, k=8, publish=0)
    lengths = (1, 19, 127, 128, 133, 900)

    @cache
    def stage(group):
        scores = 0
        loads = [0] * 4
        for p, index in enumerate(group):
            scores += ((lengths[index] // 2 + 63) // 64) * 8
            for h in range(6):
                visible = max(0, lengths[index] - 5 + h) // 2
                blocks = (visible + 7) // 8
                fetched = min(blocks, 8)
                scans = ((blocks + 7) // 8) * 8 + fetched * 8
                row_work = scans + 2 * 3 * 4 * 256 + 2 * 8 * fetched + 8
                loads[(p * 6 + h) % 4] += row_work
        return scores, max(loads)

    def cost(groups):
        ready = finish = 0
        for group in groups:
            scores, select = stage(group)
            ready += scores
            finish = max(ready, finish) + select
        return finish

    result = solve_workload(lengths, 3, 3, geometry=geometry, topk=topk, exact=True)
    expected = _exhaustive_minimum(cost, len(lengths), 3, 3)
    assert result.optimal
    assert result.makespan_work == cost(result.groups) == expected


@pytest.mark.parametrize("max_groups,max_size", [(1, 6), (2, 3), (4, 4), (6, 1)])
def test_length_only_matches_exhaustive_search(max_groups, max_size):
    lengths = (1300, 11, 820, 11, 410, 190)

    def cost(groups):
        ready = finish = 0
        for group in groups:
            visible = [lengths[index] for index in group]
            ready += sum(visible)
            finish = max(ready, finish) + max(visible)
        return finish

    solution = solve_by_length(lengths, max_groups, max_size, exact=True)
    assert solution.optimal
    assert solution.makespan_work == cost(solution.groups)
    assert solution.makespan_work == _exhaustive_minimum(
        cost, len(lengths), max_groups, max_size
    )
    assert all(group == tuple(sorted(group)) for group in solution.groups)


def test_length_only_cli_can_change_group_membership(executable, tmp_path):
    run = subprocess.run(
        [*executable, "--length-only", "--exact"],
        input="4 2 2\n10 6 5 1\n",
        capture_output=True,
        text=True,
        check=True,
        cwd=tmp_path,
        timeout=30,
    )
    assert run.stdout.splitlines() == ["28", "2", "2 1 4", "2 2 3"]
    assert "KV length units" in run.stderr


def test_length_only_tie_prefers_the_uniform_baseline():
    lengths = (1 << 20,) * 48
    for baseline, expected_groups in ((None, 4), (3, 3)):
        solution = solve_by_length(lengths, 4, 48, baseline_groups=baseline)
        assert solution.optimal and solution.makespan_work == 49 * (1 << 20)
        size = 48 // expected_groups
        assert solution.groups == tuple(
            tuple(range(start, start + size)) for start in range(0, 48, size)
        )
