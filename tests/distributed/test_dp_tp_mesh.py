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
"""CPU tests for the rank-ordered ``('dp', 'tp')`` mesh builder.

`get_pallas_mesh` is faked here, because the question is what it gets called
with and what `build_dp_tp_mesh` checks around it. The real device order is
checked on hardware by `test_dp_tp_mesh_multichip.py`.
"""

import sys
from types import SimpleNamespace

import numpy as np
import pytest

from vllm_torchtpu.distributed import dp_tp_mesh


def _groups(rank: int, dp: int, tp: int) -> tuple[list[int], list[int]]:
    d, t = divmod(rank, tp)
    return [x * tp + t for x in range(dp)], list(range(d * tp, (d + 1) * tp))


def _group(ranks: list[int], global_rank: int) -> SimpleNamespace:
    rank_in_group = ranks.index(global_rank) if global_rank in ranks else 0
    return SimpleNamespace(ranks=list(ranks), rank_in_group=rank_in_group)


def _fake_2d_mesh(ids, shape, axis_names=("dp", "tp")) -> SimpleNamespace:
    devs = np.array([SimpleNamespace(id=d) for d in ids], dtype=object).reshape(shape)
    return SimpleNamespace(axis_names=axis_names, devices=devs)


def _install(
    monkeypatch: pytest.MonkeyPatch,
    *,
    global_rank: int,
    world_size: int,
    dp_ranks: list[int],
    tp_ranks: list[int],
    ep_ranks: tuple[int, ...] | None = None,
    ep_ids: tuple[int, ...] | None = None,
) -> list[int]:
    """Fake torch.distributed, vLLM's groups and the EP placement gather.

    Returns a list that grows by one entry per `ep_device_ids` call.
    """
    monkeypatch.setattr(dp_tp_mesh, "_MESH_2D_CACHE", {})
    monkeypatch.setattr(dp_tp_mesh.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dp_tp_mesh.dist, "get_rank", lambda *a, **k: global_rank)
    monkeypatch.setattr(dp_tp_mesh.dist, "get_world_size", lambda *a, **k: world_size)
    monkeypatch.setattr(
        dp_tp_mesh.parallel_state, "model_parallel_is_initialized", lambda: True
    )
    dp_group = _group(dp_ranks, global_rank)
    tp_group = _group(tp_ranks, global_rank)
    monkeypatch.setattr(dp_tp_mesh.parallel_state, "get_dp_group", lambda: dp_group)
    monkeypatch.setattr(dp_tp_mesh.parallel_state, "get_tp_group", lambda: tp_group)

    ep_calls: list[int] = []

    def fake_ep_device_ids():
        ep_calls.append(1)
        return ep_ids

    ep_group = None if ep_ranks is None else SimpleNamespace(ranks=list(ep_ranks))
    monkeypatch.setattr(dp_tp_mesh, "ep_device_ids", fake_ep_device_ids)
    monkeypatch.setattr(dp_tp_mesh, "get_ep_group", lambda: ep_group)
    return ep_calls


def _install_fake_pallas_mesh(
    monkeypatch: pytest.MonkeyPatch, ids: tuple[int, ...]
) -> list[tuple[tuple[str, ...], tuple[int, ...]]]:
    """Fake `torch.tpu.pallas.get_pallas_mesh`; returns the recorded calls.

    The CPU CI lane never imports torch_tpu, so `torch.tpu` may not exist;
    stub the module then rather than importing it at the top of the file.
    """
    calls: list[tuple[tuple[str, ...], tuple[int, ...]]] = []

    def fake_get_pallas_mesh(*, axis_names, mesh_shape):
        calls.append((tuple(axis_names), tuple(mesh_shape)))
        return _fake_2d_mesh(ids, mesh_shape, axis_names)

    try:
        import torch.tpu.pallas as pallas_mod
    except ModuleNotFoundError:
        pallas_stub = SimpleNamespace(get_pallas_mesh=fake_get_pallas_mesh)
        monkeypatch.setitem(sys.modules, "torch.tpu.pallas", pallas_stub)
        if "torch.tpu" not in sys.modules:
            monkeypatch.setitem(
                sys.modules, "torch.tpu", SimpleNamespace(pallas=pallas_stub)
            )
    else:
        monkeypatch.setattr(pallas_mod, "get_pallas_mesh", fake_get_pallas_mesh)
    return calls


@pytest.mark.parametrize(("dp", "tp"), [(2, 4), (1, 8), (8, 1), (8, 16)])
def test_build_accepts_rank_ordered_grid(
    monkeypatch: pytest.MonkeyPatch, dp: int, tp: int
) -> None:
    world = dp * tp
    ids = tuple(1000 - r for r in range(world))
    ranks = {0, 5 % world, world // 2, world - 1}
    if world == 128:
        ranks.add(37)  # (dp_rank, tp_rank) == (2, 5)
    for rank in sorted(ranks):
        dp_ranks, tp_ranks = _groups(rank, dp, tp)
        _install(
            monkeypatch,
            global_rank=rank,
            world_size=world,
            dp_ranks=dp_ranks,
            tp_ranks=tp_ranks,
        )
        calls = _install_fake_pallas_mesh(monkeypatch, ids)
        mesh = dp_tp_mesh.build_dp_tp_mesh()
        d, t = divmod(rank, tp)
        assert calls == [(("dp", "tp"), (dp, tp))]
        assert mesh.devices[d, t].id == ids[rank]


@pytest.mark.parametrize(
    ("dp_ranks", "tp_ranks", "error", "match"),
    [
        # DP column scrambled.
        ([4, 5], [4, 5, 6, 7], RuntimeError, r"DP group must follow ranks 0\.\.N-1"),
        # TP row permuted (this rank keeps its position, so DP still matches).
        ([1, 5], [6, 5, 4, 7], RuntimeError, r"TP group coordinates"),
        # TP row short: the grid no longer covers the world.
        (
            [1, 5],
            [4, 5, 6],
            NotImplementedError,
            r"does not cover the torch\.distributed world=8",
        ),
    ],
)
def test_build_rejects_mismatched_groups(
    monkeypatch: pytest.MonkeyPatch,
    dp_ranks: list[int],
    tp_ranks: list[int],
    error: type[Exception],
    match: str,
) -> None:
    _install(
        monkeypatch,
        global_rank=5,
        world_size=8,
        dp_ranks=dp_ranks,
        tp_ranks=tp_ranks,
    )
    calls = _install_fake_pallas_mesh(monkeypatch, tuple(range(8)))
    with pytest.raises(error, match=match):
        dp_tp_mesh.build_dp_tp_mesh()
    assert calls == []
    assert dp_tp_mesh._MESH_2D_CACHE == {}


def test_build_rejects_world_size_mismatch(monkeypatch: pytest.MonkeyPatch) -> None:
    dp_ranks, tp_ranks = _groups(5, 2, 4)
    _install(
        monkeypatch,
        global_rank=5,
        world_size=16,
        dp_ranks=dp_ranks,
        tp_ranks=tp_ranks,
    )
    with pytest.raises(
        NotImplementedError, match=r"DP world_size=2 x TP=4 does not cover"
    ):
        dp_tp_mesh.build_dp_tp_mesh()


def test_build_requires_initialized_parallel_state_and_dp_group(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(dp_tp_mesh, "_MESH_2D_CACHE", {})
    monkeypatch.setattr(
        dp_tp_mesh.parallel_state, "model_parallel_is_initialized", lambda: False
    )
    with pytest.raises(RuntimeError, match="parallel_state is not initialized"):
        dp_tp_mesh.build_dp_tp_mesh()

    monkeypatch.setattr(
        dp_tp_mesh.parallel_state, "model_parallel_is_initialized", lambda: True
    )
    monkeypatch.setattr(
        dp_tp_mesh.parallel_state,
        "get_dp_group",
        lambda: (_ for _ in ()).throw(AssertionError("dp group is not initialized")),
    )
    with pytest.raises(RuntimeError, match="DP/TP process groups are not initialized"):
        dp_tp_mesh.build_dp_tp_mesh()


def test_build_dp_tp_mesh_builds_non_square_grid_and_caches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Non-square, so a transposed shape or index would fail.
    dp_ranks, tp_ranks = _groups(7, 2, 4)
    ep_calls = _install(
        monkeypatch,
        global_rank=7,
        world_size=8,
        dp_ranks=dp_ranks,
        tp_ranks=tp_ranks,
    )
    rank_ids = (40, 20, 10, 30, 80, 60, 50, 70)
    calls = _install_fake_pallas_mesh(monkeypatch, rank_ids)

    mesh = dp_tp_mesh.build_dp_tp_mesh()
    assert calls == [(("dp", "tp"), (2, 4))]
    assert tuple(int(d.id) for d in mesh.devices.flat) == rank_ids
    assert mesh.devices[1, 3].id == rank_ids[7]
    # The placement is recorded once, on the build that misses the cache.
    assert ep_calls == [1]

    assert dp_tp_mesh.build_dp_tp_mesh() is mesh
    assert len(calls) == 1
    assert ep_calls == [1]


def test_build_dp_tp_mesh_checks_mesh_against_world_ep_devices(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dp_ranks, tp_ranks = _groups(7, 2, 4)
    rank_ids = (40, 20, 10, 30, 80, 60, 50, 70)

    # EP spans the world in rank order and agrees with the mesh.
    _install(
        monkeypatch,
        global_rank=7,
        world_size=8,
        dp_ranks=dp_ranks,
        tp_ranks=tp_ranks,
        ep_ranks=tuple(range(8)),
        ep_ids=rank_ids,
    )
    _install_fake_pallas_mesh(monkeypatch, rank_ids)
    dp_tp_mesh.build_dp_tp_mesh()

    # EP spans the world but disagrees with the mesh.
    _install(
        monkeypatch,
        global_rank=7,
        world_size=8,
        dp_ranks=dp_ranks,
        tp_ranks=tp_ranks,
        ep_ranks=tuple(range(8)),
        ep_ids=tuple(reversed(rank_ids)),
    )
    _install_fake_pallas_mesh(monkeypatch, rank_ids)
    with pytest.raises(RuntimeError, match="EP group's devices in rank order"):
        dp_tp_mesh.build_dp_tp_mesh()
    assert dp_tp_mesh._MESH_2D_CACHE == {}

    # EP covers only part of the world: recorded, but not compared.
    _install(
        monkeypatch,
        global_rank=7,
        world_size=8,
        dp_ranks=dp_ranks,
        tp_ranks=tp_ranks,
        ep_ranks=(4, 5, 6, 7),
        ep_ids=(1, 2, 3, 4),
    )
    _install_fake_pallas_mesh(monkeypatch, rank_ids)
    dp_tp_mesh.build_dp_tp_mesh()


def test_build_dp_tp_mesh_inside_compile_requires_cached_entry_for_the_groups(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dp_ranks, tp_ranks = _groups(0, 2, 4)
    ep_calls = _install(
        monkeypatch,
        global_rank=0,
        world_size=8,
        dp_ranks=dp_ranks,
        tp_ranks=tp_ranks,
    )
    monkeypatch.setattr(dp_tp_mesh.torch.compiler, "is_compiling", lambda: True)

    with pytest.raises(RuntimeError, match="before torch.compile tracing"):
        dp_tp_mesh.build_dp_tp_mesh()
    cached = _fake_2d_mesh(tuple(range(8)), (2, 4))
    dp_tp_mesh._MESH_2D_CACHE[(tuple(dp_ranks), tuple(tp_ranks))] = cached
    assert dp_tp_mesh.build_dp_tp_mesh() is cached

    # Same (2, 4) shape, different groups: must miss rather than reuse.
    other_dp, other_tp = [0, 2], [0, 1, 4, 5]
    monkeypatch.setattr(
        dp_tp_mesh.parallel_state, "get_dp_group", lambda: _group(other_dp, 0)
    )
    monkeypatch.setattr(
        dp_tp_mesh.parallel_state, "get_tp_group", lambda: _group(other_tp, 0)
    )
    with pytest.raises(RuntimeError, match="before torch.compile tracing"):
        dp_tp_mesh.build_dp_tp_mesh()
    assert ep_calls == []
