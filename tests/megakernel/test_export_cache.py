# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The megakernel export cache keys ops on their operands' shapes, Tensor[]
operands (the decode program's weights and pool banks) included."""

import pathlib
import types

import pytest
import torch

from vllm_torchtpu.megakernel import export_cache

pytestmark = pytest.mark.cpu_test


def _op():
    """What the cache reads of a registered op (torch_tpu's JaxCallable)."""
    return types.SimpleNamespace(
        name="pallas::dsv41_decode_b1_l40_tp",
        static_argnums=(),
        mesh=None,
        input_partition_specs=("x",) * 5,
        output_partition_specs=("x",) * 4,
        donate_argnums=[3, 4],
    )


def _args(bank_rows=1024, weights=3):
    """The decode op's operands: the packed vector, the carry, and the
    weights, pool banks and scale banks as lists."""
    return (
        torch.zeros((1, 1, 100), dtype=torch.int32),
        torch.zeros((1, 64), dtype=torch.int32),
        [torch.zeros((1, 8, 128), dtype=torch.bfloat16) for _ in range(weights)],
        [torch.zeros((1, bank_rows, 128), dtype=torch.int32)],
        [torch.zeros((1, bank_rows), dtype=torch.float32)],
    )


def test_list_operands_enter_the_key():
    cache = export_cache._ExportCache(pathlib.Path("/nonexistent"), "spec")
    path = cache._path(_op(), _args(), {}, rank=0)
    assert path.name.startswith("pallas__dsv41_decode")
    assert cache._path(_op(), _args(), {}, rank=0) == path
    assert cache._path(_op(), _args(bank_rows=2048), {}, rank=0) != path
    assert cache._path(_op(), _args(weights=4), {}, rank=0) != path


def test_rank_invariant_ops_share_one_entry(monkeypatch, tmp_path):
    """The workers of a rank-invariant op read and write one entry, so a
    module exported by one worker serves the others."""
    import vllm.envs as vllm_envs

    monkeypatch.setattr(vllm_envs, "is_set", lambda name: True)
    monkeypatch.setattr(vllm_envs, "VLLM_XLA_CACHE_PATH", str(tmp_path), raising=False)

    class Op:  # the parts of torch_tpu's JaxCallable the hook touches
        def exported(self, *args, **kwargs):
            return None

    def cached(rank_invariant):
        op = Op()
        export_cache.hook("spec", rank_invariant)(op)
        return op._export_cache

    for rank_invariant, shared in ((True, True), (False, False)):
        cache = cached(rank_invariant)
        paths = set()
        for rank in (0, 3):
            monkeypatch.setattr(export_cache, "_process_rank", lambda rank=rank: rank)
            paths.add(cache._path(_op(), _args(), {}))
        assert (len(paths) == 1) == shared
