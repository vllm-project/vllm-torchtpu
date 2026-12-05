# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The prefill engine's window tables as the op takes them: packed into two
int32 uploads on the host, unpacked inside the op (CPU)."""

import numpy as np
import pytest

pytestmark = pytest.mark.cpu_test


def test_window_tables_packed_into_two_uploads_come_back_whole():
    """The prefill op's table operands: the replicated tables in one int32
    buffer, every rank's blocks of the ranked tables in another; unpacked in
    the op (global view, ranked rows over the ranks in order) they equal the
    host tables bit for bit (FP32 tables through their bits)."""
    import jax
    from jax.sharding import Mesh, NamedSharding
    from jax.sharding import PartitionSpec as P

    from vllm_torchtpu.megakernel.deepseek_v41 import prefill_engine as pe

    rng = np.random.default_rng(3)
    ranks = 8
    tables = {
        "ids": rng.integers(-1, 1000, 2048).astype(np.int32),
        "rope_swa": rng.standard_normal((2048, 64)).astype(np.float32),
        "meta": rng.integers(0, 99, (ranks, 37)).astype(np.int32),
        "desc": rng.integers(0, 9, 80).astype(np.int32),
        "valid": np.array([2000], np.int32),
    }
    ranked, replicated = ["ids", "meta", "rope_swa"], ["desc", "valid"]
    rep_layout = pe.table_layout(tables, replicated)
    rank_layout = pe.table_layout(tables, ranked, ranks)
    with pytest.raises(ValueError, match="4-byte"):
        pe.table_layout({"x": np.zeros(3, np.int64)}, ["x"])
    rep = pe.pack_tables(tables, rep_layout)
    blocks = [pe.pack_tables(tables, rank_layout, r) for r in range(ranks)]
    np.testing.assert_array_equal(
        pe.unpack_tables(rep, rep_layout)["desc"], tables["desc"]
    )
    devices = np.asarray(jax.devices()[:ranks])
    if devices.size < ranks:
        pytest.skip(
            "needs 8 devices (XLA_FLAGS=--xla_force_host_platform_device_count=8)"
        )
    mesh = Mesh(devices, ("x",))
    buf = jax.device_put(np.concatenate(blocks), NamedSharding(mesh, P("x")))
    got = jax.jit(lambda b: pe.unpack_tables(b, rank_layout, ranks))(buf)
    for name in ranked:
        value = np.asarray(got[name])
        assert value.dtype == tables[name].dtype
        np.testing.assert_array_equal(value.view(np.uint8), tables[name].view(np.uint8))
