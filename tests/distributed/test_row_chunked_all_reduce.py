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
"""Tests for reducing an all-reduce in row chunks beside its consumer."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.distributed import row_chunked_all_reduce as rc

ROWS, HIDDEN = 1024, 128
ROW_BYTES = HIDDEN * 2


def _set_threshold(monkeypatch, threshold):
    args = "--xla_tpu_use_dynamic_smem_negotiation=true"
    if threshold is not None:
        args += f" {rc.SC_ALL_REDUCE_OFFLOAD_FLAG}={threshold}"
    monkeypatch.setenv("LIBTPU_INIT_ARGS", args)


@pytest.mark.parametrize(
    "threshold, rows, chunks",
    [
        (None, ROWS, 1),
        # tpu7x's default keeps an [8192, 4096] bf16 all-reduce whole ...
        (64 << 20, 8192, 1),
        # ... and 16 MiB splits it in 4, each chunk still offloaded.
        (16 << 20, 8192, 4),
        (32 << 20, 8192, 2),
        (8 << 20, 8192, 8),
        (4 << 20, 8192, 8),  # at most MAX_ROW_CHUNKS
        (16 << 20, 4096, 2),
        (16 << 20, 2048, 1),
        # Chunks fill whole 256-row seam blocks: 4 x 3200 would not.
        (16 << 20, 12800, 2),
        (16 << 20, 32, 1),  # decode
    ],
)
def test_row_chunks(monkeypatch, threshold, rows, chunks):
    _set_threshold(monkeypatch, threshold)
    assert rc.row_chunks(rows, 4096 * 2) == chunks


def test_row_chunks_split_rows_evenly(monkeypatch):
    _set_threshold(monkeypatch, 1)
    assert rc.row_chunks(4096, 2) == 8
    assert rc.row_chunks(3072, 2) == 4
    assert rc.row_chunks(12800, 2) == 2
    assert rc.row_chunks(768, 2) == 1


def test_last_threshold_flag_wins(monkeypatch):
    monkeypatch.setenv(
        "LIBTPU_INIT_ARGS",
        f"{rc.SC_ALL_REDUCE_OFFLOAD_FLAG}=1 {rc.SC_ALL_REDUCE_OFFLOAD_FLAG}=7",
    )
    assert rc.sc_all_reduce_offload_min_bytes() == 7


def _consumer(x, residual, scale):
    # Row-wise, two token-major outputs of different widths and dtypes.
    out = x.astype(jnp.float32) * scale + residual
    return out, (x[:, :8] * scale[:, :1].astype(x.dtype)).astype(jnp.bfloat16)


def _run(chunked: bool, x, residual, scale):
    """The consumer's outputs, and with `chunked` the carry (a running sum of
    the first output over the chunks) and that sum computed whole."""
    mesh = Mesh(np.array(jax.devices()[:1]), ("tp",))

    def per_rank(x, residual, scale):
        if not chunked:
            return _consumer(jax.lax.psum(x, "tp"), residual, scale)

        def consumer(k, n, x, residual, scale, total):
            outs = _consumer(x, residual, scale)
            return outs, total + outs[0].sum()

        outs, total = rc.all_reduce_rows_then(
            x, "tp", consumer, residual, scale, carry=jnp.float32(0)
        )
        whole = _consumer(jax.lax.psum(x, "tp"), residual, scale)[0].sum()
        return (*outs, total[None], whole[None])

    body = jax.shard_map(
        per_rank,
        mesh=mesh,
        in_specs=(P("tp"),) * 3,
        out_specs=(P("tp"),) * (4 if chunked else 2),
        check_vma=False,
    )
    return jax.jit(body)(x, residual, scale)


@pytest.mark.parametrize(
    "threshold", [None, ROWS * ROW_BYTES // 2, ROWS * ROW_BYTES // 4]
)
def test_all_reduce_rows_then_matches_whole(monkeypatch, threshold):
    _set_threshold(monkeypatch, threshold)
    rng = np.random.default_rng(0)
    x = jnp.asarray(rng.standard_normal((ROWS, HIDDEN)), jnp.bfloat16)
    residual = jnp.asarray(rng.standard_normal((ROWS, HIDDEN)), jnp.float32)
    scale = jnp.asarray(rng.standard_normal((ROWS, HIDDEN)), jnp.float32)
    whole = _run(False, x, residual, scale)
    *chunked, total, total_whole = _run(True, x, residual, scale)
    for a, b in zip(whole, chunked, strict=True):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    # The carry visits every chunk once (summed in another order).
    np.testing.assert_allclose(np.asarray(total), np.asarray(total_whole), rtol=1e-4)


def test_all_reduce_rows_then_keeps_row_order(monkeypatch):
    # A consumer that depends on its row position catches chunks put back in
    # the wrong order.
    _set_threshold(monkeypatch, ROWS * ROW_BYTES // 4)
    x = jnp.ones((ROWS, HIDDEN), jnp.bfloat16)
    rows = jnp.arange(ROWS, dtype=jnp.float32)[:, None]
    out, *_ = _run(
        True, x, jnp.broadcast_to(rows, (ROWS, HIDDEN)), jnp.ones((ROWS, HIDDEN))
    )
    np.testing.assert_array_equal(np.asarray(out)[:, 0], np.arange(ROWS) + 1.0)


@pytest.mark.parametrize("chunks", [1, 2, 4])
def test_project_in_row_chunks_matches_whole(chunks):
    import torch

    x = torch.randn(64, 32, generator=torch.Generator().manual_seed(0))
    weight = torch.randn(32, 16, generator=torch.Generator().manual_seed(1))

    def project(rows):
        return rows @ weight

    torch.testing.assert_close(
        rc.project_in_row_chunks(project, x, chunks), project(x), rtol=0, atol=0
    )


@pytest.mark.parametrize("rows, chunks", [(64, 1), (64, 2), (64, 8), (6, 4)])
def test_project_rows_into_one_buffer_matches_whole(rows, chunks):
    import torch

    x = torch.randn(rows, 32, generator=torch.Generator().manual_seed(0))
    weight = torch.randn(32, 16, generator=torch.Generator().manual_seed(1))

    def project(part):
        return part @ weight

    torch.testing.assert_close(
        rc.project_rows_into_one_buffer(project, x, chunks),
        project(x),
        rtol=0,
        atol=0,
    )


@pytest.mark.parametrize("chunks", [2, 4, 8])
def test_project_rows_into_one_buffer_overwrites_every_row(chunks):
    import torch

    x = torch.randn(64, 32, generator=torch.Generator().manual_seed(0))
    weight = torch.randn(32, 16, generator=torch.Generator().manual_seed(1))

    def project(part):
        return part @ weight

    def nan_rows(first, repeats):
        return torch.full((repeats * first.shape[0], *first.shape[1:]), torch.nan)

    torch.testing.assert_close(
        rc.project_rows_into_one_buffer(project, x, chunks, nan_rows),
        project(x),
        rtol=0,
        atol=0,
    )


def test_project_rows_into_one_buffer_needs_equal_chunks_for_new_rows():
    import torch

    def nan_rows(first, repeats):
        return torch.full((repeats * first.shape[0], *first.shape[1:]), torch.nan)

    with pytest.raises(ValueError, match="equal chunks"):
        rc.project_rows_into_one_buffer(lambda p: p, torch.zeros(6, 4), 4, nan_rows)
