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
"""Owned-row embedding lookup against the reduce-scatter lookup it replaces,
and the reduce-scatter it keeps above its token bound.

The cases need 8 devices. Off TPU they run on 8 CPU devices in a child process
(the host device count is fixed when JAX starts) and move whole regions, since
XLA:CPU has no ragged all-to-all; the TPU test runs the ragged exchange.
"""

import json
import os
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.layers.core.dp_vocab_embedding import (
    DP_AXIS,
    TP_AXIS,
    owned_rows_lookup,
)

HIDDEN = 256
NUM_DEVICES = 8
# Rows per rank of the bitwise cases.
EP_ROWS = 24
# (dp, tp), tokens per engine and dtypes of the bitwise cases.
LAYOUTS = ((2, 4), (4, 2), (8, 1))
TOKENS = (1, 23, 92)
DTYPES = ("bfloat16", "float32")
_DEVICE_COUNT_FLAG = "--xla_force_host_platform_device_count"
CHILD_TIMEOUT_S = 540


def _mesh(dp_size, tp_size):
    devices = jax.devices()[: dp_size * tp_size]
    return Mesh(np.asarray(devices).reshape(dp_size, tp_size), (DP_AXIS, TP_AXIS))


def _shards(table, mesh):
    """Rank dp_rank * tp + tp_rank's rows of `table`, and its first row."""
    dp_size, tp_size = mesh.shape[DP_AXIS], mesh.shape[TP_AXIS]
    rows = table.shape[0] // (dp_size * tp_size)
    shards = table.reshape(dp_size, tp_size, rows, -1)
    starts = jnp.arange(dp_size * tp_size, dtype=jnp.int32) * rows
    return shards, starts.reshape(dp_size, tp_size, 1)


def _reduce_scatter_lookup(ids, table, mesh, vocab_size):
    """The torch lookup's arithmetic: each rank looks up every engine's ids in
    its rows (ids outside them or the vocabulary give zeros), reduce-scatters
    over DP, then all-reduces over TP."""
    shards, starts = _shards(table, mesh)
    rows, tp_size = shards.shape[2], mesh.shape[TP_AXIS]
    spec = P(DP_AXIS, TP_AXIS)

    def body(i, t, s):
        i, t, s = i[0, 0], t[0, 0], s[0, 0]
        all_ids = jax.lax.all_gather(i, DP_AXIS)
        local = all_ids - s[0]
        owned = (local >= 0) & (local < rows) & (all_ids < vocab_size)
        out = jnp.take(t, jnp.where(owned, local, 0), axis=0)
        out = jnp.where(owned[..., None], out, jnp.zeros((), t.dtype))
        out = jax.lax.psum_scatter(out, DP_AXIS, scatter_dimension=0)
        if tp_size > 1:
            out = jax.lax.psum(out, TP_AXIS)
        return out[None, None]

    mapped = jax.shard_map(
        body, mesh=mesh, in_specs=(spec,) * 3, out_specs=spec, check_vma=False
    )
    return jax.jit(mapped)(ids, shards, starts)


def _owned_rows(ids, table, mesh, vocab_size, ragged, max_tokens):
    shards, starts = _shards(table, mesh)
    return jax.jit(
        lambda i, t, s: owned_rows_lookup(
            i,
            t,
            s,
            mesh=mesh,
            vocab_size=vocab_size,
            max_tokens=max_tokens,
            ragged=ragged,
        )
    )(ids, shards, starts)


def _table(rows, dtype, seed):
    rng = np.random.default_rng(seed)
    table = rng.standard_normal((rows, HIDDEN)).astype(np.float32)
    # Signed zeros and exact powers of two: the sums with +0.0 must agree.
    table[3, :8] = -0.0
    table[rows - 1, :8] = 2.0**-20
    return jnp.asarray(table).astype(dtype)


def _engine_ids(per_engine, tp_size):
    """[dp, T] ids -> [dp, tp, T]: an engine's TP ranks hold the same ids."""
    dp_size, tokens = per_engine.shape
    return jnp.asarray(np.broadcast_to(per_engine[:, None], (dp_size, tp_size, tokens)))


def _bits(x):
    x = np.asarray(x)
    return x.view({2: np.uint16, 4: np.uint32}[x.dtype.itemsize])


def _matches(got, want, tp_size):
    """Bitwise at TP > 1; at TP = 1 the reduce-scatter's +0.0 terms turn -0.0
    into +0.0, which the owned rows keep."""
    if got.shape != want.shape:
        return False
    if tp_size > 1:
        return bool(np.array_equal(_bits(got), _bits(want)))
    return bool(
        np.array_equal(np.asarray(got, np.float32), np.asarray(want, np.float32))
    )


def _results(ragged):
    """Every case on this process's first 8 devices."""
    results = {}
    for dp_size, tp_size in LAYOUTS:
        mesh = _mesh(dp_size, tp_size)
        vocab = EP_ROWS * dp_size * tp_size
        for dtype in DTYPES:
            table = _table(vocab, jnp.dtype(dtype), seed=dp_size * 10 + tp_size)
            for tokens in TOKENS:
                rng = np.random.default_rng(tokens)
                per_engine = rng.integers(0, vocab, size=(dp_size, tokens))
                # Shard edges, the signed-zero row, the last row, and repeats.
                edges = [0, 3, EP_ROWS - 1, EP_ROWS, 2 * EP_ROWS - 1, vocab - 1]
                for d in range(dp_size):
                    for k, e in enumerate(edges[: min(tokens, len(edges))]):
                        per_engine[d, (k * 7 + d) % tokens] = e
                ids = _engine_ids(per_engine.astype(np.int32), tp_size)
                want = _reduce_scatter_lookup(ids, table, mesh, vocab)
                got = _owned_rows(ids, table, mesh, vocab, ragged, tokens)
                rows_of_ids = np.asarray(table)[per_engine]
                if tp_size == 1:
                    # Bitwise: the owned rows keep row 3's -0.0, which the
                    # reduce-scatter turns into +0.0.
                    rows_ok = np.array_equal(_bits(got[:, 0]), _bits(rows_of_ids))
                else:
                    rows_ok = np.array_equal(
                        np.asarray(got[:, 0], np.float32),
                        np.asarray(rows_of_ids, np.float32),
                    )
                case = f"{dp_size}x{tp_size}:{dtype}:{tokens}"
                results[case] = _matches(got, want, tp_size) and bool(rows_ok)
                # One token above the bound: the reduce-scatter, bitwise.
                rs = _owned_rows(ids, table, mesh, vocab, ragged, tokens - 1)
                results[f"{case}:above_bound"] = bool(
                    np.array_equal(_bits(rs), _bits(want))
                )
    # Most tokens of every engine owned by one rank (repeated ids), and ids
    # outside a 120-row vocabulary (-1, and padding rows 120-127 of rank 7)
    # ahead of valid rows of rank 7: zeros for those, rows for the rest. Engine
    # 0 also looks up row 17 of rank (0, 1), which its -1 would read without
    # the ids >= 0 check.
    mesh = _mesh(4, 2)
    table = _table(8 * 16, jnp.bfloat16, seed=11)
    per_engine = np.full((4, 9), 5 * 16 + 3, np.int32)
    per_engine[:, 0] = -1
    per_engine[0, 3] = 17
    per_engine[1, 4], per_engine[1, 6] = 120, 118
    per_engine[2, 2], per_engine[2, 8] = 127, 119
    per_engine[3, 5] = 112
    ids = _engine_ids(per_engine, 2)
    want = _reduce_scatter_lookup(ids, table, mesh, 120)
    got = _owned_rows(ids, table, mesh, 120, ragged, 9)
    outside = np.asarray(got, np.float32)[:, 0][(per_engine < 0) | (per_engine >= 120)]
    results["one_owner_and_outside_ids"] = _matches(got, want, 2) and not outside.any()
    # A 100-row vocabulary over 128 rows: rank 6 holds the last 4 valid rows
    # (96-99) and rank 7 only padding rows (112-127), as in vLLM's tail shards.
    table = _table(8 * 16, jnp.bfloat16, seed=13)
    per_engine = np.asarray(
        [[96, 99, 112, 3], [127, 98, 0, 97], [99, 99, 100, 111], [15, 96, 120, 97]],
        np.int32,
    )
    ids = _engine_ids(per_engine, 2)
    want = _reduce_scatter_lookup(ids, table, mesh, 100)
    got = _owned_rows(ids, table, mesh, 100, ragged, 4)
    outside = np.asarray(got, np.float32)[:, 0][per_engine >= 100]
    results["padding_only_tail_shard"] = _matches(got, want, 2) and not outside.any()
    return results


@pytest.fixture(scope="module")
def dense_on_cpu():
    """`_results(ragged=False)` on 8 CPU devices, in a child process."""
    flags = [
        f
        for f in os.environ.get("XLA_FLAGS", "").split()
        if not f.startswith(_DEVICE_COUNT_FLAG)
    ]
    env = dict(
        os.environ,
        JAX_PLATFORMS="cpu",
        XLA_FLAGS=" ".join([*flags, f"{_DEVICE_COUNT_FLAG}={NUM_DEVICES}"]),
    )
    proc = subprocess.run(
        [sys.executable, __file__],
        env=env,
        capture_output=True,
        text=True,
        timeout=CHILD_TIMEOUT_S,
    )
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("RESULT ")]
    assert proc.returncode == 0 and lines, proc.stdout[-3000:] + proc.stderr[-3000:]
    return json.loads(lines[-1][len("RESULT ") :])


def _check(results):
    failed = [case for case, ok in results.items() if not ok]
    assert results and not failed, failed


def test_owned_rows_match_the_reduce_scatter_lookup(dense_on_cpu):
    _check(dense_on_cpu)


@pytest.mark.tpu_test
@pytest.mark.multichip
def test_ragged_owned_rows_match_the_reduce_scatter_lookup_on_tpu():
    if jax.devices()[0].platform != "tpu" or len(jax.devices()) < NUM_DEVICES:
        pytest.skip(f"needs {NUM_DEVICES} TPU devices")
    _check(_results(ragged=True))


if __name__ == "__main__":
    print("RESULT " + json.dumps(_results(ragged=False)))
