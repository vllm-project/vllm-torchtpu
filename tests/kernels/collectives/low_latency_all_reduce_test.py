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
"""low_latency_all_reduce: admission, and its one-shot (every row and each
fold), two-shot and psum paths on 4 CPU devices in TPU interpret mode with the
race detector (DMA and semaphore protocol and arithmetic, not Mosaic lowering
or timing), run as a script in a subprocess because the host device count must
be set before JAX starts."""

import contextlib
import io
import json
import os
import subprocess
import sys

import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.collectives import low_latency_all_reduce as kernel

N_RANKS = 4
# (rows, valid, padded) per case, and the path it takes; the one-shot kernel
# reads valid only when padded is its row count.
CASES = (
    (16, 16, 16, "one_shot"),
    (16, 4, 16, "one_shot"),  # fold 4
    (16, 1, 16, "one_shot"),
    (16, 0, 16, "one_shot"),
    (16, 8, 16, "one_shot"),  # fold 2
    (16, 5, 16, "one_shot"),
    (16, 9, 16, "one_shot"),  # every row
    (16, 4, 32, "one_shot"),  # not this partial's rows: every row
    (32, 32, 32, "two_shot"),
    (64, 4, 64, "two_shot"),
    (128, 128, 128, "psum"),
)
# Two lane blocks per rank in the two-shot kernel's column chunks.
HIDDEN = 1024


@pytest.mark.parametrize(
    "n,m,h,dtype,want",
    [
        (4, 16, 2048, jnp.bfloat16, True),
        (8, 16, 7168, jnp.bfloat16, True),
        (4, 32, 2048, jnp.bfloat16, False),  # above ONE_SHOT_MAX_ROWS
        (4, 8, 2048, jnp.bfloat16, False),  # not a whole bf16 row tile
        (4, 16, 2000, jnp.bfloat16, False),  # not lane-aligned
        (4, 16, 32768, jnp.bfloat16, True),  # no room for the fold scratch
        (4, 16, 32768 + 128, jnp.bfloat16, False),  # receive scratch over 4 MiB
        (4, 16, 2048, jnp.float32, False),
        (1, 16, 2048, jnp.bfloat16, False),
    ],
)
def test_supported(n, m, h, dtype, want):
    assert kernel.supported(n, m, h, dtype) is want


@pytest.mark.parametrize(
    "h,want",
    [
        (2048, (4, 2)),
        (1024, (4, 2)),
        (256, (2,)),
        (128, ()),
        (16384, (4, 2)),
        (32768, ()),
    ],
)
def test_folds(h, want):
    assert kernel._folds(4, 16, h, jnp.bfloat16) == want


def test_fold_factors_need_the_one_shot_kernel():
    assert kernel.fold_factors(4, 16, 2048, jnp.bfloat16) == (4, 2)
    assert kernel.fold_factors(4, 16, 2880, jnp.bfloat16) == ()  # not lane-aligned
    assert kernel.fold_factors(4, 64, 2048, jnp.bfloat16) == ()  # two-shot rows


def test_interpret_on_four_devices():
    env = dict(
        os.environ,
        JAX_PLATFORMS="cpu",
        XLA_FLAGS=f"{os.environ.get('XLA_FLAGS', '')} "
        f"--xla_force_host_platform_device_count={N_RANKS}",
    )
    proc = subprocess.run(
        [sys.executable, __file__],
        env=env,
        capture_output=True,
        text=True,
        timeout=540,
    )
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("RESULT ")]
    assert proc.returncode == 0 and lines, proc.stdout[-3000:] + proc.stderr[-3000:]
    result = json.loads(lines[-1][len("RESULT ") :])
    for rows, valid, padded, path in CASES:
        case = result[f"{rows}-{valid}-{padded}"]
        assert case["exact"], (rows, valid, padded, case)
        assert case["ranks_identical"], (rows, valid, padded, case)
        assert not case["races"], (rows, valid, padded, case)
        assert case["path"] == path, (rows, valid, padded, case)


def _worker():
    import functools

    import jax
    from jax._src.pallas.mosaic import tpu_info
    from jax._src.pallas.mosaic.interpret import interpret_pallas_call
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh
    from jax.sharding import PartitionSpec as P

    def tpu7x():
        return pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)

    # The two-shot kernel sizes its VMEM from the chip.
    pltpu.get_tpu_info = tpu_info.get_tpu_info = tpu7x
    one_shot, two_shot = [], []
    build_one, build_two = kernel.one_shot_all_reduce, kernel._two_shot

    def count_one(n, m, h, dtype):
        one_shot.append(m)
        return build_one(n, m, h, dtype)

    def count_two(n, m, h, dtype):
        call = build_two(n, m, h, dtype)
        if call is not None:
            two_shot.append(m)
        return call

    kernel.one_shot_all_reduce, kernel._two_shot = count_one, count_two
    mesh = Mesh(np.asarray(jax.devices()[:N_RANKS]), ("x",))
    body = functools.partial(kernel.all_reduce, axis="x", n=N_RANKS)
    run = jax.jit(
        jax.shard_map(
            body,
            mesh=mesh,
            in_specs=(P("x"), P("x"), P("x")),
            out_specs=P("x"),
            check_vma=False,
        )
    )
    rank = jnp.arange(N_RANKS, dtype=jnp.int32)
    result = {}
    for rows, valid, padded, _ in CASES:
        # Integer partials: every partial and full sum is exact in bf16, and a
        # partial landing in the wrong slot, row or column block changes the
        # sum.
        d = np.arange(N_RANKS)[:, None, None]
        r = np.arange(rows)[None, :, None]
        c = np.arange(HIDDEN)[None, None, :] // 128
        parts = (((d + 1) * 3 + r * 5 + c * 7) % 11 - 5).astype(np.float32)
        x = jnp.asarray(parts.reshape(N_RANKS * rows, HIDDEN), jnp.bfloat16)
        counts = jnp.full((N_RANKS,), (padded << 16) | valid, jnp.int32)
        pltpu.reset_tpu_interpret_mode_state()
        with contextlib.redirect_stdout(io.StringIO()):
            # Twice: the second call reuses the barrier semaphore.
            run(x, rank, counts)
            out = np.asarray(jax.block_until_ready(run(x, rank, counts)), np.float32)
        out = out.reshape(N_RANKS, rows, HIDDEN)
        want = parts.sum(0)
        folded = rows in one_shot and padded == rows and valid <= rows // 2
        if folded:
            # A fold sends the valid rows only; the rest come out +0.
            want[valid:] = 0
        result[f"{rows}-{valid}-{padded}"] = {
            "exact": bool(np.array_equal(out[0], want)),
            "ranks_identical": all(
                np.array_equal(out[0], out[i]) for i in range(N_RANKS)
            ),
            # None when no Pallas call ran (the psum path).
            "races": bool(getattr(interpret_pallas_call.races, "races_found", False)),
            # The builders run once per traced row count.
            "path": "one_shot"
            if rows in one_shot
            else "two_shot"
            if rows in two_shot
            else "psum",
        }
    print("RESULT " + json.dumps(result))


if __name__ == "__main__":
    from jax.experimental.pallas import tpu as pltpu

    # Around everything: pallas_call reads the mode when it is built.
    with pltpu.force_tpu_interpret_mode(
        pltpu.InterpretParams(detect_races=True, on_race="warn")
    ):
        _worker()
