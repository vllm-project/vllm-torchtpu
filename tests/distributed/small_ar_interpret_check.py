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
"""Pallas TPU-interpret check for ``small_all_reduce`` on host CPU devices.

Run in a fresh process because XLA fixes the host device count at JAX init:
  JAX_PLATFORMS=cpu python3 small_ar_interpret_check.py --cores 16
Prints one JSON line per ``(form, rows)`` and exits non-zero on mismatch.
"""

from __future__ import annotations

import argparse
import functools
import json
import os
import sys


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cores", type=int, default=16)
    parser.add_argument("--forms", default="oneshot,hier_2stage")
    parser.add_argument("--rows", default="1,9,18")
    parser.add_argument("--hidden", type=int, default=8192)
    args = parser.parse_args()

    os.environ["XLA_FLAGS"] = (
        os.environ.get("XLA_FLAGS", "")
        + f" --xla_force_host_platform_device_count={args.cores}"
    )
    os.environ.setdefault("JAX_PLATFORMS", "cpu")

    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, PartitionSpec

    pl.pallas_call = functools.partial(
        pl.pallas_call, interpret=pltpu.InterpretParams()
    )
    from vllm_torchtpu.kernels.collectives import small_all_reduce as ar

    num_cores = args.cores
    devices = sorted(jax.devices(), key=lambda d: d.id)[:num_cores]
    assert len(devices) == num_cores, len(devices)
    mesh = Mesh(np.asarray(devices), ("d",))
    x_spec = PartitionSpec("d", None)
    rank_spec = PartitionSpec("d")
    ok = True
    for form_name in args.forms.split(","):
        form = ar.AllReduceForm(form_name)
        for rows in [int(r) for r in args.rows.split(",")]:
            rng = np.random.default_rng(rows * 131 + len(form_name))
            host = rng.standard_normal((num_cores, rows, args.hidden)).astype(
                np.float32
            )
            blocks = jnp.asarray(host, jnp.bfloat16)
            x = blocks.reshape(num_cores * rows, args.hidden)
            ranks = jnp.arange(num_cores, dtype=jnp.int32)

            def body(block, rank, form=form):
                return ar.small_all_reduce(
                    block, rank, num_cores=num_cores, axis="d", form=form
                )

            fn = jax.jit(
                jax.shard_map(
                    body,
                    mesh=mesh,
                    in_specs=(x_spec, rank_spec),
                    out_specs=x_spec,
                    check_vma=False,
                )
            )
            y1 = np.asarray(fn(x, ranks), np.float32).reshape(num_cores, rows, -1)
            y2 = np.asarray(fn(x, ranks), np.float32).reshape(num_cores, rows, -1)
            exact = np.sum(np.asarray(blocks, np.float32), axis=0)
            ref = np.asarray(jnp.asarray(exact, jnp.bfloat16), np.float32)
            same_all = all(np.array_equal(y1[0], y1[k]) for k in range(num_cores))
            deterministic = bool(np.array_equal(y1, y2))
            max_abs_ref = float(np.max(np.abs(y1[0] - ref)))
            err = y1[0] - exact
            snr = float(
                10 * np.log10(np.sum(exact * exact) / max(np.sum(err * err), 1e-30))
            )
            # hier_2stage rounds the intra-chip partial sum to bf16 before
            # inter-chip transfer; allow a few bf16 ULPs against the fp32 sum.
            good = same_all and deterministic and max_abs_ref <= 0.5 and snr > 40.0
            ok &= good
            print(
                json.dumps(
                    {
                        "form": form.value,
                        "rows": rows,
                        "cores": num_cores,
                        "same_all_cores": same_all,
                        "det": deterministic,
                        "max_abs_vs_f32_ref": max_abs_ref,
                        "snr_db": round(snr, 2),
                        "ok": good,
                    }
                ),
                flush=True,
            )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
