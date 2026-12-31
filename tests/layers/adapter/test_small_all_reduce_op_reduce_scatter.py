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
"""The real reduce-scatter op that `_build_reduce_scatter` registers, on the
host: the function it registers run in TPU interpret mode on 8 CPU devices,
the size torch_tpu gives its output, its fake, and a call exported with a
dynamic batch dimension. tests/layers/adapter/test_small_all_reduce_op.py
covers which calls the bridge hands to the op (with the op mocked);
test_small_all_reduce_op_multichip.py runs the op on 8 TPU workers.
"""

import importlib.util
import json
import os
import subprocess
import sys

import pytest
import torch

from vllm_torchtpu.layers.adapter import small_all_reduce_op as op

pytestmark = pytest.mark.cpu_test

CORES = 8
# The real reduce-scatter op: rows per engine, and the block order of a TPU7x
# host's mesh in device-id order (core i serves EP rank DEVICE_ID_ORDER[i]).
COMBINE_ROWS = (1, 16, 40)
DEVICE_ID_ORDER = (0, 1, 6, 7, 2, 3, 4, 5)
# Eight lanes of 128: the interpreter's cost grows with the bytes moved.
RS_HIDDEN = CORES * 128


def _reduce_scatter_worker():
    """Run as a script on 8 CPU devices: build the reduce-scatter op with
    `_build_reduce_scatter` over an 8-core mesh, run the function it
    registered in TPU interpret mode, size its output as torch_tpu does,
    call its fake, and export a call with a dynamic batch dimension."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax._src.pallas.mosaic.interpret import interpret_pallas_call
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec
    from torch._subclasses.fake_tensor import FakeTensorMode

    from vllm_torchtpu.distributed import sharded_jax_op

    path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "../../kernels/experimental/small_collectives/oracle.py",
    )
    spec = importlib.util.spec_from_file_location("small_collectives_oracle", path)
    assert spec is not None and spec.loader is not None
    oracle = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(oracle)

    mesh = Mesh(np.array(jax.devices()[:CORES]), (op.EP_AXIS_NAME,))
    built = []
    register = torch.library.custom_op

    def capture(name, fn, **kwargs):
        built.append(fn)
        return register(name, fn, **kwargs)

    torch.library.custom_op = capture
    try:
        rs_op = op._build_reduce_scatter(mesh, DEVICE_ID_ORDER)
    finally:
        torch.library.custom_op = register
    (registered,) = built
    sharded = NamedSharding(mesh, PartitionSpec(op.EP_AXIS_NAME))
    rank = jax.device_put(np.arange(CORES, dtype=np.int32), sharded)
    (out_spec,) = registered.output_partition_specs
    result = {}
    for rows in COMBINE_ROWS:
        per_core = oracle.blocks((CORES, CORES * rows, RS_HIDDEN), seed=rows)
        x = jax.device_put(
            jnp.asarray(per_core).reshape(CORES * CORES * rows, RS_HIDDEN), sharded
        )
        pltpu.reset_tpu_interpret_mode_state()
        with pltpu.force_tpu_interpret_mode(pltpu.InterpretParams(detect_races=True)):
            got = np.asarray(registered.jit_fn(x, rank))
        got = got.reshape(CORES, rows, RS_HIDDEN)
        terms = [per_core[:, b * rows : (b + 1) * rows] for b in DEVICE_ID_ORDER]
        result[f"run:{rows}"] = {
            "shape": list(got.shape[1:]),
            "exact": all(
                bool(
                    oracle.within(
                        got[c],
                        oracle.exact_sum(terms[c]),
                        oracle.sum_tolerance(terms[c]),
                    ).all()
                )
                for c in range(CORES)
            ),
            "races": bool(interpret_pallas_call.races.races_found),
        }
        # The size torch_tpu gives this rank's output: the program's global
        # output shape cut by the registered output spec.
        global_out = jax.eval_shape(registered.jit_fn, x, rank)
        result[f"op_out:{rows}"] = list(
            sharded_jax_op.pallas_impl.get_local_shape(global_out.shape, mesh, out_spec)
        )
        with FakeTensorMode():
            fake_out = rs_op(
                torch.empty(CORES * rows, RS_HIDDEN, dtype=torch.bfloat16),
                torch.empty(1, dtype=torch.int32),
            )
        result[f"fake:{rows}"] = list(fake_out.shape)
    x = torch.zeros(CORES * 16, RS_HIDDEN, dtype=torch.bfloat16)
    torch._dynamo.mark_dynamic(x, 0)
    try:
        # mark_dynamic makes export raise if anything specializes the rows.
        graph, _ = torch._dynamo.export(lambda t, r: rs_op(t, r) * 2)(
            x, torch.zeros(1, dtype=torch.int32)
        )
        (output,) = [n for n in graph.graph.nodes if n.op == "output"]
        meta = output.args[0][0].meta
        rows_out = meta.get("val", meta.get("example_value")).shape[0]
        result["export"] = {"dynamic": isinstance(rows_out, torch.SymInt)}
    except Exception as exc:  # noqa: BLE001 - reported to the parent
        result["export"] = {"error": repr(exc)[:2000]}
    print("RESULT " + json.dumps(result))


@pytest.fixture(scope="module")
def real_reduce_scatter():
    """The worker's results; a subprocess, because the host device count
    (XLA_FLAGS) must be set before JAX starts."""
    flags = os.environ.get("XLA_FLAGS", "")
    env = dict(
        os.environ,
        JAX_PLATFORMS="cpu",
        XLA_FLAGS=f"{flags} --xla_force_host_platform_device_count={CORES}"
        " --xla_allow_excess_precision=false",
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
    return json.loads(lines[-1][len("RESULT ") :])


@pytest.mark.parametrize("rows", COMBINE_ROWS)
def test_the_reduce_scatter_op_gives_each_engine_the_sum_of_its_rows(
    real_reduce_scatter, rows
):
    """The function `_build_reduce_scatter` registers, run in TPU interpret
    mode on 8 CPU devices: core i gets the exact sum of block
    DEVICE_ID_ORDER[i], race-free."""
    assert real_reduce_scatter[f"run:{rows}"] == {
        "shape": [rows, RS_HIDDEN],
        "exact": True,
        "races": False,
    }


@pytest.mark.parametrize("rows", COMBINE_ROWS)
def test_the_reduce_scatter_fake_sizes_the_output_as_the_op_does(
    real_reduce_scatter, rows
):
    """The fake's output shape is the one torch_tpu gives this rank's output
    from the registered program and output spec: one engine's rows."""
    assert real_reduce_scatter[f"fake:{rows}"] == [rows, RS_HIDDEN]
    assert real_reduce_scatter[f"op_out:{rows}"] == [rows, RS_HIDDEN]


def test_the_reduce_scatter_fake_keeps_the_dynamic_batch_dimension(
    real_reduce_scatter,
):
    assert real_reduce_scatter["export"] == {"dynamic": True}


if __name__ == "__main__":
    _reduce_scatter_worker()
