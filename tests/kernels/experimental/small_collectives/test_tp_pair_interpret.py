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
"""The small all-reduce over the TP pairs of a (dp, tp) = (4, 2) mesh, on 8
CPU devices, as the TP-pair torch op runs it: through the program and
registration ``small_all_reduce_op._build_tp_all_reduce`` builds.

The checks run this file as a script in a subprocess, because the host device
count (XLA_FLAGS) must be set before JAX starts. The kernel runs in TPU
interpret mode with the race detector, so this checks the DMA and semaphore
protocol and the arithmetic, not Mosaic lowering or TPU timing. The kernel's
peer ids name the tp axis alone and JAX fills in this core's dp index; each
DP row's pairs hold different blocks, so a core addressing another row's
pair would not get its own pair's sum. A block above the kernel's row cap
takes XLA's all-reduce over the same pairs inside the op.
"""

import contextlib
import inspect
import io
import json

import pytest

pytestmark = pytest.mark.cpu_test

DP, TP = 4, 2
HIDDEN = 512


def _worker():
    import jax
    import jax.numpy as jnp
    import numpy as np
    import torch
    from jax._src.pallas.mosaic.interpret import interpret_pallas_call
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh
    from jax.sharding import PartitionSpec as P

    from vllm_torchtpu.distributed.ep_mesh import EP_AXIS_NAME, TP_AXIS_NAME, dp_tp_view
    from vllm_torchtpu.kernels.experimental.small_collectives import all_reduce
    from vllm_torchtpu.layers.adapter import small_all_reduce_op as op

    devices = sorted(jax.devices("cpu"), key=lambda d: d.id)
    assert len(devices) == DP * TP, devices
    ep_mesh = Mesh(np.asarray(devices), (EP_AXIS_NAME,))
    registered = {}

    def record(name, fn, **kwargs):
        registered.update(kwargs, name=name, fn=fn)
        return object()

    # Patched directly: only this subprocess runs it.
    op.sharded_jax_op = record
    op._build_tp_all_reduce(ep_mesh, TP)
    mesh = registered["mesh"]
    view = dp_tp_view(ep_mesh, TP)
    spec = P(mesh.axis_names)
    fake_out = registered["fake"](
        torch.empty(DP * TP * 8, HIDDEN, dtype=torch.bfloat16),
        torch.empty(DP * TP, dtype=torch.int32),
    )
    result = {
        "registration": dict(
            name=registered["name"],
            axes=list(mesh.axis_names),
            view_axes=list(view.axis_names),
            device_ids=[[d.id for d in row] for row in np.asarray(mesh.devices)],
            view_device_ids=[[d.id for d in row] for row in np.asarray(view.devices)],
            in_specs=[str(s) for s in registered["input_partition_specs"]],
            out_spec=str(registered["output_partition_specs"]),
            view_spec=str(P(tuple(view.axis_names))),
            fake_operands=list(inspect.signature(registered["fake"]).parameters),
            fn_operands=list(inspect.signature(registered["fn"]).parameters),
            fake_out=[list(fake_out.shape), str(fake_out.dtype)],
            max_rows=op.MAX_ROWS,
        ),
        "cases": {},
    }
    tp_rank = jnp.asarray([i % TP for i in range(DP * TP)], jnp.int32)

    def run(rows, form):
        rng = np.random.default_rng(rows)
        x = jnp.asarray(rng.standard_normal((DP * TP * rows, HIDDEN)), jnp.bfloat16)
        if form == "op":
            # The op's own program, as _build_tp_all_reduce registered it.
            program = registered["fn"]
        else:

            def body(block, rank):
                return all_reduce.small_all_reduce(
                    block, num_cores=TP, axis=TP_AXIS_NAME, rank=rank, form=form
                )

            program = jax.shard_map(
                body, mesh=mesh, in_specs=(spec, spec), out_specs=spec, check_vma=False
            )
        kernel = "pallas_call" in str(jax.make_jaxpr(program)(x, tp_rank))
        pltpu.reset_tpu_interpret_mode_state()
        with contextlib.redirect_stdout(io.StringIO()):
            out = np.asarray(jax.block_until_ready(jax.jit(program)(x, tp_rank)))
        # The detector's state exists only once an interpreted kernel ran.
        detector = interpret_pallas_call.races
        blocks = np.asarray(x.astype(jnp.float32)).reshape(DP * TP, rows, HIDDEN)
        # One rounding of the exact f32 sum of the pair's two bf16 blocks.
        want = np.stack(
            [
                np.asarray(
                    jnp.asarray(
                        blocks[TP * (i // TP)] + blocks[TP * (i // TP) + 1]
                    ).astype(jnp.bfloat16)
                )
                for i in range(DP * TP)
            ]
        )
        got = out.reshape(DP * TP, rows, HIDDEN)
        return dict(
            kernel=kernel,
            races_checked=detector is not None,
            races_found=bool(detector is not None and detector.races_found),
            exact=bool(np.array_equal(got.view(np.uint16), want.view(np.uint16))),
        )

    # The op's program at and under the kernel's row cap, one block above it,
    # and the kernel alone in its default form.
    for rows, form in ((8, "op"), (16, "op"), (128, "op"), (136, "op"), (8, None)):
        result["cases"][f"{rows}:{form}"] = run(rows, form)

    print("RESULT " + json.dumps(result))


@pytest.fixture(scope="module")
def on_8_devices():
    # Imported here: this file also runs as the child's script, whose path
    # does not hold the repository root.
    from tests.kernels.experimental.interpret_subprocess import run_on_cpu_devices

    return run_on_cpu_devices(__file__, DP * TP)


def test_the_tp_pair_op_registers_its_program_on_the_mesh_view(on_8_devices):
    """_build_tp_all_reduce registers its program on the (dp, tp) view of the
    EP mesh, both operands and the output split over the view's two axes, and
    a fake that takes the program's operands and keeps the block's shape."""
    reg = on_8_devices["registration"]
    assert reg["name"] == "pallas::small_all_reduce_tp"
    assert reg["axes"] == reg["view_axes"]
    assert reg["device_ids"] == reg["view_device_ids"]
    assert reg["in_specs"] == [reg["view_spec"]] * 2
    assert reg["out_spec"] == reg["view_spec"]
    assert reg["fake_operands"] == reg["fn_operands"] == ["x", "rank"]
    assert reg["fake_out"] == [[DP * TP * 8, HIDDEN], "torch.bfloat16"]
    assert reg["max_rows"] == 128


@pytest.mark.parametrize("case", ["8:op", "16:op", "128:op", "136:op", "8:None"])
def test_tp_pair_all_reduce_is_the_pair_sum(on_8_devices, case):
    """Each core ends with its pair's sum: through the op's program, by the
    kernel up to the 128-row cap and by XLA's all-reduce above it, and by the
    kernel alone in its default form."""
    got = on_8_devices["cases"][case]
    assert got["kernel"] is (case != "136:op"), got
    # The race detector ran wherever the kernel did, and found nothing.
    assert got["races_checked"] is got["kernel"], got
    assert not got["races_found"], got
    assert got["exact"], got


if __name__ == "__main__":
    from jax.experimental.pallas import tpu as pltpu

    with pltpu.force_tpu_interpret_mode(pltpu.InterpretParams(detect_races=True)):
        _worker()
