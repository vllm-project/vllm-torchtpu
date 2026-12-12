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
"""Register a torch custom op backed by a multi-device JAX/Pallas function.

``torch.tpu.pallas.jax_op`` takes the same ``mesh``,
``input_partition_specs`` and ``output_partition_specs``, and its
``JaxCallable`` sizes each output from them in the same way, but it builds the
function's ``jax.jit`` without ``out_shardings`` (in torch_tpu's
``custom_jax_kernel``), so the program it exports leaves each result's
sharding unannotated. This helper gives the jit the outputs' real shardings,
so the exported program says that each result is sharded as
``output_partition_specs`` says, and it takes the op's fake from the caller.
It builds ``JaxCallable`` from private ``torch_tpu._internal`` helpers to do
so; ``tests/distributed/test_sharded_jax_op.py`` names any of them that a
torch_tpu update removes or changes.
"""

import inspect
from collections.abc import Callable, Sequence
from typing import Any, cast

import jax
import torch
from jax.sharding import NamedSharding, PartitionSpec
from torch_tpu._internal.pallas import pallas as pallas_impl


def sharded_jax_op(
    name: str,
    fn: Callable[..., object],
    *,
    mesh: jax.sharding.Mesh,
    input_partition_specs: Sequence[PartitionSpec],
    output_partition_specs: Any,
    donate_argnums: Sequence[int] | None = None,
    fake: Callable[..., object],
):
    """A torch custom op for ``fn`` run as an SPMD program over ``mesh``.

    ``input_partition_specs`` describe the *global* arrays the op is called
    with; the torch tensors passed in are this rank's shards and
    ``pallas.jax_op`` reconstitutes the global shapes from the mesh.
    ``output_partition_specs`` is required, not optional -- getting it wrong is
    how a sharded output silently becomes a replicated one -- and mirrors the
    shape of ``fn``'s result: one spec for one array.

    Prefer returning a single array from ``fn`` over a one-tuple. Both work
    here, but a one-tuple gives the op the schema ``-> ((Tensor))``, and torch
    ``guard_int``s every symbolic input dimension of an op with that schema, so
    a caller under ``torch.compile`` loses its dynamic batch dimension.

    ``fake`` is the op's fake implementation, written in terms of the torch
    operands' shapes so that an output shape following a dynamic input
    dimension stays dynamic in the caller's trace. It is required: a fake that
    exported ``fn`` at the operands' concrete shapes would specialize that
    dimension.
    """
    if "::" not in name or len(name.split("::")) != 2:
        raise ValueError(f"Op name {name} must be 'namespace::op', with one '::'.")

    signature = inspect.signature(inspect.unwrap(fn), eval_str=True)
    pallas_impl._verify_signature(signature)
    static_argnums = pallas_impl._infer_static_argnums(signature)
    input_partition_specs = tuple(input_partition_specs)
    out_shardings = jax.tree.map(
        lambda s: NamedSharding(mesh, s),
        output_partition_specs,
        is_leaf=lambda s: isinstance(s, PartitionSpec),
    )

    # `out_shardings` gives the program its outputs' real shardings; the rest
    # of the jit config mirrors `pallas.custom_jax_kernel`, `keep_unused`
    # included so the jitted arity keeps matching the torch operands.
    jit_fn = jax.jit(
        fn,
        static_argnums=static_argnums,
        donate_argnums=donate_argnums,
        out_shardings=out_shardings,
        keep_unused=True,
    )
    trace_key = pallas_impl._get_kernel_invocation_key(
        f"{name}_{id(fn)}",
        [],
        {
            "static_argnums": static_argnums,
            "donate_argnums": donate_argnums,
            "output_partition_specs": str(output_partition_specs),
        },
    )
    # One output spec per output leaf: JaxCallable zips them with the out avals.
    output_specs = tuple(
        jax.tree.leaves(
            output_partition_specs, is_leaf=lambda s: isinstance(s, PartitionSpec)
        )
    )
    # torch_tpu 0.2.0 annotates the specs as tuples of axis-name tuples and
    # donate_argnums as a list; JaxCallable takes PartitionSpecs, as main's
    # other callers pass them, and any sequence of ints.
    wrapped_fn = pallas_impl.JaxCallable(
        name=name,
        jit_fn=jit_fn,
        trace_key=trace_key,
        mesh=mesh,
        input_partition_specs=cast(
            "tuple[tuple[str, ...], ...]", input_partition_specs
        ),
        static_argnums=static_argnums,
        donate_argnums=cast("list[int] | None", donate_argnums),
        output_partition_specs=cast("tuple[tuple[str, ...], ...]", output_specs),
    )

    op = torch.library.custom_op(name, wrapped_fn, mutates_args=())
    op.register_fake(fake)
    return op
