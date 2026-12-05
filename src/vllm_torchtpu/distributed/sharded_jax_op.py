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

``torch_tpu``'s ``JaxCallable`` accepts ``mesh``, ``input_partition_specs``
and ``output_partition_specs`` and exports a real multi-device SPMD module.
``jax.export`` records ``shard_map`` results as *replicated* in
``lowered.out_avals``, so the output tensors are sized from the output specs:
an output given no spec, or the wrong one, is sized for the global array
instead of this rank's shard. This helper makes the output specs required,
puts them on the jit as well, and registers a fake that sizes outputs the
same way.
"""

import inspect
from collections.abc import Callable, Sequence
from typing import Any

import jax
import torch
from jax.sharding import NamedSharding, PartitionSpec
from torch_tpu._internal.pallas import pallas as pallas_impl


def _is_spec(value) -> bool:
    return isinstance(value, PartitionSpec)


def _output_placeholders(lowered, specs, mesh):
    """Torch placeholders sized for this rank's shard of each output."""
    return [
        pallas_impl.torch_placeholder(aval, mesh=mesh, partition_spec=spec)
        for aval, spec in zip(lowered.out_avals, specs, strict=True)
    ]


def sharded_jax_op(
    name: str,
    fn: Callable[..., object],
    *,
    mesh: jax.sharding.Mesh,
    input_partition_specs: Sequence[PartitionSpec],
    output_partition_specs: Any,
    donate_argnums: Sequence[int] | None = None,
    configure_callable: Callable[[Any], None] | None = None,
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

    ``configure_callable``, if given, is called with the op's torch_tpu
    ``JaxCallable`` before the op is registered.
    """
    if "::" not in name or len(name.split("::")) != 2:
        raise ValueError(f"Op name {name} must be 'namespace::op', with one '::'.")

    signature = inspect.signature(inspect.unwrap(fn), eval_str=True)
    pallas_impl._verify_signature(signature)
    static_argnums = pallas_impl._infer_static_argnums(signature)
    input_partition_specs = tuple(input_partition_specs)
    out_shardings = jax.tree.map(
        lambda s: NamedSharding(mesh, s), output_partition_specs, is_leaf=_is_spec
    )
    # One spec per output leaf, in the export's order.
    output_specs = jax.tree.leaves(output_partition_specs, is_leaf=_is_spec)

    # `out_shardings` makes the exported module's outputs sharded as the specs
    # say; the rest of the jit config mirrors `pallas.custom_jax_kernel`,
    # `keep_unused` included so the jitted arity keeps matching the torch
    # operands.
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
    wrapped_fn = pallas_impl.JaxCallable(
        name=name,
        jit_fn=jit_fn,
        trace_key=trace_key,
        mesh=mesh,
        input_partition_specs=input_partition_specs,
        # pyrefly: ignore[bad-argument-type]  (takes a list of PartitionSpecs)
        output_partition_specs=output_specs,
        static_argnums=static_argnums,
        donate_argnums=donate_argnums,
    )

    if configure_callable is not None:
        configure_callable(wrapped_fn)

    op = torch.library.custom_op(name, wrapped_fn, mutates_args=())

    def fake_fn(*args, **kwargs):
        jax_args = pallas_impl.jax_placeholders(
            args, mesh=mesh, partition_specs=input_partition_specs
        )
        with jax._src.config.export_ignore_forward_compatibility(True):
            lowered = wrapped_fn.exported(*jax_args, **kwargs)
        return lowered.out_tree.unflatten(
            _output_placeholders(lowered, output_specs, mesh)
        )

    op.register_fake(fake_fn)
    return op
