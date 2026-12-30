# SPDX-License-Identifier: Apache-2.0
"""Repeated eager calls of a ``pallas.jax_op`` without its per-call Python.

An eager ``jax_op`` call goes through torch.library's custom-op dispatch and
then ``JaxCallable.__call__``, which binds the arguments to the signature,
renders a string key from every input's shape and dtype, and looks the
registered kernel up by it before launching it. ``EagerJaxOp`` takes the first
call at each (input shapes, dtypes, static arguments) through the op, which
registers the kernel, and from then on launches that registered kernel with
the same inputs, output placeholders, donations and device assignment.

The plan is read from ``JaxCallable``'s own caches (torch_tpu internals, as
``distributed/sharded_jax_op.py`` does) and repeats the launch of its
``__call__`` in torch_tpu 0.2.0rc1, without the per-call mesh-size check and
without a profiler record under the op's name. A renamed cache fails at the
first planned call; a step a later ``__call__`` adds is not repeated.
"""

from collections.abc import Callable
from typing import Any

import torch
from torch_tpu._internal.pallas import pallas as pallas_impl


class EagerJaxOp:
    """Calls ``op`` (a ``pallas.jax_op`` custom op) with positional arguments."""

    def __init__(self, op: Callable[..., Any]) -> None:
        jax_callable = getattr(op, "_init_fn", None)
        if not isinstance(jax_callable, pallas_impl.JaxCallable):
            raise TypeError(f"{op!r} is not a pallas.jax_op custom op")
        if any(
            p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD)
            for p in jax_callable._orig_params
        ):
            raise NotImplementedError("*args / **kwargs signatures are not supported")
        self._op = op
        self._callable = jax_callable
        self._plans: dict[tuple, tuple] = {}

    def __call__(self, *args: Any) -> Any:
        if torch.compiler.is_compiling():
            return self._op(*args)
        key = tuple(
            (a.shape, a.dtype) if isinstance(a, torch.Tensor) else (type(a), a)
            for a in args
        )
        plan = self._plans.get(key)
        # A kernel dropped from the registry is registered again by the op,
        # as the op itself does on every call.
        if plan is None or not pallas_impl.tpu_torch_pallas.lookup_custom_kernel(
            plan[0], plan[1]
        ):
            result = self._op(*args)
            self._plans[key] = self._plan(args)
            return result
        name, fingerprint, tensors, donate, outputs, out_tree, devices = plan
        results = pallas_impl.tpu_torch_pallas.call_custom_kernel(
            name,
            fingerprint,
            inputs=[args[i] for i in tensors],
            output_shapes=outputs,
            donate_argnums=donate,
            device_assignment=devices,
        )
        return out_tree.unflatten(results)

    def _plan(self, args: tuple) -> tuple:
        """What ``JaxCallable.__call__`` launched for ``args``, read back from
        the caches the op's call just filled."""
        jc = self._callable
        if jc.input_output_aliases:
            raise NotImplementedError("input_output_aliases is not supported")
        norm_args, norm_kwargs = jc._normalize_invocation_args(args, {})
        if norm_kwargs:
            raise NotImplementedError("keyword arguments are not supported")
        kernel_key = pallas_impl._get_kernel_invocation_key(
            jc.trace_key, norm_args, norm_kwargs, jc.static_argnums
        )
        outputs, out_tree = jc.output_shapes[kernel_key]
        fingerprint = jc.kernel_key_to_mlir_fingerprint[kernel_key]
        tensors, donate = [], []
        for i, arg in enumerate(norm_args):
            param = jc._orig_params[i] if i < len(jc._orig_params) else None
            static = i in jc.static_argnums or (
                param is not None
                and (
                    param.name in jc._static_param_names
                    or not jc._param_is_tensor.get(param.name, False)
                )
            )
            if static or arg is None:
                continue
            if not isinstance(arg, torch.Tensor):
                raise NotImplementedError("only single-tensor arguments are supported")
            if i in jc._donate_argnums_set:
                donate.append(len(tensors))
            tensors.append(i)
        devices = (
            [int(d.id) for d in jc.mesh.devices.flat] if jc.mesh is not None else []
        )
        return jc.name, fingerprint, tensors, donate, outputs, out_tree, devices
