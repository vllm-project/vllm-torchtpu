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
"""A hand-written fake keeps the caller's dynamic batch dimension, the op has
no other fake, it hands JaxCallable the output partition specs that size a
sharded output for this rank's shard, and the private torch_tpu helpers it
builds JaxCallable from still take the arguments it passes."""

import ast
import inspect
import types
from pathlib import Path

import jax
import numpy as np
import pytest
import torch
from jax.sharding import Mesh
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.distributed import sharded_jax_op as sjo
from vllm_torchtpu.distributed.sharded_jax_op import sharded_jax_op

pytestmark = pytest.mark.cpu_test


def _halve(x: jax.Array) -> jax.Array:
    return x[: x.shape[0] // 2]


def _op(name, fake):
    mesh = Mesh(np.array(jax.devices("cpu")[:1]), ("d",))
    return sharded_jax_op(
        f"sharded_jax_op_test::{name}",
        _halve,
        mesh=mesh,
        input_partition_specs=(P("d"),),
        output_partition_specs=P("d"),
        fake=fake,
    )


def _export(op):
    x = torch.zeros(64, 128, dtype=torch.bfloat16)
    torch._dynamo.mark_dynamic(x, 0)
    # mark_dynamic makes export raise if anything specializes the dimension.
    torch._dynamo.export(lambda t: op(t) * 2)(x)


def test_hand_written_fake_keeps_the_dynamic_dimension():
    seen = []

    def fake(x):
        seen.append(x.shape)
        return x.new_empty((x.shape[0] // 2, x.shape[1]))

    _export(_op("halve", fake))
    assert seen and isinstance(seen[0][0], torch.SymInt)


def test_a_specializing_fake_is_caught():
    """Positive control: a fake that reads the dimension as an int fails."""

    def fake(x):
        return x.new_empty((int(x.shape[0]) // 2, x.shape[1]))

    with pytest.raises(Exception, match="(?i)constraint|specializ|dynamic"):
        _export(_op("halve_specialized", fake))


def test_the_op_takes_no_default_fake():
    """A fake that exported the function at the operands' concrete shapes
    would pin the caller's dynamic dimension, so the caller must pass one."""
    with pytest.raises(TypeError, match="fake"):
        sharded_jax_op(
            "sharded_jax_op_test::no_fake",
            _halve,
            mesh=Mesh(np.array(jax.devices("cpu")[:1]), ("d",)),
            input_partition_specs=(P("d"),),
            output_partition_specs=P("d"),
        )


def test_the_callable_gets_the_output_specs(monkeypatch):
    """JaxCallable sizes outputs from the specs it is given: without them, a
    P("d") output is sized for the global array, eight times this rank's rows
    on an 8-core mesh. The op is not called here: the test checks the spec it
    hands JaxCallable and the shard shape JaxCallable derives from it."""
    built = []
    real = torch.library.custom_op

    def capture(name, fn, **kwargs):
        built.append(fn)
        return real(name, fn, **kwargs)

    monkeypatch.setattr(torch.library, "custom_op", capture)
    _op("output_specs", lambda x: x)
    (wrapped,) = built
    (spec,) = sjo.pallas_impl._normalize_output_partition_specs(
        wrapped.output_partition_specs, 1
    )
    mesh8 = types.SimpleNamespace(
        axis_names=("d",), devices=np.empty((8,)), shape={"d": 8}
    )
    assert sjo.pallas_impl.get_local_shape((8 * 48, 4096), mesh8, spec) == (48, 4096)


def _private_calls():
    """(name, line, positional count, keywords) for each call of a private
    torch_tpu helper, ``pallas_impl.<name>(...)``, in sharded_jax_op.py."""
    tree = ast.parse(Path(sjo.__file__).read_text())
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "pallas_impl"
        ):
            keywords = [k.arg for k in node.keywords]
            yield node.func.attr, node.lineno, len(node.args), keywords


def test_the_private_torch_tpu_helpers_still_take_its_arguments():
    """sharded_jax_op builds JaxCallable from private torch_tpu helpers
    (torch_tpu._internal.pallas.pallas). A torch_tpu update that removes one
    or changes the arguments it takes fails here, by name, instead of deep in
    an op build."""
    calls = list(_private_calls())
    names = {name for name, *_ in calls}
    assert {
        "_verify_signature",
        "_infer_static_argnums",
        "_get_kernel_invocation_key",
        "JaxCallable",
    } <= names, names
    problems = []
    for name, line, positional, keywords in calls:
        where = f"sharded_jax_op.py:{line} calls torch_tpu's private pallas.{name}"
        target = getattr(sjo.pallas_impl, name, None)
        if target is None:
            problems.append(f"{where}, which the installed torch_tpu does not have")
            continue
        try:
            inspect.signature(target).bind(
                *[None] * positional, **dict.fromkeys(keywords)
            )
        except TypeError as exc:
            problems.append(
                f"{where} with {positional} positional arguments and the "
                f"keywords {keywords}, which it does not take: {exc}"
            )
    assert not problems, "\n".join(
        problems
        + ["Update the call, or build the op with the public torch.tpu.pallas.jax_op."]
    )
