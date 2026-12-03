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
"""TPU_LSE_RESCALE_RIGHT_SIZE is read at the two call sites of the
`lse_rescale_head_major` op (`dcp_comm._right_size_args`) and reaches the
kernel as its `right_size` argument; the kernel module reads no settings and
sizes a call only if its static token count is in its table. Covers the op's
schema and fake, what each call site passes, that both call sites trace
fullgraph with a dynamic token dim (as the backbone precompile traces them),
and that no other call site exists."""

import ast
import pathlib
import re
import textwrap
import types

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from vllm_torchtpu import envs
from vllm_torchtpu.distributed import dcp_comm
from vllm_torchtpu.kernels import lse_rescale
from vllm_torchtpu.layers.adapter import cp_mla_attention as cp_mla

FLAG = "TPU_LSE_RESCALE_RIGHT_SIZE"
SRC = pathlib.Path(dcp_comm.__file__).resolve().parents[1]
SITES = ("distributed/dcp_comm.py", "layers/adapter/cp_mla_attention.py")


def _flag(monkeypatch, value):
    if value is None:
        monkeypatch.delenv(FLAG, raising=False)
    else:
        monkeypatch.setenv(FLAG, value)


def test_setting_is_registered_and_compile_keyed():
    from vllm_torchtpu.compilation.tpu_compiler import _TPU_COMPILE_ENV_IGNORED

    assert FLAG in envs.environment_variables
    assert FLAG not in _TPU_COMPILE_ENV_IGNORED


def test_kernel_module_reads_no_settings():
    text = pathlib.Path(lse_rescale.__file__).read_text()
    imports = re.findall(r"^\s*(?:from|import)\s+(.*)$", text, re.M)
    assert not [i for i in imports if "envs" in i], imports


def test_op_schema_has_right_size_defaulting_to_false():
    schema = str(torch.ops.pallas.lse_rescale_head_major.default._schema)
    assert re.search(r"bool right_size=False", schema), schema


@pytest.mark.parametrize("extra", [(), (True,)])
def test_op_fake_with_four_and_five_arguments(extra):
    with FakeTensorMode():
        output = torch.empty((64, 16, 512), dtype=torch.bfloat16)
        lse = torch.empty((64, 16), dtype=torch.float32)
        got = dcp_comm._lse_rescale_head_major(output, lse, lse, "bfloat16", *extra)
    assert tuple(got.shape) == (16, 64, 512)
    assert got.dtype == torch.bfloat16


@pytest.mark.tpu_test
def test_op_bridge_passes_right_size_on_tpu(monkeypatch):
    # The jax_op bridge hands the static `right_size` through to the kernel on TPU:
    # a spy on the kernel's limit helper records what each call traces with, and
    # the result bits do not change.
    import jax
    import torch_tpu  # noqa: F401  (the "tpu" device)

    seen = []
    limit = lse_rescale._head_major_vmem_limit

    def spy(info, block, output, dtype, right_size=False):
        seen.append(right_size)
        return limit(info, block, output, dtype, right_size)

    monkeypatch.setattr(lse_rescale, "_head_major_vmem_limit", spy)
    jax.clear_caches()
    gen = torch.Generator().manual_seed(0)
    output = torch.randn((64, 16, 512), generator=gen).to(torch.bfloat16)
    lse = torch.randn((64, 16), generator=gen)
    merged = lse + torch.rand((64, 16), generator=gen)
    args = [t.to(torch.device("tpu")) for t in (output, lse, merged)]
    off = dcp_comm._lse_rescale_head_major(*args, "bfloat16").cpu()
    on = dcp_comm._lse_rescale_head_major(*args, "bfloat16", True).cpu()
    assert seen == [False, True]
    assert torch.equal(off, on)
    want = (output.float() * torch.exp(lse - merged).unsqueeze(-1)).transpose(0, 1)
    torch.testing.assert_close(on.float(), want, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("flag,want", [(None, ()), ("0", ()), ("1", (True,))])
def test_right_size_args_reads_the_flag(monkeypatch, flag, want):
    _flag(monkeypatch, flag)
    assert dcp_comm._right_size_args() == want


class _Recorder:
    def __init__(self):
        self.calls = []

    def __call__(self, output, lse, merged_lse, out_dtype, *extra):
        self.calls.append((out_dtype, extra))
        tokens, heads, dim = output.shape
        return torch.zeros((heads, tokens, dim), dtype=getattr(torch, out_dtype))


class _OnTpu:
    """A CPU tensor's shape and dtype on a device named 'tpu', so a call site
    takes its TPU branch; the recorder never reads its data."""

    def __init__(self, tensor):
        self.shape, self.dtype = tensor.shape, tensor.dtype
        self.device = types.SimpleNamespace(type="tpu")


class _Group:
    world_size = 2

    def all_gather(self, x, dim):
        return torch.cat([x, x], dim=dim)

    def reduce_scatter(self, x, dim):
        return x.narrow(dim, 0, x.shape[dim] // 2)


def _lse(tokens):
    return torch.zeros((tokens, 8), dtype=torch.float32)


@pytest.mark.parametrize(
    "flag,rows,want", [(None, 64, ()), ("1", 64, (True,)), ("1", 80, (True,))]
)
def test_cp_lse_ag_out_rs_tpu_branch(monkeypatch, flag, rows, want):
    _flag(monkeypatch, flag)
    rec = _Recorder()
    monkeypatch.setattr(dcp_comm, "_lse_rescale_head_major", rec)
    out = torch.zeros((rows, 8, 16), dtype=torch.bfloat16)
    dcp_comm.cp_lse_ag_out_rs(
        _OnTpu(out), _lse(rows), _Group(), rs_dtype=torch.bfloat16
    )
    assert rec.calls == [("bfloat16", want)]


@pytest.mark.parametrize(
    "flag,rows,want", [(None, 64, ()), ("1", 64, (True,)), ("1", 80, (True,))]
)
def test_cp_mla_heads_major_tpu_branch(monkeypatch, flag, rows, want):
    _flag(monkeypatch, flag)
    rec = _Recorder()
    monkeypatch.setattr(dcp_comm, "_lse_rescale_head_major", rec)
    out = torch.zeros((rows, 8, 16), dtype=torch.bfloat16)
    lse = _lse(rows)
    cp_mla._weighted_reduce_scatter_heads_major(
        _OnTpu(out), lse, lse, _Group(), rs_dtype=torch.bfloat16
    )
    assert rec.calls[0][1] == want
    assert len(rec.calls) == 1


_OP = "_lse_rescale_head_major"


def _op_calls(tree):
    """Every call of the op in a module, as a name or an attribute."""
    return [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and (
            (isinstance(node.func, ast.Name) and node.func.id == _OP)
            or (isinstance(node.func, ast.Attribute) and node.func.attr == _OP)
        )
    ]


def test_the_op_is_called_at_the_two_call_sites_with_right_size():
    # Exactly the two call sites the tests above cover call the op, each with
    # four positional arguments and then *_right_size_args().
    sites = []
    for path in SRC.rglob("*.py"):
        for call in _op_calls(ast.parse(path.read_text())):
            sites.append(str(path.relative_to(SRC)))
            assert len(call.args) == 5, ast.dump(call)
            assert isinstance(call.args[4], ast.Starred), ast.dump(call)
            assert ast.unparse(call.args[4].value) == "_right_size_args()"
    assert sorted(sites) == sorted(SITES), sites


# The backbone precompile traces the forward with torch.compile(fullgraph=True)
# and the token dim dynamic. A token-dependent branch or str() in a call site
# cannot trace there, so each call site's own statement is compiled that way
# here, with a stand-in op that records the `right_size` value it receives.
_SEEN: list[bool] = []


@torch.library.custom_op("lse_rescale_call_sites_test::record", mutates_args=())
def _record_op(
    output: torch.Tensor,
    lse: torch.Tensor,
    merged_lse: torch.Tensor,
    out_dtype: str,
    right_size: bool = False,
) -> torch.Tensor:
    _SEEN.append(right_size)
    return output.transpose(0, 1).to(getattr(torch, out_dtype)).contiguous()


@_record_op.register_fake
def _(output, lse, merged_lse, out_dtype, right_size=False):
    tokens, heads, dim = output.shape
    return output.new_empty((heads, tokens, dim), dtype=getattr(torch, out_dtype))


def _call_site_stmt(relpath):
    """The call site's `x = <op>(...)` statement, verbatim, and its target."""
    text = (SRC / relpath).read_text()
    tree = ast.parse(text)
    (call,) = _op_calls(tree)
    (node,) = [
        n for n in ast.walk(tree) if isinstance(n, ast.Assign) and n.value is call
    ]
    segment = ast.get_source_segment(text, node)
    return textwrap.dedent(" " * node.col_offset + segment), node.targets[0].id


@pytest.mark.parametrize("flag,want", [("0", ()), ("1", (True,))])
def test_right_size_args_traces_fullgraph_with_a_dynamic_token_dim(
    monkeypatch, flag, want
):
    _flag(monkeypatch, flag)
    torch._dynamo.reset()
    lse = _lse(64)
    torch._dynamo.mark_dynamic(lse, 0)

    def fn(lse):
        return lse * 2, dcp_comm._right_size_args()

    _, got = torch.compile(fn, fullgraph=True, backend="eager")(lse)
    assert got == want


@pytest.mark.parametrize(
    "site,args",
    [
        (SITES[0], ("output", "lse", "merged_lse", "wire_dtype")),
        (SITES[1], ("output", "lse_f32", "merged_lse", "name")),
    ],
)
@pytest.mark.parametrize("flag,want", [("0", False), ("1", True)])
def test_call_site_traces_fullgraph_with_a_dynamic_token_dim(
    monkeypatch, site, args, flag, want
):
    _flag(monkeypatch, flag)
    stmt, target = _call_site_stmt(site)
    src = f"def site({', '.join(args)}):\n{textwrap.indent(stmt, '    ')}\n"
    src += f"    return {target}\n"
    scope = {
        "_lse_rescale_head_major": _record_op,
        "_right_size_args": dcp_comm._right_size_args,
    }
    exec(src, scope)  # the call site's own statement, verbatim
    torch._dynamo.reset()
    graphs = []

    def counting_backend(gm, example_inputs):
        graphs.append(gm)
        return gm.forward

    compiled = torch.compile(scope["site"], fullgraph=True, backend=counting_backend)
    _SEEN.clear()
    for rows in (64, 80):
        output = torch.zeros((rows, 8, 16), dtype=torch.bfloat16)
        lse = _lse(rows)
        torch._dynamo.mark_dynamic(output, 0)
        torch._dynamo.mark_dynamic(lse, 0)
        got = compiled(output, lse, lse, "bfloat16")
        assert tuple(got.shape) == (8, rows, 16)
    assert [want, want] == _SEEN
    assert len(graphs) == 1  # rows 64 and 80 share one graph: no retrace
