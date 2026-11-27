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
"""TPU_LSE_RESCALE_RIGHT_SIZE and TPU_LSE_RESCALE_RIGHT_SIZE_TOKENS are read at
the call sites of `lse_rescale_head_major` (`dcp_comm.lse_rescale_head_major_op`)
and reach the kernel as its `sized` argument; the kernel module reads no
settings. Covers the op's schema and fake, what each call site passes, the
setting's parsing, and that no other call site exists."""

import pathlib
import re
import types

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from vllm_torchtpu import envs
from vllm_torchtpu.distributed import dcp_comm
from vllm_torchtpu.kernels import lse_rescale
from vllm_torchtpu.layers.adapter import cp_mla_attention as cp_mla

FLAG, TOKENS = "TPU_LSE_RESCALE_RIGHT_SIZE", "TPU_LSE_RESCALE_RIGHT_SIZE_TOKENS"
SRC = pathlib.Path(dcp_comm.__file__).resolve().parents[1]


def _settings(monkeypatch, flag, tokens):
    for name, value in ((FLAG, flag), (TOKENS, tokens)):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)


@pytest.mark.parametrize(
    "tokens,want", [(None, [64, 80]), ("", [64, 80]), (",", [64, 80]), ("64", [64])]
)
def test_token_list_default_and_values(monkeypatch, tokens, want):
    _settings(monkeypatch, "1", tokens)
    got = envs.TPU_LSE_RESCALE_RIGHT_SIZE_TOKENS
    assert got == want


def test_token_list_default_is_the_kernel_constant(monkeypatch):
    _settings(monkeypatch, "1", None)
    default = tuple(envs.TPU_LSE_RESCALE_RIGHT_SIZE_TOKENS)
    assert default == lse_rescale.LSE_RESCALE_RIGHT_SIZE_TOKENS


@pytest.mark.parametrize("tokens", ["0", "-4", "abc"])
def test_token_list_rejects_bad_values(monkeypatch, tokens):
    _settings(monkeypatch, "1", tokens)
    with pytest.raises(ValueError):
        _ = envs.TPU_LSE_RESCALE_RIGHT_SIZE_TOKENS


def test_settings_are_registered_and_compile_keyed():
    from vllm_torchtpu.compilation.tpu_compiler import _TPU_COMPILE_ENV_IGNORED

    for name in (FLAG, TOKENS):
        assert name in envs.environment_variables
        assert name not in _TPU_COMPILE_ENV_IGNORED


def test_kernel_module_reads_no_settings():
    text = pathlib.Path(lse_rescale.__file__).read_text()
    imports = re.findall(r"^\s*(?:from|import)\s+(.*)$", text, re.M)
    assert not [i for i in imports if "envs" in i], imports


def test_op_schema_has_sized_with_an_empty_default():
    schema = str(torch.ops.pallas.lse_rescale_head_major.default._schema)
    assert re.search(r"str sized=\"\"", schema), schema


@pytest.mark.parametrize("extra", [(), ("64",)])
def test_op_fake_with_four_and_five_arguments(extra):
    with FakeTensorMode():
        output = torch.empty((64, 64, 512), dtype=torch.bfloat16)
        lse = torch.empty((64, 64), dtype=torch.float32)
        got = dcp_comm._lse_rescale_head_major(output, lse, lse, "bfloat16", *extra)
    assert tuple(got.shape) == (64, 64, 512)
    assert got.dtype == torch.bfloat16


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


@pytest.mark.parametrize(
    "flag,tokens,want",
    [
        (None, None, ()),
        ("0", "64", ()),
        ("0", "abc", ()),
        ("1", None, ("64,80",)),
        ("1", "64", ("64",)),
        ("1", "80,64,64", ("64,80",)),
    ],
)
def test_op_wrapper_passes_sized(monkeypatch, flag, tokens, want):
    _settings(monkeypatch, flag, tokens)
    rec = _Recorder()
    monkeypatch.setattr(dcp_comm, "_lse_rescale_head_major", rec)
    out = torch.zeros((64, 8, 16), dtype=torch.bfloat16)
    lse = torch.zeros((64, 8), dtype=torch.float32)
    dcp_comm.lse_rescale_head_major_op(out, lse, lse, "bfloat16")
    assert rec.calls == [("bfloat16", want)]


def test_op_wrapper_bad_tokens_with_the_flag_on_raises(monkeypatch):
    _settings(monkeypatch, "1", "abc")
    monkeypatch.setattr(dcp_comm, "_lse_rescale_head_major", _Recorder())
    t = torch.zeros((64, 8, 16), dtype=torch.bfloat16)
    with pytest.raises(ValueError):
        dcp_comm.lse_rescale_head_major_op(t, t[..., 0], t[..., 0], "bfloat16")


@pytest.mark.parametrize("flag,tokens,want", [(None, None, ()), ("1", "64", ("64",))])
def test_cp_lse_ag_out_rs_tpu_branch(monkeypatch, flag, tokens, want):
    _settings(monkeypatch, flag, tokens)
    rec = _Recorder()
    monkeypatch.setattr(dcp_comm, "_lse_rescale_head_major", rec)
    out = torch.zeros((64, 8, 16), dtype=torch.bfloat16)
    lse = torch.zeros((64, 8), dtype=torch.float32)
    dcp_comm.cp_lse_ag_out_rs(_OnTpu(out), lse, _Group(), rs_dtype=torch.bfloat16)
    assert rec.calls == [("bfloat16", want)]


@pytest.mark.parametrize("flag,tokens,want", [(None, None, ()), ("1", "64", ("64",))])
def test_cp_mla_heads_major_tpu_branch(monkeypatch, flag, tokens, want):
    _settings(monkeypatch, flag, tokens)
    rec = _Recorder()
    monkeypatch.setattr(dcp_comm, "_lse_rescale_head_major", rec)
    out = torch.zeros((64, 8, 16), dtype=torch.bfloat16)
    lse = torch.zeros((64, 8), dtype=torch.float32)
    cp_mla._weighted_reduce_scatter_heads_major(
        _OnTpu(out), lse, lse, _Group(), rs_dtype=torch.bfloat16
    )
    assert rec.calls[0][1] == want
    assert len(rec.calls) == 1


def test_every_call_of_the_op_goes_through_the_wrapper():
    # The jax_op is called in exactly one place (the wrapper), and the wrapper
    # at the two call sites the tests above cover.
    op_calls, wrapper_calls = [], []
    for path in SRC.rglob("*.py"):
        for n, line in enumerate(path.read_text().splitlines(), 1):
            if re.search(r"(?<![\w.])_lse_rescale_head_major\(", line):
                op_calls.append(f"{path.relative_to(SRC)}:{n}")
            if re.search(r"(?<!def )lse_rescale_head_major_op\(", line):
                wrapper_calls.append(str(path.relative_to(SRC)))
    assert len(op_calls) == 2, op_calls  # the four- and the five-argument call
    assert all(c.startswith("distributed/dcp_comm.py:") for c in op_calls), op_calls
    assert sorted(wrapper_calls) == [
        "distributed/dcp_comm.py",
        "layers/adapter/cp_mla_attention.py",
    ], wrapper_calls
