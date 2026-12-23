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
"""Call TorchTPU's split GraphModule's forward directly when no `nn.Module`
hook could run (``SharedFeatures.split_direct_call``); `install` checks the
torch and torch_tpu code it replays and refuses to patch a different one."""

import ast
import inspect
import textwrap

import torch
from torch.fx import _symbolic_trace
from torch.nn.modules import module as nn_module

from vllm_torchtpu import model_features
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)


# TODO(DRZDONG): torch_tpu issue not filed yet; remove once torch_tpu does it.
# Replayed code (torch_tpu==0.2.0 split_compiler, torch==2.13.0), ast.unparse form.
_SPLIT_CALL_BODY = """self._maybe_handshake_and_recompile()
if len(args) == 1 and isinstance(args[0], (list, tuple)):
    args = args[0]
return self._split_gm(*args)"""
_HANDSHAKE_FIRST = "if self.recompile_fn is None:\n    return"
_WRAPPED_CALL_IMPL = """if self._compiled_call_impl is not None:
    return self._compiled_call_impl(*args, **kwargs)
else:
    return self._call_impl(*args, **kwargs)"""
_CALL_IMPL_HOOKS = (
    "self._backward_hooks",
    "self._backward_pre_hooks",
    "self._forward_hooks",
    "self._forward_pre_hooks",
    "_global_backward_pre_hooks",
    "_global_backward_hooks",
    "_global_forward_hooks",
    "_global_forward_pre_hooks",
)
_CALL_IMPL_HEAD = (
    "forward_call = self._slow_forward if torch._C._get_tracing_state() "
    "else self.forward\n"
    f"if not ({' or '.join(_CALL_IMPL_HOOKS)}):\n"
    "    return forward_call(*args, **kwargs)"
)


def _body(fn) -> list:
    """`fn`'s statements, docstring left out. Raises for a decorated or
    wrapped function, whose statements are not what a call runs."""
    node = ast.parse(textwrap.dedent(inspect.getsource(fn))).body[0]
    assert isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)), fn
    if node.decorator_list or inspect.unwrap(fn) is not fn:
        raise RuntimeError(
            f"split direct call: {fn.__qualname__} is decorated, so its "
            "statements are not the code this patch replays"
        )
    body = node.body
    if (
        body
        and isinstance(body[0], ast.Expr)
        and isinstance(body[0].value, ast.Constant)
    ):
        body = body[1:]
    return body


def _source(fn, count: int | None = None) -> str:
    return "\n".join(ast.unparse(x) for x in _body(fn)[:count])


def _plain(m: torch.nn.Module) -> bool:
    """Whether `m(*args)` is `m.forward(*args)`: the no-hook branch of
    `_call_impl` under `_wrapped_call_impl` (both checked by `install`), with
    no JIT tracing (`_slow_forward`) and no FX tracing (which patches the call;
    the flag is read directly, as `is_fx_tracing()` logs a warning)."""
    return (
        m._compiled_call_impl is None
        and not (
            m._backward_hooks
            or m._backward_pre_hooks
            or m._forward_hooks
            or m._forward_pre_hooks
            or nn_module._global_backward_pre_hooks
            or nn_module._global_backward_hooks
            or nn_module._global_forward_hooks
            or nn_module._global_forward_pre_hooks
        )
        and not torch._C._get_tracing_state()
        and not _symbolic_trace._is_fx_tracing_flag
    )


def install(split_cls: type) -> None:
    """Patches `split_cls.__call__` (a `_SplitCompiledExecutable`)."""
    if getattr(split_cls.__call__, "_tpu_direct", False):
        return
    split_call = split_cls.__call__
    checks = (
        (split_call, None, _SPLIT_CALL_BODY),
        (split_cls._maybe_handshake_and_recompile, 1, _HANDSHAKE_FIRST),
        (torch.nn.Module._wrapped_call_impl, None, _WRAPPED_CALL_IMPL),
        (torch.nn.Module._call_impl, 2, _CALL_IMPL_HEAD),
    )
    for fn, count, want in checks:
        got = _source(fn, count)
        if got != want:
            raise RuntimeError(
                f"split direct call: {fn.__qualname__} is not the code this "
                f"patch replays:\n{got}"
            )

    def call(self, *args, **kwargs):
        gm = self._split_gm
        # GraphModule.recompile installs it; a lazy GraphModule (as split_module
        # builds them inside Dynamo) only does so on its first call.
        wrapped = getattr(type(gm), "_wrapped_call", None)
        if (
            kwargs
            # the handshake path of _maybe_handshake_and_recompile
            or self.recompile_fn is not None
            or wrapped is None
            # a GraphModule of a class with its own __call__
            or wrapped.cls_call is not None
            or not _plain(gm)
        ):
            return split_call(self, *args, **kwargs)
        if len(args) == 1 and isinstance(args[0], (list, tuple)):
            args = args[0]
        return gm.forward(*args)

    call.__dict__["_tpu_direct"] = True
    split_cls.__call__ = call


def patch_split_direct_call() -> bool | None:
    """Install the direct call when a model directory turned on
    ``split_direct_call``. Returns ``False`` until the process has its model
    features, so the registry calls it again at the next lifecycle boundary."""
    if not model_features.configured():
        return False
    if not model_features.current().split_direct_call:
        return None
    from torch_tpu._internal.compile import split_compiler

    install(split_compiler._SplitCompiledExecutable)
    logger.info("Compiled TPU graphs call their split GraphModule's forward directly")
