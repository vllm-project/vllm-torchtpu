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
"""TorchTPU StableHLO MLIR lowering utilities."""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import re
from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import Any

import torch
import torch.fx as fx

from vllm_torchtpu.experimental.export import api
from vllm_torchtpu.experimental.export.trace import trace


@dataclasses.dataclass(frozen=True)
class _DtypeSpec:
    # StableHLO element type name: the spelling of `metadata.json`.
    canonical: str
    torch_dtype: torch.dtype | None
    torch_name: str


_DTYPE_SPECS: tuple[_DtypeSpec, ...] = (
    _DtypeSpec("bf16", torch.bfloat16, "bfloat16"),
    _DtypeSpec("f16", torch.float16, "float16"),
    _DtypeSpec("f32", torch.float32, "float32"),
    _DtypeSpec("f64", torch.float64, "float64"),
    _DtypeSpec("i8", torch.int8, "int8"),
    _DtypeSpec("ui8", torch.uint8, "uint8"),
    _DtypeSpec("i16", torch.int16, "int16"),
    _DtypeSpec("ui16", getattr(torch, "uint16", None), "uint16"),
    _DtypeSpec("i32", torch.int32, "int32"),
    _DtypeSpec("ui32", getattr(torch, "uint32", None), "uint32"),
    _DtypeSpec("i64", torch.int64, "int64"),
    _DtypeSpec("ui64", getattr(torch, "uint64", None), "uint64"),
    _DtypeSpec("i1", torch.bool, "bool"),
    _DtypeSpec(
        "f8E4M3FN",
        getattr(torch, "float8_e4m3fn", None),
        "float8_e4m3fn",
    ),
    _DtypeSpec(
        "f8E4M3FNUZ",
        getattr(torch, "float8_e4m3fnuz", None),
        "float8_e4m3fnuz",
    ),
    _DtypeSpec(
        "f8E5M2",
        getattr(torch, "float8_e5m2", None),
        "float8_e5m2",
    ),
    _DtypeSpec(
        "f8E5M2FNUZ",
        getattr(torch, "float8_e5m2fnuz", None),
        "float8_e5m2fnuz",
    ),
    _DtypeSpec(
        "f4E2M1FN",
        getattr(torch, "float4_e2m1fn_x2", None),
        "float4_e2m1fn_x2",
    ),
)

_BY_NAME: dict[str, _DtypeSpec] = {}
for _spec in _DTYPE_SPECS:
    _BY_NAME[_spec.canonical] = _spec
    _BY_NAME[_spec.canonical.lower()] = _spec
    _BY_NAME[_spec.torch_name] = _spec
    _BY_NAME[f"torch.{_spec.torch_name}"] = _spec
_BY_NAME["u8"] = _BY_NAME["ui8"]
_BY_NAME["float4_e2m1fn"] = _BY_NAME["f4E2M1FN"]


def logical_shape_for_dtype(shape: Sequence[int], dt: Any) -> tuple[int, ...]:
    """StableHLO logical shape for a PyTorch tensor of `shape` and `dt`.

    `torch.float4_e2m1fn_x2` packs two `f4E2M1FN` elements per byte along the
    last dimension, while StableHLO MLIR (`tensor<...xf4E2M1FN>`) and Orbax
    checkpoints use the unpacked logical shape.
    """
    dims = tuple(int(d) for d in shape)
    fp4_dtype = getattr(torch, "float4_e2m1fn_x2", None)
    if fp4_dtype is not None and dt == fp4_dtype and dims:
        return (*dims[:-1], dims[-1] * 2)
    return dims


def placeholder_shape_for_dtype(shape: Sequence[int], dt: Any) -> list[int]:
    """PyTorch placeholder shape corresponding to StableHLO logical `shape`."""
    dims = [int(d) for d in shape]
    if dtype_name(dt) == "f4E2M1FN" and dims:
        if dims[-1] % 2 != 0:
            raise ValueError(
                f"f4E2M1FN tensor last dimension must be even, got shape {dims}"
            )
        return [*dims[:-1], dims[-1] // 2]
    return dims


def dtype_spec(dt: Any) -> _DtypeSpec:
    """Resolves a string or `torch.dtype` to its `_DtypeSpec`."""
    if isinstance(dt, str):
        key = dt.strip()
        if key in _BY_NAME:
            return _BY_NAME[key]
        low = key.lower()
        if low in _BY_NAME:
            return _BY_NAME[low]
        raise ValueError(f"Unsupported export dtype: {dt!r}")
    if isinstance(dt, torch.dtype):
        for spec in _DTYPE_SPECS:
            if spec.torch_dtype == dt:
                return spec
    name = getattr(dt, "name", None) or str(dt)
    clean = name.removeprefix("torch.")
    if clean in _BY_NAME:
        return _BY_NAME[clean]
    if clean.lower() in _BY_NAME:
        return _BY_NAME[clean.lower()]
    raise ValueError(f"Unsupported export dtype: {dt!r}")


def dtype_name(dt: Any) -> str:
    """Returns the StableHLO element type name (`bf16`, `i32`, `f8E4M3FN`, ...)."""
    return dtype_spec(dt).canonical


def torch_dtype(dt: Any) -> torch.dtype:
    """Converts a canonical dtype string or `torch.dtype` to `torch.dtype`."""
    spec = dtype_spec(dt)
    if spec.torch_dtype is None:
        raise ValueError(f"No torch.dtype available for {dt!r}")
    return spec.torch_dtype


def normalize_mlir_text(text: str) -> str:
    """Normalizes StableHLO MLIR text for portable consumption."""
    text = re.sub(
        r"\bfunc\.func\s+@main\s*\(",
        "func.func public @main(",
        text,
    )
    text = re.sub(
        r"(#sdy\.mesh<[^>]*>)",
        lambda m: re.sub(r"\s+", " ", m.group(1)),
        text,
    )
    lines = text.splitlines(keepends=True)
    cleaned = [line for line in lines if not re.match(r"^\s*sdy\.mesh\s+@", line)]
    return "".join(cleaned)


def set_aliasing_outputs(mlir_text: str, aliases: Mapping[int, int]) -> str:
    """Marks each donated `@main` argument with the result that reuses its buffer.

    `aliases` maps argument index to result index. Every argument lowered with
    `jax.buffer_donor = true` must be in `aliases`; its donor attribute becomes
    `tf.aliasing_output = <result> : i32`, the explicit pairing artifact readers
    require (identical-shape donors, e.g. every layer's KV cache, cannot be
    paired otherwise).
    """
    start = mlir_text.find("@main(")
    if start < 0:
        raise ValueError("MLIR module has no @main")
    end = mlir_text.index("\n", start)
    header = mlir_text[start:end]
    seen: set[int] = set()

    def _replace(m: re.Match[str]) -> str:
        arg = int(m.group(2))
        if arg not in aliases:
            raise ValueError(f"donated @main argument %arg{arg} has no aliased result")
        seen.add(arg)
        return f"{m.group(1)}tf.aliasing_output = {int(aliases[arg])} : i32"

    header = re.sub(
        r"(%arg(\d+): tensor<[^>]*> \{[^}]*?)jax\.buffer_donor = true",
        _replace,
        header,
    )
    if missing := sorted(set(aliases) - seen):
        raise ValueError(f"@main arguments {missing} are aliased but not donated")
    return mlir_text[:start] + header + mlir_text[end:]


def ensure_tuple_output(graph: fx.GraphModule) -> tuple[fx.GraphModule, bool]:
    """Ensures `graph` returns a tuple of tensors."""
    out = next((n for n in graph.graph.nodes if n.op == "output"), None)
    if out is None or isinstance(out.args[0], (tuple, list)):
        return graph, False
    with graph.graph.inserting_before(out):
        out.args = ((out.args[0],),)
    graph.graph.lint()
    graph.recompile()
    return graph, True


def fx_graph_to_mlir_text(
    graph: fx.GraphModule,
    example_inputs: Sequence[torch.Tensor],
    *,
    donated_inputs: Sequence[int] | None = None,
    module_name: str | None = None,
) -> str:
    """Lowers a `torch.fx.GraphModule` to StableHLO MLIR text via TorchTPU."""
    from torch_tpu._internal import export as torch_tpu_export

    export_graph, _ = ensure_tuple_output(copy.deepcopy(graph))
    exported_mlir = torch_tpu_export.fx_to_mlir(
        export_graph,
        list(example_inputs),
        build_mlir_module=True,
        donated_inputs=donated_inputs,
        module_name=module_name,
    )
    if exported_mlir.module is None:
        raise RuntimeError(
            f"fx_to_mlir produced an empty MLIR module for {module_name}"
        )
    return normalize_mlir_text(exported_mlir.serialize_text())


@contextlib.contextmanager
def record_module_outputs(
    modules: Mapping[str, torch.nn.Module],
) -> Iterator[list[tuple[str, torch.Tensor]]]:
    """Records the tensors each of `modules` returns while the block runs.

    Yields a list that fills with `(name, tensor)` in call order: a module
    returning several tensors records `name.{i}` for the `i`-th, and a module
    called more than once records `name#{call}` from its second call on. Each
    tensor is cloned, so later in-place ops on it do not change the recorded
    value. Debug export taps (`exporter.export(debug_taps=...)`) return them as
    extra results.
    """
    recorded: list[tuple[str, torch.Tensor]] = []
    calls: dict[str, int] = {}

    def hook(name: str) -> Callable[..., None]:
        def record(_module: Any, _args: Any, output: Any) -> None:
            call = calls.get(name, 0)
            calls[name] = call + 1
            base = name if call == 0 else f"{name}#{call}"
            tensors = (
                [output]
                if isinstance(output, torch.Tensor)
                else [t for t in output if isinstance(t, torch.Tensor)]
                if isinstance(output, (tuple, list))
                else []
            )
            for i, t in enumerate(tensors):
                key = base if len(tensors) == 1 else f"{base}.{i}"
                recorded.append((key, t.clone()))

        return record

    handles = [m.register_forward_hook(hook(n)) for n, m in modules.items()]
    try:
        yield recorded
    finally:
        for h in handles:
            h.remove()


def lower_torch_callable_to_mlir(
    fn: Callable[..., Any],
    arg_specs: Sequence[api.ShapeDtypeStruct],
    *,
    donate_argnums: Sequence[int] = (),
    module_name: str | None = None,
) -> str:
    """Lowers a PyTorch callable over abstract tensor specs to StableHLO MLIR text."""
    from unittest import mock

    from torch.tpu import EagerMode, set_eager_mode
    from torch_tpu._internal.compile import tpu_torch_compile

    # Newer torch_tpu releases dropped the leading underscore from this member.
    eager_mode = (
        getattr(
            EagerMode,
            "INTERNAL_COMPILE_FX_GRAPH",
            None,
        )
        or EagerMode._INTERNAL_COMPILE_FX_GRAPH
    )
    with (
        trace(f"export.lower.{module_name or getattr(fn, '__name__', 'fn')}"),
        set_eager_mode(eager_mode),
        mock.patch.object(torch.compiler, "is_compiling", return_value=True),
        torch.no_grad(),
    ):
        arg_tensors = [
            tpu_torch_compile.placeholder(
                placeholder_shape_for_dtype(s.shape, s.dtype),
                torch_dtype(s.dtype),
                False,
            )
            for s in arg_specs
        ]
        # Clone placeholder args before invoking `fn` so in-place ops (e.g.
        # `kv_cache.copy_(new_kv_cache)`) do not attach deferred ops to the
        # placeholder arguments passed to `traverse_and_compile`.
        mapped_args = [t.clone() for t in arg_tensors]
        raw_out = fn(*mapped_args)
        if isinstance(raw_out, torch.Tensor):
            result_tensors = [raw_out]
        elif isinstance(raw_out, (tuple, list)):
            result_tensors = [t for t in raw_out if isinstance(t, torch.Tensor)]
        else:
            raise TypeError(
                f"Expected torch.Tensor or sequence of torch.Tensor from {fn}, "
                f"got {type(raw_out).__name__}"
            )
        compile_result = tpu_torch_compile.traverse_and_compile(
            result_tensors=result_tensors,
            argument_tensors=arg_tensors,
            build_mlir_module=True,
            donated_inputs=[int(i) for i in donate_argnums],
            module_name=module_name,
        )
    if compile_result.module is None:
        raise RuntimeError(
            f"traverse_and_compile produced an empty MLIR module for {module_name}"
        )
    raw_mlir = tpu_torch_compile.serialize_mlir_text(compile_result.module)
    return normalize_mlir_text(raw_mlir)


def lower_abstract_params_mlir(
    param_items: Sequence[tuple[str, api.ShapeDtypeStruct]],
) -> str:
    """Lowers the `abstract_params.mlir` identity, input `i` aliased to output `i`."""
    specs = [spec for _, spec in param_items]
    donate_argnums = tuple(range(len(specs)))
    mlir_text = lower_torch_callable_to_mlir(
        lambda *args: args,
        specs,
        donate_argnums=donate_argnums,
        module_name="abstract_params",
    )
    return set_aliasing_outputs(mlir_text, {i: i for i in donate_argnums})


def lower_torch_forward_to_mlir(
    model: api.ExportableTextOnlyLLM,
    *,
    user_inputs: Sequence[tuple[str, tuple[int, ...] | int]],
    forward_names: Sequence[str],
    params_map: Mapping[str, api.ShapeDtypeStruct],
    state_specs: Sequence[api.ShapeDtypeStruct],
    bucket_size: int,
    weight_reshapes: Mapping[str, tuple[int, ...]] | None = None,
    trailing_user_inputs: Sequence[tuple[str, tuple[int, ...] | int]] = (),
    taps: Mapping[str, torch.nn.Module] | None = None,
    tap_names: list[str] | None = None,
) -> str:
    """Lowers `model.forward` for `bucket_size` to StableHLO MLIR text via TorchTPU.

    `@main` takes the user inputs, the weights, the states, and then the
    `trailing_user_inputs`, which are passed to `model.forward` by name like the
    user inputs. `weight_reshapes` gives the shape `model.forward` expects for
    weights whose argument is lowered with another shape (a per-device constant
    is a `[1, ...]` shard of its global array). State `i` is donated to result `i`.
    `@main` returns the updated states, `hidden_states` and any further
    intermediates `model.forward` returns after it.

    With `taps`, `@main` also returns what each tapped module returns
    (`record_module_outputs`), after the forward's own results; their names go
    to `tap_names`, in result order.
    """
    reshapes = dict(weight_reshapes or {})
    num_user = len(user_inputs)
    num_weights = len(forward_names)
    state_start = num_user + num_weights
    donate_argnums = tuple(range(state_start, state_start + len(state_specs)))

    num_states = len(state_specs)
    trailing_start = state_start + num_states

    def _i32_specs(
        inputs: Sequence[tuple[str, tuple[int, ...] | int]],
    ) -> list[api.ShapeDtypeStruct]:
        return [
            api.ShapeDtypeStruct(
                (shape_or_len,)
                if isinstance(shape_or_len, int)
                else tuple(shape_or_len),
                "i32",
            )
            for _, shape_or_len in inputs
        ]

    user_specs = _i32_specs(user_inputs)
    weight_specs = [
        api.ShapeDtypeStruct(
            tuple(int(d) for d in params_map[n].shape),
            dtype_name(params_map[n].dtype),
        )
        for n in forward_names
    ]
    all_specs = [
        *user_specs,
        *weight_specs,
        *state_specs,
        *_i32_specs(trailing_user_inputs),
    ]

    def _torch_forward_entry(*args: torch.Tensor) -> tuple[torch.Tensor, ...]:
        user_args = {name: args[i] for i, (name, _) in enumerate(user_inputs)}
        for i, (name, _) in enumerate(trailing_user_inputs):
            user_args[name] = args[trailing_start + i]
        w_dict = {forward_names[i]: args[num_user + i] for i in range(num_weights)}
        for name, shape in reshapes.items():
            if name in w_dict:
                w_dict[name] = w_dict[name].reshape(shape)
        kv_caches = list(args[state_start:trailing_start])
        with record_module_outputs(taps or {}) as recorded:
            updated_kvs, hidden_states, *extras = model.forward(
                w_dict,
                kv_caches,
                **user_args,
            )
        if tap_names is not None:
            tap_names[:] = [n for n, _ in recorded]
        return (*updated_kvs, hidden_states, *extras, *(t for _, t in recorded))

    mlir_text = lower_torch_callable_to_mlir(
        _torch_forward_entry,
        all_specs,
        donate_argnums=donate_argnums,
        module_name=f"forward{'_debug' if taps else ''}_bucket{bucket_size}",
    )
    return set_aliasing_outputs(
        mlir_text, {arg: i for i, arg in enumerate(donate_argnums)}
    )


def lower_torch_draft_to_mlir(
    model: api.ExportableTextOnlyLLM,
    *,
    draft_fn: str,
    user_inputs: Sequence[tuple[str, tuple[int, ...] | int]],
    weight_names: Sequence[str],
    params_map: Mapping[str, api.ShapeDtypeStruct],
    state_specs: Sequence[api.ShapeDtypeStruct],
    intermediates: Sequence[tuple[str, api.ShapeDtypeStruct]],
    bucket_size: int,
    weight_reshapes: Mapping[str, tuple[int, ...]] | None = None,
    taps: Mapping[str, torch.nn.Module] | None = None,
    tap_names: list[str] | None = None,
    draft_slots: int | None = None,
) -> str:
    """Lowers the drafter `model.<draft_fn>` for `bucket_size` to StableHLO MLIR.

    `@main` takes the user inputs (the forward controls, the shifted
    `input_ids` and `last_token_indices`), the weights, the drafter's states
    and then the forward's `intermediates` it reads (`hidden_states` for an MTP
    layer), each passed to `draft_fn` by name. It returns the updated states,
    each donated by its input, and `draft_tokens`, then the `taps`' results as
    in `lower_torch_forward_to_mlir`. With `draft_slots` `N`, the draft runs for
    the first `N` requests only (`draft_fn`'s `draft_slots`).
    """
    reshapes = dict(weight_reshapes or {})
    num_user = len(user_inputs)
    num_weights = len(weight_names)
    state_start = num_user + num_weights
    num_states = len(state_specs)
    donate_argnums = tuple(range(state_start, state_start + num_states))
    intermediate_start = state_start + num_states

    all_specs = [
        *(
            api.ShapeDtypeStruct(
                (shape,) if isinstance(shape, int) else tuple(shape), "i32"
            )
            for _, shape in user_inputs
        ),
        *(
            api.ShapeDtypeStruct(
                tuple(int(d) for d in params_map[n].shape),
                dtype_name(params_map[n].dtype),
            )
            for n in weight_names
        ),
        *state_specs,
        *(spec for _, spec in intermediates),
    ]
    draft = getattr(model, draft_fn)

    def _torch_draft_entry(*args: torch.Tensor) -> tuple[torch.Tensor, ...]:
        user_args = {name: args[i] for i, (name, _) in enumerate(user_inputs)}
        for i, (name, _) in enumerate(intermediates):
            user_args[name] = args[intermediate_start + i]
        slot_args = {} if draft_slots is None else {"draft_slots": draft_slots}
        w_dict = {weight_names[i]: args[num_user + i] for i in range(num_weights)}
        for name, shape in reshapes.items():
            if name in w_dict:
                w_dict[name] = w_dict[name].reshape(shape)
        with record_module_outputs(taps or {}) as recorded:
            updated_kvs, draft_tokens = draft(
                w_dict,
                list(args[state_start:intermediate_start]),
                **user_args,
                **slot_args,
            )
        if tap_names is not None:
            tap_names[:] = [n for n, _ in recorded]
        return (*updated_kvs, draft_tokens, *(t for _, t in recorded))

    mlir_text = lower_torch_callable_to_mlir(
        _torch_draft_entry,
        all_specs,
        donate_argnums=donate_argnums,
        module_name=(
            f"draft{'_debug' if taps else ''}_bucket{bucket_size}"
            + (f"_slots{draft_slots}" if draft_slots is not None else "")
        ),
    )
    return set_aliasing_outputs(
        mlir_text, {arg: i for i, arg in enumerate(donate_argnums)}
    )
