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
"""Main's batched RPA kernel tests (tests/kernels/experimental/batched_rpa),
run against the Qwen3.8-2.4T decode copy.

Main's modules import the shared kernel package by name. Each is loaded again
from its file here with that name bound to the copy (`_load_against_copy`), so
every check runs the copy's kernel against main's references: prefill, mixed
and decode distributions, speculative windows, context parallelism, quantized
KV caches and the schedule's structure. The copy lags main where its README's
"Behind main" says so: `test_rpa_metadata_schedule_empty_count_writes_only_scalars`
checks #4762's filled-step schedule flush, which the copy does not have, and
is left out.
"""

import importlib
import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import tests.kernels.experimental.batched_rpa as main_suites

MAIN_PACKAGE = "vllm_torchtpu.kernels.experimental.batched_rpa"
COPY_PACKAGE = "vllm_torchtpu.models.qwen3_5.experimental.kernels.batched_rpa"
# The package's modules that main's tests import.
SUBMODULES = (
    "bref_override",
    "configs",
    "flash_attention",
    "kernel",
    "pipeline",
    "schedule",
    "schedule_cp",
    "stitch_utils",
    "utils",
    "wrapper",
)
SUITE_DIR = Path(main_suites.__file__).resolve().parent
HELPERS = f"{main_suites.__name__}.batched_rpa_test_utils"
# Main's tests the copy is not held to, with the reason.
LEFT_OUT = {
    "test_rpa_metadata_schedule_empty_count_writes_only_scalars": (
        "#4762's filled-step schedule flush, not in the copy"
    ),
}


def _load_against_copy(name: str, extra: dict[str, ModuleType]) -> ModuleType:
    """Main's test module ``name``, executed with the shared package's module
    names (and ``extra``) bound to the copy's modules in `sys.modules` while
    it imports; the bindings are restored afterwards."""
    copy = importlib.import_module(COPY_PACKAGE)
    bound = {MAIN_PACKAGE: copy, **extra}
    for sub in SUBMODULES:
        bound[f"{MAIN_PACKAGE}.{sub}"] = importlib.import_module(
            f"{COPY_PACKAGE}.{sub}"
        )
    saved = {key: sys.modules.get(key) for key in bound}
    sys.modules.update(bound)
    try:
        spec = importlib.util.spec_from_file_location(
            f"{__name__}.{name}", SUITE_DIR / f"{name}.py"
        )
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        for key, value in saved.items():
            if value is None:
                sys.modules.pop(key, None)
            else:
                sys.modules[key] = value
    return module


def _marks(module: ModuleType) -> list:
    marks = getattr(module, "pytestmark", [])
    return list(marks) if isinstance(marks, list | tuple) else [marks]


_helpers = _load_against_copy("batched_rpa_test_utils", {})
_SUITES = (
    "correctness_test",
    "test_correctness_cp",
    "test_correctness_per_token_quantization",
    "test_dcp_vmem",
    "test_noncausal_mask",
    "test_seq_along_lane_parity",
    "test_skip_empty_rpam",
    "test_speculative_decode",
    "test_stacked_rpa_kv_writeback",
    "test_widened_stitch",
)

# Main's modules as loaded here, by name.
_LOADED: dict[str, ModuleType] = {"batched_rpa_test_utils": _helpers}

for _suite in _SUITES:
    _module = _load_against_copy(_suite, {HELPERS: _helpers})
    _LOADED[_suite] = _module
    _module_marks = _marks(_module)
    for _name, _obj in vars(_module).items():
        if _name in LEFT_OUT:
            continue
        if isinstance(_obj, type) and _name.endswith("Test"):
            # Main's absltest classes; two modules name theirs alike.
            _copy_name = f"{_suite}_{_name}_OnCopy"
            _attrs = {"__module__": __name__, "__qualname__": _copy_name}
            if _module_marks:
                _attrs["pytestmark"] = _module_marks
            globals()[_copy_name] = type(_copy_name, (_obj,), _attrs)
        elif _name.startswith("test_") and callable(_obj):
            for _mark in _module_marks:
                _obj = _mark(_obj)
            assert _name not in globals(), _name
            globals()[_name] = _obj
        elif hasattr(_obj, "_fixture_function_marker") or type(_obj).__name__ in (
            "FixtureFunctionDefinition",
            "FixtureFunctionMarker",
        ):
            # Fixtures the module's tests take (`tpu7x_info`, `mesh`).
            assert _name not in globals(), _name
            globals()[_name] = _obj


def test_main_suites_run_the_copy():
    """Every kernel module, function and class the loaded suites import is the
    copy's, and main's own modules keep their names in `sys.modules`
    afterwards."""
    for suite, module in _LOADED.items():
        origins = {}
        for name, value in vars(module).items():
            origin = (
                value.__name__
                if isinstance(value, ModuleType)
                else getattr(value, "__module__", None)
            )
            if isinstance(origin, str) and origin.startswith(
                (MAIN_PACKAGE, COPY_PACKAGE)
            ):
                origins[name] = origin
        assert origins, suite
        for name, origin in origins.items():
            assert origin.startswith(COPY_PACKAGE), (suite, name, origin)
    main = importlib.import_module(f"{MAIN_PACKAGE}.wrapper")
    assert main.__name__ == f"{MAIN_PACKAGE}.wrapper"
    assert main is not importlib.import_module(f"{COPY_PACKAGE}.wrapper")
