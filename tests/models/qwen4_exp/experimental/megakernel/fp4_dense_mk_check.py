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
"""Run the QWEN4_EXP_FP4_DENSE megakernel tests without pytest (images that ship
without it, e.g. the Exos bench image):

    python3 tests/models/qwen4_exp/experimental/megakernel/fp4_dense_mk_check.py

Each test module is imported under a scoped `pytest` stub (marks pass through,
`raises` / `skip` / `fixture` work; the stub leaves `sys.modules` right after the
import), then the selected tests run with a minimal `monkeypatch`. Exit status is the
number of failed tests.
"""

from __future__ import annotations

import contextlib
import importlib.util
import os
import sys
import time
import traceback
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[5]
HERE = Path(__file__).resolve().parent


class _Skip(Exception):
    pass


class _Mark:
    def __getattr__(self, _name):
        def factory(*a, **k):
            if len(a) == 1 and callable(a[0]) and not k:
                return a[0]
            return lambda f: f

        return factory


@contextlib.contextmanager
def _raises(exc, match=None):
    try:
        yield
    except exc as e:  # noqa: B902
        if match is not None:
            import re

            assert re.search(match, str(e)), (match, str(e))
        return
    raise AssertionError(f"DID NOT RAISE {exc}")


def _skip(reason=""):
    raise _Skip(reason)


def _fixture(*a, **k):
    if len(a) == 1 and callable(a[0]):
        return a[0]
    return lambda f: f


def _stub() -> types.ModuleType:
    m = types.ModuleType("pytest")
    m.mark = _Mark()
    m.raises = _raises
    m.skip = _skip
    m.fixture = _fixture
    m.param = lambda *a, **k: a
    return m


def _load(path: Path):
    prev = sys.modules.get("pytest")
    sys.modules["pytest"] = _stub()
    try:
        name = "fp4chk_" + path.stem
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        if prev is None:
            sys.modules.pop("pytest", None)
        else:
            sys.modules["pytest"] = prev


class MonkeyPatch:
    def __init__(self) -> None:
        self._env: list[tuple[str, str | None]] = []
        self._attr: list[tuple[object, str, object]] = []

    def setenv(self, k: str, v: str) -> None:
        self._env.append((k, os.environ.get(k)))
        os.environ[k] = v

    def delenv(self, k: str, raising: bool = True) -> None:
        self._env.append((k, os.environ.get(k)))
        if k in os.environ:
            del os.environ[k]
        elif raising:
            raise KeyError(k)

    def setattr(self, obj, name, value, raising=True) -> None:
        if isinstance(obj, str):  # "module.attr" form
            mod_name, _, attr = obj.rpartition(".")
            value, name, obj = name, attr, importlib.import_module(mod_name)
        self._attr.append((obj, name, getattr(obj, name)))
        setattr(obj, name, value)

    def undo(self) -> None:
        for obj, name, v in reversed(self._attr):
            setattr(obj, name, v)
        for k, v in reversed(self._env):
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        self._env.clear()
        self._attr.clear()


def main() -> int:
    sys.path.insert(0, str(ROOT))
    os.environ.pop("QWEN4_EXP_FP4_DENSE", None)
    pack = _load(HERE / "runtime" / "test_qwen38_fp4_pack.py")
    ws = _load(HERE / "test_wholestep.py")
    cases = [
        (pack, "test_scale_fields", {}),
        (pack, "test_fp4_decl", {}),
        (pack, "test_pack_dense_codes_and_scales_are_quant_kn", {}),
        (pack, "test_pack_dense_reproduces_fp4_checkpoint_codes", {}),
        (pack, "test_fp4_operand_is_native_float4", {}),
        (pack, "test_test_packer_matches_runtime_quantizer", {}),
        (ws, "test_two_groups_identical_experts_match_reference", {}),
        (ws, "test_two_groups_fp8_hc_weights_match_reference", {}),
        (ws, "test_two_groups_fp4_dense_weights_match_reference", {"mp": True}),
        (ws, "test_two_groups_on_tpu", {"mp": True, "fp4": False}),
        (ws, "test_two_groups_on_tpu", {"mp": True, "fp4": True}),
    ]
    only = set(sys.argv[1:])
    # Usage on a TPU host: run the TPU group, then `JAX_PLATFORMS=cpu
    # XLA_FLAGS=--xla_force_host_platform_device_count=8 ... match_reference
    # test_test_packer` for the interpret-mode and CPU cross-check group.
    failed = 0
    for mod, name, kw in cases:
        label = name + ("" if "fp4" not in kw else f"[fp4={kw['fp4']}]")
        if only and not any(o in label for o in only):
            continue
        mp = MonkeyPatch()
        args = []
        if kw.get("mp"):
            args.append(mp)
        kwargs = {k: v for k, v in kw.items() if k != "mp"}
        t0 = time.time()
        try:
            getattr(mod, name)(*args, **kwargs)
            print(f"PASSED {label} ({time.time() - t0:.1f} s)", flush=True)
        except _Skip as e:
            print(f"SKIPPED {label}: {e}", flush=True)
        except Exception:  # noqa: BLE001
            failed += 1
            print(f"FAILED {label} ({time.time() - t0:.1f} s)", flush=True)
            traceback.print_exc()
        finally:
            mp.undo()
    print(f"SUMMARY failed={failed}", flush=True)
    return failed


if __name__ == "__main__":
    sys.exit(main())
