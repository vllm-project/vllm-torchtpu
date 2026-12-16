"""Regression tests ensuring every ``fused_moe_func*`` wrapper forwards all args,
especially ``halfcube_ep8`` in ``fused_moe_func_overlap``.

Root cause of long-context Half-Cube prefill accuracy corruption:
``fused_moe_func_overlap`` accepted
``halfcube_ep8: bool = False`` in its signature but omitted
``halfcube_ep8=halfcube_ep8`` when calling ``_fused_moe_func_impl``. Under
``ERGO_R2_HALFCUBE_PREFILL_EP8=1`` with ``ERGO_PREFILL_ULYSSES_QKV=0``
(``do_prefetch_wqkv=False``, ``return_early_gate=False``), all 63 MoE layers
(and Layer 63 even when ``do_prefetch_wqkv=True``) silently ran R=2 diffusion
(``halfcube_ep8=False``), routing 50% of local Half-Cube tokens to the remote
replica outside the 8-core local reduce-scatter.
"""

from __future__ import annotations

import ast
import importlib
import sys
import types
from pathlib import Path
from unittest import mock

import jax.numpy as jnp
import pytest

_SRC_ROOT = Path(__file__).resolve().parents[3] / "src"
_FUSED_MOE_GMM_PATH = _SRC_ROOT / "vllm_torchtpu" / "layers" / "core" / "fused_moe_gmm.py"


def _load_fused_moe_gmm():
    """Import ``fused_moe_gmm`` without pulling ``torch`` via ``layers/__init__.py``."""
    if "vllm_torchtpu.layers.core.fused_moe_gmm" in sys.modules:
        return sys.modules["vllm_torchtpu.layers.core.fused_moe_gmm"]
    try:
        return importlib.import_module("vllm_torchtpu.layers.core.fused_moe_gmm")
    except ModuleNotFoundError as exc:
        if exc.name != "torch":
            raise
    for pkg_name, pkg_dir in (
        ("vllm_torchtpu", _SRC_ROOT / "vllm_torchtpu"),
        ("vllm_torchtpu.layers", _SRC_ROOT / "vllm_torchtpu" / "layers"),
        ("vllm_torchtpu.layers.core", _SRC_ROOT / "vllm_torchtpu" / "layers" / "core"),
    ):
        if pkg_name not in sys.modules:
            mod = types.ModuleType(pkg_name)
            mod.__path__ = [str(pkg_dir)]  # type: ignore[attr-defined]
            sys.modules[pkg_name] = mod
    return importlib.import_module("vllm_torchtpu.layers.core.fused_moe_gmm")


def test_all_fused_moe_func_wrappers_forward_all_args() -> None:
    """Every ``fused_moe_func*`` wrapper must forward every parameter to
    ``_fused_moe_func_impl`` (including ``halfcube_ep8``)."""
    src = _FUSED_MOE_GMM_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src)

    checked = 0
    for node in tree.body:
        if not (isinstance(node, ast.FunctionDef) and node.name.startswith("fused_moe_func")):
            continue
        arg_names = [a.arg for a in node.args.args + node.args.kwonlyargs]
        assert "halfcube_ep8" in arg_names, (
            f"{node.name} missing halfcube_ep8 in signature"
        )
        impl_calls = [
            sub
            for sub in ast.walk(node)
            if isinstance(sub, ast.Call)
            and getattr(sub.func, "id", getattr(sub.func, "attr", ""))
            == "_fused_moe_func_impl"
        ]
        assert len(impl_calls) == 1, (
            f"{node.name} expected 1 _fused_moe_func_impl call, found {len(impl_calls)}"
        )
        call = impl_calls[0]
        kw_map = {kw.arg: kw.value for kw in call.keywords}
        assert "halfcube_ep8" in kw_map, (
            f"{node.name} (line {node.lineno}) dropped halfcube_ep8=halfcube_ep8 "
            f"when calling _fused_moe_func_impl!"
        )
        assert isinstance(kw_map["halfcube_ep8"], ast.Name) and (
            kw_map["halfcube_ep8"].id == "halfcube_ep8"
        )
        body_used_names = {
            sub.id
            for sub in ast.walk(node)
            if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load)
        }
        missing = [a for a in arg_names if a not in body_used_names]
        assert not missing, (
            f"{node.name} (line {node.lineno}) has unused/unforwarded args: {missing}"
        )
        checked += 1

    assert checked >= 13, f"Expected >= 13 fused_moe_func* wrappers, checked {checked}"


@pytest.mark.parametrize("halfcube_ep8", [False, True])
def test_fused_moe_func_overlap_runtime_forwards_halfcube_ep8(
    halfcube_ep8: bool,
) -> None:
    """Directly invoke ``fused_moe_func_overlap.__wrapped__`` and assert
    ``halfcube_ep8`` is forwarded verbatim to ``_fused_moe_func_impl``."""
    fused_moe_gmm = _load_fused_moe_gmm()
    captured: dict[str, object] = {}

    def _fake_impl(*args, **kwargs):
        captured.update(kwargs)
        return (args[0], kwargs["overlap_tensor"])

    x = jnp.zeros((16, 128), dtype=jnp.bfloat16)
    w1 = jnp.zeros((2, 128, 128), dtype=jnp.bfloat16)
    w2 = jnp.zeros((2, 128, 128), dtype=jnp.bfloat16)
    tw = jnp.ones((16, 1), dtype=jnp.bfloat16)
    ti = jnp.zeros((16, 1), dtype=jnp.int32)
    ov = jnp.zeros((16, 128), dtype=jnp.bfloat16)

    with mock.patch.object(fused_moe_gmm, "_fused_moe_func_impl", side_effect=_fake_impl):
        out, ov_out = fused_moe_gmm.fused_moe_func_overlap.__wrapped__(
            x,
            w1,
            w2,
            None,
            None,
            None,
            None,
            tw,
            ti,
            None,
            None,
            None,
            ov,
            topk=1,
            use_ep=True,
            ep_num_replicas=2,
            ep_size=16,
            halfcube_ep8=halfcube_ep8,
        )

    assert out.shape == x.shape
    assert ov_out.shape == ov.shape
    assert captured["halfcube_ep8"] is halfcube_ep8
    assert captured["ep_num_replicas"] == 2
    assert captured["ep_size"] == 16


@pytest.mark.parametrize("halfcube_ep8", [False, True])
def test_fused_moe_func_overlap_matches_dual_overlap_halfcube_arg(
    halfcube_ep8: bool,
) -> None:
    """Verify ``fused_moe_func_overlap`` and ``fused_moe_func_dual_overlap``
    forward identical ``halfcube_ep8`` and EP settings."""
    fused_moe_gmm = _load_fused_moe_gmm()
    seen: list[dict[str, object]] = []

    def _fake_impl(*args, **kwargs):
        seen.append(dict(kwargs))
        if kwargs.get("return_early_gate"):
            return (args[0], args[0], kwargs["overlap_tensor"])
        return (args[0], kwargs["overlap_tensor"])

    x = jnp.zeros((16, 128), dtype=jnp.bfloat16)
    w = jnp.zeros((2, 128, 128), dtype=jnp.bfloat16)
    tw = jnp.ones((16, 1), dtype=jnp.bfloat16)
    ti = jnp.zeros((16, 1), dtype=jnp.int32)
    ov = jnp.zeros((16, 128), dtype=jnp.bfloat16)

    with mock.patch.object(fused_moe_gmm, "_fused_moe_func_impl", side_effect=_fake_impl):
        fused_moe_gmm.fused_moe_func_overlap.__wrapped__(
            x, w, w, None, None, None, None, tw, ti, None, None, None, ov,
            topk=1, use_ep=True, ep_num_replicas=2, ep_size=16,
            halfcube_ep8=halfcube_ep8,
        )
        fused_moe_gmm.fused_moe_func_dual_overlap.__wrapped__(
            x, w, w, None, None, None, None, tw, ti, None, None, None, ov,
            topk=1, use_ep=True, ep_num_replicas=2, ep_size=16,
            halfcube_ep8=halfcube_ep8,
        )

    assert len(seen) == 2
    assert seen[0]["halfcube_ep8"] is halfcube_ep8
    assert seen[1]["halfcube_ep8"] is halfcube_ep8
    assert seen[0]["ep_num_replicas"] == seen[1]["ep_num_replicas"] == 2
    assert seen[0]["ep_size"] == seen[1]["ep_size"] == 16
