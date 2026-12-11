#!/usr/bin/env python3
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
"""Offline CPU AOT exporter for Qwen3.8-Flash W0 whole-step decode programs.

Builds a ``bottomup.compose.step_serve.StepServe`` plan step for TPU lowering
without attaching to a TPU device and writes the Portable StableHLO artifact,
packed per-rank static tables, optional device-fill artifact, JSON sidecars,
and manifest consumed by ``vllm_torchtpu.runner.w0_program.StepServeProgram``.

Because the sidecar key pins ``jax``, ``jaxlib``, ``libtpu``, ``torch_tpu``,
``LIBTPU_INIT_ARGS``, ``CMP_TARGET_HARDWARE``, ``rank_order``, and
``fori_patch``, run this script inside the exact container image and flag set
used for decode serving.

Example (``w0b-eng-mo``, ``max_num_seqs=64``)::

    docker run --rm -i \\
      -v /path/to/w0root:/w0root:rw \\
      -v /path/to/vllm-torchtpu:/src/vllm-torchtpu:ro \\
      -e JAX_PLATFORMS=cpu \\
      -e TPU_MK_PROGRAM_ROOT=/w0root \\
      -e CMP_TARGET_HARDWARE=v7x-2x2x1 \\
      -e PYTHONPATH=/src/vllm-torchtpu/src \\
      -e LIBTPU_INIT_ARGS="--xla_tpu_dvfs_p_state=7 \\
        --xla_tpu_enable_sparse_core_collective_offload_reduce_scatter=false \\
        --xla_tpu_sparse_core_all_gather_offload_min_size_in_bytes=67108864 \\
        --xla_tpu_sparse_core_all_reduce_offload_min_size_in_bytes=67108864 \\
        --xla_tpu_use_dynamic_smem_negotiation=true \\
        --xla_tpu_use_enhanced_launch_barrier=true \\
        --xla_tpu_use_minor_sharding_for_major_trivial_input=true" \\
      <serving-image> \\
      python3 /src/vllm-torchtpu/tools/export_w0_program.py \\
        --snap tmp/v2-compare/cmp-flashtilebound/snap/f23e1b73a \\
        --plan tmp/v2-compare/cmp-w0host/plans/batch-store-fill.json \\
        --step w0b-eng-mo \\
        --out-dir tmp/v2-compare/cmp-flashtilebound/data/store

For ``max_num_seqs=32``, pass ``--plan
tmp/v2-compare/cmp-w32key/plans/batch-store-fill32.json --step w32-eng``.

Outputs under ``<root>/<out-dir>/`` (never overwriting a different key):
  - ``<key>.mlirbc`` and ``<key>.json``
  - ``<key>.static.npy`` (shape ``[ranks, pack_len]``, dtype ``int32``)
  - ``<key>.fill.mlirbc`` and ``<key>.fill.json`` (when ``device_fill`` is on)
  - ``<root>/w0-<key[:8]>.json`` (or ``--manifest``)

Serving workers select the manifest with ``TPU_MK_PROGRAM_ROOT``,
``CMP_TARGET_HARDWARE``, ``VLLM_TPU_W0=serve`` (or ``shadow``), and
``VLLM_TPU_W0_PROGRAM=w0-<key[:8]>.json`` (plus ``VLLM_TPU_W0_SERVE_UNWALKED=1``
for unwalked manifests; validate numerics via ``shadow`` or eval first).
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any

# Apply LIBTPU_INIT_ARGS defaults before importing JAX or w0_program.
from vllm_torchtpu import env_override

_AXIS = "d"
_QWEN38_LAYERS = 48
_QWEN38_HIDDEN = 2560
_QWEN38_HC = 4
_QWEN38_RATIO = 4
_QWEN38_TOKEN_TOPK = 2048
_QWEN38_LAYER_TYPES = tuple(
    "full_attention" if (i + 1) % 4 == 0 else "linear_attention"
    for i in range(_QWEN38_LAYERS)
)


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        os.replace(tmp_name, path)
    except BaseException:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    text = json.dumps(payload, indent=1) + "\n"
    _atomic_write_bytes(path, text.encode("utf-8"))


def _atomic_write_npy(path: Path, array: Any) -> None:
    import numpy as np

    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as fh:
            np.save(fh, array)
        os.replace(tmp_name, path)
    except BaseException:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def _resolve_under(root: Path, rel_or_abs: str) -> Path:
    path = Path(rel_or_abs)
    return path.resolve() if path.is_absolute() else (root / path).resolve()


def _parse_mesh_order(raw: str) -> list[int]:
    return [int(tok.strip()) for tok in raw.split(",") if tok.strip()]


def _item_kernel_map(serve: Any, kernels_mod: Any) -> dict[str, str]:
    emitters = [b for b in serve.builts if getattr(b, "emitter", None) is not None]
    mapping: dict[str, str] = {}
    for idx, built in enumerate(emitters):
        kernel_name = kernels_mod.sanitize(built.kernel_name)
        for item_name in built.emitter.items:
            key = item_name if len(emitters) == 1 else f"{item_name}@part{idx}"
            mapping[key] = kernel_name
    return mapping


def _build_call_form_and_avals(
    serve: Any,
    ss: Any,
    form: list[tuple[str, str, list[str]]],
    static_len: int,
    ranks: int,
    sharding: Any,
) -> tuple[list[dict[str, Any]], list[Any]]:
    import jax
    import jax.numpy as jnp
    import numpy as np

    inputs_map = {
        name: (tuple(int(d) for d in raw_shape), raw_dtype)
        for name, raw_shape, raw_dtype in serve.inputs
    }
    light_tabs: dict[str, Any] | None = None
    float_tabs: set[str] | None = None
    emit_mod: Any = None
    call_form: list[dict[str, Any]] = []
    avals: list[Any] = []
    for arg, role, names in form:
        if arg == ss.STATIC_PACK:
            shape = (static_len,)
            dtype = jnp.dtype(jnp.int32)
        elif role == "table":
            if light_tabs is None or float_tabs is None or emit_mod is None:
                light_tabs = ss.light_tables(serve.db, 0)
                float_tabs = serve.float_tables()
                emit_mod = importlib.import_module("bottomup.core.emit")
            size = int(np.asarray(light_tabs[arg]).size) if arg in light_tabs else 0
            cap = max(int(b.table_caps.get(arg) or 0) for b in serve.builts)
            shape = (int(emit_mod.table_len(max(size, cap))),)
            dtype = jnp.dtype(jnp.float32 if arg in float_tabs else jnp.int32)
        elif role == "zero":
            shape = (1,)
            dtype = jnp.dtype(jnp.uint32)
        else:
            name = names[0]
            if name in serve.part_ops:
                shape = tuple(int(d) for d in serve.engine_shape(name))
                dtype = jnp.dtype(serve.part_ops[name][1])
            else:
                shape, raw_dtype = inputs_map[name]
                dtype = jnp.dtype(raw_dtype)
        call_form.append(
            {
                "arg": arg,
                "role": role,
                "operands": list(names),
                "shape": list(shape),
                "dtype": str(dtype),
            }
        )
        global_shape = (ranks * shape[0], *shape[1:])
        avals.append(jax.ShapeDtypeStruct(global_shape, dtype, sharding=sharding))
    return call_form, avals


def _verify_manifest(
    manifest_path: Path,
    cfg: dict[str, Any],
    requests: int,
    ranks: int,
    pool_pages: int,
    rank_order: list[int],
    static_len: int,
    mesh: Any,
) -> None:
    from vllm_torchtpu.runner import w0_interface as wi
    from vllm_torchtpu.runner import w0_program

    rows = int(cfg["rows"])
    if rows % requests != 0:
        raise RuntimeError(f"rows {rows} is not divisible by requests {requests}")
    binding = wi.Binding(
        rows=rows,
        requests=requests,
        window=rows // requests,
        hidden=_QWEN38_HIDDEN,
        hc=_QWEN38_HC,
        num_layers=_QWEN38_LAYERS,
        layer_types=_QWEN38_LAYER_TYPES,
        ratio=_QWEN38_RATIO,
        token_topk=_QWEN38_TOKEN_TOPK,
        tp=ranks,
        sink_rows=rows + 1,
        pool_pages=pool_pages,
        start_layer=int(cfg["start_layer"]),
    )
    program = w0_program.StepServeProgram.load(
        str(manifest_path),
        binding,
        mesh=mesh,
        axis=_AXIS,
        mesh_order=tuple(rank_order),
    )
    assert program.module is not None
    assert program.spec.export_key is not None
    w0_program.check_kernels(
        program, program.spec.export_key, program.module, fake=False
    )
    found = w0_program.module_kernels(Path(program.module).read_bytes())
    unwritten = w0_program.lanes_unwritten(program, found)
    if unwritten:
        raise RuntimeError(f"unwritten declared lanes: {'; '.join(unwritten)}")
    if program.fill_export is not None:
        program.fill_export.check_kernels(program.side)
        w0_program.stored_call(
            program.fill_export.module, program.fill_export.side, _AXIS, ranks
        )
    w0_program.check_real_chip_arm(program, fake=False)
    w0_program.check_live_tables(program, fake=False)
    w0_program.stored_call(program.module, program.side, _AXIS, ranks)
    for rank in range(ranks):
        pack = program.stored_static(rank)
        if pack.shape != (static_len,):
            raise RuntimeError(
                f"rank {rank} static pack shape {pack.shape} != {(static_len,)}"
            )


def _resolve_start_layer(plan_cfg: dict[str, Any], override: int | None) -> int:
    if override is not None:
        return int(override)
    if "start_layer" in plan_cfg:
        return int(plan_cfg["start_layer"])
    return 0 if plan_cfg.get("ple_served") is not None else 1


def _export(args: argparse.Namespace) -> Path:
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.experimental import topologies

    from vllm_torchtpu.runner import w0_program

    env_override._patch_jax_pallas_fori_lowering()
    if not w0_program.fori_patch_applied():
        raise RuntimeError(
            "Pallas fori_loop lowering patch did not apply; refusing to export "
            "an unpatched artifact"
        )

    root_raw = args.root_dir or os.environ.get(w0_program.ROOT_ENV, "")
    if not root_raw:
        raise RuntimeError(f"pass --root-dir or set {w0_program.ROOT_ENV}")
    root = Path(root_raw).resolve()
    os.environ[w0_program.ROOT_ENV] = str(root)

    snap_dir = _resolve_under(root, args.snap)
    rev = args.rev or (snap_dir / "REV").read_text(encoding="utf-8").strip()
    plan_path = _resolve_under(root, args.plan)
    out_dir = _resolve_under(root, args.out_dir)

    ss = w0_program.import_snapshot(str(snap_dir), rev)
    kernels_mod = importlib.import_module("bottomup.driver.kernels")

    plan_cfg = w0_program.plan_config(str(plan_path), args.step)
    requests = (
        args.requests if args.requests is not None else int(plan_cfg["live_reqs"])
    )
    ranks = args.ranks if args.ranks is not None else int(plan_cfg["ranks"])
    pool_pages = (
        args.pool_pages if args.pool_pages is not None else int(plan_cfg["pool_pages"])
    )
    mesh_order = (
        _parse_mesh_order(args.mesh_order)
        if args.mesh_order is not None
        else [int(r) for r in plan_cfg["mesh_order"]]
    )
    start_layer = _resolve_start_layer(plan_cfg, args.start_layer)
    cfg = ss.serve_config(
        plan_cfg,
        requests=requests,
        start_layer=start_layer,
        pool_pages=pool_pages,
        mesh_order=mesh_order,
    )

    t0 = time.monotonic()
    serve = ss.StepServe(cfg, ranks=ranks, root=str(root))
    build_s = time.monotonic() - t0
    print(f"[w0-export] built step {args.step} in {build_s:.1f}s", flush=True)

    t_static = time.monotonic()
    pack0, static_layout_raw = serve.pack_static(0)
    packs = [np.asarray(pack0, dtype=np.int32)]
    for rank in range(1, ranks):
        pack_r, _ = serve.pack_static(rank)
        packs.append(np.asarray(pack_r, dtype=np.int32))
    static_arr = np.stack(packs, axis=0)
    static_pack_s = time.monotonic() - t_static
    static_len = int(static_arr.shape[1])
    static_layout = {
        name: [int(off), int(width)] for name, (off, width) in static_layout_raw.items()
    }
    print(
        f"[w0-export] packed static tables {list(static_arr.shape)} "
        f"in {static_pack_s:.1f}s",
        flush=True,
    )

    topo_desc = topologies.get_topology_desc(
        platform="tpu", topology_name=args.topology
    )
    topo_devices = list(topo_desc.devices)
    if len(topo_devices) != ranks:
        raise RuntimeError(
            f"topology {args.topology!r} exposes {len(topo_devices)} devices, "
            f"expected {ranks}"
        )
    mesh = jax.sharding.Mesh(np.array(topo_devices), (_AXIS,))
    sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(_AXIS))
    _fn, step_order, _outs = serve.step_fn(mesh, _AXIS)
    form = serve.call_order(serve.module_order(step_order))
    call_form, avals = _build_call_form_and_avals(
        serve, ss, form, static_len, ranks, sharding
    )

    flags = w0_program.libtpu_flags()
    rank_order = [int(r) for r in serve.rank_order()]
    device_assignment = list(range(ranks))
    inputs = serve.export_key_inputs(
        rev, flags=flags, order=[arg for arg, _, _ in form]
    )
    inputs["call_form"] = call_form
    inputs["static_layout"] = static_layout
    inputs["device_assignment"] = device_assignment
    inputs["process"] = ss.process_settings(
        " ".join(flags), rank_order, torch_tpu=w0_program.torch_tpu_version()
    )
    key = ss.export_key(inputs)
    print(f"[w0-export] export key: {key}", flush=True)

    t_lower = time.monotonic()
    exp, _exp_form, want, _lowered = serve.export(mesh, avals, axis=_AXIS)
    blob = bytes(exp.mlir_module_serialized)
    lower_s = time.monotonic() - t_lower
    print(
        f"[w0-export] lowered main module ({len(blob)} bytes) in {lower_s:.1f}s",
        flush=True,
    )

    stored_kernels = w0_program.module_kernels(blob)
    caps = serve.counter_caps()
    item_kernels = _item_kernel_map(serve, kernels_mod)
    counter_check = ss.counter_rule(
        caps,
        want,
        serve.items().keys(),
        item_kernels,
        [k["name"] for k in stored_kernels],
    )
    if counter_check["verdict"] != "PASS":
        raise RuntimeError(f"counter_rule failed: {counter_check['why']}")

    fill_spec = serve.fill_spec(0)
    protocol_flags = serve.protocol_flags()
    reset_flags = [
        {
            "operand": entry["operand"],
            "bad": entry["bad_start"],
            "word": entry["polled_words"][0] if entry["polled_words"] else 0,
            "polled_words": list(entry["polled_words"]),
        }
        for entry in protocol_flags
    ]
    out_avals = [
        [list(map(int, aval.shape)), str(jnp.dtype(aval.dtype))]
        for aval in exp.out_avals
    ]
    side: dict[str, Any] = {
        "key": key,
        "inputs": inputs,
        "outputs": list(want),
        "out_avals": out_avals,
        "roles": {name: list(val) for name, val in serve.binding().items()},
        "fill_spec": fill_spec,
        "write_set": serve.write_set(),
        "derived_write_set": serve.derived_write_set(),
        "protocol_flags": protocol_flags,
        "reset_flags": reset_flags,
        "meta_caps": caps.get("meta_caps"),
        "fin_live": caps.get("fin_live"),
        "counter_writers": caps.get("writers"),
        "lane_writers": ss.lane_writers(caps, item_kernels, stored_kernels),
        "live_rows_rules": serve.live_rows_rules(),
        "kernels": stored_kernels,
        "device_assignment": device_assignment,
        "static_shape": list(static_arr.shape),
        "bytes": len(blob),
        "build_s": round(build_s, 3),
        "lower_s": round(lower_s, 3),
        "static_pack_s": round(static_pack_s, 3),
    }
    if caps.get("fin_entry") is not None:
        side["fin_entry"] = caps["fin_entry"]

    if serve.device_fill():
        call_form_by_arg = {entry["arg"]: entry for entry in call_form}
        aval_by_arg = {
            entry["arg"]: aval for entry, aval in zip(call_form, avals, strict=True)
        }
        _fill_fn, fill_names, _fill_outs = serve.fill_fn(mesh, _AXIS)
        fill_avals = [aval_by_arg[name] for name in fill_names]
        t_fill = time.monotonic()
        fill_exp, fill_names, fill_outs, _fill_lowered = serve.export_fill(
            mesh, fill_avals, axis=_AXIS
        )
        fill_blob = bytes(fill_exp.mlir_module_serialized)
        fill_export_s = time.monotonic() - t_fill
        fill_kernels = w0_program.module_kernels(fill_blob)
        step_kernel_set = {(k["name"], k["sha256"]) for k in stored_kernels}
        same_kernels = [
            k["name"]
            for k in fill_kernels
            if (k["name"], k["sha256"]) in step_kernel_set
        ]
        if len(same_kernels) != len(fill_kernels):
            raise RuntimeError(
                f"fill export kernels {fill_kernels} do not match step kernels"
            )
        fill_key = f"{key}.fill"
        fill_side = {
            "key": fill_key,
            "fill_of": key,
            "inputs": {"call_form": [call_form_by_arg[n] for n in fill_names]},
            "outputs": list(fill_outs),
            "out_avals": [
                [list(map(int, aval.shape)), str(jnp.dtype(aval.dtype))]
                for aval in fill_exp.out_avals
            ],
            "bytes": len(fill_blob),
            "kernels": fill_kernels,
            "device_assignment": device_assignment,
            "rank_order": rank_order,
            "fill_spec": fill_spec,
        }
        _atomic_write_bytes(out_dir / f"{fill_key}.mlirbc", fill_blob)
        _atomic_write_json(out_dir / f"{fill_key}.json", fill_side)
        side["fill_export"] = {
            "key": fill_key,
            "bytes": len(fill_blob),
            "kernels": fill_kernels,
            "same_kernels_as_step": same_kernels,
            "export_s": round(fill_export_s, 3),
            "kernel_verdict": "SAME",
        }
        print(
            f"[w0-export] lowered fill module ({len(fill_blob)} bytes) "
            f"in {fill_export_s:.1f}s",
            flush=True,
        )

    sidecar_path = out_dir / f"{key}.json"
    _atomic_write_bytes(out_dir / f"{key}.mlirbc", blob)
    _atomic_write_npy(out_dir / f"{key}.static.npy", static_arr)
    _atomic_write_json(sidecar_path, side)

    manifest_rel = args.manifest or f"w0-{key[:8]}.json"
    manifest_path = _resolve_under(root, manifest_rel)
    manifest = {
        "root": os.path.relpath(snap_dir, root),
        "rev": rev,
        "plan": os.path.relpath(plan_path, root),
        "step": args.step,
        "module": os.path.relpath(sidecar_path, root),
        "start_layer": int(cfg["start_layer"]),
    }
    _atomic_write_json(manifest_path, manifest)

    if not args.no_verify:
        _verify_manifest(
            manifest_path,
            cfg,
            requests,
            ranks,
            pool_pages,
            rank_order,
            static_len,
            mesh,
        )
        print("[w0-export] offline StepServeProgram verification passed", flush=True)

    print(f"[w0-export] wrote manifest: {manifest_path}", flush=True)
    return manifest_path


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Offline CPU AOT export of a bottomup W0 decode program."
    )
    parser.add_argument(
        "--root-dir",
        default=None,
        help="Program root directory (defaults to $TPU_MK_PROGRAM_ROOT).",
    )
    parser.add_argument(
        "--snap",
        required=True,
        help="Path to the bottomup snapshot directory (relative to root or absolute).",
    )
    parser.add_argument(
        "--rev",
        default=None,
        help="Snapshot revision string (defaults to reading <snap>/REV).",
    )
    parser.add_argument(
        "--plan",
        required=True,
        help="Path to the bottomup plan JSON (relative to root or absolute).",
    )
    parser.add_argument(
        "--step",
        required=True,
        help="Step name inside --plan (e.g. w0b-eng-mo or w32-eng).",
    )
    parser.add_argument(
        "--out-dir",
        required=True,
        help="Output store directory for <key>.{mlirbc,json,static.npy}.",
    )
    parser.add_argument(
        "--manifest",
        default=None,
        help="Output manifest path (defaults to <root>/w0-<key[:8]>.json).",
    )
    parser.add_argument(
        "--requests",
        type=int,
        default=None,
        help="Override plan live_reqs (max_num_seqs).",
    )
    parser.add_argument(
        "--ranks",
        type=int,
        default=None,
        help="Override plan TP ranks.",
    )
    parser.add_argument(
        "--pool-pages",
        type=int,
        default=None,
        help="Override plan unified KV pool page count.",
    )
    parser.add_argument(
        "--start-layer",
        type=int,
        default=None,
        help=(
            "Override plan start_layer (defaults to plan value, 0 with ple_served, "
            "else 1)."
        ),
    )
    parser.add_argument(
        "--mesh-order",
        default=None,
        help=(
            "Override plan mesh_order as comma-separated TP ranks "
            "(e.g. 0,1,6,7,2,3,4,5)."
        ),
    )
    parser.add_argument(
        "--topology",
        default="tpu7x:2x2x1",
        help="Deviceless JAX TPU topology name for mesh creation.",
    )
    parser.add_argument(
        "--no-verify",
        action="store_true",
        help="Skip offline StepServeProgram.load verification after writing.",
    )
    return parser.parse_args()


def main() -> None:
    _export(_parse_args())


if __name__ == "__main__":
    main()
