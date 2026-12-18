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
"""Slim Qwen3.8 megakernel driver registry and step inspection helpers."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch

from vllm_torchtpu.megakernel.adapter.driver import (
    _build_tp_rank_mesh as _adapter_build_tp_rank_mesh,
)


class MegakernelSetupError(RuntimeError):
    """A requested megakernel component failed to build or attach.

    Raised when the user requested a megakernel component (whole-step, fused
    draft, etc.) and it failed instead of silently falling back to the stock
    path.
    """


def _resolve_tp_size(runner: Any) -> int:
    """Resolve the tensor-parallel device count for `runner`."""
    p_cfg = getattr(runner, "parallel_config", None)
    tp_size = int(getattr(p_cfg, "tensor_parallel_size", 0) or 0)
    if tp_size > 0:
        return tp_size
    mesh = getattr(runner, "mesh", None)
    if mesh is not None and getattr(mesh, "devices", None) is not None:
        return int(mesh.devices.size)
    return 0


def _build_tp_rank_mesh(r_cnt: int, fallback_mesh: Any = None) -> Any:
    """Build an `r_cnt`-device JAX `Mesh` with axis `'tp'` in TP-rank order."""
    return _adapter_build_tp_rank_mesh(r_cnt, fallback_mesh=fallback_mesh)


class MegakernelDriver:
    """Step-eligibility inspection helpers shared by the Qwen3.8 driver."""

    @staticmethod
    def _check_qsl_uniform(qsl_host: Any, num_reqs: int) -> tuple[bool, int, int, str]:
        if num_reqs <= 0 or len(qsl_host) <= num_reqs:
            return False, 0, 0, "stock_n0"
        qsl_slice = qsl_host[: num_reqs + 1]
        qsl_list = (
            qsl_slice.tolist()
            if hasattr(qsl_slice, "tolist")
            else [int(x) for x in qsl_slice]
        )
        if int(qsl_list[0]) != 0:
            return False, num_reqs, 0, "stock_mixed"
        q0 = int(qsl_list[1]) - int(qsl_list[0])
        for i in range(1, num_reqs):
            if int(qsl_list[i + 1]) - int(qsl_list[i]) != q0:
                return False, num_reqs, 0, "stock_mixed"
        if q0 == 1:
            return True, num_reqs, 1, "ok"
        if q0 == 4:
            return True, num_reqs, 4, "ok"
        return False, num_reqs, 0, f"stock_q{q0}"

    @classmethod
    def _inspect_step_detail(
        cls, attn_md: Any, m0: Any, runner: Any = None
    ) -> tuple[bool, int, int, str]:
        """Return `(ok, num_reqs, tokens_per_seq, reason)` without host-device sync."""
        num_reqs: int | None = None
        if runner is not None:
            bctx = getattr(runner, "_attn_metadata_builder_ctx", None)
            if bctx is not None and getattr(bctx, "num_reqs", None) is not None:
                num_reqs = int(bctx.num_reqs)

            has_runner_roff = (
                getattr(runner, "mamba_slot_read_offsets", None) is not None
            )
            comb_key = getattr(runner, "_cached_comb_key", None)
            comb_cpu: Any = getattr(runner, "_combined_request_distribution_cpu", None)
            if has_runner_roff and isinstance(comb_key, tuple) and len(comb_key) == 3:
                _, num_windowed, dist_reqs = (
                    int(comb_key[0]),
                    int(comb_key[1]),
                    int(comb_key[2]),
                )
                if num_reqs is None:
                    num_reqs = dist_reqs
                if dist_reqs <= 0 or num_reqs <= 0:
                    return False, 0, 0, "stock_n0"
                if num_windowed != dist_reqs:
                    return (
                        False,
                        num_reqs,
                        0,
                        "stock_prefill" if num_windowed == 0 else "stock_mixed",
                    )
            elif (
                has_runner_roff
                and comb_cpu is not None
                and isinstance(comb_cpu, torch.Tensor)
                and comb_cpu.numel() >= 6
            ):
                num_windowed = int(comb_cpu[3].item())
                dist_reqs = int(comb_cpu[5].item())
                if num_reqs is None:
                    num_reqs = dist_reqs
                if dist_reqs <= 0 or num_reqs <= 0:
                    return False, 0, 0, "stock_n0"
                if num_windowed != dist_reqs:
                    return (
                        False,
                        num_reqs,
                        0,
                        "stock_prefill" if num_windowed == 0 else "stock_mixed",
                    )

            qsl_host = getattr(runner, "query_start_loc_np", None)
            if qsl_host is None:
                qsl_host = getattr(runner, "query_start_loc_cpu", None)
            if qsl_host is not None and num_reqs is not None:
                ok_qsl, n_qsl, t_qsl, reason_qsl = cls._check_qsl_uniform(
                    qsl_host, num_reqs
                )
                if ok_qsl and not has_runner_roff and t_qsl != 1:
                    return False, n_qsl, 0, "stock_prefill"
                return ok_qsl, n_qsl, t_qsl, reason_qsl

        # Fallback for unit tests passing CPU metadata without a full runner instance.
        # Never read device tensors on TPU; fail closed if host/CPU qsl is absent.
        dist: Any = getattr(m0, "mamba_request_distribution", None)
        if dist is None:
            dist = getattr(attn_md, "mamba_request_distribution", None)
        if dist is None:
            dist = getattr(attn_md, "request_distribution", None)
        if (
            dist is not None
            and isinstance(dist, torch.Tensor)
            and dist.device.type == "cpu"
            and dist.numel() >= 3
        ):
            d_end = int(dist[0].item())
            total_reqs = int(dist[2].item())
            if total_reqs <= 0:
                return False, 0, 0, "stock_n0"
            if d_end != total_reqs:
                return (
                    False,
                    total_reqs,
                    0,
                    "stock_prefill" if d_end == 0 else "stock_mixed",
                )
            if num_reqs is None:
                num_reqs = total_reqs

        num_seqs_attr = getattr(attn_md, "__dict__", {}).get("num_seqs")
        if num_reqs is None and num_seqs_attr is not None:
            if isinstance(num_seqs_attr, torch.Tensor):
                if num_seqs_attr.device.type == "cpu":
                    num_reqs = int(num_seqs_attr.item())
            else:
                num_reqs = int(num_seqs_attr)

        qsl_md = getattr(attn_md, "__dict__", {}).get("query_start_loc_cpu")
        if qsl_md is None:
            qsl_dev: Any = getattr(attn_md, "query_start_loc", None)
            if (
                qsl_dev is not None
                and isinstance(qsl_dev, torch.Tensor)
                and qsl_dev.device.type == "cpu"
            ):
                qsl_md = qsl_dev
        if qsl_md is not None and num_reqs is not None:
            return cls._check_qsl_uniform(qsl_md, num_reqs)

        return False, 0, 0, "stock_no_qsl"


_MODEL_DRIVER_REGISTRY: dict[str, Callable[[Any], Any]] = {}


def register_megakernel_driver(
    arch_or_model_type: str, factory: Callable[[Any], Any]
) -> None:
    """Register a megakernel driver factory for a model architecture or `model_type`."""
    _MODEL_DRIVER_REGISTRY[arch_or_model_type] = factory


def maybe_create(runner: Any) -> Any:
    """Create a megakernel driver for `runner` if enabled for its model architecture."""
    model_cfg = getattr(runner, "model_config", None)
    hf_cfg = getattr(model_cfg, "hf_config", None) if model_cfg is not None else None
    candidates: list[str] = []
    if hf_cfg is not None:
        archs = getattr(hf_cfg, "architectures", None) or ()
        candidates.extend(str(a) for a in archs)
        mtype = getattr(hf_cfg, "model_type", None)
        if mtype:
            candidates.append(str(mtype))
        txt_cfg = getattr(hf_cfg, "text_config", None)
        txt_mtype = (
            getattr(txt_cfg, "model_type", None) if txt_cfg is not None else None
        )
        if txt_mtype:
            candidates.append(str(txt_mtype))
    model_cls = type(getattr(runner, "model", None)).__name__
    if model_cls and model_cls != "NoneType":
        candidates.append(model_cls)
    for key in candidates:
        factory = _MODEL_DRIVER_REGISTRY.get(key)
        if factory is not None:
            return factory(runner)
    return None
