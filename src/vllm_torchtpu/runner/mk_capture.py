# SPDX-License-Identifier: Apache-2.0
"""Decode-step capture for standalone replays (TPU_MK_CAPTURE).

With TPU_MK_CAPTURE set at load, `install` gives the backbone's modules
capture buffers and wraps a few forwards so the traced step also writes, every
step, the tensors a standalone replay of one layer or of the whole step needs:

  L<i>/h_in, L<i>/r_in   the (hidden_states, residual) pair entering layer i
  L<i>/attn              the attention block's output
  L<i>/mlp_in            the MLP/MoE input (post-attention norm output)
  L<i>/router_logits     the MoE gate logits (armed moe_tp_decode layers)
  L<i>/topk_ids, L<i>/topk_weights   the routing, where the unarmed path routes
  L<i>/sel               the indexer's top-k rows (full indexer layers)
  L<last>/h_out, L<last>/r_out       the pair leaving the last layer

The buffers are graph inputs the step mutates, so they are extra outputs of
the compiled step: the program computes exactly what it computes without them
and writes copies of tensors it already materializes (custom-op operands and
results). Every bucket carries them, since one trace serves every bucket.
With the switch off nothing here runs and the traced program is today's.

`arm` (called over collective_rpc while the engine is idle) asks for the next
step that schedules exactly `tokens` tokens over `reqs` requests. On that step
the runner's host-side wrappers also record the step's inputs and runtime
tables (input ids, positions, every layer's attention metadata, padding mask,
spec-decode metadata, logits shard), the KV pages the step reads for the
chosen layers, the sampler's verify call with the generator state its in-graph
draws start from, and the MTP draft passes' inputs and outputs. Each rank
writes three safetensors files (step, taps, kv) and a JSON index under
`<uri>/<label>/rank<r>.*`, uploaded from a background thread.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

import numpy as np
import torch

from vllm_torchtpu import mk_envs as envs
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

ATTR_PREFIX = "_mk_cap_"
# Tensors above this size are listed in the index but not written (a stray
# persistent buffer reached through metadata must not stall the step).
MAX_TENSOR_BYTES = 1 << 30
_METADATA_TOKEN_URL = (
    "http://metadata.google.internal/computeMetadata/v1/instance/"
    "service-accounts/default/token"
)


# ---------------------------------------------------------------------------
# In-graph taps


def _rows_update_jax(buf, rows):
    import jax

    return jax.lax.dynamic_update_slice(buf, rows.astype(buf.dtype), (0, 0))


def _build_rows_op():
    """`buf[:n] = rows` through a donating op with a `copy_` writeback, so XLA
    updates the buffer in place (the KV-cache pattern; see
    mla_attention_op._TOPK_ROWS_UPDATE_OP). None off TPU: the plain slice
    write, which aot_autograd returns as a whole new buffer, does the same."""
    try:
        from torch_tpu._internal import pallas

        op = pallas.jax_op(
            "pallas::mk_capture_rows_update", _rows_update_jax, donate_argnums=(0,)
        )

        def _fake(buf: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
            del rows
            return torch.empty_like(buf)

        op.register_fake(_fake)
        return op
    except Exception as e:  # noqa: BLE001
        logger.info("mk_capture: no donating row op (%s); slice writes", e)
        return None


_ROWS_OP: Any = None
_ROWS_OP_BUILT: bool = False


def ensure_rows_op() -> None:
    """Builds the donating row op once, outside any trace."""
    global _ROWS_OP, _ROWS_OP_BUILT
    if not _ROWS_OP_BUILT:
        _ROWS_OP = _build_rows_op()
        _ROWS_OP_BUILT = True


def tap(module: Any, key: str, x: Any) -> None:
    """Writes x's rows into module's `key` buffer, if install gave it one.
    Read at trace time: a module without the buffer traces to nothing."""
    buf = getattr(module, ATTR_PREFIX + key, None)
    if buf is None or not isinstance(x, torch.Tensor):
        return
    n = x.shape[0]
    if n > buf.shape[0]:
        return
    rows = x.reshape(n, -1).to(buf.dtype)
    if _ROWS_OP is not None and buf.device.type != "cpu":
        buf.copy_(_ROWS_OP(buf, rows))
    else:
        buf[:n].copy_(rows)


_PATCHED: dict[str, Any] = {}


def _patch_classes() -> None:
    """Class-level wrappers that call `tap`; each is a no-op on an instance
    without buffers (the MTP draft's layers, shared experts)."""
    if _PATCHED:
        return
    from vllm.model_executor.models import deepseek_v2 as dsv2

    from vllm_torchtpu.layers.adapter import moe_routing, moe_tp_decode
    from vllm_torchtpu.layers.adapter.custom_ops import mla_attention_op as mla_op

    layer_fwd = dsv2.DeepseekV2DecoderLayer.forward

    def decoder_forward(self, positions, hidden_states, residual, *args, **kwargs):
        tap(self, "h_in", hidden_states)
        tap(self, "r_in", residual)
        out_h, out_r = layer_fwd(
            self, positions, hidden_states, residual, *args, **kwargs
        )
        tap(self, "h_out", out_h)
        tap(self, "r_out", out_r)
        return out_h, out_r

    attn_fwd = dsv2.DeepseekV2MLAAttention.forward

    def attn_forward(self, *args, **kwargs):
        out = attn_fwd(self, *args, **kwargs)
        tap(self, "attn", out)
        return out

    moe_fwd = dsv2.DeepseekV2MoE.forward

    def moe_forward(self, hidden_states, *args, **kwargs):
        tap(self, "mlp_in", hidden_states)
        return moe_fwd(self, hidden_states, *args, **kwargs)

    mlp_fwd = dsv2.DeepseekV2MLP.forward

    def mlp_forward(self, x):
        tap(self, "mlp_in", x)
        return mlp_fwd(self, x)

    decode_fwd = moe_tp_decode.moe_tp_decode_forward

    def moe_tp_decode_forward(quant_method, layer, x, router_logits):
        tap(layer, "router_logits", router_logits)
        return decode_fwd(quant_method, layer, x, router_logits)

    route = moe_routing.route

    def route_tapped(layer, x, router_logits, *args, **kwargs):
        tap(layer, "router_logits", router_logits)
        topk_weights, topk_ids = route(layer, x, router_logits, *args, **kwargs)
        tap(layer, "topk_ids", topk_ids)
        tap(layer, "topk_weights", topk_weights)
        return topk_weights, topk_ids

    write_rows = mla_op.VllmTPUSparseAttnIndexer._write_topk_rows

    def write_topk_rows(self, num_tokens, topk_indices):
        rows = write_rows(self, num_tokens, topk_indices)
        tap(self, "sel", rows)
        return rows

    _PATCHED.update(
        layer=(dsv2.DeepseekV2DecoderLayer, "forward", layer_fwd),
        attn=(dsv2.DeepseekV2MLAAttention, "forward", attn_fwd),
        moe=(dsv2.DeepseekV2MoE, "forward", moe_fwd),
        mlp=(dsv2.DeepseekV2MLP, "forward", mlp_fwd),
        decode=(moe_tp_decode, "moe_tp_decode_forward", decode_fwd),
        route=(moe_routing, "route", route),
        sel=(mla_op.VllmTPUSparseAttnIndexer, "_write_topk_rows", write_rows),
    )
    dsv2.DeepseekV2DecoderLayer.forward = decoder_forward
    dsv2.DeepseekV2MLAAttention.forward = attn_forward
    dsv2.DeepseekV2MoE.forward = moe_forward
    dsv2.DeepseekV2MLP.forward = mlp_forward
    moe_tp_decode.moe_tp_decode_forward = moe_tp_decode_forward
    moe_routing.route = route_tapped
    mla_op.VllmTPUSparseAttnIndexer._write_topk_rows = write_topk_rows


def _unpatch_classes() -> None:
    """Restores the wrapped forwards (tests)."""
    for owner, name, fn in _PATCHED.values():
        setattr(owner, name, fn)
    _PATCHED.clear()


@dataclasses.dataclass
class TapSpec:
    name: str  # "L06/attn"
    module: Any
    key: str
    width: int
    dtype: torch.dtype


def find_backbone(model: torch.nn.Module) -> torch.nn.Module | None:
    """The DeepseekV2Model inside a causal LM (the module holding `layers`)."""
    inner = getattr(model, "model", None)
    if inner is not None and hasattr(inner, "layers"):
        return inner
    for m in model.modules():
        if hasattr(m, "layers") and hasattr(m, "embed_tokens"):
            return m
    return None


def plan_taps(
    model: torch.nn.Module, act: torch.dtype = torch.bfloat16
) -> list[TapSpec]:
    """Which buffer each module gets: one entry per (module, key). `act` is
    the residual stream's dtype."""
    backbone = find_backbone(model)
    if backbone is None:
        return []
    config: Any = backbone.config
    hidden = int(config.hidden_size)
    n_experts = int(getattr(config, "n_routed_experts", 0) or 0)
    top_k = int(getattr(config, "num_experts_per_tok", 0) or 0)
    specs: list[TapSpec] = []
    layers = list(backbone.layers)
    from vllm_torchtpu import mk_envs as envs

    want: set[int] | None = None
    if envs.TPU_MK_CAPTURE_LAYERS.strip():
        want = set()
        for part in envs.TPU_MK_CAPTURE_LAYERS.split(","):
            a, _, b = part.strip().partition("-")
            want.update(range(int(a), int(b or a) + 1))
    for idx, layer in enumerate(layers):
        if not hasattr(layer, "self_attn"):
            continue
        if want is not None and idx not in want:
            continue
        tag = f"L{getattr(layer, 'layer_idx', idx):02d}"
        specs.append(TapSpec(f"{tag}/h_in", layer, "h_in", hidden, act))
        if idx > 0:
            specs.append(TapSpec(f"{tag}/r_in", layer, "r_in", hidden, act))
        if idx == len(layers) - 1:
            specs.append(TapSpec(f"{tag}/h_out", layer, "h_out", hidden, act))
            specs.append(TapSpec(f"{tag}/r_out", layer, "r_out", hidden, act))
        specs.append(TapSpec(f"{tag}/attn", layer.self_attn, "attn", hidden, act))
        mlp = getattr(layer, "mlp", None)
        if mlp is not None:
            specs.append(TapSpec(f"{tag}/mlp_in", mlp, "mlp_in", hidden, act))
            experts = getattr(mlp, "experts", None)
            if experts is not None and n_experts:
                specs.append(
                    TapSpec(
                        f"{tag}/router_logits",
                        experts,
                        "router_logits",
                        n_experts,
                        torch.float32,
                    )
                )
                if top_k:
                    specs.append(
                        TapSpec(
                            f"{tag}/topk_ids", experts, "topk_ids", top_k, torch.int32
                        )
                    )
                    specs.append(
                        TapSpec(
                            f"{tag}/topk_weights",
                            experts,
                            "topk_weights",
                            top_k,
                            torch.float32,
                        )
                    )
        for m in layer.self_attn.modules():
            if type(m).__name__ == "VllmTPUSparseAttnIndexer":
                width = int(getattr(m, "topk_tokens", 0) or 0)
                if width:
                    specs.append(TapSpec(f"{tag}/sel", m, "sel", width, torch.int32))
                break
    return specs


def attach_taps(specs: list[TapSpec], rows: int, device: Any) -> int:
    """Gives each planned module its zero-filled [rows, width] buffer;
    returns the bytes allocated."""
    total = 0
    for s in specs:
        buf = torch.zeros((rows, s.width), dtype=s.dtype, device=device)
        object.__setattr__(s.module, ATTR_PREFIX + s.key, buf)
        total += buf.numel() * buf.element_size()
    return total


def detach_taps(specs: list[TapSpec]) -> None:
    for s in specs:
        if ATTR_PREFIX + s.key in s.module.__dict__:
            del s.module.__dict__[ATTR_PREFIX + s.key]


def read_taps(specs: list[TapSpec], n: int) -> dict[str, torch.Tensor]:
    """Each buffer's first n rows on the host, by tap name."""
    out = {}
    for s in specs:
        buf = getattr(s.module, ATTR_PREFIX + s.key, None)
        if buf is not None:
            out[s.name] = buf[:n].detach().to("cpu").contiguous()
    return out


# ---------------------------------------------------------------------------
# Host-side serialization


def _sha1(t: torch.Tensor) -> str:
    flat = t.reshape(-1).contiguous()
    if flat.numel() == 0:
        return hashlib.sha1(b"").hexdigest()
    return hashlib.sha1(flat.view(torch.uint8).numpy().tobytes()).hexdigest()


def _to_host(t: torch.Tensor) -> torch.Tensor:
    return t.detach().to("cpu").contiguous()


def flatten(
    obj: Any,
    prefix: str,
    tensors: dict[str, torch.Tensor],
    depth: int = 0,
    max_depth: int = 5,
) -> Any:
    """JSON skeleton of obj; every tensor in it moves to the host under its
    path in `tensors` and is replaced by {"tensor": path}."""
    if isinstance(obj, torch.Tensor):
        nbytes = obj.numel() * obj.element_size()
        if nbytes > MAX_TENSOR_BYTES:
            return {
                "tensor_skipped": prefix,
                "shape": list(obj.shape),
                "dtype": str(obj.dtype),
                "bytes": nbytes,
            }
        tensors[prefix] = _to_host(obj)
        return {"tensor": prefix}
    if isinstance(obj, np.ndarray):
        if obj.dtype == object:
            return repr(obj)[:200]
        tensors[prefix] = torch.from_numpy(np.ascontiguousarray(obj)).clone()
        return {"tensor": prefix, "numpy": True}
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, (np.integer, np.floating, np.bool_)):
        return obj.item()
    if isinstance(obj, (torch.dtype, torch.device)):
        return str(obj)
    if depth >= max_depth:
        return {"type": type(obj).__qualname__, "truncated": True}
    if isinstance(obj, torch.nn.Module):
        return {"module": type(obj).__qualname__}
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        out: dict[str, Any] = {"type": type(obj).__qualname__}
        for f in dataclasses.fields(obj):
            try:
                v = getattr(obj, f.name)
            except AttributeError:
                continue
            out[f.name] = flatten(
                v, f"{prefix}/{f.name}", tensors, depth + 1, max_depth
            )
        return out
    if isinstance(obj, dict):
        return {
            str(k): flatten(v, f"{prefix}/{k}", tensors, depth + 1, max_depth)
            for k, v in obj.items()
        }
    if isinstance(obj, (list, tuple)):
        return [
            flatten(v, f"{prefix}/{i}", tensors, depth + 1, max_depth)
            for i, v in enumerate(obj)
        ]
    name = type(obj).__qualname__
    if name.endswith(("Output", "Metadata", "Inputs")) and hasattr(obj, "__dict__"):
        out = {"type": name}
        for k, v in vars(obj).items():
            out[k] = flatten(v, f"{prefix}/{k}", tensors, depth + 1, max_depth)
        return out
    return {"type": name, "repr": repr(obj)[:300]}


def _safetensors_bytes(tensors: dict[str, torch.Tensor]) -> bytes:
    from safetensors.torch import save  # pyrefly: ignore

    return save({k: v.contiguous() for k, v in tensors.items()})


def _gcs_token() -> str:
    req = urllib.request.Request(
        _METADATA_TOKEN_URL, headers={"Metadata-Flavor": "Google"}
    )
    with urllib.request.urlopen(req, timeout=20) as r:
        return json.load(r)["access_token"]


def gcs_put(
    uri: str, data: bytes, content_type: str = "application/octet-stream"
) -> None:
    """One-request upload of `data` to a gs:// object, with retries."""
    assert uri.startswith("gs://"), uri
    bucket, _, obj = uri[5:].partition("/")
    url = (
        f"https://storage.googleapis.com/upload/storage/v1/b/{bucket}/o"
        f"?uploadType=media&name={urllib.parse.quote(obj, safe='')}"
    )
    last: Exception | None = None
    for attempt in range(8):
        try:
            req = urllib.request.Request(
                url,
                data=data,
                method="POST",
                headers={
                    "Authorization": f"Bearer {_gcs_token()}",
                    "Content-Type": content_type,
                    "Content-Length": str(len(data)),
                },
            )
            with urllib.request.urlopen(req, timeout=1800) as r:
                r.read()
            return
        except (urllib.error.URLError, OSError) as e:
            last = e
            code = getattr(e, "code", None)
            if code is not None and code < 500 and code != 429:
                break
            time.sleep(min(60, 2**attempt))
    raise RuntimeError(f"upload {uri} failed: {last!r}")


def _put(uri_or_path: str, data: bytes) -> str:
    """Writes data to a gs:// object or a local path; returns where it went.
    A failed upload falls back to the job's output dir (CDK_OUTPUT_DIR), which
    the job's outputs carry."""
    if uri_or_path.startswith("gs://"):
        try:
            gcs_put(uri_or_path, data)
            return uri_or_path
        except Exception as e:  # noqa: BLE001
            out_dir = envs.TPU_MK_CAPTURE_FALLBACK_DIR
            if not out_dir:
                raise
            logger.warning("mk_capture: %s; writing under %s instead", e, out_dir)
            uri_or_path = os.path.join(out_dir, "mk-capture", uri_or_path[5:])
    os.makedirs(os.path.dirname(uri_or_path), exist_ok=True)
    with open(uri_or_path, "wb") as f:
        f.write(data)
    return uri_or_path


# ---------------------------------------------------------------------------
# Runner integration


def _global_rank() -> int:
    try:
        from vllm.distributed.parallel_state import get_world_group

        return int(get_world_group().rank)
    except Exception:  # noqa: BLE001
        return int(os.environ.get("RANK", "0") or 0)


def _dcp() -> tuple[int, int]:
    try:
        from vllm.distributed.parallel_state import get_dcp_group

        g = get_dcp_group()
        return int(g.rank_in_group), int(g.world_size)
    except Exception:  # noqa: BLE001
        return 0, 1


@dataclasses.dataclass
class Request:
    label: str
    tokens: int
    reqs: int
    kv_layers: list[int]
    full: bool
    uri: str
    max_wait_steps: int = 64
    seen_steps: int = 0
    # Matching steps passed over before the one captured.
    skip: int = 0
    # Taken on a megakernel read-back step (`readback_begin`), the `skip`
    # read-backs before it passed over, instead of by the step's counts.
    readback: bool = False


@dataclasses.dataclass
class Record:
    req: Request
    t0: float
    step: dict = dataclasses.field(default_factory=dict)  # skeleton
    tensors: dict = dataclasses.field(default_factory=dict)  # step tensors
    taps: dict = dataclasses.field(default_factory=dict)
    kv: dict = dataclasses.field(default_factory=dict)
    kv_info: dict = dataclasses.field(default_factory=dict)
    calls: dict = dataclasses.field(default_factory=dict)  # wrapped call counters
    num_tokens: int = 0
    forwards: int = 0
    finished: bool = False
    attn_objs: list = dataclasses.field(default_factory=list)
    layer_map: dict = dataclasses.field(default_factory=dict)
    # Started inside execute_model (a read-back step), which finishes it.
    in_call: bool = False


class CaptureState:
    def __init__(self, runner: Any, specs: list[TapSpec], tap_bytes: int) -> None:
        self.runner = runner
        self.specs = specs
        self.tap_bytes = tap_bytes
        self.pending: list[Request] = []
        self.active: Record | None = None
        self.done: dict[str, dict] = {}
        self.uploads: list[threading.Thread] = []
        self.lock = threading.Lock()
        self.rank = _global_rank()
        self.step = 0
        self.scheduler_output: Any = None

    # -- wrapped-call recording ------------------------------------------
    def record_call(self, name: str, args: tuple, kwargs: dict, out: Any) -> None:
        rec = self.active
        if rec is None:
            return
        i = rec.calls.get(name, 0)
        rec.calls[name] = i + 1
        prefix = f"call/{name}/{i}"
        try:
            skel = {
                "args": flatten(list(args), prefix + "/args", rec.tensors, max_depth=4),
                "kwargs": flatten(kwargs, prefix + "/kwargs", rec.tensors, max_depth=4),
                "out": flatten(out, prefix + "/out", rec.tensors, max_depth=4),
            }
        except Exception as e:  # noqa: BLE001
            skel = {"error": repr(e)[:300]}
        rec.step.setdefault("calls", {})[f"{name}/{i}"] = skel


_STATE_ATTR = "_mk_capture"


def install(runner: Any) -> CaptureState | None:
    """Arms the capture on a loaded runner when TPU_MK_CAPTURE is set; logs
    the switch on every rank either way."""
    on = bool(envs.TPU_MK_CAPTURE)
    logger.info("TPU_MK_CAPTURE=%s (rank %d)", on, _global_rank())
    if not on:
        return None
    if getattr(runner, _STATE_ATTR, None) is not None:
        return getattr(runner, _STATE_ATTR)
    ensure_rows_op()
    _patch_classes()
    specs = plan_taps(runner.model, runner.model_config.dtype)
    rows = (
        int(envs.TPU_MK_CAPTURE_ROWS)
        or int(getattr(runner, "max_num_tokens", 0) or 0)
        or int(runner.vllm_config.scheduler_config.max_num_batched_tokens)
    )
    nbytes = attach_taps(specs, rows, runner.device)
    state = CaptureState(runner, specs, nbytes)
    setattr(runner, _STATE_ATTR, state)
    _wrap_runner(runner, state)
    logger.info(
        "TPU_MK_CAPTURE: %d taps, %d rows, %.1f MB a rank",
        len(specs),
        rows,
        nbytes / 1e6,
    )
    return state


def _wrap_method(obj: Any, name: str, wrapper_factory) -> bool:
    fn = getattr(obj, name, None)
    if fn is None or getattr(fn, "_mk_wrapped", False):
        return False
    w = wrapper_factory(fn)
    w._mk_wrapped = True
    setattr(obj, name, w)
    return True


def _recording(state: CaptureState, name: str):
    def factory(fn):
        def wrapped(*args, **kwargs):
            out = fn(*args, **kwargs)
            if state.active is not None:
                state.record_call(name, args, kwargs, out)
            return out

        return wrapped

    return factory


def _wrap_runner(runner: Any, state: CaptureState) -> None:
    def exec_factory(fn):
        def execute_model(scheduler_output, *args, **kwargs):
            state.step += 1
            state.scheduler_output = scheduler_output
            try:
                rec = _maybe_start(state, scheduler_output)
            except Exception:  # noqa: BLE001
                logger.exception("mk_capture: starting a capture")
                state.active = rec = None
            try:
                out = fn(scheduler_output, *args, **kwargs)
            except Exception:
                state.active = None
                raise
            if rec is None and state.active is not None and state.active.in_call:
                rec = state.active
            if rec is not None:
                try:
                    _after_execute(state, rec)
                except Exception as e:  # noqa: BLE001
                    rec.step["after_execute_error"] = repr(e)[:500]
                    logger.exception("mk_capture: after execute_model")
                if out is not None:
                    try:
                        _finish(state, rec, out)
                    except Exception:  # noqa: BLE001
                        state.active = None
                        logger.exception("mk_capture: finishing a capture")
            return out

        return execute_model

    def sample_factory(fn):
        def sample_tokens(*args, **kwargs):
            rec = state.active
            if rec is not None:
                try:
                    gen = runner._get_sampling_generator()
                    rec.tensors["sample/generator_state_before"] = _to_host(
                        gen.get_state()
                    )
                    rec.step["sample_generator"] = {
                        "graph_rng": bool(getattr(runner, "_sampler_graph_rng", False)),
                        "seed": int(gen.initial_seed()),
                        "device": str(getattr(gen, "device", "")),
                    }
                except Exception as e:  # noqa: BLE001
                    rec.step["sample_generator_error"] = repr(e)[:300]
            out = fn(*args, **kwargs)
            if rec is not None:
                try:
                    _finish(state, rec, out)
                except Exception:  # noqa: BLE001
                    state.active = None
                    logger.exception("mk_capture: finishing a capture")
            return out

        return sample_tokens

    def forward_factory(fn):
        def forward_model(*args, **kwargs):
            rec = state.active
            if rec is not None:
                try:
                    _before_forward(state, rec, args, kwargs)
                except Exception as e:  # noqa: BLE001
                    rec.step["before_forward_error"] = repr(e)[:500]
                    logger.exception("mk_capture: before forward_model")
            out = fn(*args, **kwargs)
            if rec is not None:
                k = rec.forwards - 1
                try:
                    rec.step[f"forward_out/{k}"] = flatten(
                        out, f"fwd{k}/out", rec.tensors, max_depth=3
                    )
                except Exception as e:  # noqa: BLE001
                    rec.step["forward_out_error"] = repr(e)[:500]
            return out

        return forward_model

    _wrap_method(runner, "execute_model", exec_factory)
    _wrap_method(runner, "sample_tokens", sample_factory)
    _wrap_method(runner, "forward_model", forward_factory)
    _wrap_method(
        runner, "spec_verify_on_shard", _recording(state, "spec_verify_on_shard")
    )
    for drafter in {
        id(d): d
        for d in (
            getattr(runner, "drafter", None),
            getattr(runner, "_async_drafter", None),
        )
        if d is not None
    }.values():
        for name in (
            "propose",
            "_forward_draft",
            "_run_mtp_fused_loop",
            "_two_pass_step0",
            "_build_draft_attn_metadata",
        ):
            _wrap_method(drafter, name, _recording(state, "draft." + name))


def arm(
    runner: Any,
    label: str,
    tokens: int,
    reqs: int,
    kv_layers: list[int],
    full: bool,
    uri: str,
    max_wait_steps: int = 64,
    skip: int = 0,
    readback: bool = False,
) -> dict:
    """Asks for a capture of the next step scheduling `tokens` tokens over
    `reqs` requests, after `skip` such steps, or with `readback` of the
    megakernel read-back step after `skip` read-backs; returns this rank's
    state."""
    state: CaptureState | None = getattr(runner, _STATE_ATTR, None)
    if state is None:
        return {"rank": _global_rank(), "error": "TPU_MK_CAPTURE is off"}
    with state.lock:
        state.pending.append(
            Request(
                label,
                int(tokens),
                int(reqs),
                [int(x) for x in kv_layers],
                bool(full),
                uri,
                int(max_wait_steps),
                skip=int(skip),
                readback=bool(readback),
            )
        )
    return {"rank": state.rank, "armed": label, "step": state.step}


def status(runner: Any, wait_uploads_s: float = 0.0) -> dict:
    state: CaptureState | None = getattr(runner, _STATE_ATTR, None)
    if state is None:
        return {"rank": _global_rank(), "error": "TPU_MK_CAPTURE is off"}
    if wait_uploads_s > 0:
        deadline = time.time() + wait_uploads_s
        for t in list(state.uploads):
            t.join(max(0.0, deadline - time.time()))
    return {
        "rank": state.rank,
        "step": state.step,
        "pending": [r.label for r in state.pending],
        "active": state.active.req.label if state.active else None,
        "uploads_running": sum(t.is_alive() for t in state.uploads),
        "done": state.done,
    }


def _maybe_start(state: CaptureState, so: Any) -> Record | None:
    if state.active is not None or not state.pending:
        return None
    req = state.pending[0]
    if req.readback:
        return None
    try:
        total = int(so.total_num_scheduled_tokens)
        nreq = len(so.num_scheduled_tokens)
        new = len(so.scheduled_new_reqs)
    except Exception:  # noqa: BLE001
        return None
    req.seen_steps += 1
    if total != req.tokens or nreq != req.reqs or new:
        if req.seen_steps > req.max_wait_steps:
            with state.lock:
                state.pending.pop(0)
            state.done[req.label] = {
                "error": f"no matching step in {req.max_wait_steps}"
            }
        return None
    if req.skip > 0:
        req.skip -= 1
        return None
    with state.lock:
        state.pending.pop(0)
    rec = Record(req=req, t0=time.time())
    state.active = rec
    rec.step["engine_step"] = state.step
    rec.step["scheduler_output"] = _scheduler_summary(so)
    rec.step["input_batch"] = _input_batch_summary(state.runner, rec)
    return rec


def readback_begin(runner: Any, input_ids: Any, positions: Any) -> None:
    """Called by the megakernel engine on a read-back step before it runs the
    op: starts the pending read-back capture once its `skip` read-backs have
    passed. The step's forward inputs and attention metadata are recorded
    here (the forward is already running), its taps and KV after
    execute_model, which finishes the record."""
    state: CaptureState | None = getattr(runner, _STATE_ATTR, None)
    if state is None or state.active is not None or not state.pending:
        return
    req = state.pending[0]
    if not req.readback:
        return
    if req.skip > 0:
        req.skip -= 1
        return
    with state.lock:
        state.pending.pop(0)
    rec = Record(req=req, t0=time.time(), in_call=True)
    state.active = rec
    rec.step["engine_step"] = state.step
    rec.step["armed_at"] = "readback"
    so = state.scheduler_output
    if so is not None:
        try:
            rec.step["scheduler_output"] = _scheduler_summary(so)
        except Exception as e:  # noqa: BLE001
            rec.step["scheduler_output_error"] = repr(e)[:300]
    rec.step["input_batch"] = _input_batch_summary(state.runner, rec)
    _before_forward(state, rec, (input_ids, positions), {})


def _scheduler_summary(so: Any) -> dict:
    out: dict[str, Any] = {}
    for name in (
        "total_num_scheduled_tokens",
        "num_scheduled_tokens",
        "scheduled_spec_decode_tokens",
        "num_common_prefix_blocks",
        "finished_req_ids",
    ):
        v = getattr(so, name, None)
        try:
            if isinstance(v, (set, frozenset)):
                v = sorted(v)
            json.dumps(v)
            out[name] = v
        except (TypeError, ValueError):
            out[name] = repr(v)[:2000]
    cached = getattr(so, "scheduled_cached_reqs", None)
    if cached is not None:
        out["cached_req_ids"] = list(getattr(cached, "req_ids", []) or [])
        nct = getattr(cached, "num_computed_tokens", None)
        out["cached_num_computed_tokens"] = list(nct) if nct is not None else None
    return out


def _input_batch_summary(runner: Any, rec: Record) -> dict:
    ib = getattr(runner, "input_batch", None)
    if ib is None:
        return {}
    out: dict[str, Any] = {"req_ids": list(getattr(ib, "req_ids", []) or [])}
    n = len(out["req_ids"])
    for name in ("num_computed_tokens_cpu", "num_tokens_no_spec", "num_prompt_tokens"):
        v: Any = getattr(ib, name, None)
        if isinstance(v, np.ndarray | torch.Tensor):
            out[name] = v[:n].tolist()
    return out


def _before_forward(
    state: CaptureState, rec: Record, args: tuple, kwargs: dict
) -> None:
    from vllm.forward_context import get_forward_context

    k = rec.forwards
    rec.forwards += 1
    names = ("input_ids", "positions", "inputs_embeds", "intermediate_tensors")
    bound = dict(zip(names, args))
    bound.update(kwargs)
    sizing = bound.get("input_ids")
    if sizing is None:
        sizing = bound.get("inputs_embeds")
    rec.num_tokens = int(sizing.shape[0]) if sizing is not None else 0
    rec.step["forwards"] = rec.forwards
    rec.step[f"forward_in/{k}"] = flatten(bound, f"fwd{k}/in", rec.tensors, max_depth=3)
    fc = get_forward_context()
    md = fc.attn_metadata
    uniq: dict[int, int] = {}
    layer_map: dict[str, int] = {}
    objs: list[Any] = []
    if isinstance(md, dict):
        for lname, m in md.items():
            k = uniq.setdefault(id(m), len(objs))
            if k == len(objs):
                objs.append(m)
            layer_map[lname] = k
    elif md is not None:
        objs.append(md)
    sfx = "" if k == 0 else f"/{k}"
    rec.step["attn_metadata" + sfx] = {
        "layer_to_object": layer_map,
        "objects": [
            flatten(m, f"attn_md{sfx}/{i}", rec.tensors, max_depth=3)
            for i, m in enumerate(objs)
        ],
    }
    rec.step["forward_context" + sfx] = {
        "slot_mapping": flatten(
            getattr(fc, "slot_mapping", None),
            f"fwd_ctx{sfx}/slot_mapping",
            rec.tensors,
            max_depth=2,
        ),
        "virtual_engine": getattr(fc, "virtual_engine", None),
    }
    from vllm_torchtpu.layers.adapter import token_padding

    ps = token_padding._padding_state
    if ps is not None:
        rec.step["token_padding" + sfx] = {
            "local_padding_mask": flatten(
                ps.local_padding_mask, f"token_padding{sfx}/mask", rec.tensors
            ),
            "written": list(ps._written) if ps._written is not None else None,
        }
    rec.attn_objs = objs
    rec.layer_map = layer_map


def _after_execute(state: CaptureState, rec: Record) -> None:
    runner = state.runner
    n = rec.num_tokens
    t0 = time.time()
    rec.taps = read_taps(state.specs, n)
    rec.step["taps_s"] = round(time.time() - t0, 3)
    ems = getattr(runner, "execute_model_state", None)
    if ems is not None:
        fields = {
            f.name: getattr(ems, f.name, None)
            for f in dataclasses.fields(ems)
            if f.name != "scheduler_output"
        }
        rec.step["execute_model_state"] = flatten(
            fields, "ems", rec.tensors, max_depth=4
        )
    t0 = time.time()
    _read_kv(state, rec)
    rec.step["kv_s"] = round(time.time() - t0, 3)


def _attn_modules(layer: torch.nn.Module) -> list[tuple[str, Any]]:
    """(role, module) of every KV-holding attention module of a layer."""
    out = []
    for name, m in layer.named_modules():
        if hasattr(m, "kv_cache") and (
            hasattr(m, "layer_name") or hasattr(m, "prefix")
        ):
            role = "indexer" if "indexer" in name or "k_cache" in name else "mla"
            out.append((role, m))
    return out


def _kv_tensors(kv: Any) -> list[torch.Tensor]:
    if isinstance(kv, torch.Tensor):
        return [kv]
    if isinstance(kv, (list, tuple)):
        out = []
        for x in kv:
            out.extend(_kv_tensors(x))
        return out
    return []


def _read_kv(state: CaptureState, rec: Record) -> None:
    runner = state.runner
    backbone = find_backbone(runner.model)
    if backbone is None or not rec.req.kv_layers:
        return
    cfg = runner.vllm_config
    page = int(cfg.cache_config.block_size)
    dcp_rank, dcp_size = _dcp()
    objs = rec.attn_objs
    layer_map = rec.layer_map
    for li in rec.req.kv_layers:
        if li >= len(backbone.layers):
            continue
        layer = backbone.layers[li]
        for role, m in _attn_modules(layer):
            lname = getattr(m, "layer_name", None) or getattr(m, "prefix", None)
            k = layer_map.get(lname)
            md = objs[k] if k is not None and k < len(objs) else None
            tensors = _kv_tensors(m.kv_cache)
            info = {"layer_name": lname, "metadata_object": k, "tensors": []}
            if md is None or not tensors:
                info["error"] = "no metadata or kv tensor"
                rec.kv_info[f"L{li:02d}/{role}"] = info
                continue
            seq_lens = md.seq_lens.detach().to("cpu").to(torch.int64)
            bt = (
                md.block_tables.detach()
                .to("cpu")
                .to(torch.int64)
                .reshape(seq_lens.numel(), -1)
            )
            vpage = page * dcp_size
            ids: set[int] = set()
            for i in range(seq_lens.numel()):
                s = int(seq_lens[i])
                if s <= 0:
                    continue
                need = min(bt.shape[1], -(-s // vpage) + 1)
                ids.update(int(x) for x in bt[i, :need].tolist())
            for ti, kvt in enumerate(tensors):
                num_pages = int(kvt.shape[0])
                phys = sorted({v % num_pages for v in ids if v >= 0})
                idx = torch.tensor(phys, dtype=torch.int32)
                src = kvt
                if kvt.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
                    src = kvt.view(torch.uint8)
                pages = src.index_select(0, idx.to(kvt.device)).to("cpu").contiguous()
                key = f"L{li:02d}/{role}/{ti}"
                rec.kv[key + "/pages"] = pages
                rec.kv[key + "/page_ids"] = idx
                info["tensors"].append(
                    {
                        "key": key,
                        "shape": list(kvt.shape),
                        "dtype": str(kvt.dtype),
                        "stored_dtype": str(src.dtype),
                        "pages": len(phys),
                        "bytes": pages.numel() * pages.element_size(),
                    }
                )
            info.update(
                page_size=page,
                dcp_rank=dcp_rank,
                dcp_size=dcp_size,
                virtual_pages=len(ids),
            )
            rec.kv_info[f"L{li:02d}/{role}"] = info


def _finish(state: CaptureState, rec: Record, out: Any) -> None:
    """Records the step's output and ships the files; the capture is over."""
    if rec.finished:
        return
    rec.finished = True
    state.active = None
    runner = state.runner
    try:
        rec.step["sample_out"] = flatten(out, "sample/out", rec.tensors, max_depth=3)
        sdm = getattr(runner, "spec_decode_manager", None)
        if sdm is not None:
            rec.step["draft_token_ids_next"] = flatten(
                getattr(sdm, "_draft_token_ids", None),
                "sample/draft_token_ids_next",
                rec.tensors,
                max_depth=3,
            )
        gen = runner._get_sampling_generator()
        rec.tensors["sample/generator_state_after"] = _to_host(gen.get_state())
    except Exception as e:  # noqa: BLE001
        rec.step["finish_error"] = repr(e)[:500]
    rec.step["capture_s"] = round(time.time() - rec.t0, 3)
    dcp_rank, dcp_size = _dcp()
    rec.step.update(
        rank=state.rank,
        dcp_rank=dcp_rank,
        dcp_size=dcp_size,
        num_tokens=rec.num_tokens,
        label=rec.req.label,
        tap_names=[s.name for s in state.specs],
    )
    replicated_only = not rec.req.full and state.rank not in (0, 8)
    t = threading.Thread(
        target=_ship,
        args=(state, rec, replicated_only),
        name=f"mk-capture-{rec.req.label}",
        daemon=True,
    )
    state.uploads.append(t)
    state.done[rec.req.label] = {
        "status": "shipping",
        "engine_step": rec.step["engine_step"],
    }
    t.start()


def _index(tensors: dict[str, torch.Tensor], file: str | None) -> dict:
    out = {}
    for k, v in tensors.items():
        e = {
            "shape": list(v.shape),
            "dtype": str(v.dtype),
            "sha1": _sha1(v),
            "bytes": v.numel() * v.element_size(),
            "file": file,
        }
        if v.numel():
            e["all_zero"] = not bool(v.reshape(-1).view(torch.uint8).any())
        out[k] = e
    return out


def _ship(state: CaptureState, rec: Record, taps_hash_only: bool) -> None:
    t0 = time.time()
    base = f"{rec.req.uri.rstrip('/')}/{rec.req.label}/rank{state.rank:02d}"
    result: dict[str, Any] = {"status": "ok"}
    try:
        index: dict[str, Any] = {}
        index.update(_index(rec.tensors, "step"))
        index.update(_index(rec.taps, "taps" if not taps_hash_only else None))
        index.update(_index(rec.kv, "kv"))
        files = {"step": rec.tensors, "kv": rec.kv}
        if not taps_hash_only:
            files["taps"] = rec.taps
        sizes = {}
        where = {}
        for name, tens in files.items():
            if not tens:
                continue
            data = _safetensors_bytes(tens)
            sizes[name] = len(data)
            where[name] = _put(f"{base}.{name}.safetensors", data)
            del data
        doc = {
            "step": rec.step,
            "kv": rec.kv_info,
            "index": index,
            "file_bytes": sizes,
            "taps_written": not taps_hash_only,
        }
        where["json"] = _put(
            f"{base}.json", json.dumps(doc, indent=1, default=str).encode()
        )
        result.update(
            files=where,
            bytes=sizes,
            uri=base,
            upload_s=round(time.time() - t0, 1),
            tap_sha1={k: v["sha1"] for k, v in index.items() if k in rec.taps},
        )
    except Exception as e:  # noqa: BLE001
        logger.exception("mk_capture: shipping %s", base)
        result = {"status": "error", "error": repr(e)[:500], "uri": base}
    state.done[rec.req.label] = {
        **result,
        "engine_step": rec.step.get("engine_step"),
        "num_tokens": rec.num_tokens,
        "capture_s": rec.step.get("capture_s"),
    }
