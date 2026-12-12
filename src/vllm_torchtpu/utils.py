# Copyright 2025 Google LLC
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
import contextlib
import importlib
import os
import re
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from functools import wraps
from typing import Any, NamedTuple, cast

import jax
import torch
from jax._src import dtypes
from jax.sharding import Mesh
from vllm import utils

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.math_utils import largest_divisor as largest_divisor

GBYTES = 1024 * 1024 * 1024
TPU_HEAD_SIZE_ALIGNMENT = 128
TPU_SECOND_LAST_MINOR = 8

_megacore = False
logger = init_logger(__name__)


def align_to(unpadded_dim, pad_multiple):
    return (unpadded_dim + pad_multiple - 1) // pad_multiple * pad_multiple


def enable_megacore() -> None:
    global _megacore
    _megacore = True


def get_megacore() -> bool:
    return _megacore


def get_num_kv_heads_by_tp(num_kv_heads: int, tp_size: int) -> int:
    if tp_size <= num_kv_heads:
        assert num_kv_heads % tp_size == 0
        return num_kv_heads
    else:
        assert tp_size % num_kv_heads == 0
        return tp_size


def get_dp_size(parallel_config) -> int:
    return (
        int(os.environ.get("TORCH_TPU_DP_SIZE", "0"))
        or parallel_config.data_parallel_size
    )


def min_over_group(value: int, cpu_group: Any) -> int:
    """Return the minimum of `value` over the ranks of a gloo `cpu_group`."""
    t = torch.tensor([value], dtype=torch.int64, device="cpu")
    torch.distributed.all_reduce(t, op=torch.distributed.ReduceOp.MIN, group=cpu_group)
    return int(t.item())


def world_barrier(what: str = "world barrier") -> None:
    """Synchronize every rank of this engine on the CPU barrier.

    Uses the rendezvous-store barrier when a sliced pipeline has split the
    engine across per-slice torch worlds, and vLLM's world CPU group otherwise.
    """
    from torch.distributed.constants import default_pg_timeout
    from vllm.distributed import parallel_state

    from vllm_torchtpu.distributed.pp_slices import EngineQueues

    inner_dp_world = parallel_state._INNER_DP_WORLD
    if isinstance(inner_dp_world, EngineQueues):
        if inner_dp_world.world_size <= 1:
            return
        barrier_fn = inner_dp_world.barrier
        timeout = inner_dp_world.timeout
    else:
        dist = torch.distributed
        if not (
            dist.is_available()
            and dist.is_initialized()
            and parallel_state.model_parallel_is_initialized()
        ):
            return
        group = parallel_state.get_world_group()
        if group.world_size <= 1:
            return
        barrier_fn = group.barrier
        timeout = group.cpu_timeout or default_pg_timeout

    try:
        barrier_fn()
    except (RuntimeError, TimeoutError) as exc:
        raise RuntimeError(
            f"Not every rank of this engine reached {what} within "
            f"{timeout.total_seconds():.0f} s (the CPU group timeout): a rank "
            "failed or stalled before the barrier. Look for its error in the "
            "logs of every host; if startup is only slow, raise "
            "--cpu-distributed-timeout-seconds."
        ) from exc


def dp_engines_in_lockstep(parallel_config) -> bool:
    """Whether EP couples the DP engines. Their MoE combine reduces partial
    expert outputs across engines, so every engine must enter the same
    collectives with matching token buckets each step; uncoupled DP engines
    stay independently schedulable."""
    return get_dp_size(parallel_config) > 1 and parallel_config.enable_expert_parallel


def ep_rank(
    *, dp_rank: int, tp_rank: int, tp_size: int, pcp_rank: int = 0, pcp_size: int = 1
) -> int:
    """vLLM's EP rank of a DP x PCP x TP rank: the EP group spans all three,
    DP-major."""
    return (dp_rank * pcp_size + pcp_rank) * tp_size + tp_rank


def min_across_ep_dp(parallel_config, value: int) -> int:
    """Return the minimum of `value` across the DP engines coupled by EP.

    EP-coupled engines must compile identical programs, so a value baked into
    them (such as the KV cache size) has to agree; uncoupled engines keep theirs.
    """
    if not dp_engines_in_lockstep(parallel_config):
        return value
    from vllm.distributed.parallel_state import get_dp_group

    return min_over_group(value, get_dp_group().cpu_group)


def hbm_usage_bytes(devices: Any) -> list[tuple[int, int]]:
    usage = []
    multihost_backend = envs.TPU_MULTIHOST_BACKEND
    if multihost_backend == "ray":
        # MemoryStats is only supported for addressable PjRt devices.
        # Assume all the devices have similar memory usage for now.
        # TODO: find a proper way to get the memory usage of each device.
        for device in devices:
            try:
                hbm_used = device.memory_stats()["bytes_in_use"]
                hbm_limit = device.memory_stats()["bytes_limit"]
                logger.info(
                    "Get memory stats for device %s. "
                    "Assuming all devices have the same usage.",
                    device,
                )
                usage.extend([(hbm_used, hbm_limit)] * len(devices))
                break
            except Exception as e:
                logger.warning(
                    "Failed to get memory stats for device %s: %s. ", device, e
                )
    else:
        for device in devices:
            hbm_used = device.memory_stats()["bytes_in_use"]
            hbm_limit = device.memory_stats()["bytes_limit"]
            usage.append((hbm_used, hbm_limit))

    return usage


def local_device_kind() -> str:
    """The `device_kind` of this process's first local JAX device (e.g.
    `"TPU7x"`, or `"cpu"` off TPU). No collective."""
    devices = jax.local_devices()
    if not devices:
        raise RuntimeError(
            "No local JAX devices in this process; can't read the device kind"
        )
    return str(devices[0].device_kind)


def get_tpu_version() -> int:
    """Returns the numeric version of the TPU, or -1 if not on TPU."""
    kind = local_device_kind()
    match = re.match(r"^TPU[^\d]*(\d+)", kind)
    if match is None:
        return -1
    return int(match.group(1))


def get_device_name(num_devices: int | None = None):
    kind = local_device_kind()
    if "TPU" not in kind:
        raise RuntimeError("Expected TPU devices")
    suffix = ""
    if kind.endswith(" lite"):
        kind = kind[: -len(" lite")]
        suffix = "e"
    elif kind.endswith("e"):
        kind = kind[:-1]
        suffix = "e"
    elif kind.endswith("p"):
        kind = kind[:-1]
        suffix = "p"
    elif kind.endswith("i"):
        kind = kind[:-1]
        suffix = "i"

    if kind.startswith("TPU7"):
        kind = "TPU v7"
    elif kind.startswith("TPU8"):
        kind = "TPU v8"
    assert kind[:-1] == "TPU v", kind
    kind += suffix
    if num_devices is not None:
        kind += f"-{num_devices}"
    return kind


def get_mesh_shape_product(
    mesh: Mesh,
    axes: str | list[str] | None,
) -> int:
    """
    Get the product of mesh dimensions for one or more axes.

    Examples:
        # Single axis (defaults to 1 if not present)
        get_mesh_shape_product(mesh, "model")

        # Multiple axes - computes product of their sizes
        get_mesh_shape_product(mesh, ["model", "attn_dp"])

        # None means no sharding on this dimension
        get_mesh_shape_product(mesh, None)  # returns 1
    """
    if axes is None:
        return 1

    if isinstance(axes, str):
        axes = [axes]

    product = 1
    for axis in axes:
        product *= mesh.shape.get(axis, 1)

    return product


def hbm_usage_gb(devices: Any) -> list[tuple[float, float]]:
    usage = hbm_usage_bytes(devices)
    usage = [
        (round(used / GBYTES, 2), round(limit / GBYTES, 2)) for used, limit in usage
    ]
    return usage


class HbmBudget(NamedTuple):
    """HBM accounting for the KV-cache budget, summed across devices.

    All fields are bytes:
      total_limit: HBM the device(s) expose.
      total_used:  HBM already resident (weights, compiled graphs, ...).
      cap:         total_limit * gpu_memory_utilization.
      available:   cap - total_used - headroom; the budget for the KV cache.
    """

    total_limit: int
    total_used: int
    cap: int
    available: int


class HbmReserves(NamedTuple):
    """HBM allocated after profile_run, which the KV-cache budget must leave
    free. Its sum is what the budget subtracts.

    All fields are bytes:
      kv_connector:    what the KV connector allocates, such as the offload
                       H2D staging pool.
      lora_slot_write: what an adapter swap holds while it runs.
      pp_handoff:      what the buffered pipeline hand-off's buffers take.
      routed_experts:  what the routed-experts capture tables take.
      megakernel:      what the megakernel's compiled steps and bind buffers
                       take (allocated at capture_model).
      draft_step:      the transients of a DFlash2 draft step, whose warmup
                       runs only after the KV cache is sized.
      draft_probs:     what probabilistic DSpark drafting holds: the buffer
                       of draft distributions q, kept from precompile on,
                       and while a step runs, one chunk's q, noise and draft
                       logits and the q a verify chunk gathers.
      encoder_rows:    what encoder outputs held by row handles take
                       beyond vLLM's per-item outputs (their padding).
      pcp_streaming:   peak single-layer scratch buffers for interleaved PCP
                       streamed attention and GDN kernels, which profile_run
                       skips on an empty KV cache.
    """

    kv_connector: int
    lora_slot_write: int
    pp_handoff: int
    routed_experts: int
    megakernel: int = 0
    draft_step: int = 0
    draft_probs: int = 0
    encoder_rows: int = 0
    pcp_streaming: int = 0


def compute_hbm_budget(devices: Any, gpu_memory_utilization: float) -> HbmBudget:
    """Compute the HBM budget available for the KV cache."""
    total_limit = total_used = 0
    for device in devices:
        free_memory, limit_memory = torch.accelerator.get_memory_info(device)
        total_used += limit_memory - free_memory
        total_limit += limit_memory
    cap = int(total_limit * gpu_memory_utilization)
    available = cap - total_used

    return HbmBudget(
        total_limit=total_limit, total_used=total_used, cap=cap, available=available
    )


def estimate_kv_connector_hbm_reserve(vllm_config: Any) -> int:
    """Return HBM allocated after profiling by the configured KV connector.

    Offloading specs can advertise an estimate_hbm_reserve_bytes classmethod
    through the same metadata used by vLLM's spec factory. Keep this lookup
    shared so worker budgeting and runner block-count overrides cannot
    disagree about the available KV-cache memory.
    """
    kv_tc = vllm_config.kv_transfer_config
    if kv_tc is None:
        return 0
    extra = kv_tc.kv_connector_extra_config or {}
    spec_name = extra.get("spec_name")
    spec_module_path = extra.get("spec_module_path")
    if not spec_name or not spec_module_path:
        return 0
    try:
        spec_module = importlib.import_module(spec_module_path)
        spec_cls = getattr(spec_module, spec_name)
    except (ImportError, AttributeError):
        return 0
    estimator = getattr(spec_cls, "estimate_hbm_reserve_bytes", None)
    if estimator is None:
        return 0
    return int(estimator(vllm_config))


def get_padded_head_dim(head_dim: int) -> int:
    """Pads head_dim up to the nearest multiple of 128 for kernel performance."""
    # When head_dim == 64, we use kernel specificly optimized for it which does
    # not require any padding.
    if head_dim == 64:
        return 64
    return (head_dim + 127) // 128 * 128


def get_padded_num_heads(num_heads: int, sharding_size: int) -> int:
    if num_heads >= sharding_size:
        assert num_heads % sharding_size == 0
    else:
        assert sharding_size % num_heads == 0
        num_heads = sharding_size
    return num_heads


def get_dtype_packing(dtype):
    bits = dtypes.itemsize_bits(dtype)
    return 32 // bits


def get_hash_fn_by_name(hash_fn_name: str) -> Callable[[Any], bytes | int]:
    """
    A wrapper function of vllm.utils.hashing.get_hash_fn_by_name to support builtin
    """
    if hash_fn_name == "builtin":
        return hash
    return utils.hashing.get_hash_fn_by_name(hash_fn_name)


def time_function(func):
    """
    A decorator to measure the execution time of a function.
    """

    @wraps(func)
    def wrapper(*args, **kwargs):
        start_time = time.perf_counter()
        result = func(*args, **kwargs)
        end_time = time.perf_counter()
        execution_time = end_time - start_time
        logger.debug(
            "Function '%s' executed in %.4f seconds.", func.__name__, execution_time
        )
        return result

    return wrapper


def tpu_bind_kv_cache(
    kv_caches: Mapping[str, torch.Tensor | Sequence[torch.Tensor]],
    forward_context: dict[str, Any],
    runner_kv_caches: list[torch.Tensor],
    num_attn_module: int = 1,
    native_raw_cache: (
        torch.Tensor
        | tuple[torch.Tensor, torch.Tensor]
        | Mapping[str, torch.Tensor | tuple[torch.Tensor, torch.Tensor]]
        | None
    ) = None,
    native_cache_layouts: Mapping[str, tuple] | None = None,
    native_scale_pools: (
        Mapping[str, torch.Tensor | tuple[torch.Tensor, torch.Tensor]] | None
    ) = None,
) -> None:
    """Bind kv_caches to ModelRunner and forward context.

    A layer marked ``tpu_native_kv`` binds its cache itself
    (``bind_kv_cache``), with its raw buffer, byte layout and scale pool from
    the model's own materialization (`ModelHooks.materialize_kv_cache`).
    """
    assert len(runner_kv_caches) == 0

    from collections import defaultdict

    from vllm.v1.worker.utils import extract_layer_index

    index2name = defaultdict(list)
    for layer_name in kv_caches:
        index2name[extract_layer_index(layer_name, num_attn_module)].append(layer_name)

    for layer_index in sorted(index2name.keys()):
        for layer_name in sorted(index2name[layer_index]):
            cache = kv_caches[layer_name]
            if isinstance(cache, (list, tuple)):
                runner_kv_caches.extend(cache)
            else:
                runner_kv_caches.append(cast(torch.Tensor, cache))

    for layer_name, kv_cache in kv_caches.items():
        layer = forward_context[layer_name]
        if getattr(layer, "tpu_native_kv", False) is True:
            raw = (
                native_raw_cache.get(layer_name)
                if isinstance(native_raw_cache, dict)
                else native_raw_cache
            )
            if native_cache_layouts is None:
                layer.bind_kv_cache(kv_cache, raw_cache=raw)
            elif native_scale_pools:
                layer.bind_kv_cache(
                    kv_cache,
                    raw_cache=raw,
                    layout=native_cache_layouts[layer_name],
                    scale_pool=native_scale_pools.get(layer_name),
                )
            else:
                layer.bind_kv_cache(
                    kv_cache, raw_cache=raw, layout=native_cache_layouts[layer_name]
                )
        else:
            layer.kv_cache = kv_cache


_UNSET = object()


@contextlib.contextmanager
def override_attribute(obj: Any, name: str, value: Any) -> Iterator[None]:
    """Shadow `obj.<name>` with `value` on the instance while the block runs,
    then restore the instance's own value or, without one, its class's."""
    previous = obj.__dict__.get(name, _UNSET)
    setattr(obj, name, value)
    try:
        yield
    finally:
        if previous is _UNSET:
            del obj.__dict__[name]
        else:
            setattr(obj, name, previous)


def synchronize_device() -> None:
    """Synchronize the TPU hardware execution stream (Device Stream Barrier).

    Differences vs. `synchronize_tensors(tensors=...)`:
    - `synchronize_device()` is equivalent to `torch.cuda.synchronize()`. It waits for
      enqueued hardware stream operations to finish on PJRT, but does NOT trigger
      deferred graph compilation or materialization for uninstantiated
      PyTorch Eager tensors.
    - Use this for stream barriers, Dynamo resets, or device-level synchronization after
      a computation.
    """
    torch.accelerator.synchronize()


def synchronize_tensors(
    tensors: torch.Tensor | Sequence[torch.Tensor] | None = None,
    wait: bool = True,
) -> None:
    """Synchronize TPU execution and force materialization of deferred tensors
    (Graph Sync).

    Differences vs. `synchronize_device()`:
    - `synchronize_tensors(tensors=...)` forces PyTorch TPU Eager mode to traverse the
      deferred tensor graph producing `tensors`, compile and enqueue the graph to PJRT,
      and materialize the resulting buffers in device memory.
    - `synchronize_device()` only waits on already-enqueued PJRT hardware commands
      without building/compiling pending deferred graphs.
    - Use `synchronize_tensors(tensors=...)` when only a subset of active tensors should
      be synchronized (e.g., weight materialization across multiple tensors). Prefer
      `synchronize_device()` when synchronizing immediately after a computation or
      across the entire device.
    """
    from torch_tpu._internal import sync

    sync.synchronize(tensors=tensors, wait=wait)


def record_fence_event() -> torch.Event:
    """Records a TPU stream event that completes after all enqueued work.

    Callers enqueue the writes they need fenced (for example with
    `synchronize_tensors(..., wait=False)`) before recording.
    """
    from torch.tpu import Event

    event = Event()
    event.record()
    return event


# Copied by `fresh_buffer` through bfloat16, which holds each of their non-NaN
# values exactly. Not `float4_e2m1fn_x2`: it packs two values per element, and
# a bfloat16 round trip corrupts it.
_FLOAT8_DTYPES = frozenset(
    {
        torch.float8_e4m3fn,
        torch.float8_e5m2,
        torch.float8_e8m0fnu,
        torch.float8_e4m3fnuz,
        torch.float8_e5m2fnuz,
    }
)


def fresh_buffer(t: torch.Tensor) -> torch.Tensor:
    """Return a copy of `t` backed by a fresh device buffer of its own shape.

    torch_tpu hands a compiled executable the buffer behind each argument. If a
    persistent tensor's storage is a buffer of a different shape (e.g. it is a
    view, or was filled by `copy_` from a view), torch_tpu re-materializes it as
    a standalone `tt_jit_as_strided` program before every forward. Calling this
    once at load time removes that per-step program.

    `torch.empty(...).copy_(t)` is not enough: torch_tpu may satisfy a
    same-shape, same-dtype `copy_` by aliasing the destination's storage to
    `t`'s base buffer, which keeps the shape mismatch. On TPU a real op forces
    an output buffer of `t`'s logical shape: `+ 0`, or for float8 a round trip
    through bfloat16. Other devices get a plain contiguous clone (CPU has no
    `add` kernel for float8 dtypes).

    Float8 takes the round trip because torch_tpu builds since commit cf43c606
    (google-pytorch/torch_tpu) have no float8 `add`, while casts stay
    supported. Every non-NaN value comes back bit-identical; a NaN stays NaN
    but may lose its sign or payload. A uint8 `+ 0` viewed back as float8 is no
    substitute: the result is a dtype view, and a model loaded that way halted
    at its first warmup step in torch_tpu's `tt_jit_execute_as_strided`
    programs.

    TODO: a plain clone once the pinned torch_tpu has the fix for
    https://github.com/google-pytorch/torch_tpu/issues/7425.
    """
    out = torch.clone(t, memory_format=torch.contiguous_format)
    if out.device.type == "tpu":
        if out.dtype in _FLOAT8_DTYPES:
            out = out.to(torch.bfloat16).to(out.dtype)
        else:
            out = out + 0
    return out


class HostScheduleModel:
    """Mixin for models that read ``AttentionMetadata.host_schedule``.

    ``TPUModelRunner`` constructs ``HostScheduleSnapshot`` on non-PCP
    steps (and all-zero snapshots on idle ``dp_lockstep`` non-PCP dummy
    runs) only when the loaded model subclasses ``HostScheduleModel``.
    """


class TokenLookbackModel:
    """Mixin requesting per-step host token lookback windows.

    Set ``token_lookback_depth`` to the number of preceding token IDs per
    request that ``TPUModelRunner`` stages and passes to ``model.forward`` as
    ``lookback_token_ids`` (``int32[max_num_reqs, token_lookback_depth]``).
    ``0`` disables lookback staging and omits the kwarg.

    For each active request row at ``num_computed_tokens`` position ``start``,
    column ``k`` (``0 <= k < token_lookback_depth``) holds the token ID at
    position ``start - (k + 1)`` (reverse offset order). Positions outside
    ``[0, max(num_prompt_tokens, replay_start))`` — including generated tokens
    during normal decode — are filled with ``-1`` (``LOOKBACK_PAD_TOKEN_ID``);
    unlike upstream vLLM v0.34.0's stateless path, models using this mixin are
    expected to resolve generated history from device-side cache and only use
    host lookback for prompt tokens and pre-``replay_start`` tokens skipped
    during bounded replay.
    """

    token_lookback_depth: int = 0
