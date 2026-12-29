# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the tpu-inference project

import os

# envs.py imports nothing from this package, so it is safe to load here,
# while the package's own __init__ is still running.
from vllm_torchtpu import envs

# Configure TorchTPU compilation cache environment variables directly
if envs.TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT:
    # Enable Tier-2 cache in memory (required by Tier-3)
    os.environ.setdefault("TORCH_TPU_TIER2_COMPILATION_CACHE", "tpu_tier2_cache")
    os.environ.setdefault(
        "TORCH_TPU_INTERNAL_TIER3_COMPILATION_CACHE_ROOT",
        envs.TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT,
    )
    os.environ.setdefault(
        "TORCH_TPU_INTERNAL_TIER2_COMPILATION_CACHE", "tpu_tier2_cache"
    )

# Default VLLM_CACHE_ROOT to ~/.cache/vllm if unset, ensuring a writable default path
os.environ.setdefault("VLLM_CACHE_ROOT", os.path.expanduser("~/.cache/vllm"))

# Disable CUDA-specific shared experts stream for TPU
# This prevents errors when trying to create CUDA streams on TPU hardware
# The issue was introduced by vllm-project/vllm#26440
os.environ["VLLM_DISABLE_SHARED_EXPERTS_STREAM"] = "1"

# Disable forced graph breaks for functional collectives by default.
# torch_tpu commit 477f611f made the collective-ops graph-break guardrail
# active by default on module import in non-absl environments, causing a
# Dynamo Unsupported crash during vLLM startup (fullgraph=True). Setting
# this to false allows functional collectives to compile under SPMD, which
# is safe and required for Tensor Parallelism.
os.environ.setdefault("TORCH_TPU_INTERNAL_MATERIALIZE_COLLECTIVE_TENSORS", "false")

# vLLM 0.27.0 auto-enables breakable cudagraph for Kimi K3, disabling its
# torch.compile pipeline. TPU does not support CUDA graphs and requires that
# pipeline, so force the flag off before VllmConfig initialization.
os.environ["VLLM_USE_BREAKABLE_CUDAGRAPH"] = "0"

# vLLM's "mega" AOT artifact is inductor-only by construction: it saves whatever
# a runnable's serialize() returns but reloads it through
# torch._inductor.standalone_compile.AOTCompiledArtifact.deserialize
# (vllm/compilation/caching.py load_all), which an out-of-tree CompilerInterface
# cannot produce without forging that format. So the artifact is written -- 689 MB
# per rank on the 12-layer Qwen3.5-35B -- and always fails to load:
#   "Compiling model again due to a load failure ..., reason: a bytes-like object
#    is required, not 'BundledAOTAutogradResult'"
# every start silently re-traces, and the 0-entry artifact the failed reload then
# saves makes the *next* start raise TypeError. It defaults on for torch >= 2.12
# (vllm/envs.py use_mega_aot_artifact). Our per-range executable cache already
# persists the same bytes, keyed one entry per (compile range, subgraph), so
# turning this off loses nothing and is what lets a warm start reuse them.
os.environ.setdefault("VLLM_USE_MEGA_AOT_ARTIFACT", "0")

# Size libtpu's premapped (DMA-mapped) host buffer pool when the Raiden KV
# transfer stack is enabled. Raiden's XlaHostMemoryAllocator deliberately
# skips per-allocation DMA mapping on multi-process v7x workers
# (host_memory_allocator.cc), and torch_tpu pins TPU_PREMAPPED_BUFFER_SIZE
# to "0" when unset (discovery.cc, memoized at torch_tpu import). The
# combination routes every KV-cache D2H/H2D through libtpu's synchronous
# staged-copy slow path (~0.4 GB/s with per-transfer IOMMU map/unmap).
# A sized pool restores the pinned fast path; 16 GiB per worker covers the
# connector's host mirrors with headroom. Must run before torch_tpu is
# imported; overridable by presetting the variable.
if (
    os.getenv("TPU_KV_RESHARD_TRANSPORT") == "raiden"
    or os.getenv("TPU_USE_RAIDEN_KV_CACHE_MANAGER") == "1"
):
    os.environ.setdefault("TPU_PREMAPPED_BUFFER_SIZE", str(16 << 30))
elif envs.TPU_DEEPSEEK_V41_ENGRAM_CPU_OFFLOAD:
    # Engram uploads packed host rows on every forward. Reserve a small
    # DMA-mapped staging pool for these recurring transfers. Keep explicit
    # settings (including zero), and let Raiden retain its larger pool.
    os.environ.setdefault("TPU_PREMAPPED_BUFFER_SIZE", str(256 << 20))

# TPU_GDN_CONV_QK_PAIR_LAYOUT resolves in two layers:
#   1. An explicitly set value always wins (enable or disable), for both
#      raiden and non-raiden runs — hence setdefault below.
#   2. Otherwise, when the Raiden reshard stack is enabled, the layout
#      follows the reshard's source fan-in: enabled iff
#      TPU_RAIDEN_TRANSFER_PARALLELISM >= 8.  At such degrees a rank's
#      conv Q and K segments are sub-token (512 B halves of the 1024-byte
#      physical pool token under TP8), so only the pair-blocked layout
#      gives whole-token — placement-exact — raw transfer spans; at lower
#      source degrees the segment-major layout is already token-aligned.
# The fan-in is parsed exactly like envs.TPU_RAIDEN_TRANSFER_PARALLELISM
# (unset/empty means the default degree of 8 — keep the two in sync), so
# the layout decision and the transfer stack always agree; today that
# makes the pair layout the raiden default.  The launcher exports the
# variable identically on both roles, so producer and consumer resolve the
# same layout; a mismatched pair still fails closed through the layout
# fingerprint.  An unparsable value raises here, at startup, rather than
# letting the two readers diverge.
if (
    os.getenv("TPU_KV_RESHARD_TRANSPORT") == "raiden"
    or os.getenv("TPU_USE_RAIDEN_KV_CACHE_MANAGER") == "1"
):
    _raiden_transfer_degree = int(os.getenv("TPU_RAIDEN_TRANSFER_PARALLELISM") or "8")
    if _raiden_transfer_degree >= 8:
        os.environ.setdefault("TPU_GDN_CONV_QK_PAIR_LAYOUT", "1")

# Per-tensor-core VMEM capacity by TPU family (used to set the SC-offload
# threshold below). Values mirror JAX's pallas chip table at
# jax/_src/pallas/mosaic/tpu_info.py. We resolve from the chip family string
# because we run before libtpu is loadable and cannot query pltpu directly.
# Unknown families fall through to libtpu's default (no flag set); add new
# entries here when a new chip family ships.
_TPU_VMEM_BYTES_PER_TENSOR_CORE = {
    # TPU v5p: 64 MiB per tensor core.
    "v5p": 67108864,
    # TPU v5e (accelerator-type prefix "v5litepod"): 128 MiB per tensor core.
    "v5litepod": 134217728,
    # TPU v6e (Trillium): 128 MiB per tensor core.
    "v6e": 134217728,
    # TPU v7 (accelerator-type prefix "tpu7x" / device-kind "v7x"):
    # 64 MiB per tensor core.
    "tpu7x": 67108864,
    "v7x": 67108864,
}


_GCE_METADATA_TIMEOUT_SECS = 2.0


def _fetch_tpu_type_from_metadata() -> str | None:
    # Inline the GCE metadata probe instead of delegating to
    # vllm_torchtpu.tpu_info, because that helper transitively imports
    # vllm.logger -> vllm -> torch -> torch_tpu autoload -> libtpu.so, which
    # would violate the "set LIBTPU_INIT_ARGS before libtpu loads" invariant
    # this file exists to enforce.
    if envs.TPU_SKIP_MDS_QUERY:
        return None
    try:
        import requests

        resp = requests.get(
            "http://metadata.google.internal/computeMetadata/v1/"
            "instance/attributes/accelerator-type",
            headers={"Metadata-Flavor": "Google"},
            timeout=_GCE_METADATA_TIMEOUT_SECS,
        )
        if resp.status_code == 200 and resp.text:
            return resp.text
    except Exception:
        pass
    return None


def _resolve_sc_offload_threshold_bytes() -> int | None:
    # An explicit value wins, with 0 meaning no flag. None (the variable
    # was unset or "auto") falls through to the chip-family table below.
    override = envs.SC_ALLREDUCE_ALLGATHER_OFFLOAD_MIN_BYTES
    if override is not None:
        return override if override > 0 else None

    tpu_type = os.getenv("TPU_ACCELERATOR_TYPE")
    if not tpu_type:
        tpu_type = _fetch_tpu_type_from_metadata()
    if not tpu_type:
        return None
    tpu_type = tpu_type.strip().lower()
    for prefix, size in _TPU_VMEM_BYTES_PER_TENSOR_CORE.items():
        if tpu_type.startswith(prefix):
            return size
    return None


_existing_libtpu_args = os.environ.get("LIBTPU_INIT_ARGS", "")


def _user_has_flag(flag_name: str) -> bool:
    # Tokenized startswith("<flag>=") check so a hypothetical longer flag
    # that embeds ours as a prefix doesn't false-positive.
    return any(
        token.startswith(flag_name + "=") or token == flag_name
        for token in _existing_libtpu_args.split()
    )


_libtpu_extra_args: list[str] = []

# --xla_tpu_use_dynamic_smem_negotiation: let libtpu size SMEM to fit the
# batched RPA attention kernel's scheduling metadata (default budget is too
# small on --attention-backend CUSTOM).
if not _user_has_flag("--xla_tpu_use_dynamic_smem_negotiation"):
    _libtpu_extra_args.append("--xla_tpu_use_dynamic_smem_negotiation=true")

# --xla_tpu_sparse_core_{all_reduce,all_gather}_offload_min_size_in_bytes:
# raise the SC-offload threshold to the per-tensor-core VMEM capacity so
# typical per-layer AR/AG collectives run on TensorCore instead of being
# offloaded to SparseCore. The chip family is detected from
# TPU_ACCELERATOR_TYPE / GCE metadata and mapped to a VMEM constant above;
# each flag is added only if the user hasn't supplied it explicitly.
_sc_offload_bytes = _resolve_sc_offload_threshold_bytes()
if _sc_offload_bytes is not None:
    for _flag_name in (
        "--xla_tpu_sparse_core_all_reduce_offload_min_size_in_bytes",
        "--xla_tpu_sparse_core_all_gather_offload_min_size_in_bytes",
    ):
        if not _user_has_flag(_flag_name):
            _libtpu_extra_args.append(f"{_flag_name}={_sc_offload_bytes}")

# --xla_tpu_enable_deduplicated_calls=false: at DP16 C768 the decode step's
# 20-layer decoder program calls ~244 shared functions per layer, more code than
# the instruction region holds, so every layer waits on code loads (~1 ms/step).
if envs.TPU_INLINE_DEDUPLICATED_CALLS and not _user_has_flag(
    "--xla_tpu_enable_deduplicated_calls"
):
    _libtpu_extra_args.append("--xla_tpu_enable_deduplicated_calls=false")

# --xla_tpu_enable_offloading_sort_to_sparsecore: sorts run on SparseCore as
# async calls that TensorCore work can overlap. In the DeepSeek-V4.1 decode
# step the indexer's two s32[16,4096] candidate sorts (22 us each on the
# TensorCore) take 10 us each on SparseCore, hidden under the next layers.
if envs.TPU_SORT_ON_SPARSECORE and not _user_has_flag(
    "--xla_tpu_enable_offloading_sort_to_sparsecore"
):
    _libtpu_extra_args.append("--xla_tpu_enable_offloading_sort_to_sparsecore=true")

# --xla_tpu_enable_async_all_to_all: XLA all-to-alls become start/done pairs
# that TensorCore work can run between (the DeepSeek-V4.1 HBM Engram lookup's
# exchanges).
if envs.TPU_ASYNC_ALL_TO_ALL and not _user_has_flag(
    "--xla_tpu_enable_async_all_to_all"
):
    _libtpu_extra_args.append("--xla_tpu_enable_async_all_to_all=true")

# --xla_tpu_rerun_latency_hiding_scheduler_post_sc_assignment: with the fused
# EP v2 dispatch in chunks, the first scheduling pass issues every chunk's
# SparseCore all-gather after the last chunk's producer; rescheduling once the
# SparseCore work is assigned starts each chunk's gather under the next chunk.
if envs.MOE_FUSED_EP_V2_DISPATCH_CHUNKS > 1 and not _user_has_flag(
    "--xla_tpu_rerun_latency_hiding_scheduler_post_sc_assignment"
):
    _libtpu_extra_args.append(
        "--xla_tpu_rerun_latency_hiding_scheduler_post_sc_assignment=true"
    )

# --xla_sc_enable_{tile,scs}_overlays=false: SparseCore programs keep their
# code resident. With overlays each SparseCore call of the DeepSeek-V4.1 decode
# step waited 1-4 us for its program's code between its call and its start
# (~40-50 us per decode step on the 40-layer twin).
if envs.TPU_SPARSECORE_RESIDENT_CODE:
    for _flag_name in ("--xla_sc_enable_tile_overlays", "--xla_sc_enable_scs_overlays"):
        if not _user_has_flag(_flag_name):
            _libtpu_extra_args.append(f"{_flag_name}=false")

if _libtpu_extra_args:
    _assembled = " ".join(_libtpu_extra_args)
    if _existing_libtpu_args:
        _assembled = _assembled + " " + _existing_libtpu_args
    os.environ["LIBTPU_INIT_ARGS"] = _assembled


def _patch_jax_pallas_fori_lowering() -> None:
    """Elide the dead remainder ``scf.for`` from Pallas ``fori_loop`` lowering.

    JAX Pallas' Mosaic lowering unconditionally emits a remainder loop for
    dynamic-bound ``jax.lax.fori_loop`` even when ``unroll=1`` (the default),
    where the main loop already covers the full range and the remainder is a
    no-op. libtpu still lowers the empty remainder to device code, which
    materially grows the emitted Mosaic body and slows decode-heavy MoE
    workloads that rely on ``fori_loop`` in Pallas scheduler kernels.

    Rewrites ``_lower_jaxpr_to_for_loop`` in place to gate the remainder
    emission on ``unroll != 1``. Applied at import so it takes effect before
    any Pallas kernel is traced. No-op if the source no longer contains the
    exact needle (upstream fix landed, or the file was refactored), so it
    remains safe across JAX bumps.
    """
    try:
        from jax._src.pallas.mosaic import lowering as _lowering
    except Exception:
        return
    if getattr(_lowering, "_torchtpu_fori_patch_applied", False):
        return
    orig = getattr(_lowering, "_lower_jaxpr_to_for_loop", None)
    if orig is None:
        return

    import inspect
    import textwrap

    try:
        src = textwrap.dedent(inspect.getsource(orig))
    except Exception:
        return
    needle = "elif has_dynamic_remainder:"
    fix = "elif has_dynamic_remainder and unroll != 1:"
    if needle not in src or fix in src:
        return
    patched_src = src.replace(needle, fix, 1)
    ns: dict = {"__name__": _lowering.__name__}
    try:
        exec(compile(patched_src, _lowering.__file__, "exec"), _lowering.__dict__, ns)
    except Exception:
        return
    new_fn = ns.get("_lower_jaxpr_to_for_loop")
    if new_fn is None:
        return
    _lowering._lower_jaxpr_to_for_loop = new_fn
    _lowering._torchtpu_fori_patch_applied = True


from vllm_torchtpu import patch_registry  # noqa: E402

patch_registry.apply("import")
