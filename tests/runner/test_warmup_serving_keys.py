# SPDX-License-Identifier: Apache-2.0
"""Warm-up precompiles must leave the serving calls nothing to compile.

Each site's compiled function is swapped for one with a counting backend (the
dynamo guards are the same on CPU: shapes, dtypes, grad mode, thread count).
The runner warms up as a decode worker does: the KV-cache init's precompile at
the startup thread count, the switch to the serving count, then capture_model.
Each serving call then runs at every ladder key under its serving grad mode and
must add 0 cache entries.
"""

import contextlib
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm_torchtpu.runner import inbuild_seed
from vllm_torchtpu.runner import tpu_runner as tr

GROUPS = 3
MAX_REQS = 4
NUM_BLOCKS = 64
WINDOW = 4
LADDER = (8, 32)  # _bucket_len(GROUPS * MAX_REQS) = 32
STARTUP_THREADS = 2
SERVING_THREADS = 1


@pytest.fixture
def compiles(monkeypatch):
    """Names of the programs compiled, one entry per new cache entry."""
    torch._dynamo.reset()
    seen: list[str] = []
    threads = torch.get_num_threads()

    def counted(impl, name):
        def backend(gm, example_inputs):
            seen.append(name)
            return gm.forward

        return torch.compile(impl, backend=backend, fullgraph=True, dynamic=False)

    for name in ("rollback_offsets_seed", "rollback_offsets_migrate", "spec_seed_rows"):
        fn = counted(getattr(tr, f"_{name}_impl"), name)
        # The serving wrappers pick the eager impl off TPU: both names run it.
        monkeypatch.setattr(tr, f"_{name}_compiled", fn)
        monkeypatch.setattr(tr, f"_{name}_impl", fn)

    def copy_impl(pools, src, dst):
        for pool in pools:
            pool.index_copy_(0, dst.long(), pool[src.long()])

    monkeypatch.setattr(tr, "copy_mamba_state_blocks", counted(copy_impl, "copy"))
    monkeypatch.setattr(tr, "synchronize_tensors", lambda *a, **k: None)
    monkeypatch.setattr(tr, "maybe_create_mm_encoder_manager", lambda *a: None)
    yield seen
    torch.set_num_threads(threads)
    torch._dynamo.reset()


def _runner():
    """A decode runner as far as capture_model and the mamba precompiles read it;
    every other precompile is a no-op."""
    r = tr.TPUModelRunner.__new__(tr.TPUModelRunner)
    pool = torch.zeros(NUM_BLOCKS, 2)
    r.__dict__.update(
        device=torch.device("cpu"),
        mamba_slot_read_offsets=torch.zeros(NUM_BLOCKS, dtype=torch.int32),
        _mamba_copy_plan=[(g, [pool]) for g in range(GROUPS)],
        kv_cache_config=SimpleNamespace(kv_cache_groups=[None] * GROUPS),
        kv_cache_raw_tensors=[],
        bm_pool_layout=None,
        max_num_reqs=MAX_REQS,
        _pool_block_split=1,
        _mamba_ckpt_window=WINDOW,
        _pending_mamba_state_copies=[],
        parallel_config=SimpleNamespace(pipeline_parallel_size=1),
        _megakernel=None,
        enforce_eager=False,
        lora_config=None,
        model_adapter=SimpleNamespace(),
        vllm_config=None,
        model=None,
        _mtp_prefill_only=False,
        speculative_config=None,
    )
    for name in (
        "_add_pipeline_chunk_buckets",
        "_precompile_backbone",
        "_precompile_sampling_subgraphs",
        "_precompile_pooler_subgraphs",
        "_update_num_xla_graphs",
    ):
        setattr(r, name, lambda *a, **k: None)
    r.maybe_setup_dummy_loras = lambda cfg: contextlib.nullcontext()
    return r


def _warm_up(r):
    """KV-cache init at the startup thread count, then compile_or_warm_up_model's
    switch to the serving count and capture_model (grad on, as it runs)."""
    torch.set_num_threads(STARTUP_THREADS)
    r._precompile_mamba_state_seed_copies()
    torch.set_num_threads(SERVING_THREADS)
    with torch.enable_grad():
        r.capture_model()


def _serve(compiles, call):
    """Runs ``call(n)`` at every ladder key as execute_model does; the new
    cache entries."""
    before = len(compiles)
    with torch.no_grad():
        for n in LADDER:
            call(n)
    return compiles[before:]


def test_rollback_scatters_are_warmed_for_serving(compiles):
    r = _runner()
    _warm_up(r)
    offsets = r.mamba_slot_read_offsets

    def call(n):
        dst = torch.zeros(n, dtype=torch.long)
        tr._rollback_offsets_seed(offsets, dst)
        tr._rollback_offsets_migrate(offsets, torch.zeros(n, dtype=torch.long), dst)

    assert compiles.count("rollback_offsets_seed") >= len(LADDER)
    assert _serve(compiles, call) == []


def test_spec_seed_rows_are_warmed_for_serving(compiles):
    r = _runner()
    _warm_up(r)

    def call(n):
        # The collector tail's rows call for one crossing, padded to the bucket.
        packed = np.zeros((n, 4 + WINDOW), dtype=np.int64)
        packed[:, 1] = 1
        packed[0] = [5, 0, 1, 9, 5, 6, 7, 8]
        inbuild_seed.dispatch(r, [("rows", (packed,), r._mamba_copy_plan[0][1])])

    warmed = compiles.count("spec_seed_rows")
    assert _serve(compiles, call) == []
    assert warmed == len(LADDER)
    assert len(r._pending_mamba_state_copies) == len(LADDER)


def test_seed_copies_are_warmed_for_serving(compiles):
    r = _runner()
    _warm_up(r)
    raws = r._mamba_copy_plan[0][1]

    def call(n):
        src = torch.zeros(n, dtype=torch.int32)
        dst = torch.zeros(n, dtype=torch.int32)
        r._pending_mamba_state_copies.append((raws, src, dst))
        r._flush_mamba_state_seed_copies()

    assert _serve(compiles, call) == []


def test_prefill_draft_seed_is_warmed_for_every_request_count(monkeypatch):
    import inspect

    from vllm_torchtpu.spec_decode import eagle3

    torch._dynamo.reset()
    # The runner's limits (TPUModelRunner.__init__).
    monkeypatch.setattr(torch._dynamo.config, "cache_size_limit", 1024)
    monkeypatch.setattr(torch._dynamo.config, "accumulated_recompile_limit", 1024)
    seen = []

    def backend(gm, example_inputs):
        seen.append(1)
        return gm.forward

    impl = inspect.unwrap(eagle3.Eagle3Proposer._draft_seed_input_ids)
    monkeypatch.setattr(
        eagle3.Eagle3Proposer,
        "_draft_seed_input_ids",
        eagle3._static_shape_args(
            torch.compile(impl, backend=backend, fullgraph=True, dynamic=False)
        ),
    )
    monkeypatch.setattr(eagle3, "synchronize_tensors", lambda *a, **k: None)
    runner = SimpleNamespace(
        num_tokens_paddings=[16, 32, 64],
        num_reqs_paddings=[8, 14],
        max_num_reqs=14,
        _mtp_prefill_only=True,
        device=torch.device("cpu"),
        _precompile_timed=lambda name: contextlib.nullcontext(),
    )
    p = eagle3.Eagle3Proposer.__new__(eagle3.Eagle3Proposer)
    p.runner = runner
    # capture_model and sample_tokens (propose) both run with grad on.
    with torch.enable_grad():
        p._precompile_draft_seed()
        warmed = len(seen)
        for T in runner.num_tokens_paddings:
            for n in range(1, runner.max_num_reqs + 1):
                p._draft_seed_input_ids(
                    torch.zeros(T, dtype=torch.int32),
                    torch.zeros(n, dtype=torch.int64),
                    torch.zeros(n, dtype=torch.int32),
                )
    torch._dynamo.reset()
    assert warmed > 0 and len(seen) == warmed
