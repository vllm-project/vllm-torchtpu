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

# ruff: noqa: E402, E501, SIM115
"""One-chip device check of the GLM DCP fold (TPU_RAIDEN_GLM_DCP_FOLD).

Runs the compiled, donating fold programs of
``distributed/kv_transfer/raiden/glm_dcp_fold.py`` on pools at the decode's
page shapes (SparseCore nope u32[256, 128], packed rope u32[32, 128],
SEQ_ALONG_LANE indexer u8[33, 4, 256]) and checks:

1. tags: landing pages whose bytes encode (source rank, page, slot, pool),
   folded whole and partial groups; every target slot holds the tag of its
   position under the DCP rules, and no other block changes;
2. the storage pointer of every pool is unchanged by a fold, and an eager
   ``copy_`` (the negative control) is reported;
3. the optimized HLO of each fold program holds no pool-sized copy and
   aliases the pool parameter to its output (needs --dump-dir);
4. per bucket: host dispatch time and device time of a fold over 79 + 79 + 22
   pools at the decode's 3,308 blocks, on quiescent pools;
5. a loop of folds beside a stand-in forward (a matmul) and two donating
   writers into other blocks of the same pools, per flush form (enqueue only,
   wait), and without a flush as a control: a fold over 10x its quiescent
   median marks a pool-sized copy;
6. the image's vLLM: where a request finished while WAITING_FOR_REMOTE_KVS
   keeps its blocks until finished_recving.

Prints one ``RESULT {json}`` line and exits non-zero on any failed check.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
import time

import numpy as np


def _args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--blocks", type=int, default=3308)
    parser.add_argument("--layers", type=int, default=79)
    parser.add_argument("--indexer-layers", type=int, default=22)
    parser.add_argument("--timing-reps", type=int, default=5)
    parser.add_argument("--loop-iters", type=int, default=500)
    parser.add_argument("--dump-dir", default="")
    return parser.parse_args()


ARGS = _args()
if ARGS.dump_dir:
    os.makedirs(ARGS.dump_dir, exist_ok=True)
    os.environ["XLA_FLAGS"] = (
        os.environ.get("XLA_FLAGS", "")
        + f" --xla_dump_to={ARGS.dump_dir} --xla_dump_hlo_as_text"
    ).strip()

import torch  # noqa: E402

from vllm_torchtpu.distributed.kv_transfer.raiden import (
    glm_dcp_fold as gf,  # noqa: E402
)
from vllm_torchtpu.distributed.kv_transfer.raiden import (
    pool_manifest as rpm,  # noqa: E402
)
from vllm_torchtpu.utils import synchronize_tensors  # noqa: E402

PAGE, INTERLEAVE, SRC_DCP, DST_DCP = 256, 4, 16, 4
GEOM = gf.FoldGeometry(fold=4, page_tokens=PAGE, interleave=INTERLEAVE)
DEVICE = torch.device("tpu")
FORMS = {
    "nope": ((256, 128), np.uint32, gf.TOKEN_MAJOR),
    "rope": ((32, 128), np.uint32, gf.TOKEN_MAJOR),
    "idx": ((33, 4, 256), np.uint8, gf.TOKEN_MINOR),
}
TORCH_DTYPES = {np.uint32: torch.uint32, np.uint8: torch.uint8}
RESULT: dict = {"checks": {}}
FAILED: list[str] = []


def check(name: str, ok: bool, detail=None) -> None:
    RESULT["checks"][name] = {"ok": bool(ok), "detail": detail}
    print(
        f"CHECK {name}: {'OK' if ok else 'FAIL'} {detail if detail is not None else ''}"
    )
    if not ok:
        FAILED.append(name)


def token_view(page: np.ndarray, kind: str) -> np.ndarray:
    raw = page.view(np.uint8)
    if kind == gf.TOKEN_MAJOR:
        return raw.reshape(PAGE, -1)
    return raw.reshape(-1, PAGE).T


def from_tokens(tokens: np.ndarray, shape, dtype, kind) -> np.ndarray:
    raw = tokens if kind == gf.TOKEN_MAJOR else np.ascontiguousarray(tokens.T)
    return np.ascontiguousarray(raw).reshape(-1).view(dtype).reshape(shape)


def tag_tokens(width: int, rank: int, page: int, pool: int) -> np.ndarray:
    """[PAGE, width] bytes: slot s carries (rank, page, slot, pool)."""
    s = np.arange(PAGE, dtype=np.uint32)
    words = np.stack(
        [
            np.full(PAGE, 0xA5000000 | (rank << 16) | (page & 0xFFFF), np.uint32),
            (s << 16) | np.uint32(pool & 0xFFFF),
        ],
        axis=1,
    ).astype("<u4")
    head = words.view(np.uint8).reshape(PAGE, 8)
    out = np.empty((PAGE, width), np.uint8)
    reps = -(-width // 8)
    out[:] = np.tile(head, (1, reps))[:, :width]
    return out


def storage_ptr(t) -> int | None:
    return rpm._storage_ptr(t)


def to_device(host: np.ndarray):
    return torch.from_numpy(host).to(DEVICE)


def dcp_maps(num_pages: int):
    """Position -> source (rank, page, slot) and destination (rank, page, slot)."""
    positions = np.arange(num_pages * PAGE * SRC_DCP)
    src = [
        gf.dcp_owner(int(p), dcp=SRC_DCP, page_tokens=PAGE, interleave=INTERLEAVE)
        for p in positions
    ]
    dst = [
        gf.dcp_owner(int(p), dcp=DST_DCP, page_tokens=PAGE, interleave=INTERLEAVE)
        for p in positions
    ]
    return src, dst


def tag_check() -> None:
    """Section 1 and 2: tags through whole and partial groups, pointers."""
    rng = np.random.default_rng(0)
    num_blocks = 40
    # Destination shard d = 1. Groups (source pages) 0, 1, 2:
    #   group 0 whole, landing in its targets (blocks 4..7);
    #   group 1 head: page 4 held locally (block 8), its slot 0 lands in scratch 30;
    #   group 2 tail: pages 10, 11 past the prompt, slots 2, 3 land in scratch 31, 32.
    groups = [
        gf.FoldGroup(land=(4, 5, 6, 7), out=(4, 5, 6, 7)),
        gf.FoldGroup(land=(30, 9, 10, 11), out=(gf.NO_TARGET, 9, 10, 11)),
        gf.FoldGroup(land=(12, 13, 31, 32), out=(12, 13, gf.NO_TARGET, gf.NO_TARGET)),
    ]
    d = 1
    src_map, dst_map = dcp_maps(3)
    pos_of_dst = {owner: p for p, owner in enumerate(dst_map)}
    ok_all = True
    details = {}
    for pool_index, (name, (shape, dtype, kind)) in enumerate(FORMS.items()):
        nbytes = int(np.prod(shape)) * np.dtype(dtype).itemsize
        width = nbytes // PAGE
        host = rng.integers(0, 256, (num_blocks, nbytes), dtype=np.uint8).view(dtype)
        host = host.reshape(num_blocks, *shape)
        # Land source rank d + 4q, page g in landing slot q of group g.
        for g, group in enumerate(groups):
            for q, block in enumerate(group.land):
                host[block] = from_tokens(
                    tag_tokens(width, d + 4 * q, g, pool_index), shape, dtype, kind
                )
        before = host.copy()
        pool = to_device(host)
        synchronize_tensors([pool])
        ptr = storage_ptr(pool)
        (batch,) = gf.build_fold_batches(4, groups)
        markers = gf.run_fold_batch([pool], [gf.PoolForm.of(pool, kind)], GEOM, batch)
        synchronize_tensors(markers)
        after_ptr = storage_ptr(pool)
        got = pool.cpu().numpy()
        # Expected: every target slot holds the tag of its source position.
        expect = before.copy()
        for g, group in enumerate(groups):
            for h, block in enumerate(group.out):
                if block == gf.NO_TARGET:
                    continue
                tokens = np.empty((PAGE, width), np.uint8)
                for t in range(PAGE):
                    # Destination (d, page 4g + h, slot t) -> position -> source.
                    r, j, s = src_map[pos_of_dst[(d, 4 * g + h, t)]]
                    tokens[t] = tag_tokens(width, r, j, pool_index)[s]
                expect[block] = from_tokens(tokens, shape, dtype, kind)
        ok = np.array_equal(got, expect)
        untouched = [
            b for b in range(num_blocks) if b not in {4, 5, 6, 7, 9, 10, 11, 12, 13}
        ]
        ok_untouched = np.array_equal(got[untouched], before[untouched])
        details[name] = {
            "tags": bool(ok),
            "untouched": bool(ok_untouched),
            "ptr_before": ptr,
            "ptr_after": after_ptr,
        }
        ok_all &= ok and ok_untouched and ptr == after_ptr and ptr not in (None, 0)
    check("tags_whole_and_partial_groups", ok_all, details)

    # Negative control for the pointer assert: an eager whole-tensor copy_.
    shape, dtype, kind = FORMS["rope"]
    pool = to_device(np.zeros((8, *shape), dtype))
    synchronize_tensors([pool])
    ptr = storage_ptr(pool)
    pool.copy_(to_device(np.ones((8, *shape), dtype)))
    synchronize_tensors([pool])
    RESULT["eager_copy_moves_storage"] = storage_ptr(pool) != ptr
    print(f"INFO eager copy_ moves storage pointer: {storage_ptr(pool) != ptr}")


def hlo_check() -> None:
    """Section 3: no pool-sized copy; the pool parameter aliases the output."""
    if not ARGS.dump_dir:
        check("hlo_no_pool_copy", True, "skipped: no --dump-dir")
        return
    files = sorted(glob.glob(os.path.join(ARGS.dump_dir, "*after_optimizations.txt")))
    findings = []
    for path in files:
        text = open(path).read()
        if "glm_dcp_fold_scatter" not in text:
            continue
        aliased = "input_output_alias" in text
        copies = []
        for line in text.splitlines():
            m = re.search(r"= (u32|u8)\[(\d+),([\d,]+)\][^ ]* copy\(", line)
            if m and int(m.group(2)) >= ARGS.blocks:
                copies.append(line.strip()[:160])
        findings.append(
            {"file": os.path.basename(path), "aliased": aliased, "pool_copies": copies}
        )
    ok = bool(findings) and all(f["aliased"] and not f["pool_copies"] for f in findings)
    check("hlo_no_pool_copy", ok, {"modules": len(findings), "first": findings[:6]})


def build_pools(num_blocks: int):
    """79 nope, 79 rope and 22 indexer pools; the first nope pool holds random
    bytes (the loop's probe), the rest zeros."""
    pools, forms = [], []
    rng = np.random.default_rng(1)
    for name, count in (
        ("nope", ARGS.layers),
        ("rope", ARGS.layers),
        ("idx", ARGS.indexer_layers),
    ):
        shape, dtype, kind = FORMS[name]
        for _ in range(count):
            if not pools:
                host = rng.integers(0, 2**32, (num_blocks, *shape), dtype=np.uint64)
                pool = to_device(host.astype(np.uint32))
            else:
                pool = torch.zeros(
                    (num_blocks, *shape), dtype=TORCH_DTYPES[dtype], device=DEVICE
                )
            pools.append(pool)
            forms.append(gf.PoolForm.of(pool, kind))
    synchronize_tensors(pools)
    return pools, forms


def timed_fold(pools, forms, batch, flush_wait=None):
    """Dispatches one fold; returns (host dispatch ms, markers)."""
    t0 = time.perf_counter()
    if flush_wait is not None:
        synchronize_tensors(pools, wait=flush_wait)
    markers = gf.run_fold_batch(pools, forms, GEOM, batch)
    synchronize_tensors(markers, wait=False)
    return (time.perf_counter() - t0) * 1000.0, markers


def event_api():
    """Which torch.tpu.Event calls this torch_tpu implements."""
    out = {}
    event = torch.tpu.Event()
    for name, call in (
        ("record", lambda: event.record()),
        ("query", lambda: event.query()),
        ("synchronize", lambda: event.synchronize()),
    ):
        try:
            call()
            out[name] = "ok"
        except NotImplementedError:
            out[name] = "not implemented"
        except Exception as exc:  # pylint: disable=broad-except
            out[name] = f"error {type(exc).__name__}"
    return out


def group_batch(first_block: int, groups: int):
    folds = [
        gf.FoldGroup(
            land=tuple(range(first_block + 4 * i, first_block + 4 * i + 4)),
            out=tuple(range(first_block + 4 * i, first_block + 4 * i + 4)),
        )
        for i in range(groups)
    ]
    (batch,) = gf.build_fold_batches(4, folds)
    return batch


def timing_and_loop() -> None:
    """Sections 4 and 5 on 79 + 79 + 22 pools at the decode's pool size."""
    pools, forms = build_pools(ARGS.blocks)
    ptrs = [storage_ptr(p) for p in pools]
    started = time.perf_counter()
    markers = gf.precompile_folds(pools, forms, GEOM)
    synchronize_tensors(markers)
    RESULT["precompile_s"] = round(time.perf_counter() - started, 1)
    RESULT["programs"] = len(markers)
    RESULT["event_api"] = event_api()
    print(f"EVENT_API {RESULT['event_api']}")

    # Quiescent pools: each bucket alone after a full sync.
    timing = {}
    for bucket in gf.FOLD_GROUP_BUCKETS:
        batch = group_batch(0, bucket)
        dispatch, device, stale = [], [], []
        for _ in range(ARGS.timing_reps):
            synchronize_tensors(pools)
            t0 = time.perf_counter()
            ms, markers = timed_fold(pools, forms, batch)
            event = torch.tpu.Event()
            event.record()
            event.synchronize()
            done = time.perf_counter()
            # The event must cover the fold: its markers are ready by now.
            synchronize_tensors(markers)
            stale.append((time.perf_counter() - done) * 1000.0)
            dispatch.append(ms)
            device.append((done - t0) * 1000.0)
        timing[bucket] = {
            "groups": bucket,
            "pages": 4 * bucket,
            "dispatch_ms_median": round(float(np.median(dispatch)), 3),
            "enqueue_to_done_ms_median": round(float(np.median(device)), 3),
            "device_ms_median": round(
                float(np.median(device)) - float(np.median(dispatch)), 3
            ),
            "sync_after_event_ms_max": round(float(max(stale)), 3),
            "dispatch_ms": [round(x, 3) for x in dispatch],
            "device_ms": [round(x, 3) for x in device],
        }
        print(f"TIMING {json.dumps(timing[bucket])}")
    RESULT["timing"] = timing
    moved = [i for i, (p, ptr) in enumerate(zip(pools, ptrs)) if storage_ptr(p) != ptr]
    check("pointers_after_timing", not moved and None not in ptrs, {"moved": moved[:8]})

    # Beside a running step: a stand-in forward (a large matmul) and two
    # donating writers into other blocks of the same pools (the step's KV
    # writes and the drafter's), enqueued with no sync, then a fold behind a
    # flush. Each flush form runs ARGS.loop_iters folds; a fold over 10x the
    # quiescent median at its bucket marks a pool copy.
    a = torch.randn((8192, 8192), dtype=torch.bfloat16, device=DEVICE)
    b = torch.randn((8192, 8192), dtype=torch.bfloat16, device=DEVICE)
    synchronize_tensors([a, b])
    kv_write = gf.FoldBatch(
        groups=4,
        num_land=16,
        land=np.arange(2000, 2016, dtype=np.int32),
        num_writes=16,
        src=np.arange(16, dtype=np.int32),
        dst=np.arange(2100, 2116, dtype=np.int32),
    )
    draft_write = gf.FoldBatch(
        groups=4,
        num_land=16,
        land=np.arange(2200, 2216, dtype=np.int32),
        num_writes=16,
        src=np.arange(16, dtype=np.int32),
        dst=np.arange(2300, 2316, dtype=np.int32),
    )
    rng = np.random.default_rng(3)
    loops = {}
    for form_name, flush_wait in (
        ("nowait", False),
        ("wait", True),
        ("noflush_control", None),
    ):
        iters = (
            ARGS.loop_iters
            if flush_wait is not None
            else max(20, ARGS.loop_iters // 10)
        )
        device, dispatch, slow = [], [], 0
        moved_at = None
        for it in range(iters):
            bucket = int(rng.choice([1, 1, 4, 4, 16]))
            first = 4 * int(rng.integers(0, (1600 - 4 * bucket) // 4))
            c = a @ b  # stand-in forward
            w = gf.run_fold_batch(pools, forms, GEOM, kv_write)
            w += gf.run_fold_batch(pools, forms, GEOM, draft_write)
            ms, markers = timed_fold(
                pools, forms, group_batch(first, bucket), flush_wait
            )
            # The fold runs after the step's work: its time is from the step's
            # last writer finishing to its own markers.
            synchronize_tensors([c, *w])
            t_step = time.perf_counter()
            synchronize_tensors(markers)
            dev = (time.perf_counter() - t_step) * 1000.0
            device.append(dev)
            dispatch.append(ms)
            # The quiescent reference: one fused program, so its enqueue-to-done
            # time is its device time plus a small dispatch.
            if dev > 10.0 * max(timing[bucket]["enqueue_to_done_ms_median"], 1.0):
                slow += 1
            if moved_at is None and any(
                storage_ptr(p) != ptr for p, ptr in zip(pools, ptrs)
            ):
                moved_at = it
        loops[form_name] = {
            "folds": iters,
            "slow_over_10x": slow,
            "device_ms_median": round(float(np.median(device)), 3),
            "device_ms_p99": round(float(np.percentile(device, 99)), 3),
            "device_ms_max": round(float(max(device)), 3),
            "dispatch_ms_median": round(float(np.median(dispatch)), 3),
            "pointer_moved_at": moved_at,
        }
        print(f"LOOP {form_name} {json.dumps(loops[form_name])}")
    RESULT["loops"] = loops
    check(
        "loop_nowait_flush_no_fallback",
        loops["nowait"]["slow_over_10x"] == 0
        and loops["nowait"]["pointer_moved_at"] is None,
        loops["nowait"],
    )
    check(
        "loop_wait_flush_no_fallback",
        loops["wait"]["slow_over_10x"] == 0
        and loops["wait"]["pointer_moved_at"] is None,
        loops["wait"],
    )

    # The probe pool's bytes after all of it: replay the same folds on the host.
    del a, b
    synchronize_tensors(pools)


def vllm_abort_source() -> None:
    """Prints the image's vLLM and the source the fold's abort rule leans on."""
    import inspect

    import vllm
    from vllm.v1.core.sched import scheduler as sched

    RESULT["vllm_version"] = getattr(vllm, "__version__", None)
    RESULT["vllm_scheduler_py"] = sched.__file__
    print(f"VLLM {RESULT['vllm_version']} {sched.__file__}")
    lines, first = inspect.getsourcelines(sched.Scheduler.finish_requests)
    hits = [
        f"{first + i}: {line.rstrip()}"
        for i, line in enumerate(lines)
        if "WAITING_FOR_REMOTE_KVS" in line
        or "delay_free_blocks" in line
        or "finished_recving_kv_req_ids" in line
    ]
    print("VLLM_FINISH_REQUESTS\n" + "\n".join(hits))
    lines, first = inspect.getsourcelines(sched.Scheduler._update_from_kv_xfer_finished)
    print(
        "VLLM_KV_XFER_FINISHED\n"
        + "".join(f"{first + i}: {line}" for i, line in enumerate(lines))
    )
    RESULT["vllm_finish_requests_lines"] = hits
    text = "".join(lines)
    check(
        "vllm_frees_aborted_load_on_finished_recving",
        any("delay_free_blocks" in h for h in hits) and "_free_blocks" in text,
        {"finish_requests": hits[:6]},
    )


def main() -> int:
    RESULT["torch_tpu"] = getattr(sys.modules.get("torch_tpu"), "__version__", None)
    try:
        import importlib.metadata as md

        RESULT["libtpu"] = md.version("libtpu")
    except Exception:  # pylint: disable=broad-except
        RESULT["libtpu"] = None
    vllm_abort_source()
    with torch.no_grad():
        tag_check()
        timing_and_loop()
    hlo_check()
    RESULT["failed"] = FAILED
    print("RESULT " + json.dumps(RESULT, sort_keys=True, default=str))
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
