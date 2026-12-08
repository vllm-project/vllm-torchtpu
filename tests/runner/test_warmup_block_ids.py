# SPDX-License-Identifier: Apache-2.0
"""The spec-decode warmup batch's block ids (runner/tpu_runner.py
``_warmup_block_ids``, ``TPUModelRunner._warmup_spec_batch``).

vLLM's hybrid allocator draws every KV cache group's blocks from one pool and
the unified pool lays block b of every group on the same pages, so no block
id may be held by two (request, group) runs. The warmup batch is driven on a
fake runner (three GDN-like groups of four checkpoint blocks, three
attention-like groups and a one-block group, as Qwen3.8's grouping lays
them) and every block id its new requests take, the mixed prefill requests
included, must be held once. The planted control is the layout that hands
every group of request j the same run from ``1 + j * max(nblks)``: the same
check must find ids held twice there."""

from collections import Counter
from types import SimpleNamespace

from vllm.utils.math_utils import cdiv

from vllm_torchtpu.runner.tpu_runner import TPUModelRunner, _warmup_block_ids

BLOCK_SIZES = (64, 64, 64, 16, 16, 16, 1024)
MAMBA_NBLKS = 4
MAMBA_GROUPS = 3


def _held_twice(requests) -> list[int]:
    """Block ids held by more than one (request, group) run."""
    held = Counter(b for runs in requests for run in runs for b in run)
    return sorted(b for b, n in held.items() if n > 1)


class _Spec:
    def __init__(self, block_size: int, mamba: bool):
        self.block_size = block_size
        self.mamba = mamba

    def max_num_blocks_per_req(self, vllm_config, max_pos: int) -> int:
        return MAMBA_NBLKS if self.mamba else cdiv(max_pos, self.block_size)


def _runner(num_blocks: int = 100_000):
    groups = [
        SimpleNamespace(kv_cache_spec=_Spec(bs, i < MAMBA_GROUPS))
        for i, bs in enumerate(BLOCK_SIZES)
    ]
    seen = []

    def execute_model(so):
        seen.append(so)
        return None

    runner = SimpleNamespace(
        speculative_config=SimpleNamespace(num_speculative_tokens=3),
        kv_cache_config=SimpleNamespace(num_blocks=num_blocks, kv_cache_groups=groups),
        max_model_len=8192,
        vllm_config=None,
        _shard_topk=0,
        max_num_tokens=512,
        max_num_reqs=40,
        execute_model=execute_model,
        sample_tokens=lambda _: None,
        take_draft_token_ids=lambda: None,
        _warmup_spec_decode_cleanup=lambda ids: None,
    )
    return runner, seen


def _new_blocks(seen) -> dict[str, tuple]:
    return {r.req_id: r.block_ids for so in seen for r in so.scheduled_new_reqs}


def test_every_group_of_every_request_takes_its_own_run():
    nblks = [4, 4, 4, 1, 2, 2, 1]
    got = _warmup_block_ids(5, nblks, 3)
    assert len(got) == 3
    for runs in got:
        assert [len(r) for r in runs] == nblks
        for run in runs:
            assert run == list(range(run[0], run[0] + len(run)))
    flat = [b for runs in got for run in runs for b in run]
    assert min(flat) == 5 and max(flat) == 5 + 3 * sum(nblks) - 1
    assert _held_twice(got) == []


def test_the_warmup_batch_holds_each_block_id_once():
    runner, seen = _runner()
    TPUModelRunner._warmup_spec_batch(runner, 33, 16, short=True)
    blocks = _new_blocks(seen)
    batch = [b for rid, b in blocks.items() if "_mix" not in rid]
    assert len(batch) == 33
    assert _held_twice(batch) == []
    assert min(b for runs in batch for run in runs for b in run) >= 1
    # Two prefill chunks (32 requests of 16 tokens a chunk at 512 tokens) and
    # three decode steps ran (the warmup swallows its errors).
    assert len(seen) == 2 + 3


def test_the_mixed_prefill_requests_hold_their_own_blocks():
    runner, seen = _runner()
    TPUModelRunner._warmup_spec_batch(runner, 4, 16, short=True, mixed=True)
    blocks = _new_blocks(seen)
    assert sum("_mix" in rid for rid in blocks) == 3
    assert _held_twice(list(blocks.values())) == []


def test_the_shared_run_layout_is_caught():
    # Planted control: every group of request j at the same run from
    # 1 + j * max(nblks), as the warmup laid them before.
    runner, _ = _runner()
    max_pos = 16 + 3 * 4
    nblks = [
        g.kv_cache_spec.max_num_blocks_per_req(None, max_pos)
        for g in runner.kv_cache_config.kv_cache_groups
    ]
    nblk = max(nblks)
    shared = [
        tuple(list(range(1 + j * nblk, 1 + j * nblk + n)) for n in nblks)
        for j in range(33)
    ]
    assert _held_twice(shared)
