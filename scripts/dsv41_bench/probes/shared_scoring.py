"""Shared index scoring in one index-source layer of a DeepSeek V4.1 prefill step: same results as without it? How fast?

  python scripts/dsv41_bench/probes/shared_scoring.py --export DIR    # any host, no chip: lower and compile for v7x
  PYTHONPATH=$PWD/src python scripts/dsv41_bench/probes/shared_scoring.py --programs DIR [--samples 40] [--budget 270]

The layer is the served op (`csa2_adapter._select_gather_attend` in its bridge: scoring, selection, KV gather and
attention) on 8 ranks, 2,048 rows a rank, 524,288 keys, top-512, with P's libtpu flags and the served scheduler pass.
`off` is the op without a plan, `on` with the words the runner computes (`dsv41_shared_scoring`). Keys, queries, KV and
window are random and differ by rank. Per case one JSON line: whether all five results are equal bit for bit, and us a
call. Cases: two made up (one donor, seven light ranks) and six steps of run s308t; `a` also with all-zero words, and
with the returned IDs of two chunks swapped, which must show in the IDs and in the attention. Exits 1 on a failure.
"""

import argparse
import functools
import json
import os
import pathlib
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
FLAGS = (  # p.env and start_1p1d_epic.sh
    "--xla_tpu_sparse_core_all_gather_offload_min_size_in_bytes=0",
    "--xla_tpu_dvfs_p_state=7",
    "--xla_tpu_use_minor_sharding_for_major_trivial_input=true",
    "--xla_tpu_enable_sparse_core_collective_offload_reduce_scatter=false",
    "--xla_tpu_ars_combiner_threshold_in_bytes=0",
    "--xla_tpu_enable_async_collective_merger=false",
    "--xla_enable_async_all_gather=true",
    "--xla_tpu_enable_sparse_core_collective_offload_all_gather=true",
)
os.environ["LIBTPU_INIT_ARGS"] = " ".join(FLAGS)
os.environ["MOE_FUSED_EP_V2_DISPATCH_CHUNKS"] = "2"  # p.env; a scheduler flag follows from it

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from jax import export, lax  # noqa: E402
from jax.experimental.pallas import tpu as pltpu  # noqa: E402
from jax.sharding import Mesh, NamedSharding  # noqa: E402
from jax.sharding import PartitionSpec as P  # noqa: E402

from vllm_torchtpu.compilation.moe_preprocessing import gather_topology  # noqa: E402
from vllm_torchtpu.compilation.moe_schedule import install_moe_schedule  # noqa: E402
from vllm_torchtpu.kernels.deepseek_v41.csa2.cache import prepare_swa_metadata  # noqa: E402
from vllm_torchtpu.kernels.deepseek_v41.index_selection import shared  # noqa: E402
from vllm_torchtpu.kernels.deepseek_v41.index_selection.fp8.cache import PAGE_ROWS, PackedFP8Layout  # noqa: E402
from vllm_torchtpu.models.vllm.deepseek_v41.v2 import csa2_adapter  # noqa: E402
from vllm_torchtpu.runner import dsv41_shared_scoring as scoring  # noqa: E402

AXIS, RANKS, TOKENS = csa2_adapter.EP_AXIS_NAME, scoring.RANKS, shared.ROWS
WIDTH, TOPK, PAGE, SEQS, RATIO, WINDOW_PAGE, WINDOW_PAGES = 524288, 512, 128, 16, 2, 256, 256
# Like the served pool: pages lie further apart than they are long, and not from row 0 on.
LAYOUT = PackedFP8Layout(8192, 48, 8, PAGE)
STATICS = (LAYOUT.pages, LAYOUT.page_stride, LAYOUT.page_offset, PAGE), TOPK, 8, WIDTH, PAGE, WINDOW_PAGE, RATIO
STATICS += 512**-0.5, False, 16

K = 1000
# One list a rank: its requests as (rows, context tokens).
CASES = dict(
    a=[[(512, 60 * K), (512, 100 * K), (1020, 740 * K)], *[[(300, 100 * K), (724, 90 * K), (512, 110 * K), (508, 95 * K)]] * 7],
    b=[[(2044, 300 * K)], *[[(1024, 50 * K), (1020, 45 * K)]] * 7],
    # Six steps of run s308t, all ranks of a host. Steps sorted by wait: 1/3 and 2/3 into each third (the wait in ms is
    # in the name). The log has each rank's rows, sum(rows x context) and the context of the request with the most work;
    # that request gets the middle of the rows it can have, the others one context that keeps the sum.
    low_1_9=[
        [(1358, 138409), (339, 140066), (339, 140066)], [(1363, 92925), (336, 98297), (337, 98297)], [(2044, 70555)],
        [(1894, 4603), (126, 60047)], [(932, 134754), (552, 56894), (552, 56894)],
        [(1275, 84569), (252, 90090), (252, 90090), (253, 90090)], [(1587, 1908), (224, 7789), (225, 7789)],
        [(141, 564881), (947, 21192), (948, 21192)],
    ],
    low_2_5=[
        [(1530, 126328), (510, 127268)], [(643, 401688), (463, 111521), (463, 111521), (463, 111521)],
        [(1531, 100134), (509, 101396)], [(2044, 2343)], [(2044, 4084)], [(2044, 105459)], [(1352, 192791), (688, 126323)],
        [(1287, 198027), (753, 112695)],
    ],
    mid_3_9=[
        [(347, 41958), (1693, 2871)], [(2044, 32570)], [(1278, 270127), (762, 150854)], [(2044, 139291)], [(2044, 14035)],
        [(2024, 40620)], [(1533, 102071), (507, 104808)], [(2044, 78953)],
    ],
    mid_4_7=[
        [(1448, 58480), (284, 123554), (284, 123554)], [(1357, 108016), (339, 108677), (340, 108677)],
        [(725, 194329), (259, 77492), (260, 77492), (260, 77492), (260, 77492), (260, 77492)], [(2044, 78569)],
        [(1415, 59784), (205, 172995), (206, 172995), (206, 172995)], [(1356, 306968), (340, 306009), (340, 306009)],
        [(1480, 46180), (278, 107796), (278, 107796)], [(1396, 177012), (320, 242411), (320, 242411)],
    ],
    high_7_5=[
        [(1363, 95096), (336, 100617), (337, 100617)], [(824, 702374), (1216, 158639)], [(2044, 27418)],
        [(1518, 8878), (522, 8606)], [(2044, 113382)], [(1564, 48291), (476, 62186)], [(2044, 65882)], [(2044, 52807)],
    ],
    high_9_7=[
        [(2044, 79542)], [(2044, 118870)], [], [], [(1533, 448670), (507, 460653)], [(2044, 18385)],
        [(219, 41781), (1821, 1821)], [(2044, 52791)],
    ],
)  # fmt: skip


def rank_batch(spec, seed):
    """One rank's requests, each the end of a prompt, on scattered pages, padding behind: its facts and row operands."""
    rng = np.random.default_rng(seed)
    batch = [(context - rows, rows) for rows, context in spec]
    if (heaviest := scoring.heaviest(batch)) is not None:  # as the runner orders it
        batch[heaviest], batch[-1] = batch[-1], batch[heaviest]
    free, tables = ((rng.permutation(LAYOUT.pages) for _ in range(2)), np.full((2, SEQS, WIDTH // PAGE), -1, np.int32))
    for table, pages in zip(tables, free):
        for request, (computed, rows) in enumerate(batch):
            used = -(-(computed + rows) // (PAGE * RATIO))
            table[request, :used], pages = pages[:used], pages[used:]
    counts = [rows for _, rows in batch]
    starts = np.cumsum([0, *counts, *[0] * (SEQS - len(batch))]).astype(np.int32)
    ids = np.full(TOKENS, -1, np.int32)
    ids[: starts[-1]] = np.repeat(np.arange(len(batch)), counts)
    positions = np.zeros(TOKENS, np.int32)
    positions[: starts[-1]] = np.concatenate(
        [np.zeros(0, int), *(np.arange(rows) + computed for computed, rows in batch)]
    )
    lengths = np.where(ids >= 0, (positions + 1) // RATIO, 0).astype(np.int32)
    blocks = rng.integers(0, WINDOW_PAGES, (SEQS, WIDTH * RATIO // WINDOW_PAGE)).astype(np.int32)
    with jax.default_device(jax.local_devices(backend="cpu")[0]):
        metadata, bounds, _ = jax.device_get(
            prepare_swa_metadata(
                blocks,
                starts,
                positions,
                np.zeros(SEQS, np.int32),
                page_size=WINDOW_PAGE,
                page_stride=WINDOW_PAGE,
                row_offset=0,
            )
        )
    operands = dict(
        index_table=tables[0], index_lengths=lengths, requests=ids, batch_max=lengths.max(keepdims=True), starts=starts,
        lengths=lengths[:, None], swa_valid=ids >= 0, pages=tables[1], positions=positions, metadata=metadata, bounds=bounds,
    )  # fmt: skip
    return scoring.facts(batch, True), operands


def fp8_words(key, rows, scale):
    """[rows, 128] int32 words of random FP8 features."""
    values = (scale * jax.random.normal(key, (rows, 128, 4))).astype(jnp.float8_e4m3fn)
    return lax.bitcast_convert_type(lax.bitcast_convert_type(values, jnp.uint8), jnp.int32)


def random_operands():
    """What no case changes, for all ranks: keys, queries, the main KV and the window."""
    keys = iter(jax.random.split(jax.random.key(0), 12))
    normal = lambda *shape: jax.random.normal(next(keys), (RANKS * shape[0], *shape[1:]))  # noqa: E731
    uniform = lambda *shape: jax.random.uniform(next(keys), (RANKS * shape[0], *shape[1:]), minval=0.01, maxval=0.1)  # noqa: E731
    records = LAYOUT.pages * PAGE
    fields = fp8_words(next(keys), RANKS * records, 1.0).reshape(-1, PAGE, PAGE)[..., :32]
    scales = lax.bitcast_convert_type(uniform(records), jnp.int32).reshape(-1, PAGE, 1)
    pages = jnp.concatenate([fields, scales], 2).transpose(0, 2, 1)
    below = LAYOUT.page_stride - LAYOUT.page_offset - PAGE_ROWS
    pool = jnp.pad(pages, ((0, 0), (LAYOUT.page_offset, below), (0, 0))).reshape(-1, PAGE)
    angles = 3 * normal(TOKENS, 32)
    return dict(
        index_q=normal(TOKENS, 32, 128).astype(jnp.float8_e4m3fn), index_banks=(pool,), weights=uniform(TOKENS, 32),
        q=normal(TOKENS, 64, 512).astype(jnp.bfloat16), raw=fp8_words(next(keys), RANKS * records, 1.0), scales=uniform(records),
        swa=lax.bitcast_convert_type(normal(2 * WINDOW_PAGES * WINDOW_PAGE, 128, 2).astype(jnp.bfloat16), jnp.int32),
        sink=normal(64),
        rope_rows=jnp.concatenate([jnp.cos(angles), jnp.sin(angles)], 1),
    )  # fmt: skip


# The op's operands in order.
ORDER = [
    "index_q", "index_banks", "index_table", "weights", "index_lengths", "requests", "batch_max", "starts", "lengths",
    "swa_valid", "q", "raw", "high", "scales", "high_scales", "pages", "starts", "swa", "swa_high", "starts", "positions",
    "sink", "rope_rows", "metadata", "bounds", "plan",
]  # fmt: skip


class Layer:
    def __init__(self, devices):
        self.mesh = Mesh(np.asarray(devices), (AXIS,))
        x_mask, y_mask, die_mask = gather_topology(self.mesh)
        self.masks = die_mask, x_mask, y_mask
        self.rows = NamedSharding(self.mesh, P(AXIS))

    def program(self, *operands):
        specs = (P(AXIS),) * len(ORDER)
        masks = () if operands[-1] is None else self.masks
        bridge = csa2_adapter._manual_bridge(csa2_adapter._select_gather_attend, self.mesh, specs, specs[:5])
        return bridge(*operands, *STATICS, masks)

    def abstract(self, arm):
        """The arm's operands without values."""

        def sds(x, ranks=1):
            return jax.ShapeDtypeStruct((x.shape[0] * ranks, *x.shape[1:]), x.dtype, sharding=self.rows)

        named = jax.tree.map(sds, jax.eval_shape(random_operands))
        named |= {name: sds(x, RANKS) for name, x in rank_batch([(8, 1000)], 0)[1].items()}
        if arm == "on":
            named["plan"] = sds(np.zeros(shared.WORDS, np.int32), RANKS)
        return [named.get(name) for name in ORDER]

    def compile(self, arm, blob):
        program = export.deserialize(blob).call

        def run(*operands):
            return program(*operands)

        run.__name__ = f"shared_scoring_{arm}"
        # torch_tpu keeps bf16 roundings between fused ops; so do we.
        options = {"xla_allow_excess_precision": False}
        return jax.jit(run, compiler_options=options).lower(*self.abstract(arm)).compile()

    def put(self, by_rank):
        """A sharded array whose rank i holds by_rank[i]."""
        rows = len(by_rank[0])
        shape = (rows * RANKS, *by_rank[0].shape[1:])
        return jax.make_array_from_callback(shape, self.rows, lambda index: by_rank[(index[0].start or 0) // rows])


def time_arms(calls, samples):
    """arm -> us a call, one entry a sample: (5 queued calls - 1 call) / 4, arms interleaved."""
    us = {arm: [] for arm in calls}
    for i in range(samples):
        for arm in list(calls)[:: 1 if i % 2 else -1]:
            t0 = time.perf_counter()
            jax.block_until_ready(calls[arm]())
            t1 = time.perf_counter()
            for _ in range(5):
                out = calls[arm]()
            jax.block_until_ready(out)
            us[arm].append((time.perf_counter() - t1 - (t1 - t0)) / 4 * 1e6)
    return us


def run_cases(layer, programs, names, samples):
    start = time.monotonic()
    with ThreadPoolExecutor(2) as pool:
        off, on = pool.map(lambda arm: layer.compile(arm, (programs / f"{arm}.bin").read_bytes()), ("off", "on"))
    print(f"compiled in {time.monotonic() - start:.0f} s", flush=True)
    common = jax.jit(random_operands, out_shardings=layer.rows)()
    equal = jax.jit(lambda *xs: jnp.stack([(x == y).all() for x, y in zip(*xs)]))
    passed = True
    for name in names:
        facts, ranks = zip(*(rank_batch(spec, 11 + i) for i, spec in enumerate(CASES[name])))
        named = common | {key: layer.put([rank[key] for rank in ranks]) for key in ranks[0]}
        operands = [named.get(key) for key in ORDER]
        words = scoring.plan(facts, layer.masks)
        plans = {"on": words}
        if name == "a":
            swapped = words.copy()
            moved = shared.BACK + words[0, shared.FIRST] + np.arange(2)
            swapped[0, moved] = words[0, moved[::-1]]
            plans |= {"zero": np.zeros_like(words), "swapped": swapped}
        calls = {"off": functools.partial(off, *operands)}
        calls |= {arm: functools.partial(on, *operands[:-1], layer.put(plan)) for arm, plan in plans.items()}
        reference = calls["off"]()
        same = {arm: np.asarray(equal(calls[arm](), reference)).tolist() for arm in plans}
        del reference
        calls.pop("swapped", None)
        passed &= all(all(same[arm]) for arm in calls if arm != "off") and not any(same.get("swapped", [])[:2])
        p50 = {arm: round(float(np.median(us)), 1) for arm, us in time_arms(calls, samples).items()}
        gives = {
            rank: own[shared.GIVE : shared.GIVE + shared.LANES].tolist()
            for rank, own in enumerate(words)
            if own[3:6].any()
        }
        print(
            json.dumps(dict(case=name, equal=same, p50_us=p50, gain_us=round(p50["off"] - p50["on"], 1), gives=gives)),
            flush=True,
        )
    print("PASS" if passed else "FAIL", flush=True)
    return int(not passed)


def v7x_without_a_chip():
    """Make this process lower for a v7x-8 it does not have; returns its devices."""
    from jax._src import tpu_info
    from jax._src.pallas.mosaic import tpu_info as mosaic_info
    from jax.experimental import topologies

    v7x = tpu_info.get_tpu_info_for_chip(tpu_info.ChipVersion.TPU_7X, 1)
    for module in (tpu_info, mosaic_info, pltpu):
        module.get_tpu_info, module.is_tpu_device = lambda: v7x, lambda: True
    devices = list(topologies.get_topology_desc("tpu7x:2x2x1", "tpu").devices)
    jax.devices, jax.default_backend = lambda *_, **__: devices, lambda: "tpu"
    return devices


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--export", type=pathlib.Path, help="lower both arms into this directory, compile them, and stop"
    )
    parser.add_argument("--programs", type=pathlib.Path, help="directory of the lowered arms")
    parser.add_argument("--arms", default="off,on", help="with --export")
    parser.add_argument("--cases", default=",".join(CASES))
    parser.add_argument("--samples", type=int, default=40)
    parser.add_argument("--budget", type=float, default=270.0, help="wall seconds of a run on the chip")
    opts = parser.parse_args()
    layer = Layer(v7x_without_a_chip() if opts.export else jax.devices())
    install_moe_schedule()
    if not opts.export:
        timer = threading.Timer(opts.budget, lambda: (print("FAIL: past the budget", flush=True), os._exit(124)))
        timer.daemon = True
        timer.start()
        return run_cases(layer, opts.programs, opts.cases.split(","), opts.samples)
    for arm in opts.arms.split(","):
        start = time.monotonic()
        blob = export.export(jax.jit(layer.program), platforms=("tpu",))(*layer.abstract(arm)).serialize()
        (opts.export / f"{arm}.bin").write_bytes(blob)
        print(f"lowered {arm} in {time.monotonic() - start:.0f} s", flush=True)
        start = time.monotonic()
        (opts.export / f"{arm}.hlo").write_text(layer.compile(arm, blob).as_text())
        print(f"compiled {arm} in {time.monotonic() - start:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
