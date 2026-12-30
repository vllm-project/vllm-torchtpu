"""DSv4.1 output projection, Q-B, Q-A and the mHC seam: kernel vs kernel on one v7x-8.

A case is <kernel>:<rows per rank>, a variant <tree>/<mode>: ``single`` is the
one-core kernel, ``pairN`` the chip-pair split with N wo_a groups (oproj) or N
head pairs (qb) read from a VMEM copy that XLA stages ahead of the call. Every
variant runs the same chain of LAYERS calls with distinct weights; before each
call a VMEM-only kernel stands in for the op that precedes it when served (csa2,
Q-A), so a staged copy has somewhere to hide. Times are the kernel's own ops in
the device trace; outputs are compared bitwise with the first variant's. Run
from the repo root, a second source tree next to it for the base:

  git archive --prefix=base_src/ sm2 src | tar -x
  python scripts/dsv41_bench/probes/proj_bench.py --case oproj:128 base/single new/pair2
"""

import argparse
import functools
import glob
import importlib
import inspect
import os
import pathlib
import sys
import tempfile
import threading
import time
import types
from concurrent.futures import ThreadPoolExecutor

os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
os.environ.setdefault(
    "LIBTPU_INIT_ARGS",
    "--xla_tpu_sparse_core_all_gather_offload_min_size_in_bytes=0"
    " --xla_tpu_dvfs_p_state=7",
)

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from jax.experimental import pallas as pl  # noqa: E402
from jax.experimental.pallas import tpu as pltpu  # noqa: E402
from jax.sharding import Mesh, NamedSharding  # noqa: E402
from jax.sharding import PartitionSpec as P  # noqa: E402

REPO = pathlib.Path(__file__).resolve().parents[3]
LAYERS, RANKS, AXIS = 4, 8, "ranks"
FP8, BF16, F32 = jnp.float8_e4m3fn, jnp.bfloat16, jnp.float32
# Length of the op before each kernel in a decode step (csa2; Q-A), us.
STAND_IN_US = dict(oproj=20, qb=6)


def load_tree(root):
    """One source tree's kernel modules, without the package's registrations."""
    for name in [n for n in sys.modules if n.split(".")[0] == "vllm_torchtpu"]:
        del sys.modules[name]
    for package in ("vllm_torchtpu", "vllm_torchtpu.layers"):
        module = types.ModuleType(package)
        module.__path__ = [str(root.joinpath(*package.split(".")))]
        sys.modules[package] = module
    names = dict(
        oproj="deepseek_v41.output_projection",
        qb="attention_preprocessing.qb_rope",
        qa="attention_preprocessing.qa_rope",
        mhc="deepseek_v41.mhc.shifted_post_pre_rms",
        cost="deepseek_v41.cost_estimates",
    )
    out = types.SimpleNamespace()
    for key, name in names.items():
        try:
            setattr(out, key, importlib.import_module(f"vllm_torchtpu.kernels.{name}"))
        except ModuleNotFoundError:
            setattr(out, key, None)
    return out


def stand_in(x, token, us):
    """x unchanged, after ``us`` of vector work that XLA cannot reorder."""

    def body(x_ref, token_ref, out_ref, state):
        state[...] = jnp.ones(state.shape, F32)

        def spin(_, carry):
            state[...] = state[...] * jnp.float32(0.999)
            return carry

        jax.lax.fori_loop(0, us * 16, spin, 0)

    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    return pl.pallas_call(
        body,
        out_shape=pltpu.HBM(x.shape, x.dtype),
        in_specs=[hbm, hbm],
        out_specs=hbm,
        scratch_shapes=[pltpu.VMEM((256, 512), F32)],
        input_output_aliases={0: 0},
        cost_estimate=pl.CostEstimate(int(us * 1.155e9), 0, 0),
        name="stand_in",
    )(x, token)


def operand_shapes(kernel, rows):
    """(shape, dtype, scale, per layer) of every operand of one rank."""
    if kernel == "oproj":
        return dict(
            x=((rows, 64, 512), BF16, 1.0, False),
            wa=((4096, 8192), FP8, 2.0, True),
            sa=((8192,), F32, 0.01, True),
            wb=((8192, 5120), FP8, 2.0, True),
            sb=((5120,), F32, 0.01, True),
        )
    if kernel == "qb":
        return dict(
            x=((rows, 1280), BF16, 1.0, False),
            w=((1280, 32768), FP8, 2.0, True),
            s=((32768,), F32, 0.01, True),
            rope=((rows, 64), F32, 0.7, False),
        )
    if kernel == "qa":
        return dict(
            x=((rows, 5120), BF16, 1.0, False),
            w=((5120, 1792), FP8, 2.0, True),
            s=((1792,), F32, 0.01, True),
            gq=((1280,), BF16, 1.0, True),
            gk=((512,), BF16, 1.0, True),
            rope=((rows, 64), F32, 0.7, False),
        )
    if kernel == "layer":
        return {
            f"{part}.{name}": spec
            for part in ("mhc", "qa", "qb", "oproj", "mhc2")
            for name, spec in operand_shapes(part.removesuffix("2"), rows).items()
            if spec[3] or part == "mhc" or name == "rope"
        }
    return dict(
        x=((rows, 5120), BF16, 0.5, False),
        flat=((rows, 20480), BF16, 0.5, False),
        post=((rows, 4, 1), F32, 1.0, False),
        comb=((rows, 4, 4), F32, 0.25, False),
        pre=((rows, 4), F32, 1.0, False),
        weight=((20480, 128), BF16, 0.01, True),
        scale=((3,), F32, 0.2, True),
        base=((24,), F32, 0.1, True),
        norm=((5120,), BF16, 1.0, True),
    )


def is_positive(name):
    return name.split(".")[-1] in ("s", "sa", "sb", "post", "comb", "pre", "scale")


def make_operands(mesh, kernel, rows, abstract):
    """{name: [ranks, ...] array, or one per layer in a list}."""
    sharding = NamedSharding(mesh, P(AXIS))

    @functools.partial(jax.jit, static_argnums=range(1, 6))
    def draw(key, shape, dtype, scale, positive, same):
        # Weights agree on every rank; activations and gates do not.
        raw = jax.random.normal(key, ((1 if same else RANKS),) + shape, F32) * scale
        if positive:
            raw = jnp.abs(raw) + 1e-3
        return jnp.broadcast_to(raw, (RANKS,) + shape).astype(dtype)

    def one(i, name, spec, layer=0):
        shape, dtype, scale, layered = spec
        if abstract:
            return jax.ShapeDtypeStruct((RANKS,) + shape, dtype, sharding=sharding)
        key = jax.random.fold_in(jax.random.key(i), layer)
        value = draw(key, shape, dtype, scale, is_positive(name), layered)
        return jax.device_put(value, sharding)

    out = {}
    for i, (name, spec) in enumerate(operand_shapes(kernel, rows).items()):
        layered = spec[-1]
        out[name] = (
            [one(i, name, spec, layer) for layer in range(LAYERS)]
            if layered
            else one(i, name, spec)
        )
    return out


def staged_columns(kernel, mode):
    """{weight: columns of the copy that ``mode`` stages in VMEM}. A layer's mode
    is pair<oproj count>+<qb count>."""
    counts = mode.removeprefix("pair").split("+")
    if not mode.startswith("pair"):
        return {}
    names = dict(oproj=("wa",), qb=("w",), layer=("oproj.wa", "qb.w"))[kernel]
    return {n: int(c) * 1024 for n, c in zip(names, counts) if int(c)}


def heads_for(mesh, pairs, weights, columns, abstract):
    """Each layer's [ranks, k, columns]: the first columns of each rank's half."""
    ranks, k, n = weights[0].shape
    sharding = NamedSharding(mesh, P(AXIS))
    first = [half * (n // 2) for _, half in pairs]

    @jax.jit
    def take(w):
        return jnp.stack([w[r, :, first[r] : first[r] + columns] for r in range(ranks)])

    if abstract:
        shape = (ranks, k, columns)
        return [
            jax.ShapeDtypeStruct(shape, w.dtype, sharding=sharding) for w in weights
        ]
    return [jax.device_put(take(w), sharding) for w in weights]


def call_kernel(tree, kernel, mode, pairs, ops, rank, head, *carry):
    """One layer's call; ``ops`` are its operands on one rank."""
    if kernel == "oproj":
        args = tuple(ops[k] for k in ("x", "wa", "sa", "wb", "sb"))
        if mode == "single":
            return (tree.oproj.fused_output_projection(*args),)
        return (
            tree.oproj.fused_output_projection_pair(*args, rank, head, pairs=pairs),
        )
    if kernel == "qb":
        args = tuple(ops[k] for k in ("x", "w", "s", "rope"))
        if mode == "single":
            return (tree.qb.fused_qb_rope(*args, exact_rows=True),)
        name = "pairs"
        if "chip_pairs" in inspect.signature(tree.qb.fused_qb_rope_pair).parameters:
            name = "chip_pairs"
        return (tree.qb.fused_qb_rope_pair(*args, rank, head=head, **{name: pairs}),)
    if kernel == "qa":
        args = tuple(ops[k] for k in ("x", "w", "s", "gq", "gk", "rope"))
        return tree.qa.fused_qa_kv_norm_rope(*args, kv_words=True)
    if kernel == "layer":
        return call_layer(tree, mode, pairs, ops, rank, head, *carry)
    layout = dict(early_prep=True, unpadded_gates=True, fused_gates=True)
    layout["gate_input_mode"] = tree.mhc.GateInputMode.HBM
    known = inspect.signature(tree.mhc.shifted_post_pre_rms).parameters
    rows = ops["x"].shape[0]
    if "unpinned_seam_inputs" in known:
        layout["unpinned_seam_inputs"] = rows <= 128
    flat, post, comb, value, pre = carry or (
        ops[k] for k in ("flat", "post", "comb", "x", "pre")
    )
    return tree.mhc.shifted_post_pre_rms(
        value, flat, post, comb, ops["weight"], ops["scale"], ops["base"], pre,
        norm_weight=ops["norm"], **layout,
    )  # fmt: skip


def call_layer(tree, mode, pairs, ops, rank, heads, *carry):
    """One decoder layer around its projections: seam, Q-A, Q-B, (csa2), output
    projection, seam, (MoE)."""

    def part(name, **inputs):
        own = {k.split(".")[1]: v for k, v in ops.items() if k.split(".")[0] == name}
        return own | inputs

    kind = "pair" if mode.startswith("pair") else "single"
    long = ops["mhc.x"].shape[0] > 128
    seam = functools.partial(call_kernel, tree, "mhc", mode, pairs)
    carry = carry or tuple(
        ops[f"mhc.{k}"] for k in ("flat", "post", "comb", "x", "pre")
    )
    *carry, value, pre = seam(part("mhc", x=carry[3]), rank, None, *carry)
    qr, kv = call_kernel(tree, "qa", mode, pairs, part("qa", x=value), rank, None)
    (q,) = call_kernel(
        tree, "qb", kind, pairs, part("qb", x=qr), rank, heads.get("qb.w")
    )
    q = stand_in(q, kv, 1 if long else 26)
    (y,) = call_kernel(
        tree, "oproj", kind, pairs, part("oproj", x=q), rank, heads.get("oproj.wa")
    )
    *carry, value, pre = seam(part("mhc2", x=y), rank, None, *carry, y, pre)
    return *carry, stand_in(value, y, 1 if long else 100), pre


def chain(tree, kernel, mode, mesh, pairs):
    us = STAND_IN_US.get(kernel, 0)

    def one_rank(operands, head, rank):
        ops, head = jax.tree.map(lambda v: v[0], (operands, head))
        x, outs, token = ops.get("x"), [], jnp.zeros((8, 128), F32)
        for i in range(LAYERS):
            layer = {k: v[i] if isinstance(v, list) else v for k, v in ops.items()}
            if us and x.shape[0] <= 128:
                x = stand_in(x, token, us)
                layer["x"] = x
            staged = {k: v[i] for k, v in head.items()}
            layer_head = (
                staged if kernel == "layer" else next(iter(staged.values()), None)
            )
            carry = outs[-1] if kernel in ("mhc", "layer") and outs else ()
            outs.append(
                call_kernel(tree, kernel, mode, pairs, layer, rank, layer_head, *carry)
            )
            token = outs[-1][0]
        return jax.tree.map(lambda a: a[None], outs)

    def run(operands, head, rank):
        return jax.shard_map(
            one_rank, mesh=mesh, in_specs=P(AXIS), out_specs=P(AXIS), check_vma=False
        )(operands, head, rank)

    return jax.jit(run, compiler_options={"xla_allow_excess_precision": False})


@jax.jit
def compare(got, want):
    """(elements whose bits differ, elements of ``want`` that are not finite)."""

    def one(a, b):
        bits = {1: jnp.uint8, 2: jnp.uint16, 4: jnp.uint32}[a.dtype.itemsize]
        view = functools.partial(jax.lax.bitcast_convert_type, new_dtype=bits)
        finite = jnp.isfinite(b) if jnp.issubdtype(b.dtype, jnp.floating) else True
        return jnp.sum(view(a) != view(b)), jnp.sum(jnp.logical_not(finite))

    pairs = [one(a, b) for a, b in zip(jax.tree.leaves(got), jax.tree.leaves(want))]
    return sum(d for d, _ in pairs), sum(n for _, n in pairs)


def trace_ops(fn, args, runs):
    """{op: (us per layer, events per layer)} and the module's us per layer."""
    with tempfile.TemporaryDirectory() as path:
        with jax.profiler.trace(path):
            for _ in range(runs):
                out = fn(*args)
            jax.block_until_ready(out)
        file = glob.glob(f"{path}/**/*.xplane.pb", recursive=True)[0]
        data = jax.profiler.ProfileData.from_file(file)
    ops, module, planes = {}, 0.0, 0
    for plane in data.planes:
        if not plane.name.startswith("/device:TPU"):
            continue
        planes += 1
        for line in plane.lines:
            if line.name == "XLA Modules":
                module += sum(e.duration_ns for e in line.events)
            if line.name == "XLA Ops":
                for e in line.events:
                    name = e.name.split(" = ")[0].lstrip("%").split(".")[0]
                    us, n = ops.get(name, (0.0, 0))
                    ops[name] = (us + e.duration_ns / 1e3, n + 1)
    per = max(planes, 1) * runs * LAYERS
    return {k: (us / per, n / per) for k, (us, n) in ops.items()}, module / 1e3 / per


def watchdog(seconds):
    def expire():
        print(f"FAIL: past the {seconds:.0f} s budget", flush=True)
        os._exit(124)

    timer = threading.Timer(seconds, expire)
    timer.daemon = True
    timer.start()


def chip_pairs(devices):
    """((chip-mate's mesh index, half), ...) of every mesh index."""
    chips = {}
    for i, d in enumerate(devices):
        chips.setdefault(tuple(d.coords), []).append(i)
    table = {}
    for a, b in chips.values():
        table[a], table[b] = (b, 0), (a, 1)
    return tuple(table[i] for i in range(len(devices)))


def main(devices=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--case", action="append", nargs="+", required=True,
        metavar=("KERNEL:ROWS", "TREE/MODE"),
    )  # fmt: skip
    parser.add_argument("--tree", action="append", default=[], metavar="NAME=DIR")
    parser.add_argument("--runs", type=int, default=20)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--budget", type=float, default=900.0, help="wall seconds")
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--ops", action="store_true", help="print every op's time")
    opts = parser.parse_args()
    watchdog(opts.budget)
    start = time.monotonic()
    roots = dict(base=REPO / "base_src/src", new=REPO / "src")
    roots |= {k: pathlib.Path(v) for k, v in (t.split("=") for t in opts.tree)}
    used = {v.split("/")[0] for case in opts.case for v in case[1:]}
    trees = {name: load_tree(roots[name]) for name in roots if name in used}
    devices = devices or jax.devices()[:RANKS]
    mesh = Mesh(np.asarray(devices), axis_names=(AXIS,))
    pairs = chip_pairs(devices)
    sharding = NamedSharding(mesh, P(AXIS))
    if opts.compile_only:
        rank = jax.ShapeDtypeStruct((RANKS,), jnp.int32, sharding=sharding)
    else:
        rank = jax.device_put(np.arange(RANKS, dtype=np.int32), sharding)

    jobs, failed = [], False
    with ThreadPoolExecutor(8) as pool:
        for case, *variants in opts.case:
            kernel, rows = case.split(":")
            operands = make_operands(mesh, kernel, int(rows), opts.compile_only)
            built = {}
            for variant in variants:
                tree, mode = variant.split("/")
                head = {
                    name: heads_for(
                        mesh, pairs, operands[name], columns, opts.compile_only
                    )
                    for name, columns in staged_columns(kernel, mode).items()
                }
                try:
                    lowered = chain(trees[tree], kernel, mode, mesh, pairs).lower(
                        operands, head, rank
                    )
                except Exception as err:  # report, and keep the other variants
                    failed = True
                    print(f"{case} {variant}: trace FAILED {str(err)[:600]}")
                    continue
                built[variant] = (pool.submit(lowered.compile), head)
            jobs.append((case, operands, built))
        print(f"[{time.monotonic() - start:.0f} s] lowered", flush=True)
        compiled = []
        for case, operands, built in jobs:
            ready = {}
            for variant, (future, head) in built.items():
                try:
                    ready[variant] = (future.result(), (operands, head, rank))
                except Exception as err:
                    failed = True
                    print(f"{case} {variant}: compile FAILED {str(err)[:1500]}")
            compiled.append((case, ready))
    print(f"[{time.monotonic() - start:.0f} s] compiled", flush=True)
    if opts.compile_only:
        return int(failed)

    # The seam's kernel is named after the enclosing shard_map in the trace.
    print(
        f"{'case':12}{'variant':16}{'kernel us':>10}{'layer us':>10}{'other us':>10}"
        f"{'bits differ':>12}"
    )
    for case, ready in compiled:
        want = None
        rows = {v: [] for v in ready}
        for variant, (fn, args) in ready.items():
            out = jax.block_until_ready(fn(*args))
            if want is None:
                want = out
            differ, bad = (int(v) for v in compare(out, want))
            failed |= bool(differ or bad)
            rows[variant].append(differ + bad)
        for i in range(opts.rounds):
            for variant in list(ready)[:: 1 if i % 2 else -1]:
                fn, args = ready[variant]
                rows[variant].append(trace_ops(fn, args, opts.runs))
        for variant, (differ, *rounds) in rows.items():
            kernel_us, layer_us, spin = [], [], []
            for ops, module in rounds:
                spin.append(ops.get("stand_in", (0.0, 0))[0])
                mine = [
                    us for k, (us, _) in ops.items()
                    if any(p in k for p in ("projection", "_rope", "shard_map"))
                ]  # fmt: skip
                kernel_us.append(sum(mine))
                layer_us.append(module - spin[-1])
            k, m = np.median(kernel_us), np.median(layer_us)
            print(
                f"{case:12}{variant:16}{k:10.2f}{m:10.2f}{m - k:10.2f}{differ:12d}",
                flush=True,
            )
            if opts.ops:
                for name, (us, n) in sorted(
                    rounds[-1][0].items(), key=lambda v: -v[1][0]
                ):
                    if us >= 0.05:
                        print(f"    {name[:60]:60}{us:9.2f} us x{n:.1f}")
    print(f"[{time.monotonic() - start:.0f} s] {'FAIL' if failed else 'PASS'}")
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
