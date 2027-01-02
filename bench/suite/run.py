"""Run one interleaved process per repeat and worker budget, retaining raw samples."""
import argparse
import ctypes as c
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import resource
import subprocess
import sys

import numpy as np

from cases import SEARCH, workloads

BLOOD = {"blood", "baseline", "team", *SEARCH}


def aligned(shape, dtype):
    size = math.prod(shape)
    width = np.dtype(dtype).itemsize
    data = np.empty(size + 64 // width, dtype=dtype)
    start = (-data.ctypes.data % 64) // width
    view = data[start:start+size].reshape(shape)
    view.fill(np.nan)
    return view


def inputs(shape, batch, bits, seed, analytic=False):
    rng = np.random.default_rng([seed, bits, int(batch), *shape])
    axes = (-1,) if batch else tuple(range(len(shape)))
    x = aligned(shape, np.float32 if bits == 32 else np.float64)
    if analytic and len(shape) == 1 and shape[0] > 2:
        # Independent closed forms even for implementations related to NumPy.
        n = shape[0]
        x.fill(0)
        x[1] = 1
        expected = np.exp((-2j * np.pi / n) * np.arange(n//2 + 1))
        z = aligned(expected.shape, np.complex64 if bits == 32 else np.complex128)
        z.fill(0)
        z[0], z[1] = 1, -1j
        t = np.arange(n)
        inverse = (1 + 2*np.sin((2 * np.pi / n) * t)) / n
        if n % 2 == 0:
            z[-1] = 2
            inverse += np.where(t % 2, -2., 2.) / n
        return x, z, expected, inverse
    x[:] = rng.standard_normal(shape)
    expected = np.fft.rfftn(x.astype(np.float64), axes=axes)
    z = aligned(expected.shape, np.complex64 if bits == 32 else np.complex128)
    # A different signal gives valid Hermitian boundary planes even in N-D.
    z[:] = np.fft.rfftn(rng.standard_normal(shape), axes=axes)
    inverse = np.fft.irfftn(z.astype(np.complex128), s=tuple(shape[i] for i in axes), axes=axes)
    return x, z, expected, inverse


def error(actual, expected):
    diff = np.abs(actual - expected)
    ref = np.abs(expected)
    peak = float(diff.max() / ref.max())
    rms = float(np.sqrt(np.sum(diff**2, dtype=np.float64) / np.sum(ref**2, dtype=np.float64)))
    if not math.isfinite(peak + rms):
        raise ValueError("non-finite result")
    return dict(peak=peak, l2=rms, absolute=float(diff.max()))


def libraries(folder, single, planner):
    if single in SEARCH:
        source = "baseline" if single == "oldpower" else "blood"
        return {(single, bits): lib for (_, bits), lib in libraries(folder, source, False).items()}
    result = {}
    for name in ("blood", "baseline", "team", "rust", "fftw", "pocket", "pffft", "mkl", "vdsp", "aocl", "fftz", "armpl", "cmsis"):
        if single and single not in (name, name + "32", name + "64"):
            continue
        if name in ("baseline", "team") and not (folder / f"{name}.so").exists():
            continue
        shared = name in ("blood", "baseline", "team", "rust")
        if not shared and not (folder / f"{name}32.so").exists():
            continue
        for bits in (32, 64):
            if not shared and single and single not in (name, name + str(bits)):
                continue
            lib = c.CDLL(str(folder / (name + ("" if shared else str(bits)) + ".so")))
            if name in ("blood", "baseline", "team") and bits == 32:
                lib.blood_thread_enter()
            result[name, bits] = lib
    if planner and not single:
        for mode in SEARCH:
            for bits in (32, 64):
                result[mode, bits] = result["baseline" if mode == "oldpower" else "blood", bits]
    return result


def measure(lib, name, case, data, pressure, count, latency, cold):
    x, z, expected, inverse = data
    bits, workers = case["bits"], case["workers"]
    if name in BLOOD:
        kind = "quarters" if workers > 1 else "row"
        if case["batch"]:
            kind = "batch"
        elif x.ndim > 1:
            kind = "parallel" if workers > 1 else "grid"
        if name in ("power", "oldpower"):
            kind = "power"
        if name == "direct":
            kind = "direct"
        symbol = f"trial_{kind}_{bits}"
    elif name == "rust":
        symbol = f"trial_suite_{bits}"
    else:
        symbol = "trial"
    fn = getattr(lib, symbol)
    fn.argtypes = [c.c_void_p, c.c_size_t] * 8
    fn.restype = c.c_uint32
    mode = {"measure": 1, "measured": 1, "exhaustive": 2, "reuse": 3}.get(name, 0)
    cfg = np.array([count, latency, cold, workers, case["batch"], mode, *x.shape],
                   dtype=np.uint64)
    times = np.zeros(6 + latency + cold, dtype=np.uint64)
    f, y, pair = aligned(z.shape, z.dtype), aligned(x.shape, x.dtype), aligned(x.shape, x.dtype)
    before = x.copy(), z.copy()
    args = []
    for a in (cfg, x, z, f, y, pair, pressure, times):
        args.extend([a.ctypes.data, a.size * (2 if a.dtype.kind == "c" else 1)])
    status = fn(*args)
    if name in BLOOD and lib.blood_last_trap_code():
        raise RuntimeError(f"{symbol} trapped")
    if status == 2:
        return dict(skip="size")
    if status != 1 or not np.all(times[3:6]):
        raise RuntimeError((symbol, status, times))
    if not np.array_equal(x, before[0]) or not np.array_equal(z, before[1]):
        raise ValueError("input changed")
    metrics = dict(forward=error(f, expected), inverse=error(y, inverse),
                   pair=error(pair, x.astype(np.float64)))
    limit = 2e-5 if bits == 32 else 2e-12
    rejected = any(max(m["peak"], m["l2"]) >= limit for m in metrics.values())
    if rejected and x.ndim == 1:
        # Independent spot check, including when the reference shares ancestry
        # with the candidate. Reduce phases before floating-point conversion.
        k = int(np.argmax(abs(f - expected)))
        phase = (k * np.arange(x.size)) % x.size
        direct = np.sum(x * np.exp((-2j * np.pi / x.size) * phase))
        metrics["direct_bin"] = dict(k=k, peer=float(abs(f[k] - direct)),
                                     reference=float(abs(expected[k] - direct)))
    result = dict(ns=times.tolist(), **metrics)
    if rejected:
        result["rejected"] = True
    return result


def skip(name, case, suite):
    shape = case["shape"]
    if name in ("power", "oldpower", "direct"):
        if len(shape) != 1 or case["workers"] > 1:
            return "serial row only"
        if name != "direct" and (shape[0] < 2 or shape[0] & (shape[0] - 1)):
            return "binary row only"
    if name == "measure" and (suite not in ("focus", "smoke") or
                              (len(shape) == 1 and shape[0] not in (480, 997, 1024, 4096, 65536)) or
                              (len(shape) > 1 and shape not in ((8, 480), (256, 256)))):
        return "outside measured planning panel"
    if name in ("pffft", "vdsp", "rust", "cmsis"):
        if case["workers"] > 1:
            return "serial adapter"
        if len(shape) > 1 and not case["batch"]:
            return "row adapter"
    if name == "vdsp" and shape[-1] % 2:
        return "even lengths only"
    if name == "pocket" and len(shape) == 1 and case["workers"] > 1:
        return "serial 1-D"
    return None


def run(args):
    seed = json.loads(args.holdout.read_text())["seed"] if args.holdout else 94021
    rng = random.Random(seed + args.process)
    cases = workloads(args.suite, args.workers, args.holdout)
    if args.suite == "memory":
        cases = [case for case in cases if case[2] == int(args.single[-2:])]
    rng.shuffle(cases)
    libs = libraries(args.build, args.single, args.suite == "planner")
    names = list(dict.fromkeys(k for k, bits in libs))
    if "fftw" in names and args.suite in ("smoke", "focus"):
        names.append("measure")
    detailed = args.suite in ("focus", "holdout", "planner")
    pressure = None
    path = args.out / f"{args.single or 'all'}-{args.workers}-{args.process}.jsonl"
    rejected = 0
    with path.open("x") as stream:
        for shape, batch, bits in cases:
            size = math.prod(shape)
            target = 262144 if args.suite == "planner" else 1048576 if detailed else 8192
            count = min(4096, max(2, target // size))
            if args.suite in ("batch", "scheduling"):
                count = max(4, 2097152 // size)
            elif args.suite == "paired":
                count = max(3, 65536 // size)
            count *= args.scale
            latency = min(101, max(5, 4194304 // size)) if detailed else 0
            cold = 2 if args.suite == "focus" and args.evict else 0
            data = None
            case = dict(shape=shape, batch=batch, bits=bits, workers=args.workers,
                        process=args.process, count=count, latency=latency, cold=cold)
            rng.shuffle(names)
            results = {}
            for name in names:
                reason = skip(name, case, args.suite)
                if reason:
                    results[name] = dict(skip=reason)
                    continue
                # An isolated serial adapter can skip the entire parallel panel.
                if pressure is None:
                    words = args.evict * 131072 if args.suite == "focus" else 1
                    pressure = np.ones(words, dtype=np.uint64)
                if data is None:
                    data = inputs(shape, batch, bits, seed, analytic=args.suite == "smoke")
                try:
                    lib = libs["fftw" if name == "measure" else name, bits]
                    results[name] = measure(lib, name, case, data, pressure, count, latency, cold)
                    if results[name].get("rejected"):
                        if name in BLOOD or not args.record_rejections:
                            raise ValueError(results[name])
                        rejected += 1
                except Exception as exc:
                    raise RuntimeError((case, name)) from exc
            if args.suite == "memory":
                rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                case["peak_bytes"] = rss if sys.platform == "darwin" else 1024 * rss
            print(json.dumps(dict(**case, results=results), allow_nan=False), file=stream, flush=True)
    print(path.name, len(cases), "cases,", rejected, "peer accuracy rejections", flush=True)


def machine(args):
    if sys.platform == "darwin":
        cpu = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    else:
        cpu = next((s.split(":")[-1].strip() for s in Path("/proc/cpuinfo").read_text().splitlines()
                    if s.startswith("model name")), platform.machine())
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in args.build.glob("*.so")}
    return dict(cpu=cpu, os=platform.platform(), numpy=np.__version__, python=platform.python_version(),
                suite=args.suite, workers=args.workers, repeats=args.repeats, probes=hashes,
                isolated_backends=args.workers > 1 or args.suite == "memory",
                scale=args.scale,
                affinity=sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
                pressure_mib=args.evict if args.suite == "focus" else 0,
                holdout=hashlib.sha256(args.holdout.read_bytes()).hexdigest() if args.holdout else None)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("build", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--suite", choices=["smoke", "broad", "focus", "paired", "batch", "scheduling", "memory", "holdout", "planner"], default="smoke")
    cli.add_argument("--holdout", type=Path)
    cli.add_argument("--workers", type=int, choices=(1, 2, 3, 4), default=1)
    cli.add_argument("--record-rejections", action="store_true",
                     help="retain failed peer accuracy checks but exclude them from comparisons")
    cli.add_argument("--repeats", type=int, default=3)
    cli.add_argument("--scale", type=int, default=1, help="multiply the calls in every bulk interval")
    cli.add_argument("--evict", type=int, default=96, help="MiB swept before cold pairs in focus")
    cli.add_argument("--process", type=int, help=argparse.SUPPRESS)
    cli.add_argument("--single", help=argparse.SUPPRESS)
    args = cli.parse_args()
    if bool(args.holdout) != (args.suite == "holdout"):
        cli.error("use --holdout FILE only with --suite holdout")
    if args.workers > 1 and args.suite not in ("smoke", "focus", "planner", "batch", "scheduling"):
        cli.error("use smoke, focus, batch, scheduling or planner for parallel trials")
    if args.repeats < 1 or args.evict < 0 or args.scale < 1:
        cli.error("invalid repeat count, scale or eviction size")
    if args.process is not None:
        run(args)
        return
    meta = machine(args)
    if args.holdout and "baseline.so" not in meta["probes"]:
        cli.error("build with --baseline before opening a holdout")
    args.out.mkdir()
    (args.out / "machine.json").write_text(json.dumps(meta, indent=2) + "\n")
    env = dict(os.environ, BLOOD_THREADS=str(args.workers), OMP_NUM_THREADS=str(args.workers),
               MKL_NUM_THREADS=str(args.workers), MKL_DYNAMIC="FALSE", OPENBLAS_NUM_THREADS="1",
               VECLIB_MAXIMUM_THREADS="1")
    # Keep default vendor spin/sleep policies. In parallel panels give each
    # runtime exclusive use of the CPU set until its process exits.
    for key in ("KMP_BLOCKTIME", "OMP_WAIT_POLICY"):
        env.pop(key, None)
    backends = ["blood", "rust"] + sorted(k[:-5] for k in meta["probes"] if k.endswith("32.so"))
    backends += [name for name in ("baseline", "team") if name + ".so" in meta["probes"]]
    if args.suite == "planner":
        if "baseline.so" not in meta["probes"]:
            cli.error("build with --planner and --baseline for this panel")
        backends.extend(SEARCH)
    jobs = backends if args.workers > 1 else [None]
    if args.suite == "memory":
        jobs = [name + bits for name in backends for bits in ("32", "64")]
    for p in range(args.repeats):
        random.Random(913 + p).shuffle(jobs)
        for name in jobs:
            cmd = [sys.executable, *sys.argv, "--process", str(p)]
            subprocess.run(cmd + (["--single", name] if name else []), env=env, check=True)


if __name__ == "__main__":
    main()
