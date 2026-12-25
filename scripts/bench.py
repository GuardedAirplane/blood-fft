"""Interleave native fft and RealFFT loops, excluding plans and allocations."""
import argparse
import ctypes as c
import json
import math
import os
from pathlib import Path
import random
import statistics
import subprocess
import sys
import tempfile

from consumer import ROOT, build, consumer

SIZES = [16, 64, 128, 256, 480, 512, 997, 1000, 1024, 1536, 1920, 2048, 4093, 4096,
         8192, 16384, 44100, 48000, 65536, 65537, 262144]


def rust(folder):
    target = Path(os.environ.get("CARGO_TARGET_DIR", folder / "target")).resolve()
    env = dict(os.environ, CARGO_TARGET_DIR=str(target), RUSTFLAGS="-C target-cpu=native")
    subprocess.run(["cargo", "build", "--manifest-path", ROOT / "bench/rust/Cargo.toml",
                    "--locked", "--release"], env=env, check=True)
    return target / "release" / ("libfft_probe.dylib" if sys.platform == "darwin" else "libfft_probe.so")


def blood(folder, source, precisions):
    consumer(folder, ROOT / "bench/pair.blood.in", source, precisions)
    lib = c.CDLL(str(build(folder)))
    lib.blood_thread_enter()
    return lib


def run(lib, bits, n, count):
    fn = getattr(lib, f"trial_{bits}")
    fn.argtypes = [c.c_uint32, c.c_uint32, c.POINTER(c.c_double), c.c_size_t]
    fn.restype = c.c_double
    result = c.c_double(float("nan"))
    ns = fn(n, count, c.byref(result), 1)
    if not ns > 0 or not math.isfinite(result.value):
        raise RuntimeError((bits, n, ns, result.value))
    return ns / count, result.value


def measure(args, tmp):
    libs = {"rust": c.CDLL(str(rust(tmp))), "fft": blood(tmp / "current", ROOT, [32, 64])}
    if args.baseline:
        libs["previous"] = blood(tmp / "baseline", args.baseline, [64])
    rng = random.Random(650011)
    records = []
    for bits in (32, 64):
        sizes = args.sizes.copy()
        rng.shuffle(sizes)
        for n in sizes:
            order = [k for k in libs if k != "previous" or (bits == 64 and n >= 2 and n & (n - 1) == 0)]
            rng.shuffle(order)
            count = min(4096, max(4, args.points // n))
            for i in range(-2, args.rounds):
                order = order[1:] + order[:1]
                timings = {name: run(libs[name], bits, n, count) for name in order}
                # Drift grows with the number of normalized pairs. Independent
                # per-bin accuracy is tested in reference.py before benchmarking.
                tolerance = 5e-6 if bits == 64 else 0.001 * count * math.sqrt(n)
                for name in timings:
                    if abs(timings["rust"][1] - timings[name][1]) > tolerance:
                        raise RuntimeError((bits, n, name, timings))
                if i >= 0:
                    records.append(dict(bits=bits, n=n, count=count, round=i, times=timings))
            rows = records[-args.rounds:]
            medians = {k: statistics.median(r["times"][k][0] for r in rows) for k in order}
            print(f'f{bits} {n:7}  fft {medians["fft"]:10.1f} ns  Rust {medians["rust"]:10.1f} ns'
                  f'  ratio {medians["fft"]/medians["rust"]:.3f}', flush=True)
    if args.json:
        args.json.write_text(json.dumps(records) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--baseline", type=Path, help="Existing f64-only package directory")
    cli.add_argument("--rounds", type=int, default=8)
    cli.add_argument("--points", type=int, default=1048576)
    cli.add_argument("--sizes", type=int, nargs="+", default=SIZES)
    cli.add_argument("--json", type=Path, help="Write all measurements and checksums")
    args = cli.parse_args()
    with tempfile.TemporaryDirectory(prefix="fft-") as folder:
        measure(args, Path(folder))
