"""Compare two Blood APIs for a row-local filter, outside the FFT pair suites."""
import argparse
import csv
import ctypes as c
import os
from pathlib import Path
from statistics import median

import numpy as np

from build import HERE, ROOT, build, workspace


def compile_filter(folder):
    folder.mkdir()
    module = workspace(folder, ROOT, parallel=True)
    template = (HERE / "filter.blood.in").read_text()
    code = "namespace probe\n\npub fn root() -> u64 { 1 }\n"
    for bits in (32, 64):
        suffix = ".single" if bits == 32 else ""
        code += (template.replace("MODULE", module + suffix).replace("ADAPTER", "fft.parallel" + suffix)
                 .replace("REAL", f"f{bits}").replace("BITS", str(bits)))
    (folder / "probe/main.blood").write_text(code)
    return build(folder)


def measure(lib, workers, out):
    lib.blood_thread_enter()
    rng = np.random.default_rng(48)
    out.writerow(("bits", "length", "rows", "separate_us", "fused_us", "separate_over_fused"))
    for bits in (32, 64):
        fn = getattr(lib, f"trial_filter_{bits}")
        fn.argtypes = [c.c_uint64] * 4 + [c.c_void_p, c.c_size_t] * 3
        fn.restype = c.c_uint64
        for n in (128, 256, 480, 512, 997, 1024, 2048, 4096, 8192):
            for rows in (5, max(8, 65536 // n), max(16, 262144 // n)):
                x = rng.normal(size=(rows, n)).astype(f"float{bits}")
                before = x.copy()
                y = np.empty_like(x)
                times = np.zeros(20, dtype="uint64")
                count = min(150, max(12, 2097152 // x.size))
                ok = fn(n, rows, count, workers, x.ctypes.data, x.size, y.ctypes.data, y.size,
                        times.ctypes.data, times.size)
                # The probe checks exact agreement. Independently verify the time-domain effect.
                expected = before - 0.25 * before.mean(axis=1, dtype=np.float64, keepdims=True)
                error = np.max(np.abs(y - expected)) / np.max(np.abs(expected))
                if not ok or not np.array_equal(x, before) or not error < (2e-5 if bits == 32 else 2e-12):
                    raise ValueError(f"filter validation failed for f{bits} {rows} x {n}")
                separate = times[2::2] / count / 1000
                fused = times[3::2] / count / 1000
                out.writerow((bits, n, rows, median(separate), median(fused), median(separate / fused)))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path, help="new directory for the probe and timings")
    cli.add_argument("--workers", type=int, choices=(1, 2, 3, 4), default=4)
    args = cli.parse_args()
    os.environ["BLOOD_THREADS"] = str(args.workers)
    binary = compile_filter(args.folder.resolve())
    with (args.folder / "filter.csv").open("w", newline="") as results:
        measure(c.CDLL(str(binary)), args.workers, csv.writer(results))
