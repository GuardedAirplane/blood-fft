"""Time complete DC-filter windows with StreamPlan and two process_rows baselines."""
import argparse
import csv
import ctypes as c
import os
from pathlib import Path

import numpy as np

from build import HERE, ROOT, build, workspace
from run import aligned


def compile_streams(folder):
    folder.mkdir()
    module = workspace(folder, ROOT, parallel=True)
    template = (HERE / "streams.blood.in").read_text()
    code = "namespace probe\n\npub fn root() -> u64 { 1 }\n"
    for bits in (32, 64):
        suffix = ".single" if bits == 32 else ""
        code += (template.replace("MODULE", module + suffix).replace("ADAPTER", "fft.parallel" + suffix)
                 .replace("REAL", f"f{bits}").replace("BITS", str(bits)))
    (folder / "probe/main.blood").write_text(code)
    return build(folder)


def trial(fn, bits, n, streams, frames, workers):
    # Bound buffer sizes with six blocks. In each, warm up on all six orders,
    # then measure 18 fresh windows. Validate even warmups before reusing I/O.
    case = f"f{bits} {streams} streams x {frames} frames x {n}"
    rng = np.random.default_rng([48, bits, n, streams, frames])
    source = np.empty((24, streams, frames, n), dtype=f"float{bits}")
    x = aligned((len(source), 3, streams, frames, n), source.dtype)
    y = aligned(x.shape, x.dtype)
    times = np.zeros((6, len(source), 3), dtype="uint64")

    # StreamPlan and flat process_rows take [stream, frame, sample]. Repeated
    # calls take [frame, stream, sample]. Pack before timing and undo the
    # permutation on return. Neither path pays for a layout conversion.
    def views(a):
        return a[:, 0], a[:, 1], a[:, 2].reshape(len(a), frames, streams, n).swapaxes(1, 2)

    inputs = views(x)
    stream, flat, by_frame = views(y)
    for elapsed in times:
        rng.standard_normal(dtype=source.dtype, out=source)
        y.fill(np.nan)
        for data in inputs:
            data[:] = source
        ok = fn(n, streams, frames, workers, x.ctypes.data, x.size, y.ctypes.data, y.size,
                elapsed.ctypes.data, elapsed.size)
        if not ok or not elapsed.all() or any(not np.array_equal(data, source) for data in inputs):
            raise ValueError(f"execution failed or input changed for {case}")
        if not np.array_equal(stream, flat) or not np.array_equal(stream, by_frame):
            raise ValueError(f"outputs disagree for {case}")
        for samples, actual in zip(source, stream):
            expected = samples - 0.25 * samples.mean(axis=-1, dtype=np.float64, keepdims=True)
            error = np.max(np.abs(actual - expected)) / np.max(np.abs(expected))
            if not error < (2e-5 if bits == 32 else 2e-12):
                raise ValueError(f"DC gain failed for {case}")
    return times[:, 6:].reshape(-1, 3)


def measure(lib, workers, out):
    lib.blood_thread_enter()
    out.writerow(("bits", "length", "streams", "frames", "workers", "windows",
                  "stream_median_us", "flat_median_us", "by_frame_median_us",
                  "stream_p95_us", "flat_p95_us", "by_frame_p95_us", "flat_over_stream", "by_frame_over_stream"))
    for bits in (32, 64):
        fn = getattr(lib, f"trial_streams_{bits}")
        fn.argtypes = [c.c_uint64] * 4 + [c.c_void_p, c.c_size_t] * 3
        fn.restype = c.c_uint64
        for n, streams in ((128, 8), (480, 5), (480, 8), (1024, 8)):
            for frames in (1, 4, 16):
                ns = trial(fn, bits, n, streams, frames, workers)
                # All times are per window. Use nearest-rank p95 and paired ratios.
                median = np.median(ns, axis=0) / 1000
                p95 = np.percentile(ns, 95, axis=0, method="inverted_cdf") / 1000
                ratios = np.median(ns[:, 1:] / ns[:, :1], axis=0)
                out.writerow((bits, n, streams, frames, workers, len(ns), *median, *p95, *ratios))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path, help="new directory for the probe and timings")
    cli.add_argument("--workers", type=int, choices=(1, 2, 3, 4), default=4)
    args = cli.parse_args()
    os.environ["BLOOD_THREADS"] = str(args.workers)
    binary = compile_streams(args.folder.resolve())
    with (args.folder / "streams.csv").open("w", newline="") as results:
        measure(c.CDLL(str(binary)), args.workers, csv.writer(results))
