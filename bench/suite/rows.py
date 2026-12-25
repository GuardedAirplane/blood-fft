"""Check all row conventions and measure warm directional costs on development lengths."""
import argparse
import ctypes as c
from itertools import product
import json
import os
from pathlib import Path
import platform
import random
import subprocess

import numpy as np

from build import HERE, COMMON
from consumer import workspace, build
from direct import KINDS, NORMS, cases
from run import aligned, error


def compile_rows(out, fftw, pocket):
    out.mkdir()
    profile = {"arm64": ".Neon", "aarch64": ".Neon", "x86_64": ".Avx2"}.get(platform.machine(), ".Portable")
    module = workspace(out, HERE.parents[1])
    code = 'namespace probe\n\npub fn root() -> u64 { 1 }\n'
    for bits in (32, 64):
        ns = module + (".single" if bits == 32 else "")
        code += ((HERE / "rows.blood.in").read_text().replace("MODULE", ns).replace("PROFILE", profile)
                 .replace("BITS", str(bits)).replace("REAL", f"f{bits}"))
        link = "-lfftw3f" if bits == 32 else "-lfftw3"
        for peer, flags in (("fftw", ["-DUSE_FFTW", f"-I{fftw}/include", f"-L{fftw}/lib",
                                      f"-Wl,-rpath,{fftw}/lib", link]),
                            ("pocket", [f"-I{pocket}", "-DPOCKETFFT_CACHE_SIZE=8"])):
            subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-shared", *COMMON,
                            f"-DBITS={bits}", HERE / "rows.cpp", *flags, "-o", out / f"{peer}{bits}.so"], check=True)
    (out / "probe/main.blood").write_text(code)
    build(out).rename(out / "blood.so")


def load(out):
    lib = c.CDLL(str(out / "blood.so"))
    lib.blood_thread_enter()
    funcs = {}
    for bits in (32, 64):
        funcs["blood", bits] = getattr(lib, f"trial_rows{bits}")
        for peer in ("fftw", "pocket"):
            funcs[peer, bits] = c.CDLL(str(out / f"{peer}{bits}.so")).trial
    for fn in funcs.values():
        fn.argtypes = [c.c_uint32] * 5 + [c.c_void_p, c.c_size_t] * 2
        fn.restype = c.c_uint64
    return funcs


def trial(fn, bits, kid, n, mode, inverse, count, source, expected):
    width = bits // 8
    x = aligned(source.shape, source.dtype)
    x[:] = source
    dtype = (np.complex64 if bits == 32 else np.complex128) if np.iscomplexobj(expected) else source.real.dtype
    y = aligned(expected.shape, dtype)
    time = fn(kid, n, mode, int(inverse), count, x.ctypes.data, x.nbytes // width, y.ctypes.data, y.nbytes // width)
    if not time or not np.array_equal(x, source):
        raise ValueError("execution failed or input changed")
    metrics = error(y, expected)
    if max(metrics["peak"], metrics["l2"]) >= (2e-5 if bits == 32 else 2e-12):
        raise ValueError(metrics)
    return time / count, metrics


def verify(folder):
    funcs = load(folder)
    rng = random.Random(893)
    worst = {32: 0., 64: 0.}
    checks = 0
    for cfg, bits, direction, x, expected in cases():
        _, kid, mode, inplace, rank, n, *_ = cfg
        if rank != 1 or inplace:
            continue
        order = ["blood", "pocket", "fftw"]
        rng.shuffle(order)
        for lib in order:
            try:
                _, err = trial(funcs[lib, bits], bits, kid, n, mode, direction == "inverse", 64, x, expected)
            except ValueError as exc:
                raise ValueError(lib, bits, KINDS[kid], n, NORMS[mode], direction) from exc
            worst[bits] = max(worst[bits], err["peak"], err["l2"])
            checks += 1
    print(checks, "row checks including both native peers, worst peak or L2", worst)


def sample(n, bits, kind, inverse, seed):
    from scipy import fft

    rng = np.random.default_rng([n, bits, KINDS.index(kind), inverse, seed])
    if kind == "complex" or (kind == "real" and inverse):
        m = n if kind == "complex" else n // 2 + 1
        x = (rng.normal(size=m) + 1j * rng.normal(size=m)).astype(np.complex64 if bits == 32 else np.complex128)
        if kind == "real":
            x[0] = x[0].real
            if n % 2 == 0:
                x[-1] = x[-1].real
        w = x.astype(np.complex128)
    else:
        x = rng.normal(size=n).astype(np.float32 if bits == 32 else np.float64)
        w = x.astype(np.float64)
    if kind == "complex":
        y = (fft.ifft if inverse else fft.fft)(w)
    elif kind == "real":
        y = fft.irfft(w, n) if inverse else fft.rfft(w)
    elif kind == "hartley":
        z = fft.fft(w)
        y = (z.real - z.imag) / (n if inverse else 1)
    else:
        fn = getattr(fft, ("i" if inverse else "") + kind[:3])
        y = fn(w, type=int(kind[-1]))
    return x, y


def timings(folder, seed, jobs):
    funcs = load(folder)
    rng = random.Random(seed + 1848)
    rng.shuffle(jobs)
    for n, bits, kind in jobs:
        loops = max(2, min(2048, 65536 // n))
        libs = ["blood", "fftw", "pocket"]
        rng.shuffle(libs)
        source = [sample(n, bits, kind, inv, seed) for inv in (False, True)]
        ns = {}
        for lib in libs:
            ns[lib] = sum(trial(funcs[lib, bits], bits, KINDS.index(kind), n, 0, inv, loops, x, y)[0]
                          for inv, (x, y) in enumerate(source))
        yield dict(n=n, bits=bits, kind=kind, seed=seed, ns=ns)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("--fftw", type=Path)
    cli.add_argument("--pocket", type=Path)
    cli.add_argument("--times", type=int, metavar="SEED", help="emit warm development timings (needs SciPy)")
    args = cli.parse_args()
    if bool(args.fftw) != bool(args.pocket):
        cli.error("build with both --fftw and --pocket, or supply only a prebuilt directory")
    if args.fftw and args.pocket:
        compile_rows(args.out.resolve(), args.fftw.resolve(), args.pocket.resolve())
    if args.times is None:
        verify(args.out.resolve())
    else:
        jobs = list(product([32, 480, 997, 1024, 4093, 16384, 44100], (32, 64), KINDS))
        for result in timings(args.out.resolve(), args.times, jobs):
            print(json.dumps(result, allow_nan=False))
