"""One process per repeat. Compare preserved-input, warmed single directions."""
import argparse
import ctypes as ct
import json
import random
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from mpmath import mp

from probe import COMPLEX, SLICE, execute, load, slices
from reference import FORMATS, decode, encode, pairs, dft, error


def peer(folder, name, n, inv, count, values):
    fn = ct.CDLL(str(folder / (name + ".so"))).trial
    fn.argtypes = [ct.c_int]*3 + [ct.c_void_p]*2
    fn.restype = ct.c_uint64
    if name == "quad":
        src = encode(values, 2)
    elif name == "long":
        src = values.astype(np.longdouble)
    else:
        src = (values * 2**int(name[-2:])).astype(np.int16 if name.endswith("15") else np.int32)
    out = np.empty_like(src)
    snapshot = src.copy()
    elapsed = fn(n, inv, count, src.ctypes.data, out.ctypes.data)
    assert elapsed > 0 and np.array_equal(src, snapshot)
    if name == "quad":
        y = list(decode(out, 2))
    elif name == "long":
        y = [mp.mpf(np.format_float_scientific(v, precision=26, unique=False)) for v in out]
    else:
        y = (out.astype(float)/2**int(name[-2:])).tolist()
    return y, elapsed/count


def measure(folder, lib, name, n, inv, seed):
    # Same exact dyadics for all complex implementations.
    rng = np.random.default_rng([n, inv, seed])
    source = rng.integers(-64, 65, size=2*n)/128
    count = max(4, 131072 // n)
    plan = None
    direct = None
    mode = name.removeprefix("cmsis_")
    if name in ("quad", "long", "cmsis_q15", "cmsis_q31"):
        y, ns = peer(folder, name, n, inv, max(4, count//16) if name == "quad" else count, source)
        size = 4*n*(2 if mode == "q15" else 4 if mode == "q31" else 16)
    elif name.startswith("mp"):
        words = int(name[-1])
        fn = ct.CDLL(str(folder / "wide.so")).blood_fft_wide
        fn.argtypes = SLICE + [ct.c_uint64, ct.c_uint32]
        src = encode(source, words)
        dst = src.copy()
        count = max(2, 2048 // n)
        args = (*slices(dst), words, inv)
        assert fn(*args) == 0
        start = perf_counter_ns()
        for _ in range(count):
            dst[:] = src
            assert fn(*args) == 0
        ns = (perf_counter_ns()-start)/count
        y = list(decode(dst, words))
        size = 2*src.nbytes
    elif name in COMPLEX:
        if name == "dd":
            x = np.zeros(4*n)
            x[::2] = source
        else:
            x = source * (2**int(name[1:]) if name.startswith("q") else 1)
        out, ns, plan = execute(lib, name, n, inv, x, count)
        if name == "dd":
            y = [mp.mpf(float(hi))+float(lo) for hi, lo in zip(out[::2], out[1::2])]
        else:
            y = (out/(2**int(name[1:]) if name.startswith("q") else 1)).tolist()
        size = 4*n*dict(q15=2, q31=4, arithmetic=2, dd=16)[name]
    else:
        dtype = FORMATS[name.removesuffix("_packed")]
        x = source[:2*(n//2+1) if inv else n].astype(dtype).astype(float)
        if inv:
            x[1] = 0
            if not n % 2:
                x[-1] = 0
        out, ns, plan = execute(lib, name, n, inv, x, count)
        size = x.size*np.dtype(dtype).itemsize + out.size*(np.dtype(dtype).itemsize if name.endswith("_packed") else 4)
        got = out if inv else out.view(np.complex128)
        want = np.fft.irfft(x.view(np.complex128), n) if inv else np.fft.rfft(x)
    if name in COMPLEX or name.startswith(("cmsis", "mp")) or name in ("long", "quad"):
        fixed = mode.startswith("q") and mode != "quad"
        got = np.array(y, float).view(np.complex128)
        src = source.view(np.complex128)
        want = np.fft.ifft(src) if inv else np.fft.fft(src)/(n if fixed else 1)
        if n == 32:
            peak, l2 = error(pairs(y), dft(pairs(source.tolist()), inv, fixed))
            direct = [peak, l2]
            limit = dict(long=1e-17, quad=5e-33, dd=2e-30, mp2=5e-33, mp4=1e-70).get(mode, .01)
            assert max(peak, l2) < limit, (name, inv, peak, l2)
    err = float(np.linalg.norm(got-want)/np.linalg.norm(want))
    if name.endswith("_packed"):
        # Nearest-point error for the exact spectrum, plus twice the
        # allowed f32 error (project both the ideal and computed value).
        exact = want.view(np.float64)
        nearest = exact.astype(dtype).astype(float)
        limit = np.linalg.norm(nearest-exact)/np.linalg.norm(exact) + 4e-5
    else:
        limit = dict(q15=.09, q31=3e-6, arithmetic=.008).get(mode, 2e-5)
    assert 0 <= err < limit and ns > 0, (name, n, inv, err)
    return dict(name=name, n=n, inverse=inv, seed=seed, ns=ns, GBps=size/ns, plan_bytes=plan, l2=err, direct=direct)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with Python assertions enabled")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("seed", type=int)
    args = cli.parse_args()
    mp.prec = 384
    lib = load(args.folder)
    mixed = list(FORMATS) + [k + "_packed" for k in FORMATS]
    modes = mixed + list(COMPLEX)
    for key in ("wide", "long", "quad", "cmsis_q15", "cmsis_q31"):
        if (args.folder / (key+".so")).exists():
            modes.extend(["mp2", "mp4"] if key == "wide" else [key])
    jobs = [(k, n, inv) for k in modes for n in [32, 256, 1024, 4096, 65537]
            if n != 65537 or k in mixed for inv in (False, True)]
    random.Random(4113 + args.seed).shuffle(jobs)
    for job in jobs:
        print(json.dumps(measure(args.folder, lib, *job, args.seed), allow_nan=False), flush=True)
