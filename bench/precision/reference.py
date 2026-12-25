"""Independent high-precision DFTs, exact conversion and boundary probes."""
import argparse
import ctypes as ct
from pathlib import Path
import subprocess

import ml_dtypes
from mpmath import mp
import numpy as np

from probe import ROOT, SLICE, execute, load, slices

FORMATS = dict(half=np.float16, bf=ml_dtypes.bfloat16,
               e4=ml_dtypes.float8_e4m3fn, e5=ml_dtypes.float8_e5m2)


def conversions(lib):
    rng = np.random.default_rng(4141)
    for name, dtype in FORMATS.items():
        raw = np.uint16 if name in ("half", "bf") else np.uint8
        with np.errstate(all="ignore"):
            values = np.arange(2**(8*raw().itemsize), dtype=raw).view(dtype).astype(np.float32)
            finite = np.unique(values[np.isfinite(values)])
            ties = ((finite[1:].astype(np.float64) + finite[:-1]) / 2).astype(np.float32)
            # Include the finite-to-overflow midpoint in both signs.
            top = float(finite[-1]) + (float(finite[-1]) - float(finite[-2])) / 2
            ties = np.concatenate([ties, np.array([-top, top], dtype=np.float32)])
            x = np.concatenate([values, ties, np.nextafter(ties, np.float32(np.inf)),
                                np.nextafter(ties, np.float32(-np.inf)),
                                rng.integers(0, 2**32, 100000, dtype=np.uint32).view(np.float32)])
            want = x.astype(dtype)
            limit = finite[-1]
            clipped = x.clip(-limit, limit).astype(dtype)
        y, z = np.empty_like(x), np.empty_like(x)
        fn = getattr(lib, "trial_cast_" + name)
        bits = np.empty((x.size, 2), dtype=raw)
        fn.argtypes = SLICE * 4
        assert fn(*slices(x, y, z, bits)) == 1
        for col, (a, encoded) in enumerate([(y, want), (z, clipped)]):
            b = encoded.astype(np.float32)
            same = ((a.view(np.uint32) == b.view(np.uint32)) & (bits[:, col] == encoded.view(raw)))
            same |= np.isnan(a) & np.isnan(b) & np.isnan(bits[:, col].copy().view(dtype))
            if not same.all():
                j = np.flatnonzero(~same)[0]
                raise ValueError((name, j, x[j], a[j], b[j]))
        print(name, len(x), "conversions per overflow policy")


def dft(x, inverse, fixed=False):
    n = len(x)
    roots = [mp.expjpi(mp.mpf(2 if inverse else -2)*k/n) for k in range(n)]
    scale = n if inverse or fixed else 1
    return [mp.fsum(v*roots[(j*k) % n] for j, v in enumerate(x))/scale for k in range(n)]


def error(got, want):
    residual = [abs(a-b) for a, b in zip(got, want, strict=True)]
    peak = max(residual)/max(map(abs, want))
    l2 = mp.sqrt(mp.fsum(x*x for x in residual)/mp.fsum(abs(x)**2 for x in want))
    return float(peak), float(l2)


def components(x):
    return [v for z in x for v in (z.real, z.imag)]


def pairs(values):
    return [mp.mpc(a, b) for a, b in zip(values[::2], values[1::2], strict=True)]


def encode(x, words):
    """Exact dyadics only. Assemble the interchange format with Python integers."""
    m = words*64 - 16
    out = []
    for a in x:
        if not a:
            v = 0
        else:
            f, e = mp.frexp(abs(a))
            assert -16381 <= e <= 16384
            bits = (2*f-1)*2**m
            assert bits == int(bits)
            v = (int(a < 0) << (m+15)) | ((e+16382) << m) | int(bits)
        out.extend((v >> (64*j)) & (2**64-1) for j in range(words))
    return np.array(out, dtype=np.uint64)


def decode(data, words):
    m = words*64 - 16
    for row in data.reshape(-1, words):
        v = sum(int(w) << (64*j) for j, w in enumerate(row))
        e = (v >> m) & 32767
        assert e < 32767
        f = (v & (2**m-1)) + (2**m if e else 0)
        yield mp.ldexp(mp.mpf(-f if v >> (m+15) else f), max(e, 1)-16383-m)


def wide_backend(folder):
    path = folder / "wide.so"
    subprocess.run(["clang", "-O3", "-fPIC", "-shared", ROOT / "wide/wide.c",
                    "-lmpfr", "-lgmp", "-o", path], check=True)
    fn = ct.CDLL(str(path)).blood_fft_wide
    fn.argtypes = SLICE + [ct.c_uint64, ct.c_uint32]
    return fn


def edges(fn):
    for words in [2, 3, 4, 8]:
        m = words*64 - 16
        high = 32767 << m
        # Least subnormal, ties to signed zero and to even, normal boundary,
        # max finite overflow, half-ulp tie at 1 and 1 + 1 ulp.
        for a, b, inv, expected in [
            (1, 1, False, 2), (1, 0, True, 0), (3, 0, True, 2),
            (2**m-1, 1, False, 2**m), (high-1, high-1, False, high),
            (16383 << m, (16382-m) << m, False, 16383 << m),
            ((16383 << m)+1, (16382-m) << m, False, (16383 << m)+2),
        ]:
            data = np.array([(v >> (64*j)) & (2**64-1) for v in (a, 0, b, 0)
                             for j in range(words)], np.uint64)
            assert fn(*slices(data), words, inv) == 0
            assert sum(int(w) << (64*j) for j, w in enumerate(data[:words])) == expected


def complex_case(lib, wide, name, x, inverse):
    n = len(x)
    flat = components(x)
    if name.startswith("mp"):
        words = int(name[2:])
        data = encode(flat, words)
        assert wide(*slices(data), words, inverse) == 0
        return pairs(list(decode(data, words)))
    if name == "dd":
        wire = [v for a in flat for v in (float(a), float(a-float(a)))]
        y, *_ = execute(lib, name, n, inverse, wire)
        return pairs([mp.mpf(float(hi))+float(lo) for hi, lo in zip(y[::2], y[1::2])])
    scale = 2**int(name[1:]) if name.startswith("q") else 1
    y, *_ = execute(lib, name, n, inverse, [float(a)*scale for a in flat])
    return pairs([float(a)/scale for a in y])


def check(lib, wide):
    rng = np.random.default_rng(7027)
    limits = dict(arithmetic=.005, q15=.002, q31=3e-8, dd=2e-30, half=2e-5, bf=2e-5, e4=2e-5, e5=2e-5)
    if wide:
        limits.update(mp2=5e-33, mp4=1e-70)
        edges(wide)
    for name, limit in limits.items():
        worst = []
        for inverse in (False, True):
            errors = []
            for n in ([1, 2, 7, 16, 37, 64, 127] if name in FORMATS else [2, 4, 8, 16, 32, 64]):
                # Dyadic input with independent directions. Keep both components
                # inside the unit disk for unclipped fixed-point comparisons.
                src = rng.integers(-64, 65, size=2*n)/128
                if name in FORMATS:
                    src = src.astype(FORMATS[name]).astype(float)
                    if inverse:
                        src = src[:2*(n//2+1)]
                        src[1] = 0
                        if n % 2 == 0:
                            src[-1] = 0
                        z = pairs(src.tolist())
                        x = z + [mp.conj(z[n-k]) for k in range(len(z), n)]
                        want = [v.real for v in dft(x, True)]
                    else:
                        src = src[:n]
                        want = dft(src.tolist(), False)[:n//2+1]
                    y, *_ = execute(lib, name, n, inverse, src)
                    got = y.tolist() if inverse else pairs(y.tolist())
                    packed, *_ = execute(lib, name+"_packed", n, inverse, src)
                    np.testing.assert_array_equal(packed, y.astype(FORMATS[name]).astype(float))
                else:
                    x = pairs(src.tolist())
                    if name in ("dd", "mp2", "mp4"):
                        x[0] += mp.ldexp(1, -90)
                        x[1] = -x[0] + mp.ldexp(1, -92)
                    got = complex_case(lib, wide, name, x, inverse)
                    want = dft(x, inverse, name.startswith("q"))
                errors.append(error(got, want))
            peak, l2 = map(max, zip(*errors))
            assert max(peak, l2) < limit, (name, inverse, peak, l2)
            worst.extend([peak, l2])
        print(name, "forward, inverse peak/L2", *("%.4g" % v for v in worst))


def prime(lib):
    n = 65537
    for name, dtype in FORMATS.items():
        for inv in (False, True):
            x = np.zeros(n+1 if inv else n)
            x[0] = 1
            x[2 if inv else 1] = -1
            y, *_ = execute(lib, name, n, inv, x)
            if inv:
                want = (1 - 2*np.cos(2*np.pi*np.arange(n)/n))/n
            else:
                y = y.view(np.complex128)
                want = 1 - np.exp(-2j*np.pi*np.arange(n//2+1)/n)
            assert np.max(np.abs(y-want))/np.max(np.abs(want)) < 2e-5
        # Accumulation of individually small increments at DC.
        step = {"e4": 2**-9, "e5": 2**-16}.get(name, 2**-24)
        x = np.full(n, step, dtype=dtype).astype(float)
        assert x[1] == step
        x[0] = 32768 if name == "e5" else 1
        y, *_ = execute(lib, name, n, False, x)
        assert abs(y[0]-x.sum()) < 2e-6
    print(n, "two impulses, independent inverse and DC passed")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with Python assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--wide", action="store_true")
    args = parser.parse_args()
    mp.prec = 384
    lib = load(args.folder)
    conversions(lib)
    check(lib, wide_backend(args.folder) if args.wide else None)
    prime(lib)
