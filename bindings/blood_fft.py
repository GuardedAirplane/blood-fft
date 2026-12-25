"""Synchronous NumPy interface to the native Blood FFT ABI."""
import ctypes as ct
from operator import index
from pathlib import Path

import numpy as np


_ERRORS = {-1: "invalid shape or operation", -2: "wrong buffer length",
           -3: "DC and even Nyquist must be real", -4: "invalid or unstable spiral",
           -5: "positions must be finite turns in [-0.5, 0.5]",
           -6: "tolerance must be in [1e-12, 0.01]"}


def _length(n, maximum=1 << 30):
    n = index(n)
    if not 1 <= n <= maximum:
        raise ValueError(f"length must be in [1, {maximum}]")
    return n


def _real(value):
    if np.iscomplexobj(value):
        raise TypeError("expected a real scalar")
    try:
        return float(value)
    except OverflowError as exc:
        raise ValueError("scalar exceeds float64 range") from exc


def _vector(x, dtype=np.complex128):
    if dtype == np.float64 and np.iscomplexobj(x):
        raise TypeError("expected real data")
    a = np.require(x, dtype=dtype, requirements=["C", "A", "E"])
    if a.ndim != 1:
        raise ValueError("expected a vector")
    _length(a.size)
    return a


def _wire(a):
    return a.ctypes.data, a.nbytes // 8


class FFT:
    """Load one explicitly chosen shared library. All results are newly owned."""

    def __init__(self, library):
        self._lib = lib = ct.CDLL(str(Path(library).resolve(strict=True)))

        def bind(name, result=ct.c_int32, args=()):
            try:
                fn = getattr(lib, "bfft_" + name)
            except AttributeError as exc:
                raise RuntimeError(f"missing Blood FFT entry point bfft_{name}") from exc
            fn.argtypes, fn.restype = args, result
            return fn

        bind("rt_thread_enter")
        bind("rt_thread_leave", None)
        bind("rt_last_trap_code")
        if self._call(bind("abi", ct.c_uint32)) != 1:
            raise RuntimeError("expected Blood FFT ABI 1")
        self.version = self._call(bind("version", ct.c_uint32))
        pair = [ct.c_void_p, ct.c_size_t]
        bind("rows", args=[ct.c_uint64, ct.c_uint32] + pair)
        bind("rfft", args=pair * 2)
        bind("irfft", args=pair * 2)
        bind("czt", args=[ct.c_double] * 4 + pair * 2)
        bind("nufft", args=[ct.c_uint32, ct.c_double] + pair * 3)

    def _call(self, function, *args):
        lib = self._lib
        if lib.bfft_rt_thread_enter():
            raise RuntimeError("Blood thread registration failed")
        try:
            status = function(*args)
            if not status:
                raise RuntimeError(f"Blood trap {lib.bfft_rt_last_trap_code()}")
            if status < 0:
                raise ValueError(_ERRORS.get(status, f"Blood FFT error {status}"))
            return status
        finally:
            lib.bfft_rt_thread_leave()

    def _rows(self, a, inverse):
        if a.dtype != np.complex128 or not (a.flags.c_contiguous and a.flags.aligned and a.flags.writeable):
            raise ValueError("expected aligned, writable, contiguous complex128 rows")
        self._call(self._lib.bfft_rows, _length(a.shape[-1]), int(bool(inverse)), *_wire(a))

    def fft(self, x, *, inverse=False):
        """Transform the last axis independently. Inverse divides by its length."""
        a = np.array(x, dtype=np.complex128, order="C", copy=True)
        if not a.ndim or not a.size:
            raise ValueError("expected nonempty rows")
        self._rows(a, inverse)
        return a

    def rfft(self, x):
        x = _vector(x, np.float64)
        out = np.empty(x.size // 2 + 1, np.complex128)
        self._call(self._lib.bfft_rfft, *_wire(x), *_wire(out))
        return out

    def irfft(self, spectrum, n):
        x = _vector(spectrum)
        n = _length(n)
        if x.size != n // 2 + 1:
            raise ValueError("wrong half-spectrum length")
        out = np.empty(n, np.float64)
        self._call(self._lib.bfft_irfft, *_wire(x), *_wire(out))
        return out

    def czt(self, x, m, start, step, *, log_start=0.0, log_step=0.0):
        """Chirp Z-transform with frequencies in turns and natural log radii."""
        x = _vector(x)
        out = np.empty(_length(m, 1 << 26), np.complex128)
        self._call(self._lib.bfft_czt, _real(start), _real(step), _real(log_start), _real(log_step),
                   *_wire(x), *_wire(out))
        return out

    def zoom(self, x, m, start, stop):
        """Evaluate m equally spaced frequencies from start up to but excluding stop."""
        m = _length(m, 1 << 26)
        start, stop = _real(start), _real(stop)
        if not -1 <= stop <= 1:
            raise ValueError("invalid stop frequency")
        return self.czt(x, m, start, (stop - start) / m if m > 1 else 0.0)

    def type1(self, positions, samples, modes, *, tolerance):
        """Nonuniform points to centered modes, negative sign."""
        p, x = _vector(positions, np.float64), _vector(samples)
        out = np.empty(_length(modes, 1 << 28), np.complex128)
        self._call(self._lib.bfft_nufft, 1, _real(tolerance), *_wire(p), *_wire(x), *_wire(out))
        return out

    def type2(self, positions, coefficients, *, tolerance):
        """Adjoint sum, centered modes to nonuniform points, positive sign."""
        p, x = _vector(positions, np.float64), _vector(coefficients)
        out = np.empty(p.size, np.complex128)
        self._call(self._lib.bfft_nufft, 2, _real(tolerance), *_wire(p), *_wire(x), *_wire(out))
        return out
