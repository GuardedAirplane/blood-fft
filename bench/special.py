"""End-to-end checks and timings. Run from the checkout with PYTHONPATH=bindings."""
import argparse
from pathlib import Path
import resource
import sys
import tempfile
from time import perf_counter

import numpy as np

from blood_fft import FFT


def impulse(n, row, col, inverse=False):
    j = np.arange(n)
    sign = 1 if inverse else -1
    # Separable reference for a unit sample at (3, 5).
    a = np.exp(sign * 2j * np.pi * 3 * j[row] / n)
    b = np.exp(sign * 2j * np.pi * 5 * j[col] / n)
    return a[:, None] * b[None, :] / (n*n if inverse else 1)


def disk(fft, args):
    from blood_disk import fft2_file

    n = 4096
    if args.limit:
        if sys.platform != "linux":
            raise ValueError("the address space check requires Linux")
        limit = 192 << 20
        resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
        print("address space limit", limit, "matrix bytes", n*n*16)
    with tempfile.TemporaryDirectory() as tmp:
        src, dst = Path(tmp)/"x", Path(tmp)/"y"
        with src.open("wb") as f:
            f.truncate(n*n*16)
            f.seek((3*n + 5)*16)
            f.write(np.complex128(1).tobytes())
        # The input is sparse. Both the intermediate and output are written in full.
        for _ in range(args.repeats):
            start = perf_counter()
            fft2_file(fft, src, dst, (n, n), buffer_bytes=8 << 20)
            elapsed = perf_counter() - start
            with dst.open("rb") as f:
                for i in range(0, n, 16):
                    block = np.fromfile(f, np.complex128, count=n*16).reshape(16, n)
                    want = impulse(n, slice(i, i+16), slice(None))
                    assert np.max(abs(block - want)) < 1e-11
            dst.unlink()
            print("file", n, elapsed, "s", n*n/elapsed/1e6, "Mpoints/s",
                  "peak RSS (OS units)", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, flush=True)


def distributed(fft, args):
    from mpi4py import MPI
    from blood_mpi import fftn, slab

    comm = MPI.COMM_WORLD
    if not 1 <= comm.size <= 5:
        raise ValueError("use one to five ranks")
    for shape in ((7, 11), (8, 5, 3), (5, 4, 7, 3)):
        part = slab(shape[0], comm.size, comm.rank)
        rng = np.random.default_rng(17)
        full = rng.normal(size=shape) + 1j * rng.normal(size=shape)
        for backwards in (False, True):
            want = (np.fft.ifftn if backwards else np.fft.fftn)(full)[part]
            local = full[part]
            result = fftn(fft, comm, local, shape, inverse=backwards, tile=2)
            np.testing.assert_allclose(result, want, atol=1e-11, rtol=2e-12)
            again = fftn(fft, comm, local, shape, inverse=backwards, tile=1)
            np.testing.assert_array_equal(result, again)
        with np.testing.assert_raises(ValueError):
            fftn(fft, comm, local if comm.rank else local[:0], shape)
        if comm.size > 1:
            with np.testing.assert_raises(ValueError):
                fftn(fft, comm, local, shape, tile=2+comm.rank)
    n = 1024
    own = slab(n, comm.size, comm.rank)
    x = np.zeros((own.stop - own.start, n), np.complex128)
    if own.start <= 3 < own.stop:
        x[3-own.start, 5] = 1
    want = impulse(n, own, slice(None))
    for _ in range(args.repeats):
        comm.Barrier()
        start = MPI.Wtime()
        result = fftn(fft, comm, x, (n, n))
        elapsed = comm.allreduce(MPI.Wtime() - start, op=MPI.MAX)
        assert np.max(abs(result - want)) < 1e-11
        if not comm.rank:
            print("MPI", comm.size, n, elapsed, "s", n*n/elapsed/1e6, "Mpoints/s", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("library")
    cli.add_argument("mode", choices=["disk", "mpi"])
    cli.add_argument("--limit", action="store_true", help="cap Linux disk run at 192 MiB")
    cli.add_argument("--repeats", type=int, default=1)
    args = cli.parse_args()
    if args.repeats < 1 or args.limit and args.mode != "disk":
        cli.error("use positive repeats and --limit only for disk")
    (disk if args.mode == "disk" else distributed)(FFT(args.library), args)
