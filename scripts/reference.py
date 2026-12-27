"""Compare the public API to NumPy in an isolated consumer, on native and optional WASM engines."""
from pathlib import Path
import argparse
import ctypes as c
import struct
import subprocess
import tempfile

import numpy as np

from direct import cases as transform_cases

from consumer import ROOT, build, consumer, wasm_pair


def cases():
    yield from transform_cases()
    rng = np.random.default_rng(234973)
    sizes = sorted(set(range(1, 130)) | {2**k for k in range(1, 19)} |
                   {133, 143, 169, 175, 187, 196, 224, 242, 255, 257, 270, 286, 343, 352, 360, 400, 441, 448,
                    480, 509, 514, 600, 968, 1144, 1331, 2431, 4199,
                    672, 686, 784, 997, 1000, 1120, 1152, 1440, 1536, 1568, 1920, 2000, 2205, 3072, 3528, 3584,
                    4093, 4410, 8191, 11025, 12288, 16381, 22050, 44100, 48000, 65537, 88200, 147456, 524288})
    shapes = [(n,) for n in sizes] + [
        (1, 1), (1, 5), (7, 1), (3, 5), (4, 6), (5, 8), (11, 13), (17, 22),
        (32, 64), (257, 7), (11, 7, 1), (2, 3, 5), (7, 5, 16), (8, 11, 13), (3, 1, 7, 4), (2, 3, 5, 11, 6),
        (7, 997), (49, 98), (35, 257), (3, 224), (17, 28, 480),
    ]
    for bits in [32, 64]:
        real, complex_dtype = (np.float32, np.complex64) if bits == 32 else (np.float64, np.complex128)
        for shape in shapes:
            x = rng.normal(size=shape).astype(real)
            delta = np.zeros_like(x)
            delta.flat[x.size // 3] = 1
            for vector in (x, delta):
                spec = np.fft.rfftn(vector.astype(np.float64))
                yield shape, bits, "forward", vector, spec
            z = (rng.normal(size=spec.shape) + 1j * rng.normal(size=spec.shape)).astype(complex_dtype)
            if len(shape) == 1:
                z.flat[0] = z.flat[0].real
                if shape[-1] % 2 == 0:
                    z.flat[-1] = z.flat[-1].real
            # These bins did not come from the FFT under test.
            expected = np.fft.irfftn(z.astype(np.complex128), s=shape, axes=tuple(range(len(shape))))
            yield shape, bits, "inverse", z, expected


def buffer(bits, expected):
    real, complex_dtype = (np.float32, np.complex64) if bits == 32 else (np.float64, np.complex128)
    dtype = complex_dtype if np.iscomplexobj(expected) else real
    return np.full(expected.shape, np.nan, dtype=dtype)


def compare(label, execute):
    worst = {32: 0.0, 64: 0.0}
    count = 0
    for shape, bits, direction, source, expected in cases():
        dest = buffer(bits, expected)
        before = source.copy()
        execute(shape, bits, direction, source, dest)
        assert np.array_equal(source, before), (label, shape, "input changed")
        err = float(np.max(np.abs(dest - expected)) / max(1e-300, np.max(np.abs(expected))))
        assert err < (2e-5 if bits == 32 else 2e-12), (label, shape, direction, bits, err)
        worst[bits] = max(worst[bits], err)
        count += 1
    print(f"{label}: {count} independent comparisons passed, peak-relative error {worst}", flush=True)


def native(path):
    lib = c.CDLL(str(path))
    lib.blood_thread_enter()

    def run(shape, bits, direction, source, dest):
        fn = getattr(lib, f"trial_{direction}{bits}")
        fn.argtypes = [c.c_void_p, c.c_size_t] * 3
        fn.restype = c.c_uint32
        dims = np.array(shape, dtype=np.uint64)
        width = bits // 8
        assert fn(dims.ctypes.data, dims.size, source.ctypes.data, source.nbytes // width,
                  dest.ctypes.data, dest.nbytes // width) == 1, (shape, bits, direction)

    compare("native", run)


def wasm(simd, scalar, engine):
    requests, results = simd.parent / "inputs", simd.parent / "outputs"
    with requests.open("wb") as stream:
        for shape, bits, direction, source, expected in cases():
            dest = buffer(bits, expected)
            stream.write(struct.pack("<5I", len(shape), bits, direction == "inverse", source.nbytes, dest.nbytes))
            stream.write(np.array(shape, dtype="<u8").tobytes())
            stream.write(source.tobytes())
    for mode in ("auto", "scalar"):
        selected = subprocess.check_output(
            [engine, ROOT / "scripts/reference.mjs", simd, scalar, requests, results, mode],
            text=True).strip()
        with results.open("rb") as stream:
            def run(shape, bits, direction, source, dest):
                assert stream.readinto(dest) == dest.nbytes

            compare(f"{engine} {selected}", run)
            assert stream.read(1) == b""
        if selected == "scalar":
            break


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wasm", nargs="+", metavar="ENGINE", help="Also verify with node and/or bun")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="fft-") as tmp:
        folder = Path(tmp)
        consumer(folder, ROOT / "scripts/probe.blood.in")
        native(build(folder))
        if args.wasm:
            simd, scalar = wasm_pair(folder)
            for engine in args.wasm:
                wasm(simd, scalar, engine)
