"""Build the optional shared library and run isolated C and NumPy consumers."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def compare(fft, folder):
    from blood_disk import fft2_file

    rng = np.random.default_rng(397)
    close = np.testing.assert_allclose
    for n in (1, 2, 7, 18, 37, 997):
        x = rng.normal(size=(3, n)) + 1j * rng.normal(size=(3, n))
        before = x.copy()
        close(fft.fft(x[:, ::-1]), np.fft.fft(x[:, ::-1]), atol=1e-11, rtol=2e-12)
        close(fft.fft(x, inverse=True), np.fft.ifft(x), atol=1e-12, rtol=2e-12)
        y = np.fft.rfft(x[0].real)
        close(fft.rfft(x[0].real), y, atol=1e-11, rtol=2e-12)
        close(fft.irfft(y, n), x[0].real, atol=1e-12, rtol=2e-12)
        np.testing.assert_array_equal(x, before)
    with ThreadPoolExecutor(max_workers=4) as pool:
        expected = fft.fft(x)
        for y in pool.map(fft.fft, [x] * 24):
            np.testing.assert_array_equal(y, expected)

    for n, m in ((1, 1), (17, 1), (1, 25), (35, 8), (47, 93), (513, 499)):
        a = rng.normal(size=n) + 1j * rng.normal(size=n)
        j, k = np.arange(n), np.arange(m)
        step = -0.7 / m
        spiral = -1 / max(n, m)**2
        z = (0.5 / n + k * spiral) + 2j * np.pi * (0.4 + k * step)
        want = np.exp(-np.outer(z, j)) @ a
        close(fft.czt(a, m, 0.4, step, log_start=0.5/n, log_step=spiral), want,
              atol=2e-10, rtol=2e-11)
        want = np.exp(-2j * np.pi * np.outer(0.4 + k * step, j)) @ a
        close(fft.zoom(a, m, 0.4, -0.3), want, atol=2e-10, rtol=2e-11)

    worst = {}
    for points, modes in ((8, 1), (11, 8), (257, 333), (513, 512)):
        p = rng.uniform(-0.5, 0.5, points)
        p[:6] = [-0.5, 0.5, 0, 0, -0.5 / (4*modes), 0.5 / (4*modes)]
        x = rng.normal(size=points) + 1j * rng.normal(size=points)
        c = rng.normal(size=modes) + 1j * rng.normal(size=modes)
        matrix = np.exp(-2j * np.pi * np.outer(np.arange(modes) - modes//2, p))
        direct1, direct2 = matrix @ x, matrix.conj().T @ c
        for tol in (1e-2, 1e-4, 1e-8, 1e-12):
            y = fft.type1(p, x, modes, tolerance=tol)
            z = fft.type2(p, c, tolerance=tol)
            err = max(abs(y - direct1).max()/abs(x).sum(), abs(z - direct2).max()/abs(c).sum())
            assert err <= tol, (points, modes, err, tol)
            worst[tol] = max(float(err), worst.get(tol, 0))
            close(np.vdot(y, c), np.vdot(x, z), rtol=1e-11, atol=2e-11)
    print("NUFFT worst absolute error / input 1-norm", worst)
    for bad in (lambda: fft.irfft([1j], 1), lambda: fft.zoom(x, 3, 0, np.nan),
                lambda: fft.zoom(x, 3, 10**400, 0), lambda: fft.type1(p, x, 2, tolerance=0),
                lambda: fft.type2([np.nan], c, tolerance=1e-6)):
        with np.testing.assert_raises(ValueError):
            bad()

    with np.testing.assert_raises(TypeError):
        fft.czt(x, 3, np.complex128(0.1 + 0.2j), 0.01)

    src, dst = folder / "input", folder / "output"
    for shape in ((1, 11), (13, 7), (8, 17), (37, 32)):
        data = rng.normal(size=shape) + 1j * rng.normal(size=shape)
        data.tofile(src)
        for backward in (False, True):
            want = np.fft.ifft2(data) if backward else np.fft.fft2(data)
            for cells in (max(shape)+1, 4*max(shape)+5):
                fft2_file(fft, src, dst, shape, buffer_bytes=cells*16, inverse=backward)
                close(np.fromfile(dst, np.complex128).reshape(shape), want, rtol=2e-12, atol=1e-11)
                dst.unlink()
    with np.testing.assert_raises(ValueError):
        fft2_file(fft, src, dst, shape, buffer_bytes=16)
    assert not dst.exists()
    with np.testing.assert_raises(FileExistsError):
        fft2_file(fft, src, src, shape, buffer_bytes=4096)
    np.testing.assert_array_equal(np.fromfile(src, np.complex128).reshape(shape), data)


def run(folder):
    lib = folder / ("libbfft.dylib" if sys.platform == "darwin" else "libbfft.so")
    subprocess.run(["blood", "build", "fft.bridge.abi", "--release", "--opt", "3", "--lto", "full",
                    "--emit", "cdylib", "--rt-prefix", "bfft_rt", "--emit-header", folder/"bfft.h",
                    "-o", lib], cwd=ROOT, check=True)
    for path in (ROOT / "bindings").glob("*.*"):
        if path.is_file():
            shutil.copy(path, folder)
    subprocess.run(["clang", "-std=c11", "-Wall", "-Wextra", "-Werror", "example.c", "-L.", "-lbfft",
                    f"-Wl,-rpath,{folder}", "-o", "consumer"], cwd=folder, check=True)
    subprocess.run([folder/"consumer"], cwd=folder, check=True)
    sys.path.insert(0, str(folder))
    from blood_fft import FFT

    fft = FFT(lib)
    assert fft.version == 0x000401
    compare(fft, folder)
    print("C, Python, specialized transforms and file FFTs passed")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="fft-abi-") as tmp:
        run(Path(tmp).resolve())
