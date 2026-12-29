# C, Python, MPI and disk transforms

The native interface is an optional, synchronous f64 subset. Only Blood clients building the bridge need its FFI grants. The core and [specialist plans](special.md) have no C, Python, MPI or filesystem dependencies.

## Build and use the C library

From the repository root with Blood 0.0.26 and Clang, choose a directory that will hold both the library and its generated C header.

```sh
out=$(mktemp -d)
ext=so
if [ "$(uname)" = Darwin ]; then ext=dylib; fi
blood build fft.bridge.abi --release --opt 3 --lto full --emit cdylib \
  --rt-prefix bfft_rt --emit-header "$out/bfft.h" -o "$out/libbfft.$ext"
clang -std=c11 -I"$out" bindings/example.c -L"$out" -lbfft -Wl,-rpath,"$out" -o "$out/example"
"$out/example"
```

The C and Python real row transforms use the portable scheduling profile. Native Blood applications can also use [automatic scheduling](portability.md#automatic-scheduling).

Use the matching header with the library. [The example](../bindings/example.c) demonstrates a real round trip. On each calling thread, check that `bfft_rt_thread_enter()` returns 0 and call `bfft_rt_thread_leave()` after the last use. Check `bfft_abi() == 1` before calling any transforms. `bfft_version()` packs major, minor and patch into three bytes, high to low (0x000403). An incompatible calling convention or layout requires a new ABI number. Tested on x86-64 Linux and arm64 macOS. Use `BLOOD_CPU=generic` when building for [older x86 processors](portability.md).

All lengths next to pointers count **doubles**. Use aligned, native-endian, contiguous buffers. Each complex value is a real double followed by an imaginary double. Lengths must describe the actual storage. The caller owns all buffers, keeps them alive and grants exclusive access to writable memory for the call. Inputs other than the in-place rows must be immutable and disjoint from output. Nothing is retained. Independent calls may run concurrently. Each constructs and drops its own plan, sharing it across rows in a batch. Use Blood plans directly for repeated execution without setup.

| Export | Operation |
|---|---|
| `bfft_rows` | In-place batch, n **complex** values per row. Direction 0 forward, 1 normalized inverse. Data length a positive multiple of 2n |
| `bfft_rfft`, `bfft_irfft` | One real row of n doubles and 2(floor(n/2)+1) spectral doubles. Inverse divides by n. DC and even Nyquist must be real |
| `bfft_czt` | One complex row to m complex bins, sizes inferred from buffers. Use log radii zero for a Zoom FFT |
| `bfft_nufft` | Kind 1 or 2, positions in turns, explicit tolerance. One complex value per point on the nonuniform side. The other buffer determines the mode count |

Transform return values are 1 on success, −1 for shape or operation, −2 for length, −3 for a nonreal endpoint, −4 for a contour, −5 for a coordinate and −6 for tolerance. Zero indicates a runtime trap. Query `bfft_rt_last_trap_code()` immediately on that thread. Discard output on any failure. Invalid foreign pointers or inadequate allocation cannot be made safe by length checks. Provision memory for plans and scratch in addition to data. Ordinary rows support 1…2³⁰ values, subject to memory. See [specialist limits and signs](special.md).

## Python

Use NumPy and put [the bindings directory](../bindings) on the module search path. Pass a trusted library path. The adapter registers each call on its own calling thread. It accepts array-like input, converts to native contiguous float64 or complex128 as needed and returns new arrays. Keep input unchanged until the call returns. Validation and transform errors raise `ValueError` or `TypeError`, runtime or ABI failures raise `RuntimeError`. Library loading and I/O can raise `OSError`.

```sh
export PYTHONPATH="$PWD/bindings"
python3 - "$out/libbfft.$ext" <<'PY'
import sys
from blood_fft import FFT
fft = FFT(sys.argv[1])
print(fft.irfft(fft.rfft([0, 1, 0, 0]), 4))
print(fft.fft([[1, 2], [3, 4]], inverse=True))
print(fft.zoom([0, 1, 0], 4, 0, 0.5))
print(fft.type1([0, 0.25], [1, 1], 4, tolerance=1e-9))
PY
```

`fft.fft` transforms the last axis. The real and specialist functions accept vectors. Use `fft.czt(x, m, start, step, log_start=..., log_step=...)` for spirals and `fft.type2(positions, coefficients, tolerance=...)` for the adjoint.

## MPI slabs

Install mpi4py and a matching MPI runtime only for this adapter. Run a script like this under `mpirun -n 3 python3 example.py /path/to/libbfft.so`. Each rank needs the same library build for reproducibility on the same hardware.

```python
import sys
from mpi4py import MPI
import numpy as np
from blood_fft import FFT
from blood_mpi import fftn, slab

comm = MPI.COMM_WORLD
shape = (17, 11, 8)
part = slab(shape[0], comm.size, comm.rank)
x = np.ones((part.stop - part.start, *shape[1:]), np.complex128)
y = fftn(FFT(sys.argv[1]), comm, x, shape, tile=32)
```

Call collectively in the same order on a trusted intracommunicator, from an MPI-permitted thread. Supply the same global shape (2–64 dimensions), direction and tile edge (1…32767) on every rank. The first ranks take one extra row when division is uneven. Every dimension must fit a Blood row. The number of ranks must fit both the first axis R and the product C of the other axes. Local slabs must fit memory and NumPy index limits.

Blood transforms the trailing axes locally. A tiled exchange transposes the R × C view to distribute complete first-axis lines. A second exchange restores the original slab layout. `inverse=True` normalizes by the global volume. Each rank holds its input, one working slab, a transposed slab, and two tiles of at most 16 × tile² bytes each, plus row plans and MPI overhead. Higher dimensions temporarily copy one local slab to reorder an axis. No root gathers all samples. Each exchange sends at most one local slab per rank, one peer and one tile at a time. Small control collectives share configuration and errors. The MPI adapter reports local validation, preparation and row transform failures collectively as `ValueError` on every rank before the next exchange. Rank loss or an MPI failure during transfer needs MPI-level recovery.

## Out-of-core matrices

```python
from blood_disk import fft2_file
fft2_file(fft, "signal.c128", "spectrum.c128", (4096, 4096), buffer_bytes=8 << 20)
```

Use a seekable raw native complex128 matrix in row-major order and a new destination on a filesystem supporting hard links. The result has the same layout. Set `inverse=True` for a normalized inverse. Both axes must fit individual plans and the file must fit signed 64-bit offsets. The input must have the exact expected length and remain stable.

Two passes transform batches of complete rows and write transposed segments. `buffer_bytes` bounds the combined row block and contiguous write buffer. Allow at least 16 × (longest axis + 1) bytes. For efficient writes, aim for at least 256 rows per block in both passes (4 KiB per full column segment). A budget of 256 × (longest axis + 1) × 16 bytes allows that for square matrices with at least 256 rows. Near the minimum, each write can be as small as 16 bytes. Budget separately for a Blood plan and line of O(longest axis), the Python process and the OS file cache. No whole-file mapping is used. Reserve space beside the destination for **two** full matrices during execution. The adapter syncs the finished file and links it into place without overwriting existing paths. It removes temporary files on normal return or exception. There is no crash-recovery or directory durability guarantee.

See [validation, timings and limitations](advanced-results.md).

## Blood dependency check

To check the bridge as a Git dependency, first add [the core](../README.md#quick-start) and [special](special.md). Blood requires explicit grants for every exported callback. Blood code can read the ABI constants but must call ordinary plan methods for transforms. The exported functions are native library entry points.

```sh
blood pkg add https://github.com/GuardedAirplane/blood-fft.git --tag v0.4.3 --path bridge --name fft.bridge --allow-ffi --allow-callback bfft_abi --allow-callback bfft_czt --allow-callback bfft_irfft --allow-callback bfft_nufft --allow-callback bfft_rfft --allow-callback bfft_rows --allow-callback bfft_version
```

```blood
test "bridge version" {
    assert fft.bridge.ABI == 1 && fft.bridge.VERSION == 0x000403
    let p = fft.special.Czt.zoom(1, 1, 0.0, 1.0)?
    assert p.len() == 1
}
```
