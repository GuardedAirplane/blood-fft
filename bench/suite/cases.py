"""Development workloads and disjoint validation draws. No timing imports."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import secrets

# Public anchors cover the fast paths, difficult factors and common audio frames.
FOCUS = [32, 96, 256, 441, 480, 512, 960, 997, 1024, 1152, 1536, 1920, 2048,
         3528, 4093, 4096, 8192, 11025, 44100, 48000, 65536, 65537, 262144, 1048576]
GRIDS = [(17, 31), (256, 256), (512, 512), (16, 15, 32), (32, 64, 128)]
BATCHES = [(8, 480), (64, 1024), (16, 997)]
# Additional Blood entries exported by --planner builds.
SEARCH = ["measured", "exhaustive", "reuse", "direct", "power", "oldpower"]


# Keep all 38 historical tuning lengths out of both blind draws.
KNOWN = set(FOCUS) | {16, 64, 128, 1000, 16384, 175, 257, 448, 509, 1120, 1440, 2000,
                       3072, 4410, 8191, 22050, 88200, 131072, 524288}


def broad():
    rng = random.Random(713401)
    return sorted(set(range(1, 2049)) | set(rng.sample(range(2049, 32768), 256)) | KNOWN)


def wide_rows():
    """All lengths in the eight-lane diagnostic, independent of CPU profile."""
    for n in range(256, 65536, 64):
        rest = n
        for p in (2, 3, 5):
            while rest % p == 0:
                rest //= p
        if rest == 1:
            yield n


def folded_rows():
    """Smooth real rows with a half-spectrum opening under the default planner."""
    for n in range(12, 131072):
        if n >= 32 and n % 8 == 0:
            continue  # Complete packets have priority.
        if not any(n % r == 0 and n // r >= 4 for r in (7, 6, 5, 3)):
            continue
        rest = n
        for p in (2, 3, 5, 7):
            while rest % p == 0:
                rest //= p
        if rest == 1:
            yield n


def paired_rows():
    """Even rows that vary the number and kind of stages after a real opening."""
    for prime in (11, 13, 17, 19, 23, 29, 31):
        for odd in (1, 3, 5, 7, 9, 15, 21, 35, 49):
            for exponent in range(1, 14):
                columns = odd << exponent
                if 64 <= columns <= 8192:
                    yield prime * columns


def cycle_rows():
    """All folded cyclic candidates and longer complex column diagnostics."""
    for p in range(37, 8193, 2):
        if any(p % d == 0 for d in range(3, math.isqrt(p) + 1, 2)):
            continue
        rest = p - 1
        for d in (2, 3, 5, 7):
            while rest % d == 0:
                rest //= d
        if rest not in (1, 11, 13, 17, 19, 23, 29, 31):
            continue
        for columns in range(3, 8):
            yield columns * p
        if p > 1024:
            for groups in (4, 5, 7, 8):
                if rest == 1 or (16 + rest) * ((groups + 3) // 4) <= 12 * groups:
                    yield 2 * groups * p


def batch_rows():
    """Direct-write, prime, short-tile and worker-storage cases."""
    for n in (512, 997, 1024, 2048, 4096, 8192):
        for rows in (8, 16, 32, 64, 128):
            if rows * n <= 524288:
                yield rows, n


def throughput_batches():
    """Vary row length independently of the total number of samples."""
    for power in range(15, 21):
        for n in (256, 512, 1024, 2048, 4096):
            yield (1 << power) // n, n


def scheduling_batches():
    """Exercise batch scheduling below, at and above the two-worker threshold."""
    for total in (32768, 65536, 131072):
        for n in (64, 128, 192, 256, 1024, 4096, 6144, 8192):
            yield (total + n - 1) // n, n


def supplemental_shapes():
    """Smooth grid axes and large batches used in the development panels."""
    for n in range(12, 1025):
        rest = n
        for d in (2, 3, 5, 7):
            while rest % d == 0:
                rest //= d
        if rest == 1:
            yield n, 64
    for rows in (8, 16, 32, 64, 128):
        for length in (1024, 1440, 2048, 3072, 4096):
            if rows * length >= 65536:
                yield rows, length


# Explicit development cases in the draw range that are outside Broad.
# Keep the extra measurements out of validation without changing the panel.
PADDED_ROWS = {
    37137, 39867, 42599, 48061, 50791, 53521, 55706, 57671, 59802, 60949,
    63898, 64225, 72092, 74275, 76186, 79735, 80282, 85197, 86510, 91422,
    96119, 96340, 101583, 107043, 111412, 115345, 119604, 121897, 127796, 128451,
}
REFERENCE_ONLY = {
    2205, 2431, 3584, 4199, 71 * 960, 12288, 16381, 24578, 32768,
    *(math.prod(shape) for shape in (*GRIDS, *BATCHES, *batch_rows(), *throughput_batches(), *supplemental_shapes())),
    7 * 48 * 512, 384 * 512, 4 * 128 * 55, 256 * 480, 11 * 32 * 127, 9 * 27 * 320, 64 * 62, 64 * 64, 1024 * 126,
    *(math.prod(shape) for shape in scheduling_batches()),
    # Additional prime periods and batch sizes used for the Blood 0.0.25 upgrade.
    2113, 2880, 3072, 3329, 3840, 4001, 4289, 7297, 7681, 11489, 12289, 18433,
    24576, 49152, 57344, 69632, 98304,
    # Smooth batch checks one row below and above the scheduling crossover.
    *(n * (65535 // n + step) for n in (480, 960, 1440, 3072) for step in (0, 1)),
    *wide_rows(), *folded_rows(), *paired_rows(), *cycle_rows(), *PADDED_ROWS,
}


def reserve(path, prior):
    # Exclude *every* previously issued file, even if a candidate failed.
    excluded = set(broad()) | REFERENCE_ONLY
    for old in prior:
        excluded.update(json.loads(old.read_text())["sizes"])
    rng = secrets.SystemRandom()
    sizes = []
    for start, stop in ((2049, 4096), (4096, 16384), (16384, 65536), (65536, 131072)):
        pool = sorted(set(range(start, stop)) - excluded)
        sizes.extend(rng.sample(pool, 32))
    data = json.dumps(dict(seed=rng.getrandbits(63), sizes=sizes)) + "\n"
    with open(path, "x", opener=lambda p, flags: os.open(p, flags, 0o600)) as out:
        out.write(data)
    print(hashlib.sha256(data.encode()).hexdigest())


def workloads(suite, workers, holdout):
    if holdout:
        draw = json.loads(holdout.read_text())
        sizes = draw["sizes"]
        if (len(sizes) != 128 or len(set(sizes)) != 128 or set(sizes) & (set(broad()) | REFERENCE_ONLY)
                or not all(type(n) is int and 2049 <= n < 131072 for n in sizes)):
            raise ValueError("invalid or overlapping holdout")
    elif suite == "broad":
        sizes = broad()
    elif suite == "paired":
        sizes = paired_rows()
    elif suite == "batch":
        return [(shape, True, bits) for shape in throughput_batches() for bits in (32, 64)]
    elif suite == "scheduling":
        return [(shape, True, bits) for shape in scheduling_batches() for bits in (32, 64)]
    elif suite == "planner":
        sizes = ([33, 154, 441, 480, 511, 997, 1002, 1024, 1331, 1536, 1633, 4093, 44100] if workers == 1 else [])
        sizes += [65536, 131072, 262144, 524288, 1048576]
    elif suite == "focus":
        sizes = FOCUS if workers == 1 else [65536, 262144, 1048576]
    elif suite == "memory":
        sizes = [1048576]
    else:
        sizes = [1, 32, 480, 997, 1024] if workers == 1 else [65536]
    result = [((n,), False) for n in sizes]
    if suite in ("focus", "smoke", "planner"):
        result.extend((shape, True) for shape in BATCHES)
        result.extend((shape, False) for shape in (GRIDS if suite != "smoke" else GRIDS[::3]))
    return [(shape, batch, bits) for shape, batch in result for bits in (32, 64)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("new", type=Path)
    parser.add_argument("prior", type=Path, nargs="*")
    args = parser.parse_args()
    reserve(args.new, args.prior)
