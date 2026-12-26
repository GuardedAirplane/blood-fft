"""Development workloads and disjoint validation draws. No timing imports."""
import argparse
import hashlib
import json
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


# Exclude the numerical references and family sweep without changing Broad.
REFERENCE_ONLY = {2205, 3584, 12288, 16381, 32768, *wide_rows(), *folded_rows()}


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
