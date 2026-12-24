"""Run both Blood revisions and Rust in all six orders for the close cases."""
import argparse
import ctypes
import itertools
import json
from pathlib import Path
import random
import tempfile

from bench import ROOT, blood, run, rust


def compare(previous, seed, large):
    rng = random.Random(seed)
    points = 4194304 if large else 8388608
    if large:
        cases = [(32, 8192), (32, 131072), (64, 131072), (32, 524288), (64, 524288)]
    else:
        cases = [(32, 448), (32, 3528), (64, 524288), (64, 3528), (32, 1152)]
    records = []
    with tempfile.TemporaryDirectory(prefix="paired-") as tmp:
        folder = Path(tmp)
        builds = [("before", previous), ("rfft", ROOT)]
        rng.shuffle(builds)
        libraries = {name: blood(folder / name, source, [32, 64]) for name, source in builds}
        libraries["rust"] = ctypes.CDLL(str(rust(folder)))
        rng.shuffle(cases)
        for bits, n in cases:
            count = min(4096, max(4, points // n))
            orders = list(itertools.permutations(libraries))
            rng.shuffle(orders)
            # Warm up twice, then measure each implementation order twice.
            for i in range(-2, 2 * len(orders)):
                order = orders[i % len(orders)]
                times = {key: run(libraries[key], bits, n, count) for key in order}
                tolerance = 5e-6 if bits == 64 else 0.001 * count * n**0.5
                for name in ("before", "rfft"):
                    if abs(times[name][1] - times["rust"][1]) > tolerance:
                        raise RuntimeError((bits, n, name, times))
                if i >= 0:
                    records.append(dict(bits=bits, n=n, count=count, round=i, times=times))
    return records


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("previous", type=Path, help="Source tree for the previous Blood package")
    cli.add_argument("out", type=Path, help="New JSON file for this process")
    cli.add_argument("seed", type=int)
    cli.add_argument("--large", action="store_true", help="Check large power-of-two transforms")
    args = cli.parse_args()
    if args.out.exists():
        cli.error(f"Refusing to replace {args.out}")
    result = compare(args.previous, args.seed, args.large)
    with args.out.open("x") as out:
        json.dump(result, out)
