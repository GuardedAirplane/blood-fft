"""Interleave warm pairs on the binary rows used in the CPU scheduling experiment."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "suite"))
for key in ("BLOOD_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"
from run import inputs, libraries, measure, np


def compare(folder, output):
    libs = {}
    for name in ("blood", "baseline", "rust", "pffft", "cmsis"):
        libs.update(libraries(folder, name, False))
    names = list(dict.fromkeys(name for name, _ in libs))
    cases = [(2**i, b) for i in range(7, 15) for b in (32, 64)]
    digests = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.glob("*.so")}
    with output.open("x") as log:
        for repeat in range(15):
            rng = random.Random(501583 + repeat)
            rng.shuffle(cases)
            for n, bits in cases:
                count = 4194304 // n
                data = inputs((n,), False, bits, 19411 + repeat)
                case = dict(shape=(n,), batch=False, bits=bits, workers=1)
                for name in rng.sample(names, len(names)):
                    if name == "cmsis" and n > 4096:
                        continue
                    wall = time.monotonic_ns()
                    cpu = time.thread_time_ns()
                    row = measure(libs[name, bits], name, case, data, np.ones(1, np.uint64),
                                  count, 0, 0)
                    cpu = time.thread_time_ns() - cpu
                    wall = time.monotonic_ns() - wall
                    if row.get("skip") or row.get("rejected"):
                        raise ValueError((name, case, row))
                    pair = row["ns"][5] / count
                    print(json.dumps(dict(repeat=repeat, n=n, bits=bits, name=name, pair_ns=pair,
                                          count=count, cpu_ns=cpu, wall_ns=wall, **row)), file=log)
    print(json.dumps(digests, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("build", type=Path, help="Native probe directory from bench/suite/build.py")
    cli.add_argument("output", type=Path, help="New JSON Lines file for per-repetition results")
    args = cli.parse_args()
    compare(args.build.resolve(), args.output)
