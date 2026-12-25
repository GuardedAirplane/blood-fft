"""Interleave fresh processes. Print medians and min/max of process medians."""
import argparse
from pathlib import Path
import random
import statistics
import subprocess

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("executables", type=Path, nargs="+")
parser.add_argument("--device", type=int, default=0, help="Check that each API uses the same device ordinal")
args = parser.parse_args()
shapes = [(256, 1), (256, 1024), (1024, 256), (4096, 64)]
columns = "open upload enqueue wait resident download total device".split()
jobs = [(exe.resolve(), n, rows) for exe in args.executables for n, rows in shapes]
runs = {job: [] for job in jobs}
rng = random.Random(752)
for _ in range(5):
    rng.shuffle(jobs)
    for exe, n, rows in jobs:
        result = []
        for profile in (0, 1):
            raw = subprocess.check_output(
                [exe, str(args.device), str(n), str(rows), str(profile)], text=True)
            rows_ns = [list(map(int, line.split())) for line in raw.splitlines()]
            if len(rows_ns) != 31 or any(len(r) != (1 if profile else 7) for r in rows_ns):
                raise ValueError(raw)
            result.extend(map(statistics.median, zip(*rows_ns, strict=True)))
        runs[exe, n, rows].append(result)
print("microseconds, median[min,max]", *columns)
for (exe, n, rows), records in runs.items():
    print(exe.name, n, rows, *(f"{statistics.median(col)/1000:g}[{min(col)/1000:g},{max(col)/1000:g}]"
                              for col in zip(*records, strict=True)))
