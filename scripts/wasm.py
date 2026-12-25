"""Time SIMD128 and scalar real transforms with an external high-resolution clock."""
import argparse
import json
from pathlib import Path
from statistics import median
import subprocess
import tempfile

from consumer import ROOT, consumer, wasm_pair


def variants(folder, source):
    consumer(folder, ROOT / "bench/wasm.blood.in", source)
    return wasm_pair(folder)


def measure(engine, paths):
    raw = subprocess.check_output([engine, ROOT / "bench/wasm.mjs", *paths], text=True)
    rows = {}
    for line in raw.splitlines():
        r = json.loads(line)
        rows.setdefault((r["bits"], r["n"], r["pass"]), {})[r["index"]] = r["ns"]
    pairs = [(0, 1, "SIMD/scalar"), (0, 2, "SIMD/prior SIMD"), (1, 3, "scalar/prior scalar")]
    for bits in (32, 64):
        sizes = sorted({n for b, n, _ in rows if b == bits})
        for left, right, label in pairs:
            if right >= len(paths):
                continue
            ratios = [[rows[bits, n, r][left] / rows[bits, n, r][right]
                       for r in range(5)] for n in sizes]
            center = median(map(median, ratios))
            passes = list(map(median, zip(*ratios)))
            print(f"{engine} f{bits} {label} {center:.4f} (passes {min(passes):.4f}–{max(passes):.4f})")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("engines", nargs="+", help="Node or Bun executables with SIMD128")
    cli.add_argument("--before", type=Path, help="earlier fft tree for paired comparisons")
    args = cli.parse_args()
    with tempfile.TemporaryDirectory(prefix="fft-wasm-") as tmp:
        paths = variants(Path(tmp) / "current", ROOT)
        if args.before:
            paths += variants(Path(tmp) / "previous", args.before)
        for engine in args.engines:
            measure(engine, paths)
