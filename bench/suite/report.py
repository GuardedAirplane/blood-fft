"""Summarize a single run. Never train on, merge in or graph validation draws."""
import argparse
import csv
import hashlib
from collections import defaultdict
from html import escape
import json
import math
from pathlib import Path
from statistics import median

from cases import SEARCH, workloads


def read(folder, draw=None):
    meta = json.loads((folder / "machine.json").read_text())
    if meta["holdout"] or meta["suite"] == "holdout" or draw:
        if (not draw or meta["suite"] != "holdout" or "baseline.so" not in meta["probes"]
                or hashlib.sha256(draw.read_bytes()).hexdigest() != meta["holdout"]):
            raise ValueError("validation requires a paired baseline and matching --validate draw")
    expected = set(workloads(meta["suite"], meta["workers"], draw))
    groups = defaultdict(dict)
    for path in sorted(folder.glob("*.jsonl")):
        with path.open() as stream:
            for line in stream:
                row = json.loads(line)
                key = tuple(row["shape"]), row["batch"], row["bits"]
                for name, result in row["results"].items():
                    runs = groups[key, name]
                    if row["process"] in runs or row["workers"] != meta["workers"]:
                        raise ValueError(f"duplicate or mismatched observation in {path}")
                    runs[row["process"]] = (row, result)
    backends = {p[:-5] for p in meta["probes"] if p.endswith("32.so")} | {"blood", "rust"}
    backends |= {name for name in ("baseline", "team") if name + ".so" in meta["probes"]}
    if meta["suite"] == "planner":
        backends.update(SEARCH)
    if "fftw" in backends and meta["suite"] in ("focus", "smoke"):
        backends.add("measure")
    for name in backends:
        if {key for key, backend in groups if backend == name} != expected:
            raise ValueError(f"incomplete workloads for {name}")
    for key, runs in groups.items():
        if set(runs) != set(range(meta["repeats"])):
            raise ValueError("incomplete processes")
    return meta, groups


def family(shape, batch):
    if batch or len(shape) > 1:
        return "batch" if batch else "grid"
    n = shape[0]
    if n > 1 and n & (n-1) == 0:
        return "binary"
    rest = n
    for q in (2, 3, 5, 7):
        while rest % q == 0:
            rest //= q
    if rest == 1 and n >= 32 and n % 8 == 0:
        return "packed"
    if n >= 37 and all(n % d for d in range(2, math.isqrt(n)+1)):
        return "prime"
    return "other"


def summarize(meta, groups, against="blood"):
    for ((shape, batch, bits), name), runs in sorted(groups.items()):
        if all("skip" in result for _, result in runs.values()):
            continue
        if any(result.get("rejected") for _, result in runs.values()):
            continue
        values = defaultdict(list)
        warm, cold = [], []
        for p, (case, result) in runs.items():
            ns = result["ns"]
            if len(ns) != 6 + case["latency"] + case["cold"]:
                raise ValueError("incomplete timing samples")
            for i, field in enumerate(("plan", "first_forward", "first_inverse", "forward", "inverse", "pair")):
                values[field].append(ns[i] / (case["count"] if i >= 3 else 1))
            warm.extend(ns[6:6+case["latency"]])
            cold.extend(ns[6+case["latency"]:])
            for direction in ("forward", "inverse", "pair"):
                values[direction + "_peak"].append(result[direction]["peak"])
                values[direction + "_l2"].append(result[direction]["l2"])
            if "peak_bytes" in case:
                values["peak_bytes"].append(case["peak_bytes"])
            else:
                blood, baseline = groups[(shape, batch, bits), against][p]
                values["ratio"].append((baseline["ns"][5] / blood["count"]) / values["pair"][-1])
        item = dict(bits=bits, shape="x".join(map(str, shape)), batch=batch, workers=meta["workers"],
                    family=family(shape, batch), backend=name, processes=len(runs))
        for key, samples in values.items():
            if key.endswith(("_peak", "_l2")):
                item[key] = max(samples)
            else:
                item[key] = median(samples)
                item[key + "_min"] = min(samples)
                item[key + "_max"] = max(samples)
        item["points_per_second"] = 1e9 * math.prod(shape) / item["pair"]
        item["latency_samples"] = len(warm)
        for q in (95, 99):
            item[f"p{q}"] = sorted(warm)[math.ceil(len(warm)*q/100)-1] if len(warm) >= 100 else None
        item["pressure_pair"] = median(cold) if cold else None
        yield item


def chart(meta, rows):
    # One vote per matched length, using the median of *paired* ratios.
    scores = defaultdict(lambda: [0, 0, 0])
    for row in rows:
        if row["backend"] != "blood":
            r = row["ratio"]
            scores[row["backend"], row["bits"]][0 if r < .97 else 2 if r > 1.03 else 1] += 1
    height = 120 + 32 * len(scores)
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 {height}" '
           f'width="760" height="{height}" font-family="sans-serif" font-size="14" fill="#152d42">',
           '<rect width="100%" height="100%" fill="#f7fafb"/>',
           f'<text x="18" y="27" font-size="18" font-weight="bold">{escape(meta["cpu"])}'
           ' · normalized pairs</text>']
    colors = ["#087e79", "#bccad4", "#bf532c"]
    for x, color, title in zip([18, 198, 383], colors, ("Blood faster", "Within 3%", "Peer faster")):
        svg.append(f'<rect x="{x}" y="47" width="13" height="13" fill="{color}"/>'
                   f'<text x="{x+21}" y="59">{title}</text>')
    svg.append('<text x="738" text-anchor="end" y="59">Matched lengths</text>')
    for i, ((name, bits), counts) in enumerate(sorted(scores.items())):
        y = 79 + i*32
        svg.append(f'<text x="18" y="{y+15}">{escape(name)} f{bits}</text>')
        x = 140
        for color, count in zip(colors, counts):
            width = 502 * count / sum(counts)
            svg.append(f'<rect x="{x:.2f}" y="{y}" width="{width:.2f}" height="20" fill="{color}">'
                       f'<title>{count} of {sum(counts)}</title></rect>')
            x += width
        svg.append(f'<text x="738" text-anchor="end" y="{y+15}">{sum(counts):,}</text>')
        print(name, bits, *counts, "of", sum(counts))
    svg.append(f'<text x="18" y="{height-13}">Lower time wins. Each bar uses that peer’s supported lengths only.</text>')
    return "\n".join(svg + ["</svg>"]) + "\n"


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--against", choices=("blood", "team"), default="blood",
                     help="Blood backend in the numerator of every ratio")
    cli.add_argument("--validate", type=Path, help="print only paired aggregates for this draw")
    args = cli.parse_args()
    meta, groups = read(args.folder, args.validate)
    if args.against == "team" and "team.so" not in meta["probes"]:
        cli.error("this run has no team results")
    failures = defaultdict(int)
    for (_, name), runs in groups.items():
        if any(result.get("rejected") for _, result in runs.values()):
            failures[name] += 1
    for name, count in failures.items():
        print(name, count, "cases excluded after accuracy failures")
    rows = list(summarize(meta, groups, args.against))
    if args.validate:
        for bits in (32, 64):
            peers = [r["ratio"] for r in rows if r["backend"] == "baseline" and r["bits"] == bits]
            current = [r for r in rows if r["backend"] == "blood" and r["bits"] == bits]
            rust = [r["ratio"] for r in rows if r["backend"] == "rust" and r["bits"] == bits]
            if len(peers) != 128 or len(current) != 128 or len(rust) != 128:
                raise ValueError("incomplete paired validation")
            def worst(metric):
                return max(r[d + metric] for r in current for d in ("forward", "inverse", "pair"))
            print(f"f{bits} median candidate/baseline {median(peers):.4f}, "
                  f"{sum(r < .97 for r in peers)}/128 faster by >3%, "
                  f"{sum(r > 1.03 for r in peers)}/128 slower by >3%, "
                  f"median candidate/RealFFT {median(rust):.4f}, worst relative errors peak {worst('_peak'):.3g}, L2 {worst('_l2'):.3g}")
        return
    with (args.folder / "cost.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    if meta["suite"] != "memory":
        # Peer time over Blood time, one vote per shape.
        times = defaultdict(list)
        for r in rows:
            if r["backend"] != args.against:
                times[r["backend"], r["bits"]].append(1 / r["ratio"])
        for (name, bits), peer in sorted(times.items()):
            print(f"{name} f{bits} takes {median(peer):.3f}x the time of {args.against}. "
                  f"{args.against} is over 3% faster in {sum(t > 1.03 for t in peer)} "
                  f"and over 3% slower in {sum(t < .97 for t in peer)} of {len(peer)}.")
    if meta["suite"] == "broad":
        (args.folder / "pairs.svg").write_text(chart(meta, rows))


if __name__ == "__main__":
    main()
